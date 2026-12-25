#!/usr/bin/env python3
"""D1-D3 Diagnostic: Strict Fold-0 Whole-DB S38-SpecBiEnc-NP4 Recall on V66AG Misses & Guarded Union Replay.

Zero leakage: uses Fold-0 validation checkpoints (w384l6_f0_np4 + w512l8_f0_np4).
Tests BOTH ±10 ppm and ±15 ppm precursor neutral-mass windows across:
  - COCONUT 2.0 (476,956) + ChEBI/LMSD (98,433) + extra_molecules (436,511) + non-TierA train
  - Strict E180X Tier-A veto (enveda-180 - natural_products excluded from retrieval pool)
Evaluates:
  D1: DB coverage + S38 Whole-DB Recall@1/5/10/25 & MRR@25 on V66AG Top-25 misses
      (broken down by class1/2/3, weak/nonweak, polarity, NP-non-E180 vs E180)
  D2/D3: Guarded Union replay (KEEP1 + lib_max>=0.80 shield + E180X veto) with 1000x paired bootstrap CI
      on BOTH hard miss set and full/non-hard random slice (Private LB safety).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.s38_specbienc_features import encode_metadata, encode_peaks, encode_structure
from src.s38_specbienc_model import SpectrumCandidateModel


def _fp_worker(smiles_batch: list[str]) -> list[tuple[str, np.ndarray | None]]:
    out = []
    for s in smiles_batch:
        try:
            k14, _, _, _, fp = encode_structure(s, 2048)
            out.append((k14, fp))
        except Exception:
            out.append(("", None))
    return out


def compute_mrr_per_mol(ranked_keys_by_mid: dict[str, list[str]], truth_by_mid: dict[str, str]) -> dict[str, float]:
    out = {}
    for mid, cands in ranked_keys_by_mid.items():
        tk = truth_by_mid[mid]
        mrr = 0.0
        for r, ck in enumerate(cands[:25], start=1):
            if ck == tk:
                mrr = 1.0 / r
                break
        out[mid] = mrr
    return out


def paired_bootstrap_ci(base_vals: np.ndarray, new_vals: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diff = new_vals - base_vals
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0.0
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    t0 = time.time()
    out_dir = Path("experiments/d1_d3_whole_db_gate")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading P0 Fold-0 slates, query spectra, and E180X Tier-A set...", flush=True)
    p0 = pd.read_parquet("experiments/s38_specbienc/p0_oof_base_ens/p0_f0_all9_scores.parquet")
    pm = pd.read_parquet("experiments/s37_p0_ruler/p0_molecules.parquet")
    with open("experiments/s37_p0_ruler/p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    # E180X Tier-A set = enveda-180 ik14 minus natural_products ik14
    tmeta = pd.read_parquet("input/train.parquet", columns=["inchikey14", "ingest_lib"])
    np_tbl = pd.read_parquet(
        "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/natural_products.parquet",
        columns=["ik14"],
    )
    nat_ik14 = set(np_tbl["ik14"].astype(str).str[:14].dropna())
    e180_ik14 = set(tmeta.loc[tmeta["ingest_lib"] == "enveda-180", "inchikey14"].dropna())
    tier_a_ik14 = e180_ik14 - nat_ik14
    print(f"  Tier-A (enveda-180 - NP): {len(tier_a_ik14):,} keys", flush=True)

    # Map P0 molecule metadata
    pm = pm.drop_duplicates("ik14").set_index("ik14")
    p0_mids = sorted(p0["molecule_id"].astype(str).unique())
    print(f"  P0 molecules: {len(p0_mids)}", flush=True)

    # Build base Top-25 lists & truth map
    base_lists: dict[str, list[str]] = {}
    base_truth_rank: dict[str, int] = {}
    truth_key: dict[str, str] = {}
    meta_by_mid: dict[str, dict] = {}
    for mid, grp in p0.groupby("molecule_id", sort=False):
        mid = str(mid)
        g = grp.sort_values("base_rank")
        ckeys = [str(k)[:14] for k in g["cand_key"].tolist()[:25]]
        base_lists[mid] = ckeys
        # Ground truth metric_key from p0_molecules
        if mid in pm.index:
            row = pm.loc[mid]
            tk = str(row["metric_key"])[:14]
            q_nm = float(row["q_nm"])
            e180_only = bool(row["e180_only"])
        else:
            tk = mid[:14]
            q_nm = float(g["exact_mass"].iloc[0])
            e180_only = False
        truth_key[mid] = tk
        hits = [r for r, ck in enumerate(ckeys, start=1) if ck == tk]
        base_truth_rank[mid] = hits[0] if hits else 999
        meta_by_mid[mid] = dict(
            true_class=str(g["true_class"].iloc[0]),
            polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]),
            ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
            q_nm=q_nm,
            e180_only=e180_only,
            truth_is_np=(tk in nat_ik14),
            base_rank_t=base_truth_rank[mid],
        )

    misses = [m for m in p0_mids if base_truth_rank[m] > 25]
    c2_misses = [m for m in misses if meta_by_mid[m]["true_class"] == "class2"]
    non_e180_misses = [m for m in misses if not meta_by_mid[m]["e180_only"]]
    print(f"  V66AG Top-25 misses: ALL={len(misses)} | class2={len(c2_misses)} | non-E180={len(non_e180_misses)}", flush=True)

    print("[2/6] Building unified Whole-DB Bio+NP universe (COCONUT 2.0 + ChEBI/LMSD + S38 cache, Tier-A excluded)...", flush=True)
    m_tr = pd.read_parquet("data/s38_specbienc_cache/molecules.parquet", columns=["key", "mass", "is_np"])
    m_ex = pd.read_parquet("data/s38_specbienc_cache/extra_molecules.parquet", columns=["key", "mass"])
    fp_tr = np.load("data/s38_specbienc_cache/fingerprints.npy", mmap_mode="r")
    fp_ex = np.load("data/s38_specbienc_cache/extra_fingerprints.npy", mmap_mode="r")

    co2 = pd.read_parquet("data/whole_db_pools/coconut2_structures.parquet", columns=["inchikey14", "smiles", "exact_mass"])
    ch = pd.read_parquet("data/whole_db_pools/chebi_lmsd_structures.parquet", columns=["inchikey14", "smiles", "monoisotopic_mass"])

    # Index cached FPs by ik14 -> (src_id, row_idx, mass)
    # src_id: 0 = fp_tr, 1 = fp_ex, 2 = new_co2/ch (computed on-demand for ±15ppm hits!)
    pool_records = {}  # ik14 -> (mass, src_type, src_idx_or_smiles, in_bio_np_only)
    # Priority: COCONUT 2.0 & ChEBI/LMSD first (tag in_bio_np_only=True), then extra_molecules (COCONUT1), then non-TierA train
    for idx, (k, m) in enumerate(zip(m_ex["key"].astype(str), m_ex["mass"].astype(np.float64))):
        k14 = k[:14]
        if k14 not in tier_a_ik14 and math.isfinite(m) and m > 0:
            pool_records[k14] = (m, 1, idx, True)
    for idx, (k, m) in enumerate(zip(m_tr["key"].astype(str), m_tr["mass"].astype(np.float64))):
        k14 = k[:14]
        if k14 not in tier_a_ik14 and math.isfinite(m) and m > 0:
            if k14 not in pool_records:
                pool_records[k14] = (m, 0, idx, False)
    # Add genuinely new COCONUT 2.0 & ChEBI/LMSD structures not already in cache
    new_added_co2 = 0
    for k, smi, m in zip(co2["inchikey14"].astype(str), co2["smiles"].astype(str), co2["exact_mass"].astype(np.float64)):
        k14 = k[:14]
        if k14 in tier_a_ik14 or not (math.isfinite(m) and m > 0):
            continue
        if k14 in pool_records:
            # Mark as in_bio_np_only=True since it's in COCONUT 2.0
            old = pool_records[k14]
            pool_records[k14] = (old[0], old[1], old[2], True)
        else:
            pool_records[k14] = (m, 2, smi, True)
            new_added_co2 += 1
    new_added_ch = 0
    for k, smi, m in zip(ch["inchikey14"].astype(str), ch["smiles"].astype(str), ch["monoisotopic_mass"].astype(np.float64)):
        k14 = k[:14]
        if k14 in tier_a_ik14 or not (math.isfinite(m) and m > 0):
            continue
        if k14 in pool_records:
            old = pool_records[k14]
            pool_records[k14] = (old[0], old[1], old[2], True)
        else:
            pool_records[k14] = (m, 2, smi, True)
            new_added_ch += 1

    all_keys = np.array(list(pool_records.keys()), dtype=object)
    all_masses = np.array([pool_records[k][0] for k in all_keys], dtype=np.float64)
    all_src_type = np.array([pool_records[k][1] for k in all_keys], dtype=np.int8)
    all_src_val = [pool_records[k][2] for k in all_keys]
    all_is_bio_np = np.array([pool_records[k][3] for k in all_keys], dtype=bool)
    order = np.argsort(all_masses, kind="stable")
    all_keys = all_keys[order]
    all_masses = all_masses[order]
    all_src_type = all_src_type[order]
    all_src_val = [all_src_val[i] for i in order]
    all_is_bio_np = all_is_bio_np[order]
    print(
        f"  Whole-DB non-TierA pool: {len(all_keys):,} keys (bio_np={int(all_is_bio_np.sum()):,}, "
        f"new_co2={new_added_co2:,}, new_ch={new_added_ch:,})",
        flush=True,
    )

    print("[3/6] Collecting ±15 ppm mass-window candidates for all 1,321 P0 queries & fingerprinting new Bio/NP hits...", flush=True)
    win15_by_mid: dict[str, np.ndarray] = {}
    win10_by_mid: dict[str, np.ndarray] = {}
    need_pool_ix = set()
    for mid in p0_mids:
        nm = meta_by_mid[mid]["q_nm"]
        if not (math.isfinite(nm) and nm > 0):
            win15_by_mid[mid] = np.empty(0, dtype=np.int64)
            win10_by_mid[mid] = np.empty(0, dtype=np.int64)
            continue
        lo15 = np.searchsorted(all_masses, nm * (1.0 - 15e-6), "left")
        hi15 = np.searchsorted(all_masses, nm * (1.0 + 15e-6), "right")
        ix15 = np.arange(lo15, hi15, dtype=np.int64)
        lo10 = np.searchsorted(all_masses, nm * (1.0 - 10e-6), "left")
        hi10 = np.searchsorted(all_masses, nm * (1.0 + 10e-6), "right")
        ix10 = np.arange(lo10, hi10, dtype=np.int64)
        win15_by_mid[mid] = ix15
        win10_by_mid[mid] = ix10
        need_pool_ix.update(ix15.tolist())

    need_pool_ix = sorted(need_pool_ix)
    new_ix = [i for i in need_pool_ix if all_src_type[i] == 2]
    print(f"  Unique ±15 ppm candidates across 1,321 queries: {len(need_pool_ix):,} (need RDKit FP: {len(new_ix):,})", flush=True)

    # Compute RDKit FPs in parallel ONLY for new_ix
    new_fp_map: dict[int, np.ndarray] = {}
    if new_ix:
        smis_todo = [str(all_src_val[i]) for i in new_ix]
        chunk_sz = 256
        chunks = [smis_todo[s : s + chunk_sz] for s in range(0, len(smis_todo), chunk_sz)]
        t_fp = time.time()
        with ProcessPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(_fp_worker, chunks))
        flat = [item for sub in results for item in sub]
        for pool_i, (_, fp) in zip(new_ix, flat):
            if fp is not None:
                new_fp_map[pool_i] = fp
        print(f"  Computed {len(new_fp_map):,}/{len(new_ix):,} new RDKit FPs in {time.time()-t_fp:.1f}s", flush=True)

    # Pack dense FP matrix for all active candidates (need_pool_ix)
    valid_pool_ix = []
    fp_rows = []
    for i in need_pool_ix:
        st = int(all_src_type[i])
        if st == 0:
            fp_rows.append(np.asarray(fp_tr[all_src_val[i]], dtype=np.uint8))
            valid_pool_ix.append(i)
        elif st == 1:
            fp_rows.append(np.asarray(fp_ex[all_src_val[i]], dtype=np.uint8))
            valid_pool_ix.append(i)
        elif i in new_fp_map:
            fp_rows.append(new_fp_map[i].astype(np.uint8))
            valid_pool_ix.append(i)
    pool_to_dense = {pi: di for di, pi in enumerate(valid_pool_ix)}
    fp_dense_np = np.stack(fp_rows, axis=0)
    print(f"  Packed dense FP matrix: {fp_dense_np.shape} ({fp_dense_np.nbytes/1e6:.1f} MB)", flush=True)

    print("[4/6] Loading STRICT Fold-0 S38-SpecBiEnc-NP4 ensemble (w384/6L + w512/8L) & encoding all candidates on GPU...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = [
        Path("experiments/s38_specbienc/w384l6_f0_np4/best_validation_model.pt"),
        Path("experiments/s38_specbienc/w512l8_f0_np4/best_validation_model.pt"),
    ]
    members = []
    for cp in ckpts:
        ck = torch.load(cp, map_location=device, weights_only=True)
        cfg = ck["cfg"]
        m = SpectrumCandidateModel(cfg).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        members.append((m, cfg))

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    fp_dense_t = torch.from_numpy(fp_dense_np).to(device=device, dtype=torch.float32)

    member_embs = []
    with torch.inference_mode():
        for model, cfg in members:
            embs = []
            for s in range(0, len(fp_dense_t), 8192):
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        embs.append(model.encode_molecules(fp_dense_t[s : s + 8192]).float())
                else:
                    embs.append(model.encode_molecules(fp_dense_t[s : s + 8192]).float())
            member_embs.append(torch.cat(embs, dim=0))

    print("[5/6] Scoring Whole-DB ±10 ppm & ±15 ppm candidates for all 1,321 Fold-0 queries...", flush=True)
    t_sc = time.time()
    # Store per-query ranked whole-DB keys (top-50) + raw ensemble score for ±10 ppm and ±15 ppm
    # Also compute both FULL non-TierA pool and BIO_NP_ONLY pool!
    retrieved_10: dict[str, list[tuple[str, float, float]]] = {}  # mid -> [(ik14, score, abs_ppm)]
    retrieved_15: dict[str, list[tuple[str, float, float]]] = {}
    retrieved_10_bionp: dict[str, list[tuple[str, float, float]]] = {}
    cov_10 = {}
    cov_15 = {}
    cov_10_bionp = {}

    with torch.inference_mode():
        for mid in p0_mids:
            specs = qspec.get(mid) or []
            pks, lens, mts, aids = [], [], [], []
            for sp in specs:
                try:
                    pmz = float(sp["prec"])
                    if not (math.isfinite(pmz) and pmz > 0):
                        continue
                    pk, ln = encode_peaks(sp["mz"], sp["it"], pmz, 96)
                    if ln < 3:
                        continue
                    mt, ai = encode_metadata(pmz, sp.get("adduct", ""), sp.get("mode", ""), sp.get("ce", None))
                    pks.append(pk); lens.append(ln); mts.append(mt); aids.append(ai)
                except Exception:
                    continue
            if not pks:
                retrieved_10[mid] = []; retrieved_15[mid] = []; retrieved_10_bionp[mid] = []
                cov_10[mid] = cov_15[mid] = cov_10_bionp[mid] = False
                continue

            xt = torch.tensor(np.stack(pks, axis=0), device=device, dtype=torch.float32)
            lt = torch.tensor(lens, device=device, dtype=torch.long)
            mtt = torch.tensor(np.stack(mts, axis=0), device=device, dtype=torch.float32)
            ait = torch.tensor(aids, device=device, dtype=torch.long)

            zms, pms = [], []
            for model, cfg in members:
                if use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        z, p = model.encode_spectra(xt, lt, mtt, ait)
                else:
                    z, p = model.encode_spectra(xt, lt, mtt, ait)
                zms.append(z.float().mean(dim=0))
                pms.append(p.float().mean(dim=0))

            nm = meta_by_mid[mid]["q_nm"]
            tk = truth_key[mid]

            def score_window(ix_arr: np.ndarray, bio_only: bool = False):
                if bio_only:
                    ix_arr = ix_arr[all_is_bio_np[ix_arr]]
                d_ix = [pool_to_dense[int(pi)] for pi in ix_arr if int(pi) in pool_to_dense]
                p_ix = [int(pi) for pi in ix_arr if int(pi) in pool_to_dense]
                if not d_ix:
                    return [], False
                keys = [str(all_keys[pi]) for pi in p_ix]
                has_t = (tk in keys)
                d_t = torch.tensor(d_ix, device=device, dtype=torch.long)
                fpc = fp_dense_t[d_t]
                acc = np.zeros(len(d_ix), dtype=np.float64)
                for (model, cfg), emb, zm, pm in zip(members, member_embs, zms, pms):
                    sc = (
                        (emb[d_t] @ zm) / float(cfg["temperature"])
                        + float(cfg["fp_score_weight"]) * (fpc @ pm) / float(cfg["fp_bits"])
                    ).cpu().numpy().astype(np.float64)
                    sd = float(np.std(sc, ddof=0))
                    if sd > 1e-8:
                        sc = (sc - float(np.mean(sc))) / sd
                    else:
                        sc = np.zeros_like(sc)
                    acc += sc / len(members)
                ord_i = np.argsort(-acc, kind="stable")[:50]
                res = []
                for j in ord_i:
                    pi = p_ix[j]
                    ppm = abs(float(all_masses[pi]) - nm) / nm * 1e6 if nm > 0 else 99.0
                    res.append((keys[j], float(acc[j]), float(ppm)))
                return res, has_t

            r15, c15 = score_window(win15_by_mid[mid], False)
            r10, c10 = score_window(win10_by_mid[mid], False)
            r10b, c10b = score_window(win10_by_mid[mid], True)
            retrieved_15[mid] = r15; cov_15[mid] = c15
            retrieved_10[mid] = r10; cov_10[mid] = c10
            retrieved_10_bionp[mid] = r10b; cov_10_bionp[mid] = c10b

    print(f"  Scored all {len(p0_mids)} whole-DB queries in {time.time()-t_sc:.1f}s", flush=True)

    # ========== D1 REPORT ==========
    print("\n" + "=" * 95)
    print("D1 REPORT: S38-SpecBiEnc-NP4 Whole-DB Retrieval Recall on V66AG Top-25 MISSES (Strict Fold-0)")
    print("=" * 95)

    def summarize_recall(mids_sub: list[str], ret_map, cov_map, label: str):
        n = len(mids_sub)
        if n == 0:
            return {}
        cov = sum(1 for m in mids_sub if cov_map[m])
        r1 = r5 = r10 = r25 = 0
        mrr = 0.0
        for m in mids_sub:
            tk = truth_key[m]
            ks = [x[0] for x in ret_map[m]]
            if tk in ks:
                pos = ks.index(tk) + 1
                if pos <= 1: r1 += 1
                if pos <= 5: r5 += 1
                if pos <= 10: r10 += 1
                if pos <= 25:
                    r25 += 1
                    mrr += 1.0 / pos
        print(
            f"  {label:38s} | n={n:4d} | DB_cov={cov:3d} ({cov/n*100:5.1f}%) | "
            f"R@1={r1:3d} ({r1/n*100:5.1f}%) | R@5={r5:3d} ({r5/n*100:5.1f}%) | "
            f"R@10={r10:3d} ({r10/n*100:5.1f}%) | R@25={r25:3d} ({r25/n*100:5.1f}%) | MRR@25={mrr/n:.4f}"
        )
        return dict(n=n, db_cov=cov, db_cov_pct=cov/n, r1=r1, r5=r5, r10=r10, r25=r25, r1_pct=r1/n, r5_pct=r5/n, r10_pct=r10/n, r25_pct=r25/n, mrr25=mrr/n)

    strata = [
        ("ALL V66AG misses (>25)", misses),
        ("  ├─ Class-2 misses (in-DB target)", c2_misses),
        ("  ├─ Class-1 misses", [m for m in misses if meta_by_mid[m]["true_class"] == "class1"]),
        ("  ├─ Class-3 misses (de novo)", [m for m in misses if meta_by_mid[m]["true_class"] == "class3"]),
        ("  ├─ Non-E180 misses (Bio/NP-like)", non_e180_misses),
        ("  ├─ Non-E180 Class-2 misses", [m for m in c2_misses if not meta_by_mid[m]["e180_only"]]),
        ("  ├─ WEAK misses (pos_only, lib<0.825)", [m for m in misses if meta_by_mid[m]["weak"]]),
        ("  ├─ NON-WEAK misses", [m for m in misses if not meta_by_mid[m]["weak"]]),
        ("  ├─ NEG_ONLY misses", [m for m in misses if meta_by_mid[m]["polarity"] == "neg_only"]),
        ("  ├─ DUAL misses", [m for m in misses if meta_by_mid[m]["polarity"] == "dual"]),
        ("  ├─ POS_ONLY misses", [m for m in misses if meta_by_mid[m]["polarity"] == "pos_only"]),
        ("ALL P0 (1,321 mols, whole-DB alone)", p0_mids),
        ("ALL Non-E180 P0 (Bio/NP-like)", [m for m in p0_mids if not meta_by_mid[m]["e180_only"]]),
    ]

    d1_report = {"pm10_full": {}, "pm15_full": {}, "pm10_bionp_only": {}}
    print("\n--- [A] ±10 ppm Whole-DB (COCONUT 2.0 + ChEBI/LMSD + non-TierA train) ---")
    for lbl, sub in strata:
        d1_report["pm10_full"][lbl.strip()] = summarize_recall(sub, retrieved_10, cov_10, lbl)

    print("\n--- [B] ±10 ppm STRICT BIO+NP ONLY (COCONUT 2.0 + ChEBI/LMSD ONLY, zero train-only keys) ---")
    for lbl, sub in strata[:9]:
        d1_report["pm10_bionp_only"][lbl.strip()] = summarize_recall(sub, retrieved_10_bionp, cov_10_bionp, lbl)

    print("\n--- [C] ±15 ppm Sensitivity Check (Full non-TierA pool) ---")
    for lbl, sub in strata[:7]:
        d1_report["pm15_full"][lbl.strip()] = summarize_recall(sub, retrieved_15, cov_15, lbl)

    # ========== D2/D3 GUARDED UNION REPLAY ==========
    print("\n" + "=" * 95)
    print("D2/D3 GUARDED UNION REPLAY (KEEP1 + lib_max>=0.80 shield + E180X Tier-A veto, 2000x Bootstrap CI)")
    print("=" * 95)

    base_mrr_map = compute_mrr_per_mol(base_lists, truth_key)

    def eval_union(name: str, new_lists: dict[str, list[str]]):
        new_mrr_map = compute_mrr_per_mol(new_lists, truth_key)
        res = {}
        print(f"\n>>> Variant: {name}")
        for s_lbl, s_mids in [
            ("ALL P0 (n=1321)", p0_mids),
            ("Non-E180 P0 (Bio/NP)", [m for m in p0_mids if not meta_by_mid[m]["e180_only"]]),
            ("V66AG Misses (n=285)", misses),
            ("Non-E180 Misses", non_e180_misses),
            ("V66AG Hits (R1..25, safety!)", [m for m in p0_mids if base_truth_rank[m] <= 25]),
            ("V66AG R1 Correct (R1 safety!)", [m for m in p0_mids if base_truth_rank[m] == 1]),
            ("WEAK (n=487)", [m for m in p0_mids if meta_by_mid[m]["weak"]]),
            ("NON-WEAK (n=834)", [m for m in p0_mids if not meta_by_mid[m]["weak"]]),
            ("NEG_ONLY (n=166)", [m for m in p0_mids if meta_by_mid[m]["polarity"] == "neg_only"]),
        ]:
            b = np.array([base_mrr_map[m] for m in s_mids], dtype=np.float64)
            n = np.array([new_mrr_map[m] for m in s_mids], dtype=np.float64)
            dm, lo, hi = paired_bootstrap_ci(b, n)
            wins = int((n > b + 1e-12).sum())
            losses = int((n < b - 1e-12).sum())
            print(f"  {s_lbl:30s}: base={b.mean():.5f} -> new={n.mean():.5f} | Δ={dm:+.5f} [{lo:+.5f}, {hi:+.5f}] | W/L={wins}/{losses}")
            res[s_lbl] = dict(base=float(b.mean()), new=float(n.mean()), delta=dm, ci_lo=lo, ci_hi=hi, wins=wins, losses=losses)
        return res

    def make_guarded_union(mode: str, ret_map=retrieved_10):
        out = {}
        for mid in p0_mids:
            orig = list(base_lists[mid])
            lm = meta_by_mid[mid]["lib_max"]
            is_wk = meta_by_mid[mid]["weak"]
            if lm >= 0.80 or not orig:
                out[mid] = orig[:25]
                continue
            existing = set(orig)
            # Novel S38 retrieved non-TierA candidates not already in V66AG Top-25
            novel = [k for k, sc, ppm in ret_map[mid] if k not in existing and k not in tier_a_ik14]
            if not novel:
                out[mid] = orig[:25]
                continue

            if mode == "U1_KEEP1_TAIL5_ALL":
                # Keep R1..20 untouched, put top-5 novel S38 into R21..25 (or replace Tier-A slots first!)
                out[mid] = (orig[:20] + novel[:5])[:25]
            elif mode == "U2_KEEP1_DEADSLOT_BACKFILL":
                # Keep R1 locked; keep all non-TierA orig ranks in order; replace sunken Tier-A slots (R2..25) with novel S38!
                head = [orig[0]]
                alive = [k for k in orig[1:] if k not in tier_a_ik14]
                merged = head + alive + novel
                out[mid] = merged[:25]
            elif mode == "U3_KEEP1_INTERLEAVE_R2_5_WEAK_ONLY":
                # Weak ONLY (where hidden R2..25 ~0.001!): keep R1 locked, place top-5 novel S38 at R2..6, push old R2..20 down!
                if is_wk:
                    out[mid] = ([orig[0]] + novel[:5] + orig[1:])[:25]
                else:
                    # Non-weak: only backfill dead Tier-A slots / tail
                    head = [orig[0]]
                    alive = [k for k in orig[1:] if k not in tier_a_ik14]
                    out[mid] = (head + alive + novel)[:25]
            elif mode == "U4_KEEP1_INTERLEAVE_R3_7_ALL":
                # Keep R1..2 locked on ALL low-lib molecules; insert top-5 novel S38 at R3..7, then old R3..20
                out[mid] = (orig[:2] + novel[:5] + orig[2:])[:25]
            elif mode == "U5_KEEP1_RRF_UNION_R2_25":
                # Keep R1 locked; RRF blend on R2..25 union (old rank + S38 whole-DB rank)
                s38_rank = {k: r for r, (k, _, _) in enumerate(ret_map[mid], start=1)}
                cands_u = list(dict.fromkeys(orig[1:] + novel[:15]))
                scored = []
                for idx_o, k in enumerate(cands_u):
                    r_old = (orig.index(k) + 1) if k in existing else 40
                    r_s38 = s38_rank.get(k, 60)
                    # Penalize Tier-A
                    pen = -1.0 if k in tier_a_ik14 else 0.0
                    sc = 1.0 / (6.0 + r_old) + 0.65 / (4.0 + r_s38) + pen
                    scored.append((sc, k))
                scored.sort(key=lambda x: -x[0])
                out[mid] = ([orig[0]] + [k for _, k in scored])[:25]
            elif mode == "U6_UNBLOCKED_DREAMS_STYLE_CONTROL":
                # Negative control: DreaMS v4 unguarded style (shows why no-KEEP1 hurts R1!)
                s38_rank = {k: r for r, (k, _, _) in enumerate(ret_map[mid], start=1)}
                cands_u = list(dict.fromkeys(orig + novel[:25]))
                scored = []
                for k in cands_u:
                    r_old = (orig.index(k) + 1) if k in existing else 999
                    r_s38 = s38_rank.get(k, 999)
                    sc = (1.0 / (8.0 + r_old) if r_old < 999 else 0.0) + (0.8 / (5.0 + r_s38) if r_s38 < 999 else 0.0)
                    scored.append((sc, k))
                scored.sort(key=lambda x: -x[0])
                out[mid] = [k for _, k in scored][:25]
        return out

    d23_report = {}
    for mode in [
        "U1_KEEP1_TAIL5_ALL",
        "U2_KEEP1_DEADSLOT_BACKFILL",
        "U3_KEEP1_INTERLEAVE_R2_5_WEAK_ONLY",
        "U4_KEEP1_INTERLEAVE_R3_7_ALL",
        "U5_KEEP1_RRF_UNION_R2_25",
        "U6_UNBLOCKED_DREAMS_STYLE_CONTROL",
    ]:
        d23_report[mode] = eval_union(mode, make_guarded_union(mode, retrieved_10))

    # Also test Bio+NP-only pool for ALL guarded modes (zero train-only leakage!)
    for mode in [
        "U1_KEEP1_TAIL5_ALL",
        "U2_KEEP1_DEADSLOT_BACKFILL",
        "U3_KEEP1_INTERLEAVE_R2_5_WEAK_ONLY",
        "U4_KEEP1_INTERLEAVE_R3_7_ALL",
        "U5_KEEP1_RRF_UNION_R2_25",
    ]:
        d23_report[f"BIONP_{mode}"] = eval_union(
            f"BIONP_ONLY::{mode} (strict COCONUT2+ChEBI/LMSD)",
            make_guarded_union(mode, retrieved_10_bionp),
        )

    full_out = dict(
        elapsed_s=round(time.time() - t0, 1),
        pool_size=len(all_keys),
        pool_bionp_size=int(all_is_bio_np.sum()),
        d1=d1_report,
        d23=d23_report,
    )
    (out_dir / "d1_d3_whole_db_report.json").write_text(json.dumps(full_out, indent=2))
    print(f"\n[DONE] Saved {out_dir / 'd1_d3_whole_db_report.json'} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
