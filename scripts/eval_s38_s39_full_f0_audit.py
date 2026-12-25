#!/usr/bin/env python3
"""Complete Fold-0 2-Seed S38+S39 Audit:
  1. 2-Seed S39 (last_model.pt = exact fold=-1 epoch-50 refit proxy!) vs best_validation_model.pt
  2. Strict symmetric BioNP prior test (applies +bp to BOTH orig and novel BioNP candidates)
  3. Full G6 promotion ledger (TP, R1_FP, R2_25_demoted, miss_to_miss)
  4. MetFrag-lite (frag_rescore.py) cross-check on G6 R1 promotions AND G1 R2..25 rescoring
  5. V12-XL & V14-D3 Paradigm-1 cross-check on G6 R1 promotions (existing R1 vs promoted BioNP/PCL)
  6. Hybrid Z-RRF vs Linear Z-Blend on G1 R2..25
Caches the 104k candidate fingerprints to data/s39_dreams_cache/p0_cand_fps_cache.npz for instant re-runs.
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
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/kaggle-c1-complete-20261203/analog_src"))

import frag_rescore
from src.s38_specbienc_features import encode_metadata, encode_peaks
from src.s38_specbienc_model import SpectrumCandidateModel
from src.s39_dreams_backbone import (
    DreaMS,
    S39DreaMSAdapterModel,
    deserialize_ssl_args,
    encode_dreams_spectrum,
    extract_dreams_h_prec_h_frag,
)
from scripts.eval_s38_s39_dual_retriever_gate import _fp_multi_worker, boot_ci


def to_frag_specs(specs: list[dict]) -> list[dict]:
    out = []
    for sp in specs:
        ad = str(sp.get("adduct", ""))
        mode_s = str(sp.get("mode", "")).lower()
        mode = -1 if ("neg" in mode_s or ad.endswith("-")) else 1
        mz = np.asarray(sp["mz"], dtype=np.float64)
        it = np.asarray(sp["it"], dtype=np.float64)
        if len(mz) == 0 or float(it.max()) <= 0:
            continue
        out.append({"mz": mz, "it": it / float(it.max()), "adduct": ad, "prec": float(sp["prec"]), "mode": mode})
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda")
    out_dir = Path("experiments/s39_dreams")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading P0 Fold-0 slates, query spectra, E180X Tier-A, and 911k BioNP+PCL pool...", flush=True)
    p0 = pd.read_parquet("experiments/s38_specbienc/p0_oof_base_ens/p0_f0_all9_scores.parquet")
    pm = pd.read_parquet("experiments/s37_p0_ruler/p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    with open("experiments/s37_p0_ruler/p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    tmeta = pd.read_parquet("input/train.parquet", columns=["inchikey14", "ingest_lib"])
    np_tbl = pd.read_parquet(
        "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/natural_products.parquet",
        columns=["ik14"],
    )
    nat_ik14 = set(np_tbl["ik14"].astype(str).str[:14].dropna())
    e180_ik14 = set(tmeta.loc[tmeta["ingest_lib"] == "enveda-180", "inchikey14"].dropna())
    tier_a = e180_ik14 - nat_ik14

    p0_mids = sorted(p0["molecule_id"].astype(str).unique())
    base_lists, base_smis, truth_key, meta = {}, {}, {}, {}
    base_v12, base_v14 = {}, {}
    for mid, grp in p0.groupby("molecule_id", sort=False):
        mid = str(mid)
        g = grp.sort_values("base_rank")
        ks = [str(k)[:14] for k in g["cand_key"].tolist()[:25]]
        base_lists[mid] = ks
        base_smis[mid] = [str(s) for s in g["smiles"].tolist()[:25]]
        if "s35_v12" in g.columns:
            base_v12[mid] = dict(zip(ks, g["s35_v12"].values[:25].astype(float)))
        if "s36_v14" in g.columns:
            base_v14[mid] = dict(zip(ks, g["s36_v14"].values[:25].astype(float)))
        row = pm.loc[mid]
        truth_key[mid] = str(row["metric_key"])[:14]
        meta[mid] = dict(
            q_nm=float(row["q_nm"]),
            truth_mass=float(row["truth_mass"]),
            e180_only=bool(row["e180_only"]),
            weak=bool(g["weak"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
            polarity=str(g["polarity"].iloc[0]),
            true_class=str(g["true_class"].iloc[0]),
        )

    co2 = pd.read_parquet("data/whole_db_pools/coconut2_structures.parquet", columns=["inchikey14", "smiles", "exact_mass"])
    ch = pd.read_parquet("data/whole_db_pools/chebi_lmsd_structures.parquet", columns=["inchikey14", "smiles", "monoisotopic_mass"])
    pcl_meta = pickle.load(open("data/whole_db_pools/pubchemlite_meta.pkl", "rb"))
    pcl_mass = np.load("data/whole_db_pools/pubchemlite_mass.npy")

    pool = {}
    for df_s, mcol in [(co2, "exact_mass"), (ch, "monoisotopic_mass")]:
        for k, smi, m in zip(df_s["inchikey14"].astype(str), df_s["smiles"].astype(str), df_s[mcol].astype(np.float64)):
            k14 = k[:14]
            if k14 not in tier_a and k14 not in pool and math.isfinite(m) and m > 0:
                pool[k14] = (m, smi, 1)
    for k, smi, m in zip(pcl_meta["keys"], pcl_meta["smiles"], pcl_mass):
        k14 = str(k)[:14]
        mf = float(m)
        if k14 not in tier_a and k14 not in pool and math.isfinite(mf) and mf > 0:
            pool[k14] = (mf, str(smi), 2)

    all_keys = np.array(list(pool.keys()), dtype=object)
    all_masses = np.array([pool[k][0] for k in all_keys], dtype=np.float64)
    all_smis = [pool[k][1] for k in all_keys]
    all_src = np.array([pool[k][2] for k in all_keys], dtype=np.int8)
    ord_m = np.argsort(all_masses, kind="stable")
    all_keys, all_masses, all_src = all_keys[ord_m], all_masses[ord_m], all_src[ord_m]
    all_smis = [all_smis[i] for i in ord_m]

    # Strictly unsupervised ppm offset from lib_max >= 0.85
    ppm_res = {"pos_only": [], "neg_only": [], "dual": []}
    for mid in p0_mids:
        if meta[mid]["lib_max"] >= 0.85 and base_lists[mid]:
            r1k = base_lists[mid][0]
            if r1k in pool:
                q_nm, rm = meta[mid]["q_nm"], pool[r1k][0]
                if q_nm > 0 and rm > 0:
                    ppm = (rm - q_nm) / q_nm * 1e6
                    if abs(ppm) <= 25.0:
                        ppm_res[meta[mid]["polarity"]].append(ppm)
    med_off = {k: float(np.median(v)) if len(v) >= 5 else 0.0 for k, v in ppm_res.items()}

    win15 = {}
    need_smis = {}
    for mid in p0_mids:
        nm = meta[mid]["q_nm"]
        off = med_off.get(meta[mid]["polarity"], 0.0)
        lo15 = np.searchsorted(all_masses, nm * (1.0 + (off - 15.0) * 1e-6), "left")
        hi15 = np.searchsorted(all_masses, nm * (1.0 + (off + 15.0) * 1e-6), "right")
        win15[mid] = np.arange(lo15, hi15, dtype=np.int64)
        for pi in win15[mid]:
            k = str(all_keys[pi])
            if k not in need_smis:
                need_smis[k] = all_smis[pi]
        for k, s in zip(base_lists[mid], base_smis[mid]):
            if k not in need_smis:
                need_smis[k] = s

    fp_cache = Path("data/s39_dreams_cache/p0_cand_fps_cache.npz")
    if fp_cache.exists():
        print(f"[2/6] Loading cached candidate FPs from {fp_cache}...", flush=True)
        z = np.load(fp_cache, allow_pickle=True)
        uniq_ik = z["uniq_ik"].tolist()
        fp2_np = np.unpackbits(z["fp2_packed"], axis=1)[:, :2048]
        mfp_np = np.unpackbits(z["mfp_packed"], axis=1)[:, :3238]
    else:
        print(f"[2/6] Computing & caching FPs for {len(need_smis):,} unique candidates...", flush=True)
        t_fp = time.time()
        todo_k = list(need_smis.keys())
        todo_s = [need_smis[k] for k in todo_k]
        chunks = [todo_s[i : i + 256] for i in range(0, len(todo_s), 256)]
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = [x for sub in ex.map(_fp_multi_worker, chunks) for x in sub]
        ik_fp2, ik_mfp = {}, {}
        for k, (_, fp2, mfp) in zip(todo_k, res):
            if fp2 is not None and mfp is not None:
                ik_fp2[k] = fp2
                ik_mfp[k] = mfp
        uniq_ik = sorted(ik_fp2.keys())
        fp2_np = np.stack([ik_fp2[k] for k in uniq_ik], axis=0)
        mfp_np = np.stack([ik_mfp[k] for k in uniq_ik], axis=0)
        np.savez_compressed(
            fp_cache,
            uniq_ik=np.array(uniq_ik, dtype=object),
            fp2_packed=np.packbits(fp2_np, axis=1),
            mfp_packed=np.packbits(mfp_np, axis=1),
        )
        print(f"  Cached {len(uniq_ik):,} candidates in {time.time()-t_fp:.1f}s", flush=True)

    ik_to_di = {k: i for i, k in enumerate(uniq_ik)}
    fp2_t = torch.from_numpy(fp2_np).to(device=device, dtype=torch.float32)
    mfp_t = torch.from_numpy(mfp_np).to(device=device, dtype=torch.float32)

    print("[3/6] Loading Fold-0 S38 (2-seed) + DreaMS FP16 + Fold-0 S39 (2-seed LAST = exact fold=-1 proxy!)...", flush=True)
    s38_members = []
    for cp in [
        Path("experiments/s38_specbienc/w384l6_f0_np4/best_validation_model.pt"),
        Path("experiments/s38_specbienc/w512l8_f0_np4/best_validation_model.pt"),
    ]:
        ck = torch.load(cp, map_location=device, weights_only=True)
        m = SpectrumCandidateModel(ck["cfg"]).to(device)
        m.load_state_dict(ck["state_dict"]); m.eval()
        s38_members.append((m, ck["cfg"]))

    dck = torch.load("data/dreams_ssl/dreams_backbone_fp16.pt", map_location="cpu", weights_only=True)
    dreams_bb = DreaMS(deserialize_ssl_args(dck["ssl_args"]), include_ssl_heads=False)
    dreams_bb.load_state_dict({k: v.float() for k, v in dck["state_dict"].items()}, strict=True)
    dreams_bb = dreams_bb.to(device).eval()

    # Load BOTH 2-seed LAST (exact fold=-1 epoch 50 proxy) and 2-seed BEST for comparison!
    s39_sets = {
        "S39_2seed_LAST_ep50": [
            "experiments/s39_dreams/s39_f0_v2_h1024_s42/last_model.pt",
            "experiments/s39_dreams/s39_f0_v2_h1280_s137/last_model.pt",
        ],
        "S39_2seed_BEST": [
            "experiments/s39_dreams/s39_f0_v2_h1024_s42/best_validation_model.pt",
            "experiments/s39_dreams/s39_f0_v2_h1280_s137/best_validation_model.pt",
        ],
    }

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        s38_embs = [torch.cat([m.encode_molecules(fp2_t[s:s+8192]).float() for s in range(0, len(fp2_t), 8192)], dim=0) for m, _ in s38_members]

    # Encode all 1,321 query spectra through S38 + DreaMS once
    q_s38, q_dr = {}, {}
    with torch.inference_mode():
        for mid in p0_mids:
            specs = qspec.get(mid) or []
            pks38, lens38, mts, aids, specs_dr = [], [], [], [], []
            for sp in specs:
                try:
                    pmz = float(sp["prec"])
                    pk, ln = encode_peaks(sp["mz"], sp["it"], pmz, 96)
                    if ln < 3: continue
                    mt, ai = encode_metadata(pmz, sp.get("adduct", ""), sp.get("mode", ""), sp.get("ce", None))
                    sdr = encode_dreams_spectrum(sp["mz"], sp["it"], pmz, max_peaks=128)
                    pks38.append(pk); lens38.append(ln); mts.append(mt); aids.append(ai); specs_dr.append(sdr)
                except Exception:
                    continue
            if not pks38: continue
            xt = torch.tensor(np.stack(pks38), device=device)
            lt = torch.tensor(lens38, device=device)
            mtt = torch.tensor(np.stack(mts), device=device)
            ait = torch.tensor(aids, device=device)
            xdr = torch.tensor(np.stack(specs_dr), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hp, hf = extract_dreams_h_prec_h_frag(dreams_bb, xdr)
            q_dr[mid] = (hp, hf, mtt, ait)
            v38 = []
            for m, cfg in s38_members:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z, p = m.encode_spectra(xt, lt, mtt, ait)
                v38.append((z.float().mean(0), p.float().mean(0), float(cfg["temperature"]), float(cfg["fp_score_weight"]), float(cfg["fp_bits"])))
            q_s38[mid] = v38

    base_mrr = {m: next((1.0 / r for r, k in enumerate(base_lists[m][:25], 1) if k == truth_key[m]), 0.0) for m in p0_mids}
    misses_all = [m for m in p0_mids if base_mrr[m] == 0.0]
    misses_non_e180 = [m for m in misses_all if not meta[m]["e180_only"]]
    hits_all = [m for m in p0_mids if base_mrr[m] > 0.0]
    r1_ok = [m for m in p0_mids if base_mrr[m] == 1.0]
    bionp_mids = [m for m in p0_mids if not meta[m]["e180_only"]]

    full_report = {}

    for set_name, ckpts in s39_sets.items():
        print(f"\n{'#'*94}\nEVALUATING {set_name} (BioNP+PCL 911k ±15 ppm)\n{'#'*94}", flush=True)
        s39_members = []
        for cp in ckpts:
            ck = torch.load(cp, map_location=device, weights_only=True)
            m = S39DreaMSAdapterModel(ck["cfg"]).to(device)
            m.load_state_dict(ck["state_dict"]); m.eval()
            s39_members.append((m, ck["cfg"]))
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s39_embs = [torch.cat([m.encode_molecules(mfp_t[s:s+8192]).float() for s in range(0, len(mfp_t), 8192)], dim=0) for m, _ in s39_members]

        q_s39 = {}
        with torch.inference_mode():
            for mid, (hp, hf, mtt, ait) in q_dr.items():
                v39 = []
                for m, cfg in s39_members:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        z, p = m.encode_spectra_from_dreams(hp, hf, mtt, ait)
                    v39.append((z.float().mean(0), float(cfg["temperature"])))
                q_s39[mid] = v39

        # Score all 1,321 molecules over BioNP+PCL 911k ±15 ppm
        s38_all, s39_all, dual_all, src_all = {}, {}, {}, {}
        rhos, jacc25 = [], []
        for mid in p0_mids:
            ix = win15[mid]
            pool_ks = [str(all_keys[i]) for i in ix]
            src_map = {str(all_keys[i]): int(all_src[i]) for i in ix}
            union_ks = list(dict.fromkeys(base_lists[mid] + pool_ks))
            ks = [k for k in union_ks if k in ik_to_di]
            if not ks or mid not in q_s38:
                s38_all[mid], s39_all[mid], dual_all[mid], src_all[mid] = {}, {}, {}, src_map
                continue
            di = torch.tensor([ik_to_di[k] for k in ks], device=device, dtype=torch.long)
            fpc2 = fp2_t[di]
            a38 = np.zeros(len(ks), dtype=np.float64)
            for (zm, pm_v, temp, fsw, fbits), emb in zip(q_s38[mid], s38_embs):
                sc = ((emb[di] @ zm) / temp + fsw * (fpc2 @ pm_v) / fbits).cpu().numpy()
                sd = float(np.std(sc))
                a38 += ((sc - float(np.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q_s38[mid])
            a39 = np.zeros(len(ks), dtype=np.float64)
            for (zm, temp), emb in zip(q_s39[mid], s39_embs):
                sc = ((emb[di] @ zm) / temp).cpu().numpy()
                sd = float(np.std(sc))
                a39 += ((sc - float(np.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q_s39[mid])
            m38 = {k: float(v) for k, v in zip(ks, a38)}
            m39 = {k: float(v) for k, v in zip(ks, a39)}
            mdu = {k: 0.5 * m38[k] + 0.5 * m39[k] for k in ks}
            s38_all[mid], s39_all[mid], dual_all[mid], src_all[mid] = m38, m39, mdu, src_map

            p_valid = [k for k in pool_ks if k in m38]
            if len(p_valid) >= 25:
                v38 = np.array([m38[k] for k in p_valid])
                v39 = np.array([m39[k] for k in p_valid])
                top_ix = np.argsort(-(0.5 * v38 + 0.5 * v39))[:500]
                rho = spearmanr(v38[top_ix], v39[top_ix]).statistic
                if np.isfinite(rho): rhos.append(float(rho))
                t38 = set(np.array(p_valid)[np.argsort(-v38)[:25]])
                t39 = set(np.array(p_valid)[np.argsort(-v39)[:25]])
                jacc25.append(len(t38 & t39) / max(len(t38 | t39), 1))

        print(f"  Orthogonality: median_Spearman={np.median(rhos):.4f} | median_Top25_Jaccard={np.median(jacc25):.4f}", flush=True)
        for mname, smap_all in [("S38_alone", s38_all), ("S39_2seed", s39_all), ("DUAL_50_50", dual_all)]:
            cov = r1 = r5 = r25 = ncov = nr25 = 0
            for m in misses_non_e180:
                tk = truth_key[m]
                p_ks = [k for k in src_all[m].keys() if k in smap_all[m]]
                if tk not in p_ks: continue
                cov += 1
                p_ks.sort(key=lambda k: -smap_all[m][k])
                pos = p_ks.index(tk) + 1
                if pos <= 1: r1 += 1
                if pos <= 5: r5 += 1
                if pos <= 25: r25 += 1
                if meta[m]["polarity"] == "neg_only":
                    ncov += 1
                    if pos <= 25: nr25 += 1
            print(f"  [{mname:10s}] NonE180(cov={cov}/230): R@1={r1/cov*100:5.1f}% R@5={r5/cov*100:5.1f}% R@25={r25/cov*100:5.1f}% | NEG={nr25}/{ncov} ({nr25/max(ncov,1)*100:5.1f}%)", flush=True)

        # Evaluate ONLY on S39_2seed_LAST_ep50 for detailed symmetric BioNP prior + MetFrag-lite + G6 ledger!
        if set_name != "S39_2seed_LAST_ep50":
            continue

        print("\n[4/6] Symmetric BioNP prior & G1 threshold sweep + Hybrid Z-RRF (zero R1 changes)...", flush=True)
        def eval_lists(tag, new_lists):
            nm = {m: next((1.0 / r for r, k in enumerate(new_lists[m][:25], 1) if k == truth_key[m]), 0.0) for m in p0_mids}
            dm_all, lo_a, hi_a = boot_ci(np.array([base_mrr[m] for m in p0_mids]), np.array([nm[m] for m in p0_mids]))
            dm_bio, lo_b, hi_b = boot_ci(np.array([base_mrr[m] for m in bionp_mids]), np.array([nm[m] for m in bionp_mids]))
            dm_mis, _, _ = boot_ci(np.array([base_mrr[m] for m in misses_all]), np.array([nm[m] for m in misses_all]))
            dm_hit, _, _ = boot_ci(np.array([base_mrr[m] for m in hits_all]), np.array([nm[m] for m in hits_all]))
            r1_lost = sum(1 for m in r1_ok if nm[m] < 1.0)
            print(f"  {tag:40s} | BioNP={dm_bio:+.5f} [{lo_b:+.4f},{hi_b:+.4f}] | All={dm_all:+.5f} | Miss={dm_mis:+.5f} | Hits={dm_hit:+.5f} | R1lost={r1_lost}", flush=True)
            return dict(bionp=dm_bio, bionp_ci=[lo_b, hi_b], all=dm_all, miss=dm_mis, hits=dm_hit, r1_lost=r1_lost)

        def is_bionp(k):
            v = pool.get(k)
            return (v is not None and v[2] == 1)

        # Test symmetric BioNP prior (added to BOTH orig and nov if in BioNP!) vs margin threshold
        for sym_bp in [0.0, 0.25, 0.40]:
            for margin in [0.50, 0.25, 0.10]:
                nl = {}
                for mid in p0_mids:
                    orig = base_lists[mid]
                    if meta[mid]["lib_max"] >= 0.80 or len(orig) < 2 or mid not in q_s38:
                        nl[mid] = orig[:25]; continue
                    mdu, sm = dual_all[mid], src_all[mid]
                    orig_set = set(orig)
                    def adj_sc(k):
                        return mdu.get(k, -9.0) + (sym_bp if is_bionp(k) else 0.0)
                    top_ex = max([adj_sc(x) for x in orig[1:6]] or [-9.0])
                    scored_rest = [(adj_sc(k) + 0.35 / math.log2(r + 1), k) for r, k in enumerate(orig[1:], 2)]
                    nov = [(adj_sc(k), k) for k in sm.keys() if k in mdu and k not in orig_set and k not in tier_a]
                    nov.sort(key=lambda x: -x[0])
                    for sc, k in nov[:10]:
                        if sc > top_ex + margin:
                            scored_rest.append((sc - margin, k))
                    scored_rest.sort(key=lambda x: -x[0])
                    nl[mid] = ([orig[0]] + [k for _, k in scored_rest])[:25]
                eval_lists(f"G1_SYM_bp{sym_bp:.2f}_mg{margin:.2f}", nl)

        # Test Hybrid Z-RRF (0.7*z + 0.3*RRF) for G1 R2..25
        for sym_bp, margin in [(0.25, 0.25), (0.25, 0.10)]:
            nl = {}
            for mid in p0_mids:
                orig = base_lists[mid]
                if meta[mid]["lib_max"] >= 0.80 or len(orig) < 2 or mid not in q_s38:
                    nl[mid] = orig[:25]; continue
                m38, m39, mdu, sm = s38_all[mid], s39_all[mid], dual_all[mid], src_all[mid]
                orig_set = set(orig)
                def adj_sc(k):
                    return mdu.get(k, -9.0) + (sym_bp if is_bionp(k) else 0.0)
                top_ex = max([adj_sc(x) for x in orig[1:6]] or [-9.0])
                nov = [(adj_sc(k), k) for k in sm.keys() if k in mdu and k not in orig_set and k not in tier_a]
                nov.sort(key=lambda x: -x[0])
                admitted = [k for sc, k in nov[:10] if sc > top_ex + margin]
                pool_r = list(orig[1:]) + admitted
                # Compute ranks in S38 and S39 over pool_r
                o38 = sorted(pool_r, key=lambda k: -m38.get(k, -9.0))
                o39 = sorted(pool_r, key=lambda k: -m39.get(k, -9.0))
                r38 = {k: i + 1 for i, k in enumerate(o38)}
                r39 = {k: i + 1 for i, k in enumerate(o39)}
                scored_rest = []
                for idx_r, k in enumerate(pool_r):
                    z_part = adj_sc(k)
                    rrf_part = 1.0 / (10.0 + r38[k]) + 1.0 / (10.0 + r39[k])
                    prior = (0.35 / math.log2(idx_r + 2)) if idx_r < len(orig) - 1 else (-margin)
                    scored_rest.append((0.75 * z_part + 8.0 * rrf_part + prior, k))
                scored_rest.sort(key=lambda x: -x[0])
                nl[mid] = ([orig[0]] + [k for _, k in scored_rest])[:25]
            eval_lists(f"G1_HYBRID_ZRRF_bp{sym_bp:.2f}_mg{margin:.2f}", nl)

        print("\n[5/6] Full G6 Promotion Ledger + MetFrag-lite Cross-Check (on ALL fired G6 promotions)...", flush=True)
        frag_cache = {}
        for mg in [1.2, 1.0, 0.8]:
            fired = []
            for mid in p0_mids:
                orig = base_lists[mid]
                if meta[mid]["lib_max"] >= 0.80 or not orig or mid not in q_s38:
                    continue
                m38, m39, mdu, sm = s38_all[mid], s39_all[mid], dual_all[mid], src_all[mid]
                orig_set = set(orig)
                nov = [(mdu[k] + (0.25 if sm[k] == 1 else 0.0), k, sm[k]) for k in sm.keys() if k in mdu and k not in orig_set and k not in tier_a]
                if not nov: continue
                nov.sort(key=lambda x: -x[0])
                _, top_k, top_src = nov[0]
                d38 = m38.get(top_k, -9.0) - m38.get(orig[0], -9.0)
                d39 = m39.get(top_k, -9.0) - m39.get(orig[0], -9.0)
                if d38 > mg and d39 > mg:
                    # Compute MetFrag-lite score on (orig[0], top_k)!
                    fsp = to_frag_specs(qspec.get(mid) or [])
                    s_old = base_smis[mid][0]
                    s_new = pool[top_k][1]
                    mf = frag_rescore.score_molecule(fsp, [s_old, s_new], cache=frag_cache) if fsp else [None, None]
                    mf_old = float(mf[0]) if mf[0] is not None else -1.0
                    mf_new = float(mf[1]) if mf[1] is not None else -1.0
                    tk = truth_key[mid]
                    old_rk = orig.index(tk) + 1 if tk in orig else 999
                    outcome = "TP_NEW_R1" if top_k == tk else ("FP_R1_LOST" if old_rk == 1 else (f"FP_R{old_rk}_DEMOTED" if old_rk <= 25 else "MISS_TO_MISS"))
                    fired.append(dict(mid=mid, pol=meta[mid]["polarity"], src="BioNP" if top_src == 1 else "PCL",
                                      d38=round(d38, 3), d39=round(d39, 3), mf_old=round(mf_old, 3), mf_new=round(mf_new, 3),
                                      mf_diff=round(mf_new - mf_old, 3), outcome=outcome))
            df_f = pd.DataFrame(fired)
            vc = df_f["outcome"].value_counts().to_dict() if len(df_f) else {}
            tp = int((df_f["outcome"] == "TP_NEW_R1").sum()) if len(df_f) else 0
            r1_fp = int((df_f["outcome"] == "FP_R1_LOST").sum()) if len(df_f) else 0
            hit_fp = int(df_f["outcome"].str.startswith("FP_R").sum()) if len(df_f) else 0
            m2m = int((df_f["outcome"] == "MISS_TO_MISS").sum()) if len(df_f) else 0
            print(f"  G6 mg={mg:.1f}: total_fired={len(df_f):2d} | TP_NEW_R1={tp:2d} | FP_R1_LOST={r1_fp} | FP_R2_25_DEMOTED={hit_fp - r1_fp} | MISS_TO_MISS={m2m}", flush=True)
            if len(df_f):
                # Check MetFrag-lite veto: reject promotion if mf_new < mf_old - 0.15!
                for vet in [-0.05, -0.10, -0.15]:
                    keep = df_f[(df_f["mf_old"] < 0) | (df_f["mf_new"] >= df_f["mf_old"] + vet)]
                    tp_k = int((keep["outcome"] == "TP_NEW_R1").sum())
                    r1_k = int((keep["outcome"] == "FP_R1_LOST").sum())
                    h2_k = int(keep["outcome"].str.startswith("FP_R").sum()) - r1_k
                    m2_k = int((keep["outcome"] == "MISS_TO_MISS").sum())
                    print(f"    + MetFrag veto (mf_diff >= {vet:+.2f}): fired={len(keep):2d} | TP={tp_k:2d} | R1_FP={r1_k} | R2_25_FP={h2_k} | M2M={m2_k}", flush=True)
                if mg == 1.0:
                    print("    Sample non-TP rows at mg=1.0:")
                    for _, r in df_f[df_f["outcome"] != "TP_NEW_R1"].head(12).iterrows():
                        print(f"      {dict(r)}")

        print("\n[6/6] Testing MetFrag-lite (frag_rescore) R2..25 reranking on top G1+G6 combo...", flush=True)
        # First build best clean G1 (sym_bp=0.25, mg=0.25) + G6 (mg=1.0, optional MetFrag veto)
        for mf_w in [0.0, 0.3, 0.6, 1.0]:
            nl = {}
            for mid in p0_mids:
                orig = base_lists[mid]
                if meta[mid]["lib_max"] >= 0.80 or len(orig) < 2 or mid not in q_s38:
                    nl[mid] = orig[:25]; continue
                m38, m39, mdu, sm = s38_all[mid], s39_all[mid], dual_all[mid], src_all[mid]
                orig_set = set(orig)
                def adj_sc(k):
                    return mdu.get(k, -9.0) + (0.25 if is_bionp(k) else 0.0)
                top_ex = max([adj_sc(x) for x in orig[1:6]] or [-9.0])
                nov = [(adj_sc(k), k, sm[k]) for k in sm.keys() if k in mdu and k not in orig_set and k not in tier_a]
                nov.sort(key=lambda x: -x[0])
                admitted = [k for sc, k, _ in nov[:10] if sc > top_ex + 0.25]
                pool_r = list(orig[1:]) + admitted
                # Optional MetFrag-lite over pool_r (at most ~34 molecules, cached!)
                mf_z = {}
                if mf_w > 0.0:
                    fsp = to_frag_specs(qspec.get(mid) or [])
                    smis_r = [base_smis[mid][orig.index(k)] if k in orig_set else pool[k][1] for k in pool_r]
                    raw_mf = frag_rescore.score_molecule(fsp, smis_r, cache=frag_cache) if fsp else [None] * len(pool_r)
                    vals = [float(v) for v in raw_mf if v is not None]
                    mu = float(np.mean(vals)) if vals else 0.0
                    sd = float(np.std(vals)) if len(vals) > 1 else 1.0
                    for k, v in zip(pool_r, raw_mf):
                        mf_z[k] = ((float(v) - mu) / sd) if (v is not None and sd > 1e-6) else 0.0
                scored_rest = []
                for idx_r, k in enumerate(pool_r):
                    prior = (0.35 / math.log2(idx_r + 2)) if idx_r < len(orig) - 1 else (-0.25)
                    scored_rest.append((adj_sc(k) + mf_w * mf_z.get(k, 0.0) + prior, k))
                scored_rest.sort(key=lambda x: -x[0])
                cur = ([orig[0]] + [k for _, k in scored_rest])[:25]
                # G6 Quorum R1 Rescue (mg=1.0 + MetFrag veto >= -0.10)
                if nov:
                    _, top_k, _ = nov[0]
                    d38 = m38.get(top_k, -9.0) - m38.get(orig[0], -9.0)
                    d39 = m39.get(top_k, -9.0) - m39.get(orig[0], -9.0)
                    if d38 > 1.0 and d39 > 1.0:
                        ok = True
                        if mf_w > 0.0:
                            fsp = to_frag_specs(qspec.get(mid) or [])
                            mf2 = frag_rescore.score_molecule(fsp, [base_smis[mid][0], pool[top_k][1]], cache=frag_cache) if fsp else [None, None]
                            if mf2[0] is not None and mf2[1] is not None and float(mf2[1]) < float(mf2[0]) - 0.10:
                                ok = False
                        if ok:
                            cur = [top_k] + [x for x in cur if x != top_k][:24]
                nl[mid] = cur[:25]
            eval_lists(f"G1_G6_SYM025_mg025_MFw{mf_w:.1f}", nl)

    print(f"\n[DONE] Complete 2-seed Fold-0 audit finished in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
