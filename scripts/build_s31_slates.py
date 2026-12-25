#!/usr/bin/env python3
"""Build Zero-Leakage Pure-Real Mixed-Formula (K=16..25) Slates for `S31-NativeSlateRerank-256`.

Implements Codex Blueprint §1.3, §1.4 & §5.1 verbatim:
  - Supports `--tier {T,H,S}` (default `S`: S26-identical conservative all-candidate blacklist
    covering ALL 5,506 D2 holdout keys+ik14, s19 blind_holdout+val1000, cb/hard/np1500/tof2k,
    ALL 683k np246 PubChem keys, sealed20, enp250, plus canonical-tautomer ik14!).
  - Pure-real spectra ONLY (`lib_id not in {1 ('enveda-180'), 2 ('enveda-np-examples')}`).
  - Mixed-formula realistic slates (`K ~ U[16, 25]`, `~75-85%` same-formula hard Tanimoto + random
    isomers, `~15-25%` ±10 ppm cross-formula isobaric/mass-defect decoys from `v2_pool`).
  - Strict Bemis-Murcko scaffold-disjoint 60/20/20 split (`train` / `dev` 5-fold / `reserved`).
  - Hard zero-leakage assertions on BOTH query keys AND decoy keys on disk!
  - Strictly READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.cv42_build_ruler import is_sealed_key
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from src.s20_xphys_model import select_diverse_spec_indices

S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
D2_SPLIT = ROOT / "experiments/public-intel/d2/cache/split.parquet"
CV50_MOLS = ROOT / "experiments/cv50_ruler/cv50_molecules.parquet"
OUT_DIR = ROOT / "data/s31_native_slates"


def norm_key(v: object) -> str:
    s = str(v)
    v2 = s.replace("holdout_", "")[:14]
    return v2 if (len(v2) == 14 and v2.isalpha() and v2.isupper()) else s


def _canon14_worker(smis: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    out: list[str] = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            m = te.Canonicalize(m)
            ik = Chem.MolToInchiKey(m)
            if ik and len(ik) >= 14:
                out.append(ik[:14])
        except Exception:
            continue
    return out


def _murcko_worker(smis: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    out: list[str] = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                out.append(f"BAD:{s}")
                continue
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            out.append(sc if sc else "ACYCLIC")
        except Exception:
            out.append(f"ERR:{s}")
    return out


def parallel_map_chunks(fn, items: list[str], n_workers: int = 10) -> list[str]:
    if not items:
        return []
    chunk = max(1, (len(items) + n_workers - 1) // n_workers)
    chunks = [items[i : i + chunk] for i in range(0, len(items), chunk)]
    out: list[str] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(fn, chunks):
            out.extend(res)
    return out


def build_blacklist(tier: str, s19_mols: pd.DataFrame) -> tuple[set[str], dict]:
    """Build exact Tier-{T,H,S} blacklist set (normalized keys + canonical tautomer ik14)."""
    t0 = time.time()
    bl_raw: set[str] = set()
    truth_smis: set[str] = set()
    counts: dict[str, int] = {}

    # 1. ALL 5,506 D2 holdout keys + inchikey14
    sp_d2 = pd.read_parquet(D2_SPLIT)
    ho = sp_d2[sp_d2["fold"] != "train"]
    k_ho = set(ho["key"].astype(str)) | set(ho["inchikey14"].astype(str))
    bl_raw |= k_ho
    counts["d2_holdout_key_ik14"] = len(k_ho)

    # 2. s19 blind_holdout + val1000
    k_bv = set(s19_mols.loc[s19_mols["split"].isin(["blind_holdout", "val1000"]), "key"].astype(str))
    bl_raw |= k_bv
    counts["s19_blind_val"] = len(k_bv)
    truth_smis |= set(s19_mols.loc[s19_mols["key"].astype(str).isin(k_ho | k_bv), "smiles"].dropna().astype(str))

    # 3. CV5.0 ruler truth keys (if present)
    if CV50_MOLS.exists():
        cv50_df = pd.read_parquet(CV50_MOLS)
        k_cv50 = set(cv50_df["molecule_id"].astype(str))
        bl_raw |= k_cv50
        counts["cv50_mols"] = len(k_cv50)
        if "truth_smiles" in cv50_df.columns:
            truth_smis |= set(cv50_df["truth_smiles"].dropna().astype(str))

    # 4. Four base panels (cb, hard, np1500, tof2k)
    panels = cv3.load_base_panels()
    for pn in ("cb", "hard", "np1500", "tof2k"):
        df = panels[pn]
        sub = df[df["label"] == 1] if tier == "T" else df
        ks: set[str] = set(sub["metric_key"].dropna().astype(str))
        for col in ("true_scorer_key", "true_key"):
            if col in sub.columns:
                ks |= set(sub[col].dropna().astype(str))
        bl_raw |= ks
        counts[f"panel_{pn}"] = len(ks)
        if "smiles" in df.columns:
            truth_smis |= set(df.loc[df["label"] == 1, "smiles"].dropna().astype(str))

    # 5. NP246 / NP250 panel
    np_panel = pd.read_parquet(NP_DIR / "panel.parquet")
    k_np = set(np_panel["molecule"].dropna().astype(str))
    if "smiles" in np_panel.columns:
        truth_smis |= set(np_panel["smiles"].dropna().astype(str))
    if tier == "S":
        mc = pd.read_parquet(NP_DIR / "main_candidates.parquet", columns=["molecule", "candidate_key"])
        pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet", columns=["molecule", "scorer_key"])
        k_np |= set(mc["molecule"].dropna().astype(str)) | set(mc["candidate_key"].dropna().astype(str))
        k_np |= set(pc["molecule"].dropna().astype(str)) | set(pc["scorer_key"].dropna().astype(str))
    bl_raw |= k_np
    counts["np246"] = len(k_np)

    # 6. sealed20
    f0_k = set(pd.read_parquet(F0_SPLIT)["key"].astype(str))
    s20_k = {k for k in (set(ho["key"].astype(str)) & f0_k) if is_sealed_key(k)}
    bl_raw |= s20_k
    counts["sealed20"] = len(s20_k)

    # 7. enp250 (enveda-np-examples from input/train.parquet)
    enp_tbl = pq.read_table(
        ROOT / "input/train.parquet",
        columns=["ingest_lib", "inchikey14", "normalized_smiles"],
        filters=[("ingest_lib", "==", "enveda-np-examples")],
    ).to_pandas()
    k_enp = set(enp_tbl["inchikey14"].dropna().astype(str))
    truth_smis |= set(enp_tbl["normalized_smiles"].dropna().astype(str))
    bl_raw |= k_enp
    counts["enp250"] = len(k_enp)

    # Normalize keys + add canonical tautomer ik14 of all truth smiles
    bl_norm = {norm_key(x) for x in bl_raw if x}
    bl_norm |= {str(x) for x in bl_raw if x}
    canon_iks = parallel_map_chunks(_canon14_worker, sorted(truth_smis), n_workers=10)
    bl_norm |= set(canon_iks)
    counts["canon14_truth_added"] = len(set(canon_iks))
    counts["total_union_keys"] = len(bl_norm)
    counts["build_s"] = round(time.time() - t0, 2)
    return bl_norm, counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=["T", "H", "S"], default="S")
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Load S19 molecules & spectra metadata
    s19_mols = pd.read_parquet(S19_CACHE / "molecules.parquet")
    s19_keys = s19_mols["key"].astype(str).to_numpy()
    s19_smis = s19_mols["smiles"].astype(str).to_numpy()
    s19_fms = s19_mols["formula"].astype(str).to_numpy()
    s19_mass = s19_mols["mass"].to_numpy(dtype=np.float64)
    M_s19 = len(s19_mols)

    bl_set, bl_counts = build_blacklist(args.tier, s19_mols)
    bl_sorted = sorted(bl_set)
    bl_sha = hashlib.sha256("\n".join(bl_sorted).encode("utf-8")).hexdigest()
    print(f"[S31 Blacklist Tier-{args.tier}] union={len(bl_set):,} sha={bl_sha[:12]} details={bl_counts}", flush=True)

    # 2. Filter pure-real spectra (lib_id not in {1: enveda-180, 2: enveda-np-examples})
    sp = np.load(S19_CACHE / "spec_idx.npz")
    sp_mid = sp["mol_idx"].astype(np.int32)
    sp_len = sp["lengths"].astype(np.int32)
    sp_aid = sp["adduct_id"].astype(np.int32)
    sp_lib = sp["lib_id"].astype(np.int32)
    sp_tims = sp["is_tims"].astype(np.int8)
    N_sp = len(sp_mid)
    meta = np.memmap(S19_CACHE / "meta.bin", dtype=np.float32, mode="r", shape=(N_sp, 18))

    real_mask = (sp_lib != 1) & (sp_lib != 2) & (sp_len >= 2)
    real_sids = np.flatnonzero(real_mask).astype(np.int32)
    real_mids_of_s = sp_mid[real_sids]

    # Build mol -> real_spec_ids CSR
    ord_r = np.argsort(real_mids_of_s, kind="mergesort")
    real_sids_s = real_sids[ord_r]
    real_mids_s = real_mids_of_s[ord_r]
    real_cnt = np.bincount(real_mids_s, minlength=M_s19)
    real_off = np.zeros(M_s19 + 1, dtype=np.int64)
    np.cumsum(real_cnt, out=real_off[1:])

    # Filter surviving pure-real s19 molecules against blacklist (both raw key & norm_key)
    s19_is_bl = np.array([(k in bl_set) or (norm_key(k) in bl_set) for k in s19_keys], dtype=bool)
    surv_s19 = np.flatnonzero((real_cnt > 0) & (~s19_is_bl)).astype(np.int32)
    print(
        f"[S31 Pure-Real] surviving s19 mols={len(surv_s19):,} | real spectra={int(real_cnt[surv_s19].sum()):,}",
        flush=True,
    )

    # 3. Load v2_pool metadata & packed 10,226-bit fingerprints
    pm = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    P_tot = len(pm)
    pm_key = pm["key"].astype(str).to_numpy()
    pm_norm = np.array([norm_key(k) for k in pm_key], dtype=object)
    pm_fm = pm["formula"].astype(str).to_numpy()
    pm_mass = pm["mass"].to_numpy(dtype=np.float64)
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")  # (710701, 1279) uint8
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # Fast 256-byte (2048-bit) fp slice in RAM (~180 MB) for ultra-fast Tanimoto regioisomer selection
    fp_256 = np.ascontiguousarray(pool_fp[:, :256])  # (710701, 256) uint8
    fp_256_u64 = fp_256.view(np.uint64)
    fp_256_bits = pop_lut[fp_256].sum(axis=1).astype(np.float32)

    pool_is_bl = np.array([(pm_key[i] in bl_set) or (pm_norm[i] in bl_set) for i in range(P_tot)], dtype=bool)
    clean_pool_mask = ~pool_is_bl
    clean_pool_idx = np.flatnonzero(clean_pool_mask).astype(np.int32)
    # pool_meta is already mass-sorted, verify and sort clean_pool_idx by mass
    mass_ord = np.argsort(pm_mass[clean_pool_idx], kind="mergesort")
    clean_pool_idx = clean_pool_idx[mass_ord]
    clean_pool_mass = pm_mass[clean_pool_idx]

    # Map key -> first clean pool_idx, and formula -> clean pool_idx array
    key_to_pool: dict[str, int] = {}
    fm_to_pool: dict[str, list[int]] = defaultdict(list)
    for pi in clean_pool_idx.tolist():
        k = pm_key[pi]
        if k not in key_to_pool:
            key_to_pool[k] = pi
        nk = pm_norm[pi]
        if nk not in key_to_pool:
            key_to_pool[nk] = pi
        fm = pm_fm[pi]
        if fm:
            fm_to_pool[fm].append(pi)
    fm_to_pool_arr: dict[str, np.ndarray] = {fm: np.asarray(lst, dtype=np.int32) for fm, lst in fm_to_pool.items()}
    print(
        f"[S31 Pool] clean_pool={len(clean_pool_idx):,} / {P_tot:,} | clean formulas={len(fm_to_pool_arr):,}",
        flush=True,
    )

    def tanimoto_to_q(q_pi: int, cand_pis: np.ndarray) -> np.ndarray:
        inter = pop_lut[np.bitwise_and(fp_256_u64[cand_pis], fp_256_u64[q_pi]).view(np.uint8)].sum(axis=1).astype(np.float32)
        union = fp_256_bits[cand_pis] + fp_256_bits[q_pi] - inter
        return inter / np.maximum(union, 1.0)

    def select_real_specs(mi: int, max_specs: int = 4) -> tuple[list[int], bool, bool, bool]:
        s0, s1 = int(real_off[mi]), int(real_off[mi + 1])
        sids = real_sids_s[s0:s1].tolist()
        if not sids:
            return [], False, False, False
        tims_sids = [s for s in sids if int(sp_tims[s]) > 0]
        use = tims_sids if len(tims_sids) >= 2 else sids
        aids = [int(sp_aid[s]) for s in use]
        pols = [1 if float(meta[s, 7]) >= 0.0 else -1 for s in use]
        ces = [float(meta[s, 2]) * 100.0 for s in use]
        bpis = [(float(meta[s, 8]) * 8.0) if float(meta[s, 9]) > 0.5 else 0.0 for s in use]
        sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=max_specs, rng=None)
        chosen = [use[j] for j in sel]
        has_pos = any(float(meta[s, 7]) >= 0.0 for s in chosen)
        has_neg = any(float(meta[s, 7]) < 0.0 for s in chosen)
        is_tims = any(int(sp_tims[s]) > 0 for s in chosen)
        return chosen, has_pos, has_neg, is_tims

    # 4. Build realistic mixed-formula K=16..25 slates for all surviving pure-real molecules in v2_pool!
    t_sl = time.time()
    n_surv_in_pool = 0
    n_skip_small = 0
    meta_rows = []
    cand_pool_list: list[np.ndarray] = []
    cand_K_list: list[int] = []
    qspec_list: list[np.ndarray] = []
    qnspec_list: list[int] = []
    truth_pi_list: list[int] = []

    for mi in surv_s19.tolist():
        qk = s19_keys[mi]
        q_pi = key_to_pool.get(qk, key_to_pool.get(norm_key(qk), -1))
        if q_pi < 0:
            continue
        n_surv_in_pool += 1
        sids, has_pos, has_neg, is_tims = select_real_specs(mi, max_specs=4)
        if not sids:
            continue

        q_fm = pm_fm[q_pi]
        q_m = float(pm_mass[q_pi])
        q_nk = pm_norm[q_pi]
        K_tgt = int(rng.integers(16, 26))  # Uniform{16..25}
        sf_ratio_tgt = float(rng.uniform(0.75, 0.85))
        k_same_dec = max(0, int(round(sf_ratio_tgt * K_tgt)) - 1)

        used_keys = {pm_key[q_pi], q_nk}
        chosen_decs: list[int] = []

        # A. Same-formula decoys: 60% hard Tanimoto regioisomers + 40% random same-formula
        sf_all = fm_to_pool_arr.get(q_fm)
        if sf_all is not None and len(sf_all) > 1 and k_same_dec > 0:
            sf_cands = sf_all[(sf_all != q_pi)]
            # Deduplicate by norm_key and exclude truth
            if len(sf_cands) > 0:
                if len(sf_cands) > 400:
                    sf_cands = rng.choice(sf_cands, size=400, replace=False)
                tans = tanimoto_to_q(q_pi, sf_cands)
                # Prefer non-identical hard isomers (< 0.999) sorted descending
                ord_t = np.argsort(-tans, kind="mergesort")
                n_hard = int(round(0.60 * k_same_dec))
                picked_sf: list[int] = []
                # Hard regioisomers first
                for idx_t in ord_t:
                    pi_c = int(sf_cands[idx_t])
                    kc, nkc = pm_key[pi_c], pm_norm[pi_c]
                    if kc in used_keys or nkc in used_keys:
                        continue
                    used_keys.add(kc)
                    used_keys.add(nkc)
                    picked_sf.append(pi_c)
                    if len(picked_sf) >= n_hard:
                        break
                # Random same-formula remainder
                if len(picked_sf) < k_same_dec:
                    rem_ord = rng.permutation(len(sf_cands))
                    for idx_r in rem_ord:
                        pi_c = int(sf_cands[idx_r])
                        kc, nkc = pm_key[pi_c], pm_norm[pi_c]
                        if kc in used_keys or nkc in used_keys:
                            continue
                        used_keys.add(kc)
                        used_keys.add(nkc)
                        picked_sf.append(pi_c)
                        if len(picked_sf) >= k_same_dec:
                            break
                chosen_decs.extend(picked_sf)

        n_same_total = 1 + len(chosen_decs)
        k_cross_need = (K_tgt - 1) - len(chosen_decs)

        # B. Cross-formula ±10 ppm (±30 ppm fallback) isobaric/mass-defect decoys
        if k_cross_need > 0:
            picked_cf: list[int] = []
            for ppm in (10.0, 30.0, 80.0):
                tol = q_m * (ppm * 1e-6)
                lo = int(np.searchsorted(clean_pool_mass, q_m - tol, "left"))
                hi = int(np.searchsorted(clean_pool_mass, q_m + tol, "right"))
                if hi <= lo:
                    continue
                win = clean_pool_idx[lo:hi]
                # Filter cross-formula
                cf = win[pm_fm[win] != q_fm]
                if len(cf) == 0:
                    continue
                # Prioritize minimal mass-defect difference (isobaric traps!) + slight random jitter
                dm = np.abs(pm_mass[cf] - q_m)
                nom_diff = np.abs(np.round(pm_mass[cf]) - round(q_m))
                # Sort by (nominal_mass_mismatch, abs_mass_diff + small jitter)
                score_cf = nom_diff * 10.0 + dm + rng.uniform(0.0, tol * 0.25, size=len(cf))
                ord_cf = np.argsort(score_cf, kind="mergesort")
                for idx_c in ord_cf:
                    pi_c = int(cf[idx_c])
                    kc, nkc = pm_key[pi_c], pm_norm[pi_c]
                    if kc in used_keys or nkc in used_keys:
                        continue
                    used_keys.add(kc)
                    used_keys.add(nkc)
                    picked_cf.append(pi_c)
                    if len(picked_cf) >= k_cross_need:
                        break
                if len(picked_cf) >= k_cross_need:
                    break
            chosen_decs.extend(picked_cf)

        K_actual = 1 + len(chosen_decs)
        if K_actual < 8:
            n_skip_small += 1
            continue

        arr25 = np.full(25, -1, dtype=np.int32)
        arr25[0] = q_pi
        arr25[1:K_actual] = np.asarray(chosen_decs[:24], dtype=np.int32)

        sp4 = np.full(4, -1, dtype=np.int32)
        sp4[: len(sids)] = np.asarray(sids[:4], dtype=np.int32)

        cand_pool_list.append(arr25)
        cand_K_list.append(K_actual)
        qspec_list.append(sp4)
        qnspec_list.append(len(sids))
        truth_pi_list.append(q_pi)
        meta_rows.append(
            dict(
                slate_id=len(meta_rows),
                query_s19_mol_idx=int(mi),
                query_pool_idx=int(q_pi),
                query_key=str(pm_key[q_pi]),
                query_smiles=str(s19_smis[mi]),
                query_formula=str(q_fm),
                query_mass=float(q_m),
                K=int(K_actual),
                n_same_formula=int(n_same_total),
                same_formula_ratio=float(n_same_total / K_actual),
                has_pos=bool(has_pos),
                has_neg=bool(has_neg),
                is_tims=bool(is_tims),
                n_specs=int(len(sids)),
            )
        )

    print(
        f"[S31 Slates Built] n={len(meta_rows):,} (in_pool={n_surv_in_pool:,}, skipped_K<8={n_skip_small:,}) in {time.time()-t_sl:.1f}s",
        flush=True,
    )

    cand_pool_arr = np.stack(cand_pool_list, axis=0)
    cand_K_arr = np.asarray(cand_K_list, dtype=np.int16)
    qspec_arr = np.stack(qspec_list, axis=0)
    qnspec_arr = np.asarray(qnspec_list, dtype=np.int8)
    truth_pi_arr = np.asarray(truth_pi_list, dtype=np.int32)
    df = pd.DataFrame(meta_rows)

    # 5. HARD ZERO-LEAKAGE ASSERTION on ALL queries AND ALL decoys on disk!
    valid_pis = np.unique(cand_pool_arr[cand_pool_arr >= 0])
    used_all_keys = set(pm_key[valid_pis].tolist()) | set(pm_norm[valid_pis].tolist())
    leak_all = used_all_keys & bl_set
    assert len(leak_all) == 0, f"FATAL LEAKAGE DETECTED: {len(leak_all)} keys overlap Tier-{args.tier} blacklist!"
    if CV50_MOLS.exists():
        cv50_keys = set(pd.read_parquet(CV50_MOLS)["molecule_id"].astype(str))
        assert len(used_all_keys & cv50_keys) == 0, "FATAL LEAKAGE: overlap with CV5.0 molecules!"
    # Verify NO enveda-180 or enveda-np-examples spectra ever selected!
    valid_sids = qspec_arr[qspec_arr >= 0]
    assert not np.any((sp_lib[valid_sids] == 1) | (sp_lib[valid_sids] == 2)), "FATAL: e180/enp spectrum leaked!"
    print(f"[S31 Zero-Leak Assert] PASS! unique_pool_cands={len(valid_pis):,}, overlap_bl=0, overlap_e180_specs=0", flush=True)

    # 6. Bemis-Murcko scaffold-disjoint 60/20/20 split (train / dev 5-fold / reserved)
    t_sc = time.time()
    scafs = parallel_map_chunks(_murcko_worker, df["query_smiles"].tolist(), n_workers=11)
    prim_scafs = [
        (sc if sc != "ACYCLIC" else f"ACYCLIC_F:{fm}")
        for sc, fm in zip(scafs, df["query_formula"].tolist())
    ]
    df["murcko_scaf"] = prim_scafs

    scaf_to_rows: dict[str, list[int]] = defaultdict(list)
    for ri, sc in enumerate(prim_scafs):
        scaf_to_rows[sc].append(ri)

    clusters = list(scaf_to_rows.items())
    order_c = rng.permutation(len(clusters))
    N_tot = len(df)
    tgt_dev = int(round(0.20 * N_tot))
    tgt_res = int(round(0.20 * N_tot))

    split_arr = np.full(N_tot, "train", dtype=object)
    dev_rows: list[int] = []
    res_rows: list[int] = []
    dev_clusters: list[tuple[str, list[int]]] = []

    for ci in order_c:
        sc, ridxs = clusters[int(ci)]
        if len(dev_rows) < tgt_dev and (len(dev_rows) + len(ridxs) <= tgt_dev + 250):
            for r in ridxs:
                split_arr[r] = "dev"
            dev_rows.extend(ridxs)
            dev_clusters.append((sc, ridxs))
        elif len(res_rows) < tgt_res and (len(res_rows) + len(ridxs) <= tgt_res + 250):
            for r in ridxs:
                split_arr[r] = "reserved"
            res_rows.extend(ridxs)

    df["split"] = split_arr
    # Assign 5 nested scaffold-disjoint dev folds
    dev_fold_arr = np.full(N_tot, -1, dtype=np.int8)
    fold_cnt = [0] * 5
    for sc, ridxs in sorted(dev_clusters, key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(fold_cnt))
        for r in ridxs:
            dev_fold_arr[r] = f
        fold_cnt[f] += len(ridxs)
    df["dev_fold"] = dev_fold_arr

    # Assert strict scaffold disjointness!
    tr_sc = set(df.loc[df["split"] == "train", "murcko_scaf"])
    dv_sc = set(df.loc[df["split"] == "dev", "murcko_scaf"])
    rs_sc = set(df.loc[df["split"] == "reserved", "murcko_scaf"])
    assert len(tr_sc & dv_sc) == 0 and len(tr_sc & rs_sc) == 0 and len(dv_sc & rs_sc) == 0
    print(f"[S31 Scaffold Split] Computed in {time.time()-t_sc:.1f}s | counts={df['split'].value_counts().to_dict()}", flush=True)

    # 7. Save slates + manifest
    p_meta = OUT_DIR / f"slates_meta_tier{args.tier}.parquet"
    p_arr = OUT_DIR / f"slates_arrays_tier{args.tier}.npz"
    p_man = OUT_DIR / f"s31_slates_manifest_tier{args.tier}.json"
    df.to_parquet(p_meta, index=False)
    np.savez(
        p_arr,
        cand_pool_idx=cand_pool_arr,
        cand_K=cand_K_arr,
        query_spec_ids=qspec_arr,
        query_n_specs=qnspec_arr,
        truth_pool_idx=truth_pi_arr,
    )

    manifest = {
        "tier": args.tier,
        "seed": args.seed,
        "blacklist_sha256": bl_sha,
        "blacklist_counts": bl_counts,
        "n_slates_total": int(len(df)),
        "split_counts": df["split"].value_counts().to_dict(),
        "dev_fold_counts": fold_cnt,
        "mean_K": round(float(df["K"].mean()), 3),
        "frac_K_ge_16": round(float((df["K"] >= 16).mean()), 4),
        "frac_K_ge_20": round(float((df["K"] >= 20).mean()), 4),
        "mean_same_formula_ratio": round(float(df["same_formula_ratio"].mean()), 4),
        "median_same_formula_ratio": round(float(df["same_formula_ratio"].median()), 4),
        "n_with_neg": int(df["has_neg"].sum()),
        "n_neg_only": int((df["has_neg"] & (~df["has_pos"])).sum()),
        "n_tims": int(df["is_tims"].sum()),
        "unique_pool_candidates_used": int(len(valid_pis)),
        "zero_leakage_assertions": {
            "overlap_blacklist_queries_and_decoys": 0,
            "overlap_cv50_truth": 0,
            "overlap_e180_or_enp_spectra": 0,
            "scaffold_overlap_train_dev_reserved": 0,
            "cv42_manifest_sha256_untouched": EXPECTED_CV42_SHA,
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    p_man.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[S31 Slates] DONE:", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
