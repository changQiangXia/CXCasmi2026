#!/usr/bin/env python3
"""
Track 1C (HEAVY RECALL@25 CEILING BREAKER — PURE DOWNSTREAM, ZERO Outer[7] TOUCH!):
Full-Pool (`v2_pool 710k` + `PubChemLite 386k`) Mass-Window Rescue via Per-CE `D2 + DNX (CE-LCB)`
evaluated strictly zero-leakage on World 3 (`CV5.0`, n=1,101)!

Tests whether scanning ALL mass-window candidates in precomputed `pool_fp.npy` + `pubchemlite_fp.npy`
purely downstream (using ONLY query-measured `q_nm` from `cv50_molecules.parquet`, ZERO truth leakage!)
breaks the FPNet Top-25 Recall ceiling on CV5.0's 242 misses, and measures:
  1. Pure Recall@25 jump (`859 -> ???` out of 1,101)
  2. Exact rescued truths vs displaced truths across `m in {1, 2, 3, 5, 8}` bottom-slot replacements
  3. Exact MRR@25 jump (both Rank-1 pinned AND Rank-1 unlocked!)
  4. Strict matched-spectrum shuffle negative control!
  5. Wall-clock GPU timing for 400 molecules!
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from scripts.eval_s34_perce_elhead_pilot import (
    ce_to_bin,
    load_np246_and_cv50_spectra,
    mrr_from_scores,
    run_d2_dnx_per_spectrum,
    znorm,
)
from src.wave10_pubchem_d2_dnx import (
    EXPECTED_DNX_SEED42_SHA256,
    EXPECTED_DNX_SEED1337_SHA256,
    load_dreams_nx_adapter,
)

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
POOL_DIR = DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
PCL_DIR = DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-pubchemlite-cc0-candidate-fingerprints"
OUT_JSON = ROOT / "experiments/s34_research/track1c_fullpool_rescue_cv50.json"


def unpack_fp(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8 and arr.shape[1] != 10226:
        return np.unpackbits(arr, axis=1)[:, :10226].astype(np.float32)
    return arr.astype(np.float32)


def exact_d2_ll(Z_mat: np.ndarray, FP_cand: np.ndarray) -> np.ndarray:
    sp = np.logaddexp(0.0, Z_mat).sum(axis=1, keepdims=True)
    return (Z_mat @ FP_cand.T) - sp


def score_candidates_ce_lcb(
    FP_c: np.ndarray,
    M42_c: np.ndarray,
    M13_c: np.ndarray,
    res_gpu: dict,
    mid: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (prod_blend_raw, ce_lcb_score, d2_hyb_raw, dnx_hyb_raw) for candidates."""
    info = res_gpu["by_mid"][mid]
    s_idx = info["s_idx"]
    s_meta = info["s_meta"]
    m_idx = info["m_idx"]

    d2_s_mat = exact_d2_ll(res_gpu["Zs"][s_idx], FP_c)
    d2_m_mat = exact_d2_ll(res_gpu["Zm"][m_idx], FP_c)
    d2_prod = 0.5 * (d2_s_mat.mean(axis=0) + d2_m_mat.mean(axis=0))
    d2_m_mean = d2_m_mat.mean(axis=0)

    dnx_s_mat = 0.5 * (res_gpu["Ns42_s"][s_idx] @ M42_c.T + res_gpu["Ns13_s"][s_idx] @ M13_c.T)
    dnx_m_mat = 0.5 * (res_gpu["Ns42_m"][m_idx] @ M42_c.T + res_gpu["Ns13_m"][m_idx] @ M13_c.T)
    dnx_prod = dnx_m_mat.mean(axis=0)

    grp_map = defaultdict(list)
    for li, (md, ceb, _) in enumerate(s_meta):
        grp_map[(md, ceb)].append(li)
    d2_ce_vecs = np.stack([d2_s_mat[idxs].mean(axis=0) for idxs in grp_map.values()], axis=0)
    dnx_ce_vecs = np.stack([dnx_s_mat[idxs].mean(axis=0) for idxs in grp_map.values()], axis=0)

    d2_ce_z = np.stack([znorm(v) for v in d2_ce_vecs], axis=0)
    dnx_ce_z = np.stack([znorm(v) for v in dnx_ce_vecs], axis=0)

    d2_lcb = 0.5 * znorm(d2_m_mean) + 0.5 * (d2_ce_z.mean(axis=0) - 0.25 * d2_ce_z.std(axis=0))
    dnx_lcb = 0.5 * znorm(dnx_prod) + 0.5 * (dnx_ce_z.mean(axis=0) - 0.25 * dnx_ce_z.std(axis=0))
    ce_lcb = znorm(d2_lcb) + 0.50 * znorm(dnx_lcb)
    prod = znorm(d2_prod) + 0.50 * znorm(dnx_prod)
    return prod, ce_lcb, d2_prod


@torch.inference_mode()
def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    # 1. Load CV5.0 molecules, slates, and spectra
    m50 = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    s50 = pd.read_parquet(CV50_SLATES)
    _, _, _, cv50_specs = load_np246_and_cv50_spectra()
    res_gpu = run_d2_dnx_per_spectrum(cv50_specs, device="cuda")
    a42, a1337 = res_gpu["a42"], res_gpu["a1337"]

    # 2. Load precomputed v2_pool (`pool_meta.parquet` + `pool_fp.npy` mmap) & PubChemLite (`pubchemlite_fp.npy`)
    t1 = time.time()
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
    pool_mass = pool_meta["mass"].to_numpy(np.float64)
    pool_keys = pool_meta["key"].astype(str).to_numpy()
    pool_order = np.argsort(pool_mass, kind="mergesort")
    pool_mass_s = pool_mass[pool_order]
    print(f"[pool] Loaded v2_pool N={len(pool_meta):,}, fp_shape={pool_fp.shape} dtype={pool_fp.dtype} in {time.time()-t1:.1f}s", flush=True)

    # Load PubChemLite
    pcl_mass = np.load(PCL_DIR / "pubchemlite_mass.npy")
    pcl_fp = np.load(PCL_DIR / "pubchemlite_fp.npy", mmap_mode="r")
    with open(PCL_DIR / "pubchemlite_meta.pkl", "rb") as fh:
        pcl_meta = pickle.load(fh)
    pcl_keys = np.array([str(k)[:14] for k in pcl_meta["keys"]])
    pcl_order = np.argsort(pcl_mass, kind="mergesort")
    pcl_mass_s = pcl_mass[pcl_order]
    print(f"[pcl] Loaded PubChemLite N={len(pcl_keys):,}, fp_shape={pcl_fp.shape} dtype={pcl_fp.dtype}", flush=True)

    # Also build key -> truth_key lookup from cv50_molecules
    qnm_by_mid = dict(zip(m50["molecule_id"].astype(str), m50["q_nm"].astype(float)))
    fold_by_mid = dict(zip(m50["molecule_id"].astype(str), m50["fold"].astype(str)))
    # Note: in CV5.0, molecule_id IS the truth `key` (`cand_key` == `molecule_id` where label == 1!)
    groups = {str(k): g.sort_values("fpnet_rank").reset_index(drop=True) for k, g in s50.groupby("molecule_id", sort=False)}
    mids = sorted(set(groups.keys()) & set(res_gpu["mids"]))

    # Map pool key -> row index for fast FP lookup of existing slate candidates
    pool_key_to_row = {}
    for idx, k in enumerate(pool_keys):
        if k not in pool_key_to_row:
            pool_key_to_row[k] = idx

    # For each CV5.0 molecule, retrieve FULL mass-window union (v2_pool + PubChemLite, ±10 ppm, fallback ±30 ppm)
    t_scan = time.time()
    rng = np.random.default_rng(20261209)
    shuf_perm = rng.permutation(len(mids))

    # Store per-molecule scoring records for fast sweep of replacement budgets m in {1,2,3,5,8,12}
    records = []
    win_sizes = []
    win_truth_hits = 0
    base_r25_hits = 0
    base_fpnet_mrrs = []
    base_ce_lcb_mrrs = []

    for mi_pos, mid in enumerate(mids):
        g = groups[mid]
        qnm = qnm_by_mid[mid]
        base_keys = g["cand_key"].astype(str).tolist()
        base_lbls = g["label"].to_numpy(np.int64)
        base_set = set(base_keys)
        had_truth = int(base_lbls.sum() > 0)
        base_r25_hits += had_truth
        base_fpnet_mrrs.append(mrr_from_scores(-g["fpnet_rank"].to_numpy(np.float64), base_lbls))

        # Retrieve mass window from v2_pool (±10 ppm, fallback ±30 ppm)
        def get_win(mass_s, order, ppm):
            tol = max(qnm * ppm * 1e-6, 0.002)
            lo = int(np.searchsorted(mass_s, qnm - tol, side="left"))
            hi = int(np.searchsorted(mass_s, qnm + tol, side="right"))
            return order[lo:hi]

        p_rows = get_win(pool_mass_s, pool_order, 10.0)
        if len(p_rows) < 25:
            p_rows = get_win(pool_mass_s, pool_order, 30.0)
        pcl_rows = get_win(pcl_mass_s, pcl_order, 10.0)

        # Deduplicate by IK14 key: start with base25 in exact order, then add NEW candidates from v2_pool + PubChemLite!
        all_keys = []
        fp_rows_list = []
        seen = set()

        # First: base25
        valid_base = True
        for k in base_keys:
            r_idx = pool_key_to_row.get(k)
            if r_idx is None:
                valid_base = False
                break
            all_keys.append(k)
            fp_rows_list.append(pool_fp[r_idx])
            seen.add(k)
        if not valid_base:
            continue

        n_base = len(all_keys)
        # Add NEW v2_pool candidates in mass window
        for r_idx in p_rows:
            k = pool_keys[r_idx]
            if k not in seen:
                seen.add(k)
                all_keys.append(k)
                fp_rows_list.append(pool_fp[r_idx])
        # Add NEW PubChemLite candidates in mass window (if shape matches)
        if pcl_fp.shape[1] == pool_fp.shape[1]:
            for r_idx in pcl_rows:
                k = pcl_keys[r_idx]
                if k not in seen:
                    seen.add(k)
                    all_keys.append(k)
                    fp_rows_list.append(pcl_fp[r_idx])

        win_sizes.append(len(all_keys))
        # Ground-truth label: in CV5.0, truth key == mid! (verify consistency with base_lbls)
        all_lbls = np.array([1 if k == mid else 0 for k in all_keys], dtype=np.int64)
        # Ensure exact match with base_lbls on first n_base
        all_lbls[:n_base] = base_lbls
        if all_lbls.sum() > 0:
            win_truth_hits += 1

        # Unpack FP & encode with 2-seed DreamsNX on GPU
        FP_all = unpack_fp(np.stack(fp_rows_list, axis=0))
        t_fp = torch.from_numpy(FP_all).to(device="cuda", dtype=torch.float32)
        M42_all = a42.encode_mol(t_fp).cpu().numpy()
        M13_all = a1337.encode_mol(t_fp).cpu().numpy()

        # Score ALL candidates in mass window with Per-CE LCB + Prod
        prod_all, celcb_all, _ = score_candidates_ce_lcb(FP_all, M42_all, M13_all, res_gpu, mid)
        # Also score base25 alone with CE-LCB for apples-to-apples comparison
        _, celcb_base_only, _ = score_candidates_ce_lcb(FP_all[:n_base], M42_all[:n_base], M13_all[:n_base], res_gpu, mid)
        base_ce_lcb_mrrs.append(mrr_from_scores(celcb_base_only, base_lbls))

        # Matched shuffled-spectrum control on the same mass window
        sh_mid = mids[shuf_perm[mi_pos]]
        _, celcb_shuf, _ = score_candidates_ce_lcb(FP_all, M42_all, M13_all, res_gpu, sh_mid)

        records.append(dict(
            mid=mid, fold=fold_by_mid.get(mid, ""), n_base=n_base, n_total=len(all_keys),
            had_truth_base=had_truth, has_truth_win=int(all_lbls.sum() > 0),
            lbls=all_lbls, prod_all=prod_all, celcb_all=celcb_all,
            celcb_base=celcb_base_only, celcb_shuf=celcb_shuf,
        ))

    scan_s = time.time() - t_scan
    n_eval = len(records)
    print(
        f"\n[SCAN COMPLETE] n={n_eval} mols in {scan_s:.1f}s ({scan_s/n_eval*400:.1f}s per 400 mols!) | "
        f"med_win={int(np.median(win_sizes))} p90_win={int(np.percentile(win_sizes, 90))} | "
        f"base_R@25={base_r25_hits}/{n_eval} ({base_r25_hits/n_eval:.4f}) -> win_oracle_R={win_truth_hits}/{n_eval} ({win_truth_hits/n_eval:.4f})",
        flush=True,
    )

    # Sweep pure-downstream rescue strategies!
    def eval_strategy(score_key: str, m_replace: int, pin_r1: bool, full_rerank: bool = False, min_margin: float = -1e9):
        mrrs = []
        r25 = 0
        rescued = 0
        displaced = 0
        rescued_rks = []
        fold_mrrs = defaultdict(list)
        for rec in records:
            nb = rec["n_base"]
            lbls = rec["lbls"]
            sc = rec[score_key]
            sc_base = rec["celcb_base"]

            if full_rerank:
                # Full-pool top-25 directly by score (upper bound of pure D2+DNX retrieval!)
                order = np.argsort(-sc, kind="stable")[:25]
                if pin_r1:
                    r1 = int(np.argmax(sc_base))
                    rest = [i for i in order if i != r1][:24]
                    order = np.array([r1] + rest, dtype=np.int64)
            else:
                # Start from base25 ordered by celcb_base (exact S33-style base order)
                base_ord = np.argsort(-sc_base, kind="stable").tolist()
                if rec["n_total"] <= nb or m_replace <= 0:
                    order = np.array(base_ord[:25], dtype=np.int64)
                else:
                    # Pick top-m NEW candidates from indices [nb .. n_total-1]
                    new_sc = sc[nb:]
                    tail_cut = float(np.min(sc[base_ord[max(1, len(base_ord) - m_replace):]]))
                    new_ord = np.argsort(-new_sc, kind="stable")
                    picked = []
                    for j in new_ord:
                        if float(new_sc[j]) >= tail_cut + min_margin:
                            picked.append(nb + int(j))
                        if len(picked) == m_replace:
                            break
                    k_in = len(picked)
                    if k_in == 0:
                        order = np.array(base_ord[:25], dtype=np.int64)
                    else:
                        keep = base_ord[: max(1, len(base_ord) - k_in)]
                        cand25 = keep + picked
                        # Rerank cand25 by sc (pinning base_ord[0] if pin_r1)
                        if pin_r1:
                            r1 = cand25[0]
                            tail_c = cand25[1:]
                            tail_c.sort(key=lambda idx: -float(sc[idx]))
                            order = np.array([r1] + tail_c, dtype=np.int64)
                        else:
                            cand25.sort(key=lambda idx: -float(sc[idx]))
                            order = np.array(cand25, dtype=np.int64)

            hit_lbls = lbls[order]
            has_t_new = int(hit_lbls.sum() > 0)
            r25 += has_t_new
            if (not rec["had_truth_base"]) and has_t_new:
                rescued += 1
                rescued_rks.append(int(np.argmax(hit_lbls)) + 1)
            if rec["had_truth_base"] and (not has_t_new):
                displaced += 1
            m = 0.0
            for rk, y in enumerate(hit_lbls):
                if y == 1:
                    m = 1.0 / (rk + 1)
                    break
            mrrs.append(m)
            fold_mrrs[rec["fold"]].append(m)

        mu = float(np.mean(mrrs))
        return dict(
            mrr=round(mu, 5),
            r25_hits=r25,
            r25_rate=round(r25 / n_eval, 4),
            rescued=rescued,
            displaced=displaced,
            med_resc_rank=round(float(np.median(rescued_rks)), 1) if rescued_rks else None,
            folds={k: round(float(np.mean(v)), 5) for k, v in sorted(fold_mrrs.items())},
        )

    base_celcb_mrr = float(np.mean(base_ce_lcb_mrrs))
    base_fpnet_mrr = float(np.mean(base_fpnet_mrrs))
    print(f"\n=== BASELINES (CV5.0 Top-25 only, n={n_eval}) ===")
    print(f"  FPNet_fold0 Top-25:           MRR={base_fpnet_mrr:.5f} | R@25={base_r25_hits}/{n_eval}")
    print(f"  CE-LCB (D2+DNX) Top-25 ONLY:  MRR={base_celcb_mrr:.5f} | R@25={base_r25_hits}/{n_eval}")

    sweeps = [
        ("01_tail_m2_pinR1_celcb",       dict(score_key="celcb_all",  m_replace=2,  pin_r1=True,  full_rerank=False, min_margin=0.0)),
        ("02_tail_m3_pinR1_celcb",       dict(score_key="celcb_all",  m_replace=3,  pin_r1=True,  full_rerank=False, min_margin=0.0)),
        ("03_tail_m5_pinR1_celcb",       dict(score_key="celcb_all",  m_replace=5,  pin_r1=True,  full_rerank=False, min_margin=0.0)),
        ("04_tail_m8_pinR1_celcb",       dict(score_key="celcb_all",  m_replace=8,  pin_r1=True,  full_rerank=False, min_margin=0.0)),
        ("05_tail_m5_freeR1_celcb",      dict(score_key="celcb_all",  m_replace=5,  pin_r1=False, full_rerank=False, min_margin=0.0)),
        ("06_tail_m8_freeR1_celcb",      dict(score_key="celcb_all",  m_replace=8,  pin_r1=False, full_rerank=False, min_margin=0.0)),
        ("07_tail_m5_pinR1_margin05",    dict(score_key="celcb_all",  m_replace=5,  pin_r1=True,  full_rerank=False, min_margin=0.5)),
        ("08_full_pool_top25_pinR1",     dict(score_key="celcb_all",  m_replace=25, pin_r1=True,  full_rerank=True)),
        ("09_full_pool_top25_freeR1",    dict(score_key="celcb_all",  m_replace=25, pin_r1=False, full_rerank=True)),
        ("10_full_pool_top25_PROD_free", dict(score_key="prod_all",   m_replace=25, pin_r1=False, full_rerank=True)),
        ("90_CTRL_SHUF_m5_pinR1",        dict(score_key="celcb_shuf", m_replace=5,  pin_r1=True,  full_rerank=False, min_margin=0.0)),
        ("91_CTRL_SHUF_full_freeR1",     dict(score_key="celcb_shuf", m_replace=25, pin_r1=False, full_rerank=True)),
    ]
    res_map = {}
    print("\n================ [TRACK 1C — PURE-DOWNSTREAM FULL-POOL RESCUE ON CV5.0] ================")
    for name, kw in sweeps:
        r = eval_strategy(**kw)
        r["delta_vs_base_celcb"] = round(r["mrr"] - base_celcb_mrr, 5)
        res_map[name] = r
        print(
            f"  {name:30s} | MRR={r['mrr']:.5f} ({r['delta_vs_base_celcb']:+.5f}) | "
            f"R@25={r['r25_hits']:4d}/{n_eval} ({r['r25_rate']:.4f}) | "
            f"resc=+{r['rescued']:3d} disp=-{r['displaced']:2d} med_rk={str(r['med_resc_rank']):>4s}",
            flush=True,
        )

    out = dict(
        n_eval=n_eval,
        scan_secs=round(scan_s, 2),
        secs_per_400_mols=round(scan_s / n_eval * 400, 2),
        base_fpnet_mrr=round(base_fpnet_mrr, 5),
        base_celcb_mrr=round(base_celcb_mrr, 5),
        base_r25_hits=base_r25_hits,
        win_oracle_hits=win_truth_hits,
        sweeps=res_map,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
