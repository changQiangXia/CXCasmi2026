#!/usr/bin/env python3
"""Mainline 3 Safety-Net: 4-Param Ultra-Lean PoE on Frozen Zero-Leakage `CV5.0` (0 GPU, 5-Fold Murcko GroupKFold).

Fits ONLY 4 parameters via L-BFGS-B with ListNet softmax-CE + Ridge anchors on `CV5.0` (`n=1,101`):
  score(c) = alpha * (-log(rank_parent(c) + 2)) + delta_r1 * 1[rank_parent(c)==1]
           + beta_1 * z_D2(c) + beta_2 * z_DNX(c)

Uses 5-fold Murcko-scaffold GroupKFold + structure-clustered paired bootstrap (10,000 draws, seed 20261206).
Strictly READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
CV50_DIR = ROOT / "experiments/cv50_ruler"
OUT_DIR = ROOT / "experiments/cv50_poe"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def znorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    m = np.nanmean(v)
    v = np.where(np.isfinite(v), v, m)
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / max(sd, 1e-6)


def make_murcko_folds(mols_df: pd.DataFrame, n_folds: int = 5) -> dict[str, int]:
    scaf_to_mids: dict[str, list[str]] = {}
    for r in mols_df.itertuples(index=False):
        sc = str(r.murcko_scaf)
        scaf_to_mids.setdefault(sc, []).append(str(r.molecule_id))
    counts = [0] * n_folds
    mid_to_fold: dict[str, int] = {}
    for sc, mids in sorted(scaf_to_mids.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(counts))
        for m in mids:
            mid_to_fold[m] = f
        counts[f] += len(mids)
    return mid_to_fold


def fit_poe(slates: list[dict], lam_a: float = 0.1, lam_d: float = 2.0, lam_b: float = 1.0) -> np.ndarray:
    """L-BFGS-B analytic gradient ListNet softmax-CE over 4 params [alpha, delta_r1, beta_d2, beta_dnx]."""
    valid_sl = [s for s in slates if s["t_idx"] >= 0]
    w0 = np.array([1.0, 0.5, 0.5, 0.5], dtype=np.float64)
    lam = np.array([lam_a, lam_d, lam_b, lam_b], dtype=np.float64)
    anchor = np.array([1.0, 0.5, 0.0, 0.0], dtype=np.float64)

    def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        n = len(valid_sl)
        loss = 0.0
        grad = np.zeros_like(w)
        for s in valid_sl:
            X = s["X"]  # (K, 4)
            t = s["t_idx"]
            sc = X @ w
            sc -= sc.max()
            ex = np.exp(sc)
            p = ex / ex.sum()
            loss += -np.log(max(p[t], 1e-15))
            diff = p
            diff[t] -= 1.0
            grad += X.T @ diff
        loss /= max(n, 1)
        grad /= max(n, 1)
        reg = 0.5 * float(np.sum(lam * ((w - anchor) ** 2)))
        grad += lam * (w - anchor)
        return loss + reg, grad

    res = minimize(obj_and_grad, w0, jac=True, method="L-BFGS-B")
    return res.x


def rr_from_scores(slates: list[dict], scores_list: list[np.ndarray]) -> np.ndarray:
    rrs = np.zeros(len(slates), dtype=np.float64)
    for i, (s, sc) in enumerate(zip(slates, scores_list)):
        t = s["t_idx"]
        if t < 0:
            continue
        ord_c = np.argsort(-sc, kind="mergesort")
        rk = int(np.flatnonzero(ord_c == t)[0]) + 1
        rrs[i] = 1.0 / rk
    return rrs


def cluster_boot_ci(delta: np.ndarray, clusters: list[str], n_boot: int = 10000, seed: int = 20261206) -> dict:
    c_map: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        c_map.setdefault(c, []).append(i)
    grp_sums = np.array([float(delta[idxs].sum()) for idxs in c_map.values()], dtype=np.float64)
    grp_ns = np.array([len(idxs) for idxs in c_map.values()], dtype=np.float64)
    G = len(grp_sums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    draws = grp_sums[idx].sum(axis=1) / grp_ns[idx].sum(axis=1)
    return {
        "mean": round(float(delta.mean()), 5),
        "ci_lo_95": round(float(np.percentile(draws, 2.5)), 5),
        "ci_hi_95": round(float(np.percentile(draws, 97.5)), 5),
        "p_gt_0": round(float((draws > 0.0).mean()), 4),
    }


def main() -> None:
    t0 = time.time()
    sl_df = pd.read_parquet(CV50_DIR / "cv50_top25_slates.parquet")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    slates = []
    for mid, g in sl_df.groupby("molecule_id", sort=True):
        mid = str(mid)
        rks = g["fpnet_rank"].to_numpy(dtype=np.float64)
        f_rk = -np.log(rks + 2.0)
        f_r1 = (rks == 1.0).astype(np.float64)
        z_d2 = znorm(g["d2_ll_fp32"].to_numpy(dtype=np.float64))
        z_dnx = znorm(g["dnx_2seed_fp32"].to_numpy(dtype=np.float64))
        X = np.stack([f_rk, f_r1, z_d2, z_dnx], axis=1)
        lbl = g["label"].to_numpy(dtype=np.int64)
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        slates.append(
            dict(
                mid=mid,
                fold=mid_to_fold[mid],
                scaf=mid_to_scaf[mid],
                X=X,
                t_idx=t_idx,
                fpnet=g["fpnet_f0_ll"].to_numpy(dtype=np.float64),
                d2=g["d2_ll_fp32"].to_numpy(dtype=np.float64),
                dnx=g["dnx_2seed_fp32"].to_numpy(dtype=np.float64),
                polarity=str(g["polarity"].iloc[0]),
            )
        )

    oof_poe_scores = [None] * len(slates)
    fold_ws = []
    for f in range(5):
        tr = [s for s in slates if s["fold"] != f]
        w = fit_poe(tr)
        fold_ws.append(w.tolist())
        for i, s in enumerate(slates):
            if s["fold"] == f:
                oof_poe_scores[i] = s["X"] @ w

    rr_f0 = rr_from_scores(slates, [s["fpnet"] for s in slates])
    rr_d2 = rr_from_scores(slates, [s["d2"] for s in slates])
    rr_dnx = rr_from_scores(slates, [s["dnx"] for s in slates])
    rr_poe = rr_from_scores(slates, oof_poe_scores)
    clusters = [s["scaf"] for s in slates]

    res = {
        "n_cv50": len(slates),
        "standalone_mrr25": {
            "fpnet_f0": round(float(rr_f0.mean()), 5),
            "d2": round(float(rr_d2.mean()), 5),
            "dnx": round(float(rr_dnx.mean()), 5),
            "oof_poe_4param": round(float(rr_poe.mean()), 5),
        },
        "oof_poe_vs_fpnet_boot": cluster_boot_ci(rr_poe - rr_f0, clusters),
        "oof_poe_vs_d2_boot": cluster_boot_ci(rr_poe - rr_d2, clusters),
        "oof_poe_vs_dnx_boot": cluster_boot_ci(rr_poe - rr_dnx, clusters),
        "mean_weights": [round(float(x), 4) for x in np.mean(fold_ws, axis=0)],
        "weight_names": ["alpha_neg_log_rank", "delta_r1", "beta_z_d2", "beta_z_dnx"],
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "cv50_ultra_lean_poe_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
