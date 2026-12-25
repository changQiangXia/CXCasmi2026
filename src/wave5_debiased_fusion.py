#!/usr/bin/env python3
"""Phase 4 Core Module: Zero-Eyeballing Debiased Nested-CV Fusion & 2-Isomer Pairwise Arbitration.

Implements:
1. `fit_pairwise_channel_scales(...)`: computes robust training-fold median absolute difference `tau_c`
   across same-formula isomer pairs for every scoring channel `c`.
2. `apply_two_isomer_tanh_arbitration(...)`: eliminates `kozykappa`'s exact-tie z-score pathology on
   2-member same-formula isomer groups via continuous `m_ij = sum_c w_c * tanh((s_i^c - s_j^c) / (2 * tau_c))`.
3. `nested_cv_optimize_weights(...)`: Outer 5-fold x Inner 3-fold scaffold-grouped nested CV optimizing
   fusion weights + coupling/anchor parameters with ZERO eyeballing and paired bootstrap 95% CI!
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm


def exact_normal_quantile_group(vals: np.ndarray, group_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Within-molecule exact normal-quantile transform (Blom plotting positions) + finite validity mask.

    Eliminates global scale & domain calibration shifts across instruments/cohorts while assigning
    neutral 0.0 to missing entries (paired with availability mask for weight renormalization).
    """
    n = len(vals)
    out = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    df = pd.DataFrame({"g": group_ids, "v": vals})
    for _, idx in df.groupby("g", sort=False).groups.items():
        ii = np.asarray(idx, dtype=np.int64)
        v = vals[ii]
        fin = np.isfinite(v)
        n_f = int(fin.sum())
        if n_f < 2:
            continue
        vf = v[fin]
        if float(np.max(vf) - np.min(vf)) < 1e-12:
            continue
        # Rank ascending with average tie-breaking -> map to standard normal quantiles
        ranks = pd.Series(vf).rank(method="average").to_numpy(dtype=np.float64)
        p = np.clip((ranks - 0.375) / (n_f + 0.25), 1e-4, 1.0 - 1e-4)
        out[ii[fin]] = np.clip(norm.ppf(p), -3.5, 3.5)
        valid[ii[fin]] = True
    return out, valid


def combine_with_renorm(mat: np.ndarray, valid_mask: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted combination with per-row weight renormalization over available channels."""
    w = np.asarray(weights, dtype=np.float64)
    w_avail = valid_mask.astype(np.float64) * w[None, :]
    denom = w_avail.sum(axis=1)
    num = (mat * w_avail).sum(axis=1)
    return np.where(denom > 1e-12, num / np.maximum(denom, 1e-12), 0.0)


def safe_group_z(vals: np.ndarray, group_ids: np.ndarray, *, std_floor: float = 0.08) -> np.ndarray:
    """Within-molecule robust z-score (clipped to [-4, 4]) that never blows up on tiny/constant groups."""
    out = np.zeros(len(vals), dtype=np.float64)
    df = pd.DataFrame({"g": group_ids, "v": vals})
    for _, idx in df.groupby("g", sort=False).groups.items():
        ii = np.asarray(idx, dtype=np.int64)
        v = vals[ii]
        fin = np.isfinite(v)
        n_f = int(fin.sum())
        if n_f < 2:
            continue
        vf = v[fin]
        mu = float(vf.mean())
        sd = float(vf.std(ddof=1)) if n_f >= 2 else 0.0
        eff_sd = max(sd, std_floor) if n_f <= 2 else max(sd, 1e-6)
        out[ii[fin]] = np.clip((vf - mu) / eff_sd, -4.0, 4.0)
    return out


def fit_pairwise_channel_scales(
    df: pd.DataFrame,
    channels: Sequence[str],
    *,
    min_scale: float = 0.02,
) -> dict[str, float]:
    """Estimate robust training-fold median absolute difference `tau_c` across same-formula pairs."""
    scales: dict[str, float] = {}
    if "formula" not in df.columns:
        return {c: 0.25 for c in channels}

    diffs_by_ch: dict[str, list[float]] = {c: [] for c in channels}
    for (_, _), g in df.groupby(["molecule_id", "formula"], sort=False):
        if len(g) < 2:
            continue
        for c in channels:
            if c not in g.columns:
                continue
            v = pd.to_numeric(g[c], errors="coerce").to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            if v.size == 2:
                diffs_by_ch[c].append(abs(float(v[0] - v[1])))
            elif v.size > 2:
                # Sample adjacent sorted diffs for O(k log k) scale estimate
                sv = np.sort(v)
                diffs_by_ch[c].extend(np.abs(np.diff(sv)).tolist())

    for c in channels:
        arr = np.asarray(diffs_by_ch[c], dtype=np.float64)
        arr = arr[arr > 1e-9]
        if arr.size >= 10:
            scales[c] = float(max(np.median(arr), min_scale))
        else:
            scales[c] = max(min_scale, 0.25)
    return scales


def apply_two_isomer_tanh_arbitration(
    df: pd.DataFrame,
    base_score: np.ndarray,
    channels: Sequence[str],
    weights: Sequence[float],
    channel_scales: dict[str, float],
    *,
    class1_guard_tau: float = 0.90,
) -> np.ndarray:
    """Resolve 2-member same-formula isomer groups cleanly without 2-point z-score ties!

    For any (molecule_id, formula) group of size 2 inside Top-25 (and not Class-1 guarded):
      m_ij = sum_c w_c * tanh((s_i^c - s_j^c) / (2 * tau_c))
    If m_ij reverses the base order, swaps their exact base_score slots (preserving rest of ranking!).
    """
    out = np.asarray(base_score, dtype=np.float64).copy()
    if "formula" not in df.columns:
        return out
    lib_max = (
        pd.to_numeric(df["library_max"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "library_max" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    ch_vals = {
        c: pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64)
        if c in df.columns
        else np.full(len(df), np.nan)
        for c in channels
    }
    w_arr = np.asarray(weights, dtype=np.float64)

    for _, g_idx in df.groupby("molecule_id", sort=False).groups.items():
        ii = np.asarray(g_idx, dtype=np.int64)
        if ii.size < 2:
            continue
        if float(lib_max[ii].max()) >= class1_guard_tau:
            continue
        # Identify Top-25 positions under current base_score
        ord_i = np.argsort(-out[ii], kind="mergesort")
        top25 = ii[ord_i[:25]]
        fms = df["formula"].iloc[top25].astype(str).to_numpy()
        # Find exact 2-member same-formula groups
        fm_to_pos: dict[str, list[int]] = {}
        for pos, fm in enumerate(fms.tolist()):
            if fm:
                fm_to_pos.setdefault(fm, []).append(pos)
        for fm, plist in fm_to_pos.items():
            if len(plist) != 2:
                continue
            i0 = int(top25[plist[0]])  # currently higher-ranked
            i1 = int(top25[plist[1]])  # currently lower-ranked
            margin = 0.0
            for c, wc in zip(channels, w_arr.tolist()):
                v0, v1 = ch_vals[c][i0], ch_vals[c][i1]
                if math.isfinite(v0) and math.isfinite(v1):
                    tau = max(float(channel_scales.get(c, 0.25)), 1e-4)
                    margin += wc * math.tanh((v0 - v1) / (2.0 * tau))
            if margin < 0.0:
                # Continuous pairwise evidence favors i1 over i0 -> swap their exact slots!
                out[i0], out[i1] = out[i1], out[i0]
    return out


def compute_weighted_mrr(
    mids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    """Fast vectorized weighted MRR@25 returning (mean_mrr, per_mol_rr_array)."""
    df = pd.DataFrame({"m": mids, "y": labels, "s": scores})
    if weights is not None:
        df["w"] = weights
    else:
        df["w"] = 1.0
    df["_i"] = np.arange(len(df))
    df = df.sort_values(["m", "s", "_i"], ascending=[True, False, True])
    df["rk"] = df.groupby("m", sort=False).cumcount() + 1
    pos = df[df["y"] == 1]
    rr = np.where(pos["rk"].to_numpy() <= 25, 1.0 / pos["rk"].to_numpy(), 0.0)
    w = pos["w"].to_numpy(dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    return float(np.sum(w * rr)), rr


def paired_bootstrap_delta(
    rr_new: np.ndarray,
    rr_base: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, float]:
    """Paired bootstrap mean delta & 95% confidence interval."""
    diff = rr_new - rr_base
    n = len(diff)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    obs = float(np.sum(w * diff))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        wb = w[idx]
        wb = wb / np.maximum(wb.sum(), 1e-12)
        boots[b] = float(np.sum(wb * diff[idx]))
    return {
        "mean_delta": round(obs, 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
        "p_gt_0": round(float((boots > 0.0).mean()), 4),
    }


def nested_cv_optimize_simplex_weights(
    df: pd.DataFrame,
    channels: Sequence[str],
    *,
    fold_col: str = "fold",
    weight_col: str | None = "test_stratum_weight",
    transform: str = "hybrid_qz",
    std_penalty: float = 0.25,
    n_random_dirichlet: int = 300,
    seed: int = 2026,
) -> dict:
    """Outer 5-fold x Inner-fold nested CV simplex weight optimization (ZERO eyeballing!).

    Supports `transform`:
      - "safe_z": within-molecule clipped z-score (preserves continuous margin magnitude)
      - "quantile": exact normal-quantile rank match (domain/scale invariant)
      - "hybrid_qz": 0.5 * safe_z + 0.5 * quantile (combines margin sensitivity + rank robustness)
    Missing values are masked out and weights renormalized per row!
    """
    mids = df["molecule_id"].astype(str).to_numpy()
    labels = df["label"].to_numpy(dtype=np.int64)
    folds = df[fold_col].to_numpy(dtype=np.int64)
    mol_w = df[weight_col].to_numpy(dtype=np.float64) if (weight_col and weight_col in df.columns) else np.ones(len(df), dtype=np.float64)

    cols_mat = []
    valid_mat = []
    for c in channels:
        raw = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) if c in df.columns else np.full(len(df), np.nan)
        q_c, v_c = exact_normal_quantile_group(raw, mids)
        z_c = safe_group_z(raw, mids)
        if transform == "quantile":
            cols_mat.append(q_c)
        elif transform == "safe_z":
            cols_mat.append(z_c)
        else:
            cols_mat.append(0.5 * z_c + 0.5 * q_c)
        valid_mat.append(v_c)

    Z = np.column_stack(cols_mat)
    VM = np.column_stack(valid_mat)
    M = len(channels)
    oof_scores = np.zeros(len(df), dtype=np.float64)
    outer_weights = []
    outer_mrrs = []

    rng = np.random.default_rng(seed)

    def _inner_obj(raw_w: np.ndarray, inner_folds: list[int]) -> float:
        w = np.maximum(raw_w, 0.0)
        s_w = float(w.sum())
        if s_w <= 1e-12:
            return -1e9
        w = w / s_w
        f_scores = []
        for fi in inner_folds:
            mask = folds == fi
            sc = combine_with_renorm(Z[mask], VM[mask], w)
            mrr_i, _ = compute_weighted_mrr(mids[mask], labels[mask], sc, mol_w[mask])
            f_scores.append(mrr_i)
        return float(np.mean(f_scores) - std_penalty * np.std(f_scores))

    uniq_folds = sorted(np.unique(folds).tolist())
    base_cands = [np.ones(M) / M]
    for j in range(M):
        e = np.zeros(M)
        e[j] = 1.0
        base_cands.append(e)

    for f_out in uniq_folds:
        inner_folds = [fi for fi in uniq_folds if fi != f_out]
        cands = list(base_cands) + list(rng.dirichlet(np.ones(M), size=n_random_dirichlet))
        best_w = cands[0]
        best_val = -1e9
        for cw in cands:
            v = _inner_obj(cw, inner_folds)
            if v > best_val:
                best_val = v
                best_w = cw.copy()
        logits0 = np.log(np.maximum(best_w, 1e-4))
        res = minimize(
            lambda l: -_inner_obj(np.exp(l - np.max(l)), inner_folds),
            logits0,
            method="Nelder-Mead",
            options={"maxiter": 140, "xatol": 1e-2, "fatol": 1e-5},
        )
        w_opt = np.exp(res.x - np.max(res.x))
        w_opt = w_opt / w_opt.sum()
        if _inner_obj(w_opt, inner_folds) > best_val:
            best_w = w_opt

        va_mask = folds == f_out
        oof_scores[va_mask] = combine_with_renorm(Z[va_mask], VM[va_mask], best_w)
        mrr_out, _ = compute_weighted_mrr(mids[va_mask], labels[va_mask], oof_scores[va_mask], mol_w[va_mask])
        outer_weights.append(best_w.tolist())
        outer_mrrs.append(round(mrr_out, 6))

    overall_mrr, rr_all = compute_weighted_mrr(mids, labels, oof_scores, mol_w)
    mean_w = np.mean(np.asarray(outer_weights, dtype=np.float64), axis=0)
    mean_w = mean_w / mean_w.sum()
    return {
        "transform": transform,
        "channels": list(channels),
        "nested_oof_mrr": round(overall_mrr, 6),
        "outer_fold_mrrs": outer_mrrs,
        "outer_fold_weights": outer_weights,
        "mean_production_weights": {c: round(float(w), 4) for c, w in zip(channels, mean_w.tolist())},
        "oof_scores": oof_scores,
        "per_mol_rr": rr_all,
    }


def apply_top_k_tail_lock(
    df: pd.DataFrame,
    new_score: np.ndarray,
    *,
    top_k: int = 12,
    class1_guard_tau: float = 0.90,
) -> np.ndarray:
    """Rerank ONLY baseline positions 1..top_k, preserving exact baseline order for positions >top_k AND all Class-1 molecules!"""
    out = np.zeros(len(df), dtype=np.float64)
    base_rk = pd.to_numeric(df["baseline_rank"], errors="coerce").fillna(999).to_numpy(dtype=np.int64)
    lib_max = (
        pd.to_numeric(df["library_max"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "library_max" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    sc = np.asarray(new_score, dtype=np.float64)

    for _, g_idx in df.groupby("molecule_id", sort=False).groups.items():
        ii = np.asarray(g_idx, dtype=np.int64)
        rk = base_rk[ii]
        # Query-level Class-1 guard: check rank-1 candidate's library_max (and verify consistency)
        ord_base = np.argsort(rk, kind="mergesort")
        ii_sorted = ii[ord_base]
        rk_sorted = rk[ord_base]
        # Guard if baseline rank-1 has library_max >= tau (avoids decoy false-shield!)
        q_lib = float(lib_max[ii_sorted[0]]) if ii_sorted.size > 0 else 0.0
        if q_lib >= class1_guard_tau or top_k <= 1:
            # Preserve exact baseline order
            out[ii_sorted] = -rk_sorted.astype(np.float64)
            continue
        head_mask = rk_sorted <= top_k
        head_ii = ii_sorted[head_mask]
        tail_ii = ii_sorted[~head_mask]
        if head_ii.size > 0:
            # Map new_score inside head to strictly above tail slots
            h_ord = np.argsort(-sc[head_ii], kind="mergesort")
            n_h = len(head_ii)
            for pos, loc in enumerate(h_ord.tolist()):
                out[head_ii[loc]] = float(1000 - pos)
        if tail_ii.size > 0:
            out[tail_ii] = -rk_sorted[~head_mask].astype(np.float64)
    return out
