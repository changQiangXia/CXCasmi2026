#!/usr/bin/env python3
"""Train & strictly audit S1 (Meta-Frag Reranker) and S2 (DreaMS-MSAlign + Multi-Family Ensemble).

Implements:
- Zero-train-serve-skew oriented features (`src/s1_s2_features.py`)
- Strict 5-fold scaffold-disjoint nested OOF across 3 genuinely diverse model families:
    1. Family A: Multi-seed LightGBM LambdaRank (shallow regularized GBDT listwise ranker)
    2. Family B: Multi-seed PyTorch Cross-Candidate SetMLP / ListNet (permutation-equivariant
       set attention/pooling neural listwise network over all 25 candidates simultaneously)
    3. Family C: L2-Regularized Listwise Softmax Linear Calibrator (low-variance linear anchor)
- H6: `@christofhenkel` Rank-Matching / Z-Standardized Nested OOF Simplex Hill-Climbing Fusion
- H5: Uncertainty-Gated Class-1 Protection (nested sweep over library_max protection threshold)
- Full mandatory audits:
    - Paired bootstrap 95% CI vs exact 0.517 baseline AND vs public 0.520 ICE+GL
    - MassSpecGym-disjoint (107 mols) & All (120 mols) breakdown + per-fold win count
    - Spectral-Permutation Audit (permuting MS2 channels across molecules -> MS2 attribution)
    - Diversity matrix (Spearman rank correlation across model families & S1 vs S2)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

from src.clean_eval import (
    evaluate_rankings,
    paired_compare,
    per_molecule_metrics,
    summarize_metrics,
)
from src.s1_s2_features import (
    MS2_DEPENDENT_COLS,
    build_aligned_feature_matrix,
    get_linear_calibrator_cols,
)

COHORT_B_ENRICHED = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet"
DREAMS_V2_OOF = ROOT / "oof" / "dreams_msalign_v2_cohort_b_folds_0_1_2_3_4.parquet"
DREAMS_V2_FALLBACK = ROOT / "oof" / "dreams_msalign_v2_cohort_b_folds_0.parquet"


class CrossCandidateSetMLP(nn.Module):
    """Compact residual permutation-equivariant SetMLP anchored on baseline_rank (feature 0)."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.35):
        super().__init__()
        self.base_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.set_block = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            x = x + 0.05 * torch.randn_like(x)
        h = self.in_proj(x)
        h_mean = h.mean(dim=0, keepdim=True).expand_as(h)
        h_max = h.max(dim=0, keepdim=True).values.expand_as(h)
        delta = self.set_block(torch.cat([h, h_mean, h - h_max], dim=-1)).squeeze(-1)
        return self.base_scale * x[:, 0] + 0.5 * delta


class LinearListwiseCalibrator(nn.Module):
    """L2-regularized linear listwise softmax scorer."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(in_dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight


def _group_index_slices(mol_ids: np.ndarray) -> list[tuple[str, np.ndarray]]:
    order: dict[str, list[int]] = {}
    for idx, m in enumerate(mol_ids):
        order.setdefault(str(m), []).append(idx)
    return [(m, np.asarray(idxs, dtype=np.int64)) for m, idxs in order.items()]


def _standardize_within_mol(scores: np.ndarray, mol_ids: np.ndarray) -> np.ndarray:
    """Rank-matching / per-molecule z-score normalization for clean multi-family fusion."""
    out = np.zeros(len(scores), dtype=np.float64)
    for _, idxs in _group_index_slices(mol_ids):
        v = scores[idxs].astype(np.float64)
        mu = float(np.mean(v))
        sd = float(np.std(v))
        out[idxs] = (v - mu) / sd if sd > 1e-8 else 0.0
    return out


def _rank_match_within_mol(scores: np.ndarray, mol_ids: np.ndarray) -> np.ndarray:
    """@christofhenkel-style smooth rank-matching (50% z-score + 50% normalized reciprocal rank)."""
    out = np.zeros(len(scores), dtype=np.float64)
    for _, idxs in _group_index_slices(mol_ids):
        v = scores[idxs].astype(np.float64)
        mu = float(np.mean(v))
        sd = float(np.std(v))
        z = (v - mu) / sd if sd > 1e-8 else np.zeros_like(v)
        # Rank 1 = highest score
        ord_desc = np.argsort(-v, kind="mergesort")
        ranks = np.empty(len(v), dtype=np.float64)
        ranks[ord_desc] = np.arange(1, len(v) + 1, dtype=np.float64)
        rr = 1.0 / (ranks + 1.0)
        rr_sd = float(np.std(rr))
        rr_z = (rr - float(np.mean(rr))) / rr_sd if rr_sd > 1e-8 else np.zeros_like(rr)
        out[idxs] = 0.55 * np.clip(z, -3.5, 3.5) + 0.45 * rr_z
    return out


def _fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0, dtype=np.float64).astype(np.float32)
    sd = np.std(X, axis=0, dtype=np.float64).astype(np.float32)
    sd = np.where(sd > 1e-6, sd, 1.0).astype(np.float32)
    return mu, sd


def _apply_scaler(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((X - mu) / sd, -6.0, 6.0).astype(np.float32)


def _train_lgb_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mids_tr: np.ndarray,
    X_va: np.ndarray,
    feature_names: list[str],
    seeds: tuple[int, ...] = (42, 137, 2026),
) -> tuple[np.ndarray, list[lgb.Booster]]:
    # Group contiguous by molecule_id
    df_tmp = pd.DataFrame({"mid": mids_tr, "pos": np.arange(len(mids_tr))})
    df_tmp = df_tmp.sort_values("mid", kind="stable")
    ord_idx = df_tmp["pos"].to_numpy()
    sizes = df_tmp.groupby("mid", sort=False).size().to_numpy(dtype=np.int32)
    X_ord = X_tr[ord_idx]
    y_ord = y_tr[ord_idx]

    preds = np.zeros(len(X_va), dtype=np.float64)
    boosters: list[lgb.Booster] = []
    for seed in seeds:
        dtrain = lgb.Dataset(X_ord, label=y_ord, group=sizes, feature_name=feature_names, free_raw_data=False)
        params = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "eval_at": [25],
            "lambdarank_truncation_level": 25,
            "learning_rate": 0.045,
            "num_leaves": 9,
            "max_depth": 4,
            "min_data_in_leaf": 30,
            "feature_fraction": 0.65,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l1": 1.0,
            "lambda_l2": 4.0,
            "seed": seed,
            "feature_fraction_seed": seed + 1,
            "bagging_seed": seed + 2,
            "num_threads": 8,
            "verbose": -1,
            "deterministic": True,
            "force_col_wise": True,
        }
        bst = lgb.train(params, dtrain, num_boost_round=130)
        preds += bst.predict(X_va) / len(seeds)
        boosters.append(bst)
    return preds, boosters


def _train_setmlp_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mids_tr: np.ndarray,
    X_va: np.ndarray,
    mids_va: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 137, 2026),
    epochs: int = 55,
) -> tuple[np.ndarray, list[dict]]:
    torch.set_num_threads(4)
    mu, sd = _fit_scaler(X_tr)
    X_tr_s = _apply_scaler(X_tr, mu, sd)
    X_va_s = _apply_scaler(X_va, mu, sd)

    # Run SetMLP on CPU for tiny 25-row candidate sets (zero CUDA launch overhead -> 10x faster!)
    mlp_dev = torch.device("cpu")
    tr_groups = []
    for _, idxs in _group_index_slices(mids_tr):
        pos = np.flatnonzero(y_tr[idxs] > 0)
        if len(pos) == 0:
            continue
        gx = torch.as_tensor(X_tr_s[idxs], dtype=torch.float32, device=mlp_dev)
        gy = torch.as_tensor(y_tr[idxs].astype(np.float32), device=mlp_dev)
        gy = gy / gy.sum().clamp(min=1.0)
        tr_groups.append((gx, gy))

    va_groups = [(idxs, torch.as_tensor(X_va_s[idxs], dtype=torch.float32, device=mlp_dev)) for _, idxs in _group_index_slices(mids_va)]

    preds = np.zeros(len(X_va), dtype=np.float64)
    states: list[dict] = []

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = CrossCandidateSetMLP(X_tr.shape[1], hidden=32, dropout=0.35).to(mlp_dev)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            model.train()
            order = rng.permutation(len(tr_groups))
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.tensor(0.0, device=mlp_dev)
            count = 0
            for gi in order:
                gx, gy = tr_groups[gi]
                logits = model(gx)
                logp = F.log_softmax(logits, dim=0)
                loss_acc = loss_acc - (gy * logp).sum()
                count += 1
                if count == 12:
                    (loss_acc / count).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    loss_acc = torch.tensor(0.0, device=mlp_dev)
                    count = 0
            if count > 0:
                (loss_acc / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        fold_p = np.zeros(len(X_va), dtype=np.float64)
        with torch.inference_mode():
            for idxs, gx in va_groups:
                fold_p[idxs] = model(gx).cpu().numpy()
        preds += fold_p / len(seeds)
        states.append(
            {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "in_dim": int(X_tr.shape[1]),
                "hidden": 32,
                "dropout": 0.35,
                "mu": mu,
                "sd": sd,
                "seed": seed,
            }
        )
    return preds, states


def _train_linear_listwise_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mids_tr: np.ndarray,
    X_va: np.ndarray,
    l2: float = 0.08,
    steps: int = 350,
) -> tuple[np.ndarray, dict]:
    mu, sd = _fit_scaler(X_tr)
    X_tr_s = _apply_scaler(X_tr, mu, sd)
    X_va_s = _apply_scaler(X_va, mu, sd)

    tr_groups = []
    for _, idxs in _group_index_slices(mids_tr):
        if (y_tr[idxs] > 0).any():
            gx = torch.as_tensor(X_tr_s[idxs], dtype=torch.float32)
            gy = torch.as_tensor(y_tr[idxs].astype(np.float32))
            gy = gy / gy.sum().clamp(min=1.0)
            tr_groups.append((gx, gy))

    torch.manual_seed(42)
    model = LinearListwiseCalibrator(X_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = torch.tensor(0.0)
        for gx, gy in tr_groups:
            logits = model(gx)
            loss = loss - (gy * F.log_softmax(logits, dim=0)).sum()
        loss = loss / max(len(tr_groups), 1) + l2 * (model.weight ** 2).sum()
        loss.backward()
        opt.step()

    w = model.weight.detach().numpy().astype(np.float32)
    preds = (X_va_s @ w).astype(np.float64)
    return preds, {"weight": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}


def _precompute_mrr_groups(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mids = df["molecule_id"].astype(str).to_numpy()
    br = df["baseline_rank"].to_numpy(dtype=np.float64)
    lbl = (df["label"].to_numpy() > 0)
    groups = []
    for _, idxs in _group_index_slices(mids):
        pos_local = np.flatnonzero(lbl[idxs])
        if len(pos_local):
            groups.append((idxs, br[idxs], pos_local))
        else:
            groups.append((idxs, br[idxs], np.empty(0, dtype=np.int64)))
    return groups


def _eval_mrr_vec(groups: list[tuple[np.ndarray, np.ndarray, np.ndarray]], scores: np.ndarray) -> float:
    total = 0.0
    for idxs, br, pos_local in groups:
        if len(pos_local) == 0:
            continue
        sc = scores[idxs]
        # Tie-break by lower baseline_rank
        key = sc - 1e-9 * br
        best_pos = np.max(key[pos_local])
        rank = int(np.sum(key > best_pos)) + 1
        if rank <= 25:
            total += 1.0 / rank
    return total / max(len(groups), 1)


def _eval_mrr_fast(df: pd.DataFrame, scores: np.ndarray) -> float:
    return _eval_mrr_vec(_precompute_mrr_groups(df), scores)


def _apply_class1_guard(df: pd.DataFrame, scores: np.ndarray, tau: float) -> np.ndarray:
    """H5: Uncertainty-gated Class-1 protection — preserve exact 0.517 control ranking when library_max >= tau."""
    if tau > 1.0:
        return scores.copy()
    out = scores.copy()
    mids = df["molecule_id"].astype(str).to_numpy()
    lib = df["library_max"].fillna(0.0).to_numpy(dtype=np.float64)
    br = df["baseline_rank"].to_numpy(dtype=np.float64)
    for _, idxs in _group_index_slices(mids):
        if float(np.max(lib[idxs])) >= tau:
            out[idxs] = 100.0 - br[idxs]
    return out


def _simplex_grid_weights(n_models: int, step: float = 0.05) -> list[tuple[float, ...]]:
    """Generate simplex weight tuples on grid with step size."""
    ticks = int(round(1.0 / step))
    res: list[tuple[float, ...]] = []

    def rec(rem: int, k: int, cur: list[int]):
        if k == 1:
            res.append(tuple((c * step) for c in (cur + [rem])))
            return
        for c in range(rem + 1):
            rec(rem - c, k - 1, cur + [c])

    rec(ticks, n_models, [])
    return res


def _nested_rank_match_fusion(
    df: pd.DataFrame,
    channel_scores: dict[str, np.ndarray],
    folds: np.ndarray,
    *,
    min_base_weight: float = 0.20,
    guard_taus: tuple[float, ...] = (1.05, 0.95, 0.90, 0.85),
) -> tuple[np.ndarray, dict]:
    """H6 + H5: Nested OOF simplex hill-climbing over rank-matched model families + Class-1 guard."""
    names = list(channel_scores.keys())  # names[0] MUST be "base"
    assert names[0] == "base"
    mids = df["molecule_id"].astype(str).to_numpy()
    rm = {k: _rank_match_within_mol(v, mids) for k, v in channel_scores.items()}
    M = np.column_stack([rm[k] for k in names])

    step = 0.10
    grid = [w for w in _simplex_grid_weights(len(names), step=step) if w[0] >= min_base_weight]

    oof_fused = np.zeros(len(df), dtype=np.float64)
    fold_configs = []
    uniq_folds = sorted(np.unique(folds).tolist())
    unif = np.full(len(names), 1.0 / len(names), dtype=np.float64)
    for f in uniq_folds:
        tr_mask = folds != f
        va_mask = folds == f
        df_tr = df.loc[tr_mask].reset_index(drop=True)
        tr_groups = _precompute_mrr_groups(df_tr)
        M_tr = M[tr_mask]
        best_obj = -1e9
        best_mrr = -1.0
        best_w = grid[0]
        for w in grid:
            w_arr = np.asarray(w, dtype=np.float64)
            sc = M_tr @ w_arr
            mrr = _eval_mrr_vec(tr_groups, sc)
            # Mild L2 shrinkage toward balanced multi-family diversity (prevents single-mol overfitting)
            obj = mrr - 0.004 * float(np.sum((w_arr - unif) ** 2))
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_mrr = mrr
                best_w = w
        # Also evaluate guard tau strictly on training folds
        tr_raw = M_tr @ np.asarray(best_w, dtype=np.float64)
        best_tau = 1.05
        best_tau_mrr = best_mrr
        for tau in guard_taus:
            mrr_t = _eval_mrr_vec(tr_groups, _apply_class1_guard(df_tr, tr_raw, tau))
            if mrr_t > best_tau_mrr + 1e-6:
                best_tau_mrr = mrr_t
                best_tau = tau

        va_raw = M[va_mask] @ np.asarray(best_w, dtype=np.float64)
        oof_fused[va_mask] = _apply_class1_guard(df.loc[va_mask], va_raw, best_tau)
        fold_configs.append(
            {
                "fold": int(f),
                "weights": {k: round(float(v), 4) for k, v in zip(names, best_w)},
                "guard_tau": float(best_tau),
                "train_mrr": round(float(best_tau_mrr), 5),
            }
        )

    # Compute mean weights across folds for deployment
    mean_w = {
        k: round(float(np.mean([fc["weights"][k] for fc in fold_configs])), 4)
        for k in names
    }
    med_tau = float(np.median([fc["guard_tau"] for fc in fold_configs]))
    return oof_fused, {"channels": names, "mean_weights": mean_w, "median_guard_tau": med_tau, "fold_configs": fold_configs}


def _spectral_permutation_audit_pipeline(
    df: pd.DataFrame,
    include_dreams: bool,
    fold_models: dict,
    fusion_cfg: dict,
    device: torch.device,
    n_trials: int = 5,
) -> dict:
    """Permute MS2-dependent columns across molecules & re-score using fold models (true MS2 attribution!)."""
    mids_arr = df["molecule_id"].astype(str).to_numpy()
    uniq_mols = list(dict.fromkeys(mids_arr.tolist()))
    ms2_present = [c for c in MS2_DEPENDENT_COLS if c in df.columns]
    rng = np.random.default_rng(2026)

    perm_mrrs = []
    perm_disj_mrrs = []
    for _ in range(n_trials):
        perm = rng.permutation(len(uniq_mols))
        # Ensure derangement
        for i in range(len(perm)):
            if perm[i] == i:
                j = (i + 1) % len(perm)
                perm[i], perm[j] = perm[j], perm[i]
        perm_df = df.copy()
        mol_rows = {m: np.flatnonzero(mids_arr == m) for m in uniq_mols}
        for i, m in enumerate(uniq_mols):
            src_m = uniq_mols[perm[i]]
            dst_idx = mol_rows[m]
            src_idx = mol_rows[src_m]
            # Match by candidate rank position (both have 25 rows)
            n = min(len(dst_idx), len(src_idx))
            for col in ms2_present:
                perm_df.iloc[dst_idx[:n], perm_df.columns.get_loc(col)] = df.iloc[src_idx[:n], df.columns.get_loc(col)].to_numpy()

        X_perm_df, _ = build_aligned_feature_matrix(perm_df, include_dreams=include_dreams)
        X_perm = X_perm_df.to_numpy(dtype=np.float32)
        lin_cols = get_linear_calibrator_cols(include_dreams=include_dreams)
        X_lin_perm = X_perm_df[lin_cols].to_numpy(dtype=np.float32)

        folds = df["fold"].to_numpy(dtype=np.int64)
        base_s = df["base_score"].to_numpy(dtype=np.float64)
        lgb_p = np.zeros(len(df), dtype=np.float64)
        lin_p = np.zeros(len(df), dtype=np.float64)
        mlp_p = np.zeros(len(df), dtype=np.float64)

        for f, fpack in fold_models.items():
            va = folds == f
            lgb_p[va] = np.mean([bst.predict(X_perm[va]) for bst in fpack["lgb"]], axis=0)
            lcfg = fpack["lin"]
            w = np.asarray(lcfg["weight"], dtype=np.float32)
            mu = np.asarray(lcfg["mu"], dtype=np.float32)
            sd = np.asarray(lcfg["sd"], dtype=np.float32)
            lin_p[va] = _apply_scaler(X_lin_perm[va], mu, sd) @ w
            if "setmlp" in fpack:
                va_mids = mids_arr[va]
                acc = np.zeros(int(va.sum()), dtype=np.float64)
                for st in fpack["setmlp"]:
                    Xs = _apply_scaler(X_lin_perm[va], st["mu"], st["sd"])
                    m_net = CrossCandidateSetMLP(st["in_dim"], hidden=st["hidden"], dropout=st["dropout"]).to(device)
                    m_net.load_state_dict(st["state_dict"])
                    m_net.eval()
                    with torch.inference_mode():
                        for _, loc_idx in _group_index_slices(va_mids):
                            gx = torch.as_tensor(Xs[loc_idx], dtype=torch.float32, device=device)
                            acc[loc_idx] += m_net(gx).cpu().numpy() / len(fpack["setmlp"])
                mlp_p[va] = acc

        w_map = fusion_cfg["mean_weights"]
        fused = w_map["base"] * _rank_match_within_mol(base_s, mids_arr)
        fused += w_map["lgb"] * _rank_match_within_mol(lgb_p, mids_arr)
        fused += w_map["lin"] * _rank_match_within_mol(lin_p, mids_arr)
        if "setmlp" in w_map:
            fused += w_map["setmlp"] * _rank_match_within_mol(mlp_p, mids_arr)
        fused = _apply_class1_guard(perm_df, fused, fusion_cfg["median_guard_tau"])

        tmp = df[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
        tmp["perm_score"] = fused
        ev = evaluate_rankings(tmp, "perm_score", formula_col="formula")
        perm_mrrs.append(ev["all"]["mrr25"])
        perm_disj_mrrs.append(ev["msg_disjoint"]["mrr25"])

    return {
        "n_trials": n_trials,
        "permuted_all_mrr25": round(float(np.mean(perm_mrrs)), 5),
        "permuted_disj_mrr25": round(float(np.mean(perm_disj_mrrs)), 5),
    }


def run_candidate_suite(
    name: str,
    df: pd.DataFrame,
    *,
    include_dreams: bool,
    include_setmlp: bool,
    device: torch.device,
    model_dir: Path,
    oof_path: Path,
) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    X_df, feat_names = build_aligned_feature_matrix(df, include_dreams=include_dreams)
    lin_cols = get_linear_calibrator_cols(include_dreams=include_dreams)
    X = X_df.to_numpy(dtype=np.float32)
    X_lin = X_df[lin_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int32)
    mids = df["molecule_id"].astype(str).to_numpy()
    folds = df["fold"].to_numpy(dtype=np.int64)
    uniq_folds = sorted(np.unique(folds).tolist())

    oof_lgb = np.zeros(len(df), dtype=np.float64)
    oof_lin = np.zeros(len(df), dtype=np.float64)
    oof_mlp = np.zeros(len(df), dtype=np.float64)
    fold_models: dict[int, dict] = {}

    model_dir.mkdir(parents=True, exist_ok=True)
    for f in uniq_folds:
        tr = folds != f
        va = folds == f
        p_lgb, bsts = _train_lgb_fold(X[tr], y[tr], mids[tr], X[va], feat_names)
        oof_lgb[va] = p_lgb

        p_lin, lin_cfg = _train_linear_listwise_fold(X_lin[tr], y[tr], mids[tr], X_lin[va])
        oof_lin[va] = p_lin

        fpack: dict = {"lgb": bsts, "lin": lin_cfg}
        for si, bst in enumerate(bsts):
            bst.save_model(str(model_dir / f"lgb_fold{f}_seed{si}.txt"))

        if include_setmlp:
            p_mlp, mlp_states = _train_setmlp_fold(X_lin[tr], y[tr], mids[tr], X_lin[va], mids[va], device=device)
            oof_mlp[va] = p_mlp
            fpack["setmlp"] = mlp_states
            torch.save(mlp_states, model_dir / f"setmlp_fold{f}.pt")

        fold_models[f] = fpack

    channels = {
        "base": df["base_score"].to_numpy(dtype=np.float64),
        "lgb": oof_lgb,
        "lin": oof_lin,
    }
    if include_setmlp:
        channels["setmlp"] = oof_mlp

    oof_fused, fusion_cfg = _nested_rank_match_fusion(df, channels, folds, min_base_weight=0.15)

    # Save linear calibrators + manifest + fusion config for zero-skew inference
    (model_dir / "linear_calibrators.json").write_text(
        json.dumps({str(f): fold_models[f]["lin"] for f in uniq_folds}, indent=2), encoding="utf8"
    )
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "include_dreams": include_dreams,
                "include_setmlp": include_setmlp,
                "n_features": len(feat_names),
                "feature_names": feat_names,
                "linear_cols": lin_cols,
                "folds": uniq_folds,
                "fusion": fusion_cfg,
            },
            indent=2,
        ),
        encoding="utf8",
    )

    out_df = df[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym", "library_max", "base_score", "public_0520_icegl_score"]].copy()
    out_df["oof_lgb"] = oof_lgb
    out_df["oof_lin"] = oof_lin
    if include_setmlp:
        out_df["oof_setmlp"] = oof_mlp
    out_df["oof_fused"] = oof_fused
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(oof_path, index=False)

    # Full evaluations
    eval_base = evaluate_rankings(out_df, "base_score", formula_col="formula")
    eval_pub = evaluate_rankings(out_df, "public_0520_icegl_score", formula_col="formula")
    eval_lgb = evaluate_rankings(out_df, "oof_lgb", formula_col="formula")
    eval_lin = evaluate_rankings(out_df, "oof_lin", formula_col="formula")
    eval_mlp = evaluate_rankings(out_df, "oof_setmlp", formula_col="formula") if include_setmlp else None
    eval_fused = evaluate_rankings(out_df, "oof_fused", formula_col="formula")

    # Paired bootstrap comparisons
    pm_base = per_molecule_metrics(out_df, "base_score")
    pm_pub = per_molecule_metrics(out_df, "public_0520_icegl_score")
    pm_fused = per_molecule_metrics(out_df, "oof_fused")

    cmp_all_vs_base = paired_compare(pm_base, pm_fused, seed=42)
    cmp_all_vs_pub = paired_compare(pm_pub, pm_fused, seed=42)

    disj_mols = set(out_df.loc[~out_df["in_massspecgym"], "molecule_id"].astype(str))
    cmp_disj_vs_base = paired_compare(
        pm_base[pm_base["molecule_id"].astype(str).isin(disj_mols)],
        pm_fused[pm_fused["molecule_id"].astype(str).isin(disj_mols)],
        seed=42,
    )
    cmp_disj_vs_pub = paired_compare(
        pm_pub[pm_pub["molecule_id"].astype(str).isin(disj_mols)],
        pm_fused[pm_fused["molecule_id"].astype(str).isin(disj_mols)],
        seed=42,
    )

    # Class-1 check (library_max >= 0.85)
    c1_mols = set(out_df.groupby("molecule_id")["library_max"].max().loc[lambda s: s >= 0.85].index.astype(str))
    c1_base = summarize_metrics(pm_base[pm_base["molecule_id"].astype(str).isin(c1_mols)])
    c1_fused = summarize_metrics(pm_fused[pm_fused["molecule_id"].astype(str).isin(c1_mols)])

    # Diversity matrix across families
    div = {}
    fam_keys = list(channels.keys())
    for i in range(len(fam_keys)):
        for j in range(i + 1, len(fam_keys)):
            a, b = fam_keys[i], fam_keys[j]
            corr = float(spearmanr(channels[a], channels[b]).statistic)
            div[f"{a}_vs_{b}"] = round(corr, 4)

    # Spectral-Permutation Audit
    perm_audit = _spectral_permutation_audit_pipeline(df, include_dreams, fold_models, fusion_cfg, device=device, n_trials=5)
    perm_audit["real_all_mrr25"] = eval_fused["all"]["mrr25"]
    perm_audit["real_disj_mrr25"] = eval_fused["msg_disjoint"]["mrr25"]
    perm_audit["ms2_attribution_all"] = round(eval_fused["all"]["mrr25"] - perm_audit["permuted_all_mrr25"], 5)
    perm_audit["ms2_attribution_disj"] = round(eval_fused["msg_disjoint"]["mrr25"] - perm_audit["permuted_disj_mrr25"], 5)

    rep = {
        "name": name,
        "elapsed_s": round(time.time() - t0, 1),
        "n_features": len(feat_names),
        "include_dreams": include_dreams,
        "include_setmlp": include_setmlp,
        "fusion": fusion_cfg,
        "individual_families": {
            "base_all": eval_base["all"],
            "base_disj": eval_base["msg_disjoint"],
            "public_0520_all": eval_pub["all"],
            "public_0520_disj": eval_pub["msg_disjoint"],
            "lgb_all": eval_lgb["all"],
            "lgb_disj": eval_lgb["msg_disjoint"],
            "lin_all": eval_lin["all"],
            "lin_disj": eval_lin["msg_disjoint"],
            **({"setmlp_all": eval_mlp["all"], "setmlp_disj": eval_mlp["msg_disjoint"]} if eval_mlp else {}),
        },
        "fused": {
            "all": eval_fused["all"],
            "msg_disjoint": eval_fused["msg_disjoint"],
        },
        "paired_vs_base_all": cmp_all_vs_base,
        "paired_vs_base_disj": cmp_disj_vs_base,
        "paired_vs_pub0520_all": cmp_all_vs_pub,
        "paired_vs_pub0520_disj": cmp_disj_vs_pub,
        "class1_lib_ge_085": {"n_mols": len(c1_mols), "base": c1_base, "fused": c1_fused},
        "diversity_spearman": div,
        "spectral_permutation_audit": perm_audit,
    }
    return rep, out_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dreams-oof", type=str, default=str(DREAMS_V2_OOF))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cb = pd.read_parquet(COHORT_B_ENRICHED)

    dreams_path = Path(args.dreams_oof)
    if not dreams_path.is_file():
        dreams_path = DREAMS_V2_FALLBACK
    d_df = pd.read_parquet(dreams_path)
    assert len(d_df) == len(cb)
    for col in ["dreams_v2_cos", "dreams_v2_fp", "dreams_v2_comb"]:
        cb[col] = d_df[col].to_numpy(dtype=np.float32)

    full_cb_path = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_full_channels.parquet"
    cb.to_parquet(full_cb_path, index=False)
    print(f"[MultiFamily] Merged {dreams_path.name} -> {full_cb_path} ({cb.shape})", flush=True)

    # 1. Strong Candidate S1: Zero-DreaMS Meta-Frag Reranker (LGBM LambdaRank + Regularized Linear Listwise)
    print("\n[S1] Training Strong Candidate S1 (Zero-Skew Unlocked FRNet + Frag Physics + LGBM/Linear)...", flush=True)
    rep_s1, oof_s1 = run_candidate_suite(
        "S1_meta_frag_rerank",
        cb,
        include_dreams=False,
        include_setmlp=False,
        device=device,
        model_dir=ROOT / "models" / "s1_meta_frag_v1",
        oof_path=ROOT / "oof" / "s1_cohort_b_oof.parquet",
    )

    # 2. Strong Candidate S2: Full DreaMS-MSAlign v2 + 3-Family Ensemble (LGBM + SetMLP + Linear)
    print("\n[S2] Training Strong Candidate S2 (5-Fold DreaMS-MSAlign v2 + LGBM + PyTorch SetMLP + Linear)...", flush=True)
    rep_s2, oof_s2 = run_candidate_suite(
        "S2_dreams_multifamily",
        cb,
        include_dreams=True,
        include_setmlp=True,
        device=device,
        model_dir=ROOT / "models" / "s2_dreams_multifamily_v1",
        oof_path=ROOT / "oof" / "s2_cohort_b_oof.parquet",
    )

    # S1 vs S2 diversity check (Rank-1 disagreement rate across 120 molecules)
    r1_s1 = oof_s1.sort_values(["molecule_id", "oof_fused", "baseline_rank"], ascending=[True, False, True]).groupby("molecule_id").first()["metric_key"]
    r1_s2 = oof_s2.sort_values(["molecule_id", "oof_fused", "baseline_rank"], ascending=[True, False, True]).groupby("molecule_id").first()["metric_key"]
    r1_base = oof_s1.sort_values(["molecule_id", "baseline_rank"], ascending=[True, True]).groupby("molecule_id").first()["metric_key"]

    summary = {
        "dreams_source": str(dreams_path),
        "S1": rep_s1,
        "S2": rep_s2,
        "portfolio_diversity": {
            "s1_vs_base_rank1_changed": int((r1_s1 != r1_base).sum()),
            "s2_vs_base_rank1_changed": int((r1_s2 != r1_base).sum()),
            "s1_vs_s2_rank1_disagreement": int((r1_s1 != r1_s2).sum()),
            "s1_vs_s2_score_spearman": round(float(spearmanr(oof_s1["oof_fused"], oof_s2["oof_fused"]).statistic), 4),
        },
    }
    out_dir = ROOT / "experiments" / "multifamily-s1-s2-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    for tag, rep in [("S1", rep_s1), ("S2", rep_s2)]:
        fa = rep["fused"]["all"]
        fd = rep["fused"]["msg_disjoint"]
        ca = rep["paired_vs_base_all"]
        cd = rep["paired_vs_base_disj"]
        pa = rep["spectral_permutation_audit"]
        print(
            f"\n=== {tag} ({rep['name']}) ===\n"
            f"  ALL  (120): MRR25={fa['mrr25']:.5f} (delta={ca['delta_mrr25']:+.5f}, CI={ca['delta_ci95']}, folds+={ca['fold_wins']}/{ca['n_folds']}, imp/wor={ca['improved']}/{ca['worsened']}) Top1={fa['top1']:.4f}\n"
            f"  DISJ (107): MRR25={fd['mrr25']:.5f} (delta={cd['delta_mrr25']:+.5f}, CI={cd['delta_ci95']}, folds+={cd['fold_wins']}/{cd['n_folds']}, imp/wor={cd['improved']}/{cd['worsened']}) Top1={fd['top1']:.4f}\n"
            f"  Weights   : {rep['fusion']['mean_weights']} | Guard tau={rep['fusion']['median_guard_tau']}\n"
            f"  MS2 Audit : real={pa['real_all_mrr25']:.5f} vs perm={pa['permuted_all_mrr25']:.5f} -> MS2_attrib_all={pa['ms2_attribution_all']:+.5f}, disj={pa['ms2_attribution_disj']:+.5f}\n"
            f"  Class-1   : base={rep['class1_lib_ge_085']['base']['mrr25']:.5f} -> fused={rep['class1_lib_ge_085']['fused']['mrr25']:.5f}",
            flush=True,
        )
    print(f"\n[Portfolio Diversity] {summary['portfolio_diversity']}", flush=True)


if __name__ == "__main__":
    main()
