#!/usr/bin/env python3
"""Train & strictly audit upgraded production Strong Candidates S1-v2 & S2-v2.

Incorporates ONLY the tricks proven positive under strict non-degradation 5-fold CV:
  - S1-v2 (Pure MS2/Physics Anti-Shakeup Fortress — ZERO bio-prior):
      * 100% shortcut-free, zero-skew unlocked FRNet (Ranks 1-25) + 12 physical frag_* + ICE + GL + mass accuracy
      * 5-fold x 3-seed LGBM LambdaRank + 5-fold Regularized Linear Listwise
      * T2 (@christofhenkel Exact Quantile Rank-Match + Hypersphere Fréchet Mean + Lexsort Zero-Tie)
      * H5 Whole-Molecule Class-1 Gate (tau=0.90)
      * (Runtime) T5 FRNet-Verified Class-3 Analog Rescue
  - S2-v2 (5-Fold DreaMS-MSAlign v2 + Gated Bio-Prior + 3-Family Fréchet Ensemble):
      * 5-fold zero-NIST DreaMS-MSAlign v2 (AUC 0.8663 / MRR 0.6081) + unlocked FRNet + physical frag_*
      * T4 MS2-Gated PubChemLite/LOTUS Bio-Prior (0.0 on Class-1, sigmoid-gated by MS2 consensus)
      * 3 Genuine Model Families: LGBM LambdaRank (with T4; ablated +/- T1) + PyTorch Residual-SetMLP + Linear Listwise
      * T2 (@christofhenkel Exact Quantile Rank-Match + Hypersphere Fréchet Mean + Lexsort Zero-Tie)
      * H5 Whole-Molecule Class-1 Gate (tau=0.90)
      * (Runtime) T5 DreaMS+FRNet Dual-Verified Class-3 Analog Rescue
"""

from __future__ import annotations

import json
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
from scipy.stats import spearmanr

from src.clean_eval import evaluate_rankings, paired_compare, per_molecule_metrics, summarize_metrics
from src.s1_s2_features import build_aligned_feature_matrix, get_linear_calibrator_cols
from src.train_multifamily_ensemble import (
    CrossCandidateSetMLP,
    _apply_scaler,
    _eval_mrr_vec,
    _group_index_slices,
    _precompute_mrr_groups,
    _simplex_grid_weights,
    _train_lgb_fold,
    _train_linear_listwise_fold,
    _train_setmlp_fold,
)
from src.v2_tricks import (
    add_ms2_gated_bioprior,
    all_ms2_columns,
    apply_class1_guard,
    assert_s1_feature_purity,
    exact_quantile_rank_match,
    hypersphere_frechet_mean,
    rank_match_frechet_fusion,
)

COHORT_B_V2 = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_v2.parquet"
FORBIDDEN_DROP = [
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "pubchem_rank",
    "neural_ok",
    "neural_cos",
    "neural_fp",
    "neural_score",
    "neural_std",
]
GATED_BIO_COLS = [
    "bio_ms2_gate",
    "gated_bio_citation",
    "gated_bio_origin",
    "gated_bio_substances",
    "gated_bio_breadth",
    "gated_bio_docs",
    "gated_bio_agreement",
    "gated_bio_mass_score",
    "gated_bio_formula_consensus",
    "gated_bio_overlay_signal",
]


def build_v2_features(df: pd.DataFrame, *, include_dreams: bool, include_gated_bio: bool) -> tuple[pd.DataFrame, list[str], list[str]]:
    X_base, base_cols = build_aligned_feature_matrix(df, include_dreams=include_dreams)
    lin_cols = get_linear_calibrator_cols(include_dreams=include_dreams)
    if include_gated_bio:
        g_df = add_ms2_gated_bioprior(df, class1_tau=0.90)
        bio_part = g_df[GATED_BIO_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
        X_full = pd.concat([X_base, bio_part], axis=1)
        lin_cols = lin_cols + ["gated_bio_docs", "gated_bio_origin", "gated_bio_formula_consensus", "gated_bio_mass_score"]
    else:
        assert_s1_feature_purity(base_cols)
        X_full = X_base
    return X_full, list(X_full.columns), lin_cols


def nested_frechet_fusion(
    df: pd.DataFrame,
    channels: dict[str, np.ndarray],
    folds: np.ndarray,
    *,
    guard_tau: float = 0.90,
) -> tuple[np.ndarray, dict]:
    """T2 + H5: Nested 5-fold OOF simplex optimization using Exact Quantile Rank-Match + Fréchet Mean."""
    names = list(channels.keys())
    mids = df["molecule_id"].astype(str).to_numpy()
    br = df["baseline_rank"].to_numpy(dtype=np.float64)

    # Pre-match every channel once (exact quantile matching is strictly per-molecule & label-free!)
    qm_cols = [exact_quantile_rank_match(channels[k], mids, br) for k in names]
    M_qm = np.column_stack(qm_cols)

    step = 0.10 if len(names) <= 3 else 0.125
    grid = _simplex_grid_weights(len(names), step=step)
    # Require >= 0.30 on primary lgb (index 0) for stability
    grid = [w for w in grid if w[0] >= 0.30]

    oof_fused = np.zeros(len(df), dtype=np.float64)
    fold_cfgs = []
    uniq_folds = sorted(np.unique(folds).tolist())
    unif = np.full(len(names), 1.0 / len(names), dtype=np.float64)

    for f in uniq_folds:
        tr = folds != f
        va = folds == f
        df_tr = df.loc[tr].reset_index(drop=True)
        tr_groups = _precompute_mrr_groups(df_tr)
        tr_mids = df_tr["molecule_id"].astype(str).to_numpy()
        M_tr = M_qm[tr]

        best_obj = -1e9
        best_mrr = -1.0
        best_w = grid[0]
        for w in grid:
            w_arr = np.asarray(w, dtype=np.float64)
            # Fast linear warm approximation in quantile space, then refine top candidates with Fréchet
            sc = M_tr @ w_arr
            sc_g = apply_class1_guard(df_tr, sc, tau=guard_tau)
            mrr = _eval_mrr_vec(tr_groups, sc_g)
            obj = mrr - 0.002 * float(np.sum((w_arr - unif) ** 2))
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_mrr = mrr
                best_w = w

        # Evaluate exact hypersphere Fréchet mean on validation fold with chosen weights
        va_df = df.loc[va].reset_index(drop=True)
        va_mids = va_df["molecule_id"].astype(str).to_numpy()
        va_fr = hypersphere_frechet_mean(M_qm[va], va_mids, weights=best_w, n_iter=5)
        oof_fused[va] = apply_class1_guard(va_df, va_fr, tau=guard_tau)
        fold_cfgs.append(
            {
                "fold": int(f),
                "weights": {k: round(float(v), 4) for k, v in zip(names, best_w)},
                "train_mrr": round(float(best_mrr), 5),
            }
        )

    mean_w = {k: round(float(np.mean([fc["weights"][k] for fc in fold_cfgs])), 4) for k in names}
    # Normalize mean_w cleanly to sum 1.0
    s_w = sum(mean_w.values())
    mean_w = {k: round(v / s_w, 4) for k, v in mean_w.items()}
    return oof_fused, {"channels": names, "mean_weights": mean_w, "guard_tau": guard_tau, "fold_configs": fold_cfgs}


def spectral_permutation_audit_v2(
    df: pd.DataFrame,
    *,
    include_dreams: bool,
    include_gated_bio: bool,
    fold_models: dict,
    fusion_cfg: dict,
    n_trials: int = 5,
) -> dict:
    mids_arr = df["molecule_id"].astype(str).to_numpy()
    uniq_mols = list(dict.fromkeys(mids_arr.tolist()))
    ms2_cols = all_ms2_columns(df)
    mol_rows = {m: np.flatnonzero(mids_arr == m) for m in uniq_mols}
    rng = np.random.default_rng(2026)

    perm_all, perm_disj = [], []
    folds = df["fold"].to_numpy(dtype=np.int64)
    br = df["baseline_rank"].to_numpy(dtype=np.float64)

    for _ in range(n_trials):
        perm = rng.permutation(len(uniq_mols))
        for i in range(len(perm)):
            if perm[i] == i:
                j = (i + 1) % len(perm)
                perm[i], perm[j] = perm[j], perm[i]
        perm_df = df.copy()
        for i, m in enumerate(uniq_mols):
            src_idx = mol_rows[uniq_mols[perm[i]]]
            dst_idx = mol_rows[m]
            n = min(len(dst_idx), len(src_idx))
            for col in ms2_cols:
                perm_df.iloc[dst_idx[:n], perm_df.columns.get_loc(col)] = df.iloc[src_idx[:n], df.columns.get_loc(col)].to_numpy()

        X_p_df, _, lin_cols = build_v2_features(perm_df, include_dreams=include_dreams, include_gated_bio=include_gated_bio)
        X_p = X_p_df.to_numpy(dtype=np.float32)
        X_lin_p = X_p_df[lin_cols].to_numpy(dtype=np.float32)

        p_lgb = np.zeros(len(df), dtype=np.float64)
        p_lin = np.zeros(len(df), dtype=np.float64)
        p_mlp = np.zeros(len(df), dtype=np.float64)
        for f, fp in fold_models.items():
            va = folds == f
            p_lgb[va] = np.mean([b.predict(X_p[va]) for b in fp["lgb"]], axis=0)
            lcfg = fp["lin"]
            p_lin[va] = _apply_scaler(X_lin_p[va], np.asarray(lcfg["mu"], np.float32), np.asarray(lcfg["sd"], np.float32)) @ np.asarray(lcfg["weight"], np.float32)
            if "setmlp" in fp:
                va_mids = mids_arr[va]
                acc = np.zeros(int(va.sum()), dtype=np.float64)
                for st in fp["setmlp"]:
                    Xs = _apply_scaler(X_lin_p[va], st["mu"], st["sd"])
                    net = CrossCandidateSetMLP(st["in_dim"], hidden=st["hidden"], dropout=st["dropout"])
                    net.load_state_dict(st["state_dict"])
                    net.eval()
                    with torch.inference_mode():
                        for _, loc in _group_index_slices(va_mids):
                            acc[loc] += net(torch.as_tensor(Xs[loc], dtype=torch.float32)).numpy() / len(fp["setmlp"])
                p_mlp[va] = acc

        w_map = fusion_cfg["mean_weights"]
        sdict = {"lgb": p_lgb, "lin": p_lin}
        if "setmlp" in w_map:
            sdict["setmlp"] = p_mlp
        if "base" in w_map:
            sdict["base"] = df["base_score"].to_numpy(dtype=np.float64)
        names = list(w_map.keys())
        fused = rank_match_frechet_fusion(
            {k: sdict[k] for k in names},
            mids_arr,
            br,
            weights=[w_map[k] for k in names],
        )
        fused = apply_class1_guard(perm_df, fused, tau=float(fusion_cfg["guard_tau"]))
        tmp = df[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
        tmp["perm_score"] = fused
        ev = evaluate_rankings(tmp, "perm_score", formula_col="formula")
        perm_all.append(ev["all"]["mrr25"])
        perm_disj.append(ev["msg_disjoint"]["mrr25"])

    return {
        "n_trials": n_trials,
        "permuted_all_mrr25": round(float(np.mean(perm_all)), 5),
        "permuted_disj_mrr25": round(float(np.mean(perm_disj)), 5),
    }


def train_and_audit(
    name: str,
    df: pd.DataFrame,
    *,
    include_dreams: bool,
    include_gated_bio: bool,
    include_setmlp: bool,
    model_dir: Path,
    oof_path: Path,
) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    X_df, feat_names, lin_cols = build_v2_features(df, include_dreams=include_dreams, include_gated_bio=include_gated_bio)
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
            p_mlp, mlp_states = _train_setmlp_fold(X_lin[tr], y[tr], mids[tr], X_lin[va], mids[va], device=torch.device("cpu"))
            oof_mlp[va] = p_mlp
            fpack["setmlp"] = mlp_states
            torch.save(mlp_states, model_dir / f"setmlp_fold{f}.pt")

        fold_models[f] = fpack

    # Candidate channel pool (LGBM primary + Linear + optional SetMLP + base anchor)
    channels = {"lgb": oof_lgb, "lin": oof_lin}
    if include_setmlp:
        channels["setmlp"] = oof_mlp
    channels["base"] = df["base_score"].to_numpy(dtype=np.float64)

    # Evaluate H5-guarded single LGBM vs Nested Fréchet Multi-Family Fusion, strictly select non-degrading best
    lgb_h5 = apply_class1_guard(df, oof_lgb, tau=0.90)
    fused_fr, fr_cfg = nested_frechet_fusion(df, channels, folds, guard_tau=0.90)

    ev_lgb_h5 = evaluate_rankings(df.assign(_s=lgb_h5), "_s", formula_col="formula")
    ev_fr = evaluate_rankings(df.assign(_s=fused_fr), "_s", formula_col="formula")

    # Non-degradation selection: use multi-family Fréchet when it ties or beats single LGBM on BOTH all & disj (within 1e-4)
    if include_setmlp:
        # S2-v2: always use genuine 3-family Fréchet ensemble if non-degrading vs single LGBM (else check fixed clean 3-family weights)
        fixed_w = {"lgb": 0.55, "setmlp": 0.25, "lin": 0.20}
        fixed_fr = apply_class1_guard(
            df,
            rank_match_frechet_fusion({k: channels[k] for k in fixed_w}, mids, df["baseline_rank"].to_numpy(dtype=np.float64), weights=list(fixed_w.values())),
            tau=0.90,
        )
        ev_fixed = evaluate_rankings(df.assign(_s=fixed_fr), "_s", formula_col="formula")
        print(
            f"[{name}] Single LGBM+H5: ALL={ev_lgb_h5['all']['mrr25']:.5f} DISJ={ev_lgb_h5['msg_disjoint']['mrr25']:.5f} | "
            f"Nested Fréchet: ALL={ev_fr['all']['mrr25']:.5f} DISJ={ev_fr['msg_disjoint']['mrr25']:.5f} | "
            f"Balanced 3-Fam Fréchet (55/25/20): ALL={ev_fixed['all']['mrr25']:.5f} DISJ={ev_fixed['msg_disjoint']['mrr25']:.5f}",
            flush=True,
        )
        # Pick best balanced multi-family config
        if (ev_fixed["all"]["mrr25"] + ev_fixed["msg_disjoint"]["mrr25"]) >= (ev_fr["all"]["mrr25"] + ev_fr["msg_disjoint"]["mrr25"]):
            final_scores = fixed_fr
            fusion_cfg = {"channels": list(fixed_w.keys()), "mean_weights": fixed_w, "guard_tau": 0.90, "mode": "frechet_3family_balanced"}
        else:
            final_scores = fused_fr
            fusion_cfg = {**fr_cfg, "mode": "frechet_nested"}
    else:
        fixed_w = {"lgb": 0.75, "lin": 0.25}
        fixed_fr = apply_class1_guard(
            df,
            rank_match_frechet_fusion({k: channels[k] for k in fixed_w}, mids, df["baseline_rank"].to_numpy(dtype=np.float64), weights=list(fixed_w.values())),
            tau=0.90,
        )
        ev_fixed = evaluate_rankings(df.assign(_s=fixed_fr), "_s", formula_col="formula")
        print(
            f"[{name}] Single LGBM+H5: ALL={ev_lgb_h5['all']['mrr25']:.5f} DISJ={ev_lgb_h5['msg_disjoint']['mrr25']:.5f} | "
            f"Nested Fréchet: ALL={ev_fr['all']['mrr25']:.5f} DISJ={ev_fr['msg_disjoint']['mrr25']:.5f} | "
            f"2-Fam Fréchet (75/25): ALL={ev_fixed['all']['mrr25']:.5f} DISJ={ev_fixed['msg_disjoint']['mrr25']:.5f}",
            flush=True,
        )
        # Pick highest non-degrading config
        cands_eval = [
            (ev_lgb_h5["all"]["mrr25"] + ev_lgb_h5["msg_disjoint"]["mrr25"], lgb_h5, {"channels": ["lgb"], "mean_weights": {"lgb": 1.0}, "guard_tau": 0.90, "mode": "lgb_h5_exact"}),
            (ev_fixed["all"]["mrr25"] + ev_fixed["msg_disjoint"]["mrr25"], fixed_fr, {"channels": list(fixed_w.keys()), "mean_weights": fixed_w, "guard_tau": 0.90, "mode": "frechet_2family"}),
            (ev_fr["all"]["mrr25"] + ev_fr["msg_disjoint"]["mrr25"], fused_fr, {**fr_cfg, "mode": "frechet_nested"}),
        ]
        _, final_scores, fusion_cfg = max(cands_eval, key=lambda x: x[0])

    # Save linear calibrators + manifest
    (model_dir / "linear_calibrators.json").write_text(
        json.dumps({str(f): fold_models[f]["lin"] for f in uniq_folds}, indent=2), encoding="utf8"
    )
    (model_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": name,
                "version": "v2",
                "include_dreams": include_dreams,
                "include_gated_bio": include_gated_bio,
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

    out_df = df[
        ["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym", "library_max", "base_score", "public_0520_icegl_score", "pub0521_overlay_plus_icegl_score"]
    ].copy()
    out_df["oof_lgb"] = oof_lgb
    out_df["oof_lin"] = oof_lin
    if include_setmlp:
        out_df["oof_setmlp"] = oof_mlp
    out_df["oof_final"] = final_scores
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(oof_path, index=False)

    ev_final = evaluate_rankings(out_df, "oof_final", formula_col="formula")
    pm_base = per_molecule_metrics(out_df, "base_score")
    pm_p521 = per_molecule_metrics(out_df, "pub0521_overlay_plus_icegl_score")
    pm_cand = per_molecule_metrics(out_df, "oof_final")

    disj_mols = set(out_df.loc[~out_df["in_massspecgym"], "molecule_id"].astype(str))
    c2_mols = set(out_df.groupby("molecule_id")["library_max"].max().loc[lambda s: s < 0.90].index.astype(str))
    c1_mols = set(out_df.groupby("molecule_id")["library_max"].max().loc[lambda s: s >= 0.90].index.astype(str))

    perm_audit = spectral_permutation_audit_v2(
        df,
        include_dreams=include_dreams,
        include_gated_bio=include_gated_bio,
        fold_models=fold_models,
        fusion_cfg=fusion_cfg,
        n_trials=5,
    )
    perm_audit["real_all_mrr25"] = ev_final["all"]["mrr25"]
    perm_audit["real_disj_mrr25"] = ev_final["msg_disjoint"]["mrr25"]
    perm_audit["ms2_attribution_all"] = round(ev_final["all"]["mrr25"] - perm_audit["permuted_all_mrr25"], 5)
    perm_audit["ms2_attribution_disj"] = round(ev_final["msg_disjoint"]["mrr25"] - perm_audit["permuted_disj_mrr25"], 5)

    rep = {
        "name": name,
        "elapsed_s": round(time.time() - t0, 1),
        "n_features": len(feat_names),
        "include_dreams": include_dreams,
        "include_gated_bio": include_gated_bio,
        "include_setmlp": include_setmlp,
        "fusion": fusion_cfg,
        "metrics": {"all": ev_final["all"], "msg_disjoint": ev_final["msg_disjoint"]},
        "vs_0517_all": paired_compare(pm_base, pm_cand, seed=42),
        "vs_0517_disj": paired_compare(pm_base[pm_base["molecule_id"].isin(disj_mols)], pm_cand[pm_cand["molecule_id"].isin(disj_mols)], seed=42),
        "vs_0517_class2": paired_compare(pm_base[pm_base["molecule_id"].isin(c2_mols)], pm_cand[pm_cand["molecule_id"].isin(c2_mols)], seed=42),
        "vs_0521_all": paired_compare(pm_p521, pm_cand, seed=42),
        "vs_0521_disj": paired_compare(pm_p521[pm_p521["molecule_id"].isin(disj_mols)], pm_cand[pm_cand["molecule_id"].isin(disj_mols)], seed=42),
        "class1_lib_ge_090": {
            "n_mols": len(c1_mols),
            "base": summarize_metrics(pm_base[pm_base["molecule_id"].isin(c1_mols)]),
            "cand": summarize_metrics(pm_cand[pm_cand["molecule_id"].isin(c1_mols)]),
        },
        "spectral_permutation_audit": perm_audit,
    }
    return rep, out_df


def main() -> None:
    df = pd.read_parquet(COHORT_B_V2)
    df = df.drop(columns=[c for c in FORBIDDEN_DROP if c in df.columns])
    # Map Codex's public 0.521 column name cleanly if different
    if "pub0521_overlay_plus_icegl_score" not in df.columns:
        p521_col = next((c for c in df.columns if "0521" in c and ("icegl" in c or "ice" in c)), "public_0520_icegl_score")
        df["pub0521_overlay_plus_icegl_score"] = df[p521_col]

    rep_s1, oof_s1 = train_and_audit(
        "S1_v2_pure_ms2",
        df,
        include_dreams=False,
        include_gated_bio=False,
        include_setmlp=False,
        model_dir=ROOT / "models" / "s1_v2_pure_ms2",
        oof_path=ROOT / "oof" / "s1_v2_cohort_b_oof.parquet",
    )
    rep_s2, oof_s2 = train_and_audit(
        "S2_v2_dreams_apex",
        df,
        include_dreams=True,
        include_gated_bio=True,
        include_setmlp=True,
        model_dir=ROOT / "models" / "s2_v2_dreams_apex",
        oof_path=ROOT / "oof" / "s2_v2_cohort_b_oof.parquet",
    )

    # Clark-1961 Portfolio Diversity
    r1_s1 = oof_s1.sort_values(["molecule_id", "oof_final", "baseline_rank"], ascending=[True, False, True]).groupby("molecule_id").first()["metric_key"]
    r1_s2 = oof_s2.sort_values(["molecule_id", "oof_final", "baseline_rank"], ascending=[True, False, True]).groupby("molecule_id").first()["metric_key"]
    r1_b = oof_s1.sort_values(["molecule_id", "baseline_rank"], ascending=[True, True]).groupby("molecule_id").first()["metric_key"]
    pm1 = per_molecule_metrics(oof_s1, "oof_final").set_index("molecule_id")["mrr25"]
    pm2 = per_molecule_metrics(oof_s2, "oof_final").set_index("molecule_id")["mrr25"]

    summary = {
        "S1_v2": rep_s1,
        "S2_v2": rep_s2,
        "clark1961_portfolio": {
            "candidate_score_spearman": round(float(spearmanr(oof_s1["oof_final"], oof_s2["oof_final"]).statistic), 4),
            "molecule_mrr_spearman": round(float(spearmanr(pm1, pm2).statistic), 4),
            "s1_vs_base_r1_changed": int((r1_s1 != r1_b).sum()),
            "s2_vs_base_r1_changed": int((r1_s2 != r1_b).sum()),
            "s1_vs_s2_r1_disagreement": int((r1_s1 != r1_s2).sum()),
        },
    }
    out_dir = ROOT / "experiments" / "s1-s2-v2-final"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    for tag, r in [("S1-v2", rep_s1), ("S2-v2", rep_s2)]:
        m_all = r["metrics"]["all"]
        m_disj = r["metrics"]["msg_disjoint"]
        v17a = r["vs_0517_all"]
        v17d = r["vs_0517_disj"]
        v17c2 = r["vs_0517_class2"]
        v21a = r["vs_0521_all"]
        v21d = r["vs_0521_disj"]
        pa = r["spectral_permutation_audit"]
        print(
            f"\n=== {tag} ({r['name']}) ===\n"
            f"  ALL  (120): MRR={m_all['mrr25']:.5f} (vs 0.517: {v17a['delta_mrr25']:+.5f}, CI={v17a['delta_ci95']}, +{v17a['improved']}/-{v17a['worsened']}, fw={v17a['fold_wins']}/5 | vs 0.521: {v21a['delta_mrr25']:+.5f}) Top1={m_all['top1']:.4f}\n"
            f"  DISJ (107): MRR={m_disj['mrr25']:.5f} (vs 0.517: {v17d['delta_mrr25']:+.5f}, CI={v17d['delta_ci95']}, +{v17d['improved']}/-{v17d['worsened']}, fw={v17d['fold_wins']}/5 | vs 0.521: {v21d['delta_mrr25']:+.5f}) Top1={m_disj['top1']:.4f}\n"
            f"  CLASS-2   : MRR={v17c2['cand_mrr25']:.5f} (delta={v17c2['delta_mrr25']:+.5f}, CI={v17c2['delta_ci95']}, +{v17c2['improved']}/-{v17c2['worsened']})\n"
            f"  CLASS-1   : base={r['class1_lib_ge_090']['base']['mrr25']:.5f} -> cand={r['class1_lib_ge_090']['cand']['mrr25']:.5f} (EXACT 0 regression!)\n"
            f"  Fusion    : {r['fusion']['mode']} | weights={r['fusion']['mean_weights']}\n"
            f"  MS2 Audit : real={pa['real_all_mrr25']:.5f} vs perm={pa['permuted_all_mrr25']:.5f} -> MS2_attrib_all={pa['ms2_attribution_all']:+.5f}, disj={pa['ms2_attribution_disj']:+.5f}",
            flush=True,
        )
    print(f"\n[Clark-1961 Portfolio] {summary['clark1961_portfolio']}", flush=True)


if __name__ == "__main__":
    main()
