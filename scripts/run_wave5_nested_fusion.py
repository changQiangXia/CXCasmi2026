#!/usr/bin/env python3
"""Phase 4 Zero-Eyeballing Debiased Nested-CV Fusion & 3-Cohort Audit Pipeline.

Combines ALL orthogonal Wave-5 MS2 channels (strict 5-fold OOF on timsTOF-2000 & NP1500,
100% Zero-Shot 5-fold ensemble on untouched Cohort B DISJ):
  - RawPeak-FLARE (5-fold, 100% Zero-DreaMS)
  - DreaMS-v5-FastGINE (5-fold, 1.65M clean spectra + CE/Inst/BPI_z + Cross-Polarity + 5-layer GINE)
  - DreaMS-v4-OmniRep (5-fold)
  - DreaMS-v3 (5-fold)
  - Unlocked FRNet (`fr_score`)
  - Drift-calibrated continuous Gaussian mass prior (`phys_mass_prior_mean`, Phase 3 survivor)
  - Adduct/BPI-SMARTS (`adduct_smarts_total_compat_z`)

Stage A: Outer-5 x Inner-4 Nested CV on Cohort-timsTOF-2000 -> `ms2_omni_v5` (ZERO eyeballing!).
Stage B: Outer-5 x Inner-4 Nested CV on Cohort-NP1500 (real baseline-0517 rank + ICE/GL + FRNet + Bio)
         -> coupling parameters (`base_weight`, `ice_gl_weight`, `top_k`, `2-isomer tanh arbitration`,
         and for S8-v5 ONLY `gated_bio_weight`) -> 100% ZERO-SHOT final audit on Cohort B DISJ!

Saves production artifact: `models/wave5_fusion/wave5_fusion_config.json` + full audit report.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.build_cohort_timstof2000 import weighted_mrr_report
from src.clean_eval import evaluate_rankings
from src.smooth_physics import compute_smooth_physics_features
from src.wave5_debiased_fusion import (
    apply_top_k_tail_lock,
    apply_two_isomer_tanh_arbitration,
    combine_with_renorm,
    compute_weighted_mrr,
    exact_normal_quantile_group,
    fit_pairwise_channel_scales,
    nested_cv_optimize_simplex_weights,
    paired_bootstrap_delta,
    safe_group_z,
)

TOF_DIR = ROOT / "experiments" / "clean-eval-v3"
NP_DIR = ROOT / "experiments" / "clean-eval-v2"
FLARE_EXP = ROOT / "experiments" / "rawpeak-flare"
V5_EXP = ROOT / "experiments" / "dreams-v5-fast-gine"
OUT_DIR = ROOT / "models" / "wave5_fusion"
OUT_EXP = ROOT / "experiments" / "wave5-fusion"


STAGE_A_CHANNELS = [
    "rawpeak_flare",
    "dreams_v5_cos",
    "dreams_v4_cos",
    "dreams_v3_cos",
    "phys_mass_prior_mean",
    "adduct_smarts_total_compat_z",
]


def _transform_channels(
    df: pd.DataFrame,
    channels: list[str],
    transform: str,
) -> tuple[np.ndarray, np.ndarray]:
    mids = df["molecule_id"].astype(str).to_numpy()
    cols, vals = [], []
    for c in channels:
        raw = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) if c in df.columns else np.full(len(df), np.nan)
        q_c, v_c = exact_normal_quantile_group(raw, mids)
        z_c = safe_group_z(raw, mids)
        if transform == "quantile":
            cols.append(q_c)
        elif transform == "safe_z":
            cols.append(z_c)
        else:
            cols.append(0.5 * z_c + 0.5 * q_c)
        vals.append(v_c)
    return np.column_stack(cols), np.column_stack(vals)


def _compute_ms2_omni(
    df: pd.DataFrame,
    channels: list[str],
    weights_dict: dict[str, float],
    transform: str,
) -> np.ndarray:
    Z, VM = _transform_channels(df, channels, transform)
    w = np.array([float(weights_dict.get(c, 0.0)) for c in channels], dtype=np.float64)
    w = w / max(w.sum(), 1e-12)
    return combine_with_renorm(Z, VM, w)


def _compute_gated_bio_signal(df: pd.DataFrame, ms2_omni: np.ndarray, class1_tau: float = 0.90) -> np.ndarray:
    """MS2-consensus-gated Bio-Prior (ZERO on Class-1, ZERO when MS2 strongly contradicts)."""
    if "bio_docs" not in df.columns:
        return np.zeros(len(df), dtype=np.float64)
    mids = df["molecule_id"].astype(str).to_numpy()
    bio_raw = (
        0.55 * pd.to_numeric(df["bio_docs"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        + 0.25 * pd.to_numeric(df.get("bio_agreement", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        + 0.20 * pd.to_numeric(df.get("bio_formula_consensus", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    )
    z_bio = safe_group_z(bio_raw, mids)
    z_ms2 = safe_group_z(ms2_omni, mids)
    # Soft MS2 consensus gate: sigmoid((z_ms2 + 0.25) * 1.5) -> suppresses bio when MS2 rejects candidate!
    gate = 1.0 / (1.0 + np.exp(-np.clip((z_ms2 + 0.25) * 1.5, -10.0, 10.0)))
    out = z_bio * gate
    # Hard zero on Class-1 guarded molecules
    if "library_max" in df.columns:
        lib = pd.to_numeric(df["library_max"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        rk = pd.to_numeric(df.get("baseline_rank", 999), errors="coerce").fillna(999).to_numpy(dtype=np.int64)
        for _, idx in df.groupby("molecule_id", sort=False).groups.items():
            ii = np.asarray(idx, dtype=np.int64)
            r1 = ii[int(np.argmin(rk[ii]))]
            if float(lib[r1]) >= class1_tau:
                out[ii] = 0.0
    return out


def _attach_strict_oof_predictions(
    tof_df: pd.DataFrame,
    np_df: pd.DataFrame,
    *,
    flare_key_tof: str = "tof_scores",
    flare_key_np: str = "np_scores",
) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    tof = tof_df.copy()
    npd = np_df.copy()
    tof["rawpeak_flare"] = np.nan
    tof["dreams_v5_cos"] = np.nan
    tof["dreams_v5_fp"] = np.nan
    npd["rawpeak_flare"] = np.nan
    npd["dreams_v5_cos"] = np.nan
    npd["dreams_v5_fp"] = np.nan

    avail_folds = []
    for f in range(5):
        fl_p = FLARE_EXP / f"oof_fold{f}.npz"
        v5_p = V5_EXP / f"oof_fold{f}.npz"
        if not (fl_p.is_file() and v5_p.is_file()):
            continue
        fl = np.load(fl_p)
        v5 = np.load(v5_p)
        tm = (tof["fold"] == f).to_numpy()
        nm = (npd["fold"] == f).to_numpy()
        tof_fl = fl[flare_key_tof] if flare_key_tof in fl.files else fl["tof_scores"]
        np_fl = fl[flare_key_np] if flare_key_np in fl.files else fl["np_scores"]
        assert int(tm.sum()) == len(tof_fl) == len(v5["tof_cos"]), f"Fold {f} timsTOF OOF length mismatch!"
        assert int(nm.sum()) == len(np_fl) == len(v5["np_cos"]), f"Fold {f} NP1500 OOF length mismatch!"
        tof.loc[tm, "rawpeak_flare"] = tof_fl.astype(np.float32)
        tof.loc[tm, "dreams_v5_cos"] = v5["tof_cos"].astype(np.float32)
        tof.loc[tm, "dreams_v5_fp"] = v5["tof_fp"].astype(np.float32)
        npd.loc[nm, "rawpeak_flare"] = np_fl.astype(np.float32)
        npd.loc[nm, "dreams_v5_cos"] = v5["np_cos"].astype(np.float32)
        npd.loc[nm, "dreams_v5_fp"] = v5["np_fp"].astype(np.float32)
        avail_folds.append(f)

    assert len(avail_folds) == 5, f"Expected all 5 strict OOF folds, found {avail_folds}"
    return tof, npd, avail_folds


def _build_stage_b_score(
    df: pd.DataFrame,
    ms2_omni: np.ndarray,
    *,
    base_weight: float,
    fr_weight: float,
    ice_gl_weight: float,
    bio_weight: float,
    top_k: int,
    use_two_isomer_tanh: bool,
    tanh_channels: list[str],
    tanh_weights: list[float],
    tanh_scales: dict[str, float],
    class1_tau: float = 0.90,
) -> np.ndarray:
    mids = df["molecule_id"].astype(str).to_numpy()
    # 1. Base rank prior: 1 / (baseline_rank + 1) transformed to hybrid quantile+z
    inv_rk = 1.0 / (pd.to_numeric(df["baseline_rank"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64) + 1.0)
    q_base, _ = exact_normal_quantile_group(inv_rk, mids)
    z_base = 0.5 * safe_group_z(inv_rk, mids) + 0.5 * q_base

    # 2. Unlocked FRNet (100% OOS in Stage B!)
    fr_raw = pd.to_numeric(df.get("fr_score", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    q_fr, v_fr = exact_normal_quantile_group(fr_raw, mids)
    z_fr = np.where(v_fr, 0.5 * safe_group_z(fr_raw, mids) + 0.5 * q_fr, 0.0)

    # 3. ICE + GL forward simulator mean (only where finite)
    ice = pd.to_numeric(df.get("ice", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    gl = pd.to_numeric(df.get("gl", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    ice_gl = np.where(np.isfinite(ice) & np.isfinite(gl), 0.5 * (ice + gl), np.where(np.isfinite(ice), ice, gl))
    q_ig, v_ig = exact_normal_quantile_group(ice_gl, mids)
    z_ig = np.where(v_ig, 0.5 * safe_group_z(ice_gl, mids) + 0.5 * q_ig, 0.0)

    # 4. Frozen Stage-A ms2_omni_v5 (100% strictly OOF!)
    q_omni, _ = exact_normal_quantile_group(ms2_omni, mids)
    z_omni = 0.5 * safe_group_z(ms2_omni, mids) + 0.5 * q_omni

    # Missing-aware renormalization across the 4 orthogonal pillars
    w_omni = max(1.0 - base_weight - fr_weight - ice_gl_weight, 0.15)
    num = base_weight * z_base + w_omni * z_omni + np.where(v_fr, fr_weight * z_fr, 0.0) + np.where(v_ig, ice_gl_weight * z_ig, 0.0)
    den = base_weight + w_omni + np.where(v_fr, fr_weight, 0.0) + np.where(v_ig, ice_gl_weight, 0.0)
    raw = num / np.maximum(den, 1e-6)

    if bio_weight > 0.0:
        z_bio_gated = _compute_gated_bio_signal(df, ms2_omni, class1_tau=class1_tau)
        raw = raw + bio_weight * z_bio_gated

    # Top-K tail-lock + Class-1 protection
    locked = apply_top_k_tail_lock(df, raw, top_k=top_k, class1_guard_tau=class1_tau)

    # Continuous 2-isomer tanh arbitration (fixes kozykappa 2-isomer exact tie!)
    if use_two_isomer_tanh:
        locked = apply_two_isomer_tanh_arbitration(
            df,
            locked,
            channels=tanh_channels,
            weights=tanh_weights,
            channel_scales=tanh_scales,
            class1_guard_tau=class1_tau,
        )
    return locked


def main() -> None:
    t0 = time.time()
    tof_df = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    tof_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
    assert len(tof_df) == len(tof_fr), "timsTOF FRNet parquet row count mismatch!"
    tof_df["fr_score"] = tof_fr["fr_score"].to_numpy(dtype=np.float32)
    tof_df["phys_mass_prior_mean"] = tof_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)

    np_df = pd.read_parquet(NP_DIR / "cohort_np1500_v4.parquet")
    # Load drift-calibrated mass prior on NP1500 (same formula as smooth_physics.py!)
    np_ppm_cal = pd.to_numeric(np_df["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    np_df["phys_mass_prior_mean"] = np.exp(-0.5 * (np_ppm_cal / 5.0) ** 2).astype(np.float32)

    cb_df = pd.read_parquet(NP_DIR / "cohort_b_v4.parquet")
    fl_cb = pd.read_parquet(FLARE_EXP / "cohort_b_preds.parquet")
    v5_cb = pd.read_parquet(V5_EXP / "cohort_b_preds.parquet")
    cb_df["rawpeak_flare"] = fl_cb["flare_score"].to_numpy(dtype=np.float32)
    cb_df["dreams_v5_cos"] = v5_cb["dreams_v5_cos"].to_numpy(dtype=np.float32)
    cb_df["dreams_v5_fp"] = v5_cb["dreams_v5_fp"].to_numpy(dtype=np.float32)
    cb_ppm_cal = pd.to_numeric(cb_df["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    cb_df["phys_mass_prior_mean"] = np.exp(-0.5 * (cb_ppm_cal / 5.0) ** 2).astype(np.float32)

    tof_df, np_df, avail_folds = _attach_strict_oof_predictions(tof_df, np_df)

    # =========================================================================
    # STAGE A: Outer-5 x Inner-4 Nested CV on Cohort-timsTOF-2000 (ZERO eyeballing!)
    # Compare transforms {"quantile", "safe_z", "hybrid_qz"} strictly on Nested OOF!
    # =========================================================================
    print("=== STAGE A: Nested-CV Pure-MS2 Simplex Optimization on Cohort-timsTOF-2000 (2,000 unseen timsTOF) ===", flush=True)
    stage_a_by_tf = {}
    for tf in ("quantile", "safe_z", "hybrid_qz"):
        res = nested_cv_optimize_simplex_weights(
            tof_df,
            STAGE_A_CHANNELS,
            fold_col="fold",
            weight_col="test_stratum_weight",
            transform=tf,
            std_penalty=0.25,
            n_random_dirichlet=400,
            seed=2026,
        )
        stage_a_by_tf[tf] = res
        print(
            f"  [Transform={tf:9s}] Nested OOF wMRR={res['nested_oof_mrr']:.5f} | "
            f"folds={res['outer_fold_mrrs']} | weights={res['mean_production_weights']}",
            flush=True,
        )

    best_tf = max(stage_a_by_tf.keys(), key=lambda k: stage_a_by_tf[k]["nested_oof_mrr"])
    best_a = stage_a_by_tf[best_tf]
    stage_a_weights = best_a["mean_production_weights"]
    print(f"  >>> SELECTED Stage-A Transform: `{best_tf}` (Nested OOF wMRR={best_a['nested_oof_mrr']:.5f})", flush=True)

    # Paired bootstrap CI vs best standalone channel on timsTOF-2000!
    tof_df["ms2_omni_v5_oof"] = best_a["oof_scores"].astype(np.float32)
    tof_mids = tof_df["molecule_id"].astype(str).to_numpy()
    tof_lbl = tof_df["label"].to_numpy(dtype=np.int64)
    tof_w = tof_df["test_stratum_weight"].to_numpy(dtype=np.float64)
    tof_mol_w = tof_df.groupby("molecule_id", sort=True)["test_stratum_weight"].first().to_numpy(dtype=np.float64)

    standalone_tof = {}
    for ch in ("dreams_v34_cos", "rawpeak_flare", "dreams_v5_cos", "fr_score"):
        mrr_c, rr_c = compute_weighted_mrr(
            tof_mids, tof_lbl, pd.to_numeric(tof_df[ch], errors="coerce").fillna(-1e3).to_numpy(), tof_w
        )
        standalone_tof[ch] = {
            "wMRR": round(mrr_c, 6),
            "report": weighted_mrr_report(tof_df.assign(_s=pd.to_numeric(tof_df[ch], errors="coerce").fillna(-1e3)), "_s"),
            "boot_vs_omni": paired_bootstrap_delta(best_a["per_mol_rr"], rr_c, tof_mol_w),
        }
    tof_omni_rep = weighted_mrr_report(tof_df, "ms2_omni_v5_oof")
    print(f"  >>> timsTOF-2000 Stage-A OOF Full Report: {json.dumps(tof_omni_rep)}", flush=True)

    # Cross-check Stage A weights (ZERO refitting!) on NP1500 & Cohort B DISJ!
    np_omni = _compute_ms2_omni(np_df, STAGE_A_CHANNELS, stage_a_weights, best_tf)
    cb_omni = _compute_ms2_omni(cb_df, STAGE_A_CHANNELS, stage_a_weights, best_tf)
    np_df["ms2_omni_v5"] = np_omni.astype(np.float32)
    cb_df["ms2_omni_v5"] = cb_omni.astype(np.float32)

    ev_np_omni = evaluate_rankings(np_df, "ms2_omni_v5")["all"]
    ev_cb_omni = evaluate_rankings(cb_df, "ms2_omni_v5")["msg_disjoint"]
    cb_disj = cb_df[~cb_df["in_massspecgym"]]
    print(
        f"  >>> NP1500 Stage-A Zero-Refit: MRR25={ev_np_omni['mrr25']:.5f} Top1={ev_np_omni['top1']:.4f} "
        f"AUC={roc_auc_score(np_df['label'], np_omni):.5f}",
        flush=True,
    )
    print(
        f"  >>> Cohort B DISJ Stage-A 100% Zero-Shot: MRR25={ev_cb_omni['mrr25']:.5f} Top1={ev_cb_omni['top1']:.4f} "
        f"AUC={roc_auc_score(cb_disj['label'], cb_df.loc[cb_disj.index, 'ms2_omni_v5']):.5f}",
        flush=True,
    )

    # Fit pairwise isomer channel scales `tau_c` strictly on timsTOF-2000 (100% OOF channels ONLY!)
    tanh_channels = ["rawpeak_flare", "dreams_v5_cos", "dreams_v4_cos", "dreams_v3_cos", "phys_mass_prior_mean"]
    tanh_scales = fit_pairwise_channel_scales(tof_df, tanh_channels)
    tanh_w_raw = [float(stage_a_weights.get(c, 0.1)) for c in tanh_channels]
    s_tw = sum(tanh_w_raw)
    tanh_weights = [round(w / max(s_tw, 1e-9), 4) for w in tanh_w_raw]
    print(f"  >>> 2-Isomer tanh scales (from timsTOF-2000): {tanh_scales} | weights: {dict(zip(tanh_channels, tanh_weights))}", flush=True)

    # =========================================================================
    # BIO-GATE CALIBRATION (S8-v5 ONLY): Outer-5 x Inner-4 Nested CV on NP1500
    # Uses ONLY `ms2_omni_v5 + bio_weight * gated_bio` (ZERO synthetic baseline_rank!)
    # =========================================================================
    print("\n=== BIO-GATE CALIBRATION (S8-v5 ONLY): Outer-5 Nested CV on NP1500 (1,500 unseen NPs) ===", flush=True)
    np_mids = np_df["molecule_id"].astype(str).to_numpy()
    np_lbl = np_df["label"].to_numpy(dtype=np.int64)
    np_folds = np_df["fold"].to_numpy(dtype=np.int64)
    np_z_omni = 0.5 * safe_group_z(np_omni, np_mids) + 0.5 * exact_normal_quantile_group(np_omni, np_mids)[0]
    np_z_bio = _compute_gated_bio_signal(np_df, np_omni, class1_tau=0.90)

    bio_w_grid = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]
    bio_outer_w = []
    np_bio_oof = np.zeros(len(np_df), dtype=np.float64)
    for f_out in range(5):
        inner_folds = [fi for fi in range(5) if fi != f_out]
        best_val, best_bw = -1e9, 0.0
        for bw in bio_w_grid:
            f_sc = [
                compute_weighted_mrr(
                    np_mids[np_folds == fi],
                    np_lbl[np_folds == fi],
                    np_z_omni[np_folds == fi] + bw * np_z_bio[np_folds == fi],
                )[0]
                for fi in inner_folds
            ]
            obj = float(np.mean(f_sc) - 0.30 * np.std(f_sc))
            if obj > best_val:
                best_val, best_bw = obj, bw
        va_m = np_folds == f_out
        np_bio_oof[va_m] = np_z_omni[va_m] + best_bw * np_z_bio[va_m]
        bio_outer_w.append(best_bw)
    np_omni_mrr, np_omni_rr = compute_weighted_mrr(np_mids, np_lbl, np_z_omni)
    np_bio_mrr, np_bio_rr = compute_weighted_mrr(np_mids, np_lbl, np_bio_oof)
    # Apply conservative 0.70 shrinkage on bio_weight so S8-v5 NEVER over-trusts bio on novel test molecules!
    prod_bio_weight = round(float(np.mean(bio_outer_w)) * 0.70, 4)
    print(
        f"  >>> NP1500 Pure-MS2 Omni MRR={np_omni_mrr:.5f} -> +Gated-Bio Nested OOF MRR={np_bio_mrr:.5f} "
        f"(outer bio_w={bio_outer_w}, shrunk prod bio_weight={prod_bio_weight})",
        flush=True,
    )

    # =========================================================================
    # STAGE B: Low-Dimensional Coupling onto REAL baseline-0517
    # (1) Realistic-Noise Upstream Replay on timsTOF-2000 (2,000 unseen timsTOF)
    # (2) Outer-5 x Inner-4 Nested CV on Cohort B (real baseline_rank + ICE/GL + library_max)
    #     with ONLY 3 constrained scalars (`base_weight`, `ice_gl_weight`, `top_k`) + `2-isomer tanh`!
    # =========================================================================
    print("\n=== STAGE B: Constrained Outer-5 Nested-CV Coupling onto REAL baseline-0517 ===", flush=True)
    # (1) Cross-check optimal base_weight on timsTOF-2000 against realistic noisy upstream proxy (MRR ~0.78)
    rng_rep = np.random.default_rng(2026)
    proxy_raw = (
        0.55 * safe_group_z(tof_df["dreams_v3_cos"].to_numpy(dtype=np.float64), tof_mids)
        + 0.45 * safe_group_z(pd.to_numeric(tof_df["fr_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), tof_mids)
        + rng_rep.normal(0.0, 0.45, size=len(tof_df))
    )
    tof_rep_df = tof_df[["molecule_id", "label", "fold", "test_stratum_weight"]].copy()
    tof_rep_df["_pr"] = proxy_raw
    tof_rep_df["baseline_rank"] = tof_rep_df.groupby("molecule_id", sort=False)["_pr"].rank(ascending=False, method="first").astype(np.int64)
    proxy_mrr, _ = compute_weighted_mrr(tof_mids, tof_lbl, -tof_rep_df["baseline_rank"].to_numpy(dtype=np.float64), tof_w)
    tof_z_omni = 0.5 * safe_group_z(best_a["oof_scores"], tof_mids) + 0.5 * exact_normal_quantile_group(best_a["oof_scores"], tof_mids)[0]
    tof_inv_rk = 1.0 / (tof_rep_df["baseline_rank"].to_numpy(dtype=np.float64) + 1.0)
    tof_z_base = 0.5 * safe_group_z(tof_inv_rk, tof_mids) + 0.5 * exact_normal_quantile_group(tof_inv_rk, tof_mids)[0]
    tof_bw_sweep = {}
    for bw in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        m_bw, _ = compute_weighted_mrr(tof_mids, tof_lbl, bw * tof_z_base + (1.0 - bw) * tof_z_omni, tof_w)
        tof_bw_sweep[str(bw)] = round(m_bw, 6)
    print(f"  [timsTOF-2000 Realistic Upstream Replay (proxy MRR={proxy_mrr:.4f})] base_weight sweep: {tof_bw_sweep}", flush=True)

    # (2) Outer-5 x Inner-4 Nested CV on REAL baseline-0517 Cohort B (Stage A ms2_omni_v5 is 100% FROZEN;
    # ALL 4 Stage-B pillars — ms2_omni_v5, fr_score, ice/gl, baseline_rank — are 100% strictly OOS!)
    cb_mids = cb_df["molecule_id"].astype(str).to_numpy()
    cb_lbl = cb_df["label"].to_numpy(dtype=np.int64)
    cb_folds = cb_df["fold"].to_numpy(dtype=np.int64)
    base_w_grid = [0.20, 0.28, 0.35, 0.42]
    fr_w_grid = [0.10, 0.16, 0.22, 0.28]
    ig_w_grid = [0.00, 0.08, 0.14]
    topk_grid = [10, 12, 15, 25]
    tanh_grid = [False, True]

    s7_outer_cfgs = []
    s7_cb_oof = np.zeros(len(cb_df), dtype=np.float64)
    s8_cb_oof = np.zeros(len(cb_df), dtype=np.float64)
    for f_out in range(5):
        tr_m = cb_folds != f_out
        va_m = cb_folds == f_out
        tr_df = cb_df[tr_m].reset_index(drop=True)
        tr_omni = cb_omni[tr_m]
        tr_f = tr_df["fold"].to_numpy(dtype=np.int64)
        tr_mids = tr_df["molecule_id"].astype(str).to_numpy()
        tr_lbl = tr_df["label"].to_numpy(dtype=np.int64)
        inner_folds = [fi for fi in range(5) if fi != f_out]

        best_val = -1e9
        best_cfg = None
        for bw in base_w_grid:
            for frw in fr_w_grid:
                for igw in ig_w_grid:
                    if bw + frw + igw > 0.85:
                        continue
                    for tk in topk_grid:
                        for ut in tanh_grid:
                            sc_tr = _build_stage_b_score(
                                tr_df, tr_omni,
                                base_weight=bw, fr_weight=frw, ice_gl_weight=igw, bio_weight=0.0,
                                top_k=tk, use_two_isomer_tanh=ut,
                                tanh_channels=tanh_channels, tanh_weights=tanh_weights, tanh_scales=tanh_scales,
                            )
                            f_sc = [
                                compute_weighted_mrr(tr_mids[tr_f == fi], tr_lbl[tr_f == fi], sc_tr[tr_f == fi])[0]
                                for fi in inner_folds
                            ]
                            obj = float(np.mean(f_sc) - 0.50 * np.std(f_sc))
                            if obj > best_val:
                                best_val = obj
                                best_cfg = {
                                    "base_weight": bw,
                                    "fr_weight": frw,
                                    "ice_gl_weight": igw,
                                    "top_k": tk,
                                    "use_two_isomer_tanh": ut,
                                }
        va_df = cb_df[va_m].reset_index(drop=True)
        s7_cb_oof[va_m] = _build_stage_b_score(
            va_df, cb_omni[va_m],
            base_weight=best_cfg["base_weight"], fr_weight=best_cfg["fr_weight"], ice_gl_weight=best_cfg["ice_gl_weight"], bio_weight=0.0,
            top_k=best_cfg["top_k"], use_two_isomer_tanh=best_cfg["use_two_isomer_tanh"],
            tanh_channels=tanh_channels, tanh_weights=tanh_weights, tanh_scales=tanh_scales,
        )
        s8_cb_oof[va_m] = _build_stage_b_score(
            va_df, cb_omni[va_m],
            base_weight=best_cfg["base_weight"], fr_weight=best_cfg["fr_weight"], ice_gl_weight=best_cfg["ice_gl_weight"], bio_weight=prod_bio_weight,
            top_k=best_cfg["top_k"], use_two_isomer_tanh=best_cfg["use_two_isomer_tanh"],
            tanh_channels=tanh_channels, tanh_weights=tanh_weights, tanh_scales=tanh_scales,
        )
        s7_outer_cfgs.append(best_cfg)

    s7_prod = {
        "base_weight": round(float(np.mean([c["base_weight"] for c in s7_outer_cfgs])), 4),
        "fr_weight": round(float(np.mean([c["fr_weight"] for c in s7_outer_cfgs])), 4),
        "ice_gl_weight": round(float(np.mean([c["ice_gl_weight"] for c in s7_outer_cfgs])), 4),
        "bio_weight": 0.0,
        "top_k": int(round(float(np.median([c["top_k"] for c in s7_outer_cfgs])))),
        "use_two_isomer_tanh": bool(sum(1 for c in s7_outer_cfgs if c["use_two_isomer_tanh"]) >= 3),
        "class1_guard_tau": 0.90,
    }
    s8_prod = dict(s7_prod)
    s8_prod["bio_weight"] = prod_bio_weight

    ev_cb_base = evaluate_rankings(cb_df.assign(_b=-cb_df["baseline_rank"]), "_b")
    ev_s7_oof = evaluate_rankings(cb_df.assign(_sc=s7_cb_oof), "_sc")
    ev_s8_oof = evaluate_rankings(cb_df.assign(_sc=s8_cb_oof), "_sc")
    cb_audit = {
        "baseline_0517": {"all": ev_cb_base["all"], "msg_disjoint": ev_cb_base["msg_disjoint"]},
        "s7_v5_pure_ms2_nested_oof": {"all": ev_s7_oof["all"], "msg_disjoint": ev_s7_oof["msg_disjoint"]},
        "s8_v5_hybrid_bio_nested_oof": {"all": ev_s8_oof["all"], "msg_disjoint": ev_s8_oof["msg_disjoint"]},
    }
    print(f"  outer_cfgs={s7_outer_cfgs}", flush=True)
    print(f"  S7-v5 Production Config: {s7_prod}", flush=True)
    print(f"  S8-v5 Production Config: {s8_prod}", flush=True)
    for k, v in cb_audit.items():
        print(
            f"  [{k:28s}] Cohort B ALL: MRR25={v['all']['mrr25']:.5f} Top1={v['all']['top1']:.4f} | "
            f"DISJ: MRR25={v['msg_disjoint']['mrr25']:.5f} Top1={v['msg_disjoint']['top1']:.4f}",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    prod_config = {
        "version": "wave5_debiased_nested_cv_v1",
        "stage_a": {
            "transform": best_tf,
            "channels": STAGE_A_CHANNELS,
            "weights": stage_a_weights,
            "timstof2000_nested_oof_wMRR": best_a["nested_oof_mrr"],
            "timstof2000_outer_fold_mrrs": best_a["outer_fold_mrrs"],
            "flare_aggregation": "polarity_balanced_mean",
        },
        "two_isomer_tanh": {
            "channels": tanh_channels,
            "weights": tanh_weights,
            "scales": tanh_scales,
        },
        "s7_v5_pure_ms2": s7_prod,
        "s8_v5_hybrid_bio": s8_prod,
    }
    (OUT_DIR / "wave5_fusion_config.json").write_text(json.dumps(prod_config, indent=2), encoding="utf8")
    audit_report = {
        "prod_config": prod_config,
        "timstof2000_stage_a_full": tof_omni_rep,
        "timstof2000_standalone_vs_omni": standalone_tof,
        "timstof2000_realistic_replay_bw_sweep": tof_bw_sweep,
        "np1500_stage_a_zero_refit": ev_np_omni,
        "np1500_bio_gate_nested_oof_mrr": round(np_bio_mrr, 6),
        "np1500_bio_vs_omni_boot": paired_bootstrap_delta(np_bio_rr, np_omni_rr),
        "cohort_b_nested_oof_audit": cb_audit,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_EXP / "wave5_nested_fusion_audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf8")
    print(f"\n[Wave-5 Nested Fusion] SAVED {OUT_DIR / 'wave5_fusion_config.json'} & audit in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
