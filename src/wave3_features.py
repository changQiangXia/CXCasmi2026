#!/usr/bin/env python3
"""Zero-skew shared feature builders for Wave-3 Two-Level Candidates (S3-v3 & S4-v3).

Level-1 (`build_level1_np_features`):
  - Uses ONLY 100% real, test-time-identical MS2 + Physics channels (ZERO baseline_rank,
    ZERO ice/gl, ZERO bio-prior). Trained on 1,500 real Natural Products (`Cohort-NP1500`,
    29,735 candidates) and evaluated 100% ZERO-SHOT on `Cohort B` and Kaggle hidden test!

Level-2 (`build_level2_rerank_features`):
  - Combines the Level-1 `np_ms2_core` score with live upstream `inv_baseline_rank`, `ice`,
    `gl`, `dreams_v3_*`, `dreams_v2_*`, `fr_score`, physical `frag_*`, `adduct_physics_*`,
    and (for S3-v3 ONLY) MS2-gated PubChemLite/LOTUS bio-prior (`gated_bio_*`).
  - Uses safe 2-isomer non-degenerate standardization (`std_floor = 0.15` for tiny groups)
    so 2-isomer pairs never blow up noise into +/-1.0!
"""

from __future__ import annotations

import numpy as np
import pandas as pd

L1_DIRECT_CHANNELS = [
    "dreams_v3_cos",
    "dreams_v3_fp",
    "dreams_v2_cos",
    "dreams_v2_fp",
    "dreams_v23_cos",
    "dreams_v23_fp",
    "fr_score",
    "frag_share_le2",
    "frag_sqrt_share_le2",
    "frag_top5_le2",
    "frag_top10_le2",
    "neg_frag_n_unexpl_top10",
    "neg_cand_abs_ppm_cal",
    "adduct_smarts_total_compat",
]

L1_CONTEXT_COLS = [
    "frag_only1cut",
    "frag_neg_mode",
    "query_mass_iqr_ppm",
    "has_dual_mode",
    "has_na_adduct",
    "has_fa_adduct",
    "has_dual_bpi",
    "log_pos_neg_bpi_ratio",
    "adduct_smarts_neg_match",
    "adduct_smarts_pos_match",
    "adduct_smarts_na_match",
    "adduct_smarts_fa_match",
    "adduct_smarts_h2o_match",
    "adduct_smarts_bpi_compat",
]

L2_DIRECT_CHANNELS = [
    "inv_baseline_rank",
    "np_ms2_core",
    "np_ms2_lgb",
    "np_ms2_lin",
    "dreams_v23_cos",
    "dreams_v3_cos",
    "dreams_v3_fp",
    "dreams_v2_cos",
    "fr_score",
    "ice",
    "gl",
    "ice_gl_mean",
    "frag_top10_le2",
    "frag_sqrt_share_le2",
    "neg_cand_abs_ppm_cal",
    "adduct_smarts_total_compat",
]

L2_CONTEXT_COLS = [
    "library_max",
    "proxy_gl",
    "frag_only1cut",
    "frag_neg_mode",
    "query_mass_iqr_ppm",
    "has_dual_mode",
    "has_na_adduct",
    "has_dual_bpi",
    "log_pos_neg_bpi_ratio",
]

GATED_BIO_COLS_V3 = [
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

FORBIDDEN_PURE_MS2_PATTERNS = (
    "bio_",
    "lotus",
    "lpmid",
    "lsid",
    "pubchem",
    "src_mask",
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "neural_",
)


def _safe_group_z(vals: pd.Series, groups: pd.Series, *, small_group_std_floor: float = 0.15) -> pd.Series:
    """Within-molecule z-score that prevents 2-isomer noise blowup into +/-1."""
    grp = vals.groupby(groups, sort=False)
    mu = grp.transform("mean")
    sd = grp.transform("std").fillna(0.0)
    cnt = grp.transform("count")
    # For small groups (<= 2 valid items), enforce a non-zero std floor so tiny noise doesn't saturate
    eff_sd = np.where(cnt <= 2, np.maximum(sd.to_numpy(dtype=np.float64), small_group_std_floor), sd.to_numpy(dtype=np.float64))
    eff_sd = np.where(eff_sd <= 1e-8, np.nan, eff_sd)
    z = (vals.to_numpy(dtype=np.float64) - mu.to_numpy(dtype=np.float64)) / eff_sd
    return pd.Series(np.clip(z, -4.0, 4.0), index=vals.index, dtype=np.float32).fillna(0.0)


def _ensure_derived_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    groups = out["molecule_id"].astype(str)

    # Signed physical channels
    if "neg_frag_n_unexpl_top10" not in out.columns:
        v = pd.to_numeric(out.get("frag_n_unexpl_top10", np.nan), errors="coerce")
        out["neg_frag_n_unexpl_top10"] = (-v).astype(np.float32)
    if "neg_cand_abs_ppm_cal" not in out.columns:
        v = pd.to_numeric(out.get("cand_abs_ppm_cal", np.nan), errors="coerce")
        out["neg_cand_abs_ppm_cal"] = (-v).astype(np.float32)

    # Dual-architecture DreaMS v2+v3 blends (strictly per-molecule standardized)
    v3c = pd.to_numeric(out.get("dreams_v3_cos", np.nan), errors="coerce")
    v2c = pd.to_numeric(out.get("dreams_v2_cos", np.nan), errors="coerce")
    v3f = pd.to_numeric(out.get("dreams_v3_fp", np.nan), errors="coerce")
    v2f = pd.to_numeric(out.get("dreams_v2_fp", np.nan), errors="coerce")

    z_v3c = _safe_group_z(v3c, groups, small_group_std_floor=0.05)
    z_v2c = _safe_group_z(v2c, groups, small_group_std_floor=0.05)
    z_v3f = _safe_group_z(v3f, groups, small_group_std_floor=0.05)
    z_v2f = _safe_group_z(v2f, groups, small_group_std_floor=0.05)
    out["dreams_v23_cos"] = (0.65 * z_v3c + 0.35 * z_v2c).astype(np.float32)
    out["dreams_v23_fp"] = (0.75 * z_v3f + 0.25 * z_v2f).astype(np.float32)

    if "baseline_rank" in out.columns:
        br = pd.to_numeric(out["baseline_rank"], errors="coerce").fillna(25.0).clip(lower=1.0)
        out["inv_baseline_rank"] = (1.0 / br).astype(np.float32)
    else:
        out["inv_baseline_rank"] = np.float32(0.0)

    ice = pd.to_numeric(out.get("ice", np.nan), errors="coerce")
    gl = pd.to_numeric(out.get("gl", np.nan), errors="coerce")
    out["ice"] = ice.astype(np.float32)
    out["gl"] = gl.astype(np.float32)
    out["ice_gl_mean"] = pd.concat([ice, gl], axis=1).mean(axis=1).astype(np.float32)
    return out


def _build_channel_block(df: pd.DataFrame, channels: list[str], groups: pd.Series) -> dict[str, np.ndarray]:
    feats: dict[str, np.ndarray] = {}
    z_list: list[np.ndarray] = []
    for ch in channels:
        if ch in df.columns:
            s = pd.to_numeric(df[ch], errors="coerce").replace([np.inf, -np.inf], np.nan)
        else:
            s = pd.Series(np.nan, index=df.index, dtype=np.float32)
        valid = s.notna().astype(np.float32).to_numpy()
        raw = s.fillna(0.0).astype(np.float32).to_numpy()
        z = _safe_group_z(s, groups, small_group_std_floor=0.10).to_numpy(dtype=np.float32)
        grp = s.groupby(groups, sort=False)
        mx = grp.transform("max")
        gap = (mx - s).fillna(0.0).clip(lower=0.0, upper=10.0).astype(np.float32).to_numpy()
        pct = grp.rank(pct=True, method="average").fillna(0.5).astype(np.float32).to_numpy()

        feats[f"{ch}__raw"] = raw
        feats[f"{ch}__z"] = z
        feats[f"{ch}__gap"] = gap
        feats[f"{ch}__pct"] = pct
        feats[f"{ch}__valid"] = valid
        if ch not in ("inv_baseline_rank",):
            z_list.append(z)

    if z_list:
        Z = np.column_stack(z_list)
        feats["ms2_consensus_mean_z"] = Z.mean(axis=1).astype(np.float32)
        feats["ms2_consensus_std_z"] = Z.std(axis=1).astype(np.float32)
        feats["ms2_consensus_max_z"] = Z.max(axis=1).astype(np.float32)
        feats["ms2_consensus_min_z"] = Z.min(axis=1).astype(np.float32)
        feats["ms2_consensus_pos_votes"] = (Z > 0.25).mean(axis=1).astype(np.float32)
    return feats


def build_level1_np_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build 100% Pure-MS2+Physics Level-1 feature matrix (identical on NP1500, Cohort B, Test)."""
    work = _ensure_derived_base_columns(df)
    groups = work["molecule_id"].astype(str)
    feats = _build_channel_block(work, L1_DIRECT_CHANNELS, groups)
    for col in L1_CONTEXT_COLS:
        if col in work.columns:
            feats[f"ctx__{col}"] = (
                pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32).to_numpy()
            )
        else:
            feats[f"ctx__{col}"] = np.zeros(len(work), dtype=np.float32)

    X = pd.DataFrame(feats, index=df.index)
    lin_cols = [
        "dreams_v3_cos__z",
        "dreams_v3_fp__z",
        "dreams_v2_cos__z",
        "dreams_v23_cos__z",
        "fr_score__z",
        "frag_top10_le2__z",
        "frag_sqrt_share_le2__z",
        "neg_frag_n_unexpl_top10__z",
        "neg_cand_abs_ppm_cal__z",
        "adduct_smarts_total_compat__z",
        "ms2_consensus_mean_z",
    ]
    return X, list(X.columns), lin_cols


def add_ms2_gated_bioprior_v3(df: pd.DataFrame, *, class1_tau: float = 0.90) -> pd.DataFrame:
    """Compute MS2-consensus-gated PubChemLite/LOTUS bio-prior (0 on Class-1, smooth sigmoid MS2 gate)."""
    out = df.copy()
    groups = out["molecule_id"].astype(str)
    support_z = []
    for ch in [c for c in ["np_ms2_core", "dreams_v3_cos", "dreams_v2_cos", "fr_score", "ice", "gl", "frag_top10_le2"] if c in out.columns]:
        s = pd.to_numeric(out[ch], errors="coerce").replace([np.inf, -np.inf], np.nan)
        support_z.append(_safe_group_z(s, groups, small_group_std_floor=0.10))
    ms2_sup = pd.concat(support_z, axis=1).mean(axis=1) if support_z else pd.Series(0.0, index=out.index)
    sup_gate = 1.0 / (1.0 + np.exp(-(ms2_sup.to_numpy(dtype=np.float64) - 0.20)))
    lib_max = pd.to_numeric(out.get("library_max", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    gate = np.where(lib_max >= class1_tau, 0.0, sup_gate)
    out["bio_ms2_gate"] = gate.astype(np.float32)
    for col in [
        "bio_citation", "bio_origin", "bio_substances", "bio_breadth", "bio_docs",
        "bio_agreement", "bio_mass_score", "bio_formula_consensus", "bio_overlay_signal",
    ]:
        vals = pd.to_numeric(out.get(col, 0.0), errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float64)
        out[f"gated_{col}"] = (vals * gate).astype(np.float32)
    return out


def build_level2_rerank_features(
    df: pd.DataFrame,
    *,
    include_gated_bio: bool,
    class1_tau: float = 0.90,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build Level-2 reranking feature matrix for S3-v3 (+gated bio) or S4-v3 (100% pure MS2)."""
    work = _ensure_derived_base_columns(df)
    groups = work["molecule_id"].astype(str)
    feats = _build_channel_block(work, L2_DIRECT_CHANNELS, groups)
    for col in L2_CONTEXT_COLS:
        if col in work.columns:
            feats[f"ctx__{col}"] = (
                pd.to_numeric(work[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32).to_numpy()
            )
        else:
            feats[f"ctx__{col}"] = np.zeros(len(work), dtype=np.float32)

    X = pd.DataFrame(feats, index=df.index)
    # First column of lin_cols MUST be inv_baseline_rank__raw so Residual-SetMLP base_scale anchors cleanly!
    lin_cols = [
        "inv_baseline_rank__raw",
        "np_ms2_core__z",
        "dreams_v23_cos__z",
        "dreams_v3_fp__z",
        "fr_score__z",
        "ice__z",
        "gl__z",
        "ice_gl_mean__z",
        "frag_top10_le2__z",
        "neg_cand_abs_ppm_cal__z",
        "adduct_smarts_total_compat__z",
        "ms2_consensus_mean_z",
    ]
    if include_gated_bio:
        g = add_ms2_gated_bioprior_v3(work, class1_tau=class1_tau)
        for c in GATED_BIO_COLS_V3:
            X[c] = g[c].astype(np.float32)
        lin_cols = lin_cols + ["gated_bio_docs", "gated_bio_origin", "gated_bio_formula_consensus", "gated_bio_mass_score"]
    else:
        for col in X.columns:
            low = col.lower()
            for bad in FORBIDDEN_PURE_MS2_PATTERNS:
                if bad in low:
                    raise AssertionError(f"Pure-MS2 S4-v3 feature purity violated by column: {col}")
    return X, list(X.columns), lin_cols
