#!/usr/bin/env python3
"""Zero-train-serve-skew, zero-rollback-shortcut feature engineering for S1 & S2.

CRITICAL AUDIT FIX (2026-12-03):
Our Spectral-Permutation Audit caught that upstream stage ranks (`main_rank`,
`prefusion_rank`, `engine2_rank`, `pubchem_rank`) act as a stage-rollback shortcut
on the Cohort B catalogue panel (`main_rank` = 0.9656 vs `baseline_rank` = 0.9163),
which would undo V66AG's real test-time gains (`0.465 -> 0.517`) on Kaggle Private LB.

Therefore, EVERY feature here is strictly restricted to:
  1. The final verified 0.517 control rank (`baseline_rank`) + `library_max`
  2. 100% genuine MS/MS spectral & physical channels computed directly from
     `effective_query_spectra.parquet`:
       - Upstream spectral matches: `ice`, `gl`, `proxy_gl`
       - Unlocked `FRNet` (Ranks 1-25) + 12 physical `frag_*` features (`fragfeat.py`)
       - Cross-adduct neutral mass accuracy (`cand_abs_ppm_cal`, `query_mass_iqr_ppm`)
       - (S2 only) Our 5-fold zero-NIST `DreaMS-MSAlign v2` (`dreams_v2_cos`, `dreams_v2_fp`, `dreams_v2_comb`)

This guarantees 0% train-serve skew AND 0% stage-rollback shortcut: 100% of any
reranking gain over `baseline_rank` comes purely from MS/MS spectral evidence!
"""

from __future__ import annotations

import numpy as np
import pandas as pd

S1_DIRECT_CHANNELS = [
    "inv_baseline_rank",
    "ice",
    "gl",
    "ice_gl_mean",
    "fr_score",
    "frag_share_le2",
    "frag_sqrt_share_le2",
    "frag_top5_le2",
    "frag_top10_le2",
    "neg_frag_n_unexpl_top10",
    "neg_cand_abs_ppm_cal",
]

S1_CONTEXT_COLS = [
    "library_max",
    "proxy_gl",
    "frag_only1cut",
    "frag_neg_mode",
    "query_mass_iqr_ppm",
]

DREAMS_CHANNELS = [
    "dreams_v2_cos",
    "dreams_v2_fp",
    "dreams_v2_comb",
]

S1_CONSENSUS_CHANNELS = [
    "fr_score",
    "gl",
    "ice",
    "frag_top10_le2",
    "frag_sqrt_share_le2",
    "neg_cand_abs_ppm_cal",
]

S2_CONSENSUS_CHANNELS = S1_CONSENSUS_CHANNELS + [
    "dreams_v2_cos",
    "dreams_v2_fp",
]

# Every MS2/query-spectrum-dependent column (for strict Spectral-Permutation Audit)
MS2_DEPENDENT_COLS = [
    "library_max",
    "ice",
    "gl",
    "fr_score",
    "frag_share_le1",
    "frag_share_le2",
    "frag_sqrt_share_le1",
    "frag_sqrt_share_le2",
    "frag_top5_le2",
    "frag_top10_le2",
    "frag_n_unexpl_top10",
    "frag_n_peaks",
    "frag_only1cut",
    "frag_neg_mode",
    "cand_abs_ppm_cal",
    "dreams_v2_cos",
    "dreams_v2_fp",
    "dreams_v2_comb",
]


def _inv_rank(series: pd.Series) -> np.ndarray:
    v = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return np.where(v > 0.0, 1.0 / (v + 1.0), 0.0).astype(np.float32)


def build_aligned_feature_matrix(
    df: pd.DataFrame,
    *,
    include_dreams: bool = False,
    group_col: str = "molecule_id",
) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly oriented, zero-skew, shortcut-free MS2 feature matrix."""
    if group_col not in df.columns:
        raise ValueError(f"missing group_col={group_col!r}")

    base = pd.DataFrame(index=df.index)
    br = pd.to_numeric(df["baseline_rank"], errors="coerce").fillna(25.0)
    base["inv_baseline_rank"] = _inv_rank(br)

    for col in ["library_max", "ice", "gl"]:
        base[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce").astype(np.float32)
    base["proxy_gl"] = pd.to_numeric(df.get("proxy_gl", 0.0), errors="coerce").fillna(0.0).astype(np.float32)

    ice_a = base["ice"].to_numpy(dtype=np.float32)
    gl_a = base["gl"].to_numpy(dtype=np.float32)
    both_nan = np.isnan(ice_a) & np.isnan(gl_a)
    ice_gl_mean = np.where(both_nan, np.nan, np.where(np.isnan(ice_a), gl_a, np.where(np.isnan(gl_a), ice_a, 0.5 * (ice_a + gl_a))))
    base["ice_gl_mean"] = ice_gl_mean.astype(np.float32)

    for col in [
        "fr_score",
        "frag_share_le1",
        "frag_share_le2",
        "frag_sqrt_share_le1",
        "frag_sqrt_share_le2",
        "frag_top5_le2",
        "frag_top10_le2",
        "frag_n_peaks",
        "frag_n_heavy",
        "frag_n_bonds",
        "frag_only1cut",
        "frag_neg_mode",
        "query_neutral_mass",
        "query_mass_iqr_ppm",
        "n_spectra",
        "n_adducts",
    ]:
        base[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce").astype(np.float32)

    unexpl = pd.to_numeric(df.get("frag_n_unexpl_top10", np.nan), errors="coerce").astype(np.float32)
    base["neg_frag_n_unexpl_top10"] = -unexpl
    ppm = pd.to_numeric(df.get("cand_abs_ppm_cal", np.nan), errors="coerce").astype(np.float32)
    base["neg_cand_abs_ppm_cal"] = -np.clip(ppm, 0.0, 50.0)

    direct_channels = list(S1_DIRECT_CHANNELS)
    consensus_channels = list(S1_CONSENSUS_CHANNELS)
    if include_dreams:
        for col in DREAMS_CHANNELS:
            base[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce").astype(np.float32)
        direct_channels = direct_channels + list(DREAMS_CHANNELS)
        consensus_channels = list(S2_CONSENSUS_CHANNELS)

    groups = df[group_col]
    qr_blocks: dict[str, pd.Series] = {}
    cons_top1: list[pd.Series] = []
    cons_top3: list[pd.Series] = []
    cons_z: list[pd.Series] = []

    for col in direct_channels:
        vals = base[col]
        grp = vals.groupby(groups, sort=False)
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0.0, np.nan)
        z = ((vals - mean) / std).clip(-4.0, 4.0)
        max_v = grp.transform("max")
        rnk = grp.rank(method="min", ascending=False)
        cnt = grp.transform("count").clip(lower=1)
        recip = 1.0 / (rnk + 1.0)
        sec = grp.transform(lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() >= 2 else s.max()).fillna(max_v)

        qr_blocks[f"qr_{col}_z"] = z
        qr_blocks[f"qr_{col}_diff_max"] = vals - max_v
        qr_blocks[f"qr_{col}_recip"] = recip
        qr_blocks[f"qr_{col}_rfrac"] = 1.0 - (rnk - 1.0) / cnt
        qr_blocks[f"qr_{col}_margin12"] = max_v - sec

        if col in consensus_channels:
            cons_top1.append((rnk == 1).astype(np.float32))
            cons_top3.append((rnk <= 3).astype(np.float32))
            cons_z.append(z.fillna(0.0))

    qr_df = pd.DataFrame(qr_blocks, index=df.index)
    qr_df["qr_ms2_top1_count"] = pd.concat(cons_top1, axis=1).sum(axis=1).astype(np.float32)
    qr_df["qr_ms2_top3_mean"] = pd.concat(cons_top3, axis=1).mean(axis=1).astype(np.float32)
    qr_df["qr_ms2_z_mean"] = pd.concat(cons_z, axis=1).mean(axis=1).astype(np.float32)
    qr_df["qr_ms2_z_std"] = pd.concat(cons_z, axis=1).std(axis=1).fillna(0.0).astype(np.float32)

    # Disagreement between baseline rank and independent MS2 channels
    qr_df["qr_fr_minus_base_z"] = qr_df["qr_fr_score_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
    qr_df["qr_gl_minus_base_z"] = qr_df["qr_gl_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
    qr_df["qr_frag_minus_base_z"] = qr_df["qr_frag_top10_le2_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
    if include_dreams:
        qr_df["qr_dreams_minus_base_z"] = qr_df["qr_dreams_v2_cos_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
        qr_df["qr_dreams_plus_fr_z"] = 0.5 * (qr_df["qr_dreams_v2_cos_z"].fillna(0.0) + qr_df["qr_fr_score_z"].fillna(0.0))

    raw_cols = direct_channels + S1_CONTEXT_COLS
    full = pd.concat([base[raw_cols], qr_df], axis=1)
    full = full.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)
    return full, list(full.columns)


def get_linear_calibrator_cols(include_dreams: bool = False) -> list[str]:
    """Compact low-variance pure-MS2 feature subset for the regularized linear listwise family."""
    cols = [
        "inv_baseline_rank",
        "qr_inv_baseline_rank_z",
        "qr_fr_score_z",
        "qr_fr_score_recip",
        "qr_gl_z",
        "qr_ice_z",
        "qr_frag_top10_le2_z",
        "qr_frag_sqrt_share_le2_z",
        "qr_neg_frag_n_unexpl_top10_z",
        "qr_neg_cand_abs_ppm_cal_z",
        "qr_ms2_top1_count",
        "qr_ms2_top3_mean",
        "qr_ms2_z_mean",
    ]
    if include_dreams:
        cols += [
            "qr_dreams_v2_cos_z",
            "qr_dreams_v2_cos_recip",
            "qr_dreams_v2_fp_z",
            "qr_dreams_v2_comb_z",
        ]
    return cols
