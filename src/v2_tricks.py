"""Leak-safe T1-T4 transforms for the CASMI 2026 S1/S2 v2 ablations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import re

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FORBIDDEN_FEATURES = {
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "pubchem_rank",
}
FORBIDDEN_PREFIXES = ("neural_",)

T3_BASE_CHANNELS = [
    "fr_score",
    "ice",
    "gl",
    "frag_top10_le2",
]
T3_ISOMER_CHANNELS = [
    "fr_score",
    "gl",
    "ice",
    "frag_top10_le2",
    "frag_sqrt_share_le2",
    "neg_frag_n_unexpl_top10",
    "neg_cand_abs_ppm_cal",
]
T3_DREAMS_CHANNELS = ["dreams_v2_cos", "dreams_v2_fp"]

ALL_MS2_COLUMNS = [
    "library_max",
    "ice",
    "gl",
    "proxy_gl",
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
    "cand_mass_ppm",
    "cand_abs_ppm_cal",
    "query_neutral_mass",
    "query_mass_iqr_ppm",
    "dreams_v2_cos",
    "dreams_v2_fp",
    "dreams_v2_comb",
]

MASSES = {
    "C": 12.0,
    "H": 1.00782503223,
    "N": 14.00307400443,
    "O": 15.99491461957,
    "S": 31.9720711744,
    "P": 30.97376199842,
    "F": 18.99840316273,
    "Cl": 34.968852682,
    "Br": 78.9183376,
    "I": 126.9044719,
    "Si": 27.976926535,
}


def assert_s1_feature_purity(features: Sequence[str]) -> None:
    """Fail closed if S1 sees a forbidden rollout shortcut or bio prior."""
    bad = []
    for feature in features:
        low = feature.lower()
        if feature in FORBIDDEN_FEATURES or feature.startswith(FORBIDDEN_PREFIXES):
            bad.append(feature)
        if any(token in low for token in ("bio_", "lpmid", "lotus", "lsid", "src_mask")):
            bad.append(feature)
    if bad:
        raise ValueError(f"S1 purity violation: {sorted(set(bad))}")


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def build_hierarchical_formula_features(
    df: pd.DataFrame,
    *,
    group_col: str = "molecule_id",
    formula_col: str = "formula",
    include_dreams: bool = False,
) -> pd.DataFrame:
    """T3 formula aggregates plus a two-isomer-safe within-formula microscope."""
    channels = list(T3_BASE_CHANNELS)
    isomer_channels = list(T3_ISOMER_CHANNELS)
    if include_dreams:
        channels.extend(T3_DREAMS_CHANNELS)
        isomer_channels.extend(T3_DREAMS_CHANNELS)
    work = df.copy()
    if "neg_frag_n_unexpl_top10" not in work.columns and "frag_n_unexpl_top10" in work.columns:
        work["neg_frag_n_unexpl_top10"] = -_safe_numeric(work["frag_n_unexpl_top10"])
    if "neg_cand_abs_ppm_cal" not in work.columns and "cand_abs_ppm_cal" in work.columns:
        work["neg_cand_abs_ppm_cal"] = -_safe_numeric(work["cand_abs_ppm_cal"]).clip(0.0, 50.0)
    required = {group_col, formula_col, *channels, *isomer_channels}
    missing = required - set(work.columns)
    if missing:
        raise ValueError(f"missing T3 columns: {sorted(missing)}")

    groups = work[group_col].astype(str)
    formulas = work[formula_col].fillna("").astype(str)
    formula_groups = [groups, formulas]
    mol_n = groups.groupby(groups, sort=False).transform("size").astype(float)
    formula_size = work.groupby(formula_groups, sort=False)[group_col].transform("size").astype(float)
    blocks: dict[str, pd.Series] = {
        "formula_size": formula_size,
        "formula_size_frac": formula_size / mol_n.clip(lower=1.0),
    }

    for channel in dict.fromkeys([*channels, *isomer_channels]):
        values = _safe_numeric(work[channel])
        grouped = values.groupby(formula_groups, sort=False)
        blocks[f"formula_{channel}_max"] = grouped.transform("max")
        blocks[f"formula_{channel}_mean"] = grouped.transform("mean")

    for channel in isomer_channels:
        values = _safe_numeric(work[channel])
        formula_mean = values.groupby(formula_groups, sort=False).transform("mean")
        molecule_std = values.groupby(groups, sort=False).transform("std")
        finite_molecule_std = molecule_std[np.isfinite(molecule_std) & (molecule_std > 1e-8)]
        global_scale = float(finite_molecule_std.median()) if len(finite_molecule_std) else 1.0
        denominator = molecule_std.where(molecule_std > 1e-8, max(global_scale, 1e-6))
        within_rank = values.groupby(formula_groups, sort=False).rank(
            method="min", ascending=False
        )
        active = formula_size >= 2
        blocks[f"wf_{channel}_diff_mean_norm"] = np.where(
            active,
            np.clip((values - formula_mean) / denominator, -4.0, 4.0),
            0.0,
        )
        blocks[f"wf_{channel}_diff_max"] = np.where(
            active, values - blocks[f"formula_{channel}_max"], 0.0
        )
        blocks[f"wf_{channel}_recip_rank"] = np.where(
            active, 1.0 / (within_rank + 1.0), 0.0
        )
        blocks[f"wf_{channel}_top1"] = np.where(active & within_rank.eq(1), 1.0, 0.0)

    out = pd.DataFrame(blocks, index=work.index)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


def _group_positions(group_ids: np.ndarray) -> list[np.ndarray]:
    order: dict[str, list[int]] = {}
    for index, group in enumerate(group_ids):
        order.setdefault(str(group), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in order.values()]


def lexsort_zero_tie(
    scores: np.ndarray,
    baseline_rank: np.ndarray,
    secondary_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic descending index order; lower baseline_rank breaks ties."""
    scores = np.asarray(scores, dtype=float)
    baseline_rank = np.asarray(baseline_rank, dtype=float)
    if secondary_scores is None:
        return np.lexsort((baseline_rank, -scores))
    return np.lexsort((baseline_rank, -np.asarray(secondary_scores, dtype=float), -scores))


def exact_quantile_rank_match(
    scores: np.ndarray,
    molecule_ids: np.ndarray,
    baseline_rank: np.ndarray,
    secondary_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Map each within-molecule rank to exact normal quantiles with no ties."""
    scores = np.asarray(scores, dtype=float)
    baseline_rank = np.asarray(baseline_rank, dtype=float)
    molecule_ids = np.asarray(molecule_ids)
    secondary = None if secondary_scores is None else np.asarray(secondary_scores, dtype=float)
    out = np.empty(len(scores), dtype=float)
    for indices in _group_positions(molecule_ids):
        local_secondary = None if secondary is None else secondary[indices]
        order = lexsort_zero_tie(scores[indices], baseline_rank[indices], local_secondary)
        n = len(indices)
        quantiles = norm.ppf(1.0 - (np.arange(1, n + 1) - 0.5) / n)
        out[indices[order]] = quantiles
    return out


def hypersphere_frechet_mean(
    score_matrix: np.ndarray,
    molecule_ids: np.ndarray,
    *,
    weights: Sequence[float] | None = None,
    n_iter: int = 5,
) -> np.ndarray:
    """Weighted Karcher/Fréchet mean of within-molecule score directions on S^(N-1)."""
    matrix = np.asarray(score_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("score_matrix must be [rows, models]")
    weights = np.ones(matrix.shape[1], dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if len(weights) != matrix.shape[1] or np.any(weights < 0):
        raise ValueError("weights must be nonnegative and match model columns")
    weights = weights / weights.sum()
    out = np.zeros(len(matrix), dtype=float)
    for indices in _group_positions(np.asarray(molecule_ids)):
        vectors = matrix[indices].T.copy()
        norms = np.linalg.norm(vectors, axis=1)
        vectors = vectors / np.clip(norms[:, None], 1e-12, None)
        mean = np.sum(weights[:, None] * vectors, axis=0)
        mean_norm = float(np.linalg.norm(mean))
        if mean_norm <= 1e-12:
            mean = vectors[np.argmax(weights)].copy()
        else:
            mean /= mean_norm
        for _ in range(int(n_iter)):
            dots = np.clip(vectors @ mean, -1.0, 1.0)
            tangent_norms = np.arccos(dots)
            tangent = vectors - dots[:, None] * mean
            tangent /= np.clip(tangent_norms[:, None], 1e-12, None)
            step = np.sum(weights[:, None] * tangent_norms[:, None] * tangent, axis=0)
            step_norm = float(np.linalg.norm(step))
            if step_norm <= 1e-10:
                break
            direction = step / step_norm
            mean = np.cos(step_norm) * mean + np.sin(step_norm) * direction
            mean /= max(float(np.linalg.norm(mean)), 1e-12)
        out[indices] = mean
    return out


def rank_match_frechet_fusion(
    score_dict: Mapping[str, np.ndarray],
    molecule_ids: np.ndarray,
    baseline_rank: np.ndarray,
    *,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """T2: exact quantile matching followed by weighted hypersphere fusion."""
    names = list(score_dict)
    model_columns = [
        exact_quantile_rank_match(score_dict[name], molecule_ids, baseline_rank)
        for name in names
    ]
    return hypersphere_frechet_mean(
        np.column_stack(model_columns), molecule_ids, weights=weights, n_iter=5
    )


def _glm() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=0.15,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        ),
    )


def nested_glm_margins_by_outer_fold(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    group_col: str = "molecule_id",
    label_col: str = "label",
    outer_fold_col: str = "fold",
    inner_splits: int = 3,
) -> dict[int, dict[str, pd.Series]]:
    """Generate outer-fold train margins by inner GroupKFold and valid margins by full GLM."""
    output: dict[int, dict[str, pd.Series]] = {}
    groups = df[group_col].astype(str).to_numpy()
    labels = df[label_col].to_numpy(dtype=int)
    for outer_fold in sorted(df[outer_fold_col].unique()):
        train_mask = df[outer_fold_col].ne(outer_fold).to_numpy()
        valid_mask = ~train_mask
        train = df.loc[train_mask].reset_index()
        train_groups = train[group_col].astype(str).to_numpy()
        margin = np.zeros(len(train), dtype=float)
        n_splits = min(int(inner_splits), len(np.unique(train_groups)))
        splitter = GroupKFold(n_splits=max(2, n_splits))
        for inner_train, inner_valid in splitter.split(train, train[label_col], train_groups):
            model = _glm()
            model.fit(train.iloc[inner_train][list(feature_cols)], train.iloc[inner_train][label_col])
            margin[inner_valid] = model.decision_function(
                train.iloc[inner_valid][list(feature_cols)]
            )
        full_model = _glm()
        full_model.fit(train[list(feature_cols)], train[label_col])
        valid_margin = full_model.decision_function(df.loc[valid_mask, list(feature_cols)])
        output[int(outer_fold)] = {
            "train_margin": pd.Series(margin, index=train["index"].to_numpy()),
            "valid_margin": pd.Series(valid_margin, index=df.index[valid_mask]),
            "model": full_model,
        }
    return output


def add_ms2_gated_bioprior(
    df: pd.DataFrame,
    *,
    group_col: str = "molecule_id",
    class1_tau: float = 0.90,
) -> pd.DataFrame:
    """T4: prior enters only for non-Class-1 rows with aligned MS2 support."""
    out = df.copy()
    bio_cols = [
        "bio_citation",
        "bio_origin",
        "bio_substances",
        "bio_breadth",
        "bio_docs",
        "bio_agreement",
        "bio_mass_score",
        "bio_formula_consensus",
        "bio_overlay_signal",
    ]
    missing = [c for c in bio_cols + ["library_max", group_col] if c not in out.columns]
    if missing:
        raise ValueError(f"missing T4 columns: {missing}")
    groups = out[group_col].astype(str)
    support_channels = [c for c in ["fr_score", "dreams_v2_cos", "ice", "gl", "frag_top10_le2"] if c in out.columns]
    support_z = []
    for channel in support_channels:
        values = _safe_numeric(out[channel])
        grouped = values.groupby(groups, sort=False)
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0.0, np.nan)
        support_z.append(((values - mean) / std).clip(-3.0, 3.0).fillna(0.0))
    ms2_support = pd.concat(support_z, axis=1).mean(axis=1) if support_z else pd.Series(0.0, index=out.index)
    support_gate = 1.0 / (1.0 + np.exp(-(ms2_support - 0.25)))
    class1 = out["library_max"].fillna(0.0).ge(class1_tau)
    gate = np.where(class1, 0.0, support_gate)
    out["bio_ms2_gate"] = gate.astype(np.float32)
    out["bio_class1_lock"] = class1.astype(np.float32)
    for column in bio_cols:
        out[f"gated_{column}"] = (pd.to_numeric(out[column], errors="coerce").fillna(0.0) * gate).astype(np.float32)
    return out


def apply_class1_guard(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    group_col: str = "molecule_id",
    tau: float = 0.90,
) -> np.ndarray:
    """H5: restore the verified control order for every Class-1 molecule."""
    out = np.asarray(scores, dtype=float).copy()
    groups = df[group_col].astype(str).to_numpy()
    library_max = df["library_max"].fillna(0.0).to_numpy(dtype=float)
    baseline_rank = df["baseline_rank"].to_numpy(dtype=float)
    for indices in _group_positions(groups):
        if library_max[indices].max() >= tau:
            out[indices] = 1000.0 - baseline_rank[indices]
    return out


def formula_mass(formula: str) -> float | None:
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", str(formula))
    if not parts or "".join(atom + count for atom, count in parts) != str(formula):
        return None
    if any(atom not in MASSES for atom, _ in parts):
        return None
    return float(sum(MASSES[atom] * int(count or 1) for atom, count in parts))


def all_ms2_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in ALL_MS2_COLUMNS if column in df.columns]
