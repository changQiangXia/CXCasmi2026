"""Tie-safe same-formula isomer arbitration for CASMI 2026.

The public 0.520 rule standardises forward scores inside a formula group.  A
two-member group therefore turns the evidence into two symmetric z-scores and
can collapse to an exact tie when the forward channels agree with the same
strength.  This module keeps the public z-score rule for groups of at least
three, but uses a calibrated raw difference for two-member groups.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


DEFAULT_CHANNELS = (
    "fr_score",
    "ice",
    "gl",
    "frag_sqrt_share_le2",
    "frag_top10_le2",
)
DEFAULT_WEIGHTS = {
    "fr_score": 0.35,
    "ice": 0.20,
    "gl": 0.20,
    "frag_sqrt_share_le2": 0.15,
    "frag_top10_le2": 0.10,
}


def _finite(value: object, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def calibrated_difference(
    incumbent: object,
    challenger: object,
    scale: float,
    *,
    deadband: float = 0.02,
) -> float:
    """Return a bounded challenger-minus-incumbent evidence difference."""
    a = _finite(incumbent, np.nan)
    b = _finite(challenger, np.nan)
    if not np.isfinite(a) or not np.isfinite(b):
        return 0.0
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = 1.0
    raw = (b - a) / scale
    if abs(raw) <= deadband:
        return 0.0
    return float(np.clip(raw, -2.0, 2.0))


def _zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    out = np.zeros(values.shape, dtype=float)
    if finite.sum() < 2:
        return out
    mean = values[finite].mean()
    sd = values[finite].std(ddof=0)
    if sd <= 1e-12:
        return out
    out[finite] = (values[finite] - mean) / sd
    return out


def _infer_scales(
    frame: pd.DataFrame,
    channel_cols: Sequence[str],
    *,
    group_col: str,
    formula_col: str,
    base_score_col: str,
) -> dict[str, float]:
    diffs: dict[str, list[float]] = {c: [] for c in channel_cols}
    for _, group in frame.groupby(group_col, sort=False):
        group = group.sort_values(
            [base_score_col, "baseline_rank"]
            if "baseline_rank" in group.columns
            else [base_score_col],
            ascending=[False, True] if "baseline_rank" in group.columns else [False],
            kind="stable",
        )
        for _, formula_group in group.groupby(formula_col, sort=False):
            if len(formula_group) < 2 or len(formula_group) > 25:
                continue
            for col in channel_cols:
                values = pd.to_numeric(formula_group[col], errors="coerce").to_numpy(dtype=float)
                positive = np.diff(np.sort(values[np.isfinite(values)]))
                if len(positive):
                    diffs[col].extend(np.abs(positive).tolist())
    scales: dict[str, float] = {}
    for col in channel_cols:
        arr = np.asarray(diffs[col], dtype=float)
        scale = float(np.median(arr[arr > 1e-9])) if np.any(arr > 1e-9) else 1.0
        scales[col] = max(scale, 1e-6)
    return scales


def rerank_isomers_v2(
    df: pd.DataFrame,
    *,
    group_col: str = "molecule_id",
    formula_col: str = "formula",
    base_score_col: str = "base_score",
    library_col: str = "library_max",
    channel_cols: Sequence[str] = DEFAULT_CHANNELS,
    channel_weights: dict[str, float] | None = None,
    score_col: str = "isomer_v2_score",
    library_lock: float = 0.85,
    min_consensus: int = 2,
    min_margin: float = 0.20,
    max_rank: int = 25,
    scales: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Score same-formula groups without sacrificing candidates or row order.

    For a two-member group a challenger passes the gate only when at least
    ``min_consensus`` available channels favour it and their weighted calibrated
    evidence exceeds ``min_margin``.  A Rank-1 with a strong direct-library hit
    (``library_max >= library_lock``) is locked.  Larger groups use a regularised
    z-score fusion, with the same Rank-1 safety check.
    """
    required = {group_col, formula_col, base_score_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")

    out = df.copy()
    channels = [c for c in channel_cols if c in out.columns]
    weights = channel_weights or DEFAULT_WEIGHTS
    scales = scales or _infer_scales(
        out,
        channels,
        group_col=group_col,
        formula_col=formula_col,
        base_score_col=base_score_col,
    )
    score = np.full(len(out), np.nan, dtype=float)

    for _, group in out.groupby(group_col, sort=False):
        ordered = group.sort_values(
            [base_score_col, "baseline_rank"]
            if "baseline_rank" in group.columns
            else [base_score_col],
            ascending=[False, True] if "baseline_rank" in group.columns else [False],
            kind="stable",
        )
        order = ordered.index.to_numpy()
        n = min(len(order), int(max_rank))
        top_order = order[:n]
        final_score = {idx: float(len(top_order) - rank) for rank, idx in enumerate(top_order)}
        final_score.update({idx: float(-rank) for rank, idx in enumerate(order[n:], start=1)})

        formulas = out.loc[top_order, formula_col].fillna("").astype(str)
        for formula, members in formulas.groupby(formulas, sort=False).groups.items():
            if not formula:
                continue
            slots = np.asarray(list(members), dtype=object)
            if len(slots) < 2:
                continue
            slots = np.asarray(
                sorted(slots, key=lambda idx: (-_finite(out.at[idx, base_score_col]), order.tolist().index(idx)))
            )
            leader = slots[0]
            leader_library = _finite(out.at[leader, library_col], -np.inf) if library_col in out.columns else -np.inf

            if len(slots) == 2:
                if leader_library >= library_lock:
                    continue
                challenger = slots[1]
                votes = 0
                weighted = 0.0
                total_weight = 0.0
                for col in channels:
                    diff = calibrated_difference(
                        out.at[leader, col],
                        out.at[challenger, col],
                        scales.get(col, 1.0),
                    )
                    weight = float(weights.get(col, 1.0))
                    total_weight += weight
                    weighted += weight * diff
                    if diff > 0:
                        votes += 1
                margin = weighted / total_weight if total_weight else 0.0
                if votes >= min_consensus and margin >= min_margin:
                    final_score[leader], final_score[challenger] = (
                        final_score[challenger],
                        final_score[leader],
                    )
                continue

            base = _zscore(pd.to_numeric(out.loc[slots, base_score_col], errors="coerce").to_numpy())
            fused = base.copy()
            active = 0
            for col in channels:
                values = pd.to_numeric(out.loc[slots, col], errors="coerce").to_numpy(dtype=float)
                if np.isfinite(values).sum() < 2:
                    continue
                fused += 0.25 * float(weights.get(col, 1.0)) * _zscore(values)
                active += 1
            if active == 0:
                continue
            local_order = np.argsort(-fused, kind="stable")
            candidates = slots[local_order]
            if leader_library >= library_lock:
                candidates = np.asarray([leader, *[x for x in candidates if x != leader]], dtype=object)
            previous = {slot: final_score[slot] for slot in slots}
            for slot, candidate in zip(slots, candidates):
                final_score[slot] = previous[candidate]

        for idx in order:
            score[np.flatnonzero(out.index.to_numpy() == idx)[0]] = final_score[idx]

    out[score_col] = score
    return out
