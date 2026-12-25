"""Strict official metric-key deduplication and zero-slot-waste backfill."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

try:
    from metric import canonicalize_smiles_to_ik14
except ImportError:
    from src.metric import canonicalize_smiles_to_ik14


@lru_cache(maxsize=200000)
def metric_key(smiles: str) -> str | None:
    """RDKit 2026.03.3: RemoveStereo -> TautomerCanonicalize -> InChIKey[:14]."""
    return canonicalize_smiles_to_ik14(smiles)


def deduplicate_and_backfill(
    ranked_smiles: list[str],
    scores: list[float] | np.ndarray | None = None,
    top_k: int = 25,
    backup_smiles: list[str] | None = None,
    *,
    strict: bool = True,
) -> dict[str, list]:
    """Keep the first occurrence of every metric key and backfill duplicate slots."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if scores is not None and len(scores) != len(ranked_smiles):
        raise ValueError("scores must align with ranked_smiles")
    primary = list(ranked_smiles)
    backups = list(backup_smiles or [])
    primary_scores = None if scores is None else list(scores)
    backup_scores = [0.0] * len(backups)
    combined = primary + backups
    combined_scores = (
        None if primary_scores is None else primary_scores + backup_scores
    )

    selected_smiles: list[str] = []
    selected_keys: list[str] = []
    selected_scores: list[float] = []
    seen: set[str] = set()
    for position, smiles in enumerate(combined):
        if not isinstance(smiles, str) or not smiles.strip():
            continue
        key = metric_key(smiles)
        if not key or key in seen:
            continue
        seen.add(key)
        selected_smiles.append(smiles)
        selected_keys.append(key)
        if combined_scores is not None:
            selected_scores.append(float(combined_scores[position]))
        if len(selected_smiles) >= top_k:
            break
    if strict and len(selected_smiles) < top_k:
        raise ValueError(
            f"only {len(selected_smiles)} unique metric keys available for top_k={top_k}"
        )
    return {
        "smiles": selected_smiles,
        "metric_keys": selected_keys,
        "scores": selected_scores if combined_scores is not None else [],
    }
