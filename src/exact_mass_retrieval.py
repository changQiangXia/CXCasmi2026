"""Exact-mass DreaMS-v3 structure retrieval and one-slot tail breakout."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    from v2_tricks import rank_match_frechet_fusion
except ImportError:
    from src.v2_tricks import rank_match_frechet_fusion


class ExactMassPoolBank:
    """Mass-sorted fp16 structure bank with float32 cosine scoring."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=True) as archive:
            self.masses = archive["masses"].astype(np.float32, copy=False)
            self.emb_512 = archive["emb_512"].astype(np.float16, copy=False)
            self.smiles = archive["smiles"].astype(object, copy=False)
            self.metric_keys = archive["metric_keys"].astype(object, copy=False)
            self.formulas = archive["formulas"].astype(object, copy=False)
            self.src_mask = archive["src_mask"].astype(np.uint8, copy=False)
        if not (
            len(self.masses)
            == len(self.emb_512)
            == len(self.smiles)
            == len(self.metric_keys)
            == len(self.formulas)
            == len(self.src_mask)
        ):
            raise ValueError("bank arrays have inconsistent lengths")
        if self.emb_512.ndim != 2 or self.emb_512.shape[1] != 512:
            raise ValueError(f"expected emb_512 [N,512], got {self.emb_512.shape}")
        if len(self.masses) > 1 and np.any(np.diff(self.masses) < 0):
            order = np.argsort(self.masses, kind="mergesort")
            self.masses = self.masses[order]
            self.emb_512 = self.emb_512[order]
            self.smiles = self.smiles[order]
            self.metric_keys = self.metric_keys[order]
            self.formulas = self.formulas[order]
            self.src_mask = self.src_mask[order]

    @property
    def key_to_index(self) -> dict[str, int]:
        if not hasattr(self, "_key_to_index"):
            self._key_to_index = {
                str(key): index
                for index, key in enumerate(self.metric_keys)
                if isinstance(key, str) and key
            }
        return self._key_to_index

    def retrieve_exact_mass(
        self,
        query_emb_512: np.ndarray,
        neutral_mass: float,
        ppm_tol: float = 10.0,
        top_k: int = 30,
        exclude_keys: Iterable[str] | None = None,
    ) -> list[dict]:
        mass = float(neutral_mass)
        tolerance = float(ppm_tol)
        if not math.isfinite(mass) or mass <= 0 or tolerance < 0:
            return []
        query = np.asarray(query_emb_512, dtype=np.float32).reshape(-1)
        if query.shape != (512,):
            raise ValueError(f"query_emb_512 must have shape [512], got {query.shape}")
        norm = float(np.linalg.norm(query))
        if norm <= 1e-12:
            return []
        query = query / norm
        excluded = {str(key) for key in (exclude_keys or [])}
        lo = int(np.searchsorted(self.masses, mass * (1.0 - tolerance * 1e-6), side="left"))
        hi = int(np.searchsorted(self.masses, mass * (1.0 + tolerance * 1e-6), side="right"))
        if hi <= lo:
            return []
        candidate_emb = self.emb_512[lo:hi].astype(np.float32)
        scores = candidate_emb @ query
        order = np.argsort(-scores, kind="mergesort")
        rows: list[dict] = []
        seen: set[str] = set()
        for local in order:
            index = lo + int(local)
            key = str(self.metric_keys[index])
            if not key or key in excluded or key in seen:
                continue
            seen.add(key)
            candidate_mass = float(self.masses[index])
            rows.append(
                {
                    "smiles": str(self.smiles[index]),
                    "metric_key": key,
                    "formula": str(self.formulas[index]),
                    "mass": candidate_mass,
                    "ppm": (candidate_mass - mass) / mass * 1e6,
                    "dreams_v3_cos": float(scores[local]),
                    "src_mask": int(self.src_mask[index]),
                }
            )
            if len(rows) >= int(top_k):
                break
        return rows


def apply_tail_breakout_lock(
    df: pd.DataFrame,
    raw_model_score: np.ndarray,
    dreams_z: np.ndarray,
    fr_z: np.ndarray,
    *,
    base_weight: float = 0.35,
    top_k: int = 10,
    guard_tau: float = 0.90,
    breakout_dreams_z: float = 1.80,
    breakout_fr_z: float = 1.50,
) -> np.ndarray:
    """Top-k Fréchet anchor + static tail lock with one unanimous super-hit breakout."""
    mids = df["molecule_id"].astype(str).to_numpy()
    baseline_rank = df["baseline_rank"].to_numpy(dtype=np.float64)
    base_score = df["base_score"].to_numpy(dtype=np.float64)
    library_max = df["library_max"].fillna(0.0).to_numpy(dtype=np.float64)
    raw_model_score = np.asarray(raw_model_score, dtype=np.float64)
    dreams_z = np.asarray(dreams_z, dtype=np.float64)
    fr_z = np.asarray(fr_z, dtype=np.float64)
    blended = rank_match_frechet_fusion(
        {"base": base_score, "model": raw_model_score},
        mids,
        baseline_rank,
        weights=[base_weight, 1.0 - base_weight],
    )
    out = np.zeros(len(df), dtype=np.float64)
    by_molecule: dict[str, list[int]] = {}
    for index, mid in enumerate(mids):
        by_molecule.setdefault(mid, []).append(index)
    for indices_list in by_molecule.values():
        loc = np.asarray(indices_list, dtype=np.int64)
        if float(np.max(library_max[loc])) >= guard_tau:
            out[loc] = base_score[loc]
            continue
        loc_rank = baseline_rank[loc]
        static_head_mask = loc_rank <= float(top_k)
        static_head = loc[static_head_mask].tolist()
        static_tail = loc[~static_head_mask].tolist()
        eligible = [
            index
            for index in static_tail
            if baseline_rank[index] <= 25
            and dreams_z[index] >= breakout_dreams_z
            and fr_z[index] >= breakout_fr_z
        ]
        final_head = list(static_head)
        breakout = None
        if eligible:
            eligible_sorted = sorted(eligible, key=lambda i: (-blended[i], baseline_rank[i]))
            breakout = int(eligible_sorted[0])
            if len(final_head) >= int(top_k):
                demoted = min(final_head, key=lambda i: (blended[i], -baseline_rank[i]))
                final_head.remove(demoted)
                static_tail.append(demoted)
            final_head.append(breakout)
            static_tail.remove(breakout)
        head_scores = np.empty(len(final_head), dtype=np.float64)
        if final_head:
            values = blended[np.asarray(final_head, dtype=np.int64)]
            vmin, vmax = float(values.min()), float(values.max())
            head_scores = 2.0 + 2.0 * (values - vmin) / max(vmax - vmin, 1e-6)
            for index, score in zip(final_head, head_scores):
                out[index] = score
        if static_tail:
            tail_sorted = sorted(static_tail, key=lambda i: baseline_rank[i])
            for index in tail_sorted:
                out[index] = 1.0 / max(float(baseline_rank[index]), 1.0)
    return out
