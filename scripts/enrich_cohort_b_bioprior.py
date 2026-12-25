#!/usr/bin/env python3
"""Reproduce the public 0.521 Cell-35 bio-prior lookup and cohort features."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clean_eval import evaluate_rankings  # noqa: E402
from src.v2_tricks import MASSES, formula_mass  # noqa: E402


INPUT = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_full_channels.parquet"
OUTPUT = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_v2.parquet"
SUMMARY = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_bioprior_summary.json"
NOTEBOOK = (
    ROOT
    / "notebooks"
    / "public"
    / "kozykappa-0521-as355"
    / "casmi26-lb-0-521-isomer-fusion-as355.ipynb"
)
POOL = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "casmi26-v2-pool"
    / "pool_meta.parquet"
)
ANNOTATIONS = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-pubchem-popularity-prior"
    / "pubchemlite_annotations.parquet"
)


def _load_pool_array(directory: Path, name: str, length: int) -> tuple[np.ndarray, str | None]:
    path = directory / f"pool_{name}.npy"
    if path.is_file():
        return np.load(path, mmap_mode="r"), None
    if name != "lotus_refs":
        raise FileNotFoundError(path)
    annotations = pd.read_parquet(ANNOTATIONS, columns=["pool_row", "lotus_refs"])
    valid = annotations[annotations["pool_row"].ge(0)]
    values = valid.groupby("pool_row", sort=False)["lotus_refs"].max()
    rebuilt = np.zeros(length, dtype=np.uint16)
    rebuilt[values.index.to_numpy(dtype=np.int64)] = values.to_numpy(dtype=np.uint16)
    return rebuilt, str(path)


def catalogue_lookup(wanted: set[str]) -> tuple[dict[str, tuple[float, float, float, int, int]], dict]:
    """Cell-35 lookup: pool max arrays first, then PubChemLite max/OR aggregation."""
    pool = pd.read_parquet(POOL, columns=["key"])
    key = pool["key"].astype(str).to_numpy()
    mask = np.isin(key, list(wanted))
    positions = np.flatnonzero(mask)
    arrays: dict[str, np.ndarray] = {}
    missing_assets: dict[str, str] = {}
    for column in ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]:
        array, missing = _load_pool_array(ANNOTATIONS.parent, column, len(pool))
        arrays[column] = array
        if missing:
            missing_assets[column] = missing
    result = {
        str(candidate): tuple(
            arrays[column][position].item()
            for column in ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]
        )
        for candidate, position in zip(key[positions], positions)
    }
    lite = pd.read_parquet(
        ANNOTATIONS,
        columns=["ik14", "lsid", "lpmid", "lotus_refs", "np", "src_mask"],
    )
    lite = lite[lite["ik14"].astype(str).isin(wanted)]
    annotation_matches = 0
    for candidate, *values in lite.itertuples(index=False, name=None):
        old = result.get(str(candidate), (0, 0, 0, 0, 0))
        result[str(candidate)] = tuple(max(float(a), float(b)) for a, b in zip(old[:3], values[:3])) + (
            int(old[3]) | int(values[3]),
            int(old[4]) | int(values[4]),
        )
        annotation_matches += 1
    diagnostics = {
        "unique_wanted": len(wanted),
        "pool_matches": int(len(positions)),
        "annotation_rows_merged": int(annotation_matches),
        "lookup_results": len(result),
        "missing_pool_assets": missing_assets,
        "pool_map_file": str(POOL),
        "annotation_file": str(ANNOTATIONS),
        "cell35_sha256": hashlib.sha256(
            json.dumps(json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"][35]["source"]).encode()
        ).hexdigest(),
    }
    return result, diagnostics


def _formula_consensus(formulas: list[str], top_n: int = 10) -> list[float]:
    counts: Counter[str] = Counter()
    for index, formula in enumerate(formulas[:top_n]):
        if formula:
            counts[formula] += 1.0 / math.sqrt(1.0 + index)
    total = sum(counts.values())
    return [
        counts[formula] / total if total > 0.0 and formula else 0.0
        for formula in formulas
    ]


def _bio_components(
    formulas: list[str],
    neutral: float,
    priors: list[tuple[float, float, float, int, int]],
) -> list[dict[str, float]]:
    consensus = _formula_consensus(formulas)
    rows = []
    for index, (formula, prior, consensus_value) in enumerate(zip(formulas, priors, consensus)):
        lsid, lpmid, lotus, np_flag, src_mask = prior
        predicted_mass = formula_mass(formula)
        ppm = (
            abs(predicted_mass - neutral) / neutral * 1e6
            if predicted_mass is not None and neutral and math.isfinite(neutral)
            else None
        )
        mass_score = math.exp(-0.5 * (ppm / 5.0) ** 2) if ppm is not None else 0.5
        citation = min(1.0, max(0.0, float(lpmid)) / 3.0)
        origin = min(1.0, math.log1p(max(0.0, float(lotus))) / 2.0)
        substances = min(1.0, max(0.0, float(lsid)) / 5.0)
        breadth = min(1.0, int(src_mask).bit_count() / 4.0)
        docs = 0.46 * citation + 0.31 * origin + 0.13 * substances + 0.10 * breadth
        agreement = min(citation, max(origin, 0.65 * bool(np_flag)))
        signal = 0.75 * mass_score + 0.50 * consensus_value + 1.10 * docs
        rows.append(
            {
                "bio_citation": citation,
                "bio_origin": origin,
                "bio_substances": substances,
                "bio_breadth": breadth,
                "bio_docs": docs,
                "bio_agreement": agreement,
                "bio_mass_score": mass_score,
                "bio_formula_consensus": consensus_value,
                "bio_overlay_signal": signal,
                "bio_formula_ppm": ppm if ppm is not None else np.nan,
                "bio_overlay_raw_score": -math.log1p(index) + 1.35 * signal,
            }
        )
    return rows


def _evidence_order(
    formulas: list[str],
    neutral: float,
    priors: list[tuple[float, float, float, int, int]],
    scale: float = 1.35,
) -> list[int]:
    """Verbatim Cell-35 formula_consensus ordering, including leader protection."""
    counts: Counter[str] = Counter()
    for index, formula in enumerate(formulas[:10]):
        if formula:
            counts[formula] += 1.0 / math.sqrt(1.0 + index)
    scores: list[float] = []
    for index, (formula, prior) in enumerate(zip(formulas, priors)):
        lsid, lpmid, lotus, np_flag, src_mask = prior
        predicted_mass = formula_mass(formula)
        ppm = (
            abs(predicted_mass - neutral) / neutral * 1e6
            if predicted_mass is not None and neutral and math.isfinite(neutral)
            else None
        )
        mass_score = math.exp(-0.5 * (ppm / 5.0) ** 2) if ppm is not None else 0.5
        consensus = counts[formula] / sum(counts.values()) if counts and formula else 0.0
        citation = min(1.0, max(0.0, float(lpmid)) / 3.0)
        origin = min(1.0, math.log1p(max(0.0, float(lotus))) / 2.0)
        substances = min(1.0, max(0.0, float(lsid)) / 5.0)
        breadth = min(1.0, int(src_mask).bit_count() / 4.0)
        docs = 0.46 * citation + 0.31 * origin + 0.13 * substances + 0.10 * breadth
        signal = 0.75 * mass_score + 0.50 * consensus + 1.10 * docs
        scores.append(-math.log1p(index) + scale * signal)
    order = sorted(range(len(formulas)), key=lambda i: -scores[i])
    if len(order) > 1 and order[0] != 0:
        challenger_original_position = order[0]
        if challenger_original_position > 3:
            order.remove(0)
            order.insert(0, 0)
    return order


def _z_ddof1(values: np.ndarray) -> np.ndarray:
    finite = np.isfinite(values)
    out = np.zeros(len(values), dtype=float)
    if finite.sum() < 2:
        return out
    mean = values[finite].mean()
    std = values[finite].std(ddof=1)
    if not std > 0.0:
        return out
    out[finite] = (values[finite] - mean) / std
    return out


def _apply_icegl(current_score: pd.Series, frame: pd.DataFrame) -> pd.Series:
    """Cell-36 ICE+GL rerank_multi on the current Cell-35 order."""
    out = pd.Series(0.0, index=frame.index)
    for _, indices in frame.groupby("molecule_id", sort=False).groups.items():
        local = frame.loc[indices].sort_values(
            [current_score.name, "baseline_rank"], ascending=[False, True], kind="stable"
        )
        idx = local.index.to_numpy()
        n = len(local)
        base = np.asarray([1.0 / (position + 1) for position in range(n)])
        formulas = local["formula"].fillna("").astype(str).to_numpy()
        ice = pd.to_numeric(local["ice"], errors="coerce").to_numpy(dtype=float)
        gl = pd.to_numeric(local["gl"], errors="coerce").to_numpy(dtype=float)
        per_group: dict[str, list[int]] = {}
        for position, formula in enumerate(formulas):
            if formula:
                per_group.setdefault(formula, []).append(position)
        order = list(range(n))
        for slots in per_group.values():
            if len(slots) < 2:
                continue
            positions = np.asarray(slots, dtype=int)
            ice_count = int(np.isfinite(ice[positions]).sum())
            gl_count = int(np.isfinite(gl[positions]).sum())
            if max(ice_count, gl_count) < 2:
                continue
            fused = _z_ddof1(base[positions])
            active = 0
            if ice_count >= 2:
                fused += 0.5 * _z_ddof1(ice[positions])
                active += 1
            if gl_count >= 2:
                fused += 0.5 * _z_ddof1(gl[positions])
                active += 1
            if active >= 2:
                fused = np.round(fused / 1e-9)
            reordered = [slots[pos] for pos in np.argsort(-fused, kind="stable")]
            for slot, source in zip(slots, reordered):
                order[slot] = source
        final = np.empty(n, dtype=float)
        for position, source in enumerate(order):
            final[source] = float(n - position)
        out.loc[idx] = final
    return out


def main() -> None:
    frame = pd.read_parquet(INPUT).reset_index(drop=True)
    wanted = set(frame["metric_key"].dropna().astype(str))
    priors, diagnostics = catalogue_lookup(wanted)
    empty = (0.0, 0.0, 0.0, 0, 0)
    prior_values = [priors.get(key, empty) for key in frame["metric_key"].astype(str)]
    for offset, name in enumerate(["lsid", "lpmid", "lotus_refs", "np", "src_mask"]):
        frame[name] = np.asarray([value[offset] for value in prior_values])

    feature_rows = []
    overlay_positions = np.zeros(len(frame), dtype=int)
    for _, indices in frame.groupby("molecule_id", sort=False).groups.items():
        local = frame.loc[indices].sort_values("baseline_rank", kind="stable")
        formula_list = local["formula"].fillna("").astype(str).tolist()
        prior_list = [priors.get(str(key), empty) for key in local["metric_key"]]
        neutral = float(pd.to_numeric(local["query_neutral_mass"], errors="coerce").median())
        components = _bio_components(formula_list, neutral, prior_list)
        order = _evidence_order(formula_list, neutral, prior_list)
        feature_rows.extend(zip(local.index, components))
        for position, source in enumerate(order):
            overlay_positions[local.index[source]] = position

    for index, components in feature_rows:
        for name, value in components.items():
            frame.loc[index, name] = value
    frame["public_0521_overlay_score"] = (25.0 - overlay_positions).astype(float)
    frame["public_0521_icegl_score"] = _apply_icegl(
        frame["public_0521_overlay_score"].copy().rename("public_0521_overlay_score"), frame
    )
    frame = frame.replace([np.inf, -np.inf], np.nan)
    fill_zero = [
        "bio_citation",
        "bio_origin",
        "bio_substances",
        "bio_breadth",
        "bio_docs",
        "bio_agreement",
        "bio_mass_score",
        "bio_formula_consensus",
        "bio_overlay_signal",
        "bio_overlay_raw_score",
        "lsid",
        "lpmid",
        "lotus_refs",
        "np",
        "src_mask",
    ]
    frame[fill_zero] = frame[fill_zero].fillna(0.0)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUTPUT, index=False)

    eval_overlay = evaluate_rankings(frame, "public_0521_overlay_score")
    eval_icegl = evaluate_rankings(frame, "public_0521_icegl_score")
    eval_base = evaluate_rankings(frame, "base_score")
    eval_0520 = evaluate_rankings(frame, "public_0520_icegl_score")
    summary = {
        "input": str(INPUT),
        "output": str(OUTPUT),
        "shape": list(frame.shape),
        "lookup": diagnostics,
        "missing_bio_rows": int(frame["lotus_refs"].eq(0).sum()),
        "overlay_changed_molecules": int(
            frame.loc[frame["public_0521_overlay_score"].ne(25.0 - (frame["baseline_rank"] - 1))]
            .groupby("molecule_id")
            .size()
            .shape[0]
        ),
        "baseline_0517": eval_base,
        "public_0520_icegl": eval_0520,
        "public_0521_formula_consensus": eval_overlay,
        "public_0521_overlay_icegl": eval_icegl,
    }
    SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
