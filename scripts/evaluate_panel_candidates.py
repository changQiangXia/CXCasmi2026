#!/usr/bin/env python3
"""Stress-test candidate post-processors on the cached 250-molecule NP panel."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_postprocess import (  # noqa: E402
    UniqueAssignmentParams,
    apply_global_unique_heads,
)


PANEL = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
)
OUTPUT = ROOT / "experiments" / "candidates-20261203" / "panel_evaluation.json"


def reciprocal_rank(candidates: list[str], truth: str) -> float:
    for rank, candidate in enumerate(candidates[:25], start=1):
        if candidate == truth:
            return 1.0 / rank
    return 0.0


def bootstrap_delta(before: np.ndarray, after: np.ndarray) -> list[float]:
    rng = np.random.default_rng(20261203)
    delta = after - before
    sample = np.array(
        [
            delta[rng.integers(0, len(delta), len(delta))].mean()
            for _ in range(10000)
        ]
    )
    return [float(np.quantile(sample, 0.025)), float(np.quantile(sample, 0.975))]


def main() -> None:
    columns = [
        "scenario",
        "molecule",
        "rank",
        "candidate_key",
        "is_truth",
        "lib_max",
    ]
    frame = pd.read_parquet(PANEL / "main_candidates.parquet", columns=columns)
    report = {"source": str(PANEL / "main_candidates.parquet"), "scenarios": {}}
    for scenario, group in frame.groupby("scenario", observed=True):
        lists: dict[str, list[str]] = {}
        truth: dict[str, str] = {}
        for molecule, rows in group.sort_values("rank").groupby(
            "molecule", observed=True
        ):
            candidates = list(dict.fromkeys(rows.candidate_key.astype(str)))
            lists[str(molecule)] = candidates[:25]
            matched = rows.loc[rows.is_truth, "candidate_key"]
            if not matched.empty:
                truth[str(molecule)] = str(matched.iloc[0])
        baseline = np.array(
            [reciprocal_rank(lists[m], truth[m]) for m in lists if m in truth]
        )
        evidence = group[["molecule", "candidate_key", "lib_max"]].rename(
            columns={"molecule": "molecule_id", "candidate_key": "metric_key"}
        )
        evidence["processed"] = True
        evidence["main_rank"] = 0
        evidence["engine2_rank"] = 0
        evidence["pubchem_rank"] = 0
        variants = []
        for top_k in (2, 3, 5, 10, 25):
            revised, receipt = apply_global_unique_heads(
                lists,
                lists,
                evidence,
                params=UniqueAssignmentParams(top_k=top_k),
                identity_fn=str,
            )
            after = np.array(
                [reciprocal_rank(revised[m], truth[m]) for m in lists if m in truth]
            )
            variants.append(
                {
                    "top_k": top_k,
                    "mrr25": float(after.mean()),
                    "delta": float((after - baseline).mean()),
                    "delta_ci95": bootstrap_delta(baseline, after),
                    "changed_heads": int(receipt["counts"].get("changed_heads", 0)),
                    "collision_components": int(
                        receipt["counts"].get("collision_components", 0)
                    ),
                    "events": receipt["events"],
                }
            )
        report["scenarios"][str(scenario)] = {
            "molecules": len(truth),
            "baseline_mrr25": float(baseline.mean()),
            "baseline_hits25": int((baseline > 0).sum()),
            "variants": variants,
        }
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
