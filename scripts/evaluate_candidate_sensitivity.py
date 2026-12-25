#!/usr/bin/env python3
"""Sensitivity audit for the two incubated candidate policies."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_postprocess import (  # noqa: E402
    GapGateParams,
    UniqueAssignmentParams,
    apply_gap_gated_heads,
    apply_global_unique_heads,
    load_candidate_support,
    load_query_features,
    load_submission,
    metric_key,
)


FIXTURES = ROOT / "experiments" / "candidate-fixtures-20261203"
OUTPUT = ROOT / "experiments" / "candidates-20261203" / "sensitivity.json"


def score(values: dict[str, list[str]], truth: dict[str, str]) -> dict:
    reciprocal = []
    for molecule_id, truth_key in truth.items():
        rank = next(
            (
                index
                for index, smiles in enumerate(values[molecule_id], start=1)
                if metric_key(smiles) == truth_key
            ),
            0,
        )
        reciprocal.append(1.0 / rank if rank else 0.0)
    return {
        "mrr25": float(np.mean(reciprocal)),
        "hits25": int(sum(value > 0 for value in reciprocal)),
        "top1": int(sum(value == 1.0 for value in reciprocal)),
    }


def changed_heads(
    before: dict[str, list[str]], after: dict[str, list[str]]
) -> int:
    return sum(
        metric_key(before[molecule_id][0])
        != metric_key(after[molecule_id][0])
        for molecule_id in before
    )


def main() -> None:
    current = load_submission(FIXTURES / "baseline_submission.csv")
    vt = json.loads((FIXTURES / "vt_lists.json").read_text(encoding="utf8"))
    evidence = pd.read_parquet(FIXTURES / "frozen_candidate_evidence.parquet")
    query = load_query_features(
        pd.read_parquet(FIXTURES / "effective_query_spectra.parquet")
    )
    support = load_candidate_support(evidence)
    truth_frame = pd.read_parquet(ROOT / "input" / "visible_truth.parquet")
    truth = dict(
        zip(
            truth_frame.molecule_id.astype(str),
            truth_frame.inchikey14.astype(str),
        )
    )
    baseline_score = score(current, truth)
    c1 = []
    for gap in (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
        for parent in (0.10, 0.25, 0.50):
            revised, receipt = apply_gap_gated_heads(
                current,
                vt,
                support,
                params=GapGateParams(
                    min_vt_advantage=gap,
                    min_parent_evidence=parent,
                    max_challenger_rank=2,
                ),
                query_features=query,
            )
            result = score(revised, truth)
            c1.append(
                {
                    "gap": gap,
                    "parent": parent,
                    "changed_heads": changed_heads(current, revised),
                    "delta": result["mrr25"] - baseline_score["mrr25"],
                    "hits25": result["hits25"],
                    "counts": receipt["counts"],
                }
            )

    processed = evidence.loc[
        evidence.processed.fillna(False).astype(bool), "molecule_id"
    ].astype(str)
    c2 = []
    for top_k in (2, 3, 5, 10):
        revised, receipt = apply_global_unique_heads(
            current,
            processed,
            evidence,
            vt,
            params=UniqueAssignmentParams(top_k=top_k),
        )
        result = score(revised, truth)
        c2.append(
            {
                "top_k": top_k,
                "changed_heads": changed_heads(current, revised),
                "delta": result["mrr25"] - baseline_score["mrr25"],
                "hits25": result["hits25"],
                "counts": receipt["counts"],
            }
        )
    report = {"baseline": baseline_score, "c1": c1, "c2": c2}
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
