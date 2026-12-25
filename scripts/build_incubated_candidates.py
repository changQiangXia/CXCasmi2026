#!/usr/bin/env python3
"""Build and audit the two label-free candidate post-processors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Mapping

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_postprocess import (  # noqa: E402
    build_candidate,
    load_submission,
    metric_key,
)


FIXTURES = ROOT / "experiments" / "candidate-fixtures-20261203"
OUTPUT = ROOT / "experiments" / "candidates-20261203"
TRUTH = ROOT / "input" / "visible_truth.parquet"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(path: Path, truth: Mapping[str, str]) -> dict:
    values = load_submission(path)
    rrs = []
    hits = []
    top1 = []
    for molecule_id, truth_key in truth.items():
        rr = 0.0
        for rank, candidate in enumerate(values[molecule_id], start=1):
            if metric_key(candidate) == truth_key:
                rr = 1.0 / rank
                break
        rrs.append(rr)
        hits.append(rr > 0)
        top1.append(rr == 1.0)
    return {
        "rows": len(values),
        "mrr25": float(np.mean(rrs)),
        "hits25": int(sum(hits)),
        "top1": int(sum(top1)),
        "sha256": sha256(path),
    }


def changed_counts(path: Path, baseline_path: Path) -> dict:
    values = load_submission(path)
    baseline = load_submission(baseline_path)
    changed_heads = 0
    changed_lists = 0
    candidate_set_losses = 0
    for molecule_id, candidates in baseline.items():
        revised = values[molecule_id]
        changed_lists += revised != candidates
        changed_heads += metric_key(revised[0]) != metric_key(candidates[0])
        old_keys = {metric_key(smiles) for smiles in candidates}
        new_keys = {metric_key(smiles) for smiles in revised}
        candidate_set_losses += bool(old_keys - new_keys)
    return {
        "changed_lists": changed_lists,
        "changed_heads": changed_heads,
        "molecules_losing_baseline_candidates": candidate_set_losses,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    truth_frame = pd.read_parquet(TRUTH)
    truth = dict(
        zip(
            truth_frame.molecule_id.astype(str),
            truth_frame.inchikey14.astype(str),
        )
    )
    evidence = FIXTURES / "frozen_candidate_evidence.parquet"
    baseline = FIXTURES / "baseline_submission.csv"
    vt = FIXTURES / "vt_lists.json"

    definitions = {
        "c1-gap-gate": "gap_gate",
        "c2-global-unique": "global_unique",
    }
    for name, mode in definitions.items():
        build_candidate(
            mode,
            baseline,
            evidence,
            vt,
            OUTPUT / name / "submission.csv",
            OUTPUT / name / "report.json",
        )

    candidates = {
        "baseline": baseline,
        "rank5-rejected": FIXTURES / "rank5_submission.csv",
        "c1-gap-gate": OUTPUT / "c1-gap-gate" / "submission.csv",
        "c2-global-unique": OUTPUT / "c2-global-unique" / "submission.csv",
    }
    summary = {}
    for name, path in candidates.items():
        row = score(path, truth)
        row["relative_to_baseline"] = changed_counts(path, baseline)
        report_path = OUTPUT / name / "report.json"
        if report_path.is_file():
            row["postprocessor_report"] = json.loads(
                report_path.read_text(encoding="utf8")
            )
        summary[name] = row
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
