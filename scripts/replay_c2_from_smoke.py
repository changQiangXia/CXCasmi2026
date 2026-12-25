#!/usr/bin/env python3
"""Replay C2 from the durable artifacts produced by a completed C1 smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_postprocess import (  # noqa: E402
    build_candidate,
    exact_vt_tail_restore,
    load_submission,
    save_submission,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--c1-work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    source = args.c1_work_dir.resolve()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    current = load_submission(source / "submission_before_agree.csv")
    before_vt = load_submission(source / "submission_before_vt.csv")
    control = exact_vt_tail_restore(current, before_vt, cutoff=4)
    baseline_path = destination / "baseline_submission.csv"
    save_submission(control, baseline_path)
    report = build_candidate(
        "global_unique",
        baseline_path,
        source / "frozen_candidate_evidence.parquet",
        source / "vt_lists.json",
        destination / "submission.csv",
        destination / "report.json",
    )
    receipt = {
        "status": "applied",
        "source": str(source),
        "control_rows": len(control),
        "candidate_rows": len(load_submission(destination / "submission.csv")),
        "report": report,
    }
    (destination / "receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf8"
    )
    print(json.dumps(receipt["report"]["counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
