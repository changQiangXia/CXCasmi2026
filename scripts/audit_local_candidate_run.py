#!/usr/bin/env python3
"""Audit a completed local candidate smoke against the frozen C1/C2 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_postprocess import (  # noqa: E402
    exact_vt_tail_restore,
    load_submission,
    metric_key,
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("work_dir", type=Path)
    parser.add_argument(
        "--reference",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "candidates-20261203"
            / "c1-gap-gate"
            / "submission.csv"
        ),
    )
    args = parser.parse_args()
    work = args.work_dir.resolve()
    control_receipt = json.loads(
        (work / "000-v66ag-variant.json").read_text(encoding="utf8")
    )
    candidate_receipt = json.loads(
        (work / "000-candidate-receipt.json").read_text(encoding="utf8")
    )
    run_log = (work / "run.log").read_text(encoding="utf8")
    if candidate_receipt.get("status") != "applied":
        raise RuntimeError(f"Candidate did not apply: {candidate_receipt}")
    expected_control = {
        "molecules": 400,
        "changed": 12,
        "leader_changed": 0,
    }
    observed_control = {
        name: control_receipt.get(name) for name in expected_control
    }
    if observed_control != expected_control:
        raise RuntimeError(
            f"Control receipt mismatch: {observed_control} != {expected_control}"
        )
    if "FAILED" in run_log:
        raise RuntimeError("Local notebook log contains a failed cell")
    current = load_submission(work / "submission_before_agree.csv")
    before_vt = load_submission(work / "submission_before_vt.csv")
    control = exact_vt_tail_restore(current, before_vt, cutoff=4)
    final = load_submission(work / "submission.csv")
    reference = load_submission(args.reference)
    membership_losses = 0
    for molecule_id, candidates in control.items():
        old = {metric_key(smiles) for smiles in candidates}
        new = {metric_key(smiles) for smiles in final[molecule_id]}
        membership_losses += bool(old - new)

    c2_dir = work.parent / f"{work.name}-c2"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "replay_c2_from_smoke.py"),
            "--c1-work-dir",
            str(work),
            "--output-dir",
            str(c2_dir),
        ],
        check=True,
        cwd=ROOT,
    )
    c2_receipt = json.loads((c2_dir / "receipt.json").read_text(encoding="utf8"))
    report = {
        "work_dir": str(work),
        "control_receipt": control_receipt,
        "candidate_receipt": candidate_receipt,
        "run_log_finished": True,
        "control_counts_valid": True,
        "candidate_sha256": sha256(work / "submission.csv"),
        "reference_sha256": sha256(args.reference),
        "matches_reference": final == reference,
        "rows": len(final),
        "membership_losses_vs_control": membership_losses,
        "c2_output_dir": str(c2_dir),
        "c2_counts": c2_receipt["report"]["counts"],
        "c2_sha256": sha256(c2_dir / "submission.csv"),
    }
    output = work / "local-candidate-audit.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
