#!/usr/bin/env python3
"""Audit a downloaded private-kernel candidate output against local controls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from candidate_postprocess import load_submission, metric_key  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--mode", choices=("gap_gate", "global_unique"), required=True)
    parser.add_argument("--expected-evidence", type=Path)
    parser.add_argument("--expected-vt", type=Path)
    parser.add_argument("--expected-query", type=Path)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    output = args.output_dir
    report_path = output / "000-candidate-receipt.json"
    control_receipt_path = output / "000-v66ag-variant.json"
    events_path = output / "candidate-events.csv"
    submission_path = output / "submission.csv"
    for path in (report_path, control_receipt_path, events_path, submission_path):
        require(path.is_file(), f"Missing required output: {path}")

    candidate_receipt = json.loads(report_path.read_text(encoding="utf8"))
    control_receipt = json.loads(control_receipt_path.read_text(encoding="utf8"))
    if events_path.read_text(encoding="utf8").strip():
        events = pd.read_csv(events_path, keep_default_na=False)
    else:
        events = pd.DataFrame()
    control = load_submission(args.control)
    expected = load_submission(args.expected)
    candidate = load_submission(submission_path)

    require(candidate_receipt.get("status") == "applied", "Candidate did not apply")
    require(
        candidate_receipt.get("candidate") == args.mode,
        f"Unexpected candidate mode: {candidate_receipt.get('candidate')}",
    )
    require(control_receipt.get("mode") == "vt_tail_restore", "Wrong control mode")
    require(control_receipt.get("molecules") == 400, "Control row count is not 400")
    require(control_receipt.get("changed") == 12, "Control changed-list count is not 12")
    require(control_receipt.get("leader_changed") == 0, "Control changed a leader")
    require(candidate == expected, "Kernel output differs from the frozen local candidate")
    require(list(candidate) == list(control), "Molecule row order changed")
    require(len(candidate) == len(control), "Molecule coverage changed")

    changed_heads = 0
    changed_lists = 0
    membership_losses = 0
    length_changes = 0
    empty_lists = 0
    for molecule_id, before in control.items():
        after = candidate[molecule_id]
        require(len(after) == len(before), f"Candidate count changed for {molecule_id}")
        require(set(after) == set(before), f"Candidate membership changed for {molecule_id}")
        require(len(after) == len(set(after)), f"Duplicate candidates for {molecule_id}")
        require(1 <= len(after) <= 25, f"Invalid candidate count for {molecule_id}")
        changed_lists += int(after != before)
        changed_heads += int(metric_key(after[0]) != metric_key(before[0]))
        membership_losses += int(bool(set(before) - set(after)))
        length_changes += int(len(after) != len(before))
        empty_lists += int(any(not value for value in after))

    report = candidate_receipt.get("report", {})
    params = report.get("params", {})
    counts = report.get("counts", {})
    max_changes = int(params.get("max_changes", 0))
    require(max_changes == 4, "Candidate max_changes is not 4")
    require(
        changed_heads == int(counts.get("changed_heads", 0)),
        "Observed head changes do not match the receipt",
    )
    require(changed_heads <= max_changes, "Observed head changes exceed the cap")
    require(membership_losses == 0, "Candidate membership loss detected")
    require(length_changes == 0, "Candidate-list length change detected")
    require(empty_lists == 0, "Empty candidate detected")

    receipt_audit = candidate_receipt.get("audit")
    if receipt_audit is not None:
        require(
            bool(receipt_audit.get("candidate_membership_preserved")),
            "Runtime receipt does not assert candidate-set preservation",
        )
        require(
            int(receipt_audit.get("rows", -1)) == len(candidate),
            "Runtime receipt row count differs from the output",
        )
        require(
            int(receipt_audit.get("changed_heads", -1)) == changed_heads,
            "Runtime receipt changed-head count differs from the output",
        )
        require(
            int(receipt_audit.get("max_changes", -1)) == max_changes,
            "Runtime receipt change cap differs from the report",
        )

    mode_audit: dict = {}
    if args.mode == "gap_gate":
        promoted = events[events.decision == "promoted_challenger"]
        require(len(promoted) == changed_heads, "Promoted-event count differs from heads")
        require(
            promoted.challenger_rank.fillna(99).astype(float).eq(2).all(),
            "A C1 challenger was not originally at Rank-2",
        )
        single = promoted.n_spectra.astype(int).eq(1)
        require(
            promoted.loc[single, "parent_evidence"].astype(float).ge(0.30).all(),
            "A single-spectrum C1 promotion is below the parent floor",
        )
        require(
            promoted.parent_evidence.astype(float).ge(0.10).all(),
            "A C1 promotion is below the global parent floor",
        )
        mode_audit = {
            "promoted_events": len(promoted),
            "all_promotions_rank2": True,
            "single_spectrum_parent_floor": 0.30,
        }
    else:
        require(
            int(counts.get("oversized_components", 0)) == 0,
            "C2 output has oversized components",
        )
        require(
            int(counts.get("skipped_infeasible_components", 0)) == 0,
            "C2 output skipped an infeasible component",
        )
        mode_audit = {
            "collision_components": int(counts.get("collision_components", 0)),
            "processed_molecules": int(counts.get("processed_molecules", 0)),
        }

    input_audit = {}
    evidence_path = output / "frozen_candidate_evidence.parquet"
    vt_path = output / "vt_lists.json"
    query_path = output / "effective_query_spectra.parquet"
    if args.expected_evidence and evidence_path.is_file():
        require(
            sha256(evidence_path) == sha256(args.expected_evidence),
            "Kernel candidate evidence differs from the frozen fixture",
        )
        input_audit["candidate_evidence_sha256"] = sha256(evidence_path)
    if args.expected_query and query_path.is_file():
        require(
            sha256(query_path) == sha256(args.expected_query),
            "Kernel query metadata differs from the frozen fixture",
        )
        input_audit["query_metadata_sha256"] = sha256(query_path)
    if args.expected_vt and vt_path.is_file():
        remote_vt = json.loads(vt_path.read_text(encoding="utf8"))
        expected_vt = json.loads(args.expected_vt.read_text(encoding="utf8"))
        for record in remote_vt.values():
            record.pop("secs", None)
        for record in expected_vt.values():
            record.pop("secs", None)
        require(remote_vt == expected_vt, "Kernel VT records differ beyond elapsed time")
        normalized = json.dumps(
            remote_vt, sort_keys=True, separators=(",", ":")
        ).encode("utf8")
        input_audit["vt_records_without_secs_sha256"] = hashlib.sha256(
            normalized
        ).hexdigest()
        input_audit["vt_elapsed_time_ignored"] = True

    audit = {
        "status": "pass",
        "mode": args.mode,
        "files": {
            "submission_sha256": sha256(submission_path),
            "control_sha256": sha256(args.control),
            "expected_sha256": sha256(args.expected),
        },
        "rows": len(candidate),
        "changed_heads": changed_heads,
        "changed_lists": changed_lists,
        "membership_losses": membership_losses,
        "length_changes": length_changes,
        "control_receipt": control_receipt,
        "candidate_counts": counts,
        "candidate_params": params,
        "runtime_receipt_audit": receipt_audit,
        "mode_audit": mode_audit,
        "input_audit": input_audit,
    }
    destination = args.output_json or (output / "remote-candidate-audit.json")
    destination.write_text(
        json.dumps(audit, indent=2, sort_keys=True), encoding="utf8"
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
