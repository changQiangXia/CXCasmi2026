#!/usr/bin/env python3
"""Verify all frozen candidate manifests and completed remote audits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(
    label: str,
    manifest: Path,
    base: Path,
    expected_count: int,
) -> dict:
    data = json.loads(manifest.read_text(encoding="utf8"))
    errors = []
    if len(data) != expected_count:
        errors.append(
            f"{label}: expected {expected_count} entries, found {len(data)}"
        )
    for relative, expected in sorted(data.items()):
        path = base / relative
        if not path.is_file():
            errors.append(f"{label}: missing {relative}")
            continue
        actual = sha256(path)
        if actual != expected:
            errors.append(
                f"{label}: hash mismatch for {relative}: {actual} != {expected}"
            )
    return {
        "label": label,
        "manifest": str(manifest.relative_to(ROOT)),
        "entries": len(data),
        "errors": errors,
    }


def verify_remote_audit(label: str, output_dir: Path) -> dict:
    path = output_dir / "remote-candidate-audit.json"
    errors = []
    if not path.is_file():
        errors.append(f"{label}: missing {path.relative_to(ROOT)}")
        status = None
    else:
        audit = json.loads(path.read_text(encoding="utf8"))
        status = audit.get("status")
        if status != "pass":
            errors.append(f"{label}: audit status is {status!r}, expected 'pass'")
        submission = output_dir / "submission.csv"
        if not submission.is_file():
            errors.append(f"{label}: missing submission.csv")
        elif audit.get("files", {}).get("submission_sha256") != sha256(submission):
            errors.append(f"{label}: audit submission hash is stale")
    return {
        "label": label,
        "status": status,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    checks = [
        verify_manifest(
            "source",
            ROOT / "experiments/candidates-20261203/SOURCE_MANIFEST.json",
            ROOT,
            16,
        ),
        verify_manifest(
            "candidate_outputs",
            ROOT / "experiments/candidates-20261203/MANIFEST.json",
            ROOT / "experiments/candidates-20261203",
            6,
        ),
        verify_manifest(
            "fixtures",
            ROOT / "experiments/candidate-fixtures-20261203/MANIFEST.json",
            ROOT / "experiments/candidate-fixtures-20261203",
            7,
        ),
        verify_manifest(
            "remote_c1",
            ROOT / "experiments/kaggle-c1-complete-20261203/REMOTE_CORE_MANIFEST.json",
            ROOT / "experiments/kaggle-c1-complete-20261203",
            13,
        ),
        verify_manifest(
            "remote_c2",
            ROOT / "experiments/kaggle-c2-complete-20261203/REMOTE_CORE_MANIFEST.json",
            ROOT / "experiments/kaggle-c2-complete-20261203",
            13,
        ),
        verify_manifest(
            "panel_vt",
            ROOT / "experiments/panel-vt-gap-20261203/MANIFEST.json",
            ROOT / "experiments/panel-vt-gap-20261203",
            2,
        ),
    ]
    audits = [
        verify_remote_audit(
            "remote_c1",
            ROOT / "experiments/kaggle-c1-complete-20261203",
        ),
        verify_remote_audit(
            "remote_c2",
            ROOT / "experiments/kaggle-c2-complete-20261203",
        ),
    ]
    errors = [
        error
        for item in checks + audits
        for error in item["errors"]
    ]
    report = {
        "status": "pass" if not errors else "fail",
        "manifests": checks,
        "remote_audits": audits,
        "errors": errors,
    }
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for item in checks:
            print(
                f"{'PASS' if not item['errors'] else 'FAIL'} "
                f"{item['label']}: {item['entries']} entries"
            )
        for item in audits:
            print(
                f"{'PASS' if not item['errors'] else 'FAIL'} "
                f"{item['label']} audit: {item['status']}"
            )
        print(f"summary: {report['status'].upper()}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
