#!/usr/bin/env python3
"""Clone the verified 0.517 notebook and install one candidate at a time."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "notebooks" / "submission" / "baseline-0517"
SOURCE_NOTEBOOK = SOURCE_DIR / "casmi26-parent-spectrum-reranking.ipynb"
SOURCE_METADATA = SOURCE_DIR / "kernel-metadata.json"
MODULE = ROOT / "src" / "candidate_postprocess.py"

CANDIDATES = {
    "candidate-c1-gap-gate": {
        "id": "intoxicatinglips/casmi26-c1-gap-gated-vt-heads",
        "title": "CASMI26 C1 Gap Gated VT Heads",
        "mode": "gap_gate",
        "call": """
_c1_evidence = pd.read_parquet(_candidate_root / "frozen_candidate_evidence.parquet")
_c1_vt_path = _candidate_root / "vt_lists.json"
_c1_vt = json.loads(_c1_vt_path.read_text(encoding="utf8")) if _c1_vt_path.is_file() else {}
_c1_query_path = _candidate_root / "effective_query_spectra.parquet"
_c1_queries = load_query_features(pd.read_parquet(_c1_query_path)) if _c1_query_path.is_file() else {}
_c1_revised, _c1_report = apply_gap_gated_heads(
    _candidate_values,
    _c1_vt,
    load_candidate_support(_c1_evidence),
    query_features=_c1_queries,
)
""",
    },
    "candidate-c2-global-unique": {
        "id": "intoxicatinglips/casmi26-c2-global-unique-rank1",
        "title": "CASMI26 C2 Global Unique Rank1",
        "mode": "global_unique",
        "call": """
_c2_evidence = pd.read_parquet(_candidate_root / "frozen_candidate_evidence.parquet")
_c2_vt_path = _candidate_root / "vt_lists.json"
_c2_vt = json.loads(_c2_vt_path.read_text(encoding="utf8")) if _c2_vt_path.is_file() else {}
_c2_processed = _c2_evidence.loc[
    _c2_evidence.processed.fillna(False).astype(bool), "molecule_id"
].astype(str)
_c2_revised, _c2_report = apply_global_unique_heads(
    _candidate_values,
    _c2_processed,
    _c2_evidence,
    _c2_vt,
)
""",
    },
}


def candidate_cell(source_cell: dict, spec: dict, module_source: str) -> dict:
    original = "".join(source_cell.get("source", []))
    marker = "_variant_receipt = apply_variant("
    if marker not in original:
        raise RuntimeError("Could not locate final variant application")
    prefix = original.split(marker, 1)[0].rstrip()
    module_source = module_source.replace("from __future__ import annotations\n", "")
    call_source = "\n".join(
        f"    {line}" if line else line
        for line in spec["call"].strip("\n").splitlines()
    )
    call_name = "_c1_revised" if spec["mode"] == "gap_gate" else "_c2_revised"
    report_name = "_c1_report" if spec["mode"] == "gap_gate" else "_c2_report"
    source = f"""{prefix}

# ── Candidate implementation ─────────────────────────────────────────────────
{module_source}

_candidate_root = Path("/kaggle/working")

# ── Exact 0.517 control before the candidate ─────────────────────────────────
_control_current = load_submission(_candidate_root / "submission.csv")
_control_before_vt = load_submission(_candidate_root / "submission_before_vt.csv")
_control_revised = exact_vt_tail_restore(_control_current, _control_before_vt, cutoff=4)
save_submission(_control_revised, _candidate_root / "submission.csv")
_control_receipt = dict(
    mode="vt_tail_restore",
    cutoff=4,
    molecules=len(_control_revised),
    changed=sum(
        _control_revised[molecule_id] != candidates
        for molecule_id, candidates in _control_current.items()
    ),
    leader_changed=sum(
        metric_key(_control_revised[molecule_id][0]) != metric_key(candidates[0])
        for molecule_id, candidates in _control_current.items()
    ),
    evidence_sha256="848f2c93bcd3ef7ce4cc8a051bc11dc722a041b97e6a69e8b18ce9e4b63e00e9",
)
(_candidate_root / "000-v66ag-variant.json").write_text(
    json.dumps(_control_receipt, sort_keys=True), encoding="utf8"
)
print("CONTROL RECEIPT", json.dumps(_control_receipt))

# ── Incubated candidate: {spec["title"]} ──────────────────────────────────────
_candidate_receipt_path = _candidate_root / "000-candidate-receipt.json"
try:
    _candidate_values = load_submission(_candidate_root / "submission.csv")
{call_source}
    _candidate_audit = audit_candidate_application(
        _candidate_values,
        {call_name},
        {report_name},
    )
    save_submission({call_name}, _candidate_root / "submission.csv")
    _candidate_receipt = dict(
        status="applied",
        candidate={spec["mode"]!r},
        control=_control_receipt,
        rows=len({call_name}),
        report={report_name},
        audit=_candidate_audit,
    )
    pd.DataFrame({report_name}.get("events", [])).to_csv(
        _candidate_root / "candidate-events.csv", index=False
    )
except Exception as _candidate_exc:
    _candidate_receipt = dict(
        status="preserved_existing_submission_after_error",
        candidate={spec["mode"]!r},
        control=_control_receipt,
        error=f"{{type(_candidate_exc).__name__}}: {{_candidate_exc}}",
    )
    if not globals().get("IS_RERUN", False):
        raise
finally:
    _candidate_receipt_path.write_text(
        json.dumps(_candidate_receipt, indent=2, sort_keys=True),
        encoding="utf8",
    )
print("CANDIDATE RECEIPT", json.dumps(_candidate_receipt)[:2000])
"""
    result = dict(source_cell)
    result["source"] = source.splitlines(keepends=True)
    result["outputs"] = []
    result["execution_count"] = None
    return result


def main() -> None:
    notebook = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf8"))
    metadata = json.loads(SOURCE_METADATA.read_text(encoding="utf8"))
    module_source = MODULE.read_text(encoding="utf8")
    target_index = next(
        index
        for index, cell in enumerate(notebook["cells"])
        if "_variant_receipt = apply_variant(" in "".join(cell.get("source", []))
    )
    for directory, spec in CANDIDATES.items():
        candidate = json.loads(json.dumps(notebook))
        candidate["cells"][target_index] = candidate_cell(
            notebook["cells"][target_index], spec, module_source
        )
        target_dir = ROOT / "notebooks" / "submission" / directory
        target_dir.mkdir(parents=True, exist_ok=True)
        notebook_path = target_dir / SOURCE_NOTEBOOK.name
        notebook_path.write_text(
            json.dumps(candidate, ensure_ascii=False, separators=(",", ":")),
            encoding="utf8",
        )
        candidate_metadata = dict(metadata)
        candidate_metadata.update(
            id=spec["id"],
            title=spec["title"],
            code_file=SOURCE_NOTEBOOK.name,
            is_private=True,
        )
        (target_dir / "kernel-metadata.json").write_text(
            json.dumps(candidate_metadata, indent=2) + "\n", encoding="utf8"
        )
        print(notebook_path)


if __name__ == "__main__":
    main()
