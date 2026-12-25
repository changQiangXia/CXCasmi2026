#!/usr/bin/env python3
"""Package Strong Candidates S1 & S2 as <1MB submission-ready Kaggle notebooks + 1 unified private dataset.

Unified Staged Private Dataset (`kaggle_datasets/casmi26-strong-candidates-v1/`):
  - `s1/`: 15x LightGBM LambdaRank `.txt` + `linear_calibrators.json` + `manifest.json`
  - `s2/`: 5x DreaMS-MSAlign v2 `.pt` + 5x Residual-SetMLP `.pt` + 15x LightGBM `.txt` + `linear_calibrators.json` + `manifest.json`
  - `SHA256SUMS.txt`, `dataset-metadata.json`, `README.md`
  - NEVER uploaded automatically (awaits explicit user approval).

Notebooks (BOTH strictly < 1,000 KB to pass Kaggle's 1 MB kernels-push source limit):
  - S1 (`notebooks/submission/candidate-s1-meta-frag-rerank/`)
  - S2 (`notebooks/submission/candidate-s2-dreams-multifamily/`)
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "notebooks" / "submission" / "baseline-0517"
SOURCE_NOTEBOOK = SOURCE_DIR / "casmi26-parent-spectrum-reranking.ipynb"
SOURCE_METADATA = SOURCE_DIR / "kernel-metadata.json"
CONTROL_MODULE = ROOT / "src" / "candidate_postprocess.py"
RUNTIME_MODULE = ROOT / "src" / "s1_s2_runtime.py"

S1_MODEL_DIR = ROOT / "models" / "s1_meta_frag_v1"
S2_MODEL_DIR = ROOT / "models" / "s2_dreams_multifamily_v1"
DREAMS_V2_DIR = ROOT / "models" / "dreams_msalign_v2"

UNIFIED_DATASET_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v1"
UNIFIED_DATASET_SLUG = "intoxicatinglips/casmi26-strong-candidates-v1"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_unified_dataset() -> dict:
    """Stage unified private Kaggle dataset for both S1 and S2 (NEVER uploads automatically)."""
    if UNIFIED_DATASET_DIR.exists():
        shutil.rmtree(UNIFIED_DATASET_DIR)
    s1_out = UNIFIED_DATASET_DIR / "s1"
    s2_out = UNIFIED_DATASET_DIR / "s2"
    s1_out.mkdir(parents=True, exist_ok=True)
    s2_out.mkdir(parents=True, exist_ok=True)

    # Remove stale legacy staging dir if present
    old_s2_dir = ROOT / "kaggle_datasets" / "casmi26-s2-dreams-multifamily-bundle"
    if old_s2_dir.exists():
        shutil.rmtree(old_s2_dir)

    copied: list[Path] = []
    for p in sorted(S1_MODEL_DIR.iterdir()):
        if p.is_file():
            dst = s1_out / p.name
            shutil.copy2(p, dst)
            copied.append(dst)

    for p in sorted(S2_MODEL_DIR.iterdir()):
        if p.is_file():
            dst = s2_out / p.name
            shutil.copy2(p, dst)
            copied.append(dst)

    for f in range(5):
        src = DREAMS_V2_DIR / f"dreams_msalign_v2_fold{f}.pt"
        if not src.is_file():
            raise FileNotFoundError(f"Missing DreaMS-MSAlign v2 checkpoint: {src}")
        dst = s2_out / src.name
        shutil.copy2(src, dst)
        copied.append(dst)

    sums_lines = [f"{_sha256_file(p)}  {p.relative_to(UNIFIED_DATASET_DIR).as_posix()}" for p in sorted(copied)]
    (UNIFIED_DATASET_DIR / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf8")

    meta = {
        "title": "CASMI26 Strong Candidates v1 (S1 Meta-Frag + S2 DreaMS-MSAlign v2)",
        "id": UNIFIED_DATASET_SLUG,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (UNIFIED_DATASET_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (UNIFIED_DATASET_DIR / "README.md").write_text(
        "# CASMI26 Strong Candidates v1 Bundle\n\n"
        "- `s1/`: Zero-DreaMS, zero-NIST Unlocked-FRNet + Physical Fragmentation Meta-Reranker (15x LGBM LambdaRank + 5-fold Regularized Linear Listwise + H5 Class-1 Gate).\n"
        "- `s2/`: 5-fold zero-NIST DreaMS-MSAlign v2 projection heads (trained on 1.31M Enveda180 + Clean NP spectra, MassSpecGym-disjoint validated) + 3-Family Multi-Family Reranker (LGBM LambdaRank + PyTorch Residual-SetMLP + Linear Listwise + H6 Rank-Matching Fusion + H5 Class-1 Gate).\n",
        encoding="utf8",
    )

    total_bytes = sum(p.stat().st_size for p in UNIFIED_DATASET_DIR.rglob("*") if p.is_file())
    return {
        "dataset_dir": str(UNIFIED_DATASET_DIR),
        "slug": UNIFIED_DATASET_SLUG,
        "n_files": len(copied),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "sha256sums": len(sums_lines),
    }


def _build_candidate_cell(
    source_cell: dict,
    *,
    mode: str,
    subdir: str,
    title: str,
    control_source: str,
    runtime_source: str,
) -> dict:
    original = "".join(source_cell.get("source", []))
    marker = "_variant_receipt = apply_variant("
    if marker not in original:
        raise RuntimeError("Could not locate final variant application in baseline Cell 36")
    prefix = original.split(marker, 1)[0].rstrip()

    control_clean = control_source.replace("from __future__ import annotations\n", "")
    runtime_clean = runtime_source.replace("from __future__ import annotations\n", "")

    source = f"""{prefix}

# ── Exact 0.517 control helpers ──────────────────────────────────────────────
{control_clean}

# ── Strong Candidate runtime ({title}) ───────────────────────────────────────
{runtime_clean}

_candidate_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))

# ── Step 1: Exact 0.517 control before strong candidate ──────────────────────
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

# ── Step 2: Incubated Strong Candidate ({title}) ─────────────────────────────
_candidate_receipt_path = _candidate_root / "000-candidate-receipt.json"
try:
    _bundle_candidates = [
        _candidate_root / "strong_bundle_override" / {subdir!r},
        _candidate_root / "strong_bundle_override",
        Path("/kaggle/input/casmi26-strong-candidates-v1") / {subdir!r},
        Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v1") / {subdir!r},
    ]
    _bundle_dir = next((p for p in _bundle_candidates if (p / "manifest.json").is_file()), None)
    if _bundle_dir is None:
        _hits = sorted(glob.glob("/kaggle/input/**/" + {subdir!r} + "/manifest.json", recursive=True))
        if _hits:
            _bundle_dir = Path(_hits[0]).parent
    if _bundle_dir is None or not (_bundle_dir / "manifest.json").is_file():
        raise FileNotFoundError("Could not locate staged bundle for " + {subdir!r})

    _candidate_values = load_submission(_candidate_root / "submission.csv")
    _strong_revised, _strong_report = apply_strong_candidate(
        _candidate_values,
        _candidate_root,
        _bundle_dir,
        mode={mode!r},
    )
    _strong_audit = audit_strong_submission(_candidate_values, _strong_revised)
    save_submission(_strong_revised, _candidate_root / "submission.csv")
    _candidate_receipt = dict(
        status="applied",
        candidate={mode!r},
        bundle_dir=str(_bundle_dir),
        control=_control_receipt,
        rows=len(_strong_revised),
        report=_strong_report,
        audit=_strong_audit,
    )
    pd.DataFrame(_strong_report.get("events", [])).to_csv(
        _candidate_root / "candidate-events.csv", index=False
    )
except Exception as _candidate_exc:
    _candidate_receipt = dict(
        status="preserved_existing_submission_after_error",
        candidate={mode!r},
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
    control_src = CONTROL_MODULE.read_text(encoding="utf8")
    runtime_src = RUNTIME_MODULE.read_text(encoding="utf8")

    target_index = next(
        idx
        for idx, cell in enumerate(notebook["cells"])
        if "_variant_receipt = apply_variant(" in "".join(cell.get("source", []))
    )

    ds_info = stage_unified_dataset()
    ds_sources = list(metadata.get("dataset_sources", []))
    if UNIFIED_DATASET_SLUG not in ds_sources:
        ds_sources.append(UNIFIED_DATASET_SLUG)

    specs = [
        (
            "S1",
            "candidate-s1-meta-frag-rerank",
            "intoxicatinglips/casmi26-s1-meta-frag-rerank",
            "CASMI26 S1 Unlocked-FRNet Meta-Frag Reranker",
            "s1_meta_frag_rerank",
            "s1",
        ),
        (
            "S2",
            "candidate-s2-dreams-multifamily",
            "intoxicatinglips/casmi26-s2-dreams-multifamily",
            "CASMI26 S2 DreaMS-MSAlign v2 Multi-Family Ensemble",
            "s2_dreams_multifamily",
            "s2",
        ),
    ]

    manifest: dict = {"unified_dataset": ds_info}
    for key, dirname, kid, title, mode, subdir in specs:
        nb_copy = json.loads(json.dumps(notebook))
        nb_copy["cells"][target_index] = _build_candidate_cell(
            notebook["cells"][target_index],
            mode=mode,
            subdir=subdir,
            title=title,
            control_source=control_src,
            runtime_source=runtime_src,
        )
        out_dir = ROOT / "notebooks" / "submission" / dirname
        out_dir.mkdir(parents=True, exist_ok=True)
        nb_path = out_dir / SOURCE_NOTEBOOK.name
        nb_path.write_text(json.dumps(nb_copy, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        sz_bytes = nb_path.stat().st_size
        if sz_bytes >= 1_048_576:
            raise RuntimeError(f"{key} notebook exceeds Kaggle 1 MB source limit ({sz_bytes} bytes)")

        c_meta = dict(metadata)
        c_meta.update(
            id=kid,
            title=title,
            code_file=SOURCE_NOTEBOOK.name,
            is_private=True,
            dataset_sources=ds_sources,
        )
        (out_dir / "kernel-metadata.json").write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf8")
        manifest[key] = {
            "notebook": str(nb_path),
            "notebook_bytes": sz_bytes,
            "notebook_kb": round(sz_bytes / 1024, 1),
            "under_kaggle_1mb_limit": sz_bytes < 1_048_576,
            "kernel_id": kid,
        }

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
