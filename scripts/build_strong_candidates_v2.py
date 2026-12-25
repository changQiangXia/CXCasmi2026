#!/usr/bin/env python3
"""Package Strong Candidates S1-v2 & S2-v2 (<1MB offline-safe notebooks + unified private dataset).

Upgrades over v1:
  - Patches Cell 33 (`_analog_overlay`) with koushikrudra's exact 3-line Top-5 SMILES dump
    + wall-time safety guard (`ANALOG_LOOP_CAP_S = 2700`, `ANALOG_END_HOURS = 7.25`) so T5
    MS2-Verified Class-3 Analog Rescue has real candidate SMILES on Kaggle hidden-test reruns.
  - Embeds `src/s1_s2_v2_runtime.py` cleanly into Cell 36 (with exact 0.517 control first,
    T2 Quantile Rank-Match + Hypersphere Fréchet Mean, T4 MS2-Gated Bio-Prior on S2-v2 only,
    H5 Class-1 Gate tau=0.90, T5 MS2-Verified Analog Rescue, strict audit & fail-closed fallback).
  - Stages unified private dataset `kaggle_datasets/casmi26-strong-candidates-v2/`
    (slug: `intoxicatinglips/casmi26-strong-candidates-v2`) with SHA256SUMS.txt — NEVER uploads!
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
RUNTIME_MODULE = ROOT / "src" / "s1_s2_v2_runtime.py"

S1_V2_DIR = ROOT / "models" / "s1_v2_pure_ms2"
S2_V2_DIR = ROOT / "models" / "s2_v2_dreams_apex"
DREAMS_V2_DIR = ROOT / "models" / "dreams_msalign_v2"

UNIFIED_DS_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v2"
UNIFIED_DS_SLUG = "intoxicatinglips/casmi26-strong-candidates-v2"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_unified_dataset_v2() -> dict:
    if UNIFIED_DS_DIR.exists():
        shutil.rmtree(UNIFIED_DS_DIR)
    s1_out = UNIFIED_DS_DIR / "s1_v2"
    s2_out = UNIFIED_DS_DIR / "s2_v2"
    s1_out.mkdir(parents=True, exist_ok=True)
    s2_out.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for p in sorted(S1_V2_DIR.iterdir()):
        if p.is_file():
            dst = s1_out / p.name
            shutil.copy2(p, dst)
            copied.append(dst)
    for p in sorted(S2_V2_DIR.iterdir()):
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

    sums = [f"{_sha256_file(p)}  {p.relative_to(UNIFIED_DS_DIR).as_posix()}" for p in sorted(copied)]
    (UNIFIED_DS_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf8")
    meta = {
        "title": "CASMI26 Strong Candidates v2 (S1-v2 Pure-MS2 + S2-v2 DreaMS-Apex)",
        "id": UNIFIED_DS_SLUG,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (UNIFIED_DS_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (UNIFIED_DS_DIR / "README.md").write_text(
        "# CASMI26 Strong Candidates v2 Bundle\n\n"
        "- `s1_v2/`: 100% Pure-MS2 Anti-Shakeup Fortress (zero bio-prior, unlocked FRNet + physical frag_*, H5 tau=0.90, T5 FRNet-Verified Analog Rescue).\n"
        "- `s2_v2/`: 5-Fold zero-NIST DreaMS-MSAlign v2 + T4 MS2-Gated PubChemLite/LOTUS Bio-Prior + 3-Family Fréchet Ensemble (LGBM + Residual-SetMLP + Linear) + H5 tau=0.90 + T5 Dual-Verified Analog Rescue.\n",
        encoding="utf8",
    )
    total_mb = round(sum(p.stat().st_size for p in UNIFIED_DS_DIR.rglob("*") if p.is_file()) / (1024 * 1024), 2)
    return {"dataset_dir": str(UNIFIED_DS_DIR), "slug": UNIFIED_DS_SLUG, "n_files": len(copied), "total_mb": total_mb, "sha256sums": len(sums)}


def _patch_cell33_analog_smiles(cell: dict) -> dict:
    """Apply koushikrudra's exact Top-5 SMILES dump + wall-time guard to Cell 33."""
    src = "".join(cell.get("source", []))
    old_dump = "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)})"
    new_dump = (
        "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)}, "
        "smiles={k: s for k, s in zip(top.ik14.head(5), top.smiles.head(5))})"
    )
    if old_dump not in src:
        raise RuntimeError("Could not locate analog dump line in Cell 33")
    src = src.replace(old_dump, new_dump, 1)

    old_loop = "    for mid, smis in zip(sub.molecule_id, sub.smiles):"
    new_loop = (
        "    _an_deadline = min(time.time() + 2700, NB_T0 + 7.25 * 3600)\n"
        "    for mid, smis in zip(sub.molecule_id, sub.smiles):\n"
        "        if time.time() > _an_deadline:\n"
        "            audit['deadline'] += 1; new.append(smis); continue"
    )
    if old_loop in src:
        src = src.replace(old_loop, new_loop, 1)

    res = dict(cell)
    res["source"] = src.splitlines(keepends=True)
    res["outputs"] = []
    res["execution_count"] = None
    return res


def _build_cell36_v2(source_cell: dict, *, mode: str, subdir: str, title: str, control_src: str, runtime_src: str) -> dict:
    original = "".join(source_cell.get("source", []))
    marker = "_variant_receipt = apply_variant("
    if marker not in original:
        raise RuntimeError("Could not locate final variant marker in Cell 36")
    prefix = original.split(marker, 1)[0].rstrip()
    control_clean = control_src.replace("from __future__ import annotations\n", "")
    runtime_clean = runtime_src.replace("from __future__ import annotations\n", "")

    source = f"""{prefix}

# ── Exact 0.517 control helpers ──────────────────────────────────────────────
{control_clean}

# ── Strong Candidate v2 runtime ({title}) ────────────────────────────────────
{runtime_clean}

_candidate_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))

# ── Step 1: Exact 0.517 control before strong candidate v2 ───────────────────
_control_current = load_submission(_candidate_root / "submission.csv")
_control_before_vt = load_submission(_candidate_root / "submission_before_vt.csv")
_control_revised = exact_vt_tail_restore(_control_current, _control_before_vt, cutoff=4)
save_submission(_control_revised, _candidate_root / "submission.csv")
_control_receipt = dict(
    mode="vt_tail_restore",
    cutoff=4,
    molecules=len(_control_revised),
    changed=sum(_control_revised[m] != c for m, c in _control_current.items()),
    leader_changed=sum(metric_key(_control_revised[m][0]) != metric_key(c[0]) for m, c in _control_current.items()),
    evidence_sha256="848f2c93bcd3ef7ce4cc8a051bc11dc722a041b97e6a69e8b18ce9e4b63e00e9",
)
(_candidate_root / "000-v66ag-variant.json").write_text(json.dumps(_control_receipt, sort_keys=True), encoding="utf8")
print("CONTROL RECEIPT", json.dumps(_control_receipt))

# ── Step 2: Incubated Strong Candidate v2 ({title}) ──────────────────────────
_candidate_receipt_path = _candidate_root / "000-candidate-receipt.json"
try:
    _bundle_candidates = [
        _candidate_root / "strong_bundle_override" / {subdir!r},
        _candidate_root / "strong_bundle_override",
        Path("/kaggle/input/casmi26-strong-candidates-v2") / {subdir!r},
        Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v2") / {subdir!r},
    ]
    _bundle_dir = next((p for p in _bundle_candidates if (p / "manifest.json").is_file()), None)
    if _bundle_dir is None:
        _hits = sorted(glob.glob("/kaggle/input/**/" + {subdir!r} + "/manifest.json", recursive=True))
        if _hits:
            _bundle_dir = Path(_hits[0]).parent
    if _bundle_dir is None or not (_bundle_dir / "manifest.json").is_file():
        raise FileNotFoundError("Could not locate staged v2 bundle for " + {subdir!r})

    _is_live_rerun = bool(globals().get("IS_RERUN", False))
    _candidate_values = load_submission(_candidate_root / "submission.csv")
    _strong_revised, _strong_report = apply_strong_candidate_v2(
        _candidate_values,
        _candidate_root,
        _bundle_dir,
        mode={mode!r},
        live_analog=_is_live_rerun,
    )
    _strong_audit = audit_strong_submission_v2(
        _candidate_values,
        _strong_revised,
        allow_t5_novel=bool(_strong_report.get("t5_analog_rescue", {{}}).get("inserted_novel", 0) > 0),
    )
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
    pd.DataFrame(_strong_report.get("events", [])).to_csv(_candidate_root / "candidate-events.csv", index=False)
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
    _candidate_receipt_path.write_text(json.dumps(_candidate_receipt, indent=2, sort_keys=True), encoding="utf8")
print("CANDIDATE RECEIPT", json.dumps(_candidate_receipt)[:2000])
"""
    res = dict(source_cell)
    res["source"] = source.splitlines(keepends=True)
    res["outputs"] = []
    res["execution_count"] = None
    return res


def main() -> None:
    notebook = json.loads(SOURCE_NOTEBOOK.read_text(encoding="utf8"))
    metadata = json.loads(SOURCE_METADATA.read_text(encoding="utf8"))
    control_src = CONTROL_MODULE.read_text(encoding="utf8")
    runtime_src = RUNTIME_MODULE.read_text(encoding="utf8")

    analog_idx = next(i for i, c in enumerate(notebook["cells"]) if "ANALOG_DUMP_K" in "".join(c.get("source", [])))
    target_idx = next(i for i, c in enumerate(notebook["cells"]) if "_variant_receipt = apply_variant(" in "".join(c.get("source", [])))

    ds_info = stage_unified_dataset_v2()
    ds_sources = list(metadata.get("dataset_sources", []))
    if UNIFIED_DS_SLUG not in ds_sources:
        ds_sources.append(UNIFIED_DS_SLUG)

    specs = [
        ("S1_v2", "candidate-s1-v2-pure-ms2", "intoxicatinglips/casmi26-s1-v2-pure-ms2", "CASMI26 S1 v2 Pure MS2", "s1_v2_pure_ms2", "s1_v2"),
        ("S2_v2", "candidate-s2-v2-dreams-apex", "intoxicatinglips/casmi26-s2-v2-dreams-apex", "CASMI26 S2 v2 DreaMS Apex", "s2_v2_dreams_apex", "s2_v2"),
    ]

    manifest: dict = {"unified_dataset_v2": ds_info}
    for key, dirname, kid, title, mode, subdir in specs:
        nb_copy = json.loads(json.dumps(notebook))
        nb_copy["cells"][analog_idx] = _patch_cell33_analog_smiles(notebook["cells"][analog_idx])
        nb_copy["cells"][target_idx] = _build_cell36_v2(
            notebook["cells"][target_idx], mode=mode, subdir=subdir, title=title, control_src=control_src, runtime_src=runtime_src
        )
        out_dir = ROOT / "notebooks" / "submission" / dirname
        out_dir.mkdir(parents=True, exist_ok=True)
        nb_path = out_dir / SOURCE_NOTEBOOK.name
        nb_path.write_text(json.dumps(nb_copy, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        sz = nb_path.stat().st_size
        if sz >= 1_048_576:
            raise RuntimeError(f"{key} notebook exceeds Kaggle 1 MB limit ({sz} bytes)")

        c_meta = dict(metadata)
        c_meta.update(id=kid, title=title, code_file=SOURCE_NOTEBOOK.name, is_private=True, dataset_sources=ds_sources)
        (out_dir / "kernel-metadata.json").write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf8")
        manifest[key] = {"notebook": str(nb_path), "notebook_bytes": sz, "notebook_kb": round(sz / 1024, 1), "under_1mb": sz < 1_048_576, "kernel_id": kid}

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
