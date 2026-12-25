#!/usr/bin/env python3
"""Package Wave-3 Strong Candidates S3-v3 & S4-v3 (<1MB offline-safe notebooks + unified private dataset).

Architecture:
  - Unified private dataset `intoxicatinglips/casmi26-strong-candidates-v3`:
      * `code/src/`: exact verified Python modules (`wave3_runtime.py`, `wave3_features.py`,
        `adduct_physics.py`, `metric_key_dedup.py`, `metric.py`, `upstream_recall_rescue.py`,
        `candidate_postprocess.py`) — imported cleanly from `/kaggle/input/.../code` so both
        notebooks stay ~910 KB (well under Kaggle's 1 MB limit) with ZERO copy-paste drift!
      * `dreams_shared/`: 5-fold DreaMS-MSAlign v3 (`SetPoolDreaMSNetV3`) + 5-fold DreaMS-MSAlign v2
      * `l1_np_core/`: Level-1 NP1500 Pure-MS2+Physics Core (trained on 1,500 real NPs)
      * `s3_v3/`: S3-v3 Level-2 3-Family Fréchet weights (Super-0521 + MS2-Gated Bio-Prior)
      * `s4_v3/`: S4-v3 Level-2 3-Family Fréchet weights (100% Pure-MS2 Fortress, ZERO bio-prior!)
  - Notebook A (`S3-v3`, `intoxicatinglips/casmi26-s3-v3-super0521-dreams`):
      * Base `kozykappa 0.521` (Cell 35 `formula_consensus` kept!)
      * Cell 32 patched with Top-5 analog SMILES dump + 7.25h wall guard
      * Cell 36 upgraded `ICEGL_GL_POLICY = 'N1'` (strict superset: AS355 [M+H]+/[M+Na]+ PLUS N1 proxy!)
      * Cell 37 invokes `apply_strong_candidate_v3(..., subdir='s3_v3')` + strict audit + atomic write + `000-candidate-receipt.json`
  - Notebook B (`S4-v3`, `intoxicatinglips/casmi26-s4-v3-pure-ms2-fortress`):
      * ZERO PubChemLite/LOTUS bio-prior anywhere! (Cell 35 replaced with exact `vt_tail_restore(cutoff=4)` control!)
      * Cell 32 patched with Top-5 analog SMILES dump + 7.25h wall guard
      * Cell 36 upgraded `ICEGL_GL_POLICY = 'N1'` (pure MS2 forward-spectrum isomer fusion)
      * Cell 37 invokes `apply_strong_candidate_v3(..., subdir='s4_v3')` + strict audit + atomic write + `000-candidate-receipt.json`
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_NB = ROOT / "notebooks" / "public" / "kozykappa-0521-as355" / "casmi26-lb-0-521-isomer-fusion-as355.ipynb"
SOURCE_META = ROOT / "notebooks" / "submission" / "control-public-0521" / "kernel-metadata.json"

DREAMS_V2_DIR = ROOT / "models" / "dreams_msalign_v2"
DREAMS_V3_DIR = ROOT / "models" / "dreams_msalign_v3"
L1_CORE_DIR = ROOT / "models" / "wave3_l1_np_core"
S3_V3_DIR = ROOT / "models" / "s3_v3_super0521_dreams"
S4_V3_DIR = ROOT / "models" / "s4_v3_pure_ms2_fortress"

UNIFIED_DS_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v3"
UNIFIED_DS_SLUG = "intoxicatinglips/casmi26-strong-candidates-v3"

CODE_FILES = [
    "__init__.py",
    "metric.py",
    "metric_key_dedup.py",
    "adduct_physics.py",
    "upstream_recall_rescue.py",
    "wave3_features.py",
    "wave3_runtime.py",
    "candidate_postprocess.py",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_unified_dataset_v3() -> dict:
    if UNIFIED_DS_DIR.exists():
        shutil.rmtree(UNIFIED_DS_DIR)
    code_out = UNIFIED_DS_DIR / "code" / "src"
    dreams_out = UNIFIED_DS_DIR / "dreams_shared"
    l1_out = UNIFIED_DS_DIR / "l1_np_core"
    s3_out = UNIFIED_DS_DIR / "s3_v3"
    s4_out = UNIFIED_DS_DIR / "s4_v3"
    for d in (code_out, dreams_out, l1_out, s3_out, s4_out):
        d.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []

    # 1. Code modules
    for fn in CODE_FILES:
        src = ROOT / "src" / fn
        if fn == "__init__.py" and not src.is_file():
            dst = code_out / fn
            dst.write_text("", encoding="utf8")
            copied.append(dst)
        else:
            if not src.is_file():
                raise FileNotFoundError(f"Missing runtime source module: {src}")
            dst = code_out / fn
            shutil.copy2(src, dst)
            copied.append(dst)

    # 2. Shared 5-fold DreaMS v2 + 5-fold DreaMS v3 checkpoints
    for f in range(5):
        for prefix, ddir in (("dreams_msalign_v2", DREAMS_V2_DIR), ("dreams_msalign_v3", DREAMS_V3_DIR)):
            src = ddir / f"{prefix}_fold{f}.pt"
            if not src.is_file():
                raise FileNotFoundError(f"Missing DreaMS checkpoint: {src}")
            dst = dreams_out / src.name
            shutil.copy2(src, dst)
            copied.append(dst)

    # 3. Level-1 NP1500 Core + Level-2 S3-v3 & S4-v3 models
    for src_dir, dst_dir in ((L1_CORE_DIR, l1_out), (S3_V3_DIR, s3_out), (S4_V3_DIR, s4_out)):
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing model directory: {src_dir}")
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                dst = dst_dir / p.name
                shutil.copy2(p, dst)
                copied.append(dst)

    sums = [f"{_sha256_file(p)}  {p.relative_to(UNIFIED_DS_DIR).as_posix()}" for p in sorted(copied)]
    (UNIFIED_DS_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf8")
    meta = {
        "title": "CASMI26 Wave-3 Strong Candidates v3 Bundle",
        "id": UNIFIED_DS_SLUG,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (UNIFIED_DS_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (UNIFIED_DS_DIR / "README.md").write_text(
        "# CASMI26 Wave-3 Strong Candidates v3 Bundle\n\n"
        "- `dreams_shared/`: 5-fold zero-NIST DreaMS-MSAlign v3 (Multi-Spectrum Set-Attention + 22 adducts) + 5-fold v2.\n"
        "- `l1_np_core/`: Level-1 Pure-MS2+Physics Core trained on 1,500 real MSG-disjoint Natural Products (Cohort-NP1500).\n"
        "- `s3_v3/`: S3-v3 Super-0521 + NP1500 Core + DreaMS v2+v3 + Adduct-SMARTS + MS2-Gated Bio-Prior + Top-100 Rescue.\n"
        "- `s4_v3/`: S4-v3 100% Pure-MS2 Multimodal Fortress (ZERO bio-prior) + NP1500 Core + DreaMS v2+v3 + Adduct-SMARTS + Top-100 Rescue.\n",
        encoding="utf8",
    )
    total_mb = round(sum(p.stat().st_size for p in UNIFIED_DS_DIR.rglob("*") if p.is_file()) / (1024 * 1024), 2)
    return {"dataset_dir": str(UNIFIED_DS_DIR), "slug": UNIFIED_DS_SLUG, "n_files": len(copied), "total_mb": total_mb, "sha256sums": len(sums)}


def _patch_cell32_analog_smiles(cell: dict) -> dict:
    src = "".join(cell.get("source", []))
    old_dump = "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)})"
    new_dump = (
        "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)}, "
        "smiles={k: s for k, s in zip(top.ik14.head(5), top.smiles.head(5))})"
    )
    if old_dump not in src:
        raise RuntimeError("Could not locate analog dump line in Cell 32")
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


def _patch_cell35_pure_ms2_control(cell: dict) -> dict:
    """For S4-v3 ONLY: replace bio-prior Cell 35 with exact zero-bio-prior vt_tail_restore(cutoff=4)."""
    src = """# ===== S4-v3 Pure-MS2 Fortress: ZERO bio-prior overlay; apply exact vt_tail_restore(cutoff=4) =====
import glob, json, os, sys
from pathlib import Path

_w3_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_w3_ds_candidates = [
    _w3_root / "strong_bundle_override",
    Path("/kaggle/input/casmi26-strong-candidates-v3"),
    Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v3"),
]
_w3_bundle = next((p for p in _w3_ds_candidates if (p / "code" / "src" / "candidate_postprocess.py").is_file()), None)
if _w3_bundle is None:
    _hits = sorted(glob.glob("/kaggle/input/**/code/src/candidate_postprocess.py", recursive=True))
    if _hits:
        _w3_bundle = Path(_hits[0]).parents[2]
if _w3_bundle is not None and str(_w3_bundle / "code") not in sys.path:
    sys.path.insert(0, str(_w3_bundle / "code"))
from src.candidate_postprocess import exact_vt_tail_restore, load_submission, metric_key, save_submission

_cur_s4 = load_submission(_w3_root / "submission.csv")
_bvt_p = _w3_root / "submission_before_vt.csv"
if _bvt_p.is_file():
    _bvt_s4 = load_submission(_bvt_p)
    _rev_s4 = exact_vt_tail_restore(_cur_s4, _bvt_s4, cutoff=4)
    save_submission(_rev_s4, _w3_root / "submission.csv")
    _s4_ctrl = dict(mode="vt_tail_restore_pure_ms2", cutoff=4, molecules=len(_rev_s4), changed=sum(_rev_s4[m] != c for m, c in _cur_s4.items()))
else:
    _s4_ctrl = dict(mode="vt_tail_restore_skipped_no_bvt", molecules=len(_cur_s4), changed=0)
(_w3_root / "000-s4-pure-ms2-control.json").write_text(json.dumps(_s4_ctrl, sort_keys=True), encoding="utf8")
print("S4 PURE-MS2 CONTROL", json.dumps(_s4_ctrl), flush=True)
"""
    res = dict(cell)
    res["source"] = src.splitlines(keepends=True)
    res["outputs"] = []
    res["execution_count"] = None
    return res


def _patch_cell36_n1_superset(cell: dict) -> dict:
    """Upgrade GLACIER policy from AS355 -> N1 (strict superset: keeps ALL AS355 [M+H]+/[M+Na]+ PLUS N1 proxy!)."""
    src = "".join(cell.get("source", []))
    old = "ICEGL_GL_POLICY = 'AS355'"
    new = "ICEGL_GL_POLICY = 'N1'"
    if old not in src:
        raise RuntimeError("Could not locate ICEGL_GL_POLICY = 'AS355' in Cell 36")
    src = src.replace(old, new, 1)
    res = dict(cell)
    res["source"] = src.splitlines(keepends=True)
    res["outputs"] = []
    res["execution_count"] = None
    return res


def _build_cell37_wave3(*, mode: str, subdir: str, title: str) -> dict:
    src = f"""# ===== Wave-3 Strong Candidate Final Reranker + Top-100 Recall Rescue ({title}) =====
import glob, json, os, sys
from pathlib import Path
import pandas as pd

_candidate_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_candidate_receipt_path = _candidate_root / "000-candidate-receipt.json"
try:
    _bundle_candidates = [
        _candidate_root / "strong_bundle_override",
        Path("/kaggle/input/casmi26-strong-candidates-v3"),
        Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v3"),
    ]
    _bundle_root = next((p for p in _bundle_candidates if (p / {subdir!r} / "manifest.json").is_file()), None)
    if _bundle_root is None:
        _hits = sorted(glob.glob("/kaggle/input/**/" + {subdir!r} + "/manifest.json", recursive=True))
        if _hits:
            _bundle_root = Path(_hits[0]).parents[1]
    if _bundle_root is None or not (_bundle_root / {subdir!r} / "manifest.json").is_file():
        raise FileNotFoundError("Could not locate staged v3 bundle for " + {subdir!r})

    _code_dir = _bundle_root / "code"
    if _code_dir.is_dir() and str(_code_dir) not in sys.path:
        sys.path.insert(0, str(_code_dir))

    from src.candidate_postprocess import load_submission, save_submission
    from src.wave3_runtime import apply_strong_candidate_v3, audit_strong_submission_v3

    _is_live_rerun = bool(globals().get("IS_RERUN", False))
    _base_sub = load_submission(_candidate_root / "submission.csv")
    _revised_sub, _strong_report = apply_strong_candidate_v3(
        _base_sub,
        _candidate_root,
        _bundle_root,
        subdir={subdir!r},
        mode={mode!r},
        live_rescue=_is_live_rerun,
    )
    _ur = _strong_report.get("upstream_rescue", {{}})
    _rescued_any = (
        int(_ur.get("dups_removed", 0)) > 0
        or int(_ur.get("backfilled", 0)) > 0
        or int(_ur.get("rescued", 0)) > 0
    )
    _strong_audit = audit_strong_submission_v3(_base_sub, _revised_sub, allow_novel=_rescued_any)
    save_submission(_revised_sub, _candidate_root / "submission.csv")
    _candidate_receipt = dict(
        status="applied",
        version="v3",
        candidate={mode!r},
        bundle_root=str(_bundle_root),
        rows=len(_revised_sub),
        report=_strong_report,
        audit=_strong_audit,
    )
except Exception as _candidate_exc:
    _candidate_receipt = dict(
        status="preserved_existing_submission_after_error",
        version="v3",
        candidate={mode!r},
        error=f"{{type(_candidate_exc).__name__}}: {{_candidate_exc}}",
    )
    if not globals().get("IS_RERUN", False):
        raise
finally:
    _candidate_receipt_path.write_text(json.dumps(_candidate_receipt, indent=2, sort_keys=True), encoding="utf8")
print("WAVE3 CANDIDATE RECEIPT", json.dumps(_candidate_receipt)[:2500], flush=True)
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def main() -> None:
    notebook = json.loads(SOURCE_NB.read_text(encoding="utf8"))
    metadata = json.loads(SOURCE_META.read_text(encoding="utf8"))

    analog_idx = next(i for i, c in enumerate(notebook["cells"]) if "ANALOG_DUMP_K" in "".join(c.get("source", [])))
    overlay_idx = next(i for i, c in enumerate(notebook["cells"]) if "apply_overlay('formula_consensus'" in "".join(c.get("source", [])))
    icegl_idx = next(i for i, c in enumerate(notebook["cells"]) if "ICEGL_GL_POLICY = 'AS355'" in "".join(c.get("source", [])))

    ds_info = stage_unified_dataset_v3()
    ds_sources = list(metadata.get("dataset_sources", []))
    if UNIFIED_DS_SLUG not in ds_sources:
        ds_sources.append(UNIFIED_DS_SLUG)

    specs = [
        (
            "S3_v3",
            "candidate-s3-v3-super0521-dreams",
            "intoxicatinglips/casmi26-s3-v3-super0521-dreams",
            "CASMI26 S3 v3 Super0521 DreaMS",
            "s3_v3_super0521_dreams",
            "s3_v3",
            True,   # keep Cell 35 formula_consensus
        ),
        (
            "S4_v3",
            "candidate-s4-v3-pure-ms2-fortress",
            "intoxicatinglips/casmi26-s4-v3-pure-ms2-fortress",
            "CASMI26 S4 v3 Pure MS2 Fortress",
            "s4_v3_pure_ms2_fortress",
            "s4_v3",
            False,  # replace Cell 35 with ZERO-bio-prior control!
        ),
    ]

    manifest: dict = {"unified_dataset_v3": ds_info}
    for key, dirname, kid, title, mode, subdir, keep_overlay in specs:
        nb_copy = json.loads(json.dumps(notebook))
        nb_copy["cells"][analog_idx] = _patch_cell32_analog_smiles(notebook["cells"][analog_idx])
        if not keep_overlay:
            nb_copy["cells"][overlay_idx] = _patch_cell35_pure_ms2_control(notebook["cells"][overlay_idx])
        nb_copy["cells"][icegl_idx] = _patch_cell36_n1_superset(notebook["cells"][icegl_idx])
        nb_copy["cells"].append(_build_cell37_wave3(mode=mode, subdir=subdir, title=title))

        out_dir = ROOT / "notebooks" / "submission" / dirname
        out_dir.mkdir(parents=True, exist_ok=True)
        nb_name = f"{dirname}.ipynb"
        nb_path = out_dir / nb_name
        nb_path.write_text(json.dumps(nb_copy, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
        sz = nb_path.stat().st_size
        if sz >= 1_048_576:
            raise RuntimeError(f"{key} notebook exceeds Kaggle 1 MB limit ({sz} bytes)")

        c_meta = dict(metadata)
        c_meta["id"] = kid
        c_meta["title"] = title
        c_meta["code_file"] = nb_name
        c_meta["is_private"] = True
        c_meta["enable_gpu"] = True
        c_meta["enable_internet"] = False
        c_meta["dataset_sources"] = ds_sources
        (out_dir / "kernel-metadata.json").write_text(json.dumps(c_meta, indent=2) + "\n", encoding="utf8")
        manifest[key] = {"notebook": str(nb_path), "size_bytes": sz, "size_kb": round(sz / 1024, 1), "kernel_id": kid}

    out_m = ROOT / "experiments" / "wave3-final" / "packaging_manifest.json"
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
