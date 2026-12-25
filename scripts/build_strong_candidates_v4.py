#!/usr/bin/env python3
"""Package Wave-4 Strong Candidates S5-v4 & S6-v4 (<1MB notebooks + unified private dataset v4).

Upgrades over Wave-3:
  - Unified private dataset `intoxicatinglips/casmi26-strong-candidates-v4`:
      * `code/src/`: verified Wave-4 runtime, features, exact-mass retrieval, adduct physics, dedup
      * `dreams_shared/`: 5-fold DreaMS-v4-OmniRep + 5-fold DreaMS-v3 + 5-fold DreaMS-v2 (15 folds!)
      * `pool_bank/dreams_v4_pool_bank_fp16.npz`: 759,011 exact-mass sorted unified pool structures!
      * `l1_np_core_v4/`: Level-1 NP1500 Core v4 (0.9696 zero-shot AUC / 0.8032 zero-shot MRR!)
      * `s5_v4/` & `s6_v4/`: Level-2 3-Family Fréchet models (S5-v4 +0.0252 / +6,-0; S6-v4 zero-bio +0.0210 / +5,-0)
  - Notebook A (`S5-v4`, `intoxicatinglips/casmi26-s5-v4-super0521-omnirep`):
      * Cell 32 patched with Top-5 analog SMILES dump + 7.25h wall guard
      * Cell 35 keeps `formula_consensus` (0.521 proven LB boost)
      * NEW Cell 35.5: Pre-ICE/GL 759k Exact-Mass Retrieval Expansion (`pre_icegl_exact_mass_expand`)!
      * Cell 36 upgraded `ICEGL_GL_POLICY = 'N1'` (strict superset: AS355 + N1 proxy, now judging rescued candidates too!)
      * Cell 37 invokes `apply_strong_candidate_v4(..., subdir='s5_v4')` + strict audit + `000-candidate-receipt.json`
  - Notebook B (`S6-v4`, `intoxicatinglips/casmi26-s6-v4-pure-ms2-omnirep`):
      * 100% ZERO bio-prior (Cell 35 replaced with exact `vt_tail_restore(cutoff=4)`)
      * NEW Cell 35.5: Pre-ICE/GL 759k Exact-Mass Retrieval Expansion!
      * Cell 36 upgraded `ICEGL_GL_POLICY = 'N1'`
      * Cell 37 invokes `apply_strong_candidate_v4(..., subdir='s6_v4')` + strict audit + `000-candidate-receipt.json`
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
DREAMS_V4_DIR = ROOT / "models" / "dreams_msalign_v4_omnirep"
POOL_BANK_PATH = ROOT / "data" / "dreams_v4_pool_bank_fp16.npz"
L1_CORE_V4_DIR = ROOT / "models" / "wave4_l1_np_core"
S5_V4_DIR = ROOT / "models" / "s5_v4_super0521_omnirep"
S6_V4_DIR = ROOT / "models" / "s6_v4_pure_ms2_omnirep"

UNIFIED_DS_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v4"
UNIFIED_DS_SLUG = "intoxicatinglips/casmi26-strong-candidates-v4"

CODE_FILES = [
    "__init__.py",
    "metric.py",
    "metric_key_dedup.py",
    "adduct_physics.py",
    "exact_mass_retrieval.py",
    "upstream_recall_rescue.py",
    "wave3_features.py",
    "wave3_runtime.py",
    "wave4_features.py",
    "wave4_runtime.py",
    "candidate_postprocess.py",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_unified_dataset_v4() -> dict:
    if UNIFIED_DS_DIR.exists():
        shutil.rmtree(UNIFIED_DS_DIR)
    code_out = UNIFIED_DS_DIR / "code" / "src"
    dreams_out = UNIFIED_DS_DIR / "dreams_shared"
    bank_out = UNIFIED_DS_DIR / "pool_bank"
    l1_out = UNIFIED_DS_DIR / "l1_np_core_v4"
    s5_out = UNIFIED_DS_DIR / "s5_v4"
    s6_out = UNIFIED_DS_DIR / "s6_v4"
    for d in (code_out, dreams_out, bank_out, l1_out, s5_out, s6_out):
        d.mkdir(parents=True, exist_ok=True)

    copied: list[Path] = []
    for fn in CODE_FILES:
        src = ROOT / "src" / fn
        dst = code_out / fn
        if fn == "__init__.py" and not src.is_file():
            dst.write_text("", encoding="utf8")
        else:
            if not src.is_file():
                raise FileNotFoundError(f"Missing source module: {src}")
            shutil.copy2(src, dst)
        copied.append(dst)

    for f in range(5):
        for prefix, ddir in (
            ("dreams_msalign_v2", DREAMS_V2_DIR),
            ("dreams_msalign_v3", DREAMS_V3_DIR),
            ("dreams_msalign_v4_omnirep", DREAMS_V4_DIR),
        ):
            src = ddir / f"{prefix}_fold{f}.pt"
            if not src.is_file():
                raise FileNotFoundError(f"Missing checkpoint: {src}")
            dst = dreams_out / src.name
            shutil.copy2(src, dst)
            copied.append(dst)

    if not POOL_BANK_PATH.is_file():
        raise FileNotFoundError(f"Missing 759k pool bank: {POOL_BANK_PATH}")
    dst_bank = bank_out / POOL_BANK_PATH.name
    shutil.copy2(POOL_BANK_PATH, dst_bank)
    copied.append(dst_bank)

    for src_dir, dst_dir in ((L1_CORE_V4_DIR, l1_out), (S5_V4_DIR, s5_out), (S6_V4_DIR, s6_out)):
        for p in sorted(src_dir.iterdir()):
            if p.is_file():
                dst = dst_dir / p.name
                shutil.copy2(p, dst)
                copied.append(dst)

    sums = [f"{_sha256_file(p)}  {p.relative_to(UNIFIED_DS_DIR).as_posix()}" for p in sorted(copied)]
    (UNIFIED_DS_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf8")
    meta = {
        "title": "CASMI26 Wave-4 OmniRep + 759k Pool Bank Bundle",
        "id": UNIFIED_DS_SLUG,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (UNIFIED_DS_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (UNIFIED_DS_DIR / "README.md").write_text(
        "# CASMI26 Wave-4 OmniRep + 759k Exact-Mass Pool Bank Bundle\n\n"
        "- 15 zero-NIST DreaMS alignment folds (5x v4-OmniRep + 5x v3 + 5x v2)\n"
        "- 759,011-structure mass-sorted fp16 Exact-Mass Pool Bank (pool_meta + LOTUS/NPAtlas + COCONUT)\n"
        "- Level-1 NP1500 Core v4 + Level-2 S5-v4 (Super-0521) & S6-v4 (100% Pure-MS2 Fortress)\n",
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
    src = """# ===== S6-v4 Pure-MS2 Fortress: ZERO bio-prior overlay; apply exact vt_tail_restore(cutoff=4) =====
import glob, json, os, sys
from pathlib import Path

_w4_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_w4_ds = [
    _w4_root / "strong_bundle_override",
    Path("/kaggle/input/casmi26-strong-candidates-v4"),
    Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v4"),
]
_w4_bundle = next((p for p in _w4_ds if (p / "code" / "src" / "candidate_postprocess.py").is_file()), None)
if _w4_bundle is None:
    _hits = sorted(glob.glob("/kaggle/input/**/code/src/candidate_postprocess.py", recursive=True))
    if _hits:
        _w4_bundle = Path(_hits[0]).parents[2]
if _w4_bundle is not None and str(_w4_bundle / "code") not in sys.path:
    sys.path.insert(0, str(_w4_bundle / "code"))
from src.candidate_postprocess import exact_vt_tail_restore, load_submission, save_submission

_cur_s6 = load_submission(_w4_root / "submission.csv")
_bvt_p = _w4_root / "submission_before_vt.csv"
if _bvt_p.is_file():
    _bvt_s6 = load_submission(_bvt_p)
    _rev_s6 = exact_vt_tail_restore(_cur_s6, _bvt_s6, cutoff=4)
    save_submission(_rev_s6, _w4_root / "submission.csv")
    _s6_ctrl = dict(mode="vt_tail_restore_pure_ms2_v4", cutoff=4, molecules=len(_rev_s6), changed=sum(_rev_s6[m] != c for m, c in _cur_s6.items()))
else:
    _s6_ctrl = dict(mode="vt_tail_restore_skipped_no_bvt", molecules=len(_cur_s6), changed=0)
(_w4_root / "000-s6-pure-ms2-control.json").write_text(json.dumps(_s6_ctrl, sort_keys=True), encoding="utf8")
print("S6 PURE-MS2 CONTROL", json.dumps(_s6_ctrl), flush=True)
"""
    res = dict(cell)
    res["source"] = src.splitlines(keepends=True)
    res["outputs"] = []
    res["execution_count"] = None
    return res


def _build_cell_pre_icegl_v4() -> dict:
    src = """# ===== Wave-4 P0-1 + P0-2: Pre-ICE/GL 759k Exact-Mass Retrieval Expansion =====
import glob, json, os, sys
from pathlib import Path

_pre_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
try:
    _ds_cands = [
        _pre_root / "strong_bundle_override",
        Path("/kaggle/input/casmi26-strong-candidates-v4"),
        Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v4"),
    ]
    _b_root = next((p for p in _ds_cands if (p / "pool_bank" / "dreams_v4_pool_bank_fp16.npz").is_file()), None)
    if _b_root is None:
        _hits = sorted(glob.glob("/kaggle/input/**/pool_bank/dreams_v4_pool_bank_fp16.npz", recursive=True))
        if _hits:
            _b_root = Path(_hits[0]).parents[1]
    if _b_root is not None:
        if str(_b_root / "code") not in sys.path:
            sys.path.insert(0, str(_b_root / "code"))
        from src.candidate_postprocess import load_submission, save_submission
        from src.wave4_runtime import pre_icegl_exact_mass_expand

        _cur_pre = load_submission(_pre_root / "submission.csv")
        _exp_sub, _pre_rep = pre_icegl_exact_mass_expand(
            _cur_pre,
            _pre_root,
            _b_root,
            live_rescue=bool(globals().get("IS_RERUN", False)),
        )
        if _pre_rep.get("backfilled", 0) > 0 or _pre_rep.get("pre_icegl_inserted", 0) > 0:
            save_submission(_exp_sub, _pre_root / "submission.csv")
        (_pre_root / "000-pre-icegl-expand.json").write_text(json.dumps(_pre_rep, indent=2, sort_keys=True), encoding="utf8")
        print("PRE-ICEGL 759K EXPAND", json.dumps(_pre_rep), flush=True)
except Exception as _pre_exc:
    print(f"[pre-icegl] skipped after error (existing submission kept): {type(_pre_exc).__name__}: {_pre_exc}", flush=True)
    if not globals().get("IS_RERUN", False):
        raise
"""
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def _patch_cell36_n1_superset(cell: dict) -> dict:
    src = "".join(cell.get("source", []))
    old = "ICEGL_GL_POLICY = 'AS355'"
    if old not in src:
        raise RuntimeError("Could not locate ICEGL_GL_POLICY = 'AS355'")
    src = src.replace(old, "ICEGL_GL_POLICY = 'N1'", 1)
    res = dict(cell)
    res["source"] = src.splitlines(keepends=True)
    res["outputs"] = []
    res["execution_count"] = None
    return res


def _build_cell_final_wave4(*, mode: str, subdir: str, title: str) -> dict:
    src = f"""# ===== Wave-4 Strong Candidate Final Reranker ({title}) =====
import glob, json, os, sys
from pathlib import Path

_candidate_root = Path(os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_candidate_receipt_path = _candidate_root / "000-candidate-receipt.json"
try:
    _bundle_candidates = [
        _candidate_root / "strong_bundle_override",
        Path("/kaggle/input/casmi26-strong-candidates-v4"),
        Path("/kaggle/input/datasets/intoxicatinglips/casmi26-strong-candidates-v4"),
    ]
    _bundle_root = next((p for p in _bundle_candidates if (p / {subdir!r} / "manifest.json").is_file()), None)
    if _bundle_root is None:
        _hits = sorted(glob.glob("/kaggle/input/**/" + {subdir!r} + "/manifest.json", recursive=True))
        if _hits:
            _bundle_root = Path(_hits[0]).parents[1]
    if _bundle_root is None or not (_bundle_root / {subdir!r} / "manifest.json").is_file():
        raise FileNotFoundError("Could not locate staged v4 bundle for " + {subdir!r})

    _code_dir = _bundle_root / "code"
    if _code_dir.is_dir() and str(_code_dir) not in sys.path:
        sys.path.insert(0, str(_code_dir))

    from src.candidate_postprocess import load_submission, save_submission
    from src.wave3_runtime import audit_strong_submission_v3
    from src.wave4_runtime import apply_strong_candidate_v4

    _is_live_rerun = bool(globals().get("IS_RERUN", False))
    _base_sub = load_submission(_candidate_root / "submission.csv")
    _revised_sub, _strong_report = apply_strong_candidate_v4(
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
    _pre_info = json.loads((_candidate_root / "000-pre-icegl-expand.json").read_text(encoding="utf8")) if (_candidate_root / "000-pre-icegl-expand.json").is_file() else {{}}
    _candidate_receipt = dict(
        status="applied",
        version="v4",
        candidate={mode!r},
        bundle_root=str(_bundle_root),
        rows=len(_revised_sub),
        pre_icegl_expand=_pre_info,
        report=_strong_report,
        audit=_strong_audit,
    )
except Exception as _candidate_exc:
    _candidate_receipt = dict(
        status="preserved_existing_submission_after_error",
        version="v4",
        candidate={mode!r},
        error=f"{{type(_candidate_exc).__name__}}: {{_candidate_exc}}",
    )
    if not globals().get("IS_RERUN", False):
        raise
finally:
    _candidate_receipt_path.write_text(json.dumps(_candidate_receipt, indent=2, sort_keys=True), encoding="utf8")
print("WAVE4 CANDIDATE RECEIPT", json.dumps(_candidate_receipt)[:2500], flush=True)
"""
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def main() -> None:
    notebook = json.loads(SOURCE_NB.read_text(encoding="utf8"))
    metadata = json.loads(SOURCE_META.read_text(encoding="utf8"))

    analog_idx = next(i for i, c in enumerate(notebook["cells"]) if "ANALOG_DUMP_K" in "".join(c.get("source", [])))
    overlay_idx = next(i for i, c in enumerate(notebook["cells"]) if "apply_overlay('formula_consensus'" in "".join(c.get("source", [])))
    icegl_idx = next(i for i, c in enumerate(notebook["cells"]) if "ICEGL_GL_POLICY = 'AS355'" in "".join(c.get("source", [])))

    ds_info = stage_unified_dataset_v4()
    ds_sources = list(metadata.get("dataset_sources", []))
    if UNIFIED_DS_SLUG not in ds_sources:
        ds_sources.append(UNIFIED_DS_SLUG)

    specs = [
        ("S5_v4", "candidate-s5-v4-super0521-omnirep", "intoxicatinglips/casmi26-s5-v4-super0521-omnirep", "CASMI26 S5 v4 Super0521 OmniRep", "s5_v4_super0521_omnirep", "s5_v4", True),
        ("S6_v4", "candidate-s6-v4-pure-ms2-omnirep", "intoxicatinglips/casmi26-s6-v4-pure-ms2-omnirep", "CASMI26 S6 v4 Pure MS2 OmniRep", "s6_v4_pure_ms2_omnirep", "s6_v4", False),
    ]

    manifest: dict = {"unified_dataset_v4": ds_info}
    for key, dirname, kid, title, mode, subdir, keep_overlay in specs:
        nb_copy = json.loads(json.dumps(notebook))
        nb_copy["cells"][analog_idx] = _patch_cell32_analog_smiles(notebook["cells"][analog_idx])
        if not keep_overlay:
            nb_copy["cells"][overlay_idx] = _patch_cell35_pure_ms2_control(notebook["cells"][overlay_idx])
        nb_copy["cells"][icegl_idx] = _patch_cell36_n1_superset(notebook["cells"][icegl_idx])
        # Insert Pre-ICE/GL 759k Exact-Mass Retrieval RIGHT BEFORE Cell 36 (ICE+GL N1)!
        nb_copy["cells"].insert(icegl_idx, _build_cell_pre_icegl_v4())
        # Append Final Wave-4 Reranker Cell AFTER ICE+GL N1!
        nb_copy["cells"].append(_build_cell_final_wave4(mode=mode, subdir=subdir, title=title))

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

    out_m = ROOT / "experiments" / "wave4-final" / "packaging_manifest.json"
    out_m.parent.mkdir(parents=True, exist_ok=True)
    out_m.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
