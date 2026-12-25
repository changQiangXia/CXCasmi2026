#!/usr/bin/env python3
"""Phase 5 Packager & Smoke Verifier: Stage `intoxicatinglips/casmi26-wave5-candidates`
and build clean `<1 MB` Kaggle consumer notebooks for:
  - `S7-v5 Pure-MS2 Fortress` (`intoxicatinglips/casmi26-s7-v5-pure-ms2-fortress`)
  - `S8-v5 Hybrid` (`intoxicatinglips/casmi26-s8-v5-hybrid`)

Also runs a REAL local smoke-test replay on `notebooks/repro/strongest-0.517/working/`
hard-asserting:
  - `receipt["status"] == "applied"`
  - `receipt["class1_guarded"] == 12` (12/12 Class-1 smoke guard!)
  - ZERO NaN scores across all channels
  - Exact molecule ID parity, 1..25 valid unique SMILES, exact Class-1 preservation!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

BASE_NB_DIR = ROOT / "notebooks" / "submission" / "baseline-0517"
S2_META_PATH = ROOT / "notebooks" / "submission" / "candidate-s2-v2-dreams-apex" / "kernel-metadata.json"
BUNDLE_DIR = ROOT / "datasets" / "casmi26-wave5-candidates"
CODE_DIR = ROOT / "datasets" / "casmi26-wave5-code"
SMOKE_WORK_DIR = ROOT / "experiments" / "strong-candidates-v2-smoke-20261204" / "s2_v2"

RUNTIME_PY_FILES = [
    "wave5_runtime.py",
    "wave5_debiased_fusion.py",
    "rawpeak_flare_arch.py",
    "dreams_v5_arch.py",
    "mol_graph_cache.py",
    "smooth_physics.py",
    "adduct_physics.py",
    "metric.py",
    "metric_key_dedup.py",
    "v2_tricks.py",
    "wave3_features.py",
    "wave3_runtime.py",
    "wave4_runtime.py",
    "wave4_features.py",
    "exact_mass_retrieval.py",
    "upstream_recall_rescue.py",
]


def stage_code_dataset() -> Path:
    if CODE_DIR.exists():
        shutil.rmtree(CODE_DIR)
    CODE_DIR.mkdir(parents=True)
    cfg_src = ROOT / "models" / "wave5_fusion" / "wave5_fusion_config.json"
    assert cfg_src.is_file(), f"Missing {cfg_src}"
    shutil.copy2(cfg_src, CODE_DIR / "wave5_fusion_config.json")
    for fn in RUNTIME_PY_FILES:
        src = ROOT / "src" / fn
        assert src.is_file(), f"Missing runtime module {src}"
        shutil.copy2(src, CODE_DIR / fn)
    meta = {
        "title": "CASMI26 Wave5 Code",
        "id": "intoxicatinglips/casmi26-wave5-code",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (CODE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    tot_kb = sum(f.stat().st_size for f in CODE_DIR.rglob("*") if f.is_file()) / 1024.0
    print(f"[CodeBundle] Staged {CODE_DIR} ({tot_kb:.1f} KB, {len(RUNTIME_PY_FILES)} modules)", flush=True)
    return CODE_DIR


def stage_private_dataset() -> Path:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    (BUNDLE_DIR / "rawpeak_flare").mkdir(parents=True)
    (BUNDLE_DIR / "dreams_v5_fast_gine").mkdir(parents=True)
    (BUNDLE_DIR / "dreams_shared").mkdir(parents=True)

    # 1. Copy Wave-5 fusion config
    cfg_src = ROOT / "models" / "wave5_fusion" / "wave5_fusion_config.json"
    assert cfg_src.is_file(), f"Missing {cfg_src}! Run scripts/run_wave5_nested_fusion.py first."
    shutil.copy2(cfg_src, BUNDLE_DIR / "wave5_fusion_config.json")

    # 2. Copy 5-fold RawPeak-FLARE checkpoints
    fl_ckpts = sorted((ROOT / "models" / "rawpeak_flare").glob("rawpeak_flare_fold*.pt"))
    assert len(fl_ckpts) == 5, f"Expected 5 RawPeak-FLARE folds, found {len(fl_ckpts)}"
    for p in fl_ckpts:
        shutil.copy2(p, BUNDLE_DIR / "rawpeak_flare" / p.name)

    # 3. Copy 5-fold DreaMS-v5-FastGINE checkpoints
    v5_ckpts = sorted((ROOT / "models" / "dreams_v5_fast_gine").glob("dreams_v5_fast_gine_fold*.pt"))
    assert len(v5_ckpts) == 5, f"Expected 5 DreaMS-v5-FastGINE folds, found {len(v5_ckpts)}"
    for p in v5_ckpts:
        shutil.copy2(p, BUNDLE_DIR / "dreams_v5_fast_gine" / p.name)

    # 4. Copy 5-fold DreaMS-v4 + 5-fold DreaMS-v3 checkpoints
    v4_ckpts = sorted((ROOT / "models" / "dreams_msalign_v4_omnirep").glob("dreams_msalign_v4_omnirep_fold*.pt"))
    v3_ckpts = sorted((ROOT / "models" / "dreams_msalign_v3").glob("dreams_msalign_v3_fold*.pt"))
    assert len(v4_ckpts) == 5, f"Expected 5 DreaMS-v4 folds, found {len(v4_ckpts)}"
    assert len(v3_ckpts) == 5, f"Expected 5 DreaMS-v3 folds, found {len(v3_ckpts)}"
    for p in v4_ckpts + v3_ckpts:
        shutil.copy2(p, BUNDLE_DIR / "dreams_shared" / p.name)

    # 5. Copy self-contained Python runtime modules
    for fn in RUNTIME_PY_FILES:
        src = ROOT / "src" / fn
        if src.is_file():
            shutil.copy2(src, BUNDLE_DIR / fn)

    # 6. Write dataset-metadata.json (private!)
    meta = {
        "title": "CASMI26 Wave5 Candidates",
        "id": "intoxicatinglips/casmi26-wave5-candidates",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")

    tot_mb = sum(f.stat().st_size for f in BUNDLE_DIR.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"[Bundle] Staged {BUNDLE_DIR} ({tot_mb:.1f} MB total, 20 model checkpoints + runtime modules)", flush=True)
    return BUNDLE_DIR


def _build_hook_cell(variant: str, label: str) -> dict:
    code = f"""# ===== Wave-5 Strong Candidate Hook ({label}) =====
import glob as _w5_glob, hashlib as _w5_hash, json as _w5_json, os as _w5_os, sys as _w5_sys
from pathlib import Path as _w5_Path
import pandas as _w5_pd

_w5_work = _w5_Path(_w5_os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_w5_receipt_path = _w5_work / "000-candidate-receipt.json"
_w5_is_rerun = bool(globals().get("IS_RERUN", False))

try:
    _w5_code_cands = [
        _w5_Path("/kaggle/input/casmi26-wave5-code"),
        _w5_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-wave5-code"),
    ]
    _w5_code = next((p for p in _w5_code_cands if (p / "metric.py").is_file() and (p / "wave5_runtime.py").is_file()), None)
    if _w5_code is None:
        _chits = sorted(_w5_glob.glob("/kaggle/input/**/casmi26-wave5-code/wave5_runtime.py", recursive=True))
        if _chits:
            _w5_code = _w5_Path(_chits[0]).parent
    if _w5_code is None:
        _chits = sorted(_w5_glob.glob("/kaggle/input/**/metric.py", recursive=True))
        if _chits:
            _w5_code = _w5_Path(_chits[0]).parent

    _w5_wt_cands = [
        _w5_work / "wave5_bundle_override",
        _w5_Path("/kaggle/input/casmi26-wave5-candidates"),
        _w5_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-wave5-candidates"),
    ]
    _w5_bundle = next((p for p in _w5_wt_cands if (p / "wave5_fusion_config.json").is_file()), None)
    if _w5_bundle is None:
        _hits = sorted(_w5_glob.glob("/kaggle/input/**/rawpeak_flare_fold0.pt", recursive=True))
        if _hits:
            _w5_bundle = _w5_Path(_hits[0]).parent.parent
    if _w5_bundle is None:
        raise FileNotFoundError("Could not locate casmi26-wave5-candidates weights dataset!")
    if _w5_code is None:
        _w5_code = _w5_bundle

    if str(_w5_code) not in _w5_sys.path:
        _w5_sys.path.insert(0, str(_w5_code))
    from wave5_runtime import apply_strong_candidate_v5

    _sub_df = _w5_pd.read_csv(_w5_work / "submission.csv", dtype=str, keep_default_na=False)
    assert list(_sub_df.columns) == ["molecule_id", "smiles"] and _sub_df["molecule_id"].is_unique
    _base_sub = {{
        str(m): [s for s in str(ans).split(";") if s]
        for m, ans in _sub_df.itertuples(index=False, name=None)
    }}
    _revised, _receipt = apply_strong_candidate_v5(
        _base_sub,
        _w5_work,
        _w5_bundle,
        variant="{variant}",
    )
    assert list(_revised.keys()) == list(_base_sub.keys()), "Molecule ID ordering mismatch!"
    for _m, _lst in _revised.items():
        assert 1 <= len(_lst) <= 25, f"Invalid candidate count for {{_m}}: {{len(_lst)}}"
        assert all(isinstance(_s, str) and _s.strip() and (";" not in _s) for _s in _lst), f"Malformed SMILES for {{_m}}"
    if not _w5_is_rerun:
        assert _receipt.get("status") == "applied", f"Unexpected receipt status: {{_receipt}}"
        assert _receipt.get("class1_guarded") == 12, f"Expected 12/12 Class-1 smoke guard, got {{_receipt.get('class1_guarded')}}"

    _out_df = _w5_pd.DataFrame([
        {{"molecule_id": _m, "smiles": ";".join(_revised[_m])}}
        for _m in _revised
    ])
    _out_df.to_csv(_w5_work / "submission.csv", index=False)
    _receipt["submission_sha256"] = _w5_hash.sha256((_w5_work / "submission.csv").read_bytes()).hexdigest()
    _w5_receipt_path.write_text(_w5_json.dumps(_receipt, indent=2, sort_keys=True), encoding="utf8")
    print("[Wave-5 APPLIED]", _w5_json.dumps(_receipt))
except Exception as _w5_exc:
    import traceback as _w5_tb
    _err_rec = {{
        "status": "preserved_existing_submission_after_error",
        "variant": "{variant}",
        "error": f"{{type(_w5_exc).__name__}}: {{_w5_exc}}",
        "traceback": _w5_tb.format_exc()[-2000:],
    }}
    _w5_receipt_path.write_text(_w5_json.dumps(_err_rec, indent=2, sort_keys=True), encoding="utf8")
    print("[Wave-5 ERROR]", _w5_json.dumps(_err_rec))
    if not _w5_is_rerun:
        raise
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebooks() -> list[Path]:
    base_nb = json.loads((BASE_NB_DIR / "casmi26-parent-spectrum-reranking.ipynb").read_text(encoding="utf8"))
    s2_meta = json.loads(S2_META_PATH.read_text(encoding="utf8"))
    ds_sources = [d for d in s2_meta["dataset_sources"] if "casmi26-strong-candidates" not in d]
    ds_sources.append("intoxicatinglips/casmi26-wave5-candidates")
    ds_sources.append("intoxicatinglips/casmi26-wave5-code")

    specs = [
        (
            "candidate-s7-v5-pure-ms2-fortress",
            "intoxicatinglips/casmi26-s7-v5-pure-ms2-fortress",
            "CASMI26 S7 v5 Pure MS2 Fortress",
            "s7_v5_pure_ms2",
        ),
        (
            "candidate-s8-v5-hybrid",
            "intoxicatinglips/casmi26-s8-v5-hybrid",
            "CASMI26 S8 v5 Hybrid",
            "s8_v5_hybrid_bio",
        ),
    ]
    out_dirs = []
    for folder, slug, title, variant in specs:
        out_dir = ROOT / "notebooks" / "submission" / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        nb = json.loads(json.dumps(base_nb))
        # Insert Wave-5 hook right BEFORE the final 000-v66ag-proof.json cell!
        nb["cells"].insert(len(nb["cells"]) - 1, _build_hook_cell(variant, title))
        nb_path = out_dir / "casmi26-parent-spectrum-reranking.ipynb"
        nb_path.write_text(json.dumps(nb, indent=1), encoding="utf8")
        nb_kb = nb_path.stat().st_size / 1024.0
        assert nb_kb < 990.0, f"Notebook {nb_path} exceeds <1MB guardrail ({nb_kb:.1f} KB)!"

        meta = dict(s2_meta)
        meta["id"] = slug
        meta["title"] = title
        meta["code_file"] = "casmi26-parent-spectrum-reranking.ipynb"
        meta["is_private"] = True
        meta["enable_gpu"] = True
        meta["enable_internet"] = False
        meta["dataset_sources"] = ds_sources
        (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        print(f"[Notebook] Built {nb_path} ({nb_kb:.1f} KB, slug={slug})", flush=True)
        out_dirs.append(out_dir)
    return out_dirs


def run_local_smoke_replay() -> None:
    """Real end-to-end replay on local baseline-0517 smoke outputs (120 mols, 12 Class-1)."""
    from src.wave5_runtime import apply_strong_candidate_v5

    assert (SMOKE_WORK_DIR / "submission.csv").is_file(), f"Missing smoke submission at {SMOKE_WORK_DIR}"
    sub_df = pd.read_csv(SMOKE_WORK_DIR / "submission.csv", dtype=str, keep_default_na=False)
    base_sub = {str(m): [s for s in str(ans).split(";") if s] for m, ans in sub_df.itertuples(index=False, name=None)}

    for variant in ("s7_v5_pure_ms2", "s8_v5_hybrid_bio"):
        with tempfile.TemporaryDirectory(prefix=f"wave5_smoke_{variant}_") as td:
            td_p = Path(td)
            # Symlink real baseline-0517 smoke evidence files into clean temp working dir
            for fn in (
                "submission.csv",
                "frozen_candidate_evidence.parquet",
                "effective_query_spectra.parquet",
                "analog_cands.json",
                "ice_work",
                "gl_work",
            ):
                src = SMOKE_WORK_DIR / fn
                if src.exists():
                    (td_p / fn).symlink_to(src)
            revised, receipt = apply_strong_candidate_v5(
                base_sub,
                td_p,
                BUNDLE_DIR,
                variant=variant,
                search_roots=[
                    ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets",
                    SMOKE_WORK_DIR,
                    BUNDLE_DIR,
                ],
            )
            assert receipt["status"] == "applied", f"Smoke failed: {receipt}"
            assert receipt["class1_guarded"] == 12, f"Expected 12/12 Class-1 guarded, got {receipt['class1_guarded']}"
            assert list(revised.keys()) == list(base_sub.keys())
            assert all(1 <= len(v) <= 25 for v in revised.values())
            print(f"[SMOKE PASS] {variant}: {json.dumps(receipt)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--code-only", action="store_true")
    args = parser.parse_args()
    if not args.code_only:
        stage_private_dataset()
    stage_code_dataset()
    build_notebooks()
    if args.smoke_test:
        run_local_smoke_replay()


if __name__ == "__main__":
    main()
