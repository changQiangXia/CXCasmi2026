#!/usr/bin/env python3
"""Build clean, verified (<1 MB) Kaggle submission notebooks for Wave-6 `S10-v6` and `S11-v6`."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "notebooks" / "submission" / "candidate-s7-v5-pure-ms2-fortress"


WAVE6_CELL_TEMPLATE = '''# ===== Wave-6 Strong Candidate Hook ({title}) =====
import glob as _w6_glob, hashlib as _w6_hash, json as _w6_json, os as _w6_os, sys as _w6_sys
from pathlib import Path as _w6_Path
import pandas as _w6_pd

_w6_work = _w6_Path(_w6_os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_w6_receipt_path = _w6_work / "000-candidate-receipt.json"
_w6_is_rerun = bool(globals().get("IS_RERUN", False))

try:
    _w6_code_cands = [
        _w6_Path("/kaggle/input/casmi26-wave5-code"),
        _w6_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-wave5-code"),
    ]
    _w6_code = next((p for p in _w6_code_cands if (p / "wave6_runtime.py").is_file()), None)
    if _w6_code is None:
        _chits = sorted(_w6_glob.glob("/kaggle/input/**/wave6_runtime.py", recursive=True))
        if _chits:
            _w6_code = _w6_Path(_chits[0]).parent
    if _w6_code is None:
        raise FileNotFoundError("Could not locate casmi26-wave5-code dataset with wave6_runtime.py!")

    _w5_wt_cands = [
        _w6_Path("/kaggle/input/casmi26-wave5-candidates"),
        _w6_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-wave5-candidates"),
    ]
    _w5_bundle = next((p for p in _w5_wt_cands if p.is_dir()), None)
    if _w5_bundle is None:
        _hits = sorted(_w6_glob.glob("/kaggle/input/**/rawpeak_flare_fold0.pt", recursive=True))
        if _hits:
            _w5_bundle = _w6_Path(_hits[0]).parent.parent
    if _w5_bundle is None:
        raise FileNotFoundError("Could not locate casmi26-wave5-candidates weights dataset!")

    _w6_wt_cands = [
        _w6_Path("/kaggle/input/casmi26-wave6-models"),
        _w6_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-wave6-models"),
    ]
    _w6_bundle = next((p for p in _w6_wt_cands if p.is_dir()), None)
    if _w6_bundle is None:
        _hits6 = sorted(_w6_glob.glob("/kaggle/input/**/rawpeak_flare_v2_large_fold0.pt", recursive=True))
        if _hits6:
            _w6_bundle = _w6_Path(_hits6[0]).parent.parent
    if _w6_bundle is None:
        raise FileNotFoundError("Could not locate casmi26-wave6-models weights dataset!")

    if str(_w6_code) not in _w6_sys.path:
        _w6_sys.path.insert(0, str(_w6_code))
    from wave6_runtime import apply_strong_candidate_v6

    _sub_df = _w6_pd.read_csv(_w6_work / "submission.csv", dtype=str, keep_default_na=False)
    assert list(_sub_df.columns) == ["molecule_id", "smiles"] and _sub_df["molecule_id"].is_unique
    _base_sub = {{
        str(m): [s for s in str(ans).split(";") if s]
        for m, ans in _sub_df.itertuples(index=False, name=None)
    }}
    _revised, _receipt = apply_strong_candidate_v6(
        _base_sub,
        _w6_work,
        _w5_bundle,
        _w6_bundle,
        variant="{variant}",
    )
    assert list(_revised.keys()) == list(_base_sub.keys()), "Molecule ID ordering mismatch!"
    for _m, _lst in _revised.items():
        assert 1 <= len(_lst) <= 25, f"Invalid candidate count for {{_m}}: {{len(_lst)}}"
        assert all(isinstance(_s, str) and _s.strip() and (";" not in _s) for _s in _lst), f"Malformed SMILES for {{_m}}"
    if not _w6_is_rerun:
        assert _receipt.get("status") == "applied", f"Unexpected receipt status: {{_receipt}}"
        assert _receipt.get("class1_guarded") == 12, f"Expected 12/12 Class-1 smoke guard, got {{_receipt.get('class1_guarded')}}"

    _out_df = _w6_pd.DataFrame([
        {{"molecule_id": _m, "smiles": ";".join(_revised[_m])}}
        for _m in _revised
    ])
    _out_df.to_csv(_w6_work / "submission.csv", index=False)
    _receipt["submission_sha256"] = _w6_hash.sha256((_w6_work / "submission.csv").read_bytes()).hexdigest()
    _w6_receipt_path.write_text(_w6_json.dumps(_receipt, indent=2, sort_keys=True), encoding="utf8")
    print("[Wave-6 APPLIED]", _w6_json.dumps(_receipt))
except Exception as _w6_exc:
    import traceback as _w6_tb
    _err_rec = {{
        "status": "preserved_existing_submission_after_error",
        "variant": "{variant}",
        "error": f"{{type(_w6_exc).__name__}}: {{_w6_exc}}",
        "traceback": _w6_tb.format_exc()[-2000:],
    }}
    _w6_receipt_path.write_text(_w6_json.dumps(_err_rec, indent=2, sort_keys=True), encoding="utf8")
    print("[Wave-6 ERROR]", _w6_json.dumps(_err_rec))
    if not _w6_is_rerun:
        raise
'''


def build_nb(dst_name: str, slug: str, title: str, variant: str, dump_acr_structures: bool = False) -> Path:
    dst_dir = ROOT / "notebooks" / "submission" / dst_name
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(SRC_DIR, dst_dir)

    meta = json.loads((dst_dir / "kernel-metadata.json").read_text())
    meta["id"] = slug
    meta["title"] = title
    if "intoxicatinglips/casmi26-wave6-models" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("intoxicatinglips/casmi26-wave6-models")
    (dst_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    nb_p = dst_dir / "casmi26-parent-spectrum-reranking.ipynb"
    nb = json.loads(nb_p.read_text())
    nb["cells"][-2]["source"] = WAVE6_CELL_TEMPLATE.format(title=title, variant=variant)

    if dump_acr_structures:
        old_line = "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)})"
        new_line = "dumped[mid] = dict(direct=float(dm), cands={k: float(p) for k, p in zip(top.ik14, top.pred)}, structures=[dict(smiles=str(s), pred=float(p)) for s, p in zip(top.smiles[:8], top.pred[:8])])"
        patched = False
        for c in nb["cells"]:
            s = "".join(c["source"]) if isinstance(c["source"], list) else str(c["source"])
            if old_line in s:
                c["source"] = s.replace(old_line, new_line)
                patched = True
                break
        assert patched, "Failed to patch analog_cands structures dump line!"

    nb_p.write_text(json.dumps(nb, indent=1), encoding="utf8")
    sz_kb = nb_p.stat().st_size / 1024.0
    assert sz_kb < 1024.0, f"Notebook {nb_p} exceeds 1 MB ({sz_kb:.1f} KB)!"
    print(f"Built {dst_dir.name}: slug={slug}, variant={variant}, acr_dump={dump_acr_structures}, size={sz_kb:.1f} KB")
    return dst_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s11-variant", type=str, default="s11_v6_recall_acr_pure")
    args = parser.parse_args()

    build_nb(
        "candidate-s10-v6-flare-v2-fortress",
        "intoxicatinglips/casmi26-s10-v6-flare-v2-fortress",
        "CASMI26 S10 v6 FLARE v2 Fortress",
        "s10_v6_pure_ms2",
        dump_acr_structures=False,
    )
    build_nb(
        "candidate-s11-v6-challenger",
        "intoxicatinglips/casmi26-s11-v6-challenger",
        "CASMI26 S11 v6 Challenger",
        args.s11_variant,
        dump_acr_structures=("acr" in args.s11_variant),
    )


if __name__ == "__main__":
    main()
