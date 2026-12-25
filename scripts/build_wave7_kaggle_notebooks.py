#!/usr/bin/env python3
"""Build Wave-7 (`S12` & `S13`) clean Kaggle submission notebooks (<1 MB each).

  - `S12`: Proven `S2-v2 (0.524)` anchor + bounded `FLARE-v1/v2` consensus residual (`Ranks 2..10`, `KEEP1=True`, `TailLock(11-25)`)
  - `S13`: Public `0.522` (`mizero_safe` / `jiyuhao v214`, `H1N1`, `0.5/0.5`, `FUSE_KEEP1=True`) + bounded `FRNet + FLARE-v1/v2` (`Ranks 2..10`, `KEEP1=True`, `TailLock(11-25)`)
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import uuid

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
S1_NB_DIR = ROOT / "notebooks" / "submission" / "candidate-s1-v2-pure-ms2"
S2_NB_DIR = ROOT / "notebooks" / "submission" / "candidate-s2-v2-dreams-apex"
MIZERO_NB_DIR = ROOT / "notebooks" / "public_audit_1205" / "mizero_safe"
OUT_ROOT = ROOT / "notebooks" / "submission"


def _make_hook_cell(
    *,
    mode: str,
    title: str,
    base_scores_parquet: str | None,
) -> dict:
    bs_literal = repr(base_scores_parquet) if base_scores_parquet is not None else "None"
    code = f"""# ===== Wave-7 Safe Residual Hook ({title}) =====
import glob as _w7_glob, hashlib as _w7_hash, json as _w7_json, os as _w7_os, sys as _w7_sys
from pathlib import Path as _w7_Path
import pandas as _w7_pd

_w7_work = _w7_Path(_w7_os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_w7_receipt_path = _w7_work / "000-wave7-receipt.json"
_w7_is_rerun = bool(globals().get("IS_RERUN", False))
_w7_nb_t0 = globals().get("NB_T0")
_w7_nb_t0 = float(_w7_nb_t0) if isinstance(_w7_nb_t0, (int, float)) else None

try:
    _w7_code_cands = [
        _w7_Path("/kaggle/input/casmi26-wave5-code"),
        _w7_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-wave5-code"),
    ]
    _w7_code = next((p for p in _w7_code_cands if (p / "wave7_safe_residual.py").is_file()), None)
    if _w7_code is None:
        _chits = sorted(_w7_glob.glob("/kaggle/input/**/wave7_safe_residual.py", recursive=True))
        if _chits:
            _w7_code = _w7_Path(_chits[0]).parent
    if _w7_code is None:
        raise FileNotFoundError("Could not locate casmi26-wave5-code with wave7_safe_residual.py!")

    if str(_w7_code) not in _w7_sys.path:
        _w7_sys.path.insert(0, str(_w7_code))
    from wave7_safe_residual import apply_wave7_safe_residual

    _sub_df = _w7_pd.read_csv(_w7_work / "submission.csv", dtype=str, keep_default_na=False)
    assert list(_sub_df.columns) == ["molecule_id", "smiles"] and _sub_df["molecule_id"].is_unique
    _base_sub = {{
        str(m): [s for s in str(ans).split(";") if s]
        for m, ans in _sub_df.itertuples(index=False, name=None)
    }}

    _revised, _receipt = apply_wave7_safe_residual(
        _base_sub,
        _w7_work,
        mode={mode!r},
        base_scores_parquet={bs_literal},
        nb_t0=_w7_nb_t0,
    )
    assert list(_revised.keys()) == list(_base_sub.keys()), "Molecule ordering changed!"
    assert _receipt.get("rank1_changed") == 0, f"Rank-1 changed: {{_receipt.get('rank1_changed')}}"
    assert _receipt.get("tail_changed") == 0, f"Tail changed: {{_receipt.get('tail_changed')}}"
    assert _receipt.get("exact_candidate_set_preserved") is True, "Candidate set altered!"
    assert int(_receipt.get("max_displacement", 99)) <= 2, f"Max displacement exceeded: {{_receipt.get('max_displacement')}}"
    for _m, _lst in _revised.items():
        assert _lst == _base_sub[_m] or sorted(_lst) == sorted(_base_sub[_m])
        assert _lst[0] == _base_sub[_m][0]
        assert _lst[min(10, len(_lst)):] == _base_sub[_m][min(10, len(_lst)):]
        assert all(isinstance(_s, str) and _s.strip() and (";" not in _s) for _s in _lst)

    if not _w7_is_rerun and _receipt.get("status") == "applied":
        for _ch, _ff in _receipt.get("channel_finite_frac", {{}}).items():
            assert float(_ff) == 1.0, f"Non-finite channel {{_ch}}: {{_ff}}"

    _out_df = _w7_pd.DataFrame([
        {{"molecule_id": _m, "smiles": ";".join(_revised[_m])}}
        for _m in _revised
    ])
    _tmp = _w7_work / "submission.wave7.tmp.csv"
    _out_df.to_csv(_tmp, index=False)
    _tmp.replace(_w7_work / "submission.csv")
    _receipt["submission_sha256"] = _w7_hash.sha256((_w7_work / "submission.csv").read_bytes()).hexdigest()
    _w7_receipt_path.write_text(_w7_json.dumps(_receipt, indent=2, sort_keys=True), encoding="utf8")
    print("[Wave-7 APPLIED]", _w7_json.dumps(_receipt))
except Exception as _w7_exc:
    import traceback as _w7_tb
    _err_rec = {{
        "status": "preserved_existing_submission_after_error",
        "mode": {mode!r},
        "error": f"{{type(_w7_exc).__name__}}: {{_w7_exc}}",
        "traceback": _w7_tb.format_exc()[-2000:],
    }}
    _w7_receipt_path.write_text(_w7_json.dumps(_err_rec, indent=2, sort_keys=True), encoding="utf8")
    print("[Wave-7 ERROR]", _w7_json.dumps(_err_rec))
    if not _w7_is_rerun:
        raise
"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def _validate_notebook_syntax(nb: dict, hook_cell: dict, label: str, extra_check_idx: int | None = None) -> None:
    """Ensure the Wave-7 hook cell and any modified base cells parse as valid Python."""
    ast.parse("".join(hook_cell["source"]), filename=f"{label}_hook_cell")
    if extra_check_idx is not None:
        ast.parse("".join(nb["cells"][extra_check_idx]["source"]), filename=f"{label}_cell_{extra_check_idx}")


def build_s12() -> None:
    out_dir = OUT_ROOT / "candidate-s12b-v7-s2base-flare-safe"
    out_dir.mkdir(parents=True, exist_ok=True)

    nb = json.loads((S2_NB_DIR / "casmi26-parent-spectrum-reranking.ipynb").read_text(encoding="utf8"))
    c36 = "".join(nb["cells"][36]["source"])
    target = '    cand_df["fused_score"] = fused\n'
    assert target in c36, "Expected fused_score line in S2-v2 Cell 36!"
    capture = (
        '    cand_df["fused_score"] = fused\n'
        '    _w7_bs_cols = [c for c in ("molecule_id", "smiles", "fused_score", "library_max") if c in cand_df.columns]\n'
        '    cand_df[_w7_bs_cols].to_parquet(work_dir / "s2_v2_base_scores.parquet", index=False)\n'
    )
    nb["cells"][36]["source"] = c36.replace(target, capture, 1).splitlines(keepends=True)

    hook_cell = _make_hook_cell(
        mode="s12_s2base_flare",
        title="S12b: S2-v2 + FLARE-v1/v2 Safe Residual (Ranks 2-10)",
        base_scores_parquet="s2_v2_base_scores.parquet",
    )
    nb["cells"].insert(37, hook_cell)
    _validate_notebook_syntax(nb, hook_cell, "S12b", extra_check_idx=36)

    nb_file = "casmi26-s12b-v7-s2base-flare-safe.ipynb"
    (out_dir / nb_file).write_text(json.dumps(nb, indent=1), encoding="utf8")

    meta = copy.deepcopy(json.loads((S2_NB_DIR / "kernel-metadata.json").read_text(encoding="utf8")))
    meta["id"] = "intoxicatinglips/casmi26-s12b-v7-s2base-flare-safe"
    meta["title"] = "CASMI26 S12b v7 S2Base FLARE Safe"
    meta["code_file"] = nb_file
    for ds in ("intoxicatinglips/casmi26-wave5-candidates", "intoxicatinglips/casmi26-wave5-code", "intoxicatinglips/casmi26-wave6-models"):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(f"Built S12b (AST OK) -> {out_dir / nb_file} ({(out_dir / nb_file).stat().st_size / 1024:.1f} KB)")


def build_s13() -> None:
    out_dir = OUT_ROOT / "candidate-s13b-v7-pub0522-fr-flare-safe"
    out_dir.mkdir(parents=True, exist_ok=True)

    nb = json.loads((MIZERO_NB_DIR / "casmi26-safe-isomer-fusion-leader-locked.ipynb").read_text(encoding="utf8"))
    assert len(nb["cells"]) == 56, f"Unexpected mizero_safe cell count: {len(nb['cells'])}"
    hook_cell = _make_hook_cell(
        mode="s13_pub0522_fr_flare",
        title="S13b: Public 0.522 + FRNet & FLARE-v1/v2 Safe Residual (Ranks 2-10)",
        base_scores_parquet=None,
    )
    # Insert right after Cell 54 (ICE+GL fusion) and before Cell 55 (Credits Markdown)
    nb["cells"].insert(55, hook_cell)
    _validate_notebook_syntax(nb, hook_cell, "S13b")

    nb_file = "casmi26-s13b-v7-pub0522-fr-flare-safe.ipynb"
    (out_dir / nb_file).write_text(json.dumps(nb, indent=1), encoding="utf8")

    meta = copy.deepcopy(json.loads((MIZERO_NB_DIR / "kernel-metadata.json").read_text(encoding="utf8")))
    meta.pop("id_no", None)
    meta["id"] = "intoxicatinglips/casmi26-s13b-v7-pub0522-fr-flare-safe"
    meta["title"] = "CASMI26 S13b v7 Pub0522 FR FLARE Safe"
    meta["code_file"] = nb_file
    meta["is_private"] = True
    meta["machine_shape"] = "NvidiaTeslaT4"
    meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
    for ds in ("intoxicatinglips/casmi26-wave5-candidates", "intoxicatinglips/casmi26-wave5-code", "intoxicatinglips/casmi26-wave6-models"):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(f"Built S13b -> {out_dir / nb_file} ({(out_dir / nb_file).stat().st_size / 1024:.1f} KB)")


def build_s14() -> None:
    out_dir = OUT_ROOT / "candidate-s14b-v7-s1base-flare-safe"
    out_dir.mkdir(parents=True, exist_ok=True)

    nb = json.loads((S1_NB_DIR / "casmi26-parent-spectrum-reranking.ipynb").read_text(encoding="utf8"))
    c36 = "".join(nb["cells"][36]["source"])
    target = '    cand_df["fused_score"] = fused\n'
    assert target in c36, "Expected fused_score line in S1-v2 Cell 36!"
    capture = (
        '    cand_df["fused_score"] = fused\n'
        '    _w7_bs_cols = [c for c in ("molecule_id", "smiles", "fused_score", "library_max") if c in cand_df.columns]\n'
        '    cand_df[_w7_bs_cols].to_parquet(work_dir / "s1_v2_base_scores.parquet", index=False)\n'
    )
    nb["cells"][36]["source"] = c36.replace(target, capture, 1).splitlines(keepends=True)

    hook_cell = _make_hook_cell(
        mode="s12_s2base_flare",
        title="S14b: S1-v2 Pure-MS2 + FLARE-v1/v2(120p) Safe Residual (Ranks 2-10)",
        base_scores_parquet="s1_v2_base_scores.parquet",
    )
    nb["cells"].insert(37, hook_cell)
    _validate_notebook_syntax(nb, hook_cell, "S14b", extra_check_idx=36)

    nb_file = "casmi26-s14b-v7-s1base-flare-safe.ipynb"
    (out_dir / nb_file).write_text(json.dumps(nb, indent=1), encoding="utf8")

    meta = copy.deepcopy(json.loads((S1_NB_DIR / "kernel-metadata.json").read_text(encoding="utf8")))
    meta.pop("id_no", None)
    meta["id"] = "intoxicatinglips/casmi26-s14b-v7-s1base-flare-safe"
    meta["title"] = "CASMI26 S14b v7 S1Base FLARE Safe"
    meta["code_file"] = nb_file
    meta["is_private"] = True
    meta["machine_shape"] = "NvidiaTeslaT4"
    meta["docker_image"] = "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf"
    for ds in ("intoxicatinglips/casmi26-wave5-candidates", "intoxicatinglips/casmi26-wave5-code", "intoxicatinglips/casmi26-wave6-models"):
        if ds not in meta["dataset_sources"]:
            meta["dataset_sources"].append(ds)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(f"Built S14b (AST OK) -> {out_dir / nb_file} ({(out_dir / nb_file).stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_s12()
    build_s13()
    build_s14()
