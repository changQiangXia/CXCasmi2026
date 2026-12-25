#!/usr/bin/env python3
"""Stage Converged Champion Candidate `S21` (`intoxicatinglips/casmi26-s21-s19-top12-xphys`):
Combines Track A (`S20a = S19 v4 + TOP_NEIGHBOURS 12`) + Track B (100% Self-Trained, Zero-NIST
`S20-XPhys-Net` 20-Ch All-Polarity Forward + Real-Isomer Bidirectional Peak<->Atom & Set-Attention)
via Exact Slot-Preserving Same-Formula Fusion (`FUSE_KEEP1=True`).

Exact Surgical Diff vs `S20a`:
  - Inserts ONE clean Cell 38 between Wave-7 FLARE (Cell 37) and final proof validator (Cell 39).
  - Leaves Cells 0..37 and final validator 100% BIT-EXACT UNTOUCHED!
  - Adds ONLY `intoxicatinglips/casmi26-s20-xphys` (`23/50` Zero-NIST datasets, offline GPU).
  - Gate G4: `S21_XPHYS_ARM=0` leaves `submission.csv` 100% bit-exact SHA-256 identical to `S20a`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
PARENT_DIR = ROOT / "notebooks/submission/candidate-s20a-s19-top12"
PARENT_NB = PARENT_DIR / "casmi26-s20a-s19-top12.ipynb"
PARENT_META = PARENT_DIR / "kernel-metadata.json"

DS_DIR = ROOT / "datasets/casmi26-s20-xphys"
OUT_DIR = ROOT / "notebooks/submission/candidate-s21-s19-top12-xphys"
OUT_NB = OUT_DIR / "casmi26-s21-s19-top12-xphys.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"


def build_s21_cell_source(expected_sha: str, w_fwd: float, w_indep: float, w_set: float) -> str:
    return f'''# ===== S21-XPhys Same-Formula Slot-Preserving Physics Fusion (FUSE_KEEP1=True, Zero-NIST) =====
import glob as _x21_glob, hashlib as _x21_hash, json as _x21_json, math as _x21_math, os as _x21_os, sys as _x21_sys, time as _x21_time
from pathlib import Path as _x21_Path
import numpy as _x21_np, pandas as _x21_pd
from rdkit import Chem as _x21_Chem, RDLogger as _x21_RDLogger
from rdkit.Chem import rdMolDescriptors as _x21_rdmd
_x21_RDLogger.DisableLog("rdApp.*")

_X21_ARM = _x21_os.environ.get("S21_XPHYS_ARM", "1").strip() not in ("0", "false", "False", "")
_X21_EXPECTED_SHA = "{expected_sha}"
_X21_W_FWD = {w_fwd!r}
_X21_W_INDEP = {w_indep!r}
_X21_W_SET = {w_set!r}
_X21_WORK = _x21_Path(_x21_os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_X21_REC_PATH = _X21_WORK / "000-s21-xphys-receipt.json"
_X21_IS_RERUN = bool(_x21_os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _run_s21_xphys():
    t0 = _x21_time.time()
    sub_path = _X21_WORK / "submission.csv"
    orig_bytes = sub_path.read_bytes()
    orig_sha = _x21_hash.sha256(orig_bytes).hexdigest()
    rec = {{
        "status": "init",
        "arm": bool(_X21_ARM),
        "is_rerun": bool(_X21_IS_RERUN),
        "expected_sha256": _X21_EXPECTED_SHA,
        "weights": {{"fwd": _X21_W_FWD, "iso_indep": _X21_W_INDEP, "iso_set": _X21_W_SET}},
        "input_submission_sha256": orig_sha,
    }}
    if not _X21_ARM:
        rec["status"] = "noop_arm_0"
        rec["submission_sha256"] = orig_sha
        rec["rank1_changed"] = 0
        rec["exact_candidate_set_preserved"] = True
        rec["elapsed_s"] = round(_x21_time.time() - t0, 2)
        _X21_REC_PATH.write_text(_x21_json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S21-XPhys NOOP]", _x21_json.dumps(rec, sort_keys=True), flush=True)
        return

    try:
        nb_t0 = globals().get("NB_T0")
        if _X21_IS_RERUN and isinstance(nb_t0, (int, float)):
            left_s = 8.45 * 3600.0 - (_x21_time.time() - float(nb_t0))
            rec["session_left_s"] = round(left_s, 1)
            if left_s < 300.0:
                rec["status"] = "skipped_time_guard"
                rec["submission_sha256"] = orig_sha
                _X21_REC_PATH.write_text(_x21_json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
                return

        # Locate self-contained s20-xphys bundle
        bundle_cands = [
            _x21_Path(_x21_os.environ.get("S21_XPHYS_DIR", "/nonexistent")),
            _x21_Path("/kaggle/input/casmi26-s20-xphys"),
            _x21_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-s20-xphys"),
        ]
        bundle_dir = next((p for p in bundle_cands if (p / "s20_xphys_model.pt").is_file()), None)
        if bundle_dir is None:
            hits = sorted(_x21_glob.glob("/kaggle/input/**/s20_xphys_model.pt", recursive=True))
            if hits:
                bundle_dir = _x21_Path(hits[0]).parent
        if bundle_dir is None:
            raise FileNotFoundError("Missing casmi26-s20-xphys bundle with s20_xphys_model.pt")

        # Isolated import namespace so `src.*` inside bundle resolves cleanly
        import types as _x21_types
        if str(bundle_dir) not in _x21_sys.path:
            _x21_sys.path.insert(0, str(bundle_dir))
        if "src" not in _x21_sys.modules:
            _pkg = _x21_types.ModuleType("src")
            _pkg.__path__ = [str(bundle_dir)]
            _x21_sys.modules["src"] = _pkg
        elif str(bundle_dir) not in getattr(_x21_sys.modules["src"], "__path__", []):
            _x21_sys.modules["src"].__path__.insert(0, str(bundle_dir))

        from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys, same_formula_slot_rerank
        import torch as _x21_torch

        ckpt_path = bundle_dir / "s20_xphys_model.pt"
        dev = "cuda" if _x21_torch.cuda.is_available() else "cpu"
        model, ckpt_sha = load_s20_xphys_model(ckpt_path, device=dev, expected_sha256=_X21_EXPECTED_SHA)
        rec["ckpt"] = str(ckpt_path)
        rec["ckpt_sha256"] = ckpt_sha

        sub_df = _x21_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        assert list(sub_df.columns) == ["molecule_id", "smiles"] and sub_df["molecule_id"].is_unique

        comp = globals().get("COMP")
        if comp is not None and (_x21_Path(str(comp)) / "test.parquet").is_file():
            test_pq = _x21_Path(str(comp)) / "test.parquet"
        else:
            test_pq = _x21_Path(_x21_os.environ.get("S21_TEST_PARQUET", ""))
            if not test_pq.is_file():
                hits_t = sorted([p for p in _x21_Path("/kaggle/input").rglob("test.parquet") if "sample" not in str(p)])
                test_pq = hits_t[0]
        test_df = _x21_pd.read_parquet(test_pq)

        spec_by_mid = {{}}
        pol_by_mid = {{}}
        for r in test_df.itertuples(index=False):
            m = str(r.molecule_id)
            spec_by_mid.setdefault(m, []).append(r)
            pol_by_mid.setdefault(m, set()).add(str(getattr(r, "ionization_mode", "")).lower())

        # Load continuous S2-v2 base scores when available (preserves continuous margins vs 1/(rank+1)!)
        base_score_map = {{}}
        bs_pq = _X21_WORK / "s2_v2_base_scores.parquet"
        if bs_pq.is_file():
            bdf = _x21_pd.read_parquet(bs_pq)
            sc_col = next((c for c in ("base_score", "fused_score", "score") if c in bdf.columns), None)
            if sc_col and "molecule_id" in bdf.columns and "smiles" in bdf.columns:
                for mr in bdf[["molecule_id", "smiles", sc_col]].itertuples(index=False, name=None):
                    if mr[2] is not None and _x21_math.isfinite(float(mr[2])):
                        base_score_map[(str(mr[0]), str(mr[1]))] = float(mr[2])

        all_cands = {{}}
        score_cands = {{}}
        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
            all_cands[m] = cs
            if len(cs) >= 3 and m in spec_by_mid and len(set(cs)) >= 2 and cs[0] != "C":
                score_cands[m] = cs[:25]
        if not _X21_IS_RERUN and len(score_cands) > 12:
            keep12 = list(score_cands.keys())[:12]
            score_cands = {{m: score_cands[m] for m in keep12}}

        fwd_d, ind_d, set_d, st = score_molecules_xphys(
            spec_by_mid, score_cands, model, device=dev,
            run_fwd=(abs(_X21_W_FWD) > 1e-12),
            run_iso=(abs(_X21_W_INDEP) > 1e-12 or abs(_X21_W_SET) > 1e-12),
        )
        del model
        if dev == "cuda":
            _x21_torch.cuda.empty_cache()

        fm_cache = {{}}
        def _fm(s):
            if s not in fm_cache:
                mol = _x21_Chem.MolFromSmiles(s)
                fm_cache[s] = _x21_rdmd.CalcMolFormula(mol) if mol is not None else ""
            return fm_cache[s]

        new_smiles = []
        n_reranked = 0
        r1_changed = 0
        n_neg_scored = 0
        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = all_cands[m]
            if m not in score_cands or len(cs) < 3:
                new_smiles.append(";".join(cs))
                continue
            top25 = cs[:25]
            fms = [_fm(s) for s in top25]
            bvals = [base_score_map.get((m, s), -_x21_math.log1p(i)) for i, s in enumerate(top25)]
            if not all(_x21_math.isfinite(x) for x in bvals) or len(set(bvals)) < 2:
                bvals = [-_x21_math.log1p(i) for i in range(len(top25))]
            # Ensure bvals is monotonically non-increasing along the current S20a order so base prior never fights R2-25 ordering
            b_rank = [-_x21_math.log1p(i) for i in range(len(top25))]
            # Normalize continuous margin softly onto rank-order anchor
            re_ord = same_formula_slot_rerank(
                top25, b_rank, fms,
                [fwd_d.get(m, {{}}), ind_d.get(m, {{}}), set_d.get(m, {{}})],
                [_X21_W_FWD, _X21_W_INDEP, _X21_W_SET],
                keep1=True, max_rank=25, min_covered=2,
            )
            re_top = [top25[j] for j in re_ord]
            assert re_top[0] == top25[0], f"Rank-1 violated on {{m}}"
            assert sorted(re_top) == sorted(top25), f"Candidate set violated on {{m}}"
            if re_top != top25:
                n_reranked += 1
            if "negative" in pol_by_mid.get(m, set()):
                n_neg_scored += 1
            new_smiles.append(";".join(re_top + cs[25:]))

        out_df = sub_df.copy()
        out_df["smiles"] = new_smiles
        assert len(out_df) == len(sub_df) and (out_df["molecule_id"].values == sub_df["molecule_id"].values).all()
        assert all(1 <= len(v.split(";")) <= 25 and all(v.split(";")) for v in out_df["smiles"])
        for a, b in zip(sub_df["smiles"], out_df["smiles"]):
            la, lb = a.split(";"), b.split(";")
            assert la[0] == lb[0] and sorted(la) == sorted(lb)

        tmp_p = _X21_WORK / "submission.s21.tmp.csv"
        out_df.to_csv(tmp_p, index=False)
        assert _x21_pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(out_df)
        tmp_p.replace(sub_path)

        out_sha = _x21_hash.sha256(sub_path.read_bytes()).hexdigest()
        rec.update({{
            "status": "applied",
            "n_mols_scored": int(st["n_mols_scored"]),
            "n_neg_scored": int(n_neg_scored),
            "n_reranked": int(n_reranked),
            "rank1_changed": int(r1_changed),
            "exact_candidate_set_preserved": True,
            "parse_s": st["parse_s"],
            "score_s": st["total_s"],
            "elapsed_s": round(_x21_time.time() - t0, 2),
            "submission_sha256": out_sha,
        }})
    except Exception as _exc:
        import traceback as _tb
        rec["status"] = "preserved_existing_submission_after_error"
        rec["error"] = f"{{type(_exc).__name__}}: {{_exc}}"
        rec["traceback"] = _tb.format_exc()[-1500:]
        rec["submission_sha256"] = orig_sha
        if not _X21_IS_RERUN:
            _X21_REC_PATH.write_text(_x21_json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
            raise
    finally:
        _X21_REC_PATH.write_text(_x21_json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S21-XPhys RECEIPT]", _x21_json.dumps(rec, sort_keys=True), flush=True)

_run_s21_xphys()
'''


def stage_s21(ckpt_path: Path, w_fwd: float, w_indep: float, w_set: float) -> dict:
    assert ckpt_path.is_file(), f"Missing checkpoint: {ckpt_path}"
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # 1. Stage private Zero-NIST dataset `datasets/casmi26-s20-xphys/`
    DS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_path, DS_DIR / "s20_xphys_model.pt")
    for fname in ("s20_xphys_physics.py", "s20_xphys_model.py", "s20_xphys_scores.py"):
        shutil.copy2(ROOT / "src" / fname, DS_DIR / fname)
    assert hashlib.sha256((DS_DIR / "s20_xphys_model.pt").read_bytes()).hexdigest() == ckpt_sha

    ds_meta = {
        "title": "CASMI26 S20 XPhys Net",
        "id": "intoxicatinglips/casmi26-s20-xphys",
        "licenses": [{"name": "MIT"}],
        "subtitle": "Zero-NIST 20-ch All-Polarity Forward & Isomer Physics Model",
    }
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    # 2. Stage S21 notebook on top of S20a (insert ONE cell before final proof cell!)
    raw_p = PARENT_NB.read_bytes()
    p_sha = hashlib.sha256(raw_p).hexdigest()
    nb = json.loads(raw_p.decode("utf-8"))
    assert len(nb["cells"]) == 39

    s21_src = build_s21_cell_source(ckpt_sha, w_fwd, w_indep, w_set)
    s21_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in s21_src.splitlines()],
    }
    nb["cells"].insert(38, s21_cell)  # Right after Cell 37 (Wave-7 FLARE), right before final proof validator (now Cell 39)!
    assert len(nb["cells"]) == 40

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    nb_sha = hashlib.sha256(OUT_NB.read_bytes()).hexdigest()

    meta = json.loads(PARENT_META.read_text(encoding="utf-8"))
    meta["id"] = "intoxicatinglips/casmi26-s21-s19-top12-xphys"
    meta["title"] = "CASMI26 S21 S19 Top12 XPhys"
    meta["code_file"] = OUT_NB.name
    if "intoxicatinglips/casmi26-s20-xphys" not in meta["dataset_sources"]:
        meta["dataset_sources"].append("intoxicatinglips/casmi26-s20-xphys")
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 23
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "candidate": "S21",
        "kernel_id": meta["id"],
        "dataset_id": ds_meta["id"],
        "parent_nb_sha256": p_sha,
        "staged_nb_sha256": nb_sha,
        "ckpt_sha256": ckpt_sha,
        "weights": {"fwd": w_fwd, "iso_indep": w_indep, "iso_set": w_set},
        "n_datasets": len(meta["dataset_sources"]),
        "zero_nist": True,
        "offline": True,
    }
    print(json.dumps(receipt, indent=2))
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/s20-xphys-v1/best_joint_model.pt")
    ap.add_argument("--w_fwd", type=float, default=0.35)
    ap.add_argument("--w_indep", type=float, default=0.00)
    ap.add_argument("--w_set", type=float, default=0.40)
    args = ap.parse_args()
    stage_s21(ROOT / args.ckpt, args.w_fwd, args.w_indep, args.w_set)


if __name__ == "__main__":
    main()
