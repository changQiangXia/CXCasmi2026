#!/usr/bin/env python3
"""Stage Converged Aggressive-Yet-Tight Champion `S21 v2` (`intoxicatinglips/casmi26-s21-s19-top12-xphys` v2):
Combines Track A (`S20a = S19 v4 + TOP_NEIGHBOURS 12`) + Track B (`2x S20-XPhys-Fwd384`, 26.5M x 2,
100% Self-Trained Zero-NIST 20-Channel All-Polarity Generative Forward Fragmentation) via:
  1) Exact slot-preserving same-formula fusion on Ranks 2..25 (`w_s2=0.30, w_s3=0.35`, `keep1=True`).
  2) Class-1-Guarded (`library_max < 0.825`) Unanimous Dual-Seed Same-Formula Top-10 Rank-1 Promotion
     (`dz_s2 >= 1.50` AND `dz_s3 >= 1.50` AND `raw_gap >= 0.06` AND `min_raw >= 0.40`, `max_prom_rank=10`).
     Fail-safe to `KEEP1=True` if `frozen_candidate_evidence.parquet` / `library_max` is unavailable.

Exact Surgical Diff vs `S20a v1`:
  - Inserts ONE clean Cell 38 between Wave-7 FLARE (Cell 37) and final proof validator (Cell 39).
  - Leaves Cells 0..37 and final validator 100% BIT-EXACT UNTOUCHED!
  - Uses exact same 23/50 Zero-NIST datasets (`casmi26-s20-xphys` updated with both `d=384` checkpoints),
    offline GPU (`enable_internet: false`).
  - Gate G4: `S21_XPHYS_ARM=0` leaves `submission.csv` 100% bit-exact SHA-256 identical to `S20a v1`.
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


def build_s21v2_cell_source(
    sha_s2: str,
    sha_s3: str,
    w_s2: float,
    w_s3: float,
    c1_tau: float,
    z_thr: float,
    raw_gap: float,
    min_raw: float,
    max_prom_rank: int,
) -> str:
    return f'''# ===== S21 v2: 2xS20-XPhys-Fwd384 Same-Formula Slot Fusion + Class-1-Guarded Unanimous R1 Promotion (Zero-NIST) =====
import glob as _x21_glob, hashlib as _x21_hash, json as _x21_json, math as _x21_math, os as _x21_os, sys as _x21_sys, time as _x21_time
from pathlib import Path as _x21_Path
import numpy as _x21_np, pandas as _x21_pd
from rdkit import Chem as _x21_Chem, RDLogger as _x21_RDLogger
from rdkit.Chem import rdMolDescriptors as _x21_rdmd
_x21_RDLogger.DisableLog("rdApp.*")

_X21_ARM = _x21_os.environ.get("S21_XPHYS_ARM", "1").strip() not in ("0", "false", "False", "")
_X21_R1_PROMOTE_ENV = _x21_os.environ.get("S21_R1_PROMOTE", "1").strip() not in ("0", "false", "False", "")
_X21_EXPECTED_SHAS = [
    ("s20_xphys_fwd384_s2.pt", "{sha_s2}"),
    ("s20_xphys_fwd384_s3.pt", "{sha_s3}"),
]
_X21_WEIGHTS = [{w_s2!r}, {w_s3!r}]
_X21_C1_TAU = {c1_tau!r}
_X21_Z_THR = {z_thr!r}
_X21_RAW_GAP = {raw_gap!r}
_X21_MIN_RAW = {min_raw!r}
_X21_MAX_PROM_RANK = {max_prom_rank!r}
_X21_WORK = _x21_Path(_x21_os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_X21_REC_PATH = _X21_WORK / "000-s21-xphys-receipt.json"
_X21_IS_RERUN = bool(_x21_os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))

def _run_s21v2_xphys():
    t0 = _x21_time.time()
    sub_path = _X21_WORK / "submission.csv"
    orig_bytes = sub_path.read_bytes()
    orig_sha = _x21_hash.sha256(orig_bytes).hexdigest()
    rec = {{
        "version": "s21_v2_2x384_c1unan",
        "status": "init",
        "arm": bool(_X21_ARM),
        "is_rerun": bool(_X21_IS_RERUN),
        "expected_ckpts": dict(_X21_EXPECTED_SHAS),
        "weights": {{"fwd384_s2": _X21_WEIGHTS[0], "fwd384_s3": _X21_WEIGHTS[1]}},
        "r1_policy": {{
            "enabled_env": bool(_X21_R1_PROMOTE_ENV),
            "c1_tau": _X21_C1_TAU,
            "z_thr": _X21_Z_THR,
            "raw_gap": _X21_RAW_GAP,
            "min_raw": _X21_MIN_RAW,
            "max_prom_rank": _X21_MAX_PROM_RANK,
        }},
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
            if left_s < 420.0:
                rec["status"] = "skipped_time_guard"
                rec["submission_sha256"] = orig_sha
                _X21_REC_PATH.write_text(_x21_json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
                return

        bundle_cands = [
            _x21_Path(_x21_os.environ.get("S21_XPHYS_DIR", "/nonexistent")),
            _x21_Path("/kaggle/input/casmi26-s20-xphys"),
            _x21_Path("/kaggle/input/datasets/intoxicatinglips/casmi26-s20-xphys"),
        ]
        bundle_dir = next((p for p in bundle_cands if (p / _X21_EXPECTED_SHAS[0][0]).is_file()), None)
        if bundle_dir is None:
            hits = sorted(_x21_glob.glob("/kaggle/input/**/" + _X21_EXPECTED_SHAS[0][0], recursive=True))
            if hits:
                bundle_dir = _x21_Path(hits[0]).parent
        if bundle_dir is None:
            raise FileNotFoundError(f"Missing casmi26-s20-xphys bundle with {{_X21_EXPECTED_SHAS[0][0]}}")

        import types as _x21_types
        if str(bundle_dir) not in _x21_sys.path:
            _x21_sys.path.insert(0, str(bundle_dir))
        if "src" not in _x21_sys.modules:
            _pkg = _x21_types.ModuleType("src")
            _pkg.__path__ = [str(bundle_dir)]
            _x21_sys.modules["src"] = _pkg
        else:
            _cur_p = list(getattr(_x21_sys.modules["src"], "__path__", []))
            if str(bundle_dir) not in _cur_p:
                _x21_sys.modules["src"].__path__ = [str(bundle_dir)] + _cur_p

        from src.s20_xphys_scores import (
            load_s20_xphys_model,
            score_molecules_xphys_fwd_multi,
            same_formula_slot_rerank_c1_unanimous,
        )
        import torch as _x21_torch

        dev = "cuda" if _x21_torch.cuda.is_available() else "cpu"
        models = []
        loaded_shas = {{}}
        for fname, exp_sha in _X21_EXPECTED_SHAS:
            cp = bundle_dir / fname
            mdl, sha = load_s20_xphys_model(cp, device=dev, expected_sha256=exp_sha)
            models.append(mdl)
            loaded_shas[fname] = sha
        rec["bundle_dir"] = str(bundle_dir)
        rec["loaded_ckpts"] = loaded_shas

        sub_df = _x21_pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        assert list(sub_df.columns) == ["molecule_id", "smiles"] and sub_df["molecule_id"].is_unique

        # Load per-molecule Class-1 library_max from frozen_candidate_evidence.parquet;
        # fail-safe strictly to KEEP1=True if evidence/library_max is unavailable!
        libmax_map = {{}}
        ev_pq = _X21_WORK / "frozen_candidate_evidence.parquet"
        r1_promote_active = False
        if ev_pq.is_file():
            try:
                ev_df = _x21_pd.read_parquet(ev_pq, columns=["molecule_id", "library_max"])
                if "molecule_id" in ev_df.columns and "library_max" in ev_df.columns and len(ev_df) > 0:
                    lm_ser = ev_df.groupby("molecule_id")["library_max"].max().fillna(0.0)
                    libmax_map = {{str(k): float(v) for k, v in lm_ser.items()}}
                    r1_promote_active = bool(_X21_R1_PROMOTE_ENV)
            except Exception as _ev_exc:
                rec["evidence_warning"] = f"{{type(_ev_exc).__name__}}: {{_ev_exc}}"
        rec["r1_promote_active"] = bool(r1_promote_active)
        rec["evidence_mols_loaded"] = int(len(libmax_map))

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

        fwd_list, st = score_molecules_xphys_fwd_multi(
            spec_by_mid, score_cands, models, device=dev, max_specs_fwd=12,
        )
        del models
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
        n_c1_guarded = 0
        n_neg_scored = 0
        promoted_mids = []
        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = all_cands[m]
            if m not in score_cands or len(cs) < 3:
                new_smiles.append(";".join(cs))
                continue
            top25 = cs[:25]
            fms = [_fm(s) for s in top25]
            b_rank = [-_x21_math.log1p(i) for i in range(len(top25))]
            # Fail-safe default libmax=1.0 if molecule absent from evidence when promotion is active
            lm = libmax_map.get(m, 1.0 if r1_promote_active else 0.0)
            if lm >= _X21_C1_TAU:
                n_c1_guarded += 1
            re_ord, did_r1 = same_formula_slot_rerank_c1_unanimous(
                top25, b_rank, fms,
                [fwd_list[0].get(m, {{}}), fwd_list[1].get(m, {{}})],
                _X21_WEIGHTS,
                libmax=lm,
                c1_tau=_X21_C1_TAU,
                r1_promote=r1_promote_active,
                z_thr=_X21_Z_THR,
                raw_gap=_X21_RAW_GAP,
                min_raw=_X21_MIN_RAW,
                max_prom_rank=_X21_MAX_PROM_RANK,
                max_rank=25,
                min_covered=2,
            )
            re_top = [top25[j] for j in re_ord]
            assert sorted(re_top) == sorted(top25), f"Candidate set violated on {{m}}"
            if lm >= _X21_C1_TAU or not r1_promote_active:
                assert re_top[0] == top25[0], f"Class-1/KEEP1 Rank-1 guard violated on {{m}}"
            if re_top[0] != top25[0]:
                assert _fm(re_top[0]) == _fm(top25[0]) and _fm(top25[0]) != "", f"Cross-formula R1 swap forbidden on {{m}}"
                r1_changed += 1
                promoted_mids.append(m)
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
            assert sorted(la) == sorted(lb)

        tmp_p = _X21_WORK / "submission.s21.tmp.csv"
        out_df.to_csv(tmp_p, index=False)
        assert _x21_pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(out_df)
        tmp_p.replace(sub_path)

        out_sha = _x21_hash.sha256(sub_path.read_bytes()).hexdigest()
        rec.update({{
            "status": "applied",
            "n_models": int(st["n_models"]),
            "n_mols_scored": int(st["n_mols_scored"]),
            "n_neg_scored": int(n_neg_scored),
            "n_class1_guarded": int(n_c1_guarded),
            "n_reranked": int(n_reranked),
            "rank1_changed": int(r1_changed),
            "promoted_r1_mids_sample": promoted_mids[:15],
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

_run_s21v2_xphys()
'''


def stage_s21v2(
    ckpt_s2: Path,
    ckpt_s3: Path,
    w_s2: float,
    w_s3: float,
    c1_tau: float,
    z_thr: float,
    raw_gap: float,
    min_raw: float,
    max_prom_rank: int,
) -> dict:
    assert ckpt_s2.is_file(), f"Missing s2 checkpoint: {ckpt_s2}"
    assert ckpt_s3.is_file(), f"Missing s3 checkpoint: {ckpt_s3}"
    sha_s2 = hashlib.sha256(ckpt_s2.read_bytes()).hexdigest()
    sha_s3 = hashlib.sha256(ckpt_s3.read_bytes()).hexdigest()

    # 1. Stage updated private Zero-NIST dataset `datasets/casmi26-s20-xphys/` (preserving v1 ckpt too)
    DS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_s2, DS_DIR / "s20_xphys_fwd384_s2.pt")
    shutil.copy2(ckpt_s3, DS_DIR / "s20_xphys_fwd384_s3.pt")
    for fname in ("s20_xphys_physics.py", "s20_xphys_model.py", "s20_xphys_scores.py"):
        shutil.copy2(ROOT / "src" / fname, DS_DIR / fname)
    assert hashlib.sha256((DS_DIR / "s20_xphys_fwd384_s2.pt").read_bytes()).hexdigest() == sha_s2
    assert hashlib.sha256((DS_DIR / "s20_xphys_fwd384_s3.pt").read_bytes()).hexdigest() == sha_s3

    ds_meta = {
        "title": "CASMI26 S20 XPhys Net",
        "id": "intoxicatinglips/casmi26-s20-xphys",
        "licenses": [{"name": "MIT"}],
        "subtitle": "Zero-NIST 20-ch All-Polarity 2x384 Forward Physics Models",
    }
    (DS_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2) + "\n", encoding="utf-8")

    # 2. Stage S21 v2 notebook on top of S20a v1 (insert ONE cell before final proof cell!)
    raw_p = PARENT_NB.read_bytes()
    p_sha = hashlib.sha256(raw_p).hexdigest()
    nb = json.loads(raw_p.decode("utf-8"))
    assert len(nb["cells"]) == 39

    s21_src = build_s21v2_cell_source(
        sha_s2, sha_s3, w_s2, w_s3, c1_tau, z_thr, raw_gap, min_raw, max_prom_rank,
    )
    s21_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in s21_src.splitlines()],
    }
    nb["cells"].insert(38, s21_cell)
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

    manifest = {
        "version": "s21_v2_2x384_c1unan",
        "parent_nb": str(PARENT_NB),
        "parent_sha256": p_sha,
        "out_nb": str(OUT_NB),
        "out_nb_sha256": nb_sha,
        "ckpt_s2": str(ckpt_s2),
        "ckpt_s2_sha256": sha_s2,
        "ckpt_s3": str(ckpt_s3),
        "ckpt_s3_sha256": sha_s3,
        "weights": {"fwd384_s2": w_s2, "fwd384_s3": w_s3},
        "r1_policy": {
            "c1_tau": c1_tau,
            "z_thr": z_thr,
            "raw_gap": raw_gap,
            "min_raw": min_raw,
            "max_prom_rank": max_prom_rank,
        },
        "dataset_dir": str(DS_DIR),
        "n_datasets": len(meta["dataset_sources"]),
        "n_cells": len(nb["cells"]),
    }
    (OUT_DIR / "stage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_s2", default="experiments/s20-xphys-fwd384-s2/best_fwd_model.pt")
    ap.add_argument("--ckpt_s3", default="experiments/s20-xphys-fwd384-s3/best_fwd_model.pt")
    ap.add_argument("--w_s2", type=float, default=0.30)
    ap.add_argument("--w_s3", type=float, default=0.35)
    ap.add_argument("--c1_tau", type=float, default=0.825)
    ap.add_argument("--z_thr", type=float, default=1.50)
    ap.add_argument("--raw_gap", type=float, default=0.06)
    ap.add_argument("--min_raw", type=float, default=0.40)
    ap.add_argument("--max_prom_rank", type=int, default=10)
    args = ap.parse_args()
    m = stage_s21v2(
        ROOT / args.ckpt_s2, ROOT / args.ckpt_s3,
        args.w_s2, args.w_s3, args.c1_tau, args.z_thr, args.raw_gap, args.min_raw, args.max_prom_rank,
    )
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
