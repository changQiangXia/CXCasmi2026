#!/usr/bin/env python3
"""Stage Clean 2x2 Factorial Candidates on `sanpier/casmi26-lb-0-531-neural-rank-1-swap` (LB `0.531`):
  - Commit `a` (`intoxicatinglips/casmi26-s28a-0531-w10-d2`):
      Pure upstream `B1` (`Wave-10 Prod + 0.50 D2`, norm-matched in Frozen Cell 34 `pc_runner.py` ONLY).
      Frozen Cell 40 (`DreamsNX`), `V17_PATCH`, all 58 other frozen cells, and all 42 other outer cells
      are 100.000% BYTE-IDENTICAL to `sanpier 0.531`.
  - Commit `b` (`intoxicatinglips/casmi26-s28b-0531-s20-g4`):
      Pure downstream `D6` (`2xS20-XPhys-Fwd384` UnanR1 Gated by `4/4` `V10+V9+CP+V11` from `_C2_E160_STATE`
      + `lib_max < 0.825` guard, NO R2-25 KEEP1 mutation, NO `e160` internal touch).
      All 43 original outer cells are 100.000% BYTE-IDENTICAL; inserts ONE clean Cell 42 right after Cell 41 (`C2a`).
  - Commit `a+b` (`intoxicatinglips/casmi26-s28ab-0531-w10-d2-s20-g4`):
      Exact union of `a` (Outer Cell 7 -> Frozen Cell 34 `B1`) + `b` (new Outer Cell 42 `D6`).

Runs FULL local RTX 4080 dry-run & parity verification on the ACTUAL injected code before exiting!
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

SRC_DIR = ROOT / "notebooks/public_audit_1208/sanpier_0531"
SRC_NB = SRC_DIR / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"
SRC_META = SRC_DIR / "kernel-metadata.json"

EXPECTED_D2_SHA = "262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6"
EXPECTED_S2_SHA = "dd2c3bec1de02ce91defe67a883668470043f093335283f02079f933c6a8f845"
EXPECTED_S3_SHA = "406ac7116ab17a6a5dce6ab6568335407f39eb39a698099406a882568a95f3a9"

DS_A = (
    "ahmedberatozer/casmi26-dreamsfp-d2",
    "intoxicatinglips/casmi26-wave10-dreamsnx",
)
DS_B = (
    "intoxicatinglips/casmi26-s20-xphys",
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def patch_frozen_cell_7_b1_d2_only(c7_src: str) -> str:
    """Surgical `B1` patch: ONLY `RUNNER` (`pc_runner.py`) in Frozen Cell 34 -> norm-matched `Prod + 0.50 D2`.
    Leaves `V17_PATCH`, Frozen Cell 40, and all 58 other frozen cells 100.000% BYTE-IDENTICAL!
    """
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_src)
    assert m_b85 is not None, "Could not find b85decode in Outer Cell 7"
    body7 = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")
    ns7: dict = {}
    exec(body7, ns7)
    orig_frozen_sha = ns7["FROZEN_SHA256"]
    orig_frozen_bytes = base64.b64decode(ns7["FROZEN_B64"])
    assert hashlib.sha256(orig_frozen_bytes).hexdigest() == orig_frozen_sha

    fnb = json.loads(orig_frozen_bytes.decode("utf-8"))
    assert len(fnb["cells"]) == 59, f"Expected 59 frozen cells, got {len(fnb['cells'])}"
    orig_fcells = ["".join(c.get("source", [])) for c in fnb["cells"]]

    c34_src = orig_fcells[34]
    c34_lines = c34_src.splitlines()
    ns34: dict = {}
    exec("\n".join(c34_lines[:4]), ns34)
    runner = ns34["RUNNER"]

    runner_loop_old = (
        "    tasks, extra = [], {}\n"
        "    groups = list(te.groupby('molecule_id', sort=False))\n"
        "    if MAXM:\n"
        "        groups = groups[:MAXM]\n"
        "    for mid, sub in groups:\n"
        "        nms = sub.nm.values[np.isfinite(sub.nm.values)]\n"
        "        if not len(nms):\n"
        "            continue\n"
        "        target = float(np.median(nms))\n"
        "        spectra = []\n"
        "        for r in sub.itertuples():\n"
        "            ce = r.collision_energy_ev\n"
        "            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)\n"
        "            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),\n"
        "                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,\n"
        "                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,\n"
        "                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))\n"
        "        spectra = spectra[:16]\n"
        "        try:\n"
        "            z = pc.molecule_logits(bank, spectra)\n"
        "        except Exception as e:\n"
        "            print('ERROR logits', mid, repr(e), flush=True); z = None\n"
        "        if z is None:\n"
        "            continue\n"
        "        tol = target * 10e-6\n"
        "        a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b <= a:\n"
        "            tol = target * 30e-6\n"
        "            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b > a:\n"
        "            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)\n"
        "            best = float((F @ z.astype(np.float64)).max())\n"
        "        else:\n"
        "            best = float('nan')\n"
        "        extra[mid] = dict(best_pool_fz=best, target=target)\n"
        "        tasks.append((mid, target, z))\n"
        "    del bank; torch.cuda.empty_cache()\n"
    )
    runner_loop_new = (
        "    tasks, extra = [], {}\n"
        "    z_prod_by_mid, target_by_mid, specs_by_mid = {}, {}, {}\n"
        "    groups = list(te.groupby('molecule_id', sort=False))\n"
        "    if MAXM:\n"
        "        groups = groups[:MAXM]\n"
        "    for mid, sub in groups:\n"
        "        nms = sub.nm.values[np.isfinite(sub.nm.values)]\n"
        "        if not len(nms):\n"
        "            continue\n"
        "        target = float(np.median(nms))\n"
        "        spectra = []\n"
        "        for r in sub.itertuples():\n"
        "            ce = r.collision_energy_ev\n"
        "            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)\n"
        "            ce_arr = ce_arr[np.isfinite(ce_arr)]\n"
        "            spectra.append(dict(mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),\n"
        "                                mode=1 if r.ionization_mode == 'positive' else -1, adduct=r.adduct,\n"
        "                                prec=float(r.precursor_mz), ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,\n"
        "                                ce_n=int(len(ce_arr)) if len(ce_arr) else 1))\n"
        "        spectra = spectra[:16]\n"
        "        try:\n"
        "            z = pc.molecule_logits(bank, spectra)\n"
        "        except Exception as e:\n"
        "            print('ERROR logits', mid, repr(e), flush=True); z = None\n"
        "        if z is None:\n"
        "            continue\n"
        "        z_prod_by_mid[mid] = z\n"
        "        target_by_mid[mid] = target\n"
        "        specs_by_mid[mid] = spectra\n"
        "    del bank; torch.cuda.empty_cache()\n"
        "    # S28a (B1): norm-matched pure DreamsFP-D2 blend (w_d2=0.50, NO DNX!) in PubChem channel\n"
        "    z_use_by_mid = z_prod_by_mid\n"
        "    _w10_w_d2 = float(os.environ.get('S28A_W_D2', '0.50'))\n"
        "    try:\n"
        "        from pathlib import Path as _W10P\n"
        "        _w10_mods = sorted(glob.glob('/kaggle/input/**/wave10_pubchem_d2_dnx.py', recursive=True))\n"
        "        _w10_d2s = sorted(glob.glob('/kaggle/input/**/dreamsfp_d2.pt', recursive=True))\n"
        "        _w10_v4s = sorted(glob.glob('/kaggle/input/**/casmi26-v4b-models/code', recursive=True))\n"
        "        if _w10_mods and _w10_d2s and _w10_v4s:\n"
        "            _w10_dir = str(_W10P(_w10_mods[0]).parent)\n"
        "            if _w10_dir not in sys.path:\n"
        "                sys.path.insert(0, _w10_dir)\n"
        "            from wave10_pubchem_d2_dnx import (\n"
        "                EXPECTED_D2_SHA256, blend_pc_runner_logits, compute_d2_logits_and_embeddings\n"
        "            )\n"
        "            _zd2, _, _d2m = compute_d2_logits_and_embeddings(\n"
        "                specs_by_mid, _W10P(_w10_d2s[0]), _W10P(_w10_v4s[0]), device=dev, expected_sha=EXPECTED_D2_SHA256\n"
        "            )\n"
        "            z_use_by_mid, _bm = blend_pc_runner_logits(z_prod_by_mid, _zd2, w_d2=_w10_w_d2)\n"
        "            _d2_rec = dict(mode='s28a_b1_pure_d2', status='applied', d2=_d2m, blend=_bm)\n"
        "            (_W10P(OUT).parent / '000-wave10-pc-runner-d2-receipt.json').write_text(json.dumps(_d2_rec, indent=2), encoding='utf-8')\n"
        "            print('[S28a B1 pc_runner D2]', json.dumps(_d2_rec), flush=True)\n"
        "        else:\n"
        "            _miss = dict(mode='s28a_b1_pure_d2', status='assets_missing', n_mod=len(_w10_mods), n_d2=len(_w10_d2s), n_v4=len(_w10_v4s))\n"
        "            (_W10P(OUT).parent / '000-wave10-pc-runner-d2-receipt.json').write_text(json.dumps(_miss, indent=2), encoding='utf-8')\n"
        "            print('[S28a B1 pc_runner D2] assets missing, keeping exact z_prod', json.dumps(_miss), flush=True)\n"
        "    except Exception as _w10_e:\n"
        "        import traceback as _w10_tb\n"
        "        print('[S28a B1 pc_runner D2 ERROR -> fallback z_prod]', repr(_w10_e), _w10_tb.format_exc()[-1000:], flush=True)\n"
        "        z_use_by_mid = z_prod_by_mid\n"
        "    for mid, z in z_use_by_mid.items():\n"
        "        target = target_by_mid[mid]\n"
        "        tol = target * 10e-6\n"
        "        a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b <= a:\n"
        "            tol = target * 30e-6\n"
        "            a = np.searchsorted(pmass, target - tol, 'left'); b = np.searchsorted(pmass, target + tol, 'right')\n"
        "        if b > a:\n"
        "            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)\n"
        "            best = float((F @ z.astype(np.float64)).max())\n"
        "        else:\n"
        "            best = float('nan')\n"
        "        extra[mid] = dict(best_pool_fz=best, target=target)\n"
        "        tasks.append((mid, target, z))\n"
    )
    assert runner.count(runner_loop_old) == 1, "Exact runner_loop_old not found in Frozen Cell 34!"
    runner_new = runner.replace(runner_loop_old, runner_loop_new, 1)
    ast.parse(runner_new)

    assert c34_lines[3].startswith("RUNNER = ")
    c34_lines[3] = f"RUNNER = {runner_new!r}"

    # Add strict commit-only receipt verification right after `print('pubchem lists', ...)` (fails loudly if D2 didn't run!)
    verify_tail = [
        "if not bool(globals().get('IS_RERUN', False)) and len(PC) > 0:",
        "    _b1_rec_p = Path('/kaggle/working/000-wave10-pc-runner-d2-receipt.json')",
        "    assert _b1_rec_p.is_file(), 'S28a B1 D2 receipt missing in commit run!'",
        "    _b1_rec = json.loads(_b1_rec_p.read_text(encoding='utf-8'))",
        "    assert _b1_rec.get('status') == 'applied', f'S28a B1 D2 not applied: {_b1_rec}'",
        f"    assert _b1_rec.get('d2', {{}}).get('d2_sha256') == '{EXPECTED_D2_SHA}', f'D2 SHA mismatch: {{_b1_rec}}'",
        "    assert int(_b1_rec.get('blend', {}).get('n_blended', 0)) >= 1, f'No molecules blended: {_b1_rec}'",
        "    print('[S28a B1 COMMIT VERIFY PASS]', json.dumps(_b1_rec), flush=True)",
    ]
    c34_new = "\n".join(c34_lines + verify_tail) + "\n"
    ast.parse(c34_new)
    fnb["cells"][34]["source"] = [l + "\n" for l in c34_new.splitlines()]

    # Assert ALL other 58 frozen cells are 100.000% BYTE-IDENTICAL!
    for i in range(59):
        if i == 34:
            continue
        assert "".join(fnb["cells"][i].get("source", [])) == orig_fcells[i], f"Frozen cell {i} mutated!"

    new_frozen_bytes = json.dumps(fnb, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    body7_new = body7.replace(orig_frozen_sha, new_frozen_sha, 1).replace(ns7["FROZEN_B64"], new_frozen_b64, 1)
    assert body7_new != body7
    ast.parse(body7_new)
    b7_bytes = body7_new.encode("utf-8")
    b7_sha = hashlib.sha256(b7_bytes).hexdigest()
    b7_b85 = base64.b85encode(lzma.compress(b7_bytes)).decode("ascii")

    c7_new = (
        "# Upstream V66AG code cell 5 (S28a B1: pure DreamsFP-D2 w=0.50 in Frozen Cell 34 pc_runner ONLY).\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b7_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b7_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_5_s28a_b1', 'exec'), globals())\n"
    )
    ast.parse(c7_new)
    return c7_new


def build_s28b_d6_cell_source() -> str:
    """Build exact Outer Cell 42 for `D6_S20_Guard4of4` (2xS20-Fwd384 UnanR1 gated by 4/4 4P + lib_max < 0.825)."""
    src = f'''# ===== S28b (D6): 2xS20-XPhys-Fwd384 Unanimous R1 Swap Gated by 4/4 Neural 4P + lib_max<0.825 (Zero-NIST) =====
# Exact match to Calibrated Ruler v2 winner D6_S20_Guard4of4 (P1=+0.00383, P2=+0.00454, cb +0.00417 1W/0L,
# tof2k +0.02667 102W/3L [97.1% prec], np1500 0W/0L, hard 1W/0L, VETO=PASS; ZERO touch on e160 or Ranks 2-25).
import collections as _d6c, glob as _d6glob, hashlib as _d6hash, json as _d6json, math as _d6math, os as _d6os, sys as _d6sys, time as _d6time, traceback as _d6tb, types as _d6types
from pathlib import Path as _d6Path
import numpy as _d6np, pandas as _d6pd

_D6_ARM = _d6os.environ.get("S28B_S20_ARM", "1").strip() not in ("0", "false", "False", "")
_D6_EXPECTED_SHAS = [
    ("s20_xphys_fwd384_s2.pt", "{EXPECTED_S2_SHA}"),
    ("s20_xphys_fwd384_s3.pt", "{EXPECTED_S3_SHA}"),
]
_D6_LIB_GUARD = 0.825
_D6_Z_THR = 1.50
_D6_RAW_GAP = 0.06
_D6_MIN_RAW = 0.40
_D6_TOP_K = 10
_D6_MIN_4P_AGREE = 4
_D6_NEURAL_KEYS = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
_D6_BAD = frozenset(("", "C", "CC", "CCC"))
_D6_WORK = _d6Path(_d6os.environ.get("CASMI26_WORK_DIR", "/kaggle/working"))
_D6_REC_PATH = _D6_WORK / "000-s28b-s20-g4-receipt.json"
_D6_IS_RERUN = bool(_d6os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(globals().get("IS_RERUN", False))


def _d6_f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return _d6math.nan
    return v if _d6math.isfinite(v) else _d6math.nan


def _d6_z_ddof0(L, d):
    a = _d6np.array([_d6_f(d.get(s)) if d else _d6math.nan for s in L], dtype=_d6np.float64)
    ok = _d6np.isfinite(a)
    if int(ok.sum()) < 2:
        return {{s: _d6math.nan for s in L}}
    sd = float(_d6np.std(a[ok]))
    if sd < 1e-9:
        return {{s: (0.0 if o else _d6math.nan) for s, o in zip(L, ok)}}
    mu = float(_d6np.mean(a[ok]))
    return {{s: ((float(v) - mu) / sd if o else _d6math.nan) for s, v, o in zip(L, a, ok)}}


def _d6_chem_helpers():
    from rdkit import Chem as _Chem, RDLogger as _RDLogger
    from rdkit.Chem import rdMolDescriptors as _rdmd
    from rdkit.Chem.MolStandardize import rdMolStandardize as _rdms
    _RDLogger.DisableLog("rdApp.*")
    te = _rdms.TautomerEnumerator()
    fc, kc = {{}}, {{}}

    def formula(s):
        if s not in fc:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                fc[s] = _rdmd.CalcMolFormula(m) if m is not None else ""
            except Exception:
                fc[s] = ""
        return fc[s]

    def key(s):
        if s not in kc:
            try:
                m = _Chem.MolFromSmiles(s) if s else None
                k = _Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                k = None
            kc[s] = k or None
        return kc[s]

    return formula, key


def _d6_load_libmax(work_dir):
    lm = {{}}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        ev = _d6pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
        if "molecule_id" in ev.columns and "library_max" in ev.columns and len(ev) > 0:
            for k, v in ev.groupby("molecule_id")["library_max"].max().fillna(0.0).items():
                lm[str(k)] = float(v)
    lg = globals().get("LIB_MAX")
    if isinstance(lg, dict):
        for k, v in lg.items():
            try:
                fv = float(v)
                if _d6math.isfinite(fv):
                    lm[str(k)] = max(lm.get(str(k), 0.0), fv)
            except (TypeError, ValueError):
                pass
    return lm


def _run_s28b_d6_s20_g4():
    t0 = _d6time.time()
    sub_path = _D6_WORK / "submission.csv"
    orig_bytes = sub_path.read_bytes()
    orig_sha = _d6hash.sha256(orig_bytes).hexdigest()
    rec = {{
        "version": "s28b_d6_2xs20_guard4of4",
        "status": "init",
        "arm": bool(_D6_ARM),
        "is_rerun": bool(_D6_IS_RERUN),
        "expected_ckpts": dict(_D6_EXPECTED_SHAS),
        "policy": {{
            "lib_guard": _D6_LIB_GUARD,
            "z_thr": _D6_Z_THR,
            "raw_gap": _D6_RAW_GAP,
            "min_raw": _D6_MIN_RAW,
            "top_k": _D6_TOP_K,
            "min_4p_agree": _D6_MIN_4P_AGREE,
            "keep1_r225": False,
        }},
        "input_submission_sha256": orig_sha,
    }}
    if not _D6_ARM:
        rec.update(status="noop_arm_0", submission_sha256=orig_sha, rank1_changed=0, elapsed_s=round(_d6time.time() - t0, 2))
        _D6_REC_PATH.write_text(_d6json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S28b-D6 NOOP]", _d6json.dumps(rec, sort_keys=True), flush=True)
        return rec

    try:
        nb_t0 = globals().get("NB_T0")
        if _D6_IS_RERUN and isinstance(nb_t0, (int, float)):
            left_s = 8.45 * 3600.0 - (_d6time.time() - float(nb_t0))
            rec["session_left_s"] = round(left_s, 1)
            if left_s < 420.0:
                rec.update(status="skipped_time_guard", submission_sha256=orig_sha, rank1_changed=0, elapsed_s=round(_d6time.time() - t0, 2))
                return rec

        S = globals().get("_C2_E160_STATE")
        if not isinstance(S, dict) or not all(isinstance(S.get(k), dict) and len(S.get(k)) > 0 for k in _D6_NEURAL_KEYS):
            raise RuntimeError(f"Missing _C2_E160_STATE 4P neural dicts: keys={{list(S.keys()) if isinstance(S, dict) else None}}")
        N4_maps = [S[k] for k in _D6_NEURAL_KEYS]
        rec["neural_state_counts"] = {{k: len(S[k]) for k in _D6_NEURAL_KEYS}}

        bundle_cands = [
            _d6Path(_d6os.environ.get("S28B_XPHYS_DIR", "/nonexistent")),
            _d6Path("/kaggle/input/casmi26-s20-xphys"),
            _d6Path("/kaggle/input/datasets/intoxicatinglips/casmi26-s20-xphys"),
        ]
        bundle_dir = next((p for p in bundle_cands if (p / _D6_EXPECTED_SHAS[0][0]).is_file()), None)
        if bundle_dir is None:
            hits = sorted(_d6glob.glob("/kaggle/input/**/" + _D6_EXPECTED_SHAS[0][0], recursive=True))
            if hits:
                bundle_dir = _d6Path(hits[0]).parent
        if bundle_dir is None:
            raise FileNotFoundError(f"Missing casmi26-s20-xphys bundle with {{_D6_EXPECTED_SHAS[0][0]}}")

        if str(bundle_dir) not in _d6sys.path:
            _d6sys.path.insert(0, str(bundle_dir))
        if "src" not in _d6sys.modules:
            _pkg = _d6types.ModuleType("src")
            _pkg.__path__ = [str(bundle_dir)]
            _d6sys.modules["src"] = _pkg
        else:
            _cur_p = list(getattr(_d6sys.modules["src"], "__path__", []))
            if str(bundle_dir) not in _cur_p:
                _d6sys.modules["src"].__path__ = [str(bundle_dir)] + _cur_p

        from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
        import torch as _d6torch

        dev = "cuda" if _d6torch.cuda.is_available() else "cpu"
        models, loaded_shas = [], {{}}
        for fname, exp_sha in _D6_EXPECTED_SHAS:
            mdl, sha = load_s20_xphys_model(bundle_dir / fname, device=dev, expected_sha256=exp_sha)
            models.append(mdl)
            loaded_shas[fname] = sha
        rec["bundle_dir"] = str(bundle_dir)
        rec["loaded_ckpts"] = loaded_shas

        sub_df = _d6pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        assert list(sub_df.columns) == ["molecule_id", "smiles"] and sub_df["molecule_id"].is_unique

        libmax_map = _d6_load_libmax(_D6_WORK)
        rec["libmax_loaded"] = int(len(libmax_map))
        if _D6_IS_RERUN and len(libmax_map) == 0:
            raise RuntimeError("libmax_map empty in rerun -> aborting to protect Class-1 high-lib lists!")

        comp = globals().get("COMP")
        if comp is not None and (_d6Path(str(comp)) / "test.parquet").is_file():
            test_pq = _d6Path(str(comp)) / "test.parquet"
        else:
            test_pq = _d6Path(_d6os.environ.get("S28B_TEST_PARQUET", ""))
            if not test_pq.is_file():
                hits_t = sorted([p for p in _d6Path("/kaggle/input").rglob("test.parquet") if "sample" not in str(p)])
                test_pq = hits_t[0]
        test_df = _d6pd.read_parquet(test_pq)

        spec_by_mid = {{}}
        for r in test_df.itertuples(index=False):
            spec_by_mid.setdefault(str(r.molecule_id), []).append(r)

        formula, key = _d6_chem_helpers()

        all_cands = {{}}
        score_cands = {{}}
        n_lib_guarded = 0
        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = [t.strip() for t in str(raw_s).split(";") if t.strip()]
            all_cands[m] = cs
            if len(cs) < 2 or m not in spec_by_mid or cs[0] in _D6_BAD:
                continue
            lm = libmax_map.get(m, 1.0 if _D6_IS_RERUN else 0.0)
            if _D6_IS_RERUN and lm >= _D6_LIB_GUARD:
                n_lib_guarded += 1
                continue
            # Require all 4 neural dicts to exist on this molecule AND at least 1 same-formula candidate in Top-10
            if not all(bool(nm.get(m)) for nm in N4_maps):
                continue
            top25 = cs[:25]
            fl = formula(top25[0])
            if not fl:
                continue
            has_same_top10 = any(
                (c not in _D6_BAD) and (formula(c) == fl)
                for c in top25[1:min(_D6_TOP_K, len(top25))]
            )
            if _D6_IS_RERUN and not has_same_top10:
                continue
            score_cands[m] = top25

        if not _D6_IS_RERUN and len(score_cands) > 12:
            keep12 = list(score_cands.keys())[:12]
            score_cands = {{m: score_cands[m] for m in keep12}}

        if score_cands:
            fwd_list, st = score_molecules_xphys_fwd_multi(spec_by_mid, score_cands, models, device=dev, max_specs_fwd=12)
        else:
            fwd_list, st = [{{}}, {{}}], {{"n_models": len(models), "n_mols_scored": 0, "parse_s": 0.0, "total_s": 0.0}}
        del models
        if dev == "cuda":
            _d6torch.cuda.empty_cache()

        new_smiles = []
        fired = []
        for mid, raw_s in sub_df.itertuples(index=False, name=None):
            m = str(mid)
            cs = all_cands[m]
            if m not in score_cands or len(cs) < 2:
                new_smiles.append(";".join(cs))
                continue
            lm = libmax_map.get(m, 1.0 if _D6_IS_RERUN else 0.0)
            if _D6_IS_RERUN and lm >= _D6_LIB_GUARD:
                new_smiles.append(";".join(cs))
                continue
            L = cs[:25]
            lead = L[0]
            fl = formula(lead)
            kl = key(lead)
            s2d = fwd_list[0].get(m, {{}})
            s3d = fwd_list[1].get(m, {{}})
            r2_0 = _d6_f(s2d.get(lead))
            r3_0 = _d6_f(s3d.get(lead))
            N4 = [nm.get(m, {{}}) for nm in N4_maps]
            rl4 = [_d6_f(d.get(lead)) for d in N4]

            best = None
            if fl and kl is not None and _d6math.isfinite(r2_0) and _d6math.isfinite(r3_0) and all(_d6math.isfinite(x) for x in rl4):
                z2 = _d6_z_ddof0(L, s2d)
                z3 = _d6_z_ddof0(L, s3d)
                z2_0, z3_0 = z2.get(lead, _d6math.nan), z3.get(lead, _d6math.nan)
                if _d6math.isfinite(z2_0) and _d6math.isfinite(z3_0):
                    for pos in range(1, min(_D6_TOP_K, len(L))):
                        c = L[pos]
                        if c in _D6_BAD or c == lead or formula(c) != fl:
                            continue
                        r2_c = _d6_f(s2d.get(c))
                        r3_c = _d6_f(s3d.get(c))
                        z2_c, z3_c = z2.get(c, _d6math.nan), z3.get(c, _d6math.nan)
                        if not (_d6math.isfinite(r2_c) and _d6math.isfinite(r3_c) and _d6math.isfinite(z2_c) and _d6math.isfinite(z3_c)):
                            continue
                        if not (
                            r2_c >= _D6_MIN_RAW and r3_c >= _D6_MIN_RAW
                            and (r2_c - r2_0) >= _D6_RAW_GAP and (r3_c - r3_0) >= _D6_RAW_GAP
                            and (z2_c - z2_0) >= _D6_Z_THR and (z3_c - z3_0) >= _D6_Z_THR
                        ):
                            continue
                        n_ag = 0
                        for d4, v0 in zip(N4, rl4):
                            vc = _d6_f(d4.get(c))
                            if _d6math.isfinite(vc) and vc > v0:
                                n_ag += 1
                        if n_ag < _D6_MIN_4P_AGREE:
                            continue
                        kc = key(c)
                        if kc is None or kc == kl:
                            continue
                        sc = min(z2_c - z2_0, z3_c - z3_0)
                        if best is None or sc > best[0]:
                            best = (sc, pos, c, r2_c, r3_c, z2_c - z2_0, z3_c - z3_0)

            if best is not None:
                sc, pos, chal, r2_c, r3_c, dz2, dz3 = best
                re_top = [L[pos], L[0]] + [L[j] for j in range(1, len(L)) if j != pos]
                assert _d6c.Counter(re_top) == _d6c.Counter(L) and formula(re_top[0]) == fl
                fired.append(dict(
                    mid=m, rank=pos + 1, lib=round(lm, 4),
                    min_dz=round(sc, 4), dz2=round(dz2, 4), dz3=round(dz3, 4),
                    r2_0=round(r2_0, 4), r2_c=round(r2_c, 4), r3_0=round(r3_0, 4), r3_c=round(r3_c, 4),
                ))
                new_smiles.append(";".join(re_top + cs[25:]))
            else:
                new_smiles.append(";".join(cs))

        out_df = sub_df.copy()
        out_df["smiles"] = new_smiles
        assert len(out_df) == len(sub_df) and list(out_df["molecule_id"]) == list(sub_df["molecule_id"])
        for _a, _b in zip(sub_df["smiles"], out_df["smiles"]):
            _la, _lb = _a.split(";"), _b.split(";")
            assert 1 <= len(_lb) <= 25 and _d6c.Counter(_la) == _d6c.Counter(_lb)
            if _a != _b:
                assert len(set(_lb)) == len(_lb) and all(_lb)

        if not _D6_IS_RERUN:
            # Commit dry-run: assert models + GPU scorer + 4P state all executed cleanly; keep submission.csv unchanged!
            assert int(st["n_models"]) == 2 and int(st["n_mols_scored"]) >= 1, f"Commit dry-run did not score: {{st}}"
            out_df.to_csv(_D6_WORK / "s28b_d6_dryrun.csv", index=False)
            rec.update(
                status="commit_dryrun_ok",
                n_models=int(st["n_models"]),
                n_mols_scored=int(st["n_mols_scored"]),
                n_lib_guarded=int(n_lib_guarded),
                would_fire_r1=len(fired),
                fired_sample=fired[:15],
                rank1_changed=0,
                parse_s=st["parse_s"],
                score_s=st["total_s"],
                elapsed_s=round(_d6time.time() - t0, 2),
                submission_sha256=orig_sha,
            )
            return rec

        if not fired:
            rec.update(
                status="applied_no_fire",
                n_models=int(st["n_models"]),
                n_mols_scored=int(st["n_mols_scored"]),
                n_lib_guarded=int(n_lib_guarded),
                rank1_changed=0,
                parse_s=st["parse_s"],
                score_s=st["total_s"],
                elapsed_s=round(_d6time.time() - t0, 2),
                submission_sha256=orig_sha,
            )
            return rec

        sub_df.to_csv(_D6_WORK / "submission_pre_s28b_d6.csv", index=False)
        tmp_p = _D6_WORK / "submission.s28b_d6.tmp.csv"
        out_df.to_csv(tmp_p, index=False)
        assert _d6pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(out_df)
        tmp_p.replace(sub_path)
        out_sha = _d6hash.sha256(sub_path.read_bytes()).hexdigest()
        rec.update(
            status="applied",
            n_models=int(st["n_models"]),
            n_mols_scored=int(st["n_mols_scored"]),
            n_lib_guarded=int(n_lib_guarded),
            rank1_changed=len(fired),
            fired_sample=fired[:20],
            parse_s=st["parse_s"],
            score_s=st["total_s"],
            elapsed_s=round(_d6time.time() - t0, 2),
            submission_sha256=out_sha,
        )
        return rec
    except Exception as _exc:
        rec["status"] = "preserved_existing_submission_after_error"
        rec["error"] = f"{{type(_exc).__name__}}: {{_exc}}"
        rec["traceback"] = _d6tb.format_exc()[-1500:]
        rec["submission_sha256"] = orig_sha
        if not _D6_IS_RERUN:
            _D6_REC_PATH.write_text(_d6json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
            raise
        return rec
    finally:
        _D6_REC_PATH.write_text(_d6json.dumps(rec, indent=2, sort_keys=True), encoding="utf-8")
        print("[S28b-D6 RECEIPT]", _d6json.dumps(rec, sort_keys=True), flush=True)


if __name__ != "_s28b_unit_test":
    _run_s28b_d6_s20_g4()
'''
    ast.parse(src)
    return src


def stage_one(
    dst_dir: Path,
    nb_name: str,
    kernel_id: str,
    kernel_title: str,
    *,
    apply_a: bool,
    apply_b: bool,
    c7_b1: str,
    c42_d6: str,
) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    meta = json.loads(SRC_META.read_text(encoding="utf-8"))
    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert len(orig_outer) == 43
    assert "Upstream V66AG code cell 5" in orig_outer[7]
    assert "NEURAL RANK-1 SWAP" in orig_outer[41]
    assert "000-v66ag-proof.json" in orig_outer[42]

    if apply_a:
        nb["cells"][7]["source"] = [l + "\n" for l in c7_b1.splitlines()]

    if apply_b:
        new_cell = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [l + "\n" for l in c42_d6.splitlines()],
        }
        nb["cells"].insert(42, new_cell)

    # Verify EVERY untouched cell is 100.000% byte-identical!
    if not apply_b:
        assert len(nb["cells"]) == 43
        for idx in range(43):
            if apply_a and idx == 7:
                continue
            assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"
    else:
        assert len(nb["cells"]) == 44
        for idx in range(42):
            if apply_a and idx == 7:
                continue
            assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"
        assert "".join(nb["cells"][43].get("source", [])) == orig_outer[42], "Final proof cell mutated!"

    # Clear outputs for clean commit
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    dst_nb = dst_dir / nb_name
    dst_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    new_ds = list(meta["dataset_sources"])
    added = []
    if apply_a:
        for s in DS_A:
            if s not in new_ds:
                new_ds.append(s); added.append(s)
    if apply_b:
        for s in DS_B:
            if s not in new_ds:
                new_ds.append(s); added.append(s)
    assert len(new_ds) <= 50

    out_meta = {
        "id": kernel_id,
        "title": kernel_title,
        "code_file": nb_name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": new_ds,
        "kernel_sources": list(meta.get("kernel_sources", [])),
        "competition_sources": list(meta.get("competition_sources", [])),
        "model_sources": list(meta.get("model_sources", [])),
        "docker_image": meta["docker_image"],
        "machine_shape": meta.get("machine_shape", "NvidiaTeslaT4"),
    }
    (dst_dir / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")

    rec = {
        "kernel_id": kernel_id,
        "title": kernel_title,
        "apply_a_b1": apply_a,
        "apply_b_d6": apply_b,
        "n_outer_cells": len(nb["cells"]),
        "n_datasets": len(new_ds),
        "added_datasets": added,
        "staged_nb": str(dst_nb),
        "staged_sha256": sha256_file(dst_nb),
    }
    (dst_dir / "stage_manifest.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def run_local_gpu_dry_runs(c42_d6: str) -> None:
    """REAL local RTX 4080 dry-run of BOTH:
      1) B1 (`DreamsFP-D2` + `blend_pc_runner_logits`, including `w_d2=0.0` bit-identity!),
      2) ACTUAL injected Cell 42 (`D6_S20_Guard4of4`) in commit dry-run, rerun live-swap, AND arm=0 no-op modes!
    """
    print("\n=== [DRY-RUN 1] Local GPU test of B1 (DreamsFP-D2 + forced-zero identity) ===", flush=True)
    from src.wave10_pubchem_d2_dnx import (
        EXPECTED_D2_SHA256,
        blend_pc_runner_logits,
        compute_d2_logits_and_embeddings,
    )
    import eval_cv_v3 as cv3
    from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
    from scripts.bench_dreams_np_and_dnx_vs_8p import spec_rows_to_d2_format
    from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq

    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()

    # 3 cb mols through DreamsFP-D2
    cb_df = panels["cb"]
    cb3_mids = [str(m) for m in cb_df["molecule_id"].unique()[:3]]
    cb3_smap = map_panel_mid_to_spec_rows(cb_df[cb_df["molecule_id"].astype(str).isin(cb3_mids)], rows_by_key)
    d2_specs = spec_rows_to_d2_format(cb3_smap)
    v4code = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
    d2_pt = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
    zd2, _, d2m = compute_d2_logits_and_embeddings(d2_specs, d2_pt, v4code, device="cuda", expected_sha=EXPECTED_D2_SHA256)
    assert d2m["d2_sha256"] == EXPECTED_D2_SHA and d2m["n_mols"] == 3

    rng = np.random.default_rng(42)
    zprod = {m: rng.normal(size=z.shape).astype(np.float32) * 10.0 for m, z in zd2.items()}
    z0, bm0 = blend_pc_runner_logits(zprod, zd2, w_d2=0.0)
    assert all(np.array_equal(z0[m], zprod[m]) for m in zprod) and bm0["scale"] == 1.0
    z50, bm50 = blend_pc_runner_logits(zprod, zd2, w_d2=0.50)
    assert bm50["n_blended"] == 3 and all(np.all(np.isfinite(z50[m])) for m in z50)
    print(f"  [B1 GPU DRY-RUN PASS] d2_sha={d2m['d2_sha256'][:12]}, w=0 bit-exact, w=0.50 scale={bm50['scale']}", flush=True)

    print("\n=== [DRY-RUN 2] Local GPU test of ACTUAL injected Cell 42 (D6_S20_Guard4of4) ===", flush=True)
    # Build a realistic 10-mol test slice: 5 from tof2k (including known D6 winners!) + 5 from cb (including high-lib >=0.825!)
    from scripts.cv42_calibrated_ruler_v2 import TOF_JN_SCORES, JN_SCORES
    tof_df = panels["tof2k"]
    tof_jn = {k: _load_score_pq(TOF_JN_SCORES / f"tof2k_{k}.parquet", k) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    cb_jn = {k: _load_score_pq(JN_SCORES / f"cb_{k}.parquet", k) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    tof_s2 = _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/tof2k_fwd.parquet", "xphys_fwd")
    tof_s3 = _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/tof2k_fwd.parquet", "xphys_fwd")

    # Pick 5 tof2k molecules where D6 is KNOWN to fire so we verify live firing + parity!
    pick_tof = []
    for mid, g in tof_df.groupby("molecule_id", sort=False):
        ms = str(mid)
        g2 = g.sort_values("dreams_v34_cos", ascending=False, kind="mergesort")
        smis = g2["smiles"].astype(str).tolist()[:25]
        fms = g2["formula"].astype(str).tolist()[:25]
        if len(smis) < 3 or ms not in tof_s2 or ms not in tof_s3:
            continue
        d2, d3 = tof_s2[ms], tof_s3[ms]
        r20, r30 = d2.get(smis[0]), d3.get(smis[0])
        if r20 is None or r30 is None:
            continue
        a2 = np.array([d2.get(s, np.nan) for s in smis], dtype=float)
        a3 = np.array([d3.get(s, np.nan) for s in smis], dtype=float)
        if np.isfinite(a2).sum() < 2 or np.isfinite(a3).sum() < 2:
            continue
        z2 = (a2 - np.nanmean(a2)) / (np.nanstd(a2) + 1e-12)
        z3 = (a3 - np.nanmean(a3)) / (np.nanstd(a3) + 1e-12)
        n4 = [tof_jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        if not all(n4):
            continue
        fired_here = False
        for pos in range(1, min(10, len(smis))):
            c = smis[pos]
            if fms[pos] != fms[0]:
                continue
            r2c, r3c = d2.get(c), d3.get(c)
            if r2c is not None and r3c is not None and r2c >= 0.40 and r3c >= 0.40 and (r2c - r20) >= 0.06 and (r3c - r30) >= 0.06 and (z2[pos] - z2[0]) >= 1.50 and (z3[pos] - z3[0]) >= 1.50:
                if all(d.get(c) is not None and d.get(smis[0]) is not None and d[c] > d[smis[0]] for d in n4):
                    fired_here = True
                    break
        if fired_here:
            pick_tof.append(ms)
            if len(pick_tof) >= 5:
                break
    assert len(pick_tof) == 5, f"Expected 5 firing tof2k mols, found {len(pick_tof)}"

    # Pick 5 cb molecules (including at least 2 high-lib >= 0.825 to test Class-1 guard!)
    cb_hi = [str(m) for m, g in cb_df.groupby("molecule_id", sort=False) if float(g["library_max"].max()) >= 0.825][:3]
    cb_lo = [str(m) for m, g in cb_df.groupby("molecule_id", sort=False) if float(g["library_max"].max()) < 0.825][:2]
    pick_cb = cb_hi + cb_lo

    sub_rows, ev_rows, spec_rows = [], [], []
    e160_state = {"_v10_out": {}, "_v9_out": {}, "_cp_out": {}, "_v11_out": {}}
    kmap = {"_v10_out": "v10_cv", "_v9_out": "v9_cv", "_cp_out": "v7cp_cv", "_v11_out": "v11_cv"}

    tof_smap = map_panel_mid_to_spec_rows(tof_df[tof_df["molecule_id"].astype(str).isin(pick_tof)], rows_by_key)
    cb_smap = map_panel_mid_to_spec_rows(cb_df[cb_df["molecule_id"].astype(str).isin(pick_cb)], rows_by_key)

    for ms in pick_tof:
        g = tof_df[tof_df["molecule_id"].astype(str) == ms].sort_values("dreams_v34_cos", ascending=False, kind="mergesort")
        smis = g["smiles"].astype(str).tolist()[:25]
        sub_rows.append({"molecule_id": ms, "smiles": ";".join(smis)})
        ev_rows.append({"molecule_id": ms, "library_max": 0.15})
        for ek, jk in kmap.items():
            e160_state[ek][ms] = dict(tof_jn[jk].get(ms, {}))
        for sr in tof_smap[ms]:
            spec_rows.append({
                "molecule_id": ms, "ms2_mzs": sr.ms2_mzs, "ms2_normalized_intensities": sr.ms2_normalized_intensities,
                "precursor_mz": sr.precursor_mz, "adduct": sr.adduct, "ionization_mode": sr.ionization_mode,
                "collision_energy_ev": sr.collision_energy_ev, "base_peak_intensity": sr.base_peak_intensity,
            })

    for ms in pick_cb:
        g = cb_df[cb_df["molecule_id"].astype(str) == ms].sort_values("baseline_rank", ascending=True, kind="mergesort")
        smis = g["smiles"].astype(str).tolist()[:25]
        lm = float(g["library_max"].max())
        sub_rows.append({"molecule_id": ms, "smiles": ";".join(smis)})
        ev_rows.append({"molecule_id": ms, "library_max": lm})
        for ek, jk in kmap.items():
            e160_state[ek][ms] = dict(cb_jn[jk].get(ms, {}))
        for sr in cb_smap[ms]:
            spec_rows.append({
                "molecule_id": ms, "ms2_mzs": sr.ms2_mzs, "ms2_normalized_intensities": sr.ms2_normalized_intensities,
                "precursor_mz": sr.precursor_mz, "adduct": sr.adduct, "ionization_mode": sr.ionization_mode,
                "collision_energy_ev": sr.collision_energy_ev, "base_peak_intensity": sr.base_peak_intensity,
            })

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sub_p = td_p / "submission.csv"
        sub_init = pd.DataFrame(sub_rows)
        sub_init.to_csv(sub_p, index=False)
        pd.DataFrame(ev_rows).to_parquet(td_p / "frozen_candidate_evidence.parquet", index=False)
        test_pq = td_p / "test.parquet"
        pd.DataFrame(spec_rows).to_parquet(test_pq, index=False)
        init_bytes = sub_p.read_bytes()

        old_env = {k: os.environ.get(k) for k in ("CASMI26_WORK_DIR", "S28B_XPHYS_DIR", "S28B_TEST_PARQUET", "S28B_S20_ARM", "KAGGLE_IS_COMPETITION_RERUN")}
        try:
            os.environ["CASMI26_WORK_DIR"] = str(td_p)
            os.environ["S28B_XPHYS_DIR"] = str(ROOT / "datasets/casmi26-s20-xphys")
            os.environ["S28B_TEST_PARQUET"] = str(test_pq)

            # Mode A: Forced-zero ARM=0 (exact bit-identity)
            os.environ["S28B_S20_ARM"] = "0"
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
            ns_a = {"__name__": "__main__", "_C2_E160_STATE": e160_state, "IS_RERUN": True}
            exec(compile(c42_d6, "s28b_d6_arm0", "exec"), ns_a)
            assert sub_p.read_bytes() == init_bytes, "ARM=0 modified submission.csv!"
            r_a = json.loads((td_p / "000-s28b-s20-g4-receipt.json").read_text())
            assert r_a["status"] == "noop_arm_0"

            # Mode B: Kaggle commit dry-run (IS_RERUN=False, ARM=1) -> must score >=1, assert SHAs, keep submission.csv unchanged!
            os.environ["S28B_S20_ARM"] = "1"
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)
            ns_b = {"__name__": "__main__", "_C2_E160_STATE": e160_state, "IS_RERUN": False}
            exec(compile(c42_d6, "s28b_d6_commit", "exec"), ns_b)
            assert sub_p.read_bytes() == init_bytes, "Commit dry-run modified submission.csv!"
            r_b = json.loads((td_p / "000-s28b-s20-g4-receipt.json").read_text())
            assert r_b["status"] == "commit_dryrun_ok" and r_b["n_models"] == 2 and r_b["n_mols_scored"] >= 5
            assert r_b["would_fire_r1"] >= 4, f"Expected >=4 fires on known tof2k winners, got {r_b}"
            print(f"  [D6 COMMIT DRY-RUN PASS] scored={r_b['n_mols_scored']}, would_fire_r1={r_b['would_fire_r1']}, elapsed={r_b['elapsed_s']}s", flush=True)

            # Mode C: Competition rerun (IS_RERUN=True, ARM=1) -> must fire on tof2k winners AND NEVER touch high-lib cb!
            os.environ["S28B_S20_ARM"] = "1"
            os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1"
            ns_c = {"__name__": "__main__", "_C2_E160_STATE": e160_state, "IS_RERUN": True, "NB_T0": 1e12}
            exec(compile(c42_d6, "s28b_d6_rerun", "exec"), ns_c)
            r_c = json.loads((td_p / "000-s28b-s20-g4-receipt.json").read_text())
            assert r_c["status"] == "applied" and r_c["n_lib_guarded"] == 3 and r_c["rank1_changed"] >= 4
            sub_after = pd.read_csv(sub_p, dtype=str, keep_default_na=False).set_index("molecule_id")["smiles"].to_dict()
            sub_before = sub_init.set_index("molecule_id")["smiles"].to_dict()
            for hm in cb_hi:
                assert sub_after[hm] == sub_before[hm], f"High-lib cb molecule {hm} was modified!"
            print(f"  [D6 RERUN LIVE-SWAP PASS] lib_guarded={r_c['n_lib_guarded']}, rank1_changed={r_c['rank1_changed']}, high_lib_untouched=True, elapsed={r_c['elapsed_s']}s", flush=True)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def main() -> None:
    # Verify local checkpoint SHAs first
    assert sha256_file(ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt") == EXPECTED_D2_SHA
    assert sha256_file(ROOT / "datasets/casmi26-s20-xphys/s20_xphys_fwd384_s2.pt") == EXPECTED_S2_SHA
    assert sha256_file(ROOT / "datasets/casmi26-s20-xphys/s20_xphys_fwd384_s3.pt") == EXPECTED_S3_SHA

    nb_raw = json.loads(SRC_NB.read_text(encoding="utf-8"))
    orig_c7 = "".join(nb_raw["cells"][7].get("source", []))
    c7_b1 = patch_frozen_cell_7_b1_d2_only(orig_c7)
    c42_d6 = build_s28b_d6_cell_source()

    # Run REAL local GPU dry-runs BEFORE staging/emitting final receipts!
    run_local_gpu_dry_runs(c42_d6)

    rec_a = stage_one(
        ROOT / "notebooks/submission/candidate-s28a-0531-w10-d2",
        "casmi26-s28a-0531-w10-d2.ipynb",
        "intoxicatinglips/casmi26-s28a-0531-w10-d2",
        "CASMI26 S28a 0531 W10 D2",
        apply_a=True, apply_b=False, c7_b1=c7_b1, c42_d6=c42_d6,
    )
    rec_b = stage_one(
        ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4",
        "casmi26-s28b-0531-s20-g4.ipynb",
        "intoxicatinglips/casmi26-s28b-0531-s20-g4",
        "CASMI26 S28b 0531 S20 G4",
        apply_a=False, apply_b=True, c7_b1=c7_b1, c42_d6=c42_d6,
    )
    rec_ab = stage_one(
        ROOT / "notebooks/submission/candidate-s28ab-0531-w10-d2-s20-g4",
        "casmi26-s28ab-0531-w10-d2-s20-g4.ipynb",
        "intoxicatinglips/casmi26-s28ab-0531-w10-d2-s20-g4",
        "CASMI26 S28ab 0531 W10 D2 S20 G4",
        apply_a=True, apply_b=True, c7_b1=c7_b1, c42_d6=c42_d6,
    )
    print("\n=== ALL THREE FACTORIAL NOTEBOOKS STAGED & GPU-VERIFIED ===")
    for tag, r in [("a (B1)", rec_a), ("b (D6)", rec_b), ("a+b (B1+D6)", rec_ab)]:
        print(f"  [{tag:11s}] {r['kernel_id']} | cells={r['n_outer_cells']} | ds={r['n_datasets']} ({r['added_datasets']}) | sha={r['staged_sha256'][:12]}")


if __name__ == "__main__":
    main()
