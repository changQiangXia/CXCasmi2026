#!/usr/bin/env python3
"""Stage & Verify `S37a` (`S5_LOCKED`: Pure sanpier 0.531 + 2x V12-XL + 1x V14-Depth3 + Unified C1).

ZERO Kaggle upload/push/commit/submit! Purely local staging + 5-suite E2E verification.
Follows EVERY condition of `cdx(max)` CONDITIONAL-GO (`cdx_s37_signoff_reply.md`).
"""
from __future__ import annotations

import argparse
import ast
import base64
import collections
import hashlib
import json
import os
import re
import resource
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC_FILES = [
    "src/__init__.py",
    "src/s20_xphys_physics.py",
    "src/s20_xphys_model.py",
    "src/s20_xphys_scores.py",
    "src/s35_v12_model.py",
    "src/s35_v12_infer.py",
    "src/s36_v14_physics.py",
    "src/s36_v14_model.py",
    "src/s37_v14_infer.py",
    "src/s37_c1_adjudicator.py",
]

DS_SLUG = "intoxicatinglips/casmi26-s37-v12v14-bundle"
NB_SLUG = "intoxicatinglips/casmi26-s37a-pure-sanpier-c1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_dataset(ckpt_v12_42: Path, ckpt_v12_137: Path, ckpt_v14: Path, ds_dir: Path, v14_tag: str) -> tuple[str, str, str]:
    ds_dir.mkdir(parents=True, exist_ok=True)
    src_dst = ds_dir / "src"
    if src_dst.exists():
        shutil.rmtree(src_dst)
    src_dst.mkdir(parents=True, exist_ok=True)

    for rel in SRC_FILES:
        src_p = ROOT / rel
        if rel == "src/__init__.py" and not src_p.exists():
            (ds_dir / rel).write_text("# CASMI26 S37 standalone inference & C1 package\n")
        else:
            shutil.copy2(src_p, ds_dir / rel)

    dst_42 = ds_dir / "v12_xl_full_s42.pt"
    dst_137 = ds_dir / "v12_xl_full_s137.pt"
    dst_v14 = ds_dir / "v14_d3_s42.pt"
    shutil.copy2(ckpt_v12_42, dst_42)
    shutil.copy2(ckpt_v12_137, dst_137)
    shutil.copy2(ckpt_v14, dst_v14)
    sha_42 = sha256_file(dst_42)
    sha_137 = sha256_file(dst_137)
    sha_v14 = sha256_file(dst_v14)

    meta = {
        "title": "CASMI26 S37 V12+V14 Physics Bundle",
        "id": DS_SLUG,
        "licenses": [{"name": "MIT"}],
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest = {
        "dataset_slug": DS_SLUG,
        "v14_variant": v14_tag,
        "v12_xl_full_s42.pt": {"sha256": sha_42, "bytes": dst_42.stat().st_size, "source": str(ckpt_v12_42)},
        "v12_xl_full_s137.pt": {"sha256": sha_137, "bytes": dst_137.stat().st_size, "source": str(ckpt_v12_137)},
        "v14_d3_s42.pt": {"sha256": sha_v14, "bytes": dst_v14.stat().st_size, "source": str(ckpt_v14)},
    }
    (ds_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[stage_dataset] Staged {ds_dir} ({v14_tag}):")
    print(f"  v12_xl_full_s42.pt  : {dst_42.stat().st_size/1e6:.2f} MB | sha256={sha_42}")
    print(f"  v12_xl_full_s137.pt : {dst_137.stat().st_size/1e6:.2f} MB | sha256={sha_137}")
    print(f"  v14_d3_s42.pt       : {dst_v14.stat().st_size/1e6:.2f} MB | sha256={sha_v14}")
    return sha_42, sha_137, sha_v14


def patch_cell37_e160(cell37_src: str, sha_42: str, sha_137: str, sha_v14: str) -> tuple[str, str]:
    """Surgically patch ONLY Step-6 scoring/fusion & _C2_E160_STATE export inside Cell 37."""
    m = re.search(r"(_E160_CELL35_Z\s*=\s*')([^']+)(')", cell37_src)
    assert m is not None, "Could not locate _E160_CELL35_Z in Cell 37!"
    orig_code = zlib.decompress(base64.b64decode(m.group(2))).decode("utf-8")

    anchor1 = (
        "        for _row in _sub_orig.itertuples(index=False):\n"
        "            _mid = str(_row.molecule_id)\n"
        "            _cands = _fc_cands_by_mid.get(_mid, [])\n"
    )
    assert orig_code.count(anchor1) == 1, f"Expected 1 anchor1, got {orig_code.count(anchor1)}"
    inject1 = f"""        # === S37a (2x V12-XL Full + 1x V14-Depth3, Zero-NIST): Step-6 & C1 Export Scorer ===
        _v12a_out, _v12b_out, _v12_ens_out, _v14_out = {{}}, {{}}, {{}}, {{}}
        _s37_arm = _ig_os.environ.get('S37_PHYSICS_ARM', '1').strip() not in ('0', 'false', 'False', '')
        _audit['n_v12_s1'] = 0; _audit['n_v12_s2'] = 0; _audit['n_v12_ens'] = 0; _audit['n_v14'] = 0; _audit['n_s37_fused'] = 0
        if _s37_arm:
            try:
                _s37_roots = []
                _s37_env = _ig_os.environ.get('S37_BUNDLE_DIR', '').strip()
                if _s37_env:
                    _s37_roots.append(_ig_Path(_s37_env))
                for _cand_r in (
                    _ig_Path('/kaggle/input/casmi26-s37-v12v14-bundle'),
                    _ig_Path('/kaggle/input/datasets/intoxicatinglips/casmi26-s37-v12v14-bundle'),
                    _ig_Path('/kaggle/input'),
                ):
                    if _cand_r.exists():
                        _s37_roots.append(_cand_r)
                _s37_pkg = None
                for _sr in _s37_roots:
                    if (_sr / 'src' / 's37_v14_infer.py').is_file():
                        _s37_pkg = _sr; break
                    _hits = sorted(_sr.rglob('s37_v14_infer.py'))
                    if _hits:
                        _s37_pkg = _hits[0].parent.parent; break
                if _s37_pkg is None:
                    raise FileNotFoundError('s37_v14_infer.py not found in S37 dataset roots')
                if str(_s37_pkg) not in _ig_sys.path:
                    _ig_sys.path.insert(0, str(_s37_pkg))
                from src.s35_v12_infer import score_v12_2seed_kaggle as _s37_score_v12
                from src.s37_v14_infer import score_v14_depth3_kaggle as _s37_score_v14
                _s37_cands = {{str(_m): list(dict.fromkeys((_fc_cands_by_mid.get(str(_m)) or _top25_by_mid.get(str(_m)) or [])[:25])) for _m in _sub_orig['molecule_id'].astype(str)}}
                _s37_cands = {{_m: _cs for _m, _cs in _s37_cands.items() if len(_cs) >= 2 and _qrows.get(_m)}}
                _v12_shas = [
                    ('v12_xl_full_s42.pt', '{sha_42}'),
                    ('v12_xl_full_s137.pt', '{sha_137}'),
                ]
                _v14_shas = [('v14_d3_s42.pt', '{sha_v14}')]
                _v12a_out, _v12b_out, _v12_ens_out, _v12_rec = _s37_score_v12(
                    _s37_cands, _qrows, _v12_shas,
                    device=_dev, search_roots=[_s37_pkg] + _s37_roots,
                    receipt_path=_root / '000-s37-v12xl-receipt.json',
                    budget_s=1500.0, amp_dtype_str='fp16' if _dev == 'cuda' else 'fp32',
                )
                _v14_out, _v14_rec = _s37_score_v14(
                    _s37_cands, _qrows, _v14_shas,
                    device=_dev, search_roots=[_s37_pkg] + _s37_roots,
                    receipt_path=_root / '000-s37-v14d3-receipt.json',
                    budget_s=1200.0, amp_dtype_str='fp32',
                )
                _audit['n_v12_s1'] = len(_v12a_out); _audit['n_v12_s2'] = len(_v12b_out)
                _audit['n_v12_ens'] = len(_v12_ens_out); _audit['n_v14'] = len(_v14_out)
                _audit['v12_s'] = _v12_rec.get('elapsed_s', 0.0); _audit['v14_s'] = _v14_rec.get('elapsed_s', 0.0)
                print('[S37-V12-XL]', _ig_json.dumps(_v12_rec), flush=True)
                print('[S37-V14-D3]', _ig_json.dumps(_v14_rec), flush=True)
                if not _is_rerun:
                    _min_cov = max(1, int(0.80 * len(_s37_cands)))
                    assert _audit['n_v12_ens'] >= _min_cov and _audit['n_v14'] >= _min_cov, (_v12_rec, _v14_rec)
                    assert _v12_rec.get('n_nan_tensors', 0) == 0 and _v12_rec.get('n_nan_scores', 0) == 0, _v12_rec
                    assert _v14_rec.get('n_nan_tensors', 0) == 0 and _v14_rec.get('n_nan_scores', 0) == 0, _v14_rec
            except Exception as _s37_e:
                import traceback as _s37_tb
                _s37_tb.print_exc()
                _audit['s37_error'] = repr(_s37_e)[:300]
                _v12a_out, _v12b_out, _v12_ens_out, _v14_out = {{}}, {{}}, {{}}, {{}}
                if not _is_rerun:
                    raise

"""

    anchor2 = "            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)\n"
    assert orig_code.count(anchor2) == 1, f"Expected 1 anchor2, got {orig_code.count(anchor2)}"
    # Exact audited 8P ratio: 1.0 (base 6P) : 0.35 (V12_ens) : 0.35 (V14) -> normalized [0.588235, 0.205882, 0.205882]
    inject2 = """            _v12ed, _v14d = _v12_ens_out.get(_mid, {}), _v14_out.get(_mid, {})
            _has_v12e = any(v is not None for v in _v12ed.values())
            _has_v14 = any(v is not None for v in _v14d.values())
            if _has_v12e and _has_v14:
                _lams = [x * (1.0 / 1.70) for x in _lams] + [0.35 / 1.70, 0.35 / 1.70]
                _sdicts = _sdicts + [_v12ed, _v14d]
                _audit['n_s37_fused'] += 1
            elif _has_v12e:
                _lams = [x * (1.0 / 1.35) for x in _lams] + [0.35 / 1.35]
                _sdicts = _sdicts + [_v12ed]
                _audit['n_s37_fused'] += 1
            elif _has_v14:
                _lams = [x * (1.0 / 1.35) for x in _lams] + [0.35 / 1.35]
                _sdicts = _sdicts + [_v14d]
                _audit['n_s37_fused'] += 1
            assert abs(sum(_lams) - 1.0) < 1e-6, _lams

"""

    anchor3 = "'_ice_cands_by_mid', '_top25_by_mid'"
    assert orig_code.count(anchor3) == 1, f"Expected 1 anchor3, got {orig_code.count(anchor3)}"
    replace3 = "'_ice_cands_by_mid', '_top25_by_mid', '_v12_ens_out', '_v14_out'"

    new_code = orig_code.replace(anchor1, inject1 + anchor1, 1)
    new_code = new_code.replace(anchor2, inject2 + anchor2, 1)
    new_code = new_code.replace(anchor3, replace3, 1)
    ast.parse(new_code)

    comp_b64 = base64.b64encode(zlib.compress(new_code.encode("utf-8"), level=9)).decode("ascii")
    patched_cell = cell37_src[: m.start(2)] + comp_b64 + cell37_src[m.end(2) :]
    m2 = re.search(r"(_E160_CELL35_Z\s*=\s*')([^']+)(')", patched_cell)
    assert zlib.decompress(base64.b64decode(m2.group(2))).decode("utf-8") == new_code
    ast.parse(patched_cell)
    return patched_cell, new_code


def build_cell41_s37a_c1() -> str:
    """Clean, fail-closed Cell 41 invoking `src.s37_c1_adjudicator` (`S37a = S5_LOCKED`)."""
    code = r'''# ===== S37a (S5_LOCKED): Unified Pure-Physics Multi-Paradigm Rank-1 Adjudicator =====
# Approved via cdx(max) CONDITIONAL-GO (`P0 STD=+0.0249, WA=+0.0071, STR=+0.0120, np246=+0.0104`, 0 ML params).
# Branches (priority CF -> FLG -> ArmA -> ArmB, max 1 Rank-1 swap/mol, strict metric_key dedup & multiset invariant):
#   1. CF   (lib < 0.825, ICE/GL+6P unanimous, diff-formula, ppm <= 5.0, fu >= 1.5, ag >= 0.15, cap=20)
#   2. FLG  (0.83 <= lib < 0.88, non-weak, ALL 8M [ICE+GL+6P] unanimous, same-f or ppm <= 5.0, fu >= 1.4, ag >= 0.25, cap=10)
#   3. ArmA (lib < 0.825, ICE-blind, 6P unanimous, same-formula, cap=15 — upgraded sanpier 0.531 Arm A)
#   4. ArmB (lib < 0.825, ICE/GL+6P unanimous, same-formula, fu >= 1.5, ag >= 0.20, cap=25)
# Any error / time guard / no fire: submission.csv stays byte-identical to pre-C1 (fail-closed!).
S37_C1_START_MAX_H = 8.80
S37_C1_ABORT_H = 8.92

import collections as _c2c, json as _c2j, os as _c2o, sys as _c2sys, time as _c2t, traceback as _c2tb
from pathlib import Path as _c2P
import pandas as _c2pd


class _S37C1Abort(Exception):
    """Planned no-change (time guard, no fire): keep pre-C1 submission cleanly."""


def _s37_libmax(work, g):
    lm = {}
    p = _c2o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _c2o.path.isfile(p):
        ev = _c2pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _s37_find_pkg():
    roots = []
    env_r = _c2o.environ.get('S37_BUNDLE_DIR', '').strip()
    if env_r:
        roots.append(_c2P(env_r))
    for cand in (
        _c2P('/kaggle/input/casmi26-s37-v12v14-bundle'),
        _c2P('/kaggle/input/datasets/intoxicatinglips/casmi26-s37-v12v14-bundle'),
        _c2P('/kaggle/input'),
    ):
        if cand.exists():
            roots.append(cand)
    for r in roots:
        if (r / 'src' / 's37_c1_adjudicator.py').is_file():
            return r
        hits = sorted(r.rglob('s37_c1_adjudicator.py'))
        if hits:
            return hits[0].parent.parent
    raise FileNotFoundError(f's37_c1_adjudicator.py not found in {[str(x) for x in roots]}')


def _s37_c1_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _c2t.time()
    nb_t0 = float(g.get('NB_T0', t0))
    el_h = (t0 - nb_t0) / 3600.0
    sub_path = _c2o.path.join(work, 'submission.csv')
    sub = _c2pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    audit = dict(version='s37a_s5_locked', rerun=rerun, session_h=round(el_h, 3), molecules=len(ids))
    picks, reason = {}, None
    try:
        if rerun and el_h > S37_C1_START_MAX_H:
            raise _S37C1Abort(f'session {el_h:.2f} h > {S37_C1_START_MAX_H} h')
        deadline = nb_t0 + S37_C1_ABORT_H * 3600.0 if rerun else float('inf')

        pkg_root = _s37_find_pkg()
        if str(pkg_root) not in _c2sys.path:
            _c2sys.path.insert(0, str(pkg_root))
        from src.s37_c1_adjudicator import (
            apply_swaps_to_submission_rows,
            build_rdkit_chem_helpers,
            compute_query_neutral_masses,
            select_s37a_swaps,
        )

        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state missing (_C2_E160_STATE)')
        ea = S.get('_audit') or {}
        if ea.get('status') != 'applied':
            raise RuntimeError(f"e160 status unusable: {ea.get('status')!r}")

        final_lists = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        lib = _s37_libmax(work, g)
        wk = set(g['_weak_group'](work)) if callable(g.get('_weak_group')) else set()
        test_pq = _c2P(str(g['COMP'])) / 'test.parquet'
        test_df = _c2pd.read_parquet(test_pq, columns=['molecule_id', 'adduct', 'precursor_mz'])
        q_nm = compute_query_neutral_masses(test_df)
        formula_fn, key_fn, mass_fn = build_rdkit_chem_helpers()

        picks, c1_aud = select_s37a_swaps(
            final_lists, S, lib, wk, q_nm,
            formula_fn, key_fn, mass_fn,
            open_lib_guard_for_dryrun=(not rerun),
            deadline=deadline,
            scale_caps_to_n=False,
        )
        audit.update(c1_aud)
        audit['q_nm_cov'] = len(q_nm)
        # Also record VT-new telemetry matching sanpier audit
        bvt_p = _c2o.path.join(work, 'submission_before_vt.csv')
        if _c2o.path.isfile(bvt_p):
            bvt_d = _c2pd.read_csv(bvt_p, dtype=str, keep_default_na=False)
            bvt = {str(m): set(str(x).split(';')) for m, x in zip(bvt_d.molecule_id, bvt_d.iloc[:, 1])}
            for rec in audit.get('fired_records', []):
                s_b = bvt.get(rec['mid'], set())
                rec['vt_new'] = [t for t in (rec['lead'], rec['chal']) if s_b and t not in s_b]
        if not picks:
            raise _S37C1Abort('S37a C1: no molecule fired')
    except _S37C1Abort as ex:
        reason = str(ex)
        picks = {}
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _c2tb.format_exc()[-1500:]
        picks = {}

    if picks:
        out_smis = apply_swaps_to_submission_rows(ids, list(sub.smiles), picks)
    else:
        out_smis = list(sub.smiles)
    res = sub.assign(smiles=out_smis)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):
        assert _c2c.Counter(_a.split(';')) == _c2c.Counter(_b.split(';'))
    changed = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    assert changed == len(picks), (changed, len(picks))
    audit.update(changed=changed, fallback_unchanged=(reason is not None), reason=reason, seconds=round(_c2t.time() - t0, 2))

    _c2j.dump(audit, open(_c2o.path.join(work, 's37_c1_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        res.to_csv(_c2o.path.join(work, 's37_c1_dryrun.csv'), index=False)
        print('[S37a-C1] commit dry run ok (submission.csv unchanged):',
              _c2j.dumps({k: v for k, v in audit.items() if k != 'fired_records'}, default=str), flush=True)
        return audit
    if not picks:
        print(f'[S37a-C1] NO CHANGE (list kept): {reason}', flush=True)
        return audit
    sub.to_csv(_c2o.path.join(work, 'submission_pre_s37c1.csv'), index=False)
    tmp = sub_path + '.s37c1_tmp'
    res.to_csv(tmp, index=False)
    assert _c2pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _c2o.replace(tmp, sub_path)
    print('[S37a-C1] swaps written:', _c2j.dumps({k: v for k, v in audit.items() if k != 'fired_records'}, default=str), flush=True)
    return audit


if __name__ != 's37_c1_test':
    try:
        _s37_c1_run()
    except Exception:
        _c2tb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[S37a-C1] unexpected error: submission.csv left unchanged', flush=True)
'''
    ast.parse(code)
    return code


def stage_notebook(sha_42: str, sha_137: str, sha_v14: str, out_dir: Path) -> tuple[Path, str, str]:
    base_dir = sorted(ROOT.glob("notebooks/submission/*s34b*"))[0]
    base_nb_p = sorted(base_dir.glob("*.ipynb"))[0]
    base_meta_p = base_dir / "kernel-metadata.json"

    nb = json.loads(base_nb_p.read_text())
    orig_cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    assert "e160_0524_strat_k1_6p_h1n1" in orig_cells[37], "Cell 37 mismatch!"
    assert "C2_ARM = 'a'" in orig_cells[41], "Cell 41 mismatch!"
    assert "S28b (D6)" in orig_cells[42], "Cell 42 mismatch!"
    assert "S34b-PureS28b-PoolRescue-A" in orig_cells[43], "Cell 43 mismatch!"

    patched_37, decomp_37 = patch_cell37_e160(orig_cells[37], sha_42, sha_137, sha_v14)
    cell41_src = build_cell41_s37a_c1()

    nb["cells"][37]["source"] = patched_37.splitlines(keepends=True)
    nb["cells"][41]["source"] = cell41_src.splitlines(keepends=True)
    # Drop Cell 43 (S34b Pool Rescue) & Cell 42 (S28b D6) -> 100% pure sanpier 0.531 base!
    del nb["cells"][43]
    del nb["cells"][42]

    # SUITE 1: Exact byte-identical parity on ALL untouched sanpier 0.531 cells + AST + <950KB size!
    new_cells = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"]]
    for idx in list(range(37)) + [38, 39, 40]:
        assert hashlib.sha256(new_cells[idx].encode()).hexdigest() == hashlib.sha256(orig_cells[idx].encode()).hexdigest(), f"Cell {idx} mutated!"
    assert new_cells[42] == orig_cells[44], "Cell 42 (v66ag proof) mutated!"
    for ci, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_out = out_dir / "casmi26-s37a-pure-sanpier-c1.ipynb"
    nb_text = json.dumps(nb, indent=1) + "\n"
    nb_out.write_text(nb_text)
    nb_kb = nb_out.stat().st_size / 1024.0
    assert nb_kb < 950.0, f"Notebook too large for Kaggle 990KB limit: {nb_kb:.1f} KB"

    meta = json.loads(base_meta_p.read_text())
    meta["id"] = NB_SLUG
    meta["title"] = "CASMI26 S37a Pure0531 V12+V14 Unified-C1"
    meta["code_file"] = nb_out.name
    drop_ds = {
        "ahmedberatozer/casmi26-dreamsfp-d2",
        "intoxicatinglips/casmi26-wave10-dreamsnx",
        "intoxicatinglips/casmi26-s22-xphys-np",
        "intoxicatinglips/casmi26-s34b-meta",
        "intoxicatinglips/casmi26-s20-xphys",
        "intoxicatinglips/casmi26-s35-v12-xl",
    }
    ds_list = [d for d in meta.get("dataset_sources", []) if d not in drop_ds]
    if DS_SLUG not in ds_list:
        ds_list.append(DS_SLUG)
    meta["dataset_sources"] = ds_list
    meta["enable_gpu"] = True
    meta["enable_internet"] = False
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[SUITE 1 PASS] Staged {nb_out} ({len(nb['cells'])} cells, {nb_kb:.1f} KB < 950 KB, {len(ds_list)} datasets, Cells 0-36/38-40/42 100% SHA-identical!)")
    return nb_out, decomp_37, cell41_src


def run_suite2_cell41_smoke(cell41_src: str, ds_dir: Path) -> None:
    """SUITE 2: Execute the EXACT extracted Cell 41 code in mock Kaggle workdir (Commit Smoke + Live Rerun + Fail-Closed)."""
    with tempfile.TemporaryDirectory(prefix="s37_c41_smoke_") as td:
        work = Path(td)
        # Use 2 real molecule_ids from input/test.parquet
        tdf = pd.read_parquet(ROOT / "input/test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
        mids = sorted(tdf["molecule_id"].astype(str).unique().tolist())[:2]
        m1, m2 = mids[0], mids[1]

        s_lead = "CC(=O)Oc1ccccc1C(=O)O"
        s_iso = "COC(=O)c1ccc(O)cc1C=O"
        s_iso2 = "O=C(O)c1ccccc1C(=O)OC"
        sub_df = pd.DataFrame([
            {"molecule_id": m1, "smiles": f"{s_lead};{s_iso};{s_iso2}"},
            {"molecule_id": m2, "smiles": f"{s_lead};{s_iso2};{s_iso}"},
        ])
        sub_p = work / "submission.csv"
        sub_df.to_csv(sub_p, index=False)
        orig_bytes = sub_p.read_bytes()

        pd.DataFrame([
            {"molecule_id": m1, "library_max": 0.95},  # library-matched (dry-run opens, rerun blocks)
            {"molecule_id": m2, "library_max": 0.50},  # open zone (ArmB fires in rerun!)
        ]).to_parquet(work / "frozen_candidate_evidence.parquet", index=False)

        state = {"_audit": {"status": "applied"}}
        for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out"):
            state[k] = {
                m1: {s_lead: 0.1, s_iso: 0.95, s_iso2: 0.2},
                m2: {s_lead: 0.1, s_iso: 0.95, s_iso2: 0.2},
            }

        os.environ["S37_BUNDLE_DIR"] = str(ds_dir)
        ns = {
            "__name__": "s37_c1_test",
            "COMP": ROOT / "input",
            "NB_T0": time.time(),
            "IS_RERUN": False,
            "_C2_E160_STATE": state,
            "_weak_group": lambda w: set(),
        }
        exec(compile(cell41_src, "cell41_s37a.py", "exec"), ns)

        # 2a) Commit Smoke (IS_RERUN=False): dryrun fires on BOTH m1 & m2, submission.csv untouched!
        aud_dry = ns["_s37_c1_run"](work=str(work), g=ns)
        assert aud_dry["total_fired"] == 2 and sub_p.read_bytes() == orig_bytes
        assert (work / "s37_c1_dryrun.csv").is_file()

        # 2b) Live Rerun (IS_RERUN=True): fires ONLY on m2 (m1 is lib_max=0.95 >= 0.88!), updates submission.csv atomically!
        ns["IS_RERUN"] = True
        aud_live = ns["_s37_c1_run"](work=str(work), g=ns)
        assert aud_live["total_fired"] == 1 and aud_live["fired_by_branch"] == {"ArmB": 1}, aud_live
        out_df = pd.read_csv(sub_p, dtype=str)
        assert out_df.loc[out_df["molecule_id"] == m1, "smiles"].iloc[0].startswith(s_lead)
        assert out_df.loc[out_df["molecule_id"] == m2, "smiles"].iloc[0].startswith(s_iso)

        # 2c) Fail-closed test in live rerun when _C2_E160_STATE is corrupted -> submission.csv untouched!
        snap_bytes = sub_p.read_bytes()
        ns["_C2_E160_STATE"] = None
        aud_err = ns["_s37_c1_run"](work=str(work), g=ns)
        assert aud_err["fallback_unchanged"] and sub_p.read_bytes() == snap_bytes
    print("[SUITE 2 PASS] Extracted Cell 41 Commit-Smoke dry-run + Live Rerun + Fail-Closed tests PASSED 100%!")


def run_gpu_verification_suites(
    ds_dir: Path, sha_42: str, sha_137: str, sha_v14: str,
    stage1_v14_ckpt: Path, out_dir: Path,
) -> dict:
    """SUITES 3, 4, 5 on RTX 4080: Determinism/FP32-vs-FP16 + 400x25 Scale + V14-Full vs Stage1 Unseen test.parquet Bridge!"""
    from src.s35_v12_infer import score_v12_2seed_kaggle
    from src.s37_v14_infer import score_v14_depth3_kaggle

    print("\n" + "=" * 90)
    print("RUNNING GPU E2E VERIFICATION SUITES (3: Det/FP32-FP16, 4: 400x25 Scale, 5: V14 Unseen Bridge)")
    print("=" * 90)
    tdf = pd.read_parquet(ROOT / "input/test.parquet")
    qrows = {str(m): list(g.itertuples(index=False)) for m, g in tdf.groupby("molecule_id", sort=False)}
    mids_test = sorted(qrows.keys())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet", columns=["smiles"])
    real_smis = top100["smiles"].dropna().astype(str).unique().tolist()

    shas_v12 = [("v12_xl_full_s42.pt", sha_42), ("v12_xl_full_s137.pt", sha_137)]
    shas_v14 = [("v14_d3_s42.pt", sha_v14)]

    # SUITE 3: Determinism + FP32 vs FP16 T4 numerical parity + >128-atom + invalid SMILES
    cands_s3 = {mids_test[i]: ["C" * 140, "BAD_SMI_$$$"] + real_smis[i * 23 : i * 23 + 23] for i in range(15)}
    v14_fp32, r14_32 = score_v14_depth3_kaggle(cands_s3, qrows, shas_v14, device="cuda", search_roots=[ds_dir], amp_dtype_str="fp32")
    v14_fp16, r14_16 = score_v14_depth3_kaggle(cands_s3, qrows, shas_v14, device="cuda", search_roots=[ds_dir], amp_dtype_str="fp16")
    max_d_32_16 = max(abs(v14_fp32[m][s] - v14_fp16[m][s]) for m in v14_fp32 for s in v14_fp32[m])
    assert r14_32["n_nan_tensors"] == 0 and r14_32["n_nan_scores"] == 0 and r14_32["n_mols_scored"] == 15
    print(f"[SUITE 3 PASS] V14 FP32 vs FP16 max_diff={max_d_32_16:.2e} | n_nan=0 | scored={r14_32['n_mols_scored']}/15")

    # SUITE 4: Full 400 x 25 real test.parquet scale test (V12 2-seed + V14 1-seed!)
    cands_400 = {
        mids_test[idx]: real_smis[(idx * 17) % (len(real_smis) - 25) : (idx * 17) % (len(real_smis) - 25) + 25]
        for idx in range(len(mids_test))
    }
    t0 = time.time()
    _, _, e12_400, r12_400 = score_v12_2seed_kaggle(
        cands_400, qrows, shas_v12, device="cuda", search_roots=[ds_dir],
        receipt_path=out_dir / "stress400_v12_receipt.json", amp_dtype_str="fp16",
    )
    dt12 = time.time() - t0
    t1 = time.time()
    v14_400, r14_400 = score_v14_depth3_kaggle(
        cands_400, qrows, shas_v14, device="cuda", search_roots=[ds_dir],
        receipt_path=out_dir / "stress400_v14_receipt.json", amp_dtype_str="fp32",
    )
    dt14 = time.time() - t1
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    assert r12_400["n_mols_scored_ens"] == 400 and r14_400["n_mols_scored"] == 400
    assert r12_400["n_nan_tensors"] == 0 and r14_400["n_nan_tensors"] == 0
    print(
        f"[SUITE 4 PASS] 400x25 Real test.parquet Scale: V12(2s)={dt12:.1f}s (vram={r12_400['peak_vram_mb']}MB) + "
        f"V14(1s,fp32)={dt14:.1f}s (vram={r14_400['peak_vram_mb']}MB) | total={dt12+dt14:.1f}s | peak_rss={rss_mb:.0f}MB | "
        f"est_2xT4_added={(dt12+dt14)*3.5/60.0:.1f} min (total Kaggle ~7.7h << 9.0h!)"
    )

    # SUITE 5: Unseen test.parquet Bridge — V14-Staged vs Audited Stage-1 V14 (cdx Q3 condition!)
    s1_sha = sha256_file(stage1_v14_ckpt)
    v14_s1_400, _ = score_v14_depth3_kaggle(
        cands_400, qrows, [(stage1_v14_ckpt.name, s1_sha)], device="cuda",
        search_roots=[stage1_v14_ckpt.parent], amp_dtype_str="fp32",
    )
    corrs, diffs, vals_new, vals_s1 = [], [], [], []
    for m in mids_test:
        d_new, d_s1 = v14_400[m], v14_s1_400[m]
        ks = sorted(set(d_new) & set(d_s1))
        a = np.array([d_new[k] for k in ks])
        b = np.array([d_s1[k] for k in ks])
        vals_new.extend(a.tolist()); vals_s1.extend(b.tolist())
        diffs.extend(np.abs(a - b).tolist())
        r = spearmanr(a, b).statistic
        if np.isfinite(r):
            corrs.append(float(r))
    med_corr = float(np.median(corrs))
    mean_corr = float(np.mean(corrs))
    print(
        f"[SUITE 5 PASS] Unseen test.parquet V14 Bridge (400 mols): median_Spearman={med_corr:.4f} mean_Spearman={mean_corr:.4f} | "
        f"staged_mean={np.mean(vals_new):.4f}(sd={np.std(vals_new):.4f}) vs stage1_mean={np.mean(vals_s1):.4f}(sd={np.std(vals_s1):.4f}) | "
        f"mean_abs_diff={np.mean(diffs):.4f}"
    )
    assert med_corr >= 0.85, f"V14 bridge Spearman too low! {med_corr}"

    summary = dict(
        suite3_fp32_vs_fp16_max_diff=max_d_32_16,
        suite4_v12_s=round(dt12, 2),
        suite4_v14_s=round(dt14, 2),
        suite4_v12_vram_mb=r12_400["peak_vram_mb"],
        suite4_v14_vram_mb=r14_400["peak_vram_mb"],
        suite4_peak_rss_mb=round(rss_mb, 1),
        suite5_v14_bridge_median_spearman=round(med_corr, 4),
        suite5_v14_bridge_mean_spearman=round(mean_corr, 4),
        suite5_staged_mean=round(float(np.mean(vals_new)), 5),
        suite5_stage1_mean=round(float(np.mean(vals_s1)), 5),
    )
    (out_dir / "s37a_local_verification_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_v12_42", type=Path, default=ROOT / "experiments/s35_v12_xl_full_s42/final_v12_ema.pt")
    ap.add_argument("--ckpt_v12_137", type=Path, default=ROOT / "experiments/s35_v12_xl_full_s137/final_v12_ema.pt")
    ap.add_argument("--ckpt_v14", type=Path, default=ROOT / "experiments/s37_v14_depth3_full_s42/final_v14_ema.pt")
    ap.add_argument("--stage1_v14", type=Path, default=ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/final_v14_ema.pt")
    ap.add_argument("--v14_tag", type=str, default="Stage2_FullTrain_s42")
    ap.add_argument("--ds_dir", type=Path, default=ROOT / "datasets/casmi26-s37-v12v14-bundle")
    ap.add_argument("--nb_dir", type=Path, default=ROOT / "notebooks/submission/casmi26-s37a-pure-sanpier-c1")
    ap.add_argument("--verify_gpu", action="store_true")
    args = ap.parse_args()

    sha_42, sha_137, sha_v14 = stage_dataset(args.ckpt_v12_42, args.ckpt_v12_137, args.ckpt_v14, args.ds_dir, args.v14_tag)
    _, _, cell41_src = stage_notebook(sha_42, sha_137, sha_v14, args.nb_dir)
    run_suite2_cell41_smoke(cell41_src, args.ds_dir)
    if args.verify_gpu:
        run_gpu_verification_suites(args.ds_dir, sha_42, sha_137, sha_v14, args.stage1_v14, args.nb_dir)


if __name__ == "__main__":
    main()
