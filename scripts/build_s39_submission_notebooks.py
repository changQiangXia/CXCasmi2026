#!/usr/bin/env python3
"""Build clean, self-contained Shot #1 (G1+G6) & Shot #2 (G1-only) Kaggle notebooks atop pure sanpier 0.531.

Staged locally ONLY (never pushed or uploaded automatically!).
Inserts ONE clean fail-closed overlay cell right before sanpier's final submission verifier cell.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = ROOT / "notebooks/public_audit_1208/sanpier_0531"
BASE_NB = BASE_DIR / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"
BASE_META = BASE_DIR / "kernel-metadata.json"

CELL_TEMPLATE = """# ===== S39 Dual-Retriever (S38-SpecBiEnc-NP4 + S39-DreaMS-NP4) + MetFrag-lite Whole-DB Overlay =====
# Locked config (cdx(max) + Fold-0 P0 + Fold-1 OOF verified; 100% Zero-NIST GeMS DreaMS SSL):
#   Pool: BioNP (COCONUT2 + ChEBI/LMSD) + PubChemLite CC0 (~902k small mols, precomputed packed FPs)
#   Window: ±15 ppm around median query neutral mass (with unsupervised lib_max>=0.85 ppm offset)
#   G1 (KEEP1 R2..25): Hybrid Z-RRF, mg_g1=0.25, MFw=0.20, sym_bp=0.00, lib_max<0.80
#   G6 (Conservative R1 Rescue, ENABLE_G6={enable_g6}):
#     d38_r1>1.2 & d39_r1>1.2 & d38_top5>0.2 & d39_top5>0.2 & MetFrag veto (mf_new >= mf_old - 0.05)
S39_ENABLE_G6 = {enable_g6}
S39_TAG = {tag!r}
S39_START_MAX_H = 8.40
S39_ABORT_H = 8.85

import json as _s39j, os as _s39o, sys as _s39sys, time as _s39t, traceback as _s39tb
from pathlib import Path as _s39P
import pandas as _s39pd


def _s39_find_bundle():
    env_r = _s39o.environ.get('S39_BUNDLE_DIR', '').strip()
    cands = [_s39P(env_r)] if env_r else []
    cands += [
        _s39P('/kaggle/input/casmi26-s39-dual-whole-db-bundle'),
        _s39P('/kaggle/input/datasets/intoxicatinglips/casmi26-s39-dual-whole-db-bundle'),
        _s39P('/kaggle/input'),
    ]
    for r in cands:
        if not r.exists():
            continue
        if (r / 'src' / 's39_dual_whole_db_postproc.py').is_file():
            return r
        hits = sorted(r.rglob('s39_dual_whole_db_postproc.py'))
        if hits:
            return hits[0].parent.parent
    raise FileNotFoundError(f'casmi26-s39-dual-whole-db-bundle not found in {{[str(x) for x in cands]}}')


def _s39_libmax(work, g):
    lm = {{}}
    p = _s39o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _s39o.path.isfile(p):
        ev = _s39pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {{str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _s39_overlay_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _s39t.time()
    nb_t0 = float(g.get('NB_T0', t0))
    el_h = (t0 - nb_t0) / 3600.0
    sub_path = _s39o.path.join(work, 'submission.csv')
    sub = _s39pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    audit = dict(tag=S39_TAG, enable_g6=S39_ENABLE_G6, rerun=rerun, session_h=round(el_h, 3), molecules=len(sub))

    if rerun and el_h > S39_START_MAX_H:
        audit['skipped'] = f'session {{el_h:.2f}}h > {{S39_START_MAX_H}}h'
        _s39j.dump(audit, open(_s39o.path.join(work, 's39_overlay_audit.json'), 'w'), indent=1, default=str)
        print('[S39] SKIPPED (time guard):', audit['skipped'], flush=True)
        return audit

    deadline = nb_t0 + S39_ABORT_H * 3600.0 if rerun else float('inf')
    bundle_dir = _s39_find_bundle()
    src_dir = bundle_dir / 'src'
    if str(src_dir) not in _s39sys.path:
        _s39sys.path.insert(0, str(src_dir))
    from s39_dual_whole_db_postproc import run_s39_dual_whole_db_overlay

    test_pq = _s39P(str(g['COMP'])) / 'test.parquet'
    test_df = _s39pd.read_parquet(
        test_pq,
        columns=['molecule_id', 'precursor_mz', 'adduct', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
    )
    lib_max_map = _s39_libmax(work, g)

    out_df, st = run_s39_dual_whole_db_overlay(
        sub_df=sub,
        test_df=test_df,
        lib_max_map=lib_max_map,
        bundle_dir=bundle_dir,
        enable_g6=S39_ENABLE_G6,
        ppm_window=15.0,
        mg_g1=0.25,
        mf_w=0.20,
        g6_mg=1.2,
        g6_top5_mg=0.2,
        g6_mf_veto=-0.05,
        lib_lock_thr=0.80,
        bit_verify_n=1000,
        deadline=deadline,
    )
    audit.update(st)
    _s39j.dump(audit, open(_s39o.path.join(work, 's39_overlay_audit.json'), 'w'), indent=1, default=str)

    sub.to_csv(_s39o.path.join(work, 'submission_pre_s39.csv'), index=False)
    tmp = sub_path + '.s39_tmp'
    out_df.to_csv(tmp, index=False)
    assert _s39pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(out_df)
    _s39o.replace(tmp, sub_path)
    print('[S39] Overlay applied:', _s39j.dumps({{k: v for k, v in audit.items() if k != 'g6_records'}}, default=str), flush=True)
    return audit


try:
    _s39_overlay_run()
except Exception:
    _s39tb.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[S39] Unexpected error in rerun: base 0.531 submission.csv kept unchanged!', flush=True)
"""


def build_one(slug: str, title: str, enable_g6: bool, tag: str):
    out_dir = ROOT / "notebooks/submission" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = json.load(open(BASE_NB))
    code_str = CELL_TEMPLATE.format(enable_g6=enable_g6, tag=tag)
    compile(code_str, f"{slug}_s39_cell.py", "exec")  # Syntax check!

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in code_str.splitlines()],
    }
    # Insert right before final cell (cell 42 verifier!)
    nb_out = copy.deepcopy(nb)
    nb_out["cells"].insert(len(nb_out["cells"]) - 1, new_cell)
    nb_file = f"{slug}.ipynb"
    with open(out_dir / nb_file, "w") as f:
        json.dump(nb_out, f, indent=1)

    meta = json.load(open(BASE_META))
    meta["id"] = f"intoxicatinglips/{slug}"
    meta.pop("id_no", None)
    meta["title"] = title
    meta["code_file"] = nb_file
    meta["is_private"] = True
    ds = list(meta["dataset_sources"])
    if "intoxicatinglips/casmi26-s39-dual-whole-db-bundle" not in ds:
        ds.append("intoxicatinglips/casmi26-s39-dual-whole-db-bundle")
    meta["dataset_sources"] = ds
    with open(out_dir / "kernel-metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Built {out_dir / nb_file} (cells={len(nb_out['cells'])}, enable_g6={enable_g6}, datasets={len(ds)})")


def main():
    build_one(
        slug="casmi26-s39a-dual-wholedb-g1g6",
        title="CASMI26 S39a Dual-Retriever WholeDB G1+G6 (Shot1)",
        enable_g6=True,
        tag="s39a_shot1_g1_plus_g6_mg12",
    )
    build_one(
        slug="casmi26-s39b-dual-wholedb-g1only",
        title="CASMI26 S39b Dual-Retriever WholeDB G1-Only (Shot2)",
        enable_g6=False,
        tag="s39b_shot2_g1_only",
    )


if __name__ == "__main__":
    main()
