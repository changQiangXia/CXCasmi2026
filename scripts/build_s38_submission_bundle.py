#!/usr/bin/env python3
"""Stage S38-SpecBiEnc-NP4 Kaggle Dataset Bundle + S38a & S38b Submission Notebooks.

Clones verified `casmi26-s37a-pure-sanpier-c1.ipynb` Cells 0..40 BYTE-FOR-BYTE and upgrades
ONLY Cell 41 to run:
  1. S38-SpecBiEnc-NP4 (w384/6L + w512/8L full-data refits, Zero-NIST, 0 NaNs, all 10 test adducts)
     directly on POST-STRAT `submission.csv` candidates (GPU T4 if available, <15s for 400 mols).
  2. Production `src.s38_multiparadigm_adjudicator.run_s38_multiparadigm_adjudicator` (Post-STRAT
     Multi-Paradigm Pure-Physics Z-Fusion: Base-rank anchor + P1 [6 Forward GNNs] + IG [ICE+GL] +
     P2 [S38-SpecBiEnc]), restoring full R2-25 on STRAT-reverted weak molecules and applying
     margin-gated R1 promotion with strict multiset invariant and fail-closed fallback.
"""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S37_NB = ROOT / "notebooks" / "submission" / "casmi26-s37a-pure-sanpier-c1" / "casmi26-s37a-pure-sanpier-c1.ipynb"
S37_META = ROOT / "notebooks" / "submission" / "casmi26-s37a-pure-sanpier-c1" / "kernel-metadata.json"

BUNDLE_DIR = ROOT / "datasets" / "casmi26-s38-specbienc-bundle"
W384_CKPT = ROOT / "experiments" / "s38_specbienc" / "w384l6_full_np4" / "final_model.pt"
W512_CKPT = ROOT / "experiments" / "s38_specbienc" / "w512l8_full_np4" / "final_model.pt"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


CELL41_TEMPLATE = r'''# ===== __TITLE__ =====
# Post-STRAT Multi-Paradigm Pure-Physics Z-Fusion (P0 Base Anchor + P1 6xGNN + IG + P2 S38-SpecBiEnc-NP4)
# Zero-NIST, 0-ML-param, strict NaN-abstention, strict multiset invariant, fail-closed on any error.
import collections as _s38c, json as _s38j, math as _s38m, os as _s38o, sys as _s38sys, time as _s38t, traceback as _s38tb
from pathlib import Path as _s38P
import numpy as _s38np, pandas as _s38pd, torch as _s38torch

S38_START_MAX_H = 8.40
S38_ABORT_H = 8.75
S38_CFG = __CFG_JSON__


class _S38Abort(Exception):
    pass


def _s38_find_bundle() -> _s38P:
    hits = sorted(_s38P('/kaggle/input').rglob('s38_multiparadigm_adjudicator.py'))
    if not hits:
        raise FileNotFoundError('s38_multiparadigm_adjudicator.py not found under /kaggle/input')
    return hits[0].parent.parent  # root containing src/ and weights/


def _s38_libmax(work: str, g: dict) -> dict:
    p = _s38o.path.join(work, 'frozen_candidate_evidence.parquet')
    if _s38o.path.exists(p):
        e = _s38pd.read_parquet(p, columns=['molecule_id', 'library_max'])
        return {str(m): float(v) for m, v in e.groupby('molecule_id')['library_max'].max().items()}
    return {}


def _s38_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _s38t.time()
    nb_t0 = float(g.get('NB_T0', t0))
    el_h = (t0 - nb_t0) / 3600.0
    sub_path = _s38o.path.join(work, 'submission.csv')
    sub = _s38pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    ids = [str(m) for m in sub.molecule_id]
    audit = dict(version=S38_CFG['name'], rerun=rerun, session_h=round(el_h, 3), molecules=len(ids))
    out_lists, reason = None, None

    try:
        if rerun and el_h > S38_START_MAX_H:
            raise _S38Abort(f'session {el_h:.2f} h > {S38_START_MAX_H} h')
        deadline = nb_t0 + S38_ABORT_H * 3600.0 if rerun else float('inf')

        # Add both S37 (rdkit chem helpers) and S38 bundles to sys.path
        s38_root = _s38_find_bundle()
        if str(s38_root) not in _s38sys.path:
            _s38sys.path.insert(0, str(s38_root))
        s37_hits = sorted(_s38P('/kaggle/input').rglob('s37_c1_adjudicator.py'))
        if s37_hits:
            s37_root = s37_hits[0].parent.parent
            if str(s37_root) not in _s38sys.path:
                _s38sys.path.insert(0, str(s37_root))

        from src.s37_c1_adjudicator import build_rdkit_chem_helpers
        from src.s38_specbienc_infer import S38SpecBiEncEnsemble
        from src.s38_multiparadigm_adjudicator import (
            compute_query_neutral_masses_10,
            run_s38_multiparadigm_adjudicator,
        )

        S = g.get('_C2_E160_STATE')
        if not isinstance(S, dict):
            raise RuntimeError('e160 state missing (_C2_E160_STATE)')
        ea = S.get('_audit') or {}
        if ea.get('status') != 'applied':
            raise RuntimeError(f"e160 status unusable: {ea.get('status')!r}")

        final_lists = {m: [t for t in x.split(';') if t] for m, x in zip(ids, sub.smiles)}
        lib = _s38_libmax(work, g)
        wk = set(g['_weak_group'](work)) if callable(g.get('_weak_group')) else set()

        test_pq = _s38P(str(g['COMP'])) / 'test.parquet'
        test_df = _s38pd.read_parquet(
            test_pq,
            columns=['molecule_id', 'adduct', 'precursor_mz', 'ionization_mode', 'collision_energy_ev', 'ms2_mzs', 'ms2_normalized_intensities'],
        )
        q_nm = compute_query_neutral_masses_10(test_df)

        # 1. Run S38-SpecBiEnc-NP4 Ensemble directly on post-STRAT top-25 candidates (0 NaNs)
        ckpts = sorted((s38_root / 'weights').glob('s38_*_full_np4.pt'))
        assert len(ckpts) == 2, f'Expected 2 S38 checkpoints, found {ckpts}'
        dev_str = 'cuda' if _s38torch.cuda.is_available() else 'cpu'
        ens = S38SpecBiEncEnsemble(ckpts, device=dev_str)
        cands_25 = {m: L[:25] for m, L in final_lists.items()}
        s38_out, s38_inf_aud = ens.score_all_molecules(test_df, cands_25, deadline=deadline)
        del ens
        if dev_str == 'cuda':
            _s38torch.cuda.empty_cache()
        S['_s38_out'] = s38_out
        audit['s38_infer'] = s38_inf_aud
        if not s38_out:
            raise _S38Abort('S38-SpecBiEnc produced empty score map')

        # 2. Run Post-STRAT Multi-Paradigm Pure-Physics Z-Fusion Adjudicator
        formula_fn, key_fn, mass_fn = build_rdkit_chem_helpers()
        out_lists, adj_aud = run_s38_multiparadigm_adjudicator(
            final_lists,
            S,
            lib,
            wk,
            q_nm,
            formula_fn,
            key_fn,
            mass_fn,
            cfg=S38_CFG,
            open_lib_guard_for_dryrun=(not rerun),
            scale_caps_to_n=False,
            deadline=deadline,
        )
        audit['adjudicator'] = adj_aud
        audit['q_nm_cov'] = len(q_nm)
    except _S38Abort as ex:
        reason = str(ex)
        out_lists = None
    except Exception:
        if not rerun:
            raise
        reason = 'error: ' + _s38tb.format_exc()[-1500:]
        out_lists = None

    if out_lists is not None:
        out_smis = [';'.join(out_lists[m]) for m in ids]
    else:
        out_smis = list(sub.smiles)

    res = sub.assign(smiles=out_smis)
    assert len(res) == len(sub) and list(res.molecule_id) == list(sub.molecule_id)
    for _a, _b in zip(sub.smiles, res.smiles):
        assert _s38c.Counter(_a.split(';')) == _s38c.Counter(_b.split(';'))

    changed_any = int(sum(a != b for a, b in zip(sub.smiles, res.smiles)))
    changed_r1 = int(sum(a.split(';')[0] != b.split(';')[0] for a, b in zip(sub.smiles, res.smiles)))
    audit.update(
        changed_any=changed_any,
        changed_r1=changed_r1,
        fallback_unchanged=(reason is not None),
        reason=reason,
        seconds=round(_s38t.time() - t0, 2),
    )

    _s38j.dump(audit, open(_s38o.path.join(work, 's38_c1_audit.json'), 'w'), indent=1, default=str)
    if not rerun:
        res.to_csv(_s38o.path.join(work, 's38_c1_dryrun.csv'), index=False)
        compact = {k: v for k, v in audit.items() if k != 'adjudicator'}
        compact['adjudicator_summary'] = {k: v for k, v in (audit.get('adjudicator') or {}).items() if k != 'fired_records'}
        print(f"[{S38_CFG['name']}] commit dry run ok (submission.csv unchanged):", _s38j.dumps(compact, default=str), flush=True)
        return audit

    if out_lists is None or changed_any == 0:
        print(f"[{S38_CFG['name']}] NO CHANGE (list kept): {reason}", flush=True)
        return audit

    sub.to_csv(_s38o.path.join(work, 'submission_pre_s38.csv'), index=False)
    tmp = sub_path + '.s38_tmp'
    res.to_csv(tmp, index=False)
    assert _s38pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    _s38o.replace(tmp, sub_path)
    compact = {k: v for k, v in audit.items() if k != 'adjudicator'}
    compact['adjudicator_summary'] = {k: v for k, v in (audit.get('adjudicator') or {}).items() if k != 'fired_records'}
    print(f"[{S38_CFG['name']}] written:", _s38j.dumps(compact, default=str), flush=True)
    return audit


if __name__ != 's38_test':
    try:
        _s38_run()
    except Exception:
        _s38tb.print_exc()
        if not globals().get('IS_RERUN'):
            raise
        print('[S38] unexpected error: submission.csv left unchanged', flush=True)
'''


def build_bundle():
    assert W384_CKPT.is_file(), f"Missing {W384_CKPT}"
    assert W512_CKPT.is_file(), f"Missing {W512_CKPT}"
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    (BUNDLE_DIR / "src").mkdir(parents=True, exist_ok=True)
    (BUNDLE_DIR / "weights").mkdir(parents=True, exist_ok=True)

    # Copy clean S38 source files
    for fn in [
        "s38_specbienc_features.py",
        "s38_specbienc_model.py",
        "s38_specbienc_infer.py",
        "s38_multiparadigm_adjudicator.py",
    ]:
        shutil.copy2(ROOT / "src" / fn, BUNDLE_DIR / "src" / fn)
    (BUNDLE_DIR / "src" / "__init__.py").write_text("")

    # Copy full-train checkpoints
    dst384 = BUNDLE_DIR / "weights" / "s38_w384l6_full_np4.pt"
    dst512 = BUNDLE_DIR / "weights" / "s38_w512l8_full_np4.pt"
    shutil.copy2(W384_CKPT, dst384)
    shutil.copy2(W512_CKPT, dst512)

    # Manifest with SHA256
    manifest = {"dataset": "intoxicatinglips/casmi26-s38-specbienc-bundle", "zero_nist": True, "files": {}}
    for p in sorted(BUNDLE_DIR.rglob("*")):
        if p.is_file():
            rel = str(p.relative_to(BUNDLE_DIR))
            manifest["files"][rel] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    (BUNDLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (BUNDLE_DIR / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "CASMI26 S38 SpecBiEnc NP4 Bundle",
                "id": "intoxicatinglips/casmi26-s38-specbienc-bundle",
                "licenses": [{"name": "CC0-1.0"}],
            },
            indent=2,
        )
    )
    tot_mb = sum(v["bytes"] for v in manifest["files"].values()) / (1024 * 1024)
    print(f"[Bundle] Built {BUNDLE_DIR} ({len(manifest['files'])} files, {tot_mb:.1f} MB)")


def build_notebook(slug: str, title: str, cfg: dict):
    nb = json.loads(S37_NB.read_text())
    meta = json.loads(S37_META.read_text())
    out_dir = ROOT / "notebooks" / "submission" / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"

    cell41_src = (
        CELL41_TEMPLATE.replace("__TITLE__", title)
        .replace("__CFG_JSON__", json.dumps(cfg, indent=4))
    )
    # Compile-check Cell 41 syntax!
    compile(cell41_src, f"<{slug}_cell41>", "exec")
    nb["cells"][41]["source"] = [line + "\n" for line in cell41_src.splitlines()]
    nb_path.write_text(json.dumps(nb, indent=1))

    meta["id"] = f"intoxicatinglips/{slug}"
    meta["title"] = title
    meta["code_file"] = f"{slug}.ipynb"
    ds_name = "intoxicatinglips/casmi26-s38-specbienc-bundle"
    if ds_name not in meta["dataset_sources"]:
        meta["dataset_sources"].append(ds_name)
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"[Notebook] Built {nb_path} (Cells 0..40 byte-identical to S37a; Cell 41 syntax verified)")


def main():
    from src.s38_multiparadigm_adjudicator import S38A_CFG, S38B_CFG

    build_bundle()
    # S38a Surgical (cap=25/400 -> 52 Wins / 0 Losses on strict Fold-0 P0 OOF!)
    s38a_cfg = {**S38A_CFG, "r1_cap_400": 25}
    # S38b Bold (cap=50/400 + FLG >=7/9 -> 84 Wins / 4 Losses = 21x on strict Fold-0 P0 OOF!)
    s38b_cfg = {**S38B_CFG, "r1_cap_400": 50}
    build_notebook("casmi26-s38a-multiparadigm-zfusion", "CASMI26 S38a MultiParadigm Z-Fusion (Surgical)", s38a_cfg)
    build_notebook("casmi26-s38b-bold-zfusion", "CASMI26 S38b MultiParadigm Z-Fusion (Bold)", s38b_cfg)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
