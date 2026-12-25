#!/usr/bin/env python3
"""Stage `S19` (`intoxicatinglips/casmi26-s19-s12b-long-h1p-v80`):
Surgical 3-Model Orthogonal Neural Ensemble in Outer Cell 10 ONLY:
  `w_long * z(long) + w_h1p * z(S19-H1P) + w_v80 * z(v80)` on top of scored `S12b (0.526)`.

Strict Invariants:
  1. Rebased strictly on scored `S12b (0.526)` (`notebooks/submission/candidate-s12b-v7-s2base-flare-safe`).
  2. Modifies ONLY Outer Cell 10 (`38` other outer cells — including Outer Cell 7 Frozen Pipeline and
     Outer Cell 37 Wave-7 KEEP1 — are asserted 100.000% BIT-EXACT UNTOUCHED!).
  3. ZERO modifications to `pc_lists.json`, Frozen Cell 34, Frozen Cell 40, `DreamsFP-D2`, `DreamsNX`, or `FIORA`.
  4. Mounts ONLY 2 additional Zero-NIST datasets (`ahmedberatozer/casmi26-spectrum-model-long` +
     `intoxicatinglips/casmi26-s19-h1p`) -> `22 / 50` datasets total, `enable_internet: false`, `enable_gpu: true`, `is_private: true`.
  5. Explicit switches (`S18A_LONG_ARM`, `S19_H1P_ARM`) with 100% BIT-EXACT no-op fallbacks:
       - `S19_H1P_ARM=0, S18A_LONG_ARM=1` -> exact `S18a (0.65*z(long) + 0.35*z(v80))` bit-for-bit!
       - `S19_H1P_ARM=0, S18A_LONG_ARM=0` -> exact `S12b (0.50*z(v1) + 0.50*z(v80))` bit-for-bit!
       - `S19_H1P_ARM=1` -> SHA-256 verified `s19_h1p_model.pt`, FAILS HARD if missing or SHA mismatch,
         writes `000-s19-h1p-receipt.json` (`status='applied'`).
"""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import lzma
import re
import shutil
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_S12B_DIR = ROOT / "notebooks/submission/candidate-s12b-v7-s2base-flare-safe"
DST_NB_DIR = ROOT / "notebooks/submission/candidate-s19-s12b-long-h1p-v80"
DST_DS_DIR = ROOT / "datasets/casmi26-s19-h1p"
EXPECTED_LONG_SHA = "38019478009a6b6f78a31a1d32e776efdb6ec88b436a295ac15afd8ef11ffe80"
EXPECTED_S12B_NB_SHA = "9dec134684ecddedf3580cc35afeb20ffe347da8b11a69f338f7400a3f59d1ab"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_outer_cell_10(c10_src: str) -> str:
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c10_src)
    assert m_b85 is not None, "Could not locate b85 payload in Outer Cell 10"
    return lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")


def stage_s19_dataset_bundle(ckpt_path: Path, cfg_path: Path) -> tuple[str, dict]:
    """Assemble clean private Kaggle dataset `datasets/casmi26-s19-h1p/` with exact SHA256SUMS + LICENSE."""
    DST_DS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "src/s19_h1p_model.py", DST_DS_DIR / "s19_h1p_model.py")
    shutil.copy2(ROOT / "src/s19_h1p_scores.py", DST_DS_DIR / "s19_h1p_scores.py")
    shutil.copy2(cfg_path, DST_DS_DIR / "config.json")
    dst_ckpt = DST_DS_DIR / "s19_h1p_model.pt"
    shutil.copy2(ckpt_path, dst_ckpt)

    ckpt_sha = sha256_file(dst_ckpt)
    sums = []
    for fn in ("s19_h1p_model.py", "s19_h1p_scores.py", "config.json", "s19_h1p_model.pt"):
        sums.append(f"{sha256_file(DST_DS_DIR / fn)}  {fn}")
    (DST_DS_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    (DST_DS_DIR / "LICENSE.txt").write_text(
        "CASMI 2026 S19-H1P Model Weights & Inference Code\n"
        "License: MIT (Original Team Code & Weights)\n"
        "Training Data Provenance: 100% Official Enveda CASMI 2026 competition train.parquet ONLY.\n"
        "NIST Rows: 0 (Strictly Zero-NIST verified).\n",
        encoding="utf-8",
    )
    meta = {
        "title": "CASMI26 S19 H1P Physics Spectrum Model",
        "id": "intoxicatinglips/casmi26-s19-h1p",
        "licenses": [{"name": "MIT"}],
    }
    (DST_DS_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return ckpt_sha, {
        "dataset_dir": str(DST_DS_DIR),
        "ckpt_src": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "ckpt_bytes": dst_ckpt.stat().st_size,
        "files": sorted(p.name for p in DST_DS_DIR.iterdir()),
    }


def patch_outer_cell_10_s19(
    c10_src: str,
    *,
    expected_h1p_sha: str,
    w_long: float = 0.45,
    w_h1p: float = 0.40,
    w_v80: float = 0.15,
    default_long_arm: bool = True,
    default_h1p_arm: bool = True,
) -> str:
    assert abs((w_long + w_h1p + w_v80) - 1.0) < 1e-6, f"Weights must sum to 1.0: {(w_long, w_h1p, w_v80)}"
    body10 = decode_outer_cell_10(c10_src)

    # 1. Exclude BOTH spectrum-model-long AND casmi26-s19-h1p from _seed_folders so OURS_BUNDLE stays v80!
    old_excl = "if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p):"
    new_excl = "if 'casmi-spectrum-model-v1' in str(_p) or 'kit_staged' in str(_p) or 'spectrum-model-long' in str(_p) or 's19-h1p' in str(_p):"
    assert body10.count(old_excl) == 1
    body10 = body10.replace(old_excl, new_excl, 1)

    # 2. Add S18A_LONG_ARM + S19_H1P_ARM switches & strict SHA-verified resolvers
    old_bind = "PUB_BUNDLE = BUNDLE\nOURS_BUNDLE = _swap_to_ours(PUB_BUNDLE)"
    new_bind = f"""S18A_LONG_ARM = os.environ.get('S18A_LONG_ARM', '{"1" if default_long_arm else "0"}').strip().lower() not in ('0', 'false', 'no', 'off')
S19_H1P_ARM = os.environ.get('S19_H1P_ARM', '{"1" if default_h1p_arm else "0"}').strip().lower() not in ('0', 'false', 'no', 'off')
S19_W_LONG = float(os.environ.get('S19_W_LONG', '{w_long:.4f}'))
S19_W_H1P = float(os.environ.get('S19_W_H1P', '{w_h1p:.4f}'))
S19_W_V80 = float(os.environ.get('S19_W_V80', '{w_v80:.4f}'))
assert abs((S19_W_LONG + S19_W_H1P + S19_W_V80) - 1.0) < 1e-5, f'Invalid S19 weights: {{(S19_W_LONG, S19_W_H1P, S19_W_V80)}}'

def _s18a_swap_to_long(base_bundle, input_root='/kaggle/input', work_root='/kaggle/working'):
    import hashlib as _h, json as _j, shutil as _s
    from pathlib import Path as _P
    _exp = '{EXPECTED_LONG_SHA}'
    if not S18A_LONG_ARM:
        _rec = dict(status='disabled_noop', arm=False, bundle=str(base_bundle))
        (_P(work_root) / '000-s18a-spec-long-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
        return base_bundle, False, ''
    _hits = sorted([p for p in _P(input_root).rglob('final_model.pt') if 'spectrum-model-long' in str(p)], key=str)
    if not _hits:
        raise FileNotFoundError(f'S18A_LONG_ARM=True requires casmi26-spectrum-model-long/final_model.pt under {{input_root}}')
    _src_pt = _hits[0]
    _sha = _h.sha256(_src_pt.read_bytes()).hexdigest()
    assert _sha == _exp, f'Long spectrum model SHA256 mismatch: {{_sha}} != {{_exp}}'
    _dst = _P(work_root) / 'long_bundle'
    _dst.mkdir(parents=True, exist_ok=True)
    for _fn in ('model.py', 'features.py', 'config.json'):
        _s.copy2(_P(base_bundle) / _fn, _dst / _fn)
    _s.copy2(_src_pt, _dst / 'final_model.pt')
    _rec = dict(status='applied', arm=True, bundle=str(_dst), src=str(_src_pt), sha256=_sha)
    (_P(work_root) / '000-s18a-spec-long-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
    print('S18A LONG BUNDLE READY:', _j.dumps(_rec), flush=True)
    return str(_dst), True, _sha

def _s19_resolve_h1p_bundle(input_root='/kaggle/input', work_root='/kaggle/working'):
    import hashlib as _h, json as _j
    from pathlib import Path as _P
    _exp = '{expected_h1p_sha}'
    if not S19_H1P_ARM:
        _rec = dict(status='disabled_noop', arm=False, w_h1p=0.0)
        (_P(work_root) / '000-s19-h1p-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
        print('S19-H1P DISABLED (exact S18a/S12b no-op)', flush=True)
        return None, False, ''
    _hits = sorted([p for p in _P(input_root).rglob('s19_h1p_model.pt')], key=str)
    if not _hits:
        raise FileNotFoundError(f'S19_H1P_ARM=True requires casmi26-s19-h1p/s19_h1p_model.pt under {{input_root}} (no silent fallback allowed!)')
    _pt = _hits[0]
    _dir = _pt.parent
    for _req in ('s19_h1p_model.py', 's19_h1p_scores.py', 'config.json'):
        if not (_dir / _req).is_file():
            raise FileNotFoundError(f'Missing required S19-H1P asset: {{_dir / _req}}')
    _sha = _h.sha256(_pt.read_bytes()).hexdigest()
    assert _sha == _exp, f'S19-H1P checkpoint SHA256 mismatch: {{_sha}} != {{_exp}}'
    _rec = dict(status='ready', arm=True, bundle=str(_dir), ckpt=str(_pt), sha256=_sha, w_long=S19_W_LONG, w_h1p=S19_W_H1P, w_v80=S19_W_V80)
    (_P(work_root) / '000-s19-h1p-receipt.json').write_text(_j.dumps(_rec, indent=2), encoding='utf-8')
    print('S19-H1P BUNDLE READY:', _j.dumps(_rec), flush=True)
    return str(_dir), True, _sha

_ORIG_V1_BUNDLE = BUNDLE
PUB_BUNDLE, _S18A_LONG_ACTIVE, _S18A_LONG_SHA = _s18a_swap_to_long(_ORIG_V1_BUNDLE)
S19_H1P_BUNDLE, _S19_H1P_ACTIVE, _S19_H1P_SHA = _s19_resolve_h1p_bundle()
if _S19_H1P_ACTIVE:
    _W_PUB, _W_H1P, _W_OURS = float(S19_W_LONG), float(S19_W_H1P), float(S19_W_V80)
elif _S18A_LONG_ACTIVE:
    _W_PUB, _W_H1P, _W_OURS = 0.65, 0.0, 0.35
else:
    _W_PUB, _W_H1P, _W_OURS = 0.50, 0.0, 0.50
OURS_BUNDLE = _swap_to_ours(_ORIG_V1_BUNDLE)"""
    assert body10.count(old_bind) == 1
    body10 = body10.replace(old_bind, new_bind, 1)

    # 3. Primary 3-way ensemble with zero-param affine scale alignment on neural_cos/neural_fp (preserves parallax_physical -0.012 / +0.003 calibration!)
    old_ens_p = (
        "    _a['neural_score'] = 0.5 * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "    _a['neural_cos'] = 0.5 * _a['neural_cos'] + 0.5 * _b['neural_cos'].fillna(0.0)\n"
        "    _a['neural_fp'] = 0.5 * _a['neural_fp'] + 0.5 * _b['neural_fp'].fillna(0.0)\n"
        "    _a['neural_std'] = 0.5 * _a['neural_std'] + 0.5 * _b['neural_std'].fillna(0.0)\n"
        "    _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "    _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "    print('ENSEMBLE primary neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    new_ens_p = (
        "    def _align_to_ref(_s, _ref):\n"
        "        _gs = _s.groupby(level=0)\n"
        "        _gr = _ref.groupby(level=0)\n"
        "        _sz = (_s - _gs.transform('mean')) / _gs.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)\n"
        "        return _gr.transform('mean') + _gr.transform(lambda x: x.std(ddof=0)) * _sz\n"
        "    if _S19_H1P_ACTIVE:\n"
        "        run_stage([sys.executable, Path(S19_H1P_BUNDLE) / 's19_h1p_scores.py', S19_H1P_BUNDLE, 's19_h1p_model.pt',\n"
        "                   ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'effective_query_spectra.parquet',\n"
        "                   ROOT / 'neural_s19_h1p.parquet', 'cuda', _S19_H1P_SHA],\n"
        "                  ROOT / 'submission_neural_s19_h1p.log', 'Neural scorer · S19-H1P primary')\n"
        "        _c = _pd.read_parquet(ROOT / 'neural_s19_h1p.parquet').set_index(['molecule_id', 'smiles']).reindex(_a.index)\n"
        "        _w_ref = max(_W_PUB + _W_OURS, 1e-6)\n"
        "        _ref_cos = (_W_PUB * _a['neural_cos'].astype(float).fillna(0.0) + _W_OURS * _b['neural_cos'].astype(float).fillna(0.0)) / _w_ref\n"
        "        _ref_fp = (_W_PUB * _a['neural_fp'].astype(float).fillna(0.0) + _W_OURS * _b['neural_fp'].astype(float).fillna(0.0)) / _w_ref\n"
        "        _c_cos_al = _align_to_ref(_c['neural_cos'].astype(float).fillna(0.0), _ref_cos)\n"
        "        _c_fp_al = _align_to_ref(_c['neural_fp'].astype(float).fillna(0.0), _ref_fp)\n"
        "        _a['neural_score'] = _W_PUB * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + _W_H1P * _z_norm(_c['neural_score'].astype(float).fillna(0.0)) + _W_OURS * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "        _a['neural_cos'] = _W_PUB * _a['neural_cos'] + _W_H1P * _c_cos_al + _W_OURS * _b['neural_cos'].fillna(0.0)\n"
        "        _a['neural_fp'] = _W_PUB * _a['neural_fp'] + _W_H1P * _c_fp_al + _W_OURS * _b['neural_fp'].fillna(0.0)\n"
        "        _a['neural_std'] = _W_PUB * _a['neural_std'] + _W_H1P * _c['neural_std'].fillna(0.0) + _W_OURS * _b['neural_std'].fillna(0.0)\n"
        "        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool) & _c['neural_ok'].fillna(False).astype(bool)\n"
        "        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "        _rec_p = Path('/kaggle/working/000-s19-h1p-receipt.json')\n"
        "        _rec_d = json.loads(_rec_p.read_text(encoding='utf-8')) if _rec_p.is_file() else {}\n"
        "        _rec_d.update(status='applied', scale_aligned_cos_fp=True, primary_rows=int(len(_a)), primary_ok_mols=int(_c.reset_index().groupby('molecule_id')['neural_ok'].first().sum()), primary_fp_std=round(float(_a.loc[_a['neural_ok'], 'neural_fp'].std()), 5))\n"
        "        _rec_p.write_text(json.dumps(_rec_d, indent=2), encoding='utf-8')\n"
        "        print(f'ENSEMBLE primary neural = {_W_PUB:.2f}*z(long={_S18A_LONG_ACTIVE}) + {_W_H1P:.2f}*z(S19-H1P,fp_aligned) + {_W_OURS:.2f}*z(v80)', flush=True)\n"
        "    else:\n"
        "        _a['neural_score'] = _W_PUB * _z_norm(_a['neural_score'].astype(float).fillna(0.0)) + _W_OURS * _z_norm(_b['neural_score'].astype(float).fillna(0.0))\n"
        "        _a['neural_cos'] = _W_PUB * _a['neural_cos'] + _W_OURS * _b['neural_cos'].fillna(0.0)\n"
        "        _a['neural_fp'] = _W_PUB * _a['neural_fp'] + _W_OURS * _b['neural_fp'].fillna(0.0)\n"
        "        _a['neural_std'] = _W_PUB * _a['neural_std'] + _W_OURS * _b['neural_std'].fillna(0.0)\n"
        "        _a['neural_ok'] = _a['neural_ok'].astype(bool) & _b['neural_ok'].fillna(False).astype(bool)\n"
        "        _a.reset_index().to_parquet(ROOT / 'neural_candidate_features.parquet', index=False)\n"
        "        print(f'ENSEMBLE primary neural = {_W_PUB:.2f}*z(long={_S18A_LONG_ACTIVE}) + {_W_OURS:.2f}*z(v80)', flush=True)"
    )
    assert body10.count(old_ens_p) == 1
    body10 = body10.replace(old_ens_p, new_ens_p, 1)

    # 4. Outsider 3-way ensemble + write final status='applied' receipt!
    old_ens_o = (
        "        _oa['neural_score'] = 0.5 * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + 0.5 * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "        _oa['neural_cos'] = 0.5 * _oa['neural_cos'] + 0.5 * _ob['neural_cos'].fillna(0.0)\n"
        "        _oa['neural_fp'] = 0.5 * _oa['neural_fp'] + 0.5 * _ob['neural_fp'].fillna(0.0)\n"
        "        _oa['neural_std'] = 0.5 * _oa['neural_std'] + 0.5 * _ob['neural_std'].fillna(0.0)\n"
        "        _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "        _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "        print('ENSEMBLE outsider neural = 0.5*z(public) + 0.5*z(ours)', flush=True)"
    )
    new_ens_o = (
        "        if _S19_H1P_ACTIVE:\n"
        "            run_stage([sys.executable, Path(S19_H1P_BUNDLE) / 's19_h1p_scores.py', S19_H1P_BUNDLE, 's19_h1p_model.pt',\n"
        "                       ROOT / 'outsider_evidence.parquet', ROOT / 'effective_query_spectra.parquet',\n"
        "                       ROOT / 'outsider_s19_h1p.parquet', 'cuda', _S19_H1P_SHA],\n"
        "                      ROOT / 'outsiders_neural_s19_h1p.log', 'Neural scorer · S19-H1P outsiders', quiet=True)\n"
        "            _oc = _pd.read_parquet(ROOT / 'outsider_s19_h1p.parquet').set_index(['molecule_id', 'smiles']).reindex(_oa.index)\n"
        "            _w_oref = max(_W_PUB + _W_OURS, 1e-6)\n"
        "            _oref_cos = (_W_PUB * _oa['neural_cos'].astype(float).fillna(0.0) + _W_OURS * _ob['neural_cos'].astype(float).fillna(0.0)) / _w_oref\n"
        "            _oref_fp = (_W_PUB * _oa['neural_fp'].astype(float).fillna(0.0) + _W_OURS * _ob['neural_fp'].astype(float).fillna(0.0)) / _w_oref\n"
        "            _oc_cos_al = _align_to_ref(_oc['neural_cos'].astype(float).fillna(0.0), _oref_cos)\n"
        "            _oc_fp_al = _align_to_ref(_oc['neural_fp'].astype(float).fillna(0.0), _oref_fp)\n"
        "            _oa['neural_score'] = _W_PUB * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + _W_H1P * _z_norm(_oc['neural_score'].astype(float).fillna(0.0)) + _W_OURS * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "            _oa['neural_cos'] = _W_PUB * _oa['neural_cos'] + _W_H1P * _oc_cos_al + _W_OURS * _ob['neural_cos'].fillna(0.0)\n"
        "            _oa['neural_fp'] = _W_PUB * _oa['neural_fp'] + _W_H1P * _oc_fp_al + _W_OURS * _ob['neural_fp'].fillna(0.0)\n"
        "            _oa['neural_std'] = _W_PUB * _oa['neural_std'] + _W_H1P * _oc['neural_std'].fillna(0.0) + _W_OURS * _ob['neural_std'].fillna(0.0)\n"
        "            _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool) & _oc['neural_ok'].fillna(False).astype(bool)\n"
        "            _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "            _rec_p = Path('/kaggle/working/000-s19-h1p-receipt.json')\n"
        "            _rec_d = json.loads(_rec_p.read_text(encoding='utf-8')) if _rec_p.is_file() else {}\n"
        "            _rec_d.update(status='applied', primary_rows=int(len(_a)), outsider_rows=int(len(_oa)), primary_ok_mols=int(_c.reset_index().groupby('molecule_id')['neural_ok'].first().sum()), outsider_ok_mols=int(_oc.reset_index().groupby('molecule_id')['neural_ok'].first().sum()))\n"
        "            _rec_p.write_text(json.dumps(_rec_d, indent=2), encoding='utf-8')\n"
        "            print(f'ENSEMBLE outsider neural = {_W_PUB:.2f}*z(long={_S18A_LONG_ACTIVE}) + {_W_H1P:.2f}*z(S19-H1P) + {_W_OURS:.2f}*z(v80)', flush=True)\n"
        "        else:\n"
        "            _oa['neural_score'] = _W_PUB * _z_norm(_oa['neural_score'].astype(float).fillna(0.0)) + _W_OURS * _z_norm(_ob['neural_score'].astype(float).fillna(0.0))\n"
        "            _oa['neural_cos'] = _W_PUB * _oa['neural_cos'] + _W_OURS * _ob['neural_cos'].fillna(0.0)\n"
        "            _oa['neural_fp'] = _W_PUB * _oa['neural_fp'] + _W_OURS * _ob['neural_fp'].fillna(0.0)\n"
        "            _oa['neural_std'] = _W_PUB * _oa['neural_std'] + _W_OURS * _ob['neural_std'].fillna(0.0)\n"
        "            _oa['neural_ok'] = _oa['neural_ok'].astype(bool) & _ob['neural_ok'].fillna(False).astype(bool)\n"
        "            _oa.reset_index().to_parquet(ROOT / 'outsider_neural_features.parquet', index=False)\n"
        "            print(f'ENSEMBLE outsider neural = {_W_PUB:.2f}*z(long={_S18A_LONG_ACTIVE}) + {_W_OURS:.2f}*z(v80)', flush=True)"
    )
    assert body10.count(old_ens_o) == 1
    body10 = body10.replace(old_ens_o, new_ens_o, 1)

    ast.parse(body10)
    b_bytes = body10.encode("utf-8")
    b_sha = hashlib.sha256(b_bytes).hexdigest()
    b_b85 = base64.b85encode(lzma.compress(b_bytes)).decode("ascii")

    c10_new = (
        f"# Upstream V66AG code cell 8 (S19: {w_long:.2f}*z(long) + {w_h1p:.2f}*z(S19-H1P) + {w_v80:.2f}*z(v80)), stored losslessly.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_8_s19', 'exec'), globals())\n"
    )
    ast.parse(c10_new)
    return c10_new


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True, help="Path to S19-H1P .pt checkpoint to stage")
    ap.add_argument("--cfg", type=str, default=str(ROOT / "experiments/s19-h1p-v1/config.json"))
    ap.add_argument("--w-long", type=float, default=0.45)
    ap.add_argument("--w-h1p", type=float, default=0.40)
    ap.add_argument("--w-v80", type=float, default=0.15)
    args = ap.parse_args()

    src_nb_path = SRC_S12B_DIR / "casmi26-s12b-v7-s2base-flare-safe.ipynb"
    src_sha = sha256_file(src_nb_path)
    assert src_sha == EXPECTED_S12B_NB_SHA, f"S12b source SHA mismatch: {src_sha} != {EXPECTED_S12B_NB_SHA}"

    ckpt_sha, ds_info = stage_s19_dataset_bundle(Path(args.ckpt), Path(args.cfg))

    DST_NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(src_nb_path.read_text(encoding="utf-8"))
    meta = json.loads((SRC_S12B_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert len(orig_outer) == 39

    c10_new = patch_outer_cell_10_s19(
        orig_outer[10],
        expected_h1p_sha=ckpt_sha,
        w_long=args.w_long,
        w_h1p=args.w_h1p,
        w_v80=args.w_v80,
    )
    nb["cells"][10]["source"] = [l + "\n" for l in c10_new.splitlines()]

    # Strict static invariant: ALL 38 other outer cells BIT-EXACT UNTOUCHED!
    for idx in range(len(orig_outer)):
        if idx == 10:
            continue
        assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"

    full_nb_txt = json.dumps(nb)
    for forbidden in ("dreamsfp", "dreamsnx", "wave10_pubchem_d2_dnx", "wave8_fiora_flare", "wave9_", "pc_d2_emb"):
        assert forbidden not in full_nb_txt, f"Forbidden token found in S19 notebook: {forbidden}"
    assert "wave7_safe_residual" in "".join(nb["cells"][37]["source"])

    out_nb = DST_NB_DIR / "casmi26-s19-s12b-long-h1p-v80.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    new_ds = list(meta["dataset_sources"])
    assert len(new_ds) == 20
    for slug in ("ahmedberatozer/casmi26-spectrum-model-long", "intoxicatinglips/casmi26-s19-h1p"):
        if slug not in new_ds:
            new_ds.append(slug)
    assert len(new_ds) == 22 and len(new_ds) <= 50

    meta["id"] = "intoxicatinglips/casmi26-s19-s12b-long-h1p-v80"
    meta["title"] = "CASMI26 S19 S12b Long H1P v80"
    meta["code_file"] = "casmi26-s19-s12b-long-h1p-v80.ipynb"
    meta["dataset_sources"] = new_ds
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False and meta["is_private"] is True
    (DST_NB_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    summary = {
        "candidate": "S19",
        "parent": "S12b (0.526)",
        "parent_nb_sha256": src_sha,
        "notebook": str(out_nb),
        "nb_sha256": sha256_file(out_nb),
        "n_outer_cells": len(nb["cells"]),
        "changed_outer_cells": [10],
        "n_datasets": len(new_ds),
        "added_datasets": ["ahmedberatozer/casmi26-spectrum-model-long", "intoxicatinglips/casmi26-s19-h1p"],
        "weights": {"w_long": args.w_long, "w_h1p": args.w_h1p, "w_v80": args.w_v80},
        "expected_long_sha": EXPECTED_LONG_SHA,
        "expected_h1p_sha": ckpt_sha,
        "dataset_bundle": ds_info,
    }
    (DST_NB_DIR / "staging_receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[S19 STAGED OK - LOCAL ONLY]:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
