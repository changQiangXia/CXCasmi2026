#!/usr/bin/env python3
"""Stage `S33b-Pure0531-AdaptiveR1` Production Notebook (`casmi26-s33b-pure0531-adaptive-r1.ipynb`).

Architecture (Codex `cdx(max)` Strong GO Spec — Zero Upstream B1/B2 Risk!):
  - Base `Outer[7]` (`FROZEN_B64`): **100.000% BYTE-IDENTICAL** to live-verified `0.531` `S28b`
    (`casmi26-s28b-0531-s20-g4.ipynb`, stock `Frozen[34]` `pc_runner.py` with `4.0h` timeout,
    untouched `Frozen[40]`, untouched `Frozen[43]` PubChem promotion gate — ZERO `B1/B2`!).
  - `Outer[37]` (`_E160_CELL35_Z`): Upgrades `_s31a_score_d2_dnx_top25` to pure standalone downstream
    `_s33b_score_d2_dnx_top25`:
      * NEVER reads or requires `pc_d2_logits.npz` or `pc_d2_emb.npz`.
      * Reads strictly `/kaggle/working/effective_query_spectra.parquet` with full schema, null,
        string-normalization collision, coverage, and per-spectrum validation (`spectra[:16]`).
      * Pins ALL 4 artifact SHAs (`wave10_pubchem_d2_dnx.py` loaded in-memory raw-byte SHA-256 +
        `exec(compile(...))`, `dreamsfp_d2.pt`, `dreamsnx_s1_15k_seed42.pt`, `dreamsnx_s1_15k_seed1337.pt`,
        `fp_bits.npy` 10,226 bits) and asserts unique asset resolution (`len == 1`).
      * Verifies `casmi`/`casmi.*` module identities and `sys.path` exact restoration across both
        D2 inference and candidate fingerprinting.
      * Unconditional `finally:` GPU + memory cleanup with CUDA memory telemetry before `Outer[42]`.
      * Fail-closed pre-`Outer[37]` `submission.csv` byte restoration on outer fusion error.
  - `Outer[0..6]`, `Outer[8..36]`, `Outer[38..42]`, `Outer[43]` (`S33-AdaptiveR1` trusted loader),
    and `Outer[44]` (V66AG Proof Cell): **100.000% BYTE-IDENTICAL** to verified `S33a`!
  - Reuses the exact same 8-file zero-bytecode `intoxicatinglips/casmi26-s33-meta` dataset!
  - Total serialized `.ipynb` strictly asserted `< 990,000` bytes!
  - Strictly read-only on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import sys
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA

S28B_NB = ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4/casmi26-s28b-0531-s20-g4.ipynb"
EXPECTED_S28B_SHA = "30730b244d0056d4e0d97e1416946a811128e3ac81034f637f8f683b59fd9c7b"

S33A_DIR = ROOT / "notebooks/submission/candidate-s33-adaptive-r1"
S33A_NB = S33A_DIR / "casmi26-s33-adaptive-r1.ipynb"
EXPECTED_S33A_SHA = "745dd87f9a83518a8cbcee9d676500aa1a74a7e88859141113323bcb4be011cf"

DST_DIR = ROOT / "notebooks/submission/candidate-s33b-pure0531-adaptive-r1"
DST_NB_NAME = "casmi26-s33b-pure0531-adaptive-r1.ipynb"
MAX_IPYNB_BYTES = 990_000

S33B_D2DNX_FUNC_SRC = r'''
def _s33b_score_d2_dnx_top25(_root, _target_cands_by_mid, _dev, _is_rerun=False, _sub_mids=None):
    """S33b pure-downstream standalone R2(D2+DNX) scorer on exact current Top-25 candidates.
    ZERO upstream B1/B2 dependency: NEVER reads or requires upstream D2 cache files.
    Reads strictly `/kaggle/working/effective_query_spectra.parquet`, pins all asset SHAs,
    enforces exact `casmi` & `sys.path` isolation, and releases GPU memory unconditionally in `finally`.
    """
    import gc as _s31gc, glob as _s31g, hashlib as _s31h, math as _s31m, os as _s31o, sys as _s31s, time as _s31t, types as _s31ty
    from pathlib import Path as _s31P
    import numpy as _s31np, pandas as _s31pd, torch as _s31torch

    _t0 = _s31t.time()
    _EXP_W10_SHA = 'c5b19e4f86c90661869acf37a41a776cd385e1d87d8ffb98564444ddfddf7ae8'
    _EXP_D2_SHA = '262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6'
    _EXP_DNX42_SHA = 'd0bdadc96e89abdf83f3d9ef5e61e550ac76ba9193fdc495c5d83eead444289f'
    _EXP_DNX13_SHA = '5e76330ad738f8069899c439ba6d026feab7ebaa117de26961b82a52c4361f8a'
    _EXP_BITS_SHA = 'c3869e86449d6fed6e79e9655f8a7d35bd55c3138ecddfc1dae5072627e78677'
    _REQ_COLS = (
        'molecule_id', 'ms2_mzs', 'ms2_normalized_intensities',
        'adduct', 'ionization_mode', 'precursor_mz', 'collision_energy_ev',
    )

    _rec = dict(
        mode='s33b_standalone_r2_d2dnx_w030_common5',
        s33b_standalone_d2=True,
        d2_source='standalone_effective_query_spectra',
        status='init',
        weight=0.30,
        min_common=5,
        n_target_mols=len(_target_cands_by_mid),
        n_eff_mols=0,
        n_spectra_mols=0,
        n_d2_scored=0,
        n_dnx_scored=0,
        n_combined_valid=0,
        n_nan_scores=0,
        n_unscored_current_cands=0,
        n_parse_fail_smiles=0,
        n_skipped_bad_spectra=0,
        n_skipped_missing_eff=0,
        n_skipped_low_common=0,
        n_skipped_zero_disp=0,
        cache_sha_ok=False,
        emb_align_ok=False,
        casmi_isolation_ok=False,
    )
    if not _target_cands_by_mid:
        _rec['status'] = 'no_target_mols'
        return {}, {}, {}, _rec

    _is_cuda = str(_dev).startswith('cuda') and _s31torch.cuda.is_available()
    _cuda_mem = {}
    if _is_cuda:
        _cuda_mem['alloc_before_mb'] = round(_s31torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
        _cuda_mem['reserved_before_mb'] = round(_s31torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)

    def _resolve_unique(_aname, _env_k, _glob_pat, _want_dir=False):
        _ov = _s31o.environ.get(_env_k, '').strip()
        if _ov:
            _parts = [x.strip() for x in _ov.split(_s31o.pathsep) if x.strip()]
            if len(_parts) != 1:
                raise RuntimeError(f'S33b Outer37 expected unique asset for {_aname} via {_env_k}, got {len(_parts)}: {_parts}')
            _p = _s31P(_parts[0])
            if (_want_dir and not _p.is_dir()) or ((not _want_dir) and not _p.is_file()):
                raise FileNotFoundError(f'S33b Outer37 env {_env_k} missing {_aname}: {_p}')
            return _p
        _hits = sorted(_s31g.glob(_glob_pat, recursive=True))
        _hits = [h for h in _hits if (_s31P(h).is_dir() if _want_dir else _s31P(h).is_file())]
        if not _hits:
            raise FileNotFoundError(f'S33b Outer37 missing asset {_aname} (pattern={_glob_pat})')
        if len(_hits) != 1:
            raise RuntimeError(f'S33b Outer37 expected unique asset for {_aname}, found {len(_hits)}: {_hits}')
        return _s31P(_hits[0])

    def _snap_casmi():
        return (
            {k: id(v) for k, v in _s31s.modules.items() if k == 'casmi' or k.startswith('casmi.')},
            list(_s31s.path),
        )

    # 1. Resolve & strictly SHA-pin ALL 6 assets (zero cache-file reads!)
    _w10_p = _resolve_unique('wave10_pubchem_d2_dnx.py', 'S33B_W10_MOD', '/kaggle/input/**/wave10_pubchem_d2_dnx.py')
    _d2_p = _resolve_unique('dreamsfp_d2.pt', 'S33B_D2_PT', '/kaggle/input/**/dreamsfp_d2.pt')
    _s42_p = _resolve_unique('dreamsnx_s1_15k_seed42.pt', 'S33B_DNX42_PT', '/kaggle/input/**/dreamsnx_s1_15k_seed42.pt')
    _s13_p = _resolve_unique('dreamsnx_s1_15k_seed1337.pt', 'S33B_DNX1337_PT', '/kaggle/input/**/dreamsnx_s1_15k_seed1337.pt')
    _v4_p = _resolve_unique('casmi26-v4b-models/code', 'S33B_V4CODE', '/kaggle/input/**/casmi26-v4b-models/code', _want_dir=True)
    _bits_p = _resolve_unique('casmi26-v2-pool/fp_bits.npy', 'S33B_FP_BITS', '/kaggle/input/**/casmi26-v2-pool/fp_bits.npy')

    _eff_ov = _s31o.environ.get('S33B_EFF_SPEC_PQ', '').strip()
    _eff_p = _s31P(_eff_ov) if _eff_ov else (_s31P(_root) / 'effective_query_spectra.parquet')
    if not _eff_p.is_file():
        raise FileNotFoundError(f'S33b Outer37 missing effective_query_spectra.parquet: {_eff_p}')

    _w10_raw = _w10_p.read_bytes()
    _w10_sha = _s31h.sha256(_w10_raw).hexdigest()
    if _w10_sha != _EXP_W10_SHA:
        raise ValueError(f'wave10_pubchem_d2_dnx.py SHA mismatch: {_w10_sha} != {_EXP_W10_SHA}')

    _bits_sha = _s31h.sha256(_bits_p.read_bytes()).hexdigest()
    if _bits_sha != _EXP_BITS_SHA:
        raise ValueError(f'fp_bits.npy SHA mismatch: {_bits_sha} != {_EXP_BITS_SHA}')
    _bits = _s31np.load(str(_bits_p))
    _nbits = len(_bits)
    if _nbits != 10226:
        raise ValueError(f'Expected 10226 fp_bits, got {_nbits}')

    # Load wave10 module in-memory from verified raw bytes (100% immune to .pyc poisoning!)
    _w10_mod = _s31ty.ModuleType('_s33b_wave10_mod')
    _w10_mod.__file__ = str(_w10_p)
    exec(compile(_w10_raw.decode('utf-8'), str(_w10_p), 'exec'), _w10_mod.__dict__)
    _rec['wave10_sha256'] = _w10_sha
    _rec['fp_bits_sha256'] = _bits_sha

    # 2. Read & strictly validate `/kaggle/working/effective_query_spectra.parquet`
    _edf = _s31pd.read_parquet(str(_eff_p))
    _missing_cols = [c for c in _REQ_COLS if c not in _edf.columns]
    if _missing_cols:
        raise ValueError(f'effective_query_spectra.parquet missing required columns: {_missing_cols}')
    if _edf['molecule_id'].isna().any():
        raise ValueError('effective_query_spectra.parquet contains null molecule_id values!')

    # Reject any non-string-normalizable molecule_id collisions (e.g. int 1 vs str "1")
    _raw_by_str = {}
    for _rv in _edf['molecule_id'].tolist():
        _sv = str(_rv).strip()
        if not _sv:
            raise ValueError('effective_query_spectra.parquet contains empty molecule_id!')
        _prev = _raw_by_str.get(_sv)
        if _prev is None:
            _raw_by_str[_sv] = (_rv, type(_rv))
        elif _prev != (_rv, type(_rv)):
            raise ValueError(f'Non-string-normalizable molecule_id collision for {_sv!r}: {_prev} vs {(_rv, type(_rv))}')

    _edf = _edf.copy()
    _edf['_mid_str'] = _edf['molecule_id'].astype(str).str.strip()
    _eff_mids_order = list(dict.fromkeys(_edf['_mid_str'].tolist()))
    _eff_id_set = set(_eff_mids_order)
    _tgt_id_set = {str(m) for m in _target_cands_by_mid.keys()}
    _rec['n_eff_mols'] = len(_eff_id_set)

    if _sub_mids is not None:
        _sub_set = {str(m) for m in _sub_mids}
        if not (_eff_id_set <= _sub_set):
            raise ValueError(f'effective_query_spectra has IDs not in submission: {sorted(_eff_id_set - _sub_set)[:5]}')
        if _is_rerun and _eff_id_set != _sub_set:
            raise ValueError(f'Rerun effective_query_spectra IDs mismatch submission: eff={len(_eff_id_set)} sub={len(_sub_set)}')

    _missing_tgts = sorted(_tgt_id_set - _eff_id_set)
    if _missing_tgts:
        _rec['n_skipped_missing_eff'] = len(_missing_tgts)
        if not _is_rerun:
            raise ValueError(f'Smoke effective_query_spectra missing {len(_missing_tgts)} target IDs: {_missing_tgts[:5]}')

    # Preserve exact parquet row order & molecule order via groupby(..., sort=False), applying spectra[:16]
    _spectra_by_mid = {}
    for _mid_s, _sub in _edf.groupby('_mid_str', sort=False):
        if _mid_s not in _tgt_id_set:
            continue
        _specs = []
        _bad_mol = False
        for _r in _sub.itertuples(index=False):
            if len(_specs) >= 16:
                break
            try:
                _mz = _s31np.asarray(_r.ms2_mzs, dtype=_s31np.float64)
                _it = _s31np.asarray(_r.ms2_normalized_intensities, dtype=_s31np.float64)
                _prec = float(_r.precursor_mz)
                _ad = _r.adduct
                _im = _r.ionization_mode
                if (
                    _mz.ndim != 1 or _it.ndim != 1 or len(_mz) == 0 or len(_mz) != len(_it)
                    or not bool(_s31np.all(_s31np.isfinite(_mz)))
                    or not bool(_s31np.all(_s31np.isfinite(_it)))
                    or not _s31m.isfinite(_prec) or _prec <= 0.0
                    or not isinstance(_ad, str) or not _ad.strip()
                    or _im not in ('positive', 'negative')
                ):
                    _bad_mol = True
                    break
                _ce = _r.collision_energy_ev
                _ce_arr = _s31np.atleast_1d(_s31np.asarray(_ce, dtype=float)) if _ce is not None else _s31np.zeros(0, dtype=float)
                _ce_arr = _ce_arr[_s31np.isfinite(_ce_arr)]
                _specs.append(dict(
                    mz=_mz,
                    it=_it,
                    mode=(1 if _im == 'positive' else -1),
                    adduct=_ad,
                    prec=_prec,
                    ce=(float(_ce_arr.mean()) if len(_ce_arr) else _s31np.nan),
                    ce_n=(int(len(_ce_arr)) if len(_ce_arr) else 1),
                ))
            except Exception:
                _bad_mol = True
                break
        if _bad_mol or not _specs:
            _rec['n_skipped_bad_spectra'] += 1
            if not _is_rerun:
                raise ValueError(f'Malformed or empty spectra for molecule {_mid_s}')
            continue
        _spectra_by_mid[_mid_s] = _specs

    _rec['n_spectra_mols'] = len(_spectra_by_mid)
    if not _spectra_by_mid:
        if not _is_rerun:
            raise ValueError('No valid spectra built from effective_query_spectra.parquet!')
        _rec['status'] = 'no_valid_spectra'
        return {}, {}, {}, _rec

    _ad42 = _ad13 = _fps = _me42 = _me13 = _z_by_mid = _emb_by_mid = None
    _se42_map = _se13_map = _cat_e = _et = _bt = None
    try:
        # 3. Standalone DreamsFP-D2 GPU inference with strict `casmi` & `sys.path` isolation
        _dtype_ov = None
        if _s31o.environ.get('S33B_FORCE_FP16', '').strip() in ('1', 'true', 'True') and _is_cuda:
            _dtype_ov = _s31torch.float16

        _cs0, _ps0 = _snap_casmi()
        try:
            _z_by_mid, _emb_by_mid, _d2_meta = _w10_mod.compute_d2_logits_and_embeddings(
                _spectra_by_mid,
                _d2_p,
                _v4_p,
                device=str(_dev),
                batch_size=32,
                expected_sha=_EXP_D2_SHA,
                dtype_override=_dtype_ov,
            )
        finally:
            _cs1, _ps1 = _snap_casmi()
            if _cs1 != _cs0 or _ps1 != _ps0:
                raise RuntimeError(f'casmi/sys.path leaked after D2 inference: casmi_eq={_cs1 == _cs0}, path_eq={_ps1 == _ps0}')

        if _d2_meta.get('d2_sha256') != _EXP_D2_SHA:
            raise ValueError(f'DreamsFP-D2 SHA mismatch in meta: {_d2_meta}')
        if int(_d2_meta.get('max_peaks', -1)) != 100:
            raise ValueError(f'Unexpected D2 max_peaks: {_d2_meta}')
        _recipe = _d2_meta.get('recipe') or {}
        if _is_cuda:
            if not (_recipe.get('fourier_fp32') is True and _recipe.get('attn_fp32') is True and _recipe.get('attn_fp32_trained') is False):
                raise ValueError(f'Unexpected D2 precision recipe on CUDA: {_recipe}')
            if (_dtype_ov == _s31torch.float16 or not _s31torch.cuda.is_bf16_supported()) and _d2_meta.get('autocast') != 'torch.float16':
                raise ValueError(f'Expected torch.float16 autocast on T4/FP16, got {_d2_meta.get("autocast")}')

        if set(_z_by_mid.keys()) != set(_emb_by_mid.keys()) or set(_z_by_mid.keys()) != set(_spectra_by_mid.keys()):
            raise ValueError(f'D2 z/emb/spectra key mismatch: z={len(_z_by_mid)} emb={len(_emb_by_mid)} spec={len(_spectra_by_mid)}')
        for _mk_i in _spectra_by_mid.keys():
            _zv = _z_by_mid[_mk_i]
            _ev = _emb_by_mid[_mk_i]
            if _zv.shape != (_nbits,) or not bool(_s31np.all(_s31np.isfinite(_zv))):
                raise ValueError(f'Invalid z_d2 for {_mk_i}: shape={_zv.shape}')
            if _ev.ndim != 2 or _ev.shape[0] < 1 or _ev.shape[1] != 2048 or _ev.dtype != _s31np.float16 or not bool(_s31np.all(_s31np.isfinite(_ev))):
                raise ValueError(f'Invalid emb_d2 for {_mk_i}: shape={_ev.shape}, dtype={_ev.dtype}')

        _rec['d2_meta'] = _d2_meta
        _rec['cache_sha_ok'] = True
        _rec['emb_align_ok'] = True

        # 4. Load 2-seed DreamsNX adapters with exact SHA verification
        _ad42, _sha42 = _w10_mod.load_dreams_nx_adapter(_s42_p, device=str(_dev), expected_sha=_EXP_DNX42_SHA)
        _ad13, _sha13 = _w10_mod.load_dreams_nx_adapter(_s13_p, device=str(_dev), expected_sha=_EXP_DNX13_SHA)
        _rec['dnx_sha256s'] = [_sha42, _sha13]

        _mids_ok = [m for m in _spectra_by_mid.keys() if m in _target_cands_by_mid]
        _uniq_smis = sorted({s for m in _mids_ok for s in _target_cands_by_mid[m] if s})
        _smi2i = {s: i for i, s in enumerate(_uniq_smis)}
        _fps = _s31np.zeros((len(_uniq_smis), _nbits), dtype=_s31np.float32)
        _valid = _s31np.zeros(len(_uniq_smis), dtype=bool)

        # 5. Compute candidate 10,226-bit fingerprints with strict `casmi` & `sys.path` isolation
        _cs2, _ps2 = _snap_casmi()
        try:
            with _w10_mod._isolated_v4_casmi(_v4_p):
                from casmi import chem as _v4chem
                for _i, _s in enumerate(_uniq_smis):
                    try:
                        _fp = _v4chem.raw_fingerprint(_s)
                        if _fp is not None:
                            _fps[_i] = _fp[_bits].astype(_s31np.float32)
                            _valid[_i] = True
                        else:
                            _rec['n_parse_fail_smiles'] += 1
                    except Exception:
                        _rec['n_parse_fail_smiles'] += 1
        finally:
            _cs3, _ps3 = _snap_casmi()
            if _cs3 != _cs2 or _ps3 != _ps2:
                raise RuntimeError(f'casmi/sys.path leaked after candidate fingerprinting: casmi_eq={_cs3 == _cs2}, path_eq={_ps3 == _ps2}')
        _rec['casmi_isolation_ok'] = True

        # 6. Encode unique Top-25 candidates + embeddings once per adapter (microbatched <=1024)
        _me42 = _s31np.zeros((len(_uniq_smis), _ad42.emb_dim), dtype=_s31np.float32)
        _me13 = _s31np.zeros((len(_uniq_smis), _ad13.emb_dim), dtype=_s31np.float32)
        with _s31torch.inference_mode():
            for _st in range(0, len(_uniq_smis), 1024):
                _bt = _s31torch.as_tensor(_fps[_st : _st + 1024], device=_dev, dtype=_s31torch.float32)
                _me42[_st : _st + 1024] = _ad42.encode_mol(_bt).float().cpu().numpy()
                _me13[_st : _st + 1024] = _ad13.encode_mol(_bt).float().cpu().numpy()
                _bt = None

            _se42_map, _se13_map = {}, {}
            if _mids_ok:
                _cat_e = _s31np.concatenate([_emb_by_mid[m].astype(_s31np.float32) for m in _mids_ok], axis=0)
                _offs = [0]
                for m in _mids_ok:
                    _offs.append(_offs[-1] + len(_emb_by_mid[m]))
                _se42_all, _se13_all = [], []
                for _st in range(0, len(_cat_e), 1024):
                    _et = _s31torch.as_tensor(_cat_e[_st : _st + 1024], device=_dev, dtype=_s31torch.float32)
                    _o42, _ = _ad42.encode_spec(_et)
                    _o13, _ = _ad13.encode_spec(_et)
                    _se42_all.append(_o42.float().cpu().numpy())
                    _se13_all.append(_o13.float().cpu().numpy())
                    _et = _o42 = _o13 = None
                _se42_cat = _s31np.concatenate(_se42_all, axis=0)
                _se13_cat = _s31np.concatenate(_se13_all, axis=0)
                for _mi, m in enumerate(_mids_ok):
                    _se42_map[m] = _se42_cat[_offs[_mi] : _offs[_mi + 1]]
                    _se13_map[m] = _se13_cat[_offs[_mi] : _offs[_mi + 1]]

        # 7. Exact Top-25 scoring + common>=5 & nonzero dispersion guard (ddof=0, NEVER impute!)
        _d2_out, _dnx_out, _comb_out = {}, {}, {}
        for _m in _mids_ok:
            _cs = _target_cands_by_mid[_m]
            _z64 = _z_by_mid[_m].astype(_s31np.float64)
            _se42 = _se42_map[_m]
            _se13 = _se13_map[_m]
            _d2d, _dnxd = {}, {}
            _seen_s = set()
            for _s in _cs:
                if not _s or _s in _seen_s:
                    continue
                _seen_s.add(_s)
                _ci = _smi2i.get(_s)
                if _ci is None or not _valid[_ci]:
                    _rec['n_unscored_current_cands'] += 1
                    continue
                _v_d2 = float(_fps[_ci].astype(_s31np.float64) @ _z64)
                _v_dnx = 0.5 * (float((_me42[_ci] @ _se42.T).mean()) + float((_me13[_ci] @ _se13.T).mean()))
                if _s31m.isfinite(_v_d2):
                    _d2d[_s] = _v_d2
                else:
                    _rec['n_nan_scores'] += 1
                if _s31m.isfinite(_v_dnx):
                    _dnxd[_s] = _v_dnx
                else:
                    _rec['n_nan_scores'] += 1
            if _d2d:
                _d2_out[_m] = _d2d
                _rec['n_d2_scored'] += 1
            if _dnxd:
                _dnx_out[_m] = _dnxd
                _rec['n_dnx_scored'] += 1

            _common = list(dict.fromkeys([s for s in _cs if s in _d2d and s in _dnxd]))
            if len(_common) < 5:
                _rec['n_skipped_low_common'] += 1
                continue
            _a_d2 = _s31np.array([_d2d[s] for s in _common], dtype=_s31np.float64)
            _a_dnx = _s31np.array([_dnxd[s] for s in _common], dtype=_s31np.float64)
            _sd_d2 = float(_a_d2.std())
            _sd_dnx = float(_a_dnx.std())
            if _sd_d2 <= 1e-9 or _sd_dnx <= 1e-9:
                _rec['n_skipped_zero_disp'] += 1
                continue
            _zd2 = (_a_d2 - float(_a_d2.mean())) / _sd_d2
            _zdnx = (_a_dnx - float(_a_dnx.mean())) / _sd_dnx
            _raw_c = 0.5 * (_zd2 + _zdnx)
            _sd_c = float(_raw_c.std())
            if _sd_c <= 1e-9:
                _rec['n_skipped_zero_disp'] += 1
                continue
            _zc = (_raw_c - float(_raw_c.mean())) / _sd_c
            _comb_out[_m] = {s: float(v) for s, v in zip(_common, _zc)}
            _rec['n_combined_valid'] += 1

        _rec['status'] = 'applied'
        _rec['secs'] = round(_s31t.time() - _t0, 2)
        return _d2_out, _dnx_out, _comb_out, _rec
    finally:
        _ad42 = _ad13 = _fps = _me42 = _me13 = _z_by_mid = _emb_by_mid = None
        _se42_map = _se13_map = _cat_e = _et = _bt = None
        _s31gc.collect()
        if _is_cuda:
            _s31torch.cuda.synchronize()
            _s31torch.cuda.empty_cache()
            _cuda_mem['alloc_after_mb'] = round(_s31torch.cuda.memory_allocated() / (1024.0 * 1024.0), 2)
            _cuda_mem['reserved_after_mb'] = round(_s31torch.cuda.memory_reserved() / (1024.0 * 1024.0), 2)
            _cuda_mem['alloc_delta_mb'] = round(_cuda_mem['alloc_after_mb'] - _cuda_mem['alloc_before_mb'], 2)
            _rec['cuda_mem'] = _cuda_mem
'''


def patch_outer37_for_s33b(c37_src: str) -> str:
    """Replace `_s31a_score_d2_dnx_top25` inside Outer[37]'s compressed payload with standalone `_s33b_score_d2_dnx_top25`
    and add fail-closed pre-Outer[37] submission byte restoration on error.
    """
    m = re.search(r"(_E160_CELL35_Z\s*=\s*')([^']+)(')", c37_src)
    assert m is not None, "Could not locate _E160_CELL35_Z in Outer[37]!"
    inner = zlib.decompress(base64.b64decode(m.group(2))).decode("utf-8")

    # 1) Replace def _s31a_score_d2_dnx_top25 ... up to def _run_e143():
    start_tok = "def _s31a_score_d2_dnx_top25(_root, _target_cands_by_mid, _dev):"
    end_tok = "\n\ndef _run_e143():"
    i0 = inner.index(start_tok)
    i1 = inner.index(end_tok, i0)
    inner_new = inner[:i0] + S33B_D2DNX_FUNC_SRC.lstrip("\n") + inner[i1:]

    # 2) Capture pre-Outer[37] submission bytes at the start of _run_e143() for fail-closed restore on error
    old_sub_line = "    _sub_path = _root / 'submission.csv'\n"
    new_sub_line = (
        "    _sub_path = _root / 'submission.csv'\n"
        "    _pre_e160_bytes = _sub_path.read_bytes() if _sub_path.is_file() else None\n"
        "    _d2dnx_rec = {'status': 'not_reached'}\n"
    )
    assert inner_new.count(old_sub_line) == 1
    inner_new = inner_new.replace(old_sub_line, new_sub_line, 1)

    # 3) Update call site to _s33b_score_d2_dnx_top25 with _is_rerun & _sub_mids
    old_call = "_d2_out, _dnx_out, _d2dnx_comb_out, _d2dnx_rec = _s31a_score_d2_dnx_top25(_root, _d2dnx_targets, _dev)"
    new_call = (
        "_d2_out, _dnx_out, _d2dnx_comb_out, _d2dnx_rec = _s33b_score_d2_dnx_top25("
        "_root, _d2dnx_targets, _dev, _is_rerun=_is_rerun, _sub_mids=set(_sub_orig['molecule_id'].astype(str)))"
    )
    assert inner_new.count(old_call) == 1
    inner_new = inner_new.replace(old_call, new_call, 1)

    # 4) Update mode string and smoke assertions in Outer[37]
    old_mode = "'mode': 's31a_a1_plus_r2_d2dnx_w030', 'status': _audit['status'],"
    new_mode = "'mode': 's33b_pure0531_a1_plus_standalone_r2_d2dnx_w030', 'status': _audit['status'],"
    assert inner_new.count(old_mode) == 1
    inner_new = inner_new.replace(old_mode, new_mode, 1)

    old_smoke = (
        "            assert _d2dnx_rec.get('status') == 'applied', f'S31a D2+DNX smoke failed: {_d2dnx_rec}'\n"
        "            assert _d2dnx_rec.get('cache_sha_ok') is True and _d2dnx_rec.get('emb_align_ok') is True\n"
        "            assert int(_d2dnx_rec.get('n_d2_scored', 0)) == 12 and int(_d2dnx_rec.get('n_dnx_scored', 0)) == 12\n"
        "            assert int(_d2dnx_rec.get('n_nan_scores', -1)) == 0 and int(_d2dnx_rec.get('n_unscored_current_cands', -1)) == 0\n"
    )
    new_smoke = (
        "            assert _d2dnx_rec.get('status') == 'applied', f'S33b standalone D2+DNX smoke failed: {_d2dnx_rec}'\n"
        "            assert _d2dnx_rec.get('s33b_standalone_d2') is True\n"
        "            assert _d2dnx_rec.get('cache_sha_ok') is True and _d2dnx_rec.get('emb_align_ok') is True and _d2dnx_rec.get('casmi_isolation_ok') is True\n"
        "            assert int(_d2dnx_rec.get('n_d2_scored', 0)) == 12 and int(_d2dnx_rec.get('n_dnx_scored', 0)) == 12 and int(_d2dnx_rec.get('n_combined_valid', 0)) == 12\n"
        "            assert int(_d2dnx_rec.get('n_nan_scores', -1)) == 0 and int(_d2dnx_rec.get('n_unscored_current_cands', -1)) == 0 and int(_d2dnx_rec.get('n_skipped_bad_spectra', -1)) == 0\n"
    )
    assert inner_new.count(old_smoke) == 1
    inner_new = inner_new.replace(old_smoke, new_smoke, 1)

    # 5) Fail-closed pre-Outer[37] submission byte restore + failure receipt on outer except
    old_exc = (
        "    except Exception as _e:\n"
        "        import traceback as _tb\n"
        "        _tb.print_exc()\n"
        "        _audit['status'] = f'error: {repr(_e)}'\n"
        "        _audit['errors'] += 1\n"
        "        if not _is_rerun:\n"
        "            raise\n"
    )
    new_exc = (
        "    except Exception as _e:\n"
        "        import traceback as _tb\n"
        "        _tb.print_exc()\n"
        "        _audit['status'] = f'error: {repr(_e)}'\n"
        "        _audit['errors'] += 1\n"
        "        if _pre_e160_bytes is not None:\n"
        "            if (not _sub_path.is_file()) or (_sub_path.read_bytes() != _pre_e160_bytes):\n"
        "                _rtmp = _root / 'submission.e160_restore.tmp'\n"
        "                _rtmp.write_bytes(_pre_e160_bytes)\n"
        "                _ig_os.replace(_rtmp, _sub_path)\n"
        "                _audit['restored_pre_e160_sub'] = True\n"
        "        try:\n"
        "            (_root / '000-e160-s31a-d2dnx-receipt.json').write_text(_ig_json.dumps({\n"
        "                'mode': 's33b_pure0531_a1_plus_standalone_r2_d2dnx_w030',\n"
        "                'status': _audit['status'],\n"
        "                'restored_pre_e160_sub': bool(_audit.get('restored_pre_e160_sub', False)),\n"
        "                'd2dnx': _d2dnx_rec,\n"
        "            }, indent=2, sort_keys=True), encoding='utf-8')\n"
        "        except Exception:\n"
        "            pass\n"
        "        if not _is_rerun:\n"
        "            raise\n"
    )
    assert inner_new.count(old_exc) == 1
    inner_new = inner_new.replace(old_exc, new_exc, 1)

    # Static invariant checks on patched inner Outer[37]!
    assert "pc_d2_logits.npz" not in inner_new, "FATAL: pc_d2_logits.npz still referenced in S33b Outer[37]!"
    assert "pc_d2_emb.npz" not in inner_new, "FATAL: pc_d2_emb.npz still referenced in S33b Outer[37]!"
    assert "_s31a_score_d2_dnx_top25" not in inner_new, "Old cache-reading scorer still referenced!"
    ast.parse(inner_new)

    z_b64 = base64.b64encode(zlib.compress(inner_new.encode("utf-8"), level=9)).decode("ascii")
    patched_c37 = c37_src[: m.start(2)] + z_b64 + c37_src[m.end(2) :]
    ast.parse(patched_c37)
    return patched_c37


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA, "cv50_slates SHA mismatch!"
    assert sha256_file(S28B_NB) == EXPECTED_S28B_SHA, f"S28b SHA mismatch: {sha256_file(S28B_NB)}"
    assert sha256_file(S33A_NB) == EXPECTED_S33A_SHA, f"S33a SHA mismatch: {sha256_file(S33A_NB)}"

    nb_s28b = json.loads(S28B_NB.read_text(encoding="utf-8"))
    nb_s33a = json.loads(S33A_NB.read_text(encoding="utf-8"))
    nb_s33b = json.loads(S33A_NB.read_text(encoding="utf-8"))

    # 1) Replace ONLY Outer[7] with live-verified 0.531 S28b Outer[7] (100% byte-identical!)
    nb_s33b["cells"][7] = nb_s28b["cells"][7]

    # 2) Patch ONLY Outer[37] with pure standalone downstream _s33b_score_d2_dnx_top25
    c37_orig = "".join(nb_s33a["cells"][37]["source"])
    c37_new = patch_outer37_for_s33b(c37_orig)
    nb_s33b["cells"][37]["source"] = c37_new

    # 3) Hard byte-identity assertions on EVERY cell!
    assert len(nb_s33b["cells"]) == 45
    assert nb_s33b["cells"][7] == nb_s28b["cells"][7], "Outer[7] must equal live-verified 0.531 S28b!"
    for ci in range(45):
        if ci in (7, 37):
            continue
        assert nb_s33b["cells"][ci] == nb_s33a["cells"][ci], f"Cell {ci} unexpectedly differs from S33a!"
    assert "000-v66ag-proof.json" in "".join(nb_s33b["cells"][44]["source"])
    assert "_S33_EXPECTED_SHAS" in "".join(nb_s33b["cells"][43]["source"])

    # Verify Outer[7] inner frozen cells match S28b 100% (ZERO B1/B2/Frozen[40] DNX!)
    c7_s = "".join(nb_s33b["cells"][7]["source"])
    body7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7_s).group(1))).decode("utf-8")
    assert "pc_logits_gpu" not in body7 and "apply_wave10_pubchem_dnx" not in body7, "Upstream B2 leaked into Outer[7]!"

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst_nb_path = DST_DIR / DST_NB_NAME
    nb_bytes = (json.dumps(nb_s33b, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    assert len(nb_bytes) < MAX_IPYNB_BYTES, f"Staged S33b notebook too large: {len(nb_bytes)} >= {MAX_IPYNB_BYTES} B!"
    dst_nb_path.write_bytes(nb_bytes)
    dst_nb_sha = sha256_file(dst_nb_path)

    # 4) Write kernel-metadata.json (exact same 28 datasets as S33a, mounting intoxicatinglips/casmi26-s33-meta!)
    km_s33a = json.loads((S33A_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    km_s33b = dict(km_s33a)
    km_s33b["id"] = "intoxicatinglips/casmi26-s33b-pure0531-adaptive-r1"
    km_s33b["title"] = "CASMI26 S33b Pure0531 Adaptive R1"
    km_s33b["code_file"] = DST_NB_NAME
    km_s33b["enable_gpu"] = True
    km_s33b["enable_internet"] = False
    assert "intoxicatinglips/casmi26-s33-meta" in km_s33b["dataset_sources"]
    assert "ahmedberatozer/casmi26-dreamsfp-d2" in km_s33b["dataset_sources"]
    assert "intoxicatinglips/casmi26-wave10-dreamsnx" in km_s33b["dataset_sources"]
    assert len(km_s33b["dataset_sources"]) == 28
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(km_s33b, indent=2) + "\n", encoding="utf-8")

    # Verify zero bytecode in shared casmi26-s33-meta dir
    meta_dir = S33A_DIR / "casmi26-s33-meta"
    assert meta_dir.is_dir() and not list(meta_dir.rglob("*.pyc")) and not list(meta_dir.rglob("__pycache__"))

    manifest = dict(
        parent_s28b_outer7_sha256=EXPECTED_S28B_SHA,
        parent_s33a_sha256=EXPECTED_S33A_SHA,
        staged_nb_path=str(dst_nb_path),
        staged_nb_bytes=len(nb_bytes),
        headroom_under_990k_bytes=MAX_IPYNB_BYTES - len(nb_bytes),
        staged_nb_sha256=dst_nb_sha,
        n_cells=len(nb_s33b["cells"]),
        outer7_source="100% byte-identical to live-verified 0.531 S28b (NO B1/B2, NO Frozen[40] DNX!)",
        outer37_mode="s33b_pure0531_a1_plus_standalone_r2_d2dnx_w030",
        outer42_43_44="100% byte-identical to verified S33a",
        outer37_bytes=len(c37_new.encode("utf-8")),
        shared_meta_dataset="intoxicatinglips/casmi26-s33-meta",
        n_datasets=len(km_s33b["dataset_sources"]),
    )
    (DST_DIR / "s33b_staging_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
