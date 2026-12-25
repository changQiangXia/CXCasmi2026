#!/usr/bin/env python3
"""Wave 2 (Zero-D2, 42/42 Pure 0.532 Base) Notebook Builder (`build_wave2_nod2_nb.py`).

Built strictly on top of `control_cosmorin_0532_exact` (`59741605`, verified `0.532` Public LB!):
  - ALL 42/42 upstream cells + proof cell (43) are 100.000% BYTE-IDENTICAL to `0.532` (`export_neon17_s0=False`).
  - ZERO new dataset uploads, ZERO repack risk (reuses proven green `casmi26-s37-v12v14-bundle` +
    `casmi26-s55-residual-repack-producer` with 2xV12 + 1xV14(s42) + 2xS56-v2 + S38/S39 + BioNP-547k).
  - ZERO `DreamsFP-D2`, ZERO `V14-2seed-RRF`, ZERO `RejR1`.
  - Exact CLEAN_F0 (1,331 / 288 timsTOF) 0-leak verified Wave 2 upgrades (100% 0 FP, 5/5 Murcko folds):
      1. `w38=1.00`: Block 3 uses pure `S38` in R1 Parliament (while BioNP-547k top-12 retrieval retains `S38+S39`).
      2. `L3A_Mass`: Complete 14-adduct authoritative neutral mass + unsupervised calibrated `med_off` rescue
         (fail-closed: `|ppm0 - ctr| > 9.5` & `|ppm_j - ctr| <= 5.0` when polarity calibrated, else `>15.0 / <=7.0`).
      3. `L2_V11`: RAM-only `_v11_out` verifier on `lm < tau` Base-25 with strict `b_ig[0] - b_ig[j] < 0.0` (0s GPU).
      4. `L3B_All5`: Optional `lm >= tau` All-5-Paradigm same-mass override (`Fwd + S56 + S38 + JN4` AND strict
         `b_ig[0] - b_ig[j] < 0.0`, Base-25 only) with **RAM pre-filtering** so only ~5% eligible `lm >= tau`
         molecules enter the GPU queue (100% mathematically equivalent, zero timeout risk!).
      5. `NegAcid`: Physical deprotonatable-site Bayes guard on `neg_only` (blocks `acid>=1 -> acid==0`).
      6. `Guarded MASS-TOP8`: Ranks 2..8 stable partition (strict KEEP1, ONLY when `nm_ok` AND polarity calibrated).
"""
from __future__ import annotations

import ast
import base64
import copy
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
CTRL_DIR = ROOT / "experiments/s53_candidates/control_cosmorin_0532_exact"
CTRL_NB = CTRL_DIR / "casmi26-cosmorin-0-532-exact-control.ipynb"
CTRL_META = CTRL_DIR / "kernel-metadata.json"

V12_SHAS = [
    ("v12_xl_full_s42.pt", "3a8c2d4b1c8d8564b173bb8ab830ca918b296c1346742765cdd0933cae4e5e54"),
    ("v12_xl_full_s137.pt", "cbe97350cf1f7c61cea4958c754d314d25a19ebf7a8678ffdc74f6521b8e1400"),
]
V14_SHAS = [
    ("v14_d3_s42.pt", "9c6bd187d2767d1657bbba27771a3c6030c668404366a23d78520dcd5271ea04"),
]
S56_SHAS = [
    ("models/s56_v2_full_s42.pt", "16610a8b5303eba777d696a069d945bd6cbd778bf88d0965db42496ba9ef0136"),
    ("models/s56_v2_full_s137.pt", "fe647efb2b914db3f1a049d03427c2278d8d6c143bb4294cf0f3bc0f360d3251"),
]
REPACK_KERNEL = "intoxicatinglips/casmi26-s55-residual-repack-producer"


CELL42_W2_TEMPLATE = r'''# ===== __TAG__: Byte-Identical 0.532 Control + Wave 2 Multi-Lane Pure-R1 + Guarded MT8 (0-leak, 0-D2) =====
import gc as _srgc
import hashlib as _srhash
import json as _srj
import math as _srm
import os as _sro
import shutil as _srsh
import sys as _srsys
import time as _srt
import traceback as _srtb
from pathlib import Path as _srP
import numpy as _srnp
import pandas as _srpd
import torch as _srtch

SR_TAG = __TAG_REPR__
SR_K_NOV = __K_NOV__
SR_W38 = __W38__
SR_R1_TAU_LIB = __R1_TAU_LIB__
SR_R1_MIN_TOP1 = 2
SR_R1_MIN_BM = __R1_MIN_BM__
SR_R1_MIN_MM = __R1_MIN_MM__
SR_R1_BLK_VETO = 0.80
SR_R1_IG_VETO = 1.20
SR_R1_CAP_FRAC = __R1_CAP_FRAC__
SR_ALLOW_NOVEL_R1 = __ALLOW_NOVEL_R1__
SR_USE_NEG_ACID = __USE_NEG_ACID__
SR_USE_L3A = __USE_L3A__
SR_L3A_PPM_OUT = __L3A_PPM_OUT__
SR_L3A_PPM_IN = 5.0
SR_L3A_M_FWD = 0.80
SR_L3A_M_S56 = 0.80
SR_L3A_M_BI = 0.15
SR_USE_L2 = __USE_L2__
SR_L2_M_FWD = 0.80
SR_L2_M_S56 = 0.60
SR_L2_M_V11 = 0.25
SR_L2_M_BI = 0.0
SR_USE_L3B = __USE_L3B__
SR_L3B_M_FWD = 1.20
SR_L3B_M_S56 = 1.20
SR_L3B_M_BI = 0.50
SR_L3B_M_JN4 = 0.80
SR_USE_MT8 = __USE_MT8__
SR_MT8_BAND = 7.0
SR_MT8_K = 8
SR_USE_R2_SWAP = __USE_R2_SWAP__
SR_R2_BM = 0.80
SR_R2_MM = 0.25
SR_NONCOMP = __NONCOMP__
SR_V12_SHAS = __V12_SHAS__
SR_V14_SHAS = __V14_SHAS__
SR_S56_SHAS = __S56_SHAS__
SR_START_MAX_H = 7.90
SR_ABORT_H = 8.60

SR_ADDUCT_SHIFTS = {
    '[M+H]+': 1.00727647,
    '[M-H]-': -1.00727647,
    '[M+Na]+': 22.989218,
    '[M+K]+': 38.963158,
    '[M+NH4]+': 18.033823,
    '[M+Cl]-': 34.969402,
    '[M+CH2O2-H]-': 44.998201,
    '[M+FA-H]-': 44.998201,
    '[M+HCOO]-': 44.998201,
    '[M-H2O+H]+': -17.003288,
    '[M+H-H2O]+': -17.003288,
    '[M-2H2O+H]+': -35.013853,
    '[M+C2H4O2-H]-': 59.013851,
    '[M+Ac-H]-': 59.013851,
}


def _sr_find_dir(env_k, rel_file, kw_list):
    er = _sro.environ.get(env_k, '').strip()
    if er and (_srP(er) / rel_file).is_file():
        return _srP(er)
    base = _srP('/kaggle/input')
    if base.is_dir():
        hits = []
        for kw in kw_list:
            for d in base.rglob(f'*{kw}*'):
                if d.is_dir() and (d / rel_file).is_file():
                    hits.append(d)
        if hits:
            hits.sort(key=lambda p: len(str(p)))
            return hits[0]
        leaf = _srP(rel_file).name
        for f in base.rglob(leaf):
            cand = f
            for _ in range(len(_srP(rel_file).parts)):
                cand = cand.parent
            if (cand / rel_file).is_file():
                return cand
    raise FileNotFoundError(f'Missing {rel_file} ({env_k}/{kw_list})')


def _sr_libmax(work, g):
    lm = {}
    p = _sro.path.join(work, 'frozen_candidate_evidence.parquet')
    if _sro.path.isfile(p):
        ev = _srpd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _sr_mad_z(v):
    ok = _srnp.isfinite(v)
    out = _srnp.full(len(v), _srnp.nan, dtype=_srnp.float64)
    if int(ok.sum()) < 2:
        return out
    med = float(_srnp.median(v[ok]))
    mad = float(_srnp.median(_srnp.abs(v[ok] - med)))
    sc = max(1.4826 * mad, float(_srnp.std(v[ok])), 1e-8)
    out[ok] = _srnp.clip((v[ok] - med) / sc, -5.0, 5.0)
    return out


def _sr_blk_from_dicts(cs, n_limit, dict_wt_pairs, mid):
    """Exact live `_blk` over cs[:n_limit] (positions >= n_limit strictly NaN)."""
    n = len(cs)
    bn = _srnp.zeros(n, dtype=_srnp.float64)
    bd = _srnp.zeros(n, dtype=_srnp.float64)
    for mp, w in dict_wt_pairs:
        if w <= 0.0 or not isinstance(mp, dict):
            continue
        jd = mp.get(mid) or {}
        v = _srnp.full(n, _srnp.nan, dtype=_srnp.float64)
        for i in range(n_limit):
            s = cs[i]
            val = jd.get(s)
            if val is not None:
                fv = float(val)
                if _srm.isfinite(fv):
                    v[i] = fv
        z = _sr_mad_z(v)
        ok = _srnp.isfinite(z)
        bn[ok] += w * z[ok]
        bd[ok] += w
    if int((bd > 0).sum()) < 2:
        return None
    return _srnp.where(bd > 0, bn / _srnp.maximum(bd, 1e-8), _srnp.nan)


def _sr_compute_auth_nm_and_pol(test_df):
    """Fail-closed 14-adduct authoritative neutral mass + polarity map directly from test_df."""
    by_mid = {}
    for row in test_df.itertuples(index=False):
        mid = str(row.molecule_id)
        ad = str(getattr(row, 'adduct', '')).strip()
        prec = float(getattr(row, 'precursor_mz', _srnp.nan))
        mraw = str(getattr(row, 'ionization_mode', '')).strip().lower()
        mode = 1 if ('pos' in mraw or mraw == '+' or mraw == '1') else (-1 if ('neg' in mraw or mraw == '-' or mraw == '-1') else 0)
        by_mid.setdefault(mid, []).append((ad, prec, mode))

    auth_nm = {}
    pol_map = {}
    for mid, specs in by_mid.items():
        modes = {m for _, _, m in specs if m != 0}
        if 1 in modes and -1 in modes:
            pol_map[mid] = 'dual'
        elif -1 in modes:
            pol_map[mid] = 'neg_only'
        else:
            pol_map[mid] = 'pos_only'

        nms = []
        ok = True
        for ad, prec, _ in specs:
            if ad not in SR_ADDUCT_SHIFTS:
                ok = False; break
            nm = prec - SR_ADDUCT_SHIFTS[ad]
            if not (_srm.isfinite(nm) and nm > 50.0):
                ok = False; break
            nms.append(nm)
        if ok and nms:
            med = float(_srnp.median(nms))
            spread = max(abs(x - med) / med * 1e6 for x in nms)
            auth_nm[mid] = (med, bool(spread <= 12.0))
        else:
            auth_nm[mid] = (float('nan'), False)
    return auth_nm, pol_map


def _sr_retrieve_bionp_clean(active_mids, base_smis, test_df, lm_map, res_dir, dev, top_novel=12, no_novel_mids=None, deadline=float('inf')):
    """Score BioNP-547k with S38+S39 (retrieval keeps 0.5*S38 + 0.5*S39; R1 Block 3 uses SR_W38!)."""
    if str(res_dir) not in _srsys.path:
        _srsys.path.insert(0, str(res_dir))
    from s55s56_pkg.s38_specbienc_features import encode_metadata, encode_peaks
    from s55s56_pkg.s38_specbienc_model import SpectrumCandidateModel
    from s55s56_pkg.s39_dreams_backbone import (
        DreaMS,
        S39DreaMSAdapterModel,
        deserialize_ssl_args,
        encode_dreams_spectrum,
        extract_dreams_h_prec_h_frag,
    )
    from s55s56_pkg.s39_dual_whole_db_postproc import (
        EXPECTED_DREAMS_SSL_SHA256,
        _RDKitFPHelper,
        compute_query_neutral_masses_and_spectra,
    )

    pdir = res_dir / 'bionp_547k'
    pm = _srpd.read_parquet(pdir / 'bionp_547k_meta.parquet', columns=['canon_ik14', 'smiles', 'mass'])
    pfp = _srnp.load(pdir / 'bionp_547k_fp3238_packed.npy', mmap_mode='r')
    n_pool = len(pm)
    assert pfp.shape == (n_pool, 405), f'Bad BioNP fp shape: {pfp.shape}'
    p_mass = pm['mass'].values.astype(_srnp.float64)
    assert _srnp.all(p_mass[:-1] <= p_mass[1:]), 'BioNP mass not sorted'
    p_cik = pm['canon_ik14'].astype(str).values
    p_smi = pm['smiles'].astype(str).values

    fph = _RDKitFPHelper()
    rng = _srnp.random.default_rng(20261214)
    for vi in rng.choice(n_pool, size=min(500, n_pool), replace=False):
        _, _, pk = fph.compute(p_smi[vi])
        assert pk is not None and _srnp.array_equal(pk, pfp[vi]), f'BioNP FP bit mismatch @{vi}'

    q_nm, q_pol, q_sp = compute_query_neutral_masses_and_spectra(test_df)
    ppm_res = {'pos_only': [], 'neg_only': [], 'dual': []}
    for m, orig in base_smis.items():
        if float(lm_map.get(m, 0.0)) >= 0.85 and orig and m in q_nm:
            _, r1m, _ = fph.compute(orig[0])
            qn = q_nm[m]
            if r1m > 10.0 and qn > 10.0:
                ppm = (r1m - qn) / qn * 1e6
                if abs(ppm) <= 25.0:
                    ppm_res[q_pol.get(m, 'pos_only')].append(ppm)
    med_off = {k: float(_srnp.median(v)) if len(v) >= 5 else 0.0 for k, v in ppm_res.items()}

    elig = [m for m in active_mids if m in q_nm and m in q_sp and len(base_smis[m]) >= 1]
    need_rows, win_rows = set(), {}
    for m in elig:
        nm = q_nm[m]
        off = med_off.get(q_pol.get(m, 'pos_only'), 0.0)
        lo = int(_srnp.searchsorted(p_mass, nm * (1.0 + (off - 15.0) * 1e-6), 'left'))
        hi = int(_srnp.searchsorted(p_mass, nm * (1.0 + (off + 15.0) * 1e-6), 'right'))
        r_arr = _srnp.arange(lo, hi, dtype=_srnp.int64)
        win_rows[m] = r_arr
        need_rows.update(r_arr.tolist())

    need_sorted = _srnp.array(sorted(need_rows), dtype=_srnp.int64)
    r2loc = {int(r): i for i, r in enumerate(need_sorted)}
    n_pu = len(need_sorted)
    extra_pk, extra_loc, base_cks = [], {}, {}
    for m in elig:
        cks = []
        for s in base_smis[m]:
            cik, _, pk = fph.compute(s)
            cks.append(cik)
            if pk is not None and s not in extra_loc:
                extra_loc[s] = n_pu + len(extra_pk)
                extra_pk.append(pk)
        base_cks[m] = cks

    if n_pu > 0 and extra_pk:
        all_pk = _srnp.concatenate([_srnp.array(pfp[need_sorted], copy=True), _srnp.stack(extra_pk, axis=0)], axis=0)
    elif n_pu > 0:
        all_pk = _srnp.array(pfp[need_sorted], copy=True)
    elif extra_pk:
        all_pk = _srnp.stack(extra_pk, axis=0)
    else:
        all_pk = _srnp.zeros((0, 405), dtype=_srnp.uint8)
    n_tot = len(all_pk)

    mdir = res_dir / 'models'
    dck = _srtch.load(mdir / 'dreams_backbone_fp16.pt', map_location='cpu', weights_only=True)
    assert dck.get('source_sha256') == EXPECTED_DREAMS_SSL_SHA256
    use_amp = dev.type == 'cuda'
    amp_dt = _srtch.bfloat16 if (use_amp and _srtch.cuda.is_bf16_supported()) else _srtch.float16

    s38_embs, s38_cfgs, s38_nets = [], [], []
    for p in sorted(mdir.glob('s38_*.pt')):
        ck = _srtch.load(p, map_location=dev, weights_only=True)
        net = SpectrumCandidateModel(ck['cfg']).to(dev).eval()
        net.load_state_dict(ck['state_dict'])
        s38_nets.append(net); s38_cfgs.append(ck['cfg']); chs = []
        with _srtch.inference_mode():
            for st in range(0, n_tot, 4096):
                ft = _srtch.from_numpy(_srnp.unpackbits(all_pk[st:st+4096], axis=1)[:, 1024:3072]).to(dev, dtype=_srtch.float32)
                with _srtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    chs.append(net.encode_molecules(ft).float().cpu())
        s38_embs.append(_srtch.cat(chs, 0) if chs else _srtch.zeros((0, ck['cfg']['embedding'])))

    s39_embs, s39_cfgs, s39_nets = [], [], []
    for p in sorted(mdir.glob('s39_*.pt')):
        ck = _srtch.load(p, map_location=dev, weights_only=True)
        net = S39DreaMSAdapterModel(ck['cfg']).to(dev).eval()
        net.load_state_dict(ck['state_dict'])
        s39_nets.append(net); s39_cfgs.append(ck['cfg']); chs = []
        with _srtch.inference_mode():
            for st in range(0, n_tot, 4096):
                ft = _srtch.from_numpy(_srnp.unpackbits(all_pk[st:st+4096], axis=1)[:, :3238]).to(dev, dtype=_srtch.float32)
                with _srtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    chs.append(net.encode_molecules(ft).float().cpu())
        s39_embs.append(_srtch.cat(chs, 0) if chs else _srtch.zeros((0, ck['cfg']['embedding'])))

    dbb = DreaMS(deserialize_ssl_args(dck['ssl_args']), include_ssl_heads=False)
    dbb.load_state_dict({k: v.float() for k, v in dck['state_dict'].items()}, strict=True)
    dbb = dbb.to(dev).eval()

    pool_map, s38_map, s39_map = {}, {}, {}
    n_nov_tot = 0
    with _srtch.inference_mode():
        for mid in elig:
            if _srt.time() > deadline:
                break
            pks38, lns38, mts, aids, sdr = [], [], [], [], []
            for sp in (q_sp.get(mid) or []):
                try:
                    pmz = float(sp['prec'])
                    pk, ln = encode_peaks(sp['mz'], sp['it'], pmz, 96)
                    if ln < 3:
                        continue
                    mt, ai = encode_metadata(pmz, sp['adduct'], sp['mode'], sp['ce'])
                    pks38.append(pk); lns38.append(ln); mts.append(mt); aids.append(ai)
                    sdr.append(encode_dreams_spectrum(sp['mz'], sp['it'], pmz, max_peaks=128))
                except Exception:
                    continue
            if not pks38:
                continue
            xt = _srtch.tensor(_srnp.stack(pks38), device=dev)
            lt = _srtch.tensor(lns38, device=dev)
            mtt = _srtch.tensor(_srnp.stack(mts), device=dev)
            ait = _srtch.tensor(aids, device=dev)
            xdr = _srtch.tensor(_srnp.stack(sdr), device=dev)
            with _srtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                hp, hf = extract_dreams_h_prec_h_frag(dbb, xdr)
            q38 = []
            for net, cfg in zip(s38_nets, s38_cfgs):
                with _srtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    zv, pv = net.encode_spectra(xt, lt, mtt, ait)
                q38.append((zv.float().mean(0).cpu(), pv.float().mean(0).cpu(), float(cfg['temperature']), float(cfg['fp_score_weight']), float(cfg['fp_bits'])))
            q39 = []
            for net, cfg in zip(s39_nets, s39_cfgs):
                with _srtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    zv, _ = net.encode_spectra_from_dreams(hp, hf, mtt, ait)
                q39.append((zv.float().mean(0).cpu(), float(cfg['temperature'])))

            orig = base_smis[mid]; cks = base_cks[mid]
            corder, cinfo, orig_set = [], {}, set(orig)
            for r0, (s, ck) in enumerate(zip(orig, cks)):
                k = ck if ck else f'__O_{r0}__'
                if k not in cinfo and s in extra_loc:
                    cinfo[k] = (extra_loc[s], s, True); corder.append(k)
            for pr in win_rows[mid]:
                pri = int(pr); ck = str(p_cik[pri]); sp_s = str(p_smi[pri])
                if not ck or ck in cinfo or sp_s in orig_set or ';' in sp_s:
                    continue
                cinfo[ck] = (r2loc[pri], sp_s, False); corder.append(ck)
            if len(corder) < 2:
                continue

            lidx = _srnp.array([cinfo[k][0] for k in corder], dtype=_srnp.int64)
            lt_c = _srtch.from_numpy(lidx)
            fpc2 = _srtch.from_numpy(_srnp.unpackbits(all_pk[lidx], axis=1)[:, 1024:3072].astype(_srnp.float32))
            a38 = _srnp.zeros(len(corder), dtype=_srnp.float64)
            for (zm, pmv, tmp, fsw, fb), emb in zip(q38, s38_embs):
                sc = ((emb[lt_c] @ zm) / tmp + fsw * (fpc2 @ pmv) / fb).numpy()
                sd = float(_srnp.std(sc))
                a38 += ((sc - float(_srnp.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q38)
            a39 = _srnp.zeros(len(corder), dtype=_srnp.float64)
            for (zm, tmp), emb in zip(q39, s39_embs):
                sc = ((emb[lt_c] @ zm) / tmp).numpy()
                sd = float(_srnp.std(sc))
                a39 += ((sc - float(_srnp.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q39)

            m38_k = {k: float(v) for k, v in zip(corder, a38)}
            m39_k = {k: float(v) for k, v in zip(corder, a39)}
            nov_c = sorted([(0.5 * m38_k[k] + 0.5 * m39_k[k], k) for k in corder if not cinfo[k][2]], key=lambda x: -x[0])
            nov_cap = 0 if (no_novel_mids is not None and mid in no_novel_mids) else max(top_novel, max(0, 25 - len(orig)))
            pick_nov, seen_s = [], set(orig)
            if nov_cap > 0:
                for _, k in nov_c:
                    s_k = cinfo[k][1]
                    if s_k not in seen_s:
                        seen_s.add(s_k); pick_nov.append((k, s_k))
                        if len(pick_nov) >= nov_cap:
                            break
            nov_smis = [s for _, s in pick_nov]
            pool_map[mid] = list(orig) + nov_smis
            n_nov_tot += len(nov_smis)
            d38, d39 = {}, {}
            for r0, (s, ck) in enumerate(zip(orig, cks)):
                k = ck if ck else f'__O_{r0}__'
                if k in m38_k: d38[s] = m38_k[k]
                if k in m39_k: d39[s] = m39_k[k]
            for k, s in pick_nov:
                d38[s] = m38_k[k]; d39[s] = m39_k[k]
            s38_map[mid] = d38; s39_map[mid] = d39

    del dbb, s38_nets, s39_nets, s38_embs, s39_embs, all_pk
    _srgc.collect()
    if dev.type == 'cuda':
        _srtch.cuda.empty_cache()
    return pool_map, s38_map, s39_map, dict(
        bionp_n=n_pool, elig=len(elig), n_scored=len(pool_map), n_novel_total=n_nov_tot, med_off=med_off,
    )


def _sr_score_all_new_models(pool_map, prio_mids, test_df, s37_dir, res_dir, dev, deadline, work):
    """Score pool_map (`lm < tau` FIRST, RAM-prefiltered `lm >= tau` SECOND) with 2xV12 + 1xV14 + 2xS56-v2."""
    if str(s37_dir) not in _srsys.path:
        _srsys.path.insert(0, str(s37_dir))
    if str(res_dir) not in _srsys.path:
        _srsys.path.insert(0, str(res_dir))
    from src.s35_v12_infer import score_v12_2seed_kaggle
    from src.s37_v14_infer import score_v14_depth3_kaggle
    from s55s56_pkg.s55_s56_infer import score_s56v2_kaggle

    qrows = {}
    for row in test_df.itertuples(index=False):
        qrows.setdefault(str(row.molecule_id), []).append(row)

    prio_rank = {m: i for i, m in enumerate(prio_mids)}
    m2k = {m: f'{prio_rank.get(m, 999999):06d}__{m}' for m in pool_map}
    k2m = {v: k for k, v in m2k.items()}

    cands_ch, qrows_ch, real_sets = {}, {}, {}
    for mid in prio_mids:
        if mid not in pool_map or mid not in qrows or len(pool_map[mid]) < 2:
            continue
        cs = pool_map[mid]
        pk = m2k[mid]
        c0 = cs[:25]; k0 = f'{pk}__p0'
        cands_ch[k0] = c0; qrows_ch[k0] = qrows[mid]; real_sets[k0] = (mid, set(c0))
        if len(cs) > 25:
            c1 = cs[25:]; k1 = f'{pk}__p1'
            c1_pad = c1 if len(c1) >= 2 else [c1[0], cs[0]]
            cands_ch[k1] = c1_pad; qrows_ch[k1] = qrows[mid]; real_sets[k1] = (mid, set(c1))

    sroots = [s37_dir, res_dir]
    st_all = {}

    rem1 = deadline - _srt.time() - 420.0
    bgt12 = max(60.0, rem1 * 0.40) if _srm.isfinite(deadline) else 3600.0
    _, _, v12_ch, rec12 = score_v12_2seed_kaggle(
        cands_ch, qrows_ch, SR_V12_SHAS, device=str(dev),
        search_roots=sroots, receipt_path=_srP(work) / f'{SR_TAG}_v12_receipt.json',
        budget_s=bgt12, amp_dtype_str='auto',
    )
    v12_map = {}
    for k, d in v12_ch.items():
        mid, allow = real_sets[k]
        dst = v12_map.setdefault(mid, {})
        for s, v in d.items():
            if s in allow and _srm.isfinite(float(v)):
                dst[s] = float(v)
    for mid, cs in pool_map.items():
        if len(cs) > 25 and mid in v12_map:
            pk = m2k[mid]
            if not (f'{pk}__p0' in v12_ch and f'{pk}__p1' in v12_ch):
                v12_map.pop(mid, None)
    st_all['v12'] = dict(status=rec12.get('status'), n=len(v12_map), s=rec12.get('elapsed_s'), hit=rec12.get('budget_hit'))
    _srgc.collect()
    if dev.type == 'cuda':
        _srtch.cuda.empty_cache()

    v14_seeds, v14_recs = [], []
    n_v14 = len(SR_V14_SHAS)
    for si, spec in enumerate(SR_V14_SHAS):
        rem_v14 = deadline - _srt.time() - 300.0
        if _srm.isfinite(deadline) and rem_v14 < 60.0:
            break
        sbgt = max(60.0, rem_v14 * (0.55 / max(1, n_v14 - si))) if _srm.isfinite(deadline) else 3600.0
        ch_i, rec_i = score_v14_depth3_kaggle(
            cands_ch, qrows_ch, [spec], device=str(dev),
            search_roots=sroots, receipt_path=_srP(work) / f'{SR_TAG}_v14_s{si}_receipt.json',
            budget_s=sbgt, amp_dtype_str='fp32',
        )
        m_i = {}
        for k, d in ch_i.items():
            mid, allow = real_sets[k]
            dst = m_i.setdefault(mid, {})
            for s, v in d.items():
                if s in allow and _srm.isfinite(float(v)):
                    dst[s] = float(v)
        for mid, cs in pool_map.items():
            if len(cs) > 25 and mid in m_i:
                pk = m2k[mid]
                if not (f'{pk}__p0' in ch_i and f'{pk}__p1' in ch_i):
                    m_i.pop(mid, None)
        v14_seeds.append(m_i); v14_recs.append(rec_i)
        _srgc.collect()
        if dev.type == 'cuda':
            _srtch.cuda.empty_cache()

    v14_map = {}
    if len(v14_seeds) == n_v14:
        for mid in pool_map:
            ds = [sm.get(mid) for sm in v14_seeds]
            if not all(ds):
                continue
            cs_m = pool_map[mid]
            valid_s = [s for s in cs_m if all((s in d and _srm.isfinite(d[s])) for d in ds)]
            if len(valid_s) < 2:
                continue
            if n_v14 == 1:
                v14_map[mid] = {s: float(ds[0][s]) for s in valid_s}
            else:
                # Continuous MAD-z average (NEVER RRF, which destroys MAD-z margin!)
                acc = _srnp.zeros(len(valid_s), dtype=_srnp.float64)
                for d in ds:
                    vals = _srnp.array([float(d[s]) for s in valid_s], dtype=_srnp.float64)
                    acc += _sr_mad_z(vals)
                acc /= float(n_v14)
                v14_map[mid] = {s: float(v) for s, v in zip(valid_s, acc)}
    st_all['v14'] = dict(n_seeds=len(v14_seeds), req=n_v14, n=len(v14_map),
                         s=round(sum(float(r.get('elapsed_s', 0.0)) for r in v14_recs), 2))

    s56_pool_prio = {m2k[m]: pool_map[m] for m in prio_mids if m in pool_map}
    tdf_s56 = test_df.copy()
    tdf_s56['molecule_id'] = tdf_s56['molecule_id'].astype(str).map(lambda x: m2k.get(x, x))
    s56_seeds, s56_recs = [], []
    n_s56 = len(SR_S56_SHAS)
    dreams_fp16 = res_dir / 'models' / 'dreams_backbone_fp16.pt'
    for si, (rel_p, sha_p) in enumerate(SR_S56_SHAS):
        rem_56 = deadline - _srt.time() - 150.0
        if _srm.isfinite(deadline) and rem_56 < 45.0:
            break
        sbgt = max(45.0, rem_56 / max(1, n_s56 - si)) if _srm.isfinite(deadline) else 3600.0
        m_k, rec_i = score_s56v2_kaggle(
            s56_pool_prio, tdf_s56, dreams_fp16, [(res_dir / rel_p, sha_p)],
            device=str(dev), budget_s=sbgt,
        )
        m_i = {k2m[k]: v for k, v in m_k.items() if k in k2m}
        s56_seeds.append(m_i); s56_recs.append(rec_i)
        _srgc.collect()
        if dev.type == 'cuda':
            _srtch.cuda.empty_cache()

    s56_map = {}
    if len(s56_seeds) == n_s56:
        for mid in pool_map:
            ds = [sm.get(mid) for sm in s56_seeds]
            if not all(ds):
                continue
            cs_m = pool_map[mid]
            valid_s = [s for s in cs_m if all((s in d and _srm.isfinite(d[s])) for d in ds)]
            if len(valid_s) < 2:
                continue
            if n_s56 == 1:
                s56_map[mid] = {s: float(ds[0][s]) for s in valid_s}
            else:
                acc = _srnp.zeros(len(valid_s), dtype=_srnp.float64)
                for d in ds:
                    vals = _srnp.array([float(d[s]) for s in valid_s], dtype=_srnp.float64)
                    sd = max(float(_srnp.std(vals)), 1e-8)
                    acc += _srnp.clip((vals - float(_srnp.mean(vals))) / sd, -4.0, 4.0)
                acc /= float(n_s56)
                s56_map[mid] = {s: float(v) for s, v in zip(valid_s, acc)}
    st_all['s56'] = dict(n_seeds=len(s56_seeds), req=n_s56, n=len(s56_map),
                         s=round(sum(float(r.get('elapsed_s', 0.0)) for r in s56_recs), 2))
    return v12_map, v14_map, s56_map, st_all


def _sr_eval_wave2_r1(
    cs, nb, lm, pol, nm, nm_ok, ctr, pol_cal, ppm, acids,
    jmaps, mid, ice_map, gl_map, v11_map, v10_map, v9_map, cp_map,
):
    """Hardened 4-lane Wave 2 R1 Parliament (cdx-audited: Base-25 universe alignment, finite guards, common support, noncompensatory checks)."""
    n = len(cs)
    if n < 2 or (not _srm.isfinite(lm)):
        return None

    bi_pairs = [(jmaps['s38'], SR_W38)] + ([(jmaps['s39'], 1.0 - SR_W38)] if SR_W38 < 0.999999 else [])
    b_fwd = _sr_blk_from_dicts(cs, n, [(jmaps['v12'], 1.15), (jmaps['v14'], 1.30)], mid)
    b_xat = _sr_blk_from_dicts(cs, n, [(jmaps['s56'], 1.00)], mid)
    b_bi = _sr_blk_from_dicts(cs, n, bi_pairs, mid)

    # Strictly Base-25 standardized blocks for Base-25 lanes (L3A, L2, L3B, and B25-mode L1!)
    bf_b = _sr_blk_from_dicts(cs[:nb], nb, [(jmaps['v12'], 1.15), (jmaps['v14'], 1.30)], mid) if nb >= 2 else None
    bx_b = _sr_blk_from_dicts(cs[:nb], nb, [(jmaps['s56'], 1.00)], mid) if nb >= 2 else None
    bb_b = _sr_blk_from_dicts(cs[:nb], nb, bi_pairs, mid) if nb >= 2 else None
    zv12_b = _sr_blk_from_dicts(cs[:nb], nb, [(jmaps['v12'], 1.0)], mid) if nb >= 2 else None
    zv14_b = _sr_blk_from_dicts(cs[:nb], nb, [(jmaps['v14'], 1.0)], mid) if nb >= 2 else None

    # Upstream RAM dictionaries strictly limited to Base-25 (`cs[:nb]`)!
    b_ig = _sr_blk_from_dicts(cs, nb, [(ice_map, 1.0), (gl_map, 0.7)], mid)
    zice_b = _sr_blk_from_dicts(cs[:nb], nb, [(ice_map, 1.0)], mid) if nb >= 2 else None
    zgl_b = _sr_blk_from_dicts(cs[:nb], nb, [(gl_map, 1.0)], mid) if nb >= 2 else None
    b_v11 = _sr_blk_from_dicts(cs, nb, [(v11_map, 1.0)], mid)
    b_jn4 = _sr_blk_from_dicts(cs, nb, [(v10_map, 0.35), (v9_map, 0.25), (cp_map, 0.20), (v11_map, 0.20)], mid)

    def neg_acid_ok(j):
        if (not SR_USE_NEG_ACID) or pol != 'neg_only':
            return True
        return not (acids[0] >= 1 and acids[j] == 0)

    def ig_veto_ok(j, strict_zero=False):
        if b_ig is None or j >= nb or (not _srm.isfinite(b_ig[0])) or (not _srm.isfinite(b_ig[j])):
            return True
        diff = float(b_ig[0] - b_ig[j])
        if diff >= (0.0 if strict_zero else SR_R1_IG_VETO):
            return False
        if SR_NONCOMP:
            for zc in (zice_b, zgl_b):
                if zc is not None and _srm.isfinite(zc[0]) and _srm.isfinite(zc[j]) and float(zc[0] - zc[j]) >= SR_R1_IG_VETO:
                    return False
        return True

    def fwd_noncomp_ok(j):
        if not SR_NONCOMP:
            return True
        if zv12_b is None or zv14_b is None or j >= nb:
            return False
        return bool(
            _srm.isfinite(zv12_b[0]) and _srm.isfinite(zv12_b[j]) and (zv12_b[j] - zv12_b[0]) > 0.0
            and _srm.isfinite(zv14_b[0]) and _srm.isfinite(zv14_b[j]) and (zv14_b[j] - zv14_b[0]) > 0.0
        )

    # Priority 1: Lane 3A Authoritative Mass-Invalid Rescue (strictly Base-25 universe, ANY lm, ig_veto guarded!)
    if SR_USE_L3A and nm_ok and nb >= 2 and _srm.isfinite(ppm[0]):
        ppm_out_eff = SR_L3A_PPM_OUT if pol_cal else 15.0
        ppm_in_eff = SR_L3A_PPM_IN if pol_cal else 7.0
        if abs(ppm[0] - ctr) > ppm_out_eff and bf_b is not None and bx_b is not None:
            if _srnp.any(_srnp.isfinite(bf_b)) and _srnp.any(_srnp.isfinite(bx_b)):
                jf = int(_srnp.nanargmax(bf_b))
                js = int(_srnp.nanargmax(bx_b))
                if jf == js and 0 < jf < nb and _srm.isfinite(ppm[jf]) and abs(ppm[jf] - ctr) <= ppm_in_eff:
                    mf = float(bf_b[jf] - bf_b[0])
                    ms = float(bx_b[jf] - bx_b[0])
                    mb3 = float(bb_b[jf] - bb_b[0]) if (bb_b is not None and _srm.isfinite(bb_b[jf]) and _srm.isfinite(bb_b[0])) else 0.0
                    if mf >= SR_L3A_M_FWD and ms >= SR_L3A_M_S56 and mb3 >= SR_L3A_M_BI and ig_veto_ok(jf, False) and neg_acid_ok(jf):
                        return (jf, 20.0 + 0.5 * (mf + ms), mb3, 'L3A_mass')

    # Priority 2: Core Self3P Parliament on lm < SR_R1_TAU_LIB (common finite support!)
    if lm < SR_R1_TAU_LIB:
        lim = n if SR_ALLOW_NOVEL_R1 else nb
        if lim >= 2:
            blks = [b for b in (b_fwd, b_xat, b_bi) if b is not None] if SR_ALLOW_NOVEL_R1 else [b for b in (bf_b, bx_b, bb_b) if b is not None]
            if len(blks) >= 2:
                stk = _srnp.vstack([b[:lim] for b in blks])
                all_fin = _srnp.all(_srnp.isfinite(stk), axis=0)
                if bool(all_fin[0]) and int(all_fin.sum()) >= 2:
                    mb = _srnp.where(all_fin, _srnp.mean(stk, axis=0), -1e9)
                    top = int(_srnp.argmax(mb))
                    if top != 0:
                        t1c = sum(1 for bs in blks if int(_srnp.argmax(_srnp.where(all_fin, bs[:lim], -1e9))) == top)
                        margs = [float(bs[top] - bs[0]) for bs in blks]
                        bm, mm = float(_srnp.median(margs)), float(min(margs))
                        no_v = all((float(bs[0] - bs[top]) < SR_R1_BLK_VETO) for bs in blks)
                        if not ig_veto_ok(top, strict_zero=False):
                            no_v = False
                        if t1c >= SR_R1_MIN_TOP1 and bm >= SR_R1_MIN_BM and mm > SR_R1_MIN_MM and no_v and neg_acid_ok(top):
                            return (top, 10.0 + bm, mm, 'L1_self3p')

        # Priority 3: Lane 2 RAM-only V11 verifier (strictly Base-25 universe, strict ig_drop < 0, noncompensatory!)
        if SR_USE_L2 and nb >= 2 and bf_b is not None and bx_b is not None and bb_b is not None and b_v11 is not None:
            if _srnp.any(_srnp.isfinite(bf_b)) and _srnp.any(_srnp.isfinite(bx_b)):
                jf = int(_srnp.nanargmax(bf_b))
                js = int(_srnp.nanargmax(bx_b))
                if jf == js and 0 < jf < nb:
                    mf = float(bf_b[jf] - bf_b[0])
                    ms = float(bx_b[jf] - bx_b[0])
                    mv = float(b_v11[jf] - b_v11[0]) if (_srm.isfinite(b_v11[jf]) and _srm.isfinite(b_v11[0])) else float('nan')
                    mb3 = float(bb_b[jf] - bb_b[0]) if (_srm.isfinite(bb_b[jf]) and _srm.isfinite(bb_b[0])) else float('nan')
                    if (
                        mf >= SR_L2_M_FWD and ms >= SR_L2_M_S56
                        and _srm.isfinite(mv) and mv >= SR_L2_M_V11
                        and _srm.isfinite(mb3) and mb3 >= SR_L2_M_BI
                        and ig_veto_ok(jf, strict_zero=True)
                        and fwd_noncomp_ok(jf)
                        and neg_acid_ok(jf)
                    ):
                        return (jf, 5.0 + 0.5 * (mf + ms), mv, 'L2_v11')
        return None

    # Priority 4: Lane 3B All-5-Paradigm lm >= SR_R1_TAU_LIB override (strictly Base-25 universe, strict ig_drop < 0, noncompensatory!)
    if SR_USE_L3B and nb >= 2 and bf_b is not None and bx_b is not None and bb_b is not None and b_jn4 is not None and b_ig is not None:
        if _srnp.any(_srnp.isfinite(bf_b)) and _srnp.any(_srnp.isfinite(bx_b)):
            jf = int(_srnp.nanargmax(bf_b))
            js = int(_srnp.nanargmax(bx_b))
            if jf == js and 0 < jf < nb:
                mf = float(bf_b[jf] - bf_b[0])
                ms = float(bx_b[jf] - bx_b[0])
                mb3 = float(bb_b[jf] - bb_b[0]) if (_srm.isfinite(bb_b[jf]) and _srm.isfinite(bb_b[0])) else float('nan')
                mj = float(b_jn4[jf] - b_jn4[0]) if (_srm.isfinite(b_jn4[jf]) and _srm.isfinite(b_jn4[0])) else float('nan')
                ig_act = bool(_srm.isfinite(b_ig[0]) and _srm.isfinite(b_ig[jf]) and (b_ig[0] - b_ig[jf]) < 0.0)
                if (
                    mf >= SR_L3B_M_FWD and ms >= SR_L3B_M_S56
                    and _srm.isfinite(mb3) and mb3 >= SR_L3B_M_BI
                    and _srm.isfinite(mj) and mj >= SR_L3B_M_JN4
                    and ig_act and ig_veto_ok(jf, strict_zero=True)
                    and fwd_noncomp_ok(jf) and neg_acid_ok(jf)
                ):
                    return (jf, 2.0 + 0.5 * (mf + ms), mb3, 'L3B_all5')
    return None


def _sr_run_once(sub_df, test_df, lm_map, s37_dir, res_dir, dev, deadline, work, g, *, r1_tau_override=None, force_score_all=False):
    from rdkit import Chem as _srChem
    from rdkit.Chem import Descriptors as _srDesc

    _pat_acid = [p for p in (_srChem.MolFromSmarts(s) for s in (
        '[OX2H]c', '[OX2H]C=O', '[OX2H]S=O', '[OX2H]P=O', '[NX3;H1,H2][C,S]=O', '[SX2H]', '[nX3H]',
    )) if p is not None]
    _pat_aliph = _srChem.MolFromSmarts('[OX2H][CX4]')
    _mol_cache = {}
    def _mol_info(smi):
        v = _mol_cache.get(smi)
        if v is not None:
            return v
        try:
            m = _srChem.MolFromSmiles(smi)
            if m is None:
                v = (smi, float('nan'), 1)
            else:
                ik = _srChem.MolToInchiKey(m)[:14]
                em = float(_srDesc.ExactMolWt(m))
                if any(m.HasSubstructMatch(p) for p in _pat_acid):
                    ac = 2
                elif _pat_aliph is not None and m.HasSubstructMatch(_pat_aliph):
                    ac = 1
                else:
                    ac = 0
                v = (ik, em, ac)
        except Exception:
            v = (smi, float('nan'), 1)
        _mol_cache[smi] = v
        return v

    c2s = g.get('_C2_E160_STATE') if isinstance(g.get('_C2_E160_STATE'), dict) else {}
    ice_map = c2s.get('_ice_out') if isinstance(c2s.get('_ice_out'), dict) else {}
    gl_map = c2s.get('_gl_out') if isinstance(c2s.get('_gl_out'), dict) else {}
    v11_map = c2s.get('_v11_out') if isinstance(c2s.get('_v11_out'), dict) else {}
    v10_map = c2s.get('_v10_out') if isinstance(c2s.get('_v10_out'), dict) else {}
    v9_map = c2s.get('_v9_out') if isinstance(c2s.get('_v9_out'), dict) else {}
    cp_map = c2s.get('_cp_out') if isinstance(c2s.get('_cp_out'), dict) else {}

    mids_all = sub_df['molecule_id'].astype(str).tolist()
    orig_strs = sub_df['smiles'].tolist()
    base_smis = {m: [t for t in str(s).split(';') if t][:25] for m, s in zip(mids_all, orig_strs)}

    # Unsupervised authoritative neutral mass + calibrated batch med_off (ZERO labels!)
    auth_nm, pol_map = _sr_compute_auth_nm_and_pol(test_df)
    ppm_res = {'pos_only': [], 'neg_only': [], 'dual': []}
    for m in mids_all:
        orig = base_smis[m]
        nm, nm_ok = auth_nm.get(m, (float('nan'), False))
        if float(lm_map.get(m, 0.0)) >= 0.85 and orig and nm_ok and _srm.isfinite(nm) and nm > 50.0:
            _, em0, _ = _mol_info(orig[0])
            if _srm.isfinite(em0):
                p0 = (em0 - nm) / nm * 1e6
                if abs(p0) <= 25.0:
                    ppm_res.setdefault(pol_map.get(m, 'pos_only'), []).append(p0)
    cal_ok = {k: (len(v) >= 5) for k, v in ppm_res.items()}
    med_off = {k: (float(_srnp.median(v)) if len(v) >= 5 else 0.0) for k, v in ppm_res.items()}

    # 3-Tier priority queue: (1) lm < tau FIRST, (2) RAM-prefiltered L3A/L3B SECOND, (3) remaining lm >= tau R2-Swap THIRD (Base-25 only, top_novel=0!)
    prio_lo, prio_hi_l3, prio_hi_r2 = [], [], []
    n_pref_l3a = n_pref_l3b = 0
    for m in mids_all:
        orig = base_smis[m]
        if len(orig) < (1 if SR_ALLOW_NOVEL_R1 else 2):
            continue
        lm = float(lm_map.get(m, 0.0))
        if not _srm.isfinite(lm):
            continue
        if force_score_all or lm < SR_R1_TAU_LIB:
            prio_lo.append(m)
            continue
        if len(orig) < 2:
            continue
        keep_hi = False
        pol = pol_map.get(m, 'pos_only')
        ctr = med_off.get(pol, 0.0)
        pcal = bool(cal_ok.get(pol, False))
        nm, nm_ok = auth_nm.get(m, (float('nan'), False))
        if SR_USE_L3A and nm_ok and _srm.isfinite(nm) and nm > 50.0:
            ppms_b = [(_mol_info(s)[1] - nm) / nm * 1e6 for s in orig]
            out_thr = SR_L3A_PPM_OUT if pcal else 15.0
            in_thr = SR_L3A_PPM_IN if pcal else 7.0
            if _srm.isfinite(ppms_b[0]) and abs(ppms_b[0] - ctr) > out_thr:
                if any(_srm.isfinite(ppms_b[j]) and abs(ppms_b[j] - ctr) <= in_thr for j in range(1, len(orig))):
                    keep_hi = True
                    n_pref_l3a += 1
        if (not keep_hi) and SR_USE_L3B:
            b_ig_b = _sr_blk_from_dicts(orig, len(orig), [(ice_map, 1.0), (gl_map, 0.7)], m)
            b_jn4_b = _sr_blk_from_dicts(orig, len(orig), [(v10_map, 0.35), (v9_map, 0.25), (cp_map, 0.20), (v11_map, 0.20)], m)
            if b_ig_b is not None and b_jn4_b is not None and _srm.isfinite(b_ig_b[0]) and _srm.isfinite(b_jn4_b[0]):
                for j in range(1, len(orig)):
                    if (_srm.isfinite(b_ig_b[j]) and (b_ig_b[0] - b_ig_b[j]) < 0.0
                            and _srm.isfinite(b_jn4_b[j]) and (b_jn4_b[j] - b_jn4_b[0]) >= SR_L3B_M_JN4):
                        keep_hi = True
                        n_pref_l3b += 1
                        break
        if keep_hi:
            prio_hi_l3.append(m)
        elif SR_USE_R2_SWAP and len(orig) >= 3:
            prio_hi_r2.append(m)

    prio_hi = prio_hi_l3 + prio_hi_r2
    prio_mids = prio_lo + prio_hi
    no_nov_set = set(prio_hi) | (set(prio_lo) if not SR_ALLOW_NOVEL_R1 else set())
    if prio_mids:
        pool_map, s38_map, s39_map, st_ret = _sr_retrieve_bionp_clean(
            prio_mids, base_smis, test_df, lm_map, res_dir, dev, top_novel=SR_K_NOV, no_novel_mids=no_nov_set, deadline=deadline,
        )
        v12_map, v14_map, s56_map, st_mod = _sr_score_all_new_models(
            pool_map, prio_mids, test_df, s37_dir, res_dir, dev, deadline, work,
        )
    else:
        pool_map, s38_map, s39_map, st_ret = {}, {}, {}, dict(elig=0, n_scored=0, n_novel_total=0)
        v12_map, v14_map, s56_map, st_mod = {}, {}, {}, {}

    jmaps = dict(v12=v12_map, v14=v14_map, s56=s56_map, s38=s38_map, s39=s39_map)
    per_mol = {}
    r1_props = []
    n_elig = n_complete = n_fallback = n_err = 0

    for mid in mids_all:
        if mid not in pool_map:
            continue
        orig = base_smis[mid]
        lm = float(lm_map.get(mid, 0.0))
        n_elig += 1
        if not (mid in v12_map and mid in v14_map and mid in s56_map and mid in s38_map):
            n_fallback += 1
            continue
        try:
            cs = pool_map[mid]
            nb = len(orig); n = len(cs)
            assert n >= 2 and cs[0] == orig[0], f'Pool mismatch on {mid}'
            # Verify complete new-model coverage (>=80% finite)
            for jn in ('v12', 'v14', 's56'):
                jd = jmaps[jn][mid]
                fin_c = sum(1 for s in cs if s in jd and jd[s] is not None and _srm.isfinite(float(jd[s])))
                if fin_c < max(2, int(0.8 * n)):
                    raise ValueError(f'Incomplete {jn} coverage on {mid}')

            pol = pol_map.get(mid, 'pos_only')
            ctr = med_off.get(pol, 0.0)
            pcal = bool(cal_ok.get(pol, False))
            nm, nm_ok = auth_nm.get(mid, (float('nan'), False))
            infos = [_mol_info(s) for s in cs]
            acids = [t[2] for t in infos]
            if nm_ok and _srm.isfinite(nm) and nm > 50.0:
                ppm = _srnp.array([(t[1] - nm) / nm * 1e6 if _srm.isfinite(t[1]) else _srnp.nan for t in infos], dtype=_srnp.float64)
            else:
                ppm = _srnp.full(n, _srnp.nan, dtype=_srnp.float64)

            # Novel tail-fill score (used ONLY if nb < 25)
            b_fwd = _sr_blk_from_dicts(cs, n, [(v12_map, 1.15), (v14_map, 1.30)], mid)
            b_xat = _sr_blk_from_dicts(cs, n, [(s56_map, 1.00)], mid)
            nov_sc = _srnp.zeros(n, dtype=_srnp.float64)
            if b_fwd is not None:
                nov_sc += _srnp.where(_srnp.isfinite(b_fwd), b_fwd, 0.0)
            if b_xat is not None:
                nov_sc += _srnp.where(_srnp.isfinite(b_xat), b_xat, 0.0)

            per_mol[mid] = (cs, orig, lm, nov_sc)
            n_complete += 1

            lm_eff = 0.0 if (r1_tau_override is not None) else lm
            prop = _sr_eval_wave2_r1(
                cs, nb, lm_eff, pol, nm, nm_ok, ctr, pcal, ppm, acids,
                jmaps, mid, ice_map, gl_map, v11_map, v10_map, v9_map, cp_map,
            )
            if prop is not None:
                top_i, p1, p2, lane = prop
                r1_props.append((p1, p2, mid, top_i, lane))
        except Exception:
            n_err += 1
            n_fallback += 1

    max_r1_swaps = max(1, int(_srm.floor(len(mids_all) * SR_R1_CAP_FRAC)))
    r1_props.sort(key=lambda x: (-x[0], -x[1], x[2]))
    approved_r1 = {mid: (top_i, lane) for _, _, mid, top_i, lane in r1_props[:max_r1_swaps]}

    new_smis = []
    n_changed = n_top5_chg = n_nov_in = n_ik_dedup = n_mt8_chg = n_r2_sw = r1_sw = r1_nov = 0
    lane_counts = {}

    for mid, orig_str in zip(mids_all, orig_strs):
        orig = base_smis[mid]
        try:
            if mid in per_mol:
                cs, orig, lm, nov_sc = per_mol[mid]
                nb = len(orig); n = len(cs)
                r1_idx, lane = approved_r1.get(mid, (0, 'none'))
                if r1_idx != 0:
                    if r1_tau_override is None:
                        if lane in ('L1_self3p', 'L2_v11'):
                            assert lm < SR_R1_TAU_LIB
                        elif lane == 'L3B_all5':
                            assert lm >= SR_R1_TAU_LIB and r1_idx < nb
                        elif lane == 'L3A_mass':
                            assert r1_idx < nb
                    if not SR_ALLOW_NOVEL_R1:
                        assert r1_idx < nb
                    r1_sw += 1
                    lane_counts[lane] = lane_counts.get(lane, 0) + 1
                    if r1_idx >= nb:
                        r1_nov += 1

                final = [cs[r1_idx]]
                chosen_i = [r1_idx]
                seen_ik = {_mol_info(cs[r1_idx])[0]}
                for bi in range(nb):
                    if bi == r1_idx:
                        continue
                    if len(final) >= 25:
                        break
                    s_b = cs[bi]
                    ik_b = _mol_info(s_b)[0]
                    if r1_idx >= nb and ik_b in seen_ik:
                        n_ik_dedup += 1
                        continue
                    seen_ik.add(ik_b)
                    final.append(s_b)
                    chosen_i.append(bi)
                if len(final) < 25 and n > nb:
                    nov_ord = sorted([i for i in range(nb, n) if i != r1_idx], key=lambda i: (-float(nov_sc[i]), i, cs[i]))
                    for ni in nov_ord:
                        if len(final) >= 25:
                            break
                        s_n = cs[ni]
                        ik_n = _mol_info(s_n)[0]
                        if ik_n in seen_ik:
                            n_ik_dedup += 1
                            continue
                        seen_ik.add(ik_n)
                        final.append(s_n)
                        chosen_i.append(ni)
                n_nov_in += sum(1 for i in chosen_i if i >= nb)
            else:
                final = list(orig)

            # Guarded MASS-TOP8 (Ranks 2..8 stable partition, strict KEEP1, calibrated polarity ONLY!)
            if SR_USE_MT8 and len(final) > 2:
                pol = pol_map.get(mid, 'pos_only')
                nm, nm_ok = auth_nm.get(mid, (float('nan'), False))
                if nm_ok and bool(cal_ok.get(pol, False)) and _srm.isfinite(nm) and nm > 50.0:
                    ctr = med_off.get(pol, 0.0)
                    k = min(len(final), SR_MT8_K)
                    ems = [_mol_info(s)[1] for s in final[:k]]
                    if all(_srm.isfinite(e) for e in ems):
                        ppms_k = [(e - nm) / nm * 1e6 for e in ems]
                        keep = [i for i in range(1, k) if abs(ppms_k[i] - ctr) <= SR_MT8_BAND]
                        drop = [i for i in range(1, k) if abs(ppms_k[i] - ctr) > SR_MT8_BAND]
                        if keep and drop:
                            cand_mt8 = [final[0]] + [final[i] for i in keep] + [final[i] for i in drop] + final[k:]
                            assert cand_mt8[0] == final[0] and sorted(cand_mt8) == sorted(final)
                            if cand_mt8 != final:
                                final = cand_mt8
                                n_mt8_chg += 1

            # cdx Idea #2: Top-1-preserving Base-25 Bounded Rank-2 Swap (strict KEEP1, common finite support, ANY lm!)
            if SR_USE_R2_SWAP and (mid not in approved_r1) and (mid in per_mol) and len(orig) >= 3 and len(final) >= 3:
                bi_p_r2 = [(jmaps['s38'], SR_W38)] + ([(jmaps['s39'], 1.0 - SR_W38)] if SR_W38 < 0.999999 else [])
                orig_set = set(orig)
                bf_r2 = _sr_blk_from_dicts(orig, len(orig), [(jmaps['v12'], 1.15), (jmaps['v14'], 1.30)], mid)
                bx_r2 = _sr_blk_from_dicts(orig, len(orig), [(jmaps['s56'], 1.00)], mid)
                bb_r2 = _sr_blk_from_dicts(orig, len(orig), bi_p_r2, mid)
                ig_r2 = _sr_blk_from_dicts(orig, len(orig), [(ice_map, 1.0), (gl_map, 0.7)], mid)
                if bf_r2 is not None and bx_r2 is not None and bb_r2 is not None:
                    s2o = {s: idx for idx, s in enumerate(orig)}
                    blks_r2 = [bf_r2, bx_r2, bb_r2]
                    stk_r2 = _srnp.vstack(blks_r2)
                    sub_pos = [p for p in range(1, len(final)) if final[p] in s2o and _srnp.all(_srnp.isfinite(stk_r2[:, s2o[final[p]]]))]
                    if len(sub_pos) >= 2 and (1 in sub_pos):
                        mb_r2 = _srnp.mean(stk_r2, axis=0)
                        best_p = max(sub_pos, key=lambda p: float(mb_r2[s2o[final[p]]]))
                        if best_p >= 2:
                            jo = s2o[final[best_p]]
                            r2o = s2o[final[1]]
                            t1c_r2 = sum(1 for bs in blks_r2 if max(sub_pos, key=lambda p: float(bs[s2o[final[p]]])) == best_p)
                            margs_r2 = [float(bs[jo] - bs[r2o]) for bs in blks_r2]
                            ig_ok_r2 = True
                            if ig_r2 is not None and _srm.isfinite(ig_r2[r2o]) and _srm.isfinite(ig_r2[jo]) and float(ig_r2[r2o] - ig_r2[jo]) >= SR_R1_IG_VETO:
                                ig_ok_r2 = False
                            if t1c_r2 >= 2 and float(_srnp.median(margs_r2)) >= SR_R2_BM and min(margs_r2) > SR_R2_MM and ig_ok_r2:
                                final[1], final[best_p] = final[best_p], final[1]
                                assert final[0] == orig[0], f'R2-Swap violated KEEP1 on {mid}'
                                n_r2_sw += 1

            assert 1 <= len(final) <= 25 and len(set(final)) == len(final)
            assert all(s and ';' not in s for s in final)
            if mid not in approved_r1:
                assert final[0] == orig[0], f'Unexpected R1 move on {mid}'
            if final != orig:
                n_changed += 1
                if final[:5] != orig[:5]:
                    n_top5_chg += 1
            new_smis.append(';'.join(final))
        except Exception:
            n_err += 1
            n_fallback += 1
            new_smis.append(orig_str)

    out_df = sub_df.copy()
    out_df['smiles'] = new_smis
    assert out_df['molecule_id'].tolist() == mids_all
    assert len(out_df) == len(sub_df)
    assert r1_sw <= max_r1_swaps

    return out_df, dict(
        ret=st_ret, models=st_mod,
        prio_lo=len(prio_lo), prio_hi=len(prio_hi), pref_l3a=n_pref_l3a, pref_l3b=n_pref_l3b,
        cal_ok=cal_ok, med_off=med_off,
        n_elig=n_elig, n_complete=n_complete, n_changed=n_changed, n_top5_chg=n_top5_chg,
        n_nov_in=n_nov_in, n_ik_dedup=n_ik_dedup, n_mt8_chg=n_mt8_chg, n_r2_sw=n_r2_sw,
        r1_moved=r1_sw, r1_nov=r1_nov, lanes=lane_counts,
        r1_proposed=len(r1_props), r1_cap=max_r1_swaps, n_fallback=n_fallback, n_err=n_err,
    )


def _sr_overlay_main(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _srt.time()
    nb_t0 = float(g.get('NB_T0', t0))
    el_h = (t0 - nb_t0) / 3600.0
    sub_path = _sro.path.join(work, 'submission.csv')
    sub = _srpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    audit = dict(
        tag=SR_TAG, w38=SR_W38, tau=SR_R1_TAU_LIB, bm=SR_R1_MIN_BM, mm=SR_R1_MIN_MM, cap=SR_R1_CAP_FRAC,
        allow_nov_r1=SR_ALLOW_NOVEL_R1, l3a=SR_USE_L3A, l3a_ppm=SR_L3A_PPM_OUT,
        l2=SR_USE_L2, l3b=SR_USE_L3B, mt8=SR_USE_MT8,
        rerun=rerun, session_h=round(el_h, 3), molecules=len(sub),
    )

    if rerun and el_h > SR_START_MAX_H:
        audit['skipped'] = f'session {el_h:.2f}h > {SR_START_MAX_H}h'
        _srj.dump(audit, open(_sro.path.join(work, f'{SR_TAG}_audit.json'), 'w'), indent=1, default=str)
        print(f'[{SR_TAG}] SKIPPED (time guard):', audit['skipped'], flush=True)
        return audit

    deadline = nb_t0 + SR_ABORT_H * 3600.0 if rerun else float('inf')
    s37_dir = _sr_find_dir('S37_BUNDLE_DIR', 'src/s35_v12_infer.py', ['casmi26-s37-v12v14-bundle'])
    res_dir = _sr_find_dir('S55RES_BUNDLE_DIR', 's55s56_pkg/s55_s56_infer.py', ['casmi26-s55-residual-repack', 'casmi26-s55-residual-bundle', 'casmi26-s55s56-breakthrough-bundle'])
    dev = _srtch.device('cuda' if _srtch.cuda.is_available() else 'cpu')
    test_df = _srpd.read_parquet(_srP(str(g['COMP'])) / 'test.parquet')
    lm_map = _sr_libmax(work, g)

    out_df, st_prod = _sr_run_once(sub, test_df, lm_map, s37_dir, res_dir, dev, deadline, work, g)
    audit['prod'] = st_prod

    # Commit active-path selftest on multi-candidate rows (exercises L1/L2/L3A/MT8 + L3B cleanly in-memory!)
    if not rerun:
        multi_df = sub[sub['smiles'].map(lambda s: len([t for t in str(s).split(';') if t]) >= 2)].copy()
        if len(multi_df) >= 1:
            _, st_test_lo = _sr_run_once(
                multi_df, test_df, lm_map, s37_dir, res_dir, dev, float('inf'), work, g,
                r1_tau_override=0.99, force_score_all=True,
            )
            audit['commit_selftest_lo'] = st_test_lo
            assert st_test_lo['n_complete'] >= 1 and st_test_lo['n_err'] == 0, f'Selftest_lo fail: {st_test_lo}'
            if SR_USE_L3B:
                _, st_test_hi = _sr_run_once(
                    multi_df, test_df, lm_map, s37_dir, res_dir, dev, float('inf'), work, g,
                    r1_tau_override=None, force_score_all=True,
                )
                audit['commit_selftest_hi'] = st_test_hi
                assert st_test_hi['n_complete'] >= 1 and st_test_hi['n_err'] == 0, f'Selftest_hi fail: {st_test_hi}'
        assert st_prod['n_err'] == 0, f'Commit prod errors: {st_prod}'

    audit['elapsed_s'] = round(_srt.time() - t0, 1)
    _srj.dump(audit, open(_sro.path.join(work, f'{SR_TAG}_audit.json'), 'w'), indent=1, default=str)

    _srsh.copyfile(sub_path, _sro.path.join(work, f'submission_pre_{SR_TAG}.csv'))
    tmp = sub_path + f'.{SR_TAG}_tmp'
    out_df.to_csv(tmp, index=False)
    assert _srpd.read_csv(tmp, dtype=str, keep_default_na=False).equals(out_df), 'CSV roundtrip mismatch!'
    _sro.replace(tmp, sub_path)
    print(f'[{SR_TAG}] COMPLETE:', _srj.dumps(audit, default=str), flush=True)
    return audit


try:
    _sr_overlay_main()
except Exception:
    _srtb.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print(f'[{SR_TAG}] Unexpected error in rerun: exact 0.532 control submission.csv kept untouched!', flush=True)
'''


WAVE2_PRESETS = {
    "p4_full": dict(
        slug="casmi26-s55-w2-p4-full",
        title="CASMI26 S55 W2 P4 Full",
        tag="s55_w2_p4_full",
        r1_tau_lib=0.80, r1_min_bm=0.50, r1_min_mm=0.15, r1_cap_frac=0.16,
        w38=1.00, allow_novel_r1=True, use_neg_acid=True,
        use_l3a=True, l3a_ppm_out=9.5, use_l2=True, use_l3b=True, use_mt8=True,
    ),
    "p2_tightfull": dict(
        slug="casmi26-s55-w2-p2-tightfull",
        title="CASMI26 S55 W2 P2 TightFull",
        tag="s55_w2_p2_tightfull",
        r1_tau_lib=0.75, r1_min_bm=0.90, r1_min_mm=0.15, r1_cap_frac=0.14,
        w38=1.00, allow_novel_r1=True, use_neg_acid=True,
        use_l3a=True, l3a_ppm_out=9.5, use_l2=True, use_l3b=True, use_mt8=True,
    ),
    "p3_safeplus": dict(
        slug="casmi26-s55-w2-p3-safeplus",
        title="CASMI26 S55 W2 P3 SafePlus",
        tag="s55_w2_p3_safeplus",
        r1_tau_lib=0.80, r1_min_bm=0.50, r1_min_mm=0.15, r1_cap_frac=0.16,
        w38=1.00, allow_novel_r1=True, use_neg_acid=True,
        use_l3a=True, l3a_ppm_out=9.5, use_l2=True, use_l3b=False, use_mt8=True,
        use_r2_swap=True, noncomp=True,
    ),
    "b25_full": dict(
        slug="casmi26-s55-w2-b25-full",
        title="CASMI26 S55 W2 B25 Full",
        tag="s55_w2_b25_full",
        r1_tau_lib=0.80, r1_min_bm=0.50, r1_min_mm=0.15, r1_cap_frac=0.16,
        w38=1.00, allow_novel_r1=False, use_neg_acid=True,
        use_l3a=True, l3a_ppm_out=9.5, use_l2=True, use_l3b=True, use_mt8=True,
        use_r2_swap=True, noncomp=True,
    ),
}


def build_wave2_notebook(out_dir: Path, cfg: dict) -> Path:
    ctrl_nb = json.loads(CTRL_NB.read_text(encoding="utf-8"))
    ctrl_meta = json.loads(CTRL_META.read_text(encoding="utf-8"))
    assert len(ctrl_nb["cells"]) == 43, f"Expected 43 cells in 0.532 control, got {len(ctrl_nb['cells'])}"

    cell_src = CELL42_W2_TEMPLATE
    reps = {
        "__TAG__": cfg["tag"],
        "__TAG_REPR__": repr(cfg["tag"]),
        "__K_NOV__": repr(int(cfg.get("k_nov", 12))),
        "__W38__": repr(float(cfg["w38"])),
        "__R1_TAU_LIB__": repr(float(cfg["r1_tau_lib"])),
        "__R1_MIN_BM__": repr(float(cfg["r1_min_bm"])),
        "__R1_MIN_MM__": repr(float(cfg["r1_min_mm"])),
        "__R1_CAP_FRAC__": repr(float(cfg["r1_cap_frac"])),
        "__ALLOW_NOVEL_R1__": repr(bool(cfg["allow_novel_r1"])),
        "__USE_NEG_ACID__": repr(bool(cfg["use_neg_acid"])),
        "__USE_L3A__": repr(bool(cfg["use_l3a"])),
        "__L3A_PPM_OUT__": repr(float(cfg["l3a_ppm_out"])),
        "__USE_L2__": repr(bool(cfg["use_l2"])),
        "__USE_L3B__": repr(bool(cfg["use_l3b"])),
        "__USE_MT8__": repr(bool(cfg["use_mt8"])),
        "__USE_R2_SWAP__": repr(bool(cfg.get("use_r2_swap", False))),
        "__NONCOMP__": repr(bool(cfg.get("noncomp", True))),
        "__V12_SHAS__": repr(V12_SHAS),
        "__V14_SHAS__": repr(V14_SHAS),
        "__S56_SHAS__": repr(S56_SHAS),
    }
    for k, v in reps.items():
        cell_src = cell_src.replace(k, v)

    ast.parse(cell_src)
    c_sha = hashlib.sha256(cell_src.encode("utf-8")).hexdigest()
    c_b64 = base64.b64encode(zlib.compress(cell_src.encode("utf-8"), 9)).decode("ascii")
    wrapper_src = (
        f"# ===== {cfg['tag']}: Wave 2 Pure-0.532 Multi-Lane R1 + Guarded MT8 (zlib+SHA256, 0-leak) =====\n"
        f"import base64 as _srb, hashlib as _srh, zlib as _srz\n"
        f"_sr_code = _srz.decompress(_srb.b64decode('{c_b64}')).decode('utf-8')\n"
        f"assert _srh.sha256(_sr_code.encode('utf-8')).hexdigest() == '{c_sha}'\n"
        f"exec(compile(_sr_code, '{cfg['tag']}.py', 'exec'), globals())\n"
    )
    ast.parse(wrapper_src)

    new_nb = copy.deepcopy(ctrl_nb)
    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in wrapper_src.splitlines()],
    }
    new_nb["cells"].insert(42, new_cell)
    assert len(new_nb["cells"]) == 44

    # Hard byte-identity assertions: ALL 42 upstream cells + final proof cell 100.000% untouched!
    for i in range(42):
        assert new_nb["cells"][i] == ctrl_nb["cells"][i], f"Control cell {i} mutated!"
    assert new_nb["cells"][43] == ctrl_nb["cells"][42], "Final proof cell mutated!"

    slug = cfg["slug"]
    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_bytes = json.dumps(new_nb, separators=(",", ":")).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook exceeds 1 MiB: {len(nb_bytes):,} B"
    nb_path.write_bytes(nb_bytes)

    meta = copy.deepcopy(ctrl_meta)
    meta["id"] = f"intoxicatinglips/{slug}"
    meta["title"] = cfg["title"]
    meta["code_file"] = f"{slug}.ipynb"
    ds = list(meta["dataset_sources"])
    ks = list(meta.get("kernel_sources", []))
    if "intoxicatinglips/casmi26-s37-v12v14-bundle" not in ds:
        ds.append("intoxicatinglips/casmi26-s37-v12v14-bundle")
    if REPACK_KERNEL not in ks:
        ks.append(REPACK_KERNEL)
    assert "intoxicatinglips/casmi26-s39-dual-whole-db-bundle" not in ds
    assert "intoxicatinglips/casmi26-s52g-confidence-tail-guard" not in ds
    meta["dataset_sources"] = ds
    meta["kernel_sources"] = ks
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["p4_full", "p2_tightfull", "p3_safeplus", "b25_full"]
    for name in targets:
        cfg = WAVE2_PRESETS[name]
        out_d = ROOT / "notebooks/submission" / cfg["slug"]
        p = build_wave2_notebook(out_d, cfg)
        print(f"BUILT {name:14s} -> {p} ({p.stat().st_size:,} B, 42/42 pure 0.532 verified!)")
