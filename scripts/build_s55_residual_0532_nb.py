#!/usr/bin/env python3
"""Byte-Identical 0.532 Control + Micro-Invasive Cell 41 s0 Export + Residual Orthogonal Fusion (`S55-RES`).

Built strictly on top of `control_cosmorin_0532_exact` (`59741605`, verified `0.532` Public LB!):
  - ZERO `Cell 9 (s52b_pool_guard)` monkey-patching!
  - ZERO `NEON17_LIB_SHIELD_TAU` changes (`0.80` untouched)!
  - ZERO `pool_meta.parquet` filename collision (BioNP table stored as `bionp_547k_meta.parquet`!)
  - ZERO slow incremental `ICE/GL` on novel candidates!
  - Cells `0..40` + proof cell (`43`) are 100.000% BYTE-IDENTICAL to `59741605` (and when
    `export_neon17_s0=False`, ALL `42/42` cells remain 100.000% byte-identical!).
  - When `export_neon17_s0=True`, Cell 41 adds a purely read-only SMILES-keyed export of
    `{sc, sig, sig_self}` (guarded by `sub_path.resolve() == Path("/kaggle/working/submission.csv").resolve()`
    so Commit's 4-mol selftest NEVER pollutes globals, while hard-asserting export validity & finiteness!).
  - Cell 42 upgrades to true continuous fusion `s = s0 + w_log * z_new` (1..n-1 R2-25 standardization,
    `lm < 0.80` priority-first scheduling, per-seed `RRF(k=4)` for 2xV14, per-seed z-norm for 2xS56-v2),
    optional online-proven `Zero-ICEBERG Self3P + RejR1 + ICE/GL & NEON17 soft-veto` R1 promotion
    (CLEAN_F0 verified: `TP/FP = 80/1`, `98.8%` precision, `5/5` Murcko folds, `p=1.000`, zero C1/C2 drop!),
    and strict per-molecule complete-coverage fail-closed fallback to exact `0.532`.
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

V12_DEFAULT_SHAS = [
    ("v12_xl_full_s42.pt", "3a8c2d4b1c8d8564b173bb8ab830ca918b296c1346742765cdd0933cae4e5e54"),
    ("v12_xl_full_s137.pt", "cbe97350cf1f7c61cea4958c754d314d25a19ebf7a8678ffdc74f6521b8e1400"),
]


def patch_cell41_export_s0(src: str) -> str:
    """Micro-invasive, strictly read-only SMILES-keyed export of Cell 41 `{sc, sig, sig_self}`.
    ZERO changes to ordering logic, `reordered`, `new_df`, or `submission.csv` bytes!"""
    a1 = "    new_preds: List[str] = []\n"
    r1 = "    new_preds: List[str] = []\n    _s0_export_map: Dict[str, Dict[str, tuple]] = {}\n"
    assert src.count(a1) == 1, "Cell 41 anchor 1 missing"
    out = src.replace(a1, r1, 1)

    a2 = '        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"\n'
    r2 = (
        '        assert reordered[0] == top25[0], "KEEP1 SMILES violation!"\n'
        '        _s0_mol = {top25[i]: (float(sc[i]), float(sig[i]), float(sig_self[i])) for i in range(K)}\n'
        '        assert set(_s0_mol.keys()) == set(reordered), f"s0 export SMILES mismatch on {mid}"\n'
        '        assert all(math.isfinite(v) for _t in _s0_mol.values() for v in _t), f"non-finite s0 export on {mid}"\n'
        '        _s0_export_map[mid] = _s0_mol\n'
    )
    assert out.count(a2) == 1, "Cell 41 anchor 2 missing"
    out = out.replace(a2, r2, 1)

    a3 = '    audit.update(\n        status="written",\n'
    r3 = (
        '    assert len(_s0_export_map) == len(active_set), f"s0 export count {len(_s0_export_map)} != {len(active_set)}"\n'
        '    if sub_path.resolve() == Path("/kaggle/working/submission.csv").resolve():\n'
        '        globals()["_NEON17_EXPORT"] = _s0_export_map\n'
        '    audit.update(\n        status="written",\n'
        '        s0_export_ok=True,\n'
        '        s0_export_mols=len(_s0_export_map),\n'
    )
    assert out.count(a3) == 1, "Cell 41 anchor 3 missing"
    out = out.replace(a3, r3, 1)

    a4 = '                assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"\n'
    r4 = (
        '                assert _st_aud.get("r1_moved", -1) == 0, f"KEEP1 violation: {_st_aud}"\n'
        '                assert _st_aud.get("s0_export_ok") is True and _st_aud.get("s0_export_mols", 0) >= 1, f"s0 export selftest fail: {_st_aud}"\n'
    )
    assert out.count(a4) == 1, "Cell 41 anchor 4 missing"
    out = out.replace(a4, r4, 1)

    a5 = '                        "jn4_cache_keys", "n_jn4_used", "n_jn4_full4", "reranked", "top5_changed", "r1_moved", "seconds"\n'
    r5 = '                        "jn4_cache_keys", "n_jn4_used", "n_jn4_full4", "reranked", "top5_changed", "r1_moved", "s0_export_ok", "s0_export_mols", "seconds"\n'
    assert out.count(a5) == 1, "Cell 41 anchor 5 missing"
    out = out.replace(a5, r5, 1)

    ast.parse(out)
    return out


CELL42_TEMPLATE = r'''# ===== __TAG__: Byte-Identical 0.532 Control + Continuous s0 Residual Fusion (V12 + V14-RRF + S56-v2) =====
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
SR_MODE = __MODE_REPR__          # 'base25_only' or 'bionp_residual'
SR_W_LOG = __W_LOG__
SR_LM_THR = __LM_THR__           # 9.99 (unlocks R2-25 everywhere; lm<0.80 scheduled FIRST!) or 0.80
SR_K_NOV = __K_NOV__             # 12 for BioNP-547k
SR_IX_NOV_LO = __IX_NOV_LO__     # 8.0 for lm<0.80
SR_IX_NOV_HI = __IX_NOV_HI__     # 18.0 for lm>=0.80
SR_S3839_W = __S3839_W__         # 0.0 default
SR_R2_START_IDX = __R2_START_IDX__  # 1 (R2-25 only standardization, CLEAN_F0 verified!)
SR_ENABLE_R1 = __ENABLE_R1__     # False for Sub 1 (KEEP1), True for Sub 2 (Zero-ICEBERG Self3P + RejR1)
SR_R1_TAU_LIB = __R1_TAU_LIB__   # 0.75
SR_R1_MIN_TOP1 = 2
SR_R1_MIN_BM = __R1_MIN_BM__     # 0.90
SR_R1_MIN_MM = __R1_MIN_MM__     # 0.15 (T2B default)
SR_R1_BLK_VETO = 0.80
SR_R1_IG_VETO = __R1_IG_VETO__   # 1.20 (ICE+GL soft veto ONLY, never required YES vote!)
SR_R1_NEON_VETO = __R1_NEON_VETO__  # 1.50 (8xNEON17 sig_self soft veto ONLY!)
SR_R1_REJ_TAU = __R1_REJ_TAU__   # 0.65 (None to disable RejR1)
SR_R1_REJ_MED = __R1_REJ_MED__   # 9.0
SR_R1_REJ_MIN = __R1_REJ_MIN__   # 4
SR_R1_CAP_FRAC = __R1_CAP_FRAC__ # 0.10 (10% max R1 swaps, exact T2B cap!)
SR_V12_SHAS = __V12_SHAS__
SR_V14_SHAS = __V14_SHAS__
SR_S56_SHAS = __S56_SHAS__
SR_W_NEW = [('v12', 1.15), ('v14', 1.30), ('s56', 0.90)]
SR_START_MAX_H = 7.90
SR_ABORT_H = 8.60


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


def _sr_z_rrf(vals_by_j, weights, start_idx=0, rrf_alpha=0.25):
    n = len(vals_by_j[0])
    out = _srnp.full(n, _srnp.nan, dtype=_srnp.float64)
    sub_n = n - start_idx
    if sub_n < 2:
        return None
    nz = _srnp.zeros(sub_n, dtype=_srnp.float64)
    nr = _srnp.zeros(sub_n, dtype=_srnp.float64)
    dn = _srnp.zeros(sub_n, dtype=_srnp.float64)
    for v_full, w in zip(vals_by_j, weights):
        v = v_full[start_idx:]
        ok = _srnp.isfinite(v)
        if int(ok.sum()) < 2:
            continue
        sd = float(_srnp.std(v[ok]))
        if sd < 1e-8:
            continue
        z = _srnp.zeros(sub_n, dtype=_srnp.float64)
        z[ok] = _srnp.clip((v[ok] - float(_srnp.mean(v[ok]))) / sd, -4.0, 4.0)
        ord_i = _srnp.argsort(-v[ok], kind='stable')
        rk = _srnp.empty(int(ok.sum()), dtype=_srnp.float64)
        rk[ord_i] = _srnp.arange(1, int(ok.sum()) + 1, dtype=_srnp.float64)
        rrf = 1.0 / (4.0 + rk)
        rsd = max(float(_srnp.std(rrf)), 1e-8)
        rf = _srnp.zeros(sub_n, dtype=_srnp.float64)
        rf[ok] = (rrf - float(_srnp.mean(rrf))) / rsd
        nz[ok] += w * z[ok]
        nr[ok] += w * rf[ok]
        dn[ok] += w
    if not _srnp.any(dn > 0):
        return None
    res = _srnp.where(dn > 0, ((1.0 - rrf_alpha) * nz + rrf_alpha * nr) / _srnp.maximum(dn, 1e-8), _srnp.nan)
    ok = _srnp.isfinite(res)
    if int(ok.sum()) < 2:
        return None
    sd_o = float(_srnp.std(res[ok]))
    if sd_o < 1e-8:
        return None
    res[ok] = (res[ok] - float(_srnp.mean(res[ok]))) / sd_o
    out[start_idx:] = res
    return out


def _sr_retrieve_bionp_clean(active_mids, base_smis, test_df, lm_map, res_dir, dev, top_novel, deadline):
    """Retrieve BioNP-547k novel candidates using clean non-colliding `bionp_547k_meta.parquet` + S38/S39."""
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
            nov_cap = max(top_novel, max(0, 25 - len(orig)))
            pick_nov, seen_s = [], set(orig)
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
    """Score pool_map (with `lm<0.80` priority-first prefix ordering!) with 2xV12 + 2xV14(RRF) + 2xS56-v2(z)."""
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

    # Zero-padded priority prefix guarantees `sorted(mids)` inside V12/V14/S56 scores lm<0.80 FIRST!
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

    # 1. V12-XL (2 seeds; strict intersection of both seeds + both chunks!)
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

    # 2. V14-D3 (2 seeds fused via CLEAN_F0-verified per-seed RRF(k=4), +0.0058 over raw avg!)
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
                acc = _srnp.zeros(len(valid_s), dtype=_srnp.float64)
                for d in ds:
                    vals = _srnp.array([float(d[s]) for s in valid_s], dtype=_srnp.float64)
                    ord_s = _srnp.argsort(-vals, kind='mergesort')
                    rk = _srnp.empty(len(valid_s), dtype=_srnp.float64)
                    rk[ord_s] = 1.0 / (4.0 + _srnp.arange(1, len(valid_s) + 1, dtype=_srnp.float64))
                    rsd = max(float(_srnp.std(rk)), 1e-8)
                    acc += (rk - float(_srnp.mean(rk))) / rsd
                acc /= float(n_v14)
                v14_map[mid] = {s: float(v) for s, v in zip(valid_s, acc)}
    st_all['v14'] = dict(n_seeds=len(v14_seeds), req=n_v14, n=len(v14_map),
                         s=round(sum(float(r.get('elapsed_s', 0.0)) for r in v14_recs), 2))

    # 3. S56-v2 Full (2 seeds fused via per-seed z-norm; strict intersection across both seeds!)
    # Priority-ordered pool for S56: rename molecule_id cleanly via shallow wrapper view of test_df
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


def _sr_eval_self3p_r1(cs, lm, jmaps, mid, zn_all, ice_map, gl_map, neon_exp):
    """Online-proven (+0.004 T2B) Zero-ICEBERG Self3P + RejR1 with ICE/GL & 8xNEON17 soft-veto shields!"""
    if (not SR_ENABLE_R1) or lm >= SR_R1_TAU_LIB or len(cs) < 2:
        return None
    n = len(cs)

    def _blk(pairs):
        bn = _srnp.zeros(n, dtype=_srnp.float64)
        bd = _srnp.zeros(n, dtype=_srnp.float64)
        for jn, w in pairs:
            jd = jmaps.get(jn, {}).get(mid) or {}
            v = _srnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _srnp.nan for s in cs], dtype=_srnp.float64)
            z = _sr_mad_z(v)
            ok = _srnp.isfinite(z)
            bn[ok] += w * z[ok]; bd[ok] += w
        if int((bd > 0).sum()) < 2:
            return None
        return _srnp.where(bd > 0, bn / _srnp.maximum(bd, 1e-8), _srnp.nan)

    # Zero-ICEBERG Self3P voting blocks (100% symmetric over Base-25 + Novel-12!)
    b_fwd = _blk([('v12', 1.15), ('v14', 1.30)])
    b_xat = _blk([('s56', 1.00)])
    b_bi = _blk([('s38', 0.50), ('s39', 0.50)])
    blks = [b for b in (b_fwd, b_xat, b_bi) if b is not None]
    if len(blks) < 2:
        return None

    # Soft-veto shields ONLY (NEVER required YES votes; NEVER block unscored novel cands!)
    ig_bn = _srnp.zeros(n, dtype=_srnp.float64); ig_bd = _srnp.zeros(n, dtype=_srnp.float64)
    for mp, w in ((ice_map, 1.0), (gl_map, 0.7)):
        jd = mp.get(mid) or {}
        v = _srnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _srnp.nan for s in cs], dtype=_srnp.float64)
        z = _sr_mad_z(v); ok = _srnp.isfinite(z)
        ig_bn[ok] += w * z[ok]; ig_bd[ok] += w
    b_ig = _srnp.where(ig_bd > 0, ig_bn / _srnp.maximum(ig_bd, 1e-8), _srnp.nan) if int((ig_bd > 0).sum()) >= 2 else None

    b_ne = None
    ne_d = (neon_exp or {}).get(mid)
    if isinstance(ne_d, dict):
        v_ne = _srnp.array([float(ne_d[s][2]) if (s in ne_d and len(ne_d[s]) >= 3) else _srnp.nan for s in cs], dtype=_srnp.float64)
        z_ne = _sr_mad_z(v_ne)
        if int(_srnp.isfinite(z_ne).sum()) >= 2:
            b_ne = z_ne

    mb = _srnp.nanmean(_srnp.vstack(blks), axis=0)
    if not _srnp.any(_srnp.isfinite(mb)):
        return None

    # Path A: Zero-ICEBERG Self3P Consensus (priority tier +10.0)
    top = int(_srnp.nanargmax(mb))
    if top != 0:
        t1c = sum(1 for bs in blks if _srnp.isfinite(bs[top]) and int(_srnp.nanargmax(bs)) == top)
        margs = [float(bs[top] - bs[0]) for bs in blks if _srnp.isfinite(bs[top]) and _srnp.isfinite(bs[0])]
        if len(margs) >= 2:
            bm, mm = float(_srnp.median(margs)), float(min(margs))
            no_v = all((float(bs[0] - bs[top]) < SR_R1_BLK_VETO) for bs in blks if _srnp.isfinite(bs[top]) and _srnp.isfinite(bs[0]))
            if SR_R1_IG_VETO is not None and b_ig is not None and _srnp.isfinite(b_ig[top]) and _srnp.isfinite(b_ig[0]):
                if float(b_ig[0] - b_ig[top]) >= SR_R1_IG_VETO:
                    no_v = False
            if SR_R1_NEON_VETO is not None and b_ne is not None and _srnp.isfinite(b_ne[top]) and _srnp.isfinite(b_ne[0]):
                if float(b_ne[0] - b_ne[top]) >= SR_R1_NEON_VETO:
                    no_v = False
            if t1c >= SR_R1_MIN_TOP1 and bm >= SR_R1_MIN_BM and mm > SR_R1_MIN_MM and no_v:
                return (top, bm + 10.0, mm, 'self3p')

    # Path B: RejR1 (Universal Self3P rejection of Base-R1 on lm < 0.65; rescues C3 novel & neg_only!)
    if SR_R1_REJ_TAU is not None and lm < SR_R1_REJ_TAU:
        rks = [int(_srnp.sum(_srnp.where(_srnp.isfinite(bs), bs, -1e9) > bs[0])) + 1 for bs in blks if _srnp.isfinite(bs[0])]
        if len(rks) >= 2:
            med_rk, min_rk = float(_srnp.median(rks)), int(min(rks))
            vb_ok = True
            if SR_R1_IG_VETO is not None and b_ig is not None and _srnp.isfinite(b_ig[0]):
                rk_ig = int(_srnp.sum(_srnp.where(_srnp.isfinite(b_ig), b_ig, -1e9) > b_ig[0])) + 1
                if rk_ig <= 2:
                    vb_ok = False
            if SR_R1_NEON_VETO is not None and b_ne is not None and _srnp.isfinite(b_ne[0]):
                rk_ne = int(_srnp.sum(_srnp.where(_srnp.isfinite(b_ne), b_ne, -1e9) > b_ne[0])) + 1
                if rk_ne <= 2:
                    vb_ok = False
            if vb_ok and zn_all is not None and med_rk >= SR_R1_REJ_MED and min_rk >= SR_R1_REJ_MIN:
                cb = int(max(range(1, n), key=lambda k: float(zn_all[k]) if _srnp.isfinite(zn_all[k]) else -1e9))
                return (cb, med_rk / 10.0, min_rk / 10.0, 'rej_r1')
    return None


def _sr_run_once(sub_df, test_df, lm_map, s37_dir, res_dir, dev, deadline, work, g, *, lm_thr_eff, r1_tau_override=None):
    from rdkit import Chem as _srChem
    _ik_cache = {}
    def _ik14(smi):
        v = _ik_cache.get(smi)
        if v is None:
            try:
                m = _srChem.MolFromSmiles(smi)
                v = _srChem.MolToInchiKey(m)[:14] if m is not None else smi
            except Exception:
                v = smi
            _ik_cache[smi] = v
        return v

    neon_exp = g.get('_NEON17_EXPORT') if isinstance(g.get('_NEON17_EXPORT'), dict) else {}
    c2s = g.get('_C2_E160_STATE') if isinstance(g.get('_C2_E160_STATE'), dict) else {}
    ice_map = c2s.get('_ice_out') if isinstance(c2s.get('_ice_out'), dict) else {}
    gl_map = c2s.get('_gl_out') if isinstance(c2s.get('_gl_out'), dict) else {}

    mids_all = sub_df['molecule_id'].astype(str).tolist()
    orig_strs = sub_df['smiles'].tolist()
    base_smis = {m: [t for t in str(s).split(';') if t][:25] for m, s in zip(mids_all, orig_strs)}

    # Priority schedule: ALWAYS score lm < 0.80 molecules FIRST, then lm >= 0.80 SECOND!
    if SR_MODE == 'base25_only':
        raw_act = [m for m in mids_all if float(lm_map.get(m, 0.0)) < lm_thr_eff and len(base_smis[m]) >= 2]
        prio_mids = [m for m in raw_act if float(lm_map.get(m, 0.0)) < 0.80] + [m for m in raw_act if float(lm_map.get(m, 0.0)) >= 0.80]
        pool_map = {m: list(base_smis[m]) for m in prio_mids}
        s38_map, s39_map, st_ret = {}, {}, dict(mode='base25_only', active=len(prio_mids))
    else:
        raw_act = [m for m in mids_all if float(lm_map.get(m, 0.0)) < lm_thr_eff and len(base_smis[m]) >= 1]
        prio_mids = [m for m in raw_act if float(lm_map.get(m, 0.0)) < 0.80] + [m for m in raw_act if float(lm_map.get(m, 0.0)) >= 0.80]
        pool_map, s38_map, s39_map, st_ret = _sr_retrieve_bionp_clean(
            prio_mids, base_smis, test_df, lm_map, res_dir, dev, top_novel=SR_K_NOV, deadline=deadline,
        )

    v12_map, v14_map, s56_map, st_mod = _sr_score_all_new_models(pool_map, prio_mids, test_df, s37_dir, res_dir, dev, deadline, work)
    jmaps = dict(v12=v12_map, v14=v14_map, s56=s56_map, s38=s38_map, s39=s39_map)

    per_mol = {}
    r1_props = []
    n_elig = n_complete = n_s0_used = n_fallback = n_err = 0
    for mid, orig_str in zip(mids_all, orig_strs):
        orig = base_smis[mid]
        lm = float(lm_map.get(mid, 0.0))
        if mid not in pool_map or lm >= lm_thr_eff:
            continue
        n_elig += 1
        # Invariant #3: STRICT complete coverage across ALL 3 orthogonal new model families!
        if not (mid in v12_map and mid in v14_map and mid in s56_map):
            n_fallback += 1
            continue
        try:
            cs = pool_map[mid]
            nb = len(orig)
            n = len(cs)
            assert n >= 2 and cs[0] == orig[0], f'Pool mismatch on {mid}'

            arrs, wts = [], []
            for jn, jw in SR_W_NEW:
                jd = jmaps[jn][mid]
                v = _srnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _srnp.nan for s in cs], dtype=_srnp.float64)
                if int(_srnp.isfinite(v).sum()) < max(2, int(0.8 * n)):
                    raise ValueError(f'Incomplete {jn} coverage on {mid}')
                arrs.append(v); wts.append(jw)
            if SR_S3839_W > 0.0 and mid in s38_map and mid in s39_map:
                for jn in ('s38', 's39'):
                    jd = jmaps[jn][mid]
                    v = _srnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _srnp.nan for s in cs], dtype=_srnp.float64)
                    if int(_srnp.isfinite(v).sum()) >= 2:
                        arrs.append(v); wts.append(SR_S3839_W)

            # CLEAN_F0 verified: 1..n-1 standardization for R2-25 (when n >= 3; fallback 0..n-1 if n==2)
            st_i = SR_R2_START_IDX if n >= 3 else 0
            z_r2 = _sr_z_rrf(arrs, wts, start_idx=st_i, rrf_alpha=0.25)
            if z_r2 is None:
                n_fallback += 1
                continue
            z_r2 = _srnp.where(_srnp.isfinite(z_r2), z_r2, 0.0)
            zn_all = _sr_z_rrf(arrs[:3], wts[:3], start_idx=0, rrf_alpha=0.25) if SR_ENABLE_R1 else None

            # Continuous s0 from Cell 41 `_NEON17_EXPORT` keyed strictly by SMILES (fallback -log1p(ix)!)
            ne_d = neon_exp.get(mid) if isinstance(neon_exp, dict) else None
            ix_nov = SR_IX_NOV_HI if lm >= 0.80 else SR_IX_NOV_LO
            prior = _srnp.empty(n, dtype=_srnp.float64)
            used_s0_here = False
            for i in range(nb):
                smi_i = cs[i]
                if isinstance(ne_d, dict) and smi_i in ne_d and _srm.isfinite(float(ne_d[smi_i][0])):
                    prior[i] = float(ne_d[smi_i][0])
                    used_s0_here = True
                else:
                    prior[i] = -_srm.log1p(i)
            for i in range(nb, n):
                prior[i] = -_srm.log1p(ix_nov + 0.15 * (i - nb))
            if used_s0_here:
                n_s0_used += 1

            sc = prior + SR_W_LOG * z_r2
            per_mol[mid] = (cs, orig, lm, sc)
            n_complete += 1

            if SR_ENABLE_R1:
                lm_r1 = 0.0 if (r1_tau_override is not None) else lm
                prop = _sr_eval_self3p_r1(cs, lm_r1, jmaps, mid, zn_all, ice_map, gl_map, neon_exp)
                if prop is not None:
                    top_i, p1, p2, pkind = prop
                    r1_props.append((p1, p2, mid, top_i, pkind))
        except Exception:
            n_err += 1
            n_fallback += 1

    max_r1_swaps = 0 if (not SR_ENABLE_R1) else max(1, int(_srm.floor(len(mids_all) * SR_R1_CAP_FRAC)))
    r1_props.sort(key=lambda x: (-x[0], -x[1], x[2]))
    approved_r1 = {mid: (top_i, pk) for _, _, mid, top_i, pk in r1_props[:max_r1_swaps]}

    new_smis = []
    n_changed = n_top5_chg = n_nov_in = n_ik_dedup = r1_sw = r1_self3p = r1_rej = r1_nov = 0
    for mid, orig_str in zip(mids_all, orig_strs):
        if mid not in per_mol:
            new_smis.append(orig_str)
            continue
        cs, orig, lm, sc = per_mol[mid]
        nb = len(orig); n = len(cs)
        try:
            r1_idx = 0
            if mid in approved_r1:
                r1_idx, pk = approved_r1[mid]
                if r1_tau_override is None:
                    assert lm < SR_R1_TAU_LIB
                r1_sw += 1
                if pk == 'self3p': r1_self3p += 1
                else: r1_rej += 1
                if r1_idx >= nb: r1_nov += 1

            # Deterministic tie-breaking: (-sc[i], orig_idx, smi)
            if SR_MODE == 'pure_r1_only':
                # Pure 0.532 R2-25 preservation: ZERO reordering of original base candidates!
                # Only move approved Self3P winner to Rank-1 (if swapped) and append BioNP in empty tail slots if len < 25.
                final = [cs[r1_idx]]
                chosen_i = [r1_idx]
                seen_ik = {_ik14(cs[r1_idx])}
                for bi in range(nb):
                    if bi == r1_idx:
                        continue
                    if len(final) >= 25:
                        break
                    s_b = cs[bi]
                    ik_b = _ik14(s_b)
                    if r1_idx >= nb and ik_b in seen_ik:
                        n_ik_dedup += 1
                        continue
                    seen_ik.add(ik_b)
                    final.append(s_b)
                    chosen_i.append(bi)
                if len(final) < 25 and n > nb:
                    nov_ord = sorted([i for i in range(nb, n) if i != r1_idx], key=lambda i: (-float(sc[i]), i, cs[i]))
                    for ni in nov_ord:
                        if len(final) >= 25:
                            break
                        s_n = cs[ni]
                        ik_n = _ik14(s_n)
                        if ik_n in seen_ik:
                            n_ik_dedup += 1
                            continue
                        seen_ik.add(ik_n)
                        final.append(s_n)
                        chosen_i.append(ni)
                assert 1 <= len(final) <= 25 and len(set(final)) == len(final)
                if r1_idx == 0 and nb == 25:
                    assert final == orig, f'Pure R2-25 invariance violated on {mid}'
                n_nov_in += sum(1 for i in chosen_i if i >= nb)
            elif SR_MODE == 'base25_only':
                rest_ord = sorted([i for i in range(n) if i != r1_idx], key=lambda i: (-float(sc[i]), i, cs[i]))
                final = [cs[r1_idx]] + [cs[i] for i in rest_ord[:24]]
                assert sorted(final) == sorted(orig), f'Multiset mismatch on {mid}'
            else:
                rest_ord = sorted([i for i in range(n) if i != r1_idx], key=lambda i: (-float(sc[i]), i, cs[i]))
                final = [cs[r1_idx]]
                chosen_i = [r1_idx]
                seen_ik = {_ik14(cs[r1_idx])}
                for ri in rest_ord:
                    if len(final) >= 25:
                        break
                    s_r = cs[ri]
                    ik_r = _ik14(s_r)
                    if ik_r in seen_ik:
                        n_ik_dedup += 1
                        continue
                    seen_ik.add(ik_r)
                    final.append(s_r)
                    chosen_i.append(ri)
                assert 1 <= len(final) <= 25 and len(set(final)) == len(final)
                n_nov_in += sum(1 for i in chosen_i if i >= nb)

            if (not SR_ENABLE_R1) or (r1_tau_override is None and lm >= SR_R1_TAU_LIB):
                assert final[0] == orig[0], f'R1 lock violated on {mid}'
            assert all(s and ';' not in s for s in final)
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
    assert out_df['molecule_id'].tolist() == mids_all, 'Molecule ID order changed!'
    assert len(out_df) == len(sub_df), 'Row count changed!'
    assert r1_sw <= max_r1_swaps, f'R1 cap violated: {r1_sw} > {max_r1_swaps}'
    for mid, a, b in zip(mids_all, orig_strs, out_df['smiles']):
        if (not SR_ENABLE_R1) or (r1_tau_override is None and float(lm_map.get(mid, 0.0)) >= SR_R1_TAU_LIB):
            assert a.split(';')[0] == b.split(';')[0], f'R1 lock violated on {mid}'
        if float(lm_map.get(mid, 0.0)) >= lm_thr_eff:
            assert a == b, f'lib_shield violated on {mid}'
        if SR_MODE == 'base25_only':
            assert sorted(a.split(';')) == sorted(b.split(';')), f'Multiset violated on {mid}'
        assert len([x for x in b.split(';') if x]) <= 25

    return out_df, dict(
        ret=st_ret, models=st_mod, n_elig=n_elig, n_complete=n_complete, n_s0_used=n_s0_used,
        n_changed=n_changed, n_top5_chg=n_top5_chg, n_nov_in=n_nov_in, n_ik_dedup=n_ik_dedup,
        r1_moved=r1_sw, r1_self3p=r1_self3p, r1_rej=r1_rej, r1_nov=r1_nov,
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
    audit = dict(tag=SR_TAG, mode=SR_MODE, w_log=SR_W_LOG, lm_thr=SR_LM_THR, enable_r1=SR_ENABLE_R1,
                 neon17_export_mols=len(g.get('_NEON17_EXPORT') or {}),
                 rerun=rerun, session_h=round(el_h, 3), molecules=len(sub))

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

    # Production run
    out_df, st_prod = _sr_run_once(sub, test_df, lm_map, s37_dir, res_dir, dev, deadline, work, g, lm_thr_eff=SR_LM_THR)
    audit['prod'] = st_prod

    # Commit active-path selftest on multi-cand rows (opens R1/lm_thr cleanly in-memory without mutating prod!)
    if not rerun:
        multi_df = sub[sub['smiles'].map(lambda s: len([t for t in str(s).split(';') if t]) >= 2)].copy()
        if len(multi_df) >= 1:
            _, st_test = _sr_run_once(
                multi_df, test_df, lm_map, s37_dir, res_dir, dev, float('inf'), work, g,
                lm_thr_eff=9.99, r1_tau_override=(0.99 if SR_ENABLE_R1 else None),
            )
            audit['commit_selftest'] = st_test
            assert st_test['n_complete'] >= 1, f'Commit selftest failed: {st_test}'
            assert st_test['n_err'] == 0, f'Commit selftest errors: {st_test}'
        assert st_prod['n_err'] == 0, f'Commit prod errors: {st_prod}'

    audit['elapsed_s'] = round(_srt.time() - t0, 1)
    _srj.dump(audit, open(_sro.path.join(work, f'{SR_TAG}_audit.json'), 'w'), indent=1, default=str)

    # Invariant #1: atomic replace ONLY after full validation!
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


def build_residual_notebook(
    out_dir: Path,
    slug: str,
    title: str,
    tag: str,
    mode: str,
    w_log: float,
    v14_specs: list[tuple[str, str]],
    s56_specs: list[tuple[str, str]],
    bundle_dataset_slug: str | None,
    *,
    bundle_kernel_slug: str | None = None,
    export_neon17_s0: bool = True,
    lm_thr: float = 9.99,
    k_nov: int = 12,
    ix_nov_lo: float = 8.0,
    ix_nov_hi: float = 18.0,
    s3839_w: float = 0.0,
    r2_start_idx: int = 1,
    enable_r1: bool = False,
    r1_tau_lib: float = 0.75,
    r1_min_bm: float = 0.90,
    r1_min_mm: float = 0.15,
    r1_ig_veto: float | None = 1.20,
    r1_neon_veto: float | None = 1.50,
    r1_rej_tau: float | None = 0.65,
    r1_rej_med: float = 9.0,
    r1_rej_min: int = 4,
    r1_cap_frac: float = 0.10,
) -> Path:
    assert mode in ("base25_only", "bionp_residual", "pure_r1_only"), mode
    ctrl_nb = json.loads(CTRL_NB.read_text(encoding="utf-8"))
    ctrl_meta = json.loads(CTRL_META.read_text(encoding="utf-8"))
    assert len(ctrl_nb["cells"]) == 43, f"Expected 43 cells in exact 0.532 control, got {len(ctrl_nb['cells'])}"

    cell_src = CELL42_TEMPLATE
    reps = {
        "__TAG__": tag,
        "__TAG_REPR__": repr(tag),
        "__MODE_REPR__": repr(mode),
        "__W_LOG__": repr(float(w_log)),
        "__LM_THR__": repr(float(lm_thr)),
        "__K_NOV__": repr(int(k_nov)),
        "__IX_NOV_LO__": repr(float(ix_nov_lo)),
        "__IX_NOV_HI__": repr(float(ix_nov_hi)),
        "__S3839_W__": repr(float(s3839_w)),
        "__R2_START_IDX__": repr(int(r2_start_idx)),
        "__ENABLE_R1__": repr(bool(enable_r1)),
        "__R1_TAU_LIB__": repr(float(r1_tau_lib)),
        "__R1_MIN_BM__": repr(float(r1_min_bm)),
        "__R1_MIN_MM__": repr(float(r1_min_mm)),
        "__R1_IG_VETO__": repr(r1_ig_veto),
        "__R1_NEON_VETO__": repr(r1_neon_veto),
        "__R1_REJ_TAU__": repr(r1_rej_tau),
        "__R1_REJ_MED__": repr(float(r1_rej_med)),
        "__R1_REJ_MIN__": repr(int(r1_rej_min)),
        "__R1_CAP_FRAC__": repr(float(r1_cap_frac)),
        "__V12_SHAS__": repr(V12_DEFAULT_SHAS),
        "__V14_SHAS__": repr(v14_specs),
        "__S56_SHAS__": repr(s56_specs),
    }
    for k, v in reps.items():
        cell_src = cell_src.replace(k, v)

    ast.parse(cell_src)
    c_sha = hashlib.sha256(cell_src.encode("utf-8")).hexdigest()
    c_b64 = base64.b64encode(zlib.compress(cell_src.encode("utf-8"), 9)).decode("ascii")
    wrapper_src = (
        f"# ===== {tag}: Residual 0.532+ Continuous s0 Fusion (zlib+SHA256 verified, 0-leak) =====\n"
        f"import base64 as _srb, hashlib as _srh, zlib as _srz\n"
        f"_sr_code = _srz.decompress(_srb.b64decode('{c_b64}')).decode('utf-8')\n"
        f"assert _srh.sha256(_sr_code.encode('utf-8')).hexdigest() == '{c_sha}'\n"
        f"exec(compile(_sr_code, '{tag}.py', 'exec'), globals())\n"
    )
    ast.parse(wrapper_src)

    new_nb = copy.deepcopy(ctrl_nb)
    if export_neon17_s0:
        c41_orig = "".join(new_nb["cells"][41].get("source", []))
        c41_patched = patch_cell41_export_s0(c41_orig)
        new_nb["cells"][41]["source"] = [line + "\n" for line in c41_patched.splitlines()]

    new_cell = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in wrapper_src.splitlines()],
    }
    new_nb["cells"].insert(42, new_cell)
    assert len(new_nb["cells"]) == 44

    # Hard byte-identity assertions!
    n_exact = 41 if export_neon17_s0 else 42
    for i in range(n_exact):
        assert new_nb["cells"][i] == ctrl_nb["cells"][i], f"Control cell {i} mutated!"
    assert new_nb["cells"][43] == ctrl_nb["cells"][42], "Final proof cell mutated!"

    out_dir.mkdir(parents=True, exist_ok=True)
    nb_path = out_dir / f"{slug}.ipynb"
    nb_bytes = json.dumps(new_nb, separators=(",", ":")).encode("utf-8")
    assert len(nb_bytes) < 1_048_576, f"Notebook exceeds 1 MiB: {len(nb_bytes):,} B"
    nb_path.write_bytes(nb_bytes)

    meta = copy.deepcopy(ctrl_meta)
    meta["id"] = f"intoxicatinglips/{slug}"
    meta["title"] = title
    meta["code_file"] = f"{slug}.ipynb"
    ds = list(meta["dataset_sources"])
    ks = list(meta.get("kernel_sources", []))
    if "intoxicatinglips/casmi26-s37-v12v14-bundle" not in ds:
        ds.append("intoxicatinglips/casmi26-s37-v12v14-bundle")
    if bundle_dataset_slug and bundle_dataset_slug not in ds:
        ds.append(bundle_dataset_slug)
    if bundle_kernel_slug and bundle_kernel_slug not in ks:
        ks.append(bundle_kernel_slug)
    # Hard anti-collision guard: NEVER attach datasets containing colliding pool_meta.parquet!
    assert "intoxicatinglips/casmi26-s39-dual-whole-db-bundle" not in ds
    assert "intoxicatinglips/casmi26-s52g-confidence-tail-guard" not in ds
    meta["dataset_sources"] = ds
    meta["kernel_sources"] = ks
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p0 = build_residual_notebook(
            Path(td) / "noexp", "test-noexp", "Test NoExp", "test_noexp", "bionp_residual", 0.45,
            [("v14_d3_s42.pt", "sha1"), ("v14_d3_clean_s137.pt", "sha2")],
            [("models/s56_v2_full_s42.pt", "sha3"), ("models/s56_v2_full_s137.pt", "sha4")],
            "intoxicatinglips/casmi26-s55-residual-bundle", export_neon17_s0=False,
        )
        p1 = build_residual_notebook(
            Path(td) / "sub1", "test-sub1", "Test Sub1", "s55_w1_sub1_keep1", "bionp_residual", 0.45,
            [("v14_d3_s42.pt", "sha1"), ("v14_d3_clean_s137.pt", "sha2")],
            [("models/s56_v2_full_s42.pt", "sha3"), ("models/s56_v2_full_s137.pt", "sha4")],
            "intoxicatinglips/casmi26-s55-residual-bundle", export_neon17_s0=True, enable_r1=False,
        )
        p2 = build_residual_notebook(
            Path(td) / "sub2", "test-sub2", "Test Sub2", "s55_w1_sub2_self3p", "bionp_residual", 0.45,
            [("v14_d3_s42.pt", "sha1"), ("v14_d3_clean_s137.pt", "sha2")],
            [("models/s56_v2_full_s42.pt", "sha3"), ("models/s56_v2_full_s137.pt", "sha4")],
            "intoxicatinglips/casmi26-s55-residual-bundle", export_neon17_s0=True, enable_r1=True,
        )
        print(f"SELFTEST PASS: noexp={p0.stat().st_size:,} B | sub1={p1.stat().st_size:,} B | sub2={p2.stat().st_size:,} B (ALL < 1 MiB!)")
