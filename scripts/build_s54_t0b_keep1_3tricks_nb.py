#!/usr/bin/env python3
"""Assemble Candidate A+3tricks (`casmi26-s54t0b-0532-keep1-3tricks-37to25`):

Exact 1-variable causal upgrade over Candidate A (`casmi26-s54t0-0532-wholedb-g1only-probe`),
keeping Rank-1 100% LOCKED (`KEEP1=True`, ZERO Rank-1 swaps!) while adding ALL 3 verified tricks:
  1. Remove `lib_shield=0.80` on Ranks 2-25 (both Cell 42 Iter17 `NEON17_LIB_SHIELD_TAU=1.05` and Cell 43
     `37->25` whole-DB rerank run across ALL `lib_max` 0.00..1.00; ONLY Rank-1 is locked!).
  2. `37->25` dead-slot recovery + short-list fill to 25 (`base 2..25 U novel 1..12` pure BioNP `src==1`
     scored apple-to-apple by 6 orthogonal judges across 3 paradigms:
       - `2xS38` + `2xS39` (Zero-NIST dual retrieval, `casmi26-s39-dual-whole-db-bundle`)
       - `2xV12-XL` + `V14-D3` (Zero-NIST forward cleavage physics, `casmi26-s37-v12v14-bundle`)
       - `ICEBERG 2.1` + `GLACIER` (reusing Cell 38 `_C2_E160_STATE` on Base-25 + incremental novel-only scoring!)
     and ranked in ONE unified pool for Ranks 2-25!).
  3. `75% Z-score + 25% RRF` blend + `NaN`-aware active judge mean (missing ICE/GL on negative mode stay `NaN`,
     NEVER filled with `0`) + low-judge-count safeguard (`cnt < 3 -> -5.0`) + gentle base-rank anchor
     (`0.15` for `lib_max >= 0.80`, `0.08` for `lib_max < 0.80`).
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_DIR = ROOT / "notebooks/submission/casmi26-s54t0-0532-wholedb-g1only-probe"
SRC_NB = SRC_DIR / "casmi26-s54t0-0532-wholedb-g1only-probe.ipynb"
SRC_META = SRC_DIR / "kernel-metadata.json"

OUT_SLUG = "casmi26-s54t0b-0532-keep1-3tricks-37to25"
OUT_DIR = ROOT / "notebooks/submission" / OUT_SLUG
OUT_NB = OUT_DIR / f"{OUT_SLUG}.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"

CELL43_CODE = r"""# ===== S54-T0B: Exact 0.532 + KEEP1 3-Tricks (No R2-25 lib_shield + BioNP 37->25 6-Judge + 75Z/25RRF NaN-Aware) =====
# Strictly LOCKS Rank-1 (KEEP1=True, 0 Rank-1 swaps guaranteed!). Per-molecule fail-safe to exact Cell 42 submission.
S54_T0B_TAG = 's54_t0b_exact0532_keep1_3tricks_bionp37'
S54_T0B_START_MAX_H = 8.20
S54_T0B_ABORT_H = 8.75
S54_T0B_TOP_NOVEL = 12
S54_T0B_V12_SHAS = [
    ('v12_xl_full_s42.pt', '3a8c2d4b1c8d8564b173bb8ab830ca918b296c1346742765cdd0933cae4e5e54'),
    ('v12_xl_full_s137.pt', 'cbe97350cf1f7c61cea4958c754d314d25a19ebf7a8678ffdc74f6521b8e1400'),
]
S54_T0B_V14_SHAS = [
    ('v14_d3_s42.pt', '9c6bd187d2767d1657bbba27771a3c6030c668404366a23d78520dcd5271ea04'),
]
S54_T0B_JUDGES = [
    ('ice', 1.00), ('gl', 0.70), ('v12', 1.15), ('v14', 1.25), ('s38', 0.55), ('s39', 0.65),
]

import gc as _tbgc, json as _tbj, math as _tbm, os as _tbo, sys as _tbsys, time as _tbt, traceback as _tbtb
from pathlib import Path as _tbP
import numpy as _tbnp, pandas as _tbpd, torch as _tbtch


def _tb_find_dir(env_key, marker_rel, slugs):
    er = _tbo.environ.get(env_key, '').strip()
    cands = [_tbP(er)] if er else []
    for sl in slugs:
        cands.extend([_tbP('/kaggle/input') / sl, _tbP('/kaggle/input/datasets/intoxicatinglips') / sl])
    cands.append(_tbP('/kaggle/input'))
    for r in cands:
        if not r.exists():
            continue
        if (r / marker_rel).is_file():
            return r
        for hit in sorted(r.rglob(_tbP(marker_rel).name)):
            cr = hit.parent.parent if '/' in marker_rel else hit.parent
            if (cr / marker_rel).is_file():
                return cr
    raise FileNotFoundError(f'Missing {marker_rel} in {[str(x) for x in cands]}')


def _tb_libmax(work, g):
    lm = {}
    p = _tbo.path.join(work, 'frozen_candidate_evidence.parquet')
    if _tbo.path.isfile(p):
        ev = _tbpd.read_parquet(p, columns=['molecule_id', 'library_max'])
        lm = {str(k): float(v) for k, v in ev.groupby('molecule_id')['library_max'].max().items()}
    lg = g.get('LIB_MAX')
    if isinstance(lg, dict):
        for k, v in lg.items():
            lm[str(k)] = max(lm.get(str(k), 0.0), float(v))
    return lm


def _tb_gl_h1n1(items_cov, items_all):
    fn = globals().get('_fw_gl_items_h1n1')
    if callable(fn):
        return fn(items_cov, items_all)
    PROTON, NH4, H2O, CUT = 1.007276, 18.033823, 18.010565, 1.5
    out, st = [], dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ic, ia in zip(items_cov, items_all):
        sp = list(ic['spectra'])
        real_h = [s for s in ia['spectra'] if s.get('mode') == 'positive' and s.get('adduct') == '[M+H]+']
        if real_h:
            st['na_dropped'] += len(sp) - len(real_h); st['h_only'] += int(len(sp) != len(real_h))
            sp = real_h
        else:
            prox = []
            for s in ia['spectra']:
                if not isinstance(s, dict) or s.get('mode') != 'positive':
                    continue
                try:
                    pr = float(s['prec'])
                except Exception:
                    continue
                ad = s.get('adduct')
                if ad == '[M+NH4]+':
                    M = pr - NH4; cut = M + PROTON - CUT
                elif ad == '[M-H2O+H]+':
                    M = pr + H2O - PROTON; cut = pr - CUT
                else:
                    continue
                keep = [(float(m), float(i)) for m, i in zip(s.get('mz') or [], s.get('it') or []) if float(m) < cut]
                if keep and any(i > 0 for _, i in keep):
                    d = dict(s); d.update(mz=[m for m, _ in keep], it=[i for _, i in keep], prec=M + PROTON, adduct='[M+H]+', mode='positive')
                    prox.append(d)
            sp = prox
            if prox:
                st['proxy_mols'] += 1; st['proxy_spectra'] += len(prox)
        out.append(dict(ic, spectra=sp))
    return out, st


def _tb_retrieve_bionp_s38_s39(sub, test_df, lib_max_map, s39_dir, dev, top_novel=12, bit_verify_n=1000, deadline=float('inf')):
    s39_src = str(s39_dir / 'src')
    if s39_src not in _tbsys.path:
        _tbsys.path.insert(0, s39_src)
    import s39_dual_whole_db_postproc as _p39
    from s38_specbienc_features import encode_metadata, encode_peaks
    from s38_specbienc_model import SpectrumCandidateModel
    from s39_dreams_backbone import DreaMS, S39DreaMSAdapterModel, deserialize_ssl_args, encode_dreams_spectrum, extract_dreams_h_prec_h_frag

    pool_dir = s39_dir / 'pool_911k'
    pm = _tbpd.read_parquet(pool_dir / 'pool_meta.parquet')
    pfp = _tbnp.load(pool_dir / 'pool_multifp3238_packed.npy', mmap_mode='r')
    n_pool = len(pm)
    assert pfp.shape == (n_pool, 405)
    p_mass = pm['mass'].values.astype(_tbnp.float64)
    assert _tbnp.all(p_mass[:-1] <= p_mass[1:])
    p_cik = pm['canon_ik14'].astype(str).values
    p_smi = pm['smiles'].astype(str).values
    p_src = pm['src'].values.astype(_tbnp.int8)

    fph = _p39._RDKitFPHelper()
    if bit_verify_n > 0:
        rng = _tbnp.random.default_rng(20261214)
        for vi in rng.choice(n_pool, size=min(bit_verify_n, n_pool), replace=False):
            _, _, pk = fph.compute(p_smi[vi])
            assert pk is not None and _tbnp.array_equal(pk, pfp[vi]), f'Pool FP bit mismatch @{vi}'

    q_nm, q_pol, q_sp = _p39.compute_query_neutral_masses_and_spectra(test_df)
    ids = [str(m) for m in sub['molecule_id'].tolist()]
    base_smis = {m: [t for t in str(s).split(';') if t][:25] for m, s in zip(ids, sub['smiles'].tolist())}

    # Strictly unsupervised polarity ppm offset from lib_max >= 0.85 R1 hits
    ppm_res = {'pos_only': [], 'neg_only': [], 'dual': []}
    for m in ids:
        if float(lib_max_map.get(m, 0.0)) >= 0.85 and base_smis[m] and m in q_nm:
            _, r1m, _ = fph.compute(base_smis[m][0])
            qn = q_nm[m]
            if r1m > 10.0 and qn > 10.0:
                ppm = (r1m - qn) / qn * 1e6
                if abs(ppm) <= 25.0:
                    ppm_res[q_pol.get(m, 'pos_only')].append(ppm)
    med_off = {k: float(_tbnp.median(v)) if len(v) >= 5 else 0.0 for k, v in ppm_res.items()}

    # Trick 1: ALL molecules (NO lib_shield=0.80 on R2-25!)
    active = [m for m in ids if len(base_smis[m]) >= 1 and m in q_nm and m in q_sp]
    need_rows, win_rows = set(), {}
    for m in active:
        nm = q_nm[m]; off = med_off.get(q_pol.get(m, 'pos_only'), 0.0)
        lo = int(_tbnp.searchsorted(p_mass, nm * (1.0 + (off - 15.0) * 1e-6), 'left'))
        hi = int(_tbnp.searchsorted(p_mass, nm * (1.0 + (off + 15.0) * 1e-6), 'right'))
        # Bull 748524 rule: STRICT pure BioNP (src == 1), zero PubChemLite noise!
        r_arr = _tbnp.arange(lo, hi, dtype=_tbnp.int64)
        r_bio = r_arr[p_src[r_arr] == 1]
        win_rows[m] = r_bio
        need_rows.update(r_bio.tolist())

    need_sorted = _tbnp.array(sorted(need_rows), dtype=_tbnp.int64)
    r2loc = {int(r): i for i, r in enumerate(need_sorted)}
    n_pu = len(need_sorted)
    extra_pk, extra_loc, base_cks = [], {}, {}
    for m in active:
        cks = []
        for s in base_smis[m]:
            cik, _, pk = fph.compute(s); cks.append(cik)
            if pk is not None and s not in extra_loc:
                extra_loc[s] = n_pu + len(extra_pk); extra_pk.append(pk)
        base_cks[m] = cks

    if n_pu > 0 and extra_pk:
        all_pk = _tbnp.concatenate([_tbnp.array(pfp[need_sorted], copy=True), _tbnp.stack(extra_pk, axis=0)], axis=0)
    elif n_pu > 0:
        all_pk = _tbnp.array(pfp[need_sorted], copy=True)
    elif extra_pk:
        all_pk = _tbnp.stack(extra_pk, axis=0)
    else:
        all_pk = _tbnp.zeros((0, 405), dtype=_tbnp.uint8)
    n_tot = len(all_pk)

    mdir = s39_dir / 'models'
    dck = _tbtch.load(mdir / 'dreams_backbone_fp16.pt', map_location='cpu', weights_only=True)
    assert dck.get('source_sha256') == _p39.EXPECTED_DREAMS_SSL_SHA256
    use_amp = dev.type == 'cuda'
    amp_dt = _tbtch.bfloat16 if (use_amp and _tbtch.cuda.is_bf16_supported()) else _tbtch.float16

    s38_embs, s38_cfgs, s38_nets = [], [], []
    for p in sorted(mdir.glob('s38_*.pt')):
        ck = _tbtch.load(p, map_location=dev, weights_only=True)
        net = SpectrumCandidateModel(ck['cfg']).to(dev).eval(); net.load_state_dict(ck['state_dict'])
        s38_nets.append(net); s38_cfgs.append(ck['cfg']); chunks = []
        with _tbtch.inference_mode():
            for st in range(0, n_tot, 4096):
                ft = _tbtch.from_numpy(_tbnp.unpackbits(all_pk[st:st+4096], axis=1)[:, 1024:3072]).to(dev, dtype=_tbtch.float32)
                with _tbtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    chunks.append(net.encode_molecules(ft).float().cpu())
        s38_embs.append(_tbtch.cat(chunks, 0) if chunks else _tbtch.zeros((0, ck['cfg']['embedding'])))

    s39_embs, s39_cfgs, s39_nets = [], [], []
    for p in sorted(mdir.glob('s39_*.pt')):
        ck = _tbtch.load(p, map_location=dev, weights_only=True)
        net = S39DreaMSAdapterModel(ck['cfg']).to(dev).eval(); net.load_state_dict(ck['state_dict'])
        s39_nets.append(net); s39_cfgs.append(ck['cfg']); chunks = []
        with _tbtch.inference_mode():
            for st in range(0, n_tot, 4096):
                ft = _tbtch.from_numpy(_tbnp.unpackbits(all_pk[st:st+4096], axis=1)[:, :3238]).to(dev, dtype=_tbtch.float32)
                with _tbtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    chunks.append(net.encode_molecules(ft).float().cpu())
        s39_embs.append(_tbtch.cat(chunks, 0) if chunks else _tbtch.zeros((0, ck['cfg']['embedding'])))

    dbb = DreaMS(deserialize_ssl_args(dck['ssl_args']), include_ssl_heads=False)
    dbb.load_state_dict({k: v.float() for k, v in dck['state_dict'].items()}, strict=True)
    dbb = dbb.to(dev).eval()

    pool37, nov12, s38_map, s39_map = {}, {}, {}, {}
    n_nov_tot = 0
    with _tbtch.inference_mode():
        for mid in active:
            if _tbt.time() > deadline:
                break
            pks38, lns38, mts, aids, sdr = [], [], [], [], []
            for sp in (q_sp.get(mid) or []):
                try:
                    pmz = float(sp['prec'])
                    pk, ln = encode_peaks(sp['mz'], sp['it'], pmz, 96)
                    if ln < 3: continue
                    mt, ai = encode_metadata(pmz, sp['adduct'], sp['mode'], sp['ce'])
                    pks38.append(pk); lns38.append(ln); mts.append(mt); aids.append(ai)
                    sdr.append(encode_dreams_spectrum(sp['mz'], sp['it'], pmz, max_peaks=128))
                except Exception:
                    continue
            if not pks38:
                continue
            xt = _tbtch.tensor(_tbnp.stack(pks38), device=dev); lt = _tbtch.tensor(lns38, device=dev)
            mtt = _tbtch.tensor(_tbnp.stack(mts), device=dev); ait = _tbtch.tensor(aids, device=dev)
            xdr = _tbtch.tensor(_tbnp.stack(sdr), device=dev)
            with _tbtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                hp, hf = extract_dreams_h_prec_h_frag(dbb, xdr)
            q38 = []
            for net, cfg in zip(s38_nets, s38_cfgs):
                with _tbtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    zv, pv = net.encode_spectra(xt, lt, mtt, ait)
                q38.append((zv.float().mean(0).cpu(), pv.float().mean(0).cpu(), float(cfg['temperature']), float(cfg['fp_score_weight']), float(cfg['fp_bits'])))
            q39 = []
            for net, cfg in zip(s39_nets, s39_cfgs):
                with _tbtch.amp.autocast('cuda', dtype=amp_dt, enabled=use_amp):
                    zv, _ = net.encode_spectra_from_dreams(hp, hf, mtt, ait)
                q39.append((zv.float().mean(0).cpu(), float(cfg['temperature'])))

            orig = base_smis[mid]; cks = base_cks[mid]
            corder, cinfo, orig_smis_set = [], {}, set(orig)
            for r0, (s, ck) in enumerate(zip(orig, cks)):
                k = ck if ck else f'__O_{r0}__'
                if k not in cinfo and s in extra_loc:
                    cinfo[k] = (extra_loc[s], s, True); corder.append(k)
            for pr in win_rows[mid]:
                pri = int(pr); ck = str(p_cik[pri]); smi_p = str(p_smi[pri])
                if not ck or ck in cinfo or smi_p in orig_smis_set or ';' in smi_p:
                    continue
                cinfo[ck] = (r2loc[pri], smi_p, False); corder.append(ck)
            if len(corder) < 2:
                continue

            lidx = _tbnp.array([cinfo[k][0] for k in corder], dtype=_tbnp.int64)
            lt_c = _tbtch.from_numpy(lidx)
            fpc2 = _tbtch.from_numpy(_tbnp.unpackbits(all_pk[lidx], axis=1)[:, 1024:3072].astype(_tbnp.float32))
            a38 = _tbnp.zeros(len(corder), dtype=_tbnp.float64)
            for (zm, pmv, tmp, fsw, fb), emb in zip(q38, s38_embs):
                sc = ((emb[lt_c] @ zm) / tmp + fsw * (fpc2 @ pmv) / fb).numpy()
                sd = float(_tbnp.std(sc)); a38 += ((sc - float(_tbnp.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q38)
            a39 = _tbnp.zeros(len(corder), dtype=_tbnp.float64)
            for (zm, tmp), emb in zip(q39, s39_embs):
                sc = ((emb[lt_c] @ zm) / tmp).numpy()
                sd = float(_tbnp.std(sc)); a39 += ((sc - float(_tbnp.mean(sc))) / sd if sd > 1e-8 else 0.0) / len(q39)

            m38_k = {k: float(v) for k, v in zip(corder, a38)}
            m39_k = {k: float(v) for k, v in zip(corder, a39)}
            nov_c = sorted([(0.5 * m38_k[k] + 0.5 * m39_k[k], k) for k in corder if not cinfo[k][2]], key=lambda x: -x[0])
            pick_nov, seen_s = [], set(orig)
            nov_cap = max(top_novel, 25 - len(orig))
            for _, k in nov_c:
                s_k = cinfo[k][1]
                if s_k not in seen_s:
                    seen_s.add(s_k); pick_nov.append((k, s_k))
                    if len(pick_nov) >= nov_cap:
                        break
            nov_smis = [s for _, s in pick_nov]
            nov12[mid] = nov_smis
            pool37[mid] = list(orig) + nov_smis
            n_nov_tot += len(nov_smis)

            # Map SMILES -> S38/S39 scores for ALL <=37 candidates (base + novel)
            d38, d39 = {}, {}
            for r0, (s, ck) in enumerate(zip(orig, cks)):
                k = ck if ck else f'__O_{r0}__'
                if k in m38_k: d38[s] = m38_k[k]
                if k in m39_k: d39[s] = m39_k[k]
            for k, s in pick_nov:
                d38[s] = m38_k[k]; d39[s] = m39_k[k]
            s38_map[mid] = d38; s39_map[mid] = d39

    del dbb, s38_nets, s39_nets, s38_embs, s39_embs, all_pk
    _tbgc.collect()
    if dev.type == 'cuda':
        _tbtch.cuda.empty_cache()
    return base_smis, pool37, nov12, s38_map, s39_map, dict(
        bionp_pool_n=int((p_src == 1).sum()), active_mols=len(active),
        n_s38_scored=len(s38_map), n_s39_scored=len(s39_map),
        n_novel_total=n_nov_tot, med_ppm_offset=med_off,
    )


def _tb_score_v12_v14(pool37, test_df, s37_dir, dev, bgt_v12, bgt_v14, work):
    if str(s37_dir) not in _tbsys.path:
        _tbsys.path.insert(0, str(s37_dir))
    from src.s35_v12_infer import score_v12_2seed_kaggle
    from src.s37_v14_infer import score_v14_depth3_kaggle

    qrows = {}
    for row in test_df.itertuples(index=False):
        qrows.setdefault(str(row.molecule_id), []).append(row)

    # Split >25 candidate slates into <=25 chunks cleanly (100% candidate-independent forward generators!)
    cands_ch, qrows_ch, real_sets = {}, {}, {}
    for mid, cs in pool37.items():
        if mid not in qrows or len(cs) < 2:
            continue
        c0 = cs[:25]; k0 = f'{mid}__p0'
        cands_ch[k0] = c0; qrows_ch[k0] = qrows[mid]; real_sets[k0] = (mid, set(c0))
        if len(cs) > 25:
            c1 = cs[25:]; k1 = f'{mid}__p1'
            c1_pad = c1 if len(c1) >= 2 else [c1[0], cs[0]]
            cands_ch[k1] = c1_pad; qrows_ch[k1] = qrows[mid]; real_sets[k1] = (mid, set(c1))

    v12_map, v14_map = {}, {}
    _, _, v12_ch, rec12 = score_v12_2seed_kaggle(
        cands_ch, qrows_ch, S54_T0B_V12_SHAS, device=str(dev),
        search_roots=[s37_dir], receipt_path=_tbP(work) / 's54t0b_v12_receipt.json',
        budget_s=bgt_v12, amp_dtype_str='auto',
    )
    for k, d in v12_ch.items():
        mid, allow = real_sets[k]
        dst = v12_map.setdefault(mid, {})
        for s, v in d.items():
            if s in allow and _tbm.isfinite(float(v)):
                dst[s] = float(v)
    _tbgc.collect()
    if dev.type == 'cuda':
        _tbtch.cuda.empty_cache()

    v14_ch, rec14 = score_v14_depth3_kaggle(
        cands_ch, qrows_ch, S54_T0B_V14_SHAS, device=str(dev),
        search_roots=[s37_dir], receipt_path=_tbP(work) / 's54t0b_v14_receipt.json',
        budget_s=bgt_v14, amp_dtype_str='fp32',
    )
    for k, d in v14_ch.items():
        mid, allow = real_sets[k]
        dst = v14_map.setdefault(mid, {})
        for s, v in d.items():
            if s in allow and _tbm.isfinite(float(v)):
                dst[s] = float(v)
    _tbgc.collect()
    if dev.type == 'cuda':
        _tbtch.cuda.empty_cache()

    return v12_map, v14_map, dict(
        n_v12_scored=len(v12_map), n_v14_scored=len(v14_map),
        v12_status=rec12.get('status'), v14_status=rec14.get('status'),
        v12_s=rec12.get('elapsed_s'), v14_s=rec14.get('elapsed_s'),
    )


def _tb_score_ice_gl_incremental(pool37, test_df, g, work, dev_str, bgt_each):
    c2s = g.get('_C2_E160_STATE') if isinstance(g.get('_C2_E160_STATE'), dict) else {}
    ice_base = c2s.get('_ice_out') or {}
    gl_base = c2s.get('_gl_out') or {}

    ice_map = {m: {s: float(v) for s, v in d.items() if v is not None and _tbm.isfinite(float(v))}
               for m, d in ice_base.items() if isinstance(d, dict)}
    gl_map = {m: {s: float(v) for s, v in d.items() if v is not None and _tbm.isfinite(float(v))}
              for m, d in gl_base.items() if isinstance(d, dict)}

    need_ice, need_gl = {}, {}
    for mid, cs in pool37.items():
        mi = [s for s in cs if s not in ice_map.get(mid, {})]
        mg = [s for s in cs if s not in gl_map.get(mid, {})]
        if mi: need_ice[mid] = mi
        if mg: need_gl[mid] = mg

    st = dict(n_ice_reused=sum(len(v) for v in ice_map.values()), n_gl_reused=sum(len(v) for v in gl_map.values()),
              n_ice_inc_req=sum(len(v) for v in need_ice.values()), n_gl_inc_req=sum(len(v) for v in need_gl.values()),
              n_ice_inc_scored=0, n_gl_inc_scored=0)
    if (not need_ice and not need_gl) or bgt_each < 30.0:
        return ice_map, gl_map, st

    try:
        def _find_kw(env_k, fname, kw):
            er = _tbo.environ.get(env_k, '').strip()
            if er and (_tbP(er) / fname).is_file():
                return _tbP(er)
            hits = sorted([p for p in _tbP('/kaggle/input').rglob(fname) if kw in str(p).lower()], key=lambda p: len(str(p)))
            if not hits:
                raise FileNotFoundError(f'Missing {fname} ({kw})')
            return hits[0].parent
        ice_dir = _find_kw('ICE_PKG_DIR', 'fuse.py', 'iceberg')
        gl_dir = _find_kw('GL_PKG_DIR', 'gl_runner.py', 'glacier')
        for p in (str(gl_dir), str(ice_dir)):
            if p not in _tbsys.path:
                _tbsys.path.insert(0, p)
        import fuse as _ifuse, gl_fuse as _gfuse
        site_dir = _tbo.path.join(work, 'ice_site')
        if _tbo.path.isfile(_tbo.path.join(site_dir, '.ice_site_ok')):
            if need_ice:
                items_i = _ifuse.build_ice_input(test_df, need_ice, covered_only=True)
                items_i = [it for it in items_i if it.get('spectra') and it.get('cands')]
                if items_i:
                    inc_i = _ifuse.run_ice(str(ice_dir), items_i, workdir=_tbo.path.join(work, 's54t0b_ice_work'),
                                           device=dev_str, budget_s=bgt_each, site=site_dir)
                    for m, d in inc_i.items():
                        if isinstance(d, dict):
                            dst = ice_map.setdefault(str(m), {})
                            for s, v in d.items():
                                if v is not None and _tbm.isfinite(float(v)):
                                    dst[str(s)] = float(v); st['n_ice_inc_scored'] += 1
            if need_gl:
                ic_g = _ifuse.build_ice_input(test_df, need_gl, covered_only=True)
                ia_g = _ifuse.build_ice_input(test_df, need_gl, covered_only=False)
                gl_items, _ = _tb_gl_h1n1(ic_g, ia_g)
                gl_items = [it for it in gl_items if it.get('spectra') and it.get('cands')]
                if gl_items:
                    inc_g = _gfuse.run_gl(str(gl_dir), gl_items, workdir=_tbo.path.join(work, 's54t0b_gl_work'),
                                          device=dev_str, budget_s=bgt_each, site=site_dir, wheels=_tbo.path.join(str(ice_dir), 'wheels'))
                    for m, d in inc_g.items():
                        if isinstance(d, dict):
                            dst = gl_map.setdefault(str(m), {})
                            for s, v in d.items():
                                if v is not None and _tbm.isfinite(float(v)):
                                    dst[str(s)] = float(v); st['n_gl_inc_scored'] += 1
        else:
            st['ice_site_missing'] = True
    except Exception as _e:
        st['ice_gl_err'] = repr(_e)
    return ice_map, gl_map, st


def _tb_rerank_keep1_3tricks(cs, n_base, lm, jmaps, mid):
    # Strict KEEP1 + 37->25 same-pool R2-25 + 75%Z/25%RRF + NaN-aware active judge mean + Safeguards.
    n = len(cs)
    if n <= 1:
        return list(cs), False, 0
    num_z = _tbnp.zeros(n, dtype=_tbnp.float64)
    num_r = _tbnp.zeros(n, dtype=_tbnp.float64)
    den = _tbnp.zeros(n, dtype=_tbnp.float64)
    cnt = _tbnp.zeros(n, dtype=_tbnp.int32)
    for jname, w in S54_T0B_JUDGES:
        jd = jmaps[jname].get(mid) or {}
        v = _tbnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _tbnp.nan for s in cs], dtype=_tbnp.float64)
        ok = _tbnp.isfinite(v)
        if int(ok.sum()) < 2:
            continue
        sd = float(_tbnp.std(v[ok]))
        if sd < 1e-8:
            continue
        z = _tbnp.zeros(n, dtype=_tbnp.float64)
        z[ok] = _tbnp.clip((v[ok] - float(_tbnp.mean(v[ok]))) / sd, -4.0, 4.0)
        order = _tbnp.argsort(-v[ok], kind='stable')
        rk = _tbnp.empty(int(ok.sum()), dtype=_tbnp.float64)
        rk[order] = _tbnp.arange(1, int(ok.sum()) + 1, dtype=_tbnp.float64)
        rrf = 1.0 / (4.0 + rk)
        rsd = max(float(_tbnp.std(rrf)), 1e-8)
        r_full = _tbnp.zeros(n, dtype=_tbnp.float64)
        r_full[ok] = (rrf - float(_tbnp.mean(rrf))) / rsd
        num_z[ok] += w * z[ok]; num_r[ok] += w * r_full[ok]; den[ok] += w; cnt[ok] += 1

    if not _tbnp.any(den > 0):
        return list(cs[:25]), False, 0

    sc = _tbnp.where(den > 0, (0.75 * num_z + 0.25 * num_r) / _tbnp.maximum(den, 1e-8), -1e9)
    # Safeguard #2: candidate with <3 active judges cannot jump ahead of fully-scored candidates!
    req_j = min(3, int(cnt.max()))
    sc = _tbnp.where(cnt >= req_j, sc, sc - 5.0)
    # Gentle base_rank anchor (0.15 for lib>=0.80, 0.08 for lib<0.80) preserving Cell 42 Iter17 12-arch base ordering
    ba = 0.15 if lm >= 0.80 else 0.08
    b_rrf = _tbnp.array([(1.0 / (4.0 + (i + 1))) if i < n_base else 0.0 for i in range(n)], dtype=_tbnp.float64)
    bsd = float(_tbnp.std(b_rrf))
    if bsd > 1e-8:
        sc = sc + ba * ((b_rrf - float(_tbnp.mean(b_rrf))) / bsd)

    rest = _tbnp.arange(1, n, dtype=_tbnp.int64)
    rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]
    final = [cs[0]] + [cs[int(i)] for i in rest_ord[:24]]
    n_nov_in = sum(1 for i in rest_ord[:24] if int(i) >= n_base)
    return final, (final != cs[:n_base]), n_nov_in


def _t0b_overlay_run(work='/kaggle/working', g=None):
    g = globals() if g is None else g
    rerun = bool(g.get('IS_RERUN'))
    t0 = _tbt.time(); nb_t0 = float(g.get('NB_T0', t0)); el_h = (t0 - nb_t0) / 3600.0
    sub_path = _tbo.path.join(work, 'submission.csv')
    sub = _tbpd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ['molecule_id', 'smiles'], list(sub.columns)
    audit = dict(tag=S54_T0B_TAG, rerun=rerun, session_h=round(el_h, 3), molecules=len(sub), r1_moved=0)

    if rerun and el_h > S54_T0B_START_MAX_H:
        audit['skipped'] = f'session {el_h:.2f}h > {S54_T0B_START_MAX_H}h'
        _tbj.dump(audit, open(_tbo.path.join(work, 's54t0b_overlay_audit.json'), 'w'), indent=1, default=str)
        print('[S54-T0B] SKIPPED (time guard):', audit['skipped'], flush=True)
        return audit

    deadline = nb_t0 + S54_T0B_ABORT_H * 3600.0 if rerun else float('inf')
    s39_dir = _tb_find_dir('S39_BUNDLE_DIR', 'src/s39_dual_whole_db_postproc.py', ['casmi26-s39-dual-whole-db-bundle'])
    s37_dir = _tb_find_dir('S37_BUNDLE_DIR', 'src/s35_v12_infer.py', ['casmi26-s37-v12v14-bundle'])
    dev = _tbtch.device('cuda' if _tbtch.cuda.is_available() else 'cpu')
    test_pq = _tbP(str(g['COMP'])) / 'test.parquet'
    test_df = _tbpd.read_parquet(test_pq)
    lm_map = _tb_libmax(work, g)

    base_smis, pool37, nov12, s38_map, s39_map, st_ret = _tb_retrieve_bionp_s38_s39(
        sub, test_df, lm_map, s39_dir, dev, top_novel=S54_T0B_TOP_NOVEL, bit_verify_n=1000, deadline=deadline,
    )
    audit['ret'] = st_ret

    left_s = (deadline - _tbt.time()) if rerun else 3600.0
    v12_map, v14_map, st_v = _tb_score_v12_v14(
        pool37, test_df, s37_dir, dev,
        bgt_v12=min(900.0, max(60.0, left_s * 0.30)),
        bgt_v14=min(700.0, max(60.0, left_s * 0.25)),
        work=work,
    )
    audit['v12v14'] = st_v

    left_s2 = (deadline - _tbt.time()) if rerun else 3600.0
    ice_map, gl_map, st_ig = _tb_score_ice_gl_incremental(
        pool37, test_df, g, work, str(dev), bgt_each=min(600.0, max(30.0, left_s2 * 0.35)),
    )
    audit['ice_gl'] = st_ig

    jmaps = dict(ice=ice_map, gl=gl_map, v12=v12_map, v14=v14_map, s38=s38_map, s39=s39_map)
    new_smis = []
    n_chg = n_short_filled = n_nov_admitted = n_hi_lib_chg = n_err = 0
    for mid, orig_str in zip(sub['molecule_id'].astype(str).tolist(), sub['smiles'].tolist()):
        orig = [t for t in str(orig_str).split(';') if t][:25]
        try:
            cs = pool37.get(mid)
            if not cs or len(cs) < 2 or not orig:
                new_smis.append(orig_str); continue
            assert cs[0] == orig[0], f'pool37 R1 mismatch on {mid}'
            lm = float(lm_map.get(mid, 0.0))
            final, chg, n_nin = _tb_rerank_keep1_3tricks(cs, len(orig), lm, jmaps, mid)
            assert final[0] == orig[0] and len(final) <= 25 and len(set(final)) == len(final) and all(s and ';' not in s for s in final)
            if len(final) > len(orig): n_short_filled += 1
            if chg:
                n_chg += 1
                if lm >= 0.80: n_hi_lib_chg += 1
            n_nov_admitted += n_nin
            new_smis.append(';'.join(final))
        except Exception:
            n_err += 1
            new_smis.append(orig_str)

    out_df = sub.copy(); out_df['smiles'] = new_smis
    for mid, a, b in zip(sub['molecule_id'].astype(str), sub['smiles'], out_df['smiles']):
        assert a.split(';')[0] == b.split(';')[0], f'KEEP1 violated on {mid}'
    audit.update(
        n_changed=n_chg, n_hi_lib_changed=n_hi_lib_chg, n_short_filled=n_short_filled,
        n_novel_in_top25=n_nov_admitted, n_mol_errors=n_err, elapsed_s=round(_tbt.time() - t0, 1),
    )
    if not rerun:
        assert st_ret['n_s38_scored'] >= 1 and st_ret['n_s39_scored'] >= 1 and st_ret['n_novel_total'] >= 1, f'S38/S39 smoke fail: {audit}'
        assert st_v['n_v12_scored'] >= 1 and st_v['n_v14_scored'] >= 1, f'V12/V14 smoke fail: {audit}'
        assert n_err == 0 and audit['r1_moved'] == 0, f'Error/R1 fail: {audit}'

    _tbj.dump(audit, open(_tbo.path.join(work, 's54t0b_overlay_audit.json'), 'w'), indent=1, default=str)
    sub.to_csv(_tbo.path.join(work, 'submission_pre_s54t0b.csv'), index=False)
    tmp = sub_path + '.s54t0b_tmp'
    out_df.to_csv(tmp, index=False)
    assert _tbpd.read_csv(tmp, dtype=str, keep_default_na=False).equals(out_df)
    _tbo.replace(tmp, sub_path)
    print('[S54-T0B] Overlay applied:', _tbj.dumps(audit, default=str), flush=True)
    return audit


try:
    _t0b_overlay_run()
except Exception:
    _tbtb.print_exc()
    if not globals().get('IS_RERUN'):
        raise
    print('[S54-T0B] Unexpected error in rerun: base 0.532 submission.csv kept unchanged!', flush=True)
"""


def main() -> None:
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    nb_out = copy.deepcopy(nb)

    # Verify Cells 0..41 & Cell 44 remain untouched
    assert len(nb_out["cells"]) == 45, f"Unexpected cell count: {len(nb_out['cells'])}"

    # Trick 1 on Cell 42 (Iter17): unlock R2-25 for lib_max >= 0.80 while strictly keeping KEEP1=True!
    c42_src = "".join(nb_out["cells"][42]["source"])
    target = "NEON17_LIB_SHIELD_TAU = 0.80"
    repl = "NEON17_LIB_SHIELD_TAU = 1.05  # S54-T0B Trick 1: unlock R2-25 (KEEP1=True still locks R1!)"
    assert c42_src.count(target) == 1, f"Expected 1 occurrence of {target} in Cell 42, got {c42_src.count(target)}"
    c42_new = c42_src.replace(target, repl, 1)
    nb_out["cells"][42]["source"] = [ln + "\n" for ln in c42_new.splitlines()]

    # Replace Cell 43 with compact zlib+b64 wrapper (identical pattern to Cell 38, keeping .ipynb << 1 MiB!)
    z_payload = base64.b64encode(zlib.compress(CELL43_CODE.encode("utf-8"), 9)).decode("ascii")
    c43_wrap = (
        "# ===== S54-T0B: Exact 0.532 + KEEP1 3-Tricks (No R2-25 lib_shield + BioNP 37->25 6-Judge + 75Z/25RRF NaN-Aware) =====\n"
        "import base64 as _s54b64, zlib as _s54z\n"
        f"_S54_T0B_CELL43_Z = '{z_payload}'\n"
        "exec(compile(_s54z.decompress(_s54b64.b64decode(_S54_T0B_CELL43_Z)).decode('utf-8'), 's54_t0b_keep1_3tricks.py', 'exec'), globals())\n"
    )
    nb_out["cells"][43]["source"] = [ln + "\n" for ln in c43_wrap.splitlines()]
    nb_out["cells"][43]["outputs"] = []
    nb_out["cells"][43]["execution_count"] = None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb_out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Build clean kernel-metadata.json (zero new uploads; swap s52g guard -> s37-v12v14-bundle!)
    meta = json.loads(SRC_META.read_text(encoding="utf-8"))
    meta["id"] = f"intoxicatinglips/{OUT_SLUG}"
    meta["title"] = "CASMI26 S54T0B 0532 KEEP1 3Tricks 37to25"
    meta["code_file"] = f"{OUT_SLUG}.ipynb"
    ds = [d for d in meta["dataset_sources"] if d != "intoxicatinglips/casmi26-s52g-confidence-tail-guard"]
    if "intoxicatinglips/casmi26-s37-v12v14-bundle" not in ds:
        ds.append("intoxicatinglips/casmi26-s37-v12v14-bundle")
    meta["dataset_sources"] = ds
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    sz = OUT_NB.stat().st_size
    sha = hashlib.sha256(OUT_NB.read_bytes()).hexdigest()
    print(f"[BUILD] Wrote {OUT_NB}")
    print(f"  Size   : {sz:,} B ({sz/1024:.1f} KB) | < 1 MiB (1,048,576 B): {sz < 1048576}")
    print(f"  SHA256 : {sha}")
    print(f"  Datasets ({len(ds)}): last 3 = {ds[-3:]}")
    assert sz < 1048576, f"Notebook exceeds 1 MiB: {sz}"

    # Verify byte-identity of Cells 0..41 & Cell 44 vs Candidate A
    for ci in list(range(42)) + [44]:
        assert "".join(nb["cells"][ci]["source"]) == "".join(nb_out["cells"][ci]["source"]), f"Cell {ci} drifted!"
    print("  Parity : Cells 0..41 & Cell 44 100% BYTE-IDENTICAL to Candidate A (Cosmorin 0.532)!")
    print("  Cell 42: Exact 1-line Trick 1 change (NEON17_LIB_SHIELD_TAU 0.80 -> 1.05)")
    print("  Cell 43: S54-T0B KEEP1 + 3 Tricks + BioNP 37->25 6-Judge ready!")


if __name__ == "__main__":
    main()
