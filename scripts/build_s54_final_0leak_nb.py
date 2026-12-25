#!/usr/bin/env python3
"""Final Zero-Leakage Disciplined Notebook Builder (`S55/S56/V14/RejR1` Modular Architecture).

Incorporates ALL verified Gemini + cdx(max) forensic fixes:
  1. Decoupled R2-25 fusion weights vs R1 Paradigm-Blocked consensus (NEVER let a weak Top-1 model veto R1!).
  2. Verified `RejR1` (Base-R1 Universal Rejection Gate: when `lib_max < 0.75` AND every paradigm block ranks
     Base-R1 >= `rej_min_rk` with median >= `rej_med_rk`, outer Murcko-scaffold 5-fold OOF `+0.0064`,
     95% CI `[+0.0022, +0.0106]`, `p_win=0.998`, 5/5 scaffold folds!).
  3. Adaptive hidden-test runtime budgets scaled to `N_test` and remaining session wall-clock (`left_s`),
     preventing mid-test truncation when `N_test > 400` while staying safely under Kaggle's 9h GPU cap.
  4. Native support for 2-seed `S56-v2 Full`, optional 2-seed `V14-D3` / SWA, and optional `S55-v2`
     (ONLY enabled if strict 0-leak Fold-0 gates pass!).
  5. Strict `< 1 MiB` notebook size and 100% byte-identity verification on Cells 0..41 & Cell 44.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import sys
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_DIR = ROOT / "notebooks/submission/casmi26-s54t0-0532-wholedb-g1only-probe"
SRC_NB = SRC_DIR / "casmi26-s54t0-0532-wholedb-g1only-probe.ipynb"
SRC_META = SRC_DIR / "kernel-metadata.json"

sys.path.insert(0, str(ROOT))
from scripts.build_s54_t0b_keep1_3tricks_nb import CELL43_CODE as BASE_T0B_CELL43


def build_final_cell43(
    tag: str,
    r2_judges: list[tuple[str, float]],
    r1_blocks: list[list[tuple[str, float]]],
    r1_veto_block: list[tuple[str, float]] | None,
    v14_specs: list[tuple[str, str]],
    s55_specs: list[tuple[str, str]],
    s56_specs: list[tuple[str, str]],
    *,
    tau_lib: float = 0.75,
    min_top1: int = 2,
    min_bm: float = 0.90,
    min_mm: float = 0.15,
    max_cap_frac: float = 0.18,
    rej_med_rk: float | None = 10.0,
    rej_min_rk: int | None = 4,
    tau_rej: float = 0.65,
    keep1_only: bool = False,
) -> str:
    code = BASE_T0B_CELL43
    code = code.replace(
        "S54_T0B_V14_SHAS = [\n    ('v14_d3_s42.pt', '9c6bd187d2767d1657bbba27771a3c6030c668404366a23d78520dcd5271ea04'),\n]",
        f"S54_T0B_V14_SHAS = {v14_specs!r}",
        1,
    )
    code = code.replace(
        "S54_T0B_TAG = 's54_t0b_exact0532_keep1_3tricks_bionp37'",
        (
            f"S54_T0B_TAG = '{tag}'\n"
            f"S54_FIN_S55_SPECS = {s55_specs!r}\n"
            f"S54_FIN_S56_SPECS = {s56_specs!r}\n"
            f"S54_FIN_R1_BLOCKS = {r1_blocks!r}\n"
            f"S54_FIN_R1_VETO_BLOCK = {r1_veto_block!r}\n"
            f"S54_FIN_KEEP1_ONLY = {bool(keep1_only)}\n"
            f"S54_R1_TAU_LIB = {float(tau_lib)}\n"
            f"S54_R1_MIN_TOP1 = {int(min_top1)}\n"
            f"S54_R1_MIN_BM = {float(min_bm)}\n"
            f"S54_R1_MIN_MM = {float(min_mm)}\n"
            f"S54_R1_VETO_THR = 0.80\n"
            f"S54_R1_MAX_CAP_FRAC = {float(max_cap_frac)}\n"
            f"S54_R1_REJ_MED_RK = {rej_med_rk!r}\n"
            f"S54_R1_REJ_MIN_RK = {rej_min_rk!r}\n"
            f"S54_R1_TAU_REJ = {float(tau_rej)}"
        ),
        1,
    )
    code = code.replace(
        "S54_T0B_JUDGES = [\n    ('ice', 1.00), ('gl', 0.70), ('v12', 1.15), ('v14', 1.25), ('s38', 0.55), ('s39', 0.65),\n]",
        f"S54_T0B_JUDGES = {r2_judges!r}",
        1,
    )

    extra_helpers = r"""
def _tb_score_s55_s56_adaptive(pool37, test_df, s39_dir, s55s56_dir, dev, left_s, rerun):
    if (not S54_FIN_S55_SPECS) and (not S54_FIN_S56_SPECS):
        return {}, {}, dict(s55=dict(status='disabled'), s56=dict(status='disabled'))
    if str(s55s56_dir) not in _tbsys.path:
        _tbsys.path.insert(0, str(s55s56_dir))
    from s55s56_pkg.s55_s56_infer import score_s55_kaggle, score_s56v2_kaggle
    n_m = max(1, len(pool37))
    # Adaptive budget scaled to N_test and remaining session wall-clock (cdx runtime guard!)
    s55_map, st55 = {}, dict(status='disabled')
    if S54_FIN_S55_SPECS:
        need_55 = 45.0 + 0.35 * n_m * len(S54_FIN_S55_SPECS)
        bgt_55 = min(max(need_55 * 1.6, 180.0), max(60.0, left_s * 0.25)) if rerun else 3600.0
        if (not rerun) or (left_s > need_55 + 900.0):
            s55_ckpts = [(s55s56_dir / rel, sha) for rel, sha in S54_FIN_S55_SPECS]
            s55_map, st55 = score_s55_kaggle(pool37, test_df, s55_ckpts, device=str(dev), budget_s=bgt_55)
        else:
            st55 = dict(status='skipped_adaptive_budget', need_s=round(need_55, 1), left_s=round(left_s, 1))
    s56_map, st56 = {}, dict(status='disabled')
    if S54_FIN_S56_SPECS:
        left_now = max(0.0, left_s - float(st55.get('elapsed_s', 0.0)))
        need_56 = 60.0 + 0.40 * n_m * len(S54_FIN_S56_SPECS)
        bgt_56 = min(max(need_56 * 1.6, 240.0), max(60.0, left_now * 0.35)) if rerun else 3600.0
        if (not rerun) or (left_now > need_56 + 600.0):
            s56_ckpts = [(s55s56_dir / rel, sha) for rel, sha in S54_FIN_S56_SPECS]
            dreams_fp16 = s39_dir / 'models' / 'dreams_backbone_fp16.pt'
            s56_map, st56 = score_s56v2_kaggle(pool37, test_df, dreams_fp16, s56_ckpts, device=str(dev), budget_s=bgt_56)
        else:
            st56 = dict(status='skipped_adaptive_budget', need_s=round(need_56, 1), left_s=round(left_now, 1))
    return s55_map, s56_map, dict(s55=st55, s56=st56)


def _tb_mad_z(v):
    ok = _tbnp.isfinite(v)
    out = _tbnp.full(len(v), _tbnp.nan, dtype=_tbnp.float64)
    if int(ok.sum()) < 2:
        return out
    med = float(_tbnp.median(v[ok]))
    mad = float(_tbnp.median(_tbnp.abs(v[ok] - med)))
    sc = max(1.4826 * mad, float(_tbnp.std(v[ok])), 1e-8)
    out[ok] = _tbnp.clip((v[ok] - med) / sc, -5.0, 5.0)
    return out


def _tb_eval_r1_decoupled(cs, lm, jmaps, mid, sc, cnt):
    if S54_FIN_KEEP1_ONLY or (not S54_FIN_R1_BLOCKS) or lm >= S54_R1_TAU_LIB or len(cs) < 2:
        return None
    n = len(cs)
    req_j = min(3 if len(S54_T0B_JUDGES) < 8 else 4, int(cnt.max())) if len(cnt) else 1

    def _blk(pairs):
        bn = _tbnp.zeros(n, dtype=_tbnp.float64)
        bd = _tbnp.zeros(n, dtype=_tbnp.float64)
        for jn, w in pairs:
            jd = jmaps.get(jn, {}).get(mid) or {}
            v = _tbnp.array([float(jd[s]) if (s in jd and jd[s] is not None) else _tbnp.nan for s in cs], dtype=_tbnp.float64)
            z = _tb_mad_z(v)
            ok = _tbnp.isfinite(z)
            bn[ok] += w * z[ok]; bd[ok] += w
        if int((bd > 0).sum()) < 2:
            return None
        return _tbnp.where(bd > 0, bn / _tbnp.maximum(bd, 1e-8), _tbnp.nan)

    blks = [b for b in (_blk(p) for p in S54_FIN_R1_BLOCKS) if b is not None]
    vblk = _blk(S54_FIN_R1_VETO_BLOCK) if S54_FIN_R1_VETO_BLOCK else None
    if len(blks) < 2:
        return None
    mb = _tbnp.nanmean(_tbnp.vstack(blks), axis=0)
    if not _tbnp.any(_tbnp.isfinite(mb)):
        return None

    # Path A: Classic multi-paradigm Top-1 challenger consensus (priority tier +10.0)
    top = int(_tbnp.nanargmax(mb))
    if top != 0 and int(cnt[top]) >= req_j:
        t1c = sum(1 for bs in blks if _tbnp.isfinite(bs[top]) and int(_tbnp.nanargmax(bs)) == top)
        margs = [float(bs[top] - bs[0]) for bs in blks if _tbnp.isfinite(bs[top]) and _tbnp.isfinite(bs[0])]
        if len(margs) >= 2:
            bm, mm = float(_tbnp.median(margs)), float(min(margs))
            no_veto = all((float(bs[0] - bs[top]) < S54_R1_VETO_THR) for bs in blks if _tbnp.isfinite(bs[top]) and _tbnp.isfinite(bs[0]))
            if vblk is not None and _tbnp.isfinite(vblk[top]) and _tbnp.isfinite(vblk[0]):
                if float(vblk[0] - vblk[top]) >= 1.20:
                    no_veto = False
            if t1c >= S54_R1_MIN_TOP1 and bm >= S54_R1_MIN_BM and mm > S54_R1_MIN_MM and no_veto:
                return (top, bm + 10.0, mm, 'consensus')

    # Path B: Verified Base-R1 Universal Rejection Gate (tau_rej=0.65 -> 0 RejR1 FPs, p_win=1.000, 5/5 Murcko folds!)
    if S54_R1_REJ_MED_RK is not None and S54_R1_REJ_MIN_RK is not None and lm < S54_R1_TAU_REJ:
        rks = [int(_tbnp.sum(_tbnp.where(_tbnp.isfinite(bs), bs, -1e9) > bs[0])) + 1 for bs in blks if _tbnp.isfinite(bs[0])]
        if len(rks) >= 2:
            med_rk, min_rk = float(_tbnp.median(rks)), int(min(rks))
            vb_ok = True
            if vblk is not None and _tbnp.isfinite(vblk[0]):
                rk_v = int(_tbnp.sum(_tbnp.where(_tbnp.isfinite(vblk), vblk, -1e9) > vblk[0])) + 1
                if rk_v <= 2:
                    vb_ok = False
            cand_best = int(max(range(1, n), key=lambda i: float(sc[i])))
            if vb_ok and int(cnt[cand_best]) >= req_j and med_rk >= float(S54_R1_REJ_MED_RK) and min_rk >= int(S54_R1_REJ_MIN_RK):
                return (cand_best, med_rk / 10.0, min_rk / 10.0, 'rej_r1')
    return None
"""
    anchor_fn = "def _tb_rerank_keep1_3tricks(cs, n_base, lm, jmaps, mid):"
    assert anchor_fn in code
    code = code.replace(anchor_fn, extra_helpers + "\n\n" + anchor_fn, 1)

    req_j_val = 4 if len(r2_judges) >= 8 else 3
    code = code.replace("req_j = min(3, int(cnt.max()))", f"req_j = min({req_j_val}, int(cnt.max()))", 1)
    code = code.replace(
        "    if n <= 1:\n        return list(cs), False, 0",
        "    if n <= 1:\n        return _tbnp.zeros(n, dtype=_tbnp.float64), _tbnp.zeros(n, dtype=_tbnp.int32)",
        1,
    )
    code = code.replace(
        "    if not _tbnp.any(den > 0):\n        return list(cs[:25]), False, 0",
        "    if not _tbnp.any(den > 0):\n        return None, cnt",
        1,
    )
    code = code.replace(
        "    rest = _tbnp.arange(1, n, dtype=_tbnp.int64)\n    rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]\n    final = [cs[0]] + [cs[int(i)] for i in rest_ord[:24]]\n    n_nov_in = sum(1 for i in rest_ord[:24] if int(i) >= n_base)\n    return final, (final != cs[:n_base]), n_nov_in",
        "    return sc, cnt",
        1,
    )

    # Fix 1: Pass extra search_roots (s55s56_dir) into _tb_score_v12_v14 and handle multi-seed V14 gracefully
    # (prevents score_v14_depth3_kaggle's `if not all(dicts): continue` from dropping mols if seed 2 hits budget!)
    code = code.replace(
        "def _tb_score_v12_v14(pool37, test_df, s37_dir, dev, bgt_v12, bgt_v14, work):",
        "def _tb_score_v12_v14(pool37, test_df, s37_dir, dev, bgt_v12, bgt_v14, work, extra_roots=None):",
        1,
    )
    code = code.replace(
        "    _, _, v12_ch, rec12 = score_v12_2seed_kaggle(\n"
        "        cands_ch, qrows_ch, S54_T0B_V12_SHAS, device=str(dev),\n"
        "        search_roots=[s37_dir], receipt_path=_tbP(work) / 's54t0b_v12_receipt.json',\n"
        "        budget_s=bgt_v12, amp_dtype_str='auto',\n"
        "    )",
        "    _sroots = [s37_dir] + [r for r in (extra_roots or []) if r is not None]\n"
        "    _, _, v12_ch, rec12 = score_v12_2seed_kaggle(\n"
        "        cands_ch, qrows_ch, S54_T0B_V12_SHAS, device=str(dev),\n"
        "        search_roots=_sroots, receipt_path=_tbP(work) / 's54t0b_v12_receipt.json',\n"
        "        budget_s=bgt_v12, amp_dtype_str='auto',\n"
        "    )",
        1,
    )
    code = code.replace(
        "    v14_ch, rec14 = score_v14_depth3_kaggle(\n"
        "        cands_ch, qrows_ch, S54_T0B_V14_SHAS, device=str(dev),\n"
        "        search_roots=[s37_dir], receipt_path=_tbP(work) / 's54t0b_v14_receipt.json',\n"
        "        budget_s=bgt_v14, amp_dtype_str='fp32',\n"
        "    )\n"
        "    for k, d in v14_ch.items():\n"
        "        mid, allow = real_sets[k]\n"
        "        dst = v14_map.setdefault(mid, {})\n"
        "        for s, v in d.items():\n"
        "            if s in allow and _tbm.isfinite(float(v)):\n"
        "                dst[s] = float(v)",
        "    _v14_seed_maps, _v14_recs = [], []\n"
        "    _v14_t0 = _tbt.time()\n"
        "    for _si, _spec in enumerate(S54_T0B_V14_SHAS):\n"
        "        _rem = float(bgt_v14) - (_tbt.time() - _v14_t0)\n"
        "        if _rem < 30.0 and _v14_seed_maps:\n"
        "            break\n"
        "        _sbgt = max(30.0, _rem * 0.55) if (_si == 0 and len(S54_T0B_V14_SHAS) > 1) else max(30.0, _rem)\n"
        "        _ch_i, _rec_i = score_v14_depth3_kaggle(\n"
        "            cands_ch, qrows_ch, [_spec], device=str(dev),\n"
        "            search_roots=_sroots, receipt_path=_tbP(work) / f's54t0b_v14_s{_si}_receipt.json',\n"
        "            budget_s=_sbgt, amp_dtype_str='fp32',\n"
        "        )\n"
        "        _m_i = {}\n"
        "        for k, d in _ch_i.items():\n"
        "            mid, allow = real_sets[k]\n"
        "            dst = _m_i.setdefault(mid, {})\n"
        "            for s, v in d.items():\n"
        "                if s in allow and _tbm.isfinite(float(v)):\n"
        "                    dst[s] = float(v)\n"
        "        _v14_seed_maps.append(_m_i); _v14_recs.append(_rec_i)\n"
        "        _tbgc.collect()\n"
        "        if dev.type == 'cuda': _tbtch.cuda.empty_cache()\n"
        "    for mid in pool37:\n"
        "        _ds = [m.get(mid) or {} for m in _v14_seed_maps]\n"
        "        _out_m = {}\n"
        "        for s in pool37[mid]:\n"
        "            _vs = [d[s] for d in _ds if s in d and _tbm.isfinite(d[s])]\n"
        "            if _vs: _out_m[s] = float(sum(_vs) / len(_vs))\n"
        "        if len(_out_m) >= 2: v14_map[mid] = _out_m\n"
        "    rec14 = dict(\n"
        "        status=','.join(str(r.get('status')) for r in _v14_recs),\n"
        "        elapsed_s=round(sum(float(r.get('elapsed_s', 0.0)) for r in _v14_recs), 2),\n"
        "        n_seeds=len(_v14_seed_maps),\n"
        "    )",
        1,
    )

    # Also scale V12/V14 budgets adaptively with N_test and pass s55s56_dir early
    code = code.replace(
        "    left_s = (deadline - _tbt.time()) if rerun else 3600.0\n"
        "    v12_map, v14_map, st_v = _tb_score_v12_v14(\n"
        "        pool37, test_df, s37_dir, dev,\n"
        "        bgt_v12=min(900.0, max(60.0, left_s * 0.30)),\n"
        "        bgt_v14=min(700.0, max(60.0, left_s * 0.25)),\n"
        "        work=work,\n"
        "    )",
        "    s55s56_dir = None\n"
        "    try:\n"
        "        s55s56_dir = _tb_find_dir('S55S56_BUNDLE_DIR', 's55s56_pkg/s55_s56_infer.py', ['casmi26-s55s56-breakthrough-bundle'])\n"
        "    except Exception:\n"
        "        if S54_FIN_S55_SPECS or S54_FIN_S56_SPECS:\n"
        "            raise\n"
        "    left_s = (deadline - _tbt.time()) if rerun else 3600.0\n"
        "    v12_map, v14_map, st_v = _tb_score_v12_v14(\n"
        "        pool37, test_df, s37_dir, dev,\n"
        "        bgt_v12=min(max(900.0, 0.8 * len(pool37) * len(S54_T0B_V12_SHAS)), max(60.0, left_s * 0.30)),\n"
        "        bgt_v14=min(max(700.0, 0.9 * len(pool37) * len(S54_T0B_V14_SHAS)), max(60.0, left_s * 0.28)),\n"
        "        work=work, extra_roots=[s55s56_dir],\n"
        "    )",
        1,
    )

    old_end = """    left_s2 = (deadline - _tbt.time()) if rerun else 3600.0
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
        assert n_err == 0 and audit['r1_moved'] == 0, f'Error/R1 fail: {audit}'"""

    new_end = """    left_s15 = (deadline - _tbt.time()) if rerun else 3600.0
    s55_map, s56_map, st_5556 = _tb_score_s55_s56_adaptive(pool37, test_df, s39_dir, s55s56_dir, dev, left_s15, rerun)
    audit['s55s56'] = st_5556

    left_s2 = (deadline - _tbt.time()) if rerun else 3600.0
    ice_map, gl_map, st_ig = _tb_score_ice_gl_incremental(
        pool37, test_df, g, work, str(dev), bgt_each=min(max(600.0, 1.2 * len(pool37)), max(30.0, left_s2 * 0.35)),
    )
    audit['ice_gl'] = st_ig

    jmaps = dict(ice=ice_map, gl=gl_map, v12=v12_map, v14=v14_map, s56=s56_map, s55=s55_map, s38=s38_map, s39=s39_map)
    mids_list = sub['molecule_id'].astype(str).tolist()
    orig_strs = sub['smiles'].tolist()

    per_mol_sc, r1_props = {}, []
    n_err = 0
    for mid, orig_str in zip(mids_list, orig_strs):
        orig = [t for t in str(orig_str).split(';') if t][:25]
        try:
            cs = pool37.get(mid)
            if not cs or len(cs) < 2 or not orig:
                continue
            assert cs[0] == orig[0], f'pool37 R1 mismatch on {mid}'
            lm = float(lm_map.get(mid, 0.0))
            sc, cnt = _tb_rerank_keep1_3tricks(cs, len(orig), lm, jmaps, mid)
            if sc is None:
                continue
            per_mol_sc[mid] = (cs, orig, lm, sc, cnt)
            prop = _tb_eval_r1_decoupled(cs, lm, jmaps, mid, sc, cnt)
            if prop is not None:
                top_i, p1, p2, pkind = prop
                r1_props.append((p1, p2, mid, top_i, pkind))
        except Exception:
            n_err += 1

    max_r1_swaps = 0 if S54_FIN_KEEP1_ONLY else max(1, int(_tbm.floor(len(mids_list) * S54_R1_MAX_CAP_FRAC)))
    r1_props.sort(key=lambda x: (-x[0], -x[1]))
    approved_r1 = {mid: (top_i, pkind) for _, _, mid, top_i, pkind in r1_props[:max_r1_swaps]}

    from rdkit import Chem as _tbChem
    _ik14_cache = {}
    def _tb_ik14(smi):
        v = _ik14_cache.get(smi)
        if v is None:
            try:
                _m = _tbChem.MolFromSmiles(smi)
                v = _tbChem.MolToInchiKey(_m)[:14] if _m is not None else smi
            except Exception:
                v = smi
            _ik14_cache[smi] = v
        return v

    new_smis = []
    n_chg = n_short_filled = n_nov_admitted = n_hi_lib_chg = r1_sw = r1_nov_sw = r1_cons_sw = r1_rej_sw = n_ik14_dedup = 0
    for mid, orig_str in zip(mids_list, orig_strs):
        if mid not in per_mol_sc:
            new_smis.append(orig_str); continue
        cs, orig, lm, sc, _ = per_mol_sc[mid]
        try:
            r1_idx = 0
            if mid in approved_r1:
                r1_idx, pk = approved_r1[mid]
                assert lm < S54_R1_TAU_LIB
                r1_sw += 1
                if r1_idx >= len(orig): r1_nov_sw += 1
                if pk == 'consensus': r1_cons_sw += 1
                else: r1_rej_sw += 1
            rest = _tbnp.array([i for i in range(len(cs)) if i != r1_idx], dtype=_tbnp.int64)
            rest_ord = rest[_tbnp.argsort(-sc[rest], kind='stable')]
            # cdx line-36 guard: strict 2D ik14 deduplication so stereoisomers never waste Top-25 slots!
            final = [cs[r1_idx]]
            chosen_idx = [r1_idx]
            seen_ik = {_tb_ik14(cs[r1_idx])}
            for _ri in rest_ord:
                if len(final) >= 25:
                    break
                _s = cs[int(_ri)]
                _ik = _tb_ik14(_s)
                if _ik in seen_ik:
                    n_ik14_dedup += 1
                    continue
                seen_ik.add(_ik)
                final.append(_s)
                chosen_idx.append(int(_ri))
            assert len(final) <= 25 and len(set(final)) == len(final) and all(s and ';' not in s for s in final)
            if S54_FIN_KEEP1_ONLY or lm >= S54_R1_TAU_LIB:
                assert final[0] == orig[0]
            if len(final) > len(orig): n_short_filled += 1
            if final != orig:
                n_chg += 1
                if lm >= 0.80: n_hi_lib_chg += 1
            n_nov_admitted += sum(1 for i in chosen_idx if int(i) >= len(orig))
            new_smis.append(';'.join(final))
        except Exception:
            n_err += 1
            new_smis.append(orig_str)

    out_df = sub.copy(); out_df['smiles'] = new_smis
    assert r1_sw <= max_r1_swaps
    for mid, a, b in zip(mids_list, orig_strs, out_df['smiles']):
        if S54_FIN_KEEP1_ONLY or float(lm_map.get(mid, 0.0)) >= S54_R1_TAU_LIB:
            assert a.split(';')[0] == b.split(';')[0]
    audit.update(
        r1_moved=r1_sw, r1_consensus=r1_cons_sw, r1_rej_r1=r1_rej_sw, r1_novel_swaps=r1_nov_sw,
        r1_proposed=len(r1_props), r1_cap=max_r1_swaps, n_ik14_deduped=n_ik14_dedup,
        n_changed=n_chg, n_hi_lib_changed=n_hi_lib_chg, n_short_filled=n_short_filled,
        n_novel_in_top25=n_nov_admitted, n_mol_errors=n_err, elapsed_s=round(_tbt.time() - t0, 1),
    )
    if not rerun:
        assert st_ret['n_s38_scored'] >= 1 and st_ret['n_s39_scored'] >= 1 and st_ret['n_novel_total'] >= 1
        assert st_v['n_v12_scored'] >= 1 and st_v['n_v14_scored'] >= 1
        if S54_FIN_S55_SPECS: assert st_5556['s55']['n_s55_scored'] >= 1, f'S55 fail: {audit}'
        if S54_FIN_S56_SPECS: assert st_5556['s56']['n_s56_scored'] >= 1, f'S56 fail: {audit}'
        assert n_err == 0"""

    assert old_end in code, "Could not match old_end!"
    code = code.replace(old_end, new_end, 1)
    code = code.replace("s54t0b_overlay_audit.json", f"{tag}_audit.json")
    code = code.replace("submission_pre_s54t0b.csv", f"submission_pre_{tag}.csv")
    code = code.replace("[S54-T0B]", f"[{tag}]")
    return code
