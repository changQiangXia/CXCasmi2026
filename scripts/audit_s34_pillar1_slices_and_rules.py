#!/usr/bin/env python3
"""
Fast CPU-Only Deep-Slice & Winner's-Curse Rule Audit for Pillar 1 (`v2_pool + LOTUS` Pure-Downstream Rescue).
Uses the ALREADY-CACHED `experiments/s34_research/pillar1_fish_scores_cache.pkl` (ZERO GPU contention!).

Tests:
  1. `B5_ins_3of4_m08`, `B6_ins_3of4_m10`, `B2_ins_4of4_m05`
  2. Winner's-curse-immune variants:
       - `C1_3of4_m08_req_4p_xp`: require `nf >= 3`, `ev >= inc_ev + 0.8`, AND BOTH `z4 > inc_z4` AND `zx > inc_zx`!
       - `C2_3of4_m10_req_4p_xp`: require `nf >= 3`, `ev >= inc_ev + 1.0`, AND BOTH `z4 > inc_z4` AND `zx > inc_zx`!
       - `C3_3of4_m06_req_4p_xp`: require `nf >= 3`, `ev >= inc_ev + 0.6`, AND BOTH `z4 > inc_z4` AND `zx > inc_zx`!
       - `C4_3of4_m08_cap_r3`: same as B5 but only insert at slot >= 3 (protect Rank-1 AND Rank-2)!
       - `C5_3of4_m08_req_4p_xp_cap_r3`: require 4P+XPhys + slot >= 3!
  3. Full subgroup audit on `np246_base_fp25` (`pos_only`, `dual`, `neg_only`, `MW>=450`, `zero_W1_scaf`),
     `cb` VETO (n=120), 2000× scaffold-cluster bootstrap 95% CI, and TRUE_SHUF null control!
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
)
from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1
from src.wave10_pubchem_d2_dnx import _isolated_v4_casmi

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
CACHE_PKL = ROOT / "experiments/s34_research/pillar1_fish_scores_cache.pkl"
OUT_JSON = ROOT / "experiments/s34_research/pillar1_slices_and_winnercurse_audit.json"


def _mrr(lbls) -> float:
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def cluster_boot(diffs: np.ndarray, clusters: list[str], n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    by_c: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        by_c.setdefault(c, []).append(i)
    grp = [np.asarray(v, dtype=np.int64) for v in by_c.values()]
    G = len(grp)
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, G, size=G)
        vals = np.concatenate([diffs[grp[i]] for i in idx])
        boots[b] = float(vals.mean())
    return dict(
        mean=round(float(diffs.mean()), 5),
        ci_lo=round(float(np.percentile(boots, 2.5)), 5),
        ci_hi=round(float(np.percentile(boots, 97.5)), 5),
        p_gt0=round(float((boots > 0.0).mean()), 4),
    )


def apply_pillar1_rule(
    cur25: list[str],
    fish_smis: list[str],
    v10_u: dict, v9_u: dict,
    s22_1_u: dict, s22_2_u: dict,
    d2_u: dict, dnx_u: dict,
    mn_u: dict,
    lib_max: float,
    score_key_fn,
    *,
    lib_max_cap: float = 0.85,
    max_replace: int = 3,
    min_fams: int = 3,
    min_margin: float = 0.8,
    req_4p_xp: bool = False,
    min_insert_pos: int = 1,  # 1 => Rank-2 (0-indexed); 2 => Rank-3
    shuffle_fish: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[list[str], int]:
    K = len(cur25)
    if lib_max >= lib_max_cap or (not fish_smis) or K < 6:
        return list(cur25), 0
    cur_sks = {score_key_fn(s) for s in cur25}
    vf = [
        s for s in fish_smis
        if (score_key_fn(s) not in cur_sks)
        and (s in v10_u and s in v9_u and s in s22_1_u and s in s22_2_u and s in d2_u and s in dnx_u and s in mn_u)
    ]
    if not vf:
        return list(cur25), 0

    union = cur25 + vf
    def fz(ds):
        zs = [_strict_z(_strict_vec(dd, union)[0])[0] for dd in ds if _strict_vec(dd, union)[1]]
        return np.mean(zs, axis=0) if zs else np.zeros(len(union))

    z4 = fz([v10_u, v9_u])
    zx = fz([s22_1_u, s22_2_u])
    zd = fz([d2_u, dnx_u])
    zb_a = np.array([float(mn_u[s][0]) for s in union], dtype=np.float64)
    zb = _strict_z(zb_a)[0] if np.all(np.isfinite(zb_a)) else np.zeros(len(union))

    if shuffle_fish and rng is not None and len(vf) >= 2:
        perm = rng.permutation(len(vf))
        z4[K:] = z4[K:][perm]
        zx[K:] = zx[K:][perm]
        zd[K:] = zd[K:][perm]
        zb[K:] = zb[K:][perm]

    ev = 0.30 * z4 + 0.30 * zx + 0.25 * zd + 0.15 * zb
    cut = max(1, K - max_replace)
    picked = []
    for j in np.argsort(-ev[K:], kind="stable"):
        u = K + int(j)
        c4 = z4[u] > z4[cut:K].min()
        cx = zx[u] > zx[cut:K].min()
        cd = zd[u] > zd[cut:K].min()
        cb = zb[u] > zb[cut:K].min()
        nf = int(c4) + int(cx) + int(cd) + int(cb)
        if req_4p_xp and not (c4 and cx):
            continue
        if nf >= min_fams and ev[u] >= ev[cut:K].min() + min_margin:
            picked.append((union[u], u))
        if len(picked) == min(max_replace, K - 1):
            break
    if not picked:
        return list(cur25), 0

    fin = list(cur25[: K - len(picked)])
    for s_new, u in picked:
        ins = len(fin)
        for pos in range(min_insert_pos, len(fin)):
            ii = union.index(fin[pos])
            c4 = z4[u] > z4[ii]
            cx = zx[u] > zx[ii]
            cd = zd[u] > zd[ii]
            cb = zb[u] > zb[ii]
            nf = int(c4) + int(cx) + int(cd) + int(cb)
            if req_4p_xp and not (c4 and cx):
                continue
            if nf >= min_fams and ev[u] > ev[ii] + min_margin:
                ins = pos
                break
        fin.insert(ins, s_new)
    fin = fin[:K]
    assert fin[0] == cur25[0], "Rank-1 mutated!"
    assert len(fin) == K
    return fin, len(picked)


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    mdl_s32 = NonnegListwiseR2Model.from_dict(
        json.loads((ROOT / "experiments/s32_research/s32_l0_r2only_model.json").read_text()), verify_sha=True
    )
    with open(CACHE_PKL, "rb") as f:
        cache = pickle.load(f)

    # Load W1 scaffolds for zero_W1_scaf slice
    panels_raw = pa.cv3.load_base_panels()
    w1_scafs = set()
    for pn in ("cb", "hard", "tof2k", "np1500"):
        if pn in panels_raw:
            dfp = panels_raw[pn]
            for s in dfp.loc[dfp["label"] == 1, "smiles"].astype(str).unique():
                sc = pa.murcko_scaf(s)
                if sc:
                    w1_scafs.add(sc)

    # Build CB post_S33b
    df_cb = panels_raw["cb"]
    jn_cb = {n: pa._load_score_pq(pa.JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2_cb = pa.load_score_dict(pa.S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3_cb = pa.load_score_dict(pa.S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1_cb = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2_cb = pa.load_score_dict(pa.SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    mn_cb = pa.load_mn_parquet(pa.FEAT_DIR / "w1_cb_bt4_v2_mixed_ip.parquet")
    ice_cb = pa._col_dict(df_cb, "ice"); gl_cb = pa._col_dict(df_cb, "gl")
    p_ords_cb = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df_cb.groupby("molecule_id", sort=False)]
    cb_mids, cb_md = [], {}
    for (mid, g), p_ord in zip(df_cb.groupby("molecule_id", sort=False), p_ords_cb):
        ms = str(mid); cb_mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
        n4 = [jn_cb[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        d2m, dnxm = d2_cb.get(ms, {}), dnx_cb.get(ms, {})
        cb_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=ice_cb.get(ms,{}), gl=gl_cb.get(ms,{}), has_ice=any(v is not None for v in ice_cb.get(ms,{}).values()), has_gl=any(v is not None for v in gl_cb.get(ms,{}).values()), n4=n4, s20_s2=s20_2_cb.get(ms,{}), s20_s3=s20_3_cb.get(ms,{}), s22_s1=s22_1_cb.get(ms,{}), s22_s2=s22_2_cb.get(ms,{}), d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"), mn_ip=mn_cb.get(ms,{}))
    e_cb = pa.run_e160_ext(cb_md, cb_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_cb = pa.run_c2a_multi(e_cb, cb_md)[0]
    d6_cb = pa.run_d6_general(c2_cb, cb_md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_cb = pa.run_post_d6_4px_overflow(d6_cb, e_cb, cb_md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    cb_post, cb_bm = {}, {}
    for ms in cb_mids:
        e = cb_md[ms]; so = ord_cb[ms]; xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        cb_post[ms] = [e["smis"][i] for i in o33]
        cb_bm[ms] = _mrr([e["lbls"][i] for i in o33])

    # Build np246_base_fp25 post_S33b
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    # Also build truth scaffold map from full np246 top100/gt for zero_W1_scaf!
    gt_scaf = {}
    for mid, g in top100.groupby("molecule_id", sort=False):
        tr = g.loc[g["is_truth"] == 1, "smiles"]
        if len(tr) > 0:
            gt_scaf[str(mid)] = pa.murcko_scaf(str(tr.iloc[0]))

    np_mids, np_md, np_scafs, np_pols, np_mws, np_zero_w1 = [], {}, [], [], [], []
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        sc = gt_scaf.get(ms, "")
        np_scafs.append(sc if sc else f"NO:{ms}")
        np_zero_w1.append(bool(sc and (sc not in w1_scafs)))
        np_pols.append(str(g["polarity"].iloc[0]))
        np_mws.append(float(g["exact_mass"].median()))
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"), mn_ip=mn_np.get(ms,{}))
    e_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_np = pa.run_post_d6_4px_overflow(d6_np, e_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    np_post, np_bm = {}, {}
    for ms in np_mids:
        e = np_md[ms]; so = ord_np[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], e["mn_ip"], require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        np_post[ms] = [e["smis"][i] for i in o33]
        np_bm[ms] = _mrr([e["lbls"][i] for i in o33])

    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    _te = rdMolStandardize.TautomerEnumerator()
    _te.SetMaxTautomers(32)
    _te.SetMaxTransforms(32)
    sk_c: dict[str, str] = {}
    def score_key(s: str) -> str:
        if s not in sk_c:
            try:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    sk_c[s] = ""
                else:
                    cm = _te.Canonicalize(m)
                    ik = Chem.MolToInchiKey(cm)
                    sk_c[s] = ik[:14] if ik else ""
            except Exception:
                try:
                    m = Chem.MolFromSmiles(s)
                    sk_c[s] = Chem.MolToInchiKey(m)[:14] if m is not None else ""
                except Exception:
                    sk_c[s] = ""
        return sk_c[s]

    if True:

        configs = [
            ("B2_ins_4of4_m05",           dict(min_fams=4, min_margin=0.5, req_4p_xp=False, min_insert_pos=1)),
            ("B5_ins_3of4_m08",           dict(min_fams=3, min_margin=0.8, req_4p_xp=False, min_insert_pos=1)),
            ("B6_ins_3of4_m10",           dict(min_fams=3, min_margin=1.0, req_4p_xp=False, min_insert_pos=1)),
            ("C1_3of4_m08_req_4p_xp",     dict(min_fams=3, min_margin=0.8, req_4p_xp=True,  min_insert_pos=1)),
            ("C2_3of4_m10_req_4p_xp",     dict(min_fams=3, min_margin=1.0, req_4p_xp=True,  min_insert_pos=1)),
            ("C3_3of4_m06_req_4p_xp",     dict(min_fams=3, min_margin=0.6, req_4p_xp=True,  min_insert_pos=1)),
            ("C4_3of4_m08_cap_r3",        dict(min_fams=3, min_margin=0.8, req_4p_xp=False, min_insert_pos=2)),
            ("C5_3of4_m08_req4pxp_capr3", dict(min_fams=3, min_margin=0.8, req_4p_xp=True,  min_insert_pos=2)),
            ("SHUF_C1_3of4_m08_req4pxp",  dict(min_fams=3, min_margin=0.8, req_4p_xp=True,  min_insert_pos=1, shuffle_fish=True)),
        ]

        out = {"base": {"cb": round(float(np.mean(list(cb_bm.values()))), 5), "np246": round(float(np.mean(list(np_bm.values()))), 5)}, "configs": {}}
        print(f"[BASE] cb={out['base']['cb']:.5f} | np246_base_fp25={out['base']['np246']:.5f}")

        for cname, kw in configs:
            rng = np.random.default_rng(42)
            # CB
            cb_diffs, cb_w, cb_l, cb_chg = [], 0, 0, 0
            for ms in cb_mids:
                e = cb_md[ms]; kp = f"CB::{ms}"
                fin, npick = apply_pillar1_rule(
                    cb_post[ms], cache["cb_fish"].get(ms, []),
                    {**e["n4"][0], **cache["v10_f"].get(kp, {})},
                    {**e["n4"][1], **cache["v9_f"].get(kp, {})},
                    {**e["s22_s1"], **cache["s22_1_f"].get(kp, {})},
                    {**e["s22_s2"], **cache["s22_2_f"].get(kp, {})},
                    {**e["d2"], **cache["cb_d2_f"].get(ms, {})},
                    {**e["dnx"], **cache["cb_dnx_f"].get(ms, {})},
                    {**e["mn_ip"], **cache["mn_f"].get(kp, {})},
                    e["lib_max"], score_key, rng=rng, **kw
                )
                if npick > 0: cb_chg += 1
                orig_t = {e["smis"][i] for i, y in enumerate(e["lbls"]) if y == 1}
                m_new = _mrr([1 if s in orig_t else 0 for s in fin])
                d = m_new - cb_bm[ms]
                cb_diffs.append(d)
                if d > 1e-9: cb_w += 1
                elif d < -1e-9: cb_l += 1

            # np246
            np_diffs, np_ex, np_mi = [], [], []
            np_w, np_l, np_resc, np_disp, np_chg = 0, 0, 0, 0, 0
            rks = []
            for ms in np_mids:
                e = np_md[ms]; kp = f"NP::{ms}"; had_t = (np_bm[ms] > 0.0)
                fin, npick = apply_pillar1_rule(
                    np_post[ms], cache["np_fish"].get(ms, []),
                    {**e["n4"][0], **cache["v10_f"].get(kp, {})},
                    {**e["n4"][1], **cache["v9_f"].get(kp, {})},
                    {**e["s22_s1"], **cache["s22_1_f"].get(kp, {})},
                    {**e["s22_s2"], **cache["s22_2_f"].get(kp, {})},
                    {**e["d2"], **cache["np_d2_f"].get(ms, {})},
                    {**e["dnx"], **cache["np_dnx_f"].get(ms, {})},
                    {**e["mn_ip"], **cache["mn_f"].get(kp, {})},
                    e["lib_max"], score_key, rng=rng, **kw
                )
                if npick > 0: np_chg += 1
                orig_t = {e["smis"][i] for i, y in enumerate(e["lbls"]) if y == 1}
                flbl = [1 if (s in orig_t or score_key(s) == ms) else 0 for s in fin]
                m_new = _mrr(flbl)
                if (not had_t) and m_new > 0: np_resc += 1; rks.append(flbl.index(1) + 1)
                if had_t and m_new == 0: np_disp += 1
                d = m_new - np_bm[ms]
                np_diffs.append(d)
                if had_t: np_ex.append(d)
                else: np_mi.append(d)
                if d > 1e-9: np_w += 1
                elif d < -1e-9: np_l += 1

            da = np.asarray(np_diffs, float)
            boot = cluster_boot(da, np_scafs)
            pols_a = np.asarray(np_pols)
            mws_a = np.asarray(np_mws)
            zw1_a = np.asarray(np_zero_w1)
            slices = {}
            for sn, mask in [
                ("pos_only", pols_a == "pos_only"),
                ("dual", pols_a == "dual"),
                ("neg_only", pols_a == "neg_only"),
                ("mw_ge_450", mws_a >= 450.0),
                ("zero_W1_scaf", zw1_a),
            ]:
                if mask.sum() > 0:
                    slices[sn] = dict(n=int(mask.sum()), dmrr=round(float(da[mask].mean()), 5), W=int((da[mask] > 1e-9).sum()), L=int((da[mask] < -1e-9).sum()))

            rec = dict(
                cb=dict(dmrr=round(float(np.mean(cb_diffs)), 5), W=cb_w, L=cb_l, chg=cb_chg),
                np246=dict(
                    mrr=round(out["base"]["np246"] + float(da.mean()), 5),
                    dmrr=round(float(da.mean()), 5),
                    ex=round(float(np.mean(np_ex)), 5),
                    mi=round(float(np.mean(np_mi)), 5),
                    W=np_w, L=np_l, resc=np_resc, disp=np_disp, chg=np_chg,
                    boot=boot, rks=sorted(rks), slices=slices,
                ),
            )
            out["configs"][cname] = rec
            sl_str = " | ".join(f"{k}:{v['dmrr']:+.4f}({v['W']}W/{v['L']}L)" for k, v in slices.items())
            print(f"  {cname:26s} | cb={rec['cb']['dmrr']:+.5f}({cb_w}W/{cb_l}L) | np={rec['np246']['dmrr']:+.5f} CI[{boot['ci_lo']:+.4f},{boot['ci_hi']:+.4f}] ex={rec['np246']['ex']:+.5f} {np_w}W/{np_l}L +{np_resc}/-{np_disp} | {sl_str}", flush=True)

    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
