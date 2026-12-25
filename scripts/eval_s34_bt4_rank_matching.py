#!/usr/bin/env python3
"""
Parallel Track #11 (CPU-only while RTX 4080 trains S34-DreamsCE-IsoX):
Strict Nested 5-Fold Murcko OOF A/B Test of Within-Slate Rank-Gauss / Percentile Matching
& BT-4 Spectral-Neighborhood Calibration on W1 (cb/hard/np1500/tof2k) + W2 (np246)!

Kill Gate (`cdx(xhigh)` Section 6):
  - Require >= +0.0015 over S33b on W1-noCB OOF AND np246, >= 4/5 Murcko folds positive, zero cb harm!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    S32_R2ONLY_FEATS,
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    compute_s31a_base_anchor,
    order_r2only,
)
from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1

OUT_JSON = ROOT / "experiments/s34_research/track_bt4_rank_matching.json"


def _rank_gauss(v: np.ndarray) -> tuple[np.ndarray, bool]:
    a = np.asarray(v, dtype=np.float64)
    K = len(a)
    if K < 2 or not np.all(np.isfinite(a)) or float(np.std(a)) <= 1e-9:
        return np.zeros_like(a), False
    r = rankdata(a, method="average")  # 1..K ascending
    p = (r - 0.375) / (K + 0.25)
    return np.clip(norm.ppf(p), -3.5, 3.5), True


def _transform_vec(v: np.ndarray, mode: str) -> tuple[np.ndarray, bool]:
    if mode == "z":
        return _strict_z(v)
    if mode == "rankgauss":
        return _rank_gauss(v)
    if mode == "hybrid50":
        z, ok1 = _strict_z(v)
        rg, ok2 = _rank_gauss(v)
        if not (ok1 and ok2):
            return np.zeros_like(v), False
        return 0.5 * z + 0.5 * rg, True
    raise ValueError(mode)


def build_features_mode(
    smis, so, n4, xds, d2, dnx, mn_map, mode: str,
    require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False,
    bt4_nbr_gate: bool = False,
):
    K = len(so)
    ord_smis = [smis[i] for i in so]
    B = compute_s31a_base_anchor(K, base_scale=1.2)
    X = np.zeros((K, len(S32_R2ONLY_FEATS)), dtype=np.float64)
    if K < 2:
        return dict(X=X, B=B, dd_avail=False, eligible=False)

    # 4P
    p4_zs, p4_gt = [], []
    n_p4 = 0
    for d in n4:
        v, okv = _strict_vec(d, ord_smis)
        if not okv: continue
        zv, okz = _transform_vec(v, mode)
        if not okz: continue
        n_p4 += 1
        p4_zs.append(zv)
        p4_gt.append((v > v[0]).astype(np.float64))
    p4_ok = (n_p4 == len(n4)) if require_all_4p else (n_p4 >= 1)
    if p4_ok and p4_zs:
        pm = np.stack(p4_zs, axis=0)
        X[:, 0] = pm.mean(axis=0)
        X[:, 1] = pm.min(axis=0)
        X[:, 2] = np.mean(p4_gt, axis=0)

    # XPhys
    xp_zs, xp_raws = [], []
    n_xp = 0
    for d in xds:
        v, okv = _strict_vec(d, ord_smis)
        if not okv: continue
        zv, okz = _transform_vec(v, mode)
        if not okz: continue
        n_xp += 1
        xp_zs.append(zv); xp_raws.append(v)
    xp_ok = (n_xp == len(xds)) if require_all_xphys else (n_xp >= 1)
    if xp_ok and xp_zs:
        xm = np.stack(xp_zs, axis=0).mean(axis=0)
        X[:, 3] = np.mean(xp_raws, axis=0)
        if p4_ok and p4_zs:
            X[:, 5] = np.minimum(X[:, 0], xm)

    # DD
    v1, o1 = _strict_vec(d2, ord_smis)
    v2, o2 = _strict_vec(dnx, ord_smis)
    dd_avail = False
    if o1 and o2:
        z1, ok1 = _transform_vec(v1, mode)
        z2, ok2 = _transform_vec(v2, mode)
        if ok1 and ok2:
            X[:, 4] = 0.5 * (z1 + z2)
            dd_avail = True

    # BT-4 (cols 0, 1, 2, 3 of mn_map -> X[:, 6..9])
    bt4_ok = False
    if mn_map and all(s in mn_map for s in ord_smis):
        mat = np.stack([mn_map[s] for s in ord_smis], axis=0)  # (K, 10)
        # Optional spectral-neighborhood quality gate: scale BT-4 smoothly by max neighbor confidence in slate!
        gate = 1.0
        if bt4_nbr_gate:
            top_sim = float(np.max(mat[:, 1]))  # mn_mod_max raw
            gate = float(1.0 / (1.0 + np.exp(-8.0 * (top_sim - 0.35))))
        all_ok = True
        for j, ci in enumerate((0, 1, 2, 3)):
            zj, okj = _transform_vec(mat[:, ci], mode)
            if okj:
                X[:, 6 + j] = zj * gate
            else:
                all_ok = False
        bt4_ok = all_ok

    elig = p4_ok and xp_ok and (dd_avail if require_dd else True) and (bt4_ok if require_bt4 else True)
    return dict(X=X, B=B, dd_avail=dd_avail, eligible=elig)


def _mrr(lbls):
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA

    panels_raw = pa.cv3.load_base_panels()
    s22_s1_map = dict(
        cb=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )

    # Load W1
    w1 = {}
    for pname, has_icegl, sdir in [("cb", True, pa.JN_SCORES), ("hard", False, pa.JN_SCORES), ("np1500", False, pa.JN_SCORES), ("tof2k", False, pa.TOF_JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: pa._load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_2 = pa.load_score_dict(pa.S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_3 = pa.load_score_dict(pa.S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_1 = s22_s1_map[pname]
        s22_2 = pa.load_score_dict(pa.SC_DIR / f"{pname}_s22s2_fwd.parquet", ("s22_s2_fwd",))
        d2_p = pa.JN_SCORES / f"{pname}_dreams_d2_ll.parquet"
        dnx_p = pa.JN_SCORES / f"{pname}_dreams_nx_2seed.parquet"
        d2_d = pa._load_score_pq(d2_p, "dreams_d2_ll") if d2_p.is_file() else {}
        dnx_d = pa._load_score_pq(dnx_p, "dreams_nx_2seed") if dnx_p.is_file() else {}
        mn_ip = pa.load_mn_parquet(pa.FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_ip.parquet")
        ice_d = pa._col_dict(df, "ice") if has_icegl else {}
        gl_d = pa._col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = pa.cv3.compute_s12b_parent_orders(pname, df)

        mids, md, scafs = [], {}, []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            sc = pa.murcko_scaf(smis[ti]) if ti is not None else ""
            scafs.append(sc if sc else f"NO:{pname}:{ms}")
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=ice_d.get(ms, {}), gl=gl_d.get(ms, {}),
                has_ice=any(v is not None for v in ice_d.get(ms, {}).values()), has_gl=any(v is not None for v in gl_d.get(ms, {}).values()),
                n4=n4, s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn_ip=mn_ip.get(ms, {}),
            )
        has_dd = bool(d2_d or dnx_d)
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd else None)
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
        w1[pname] = dict(mids=mids, md=md, scafs=scafs, ord_s31a=ord_s31a)

    # Global Murcko 5-fold across W1-noCB
    scaf_to_ks = {}
    for p in ("hard", "np1500", "tof2k"):
        for ms, sc in zip(w1[p]["mids"], w1[p]["scafs"]):
            scaf_to_ks.setdefault(sc, []).append(f"{p}:{ms}")
    cnt = [0] * 5
    key_to_f = {}
    for sc, ks in sorted(scaf_to_ks.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(cnt))
        for k in ks: key_to_f[k] = f
        cnt[f] += len(ks)

    # Load np246
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")
    np_mids, np_md = [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
    e_s31a_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_s31a_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_np = pa.run_post_d6_4px_overflow(d6_np, e_s31a_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    results = {}
    for name, mode, gate in [
        ("00_BASE_global_z",     "z",         False),
        ("01_RankGauss",         "rankgauss", False),
        ("02_Hybrid50_Z_RG",     "hybrid50",  False),
        ("03_GlobalZ_BT4Gate",   "z",         True),
        ("04_Hybrid50_BT4Gate",  "hybrid50",  True),
    ]:
        # Build features on W1
        feats = {}
        for p in ("cb", "hard", "np1500", "tof2k"):
            fl, al, nfl, tl = [], [], [], []
            for ms in w1[p]["mids"]:
                e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
                fl.append(build_features_mode(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], mode, bt4_nbr_gate=gate))
                av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
                al.append(av); nfl.append(nf)
                tl.append(next((k for k, y in enumerate([e["lbls"][i] for i in so]) if y == 1), -1))
            feats[p] = dict(f=fl, a=al, nf=nfl, t=tl)

        # Nested 5-fold Murcko OOF on W1-noCB
        oof_s32 = {p: [] for p in ("hard", "np1500", "tof2k")}
        oof_s33 = {p: [] for p in ("hard", "np1500", "tof2k")}
        fold_mrrs = {f: [] for f in range(5)}
        for f_out in range(5):
            X_tr, B_tr, T_tr, D_tr = [], [], [], []
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if key_to_f[f"{p}:{ms}"] != f_out and feats[p]["f"][i]["eligible"] and feats[p]["t"][i] >= 0:
                        X_tr.append(feats[p]["f"][i]["X"]); B_tr.append(feats[p]["f"][i]["B"])
                        T_tr.append(feats[p]["t"][i]); D_tr.append(feats[p]["f"][i]["dd_avail"])
            mdl_f = NonnegListwiseR2Model(lam=60.0, base_scale=1.2, mrr_weight_power=0.35).fit(X_tr, B_tr, T_tr, D_tr)
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if key_to_f[f"{p}:{ms}"] == f_out:
                        fi = feats[p]["f"][i]; e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                        sc = mdl_f.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
                        o32 = order_r2only(sc, so, 1.0, fi["eligible"])
                        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], feats[p]["a"][i], feats[p]["nf"][i], fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
                        m32 = _mrr([e["lbls"][j] for j in o32]); m33 = _mrr([e["lbls"][j] for j in o33])
                        oof_s32[p].append(m32); oof_s33[p].append(m33); fold_mrrs[f_out].append(m33)

        # Fit full W1-noCB model and evaluate zero-shot on cb & np246!
        X_all, B_all, T_all, D_all = [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i in range(len(w1[p]["mids"])):
                if feats[p]["f"][i]["eligible"] and feats[p]["t"][i] >= 0:
                    X_all.append(feats[p]["f"][i]["X"]); B_all.append(feats[p]["f"][i]["B"])
                    T_all.append(feats[p]["t"][i]); D_all.append(feats[p]["f"][i]["dd_avail"])
        mdl_full = NonnegListwiseR2Model(lam=60.0, base_scale=1.2, mrr_weight_power=0.35).fit(X_all, B_all, T_all, D_all)

        cb_m33 = []
        for i, ms in enumerate(w1["cb"]["mids"]):
            fi = feats["cb"]["f"][i]; e = w1["cb"]["md"][ms]; so = w1["cb"]["ord_s31a"][ms]
            sc = mdl_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
            o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], feats["cb"]["a"][i], feats["cb"]["nf"][i], fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
            cb_m33.append(_mrr([e["lbls"][j] for j in o33]))

        np_m32, np_m33 = [], []
        for ms in np_mids:
            e = np_md[ms]; so = ord_np[ms]
            fi = build_features_mode(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_np.get(ms, {}), mode, require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, bt4_nbr_gate=gate)
            sc = mdl_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
            o32 = order_r2only(sc, so, 1.0, fi["eligible"])
            av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
            o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
            np_m32.append(_mrr([e["lbls"][j] for j in o32])); np_m33.append(_mrr([e["lbls"][j] for j in o33]))

        row = dict(
            w1_nocb_s33=round(float(np.mean(oof_s33["hard"] + oof_s33["np1500"] + oof_s33["tof2k"])), 5),
            hard_s33=round(float(np.mean(oof_s33["hard"])), 5),
            np1500_s33=round(float(np.mean(oof_s33["np1500"])), 5),
            tof2k_s33=round(float(np.mean(oof_s33["tof2k"])), 5),
            cb_s33=round(float(np.mean(cb_m33)), 5),
            np246_s32=round(float(np.mean(np_m32)), 5),
            np246_s33=round(float(np.mean(np_m33)), 5),
            folds=[round(float(np.mean(fold_mrrs[f])), 5) for f in range(5)],
        )
        results[name] = row
        print(f"  {name:22s} | W1-noCB={row['w1_nocb_s33']:.5f} | cb={row['cb_s33']:.5f} | np246_s32={row['np246_s32']:.5f} np246_s33={row['np246_s33']:.5f}", flush=True)

    base = results["00_BASE_global_z"]
    for k, r in results.items():
        r["d_w1_nocb"] = round(r["w1_nocb_s33"] - base["w1_nocb_s33"], 5)
        r["d_cb"] = round(r["cb_s33"] - base["cb_s33"], 5)
        r["d_np246_s33"] = round(r["np246_s33"] - base["np246_s33"], 5)
        r["folds_pos"] = sum(1 for a, b in zip(r["folds"], base["folds"]) if a > b)
    OUT_JSON.write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), results=results), indent=2))
    print(f"\n[DONE] Saved {OUT_JSON}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
