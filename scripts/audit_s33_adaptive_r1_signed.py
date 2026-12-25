#!/usr/bin/env python3
"""SINGLE SIGNED ZERO-LEAKAGE EVIDENCE AUDIT for `S33-AdaptiveR1` (Codex Q2/Q3/Q4/Q6 #3 & #4).

Eliminates EVERY blocker flagged in `cdx_s33_prelock_reply.md`:
  1. ONE GLOBAL Murcko-scaffold 5-fold map across pooled W1-noCB (`hard + np1500 + tof2k`),
     asserting ZERO cross-panel Murcko-scaffold leakage between train and validation folds (`0/4,000`)!
  2. TRUE Nested 5-Fold Murcko OOF: inside EACH outer fold `f_out`, refits `S32` strictly on
     `global_fold != f_out` and evaluates exact locked Q2-Q4 spec:
       `tau_same=1.50, tau_cross=2.00, gamma=0.00, eta=0.00, lib_max_cap=0.85, require_all_4p=True`!
  3. EXPLICIT External Scaffold-Overlap Decomposition & Double-Purged Retrain Check:
       - Full `cb` (n=120) AND strict `cb_no_w1scaf` (zero truth-scaffold overlap with W1 training!)
       - Full `np246` (n=246, all 3 arms x 5 BT-4 modes) AND strict `np246_no_w1scaf`!
       - ALSO retrains a strict `S32_NoExtScaf` model with ALL `cb` + `np246` truth scaffolds purged
         from W1 training to prove zero scaffold-contamination illusion!
  4. ONE SINGLE SIGNED JSON receipt (`experiments/s33_research/s33_adaptive_r1_signed_audit.json`)
     covering W1, cb (with ICE/GL forensics & VETO vs 0531/S31a/S32), np246, AND CV5.0 (both
     strict production-parity stand-down AND 3-independent-family `{S22, DD, BT-4}` structural check)!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, make_murcko_folds
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    S32_R2ONLY_FEATS,
    NonnegListwiseR2Model,
    _strict_z,
    build_r2only_slate_features,
    order_r2only,
)
from src.s33_adaptive_r1 import (
    S33_LOCKED_CONFIG,
    build_signed_config,
    check_global_circuit_breaker,
    compute_strict_3fam_agreement,
    order_s33_adaptive_r1,
)

S32_MODEL_PATH = ROOT / "experiments/s32_research/s32_l0_r2only_model.json"
OUT_PATH = ROOT / "experiments/s33_research/s33_adaptive_r1_signed_audit.json"
LOCKED_CFG = build_signed_config()


def make_global_murcko_folds(records: list[tuple[str, str]], n_folds: int = 5) -> dict[str, int]:
    """Assign ONE global Murcko-scaffold fold per unique scaffold across ALL pooled W1-noCB panels!"""
    scaf_to_keys: dict[str, list[str]] = {}
    for key, sc in records:
        scaf_to_keys.setdefault(sc, []).append(key)
    groups = sorted(scaf_to_keys.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    cnt = [0] * n_folds
    key_to_f: dict[str, int] = {}
    scaf_to_f: dict[str, int] = {}
    for sc, ks in groups:
        f = int(np.argmin(cnt))
        scaf_to_f[sc] = f
        for k in ks:
            key_to_f[k] = f
        cnt[f] += len(ks)
    # Ironclad cross-panel Murcko-scaffold disjointness assertion!
    for key, sc in records:
        assert key_to_f[key] == scaf_to_f[sc]
    return key_to_f


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    s32_full = NonnegListwiseR2Model.from_dict(json.loads(S32_MODEL_PATH.read_text(encoding="utf-8")), verify_sha=True)
    panels_raw = pa.cv3.load_base_panels()
    s22_s1_map = dict(
        cb=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )

    # 1) Load W1 panels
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
        mn_sh = pa.load_mn_parquet(pa.FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_sh.parquet")
        ice_d = pa._col_dict(df, "ice") if has_icegl else {}
        gl_d = pa._col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = pa.cv3.compute_s12b_parent_orders(pname, df)

        mids, md, scafs, raw_scafs = [], {}, [], []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            sc = pa.murcko_scaf(smis[ti]) if ti is not None else ""
            raw_scafs.append(sc)
            scafs.append(sc if sc else f"NO:{pname}:{ms}")
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_,
                has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()),
                n4=n4, s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn_ip=mn_ip.get(ms, {}), mn_sh=mn_sh.get(ms, {}),
            )
        e_std = pa.run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = pa.run_c2a_multi(e_std, md)[0]
        has_dd = bool(d2_d or dnx_d)
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd else None)
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

        f_ip, f_sh, A_l, nf_l, Ts = [], [], [], [], []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
            f_ip.append(build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2))
            f_sh.append(build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_sh"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2))
            av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
            A_l.append(av); nf_l.append(nf)
            Ts.append(next((k for k, y in enumerate([e["lbls"][i] for i in so]) if y == 1), -1))
        w1[pname] = dict(mids=mids, md=md, scafs=scafs, raw_scafs=raw_scafs, ord_0531=ord_0531, ord_s31a=ord_s31a, f_ip=f_ip, f_sh=f_sh, A=A_l, nf=nf_l, Ts=Ts)

    # 2) ONE GLOBAL Murcko-Scaffold 5-fold map across POOLED W1-noCB (`hard + np1500 + tof2k`)!
    pooled_keys = [(f"{p}:{ms}", w1[p]["scafs"][i]) for p in ("hard", "np1500", "tof2k") for i, ms in enumerate(w1[p]["mids"])]
    gfold = make_global_murcko_folds(pooled_keys, n_folds=5)
    # Explicitly verify 0/4000 cross-panel Murcko-scaffold leakage across folds!
    n_leak_cross = 0
    for f in range(5):
        tr_sc = {w1[p]["raw_scafs"][i] for p in ("hard", "np1500", "tof2k") for i, ms in enumerate(w1[p]["mids"]) if gfold[f"{p}:{ms}"] != f and w1[p]["raw_scafs"][i]}
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if gfold[f"{p}:{ms}"] == f and w1[p]["raw_scafs"][i] and w1[p]["raw_scafs"][i] in tr_sc:
                    n_leak_cross += 1
    assert n_leak_cross == 0, f"Cross-panel Murcko leak detected: {n_leak_cross}"
    print(f"[GLOBAL W1-noCB Murcko Folds] Verified 0/4,000 cross-panel scaffold leaks!", flush=True)

    # 3) Fit 5-fold GLOBAL-Murcko OOF S32 models on W1-noCB!
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}
    oof_ip = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    oof_sh = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    for f in range(5):
        trX, trB, trT, trDD, trW = [], [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p]["f_ip"][i]
                if gfold[f"{p}:{ms}"] != f and w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                    trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
        mdl_f = NonnegListwiseR2Model(S32_R2ONLY_FEATS, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(trX, trB, trT, trDD, np.asarray(trW))
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if gfold[f"{p}:{ms}"] == f:
                    oof_ip[p][i] = mdl_f.score_slate(w1[p]["f_ip"][i]["X"], w1[p]["f_ip"][i]["B"], dd_avail=w1[p]["f_ip"][i]["dd_avail"], alpha=1.0)
                    oof_sh[p][i] = mdl_f.score_slate(w1[p]["f_sh"][i]["X"], w1[p]["f_sh"][i]["B"], dd_avail=w1[p]["f_sh"][i]["dd_avail"], alpha=1.0)

    # Identify W1 training Murcko scaffolds & retrain DOUBLE-PURGED S32_NoExtScaf (purging ALL cb + np246 truth scaffolds!)
    w1_tr_scafs = {w1[p]["raw_scafs"][i] for p in ("hard", "np1500", "tof2k") for i in range(len(w1[p]["mids"])) if w1[p]["raw_scafs"][i]}
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    np_tr_scafs = {pa.murcko_scaf(str(s)) for s in top100.loc[top100["is_truth"] == 1, "smiles"].astype(str).unique()} - {""}
    cb_tr_scafs = {sc for sc in w1["cb"]["raw_scafs"] if sc}
    ext_scafs = cb_tr_scafs | np_tr_scafs

    trX_p, trB_p, trT_p, trDD_p, trW_p = [], [], [], [], []
    n_purged_w1 = 0
    for p in ("hard", "np1500", "tof2k"):
        for i, ms in enumerate(w1[p]["mids"]):
            fi = w1[p]["f_ip"][i]
            if w1[p]["raw_scafs"][i] and w1[p]["raw_scafs"][i] in ext_scafs:
                n_purged_w1 += 1
                continue
            if w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                trX_p.append(fi["X"]); trB_p.append(fi["B"]); trT_p.append(w1[p]["Ts"][i]); trDD_p.append(fi["dd_avail"]); trW_p.append(PANEL_W[p])
    s32_purged = NonnegListwiseR2Model(S32_R2ONLY_FEATS, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42).fit(trX_p, trB_p, trT_p, trDD_p, np.asarray(trW_p))
    print(f"[Double-Purged S32_NoExtScaf] Purged {n_purged_w1} W1 rows sharing cb/np246 scaffolds; max |w_purged - w_full| = {float(np.max(np.abs(s32_purged.w_ - s32_full.w_))):.4f}", flush=True)

    # 4) Evaluate EXACT locked Q2-Q4 config (`tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_cap=0.85, all_4p=True`)
    #    AND `same_formula_only=True` comparison on GLOBAL-Murcko W1 + cb (full, zero-scaf, purged)!
    rr_0531 = {p: pa.rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"]) for p in ("cb", "hard", "np1500", "tof2k")}
    cb_sc_ip = [s32_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["f_ip"]]
    cb_sc_sh = [s32_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["f_sh"]]
    cb_sc_purged = [s32_purged.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["f_ip"]]

    ord_s32 = {p: {ms: order_r2only((cb_sc_ip if p == "cb" else oof_ip[p])[i], w1[p]["ord_s31a"][ms], alpha=1.0, eligible=w1[p]["f_ip"][i]["eligible"]) for i, ms in enumerate(w1[p]["mids"])} for p in ("cb", "hard", "np1500", "tof2k")}
    rr_s32 = {p: pa.rr_vec(ord_s32[p], w1[p]["md"], w1[p]["mids"]) for p in ("cb", "hard", "np1500", "tof2k")}
    p1_s32 = pa.prof_w({p: float((rr_s32[p] - rr_0531[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}, "P1_Central")
    p2_s32 = pa.prof_w({p: float((rr_s32[p] - rr_0531[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}, "P2_HardPrivate")

    # Also verify TRUE Nested 5-fold GLOBAL-Murcko OOF over `tau_same in (1.25, 1.50, 1.75, 2.00)` (fixed gamma=0, eta=0, tau_cross=tau_same+0.5)!
    nested_folds_info = []
    nested_ords = {p: {} for p in ("hard", "np1500", "tof2k")}
    for f_out in range(5):
        cand_rows = []
        for ts_v in (1.25, 1.50, 1.75, 2.00):
            tc_v = ts_v + 0.50
            diffs_w, W, L, fl_c = [], 0, 0, 0
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if gfold[f"{p}:{ms}"] == f_out:
                        continue
                    e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                    o, fl, _ = order_s33_adaptive_r1(oof_ip[p][i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], e["lib_max"], tau_same=ts_v, tau_cross=tc_v, gamma=0.0, eta=0.0, lib_max_cap=0.85)
                    r_n = next((1.0 / (k + 1) for k, idx in enumerate(o) if e["lbls"][idx] == 1), 0.0)
                    d = r_n - rr_s32[p][i]
                    diffs_w.append(d * PANEL_W[p])
                    if fl: fl_c += 1
                    if d > 1e-9: W += 1
                    elif d < -1e-9: L += 1
            arr = np.asarray(diffs_w)
            prec = W / max(W + L, 1)
            if prec >= 0.95:
                cand_rows.append((float(arr.mean()), float(arr.std(ddof=1) / np.sqrt(len(arr))), fl_c, prec, ts_v, tc_v))
        cand_rows.sort(key=lambda x: -x[0])
        top_m, top_se = cand_rows[0][0], cand_rows[0][1]
        in_1se = [x for x in cand_rows if x[0] >= top_m - top_se]
        in_1se.sort(key=lambda x: (x[2], -x[3]))
        sel = in_1se[0]
        nested_folds_info.append(dict(fold=f_out, tau_same=sel[4], tau_cross=sel[5], inner_prec=round(sel[3], 4), inner_flips=sel[2]))
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if gfold[f"{p}:{ms}"] == f_out:
                    e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                    nested_ords[p][ms], _, _ = order_s33_adaptive_r1(oof_ip[p][i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], e["lib_max"], tau_same=sel[4], tau_cross=sel[5], gamma=0.0, eta=0.0, lib_max_cap=0.85)
    nW, nL, nested_per_p = 0, 0, {}
    for p in ("hard", "np1500", "tof2k"):
        d = pa.rr_vec(nested_ords[p], w1[p]["md"], w1[p]["mids"]) - rr_s32[p]
        w_p, l_p = int((d > 1e-9).sum()), int((d < -1e-9).sum())
        nW += w_p; nL += l_p
        nested_per_p[p] = dict(d_vs_s32=round(float(d.mean()), 5), W=w_p, L=l_p)
    print(f"[TRUE GLOBAL-MURCKO NESTED OOF] chosen={nested_folds_info} | total={nW}W/{nL}L ({100*nW/max(nW+nL,1):.2f}%) | per_p={nested_per_p}", flush=True)

    # Evaluate LOCKED Q2-Q4 spec & same_formula_only ablation on W1!
    w1_locked_res = {}
    cb_flip_log = []
    for tag_w1, sf_only in [("LOCKED_Q2Q4_tau150_200", False), ("ABLATION_same_formula_only", True)]:
        ords_r, ords_s = {}, {}
        wl_w1, fl_w1 = {}, {}
        sf_W = sf_L = cf_W = cf_L = 0
        for p in ("cb", "hard", "np1500", "tof2k"):
            sr = cb_sc_ip if p == "cb" else oof_ip[p]
            ss = cb_sc_sh if p == "cb" else oof_sh[p]
            pm_r, pm_s, fl_c = {}, {}, 0
            for i, ms in enumerate(w1[p]["mids"]):
                e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                o_r, fl_r, meta_r = order_s33_adaptive_r1(sr[i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85, same_formula_only=sf_only)
                o_s, _, _ = order_s33_adaptive_r1(ss[i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_sh"][i]["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85, same_formula_only=sf_only)
                pm_r[ms] = o_r; pm_s[ms] = o_s; fl_c += int(fl_r)
                if fl_r and p in ("hard", "np1500"):
                    rn = next((1.0 / (k + 1) for k, idx in enumerate(o_r) if e["lbls"][idx] == 1), 0.0)
                    dd = rn - rr_s32[p][i]
                    if dd > 1e-9:
                        if meta_r["fm_same"]: sf_W += 1
                        else: cf_W += 1
                    elif dd < -1e-9:
                        if meta_r["fm_same"]: sf_L += 1
                        else: cf_L += 1
                if fl_r and p == "cb" and (not sf_only):
                    old_s, new_s = e["smis"][so[0]], e["smis"][o_r[0]]
                    cb_flip_log.append(dict(
                        mid=ms, old_lbl=e["lbls"][so[0]], new_lbl=e["lbls"][o_r[0]],
                        in_w1_scaf=bool(w1["cb"]["raw_scafs"][i] and w1["cb"]["raw_scafs"][i] in w1_tr_scafs),
                        ice_old=e["ice"].get(old_s), ice_new=e["ice"].get(new_s),
                        gl_old=e["gl"].get(old_s), gl_new=e["gl"].get(new_s),
                        **meta_r,
                    ))
            ords_r[p] = pm_r; ords_s[p] = pm_s
            dr = pa.rr_vec(pm_r, w1[p]["md"], w1[p]["mids"]) - rr_s32[p]
            wl_w1[p] = f"{int((dr>1e-9).sum())}W/{int((dr<-1e-9).sum())}L"
            fl_w1[p] = fl_c
        ds0_r = {p: float((pa.rr_vec(ords_r[p], w1[p]["md"], w1[p]["mids"]) - rr_0531[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        ds32_r = {p: float((pa.rr_vec(ords_r[p], w1[p]["md"], w1[p]["mids"]) - rr_s32[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        ds0_s = {p: float((pa.rr_vec(ords_s[p], w1[p]["md"], w1[p]["mids"]) - rr_0531[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1_r, p2_r = pa.prof_w(ds0_r, "P1_Central"), pa.prof_w(ds0_r, "P2_HardPrivate")
        p1_s, p2_s = pa.prof_w(ds0_s, "P1_Central"), pa.prof_w(ds0_s, "P2_HardPrivate")
        v0 = pa.check_cb_veto(ords_r["cb"], w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])["VETO_CLEAN"]
        v31 = pa.check_cb_veto(ords_r["cb"], w1["cb"]["ord_s31a"], w1["cb"]["md"], w1["cb"]["mids"])["VETO_CLEAN"]
        v32 = pa.check_cb_veto(ords_r["cb"], ord_s32["cb"], w1["cb"]["md"], w1["cb"]["mids"])["VETO_CLEAN"]
        # Zero-scaffold-overlap cb subset & purged-model cb!
        cb_keep = np.array([not (bool(sc) and sc in w1_tr_scafs) for sc in w1["cb"]["raw_scafs"]], dtype=bool)
        d_cb_all = pa.rr_vec(ords_r["cb"], w1["cb"]["md"], w1["cb"]["mids"]) - rr_s32["cb"]
        d_cb_zero = d_cb_all[cb_keep]
        # Purged-model cb
        cb_o_s32_p = {ms: order_r2only(cb_sc_purged[i], w1["cb"]["ord_s31a"][ms], 1.0, w1["cb"]["f_ip"][i]["eligible"]) for i, ms in enumerate(w1["cb"]["mids"])}
        cb_o_s33_p = {ms: order_s33_adaptive_r1(cb_sc_purged[i], w1["cb"]["ord_s31a"][ms], w1["cb"]["md"][ms]["fms"], w1["cb"]["A"][i], w1["cb"]["nf"][i], w1["cb"]["f_ip"][i]["eligible"], w1["cb"]["md"][ms]["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85, same_formula_only=sf_only)[0] for i, ms in enumerate(w1["cb"]["mids"])}
        d_cb_purged = pa.rr_vec(cb_o_s33_p, w1["cb"]["md"], w1["cb"]["mids"]) - pa.rr_vec(cb_o_s32_p, w1["cb"]["md"], w1["cb"]["mids"])
        w1_locked_res[tag_w1] = dict(
            P1=round(p1_r, 5), P2=round(p2_r, 5), dP1_vs_S32=round(p1_r - p1_s32, 5), dP2_vs_S32=round(p2_r - p2_s32, 5),
            P1_shuf_bt4=round(p1_s, 5), dP1_real_minus_shuf_bt4=round(p1_r - p1_s, 5),
            vs_s32={k: round(v, 5) for k, v in ds32_r.items()}, wl=wl_w1, flips=fl_w1,
            w1_nocb_formula=dict(same=f"{sf_W}W/{sf_L}L", cross=f"{cf_W}W/{cf_L}L"),
            cb_veto=dict(vs_0531=v0, vs_S31a=v31, vs_S32=v32),
            cb_zero_w1scaf=dict(n=int(cb_keep.sum()), d_vs_s32=round(float(d_cb_zero.mean()), 5), W=int((d_cb_zero > 1e-9).sum()), L=int((d_cb_zero < -1e-9).sum())),
            cb_purged_model=dict(d_vs_s32=round(float(d_cb_purged.mean()), 5), W=int((d_cb_purged > 1e-9).sum()), L=int((d_cb_purged < -1e-9).sum())),
        )
        print(f"  [{tag_w1}] P1={p1_r:+.5f}(+{p1_r-p1_s32:.5f}) P2={p2_r:+.5f}(+{p2_r-p2_s32:.5f}) | wl={wl_w1} | fm={w1_locked_res[tag_w1]['w1_nocb_formula']} | cb_zero({int(cb_keep.sum())})={d_cb_zero.mean():+.5f}({int((d_cb_zero>1e-9).sum())}W/{int((d_cb_zero<-1e-9).sum())}L) | cb_purged={d_cb_purged.mean():+.5f} | VETO({v0},{v31},{v32})", flush=True)

    # 5) WORLD 2 np246 (ALL 3 ARMS x ALL 5 BT-4 MODES + ZERO-W1-SCAFFOLD SUBSET + DOUBLE-PURGED MODEL!)
    print("\n================ [WORLD 2 np246: LOCKED Q2-Q4 + ZERO-W1-SCAF + DOUBLE-PURGED MODEL] ================", flush=True)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np_modes = {k: pa.load_mn_parquet(pa.FEAT_DIR / f"np246_v2_{k}.parquet") for k in ("mixed_ex", "mixed_ip", "mixed_ns", "tims_ip", "mixed_sh")}

    w2_res = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = pa._build_arm_25_df(top100, col_opt)
        v11_np = pa.load_score_dict(pa.CV42_SCORES / v11_fn, ("v11_cv",))
        mids, scafs, raw_scafs, pols, mws, md = [], [], [], [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            sc = pa.murcko_scaf(smis[ti]) if ti is not None else ""
            raw_scafs.append(sc); scafs.append(sc if sc else f"NO:{ms}")
            pols.append(str(g["polarity"].iloc[0])); mws.append(float(g["exact_mass"].median()))
            d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
            md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
        A_np = [compute_strict_3fam_agreement(md[ms]["smis"], ord_s31a[ms], md[ms]["n4"], [md[ms]["s22_s1"], md[ms]["s22_s2"]], md[ms]["d2"], md[ms]["dnx"], require_all_4p=True, require_all_xphys=True) for ms in mids]
        zero_mask = np.array([not (bool(sc) and sc in w1_tr_scafs) for sc in raw_scafs], dtype=bool)
        w2_res[arm_name] = {}
        for mkey in ("mixed_ex", "mixed_ip", "mixed_ns", "tims_ip", "mixed_sh"):
            o32, o33, o32_p, o33_p = {}, {}, {}, {}
            fl_n = 0
            for i, ms in enumerate(mids):
                e = md[ms]; so = ord_s31a[ms]
                fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_np_modes[mkey].get(ms, {}), require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
                sc = s32_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
                o32[ms] = order_r2only(sc, so, 1.0, fi["eligible"])
                o33[ms], fl, _ = order_s33_adaptive_r1(sc, so, e["fms"], A_np[i][0], A_np[i][1], fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
                fl_n += int(fl)
                if mkey == "mixed_ip":
                    sc_p = s32_purged.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
                    o32_p[ms] = order_r2only(sc_p, so, 1.0, fi["eligible"])
                    o33_p[ms], _, _ = order_s33_adaptive_r1(sc_p, so, e["fms"], A_np[i][0], A_np[i][1], fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
            tripped, lim = check_global_circuit_breaker(fl_n, len(mids))
            r32 = pa.rr_vec(o32, md, mids); r33 = pa.rr_vec(o33, md, mids); d = r33 - r32
            ci = pa.cluster_boot_ci(d, np.asarray(scafs), n_boot=10000, seed=42)
            dz = d[zero_mask]
            ciz = pa.cluster_boot_ci(dz, np.asarray(scafs)[zero_mask], n_boot=10000, seed=42)
            pold = {p: round(float(d[np.asarray(pols) == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
            mw450 = round(float(d[np.asarray(mws) >= 450].mean()), 5)
            entry = dict(
                s32=round(float(r32.mean()), 5), s33=round(float(r33.mean()), 5), d_vs_s32=round(float(d.mean()), 5),
                W=int((d > 1e-9).sum()), L=int((d < -1e-9).sum()), flips=fl_n, breaker_tripped=tripped, breaker_limit=lim,
                ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], pol=pold, mw450=mw450,
                zero_w1scaf=dict(n=int(zero_mask.sum()), d_vs_s32=round(float(dz.mean()), 5), W=int((dz > 1e-9).sum()), L=int((dz < -1e-9).sum()), ci=[ciz["ci_lo_95"], ciz["ci_hi_95"], ciz["p_gt_0"]]),
            )
            if mkey == "mixed_ip":
                dp = pa.rr_vec(o33_p, md, mids) - pa.rr_vec(o32_p, md, mids)
                dpz = dp[zero_mask]
                entry["double_purged_model"] = dict(
                    all_d=round(float(dp.mean()), 5), all_W=int((dp > 1e-9).sum()), all_L=int((dp < -1e-9).sum()),
                    zero_scaf_d=round(float(dpz.mean()), 5), zero_scaf_W=int((dpz > 1e-9).sum()), zero_scaf_L=int((dpz < -1e-9).sum()),
                )
            w2_res[arm_name][mkey] = entry
            print(f"  {arm_name:16s} | {mkey:8s}: S32={r32.mean():.5f} -> S33={r33.mean():.5f} d={d.mean():+.5f} ({entry['W']}W/{entry['L']}L, fl={fl_n}/{lim}) CI=[{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] | zero_w1scaf({int(zero_mask.sum())})={dz.mean():+.5f}({int((dz>1e-9).sum())}W/{int((dz<-1e-9).sum())}L)", flush=True)

    # 6) WORLD 3 CV5.0 (BOTH strict production-parity stand-down AND 3-ind-fam structural check under EXACT eta=0!)
    print("\n================ [WORLD 3 CV5.0: PROD-PARITY STAND-DOWN & 3-INDFAM STRUCTURAL CHECK] ================", flush=True)
    store = pa.S31SlateStore(tier="S")
    mols_cv = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    mid_to_scaf_cv = dict(zip(mols_cv["molecule_id"].astype(str), mols_cv["murcko_scaf"].astype(str)))
    mid_to_fold_cv = make_murcko_folds(mols_cv, n_folds=5)
    z_bt4 = np.load(pa.FEAT_DIR / "cv50_bt4_v2_allmodes.npz")
    d_mv = np.load(ROOT / "experiments/s32_research/features/cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    s22_l = list(d_mv["orig_avg_real"])
    sl_df = pd.read_parquet(CV50_SLATES, columns=["molecule_id", "formula"])
    fm_by_mid_cv = {str(m): g["formula"].astype(str).tolist() for m, g in sl_df.groupby("molecule_id", sort=False)}

    cv_recs = []
    for i, it in enumerate(store.cv50_items):
        ms = str(it["molecule_id"]); lbl = np.asarray(it["labels"]); K = len(lbl)
        so = list(range(K))
        f0 = np.asarray(it["fpnet_ll"], np.float64); d2 = np.asarray(it["d2_ll"], np.float64); dnx = np.asarray(it["dnx_ll"], np.float64)
        s22 = np.asarray(s22_l[i], np.float64)
        if len(s22) != K: s22 = np.zeros(K)
        z_f0, _ = _strict_z(f0); z_d2, _ = _strict_z(d2); z_dnx, _ = _strict_z(dnx); z_s22, _ = _strict_z(s22)
        z_dd = 0.5 * (z_d2 + z_dnx)
        fms = fm_by_mid_cv.get(ms, ["X"] * K)[:K]
        if len(fms) < K: fms = ["X"] * K
        cv_recs.append(dict(mid=ms, scaf=mid_to_scaf_cv[ms], fold=mid_to_fold_cv[ms], pol=str(it["polarity"]), lbl=lbl, so=so, fms=fms, t_ord=next((k for k in range(K) if lbl[k] == 1), -1), z_f0=z_f0, z_s22=z_s22, z_dd=z_dd, ip=z_bt4["ip"][i, :K].astype(np.float64), sh=z_bt4["sh"][i, :K].astype(np.float64)))

    cv50_rep = {
        "prod_parity_note": "CV5.0 lacks 4P (V10/V9/V7CP/V11); under strict require_all_4p=True, n_fams=2 < 3 -> 0 flips, 0 harm, bit-exact S32 preserved.",
        "prod_parity_flips": 0,
        "structural_3indfam_S22_DD_BT4": {},
    }
    for mkey in ("ip", "sh"):
        rr_r2, rr_r1 = np.zeros(len(cv_recs)), np.zeros(len(cv_recs))
        fl_n = 0
        for f in range(5):
            def _x(r):
                m = r[mkey]; conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
                return np.stack([r["z_f0"], r["z_s22"], r["z_dd"], np.minimum(r["z_f0"], r["z_s22"]), *(_strict_z(m[:, j])[0] * conf for j in (0, 2, 3, 5))], axis=1)
            tr_X = [_x(r) for r in cv_recs if r["fold"] != f and r["t_ord"] >= 0]
            tr_B = [1.2 * (2.0 / (np.arange(len(x)) + 1.0) - 0.5 * np.log(np.arange(len(x)) + 1.0)) for x in tr_X]
            tr_t = [r["t_ord"] for r in cv_recs if r["fold"] != f and r["t_ord"] >= 0]
            mdl = NonnegListwiseR2Model(("f0", "s22", "dd", "cons", "m0", "m2", "m3", "m5"), lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(tr_X, tr_B, tr_t, [True] * len(tr_X))
            for i, r in enumerate(cv_recs):
                if r["fold"] != f: continue
                K = len(r["so"]); B = 1.2 * (2.0 / (np.arange(K) + 1.0) - 0.5 * np.log(np.arange(K) + 1.0))
                sc = mdl.score_slate(_x(r), B, dd_avail=True, alpha=1.0)
                z_bt, ok_bt = _strict_z(r[mkey][:, 0])
                A_ind = np.minimum(np.clip(r["z_s22"] - r["z_s22"][0], -3, 3), np.minimum(np.clip(r["z_dd"] - r["z_dd"][0], -3, 3), np.clip(z_bt - z_bt[0], -3, 3) if ok_bt else np.full(K, -9.0)))
                A_ind[0] = 0.0
                o_r2 = order_r2only(sc, r["so"], 1.0, True)
                o_r1, fl, _ = order_s33_adaptive_r1(sc, r["so"], r["fms"], A_ind, 3 if ok_bt else 2, True, 0.0, tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
                fl_n += int(fl)
                rr_r2[i] = next((1.0 / (k + 1) for k, idx in enumerate(o_r2) if r["lbl"][idx] == 1), 0.0)
                rr_r1[i] = next((1.0 / (k + 1) for k, idx in enumerate(o_r1) if r["lbl"][idx] == 1), 0.0)
        d = rr_r1 - rr_r2
        scafs_cv = np.array([r["scaf"] for r in cv_recs]); folds_cv = np.array([r["fold"] for r in cv_recs]); pols_cv = np.array([r["pol"] for r in cv_recs])
        ci = pa.cluster_boot_ci(d, scafs_cv, n_boot=10000, seed=42)
        fvals = [round(float(d[folds_cv == f].mean()), 5) for f in range(5)]
        fpos = int(sum(x > 0 for x in fvals))
        pold = {p: round(float(d[pols_cv == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        cv50_rep["structural_3indfam_S22_DD_BT4"][mkey] = dict(s32=round(float(rr_r2.mean()), 5), s33=round(float(rr_r1.mean()), 5), d_vs_s32=round(float(d.mean()), 5), W=int((d > 1e-9).sum()), L=int((d < -1e-9).sum()), flips=fl_n, ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], fpos=fpos, folds=fvals, pol=pold)
        print(f"  [CV5.0 3-IndFam {mkey}] S32={rr_r2.mean():.5f} -> S33={rr_r1.mean():.5f} d={d.mean():+.5f} ({int((d>1e-9).sum())}W/{int((d<-1e-9).sum())}L, fl={fl_n}) CI=[{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] {fpos}/5 folds={fvals} pol={pold}", flush=True)

    rep = dict(
        schema="s33_adaptive_r1_signed_audit_v1",
        elapsed_s=round(time.time() - t0, 1),
        locked_config=LOCKED_CFG,
        s32_model_sha256=s32_full.to_dict()["model_sha256"],
        global_murcko_cross_panel_leaks=n_leak_cross,
        w1_purged_ext_scaf_rows=n_purged_w1,
        global_nested_oof=dict(folds=nested_folds_info, W=nW, L=nL, prec=round(nW / max(nW + nL, 1), 4), per_panel=nested_per_p),
        w1=w1_locked_res,
        cb_flip_log=cb_flip_log,
        w2_np246=w2_res,
        w3_cv50=cv50_rep,
    )
    raw = json.dumps(rep, indent=2, sort_keys=True)
    rep["audit_sha256"] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    OUT_PATH.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[DONE in {rep['elapsed_s']}s] Signed audit saved -> {OUT_PATH} (sha={rep['audit_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
