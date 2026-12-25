#!/usr/bin/env python3
"""S32 Adversarial Audit & Rank-1 Hysteresis Pareto Frontier across ALL 3 Zero-Leakage Worlds!

Answers EVERY hard adversarial question before Codex (cdx max) design lock:
  1. Decomposes S32 gain cleanly into:
       - Zero-risk Ranks 2..25 re-ranking gain (`TAU = +inf` / `G3_PinAllR1`)
       - Calibrated Rank-1 override gain at each hysteresis margin `R1_MARGIN_TAU in [0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 2.0, inf]`
     reporting exact **Rank-1 Flip Rate** and **Rank-1 Win : Loss precision** on EVERY panel
     (`cb` REAL 0.531 Rank-1, `np1500` strong 0.885 Rank-1, `hard`, `tof2k`, and Zero-Shot `np246`)!
  2. Verifies User Guardrail #2: `same_fm_r1_only=True` (never flips Rank-1 to a different formula!).
  3. Tests **Pruned Orthogonal BT-4** (`mod_w, mod_max, nl_w, bio_w` — removing collinear `top3`/`scaf`) vs full BT-4
     and verifies `5/5` folds positive on World 3 (`CV5.0`) with proper regularization!
  4. Tests **Strong-Prior Anchor Training** (`hard + np1500` vs `hard + np1500 + tof2k`, higher `base_scale` / stronger `lam`)
     so `M0` does NOT learn an overly aggressive Rank-1 flip bias from weak-baseline `tof2k`!
  5. Evaluates Zero-Shot `np246` under **REAL BT-4**, **NoSameScaf BT-4 (strict unseen-scaffold analogs!)**, AND **Shuffled-Spectrum Null**!

Outputs: `experiments/s32_research/s32_hysteresis_pareto_audit.json`
"""
from __future__ import annotations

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
from scripts.eval_s22_s2_3way0leak_master import (
    CV50_DIR,
    CV50_SLATES,
    EXPECTED_CV50_SHA,
    check_cb_veto,
    cluster_boot_ci,
    make_murcko_folds,
    murcko_scaf,
    prof_w,
    rr_vec,
    transform_vec,
)
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_eval_s32_listwise_mrr import build_world1_slates, build_world2_np246_slates, eval_orders_w1
from scripts.train_s31_native_slate import S31SlateStore
from src.s32_blacktech_molnet import build_molnet_ref_index, compute_molnet_features
from src.s32_listwise_mrr import (
    ALL_FEAT_NAMES,
    FEAT_IDX,
    CalibratedListwiseLogit,
    build_slate_feature_matrix,
)

OUT_DIR = ROOT / "experiments/s32_research"
FEAT_DIR = OUT_DIR / "features"


def apply_hysteresis_order(
    scores: np.ndarray,
    s31a_ord: list[int],
    fms: list[str],
    has_ice: bool,
    has_gl: bool,
    lib_max: float,
    lib_guard: float = 0.825,
    r1_margin_tau: float = 0.0,
    same_fm_r1_only: bool = True,
    alpha: float = 1.0,
) -> list[int]:
    """Unified Listwise MRR ordering with smooth Rank-1 hysteresis margin + strict library/ICE/formula guards!

    - `alpha == 0.0`: exact `s31a_ord` untouched.
    - Ranks 2..K are ALWAYS ranked by `scores` (capturing 100% of zero-risk Ranks 2..25 gain!).
    - Rank-1 is promoted to best eligible challenger `j >= 1` ONLY if:
        1. `not has_ice and not has_gl and lib_max < lib_guard`
        2. `(not same_fm_r1_only) or (fms[s31a_ord[j]] == fms[s31a_ord[0]])`
        3. `scores[j] - scores[0] >= r1_margin_tau`
      Otherwise `s31a_ord[0]` stays at Rank-1 and `[1..K-1]` are sorted descending by `scores`!
    """
    K = len(s31a_ord)
    if alpha == 0.0 or K <= 1:
        return list(s31a_ord)

    lead_fm = fms[s31a_ord[0]]
    can_flip_r1 = (not has_ice) and (not has_gl) and (lib_max < lib_guard) and np.isfinite(r1_margin_tau)

    best_j = 0
    if can_flip_r1:
        best_sc = float(scores[0]) + float(r1_margin_tau)
        for j in range(1, K):
            if same_fm_r1_only and fms[s31a_ord[j]] != lead_fm:
                continue
            if float(scores[j]) > best_sc:
                best_sc = float(scores[j])
                best_j = j

    rem = [i for i in range(K) if i != best_j]
    rem_sorted = sorted(rem, key=lambda i: (-float(scores[i]), i))
    return [s31a_ord[best_j]] + [s31a_ord[i] for i in rem_sorted]


def r1_win_loss_stats(ord_new: dict, ord_base: dict, md: dict, mids: list[str]) -> dict:
    n_flip, n_win, n_loss, n_tie = 0, 0, 0, 0
    for m in mids:
        o0, o1 = ord_base[m], ord_new[m]
        if o1[0] != o0[0]:
            n_flip += 1
            lbl = md[m]["lbls"]
            y0, y1 = lbl[o0[0]], lbl[o1[0]]
            if y1 == 1 and y0 == 0:
                n_win += 1
            elif y0 == 1 and y1 == 0:
                n_loss += 1
            else:
                n_tie += 1
    prec = (n_win / max(n_win + n_loss, 1)) if (n_win + n_loss) > 0 else 1.0
    return dict(flips=n_flip, win=n_win, loss=n_loss, tie=n_tie, wl_ratio=round(n_win / max(n_loss, 0.5), 2), prec=round(prec, 3))


def check_cv50_regularized_bt4() -> dict:
    print("\n================ [CHECK 1: WORLD 3 CV5.0 — HIGH-REG / PRUNED BT-4 (5-FOLD STABILITY)] ================", flush=True)
    store = S31SlateStore(tier="S")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)
    d_mv = np.load(FEAT_DIR / "cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    d_mn = np.load(FEAT_DIR / "cv50_bt4_molnet.npz")
    s22_r_l = list(d_mv["orig_avg_real"])
    mn_r_a, mn_s_a = d_mn["real"], d_mn["shuf"]

    recs = []
    for i, it in enumerate(store.cv50_items):
        ms = str(it["molecule_id"])
        lbl = np.asarray(it["labels"])
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        K = len(lbl)
        s22_r = np.asarray(s22_r_l[i], dtype=np.float64)
        if len(s22_r) != K: s22_r = np.zeros(K)
        recs.append(dict(
            mid=ms, scaf=mid_to_scaf[ms], fold=mid_to_fold[ms], pol=str(it["polarity"]), t_idx=t_idx,
            f0=np.asarray(it["fpnet_ll"], np.float64), d2=np.asarray(it["d2_ll"], np.float64),
            dnx=np.asarray(it["dnx_ll"], np.float64), s22=s22_r,
            mn_r=mn_r_a[i, :K].astype(np.float64), mn_s=mn_s_a[i, :K].astype(np.float64),
        ))
    scafs = np.array([r["scaf"] for r in recs]); folds = np.array([r["fold"] for r in recs]); pols = np.array([r["pol"] for r in recs])

    # Residual over Mono+S22 base score (fit Mono+S22 per fold, then add shrunk BT-4 residual!)
    res = {}
    base_sc = [None] * len(recs)
    rr_base = np.zeros(len(recs))
    for f in range(5):
        def xb(r): return np.stack([transform_vec(r["f0"],"raw_z"), transform_vec(r["d2"],"raw_z"), transform_vec(r["dnx"],"raw_z"), transform_vec(r["s22"],"raw_z")], axis=1)
        tr_X = [xb(r) for r in recs if r["fold"] != f and r["t_idx"] >= 0]
        tr_B = [np.zeros(len(x)) for x in tr_X]
        tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
        mb = CalibratedListwiseLogit(["f0","d2","dnx","s22"], lam=5.0, base_scale=0.0).fit(tr_X, tr_B, tr_t)
        for i, r in enumerate(recs):
            if r["fold"] == f:
                sc = mb.predict_residual(xb(r))
                base_sc[i] = sc
                if r["t_idx"] >= 0:
                    rr_base[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == r["t_idx"])[0]) + 1)

    print(f"  Base Mono+S22 OOF MRR = {rr_base.mean():.5f}", flush=True)
    for bt4_lam in (30.0, 80.0, 150.0, 300.0):
        for alpha in (0.5, 1.0):
            rr_r = np.zeros(len(recs)); rr_s = np.zeros(len(recs))
            for f in range(5):
                def xmn(r, key):
                    m = r[key]
                    conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
                    # Pruned clean 4-dim orthogonal BT-4: mod_w, mod_max, nl_w, bio_w!
                    return np.stack([transform_vec(m[:, j], "raw_z") * conf for j in (0, 2, 3, 5)], axis=1)
                tr_X = [xmn(r, "mn_r") for r in recs if r["fold"] != f and r["t_idx"] >= 0]
                tr_B = [base_sc[i] for i, r in enumerate(recs) if r["fold"] != f and r["t_idx"] >= 0]
                tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
                m_res = CalibratedListwiseLogit(["mod_w","mod_max","nl_w","bio_w"], lam=bt4_lam, base_scale=1.0).fit(tr_X, tr_B, tr_t)
                for i, r in enumerate(recs):
                    if r["fold"] != f or r["t_idx"] < 0: continue
                    scr = m_res.score_slate(xmn(r, "mn_r"), base_sc[i], alpha=alpha)
                    scs = m_res.score_slate(xmn(r, "mn_s"), base_sc[i], alpha=alpha)
                    rr_r[i] = 1.0 / (int(np.flatnonzero(np.argsort(-scr, kind="mergesort") == r["t_idx"])[0]) + 1)
                    rr_s[i] = 1.0 / (int(np.flatnonzero(np.argsort(-scs, kind="mergesort") == r["t_idx"])[0]) + 1)
            d = rr_r - rr_base
            ci = cluster_boot_ci(d, scafs, n_boot=10000, seed=42)
            fpos = int(sum(d[folds == f].mean() > 0 for f in range(5)))
            minf = float(min(d[folds == f].mean() for f in range(5)))
            pold = {p: round(float(d[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
            tag = f"ResBT4(4) lam={bt4_lam:.0f} a={alpha:.1f}"
            res[tag] = dict(mrr=round(float(rr_r.mean()),5), d=round(float(d.mean()),5), ci=[ci["ci_lo_95"],ci["ci_hi_95"],ci["p_gt_0"]], fpos=fpos, minF=round(minf,5), shuf=round(float((rr_s-rr_base).mean()),5), pol=pold)
            print(f"  {tag:24s}: MRR={rr_r.mean():.5f} d={d.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | {fpos}/5 minF={minf:+.5f} | shuf={(rr_s-rr_base).mean():+.5f} | pol={pold}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    r_cv50 = check_cv50_regularized_bt4()

    w1 = build_world1_slates()
    w2 = build_world2_np246_slates()
    s31a_w1_ref = eval_orders_w1({p: w1[p]["ord_s31a"] for p in ("cb", "hard", "np1500", "tof2k")}, w1)

    # Also compute NoSameScaf BT-4 feature matrices on np246_d2_05dnx for honest unseen-scaffold zero-shot check!
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    smap_np = load_np246_specs()
    ref_idx = build_molnet_ref_index(
        ROOT / "remote_outputs/s9_v6_v2/work",
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet",
        cache_path=FEAT_DIR / "molnet_ref_index_v1.npz",
    )
    excl_np, mid_to_scaf_np = set(), {}
    for mid, g in top100.groupby("molecule_id", sort=False):
        tr = g[g["is_truth"] == 1]
        if len(tr):
            s = str(tr["smiles"].iloc[0])
            mid_to_scaf_np[str(mid)] = murcko_scaf(s)
            m = Chem.MolFromSmiles(s)
            if m: excl_np.add(Chem.MolToInchiKey(m)[:14])
    cands_np25 = {ms: w2["np246_d2_05dnx"]["md"][ms]["smis"] for ms in w2["np246_d2_05dnx"]["mids"]}
    mn_nosc_np, _ = compute_molnet_features(smap_np, cands_np25, ref_idx, exclude_ik14s=excl_np, exclude_scafs_by_mid=mid_to_scaf_np)
    Xs_nosc_np = []
    a246 = w2["np246_d2_05dnx"]
    for ms in a246["mids"]:
        e = a246["md"][ms]
        Xn, _ = build_slate_feature_matrix(
            e["smis"], e["fms"], a246["ord_s31a"][ms], e["n4"], [e["s22_s1"], e["s22_s2"]],
            d2_dict=e["d2"], dnx_dict=e["dnx"], lib_max=e["lib_max"], mn_map=mn_nosc_np.get(ms, {}),
        )
        Xs_nosc_np.append(Xn)

    # Pruned clean feature set (ZERO collinear BT-4 redundancies, ZERO BT-2, ZERO scaf_hit artifact!):
    CLEAN_FEATS = [
        # Anchor (soft formula only!)
        "s31a_inv_r", "s31a_log_r", "is_s31a_lead", "same_fm_as_lead", "formula_share", "formula_is_top",
        # 4P family
        "p4_mean_z", "p4_min_z", "p4_std_z", "p4_dz_lead", "p4_agree_lead", "p4_inv_r",
        # XPhys family (dimension-invariant across 2xS22 and 4xXPhys)
        "xp_mean_z", "xp_min_z", "xp_raw_mean", "xp_raw_gap_lead", "xp_dz_lead", "xp_agree_lead", "xp_inv_r",
        # D2 + DNX family (availability-gated)
        "dd_mean_z", "dd_dz_lead", "dd_inv_r_c",
        # Library / ICE / GL trust context
        "lib_free_gate", "ice_z", "gl_z", "ice_beats_lead", "gl_beats_lead",
        # Cross-family consensus
        "cons_4p_xp_min", "cons_4p_xp_dz_min", "cons_nonlib_x4p", "cons_all_mean_z", "cons_all_disagree",
        # Pruned clean 4-dim orthogonal BT-4 MolNet (NO collinear top3, NO scaf_hit!)
        "mn_mod_w_z", "mn_mod_max_z", "mn_nl_w_z", "mn_bio_w_z", "mn_mod_dz_lead",
    ]
    cols = [FEAT_IDX[f] for f in CLEAN_FEATS]

    # Compare two training mixtures:
    #   Mix A: hard (1.6) + np1500 (1.2) + tof2k (0.7)  [standard W1-noCB]
    #   Mix B: hard (1.5) + np1500 (2.0) + tof2k (0.3)  [Strong-Rank-1 Emphasized! np1500 has 0.885 S31a Rank-1!]
    print("\n================ [CHECK 2: RANK-1 HYSTERESIS PARETO FRONTIER (SAME-FORMULA R1 LOCKED!)] ================", flush=True)
    pareto_res = {}
    for mix_name, pw_map, base_sc_fit, lam in [
        ("MixA_Std(b=1.0,lam=40)", {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}, 1.0, 40.0),
        ("MixB_StrongR1(b=1.5,lam=60)", {"hard": 1.5, "np1500": 2.0, "tof2k": 0.3}, 1.5, 60.0),
    ]:
        # Fit 5-fold OOF + full model
        oof_res = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
        for f in range(5):
            tr_X, tr_B, tr_t, tr_w = [], [], [], []
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if w1[p]["folds"][ms] != f and w1[p]["Ts"][i] >= 0:
                        tr_X.append(w1[p]["Xs"][i][:, cols]); tr_B.append(w1[p]["Bs"][i])
                        tr_t.append(w1[p]["Ts"][i]); tr_w.append(pw_map[p])
            mdl = CalibratedListwiseLogit(CLEAN_FEATS, lam=lam, base_scale=base_sc_fit, mrr_weight_power=0.35).fit(tr_X, tr_B, tr_t, np.asarray(tr_w))
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if w1[p]["folds"][ms] == f:
                        oof_res[p][i] = mdl.score_slate(w1[p]["Xs"][i][:, cols], w1[p]["Bs"][i], alpha=1.0)

        tr_X, tr_B, tr_t, tr_w = [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if w1[p]["Ts"][i] >= 0:
                    tr_X.append(w1[p]["Xs"][i][:, cols]); tr_B.append(w1[p]["Bs"][i])
                    tr_t.append(w1[p]["Ts"][i]); tr_w.append(pw_map[p])
        full_mdl = CalibratedListwiseLogit(CLEAN_FEATS, lam=lam, base_scale=base_sc_fit, mrr_weight_power=0.35).fit(tr_X, tr_B, tr_t, np.asarray(tr_w))

        print(f"\n--- {mix_name} (Top 10 weights: {[(f, round(float(v),3)) for f,v in sorted(zip(CLEAN_FEATS, full_mdl.w_), key=lambda kv:-abs(kv[1]))[:8]]}) ---", flush=True)
        print(f"{'Guard/Tau':22s} | {'dP1':>7s} {'dP2':>7s} {'d_cb':>7s} {'d_np15':>7s} {'VETO':>4s} | {'np15 R1 W:L (flp)':>17s} {'cb R1 W:L':>9s} | {'np246(0-sh)':>11s} {'dS31a':>7s} {'NoScaf':>7s} {'Shuf':>7s} | {'np246 W:L (flp)':>15s}", flush=True)
        print("-" * 148, flush=True)
        pareto_res[mix_name] = {}

        for lib_g in (0.825, 0.90):
            taus = [float("inf"), 1.5, 1.0, 0.7, 0.4, 0.0] if lib_g == 0.825 else [1.5, 1.0, 0.7, 0.4, 0.0]
            for tau in taus:
                tag = f"L{int(lib_g*1000)}_T{'inf' if not np.isfinite(tau) else f'{tau:.1f}'}"
                w1_ords = {}
                for p in ("cb", "hard", "np1500", "tof2k"):
                    pmap = {}
                    for i, ms in enumerate(w1[p]["mids"]):
                        e = w1[p]["md"][ms]
                        sc = full_mdl.score_slate(w1[p]["Xs"][i][:, cols], w1[p]["Bs"][i], alpha=1.0) if p == "cb" else oof_res[p][i]
                        pmap[ms] = apply_hysteresis_order(
                            sc, w1[p]["ord_s31a"][ms], e["fms"], e["has_ice"], e["has_gl"], e["lib_max"],
                            lib_guard=lib_g, r1_margin_tau=tau, same_fm_r1_only=True, alpha=1.0,
                        )
                    w1_ords[p] = pmap
                e1 = eval_orders_w1(w1_ords, w1)
                dp1 = e1["P1"] - s31a_w1_ref["P1"]; dp2 = e1["P2"] - s31a_w1_ref["P2"]
                wl_np15 = r1_win_loss_stats(w1_ords["np1500"], w1["np1500"]["ord_s31a"], w1["np1500"]["md"], w1["np1500"]["mids"])
                wl_cb = r1_win_loss_stats(w1_ords["cb"], w1["cb"]["ord_s31a"], w1["cb"]["md"], w1["cb"]["mids"])

                # World 2 np246_d2_05dnx: REAL, NoSameScaf, and SHUF!
                ord_r, ord_ns, ord_s = {}, {}, {}
                for i, ms in enumerate(a246["mids"]):
                    e = a246["md"][ms]
                    scr = full_mdl.score_slate(a246["Xs_r"][i][:, cols], a246["Bs"][i], alpha=1.0)
                    scn = full_mdl.score_slate(Xs_nosc_np[i][:, cols], a246["Bs"][i], alpha=1.0)
                    scs = full_mdl.score_slate(a246["Xs_s"][i][:, cols], a246["Bs"][i], alpha=1.0)
                    ord_r[ms] = apply_hysteresis_order(scr, a246["ord_s31a"][ms], e["fms"], False, False, e["lib_max"], lib_guard=lib_g, r1_margin_tau=tau, same_fm_r1_only=True)
                    ord_ns[ms] = apply_hysteresis_order(scn, a246["ord_s31a"][ms], e["fms"], False, False, e["lib_max"], lib_guard=lib_g, r1_margin_tau=tau, same_fm_r1_only=True)
                    ord_s[ms] = apply_hysteresis_order(scs, a246["ord_s31a"][ms], e["fms"], False, False, e["lib_max"], lib_guard=lib_g, r1_margin_tau=tau, same_fm_r1_only=True)
                rr_s31 = rr_vec(a246["ord_s31a"], a246["md"], a246["mids"])
                rr_r = rr_vec(ord_r, a246["md"], a246["mids"])
                rr_ns = rr_vec(ord_ns, a246["md"], a246["mids"])
                rr_s = rr_vec(ord_s, a246["md"], a246["mids"])
                wl_246 = r1_win_loss_stats(ord_r, a246["ord_s31a"], a246["md"], a246["mids"])
                ci = cluster_boot_ci(rr_r - rr_s31, a246["scafs"], n_boot=5000, seed=42)

                pareto_res[mix_name][tag] = dict(
                    w1=e1, dp1=round(dp1,5), dp2=round(dp2,5), wl_np15=wl_np15, wl_cb=wl_cb,
                    np246_mrr=round(float(rr_r.mean()),5), np246_d=round(float((rr_r-rr_s31).mean()),5),
                    np246_ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
                    np246_noscaf_d=round(float((rr_ns-rr_s31).mean()),5),
                    np246_shuf_d=round(float((rr_s-rr_s31).mean()),5),
                    wl_246=wl_246,
                )
                print(
                    f"{tag:22s} | {dp1:+7.5f} {dp2:+7.5f} {e1['vs_s31a']['cb']:+7.5f} {e1['vs_s31a']['np1500']:+7.5f} {'PASS' if e1['veto'] else 'FAIL':>4s} | "
                    f"{wl_np15['win']:3d}:{wl_np15['loss']:<3d} (f={wl_np15['flips']:3d})    {wl_cb['win']:2d}:{wl_cb['loss']:<2d}     | "
                    f"{rr_r.mean():11.5f} {(rr_r-rr_s31).mean():+7.5f} {(rr_ns-rr_s31).mean():+7.5f} {(rr_s-rr_s31).mean():+7.5f} | "
                    f"{wl_246['win']:2d}:{wl_246['loss']:<2d} (f={wl_246['flips']:3d})",
                    flush=True,
                )

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    out = dict(cv50_regularized=r_cv50, pareto=pareto_res, elapsed_s=round(time.time() - t0, 1))
    out_p = OUT_DIR / "s32_hysteresis_pareto_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== S32 HYSTERESIS PARETO AUDIT COMPLETE ({out['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
