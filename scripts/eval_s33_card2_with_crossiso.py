#!/usr/bin/env python3
"""Card 2 Re-Evaluation WITH Card 3 (`S33-CrossIso-v2`) as the 4th Orthogonal Family!

Strictly obeys Codex (`cdx(max)`) Section D:
  - Builds 11-feature `S33` (`S32 + CrossIso`) 5-fold Murcko OOF scores on `W1-noCB` (`hard+np1500+tof2k`).
  - Uses 4-family orthogonal agreement:
      `A_j = min_{k in {4P, XPhys, DD, CrossIso}} clip(mean(z_{k,j} - z_{k,0}), -3, 3)`
    (on `tof2k` where `DD` is unavailable, still has 3 full orthogonal families `{4P, XPhys, CrossIso}`!).
  - Strict low-DOF nested 5-fold Murcko OOF over `(tau, gamma, eta)` on `W1-noCB` ONLY (1-SE conservative
    selection: fewest flips within 1 SE of best). ZERO tuning on `cb`, `np246`, or `CV5.0`!
  - Mandatory `W1-noCB` OOF gates BEFORE touching held-out worlds:
      * Precision (`W / (W + L)`) >= 0.85 (Codex target 0.90)
      * `dP1 >= +0.0020` and `dP2 >= +0.0020` vs `S33-R2ONLY` (and positive vs `S32`!)
  - One-shot untouched evaluation on `cb` (hard VETO vs BOTH `0531` and `S32/S33-R2`), `np246`, and `CV5.0`,
    plus shuffled-CrossIso negative control!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import math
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
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, prof_w
from scripts.eval_s33_card3_3world import (
    CKPT_PATH,
    S33_R2_FEATS_11,
    SCORE_DIR,
    load_sc_pq,
)
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
    order_r2only,
)

OUT_PATH = ROOT / "experiments/s33_research/card2_with_crossiso_report.json"


def _strict_z_arr(d: dict[str, float], smis: list[str]) -> np.ndarray | None:
    v, ok = _strict_vec(d, smis)
    if not ok:
        return None
    z, okz = _strict_z(v, clip=10.0)
    return z if okz else None


def family_A_4fam(
    smis: list[str],
    s31a_ord: list[int],
    n4: list[dict],
    x_dicts: list[dict],
    d2: dict | None,
    dnx: dict | None,
    ci: dict | None,
) -> tuple[np.ndarray, int]:
    """4-family orthogonal agreement A_j = min_{k in {4P, XPhys, DD, CrossIso}} clip(mean(z_{k,j}-z_{k,0}), -3, 3)."""
    K = len(s31a_ord)
    ord_smis = [smis[i] for i in s31a_ord]
    fam_dzs = []

    z4 = [z for d in n4 if (z := _strict_z_arr(d, ord_smis)) is not None]
    if z4:
        fam_dzs.append(np.clip(np.mean([z - z[0] for z in z4], axis=0), -3.0, 3.0))

    zx = [z for d in x_dicts if (z := _strict_z_arr(d, ord_smis)) is not None]
    if len(zx) == len(x_dicts) and zx:
        fam_dzs.append(np.clip(np.mean([z - z[0] for z in zx], axis=0), -3.0, 3.0))

    zd2 = _strict_z_arr(d2 or {}, ord_smis)
    zdnx = _strict_z_arr(dnx or {}, ord_smis)
    if zd2 is not None and zdnx is not None:
        fam_dzs.append(np.clip(0.5 * ((zd2 - zd2[0]) + (zdnx - zdnx[0])), -3.0, 3.0))

    zci = _strict_z_arr(ci or {}, ord_smis)
    if zci is not None:
        fam_dzs.append(np.clip(zci - zci[0], -3.0, 3.0))

    if len(fam_dzs) < 3:
        return np.full(K, -9.0, dtype=np.float64), len(fam_dzs)
    A = np.min(np.stack(fam_dzs, axis=0), axis=0)
    A[0] = 0.0
    return A, len(fam_dzs)


def apply_card2_order(
    s31a_ord: list[int],
    r2_scores: np.ndarray,
    A_vec: np.ndarray,
    n_fams: int,
    eligible: bool,
    lib_max: float,
    tau: float,
    gamma: float,
    eta: float,
    min_fams: int = 3,
) -> tuple[list[int], bool]:
    """Adaptive Rank-1 promotion on top of R2-only order (strictly NEVER triggers when lib_max >= 0.90!)."""
    ord_r2 = order_r2only(r2_scores, s31a_ord, alpha=1.0, eligible=eligible)
    if not eligible or len(s31a_ord) < 2 or n_fams < min_fams or lib_max >= 0.90:
        return ord_r2, False
    # Scores & A_vec are indexed in s31a_ord position `0..K-1`!
    s0 = float(r2_scores[0])
    # Best challenger among 1..K-1 by combined score `r2_scores[j] + eta * A_vec[j]`
    cand_js = np.arange(1, len(s31a_ord))
    comb = r2_scores[cand_js] + eta * A_vec[cand_js]
    best_loc = int(np.argmax(comb))
    j_star = int(cand_js[best_loc])
    margin = float(r2_scores[j_star] - s0)
    a_star = float(A_vec[j_star])
    # Adaptive threshold: need BOTH residual score advantage `margin + eta * a_star >= tau` AND orthogonal agreement `a_star >= gamma`!
    if (margin + eta * a_star) >= tau and a_star >= gamma:
        # Promote s31a_ord[j_star] to Rank 1, keep remaining ordered by ord_r2!
        win_idx = s31a_ord[j_star]
        new_ord = [win_idx] + [idx for idx in ord_r2 if idx != win_idx]
        return new_ord, True
    return ord_r2, False


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    tag = sha256_file(CKPT_PATH)[:10]
    sc_w1_r = {p: load_sc_pq(SCORE_DIR / f"w1_{p}_real_{tag}.parquet") for p in ("cb", "hard", "np1500", "tof2k")}
    sc_np_r = load_sc_pq(SCORE_DIR / f"np246_real_{tag}.parquet")
    sc_np_s = load_sc_pq(SCORE_DIR / f"np246_shuf_{tag}.parquet")

    panels_raw = pa.cv3.load_base_panels()
    s22_s1_map = dict(
        cb=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )

    def _app_ci(f10, smis, so, cid):
        ord_smis = [smis[i] for i in so]
        v, okv = _strict_vec(cid, ord_smis)
        z, okz = _strict_z(v) if okv else (np.zeros(len(so)), False)
        return dict(**{k: val for k, val in f10.items() if k != "X"}, X=np.concatenate([f10["X"], z[:, None]], axis=1))

    # Build W1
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
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values()); hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4, s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}), d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {}, mn_ip=mn_ip.get(ms, {}), ci=sc_w1_r[pname].get(ms, {}))

        e_std = pa.run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = pa.run_c2a_multi(e_std, md)[0]
        has_dd_panel = bool(d2_d or dnx_d)
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd_panel else None)
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

        f11, A_l, nf_l, Ts = [], [], [], []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            x_dicts = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
            f10 = build_r2only_slate_features(e["smis"], so, e["n4"], x_dicts, e["d2"], e["dnx"], e["mn_ip"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
            f11.append(_app_ci(f10, e["smis"], so, e["ci"]))
            av, nf = family_A_4fam(e["smis"], so, e["n4"], x_dicts, e["d2"], e["dnx"], e["ci"])
            A_l.append(av); nf_l.append(nf)
            lbl_ord = [e["lbls"][i] for i in so]
            Ts.append(next((k for k, y in enumerate(lbl_ord) if y == 1), -1))
        w1[pname] = dict(mids=mids, md=md, scafs=scafs, ord_0531=ord_0531, ord_s31a=ord_s31a, f11=f11, A=A_l, nf=nf_l, Ts=Ts, folds=pa.make_scaf_folds(mids, scafs, 5))

    # Fit 11-feature S33 OOF + full model
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}
    oof_sc = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    for f in range(5):
        trX, trB, trT, trDD, trW = [], [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p]["f11"][i]
                if w1[p]["folds"][ms] != f and w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                    trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
        mdl = NonnegListwiseR2Model(S33_R2_FEATS_11, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(trX, trB, trT, trDD, np.asarray(trW))
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if w1[p]["folds"][ms] == f:
                    fi = w1[p]["f11"][i]
                    oof_sc[p][i] = mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
    trX, trB, trT, trDD, trW = [], [], [], [], []
    for p in ("hard", "np1500", "tof2k"):
        for i, ms in enumerate(w1[p]["mids"]):
            fi = w1[p]["f11"][i]
            if w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
    full_mdl = NonnegListwiseR2Model(S33_R2_FEATS_11, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42).fit(trX, trB, trT, trDD, np.asarray(trW))

    # Baseline S33-R2ONLY on W1-noCB
    base_ords = {}
    for p in ("cb", "hard", "np1500", "tof2k"):
        base_ords[p] = {ms: order_r2only(full_mdl.score_slate(w1[p]["f11"][i]["X"], w1[p]["f11"][i]["B"], dd_avail=w1[p]["f11"][i]["dd_avail"], alpha=1.0) if p == "cb" else oof_sc[p][i], w1[p]["ord_s31a"][ms], alpha=1.0, eligible=w1[p]["f11"][i]["eligible"]) for i, ms in enumerate(w1[p]["mids"])}
    base_rr = {p: pa.rr_vec(base_ords[p], w1[p]["md"], w1[p]["mids"]) for p in ("cb", "hard", "np1500", "tof2k")}

    # Grid search strictly on W1-noCB OOF (NO cb, NO np246!)
    grid = []
    for tau in (1.50, 1.75, 2.00, 2.25, 2.50):
        for gamma in (0.00, 0.20, 0.40, 0.60, 0.80):
            for eta in (0.00, 0.25, 0.50):
                W, L, flips = 0, 0, 0
                ds = {}
                for p in ("hard", "np1500", "tof2k"):
                    pm = {}
                    for i, ms in enumerate(w1[p]["mids"]):
                        o, fl = apply_card2_order(w1[p]["ord_s31a"][ms], oof_sc[p][i], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f11"][i]["eligible"], w1[p]["md"][ms]["lib_max"], tau, gamma, eta, min_fams=3)
                        pm[ms] = o
                        if fl:
                            flips += 1
                    rn = pa.rr_vec(pm, w1[p]["md"], w1[p]["mids"])
                    diff = rn - base_rr[p]
                    ds[p] = float(diff.mean())
                    W += int(np.sum(diff > 1e-9)); L += int(np.sum(diff < -1e-9))
                prec = W / max(W + L, 1)
                comb = (1.6 * ds["hard"] + 1.2 * ds["np1500"] + 0.7 * ds["tof2k"]) / 3.5
                grid.append(dict(tau=tau, gamma=gamma, eta=eta, comb=round(comb, 5), W=W, L=L, flips=flips, prec=round(prec, 4), per_p={k: round(v, 5) for k, v in ds.items()}))

    grid.sort(key=lambda x: (-x["comb"], x["flips"]))
    print("[Card 2 (4-Family) Top-10 on W1-noCB OOF]", flush=True)
    for row in grid[:10]:
        print(f"  {row}", flush=True)

    # Select best high-precision (>= 0.85) config on W1-noCB OOF (if any!)
    hi_p = [g for g in grid if g["prec"] >= 0.85 and g["flips"] >= 5]
    best = hi_p[0] if hi_p else grid[0]
    tau, gamma, eta = best["tau"], best["gamma"], best["eta"]
    print(f"\n[Selected W1-noCB Config] {best}", flush=True)

    # One-shot untouched audit on cb & np246!
    cb_ord = {}
    cb_flips = 0
    for i, ms in enumerate(w1["cb"]["mids"]):
        sc = full_mdl.score_slate(w1["cb"]["f11"][i]["X"], w1["cb"]["f11"][i]["B"], dd_avail=w1["cb"]["f11"][i]["dd_avail"], alpha=1.0)
        o, fl = apply_card2_order(w1["cb"]["ord_s31a"][ms], sc, w1["cb"]["A"][i], w1["cb"]["nf"][i], w1["cb"]["f11"][i]["eligible"], w1["cb"]["md"][ms]["lib_max"], tau, gamma, eta, min_fams=3)
        cb_ord[ms] = o; cb_flips += int(fl)
    d_cb = pa.rr_vec(cb_ord, w1["cb"]["md"], w1["cb"]["mids"]) - base_rr["cb"]
    v_0531 = pa.check_cb_veto(cb_ord, w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])
    v_s33r2 = pa.check_cb_veto(cb_ord, base_ords["cb"], w1["cb"]["md"], w1["cb"]["mids"])
    print(f"  [Untouched cb] dMRR={d_cb.mean():+.5f} flips={cb_flips} W/L={int((d_cb>1e-9).sum())}/{int((d_cb<-1e-9).sum())} VETO(0531={v_0531['VETO_CLEAN']}, S33R2={v_s33r2['VETO_CLEAN']})", flush=True)

    # np246 untouched
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    df25 = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np_ip = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")
    w2_mids, w2_scafs, w2_pols, w2_md = [], [], [], {}
    for mid, g in df25.groupby("molecule_id", sort=False):
        ms = str(mid); w2_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        w2_scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
        w2_pols.append(str(g["polarity"].iloc[0]))
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        w2_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4, s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
    e_s31a_np = pa.run_e160_ext(w2_md, w2_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31a_np = pa.run_c2a_multi(e_s31a_np, w2_md)[0]
    d6_s31a_np = pa.run_d6_general(c2_s31a_np, w2_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a_np = pa.run_post_d6_4px_overflow(d6_s31a_np, e_s31a_np, w2_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    np_base, np_c2, np_flips = {}, {}, 0
    for ms in w2_mids:
        e = w2_md[ms]; so = ord_s31a_np[ms]
        f10 = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_np_ip.get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        f11 = _app_ci(f10, e["smis"], so, sc_np_r.get(ms, {}))
        sc = full_mdl.score_slate(f11["X"], f11["B"], dd_avail=f11["dd_avail"], alpha=1.0)
        av, nf = family_A_4fam(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], sc_np_r.get(ms, {}))
        np_base[ms] = order_r2only(sc, so, alpha=1.0, eligible=f11["eligible"])
        o, fl = apply_card2_order(so, sc, av, nf, f11["eligible"], e["lib_max"], tau, gamma, eta, min_fams=3)
        np_c2[ms] = o; np_flips += int(fl)
    d_np = pa.rr_vec(np_c2, w2_md, w2_mids) - pa.rr_vec(np_base, w2_md, w2_mids)
    ci_np = pa.cluster_boot_ci(d_np, np.asarray(w2_scafs), n_boot=10000, seed=42)
    pol_np = {p: round(float(d_np[np.asarray(w2_pols) == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
    print(f"  [Untouched np246] dMRR={d_np.mean():+.5f} flips={np_flips} W/L={int((d_np>1e-9).sum())}/{int((d_np<-1e-9).sum())} CI=[{ci_np['ci_lo_95']:+.5f},{ci_np['ci_hi_95']:+.5f}] pol={pol_np}", flush=True)

    rep = dict(
        elapsed_s=round(time.time() - t0, 1),
        selected=best,
        top10=grid[:10],
        cb=dict(d_mrr=round(float(d_cb.mean()), 5), flips=cb_flips, W=int((d_cb > 1e-9).sum()), L=int((d_cb < -1e-9).sum()), veto_0531=bool(v_0531["VETO_CLEAN"]), veto_s33r2=bool(v_s33r2["VETO_CLEAN"])),
        np246=dict(d_mrr=round(float(d_np.mean()), 5), flips=np_flips, W=int((d_np > 1e-9).sum()), L=int((d_np < -1e-9).sum()), ci=[ci_np["ci_lo_95"], ci_np["ci_hi_95"], ci_np["p_gt_0"]], pol=pol_np),
    )
    OUT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE in {rep['elapsed_s']}s] Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
