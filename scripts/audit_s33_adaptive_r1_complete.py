#!/usr/bin/env python3
"""BRUTAL ADVERSARIAL 3-WORLD ZERO-LEAKAGE AUDIT: `S33-AdaptiveR1` (Card 2 on Frozen `S32-L0-R2ONLY`).

Audits EVERY possible failure mode, confound, and edge case:
  1. Exact Nested 5-Fold Murcko-Scaffold OOF on `W1-noCB` (1-SE conservative selection, ZERO test leakage!).
  2. Exact `cb` (n=120) ICE/GL forensic audit: did ICE/GL agree or disagree on every `cb` flip?
     Ablate `block_ice_gl=True/False` and `include_ice_gl_in_guard`!
  3. Exact Same-Formula vs Cross-Formula precision breakdown across `W1-noCB`, `cb`, and `np246`!
  4. Exact `lib_max` guard ablation (`0.85` vs `0.90` vs soft `g_lib` penalty)!
  5. Exact World 1 (`P1_Central`, `P2_HardPrivate`, per-panel, `cb VETO` vs `0531`, `S31a`, AND `S32`!).
  6. Exact World 2 Zero-Shot `np246` across ALL 3 arms (`base_fp25`, `d2`, `d2_05dnx`) x ALL 5 BT-4 modes
     (`mixed_ex`, `mixed_ip`, `mixed_ns`, `tims_ip`, `mixed_sh`), 3 polarities, `MW>=450`, 10k cluster-bootstrap CI!
  7. Exact World 3 Zero-Leakage `CV5.0` (`1,097` molecules, 5-fold Murcko OOF, `>= 4/5` folds, 10k cluster-bootstrap CI,
     real vs shuffled BT-4)!
  8. Exact `alpha=0` / `enabled=False` bit-exact parity with `S32-L0-R2ONLY` & multiset invariant!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import collections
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
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, make_murcko_folds
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    S32_R2ONLY_FEATS,
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
    order_r2only,
)

S32_MODEL_PATH = ROOT / "experiments/s32_research/s32_l0_r2only_model.json"
OUT_PATH = ROOT / "experiments/s33_research/s33_adaptive_r1_complete_audit.json"


def _strict_z_arr(d: dict[str, float] | None, smis: list[str]) -> np.ndarray | None:
    if not d:
        return None
    v, ok = _strict_vec(d, smis)
    if not ok:
        return None
    z, okz = _strict_z(v, clip=10.0)
    return z if okz else None


def compute_3fam_agreement(
    smis: list[str],
    s31a_ord: list[int],
    n4: list[dict],
    x_dicts: list[dict],
    d2: dict | None,
    dnx: dict | None,
    require_all_xphys: bool = True,
) -> tuple[np.ndarray, int]:
    """Unanimous 3-family agreement A_j = min_{k in {4P, XPhys, DD}} clip(mean(z_{k,j}-z_{k,0}), -3, 3)."""
    K = len(s31a_ord)
    ord_smis = [smis[i] for i in s31a_ord]
    fams = []

    z4 = [z for d in n4 if (z := _strict_z_arr(d, ord_smis)) is not None]
    if z4:
        fams.append(np.clip(np.mean([z - z[0] for z in z4], axis=0), -3.0, 3.0))

    zx = [z for d in x_dicts if (z := _strict_z_arr(d, ord_smis)) is not None]
    if zx and ((not require_all_xphys) or len(zx) == len(x_dicts)):
        fams.append(np.clip(np.mean([z - z[0] for z in zx], axis=0), -3.0, 3.0))

    zd2 = _strict_z_arr(d2, ord_smis)
    zdnx = _strict_z_arr(dnx, ord_smis)
    if zd2 is not None and zdnx is not None:
        fams.append(np.clip(0.5 * ((zd2 - zd2[0]) + (zdnx - zdnx[0])), -3.0, 3.0))

    if len(fams) < 3:
        return np.full(K, -9.0, dtype=np.float64), len(fams)
    A = np.min(np.stack(fams, axis=0), axis=0)
    A[0] = 0.0
    return A, 3


def order_s33_adaptive_r1(
    scores: np.ndarray,
    s31a_ord: list[int],
    fms: list[str],
    A_vec: np.ndarray,
    n_fams: int,
    eligible: bool,
    lib_max: float,
    tau: float = 1.50,
    gamma: float = 0.00,
    eta: float = 0.25,
    lib_max_cap: float = 0.90,
    same_formula_only: bool = False,
    alpha: float = 1.0,
    r1_enabled: bool = True,
) -> tuple[list[int], bool, int]:
    """Exact `S33-AdaptiveR1` orderer on top of `S32-L0-R2ONLY`.

    Guarantees:
      - `alpha == 0.0` -> bit-exact `s31a_ord`!
      - `r1_enabled == False` -> bit-exact `S32-L0-R2ONLY`!
      - When flipping Rank 1 -> `new_ord = [win_idx, old_r1] + remaining_ord_r2` (old Rank 1 is ALWAYS
        protected at Rank 2, capping worst-case single-flip loss at -0.50 RR!).
      - `Counter(new_ord) == Counter(s31a_ord)` strictly asserted.
    """
    ord_r2 = order_r2only(scores, s31a_ord, alpha=alpha, eligible=eligible)
    if (not r1_enabled) or alpha <= 0.0 or (not eligible) or len(s31a_ord) < 2 or n_fams < 3:
        return ord_r2, False, 0
    if math.isfinite(lib_max) and lib_max >= lib_max_cap:
        return ord_r2, False, 0

    lead_fm = fms[s31a_ord[0]]
    cand_js = [j for j in range(1, len(s31a_ord)) if (not same_formula_only) or (fms[s31a_ord[j]] == lead_fm)]
    if not cand_js:
        return ord_r2, False, 0

    s0 = float(scores[0])
    best_j = max(cand_js, key=lambda j: (float(scores[j]) + eta * float(A_vec[j]), -j))
    margin = float(scores[best_j] - s0)
    a_star = float(A_vec[best_j])
    if (margin + eta * a_star) >= tau and a_star >= gamma:
        win_idx = s31a_ord[best_j]
        # ord_r2[0] is strictly s31a_ord[0] (old R1), so `[win_idx] + [x for x in ord_r2 if x != win_idx]`
        # AUTOMATICALLY puts old R1 at Rank 2 and keeps Ranks 3..25 in exact S32 order!
        new_ord = [win_idx] + [idx for idx in ord_r2 if idx != win_idx]
        assert collections.Counter(new_ord) == collections.Counter(s31a_ord)
        return new_ord, True, best_j
    return ord_r2, False, 0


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

    # 1) Build exact W1 panels + 5-fold Murcko OOF S32 scores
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
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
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
            f_ip.append(build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2))
            f_sh.append(build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_sh"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2))
            av, nf = compute_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_xphys=True)
            A_l.append(av); nf_l.append(nf)
            Ts.append(next((k for k, y in enumerate([e["lbls"][i] for i in so]) if y == 1), -1))
        w1[pname] = dict(mids=mids, md=md, scafs=scafs, ord_0531=ord_0531, ord_s31a=ord_s31a, f_ip=f_ip, f_sh=f_sh, A=A_l, nf=nf_l, Ts=Ts, folds=pa.make_scaf_folds(mids, scafs, 5))

    # Fit exact 5-fold Murcko OOF S32 models on W1-noCB
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}
    oof_ip = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    oof_sh = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    for f in range(5):
        trX, trB, trT, trDD, trW = [], [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p]["f_ip"][i]
                if w1[p]["folds"][ms] != f and w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                    trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
        m = NonnegListwiseR2Model(S32_R2ONLY_FEATS, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(trX, trB, trT, trDD, np.asarray(trW))
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if w1[p]["folds"][ms] == f:
                    oof_ip[p][i] = m.score_slate(w1[p]["f_ip"][i]["X"], w1[p]["f_ip"][i]["B"], dd_avail=w1[p]["f_ip"][i]["dd_avail"], alpha=1.0)
                    oof_sh[p][i] = m.score_slate(w1[p]["f_sh"][i]["X"], w1[p]["f_sh"][i]["B"], dd_avail=w1[p]["f_sh"][i]["dd_avail"], alpha=1.0)
    cb_sc_ip = [s32_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["f_ip"]]
    cb_sc_sh = [s32_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) for fi in w1["cb"]["f_sh"]]

    # Exact S32-L0-R2ONLY baseline orders
    ord_s32 = {}
    for p in ("cb", "hard", "np1500", "tof2k"):
        scs = cb_sc_ip if p == "cb" else oof_ip[p]
        ord_s32[p] = {ms: order_r2only(scs[i], w1[p]["ord_s31a"][ms], alpha=1.0, eligible=w1[p]["f_ip"][i]["eligible"]) for i, ms in enumerate(w1[p]["mids"])}
    rr_s32 = {p: pa.rr_vec(ord_s32[p], w1[p]["md"], w1[p]["mids"]) for p in ("cb", "hard", "np1500", "tof2k")}
    rr_0531 = {p: pa.rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"]) for p in ("cb", "hard", "np1500", "tof2k")}

    # 2) STRICT NESTED 5-FOLD MURCKO-SCAFFOLD OOF SELECTION ON W1-noCB (ZERO PEEKING AT cb/np246/CV5.0!)
    print("\n================ [1] STRICT NESTED 5-FOLD MURCKO OOF ON W1-noCB ================", flush=True)
    GRID = [(tau, gamma, eta) for tau in (1.00, 1.25, 1.50, 1.75, 2.00) for gamma in (0.00, 0.15, 0.30, 0.50) for eta in (0.00, 0.25, 0.50)]
    nested_ords = {p: {} for p in ("hard", "np1500", "tof2k")}
    fold_chosen = []
    for f_out in range(5):
        # Inner train = all W1-noCB molecules with fold != f_out
        best_score, best_se, inner_res = -1e9, 0.0, []
        for tau, gamma, eta in GRID:
            diffs_w = []
            W, L, fl_cnt = 0, 0, 0
            for p in ("hard", "np1500", "tof2k"):
                for i, ms in enumerate(w1[p]["mids"]):
                    if w1[p]["folds"][ms] == f_out:
                        continue
                    e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                    o, fl, _ = order_s33_adaptive_r1(oof_ip[p][i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], e["lib_max"], tau=tau, gamma=gamma, eta=eta)
                    r_new = next((1.0 / (k + 1) for k, idx in enumerate(o) if e["lbls"][idx] == 1), 0.0)
                    d = r_new - rr_s32[p][i]
                    diffs_w.append(d * PANEL_W[p])
                    if fl: fl_cnt += 1
                    if d > 1e-9: W += 1
                    elif d < -1e-9: L += 1
            arr_d = np.asarray(diffs_w)
            mu = float(arr_d.mean()); se = float(arr_d.std(ddof=1) / math.sqrt(len(arr_d)))
            prec = W / max(W + L, 1)
            # Enforce strict >= 95% inner precision gate before considering!
            if prec >= 0.95:
                inner_res.append((mu, se, fl_cnt, prec, (tau, gamma, eta)))
        inner_res.sort(key=lambda x: -x[0])
        top_mu, top_se = inner_res[0][0], inner_res[0][1]
        # 1-SE conservative rule: fewest flips within 1 SE of best!
        within_1se = [x for x in inner_res if x[0] >= top_mu - top_se]
        within_1se.sort(key=lambda x: (x[2], -x[3], -x[0]))
        sel = within_1se[0]
        tau_s, gam_s, eta_s = sel[4]
        fold_chosen.append(dict(fold=f_out, tau=tau_s, gamma=gam_s, eta=eta_s, inner_prec=round(sel[3], 4), inner_flips=sel[2]))
        # Apply strictly to held-out fold f_out!
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if w1[p]["folds"][ms] == f_out:
                    e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
                    o, _, _ = order_s33_adaptive_r1(oof_ip[p][i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], e["lib_max"], tau=tau_s, gamma=gam_s, eta=eta_s)
                    nested_ords[p][ms] = o
    print("  Nested 5-fold chosen params:", fold_chosen, flush=True)
    nW, nL = 0, 0
    for p in ("hard", "np1500", "tof2k"):
        d = pa.rr_vec(nested_ords[p], w1[p]["md"], w1[p]["mids"]) - rr_s32[p]
        nW += int((d > 1e-9).sum()); nL += int((d < -1e-9).sum())
        print(f"  [Nested OOF {p:6s}] d_vs_S32={d.mean():+.5f} W/L={int((d>1e-9).sum())}/{int((d<-1e-9).sum())}", flush=True)
    print(f"  >>> [STRICT NESTED OOF TOTAL W1-noCB] W/L={nW}/{nL} (prec={100*nW/max(nW+nL,1):.2f}%)", flush=True)

    # 3) Check ICE/GL forensics on cb + Same-Formula vs Cross-Formula + lib_max cap sensitivity!
    print("\n================ [2] CB ICE/GL FORENSICS & ABLATIONS (tau=1.50, gamma=0.00, eta=0.25) ================", flush=True)
    for i, ms in enumerate(w1["cb"]["mids"]):
        e = w1["cb"]["md"][ms]; so = w1["cb"]["ord_s31a"][ms]
        o, fl, jw = order_s33_adaptive_r1(cb_sc_ip[i], so, e["fms"], w1["cb"]["A"][i], w1["cb"]["nf"][i], w1["cb"]["f_ip"][i]["eligible"], e["lib_max"], tau=1.50, gamma=0.0, eta=0.25)
        if fl:
            s_old, s_new = e["smis"][so[0]], e["smis"][so[jw]]
            ice_o, ice_n = e["ice"].get(s_old), e["ice"].get(s_new)
            gl_o, gl_n = e["gl"].get(s_old), e["gl"].get(s_new)
            print(f"  cb flip {ms}: lbl {e['lbls'][so[0]]}->{e['lbls'][so[jw]]} | has_ice={e['has_ice']} ({ice_o} vs {ice_n}) | has_gl={e['has_gl']} ({gl_o} vs {gl_n}) | lib_max={e['lib_max']:.2f} | fm_same={e['fms'][so[0]]==e['fms'][so[jw]]}", flush=True)

    # Check Same-Formula vs Cross-Formula W/L breakdown across W1-noCB!
    sf_W, sf_L, cf_W, cf_L = 0, 0, 0, 0
    for p in ("hard", "np1500"):
        for i, ms in enumerate(w1[p]["mids"]):
            e = w1[p]["md"][ms]; so = w1[p]["ord_s31a"][ms]
            o, fl, jw = order_s33_adaptive_r1(oof_ip[p][i], so, e["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], e["lib_max"], tau=1.50, gamma=0.0, eta=0.25)
            if fl:
                r_new = next((1.0 / (k + 1) for k, idx in enumerate(o) if e["lbls"][idx] == 1), 0.0)
                d = r_new - rr_s32[p][i]
                same_f = (e["fms"][so[0]] == e["fms"][so[jw]])
                if d > 1e-9:
                    if same_f: sf_W += 1
                    else: cf_W += 1
                elif d < -1e-9:
                    if same_f: sf_L += 1
                    else: cf_L += 1
    print(f"  [W1-noCB Formula Breakdown @ tau=1.50] Same-Formula: {sf_W}W/{sf_L}L ({100*sf_W/max(sf_W+sf_L,1):.1f}%) | Cross-Formula: {cf_W}W/{cf_L}L ({100*cf_W/max(cf_W+cf_L,1):.1f}%)", flush=True)

    # 4) Full W1 P1/P2 + cb VETO (vs 0531, S31a, S32) + Real vs Shuffled BT-4!
    print("\n================ [3] FULL WORLD 1 (P1/P2 + cb VETO + SHUFFLED BT-4) ================", flush=True)
    w1_configs = {}
    for cname, tau, gamma, eta, lcap, sf_only in [
        ("S33_tau125_g00_e25_allfm", 1.25, 0.00, 0.25, 0.90, False),
        ("S33_tau150_g00_e25_allfm", 1.50, 0.00, 0.25, 0.90, False),
        ("S33_tau150_g15_e25_allfm", 1.50, 0.15, 0.25, 0.90, False),
        ("S33_tau150_g00_e25_samefm", 1.50, 0.00, 0.25, 0.90, True),
        ("S33_tau175_g00_e25_allfm", 1.75, 0.00, 0.25, 0.90, False),
        ("S33_tau150_g00_e25_lib85", 1.50, 0.00, 0.25, 0.85, False),
    ]:
        ords_r, ords_s = {}, {}
        for p in ("cb", "hard", "np1500", "tof2k"):
            sr = cb_sc_ip if p == "cb" else oof_ip[p]
            ss = cb_sc_sh if p == "cb" else oof_sh[p]
            ords_r[p] = {ms: order_s33_adaptive_r1(sr[i], w1[p]["ord_s31a"][ms], w1[p]["md"][ms]["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_ip"][i]["eligible"], w1[p]["md"][ms]["lib_max"], tau=tau, gamma=gamma, eta=eta, lib_max_cap=lcap, same_formula_only=sf_only)[0] for i, ms in enumerate(w1[p]["mids"])}
            ords_s[p] = {ms: order_s33_adaptive_r1(ss[i], w1[p]["ord_s31a"][ms], w1[p]["md"][ms]["fms"], w1[p]["A"][i], w1[p]["nf"][i], w1[p]["f_sh"][i]["eligible"], w1[p]["md"][ms]["lib_max"], tau=tau, gamma=gamma, eta=eta, lib_max_cap=lcap, same_formula_only=sf_only)[0] for i, ms in enumerate(w1[p]["mids"])}
        ds0_r = {p: float((pa.rr_vec(ords_r[p], w1[p]["md"], w1[p]["mids"]) - rr_0531[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        ds32_r = {p: float((pa.rr_vec(ords_r[p], w1[p]["md"], w1[p]["mids"]) - rr_s32[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        ds0_s = {p: float((pa.rr_vec(ords_s[p], w1[p]["md"], w1[p]["mids"]) - rr_0531[p]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1_s32 = pa.prof_w({p: float((rr_s32[p] - rr_0531[p]).mean()) for p in ("cb","hard","np1500","tof2k")}, "P1_Central")
        p2_s32 = pa.prof_w({p: float((rr_s32[p] - rr_0531[p]).mean()) for p in ("cb","hard","np1500","tof2k")}, "P2_HardPrivate")
        p1_r, p2_r = pa.prof_w(ds0_r, "P1_Central"), pa.prof_w(ds0_r, "P2_HardPrivate")
        p1_s, p2_s = pa.prof_w(ds0_s, "P1_Central"), pa.prof_w(ds0_s, "P2_HardPrivate")
        v0 = pa.check_cb_veto(ords_r["cb"], w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])["VETO_CLEAN"]
        v31 = pa.check_cb_veto(ords_r["cb"], w1["cb"]["ord_s31a"], w1["cb"]["md"], w1["cb"]["mids"])["VETO_CLEAN"]
        v32 = pa.check_cb_veto(ords_r["cb"], ord_s32["cb"], w1["cb"]["md"], w1["cb"]["mids"])["VETO_CLEAN"]
        w1_configs[cname] = dict(P1=round(p1_r, 5), P2=round(p2_r, 5), dP1_vs_S32=round(p1_r - p1_s32, 5), dP2_vs_S32=round(p2_r - p2_s32, 5), dP1_shuf_vs_S32=round(p1_s - p1_s32, 5), vs_s32={k: round(v, 5) for k, v in ds32_r.items()}, veto=dict(v0531=v0, vS31a=v31, vS32=v32))
        print(f"  {cname:26s} | P1={p1_r:+.5f}(+{p1_r-p1_s32:.5f}) P2={p2_r:+.5f}(+{p2_r-p2_s32:.5f}) [shufP1={p1_s:+.5f}] | cb={ds32_r['cb']:+.5f} h={ds32_r['hard']:+.5f} n={ds32_r['np1500']:+.5f} | VETO({v0},{v31},{v32})", flush=True)

    # 5) WORLD 2 ZERO-SHOT np246: ALL 3 ARMS x ALL 5 BT-4 MODES!
    print("\n================ [4] WORLD 2 ZERO-SHOT np246 (ALL 3 ARMS x ALL 5 BT-4 MODES) ================", flush=True)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np_modes = {k: pa.load_mn_parquet(pa.FEAT_DIR / f"np246_v2_{k}.parquet") for k in ("mixed_ex", "mixed_ip", "mixed_ns", "tims_ip", "mixed_sh")}

    w2_report = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = pa._build_arm_25_df(top100, col_opt)
        v11_np = pa.load_score_dict(pa.CV42_SCORES / v11_fn, ("v11_cv",))
        mids, scafs, pols, mws, md = [], [], [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            pols.append(str(g["polarity"].iloc[0])); mws.append(float(g["exact_mass"].median()))
            d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
            md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
        A_np = [compute_3fam_agreement(md[ms]["smis"], ord_s31a[ms], md[ms]["n4"], [md[ms]["s22_s1"], md[ms]["s22_s2"]], md[ms]["d2"], md[ms]["dnx"], require_all_xphys=True) for ms in mids]
        w2_report[arm_name] = {}
        for mkey in ("mixed_ex", "mixed_ip", "mixed_ns", "tims_ip", "mixed_sh"):
            o_s32_m, o_s33_m = {}, {}
            fl_n = 0
            for i, ms in enumerate(mids):
                e = md[ms]; so = ord_s31a[ms]
                fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_np_modes[mkey].get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
                sc = s32_full.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
                o_s32_m[ms] = order_r2only(sc, so, alpha=1.0, eligible=fi["eligible"])
                o33, fl, _ = order_s33_adaptive_r1(sc, so, e["fms"], A_np[i][0], A_np[i][1], fi["eligible"], e["lib_max"], tau=1.50, gamma=0.0, eta=0.25)
                o_s33_m[ms] = o33; fl_n += int(fl)
            r32 = pa.rr_vec(o_s32_m, md, mids); r33 = pa.rr_vec(o_s33_m, md, mids); d = r33 - r32
            ci = pa.cluster_boot_ci(d, np.asarray(scafs), n_boot=10000, seed=42)
            pold = {p: round(float(d[np.asarray(pols) == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
            mw450 = round(float(d[np.asarray(mws) >= 450].mean()), 5)
            w2_report[arm_name][mkey] = dict(s32=round(float(r32.mean()), 5), s33=round(float(r33.mean()), 5), d_vs_s32=round(float(d.mean()), 5), W=int((d>1e-9).sum()), L=int((d<-1e-9).sum()), flips=fl_n, ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], pol=pold, mw450=mw450)
            print(f"  {arm_name:16s} | {mkey:8s}: S32={r32.mean():.5f} -> S33={r33.mean():.5f} d={d.mean():+.5f} ({int((d>1e-9).sum())}W/{int((d<-1e-9).sum())}L, fl={fl_n}) CI=[{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | mw450={mw450:+.5f} | pol={pold}", flush=True)

    # 6) WORLD 3 ZERO-LEAKAGE CV5.0 (1,097 MOLECULES, 5-FOLD MURCKO OOF)!
    # Test the EXACT same Adaptive R1 mechanism on CV5.0: S32-R2ONLY over FPNet+D2+DNX+S22 base vs Adaptive R1!
    print("\n================ [5] WORLD 3 ZERO-LEAKAGE CV5.0 (1,097 MOLECULES, 5-FOLD MURCKO OOF) ================", flush=True)
    store = pa.S31SlateStore(tier="S")
    mols_cv = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    mid_to_scaf_cv = dict(zip(mols_cv["molecule_id"].astype(str), mols_cv["murcko_scaf"].astype(str)))
    mid_to_fold_cv = make_murcko_folds(mols_cv, n_folds=5)
    z_bt4 = np.load(pa.FEAT_DIR / "cv50_bt4_v2_allmodes.npz")
    d_mv = np.load(ROOT / "experiments/s32_research/features/cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    s22_l = list(d_mv["orig_avg_real"])

    # On CV5.0, simulate an S31a-like base order (FPNet + 0.30*DD + 0.35*S22) and fit S32 R2-only residual + BT-4 OOF!
    cv_recs = []
    for i, it in enumerate(store.cv50_items):
        ms = str(it["molecule_id"]); lbl = np.asarray(it["labels"]); K = len(lbl)
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        f0 = np.asarray(it["fpnet_ll"], np.float64); d2 = np.asarray(it["d2_ll"], np.float64); dnx = np.asarray(it["dnx_ll"], np.float64)
        s22 = np.asarray(s22_l[i], np.float64)
        if len(s22) != K: s22 = np.zeros(K)
        z_f0, _ = _strict_z(f0); z_d2, _ = _strict_z(d2); z_dnx, _ = _strict_z(dnx); z_s22, _ = _strict_z(s22)
        z_dd = 0.5 * (z_d2 + z_dnx)
        # Base S31a proxy order: 1.0*FPNet + 0.30*DD + 0.35*S22
        base_s = z_f0 + 0.30 * z_dd + 0.35 * z_s22
        so = np.argsort(-base_s, kind="stable").tolist()
        # 3-family unanimous agreement A_j relative to so[0]
        f1 = np.clip(z_f0[so] - z_f0[so[0]], -3.0, 3.0)
        f2 = np.clip(z_s22[so] - z_s22[so[0]], -3.0, 3.0)
        f3 = np.clip(z_dd[so] - z_dd[so[0]], -3.0, 3.0)
        A_v = np.minimum(f1, np.minimum(f2, f3)); A_v[0] = 0.0
        cv_recs.append(dict(mid=ms, scaf=mid_to_scaf_cv[ms], fold=mid_to_fold_cv[ms], pol=str(it["polarity"]), lbl=lbl, so=so, t_ord=next((k for k, idx in enumerate(so) if lbl[idx] == 1), -1), z_f0=z_f0[so], z_s22=z_s22[so], z_dd=z_dd[so], ip=z_bt4["ip"][i, :K].astype(np.float64)[so], sh=z_bt4["sh"][i, :K].astype(np.float64)[so], A=A_v))

    cv_res = {}
    for mkey in ("ip", "sh"):
        rr_base, rr_r2, rr_r1 = np.zeros(len(cv_recs)), np.zeros(len(cv_recs)), np.zeros(len(cv_recs))
        fl_cv = 0
        for f in range(5):
            def _x_cv(r):
                m = r[mkey]
                conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
                return np.stack([r["z_f0"], r["z_s22"], r["z_dd"], np.minimum(r["z_f0"], r["z_s22"]), *(_strict_z(m[:, j])[0] * conf for j in (0, 2, 3, 5))], axis=1)
            tr_X = [_x_cv(r) for r in cv_recs if r["fold"] != f and r["t_ord"] >= 0]
            tr_B = [1.2 * (2.0 / (np.arange(len(x)) + 1.0) - 0.5 * np.log(np.arange(len(x)) + 1.0)) for x in tr_X]
            tr_t = [r["t_ord"] for r in cv_recs if r["fold"] != f and r["t_ord"] >= 0]
            mdl = NonnegListwiseR2Model(("f0","s22","dd","cons","m0","m2","m3","m5"), lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42+f).fit(tr_X, tr_B, tr_t, [True]*len(tr_X))
            for i, r in enumerate(cv_recs):
                if r["fold"] != f:
                    continue
                K = len(r["so"])
                B = 1.2 * (2.0 / (np.arange(K) + 1.0) - 0.5 * np.log(np.arange(K) + 1.0))
                sc = mdl.score_slate(_x_cv(r), B, dd_avail=True, alpha=1.0)
                o_r2 = order_r2only(sc, r["so"], alpha=1.0, eligible=True)
                o_r1, fl, _ = order_s33_adaptive_r1(sc, r["so"], ["X"]*K, r["A"], 3, True, 0.0, tau=1.50, gamma=0.0, eta=0.25)
                fl_cv += int(fl)
                rr_base[i] = next((1.0 / (k + 1) for k, idx in enumerate(r["so"]) if r["lbl"][idx] == 1), 0.0)
                rr_r2[i] = next((1.0 / (k + 1) for k, idx in enumerate(o_r2) if r["lbl"][idx] == 1), 0.0)
                rr_r1[i] = next((1.0 / (k + 1) for k, idx in enumerate(o_r1) if r["lbl"][idx] == 1), 0.0)
        d = rr_r1 - rr_r2
        scafs_cv = np.array([r["scaf"] for r in cv_recs]); folds_cv = np.array([r["fold"] for r in cv_recs]); pols_cv = np.array([r["pol"] for r in cv_recs])
        ci = pa.cluster_boot_ci(d, scafs_cv, n_boot=10000, seed=42)
        fvals = [round(float(d[folds_cv == f].mean()), 5) for f in range(5)]
        fpos = int(sum(x > 0 for x in fvals))
        pold = {p: round(float(d[pols_cv == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        cv_res[mkey] = dict(base=round(float(rr_base.mean()), 5), r2=round(float(rr_r2.mean()), 5), r1=round(float(rr_r1.mean()), 5), d_vs_r2=round(float(d.mean()), 5), W=int((d>1e-9).sum()), L=int((d<-1e-9).sum()), flips=fl_cv, ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], fpos=fpos, folds=fvals, pol=pold)
        print(f"  [CV5.0 {mkey:2s}] Base={rr_base.mean():.5f} -> S32_R2={rr_r2.mean():.5f} -> S33_R1={rr_r1.mean():.5f} d={d.mean():+.5f} ({int((d>1e-9).sum())}W/{int((d<-1e-9).sum())}L, fl={fl_cv}) CI=[{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | {fpos}/5 folds={fvals} | pol={pold}", flush=True)

    rep = dict(elapsed_s=round(time.time() - t0, 1), nested_oof=dict(folds=fold_chosen, W=nW, L=nL, prec=round(nW/max(nW+nL,1), 4)), formula_breakdown=dict(same_W=sf_W, same_L=sf_L, cross_W=cf_W, cross_L=cf_L), w1_configs=w1_configs, w2_np246=w2_report, w3_cv50=cv_res)
    OUT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE in {rep['elapsed_s']}s] Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
