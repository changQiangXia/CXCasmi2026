#!/usr/bin/env python3
"""100.0% ZERO-LEAKAGE Embedded Evaluation of `S31-NativeSlateRerank-256` inside `sanpier 0.531` + `S29a/S29b`!

Uses the EXACT Dual-World Calibrated Ruler v2 (`run_e160_ext`, `run_c2a_multi`, `run_xphys_stage`,
`PROFILES`, `eval_vec`, and ALL 4 `cb` VETO gates) from `scripts/cv42_0531_zero_leak_embedded_eval.py`.
Tests S31 (0% train overlap across ALL 5 panels AND 0% enveda-180!) in every clean, low-DOF socket:
  1. `S31_e160_w{10,15,20}`: Embedded inside `e160` KEEP1 (R2-25 only) on top of `0.531` / `S29a`!
  2. `S31_KEEP1_post`: Post-stage `KEEP1 (R2-25)` rerank on top of `S29a`!
  3. `S31_C2a_5of5`: Unanimous 5/5 ICE-blind Rank-1 swap (`4P + S31`, cap15 / cap30)!
  4. `S31_R1_Guard4of4`: `S31` Rank-1 swap (`lib<0.825`, `z_thr=1.5`, gated by 4/4 `4P`!)
  5. `S31_R1_Blind_G4`: `S31` Rank-1 swap (`lib<0.825`, ICE-blind ONLY, gated by 4/4 `4P`!)
  6. `S29a_plus_S31_*`: Full stack on top of **`S29a` (`B1 + D6 + A1`)**!
  7. World 2 (`np246` real Enveda plant timsTOF NPs): `S31` on top of `BASE_0531`, `S29a (B1+D6+A1)`, AND `S29b (+B2_DNX)`!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_0531_zero_leak_embedded_eval import run_c2a_multi, run_e160_ext, run_xphys_stage
from scripts.cv42_calibrated_ruler_v2 import (
    CV42_MANIFEST,
    EXPECTED_CV42_SHA,
    JN_SCORES,
    PROFILES,
    S20_S2_DIR,
    S20_S3_DIR,
    TOF_JN_SCORES,
    eval_vec,
    load_score_dict,
    murcko_scaf,
    sha256_file,
    z_c2,
)
from scripts.cv42_eval_ruler import CV42_SCORES, _build_arm_25_df, _col_dict, live_gl_fuse, structure_clustered_boot

S31_SCORES = ROOT / "experiments/s31_native/eval_scores"
OUT_DIR = ROOT / "experiments/s31_native"


def run_s31_r1_stage(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    z_thr: float = 1.5,
    min_4p_agree: int = 4,
    ice_blind_only: bool = False,
    lib_guard: float = 0.825,
    top_k_r1: int = 10,
    same_formula_only: bool = True,
) -> tuple[dict[str, list[int]], int]:
    """Scale-free z-score Rank-1 swap for S31 logits (no min_raw/raw_gap needed since S31 outputs logits!)."""
    out = {}
    n_swaps = 0
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        d_s31 = md.get("s31", {})
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        cur = list(ord_idx)
        can_r1 = (
            len(L) >= 2
            and bool(d_s31)
            and (md["lib_max"] < lib_guard)
            and (not ice_blind_only or not (md["has_ice"] or md["has_gl"]))
        )
        if can_r1:
            lead, fl = L[0], F[0]
            zs = z_c2(L, d_s31)
            if lead in zs and math.isfinite(zs[lead]):
                N4 = md["n4"]
                rl4 = [d.get(lead) for d in N4]
                best = None
                for pos in range(1, min(top_k_r1, len(L))):
                    if same_formula_only and F[pos] != fl:
                        continue
                    c = L[pos]
                    if c not in zs or not math.isfinite(zs[c]):
                        continue
                    dz = zs[c] - zs[lead]
                    if dz < z_thr:
                        continue
                    if min_4p_agree > 0:
                        n_ag = 0
                        for d4, v0 in zip(N4, rl4):
                            vc = d4.get(c)
                            if vc is not None and v0 is not None and math.isfinite(vc) and math.isfinite(v0) and vc > v0:
                                n_ag += 1
                        if n_ag < min_4p_agree:
                            continue
                    if best is None or dz > best[0]:
                        best = (dz, pos)
                if best is not None:
                    p = best[1]
                    cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
                    n_swaps += 1
        out[mid] = cur
    return out, n_swaps


def rr_of(lbls: list[int], ord_idx: list[int]) -> float:
    for rk, idx in enumerate(ord_idx[:25], 1):
        if lbls[idx] == 1:
            return 1.0 / rk
    return 0.0


def check_cb_veto(o_new: dict[str, list[int]], o_base: dict[str, list[int]], md_cb: dict[str, dict], mids_cb: list[str]) -> dict:
    r1_flips_hilib = 0
    hilib_b, hilib_n = [], []
    r1_harm_icecov = 0
    rr_b_all, rr_n_all = [], []
    for m in mids_cb:
        md = md_cb[m]
        ob, on = o_base[m], o_new[m]
        rb = rr_of(md["lbls"], ob)
        rn = rr_of(md["lbls"], on)
        rr_b_all.append(rb)
        rr_n_all.append(rn)
        if md["lib_max"] >= 0.825:
            hilib_b.append(rb)
            hilib_n.append(rn)
            if on[0] != ob[0]:
                r1_flips_hilib += 1
        if (md["has_ice"] or md["has_gl"]) and on[0] != ob[0] and rn < rb:
            r1_harm_icecov += 1
    d_cb = float(np.mean(rr_n_all) - np.mean(rr_b_all))
    d_hilib = float(np.mean(hilib_n) - np.mean(hilib_b)) if hilib_b else 0.0
    clean = (r1_flips_hilib == 0) and (d_hilib >= -0.0010) and (r1_harm_icecov == 0) and (d_cb >= -0.0015)
    return {
        "d_cb": round(d_cb, 5),
        "r1_flips_hilib": r1_flips_hilib,
        "d_hilib": round(d_hilib, 5),
        "r1_harm_icecov": r1_harm_icecov,
        "VETO_CLEAN": bool(clean),
    }


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"

    # ==========================================================================
    # WORLD 1: cb, tof2k, np1500, hard (100% ZERO-LEAKAGE for S31 & 2xS20!)
    # ==========================================================================
    panels_raw = cv3.load_base_panels()
    panel_specs = [
        ("cb", True, JN_SCORES),
        ("tof2k", False, TOF_JN_SCORES),
        ("np1500", False, JN_SCORES),
        ("hard", False, JN_SCORES),
    ]

    mdata_by_p, mids_by_p, scaf_by_p = {}, {}, {}
    for pname, has_icegl, sdir in panel_specs:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s31_d = load_score_dict(S31_SCORES / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, scafs, mdata = [], [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_s2.get(ms, {}), s20_s3=s20_s3.get(ms, {}),
                s31=s31_d.get(ms, {}),
            )
        mdata_by_p[pname], mids_by_p[pname], scaf_by_p[pname] = mdata, mids, np.asarray(scafs)

    arms = [
        "BASE_0531",
        "S28b_D6",
        "S29a_A1_D6",
        # Single-lever S31 on BASE_0531:
        "S31_e160_w12",
        "S31_e160_w18",
        "S31_e160_w25",
        "S31_KEEP1_post35",
        "S31_C2a_5of5_cap15",
        "S31_R1_G4_z15",
        "S31_R1_BlindG4_z15",
        "S31_R1_G3_z15",
        # Embedded ON TOP OF S29a (A1 + D6):
        "S29a_plus_S31_e160_w15",
        "S29a_plus_S31_e160_w22",
        "S29a_plus_S31_KEEP1_post35",
        "S29a_plus_S31_e160w18_R1G4z15",
        "S29a_plus_S31_e160w18_BlindG4z15",
        "S29a_plus_S31_e160w18_R1G3z15",
        "S29a_plus_S31_e160w18_R1G4z12",
    ]

    rr_w1: dict[str, dict[str, np.ndarray]] = {p[0]: {} for p in panel_specs}
    ord_cb: dict[str, dict[str, list[int]]] = {}

    for pname, _, _ in panel_specs:
        md, mids = mdata_by_p[pname], mids_by_p[pname]
        e_std = run_e160_ext(md, mids, lin_blind=False)
        e_a1 = run_e160_ext(md, mids, lin_blind=True)
        e_s12 = run_e160_ext(md, mids, lin_blind=False, extras=[("s31", 0.12)])
        e_s18 = run_e160_ext(md, mids, lin_blind=False, extras=[("s31", 0.18)])
        e_s25 = run_e160_ext(md, mids, lin_blind=False, extras=[("s31", 0.25)])
        e_a1_s15 = run_e160_ext(md, mids, lin_blind=True, extras=[("s31", 0.15)])
        e_a1_s18 = run_e160_ext(md, mids, lin_blind=True, extras=[("s31", 0.18)])
        e_a1_s22 = run_e160_ext(md, mids, lin_blind=True, extras=[("s31", 0.22)])

        o_base, _, _ = run_c2a_multi(e_std, md, cap_frac=15.0 / 400.0)
        o_d6 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_a1_c2a, _, _ = run_c2a_multi(e_a1, md, cap_frac=15.0 / 400.0)
        o_s29a = run_xphys_stage(o_a1_c2a, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)

        o_s12, _, _ = run_c2a_multi(e_s12, md, cap_frac=15.0 / 400.0)
        o_s18, _, _ = run_c2a_multi(e_s18, md, cap_frac=15.0 / 400.0)
        o_s25, _, _ = run_c2a_multi(e_s25, md, cap_frac=15.0 / 400.0)
        o_k1p = run_xphys_stage(o_base, md, model_keys=["s31"], keep1_lams=[0.35], do_keep1_r225=True, allow_r1=False)
        o_c2a5, _, _ = run_c2a_multi(e_std, md, cap_frac=15.0 / 400.0, extra_keys=["s31"])
        o_r1g4, _ = run_s31_r1_stage(o_base, md, z_thr=1.5, min_4p_agree=4, ice_blind_only=False)
        o_r1bg4, _ = run_s31_r1_stage(o_base, md, z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_r1g3, _ = run_s31_r1_stage(o_base, md, z_thr=1.5, min_4p_agree=3, ice_blind_only=False)

        o_a1s15_c2a, _, _ = run_c2a_multi(e_a1_s15, md, cap_frac=15.0 / 400.0)
        o_29_s15 = run_xphys_stage(o_a1s15_c2a, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_a1s22_c2a, _, _ = run_c2a_multi(e_a1_s22, md, cap_frac=15.0 / 400.0)
        o_29_s22 = run_xphys_stage(o_a1s22_c2a, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_29_k1p = run_xphys_stage(o_s29a, md, model_keys=["s31"], keep1_lams=[0.35], do_keep1_r225=True, allow_r1=False)

        o_a1s18_c2a, _, _ = run_c2a_multi(e_a1_s18, md, cap_frac=15.0 / 400.0)
        o_29_s18 = run_xphys_stage(o_a1s18_c2a, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_29_r1g4, _ = run_s31_r1_stage(o_29_s18, md, z_thr=1.5, min_4p_agree=4, ice_blind_only=False)
        o_29_r1bg4, _ = run_s31_r1_stage(o_29_s18, md, z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_29_r1g3, _ = run_s31_r1_stage(o_29_s18, md, z_thr=1.5, min_4p_agree=3, ice_blind_only=False)
        o_29_r1g4_12, _ = run_s31_r1_stage(o_29_s18, md, z_thr=1.2, min_4p_agree=4, ice_blind_only=False)

        p_ords_map = {
            "BASE_0531": o_base,
            "S28b_D6": o_d6,
            "S29a_A1_D6": o_s29a,
            "S31_e160_w12": o_s12,
            "S31_e160_w18": o_s18,
            "S31_e160_w25": o_s25,
            "S31_KEEP1_post35": o_k1p,
            "S31_C2a_5of5_cap15": o_c2a5,
            "S31_R1_G4_z15": o_r1g4,
            "S31_R1_BlindG4_z15": o_r1bg4,
            "S31_R1_G3_z15": o_r1g3,
            "S29a_plus_S31_e160_w15": o_29_s15,
            "S29a_plus_S31_e160_w22": o_29_s22,
            "S29a_plus_S31_KEEP1_post35": o_29_k1p,
            "S29a_plus_S31_e160w18_R1G4z15": o_29_r1g4,
            "S29a_plus_S31_e160w18_BlindG4z15": o_29_r1bg4,
            "S29a_plus_S31_e160w18_R1G3z15": o_29_r1g3,
            "S29a_plus_S31_e160w18_R1G4z12": o_29_r1g4_12,
        }
        if pname == "cb":
            ord_cb = p_ords_map
        for an in arms:
            rr_w1[pname][an] = np.array([rr_of(md[m]["lbls"], p_ords_map[an][m]) for m in mids], dtype=np.float64)

    print("\n================ WORLD 1: 100% ZERO-LEAKAGE EMBEDDED IN sanpier 0.531 ================")
    print(f"{'Arm':34s} | {'Δcb':>8s} | {'Δhard':>8s} | {'Δnp1500':>8s} | {'Δtof2k':>8s} | {'P1_w':>8s} | {'P2_w':>8s} | {'VETO':>5s}")
    print("-" * 108)
    w1_out = {}
    for an in arms:
        d_cb = float(rr_w1["cb"][an].mean() - rr_w1["cb"]["BASE_0531"].mean())
        d_hd = float(rr_w1["hard"][an].mean() - rr_w1["hard"]["BASE_0531"].mean())
        d_np = float(rr_w1["np1500"][an].mean() - rr_w1["np1500"]["BASE_0531"].mean())
        d_tf = float(rr_w1["tof2k"][an].mean() - rr_w1["tof2k"]["BASE_0531"].mean())
        wc1, wt1, wn1 = PROFILES["P1_Central"]
        wh1 = 1.0 - wc1 - wt1 - wn1
        wc2, wt2, wn2 = PROFILES["P2_HardPrivate"]
        wh2 = 1.0 - wc2 - wt2 - wn2
        p1 = wc1 * d_cb + wt1 * d_tf + wn1 * d_np + wh1 * d_hd
        p2 = wc2 * d_cb + wt2 * d_tf + wn2 * d_np + wh2 * d_hd
        v_cb = check_cb_veto(ord_cb[an], ord_cb["BASE_0531"], mdata_by_p["cb"], mids_by_p["cb"])
        w1_out[an] = dict(d_cb=round(d_cb, 5), d_hard=round(d_hd, 5), d_np1500=round(d_np, 5), d_tof2k=round(d_tf, 5), P1=round(p1, 5), P2=round(p2, 5), cb_veto=v_cb)
        print(f"{an:34s} | {d_cb:+8.5f} | {d_hd:+8.5f} | {d_np:+8.5f} | {d_tf:+8.5f} | {p1:+8.5f} | {p2:+8.5f} | {'PASS' if v_cb['VETO_CLEAN'] else 'FAIL':>5s}")

    # ==========================================================================
    # WORLD 2: np246 (246 REAL Enveda plant timsTOF NPs — 0% leak for D2, DNX & S31!)
    # ==========================================================================
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = _load_score_pq(CV42_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    v9_np = _load_score_pq(CV42_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    v7cp_np = _load_score_pq(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")

    print("\n================ WORLD 2: np246 (REAL 4P + D2/DNX + S31, 0% LEAK!) ================")
    w2_out = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = _load_score_pq(CV42_SCORES / v11_fn, "v11_cv")
        s31_np = load_score_dict(S31_SCORES / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        mids_np, mdata_np, scafs_np = [], {}, []
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            mids_np.append(ms)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if ("lib_max_c2" in g.columns and np.isfinite(g["lib_max_c2"].max())) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs_np.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            mdata_np[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s20_s2={}, s20_s3={},
                s31=s31_np.get(ms, {}),
            )

        # Evaluate 0.531 + A1 (+ S31) on this exact np246 slate!
        e_0531 = run_e160_ext(mdata_np, mids_np, lin_blind=False)
        o_0531, _, _ = run_c2a_multi(e_0531, mdata_np, cap_frac=15.0 / 400.0)
        e_a1 = run_e160_ext(mdata_np, mids_np, lin_blind=True)
        o_a1, _, _ = run_c2a_multi(e_a1, mdata_np, cap_frac=15.0 / 400.0)
        o_a1_s18_e, _, _ = run_c2a_multi(run_e160_ext(mdata_np, mids_np, lin_blind=True, extras=[("s31", 0.18)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_s18_r1g4, n_sw4 = run_s31_r1_stage(o_a1_s18_e, mdata_np, z_thr=1.5, min_4p_agree=4)
        o_a1_s18_r1g3, n_sw3 = run_s31_r1_stage(o_a1_s18_e, mdata_np, z_thr=1.5, min_4p_agree=3)
        o_a1_k1p = run_xphys_stage(o_a1, mdata_np, model_keys=["s31"], keep1_lams=[0.35], do_keep1_r225=True, allow_r1=False)
        o_a1_c2a5, _, _ = run_c2a_multi(e_a1, mdata_np, cap_frac=15.0 / 400.0, extra_keys=["s31"])

        rr_a1 = np.array([rr_of(mdata_np[m]["lbls"], o_a1[m]) for m in mids_np])
        arm_res = {}
        print(f"\n  --- Upstream Slate: {arm_name} (n={len(mids_np)}) ---")
        for lbl_k, o_cur in [
            ("0531_std", o_0531),
            ("0531_A1", o_a1),
            ("0531_A1_plus_S31_e160w18", o_a1_s18_e),
            ("0531_A1_plus_S31_KEEP1p35", o_a1_k1p),
            ("0531_A1_plus_S31_C2a5", o_a1_c2a5),
            ("0531_A1_plus_S31_e160w18_R1G4", o_a1_s18_r1g4),
            ("0531_A1_plus_S31_e160w18_R1G3", o_a1_s18_r1g3),
        ]:
            rr = np.array([rr_of(mdata_np[m]["lbls"], o_cur[m]) for m in mids_np])
            m_val = float(rr.mean())
            d_vs_a1 = float(rr.mean() - rr_a1.mean())
            w_cnt = int((rr > rr_a1 + 1e-12).sum())
            l_cnt = int((rr < rr_a1 - 1e-12).sum())
            arm_res[lbl_k] = dict(mrr25=round(m_val, 5), delta_vs_A1=round(d_vs_a1, 5), W=w_cnt, L=l_cnt)
            print(f"    {lbl_k:32s}: MRR25={m_val:.5f} | Δ_vs_A1={d_vs_a1:+.5f} ({w_cnt:2d}W/{l_cnt:2d}L)")
        w2_out[arm_name] = arm_res

    rep = {"world1_0531_embedded": w1_out, "world2_np246_0531_embedded": w2_out, "elapsed_s": round(time.time() - t0, 1)}
    (OUT_DIR / "s31_0531_embedded_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_DIR / 's31_0531_embedded_report.json'} in {rep['elapsed_s']}s")


if __name__ == "__main__":
    main()
