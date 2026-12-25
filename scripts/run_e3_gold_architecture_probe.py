#!/usr/bin/env python3
"""E3 Gold Architecture Probe (100% Strict Leakage-Separated Across World 1 & World 2!).

Zero-leakage rules strictly enforced:
  - World 1 (cb, hard, np1500, tof2k): 0% leak for 4P, 2xS20, S22-NP384, 2xS31 (NO D2/DNX downstream on World 1!).
  - World 2 (np246_{base, d2, d2_05dnx}): 0% leak for 4P, S22-NP384, 2xS31, D2, DNX (ZERO S20 used on np246!).
  - Frozen rulers (`cv42_manifest.json`, `cv50_top25_slates.parquet`) SHA-256 verified untouched.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import cv42_calibrated_ruler_v2 as cv42
import eval_s31_2seed_ensemble as e2s
from run_e2_multifamily_rankmatch_matrix import (
    CV42_MANIFEST,
    CV42_SCORES,
    CV50_SLATES,
    EXPECTED_CV42_SHA,
    EXPECTED_CV50_SHA,
    JN_SCORES,
    PROFILES,
    S20_S2_DIR,
    S20_S3_DIR,
    S31_ROOT,
    TOF_JN_SCORES,
    _build_arm_25_df,
    _col_dict,
    _load_score_pq,
    check_cb_veto,
    cluster_boot_ci,
    cv3,
    family_avg_dict,
    load_score_dict,
    murcko_scaf,
    rr_vec,
    run_c2a_multi,
    run_e160_ext,
    sha256_file,
    transform_dict,
    z_c2,
)

OUT_DIR = ROOT / "experiments/s31_research_1208"


def prof_w(ds_map: dict[str, float], prof_name: str) -> float:
    wc, wt, wn = PROFILES[prof_name]
    wh = 1.0 - wc - wt - wn
    return wc * ds_map["cb"] + wt * ds_map["tof2k"] + wn * ds_map["np1500"] + wh * ds_map["hard"]


def run_d6_general(
    orders: dict[str, list[int]],
    mdata: dict[str, dict],
    *,
    model_keys: list[str],
    min_raw: float = 0.40,
    raw_gap: float = 0.06,
    z_thr: float = 1.50,
    min_4p_agree: int = 4,
    top_k: int = 10,
    lib_guard: float = 0.825,
    mode: str = "unanimous",  # "unanimous" | "mean_z_min_raw" | "2of3"
    extra_agree_keys: list[str] | None = None,
    ice_blind_only: bool = False,
) -> tuple[dict[str, list[int]], int]:
    """Generalized D6 forward-physics R1 swap with strict guardrails."""
    out = {}
    n_fired = 0
    extra_agree_keys = extra_agree_keys or []
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        if md["lib_max"] >= lib_guard or len(ord_idx) < 2:
            out[mid] = list(ord_idx)
            continue
        if ice_blind_only and (md["has_ice"] or md["has_gl"]):
            out[mid] = list(ord_idx)
            continue
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        lead, fl = L[0], F[0]
        ms_dicts = [md.get(k, {}) for k in model_keys]
        if any(not d for d in ms_dicts):
            out[mid] = list(ord_idx)
            continue
        r0s = [d.get(lead) for d in ms_dicts]
        if any(v is None or not math.isfinite(v) for v in r0s):
            out[mid] = list(ord_idx)
            continue
        zs = [z_c2(L, d) for d in ms_dicts]
        if any(lead not in z or not math.isfinite(z[lead]) for z in zs):
            out[mid] = list(ord_idx)
            continue

        N4 = md["n4"]
        rl4 = [d.get(lead) for d in N4]
        ex_dicts = [md.get(k, {}) for k in extra_agree_keys]
        ex0s = [d.get(lead) for d in ex_dicts]

        best = None
        for pos in range(1, min(top_k, len(L))):
            if F[pos] != fl:
                continue
            c = L[pos]
            rcs = [d.get(c) for d in ms_dicts]
            if any(v is None or not math.isfinite(v) for v in rcs):
                continue
            if any(c not in z or not math.isfinite(z[c]) for z in zs):
                continue
            dzs = [z[c] - z[lead] for z in zs]
            drs = [rc - r0 for rc, r0 in zip(rcs, r0s)]

            ok = False
            if mode == "unanimous":
                ok = all(rc >= min_raw and dr >= raw_gap and dz >= z_thr for rc, dr, dz in zip(rcs, drs, dzs))
                sc = min(dzs)
            elif mode == "mean_z_min_raw":
                # All models must agree in sign (dr > 0), mean raw/gap/dz pass threshold
                ok = (
                    all(dr > 0.0 and dz > 0.5 for dr, dz in zip(drs, dzs))
                    and float(np.mean(rcs)) >= min_raw
                    and float(np.mean(drs)) >= raw_gap
                    and float(np.mean(dzs)) >= z_thr
                )
                sc = float(np.mean(dzs))
            elif mode == "2of3":
                # At least 2 of 3 pass full bar, and 3rd agrees in sign (dr > 0)
                n_pass = sum(1 for rc, dr, dz in zip(rcs, drs, dzs) if rc >= min_raw and dr >= raw_gap and dz >= z_thr)
                ok = (n_pass >= 2) and all(dr > 0.0 for dr in drs)
                sc = float(np.mean(dzs))
            if not ok:
                continue

            # Extra family sign agreement if requested
            ex_ok = True
            for ed, e0 in zip(ex_dicts, ex0s):
                ec = ed.get(c)
                if e0 is None or ec is None or not (math.isfinite(e0) and math.isfinite(ec)) or ec <= e0:
                    ex_ok = False
                    break
            if not ex_ok:
                continue

            n_ag = sum(
                1 for d4, v0 in zip(N4, rl4)
                if d4.get(c) is not None and v0 is not None and math.isfinite(d4.get(c)) and math.isfinite(v0) and d4.get(c) > v0
            )
            if n_ag < min_4p_agree:
                continue
            if best is None or sc > best[0]:
                best = (sc, pos)
        if best is not None:
            p = best[1]
            out[mid] = [ord_idx[p], ord_idx[0]] + [ord_idx[j] for j in range(1, len(ord_idx)) if j != p]
            n_fired += 1
        else:
            out[mid] = list(ord_idx)
    return out, n_fired


def run_secondary_r1_if_unmoved(
    orders_after: dict[str, list[int]],
    orders_before: dict[str, list[int]],
    mdata: dict[str, dict],
    *,
    model_keys: tuple[str, ...],
    z_thr: float = 1.50,
    min_4p_agree: int = 4,
    extra_agree_keys: list[str] | None = None,
    top_k: int = 10,
    lib_guard: float = 0.825,
    ice_blind_only: bool = True,
) -> tuple[dict[str, list[int]], int]:
    """Secondary R1 adjudicator that ONLY runs on molecules NOT already rewritten by D6/C2a!"""
    out = {}
    n_fired = 0
    extra_agree_keys = extra_agree_keys or []
    for mid, cur in orders_after.items():
        if cur[0] != orders_before[mid][0]:
            out[mid] = list(cur)
            continue
        md = mdata[mid]
        if md["lib_max"] >= lib_guard or len(cur) < 2:
            out[mid] = list(cur)
            continue
        if ice_blind_only and (md["has_ice"] or md["has_gl"]):
            out[mid] = list(cur)
            continue
        L = [md["smis"][i] for i in cur[:25]]
        F = [md["fms"][i] for i in cur[:25]]
        lead, fl = L[0], F[0]
        ms_dicts = [md.get(k, {}) for k in model_keys]
        if any(not d for d in ms_dicts):
            out[mid] = list(cur)
            continue
        zs = [z_c2(L, d) for d in ms_dicts]
        if any(lead not in z or not math.isfinite(z[lead]) for z in zs):
            out[mid] = list(cur)
            continue
        N4 = md["n4"]
        rl4 = [d.get(lead) for d in N4]
        ex_dicts = [md.get(k, {}) for k in extra_agree_keys]
        ex0s = [d.get(lead) for d in ex_dicts]

        best = None
        for pos in range(1, min(top_k, len(L))):
            if F[pos] != fl:
                continue
            c = L[pos]
            if any(c not in z or not math.isfinite(z[c]) for z in zs):
                continue
            dzs = [z[c] - z[lead] for z in zs]
            if min(dzs) < z_thr:
                continue
            ex_ok = True
            for ed, e0 in zip(ex_dicts, ex0s):
                ec = ed.get(c)
                if e0 is None or ec is None or not (math.isfinite(e0) and math.isfinite(ec)) or ec <= e0:
                    ex_ok = False
                    break
            if not ex_ok:
                continue
            n_ag = sum(
                1 for d4, v0 in zip(N4, rl4)
                if d4.get(c) is not None and v0 is not None and math.isfinite(d4.get(c)) and math.isfinite(v0) and d4.get(c) > v0
            )
            if n_ag < min_4p_agree:
                continue
            sc = float(np.mean(dzs))
            if best is None or sc > best[0]:
                best = (sc, pos)
        if best is not None:
            p = best[1]
            out[mid] = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
            n_fired += 1
        else:
            out[mid] = list(cur)
    return out, n_fired


def run_d6_first_single_rewrite(
    e_orders: dict[str, list[int]],
    mdata: dict[str, dict],
    *,
    d6_kwargs: dict,
    c2a_cap_frac: float = 15.0 / 400.0,
    c2a_extra_keys: list[str] | None = None,
    sec_kwargs: dict | None = None,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Strict <=1 rewrite/mol with PRIORITY #1 = D6, PRIORITY #2 = C2a, PRIORITY #3 = Secondary (e.g. S31/D2DNX)."""
    o_d6, n_d6 = run_d6_general(e_orders, mdata, **d6_kwargs)
    o_c2, _, _ = run_c2a_multi(e_orders, mdata, cap_frac=c2a_cap_frac, extra_keys=c2a_extra_keys or [])
    out = {}
    cnt = dict(d6=0, c2a=0, sec=0)
    for m, orig in e_orders.items():
        if o_d6[m][0] != orig[0]:
            out[m] = o_d6[m]
            cnt["d6"] += 1
        elif o_c2[m][0] != orig[0]:
            out[m] = o_c2[m]
            cnt["c2a"] += 1
        else:
            out[m] = list(orig)
    if sec_kwargs is not None:
        out, n_sec = run_secondary_r1_if_unmoved(out, e_orders, mdata, **sec_kwargs)
        cnt["sec"] = n_sec
    return out, cnt


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    # ==========================================================================
    # PART 1: WORLD 1 (100% ZERO-LEAKAGE FOR 4P, 2xS20, S22-NP384, 2xS31)
    # ==========================================================================
    panels_raw = cv3.load_base_panels()
    s22_map = dict(
        cb=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )
    w1_md, w1_mids = {}, {}
    for pname, has_icegl, sdir in [("cb", True, JN_SCORES), ("tof2k", False, TOF_JN_SCORES), ("np1500", False, JN_SCORES), ("hard", False, JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_d = s22_map[pname]
        s42_l = load_score_dict(S31_ROOT / "eval_scores" / f"{pname}_s31_scores.parquet", ("s31_logit",))
        s13_b = load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{pname}_s31_scores.parquet", ("s31_logit",))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, md = [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            dx2, dx3, dx22 = s20_s2.get(ms, {}), s20_s3.get(ms, {}), s22_d.get(ms, {})
            d42, d13 = s42_l.get(ms, {}), s13_b.get(ms, {})
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=dx2, s20_s3=dx3, s22=dx22, s42_l=d42, s13_b=d13,
                f_s20_p=family_avg_dict(smis, [dx2, dx3], "probit"),
                f_x3_p=family_avg_dict(smis, [dx2, dx3, dx22], "probit"),
                f_x3_z=family_avg_dict(smis, [dx2, dx3, dx22], "raw_z"),
                f_s31_p=family_avg_dict(smis, [d42, d13], "probit"),
                f_s31_z=family_avg_dict(smis, [d42, d13], "raw_z"),
            )
        w1_md[pname], w1_mids[pname] = md, mids

    def eval_w1_arms(arm_builders):
        rr_w1 = {p: {} for p in ("cb", "hard", "np1500", "tof2k")}
        ord_cb = {}
        for pname in ("cb", "hard", "np1500", "tof2k"):
            md, mids = w1_md[pname], w1_mids[pname]
            e_std = run_e160_ext(md, mids, lin_blind=False)
            e_a1 = run_e160_ext(md, mids, lin_blind=True)
            e_r2_x3 = run_e160_ext(md, mids, lin_blind=True, extras=[("f_x3_p", 0.15)])
            e_r2_sx = run_e160_ext(md, mids, lin_blind=True, extras=[("f_s31_p", 0.16), ("f_x3_p", 0.12)])
            e_r2_s20 = run_e160_ext(md, mids, lin_blind=True, extras=[("f_s31_p", 0.16), ("f_s20_p", 0.12)])
            ctx = dict(md=md, mids=mids, e_std=e_std, e_a1=e_a1, e_r2_x3=e_r2_x3, e_r2_sx=e_r2_sx, e_r2_s20=e_r2_s20)
            for name, fn in arm_builders:
                oo = fn(ctx)
                rr_w1[pname][name] = rr_vec(oo, md, mids)
                if pname == "cb":
                    ord_cb[name] = oo
        ds_s30a = {p: float((rr_w1[p]["S30a_A1_D6(2xS20)"] - rr_w1[p]["BASE_0531"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1_s30a, p2_s30a = prof_w(ds_s30a, "P1_Central"), prof_w(ds_s30a, "P2_HardPrivate")
        print("\n================ E3 WORLD 1 (100% ZERO-LEAK: 4P + 2xS20 + S22-NP + 2xS31) ================", flush=True)
        print(f"{'Arm':38s} | {'d_cb':>8s} | {'d_hard':>8s} | {'d_np15':>8s} | {'d_tof2k':>8s} | {'P1':>8s} | {'P2':>8s} | {'dP1_S30a':>8s} | {'dP2_S30a':>8s} | VETO", flush=True)
        print("-" * 134, flush=True)
        res = {}
        for name, _ in arm_builders:
            ds = {p: float((rr_w1[p][name] - rr_w1[p]["BASE_0531"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
            p1, p2 = prof_w(ds, "P1_Central"), prof_w(ds, "P2_HardPrivate")
            veto = check_cb_veto(ord_cb[name], ord_cb["BASE_0531"], w1_md["cb"], w1_mids["cb"])
            res[name] = dict(d_cb=round(ds["cb"],5), d_hard=round(ds["hard"],5), d_np1500=round(ds["np1500"],5), d_tof2k=round(ds["tof2k"],5),
                             P1=round(p1,5), P2=round(p2,5), dP1_S30a=round(p1-p1_s30a,5), dP2_S30a=round(p2-p2_s30a,5), veto=veto["VETO_CLEAN"])
            print(f"{name:38s} | {ds['cb']:+8.5f} | {ds['hard']:+8.5f} | {ds['np1500']:+8.5f} | {ds['tof2k']:+8.5f} | {p1:+8.5f} | {p2:+8.5f} | {p1-p1_s30a:+8.5f} | {p2-p2_s30a:+8.5f} | {'PASS' if veto['VETO_CLEAN'] else 'FAIL'}", flush=True)
        return res

    w1_arms = [
        ("BASE_0531", lambda c: run_c2a_multi(c["e_std"], c["md"])[0]),
        ("S30a_A1_D6(2xS20)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3"])[0]),
        # D6 upgrades on top of A1+C2a4
        ("D6_S22_only", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s22"])[0]),
        ("D6_3xXPhys_Unan", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="unanimous")[0]),
        ("D6_3xXPhys_MeanZ", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw")[0]),
        ("D6_3xXPhys_2of3", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="2of3")[0]),
        ("D6_3xXPhys_MeanZ_raw30_k25", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw", min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
        ("D6_3xXPhys_Unan_raw30_k25", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="unanimous", min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
        ("D6_3xXPhys_Unan_4P3of4_z18", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="unanimous", min_raw=0.40, raw_gap=0.06, z_thr=1.80, min_4p_agree=3)[0]),
        ("D6_2xS20_raw30_k25", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3"], mode="unanimous", min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
        # C2a-5X -> D6
        ("C2a5X_Cap30_then_D6(2xS20)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"], cap_frac=30.0/400.0, extra_keys=["f_x3_z"])[0], c["md"], model_keys=["s20_s2", "s20_s3"])[0]),
        ("C2a5X_Cap30_then_D6(3xX_MeanZ)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"], cap_frac=30.0/400.0, extra_keys=["f_x3_z"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw")[0]),
        ("R2(SXp)+C2a5X_Cap30+D6(3xX_MeanZ)", lambda c: run_d6_general(run_c2a_multi(c["e_r2_sx"], c["md"], cap_frac=30.0/400.0, extra_keys=["f_x3_z"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw")[0]),
        # Priority #1 D6 -> Priority #2 C2a -> Priority #3 S31 (STRICT 1 REWRITE, D6 PROTECTED!)
        ("P1_D6(2xS20)_P2_C2a4_P3_S31X", lambda c: run_d6_first_single_rewrite(c["e_r2_sx"], c["md"], d6_kwargs=dict(model_keys=["s20_s2", "s20_s3"]), c2a_cap_frac=15.0/400.0, sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
        ("P1_D6(3xX_MeanZ)_P2_C2a4_P3_S31X", lambda c: run_d6_first_single_rewrite(c["e_r2_sx"], c["md"], d6_kwargs=dict(model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw"), c2a_cap_frac=15.0/400.0, sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
        ("P1_D6(3xX_MeanZ)_P2_C2a5X_P3_S31X", lambda c: run_d6_first_single_rewrite(c["e_r2_sx"], c["md"], d6_kwargs=dict(model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw"), c2a_cap_frac=30.0/400.0, c2a_extra_keys=["f_x3_z"], sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
        ("P1_D6(3xX_r30k25)_P2_C2a5X_P3_S31X", lambda c: run_d6_first_single_rewrite(c["e_r2_sx"], c["md"], d6_kwargs=dict(model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw", min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25), c2a_cap_frac=30.0/400.0, c2a_extra_keys=["f_x3_z"], sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
        ("P1_D6(3xX_r30k25)_P2_C2a4_P3_S31X", lambda c: run_d6_first_single_rewrite(c["e_r2_sx"], c["md"], d6_kwargs=dict(model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw", min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25), c2a_cap_frac=15.0/400.0, sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
        # Also C2a4 -> D6 -> S31_if_unmoved (exact S30a backbone + S31 only where BOTH C2a4 and D6 were silent!)
        ("S30a_then_S31X_if_unmoved", lambda c: run_secondary_r1_if_unmoved(run_d6_general(run_c2a_multi(c["e_r2_sx"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3"])[0], c["e_r2_sx"], c["md"], model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"])[0]),
        ("R2SX_C2a4_D6(3xX_r30k25)_S31X_rem", lambda c: run_secondary_r1_if_unmoved(run_d6_general(run_c2a_multi(c["e_r2_sx"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22"], mode="mean_z_min_raw", min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0], c["e_r2_sx"], c["md"], model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"])[0]),
    ]
    w1_res = eval_w1_arms(w1_arms)

    # ==========================================================================
    # PART 2: WORLD 2 np246 (100% TRUE ZERO-LEAKAGE — ZERO S20 USED!!)
    # Models: 4P + S22-NP384 + 2xS31 + D2 + DNX (+ shuf_dnx null check!)
    # ==========================================================================
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))

    w2_res = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = load_score_dict(CV42_SCORES / v11_fn, ("v11_cv",))
        s42_l = load_score_dict(S31_ROOT / "eval_scores" / f"{arm_name}_s31_scores.parquet", ("s31_logit",))
        s13_b = load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{arm_name}_s31_scores.parquet", ("s31_logit",))
        mids, scafs, md = [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(dtype=np.float64)))
            dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(dtype=np.float64)))
            shuf_dnx_d = dict(zip(smis, g["shuf_dnx_z"].to_numpy(dtype=np.float64)))
            dx22 = s22_np.get(ms, {})
            d42, d13 = s42_l.get(ms, {}), s13_b.get(ms, {})
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s22=dx22, d2=d2_d, dnx=dnx_d, shuf_dnx=shuf_dnx_d, s42_l=d42, s13_b=d13,
                f_x3_p=transform_dict(smis, dx22, "probit"),
                f_x3_z=transform_dict(smis, dx22, "raw_z"),
                f_s31_p=family_avg_dict(smis, [d42, d13], "probit"),
                f_s31_z=family_avg_dict(smis, [d42, d13], "raw_z"),
                f_d2dnx_z=family_avg_dict(smis, [d2_d, dnx_d], "raw_z"),
                f_d2dnx_p=family_avg_dict(smis, [d2_d, dnx_d], "probit"),
            )
        scafs = np.asarray(scafs)
        e_std = run_e160_ext(md, mids, lin_blind=False)
        e_a1 = run_e160_ext(md, mids, lin_blind=True)
        e_r2_sx = run_e160_ext(md, mids, lin_blind=True, extras=[("f_s31_p", 0.16), ("f_x3_p", 0.12)])
        e_r2_d2 = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
        e_r2_d2p = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_p", 0.30)])
        e_r2_d2_sx = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30), ("f_x3_p", 0.12), ("f_s31_p", 0.12)])
        e_r2_d2_x = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30), ("f_x3_p", 0.15)])
        e_r2_shuf = run_e160_ext(md, mids, lin_blind=True, extras=[("shuf_dnx", 0.30)])

        w2_arms = [
            ("0531_std", run_c2a_multi(e_std, md)[0]),
            ("0531_A1", run_c2a_multi(e_a1, md)[0]),
            ("A1_D6(S22_std)", run_d6_general(run_c2a_multi(e_a1, md)[0], md, model_keys=["s22"])[0]),
            ("A1_D6(S22_r30_k25)", run_d6_general(run_c2a_multi(e_a1, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
            ("A1_D6(S22_4P3of4_z18)", run_d6_general(run_c2a_multi(e_a1, md)[0], md, model_keys=["s22"], min_raw=0.40, raw_gap=0.06, z_thr=1.80, min_4p_agree=3)[0]),
            # Priority #1 D6 -> P2 C2a -> P3 S31 (NO D2/DNX downstream)
            ("P1_D6(S22)_P2_C2a4_P3_S31X", run_d6_first_single_rewrite(e_r2_sx, md, d6_kwargs=dict(model_keys=["s22"]), c2a_cap_frac=15.0/400.0, sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
            ("P1_D6(S22_r30k25)_P2_C2a4_P3_S31X", run_d6_first_single_rewrite(e_r2_sx, md, d6_kwargs=dict(model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25), c2a_cap_frac=15.0/400.0, sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
            ("P1_D6(S22_r30k25)_P2_C2a5X_P3_S31X", run_d6_first_single_rewrite(e_r2_sx, md, d6_kwargs=dict(model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25), c2a_cap_frac=30.0/400.0, c2a_extra_keys=["f_x3_z"], sec_kwargs=dict(model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"]))[0]),
            ("R2SX_C2a4_D6(S22_r30k25)_S31X_rem", run_secondary_r1_if_unmoved(run_d6_general(run_c2a_multi(e_r2_sx, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0], e_r2_sx, md, model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"])[0]),
            # Axis 2: FREE D2+DNX downstream reuse (already in S30a! 0% leak on np246!)
            ("R2(D2DNXz30)_C2a4_D6(S22_std)", run_d6_general(run_c2a_multi(e_r2_d2, md)[0], md, model_keys=["s22"])[0]),
            ("R2(D2DNXp30)_C2a4_D6(S22_std)", run_d6_general(run_c2a_multi(e_r2_d2p, md)[0], md, model_keys=["s22"])[0]),
            ("R2(D2DNXz30)_C2a4_D6(S22_r30k25)", run_d6_general(run_c2a_multi(e_r2_d2, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
            ("R2(D2DNX+Xp)_C2a4_D6(S22_r30k25)", run_d6_general(run_c2a_multi(e_r2_d2_x, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
            ("R2(D2DNX+SXp)_C2a4_D6(S22_r30k25)", run_d6_general(run_c2a_multi(e_r2_d2_sx, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0]),
            ("R2(D2DNX+X)_P1D6(S22)_P2C2a4_P3D2X", run_d6_first_single_rewrite(e_r2_d2_x, md, d6_kwargs=dict(model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25), c2a_cap_frac=15.0/400.0, sec_kwargs=dict(model_keys=("d2", "dnx"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"], top_k=25))[0]),
            ("R2(D2DNX+X)_C2a4_D6(S22)_D2Xrem", run_secondary_r1_if_unmoved(run_d6_general(run_c2a_multi(e_r2_d2_x, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0], e_r2_d2_x, md, model_keys=("d2", "dnx"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"], top_k=25)[0]),
            ("R2(D2DNX+SX)_C2a4_D6(S22)_D2Xrem", run_secondary_r1_if_unmoved(run_d6_general(run_c2a_multi(e_r2_d2_sx, md)[0], md, model_keys=["s22"], min_raw=0.30, raw_gap=0.05, z_thr=1.50, top_k=25)[0], e_r2_d2_sx, md, model_keys=("d2", "dnx"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x3_z"], top_k=25)[0]),
            ("NULL_R2(SHUF_DNX)_C2a4_D6(S22)", run_d6_general(run_c2a_multi(e_r2_shuf, md)[0], md, model_keys=["s22"])[0]),
        ]

        rr_ref = rr_vec(dict(w2_arms)["A1_D6(S22_std)"], md, mids)
        rr_a1 = rr_vec(dict(w2_arms)["0531_A1"], md, mids)
        w2_res[arm_name] = {}
        print(f"\n=== E3 WORLD 2 TRUE ZERO-LEAK {arm_name} (Ref = A1_D6(S22_std) = {rr_ref.mean():.5f}) ===", flush=True)
        print(f"  {'Arm':38s} | {'MRR25':>7s} | {'d_A1':>8s} | {'d_RefS22':>8s} | {'CI95_vs_RefS22':>21s} | {'p>0':>5s}", flush=True)
        print("  " + "-" * 102, flush=True)
        for nm, oo in w2_arms:
            rr = rr_vec(oo, md, mids)
            ci = cluster_boot_ci(rr - rr_ref, scafs, n_boot=5000, seed=42)
            w2_res[arm_name][nm] = dict(mrr=round(float(rr.mean()),5), d_A1=round(float(rr.mean()-rr_a1.mean()),5), d_ref=round(float(rr.mean()-rr_ref.mean()),5), ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]])
            print(f"  {nm:38s} | {rr.mean():.5f} | {rr.mean()-rr_a1.mean():+8.5f} | {rr.mean()-rr_ref.mean():+8.5f} | [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] | {ci['p_gt_0']:.3f}", flush=True)

    (OUT_DIR / "e3_gold_architecture_probe.json").write_text(json.dumps(dict(w1=w1_res, w2=w2_res, elapsed_s=round(time.time()-t0, 1)), indent=2))
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    print(f"\n=== E3 GOLD PROBE COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
