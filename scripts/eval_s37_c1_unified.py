#!/usr/bin/env python3
"""Unified Pure-Physics C1 Adjudicator Audit across P0 STD, P0 WEAK-ABSENT, P0 STRONG-UPSTREAM, and Shuffle Nulls.

Tests ZERO-SHORTCUT (NO in_train, NO pop, NO v66) multi-paradigm Rank-1 adjudication combining:
  - Arm A+ (ICE-blind, lib < 0.825): Same-Formula + Cross-Formula unanimous neural swap (V10,V9,CP,V11,V12,V14)
  - Arm B  (ICE-covered, lib < 0.825): Same-Formula + Cross-Formula unanimous ALL-paradigm swap (ICE,GL,V10,V9,CP,V11,V12,V14)
  - Arm B-FLG (False-Library-Guard override, lib in [0.825, 0.90)): ultra-strict unanimous ALL-paradigm swap (non-weak only or high-margin!)
  - R2-25 Upgrade: 8P H1N1 KEEP1 adding V12-XL + V14-Depth3 on non-weak!

Evaluates EVERY component + full stack on:
  1. P0 STD (30/50/20 & 35/45/20)
  2. P0 WEAK-ABSENT (Ishankarnick worst-case: weak R2-25 = 0.000!)
  3. P0 ULTRA-STRONG-UPSTREAM (base Rank-1 upgraded by v66 + 0.35*(ICE+GL) before C1 runs!)
  4. Exact Score-Shuffle Null Control (must collapse to <= 0!)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s37_c1_adjudicator"

from scripts.eval_s37_c1_adjudicator import cluster_boot_delta, eval_weighted
from scripts.eval_s37_c1_stress_test import make_weak_absent_mols
from scripts.eval_s37_p0_fidelity_and_censuses import (
    _mrr_from_order,
    _z,
    _z_nan,
    apply_c2_arm,
    replay_e160_keep1,
)


def replay_e160_8p(g: pd.DataFrame, lib_guard: float = 0.825) -> list[int]:
    n = len(g)
    base_ord = list(range(n))
    lm = float(g["lib_max"].iloc[0])
    if n < 3 or lm >= lib_guard:
        return base_ord
    f0 = str(g["formula"].iloc[0])
    forms = g["formula"].astype(str).tolist()
    ice = g["ice"].to_numpy(dtype=np.float64)
    gl = g["gl"].to_numpy(dtype=np.float64)
    v10 = g["v10_cv"].to_numpy(dtype=np.float64)
    v9 = g["v9_cv"].to_numpy(dtype=np.float64)
    cp = g["v7cp_cv"].to_numpy(dtype=np.float64)
    v11 = g["v11_cv"].to_numpy(dtype=np.float64)
    v12 = g["v12_c75"].to_numpy(dtype=np.float64)
    v14 = g["v14_bl75"].to_numpy(dtype=np.float64)

    has_i = int(np.isfinite(ice).sum()) >= 2
    has_g = int(np.isfinite(gl).sum()) >= 2
    if has_i and has_g:
        sig = 0.25 * _z(ice) + 0.25 * _z(gl) + 0.22 * _z(v10) + 0.10 * _z(v9) + 0.10 * _z(cp) + 0.08 * _z(v11)
    elif has_i:
        sig = 0.34 * _z(ice) + 0.26 * _z(v10) + 0.14 * _z(v9) + 0.14 * _z(cp) + 0.12 * _z(v11)
    elif has_g:
        sig = 0.34 * _z(gl) + 0.26 * _z(v10) + 0.14 * _z(v9) + 0.14 * _z(cp) + 0.12 * _z(v11)
    else:
        sig = 0.48 * _z(v10) + 0.22 * _z(v9) + 0.16 * _z(cp) + 0.14 * _z(v11)
    sig = sig + 0.35 * _z(v12) + 0.35 * _z(v14)

    sf_idx = [i for i in range(1, n) if forms[i] == f0]
    if len(sf_idx) < 2:
        return base_ord
    keys = {i: -math.log(1.0 + (i + 1)) + 0.50 * float(sig[i]) for i in sf_idx}
    sf_sorted = sorted(sf_idx, key=lambda i: (-keys[i], i))
    new_ord = list(base_ord)
    for sp, ci in zip(sf_idx, sf_sorted):
        new_ord[sp] = ci
    return new_ord


def apply_unified_c1(
    mols_data: dict,
    orders_in: dict,
    cfg: dict,
    shuffle_scores: bool = False,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    """Zero-shortcut, pure-physics multi-paradigm Rank-1 adjudicator."""
    rng = np.random.default_rng(seed)
    n_tot = len(mols_data)
    neural_cols = cfg["neural_cols"]  # e.g., ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_bl75"]

    props_a = []      # ICE-blind same-formula (replaces/upgrades C2 Arm A)
    props_b_sf = []   # ICE-covered same-formula
    props_cf = []     # Cross-formula (ALL polarities, lib < 0.825)
    props_flg = []    # False-library-guard [0.825, flg_hi) non-weak unanimous

    for mid, md in mols_data.items():
        lm = md["lib_max"]
        o = orders_in[mid]
        if len(o) < 2:
            continue
        g = md["df"].iloc[o].reset_index(drop=True)
        has_i = int(np.isfinite(g["ice"]).sum()) >= 2
        has_g = int(np.isfinite(g["gl"]).sum()) >= 2
        is_cov = has_i or has_g
        ig_cols = [c for c, ok in [("ice", has_i), ("gl", has_g)] if ok]
        all_cols = ig_cols + neural_cols

        zs = {}
        for c in all_cols:
            v = g[c].to_numpy(dtype=np.float64).copy()
            if shuffle_scores:
                rng.shuffle(v)
            zs[c] = _z_nan(v)

        f0 = str(g["formula"].iloc[0])

        # Helper to scan best unanimous challenger in a subset of indices
        def scan_best(cand_idxs: list[int], req_ig: bool, min_fu: float, min_ag: float):
            best = None
            for ci in cand_idxs:
                nd = [zs[c][ci] - zs[c][0] for c in neural_cols]
                if not all(np.isfinite(x) and x > 0.0 for x in nd):
                    continue
                igd = [zs[c][ci] - zs[c][0] for c in ig_cols]
                if req_ig and ig_cols and not all(np.isfinite(x) and x > 0.0 for x in igd):
                    continue
                ag = float(min(nd))
                fu = float(np.mean(igd + nd)) if (igd or nd) else -1e9
                if fu >= min_fu and ag >= min_ag:
                    key = (fu, ag)
                    if best is None or key > best[0]:
                        best = (key, ci)
            return best

        sf_cands = [ci for ci in range(1, len(g)) if str(g["formula"].iloc[ci]) == f0]
        cf_cands = [ci for ci in range(1, len(g)) if str(g["formula"].iloc[ci]) != f0]

        if lm < 0.825:
            # 1. Cross-formula check (highest precision: 93-100%!)
            if cfg.get("cf_on", False) and cf_cands and (not cfg.get("cf_nw_only", False) or not md["weak"]):
                b = scan_best(cf_cands, req_ig=True, min_fu=cfg.get("cf_min_fu", 1.2), min_ag=cfg.get("cf_min_ag", 0.1))
                if b is not None:
                    props_cf.append((b[0][0], b[0][1], mid, b[1], "CF"))
            # 2. Same-formula Arm A (ICE-blind)
            if (not is_cov) and cfg.get("arma_on", True) and sf_cands:
                b = scan_best(sf_cands, req_ig=False, min_fu=cfg.get("arma_min_fu", 0.0), min_ag=cfg.get("arma_min_ag", 0.0))
                if b is not None:
                    props_a.append((b[0][1], b[0][0], mid, b[1], "ArmA"))
            # 3. Same-formula Arm B (ICE-covered)
            if is_cov and cfg.get("armb_on", False) and sf_cands and (not cfg.get("armb_nw_only", False) or not md["weak"]):
                b = scan_best(sf_cands, req_ig=True, min_fu=cfg.get("armb_min_fu", 1.5), min_ag=cfg.get("armb_min_ag", 0.2))
                if b is not None:
                    props_b_sf.append((b[0][0], b[0][1], mid, b[1], "ArmB"))
        elif cfg.get("flg_on", False) and (0.825 <= lm < cfg.get("flg_hi", 0.90)) and (not md["weak"]):
            # 4. False-library-guard [0.825, 0.90) ultra-strict override (non-weak only!)
            cands_flg = list(range(1, len(g))) if cfg.get("flg_cf", True) else sf_cands
            b = scan_best(cands_flg, req_ig=True, min_fu=cfg.get("flg_min_fu", 1.5), min_ag=cfg.get("flg_min_ag", 0.3))
            if b is not None:
                props_flg.append((b[0][0], b[0][1], mid, b[1], "FLG"))

    # Apply caps per branch (proportional to n_tot / 400!)
    cap_a = max(1, int(round(cfg.get("arma_cap", 15) / 400.0 * n_tot)))
    cap_b = max(1, int(round(cfg.get("armb_cap", 20) / 400.0 * n_tot)))
    cap_cf = max(1, int(round(cfg.get("cf_cap", 20) / 400.0 * n_tot)))
    cap_flg = max(1, int(round(cfg.get("flg_cap", 10) / 400.0 * n_tot)))

    for L in (props_a, props_b_sf, props_cf, props_flg):
        L.sort(key=lambda x: (-x[0], -x[1]))

    # Priority order: CF -> FLG -> ArmA -> ArmB (each molecule swapped at most once!)
    chosen = {}
    for L, cp in [(props_cf, cap_cf), (props_flg, cap_flg), (props_a, cap_a), (props_b_sf, cap_b)]:
        for m1, m2, mid, ci, tag in L[:cp]:
            if mid not in chosen:
                chosen[mid] = (ci, tag, m1, m2)

    new_ords = {k: list(v) for k, v in orders_in.items()}
    aud = []
    for mid, (ci, tag, m1, m2) in chosen.items():
        o = list(new_ords[mid])
        lbl = mols_data[mid]["labels"]
        r0, k0 = _mrr_from_order(o, lbl)
        c = o.pop(ci)
        o.insert(0, c)
        new_ords[mid] = o
        r1, k1 = _mrr_from_order(o, lbl)
        aud.append(dict(mid=mid, tag=tag, cls=mols_data[mid]["true_class"], weak=mols_data[mid]["weak"], k0=k0, k1=k1, drr=r1 - r0))
    return new_ords, aud


def make_ultra_strong_orders(mols_data: dict, ord_0531: dict) -> dict:
    """Stress test: upgrade base Rank-1 first with v66 + 0.35*(ICE+GL) on lib<0.825 to mimic even stronger V66AG!"""
    out = {}
    for m, md in mols_data.items():
        o = list(ord_0531[m])
        if md["lib_max"] >= 0.825:
            out[m] = o
            continue
        g = md["df"].iloc[o].reset_index(drop=True)
        has_i = int(np.isfinite(g["ice"]).sum()) >= 2
        has_g = int(np.isfinite(g["gl"]).sum()) >= 2
        if not (has_i or has_g):
            out[m] = o
            continue
        v66 = _z(g["v66_score"].to_numpy(dtype=np.float64))
        ig = 0.5 * (_z(g["ice"].to_numpy(dtype=np.float64)) + _z(g["gl"].to_numpy(dtype=np.float64)))
        comb = v66 + 0.35 * ig
        ord2 = np.argsort(-comb, kind="mergesort").tolist()
        out[m] = [o[i] for i in ord2]
    return out


def main() -> None:
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    scaf_map = dict(zip(mols_df["ik14"].astype(str), mols_df["murcko_scaf"].astype(str)))

    mols_std = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mols_std[str(mid)] = dict(
            df=g,
            labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]),
            polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]),
            ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
        )
    cls_counts = pd.Series([v["true_class"] for v in mols_std.values()]).value_counts().to_dict()
    w30 = {m: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_std.items()}

    # Exact sanpier 0.531 baseline (pre-c2a STRAT + Arm A)
    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_std.items()}
    ord_e160_6p = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_std.items()}
    ord_strat_6p = {m: (ord_base[m] if md["weak"] else ord_e160_6p[m]) for m, md in mols_std.items()}
    ord_0531, _ = apply_c2_arm(mols_std, ord_strat_6p, arm="a", include_v12=False)

    # 8P R2-25 base (adding V12 + V14 into e160 on non-weak)
    ord_e160_8p = {m: replay_e160_8p(md["df"]) for m, md in mols_std.items()}
    ord_strat_8p = {m: (ord_base[m] if md["weak"] else ord_e160_8p[m]) for m, md in mols_std.items()}

    # Worst-case worlds
    mols_wa = make_weak_absent_mols(mols_std, ord_0531)
    ord_strong_base = make_ultra_strong_orders(mols_std, ord_strat_8p)
    ord_strong_0531, _ = apply_c2_arm(mols_std, make_ultra_strong_orders(mols_std, ord_strat_6p), arm="a", include_v12=False)

    print(f"Baselines: STD_0531={eval_weighted(mols_std, ord_0531, w30)['mrr']:.5f} | "
          f"WEAK_ABSENT_0531={eval_weighted(mols_wa, ord_0531, w30)['mrr']:.5f} | "
          f"ULTRA_STRONG_0531={eval_weighted(mols_std, ord_strong_0531, w30)['mrr']:.5f}\n", flush=True)

    n6 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_bl75"]
    n5 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75"]

    presets = [
        ("C1_V1_Conserv_NW_CF+ArmB+FLG (6P)", dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=True, armb_min_fu=0.8, armb_min_ag=0.1, armb_cap=25,
            cf_on=True, cf_nw_only=True, cf_min_fu=1.0, cf_min_ag=0.1, cf_cap=20,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.3, flg_min_ag=0.2, flg_cap=12,
        )),
        ("C1_V2_Balanced_All_CF+ArmB_m1.5+FLG (6P)", dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.2, armb_cap=25,
            cf_on=True, cf_nw_only=False, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=12,
        )),
        ("C1_V3_Balanced_All_CF+ArmB_m1.5+FLG (5P_V12only)", dict(
            neural_cols=n5, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.2, armb_cap=25,
            cf_on=True, cf_nw_only=False, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=12,
        )),
        ("C1_V4_Aggressive_All_CF+ArmB_m1.2+FLG (6P)", dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.2, armb_min_ag=0.15, armb_cap=35,
            cf_on=True, cf_nw_only=False, cf_min_fu=1.0, cf_min_ag=0.1, cf_cap=25,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.3, flg_min_ag=0.2, flg_cap=15,
        )),
    ]

    out_rows = []
    for pname, cfg in presets:
        o_new, aud = apply_unified_c1(mols_std, ord_strat_8p, cfg, shuffle_scores=False)
        o_shf, _ = apply_unified_c1(mols_std, ord_strat_8p, cfg, shuffle_scores=True)
        o_str, aud_str = apply_unified_c1(mols_std, ord_strong_base, cfg, shuffle_scores=False)

        b_std = cluster_boot_delta(mols_std, ord_0531, o_new, w30, scaf_map)
        b_wa = cluster_boot_delta(mols_wa, ord_0531, o_new, w30, scaf_map)
        b_str = cluster_boot_delta(mols_std, ord_strong_0531, o_str, w30, scaf_map)
        sh_d = eval_weighted(mols_std, o_shf, w30)["mrr"] - eval_weighted(mols_std, ord_0531, w30)["mrr"]
        r_new = eval_weighted(mols_std, o_new, w30)
        r_old = eval_weighted(mols_std, ord_0531, w30)

        # Breakdown by tag
        by_tag = {}
        for x in aud:
            t = x["tag"]
            by_tag.setdefault(t, [0, 0, 0])
            by_tag[t][0] += 1
            if x["drr"] > 0: by_tag[t][1] += 1
            elif x["drr"] < 0: by_tag[t][2] += 1
        tag_s = " ".join(f"{k}:{v[0]}({v[1]}W/{v[2]}L)" for k, v in sorted(by_tag.items()))

        print(f"=== {pname} ===", flush=True)
        print(f"  STD_P0:       {b_std['delta']:+.5f} [{b_std['ci_lo']:+.5f},{b_std['ci_hi']:+.5f}] p={b_std['p_pos']:.4f} | C1={r_new['by_class']['class1']-r_old['by_class']['class1']:+.4f} C2={r_new['by_class']['class2']-r_old['by_class']['class2']:+.4f}", flush=True)
        print(f"  WEAK_ABSENT:  {b_wa['delta']:+.5f} [{b_wa['ci_lo']:+.5f},{b_wa['ci_hi']:+.5f}] p={b_wa['p_pos']:.4f}", flush=True)
        print(f"  ULTRA_STRONG: {b_str['delta']:+.5f} [{b_str['ci_lo']:+.5f},{b_str['ci_hi']:+.5f}] p={b_str['p_pos']:.4f}", flush=True)
        print(f"  SHUFFLE_NULL: {sh_d:+.5f} | tags: {tag_s}\n", flush=True)
        out_rows.append(dict(name=pname, std=b_std, wa=b_wa, strong=b_str, shuf=sh_d, by_tag=by_tag))

    (OUT_DIR / "c1_unified_audit.json").write_text(json.dumps(out_rows, indent=2))
    print(f"Saved -> {OUT_DIR / 'c1_unified_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
