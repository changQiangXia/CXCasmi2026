#!/usr/bin/env python3
"""Complete S37 Component-by-Component Additive Ablation & Multi-Ruler Audit (100% CPU, Pure Physics).

Fixes ALL subtleties caught by adversarial forensics:
  1) Strict `metric_key` (cand_key) dedup: never swap a tautomer/stereoisomer of Rank-1!
  2) Strict exact-mass precursor guard (`|exact_mass - q_nm| <= 5.0 ppm`) on Cross-Formula (CF) & FLG!
  3) Strict `ICE+GL` coverage gate on FLG (`has_i and has_g` REQUIRED — never fires ICE-blind!)
     and explicit comparison of CF on ICE-covered vs ICE-blind!
  4) Component-by-component additive ladder from exact `sanpier 0.531` across ALL worlds:
       - P0 STD (w30_50_20 & w35_45_20) + Class-1 / Class-2 / Weak / NW breakdown
       - P0 WEAK_ABSENT (Ishankarnick worst-case)
       - P0 ULTRA_STRONG (stronger upstream v66+0.35*IG)
       - P0 SHUFFLE_NULL
       - np246 STRICT_0LEAK_202 (+ SHUFFLE_NULL)
       - CV5.0 (n=1,097, 5 Murcko-disjoint folds) V12 + V14 verification!
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.eval_s37_c1_adjudicator import cluster_boot_delta, eval_weighted
from scripts.eval_s37_c1_stress_test import make_weak_absent_mols
from scripts.eval_s37_c1_unified import make_ultra_strong_orders, replay_e160_8p
from scripts.eval_s37_p0_fidelity_and_censuses import _mrr_from_order, _z, _z_nan, apply_c2_arm, replay_e160_keep1
import scripts.run_s32_cdx_prelock_audit as pa

RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s37_c1_adjudicator"
JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def apply_s37_c1(
    mols_data: dict,
    orders_in: dict,
    cfg: dict,
    shuffle_scores: bool = False,
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    """Production-faithful S37 Unified Pure-Physics Multi-Paradigm Rank-1 Adjudicator."""
    rng = np.random.default_rng(seed)
    n_tot = len(mols_data)
    neural_cols = cfg["neural_cols"]
    cf_ppm_max = float(cfg.get("cf_ppm_max", 5.0))

    props_a, props_b, props_cf, props_flg = [], [], [], []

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
        k0_key = str(g["cand_key"].iloc[0]) if "cand_key" in g.columns else str(g["smiles"].iloc[0])
        q_nm = float(md.get("q_nm", np.nan))
        masses = g["exact_mass"].to_numpy(dtype=np.float64)
        if np.isfinite(q_nm) and q_nm > 1.0:
            ppms = np.abs(masses - q_nm) / q_nm * 1e6
        else:
            ppms = np.zeros(len(g), dtype=np.float64)

        def scan_best(cand_idxs: list[int], req_ig: bool, req_both_ig: bool, min_fu: float, min_ag: float):
            if req_both_ig and not (has_i and has_g):
                return None
            if req_ig and not is_cov:
                return None
            best = None
            for ci in cand_idxs:
                ck = str(g["cand_key"].iloc[ci]) if "cand_key" in g.columns else str(g["smiles"].iloc[ci])
                if ck == k0_key:
                    continue  # Never swap same metric_key (tautomer/stereoisomer of leader!)
                nd = [zs[c][ci] - zs[c][0] for c in neural_cols]
                if not all(np.isfinite(x) and x > 0.0 for x in nd):
                    continue
                igd = [zs[c][ci] - zs[c][0] for c in ig_cols]
                if (req_ig or req_both_ig) and not all(np.isfinite(x) and x > 0.0 for x in igd):
                    continue
                ag = float(min(nd))
                fu = float(np.mean((igd if (req_ig or req_both_ig) else []) + nd))
                if fu >= min_fu and ag >= min_ag:
                    key = (fu, ag)
                    if best is None or key > best[0]:
                        best = (key, ci)
            return best

        sf_cands = [ci for ci in range(1, len(g)) if str(g["formula"].iloc[ci]) == f0]
        cf_cands = [
            ci for ci in range(1, len(g))
            if str(g["formula"].iloc[ci]) != f0 and ppms[ci] <= cf_ppm_max
        ]

        if lm < 0.825:
            # 1. Cross-Formula <= 5 ppm
            if cfg.get("cf_on", False) and cf_cands and (not cfg.get("cf_nw_only", False) or not md["weak"]):
                cf_req_ig = bool(cfg.get("cf_req_ig", True))
                b = scan_best(
                    cf_cands, req_ig=cf_req_ig, req_both_ig=False,
                    min_fu=cfg.get("cf_min_fu", 1.2), min_ag=cfg.get("cf_min_ag", 0.15),
                )
                if b is None and (not is_cov) and cfg.get("cf_allow_blind_strict", False):
                    # Optional ultra-strict ICE-blind CF: must also improve mass error & huge neural margin
                    cf_blind = [ci for ci in cf_cands if ppms[ci] <= 5.0 and ppms[ci] + 2.0 < ppms[0]]
                    b = scan_best(cf_blind, req_ig=False, req_both_ig=False, min_fu=1.8, min_ag=0.35)
                if b is not None:
                    props_cf.append((b[0][0], b[0][1], mid, b[1], "CF"))

            # 2. Same-Formula Arm A (ICE-blind)
            if (not is_cov) and cfg.get("arma_on", True) and sf_cands:
                b = scan_best(
                    sf_cands, req_ig=False, req_both_ig=False,
                    min_fu=cfg.get("arma_min_fu", 0.0), min_ag=cfg.get("arma_min_ag", 0.0),
                )
                if b is not None:
                    props_a.append((b[0][1], b[0][0], mid, b[1], "ArmA"))

            # 3. Same-Formula Arm B (ICE-covered)
            if is_cov and cfg.get("armb_on", False) and sf_cands and (not cfg.get("armb_nw_only", False) or not md["weak"]):
                b = scan_best(
                    sf_cands, req_ig=True, req_both_ig=bool(cfg.get("armb_both_ig", False)),
                    min_fu=cfg.get("armb_min_fu", 1.5), min_ag=cfg.get("armb_min_ag", 0.20),
                )
                if b is not None:
                    props_b.append((b[0][0], b[0][1], mid, b[1], "ArmB"))

        elif cfg.get("flg_on", False) and (0.825 <= lm < cfg.get("flg_hi", 0.90)) and (not md["weak"]):
            # 4. Strict 8-model FLG [0.825, 0.90): MUST have BOTH ICE & GL + ppm<=5 on CF!
            cands_flg = [
                ci for ci in range(1, len(g))
                if (str(g["formula"].iloc[ci]) == f0) or (ppms[ci] <= cf_ppm_max)
            ]
            b = scan_best(
                cands_flg, req_ig=True, req_both_ig=True,
                min_fu=cfg.get("flg_min_fu", 1.4), min_ag=cfg.get("flg_min_ag", 0.25),
            )
            if b is not None:
                props_flg.append((b[0][0], b[0][1], mid, b[1], "FLG"))

    cap_a = max(1, int(round(cfg.get("arma_cap", 15) / 400.0 * n_tot)))
    cap_b = max(1, int(round(cfg.get("armb_cap", 25) / 400.0 * n_tot)))
    cap_cf = max(1, int(round(cfg.get("cf_cap", 20) / 400.0 * n_tot)))
    cap_flg = max(1, int(round(cfg.get("flg_cap", 10) / 400.0 * n_tot)))

    for L in (props_a, props_b, props_cf, props_flg):
        L.sort(key=lambda x: (-x[0], -x[1]))

    chosen = {}
    for L, cp in [(props_cf, cap_cf), (props_flg, cap_flg), (props_a, cap_a), (props_b, cap_b)]:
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


def main() -> None:
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    q_nm_map = dict(zip(mols_df["ik14"].astype(str), mols_df["q_nm"].astype(float)))
    scaf_map = dict(zip(mols_df["ik14"].astype(str), mols_df["murcko_scaf"].astype(str)))

    mols_std = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mols_std[str(mid)] = dict(
            df=g, labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]), polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]), ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]), q_nm=float(q_nm_map.get(str(mid), np.nan)),
        )
    cls_counts = pd.Series([v["true_class"] for v in mols_std.values()]).value_counts().to_dict()
    w30 = {m: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_std.items()}
    w35 = {m: {"class1": 0.35, "class2": 0.45, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_std.items()}

    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_std.items()}
    ord_e160_6p = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_std.items()}
    ord_strat_6p = {m: (ord_base[m] if md["weak"] else ord_e160_6p[m]) for m, md in mols_std.items()}
    ord_0531, _ = apply_c2_arm(mols_std, ord_strat_6p, arm="a", include_v12=False)

    ord_e160_8p = {m: replay_e160_8p(md["df"]) for m, md in mols_std.items()}
    ord_strat_8p = {m: (ord_base[m] if md["weak"] else ord_e160_8p[m]) for m, md in mols_std.items()}

    mols_wa = make_weak_absent_mols(mols_std, ord_0531)
    ord_str_0531, _ = apply_c2_arm(mols_std, make_ultra_strong_orders(mols_std, ord_strat_6p), arm="a", include_v12=False)

    n6 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_bl75"]

    ladder = [
        ("S0_8P_R2-25 + ArmA_6P (STRAT kept)", ord_strat_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15, armb_on=False, cf_on=False, flg_on=False,
        )),
        ("S1_8P_R2-25_ALL (no STRAT revert) + ArmA_6P", ord_e160_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15, armb_on=False, cf_on=False, flg_on=False,
        )),
        ("S2_S0 + ArmB_NW_only (6P+IG, m1.0)", ord_strat_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=True, armb_min_fu=1.0, armb_min_ag=0.15, armb_cap=20,
            cf_on=False, flg_on=False,
        )),
        ("S3_S0 + ArmB_ALL (6P+IG, m1.5, cap25)", ord_strat_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.20, armb_cap=25,
            cf_on=False, flg_on=False,
        )),
        ("S4_S3 + CF_5ppm_IGcov (m1.2, cap20)", ord_strat_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.20, armb_cap=25,
            cf_on=True, cf_nw_only=False, cf_req_ig=True, cf_ppm_max=5.0, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
            flg_on=False,
        )),
        ("S5_S4 + FLG90_strict8M_5ppm (NW, cap10)", ord_strat_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.20, armb_cap=25,
            cf_on=True, cf_nw_only=False, cf_req_ig=True, cf_ppm_max=5.0, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=10,
        )),
        ("S6_S5 + Weak_R2-25_8P (FULL STACK)", ord_e160_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.20, armb_cap=25,
            cf_on=True, cf_nw_only=False, cf_req_ig=True, cf_ppm_max=5.0, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=10,
        )),
        ("S6_CONSERV_NW (NW-only ArmB+CF+FLG)", ord_strat_8p, dict(
            neural_cols=n6, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=True, armb_min_fu=1.0, armb_min_ag=0.15, armb_cap=20,
            cf_on=True, cf_nw_only=True, cf_req_ig=True, cf_ppm_max=5.0, cf_min_fu=1.0, cf_min_ag=0.10, cf_cap=15,
            flg_on=True, flg_hi=0.90, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=10,
        )),
    ]

    print("=" * 100)
    print("S37 COMPONENT-BY-COMPONENT ADDITIVE ABLATION LADDER ON P0-1485 (vs Exact sanpier 0.531)")
    print("=" * 100)
    results = []
    for name, base_o, cfg in ladder:
        o_new, aud = apply_s37_c1(mols_std, base_o, cfg, shuffle_scores=False)
        o_shf, _ = apply_s37_c1(mols_std, base_o, cfg, shuffle_scores=True)
        o_str, _ = apply_s37_c1(mols_std, make_ultra_strong_orders(mols_std, base_o), cfg, shuffle_scores=False)

        b30 = cluster_boot_delta(mols_std, ord_0531, o_new, w30, scaf_map)
        b35 = cluster_boot_delta(mols_std, ord_0531, o_new, w35, scaf_map)
        bwa = cluster_boot_delta(mols_wa, ord_0531, o_new, w30, scaf_map)
        bstr = cluster_boot_delta(mols_std, ord_str_0531, o_str, w30, scaf_map)
        sh_d = eval_weighted(mols_std, o_shf, w30)["mrr"] - eval_weighted(mols_std, ord_0531, w30)["mrr"]
        rn = eval_weighted(mols_std, o_new, w30)
        ro = eval_weighted(mols_std, ord_0531, w30)
        c1_d = rn["by_class"]["class1"] - ro["by_class"]["class1"]
        c2_d = rn["by_class"]["class2"] - ro["by_class"]["class2"]

        by_t = defaultdict(lambda: [0, 0, 0])
        for x in aud:
            by_t[x["tag"]][0] += 1
            if x["drr"] > 0: by_t[x["tag"]][1] += 1
            elif x["drr"] < 0: by_t[x["tag"]][2] += 1
        ts = " ".join(f"{k}:{v[0]}({v[1]}W/{v[2]}L)" for k, v in sorted(by_t.items()))

        # Expected swaps per 400 test molecules
        per400 = round(len(aud) * 400.0 / len(mols_std), 1)
        print(f"\n[{name}] (swaps={len(aud)} ~ {per400}/400)")
        print(f"  STD(30/50/20): {b30['delta']:+.5f} [{b30['ci_lo']:+.5f},{b30['ci_hi']:+.5f}] p={b30['p_pos']:.4f} | STD(35/45/20): {b35['delta']:+.5f}")
        print(f"  WEAK_ABSENT:   {bwa['delta']:+.5f} [{bwa['ci_lo']:+.5f},{bwa['ci_hi']:+.5f}] p={bwa['p_pos']:.4f} | ULTRA_STRONG:  {bstr['delta']:+.5f} [{bstr['ci_lo']:+.5f},{bstr['ci_hi']:+.5f}]")
        print(f"  C1={c1_d:+.5f} C2={c2_d:+.5f} | SHUF={sh_d:+.5f} | {ts}")
        results.append(dict(
            name=name, n_swaps=len(aud), swaps_per_400=per400,
            std30=b30, std35=b35, wa=bwa, strong=bstr, c1=c1_d, c2=c2_d, shuf=sh_d, by_tag=dict(by_t),
        ))

    # =========================================================================
    # EXTERNAL RULER #2: np246 STRICT_0LEAK_202 (with fixed strict req_ig!)
    # =========================================================================
    print("\n" + "=" * 100)
    print("EXTERNAL RULER #2: np246 STRICT_0LEAK_202 (100% ICE-blind, verifying ZERO false CF/FLG!)")
    print("=" * 100)
    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
    v14_df = pd.read_parquet(ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/eval_gates/np246_final36k_scores.parquet")
    v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}
    v14_np = {str(m): dict(zip(g["smiles"].astype(str), g["v14_bl75"].astype(float))) for m, g in v14_df.groupby("molecule_id", sort=False)}

    np_mols, np_scafs, strict_mids = {}, {}, []
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        g = g.reset_index(drop=True).copy()
        smis = g["smiles"].astype(str).tolist()
        g["cand_key"] = g["scorer_key"].astype(str)
        g["v10_cv"] = [float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v9_cv"] = [float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v7cp_cv"] = [float(v7cp_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v11_cv"] = [float(v11_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v12_c75"] = [float(v12_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v14_bl75"] = [float(v14_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["ice"] = np.nan; g["gl"] = np.nan
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        g["lib_max"] = lm
        tr = top100.loc[(top100["molecule_id"].astype(str) == ms) & (top100["is_truth"] == 1), "smiles"]
        np_scafs[ms] = pa.murcko_scaf(str(tr.iloc[0])) if len(tr) else f"NO:{ms}"
        np_mols[ms] = dict(
            df=g, labels=g["is_truth"].to_numpy(np.int64), true_class="class2",
            polarity=str(g["polarity"].iloc[0]), weak=False, ice_covered=False,
            lib_max=lm, q_nm=float(g["exact_mass"].median()),
        )
        if ms[:14] in jn_excl:
            strict_mids.append(ms)

    ord_np_e4 = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in np_mols.items()}
    ord_np_0531, _ = apply_c2_arm(np_mols, ord_np_e4, arm="a", include_v12=False)
    ord_np_e6 = {m: replay_e160_8p(md["df"]) for m, md in np_mols.items()}

    cfg_s5 = ladder[5][2]
    o_np, aud_np = apply_s37_c1(np_mols, ord_np_e6, cfg_s5, shuffle_scores=False)
    o_np_sh, _ = apply_s37_c1(np_mols, ord_np_e6, cfg_s5, shuffle_scores=True)

    for lbl, o_ev in [("S5_FINAL [STRICT202]", o_np), ("S5_SHUF_NULL [STRICT202]", o_np_sh)]:
        diffs = np.array([_mrr_from_order(o_ev[m], np_mols[m]["labels"])[0] - _mrr_from_order(ord_np_0531[m], np_mols[m]["labels"])[0] for m in strict_mids])
        rng = np.random.default_rng(42)
        by_c = defaultdict(list)
        for i, m in enumerate(strict_mids): by_c[np_scafs[m]].append(i)
        grps = [np.asarray(v) for v in by_c.values()]
        bs = np.array([diffs[np.concatenate([grps[j] for j in rng.integers(0, len(grps), size=len(grps))])].mean() for _ in range(2000)])
        print(f"  {lbl:28s} | d={diffs.mean():+.5f} [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}] p={(bs>0).mean():.4f}")
    # Also decompose STRICT202: R2-25 only (V12+V14) vs R2-25 + ArmA_6P!
    d_r2 = np.mean([_mrr_from_order(ord_np_e6[m], np_mols[m]["labels"])[0] - _mrr_from_order(ord_np_e4[m], np_mols[m]["labels"])[0] for m in strict_mids])
    by_tnp = defaultdict(lambda: [0, 0, 0])
    for x in aud_np:
        if x["mid"] in strict_mids:
            by_tnp[x["tag"]][0] += 1
            if x["drr"] > 0: by_tnp[x["tag"]][1] += 1
            elif x["drr"] < 0: by_tnp[x["tag"]][2] += 1
    print(f"  STRICT202 decomposition: R2-25(V12+V14 vs 4P)={d_r2:+.5f} | C1 tags: {dict(by_tnp)}")

    # =========================================================================
    # EXTERNAL RULER #3: CV5.0 (n=1,097 Murcko-disjoint, 5 folds) V12 + V14 Check
    # =========================================================================
    print("\n" + "=" * 100)
    print("EXTERNAL RULER #3: CV5.0 (n=1,097 Murcko-Disjoint, 5 Folds) V12 + V14 Verification")
    print("=" * 100)
    cv_df = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet")
    v12_cv = np.load(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/cv50_final36k_scores.npz")
    v14_cv = np.load(ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/eval_gates/cv50_final36k_scores.npz")
    cv_df["v12"] = v12_cv["v12_c75"]
    cv_df["v14"] = v14_cv["v14_bl75"]
    cv_df["v14_sh"] = v14_cv["v14_shuf"]

    fold_res = defaultdict(list)
    for (fold, mid), g in cv_df.groupby(["fold", "molecule_id"], sort=False):
        lbl = g["label"].to_numpy(int)
        if not (lbl == 1).any():
            continue
        z12, z14, z14s = _z(g["v12"].to_numpy(float)), _z(g["v14"].to_numpy(float)), _z(g["v14_sh"].to_numpy(float))
        for k, sc in [("V12_solo", z12), ("V14_solo", z14), ("V12+V14_ens", 0.5 * z12 + 0.5 * z14), ("V12+V14_SHUF", 0.5 * z12 + 0.5 * z14s)]:
            ord_i = np.argsort(-sc, kind="mergesort")
            rr = 1.0 / (int(np.flatnonzero(lbl[ord_i] == 1)[0]) + 1)
            fold_res[(k, int(fold))].append(rr)

    for k in ["V12_solo", "V14_solo", "V12+V14_ens", "V12+V14_SHUF"]:
        f_means = [float(np.mean(fold_res[(k, f)])) for f in range(5)]
        all_v = [x for f in range(5) for x in fold_res[(k, f)]]
        print(f"  {k:15s} | Mean={np.mean(all_v):.5f} | Folds={[round(x,4) for x in f_means]}")

    (OUT_DIR / "s37_final_ablation_suite.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_DIR / 's37_final_ablation_suite.json'}", flush=True)


if __name__ == "__main__":
    main()
