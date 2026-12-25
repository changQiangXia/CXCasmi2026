#!/usr/bin/env python3
"""Adversarial Forensics for S37 Unified C1 Adjudicator:
1) Attack #1: Cross-Formula (CF) exact mass / ppm error audit on P0-1485.
   Are CF swaps genuine isobaric formulas (<=5/10 ppm) or loose-mass FPNet artifacts?
2) Attack #2: False-Library-Guard (FLG) [0.825, 0.90) audit on P0-1485 by Class 1 vs Class 2!
   CRITICAL: On P0, Class 2 has self-spectra masked, so [0.825, 0.90) is ALWAYS false on Class 2,
   whereas Class 1 is REAL cross-library matching! What happens to FLG on Class 1 ONLY?!
3) Attack #3: ArmA & ArmB breakdown by Class 1/2/3 x Weak/Non-Weak (exact W/L/Neutral counts!).
4) Attack #4: Independent External Cross-Validation on np246 STRICT_0LEAK_202 (and ALL_246)
   with exact zero-parameter C1 rules (CF + ArmA/B + 8P R2-25) + Shuffle Null!
"""
from __future__ import annotations

import json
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
from scripts.eval_s37_c1_unified import apply_unified_c1, make_ultra_strong_orders, replay_e160_8p
from scripts.eval_s37_p0_fidelity_and_censuses import _mrr_from_order, _z_nan, apply_c2_arm, replay_e160_keep1
import scripts.run_s32_cdx_prelock_audit as pa

RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s37_c1_adjudicator"
JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def main() -> None:
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    q_nm_map = dict(zip(mols_df["ik14"].astype(str), mols_df["q_nm"].astype(float)))
    truth_f_map = dict(zip(mols_df["ik14"].astype(str), mols_df["truth_formula"].astype(str)))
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
            q_nm=float(q_nm_map.get(str(mid), np.nan)),
        )
    cls_counts = pd.Series([v["true_class"] for v in mols_std.values()]).value_counts().to_dict()
    w30 = {m: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_std.items()}

    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_std.items()}
    ord_e160_6p = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_std.items()}
    ord_strat_6p = {m: (ord_base[m] if md["weak"] else ord_e160_6p[m]) for m, md in mols_std.items()}
    ord_0531, _ = apply_c2_arm(mols_std, ord_strat_6p, arm="a", include_v12=False)

    ord_e160_8p = {m: replay_e160_8p(md["df"]) for m, md in mols_std.items()}
    ord_strat_8p = {m: (ord_base[m] if md["weak"] else ord_e160_8p[m]) for m, md in mols_std.items()}
    mols_wa = make_weak_absent_mols(mols_std, ord_0531)

    n6 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_bl75"]
    cfg_v2 = dict(
        neural_cols=n6, arma_on=True, arma_cap=15,
        armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.2, armb_cap=25,
        cf_on=True, cf_nw_only=False, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
        flg_on=True, flg_hi=0.90, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=12,
    )
    o_v2, aud_v2 = apply_unified_c1(mols_std, ord_strat_8p, cfg_v2, shuffle_scores=False)

    print("=" * 84)
    print("ATTACK #1, #2, #3: FULL PER-FLIP FORENSICS ON P0-1485 (C1_V2)")
    print("=" * 84)

    # Enrich aud_v2 with exact mass / ppm / formula info
    for rec in aud_v2:
        mid = rec["mid"]
        md = mols_std[mid]
        g0 = md["df"].iloc[ord_strat_8p[mid]].reset_index(drop=True)
        g1 = md["df"].iloc[o_v2[mid]].reset_index(drop=True)
        q_nm = md["q_nm"]
        m_old = float(g0["exact_mass"].iloc[0])
        m_new = float(g1["exact_mass"].iloc[0])
        rec["f_old"] = str(g0["formula"].iloc[0])
        rec["f_new"] = str(g1["formula"].iloc[0])
        rec["same_f"] = (rec["f_old"] == rec["f_new"])
        rec["ppm_old"] = abs(m_old - q_nm) / max(q_nm, 1.0) * 1e6
        rec["ppm_new"] = abs(m_new - q_nm) / max(q_nm, 1.0) * 1e6
        rec["dm_da"] = abs(m_new - m_old)
        rec["lib_max"] = md["lib_max"]
        rec["pol"] = md["polarity"]
        rec["ice_cov"] = md["ice_covered"]

    aud_df = pd.DataFrame(aud_v2)

    print("\n--- Breakdown by TAG x CLASS x WEAK (W / L / Neut) ---")
    for tag in ["CF", "FLG", "ArmA", "ArmB"]:
        sub = aud_df[aud_df["tag"] == tag]
        print(f"\n[{tag}] total={len(sub)} | W={(sub['drr']>0).sum()} L={(sub['drr']<0).sum()} N={(sub['drr']==0).sum()}")
        for (cls, wk), g in sub.groupby(["cls", "weak"]):
            w = int((g["drr"] > 0).sum())
            l = int((g["drr"] < 0).sum())
            n = int((g["drr"] == 0).sum())
            print(f"  {cls:6s} weak={str(wk):5s} | tot={len(g):2d} ({w:2d}W / {l:2d}L / {n:2d}N) | sum_drr={g['drr'].sum():+.3f}")

    print("\n--- ATTACK #1: CF Mass-Error (ppm_new vs ppm_old) ---")
    cf_df = aud_df[aud_df["tag"] == "CF"]
    for lo, hi, lbl in [(0, 5, "<=5ppm"), (5, 10, "5-10ppm"), (10, 20, "10-20ppm"), (20, 1e9, ">20ppm")]:
        g = cf_df[(cf_df["ppm_new"] > lo if lo > 0 else cf_df["ppm_new"] >= lo) & (cf_df["ppm_new"] <= hi)]
        if len(g):
            print(f"  ppm_new {lbl:8s}: n={len(g):2d} | W={(g['drr']>0).sum():2d} L={(g['drr']<0).sum():2d} N={(g['drr']==0).sum():2d} | med_ppm_old={g['ppm_old'].median():.1f} med_ppm_new={g['ppm_new'].median():.1f}")
    print("  CF sample rows (top 15):")
    for _, r in cf_df.head(15).iterrows():
        print(f"    {r['mid']} {r['cls']} wk={int(r['weak'])} {r['pol'][:3]} {r['f_old']}({r['ppm_old']:.1f}ppm)->{r['f_new']}({r['ppm_new']:.1f}ppm) k:{r['k0']}->{r['k1']} drr={r['drr']:+.2f}")

    print("\n--- ATTACK #2: ALL FLG [0.825, 0.90) Swaps (Class 1 vs Class 2!) ---")
    flg_df = aud_df[aud_df["tag"] == "FLG"]
    for _, r in flg_df.iterrows():
        print(f"  {r['mid']} {r['cls']} wk={int(r['weak'])} lm={r['lib_max']:.3f} sf={int(r['same_f'])} {r['f_old']}({r['ppm_old']:.1f}ppm)->{r['f_new']}({r['ppm_new']:.1f}ppm) k:{r['k0']}->{r['k1']} drr={r['drr']:+.2f}")

    # Also scan ALL Class 1 molecules with lib_max in [0.825, 0.95) to see precision of lib_max in Class 1 vs Class 2!
    print("\n--- P0 Library-Match Rank-1 Precision by lib_max bin (Class 1 vs Class 2) ---")
    for cls in ["class1", "class2"]:
        print(f"  [{cls}]")
        for lo, hi in [(0.75, 0.825), (0.825, 0.86), (0.86, 0.90), (0.90, 0.95), (0.95, 1.01)]:
            ms = [m for m, md in mols_std.items() if md["true_class"] == cls and lo <= md["lib_max"] < hi]
            if not ms:
                continue
            r1_hit = sum(1 for m in ms if mols_std[m]["labels"][ord_0531[m][0]] == 1)
            r25_hit = sum(1 for m in ms if np.any(mols_std[m]["labels"][ord_0531[m][1:]] == 1))
            print(f"    [{lo:.3f}, {hi:.3f}): n={len(ms):3d} | R1_truth={r1_hit:3d} ({100*r1_hit/len(ms):5.1f}%) | R2-25_truth={r25_hit:3d} ({100*r25_hit/len(ms):5.1f}%)")

    # Test STRICT ppm-guarded CF (ppm_new <= 10 ppm AND |dm_da| <= 0.02 Da) on P0!
    print("\n--- Test Mass-Guarded CF (|exact_mass - q_nm| <= 10 ppm) & FLG-OFF vs FLG-ON ---")
    for flg_on, cf_ppm_max, tag_name in [
        (False, 9999.0, "V2_noFLG_noPPM"),
        (False, 10.0,   "V2_noFLG_CF10ppm"),
        (False, 5.0,    "V2_noFLG_CF5ppm"),
        (True,  10.0,   "V2_FLG90_CF10ppm"),
        (True,  5.0,    "V2_FLG90_CF5ppm"),
    ]:
        # Re-run custom ppm-filtered CF
        o_cust = {k: list(v) for k, v in ord_strat_8p.items()}
        # Reuse apply_unified_c1 but mask out CF candidates violating ppm_max by temporarily setting their scores to NaN? Better: check directly!
        mols_filt = {}
        for mid, md in mols_std.items():
            g = md["df"].copy()
            q_nm = md["q_nm"]
            ppm = np.abs(g["exact_mass"].to_numpy(float) - q_nm) / max(q_nm, 1.0) * 1e6
            f0 = str(g.iloc[ord_strat_8p[mid][0]]["formula"])
            bad_cf = (g["formula"].astype(str) != f0) & (ppm > cf_ppm_max)
            if bad_cf.any():
                for c in n6 + ["ice", "gl"]:
                    g.loc[bad_cf, c] = np.nan
            md2 = dict(md)
            md2["df"] = g
            mols_filt[mid] = md2
        cfg_t = dict(cfg_v2, flg_on=flg_on)
        o_t, aud_t = apply_unified_c1(mols_filt, ord_strat_8p, cfg_t, shuffle_scores=False)
        b_std = cluster_boot_delta(mols_std, ord_0531, o_t, w30, scaf_map)
        b_wa = cluster_boot_delta(mols_wa, ord_0531, o_t, w30, scaf_map)
        r_n = eval_weighted(mols_std, o_t, w30)
        r_o = eval_weighted(mols_std, ord_0531, w30)
        cf_a = [x for x in aud_t if x["tag"] == "CF"]
        print(f"  {tag_name:18s} | STD={b_std['delta']:+.5f} [{b_std['ci_lo']:+.5f},{b_std['ci_hi']:+.5f}] | WA={b_wa['delta']:+.5f} | C1={r_n['by_class']['class1']-r_o['by_class']['class1']:+.4f} C2={r_n['by_class']['class2']-r_o['by_class']['class2']:+.4f} | CF:{len(cf_a)}({sum(x['drr']>0 for x in cf_a)}W/{sum(x['drr']<0 for x in cf_a)}L)")

    # =========================================================================
    # ATTACK #4: INDEPENDENT EXTERNAL CROSS-VALIDATION ON np246 STRICT_0LEAK_202!
    # =========================================================================
    print("\n" + "=" * 84)
    print("ATTACK #4: EXTERNAL CROSS-VALIDATION ON np246 (STRICT_0LEAK_202 & ALL_246)")
    print("=" * 84)
    jn_df = pd.read_csv(JN_EXCL)
    jn_excl_iks = set(jn_df[jn_df.columns[0]].astype(str).str[:14].tolist())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    print("np246 top100 cols:", list(top100.columns))
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
    v14_df = pd.read_parquet(ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/eval_gates/np246_final36k_scores.parquet")
    v12_np = defaultdict(dict)
    for m, s, v in zip(v12_df["molecule_id"].astype(str), v12_df["smiles"].astype(str), v12_df["v12_c75"].astype(float)):
        v12_np[m][s] = v
    v14_np = defaultdict(dict)
    for m, s, v in zip(v14_df["molecule_id"].astype(str), v14_df["smiles"].astype(str), v14_df["v14_bl75"].astype(float)):
        v14_np[m][s] = v

    np_mols = {}
    np_scafs = {}
    strict_mids = []
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        g = g.reset_index(drop=True).copy()
        smis = g["smiles"].astype(str).tolist()
        g["v10_cv"] = [float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v9_cv"] = [float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v7cp_cv"] = [float(v7cp_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v11_cv"] = [float(v11_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v12_c75"] = [float(v12_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v14_bl75"] = [float(v14_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["ice"] = np.nan
        g["gl"] = np.nan
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        g["lib_max"] = lm
        tr = top100.loc[(top100["molecule_id"].astype(str) == ms) & (top100["is_truth"] == 1), "smiles"]
        np_scafs[ms] = pa.murcko_scaf(str(tr.iloc[0])) if len(tr) else f"NO:{ms}"
        np_mols[ms] = dict(
            df=g,
            labels=g["is_truth"].to_numpy(np.int64),
            true_class="class2",
            polarity=str(g["polarity"].iloc[0]),
            weak=False,
            ice_covered=False,
            lib_max=lm,
        )
        if ms[:14] in jn_excl_iks:
            strict_mids.append(ms)

    print(f"np246 loaded: total={len(np_mols)}, strict_0leak={len(strict_mids)}, n_cf_mols={sum(md['df']['formula'].nunique()>1 for md in np_mols.values())}")
    # Exact sanpier 0.531 baseline on np246 (e160 4P + ArmA 4P)
    ord_np_e160_4p = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in np_mols.items()}
    ord_np_0531, aud_np_base = apply_c2_arm(np_mols, ord_np_e160_4p, arm="a", include_v12=False)
    ord_np_e160_6p = {m: replay_e160_8p(md["df"]) for m, md in np_mols.items()}

    def eval_np(ords_new, ords_ref, mids_sub, label):
        diffs = np.array([_mrr_from_order(ords_new[m], np_mols[m]["labels"])[0] - _mrr_from_order(ords_ref[m], np_mols[m]["labels"])[0] for m in mids_sub])
        ref_m = float(np.mean([_mrr_from_order(ords_ref[m], np_mols[m]["labels"])[0] for m in mids_sub]))
        new_m = float(np.mean([_mrr_from_order(ords_new[m], np_mols[m]["labels"])[0] for m in mids_sub]))
        # cluster boot
        rng = np.random.default_rng(42)
        by_c = defaultdict(list)
        for i, m in enumerate(mids_sub):
            by_c[np_scafs[m]].append(i)
        grps = [np.asarray(v) for v in by_c.values()]
        G = len(grps)
        bs = np.array([diffs[np.concatenate([grps[j] for j in rng.integers(0, G, size=G)])].mean() for _ in range(2000)])
        print(f"  {label:38s} | base={ref_m:.5f} -> new={new_m:.5f} | d={diffs.mean():+.5f} [{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}] p={(bs>0).mean():.4f}")

    # Test C1 presets on np246 STRICT_0LEAK_202 and ALL_246!
    for pname, cfg in [
        ("NP_ArmA_6P_only (no CF)", dict(neural_cols=n6, arma_on=True, arma_cap=15, armb_on=False, cf_on=False, flg_on=False)),
        ("NP_ArmA+CF_6P (V2 exact)", cfg_v2),
        ("NP_ArmA+CF_6P_m1.5 (strict CF)", dict(cfg_v2, cf_min_fu=1.5, cf_min_ag=0.25)),
        ("NP_ArmA+CF_5P_V12only", dict(cfg_v2, neural_cols=["v10_cv","v9_cv","v7cp_cv","v11_cv","v12_c75"])),
    ]:
        o_np, aud_np = apply_unified_c1(np_mols, ord_np_e160_6p, cfg, shuffle_scores=False)
        o_np_sh, _ = apply_unified_c1(np_mols, ord_np_e160_6p, cfg, shuffle_scores=True)
        by_t = defaultdict(lambda: [0, 0, 0])
        for x in aud_np:
            if x["mid"] in strict_mids:
                by_t[x["tag"]][0] += 1
                if x["drr"] > 0: by_t[x["tag"]][1] += 1
                elif x["drr"] < 0: by_t[x["tag"]][2] += 1
        ts = " ".join(f"{k}:{v[0]}({v[1]}W/{v[2]}L)" for k, v in sorted(by_t.items()))
        eval_np(o_np, ord_np_0531, strict_mids, f"{pname} [STRICT202]")
        eval_np(o_np_sh, ord_np_0531, strict_mids, f"  SHUFFLE_NULL [STRICT202]")
        print(f"    STRICT202 tags: {ts}")


if __name__ == "__main__":
    main()
