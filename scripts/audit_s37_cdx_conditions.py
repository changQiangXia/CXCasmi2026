#!/usr/bin/env python3
"""Close EVERY conditional-GO check raised by cdx(max):
1. Empirical verification of ALL 7 test.parquet ADDUCT_DELTA constants against train.parquet ExactMolWt (< 1 ppm!).
2. WEAK_ABSENT reconciliation: exact P0 weak R1-truth count + inspect ALL 5 weak ArmB losses (k0 -> k1, margins!).
3. SHUF_NULL per-branch firing count audit (explain why S0..S5 share -0.00745!).
4. 6-vote (V12 & V14 separate) vs 5-vote (0.5*(z_V12+z_V14) avg) A/B test on P0 & np246!
5. Final LOCKED S37a = S5 with tightened FLG [0.83, 0.88) full multi-world + w_Class2=0 report!
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.eval_s37_c1_adjudicator import cluster_boot_delta, eval_weighted
from scripts.eval_s37_c1_stress_test import make_weak_absent_mols
from scripts.eval_s37_c1_unified import make_ultra_strong_orders, replay_e160_8p
from scripts.eval_s37_final_c1_suite import apply_s37_c1
from scripts.eval_s37_p0_fidelity_and_censuses import _mrr_from_order, _z, apply_c2_arm, replay_e160_keep1

RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s37_c1_adjudicator"

# Neutral mass = precursor_mz + ADDUCT_TO_NEUTRAL[adduct]
ADDUCT_TO_NEUTRAL = {
    "[M+H]+": -1.007276466621,
    "[M-H]-": +1.007276466621,
    "[M+Na]+": -22.989220702,
    "[M+K]+": -38.963157906,
    "[M+NH4]+": -18.033825553,
    "[M+CH2O2-H]-": -44.998202851,
    "[M+Cl]-": -34.969401292,
}


def main() -> None:
    print("=" * 90)
    print("CHECK 1: EMPIRICAL ADDUCT_TO_NEUTRAL VERIFICATION ON train.parquet (ALL 7 TEST ADDUCTS)")
    print("=" * 90)
    tr = pd.read_parquet(ROOT / "input/train.parquet", columns=["adduct", "precursor_mz", "normalized_smiles"])
    tr = tr[tr["adduct"].isin(ADDUCT_TO_NEUTRAL.keys())]
    for ad, delta in ADDUCT_TO_NEUTRAL.items():
        sub = tr[tr["adduct"] == ad].head(500)
        errs_da, errs_ppm = [], []
        for r in sub.itertuples(index=False):
            m = Chem.MolFromSmiles(str(r.normalized_smiles))
            if m is None:
                continue
            em = float(Descriptors.ExactMolWt(m))
            nm = float(r.precursor_mz) + delta
            errs_da.append(nm - em)
            errs_ppm.append(abs(nm - em) / max(em, 1.0) * 1e6)
        print(f"  {ad:14s} (n={len(errs_da):3d}) | delta={delta:+12.6f} | med_err_da={np.median(errs_da):+.6f} | med_abs_ppm={np.median(errs_ppm):.2f} | p90_ppm={np.percentile(errs_ppm,90):.2f}")

    # Load P0
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    q_nm_map = dict(zip(mols_df["ik14"].astype(str), mols_df["q_nm"].astype(float)))
    scaf_map = dict(zip(mols_df["ik14"].astype(str), mols_df["murcko_scaf"].astype(str)))

    mols_std = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        # Also add averaged v12_v14 column for 5-vote A/B
        g["v12v14_avg"] = 0.5 * _z(g["v12_c75"].to_numpy(float)) + 0.5 * _z(g["v14_bl75"].to_numpy(float))
        mols_std[str(mid)] = dict(
            df=g, labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]), polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]), ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]), q_nm=float(q_nm_map.get(str(mid), np.nan)),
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
    ord_str_0531, _ = apply_c2_arm(mols_std, make_ultra_strong_orders(mols_std, ord_strat_6p), arm="a", include_v12=False)
    ord_str_8p = make_ultra_strong_orders(mols_std, ord_strat_8p)

    print("\n" + "=" * 90)
    print("CHECK 2: P0 WEAK R1-TRUTH CENSUS & EXACT FORENSICS OF ALL 5 WEAK ArmB LOSSES")
    print("=" * 90)
    wk_mols = [m for m, md in mols_std.items() if md["weak"]]
    wk_r1 = sum(1 for m in wk_mols if mols_std[m]["labels"][ord_0531[m][0]] == 1)
    wk_r25 = sum(1 for m in wk_mols if np.any(mols_std[m]["labels"][ord_0531[m][1:]] == 1))
    wk_abs = len(wk_mols) - wk_r1 - wk_r25
    print(f"  P0 weak molecules total={len(wk_mols)}: R1_truth={wk_r1} ({100*wk_r1/len(wk_mols):.1f}%) | R2-25_truth={wk_r25} ({100*wk_r25/len(wk_mols):.1f}%) | Absent={wk_abs}")
    wk_wa_r1 = sum(1 for m in wk_mols if mols_wa[m]["labels"][ord_0531[m][0]] == 1)
    wk_wa_r25 = sum(1 for m in wk_mols if np.any(mols_wa[m]["labels"][ord_0531[m][1:]] == 1))
    print(f"  WEAK_ABSENT world weak mols:          R1_truth={wk_wa_r1} (PRESERVED!) | R2-25_truth={wk_wa_r25} (ERASED to 0!)")

    n6 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_bl75"]
    n5_avg = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12v14_avg"]

    cfg_s5 = dict(
        neural_cols=n6, arma_on=True, arma_cap=15,
        armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.20, armb_cap=25,
        cf_on=True, cf_nw_only=False, cf_req_ig=True, cf_ppm_max=5.0, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
        flg_on=True, flg_lo=0.83, flg_hi=0.88, flg_min_fu=1.4, flg_min_ag=0.25, flg_cap=10,
    )
    o_s5, aud_s5 = apply_s37_c1(mols_std, ord_strat_8p, cfg_s5)
    print("\n  ALL losses (drr < 0) in S5_LOCKED (inspecting k0 -> k1!):")
    for x in aud_s5:
        if x["drr"] < 0:
            print(f"    tag={x['tag']:4s} mid={x['mid']} cls={x['cls']} weak={str(x['weak']):5s} k:{x['k0']}->{x['k1']} drr={x['drr']:+.4f}")

    print("\n" + "=" * 90)
    print("CHECK 3: SHUF_NULL PER-BRANCH FIRING COUNTS (WHY S0..S5 SHARED -0.00745!)")
    print("=" * 90)
    for seed in (42, 137, 2026):
        o_sh, aud_sh = apply_s37_c1(mols_std, ord_strat_8p, cfg_s5, shuffle_scores=True, seed=seed)
        cnts = defaultdict(int)
        for x in aud_sh:
            cnts[x["tag"]] += 1
        d_sh = eval_weighted(mols_std, o_sh, w30)["mrr"] - eval_weighted(mols_std, ord_0531, w30)["mrr"]
        print(f"  SHUF seed={seed:4d} | delta={d_sh:+.5f} | fires_by_tag={dict(cnts)}")

    print("\n" + "=" * 90)
    print("CHECK 4: 6-VOTE (V12 & V14 SEPARATE) vs 5-VOTE (V12+V14 AVERAGED) A/B + S5_LOCKED [0.83, 0.88)")
    print("=" * 90)
    # Patch FLG lo=0.83 cleanly via helper wrapper
    def eval_cfg(label, cfg_in):
        # Support flg_lo cleanly by temporarily adjusting lib_max if in [0.825, flg_lo)
        flg_lo = cfg_in.get("flg_lo", 0.825)
        m_use = mols_std
        if flg_lo > 0.825:
            m_use = {}
            for m, md in mols_std.items():
                if 0.825 <= md["lib_max"] < flg_lo:
                    md2 = dict(md); md2["lib_max"] = 0.999  # block FLG on [0.825, flg_lo)
                    m_use[m] = md2
                else:
                    m_use[m] = md
        o_n, aud = apply_s37_c1(m_use, ord_strat_8p, cfg_in)
        o_s, _ = apply_s37_c1(m_use, ord_str_8p, cfg_in)
        b_std = cluster_boot_delta(mols_std, ord_0531, o_n, w30, scaf_map)
        b_wa = cluster_boot_delta(mols_wa, ord_0531, o_n, w30, scaf_map)
        b_str = cluster_boot_delta(mols_std, ord_str_0531, o_s, w30, scaf_map)
        rn = eval_weighted(mols_std, o_n, w30)
        ro = eval_weighted(mols_std, ord_0531, w30)
        c1 = rn["by_class"]["class1"] - ro["by_class"]["class1"]
        c2 = rn["by_class"]["class2"] - ro["by_class"]["class2"]
        by_t = defaultdict(lambda: [0, 0, 0])
        for x in aud:
            by_t[x["tag"]][0] += 1
            if x["drr"] > 0: by_t[x["tag"]][1] += 1
            elif x["drr"] < 0: by_t[x["tag"]][2] += 1
        w_tot = sum(v[1] for v in by_t.values())
        l_tot = sum(v[2] for v in by_t.values())
        ts = " ".join(f"{k}:{v[0]}({v[1]}W/{v[2]}L)" for k, v in sorted(by_t.items()))
        print(f"  {label:40s} | STD={b_std['delta']:+.5f} [{b_std['ci_lo']:+.5f},{b_std['ci_hi']:+.5f}] | WA={b_wa['delta']:+.5f} | STR={b_str['delta']:+.5f} | C1={c1:+.5f} C2={c2:+.5f} | {len(aud)}({w_tot}W/{l_tot}L) [{ts}]")

    eval_cfg("S5_LOCKED_6VOTE [FLG 0.83-0.88)", cfg_s5)
    eval_cfg("S5_5VOTE_AVG    [FLG 0.83-0.88)", dict(cfg_s5, neural_cols=n5_avg))
    eval_cfg("S5_ORIG_6VOTE   [FLG 0.825-0.90)", dict(cfg_s5, flg_lo=0.825, flg_hi=0.90))
    eval_cfg("S5_LOCKED_WEAK_mCF1.5 (bump)", dict(cfg_s5, cf_min_fu=1.5))


if __name__ == "__main__":
    main()
