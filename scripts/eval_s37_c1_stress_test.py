#!/usr/bin/env python3
"""Ruthless Adversarial Stress-Test of C1 Rank-1 Adjudicator & Cross-Formula Recovery.

Tests 4 brutal failure modes that could fool a naive local ruler:
  1. Shortcut Audit: Inspect J2P weights & test PURE-PHYSICS J2P (NO in_train, NO pop, NO np, NO v66_gap!)
     so ZERO ruler-specific calibration can leak!
  2. Ishankarnick Weak-Absent Worst-Case Stress Test:
     On live Kaggle 0.531, ishankarnick probed `weak R2-25 ≈ 0.001` (truth in `weak` is either R1 or ABSENT!).
     Simulate that EXACT worst-case by zeroing out ALL truth labels at Ranks 2..25 inside `weak` (turning every
     weak R2..25 truth into a Class-3 absent molecule!), while keeping weak R1 truths intact!
     -> Any swapper that relies on fake weak R2-25 hits will CRASH under this stress test!
  3. Non-Weak-Only vs All-Covered vs Margin-Gated Unanimous Rules (ZERO ML fit!) across BOTH:
     - Standard P0 (w30_50_20)
     - Worst-Case Ishankarnick Weak-Absent P0 (weak R2-25 = 0.000!)
     - Ultra-Strong Upstream P0 (where we first boost base Rank-1 with `v66 + 0.3*(ICE+GL)`!)
  4. Cross-Formula Rank-1 Recovery (B3_DiffFormula_R2_25: 60 mols, 0.031 mass) + Lib [0.825, 0.90) False-Hit Audit!
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s37_c1_adjudicator"

from scripts.eval_s37_c1_adjudicator import (
    INTER,
    build_duel_table,
    cluster_boot_delta,
    eval_weighted,
    precompute_chem_groups,
)
from scripts.eval_s37_p0_fidelity_and_censuses import (
    _mrr_from_order,
    _z_nan,
    apply_c2_arm,
    replay_e160_keep1,
)


def make_weak_absent_mols(mols_data: dict, ord_0531: dict) -> dict:
    """Ishankarnick worst-case: inside `weak`, ANY truth at Rank >= 2 is erased (truth is R1 or ABSENT!)."""
    out = {}
    for m, md in mols_data.items():
        lbl = md["labels"].copy()
        if md["weak"]:
            o = ord_0531[m]
            for pos, orig_i in enumerate(o):
                if pos >= 1:
                    lbl[orig_i] = 0
        out[m] = dict(md, labels=lbl)
    return out


def eval_swap_rule(
    name: str,
    mols_std: dict,
    mols_wa: dict,
    ord_0531: dict,
    swaps: list[tuple[str, int]],  # (mid, challenger_pos_in_ord_0531)
    w30: dict,
    scaf_map: dict,
) -> dict:
    new_o = {k: list(v) for k, v in ord_0531.items()}
    w_std = l_std = w_wa = l_wa = n_nw = n_w = 0
    for m, ci in swaps:
        o = list(new_o[m])
        if ci <= 0 or ci >= len(o):
            continue
        r0_s, _ = _mrr_from_order(o, mols_std[m]["labels"])
        r0_w, _ = _mrr_from_order(o, mols_wa[m]["labels"])
        c = o.pop(ci)
        o.insert(0, c)
        new_o[m] = o
        r1_s, _ = _mrr_from_order(o, mols_std[m]["labels"])
        r1_w, _ = _mrr_from_order(o, mols_wa[m]["labels"])
        if mols_std[m]["weak"]:
            n_w += 1
        else:
            n_nw += 1
        if r1_s > r0_s: w_std += 1
        elif r1_s < r0_s: l_std += 1
        if r1_w > r0_w: w_wa += 1
        elif r1_w < r0_w: l_wa += 1

    b_std = cluster_boot_delta(mols_std, ord_0531, new_o, w30, scaf_map)
    b_wa = cluster_boot_delta(mols_wa, ord_0531, new_o, w30, scaf_map)
    r_std = eval_weighted(mols_std, new_o, w30)
    b0_std = eval_weighted(mols_std, ord_0531, w30)
    print(
        f"  {name:42s} | n={len(swaps):3d} (NW={n_nw:2d},W={n_w:2d}) | "
        f"STD={b_std['delta']:+.5f} ({w_std:2d}W/{l_std:2d}L p={b_std['p_pos']:.3f}) | "
        f"WEAK_ABSENT={b_wa['delta']:+.5f} ({w_wa:2d}W/{l_wa:2d}L p={b_wa['p_pos']:.3f}) | "
        f"C1={r_std['by_class']['class1']-b0_std['by_class']['class1']:+.4f}",
        flush=True,
    )
    return dict(
        name=name, n=len(swaps), n_nw=n_nw, n_w=n_w,
        std=b_std, weak_absent=b_wa,
        w_std=w_std, l_std=l_std, w_wa=w_wa, l_wa=l_wa,
        dc1=r_std["by_class"]["class1"] - b0_std["by_class"]["class1"],
    )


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

    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_std.items()}
    ord_e160 = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_std.items()}
    ord_strat = {m: (ord_base[m] if md["weak"] else ord_e160[m]) for m, md in mols_std.items()}
    ord_0531, _ = apply_c2_arm(mols_std, ord_strat, arm="a", include_v12=False)
    mols_wa = make_weak_absent_mols(mols_std, ord_0531)

    b_s = eval_weighted(mols_std, ord_0531, w30)
    b_w = eval_weighted(mols_wa, ord_0531, w30)
    print(f"Baseline 0531: STD MRR={b_s['mrr']:.5f} | ISHANKARNICK WEAK-ABSENT MRR={b_w['mrr']:.5f} (weak R2-25=0.000!)", flush=True)

    # 1. Inspect J2P weights + PURE-PHYSICS J2P (NO in_train, NO pop, NO np, NO v66/fp!)
    chem_map = precompute_chem_groups(df["smiles"].astype(str).tolist())
    duel_df = build_duel_table(mols_std, ord_0531, mols_df, chem_map, shuffle_scores=False)

    full_feats = [
        "lrank", "lib_max", "v66_gap", "fp_gap", "d_v66", "d_fp", "d_pop", "d_np",
        "r1_in_train", "c_in_train", "d_in_train", "n_sf", "n_agree_frac", "d_ent",
        "d_ice", "d_gl", "d_v10_cv", "d_v9_cv", "d_v7cp_cv", "d_v11_cv", "d_v12_c75", "d_v14_c75",
    ] + [f"x_{a}_{gn}" for a, gn in INTER]

    # Inspect top weights on full model (diagnostic only!)
    Xf = duel_df[full_feats].to_numpy(dtype=np.float64)
    yf = duel_df["y_swap_win"].to_numpy(dtype=np.int64)
    muf = Xf.mean(0); sdf = np.where(Xf.std(0) > 1e-8, Xf.std(0), 1.0)
    clf_diag = LogisticRegression(C=0.2, max_iter=1000).fit((Xf - muf) / sdf, yf)
    wts = sorted(zip(full_feats, clf_diag.coef_[0]), key=lambda x: -abs(x[1]))
    print("\n=== J2P FULL FEATURE WEIGHTS (TOP 15 — SHORTCUT AUDIT!) ===", flush=True)
    for fn, wv in wts[:15]:
        print(f"  {fn:18s}: {wv:+.4f}", flush=True)

    # Pure-physics features ONLY (NO in_train, NO pop, NO np, NO v66, NO fp!)
    phys_feats = [
        "lrank", "lib_max", "n_sf", "n_agree_frac", "d_ent",
        "d_ice", "d_gl", "d_v10_cv", "d_v9_cv", "d_v7cp_cv", "d_v11_cv", "d_v12_c75", "d_v14_c75",
    ] + [f"x_{a}_{gn}" for a, gn in INTER]

    def get_oof_p(cols: list[str], subset_mask: np.ndarray | None = None) -> pd.Series:
        sub = duel_df if subset_mask is None else duel_df[subset_mask].copy()
        X = sub[cols].to_numpy(dtype=np.float64)
        y = sub["y_swap_win"].to_numpy(dtype=np.int64)
        grp = sub["scaf"].astype(str).to_numpy()
        oof = np.zeros(len(sub), dtype=np.float64)
        for tr_i, va_i in GroupKFold(5).split(X, y, grp):
            mu = X[tr_i].mean(0); sd = np.where(X[tr_i].std(0) > 1e-8, X[tr_i].std(0), 1.0)
            c = LogisticRegression(C=0.2, max_iter=1000).fit((X[tr_i] - mu) / sd, y[tr_i])
            oof[va_i] = c.predict_proba((X[va_i] - mu) / sd)[:, 1]
        return pd.Series(oof, index=sub.index)

    duel_df["p_full"] = get_oof_p(full_feats)
    duel_df["p_phys"] = get_oof_p(phys_feats)

    print("\n=== STRESS TEST: FULL vs PURE-PHYSICS J2P UNDER STD vs ISHANKARNICK WEAK-ABSENT ===", flush=True)
    res_all = []
    for tag, col in [("J2P_FULL", "p_full"), ("J2P_PURE_PHYS", "p_phys")]:
        best_m = duel_df.sort_values(col, ascending=False).drop_duplicates("molecule_id", keep="first")
        for tau in (0.45, 0.55, 0.65):
            sw = [(str(r.molecule_id), int(r.ci)) for r in best_m[best_m[col] >= tau].itertuples(index=False)]
            res_all.append(eval_swap_rule(f"{tag}_ALL tau={tau:.2f}", mols_std, mols_wa, ord_0531, sw, w30, scaf_map))
            sw_nw = [(str(r.molecule_id), int(r.ci)) for r in best_m[(best_m[col] >= tau) & (best_m["weak"] == 0)].itertuples(index=False)]
            res_all.append(eval_swap_rule(f"{tag}_NONWEAK tau={tau:.2f}", mols_std, mols_wa, ord_0531, sw_nw, w30, scaf_map))

    # 2. Zero-Parameter Margin-Gated Unanimous Rules (Impossible to overfit!)
    print("\n=== ZERO-PARAMETER UNANIMOUS RULES (STD vs ISHANKARNICK WEAK-ABSENT) ===", flush=True)
    def make_unan_swaps(
        ncols: list[str], require_ig: bool, nonweak_only: bool, min_fused: float, min_agreed: float,
        cap_frac: float, allow_cross_formula: bool = False, lib_hi: float = 0.825,
    ) -> list[tuple[str, int]]:
        cap = max(1, int(round(cap_frac * len(mols_std))))
        props = []
        for mid, md in mols_std.items():
            if md["lib_max"] >= lib_hi:
                continue
            if nonweak_only and md["weak"]:
                continue
            o = ord_0531[mid]
            if len(o) < 2:
                continue
            g = md["df"].iloc[o].reset_index(drop=True)
            has_i = int(np.isfinite(g["ice"]).sum()) >= 2
            has_g = int(np.isfinite(g["gl"]).sum()) >= 2
            if not (has_i or has_g):
                continue
            f0 = str(g["formula"].iloc[0])
            ig_c = [c for c, ok in [("ice", has_i), ("gl", has_g)] if ok]
            zs = {c: _z_nan(g[c].to_numpy(dtype=np.float64)) for c in (ig_c + ncols)}
            best_ci, best_m = None, -1e9
            for ci in range(1, len(g)):
                if (not allow_cross_formula) and str(g["formula"].iloc[ci]) != f0:
                    continue
                nd = [zs[c][ci] - zs[c][0] for c in ncols]
                if not all(np.isfinite(x) and x > 0.0 for x in nd):
                    continue
                igd = [zs[c][ci] - zs[c][0] for c in ig_c]
                if require_ig and not all(np.isfinite(x) and x > 0.0 for x in igd):
                    continue
                ag = float(min(nd))
                fu = float(np.mean([x for x in (igd + nd) if np.isfinite(x)]))
                if fu >= min_fused and ag >= min_agreed and fu > best_m:
                    best_m = fu
                    best_ci = ci
            if best_ci is not None:
                props.append((best_m, mid, best_ci))
        props.sort(key=lambda x: -x[0])
        return [(m, ci) for _, m, ci in props[:cap]]

    n6 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"]
    n5 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75"]
    n4 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv"]
    for nm, kw in [
        ("Unan_4P+IG_all_m1.0_cap25", dict(ncols=n4, require_ig=True, nonweak_only=False, min_fused=1.0, min_agreed=0.0, cap_frac=25/400)),
        ("Unan_6P+IG_all_m1.0_cap25", dict(ncols=n6, require_ig=True, nonweak_only=False, min_fused=1.0, min_agreed=0.0, cap_frac=25/400)),
        ("Unan_6P+IG_all_m1.5_cap25", dict(ncols=n6, require_ig=True, nonweak_only=False, min_fused=1.5, min_agreed=0.2, cap_frac=25/400)),
        ("Unan_6P+IG_NW_m0.5_cap30", dict(ncols=n6, require_ig=True, nonweak_only=True, min_fused=0.5, min_agreed=0.0, cap_frac=30/400)),
        ("Unan_5P+IG_NW_m0.5_cap30", dict(ncols=n5, require_ig=True, nonweak_only=True, min_fused=0.5, min_agreed=0.0, cap_frac=30/400)),
        ("Unan_6P+IG_all_CROSSFORM_m1.5_cap30", dict(ncols=n6, require_ig=True, nonweak_only=False, min_fused=1.5, min_agreed=0.2, cap_frac=30/400, allow_cross_formula=True)),
        ("Unan_6P+IG_NW_CROSSFORM_m0.5_cap30", dict(ncols=n6, require_ig=True, nonweak_only=True, min_fused=0.5, min_agreed=0.0, cap_frac=30/400, allow_cross_formula=True)),
        ("Unan_6P+IG_NW_lib0.90_m1.2_cap30", dict(ncols=n6, require_ig=True, nonweak_only=True, min_fused=1.2, min_agreed=0.2, cap_frac=30/400, lib_hi=0.90)),
    ]:
        sw = make_unan_swaps(**kw)
        res_all.append(eval_swap_rule(nm, mols_std, mols_wa, ord_0531, sw, w30, scaf_map))

    # 3. Cross-Formula ONLY Recovery Audit (both ICE-covered and ICE-blind!)
    print("\n=== CROSS-FORMULA ONLY RANK-1 RECOVERY (lib<0.825, formula(c) != formula(R1)) ===", flush=True)
    for tag, min_m in [("CF_6P+IG_all_m1.0", 1.0), ("CF_6P+IG_all_m1.5", 1.5), ("CF_6P+IG_NW_m1.0", 1.0)]:
        nw_flag = "NW" in tag
        props = []
        for mid, md in mols_std.items():
            if md["lib_max"] >= 0.825 or (nw_flag and md["weak"]):
                continue
            o = ord_0531[mid]
            g = md["df"].iloc[o].reset_index(drop=True)
            f0 = str(g["formula"].iloc[0])
            has_i = int(np.isfinite(g["ice"]).sum()) >= 2
            has_g = int(np.isfinite(g["gl"]).sum()) >= 2
            cols = [c for c, ok in [("ice", has_i), ("gl", has_g)] if ok] + n6
            zs = {c: _z_nan(g[c].to_numpy(dtype=np.float64)) for c in cols}
            best_ci, best_v = None, -1e9
            for ci in range(1, len(g)):
                if str(g["formula"].iloc[ci]) == f0:
                    continue
                ds = [zs[c][ci] - zs[c][0] for c in cols]
                if not all(np.isfinite(x) and x > 0.0 for x in ds):
                    continue
                mval = float(np.mean(ds))
                if mval >= min_m and mval > best_v:
                    best_v = mval; best_ci = ci
            if best_ci is not None:
                props.append((best_v, mid, best_ci))
        props.sort(key=lambda x: -x[0])
        sw = [(m, ci) for _, m, ci in props]
        res_all.append(eval_swap_rule(tag, mols_std, mols_wa, ord_0531, sw, w30, scaf_map))

    (OUT_DIR / "c1_stress_test_report.json").write_text(json.dumps(res_all, indent=2))
    print(f"\nSaved Stress Test Report -> {OUT_DIR / 'c1_stress_test_report.json'}", flush=True)


if __name__ == "__main__":
    main()
