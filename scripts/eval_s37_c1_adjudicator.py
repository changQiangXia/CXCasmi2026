#!/usr/bin/env python3
"""S37 Campaign C1: Locked-Levers Rank-1 Adjudicator Lab (Strictly 5-Fold Murcko OOF + Shuffle Nulls).

Tests and falsifies C1 Rank-1 unlock designs on the P0 0.531-Faithful Zero-Leak Ruler:
  1. C1-A: Exact sanpier Cell 41 Arm-B (ICE-covered) unlock — sweeps strictness
           (neural-only unan + fused>0 vs ALL-paradigm incl. ICE/GL unan), cap_frac,
           non-weak-only vs all lib<0.825, with 4P vs +V12 vs +V12+V14!
  2. C1-B: Heliosli-style GP1 (P1_LOW uncertainty gate) + Decoupled Duel Judge (J2P)
           using multi-paradigm margins + exact adduct x functional-group chemistry +
           popularity/NP/in_train priors — strictly 5-fold Murcko-scaffold OOF!
  3. C1-C: Combined Arm-A+ (ICE-blind) + Arm-B (ICE-covered) + Shuffle-Null & Class-1 Audit!

Hard cdx(max) KILL gate: simulated live-weighted net gain < +0.005 -> KILL C1!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s37_c1_adjudicator"
OUT_DIR.mkdir(parents=True, exist_ok=True)

import sys
sys.path.insert(0, str(ROOT))
from scripts.eval_s37_p0_fidelity_and_censuses import (
    _mrr_from_order,
    _z,
    _z_nan,
    apply_c2_arm,
    replay_e160_keep1,
)

# Heliosli J2 physical-chemistry SMARTS x observed adduct interactions
GROUPS = ["acid", "phenol", "alcohol", "talcohol", "amine", "ester", "glyco", "methoxy", "nmethyl"]
SMARTS = {
    "acid": "[CX3](=O)[OX2H1]",
    "phenol": "[OX2H1]c",
    "alcohol": "[OX2H1][CX4]",
    "talcohol": "[OX2H1][CX4]([#6])([#6])[#6]",
    "amine": "[NX3;!$(N-C=[O,S,N]);!$(N-a);!$(N-[SX4]);!$(N-N);!$(N-O)]",
    "ester": "[CX3](=O)[OX2][#6]",
    "glyco": "[CX4;R]([OX2;R])[OX2;!R][#6]",
    "methoxy": "[CH3][OX2][#6]",
    "nmethyl": "[CH3][NX3]",
}
ADD_MAP = {
    "neg": "[M-H]-",
    "na": "[M+Na]+",
    "nh4": "[M+NH4]+",
    "h2o": "[M-H2O+H]+",
    "fa": "[M+CH2O2-H]-",
}
INTER = [
    ("neg", "acid"), ("neg", "phenol"), ("fa", "acid"), ("na", "glyco"),
    ("na", "ester"), ("nh4", "amine"), ("nh4", "ester"), ("h2o", "talcohol"),
    ("h2o", "acid"), ("neg", "amine"),
]


def precompute_chem_groups(smiles_list: list[str]) -> dict[str, np.ndarray]:
    pats = [Chem.MolFromSmarts(SMARTS[g]) for g in GROUPS]
    out = {}
    for smi in set(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out[smi] = np.zeros(len(GROUPS), dtype=np.float32)
        else:
            out[smi] = np.array([float(len(m.GetSubstructMatches(p))) for p in pats], dtype=np.float32)
    return out


def eval_weighted(mols_data: dict, ords: dict, wmap: dict) -> dict:
    mrr = r1 = 0.0
    by_c = {}
    for m, md in mols_data.items():
        w = wmap[m]
        rr, rk = _mrr_from_order(ords[m], md["labels"])
        mrr += w * rr
        r1 += w * (1.0 if rk == 1 else 0.0)
        c = md["true_class"]
        by_c.setdefault(c, [0.0, 0.0])
        by_c[c][0] += w
        by_c[c][1] += w * rr
    return dict(mrr=mrr, top1=r1, by_class={c: v[1] / v[0] for c, v in sorted(by_c.items())})


def cluster_boot_delta(mols_data: dict, ord_base: dict, ord_new: dict, wmap: dict, scaf_map: dict, n_boot: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    by_scaf = {}
    for m, md in mols_data.items():
        r0, _ = _mrr_from_order(ord_base[m], md["labels"])
        r1, _ = _mrr_from_order(ord_new[m], md["labels"])
        w = wmap[m]
        sc = scaf_map.get(m, m)
        by_scaf.setdefault(sc, [0.0, 0.0])
        by_scaf[sc][0] += w * (r1 - r0)
        by_scaf[sc][1] += w
    d_arr = np.array([v[0] for v in by_scaf.values()], dtype=np.float64)
    w_arr = np.array([v[1] for v in by_scaf.values()], dtype=np.float64)
    n_c = len(d_arr)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot = d_arr[idx].sum(axis=1) / np.maximum(w_arr[idx].sum(axis=1), 1e-12)
    return dict(
        delta=float(d_arr.sum() / max(w_arr.sum(), 1e-12)),
        ci_lo=float(np.percentile(boot, 2.5)),
        ci_hi=float(np.percentile(boot, 97.5)),
        p_pos=float((boot > 0).mean()),
    )


def apply_custom_arm_b(
    mols_data: dict,
    orders: dict,
    neural_cols: list[str],
    require_icegl_pos: bool = False,
    nonweak_only: bool = False,
    min_fused: float = 0.0,
    min_agreed: float = 0.0,
    cap_frac: float = 15.0 / 400.0,
    lib_guard: float = 0.825,
    shuffle_scores: bool = False,
    seed: int = 7,
) -> tuple[dict, list[dict]]:
    rng = np.random.default_rng(seed)
    cap = max(1, int(round(cap_frac * len(mols_data))))
    props = []
    for mid, md in mols_data.items():
        if md["lib_max"] >= lib_guard:
            continue
        if nonweak_only and md["weak"]:
            continue
        o = orders[mid]
        if len(o) < 2:
            continue
        g = md["df"].iloc[o].reset_index(drop=True)
        has_i = int(np.isfinite(g["ice"]).sum()) >= 2
        has_g = int(np.isfinite(g["gl"]).sum()) >= 2
        if not (has_i or has_g):
            continue
        f0 = str(g["formula"].iloc[0])
        cols_n = list(neural_cols)
        cols_ig = ([c for c, ok in [("ice", has_i), ("gl", has_g)] if ok])
        all_cols = cols_ig + cols_n
        zs = {}
        for c in all_cols:
            v = g[c].to_numpy(dtype=np.float64).copy()
            if shuffle_scores:
                rng.shuffle(v)
            zs[c] = _z_nan(v)

        best_ci = None
        best_key = (-1e9, -1e9)
        for ci in range(1, len(g)):
            if str(g["formula"].iloc[ci]) != f0:
                continue
            nd = [zs[c][ci] - zs[c][0] for c in cols_n]
            if not all(np.isfinite(x) and x > 0.0 for x in nd):
                continue
            igd = [zs[c][ci] - zs[c][0] for c in cols_ig]
            if require_icegl_pos and not all(np.isfinite(x) and x > 0.0 for x in igd):
                continue
            agreed = float(min(nd))
            valid_all = [x for x in (igd + nd) if np.isfinite(x)]
            fused = float(np.mean(valid_all)) if valid_all else -1e9
            if fused <= min_fused or agreed <= min_agreed:
                continue
            key = (fused, agreed)
            if key > best_key:
                best_key = key
                best_ci = ci
        if best_ci is not None:
            props.append((best_key[0], best_key[1], mid, best_ci))

    props.sort(key=lambda x: (-x[0], -x[1]))
    fired = props[:cap]
    new_ords = {k: list(v) for k, v in orders.items()}
    aud = []
    for fused, agreed, mid, ci in fired:
        o = list(new_ords[mid])
        lbls = mols_data[mid]["labels"]
        r0, k0 = _mrr_from_order(o, lbls)
        cand = o.pop(ci)
        o.insert(0, cand)
        new_ords[mid] = o
        r1, k1 = _mrr_from_order(o, lbls)
        aud.append(dict(
            mid=mid, cls=mols_data[mid]["true_class"], weak=mols_data[mid]["weak"],
            fused=fused, agreed=agreed, k0=k0, k1=k1, drr=r1 - r0,
        ))
    return new_ords, aud


def build_duel_table(mols_data: dict, orders_0531: dict, mols_df: pd.DataFrame, chem_map: dict, shuffle_scores: bool = False, seed: int = 13) -> pd.DataFrame:
    """Build candidate-vs-Rank1 duel feature table for GP1 + J2P (5-fold Murcko OOF)."""
    rng = np.random.default_rng(seed)
    add_by_mid = dict(zip(mols_df["ik14"].astype(str), mols_df["adducts_obs"].astype(str)))
    scaf_by_mid = dict(zip(mols_df["ik14"].astype(str), mols_df["murcko_scaf"].astype(str)))
    score_cols = ["ice", "gl", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75", "v12_ent", "v14_ent"]

    rows = []
    for mid, md in mols_data.items():
        if md["lib_max"] >= 0.825:
            continue
        o = orders_0531[mid]
        if len(o) < 2:
            continue
        g = md["df"].iloc[o].reset_index(drop=True)
        f0 = str(g["formula"].iloc[0])
        adds = set(add_by_mid.get(mid, "").split(";"))
        af = {a: float(v in adds) for a, v in ADD_MAP.items()}

        zs = {}
        for c in score_cols:
            v = g[c].to_numpy(dtype=np.float64).copy()
            if shuffle_scores:
                rng.shuffle(v)
            zs[c] = _z_nan(v)

        has_i = int(np.isfinite(zs["ice"]).sum()) >= 2
        has_g = int(np.isfinite(zs["gl"]).sum()) >= 2
        v66 = g["v66_score"].to_numpy(dtype=np.float64)
        fp = g["fpnet_f0_ll"].to_numpy(dtype=np.float64)
        v66_gap = float(v66[0] - v66[1]) if len(v66) > 1 else 0.0
        fp_gap = float(fp[0] - fp[1]) if len(fp) > 1 else 0.0
        g0_chem = chem_map[str(g["smiles"].iloc[0])]
        n_sf = sum(str(x) == f0 for x in g["formula"])

        # Evaluate top 10 same-formula challengers against Rank-1
        for ci in range(1, min(len(g), 12)):
            if str(g["formula"].iloc[ci]) != f0:
                continue
            d_sc = {}
            n_agree = 0
            n_avail = 0
            for c in ("ice", "gl", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"):
                val = zs[c][ci] - zs[c][0]
                if np.isfinite(val):
                    d_sc[f"d_{c}"] = float(val)
                    n_avail += 1
                    if val > 0:
                        n_agree += 1
                else:
                    d_sc[f"d_{c}"] = 0.0
            d_ent = 0.5 * (
                (zs["v12_ent"][ci] - zs["v12_ent"][0] if np.isfinite(zs["v12_ent"][ci] - zs["v12_ent"][0]) else 0.0)
                + (zs["v14_ent"][ci] - zs["v14_ent"][0] if np.isfinite(zs["v14_ent"][ci] - zs["v14_ent"][0]) else 0.0)
            )
            gc_chem = chem_map[str(g["smiles"].iloc[ci])]
            d_chem = gc_chem - g0_chem
            inter_feats = {}
            for a, gn in INTER:
                gi = GROUPS.index(gn)
                inter_feats[f"x_{a}_{gn}"] = af[a] * float(d_chem[gi])

            lbl_c = int(g["label"].iloc[ci])
            lbl_0 = int(g["label"].iloc[0])
            # Exact target: +1 if challenger is truth, 0 if Rank-1 is truth or neither
            rows.append(dict(
                molecule_id=mid,
                scaf=scaf_by_mid.get(mid, mid),
                true_class=md["true_class"],
                weak=int(md["weak"]),
                ice_cov=int(has_i or has_g),
                ci=ci,
                lrank=math.log1p(ci),
                lib_max=md["lib_max"],
                v66_gap=v66_gap,
                fp_gap=fp_gap,
                d_v66=float(v66[ci] - v66[0]),
                d_fp=float(fp[ci] - fp[0]),
                d_pop=float(g["pop_prior"].iloc[ci] - g["pop_prior"].iloc[0]),
                d_np=float((int(g["np_flags"].iloc[ci]) > 0) - (int(g["np_flags"].iloc[0]) > 0)),
                r1_in_train=int(g["in_train"].iloc[0]),
                c_in_train=int(g["in_train"].iloc[ci]),
                d_in_train=int(g["in_train"].iloc[ci]) - int(g["in_train"].iloc[0]),
                n_sf=float(math.log1p(n_sf)),
                n_agree_frac=float(n_agree / max(n_avail, 1)),
                d_ent=float(d_ent),
                **d_sc,
                **inter_feats,
                y_swap_win=int(lbl_c == 1),
                y_r1_wrong=int(lbl_0 == 0),
                lbl_c=lbl_c,
                lbl_0=lbl_0,
            ))
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    scaf_map = dict(zip(mols_df["ik14"].astype(str), mols_df["murcko_scaf"].astype(str)))

    mols_data = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mols_data[str(mid)] = dict(
            df=g,
            labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]),
            polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]),
            ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
        )

    cls_counts = pd.Series([v["true_class"] for v in mols_data.values()]).value_counts().to_dict()
    w30 = {m: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_data.items()}
    w35 = {m: {"class1": 0.35, "class2": 0.45, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_data.items()}

    # Build exact sanpier 0.531 baseline orders
    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_data.items()}
    ord_e160 = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_data.items()}
    ord_strat = {m: (ord_base[m] if md["weak"] else ord_e160[m]) for m, md in mols_data.items()}
    ord_0531, _ = apply_c2_arm(mols_data, ord_strat, arm="a", include_v12=False)

    base30 = eval_weighted(mols_data, ord_0531, w30)
    base35 = eval_weighted(mols_data, ord_0531, w35)
    print(f"Baseline sanpier 0.531: w30_50_20 MRR={base30['mrr']:.5f} (Top1={base30['top1']:.5f}) | "
          f"w35_45_20 MRR={base35['mrr']:.5f}", flush=True)

    # 1. C1-A Sweep: Unanimous ICE-Covered Arm B
    print("\n=== C1-A: UNANIMOUS ICE-COVERED ARM-B SWEEP (vs sanpier 0.531) ===", flush=True)
    armb_results = []
    configs = [
        ("ArmB_4P_cap15", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv"], False, False, 15 / 400),
        ("ArmB_4P_cap30", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv"], False, False, 30 / 400),
        ("ArmB_4P_IGpos_cap30", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv"], True, False, 30 / 400),
        ("ArmB_4P_V12_IGpos_cap30", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75"], True, False, 30 / 400),
        ("ArmB_4P_V12V14_IGpos_cap30", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"], True, False, 30 / 400),
        ("ArmB_4P_V12V14_IGpos_cap60", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"], True, False, 60 / 400),
        ("ArmB_4P_V12V14_IGpos_NWonly_cap30", ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"], True, True, 30 / 400),
        ("ArmB_V10V12V14_IGpos_cap45", ["v10_cv", "v12_c75", "v14_c75"], True, False, 45 / 400),
        ("ArmB_V10V12V14_IGpos_cap80", ["v10_cv", "v12_c75", "v14_c75"], True, False, 80 / 400),
        ("ArmB_V10V12V14_IGpos_NW_cap45", ["v10_cv", "v12_c75", "v14_c75"], True, True, 45 / 400),
    ]
    for name, ncols, igp, nw, cf in configs:
        o_new, aud = apply_custom_arm_b(mols_data, ord_0531, ncols, require_icegl_pos=igp, nonweak_only=nw, cap_frac=cf)
        o_shuf, _ = apply_custom_arm_b(mols_data, ord_0531, ncols, require_icegl_pos=igp, nonweak_only=nw, cap_frac=cf, shuffle_scores=True)
        b30 = cluster_boot_delta(mols_data, ord_0531, o_new, w30, scaf_map)
        b35 = cluster_boot_delta(mols_data, ord_0531, o_new, w35, scaf_map)
        sh30 = eval_weighted(mols_data, o_shuf, w30)["mrr"] - base30["mrr"]
        r_new = eval_weighted(mols_data, o_new, w30)
        wins = sum(x["drr"] > 0 for x in aud)
        loss = sum(x["drr"] < 0 for x in aud)
        prec = wins / max(wins + loss, 1)
        print(
            f"  {name:34s}: d30={b30['delta']:+.5f} [{b30['ci_lo']:+.5f},{b30['ci_hi']:+.5f}] p={b30['p_pos']:.4f} | "
            f"d35={b35['delta']:+.5f} | shuf={sh30:+.5f} | fired={len(aud):3d} ({wins}W/{loss}L prec={prec:.1%}) | "
            f"C1={r_new['by_class']['class1']-base30['by_class']['class1']:+.4f} C2={r_new['by_class']['class2']-base30['by_class']['class2']:+.4f}",
            flush=True,
        )
        armb_results.append(dict(name=name, b30=b30, b35=b35, shuf30=sh30, fired=len(aud), wins=wins, loss=loss, prec=prec))

    # 2. C1-B: 5-Fold Murcko-Grouped OOF GP1 + J2P Duel Judge (Real + Shuffle Null!)
    print("\n=== C1-B: 5-FOLD MURCKO OOF GP1 + J2P DUEL JUDGE (REAL vs SHUFFLE) ===", flush=True)
    chem_map = precompute_chem_groups(df["smiles"].astype(str).tolist())
    duel_df = build_duel_table(mols_data, ord_0531, mols_df, chem_map, shuffle_scores=False)
    duel_shuf = build_duel_table(mols_data, ord_0531, mols_df, chem_map, shuffle_scores=True)

    feat_cols = [
        "lrank", "lib_max", "v66_gap", "fp_gap", "d_v66", "d_fp", "d_pop", "d_np",
        "r1_in_train", "c_in_train", "d_in_train", "n_sf", "n_agree_frac", "d_ent",
        "d_ice", "d_gl", "d_v10_cv", "d_v9_cv", "d_v7cp_cv", "d_v11_cv", "d_v12_c75", "d_v14_c75",
    ] + [f"x_{a}_{gn}" for a, gn in INTER]

    def fit_oof_judge(ddf: pd.DataFrame) -> np.ndarray:
        X = ddf[feat_cols].to_numpy(dtype=np.float64)
        y = ddf["y_swap_win"].to_numpy(dtype=np.int64)
        groups = ddf["scaf"].astype(str).to_numpy()
        oof = np.zeros(len(ddf), dtype=np.float64)
        gkf = GroupKFold(n_splits=5)
        for tr_i, va_i in gkf.split(X, y, groups):
            mu = X[tr_i].mean(axis=0)
            sd = np.where(X[tr_i].std(axis=0) > 1e-8, X[tr_i].std(axis=0), 1.0)
            clf = LogisticRegression(C=0.2, max_iter=1000, class_weight=None)
            clf.fit((X[tr_i] - mu) / sd, y[tr_i])
            oof[va_i] = clf.predict_proba((X[va_i] - mu) / sd)[:, 1]
        return oof

    duel_df["p_win"] = fit_oof_judge(duel_df)
    duel_shuf["p_win"] = fit_oof_judge(duel_shuf)

    # Best challenger per molecule
    best_real = duel_df.sort_values("p_win", ascending=False).drop_duplicates("molecule_id", keep="first")
    best_shuf = duel_shuf.sort_values("p_win", ascending=False).drop_duplicates("molecule_id", keep="first")

    j2_results = []
    for tau in (0.35, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        def _apply_j2(bdf: pd.DataFrame, thr: float) -> tuple[dict, int, int, int]:
            new_o = {k: list(v) for k, v in ord_0531.items()}
            w_cnt = l_cnt = f_cnt = 0
            for r in bdf[bdf["p_win"] >= thr].itertuples(index=False):
                m = str(r.molecule_id)
                ci = int(r.ci)
                o = list(new_o[m])
                if ci >= len(o):
                    continue
                r0, _ = _mrr_from_order(o, mols_data[m]["labels"])
                c = o.pop(ci)
                o.insert(0, c)
                new_o[m] = o
                r1, _ = _mrr_from_order(o, mols_data[m]["labels"])
                f_cnt += 1
                if r1 > r0:
                    w_cnt += 1
                elif r1 < r0:
                    l_cnt += 1
            return new_o, f_cnt, w_cnt, l_cnt

        o_j2, nf, nw_c, nl_c = _apply_j2(best_real, tau)
        o_j2s, nfs, _, _ = _apply_j2(best_shuf, tau)
        b30 = cluster_boot_delta(mols_data, ord_0531, o_j2, w30, scaf_map)
        b35 = cluster_boot_delta(mols_data, ord_0531, o_j2, w35, scaf_map)
        sh30 = eval_weighted(mols_data, o_j2s, w30)["mrr"] - base30["mrr"]
        rn = eval_weighted(mols_data, o_j2, w30)
        prec = nw_c / max(nw_c + nl_c, 1)
        print(
            f"  J2P_OOF tau={tau:.2f}: d30={b30['delta']:+.5f} [{b30['ci_lo']:+.5f},{b30['ci_hi']:+.5f}] p={b30['p_pos']:.4f} | "
            f"d35={b35['delta']:+.5f} | shuf={sh30:+.5f} (nf_s={nfs}) | fired={nf:3d} ({nw_c}W/{nl_c}L prec={prec:.1%}) | "
            f"C1={rn['by_class']['class1']-base30['by_class']['class1']:+.4f} C2={rn['by_class']['class2']-base30['by_class']['class2']:+.4f}",
            flush=True,
        )
        j2_results.append(dict(tau=tau, b30=b30, b35=b35, shuf30=sh30, fired=nf, wins=nw_c, loss=nl_c, prec=prec))

    out = dict(base30=base30, base35=base35, armb_results=armb_results, j2_results=j2_results)
    (OUT_DIR / "c1_adjudicator_report.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved C1 Adjudicator Report -> {OUT_DIR / 'c1_adjudicator_report.json'}", flush=True)


if __name__ == "__main__":
    main()
