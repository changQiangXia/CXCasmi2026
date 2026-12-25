"""Rigorous adversarial verification of fe_D.pt (DreamsFP) and fpnet_f0 on Class-3 VT0 (N=350).

Checks every possible confound & failure mode:
  1. Strict provenance check: confirm 0% overlap of truths & decoys with train.parquet / pool_meta.parquet.
  2. Standalone & incremental MRR@25 / MRR@8 / MRR@4 / R@1 on top of S16a Dual-FIORA (fiora_fr + fiora_cd).
  3. Full subgroup stratification:
     - truth_pc == 0 (TRUE Class-3, not in PubChem) vs truth_pc == 1 (Class-2 zero-pool)
     - ingest_lib (to rule out DreaMS SSL GeMS/MassIVE pretraining confound!)
     - instrument_group (timsTOF/QTOF/Orbitrap/Other)
     - polarity (pos_only / neg_only / dual)
     - has_ce == 1 vs has_ce == 0
     - n_window size strata (<=25, 26..100, >100)
  4. Strict 5-fold Murcko-scaffold nested CV (out-of-fold weight selection) with 10,000 paired bootstraps.
  5. Exact vt_core.merge (VT_RULE: c=1.0, c1=1.5, fill=[3,8], preserving d['s'] multiset) replay simulation
     against synthetic tower baselines (rank-1 weak/strong) to verify rank-1 promotion precision vs harm.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = "/root/autodl-tmp/enveda-casmi-2026"
DS_ROOT = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets"
VT_PARQ = f"{ROOT}/experiments/bet1-class3-vt0/class3_vt0_top100_fiora_scores.parquet"
VT_SPEC = f"{ROOT}/experiments/bet1-class3-vt0/class3_vt0_top100_specs.parquet"
POOL_META = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet"
OUT_DIR = f"{ROOT}/experiments/verify-dreamsfp"


def zscore(x: np.ndarray, bad: float = -5.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.full(len(x), bad, dtype=np.float64)
    if ok.sum() > 1:
        sd = float(x[ok].std())
        out[ok] = (x[ok] - float(x[ok].mean())) / (sd if sd > 1e-12 else 1.0)
    elif ok.sum() == 1:
        out[ok] = 0.0
    return out


def murcko_scaffold(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return "INVALID"
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    return sc if sc else f"ACYCLIC_{Chem.MolToSmiles(m, isomericSmiles=False)}"


def make_scaffold_folds(mols: list[str], truth_smis: dict[str, str], n_folds: int = 5, seed: int = 20261206) -> dict[str, int]:
    groups = defaultdict(list)
    for m in mols:
        groups[murcko_scaffold(truth_smis[m])].append(m)
    # Sort groups by descending size, deterministic tie-break
    rng = np.random.default_rng(seed)
    items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_sizes = [0] * n_folds
    mol_fold = {}
    for _, members in items:
        min_sz = min(fold_sizes)
        cands = [f for f, sz in enumerate(fold_sizes) if sz == min_sz]
        f = int(rng.choice(cands))
        for m in members:
            mol_fold[m] = f
        fold_sizes[f] += len(members)
    return mol_fold


def eval_scores(mol_data: dict, mols: list[str], score_fn) -> dict:
    """Return per-mol arrays of RR@25, RR@8, RR@4, R@1, R@8, R@25."""
    n = len(mols)
    rr25 = np.zeros(n)
    rr8 = np.zeros(n)
    rr4 = np.zeros(n)
    r1 = np.zeros(n)
    r8 = np.zeros(n)
    r25 = np.zeros(n)
    top1_s = np.zeros(n)
    top1_is_truth = np.zeros(n)

    for i, m in enumerate(mols):
        d = mol_data[m]
        sc = score_fn(d)
        order = np.argsort(-sc, kind="stable")
        is_t = d["is_truth"][order]
        pos = np.flatnonzero(is_t)
        if len(pos):
            rk = int(pos[0]) + 1
            if rk <= 25:
                rr25[i] = 1.0 / rk
                r25[i] = 1.0
            if rk <= 8:
                rr8[i] = 1.0 / rk
                r8[i] = 1.0
            if rk <= 4:
                rr4[i] = 1.0 / rk
            if rk == 1:
                r1[i] = 1.0
        top1_s[i] = float(d["vt_s"][order[0]])
        top1_is_truth[i] = float(is_t[0])
    return dict(rr25=rr25, rr8=rr8, rr4=rr4, r1=r1, r8=r8, r25=r25, top1_s=top1_s, top1_is_truth=top1_is_truth)


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(1)
    return dict(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=float(d.mean()),
        ci95=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        p_gt0=float((bd > 0).mean()),
        wins=int((d > 1e-12).sum()),
        losses=int((d < -1e-12).sum()),
    )


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_parquet(VT_PARQ)
    sp = pd.read_parquet(VT_SPEC)
    pool_keys = set(pd.read_parquet(POOL_META, columns=["key"])["key"].astype(str))

    # 1. Strict provenance check
    truth_rows = df[df["is_truth"] == 1]
    n_truth_in_pool = int(truth_rows["scorer_key"].astype(str).isin(pool_keys).sum())
    n_cand_in_pool = int(df["scorer_key"].astype(str).isin(pool_keys).sum())
    print(f"=== VT0 PROVENANCE CHECK (N={df['molecule_id'].nunique()} mols, {len(df):,} cand rows) ===")
    print(f"  Truths in pool_meta (train U COCONUT): {n_truth_in_pool}/{len(truth_rows)}")
    print(f"  All cands in pool_meta (train U COCONUT): {n_cand_in_pool}/{len(df)}")

    # Polarity per mol from VT_SPEC
    mol_pol = {}
    for mid, g in sp.groupby("molecule_id"):
        modes = set(str(x).lower() for x in g["ionization_mode"].tolist())
        has_pos = any("pos" in x for x in modes)
        has_neg = any("neg" in x for x in modes)
        mol_pol[str(mid)] = "dual" if (has_pos and has_neg) else ("pos_only" if has_pos else "neg_only")

    # Prepare per-mol arrays (respecting exact production K=40 neural_rerank horizon AND full K=100!)
    mols = []
    mol_data = {}
    truth_smis = {}
    mol_meta = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        mid = str(mid)
        g = g.sort_values("vt_rank", kind="stable").reset_index(drop=True)
        mols.append(mid)
        t_pos = np.flatnonzero(g["is_truth"].values == 1)
        truth_smis[mid] = str(g["smiles"].iloc[t_pos[0]]) if len(t_pos) else str(g["smiles"].iloc[0])
        mol_meta[mid] = dict(
            truth_pc=int(g["truth_pc"].iloc[0]),
            has_ce=int(g["has_ce"].iloc[0]),
            ingest_lib=str(g["ingest_lib"].iloc[0]),
            instrument_group=str(g["instrument_group"].iloc[0]),
            n_window=int(g["n_window"].iloc[0]),
            polarity=mol_pol.get(mid, "unknown"),
        )
        # Precompute top-40 and top-100 z-scores (production neural_rerank uses NEURAL_K=40!)
        n = len(g)
        vt_s = g["vt_s"].values.astype(np.float64)
        fz = g["fz"].values.astype(np.float64)
        fz_mean = float(g["fz_mean"].iloc[0])
        fz_sd = float(g["fz_sd"].iloc[0]) or 1.0
        prior = g["prior"].values.astype(np.float64)
        f_fr = g["fiora_fr"].values.astype(np.float64)
        f_cd = g["fiora_cd"].values.astype(np.float64)
        d_raw = g["dreams_fp_D"].values.astype(np.float64)
        f0_raw = g["fpnet_f0"].values.astype(np.float64)
        mol_data[mid] = dict(
            n=n,
            vt_s=vt_s,
            fz=fz,
            fz_mean=fz_mean,
            fz_sd=fz_sd,
            prior=prior,
            is_truth=(g["is_truth"].values == 1),
            f_fr=f_fr,
            f_cd=f_cd,
            d_raw=d_raw,
            f0_raw=f0_raw,
            z_fr_all=zscore(f_fr),
            z_cd_all=zscore(f_cd),
            z_d_all=zscore(d_raw),
            z_f0_all=zscore(f0_raw),
        )

    def make_rerank_fn(w_fr, w_cd, w_d, w_f0, kn=40):
        """Exact vt_core.neural_rerank(kn): reorders ONLY the first kn candidates, leaves kn: unchanged."""
        def fn(d):
            n = d["n"]
            k = min(kn, n)
            out = np.arange(n, 0, -1, dtype=np.float64) - 1e6  # tail preserves original order
            if k < 2:
                return d["vt_s"]
            comb = d["vt_s"][:k].copy()
            if w_fr:
                comb += w_fr * zscore(d["f_fr"][:k])
            if w_cd:
                comb += w_cd * zscore(d["f_cd"][:k])
            if w_d:
                comb += w_d * zscore(d["d_raw"][:k])
            if w_f0:
                comb += w_f0 * zscore(d["f0_raw"][:k])
            # Shift comb so top-k stay strictly ahead of tail k:
            out[:k] = comb - comb.min() + 1.0
            return out
        return fn

    # Standalone diagnostics
    print("\n=== STANDALONE RANKING ON VT0 TOP-100 (N=350) ===")
    for nm, fn in [
        ("VT0_base (vt_s: A+B+f0 + prior)", lambda d: d["vt_s"]),
        ("fz_only (A+B+f0 raw f.z)", lambda d: d["fz"]),
        ("dreams_fp_D ONLY", lambda d: d["d_raw"]),
        ("fpnet_f0 ONLY", lambda d: d["f0_raw"]),
        ("fiora_fr ONLY", lambda d: d["f_fr"]),
        ("fiora_cd ONLY", lambda d: d["f_cd"]),
        ("S16a Prod (vt_s + 0.35*fr + 0.35*cd, K=40)", make_rerank_fn(0.35, 0.35, 0.0, 0.0, kn=40)),
        ("S16a Prod (vt_s + 0.35*fr + 0.35*cd, K=100)", make_rerank_fn(0.35, 0.35, 0.0, 0.0, kn=100)),
    ]:
        r = eval_scores(mol_data, mols, fn)
        print(f"  {nm:<46s} | MRR@25={r['rr25'].mean():.4f} MRR@8={r['rr8'].mean():.4f} MRR@4={r['rr4'].mean():.4f} R@1={r['r1'].mean():.3f} R@8={r['r8'].mean():.3f}")

    # Test predeclared configs at EXACT production K=40 (and K=100 for comparison) ON TOP OF S16a Dual-FIORA!
    s16a_40 = eval_scores(mol_data, mols, make_rerank_fn(0.35, 0.35, 0.0, 0.0, kn=40))
    s16a_100 = eval_scores(mol_data, mols, make_rerank_fn(0.35, 0.35, 0.0, 0.0, kn=100))

    configs = [
        ("S16a + fe_D(0.35) [K=40]", 0.35, 0.35, 0.35, 0.0, 40),
        ("S16a + fe_D(0.50) [K=40]", 0.35, 0.35, 0.50, 0.0, 40),
        ("S16a + fe_D(0.75) [K=40]", 0.35, 0.35, 0.75, 0.0, 40),
        ("S16a + f0(0.35) [K=40]", 0.35, 0.35, 0.0, 0.35, 40),
        ("S16a + fe_D(0.35) + f0(0.35) [K=40]", 0.35, 0.35, 0.35, 0.35, 40),
        ("S16a + fe_D(0.50) + f0(0.35) [K=40]", 0.35, 0.35, 0.50, 0.35, 40),
        ("S16a + fe_D(0.50) [K=100]", 0.35, 0.35, 0.50, 0.0, 100),
        ("S16a + fe_D(0.35) + f0(0.35) [K=100]", 0.35, 0.35, 0.35, 0.35, 100),
    ]

    report = {"n_mols": len(mols), "provenance": {"truth_in_pool": n_truth_in_pool, "cand_in_pool": n_cand_in_pool}, "configs": [], "subgroups": {}, "nested_cv": {}}

    print("\n=== INCREMENTAL LIFT OVER S16a DUAL-FIORA (N=350) ===")
    for nm, wfr, wcd, wd, wf0, kn in configs:
        ref = s16a_40 if kn == 40 else s16a_100
        res = eval_scores(mol_data, mols, make_rerank_fn(wfr, wcd, wd, wf0, kn=kn))
        b25 = paired_boot(res["rr25"], ref["rr25"])
        b8 = paired_boot(res["rr8"], ref["rr8"])
        b4 = paired_boot(res["rr4"], ref["rr4"])
        rec = dict(name=nm, kn=kn, w_d=wd, w_f0=wf0, mrr25=b25, mrr8=b8, mrr4=b4, r1=float(res["r1"].mean()))
        report["configs"].append(rec)
        print(
            f"  {nm:<38s} | MRR@25={b25['mean_a']:.4f} ({b25['delta']:+.4f} [{b25['ci95'][0]:+.4f},{b25['ci95'][1]:+.4f}] P>0={b25['p_gt0']:.3f} W/L={b25['wins']}/{b25['losses']}) "
            f"| MRR@8={b8['delta']:+.4f} MRR@4={b4['delta']:+.4f} R@1={res['r1'].mean():.3f}"
        )

    # Subgroup audit for the two key candidates at EXACT production K=40:
    # (1) S16a + fe_D(0.50) [K=40]  and  (2) S16a + fe_D(0.35) + f0(0.35) [K=40]
    key_arms = {
        "fe_D_0.50_K40": eval_scores(mol_data, mols, make_rerank_fn(0.35, 0.35, 0.50, 0.0, kn=40)),
        "fe_D_0.35_f0_0.35_K40": eval_scores(mol_data, mols, make_rerank_fn(0.35, 0.35, 0.35, 0.35, kn=40)),
    }
    meta_df = pd.DataFrame([dict(molecule_id=m, **mol_meta[m]) for m in mols])
    meta_df["win_bin"] = pd.cut(meta_df["n_window"], bins=[0, 25, 100, 1000000], labels=["<=25", "26..100", ">100"]).astype(str)

    for arm_name, arm_res in key_arms.items():
        print(f"\n=== SUBGROUP AUDIT: {arm_name} vs S16a [K=40] ===")
        sub_rep = {}
        for col in ("truth_pc", "ingest_lib", "polarity", "has_ce", "instrument_group", "win_bin"):
            sub_rep[col] = {}
            print(f"  -- By {col} --")
            for val, idx in meta_df.groupby(col).groups.items():
                ix = np.array(list(idx), dtype=int)
                if len(ix) < 3:
                    continue
                b25 = paired_boot(arm_res["rr25"][ix], s16a_40["rr25"][ix], n_boot=4000)
                b4 = paired_boot(arm_res["rr4"][ix], s16a_40["rr4"][ix], n_boot=4000)
                sub_rep[col][str(val)] = dict(n=int(len(ix)), mrr25=b25, mrr4=b4)
                print(
                    f"    {str(val):<24s} (N={len(ix):3d}): MRR@25 {b25['mean_b']:.4f}->{b25['mean_a']:.4f} "
                    f"({b25['delta']:+.4f} [{b25['ci95'][0]:+.4f},{b25['ci95'][1]:+.4f}] P>0={b25['p_gt0']:.3f} W/L={b25['wins']}/{b25['losses']}) | ΔMRR@4={b4['delta']:+.4f}"
                )
        report["subgroups"][arm_name] = sub_rep

    # 4. Strict 5-fold Murcko-scaffold nested CV (K=40)
    print("\n=== STRICT 5-FOLD MURCKO-SCAFFOLD NESTED CV (K=40, vs S16a) ===")
    mol_fold = make_scaffold_folds(mols, truth_smis, n_folds=5, seed=20261206)
    fold_arr = np.array([mol_fold[m] for m in mols])

    grid_D_only = [(0.0, 0.0), (0.20, 0.0), (0.35, 0.0), (0.50, 0.0), (0.75, 0.0), (1.0, 0.0)]
    grid_D_f0 = [(wd, wf0) for wd in (0.0, 0.25, 0.35, 0.50, 0.75) for wf0 in (0.0, 0.20, 0.35, 0.50)]

    for gname, grid in [("NestedCV_fe_D_only", grid_D_only), ("NestedCV_fe_D_plus_f0", grid_D_f0)]:
        # Precompute per-mol RR@25 for every grid point
        grid_rr25 = {pt: eval_scores(mol_data, mols, make_rerank_fn(0.35, 0.35, pt[0], pt[1], kn=40))["rr25"] for pt in grid}
        grid_rr4 = {pt: eval_scores(mol_data, mols, make_rerank_fn(0.35, 0.35, pt[0], pt[1], kn=40))["rr4"] for pt in grid}
        oof_rr25 = np.zeros(len(mols))
        oof_rr4 = np.zeros(len(mols))
        chosen = []
        for f in range(5):
            tr_m = (fold_arr != f)
            va_m = (fold_arr == f)
            best_pt = max(grid, key=lambda pt: float(grid_rr25[pt][tr_m].mean()))
            chosen.append(dict(fold=f, n_val=int(va_m.sum()), best_w_d=best_pt[0], best_w_f0=best_pt[1]))
            oof_rr25[va_m] = grid_rr25[best_pt][va_m]
            oof_rr4[va_m] = grid_rr4[best_pt][va_m]
        b25_all = paired_boot(oof_rr25, s16a_40["rr25"])
        b4_all = paired_boot(oof_rr4, s16a_40["rr4"])
        pc0_m = (meta_df["truth_pc"].values == 0)
        b25_pc0 = paired_boot(oof_rr25[pc0_m], s16a_40["rr25"][pc0_m])
        b4_pc0 = paired_boot(oof_rr4[pc0_m], s16a_40["rr4"][pc0_m])
        report["nested_cv"][gname] = dict(chosen_per_fold=chosen, all_350_mrr25=b25_all, all_350_mrr4=b4_all, pc0_200_mrr25=b25_pc0, pc0_200_mrr4=b4_pc0)
        print(f"  {gname}: chosen={[(c['best_w_d'], c['best_w_f0']) for c in chosen]}")
        print(f"    ALL_350:       MRR@25 {b25_all['mean_b']:.4f}->{b25_all['mean_a']:.4f} ({b25_all['delta']:+.4f} [{b25_all['ci95'][0]:+.4f},{b25_all['ci95'][1]:+.4f}] P>0={b25_all['p_gt0']:.3f} W/L={b25_all['wins']}/{b25_all['losses']}) | ΔMRR@4={b4_all['delta']:+.4f}")
        print(f"    TRUE_C3_pc0:   MRR@25 {b25_pc0['mean_b']:.4f}->{b25_pc0['mean_a']:.4f} ({b25_pc0['delta']:+.4f} [{b25_pc0['ci95'][0]:+.4f},{b25_pc0['ci95'][1]:+.4f}] P>0={b25_pc0['p_gt0']:.3f} W/L={b25_pc0['wins']}/{b25_pc0['losses']}) | ΔMRR@4={b4_pc0['delta']:+.4f}")

    # 5. Exact VT_RULE merge simulation (c1=1.5, fill=[3,8], preserving d['s'] multiset!)
    # When neural_rerank reorders top-40, each candidate keeps its OWN original vt_s (d['s']), so VT_RULE
    # only promotes new[0] to rank 1 if new[0]'s original vt_s > tz[0] + 1.5!
    # Check across realistic tz[0] (tower rank-1 z-score) thresholds how often rank-1 promotion fires & its precision!
    print("\n=== EXACT VT_RULE (c1=1.5, fill=[3,8], d['s'] PRESERVED) PROMOTION AUDIT ===")
    vt_rule_rep = []
    for nm, res in [("S16a_K40", s16a_40), ("fe_D_0.50_K40", key_arms["fe_D_0.50_K40"]), ("fe_D_0.35_f0_0.35_K40", key_arms["fe_D_0.35_f0_0.35_K40"])]:
        row = dict(name=nm, thresholds={})
        for tz0 in (1.0, 1.5, 2.0, 2.5):
            fires = (res["top1_s"] > tz0 + 1.5)
            n_f = int(fires.sum())
            prec = float(res["top1_is_truth"][fires].mean()) if n_f else 0.0
            n_ok = int(res["top1_is_truth"][fires].sum())
            # Also compute fill=[3,8] end-to-end MRR assuming truth is NOT in tower (Class 3!):
            # If promoted -> rank 1 (RR=1.0), else if in top-8 of VT -> rank = 2 + vt_rank (slots 3..10), else 0!
            # Wait: let's compute exact MRR under VT_RULE for Class-3 (truth absent from tower)!
            # If promoted & top1 is truth -> rank 1; if promoted & top1 wrong -> remaining top-7 take ranks 4..10;
            # if not promoted -> top-8 take ranks 3..10!
            rr_c3 = np.zeros(len(mols))
            for i, m in enumerate(mols):
                d = mol_data[m]
                # Re-extract order for this arm
                if nm == "S16a_K40":
                    sc = make_rerank_fn(0.35, 0.35, 0.0, 0.0, 40)(d)
                elif nm == "fe_D_0.50_K40":
                    sc = make_rerank_fn(0.35, 0.35, 0.50, 0.0, 40)(d)
                else:
                    sc = make_rerank_fn(0.35, 0.35, 0.35, 0.35, 40)(d)
                order = np.argsort(-sc, kind="stable")
                is_t = d["is_truth"][order]
                s_ord = d["vt_s"][order]
                pos = np.flatnonzero(is_t)
                if not len(pos):
                    continue
                rk = int(pos[0]) + 1
                prom = bool(s_ord[0] > tz0 + 1.5)
                if prom:
                    if rk == 1:
                        rr_c3[i] = 1.0
                    elif rk <= 8:
                        rr_c3[i] = 1.0 / (rk + 2)  # tower[0], tower[1] at 2,3; vt[1..7] at 4..10
                else:
                    if rk <= 8:
                        rr_c3[i] = 1.0 / (rk + 2)  # tower[0], tower[1] at 1,2; vt[0..7] at 3..10
            row["thresholds"][f"tz0={tz0}"] = dict(fired=n_f, correct=n_ok, precision=prec, c3_merged_mrr=float(rr_c3.mean()))
        vt_rule_rep.append(row)
        s_str = " | ".join(
            f"tz0={tz0}: fire={row['thresholds'][f'tz0={tz0}']['fired']} ok={row['thresholds'][f'tz0={tz0}']['correct']} "
            f"(prec={row['thresholds'][f'tz0={tz0}']['precision']:.3f}) C3_MRR={row['thresholds'][f'tz0={tz0}']['c3_merged_mrr']:.4f}"
            for tz0 in (1.0, 1.5, 2.0, 2.5)
        )
        print(f"  {nm:<24s}: {s_str}")

    report["vt_rule_audit"] = vt_rule_rep
    out_json = f"{OUT_DIR}/vt0_rigorous_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
