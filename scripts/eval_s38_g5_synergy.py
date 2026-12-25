#!/usr/bin/env python3
"""CPU-only Strict Fold-0 OOF G5 Synergy Benchmark on 1,321 P0 molecules.

Compares:
  0. Pure V66AG baseline
  1. Pure sanpier 0.531 (4P ArmA)
  2. S37a (S5_LOCKED: 6P + ICE/GL, 4 branches)
  3. S38 Zero-Param C1 extensions (adding Paradigm-2 S38-SpecBiEnc)
  4. S38 Zero-Param Ranks 2-25 Multi-Paradigm Fusion (V12+V14+S38+ICE+GL)
  5. Strict 5-fold Molecule-Disjoint OOF Ridge/LogReg & LightGBM LambdaRank (9 models + conf-gated Rank-1)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s37_c1_adjudicator import select_s37a_swaps  # noqa: E402


def eval_lists_mrr(df: pd.DataFrame, lists: dict[str, list[str]]) -> dict:
    # Map (mid, smiles) -> label
    lab = {}
    meta = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        m = str(mid)
        lab[m] = dict(zip(grp["smiles"].astype(str), grp["label"].astype(int)))
        meta[m] = (str(grp["polarity"].iloc[0]), bool(grp["weak"].iloc[0]), str(grp["true_class"].iloc[0]))

    def _agg(mids):
        rrs, t1s = [], []
        for m in mids:
            L = lists[m][:25]
            lm = lab[m]
            rk = 0
            for idx, s in enumerate(L, 1):
                if lm.get(s, 0) > 0:
                    rk = idx
                    break
            rrs.append(1.0 / rk if rk > 0 else 0.0)
            t1s.append(1.0 if rk == 1 else 0.0)
        return {"n": len(mids), "mrr25": round(float(np.mean(rrs)), 5), "top1": round(float(np.mean(t1s)), 5)}

    all_m = sorted(lists.keys())
    return {
        "ALL": _agg(all_m),
        "pos_only": _agg([m for m in all_m if meta[m][0] == "pos_only"]),
        "dual": _agg([m for m in all_m if meta[m][0] == "dual"]),
        "neg_only": _agg([m for m in all_m if meta[m][0] == "neg_only"]),
        "weak": _agg([m for m in all_m if meta[m][1]]),
        "class1": _agg([m for m in all_m if meta[m][2] == "class1"]),
        "class2": _agg([m for m in all_m if meta[m][2] == "class2"]),
    }


def apply_swaps(base_lists: dict[str, list[str]], picks: dict[str, tuple[str, str]]) -> dict[str, list[str]]:
    out = {}
    for m, L in base_lists.items():
        if m in picks:
            _, chal = picks[m]
            if chal in L:
                out[m] = [chal] + [s for s in L if s != chal]
                continue
        out[m] = list(L)
    return out


def zscore_vec(v: np.ndarray) -> np.ndarray:
    ok = np.isfinite(v)
    out = np.zeros_like(v, dtype=np.float64)
    if ok.sum() < 2:
        return out
    sd = float(np.std(v[ok], ddof=0))
    if sd < 1e-9:
        return out
    out[ok] = (v[ok] - float(np.mean(v[ok]))) / sd
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    p0_mols = pd.read_parquet(ROOT / "experiments" / "s37_p0_ruler" / "p0_molecules.parquet")
    q_nm_map = dict(zip(p0_mols["ik14"].astype(str), p0_mols["q_nm"].astype(float)))

    # Build S37a state dict from df
    base_lists = {}
    lib_max = {}
    weak_set = set()
    formula_d = {}
    key_d = {}
    mass_d = {}
    state = {k: {} for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out", "_s38_out")}

    col_map = {
        "_ice_out": "ice",
        "_gl_out": "gl",
        "_v10_out": "v10_cv",
        "_v9_out": "v9_cv",
        "_cp_out": "v7cp_cv",
        "_v11_out": "v11_cv",
        "_v12_ens_out": "v12_c75",
        "_v14_out": "v14_c75",
        "_s38_out": "s38_raw",
    }

    for mid, grp in df.groupby("molecule_id", sort=False):
        m = str(mid)
        grp = grp.sort_values("base_rank")
        smis = grp["smiles"].astype(str).tolist()
        base_lists[m] = smis
        lib_max[m] = float(grp["lib_max"].iloc[0])
        if bool(grp["weak"].iloc[0]):
            weak_set.add(m)
        for s, f, k, em in zip(smis, grp["formula"].astype(str), grp["cand_key"].astype(str), grp["exact_mass"].astype(float)):
            formula_d[s] = f
            key_d[s] = k
            mass_d[s] = em
        for sk, col in col_map.items():
            state[sk][m] = dict(zip(smis, grp[col].astype(float)))

    results = {}
    results["0_V66AG_base"] = eval_lists_mrr(df, base_lists)

    # 1. Exact S37a (S5_LOCKED)
    picks_s37, audit_s37 = select_s37a_swaps(
        base_lists,
        state,
        lib_max,
        weak_set,
        q_nm_map,
        formula_fn=lambda s: formula_d.get(s),
        key_fn=lambda s: key_d.get(s),
        mass_fn=lambda s: mass_d.get(s),
        scale_caps_to_n=True,
    )
    lists_s37 = apply_swaps(base_lists, picks_s37)
    results["1_S37a_S5_LOCKED"] = eval_lists_mrr(df, lists_s37)
    results["1_S37a_swaps"] = audit_s37.get("branch_counts", {})

    # 2. S37a + Ranks 2-25 Multi-Paradigm Fusion (LOCK Rank 1, rerank R2-25 using z(base_rank) + P1(V10,V12,V14) + P2(S38) + IG)
    for w_p2 in [0.0, 0.25, 0.45, 0.65]:
        r2_lists = {}
        for mid, grp in df.groupby("molecule_id", sort=False):
            m = str(mid)
            L = list(lists_s37[m])
            if len(L) <= 2:
                r2_lists[m] = L
                continue
            head, tail = L[0], L[1:]
            # Map smiles -> row
            rmap = {str(r.smiles): r for r in grp.itertuples(index=False)}
            n_t = len(tail)
            # Base rank prior inside tail
            rr_prior = np.array([1.0 / (2.0 + i) for i in range(n_t)], dtype=np.float64)
            z_rr = zscore_vec(rr_prior)
            # Paradigm-1 forward mean z
            p1_cols = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"]
            p1_z = np.mean([zscore_vec(np.array([getattr(rmap[s], c) for s in tail], dtype=np.float64)) for c in p1_cols], axis=0)
            # IG mean z (only if finite)
            z_ice = zscore_vec(np.array([rmap[s].ice for s in tail], dtype=np.float64))
            z_gl = zscore_vec(np.array([rmap[s].gl for s in tail], dtype=np.float64))
            has_ig = np.isfinite([rmap[s].ice for s in tail]).sum() >= 2 or np.isfinite([rmap[s].gl for s in tail]).sum() >= 2
            ig_z = 0.5 * (z_ice + z_gl) if has_ig else np.zeros(n_t)
            # Paradigm-2 S38 z
            p2_z = zscore_vec(np.array([rmap[s].s38_raw for s in tail], dtype=np.float64))

            sc = 1.0 * z_rr + 0.65 * p1_z + (0.35 * ig_z if has_ig else 0.0) + w_p2 * p2_z
            ord_t = np.argsort(-sc, kind="stable")
            r2_lists[m] = [head] + [tail[i] for i in ord_t]
        results[f"2_S37a_plus_R2_25_wP2_{w_p2:.2f}"] = eval_lists_mrr(df, r2_lists)

    # 3. Strict 5-Fold Molecule-Disjoint OOF Linear Pairwise/Listwise Scorer over 9 Models (ALL 25 vs R1-guarded)
    # Build clean per-molecule z-scored feature matrix (NO leakage, NO in_train/popularity shortcuts!)
    feat_rows = []
    feat_names = [
        "z_v66", "inv_rk", "is_r1", "same_f_r1", "abs_ppm_clip",
        "z_v10", "z_v9", "z_cp", "z_v11", "z_v12", "z_v14", "z_ice", "z_gl", "has_ig",
        "z_s38", "zf_v12", "zf_v14", "zf_s38", "zf_p1_mean",
        "d_lead_p1", "d_lead_s38", "d_lead_ig", "lib_max_q", "is_weak_q", "is_neg_q",
    ]
    for mid, grp in df.groupby("molecule_id", sort=False):
        m = str(mid)
        grp = grp.sort_values("base_rank").reset_index(drop=True)
        n = len(grp)
        q_nm = q_nm_map.get(m, np.nan)
        ppm = np.abs(grp["exact_mass"].values - q_nm) / max(1.0, q_nm) * 1e6 if np.isfinite(q_nm) else np.full(n, 20.0)
        ppm_c = np.clip(ppm, 0.0, 20.0) / 20.0
        zv = {c: zscore_vec(grp[c].values.astype(np.float64)) for c in ["v66_score", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75", "ice", "gl", "s38_raw"]}
        has_ig_m = float(np.isfinite(grp["ice"].values).sum() >= 2 or np.isfinite(grp["gl"].values).sum() >= 2)
        p1_m = np.mean([zv[c] for c in ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_c75"]], axis=0)
        ig_m = 0.5 * (zv["ice"] + zv["gl"])
        # Within-formula z-scores
        fms = grp["formula"].astype(str).values
        zf_v12 = np.zeros(n); zf_v14 = np.zeros(n); zf_s38 = np.zeros(n); zf_p1 = np.zeros(n)
        for fm in set(fms):
            ix = np.flatnonzero(fms == fm)
            if len(ix) >= 2:
                zf_v12[ix] = zscore_vec(grp["v12_c75"].values[ix])
                zf_v14[ix] = zscore_vec(grp["v14_c75"].values[ix])
                zf_s38[ix] = zscore_vec(grp["s38_raw"].values[ix])
                zf_p1[ix] = zscore_vec(p1_m[ix])
        lead_f = fms[0]
        lm = float(grp["lib_max"].iloc[0])
        wk = float(bool(grp["weak"].iloc[0]))
        ng = float(str(grp["polarity"].iloc[0]) == "neg_only")
        for i in range(n):
            feat_rows.append(
                (
                    m,
                    str(grp["smiles"].iloc[i]),
                    int(grp["label"].iloc[i]),
                    int(grp["base_rank"].iloc[i]),
                    lm,
                    zv["v66_score"][i],
                    1.0 / (1.0 + i),
                    float(i == 0),
                    float(fms[i] == lead_f),
                    ppm_c[i],
                    zv["v10_cv"][i],
                    zv["v9_cv"][i],
                    zv["v7cp_cv"][i],
                    zv["v11_cv"][i],
                    zv["v12_c75"][i],
                    zv["v14_c75"][i],
                    zv["ice"][i],
                    zv["gl"][i],
                    has_ig_m,
                    zv["s38_raw"][i],
                    zf_v12[i],
                    zf_v14[i],
                    zf_s38[i],
                    zf_p1[i],
                    p1_m[i] - p1_m[0],
                    zv["s38_raw"][i] - zv["s38_raw"][0],
                    ig_m[i] - ig_m[0],
                    lm,
                    wk,
                    ng,
                )
            )

    fdf = pd.DataFrame(feat_rows, columns=["molecule_id", "smiles", "label", "base_rank", "lib_max"] + feat_names)
    X_all = fdf[feat_names].values.astype(np.float64)
    y_all = fdf["label"].values.astype(int)
    groups = fdf["molecule_id"].values

    # Ablation: WITH S38 vs WITHOUT S38 (strict drop-test!)
    no_s38_idx = [i for i, fn in enumerate(feat_names) if "s38" not in fn]
    gkf = GroupKFold(n_splits=5)

    for tag, col_idx in [("3A_OOF_LogReg_NO_S38", no_s38_idx), ("3B_OOF_LogReg_WITH_S38", list(range(len(feat_names))))]:
        oof_sc = np.zeros(len(fdf), dtype=np.float64)
        for tr, va in gkf.split(X_all, y_all, groups):
            clf = LogisticRegression(C=0.2, max_iter=500)
            clf.fit(X_all[tr][:, col_idx], y_all[tr])
            oof_sc[va] = clf.decision_function(X_all[va][:, col_idx])
        fdf["oof"] = oof_sc
        # (a) Full Top-25 OOF rerank when lib_max < 0.85 (protect Class-1 lib matches >= 0.85!)
        lists_full = {}
        lists_r1_guard = {}
        for mid, g in fdf.groupby("molecule_id", sort=False):
            m = str(mid)
            g = g.sort_values("base_rank")
            smis = g["smiles"].tolist()
            lm = float(g["lib_max"].iloc[0])
            sc = g["oof"].values
            if lm >= 0.85:
                lists_full[m] = smis
                lists_r1_guard[m] = smis
            else:
                ord_o = np.argsort(-sc, kind="stable")
                lists_full[m] = [smis[i] for i in ord_o]
                # Conf-gated Rank-1 (only swap if best_non_leader - leader > 0.6) + full R2-25
                best_nl = int(np.argmax(sc[1:])) + 1 if len(sc) > 1 else 0
                if len(sc) > 1 and (sc[best_nl] - sc[0]) > 0.6:
                    lists_r1_guard[m] = [smis[i] for i in ord_o]
                else:
                    ord_t = np.argsort(-sc[1:], kind="stable")
                    lists_r1_guard[m] = [smis[0]] + [smis[1 + i] for i in ord_t]
        results[f"{tag}_lib085_full"] = eval_lists_mrr(df, lists_full)
        results[f"{tag}_lib085_conf06"] = eval_lists_mrr(df, lists_r1_guard)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print("\n=== STRICT FOLD-0 OOF G5 SYNERGY SUMMARY (n=1,321) ===")
    for k, v in results.items():
        if isinstance(v, dict) and "ALL" in v:
            print(
                f"  {k:36s} | ALL={v['ALL']['mrr25']:.5f}({v['ALL']['top1']:.4f}) | "
                f"pos={v['pos_only']['mrr25']:.4f} dual={v['dual']['mrr25']:.4f} "
                f"neg={v['neg_only']['mrr25']:.4f} weak={v['weak']['mrr25']:.4f} "
                f"c1={v['class1']['mrr25']:.4f} c2={v['class2']['mrr25']:.4f}"
            )


if __name__ == "__main__":
    main()
