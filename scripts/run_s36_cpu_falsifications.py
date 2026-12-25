#!/usr/bin/env python3
"""S36 Overnight CPU Falsifications (Pre-Registered with cdx(max) + kaggle-score-climb):

  1) F0 — Rank-Matching / Quantile-Normal Fusion vs Raw Z-Score Fusion (@christofhenkel law):
     Zero-parameter monotone transform inside e160 (KEEP1=True, exact weights!) tested on:
       - np246 STRICT_0LEAK_202 (n=202, 159 hits) — BOTH 4-model (0.531) & 5-model (S35 + V12)
       - CV5.0 (n=1,097, 5 Murcko folds) — BOTH 2xS20+S22 & 2xS20+S22+V12
     Plus exact Margin Diagnostics on the 103 same-formula R2..25 errors of np246 STRICT202!

  2) D2 (T1) — Strong-Upstream Recall Check on np246 STRICT202:
     Of the 28 R26..100 same-formula truths missed by FPNet-only Top-25, how many are ALREADY
     pulled into Top-25 by a realistic multi-channel upstream proxy (fpnet + d2 + dnx + prior)?
     Pre-registered kill switch: >=12/28 already recovered -> kill standalone D2!

  3) D4 (F1..F5) — Strong-Upstream-Baseline Rank-1 Unlock Falsification:
     Replaces artificially weak FPNet-only Rank-1 (26.2% T1) with a STRONG V66AG-Sim Rank-1
     (fpnet + d2 + dnx + prior) and tests whether ANY low-DOF Rank-1 unlock rule (c2a 5/5,
     margin-gated 5/5, or 5-fold OOF logistic precision gate) holds >=85-90% precision &
     positive net MRR + shuffle null pass!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.run_s32_cdx_prelock_audit as pa
from scripts.eval_s35_e1_factorial_0leak import cluster_boot, mrr_of_order
from scripts.train_s31_native_slate import S31SlateStore

JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"
OUT_DIR = ROOT / "experiments/s36_overnight_plan"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Zero-Parameter Monotone Normalizers for F0 Rank-Matching
# ==============================================================================
def _norm_vec(vals: list[float | None], mode: str) -> list[float]:
    n = len(vals)
    ix = [i for i, v in enumerate(vals) if v is not None and math.isfinite(float(v))]
    k = len(ix)
    if k < 2:
        return [0.0] * n
    arr = np.array([float(vals[i]) for i in ix], dtype=np.float64)
    sd = float(arr.std())
    if sd < 1e-12:
        return [0.0] * n

    def _raw_z(a: np.ndarray) -> np.ndarray:
        return (a - a.mean()) / max(float(a.std()), 1e-12)

    def _qnorm(a: np.ndarray) -> np.ndarray:
        # Exact Van der Waerden / Blom normal scores (average ties -> zero-mean symmetric)
        r = rankdata(a, method="average")
        u = np.clip((r - 0.5) / len(a), 1e-6, 1.0 - 1e-6)
        q = norm.ppf(u)
        qsd = float(q.std())
        return (q - q.mean()) / qsd if qsd > 1e-12 else np.zeros_like(q)

    def _urank(a: np.ndarray) -> np.ndarray:
        r = rankdata(a, method="average")
        u = (r - 0.5) / len(a)
        usd = float(u.std())
        return (u - u.mean()) / usd if usd > 1e-12 else np.zeros_like(u)

    if mode == "raw_z":
        z = _raw_z(arr)
    elif mode == "qnorm":
        z = _qnorm(arr)
    elif mode == "urank":
        z = _urank(arr)
    elif mode == "hybrid50":
        z = 0.5 * _raw_z(arr) + 0.5 * _qnorm(arr)
        z = _raw_z(z)
    elif mode == "winsor2":
        z = np.clip(_raw_z(arr), -2.0, 2.0)
        z = _raw_z(z)
    elif mode == "mad_z":
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        scale = 1.4826 * mad if mad > 1e-9 else sd
        z = np.clip((arr - med) / scale, -3.5, 3.5)
        z = _raw_z(z)
    else:
        raise ValueError(mode)

    out = [0.0] * n
    for j, i in enumerate(ix):
        out[i] = float(z[j])
    return out


def rerank_e160_norm(
    smis: list[str],
    fms: list[str],
    dl: list[dict[str, float]],
    ll: list[float],
    *,
    model_norm: str = "raw_z",
    base_norm: str = "raw_z",
    lin_base: bool = False,
) -> list[int]:
    """Exact e160 KEEP1=True same-formula R2..25 reranker with pluggable monotone normalizer."""
    n = len(smis)
    if n <= 2:
        return list(range(n))
    rest = smis[1:]
    rfms = fms[1:]
    m = len(rest)
    b_scores = [float(m - i) for i in range(m)] if lin_base else [1.0 / (i + 2) for i in range(m)]

    order = list(range(m))
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(rfms):
        groups.setdefault(f, []).append(i)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        cols = []
        for sc_d, lam in zip(dl, ll):
            v = [sc_d.get(rest[i]) for i in idx]
            c = sum(x is not None and math.isfinite(float(x)) for x in v)
            cols.append((v, lam, c))
        if not any(c >= 2 for _, _, c in cols):
            continue
        fused = _norm_vec([b_scores[i] for i in idx], base_norm)
        n_act = 0
        for v, lam, c in cols:
            if c >= 2:
                zi = _norm_vec(v, model_norm)
                fused = [a + lam * b for a, b in zip(fused, zi)]
                n_act += 1
        if n_act >= 2:
            fused = [round(x / 1e-9) for x in fused]
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return [0] + [1 + i for i in order]


def rerank_cv50_keep1_norm(
    fms: list[str],
    vecs: list[np.ndarray],
    ws: list[float],
    *,
    model_norm: str = "raw_z",
    base_norm: str = "raw_z",
) -> list[int]:
    """Exact CV5.0 KEEP1=True same-formula R2..25 reranker with pluggable monotone normalizer."""
    n = len(fms)
    if n <= 2:
        return list(range(n))
    order = list(range(n))
    groups: dict[str, list[int]] = {}
    for i in range(1, n):
        groups.setdefault(fms[i], []).append(i)
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        fused = np.zeros(len(idx), dtype=np.float64)
        for vi, (v, w) in enumerate(zip(vecs, ws)):
            vals = [float(v[i]) if (i < len(v) and np.isfinite(v[i])) else None for i in idx]
            nm = base_norm if vi == 0 else model_norm
            z = np.array(_norm_vec(vals, nm), dtype=np.float64)
            fused += w * z
        new = [idx[k] for k in sorted(range(len(idx)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idx, new):
            order[slot] = src
    return order


def _eval_diffs(mrrs: np.ndarray, base: np.ndarray, scafs: list[str]) -> dict:
    d = mrrs - base
    bst = cluster_boot(d, scafs)
    w = int(np.sum(d > 1e-9))
    l = int(np.sum(d < -1e-9))
    return dict(
        mrr=round(float(mrrs.mean()), 5),
        delta=round(float(d.mean()), 5),
        ci95=bst["ci95"],
        p_gt0=round(float(bst["p_gt_0"]), 4),
        W=w, L=l,
    )


def main():
    t0 = time.time()
    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df25 = pa._build_arm_25_df(top100, None)

    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
    v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}

    # Build strict202 dataset
    mids, scafs, pols, mws = [], [], [], []
    np_md = {}
    for mid, g in df25.groupby("molecule_id", sort=False):
        ms = str(mid)
        if ms[:14] not in jn_excl:
            continue
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        mids.append(ms)
        scafs.append(pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
        pols.append(str(g["polarity"].iloc[0]))
        mws.append(float(g["exact_mass"].median()))
        np_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm,
            ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            v12=v12_np.get(ms, {}),
            fpnet=g["fpnet_score"].to_numpy(np.float64),
            d2=g["d2_ll_fp32"].to_numpy(np.float64),
            dnx=g["dnx_2seed_fp32"].to_numpy(np.float64),
            log_sub=g["log_substances"].to_numpy(np.float64),
            np_flags=g["np_flags"].to_numpy(np.float64),
        )
    pols_arr = np.array(pols)
    mws_arr = np.array(mws)
    print(f"[Loaded np246 STRICT_0LEAK_202] n={len(mids)}, hits={sum(sum(np_md[m]['lbls'])>0 for m in mids)}", flush=True)

    report = {}

    # ==========================================================================
    # PART 1: F0 — RANK-MATCHING / QUANTILE-NORMAL FUSION ON np246 STRICT202
    # ==========================================================================
    print("\n" + "=" * 88)
    print("PART 1A: F0 RANK-MATCHING / QUANTILE-NORMAL FUSION ON np246 STRICT_0LEAK_202 (n=202)")
    print("=" * 88)
    f0_np = {}
    for suite_name, include_v12 in [("Pure_0531_n4", False), ("S35_n4_plus_V12_w0.50", True)]:
        print(f"\n--- Suite: {suite_name} (KEEP1=True R2..25, exact e160 weights) ---")
        res_s = {}
        base_mrr = None
        base_c2_mrr = None
        configs = [
            ("M0_raw_z (PROD)", "raw_z", "raw_z", False),
            ("M1_qnorm_models", "qnorm", "raw_z", False),
            ("M2_qnorm_both", "qnorm", "qnorm", False),
            ("M3_hybrid50_models", "hybrid50", "raw_z", False),
            ("M3b_hybrid50_both", "hybrid50", "hybrid50", False),
            ("M4_winsor2_models", "winsor2", "raw_z", False),
            ("M5_urank_models", "urank", "raw_z", False),
            ("M5b_urank_both", "urank", "urank", False),
            ("M6_mad_models", "mad_z", "raw_z", False),
            ("M7_raw_z_linBase", "raw_z", "raw_z", True),
            ("M8_qnorm_linBase", "qnorm", "raw_z", True),
        ]
        for cname, mnorm, bnorm, linb in configs:
            ords = {}
            mrrs = np.zeros(len(mids))
            for i, ms in enumerate(mids):
                md = np_md[ms]
                dl = list(md["n4"])
                ll = [0.48, 0.22, 0.16, 0.14]
                if include_v12 and md["v12"]:
                    ll = [x * 0.50 for x in ll] + [0.50]
                    dl = dl + [md["v12"]]
                o = rerank_e160_norm(md["smis"], md["fms"], dl, ll, model_norm=mnorm, base_norm=bnorm, lin_base=linb)
                ords[ms] = o
                mrrs[i] = mrr_of_order(o, md["lbls"])
            # Also + c2a 4/4 or 5/5 cap=15
            c_ords, _, _ = pa.run_c2a_multi(ords, np_md, cap_frac=15.0 / 400.0, extra_keys=["v12"] if include_v12 else [])
            c_mrrs = np.array([mrr_of_order(c_ords[m], np_md[m]["lbls"]) for m in mids])
            if base_mrr is None:
                base_mrr = mrrs.copy()
                base_c2_mrr = c_mrrs.copy()
            st_e = _eval_diffs(mrrs, base_mrr, scafs)
            st_c = _eval_diffs(c_mrrs, base_c2_mrr, scafs)
            res_s[cname] = {"e160_only": st_e, "e160_plus_c2a": st_c}
            print(
                f"  {cname:20s} | e160={st_e['mrr']:.5f} (d={st_e['delta']:+.5f} p={st_e['p_gt0']:.3f} {st_e['W']}W/{st_e['L']}L)"
                f" | +c2a={st_c['mrr']:.5f} (d={st_c['delta']:+.5f} p={st_c['p_gt0']:.3f} {st_c['W']}W/{st_c['L']}L)"
            )
        f0_np[suite_name] = res_s
    report["F0_np246"] = f0_np

    # ==========================================================================
    # PART 1B: F0 — RANK-MATCHING ON CV5.0 (n=1,097, 5 MURCKO FOLDS)
    # ==========================================================================
    print("\n" + "=" * 88)
    print("PART 1B: F0 RANK-MATCHING / QUANTILE-NORMAL FUSION ON CV5.0 (n=1,097, 5 MURCKO FOLDS)")
    print("=" * 88)
    st = S31SlateStore(tier="S")
    sl = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet")
    sl["molecule_id"] = sl["molecule_id"].astype(str)
    sl_by_mid = {str(m): g.sort_values("fpnet_rank", kind="mergesort") for m, g in sl.groupby("molecule_id", sort=False)}
    xp = np.load(ROOT / "experiments/s31_research_1208/cv50_xphys_scores.npz", allow_pickle=True)
    v12_cv = np.load(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/cv50_final36k_scores.npz", allow_pickle=True)["v12_c75"]
    cv50_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    cv50_mols["molecule_id"] = cv50_mols["molecule_id"].astype(str)
    scaf_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["murcko_scaf"].fillna("").astype(str)))
    fold_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["fold"].astype(str)))

    cv_items = []
    for i, it in enumerate(st.cv50_items):
        mid = str(it["molecule_id"])
        g = sl_by_mid[mid]
        cv_items.append(dict(
            mid=mid, fms=g["formula"].astype(str).tolist(), lbls=g["label"].to_numpy(np.int64).tolist(),
            base_fp=g["fpnet_f0_ll"].to_numpy(np.float64),
            s20_2=np.asarray(xp["s20_s2"][i], dtype=np.float64),
            s20_3=np.asarray(xp["s20_s3"][i], dtype=np.float64),
            s22_1=np.asarray(xp["s22_np"][i], dtype=np.float64),
            v12=np.asarray(v12_cv[i], dtype=np.float64),
            scaf=scaf_map.get(mid, f"NO:{mid}"),
            fold=fold_map.get(mid, "unk"),
        ))
    cv_scafs = [it["scaf"] for it in cv_items]
    cv_folds = np.array([it["fold"] for it in cv_items])

    f0_cv = {}
    for sname, get_vw in [
        ("CV50_2S20_S22", lambda it: ([it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"]], [1.0, 0.5, 0.5, 0.5])),
        ("CV50_2S20_S22_V12", lambda it: ([it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"], it["v12"]], [1.0, 0.5, 0.5, 0.35, 0.65])),
    ]:
        print(f"\n--- Suite: {sname} (n=1,097, 5 folds) ---")
        res_c = {}
        base_mrr = None
        for cname, mnorm, bnorm in [
            ("M0_raw_z (PROD)", "raw_z", "raw_z"),
            ("M1_qnorm_models", "qnorm", "raw_z"),
            ("M2_qnorm_both", "qnorm", "qnorm"),
            ("M3_hybrid50_models", "hybrid50", "raw_z"),
            ("M3b_hybrid50_both", "hybrid50", "hybrid50"),
            ("M4_winsor2_models", "winsor2", "raw_z"),
            ("M5_urank_models", "urank", "raw_z"),
            ("M5b_urank_both", "urank", "urank"),
            ("M6_mad_models", "mad_z", "raw_z"),
        ]:
            mrrs = np.zeros(len(cv_items))
            for i, it in enumerate(cv_items):
                vecs, ws = get_vw(it)
                o = rerank_cv50_keep1_norm(it["fms"], vecs, ws, model_norm=mnorm, base_norm=bnorm)
                mrrs[i] = mrr_of_order(o, it["lbls"])
            if base_mrr is None:
                base_mrr = mrrs.copy()
            st_c = _eval_diffs(mrrs, base_mrr, cv_scafs)
            diffs = mrrs - base_mrr
            by_f = {f: round(float(diffs[cv_folds == f].mean()), 5) for f in sorted(set(cv_folds))}
            pf = sum(v > 0 for v in by_f.values())
            st_c["pos_folds"] = f"{pf}/5"
            st_c["by_fold"] = by_f
            res_c[cname] = st_c
            print(
                f"  {cname:20s} | MRR={st_c['mrr']:.5f} d={st_c['delta']:+.5f} CI={st_c['ci95']} "
                f"p={st_c['p_gt0']:.3f} folds={pf}/5 {st_c['W']}W/{st_c['L']}L"
            )
        f0_cv[sname] = res_c
    report["F0_cv50"] = f0_cv

    # ==========================================================================
    # PART 1C: F0 MARGIN DIAGNOSTICS ON THE 103 SAME-FORMULA R2..25 ERRORS
    # ==========================================================================
    print("\n" + "=" * 88)
    print("PART 1C: F0 MARGIN DIAGNOSTICS ON 103 SAME-FORMULA R2..25 ERRORS (np246 STRICT202)")
    print("=" * 88)
    e_s35 = pa.run_e160_ext(np_md, mids, extras=[("v12", 0.50)])
    n_agree_hist = {k: 0 for k in range(6)}
    t_beats_r1_all5 = 0
    t_is_top1_of_all5 = 0
    min_dz_when_5of5 = []
    for ms in mids:
        md = np_md[ms]
        o = e_s35[ms]
        lbl_o = [md["lbls"][i] for i in o]
        if 1 not in lbl_o:
            continue
        t_pos = lbl_o.index(1)
        if t_pos == 0 or md["fms"][o[t_pos]] != md["fms"][o[0]]:
            continue
        lead_s = md["smis"][o[0]]
        t_s = md["smis"][o[t_pos]]
        voters = list(md["n4"]) + [md["v12"]]
        wins = 0
        dzs = []
        t_best_in_all = True
        for vd in voters:
            rl = vd.get(lead_s)
            rt = vd.get(t_s)
            if rl is not None and rt is not None and math.isfinite(rl) and math.isfinite(rt):
                if rt > rl:
                    wins += 1
                vals_all = np.array([vd.get(md["smis"][i], np.nan) for i in o], dtype=np.float64)
                ok = np.isfinite(vals_all)
                sd = vals_all[ok].std() if ok.sum() >= 2 else 1.0
                dzs.append((rt - rl) / max(sd, 1e-8))
                # Check if truth beats all same-fm candidates in this voter
                sf_vals = [vd.get(md["smis"][i], -1e9) for i in o if md["fms"][i] == md["fms"][o[0]]]
                if rt < max(sf_vals) - 1e-12:
                    t_best_in_all = False
        n_agree_hist[wins] += 1
        if wins == 5:
            t_beats_r1_all5 += 1
            min_dz_when_5of5.append(min(dzs))
            if t_best_in_all:
                t_is_top1_of_all5 += 1
    print(f"  Same-fm R2..25 truths (total={sum(n_agree_hist.values())}):")
    print(f"  How many of 5 models (V10,V9,V7CP,V11,V12) rank Truth > R1: {n_agree_hist}")
    print(f"  5/5 unanimous (Truth > R1): {t_beats_r1_all5} | Truth is #1 of ALL same-fm in 5/5: {t_is_top1_of_all5}")
    if min_dz_when_5of5:
        print(f"  min_dz quantiles when 5/5: {np.quantile(min_dz_when_5of5, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()}")
    report["F0_margin_103"] = {
        "n_same_fm_r2_25": sum(n_agree_hist.values()),
        "agree_hist_0to5": n_agree_hist,
        "unanimous_5of5_gt_r1": t_beats_r1_all5,
        "unanimous_5of5_top1_all": t_is_top1_of_all5,
    }

    # ==========================================================================
    # PART 2: D2 (T1) — STRONG-UPSTREAM RECALL CHECK ON np246 STRICT202
    # ==========================================================================
    print("\n" + "=" * 88)
    print("PART 2: D2 (T1) STRONG-UPSTREAM RECALL CHECK ON np246 STRICT202 (28 R26..100 MISSES)")
    print("=" * 88)
    t100_s = top100[top100["molecule_id"].astype(str).str[:14].isin(jn_excl)].copy()
    # Identify exact R26..100 same-formula missed molecules under FPNet-only
    missed_r26_mids = []
    for mid, g in t100_s.groupby("molecule_id", sort=False):
        g_fp = g.sort_values("fpnet_rank", kind="mergesort")
        pos = np.flatnonzero(g_fp["is_truth"].to_numpy() == 1)
        if len(pos) == 1 and 25 <= int(pos[0]) < 100:
            if str(g_fp.iloc[int(pos[0])]["formula"]) == str(g_fp.iloc[0]["formula"]):
                missed_r26_mids.append(str(mid))
    print(f"  FPNet-only R26..100 same-formula truths: n={len(missed_r26_mids)}")

    def _zs(x: np.ndarray) -> np.ndarray:
        a = np.asarray(x, dtype=np.float64)
        ok = np.isfinite(a)
        if ok.sum() < 2 or a[ok].std() < 1e-8:
            return np.zeros_like(a)
        out = np.zeros_like(a)
        out[ok] = (a[ok] - a[ok].mean()) / a[ok].std()
        return out

    d2_res = {"n_fpnet_r26_100_same_fm": len(missed_r26_mids), "proxies": {}}
    proxies = [
        ("FPNet_only (weak ref)", lambda g: _zs(g["fpnet_score"].to_numpy())),
        ("FPNet + D2", lambda g: _zs(g["fpnet_score"].to_numpy()) + _zs(g["d2_ll_fp32"].to_numpy())),
        ("FPNet + D2 + DNX", lambda g: _zs(g["fpnet_score"].to_numpy()) + _zs(g["d2_ll_fp32"].to_numpy()) + _zs(g["dnx_2seed_fp32"].to_numpy())),
        ("V66AG_sim (FP+D2+DNX+0.25*logSub+0.2*NP)", lambda g: (
            _zs(g["fpnet_score"].to_numpy()) + _zs(g["d2_ll_fp32"].to_numpy()) + _zs(g["dnx_2seed_fp32"].to_numpy())
            + 0.25 * _zs(g["log_substances"].fillna(0.0).to_numpy()) + 0.20 * _zs(g["np_flags"].fillna(0.0).to_numpy())
        )),
        ("D2 + DNX only", lambda g: _zs(g["d2_ll_fp32"].to_numpy()) + _zs(g["dnx_2seed_fp32"].to_numpy())),
    ]
    for pname, sfn in proxies:
        r25_all, r1_all, mrr_all, rescued_28 = 0, 0, [], 0
        for mid, g in t100_s.groupby("molecule_id", sort=False):
            sc = sfn(g)
            ord_ix = np.argsort(-sc, kind="mergesort")
            lbls = g["is_truth"].to_numpy()[ord_ix]
            pos = np.flatnonzero(lbls == 1)
            if len(pos) == 1:
                rk = int(pos[0]) + 1
                if rk <= 25:
                    r25_all += 1
                    mrr_all.append(1.0 / rk)
                    if rk == 1:
                        r1_all += 1
                    if str(mid) in missed_r26_mids:
                        rescued_28 += 1
                else:
                    mrr_all.append(0.0)
            else:
                mrr_all.append(0.0)
        d2_res["proxies"][pname] = dict(
            r25=r25_all, r1=r1_all, r1_pct=round(100.0 * r1_all / 202, 1),
            mrr=round(float(np.mean(mrr_all)), 5), rescued_of_28=rescued_28,
            kill_switch_T1=("KILL_D2" if rescued_28 >= 12 else "ALIVE"),
        )
        print(
            f"  {pname:42s} | R@25={r25_all}/202 | R@1={r1_all}/202 ({100.0*r1_all/202:.1f}%) "
            f"| MRR={np.mean(mrr_all):.5f} | already_rescues={rescued_28}/{len(missed_r26_mids)} [{d2_res['proxies'][pname]['kill_switch_T1']}]"
        )
    report["D2_T1_recall"] = d2_res

    # ==========================================================================
    # PART 3: D4 (F1..F5) — STRONG V66AG-SIM RANK-1 UNLOCK FALSIFICATION
    # ==========================================================================
    print("\n" + "=" * 88)
    print("PART 3: D4 (F1..F5) RANK-1 UNLOCK FALSIFICATION ON WEAK (FPNet) vs STRONG (V66AG-Sim) RANK-1")
    print("=" * 88)
    # Build Strong V66AG-Sim ordering inside the exact same Top-25 slates (so all 5 neural models have 100% coverage!)
    strong_md = {}
    for ms in mids:
        md = np_md[ms]
        # Strong upstream score using ONLY zero-leakage upstream signals (fpnet + d2 + dnx + log_sub + np_flags)
        up = (
            _zs(md["fpnet"]) + _zs(md["d2"]) + _zs(md["dnx"])
            + 0.25 * _zs(np.nan_to_num(md["log_sub"], nan=0.0))
            + 0.20 * _zs(np.nan_to_num(md["np_flags"], nan=0.0))
        )
        ord_up = np.argsort(-up, kind="mergesort").tolist()
        strong_md[ms] = dict(
            smis=[md["smis"][i] for i in ord_up],
            fms=[md["fms"][i] for i in ord_up],
            lbls=[md["lbls"][i] for i in ord_up],
            lib_max=md["lib_max"], ice={}, gl={}, has_ice=False, has_gl=False,
            n4=md["n4"], v12=md["v12"],
        )

    # Also construct shuffled neural scores for shuffle-null verification!
    rng = np.random.default_rng(20261210)
    shuf_strong_md = {}
    for ms in mids:
        md = strong_md[ms]
        smis = md["smis"]
        def _shuf_d(d):
            vals = [d.get(s) for s in smis]
            perm = rng.permutation(len(smis))
            return {smis[i]: vals[int(perm[i])] for i in range(len(smis)) if vals[int(perm[i])] is not None}
        shuf_strong_md[ms] = dict(md)
        shuf_strong_md[ms]["n4"] = [_shuf_d(d) for d in md["n4"]]
        shuf_strong_md[ms]["v12"] = _shuf_d(md["v12"])

    d4_res = {}
    for bname, use_md, shuf_md in [
        ("WEAK_FPNet_R1", np_md, None),
        ("STRONG_V66AG_Sim_R1", strong_md, shuf_strong_md),
    ]:
        e_base = pa.run_e160_ext(use_md, mids, extras=[("v12", 0.50)])
        base_mrr = np.array([mrr_of_order(e_base[m], use_md[m]["lbls"]) for m in mids])
        base_t1 = float(np.mean([use_md[m]["lbls"][e_base[m][0]] for m in mids]))
        print(f"\n--- Baseline: {bname} | e160+V12 KEEP1 MRR={base_mrr.mean():.5f} | R@1={base_t1*100:.1f}% ({int(round(base_t1*len(mids)))}/{len(mids)}) ---")
        sub_r = {"base_mrr": round(float(base_mrr.mean()), 5), "base_r1_pct": round(base_t1 * 100.0, 2), "rules": {}}
        for rname, cap_f, min_z in [
            ("c2a_5of5_cap15_z0.0 (S35)", 15.0 / 400.0, 0.0),
            ("c2a_5of5_cap30_z0.0", 30.0 / 400.0, 0.0),
            ("c2a_5of5_uncap_z0.0", None, 0.0),
            ("c2a_5of5_uncap_z0.3", None, 0.3),
            ("c2a_5of5_uncap_z0.5", None, 0.5),
            ("c2a_5of5_uncap_z0.8", None, 0.8),
            ("c2a_5of5_uncap_z1.0", None, 1.0),
            ("c2a_5of5_cap15_z0.5", 15.0 / 400.0, 0.5),
        ]:
            co, n_el, n_pk = pa.run_c2a_multi(e_base, use_md, cap_frac=cap_f, min_z=min_z, extra_keys=["v12"])
            cm = np.array([mrr_of_order(co[m], use_md[m]["lbls"]) for m in mids])
            st_r = _eval_diffs(cm, base_mrr, scafs)
            # Compute exact swap precision (among swapped mols where truth was either R1 or swapped-in!)
            sw_w, sw_l = 0, 0
            for m in mids:
                if co[m][0] != e_base[m][0]:
                    if use_md[m]["lbls"][co[m][0]] == 1:
                        sw_w += 1
                    elif use_md[m]["lbls"][e_base[m][0]] == 1:
                        sw_l += 1
            prec = sw_w / max(1, sw_w + sw_l)
            st_r.update(n_elig=n_el, n_swaps=n_pk, swap_W=sw_w, swap_L=sw_l, swap_prec=round(prec, 3))
            if shuf_md is not None:
                e_sh = pa.run_e160_ext(shuf_md, mids, extras=[("v12", 0.50)])
                # Apply c2a on real base order using SHUFFLED neural scores to test false-positive swap damage!
                co_sh, _, n_pk_sh = pa.run_c2a_multi(e_base, shuf_md, cap_frac=cap_f, min_z=min_z, extra_keys=["v12"])
                cm_sh = np.array([mrr_of_order(co_sh[m], use_md[m]["lbls"]) for m in mids])
                st_r["shuf_delta"] = round(float((cm_sh - base_mrr).mean()), 5)
                st_r["shuf_swaps"] = n_pk_sh
            sub_r["rules"][rname] = st_r
            sh_s = f" | shuf={st_r['shuf_delta']:+.5f} (n={st_r['shuf_swaps']})" if "shuf_delta" in st_r else ""
            print(
                f"  {rname:26s} | sw={n_pk:2d}/{n_el:2d} ({sw_w:2d}W/{sw_l:2d}L, prec={prec*100:5.1f}%) "
                f"| dMRR={st_r['delta']:+.5f} CI={st_r['ci95']} p={st_r['p_gt0']:.3f}{sh_s}"
            )
        d4_res[bname] = sub_r
    report["D4_strong_R1_falsification"] = d4_res

    out_path = OUT_DIR / "s36_cpu_falsifications_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved full report -> {out_path}")


if __name__ == "__main__":
    main()
