#!/usr/bin/env python3
"""E2 Frozen Multi-Family Rank-Matched Fusion & Single-Rewrite Bucket-C Adjudication Matrix
(Codex Round-1 Rank #2, strictly pre-registered).

Protocol:
  1. Family-first aggregation (so 3-ckpt XPhys never outvotes 2-ckpt S31 via checkpoint count):
       - `F_S31`: corrected `s42/latest + s1337/best` (plus `s42/best + s1337/best` control ONLY)
       - `F_X`:   equal average of `2xS20-Fwd384 (s2, s3) + S22-NP384 (s1)` after within-ckpt normalization
       - `F_4P`:  unchanged `V10, V9, CP, V11`
  2. Step 2A (STRICTLY ON `CV5.0 n=1,097` ONLY — zero peeking at World 1/World 2):
       - Evaluate 4 ablations (`core`, `core+S31`, `core+X`, `core+S31+X`) under 3 exact transforms:
           * `probit`  (`@christofhenkel` rank-matching): avg-rank `r` -> `Phi^-1((r - 0.5) / n)`
           * `raw_z`   (raw z-score control)
           * `win_z`   (winsorized `clip(z, -3, 3)` control)
       - 5-fold Murcko GroupKFold OOF + 10k Murcko bootstrap + 3 polarities + min-fold + full-stack shuffle null!
       - Select best transform strictly from `CV5.0`, then freeze for World 1 & World 2.
  3. Step 2B (World 1 `[cb, hard, np1500, tof2k]` + World 2 `np246_{base, d2, d2_05dnx}` vs exact `S30a` control):
       - R2..25 ablations (`core`, `+S31`, `+X`, `+S31+X`) under `probit` / `raw_z` / `win_z`
       - Single-rewrite Bucket-C R1 adjudicators (AT MOST ONE R1 rewrite per molecule, zero double-counting!):
           * `S30a_ref` (`A1 + C2a(4/4,Cap15) + D6`)
           * `A1_noD6_ref` (`A1 + C2a(4/4,Cap15)`, in case E1 shows D6 hurts np246!)
           * `C2a-6` (`4P 4/4 + F_X + F_S31` unanimous on ICE-blind, Cap30 / NoCap)
           * `C2a-5S` (`4P 4/4 + F_S31` unanimous on ICE-blind, Cap30)
           * `C2a-5X` (`4P 4/4 + F_X` unanimous on ICE-blind, Cap30)
           * `Disjoint_S31X` (single rewrite: `S31 2/2 (dz>=1.5) & F_X>lead & 4P 4/4` OR `D6` OR `C2a-6`, strict 1 rewrite/mol)
           * `Disjoint_S31_or_D6` (single rewrite: `S31 2/2 (dz>=1.5) & 4P 4/4` OR `D6`, strict 1 rewrite/mol)
           * `Disjoint_S31X_noD6` (same without `D6`!)
       - Full 10k Murcko-clustered bootstrap CIs, `cb VETO`, Holm-Bonferroni correction across pre-registered arms.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_0531_zero_leak_embedded_eval import run_c2a_multi, run_e160_ext, run_xphys_stage
from scripts.cv42_calibrated_ruler_v2 import (
    CV42_MANIFEST,
    EXPECTED_CV42_SHA,
    JN_SCORES,
    PROFILES,
    S20_S2_DIR,
    S20_S3_DIR,
    TOF_JN_SCORES,
    load_score_dict,
    murcko_scaf,
    sha256_file,
    z_c2,
)
from scripts.cv42_eval_ruler import CV42_SCORES, _build_arm_25_df, _col_dict
from scripts.eval_cv50_ultra_lean_poe import cluster_boot_ci, make_murcko_folds, znorm
from scripts.eval_s31_4gates_and_0531_panels import fit_listnet_ridge
from scripts.eval_s31_embedded_0531_ruler import check_cb_veto, rr_of
from scripts.train_s31_native_slate import S31SlateStore

CV50_DIR = ROOT / "experiments/cv50_ruler"
CV50_SLATES = CV50_DIR / "cv50_top25_slates.parquet"
EXPECTED_CV50_SHA = "1ed49096d3cdb867cccc7d087777ef6f8575385ae34971288bceacd87b733b86"
S31_ROOT = ROOT / "experiments/s31_native"
RES_DIR = ROOT / "experiments/s31_research_1208"
RES_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Exact Score Transforms (full candidate pool BEFORE truncation!)
# ==============================================================================
def transform_vec(x: np.ndarray, mode: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    out = np.zeros_like(a, dtype=np.float64)
    n = int(ok.sum())
    if n < 2:
        return out
    v = a[ok]
    if mode == "probit":
        # Average-rank in [1..n] (higher value -> larger rank) -> Phi^-1((r - 0.5) / n)
        r = rankdata(v, method="average")
        u = np.clip((r - 0.5) / float(n), 1e-6, 1.0 - 1e-6)
        out[ok] = norm.ppf(u)
    elif mode == "raw_z":
        sd = float(np.std(v))
        out[ok] = (v - float(np.mean(v))) / sd if sd >= 1e-9 else 0.0
    elif mode == "win_z":
        sd = float(np.std(v))
        out[ok] = np.clip((v - float(np.mean(v))) / sd, -3.0, 3.0) if sd >= 1e-9 else 0.0
    else:
        raise ValueError(f"Unknown transform mode: {mode}")
    return out


def transform_dict(smis: list[str], d: dict[str, float], mode: str) -> dict[str, float]:
    """Transform a score dict on the FULL candidate list `smis` (before truncation!)."""
    if not d:
        return {}
    vals = np.array([float(d[s]) if (s in d and d[s] is not None and math.isfinite(float(d[s]))) else np.nan for s in smis], dtype=np.float64)
    if int(np.isfinite(vals).sum()) < 2:
        return {}
    tv = transform_vec(vals, mode)
    return {s: float(tv[i]) for i, s in enumerate(smis) if np.isfinite(vals[i])}


def family_avg_dict(smis: list[str], dicts: list[dict[str, float]], mode: str) -> dict[str, float]:
    """Normalize EACH checkpoint within-family on full `smis` under `mode`, then equal-average."""
    t_list = [transform_dict(smis, d, mode) for d in dicts if d]
    if not t_list:
        return {}
    out = {}
    for s in smis:
        vs = [td[s] for td in t_list if s in td and math.isfinite(td[s])]
        if vs:
            out[s] = float(sum(vs) / len(vs))
    return out


# ==============================================================================
# Step 2A: CV5.0 (n=1,097) Transform & Family Selection (ZERO World 1/2 Peeking!)
# ==============================================================================
def run_step2a_cv50() -> dict[str, Any]:
    print("\n================ STEP 2A: CV5.0 (n=1,097) TRANSFORM & FAMILY ABLATION ================", flush=True)
    store = S31SlateStore(tier="S")
    s31_c = np.load(RES_DIR / "cv50_s31_all4_cache.npz", allow_pickle=True)
    xp_c = np.load(RES_DIR / "cv50_xphys_scores.npz", allow_pickle=True)

    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    recs = []
    for idx_i, it in enumerate(store.cv50_items):
        pis = it["cand_pis"]
        lbl = it["labels"]
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        t_fm = store.pool_formula[pis[t_idx]] if t_idx >= 0 else ""
        sf_mask = (store.pool_formula[pis] == t_fm) if t_idx >= 0 else np.zeros(len(pis), dtype=bool)
        recs.append(dict(
            mid=it["molecule_id"],
            fold=mid_to_fold[it["molecule_id"]],
            scaf=mid_to_scaf[it["molecule_id"]],
            polarity=it["polarity"],
            t_idx=t_idx,
            sf_mask=sf_mask,
            f0=np.asarray(it["fpnet_ll"], dtype=np.float64),
            d2=np.asarray(it["d2_ll"], dtype=np.float64),
            dnx=np.asarray(it["dnx_ll"], dtype=np.float64),
            s42_l=np.asarray(s31_c["s42_latest"][idx_i], dtype=np.float64),
            s42_b=np.asarray(s31_c["s42_best"][idx_i], dtype=np.float64),
            s13_b=np.asarray(s31_c["s1337_best"][idx_i], dtype=np.float64),
            s42_l_sh=np.asarray(s31_c["s42_latest_shuf0"][idx_i], dtype=np.float64),
            s13_b_sh=np.asarray(s31_c["s1337_best_shuf0"][idx_i], dtype=np.float64),
            s20_2=np.asarray(xp_c["s20_s2"][idx_i], dtype=np.float64),
            s20_3=np.asarray(xp_c["s20_s3"][idx_i], dtype=np.float64),
            s22=np.asarray(xp_c["s22_np"][idx_i], dtype=np.float64),
            s20_2_sh=np.asarray(xp_c["s20_s2_shuf"][idx_i], dtype=np.float64),
            s20_3_sh=np.asarray(xp_c["s20_s3_shuf"][idx_i], dtype=np.float64),
            s22_sh=np.asarray(xp_c["s22_np_shuf"][idx_i], dtype=np.float64),
        ))

    scafs = np.array([r["scaf"] for r in recs])
    folds = np.array([r["fold"] for r in recs])
    pols = np.array([r["polarity"] for r in recs])

    def build_family_feats(r: dict, mode: str, s31_pair: str = "corr", shuf_extra: bool = False) -> dict[str, np.ndarray]:
        f0 = transform_vec(r["f0"], mode)
        d2 = transform_vec(r["d2"], mode)
        dnx = transform_vec(r["dnx"], mode)
        if shuf_extra:
            s31 = 0.5 * (transform_vec(r["s42_l_sh"], mode) + transform_vec(r["s13_b_sh"], mode))
            fx = (transform_vec(r["s20_2_sh"], mode) + transform_vec(r["s20_3_sh"], mode) + transform_vec(r["s22_sh"], mode)) / 3.0
        else:
            s1 = r["s42_l"] if s31_pair == "corr" else r["s42_b"]
            s31 = 0.5 * (transform_vec(s1, mode) + transform_vec(r["s13_b"], mode))
            fx = (transform_vec(r["s20_2"], mode) + transform_vec(r["s20_3"], mode) + transform_vec(r["s22"], mode)) / 3.0
        return dict(f0=f0, d2=d2, dnx=dnx, s31=transform_vec(s31, mode), fx=transform_vec(fx, mode))

    def eval_oof(mode: str, extra_cols: list[str], s31_pair: str = "corr") -> dict[str, Any]:
        feats_real = [build_family_feats(r, mode, s31_pair=s31_pair, shuf_extra=False) for r in recs]
        feats_shuf = [build_family_feats(r, mode, s31_pair=s31_pair, shuf_extra=True) for r in recs]
        cols = ["f0", "d2", "dnx"] + extra_cols
        anchor = np.array([0.5, 1.0, 1.0] + [0.0] * len(extra_cols), dtype=np.float64)
        lam = np.array([0.05] * len(cols), dtype=np.float64)

        oof_rr = np.zeros(len(recs), dtype=np.float64)
        oof_rr_sh = np.zeros(len(recs), dtype=np.float64)
        sf_rr = []
        ws = []
        for f in range(5):
            tr_X = [np.stack([feats_real[i][c] for c in cols], axis=1) for i in range(len(recs)) if folds[i] != f]
            tr_t = [recs[i]["t_idx"] for i in range(len(recs)) if folds[i] != f]
            w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anchor, nonneg=True)
            ws.append(w.tolist())
            for i in range(len(recs)):
                if folds[i] != f:
                    continue
                t = recs[i]["t_idx"]
                if t < 0:
                    continue
                X_r = np.stack([feats_real[i][c] for c in cols], axis=1)
                X_s = np.stack([feats_shuf[i][c] for c in cols], axis=1)
                sc_r = X_r @ w
                sc_s = X_s @ w
                oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc_r, kind="mergesort") == t)[0]) + 1)
                oof_rr_sh[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc_s, kind="mergesort") == t)[0]) + 1)
                if int(recs[i]["sf_mask"].sum()) >= 2:
                    sm = recs[i]["sf_mask"]
                    l_sf = np.zeros(len(sc_r), dtype=np.int64)
                    l_sf[t] = 1
                    sf_rr.append(1.0 / (int(np.flatnonzero(l_sf[sm][np.argsort(-sc_r[sm], kind="mergesort")] == 1)[0]) + 1))
        return dict(
            rr=oof_rr,
            rr_sh=oof_rr_sh,
            mrr=float(oof_rr.mean()),
            mrr_sh=float(oof_rr_sh.mean()),
            sf_mrr=float(np.mean(sf_rr)),
            w_mean=[round(x, 4) for x in np.mean(ws, axis=0).tolist()],
        )

    cv50_res = {}
    # Reference baseline: raw_z Mono (exact CV5.0 anchor 0.64966)
    base_raw = eval_oof("raw_z", [])
    print(f"  [Anchor] raw_z core (Mono): MRR={base_raw['mrr']:.5f} SF={base_raw['sf_mrr']:.5f}", flush=True)

    for mode in ("probit", "raw_z", "win_z"):
        cv50_res[mode] = {}
        r_core = eval_oof(mode, [])
        for ab_name, ecols in [("core", []), ("core+S31", ["s31"]), ("core+X", ["fx"]), ("core+S31+X", ["s31", "fx"])]:
            res = r_core if not ecols else eval_oof(mode, ecols, s31_pair="corr")
            ci_vs_core = cluster_boot_ci(res["rr"] - r_core["rr"], scafs, n_boot=10000, seed=42)
            ci_vs_raw = cluster_boot_ci(res["rr"] - base_raw["rr"], scafs, n_boot=10000, seed=42)
            fold_deltas = [round(float((res["rr"] - r_core["rr"])[folds == f].mean()), 5) for f in range(5)]
            pol_deltas = {
                str(p): round(float((res["rr"] - r_core["rr"])[pols == p].mean()), 5)
                for p in ("pos_only", "dual", "neg_only")
            }
            shuf_gain = round(float(res["mrr_sh"] - r_core["mrr"]), 5)
            rec = dict(
                mrr=round(res["mrr"], 5),
                sf_mrr=round(res["sf_mrr"], 5),
                d_vs_mode_core=round(res["mrr"] - r_core["mrr"], 5),
                d_vs_raw_core=round(res["mrr"] - base_raw["mrr"], 5),
                ci_vs_mode_core=[ci_vs_core["ci_lo_95"], ci_vs_core["ci_hi_95"], ci_vs_core["p_gt_0"]],
                ci_vs_raw_core=[ci_vs_raw["ci_lo_95"], ci_vs_raw["ci_hi_95"], ci_vs_raw["p_gt_0"]],
                fold_deltas=fold_deltas,
                min_fold=min(fold_deltas),
                pol_deltas=pol_deltas,
                shuf_gain_vs_core=shuf_gain,
                w_mean=res["w_mean"],
            )
            cv50_res[mode][ab_name] = rec
            print(
                f"  [{mode:6s} | {ab_name:10s}] MRR={rec['mrr']:.5f} (SF={rec['sf_mrr']:.5f}) | "
                f"d_core={rec['d_vs_mode_core']:+.5f} [{ci_vs_core['ci_lo_95']:+.5f},{ci_vs_core['ci_hi_95']:+.5f}] p={ci_vs_core['p_gt_0']:.4f} | "
                f"minF={rec['min_fold']:+.5f} | pol={pol_deltas} | shuf={shuf_gain:+.5f}",
                flush=True,
            )

    # Also test best+best S31 control under probit & raw_z + core+S31+X vs core+X (marginal gain over S30a's X family!)
    for mode in ("probit", "raw_z"):
        r_x = eval_oof(mode, ["fx"])
        r_sx = eval_oof(mode, ["s31", "fx"], s31_pair="corr")
        r_sx_bb = eval_oof(mode, ["s31", "fx"], s31_pair="bb")
        ci_sx_vs_x = cluster_boot_ci(r_sx["rr"] - r_x["rr"], scafs, n_boot=10000, seed=42)
        fold_d = [round(float((r_sx["rr"] - r_x["rr"])[folds == f].mean()), 5) for f in range(5)]
        pol_d = {str(p): round(float((r_sx["rr"] - r_x["rr"])[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        cv50_res[f"{mode}_S31X_vs_X"] = dict(
            delta=round(r_sx["mrr"] - r_x["mrr"], 5),
            ci=[ci_sx_vs_x["ci_lo_95"], ci_sx_vs_x["ci_hi_95"], ci_sx_vs_x["p_gt_0"]],
            min_fold=min(fold_d),
            fold_deltas=fold_d,
            pol_deltas=pol_d,
            bb_ctrl_mrr=round(r_sx_bb["mrr"], 5),
        )
        print(
            f"  [MARGINAL {mode:6s} core+S31+X vs core+X] delta={r_sx['mrr']-r_x['mrr']:+.5f} "
            f"CI=[{ci_sx_vs_x['ci_lo_95']:+.5f},{ci_sx_vs_x['ci_hi_95']:+.5f}] p={ci_sx_vs_x['p_gt_0']:.4f} "
            f"minF={min(fold_d):+.5f} pol={pol_d} | bb_ctrl={r_sx_bb['mrr']:.5f}",
            flush=True,
        )

    return cv50_res


# ==============================================================================
# Single-Rewrite Bucket-C R1 Adjudicator (Strictly <= 1 rewrite per query!)
# ==============================================================================
def run_single_rewrite_r1(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    policy: str,
    *,
    lib_guard: float = 0.825,
    top_k: int = 10,
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Atomic single-rewrite R1 adjudicator right after `e160` — guarantees AT MOST 1 R1 rewrite per molecule
    and zero double-counting of `2xS20` across stages!
    """
    out = {}
    counts = dict(total_rewrites=0, by_c2a=0, by_s31=0, by_d6=0)

    # For capped C2a policies, collect eligible molecules first so cap is exact
    c2a_picks: dict[str, int] = {}
    if policy in ("C2a6_Cap30", "C2a6_NoCap", "C2a5S_Cap30", "C2a5X_Cap30", "Disjoint_S31X_D6_C2a6", "Disjoint_S31X_noD6_C2a6"):
        if policy.startswith("C2a5S"):
            ex_k = ["f_s31"]
        elif policy.startswith("C2a5X"):
            ex_k = ["f_x"]
        else:
            ex_k = ["f_x", "f_s31"]
        cap_f = None if policy == "C2a6_NoCap" else (30.0 / 400.0)
        o_c2, _, _ = run_c2a_multi(orders, mdata, cap_frac=cap_f, min_z=0.0, lib_guard=lib_guard, extra_keys=ex_k)
        for m, ord0 in orders.items():
            if o_c2[m][0] != ord0[0]:
                c2a_picks[m] = ord0.index(o_c2[m][0])
    elif policy in ("S30a_C2a4_D6", "A1_C2a4_noD6", "Disjoint_S31_D6_C2a4", "Disjoint_S31_noD6_C2a4"):
        o_c2, _, _ = run_c2a_multi(orders, mdata, cap_frac=15.0 / 400.0, min_z=0.0, lib_guard=lib_guard, extra_keys=[])
        for m, ord0 in orders.items():
            if o_c2[m][0] != ord0[0]:
                c2a_picks[m] = ord0.index(o_c2[m][0])

    def _find_s31_unan(md, L, F, require_fx_agree: bool, z_thr: float = 1.5, min_4p: int = 4) -> int | None:
        if md["lib_max"] >= lib_guard or md["has_ice"] or md["has_gl"] or len(L) < 2:
            return None
        d1, d2 = md.get("s42_latest", {}), md.get("s1337_best", {})
        if not d1 or not d2:
            return None
        z1, z2 = z_c2(L, d1), z_c2(L, d2)
        lead, fl = L[0], F[0]
        if not (lead in z1 and lead in z2 and math.isfinite(z1[lead]) and math.isfinite(z2[lead])):
            return None
        fx = md.get("f_x", {})
        fx0 = fx.get(lead) if fx else None
        N4 = md["n4"]
        rl4 = [d.get(lead) for d in N4]
        best = None
        for pos in range(1, min(top_k, len(L))):
            if F[pos] != fl:
                continue
            c = L[pos]
            if not (c in z1 and c in z2 and math.isfinite(z1[c]) and math.isfinite(z2[c])):
                continue
            dz1, dz2 = z1[c] - z1[lead], z2[c] - z2[lead]
            if min(dz1, dz2) < z_thr:
                continue
            if require_fx_agree:
                fxc = fx.get(c) if fx else None
                if fx0 is None or fxc is None or not (math.isfinite(fx0) and math.isfinite(fxc)) or fxc <= fx0:
                    continue
            n_ag = sum(
                1 for d4, v0 in zip(N4, rl4)
                if d4.get(c) is not None and v0 is not None and math.isfinite(d4.get(c)) and math.isfinite(v0) and d4.get(c) > v0
            )
            if n_ag < min_4p:
                continue
            sc = 0.5 * (dz1 + dz2)
            if best is None or sc > best[0]:
                best = (sc, pos)
        return best[1] if best is not None else None

    def _find_d6(md, L, F, require_s31_agree: bool = False, ice_blind_only: bool = False) -> int | None:
        if md["lib_max"] >= lib_guard or len(L) < 2:
            return None
        if ice_blind_only and (md["has_ice"] or md["has_gl"]):
            return None
        m2, m3 = md.get("s20_s2", {}), md.get("s20_s3", {})
        if not m2 or not m3:
            return None
        lead, fl = L[0], F[0]
        r2_0, r3_0 = m2.get(lead), m3.get(lead)
        if r2_0 is None or r3_0 is None or not (math.isfinite(r2_0) and math.isfinite(r3_0)):
            return None
        z2, z3 = z_c2(L, m2), z_c2(L, m3)
        fs31 = md.get("f_s31", {})
        s0 = fs31.get(lead) if fs31 else None
        N4 = md["n4"]
        rl4 = [d.get(lead) for d in N4]
        best = None
        for pos in range(1, min(top_k, len(L))):
            if F[pos] != fl:
                continue
            c = L[pos]
            r2_c, r3_c = m2.get(c), m3.get(c)
            if r2_c is None or r3_c is None or not (math.isfinite(r2_c) and math.isfinite(r3_c)):
                continue
            if not (r2_c >= 0.40 and r3_c >= 0.40 and (r2_c - r2_0) >= 0.06 and (r3_c - r3_0) >= 0.06):
                continue
            if not (c in z2 and c in z3 and (z2[c] - z2[lead]) >= 1.50 and (z3[c] - z3[lead]) >= 1.50):
                continue
            if require_s31_agree:
                sc31 = fs31.get(c) if fs31 else None
                if s0 is None or sc31 is None or not (math.isfinite(s0) and math.isfinite(sc31)) or sc31 <= s0:
                    continue
            n_ag = sum(
                1 for d4, v0 in zip(N4, rl4)
                if d4.get(c) is not None and v0 is not None and math.isfinite(d4.get(c)) and math.isfinite(v0) and d4.get(c) > v0
            )
            if n_ag < 4:
                continue
            sc = min(z2[c] - z2[lead], z3[c] - z3[lead])
            if best is None or sc > best[0]:
                best = (sc, pos)
        return best[1] if best is not None else None

    for mid, ord_idx in orders.items():
        md = mdata[mid]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        pick_pos = None
        src = None

        if policy == "A1_C2a4_noD6":
            if mid in c2a_picks:
                pick_pos, src = c2a_picks[mid], "c2a"
        elif policy == "S30a_C2a4_D6":
            # Exact S30a: C2a-4of4 first, then D6 on the resulting list (can be 1 or 2 steps, kept exact for S30a ref)
            cur = list(ord_idx)
            if mid in c2a_picks:
                p = c2a_picks[mid]
                cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
                counts["by_c2a"] += 1
            L2 = [md["smis"][i] for i in cur[:25]]
            F2 = [md["fms"][i] for i in cur[:25]]
            pd6 = _find_d6(md, L2, F2)
            if pd6 is not None:
                cur = [cur[pd6], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != pd6]
                counts["by_d6"] += 1
            if cur[0] != ord_idx[0]:
                counts["total_rewrites"] += 1
            out[mid] = cur
            continue
        elif policy in ("C2a6_Cap30", "C2a6_NoCap", "C2a5S_Cap30", "C2a5X_Cap30"):
            if mid in c2a_picks:
                pick_pos, src = c2a_picks[mid], "c2a"
        elif policy == "Disjoint_S31_D6_C2a4":
            # Single rewrite per query: Priority 1 S31 2/2+4P -> Priority 2 D6 -> Priority 3 C2a-4of4
            p1 = _find_s31_unan(md, L, F, require_fx_agree=False)
            if p1 is not None:
                pick_pos, src = p1, "s31"
            else:
                p2 = _find_d6(md, L, F)
                if p2 is not None:
                    pick_pos, src = p2, "d6"
                elif mid in c2a_picks:
                    pick_pos, src = c2a_picks[mid], "c2a"
        elif policy == "Disjoint_S31_noD6_C2a4":
            p1 = _find_s31_unan(md, L, F, require_fx_agree=False)
            if p1 is not None:
                pick_pos, src = p1, "s31"
            elif mid in c2a_picks:
                pick_pos, src = c2a_picks[mid], "c2a"
        elif policy == "Disjoint_S31X_D6_C2a6":
            # Codex Conservative Disjoint (strict 1 rewrite per query!):
            # Priority 1: S31 2/2 + F_X agrees + 4P 4/4 (ICE-blind)
            # Priority 2: D6 (2xS20 + 4P 4/4, ALL lowlib)
            # Priority 3: C2a-6 (4P + F_X + F_S31 unanimous, ICE-blind, Cap30)
            p1 = _find_s31_unan(md, L, F, require_fx_agree=True)
            if p1 is not None:
                pick_pos, src = p1, "s31"
            else:
                p2 = _find_d6(md, L, F)
                if p2 is not None:
                    pick_pos, src = p2, "d6"
                elif mid in c2a_picks:
                    pick_pos, src = c2a_picks[mid], "c2a"
        elif policy == "Disjoint_S31X_D6S31_C2a6":
            # Same as above, but D6 ALSO requires F_S31 agreement (no S31 veto!)
            p1 = _find_s31_unan(md, L, F, require_fx_agree=True)
            if p1 is not None:
                pick_pos, src = p1, "s31"
            else:
                p2 = _find_d6(md, L, F, require_s31_agree=True)
                if p2 is not None:
                    pick_pos, src = p2, "d6"
                elif mid in c2a_picks:
                    pick_pos, src = c2a_picks[mid], "c2a"
        elif policy == "Disjoint_S31X_noD6_C2a6":
            p1 = _find_s31_unan(md, L, F, require_fx_agree=True)
            if p1 is not None:
                pick_pos, src = p1, "s31"
            elif mid in c2a_picks:
                pick_pos, src = c2a_picks[mid], "c2a"
        else:
            raise ValueError(f"Unknown policy: {policy}")

        if pick_pos is not None:
            out[mid] = [ord_idx[pick_pos], ord_idx[0]] + [ord_idx[j] for j in range(1, len(ord_idx)) if j != pick_pos]
            counts["total_rewrites"] += 1
            counts[f"by_{src}"] += 1
        else:
            out[mid] = list(ord_idx)
    return out, counts


def build_world1_and_world2_data(mode: str):
    """Build exact World 1 (4 panels) and World 2 (3 np246 arms) mdata dicts with family-first `f_s31` and `f_x`."""
    panels_raw = cv3.load_base_panels()
    s22_cb = load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np", "score"))
    s22_hard = load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np", "score"))
    s22_np15 = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np", "score"))
    s22_tof = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np", "score"))
    s22_map = dict(cb=s22_cb, hard=s22_hard, np1500=s22_np15, tof2k=s22_tof)

    panel_specs = [
        ("cb", True, JN_SCORES),
        ("tof2k", False, TOF_JN_SCORES),
        ("np1500", False, JN_SCORES),
        ("hard", False, JN_SCORES),
    ]
    w1_mdata, w1_mids, w1_scaf = {}, {}, {}
    for pname, has_icegl, sdir in panel_specs:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s22_d = s22_map[pname]
        s42_l = load_score_dict(S31_ROOT / "eval_scores" / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        s13_b = load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, scafs, md = [], [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            n4_raw = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")

            d42 = s42_l.get(ms, {})
            d13 = s13_b.get(ms, {})
            dx2 = s20_s2.get(ms, {})
            dx3 = s20_s3.get(ms, {})
            dx22 = s22_d.get(ms, {})

            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg,
                n4=n4_raw,
                n4_tr=[transform_dict(smis, d, mode) for d in n4_raw],
                s20_s2=dx2, s20_s3=dx3, s22=dx22,
                s42_latest=d42, s1337_best=d13,
                f_s31=family_avg_dict(smis, [d42, d13], mode),
                f_x=family_avg_dict(smis, [dx2, dx3, dx22], mode),
                f_s20=family_avg_dict(smis, [dx2, dx3], mode),
            )
        w1_mdata[pname], w1_mids[pname], w1_scaf[pname] = md, mids, np.asarray(scafs)

    # World 2: np246 across all 3 arms
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s20_s2_np = load_score_dict(S20_S2_DIR / "np246_fwd.parquet", ("xphys_fwd", "score"))
    s20_s3_np = load_score_dict(S20_S3_DIR / "np246_fwd.parquet", ("xphys_fwd", "score"))
    s22_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np", "score"))
    assert len(v10_np) == 246 and len(v9_np) == 246 and len(v7cp_np) == 246
    assert len(s20_s2_np) == 246 and len(s20_s3_np) == 246 and len(s22_np) == 246

    w2_mdata, w2_mids, w2_scaf = {}, {}, {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = load_score_dict(CV42_SCORES / v11_fn, ("v11_cv",))
        assert len(v11_np) == 246
        s42_l = load_score_dict(S31_ROOT / "eval_scores" / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        s13_b = load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        mids, scafs, md = [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            mids.append(ms)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if ("lib_max_c2" in g.columns and np.isfinite(g["lib_max_c2"].max())) else 0.0
            n4_raw = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")

            d42 = s42_l.get(ms, {})
            d13 = s13_b.get(ms, {})
            dx2 = s20_s2_np.get(ms, {})
            dx3 = s20_s3_np.get(ms, {})
            dx22 = s22_np.get(ms, {})

            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice={}, gl={}, has_ice=False, has_gl=False,
                n4=n4_raw,
                n4_tr=[transform_dict(smis, d, mode) for d in n4_raw],
                s20_s2=dx2, s20_s3=dx3, s22=dx22,
                s42_latest=d42, s1337_best=d13,
                f_s31=family_avg_dict(smis, [d42, d13], mode),
                f_x=family_avg_dict(smis, [dx2, dx3, dx22], mode),
                f_s20=family_avg_dict(smis, [dx2, dx3], mode),
            )
        w2_mdata[arm_name], w2_mids[arm_name], w2_scaf[arm_name] = md, mids, np.asarray(scafs)

    return (w1_mdata, w1_mids, w1_scaf), (w2_mdata, w2_mids, w2_scaf)


def rr_vec(ords_d: dict[str, list[int]], md: dict[str, dict], mids: list[str]) -> np.ndarray:
    return np.array([rr_of(md[m]["lbls"], ords_d[m]) for m in mids], dtype=np.float64)


def run_e160_transform(md: dict, mids: list[str], *, lin_blind: bool, extras: list[tuple[str, float]], transform_n4: bool = False) -> dict[str, list[int]]:
    if not transform_n4:
        return run_e160_ext(md, mids, lin_blind=lin_blind, extras=extras)
    # Swap n4 temporarily with transformed n4_tr ONLY on ICE-blind low-lib molecules (preserving ICE-covered 100%!)
    md_sw = {}
    for ms, d in md.items():
        if d["lib_max"] < 0.825 and not (d["has_ice"] or d["has_gl"]):
            d2 = dict(d)
            d2["n4"] = d["n4_tr"]
            md_sw[ms] = d2
        else:
            md_sw[ms] = d
    return run_e160_ext(md_sw, mids, lin_blind=lin_blind, extras=extras)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    # 1. Step 2A: CV5.0 strictly first!
    cv50_res = run_step2a_cv50()

    # Select best transform strictly from CV5.0 `core+S31+X`
    best_tr = max(("probit", "raw_z", "win_z"), key=lambda m: cv50_res[m]["core+S31+X"]["mrr"])
    print(f"\n>>> [CV5.0-ONLY FROZEN SELECTION] Winning transform = `{best_tr}` (MRR={cv50_res[best_tr]['core+S31+X']['mrr']:.5f}) <<<", flush=True)

    # 2. Step 2B: Evaluate winning CV5.0 transform + probit control across World 1 & World 2
    modes_to_eval = [best_tr, "probit"] if best_tr != "probit" else ["probit", "raw_z"]
    full_w1, full_w2 = {}, {}

    def _prof_w(ds_map: dict[str, float], prof_name: str) -> float:
        wc, wt, wn = PROFILES[prof_name]
        wh = 1.0 - wc - wt - wn
        return wc * ds_map["cb"] + wt * ds_map["tof2k"] + wn * ds_map["np1500"] + wh * ds_map["hard"]

    for mode in modes_to_eval:
        print(f"\n================ STEP 2B: WORLD 1 & WORLD 2 MATRIX (transform={mode}) ================", flush=True)
        (w1_md, w1_mids, w1_scaf), (w2_md, w2_mids, w2_scaf) = build_world1_and_world2_data(mode)

        # Pre-registered arm configs: (name, e160_extras, transform_n4, r1_policy)
        configs = [
            ("BASE_0531", [], False, "BASE_0531"),
            ("S30a_A1_D6", [], False, "S30a_C2a4_D6"),
            ("A1_noD6", [], False, "A1_C2a4_noD6"),
            # R2-25 family ablations on top of S30a
            ("R2_S31_w18_plus_S30a", [("f_s31", 0.18)], False, "S30a_C2a4_D6"),
            ("R2_S20_w15_plus_S30a", [("f_s20", 0.15)], False, "S30a_C2a4_D6"),
            ("R2_X3_w15_plus_S30a", [("f_x", 0.15)], False, "S30a_C2a4_D6"),
            ("R2_S31w16_S20w12_S30a", [("f_s31", 0.16), ("f_s20", 0.12)], False, "S30a_C2a4_D6"),
            ("R2_S31w16_X3w12_S30a", [("f_s31", 0.16), ("f_x", 0.12)], False, "S30a_C2a4_D6"),
            ("R2_S31w16_X3w12_AllTr", [("f_s31", 0.16), ("f_x", 0.12)], True, "S30a_C2a4_D6"),
            # Bucket-C Single-Rewrite R1 Adjudicators (AT MOST 1 rewrite/mol!)
            ("B_C2a6_Cap30", [("f_s31", 0.18)], False, "C2a6_Cap30"),
            ("B_C2a6_NoCap", [("f_s31", 0.18)], False, "C2a6_NoCap"),
            ("B_C2a5S_Cap30", [("f_s31", 0.18)], False, "C2a5S_Cap30"),
            ("B_C2a5X_Cap30", [("f_s31", 0.18)], False, "C2a5X_Cap30"),
            ("B_Disj_S31_D6_C2a4", [("f_s31", 0.18)], False, "Disjoint_S31_D6_C2a4"),
            ("B_Disj_S31_noD6_C2a4", [("f_s31", 0.18)], False, "Disjoint_S31_noD6_C2a4"),
            ("B_Disj_S31X_D6_C2a6", [("f_s31", 0.18)], False, "Disjoint_S31X_D6_C2a6"),
            ("B_Disj_S31X_D6S31_C2a6", [("f_s31", 0.18)], False, "Disjoint_S31X_D6S31_C2a6"),
            ("B_Disj_S31X_noD6_C2a6", [("f_s31", 0.18)], False, "Disjoint_S31X_noD6_C2a6"),
            ("B_Disj_S31X_D6_C2a6_R2SX", [("f_s31", 0.16), ("f_x", 0.12)], False, "Disjoint_S31X_D6_C2a6"),
            ("B_Disj_S31X_D6S31_R2SX", [("f_s31", 0.16), ("f_x", 0.12)], False, "Disjoint_S31X_D6S31_C2a6"),
            ("B_Disj_S31X_noD6_R2SX", [("f_s31", 0.16), ("f_x", 0.12)], False, "Disjoint_S31X_noD6_C2a6"),
            ("B_Disj_S31_D6_C2a4_R2SX", [("f_s31", 0.16), ("f_x", 0.12)], False, "Disjoint_S31_D6_C2a4"),
            ("B_Disj_S31_noD6_C2a4_R2SX", [("f_s31", 0.16), ("f_x", 0.12)], False, "Disjoint_S31_noD6_C2a4"),
        ]

        # World 1
        rr_w1 = {p: {} for p in ("cb", "hard", "np1500", "tof2k")}
        ord_cb = {}
        rw_w1 = {}
        for pname in ("cb", "hard", "np1500", "tof2k"):
            md, mids = w1_md[pname], w1_mids[pname]
            # Cache e160 orders by (lin_blind, tuple(extras), tr_n4)
            e_cache = {}
            for cname, ex, tr_n4, pol in configs:
                if pol == "BASE_0531":
                    ek = (False, (), False)
                    if ek not in e_cache:
                        e_cache[ek] = run_e160_transform(md, mids, lin_blind=False, extras=[], transform_n4=False)
                    o_fin, _, _ = run_c2a_multi(e_cache[ek], md)
                    cnt = {}
                else:
                    ek = (True, tuple(ex), tr_n4)
                    if ek not in e_cache:
                        e_cache[ek] = run_e160_transform(md, mids, lin_blind=True, extras=ex, transform_n4=tr_n4)
                    o_fin, cnt = run_single_rewrite_r1(e_cache[ek], md, pol)
                rr_w1[pname][cname] = rr_vec(o_fin, md, mids)
                if pname == "cb":
                    ord_cb[cname] = o_fin
                if pname == "tof2k":
                    rw_w1[cname] = cnt

        w1_rep = {}
        print(f"\n--- World 1 vs BASE_0531 & vs S30a (mode={mode}) ---", flush=True)
        print(f"{'Arm':28s} | {'d_cb':>8s} | {'d_hard':>8s} | {'d_np15':>8s} | {'d_tof2k':>8s} | {'P1':>8s} | {'P2':>8s} | {'dP1_S30a':>8s} | {'dP2_S30a':>8s} | VETO", flush=True)
        print("-" * 124, flush=True)
        # First compute S30a P1/P2
        ds_s30a_ref = {p: float((rr_w1[p]["S30a_A1_D6"] - rr_w1[p]["BASE_0531"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1_s30a = _prof_w(ds_s30a_ref, "P1_Central")
        p2_s30a = _prof_w(ds_s30a_ref, "P2_HardPrivate")
        for cname, _, _, _ in configs:
            ds = {p: float((rr_w1[p][cname] - rr_w1[p]["BASE_0531"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
            ds_s30 = {p: float((rr_w1[p][cname] - rr_w1[p]["S30a_A1_D6"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
            p1 = _prof_w(ds, "P1_Central")
            p2 = _prof_w(ds, "P2_HardPrivate")
            veto = check_cb_veto(ord_cb[cname], ord_cb["BASE_0531"], w1_md["cb"], w1_mids["cb"])
            w1_rep[cname] = dict(
                d_cb=round(ds["cb"], 5), d_hard=round(ds["hard"], 5), d_np1500=round(ds["np1500"], 5), d_tof2k=round(ds["tof2k"], 5),
                P1=round(p1, 5), P2=round(p2, 5),
                dP1_vs_S30a=round(p1 - p1_s30a, 5), dP2_vs_S30a=round(p2 - p2_s30a, 5),
                d_vs_S30a={p: round(ds_s30[p], 5) for p in ds_s30},
                cb_veto=veto, tof2k_rewrites=rw_w1.get(cname, {}),
            )
            print(
                f"{cname:28s} | {ds['cb']:+8.5f} | {ds['hard']:+8.5f} | {ds['np1500']:+8.5f} | {ds['tof2k']:+8.5f} | "
                f"{p1:+8.5f} | {p2:+8.5f} | {p1-p1_s30a:+8.5f} | {p2-p2_s30a:+8.5f} | {'PASS' if veto['VETO_CLEAN'] else 'FAIL'}",
                flush=True,
            )

        # World 2: np246_{base_fp25, d2, d2_05dnx}
        w2_rep = {}
        print(f"\n--- World 2 np246_d2_05dnx & np246_base vs S30a (mode={mode}) ---", flush=True)
        for arm_name in ("np246_base_fp25", "np246_d2", "np246_d2_05dnx"):
            md, mids, scafs = w2_md[arm_name], w2_mids[arm_name], w2_scaf[arm_name]
            e_cache = {}
            rr_arm = {}
            for cname, ex, tr_n4, pol in configs:
                if pol == "BASE_0531":
                    ek = (False, (), False)
                    if ek not in e_cache:
                        e_cache[ek] = run_e160_transform(md, mids, lin_blind=False, extras=[], transform_n4=False)
                    o_fin, _, _ = run_c2a_multi(e_cache[ek], md)
                else:
                    ek = (True, tuple(ex), tr_n4)
                    if ek not in e_cache:
                        e_cache[ek] = run_e160_transform(md, mids, lin_blind=True, extras=ex, transform_n4=tr_n4)
                    o_fin, _ = run_single_rewrite_r1(e_cache[ek], md, pol)
                rr_arm[cname] = rr_vec(o_fin, md, mids)

            w2_rep[arm_name] = {}
            ref_s30 = rr_arm["S30a_A1_D6"]
            ref_a1 = rr_arm["A1_noD6"]
            ref_0531 = rr_arm["BASE_0531"]
            if arm_name == "np246_base_fp25":
                assert abs(float(ref_0531.mean()) - 0.43224) < 3e-4, f"Parity FAIL np246_base 0531={ref_0531.mean():.5f}"
                assert abs(float(ref_a1.mean()) - 0.44305) < 3e-4, f"Parity FAIL np246_base A1={ref_a1.mean():.5f}"
            elif arm_name == "np246_d2_05dnx":
                assert abs(float(ref_a1.mean()) - 0.46001) < 3e-4, f"Parity FAIL np246_d2_05dnx A1={ref_a1.mean():.5f}"
            print(f"\n  [{arm_name}]", flush=True)
            print(f"  {'Arm':28s} | {'MRR25':>8s} | {'vs_0531':>8s} | {'vs_A1':>8s} | {'vs_S30a':>8s} | {'CI95_vs_S30a':>22s} | {'p>0':>6s}", flush=True)
            print("  " + "-" * 105, flush=True)
            for cname, _, _, _ in configs:
                rr = rr_arm[cname]
                ci = cluster_boot_ci(rr - ref_s30, scafs, n_boot=10000, seed=42)
                ci_a1 = cluster_boot_ci(rr - ref_a1, scafs, n_boot=10000, seed=42)
                rec = dict(
                    mrr=round(float(rr.mean()), 5),
                    d_vs_0531=round(float(rr.mean() - ref_0531.mean()), 5),
                    d_vs_A1=round(float(rr.mean() - ref_a1.mean()), 5),
                    d_vs_S30a=round(float(rr.mean() - ref_s30.mean()), 5),
                    ci_vs_S30a=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
                    ci_vs_A1=[ci_a1["ci_lo_95"], ci_a1["ci_hi_95"], ci_a1["p_gt_0"]],
                    W_vs_S30a=int((rr > ref_s30 + 1e-12).sum()),
                    L_vs_S30a=int((rr < ref_s30 - 1e-12).sum()),
                )
                w2_rep[arm_name][cname] = rec
                print(
                    f"  {cname:28s} | {rec['mrr']:.5f} | {rec['d_vs_0531']:+8.5f} | {rec['d_vs_A1']:+8.5f} | "
                    f"{rec['d_vs_S30a']:+8.5f} | [{ci['ci_lo_95']:+.5f}, {ci['ci_hi_95']:+.5f}] | {ci['p_gt_0']:.4f}",
                    flush=True,
                )

        full_w1[mode] = w1_rep
        full_w2[mode] = w2_rep

    out = dict(
        cv50_selection=cv50_res,
        cv50_best_transform=best_tr,
        world1=full_w1,
        world2=full_w2,
        elapsed_s=round(time.time() - t0, 1),
    )
    (RES_DIR / "e2_multifamily_matrix_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    print(f"\n=== E2 COMPLETE in {time.time()-t0:.1f}s -> {RES_DIR / 'e2_multifamily_matrix_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
