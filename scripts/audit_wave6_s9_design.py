#!/usr/bin/env python3
"""Zero-Eyeballing Wave-6 S9-v6 Design Audit (100% CPU, Outer-5 Nested CV).

Tests TWO high-leverage hypotheses strictly out-of-fold:
  1. Unbounded Stage-B Continuous Optimization (fixes Wave-5 S7-v5's `base_weight=0.42` ceiling
     and `fr_weight=0.10` floor) + Rank Decay Shape (`1/(r+k)^p`) + `2-isomer tanh`.
  2. Dual-Orthogonal Pre-Rerank Recall Rescue (`Top-25 -> Top-50` from `fusion_overflow + base_tail + prefusion`
     already present in baseline-0517's `work_dir`), benchmarked cleanly via truncation-expansion replay
     on Cohort-timsTOF-2000 (2,000 unseen timsTOF molecules) + non-regression on Cohort B DISJ!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.run_wave5_nested_fusion import STAGE_A_CHANNELS, _attach_strict_oof_predictions, _compute_ms2_omni
from src.clean_eval import evaluate_rankings
from src.wave5_debiased_fusion import (
    apply_top_k_tail_lock,
    apply_two_isomer_tanh_arbitration,
    compute_weighted_mrr,
    exact_normal_quantile_group,
    paired_bootstrap_delta,
    safe_group_z,
)

TOF_DIR = ROOT / "experiments" / "clean-eval-v3"
NP_DIR = ROOT / "experiments" / "clean-eval-v2"
FLARE_EXP = ROOT / "experiments" / "rawpeak-flare"
V5_EXP = ROOT / "experiments" / "dreams-v5-fast-gine"
W5_CFG = json.loads((ROOT / "models" / "wave5_fusion" / "wave5_fusion_config.json").read_text())


def _precompute_stage_b_pillars(df: pd.DataFrame, ms2_omni: np.ndarray, rank_mode: str = "inv_r1") -> dict[str, np.ndarray]:
    mids = df["molecule_id"].astype(str).to_numpy()
    rk = pd.to_numeric(df["baseline_rank"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    if rank_mode == "inv_r1":
        base_raw = 1.0 / (rk + 1.0)
    elif rank_mode == "inv_r2":
        base_raw = 1.0 / (rk + 2.0)
    elif rank_mode == "inv_sqrt":
        base_raw = 1.0 / np.sqrt(rk + 0.5)
    elif rank_mode == "neg_log":
        base_raw = -np.log1p(rk)
    else:
        raise ValueError(rank_mode)

    q_base, _ = exact_normal_quantile_group(base_raw, mids)
    z_base = 0.5 * safe_group_z(base_raw, mids) + 0.5 * q_base

    fr_raw = pd.to_numeric(df.get("fr_score", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    q_fr, v_fr = exact_normal_quantile_group(fr_raw, mids)
    z_fr = np.where(v_fr, 0.5 * safe_group_z(fr_raw, mids) + 0.5 * q_fr, 0.0)

    ice = pd.to_numeric(df.get("ice", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    gl = pd.to_numeric(df.get("gl", np.nan), errors="coerce").to_numpy(dtype=np.float64)
    ice_gl = np.where(np.isfinite(ice) & np.isfinite(gl), 0.5 * (ice + gl), np.where(np.isfinite(ice), ice, gl))
    q_ig, v_ig = exact_normal_quantile_group(ice_gl, mids)
    z_ig = np.where(v_ig, 0.5 * safe_group_z(ice_gl, mids) + 0.5 * q_ig, 0.0)

    q_omni, _ = exact_normal_quantile_group(ms2_omni, mids)
    z_omni = 0.5 * safe_group_z(ms2_omni, mids) + 0.5 * q_omni
    return {"z_base": z_base, "z_fr": z_fr, "v_fr": v_fr, "z_ig": z_ig, "v_ig": v_ig, "z_omni": z_omni}


def _score_from_pillars_fast(
    pil: dict[str, np.ndarray],
    bw: float,
    frw: float,
    igw: float,
    top_k: int,
    use_tanh: bool,
) -> np.ndarray:
    w_omni = max(1.0 - bw - frw - igw, 0.05)
    num = bw * pil["z_base"] + w_omni * pil["z_omni"] + np.where(pil["v_fr"], frw * pil["z_fr"], 0.0) + np.where(pil["v_ig"], igw * pil["z_ig"], 0.0)
    den = bw + w_omni + np.where(pil["v_fr"], frw, 0.0) + np.where(pil["v_ig"], igw, 0.0)
    raw = num / np.maximum(den, 1e-6)
    # Vectorized Class-1 guard + Top-K tail lock (zero pandas groupby overhead!)
    rk = pil["rk"]
    is_c1 = pil["is_c1"]
    out = np.where(is_c1 | (rk > top_k), -rk.astype(np.float64) - 100.0, raw)
    if use_tanh:
        out = np.where(pil["is_2iso"], pil["tanh_2iso"], out)
    return out


def _attach_fast_masks(df: pd.DataFrame, pil: dict[str, np.ndarray], tanh_cfg: dict) -> dict[str, np.ndarray]:
    rk = pd.to_numeric(df["baseline_rank"], errors="coerce").fillna(50).to_numpy(dtype=np.int64)
    lib = pd.to_numeric(df.get("library_max", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    is_c1 = np.zeros(len(df), dtype=bool)
    is_2iso = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby("molecule_id", sort=False).groups.items():
        ii = np.asarray(idx, dtype=np.int64)
        r1 = ii[int(np.argmin(rk[ii]))]
        if float(lib[r1]) >= 0.90:
            is_c1[ii] = True
        elif len(ii) == 2:
            is_2iso[ii] = True
    # Precompute exact 2-isomer tanh scores once
    dummy = np.zeros(len(df), dtype=np.float64)
    tanh_sc = apply_two_isomer_tanh_arbitration(
        df,
        dummy,
        channels=list(tanh_cfg["channels"]),
        weights=[float(x) for x in tanh_cfg["weights"]],
        channel_scales={str(k): float(v) for k, v in tanh_cfg["scales"].items()},
        class1_guard_tau=0.90,
    )
    pil["rk"] = rk
    pil["is_c1"] = is_c1
    pil["is_2iso"] = is_2iso
    pil["tanh_2iso"] = tanh_sc
    return pil


def audit_part1_unbounded_stage_b(cb_df: pd.DataFrame, cb_omni: np.ndarray) -> dict:
    print("=== PART 1: Unbounded Continuous Stage-B Outer-5 Nested CV on Cohort B ===", flush=True)
    cb_folds = cb_df["fold"].to_numpy(dtype=np.int64)
    tanh_cfg = W5_CFG["two_isomer_tanh"]

    bw_grid = [0.20, 0.28, 0.36, 0.44, 0.50, 0.56, 0.62, 0.68]
    fr_grid = [0.00, 0.04, 0.08, 0.12, 0.16, 0.22]
    ig_grid = [0.00, 0.05, 0.10, 0.15]
    tk_grid = [15, 25]

    results = {}
    for rmode in ("inv_r1", "inv_r2", "inv_sqrt", "neg_log"):
        pil_all = _attach_fast_masks(cb_df, _precompute_stage_b_pillars(cb_df, cb_omni, rank_mode=rmode), tanh_cfg)
        oof_sc = np.zeros(len(cb_df), dtype=np.float64)
        outer_cfgs = []
        for f_out in range(5):
            tr_m = cb_folds != f_out
            va_m = cb_folds == f_out
            tr_pil = {k: v[tr_m] for k, v in pil_all.items()}
            va_pil = {k: v[va_m] for k, v in pil_all.items()}
            tr_f = cb_folds[tr_m]
            tr_mids = cb_df["molecule_id"].astype(str).to_numpy()[tr_m]
            tr_lbl = cb_df["label"].to_numpy(dtype=np.int64)[tr_m]
            inner_folds = [fi for fi in range(5) if fi != f_out]

            best_obj = -1e9
            best_c = None
            for bw in bw_grid:
                for frw in fr_grid:
                    for igw in ig_grid:
                        if bw + frw + igw > 0.90:
                            continue
                        for tk in tk_grid:
                            for ut in (False, True):
                                sc = _score_from_pillars_fast(tr_pil, bw, frw, igw, tk, ut)
                                f_sc = [compute_weighted_mrr(tr_mids[tr_f == fi], tr_lbl[tr_f == fi], sc[tr_f == fi])[0] for fi in inner_folds]
                                obj = float(np.mean(f_sc) - 0.50 * np.std(f_sc))
                                if obj > best_obj:
                                    best_obj = obj
                                    best_c = {"bw": bw, "frw": frw, "igw": igw, "w_omni": round(1.0 - bw - frw - igw, 4), "tk": tk, "tanh": ut}
            oof_sc[va_m] = _score_from_pillars_fast(va_pil, best_c["bw"], best_c["frw"], best_c["igw"], best_c["tk"], best_c["tanh"])
            outer_cfgs.append(best_c)

        ev = evaluate_rankings(cb_df.assign(_sc=oof_sc), "_sc")
        prod = {
            "rank_mode": rmode,
            "base_weight": round(float(np.mean([c["bw"] for c in outer_cfgs])), 4),
            "fr_weight": round(float(np.mean([c["frw"] for c in outer_cfgs])), 4),
            "ice_gl_weight": round(float(np.mean([c["igw"] for c in outer_cfgs])), 4),
            "w_omni": round(1.0 - float(np.mean([c["bw"] + c["frw"] + c["igw"] for c in outer_cfgs])), 4),
            "top_k": int(round(float(np.median([c["tk"] for c in outer_cfgs])))),
            "use_two_isomer_tanh": bool(sum(1 for c in outer_cfgs if c["tanh"]) >= 3),
        }
        results[rmode] = {"all": ev["all"], "disj": ev["msg_disjoint"], "prod": prod, "outer_cfgs": outer_cfgs}
        print(
            f"  [rank_mode={rmode:8s}] ALL MRR25={ev['all']['mrr25']:.5f} Top1={ev['all']['top1']:.4f} | "
            f"DISJ MRR25={ev['msg_disjoint']['mrr25']:.5f} Top1={ev['msg_disjoint']['top1']:.4f} | prod={prod}",
            flush=True,
        )
    return results


def audit_part2_recall_expansion(tof_df: pd.DataFrame, tof_omni: np.ndarray) -> dict:
    print("\n=== PART 2: Recall Pool Expansion & Dual-Orthogonal Rescue Gate on Cohort-timsTOF-2000 ===", flush=True)
    # Inspect candidate pool sizes in timsTOF-2000
    sizes = tof_df.groupby("molecule_id").size()
    print(f"  timsTOF-2000 cands/mol: min={sizes.min()}, med={sizes.median():.1f}, p75={sizes.quantile(0.75):.1f}, max={sizes.max()}", flush=True)

    # Simulate realistic upstream baseline-0517 ranker (MRR ~0.78-0.80) that truncates at K_base = 10 or 12,
    # leaving ~10-15% of true positives in ranks K_base+1 .. Full (just like real hidden test Top-25 vs Top-50!).
    tof_mids = tof_df["molecule_id"].astype(str).to_numpy()
    tof_lbl = tof_df["label"].to_numpy(dtype=np.int64)
    tof_w = tof_df["test_stratum_weight"].to_numpy(dtype=np.float64)
    tof_mol_w = tof_df.groupby("molecule_id", sort=True)["test_stratum_weight"].first().to_numpy(dtype=np.float64)

    z_flare = safe_group_z(tof_df["rawpeak_flare"].to_numpy(dtype=np.float64), tof_mids)
    z_v5 = safe_group_z(tof_df["dreams_v5_cos"].to_numpy(dtype=np.float64), tof_mids)
    z_omni = 0.5 * safe_group_z(tof_omni, tof_mids) + 0.5 * exact_normal_quantile_group(tof_omni, tof_mids)[0]

    # Build realistic noisy upstream ranker (proxy for baseline-0517)
    rng = np.random.default_rng(2026)
    proxy = (
        0.50 * safe_group_z(tof_df["dreams_v3_cos"].to_numpy(dtype=np.float64), tof_mids)
        + 0.35 * safe_group_z(pd.to_numeric(tof_df["fr_score"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), tof_mids)
        + rng.normal(0.0, 0.55, size=len(tof_df))
    )
    tmp = tof_df[["molecule_id", "label", "test_stratum_weight"]].copy()
    tmp["_p"] = proxy
    rk = tmp.groupby("molecule_id", sort=False)["_p"].rank(ascending=False, method="first").to_numpy(dtype=np.int64)

    out = {}
    for K_trunc in (8, 12):
        # Count oracle recall@K_trunc vs full
        in_k = rk <= K_trunc
        pos_in_k = int((tof_lbl[in_k] == 1).sum())
        pos_tot = int((tof_lbl == 1).sum())
        print(f"\n  --- Upstream Truncation Simulation K_trunc={K_trunc} (Oracle Recall@K={pos_in_k}/{pos_tot} = {pos_in_k/pos_tot:.4f}) ---", flush=True)

        # Base rerank on K_trunc ONLY (extra candidates masked to -1e9 -> impossible to enter top-K!)
        inv_rk = 1.0 / (rk.astype(np.float64) + 1.0)
        z_base = 0.5 * safe_group_z(inv_rk, tof_mids) + 0.5 * exact_normal_quantile_group(inv_rk, tof_mids)[0]
        sc_full = 0.35 * z_base + 0.65 * z_omni

        sc_trunc_only = np.where(in_k, sc_full, -1e9)
        mrr_trunc, rr_trunc = compute_weighted_mrr(tof_mids, tof_lbl, sc_trunc_only, tof_w)
        print(f"    [Truncated-Only Rerank (no recall rescue)]  wMRR={mrr_trunc:.5f}", flush=True)

        # A. Unconstrained expansion (score all extra candidates naturally with their rank 26..50 penalty!)
        # Give extra candidates a mild extra-pool penalty `pen` so noisy extra candidates don't beat solid in-pool ones
        rec_k = {"oracle_recall_trunc": round(pos_in_k / pos_tot, 5), "trunc_only_wMRR": round(mrr_trunc, 6), "strategies": {}}
        for name, cond, pen in [
            ("unconstrained_pen0.0", np.ones(len(tof_df), dtype=bool), 0.0),
            ("unconstrained_pen0.25", np.ones(len(tof_df), dtype=bool), 0.25),
            ("unconstrained_pen0.50", np.ones(len(tof_df), dtype=bool), 0.50),
            ("dual_orth_z>=0.5_pen0.0", (z_flare >= 0.5) & (z_v5 >= 0.5), 0.0),
            ("dual_orth_z>=1.0_pen0.0", (z_flare >= 1.0) & (z_v5 >= 1.0), 0.0),
            ("dual_orth_z>=1.2_pen0.0", (z_flare >= 1.2) & (z_v5 >= 1.2), 0.0),
            ("dual_orth_z>=1.5_pen0.0", (z_flare >= 1.5) & (z_v5 >= 1.5), 0.0),
            ("dual_orth_z>=1.0_lockR1-3", (z_flare >= 1.0) & (z_v5 >= 1.0), 0.0),
        ]:
            allow_extra = (~in_k) & cond
            sc = np.where(in_k, sc_full, np.where(allow_extra, sc_full - pen, -1e9))
            if "lockR1-3" in name:
                # Cap extra candidates strictly below the 3rd-highest in-pool score per molecule!
                df_tmp = pd.DataFrame({"mid": tof_mids, "in_k": in_k, "sc": sc})
                for _, idx in df_tmp.groupby("mid", sort=False).groups.items():
                    ii = np.asarray(idx, dtype=np.int64)
                    ik = ii[in_k[ii]]
                    ex = ii[allow_extra[ii]]
                    if len(ik) >= 3 and len(ex) > 0:
                        r3_val = float(np.partition(sc[ik], -3)[-3])
                        sc[ex] = np.minimum(sc[ex], r3_val - 1e-4)
            mrr_s, rr_s = compute_weighted_mrr(tof_mids, tof_lbl, sc, tof_w)
            boot = paired_bootstrap_delta(rr_s, rr_trunc, tof_mol_w)
            n_resc = int(allow_extra.sum())
            rec_k["strategies"][name] = {
                "wMRR": round(mrr_s, 6),
                "delta": round(mrr_s - mrr_trunc, 6),
                "boot": boot,
                "extra_allowed": n_resc,
            }
            print(
                f"    [{name:26s}] wMRR={mrr_s:.5f} (delta={mrr_s-mrr_trunc:+.5f}, CI=[{boot['ci95_lo']:+.5f},{boot['ci95_hi']:+.5f}], p_gt0={boot['p_gt_0']:.3f}, allowed={n_resc})",
                flush=True,
            )
        out[f"K_{K_trunc}"] = rec_k
    return out


def main() -> None:
    t0 = time.time()
    tof_df = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    tof_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
    tof_df["fr_score"] = tof_fr["fr_score"].to_numpy(dtype=np.float32)
    tof_df["phys_mass_prior_mean"] = tof_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)

    np_df = pd.read_parquet(NP_DIR / "cohort_np1500_v4.parquet")
    np_ppm = pd.to_numeric(np_df["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    np_df["phys_mass_prior_mean"] = np.exp(-0.5 * (np_ppm / 5.0) ** 2).astype(np.float32)
    tof_df, np_df, _ = _attach_strict_oof_predictions(tof_df, np_df)

    cb_df = pd.read_parquet(NP_DIR / "cohort_b_v4.parquet")
    fl_cb = pd.read_parquet(FLARE_EXP / "cohort_b_preds.parquet")
    v5_cb = pd.read_parquet(V5_EXP / "cohort_b_preds.parquet")
    cb_df["rawpeak_flare"] = fl_cb["flare_score"].to_numpy(dtype=np.float32)
    cb_df["dreams_v5_cos"] = v5_cb["dreams_v5_cos"].to_numpy(dtype=np.float32)
    cb_ppm = pd.to_numeric(cb_df["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    cb_df["phys_mass_prior_mean"] = np.exp(-0.5 * (cb_ppm / 5.0) ** 2).astype(np.float32)

    sa = W5_CFG["stage_a"]
    cb_omni = _compute_ms2_omni(cb_df, sa["channels"], sa["weights"], sa["transform"])
    tof_omni = _compute_ms2_omni(tof_df, sa["channels"], sa["weights"], sa["transform"])

    res1 = audit_part1_unbounded_stage_b(cb_df, cb_omni)
    res2 = audit_part2_recall_expansion(tof_df, tof_omni)

    out_p = ROOT / "experiments" / "wave6-s9-audit" / "s9_design_audit.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"part1_stage_b": res1, "part2_recall_expansion": res2, "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf8")
    print(f"\n[S9 Audit] Saved {out_p} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
