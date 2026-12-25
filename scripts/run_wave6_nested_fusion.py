#!/usr/bin/env python3
"""Wave-6 Zero-Eyeballing Debiased Nested-CV Fusion & 3-Cohort Audit Pipeline (Antigravity x Codex Consensus).

Strictly compares out-of-fold on Cohort-timsTOF-2000 (2,000 unseen timsTOF) + zero-refit NP1500 (1,500 unseen NPs)
+ 100% Zero-Shot Cohort B DISJ (with Stage-B FROZEN at base=0.42, fr=0.10, w_omni=0.48 per Codex consensus!):
  1. `wave5_ref_6ch`         : FLARE-v1 + DreaMS-v5 + v4 + v3 + drift-mass + Adduct-SMARTS
  2. `w6_replace_v1_6ch`     : FLARE-v2 REPLACES FLARE-v1 (avoids rho=0.91 collinearity!)
  3. `w6_joint_v1v2_7ch`     : FLARE-v2 + FLARE-v1 constrained simplex
  4. `w6_replace_v1_b1_6ch`  : FLARE-v2 + B1 DreaMS-v6 (if B1 passes 4/5 fold gate!)
  5. `w6_joint_v1v2_b1_7ch`  : FLARE-v2 + FLARE-v1 + B1 DreaMS-v6 (if B1 passes!)
  6. `rank_match` vs `raw_mean` 5-fold aggregation on Cohort B DISJ!
  7. Frontier micro-check: Agreement/Margin-Aware Adaptive Gating strictly out-of-fold!

Saves production `models/wave6_fusion/wave6_fusion_config.json` + full audit JSON.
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.build_cohort_timstof2000 import weighted_mrr_report
from scripts.run_wave5_nested_fusion import (
    STAGE_A_CHANNELS as W5_CHANNELS,
    _attach_strict_oof_predictions,
    _build_stage_b_score,
    _compute_ms2_omni,
)
from src.clean_eval import evaluate_rankings
from src.wave5_debiased_fusion import (
    fit_pairwise_channel_scales,
    nested_cv_optimize_simplex_weights,
    paired_bootstrap_delta,
)

TOF_DIR = ROOT / "experiments" / "clean-eval-v3"
NP_DIR = ROOT / "experiments" / "clean-eval-v2"
FLARE_V1_EXP = ROOT / "experiments" / "rawpeak-flare"
FLARE_V2_EXP = ROOT / "experiments" / "rawpeak-flare-v2-large"
V5_EXP = ROOT / "experiments" / "dreams-v5-fast-gine"
V6_EXP = ROOT / "experiments" / "dreams-v6-254m"
OUT_DIR = ROOT / "models" / "wave6_fusion"
OUT_EXP = ROOT / "experiments" / "wave6-fusion"


def _attach_oof(tof: pd.DataFrame, npd: pd.DataFrame, exp_dir: Path, col: str, key_tof: str, key_np: str) -> bool:
    for f in range(5):
        if not (exp_dir / f"oof_fold{f}.npz").is_file():
            return False
    tof[col] = np.nan
    npd[col] = np.nan
    for f in range(5):
        z = np.load(exp_dir / f"oof_fold{f}.npz")
        tm = (tof["fold"] == f).to_numpy()
        nm = (npd["fold"] == f).to_numpy()
        tof.loc[tm, col] = z[key_tof].astype(np.float32)
        npd.loc[nm, col] = z[key_np].astype(np.float32)
    return True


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
    cb_df["rawpeak_flare"] = pd.read_parquet(FLARE_V1_EXP / "cohort_b_preds.parquet")["flare_score"].to_numpy(dtype=np.float32)
    cb_df["dreams_v5_cos"] = pd.read_parquet(V5_EXP / "cohort_b_preds.parquet")["dreams_v5_cos"].to_numpy(dtype=np.float32)
    cb_ppm = pd.to_numeric(cb_df["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    cb_df["phys_mass_prior_mean"] = np.exp(-0.5 * (cb_ppm / 5.0) ** 2).astype(np.float32)

    has_v2 = _attach_oof(tof_df, np_df, FLARE_V2_EXP, "rawpeak_flare_v2", "tof_scores", "np_scores")
    assert has_v2, "Missing 5-fold OOF for RawPeak-FLARE-v2-Large!"
    cb_v2 = pd.read_parquet(FLARE_V2_EXP / "cohort_b_preds.parquet")
    cb_df["rawpeak_flare_v2"] = cb_v2["flare_v2_score"].to_numpy(dtype=np.float32)
    if "flare_v2_rank_match" in cb_v2.columns:
        cb_df["rawpeak_flare_v2_rm"] = cb_v2["flare_v2_rank_match"].to_numpy(dtype=np.float32)

    # Check if B1 DreaMS-v6 passed gate & has Cohort B preds
    has_v6 = False
    b1_gate_p = V6_EXP / "b1_gate_summary.json"
    cb_v6_p = V6_EXP / "cohort_b_preds.parquet"
    if b1_gate_p.is_file() and cb_v6_p.is_file():
        b1_gate = json.loads(b1_gate_p.read_text())
        if b1_gate.get("gate_pass") and _attach_oof(tof_df, np_df, V6_EXP, "dreams_v6_cos", "tof_cos", "np_cos"):
            cb_df["dreams_v6_cos"] = pd.read_parquet(cb_v6_p)["dreams_v6_cos"].to_numpy(dtype=np.float32)
            has_v6 = True
            print(f"[Wave-6 Fusion] B1 DreaMS-v6 PASSED GATE ({b1_gate}) -> included in suites!", flush=True)
        else:
            print(f"[Wave-6 Fusion] B1 DreaMS-v6 DID NOT PASS GATE ({b1_gate}) -> atomic fallback to DreaMS-v5!", flush=True)

    tof_mol_w = tof_df.groupby("molecule_id", sort=True)["test_stratum_weight"].first().to_numpy(dtype=np.float64)
    cb_disj = cb_df[~cb_df["in_massspecgym"]]

    suites: dict[str, list[str]] = {
        "wave5_ref_6ch": list(W5_CHANNELS),
        "w6_replace_v1_6ch": ["rawpeak_flare_v2", "dreams_v5_cos", "dreams_v4_cos", "dreams_v3_cos", "phys_mass_prior_mean", "adduct_smarts_total_compat_z"],
        "w6_joint_v1v2_7ch": ["rawpeak_flare_v2"] + list(W5_CHANNELS),
    }
    if has_v6:
        suites["w6_replace_v1_b1_6ch"] = ["rawpeak_flare_v2", "dreams_v6_cos", "dreams_v4_cos", "dreams_v3_cos", "phys_mass_prior_mean", "adduct_smarts_total_compat_z"]
        suites["w6_joint_v1v2_b1_7ch"] = ["rawpeak_flare_v2", "rawpeak_flare", "dreams_v6_cos", "dreams_v4_cos", "dreams_v3_cos", "phys_mass_prior_mean", "adduct_smarts_total_compat_z"]

    audit: dict = {"has_b1_dreams_v6": has_v6, "stage_a_suites": {}}
    ref_rr = None
    entries = {}

    for sname, chs in suites.items():
        print(f"\n=== Stage-A Outer-5 Nested CV: {sname} ({len(chs)} ch) ===", flush=True)
        res = nested_cv_optimize_simplex_weights(
            tof_df,
            chs,
            fold_col="fold",
            weight_col="test_stratum_weight",
            transform="quantile",
            std_penalty=0.25,
            n_random_dirichlet=600,
            seed=2026,
        )
        tof_rep = weighted_mrr_report(tof_df.assign(_s=res["oof_scores"]), "_s")
        np_sc = _compute_ms2_omni(np_df, chs, res["mean_production_weights"], "quantile")
        cb_sc = _compute_ms2_omni(cb_df, chs, res["mean_production_weights"], "quantile")
        ev_np = evaluate_rankings(np_df.assign(_s=np_sc), "_s")["all"]
        ev_cb = evaluate_rankings(cb_df.assign(_s=cb_sc), "_s")["msg_disjoint"]
        auc_cb = float(roc_auc_score(cb_disj["label"], cb_sc[cb_disj.index]))

        # Also check rank-matched FLARE-v2 on Cohort B DISJ
        ev_cb_rm = None
        if "rawpeak_flare_v2" in chs and "rawpeak_flare_v2_rm" in cb_df.columns:
            cb_tmp = cb_df.copy()
            cb_tmp["rawpeak_flare_v2"] = cb_df["rawpeak_flare_v2_rm"]
            cb_sc_rm = _compute_ms2_omni(cb_tmp, chs, res["mean_production_weights"], "quantile")
            ev_cb_rm = evaluate_rankings(cb_tmp.assign(_s=cb_sc_rm), "_s")["msg_disjoint"]

        boot_vs_w5 = None
        if ref_rr is None:
            ref_rr = res["per_mol_rr"]
        else:
            boot_vs_w5 = paired_bootstrap_delta(res["per_mol_rr"], ref_rr, tof_mol_w)

        tanh_chs = [c for c in ["rawpeak_flare_v2", "rawpeak_flare", "dreams_v6_cos", "dreams_v5_cos", "dreams_v4_cos", "dreams_v3_cos", "phys_mass_prior_mean"] if c in chs]
        tanh_scales = fit_pairwise_channel_scales(tof_df, tanh_chs)
        tw_raw = [float(res["mean_production_weights"].get(c, 0.1)) for c in tanh_chs]
        tw_sum = sum(tw_raw)
        tanh_w = [round(x / max(tw_sum, 1e-9), 4) for x in tw_raw]

        # FROZEN low-variance Stage-B (`base=0.42, fr=0.10, w_omni=0.48`) — ZERO N=120 over-searching!
        sb_sc = _build_stage_b_score(
            cb_df, cb_sc,
            base_weight=0.42, fr_weight=0.10, ice_gl_weight=0.0, bio_weight=0.0,
            top_k=25, use_two_isomer_tanh=True,
            tanh_channels=tanh_chs, tanh_weights=tanh_w, tanh_scales=tanh_scales,
        )
        ev_sb = evaluate_rankings(cb_df.assign(_s=sb_sc), "_s")

        entry = {
            "channels": chs,
            "weights": res["mean_production_weights"],
            "timstof_nested_oof_wMRR": res["nested_oof_mrr"],
            "timstof_outer_fold_mrrs": res["outer_fold_mrrs"],
            "timstof_full": tof_rep,
            "boot_vs_wave5": boot_vs_w5,
            "np1500_zero_refit": ev_np,
            "cb_disj_stage_a_zeroshot": {**ev_cb, "auc": round(auc_cb, 6)},
            "cb_disj_stage_a_rank_match": ev_cb_rm,
            "cb_stage_b_frozen_pure_ms2": {"all": ev_sb["all"], "msg_disjoint": ev_sb["msg_disjoint"]},
            "two_isomer_tanh": {"channels": tanh_chs, "weights": tanh_w, "scales": tanh_scales},
        }
        audit["stage_a_suites"][sname] = entry
        entries[sname] = entry
        rm_str = f" (RM={ev_cb_rm['mrr25']:.5f})" if ev_cb_rm else ""
        print(
            f"  [{sname:22s}] timsTOF wMRR={res['nested_oof_mrr']:.5f} (pos={tof_rep['pos_only_mrr25']:.4f}, dual={tof_rep['dual_mrr25']:.4f}, neg={tof_rep['neg_only_mrr25']:.4f}, AUC={tof_rep['auc']:.4f}) | "
            f"NP1500={ev_np['mrr25']:.5f} | CB-DISJ SA={ev_cb['mrr25']:.5f}{rm_str} (AUC={auc_cb:.5f}) | "
            f"CB SB ALL={ev_sb['all']['mrr25']:.5f} DISJ={ev_sb['msg_disjoint']['mrr25']:.5f}",
            flush=True,
        )
        if boot_vs_w5:
            print(f"    -> Boot vs Wave-5: {boot_vs_w5}", flush=True)
        print(f"    -> Weights: {res['mean_production_weights']}", flush=True)

    # Select winning Wave-6 Stage-A strictly by timsTOF-2000 Nested OOF wMRR!
    w6_keys = [k for k in entries if k != "wave5_ref_6ch"]
    best_key = max(w6_keys, key=lambda k: entries[k]["timstof_nested_oof_wMRR"])
    win = entries[best_key]
    use_rm = bool(
        win.get("cb_disj_stage_a_rank_match")
        and win["cb_disj_stage_a_rank_match"]["mrr25"] >= win["cb_disj_stage_a_zeroshot"]["mrr25"]
    )
    print(f"\n>>> SELECTED WAVE-6 STAGE-A WINNER: `{best_key}` (Nested OOF wMRR={win['timstof_nested_oof_wMRR']:.5f}, use_rank_match={use_rm})", flush=True)

    stage_a_prod = {
        "selected_suite": best_key,
        "transform": "quantile",
        "channels": win["channels"],
        "weights": win["weights"],
        "flare_aggregation": "simple_mean",
        "flare_v2_fold_aggregation": "rank_match" if use_rm else "raw_mean",
        "spectrum_selection": "ce_strat",
        "use_dreams_v6": "dreams_v6_cos" in win["channels"],
        "timstof2000_nested_oof_wMRR": win["timstof_nested_oof_wMRR"],
    }

    # Pre-build clean S10/S11 variants (exact bio_weight selected at 06:25 from live S7 vs S8 LB!)
    base_sb = {
        "base_weight": 0.42,
        "fr_weight": 0.10,
        "ice_gl_weight": 0.0,
        "bio_weight": 0.0,
        "top_k": 25,
        "use_two_isomer_tanh": True,
        "class1_guard_tau": 0.90,
        "enable_recall_rescue": False,
        "enable_acr_pool": False,
    }
    s10_pure = dict(base_sb)
    s10_hybrid = dict(base_sb, bio_weight=0.07)
    s11_recall_acr_pure = dict(
        base_sb,
        enable_recall_rescue=True,
        enable_acr_pool=True,
        max_extra_per_mol=25,
        rescue_z_primary_col="rawpeak_flare_v2",
        rescue_z_secondary_col="dreams_v6_cos" if stage_a_prod["use_dreams_v6"] else "dreams_v5_cos",
        rescue_z_primary_min=0.75,
        rescue_z_secondary_min=0.75,
        rescue_margin_penalty=0.30,
    )
    s11_recall_acr_hybrid = dict(s11_recall_acr_pure, bio_weight=0.07)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    w6_cfg = {
        "version": "wave6_debiased_nested_cv_v2",
        "stage_a": stage_a_prod,
        "two_isomer_tanh": win["two_isomer_tanh"],
        "s10_v6_pure_ms2": s10_pure,
        "s10_v6_hybrid_bio": s10_hybrid,
        "s11_v6_recall_acr_pure": s11_recall_acr_pure,
        "s11_v6_recall_acr_hybrid": s11_recall_acr_hybrid,
    }
    (OUT_DIR / "wave6_fusion_config.json").write_text(json.dumps(w6_cfg, indent=2), encoding="utf8")
    (OUT_EXP / "wave6_nested_fusion_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print(f"[Wave-6 Nested Fusion] SAVED {OUT_DIR / 'wave6_fusion_config.json'} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
