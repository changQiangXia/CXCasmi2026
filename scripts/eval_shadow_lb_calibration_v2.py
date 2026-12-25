#!/usr/bin/env python3
"""Shadow-LB Partial-Order Calibration v2 (Mechanistic 3-State + Multi-Family Incumbent).

Fixes the two exact mechanistic biases diagnosed by Shadow-LB v1 (zero LB-weight fitting!):
  1. True 3-state CASMI26 rank distribution (r1=44%, in_pool_r2_25=21%, missing=35% -> Base MRR=0.517,
     Recall@25=0.65), preventing artificial 10x upweighting of in-pool misses that masked R1_harm.
  2. Multi-Family Incumbent Anchor on P_HARD, P_2K, P_NP1500 using the families ALREADY inside
     V66AG / S2-v2 (`0.45*z(FRNet) + 0.35*z(DreaMS-v3/v4) + 0.20*z(phys_mass)` — strictly ZERO FLARE/v5!),
     plus exact V66AG `base_score` on P_CB.
  3. Separate honest reporting of:
       - Axis 1: Head Safety & Net MRR under Real-Incumbent 3-State (`P_CB` + `P_HARD` + `P_2K` + `P_NP1500`)
       - Axis 2: Pure Ranks 2..10 Residual Skill (`KEEP1`, continuous `base_scores` vs rank-prior)
       - Axis 3: `weak` vs `nonweak` Stratum Balance (`Omer STRAT` test)
       - Axis 4: Missing-Candidate / Pool-Truncation Hazard (`NP250` + `S9` injection trap)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from scripts.eval_shadow_lb_calibration import (
    CB_DIR,
    FL1_DIR,
    FL2_DIR,
    HARD_DIR,
    LB_LEDGER,
    NP250_DIR,
    TOF_DIR,
    V5_DIR,
    W5_CFG,
    W6_CFG,
    _concordance,
    _load_oof_into,
    _paired_bootstrap_sign,
    _s9_inject_and_tanh_orders,
    _s12_orders,
    _sort_orders_from_col,
    _stage_a_scores,
    _stage_b_blend,
    build_panel_records,
    robust_z_mol,
)
from src.wave7_safe_residual import reorder_molecule_safe_residual

OUT_DIR = ROOT / "experiments" / "shadow-lb-calibration-v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_3state_weights(
    mol_df: pd.DataFrame,
    *,
    p_r1: float = 0.440,
    p_inpool_miss: float = 0.210,
    p_missing: float = 0.350,
    target_weak: float = 0.675,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Assign principled 3-state weights:
      - In-pool Rank-1 molecules get total weight `p_r1` (split across weak/nonweak to match target_weak)
      - In-pool Rank 2..25 molecules get total weight `p_inpool_miss` (split across weak/nonweak)
      - Missing-from-Top-25 truth state has fixed mass `p_missing` with RR=0 unless recovered.
    """
    r1_mask = (mol_df["anchor_rank"] == 1).to_numpy()
    r2_mask = ((mol_df["anchor_rank"] >= 2) & (mol_df["anchor_rank"] <= 25)).to_numpy()
    wk_mask = mol_df["is_weak"].to_numpy(dtype=bool)

    w = np.zeros(len(mol_df), dtype=np.float64)

    def _fill_stratum(mask: np.ndarray, total_mass: float) -> None:
        m_w = mask & wk_mask
        m_nw = mask & (~wk_mask)
        if m_w.any() and m_nw.any():
            w[m_w] = total_mass * target_weak / float(m_w.sum())
            w[m_nw] = total_mass * (1.0 - target_weak) / float(m_nw.sum())
        elif mask.any():
            w[mask] = total_mass / float(mask.sum())

    _fill_stratum(r1_mask, p_r1)
    _fill_stratum(r2_mask, p_inpool_miss)
    inpool_mass = float(w.sum())
    # Effective sample size over in-pool active molecules (plus missing state)
    w_norm = w / max(inpool_mass, 1e-12)
    ess_inpool = float(1.0 / np.sum(w_norm ** 2))
    anc_rr = float(np.sum(w * mol_df["anchor_rr"].to_numpy(dtype=np.float64)))  # missing contributes 0
    wk_ach = float(np.sum(w_norm * wk_mask.astype(np.float64)))
    return w, p_missing, {
        "n_mols": len(mol_df),
        "n_r1": int(r1_mask.sum()),
        "n_r2_25": int(r2_mask.sum()),
        "raw_rr": round(float(mol_df["anchor_rr"].mean()), 5),
        "anchor_3state_mrr": round(anc_rr, 5),
        "achieved_weak_inpool": round(wk_ach, 4),
        "ess_inpool": round(ess_inpool, 2),
        "p_r1": p_r1,
        "p_inpool_miss": p_inpool_miss,
        "p_missing": p_missing,
    }


def eval_3state(
    mol_records: list[dict[str, Any]],
    orders: list[list[int]],
    w_3state: np.ndarray,
) -> dict[str, Any]:
    """Evaluate policy under exact 3-state weights (where `sum(w_3state) = 1 - p_missing = 0.65`)."""
    n = len(mol_records)
    rr_base = np.zeros(n, dtype=np.float64)
    rr_new = np.zeros(n, dtype=np.float64)
    g1 = np.zeros(n, dtype=np.float64)
    h1 = np.zeros(n, dtype=np.float64)
    d210 = np.zeros(n, dtype=np.float64)
    is_weak = np.zeros(n, dtype=bool)
    r1_flipped = np.zeros(n, dtype=np.float64)

    for i, (rec, ord_idx) in enumerate(zip(mol_records, orders)):
        is_weak[i] = bool(rec["is_weak"])
        rb = int(rec["anchor_rank"])
        rr_base[i] = (1.0 / rb) if (1 <= rb <= 25) else 0.0
        labels = rec["labels"]
        top25 = ord_idx[:25]
        rf = 999
        for rk, idx in enumerate(top25, start=1):
            if 0 <= idx < len(labels) and labels[idx] == 1:
                rf = rk
                break
        rr_new[i] = (1.0 / rf) if (1 <= rf <= 25) else 0.0
        if rb > 1 and rf == 1:
            g1[i] = 1.0
        if rb == 1 and rf > 1:
            h1[i] = 1.0
        if len(top25) > 0 and top25[0] != 0:
            r1_flipped[i] = 1.0
        gb = (1.0 / rb) if (2 <= rb <= 10) else 0.0
        gf = (1.0 / rf) if (2 <= rf <= 10) else 0.0
        d210[i] = gf - gb

    # Missing state contributes 0 to rr_new, rr_base, g1, h1, d210!
    mrr_3s = float(np.sum(w_3state * rr_new))
    base_3s = float(np.sum(w_3state * rr_base))
    g1_v = float(np.sum(w_3state * g1))
    h1_v = float(np.sum(w_3state * h1))
    d210_v = float(np.sum(w_3state * d210))
    wm = is_weak
    nwm = ~is_weak
    w_delta = float(np.sum(w_3state[wm] * (rr_new[wm] - rr_base[wm])) / max(float(w_3state[wm].sum()), 1e-12)) if wm.any() else None
    nw_delta = float(np.sum(w_3state[nwm] * (rr_new[nwm] - rr_base[nwm])) / max(float(w_3state[nwm].sum()), 1e-12)) if nwm.any() else None
    return {
        "mrr25_3state": round(mrr_3s, 5),
        "delta_vs_base": round(mrr_3s - base_3s, 5),
        "r1_gain": round(g1_v, 5),
        "r1_harm": round(h1_v, 5),
        "r1_net": round(g1_v - h1_v, 5),
        "r1_flip_rate": round(float(np.sum(w_3state * r1_flipped) / max(float(w_3state.sum()), 1e-12)), 4),
        "r2_10_lift": round(d210_v, 5),
        "weak_delta": round(w_delta, 5) if w_delta is not None else None,
        "nonweak_delta": round(nw_delta, 5) if nw_delta is not None else None,
        "per_mol_rr": rr_new,
    }


def _add_strong_incumbent(df: pd.DataFrame, dreams_col: str) -> pd.DataFrame:
    """Multi-family incumbent using ONLY families already inside V66AG/S2-v2 (FRNet + DreaMS + phys_mass; ZERO FLARE/v5!)."""
    df = df.copy()
    inc = np.zeros(len(df), dtype=np.float64)
    pos = 0
    for _, g in df.groupby("molecule_id", sort=False):
        k = len(g)
        z_fr = robust_z_mol(g["fr_score"].to_numpy())
        z_dr = robust_z_mol(g[dreams_col].to_numpy())
        z_pm = robust_z_mol(g["phys_mass_prior_mean"].to_numpy())
        inc[pos : pos + k] = 0.45 * z_fr + 0.35 * z_dr + 0.20 * z_pm
        pos += k
    df["strong_incumbent"] = inc.astype(np.float32)
    return df


def main() -> None:
    t0 = time.time()
    print("=== Shadow-LB v2: 3-State Missingness + Multi-Family Incumbent Calibration ===", flush=True)

    # Load all 4 disjoint panels
    cb = pd.read_parquet(CB_DIR / "cohort_b_v4.parquet")
    cb = cb.merge(
        pd.read_parquet(FL1_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_score"]].drop_duplicates(["molecule_id", "smiles"]),
        on=["molecule_id", "smiles"], how="left",
    ).rename(columns={"flare_score": "rawpeak_flare"})
    cb = cb.merge(
        pd.read_parquet(FL2_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_v2_score"]].drop_duplicates(["molecule_id", "smiles"]),
        on=["molecule_id", "smiles"], how="left",
    ).rename(columns={"flare_v2_score": "rawpeak_flare_v2"})
    cb = cb.merge(
        pd.read_parquet(V5_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "dreams_v5_cos"]].drop_duplicates(["molecule_id", "smiles"]),
        on=["molecule_id", "smiles"], how="left",
    )
    cb_ppm = pd.to_numeric(cb["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    cb["phys_mass_prior_mean"] = np.exp(-0.5 * (cb_ppm / 5.0) ** 2).astype(np.float32)
    for fn, colname in [
        ("s1_v2_cohort_b_oof.parquet", "oof_s1v2"),
        ("s2_v2_cohort_b_oof.parquet", "oof_s2v2"),
        ("s3_v3_super0521_dreams_oof.parquet", "oof_s3v3"),
        ("s4_v3_pure_ms2_fortress_oof.parquet", "oof_s4v3"),
    ]:
        odf = pd.read_parquet(ROOT / "oof" / fn)[["molecule_id", "smiles", "oof_final"]].drop_duplicates(["molecule_id", "smiles"]).rename(columns={"oof_final": colname})
        cb = cb.merge(odf, on=["molecule_id", "smiles"], how="left")

    hi = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
    hi["rawpeak_flare_v2_120"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
    hi_ppm = pd.to_numeric(hi["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    hi["phys_mass_prior_mean"] = np.exp(-0.5 * (hi_ppm / 5.0) ** 2).astype(np.float32)
    hi["adduct_smarts_total_compat_z"] = 0.0
    hi = _add_strong_incumbent(hi, "base_oof_dreams34")

    t2 = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    t2_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
    t2["fr_score"] = t2_fr["fr_score"].to_numpy(dtype=np.float32)
    t2["phys_mass_prior_mean"] = t2_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)
    t2 = _load_oof_into(t2, FL1_DIR, "rawpeak_flare", "tof_scores")
    t2 = _load_oof_into(t2, FL2_DIR, "rawpeak_flare_v2", "tof_scores")
    t2 = _load_oof_into(t2, V5_DIR, "dreams_v5_cos", "tof_cos")
    t2 = _add_strong_incumbent(t2, "dreams_v34_cos")

    np15 = pd.read_parquet(CB_DIR / "cohort_np1500_v4.parquet")
    np_ppm = pd.to_numeric(np15["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    np15["phys_mass_prior_mean"] = np.exp(-0.5 * (np_ppm / 5.0) ** 2).astype(np.float32)
    np15 = _load_oof_into(np15, FL1_DIR, "rawpeak_flare", "np_scores")
    np15 = _load_oof_into(np15, FL2_DIR, "rawpeak_flare_v2", "np_scores")
    np15 = _load_oof_into(np15, V5_DIR, "dreams_v5_cos", "np_cos")
    np15 = _add_strong_incumbent(np15, "dreams_v3_cos")

    # Sort each panel by its strong multi-family incumbent
    cb_s, cb_recs, cb_mols = build_panel_records(
        cb, "baseline_rank",
        lambda g: (float(g["library_max"].max()) < 0.825) and bool(g["has_pos"].any()) and (not bool(g["has_neg"].any())),
    )
    hi_s, hi_recs, hi_mols = build_panel_records(
        hi, "strong_incumbent", lambda g: str(g["polarity_stratum"].iloc[0]) == "pos_only",
    )
    t2_s, t2_recs, t2_mols = build_panel_records(
        t2, "strong_incumbent", lambda g: str(g["polarity_stratum"].iloc[0]) == "pos_only",
    )
    np_s, np_recs, np_mols = build_panel_records(
        np15, "strong_incumbent", lambda g: bool(g["has_pos"].any()) and (not bool(g["has_neg"].any())),
    )

    w_cb, _, d_cb = compute_3state_weights(cb_mols)
    w_hi, _, d_hi = compute_3state_weights(hi_mols)
    w_t2, _, d_t2 = compute_3state_weights(t2_mols)
    w_np, _, d_np = compute_3state_weights(np_mols)
    print("3-State Diagnostics:")
    for nm, dg in [("P_CB", d_cb), ("P_HARD", d_hi), ("P_2K", d_t2), ("P_NP1500", d_np)]:
        print(f"  {nm:8s}: {dg}", flush=True)

    # Evaluate mechanism suite on P_HARD, P_2K, P_NP1500 (Strong Incumbent!)
    def run_panel_v2(df_s: pd.DataFrame, recs: list[dict], w3: np.ndarray, anchor_col: str, fl2_col: str, has_bio: bool) -> dict[str, Any]:
        df_l = df_s.copy()
        if fl2_col != "rawpeak_flare_v2":
            df_l["rawpeak_flare_v2"] = df_l[fl2_col]
        sa5 = _stage_a_scores(df_l, W5_CFG)
        sa6 = _stage_a_scores(df_l, W6_CFG)
        base_ord = [list(range(len(r["labels"]))) for r in recs]
        s12_ord = _s12_orders(df_l, anchor_col, "rawpeak_flare", "rawpeak_flare_v2", mode="s12_s2base_flare")
        s13_ord = _s12_orders(df_l, None, "rawpeak_flare", "rawpeak_flare_v2", mode="s13_pub0522_fr_flare", fr_col="fr_score")
        # S4v3 & S3v3: low base_weight 0.35 + DreaMS-v3/v4 (+ Bio for S3v3)
        s4_ord = _stage_b_blend(df_l, anchor_col, df_l["dreams_v4_cos"].to_numpy(dtype=np.float64), base_weight=0.35, fr_weight=0.15, bio_weight=0.0)
        s3_ord = _stage_b_blend(df_l, anchor_col, df_l["dreams_v4_cos"].to_numpy(dtype=np.float64), base_weight=0.35, fr_weight=0.15, bio_weight=(0.12 if has_bio else 0.0))
        s7_ord = _stage_b_blend(df_l, anchor_col, sa5, base_weight=0.42, fr_weight=0.10, bio_weight=0.0)
        s8_ord = _stage_b_blend(df_l, anchor_col, sa5, base_weight=0.42, fr_weight=0.10, bio_weight=(0.07 if has_bio else 0.0))
        s10_ord = _stage_b_blend(df_l, anchor_col, sa6, base_weight=0.42, fr_weight=0.10, bio_weight=0.0)
        s9_ord, _, _ = _s9_inject_and_tanh_orders(df_l, anchor_col, sa6)

        # Also test candidate NEW Wave-8 ideas right inside the calibrated harness!
        # Idea A: S12c (3-family FLARE-v1 + FLARE-v2 + DreaMS-v4 consensus in Ranks 2..10, alpha<=0.20, disp<=3)
        # Idea B: S12d (S12b with relaxed alpha<=0.25, disp<=3, STILL KEEP1!)
        s12_a25_d3: list[list[int]] = []
        for _, g in df_l.groupby("molecule_id", sort=False):
            k = len(g)
            cands = [f"C{j}" for j in range(k)]
            fl1 = pd.to_numeric(g["rawpeak_flare"], errors="coerce").to_numpy(dtype=np.float64)
            fl2 = pd.to_numeric(g["rawpeak_flare_v2"], errors="coerce").to_numpy(dtype=np.float64)
            bs = pd.to_numeric(g[anchor_col], errors="coerce").to_numpy(dtype=np.float64)
            lm_raw = float(g["library_max"].max()) if "library_max" in g.columns else 0.0
            lm = lm_raw if math.isfinite(lm_raw) else 0.0
            out_c, _ = reorder_molecule_safe_residual(cands, fl1, fl2, base_scores=bs, library_max=lm, processed=True, mode="s12_s2base_flare", guard_tau=0.825, max_disp=3)
            s12_a25_d3.append([int(x[1:]) for x in out_c])

        pols = {
            "Base0517": base_ord,
            "S12b": s12_ord,
            "S13b": s13_ord,
            "S4v3": s4_ord,
            "S3v3": s3_ord,
            "S7v5": s7_ord,
            "S8v5": s8_ord,
            "S10v6": s10_ord,
            "S9v6": s9_ord,
            "Cand_S12_disp3": s12_a25_d3,
        }
        return {nm: eval_3state(recs, ords, w3) for nm, ords in pols.items()}

    # P_CB exact replay under 3-state
    cb_sa5 = _stage_a_scores(cb_s, W5_CFG)
    cb_sa6 = _stage_a_scores(cb_s, W6_CFG)
    cb_base = [list(range(len(r["labels"]))) for r in cb_recs]
    cb_p20 = _sort_orders_from_col(cb_s, "public_0520_icegl_score", lock_r1=False)
    cb_p21 = _sort_orders_from_col(cb_s, "public_0521_icegl_score", lock_r1=False)
    cb_p22 = _sort_orders_from_col(cb_s, "public_0520_icegl_score", lock_r1=True)
    cb_p21_lk = _sort_orders_from_col(cb_s, "public_0521_icegl_score", lock_r1=True)
    cb_omer = [cb_base[i] if cb_recs[i]["is_weak"] else cb_p21[i] for i in range(len(cb_recs))]
    cb_kozy = [cb_base[i] if cb_recs[i]["is_weak"] else cb_p21_lk[i] for i in range(len(cb_recs))]
    cb_s1v2 = _sort_orders_from_col(cb_s, "oof_s1v2")
    cb_s2v2 = _sort_orders_from_col(cb_s, "oof_s2v2")
    cb_s3v3 = _sort_orders_from_col(cb_s, "oof_s3v3")
    cb_s4v3 = _sort_orders_from_col(cb_s, "oof_s4v3")
    cb_s7v5 = _stage_b_blend(cb_s, "base_score", cb_sa5, base_weight=0.42, fr_weight=0.10, bio_weight=0.0)
    cb_s8v5 = _stage_b_blend(cb_s, "base_score", cb_sa5, base_weight=0.42, fr_weight=0.10, bio_weight=0.07)
    cb_s10v6 = _stage_b_blend(cb_s, "base_score", cb_sa6, base_weight=0.42, fr_weight=0.10, bio_weight=0.0)
    cb_s9v6, _, _ = _s9_inject_and_tanh_orders(cb_s, "base_score", cb_sa6)
    cb_s12b = []
    for i, (_, g) in enumerate(cb_s.groupby("molecule_id", sort=False)):
        ord_s2 = cb_s2v2[i]
        gs = g.iloc[ord_s2].reset_index(drop=True)
        out_c, _ = reorder_molecule_safe_residual(
            [f"C{j}" for j in ord_s2],
            gs["rawpeak_flare"].to_numpy(dtype=np.float64),
            gs["rawpeak_flare_v2"].to_numpy(dtype=np.float64),
            base_scores=gs["oof_s2v2"].to_numpy(dtype=np.float64),
            library_max=float(gs["library_max"].max()),
            processed=bool(gs["processed"].any()),
            mode="s12_s2base_flare",
        )
        cb_s12b.append([int(x[1:]) for x in out_c])
    cb_s13b = []
    for i, (_, g) in enumerate(cb_s.groupby("molecule_id", sort=False)):
        ord_p22 = cb_p22[i]
        gs = g.iloc[ord_p22].reset_index(drop=True)
        out_c, _ = reorder_molecule_safe_residual(
            [f"C{j}" for j in ord_p22],
            gs["rawpeak_flare"].to_numpy(dtype=np.float64),
            gs["rawpeak_flare_v2"].to_numpy(dtype=np.float64),
            fr_scores=gs["fr_score"].to_numpy(dtype=np.float64),
            base_scores=None,
            library_max=float(gs["library_max"].max()),
            processed=bool(gs["processed"].any()),
            mode="s13_pub0522_fr_flare",
        )
        cb_s13b.append([int(x[1:]) for x in out_c])

    cb_v2 = {
        nm: eval_3state(cb_recs, ords, w_cb)
        for nm, ords in {
            "Base0517": cb_base, "Pub0520": cb_p20, "Pub0521": cb_p21, "Pub0522": cb_p22,
            "Omer0524": cb_omer, "Kozy0522": cb_kozy, "S1v2": cb_s1v2, "S2v2": cb_s2v2,
            "S3v3": cb_s3v3, "S4v3": cb_s4v3, "S7v5": cb_s7v5, "S8v5": cb_s8v5,
            "S10v6": cb_s10v6, "S9v6": cb_s9v6, "S12b": cb_s12b, "S13b": cb_s13b,
        }.items()
    }
    hi_v2 = run_panel_v2(hi_s, hi_recs, w_hi, "strong_incumbent", "rawpeak_flare_v2_120", has_bio=False)
    t2_v2 = run_panel_v2(t2_s, t2_recs, w_t2, "strong_incumbent", "rawpeak_flare_v2", has_bio=False)
    np_v2 = run_panel_v2(np_s, np_recs, w_np, "strong_incumbent", "rawpeak_flare_v2", has_bio=True)

    # Report per-panel & 3-panel (P_HARD + P_2K + P_NP1500, ESS >> 100!) & 4-panel concordance
    tier1_edges = [
        ("S12b", "S4v3"), ("S12b", "S3v3"), ("S12b", "S10v6"), ("S12b", "S7v5"), ("S12b", "S8v5"), ("S12b", "S9v6"),
        ("S2v2", "S4v3"), ("S2v2", "S3v3"), ("S2v2", "S10v6"), ("S2v2", "S7v5"), ("S2v2", "S8v5"), ("S2v2", "S9v6"),
        ("Omer0524", "S4v3"), ("Omer0524", "S3v3"), ("Omer0524", "S10v6"), ("Omer0524", "S7v5"), ("Omer0524", "S8v5"), ("Omer0524", "S9v6"),
        ("Base0517", "S3v3"), ("Base0517", "S10v6"), ("Base0517", "S7v5"), ("Base0517", "S8v5"), ("Base0517", "S9v6"),
        ("S4v3", "S3v3"), ("S3v3", "S10v6"), ("S10v6", "S7v5"), ("S7v5", "S8v5"), ("S8v5", "S9v6"),
    ]

    def _audit(panel: dict[str, Any], label: str) -> dict[str, Any]:
        sc = {k: v["mrr25_3state"] for k, v in panel.items() if k in LB_LEDGER}
        keys = sorted(sc.keys(), key=lambda k: LB_LEDGER[k], reverse=True)
        tau, _ = kendalltau([LB_LEDGER[k] for k in keys], [sc[k] for k in keys])
        rho, _ = spearmanr([LB_LEDGER[k] for k in keys], [sc[k] for k in keys])
        c1 = _concordance(sc, tier1_edges)
        print(f"\n=== {label} | tau={tau:+.4f} | rho={rho:+.4f} | T1={c1['n_pass']}/{c1['n_edges']} ({c1['concordance']:.3f}) ===")
        for k in keys:
            v = panel[k]
            print(f"  {k:12s} | LB={LB_LEDGER[k]:.3f} | 3S_MRR={v['mrr25_3state']:.5f} ({v['delta_vs_base']:+.5f}) | R1_g={v['r1_gain']:.4f} h={v['r1_harm']:.4f} net={v['r1_net']:+.4f} | R2_10={v['r2_10_lift']:+.5f}")
        if "Cand_S12_disp3" in panel:
            v = panel["Cand_S12_disp3"]
            print(f"  {'Cand_disp3':12s} | LB=  ?   | 3S_MRR={v['mrr25_3state']:.5f} ({v['delta_vs_base']:+.5f}) | R1_g={v['r1_gain']:.4f} h={v['r1_harm']:.4f} net={v['r1_net']:+.4f} | R2_10={v['r2_10_lift']:+.5f}")
        return {"label": label, "tau_b": round(float(tau), 4), "rho": round(float(rho), 4), "tier1": c1, "scores": {k: {kk: vv for kk, vv in panel[k].items() if kk != "per_mol_rr"} for k in panel}}

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "diagnostics": {"P_CB": d_cb, "P_HARD": d_hi, "P_2K": d_t2, "P_NP1500": d_np},
        "P_CB_3state": _audit(cb_v2, "P_CB_3state (Real V66AG Base)"),
        "P_HARD_3state": _audit(hi_v2, "P_HARD_3state (Strong Multi-Fam Incumbent)"),
        "P_2K_3state": _audit(t2_v2, "P_2K_3state (Strong Multi-Fam Incumbent)"),
        "P_NP1500_3state": _audit(np_v2, "P_NP1500_3state (Strong Multi-Fam Incumbent)"),
    }
    (OUT_DIR / "shadow_lb_calibration_v2.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"\nSaved -> {OUT_DIR / 'shadow_lb_calibration_v2.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
