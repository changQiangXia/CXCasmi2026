#!/usr/bin/env python3
"""Offline CPU Experiment for Codex Bet 2 & 3 (Zero GPU interference):
  1. Per-query Rank Normalization (`czii` rank matching) vs z-score fusion on P_HARD & P_2K.
  2. Negative-mode specialist (excluding blind ICE+GL on neg_only).
  3. Cross-fitted, source-blind Selective Rank-1 Challenger (`base_margin` + pure-MS2 orthogonal consensus)
     evaluated across P_2K (5-fold OOF), P_HARD (5-fold OOF), and real S2-v2 P_CB (zero-shot transfer!).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import rankdata

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
from scripts.eval_shadow_lb_calibration import _load_oof_into
from src.wave7_safe_residual import reorder_molecule_safe_residual

HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
TOF_DIR = ROOT / "experiments/clean-eval-v3"
FL1_DIR = ROOT / "experiments/rawpeak-flare"
FL2_DIR = ROOT / "experiments/rawpeak-flare-v2-large"
BENCH_DIR = ROOT / "experiments/pretrained-wheels-bench"


def z_arr(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if int(m.sum()) < 2:
        return out
    s = float(np.std(a[m]))
    if s < 1e-6:
        return out
    out[m] = np.clip((a[m] - float(np.mean(a[m]))) / s, -3.0, 3.0)
    return out


def pct_rank_arr(v) -> np.ndarray:
    """Calibration-invariant per-query percentile rank in [-1, +1] (0 for missing)."""
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    n = int(m.sum())
    if n < 2:
        return out
    r = rankdata(a[m], method="average")  # 1..n (higher is better)
    out[m] = 2.0 * (r - 1.0) / float(n - 1) - 1.0
    return out


def inv_rank_arr(v, k: float = 2.0) -> np.ndarray:
    """Reciprocal-rank score `1 / (k + desc_rank)` standardized per query."""
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    n = int(m.sum())
    if n < 2:
        return out
    desc_r = (n + 1.0) - rankdata(a[m], method="average")  # 1 = best
    rr = 1.0 / (k + desc_r)
    s = float(np.std(rr))
    out[m] = (rr - float(np.mean(rr))) / max(s, 1e-6)
    return out


def eval_mrr(df: pd.DataFrame, score_fn, name: str, ref_rr: np.ndarray | None = None) -> np.ndarray:
    rrs = []
    by_pol: dict[str, list[float]] = {}
    for _, g in df.groupby("molecule_id", sort=False):
        sc = score_fn(g)
        ord_i = np.argsort(-sc, kind="mergesort")
        pos = np.where(g["label"].to_numpy()[ord_i] == 1)[0]
        rr = 1.0 / (pos[0] + 1) if len(pos) else 0.0
        rrs.append(rr)
        by_pol.setdefault(str(g["polarity_stratum"].iloc[0]), []).append(rr)
    arr = np.asarray(rrs, dtype=np.float64)
    if ref_rr is None:
        ref_rr = arr
    rng = np.random.default_rng(2026)
    bs = rng.choice(arr - ref_rr, size=(4000, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    pol_s = " | ".join(f"{k}:{np.mean(v):.4f}" for k, v in sorted(by_pol.items()))
    print(
        f"  {name:38s} | MRR={arr.mean():.5f} (d={arr.mean()-ref_rr.mean():+.5f}, "
        f"CI=[{lo:+.5f},{hi:+.5f}], p={(bs>0).mean():.3f}) | R1={(arr==1.0).mean():.4f} | {pol_s}"
    )
    return arr


def main() -> None:
    # 1. Load P_HARD (N=500)
    hi = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
    hi["fl2"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
    ig = pd.read_parquet(BENCH_DIR / "phard_icegl_preds.parquet")
    fi = pd.read_parquet(BENCH_DIR / "phard_fiora_preds.parquet")
    hi["ice"] = ig["ice"].to_numpy(dtype=np.float32)
    hi["gl"] = ig["gl"].to_numpy(dtype=np.float32)
    hi["fiora"] = fi["fiora"].to_numpy(dtype=np.float32)

    print("=== 1. P_HARD (N=500): Z-Score vs Rank-Matching vs InvRank + Negative-Mode Specialist ===")
    rr_z = eval_mrr(
        hi,
        lambda g: 0.20*z_arr(g["fr_score"]) + 0.14*z_arr(g["base_oof_dreams34"]) + 0.08*z_arr(-g["cand_abs_ppm_cal"])
        + 0.12*z_arr(g["gl"]) + 0.04*z_arr(g["ice"]) + 0.12*z_arr(g["rawpeak_flare"]) + 0.12*z_arr(g["fl2"]) + 0.18*z_arr(g["fiora"]),
        "Z-Score 5-Family (Current S15)",
    )
    eval_mrr(
        hi,
        lambda g: 0.20*pct_rank_arr(g["fr_score"]) + 0.14*pct_rank_arr(g["base_oof_dreams34"]) + 0.08*pct_rank_arr(-g["cand_abs_ppm_cal"])
        + 0.12*pct_rank_arr(g["gl"]) + 0.04*pct_rank_arr(g["ice"]) + 0.12*pct_rank_arr(g["rawpeak_flare"]) + 0.12*pct_rank_arr(g["fl2"]) + 0.18*pct_rank_arr(g["fiora"]),
        "Pct-Rank 5-Family (czii)",
        rr_z,
    )
    eval_mrr(
        hi,
        lambda g: 0.20*inv_rank_arr(g["fr_score"]) + 0.14*inv_rank_arr(g["base_oof_dreams34"]) + 0.08*inv_rank_arr(-g["cand_abs_ppm_cal"])
        + 0.12*inv_rank_arr(g["gl"]) + 0.04*inv_rank_arr(g["ice"]) + 0.12*inv_rank_arr(g["rawpeak_flare"]) + 0.12*inv_rank_arr(g["fl2"]) + 0.18*inv_rank_arr(g["fiora"]),
        "Inv-Rank(k=2) 5-Family",
        rr_z,
    )
    def hybrid_z_rr_negspec(g):
        has_ig = np.isfinite(g["gl"].to_numpy()).any()
        if has_ig:
            f_z = (0.20*z_arr(g["fr_score"]) + 0.14*z_arr(g["base_oof_dreams34"]) + 0.08*z_arr(-g["cand_abs_ppm_cal"])
                   + 0.12*z_arr(g["gl"]) + 0.04*z_arr(g["ice"]) + 0.12*z_arr(g["rawpeak_flare"]) + 0.12*z_arr(g["fl2"]) + 0.18*z_arr(g["fiora"]))
            f_r = (0.20*inv_rank_arr(g["fr_score"]) + 0.14*inv_rank_arr(g["base_oof_dreams34"]) + 0.08*inv_rank_arr(-g["cand_abs_ppm_cal"])
                   + 0.12*inv_rank_arr(g["gl"]) + 0.04*inv_rank_arr(g["ice"]) + 0.12*inv_rank_arr(g["rawpeak_flare"]) + 0.12*inv_rank_arr(g["fl2"]) + 0.18*inv_rank_arr(g["fiora"]))
        else:
            # Negative-mode specialist: ICE+GL strictly excluded; redistribute 0.16 weight to FIORA + FLARE-v1/v2!
            f_z = (0.22*z_arr(g["fr_score"]) + 0.14*z_arr(g["base_oof_dreams34"]) + 0.08*z_arr(-g["cand_abs_ppm_cal"])
                   + 0.15*z_arr(g["rawpeak_flare"]) + 0.15*z_arr(g["fl2"]) + 0.26*z_arr(g["fiora"]))
            f_r = (0.22*inv_rank_arr(g["fr_score"]) + 0.14*inv_rank_arr(g["base_oof_dreams34"]) + 0.08*inv_rank_arr(-g["cand_abs_ppm_cal"])
                   + 0.15*inv_rank_arr(g["rawpeak_flare"]) + 0.15*inv_rank_arr(g["fl2"]) + 0.26*inv_rank_arr(g["fiora"]))
        return 0.5 * f_z + 0.5 * f_r
    eval_mrr(hi, hybrid_z_rr_negspec, "Hybrid(Z+InvRank) + NegSpecialist", rr_z)

    # 2. Load P_2K (N=2000) and evaluate Z vs Rank vs Hybrid + Selective Challenger Gate sweep (Ranks 2..10!)
    t2 = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    t2_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
    t2["fr_score"] = t2_fr["fr_score"].to_numpy(dtype=np.float32)
    t2["phys"] = t2_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)
    t2 = _load_oof_into(t2, FL1_DIR, "rawpeak_flare", "tof_scores")
    t2 = _load_oof_into(t2, FL2_DIR, "rawpeak_flare_v2", "tof_scores")
    t2["fiora"] = pd.read_parquet(BENCH_DIR / "p2k_fiora_preds.parquet")["fiora"].to_numpy(dtype=np.float32)

    print("\n=== 2. P_2K (N=2000): Z-Score vs Rank-Matching vs InvRank + Hybrid ===")
    rr2_z = eval_mrr(
        t2,
        lambda g: 0.24*z_arr(g["fr_score"]) + 0.16*z_arr(g["dreams_v34_cos"]) + 0.12*z_arr(g["phys"])
        + 0.15*z_arr(g["rawpeak_flare"]) + 0.15*z_arr(g["rawpeak_flare_v2"]) + 0.18*z_arr(g["fiora"]),
        "Z-Score 5-Family (Current S15)",
    )
    eval_mrr(
        t2,
        lambda g: 0.24*pct_rank_arr(g["fr_score"]) + 0.16*pct_rank_arr(g["dreams_v34_cos"]) + 0.12*pct_rank_arr(g["phys"])
        + 0.15*pct_rank_arr(g["rawpeak_flare"]) + 0.15*pct_rank_arr(g["rawpeak_flare_v2"]) + 0.18*pct_rank_arr(g["fiora"]),
        "Pct-Rank 5-Family (czii)",
        rr2_z,
    )
    eval_mrr(
        t2,
        lambda g: 0.24*inv_rank_arr(g["fr_score"]) + 0.16*inv_rank_arr(g["dreams_v34_cos"]) + 0.12*inv_rank_arr(g["phys"])
        + 0.15*inv_rank_arr(g["rawpeak_flare"]) + 0.15*inv_rank_arr(g["rawpeak_flare_v2"]) + 0.18*inv_rank_arr(g["fiora"]),
        "Inv-Rank(k=2) 5-Family",
        rr2_z,
    )
    eval_mrr(
        t2,
        lambda g: 0.5*(0.24*z_arr(g["fr_score"]) + 0.16*z_arr(g["dreams_v34_cos"]) + 0.12*z_arr(g["phys"])
                       + 0.15*z_arr(g["rawpeak_flare"]) + 0.15*z_arr(g["rawpeak_flare_v2"]) + 0.18*z_arr(g["fiora"]))
        + 0.5*(0.24*inv_rank_arr(g["fr_score"]) + 0.16*inv_rank_arr(g["dreams_v34_cos"]) + 0.12*inv_rank_arr(g["phys"])
               + 0.15*inv_rank_arr(g["rawpeak_flare"]) + 0.15*inv_rank_arr(g["rawpeak_flare_v2"]) + 0.18*inv_rank_arr(g["fiora"])),
        "Hybrid(Z+InvRank) 5-Family",
        rr2_z,
    )

    # 3. Test Selective Rank-1 Challenger across Ranks 2..10 (beyond Y2 rk<=3!) on P_2K, P_HARD, and real S2-v2 P_CB!
    print("\n=== 3. Selective 3-Way Consensus Rank-1 Challenger: Beyond rk<=3 (Ranks 2..10 & Rank-Matched Gate) ===")
    cb = pd.read_parquet(ROOT / "experiments/clean-eval-v2/cohort_b_v4.parquet")
    fl1_cb = pd.read_parquet(FL1_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_score"]].drop_duplicates(["molecule_id", "smiles"])
    fl2_cb = pd.read_parquet(FL2_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_v2_score"]].drop_duplicates(["molecule_id", "smiles"])
    fi_cb = pd.read_parquet(BENCH_DIR / "pcb_fiora_preds.parquet")[["molecule_id", "smiles", "fiora"]].drop_duplicates(["molecule_id", "smiles"])
    cb = cb.merge(fl1_cb, on=["molecule_id", "smiles"], how="left").merge(fl2_cb, on=["molecule_id", "smiles"], how="left").merge(fi_cb, on=["molecule_id", "smiles"], how="left")

    def prep_records(panel_name: str):
        recs = []
        if panel_name == "P_2K":
            for mid, g in t2.groupby("molecule_id", sort=False):
                g = g.copy()
                g["_base"] = 0.45*z_arr(g["fr_score"]) + 0.35*z_arr(g["dreams_v34_cos"]) + 0.20*z_arr(g["phys"])
                g = g.sort_values("_base", ascending=False, kind="mergesort").reset_index(drop=True)
                recs.append((str(mid), g["smiles"].tolist(), g["label"].to_numpy(int), g["formula"].astype(str).tolist(),
                             g["rawpeak_flare"].to_numpy(float), g["rawpeak_flare_v2"].to_numpy(float), g["fiora"].to_numpy(float),
                             g["_base"].to_numpy(float), 0.5, True, str(g["polarity_stratum"].iloc[0])))
        elif panel_name == "P_HARD":
            for mid, g in hi.groupby("molecule_id", sort=False):
                g = g.copy()
                g["_base"] = (0.35*z_arr(g["fr_score"]) + 0.25*z_arr(g["base_oof_dreams34"]) + 0.15*z_arr(-g["cand_abs_ppm_cal"])
                              + 0.18*z_arr(g["gl"]) + 0.07*z_arr(g["ice"]))
                g = g.sort_values("_base", ascending=False, kind="mergesort").reset_index(drop=True)
                recs.append((str(mid), g["smiles"].tolist(), g["label"].to_numpy(int), g["formula"].astype(str).tolist(),
                             g["rawpeak_flare"].to_numpy(float), g["fl2"].to_numpy(float), g["fiora"].to_numpy(float),
                             g["_base"].to_numpy(float), 0.5, True, str(g["polarity_stratum"].iloc[0])))
        elif panel_name == "P_CB":
            def _fm(s):
                m = Chem.MolFromSmiles(s)
                return rdMolDescriptors.CalcMolFormula(m) if m else ""
            for mid, g in cb.groupby("molecule_id", sort=False):
                g = g.sort_values("baseline_rank", ascending=True, kind="mergesort").reset_index(drop=True)
                smis = g["smiles"].astype(str).tolist()
                q_lib = float(g["library_max"].max()) if np.isfinite(g["library_max"]).any() else 0.0
                q_proc = bool(g["processed"].any())
                pol = "pos_or_dual" if np.isfinite(g["gl"].to_numpy()).any() else "neg_only"
                recs.append((str(mid), smis, g["label"].to_numpy(int), [_fm(s) for s in smis],
                             g["flare_score"].to_numpy(float), g["flare_v2_score"].to_numpy(float), g["fiora"].to_numpy(float),
                             g["base_score"].to_numpy(float), q_lib, q_proc, pol))
        return recs

    for pname in ("P_2K", "P_HARD", "P_CB"):
        recs = prep_records(pname)
        print(f"\n--- {pname} (N={len(recs)}) ---")
        base_rr = np.array([next((1.0/rk for rk, y in enumerate(r[2][:25], 1) if y == 1), 0.0) for r in recs])
        for label, max_rk, t_fl, t_fi, req_global_top1, neg_relax in [
            ("S15 Current Y2 (rk<=3, t=0.30)", 3, 0.30, 0.30, False, False),
            ("Y2-Wide (rk<=6, t=0.50, global#1)", 6, 0.50, 0.50, True, False),
            ("Y2-Wide (rk<=10, t=0.60, global#1)", 10, 0.60, 0.60, True, False),
            ("Y2-Tiered (rk<=3 t=.30 | rk4-10 t=.75 #1)", 10, 0.30, 0.30, True, True),
        ]:
            rrs = []
            wins = harms = fired = 0
            for mid, smis, lbl, fms, fl1, fl2, fio, bs, q_lib, q_proc, pol in recs:
                n = len(smis)
                if (not q_proc) or n <= 2 or q_lib >= 0.825:
                    rrs.append(next((1.0/rk for rk, y in enumerate(lbl[:25], 1) if y == 1), 0.0))
                    continue
                nw = min(25, n)
                out_idx = list(range(n))
                did = False
                if np.isfinite(fio[0]) and np.isfinite(fl1[0]) and np.isfinite(fl2[0]):
                    zf1, zf2, zfi = z_arr(fl1[:nw]), z_arr(fl2[:nw]), z_arr(fio[:nw])
                    zf = 0.5 * zf1 + 0.5 * zf2
                    k = min(max_rk, nw)
                    top_fl_all = int(np.argmax(zf[:nw]))
                    top_fi_all = int(np.argmax(np.where(np.isfinite(fio[:nw]), zfi[:nw], -99.0)))
                    top_fl_sub = int(np.argmax(zf[1:k])) + 1
                    top_fi_sub = int(np.argmax(np.where(np.isfinite(fio[1:k]), zfi[1:k], -99.0))) + 1
                    qual = []
                    for idx in range(1, k):
                        if not (np.isfinite(fio[idx]) and np.isfinite(fl1[idx]) and np.isfinite(fl2[idx])):
                            continue
                        if fms[idx] != fms[0]:
                            continue
                        if neg_relax:
                            # Tiered: rk<=3 uses 0.30 (exact S15), rk 4..10 requires >=0.75 AND global #1 across ALL 25 in BOTH FLARE & FIORA!
                            if idx < 3:
                                ok = (zf1[idx]-zf1[0] >= 0.30) and (zf2[idx]-zf2[0] >= 0.30) and (zfi[idx]-zfi[0] >= 0.30) and (idx == top_fl_sub == top_fi_sub)
                            else:
                                ok = (zf1[idx]-zf1[0] >= 0.75) and (zf2[idx]-zf2[0] >= 0.75) and (zfi[idx]-zfi[0] >= 0.75) and (idx == top_fl_all == top_fi_all)
                        else:
                            ok = (zf1[idx]-zf1[0] >= t_fl) and (zf2[idx]-zf2[0] >= t_fl) and (zfi[idx]-zfi[0] >= t_fi)
                            if req_global_top1:
                                ok = ok and (idx == top_fl_all == top_fi_all)
                            else:
                                ok = ok and (idx == top_fl_sub == top_fi_sub)
                        if ok:
                            qual.append((float(zf[idx] + zfi[idx]), idx))
                    if qual:
                        bi = max(qual)[1]
                        out_idx = [bi] + [x for x in out_idx if x != bi]
                        did = True
                if did:
                    fired += 1
                    if lbl[out_idx[0]] > lbl[0]: wins += 1
                    elif lbl[out_idx[0]] < lbl[0]: harms += 1
                rrs.append(next((1.0/rk for rk, i_c in enumerate(out_idx[:25], 1) if lbl[i_c] == 1), 0.0))
            arr = np.asarray(rrs)
            prec = wins / max(1, wins + harms)
            print(f"  {label:42s} | dMRR={arr.mean()-base_rr.mean():+.5f} | fired={fired:3d} (+{wins:2d}/-{harms:2d}, prec={prec:.1%})")


if __name__ == "__main__":
    main()
