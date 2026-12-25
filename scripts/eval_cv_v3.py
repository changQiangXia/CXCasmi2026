#!/usr/bin/env python3
"""Compact, Fast (<2 min), Non-Gameable 5-Gate Evaluator (`CV-v3`).

Codex + Claude Agreed Specification (`documents/casmi26-codex-next-candidate-incubation-design-20261206.md`):
  - ZERO MaxEnt reweighting; ZERO single composite scalar; ZERO TruthPop0-only signoffs!
  - Fixed Disjoint Panels:
      1. `cb`            (`P_CB / RealPop`, 120 mols, 3,000 rows, real V66AG/S12b base) -> HARD VETO
      2. `hard`          (`P_HARD`, 500 mols, 12,500 rows, strong multi-family incumbent) -> Primary R2-10
      3. `tof2k`         (`P_2K`, 2,000 mols, 48,289 rows, strong multi-family incumbent) -> Secondary R2-10
      4. `np1500`        (`P_NP1500`, 1,500 mols, 29,735 rows, strong multi-family incumbent) -> Guard
      5. `hard_highpeak` (`HardIso-HighPeak`, derived from `hard`: `max_peaks >= 150` & `max_decoy_tanimoto in [0.60, 0.85]`, 269 mols)
  - Exact 5-Gate Veto Vector:
      G1: R1FlipRaw, R1ChangedFinal (must be 0), R1Harm (must be 0)
      G2: RealPop unweighted MRR25 delta + 95% scaffold-clustered paired bootstrap CI (point>=0, CI_low>=-0.002)
          PureMS2 unweighted MRR25 delta + 95% CI (point>=0, CI_low>=-0.002)
      G3: Unweighted R2_10_Lift on `hard` and `tof2k` (both >0 and >=4/5 folds positive) + `np1500` guard (>=-0.003)
          HardIso-HighPeak delta >= 0 and R1Harm == 0
      G4: Forced zero-weight (`w=0` / `arm=False`) bit-exact SHA-256 parity check (reported externally or via --noop-sha)
      G5: Projected 400-molecule runtime <= 10.0 min (target <= 5.0 min)
  - True Bemis-Murcko scaffold clustering on `label==1` SMILES (empty scaffold falls back to canonical SMILES).
  - 10,000 paired scaffold-cluster bootstrap resamples within folds, fixed seed `20261206`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_shadow_lb_calibration import (  # noqa: E402
    CB_DIR,
    FL1_DIR,
    FL2_DIR,
    HARD_DIR,
    TOF_DIR,
    V5_DIR,
    W5_CFG,
    W6_CFG,
    _load_oof_into,
    _s9_inject_and_tanh_orders,
    _s12_orders,
    _sort_orders_from_col,
    _stage_a_scores,
    _stage_b_blend,
    robust_z_mol,
)
from src.wave7_safe_residual import reorder_molecule_safe_residual  # noqa: E402

BOOT_SEED = 20261206
N_BOOT = 10000
SCAFFOLD_CACHE = ROOT / "experiments/cv-v3/scaffold_cache.json"


def _canon_scaffold(smi: str) -> str:
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return f"RAW:{smi}"
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if scaf:
            return scaf
        return f"ACYC:{Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)}"
    except Exception:
        return f"RAW:{smi}"


def _load_scaffold_map(smis: list[str]) -> dict[str, str]:
    SCAFFOLD_CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, str] = {}
    if SCAFFOLD_CACHE.is_file():
        try:
            cache = json.loads(SCAFFOLD_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}
    missing = [s for s in set(smis) if s not in cache]
    if missing:
        for s in missing:
            cache[s] = _canon_scaffold(s)
        SCAFFOLD_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return cache


def _add_strong_incumbent(df: pd.DataFrame, dreams_col: str) -> pd.DataFrame:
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


def load_base_panels() -> dict[str, pd.DataFrame]:
    """Load the 4 canonical disjoint panels + derive HardIso-HighPeak (269 mols)."""
    # 1. P_CB / RealPop (120 mols)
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
    cb = cb.sort_values(["molecule_id", "baseline_rank"], kind="mergesort").reset_index(drop=True)

    # 2. P_HARD (500 mols)
    hi = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
    hi["rawpeak_flare_v2_120"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
    hi_ppm = pd.to_numeric(hi["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    hi["phys_mass_prior_mean"] = np.exp(-0.5 * (hi_ppm / 5.0) ** 2).astype(np.float32)
    hi["adduct_smarts_total_compat_z"] = 0.0
    hi = _add_strong_incumbent(hi, "base_oof_dreams34")
    hi = hi.sort_values(["molecule_id", "strong_incumbent"], ascending=[True, False], kind="mergesort").reset_index(drop=True)
    hi["baseline_rank"] = hi.groupby("molecule_id").cumcount() + 1

    # 3. P_2K (2,000 mols)
    t2 = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    t2_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
    t2["fr_score"] = t2_fr["fr_score"].to_numpy(dtype=np.float32)
    t2["phys_mass_prior_mean"] = t2_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)
    t2 = _load_oof_into(t2, FL1_DIR, "rawpeak_flare", "tof_scores")
    t2 = _load_oof_into(t2, FL2_DIR, "rawpeak_flare_v2", "tof_scores")
    t2 = _load_oof_into(t2, V5_DIR, "dreams_v5_cos", "tof_cos")
    t2 = _add_strong_incumbent(t2, "dreams_v34_cos")
    t2 = t2.sort_values(["molecule_id", "strong_incumbent"], ascending=[True, False], kind="mergesort").reset_index(drop=True)
    t2["baseline_rank"] = t2.groupby("molecule_id").cumcount() + 1

    # 4. P_NP1500 (1,500 mols)
    np15 = pd.read_parquet(CB_DIR / "cohort_np1500_v4.parquet")
    np_ppm = pd.to_numeric(np15["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    np15["phys_mass_prior_mean"] = np.exp(-0.5 * (np_ppm / 5.0) ** 2).astype(np.float32)
    np15 = _load_oof_into(np15, FL1_DIR, "rawpeak_flare", "np_scores")
    np15 = _load_oof_into(np15, FL2_DIR, "rawpeak_flare_v2", "np_scores")
    np15 = _load_oof_into(np15, V5_DIR, "dreams_v5_cos", "np_cos")
    np15 = _add_strong_incumbent(np15, "dreams_v3_cos")
    np15 = np15.sort_values(["molecule_id", "strong_incumbent"], ascending=[True, False], kind="mergesort").reset_index(drop=True)
    np15["baseline_rank"] = np15.groupby("molecule_id").cumcount() + 1

    # 5. HardIso-HighPeak (269 mols derived strictly from P_HARD)
    m_tan = hi[hi["label"] == 0].groupby("molecule_id")["tanimoto_to_true"].max()
    m_pk = hi.groupby("molecule_id")["max_peaks"].max()
    hp_mids = set(m_tan.index[(m_pk.reindex(m_tan.index) >= 150) & m_tan.between(0.60, 0.85, inclusive="both")])
    hp = hi[hi["molecule_id"].isin(hp_mids)].reset_index(drop=True)
    assert hp["molecule_id"].nunique() == 269, f"Expected 269 HardIso-HighPeak mols, got {hp['molecule_id'].nunique()}"

    return {"cb": cb, "hard": hi, "tof2k": t2, "np1500": np15, "hard_highpeak": hp}


def compute_s12b_parent_orders(panel_name: str, df: pd.DataFrame) -> list[list[int]]:
    """Compute exact S12b parent ordering on each panel."""
    if panel_name == "cb":
        # S12b on P_CB = S2-v2 order -> Wave-7 Safe Residual (KEEP1, TailLock 11..25, disp<=2)
        ord_s2 = _sort_orders_from_col(df, "oof_s2v2")
        out: list[list[int]] = []
        for i, (_, g) in enumerate(df.groupby("molecule_id", sort=False)):
            o2 = ord_s2[i]
            gs = g.iloc[o2].reset_index(drop=True)
            out_c, _ = reorder_molecule_safe_residual(
                [f"C{j}" for j in o2],
                gs["rawpeak_flare"].to_numpy(dtype=np.float64),
                gs["rawpeak_flare_v2"].to_numpy(dtype=np.float64),
                base_scores=gs["oof_s2v2"].to_numpy(dtype=np.float64),
                library_max=float(gs["library_max"].max()),
                processed=bool(gs["processed"].any()),
                mode="s12_s2base_flare",
            )
            out.append([int(x[1:]) for x in out_c])
        return out
    fl2_col = "rawpeak_flare_v2_120" if "rawpeak_flare_v2_120" in df.columns else "rawpeak_flare_v2"
    return _s12_orders(df, "strong_incumbent", "rawpeak_flare", fl2_col, mode="s12_s2base_flare")


def _extract_panel_meta(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Validate strict CV-v3 schema invariants and extract per-molecule arrays + true Bemis-Murcko scaffolds."""
    true_smis = df.loc[df["label"] == 1, "smiles"].astype(str).tolist()
    scaf_map = _load_scaffold_map(true_smis)
    recs: list[dict[str, Any]] = []
    for mid, g in df.groupby("molecule_id", sort=False):
        labels = g["label"].to_numpy(dtype=np.int64)
        n_pos = int((labels == 1).sum())
        assert n_pos <= 1, f"{mid}: expected <=1 label=1, got {n_pos}"
        fold = int(g["fold"].iloc[0])
        assert 0 <= fold <= 4, f"{mid}: fold {fold} out of [0,4]"
        mkeys = g["metric_key"].astype(str).tolist()
        assert len(mkeys) == len(set(mkeys)), f"{mid}: duplicate metric_key inside molecule!"
        if n_pos == 1:
            t_idx = int(np.where(labels == 1)[0][0])
            scaf = scaf_map[str(g["smiles"].iloc[t_idx])]
        else:
            t_idx = -1
            scaf = f"MISS:{g['true_key'].iloc[0]}" if "true_key" in g.columns else f"MISS:{mid}"
        recs.append(dict(
            molecule_id=str(mid),
            fold=fold,
            scaffold=scaf,
            labels=labels,
            metric_keys=mkeys,
            true_idx=t_idx,
        ))
    return recs


def scaffold_paired_bootstrap(
    deltas: np.ndarray,
    folds: np.ndarray,
    scaffolds: list[str],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict[str, Any]:
    """Stratified-by-fold, Bemis-Murcko scaffold-cluster paired bootstrap."""
    rng = np.random.default_rng(seed)
    n_tot = len(deltas)
    assert n_tot > 0
    boot_sum = np.zeros(n_boot, dtype=np.float64)
    fold_means: dict[str, float] = {}
    pos_folds = 0
    uniq_folds = sorted(int(f) for f in set(folds.tolist()))

    for f in uniq_folds:
        f_idx = np.where(folds == f)[0]
        fold_means[str(f)] = round(float(deltas[f_idx].mean()), 6)
        if float(deltas[f_idx].mean()) > 0.0:
            pos_folds += 1
        # Group molecule indices in this fold by scaffold cluster
        cl_map: dict[str, list[int]] = {}
        for idx in f_idx:
            cl_map.setdefault(scaffolds[int(idx)], []).append(int(idx))
        cl_sums = np.array([deltas[idxs].sum() for idxs in cl_map.values()], dtype=np.float64)
        cl_cnts = np.array([len(idxs) for idxs in cl_map.values()], dtype=np.float64)
        n_cl = len(cl_sums)
        # Draw n_cl clusters with replacement for each bootstrap replicate
        draw = rng.integers(0, n_cl, size=(n_boot, n_cl))
        f_boot_mean = cl_sums[draw].sum(axis=1) / np.maximum(cl_cnts[draw].sum(axis=1), 1.0)
        boot_sum += (len(f_idx) / float(n_tot)) * f_boot_mean

    return dict(
        mean=round(float(deltas.mean()), 6),
        ci95=[round(float(np.quantile(boot_sum, 0.025)), 6), round(float(np.quantile(boot_sum, 0.975)), 6)],
        p_gt0=round(float((boot_sum > 0.0).mean()), 4),
        n_folds=len(uniq_folds),
        pos_folds=pos_folds,
        fold_deltas=fold_means,
        wins=int((deltas > 1e-12).sum()),
        losses=int((deltas < -1e-12).sum()),
        ties=int((np.abs(deltas) <= 1e-12).sum()),
    )


def evaluate_orders_against_parent(
    recs: list[dict[str, Any]],
    parent_orders: list[list[int]],
    cand_orders: list[list[int]],
    raw_cand_orders: list[list[int]] | None = None,
) -> dict[str, Any]:
    """Compute exact unweighted CV-v3 metrics & scaffold-clustered paired bootstrap."""
    n = len(recs)
    assert len(parent_orders) == len(cand_orders) == n
    if raw_cand_orders is None:
        raw_cand_orders = cand_orders

    rr_p = np.zeros(n, dtype=np.float64)
    rr_c = np.zeros(n, dtype=np.float64)
    r2_10_p = np.zeros(n, dtype=np.float64)
    r2_10_c = np.zeros(n, dtype=np.float64)
    r1_harm = np.zeros(n, dtype=np.float64)
    r1_gain = np.zeros(n, dtype=np.float64)
    r1_flip_raw = np.zeros(n, dtype=np.float64)
    r1_changed_final = np.zeros(n, dtype=np.float64)
    exact_set_preserved = True

    for i, (rec, po, co, rco) in enumerate(zip(recs, parent_orders, cand_orders, raw_cand_orders)):
        t_idx = rec["true_idx"]
        mkeys = rec["metric_keys"]
        p25 = po[:25]
        c25 = co[:25]
        if set(p25) != set(c25):
            exact_set_preserved = False

        rp = (p25.index(t_idx) + 1) if (t_idx >= 0 and t_idx in p25) else 999
        rc = (c25.index(t_idx) + 1) if (t_idx >= 0 and t_idx in c25) else 999
        rr_p[i] = (1.0 / rp) if rp <= 25 else 0.0
        rr_c[i] = (1.0 / rc) if rc <= 25 else 0.0
        r2_10_p[i] = (1.0 / rp) if (2 <= rp <= 10) else 0.0
        r2_10_c[i] = (1.0 / rc) if (2 <= rc <= 10) else 0.0
        if rp == 1 and rc > 1:
            r1_harm[i] = 1.0
        if rp > 1 and rc == 1:
            r1_gain[i] = 1.0
        if p25 and c25:
            pk = mkeys[p25[0]] if 0 <= p25[0] < len(mkeys) else f"EXT_{p25[0]}"
            ck = mkeys[c25[0]] if 0 <= c25[0] < len(mkeys) else f"EXT_{c25[0]}"
            if ck != pk:
                r1_changed_final[i] = 1.0
        if p25 and rco:
            pk = mkeys[p25[0]] if 0 <= p25[0] < len(mkeys) else f"EXT_{p25[0]}"
            rk_key = mkeys[rco[0]] if 0 <= rco[0] < len(mkeys) else f"EXT_{rco[0]}"
            if rk_key != pk:
                r1_flip_raw[i] = 1.0

    folds = np.array([r["fold"] for r in recs], dtype=np.int64)
    scafs = [r["scaffold"] for r in recs]

    d_mrr = rr_c - rr_p
    d_r210 = r2_10_c - r2_10_p
    boot_mrr = scaffold_paired_bootstrap(d_mrr, folds, scafs)
    boot_r210 = scaffold_paired_bootstrap(d_r210, folds, scafs)

    return dict(
        n_mols=n,
        n_scaffolds=len(set(scafs)),
        parent_mrr25=round(float(rr_p.mean()), 6),
        cand_mrr25=round(float(rr_c.mean()), 6),
        delta_mrr25=boot_mrr,
        r2_10_lift=boot_r210,
        r1_harm=round(float(r1_harm.mean()), 6),
        r1_harm_count=int(r1_harm.sum()),
        r1_gain=round(float(r1_gain.mean()), 6),
        r1_gain_count=int(r1_gain.sum()),
        r1_flip_raw=round(float(r1_flip_raw.mean()), 6),
        r1_changed_final=round(float(r1_changed_final.mean()), 6),
        r1_changed_final_count=int(r1_changed_final.sum()),
        exact_candidate_set_preserved=bool(exact_set_preserved),
    )


def evaluate_gates(
    panel_results: dict[str, dict[str, Any]],
    *,
    noop_sha_match: bool | None = None,
    projected_400_min: float | None = None,
) -> dict[str, Any]:
    """Apply Codex + Claude Frozen CV-v3 5-Gate Veto Rules."""
    g1_r1_zero = all(
        res["r1_changed_final_count"] == 0 and res["r1_harm_count"] == 0
        for res in panel_results.values()
    )
    cb = panel_results.get("cb")
    hi = panel_results.get("hard")
    t2 = panel_results.get("tof2k")
    np15 = panel_results.get("np1500")
    hp = panel_results.get("hard_highpeak")

    g2_realpop_pass = bool(cb and cb["delta_mrr25"]["mean"] >= 0.0 and cb["delta_mrr25"]["ci95"][0] >= -0.002)
    g2_realpop_strong = bool(cb and cb["delta_mrr25"]["mean"] >= 0.002 and cb["delta_mrr25"]["ci95"][0] > 0.0)

    # PureMS2 composite check (unweighted across np1500 + hard + tof2k: require non-negative and CI_low >= -0.002 on hard & tof2k)
    g2_purems2_pass = bool(
        hi and t2 and np15
        and hi["delta_mrr25"]["mean"] >= 0.0 and hi["delta_mrr25"]["ci95"][0] >= -0.002
        and t2["delta_mrr25"]["mean"] >= 0.0 and t2["delta_mrr25"]["ci95"][0] >= -0.002
        and np15["delta_mrr25"]["mean"] >= -0.003
    )

    g3_r210_pass = bool(
        hi and t2
        and hi["r2_10_lift"]["mean"] > 0.0 and hi["r2_10_lift"]["pos_folds"] >= 4
        and t2["r2_10_lift"]["mean"] > 0.0 and t2["r2_10_lift"]["pos_folds"] >= 4
    )
    g3_guard_pass = bool(np15 and np15["delta_mrr25"]["mean"] >= -0.003)
    g3_highpeak_pass = bool(hp and hp["delta_mrr25"]["mean"] >= 0.0 and hp["r1_harm_count"] == 0)

    g4_noop_pass = bool(noop_sha_match) if noop_sha_match is not None else None
    g5_runtime_pass = bool(projected_400_min <= 10.0) if projected_400_min is not None else None

    core_pass = g1_r1_zero and g2_realpop_pass and g2_purems2_pass and g3_r210_pass and g3_guard_pass and g3_highpeak_pass
    all_pass = core_pass and (g4_noop_pass is not False) and (g5_runtime_pass is not False)
    return dict(
        G1_r1_zero_harm=g1_r1_zero,
        G2_realpop_pass=g2_realpop_pass,
        G2_realpop_strong=g2_realpop_strong,
        G2_purems2_pass=g2_purems2_pass,
        G3_r210_multipanel_pass=g3_r210_pass,
        G3_np1500_guard_pass=g3_guard_pass,
        G3_highpeak_pass=g3_highpeak_pass,
        G4_noop_sha_pass=g4_noop_pass,
        G5_runtime_le_10m_pass=g5_runtime_pass,
        INCUBATION_PASS=bool(all_pass),
    )


def run_historical_self_check(panels: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, Any]:
    """Self-check CV-v3 against historical models (S12b winner vs S3/S4/S7/S8/S9/S10 crashes)."""
    print("=== CV-v3 HISTORICAL SELF-CHECK (ZERO MAXENT) ===", flush=True)
    report: dict[str, Any] = {}
    for pname in ("cb", "hard", "tof2k", "np1500", "hard_highpeak"):
        df = panels[pname]
        recs = _extract_panel_meta(df)
        base_ord = [list(range(len(r["labels"]))) for r in recs]
        s12_ord = compute_s12b_parent_orders(pname, df)

        anchor_col = "base_score" if pname == "cb" else "strong_incumbent"
        df_l = df.copy()
        if "rawpeak_flare_v2_120" in df_l.columns:
            df_l["rawpeak_flare_v2"] = df_l["rawpeak_flare_v2_120"]
        sa5 = _stage_a_scores(df_l, W5_CFG)
        sa6 = _stage_a_scores(df_l, W6_CFG)
        has_bio = pname in ("cb", "np1500")

        models: dict[str, list[list[int]]] = {
            "S12b": s12_ord,
            "S7v5": _stage_b_blend(df_l, anchor_col, sa5, base_weight=0.42, fr_weight=0.10, bio_weight=0.0),
            "S8v5": _stage_b_blend(df_l, anchor_col, sa5, base_weight=0.42, fr_weight=0.10, bio_weight=(0.07 if has_bio else 0.0)),
            "S10v6": _stage_b_blend(df_l, anchor_col, sa6, base_weight=0.42, fr_weight=0.10, bio_weight=0.0),
            "S9v6": _s9_inject_and_tanh_orders(df_l, anchor_col, sa6)[0],
        }
        if pname == "cb":
            models["S1v2"] = _sort_orders_from_col(df_l, "oof_s1v2")
            models["S2v2"] = _sort_orders_from_col(df_l, "oof_s2v2")
            models["S3v3"] = _sort_orders_from_col(df_l, "oof_s3v3")
            models["S4v3"] = _sort_orders_from_col(df_l, "oof_s4v3")
        else:
            models["S4v3"] = _stage_b_blend(df_l, anchor_col, df_l["dreams_v4_cos"].to_numpy(dtype=np.float64), base_weight=0.35, fr_weight=0.15, bio_weight=0.0)
            models["S3v3"] = _stage_b_blend(df_l, anchor_col, df_l["dreams_v4_cos"].to_numpy(dtype=np.float64), base_weight=0.35, fr_weight=0.15, bio_weight=(0.12 if has_bio else 0.0))

        pres = {}
        print(f"\n--- Panel {pname} (N={len(recs)}) ---")
        for mname, m_ord in models.items():
            r = evaluate_orders_against_parent(recs, base_ord, m_ord)
            pres[mname] = r
            print(
                f"  {mname:6s} | MRR={r['cand_mrr25']:.5f} (Δ={r['delta_mrr25']['mean']:+.5f} {r['delta_mrr25']['ci95']} {r['delta_mrr25']['pos_folds']}/5) "
                f"| R2-10={r['r2_10_lift']['mean']:+.5f} ({r['r2_10_lift']['pos_folds']}/5) "
                f"| R1_harm={r['r1_harm_count']:3d} ({r['r1_harm']:.4f}) R1_chg={r['r1_changed_final_count']:3d}"
            )
        report[pname] = pres

    # Verify per-model 5-Gate verdict on historical models
    verdicts = {}
    for mname in ("S12b", "S4v3", "S3v3", "S7v5", "S8v5", "S10v6", "S9v6"):
        sub_res = {p: report[p][mname] for p in ("cb", "hard", "tof2k", "np1500", "hard_highpeak")}
        verdicts[mname] = evaluate_gates(sub_res)
        print(f"  [GATE VERDICT {mname:6s}] PASS={verdicts[mname]['INCUBATION_PASS']} | G1_r1={verdicts[mname]['G1_r1_zero_harm']} G2_cb={verdicts[mname]['G2_realpop_pass']} G2_ms2={verdicts[mname]['G2_purems2_pass']} G3_r210={verdicts[mname]['G3_r210_multipanel_pass']} HP={verdicts[mname]['G3_highpeak_pass']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_obj = dict(mode="historical_self_check", panels=report, verdicts=verdicts)
    (out_dir / "historical_self_check.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    return out_obj


def score_df_to_orders(
    df: pd.DataFrame,
    parent_orders: list[list[int]],
    cand_col: str,
    *,
    policy: str = "keep1_r2_25",
    alpha: float = 0.15,
    max_disp: int = 2,
    r2_window: int = 25,
) -> tuple[list[list[int]], list[list[int]]]:
    """Convert candidate scores on a panel to `(final_orders, raw_orders)` under strict policy."""
    final_orders: list[list[int]] = []
    raw_orders: list[list[int]] = []

    for i, (_, g) in enumerate(df.groupby("molecule_id", sort=False)):
        po = parent_orders[i]
        k = len(po)
        vals = pd.to_numeric(g[cand_col], errors="coerce").to_numpy(dtype=np.float64)
        # Raw order by candidate score alone
        r_ord = [int(j) for j in np.argsort(-np.where(np.isfinite(vals), vals, -1e18), kind="stable")]
        raw_orders.append(r_ord)

        if policy == "raw_sort":
            final_orders.append(r_ord)
            continue

        if policy == "keep1_r2_25":
            # Strictly preserve parent Rank 1 (`po[0]`), fuse Ranks 2..min(r2_window, k) with rank prior + alpha * robust_z(vals)
            if k <= 2:
                final_orders.append(list(po))
                continue
            lim = min(r2_window, k)
            sub_idx = po[1:lim]
            sub_v = vals[sub_idx]
            fin = np.isfinite(sub_v)
            if int(fin.sum()) < 2:
                final_orders.append(list(po))
                continue
            z = robust_z_mol(np.where(fin, sub_v, np.nanmedian(sub_v[fin])))
            z = np.clip(z, -3.0, 3.0) / 3.0
            # Monotonic bounded rank prior in [-1, 1] over active window
            ranks = np.arange(2, 2 + len(sub_idx), dtype=np.float64)
            u = -np.log1p(ranks)
            b = 2.0 * (u - u.min()) / max(float(u.max() - u.min()), 1e-12) - 1.0
            comb = (1.0 - alpha) * b + alpha * z
            loc_ord = np.argsort(-comb, kind="stable")
            # Enforce optional max_disp cap by halving alpha if needed
            if max_disp > 0:
                chosen = None
                for scale in (1.0, 0.5, 0.25, 0.0):
                    c_try = (1.0 - alpha * scale) * b + (alpha * scale) * z
                    o_try = np.argsort(-c_try, kind="stable")
                    disp = max(abs(int(new_pos) - int(old_pos)) for new_pos, old_pos in enumerate(o_try))
                    if disp <= max_disp:
                        chosen = o_try
                        break
                loc_ord = chosen if chosen is not None else np.arange(len(sub_idx))
            new_sub = [sub_idx[int(j)] for j in loc_ord]
            final_orders.append([po[0]] + new_sub + po[lim:])
            continue

        raise ValueError(f"Unknown policy: {policy}")

    return final_orders, raw_orders


def main() -> None:
    ap = argparse.ArgumentParser(description="CV-v3 Compact 5-Gate Non-Gameable Evaluator")
    ap.add_argument("--self-check", action="store_true", help="Run historical S12b vs S3/S4/S7-S10 self-check")
    ap.add_argument("--candidate", type=str, default="", help="Candidate name")
    ap.add_argument("--scores", type=str, default="", help="Dir containing {panel}.parquet with candidate_score")
    ap.add_argument("--parent", type=str, default="s12b", choices=["s12b", "base"])
    ap.add_argument("--policy", type=str, default="keep1_r2_25", choices=["keep1_r2_25", "raw_sort"])
    ap.add_argument("--alpha", type=float, default=0.15)
    ap.add_argument("--max-disp", type=int, default=0, help="0=unbounded within R2..r2_window, >0=disp cap")
    ap.add_argument("--r2-window", type=int, default=25)
    ap.add_argument("--panels", type=str, default="cb,hard,tof2k,np1500,hard_highpeak")
    ap.add_argument("--projected-400-min", type=float, default=None)
    ap.add_argument("--noop-sha-match", type=str, default=None)
    ap.add_argument("--out", type=str, default="experiments/cv-v3/runs/default")
    args = ap.parse_args()

    t0 = time.time()
    panels = load_base_panels()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.self_check:
        run_historical_self_check(panels, out_dir)
        print(f"Done self-check in {time.time() - t0:.1f}s")
        return

    assert args.scores and args.candidate, "--candidate and --scores required unless --self-check"
    sc_dir = Path(args.scores)
    sel_panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    panel_results: dict[str, dict[str, Any]] = {}

    for pname in sel_panels:
        df = panels[pname]
        # Allow hard_highpeak to reuse hard.parquet automatically if hard_highpeak.parquet is not separate
        sp = sc_dir / f"{pname}.parquet"
        if not sp.is_file() and pname == "hard_highpeak" and (sc_dir / "hard.parquet").is_file():
            sp = sc_dir / "hard.parquet"
        assert sp.is_file(), f"Missing score parquet: {sp}"
        sdf = pd.read_parquet(sp)[["molecule_id", "smiles", "candidate_score"]].drop_duplicates(["molecule_id", "smiles"])
        mdf = df.merge(sdf, on=["molecule_id", "smiles"], how="left")
        recs = _extract_panel_meta(mdf)
        parent_ord = compute_s12b_parent_orders(pname, mdf) if args.parent == "s12b" else [list(range(len(r["labels"]))) for r in recs]
        cand_ord, raw_ord = score_df_to_orders(
            mdf, parent_ord, "candidate_score",
            policy=args.policy, alpha=args.alpha, max_disp=args.max_disp, r2_window=args.r2_window,
        )
        res = evaluate_orders_against_parent(recs, parent_ord, cand_ord, raw_cand_orders=raw_ord)
        panel_results[pname] = res
        print(
            f"  [{pname:13s}] parent={res['parent_mrr25']:.5f} cand={res['cand_mrr25']:.5f} "
            f"Δ={res['delta_mrr25']['mean']:+.5f} {res['delta_mrr25']['ci95']} P={res['delta_mrr25']['p_gt0']:.3f} ({res['delta_mrr25']['pos_folds']}/5) | "
            f"R2-10={res['r2_10_lift']['mean']:+.5f} ({res['r2_10_lift']['pos_folds']}/5) | "
            f"R1_harm={res['r1_harm_count']} R1_chg={res['r1_changed_final_count']} R1_raw={res['r1_flip_raw']:.3f}",
            flush=True,
        )

    noop_flag = None if args.noop_sha_match is None else (args.noop_sha_match.lower() in ("1", "true", "yes"))
    gates = evaluate_gates(panel_results, noop_sha_match=noop_flag, projected_400_min=args.projected_400_min)
    print(f"\n=== CV-v3 GATES [{args.candidate}] ({time.time() - t0:.1f}s) ===")
    print(json.dumps(gates, indent=2))

    out_obj = dict(
        candidate=args.candidate,
        parent=args.parent,
        policy=args.policy,
        alpha=args.alpha,
        max_disp=args.max_disp,
        r2_window=args.r2_window,
        elapsed_s=round(time.time() - t0, 2),
        panels=panel_results,
        gates=gates,
    )
    (out_dir / f"{args.candidate}_cv_v3.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
