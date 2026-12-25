#!/usr/bin/env python3
"""Build frozen H0 Clean Evaluation Cohorts (A/B/C/D) and record baseline diagnostics."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.clean_eval import (
    CATALOGUE_DIR,
    ENVEDA_DREAMS_INDEX_PATH,
    PANEL_DIR,
    SIM_RANK_DIR,
    STRUCTURES_FOLDS_PATH,
    build_massspecgym_mask,
    evaluate_rankings,
    public_0520_icegl_scores,
    smiles_formula_and_mass,
    spectral_permutation_audit,
)

OUT_DIR = ROOT / "experiments" / "clean-eval-v1"


def build_cohorts_and_baselines() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("[H0] Step 1/5: Building MassSpecGym RDKit-2026.03.3 exclusion mask...", flush=True)
    msg_keys = build_massspecgym_mask(max_workers=12)
    print(f"[H0] MassSpecGym exclusion mask size: {len(msg_keys):,} metric keys", flush=True)

    # Load external scorer-key-aligned structure folds (277,566 rows)
    ext = pd.read_parquet(
        STRUCTURES_FOLDS_PATH,
        columns=["inchikey14", "scorer_key", "fold_identity", "fold_scaffold", "formula", "mono_mass"],
    )
    key_to_fold: dict[str, int] = {}
    for ik, sk, f in zip(ext["inchikey14"], ext["scorer_key"], ext["fold_scaffold"]):
        if pd.notna(sk):
            key_to_fold.setdefault(str(sk), int(f))
        if pd.notna(ik):
            key_to_fold.setdefault(str(ik), int(f))
    ik_to_scorer = dict(zip(ext["inchikey14"].astype(str), ext["scorer_key"].astype(str)))

    # ── Cohort A: 250 NP Panel Benchmark ─────────────────────────────────────
    print("[H0] Step 2/5: Building Cohort A (NP 250 panel)...", flush=True)
    mc = pd.read_parquet(PANEL_DIR / "main_candidates.parquet")
    mc = mc[mc["scenario"].isin(["structure_in_pool_no_reference", "structure_removed_from_pool"])].copy()
    mc["molecule_id"] = mc["molecule"].astype(str)
    mc["true_scorer_key"] = mc["molecule_id"].map(lambda k: ik_to_scorer.get(k, k))
    mc["in_massspecgym"] = mc["true_scorer_key"].isin(msg_keys) | mc["molecule_id"].isin(msg_keys)
    mc["fold"] = mc["true_scorer_key"].map(lambda k: key_to_fold.get(k, hash(k) % 5)).astype(int)
    mc["label"] = mc["is_truth"].astype(int)
    mc["baseline_rank"] = mc["rank"].astype(int)
    mc["base_score"] = -mc["baseline_rank"].astype(float)
    mc.to_parquet(OUT_DIR / "cohort_a_np250.parquet", index=False)

    cohort_a_report = {}
    for sc in ["structure_in_pool_no_reference", "structure_removed_from_pool"]:
        sub = mc[mc["scenario"] == sc]
        cohort_a_report[sc] = evaluate_rankings(
            sub, "base_score", formula_col="formula", tie_break_col="baseline_rank"
        )
    np_mols = mc[["molecule_id", "in_massspecgym"]].drop_duplicates()
    print(
        f"[H0] Cohort A: {len(np_mols)} molecules, MassSpecGym overlap = "
        f"{int(np_mols['in_massspecgym'].sum())}/{len(np_mols)}",
        flush=True,
    )

    # ── Cohort B: 120-Molecule Catalogue Replay (with real MS/MS, ICE, GL, neural) ──
    print("[H0] Step 3/5: Building Cohort B (120 molecules x 25 candidates)...", flush=True)
    feat = pd.read_parquet(CATALOGUE_DIR / "all_features.parquet")
    labels = pd.read_parquet(CATALOGUE_DIR / "panel" / "labels.parquet")
    cb = feat.merge(labels, on="molecule_id", how="left", validate="many_to_one")
    cb["true_scorer_key"] = cb["true_key"].astype(str).map(lambda k: ik_to_scorer.get(k, k))
    cb["label"] = (cb["metric_key"].astype(str) == cb["true_key"].astype(str)).astype(int)

    # Compute RDKit formula & exact mass for all 3,000 candidates
    unique_smis = cb["smiles"].dropna().unique().tolist()
    fm_map = {s: smiles_formula_and_mass(s) for s in unique_smis}
    cb["formula"] = cb["smiles"].map(lambda s: fm_map.get(s, ("", float("nan")))[0])
    cb["exact_mass"] = cb["smiles"].map(lambda s: fm_map.get(s, ("", float("nan")))[1])
    cb["in_massspecgym"] = cb["true_scorer_key"].isin(msg_keys) | cb["true_key"].astype(str).isin(msg_keys)
    cb["fold"] = cb["true_scorer_key"].map(lambda k: key_to_fold.get(k, abs(hash(k)) % 5)).astype(int)

    # Compute per-(molecule, formula) isomer group sizes
    cb["isomer_group_size"] = cb.groupby(["molecule_id", "formula"])["smiles"].transform("count").astype(int)
    cb["base_score"] = -cb["baseline_rank"].astype(float)
    cb["public_0520_icegl_score"] = public_0520_icegl_scores(cb)
    cb.to_parquet(OUT_DIR / "cohort_b_catalogue120.parquet", index=False)

    # Count isomer group size distribution across all 120 molecules
    fg = cb[cb["formula"] != ""].groupby(["molecule_id", "formula"]).agg(
        size=("smiles", "count"),
        has_truth=("label", "max"),
        has_rank1=("baseline_rank", lambda s: int((s == 1).any())),
        ice_cov=("ice", lambda s: int(s.notna().sum())),
        gl_cov=("gl", lambda s: int(s.notna().sum())),
    ).reset_index()
    isomer_stats = {
        "total_formula_groups_ge2": int((fg["size"] >= 2).sum()),
        "size_eq_2_groups": int((fg["size"] == 2).sum()),
        "size_ge_3_groups": int((fg["size"] >= 3).sum()),
        "size_eq_2_with_rank1": int(((fg["size"] == 2) & (fg["has_rank1"] == 1)).sum()),
        "size_eq_2_with_truth": int(((fg["size"] == 2) & (fg["has_truth"] == 1)).sum()),
        "size_ge_3_with_truth": int(((fg["size"] >= 3) & (fg["has_truth"] == 1)).sum()),
        "size_eq_2_both_ice_and_gl_covered": int(
            ((fg["size"] == 2) & (fg["ice_cov"] >= 2) & (fg["gl_cov"] >= 2)).sum()
        ),
        "molecules_with_rank1_in_size2_group": int(
            fg.loc[(fg["size"] == 2) & (fg["has_rank1"] == 1), "molecule_id"].nunique()
        ),
    }

    cb_base_eval = evaluate_rankings(cb, "base_score", formula_col="formula")
    cb_0520_eval = evaluate_rankings(
        cb, "public_0520_icegl_score", base_score_col="base_score", formula_col="formula"
    )

    # Spectral-Permutation Audit on public 0.520 ICE+GL & on a pure-prior rank+pubchem proxy
    perm_0520_icegl = spectral_permutation_audit(
        cb,
        public_0520_icegl_scores,
        spectrum_cols=["ice", "gl"],
        n_repeats=5,
        seed=42,
    )

    def _prior_proxy_fn(frame: pd.DataFrame) -> np.ndarray:
        r = pd.to_numeric(frame["baseline_rank"], errors="coerce").fillna(25.0).to_numpy(dtype=float)
        pc = pd.to_numeric(frame["pubchem_rank"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        lib = pd.to_numeric(frame["library_max"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        return -np.log1p(r) + 0.35 * (pc > 0).astype(float) / (1.0 + np.maximum(pc, 1.0)) + 0.25 * lib

    perm_prior_proxy = spectral_permutation_audit(
        cb,
        _prior_proxy_fn,
        spectrum_cols=["ice", "gl", "neural_cos", "neural_fp", "neural_score"],
        n_repeats=5,
        seed=42,
    )

    print(
        f"[H0] Cohort B (120 mols): base MRR={cb_base_eval['all']['mrr25']:.5f}, "
        f"0.520 ICE+GL MRR={cb_0520_eval['all']['mrr25']:.5f} "
        f"(delta={cb_0520_eval['paired_all']['delta_mrr25']:+.5f}), "
        f"size==2 isomer groups={isomer_stats['size_eq_2_groups']}/{isomer_stats['total_formula_groups_ge2']}",
        flush=True,
    )

    # ── Cohort C: 4,500 Simulated Class-1/2 Groups ───────────────────────────
    print("[H0] Step 4/5: Building Cohort C (4,500 simulated groups 5-fold split)...", flush=True)
    sim = np.load(SIM_RANK_DIR / "sim_rank_rows_fppair.npz")
    gdf = pd.DataFrame({"G": sim["G"], "Q": sim["Q"], "S": sim["S"]}).drop_duplicates("G").reset_index(drop=True)
    strat = gdf["Q"].astype(str) + "_" + gdf["S"].astype(str)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gdf["fold"] = -1
    for fold_idx, (_, val_idx) in enumerate(skf.split(gdf, strat)):
        gdf.loc[val_idx, "fold"] = fold_idx
    assert (gdf["fold"] >= 0).all()
    gdf.to_parquet(OUT_DIR / "cohort_c_sim4500_folds.parquet", index=False)

    # ── Cohort D: DreaMS Enveda180 Clean Scaffold-Disjoint 5-Fold Index ──────
    print("[H0] Step 5/5: Building Cohort D (DreaMS Enveda180 clean 5-fold index)...", flush=True)
    didx = pd.read_parquet(
        ENVEDA_DREAMS_INDEX_PATH,
        columns=["train_idx", "inchikey14", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz"],
    )
    didx["scorer_key"] = didx["inchikey14"].astype(str).map(lambda k: ik_to_scorer.get(k, k))
    didx["fold_scaffold"] = didx["scorer_key"].map(lambda k: key_to_fold.get(k, -1)).astype(np.int8)
    didx["in_massspecgym"] = didx["scorer_key"].isin(msg_keys) | didx["inchikey14"].astype(str).isin(msg_keys)

    # Verify zero scorer_key leakage across folds
    assigned = didx[didx["fold_scaffold"] >= 0]
    n_leaked = int((assigned.groupby("scorer_key")["fold_scaffold"].nunique() > 1).sum())
    assert n_leaked == 0, f"Cross-fold scorer_key leakage detected: {n_leaked}"

    dreams_folds_path = ROOT / "splits" / "dreams_clean_folds_v1.parquet"
    didx[["train_idx", "inchikey14", "scorer_key", "adduct", "ionization_mode", "precursor_mz", "fold_scaffold", "in_massspecgym"]].to_parquet(
        dreams_folds_path, index=False
    )
    cohort_d_stats = {
        "total_spectra": int(len(didx)),
        "unique_scorer_keys": int(didx["scorer_key"].nunique()),
        "assigned_fold_spectra": int(len(assigned)),
        "msg_overlap_spectra": int(didx["in_massspecgym"].sum()),
        "msg_disjoint_spectra": int((~didx["in_massspecgym"]).sum()),
        "msg_disjoint_unique_structures": int(didx.loc[~didx["in_massspecgym"], "scorer_key"].nunique()),
        "cross_fold_leakage_keys": n_leaked,
    }
    print(
        f"[H0] Cohort D (DreaMS): {cohort_d_stats['total_spectra']:,} spectra, "
        f"{cohort_d_stats['msg_disjoint_unique_structures']:,} MassSpecGym-disjoint structures, "
        f"leakage={n_leaked}",
        flush=True,
    )

    summary = {
        "massspecgym_mask_keys": len(msg_keys),
        "cohort_a_np250": cohort_a_report,
        "cohort_b_catalogue120": {
            "baseline": cb_base_eval,
            "public_0520_icegl": cb_0520_eval,
            "isomer_group_stats": isomer_stats,
            "permutation_audit_0520_icegl": perm_0520_icegl,
            "permutation_audit_prior_proxy": perm_prior_proxy,
        },
        "cohort_c_sim4500": {
            "n_groups": int(len(gdf)),
            "fold_counts": gdf["fold"].value_counts().sort_index().to_dict(),
        },
        "cohort_d_dreams_enveda180": cohort_d_stats,
    }
    (OUT_DIR / "baseline_scores.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(f"[H0] Saved {OUT_DIR / 'baseline_scores.json'}", flush=True)
    return summary


if __name__ == "__main__":
    build_cohorts_and_baselines()
