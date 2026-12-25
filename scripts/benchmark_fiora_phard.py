#!/usr/bin/env python3
"""Benchmark local pretrained FIORA OS v1.0.0 (MSnLib v7, Pos+Neg+CE exact-mass GNN) on P_HARD (500 Enveda timsTOF hard isomers).

Saves per-(molecule_id, smiles) scores (overall + pos/neg breakdown) to
`experiments/pretrained-wheels-bench/phard_fiora_preds.parquet` and reports standalone MRR,
positive/negative strata, correlation with {FRNet, DreaMS, FLARE-v1/v2(120p), ICE, GL}, and runtime!
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
W5_DIR = ROOT / "data/wave5_165m"
OUT_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SITE = OUT_DIR / "fiora_site"


def setup_fiora(device: str = "cuda") -> dict:
    SITE.mkdir(parents=True, exist_ok=True)
    if not (SITE / ".installed_ok").is_file():
        whls = sorted(glob.glob(str(FIORA_ROOT / "wheels" / "*.whl")))
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(SITE)] + whls,
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"FIORA wheel install failed: {r.stderr[-400:]}")
        (SITE / ".installed_ok").write_text("ok\n")
    if str(SITE) not in sys.path:
        sys.path.insert(0, str(SITE))
    fiora_src = str(FIORA_ROOT / "source")
    if fiora_src not in sys.path:
        sys.path.insert(0, fiora_src)
    scorer_dir = str(FIORA_ROOT / "scorer")
    if scorer_dir not in sys.path:
        sys.path.insert(0, scorer_dir)

    warnings.filterwarnings("ignore")
    import torch
    import torch_geometric  # noqa: F401
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MS.SimulationFramework import SimulationFramework
    import fiora_score as fs

    state = str(FIORA_ROOT / "models/fiora_OS_v1.0.0_state.pt")
    model = FioraModel.load_from_state_dict(state.replace("_state.pt", ".pt")).eval().to(device)
    params = model.model_params
    assert params.get("version") == "FIORA OS v1.0.0", params.get("version")
    sets = params.get("setup_features_categorical_set")
    node = AtomFeatureEncoder(feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond = BondFeatureEncoder(feature_list=["bond_type", "ring_type"])
    setup_enc = CovariateFeatureEncoder(
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = CovariateFeatureEncoder(
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=sets,
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0

    fs._S.update(
        torch=torch, model=model, sim=SimulationFramework(None, dev=device), Metabolite=Metabolite,
        node=node, bond=bond, setup_enc=setup_enc, rt_enc=rt_enc,
    )
    print(f"[FIORA] Loaded {params.get('version')} ({params.get('training_library')}) on {device}", flush=True)
    return dict(fs=fs, params=params)


def main() -> None:
    t0 = time.time()
    ctx = setup_fiora("cuda")
    fs = ctx["fs"]

    hi = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
    hi["rawpeak_flare_v2_120"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
    sp = pd.read_parquet(HARD_DIR / "hardiso_timstof500_spec_idx.parquet")
    peaks_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")

    # Build query table in exact schema expected by fiora_score.score_candidates
    q_rows = []
    for r in sp.itertuples(index=False):
        adduct = str(r.adduct)
        if adduct not in fs.MODES:
            continue
        ce_val = float(r.ce_mean) if np.isfinite(r.ce_mean) else float("nan")
        if not (np.isfinite(ce_val) and 1.0 < ce_val <= 100.0):
            continue
        si = int(r.spec_idx)
        plen = int(r.peaks_len)
        mz_arr = peaks_mz[si, :plen].astype(np.float64)
        it_arr = peaks_int[si, :plen].astype(np.float64)
        valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0)
        if not np.any(valid):
            continue
        q_rows.append(
            dict(
                molecule_id=str(r.molecule_id),
                adduct=adduct,
                ionization_mode=str(r.ionization_mode),
                precursor_mz=float(r.precursor_mz),
                collision_energy_ev=[ce_val],
                ms2_mzs=mz_arr[valid].tolist(),
                ms2_normalized_intensities=it_arr[valid].tolist(),
            )
        )
    q_df = pd.DataFrame(q_rows)
    print(f"[FIORA] Query spectra eligible: {len(q_df)}/{len(sp)} across {q_df['molecule_id'].nunique()} mols | adducts={q_df['adduct'].value_counts().to_dict()}", flush=True)

    cands = {}
    for mid, g in hi.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        cands[mid_s] = list(dict.fromkeys(g["smiles"].astype(str).tolist()))

    ckpt = str(OUT_DIR / "phard_fiora_out.json")
    t1 = time.time()
    out = fs.score_candidates(q_df, cands, max_cands=25, log_every=50, deadline=t1 + 1800.0, checkpoint_path=ckpt)
    details = fs.score_candidates.last_details
    dt = time.time() - t1
    print(f"[FIORA] Scoring finished in {dt:.1f}s | stats={fs.score_candidates.last_stats}", flush=True)

    fiora_all = np.full(len(hi), np.nan, dtype=np.float32)
    fiora_pos = np.full(len(hi), np.nan, dtype=np.float32)
    fiora_neg = np.full(len(hi), np.nan, dtype=np.float32)
    for i, (mid, smi) in enumerate(zip(hi["molecule_id"].astype(str), hi["smiles"].astype(str))):
        v = (out.get(mid) or {}).get(smi)
        if v is not None and np.isfinite(float(v)):
            fiora_all[i] = float(v)
        bm = ((details.get(mid) or {}).get(smi) or {}).get("by_mode") or {}
        if "[M+H]+" in bm and np.isfinite(bm["[M+H]+"]):
            fiora_pos[i] = float(bm["[M+H]+"])
        if "[M-H]-" in bm and np.isfinite(bm["[M-H]-"]):
            fiora_neg[i] = float(bm["[M-H]-"])

    out_df = hi[["molecule_id", "smiles", "label", "formula", "polarity_stratum", "same_formula_isomer"]].copy()
    out_df["fiora"] = fiora_all
    out_df["fiora_pos"] = fiora_pos
    out_df["fiora_neg"] = fiora_neg
    out_path = OUT_DIR / "phard_fiora_preds.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"Saved -> {out_path} | finite all={np.isfinite(fiora_all).mean():.3f}, pos={np.isfinite(fiora_pos).mean():.3f}, neg={np.isfinite(fiora_neg).mean():.3f}", flush=True)

    # Report standalone MRR across all, pos_only, neg_only, dual_mode
    hi["fiora"] = fiora_all
    icegl_p = OUT_DIR / "phard_icegl_preds.parquet"
    if icegl_p.is_file():
        ig = pd.read_parquet(icegl_p)
        hi["ice"] = ig["ice"].to_numpy(dtype=np.float32)
        hi["gl"] = ig["gl"].to_numpy(dtype=np.float32)

    def eval_col(df_sub, col):
        rrs = []
        for _, g in df_sub.groupby("molecule_id", sort=False):
            g2 = g.sort_values(col, ascending=False, na_position="last", kind="mergesort")
            pos = np.where(g2["label"].to_numpy() == 1)[0]
            rrs.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
        return float(np.mean(rrs)), float(np.mean([r == 1.0 for r in rrs]))

    cov_mids = set(hi.loc[np.isfinite(hi["fiora"]), "molecule_id"])
    print(f"\n=== P_HARD FIORA-OS Covered Mols: {len(cov_mids)}/500 ===")
    for strat_name, mask in [
        ("ALL_COVERED", hi["molecule_id"].isin(cov_mids)),
        ("pos_only", hi["molecule_id"].isin(cov_mids) & (hi["polarity_stratum"] == "pos_only")),
        ("dual_mode", hi["molecule_id"].isin(cov_mids) & (hi["polarity_stratum"] == "dual_mode")),
        ("neg_only", hi["molecule_id"].isin(cov_mids) & (hi["polarity_stratum"] == "neg_only")),
    ]:
        sub = hi[mask]
        nm = sub["molecule_id"].nunique()
        if nm == 0:
            continue
        m_f, r_f = eval_col(sub, "fiora")
        m_fl2, r_fl2 = eval_col(sub, "rawpeak_flare_v2_120")
        m_fr, r_fr = eval_col(sub, "fr_score")
        print(f"  {strat_name:12s} (N={nm:3d}): FIORA={m_f:.5f} (R1={r_f:.3f}) | FLAREv2={m_fl2:.5f} (R1={r_fl2:.3f}) | FRNet={m_fr:.5f} (R1={r_fr:.3f})")

    fin = hi[np.isfinite(hi["fiora"])]
    print("\n=== Spearman Correlation of FIORA-OS vs Existing Families ===")
    for col in ["fr_score", "base_oof_dreams34", "rawpeak_flare", "rawpeak_flare_v2_120", "ice", "gl"]:
        if col in fin.columns:
            rho = spearmanr(fin["fiora"], fin[col], nan_policy="omit").statistic
            print(f"  fiora vs {col:22s}: rho={rho:+.4f}")
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
