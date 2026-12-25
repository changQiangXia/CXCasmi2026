#!/usr/bin/env python3
"""Evaluate Cold-Decoy Seed-1337 (best_ep2 & ep5) marginal diversity alongside Cold-Decoy Seed-42
on BOTH strict zero-overlap benchmarks:
  1. `NP250 Top-100` (`N=219` real Enveda timsTOF NPs, `RealPop / PureMS2 / TruthPop0`)
  2. `Class-3 VT0 Top-100` (`N=350`: 200 true Class-3 `pc==0` + 150 Class-2 `pc==1` + 21 valid-CE)
Outputs exact paired bootstrap CIs & correlation for Codex adversarial review.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import load_fiora_bundle, score_dual_fiora_stepped
from wave9_vt_dual_fiora import _build_stepped_specs_by_mid, _find_fiora_root, _zs_clipped


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    d = a - b
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {
        "mean_b": round(float(b.mean()), 5),
        "mean_a": round(float(a.mean()), 5),
        "delta": round(float(d.mean()), 5),
        "ci_lo": round(float(np.quantile(means, 0.025)), 5),
        "ci_hi": round(float(np.quantile(means, 0.975)), 5),
        "p_gt0": round(float((means > 0).mean()), 4),
    }


def eval_np250_mode(df: pd.DataFrame, parent_stats: dict, pop_mode: str, col_s1: str, col_s2: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-molecule MRR@25 and R@25 under exact ParentFP + RawFI/0.15 (`w_fr=0.08, w_tm=0.08`)."""
    rrs, r25s = [], []
    for mid, g in df.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        mu, sd = parent_stats[mid_s]
        zf = (g["fpnet_score"].to_numpy(dtype=np.float64) - mu) / (sd + 1e-9)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        if pop_mode == "all_zero":
            pop = np.zeros(len(g), dtype=np.float64)
        elif pop_mode == "real":
            pop = g["log_substances"].to_numpy(dtype=np.float64) + 0.5 * (g["np_flags"].to_numpy(dtype=np.float64) > 0)
        elif pop_mode == "truth_zero":
            raw_pop = g["log_substances"].to_numpy(dtype=np.float64) + 0.5 * (g["np_flags"].to_numpy(dtype=np.float64) > 0)
            pop = np.where(is_t, 0.0, raw_pop)
        else:
            raise ValueError(pop_mode)

        old_sc = zf + 0.15 * pop
        if col_s1 == "BASE":
            sc = old_sc
        else:
            fr = g["fiora_fr_step"].to_numpy(dtype=np.float64)
            fi_fr = np.where(np.isfinite(fr), fr / 0.15, 0.0)
            t1 = g[col_s1].to_numpy(dtype=np.float64)
            if col_s2 is None:
                fi_tm = np.where(np.isfinite(t1), t1 / 0.15, 0.0)
            else:
                t2 = g[col_s2].to_numpy(dtype=np.float64)
                avg = np.where(np.isfinite(t1) & np.isfinite(t2), 0.5 * (t1 + t2), np.where(np.isfinite(t1), t1, t2))
                fi_tm = np.where(np.isfinite(avg), avg / 0.15, 0.0)
            sc = old_sc + 0.08 * fi_fr + 0.08 * fi_tm

        o = np.argsort(-sc, kind="stable")[:25]
        hits = np.where(is_t[o])[0]
        if len(hits):
            rk = int(hits[0]) + 1
            rrs.append(1.0 / rk)
            r25s.append(1.0)
        else:
            rrs.append(0.0)
            r25s.append(0.0)
    return np.asarray(rrs, dtype=np.float64), np.asarray(r25s, dtype=np.float64)


def eval_vt0_subset(df: pd.DataFrame, col_s1: str, col_s2: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rrs, r8s, r25s = [], [], []
    for mid, g in df.groupby("molecule_id", sort=True):
        base = g["vt_s"].to_numpy(dtype=np.float64)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        if col_s1 == "BASE":
            sc = base
        else:
            fr = g["fiora_fr"].to_numpy(dtype=np.float64)
            z_fr, nv_fr, sd_fr = _zs_clipped(fr)
            t1 = g[col_s1].to_numpy(dtype=np.float64)
            if col_s2 is None:
                t_eff = t1
            else:
                t2 = g[col_s2].to_numpy(dtype=np.float64)
                t_eff = np.where(np.isfinite(t1) & np.isfinite(t2), 0.5 * (t1 + t2), np.where(np.isfinite(t1), t1, t2))
            z_tm, nv_tm, sd_tm = _zs_clipped(t_eff)
            if min(nv_fr, nv_tm) >= 5 and sd_fr >= 1e-9 and sd_tm >= 1e-9:
                sc = base + 0.35 * z_fr + 0.35 * z_tm
            else:
                sc = base
        o = np.argsort(-sc, kind="stable")[:25]
        hits = np.where(is_t[o])[0]
        if len(hits):
            rk = int(hits[0]) + 1
            rrs.append(1.0 / rk)
            r8s.append(1.0 if rk <= 8 else 0.0)
            r25s.append(1.0)
        else:
            rrs.append(0.0)
            r8s.append(0.0)
            r25s.append(0.0)
    return np.asarray(rrs), np.asarray(r8s), np.asarray(r25s)


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fiora_root = _find_fiora_root([ROOT / "datasets", ROOT / "models", Path("/root/autodl-tmp")])
    assert fiora_root is not None
    site_dir = ROOT / "experiments/fiora-timstof/_fiora_site_eval"
    ck_ep2 = ROOT / "experiments/fiora-timstof/cold_decoy_seed1337/best_fold1_state.pt"
    ck_ep5 = ROOT / "experiments/fiora-timstof/cold_decoy_seed1337/checkpoint_ep5_state.pt"

    b_ep2 = load_fiora_bundle(fiora_root, site_dir, device=device, state_pt=ck_ep2)
    b_ep5 = load_fiora_bundle(fiora_root, site_dir, device=device, state_pt=ck_ep5)

    # ── 1. Score NP250 Top-100 (reuse if already computed!) ─────────────────────────
    np_path = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"
    np_df = pd.read_parquet(np_path)
    np_mids = set(np_df["molecule_id"].astype(str).unique())
    if "fiora_cd1337_ep5" not in np_df.columns or "fiora_cd1337_ep2" not in np_df.columns:
        tr = pd.read_parquet(ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet")
        enp = tr[(tr["inchikey14"].astype(str).isin(np_mids)) & (tr["ingest_lib"] == "enveda-np-examples")].copy()
        enp["molecule_id"] = enp["inchikey14"].astype(str)
        np_specs = _build_stepped_specs_by_mid(enp, np_mids)
        np_cands = {str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist())) for m, g in np_df.groupby("molecule_id", sort=False) if str(m) in np_specs}
        s_ep2, s_ep5, st_np = score_dual_fiora_stepped(b_ep2, b_ep5, np_specs, np_cands, batch_size=256, num_workers=10, log_prefix="[NP250-S1337]")
        np_df["fiora_cd1337_ep2"] = [s_ep2.get(str(m), {}).get(str(s), np.nan) for m, s in zip(np_df["molecule_id"], np_df["smiles"])]
        np_df["fiora_cd1337_ep5"] = [s_ep5.get(str(m), {}).get(str(s), np.nan) for m, s in zip(np_df["molecule_id"], np_df["smiles"])]
        np_df.to_parquet(np_path, index=False)
    else:
        print("[NP250-S1337] Reusing saved fiora_cd1337_ep2 & fiora_cd1337_ep5 columns.", flush=True)

    # Parent-universe FPNet stats from full PubChem windows
    pc_full = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark/pubchem_candidates.parquet",
        columns=["molecule", "scorer_key", "fpnet_score"],
    )
    pc_full = pc_full[pc_full["molecule"].astype(str).isin(np_mids)]
    parent_stats = {}
    for m, g in pc_full.groupby("molecule", sort=False):
        v = g.sort_values("fpnet_score", ascending=False).drop_duplicates("scorer_key")["fpnet_score"].to_numpy(dtype=np.float64)
        parent_stats[str(m)] = (float(v.mean()), float(v.std()))

    # ── 2. Score Class-3 VT0 Top-100 ────────────────────────────────────────────────
    vt_path = ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100_fiora_scores.parquet"
    vt_df = pd.read_parquet(vt_path)
    vt_sp_df = pd.read_parquet(ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100_specs.parquet")
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    H_MASS = 1.007276466621
    mol_mw = {}
    for m, s in vt_df[vt_df["is_truth"] == 1][["molecule_id", "smiles"]].drop_duplicates().itertuples(index=False):
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            mol_mw[str(m)] = Descriptors.ExactMolWt(mol)
    prec_fixed = []
    for r in vt_sp_df.itertuples(index=False):
        pmz = float(r.precursor_mz)
        if not np.isfinite(pmz) or pmz <= 10.0:
            mw = mol_mw.get(str(r.molecule_id), np.nan)
            ad = str(r.adduct)
            pmz = mw + H_MASS if ad == "[M+H]+" else (mw - H_MASS if ad == "[M-H]-" else pmz)
        prec_fixed.append(pmz)
    vt_sp_df["precursor_mz"] = prec_fixed
    # Map `ce_ev` -> `collision_energy_ev` (fallback [20, 40, 60] for NaN) & `ms2_intensities` -> `ms2_normalized_intensities`
    ce_fixed = []
    for ce in vt_sp_df["ce_ev"]:
        try:
            cv = float(ce)
            ce_fixed.append([cv] if (np.isfinite(cv) and 1.0 < cv <= 100.0) else [20.0, 40.0, 60.0])
        except (TypeError, ValueError):
            ce_fixed.append([20.0, 40.0, 60.0])
    vt_sp_df["collision_energy_ev"] = ce_fixed
    vt_sp_df["ms2_normalized_intensities"] = vt_sp_df["ms2_intensities"]

    vt_mids = set(vt_df["molecule_id"].astype(str).unique())
    vt_specs = _build_stepped_specs_by_mid(vt_sp_df, vt_mids)
    vt_cands = {str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist())) for m, g in vt_df.groupby("molecule_id", sort=False) if str(m) in vt_specs}
    vs_ep2, vs_ep5, st_vt = score_dual_fiora_stepped(b_ep2, b_ep5, vt_specs, vt_cands, batch_size=256, num_workers=10, log_prefix="[VT0-S1337]")
    vt_df["fiora_cd1337_ep2"] = [vs_ep2.get(str(m), {}).get(str(s), np.nan) for m, s in zip(vt_df["molecule_id"], vt_df["smiles"])]
    vt_df["fiora_cd1337_ep5"] = [vs_ep5.get(str(m), {}).get(str(s), np.nan) for m, s in zip(vt_df["molecule_id"], vt_df["smiles"])]
    vt_df.to_parquet(vt_path, index=False)

    # ── 3. Summarize correlations & paired marginal diversity ───────────────────────
    m_np = np.isfinite(np_df["fiora_cd_step"]) & np.isfinite(np_df["fiora_cd1337_ep5"])
    corr_np_42_1337 = float(np.corrcoef(np_df.loc[m_np, "fiora_cd_step"], np_df.loc[m_np, "fiora_cd1337_ep5"])[0, 1])
    corr_np_fr_42 = float(np.corrcoef(np_df.loc[m_np, "fiora_fr_step"], np_df.loc[m_np, "fiora_cd_step"])[0, 1])

    out: dict = {
        "corr_np250_fr_vs_cd42": round(corr_np_fr_42, 4),
        "corr_np250_cd42_vs_cd1337_ep5": round(corr_np_42_1337, 4),
        "np250": {},
        "vt0": {},
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"\n=== CORRELATIONS (NP250, n={int(m_np.sum())}) ===")
    print(f"  Frozen vs ColdSeed42 = {corr_np_fr_42:.4f} | ColdSeed42 vs ColdSeed1337(ep5) = {corr_np_42_1337:.4f}")

    print("\n=== NP250 TOP-100 (ParentFP + RawFI/0.15, w=0.08/0.08) ===")
    for pmode in ("real", "all_zero", "truth_zero"):
        rr_base, r25_base = eval_np250_mode(np_df, parent_stats, pmode, "BASE")
        rr_42, r25_42 = eval_np250_mode(np_df, parent_stats, pmode, "fiora_cd_step")
        rr_1337_e2, _ = eval_np250_mode(np_df, parent_stats, pmode, "fiora_cd1337_ep2")
        rr_1337_e5, r25_1337_e5 = eval_np250_mode(np_df, parent_stats, pmode, "fiora_cd1337_ep5")
        rr_ens, r25_ens = eval_np250_mode(np_df, parent_stats, pmode, "fiora_cd_step", "fiora_cd1337_ep5")
        rec = {
            "base_mrr": round(float(rr_base.mean()), 5),
            "cd42_vs_base": paired_boot(rr_42, rr_base),
            "cd1337_ep2_vs_base": paired_boot(rr_1337_e2, rr_base),
            "cd1337_ep5_vs_base": paired_boot(rr_1337_e5, rr_base),
            "ens_42_1337ep5_vs_cd42": paired_boot(rr_ens, rr_42),
            "r25": {"base": round(float(r25_base.mean()), 4), "cd42": round(float(r25_42.mean()), 4), "cd1337_ep5": round(float(r25_1337_e5.mean()), 4), "ens": round(float(r25_ens.mean()), 4)},
        }
        out["np250"][pmode] = rec
        print(
            f"  {pmode:10s} | base={rr_base.mean():.4f} | cd42={rr_42.mean():.4f} ({rr_42.mean()-rr_base.mean():+.4f}) "
            f"| cd1337_ep2={rr_1337_e2.mean():.4f} | cd1337_ep5={rr_1337_e5.mean():.4f} ({rr_1337_e5.mean()-rr_base.mean():+.4f}) "
            f"| 2seed_ens={rr_ens.mean():.4f} (vs cd42: {rec['ens_42_1337ep5_vs_cd42']['delta']:+.5f}, CI [{rec['ens_42_1337ep5_vs_cd42']['ci_lo']:+.5f}, {rec['ens_42_1337ep5_vs_cd42']['ci_hi']:+.5f}], p={rec['ens_42_1337ep5_vs_cd42']['p_gt0']:.3f})"
        )

    print("\n=== CLASS-3 VT0 TOP-100 (+0.35*zs(Fr) + 0.35*zs(TM)) ===")
    cd42_col = "fiora_cd"
    for label, sub in [
        ("ALL_350", vt_df),
        ("TRUE_CLASS3_pc0", vt_df[vt_df["truth_pc"] == 0]),
        ("CLASS2_pc1", vt_df[vt_df["truth_pc"] == 1]),
        ("VALID_CE_21", vt_df[vt_df["has_ce"] == 1]),
    ]:
        rr_b, r8_b, r25_b = eval_vt0_subset(sub, "BASE")
        rr_42, r8_42, r25_42 = eval_vt0_subset(sub, cd42_col)
        rr_e5, r8_e5, r25_e5 = eval_vt0_subset(sub, "fiora_cd1337_ep5")
        rr_en, r8_en, r25_en = eval_vt0_subset(sub, cd42_col, "fiora_cd1337_ep5")
        b_vs = paired_boot(rr_en, rr_42)
        out["vt0"][label] = {
            "n": int(len(rr_b)),
            "base": round(float(rr_b.mean()), 5),
            "cd42": round(float(rr_42.mean()), 5),
            "cd1337_ep5": round(float(rr_e5.mean()), 5),
            "ens_42_1337ep5": round(float(rr_en.mean()), 5),
            "ens_vs_cd42": b_vs,
        }
        print(
            f"  {label:16s} (N={len(rr_b):3d}) | base={rr_b.mean():.4f} | cd42={rr_42.mean():.4f} ({rr_42.mean()-rr_b.mean():+.4f}) "
            f"| cd1337_ep5={rr_e5.mean():.4f} ({rr_e5.mean()-rr_b.mean():+.4f}) "
            f"| 2seed_ens={rr_en.mean():.4f} (vs cd42: {b_vs['delta']:+.5f}, CI [{b_vs['ci_lo']:+.5f}, {b_vs['ci_hi']:+.5f}], p={b_vs['p_gt0']:.3f})"
        )

    out_path = ROOT / "experiments/fiora-timstof/cold_decoy_seed1337/marginal_diversity_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
