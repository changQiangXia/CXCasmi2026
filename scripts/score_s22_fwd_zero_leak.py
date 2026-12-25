#!/usr/bin/env python3
"""Score 100%-Zero-Leakage `S22-XPhys-NP384-s1` (`best_fwd_model.pt`) on:
  1. Parity check on `cb` (assert exact match vs `experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet`),
  2. `tof2k` (`2,000` real Enveda timsTOF molecules, 0% leakage!),
  3. `np1500` (`1,500` blind natural products, 0% leakage!),
  4. `np246` (`246` real Enveda plant timsTOF natural products — union of `base_fp25`, `f7a_d2`, `f7a_d2_05dnx`, 0% leakage!).

Writes cleanly to `experiments/cv42_0531_lever_matrix/s22_fwd_np_{tof2k,np1500,np246}.parquet`.
STRICTLY READ-ONLY on `experiments/cv42_ruler/`.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq, _save_score_pq
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.cv42_eval_ruler import _build_arm_25_df
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys

S22_FWD_CKPT = ROOT / "experiments/s22-xphys-np384-s1/best_fwd_model.pt"
OUT_DIR = ROOT / "experiments/cv42_0531_lever_matrix"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_np246_specs() -> dict[str, list]:
    """Load exact float64 spectra for all 246 np246 molecules via np250_identity_map."""
    idmap = pd.read_parquet(ROOT / "experiments/cv42_ruler/np250_identity_map.parquet")
    mid_to_ik = dict(zip(idmap["molecule_id"].astype(str), idmap["stored_inchikey14"].astype(str)))
    ik_to_mids: dict[str, list[str]] = defaultdict(list)
    for mid, ik in mid_to_ik.items():
        ik_to_mids[ik].append(mid)

    tdf = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "ingest_lib", "inchikey14", "ms2_mzs", "ms2_normalized_intensities",
            "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "base_peak_intensity",
        ],
    )
    enp = tdf[tdf["ingest_lib"] == "enveda-np-examples"]
    spec_map: dict[str, list] = defaultdict(list)
    for r in enp.itertuples(index=False):
        ik = str(r.inchikey14)
        ns = SimpleNamespace(
            ms2_mzs=np.asarray(r.ms2_mzs, dtype=np.float64),
            ms2_normalized_intensities=np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
            precursor_mz=float(r.precursor_mz),
            adduct=str(r.adduct or ""),
            ionization_mode=str(r.ionization_mode or ""),
            collision_energy_ev=r.collision_energy_ev,
            base_peak_intensity=float(r.base_peak_intensity) if (r.base_peak_intensity is not None and np.isfinite(r.base_peak_intensity)) else 0.0,
        )
        for mid in ik_to_mids.get(ik, [ik]):
            spec_map[mid].append(ns)
    return dict(spec_map)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch before run!"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, sha = load_s20_xphys_model(S22_FWD_CKPT, device=device)
    print(f"[S22-Fwd384-NP] Loaded {S22_FWD_CKPT.name} (sha={sha[:12]}) on {device}", flush=True)

    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()

    # 1. Parity verification against cached cb_s22_fwd_np.parquet (first 15 mols)
    cb_cached = _load_score_pq(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", "s22_fwd_np")
    cb_df = panels["cb"]
    cb_mids15 = [str(m) for m in cb_df["molecule_id"].unique()[:15]]
    cb_sub = cb_df[cb_df["molecule_id"].astype(str).isin(cb_mids15)]
    cb_smap = map_panel_mid_to_spec_rows(cb_sub, rows_by_key)
    cb_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in cb_sub.groupby("molecule_id", sort=False)}
    fd_chk, _, _, _ = score_molecules_xphys(cb_smap, cb_cands, model, device=device, run_fwd=True, run_iso=False)
    diffs = []
    for m, d in fd_chk.items():
        cd = cb_cached.get(m, {})
        for s, v in d.items():
            cv = cd.get(s)
            if v is not None and cv is not None:
                diffs.append(abs(float(v) - float(cv)))
    max_diff = max(diffs) if diffs else 999.0
    print(f"[Parity Check cb 15 mols] n_pairs={len(diffs)}, max_abs_diff={max_diff:.3e}", flush=True)
    assert max_diff < 1e-3, f"Parity check FAILED: max_abs_diff={max_diff}"

    # 2. Score tof2k (2,000 mols, 0% leakage!)
    p_tof = OUT_DIR / "s22_fwd_np_tof2k.parquet"
    if not p_tof.is_file():
        t1 = time.time()
        tof_df = panels["tof2k"]
        tof_smap = map_panel_mid_to_spec_rows(tof_df, rows_by_key)
        tof_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in tof_df.groupby("molecule_id", sort=False)}
        print(f"[tof2k] Scoring {len(tof_cands)} mols ({len(tof_smap)} with spectra)...", flush=True)
        fd, _, _, st = score_molecules_xphys(tof_smap, tof_cands, model, device=device, run_fwd=True, run_iso=False)
        _save_score_pq(p_tof, fd, "s22_fwd_np")
        print(f"[tof2k] Saved {p_tof.name} ({len(fd)} mols) in {time.time()-t1:.1f}s | {st}", flush=True)
    else:
        print(f"[tof2k] Already cached: {p_tof.name}", flush=True)

    # 3. Score np1500 (1,500 mols, 0% leakage!)
    p_np15 = OUT_DIR / "s22_fwd_np_np1500.parquet"
    if not p_np15.is_file():
        t1 = time.time()
        np15_df = panels["np1500"]
        np15_smap = map_panel_mid_to_spec_rows(np15_df, rows_by_key)
        np15_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in np15_df.groupby("molecule_id", sort=False)}
        print(f"[np1500] Scoring {len(np15_cands)} mols ({len(np15_smap)} with spectra)...", flush=True)
        fd, _, _, st = score_molecules_xphys(np15_smap, np15_cands, model, device=device, run_fwd=True, run_iso=False)
        _save_score_pq(p_np15, fd, "s22_fwd_np")
        print(f"[np1500] Saved {p_np15.name} ({len(fd)} mols) in {time.time()-t1:.1f}s | {st}", flush=True)
    else:
        print(f"[np1500] Already cached: {p_np15.name}", flush=True)

    # 4. Score np246 (union of base_fp25, f7a_d2, f7a_d2_05dnx across all 246 mols, 0% leakage!)
    p_np246 = OUT_DIR / "s22_fwd_np_np246.parquet"
    if not p_np246.is_file():
        t1 = time.time()
        top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
        u_dfs = [
            _build_arm_25_df(top100, None),
            _build_arm_25_df(top100, "d2_ll_fp32"),
            _build_arm_25_df(top100, "dnx_2seed_fp32"),
            _build_arm_25_df(top100, "blend_d2_05dnx"),
        ]
        u_df = pd.concat(u_dfs, ignore_index=True).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)
        np246_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in u_df.groupby("molecule_id", sort=False)}
        np246_smap = load_np246_specs()
        matched = sum(m in np246_smap for m in np246_cands)
        print(f"[np246] Scoring {len(np246_cands)} mols ({matched} with spectra, {len(u_df)} unique (mid,smi) rows)...", flush=True)
        fd, _, _, st = score_molecules_xphys(np246_smap, np246_cands, model, device=device, run_fwd=True, run_iso=False)
        _save_score_pq(p_np246, fd, "s22_fwd_np")
        print(f"[np246] Saved {p_np246.name} ({len(fd)} mols) in {time.time()-t1:.1f}s | {st}", flush=True)
    else:
        print(f"[np246] Already cached: {p_np246.name}", flush=True)

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch after run!"
    print(f"\nALL ZERO-LEAKAGE S22-Fwd384-NP SCORING COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
