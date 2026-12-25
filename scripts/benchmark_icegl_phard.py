#!/usr/bin/env python3
"""Benchmark local pretrained ICEBERG & GLACIER on P_HARD (500 clean Enveda-180 timsTOF hard isomers).

Saves per-(molecule_id, smiles) scores to `experiments/pretrained-wheels-bench/phard_icegl_preds.parquet`
and prints standalone MRR, correlation matrix, and incremental ensemble lift over our existing families.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
ICE_PKG = DS / "ahmedberatozer-casmi26-iceberg"
GL_PKG = DS / "ahmedberatozer-casmi26-glacier"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
W5_DIR = ROOT / "data/wave5_165m"
OUT_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ICE_PKG))
sys.path.insert(0, str(GL_PKG))
import fuse as ice_fuse
import gl_fuse


def main() -> None:
    t0 = time.time()
    hi = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
    hi["rawpeak_flare_v2_120"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
    sp = pd.read_parquet(HARD_DIR / "hardiso_timstof500_spec_idx.parquet")
    peaks_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")

    # Build runner items strictly for positive [M+H]+ / [M+Na]+ covered spectra (exact AS355 policy)
    spec_by_mid: dict[str, list[dict]] = {}
    for r in sp.itertuples(index=False):
        mode = str(r.ionization_mode)
        adduct = str(r.adduct)
        if not (mode == "positive" and adduct in ("[M+H]+", "[M+Na]+")):
            continue
        si = int(r.spec_idx)
        plen = int(r.peaks_len)
        mz_arr = peaks_mz[si, :plen].astype(np.float64)
        it_arr = peaks_int[si, :plen].astype(np.float64)
        valid = np.isfinite(mz_arr) & np.isfinite(it_arr) & (it_arr > 0)
        if not np.any(valid):
            continue
        ce_val = float(r.ce_mean) if np.isfinite(r.ce_mean) else None
        spec_by_mid.setdefault(str(r.molecule_id), []).append(
            dict(
                mz=mz_arr[valid].tolist(),
                it=it_arr[valid].tolist(),
                prec=float(r.precursor_mz),
                adduct=adduct,
                mode=mode,
                instrument=str(r.instrument_type),
                ce_ev=([ce_val] if ce_val is not None else None),
                ce_orig=(str(ce_val) if ce_val is not None else None),
                ce_units="eV",
            )
        )

    items = []
    for mid, g in hi.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        slist = spec_by_mid.get(mid_s, [])
        if not slist:
            continue
        cands = list(dict.fromkeys(g["smiles"].astype(str).tolist()))
        items.append(dict(mid=mid_s, spectra=slist, cands=cands))

    print(f"[P_HARD] Built {len(items)}/500 covered positive-mode molecules ({sum(len(x['cands']) for x in items)} pairs) in {time.time()-t0:.1f}s", flush=True)

    work = OUT_DIR / "icegl_phard_work"
    site = OUT_DIR / "icegl_site"
    t1 = time.time()
    ice_out = ice_fuse.run_ice(
        str(ICE_PKG), items, workdir=str(work / "ice"), device="cuda",
        budget_s=1200.0, site=str(site), python=sys.executable, grace_s=120.0,
    )
    print(f"[ICEBERG] Done in {time.time()-t1:.1f}s | meta: {(work / 'ice/ice_out.json.meta.json').read_text() if (work / 'ice/ice_out.json.meta.json').is_file() else 'missing'}", flush=True)

    t2 = time.time()
    gl_out = gl_fuse.run_gl(
        str(GL_PKG), items, workdir=str(work / "gl"), device="cuda",
        budget_s=1200.0, site=str(site), wheels=str(ICE_PKG / "wheels"), python=sys.executable, grace_s=120.0,
    )
    print(f"[GLACIER] Done in {time.time()-t2:.1f}s | meta: {(work / 'gl/gl_out.json.meta.json').read_text() if (work / 'gl/gl_out.json.meta.json').is_file() else 'missing'}", flush=True)

    ice_vals = np.full(len(hi), np.nan, dtype=np.float32)
    gl_vals = np.full(len(hi), np.nan, dtype=np.float32)
    for i, (mid, smi) in enumerate(zip(hi["molecule_id"].astype(str), hi["smiles"].astype(str))):
        v_i = (ice_out.get(mid) or {}).get(smi) if isinstance(ice_out, dict) else None
        v_g = (gl_out.get(mid) or {}).get(smi) if isinstance(gl_out, dict) else None
        if v_i is not None and np.isfinite(float(v_i)):
            ice_vals[i] = float(v_i)
        if v_g is not None and np.isfinite(float(v_g)):
            gl_vals[i] = float(v_g)

    out_df = hi[["molecule_id", "smiles", "label", "formula", "polarity_stratum", "same_formula_isomer"]].copy()
    out_df["ice"] = ice_vals
    out_df["gl"] = gl_vals
    out_path = OUT_DIR / "phard_icegl_preds.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"Saved -> {out_path} | finite ice={np.isfinite(ice_vals).mean():.3f}, gl={np.isfinite(gl_vals).mean():.3f}", flush=True)

    # Quick evaluation summary on P_HARD
    hi["ice"] = ice_vals
    hi["gl"] = gl_vals
    def eval_col(df_sub, col):
        rrs = []
        for _, g in df_sub.groupby("molecule_id", sort=False):
            g2 = g.sort_values(col, ascending=False, na_position="last", kind="mergesort")
            pos = np.where(g2["label"].to_numpy() == 1)[0]
            rrs.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
        return float(np.mean(rrs)), float(np.mean([r == 1.0 for r in rrs]))

    cov_mids = set(hi.loc[np.isfinite(hi["ice"]) | np.isfinite(hi["gl"]), "molecule_id"])
    hi_cov = hi[hi["molecule_id"].isin(cov_mids)].copy()
    print(f"\n=== P_HARD Standalone MRR (Covered mols N={len(cov_mids)}/500) ===")
    for col in ["fr_score", "base_oof_dreams34", "rawpeak_flare", "rawpeak_flare_v2_120", "ice", "gl"]:
        mrr, r1 = eval_col(hi_cov, col)
        print(f"  {col:24s}: MRR={mrr:.5f} | R1={r1:.4f}")

    # Spearman correlations on finite rows
    print("\n=== Spearman Correlations (finite ICE/GL rows) ===")
    fin = hi_cov[np.isfinite(hi_cov["ice"]) & np.isfinite(hi_cov["gl"])]
    for col in ["fr_score", "base_oof_dreams34", "rawpeak_flare", "rawpeak_flare_v2_120"]:
        r_i = spearmanr(fin["ice"], fin[col], nan_policy="omit").statistic
        r_g = spearmanr(fin["gl"], fin[col], nan_policy="omit").statistic
        print(f"  {col:24s}: rho(ice)={r_i:+.4f} | rho(gl)={r_g:+.4f}")
    print(f"  ice vs gl               : rho={spearmanr(fin['ice'], fin['gl']).statistic:+.4f}")
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
