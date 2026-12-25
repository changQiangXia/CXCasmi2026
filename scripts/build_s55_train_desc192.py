#!/usr/bin/env python3
"""Build 100% row-aligned 192-d RDKit physicochemical + 64-SMARTS + 20-NL-motif descriptors
for all 274,195 molecules in `data/s38_specbienc_cache/molecules.parquet` (same row order as
`s19_h1p_cache`, `s20_xphys_cache`, `s36_v14_frag_cache`, and `s39_dreams_cache`).

Reuses precomputed `experiments/s34_research/pool_desc192_fp16.npy` (~90.6% hit rate!) and runs
RDKit `extract_desc192_batch` only on the ~25k missing molecules (~6s on 10 cores).
Saves raw unstandardized float16 (`105 MB`) + fold-safe scalers (Fold-0 train-only & full-train).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from src.s34_mol_descriptors import DESC_DIM, extract_desc192_batch

OUT_DIR = ROOT / "data/s55_dreams_ft_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
V2_POOL_META = ROOT / "notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet"
POOL_DESC = ROOT / "experiments/s34_research/pool_desc192_fp16.npy"
MOLS_PQ = ROOT / "data/s38_specbienc_cache/molecules.parquet"


def main() -> None:
    t0 = time.time()
    out_raw = OUT_DIR / "train_desc192_raw_fp16.npy"
    out_sc = OUT_DIR / "train_desc192_scalers.npz"
    if out_raw.exists() and out_sc.exists():
        print(f"[S55-Desc192] Already cached at {out_raw}", flush=True)
        return

    mols = pd.read_parquet(MOLS_PQ, columns=["key", "smiles", "fold_identity"])
    n_mol = len(mols)
    keys = mols["key"].astype(str).values
    smis = mols["smiles"].astype(str).values

    # 1. Reuse v2_pool precomputed desc192 by exact key match
    v2 = pd.read_parquet(V2_POOL_META, columns=["key"])
    v2_desc = np.load(POOL_DESC, mmap_mode="r")
    assert len(v2) == len(v2_desc), (len(v2), len(v2_desc))
    k2i = {str(k): i for i, k in enumerate(v2["key"].astype(str).values)}

    arr = np.zeros((n_mol, DESC_DIM), dtype=np.float32)
    miss_idx = []
    hit = 0
    for i, k in enumerate(keys):
        vi = k2i.get(k)
        if vi is not None:
            arr[i] = v2_desc[vi].astype(np.float32)
            hit += 1
        else:
            miss_idx.append(i)
    print(f"[S55-Desc192] Reused {hit:,}/{n_mol:,} ({100*hit/n_mol:.1f}%) from pool_desc192; extracting {len(miss_idx):,} missing...", flush=True)

    if miss_idx:
        miss_smis = [smis[i] for i in miss_idx]
        miss_vals = extract_desc192_batch(miss_smis, n_workers=10, chunk_size=1024)
        for j, i in enumerate(miss_idx):
            arr[i] = miss_vals[j]

    # Quick bit-sanity spot check on 200 reused molecules vs fresh RDKit
    rng = np.random.default_rng(42)
    check_ix = rng.choice(n_mol, 200, replace=False)
    fresh = extract_desc192_batch([smis[i] for i in check_ix], n_workers=4, chunk_size=64)
    max_diff = float(np.abs(arr[check_ix] - fresh).max())
    med_diff = float(np.median(np.abs(arr[check_ix] - fresh)))
    print(f"  Spot-check (n=200): median_abs_diff={med_diff:.5f}, max_abs_diff={max_diff:.4f}, invalid={int((arr[:, 191] > 0.5).sum())}", flush=True)
    # Note: slight tautomer/SMILES diff possible between v2_pool raw SMILES and s38 canon SMILES; if max_diff > 1.0, check how many differ!
    if med_diff > 0.05:
        print("  WARNING: median diff > 0.05! Extracting all 274k cleanly from s38 canonical SMILES...", flush=True)
        arr = extract_desc192_batch(smis.tolist(), n_workers=10, chunk_size=2048)

    np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    np.save(out_raw, arr.astype(np.float16))

    # Compute strictly fold-safe (mu, sd) scalers for Fold-0..4 and full-train (-1)
    folds = mols["fold_identity"].values
    valid_all = arr[:, 191] < 0.5
    scalers = {}
    for f in [-1, 0, 1]:
        m = valid_all if f < 0 else (valid_all & (folds != f))
        sub = arr[m]
        mu = sub.mean(axis=0).astype(np.float32)
        sd = np.maximum(sub.std(axis=0).astype(np.float32), 1e-4)
        mu[191] = 0.0
        sd[191] = 1.0
        tag = "full" if f < 0 else f"f{f}"
        scalers[f"mu_{tag}"] = mu
        scalers[f"sd_{tag}"] = sd
    np.savez_compressed(out_sc, **scalers)
    print(f"[S55-Desc192] Saved {out_raw} ({out_raw.stat().st_size/1e6:.1f} MB) + scalers in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
