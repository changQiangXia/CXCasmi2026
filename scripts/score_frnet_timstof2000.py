#!/usr/bin/env python3
"""Score Unlocked FRNet + 12 physical frag_* + drift-calibrated phys_mass_prior_mean on Cohort-timsTOF-2000.

Saves `experiments/clean-eval-v3/cohort_timstof2000_frnet_phys.parquet` (48,289 rows, exact row order matching
`cohort_timstof2000.parquet`) so Stage A Nested-CV Fusion has ALL orthogonal MS2 channels simultaneously!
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
import torch
from sklearn.metrics import roc_auc_score

from scripts.build_cohort_timstof2000 import weighted_mrr_report
from src.smooth_physics import compute_drift_mass_prior_fast
from src.wave3_runtime import _find_asset, _score_fr_smiles_batch

STORE_DIR = ROOT / "data" / "wave5_165m"
TOF_DIR = ROOT / "experiments" / "clean-eval-v3"


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tof_df = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    tof_spec = pd.read_parquet(TOF_DIR / "cohort_timstof2000_spec_idx.parquet")
    meta = pd.read_parquet(STORE_DIR / "meta.parquet")
    peaks_mz = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
    peaks_len = np.load(STORE_DIR / "peaks_len.npy")

    # Build spec_by_mid for FRNet + smooth physics
    spec_by_mid: dict[str, list[dict]] = {}
    for mid, g in tof_spec.groupby("molecule_id", sort=False):
        s_idx = g["spec_idx"].to_numpy(dtype=np.int64)
        lst = []
        for si in s_idx.tolist():
            L = int(peaks_len[si])
            r = meta.iloc[si]
            lst.append(
                {
                    "mz": peaks_mz[si, :L].astype(np.float32),
                    "it": peaks_int[si, :L].astype(np.float32),
                    "adduct": str(r["adduct"]),
                    "mode": -1 if "neg" in str(r["ionization_mode"]).lower() else 1,
                    "prec": float(r["precursor_mz"]),
                    "inst": str(r["instrument_group"]),
                }
            )
        spec_by_mid[str(mid)] = lst

    roots = [
        ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets",
        ROOT / "notebooks" / "public_inc",
        ROOT / "models",
    ]
    fr_ckpt = _find_asset("fr_model.pt", roots, prefer="fr3to25")
    assert fr_ckpt is not None, "fr_model.pt not found!"
    if str(fr_ckpt.parent) not in sys.path:
        sys.path.insert(0, str(fr_ckpt.parent))
    import fragfeat  # type: ignore
    from model import FRNet  # type: ignore

    fragfeat.warmup()
    ck_fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device).eval()
    fr_model.load_state_dict(ck_fr["state"] if isinstance(ck_fr, dict) and "state" in ck_fr else ck_fr)

    N = len(tof_df)
    fr_scores = np.full(N, np.nan, dtype=np.float32)
    glob_mat = np.full((N, len(fragfeat.GLOB_NAMES)), np.nan, dtype=np.float32)
    phys_mass = np.zeros(N, dtype=np.float32)

    mids_done = 0
    for mid, g in tof_df.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        slist = spec_by_mid.get(str(mid), [])
        smis = g["smiles"].astype(str).tolist()
        fs, gm = _score_fr_smiles_batch(fragfeat, fr_model, slist, smis, device)
        fr_scores[idxs] = fs
        glob_mat[idxs] = gm
        # Drift-calibrated continuous Gaussian mass prior (Phase 3 survivor!)
        phys_mass[idxs] = compute_drift_mass_prior_fast(
            g["exact_mass"].to_numpy(dtype=np.float64),
            slist,
        )
        mids_done += 1
        if mids_done % 400 == 0 or mids_done == 2000:
            print(f"  [FRNet+Phys timsTOF-2000] {mids_done}/2000 mols ({time.time()-t0:.1f}s)", flush=True)

    out_df = pd.DataFrame(
        {
            "molecule_id": tof_df["molecule_id"],
            "smiles": tof_df["smiles"],
            "fr_score": fr_scores,
            "phys_mass_prior_mean": phys_mass,
        }
    )
    for gi, gn in enumerate(fragfeat.GLOB_NAMES):
        out_df[f"frag_{gn}"] = glob_mat[:, gi]

    out_p = TOF_DIR / "cohort_timstof2000_frnet_phys.parquet"
    out_df.to_parquet(out_p, index=False)

    tmp = tof_df.copy()
    tmp["fr_score"] = np.nan_to_num(fr_scores, nan=-1e3)
    rep = weighted_mrr_report(tmp, "fr_score")
    valid_frac = float(np.isfinite(fr_scores).mean())
    print(
        json.dumps(
            {
                "saved": str(out_p),
                "rows": N,
                "valid_fr_frac": round(valid_frac, 4),
                "timstof2000_frnet_standalone": rep,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
