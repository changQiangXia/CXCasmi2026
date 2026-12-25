#!/usr/bin/env python3
"""Embed up to 3 diverse spectra per unique non-enveda-180 natural-product structure
using DreaMS on RTX 4080 32GB (strictly excluding MassSpecGym & Cohort B structures).

Output: data/np_clean_dreams_embs_v1.npz (~280 MB float16 embeddings + metadata).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

DATASETS_DIR = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
DREAMS_DIR = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
)
STRUCTURES_FOLDS_PATH = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
    / "casmi26-identity-disjoint-validation-folds"
    / "structures.parquet"
)
TRAIN_PARQUET = ROOT / "input" / "train.parquet"
OUT_NPZ = ROOT / "data" / "np_clean_dreams_embs_v1.npz"


def main(max_per_structure: int = 3, batch_size: int = 512) -> None:
    t0 = time.time()
    print("[NP-DreaMS] Selecting clean non-enveda-180 spectra (excl MassSpecGym & Cohort B)...", flush=True)
    msg_keys = set(pd.read_parquet(ROOT / "splits" / "massspecgym_metric_keys.parquet")["metric_key"].astype(str))
    cb_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet")["true_key"].astype(str))
    exclude = msg_keys | cb_keys

    ext = pd.read_parquet(STRUCTURES_FOLDS_PATH, columns=["inchikey14", "scorer_key", "fold_scaffold"])
    ik_to_scorer = dict(zip(ext["inchikey14"].astype(str), ext["scorer_key"].astype(str)))
    sk_to_fold = dict(zip(ext["scorer_key"].astype(str), ext["fold_scaffold"].astype(int)))

    # Read metadata columns first to filter cheaply before loading peak arrays
    meta = pd.read_parquet(
        TRAIN_PARQUET,
        columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz", "num_peaks"],
    )
    meta["row_idx"] = np.arange(len(meta), dtype=np.int64)
    sub = meta[(meta["ingest_lib"] != "enveda-180") & (meta["num_peaks"] >= 3)].copy()
    sub["scorer_key"] = sub["inchikey14"].astype(str).map(lambda k: ik_to_scorer.get(k, k))
    sub = sub[(~sub["scorer_key"].isin(exclude)) & (~sub["inchikey14"].astype(str).isin(exclude))]
    sub["fold_scaffold"] = sub["scorer_key"].map(lambda k: sk_to_fold.get(k, -1)).astype(np.int8)
    sub = sub[sub["fold_scaffold"] >= 0]

    # Sample up to max_per_structure diverse spectra per scorer_key (prioritizing distinct ionization_mode & adduct)
    sub = sub.sort_values(["scorer_key", "ionization_mode", "adduct", "num_peaks"], ascending=[True, True, True, False])
    sub["_rank_in_mode"] = sub.groupby(["scorer_key", "ionization_mode"]).cumcount()
    sub = sub.sort_values(["scorer_key", "_rank_in_mode", "num_peaks"], ascending=[True, True, False])
    sub = sub.groupby("scorer_key", sort=False).head(max_per_structure).reset_index(drop=True)
    selected_rows = set(sub["row_idx"].tolist())
    print(
        f"[NP-DreaMS] Selected {len(sub):,} spectra across {sub['scorer_key'].nunique():,} clean NP structures "
        f"(pos={(sub['ionization_mode']=='positive').sum():,}, neg={(sub['ionization_mode']=='negative').sum():,}) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )

    # Stream train.parquet row-groups to extract peaks for selected_rows only (low RAM & fast)
    import pyarrow.parquet as pq

    if str(DREAMS_DIR) not in sys.path:
        sys.path.insert(0, str(DREAMS_DIR))
    import dreams_minimal_model as dmm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=device)
    model.eval()

    pf = pq.ParquetFile(TRAIN_PARQUET)
    row_offset = 0
    out_embs = []
    out_row_idx = []
    t1 = time.time()
    buf_x = []
    buf_r = []

    def _flush_buf():
        if not buf_x:
            return
        x = np.stack(buf_x, axis=0)
        with torch.inference_mode():
            emb = dmm.embed_preprocessed(model, x)
        assert np.isfinite(emb).all(), "Non-finite DreaMS embedding detected!"
        out_embs.append(np.clip(emb, -65000.0, 65000.0).astype(np.float16))
        out_row_idx.append(np.asarray(buf_r, dtype=np.int64))
        buf_x.clear()
        buf_r.clear()

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
        n_rg = len(tbl)
        local_idx = [i for i in range(n_rg) if (row_offset + i) in selected_rows]
        if local_idx:
            pmzs = tbl["precursor_mz"].to_pylist()
            mzs_col = tbl["ms2_mzs"].to_pylist()
            its_col = tbl["ms2_normalized_intensities"].to_pylist()
            for i in local_idx:
                mz = np.asarray(mzs_col[i], dtype=np.float32)
                it = np.asarray(its_col[i], dtype=np.float32)
                buf_x.append(dmm.preprocess_spectrum(mz, it, float(pmzs[i])))
                buf_r.append(row_offset + i)
                if len(buf_x) >= batch_size:
                    _flush_buf()
        row_offset += n_rg
        if (rg + 1) % 3 == 0 or (rg + 1) == pf.num_row_groups:
            done_n = sum(len(a) for a in out_row_idx) + len(buf_r)
            print(f"[NP-DreaMS] Row group {rg+1}/{pf.num_row_groups} | embedded={done_n:,}/{len(sub):,} ({time.time()-t1:.1f}s)", flush=True)
    _flush_buf()

    emb_all = np.concatenate(out_embs, axis=0)
    ridx_all = np.concatenate(out_row_idx, axis=0)
    sub_indexed = sub.set_index("row_idx").loc[ridx_all].reset_index()

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        embeddings=emb_all,
        scorer_key=sub_indexed["scorer_key"].astype(str).to_numpy(),
        smiles=sub_indexed["normalized_smiles"].astype(str).to_numpy(),
        adduct=sub_indexed["adduct"].astype(str).to_numpy(),
        ionization_mode=sub_indexed["ionization_mode"].astype(str).to_numpy(),
        precursor_mz=sub_indexed["precursor_mz"].to_numpy(dtype=np.float32),
        fold_scaffold=sub_indexed["fold_scaffold"].to_numpy(dtype=np.int8),
        ingest_lib=sub_indexed["ingest_lib"].astype(str).to_numpy(),
    )
    print(f"[NP-DreaMS DONE] Saved {emb_all.shape} ({OUT_NPZ.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
