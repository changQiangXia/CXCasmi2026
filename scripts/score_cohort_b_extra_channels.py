#!/usr/bin/env python3
"""Score Cohort B (120 molecules x 25 candidates) with unlocked FRNet (Ranks 1-25),
zero-leak physical fragment features (fragfeat.py), cross-adduct mass accuracy,
and DreaMS query spectrum embeddings (also for Cohort A 250 NP molecules).
"""

from __future__ import annotations

import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
FR_DIR = DATASETS_DIR / "taeyangg4-casmi26-fr3to25-clean"
DREAMS_DIR = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
)
CATALOGUE_PANEL_TEST = (
    DATASETS_DIR
    / "sanpier-catalogue-experiment-saner"
    / "catalogue_replay_checkpoint"
    / "panel"
    / "test.parquet"
)
TRAIN_PARQUET = ROOT / "input" / "train.parquet"
OUT_DIR = ROOT / "experiments" / "clean-eval-v1"

# Adduct neutral-mass offsets: M = precursor_mz - offset
ADDUCT_OFFSETS = {
    "[M+H]+": 1.0072764668,
    "[M+NH4]+": 18.03437413,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.0072764668,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}


def estimate_neutral_mass(spec_df: pd.DataFrame) -> dict[str, tuple[float, float, int]]:
    """Return {molecule_id: (median_neutral_mass, iqr_ppm, n_adduct_estimates)}."""
    out: dict[str, tuple[float, float, int]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        masses = []
        for row in g.itertuples(index=False):
            ad = str(getattr(row, "adduct", ""))
            off = ADDUCT_OFFSETS.get(ad)
            if off is not None and math.isfinite(float(row.precursor_mz)):
                masses.append(float(row.precursor_mz) - off)
        if masses:
            arr = np.asarray(masses, dtype=float)
            med = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) > 1 else 0.0
            iqr_ppm = (iqr / max(med, 1.0)) * 1e6
            out[str(mid)] = (med, iqr_ppm, len(masses))
        else:
            out[str(mid)] = (float("nan"), float("nan"), 0)
    return out


def _featurize_mol_group(args):
    mid, spectra_list, smiles_list = args
    if str(FR_DIR) not in sys.path:
        sys.path.insert(0, str(FR_DIR))
    import fragfeat

    spec = fragfeat.merge_spectra(spectra_list)
    if spec is None or len(spec["mz"]) < 3:
        return mid, [None] * len(smiles_list)
    qtab = fragfeat.query_table(spec)
    feats = [fragfeat.featurize(spec, qtab, s) for s in smiles_list]
    return mid, feats


def score_frnet_and_fragfeat(cb: pd.DataFrame, spec_df: pd.DataFrame) -> pd.DataFrame:
    t0 = time.time()
    if str(FR_DIR) not in sys.path:
        sys.path.insert(0, str(FR_DIR))
    import fragfeat
    from model import FRNet

    fragfeat.warmup()

    # Build per-molecule spectrum lists
    spec_by_mid: dict[str, list[dict]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        lst = []
        for row in g.itertuples(index=False):
            mode_str = str(getattr(row, "ionization_mode", "positive")).lower()
            mode = -1 if "neg" in mode_str else 1
            lst.append(
                dict(
                    mz=row.ms2_mzs,
                    it=row.ms2_normalized_intensities,
                    adduct=str(row.adduct),
                    mode=mode,
                    prec=float(row.precursor_mz),
                )
            )
        spec_by_mid[str(mid)] = lst

    tasks = []
    mol_order = []
    for mid, g in cb.groupby("molecule_id", sort=False):
        g_sorted = g.sort_values("baseline_rank", kind="stable")
        tasks.append((str(mid), spec_by_mid.get(str(mid), []), g_sorted["smiles"].astype(str).tolist()))
        mol_order.append((str(mid), g_sorted.index.to_numpy()))

    print(f"[FRNet] Featurizing {len(cb)} candidates across {len(tasks)} molecules (12 workers)...", flush=True)
    feat_by_mid: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for mid, feats in ex.map(_featurize_mol_group, tasks):
            feat_by_mid[mid] = feats

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(FR_DIR / "fr_model.pt", map_location=device, weights_only=False)
    state = ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else (ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt)
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device)
    fr_model.load_state_dict(state)
    fr_model.eval()

    fr_scores = np.full(len(cb), np.nan, dtype=np.float32)
    glob_mat = np.full((len(cb), len(fragfeat.GLOB_NAMES)), np.nan, dtype=np.float32)

    with torch.inference_mode():
        for mid, row_indices in mol_order:
            feats = feat_by_mid[mid]
            valid_pos = [k for k, f in enumerate(feats) if f is not None]
            if not valid_pos:
                continue
            valid_feats = [feats[k] for k in valid_pos]
            for k, f in zip(valid_pos, valid_feats):
                glob_mat[row_indices[k]] = f["glob_x"]

            # Pack batch for FRNet
            node_cat = np.concatenate([f["node_cat"] for f in valid_feats], axis=0)
            node_x = np.concatenate([f["node_x"] for f in valid_feats], axis=0)
            nn_ = np.array([len(f["node_cat"]) for f in valid_feats], dtype=np.int64)
            node_shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
            edges = np.concatenate(
                [f["edge"].astype(np.int64) + s for f, s in zip(valid_feats, node_shift)], axis=0
            )
            edge_cat = np.concatenate([f["edge_cat"] for f in valid_feats], axis=0)
            edge_x = np.concatenate([f["edge_x"] for f in valid_feats], axis=0)
            P = max(len(f["peak_x"]) for f in valid_feats)
            peak_x = np.zeros((len(valid_feats), P, 7), dtype=np.float32)
            peak_mask = np.zeros((len(valid_feats), P), dtype=bool)
            for j, f in enumerate(valid_feats):
                lp = len(f["peak_x"])
                peak_x[j, :lp] = f["peak_x"]
                peak_mask[j, :lp] = True
            glob_x = np.stack([f["glob_x"] for f in valid_feats], axis=0)
            graph = np.repeat(np.arange(len(valid_feats), dtype=np.int64), nn_)

            batch = dict(
                node_cat=torch.as_tensor(node_cat, dtype=torch.long, device=device),
                node_x=torch.as_tensor(node_x, dtype=torch.float32, device=device),
                edge=torch.as_tensor(edges, dtype=torch.long, device=device),
                edge_cat=torch.as_tensor(edge_cat, dtype=torch.long, device=device),
                edge_x=torch.as_tensor(edge_x, dtype=torch.float32, device=device),
                peak_x=torch.as_tensor(peak_x, dtype=torch.float32, device=device),
                peak_mask=torch.as_tensor(peak_mask, dtype=torch.bool, device=device),
                glob_x=torch.as_tensor(glob_x, dtype=torch.float32, device=device),
                graph=torch.as_tensor(graph, dtype=torch.long, device=device),
                n_graphs=len(valid_feats),
            )
            preds = fr_model(batch).detach().cpu().numpy().astype(np.float32)
            for k, val in zip(valid_pos, preds):
                fr_scores[row_indices[k]] = val

    out = cb.copy()
    out["fr_score"] = fr_scores
    for j, name in enumerate(fragfeat.GLOB_NAMES):
        out[f"frag_{name}"] = glob_mat[:, j]

    # Add cross-adduct neutral mass accuracy
    nm_map = estimate_neutral_mass(spec_df)
    out["query_neutral_mass"] = out["molecule_id"].map(lambda m: nm_map.get(str(m), (float("nan"), 0.0, 0))[0])
    out["query_mass_iqr_ppm"] = out["molecule_id"].map(lambda m: nm_map.get(str(m), (float("nan"), 0.0, 0))[1])
    out["cand_mass_ppm"] = (
        (out["exact_mass"] - out["query_neutral_mass"]) / out["query_neutral_mass"].clip(lower=1.0) * 1e6
    )
    out["cand_abs_ppm_cal"] = (out["cand_mass_ppm"] + 1.5).abs()

    print(
        f"[FRNet] Done in {time.time()-t0:.1f}s; valid fr_score={int(np.isfinite(fr_scores).sum())}/{len(fr_scores)}",
        flush=True,
    )
    return out


def compute_dreams_embeddings(spec_df: pd.DataFrame, out_npz: Path, id_col: str = "molecule_id") -> None:
    t0 = time.time()
    if str(DREAMS_DIR) not in sys.path:
        sys.path.insert(0, str(DREAMS_DIR))
    import dreams_minimal_model as dmm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=device)

    xs = []
    for row in spec_df.itertuples(index=False):
        mzs = np.asarray(row.ms2_mzs, dtype=np.float32)
        its = np.asarray(row.ms2_normalized_intensities, dtype=np.float32)
        xs.append(dmm.preprocess_spectrum(mzs, its, float(row.precursor_mz)))
    x = np.stack(xs, axis=0)
    parts = []
    for i in range(0, len(x), 256):
        parts.append(dmm.embed_preprocessed(model, x[i : i + 256]))
    embs = np.concatenate(parts, axis=0)
    np.savez_compressed(
        out_npz,
        embeddings=embs.astype(np.float32),
        ids=spec_df[id_col].astype(str).to_numpy(),
        adducts=spec_df["adduct"].astype(str).to_numpy(),
        modes=spec_df["ionization_mode"].astype(str).to_numpy(),
        precursor_mz=spec_df["precursor_mz"].to_numpy(dtype=np.float32),
        ce=pd.to_numeric(spec_df.get("collision_energy_ev", np.nan), errors="coerce").to_numpy(dtype=np.float32),
    )
    print(f"[DreaMS] Embedded {len(embs)} spectra -> {out_npz} in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    cb_path = OUT_DIR / "cohort_b_catalogue120.parquet"
    assert cb_path.is_file(), f"Run scripts/run_clean_eval_baseline.py first ({cb_path})"
    cb = pd.read_parquet(cb_path)
    spec_b = pd.read_parquet(CATALOGUE_PANEL_TEST)
    enriched = score_frnet_and_fragfeat(cb, spec_b)
    enriched.to_parquet(OUT_DIR / "cohort_b_enriched.parquet", index=False)
    print(f"[DONE] Saved {OUT_DIR / 'cohort_b_enriched.parquet'} ({enriched.shape})", flush=True)

    compute_dreams_embeddings(spec_b, OUT_DIR / "cohort_b_dreams_embs.npz", id_col="molecule_id")

    # Also embed the 250 enveda-np-examples molecules from train.parquet for Cohort A DreaMS eval
    tr_np = pd.read_parquet(
        TRAIN_PARQUET,
        columns=["ingest_lib", "inchikey14", "adduct", "ionization_mode", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        filters=[("ingest_lib", "==", "enveda-np-examples")],
    )
    compute_dreams_embeddings(tr_np, OUT_DIR / "cohort_a_np250_dreams_embs.npz", id_col="inchikey14")


if __name__ == "__main__":
    main()
