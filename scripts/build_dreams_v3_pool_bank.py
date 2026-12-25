#!/usr/bin/env python3
"""Build unified structures and DreaMS-v3 exact-mass retrieval banks."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "12")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metric_key_dedup import metric_key  # noqa: E402
from src.train_dreams_msalign_v3 import SetPoolDreaMSNetV3, featurize_smiles_v2  # noqa: E402
from src.train_dreams_msalign_v4_omnirep import SetPoolOmniRepV4, featurize_smiles_v4_omnirep  # noqa: E402


RDLogger.DisableLog("rdApp.*")
DATASETS = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
POOL_META = (
    DATASETS
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "casmi26-v2-pool"
    / "pool_meta.parquet"
)
NP_TABLE = (
    DATASETS
    / "dmitriigluzdov-casmi26-natural-product-knowledge-table"
    / "natural_products.csv"
)
COCO_DIR = (
    DATASETS
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "coconut-casmi26-candidates"
)
UNIFIED = ROOT / "data" / "unified_pool_structures_v1.parquet"
NP_BANK = ROOT / "data" / "dreams_v3_np_bank_fp16.npz"
POOL_BANK = ROOT / "data" / "dreams_v3_pool_bank_fp16.npz"
MODEL_DIR = ROOT / "models" / "dreams_msalign_v3"


def _formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""


def _metric(row: object, smiles: str) -> str:
    for attribute in ("metric_key", "scorer_key", "ik14", "key"):
        value = getattr(row, attribute, None)
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            text = str(value).strip()
            if text and text.lower() != "nan":
                return text[:14]
    return metric_key(smiles) or ""


def build_unified() -> pd.DataFrame:
    pool = pd.read_parquet(POOL_META, columns=["key", "smiles", "formula", "mass"])
    pool = pool.rename(columns={"key": "metric_key"})
    pool["source_bit"] = np.uint8(1)

    natural = pd.read_csv(
        NP_TABLE,
        usecols=["ik14", "scorer_key", "smiles", "formula", "mono_mass"],
    )
    natural["metric_key"] = natural["scorer_key"].fillna(natural["ik14"]).astype(str)
    natural["mass"] = pd.to_numeric(natural["mono_mass"], errors="coerce")
    natural["source_bit"] = np.uint8(2)
    natural = natural[["metric_key", "smiles", "formula", "mass", "source_bit"]]

    with (COCO_DIR / "coco_meta.pkl").open("rb") as handle:
        coco_meta = pickle.load(handle)
    coco = pd.DataFrame(
        {
            "metric_key": np.asarray(coco_meta["keys"]).astype(str),
            "smiles": np.asarray(coco_meta["smiles"]).astype(str),
            "mass": np.load(COCO_DIR / "coco_mass.npy").astype(np.float64),
        }
    )
    coco["formula"] = coco["smiles"].map(_formula)
    coco["source_bit"] = np.uint8(4)

    frame = pd.concat(
        [
            pool[["metric_key", "smiles", "formula", "mass", "source_bit"]],
            natural,
            coco,
        ],
        ignore_index=True,
    )
    frame["metric_key"] = frame["metric_key"].fillna("").astype(str).str.strip()
    missing = frame["metric_key"].eq("")
    frame.loc[missing, "metric_key"] = frame.loc[missing, "smiles"].map(
        lambda smiles: metric_key(str(smiles)) or ""
    )
    frame["smiles"] = frame["smiles"].fillna("").astype(str)
    frame["formula"] = frame["formula"].fillna("").astype(str)
    frame["mass"] = pd.to_numeric(frame["mass"], errors="coerce")
    frame = frame[
        frame["metric_key"].ne("")
        & frame["smiles"].ne("")
        & frame["mass"].gt(0)
        & np.isfinite(frame["mass"])
    ].copy()
    frame["_pool"] = frame["source_bit"].eq(1).astype(np.uint8)
    frame["_np"] = frame["source_bit"].eq(2).astype(np.uint8)
    frame["_coco"] = frame["source_bit"].eq(4).astype(np.uint8)
    grouped = frame.groupby("metric_key", sort=False)
    unified = grouped[["smiles", "mass", "formula"]].first().reset_index()
    sources = grouped[["_pool", "_np", "_coco"]].max().reset_index()
    unified = unified.merge(sources, on="metric_key", validate="one_to_one")
    unified["src_mask"] = (
        unified["_pool"].to_numpy(np.uint8)
        + 2 * unified["_np"].to_numpy(np.uint8)
        + 4 * unified["_coco"].to_numpy(np.uint8)
    )
    unified = unified[["metric_key", "smiles", "mass", "formula", "src_mask"]]
    unified = unified.sort_values(["mass", "metric_key"], kind="mergesort").reset_index(drop=True)
    UNIFIED.parent.mkdir(parents=True, exist_ok=True)
    unified.to_parquet(UNIFIED, index=False)
    return unified


def _encode_bank(frame: pd.DataFrame, out_path: Path, *, arch: str = "v3", device_str: str = "cuda") -> dict:
    if len(frame) == 0:
        raise ValueError("cannot encode an empty bank")
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    smiles_all = frame["smiles"].astype(str).tolist()
    chunk_size = 4096
    chunks = [smiles_all[i : i + chunk_size] for i in range(0, len(smiles_all), chunk_size)]
    feat_fn = featurize_smiles_v4_omnirep if arch == "v4" else featurize_smiles_v2
    t_fp = time.time()
    print(f"[Bank:{arch}] Featurizing {len(smiles_all):,} structures across 12 workers...", flush=True)
    fps = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for idx, (fp_part, _) in enumerate(ex.map(feat_fn, chunks)):
            fps.append(fp_part)
            if (idx + 1) % 32 == 0:
                print(f"[Bank:{arch}] featurized {min((idx+1)*chunk_size, len(smiles_all)):,}/{len(smiles_all):,} ({time.time()-t_fp:.1f}s)", flush=True)
    fp = np.concatenate(fps, axis=0)
    print(f"[Bank:{arch}] FP matrix ready {fp.shape} in {time.time()-t_fp:.1f}s -> encoding on {device}...", flush=True)

    emb_sum = np.zeros((len(frame), 512), dtype=np.float32)
    m_dir = (ROOT / "models" / "dreams_msalign_v4_omnirep") if arch == "v4" else MODEL_DIR
    for fold in range(5):
        ckpt_name = f"dreams_msalign_v4_omnirep_fold{fold}.pt" if arch == "v4" else f"dreams_msalign_v3_fold{fold}.pt"
        checkpoint = torch.load(m_dir / ckpt_name, map_location=device, weights_only=False)
        model = (SetPoolOmniRepV4() if arch == "v4" else SetPoolDreaMSNetV3()).to(device).eval()
        model.load_state_dict(checkpoint["state_dict"])
        with torch.inference_mode():
            for start in range(0, len(frame), 2048):
                tensor = torch.as_tensor(fp[start : start + 2048].astype(np.float32), device=device)
                emb_sum[start : start + 2048] += model.encode_molecule(tensor).cpu().numpy()
        print(f"[Bank:{arch}] encoded fold {fold} ({len(frame):,} structures)", flush=True)
    emb = emb_sum / 5.0
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = (emb / np.maximum(norms, 1e-8)).astype(np.float16)
    np.savez(
        out_path,
        masses=frame["mass"].to_numpy(np.float32),
        emb_512=emb,
        smiles=frame["smiles"].astype(str).to_numpy(dtype=object),
        metric_keys=frame["metric_key"].astype(str).to_numpy(dtype=object),
        formulas=frame["formula"].astype(str).to_numpy(dtype=object),
        src_mask=frame["src_mask"].to_numpy(np.uint8),
    )
    return {
        "path": str(out_path),
        "arch": arch,
        "structures": int(len(frame)),
        "embedding_shape": list(emb.shape),
        "embedding_dtype": str(emb.dtype),
        "mass_sorted": bool(len(frame) < 2 or np.all(np.diff(frame["mass"].to_numpy()) >= 0)),
        "source_mask_counts": {str(int(k)): int(v) for k, v in frame["src_mask"].value_counts().sort_index().items()},
        "encoder": f"L2norm(mean(5-fold {'SetPoolOmniRepV4' if arch=='v4' else 'SetPoolDreaMSNetV3'}.encode_molecule))",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["np_only", "full", "table_only"], default="np_only")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--arch", choices=["v3", "v4"], default="v4")
    args = parser.parse_args()
    started = time.time()
    unified = pd.read_parquet(UNIFIED) if UNIFIED.is_file() else build_unified()
    print(f"[Bank] unified={len(unified):,}, mass={unified.mass.min():.4f}..{unified.mass.max():.4f}", flush=True)
    summary = {
        "unified": str(UNIFIED),
        "unified_rows": int(len(unified)),
        "unique_metric_keys": int(unified["metric_key"].nunique()),
        "mass_sorted": bool(np.all(np.diff(unified["mass"].to_numpy()) >= 0)),
        "source_mask_counts": {str(int(k)): int(v) for k, v in unified["src_mask"].value_counts().sort_index().items()},
    }
    if args.mode == "np_only":
        np_frame = unified[unified["src_mask"].to_numpy(np.uint8) & 2 != 0].reset_index(drop=True)
        out_p = ROOT / "data" / f"dreams_{args.arch}_np_bank_fp16.npz"
        summary["np_bank"] = _encode_bank(np_frame, out_p, arch=args.arch, device_str=args.device)
    elif args.mode == "full":
        out_p = ROOT / "data" / f"dreams_{args.arch}_pool_bank_fp16.npz"
        summary["pool_bank"] = _encode_bank(unified, out_p, arch=args.arch, device_str=args.device)
    summary["elapsed_seconds"] = round(time.time() - started, 3)
    manifest = ROOT / "experiments" / "wave4-retrieval" / f"bank_build_summary_{args.arch}_{args.mode}.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
