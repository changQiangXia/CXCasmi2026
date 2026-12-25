#!/usr/bin/env python3
"""Evaluate exact-mass DreaMS-v3 rescue and Tail-Breakout Gate."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["NUMEXPR_NUM_THREADS"] = "6"
os.environ["NUMBA_NUM_THREADS"] = "6"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clean_eval import evaluate_rankings, paired_compare, per_molecule_metrics
from src.exact_mass_retrieval import ExactMassPoolBank, apply_tail_breakout_lock
from src.train_dreams_msalign_v3 import (
    ADDUCT_TO_ID_V3,
    SetPoolDreaMSNetV3,
    pack_mol_sets_from_arrays,
)
from src.train_wave3_candidates import apply_top_k_tail_lock, compute_tail_spearman


COHORT_B = ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v3.parquet"
COHORT_EMB = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_dreams_embs.npz"
DEFAULT_BANK = ROOT / "data" / "dreams_v3_np_bank_fp16.npz"
OOF = {
    "S3_v3": ROOT / "oof" / "s3_v3_super0521_dreams_oof.parquet",
    "S4_v3": ROOT / "oof" / "s4_v3_pure_ms2_fortress_oof.parquet",
}
MODEL_DIR = ROOT / "models" / "dreams_msalign_v3"
OUT_DIR = ROOT / "experiments" / "wave4-retrieval"
REPORT = OUT_DIR / "report.json"


def _z(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    std = float(numeric.std(ddof=0))
    if not np.isfinite(std) or std <= 1e-12:
        return pd.Series(0.0, index=values.index)
    return ((numeric - numeric.mean()) / std).fillna(0.0)


def _query_embeddings(cohort: pd.DataFrame) -> dict[str, np.ndarray]:
    torch.set_num_threads(6)
    with np.load(COHORT_EMB, allow_pickle=True) as archive:
        embeddings = archive["embeddings"].astype(np.float32)
        ids = archive["ids"].astype(str)
        adducts = archive["adducts"].astype(str)
        modes = archive["modes"].astype(str)
        precursor = archive["precursor_mz"].astype(np.float32)
    ad_ids = np.asarray(
        [ADDUCT_TO_ID_V3.get(value, ADDUCT_TO_ID_V3["OTHER"]) for value in adducts],
        dtype=np.int64,
    )
    mode_values = np.asarray(
        [-1.0 if "neg" in value.lower() else 1.0 for value in modes],
        dtype=np.float32,
    )
    log_mz = (np.log1p(np.maximum(precursor, 0.0)) / 8.0).astype(np.float32)
    unique_ids, p_emb, p_ad, p_md, p_mz, p_mask = pack_mol_sets_from_arrays(
        ids, embeddings, ad_ids, mode_values, log_mz, max_k=16
    )
    accumulated = np.zeros((len(unique_ids), 512), dtype=np.float32)
    for fold in range(5):
        checkpoint = torch.load(
            MODEL_DIR / f"dreams_msalign_v3_fold{fold}.pt",
            map_location="cpu",
            weights_only=False,
        )
        model = SetPoolDreaMSNetV3(
            hidden=int(checkpoint.get("hidden", 768)),
            proj=int(checkpoint.get("proj", 512)),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(unique_ids), 128):
                z, _ = model.encode_spectrum_set(
                    torch.as_tensor(p_emb[start : start + 128]),
                    torch.as_tensor(p_ad[start : start + 128]),
                    torch.as_tensor(p_md[start : start + 128]),
                    torch.as_tensor(p_mz[start : start + 128]),
                    torch.as_tensor(p_mask[start : start + 128]),
                )
                accumulated[start : start + 128] += z.numpy()
    result = {}
    for index, molecule_id in enumerate(unique_ids):
        vector = accumulated[index] / 5.0
        result[molecule_id] = vector / max(float(np.linalg.norm(vector)), 1e-8)
    return result


def _top25_groups(cohort: pd.DataFrame) -> dict[str, set[str]]:
    groups = {}
    for molecule_id, group in cohort.groupby("molecule_id", sort=False):
        groups[str(molecule_id)] = set(
            group.loc[group["baseline_rank"].le(25), "metric_key"].astype(str)
        )
    return groups


def _retrieval_tests(
    cohort: pd.DataFrame,
    bank: ExactMassPoolBank,
    query_emb: dict[str, np.ndarray],
) -> dict:
    groups = _top25_groups(cohort)
    truth = (
        cohort.groupby("molecule_id", sort=False)["true_key"]
        .first()
        .astype(str)
        .to_dict()
    )
    neutral = (
        cohort.groupby("molecule_id", sort=False)["query_neutral_mass"]
        .first()
        .astype(float)
        .to_dict()
    )
    disjoint = (
        cohort.groupby("molecule_id", sort=False)["in_massspecgym"]
        .first()
        .eq(False)
        .to_dict()
    )

    recall_zero = []
    simulated = []
    for molecule_id in groups:
        if molecule_id not in query_emb:
            continue
        true_key = truth[molecule_id]
        if true_key not in bank.key_to_index:
            continue
        true_bank_index = bank.key_to_index[true_key]
        true_bank_mass = float(bank.masses[true_bank_index])
        true_bank_ppm = (true_bank_mass - neutral[molecule_id]) / neutral[molecule_id] * 1e6
        lo = int(np.searchsorted(bank.masses, neutral[molecule_id] * (1.0 - 10e-6), side="left"))
        hi = int(np.searchsorted(bank.masses, neutral[molecule_id] * (1.0 + 10e-6), side="right"))
        mass_window_count = max(0, hi - lo)
        if true_key not in groups[molecule_id]:
            hits = bank.retrieve_exact_mass(
                query_emb[molecule_id],
                neutral[molecule_id],
                ppm_tol=10.0,
                top_k=5000,
                exclude_keys=groups[molecule_id],
            )
            rank = next(
                (index for index, row in enumerate(hits, start=1) if row["metric_key"] == true_key),
                None,
            )
            recall_zero.append(
                {
                    "molecule_id": molecule_id,
                    "true_key": true_key,
                    "exact_mass_rank": rank,
                    "rescued_at_25": bool(rank is not None and rank <= 25),
                    "window_candidates_scanned": len(hits),
                    "true_key_bank_ppm": round(true_bank_ppm, 6),
                    "mass_window_bank_candidates": mass_window_count,
                }
            )
        if not disjoint[molecule_id]:
            continue
        exclude = set(groups[molecule_id])
        exclude.discard(true_key)
        hits = bank.retrieve_exact_mass(
            query_emb[molecule_id],
            neutral[molecule_id],
            ppm_tol=10.0,
            top_k=30,
            exclude_keys=exclude,
        )
        rank = next(
            (index for index, row in enumerate(hits, start=1) if row["metric_key"] == true_key),
            None,
        )
        simulated.append(
            {
                "molecule_id": molecule_id,
                "true_key": true_key,
                "rank": rank,
                "hit5": bool(rank is not None and rank <= 5),
                "hit10": bool(rank is not None and rank <= 10),
                "hit25": bool(rank is not None and rank <= 25),
                "rr25": 1.0 / rank if rank is not None and rank <= 25 else 0.0,
                "true_key_bank_ppm": round(true_bank_ppm, 6),
                "mass_window_bank_candidates": mass_window_count,
            }
        )
    rescued = [row for row in simulated if row["hit25"]]
    return {
        "natural_recall_zero": recall_zero,
        "simulated_miss": {
            "n_molecules": len(simulated),
            "rescue_recall_at_5": round(float(np.mean([row["hit5"] for row in simulated])), 6)
            if simulated
            else 0.0,
            "rescue_recall_at_10": round(float(np.mean([row["hit10"] for row in simulated])), 6)
            if simulated
            else 0.0,
            "rescue_recall_at_25": round(float(np.mean([row["hit25"] for row in simulated])), 6)
            if simulated
            else 0.0,
            "conditional_rescued_mrr": round(
                float(np.mean([1.0 / row["rank"] for row in rescued])), 6
            )
            if rescued
            else 0.0,
            "unconditional_rescued_mrr": round(
                float(np.mean([row["rr25"] for row in simulated])), 6
            )
            if simulated
            else 0.0,
            "rows": simulated,
        },
    }


def _r1_drops(df: pd.DataFrame, score: np.ndarray) -> int:
    work = df[["molecule_id", "baseline_rank", "label"]].copy()
    work["score"] = score
    drops = 0
    for _, group in work.groupby("molecule_id", sort=False):
        ordered = group.sort_values(["score", "baseline_rank"], ascending=[False, True])
        base_ordered = group.sort_values("baseline_rank")
        drops += int(base_ordered.iloc[0]["label"] == 1 and ordered.iloc[0]["label"] != 1)
    return drops


def _tail_tests(cohort: pd.DataFrame) -> dict:
    joined = cohort[
        ["molecule_id", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym", "library_max", "base_score", "dreams_v3_cos", "fr_score"]
    ].copy()
    joined["dreams_z"] = joined.groupby("molecule_id", sort=False)["dreams_v3_cos"].transform(_z)
    joined["fr_z"] = joined.groupby("molecule_id", sort=False)["fr_score"].transform(_z)
    report = {}
    configs = {
        "S3_v3": {"base_weight": 0.35, "top_k": 10, "guard_tau": 0.90},
        "S4_v3": {"base_weight": 0.25, "top_k": 10, "guard_tau": 0.90},
    }
    for name, path in OOF.items():
        oof = pd.read_parquet(path)
        frame = oof.merge(
            joined[["molecule_id", "metric_key", "dreams_z", "fr_z"]],
            on=["molecule_id", "metric_key"],
            how="left",
            validate="one_to_one",
        )
        frame[["dreams_z", "fr_z"]] = frame[["dreams_z", "fr_z"]].fillna(0.0)
        cfg = configs[name]
        raw = frame["oof_raw_3fam"].to_numpy(np.float64)
        static = apply_top_k_tail_lock(frame, raw, **cfg)
        gate = apply_tail_breakout_lock(
            frame,
            raw,
            frame["dreams_z"].to_numpy(np.float64),
            frame["fr_z"].to_numpy(np.float64),
            **cfg,
        )
        static_work = frame.copy()
        gate_work = frame.copy()
        static_work["score"] = static
        gate_work["score"] = gate
        static_eval = evaluate_rankings(static_work, "score", formula_col="formula")
        gate_eval = evaluate_rankings(gate_work, "score", formula_col="formula")
        static_mol = per_molecule_metrics(static_work, "score", formula_col="formula")
        gate_mol = per_molecule_metrics(gate_work, "score", formula_col="formula")
        difference = paired_compare(static_mol, gate_mol, seed=42)
        events = []
        for molecule_id, group in frame.groupby("molecule_id", sort=False):
            local = group.index.to_numpy()
            changed = not np.array_equal(
                np.lexsort((group["baseline_rank"].to_numpy(), -static[local])),
                np.lexsort((group["baseline_rank"].to_numpy(), -gate[local])),
            )
            if not changed:
                continue
            eligible = group[
                group["baseline_rank"].between(11, 25)
                & group["dreams_z"].ge(1.80)
                & group["fr_z"].ge(1.50)
                & group["library_max"].lt(0.90)
            ]
            static_order = group.assign(_s=static[group.index.to_numpy()]).sort_values(
                ["_s", "baseline_rank"], ascending=[False, True]
            )
            gate_order = group.assign(_s=gate[group.index.to_numpy()]).sort_values(
                ["_s", "baseline_rank"], ascending=[False, True]
            )
            events.append(
                {
                    "molecule_id": molecule_id,
                    "eligible_keys": eligible["metric_key"].astype(str).tolist(),
                    "static_top5": static_order["metric_key"].head(5).astype(str).tolist(),
                    "gate_top5": gate_order["metric_key"].head(5).astype(str).tolist(),
                    "static_rank1": str(static_order.iloc[0]["metric_key"]),
                    "gate_rank1": str(gate_order.iloc[0]["metric_key"]),
                }
            )
        report[name] = {
            "config": cfg,
            "static": {
                "all": static_eval["all"],
                "msg_disjoint": static_eval["msg_disjoint"],
                "sp_6_25": compute_tail_spearman(frame, static, min_rank=6),
                "r1_drops": _r1_drops(frame, static),
            },
            "breakout": {
                "all": gate_eval["all"],
                "msg_disjoint": gate_eval["msg_disjoint"],
                "sp_6_25": compute_tail_spearman(frame, gate, min_rank=6),
                "r1_drops": _r1_drops(frame, gate),
            },
            "breakout_vs_static": difference,
            "changed_molecules": events,
            "specific_checks": {
                key: next((event for event in events if event["molecule_id"] == key), None)
                for key in ["holdout_JESZJTCJLJORHV", "holdout_YILKZADAWNUTTB"]
            },
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", default=str(DEFAULT_BANK))
    args = parser.parse_args()
    started = time.time()
    cohort = pd.read_parquet(COHORT_B).reset_index(drop=True)
    bank = ExactMassPoolBank(args.bank)
    query_emb = _query_embeddings(cohort)
    retrieval = _retrieval_tests(cohort, bank, query_emb)
    tail = _tail_tests(cohort)
    report = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "bank": {
            "path": str(Path(args.bank)),
            "structures": len(bank.masses),
            "mass_min": float(bank.masses.min()),
            "mass_max": float(bank.masses.max()),
            "embedding_shape": list(bank.emb_512.shape),
            "embedding_dtype": str(bank.emb_512.dtype),
        },
        "query_embeddings": {
            "molecules": len(query_emb),
            "encoder": "mean(5-fold SetPoolDreaMSNetV3 spectrum-set embeddings)",
        },
        "retrieval": retrieval,
        "tail_breakout": tail,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
