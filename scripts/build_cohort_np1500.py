#!/usr/bin/env python3
"""Build the isomorphic 1,500-molecule natural-product Wave-3 benchmark."""

from __future__ import annotations

import json
import math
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
import pyarrow as pa
import pyarrow.dataset as ds
import torch
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adduct_physics import (  # noqa: E402
    build_adduct_physics_features,
    extract_mol_ionization_profile,
    neutral_mass_from_adduct,
)
from src.clean_eval import per_molecule_metrics, summarize_metrics  # noqa: E402
from src.metric_key_dedup import deduplicate_and_backfill, metric_key  # noqa: E402
from src.s1_s2_v2_runtime import (  # noqa: E402
    ADDUCT_TO_ID,
    _DreaMSAlignNetV2,
    _build_spec_dict,
    _featurize_smiles_v2_rt,
    _lookup_bioprior_v2,
    _score_fr_smiles_batch,
)


DATASETS_DIR = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
NP_NPZ = ROOT / "data" / "np_clean_dreams_embs_v1.npz"
TRAIN_PARQUET = ROOT / "input" / "train.parquet"
POOL_PARQUET = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "casmi26-v2-pool"
    / "pool_meta.parquet"
)
FR_DIR = DATASETS_DIR / "taeyangg4-casmi26-fr3to25-clean"
DREAMS_MODEL_DIR = ROOT / "models" / "dreams_msalign_v2"
COHORT_B = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_full_channels.parquet"
MSG_KEYS = ROOT / "splits" / "massspecgym_metric_keys.parquet"
OUT_DIR = ROOT / "experiments" / "clean-eval-v2"
COHORT_OUT = OUT_DIR / "cohort_np1500.parquet"
DREAMS_OUT = OUT_DIR / "cohort_np1500_dreams_embs.npz"
SUMMARY_OUT = OUT_DIR / "summary.json"


def _load_np_assets() -> dict[str, np.ndarray]:
    with np.load(NP_NPZ, allow_pickle=True) as archive:
        return {name: archive[name] for name in archive.files}


def _sample_candidates(
    assets: dict[str, np.ndarray],
    pool_keys: set[str],
    blocked_keys: set[str],
) -> tuple[list[str], dict[str, dict], pd.DataFrame]:
    frame = pd.DataFrame(
        {
            "scorer_key": assets["scorer_key"].astype(str),
            "ionization_mode": assets["ionization_mode"].astype(str),
            "fold": assets["fold_scaffold"].astype(int),
        }
    )
    profile = frame.groupby("scorer_key", sort=False).agg(
        fold=("fold", "first"),
        n_spectra=("ionization_mode", "size"),
        modes=("ionization_mode", lambda values: tuple(sorted(set(values)))),
    )
    profile["dual_mode"] = profile["modes"].map(lambda x: "positive" in x and "negative" in x)
    profile["multi_single"] = (~profile["dual_mode"]) & profile["n_spectra"].ge(2)
    eligible = profile[
        profile.index.isin(pool_keys)
        & ~profile.index.isin(blocked_keys)
        & profile["fold"].between(0, 4)
    ].copy()
    rng = np.random.default_rng(2026)
    buffers: dict[int, dict[str, list[str]]] = {}
    for fold in range(5):
        fold_frame = eligible[eligible["fold"].eq(fold)]
        categories = {
            "dual": fold_frame.index[fold_frame["dual_mode"]].to_numpy(dtype=object),
            "multi_single": fold_frame.index[fold_frame["multi_single"]].to_numpy(dtype=object),
            "single": fold_frame.index[
                (~fold_frame["dual_mode"]) & (~fold_frame["multi_single"])
            ].to_numpy(dtype=object),
        }
        buffers[fold] = {}
        for category, values in categories.items():
            order = np.asarray(sorted(values.tolist()), dtype=object)
            order = order[rng.permutation(len(order))]
            buffers[fold][category] = order.tolist()
    oversampled = [
        key
        for fold in range(5)
        for category, budget in (("dual", 190), ("multi_single", 105), ("single", 105))
        for key in buffers[fold][category][:budget]
    ]
    return oversampled, buffers, eligible


def _train_rows_for_keys(keys: list[str]) -> pd.DataFrame:
    columns = [
        "inchikey14",
        "normalized_smiles",
        "ionization_mode",
        "adduct",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "num_peaks",
        "base_peak_intensity",
    ]
    dataset = ds.dataset(TRAIN_PARQUET, format="parquet")
    table = dataset.to_table(columns=columns, filter=ds.field("inchikey14").isin(keys))
    frame = table.to_pandas()
    frame["precursor_mz_3"] = frame["precursor_mz"].round(3)
    return frame


def _complete_sampling(
    assets: dict[str, np.ndarray],
    buffers: dict[int, dict[str, list[str]]],
    train_rows: pd.DataFrame,
) -> tuple[list[str], pd.DataFrame, dict[str, int]]:
    np_meta = pd.DataFrame(
        {
            "row": np.arange(len(assets["scorer_key"])),
            "key": assets["scorer_key"].astype(str),
            "adduct": assets["adduct"].astype(str),
            "mode": assets["ionization_mode"].astype(str),
            "pm3": np.round(assets["precursor_mz"].astype(float), 3),
            "fold": assets["fold_scaffold"].astype(int),
        }
    )
    np_meta["spectrum_seq"] = np_meta.groupby(
        ["key", "adduct", "mode", "pm3"], sort=False
    ).cumcount()
    np_meta = np_meta[np_meta["key"].isin(set(train_rows["inchikey14"].astype(str)))]
    train_meta = train_rows.rename(columns={"inchikey14": "key", "ionization_mode": "mode"})
    train_meta["spectrum_seq"] = train_meta.groupby(
        ["key", "adduct", "mode", "precursor_mz_3"], sort=False
    ).cumcount()
    available = set(
        map(
            tuple,
            train_meta[["key", "adduct", "mode", "precursor_mz_3", "spectrum_seq"]]
            .astype(str)
            .itertuples(index=False, name=None),
        )
    )
    row_keys = np_meta.groupby("key", sort=False)["row"].apply(list).to_dict()
    complete = set()
    for key, rows in row_keys.items():
        tuples = map(
            tuple,
            np_meta.loc[rows, ["key", "adduct", "mode", "pm3", "spectrum_seq"]]
            .astype(str)
            .itertuples(index=False, name=None),
        )
        if all(item in available for item in tuples):
            complete.add(key)

    selected: list[str] = []
    category_counts = {"dual": 0, "multi_single": 0, "single": 0}
    targets = {"dual": 150, "multi_single": 75, "single": 75}
    for fold in range(5):
        for category, target in targets.items():
            added = 0
            for key in buffers[fold][category]:
                if key not in complete:
                    continue
                selected.append(key)
                added += 1
                category_counts[category] += 1
                if added >= target:
                    break
            if added != target:
                raise RuntimeError(
                    f"fold {fold} category {category}: only {added}/{target} complete molecules"
                )
    if len(selected) != 1500:
        raise RuntimeError(f"expected 1500 molecules, got {len(selected)}")
    selected_rows = np_meta[np_meta["key"].isin(selected)].copy()
    return selected, selected_rows, category_counts


def _join_real_spectra(
    selected_rows: pd.DataFrame,
    train_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    np_rows = selected_rows.rename(columns={"pm3": "precursor_mz_3"}).copy()
    train_rows = train_rows.copy()
    train_rows["_train_row"] = np.arange(len(train_rows))
    train_rows["spectrum_seq"] = train_rows.groupby(
        ["inchikey14", "adduct", "ionization_mode", "precursor_mz_3"], sort=False
    ).cumcount()
    matched = np_rows.merge(
        train_rows,
        left_on=["key", "adduct", "mode", "precursor_mz_3", "spectrum_seq"],
        right_on=[
            "inchikey14",
            "adduct",
            "ionization_mode",
            "precursor_mz_3",
            "spectrum_seq",
        ],
        how="left",
        suffixes=("", "_train"),
        validate="many_to_one",
    )
    if matched["_train_row"].isna().any():
        missing = int(matched["_train_row"].isna().sum())
        raise RuntimeError(f"real spectrum join missing {missing} rows")
    matched["_train_row"] = matched["_train_row"].astype(int)
    spectra = train_rows.loc[matched["_train_row"].unique()].copy()
    spectra = spectra.rename(columns={"inchikey14": "molecule_id"})
    return matched.sort_values("row").reset_index(drop=True), spectra.reset_index(drop=True)


def _pool_row_lookup(pool: pd.DataFrame) -> dict[str, int]:
    return {str(key): int(position) for position, key in enumerate(pool["key"].astype(str))}


def _build_candidates(
    selected: list[str],
    fold_by_key: dict[str, int],
    pool: pd.DataFrame,
    blocked: set[str],
) -> pd.DataFrame:
    pool_key_to_pos = _pool_row_lookup(pool)
    missing_truth = [key for key in selected if key not in pool_key_to_pos]
    if missing_truth:
        raise RuntimeError(f"truth keys absent from pool: {missing_truth[:5]}")
    order = np.argsort(pool["mass"].to_numpy(dtype=float), kind="mergesort")
    masses = pool["mass"].to_numpy(dtype=float)[order]
    rows = []
    for molecule_number, key in enumerate(selected, start=1):
        true_pos = pool_key_to_pos[key]
        true_row = pool.iloc[true_pos]
        neutral = float(true_row["mass"])
        lo = int(np.searchsorted(masses, neutral * (1.0 - 10e-6), side="left"))
        hi = int(np.searchsorted(masses, neutral * (1.0 + 10e-6), side="right"))
        window_positions = order[lo:hi]
        if true_pos not in window_positions:
            window_positions = np.unique(np.concatenate([[true_pos], window_positions]))
        window = pool.iloc[window_positions].copy()
        window["abs_ppm"] = (window["mass"] - neutral).abs() / neutral * 1e6
        window["same_formula"] = window["formula"].astype(str).eq(str(true_row["formula"]))
        window = window.sort_values(
            ["same_formula", "abs_ppm", "key"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        true_smiles = str(true_row["smiles"])
        true_metric = metric_key(true_smiles)
        if not true_metric or true_metric in blocked:
            raise RuntimeError(f"truth candidate missing for {key}")
        pairs = [(true_smiles, true_metric)]
        seen = {true_metric}
        for smiles in window["smiles"].astype(str).tolist():
            if smiles == true_smiles or len(pairs) >= 25:
                continue
            candidate_metric = metric_key(smiles)
            if not candidate_metric or candidate_metric in seen or candidate_metric in blocked:
                continue
            seen.add(candidate_metric)
            pairs.append((smiles, candidate_metric))
            if len(pairs) >= 25:
                break

        # Map each retained SMILES back to its real pool row.
        by_smiles = {
            str(row.smiles): row
            for row in window.itertuples(index=False)
        }
        by_smiles[true_smiles] = true_row
        for rank, (smiles, metric) in enumerate(pairs, start=1):
            pool_row = by_smiles[smiles]
            label = int(metric == true_metric)
            rows.append(
                {
                    "molecule_id": key,
                    "true_key": key,
                    "smiles": smiles,
                    "metric_key": metric,
                    "raw_pool_key": str(pool_row.key),
                    "formula": str(pool_row.formula),
                    "exact_mass": float(pool_row.mass),
                    "baseline_rank": rank,
                    "label": label,
                    "fold": int(fold_by_key[key]),
                    "query_neutral_mass": neutral,
                    "cand_mass_ppm": (float(pool_row.mass) - neutral) / neutral * 1e6,
                    "cand_abs_ppm_cal": abs((float(pool_row.mass) - neutral) / neutral * 1e6),
                    "in_massspecgym": False,
                }
            )
        if molecule_number % 250 == 0:
            print(f"[NP1500] candidates {molecule_number}/{len(selected)}", flush=True)
    frame = pd.DataFrame(rows)
    if frame.groupby("molecule_id")["label"].sum().ne(1).any():
        raise RuntimeError("candidate groups must contain exactly one truth")
    if frame.groupby("molecule_id")["metric_key"].nunique().ne(
        frame.groupby("molecule_id").size()
    ).any():
        raise RuntimeError("metric-key dedup failed")
    return frame


def _dreams_v2_scores(
    cand: pd.DataFrame,
    matched_np: pd.DataFrame,
    assets: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, dict]:
    torch.set_num_threads(6)
    cos_all = np.full(len(cand), np.nan, dtype=np.float32)
    fp_all = np.full(len(cand), np.nan, dtype=np.float32)
    fold_usage = {}
    for fold in range(5):
        cand_fold = cand.index[cand["fold"].eq(fold)].to_numpy()
        spectra_fold = matched_np[matched_np["fold"].eq(fold)]
        checkpoint = DREAMS_MODEL_DIR / f"dreams_msalign_v2_fold{fold}.pt"
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if list(ck["adduct_vocab"]) != list(ADDUCT_TO_ID):
            raise RuntimeError("DreaMS adduct vocabulary mismatch")
        model = _DreaMSAlignNetV2(hidden=int(ck["hidden"]), proj=int(ck["proj"]))
        model.load_state_dict(ck["state_dict"])
        model.eval()
        unique_smiles = cand.loc[cand_fold, "smiles"].astype(str).drop_duplicates().tolist()
        raw_fp = _featurize_smiles_v2_rt(unique_smiles)
        candidate_binary = np.concatenate(
            [
                (raw_fp[:, :2048] > 0.0).astype(np.float32),
                (raw_fp[:, 4096:4263] > 0.0).astype(np.float32),
            ],
            axis=1,
        )
        with torch.inference_mode():
            candidate_z = []
            for start in range(0, len(raw_fp), 512):
                candidate_z.append(
                    model.encode_molecule(
                        torch.as_tensor(raw_fp[start : start + 512], dtype=torch.float32)
                    ).numpy()
                )
            candidate_z = np.concatenate(candidate_z, axis=0)
            embeddings = torch.as_tensor(
                assets["embeddings"][spectra_fold["row"].to_numpy()].astype(np.float32)
            )
            adduct_ids = torch.as_tensor(
                [ADDUCT_TO_ID.get(str(value), ADDUCT_TO_ID["OTHER"]) for value in spectra_fold["adduct"]],
                dtype=torch.long,
            )
            modes = torch.as_tensor(
                [-1.0 if "neg" in str(value).lower() else 1.0 for value in spectra_fold["mode"]],
                dtype=torch.float32,
            )
            log_mz = torch.as_tensor(
                np.log1p(np.maximum(spectra_fold["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0
            )
            spectrum_z, fp_logits = model.encode_spectrum(embeddings, adduct_ids, modes, log_mz)
            spectrum_z = spectrum_z.numpy()
            spectrum_prob = torch.sigmoid(fp_logits).numpy()

        query_z, query_fp = {}, {}
        for key in spectra_fold["key"].unique():
            mask = spectra_fold["key"].to_numpy(dtype=str) == key
            vector = spectrum_z[mask].mean(axis=0)
            query_z[str(key)] = vector / max(float(np.linalg.norm(vector)), 1e-8)
            query_fp[str(key)] = np.clip(spectrum_prob[mask].mean(axis=0), 1e-5, 1 - 1e-5)
        candidate_idx = {smiles: i for i, smiles in enumerate(unique_smiles)}
        for row_index in cand_fold:
            key = str(cand.at[row_index, "molecule_id"])
            smiles = str(cand.at[row_index, "smiles"])
            k = candidate_idx[smiles]
            cos_all[row_index] = float(np.dot(query_z[key], candidate_z[k]))
            probability = query_fp[key]
            target = candidate_binary[k]
            intersection = float(np.dot(probability, target))
            fp_all[row_index] = intersection / max(float(probability.sum() + target.sum() - intersection), 1e-6)
        fold_usage[str(fold)] = {
            "molecules": int(cand.loc[cand_fold, "molecule_id"].nunique()),
            "spectra": int(len(spectra_fold)),
            "checkpoint": str(checkpoint),
        }
    combined = (
        pd.Series(cos_all, index=cand.index)
        .groupby(cand["molecule_id"], sort=False)
        .transform(lambda values: (values - values.mean()) / max(float(values.std(ddof=0)), 1e-6))
        + 0.35
        * pd.Series(fp_all, index=cand.index)
        .groupby(cand["molecule_id"], sort=False)
        .transform(lambda values: (values - values.mean()) / max(float(values.std(ddof=0)), 1e-6))
    ).to_numpy(dtype=np.float32)
    return cos_all, fp_all, {"combined": combined, "fold_usage": fold_usage}


def _frnet_scores(cand: pd.DataFrame, spectra: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if str(FR_DIR) not in sys.path:
        sys.path.insert(0, str(FR_DIR))
    import fragfeat
    from model import FRNet

    fragfeat.warmup()
    torch.set_num_threads(6)
    checkpoint = torch.load(FR_DIR / "fr_model.pt", map_location="cpu", weights_only=False)
    model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False)
    model.load_state_dict(checkpoint["state"] if isinstance(checkpoint, dict) and "state" in checkpoint else checkpoint)
    model.eval()
    spec_by_mid = _build_spec_dict(spectra)
    fr = np.zeros(len(cand), dtype=np.float32)
    glob = np.zeros((len(cand), len(fragfeat.GLOB_NAMES)), dtype=np.float32)
    valid = np.zeros(len(cand), dtype=np.int8)
    for number, (mid, group) in enumerate(cand.groupby("molecule_id", sort=False), start=1):
        idx = group.index.to_numpy()
        values, globals_ = _score_fr_smiles_batch(
            fragfeat,
            model,
            spec_by_mid.get(str(mid), []),
            group["smiles"].astype(str).tolist(),
            torch.device("cpu"),
        )
        good = np.isfinite(values)
        fr[idx] = np.where(good, values, 0.0)
        glob[idx] = np.where(np.isfinite(globals_), globals_, 0.0)
        valid[idx] = good.astype(np.int8)
        if number % 150 == 0:
            print(f"[NP1500] FRNet {number}/{cand['molecule_id'].nunique()}", flush=True)
    return fr, glob, list(fragfeat.GLOB_NAMES), valid


def _rank_auc(cand: pd.DataFrame, score_column: str) -> tuple[float, float, dict]:
    work = cand[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["score"] = pd.to_numeric(cand[score_column], errors="coerce").fillna(-1e12)
    mol = per_molecule_metrics(
        work, "score", formula_col="formula", tie_break_col="baseline_rank"
    )
    summary = summarize_metrics(mol)
    finite = np.isfinite(pd.to_numeric(cand[score_column], errors="coerce").to_numpy())
    auc = float(roc_auc_score(cand.loc[finite, "label"], cand.loc[finite, score_column]))
    return float(summary["mrr25"]), auc, summary


def main() -> None:
    started = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    assets = _load_np_assets()
    pool = pd.read_parquet(POOL_PARQUET)
    pool["key"] = pool["key"].astype(str)
    msg_keys = set(pd.read_parquet(MSG_KEYS)["metric_key"].astype(str))
    cohort_b_keys = set(pd.read_parquet(COHORT_B, columns=["metric_key"])["metric_key"].astype(str))
    blocked = msg_keys | cohort_b_keys
    oversampled, buffers, eligible = _sample_candidates(assets, set(pool["key"]), blocked)
    print(
        f"[NP1500] eligible={len(eligible):,}; oversampled={len(oversampled):,}",
        flush=True,
    )
    train_buffer = _train_rows_for_keys(oversampled)
    selected, selected_rows, category_counts = _complete_sampling(assets, buffers, train_buffer)
    matched_np, selected_spectra = _join_real_spectra(selected_rows, train_buffer)
    fold_by_key = selected_rows.drop_duplicates("key").set_index("key")["fold"].astype(int).to_dict()
    cand = _build_candidates(selected, fold_by_key, pool, blocked)
    cand = cand.reset_index(drop=True)
    cand["base_score"] = 1.0 / (cand["baseline_rank"] + 1.0)

    measured_neutral = (
        selected_spectra.assign(
            neutral=[
                neutral_mass_from_adduct(mz, adduct)
                for mz, adduct in zip(selected_spectra["precursor_mz"], selected_spectra["adduct"])
            ]
        )
        .groupby("molecule_id")["neutral"]
        .median()
    )
    cand["query_neutral_mass"] = cand["molecule_id"].map(measured_neutral).fillna(
        cand["query_neutral_mass"]
    )
    cand["cand_mass_ppm"] = (
        (cand["exact_mass"] - cand["query_neutral_mass"])
        / cand["query_neutral_mass"].clip(lower=1.0)
        * 1e6
    )
    cand["cand_abs_ppm_cal"] = cand["cand_mass_ppm"].abs()

    dreams_cos, dreams_fp, dreams_pack = _dreams_v2_scores(cand, matched_np, assets)
    cand["dreams_v2_cos"] = dreams_cos
    cand["dreams_v2_fp"] = dreams_fp
    cand["dreams_v2_comb"] = dreams_pack["combined"]

    fr_score, fr_glob, fr_names, fr_valid = _frnet_scores(cand, selected_spectra)
    cand["fr_score"] = fr_score
    cand["fr_valid"] = fr_valid
    for index, name in enumerate(fr_names):
        cand[f"frag_{name}"] = fr_glob[:, index]

    cand["processed"] = True
    cand["library_max"] = np.nan
    cand["proxy_gl"] = 0
    cand["ice"] = np.nan
    cand["gl"] = np.nan
    cand = _lookup_bioprior_v2(cand, [DATASETS_DIR])
    profile = extract_mol_ionization_profile(selected_spectra)
    cand["n_spectra"] = cand["molecule_id"].map(profile["n_spectra"]).astype(int)
    cand["n_adducts"] = cand["molecule_id"].map(profile["n_adducts"]).astype(int)
    query_iqr = (
        selected_spectra.assign(
            neutral=[
                neutral_mass_from_adduct(mz, adduct)
                for mz, adduct in zip(selected_spectra["precursor_mz"], selected_spectra["adduct"])
            ]
        )
        .groupby("molecule_id")["neutral"]
        .agg(lambda values: (values.quantile(0.75) - values.quantile(0.25)) / max(values.median(), 1.0) * 1e6)
    )
    cand["query_mass_iqr_ppm"] = cand["molecule_id"].map(query_iqr).fillna(0.0)
    adduct = build_adduct_physics_features(cand, selected_spectra)
    for column in adduct.columns:
        cand[column] = adduct[column].to_numpy()

    numeric_fill = [
        "fr_score",
        *[column for column in cand.columns if column.startswith("frag_")],
        "dreams_v2_cos",
        "dreams_v2_fp",
        "dreams_v2_comb",
        *[column for column in cand.columns if column.startswith("adduct_")],
        *[column for column in cand.columns if column.startswith("bio_")],
        "query_neutral_mass",
        "query_mass_iqr_ppm",
        "cand_mass_ppm",
        "cand_abs_ppm_cal",
    ]
    cand[numeric_fill] = cand[numeric_fill].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    forbidden_overlap = set(cand["metric_key"]) & blocked
    if forbidden_overlap:
        raise RuntimeError(f"blocked candidate overlap: {len(forbidden_overlap)}")
    cand.to_parquet(COHORT_OUT, index=False)

    selected_np = matched_np.sort_values("row").reset_index(drop=True)
    embeddings = assets["embeddings"][selected_np["row"].to_numpy()]
    np.savez_compressed(
        DREAMS_OUT,
        embeddings=embeddings,
        ids=selected_np["key"].astype(str).to_numpy(),
        adducts=selected_np["adduct"].astype(str).to_numpy(),
        modes=selected_np["mode"].astype(str).to_numpy(),
        precursor_mz=selected_np["precursor_mz"].to_numpy(dtype=np.float32),
        fold=selected_np["fold"].to_numpy(dtype=np.int8),
    )

    dreams_mrr, dreams_auc, dreams_metrics = _rank_auc(cand, "dreams_v2_cos")
    fr_mrr, fr_auc, fr_metrics = _rank_auc(cand, "fr_score")
    adduct_mrr, adduct_auc, adduct_metrics = _rank_auc(cand, "adduct_smarts_total_compat")
    recall25 = float(
        cand.groupby("molecule_id")["label"].max().mean()
    )
    summary = {
        "n_mols": int(cand["molecule_id"].nunique()),
        "n_rows": int(len(cand)),
        "fold_molecule_counts": cand.groupby("fold")["molecule_id"].nunique().to_dict(),
        "sampling_categories": category_counts,
        "n_spectra": int(len(selected_np)),
        "n_dual_mode_molecules": int(
            cand.groupby("molecule_id")["has_dual_mode"].first().sum()
        ),
        "n_multi_spectrum_single_mode": int(
            cand.groupby("molecule_id")
            .agg(n_spectra=("n_spectra", "first"), dual=("has_dual_mode", "first"))
            .query("n_spectra >= 2 and dual == 0")
            .shape[0]
        ),
        "recall25": recall25,
        "dreams_v2_oof_mrr25": dreams_mrr,
        "dreams_v2_oof_auc": dreams_auc,
        "dreams_v2_metrics": dreams_metrics,
        "fr_score_mrr25": fr_mrr,
        "fr_score_auc": fr_auc,
        "fr_score_metrics": fr_metrics,
        "fr_valid_fraction": float(cand["fr_valid"].mean()),
        "adduct_physics_mrr25": adduct_mrr,
        "adduct_physics_auc": adduct_auc,
        "adduct_physics_metrics": adduct_metrics,
        "bio_origin_median": float(cand["bio_origin"].median()),
        "bio_origin_mean": float(cand["bio_origin"].mean()),
        "cohort_b_key_overlap": int(cand["metric_key"].isin(cohort_b_keys).sum()),
        "massspecgym_key_overlap": int(cand["metric_key"].isin(msg_keys).sum()),
        "dreams_fold_usage": dreams_pack["fold_usage"],
        "candidate_size_distribution": cand.groupby("molecule_id").size().value_counts().sort_index().to_dict(),
        "files": {
            "cohort": str(COHORT_OUT),
            "dreams_embeddings": str(DREAMS_OUT),
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
