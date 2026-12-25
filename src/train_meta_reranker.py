#!/usr/bin/env python3
"""H2 meta-reranker and H5 spectral-attribution audit for CASMI 2026."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import sys
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clean_eval import (  # noqa: E402
    evaluate_rankings,
    paired_compare,
    per_molecule_metrics,
    summarize_metrics,
    spectral_permutation_audit,
)
from src.isomer_rerank_v2 import rerank_isomers_v2  # noqa: E402


COHORT_B = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet"
COHORT_C_FOLDS = ROOT / "experiments" / "clean-eval-v1" / "cohort_c_sim4500_folds.parquet"
SIM_FPPAIR = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "casmi26-simulated-ranker-rows"
    / "sim_rank_rows_fppair.npz"
)
OUT_DIR = ROOT / "experiments" / "h1-h2-v1"
OOF_C = ROOT / "oof" / "h2_cohort_c_oof.parquet"
OOF_B = ROOT / "oof" / "h1_h2_cohort_b_oof.parquet"
MODEL_DIR = ROOT / "models" / "meta_reranker_v1"


def build_query_relative_features(
    df: pd.DataFrame,
    *,
    group_col: str = "molecule_id",
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Build label-free, within-query features while preserving input order."""
    explicit = feature_cols is not None
    if feature_cols is None:
        hidden = {
            group_col,
            "molecule_id",
            "G",
            "Q",
            "S",
            "Y",
            "label",
            "fold",
            "role",
            "smiles",
            "metric_key",
            "true_key",
            "true_scorer_key",
        }
        feature_cols = [
            col
            for col in df.columns
            if col not in hidden
            and pd.api.types.is_numeric_dtype(df[col])
            and not col.lower().startswith(("true", "label", "target"))
        ]
    if group_col not in df.columns:
        raise ValueError(f"missing group column {group_col!r}")
    if not feature_cols:
        raise ValueError("no numeric feature columns")
    if df.index.has_duplicates:
        raise ValueError("dataframe index must be unique")

    groups = df[group_col]
    blocks: dict[str, pd.Series] = {}
    top3_flags: list[pd.Series] = []
    for col in feature_cols:
        values = pd.to_numeric(df[col], errors="coerce")
        grouped = values.groupby(groups, sort=False)
        mean = grouped.transform("mean")
        std = grouped.transform("std").replace(0, np.nan)
        z = (values - mean) / std
        max_value = grouped.transform("max")
        rank = grouped.rank(method="min", ascending=False)
        reciprocal_rank = 1.0 / (rank + 1.0)

        second_value = grouped.transform(
            lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() >= 2 else s.max()
        )
        second_value = second_value.fillna(max_value)
        blocks[f"qr_{col}_z"] = z
        blocks[f"qr_{col}_diff_max"] = values - max_value
        blocks[f"qr_{col}_recip_rank"] = reciprocal_rank
        blocks[f"qr_{col}_rank_frac"] = rank / grouped.transform("count")
        blocks[f"qr_{col}_missing"] = values.isna().astype(float)
        blocks[f"qr_{col}_top12_margin"] = max_value - second_value
        top3_flags.append((rank <= 3).astype(float))

    top3 = pd.concat(top3_flags, axis=1)
    result = pd.DataFrame(blocks, index=df.index)
    result["qr_channel_top3_consensus"] = top3.mean(axis=1)
    result["qr_channel_top1_count"] = top3.eq(1.0).sum(axis=1).astype(float)
    result["qr_channel_top3_count"] = top3.sum(axis=1)
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if explicit:
        result.attrs["source_feature_cols"] = list(feature_cols)
    return result.astype(np.float32)


def _group_sizes(frame: pd.DataFrame, group_col: str) -> tuple[pd.DataFrame, np.ndarray]:
    ordered = frame.sort_values(group_col, kind="stable")
    sizes = ordered.groupby(group_col, sort=False).size().to_numpy(dtype=np.int32)
    return ordered, sizes


def _train_ranker(
    train: pd.DataFrame,
    features: list[str],
    group_col: str,
    label_col: str,
    *,
    random_state: int,
    estimators: int,
    seed_tag: int,
    early_frame: pd.DataFrame | None = None,
) -> lgb.LGBMRanker:
    ordered, sizes = _group_sizes(train, group_col)
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[25],
        lambdarank_truncation_level=25,
        n_estimators=int(estimators),
        learning_rate=0.06,
        num_leaves=15,
        max_depth=6,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_alpha=0.5,
        reg_lambda=1.0,
        random_state=int(random_state + seed_tag),
        n_jobs=8,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )
    callbacks = []
    eval_set = None
    if early_frame is not None and len(early_frame):
        eval_order, eval_sizes = _group_sizes(early_frame, group_col)
        eval_set = [(eval_order[features], eval_order[label_col])]
        callbacks = [lgb.early_stopping(30, verbose=False)]
    ranker.fit(
        ordered[features],
        ordered[label_col],
        group=sizes,
        eval_set=eval_set,
        eval_group=[eval_sizes] if eval_set is not None else None,
        callbacks=callbacks,
    )
    return ranker


def _score(model: lgb.LGBMRanker, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    return np.asarray(model.predict(frame[features]), dtype=float)


def _metric_for_subset(
    group_metrics: pd.DataFrame,
    meta: pd.DataFrame,
    mask: pd.Series | np.ndarray | None = None,
) -> dict:
    merged = group_metrics.merge(meta, on="G", validate="one_to_one")
    if mask is not None:
        merged = merged.loc[np.asarray(mask, dtype=bool)]
    return summarize_metrics(merged.rename(columns={"G": "molecule_id"}))


def _paired_subset(
    base: pd.DataFrame,
    candidate: pd.DataFrame,
    meta: pd.DataFrame,
    mask: pd.Series | np.ndarray | None = None,
) -> dict:
    base = base.merge(meta, on="G", validate="one_to_one")
    candidate = candidate.merge(meta, on="G", validate="one_to_one")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        base = base.loc[mask]
        candidate = candidate.loc[mask]
    return paired_compare(base.rename(columns={"G": "molecule_id"}), candidate.rename(columns={"G": "molecule_id"}))


def run_cohort_c() -> dict:
    with np.load(SIM_FPPAIR, mmap_mode="r") as archive:
        y = np.asarray(archive["Y"], dtype=np.int8)
        group = np.asarray(archive["G"], dtype=np.int32)
        q = np.asarray(archive["Q"], dtype=np.int8)
        s = np.asarray(archive["S"], dtype=np.int8)
        x = np.asarray(archive["X"], dtype=np.float32)
    feature_cols = [f"x{i:02d}" for i in range(x.shape[1])]
    frame = pd.DataFrame(x, columns=feature_cols)
    frame["Y"] = y
    frame["G"] = group
    frame["Q"] = q
    frame["S"] = s
    fold_map = pd.read_parquet(COHORT_C_FOLDS)
    frame = frame.merge(fold_map[["G", "fold"]], on="G", validate="many_to_one")
    augmented = build_query_relative_features(
        frame, group_col="G", feature_cols=feature_cols
    )
    aug_cols = list(augmented.columns)
    frame = pd.concat([frame, augmented], axis=1)

    oof_base = np.zeros(len(frame), dtype=float)
    oof_aug = np.zeros(len(frame), dtype=float)
    oof_fusion = np.zeros(len(frame), dtype=float)
    for fold in sorted(frame["fold"].unique()):
        train = frame[frame["fold"] != fold]
        valid = frame[frame["fold"] == fold]
        base_model = _train_ranker(
            train, feature_cols, "G", "Y", random_state=42, estimators=60, seed_tag=int(fold)
        )
        aug_model = _train_ranker(
            train, aug_cols, "G", "Y", random_state=42, estimators=80, seed_tag=100 + int(fold)
        )
        valid_base = _score(base_model, valid, feature_cols)
        valid_aug = _score(aug_model, valid, aug_cols)
        train_base = _score(base_model, train, feature_cols)
        train_aug = _score(aug_model, train, aug_cols)
        fusion = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.2, max_iter=500, class_weight="balanced", random_state=42),
        )
        fusion.fit(np.column_stack([train_base, train_aug]), train["Y"].to_numpy())
        valid_fusion = fusion.predict_proba(np.column_stack([valid_base, valid_aug]))[:, 1]
        oof_base[valid.index] = valid_base
        oof_aug[valid.index] = valid_aug
        oof_fusion[valid.index] = valid_fusion

    oof = frame[["G", "Q", "S", "Y", "fold"]].copy()
    oof["base_lgbm_score"] = oof_base
    oof["query_relative_lgbm_score"] = oof_aug
    oof["fusion_score"] = oof_fusion
    OOF_C.parent.mkdir(parents=True, exist_ok=True)
    oof.to_parquet(OOF_C, index=False)

    meta = frame[["G", "Q", "S"]].drop_duplicates("G").reset_index(drop=True)
    base_mol = per_molecule_metrics(frame.assign(score=oof_base), "score", group_col="G", label_col="Y", formula_col=None, tie_break_col=None)
    aug_mol = per_molecule_metrics(frame.assign(score=oof_aug), "score", group_col="G", label_col="Y", formula_col=None, tie_break_col=None)
    fuse_mol = per_molecule_metrics(frame.assign(score=oof_fusion), "score", group_col="G", label_col="Y", formula_col=None, tie_break_col=None)
    subsets = {
        "all": np.ones(len(meta), dtype=bool),
        "class1_S0": meta["S"].eq(0).to_numpy(),
        "class2_S1": meta["S"].eq(1).to_numpy(),
        "enveda_np_Q0": meta["Q"].eq(0).to_numpy(),
    }
    result: dict = {"rows": len(frame), "groups": int(frame["G"].nunique()), "subsets": {}}
    for name, mask in subsets.items():
        result["subsets"][name] = {
            "base": _metric_for_subset(base_mol, meta, mask),
            "query_relative": _metric_for_subset(aug_mol, meta, mask),
            "fusion": _metric_for_subset(fuse_mol, meta, mask),
            "base_vs_query_relative": _paired_subset(base_mol, aug_mol, meta, mask),
            "base_vs_fusion": _paired_subset(base_mol, fuse_mol, meta, mask),
        }
    return result


B_FEATURES = [
    "baseline_rank",
    "library_max",
    "ice",
    "gl",
    "main_rank",
    "prefusion_rank",
    "engine2_rank",
    "pubchem_rank",
    "neural_cos",
    "neural_fp",
    "neural_score",
    "neural_std",
    "n_spectra",
    "n_adducts",
    "fr_score",
    "frag_share_le1",
    "frag_share_le2",
    "frag_sqrt_share_le1",
    "frag_sqrt_share_le2",
    "frag_top5_le2",
    "frag_top10_le2",
    "frag_n_unexpl_top10",
    "frag_n_peaks",
    "frag_n_heavy",
    "frag_n_bonds",
    "frag_only1cut",
    "frag_neg_mode",
    "query_neutral_mass",
    "query_mass_iqr_ppm",
    "cand_abs_ppm_cal",
]


def _cohort_b_score_function(
    models: dict[int, lgb.LGBMRanker],
    calibrators: dict[int, object],
    feature_cols: list[str],
    group_col: str,
):
    def score_fn(frame: pd.DataFrame) -> np.ndarray:
        qr = build_query_relative_features(frame, group_col=group_col, feature_cols=feature_cols)
        train_surface = frame[feature_cols]
        full = pd.concat([train_surface, qr], axis=1)
        result = np.zeros(len(frame), dtype=float)
        for fold, model in models.items():
            idx = np.flatnonzero(frame["fold"].to_numpy() == fold)
            if not len(idx):
                continue
            rank_score = _score(model, full.iloc[idx], list(full.columns))
            cal_features = np.column_stack(
                [
                    rank_score,
                    pd.to_numeric(frame.iloc[idx]["base_score"], errors="coerce").fillna(-25).to_numpy(),
                    pd.to_numeric(frame.iloc[idx]["fr_score"], errors="coerce").fillna(-30).to_numpy(),
                ]
            )
            result[idx] = calibrators[fold].predict_proba(cal_features)[:, 1]
        return result

    return score_fn


def run_cohort_b() -> tuple[dict, pd.DataFrame]:
    frame = pd.read_parquet(COHORT_B).reset_index(drop=True)
    frame = rerank_isomers_v2(
        frame,
        group_col="molecule_id",
        formula_col="formula",
        base_score_col="base_score",
        library_col="library_max",
        score_col="h1_isomer_v2_score",
    )
    qr = build_query_relative_features(frame, group_col="molecule_id", feature_cols=B_FEATURES)
    full = pd.concat([frame[B_FEATURES], qr], axis=1)
    features = list(full.columns)
    oof_h2 = np.zeros(len(frame), dtype=float)
    models: dict[int, lgb.LGBMRanker] = {}
    calibrators: dict[int, object] = {}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for fold in sorted(frame["fold"].unique()):
        outer_train = frame[frame["fold"] != fold].copy()
        outer_valid = frame[frame["fold"] == fold].copy()
        inner_fold = int(sorted(outer_train["fold"].unique())[fold % 4])
        inner_train_idx = outer_train.index[outer_train["fold"] != inner_fold]
        inner_valid_idx = outer_train.index[outer_train["fold"] == inner_fold]
        seed_model = _train_ranker(
            full.loc[inner_train_idx].assign(
                molecule_id=frame.loc[inner_train_idx, "molecule_id"],
                Y=frame.loc[inner_train_idx, "label"],
                G=frame.loc[inner_train_idx, "molecule_id"],
            ),
            features,
            "G",
            "Y",
            random_state=42,
            estimators=300,
            seed_tag=int(fold),
            early_frame=full.loc[inner_valid_idx].assign(
                molecule_id=frame.loc[inner_valid_idx, "molecule_id"],
                Y=frame.loc[inner_valid_idx, "label"],
                G=frame.loc[inner_valid_idx, "molecule_id"],
            ),
        )
        best_round = max(20, int(getattr(seed_model, "best_iteration_", 120) or 120))
        outer_model = _train_ranker(
            full.loc[outer_train.index]
            .assign(
                molecule_id=outer_train["molecule_id"].to_numpy(),
                Y=outer_train["label"].to_numpy(),
                G=outer_train["molecule_id"].to_numpy(),
            ),
            features,
            "G",
            "Y",
            random_state=42,
            estimators=best_round,
            seed_tag=200 + int(fold),
        )
        inner_rank = _score(
            seed_model,
            full.loc[inner_valid_idx],
            features,
        )
        cal_x = np.column_stack(
            [
                inner_rank,
                frame.loc[inner_valid_idx, "base_score"].fillna(-25).to_numpy(),
                frame.loc[inner_valid_idx, "fr_score"].fillna(-30).to_numpy(),
            ]
        )
        calibrator = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.15, max_iter=1000, class_weight="balanced", random_state=42),
        )
        calibrator.fit(cal_x, frame.loc[inner_valid_idx, "label"].to_numpy())
        valid_rank = _score(outer_model, full.loc[outer_valid.index], features)
        valid_cal_x = np.column_stack(
            [
                valid_rank,
                outer_valid["base_score"].fillna(-25).to_numpy(),
                outer_valid["fr_score"].fillna(-30).to_numpy(),
            ]
        )
        oof_h2[outer_valid.index] = calibrator.predict_proba(valid_cal_x)[:, 1]
        models[int(fold)] = outer_model
        calibrators[int(fold)] = calibrator
        outer_model.booster_.save_model(str(MODEL_DIR / f"cohort_b_fold{int(fold)}.txt"))
        joblib.dump(calibrator, MODEL_DIR / f"cohort_b_calibrator_fold{int(fold)}.joblib")

    frame["h2_meta_reranker_score"] = oof_h2
    OOF_B.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OOF_B, index=False)
    (MODEL_DIR / "feature_manifest.json").write_text(
        json.dumps(
            {
                "base_features": B_FEATURES,
                "query_relative_features": int(len(features) - len(B_FEATURES)),
                "all_features": features,
                "calibration_features": ["rank_score", "base_score", "fr_score"],
            },
            indent=2,
        ),
        encoding="utf8",
    )

    score_cols = {
        "baseline": "base_score",
        "public_0520_icegl": "public_0520_icegl_score",
        "H1_isomer_v2": "h1_isomer_v2_score",
        "H2_meta_reranker": "h2_meta_reranker_score",
    }
    metrics = {
        name: evaluate_rankings(frame, col, base_score_col="base_score" if name != "baseline" else None)
        for name, col in score_cols.items()
    }
    h1_score_fn = lambda x: rerank_isomers_v2(
        x,
        group_col="molecule_id",
        formula_col="formula",
        base_score_col="base_score",
        library_col="library_max",
        score_col="_audit_h1",
    )["_audit_h1"].to_numpy()
    h2_models = models
    h2_calibrators = calibrators
    h2_score_fn = _cohort_b_score_function(h2_models, h2_calibrators, B_FEATURES, "molecule_id")
    spectral_cols = [
        "fr_score",
        "ice",
        "gl",
        "neural_cos",
        "neural_fp",
        "neural_score",
        "frag_share_le1",
        "frag_share_le2",
        "frag_sqrt_share_le1",
        "frag_sqrt_share_le2",
        "frag_top5_le2",
        "frag_top10_le2",
        "frag_n_unexpl_top10",
    ]
    audit = {
        "H1_isomer_v2": spectral_permutation_audit(
            frame, h1_score_fn, spectral_cols, group_col="molecule_id", n_repeats=5, seed=42
        ),
        "H2_meta_reranker": spectral_permutation_audit(
            frame, h2_score_fn, spectral_cols, group_col="molecule_id", n_repeats=5, seed=42
        ),
    }
    result = {"comparison": metrics, "spectral_permutation_audit": audit}
    return result, frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=["c", "b", "all"], default="all")
    args = parser.parse_args()
    started = time.time()
    report_path = OUT_DIR / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf8"))
    else:
        report = {}
    report.update(
        {
            "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "environment": sys.executable,
            "cpu_threads": 8,
        }
    )
    if args.cohort in {"c", "all"}:
        print("[H2] Cohort C simulated ranker", flush=True)
        report["cohort_c"] = run_cohort_c()
    if args.cohort in {"b", "all"}:
        print("[H2] Cohort B real multi-channel", flush=True)
        b_report, _ = run_cohort_b()
        report["cohort_b"] = b_report
    report["elapsed_seconds"] = round(time.time() - started, 3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
