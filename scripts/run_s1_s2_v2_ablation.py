#!/usr/bin/env python3
"""One-variable-at-a-time T1-T4/H5 ablations for pure-MS2 S1-v2 and S2-v2."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clean_eval import (  # noqa: E402
    evaluate_rankings,
    paired_compare,
    per_molecule_metrics,
    spectral_permutation_audit,
    summarize_metrics,
)
from src.s1_s2_features import (  # noqa: E402
    build_aligned_feature_matrix,
    get_linear_calibrator_cols,
)
from src.v2_tricks import (  # noqa: E402
    FORBIDDEN_FEATURES,
    FORBIDDEN_PREFIXES,
    all_ms2_columns,
    apply_class1_guard,
    assert_s1_feature_purity,
    build_hierarchical_formula_features,
    exact_quantile_rank_match,
    nested_glm_margins_by_outer_fold,
    rank_match_frechet_fusion,
)


INPUT = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_v2.parquet"
OUTPUT_DIR = ROOT / "experiments" / "s1-s2-v2-ablation"
REPORT = OUTPUT_DIR / "report.json"
V1_REPORT = ROOT / "experiments" / "multifamily-s1-s2-v1" / "report.json"
SEEDS = (42, 137, 2026)


def _drop_forbidden(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    dropped = [
        column
        for column in frame.columns
        if column in FORBIDDEN_FEATURES or column.startswith(FORBIDDEN_PREFIXES)
    ]
    return frame.drop(columns=dropped), dropped


def _assert_no_forbidden(features: list[str]) -> None:
    bad = [
        feature
        for feature in features
        if feature in FORBIDDEN_FEATURES or feature.startswith(FORBIDDEN_PREFIXES)
    ]
    if bad:
        raise ValueError(f"forbidden model features: {bad}")


def _feature_frame(
    frame: pd.DataFrame,
    *,
    include_dreams: bool,
    include_t3: bool,
    include_t4: bool,
) -> pd.DataFrame:
    matrix, _ = build_aligned_feature_matrix(frame, include_dreams=include_dreams)
    blocks = [matrix]
    if include_t3:
        blocks.append(
            build_hierarchical_formula_features(frame, include_dreams=include_dreams)
        )
    if include_t4:
        from src.v2_tricks import add_ms2_gated_bioprior

        enriched = add_ms2_gated_bioprior(frame)
        gated = [column for column in enriched.columns if column.startswith("gated_bio_")]
        blocks.append(enriched[gated].astype(np.float32))
    result = pd.concat(blocks, axis=1)
    result = result.loc[:, ~result.columns.duplicated()].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    features = list(result.columns)
    _assert_no_forbidden(features)
    if not include_dreams:
        assert_s1_feature_purity(features)
    return result.astype(np.float32)


def _ordered_group_data(
    matrix: pd.DataFrame,
    labels: np.ndarray,
    molecule_ids: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    ordering = pd.DataFrame(
        {"molecule_id": molecule_ids, "position": np.arange(len(matrix))}
    ).sort_values("molecule_id", kind="stable")
    positions = ordering["position"].to_numpy(dtype=np.int64)
    group_sizes = ordering.groupby("molecule_id", sort=False).size().to_numpy(dtype=np.int32)
    return matrix.iloc[positions], labels[positions], group_sizes


def _lgb_params(seed: int) -> dict:
    return {
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [25],
        "lambdarank_truncation_level": 25,
        "learning_rate": 0.045,
        "num_leaves": 9,
        "max_depth": 4,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.65,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l1": 1.0,
        "lambda_l2": 4.0,
        "seed": seed,
        "feature_fraction_seed": seed + 1,
        "bagging_seed": seed + 2,
        "num_threads": 8,
        "verbose": -1,
        "deterministic": True,
        "force_col_wise": True,
    }


def _train_pack(
    df: pd.DataFrame,
    *,
    name: str,
    include_dreams: bool,
    include_t3: bool = False,
    include_t4: bool = False,
    include_t1: bool = False,
) -> tuple[dict, pd.DataFrame]:
    matrix = _feature_frame(
        df, include_dreams=include_dreams, include_t3=include_t3, include_t4=include_t4
    )
    features = list(matrix.columns)
    labels = df["label"].to_numpy(dtype=np.int32)
    mids = df["molecule_id"].astype(str).to_numpy()
    folds = df["fold"].to_numpy(dtype=np.int64)
    margins = None
    linear_cols = get_linear_calibrator_cols(include_dreams=include_dreams)
    if include_t1:
        linear_frame = matrix[linear_cols].copy()
        linear_frame["molecule_id"] = df["molecule_id"].to_numpy()
        linear_frame["label"] = df["label"].to_numpy()
        linear_frame["fold"] = df["fold"].to_numpy()
        margins = nested_glm_margins_by_outer_fold(
            linear_frame,
            linear_cols,
            group_col="molecule_id",
            label_col="label",
            outer_fold_col="fold",
        )

    oof = np.zeros(len(df), dtype=float)
    fold_models: dict[int, list[lgb.Booster]] = {}
    for fold in sorted(np.unique(folds)):
        train_mask = folds != fold
        valid_mask = folds == fold
        train_matrix = matrix.loc[train_mask]
        train_labels = labels[train_mask]
        train_mids = mids[train_mask]
        train_matrix, train_labels, group_sizes = _ordered_group_data(
            train_matrix, train_labels, train_mids
        )
        init_score = None
        if margins is not None:
            margin_series = margins[int(fold)]["train_margin"]
            init_score = margin_series.loc[train_matrix.index].to_numpy(dtype=float)
        dataset = lgb.Dataset(
            train_matrix,
            label=train_labels,
            group=group_sizes,
            init_score=init_score,
            feature_name=features,
            free_raw_data=False,
        )
        fold_score = np.zeros(int(valid_mask.sum()), dtype=float)
        boosters = []
        for seed in SEEDS:
            booster = lgb.train(_lgb_params(seed), dataset, num_boost_round=130)
            fold_score += booster.predict(matrix.loc[valid_mask]) / len(SEEDS)
            boosters.append(booster)
        if margins is not None:
            valid_margin = margins[int(fold)]["valid_margin"].loc[df.index[valid_mask]]
            fold_score += valid_margin.to_numpy(dtype=float)
        oof[valid_mask] = fold_score
        fold_models[int(fold)] = boosters

    pack = {
        "name": name,
        "include_dreams": include_dreams,
        "include_t3": include_t3,
        "include_t4": include_t4,
        "include_t1": include_t1,
        "features": features,
        "linear_cols": linear_cols,
        "fold_models": fold_models,
        "margins": margins,
    }
    return pack, matrix


def _score_pack(df: pd.DataFrame, pack: dict) -> np.ndarray:
    matrix = _feature_frame(
        df,
        include_dreams=pack["include_dreams"],
        include_t3=pack["include_t3"],
        include_t4=pack["include_t4"],
    )
    if list(matrix.columns) != pack["features"]:
        raise ValueError("train-serve feature skew")
    folds = df["fold"].to_numpy(dtype=np.int64)
    scores = np.zeros(len(df), dtype=float)
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        prediction = np.mean(
            [booster.predict(matrix.loc[mask]) for booster in pack["fold_models"][int(fold)]],
            axis=0,
        )
        if pack["include_t1"]:
            model = pack["margins"][int(fold)]["model"]
            prediction += model.decision_function(matrix.loc[mask, pack["linear_cols"]])
        scores[mask] = prediction
    return scores


def _score_variant(df: pd.DataFrame, pack: dict, variant: str) -> np.ndarray:
    scores = _score_pack(df, pack)
    if variant == "T2":
        scores = rank_match_frechet_fusion(
            {
                "control": df["base_score"].to_numpy(dtype=float),
                "model": scores,
            },
            df["molecule_id"].astype(str).to_numpy(),
            df["baseline_rank"].to_numpy(dtype=float),
            weights=(0.35, 0.65),
        )
    elif variant == "H5":
        scores = apply_class1_guard(df, scores, tau=0.90)
    return scores


def _class1_ids(df: pd.DataFrame, tau: float = 0.90) -> set[str]:
    maxima = df.groupby("molecule_id")["library_max"].max()
    return set(maxima[maxima.ge(tau)].index.astype(str))


def _evaluate_variant(
    df: pd.DataFrame,
    scores: np.ndarray,
    *,
    control_mol: pd.DataFrame,
) -> dict:
    work = df[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["candidate_score"] = scores
    metrics = evaluate_rankings(
        work,
        "candidate_score",
        formula_col="formula",
        tie_break_col="baseline_rank",
    )
    mol = per_molecule_metrics(
        work,
        "candidate_score",
        formula_col="formula",
        tie_break_col="baseline_rank",
    )
    paired_all = paired_compare(control_mol, mol, seed=42)
    disj_ids = set(df.loc[~df["in_massspecgym"], "molecule_id"].astype(str))
    msg_control = control_mol[control_mol["molecule_id"].astype(str).isin(disj_ids)]
    paired_msg = paired_compare(
        msg_control,
        mol[mol["molecule_id"].astype(str).isin(disj_ids)],
        seed=42,
    )
    class1 = _class1_ids(df)
    class1_control = control_mol[control_mol["molecule_id"].astype(str).isin(class1)]
    class1_candidate = mol[mol["molecule_id"].astype(str).isin(class1)]
    class1_paired = paired_compare(class1_control, class1_candidate, seed=42)
    return {
        "metrics": metrics,
        "paired_vs_control_all": paired_all,
        "paired_vs_control_msg_disjoint": paired_msg,
        "class1": {
            "n_molecules": len(class1),
            "control": summarize_metrics(class1_control),
            "candidate": summarize_metrics(class1_candidate),
            "paired": class1_paired,
        },
    }


def _mol_metrics(df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    work = df[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["candidate_score"] = scores
    return per_molecule_metrics(
        work,
        "candidate_score",
        formula_col="formula",
        tie_break_col="baseline_rank",
    )


def _reference_v1() -> dict:
    if not V1_REPORT.is_file():
        return {}
    report = json.loads(V1_REPORT.read_text(encoding="utf8"))
    return {
        name: {
            "all_mrr25": report[name]["fused"]["all"]["mrr25"],
            "msg_disjoint_mrr25": report[name]["fused"]["msg_disjoint"]["mrr25"],
            "spectral_permutation_audit": report[name]["spectral_permutation_audit"],
        }
        for name in ("S1", "S2")
        if name in report
    }


def _select_winner(entries: dict[str, dict], control_name: str) -> str:
    eligible = []
    for name, entry in entries.items():
        if name == control_name:
            continue
        all_delta = entry["paired_vs_control_all"]["delta_mrr25"]
        msg_delta = entry["paired_vs_control_msg_disjoint"]["delta_mrr25"]
        class1_worse = entry["class1"]["paired"]["worsened"]
        if all_delta >= -1e-9 and msg_delta >= -1e-9 and class1_worse == 0:
            eligible.append(
                (
                    entry["metrics"]["msg_disjoint"]["mrr25"],
                    entry["metrics"]["all"]["mrr25"],
                    name,
                )
            )
    return max(eligible)[2] if eligible else control_name


def _portfolio(s1_scores: np.ndarray, s2_scores: np.ndarray, df: pd.DataFrame) -> dict:
    rho = float(spearmanr(s1_scores, s2_scores).statistic)
    s1_rank1 = (
        df.assign(_score=s1_scores)
        .sort_values(["molecule_id", "_score", "baseline_rank"], ascending=[True, False, True])
        .groupby("molecule_id")
        .first()["metric_key"]
    )
    s2_rank1 = (
        df.assign(_score=s2_scores)
        .sort_values(["molecule_id", "_score", "baseline_rank"], ascending=[True, False, True])
        .groupby("molecule_id")
        .first()["metric_key"]
    )
    s1_mol = per_molecule_metrics(
        df.assign(_score=s1_scores), "_score", formula_col="formula", tie_break_col="baseline_rank"
    ).set_index("molecule_id")["mrr25"]
    s2_mol = per_molecule_metrics(
        df.assign(_score=s2_scores), "_score", formula_col="formula", tie_break_col="baseline_rank"
    ).set_index("molecule_id")["mrr25"]
    return {
        "method": "Clark-1961 portfolio diagnostic: candidate Spearman + Rank-1 disagreement",
        "candidate_score_spearman": round(rho, 6),
        "rank1_disagreement_count": int((s1_rank1 != s2_rank1).sum()),
        "rank1_disagreement_rate": round(float((s1_rank1 != s2_rank1).mean()), 6),
        "molecule_mrr_spearman": round(float(spearmanr(s1_mol, s2_mol).statistic), 6),
    }


def main() -> None:
    started = time.time()
    raw = pd.read_parquet(INPUT).reset_index(drop=True)
    df, dropped_forbidden = _drop_forbidden(raw)
    control_work = df[
        ["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]
    ].copy()
    control_work["control_score"] = df["base_score"].to_numpy(dtype=float)
    control_mol = per_molecule_metrics(
        control_work,
        "control_score",
        formula_col="formula",
        tie_break_col="baseline_rank",
    )

    baseline_specs = {
        "B0_baseline_0517": "base_score",
        "B1_public_0520_icegl": "public_0520_icegl_score",
        "B2_public_0521_fc": "public_0521_overlay_score",
        "B3_public_0521_fc_icegl": "public_0521_icegl_score",
    }
    baselines = {
        name: evaluate_rankings(
            df,
            column,
            formula_col="formula",
            tie_break_col="baseline_rank",
            base_score_col="base_score" if name != "B0_baseline_0517" else None,
        )
        for name, column in baseline_specs.items()
    }
    baselines["S1_v1_reference"] = _reference_v1().get("S1")
    baselines["S2_v1_reference"] = _reference_v1().get("S2")

    s1_control_pack, _ = _train_pack(
        df, name="S1_base_control", include_dreams=False
    )
    s2_control_pack, _ = _train_pack(
        df, name="S2_base_control", include_dreams=True
    )
    s1_t3_pack, _ = _train_pack(
        df, name="S1_T3", include_dreams=False, include_t3=True
    )
    s1_t1_pack, _ = _train_pack(
        df, name="S1_T1", include_dreams=False, include_t1=True
    )
    s2_t3_pack, _ = _train_pack(
        df, name="S2_T3", include_dreams=True, include_t3=True
    )
    s2_t1_pack, _ = _train_pack(
        df, name="S2_T1", include_dreams=True, include_t1=True
    )
    s2_t4_pack, _ = _train_pack(
        df, name="S2_T4", include_dreams=True, include_t4=True
    )

    variants: dict[str, dict[str, tuple[dict, str]]] = {
        "S1": {
            "S1_control": (s1_control_pack, "plain"),
            "S1_T3": (s1_t3_pack, "plain"),
            "S1_T1": (s1_t1_pack, "plain"),
            "S1_T2": (s1_control_pack, "T2"),
            "S1_H5": (s1_control_pack, "H5"),
        },
        "S2": {
            "S2_control": (s2_control_pack, "plain"),
            "S2_T3": (s2_t3_pack, "plain"),
            "S2_T1": (s2_t1_pack, "plain"),
            "S2_T4": (s2_t4_pack, "plain"),
            "S2_T2": (s2_control_pack, "T2"),
            "S2_H5": (s2_control_pack, "H5"),
        },
    }

    results: dict[str, dict] = {}
    score_cache: dict[str, np.ndarray] = {}
    for family, candidates in variants.items():
        results[family] = {}
        control_name = f"{family}_control"
        for name, (pack, variant) in candidates.items():
            scores = _score_variant(df, pack, variant)
            score_cache[name] = scores
        family_control = _mol_metrics(df, score_cache[control_name])
        for name in candidates:
            results[family][name] = _evaluate_variant(
                df, score_cache[name], control_mol=family_control
            )
        winner = _select_winner(results[family], control_name)
        results[family]["winner"] = winner

    # T4 is admitted only if it survives its strict gate and spectral evidence threshold.
    audits = {}
    for family in ("S1", "S2"):
        winner = results[family]["winner"]
        pack, variant = variants[family][winner]

        def score_fn(permuted: pd.DataFrame, pack=pack, variant=variant) -> np.ndarray:
            return _score_variant(permuted, pack, variant)

        ms2_cols = all_ms2_columns(df)
        full_audit = spectral_permutation_audit(
            df, score_fn, ms2_cols, group_col="molecule_id", n_repeats=5, seed=42
        )
        disj = df.loc[~df["in_massspecgym"]].reset_index(drop=True)
        disj_audit = spectral_permutation_audit(
            disj, score_fn, ms2_cols, group_col="molecule_id", n_repeats=5, seed=42
        )
        audits[family] = {
            "winner": winner,
            "all": full_audit,
            "msg_disjoint": disj_audit,
            "all_ms2_columns": ms2_cols,
        }

    if results["S2"]["winner"] == "S2_T4":
        if audits["S2"]["all"]["ms2_attribution"] < 0.025:
            results["S2"]["T4_kill_reason"] = "spectral attribution < +0.025"
            results["S2"]["winner"] = "S2_control"
            score_cache["S2_winner"] = score_cache["S2_control"]
            audits["S2"]["winner"] = "S2_control"
        elif results["S2"]["S2_T4"]["class1"]["paired"]["worsened"] > 0:
            results["S2"]["T4_kill_reason"] = "Class-1 regression"
            results["S2"]["winner"] = "S2_control"
            score_cache["S2_winner"] = score_cache["S2_control"]
            audits["S2"]["winner"] = "S2_control"

    s1_winner = results["S1"]["winner"]
    s2_winner = results["S2"]["winner"]
    portfolio = _portfolio(score_cache[s1_winner], score_cache[s2_winner], df)

    report = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "input": str(INPUT),
        "shape": list(df.shape),
        "dropped_forbidden_columns": dropped_forbidden,
        "s1_purity": {
            "bio_features_used": 0,
            "forbidden_feature_used": 0,
            "n_features_control": len(s1_control_pack["features"]),
            "n_features_T3": len(s1_t3_pack["features"]),
        },
        "baselines": baselines,
        "ablations": results,
        "winning_configs": {"S1": s1_winner, "S2": s2_winner},
        "spectral_permutation_audits": audits,
        "portfolio": portfolio,
        "acceptance": {
            "s1_bio_prior_features": 0,
            "forbidden_features": 0,
            "paired_bootstrap_seed": 42,
            "folds": 5,
            "model_seeds": list(SEEDS),
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf8")

    print(
        "config".ljust(22),
        "ALL".rjust(8),
        "DISJ".rjust(8),
        "dALL".rjust(9),
        "dDISJ".rjust(9),
        "fold+".rjust(7),
        "C1d".rjust(8),
    )
    for family in ("S1", "S2"):
        for name, entry in results[family].items():
            if name == "winner" or not isinstance(entry, dict) or "metrics" not in entry:
                continue
            paired_all = entry["paired_vs_control_all"]
            paired_msg = entry["paired_vs_control_msg_disjoint"]
            print(
                name.ljust(22),
                f"{entry['metrics']['all']['mrr25']:.5f}".rjust(8),
                f"{entry['metrics']['msg_disjoint']['mrr25']:.5f}".rjust(8),
                f"{paired_all['delta_mrr25']:+.5f}".rjust(9),
                f"{paired_msg['delta_mrr25']:+.5f}".rjust(9),
                f"{paired_msg['fold_wins']}/{paired_msg['n_folds']}".rjust(7),
                f"{entry['class1']['paired']['delta_mrr25']:+.5f}".rjust(8),
            )
    print(
        f"\nWinners: S1={s1_winner}, S2={s2_winner}; "
        f"S1/S2 Spearman={portfolio['candidate_score_spearman']:+.4f}, "
        f"Rank1 disagreements={portfolio['rank1_disagreement_count']}/120"
    )
    print(
        f"MS2 attribution: S1={audits['S1']['all']['ms2_attribution']:+.5f}, "
        f"S2={audits['S2']['all']['ms2_attribution']:+.5f}"
    )
    print(f"Report: {REPORT}")


if __name__ == "__main__":
    main()
