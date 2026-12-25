"""Clean leak-free evaluation harness for Enveda CASMI 2026 (H0).

Implements:
- Official RDKit 2026.03.3 metric key canonicalization (via src.metric)
- MassSpecGym pretraining-overlap exclusion mask (28,929 unique InChIKeys)
- Unified ranking metrics: MRR@25, Recall@25, Conditional MRR|Hit, Top-1,
  Same-Formula Isomer MRR, per-fold breakdown, and paired bootstrap 95% CI
- Spectral-Permutation Audit (arXiv:2611.28096): verifies gains come from
  real MS/MS peak evidence rather than library/documentation priors.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import pickle
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from src.metric import canonicalize_smiles_to_ik14

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
MSG_META_PATH = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
    / "MassSpecGym_DreaMS_meta.pkl"
)
ENVEDA_DREAMS_INDEX_PATH = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
    / "Enveda180_DreaMS_index.parquet"
)
STRUCTURES_FOLDS_PATH = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
    / "casmi26-identity-disjoint-validation-folds"
    / "structures.parquet"
)
PANEL_DIR = DATASETS_DIR / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
CATALOGUE_DIR = (
    DATASETS_DIR / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint"
)
SIM_RANK_DIR = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "casmi26-simulated-ranker-rows"
)


def _canon_chunk(smiles_list: list[str]) -> list[str | None]:
    return [canonicalize_smiles_to_ik14(s) for s in smiles_list]


def parallel_canonicalize(
    smiles_iter: Iterable[str],
    max_workers: int = 12,
    chunk_size: int = 2000,
) -> dict[str, str | None]:
    unique_smiles = list(dict.fromkeys(s for s in smiles_iter if isinstance(s, str)))
    if not unique_smiles:
        return {}
    if len(unique_smiles) < 2000 or max_workers <= 1:
        return {s: canonicalize_smiles_to_ik14(s) for s in unique_smiles}
    chunks = [
        unique_smiles[i : i + chunk_size]
        for i in range(0, len(unique_smiles), chunk_size)
    ]
    out: dict[str, str | None] = {}
    with ProcessPoolExecutor(max_workers=min(max_workers, 12)) as ex:
        for chunk, keys in zip(chunks, ex.map(_canon_chunk, chunks)):
            for s, k in zip(chunk, keys):
                out[s] = k
    return out


def smiles_formula_and_mass(smiles: str) -> tuple[str, float]:
    if not isinstance(smiles, str):
        return "", float("nan")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", float("nan")
    return rdMolDescriptors.CalcMolFormula(mol), float(Descriptors.ExactMolWt(mol))


def build_massspecgym_mask(
    out_path: Path = ROOT / "splits" / "massspecgym_metric_keys.parquet",
    max_workers: int = 12,
    force: bool = False,
) -> set[str]:
    if out_path.is_file() and not force:
        df = pd.read_parquet(out_path)
        return set(df["metric_key"].dropna().astype(str))

    with MSG_META_PATH.open("rb") as f:
        meta = pickle.load(f)
    raw_ik14 = [str(x)[:14] for x in meta["INCHIKEY"] if x]
    smiles_list = [str(x) for x in meta["smiles"] if x]
    canon_map = parallel_canonicalize(smiles_list, max_workers=max_workers)
    metric_keys = sorted(
        {k for k in canon_map.values() if k} | set(raw_ik14)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"metric_key": metric_keys}).to_parquet(out_path, index=False)
    return set(metric_keys)


def per_molecule_metrics(
    df: pd.DataFrame,
    score_col: str,
    *,
    group_col: str = "molecule_id",
    label_col: str = "label",
    formula_col: str | None = "formula",
    tie_break_col: str | None = "baseline_rank",
    max_rank: int = 25,
) -> pd.DataFrame:
    """Compute per-molecule MRR@25, Recall@25, Top-1, and same-formula isomer MRR."""
    rows = []
    for mid, g in df.groupby(group_col, sort=False):
        if tie_break_col and tie_break_col in g.columns:
            g = g.sort_values(tie_break_col, kind="stable")
        scores = pd.to_numeric(g[score_col], errors="coerce").fillna(-1e12).to_numpy(dtype=float)
        order = np.argsort(-scores, kind="stable")
        labels = g[label_col].to_numpy(dtype=int)[order]
        hits = np.flatnonzero(labels > 0)
        if len(hits) > 0 and hits[0] < max_rank:
            rank = int(hits[0]) + 1
            rr = 1.0 / rank
            hit = 1
            top1 = int(rank == 1)
        else:
            rank = 0
            rr = 0.0
            hit = 0
            top1 = 0

        isomer_has_group = 0
        isomer_rr = float("nan")
        if formula_col and formula_col in g.columns and len(hits) > 0:
            formulas = g[formula_col].astype(str).to_numpy()[order]
            true_formula = formulas[hits[0]]
            same_f_mask = (formulas == true_formula) & (true_formula != "")
            if int(same_f_mask.sum()) >= 2:
                isomer_has_group = 1
                sub_labels = labels[same_f_mask]
                sub_hits = np.flatnonzero(sub_labels > 0)
                isomer_rr = 1.0 / (int(sub_hits[0]) + 1) if len(sub_hits) > 0 else 0.0

        rec = {
            group_col: mid,
            "mrr25": rr,
            "recall25": hit,
            "top1": top1,
            "truth_rank": rank,
            "isomer_has_group": isomer_has_group,
            "isomer_mrr": isomer_rr,
        }
        if "fold" in g.columns:
            rec["fold"] = int(g["fold"].iloc[0])
        if "in_massspecgym" in g.columns:
            rec["in_massspecgym"] = bool(g["in_massspecgym"].iloc[0])
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_metrics(mol_df: pd.DataFrame) -> dict:
    n = int(len(mol_df))
    if n == 0:
        return {"n_molecules": 0}
    mrr25 = float(mol_df["mrr25"].mean())
    recall25 = float(mol_df["recall25"].mean())
    top1 = float(mol_df["top1"].mean())
    hits = mol_df[mol_df["recall25"] > 0]
    cond_mrr = float(hits["mrr25"].mean()) if len(hits) > 0 else 0.0
    iso = mol_df[mol_df["isomer_has_group"] > 0]
    iso_mrr = float(iso["isomer_mrr"].mean()) if len(iso) > 0 else float("nan")

    by_fold: dict[str, float] = {}
    if "fold" in mol_df.columns:
        for f, fg in mol_df.groupby("fold"):
            by_fold[str(int(f))] = round(float(fg["mrr25"].mean()), 6)

    out = {
        "n_molecules": n,
        "mrr25": round(mrr25, 6),
        "recall25": round(recall25, 6),
        "cond_mrr": round(cond_mrr, 6),
        "top1": round(top1, 6),
        "n_isomer_groups": int(len(iso)),
        "same_formula_isomer_mrr": round(iso_mrr, 6) if math.isfinite(iso_mrr) else None,
        "by_fold_mrr25": by_fold,
    }
    return out


def paired_compare(
    base_mol: pd.DataFrame,
    cand_mol: pd.DataFrame,
    *,
    group_col: str = "molecule_id",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    merged = base_mol[[group_col, "mrr25", "top1", "recall25"] + (["fold"] if "fold" in base_mol.columns else [])].merge(
        cand_mol[[group_col, "mrr25", "top1", "recall25"]],
        on=group_col,
        suffixes=("_base", "_cand"),
        validate="one_to_one",
    )
    diffs = (merged["mrr25_cand"] - merged["mrr25_base"]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n > 0:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = diffs[idx].mean(axis=1)
        ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    else:
        ci_lo, ci_hi = 0.0, 0.0

    fold_deltas: dict[str, float] = {}
    fold_wins = 0
    if "fold" in merged.columns:
        for f, fg in merged.groupby("fold"):
            d = float((fg["mrr25_cand"] - fg["mrr25_base"]).mean())
            fold_deltas[str(int(f))] = round(d, 6)
            if d > 0:
                fold_wins += 1

    return {
        "n_molecules": int(n),
        "base_mrr25": round(float(merged["mrr25_base"].mean()), 6) if n else 0.0,
        "cand_mrr25": round(float(merged["mrr25_cand"].mean()), 6) if n else 0.0,
        "delta_mrr25": round(float(diffs.mean()), 6) if n else 0.0,
        "delta_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "improved": int((diffs > 1e-12).sum()),
        "worsened": int((diffs < -1e-12).sum()),
        "unchanged": int((np.abs(diffs) <= 1e-12).sum()),
        "delta_top1": round(float((merged["top1_cand"] - merged["top1_base"]).mean()), 6) if n else 0.0,
        "delta_recall25": round(float((merged["recall25_cand"] - merged["recall25_base"]).mean()), 6) if n else 0.0,
        "fold_deltas": fold_deltas,
        "fold_wins": int(fold_wins),
        "n_folds": int(len(fold_deltas)),
    }


def evaluate_rankings(
    df: pd.DataFrame,
    score_col: str,
    *,
    base_score_col: str | None = None,
    group_col: str = "molecule_id",
    label_col: str = "label",
    formula_col: str | None = "formula",
    tie_break_col: str | None = "baseline_rank",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    mol = per_molecule_metrics(
        df,
        score_col,
        group_col=group_col,
        label_col=label_col,
        formula_col=formula_col,
        tie_break_col=tie_break_col,
    )
    res: dict = {"all": summarize_metrics(mol)}
    if "in_massspecgym" in mol.columns:
        res["msg_disjoint"] = summarize_metrics(mol[~mol["in_massspecgym"]])
        res["msg_overlap"] = summarize_metrics(mol[mol["in_massspecgym"]])
    if base_score_col is not None:
        base_mol = per_molecule_metrics(
            df,
            base_score_col,
            group_col=group_col,
            label_col=label_col,
            formula_col=formula_col,
            tie_break_col=tie_break_col,
        )
        res["paired_all"] = paired_compare(base_mol, mol, group_col=group_col, n_boot=n_boot, seed=seed)
        if "in_massspecgym" in mol.columns:
            res["paired_msg_disjoint"] = paired_compare(
                base_mol[~base_mol["in_massspecgym"]],
                mol[~mol["in_massspecgym"]],
                group_col=group_col,
                n_boot=n_boot,
                seed=seed,
            )
    return res


def spectral_permutation_audit(
    df: pd.DataFrame,
    score_fn: Callable[[pd.DataFrame], np.ndarray],
    spectrum_cols: list[str],
    *,
    group_col: str = "molecule_id",
    label_col: str = "label",
    tie_break_col: str | None = "baseline_rank",
    n_repeats: int = 5,
    seed: int = 42,
) -> dict:
    """Permute spectrum-dependent columns within each molecule to test prior leakage.

    If a ranker's score remains high after shuffling all MS/MS-derived scores across
    candidates of the same molecule, its gain is coming from non-spectral priors
    (e.g. rank/popularity/docs) rather than spectrum evidence.
    """
    work = df.copy()
    work["_real_score"] = np.asarray(score_fn(work), dtype=float)
    real_mol = per_molecule_metrics(
        work, "_real_score", group_col=group_col, label_col=label_col, tie_break_col=tie_break_col
    )
    real_mrr = float(real_mol["mrr25"].mean())

    rng = np.random.default_rng(seed)
    perm_mrrs: list[float] = []
    valid_cols = [c for c in spectrum_cols if c in work.columns]
    for _ in range(n_repeats):
        perm = df.copy()
        for _, idx in perm.groupby(group_col, sort=False).groups.items():
            pos = np.asarray(idx)
            shuf = rng.permutation(pos)
            for col in valid_cols:
                perm.loc[pos, col] = df.loc[shuf, col].to_numpy()
        perm["_perm_score"] = np.asarray(score_fn(perm), dtype=float)
        pmol = per_molecule_metrics(
            perm, "_perm_score", group_col=group_col, label_col=label_col, tie_break_col=tie_break_col
        )
        perm_mrrs.append(float(pmol["mrr25"].mean()))

    perm_mean = float(np.mean(perm_mrrs))
    perm_std = float(np.std(perm_mrrs))
    ms2_attr = real_mrr - perm_mean
    return {
        "real_mrr25": round(real_mrr, 6),
        "permuted_mrr25_mean": round(perm_mean, 6),
        "permuted_mrr25_std": round(perm_std, 6),
        "ms2_attribution": round(ms2_attr, 6),
        "spectrum_cols_permuted": valid_cols,
        "n_repeats": int(n_repeats),
    }


def zscore_within_group(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    mask = np.isfinite(arr)
    out = np.zeros(len(arr), dtype=float)
    if mask.sum() < 2:
        return out
    mu = arr[mask].mean()
    sd = arr[mask].std(ddof=0)
    if sd <= 1e-12:
        return out
    out[mask] = (arr[mask] - mu) / sd
    return out


def public_0520_icegl_scores(df: pd.DataFrame, tie_eps: float = 1e-9) -> np.ndarray:
    """Exact reproduction of kozykappa_0520 Cell 36 / gl_fuse.rerank_multi on top-25."""
    out = np.zeros(len(df), dtype=float)
    for _, g in df.groupby("molecule_id", sort=False):
        g = g.sort_values("baseline_rank", kind="stable")
        idx = g.index.to_numpy()
        n = len(g)
        base_scores = np.array([1.0 / (i + 1) for i in range(n)], dtype=float)
        formulas = g["formula"].fillna("").astype(str).to_numpy()
        ice = pd.to_numeric(g["ice"], errors="coerce").to_numpy(dtype=float)
        gl = pd.to_numeric(g["gl"], errors="coerce").to_numpy(dtype=float)

        order = list(range(n))
        groups: dict[str, list[int]] = {}
        for i, fm in enumerate(formulas):
            if fm:
                groups.setdefault(fm, []).append(i)

        for _, slots in groups.items():
            if len(slots) < 2:
                continue
            s_arr = np.array(slots, dtype=int)
            ice_c = int(np.isfinite(ice[s_arr]).sum())
            gl_c = int(np.isfinite(gl[s_arr]).sum())
            if max(ice_c, gl_c) < 2:
                continue
            fused = zscore_within_group(base_scores[s_arr])
            n_act = 0
            if ice_c >= 2:
                fused = fused + 0.5 * zscore_within_group(ice[s_arr])
                n_act += 1
            if gl_c >= 2:
                fused = fused + 0.5 * zscore_within_group(gl[s_arr])
                n_act += 1
            if n_act >= 2 and tie_eps > 0:
                fused = np.round(fused / tie_eps)
            new_local = [slots[k] for k in sorted(range(len(slots)), key=lambda k: (-fused[k], k))]
            for slot, src in zip(slots, new_local):
                order[slot] = src

        # Convert final rank order to descending numeric score
        final_scores = np.empty(n, dtype=float)
        for new_rank, orig_pos in enumerate(order):
            final_scores[orig_pos] = float(n - new_rank)
        out[idx] = final_scores
    return out
