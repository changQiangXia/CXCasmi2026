#!/usr/bin/env python3
"""Permanent Strict 0-Leakage P0 Evaluator (n=1,331 ik14-clean + Murcko-disjoint + 5-Fold Stratified CV + Paired Bootstrap 95% CI).

LAW: Every model, feature, fusion weight, and R1 gate decision MUST pass this strict 0-leak evaluator.
Never evaluate on the leaked 154 molecules again.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
JN_EXCL_CSV = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"
S38_MOLS_PQ = ROOT / "data/s38_specbienc_cache/molecules.parquet"
P0_MOLS_PQ = ROOT / "experiments/s37_p0_ruler/p0_molecules.parquet"
P0_37_PQ = ROOT / "experiments/s54_breakthrough/p0_expanded37_all12_s56v2_f0.parquet"


def get_strict_0leak_train_mask(mol_df: pd.DataFrame, fold: int = 0) -> np.ndarray:
    """Return strict 0-leak boolean train mask:
      - If fold >= 0: fold_identity != fold AND ik14 NOT IN jn_excl (7,718) AND ik14 NOT IN P0 (1,492).
      - If fold < 0:  all molecules (full-train refit, NEVER evaluate on P0/Fold-0!).
    """
    if fold < 0:
        return np.ones(len(mol_df), dtype=bool)
    jn_excl = set(pd.read_csv(JN_EXCL_CSV).iloc[:, 0].astype(str).str[:14].tolist())
    p0_ik = set(pd.read_parquet(P0_MOLS_PQ, columns=["ik14"])["ik14"].astype(str).str[:14].tolist())
    ik_arr = mol_df["key"].astype(str).str[:14]
    mask = (mol_df["fold_identity"].values != fold) & (~ik_arr.isin(jn_excl).values) & (~ik_arr.isin(p0_ik).values)
    # Hard zero-leak assertions
    trn_ik = set(ik_arr[mask].tolist())
    assert len(trn_ik & p0_ik) == 0, f"FATAL LEAKAGE: {len(trn_ik & p0_ik)} P0 ik14 in train!"
    assert len(trn_ik & jn_excl) == 0, f"FATAL LEAKAGE: {len(trn_ik & jn_excl)} jn_excl ik14 in train!"
    return mask


def load_strict_clean_p0_37(pq_path: Path = P0_37_PQ) -> pd.DataFrame:
    """Load P0 37-slate table filtered strictly to the 1,331 ik14-zero-leak molecules (excluding all 154 fold!=0 overlaps)."""
    mol_df = pd.read_parquet(S38_MOLS_PQ, columns=["key", "fold_identity"])
    trn_f0_ik = set(mol_df.loc[mol_df["fold_identity"] != 0, "key"].astype(str).str[:14])
    df = pd.read_parquet(pq_path)
    ik14 = df["molecule_id"].astype(str).str[:14]
    cln = df[~ik14.isin(trn_f0_ik)].copy()
    assert len(set(cln["molecule_id"].astype(str).str[:14]) & trn_f0_ik) == 0
    return cln


def assign_stratified_5folds(mids: list[str], meta_by_mid: dict[str, str], seed: int = 20261214) -> dict[str, int]:
    """Deterministic stratified 5-fold assignment over Clean P0 molecules."""
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = {}
    for m in sorted(mids):
        by_stratum.setdefault(meta_by_mid.get(m, "other"), []).append(m)
    m2f: dict[str, int] = {}
    for st in sorted(by_stratum.keys()):
        arr = list(by_stratum[st])
        rng.shuffle(arr)
        for i, m in enumerate(arr):
            m2f[m] = i % 5
    return m2f


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 20261214) -> tuple[float, float, float, float]:
    """Paired bootstrap of mean(a - b): returns (delta, ci_lo, ci_hi, p_win)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return (
        float(diff.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
        float((means > 0).mean()),
    )


def eval_solo_column(cln: pd.DataFrame, col: str, ref_cols: tuple[str, ...] = ("v14_bl75", "v12_bl75", "ice", "s39_score", "s56_score")) -> dict:
    """Evaluate a solo score column on Strict Clean 0-Leak P0 (n=1,331)."""
    slices = {k: [] for k in ("ALL", "Top1", "C1", "C2", "C3", "tims", "e180", "neg", "dual", "same_fm")}
    truth_fm = cln[cln["label"] == 1].drop_duplicates("molecule_id").set_index("molecule_id")["formula"].to_dict()
    rhos = {rc: [] for rc in ref_cols if rc in cln.columns and rc != col}

    for mid, g in cln.groupby("molecule_id", sort=False):
        s = g[col].to_numpy(dtype=np.float64)
        t = g["label"].to_numpy(dtype=np.int32)
        if not np.isfinite(s).any():
            continue
        sf = np.where(np.isfinite(s), s, -1e9)
        o = np.argsort(-sf, kind="mergesort")[:25]
        h = np.where(t[o] == 1)[0]
        m = 1.0 / (h[0] + 1) if len(h) else 0.0
        slices["ALL"].append(m)
        slices["Top1"].append(1.0 if (len(h) and h[0] == 0) else 0.0)
        tc = str(g["true_class"].iloc[0])
        if tc == "class1": slices["C1"].append(m)
        elif tc == "class2": slices["C2"].append(m)
        elif tc == "class3": slices["C3"].append(m)
        if bool(g["has_tims"].iloc[0]): slices["tims"].append(m)
        if bool(g["e180_only"].iloc[0]): slices["e180"].append(m)
        pol = str(g["polarity"].iloc[0])
        if pol == "neg_only": slices["neg"].append(m)
        elif pol == "dual": slices["dual"].append(m)

        fm0 = truth_fm.get(mid)
        if fm0 is not None:
            m_fm = (g["formula"].values == fm0)
            if m_fm.sum() >= 2 and (t[m_fm] == 1).any():
                o2 = np.argsort(-sf[m_fm], kind="mergesort")[:25]
                h2 = np.where(t[m_fm][o2] == 1)[0]
                slices["same_fm"].append(1.0 / (h2[0] + 1) if len(h2) else 0.0)

        for rc in rhos:
            b = g[rc].to_numpy(dtype=np.float64)
            ok = np.isfinite(s) & np.isfinite(b)
            if ok.sum() >= 5 and np.std(s[ok]) > 1e-8 and np.std(b[ok]) > 1e-8:
                r = spearmanr(s[ok], b[ok]).statistic
                if np.isfinite(r):
                    rhos[rc].append(float(r))

    out = {k: round(float(np.mean(v)), 4) if v else float("nan") for k, v in slices.items()}
    out["n_mols"] = len(slices["ALL"])
    out["median_spearman"] = {rc: round(float(np.median(v)), 4) if v else float("nan") for rc, v in rhos.items()}
    return out


if __name__ == "__main__":
    cln = load_strict_clean_p0_37()
    print(f"Loaded Strict Clean 0-Leak P0: {cln['molecule_id'].nunique()} mols, {len(cln):,} rows")
    for c in ("v14_bl75", "v12_bl75", "s56_score", "s38_score", "s39_score", "s55_score"):
        print(f"  {c:10s}:", eval_solo_column(cln, c))
