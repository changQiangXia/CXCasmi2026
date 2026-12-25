"""Unit tests for H0 clean evaluation harness (src/clean_eval.py)."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean_eval import (
    evaluate_rankings,
    paired_compare,
    per_molecule_metrics,
    public_0520_icegl_scores,
    spectral_permutation_audit,
)
from src.metric import canonicalize_smiles_to_ik14, score

ROOT = Path(__file__).resolve().parents[1]


class TestCleanEval(unittest.TestCase):
    def test_official_metric_parity(self):
        sol = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO", "c1ccccc1"]})
        sub = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO;CC(=O)O", "CC(=O)O;c1ccccc1"]})
        self.assertAlmostEqual(score(sol, sub), 0.75, places=6)
        self.assertEqual(canonicalize_smiles_to_ik14("C[C@H](O)CC"), canonicalize_smiles_to_ik14("C[C@@H](O)CC"))

    def test_two_isomer_zscore_tie_bug_reproduced(self):
        # In a 2-isomer group, even when BOTH ICEBERG and GLACIER strongly prefer rank-2 over rank-1,
        # public 0.520 z(rank) + 0.5*z(ice) + 0.5*z(gl) produces an exact tie and refuses to swap!
        df = pd.DataFrame({
            "molecule_id": ["m1", "m1"],
            "smiles": ["CCO", "COC"],
            "formula": ["C2H6O", "C2H6O"],
            "baseline_rank": [1, 2],
            "ice": [0.10, 0.95],
            "gl": [0.05, 0.92],
            "label": [0, 1],
            "fold": [0, 0],
        })
        scores = public_0520_icegl_scores(df)
        self.assertGreater(scores[0], scores[1], "0.520 z-score tie bug should keep rank-1 above rank-2")

    def test_spectral_permutation_audit_distinguishes_prior_vs_ms2(self):
        rng = np.random.default_rng(0)
        rows = []
        for i in range(40):
            for r in range(1, 6):
                is_true = int(r == 3)
                rows.append({
                    "molecule_id": f"m{i}",
                    "baseline_rank": r,
                    "label": is_true,
                    "ms2_sig": 0.9 if is_true else float(rng.uniform(0.0, 0.3)),
                    "prior_sig": -float(r),
                    "fold": i % 5,
                })
        df = pd.DataFrame(rows)
        ms2_audit = spectral_permutation_audit(df, lambda f: f["ms2_sig"].to_numpy(), ["ms2_sig"], n_repeats=5, seed=7)
        prior_audit = spectral_permutation_audit(df, lambda f: f["prior_sig"].to_numpy(), ["ms2_sig"], n_repeats=5, seed=7)
        self.assertGreater(ms2_audit["ms2_attribution"], 0.4)
        self.assertAlmostEqual(prior_audit["ms2_attribution"], 0.0, places=6)

    def test_frozen_cohorts_no_leakage_if_built(self):
        dreams_path = ROOT / "splits" / "dreams_clean_folds_v1.parquet"
        mask_path = ROOT / "splits" / "massspecgym_metric_keys.parquet"
        if not (dreams_path.is_file() and mask_path.is_file()):
            self.skipTest("Run scripts/run_clean_eval_baseline.py first")
        mask = set(pd.read_parquet(mask_path)["metric_key"].astype(str))
        df = pd.read_parquet(dreams_path, columns=["scorer_key", "fold_scaffold", "in_massspecgym"])
        assigned = df[df["fold_scaffold"] >= 0]
        self.assertEqual(int((assigned.groupby("scorer_key")["fold_scaffold"].nunique() > 1).sum()), 0)
        disjoint_keys = set(df.loc[~df["in_massspecgym"], "scorer_key"].astype(str))
        self.assertEqual(len(disjoint_keys & mask), 0)

    def test_paired_compare_bootstrap(self):
        base = pd.DataFrame({"molecule_id": [f"m{i}" for i in range(20)], "mrr25": [0.5]*20, "top1": [0]*20, "recall25": [1]*20, "fold": [i%5 for i in range(20)]})
        cand = pd.DataFrame({"molecule_id": [f"m{i}" for i in range(20)], "mrr25": [1.0]*20, "top1": [1]*20, "recall25": [1]*20, "fold": [i%5 for i in range(20)]})
        res = paired_compare(base, cand, n_boot=200, seed=42)
        self.assertAlmostEqual(res["delta_mrr25"], 0.5, places=6)
        self.assertEqual(res["fold_wins"], 5)


if __name__ == "__main__":
    unittest.main()
