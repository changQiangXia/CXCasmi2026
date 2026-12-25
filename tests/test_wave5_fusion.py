#!/usr/bin/env python3
"""Unit tests for Phase 4 Debiased Nested-CV Fusion & 2-Isomer Pairwise Arbitration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.wave5_debiased_fusion import (
    apply_two_isomer_tanh_arbitration,
    compute_weighted_mrr,
    fit_pairwise_channel_scales,
    nested_cv_optimize_simplex_weights,
    paired_bootstrap_delta,
    safe_group_z,
)


class TestWave5Fusion(unittest.TestCase):
    def test_two_isomer_tanh_arbitration_breaks_exact_tie(self) -> None:
        # Simulate kozykappa's 2-isomer pathology: base_score puts wrong isomer first,
        # channel A slightly favors wrong (margin 0.1), channel B strongly favors right (margin 1.5).
        # Standard 2-point z-score gives +-0.7071 for both -> exact tie -> NEVER swaps.
        # Continuous tanh arbitration MUST swap them, while leaving Class-1 guarded molecules UNTOUCHED!
        df = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1", "m1", "m2", "m2"],
                "formula": ["C10H12O2", "C10H12O2", "C11H14O", "C10H12O2", "C10H12O2"],
                "library_max": [0.30, 0.25, 0.10, 0.96, 0.40],
                "ch_a": [0.55, 0.45, 0.10, 0.55, 0.45],
                "ch_b": [0.10, 1.60, 0.05, 0.10, 1.60],
            }
        )
        base = np.array([0.80, 0.78, 0.20, 0.90, 0.50], dtype=np.float64)
        scales = {"ch_a": 0.50, "ch_b": 0.50}
        out = apply_two_isomer_tanh_arbitration(
            df,
            base,
            channels=["ch_a", "ch_b"],
            weights=[0.5, 0.5],
            channel_scales=scales,
            class1_guard_tau=0.90,
        )
        # m1 is NOT Class-1 guarded -> MUST swap index 0 and 1!
        self.assertGreater(out[1], out[0])
        self.assertAlmostEqual(out[1], 0.80)
        self.assertAlmostEqual(out[0], 0.78)
        self.assertAlmostEqual(out[2], 0.20)
        # m2 IS Class-1 guarded (library_max=0.96 >= 0.90) -> MUST remain strictly untouched!
        self.assertAlmostEqual(out[3], 0.90)
        self.assertAlmostEqual(out[4], 0.50)

    def test_nested_cv_simplex_recovers_signal_channel(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for fold in range(5):
            for m in range(20):
                mid = f"f{fold}_m{m}"
                for c in range(10):
                    y = 1 if c == 0 else 0
                    # strong signal in ch_good, pure noise in ch_noise
                    s_good = (1.5 if y == 1 else 0.0) + rng.normal(0, 0.4)
                    s_noise = rng.normal(0, 1.0)
                    rows.append(
                        {
                            "molecule_id": mid,
                            "fold": fold,
                            "formula": "C10H10O",
                            "label": y,
                            "test_stratum_weight": 1.0,
                            "ch_good": s_good,
                            "ch_noise": s_noise,
                        }
                    )
        df = pd.DataFrame(rows)
        scales = fit_pairwise_channel_scales(df, ["ch_good", "ch_noise"])
        self.assertGreater(scales["ch_good"], 0.02)
        res = nested_cv_optimize_simplex_weights(
            df,
            ["ch_good", "ch_noise"],
            n_random_dirichlet=60,
            seed=42,
        )
        self.assertGreater(res["mean_production_weights"]["ch_good"], 0.80)
        self.assertGreater(res["nested_oof_mrr"], 0.85)
        mrr_noise, rr_noise = compute_weighted_mrr(
            df["molecule_id"].to_numpy(),
            df["label"].to_numpy(),
            safe_group_z(df["ch_noise"].to_numpy(), df["molecule_id"].to_numpy()),
        )
        boot = paired_bootstrap_delta(res["per_mol_rr"], rr_noise, n_boot=500, seed=42)
        self.assertGreater(boot["ci95_low"], 0.0)
        self.assertGreater(res["nested_oof_mrr"], mrr_noise + 0.4)


if __name__ == "__main__":
    unittest.main()
