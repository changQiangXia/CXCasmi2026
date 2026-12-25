from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.adduct_physics import (  # noqa: E402
    ADDUCT_MULT,
    ADDUCT_OFFSETS,
    build_adduct_physics_features,
    compute_candidate_smarts_physics,
    extract_mol_ionization_profile,
    neutral_mass_from_adduct,
)
from src.metric_key_dedup import deduplicate_and_backfill, metric_key  # noqa: E402


class AdductTests(unittest.TestCase):
    def test_dimer_and_charge_mass_inversion(self) -> None:
        precursor = ADDUCT_MULT["[2M+H]+"] * 300.0 + ADDUCT_OFFSETS["[2M+H]+"]
        self.assertAlmostEqual(neutral_mass_from_adduct(precursor, "[2M+H]+"), 300.0)
        doubly = ADDUCT_MULT["[M+2H]2+"] * 300.0 + ADDUCT_OFFSETS["[M+2H]2+"]
        self.assertAlmostEqual(neutral_mass_from_adduct(doubly, "[M+2H]2+"), 300.0)

    def test_ionization_profile_dual_mode_bpi(self) -> None:
        spectra = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1", "m2"],
                "adduct": ["[M+H]+", "[M-H]-", "[M+Na]+"],
                "ionization_mode": ["positive", "negative", "positive"],
                "base_peak_intensity": [10.0, 2.0, 1.0],
            }
        )
        profile = extract_mol_ionization_profile(spectra)
        self.assertEqual(int(profile.loc["m1", "has_dual_mode"]), 1)
        self.assertEqual(int(profile.loc["m1", "has_dual_bpi"]), 1)
        expected = np.log1p(10.0) - np.log1p(2.0)
        self.assertAlmostEqual(profile.loc["m1", "log_pos_neg_bpi_ratio"], expected)
        self.assertEqual(int(profile.loc["m2", "has_na_adduct"]), 1)

    def test_smarts_counts_and_two_isomer_non_degeneracy(self) -> None:
        physics = compute_candidate_smarts_physics(["CC(=O)O", "c1ccccc1O"])
        self.assertEqual(float(physics.iloc[0]["n_carboxyl"]), 1.0)
        self.assertEqual(float(physics.iloc[1]["n_phenol"]), 1.0)
        cand = pd.DataFrame(
            {
                "molecule_id": ["q", "q"],
                "smiles": ["CC(=O)O", "CCO"],
            },
            index=[10, 11],
        )
        spectra = pd.DataFrame(
            {
                "molecule_id": ["q", "q"],
                "adduct": ["[M-H]-", "[M+H]+"],
                "ionization_mode": ["negative", "positive"],
                "base_peak_intensity": [1.0, 1.0],
            }
        )
        features = build_adduct_physics_features(cand, spectra)
        self.assertEqual(list(features.index), [10, 11])
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        values = features["adduct_smarts_total_compat_z"].to_numpy()
        self.assertFalse(np.allclose(np.abs(values), 1.0))
        self.assertGreater(features.loc[10, "adduct_smarts_neg_match"], 0.0)


class MetricDedupTests(unittest.TestCase):
    def test_stereo_and_tautomer_are_same_metric_key(self) -> None:
        stereo = metric_key("N[C@@H](C)C(=O)O")
        flat = metric_key("NC(C)C(=O)O")
        self.assertIsNotNone(stereo)
        self.assertEqual(stereo, flat)

    def test_dedup_and_backfill_zero_wasted_slots(self) -> None:
        primary = ["N[C@@H](C)C(=O)O", "NC(C)C(=O)O", "CCO", "CCO", "CCN"]
        result = deduplicate_and_backfill(
            primary,
            scores=[5, 4, 3, 2, 1],
            top_k=4,
            backup_smiles=["CCC"],
        )
        self.assertEqual(len(result["smiles"]), 4)
        self.assertEqual(len(result["metric_keys"]), 4)
        self.assertEqual(len(set(result["metric_keys"])), 4)
        self.assertEqual(result["smiles"][-1], "CCC")
        self.assertEqual(result["scores"], [5.0, 3.0, 1.0, 0.0])


class CohortNP1500InvariantsTests(unittest.TestCase):
    def test_cohort_np1500_zero_leakage_and_schema(self) -> None:
        from pathlib import Path
        import json

        root = Path(__file__).resolve().parents[1]
        p = root / "experiments" / "clean-eval-v2" / "cohort_np1500.parquet"
        s = root / "experiments" / "clean-eval-v2" / "summary.json"
        self.assertTrue(p.is_file(), f"Missing {p}")
        self.assertTrue(s.is_file(), f"Missing {s}")
        summ = json.loads(s.read_text(encoding="utf8"))
        self.assertEqual(summ["n_mols"], 1500)
        self.assertEqual(summ["cohort_b_key_overlap"], 0)
        self.assertEqual(summ["massspecgym_key_overlap"], 0)
        self.assertEqual(len(summ["fold_molecule_counts"]), 5)
        df = pd.read_parquet(p)
        self.assertEqual(df["molecule_id"].nunique(), 1500)
        self.assertFalse(df["in_massspecgym"].any())
        for col in ["dreams_v2_cos", "dreams_v2_fp", "fr_score", "adduct_smarts_total_compat"]:
            self.assertIn(col, df.columns)
            self.assertTrue(df[col].notna().mean() > 0.98)


if __name__ == "__main__":
    unittest.main()
