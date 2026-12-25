from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.v2_tricks import (  # noqa: E402
    add_ms2_gated_bioprior,
    apply_class1_guard,
    assert_s1_feature_purity,
    build_hierarchical_formula_features,
    exact_quantile_rank_match,
    formula_mass,
    hypersphere_frechet_mean,
    nested_glm_margins_by_outer_fold,
    rank_match_frechet_fusion,
)


def formula_frame() -> pd.DataFrame:
    rows = []
    for molecule in ["m0", "m1"]:
        for rank in range(1, 4):
            rows.append(
                {
                    "molecule_id": molecule,
                    "formula": "C10H10O2" if rank < 3 else "C11H12O2",
                    "baseline_rank": rank,
                    "label": int(rank == 1),
                    "library_max": 0.2,
                    "fr_score": 1.0 - rank,
                    "ice": 0.5 - rank,
                    "gl": 0.3 - rank,
                    "frag_top10_le2": 0.8 - rank,
                    "frag_sqrt_share_le2": 0.7 - rank,
                    "frag_n_unexpl_top10": 0.1 * rank,
                    "cand_abs_ppm_cal": float(rank),
                    "dreams_v2_cos": 0.9 - rank,
                    "dreams_v2_fp": 0.7 - rank,
                }
            )
    return pd.DataFrame(rows)


class FormulaAndT3Tests(unittest.TestCase):
    def test_formula_mass_matches_cell35_constants(self) -> None:
        mass = formula_mass("C2H6O")
        self.assertIsNotNone(mass)
        self.assertAlmostEqual(mass, 46.04186481246, places=9)

    def test_t3_formula_and_isomer_features_are_finite(self) -> None:
        features = build_hierarchical_formula_features(formula_frame(), include_dreams=True)
        self.assertEqual(len(features), 6)
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        self.assertAlmostEqual(features.loc[0, "formula_size_frac"], 2.0 / 3.0)
        self.assertAlmostEqual(features.loc[2, "formula_size_frac"], 1.0 / 3.0)
        self.assertEqual(features.loc[2, "wf_fr_score_diff_mean_norm"], 0.0)
        self.assertGreater(features.loc[0, "wf_fr_score_diff_mean_norm"], 0.0)
        self.assertLess(features.loc[1, "wf_fr_score_diff_mean_norm"], 0.0)

    def test_t3_two_isomer_uses_molecule_scale_not_two_sample_z(self) -> None:
        features = build_hierarchical_formula_features(formula_frame())
        pair = features.loc[[0, 1], "wf_ice_diff_mean_norm"]
        self.assertTrue(np.isfinite(pair).all())
        self.assertAlmostEqual(float(pair.iloc[0] + pair.iloc[1]), 0.0, places=5)
        self.assertNotEqual(float(pair.iloc[0]), 0.0)


class T2Tests(unittest.TestCase):
    def test_quantile_match_is_untied_and_uses_baseline_tiebreak(self) -> None:
        scores = np.ones(5)
        mids = np.array(["m", "m", "m", "m", "m"])
        baseline = np.array([3, 1, 5, 2, 4])
        matched = exact_quantile_rank_match(scores, mids, baseline)
        self.assertEqual(len(np.unique(matched)), 5)
        self.assertEqual(int(np.argmax(matched)), 1)
        self.assertEqual(int(np.argmin(matched)), 2)

    def test_frechet_fusion_preserves_direction_and_unit_geometry(self) -> None:
        rng = np.random.default_rng(7)
        first = rng.normal(size=20)
        second = first + rng.normal(scale=0.05, size=20)
        fused = rank_match_frechet_fusion(
            {"first": first, "second": second},
            np.repeat(["m"], 20),
            np.arange(1, 21),
            weights=(0.5, 0.5),
        )
        self.assertTrue(np.isfinite(fused).all())
        self.assertGreater(np.corrcoef(fused, first)[0, 1], 0.95)
        matrix = np.column_stack([first, second])
        direct = hypersphere_frechet_mean(matrix, np.repeat(["m"], 20), n_iter=5)
        self.assertTrue(np.isfinite(direct).all())


class T1Tests(unittest.TestCase):
    def test_nested_margins_are_reproducible_and_ignore_outer_valid_labels(self) -> None:
        frame = formula_frame()
        frame = pd.concat([frame, frame.assign(molecule_id="m2")], ignore_index=True)
        frame = pd.concat([frame, frame.assign(molecule_id="m3")], ignore_index=True)
        frame["fold"] = np.repeat([0, 1, 2, 3], 6)
        features = ["fr_score", "ice", "gl", "frag_top10_le2"]
        first = nested_glm_margins_by_outer_fold(frame, features)
        second = nested_glm_margins_by_outer_fold(frame, features)
        np.testing.assert_allclose(
            first[0]["valid_margin"].sort_index().to_numpy(),
            second[0]["valid_margin"].sort_index().to_numpy(),
        )
        mutated = frame.copy()
        mutated.loc[mutated["fold"].eq(0) & mutated["label"].eq(0), "label"] = 1
        mutated.loc[mutated["fold"].eq(0) & mutated["label"].eq(1), "label"] = 0
        mutated.loc[mutated["fold"].eq(0) & mutated["molecule_id"].eq("m0"), "label"] = [1, 0, 0]
        third = nested_glm_margins_by_outer_fold(mutated, features)
        np.testing.assert_allclose(
            first[0]["valid_margin"].sort_index().to_numpy(),
            third[0]["valid_margin"].sort_index().to_numpy(),
        )


class T4AndH5Tests(unittest.TestCase):
    def test_s1_rejects_bio_prior_and_forbidden_channels(self) -> None:
        with self.assertRaisesRegex(ValueError, "purity"):
            assert_s1_feature_purity(["gated_bio_docs"])
        with self.assertRaisesRegex(ValueError, "purity"):
            assert_s1_feature_purity(["main_rank"])
        assert_s1_feature_purity(["fr_score", "frag_top10_le2", "library_max"])

    def test_bioprior_gate_is_zero_for_class1(self) -> None:
        frame = formula_frame()
        frame["library_max"] = [0.95, 0.95, 0.95, 0.2, 0.2, 0.2]
        for column, value in [
            ("bio_citation", 1.0),
            ("bio_origin", 1.0),
            ("bio_substances", 1.0),
            ("bio_breadth", 1.0),
            ("bio_docs", 1.0),
            ("bio_agreement", 1.0),
            ("bio_mass_score", 1.0),
            ("bio_formula_consensus", 1.0),
            ("bio_overlay_signal", 1.0),
        ]:
            frame[column] = value
        gated = add_ms2_gated_bioprior(frame)
        self.assertTrue(gated.loc[0:2, "bio_ms2_gate"].eq(0.0).all())
        self.assertTrue(
            gated.loc[0:2, [c for c in gated if c.startswith("gated_bio_")]].eq(0.0).all().all()
        )

    def test_class1_guard_restores_exact_control(self) -> None:
        frame = formula_frame()
        frame.loc[0:2, "library_max"] = 0.95
        scores = np.array([9.0, 8.0, 7.0, 3.0, 2.0, 1.0])
        guarded = apply_class1_guard(frame, scores)
        np.testing.assert_allclose(guarded[:3], 1000.0 - frame.loc[:2, "baseline_rank"].to_numpy())
        np.testing.assert_allclose(guarded[3:], scores[3:])


if __name__ == "__main__":
    unittest.main()
