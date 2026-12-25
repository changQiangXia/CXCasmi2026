from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.isomer_rerank_v2 import rerank_isomers_v2  # noqa: E402
from src.train_meta_reranker import build_query_relative_features  # noqa: E402


def pair_frame(*, library_max: float = 0.2, consensus: bool = True) -> pd.DataFrame:
    sign = 1.0 if consensus else -1.0
    return pd.DataFrame(
        {
            "molecule_id": ["m1", "m1"],
            "formula": ["C10H10O2", "C10H10O2"],
            "metric_key": ["INCUMBENT00000", "CHALLENGER0000"],
            "baseline_rank": [1, 2],
            "base_score": [0.0, -1.0],
            "library_max": [library_max, 0.1],
            "fr_score": [0.0, sign * 1.0],
            "ice": [0.0, sign * 0.8],
            "gl": [0.0, sign * 0.7],
            "frag_sqrt_share_le2": [0.1, 0.1 + sign * 0.2],
            "frag_top10_le2": [0.1, 0.1 + sign * 0.2],
        }
    )


class IsomerRerankV2Tests(unittest.TestCase):
    def test_two_isomer_strong_consensus_swaps(self) -> None:
        frame = pair_frame()
        scored = rerank_isomers_v2(frame, scales={c: 1.0 for c in frame.columns if c in {
            "fr_score", "ice", "gl", "frag_sqrt_share_le2", "frag_top10_le2"
        }})
        self.assertGreater(scored.loc[1, "isomer_v2_score"], scored.loc[0, "isomer_v2_score"])

    def test_strong_library_head_is_locked(self) -> None:
        frame = pair_frame(library_max=0.85)
        scored = rerank_isomers_v2(frame, scales={c: 1.0 for c in frame.columns if c in {
            "fr_score", "ice", "gl", "frag_sqrt_share_le2", "frag_top10_le2"
        }})
        self.assertGreater(scored.loc[0, "isomer_v2_score"], scored.loc[1, "isomer_v2_score"])

    def test_membership_and_row_order_are_preserved(self) -> None:
        frame = pair_frame()
        before = frame[["molecule_id", "metric_key"]].to_dict("records")
        scored = rerank_isomers_v2(frame, scales={c: 1.0 for c in frame.columns if c in {
            "fr_score", "ice", "gl", "frag_sqrt_share_le2", "frag_top10_le2"
        }})
        self.assertEqual(before, scored[["molecule_id", "metric_key"]].to_dict("records"))
        self.assertEqual(frame["metric_key"].nunique(), scored["metric_key"].nunique())


class QueryRelativeFeatureTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        rows = []
        for group in range(12):
            for rank in range(1, 9):
                rows.append(
                    {
                        "molecule_id": f"m{group}",
                        "channel_a": rng.normal(size=1)[0],
                        "channel_b": rng.normal(size=1)[0],
                        "channel_c": np.nan if rank == 2 else rng.normal(size=1)[0],
                        "label": int(rank == 1),
                        "fold": group % 5,
                    }
                )
        self.frame = pd.DataFrame(rows)

    def test_query_relative_features_are_finite(self) -> None:
        features = build_query_relative_features(
            self.frame, group_col="molecule_id", feature_cols=["channel_a", "channel_b", "channel_c"]
        )
        self.assertEqual(len(features), len(self.frame))
        self.assertTrue(np.isfinite(features.to_numpy()).all())
        self.assertFalse(any("label" in c or "fold" in c for c in features.columns))

    def test_query_relative_features_are_order_independent(self) -> None:
        expected = build_query_relative_features(
            self.frame, group_col="molecule_id", feature_cols=["channel_a", "channel_b", "channel_c"]
        )
        shuffled = self.frame.sample(frac=1.0, random_state=19)
        actual = build_query_relative_features(
            shuffled, group_col="molecule_id", feature_cols=["channel_a", "channel_b", "channel_c"]
        ).sort_index()
        pd.testing.assert_frame_equal(expected.sort_index(), actual, check_exact=False, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
