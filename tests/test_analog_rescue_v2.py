#!/usr/bin/env python3
"""Unit tests for T5 MS2-Verified Class-3 Analog Rescue."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analog_rescue_v2 import apply_ms2_verified_analog_rescue


class TestAnalogRescueV2(unittest.TestCase):
    def test_ms2_gate_rejects_false_positive_and_routes_tier1_tier2(self) -> None:
        sub = {
            "m_class1": ["CCO", "CCC", "CCN", "CCCl", "CCBr"],
            "m_tier1": ["CCO", "CCC", "CCN", "CCCl", "CCBr"],
            "m_tier2": ["CCO", "CCC", "CCN", "CCCl", "CCBr"],
            "m_reject": ["CCO", "CCC", "CCN", "CCCl", "CCBr"],
        }
        analog = {
            "m_class1": {"direct": 0.1, "cands": {"K1": 0.5}, "smiles": {"K1": "CCCCO"}},
            "m_tier1": {"direct": 0.2, "cands": {"K2": -0.3}, "smiles": {"K2": "CCCCO"}},
            "m_tier2": {"direct": 0.2, "cands": {"K3": -0.1}, "smiles": {"K3": "CCCCN"}},
            "m_reject": {"direct": 0.2, "cands": {"K4": 0.9}, "smiles": {"K4": "CCCCCl"}},
        }
        lib_max = {"m_class1": 0.92, "m_tier1": 0.40, "m_tier2": 0.40, "m_reject": 0.40}
        pool_stats = {
            m: {"fr_med": 0.0, "fr_std": 1.0, "dreams_med": 0.0, "dreams_std": 1.0}
            for m in sub
        }

        def score_fn(mid: str, smis: list[str]) -> dict[str, np.ndarray]:
            if mid == "m_tier1":
                return {"fr": np.array([1.0]), "dreams": np.array([0.8])}  # corrob = +0.9 -> Tier 1 (Rank 2)
            if mid == "m_tier2":
                return {"fr": np.array([0.1]), "dreams": np.array([0.1])}  # corrob = +0.1 -> Tier 2 (Rank 4)
            return {"fr": np.array([-0.8]), "dreams": np.array([-0.5])}    # corrob < 0 -> REJECT!

        rev, audit = apply_ms2_verified_analog_rescue(
            sub, analog, lib_max_by_mid=lib_max, pool_ms2_stats=pool_stats,
            score_analog_fn=score_fn, live=True, top_share=1.0,
        )
        # Class-1 untouched
        self.assertEqual(rev["m_class1"], sub["m_class1"])
        # Rank-1 locked on all
        for m in sub:
            self.assertEqual(rev[m][0], sub[m][0])
        # Tier-1 inserted at Rank 2 (index 1)
        self.assertEqual(rev["m_tier1"][1], "CCCCO")
        # Tier-2 inserted at Rank 4 (index 3), Ranks 1-3 untouched!
        self.assertEqual(rev["m_tier2"][:3], sub["m_tier2"][:3])
        self.assertEqual(rev["m_tier2"][3], "CCCCN")
        # MS2-contradicted analog rejected despite high pred=0.9!
        self.assertEqual(rev["m_reject"], sub["m_reject"])
        self.assertEqual(audit["rejected_by_ms2"], 1)
        self.assertEqual(audit["tier1_rank2"], 1)
        self.assertEqual(audit["tier2_rank4"], 1)

        # Dry run (live=False) never mutates submission
        rev_dry, audit_dry = apply_ms2_verified_analog_rescue(
            sub, analog, lib_max_by_mid=lib_max, pool_ms2_stats=pool_stats,
            score_analog_fn=score_fn, live=False, top_share=1.0,
        )
        self.assertEqual(rev_dry, sub)
        self.assertEqual(audit_dry["changed"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
