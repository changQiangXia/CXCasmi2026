#!/usr/bin/env python3
"""Unit tests for Wave 3.3 Top-100 Upstream Recall Rescue + Strict metric_key Dedup."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.metric_key_dedup import metric_key
from src.upstream_recall_rescue import collect_upstream_extra_candidates, dedup_and_rescue_molecule


class TestUpstreamRecallRescue(unittest.TestCase):
    def test_collect_upstream_extra_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp)
            # Current top-25 has ethanol and acetone
            cur = {"M1": ["CCO", "CC(=O)C"]}
            # before_vt has a dropped real pool structure (propan-1-ol) + duplicate stereoisomer
            pd.DataFrame({"molecule_id": ["M1"], "smiles": ["CCO;CCCO;CCCCO"]}).to_csv(
                w / "submission_before_vt.csv", index=False
            )
            # analog_cands has a novel strong analog (CC(=O)O) and weak analog (ignored)
            an = {
                "M1": {
                    "direct": 0.4,
                    "cands": {"K_GOOD": 1.2, "K_WEAK": -2.0},
                    "smiles": {"K_GOOD": "CC(=O)O", "K_WEAK": "CCCCC"},
                }
            }
            (w / "analog_cands.json").write_text(json.dumps(an), encoding="utf8")
            vt = {"M1": {"smiles": ["CC(C)O", "CCO"], "s": [2.5, 1.0]}}
            (w / "vt_lists.json").write_text(json.dumps(vt), encoding="utf8")

            extras = collect_upstream_extra_candidates(w, cur, metric_key, max_extra_per_mol=10)
            self.assertIn("M1", extras)
            smis = [r["smiles"] for r in extras["M1"]]
            self.assertIn("CCCO", smis)
            self.assertIn("CCCCO", smis)
            self.assertIn("CC(=O)O", smis)
            self.assertIn("CC(C)O", smis)
            self.assertNotIn("CCCCC", smis)  # below analog_min_pred
            self.assertNotIn("CCO", smis)    # already in current

    def test_dedup_backfill_and_rescue_protects_rank1(self) -> None:
        # Rank 1 and Rank 2 are stereoisomers (same metric_key!) -> duplicate must be removed & backfilled
        ranked = ["N[C@@H](C)C(=O)O", "NC(C)C(=O)O", "CCO", "CCCO", "CCCCO"]
        top_dreams = np.array([0.80, 0.79, 0.20, 0.15, 0.10], dtype=np.float32)
        top_fr = np.array([0.70, 0.69, 0.25, 0.20, 0.15], dtype=np.float32)

        extras = [
            {
                "smiles": "CC(=O)O",
                "metric_key": metric_key("CC(=O)O"),
                "dreams_score": 0.99,  # strong dual-orthogonal rescue hit!
                "fr_score": 0.95,
                "phys_score": 0.5,
                "abs_ppm": 2.1,
                "source": "before_vt",
            },
            {
                "smiles": "CC(C)O",
                "metric_key": metric_key("CC(C)O"),
                "dreams_score": 0.30,
                "fr_score": 0.30,
                "phys_score": 0.0,
                "abs_ppm": 3.0,
                "source": "vt",
            },
        ]
        out, audit = dedup_and_rescue_molecule(
            ranked, top_dreams, top_fr, extras, metric_key, library_max=0.45, top_k=5
        )
        self.assertEqual(len(out), 5)
        self.assertEqual(out[0], "N[C@@H](C)C(=O)O")  # Rank-1 strictly protected!
        self.assertEqual(audit["dups_removed"], 1)
        self.assertEqual(audit["backfilled"], 1)
        self.assertEqual(len({metric_key(s) for s in out}), 5)  # 100% unique metric_keys

    def test_class1_never_rescued_with_novel(self) -> None:
        ranked = ["CCO", "CCCO", "CCCCO", "CCCCCO", "CC(=O)C"]
        top_dreams = np.array([0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float32)
        top_fr = np.array([0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float32)
        extras = [
            {
                "smiles": "CC(=O)O",
                "metric_key": metric_key("CC(=O)O"),
                "dreams_score": 2.0,
                "fr_score": 2.0,
                "abs_ppm": 1.0,
                "source": "before_vt",
            }
        ]
        out, audit = dedup_and_rescue_molecule(
            ranked, top_dreams, top_fr, extras, metric_key, library_max=0.95, top_k=5
        )
        self.assertEqual(audit["rescued"], 0)
        self.assertEqual(out, ranked)


if __name__ == "__main__":
    unittest.main()
