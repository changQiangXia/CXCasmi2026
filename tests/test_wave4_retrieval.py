from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.exact_mass_retrieval import ExactMassPoolBank, apply_tail_breakout_lock  # noqa: E402
from src.train_wave3_candidates import apply_top_k_tail_lock, compute_tail_spearman  # noqa: E402


class ExactMassBankTests(unittest.TestCase):
    def test_searchsorted_ppm_and_exclude_keys(self) -> None:
        vectors = np.eye(5, 512, dtype=np.float16)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bank.npz"
            np.savez(
                path,
                masses=np.array([99.998, 99.9985, 100.0, 100.0015, 100.002], dtype=np.float32),
                emb_512=vectors,
                smiles=np.asarray(["a", "b", "c", "d", "e"], dtype=object),
                metric_keys=np.asarray(["A", "B", "C", "D", "E"], dtype=object),
                formulas=np.asarray(["C"] * 5, dtype=object),
                src_mask=np.asarray([2] * 5, dtype=np.uint8),
            )
            bank = ExactMassPoolBank(path)
            hits = bank.retrieve_exact_mass(
                np.eye(1, 512, dtype=np.float32)[0],
                100.0,
                ppm_tol=10.0,
                top_k=5,
                exclude_keys={"A"},
            )
            keys = [row["metric_key"] for row in hits]
            self.assertNotIn("A", keys)
            self.assertIn("C", keys)
            self.assertNotIn("B", keys)
            self.assertNotIn("D", keys)
            self.assertTrue(all(abs(row["ppm"]) <= 10.0 for row in hits))


def tail_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "molecule_id": ["m"] * 25,
            "baseline_rank": np.arange(1, 26),
            "base_score": -np.arange(1, 26, dtype=float),
            "library_max": [0.2] * 25,
            "label": [1] + [0] * 24,
            "formula": ["C10"] * 25,
            "in_massspecgym": [False] * 25,
        }
    )


class TailBreakoutTests(unittest.TestCase):
    def test_nonunanimous_evidence_keeps_static_lock(self) -> None:
        frame = tail_frame()
        raw = -np.arange(25, dtype=float)
        static = apply_top_k_tail_lock(frame, raw, base_weight=0.35, top_k=10)
        gate = apply_tail_breakout_lock(
            frame,
            raw,
            np.zeros(25),
            np.zeros(25),
            base_weight=0.35,
            top_k=10,
        )
        np.testing.assert_allclose(gate, static)
        gate_one_channel = apply_tail_breakout_lock(
            frame,
            raw,
            np.full(25, 2.0),
            np.zeros(25),
            base_weight=0.35,
            top_k=10,
        )
        np.testing.assert_allclose(gate_one_channel, static)

    def test_unanimous_superhit_breaks_out_and_tail_stays_stable(self) -> None:
        frame = tail_frame()
        raw = -np.arange(25, dtype=float)
        raw[14] = 5.0
        dreams = np.zeros(25)
        fr = np.zeros(25)
        dreams[14] = 2.3
        fr[14] = 1.8
        gate = apply_tail_breakout_lock(
            frame,
            raw,
            dreams,
            fr,
            base_weight=0.35,
            top_k=10,
        )
        head = np.argsort(-gate, kind="mergesort")[:10]
        self.assertIn(14, head)
        self.assertGreaterEqual(compute_tail_spearman(frame, gate, min_rank=6), 0.80)


class UnifiedPoolTests(unittest.TestCase):
    def test_unified_schema_and_mass_sort(self) -> None:
        path = ROOT / "data" / "unified_pool_structures_v1.parquet"
        self.assertTrue(path.is_file(), "run build_dreams_v3_pool_bank.py first")
        frame = pd.read_parquet(path)
        self.assertEqual(
            list(frame.columns),
            ["metric_key", "smiles", "mass", "formula", "src_mask"],
        )
        self.assertTrue(np.all(np.diff(frame["mass"].to_numpy(dtype=float)) >= 0))
        self.assertFalse(frame["metric_key"].duplicated().any())
        self.assertTrue(frame["src_mask"].between(1, 7).all())


if __name__ == "__main__":
    unittest.main()
