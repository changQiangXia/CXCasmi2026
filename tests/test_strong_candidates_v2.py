#!/usr/bin/env python3
"""Comprehensive verification suite for Strong Candidates S1-v2 & S2-v2."""

from __future__ import annotations

import ast
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_postprocess import load_submission
from src.s1_s2_v2_runtime import (
    _build_features_v2_rt,
    apply_strong_candidate_v2,
    audit_strong_submission_v2,
)
from src.train_s1_s2_v2 import build_v2_features

FIXTURE_DIR = ROOT / "experiments" / "candidate-fixtures-20261203"
S1_NB = ROOT / "notebooks" / "submission" / "candidate-s1-v2-pure-ms2" / "casmi26-parent-spectrum-reranking.ipynb"
S2_NB = ROOT / "notebooks" / "submission" / "candidate-s2-v2-dreams-apex" / "casmi26-parent-spectrum-reranking.ipynb"
BUNDLE_V2 = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v2"


class TestStrongCandidatesV2(unittest.TestCase):
    def test_v2_feature_parity_train_vs_runtime(self) -> None:
        cb = pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_v2.parquet").head(250)
        for inc_d, inc_b in [(False, False), (True, True)]:
            X_tr, cols, _ = build_v2_features(cb, include_dreams=inc_d, include_gated_bio=inc_b)
            X_rt = _build_features_v2_rt(cb, include_dreams=inc_d, include_gated_bio=inc_b)[cols]
            np.testing.assert_allclose(X_tr.to_numpy(np.float32), X_rt.to_numpy(np.float32), rtol=1e-5, atol=1e-5)

    def test_v2_notebooks_under_1mb_valid_syntax_and_smiles_patch(self) -> None:
        for nb_path in (S1_NB, S2_NB):
            self.assertTrue(nb_path.is_file(), f"Missing {nb_path}")
            self.assertLess(nb_path.stat().st_size, 1_048_576, f"{nb_path} >= 1 MB")
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            self.assertEqual(len(nb["cells"]), 38)
            full_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
            self.assertIn("top.smiles.head(5)", full_text)
            for idx, cell in enumerate(nb["cells"]):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    clean = "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())
                    ast.parse(clean, filename=f"{nb_path.name}:cell_{idx}")
            meta = json.loads((nb_path.parent / "kernel-metadata.json").read_text(encoding="utf8"))
            self.assertTrue(meta["is_private"])
            self.assertFalse(meta["enable_internet"])
            self.assertTrue(meta["enable_gpu"])
            self.assertIn("intoxicatinglips/casmi26-strong-candidates-v2", meta["dataset_sources"])

    def test_v2_real_cohort_b_end_to_end_rerank_and_class1_guard(self) -> None:
        cb = pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_v2.parquet")
        panel_spec = (
            ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
            / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint" / "panel" / "test.parquet"
        )
        mids = [
            "holdout_BPUUTJYZVRPSTP",
            "holdout_QPTDANVHUQSHTM",
            "holdout_YJSWRSJFSXVBHG",
            "holdout_WYYKRDVIBOEORL",
            "holdout_TVPFQIMNICUOPY",
            "holdout_XTLDPQQUIMHNNC",
        ] + [m for m in cb["molecule_id"].unique().tolist() if m not in {
            "holdout_BPUUTJYZVRPSTP", "holdout_QPTDANVHUQSHTM", "holdout_YJSWRSJFSXVBHG",
            "holdout_WYYKRDVIBOEORL", "holdout_TVPFQIMNICUOPY", "holdout_XTLDPQQUIMHNNC",
        }][:8]
        sub_cb = cb[cb["molecule_id"].isin(mids)].sort_values(["molecule_id", "baseline_rank"])
        ctrl = {str(m): g["smiles"].astype(str).tolist() for m, g in sub_cb.groupby("molecule_id", sort=False)}
        qs = pd.read_parquet(panel_spec)
        qs = qs[qs["molecule_id"].isin(mids)].copy()

        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            sub_cb[["molecule_id", "smiles", "metric_key", "baseline_rank", "library_max", "proxy_gl", "ice", "gl"]].to_parquet(
                wdir / "frozen_candidate_evidence.parquet", index=False
            )
            qs.to_parquet(wdir / "effective_query_spectra.parquet", index=False)

            rev1, rep1 = apply_strong_candidate_v2(ctrl, wdir, BUNDLE_V2 / "s1_v2", mode="s1_v2_pure_ms2", live_analog=False)
            rev2, rep2 = apply_strong_candidate_v2(ctrl, wdir, BUNDLE_V2 / "s2_v2", mode="s2_v2_dreams_apex", live_analog=False)

            self.assertTrue(audit_strong_submission_v2(ctrl, rev1)["exact_candidate_set_preserved"])
            self.assertTrue(audit_strong_submission_v2(ctrl, rev2)["exact_candidate_set_preserved"])
            self.assertGreater(rep1["fr_valid_fraction"], 0.99)
            self.assertGreater(rep2["fr_valid_fraction"], 0.99)
            self.assertGreater(rep1["changed_molecules"], 0)
            self.assertGreater(rep2["changed_molecules"], 0)
            # Class-1 molecules (lib >= 0.90) MUST be preserved identically!
            for c1_mid in ("holdout_TVPFQIMNICUOPY", "holdout_XTLDPQQUIMHNNC"):
                self.assertEqual(rev1[c1_mid], ctrl[c1_mid])
                self.assertEqual(rev2[c1_mid], ctrl[c1_mid])
            # Anti-CV-up/LB-down Tail-Lock(11-25) invariant: Ranks 11-25 MUST stay identically ordered on EVERY molecule!
            for mid in ctrl:
                self.assertEqual(rev1[mid][10:], ctrl[mid][10:], f"S1-v2 mutated tail 11-25 on {mid}")
                self.assertEqual(rev2[mid][10:], ctrl[mid][10:], f"S2-v2 mutated tail 11-25 on {mid}")

    def test_v2_actual_cell36_exec_smoke(self) -> None:
        for label, nb_path in [("S1-v2", S1_NB), ("S2-v2", S2_NB)]:
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            cell36_src = "".join(nb["cells"][36]["source"])
            with tempfile.TemporaryDirectory() as tmp:
                wdir = Path(tmp)
                for fn in ("baseline_submission.csv", "submission_before_vt.csv", "submission_before_agree.csv", "frozen_candidate_evidence.parquet", "effective_query_spectra.parquet", "vt_lists.json"):
                    shutil.copy2(FIXTURE_DIR / fn, wdir / fn)
                shutil.copy2(wdir / "baseline_submission.csv", wdir / "submission.csv")
                os.symlink(BUNDLE_V2, wdir / "strong_bundle_override")

                old_env = os.environ.get("CASMI26_WORK_DIR")
                os.environ["CASMI26_WORK_DIR"] = str(wdir)
                try:
                    ns = {"IS_RERUN": False, "VT_RULE": {}}
                    exec(compile(cell36_src, f"{label}_cell36", "exec"), ns)
                finally:
                    if old_env is None:
                        os.environ.pop("CASMI26_WORK_DIR", None)
                    else:
                        os.environ["CASMI26_WORK_DIR"] = old_env

                receipt = json.loads((wdir / "000-candidate-receipt.json").read_text(encoding="utf8"))
                self.assertEqual(receipt["status"], "applied", f"{label} receipt: {receipt}")
                self.assertTrue(receipt["audit"]["exact_candidate_set_preserved"])
                sub_df = pd.read_csv(wdir / "submission.csv")
                self.assertEqual(list(sub_df.columns), ["molecule_id", "smiles"])
                self.assertEqual(len(sub_df), 400)
                self.assertFalse(sub_df["smiles"].isna().any())


if __name__ == "__main__":
    unittest.main(verbosity=2)
