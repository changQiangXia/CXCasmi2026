#!/usr/bin/env python3
"""Comprehensive verification suite for Strong Candidates S1 & S2 (unittest)."""

from __future__ import annotations

import ast
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.candidate_postprocess import load_submission, save_submission
from src.s1_s2_features import build_aligned_feature_matrix
from src.s1_s2_runtime import (
    _build_features_runtime,
    apply_strong_candidate,
    audit_strong_submission,
)

FIXTURE_DIR = ROOT / "experiments" / "candidate-fixtures-20261203"
S1_NB = ROOT / "notebooks" / "submission" / "candidate-s1-meta-frag-rerank" / "casmi26-parent-spectrum-reranking.ipynb"
S2_NB = ROOT / "notebooks" / "submission" / "candidate-s2-dreams-multifamily" / "casmi26-parent-spectrum-reranking.ipynb"
S1_MODEL_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v1" / "s1"
S2_BUNDLE_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v1" / "s2"
UNIFIED_BUNDLE_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v1"


class TestStrongCandidates(unittest.TestCase):
    def test_feature_parity_train_vs_runtime(self) -> None:
        cb = pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_full_channels.parquet").head(250)
        for inc_d in (False, True):
            X_train, cols = build_aligned_feature_matrix(cb, include_dreams=inc_d)
            X_rt = _build_features_runtime(cb, include_dreams=inc_d)[cols]
            np.testing.assert_allclose(
                X_train.to_numpy(dtype=np.float32),
                X_rt.to_numpy(dtype=np.float32),
                rtol=1e-5,
                atol=1e-5,
            )

    def test_notebooks_valid_json_and_python_syntax(self) -> None:
        for nb_path in (S1_NB, S2_NB):
            self.assertTrue(nb_path.is_file(), f"Missing {nb_path}")
            self.assertLess(nb_path.stat().st_size, 1_048_576, f"{nb_path.name} exceeds Kaggle 1 MB source limit!")
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            self.assertEqual(len(nb["cells"]), 38)
            for idx, cell in enumerate(nb["cells"]):
                if cell.get("cell_type") == "code":
                    src = "".join(cell.get("source", []))
                    # Filter Jupyter line magics if any
                    clean = "\n".join("" if l.lstrip().startswith(("!", "%")) else l for l in src.splitlines())
                    ast.parse(clean, filename=f"{nb_path.name}:cell_{idx}")
            # Verify metadata is private and offline
            meta = json.loads((nb_path.parent / "kernel-metadata.json").read_text(encoding="utf8"))
            self.assertTrue(meta["is_private"])
            self.assertFalse(meta["enable_internet"])
            self.assertTrue(meta["enable_gpu"])

    def test_s1_end_to_end_local_smoke_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            for fn in ("baseline_submission.csv", "submission_before_vt.csv", "frozen_candidate_evidence.parquet", "effective_query_spectra.parquet"):
                shutil.copy2(FIXTURE_DIR / fn, wdir / fn)
            shutil.copy2(wdir / "baseline_submission.csv", wdir / "submission.csv")

            ctrl = load_submission(wdir / "submission.csv")
            revised, report = apply_strong_candidate(ctrl, wdir, S1_MODEL_DIR, mode="s1_meta_frag_rerank")
            audit = audit_strong_submission(ctrl, revised)
            self.assertTrue(audit["exact_candidate_set_preserved"])
            self.assertEqual(audit["molecules"], len(ctrl))
            # 12 real 25-cand molecules = 300/688 = 0.436 of rows have real spectra in commit fixture
            self.assertGreater(report["fr_valid_fraction"], 0.40)

            # Verify Class-1 guard invariant on molecules >= guard_tau
            ev = pd.read_parquet(wdir / "frozen_candidate_evidence.parquet")
            tau = report["guard_tau"]
            for mid, g in ev.groupby("molecule_id"):
                if float(g["library_max"].fillna(0.0).max()) >= tau:
                    self.assertEqual(revised[str(mid)], ctrl[str(mid)])

    def test_s2_end_to_end_local_smoke_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wdir = Path(tmp)
            for fn in ("baseline_submission.csv", "submission_before_vt.csv", "frozen_candidate_evidence.parquet", "effective_query_spectra.parquet"):
                shutil.copy2(FIXTURE_DIR / fn, wdir / fn)
            shutil.copy2(wdir / "baseline_submission.csv", wdir / "submission.csv")

            ctrl = load_submission(wdir / "submission.csv")
            revised, report = apply_strong_candidate(ctrl, wdir, S2_BUNDLE_DIR, mode="s2_dreams_multifamily")
            audit = audit_strong_submission(ctrl, revised)
            self.assertTrue(audit["exact_candidate_set_preserved"])
            self.assertEqual(audit["molecules"], len(ctrl))
            self.assertTrue(report["include_dreams"])
            self.assertTrue(report["include_setmlp"])
            self.assertGreater(report["fr_valid_fraction"], 0.40)

    def test_s1_and_s2_real_cohort_b_end_to_end_reranking(self) -> None:
        """Verify BOTH S1 and S2 actually reorder real Class-2 molecules with real MS/MS spectra."""
        cb = pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_full_channels.parquet")
        panel_spec = (
            ROOT
            / "notebooks"
            / "repro"
            / "strongest-0.517"
            / "input"
            / "datasets"
            / "sanpier-catalogue-experiment-saner"
            / "catalogue_replay_checkpoint"
            / "panel"
            / "test.parquet"
        )
        # Take 15 molecules including known Class-2 rescue targets (BPUUTJYZVRPSTP, QPTDANVHUQSHTM, YJSWRSJFSXVBHG, WYYKRDVIBOEORL)
        target_mids = [
            "holdout_BPUUTJYZVRPSTP",
            "holdout_QPTDANVHUQSHTM",
            "holdout_YJSWRSJFSXVBHG",
            "holdout_WYYKRDVIBOEORL",
            "holdout_TVPFQIMNICUOPY",
        ]
        extra = [m for m in cb["molecule_id"].unique().tolist() if m not in target_mids][:10]
        mids = target_mids + extra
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

            rev1, rep1 = apply_strong_candidate(ctrl, wdir, S1_MODEL_DIR, mode="s1_meta_frag_rerank")
            rev2, rep2 = apply_strong_candidate(ctrl, wdir, S2_BUNDLE_DIR, mode="s2_dreams_multifamily")
            self.assertTrue(audit_strong_submission(ctrl, rev1)["exact_candidate_set_preserved"])
            self.assertTrue(audit_strong_submission(ctrl, rev2)["exact_candidate_set_preserved"])
            self.assertGreater(rep1["fr_valid_fraction"], 0.99)
            self.assertGreater(rep2["fr_valid_fraction"], 0.99)
            self.assertGreater(rep1["changed_molecules"], 0)
            self.assertGreater(rep2["changed_molecules"], 0)
            # Class-1 molecule holdout_TVPFQIMNICUOPY (lib=0.94 >= 0.90) MUST be preserved identically!
            self.assertEqual(rev1["holdout_TVPFQIMNICUOPY"], ctrl["holdout_TVPFQIMNICUOPY"])
            self.assertEqual(rev2["holdout_TVPFQIMNICUOPY"], ctrl["holdout_TVPFQIMNICUOPY"])

    def test_s1_and_s2_cell36_exec_smoke(self) -> None:
        """Execute the ACTUAL generated Cell 36 of S1 and S2 notebooks on the 0.517 fixture."""
        for label, nb_path, _ in [
            ("S1", S1_NB, False),
            ("S2", S2_NB, True),
        ]:
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            cell36_src = "".join(nb["cells"][36]["source"])
            with tempfile.TemporaryDirectory() as tmp:
                wdir = Path(tmp)
                for fn in ("baseline_submission.csv", "submission_before_vt.csv", "submission_before_agree.csv", "frozen_candidate_evidence.parquet", "effective_query_spectra.parquet", "vt_lists.json"):
                    shutil.copy2(FIXTURE_DIR / fn, wdir / fn)
                shutil.copy2(wdir / "baseline_submission.csv", wdir / "submission.csv")
                os.symlink(UNIFIED_BUNDLE_DIR, wdir / "strong_bundle_override")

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
