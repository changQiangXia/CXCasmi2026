#!/usr/bin/env python3
"""End-to-end verification suite for Wave-3 Strong Candidates S3-v3 & S4-v3."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v3"
S3_NB_DIR = ROOT / "notebooks" / "submission" / "candidate-s3-v3-super0521-dreams"
S4_NB_DIR = ROOT / "notebooks" / "submission" / "candidate-s4-v3-pure-ms2-fortress"
REPORT_PATH = ROOT / "experiments" / "wave3-final" / "report.json"


class TestWave3Candidates(unittest.TestCase):
    def test_report_metrics_and_non_degradation(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        rep = json.loads(REPORT_PATH.read_text(encoding="utf8"))
        self.assertGreater(rep["dreams_v3_5fold"]["cb_disj_cos_auc"], 0.89)
        self.assertGreater(rep["dreams_v3_5fold"]["np1500_oof_auc"], 0.90)
        self.assertGreater(rep["level1_np_core"]["cohort_b_zeroshot"]["auc_disj"], 0.90)
        for key in ("S3_v3", "S4_v3"):
            r = rep[key]
            self.assertEqual(r["tail_lock_cfg"]["r1_drops"], 0, f"{key} dropped Rank-1!")
            self.assertGreaterEqual(r["tail_lock_cfg"]["tail_spearman_6_25"], 0.95, f"{key} tail scrambled!")
            self.assertGreater(r["vs_base_disj"]["delta_mrr25"], 0.0, f"{key} degraded Cohort-B DISJ!")
            self.assertGreater(r["spectral_permutation_audit"]["ms2_attribution_disj"], 0.02, f"{key} weak MS2 attribution!")

    def test_s4_pure_ms2_feature_purity(self) -> None:
        m = json.loads((DS_DIR / "s4_v3" / "manifest.json").read_text(encoding="utf8"))
        self.assertFalse(m["include_gated_bio"])
        for col in m["feature_names"]:
            low = col.lower()
            for bad in ("bio_", "lotus", "lpmid", "lsid", "pubchem", "src_mask", "main_rank", "prefusion_rank", "engine2_rank", "neural_"):
                self.assertNotIn(bad, low, f"S4-v3 leaked forbidden feature {col}")

    def test_notebooks_size_metadata_and_ast(self) -> None:
        for nb_dir, expected_id, expect_overlay in (
            (S3_NB_DIR, "intoxicatinglips/casmi26-s3-v3-super0521-dreams", True),
            (S4_NB_DIR, "intoxicatinglips/casmi26-s4-v3-pure-ms2-fortress", False),
        ):
            meta = json.loads((nb_dir / "kernel-metadata.json").read_text(encoding="utf8"))
            self.assertEqual(meta["id"], expected_id)
            self.assertTrue(meta["is_private"])
            self.assertTrue(meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertIn("intoxicatinglips/casmi26-strong-candidates-v3", meta["dataset_sources"])

            nb_path = nb_dir / meta["code_file"]
            self.assertTrue(nb_path.is_file())
            self.assertLess(nb_path.stat().st_size, 1_048_576, f"{nb_path} exceeds 1 MB!")
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            c32 = "".join(nb["cells"][32]["source"])
            c35 = "".join(nb["cells"][35]["source"])
            c36 = "".join(nb["cells"][36]["source"])
            c37 = "".join(nb["cells"][37]["source"])
            self.assertIn("top.smiles.head(5)", c32)
            self.assertIn("ICEGL_GL_POLICY = 'N1'", c36)
            if expect_overlay:
                self.assertIn("formula_consensus", c35)
            else:
                self.assertNotIn("apply_overlay", c35)
                self.assertIn("vt_tail_restore_pure_ms2", c35)
            for idx, src in ((32, c32), (35, c35), (36, c36), (37, c37)):
                ast.parse(src, filename=f"{expected_id}_cell{idx}.py")

    def test_dataset_sha256_integrity(self) -> None:
        sums_p = DS_DIR / "SHA256SUMS.txt"
        self.assertTrue(sums_p.is_file())
        lines = [l.strip() for l in sums_p.read_text(encoding="utf8").splitlines() if l.strip()]
        self.assertGreaterEqual(len(lines), 50)
        # Verify 10 DreaMS checkpoints + code/src exist
        for f in range(5):
            self.assertTrue((DS_DIR / "dreams_shared" / f"dreams_msalign_v2_fold{f}.pt").is_file())
            self.assertTrue((DS_DIR / "dreams_shared" / f"dreams_msalign_v3_fold{f}.pt").is_file())
        for line in lines[:10]:
            digest, rel = line.split(None, 1)
            p = DS_DIR / rel
            self.assertTrue(p.is_file(), f"Missing {p}")
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(h, digest)

    def test_real_cell37_execution_smoke_both_candidates(self) -> None:
        """Execute the REAL packaged Cell 37 of BOTH S3-v3 & S4-v3 on 4 real Cohort B molecules."""
        cb = pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v3.parquet")
        spec_cb = pd.read_parquet(
            ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
            / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint" / "panel" / "test.parquet"
        )
        sample_mids = cb["molecule_id"].astype(str).unique()[:4].tolist()
        sub_cb = cb[cb["molecule_id"].astype(str).isin(sample_mids)].copy()
        sub_spec = spec_cb[spec_cb["molecule_id"].astype(str).isin(sample_mids)].copy()

        for nb_dir, mode_name in (
            (S3_NB_DIR, "s3_v3_super0521_dreams"),
            (S4_NB_DIR, "s4_v3_pure_ms2_fortress"),
        ):
            meta = json.loads((nb_dir / "kernel-metadata.json").read_text(encoding="utf8"))
            nb = json.loads((nb_dir / meta["code_file"]).read_text(encoding="utf8"))
            c37_src = "".join(nb["cells"][37]["source"])

            with tempfile.TemporaryDirectory() as tmp:
                w = Path(tmp)
                os.symlink(DS_DIR, w / "strong_bundle_override")

                # Write realistic submission.csv + submission_before_vt.csv + live ice/gl + evidence + spectra
                sub_rows = []
                ice_dict, gl_dict, an_dict = {}, {}, {}
                for mid, g in sub_cb.groupby("molecule_id", sort=False):
                    g = g.sort_values("baseline_rank")
                    smis = g["smiles"].astype(str).tolist()
                    sub_rows.append({"molecule_id": str(mid), "smiles": ";".join(smis)})
                    ice_dict[str(mid)] = {s: float(v) for s, v in zip(smis, g["ice"]) if np.isfinite(v)}
                    gl_dict[str(mid)] = {s: float(v) for s, v in zip(smis, g["gl"]) if np.isfinite(v)}
                    an_dict[str(mid)] = {"direct": float(g["library_max"].iloc[0]), "cands": {}, "smiles": {}}

                pd.DataFrame(sub_rows).to_csv(w / "submission.csv", index=False)
                # Simulate real Kaggle backfill case: molecule 0 has shortlist < 25 + extra novel candidate in before_vt!
                bvt_rows = [dict(r) for r in sub_rows]
                short_smis = bvt_rows[0]["smiles"].split(";")[:5]
                sub_rows_short = [dict(r) for r in sub_rows]
                sub_rows_short[0]["smiles"] = ";".join(short_smis)
                pd.DataFrame(sub_rows_short).to_csv(w / "submission.csv", index=False)
                bvt_rows[0]["smiles"] = ";".join(short_smis + ["CC(=O)OC1=CC=CC=C1C(=O)O"])
                pd.DataFrame(bvt_rows).to_csv(w / "submission_before_vt.csv", index=False)
                sub_cb[["molecule_id", "metric_key", "library_max", "proxy_gl", "ice", "gl"]].to_parquet(
                    w / "frozen_candidate_evidence.parquet", index=False
                )
                sub_spec.to_parquet(w / "effective_query_spectra.parquet", index=False)
                (w / "ice_work").mkdir()
                (w / "gl_work").mkdir()
                (w / "ice_work" / "ice_out.json").write_text(json.dumps(ice_dict), encoding="utf8")
                (w / "gl_work" / "gl_out.json").write_text(json.dumps(gl_dict), encoding="utf8")
                (w / "analog_cands.json").write_text(json.dumps(an_dict), encoding="utf8")

                old_env = os.environ.get("CASMI26_WORK_DIR")
                os.environ["CASMI26_WORK_DIR"] = str(w)
                try:
                    ns = {"IS_RERUN": True}
                    exec(compile(c37_src, f"{mode_name}_cell37.py", "exec"), ns, ns)
                finally:
                    if old_env is None:
                        os.environ.pop("CASMI26_WORK_DIR", None)
                    else:
                        os.environ["CASMI26_WORK_DIR"] = old_env

                rec = json.loads((w / "000-candidate-receipt.json").read_text(encoding="utf8"))
                self.assertEqual(rec["status"], "applied", f"{mode_name} receipt failed: {rec}")
                self.assertEqual(rec["rows"], 4)
                self.assertEqual(rec["report"]["dreams_v2_folds"], 5)
                self.assertEqual(rec["report"]["dreams_v3_folds"], 5)
                self.assertEqual(rec["report"]["live_ice_mols"], 4)
                self.assertEqual(rec["report"]["live_gl_mols"], 4)


if __name__ == "__main__":
    unittest.main()
