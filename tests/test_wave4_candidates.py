#!/usr/bin/env python3
"""End-to-end verification suite for Wave-4 Strong Candidates S5-v4 & S6-v4."""

from __future__ import annotations

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "kaggle_datasets" / "casmi26-strong-candidates-v4"
S5_NB_DIR = ROOT / "notebooks" / "submission" / "candidate-s5-v4-super0521-omnirep"
S6_NB_DIR = ROOT / "notebooks" / "submission" / "candidate-s6-v4-pure-ms2-omnirep"
REPORT_PATH = ROOT / "experiments" / "wave4-final" / "report.json"


class TestWave4Candidates(unittest.TestCase):
    def test_wave4_metrics_and_non_degradation(self) -> None:
        self.assertTrue(REPORT_PATH.is_file())
        rep = json.loads(REPORT_PATH.read_text(encoding="utf8"))
        self.assertGreater(rep["level1_np_core_v4"]["np1500_oof"]["mrr25"], 0.875)
        self.assertGreater(rep["level1_np_core_v4"]["cohort_b_zeroshot"]["mrr25_disj"], 0.79)
        self.assertGreater(rep["S5_v4"]["metrics"]["all"]["mrr25"], 0.940)
        for key in ("S5_v4", "S6_v4"):
            r = rep[key]
            self.assertEqual(r["tail_lock_cfg"]["r1_drops"], 0)
            self.assertGreaterEqual(r["tail_lock_cfg"]["tail_spearman_6_25"], 0.985)
            self.assertEqual(r["vs_base_all"]["worsened"], 0)
            self.assertGreater(r["spectral_permutation_audit"]["ms2_attribution_disj"], 0.03)

    def test_s6_pure_ms2_feature_purity(self) -> None:
        m = json.loads((DS_DIR / "s6_v4" / "manifest.json").read_text(encoding="utf8"))
        self.assertFalse(m["include_gated_bio"])
        for col in m["feature_names"]:
            low = col.lower()
            for bad in ("bio_", "lotus", "lpmid", "lsid", "pubchem", "src_mask", "main_rank", "prefusion_rank", "engine2_rank", "neural_"):
                self.assertNotIn(bad, low, f"S6-v4 leaked forbidden feature {col}")

    def test_notebooks_size_order_and_ast(self) -> None:
        for nb_dir, expected_id, expect_overlay in (
            (S5_NB_DIR, "intoxicatinglips/casmi26-s5-v4-super0521-omnirep", True),
            (S6_NB_DIR, "intoxicatinglips/casmi26-s6-v4-pure-ms2-omnirep", False),
        ):
            meta = json.loads((nb_dir / "kernel-metadata.json").read_text(encoding="utf8"))
            self.assertEqual(meta["id"], expected_id)
            self.assertTrue(meta["is_private"])
            self.assertTrue(meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertIn("intoxicatinglips/casmi26-strong-candidates-v4", meta["dataset_sources"])

            nb_path = nb_dir / meta["code_file"]
            self.assertLess(nb_path.stat().st_size, 1_048_576, f"{nb_path} exceeds 1 MB!")
            nb = json.loads(nb_path.read_text(encoding="utf8"))
            # Cell order: 32 analog -> 35 overlay/control -> 36 pre-icegl 759k -> 37 ICE+GL(N1) -> 38 final Wave-4!
            c32 = "".join(nb["cells"][32]["source"])
            c35 = "".join(nb["cells"][35]["source"])
            c36 = "".join(nb["cells"][36]["source"])
            c37 = "".join(nb["cells"][37]["source"])
            c38 = "".join(nb["cells"][38]["source"])
            self.assertIn("top.smiles.head(5)", c32)
            self.assertIn("pre_icegl_exact_mass_expand", c36)
            self.assertIn("ICEGL_GL_POLICY = 'N1'", c37)
            self.assertIn("apply_strong_candidate_v4", c38)
            if expect_overlay:
                self.assertIn("formula_consensus", c35)
            else:
                self.assertNotIn("apply_overlay", c35)
                self.assertIn("vt_tail_restore_pure_ms2_v4", c35)
            for idx, src in ((32, c32), (35, c35), (36, c36), (37, c37), (38, c38)):
                ast.parse(src, filename=f"{expected_id}_cell{idx}.py")

    def test_real_pre_icegl_and_final_wave4_execution_smoke(self) -> None:
        """Execute REAL packaged Cell 36 (Pre-ICE/GL 759k expand) + Cell 38 (Wave-4 final) on 4 Cohort B mols!"""
        cb = pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v4.parquet")
        spec_cb = pd.read_parquet(
            ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
            / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint" / "panel" / "test.parquet"
        )
        # Include holdout_GACDQMDRPRGCTN (the Recall=0 molecule!) + 3 other molecules!
        mids_pick = ["holdout_GACDQMDRPRGCTN"] + [m for m in cb["molecule_id"].astype(str).unique()[:4] if m != "holdout_GACDQMDRPRGCTN"][:3]
        sub_cb = cb[cb["molecule_id"].astype(str).isin(mids_pick)].copy()
        sub_spec = spec_cb[spec_cb["molecule_id"].astype(str).isin(mids_pick)].copy()

        for nb_dir, mode_name in (
            (S5_NB_DIR, "s5_v4_super0521_omnirep"),
            (S6_NB_DIR, "s6_v4_pure_ms2_omnirep"),
        ):
            meta = json.loads((nb_dir / "kernel-metadata.json").read_text(encoding="utf8"))
            nb = json.loads((nb_dir / meta["code_file"]).read_text(encoding="utf8"))
            c36_src = "".join(nb["cells"][36]["source"])
            c38_src = "".join(nb["cells"][38]["source"])

            with tempfile.TemporaryDirectory() as tmp:
                w = Path(tmp)
                os.symlink(DS_DIR, w / "strong_bundle_override")

                sub_rows, ice_dict, gl_dict, an_dict = [], {}, {}, {}
                for mid, g in sub_cb.groupby("molecule_id", sort=False):
                    g = g.sort_values("baseline_rank")
                    smis = g["smiles"].astype(str).tolist()
                    sub_rows.append({"molecule_id": str(mid), "smiles": ";".join(smis)})
                    ice_dict[str(mid)] = {s: float(v) for s, v in zip(smis, g["ice"]) if np.isfinite(v)}
                    gl_dict[str(mid)] = {s: float(v) for s, v in zip(smis, g["gl"]) if np.isfinite(v)}
                    an_dict[str(mid)] = {"direct": float(g["library_max"].iloc[0]), "cands": {}, "smiles": {}}

                pd.DataFrame(sub_rows).to_csv(w / "submission.csv", index=False)
                pd.DataFrame(sub_rows).to_csv(w / "submission_before_vt.csv", index=False)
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
                    exec(compile(c36_src, f"{mode_name}_cell36.py", "exec"), ns, ns)
                    exec(compile(c38_src, f"{mode_name}_cell38.py", "exec"), ns, ns)
                finally:
                    if old_env is None:
                        os.environ.pop("CASMI26_WORK_DIR", None)
                    else:
                        os.environ["CASMI26_WORK_DIR"] = old_env

                rec = json.loads((w / "000-candidate-receipt.json").read_text(encoding="utf8"))
                self.assertEqual(rec["status"], "applied", f"{mode_name} failed: {rec}")
                self.assertEqual(rec["rows"], 4)
                self.assertEqual(rec["report"]["dreams_v2_folds"], 5)
                self.assertEqual(rec["report"]["dreams_v3_folds"], 5)
                self.assertEqual(rec["report"]["dreams_v4_folds"], 5)
                self.assertEqual(rec["pre_icegl_expand"]["bank_structures"], 759011)


if __name__ == "__main__":
    unittest.main()
