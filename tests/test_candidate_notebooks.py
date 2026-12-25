from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "notebooks"
    / "submission"
    / "baseline-0517"
    / "casmi26-parent-spectrum-reranking.ipynb"
)
CANDIDATES = (
    ROOT / "notebooks" / "submission" / "candidate-c1-gap-gate",
    ROOT / "notebooks" / "submission" / "candidate-c2-global-unique",
)


class CandidateNotebookTests(unittest.TestCase):
    def test_candidates_change_only_the_final_variant_cell(self) -> None:
        baseline = json.loads(BASE.read_text(encoding="utf8"))
        for directory in CANDIDATES:
            notebook = json.loads(
                (directory / BASE.name).read_text(encoding="utf8")
            )
            changed = [
                index
                for index, (before, after) in enumerate(
                    zip(baseline["cells"], notebook["cells"])
                )
                if before != after
            ]
            self.assertEqual(changed, [36], directory)
            self.assertEqual(len(notebook["cells"]), len(baseline["cells"]))

    def test_candidates_compile_and_apply_control_before_candidate(self) -> None:
        for directory in CANDIDATES:
            notebook = json.loads(
                (directory / BASE.name).read_text(encoding="utf8")
            )
            code_cells = [
                "".join(cell.get("source", []))
                for cell in notebook["cells"]
                if cell.get("cell_type") == "code"
            ]
            for index, source in enumerate(code_cells):
                compile(source, f"{directory.name}:{index}", "exec")
            variant = next(
                source
                for source in code_cells
                if "# ── Incubated candidate:" in source
            )
            control = variant.index(
                "exact_vt_tail_restore(_control_current, _control_before_vt, cutoff=4)"
            )
            candidate = variant.index("# ── Incubated candidate:")
            self.assertLess(control, candidate)

    def test_candidate_metadata_is_private(self) -> None:
        for directory in CANDIDATES:
            metadata = json.loads(
                (directory / "kernel-metadata.json").read_text(encoding="utf8")
            )
            self.assertTrue(metadata["is_private"])
            self.assertFalse(metadata["enable_internet"])

    def test_candidate_cells_reproduce_full_incubated_outputs(self) -> None:
        fixtures = ROOT / "experiments" / "candidate-fixtures-20261203"
        expected = {
            "candidate-c1-gap-gate": (
                ROOT
                / "experiments"
                / "candidates-20261203"
                / "c1-gap-gate"
                / "submission.csv"
            ),
            "candidate-c2-global-unique": (
                ROOT
                / "experiments"
                / "candidates-20261203"
                / "c2-global-unique"
                / "submission.csv"
            ),
        }
        copies = (
            ("submission_before_agree.csv", "submission.csv"),
            ("submission_before_vt.csv", "submission_before_vt.csv"),
            ("vt_lists.json", "vt_lists.json"),
            (
                "frozen_candidate_evidence.parquet",
                "frozen_candidate_evidence.parquet",
            ),
            (
                "effective_query_spectra.parquet",
                "effective_query_spectra.parquet",
            ),
        )
        for directory in CANDIDATES:
            notebook = json.loads(
                (directory / BASE.name).read_text(encoding="utf8")
            )
            variant = next(
                "".join(cell.get("source", []))
                for cell in notebook["cells"]
                if "Incubated candidate:" in "".join(cell.get("source", []))
            )
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                for source, destination in copies:
                    shutil.copy2(fixtures / source, work / destination)
                source = variant.replace(
                    'Path("/kaggle/working")', f"Path({str(work)!r})"
                )
                exec(compile(source, str(directory), "exec"), {"IS_RERUN": False})
                self.assertEqual(
                    (work / "submission.csv").read_bytes(),
                    expected[directory.name].read_bytes(),
                )
                receipt = json.loads(
                    (work / "000-candidate-receipt.json").read_text(
                        encoding="utf8"
                    )
                )
                self.assertEqual(receipt["report"]["params"]["max_changes"], 4)
                self.assertTrue(
                    receipt["audit"]["candidate_membership_preserved"]
                )
                self.assertEqual(
                    receipt["audit"]["changed_heads"],
                    receipt["report"]["counts"].get("changed_heads", 0),
                )
                if directory.name == "candidate-c1-gap-gate":
                    self.assertEqual(receipt["report"]["params"]["min_vt_z"], 1.0)
                else:
                    self.assertEqual(
                        receipt["report"]["params"]["max_component_size"], 64
                    )


if __name__ == "__main__":
    unittest.main()
