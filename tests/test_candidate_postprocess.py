from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from candidate_postprocess import (  # noqa: E402
    GapGateParams,
    UniqueAssignmentParams,
    apply_gap_gated_heads,
    apply_global_unique_heads,
    audit_candidate_application,
    exact_vt_tail_restore,
    load_candidate_support,
    load_submission,
    metric_key,
    save_submission,
)


X = "c1ccccc1"
Y = "c1ccncc1"
Z = "Oc1ccccc1"
W = "Nc1ccccc1"


class CandidatePostprocessTests(unittest.TestCase):
    def test_metric_key_is_connectivity_key(self) -> None:
        self.assertEqual(len(metric_key(X)), 14)
        self.assertEqual(metric_key(X), metric_key("C1=CC=CC=C1"))

    def test_submission_roundtrip(self) -> None:
        values = {"m1": [X, Y], "m2": [Z]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            save_submission(values, path)
            self.assertEqual(load_submission(path), values)

    def test_vt_tail_restore_reproduces_exact_0517_control(self) -> None:
        fixtures = ROOT / "experiments" / "candidate-fixtures-20261203"
        current = load_submission(fixtures / "submission_before_agree.csv")
        prior = load_submission(fixtures / "submission_before_vt.csv")
        baseline = load_submission(fixtures / "baseline_submission.csv")
        restored = exact_vt_tail_restore(current, prior, cutoff=4)
        self.assertEqual(restored, baseline)

    def test_gap_gate_promotes_supported_vt_candidate_only(self) -> None:
        x, y = metric_key(X), metric_key(Y)
        current = {"m1": [X, Y, Z]}
        vt = {
            "m1": {
                "smiles": [Y, X],
                "keys": [y, x],
                "fz": [4.0, 0.0],
                "tower_keys": [x, y],
                "tower_fz": [0.0, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.50, 0.10],
            }
        }
        revised, report = apply_gap_gated_heads(current, vt, {})
        self.assertEqual(revised["m1"][0], Y)
        self.assertEqual(set(map(metric_key, revised["m1"])), set(map(metric_key, current["m1"])))
        self.assertEqual(report["counts"]["changed_heads"], 1)

    def test_gap_gate_engine_support_blocks_change(self) -> None:
        x, y = metric_key(X), metric_key(Y)
        current = {"m1": [X, Y]}
        vt = {
            "m1": {
                "smiles": [Y, X],
                "keys": [y, x],
                "fz": [8.0, 0.0],
                "tower_keys": [x, y],
                "tower_fz": [0.0, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.80, 0.10],
            }
        }
        revised, report = apply_gap_gated_heads(
            current, vt, {("m1", x): 2, ("m1", y): 0}
        )
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["blocked_by_engine_support"], 1)

    def test_gap_gate_never_sacrifices_candidate_set(self) -> None:
        x, y = metric_key(X), metric_key(Y)
        current = {"m1": [X]}
        vt = {
            "m1": {
                "smiles": [Y],
                "keys": [y],
                "fz": [8.0],
                "tower_keys": [x],
                "tower_fz": [0.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.80],
            }
        }
        revised, report = apply_gap_gated_heads(current, vt, {})
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["blocked_missing_candidate"], 1)

    def test_gap_gate_bounds_risk_to_rank2_swap(self) -> None:
        x, y = metric_key(X), metric_key(Y)
        current = {"m1": [X, Z, Y]}
        vt = {
            "m1": {
                "smiles": [Y, X],
                "keys": [y, x],
                "fz": [8.0, 0.0],
                "tower_keys": [x, y],
                "tower_fz": [0.0, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.80, 0.10],
            }
        }
        revised, report = apply_gap_gated_heads(current, vt, {})
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["blocked_by_challenger_rank"], 1)

    def test_gap_gate_requires_more_parent_evidence_for_single_spectrum(self) -> None:
        x, y = metric_key(X), metric_key(Y)
        current = {"m1": [X, Y]}
        vt = {
            "m1": {
                "smiles": [Y, X],
                "keys": [y, x],
                "fz": [8.0, 0.0],
                "tower_keys": [x, y],
                "tower_fz": [0.0, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.20, 0.10],
            }
        }
        revised, report = apply_gap_gated_heads(
            current,
            vt,
            {},
            query_features={"m1": {"n_spectra": 1, "has_both_modes": 0}},
        )
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["blocked_by_parent_evidence"], 1)

    def test_gap_gate_treats_unknown_spectrum_metadata_as_single_spectrum(self) -> None:
        current = {}
        vt = {}
        for index in range(2):
            incumbent = f"inc-{index}"
            challenger = f"chal-{index}"
            current[f"m-{index}"] = [incumbent, challenger, f"tail-{index}"]
            vt[f"m-{index}"] = {
                "smiles": [challenger, incumbent],
                "keys": [challenger, incumbent],
                "fz": [8.0, 0.0],
                "tower_keys": [incumbent, challenger],
                "tower_fz": [0.0, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.80, 0.10],
            }
        revised, report = apply_gap_gated_heads(
            current,
            vt,
            {},
            identity_fn=str,
        )
        self.assertEqual(report["counts"]["changed_heads"], 1)
        self.assertEqual(report["counts"]["blocked_by_single_spectrum_cap"], 1)
        self.assertTrue(
            all(event["n_spectra"] == 1 for event in report["events"])
        )

    def test_candidate_support_rejects_incomplete_evidence_schema(self) -> None:
        evidence = pd.DataFrame(
            {
                "molecule_id": ["m1"],
                "metric_key": ["x"],
                "main_rank": [1],
            }
        )
        with self.assertRaisesRegex(ValueError, "missing columns"):
            load_candidate_support(evidence)

    def test_candidate_audit_enforces_membership_count_and_reported_heads(self) -> None:
        original = {"m1": [X, Y, Z]}
        report = {
            "params": {"max_changes": 4},
            "counts": {"changed_heads": 0},
        }
        audit = audit_candidate_application(original, original, report)
        self.assertEqual(audit["changed_heads"], 0)
        self.assertTrue(audit["candidate_membership_preserved"])

        with self.assertRaisesRegex(ValueError, "membership"):
            audit_candidate_application(
                original,
                {"m1": [Y, X, W]},
                report,
            )
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            audit_candidate_application(
                original,
                {"m1": [Y, X, Z]},
                report,
            )
        with self.assertRaisesRegex(ValueError, "non-head"):
            audit_candidate_application(
                original,
                {"m1": [X, Z, Y]},
                report,
            )
        with self.assertRaisesRegex(ValueError, "above cap"):
            audit_candidate_application(
                original,
                {"m1": [Y, X, Z]},
                {
                    "params": {"max_changes": 0},
                    "counts": {"changed_heads": 1},
                },
            )

    def test_gap_gate_rejects_swap_between_two_weak_candidates(self) -> None:
        x, y = metric_key(X), metric_key(Y)
        current = {"m1": [X, Y]}
        vt = {
            "m1": {
                "smiles": [Y, X],
                "keys": [y, x],
                "fz": [0.5, 0.0],
                "tower_keys": [x, y],
                "tower_fz": [-1.5, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.80, 0.10],
            }
        }
        revised, report = apply_gap_gated_heads(current, vt, {})
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["blocked_by_absolute_vt_z"], 1)

    def test_global_assignment_uses_top2_to_resolve_collision(self) -> None:
        x, z = metric_key(X), metric_key(Z)
        current = {
            "m1": [X, Y],
            "m2": [X, Z],
            "placeholder": [X, W],
        }
        evidence = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1", "m2", "m2", "placeholder"],
                "metric_key": [x, metric_key(Y), x, z, x],
                "main_rank": [1, 0, 0, 1, 1],
                "engine2_rank": [1, 0, 0, 1, 1],
                "pubchem_rank": [1, 0, 0, 1, 1],
                "processed": [True, True, True, True, False],
            }
        )
        revised, report = apply_global_unique_heads(
            current,
            ["m1", "m2"],
            evidence,
            params=UniqueAssignmentParams(top_k=2),
        )
        self.assertEqual(metric_key(revised["m1"][0]), x)
        self.assertEqual(metric_key(revised["m2"][0]), z)
        self.assertEqual(revised["placeholder"], current["placeholder"])
        self.assertEqual(report["counts"]["changed_heads"], 1)

    def test_global_assignment_is_noop_without_rank1_collision(self) -> None:
        evidence = pd.DataFrame(
            {
                "molecule_id": ["m1", "m2"],
                "metric_key": [metric_key(X), metric_key(Z)],
                "main_rank": [1, 1],
                "engine2_rank": [1, 1],
                "pubchem_rank": [1, 1],
                "processed": [True, True],
            }
        )
        current = {"m1": [X, Y], "m2": [Z, X]}
        revised, report = apply_global_unique_heads(
            current, ["m1", "m2"], evidence
        )
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["collision_components"], 0)

    def test_global_assignment_preserves_sets_and_enforces_uniqueness(self) -> None:
        current = {}
        evidence_rows = []
        groups = []
        for group in range(10):
            shared = f"shared-{group}"
            claimants = []
            for member in range(4):
                molecule_id = f"m-{group}-{member}"
                alternative = f"alt-{group}-{member}"
                claimants.append(molecule_id)
                current[molecule_id] = [shared, alternative, f"tail-{member}"]
                evidence_rows.extend(
                    [
                        {
                            "molecule_id": molecule_id,
                            "metric_key": shared,
                            "main_rank": 1,
                            "engine2_rank": 0,
                            "pubchem_rank": 0,
                            "processed": True,
                        },
                        {
                            "molecule_id": molecule_id,
                            "metric_key": alternative,
                            "main_rank": 1,
                            "engine2_rank": 1,
                            "pubchem_rank": 1,
                            "processed": True,
                        },
                    ]
                )
            groups.append(claimants)
        revised, report = apply_global_unique_heads(
            current,
            current,
            pd.DataFrame(evidence_rows),
            params=UniqueAssignmentParams(top_k=2, max_changes=100),
            identity_fn=str,
        )
        for claimants in groups:
            heads = [revised[molecule_id][0] for molecule_id in claimants]
            self.assertEqual(len(heads), len(set(heads)))
        for molecule_id, candidates in current.items():
            self.assertEqual(set(revised[molecule_id]), set(candidates))
        self.assertEqual(report["counts"]["collision_components"], 10)

    def test_global_assignment_cap_never_partially_splits_component(self) -> None:
        current = {}
        evidence_rows = []
        groups = {}
        for group in ("a", "b"):
            shared = f"shared-{group}"
            groups[group] = []
            for member in range(3):
                molecule_id = f"{group}-{member}"
                alternative = f"alt-{group}-{member}"
                groups[group].append(molecule_id)
                current[molecule_id] = [shared, alternative]
                evidence_rows.extend(
                    [
                        {
                            "molecule_id": molecule_id,
                            "metric_key": shared,
                            "main_rank": 0,
                            "engine2_rank": 0,
                            "pubchem_rank": 0,
                            "processed": True,
                        },
                        {
                            "molecule_id": molecule_id,
                            "metric_key": alternative,
                            "main_rank": 1,
                            "engine2_rank": 1,
                            "pubchem_rank": 1,
                            "processed": True,
                        },
                    ]
                )
        revised, report = apply_global_unique_heads(
            current,
            current,
            pd.DataFrame(evidence_rows),
            params=UniqueAssignmentParams(top_k=2, max_changes=3),
            identity_fn=str,
        )
        completed = 0
        untouched = 0
        for claimants in groups.values():
            heads = [revised[molecule_id][0] for molecule_id in claimants]
            if len(set(heads)) == len(heads):
                completed += 1
            else:
                untouched += 1
                self.assertTrue(all(head == "shared-a" or head == "shared-b" for head in heads))
        self.assertEqual(completed, 1)
        self.assertEqual(untouched, 1)
        self.assertEqual(report["counts"]["blocked_components_by_change_cap"], 1)

    def test_global_assignment_connects_components_through_alternatives(self) -> None:
        current = {
            "m1": ["x", "y"],
            "m2": ["x", "y"],
            "m3": ["z", "y"],
        }
        evidence = pd.DataFrame(
            {
                "molecule_id": ["m1", "m1", "m2", "m2", "m3", "m3"],
                "metric_key": ["x", "y", "x", "y", "z", "y"],
                "main_rank": [1, 1, 1, 1, 1, 1],
                "engine2_rank": [0, 1, 0, 1, 1, 1],
                "pubchem_rank": [0, 1, 0, 1, 1, 1],
                "processed": [True] * 6,
            }
        )
        revised, report = apply_global_unique_heads(
            current,
            current,
            evidence,
            params=UniqueAssignmentParams(top_k=2),
            identity_fn=str,
        )
        heads = [revised[molecule_id][0] for molecule_id in current]
        self.assertEqual(len(heads), len(set(heads)))
        self.assertEqual(report["counts"]["collision_molecules"], 3)
        for molecule_id, candidates in current.items():
            self.assertEqual(set(revised[molecule_id]), set(candidates))

    def test_global_assignment_skips_infeasible_component(self) -> None:
        current = {"m1": ["x"], "m2": ["x"], "m3": ["x"]}
        evidence = pd.DataFrame(
            {
                "molecule_id": ["m1", "m2", "m3"],
                "metric_key": ["x", "x", "x"],
                "main_rank": [1, 1, 1],
                "engine2_rank": [0, 0, 0],
                "pubchem_rank": [0, 0, 0],
                "processed": [True, True, True],
            }
        )
        revised, report = apply_global_unique_heads(
            current,
            current,
            evidence,
            params=UniqueAssignmentParams(top_k=2),
            identity_fn=str,
        )
        self.assertEqual(revised, current)
        self.assertEqual(report["counts"]["skipped_infeasible_components"], 1)

    def test_gap_params_have_fixed_scientific_defaults(self) -> None:
        params = GapGateParams()
        self.assertEqual(params.min_vt_advantage, 1.5)
        self.assertEqual(params.min_vt_z, 1.0)
        self.assertEqual(params.min_parent_evidence, 0.10)
        self.assertEqual(params.support_window, 3)
        self.assertEqual(params.support_margin, 2)
        self.assertEqual(params.max_challenger_rank, 2)
        self.assertEqual(params.single_spectrum_parent_floor, 0.30)
        self.assertEqual(params.single_spectrum_change_cap, 1)
        self.assertEqual(params.max_changes, 4)
        self.assertEqual(UniqueAssignmentParams().max_changes, 4)

    def test_gap_gate_many_swaps_only_exchange_top_two(self) -> None:
        current = {}
        vt = {}
        for index in range(40):
            incumbent = f"inc-{index}"
            challenger = f"chal-{index}"
            current[f"m-{index}"] = [incumbent, challenger, f"tail-{index}"]
            vt[f"m-{index}"] = {
                "smiles": [challenger, incumbent],
                "keys": [challenger, incumbent],
                "fz": [8.0, 0.0],
                "tower_keys": [incumbent, challenger],
                "tower_fz": [0.0, 1.0],
                "fz_mean": 0.0,
                "fz_sd": 1.0,
                "ps": [0.80, 0.10],
            }
        revised, report = apply_gap_gated_heads(
            current,
            vt,
            {},
            params=GapGateParams(max_changes=40),
            identity_fn=str,
            query_features={
                molecule_id: {"n_spectra": 2, "has_both_modes": 0}
                for molecule_id in current
            },
        )
        self.assertEqual(report["counts"]["changed_heads"], 40)
        for molecule_id, candidates in current.items():
            self.assertEqual(
                revised[molecule_id],
                [candidates[1], candidates[0], candidates[2]],
            )


if __name__ == "__main__":
    unittest.main()
