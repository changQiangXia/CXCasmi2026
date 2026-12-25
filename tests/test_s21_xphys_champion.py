#!/usr/bin/env python3
"""Comprehensive Gate-G4 & End-to-End Parity Tests for Converged Champion `S21` (`casmi26-s21-s19-top12-xphys`)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
PARENT_NB = ROOT / "notebooks/submission/candidate-s20a-s19-top12/casmi26-s20a-s19-top12.ipynb"
S21_DIR = ROOT / "notebooks/submission/candidate-s21-s19-top12-xphys"
S21_NB = S21_DIR / "casmi26-s21-s19-top12-xphys.ipynb"
S21_META = S21_DIR / "kernel-metadata.json"
DS_DIR = ROOT / "datasets/casmi26-s20-xphys"
SMOKE_SUB = ROOT / "remote_outputs/s19_v4_smoke/submission.csv"
TEST_PQ = ROOT / "input/test.parquet"


def _extract_cell38_code() -> str:
    nb = json.loads(S21_NB.read_text(encoding="utf-8"))
    return "".join(nb["cells"][38]["source"])


def test_1_static_invariants_and_single_insertion() -> None:
    p_nb = json.loads(PARENT_NB.read_text(encoding="utf-8"))
    s_nb = json.loads(S21_NB.read_text(encoding="utf-8"))
    assert len(p_nb["cells"]) == 39 and len(s_nb["cells"]) == 40
    # Cells 0..37 and final cell (38 in S20a -> 39 in S21) MUST be 100% bit-exact untouched!
    for i in range(38):
        assert "".join(p_nb["cells"][i].get("source", [])) == "".join(s_nb["cells"][i].get("source", [])), f"Cell {i} altered!"
    assert "".join(p_nb["cells"][38].get("source", [])) == "".join(s_nb["cells"][39].get("source", [])), "Final validator altered!"
    c38 = _extract_cell38_code()
    ast.parse(c38)
    meta = json.loads(S21_META.read_text(encoding="utf-8"))
    assert meta["id"] == "intoxicatinglips/casmi26-s21-s19-top12-xphys"
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 23
    assert "intoxicatinglips/casmi26-s20-xphys" in meta["dataset_sources"]
    for ds in meta["dataset_sources"]:
        assert "nist" not in ds.lower()
    print("[PASS] test_1_static_invariants_and_single_insertion")


def test_2_gate_g4_noop_bit_exact_sha256() -> None:
    c38 = _extract_cell38_code()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sub_p = td_p / "submission.csv"
        shutil.copy2(SMOKE_SUB, sub_p)
        sha_before = hashlib.sha256(sub_p.read_bytes()).hexdigest()
        env = dict(os.environ, CASMI26_WORK_DIR=str(td_p), S21_XPHYS_ARM="0")
        r = subprocess.run([sys.executable, "-c", c38], env=env, capture_output=True, text=True, check=True)
        sha_after = hashlib.sha256(sub_p.read_bytes()).hexdigest()
        assert sha_before == sha_after, "Gate G4 violation: submission changed when ARM=0!"
        rec = json.loads((td_p / "000-s21-xphys-receipt.json").read_text())
        assert rec["status"] == "noop_arm_0" and rec["submission_sha256"] == sha_before
    print("[PASS] test_2_gate_g4_noop_bit_exact_sha256")


def test_3_fail_hard_on_missing_or_corrupt_sha() -> None:
    c38 = _extract_cell38_code()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sub_p = td_p / "submission.csv"
        shutil.copy2(SMOKE_SUB, sub_p)
        bad_ds = td_p / "bad_ds"
        bad_ds.mkdir()
        for f in ("s20_xphys_physics.py", "s20_xphys_model.py", "s20_xphys_scores.py"):
            shutil.copy2(DS_DIR / f, bad_ds / f)
        (bad_ds / "s20_xphys_model.pt").write_bytes(b"corrupted_weights_payload")
        env = dict(os.environ, CASMI26_WORK_DIR=str(td_p), S21_XPHYS_ARM="1", S21_XPHYS_DIR=str(bad_ds), S21_TEST_PARQUET=str(TEST_PQ))
        r = subprocess.run([sys.executable, "-c", c38], env=env, capture_output=True, text=True)
        assert r.returncode != 0, "Expected fail-hard on corrupt SHA-256 in commit mode!"
        assert "SHA-256 mismatch" in (r.stderr + r.stdout)
    print("[PASS] test_3_fail_hard_on_missing_or_corrupt_sha")


def test_4_active_end_to_end_smoke_keep1_and_set_invariance() -> None:
    c38 = _extract_cell38_code()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sub_p = td_p / "submission.csv"
        shutil.copy2(SMOKE_SUB, sub_p)
        orig_lines = sub_p.read_text().splitlines()
        env = dict(os.environ, CASMI26_WORK_DIR=str(td_p), S21_XPHYS_ARM="1", S21_XPHYS_DIR=str(DS_DIR), S21_TEST_PARQUET=str(TEST_PQ))
        r = subprocess.run([sys.executable, "-c", c38], env=env, capture_output=True, text=True, check=True)
        rec = json.loads((td_p / "000-s21-xphys-receipt.json").read_text())
        assert rec["status"] == "applied", rec
        assert rec["n_mols_scored"] >= 12, rec
        assert rec["rank1_changed"] == 0, rec
        assert rec["exact_candidate_set_preserved"] is True, rec
        assert rec["submission_sha256"] == hashlib.sha256(sub_p.read_bytes()).hexdigest()
        new_lines = sub_p.read_text().splitlines()
        assert len(orig_lines) == len(new_lines)
        for a, b in zip(orig_lines[1:], new_lines[1:]):
            ma, sa = a.split(",", 1)
            mb, sb = b.split(",", 1)
            assert ma == mb
            la, lb = sa.split(";"), sb.split(";")
            assert la[0] == lb[0] and sorted(la) == sorted(lb)
        print(f"[PASS] test_4_active_end_to_end_smoke_keep1_and_set_invariance (scored={rec['n_mols_scored']}, reranked={rec['n_reranked']}, elapsed={rec['elapsed_s']}s)")


if __name__ == "__main__":
    test_1_static_invariants_and_single_insertion()
    test_2_gate_g4_noop_bit_exact_sha256()
    test_3_fail_hard_on_missing_or_corrupt_sha()
    test_4_active_end_to_end_smoke_keep1_and_set_invariance()
    print("ALL 4/4 S21 TESTS PASSED!")
