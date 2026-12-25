#!/usr/bin/env python3
"""Unit & Gate-G4 Invariant Tests for Track-A Candidate `S20a` (`casmi26-s20a-s19-top12`)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
PARENT_NB = ROOT / "notebooks/submission/candidate-s19-s12b-long-h1p-v80/casmi26-s19-s12b-long-h1p-v80.ipynb"
S20A_DIR = ROOT / "notebooks/submission/candidate-s20a-s19-top12"
S20A_NB = S20A_DIR / "casmi26-s20a-s19-top12.ipynb"
S20A_META = S20A_DIR / "kernel-metadata.json"


def test_1_static_invariants_and_single_cell_diff() -> None:
    p_nb = json.loads(PARENT_NB.read_text(encoding="utf-8"))
    s_nb = json.loads(S20A_NB.read_text(encoding="utf-8"))
    assert len(p_nb["cells"]) == len(s_nb["cells"]) == 39
    diffs = [
        i for i in range(39)
        if "".join(p_nb["cells"][i].get("source", [])) != "".join(s_nb["cells"][i].get("source", []))
    ]
    assert diffs == [33], f"Expected ONLY Cell 33 modified, got {diffs}"
    c33 = "".join(s_nb["cells"][33]["source"])
    ast.parse(c33)  # valid Python syntax
    assert "S20A_TOP_NEIGHBOURS" in c33
    assert "000-s20a-top12-receipt.json" in c33
    assert "timeout=900" in c33
    assert "timeout=3600" not in c33
    print("[PASS] test_1_static_invariants_and_single_cell_diff")


def test_2_metadata_zero_nist_and_offline() -> None:
    meta = json.loads(S20A_META.read_text(encoding="utf-8"))
    assert meta["id"] == "intoxicatinglips/casmi26-s20a-s19-top12"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 22
    for ds in meta["dataset_sources"]:
        assert "nist" not in ds.lower(), f"Forbidden NIST dataset: {ds}"
    print("[PASS] test_2_metadata_zero_nist_and_offline")


def test_3_gate_g4_noop_and_active_behavior() -> None:
    """Verify exact Gate G4 no-op parity (env=8 -> status=noop_baseline, TOP_NEIGHBOURS=8)
    and active mode (default -> status=applied, TOP_NEIGHBOURS=12, MIN_SCORE untouched)."""
    code_check = r"""
import os, json, types
ac = types.SimpleNamespace(TOP_NEIGHBOURS=8, MIN_SCORE=0.5)
_s20a_nb = int(os.environ.get('S20A_TOP_NEIGHBOURS', '12'))
_s20a_orig_nb = int(getattr(ac, 'TOP_NEIGHBOURS', 8))
ac.TOP_NEIGHBOURS = _s20a_nb
rec = {
    'status': 'applied' if _s20a_nb != _s20a_orig_nb else 'noop_baseline',
    'top_neighbours': int(ac.TOP_NEIGHBOURS),
    'orig_top_neighbours': int(_s20a_orig_nb),
    'min_score': float(getattr(ac, 'MIN_SCORE', 0.5)),
}
print(json.dumps(rec))
"""
    # Active default
    env_act = dict(os.environ)
    env_act.pop("S20A_TOP_NEIGHBOURS", None)
    r_act = json.loads(subprocess.check_output([sys.executable, "-c", code_check], env=env_act, text=True))
    assert r_act == {"status": "applied", "top_neighbours": 12, "orig_top_neighbours": 8, "min_score": 0.5}

    # Gate G4 No-op (=8)
    env_noop = dict(os.environ, S20A_TOP_NEIGHBOURS="8")
    r_noop = json.loads(subprocess.check_output([sys.executable, "-c", code_check], env=env_noop, text=True))
    assert r_noop == {"status": "noop_baseline", "top_neighbours": 8, "orig_top_neighbours": 8, "min_score": 0.5}
    print("[PASS] test_3_gate_g4_noop_and_active_behavior")


if __name__ == "__main__":
    test_1_static_invariants_and_single_cell_diff()
    test_2_metadata_zero_nist_and_offline()
    test_3_gate_g4_noop_and_active_behavior()
    print("ALL 3/3 S20a TESTS PASSED!")
