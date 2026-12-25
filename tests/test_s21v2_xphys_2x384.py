#!/usr/bin/env python3
"""Unit & End-to-End Parity Tests for `S21 v2` (`2xS20-XPhys-Fwd384` + Class-1-Guarded Unanimous R1 Promotion)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
PARENT_NB = ROOT / "notebooks/submission/candidate-s20a-s19-top12/casmi26-s20a-s19-top12.ipynb"
S21_DIR = ROOT / "notebooks/submission/candidate-s21-s19-top12-xphys"
S21_NB = S21_DIR / "casmi26-s21-s19-top12-xphys.ipynb"
S21_META = S21_DIR / "kernel-metadata.json"
DS_DIR = ROOT / "datasets/casmi26-s20-xphys"


def test_static_invariants() -> None:
    p = json.loads(PARENT_NB.read_text(encoding="utf-8"))
    c = json.loads(S21_NB.read_text(encoding="utf-8"))
    assert len(p["cells"]) == 39 and len(c["cells"]) == 40
    for i in range(38):
        assert c["cells"][i] == p["cells"][i], f"Cell {i} drifted vs S20a v1!"
    assert c["cells"][39] == p["cells"][38], "Final proof cell drifted vs S20a v1!"

    meta = json.loads(S21_META.read_text(encoding="utf-8"))
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 23
    assert "intoxicatinglips/casmi26-s20-xphys" in meta["dataset_sources"]
    for ds in meta["dataset_sources"]:
        assert "nist" not in ds.lower(), f"NIST dataset forbidden: {ds}"

    man = json.loads((S21_DIR / "stage_manifest.json").read_text(encoding="utf-8"))
    src = "".join(c["cells"][38]["source"])
    assert man["ckpt_s2_sha256"] in src and man["ckpt_s3_sha256"] in src
    assert hashlib.sha256((DS_DIR / "s20_xphys_fwd384_s2.pt").read_bytes()).hexdigest() == man["ckpt_s2_sha256"]
    assert hashlib.sha256((DS_DIR / "s20_xphys_fwd384_s3.pt").read_bytes()).hexdigest() == man["ckpt_s3_sha256"]
    print("PASS test_static_invariants")


def _exec_cell38(env_overrides: dict[str, str]) -> dict:
    nb = json.loads(S21_NB.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][38]["source"])
    old_env = {k: os.environ.get(k) for k in env_overrides}
    os.environ.update(env_overrides)
    try:
        ns = {}
        exec(compile(src, "<s21v2_cell38>", "exec"), ns)
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    rec_p = Path(env_overrides["CASMI26_WORK_DIR"]) / "000-s21-xphys-receipt.json"
    return json.loads(rec_p.read_text(encoding="utf-8"))


def test_gate_g4_noop_bitexact() -> None:
    src_sub = ROOT / "remote_outputs/s20a_v1_smoke/submission.csv"
    orig_sha = hashlib.sha256(src_sub.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        shutil.copy2(src_sub, work / "submission.csv")
        rec = _exec_cell38({
            "CASMI26_WORK_DIR": str(work),
            "S21_XPHYS_ARM": "0",
            "S21_XPHYS_DIR": str(DS_DIR),
        })
        assert rec["status"] == "noop_arm_0"
        assert rec["submission_sha256"] == orig_sha
        assert hashlib.sha256((work / "submission.csv").read_bytes()).hexdigest() == orig_sha
    print("PASS test_gate_g4_noop_bitexact")


def test_fail_hard_corrupt_sha() -> None:
    src_sub = ROOT / "remote_outputs/s20a_v1_smoke/submission.csv"
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "work"
        bad_ds = Path(td) / "bad_ds"
        work.mkdir(); bad_ds.mkdir()
        shutil.copy2(src_sub, work / "submission.csv")
        for fn in ("s20_xphys_physics.py", "s20_xphys_model.py", "s20_xphys_scores.py"):
            shutil.copy2(DS_DIR / fn, bad_ds / fn)
        (bad_ds / "s20_xphys_fwd384_s2.pt").write_bytes(b"corrupt")
        (bad_ds / "s20_xphys_fwd384_s3.pt").write_bytes(b"corrupt")
        raised = False
        try:
            _exec_cell38({
                "CASMI26_WORK_DIR": str(work),
                "S21_XPHYS_ARM": "1",
                "S21_XPHYS_DIR": str(bad_ds),
                "S21_TEST_PARQUET": str(ROOT / "input/test.parquet"),
            })
        except RuntimeError as exc:
            assert "SHA-256 mismatch" in str(exc)
            raised = True
        assert raised, "Expected fail-hard SHA-256 error!"
    print("PASS test_fail_hard_corrupt_sha")


def test_active_e2e_c1_guard_and_failsafe() -> None:
    """Verify BOTH:
    (a) Missing frozen_candidate_evidence.parquet -> fail-safe r1_promote_active=False (rank1_changed==0).
    (b) Present frozen_candidate_evidence.parquet with Class-1 (libmax=0.95) on first 6 mols and non-Class-1
        (libmax=0.20) on next 6 mols -> Class-1 100% Rank-1 locked, exact candidate sets preserved, fast pure FP32!
    """
    src_sub = ROOT / "remote_outputs/s20a_v1_smoke/submission.csv"
    test_pq = ROOT / "input/test.parquet"
    sub_orig = pd.read_csv(src_sub, dtype=str, keep_default_na=False)
    orig_map = {r.molecule_id: r.smiles.split(";") for r in sub_orig.itertuples(index=False)}

    # (a) Fail-safe without evidence parquet
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        shutil.copy2(src_sub, work / "submission.csv")
        rec_a = _exec_cell38({
            "CASMI26_WORK_DIR": str(work),
            "S21_XPHYS_ARM": "1",
            "S21_XPHYS_DIR": str(DS_DIR),
            "S21_TEST_PARQUET": str(test_pq),
        })
        assert rec_a["status"] == "applied"
        assert rec_a["r1_promote_active"] is False
        assert rec_a["rank1_changed"] == 0
        assert rec_a["n_models"] == 2
        assert rec_a["n_mols_scored"] == 12
        assert rec_a["exact_candidate_set_preserved"] is True
        print(f"  (a) failsafe KEEP1 ok: scored={rec_a['n_mols_scored']}, reranked={rec_a['n_reranked']}, elapsed={rec_a['elapsed_s']}s")

    # (b) With evidence parquet (first 6 Class-1 locked, next 6 non-Class-1 active)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        shutil.copy2(src_sub, work / "submission.csv")
        test_mids = list(pd.read_parquet(test_pq, columns=["molecule_id"])["molecule_id"].astype(str).unique())
        c1_set = set(test_mids[:6])
        ev_rows = [{"molecule_id": m, "library_max": 0.95 if m in c1_set else 0.20} for m in test_mids]
        pd.DataFrame(ev_rows).to_parquet(work / "frozen_candidate_evidence.parquet", index=False)

        rec_b = _exec_cell38({
            "CASMI26_WORK_DIR": str(work),
            "S21_XPHYS_ARM": "1",
            "S21_XPHYS_DIR": str(DS_DIR),
            "S21_TEST_PARQUET": str(test_pq),
        })
        assert rec_b["status"] == "applied"
        assert rec_b["r1_promote_active"] is True
        assert rec_b["n_class1_guarded"] == 6
        assert rec_b["exact_candidate_set_preserved"] is True

        sub_new = pd.read_csv(work / "submission.csv", dtype=str, keep_default_na=False)
        for r in sub_new.itertuples(index=False):
            la, lb = orig_map[r.molecule_id], r.smiles.split(";")
            assert sorted(la) == sorted(lb)
            if r.molecule_id in c1_set:
                assert lb[0] == la[0], f"Class-1 R1 changed on {r.molecule_id}!"
        print(f"  (b) active C1-guarded ok: c1_guarded={rec_b['n_class1_guarded']}, r1_changed={rec_b['rank1_changed']}, reranked={rec_b['n_reranked']}, elapsed={rec_b['elapsed_s']}s")
    print("PASS test_active_e2e_c1_guard_and_failsafe")


def test_r1_unanimous_unit_synthetic() -> None:
    """Verify exact unanimous R1 promotion triggers ONLY when both models agree, raw_gap & min_raw pass, and Class-1 blocks it."""
    import sys
    sys.path.insert(0, str(ROOT))
    from src.s20_xphys_scores import same_formula_slot_rerank_c1_unanimous

    smis = ["A", "B", "C", "D"]
    fms = ["C10H12O2"] * 4
    bs = [0.0, -0.69, -1.10, -1.39]
    d2 = {"A": 0.45, "B": 0.72, "C": 0.44, "D": 0.43}
    d3 = {"A": 0.46, "B": 0.74, "C": 0.45, "D": 0.44}

    # Non-Class-1: should promote B (idx 1) to Rank-1!
    o1, p1 = same_formula_slot_rerank_c1_unanimous(smis, bs, fms, [d2, d3], [0.30, 0.35], libmax=0.30)
    assert p1 is True and o1[0] == 1 and sorted(o1) == [0, 1, 2, 3]

    # Class-1 (libmax=0.85): MUST NOT promote B!
    o2, p2 = same_formula_slot_rerank_c1_unanimous(smis, bs, fms, [d2, d3], [0.30, 0.35], libmax=0.85)
    assert p2 is False and o2[0] == 0

    # Disagreement (only d2 high, d3 flat): MUST NOT promote!
    d3_dis = {"A": 0.50, "B": 0.51, "C": 0.49, "D": 0.48}
    o3, p3 = same_formula_slot_rerank_c1_unanimous(smis, bs, fms, [d2, d3_dis], [0.30, 0.35], libmax=0.30)
    assert p3 is False and o3[0] == 0

    # Weak raw match (min_raw < 0.40): MUST NOT promote!
    d2_lo = {"A": 0.10, "B": 0.35, "C": 0.11, "D": 0.10}
    d3_lo = {"A": 0.10, "B": 0.36, "C": 0.11, "D": 0.10}
    o4, p4 = same_formula_slot_rerank_c1_unanimous(smis, bs, fms, [d2_lo, d3_lo], [0.30, 0.35], libmax=0.30)
    assert p4 is False and o4[0] == 0
    print("PASS test_r1_unanimous_unit_synthetic")


if __name__ == "__main__":
    test_static_invariants()
    test_r1_unanimous_unit_synthetic()
    test_gate_g4_noop_bitexact()
    test_fail_hard_corrupt_sha()
    test_active_e2e_c1_guard_and_failsafe()
    print("\nALL 5/5 S21 v2 TESTS PASSED!")
