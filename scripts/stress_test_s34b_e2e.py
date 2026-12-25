#!/usr/bin/env python3
"""
P3 Comprehensive Local E2E + Fault-Injection + ICE/GL Veto + Real 400x25 GPU Stress Test
for `S34b-PureS28b-PoolRescue-A` (100% LOCAL, ZERO W1, ZERO Kaggle uploads/pushes!).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s34_downstream_rescue import SafeTautScoreKey
from src.s34b_kaggle_runner import run_s34b_pure_s28b_rescue, sha256_file
from src.s34b_pure_s28b_rescue import (
    _fw_gl_items_h1n1,
    apply_s34b_icegl_gated_rescue_slate,
    make_signed_s34b_config,
    verify_signed_s34b_config,
)

STAGED_DIR = ROOT / "notebooks/submission/candidate-s34b-pure-s28b-pool-rescue"
STAGED_NB = STAGED_DIR / "casmi26-s34b-pure-s28b-pool-rescue.ipynb"
STAGED_KM = STAGED_DIR / "kernel-metadata.json"
META_DIR = ROOT / "kaggle_datasets/casmi26-s34b-meta"
S28B_NB = ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4/casmi26-s28b-0531-s20-g4.ipynb"

EXPECTED_S28B_0_42_SHA = "4581d478dbdbea9efa85ada94fc59de8b7e4f1e92f93828cad46968fe3afb614"
EXPECTED_S28B_PROOF_SHA = "08bc72c227e0d7b04cca8ce7df8a38e00fa4dc6ca17e7d6510147c1314706e86"
EXPECTED_CV42_SHA = "7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a"
EXPECTED_CV50_SHA = "1ed49096d3cdb867cccc7d087777ef6f8575385ae34971288bceacd87b733b86"

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
OUT_JSON = ROOT / "experiments/s34_research/s34b_e2e_stress_report.json"


def hash_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _extract_cell43_shas(nb: dict) -> dict[str, str]:
    src = "".join(nb["cells"][43]["source"])
    ns: dict = {}
    # Extract only _S34B_EXPECTED_SHAS without executing bootstrap
    marker = "def _s34b_bootstrap():"
    head = src.split(marker, 1)[0]
    exec(compile(head, "<cell43_head>", "exec"), ns)
    return dict(ns["_S34B_EXPECTED_SHAS"])


def run_suite1_static() -> dict:
    nb = json.loads(STAGED_NB.read_text(encoding="utf-8"))
    assert len(nb["cells"]) == 45, f"Expected 45 cells, got {len(nb['cells'])}"
    h042 = hash_obj(nb["cells"][:43])
    hprf = hash_obj(nb["cells"][44])
    assert h042 == EXPECTED_S28B_0_42_SHA, f"Cells[0..42] mismatch: {h042}"
    assert hprf == EXPECTED_S28B_PROOF_SHA, f"Proof cell mismatch: {hprf}"
    nb_bytes = STAGED_NB.stat().st_size
    assert nb_bytes < 990_000, f"Notebook too large: {nb_bytes}"

    assert sha256_file(ROOT / "experiments/cv42_ruler/cv42_manifest.json") == EXPECTED_CV42_SHA
    assert sha256_file(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet") == EXPECTED_CV50_SHA

    pyc = [p for p in META_DIR.rglob("*") if "__pycache__" in p.parts or p.suffix == ".pyc"]
    assert not pyc, f"Forbidden bytecode in META_DIR: {pyc}"

    shas = _extract_cell43_shas(nb)
    assert len(shas) == 28, f"Expected 28 SHAs (1 inner + 6 meta + 21 external), got {len(shas)}"
    for fn in ("s34_downstream_rescue.py", "s34b_pure_s28b_rescue.py", "s34b_kaggle_runner.py", "s34b_rescue_config.json", "lotus_extra_meta.parquet", "lotus_extra_fp10226.npy"):
        assert sha256_file(META_DIR / fn) == shas[fn], f"Meta SHA mismatch for {fn}"
    cfg_staged = json.loads((META_DIR / "s34b_rescue_config.json").read_text(encoding="utf-8"))
    assert cfg_staged["max_replace"] == 1 and cfg_staged["entry_tail_k"] == 1 and abs(cfg_staged["min_margin"] - 1.20) < 1e-9, f"Unexpected staged cfg: {cfg_staged}"

    c43_txt = "".join(nb["cells"][43]["source"])
    km = json.loads(STAGED_KM.read_text(encoding="utf-8"))
    for bad in ("s32_l0_r2only_model", "s33_adaptive_r1", "bt4_molnet", "casmi26-s32-", "casmi26-s33-"):
        assert bad not in c43_txt
        assert all(bad not in d for d in km["dataset_sources"])

    return dict(
        passed=True,
        nb_bytes=nb_bytes,
        n_cells=len(nb["cells"]),
        s28b_0_42_sha=h042,
        s28b_proof_sha=hprf,
        n_shas_pinned=len(shas),
        n_datasets=len(km["dataset_sources"]),
    )


def run_suite2_unit_and_icegl_veto() -> dict:
    # 2.1 Signed config tamper tests
    cfg = json.loads((META_DIR / "s34b_rescue_config.json").read_text(encoding="utf-8"))
    verify_signed_s34b_config(cfg)

    tamper_cases = [
        ("require_icegl_veto_false", dict(require_icegl_veto=False)),
        ("uncovered_tail_only_false", dict(uncovered_tail_only=False)),
        ("min_insert_pos_0", dict(min_insert_pos=0)),
        ("max_replace_4", dict(max_replace=4)),
    ]
    for name, patch in tamper_cases:
        bad_c = make_signed_s34b_config(**patch)
        ok_rej = False
        try:
            verify_signed_s34b_config(bad_c)
        except ValueError:
            ok_rej = True
        assert ok_rej, f"Tamper test {name} was NOT rejected!"

    bad_sha = dict(cfg, min_margin=0.99)
    ok_sha_rej = False
    try:
        verify_signed_s34b_config(bad_sha)
    except ValueError:
        ok_sha_rej = True
    assert ok_sha_rej, "Unsigned field edit was NOT rejected!"

    # 2.2 Construct 25 distinct valid SMILES (linear alkanes/alcohols C3..C27) + 2 distinct fish SMILES
    cur25 = ["C" * (k + 3) + "O" for k in range(25)]
    fish_a = "CC(C)CCCCO"
    fish_b = "CC(C)CCCCCO"
    sk = SafeTautScoreKey(64, 64)

    # Incumbent scores strictly decreasing 25..1
    base_scores = {s: float(25 - i) for i, s in enumerate(cur25)}
    v10_u = {**base_scores, fish_a: 60.0, fish_b: 55.0}
    v9_u = {**base_scores, fish_a: 60.0, fish_b: 55.0}
    s22_1_u = {**base_scores, fish_a: 60.0, fish_b: 55.0}
    s22_2_u = {**base_scores, fish_a: 60.0, fish_b: 55.0}
    d2_u = {**base_scores, fish_a: 60.0, fish_b: 55.0}
    dnx_u = {**base_scores, fish_a: 60.0, fish_b: 55.0}

    # Test 2A: ICE entry veto (fish_a loses to cur25[24] in ICE despite +10 sigma in 4P/XPhys/DD and winning GL!)
    ice_2a = {s: 0.50 for s in cur25}
    ice_2a[fish_a] = 0.49
    gl_2a = {s: 0.50 for s in cur25}
    gl_2a[fish_a] = 0.90
    fin_2a, m_2a = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2a, gl_u=gl_2a, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert fin_2a == cur25 and (not m_2a["applied"]) and m_2a["reason"] == "vetoed_by_icegl_entry", f"2A failed: {m_2a}"

    # Test 2B: GL entry veto (fish_a loses to cur25[24] in GL!)
    ice_2b = {s: 0.50 for s in cur25}
    ice_2b[fish_a] = 0.90
    gl_2b = {s: 0.50 for s in cur25}
    gl_2b[fish_a] = 0.50  # tie <= incumbent -> must block!
    fin_2b, m_2b = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2b, gl_u=gl_2b, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert fin_2b == cur25 and (not m_2b["applied"]) and m_2b["reason"] == "vetoed_by_icegl_entry", f"2B failed: {m_2b}"

    # Test 2C: Hard ICE/GL placement ceiling (cur25[10] beats fish_a in ICE, even though cur25[1..9] lose to fish_a!)
    ice_2c = {s: 0.30 for s in cur25}
    ice_2c[cur25[10]] = 0.95
    ice_2c[fish_a] = 0.80
    gl_2c = {s: 0.30 for s in cur25}
    gl_2c[fish_a] = 0.80
    fin_2c, m_2c = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2c, gl_u=gl_2c, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert m_2c["applied"] and fin_2c[0] == cur25[0]
    pos_fa = fin_2c.index(fish_a)
    pos_10 = fin_2c.index(cur25[10])
    assert pos_fa > pos_10 and pos_fa == 11, f"2C ceiling broken: pos_fa={pos_fa}, pos_10={pos_10}"

    # Test 2D: Tier-2 lock when molecule has ICE+GL but fish lacks GL
    ice_2d = {s: 0.30 for s in cur25}
    ice_2d[fish_a] = 0.95
    gl_2d = {s: 0.30 for s in cur25}  # fish_a absent in GL!
    fin_2d, m_2d = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2d, gl_u=gl_2d, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert m_2d["applied"] and m_2d["tier"] == "tier2_tail_23_25" and fin_2d.index(fish_a) >= 22, f"2D failed: {m_2d}"

    # Test 2E: Tier-2 lock when molecule has ZERO ICE/GL (e.g., negative mode)
    fin_2e, m_2e = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u={}, gl_u={}, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert m_2e["applied"] and m_2e["tier"] == "tier2_tail_23_25" and fin_2e.index(fish_a) >= 22, f"2E failed: {m_2e}"

    # Test 2F: Tier-1 full agreement (fish beats all cur25[1..24] in 4P, XPhys, DD, ICE, GL -> Rank 2, Rank 1 immutable!)
    ice_2f = {s: 0.30 for s in cur25}
    ice_2f[fish_a] = 0.95
    gl_2f = {s: 0.30 for s in cur25}
    gl_2f[fish_a] = 0.95
    fin_2f, m_2f = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2f, gl_u=gl_2f, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert m_2f["applied"] and m_2f["tier"] == "tier1_icegl_gated_2_25"
    assert fin_2f[0] == cur25[0] and fin_2f[1] == fish_a and fin_2f[2:] == cur25[1:24], f"2F failed: {m_2f}"

    # Test 2G: Strict lib_max guard (None, NaN, inf, 0.85, 0.99) + dup incumbent
    for bad_lm in (None, float("nan"), float("inf"), 0.85, 0.99):
        fin_g, m_g = apply_s34b_icegl_gated_rescue_slate(
            cur25, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
            d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2f, gl_u=gl_2f, lib_max=bad_lm, score_key_fn=sk, cfg=cfg,
        )
        assert fin_g == cur25 and (not m_g["applied"]) and m_g["reason"] == "lib_max_guard"

    dup_cur = list(cur25)
    dup_cur[5] = dup_cur[4]
    fin_dup, m_dup = apply_s34b_icegl_gated_rescue_slate(
        dup_cur, [fish_a], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2f, gl_u=gl_2f, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert fin_dup == dup_cur and (not m_dup["applied"]) and m_dup["reason"] == "dup_incumbent"

    # Test 2H (cdx P0 regression test): Multi-fish displaced-slot ICE/GL veto!
    # With max_replace=3, fish_a beats cur25[24] in ICE (0.70 > 0.30) but loses to cur25[23] (0.70 < 0.85),
    # while fish_b beats both (0.95 > 0.85). Adding fish_b as 2nd fish would displace cur25[23] against fish_a,
    # so fish_b MUST NOT be admitted alongside fish_a (cur25[23] stays protected!).
    cfg_m3 = make_signed_s34b_config(max_replace=3)
    ice_2h = {s: 0.30 for s in cur25}
    ice_2h[cur25[23]] = 0.85
    ice_2h[fish_a] = 0.70
    ice_2h[fish_b] = 0.95
    gl_2h = {s: 0.30 for s in cur25}
    gl_2h[fish_a] = 0.95
    gl_2h[fish_b] = 0.95
    fin_2h, m_2h = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a, fish_b], v10_u=v10_u, v9_u=v9_u, s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u, ice_u=ice_2h, gl_u=gl_2h, lib_max=0.40, score_key_fn=sk, cfg=cfg_m3,
    )
    assert m_2h["applied"] and m_2h["n_replaced"] == 1 and (cur25[23] in fin_2h), f"2H multi-fish displaced-slot protection broken: {m_2h}"

    # Test 2I (cdx P1 regression test): entry_tail_k=1 outlier-slot-23 protection!
    # Make cur25[22] (slot 23) have a terrible outlier score (-50), while cur25[24] (slot 25, actually displaced) has +10,
    # and fish_a has +5 (better than slot 23, WORSE than slot 25) -> MUST BE REJECTED!
    v10_2i = {**base_scores, cur25[22]: -50.0, cur25[24]: 10.0, fish_a: 5.0}
    v9_2i = {**base_scores, cur25[22]: -50.0, cur25[24]: 10.0, fish_a: 5.0}
    s1_2i = {**base_scores, cur25[22]: -50.0, cur25[24]: 10.0, fish_a: 5.0}
    s2_2i = {**base_scores, cur25[22]: -50.0, cur25[24]: 10.0, fish_a: 5.0}
    d2_2i = {**base_scores, cur25[22]: -50.0, cur25[24]: 10.0, fish_a: 5.0}
    dnx_2i = {**base_scores, cur25[22]: -50.0, cur25[24]: 10.0, fish_a: 5.0}
    fin_2i, m_2i = apply_s34b_icegl_gated_rescue_slate(
        cur25, [fish_a], v10_u=v10_2i, v9_u=v9_2i, s22_1_u=s1_2i, s22_2_u=s2_2i,
        d2_u=d2_2i, dnx_u=dnx_2i, ice_u=ice_2f, gl_u=gl_2f, lib_max=0.40, score_key_fn=sk, cfg=cfg,
    )
    assert fin_2i == cur25 and (not m_2i["applied"]), f"2I outlier-slot-23 leaked past slot-25 check: {m_2i}"

    # Test 2J (cdx P1 regression test): _fw_gl_items_h1n1 keyed alignment when covered_only drops a molecule!
    items_all_2j = [
        {"mid": "M_NEG", "spectra": [{"mode": "negative", "adduct": "[M-H]-", "prec": 300.0, "mz": [100.0], "it": [1.0]}], "cands": ["CCO"]},
        {"mid": "M_POS", "spectra": [{"mode": "positive", "adduct": "[M+H]+", "prec": 300.0, "mz": [100.0], "it": [1.0]}], "cands": ["CCO"]},
    ]
    items_cov_2j = [items_all_2j[1]]  # M_NEG dropped by covered_only!
    gl_2j, _ = _fw_gl_items_h1n1(items_cov_2j, items_all_2j)
    assert len(gl_2j) == 2 and gl_2j[0]["mid"] == "M_NEG" and len(gl_2j[0]["spectra"]) == 0 and gl_2j[1]["mid"] == "M_POS" and len(gl_2j[1]["spectra"]) == 1

    return dict(
        passed=True,
        tamper_rejections=5,
        icegl_tests=dict(
            ice_entry_veto="PASS",
            gl_entry_veto="PASS",
            icegl_hard_ceiling_rank=pos_fa + 1,
            tier2_partial_gl_rank=fin_2d.index(fish_a) + 1,
            tier2_uncovered_mol_rank=fin_2e.index(fish_a) + 1,
            tier1_full_agree_rank=fin_2f.index(fish_a) + 1,
            multi_fish_displaced_slot_veto="PASS",
            entry_tail_k1_outlier_slot23_guard="PASS",
            gl_h1n1_keyed_alignment="PASS",
            lib_max_and_dup_guards="PASS",
        ),
    )


def _setup_local_env_overrides() -> dict[str, str]:
    return {
        "S34B_META_DIR": str(META_DIR),
        "S33B_W10_MOD": str(ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/wave10_pubchem_d2_dnx.py"),
        "S33B_D2_PT": str(ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"),
        "S33B_DNX42_PT": str(ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt"),
        "S33B_DNX1337_PT": str(ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt"),
        "S33B_V4CODE": str(ASSETS / "casmi26-v4b-models/code"),
        "S33B_FP_BITS": str(ASSETS / "casmi26-v2-pool/fp_bits.npy"),
        "S34_POOL_META": str(ASSETS / "casmi26-v2-pool/pool_meta.parquet"),
        "S34_POOL_FP": str(ASSETS / "casmi26-v2-pool/pool_fp.npy"),
        "S34_S22_S1_PT": str(ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"),
        "S34_S22_S2_PT": str(ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"),
        "S34_S20_MOD": str(ROOT / "datasets/casmi26-s20-xphys/s20_xphys_scores.py"),
        "S34_V10_FINAL_PT": str(ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/final_v10_fwdfrag.pt"),
        "S34_V10_CV_PT": str(ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt"),
        "S34_V9_FINAL_PT": str(ROOT / "data/quarantine_dec7/jnliang_v9_fwdfrag/final_v9_fwdfrag.pt"),
        "S34_V7CP_FINAL_PT": str(ROOT / "data/quarantine_dec7/jnliang_v7_crossphys/final_crossphys.pt"),
        "S34_V6_KIT": str(ROOT / "data/quarantine_dec7/jnliang_v10_fwdfrag/v6_phys_kit.py"),
        "S34B_TEST_PQ": str(ROOT / "input/test.parquet"),
        "S34B_FORCE_FP16": "1",
    }


def run_suite3_toggles_and_faults(shas: dict[str, str]) -> dict:
    assets = {
        fn: META_DIR / fn
        for fn in ("s34_downstream_rescue.py", "s34b_pure_s28b_rescue.py", "s34b_rescue_config.json", "lotus_extra_meta.parquet", "lotus_extra_fp10226.npy")
    }
    res = {}
    with tempfile.TemporaryDirectory(prefix="s34b_fault_") as td:
        w = Path(td)
        sub_p = w / "submission.csv"
        pd.DataFrame({"molecule_id": ["M1"], "smiles": [";".join(["C" * (i + 3) + "O" for i in range(25)])]}).to_csv(sub_p, index=False)
        st0 = sub_p.stat()
        sha0 = sha256_file(sub_p)

        # 3A: S34B_RESCUE_ENABLED=0 -> TRUE NO-WRITE
        r0 = run_s34b_pure_s28b_rescue(
            globals_dict={}, expected_shas=shas, asset_paths=assets,
            work_dir=w, is_rerun=True, rescue_enabled=False,
        )
        st1 = sub_p.stat()
        assert r0["status"] == "skipped_rescue_disabled" and r0["rescue_off_s28b_parity_ok"] is True
        assert st1.st_ino == st0.st_ino and st1.st_mtime_ns == st0.st_mtime_ns and sha256_file(sub_p) == sha0
        res["toggle_off_no_write"] = "PASS"

        # 3B: fail_early -> preserves exact S28b SHA
        r1 = run_s34b_pure_s28b_rescue(
            globals_dict={}, expected_shas=shas, asset_paths=assets,
            work_dir=w, is_rerun=True, rescue_enabled=True, _fault_hook={"fail_early": True},
        )
        assert r1["status"] == "preserved_s28b" and sha256_file(sub_p) == sha0
        res["fail_early_preserved"] = "PASS"

        # 3C: tampered SHA -> preserves exact S28b SHA
        bad_shas = dict(shas)
        bad_shas["s34b_pure_s28b_rescue.py"] = "0" * 64
        r2 = run_s34b_pure_s28b_rescue(
            globals_dict={}, expected_shas=bad_shas, asset_paths=assets,
            work_dir=w, is_rerun=True, rescue_enabled=True,
        )
        assert r2["status"] == "preserved_s28b" and "SHA mismatch" in r2.get("fallback_reason", "")
        assert sha256_file(sub_p) == sha0
        res["tampered_sha_preserved"] = "PASS"

    return dict(passed=True, **res)


def run_suite4_real_gpu_smoke_and_400x25(shas: dict[str, str]) -> dict:
    """Real GPU execution of:
      4A: Actual staged `Cell[43]` `_s34b_bootstrap()` on 12-mol real `input/test.parquet` smoke (`commit_dryrun_ok`)
      4B: Full 400-mol `input/test.parquet` stress test (`is_rerun=True`, FP16, timing + peak VRAM + 0 R1 flips + 0 uncovered above slot 23!)
    """
    test_df = pd.read_parquet(ROOT / "input/test.parquet")
    pool_meta = pd.read_parquet(ASSETS / "casmi26-v2-pool/pool_meta.parquet", columns=["smiles", "mass"])
    pm = pool_meta["mass"].to_numpy(np.float64)
    ps = pool_meta["smiles"].astype(str).to_numpy()
    pord = np.argsort(pm, kind="mergesort")
    pm_s = pm[pord]

    all_mids = list(dict.fromkeys(test_df["molecule_id"].astype(str).tolist()))
    print(f"[Suite 4] Building synthetic S28b slates for {len(all_mids)} real test.parquet molecules...", flush=True)

    # For each real test.parquet molecule, grab 25 mass-matched pool candidates + deterministic incumbent V10/V9/ICE/GL dicts
    sub_rows = []
    v10_inc, v9_inc, ice_inc, gl_inc, lib_max_g = {}, {}, {}, {}, {}
    by_mid_prec = test_df.groupby("molecule_id")["precursor_mz"].median().to_dict()
    by_mid_mode = test_df.groupby("molecule_id")["ionization_mode"].first().to_dict()

    for idx_m, m in enumerate(all_mids):
        prec = float(by_mid_prec[m])
        qnm = prec - 1.007276 if str(by_mid_mode[m]) == "positive" else prec + 1.007276
        lo = int(np.searchsorted(pm_s, qnm - 0.05, side="left"))
        hi = int(np.searchsorted(pm_s, qnm + 0.05, side="right"))
        cands = list(dict.fromkeys(ps[pord[lo:hi]].tolist()))[:25]
        if len(cands) < 25:
            lo2 = max(0, lo - 30)
            hi2 = min(len(pm_s), hi + 30)
            cands = list(dict.fromkeys(ps[pord[lo2:hi2]].tolist()))[:25]
        sub_rows.append((m, ";".join(cands)))
        # Realistic distribution: ~15% weak-tail novel queries pass 3-of-3 (matching real ~18% rate),
        # while 85% have strong incumbents -> tests real commit path without tripping 65% circuit breaker!
        if idx_m < 60:
            v10_inc[m] = {s: float(1.0 - 0.05 * i) for i, s in enumerate(cands)}
            v9_inc[m] = {s: float(1.0 - 0.05 * i) for i, s in enumerate(cands)}
            ice_inc[m] = {s: float(0.05 - 0.002 * i) for i, s in enumerate(cands)} if str(by_mid_mode[m]) == "positive" else {}
            gl_inc[m] = {s: float(0.05 - 0.002 * i) for i, s in enumerate(cands)} if str(by_mid_mode[m]) == "positive" else {}
        else:
            v10_inc[m] = {s: float(50.0 - 0.1 * i) for i, s in enumerate(cands)}
            v9_inc[m] = {s: float(50.0 - 0.1 * i) for i, s in enumerate(cands)}
            ice_inc[m] = {s: float(0.80 - 0.01 * i) for i, s in enumerate(cands)} if str(by_mid_mode[m]) == "positive" else {}
            gl_inc[m] = {s: float(0.80 - 0.01 * i) for i, s in enumerate(cands)} if str(by_mid_mode[m]) == "positive" else {}
        lib_max_g[m] = 0.40  # novel-molecule stress test

    # Write effective_query_spectra.parquet matching test.parquet schema
    env_ov = _setup_local_env_overrides()
    env_ov["CASMI26_INPUT_ROOT"] = str(ASSETS)
    saved_env = {k: os.environ.get(k) for k in env_ov}
    for k, v in env_ov.items():
        os.environ[k] = v

    nb = json.loads(STAGED_NB.read_text(encoding="utf-8"))
    c43_src = "".join(nb["cells"][43]["source"])
    ice_site_src = ROOT / "experiments/pretrained-wheels-bench/icegl_site"

    out_s4 = {}
    try:
        # 4A: 12-mol real staged Cell[43] commit smoke WITH LIVE GPU ICEBERG+GLACIER!
        with tempfile.TemporaryDirectory(prefix="s34b_smoke12_") as td12:
            w12 = Path(td12)
            if (ice_site_src / ".ice_site_ok").is_file():
                os.symlink(str(ice_site_src), str(w12 / "ice_site"))
            mids12 = all_mids[:12]
            sub12 = pd.DataFrame([r for r in sub_rows if r[0] in set(mids12)], columns=["molecule_id", "smiles"])
            sub12_p = w12 / "submission.csv"
            sub12.to_csv(sub12_p, index=False)
            sha12_0 = sha256_file(sub12_p)

            # Pure-S28b runtime parity: DO NOT create effective_query_spectra.parquet or set S33B_EFF_SPEC_PQ!
            os.environ["CASMI26_WORK_DIR"] = str(w12)
            os.environ.pop("S33B_EFF_SPEC_PQ", None)
            os.environ["S34B_RESCUE_ENABLED"] = "1"
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)

            g12 = {
                "LIB_MAX": {m: 1.0 for m in mids12},
                "_C2_E160_STATE": {
                    "_is_rerun": False,
                    "_v10_out": {m: v10_inc[m] for m in mids12},
                    "_v9_out": {m: v9_inc[m] for m in mids12},
                    "_ice_out": {m: ice_inc[m] for m in mids12},
                    "_gl_out": {m: gl_inc[m] for m in mids12},
                },
            }
            exec(compile(c43_src, "<staged_cell43_smoke12>", "exec"), g12)
            rec12 = g12["_S34B_RECEIPT"]
            assert rec12["status"] == "commit_dryrun_ok", f"12-mol smoke failed: {rec12}"
            assert rec12["query_spectra_source"] == "test.parquet", f"Expected pure-S28b test.parquet fallback: {rec12}"
            assert rec12["smoke_forced_dryrun"] is True
            assert rec12["rank1_changed"] == 0
            assert rec12["n_uncovered_above_slot23"] == 0
            assert rec12["icegl_fish_stats"]["status"] == "applied", f"Expected live ICE+GL applied: {rec12['icegl_fish_stats']}"
            assert sha256_file(sub12_p) == sha12_0, "Commit smoke modified submission.csv!"
            out_s4["smoke_12mol"] = dict(
                status=rec12["status"],
                query_spectra_source=rec12["query_spectra_source"],
                elapsed_s=rec12["elapsed_s"],
                n_active=rec12["n_active_mols"],
                n_passing_3of3=rec12.get("n_mols_passing_3of3", 0),
                icegl_fish_stats=rec12["icegl_fish_stats"],
                n_rescued=rec12["n_mols_rescued"],
                counts=rec12.get("counts"),
                rank1_changed=rec12["rank1_changed"],
                n_uncovered_above_slot23=rec12["n_uncovered_above_slot23"],
                submission_untouched=True,
            )
            print(f"[Suite 4A] 12-mol staged Cell[43] smoke + LIVE ICE/GL + test.parquet fallback PASS in {rec12['elapsed_s']}s! counts={rec12.get('counts')}", flush=True)

        # 4B: Full 400-mol real GPU stress test WITH LIVE ICE/GL + pure-S28b test.parquet fallback + _is_rerun handoff!
        with tempfile.TemporaryDirectory(prefix="s34b_stress400_") as td400:
            w400 = Path(td400)
            if (ice_site_src / ".ice_site_ok").is_file():
                os.symlink(str(ice_site_src), str(w400 / "ice_site"))
            sub400 = pd.DataFrame(sub_rows, columns=["molecule_id", "smiles"])
            sub400_p = w400 / "submission.csv"
            sub400.to_csv(sub400_p, index=False)
            sha400_0 = sha256_file(sub400_p)

            os.environ["CASMI26_WORK_DIR"] = str(w400)
            os.environ.pop("S33B_EFF_SPEC_PQ", None)
            os.environ.pop("KAGGLE_IS_COMPETITION_RERUN", None)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t400 = time.time()
            g400 = {
                "LIB_MAX": lib_max_g,
                "_C2_E160_STATE": {
                    "_is_rerun": True,
                    "_v10_out": v10_inc,
                    "_v9_out": v9_inc,
                    "_ice_out": ice_inc,
                    "_gl_out": gl_inc,
                },
            }
            assets = {
                fn: META_DIR / fn
                for fn in ("s34_downstream_rescue.py", "s34b_pure_s28b_rescue.py", "s34b_rescue_config.json", "lotus_extra_meta.parquet", "lotus_extra_fp10226.npy")
            }
            # Pass is_rerun=None so runner MUST derive rerun=True from _C2_E160_STATE["_is_rerun"]!
            rec400 = run_s34b_pure_s28b_rescue(
                globals_dict=g400,
                expected_shas=shas,
                asset_paths=assets,
                work_dir=w400,
                is_rerun=None,
                rescue_enabled=True,
                input_root=ASSETS,
            )
            dt400 = round(time.time() - t400, 2)
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1) if torch.cuda.is_available() else 0.0
            assert rec400["status"] == "applied_s34b_pure_s28b_rescue", f"400-mol stress expected applied: {rec400}"
            assert rec400["is_rerun"] is True and rec400["query_spectra_source"] == "test.parquet"
            assert rec400["rank1_changed"] == 0
            assert rec400["n_uncovered_above_slot23"] == 0
            assert rec400["icegl_fish_stats"]["status"] == "applied"
            assert dt400 < 480.0, f"400-mol stress too slow: {dt400}s >= 480s!"
            assert sha256_file(sub400_p) != sha400_0 and rec400["post_reread_ok"] is True
            out_s4["stress_400mol"] = dict(
                status=rec400["status"],
                elapsed_s=dt400,
                peak_vram_mb=peak_vram_mb,
                s34b_delta_rss_mb=rec400.get("s34b_delta_rss_mb"),
                n_active=rec400["n_active_mols"],
                fish_stats=rec400.get("fish_stats"),
                v10_v9_stats=rec400.get("v10_v9_stats"),
                s22_stats=rec400.get("s22_stats"),
                icegl_fish_stats=rec400.get("icegl_fish_stats"),
                n_mols_passing_3of3=rec400.get("n_mols_passing_3of3"),
                n_fish_passing_3of3=rec400.get("n_fish_passing_3of3"),
                n_mols_rescued=rec400["n_mols_rescued"],
                total_slots_replaced=rec400["total_slots_replaced"],
                rank1_changed=rec400["rank1_changed"],
                n_uncovered_above_slot23=rec400["n_uncovered_above_slot23"],
                counts=rec400.get("counts"),
                post_reread_ok=rec400["post_reread_ok"],
                sub_changed=True,
            )
            print(f"[Suite 4B] 400x25 GPU stress + LIVE ICE/GL COMMIT PASS in {dt400}s | peak_VRAM={peak_vram_mb} MB | rescued={rec400['n_mols_rescued']} | R1_chg=0 | uncov_gt23=0!", flush=True)

            # 4C: Explicit circuit-breaker test (30/30 weak mols > max(25, 0.65*30)=25 -> preserved_s28b_breaker!)
            mids30 = all_mids[:30]
            sub30 = pd.DataFrame([r for r in sub_rows if r[0] in set(mids30)], columns=["molecule_id", "smiles"])
            sub30_p = w400 / "submission.csv"
            sub30.to_csv(sub30_p, index=False)
            sha30_0 = sha256_file(sub30_p)
            g30 = {
                "IS_RERUN": True,
                "LIB_MAX": {m: 0.40 for m in mids30},
                "_C2_E160_STATE": {
                    "_v10_out": {m: v10_inc[m] for m in mids30},
                    "_v9_out": {m: v9_inc[m] for m in mids30},
                    "_ice_out": {m: {} for m in mids30},
                    "_gl_out": {m: {} for m in mids30},
                },
            }
            rec30 = run_s34b_pure_s28b_rescue(
                globals_dict=g30, expected_shas=shas, asset_paths=assets,
                work_dir=w400, is_rerun=True, rescue_enabled=True, input_root=ASSETS,
            )
            assert rec30["status"] == "preserved_s28b_breaker" and rec30["breaker_tripped"] is True and sha256_file(sub30_p) == sha30_0
            out_s4["circuit_breaker_test"] = dict(status=rec30["status"], breaker_tripped=True, preserved_exact_s28b=True)

            # 4D: Pre-replace & post-replace fault-injection on 12-mol subset
            sub12_f = pd.DataFrame([r for r in sub_rows if r[0] in set(all_mids[:12])], columns=["molecule_id", "smiles"])
            sub12_fp = w400 / "submission.csv"
            sub12_f.to_csv(sub12_fp, index=False)
            sha_bf = sha256_file(sub12_fp)
            rec_bf = run_s34b_pure_s28b_rescue(
                globals_dict=g400, expected_shas=shas, asset_paths=assets,
                work_dir=w400, is_rerun=True, rescue_enabled=True, input_root=ASSETS,
                _fault_hook={"fail_before_replace": True},
            )
            assert sha256_file(sub12_fp) == sha_bf
            out_s4["fail_before_replace"] = dict(status=rec_bf["status"], preserved_exact_s28b=True)

            rec_af = run_s34b_pure_s28b_rescue(
                globals_dict=g400, expected_shas=shas, asset_paths=assets,
                work_dir=w400, is_rerun=True, rescue_enabled=True, input_root=ASSETS,
                _fault_hook={"fail_after_replace": True, "fail_receipt_write": True},
            )
            assert rec_af["status"] in ("applied_s34b_pure_s28b_rescue", "applied_with_post_warn", "preserved_s28b_zero_changes")
            out_s4["fail_after_replace_and_receipt"] = dict(status=rec_af["status"], kept_committed_ok=True)
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
        for k in ("CASMI26_WORK_DIR", "S33B_EFF_SPEC_PQ", "KAGGLE_IS_COMPETITION_RERUN"):
            os.environ.pop(k, None)

    return dict(passed=True, **out_s4)


def main() -> None:
    t0 = time.time()
    report = {"schema": "s34b_e2e_stress_report_v1"}
    report["suite1_static"] = run_suite1_static()
    print("[Suite 1] Static & S28b byte-identity PASS", flush=True)

    report["suite2_unit_icegl"] = run_suite2_unit_and_icegl_veto()
    print("[Suite 2] Config tamper + ICE/GL veto + Tier-2 lock PASS", flush=True)

    nb = json.loads(STAGED_NB.read_text(encoding="utf-8"))
    shas = _extract_cell43_shas(nb)
    report["suite3_toggles_faults"] = run_suite3_toggles_and_faults(shas)
    print("[Suite 3] Toggle NO-WRITE + fault-injection PASS", flush=True)

    report["suite4_gpu_e2e"] = run_suite4_real_gpu_smoke_and_400x25(shas)
    report["total_secs"] = round(time.time() - t0, 2)
    report["all_passed"] = True

    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL 4 SUITES PASSED in {report['total_secs']}s] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
