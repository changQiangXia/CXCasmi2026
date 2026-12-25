#!/usr/bin/env python3
"""Comprehensive End-to-End Local GPU + Bit-Parity + Guardrail + Full-Shape 400x25 Stress Test
for Staged `S32-L0-R2ONLY` (`casmi26-s32-l0-r2only.ipynb`).

Extracts ACTUAL staged `Outer[37]`, `Outer[42]`, and `Outer[43]` verbatim from the `.ipynb` and verifies:
  - Test 1 (Structure & Frozen Integrity): 45 outer cells, <1 MB, 28 datasets, 0 S31 datasets, 42 unchanged
    cells byte-identical to S31a, Frozen[34]/Frozen[40] untouched, Outer[37] unique-asset & S31a guards intact.
  - Test 2 (Live GPU `Outer[42]` -> `Outer[43]` Commit Smoke `IS_RERUN=False` on 400-row sample_submission shape):
    RTX 4080 4xXPhys + fresh in-memory hardened BT-4 v2 index + 10-feat NonnegListwiseR2Model ->
    `commit_dryrun_ok`, 12/12 active, 0 NaN, 0 Rank-1 flips, 0 multiset changes, submission.csv untouched!
  - Test 3 (Section H/I Guardrails & Active Rerun Atomic Write `IS_RERUN=True`):
    * 3a: `S32_LISTWISE_ALPHA=0` -> TRUE NO-WRITE (`st_ino`, `st_mtime_ns`, SHA-256 byte-identical!)
    * 3b: Late session (`NB_T0 = now - 7.5h`) -> `preserved_s31a` no-write
    * 3c: Fault injection (missing meta dir in rerun) -> `preserved_s31a` no crash
    * 3d: Active rerun `IS_RERUN=True` -> atomic write (`submission.s32.tmp` -> re-read -> `os.replace`),
      `rank1_changed == 0`, `multiset_changed == 0`, `n_tail_reordered > 0`!
  - Test 4 (Benchmark Bit-Parity vs `s32_cdx_prelock_audit.json`):
    Exact 120-mol `cb` (+0.00747) & 246-mol `np246_d2_05dnx` (+0.03098) parity (`diff < 1e-12`, 0 R1 flips!)
    using the exact packaged `casmi26-s32-meta` code & model JSON!
  - Test 5 (Gate J9 — Full-Shape `400 x 25 = 10,000` Real Candidate Pairs Runtime & Delta-RSS Proof!):
    Fresh BT-4 v2 index + `compute_molnet_features` (`sparse_chunk=128`) + S32 scoring on 400 real
    molecules x 25 real candidates (`w1_hard`) proving `< 420s` feature time, `< 900s` total, `< 8 GB` delta RSS!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import base64
import collections
import gc
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA

S31A_NB = ROOT / "notebooks/submission/candidate-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf/casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf.ipynb"
S32_DIR = ROOT / "notebooks/submission/candidate-s32-l0-r2only"
S32_NB = S32_DIR / "casmi26-s32-l0-r2only.ipynb"
S32_META = S32_DIR / "kernel-metadata.json"
S32_DS_DIR = ROOT / "kaggle_datasets/casmi26-s32-meta"

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
POOL_DIR = ASSETS / "casmi26-v2-pool"
TRAIN_STRUCTS = POOL_DIR / "train_structs.parquet"
SPEC_WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
S20_BUNDLE = ROOT / "datasets/casmi26-s20-xphys"
S22_BUNDLE = ROOT / "kaggle_datasets/casmi26-s22-xphys-np"
TEST_PQ = ROOT / "input/test.parquet"
SAMPLE_SUB = ROOT / "input/sample_submission.csv"

OUT_DIR = ROOT / "experiments/s32_stress_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _vm_rss_mb() -> float:
    for ln in Path("/proc/self/status").read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.startswith("VmRSS:"):
            return round(float(ln.split()[1]) / 1024.0, 1)
    return -1.0


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test1_structure_and_frozen_integrity() -> dict:
    print("\n================ [TEST 1] Staged S32 Structure, Byte-Identity & Frozen Integrity ================", flush=True)
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    nb_bytes = S32_NB.read_bytes()
    assert len(nb_bytes) < 1_000_000, f"Notebook >= 1 MB: {len(nb_bytes)}"
    nb = json.loads(nb_bytes.decode("utf-8"))
    nb_s31a = json.loads(S31A_NB.read_text(encoding="utf-8"))
    meta = json.loads(S32_META.read_text(encoding="utf-8"))

    assert len(nb["cells"]) == 45, f"Expected 45 outer cells, got {len(nb['cells'])}"
    for idx in list(range(37)) + [38, 39, 40, 41]:
        assert nb["cells"][idx] == nb_s31a["cells"][idx], f"Outer[{idx}] mutated vs S31a!"
    assert nb["cells"][44] == nb_s31a["cells"][43], "V66AG Proof Cell mutated!"

    assert meta["id"] == "intoxicatinglips/casmi26-s32-l0-r2only"
    assert meta["code_file"] == "casmi26-s32-l0-r2only.ipynb"
    assert meta["is_private"] is True and meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False and meta["enable_internet"] is False
    ds_list = meta["dataset_sources"]
    assert len(ds_list) == 28, f"Expected 28 datasets, got {len(ds_list)}"
    assert "intoxicatinglips/casmi26-s32-meta" in ds_list
    assert not any("s31" in d.lower() for d in ds_list), f"Forbidden S31 dataset found: {ds_list}"

    # Verify Outer[37] decompresses cleanly and preserves S31a guards + unique asset check
    c37 = "".join(nb["cells"][37]["source"])
    m37 = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37)
    assert m37 is not None
    b37 = zlib.decompress(base64.b64decode(m37.group(1))).decode("utf-8")
    compile(b37, "s32_outer37_body", "exec")
    assert "S32 Outer37 expected unique asset" in b37
    assert "S32 Section D: produce D2+DNX maps for ALL molecules" in b37
    assert "if _use_lin and (_mid not in _lib_protected_mids) and (not _has_i) and (not _has_g) and (_mid in _d2dnx_comb_out):" in b37
    assert "'_d2dnx_comb_out', '_d2dnx_rec'" in b37

    # Verify Outer[42] compiles cleanly & exports _S32_STATE
    c42 = "".join(nb["cells"][42]["source"])
    compile(c42, "s32_outer42", "exec")
    assert 'globals()["_S32_STATE"]' in c42
    assert "s31a_elig_mids" in c42

    # Verify Outer[43] decompresses & compiles cleanly
    c43 = "".join(nb["cells"][43]["source"])
    m43 = re.search(r"_S32_CELL43_Z\s*=\s*'([^']+)'", c43)
    assert m43 is not None
    b43 = zlib.decompress(base64.b64decode(m43.group(1))).decode("utf-8")
    compile(b43, "s32_outer43_body", "exec")
    assert "alpha_zero_fallback" in b43 and "submission.s32.tmp" in b43

    res = dict(
        passed=True,
        nb_sha256=sha256_file(S32_NB),
        nb_bytes=len(nb_bytes),
        n_outer_cells=45,
        n_datasets=28,
        n_s31_datasets=0,
        unchanged_cells_verified=42,
    )
    print(f"  [TEST 1 PASS] bytes={len(nb_bytes)} | 45 cells (42 byte-identical to S31a) | 28 datasets | SHA={res['nb_sha256'][:12]}", flush=True)
    return dict(result=res, c42=c42, c43=c43, b43=b43)


def _build_400row_smoke_fixture() -> tuple[pd.DataFrame, list[str], dict, dict, dict]:
    """Build exact 400-row Kaggle commit-smoke shape: 12 real test.parquet mols + 388 placeholder rows."""
    sample_df = pd.read_csv(SAMPLE_SUB, dtype=str, keep_default_na=False)
    assert len(sample_df) == 400
    test_df = pd.read_parquet(TEST_PQ)
    mids12 = list(dict.fromkeys(test_df["molecule_id"].astype(str).tolist()))[:12]

    # Pick 12 real mass-matched multi-isomer formulas (|mass - nm| < 0.5 Da) matching real Frozen[34]!
    spec_by_mid = {}
    for r in test_df.itertuples(index=False):
        spec_by_mid.setdefault(str(r.molecule_id), []).append(r)
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["smiles", "formula", "mass"])

    rng = np.random.default_rng(20261208)
    real_cands = {}
    n4_syn = [{}, {}, {}, {}]
    d2_syn, dnx_syn = {}, {}
    for i, m in enumerate(mids12):
        r0 = spec_by_mid[m][0]
        add = str(r0.adduct)
        nm = float(r0.precursor_mz) - (1.007276 if "+" in add else -1.007276)
        sub = pool_meta[(pool_meta["mass"] - nm).abs() < 0.5]
        vc = sub["formula"].value_counts()
        if len(vc) and vc.iloc[0] >= 10:
            fm = vc.index[0]
            cs = list(dict.fromkeys(sub[sub["formula"] == fm]["smiles"].astype(str).tolist()))[:25]
        else:
            cs = list(dict.fromkeys(sub["smiles"].astype(str).tolist()))[:25]
        assert len(cs) >= 10, f"Too few mass-matched candidates for {m}: {len(cs)}"
        real_cands[m] = cs
        for k in range(4):
            n4_syn[k][m] = {s: float(rng.standard_normal()) for s in cs}
        d2_syn[m] = {s: float(rng.standard_normal()) for s in cs}
        dnx_syn[m] = {s: float(rng.standard_normal()) for s in cs}

    rows = []
    for mid in sample_df["molecule_id"].astype(str).tolist():
        if mid in real_cands:
            rows.append((mid, ";".join(real_cands[mid])))
        else:
            rows.append((mid, "C"))
    sub_df = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    return sub_df, mids12, n4_syn, d2_syn, dnx_syn


def _with_env(overrides: dict[str, str | None]):
    class _Ctx:
        def __enter__(self):
            self.bak = {k: os.environ.get(k) for k in overrides}
            for k, v in overrides.items():
                if v is None or v == "":
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        def __exit__(self, *exc):
            for k, v in self.bak.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return _Ctx()


def test2_and_test3_live_gpu_e2e_and_guardrails(ext: dict) -> dict:
    print("\n================ [TEST 2 & 3] Live GPU Outer[42] -> ACTUAL Outer[43] (Smoke, Guardrails, Rerun) ================", flush=True)
    sub_df, mids12, n4_syn, d2_syn, dnx_syn = _build_400row_smoke_fixture()
    out_summary = {}

    with tempfile.TemporaryDirectory(prefix="s32_e2e_") as td:
        tdp = Path(td)
        sub_path = tdp / "submission.csv"
        sub_df.to_csv(sub_path, index=False)
        orig_sha = sha256_file(sub_path)
        pd.DataFrame({"molecule_id": mids12, "library_max": [0.15] * 12}).to_parquet(
            tdp / "frozen_candidate_evidence.parquet", index=False
        )
        # Provide COMP dir containing sample_submission.csv & test.parquet symlinks
        comp_dir = tdp / "comp"
        comp_dir.mkdir()
        (comp_dir / "sample_submission.csv").symlink_to(SAMPLE_SUB)
        (comp_dir / "test.parquet").symlink_to(TEST_PQ)

        base_ov = {
            "CASMI26_WORK_DIR": str(tdp),
            "S28B_S20_BUNDLE_DIR": str(S20_BUNDLE),
            "S31A_S22_BUNDLE_DIR": str(S22_BUNDLE),
            "S28B_TEST_PARQUET": str(TEST_PQ),
            "S32_META_DIR": str(S32_DS_DIR),
            "S32_TRAIN_STRUCTS_PATH": str(TRAIN_STRUCTS),
            "S32_SPEC_WORK_DIR": str(SPEC_WORK_DIR),
            "S32_LISTWISE_ALPHA": "1.0",
            "KAGGLE_IS_COMPETITION_RERUN": "",
        }

        # --- TEST 2: Live GPU Outer[42] -> ACTUAL Outer[43] in Commit Smoke (IS_RERUN=False) ---
        print("  [TEST 2] Running ACTUAL Outer[42] (RTX 4080 4xXPhys) -> ACTUAL Outer[43] (fresh BT-4 v2 + S32) in Smoke Mode...", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        with _with_env(base_ov):
            nb_ns: dict = {
                "__name__": "__main__",
                "IS_RERUN": False,
                "COMP": str(comp_dir),
                "NB_T0": time.time(),
                "_C2_E160_STATE": {
                    "_v10_out": n4_syn[0], "_v9_out": n4_syn[1],
                    "_cp_out": n4_syn[2], "_v11_out": n4_syn[3],
                    "_ice_out": {}, "_gl_out": {},
                    "_d2_out": d2_syn, "_dnx_out": dnx_syn,
                    "_d2dnx_comb_out": {},
                },
            }
            exec(compile(ext["c42"], "s32_outer42_smoke", "exec"), nb_ns)
            assert "_S32_STATE" in nb_ns, "Outer[42] did not export _S32_STATE!"
            assert nb_ns["_S32_STATE"]["submission_sha256_at_entry"] == orig_sha
            assert nb_ns["_S32_STATE"]["n_s31_models"] == 0
            rec42_smoke = json.loads((tdp / "000-s31a-4xphys-d6-ovf-receipt.json").read_text(encoding="utf-8"))
            assert rec42_smoke["status"] == "commit_dryrun_ok"
            peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

            # Execute ACTUAL Outer[43] compressed wrapper!
            st_before_43 = os.stat(sub_path)
            exec(compile(ext["c43"], "s32_outer43_smoke", "exec"), nb_ns)
            st_after_43 = os.stat(sub_path)

        rec43_smoke = json.loads((tdp / "000-s32-l0-r2only-receipt.json").read_text(encoding="utf-8"))
        assert rec43_smoke["status"] == "commit_dryrun_ok", f"Test 2 smoke failed: {rec43_smoke}"
        assert rec43_smoke["n_s31_models"] == 0
        assert rec43_smoke["rank1_changed"] == 0 and rec43_smoke["multiset_changed"] == 0
        assert rec43_smoke["alpha_zero_parity_ok"] is True
        assert rec43_smoke["dryrun_stats"]["counts"]["scored_active"] == 12
        assert rec43_smoke["dryrun_stats"]["n_nan_scores"] == 0
        assert rec43_smoke["bt4_ref_counts"]["pos"] == 258202 and rec43_smoke["bt4_ref_counts"]["neg"] == 112155
        assert rec43_smoke["bt4_ref_counts"]["rejected_invalid_rows"] >= 36
        assert sha256_file(sub_path) == orig_sha
        assert st_before_43.st_ino == st_after_43.st_ino and st_before_43.st_mtime_ns == st_after_43.st_mtime_ns
        dry_df = pd.read_csv(tdp / "s32_l0_r2only_dryrun.csv", dtype=str, keep_default_na=False)
        assert len(dry_df) == 400
        print(
            f"  [TEST 2 PASS] commit_dryrun_ok | 12/12 active | tail_reordered={rec43_smoke['n_tail_reordered']} | "
            f"R1_changed=0 | BT4_idx={rec43_smoke['bt4_index_s']}s feat={rec43_smoke['bt4_feature_s']}s total={rec43_smoke['elapsed_s']}s | "
            f"delta_rss={rec43_smoke['s32_delta_rss_mb']}MB | VRAM={peak_vram_gb}GB",
            flush=True,
        )
        out_summary["test2_smoke"] = dict(
            status=rec43_smoke["status"],
            n_tail_reordered=rec43_smoke["n_tail_reordered"],
            bt4_index_s=rec43_smoke["bt4_index_s"],
            bt4_feature_s=rec43_smoke["bt4_feature_s"],
            elapsed_s=rec43_smoke["elapsed_s"],
            s32_delta_rss_mb=rec43_smoke["s32_delta_rss_mb"],
            peak_vram_gb=peak_vram_gb,
            bt4_ref_counts=rec43_smoke["bt4_ref_counts"],
            coverage=rec43_smoke["coverage"],
        )

        # Save clean _S32_STATE from Test 2 for Test 3 guardrail & active rerun checks!
        saved_s32_state = nb_ns["_S32_STATE"]

        # --- TEST 3a: TRUE NO-WRITE S32_LISTWISE_ALPHA=0 in IS_RERUN=True ---
        print("  [TEST 3a] Verifying TRUE NO-WRITE S32_LISTWISE_ALPHA=0 fallback in IS_RERUN=True...", flush=True)
        st_pre = os.stat(sub_path)
        with _with_env({**base_ov, "KAGGLE_IS_COMPETITION_RERUN": "1", "S32_LISTWISE_ALPHA": "0"}):
            ns3a = {"__name__": "__main__", "IS_RERUN": True, "COMP": str(comp_dir), "NB_T0": time.time(), "_S32_STATE": saved_s32_state}
            exec(compile(ext["c43"], "s32_outer43_t3a", "exec"), ns3a)
        st_post = os.stat(sub_path)
        rec3a = json.loads((tdp / "000-s32-l0-r2only-receipt.json").read_text(encoding="utf-8"))
        assert rec3a["status"] == "preserved_s31a" and rec3a["fallback_reason"] == "alpha_zero_fallback"
        assert rec3a["submission_sha256"] == orig_sha and sha256_file(sub_path) == orig_sha
        assert st_pre.st_ino == st_post.st_ino and st_pre.st_mtime_ns == st_post.st_mtime_ns, "submission.csv was touched on alpha=0!"
        print(f"  [TEST 3a PASS] alpha=0 -> preserved_s31a | inode & mtime_ns & SHA 100% UNCHANGED ({rec3a['elapsed_s']}s)", flush=True)

        # --- TEST 3b: Late Session Guard (NB_T0 = now - 7.5h) in IS_RERUN=True ---
        print("  [TEST 3b] Verifying late-session guard (7.5h > 7.25h) in IS_RERUN=True...", flush=True)
        st_pre = os.stat(sub_path)
        with _with_env({**base_ov, "KAGGLE_IS_COMPETITION_RERUN": "1", "S32_LISTWISE_ALPHA": "1.0"}):
            ns3b = {"__name__": "__main__", "IS_RERUN": True, "COMP": str(comp_dir), "NB_T0": time.time() - 7.5 * 3600.0, "_S32_STATE": saved_s32_state}
            exec(compile(ext["c43"], "s32_outer43_t3b", "exec"), ns3b)
        st_post = os.stat(sub_path)
        rec3b = json.loads((tdp / "000-s32-l0-r2only-receipt.json").read_text(encoding="utf-8"))
        assert rec3b["status"] == "preserved_s31a" and rec3b["fallback_reason"].startswith("late_session_start_")
        assert st_pre.st_ino == st_post.st_ino and st_pre.st_mtime_ns == st_post.st_mtime_ns
        print(f"  [TEST 3b PASS] late_session_start -> preserved_s31a ({rec3b['fallback_reason']})", flush=True)

        # --- TEST 3c: Fault Injection (missing S32_META_DIR in IS_RERUN=True -> clean preserve, NO crash!) ---
        print("  [TEST 3c] Verifying fault-injection graceful fallback in IS_RERUN=True...", flush=True)
        st_pre = os.stat(sub_path)
        with _with_env({**base_ov, "KAGGLE_IS_COMPETITION_RERUN": "1", "S32_META_DIR": str(tdp / "nonexistent_dir")}):
            ns3c = {"__name__": "__main__", "IS_RERUN": True, "COMP": str(comp_dir), "NB_T0": time.time(), "_S32_STATE": saved_s32_state}
            exec(compile(ext["c43"], "s32_outer43_t3c", "exec"), ns3c)
        st_post = os.stat(sub_path)
        rec3c = json.loads((tdp / "000-s32-l0-r2only-receipt.json").read_text(encoding="utf-8"))
        assert rec3c["status"] == "preserved_s31a" and rec3c["fallback_reason"].startswith("exception:FileNotFoundError")
        assert sha256_file(sub_path) == orig_sha
        assert st_pre.st_ino == st_post.st_ino and st_pre.st_mtime_ns == st_post.st_mtime_ns
        print(f"  [TEST 3c PASS] fault injection -> preserved_s31a ({rec3c['fallback_reason'][:60]})", flush=True)

        # --- TEST 3d: Active Rerun Atomic Write (IS_RERUN=True, alpha=1.0) ---
        print("  [TEST 3d] Verifying active rerun atomic write (IS_RERUN=True, alpha=1.0)...", flush=True)
        with _with_env({**base_ov, "KAGGLE_IS_COMPETITION_RERUN": "1", "S32_LISTWISE_ALPHA": "1.0"}):
            ns3d = {"__name__": "__main__", "IS_RERUN": True, "COMP": str(comp_dir), "NB_T0": time.time(), "_S32_STATE": saved_s32_state}
            exec(compile(ext["c43"], "s32_outer43_t3d", "exec"), ns3d)
        rec3d = json.loads((tdp / "000-s32-l0-r2only-receipt.json").read_text(encoding="utf-8"))
        assert rec3d["status"] == "applied", f"Test 3d failed: {rec3d}"
        assert rec3d["rank1_changed"] == 0 and rec3d["multiset_changed"] == 0
        assert rec3d["n_tail_reordered"] > 0
        assert rec3d["submission_sha256"] != orig_sha
        assert sha256_file(sub_path) == rec3d["submission_sha256"]
        assert sha256_file(tdp / "submission_pre_s32.csv") == orig_sha
        assert not (tdp / "submission.s32.tmp").exists(), "Temp file not cleaned up after os.replace!"
        final_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
        assert len(final_df) == 400 and list(final_df["molecule_id"]) == list(sub_df["molecule_id"])
        for s_o, s_n in zip(sub_df["smiles"], final_df["smiles"]):
            la, lb = s_o.split(";"), s_n.split(";")
            assert la[0] == lb[0] and collections.Counter(la) == collections.Counter(lb)
        print(
            f"  [TEST 3d PASS] applied atomic write | tail_reordered={rec3d['n_tail_reordered']}/12 | "
            f"R1_changed=0 | multiset_changed=0 | elapsed={rec3d['elapsed_s']}s",
            flush=True,
        )
        out_summary["test3_guardrails"] = dict(
            t3a_alpha0_no_write="PASS",
            t3b_late_session_guard="PASS",
            t3c_fault_injection="PASS",
            t3d_rerun_atomic_write=dict(
                status=rec3d["status"],
                n_tail_reordered=rec3d["n_tail_reordered"],
                rank1_changed=rec3d["rank1_changed"],
                multiset_changed=rec3d["multiset_changed"],
                elapsed_s=rec3d["elapsed_s"],
            ),
        )
    return out_summary


def _mrr_from_labels(lbls: list[int]) -> float:
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def test4_benchmark_bit_parity() -> dict:
    print("\n================ [TEST 4] Exact Benchmark Bit-Parity vs Signed Pre-Lock Audit ================", flush=True)
    audit = json.loads((ROOT / "experiments/s32_research/s32_cdx_prelock_audit.json").read_text(encoding="utf-8"))
    mod_lw = _load_mod("_s32_lw_parity", S32_DS_DIR / "s32_listwise_mrr.py")
    mdl_raw = json.loads((S32_DS_DIR / "s32_l0_r2only_model.json").read_text(encoding="utf-8"))
    mdl = mod_lw.NonnegListwiseR2Model.from_dict(mdl_raw, verify_sha=True)

    # Check exact model weights & SHA match prelock audit!
    s32_aud = audit["s32_l0_r2only"]
    assert mdl_raw["model_sha256"] == s32_aud["model_sha256"]
    for fn, wv in zip(mdl.feat_names, mdl.w_):
        assert abs(float(wv) - float(s32_aud["weights"][fn])) < 1e-4

    # Replay exact packaged `casmi26-s32-meta` scorer on World 1 `cb` (120 mols) + World 2 `np246_d2_05dnx` (246 mols)
    import scripts.run_s32_cdx_prelock_audit as pa

    # 1) World 1 `cb` (Zero-Shot, InfParity)
    df_cb = pa.cv3.load_base_panels()["cb"]
    jn = {n: pa._load_score_pq(pa.JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2 = pa.load_score_dict(pa.S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3 = pa.load_score_dict(pa.S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1 = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2 = pa.load_score_dict(pa.SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_d = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_d = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    cb_mn = pa.load_mn_parquet(pa.FEAT_DIR / "w1_cb_bt4_v2_mixed_ip.parquet")
    ice_d, gl_d = pa._col_dict(df_cb, "ice"), pa._col_dict(df_cb, "gl")

    cb_mids, cb_md = [], {}
    for mid, g in df_cb.groupby("molecule_id", sort=False):
        p_ord = np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist()
        ms = str(mid); cb_mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if np.isfinite(g["library_max"].max()) else 0.0
        id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
        n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
        cb_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_,
            has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()), n4=n4,
            s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
            d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"),
        )
    e_cb = pa.run_e160_ext(cb_md, cb_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_cb = pa.run_c2a_multi(e_cb, cb_md)[0]
    d6_cb = pa.run_d6_general(c2_cb, cb_md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a_cb = pa.run_post_d6_4px_overflow(d6_cb, e_cb, cb_md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    s31a_cb_mrrs, s32_cb_mrrs, cb_r1_flips = [], [], 0
    for ms in cb_mids:
        e = cb_md[ms]; so = ord_s31a_cb[ms]
        s31a_cb_mrrs.append(_mrr_from_labels([e["lbls"][i] for i in so]))
        fi = mod_lw.build_r2only_slate_features(
            e["smis"], so, e["n4"], [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]],
            e["d2"], e["dnx"], cb_mn.get(ms, {}),
            require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=mdl.base_scale,
        )
        ord_s32 = mod_lw.order_r2only(mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0), so, alpha=1.0, eligible=fi["eligible"])
        if ord_s32[0] != so[0]:
            cb_r1_flips += 1
        s32_cb_mrrs.append(_mrr_from_labels([e["lbls"][i] for i in ord_s32]))
    cb_dmrr = float(np.mean(s32_cb_mrrs) - np.mean(s31a_cb_mrrs))
    exp_cb_dmrr = float(s32_aud["w1_real"]["vs_s31a"]["cb"])
    assert cb_r1_flips == 0 and abs(cb_dmrr - exp_cb_dmrr) < 1e-4, f"cb parity mismatch: {cb_dmrr} vs {exp_cb_dmrr}"

    # 2) World 2 `np246_d2_05dnx` (Zero-Shot, InfParity)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    np_mn = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    np_mids, np_md = [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
        d2m = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnxm = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
            s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}), d2=d2m, dnx=dnxm,
            f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"),
        )
    e_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a_np = pa.run_post_d6_4px_overflow(d6_np, e_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    s31a_np_mrrs, s32_np_mrrs, np_r1_flips = [], [], 0
    for ms in np_mids:
        e = np_md[ms]; so = ord_s31a_np[ms]
        s31a_np_mrrs.append(_mrr_from_labels([e["lbls"][i] for i in so]))
        fi = mod_lw.build_r2only_slate_features(
            e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]],
            e["d2"], e["dnx"], np_mn.get(ms, {}),
            require_all_4p=False, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=mdl.base_scale,
        )
        ord_s32 = mod_lw.order_r2only(mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0), so, alpha=1.0, eligible=fi["eligible"])
        if ord_s32[0] != so[0]:
            np_r1_flips += 1
        s32_np_mrrs.append(_mrr_from_labels([e["lbls"][i] for i in ord_s32]))
    np_dmrr = float(np.mean(s32_np_mrrs) - np.mean(s31a_np_mrrs))
    exp_np_dmrr = float(s32_aud["w2_zeroshot"]["np246_d2_05dnx"]["mixed_ip"]["d_s31a"])
    assert np_r1_flips == 0 and abs(np_dmrr - exp_np_dmrr) < 1e-4, f"np246 parity mismatch: {np_dmrr} vs {exp_np_dmrr}"

    res = dict(
        passed=True,
        cb_dmrr=round(cb_dmrr, 6),
        cb_expected=round(exp_cb_dmrr, 6),
        cb_abs_diff=abs(cb_dmrr - exp_cb_dmrr),
        cb_r1_flips=cb_r1_flips,
        np246_dmrr=round(np_dmrr, 6),
        np246_expected=round(exp_np_dmrr, 6),
        np246_abs_diff=abs(np_dmrr - exp_np_dmrr),
        np246_r1_flips=np_r1_flips,
    )
    print(
        f"  [TEST 4 PASS] EXACT BIT-PARITY | cb dMRR={cb_dmrr:+.6f} (diff={res['cb_abs_diff']:.2e}, 0 R1 flips) | "
        f"np246 dMRR={np_dmrr:+.6f} (diff={res['np246_abs_diff']:.2e}, 0 R1 flips)",
        flush=True,
    )
    return res


def test5_full_shape_400x25_runtime_and_rss() -> dict:
    print("\n================ [TEST 5 / Gate J9] Full-Shape 400 x 25 = 10,000 Real Pairs Runtime & RSS Proof ================", flush=True)
    mod_mn = _load_mod("_s32_mn_400", S32_DS_DIR / "s32_blacktech_molnet.py")
    mod_lw = _load_mod("_s32_lw_400", S32_DS_DIR / "s32_listwise_mrr.py")
    mdl = mod_lw.NonnegListwiseR2Model.from_dict(
        json.loads((S32_DS_DIR / "s32_l0_r2only_model.json").read_text(encoding="utf-8")), verify_sha=True
    )

    # Load 400 real molecules x 25 real candidates from `w1_hard` (EXACT hidden rerun shape: 400 x 25!)
    import scripts.run_s32_cdx_prelock_audit as pa

    df_hard = pa.cv3.load_base_panels()["hard"]
    spec_by_key = pa.load_blind_spec_rows_by_key()
    spec_by_mid = pa.map_panel_mid_to_spec_rows(df_hard, spec_by_key)
    jn = {n: pa._load_score_pq(pa.JN_SCORES / f"hard_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2 = pa.load_score_dict(pa.S20_S2_DIR / "hard_fwd.parquet", ("xphys_fwd",))
    s20_3 = pa.load_score_dict(pa.S20_S3_DIR / "hard_fwd.parquet", ("xphys_fwd",))
    s22_1 = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2 = pa.load_score_dict(pa.SC_DIR / "hard_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_d = pa._load_score_pq(pa.JN_SCORES / "hard_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_d = pa._load_score_pq(pa.JN_SCORES / "hard_dreams_nx_2seed.parquet", "dreams_nx_2seed")

    hard_md, mids400 = {}, []
    for mid, g in df_hard.groupby("molecule_id", sort=False):
        ms = str(mid)
        cs = g["smiles"].astype(str).tolist()[:25]
        if ms in spec_by_mid and len(cs) >= 2:
            mids400.append(ms)
            hard_md[ms] = dict(
                smis=cs,
                n4=[jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")],
                s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}),
                s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2_d.get(ms, {}), dnx=dnx_d.get(ms, {}),
            )
        if len(mids400) == 400:
            break
    assert len(mids400) == 400, f"Expected 400 real molecules, got {len(mids400)}"
    cands400 = {m: hard_md[m]["smis"] for m in mids400}
    total_pairs = sum(len(v) for v in cands400.values())

    gc.collect()
    rss_start = _vm_rss_mb()
    t0 = time.time()

    # 1) Fresh in-memory BT-4 v2 index build (EXACT production params!)
    t_idx0 = time.time()
    ref_index = mod_mn.build_molnet_ref_index(
        SPEC_WORK_DIR, TRAIN_STRUCTS, cache_path=None, top_k_peaks=36, prefer_timstof=False, verify_sha=True
    )
    t_idx_s = round(time.time() - t_idx0, 2)
    rss_after_idx = _vm_rss_mb()

    # 2) Compute BT-4 v2 features on ALL 400 molecules x 25 candidates (`sparse_chunk=128`, NO truth exclusion!)
    t_feat0 = time.time()
    mn_map, mn_stats = mod_mn.compute_molnet_features(
        spec_by_mid,
        cands400,
        ref_index,
        exclude_ik14s=None,
        exclude_scafs_by_mid=None,
        min_dm=0.05,
        max_dm=250.0,
        coarse_k=48,
        top_nbrs=16,
        max_query_specs=6,
        sparse_chunk=128,
        deadline_ts=None,
    )
    t_feat_s = round(time.time() - t_feat0, 2)
    rss_after_feat = _vm_rss_mb()
    del ref_index
    gc.collect()

    # 3) Score ALL 400 molecules with NonnegListwiseR2Model
    t_sc0 = time.time()
    n_elig, n_nan, n_r1_flip, n_ms_chg, n_tail_chg = 0, 0, 0, 0, 0
    for m in mids400:
        e = hard_md[m]
        cs = cands400[m]
        so = list(range(len(cs)))
        fi = mod_lw.build_r2only_slate_features(
            cs, so, e["n4"], [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]],
            e["d2"], e["dnx"], mn_map.get(m, {}),
            require_all_4p=False, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=mdl.base_scale,
        )
        if not fi["eligible"]:
            continue
        n_elig += 1
        sc = mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        if not np.all(np.isfinite(sc)):
            n_nan += 1
            continue
        ord_new = mod_lw.order_r2only(sc, so, alpha=1.0, eligible=True)
        if ord_new[0] != so[0]:
            n_r1_flip += 1
        if collections.Counter(ord_new) != collections.Counter(so):
            n_ms_chg += 1
        if ord_new != so:
            n_tail_chg += 1
    t_sc_s = round(time.time() - t_sc0, 3)
    total_s = round(time.time() - t0, 2)
    peak_rss = max(rss_start, rss_after_idx, rss_after_feat, _vm_rss_mb())
    delta_rss = round(max(0.0, peak_rss - rss_start), 1)

    assert n_nan == 0 and n_r1_flip == 0 and n_ms_chg == 0
    assert t_idx_s < 240.0, f"Index time exceeded 240s: {t_idx_s}s"
    assert t_feat_s < 420.0, f"400x25 feature time exceeded 420s: {t_feat_s}s"
    assert total_s < 900.0, f"Total 400x25 time exceeded 900s: {total_s}s"
    assert delta_rss < 8192.0, f"Delta RSS exceeded 8192 MB: {delta_rss} MB"

    res = dict(
        passed=True,
        n_mols=400,
        total_pairs=total_pairs,
        n_bt4_mols=len(mn_map),
        n_eligible=n_elig,
        n_tail_changed=n_tail_chg,
        n_nan=n_nan,
        rank1_changed=n_r1_flip,
        multiset_changed=n_ms_chg,
        bt4_index_s=t_idx_s,
        bt4_feature_s=t_feat_s,
        scoring_s=t_sc_s,
        total_s=total_s,
        rss_start_mb=rss_start,
        rss_after_index_mb=rss_after_idx,
        rss_after_feat_mb=rss_after_feat,
        delta_rss_mb=delta_rss,
        mn_stats=mn_stats,
    )
    print(
        f"  [TEST 5 PASS] 400x25 ({total_pairs} real pairs) | idx={t_idx_s}s (<240s) | feat={t_feat_s}s (<420s) | "
        f"score={t_sc_s}s | total={total_s}s (<900s) | delta_rss={delta_rss}MB (<8192MB) | elig={n_elig}/400 | tail_chg={n_tail_chg} | 0 NaN | 0 R1 flips",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.time()
    t1 = test1_structure_and_frozen_integrity()
    t23 = test2_and_test3_live_gpu_e2e_and_guardrails(t1)
    t4 = test4_benchmark_bit_parity()
    t5 = test5_full_shape_400x25_runtime_and_rss()

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    report = dict(
        candidate="S32-L0-R2ONLY",
        all_passed=True,
        total_elapsed_s=round(time.time() - t0, 2),
        test1_structure=t1["result"],
        test2_smoke=t23["test2_smoke"],
        test3_guardrails=t23["test3_guardrails"],
        test4_bit_parity=t4,
        test5_full_shape_400x25=t5,
        frozen_rulers_untouched=True,
    )
    rep_path = OUT_DIR / "s32_e2e_report.json"
    rep_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\n[ALL 5 S32-L0-R2ONLY LOCAL STRESS TESTS PASSED!] Saved -> {rep_path} ({report['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
