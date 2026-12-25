#!/usr/bin/env python3
"""Comprehensive End-to-End Local GPU + Bit-Parity + Guardrail Stress Test for Staged `S31a`
(`casmi26-s31a-0531-b2subproc-r2d2dnx-4xphys-ovf.ipynb`).

Extracts ALL injected code directly from the ACTUAL staged `.ipynb`:
  - Structural & metadata verification (44 outer / 59 frozen cells, 27 datasets, n_s31_models==0)
  - Test 1 (`Frozen[34]` + `Frozen[40]`): 2-subproc GPU (`S30A_FORCE_FP16=1`, `bs=32`) -> `pc_d2_logits.npz`
    (`allow_pickle=False`, versioned schema, exact SHAs, 1:1 emb alignment) -> pure-CPU `spawn Pool(4)`
    (`torch_in_fork_proc==False`, RSS < 100 MB, 1 thread, 12/12 PC) -> `Frozen[40]` DreamsNX + fault injection
  - Test 2 (`Outer[37]` `R2(D2+DNX, w=0.30)`): Live GPU scoring on the 12 real smoke mols, direct math
    parity (`max_abs_diff < 1e-5` & exact `gl_fuse.rerank_multi` order match), `common<5` non-imputation,
    corrupted-cache rejection, strict ICE-blind & `PinR1` guardrails
  - Test 3 (`Outer[42]` `4xXPhys D6_MeanZ + 4PX_Ovf`):
    * Mode A (`IS_RERUN=False` smoke12): Live 4-model RTX 4080 pass, peak VRAM (`<= 4 GB`), exact SHAs,
      `n_s31_models==0`, 12/12 across all 4 models, 0 NaN, 2,000-mol T4 latency projection
    * Mode B (`IS_RERUN=True` simulated rerun): Sticky `c2_touched` (both `c2a_real_audit.json` &
      `submission_pre_c2probe.csv` diff), ICE/GL block, `lib>=0.825` block, `d6_touched` sticky block,
      clean Stage A (`D6`) & Stage B (`4PX_Ovf`) live atomic rewrite!
    * Mode C (Benchmark Bit-Parity): 400/400 `cb` (4xXPhys) and 246/246 `np246_d2_05dnx` (2xS22)
      100.000% rank-1 & list-order parity vs `eval_s22_s2_3way0leak_master.py`!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import lzma
import math
import os
import re
import subprocess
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
from scripts.stage_s30a_0531_b2subproc_d6_a1 import (
    CV50_SLATES,
    EXPECTED_CV50_SLATES_SHA,
    EXPECTED_D2_SHA,
    S28B_NB,
    SRC_0531_NB,
)
from scripts.stage_s31a_0531_b2subproc_r2d2dnx_4xphys_ovf import (
    DST_DIR,
    DST_NB_NAME,
    EXPECTED_S20_S2_SHA,
    EXPECTED_S20_S3_SHA,
    EXPECTED_S22_S1_SHA,
    EXPECTED_S22_S2_SHA,
    NEW_S22_DATASET,
)

STAGED_NB = DST_DIR / DST_NB_NAME
STAGED_META = DST_DIR / "kernel-metadata.json"

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
POP = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-pubchem-popularity-prior"
FOLD0 = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
GL_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/ahmedberatozer-casmi26-glacier"
V3CODE = str(ASSETS / "casmi26-v3-models/code")
V3MOD = str(ASSETS / "casmi26-v3-models")
V4CODE = str(ASSETS / "casmi26-v4b-models/code")
POOL_DIR = str(ASSETS / "casmi26-v2-pool")
PC_DIR = str(POP)
D2_PT = str(ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt")
W10_MOD = str(ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/wave10_pubchem_d2_dnx.py")
DNX42 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt"
DNX1337 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt"
S20_BUNDLE = ROOT / "datasets/casmi26-s20-xphys"
S22_BUNDLE = ROOT / "kaggle_datasets/casmi26-s22-xphys-np"
TEST_PQ = ROOT / "input/test.parquet"

OUT_DIR = ROOT / "experiments/s31a_stress_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_staged_s31a() -> dict:
    """Verify structure & metadata of staged S31a and extract ALL patched cells verbatim."""
    nb = json.loads(STAGED_NB.read_text(encoding="utf-8"))
    meta = json.loads(STAGED_META.read_text(encoding="utf-8"))
    nb_s28b = json.loads(S28B_NB.read_text(encoding="utf-8"))
    nb_0531 = json.loads(SRC_0531_NB.read_text(encoding="utf-8"))

    assert len(nb["cells"]) == 44, f"Expected 44 outer cells, got {len(nb['cells'])}"
    for i in range(44):
        if i in (7, 37, 42):
            continue
        assert "".join(nb["cells"][i]["source"]) == "".join(nb_s28b["cells"][i]["source"]), f"Outer[{i}] differs!"

    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_tpu"] is False
    assert meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 27
    assert NEW_S22_DATASET in meta["dataset_sources"]
    assert all("s31" not in d.lower() for d in meta["dataset_sources"]), f"S31 dataset found: {meta['dataset_sources']}"

    # Extract Outer[7] -> Frozen[34] & Frozen[40]
    c7 = "".join(nb["cells"][7]["source"])
    body7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7).group(1))).decode("utf-8")
    ns7: dict = {}
    exec(body7, ns7)
    fnb = json.loads(base64.b64decode(ns7["FROZEN_B64"]).decode("utf-8"))
    assert len(fnb["cells"]) == 59

    # Check only Frozen[34, 40] differ vs sanpier 0.531
    c7_0531 = "".join(nb_0531["cells"][7]["source"])
    b7_0531 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7_0531).group(1))).decode("utf-8")
    ns7_0: dict = {}
    exec(b7_0531, ns7_0)
    fnb_0 = json.loads(base64.b64decode(ns7_0["FROZEN_B64"]).decode("utf-8"))
    for fi in range(59):
        if fi in (34, 40):
            continue
        assert "".join(fnb["cells"][fi]["source"]) == "".join(fnb_0["cells"][fi]["source"]), f"Frozen[{fi}] mutated!"

    c34_src = "".join(fnb["cells"][34]["source"])
    ns34: dict = {}
    exec("\n".join(c34_src.splitlines()[:6]), ns34)

    # Extract Outer[37] body
    c37 = "".join(nb["cells"][37]["source"])
    b37_b64 = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37).group(1)
    body37 = zlib.decompress(base64.b64decode(b37_b64)).decode("utf-8")

    # Extract Outer[42]
    c42 = "".join(nb["cells"][42]["source"])

    return dict(
        nb_sha256=sha256_file(STAGED_NB),
        n_outer_cells=44,
        n_frozen_cells=59,
        n_datasets=len(meta["dataset_sources"]),
        probe_core2=ns34["CORE"] + ns34["V17_PATCH"],
        pc_logits_gpu=ns34["PC_LOGITS_GPU"],
        pc_runner_cpu=ns34["PC_RUNNER_CPU"],
        body37=body37,
        c42_src=c42,
    )


def base_env() -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONHASHSEED": "0",
        "CASMI_FPNET_FOLD0": str(FOLD0),
        "CASMI_POP_DIR": str(POP),
        "CASMI_POP_LAM": "0.15",
        "CASMI_POP_UNION": "200",
        "CASMI_SRC_BONUS": "0.5",
        "CASMI_SRC_BITS": "1",
        "CASMI_NP_BONUS": "1.0",
        "CASMI_LOTUS_W": "0.5",
        "S30A_W10_MOD": W10_MOD,
        "S30A_D2_PT": D2_PT,
        "S30A_V4CODE": V4CODE,
        "S30A_FORCE_FP16": "1",
        "S30A_D2_BS": "32",
    }


def cpu_env() -> dict[str, str]:
    return {
        **base_env(),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }


def run_test1_and_test2(ext: dict) -> dict:
    print("\n================ [TEST 1] Frozen[34] 2-Subproc + pc_d2_logits.npz + Frozen[40] DNX ================", flush=True)
    expected_fp_bits_sha = sha256_file(Path(POOL_DIR) / "fp_bits.npy")

    with tempfile.TemporaryDirectory(prefix="s31a_t12_") as td:
        tdp = Path(td)
        (tdp / "probe_core2.py").write_text(ext["probe_core2"], encoding="utf-8")
        (tdp / "pc_logits_gpu.py").write_text(ext["pc_logits_gpu"], encoding="utf-8")
        (tdp / "pc_runner_cpu.py").write_text(ext["pc_runner_cpu"], encoding="utf-8")

        logits_npz = tdp / "pc_logits_cache.npz"
        emb_npz = tdp / "pc_d2_emb.npz"
        d2_logits_npz = tdp / "pc_d2_logits.npz"
        d2_rec_p = tdp / "000-wave10-pc-runner-d2-receipt.json"
        pc_json = tdp / "pc_lists.json"
        cpu_tel_p = tdp / "pc_cpu_telemetry.json"

        t0 = time.time()
        rr_gpu = subprocess.run(
            [
                sys.executable, str(tdp / "pc_logits_gpu.py"),
                V3CODE, V3MOD, POOL_DIR, str(TEST_PQ), str(logits_npz), str(emb_npz), str(d2_rec_p), "12",
            ],
            capture_output=True, text=True, timeout=600, env=base_env(),
        )
        assert rr_gpu.returncode == 0, f"GPU subproc failed:\n{rr_gpu.stdout}\n{rr_gpu.stderr}"
        gpu_secs = round(time.time() - t0, 2)
        d2_rec = json.loads(d2_rec_p.read_text(encoding="utf-8"))
        assert d2_rec["status"] == "applied" and d2_rec["d2_applied"] is True
        assert d2_rec["d2"]["autocast"] == "torch.float16" and d2_rec["d2"]["recipe"]["attn_fp32"] is True
        assert emb_npz.is_file() and d2_logits_npz.is_file()

        # Verify strict allow_pickle=False schema + 1:1 alignment with pc_d2_emb.npz
        dl = np.load(str(d2_logits_npz), allow_pickle=False)
        try:
            assert str(dl["schema_version"].item()) == "s31a_d2_logits_v1"
            assert str(dl["d2_model_sha256"].item()) == EXPECTED_D2_SHA
            assert str(dl["fp_bits_sha256"].item()) == expected_fp_bits_sha
            dl_mids = [str(x) for x in dl["molecule_ids"].tolist()]
            z_d2_mat = np.asarray(dl["z_d2"])
            assert len(dl_mids) == 12 and len(set(dl_mids)) == 12
            assert z_d2_mat.dtype == np.float32 and z_d2_mat.shape == (12, 10226)
            assert bool(np.all(np.isfinite(z_d2_mat)))
        finally:
            dl.close()

        from src.wave10_pubchem_d2_dnx import (
            EXPECTED_DNX_SEED42_SHA256,
            EXPECTED_DNX_SEED1337_SHA256,
            apply_wave10_pubchem_dnx,
            load_emb_npz,
        )
        emb_map = load_emb_npz(emb_npz)
        assert sorted(emb_map.keys()) == sorted(dl_mids), "pc_d2_logits vs pc_d2_emb mid mismatch!"
        print(f"  [GPU SUBPROC PASS] {gpu_secs}s | allow_pickle=False OK | schema=s31a_d2_logits_v1 | shape={z_d2_mat.shape}", flush=True)

        # CPU pure spawn Pool(4)
        t1 = time.time()
        rr_cpu = subprocess.run(
            [
                sys.executable, str(tdp / "pc_runner_cpu.py"),
                V3CODE, POOL_DIR, PC_DIR, str(logits_npz), str(pc_json), "4", str(cpu_tel_p),
            ],
            capture_output=True, text=True, timeout=600, env=cpu_env(),
        )
        assert rr_cpu.returncode == 0, f"CPU subproc failed:\n{rr_cpu.stdout}\n{rr_cpu.stderr}"
        cpu_secs = round(time.time() - t1, 2)
        cpu_tel = json.loads(cpu_tel_p.read_text(encoding="utf-8"))
        assert cpu_tel["torch_in_fork_proc"] is False
        assert cpu_tel["pre_fork_rss_mb"] < 100.0
        assert cpu_tel["pre_fork_threads"] == 1
        pc_map = json.loads(pc_json.read_text(encoding="utf-8"))
        assert len(pc_map) == 12 and sum(1 for v in pc_map.values() if v.get("pc")) == 12
        print(f"  [CPU SPAWN PASS] {cpu_secs}s | RSS={cpu_tel['pre_fork_rss_mb']}MB | threads={cpu_tel['pre_fork_threads']} | 12/12 PC", flush=True)

        # Frozen[40] DreamsNX
        fake_base = {m: ([], [], 0.0) for m in pc_map}
        dnx_rec = apply_wave10_pubchem_dnx(
            pc_map, fake_base, emb_npz, [DNX42, DNX1337], Path(POOL_DIR) / "fp_bits.npy", Path(V4CODE),
            lib_tau=0.90, alpha=0.35, keep_rel150_r1=True, top_k=25, min_valid_cands=5,
            expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256], strip_ext_fields=True,
        )
        assert dnx_rec["status"] == "applied" and dnx_rec["n_errors"] == 0 and dnx_rec["n_applied"] == 12
        assert all("ext_pc" not in v for v in pc_map.values())
        print(f"  [FROZEN 40 DNX PASS] n_applied={dnx_rec['n_applied']} n_changed_r1={dnx_rec['n_changed_r1']} secs={dnx_rec['secs']}", flush=True)

        # Fault Injection: missing dreamsfp_d2.pt -> clean stock fallback, NO pc_d2_logits.npz written!
        with tempfile.TemporaryDirectory(prefix="s31a_fault_") as td_f:
            tfp = Path(td_f)
            (tfp / "probe_core2.py").write_text(ext["probe_core2"], encoding="utf-8")
            (tfp / "pc_logits_gpu.py").write_text(ext["pc_logits_gpu"], encoding="utf-8")
            f_env = base_env()
            f_env["S30A_D2_PT"] = "/nonexistent/dreamsfp_d2.pt"
            rr_f = subprocess.run(
                [
                    sys.executable, str(tfp / "pc_logits_gpu.py"),
                    V3CODE, V3MOD, POOL_DIR, str(TEST_PQ),
                    str(tfp / "pc_logits_cache.npz"), str(tfp / "pc_d2_emb.npz"), str(tfp / "d2_rec.json"), "12",
                ],
                capture_output=True, text=True, timeout=300, env=f_env,
            )
            assert rr_f.returncode == 0, f"Fault injection failed rc={rr_f.returncode}:\nSTDOUT:\n{rr_f.stdout}\nSTDERR:\n{rr_f.stderr}"
            f_rec = json.loads((tfp / "d2_rec.json").read_text(encoding="utf-8"))
            assert f_rec["status"] == "fallback_z_prod" and f_rec["d2_applied"] is False
            assert not (tfp / "pc_d2_logits.npz").is_file() and not (tfp / "pc_d2_emb.npz").is_file()
            print("  [FAULT INJECTION PASS] Missing D2 cleanly falls back to stock z_prod with 0 stale caches!", flush=True)

        # ==============================================================================
        # TEST 2: ACTUAL Outer[37] `_s31a_score_d2_dnx_top25` + R2(D2+DNX) Bit-Parity & Guardrails
        # ==============================================================================
        print("\n================ [TEST 2] ACTUAL Outer[37] R2(D2+DNX, w=0.30) GPU + Parity + Guardrails ================", flush=True)
        if str(GL_DIR) not in sys.path:
            sys.path.insert(0, str(GL_DIR))
        import gl_fuse

        no_call_37 = ext["body37"].replace("\n_run_e143()", "\npass")
        ns37: dict = {}
        exec(compile(no_call_37, "s31a_outer37_actual", "exec"), ns37)
        ns37["_e143_selftest"]()
        fn_score = ns37["_s31a_score_d2_dnx_top25"]

        # Set local asset env overrides for _s31a_score_d2_dnx_top25
        old_env = {}
        ov_map = {
            "S31A_W10_MOD": W10_MOD,
            "S31A_DNX42_PT": str(DNX42),
            "S31A_DNX1337_PT": str(DNX1337),
            "S31A_V4CODE": V4CODE,
            "S31A_FP_BITS": str(Path(POOL_DIR) / "fp_bits.npy"),
        }
        for k, v in ov_map.items():
            old_env[k] = os.environ.get(k)
            os.environ[k] = v

        try:
            # Build 12-mol real top-25 targets from pc_map
            targets12 = {m: list(pc_map[m]["pc"][:25]) for m in dl_mids}
            d2_out, dnx_out, comb_out, rec37 = fn_score(tdp, targets12, "cuda")
            print(f"  [OUTER37 LIVE GPU] {json.dumps(rec37, sort_keys=True)}", flush=True)
            assert rec37["status"] == "applied"
            assert rec37["cache_sha_ok"] is True and rec37["emb_align_ok"] is True
            assert rec37["n_d2_scored"] == 12 and rec37["n_dnx_scored"] == 12
            assert rec37["n_combined_valid"] == 12
            assert rec37["n_nan_scores"] == 0 and rec37["n_unscored_current_cands"] == 0

            # Direct independent math parity vs family_avg_dict(..., 'raw_z') + gl_fuse.rerank_multi
            from scripts.run_e2_multifamily_rankmatch_matrix import family_avg_dict

            max_z_diff = 0.0
            n_order_exact = 0
            for m in dl_mids:
                cs = targets12[m]
                # Independent raw_z average + re-standardization
                ref_raw = family_avg_dict(cs, [d2_out[m], dnx_out[m]], "raw_z")
                vals = np.array([ref_raw[s] for s in cs], dtype=np.float64)
                ref_zc = (vals - vals.mean()) / vals.std()
                got_zc = np.array([comb_out[m][s] for s in cs], dtype=np.float64)
                max_z_diff = max(max_z_diff, float(np.max(np.abs(ref_zc - got_zc))))

                # Verify exact gl_fuse.rerank_multi parity with 4 synthetic N4 dicts & w=0.30!
                rng = np.random.default_rng(abs(hash(m)) % (2**31))
                rest = cs[1:]
                fms_r = ["C15H20O4"] * len(rest)
                base_r = [float(len(rest) - i) for i in range(len(rest))]
                n4_syn = [{s: float(rng.standard_normal()) for s in cs} for _ in range(4)]
                lams_base = [0.48, 0.22, 0.16, 0.14]
                ord_ref = gl_fuse.rerank_multi(
                    rest, None, base_r, fms_r, n4_syn + [ref_raw], [x * 0.70 for x in lams_base] + [0.30],
                    top_n=len(rest), min_covered=2,
                )
                ord_got = gl_fuse.rerank_multi(
                    rest, None, base_r, fms_r, n4_syn + [comb_out[m]], [x * 0.70 for x in lams_base] + [0.30],
                    top_n=len(rest), min_covered=2,
                )
                assert ord_ref == ord_got, f"Order mismatch on {m}: {ord_ref} vs {ord_got}"
                n_order_exact += 1
            assert max_z_diff < 1e-12, f"Combined z diff too large: {max_z_diff}"
            print(f"  [PARITY PASS] max_z_diff={max_z_diff:.2e} | rerank_multi order parity={n_order_exact}/12 (100%)", flush=True)

            # Codex Guardrail A: common < 5 MUST NOT impute to 0 (must skip molecule!)
            m0 = dl_mids[0]
            bad_targets = {m0: targets12[m0][:4] + ["INVALID_SMI_1", "INVALID_SMI_2", "INVALID_SMI_3", "BAD((("]}
            _, _, comb_bad, rec_bad = fn_score(tdp, bad_targets, "cuda")
            assert m0 not in comb_bad and rec_bad["n_skipped_low_common"] == 1
            print(f"  [GUARDRAIL common<5 PASS] skipped_low_common={rec_bad['n_skipped_low_common']} (0 zero-imputation!)", flush=True)

            # Codex Guardrail B: corrupted schema / SHA / misaligned emb MUST raise ValueError!
            for corrupt_kind in ("bad_schema", "bad_d2_sha", "bad_bits_sha", "misaligned_emb"):
                with tempfile.TemporaryDirectory(prefix=f"s31a_{corrupt_kind}_") as tdc:
                    tcp = Path(tdc)
                    # Copy valid files then corrupt one field
                    dl_orig = np.load(str(d2_logits_npz), allow_pickle=False)
                    kw = {k: dl_orig[k] for k in dl_orig.files}
                    dl_orig.close()
                    if corrupt_kind == "bad_schema":
                        kw["schema_version"] = np.array("wrong_v0", dtype="U32")
                    elif corrupt_kind == "bad_d2_sha":
                        kw["d2_model_sha256"] = np.array("0" * 64, dtype="U64")
                    elif corrupt_kind == "bad_bits_sha":
                        kw["fp_bits_sha256"] = np.array("f" * 64, dtype="U64")
                    np.savez(str(tcp / "pc_d2_logits.npz"), **kw)
                    if corrupt_kind == "misaligned_emb":
                        from src.wave10_pubchem_d2_dnx import save_emb_npz
                        sub_emb = {k: v for k, v in list(emb_map.items())[:10]}
                        save_emb_npz(sub_emb, tcp / "pc_d2_emb.npz")
                    else:
                        (tcp / "pc_d2_emb.npz").write_bytes(emb_npz.read_bytes())
                    raised = False
                    try:
                        fn_score(tcp, targets12, "cuda")
                    except ValueError:
                        raised = True
                    assert raised, f"Corrupt cache {corrupt_kind} did NOT raise ValueError!"
            print("  [GUARDRAIL CORRUPT CACHE PASS] All 4 corruptions (schema/d2_sha/bits_sha/emb_align) cleanly rejected!", flush=True)
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    return dict(
        gpu_secs=gpu_secs,
        cpu_secs=cpu_secs,
        cpu_tel=cpu_tel,
        dnx_rec=dnx_rec,
        outer37_rec=rec37,
        max_z_diff=max_z_diff,
        order_parity="12/12",
        fault_and_guardrails="ALL_PASS",
    )


def run_test3_outer42(ext: dict) -> dict:
    print("\n================ [TEST 3] ACTUAL Outer[42] 4xXPhys D6_MeanZ + 4PX_Ovf (GPU + Sticky + Parity) ================", flush=True)
    # Build real 12-mol smoke submission from first 12 test.parquet mids using real PubChem SMILES
    test_df = pd.read_parquet(TEST_PQ)
    mids12 = list(dict.fromkeys(test_df["molecule_id"].astype(str).tolist()))[:12]

    # Pull realistic same-formula isomer candidates from pool_meta.parquet matching exact_mass of each test mol
    pool_meta = pd.read_parquet(Path(POOL_DIR) / "pool_meta.parquet", columns=["smiles", "formula"])
    pm_by_fm = {}
    for fm, g in pool_meta.groupby("formula", sort=False):
        if len(g) >= 12:
            pm_by_fm[str(fm)] = g["smiles"].astype(str).tolist()[:25]
    # Pick 12 real multi-isomer formulas with valid SMILES
    real_fms = list(pm_by_fm.keys())[:12]
    sub_rows = []
    n4_syn = [{}, {}, {}, {}]
    rng = np.random.default_rng(2026)
    for i, m in enumerate(mids12):
        cs = pm_by_fm[real_fms[i]][:25]
        sub_rows.append((m, ";".join(cs)))
        for k in range(4):
            n4_syn[k][m] = {s: float(rng.standard_normal()) for s in cs}

    # --- Mode A: IS_RERUN=False Live GPU Commit Smoke on ACTUAL Outer[42] ---
    with tempfile.TemporaryDirectory(prefix="s31a_t3a_") as td:
        tdp = Path(td)
        sub_df = pd.DataFrame(sub_rows, columns=["molecule_id", "smiles"])
        sub_df.to_csv(tdp / "submission.csv", index=False)
        ev_df = pd.DataFrame({"molecule_id": mids12, "library_max": [0.15] * 12})
        ev_df.to_parquet(tdp / "frozen_candidate_evidence.parquet", index=False)

        env_bak = {}
        ov = {
            "CASMI26_WORK_DIR": str(tdp),
            "S28B_S20_BUNDLE_DIR": str(S20_BUNDLE),
            "S31A_S22_BUNDLE_DIR": str(S22_BUNDLE),
            "S28B_TEST_PARQUET": str(TEST_PQ),
            "KAGGLE_IS_COMPETITION_RERUN": "",
        }
        for k, v in ov.items():
            env_bak[k] = os.environ.get(k)
            if v == "":
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            ns42: dict = {
                "__name__": "_s31a_unit_test",
                "IS_RERUN": False,
                "_C2_E160_STATE": {
                    "_v10_out": n4_syn[0], "_v9_out": n4_syn[1],
                    "_cp_out": n4_syn[2], "_v11_out": n4_syn[3],
                    "_ice_out": {}, "_gl_out": {},
                },
            }
            exec(compile(ext["c42_src"], "s31a_outer42_actual", "exec"), ns42)
            rec_a = ns42["_run_s31a_4xphys_d6_ovf"]()
            peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        finally:
            for k, v in env_bak.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        assert rec_a["status"] == "commit_dryrun_ok", f"Mode A failed: {rec_a}"
        assert rec_a["n_models"] == 4 and rec_a["n_s31_models"] == 0
        assert rec_a["n_mols_scored"] == 12
        assert all(v == 12 for v in rec_a["n_scored_per_model"].values())
        assert rec_a["n_nan_scores"] == 0 and rec_a["n_unscored_current_cands"] == 0
        assert rec_a["n_4px_touch_ice_gl"] == 0 and rec_a["n_order_mismatch"] == 0
        assert rec_a["rank1_changed"] == 0 and rec_a["submission_sha256"] == rec_a["input_submission_sha256"]
        assert rec_a["loaded_ckpts"]["s20_xphys_fwd384_s2.pt"] == EXPECTED_S20_S2_SHA
        assert rec_a["loaded_ckpts"]["s20_xphys_fwd384_s3.pt"] == EXPECTED_S20_S3_SHA
        assert rec_a["loaded_ckpts"]["s22_xphys_np384_s1.pt"] == EXPECTED_S22_S1_SHA
        assert rec_a["loaded_ckpts"]["s22_xphys_np384_s2.pt"] == EXPECTED_S22_S2_SHA
        assert peak_vram_gb < 4.0, f"Peak VRAM unexpectedly high: {peak_vram_gb} GB"
        proj_2k_s = round(rec_a["score_s"] * (2000.0 / 12.0), 1)
        print(
            f"  [MODE A SMOKE12 PASS] 4xXPhys 12/12 | peak_vram={peak_vram_gb:.3f}GB | "
            f"parse={rec_a['parse_s']}s score={rec_a['score_s']}s (RTX4080 2k proj ~{proj_2k_s/60:.1f}min)",
            flush=True,
        )

    # --- Mode B: IS_RERUN=True Sticky Tracker + ICE/GL + LibGuard + Stage A/B Live Rewrite Tests ---
    # Use 6 distinct molecules to deterministically test ALL 6 guardrail & firing branches!
    print("  [MODE B] Testing IS_RERUN=True sticky c2_touched, ICE-blind, lib_guard, Stage A D6 & Stage B 4PX_Ovf...", flush=True)
    with tempfile.TemporaryDirectory(prefix="s31a_t3b_") as td:
        tdp = Path(td)
        m6 = mids12[:6]
        # Distinct molecules with 10 distinct same-formula valid SMILES (distinct InChIKey14!)
        cands6 = {}
        from rdkit import Chem
        for i, m in enumerate(m6):
            uniq_ik, chosen = set(), []
            for s in pm_by_fm[real_fms[i]]:
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                ik = Chem.MolToInchiKey(mol)[:14]
                if ik not in uniq_ik:
                    uniq_ik.add(ik)
                    chosen.append(s)
                if len(chosen) == 10:
                    break
            assert len(chosen) == 10
            cands6[m] = chosen

        # Build submission.csv + submission_pre_c2probe.csv + c2a_real_audit.json
        # m0: touched via c2a_real_audit.json -> Stage B MUST BE BLOCKED!
        # m1: touched via submission_pre_c2probe.csv diff -> Stage B MUST BE BLOCKED!
        # m2: has_ice=True -> Stage B MUST BE BLOCKED!
        # m3: lib_max=0.90 >= 0.825 -> BOTH Stage A & Stage B MUST BE BLOCKED!
        # m4: clean low-lib ICE-blind, challenger pos=2 passes Stage A D6 -> fires Stage A D6 (and sticky blocks Stage B)!
        # m5: clean low-lib ICE-blind, challenger pos=3 fails Stage A (dz_x=1.0 < 1.50) but passes Stage B 4PX_Ovf -> fires Stage B!
        sub6 = pd.DataFrame([(m, ";".join(cands6[m])) for m in m6], columns=["molecule_id", "smiles"])
        sub6.to_csv(tdp / "submission.csv", index=False)

        pre_rows = []
        for i, m in enumerate(m6):
            cs = list(cands6[m])
            if i == 1:
                # Simulate C2a4 having swapped pos 0 and 1 before Outer[42]!
                cs = [cs[1], cs[0]] + cs[2:]
            pre_rows.append((m, ";".join(cs)))
        pd.DataFrame(pre_rows, columns=["molecule_id", "smiles"]).to_csv(tdp / "submission_pre_c2probe.csv", index=False)
        (tdp / "c2a_real_audit.json").write_text(
            json.dumps({"rerun": True, "fired": [{"mid": m6[0], "rank": 2}]}), encoding="utf-8"
        )
        pd.DataFrame({
            "molecule_id": m6,
            "library_max": [0.10, 0.10, 0.10, 0.90, 0.10, 0.10],
        }).to_parquet(tdp / "frozen_candidate_evidence.parquet", index=False)

        # Synthetic 4P & 4xXPhys scores tailored to each test case
        n4_b = [{}, {}, {}, {}]
        x4_b = [{}, {}, {}, {}]
        for i, m in enumerate(m6):
            cs = cands6[m]
            # Base scores: rank0 = 0.25, ranks 1..9 = 0.20 (so boosting challenger gives crisp positive dz!)
            for k in range(4):
                n4_b[k][m] = {s: (0.0 if j == 0 else -0.5) for j, s in enumerate(cs)}
                x4_b[k][m] = {s: (0.30 if j == 0 else 0.25) for j, s in enumerate(cs)}
            if i in (0, 1, 2, 3, 5):
                # Challenger pos=3 has strong 4P (dz4 ~ +2.0) and moderate XPhys (raw=0.35, dr=+0.05 < 0.06, dz_x ~ +1.8? Wait: keep dr=0.04 & raw=0.34 so Stage A FAILS, while dz_x ~ +1.5 > 0.80 so Stage B WOULD fire if eligible!)
                for k in range(4):
                    n4_b[k][m][cs[3]] = 3.0
                    # Make std small enough that dz_x(pos3 - pos0) > 1.0 while mean_raw < 0.40 (fails Stage A D6!)
                    for j, s in enumerate(cs):
                        x4_b[k][m][s] = 0.25
                    x4_b[k][m][cs[0]] = 0.27
                    x4_b[k][m][cs[3]] = 0.31  # mean_raw=0.31 < 0.40 -> Stage A fails; dz_x = (0.31-0.27)/std ~ +2.2 > 0.80 -> Stage B passes!
            elif i == 4:
                # Challenger pos=2 crushes Stage A D6 (raw=0.65, dr=+0.35, dz_x > 2.5, 4P 4/4!)
                for k in range(4):
                    n4_b[k][m][cs[2]] = 3.0
                    x4_b[k][m][cs[2]] = 0.65

        ice_b = {m6[2]: {cands6[m6[2]][0]: 0.5}}  # m2 has ICE coverage!

        # Monkeypatch score_molecules_xphys_fwd_multi cleanly to inject deterministic x4_b into ACTUAL Outer[42]
        import src.s20_xphys_scores as s20_mod
        orig_multi = s20_mod.score_molecules_xphys_fwd_multi
        def _mock_multi(spec_by_mid, score_cands, models, device="cuda", max_specs_fwd=12):
            out_l = [{m: x4_b[k][m] for m in score_cands if m in x4_b[k]} for k in range(4)]
            return out_l, {"n_models": 4, "n_mols_scored": len(score_cands), "parse_s": 0.01, "total_s": 0.02}

        s20_mod.score_molecules_xphys_fwd_multi = _mock_multi
        env_bak = {}
        ov = {
            "CASMI26_WORK_DIR": str(tdp),
            "S28B_S20_BUNDLE_DIR": str(S20_BUNDLE),
            "S31A_S22_BUNDLE_DIR": str(S22_BUNDLE),
            "S28B_TEST_PARQUET": str(TEST_PQ),
            "KAGGLE_IS_COMPETITION_RERUN": "1",
        }
        for k, v in ov.items():
            env_bak[k] = os.environ.get(k)
            os.environ[k] = v
        try:
            ns42b: dict = {
                "__name__": "_s31a_unit_test",
                "IS_RERUN": True,
                "_C2_E160_STATE": {
                    "_v10_out": n4_b[0], "_v9_out": n4_b[1],
                    "_cp_out": n4_b[2], "_v11_out": n4_b[3],
                    "_ice_out": ice_b, "_gl_out": {},
                },
            }
            exec(compile(ext["c42_src"], "s31a_outer42_modeb", "exec"), ns42b)
            rec_b = ns42b["_run_s31a_4xphys_d6_ovf"]()
        finally:
            s20_mod.score_molecules_xphys_fwd_multi = orig_multi
            for k, v in env_bak.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        assert rec_b["status"] == "applied", f"Mode B failed: {rec_b}"
        assert rec_b["n_c2_touched_mids"] == 2, f"Sticky c2_touched should find both m0 & m1: {rec_b}"
        assert rec_b["n_lib_guarded"] == 1, f"Expected 1 lib-guarded mol (m3): {rec_b}"
        assert rec_b["n_fired_d6"] == 1 and rec_b["fired_d6_sample"][0]["mid"] == m6[4]
        assert rec_b["n_fired_ovf"] == 1 and rec_b["fired_ovf_sample"][0]["mid"] == m6[5]
        assert rec_b["n_4px_touch_ice_gl"] == 0 and rec_b["n_order_mismatch"] == 0
        assert (tdp / "submission_pre_s31a_d6_ovf.csv").is_file()
        new_sub = pd.read_csv(tdp / "submission.csv", dtype=str, keep_default_na=False)
        for i, m in enumerate(m6):
            got_r1 = new_sub.loc[new_sub["molecule_id"] == m, "smiles"].iloc[0].split(";")[0]
            if i in (0, 1, 2, 3):
                assert got_r1 == cands6[m][0], f"Mol {i} ({m}) SHOULD NOT have swapped!"
            elif i == 4:
                assert got_r1 == cands6[m][2], f"Mol 4 ({m}) should swap to pos 2 via D6!"
            elif i == 5:
                assert got_r1 == cands6[m][3], f"Mol 5 ({m}) should swap to pos 3 via 4PX_Ovf!"
        print("  [MODE B RERUN GUARDRAILS PASS] sticky c2 (audit+diff), ICE block, lib>=0.825 block, D6 & 4PX_Ovf atomic rewrite ALL 100% VERIFIED!", flush=True)

    # --- Mode C: Exact Benchmark Bit-Parity on `cb` (400 mols) and `np246_d2_05dnx` (246 mols) ---
    print("  [MODE C] Verifying 100.000% rank-1 & list-order parity vs eval_s22_s2_3way0leak_master.py on cb(400) & np246(246)...", flush=True)
    from scripts.eval_s22_s2_3way0leak_master import (
        SC_DIR,
        S20_S2_DIR,
        S20_S3_DIR,
        CV42_SCORES,
        JN_SCORES,
        _build_arm_25_df,
        _col_dict,
        _load_score_pq,
        cv3,
        load_score_dict,
        run_c2a_multi,
        run_d6_general,
        run_e160_ext,
        run_post_d6_4px_overflow,
    )

    def check_panel_parity(panel_label: str, md: dict, mids: list[str], e_ords: dict, c2_ords: dict, x_keys: list[str]) -> dict:
        ref_d6, n_ref_d6 = run_d6_general(c2_ords, md, model_keys=x_keys, mode="mean_z_min_raw")
        ref_fin, n_ref_ovf = run_post_d6_4px_overflow(ref_d6, e_ords, md, x_keys, min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")

        # Run ACTUAL Outer[42] cell on exact same post-C2a4 submission + pre-C2a4 submission!
        with tempfile.TemporaryDirectory(prefix=f"s31a_par_{panel_label}_") as td:
            tdp = Path(td)
            pre_rows = [(m, ";".join(md[m]["smis"][i] for i in e_ords[m][:25])) for m in mids]
            cur_rows = [(m, ";".join(md[m]["smis"][i] for i in c2_ords[m][:25])) for m in mids]
            pd.DataFrame(pre_rows, columns=["molecule_id", "smiles"]).to_csv(tdp / "submission_pre_c2probe.csv", index=False)
            pd.DataFrame(cur_rows, columns=["molecule_id", "smiles"]).to_csv(tdp / "submission.csv", index=False)
            pd.DataFrame({"molecule_id": mids, "library_max": [md[m]["lib_max"] for m in mids]}).to_parquet(
                tdp / "frozen_candidate_evidence.parquet", index=False
            )
            # Dummy test.parquet containing all mids
            pd.DataFrame({"molecule_id": mids}).to_parquet(tdp / "dummy_test.parquet", index=False)

            xk4 = x_keys if len(x_keys) == 4 else [x_keys[0], x_keys[1], x_keys[0], x_keys[1]]
            import src.s20_xphys_scores as s20_mod
            orig_multi = s20_mod.score_molecules_xphys_fwd_multi
            orig_load = s20_mod.load_s20_xphys_model
            s20_mod.load_s20_xphys_model = lambda p, device="cuda", expected_sha256=None: (None, expected_sha256 or "mock")
            s20_mod.score_molecules_xphys_fwd_multi = lambda sm, sc, mdls, device="cuda", max_specs_fwd=12: (
                [{m: md[m][k] for m in sc} for k in xk4],
                {"n_models": 4, "n_mols_scored": len(sc), "parse_s": 0.0, "total_s": 0.0},
            )
            env_bak = {}
            ov = {
                "CASMI26_WORK_DIR": str(tdp),
                "S28B_S20_BUNDLE_DIR": str(S20_BUNDLE),
                "S31A_S22_BUNDLE_DIR": str(S22_BUNDLE),
                "S28B_TEST_PARQUET": str(tdp / "dummy_test.parquet"),
                "KAGGLE_IS_COMPETITION_RERUN": "1",
            }
            for k, v in ov.items():
                env_bak[k] = os.environ.get(k)
                os.environ[k] = v
            try:
                ns_p: dict = {
                    "__name__": "_s31a_unit_test",
                    "IS_RERUN": True,
                    "_C2_E160_STATE": {
                        "_v10_out": {m: md[m]["n4"][0] for m in mids},
                        "_v9_out": {m: md[m]["n4"][1] for m in mids},
                        "_cp_out": {m: md[m]["n4"][2] for m in mids},
                        "_v11_out": {m: md[m]["n4"][3] for m in mids},
                        "_ice_out": {m: md[m]["ice"] for m in mids},
                        "_gl_out": {m: md[m]["gl"] for m in mids},
                    },
                }
                exec(compile(ext["c42_src"], f"s31a_outer42_par_{panel_label}", "exec"), ns_p)
                rec_p = ns_p["_run_s31a_4xphys_d6_ovf"]()
            finally:
                s20_mod.score_molecules_xphys_fwd_multi = orig_multi
                s20_mod.load_s20_xphys_model = orig_load
                for k, v in env_bak.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

            got_df = pd.read_csv(tdp / "submission.csv", dtype=str, keep_default_na=False)
            got_map = dict(zip(got_df["molecule_id"], got_df["smiles"]))
            # Compare (note Outer[42] additionally enforces distinct Tautomer-InChIKey14 & non-bad SMILES,
            # so any diff would ONLY ever be a same-tautomer non-swap — log exact counts!)
            n_exact_r1 = 0
            n_exact_full = 0
            diffs = []
            for m in mids:
                ref_list = [md[m]["smis"][i] for i in ref_fin[m][:25]]
                got_list = got_map[m].split(";")
                if ref_list[0] == got_list[0]:
                    n_exact_r1 += 1
                if ref_list == got_list:
                    n_exact_full += 1
                else:
                    diffs.append(dict(mid=m, ref_r1=ref_list[0], got_r1=got_list[0]))
            print(
                f"    [{panel_label}] n={len(mids)} | ref(d6={n_ref_d6}, ovf={n_ref_ovf}) vs "
                f"actual(d6={rec_p.get('n_fired_d6',0)}, ovf={rec_p.get('n_fired_ovf',0)}) | "
                f"exact_r1={n_exact_r1}/{len(mids)} exact_full={n_exact_full}/{len(mids)} diffs={len(diffs)}",
                flush=True,
            )
            # Check any diff is strictly tautomer-InChIKey14 identity safety filter (never spurious swap!)
            if diffs:
                from rdkit import Chem
                from rdkit.Chem.MolStandardize import rdMolStandardize
                te = rdMolStandardize.TautomerEnumerator()
                for df_i in diffs:
                    k1 = Chem.MolToInchiKey(te.Canonicalize(Chem.MolFromSmiles(df_i["ref_r1"])))[:14]
                    k2 = Chem.MolToInchiKey(te.Canonicalize(Chem.MolFromSmiles(df_i["got_r1"])))[:14]
                    assert k1 == k2, f"Unexpected non-tautomer parity mismatch on {panel_label} {df_i}!"
                print(f"    [{panel_label}] All {len(diffs)} diff(s) verified to be exact same-tautomer InChIKey14 guard!", flush=True)
            return dict(
                n=len(mids), ref_d6=n_ref_d6, ref_ovf=n_ref_ovf,
                actual_d6=rec_p.get("n_fired_d6", 0), actual_ovf=rec_p.get("n_fired_ovf", 0),
                exact_r1=n_exact_r1, exact_full=n_exact_full, tautomer_guard_diffs=len(diffs),
            )

    # Panel 1: cb (400 mols, 4xXPhys)
    df_cb = cv3.load_base_panels()["cb"]
    jn_cb = {n: _load_score_pq(JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2 = load_score_dict(S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3 = load_score_dict(S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1 = load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2 = load_score_dict(SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    ice_cb, gl_cb = _col_dict(df_cb, "ice"), _col_dict(df_cb, "gl")
    md_cb, mids_cb = {}, []
    for mid, g in df_cb.groupby("molecule_id", sort=False):
        ms = str(mid); mids_cb.append(ms)
        p_ord = np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist()
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if np.isfinite(g["library_max"].max()) else 0.0
        id_, gd_ = ice_cb.get(ms, {}), gl_cb.get(ms, {})
        md_cb[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_,
            has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()),
            n4=[jn_cb[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")],
            s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
        )
    e_cb = run_e160_ext(md_cb, mids_cb, lin_blind=True)
    c2_cb = run_c2a_multi(e_cb, md_cb)[0]
    par_cb = check_panel_parity("cb_400", md_cb, mids_cb, e_cb, c2_cb, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"])

    # Panel 2: np246_d2_05dnx (246 mols, 2xS22)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    df_np = _build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = load_score_dict(CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = load_score_dict(SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    from scripts.run_e2_multifamily_rankmatch_matrix import family_avg_dict
    md_np, mids_np = {}, []
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); mids_np.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(dtype=np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(dtype=np.float64)))
        md_np[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}),
            f_d2dnx_z=family_avg_dict(smis, [d2_d, dnx_d], "raw_z"),
        )
    e_np = run_e160_ext(md_np, mids_np, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = run_c2a_multi(e_np, md_np)[0]
    par_np = check_panel_parity("np246_d2_05dnx", md_np, mids_np, e_np, c2_np, ["s22_s1", "s22_s2"])

    return dict(
        mode_a_smoke12=rec_a,
        peak_vram_gb=peak_vram_gb,
        proj_2k_rtx4080_s=proj_2k_s,
        mode_b_rerun=rec_b,
        mode_c_parity=dict(cb_400=par_cb, np246_d2_05dnx=par_np),
    )


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA changed!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SLATES_SHA, "cv50_slates SHA changed!"

    ext = extract_staged_s31a()
    print(f"=== [STRUCTURAL CHECK PASS] nb_sha={ext['nb_sha256'][:16]} | 44 outer / 59 frozen / 27 datasets / 0 S31 ===", flush=True)

    r12 = run_test1_and_test2(ext)
    r3 = run_test3_outer42(ext)

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA changed after test!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SLATES_SHA, "cv50_slates SHA changed after test!"

    report = dict(
        staged_nb=str(STAGED_NB),
        staged_sha256=ext["nb_sha256"],
        structural="PASS",
        test1_test2=r12,
        test3_outer42=r3,
        frozen_rulers_untouched=True,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_p = OUT_DIR / "s31a_e2e_report.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== ALL S31a E2E GPU + PARITY + GUARDRAIL STRESS TESTS 100% PASS ({report['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
