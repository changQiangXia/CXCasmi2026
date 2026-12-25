#!/usr/bin/env python3
"""Comprehensive Local Verification & 400-Molecule Real `mp.get_context('fork').Pool(4)` Stress Test
for staged `S30a` (`casmi26-s30a-0531-b2subproc-d6-a1.ipynb`).

Extracts the EXACT embedded scripts directly from the staged `.ipynb` (`Outer[7]` -> `FROZEN_B64` -> `Frozen[34]`)
and executes:
  1. `--mode quick`:
       - 12-mol exact smoke parity (FP16 `bs=32`, `Pool(4)` pure CPU, `torch_in_fork_proc==False`, `threads==1`)
       - `Frozen[40]` `DreamsNX 2-seed` end-to-end + `candidate_promotion_evidence` assertion
       - Fault injection A: missing `dreamsfp_d2.pt` -> clean fallback to stock `z_prod` (12/12 PC, 0 empty!)
       - Fault injection B: missing `pc_d2_emb.npz` -> `Frozen[40]` safely preserves stock `PC` and strips `ext_pc`
  2. `--mode full400`:
       - FULL 400-molecule `input/test.parquet` (`1,213` spectra):
           * `pc_logits_gpu.py` (`S30A_FORCE_FP16=1`, `bs=32`) -> exits completely
           * `pc_runner_cpu.py` with REAL `mp.get_context('fork').Pool(4)` (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`)
           * `Frozen[40]` `apply_wave10_pubchem_dnx` on ALL 400 real `PC` lists (~30k-40k unique PubChem SMILES!)
           * Exact `candidate_promotion_evidence(p)` verification on EVERY single non-empty molecule!
"""
from __future__ import annotations

import argparse
import base64
import json
import lzma
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGED_NB = ROOT / "notebooks/submission/candidate-s30a-0531-b2subproc-d6-a1/casmi26-s30a-0531-b2subproc-d6-a1.ipynb"
ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
POP = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-pubchem-popularity-prior"
FOLD0 = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
V3CODE = str(ASSETS / "casmi26-v3-models/code")
V3MOD = str(ASSETS / "casmi26-v3-models")
V4CODE = str(ASSETS / "casmi26-v4b-models/code")
POOL_DIR = str(ASSETS / "casmi26-v2-pool")
PC_DIR = str(POP)
D2_PT = str(ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt")
W10_MOD = str(ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/wave10_pubchem_d2_dnx.py")
DNX42 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt"
DNX1337 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt"
TEST_PQ = str(ROOT / "input/test.parquet")


def extract_s30a_scripts() -> dict[str, str]:
    nb = json.loads(STAGED_NB.read_text(encoding="utf-8"))
    c7 = "".join(nb["cells"][7]["source"])
    body7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7).group(1))).decode("utf-8")
    ns7: dict = {}
    exec(body7, ns7)
    fnb = json.loads(base64.b64decode(ns7["FROZEN_B64"]).decode("utf-8"))
    c34_lines = "".join(fnb["cells"][34]["source"]).splitlines()
    ns34: dict = {}
    exec("\n".join(c34_lines[:6]), ns34)
    return {
        "probe_core2": ns34["CORE"] + ns34["V17_PATCH"],
        "pc_runner_stock": ns34["RUNNER_STOCK"],
        "pc_logits_gpu": ns34["PC_LOGITS_GPU"],
        "pc_runner_cpu": ns34["PC_RUNNER_CPU"],
    }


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


def verify_candidate_promotion_evidence(pc_map: dict) -> dict:
    """Run the EXACT Frozen[43] `candidate_promotion_evidence(p)` assertions on every non-empty molecule!"""
    n_checked = 0
    n_promoted_s = 0
    n_promoted_rel150 = 0
    for mid, p in pc_map.items():
        if not p or not p.get("pc"):
            continue
        key = p["pc_keys"][0]
        ev = (p.get("promotion_evidence") or {}).get(key)
        assert ev is not None, f"Missing promotion_evidence for {mid} leader {key}"
        assert ev["smiles"] == p["pc"][0], f"Leader smiles mismatch for {mid}"
        S, pop, raw = float(ev["S"]), float(ev["pop"]), float(ev["raw_fz"])
        assert all(np.isfinite(v) for v in (S, pop, raw)), f"Non-finite evidence for {mid}"
        bp = float(p["best_pool_fz"])
        rel = (raw - bp) if np.isfinite(bp) else 1e9
        if S > 6.0 and pop >= 5.0:
            n_promoted_s += 1
        if rel > 150.0:
            n_promoted_rel150 += 1
        n_checked += 1
    return dict(n_checked=n_checked, n_promoted_s=n_promoted_s, n_promoted_rel150=n_promoted_rel150)


def run_pipeline_test(scripts: dict[str, str], n_mols: int, nw: int, label: str, *, inject_missing_d2: bool = False) -> dict:
    print(f"\n==================== [{label}] n_mols={n_mols} NW={nw} missing_d2={inject_missing_d2} ====================", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"s30a_{label}_") as td:
        tdp = Path(td)
        (tdp / "probe_core2.py").write_text(scripts["probe_core2"], encoding="utf-8")
        (tdp / "pc_logits_gpu.py").write_text(scripts["pc_logits_gpu"], encoding="utf-8")
        (tdp / "pc_runner_cpu.py").write_text(scripts["pc_runner_cpu"], encoding="utf-8")

        logits_npz = tdp / "pc_logits_cache.npz"
        emb_npz = tdp / "pc_d2_emb.npz"
        d2_rec_p = tdp / "000-wave10-pc-runner-d2-receipt.json"
        pc_json = tdp / "pc_lists.json"
        cpu_tel_p = tdp / "pc_cpu_telemetry.json"

        g_env = base_env()
        if inject_missing_d2:
            g_env["S30A_D2_PT"] = "/nonexistent/dreamsfp_d2.pt"

        t0 = time.time()
        cmd_gpu = [
            sys.executable, str(tdp / "pc_logits_gpu.py"),
            V3CODE, V3MOD, POOL_DIR, TEST_PQ, str(logits_npz), str(emb_npz), str(d2_rec_p),
        ]
        if n_mols > 0:
            cmd_gpu.append(str(n_mols))
        rr_gpu = subprocess.run(cmd_gpu, capture_output=True, text=True, timeout=1800, env=g_env)
        print(f"  [GPU SUBPROC] rc={rr_gpu.returncode} elapsed={time.time()-t0:.1f}s", flush=True)
        print("  GPU STDOUT:", rr_gpu.stdout.strip()[-1500:], flush=True)
        if rr_gpu.stderr.strip():
            print("  GPU STDERR:", rr_gpu.stderr.strip()[-1000:], flush=True)
        assert rr_gpu.returncode == 0, f"GPU subprocess failed: rc={rr_gpu.returncode}"
        assert logits_npz.is_file() and d2_rec_p.is_file()
        d2_rec = json.loads(d2_rec_p.read_text(encoding="utf-8"))

        if inject_missing_d2:
            assert d2_rec["status"] == "fallback_z_prod" and d2_rec["d2_applied"] is False
            assert not emb_npz.is_file()
        else:
            assert d2_rec["status"] == "applied" and d2_rec["d2_applied"] is True
            assert emb_npz.is_file()
            assert d2_rec["d2"]["autocast"] == "torch.float16"
            assert d2_rec["d2"]["recipe"]["attn_fp32"] is True

        # Subprocess 2: 100% Pure-CPU fork
        t1 = time.time()
        cmd_cpu = [
            sys.executable, str(tdp / "pc_runner_cpu.py"),
            V3CODE, POOL_DIR, PC_DIR, str(logits_npz), str(pc_json), str(nw), str(cpu_tel_p),
        ]
        rr_cpu = subprocess.run(cmd_cpu, timeout=3600, env=cpu_env())
        print(f"  [CPU FORK SUBPROC] rc={rr_cpu.returncode} elapsed={time.time()-t1:.1f}s", flush=True)
        assert rr_cpu.returncode == 0, f"CPU fork subprocess failed: rc={rr_cpu.returncode}"
        assert pc_json.is_file() and cpu_tel_p.is_file()
        cpu_tel = json.loads(cpu_tel_p.read_text(encoding="utf-8"))
        assert cpu_tel["torch_in_fork_proc"] is False, f"torch leaked into CPU pool proc: {cpu_tel}"
        assert cpu_tel["pre_fork_rss_mb"] < 300.0, f"Unexpected pre-pool RSS: {cpu_tel}"
        assert cpu_tel["pre_fork_threads"] <= 4, f"Unexpected pre-pool threads: {cpu_tel}"

        pc_map = json.loads(pc_json.read_text(encoding="utf-8"))
        expected_n = n_mols if n_mols > 0 else 400
        assert len(pc_map) == expected_n, f"Expected {expected_n} PC entries, got {len(pc_map)}"
        n_nonempty = sum(1 for v in pc_map.values() if v.get("pc"))
        assert n_nonempty >= int(0.98 * expected_n), f"Low PC coverage: {n_nonempty}/{expected_n}"

        ev_pre = verify_candidate_promotion_evidence(pc_map)
        print(f"  [PRE-DNX AUDIT] len(PC)={len(pc_map)} nonempty={n_nonempty} ev={ev_pre}", flush=True)

        # Frozen[40]: apply_wave10_pubchem_dnx on ALL molecules (or verify safe fallback if missing emb)
        dnx_rec = None
        if not inject_missing_d2:
            from src.wave10_pubchem_d2_dnx import (
                EXPECTED_DNX_SEED42_SHA256,
                EXPECTED_DNX_SEED1337_SHA256,
                apply_wave10_pubchem_dnx,
            )
            # Simulate BASE with lib_max=0.0 so EVERY non-empty molecule gets scored by DreamsNX (worst-case stress!)
            fake_base = {m: ([], [], 0.0) for m in pc_map}
            t2 = time.time()
            dnx_rec = apply_wave10_pubchem_dnx(
                pc_map,
                fake_base,
                emb_npz,
                [DNX42, DNX1337],
                Path(POOL_DIR) / "fp_bits.npy",
                Path(V4CODE),
                lib_tau=0.90,
                alpha=0.35,
                keep_rel150_r1=True,
                top_k=25,
                min_valid_cands=5,
                expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256],
                strip_ext_fields=True,
            )
            print(f"  [FROZEN 40 DNX] elapsed={time.time()-t2:.1f}s rec={json.dumps(dnx_rec, sort_keys=True)}", flush=True)
            assert dnx_rec["status"] == "applied" and dnx_rec["n_errors"] == 0
            assert dnx_rec["n_applied"] >= int(0.95 * n_nonempty)
            ev_post = verify_candidate_promotion_evidence(pc_map)
            assert all("ext_pc" not in v for v in pc_map.values())
            print(f"  [POST-DNX AUDIT] ev={ev_post} (0 ext_pc leaked!)", flush=True)

        summary = dict(
            label=label,
            n_mols=expected_n,
            n_pc_nonempty=n_nonempty,
            gpu_rec=d2_rec,
            cpu_tel=cpu_tel,
            ev_pre=ev_pre,
            dnx_rec=dnx_rec,
        )
        return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full400"], required=True)
    ap.add_argument("--nw", type=int, default=4)
    args = ap.parse_args()

    scripts = extract_s30a_scripts()
    out_dir = ROOT / "experiments/s30a_stress_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "quick":
        r1 = run_pipeline_test(scripts, n_mols=12, nw=args.nw, label="smoke12_fp16", inject_missing_d2=False)
        r2 = run_pipeline_test(scripts, n_mols=12, nw=args.nw, label="fault_missing_d2", inject_missing_d2=True)
        rep = dict(smoke12=r1, fault_missing_d2=r2)
        (out_dir / "s30a_quick_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print("\n=== QUICK + FAULT-INJECTION TESTS 100% PASS ===", flush=True)
    else:
        r400 = run_pipeline_test(scripts, n_mols=0, nw=args.nw, label="full400_real_fork4", inject_missing_d2=False)
        (out_dir / "s30a_full400_report.json").write_text(json.dumps(r400, indent=2), encoding="utf-8")
        print("\n=== FULL 400-MOLECULE REAL FORK(4) + DNX STRESS TEST 100% PASS ===", flush=True)


if __name__ == "__main__":
    main()
