#!/usr/bin/env python3
"""Stage `S30a` (`intoxicatinglips/casmi26-s30a-0531-b2subproc-d6-a1`):
Subprocess-Isolated, Zero-CUDA-Before-Fork, Fail-Loudly Fixed `a+b+A1+DNX` on `sanpier 0.531`!

Root-cause fix for overnight `0.510` (`S28a`, `S28ab`, `S29a`, `S29b` all dropping -0.021 and taking ~7h45m):
  - Previously, `Frozen[34]` loaded 486 MB `DreamsFP-D2` (with `_isolated_v4_casmi` + FP16/FP32 SDPA CUDA
    context + 40 live threads + ~2.4–4.5 GB RSS) inside `pc_runner.py` BEFORE `mp.get_context('fork').Pool(4)`.
  - On `IS_RERUN=True`, forking after DreaMS CUDA/thread initialization + bloated heap caused worker OOM/deadlock,
    hanging `Pool.imap_unordered` until `timeout=4*3600`, caught by `except Exception: PC = {}` (silent PubChem loss!).

Architectural Fixes in `S30a` (`Frozen[34]`):
  1. Subprocess 1 (`pc_logits_gpu.py`, timeout=1800s):
       - Runs stock `FPNet (A+B+fold0)` -> frees `bank` + `torch.cuda.empty_cache()`.
       - Runs `DreamsFP-D2` (`batch_size=32`, SHA-256 verified, 0 NaN checked) -> saves atomic `pc_d2_emb.npz`
         + computes norm-matched `z_use = scale * (z_prod + 0.50 * z_d2)`.
       - Any D2 error cleanly falls back to exact `z_prod` (NEVER empty!).
       - Saves compact `pc_logits_cache.npz` (~16 MB for 400 mols) and EXITS COMPLETELY -> 100% destroys CUDA context,
         PyTorch allocator, cuDNN/SDPA threads, and 486 MB D2 RAM BEFORE `fork()`!
  2. Subprocess 2 (`pc_runner_cpu.py`, timeout=2.5h):
       - 100% PURE CPU: ZERO `import torch`, ZERO CUDA, ZERO `_isolated_v4_casmi`, single-thread BLAS env vars.
       - Hard-asserts `'torch' not in sys.modules` right before `mp.get_context('fork').Pool(4)`.
       - Pre-fork footprint: ~150 MB RSS, 1 thread (vs ~2.4+ GB RSS, 40 threads in S28a/S29b!).
       - Writes atomic `pc_lists.json` + `pc_cpu_telemetry.json`.
  3. Anti-Silent-Fallback Guard:
       - If Subprocess 1 or 2 ever fails on `IS_RERUN=True`, falls back to UNTOUCHED stock `pc_runner_stock.py`
         (FPNet only -> 0.531), NEVER empty `PC = {}`!
       - On smoke (`not IS_RERUN`), FAILS LOUDLY unless `len(PC)==12`, `n_pc_nonempty==12`, `d2_applied==True`,
         `n_blended==12`, `torch_in_fork_proc==False`, `fallback_used==False`, and `pc_d2_emb.npz` exists!
       - Writes loud receipt `/kaggle/working/000-s30a-b2subproc-pc-audit.json`.

Components combined on `sanpier 0.531` (exact verified parity with `S28b = 0.531`):
  - `B2` (Subprocess-Isolated `Frozen[34]` `Prod + 0.50 D2` + `Frozen[40]` `DreamsNX 2-seed` VM `alpha=0.35`, `keepRel150`)
  - `D6` (`Outer[42]` `2xS20-Fwd384` UnanR1 Guard4of4 `lib_max < 0.825` — byte-identical to scored `S28b = 0.531`)
  - `A1` (`Outer[37]` strict ICE-blind `LinearRank_PinR1`, `n_linear_touch_ice_gl == 0`, R1 pinned)

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
import re
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.stage_s29_0531_pair1 import patch_outer_cell_37_a1_ice_blind

SRC_0531_NB = ROOT / "notebooks/public_audit_1208/sanpier_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb"
S28B_DIR = ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4"
S28B_NB = S28B_DIR / "casmi26-s28b-0531-s20-g4.ipynb"
S29B_META = ROOT / "notebooks/submission/candidate-s29b-0531-b2dnx-d6-a1/kernel-metadata.json"

DST_DIR = ROOT / "notebooks/submission/candidate-s30a-0531-b2subproc-d6-a1"
DST_NB_NAME = "casmi26-s30a-0531-b2subproc-d6-a1.ipynb"
KERNEL_ID = "intoxicatinglips/casmi26-s30a-0531-b2subproc-d6-a1"
KERNEL_TITLE = "CASMI26 S30a 0531 B2Subproc D6 A1"

EXPECTED_D2_SHA = "262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6"
EXPECTED_DNX42_SHA = "d0bdadc96e89abdf83f3d9ef5e61e550ac76ba9193fdc495c5d83eead444289f"
EXPECTED_DNX1337_SHA = "5e76330ad738f8069899c439ba6d026feab7ebaa117de26961b82a52c4361f8a"
EXPECTED_CV50_SLATES_SHA = "1ed49096d3cdb867cccc7d087777ef6f8575385ae34971288bceacd87b733b86"
CV50_SLATES = ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet"


PC_LOGITS_GPU_SCRIPT = r'''"""S30a Subprocess 1 (GPU-only, exits completely BEFORE any fork()):
Computes stock FPNet (A+B+fold0) logits + norm-matched DreamsFP-D2 blend (w_d2=0.50) + pc_d2_emb.npz.
Writes compact atomic pc_logits_cache.npz and exits cleanly so 100% of CUDA context, PyTorch allocator,
cuDNN/SDPA threads, and DreamsFP-D2 RAM are destroyed by the OS before pc_runner_cpu.py forks.

usage: python pc_logits_gpu.py <v3_code_dir> <v3_models_dir> <pool_dir> <test_parquet> <out_logits_npz> <out_emb_npz> <out_receipt_json> [max_mols]
"""
import gc
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd


def _atomic_savez(out_path: Path, compressed: bool = False, **arrays) -> None:
    tmp_path = out_path.with_name(out_path.name + ".tmp.npz")
    if compressed:
        np.savez_compressed(tmp_path, **arrays)
    else:
        np.savez(tmp_path, **arrays)
    os.replace(tmp_path, out_path)


def _find_asset(env_key: str, glob_pat: str) -> list[str]:
    ov = os.environ.get(env_key, "").strip()
    if ov:
        return [ov] if os.path.exists(ov) else []
    return sorted(glob.glob(glob_pat, recursive=True))


if __name__ == "__main__":
    V3CODE, V3MOD, POOL_DIR, TEST, OUT_LOGITS, OUT_EMB, OUT_REC = sys.argv[1:8]
    MAXM = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    T0 = time.time()

    sys.path.insert(0, V3CODE)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import torch
    import probe_core2 as pc
    from casmi import fpnet, chem

    models = sorted(glob.glob(os.path.join(V3MOD, "fpnet_*.pt")))
    assert len(models) == 2, models
    fold0 = os.environ["CASMI_FPNET_FOLD0"]
    assert os.path.isfile(fold0), fold0
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    bits = np.load(os.path.join(POOL_DIR, "fp_bits.npy"))
    nbits = len(bits)
    assert np.array_equal(bits, np.load(os.path.join(os.path.dirname(fold0), "fp_bits.npy"))), "Fingerprint bit order differs"

    te = pd.read_parquet(TEST)
    te["nm"] = chem.neutral_mass(te.precursor_mz.values.astype(np.float64), te.adduct.values)

    t_fp0 = time.time()
    bank = fpnet.ModelBank(models + [fold0], device=dev)
    assert bank.nbits == nbits, (bank.nbits, nbits)

    z_prod_by_mid, target_by_mid, specs_by_mid = {}, {}, {}
    mids_order = []
    groups = list(te.groupby("molecule_id", sort=False))
    if MAXM:
        groups = groups[:MAXM]
    for mid, sub in groups:
        nms = sub.nm.values[np.isfinite(sub.nm.values)]
        if not len(nms):
            continue
        target = float(np.median(nms))
        spectra = []
        for r in sub.itertuples():
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            spectra.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == "positive" else -1,
                adduct=r.adduct,
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        spectra = spectra[:16]
        try:
            z = pc.molecule_logits(bank, spectra)
        except Exception as e:
            print("ERROR logits", mid, repr(e), flush=True)
            z = None
        if z is None or not np.all(np.isfinite(z)):
            continue
        mid_s = str(mid)
        mids_order.append(mid_s)
        z_prod_by_mid[mid_s] = z.astype(np.float32)
        target_by_mid[mid_s] = target
        specs_by_mid[mid_s] = spectra

    del bank, te
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fpnet_secs = round(time.time() - t_fp0, 2)
    print(f"[S30a GPU] FPNet logits for {len(mids_order)} molecules in {fpnet_secs}s", flush=True)

    # Step 1B: DreamsFP-D2 norm-matched blend + embedding cache (strictly fail-safe -> z_prod, NEVER empty!)
    z_use_by_mid = z_prod_by_mid
    d2_applied = False
    d2_rec = dict(
        mode="s30a_b2subproc_gpu",
        status="init",
        n_mols=len(mids_order),
        fpnet_secs=fpnet_secs,
        d2_applied=False,
    )
    w_d2 = float(os.environ.get("S30A_W_D2", "0.50"))
    d2_bs = int(os.environ.get("S30A_D2_BS", "32"))
    try:
        w10_mods = _find_asset("S30A_W10_MOD", "/kaggle/input/**/wave10_pubchem_d2_dnx.py")
        w10_d2s = _find_asset("S30A_D2_PT", "/kaggle/input/**/dreamsfp_d2.pt")
        w10_v4s = _find_asset("S30A_V4CODE", "/kaggle/input/**/casmi26-v4b-models/code")
        if not (w10_mods and w10_d2s and w10_v4s):
            raise FileNotFoundError(
                f"Missing D2 assets: mod={len(w10_mods)} d2={len(w10_d2s)} v4={len(w10_v4s)}"
            )
        w10_dir = str(Path(w10_mods[0]).parent)
        if w10_dir not in sys.path:
            sys.path.insert(0, w10_dir)
        from wave10_pubchem_d2_dnx import (
            EXPECTED_D2_SHA256,
            blend_pc_runner_logits,
            compute_d2_logits_and_embeddings,
            save_emb_npz,
        )
        # Optional forced-dtype override for local T4 FP16 testing
        dtype_ov = None
        if os.environ.get("S30A_FORCE_FP16", "").strip() in ("1", "true", "True") and dev == "cuda":
            dtype_ov = torch.float16

        z_d2, emb_d2, d2m = compute_d2_logits_and_embeddings(
            specs_by_mid,
            Path(w10_d2s[0]),
            Path(w10_v4s[0]),
            device=dev,
            batch_size=d2_bs,
            expected_sha=EXPECTED_D2_SHA256,
            dtype_override=dtype_ov,
        )
        n_d2_nan = sum(1 for v in z_d2.values() if not np.all(np.isfinite(v)))
        n_emb_nan = sum(1 for v in emb_d2.values() if not np.all(np.isfinite(v)))
        if n_d2_nan > 0 or n_emb_nan > 0:
            raise ValueError(f"Non-finite DreamsFP-D2 outputs: z_nan={n_d2_nan}, emb_nan={n_emb_nan}")

        z_blend, bm = blend_pc_runner_logits(z_prod_by_mid, z_d2, w_d2=w_d2)
        if len(z_blend) != len(z_prod_by_mid) or (abs(w_d2) > 1e-12 and int(bm.get("n_blended", 0)) == 0):
            raise ValueError(f"Invalid D2 blend result: len={len(z_blend)}/{len(z_prod_by_mid)} bm={bm}")
        if any(not np.all(np.isfinite(v)) for v in z_blend.values()):
            raise ValueError("Non-finite blended logits")

        # Save embeddings atomically
        emb_out = Path(OUT_EMB)
        emb_tmp = emb_out.with_name(emb_out.name + ".tmp.npz")
        em = save_emb_npz(emb_d2, emb_tmp)
        os.replace(emb_tmp, emb_out)
        em["path"] = str(emb_out)

        z_use_by_mid = z_blend
        d2_applied = True
        d2_rec.update(status="applied", d2_applied=True, d2=d2m, blend=bm, emb=em, batch_size=d2_bs)
        print("[S30a GPU D2 APPLIED]", json.dumps(d2_rec), flush=True)
    except Exception as exc:
        d2_rec.update(
            status="fallback_z_prod",
            d2_applied=False,
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc()[-1200:],
        )
        z_use_by_mid = z_prod_by_mid
        print("[S30a GPU D2 FALLBACK -> STOCK z_prod]", json.dumps(d2_rec), flush=True)

    # Compute best_pool_fz in GPU subprocess (tiny ~0.2s CPU work) so pc_runner_cpu.py needs ZERO pandas/pyarrow!
    pmass = pd.read_parquet(os.path.join(POOL_DIR, "pool_meta.parquet"), columns=["mass"]).mass.values.astype(np.float64)
    assert np.all(np.diff(pmass) >= 0), "pool not mass-sorted"
    pfp = np.load(os.path.join(POOL_DIR, "pool_fp.npy"), mmap_mode="r")
    best_pool_arr = np.full(len(mids_order), np.nan, dtype=np.float64)
    for idx_m, mid_s in enumerate(mids_order):
        target = float(target_by_mid[mid_s])
        z_cur = z_use_by_mid[mid_s].astype(np.float64)
        tol = target * 10e-6
        a = int(np.searchsorted(pmass, target - tol, "left"))
        b = int(np.searchsorted(pmass, target + tol, "right"))
        if b <= a:
            tol = target * 30e-6
            a = int(np.searchsorted(pmass, target - tol, "left"))
            b = int(np.searchsorted(pmass, target + tol, "right"))
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float64)
            best_pool_arr[idx_m] = float((F @ z_cur).max())
    del pmass, pfp

    # Save compact logits cache atomically for the pure-CPU worker subprocess
    mids_arr = np.array(mids_order, dtype=object)
    targets_arr = np.array([target_by_mid[m] for m in mids_order], dtype=np.float64)
    z_mat = (
        np.stack([z_use_by_mid[m].astype(np.float32) for m in mids_order], axis=0)
        if mids_order
        else np.zeros((0, nbits), dtype=np.float32)
    )
    assert z_mat.shape == (len(mids_order), nbits) and np.all(np.isfinite(z_mat))

    logits_out = Path(OUT_LOGITS)
    _atomic_savez(
        logits_out,
        compressed=False,
        mids=mids_arr,
        targets=targets_arr,
        best_pool_fz=best_pool_arr,
        z_use=z_mat,
        d2_applied=np.array(d2_applied, dtype=bool),
    )
    d2_rec["logits_cache_bytes"] = int(logits_out.stat().st_size)
    d2_rec["total_gpu_secs"] = round(time.time() - T0, 2)
    Path(OUT_REC).write_text(json.dumps(d2_rec, indent=2), encoding="utf-8")
    print(f"[S30a GPU DONE] n={len(mids_order)} d2_applied={d2_applied} bytes={d2_rec['logits_cache_bytes']} secs={d2_rec['total_gpu_secs']}", flush=True)
'''


PC_RUNNER_CPU_SCRIPT = r'''"""S30a Subprocess 2 (100% PURE CPU — ZERO torch, ZERO CUDA, ZERO pandas/pyarrow in parent, clean spawn Pool):
Reads compact pc_logits_cache.npz produced by pc_logits_gpu.py, hard-asserts `'torch' not in sys.modules`,
and runs mp.get_context('spawn').Pool(NW) so NO forked thread/mutex/CUDA/CoW state can EVER be inherited.

usage: python pc_runner_cpu.py <v3_code_dir> <pool_dir> <pubchem_dir> <in_logits_npz> <out_json> <n_workers> [out_telemetry_json]
"""
import gc
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

# Ensure spawned worker processes can import probe_core2 from this script's directory
_SELF_DIR = os.path.dirname(os.path.abspath(__file__))
if _SELF_DIR not in sys.path:
    sys.path.insert(0, _SELF_DIR)


def _current_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return round(float(line.split()[1]) / 1024.0, 1)
    except Exception:
        pass
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _thread_count() -> int:
    try:
        return len(os.listdir("/proc/self/task"))
    except Exception:
        return -1


if __name__ == "__main__":
    V3CODE, POOL_DIR, PC_DIR, IN_LOGITS, OUT, NW = sys.argv[1:7]
    OUT_TEL = sys.argv[7] if len(sys.argv) > 7 else ""
    NW = int(NW)
    T0 = time.time()

    if V3CODE not in sys.path:
        sys.path.insert(0, V3CODE)
    import probe_core2 as pc

    bits = np.load(os.path.join(POOL_DIR, "fp_bits.npy"))
    nbits = len(bits)

    cache = np.load(IN_LOGITS, allow_pickle=True)
    mids = [str(m) for m in cache["mids"].tolist()]
    targets = cache["targets"].astype(np.float64)
    best_pools = cache["best_pool_fz"].astype(np.float64)
    z_mat = cache["z_use"].astype(np.float32)
    d2_applied = bool(cache["d2_applied"].item()) if "d2_applied" in cache else False
    cache.close()
    assert len(mids) == len(targets) == len(best_pools) == len(z_mat)
    assert z_mat.ndim == 2 and (len(mids) == 0 or z_mat.shape[1] == nbits)

    tasks, extra = [], {}
    for i, mid in enumerate(mids):
        target = float(targets[i])
        z = np.ascontiguousarray(z_mat[i], dtype=np.float32)
        extra[mid] = dict(best_pool_fz=float(best_pools[i]), target=target)
        tasks.append((mid, target, z))

    del z_mat, targets, best_pools
    gc.collect()

    # IRON LAW: ZERO torch / ZERO CUDA in worker-pool parent!
    torch_loaded = "torch" in sys.modules
    assert not torch_loaded, "FATAL: torch was imported in pure-CPU worker process pc_runner_cpu.py!"
    pre_pool_rss_mb = _current_rss_mb()
    pre_pool_threads = _thread_count()
    mp_method = os.environ.get("S30A_MP_START", "spawn").strip() or "spawn"
    print(
        f"[S30A_CPU_PRE_POOL] method={mp_method} n_tasks={len(tasks)} d2_applied={d2_applied} "
        f"torch_loaded={torch_loaded} rss_mb={pre_pool_rss_mb} threads={pre_pool_threads} NW={NW}",
        flush=True,
    )

    res = {}
    ctx = mp.get_context(mp_method)
    with ctx.Pool(
        NW,
        initializer=pc.init_worker,
        initargs=(PC_DIR, os.path.join(POOL_DIR, "fp_bits.npy"), os.path.join(POOL_DIR, "pool_meta.parquet"), V3CODE),
    ) as P:
        for k, (mid, smis, fzs, keys, d) in enumerate(P.imap_unordered(pc.probe_one, tasks, chunksize=1)):
            res[mid] = dict(
                pc=smis,
                pc_fz=fzs,
                pc_keys=keys,
                ext_pc=d.get("ext_pc", []),
                ext_pc_fz=d.get("ext_pc_fz", []),
                ext_pc_keys=d.get("ext_pc_keys", []),
                fz_top=d.get("fz_top"),
                S=d.get("S"),
                top_pop=d.get("top_pop", 0.0),
                promotion_evidence=d.get("promotion_evidence", {}),
                **extra[mid],
            )
            if (k + 1) % 25 == 0 or k + 1 == len(tasks):
                print(f"  pubchem {k+1}/{len(tasks)} {time.time()-T0:.0f}s", flush=True)

    out_p = Path(OUT)
    tmp_p = out_p.with_name(out_p.name + ".tmp")
    with tmp_p.open("w", encoding="utf-8") as fh:
        json.dump(res, fh)
    os.replace(tmp_p, out_p)

    tel = dict(
        status="ok",
        mp_method=mp_method,
        n_tasks=len(tasks),
        n_res=len(res),
        n_nonempty=sum(1 for v in res.values() if v.get("pc")),
        d2_applied=d2_applied,
        torch_in_fork_proc=torch_loaded,
        pre_fork_rss_mb=pre_pool_rss_mb,
        pre_fork_threads=pre_pool_threads,
        nw=NW,
        secs=round(time.time() - T0, 2),
    )
    if OUT_TEL:
        Path(OUT_TEL).write_text(json.dumps(tel, indent=2), encoding="utf-8")
    print("[S30A_CPU_DONE]", json.dumps(tel), flush=True)
'''


def patch_outer_cell_7_s30a_b2subproc(c7_orig: str) -> str:
    """Build Outer Cell 7 for S30a from ORIGINAL untouched `sanpier 0.531` Cell 7:
      - Frozen Cell 34: 2-subprocess isolated GPU (`pc_logits_gpu.py`) + Pure-CPU Fork (`pc_runner_cpu.py`)
        + anti-silent-fallback to untouched stock `pc_runner_stock.py` (NEVER `PC = {}`!) + loud audit receipt.
      - Frozen Cell 40: exact verified `S29b` `DreamsNX 2-seed` VM (`alpha=0.35`, `keepRel150`, `lib_tau=0.90`).
      - All other 57 frozen cells: 100.000% BYTE-IDENTICAL to `sanpier 0.531`!
    """
    m_b85 = re.search(r"b85decode\('([^']+)'\)", c7_orig)
    assert m_b85 is not None, "Could not find b85decode in Outer Cell 7!"
    body7 = lzma.decompress(base64.b85decode(m_b85.group(1))).decode("utf-8")
    ns7: dict = {}
    exec(body7, ns7)
    orig_frozen_sha = ns7["FROZEN_SHA256"]
    orig_frozen_b64 = ns7["FROZEN_B64"]
    orig_frozen_bytes = base64.b64decode(orig_frozen_b64)
    assert hashlib.sha256(orig_frozen_bytes).hexdigest() == orig_frozen_sha

    fnb = json.loads(orig_frozen_bytes.decode("utf-8"))
    assert len(fnb["cells"]) == 59, f"Expected 59 frozen cells, got {len(fnb['cells'])}"
    orig_fcells = ["".join(c.get("source", [])) for c in fnb["cells"]]

    # --- 1. Patch Frozen Cell 34 ---
    c34_src = orig_fcells[34]
    c34_lines = c34_src.splitlines()
    ns34: dict = {}
    exec("\n".join(c34_lines[:4]), ns34)
    v17 = ns34["V17_PATCH"]
    core = ns34["CORE"]
    runner_stock = ns34["RUNNER"]

    # (a) V17_PATCH: add exact `zf` in promotion_evidence + Top-100 union (`ext_75`) for DreamsNX
    v17_pe_old = (
        "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]))\n"
        "        if len(out) >= K:\n"
        "            break\n"
        "    diag['n_listed'] = len(out)\n"
        "    diag['promotion_evidence'] = promotion_evidence\n"
    )
    v17_pe_new = (
        "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]), zf=float(zf[j]))\n"
        "        if len(out) >= K:\n"
        "            break\n"
        "    ext_out, ext_s, ext_k = [], [], []\n"
        "    for j in np.argsort(-fz, kind='stable'):\n"
        "        k = key(j)\n"
        "        if k is None or k in seen:\n"
        "            continue\n"
        "        seen.add(k)\n"
        "        if k in _W['pool_keys']:\n"
        "            continue\n"
        "        ext_out.append(smis[idx[j]]); ext_s.append(float(sc[j])); ext_k.append(k)\n"
        "        promotion_evidence[k] = dict(smiles=smis[idx[j]], raw_fz=float(fz[j]),\n"
        "                                     S=float(sc[j]), pop=float(pop[idx[j]]), zf=float(zf[j]))\n"
        "        if len(ext_out) >= 75:\n"
        "            break\n"
        "    diag['ext_pc'] = ext_out\n"
        "    diag['ext_pc_fz'] = ext_s\n"
        "    diag['ext_pc_keys'] = ext_k\n"
        "    diag['n_listed'] = len(out)\n"
        "    diag['promotion_evidence'] = promotion_evidence\n"
    )
    assert v17.count(v17_pe_old) == 1, "Exact v17_pe_old not found in Frozen Cell 34!"
    v17_new = v17.replace(v17_pe_old, v17_pe_new, 1)

    # Validate syntax of every embedded script
    ast.parse(core + v17_new)
    ast.parse(runner_stock)
    ast.parse(PC_LOGITS_GPU_SCRIPT)
    ast.parse(PC_RUNNER_CPU_SCRIPT)

    # Keep lines 0..3 bindings clean + add our 2 isolated subprocess scripts + fail-loudly orchestrator
    c34_new_body = (
        f"V17_PATCH = {v17_new!r}\n"
        f"{c34_lines[1]}\n"
        f"CORE = {core!r}\n"
        f"RUNNER_STOCK = {runner_stock!r}\n"
        f"PC_LOGITS_GPU = {PC_LOGITS_GPU_SCRIPT!r}\n"
        f"PC_RUNNER_CPU = {PC_RUNNER_CPU_SCRIPT!r}\n"
        f"""
open('/kaggle/working/probe_core2.py', 'w').write(CORE + V17_PATCH)
open('/kaggle/working/pc_runner_stock.py', 'w').write(RUNNER_STOCK)
open('/kaggle/working/pc_logits_gpu.py', 'w').write(PC_LOGITS_GPU)
open('/kaggle/working/pc_runner_cpu.py', 'w').write(PC_RUNNER_CPU)
print('S30a v17 patch + 2-subprocess isolated GPU/CPU PubChem runners written:', 'def probe_one' in V17_PATCH, flush=True)

PC = {{}}
_s30_work = Path('/kaggle/working')
_s30_logits_npz = _s30_work / 'pc_logits_cache.npz'
_s30_emb_npz = _s30_work / 'pc_d2_emb.npz'
_s30_d2_rec_p = _s30_work / '000-wave10-pc-runner-d2-receipt.json'
_s30_cpu_tel_p = _s30_work / 'pc_cpu_telemetry.json'
_s30_audit_p = _s30_work / '000-s30a-b2subproc-pc-audit.json'
_s30_pc_json = _s30_work / 'pc_lists.json'
for _p in (_s30_pc_json, _s30_logits_npz, _s30_emb_npz, _s30_d2_rec_p, _s30_cpu_tel_p):
    _p.unlink(missing_ok=True)

_s30_is_rerun = bool(globals().get('IS_RERUN', False))
_s30_audit = dict(
    mode='s30a_b2subproc_zero_cuda_before_fork',
    is_rerun=_s30_is_rerun,
    status='init',
    fallback_used=False,
    d2_applied=False,
    torch_in_fork_proc=None,
)
_s30_base_env = {{**os.environ, 'PYTHONHASHSEED': '0'}}
_s30_cpu_env = {{
    **_s30_base_env,
    'OMP_NUM_THREADS': '1',
    'OPENBLAS_NUM_THREADS': '1',
    'MKL_NUM_THREADS': '1',
    'NUMEXPR_NUM_THREADS': '1',
    'VECLIB_MAXIMUM_THREADS': '1',
    'CUDA_VISIBLE_DEVICES': '',
}}

try:
    _t_g0 = time.time()
    rr_gpu = subprocess.run(
        [sys.executable, '/kaggle/working/pc_logits_gpu.py', V3CODE, V3MOD, POOL_DIR,
         os.path.join(COMP, 'test.parquet'), str(_s30_logits_npz), str(_s30_emb_npz), str(_s30_d2_rec_p)],
        capture_output=True, text=True, timeout=1800, env=_s30_base_env,
    )
    print(rr_gpu.stdout[-3000:], flush=True)
    if rr_gpu.stderr:
        print(rr_gpu.stderr[-2000:], flush=True)
    rr_gpu.check_returncode()
    assert _s30_logits_npz.is_file(), 'pc_logits_cache.npz missing after GPU subprocess!'
    _s30_audit['gpu_secs'] = round(time.time() - _t_g0, 2)

    _t_c0 = time.time()
    rr_cpu = subprocess.run(
        [sys.executable, '/kaggle/working/pc_runner_cpu.py', V3CODE, POOL_DIR, PC_DIR,
         str(_s30_logits_npz), str(_s30_pc_json), '4', str(_s30_cpu_tel_p)],
        capture_output=True, text=True, timeout=int(2.5 * 3600), env=_s30_cpu_env,
    )
    print(rr_cpu.stdout[-3000:], flush=True)
    if rr_cpu.stderr:
        print(rr_cpu.stderr[-2000:], flush=True)
    rr_cpu.check_returncode()
    PC = json.load(open(_s30_pc_json))
    assert len(PC) > 0, 'Empty PC returned from pc_runner_cpu.py!'
    _s30_audit['cpu_fork_secs'] = round(time.time() - _t_c0, 2)

    if _s30_d2_rec_p.is_file():
        _d2r = json.loads(_s30_d2_rec_p.read_text(encoding='utf-8'))
        _s30_audit['d2_applied'] = bool(_d2r.get('d2_applied', False))
        _s30_audit['d2_status'] = _d2r.get('status')
        _s30_audit['d2_sha256'] = (_d2r.get('d2') or {{}}).get('d2_sha256')
        _s30_audit['n_blended'] = int((_d2r.get('blend') or {{}}).get('n_blended', 0))
        _s30_audit['scale'] = (_d2r.get('blend') or {{}}).get('scale')
    if _s30_cpu_tel_p.is_file():
        _ct = json.loads(_s30_cpu_tel_p.read_text(encoding='utf-8'))
        _s30_audit['mp_method'] = _ct.get('mp_method')
        _s30_audit['torch_in_fork_proc'] = _ct.get('torch_in_fork_proc')
        _s30_audit['pre_fork_rss_mb'] = _ct.get('pre_fork_rss_mb')
        _s30_audit['pre_fork_threads'] = _ct.get('pre_fork_threads')
    _s30_audit['status'] = 'ok_2subproc'
except Exception as _s30_e:
    print('[S30A_2SUBPROC_ERROR]', repr(_s30_e), flush=True)
    _s30_audit['primary_error'] = repr(_s30_e)
    if not _s30_is_rerun:
        _s30_audit['status'] = 'failed_commit_loud'
        _s30_audit_p.write_text(json.dumps(_s30_audit, indent=2), encoding='utf-8')
        raise
    # On hidden rerun: NEVER accept silent PC = {{}}! Fall back to untouched stock pc_runner_stock.py (0.531)!
    print('[S30A_FALLBACK_TO_STOCK_PC] launching untouched stock FPNet pc_runner_stock.py!', flush=True)
    _s30_audit['fallback_used'] = True
    _s30_emb_npz.unlink(missing_ok=True)
    try:
        _t_fb0 = time.time()
        rr_fb = subprocess.run(
            [sys.executable, '/kaggle/working/pc_runner_stock.py', V3CODE, V3MOD, POOL_DIR, PC_DIR,
             os.path.join(COMP, 'test.parquet'), str(_s30_pc_json), '4'],
            capture_output=True, text=True, timeout=int(2.5 * 3600), env=_s30_base_env,
        )
        print(rr_fb.stdout[-3000:], flush=True)
        if rr_fb.stderr:
            print(rr_fb.stderr[-2000:], flush=True)
        rr_fb.check_returncode()
        PC = json.load(open(_s30_pc_json))
        _s30_audit['fallback_secs'] = round(time.time() - _t_fb0, 2)
        _s30_audit['status'] = 'ok_stock_fallback' if len(PC) > 0 else 'failed_empty_after_fallback'
    except Exception as _fb_e:
        print('PUBCHEM STOCK FALLBACK ALSO FAILED -> base lists only:', repr(_fb_e), flush=True)
        _s30_audit['fallback_error'] = repr(_fb_e)
        _s30_audit['status'] = 'failed_both'

_s30_audit['n_pc_lists'] = len(PC)
_s30_audit['n_pc_nonempty'] = sum(1 for _v in PC.values() if isinstance(_v, dict) and bool(_v.get('pc')))
_s30_audit['emb_npz_exists'] = _s30_emb_npz.is_file()
_s30_audit_p.write_text(json.dumps(_s30_audit, indent=2, sort_keys=True), encoding='utf-8')
print('[B2_PC_AUDIT]', json.dumps(_s30_audit, sort_keys=True), flush=True)
print('pubchem lists', len(PC), f'{{time.time()-T0:.0f}}s', flush=True)

if not _s30_is_rerun:
    assert _s30_audit['status'] == 'ok_2subproc', f'S30a commit smoke failed: {{_s30_audit}}'
    assert _s30_audit['fallback_used'] is False, f'Fallback used in commit smoke: {{_s30_audit}}'
    assert _s30_audit['d2_applied'] is True, f'D2 not applied in commit smoke: {{_s30_audit}}'
    assert _s30_audit['d2_sha256'] == '{EXPECTED_D2_SHA}', f'D2 SHA mismatch: {{_s30_audit}}'
    assert _s30_audit['torch_in_fork_proc'] is False, f'torch leaked into fork proc: {{_s30_audit}}'
    assert _s30_audit['n_pc_lists'] == 12 and _s30_audit['n_pc_nonempty'] == 12, f'Expected 12/12 PC lists: {{_s30_audit}}'
    assert _s30_audit['n_blended'] == 12, f'Expected 12 blended mols: {{_s30_audit}}'
    assert _s30_audit['emb_npz_exists'] is True, f'pc_d2_emb.npz missing: {{_s30_audit}}'
    print('[S30A B2SUBPROC COMMIT VERIFY PASS]', json.dumps(_s30_audit, sort_keys=True), flush=True)
"""
    )
    ast.parse(c34_new_body)
    fnb["cells"][34]["source"] = [l + "\n" for l in c34_new_body.splitlines()]

    # --- 2. Patch Frozen Cell 40 (Exact S29b DreamsNX 2-seed VM hook, fail-closed) ---
    c40_orig = orig_fcells[40]
    c40_hook = f"""
# S30a Socket 1 (Wave-10 B2): Pre-Merge PubChem Top-100 DreamsNX Stage-1 2-Seed Variance-Matched Rerank
# Runs AFTER Frozen Cell 39 (BASE computed -> skips Class-1 lib_max >= LIB_TAU) and BEFORE Frozen Cell 41 (ICE + GL).
# Consumes cached /kaggle/working/pc_d2_emb.npz written by pc_logits_gpu.py (0 extra DreaMS passes, <5s on T4!).
import glob as _w10_glob
import json as _w10_json
import sys as _w10_sys
import traceback as _w10_tb
from pathlib import Path as _w10_Path

_w10_work = _w10_Path('/kaggle/working')
_w10_receipt_paths = [_w10_work / '000-wave10-pubchem-receipt.json', _w10_Path('000-wave10-pubchem-receipt.json')]
_w10_is_rerun = bool(globals().get('IS_RERUN', False))
try:
    _w10_mod_hits = sorted(_w10_glob.glob('/kaggle/input/**/wave10_pubchem_d2_dnx.py', recursive=True))
    _w10_42_hits = sorted(_w10_glob.glob('/kaggle/input/**/dreamsnx_s1_15k_seed42.pt', recursive=True))
    _w10_1337_hits = sorted(_w10_glob.glob('/kaggle/input/**/dreamsnx_s1_15k_seed1337.pt', recursive=True))
    _w10_v4_hits = sorted(_w10_glob.glob('/kaggle/input/**/casmi26-v4b-models/code', recursive=True))
    _w10_bits_hits = sorted(_w10_glob.glob('/kaggle/input/**/casmi26-v2-pool/fp_bits.npy', recursive=True))
    _w10_emb_npz = _w10_work / 'pc_d2_emb.npz'
    if not (_w10_mod_hits and _w10_42_hits and _w10_1337_hits and _w10_v4_hits and _w10_bits_hits and _w10_emb_npz.is_file()):
        raise FileNotFoundError(
            f'Missing Wave-10 assets: mod={{len(_w10_mod_hits)}} s42={{len(_w10_42_hits)}} s1337={{len(_w10_1337_hits)}} '
            f'v4={{len(_w10_v4_hits)}} bits={{len(_w10_bits_hits)}} emb={{_w10_emb_npz.is_file()}}'
        )
    _w10_code_dir = str(_w10_Path(_w10_mod_hits[0]).parent)
    if _w10_code_dir not in _w10_sys.path:
        _w10_sys.path.insert(0, _w10_code_dir)

    from wave10_pubchem_d2_dnx import (
        EXPECTED_DNX_SEED42_SHA256,
        EXPECTED_DNX_SEED1337_SHA256,
        apply_wave10_pubchem_dnx,
    )

    _w10_eff_lib_tau = float(globals().get('LIB_TAU', 0.90)) if _w10_is_rerun else 1e9
    _w10_receipt = apply_wave10_pubchem_dnx(
        PC,
        BASE,
        _w10_emb_npz,
        [_w10_Path(_w10_42_hits[0]), _w10_Path(_w10_1337_hits[0])],
        _w10_Path(_w10_bits_hits[0]),
        _w10_Path(_w10_v4_hits[0]),
        lib_tau=_w10_eff_lib_tau,
        alpha=0.35,
        keep_rel150_r1=True,
        top_k=25,
        min_valid_cands=5,
        expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256],
        nb_t0=globals().get('T0'),
        strip_ext_fields=True,
    )
    _w10_pc_tmp = _w10_work / 'pc_lists.wave10.tmp.json'
    _w10_pc_tmp.write_text(_w10_json.dumps(PC), encoding='utf-8')
    _w10_pc_tmp.replace(_w10_work / 'pc_lists.json')

    _w10_txt = _w10_json.dumps(_w10_receipt, indent=2, sort_keys=True)
    for _rp in _w10_receipt_paths:
        _rp.write_text(_w10_txt, encoding='utf-8')
    print('[Wave-10 S30a PubChem-Top100-DreamsNX]', _w10_json.dumps(_w10_receipt), flush=True)

    if not _w10_is_rerun:
        assert _w10_receipt.get('status') == 'applied', f'Unexpected Wave-10 status: {{_w10_receipt}}'
        assert int(_w10_receipt.get('n_errors', -1)) == 0, f'Wave-10 errors: {{_w10_receipt}}'
        assert _w10_receipt.get('dnx_sha256s') == ['{EXPECTED_DNX42_SHA}', '{EXPECTED_DNX1337_SHA}']
        assert int(_w10_receipt.get('n_applied', 0)) == 12, f'Expected 12 applied in smoke: {{_w10_receipt}}'
except Exception as _w10_exc:
    for _p in (PC.values() if isinstance(globals().get('PC'), dict) else ()):
        if isinstance(_p, dict):
            for _ek in ('ext_pc', 'ext_pc_fz', 'ext_pc_keys'):
                _p.pop(_ek, None)
    _w10_err = {{
        'status': 'preserved_original_pc_after_error',
        'mode': 'wave10_pubchem_dnx_vm',
        'error': f'{{type(_w10_exc).__name__}}: {{_w10_exc}}',
        'traceback': _w10_tb.format_exc()[-2000:],
    }}
    _w10_txt = _w10_json.dumps(_w10_err, indent=2, sort_keys=True)
    for _rp in _w10_receipt_paths:
        _rp.write_text(_w10_txt, encoding='utf-8')
    print('[Wave-10 S30a ERROR]', _w10_json.dumps(_w10_err), flush=True)
    if not _w10_is_rerun:
        raise
"""
    c40_new = c40_orig.rstrip() + "\n" + c40_hook.lstrip()
    ast.parse(c40_new)
    fnb["cells"][40]["source"] = [l + "\n" for l in c40_new.splitlines()]

    # Verify ALL other 57 frozen cells are 100.000% BIT-EXACT UNTOUCHED!
    for idx in range(59):
        if idx in (34, 40):
            continue
        assert "".join(fnb["cells"][idx].get("source", [])) == orig_fcells[idx], f"Frozen cell {idx} mutated!"

    # Re-pack Outer Cell 7 with exact SHA-256 pinning
    new_frozen_bytes = json.dumps(fnb, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    new_frozen_sha = hashlib.sha256(new_frozen_bytes).hexdigest()
    new_frozen_b64 = base64.b64encode(new_frozen_bytes).decode("ascii")

    old_sha_line = f"FROZEN_SHA256 = '{orig_frozen_sha}'"
    old_b64_line = f"FROZEN_B64 = '{orig_frozen_b64}'"
    assert body7.count(old_sha_line) == 1
    assert body7.count(old_b64_line) == 1
    body7_new = body7.replace(old_sha_line, f"FROZEN_SHA256 = '{new_frozen_sha}'", 1)
    body7_new = body7_new.replace(old_b64_line, f"FROZEN_B64 = '{new_frozen_b64}'", 1)
    ast.parse(body7_new)

    b7_bytes = body7_new.encode("utf-8")
    b7_sha = hashlib.sha256(b7_bytes).hexdigest()
    b7_b85 = base64.b85encode(lzma.compress(b7_bytes)).decode("ascii")

    c7_new = (
        "# Upstream V66AG code cell 5 (S30a: 2-subprocess isolated GPU/CPU pc_runner D2 + Frozen Cell 40 DreamsNX), stored losslessly.\n"
        "import base64 as _v66ag_b64, lzma as _v66ag_lz, hashlib as _v66ag_hash\n"
        f"_v66ag_body = _v66ag_lz.decompress(_v66ag_b64.b85decode('{b7_b85}'))\n"
        f"assert _v66ag_hash.sha256(_v66ag_body).hexdigest() == '{b7_sha}'\n"
        "exec(compile(_v66ag_body, 'v66ag_source_cell_5_s30a_b2subproc', 'exec'), globals())\n"
    )
    # Full round-trip execution verification of Outer Cell 7!
    vns: dict = {}
    exec(compile(c7_new, "verify_c7_s30a", "exec"), vns)
    assert vns["FROZEN_SHA256"] == new_frozen_sha
    vbytes = base64.b64decode(vns["FROZEN_B64"])
    assert hashlib.sha256(vbytes).hexdigest() == new_frozen_sha
    vnb = json.loads(vbytes.decode("utf-8"))
    assert len(vnb["cells"]) == 59
    for idx in (34, 40):
        compile("".join(vnb["cells"][idx]["source"]), f"frozen_cell_{idx}_s30a", "exec")
    return c7_new


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SLATES_SHA, "cv50_slates SHA mismatch!"

    # Load healthy S28b (0.531, 44 cells) as base and verify Cell 7 is byte-identical to sanpier 0.531!
    nb_0531 = json.loads(SRC_0531_NB.read_text(encoding="utf-8"))
    nb_s28b = json.loads(S28B_NB.read_text(encoding="utf-8"))
    meta_s29b = json.loads(S29B_META.read_text(encoding="utf-8"))

    orig_s28b_cells = ["".join(c.get("source", [])) for c in nb_s28b["cells"]]
    assert len(orig_s28b_cells) == 44, f"Expected 44 outer cells in S28b, got {len(orig_s28b_cells)}"
    assert orig_s28b_cells[7] == "".join(nb_0531["cells"][7].get("source", [])), "S28b Outer[7] differs from sanpier 0.531!"
    assert orig_s28b_cells[37] == "".join(nb_0531["cells"][37].get("source", [])), "S28b Outer[37] differs from sanpier 0.531!"
    assert "s28b_d6_2xs20_guard4of4" in orig_s28b_cells[42], "Missing verified D6 cell in S28b Outer[42]!"

    # 1. Patch Outer Cell 7 -> S30a 2-subprocess isolated B2 (D2 + Frozen[40] DreamsNX)
    c7_s30a = patch_outer_cell_7_s30a_b2subproc(orig_s28b_cells[7])
    # 2. Patch Outer Cell 37 -> S29 verified strict ICE-blind A1 (LinearRank_PinR1)
    c37_a1, _ = patch_outer_cell_37_a1_ice_blind(orig_s28b_cells[37])

    nb_s28b["cells"][7]["source"] = [l + "\n" for l in c7_s30a.splitlines()]
    nb_s28b["cells"][37]["source"] = [l + "\n" for l in c37_a1.splitlines()]

    # Verify ALL other 42 outer cells (including verified Outer[42] D6!) are 100.000% BYTE-IDENTICAL to S28b (0.531)!
    for idx in range(44):
        if idx in (7, 37):
            continue
        assert "".join(nb_s28b["cells"][idx].get("source", [])) == orig_s28b_cells[idx], f"Outer cell {idx} mutated!"

    # Clear outputs for clean Kaggle commit
    for cell in nb_s28b["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst_nb = DST_DIR / DST_NB_NAME
    dst_nb.write_text(json.dumps(nb_s28b, indent=1), encoding="utf-8")

    # Exact 26 dataset sources from S29b, clean new slug
    out_meta = dict(meta_s29b)
    out_meta["id"] = KERNEL_ID
    out_meta["title"] = KERNEL_TITLE
    out_meta["code_file"] = DST_NB_NAME
    out_meta["is_private"] = True
    out_meta["enable_gpu"] = True
    out_meta["enable_tpu"] = False
    out_meta["enable_internet"] = False
    assert len(out_meta["dataset_sources"]) == 26
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")

    rec = dict(
        kernel_id=KERNEL_ID,
        title=KERNEL_TITLE,
        base="S28b (scored 0.531: sanpier 0.531 + D6)",
        architecture="S30a = 2-subprocess isolated B2(D2+DNX) + D6 + strict ICE-blind A1",
        patched_outer_cells=[7, 37],
        patched_frozen_cells=[34, 40],
        n_outer_cells=len(nb_s28b["cells"]),
        n_datasets=len(out_meta["dataset_sources"]),
        staged_nb=str(dst_nb),
        staged_sha256=sha256_file(dst_nb),
    )
    (DST_DIR / "stage_manifest.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SLATES_SHA
    print("=== S30a STAGED OK ===", json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
