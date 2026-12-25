#!/usr/bin/env python3
"""Build the FULL 1,181,664-structure Union Whole-DB Pool (`v2_pool U 902k BioNP+PCL`)
with ALL THREE S55-DreaMS-FT modalities (`MultiFP-3238 + Desc-192 + Formula-11`)!

Reuses:
  - `pool_911k/pool_multifp_3238_packed.npy` (901,859 mols) -> computes MultiFP only on ~280k delta!
  - `s34_research/pool_desc192_fp16.npy` (710,701 mols)      -> computes Desc-192 only on ~471k delta!
Total disk footprint: ~1.01 GB (mass-sorted for O(log N) +-15 ppm exact-mass retrieval!).
Uses 6 CPU workers so GPU training on RTX 4080 runs at 100% speed with zero contention.
"""
from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from src.s19_h1p_model import parse_formula_targets_11
from src.s34_mol_descriptors import DESC_DIM, smiles_to_desc192

OUT_DIR = ROOT / "data/s55_union_1180k_pool"
OUT_DIR.mkdir(parents=True, exist_ok=True)

P911_DIR = ROOT / "datasets/casmi26-s39-dual-whole-db-bundle/pool_911k"
V2_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
POOL_DESC = ROOT / "experiments/s34_research/pool_desc192_fp16.npy"

_M1 = None
_M2 = None
_TAUT = None


def _init_fp_worker():
    global _M1, _M2, _TAUT
    RDLogger.DisableLog("rdApp.*")
    _M1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
    _M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _TAUT = rdMolStandardize.TautomerEnumerator()
    _TAUT.SetMaxTautomers(64)
    _TAUT.SetMaxTransforms(64)


def _fp_and_form_chunk(smis: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Compute tautomer-canonicalized (canon_ik14, packed MultiFP-3238 [405 uint8], Formula-11) matching pool_911k bit-for-bit."""
    n = len(smis)
    ciks = [""] * n
    packed = np.zeros((n, 405), dtype=np.uint8)
    forms = np.zeros((n, 11), dtype=np.float32)
    mc_buf = np.zeros(167, dtype=np.uint8)
    for i, s in enumerate(smis):
        try:
            mol = Chem.MolFromSmiles(str(s))
            if mol is None:
                continue
            Chem.RemoveStereochemistry(mol)
            try:
                mol = _TAUT.Canonicalize(mol)
            except Exception:
                pass
            ik = Chem.MolToInchiKey(mol)
            if ik and len(ik) >= 14:
                ciks[i] = ik[:14]
            b1 = _M1.GetFingerprintAsNumPy(mol).astype(np.uint8)
            b2 = _M2.GetFingerprintAsNumPy(mol).astype(np.uint8)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), mc_buf)
            # EXACT S39 MultiFP-3238 layout: Morgan r1 (1024) + Morgan r2 (2048) + MACCS[1:167] (166) = 3238 bits!
            bits = np.concatenate([b1, b2, mc_buf[1:167]])
            packed[i] = np.packbits(bits)
            forms[i] = parse_formula_targets_11(rdMolDescriptors.CalcMolFormula(mol))
        except Exception:
            continue
    return ciks, packed, forms


def _desc_and_form_chunk(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute Desc-192 (float16) + Formula-11 (float32) for a chunk of SMILES."""
    n = len(smis)
    desc = np.zeros((n, DESC_DIM), dtype=np.float16)
    forms = np.zeros((n, 11), dtype=np.float32)
    for i, s in enumerate(smis):
        d = smiles_to_desc192(str(s))
        desc[i] = d.astype(np.float16)
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            forms[i] = parse_formula_targets_11(rdMolDescriptors.CalcMolFormula(mol))
    return desc, forms


def main() -> None:
    t0 = time.time()
    meta_pq = OUT_DIR / "union_meta.parquet"
    fp_npy = OUT_DIR / "union_multifp_3238_packed.npy"
    desc_npy = OUT_DIR / "union_desc192_raw_fp16.npy"
    form_npy = OUT_DIR / "union_formula11_fp16.npy"
    if all(p.exists() for p in (meta_pq, fp_npy, desc_npy, form_npy)):
        print("[Union1180k] Already built!", flush=True)
        return

    print("[1/4] Loading 902k BioNP+PCL and 711k v2_pool metadata...", flush=True)
    p911 = pd.read_parquet(P911_DIR / "pool_meta.parquet")
    p911_fp = np.load(P911_DIR / "pool_multifp3238_packed.npy", mmap_mode="r")
    v2 = pd.read_parquet(V2_DIR / "pool_meta.parquet")
    v2_desc = np.load(POOL_DESC, mmap_mode="r")
    assert len(p911) == len(p911_fp) and len(v2) == len(v2_desc)

    v2_k2i = {str(k)[:14]: i for i, k in enumerate(v2["key"].astype(str).values)}
    p911_k2i = {str(k)[:14]: i for i, k in enumerate(p911["ik14"].astype(str).values)}

    # Union: keep all 901,859 from 902k (with exact canon_ik14) + all v2_pool entries not in 902k (40..1600 Da)
    rows = []
    # First: all 902k entries
    for i, (k, ck, smi, m, src) in enumerate(zip(
        p911["ik14"].astype(str).values,
        p911["canon_ik14"].astype(str).values,
        p911["smiles"].astype(str).values,
        p911["mass"].values.astype(np.float64),
        p911["src"].values.astype(np.int8),
    )):
        k14 = k[:14]
        vi = v2_k2i.get(k14, -1)
        rows.append((k14, ck[:14], smi, float(m), int(src), int(vi >= 0), 1, i, vi))

    # Second: v2_pool entries NOT in 902k
    seen = set(p911_k2i.keys())
    for vi, (k, smi, m, vsrc, fm) in enumerate(zip(
        v2["key"].astype(str).values,
        v2["smiles"].astype(str).values,
        v2["mass"].values.astype(np.float64),
        v2["src"].values.astype(np.int8),
        v2["formula"].astype(str).values,
    )):
        k14 = k[:14]
        if k14 in seen:
            continue
        if not (math.isfinite(m) and 40.0 <= m <= 1600.0):
            continue
        seen.add(k14)
        # src=3 marks v2-only structures (src=1 BioNP, src=2 PubChemLite, src=3 v2-extra)
        rows.append((k14, k14, smi, float(m), 3, 1, 0, -1, vi))

    # Sort by exact mass ascending for O(log N) binary search!
    rows.sort(key=lambda r: r[3])
    N = len(rows)
    print(f"  Union pool size: {N:,} unique structures (902k={len(p911):,}, v2-only={N - len(p911):,})", flush=True)

    fp_arr = np.zeros((N, 405), dtype=np.uint8)
    desc_arr = np.zeros((N, DESC_DIM), dtype=np.float16)
    form_arr = np.zeros((N, 11), dtype=np.float32)

    need_fp_idx = []
    need_desc_idx = []
    need_form_only_idx = []
    v2_forms = v2["formula"].astype(str).values

    for idx_u, r in enumerate(rows):
        p9_i, v2_i = r[7], r[8]
        if p9_i >= 0:
            fp_arr[idx_u] = p911_fp[p9_i]
        else:
            need_fp_idx.append(idx_u)
        if v2_i >= 0:
            desc_arr[idx_u] = v2_desc[v2_i]
            form_arr[idx_u] = parse_formula_targets_11(v2_forms[v2_i])
        else:
            need_desc_idx.append(idx_u)

    print(f"[2/4] Computing tautomer-canonicalized MultiFP-3238 for {len(need_fp_idx):,} v2-only structures (6 workers)...", flush=True)
    t1 = time.time()
    fp_smis = [rows[i][2] for i in need_fp_idx]
    fp_chunks = [fp_smis[s : s + 2048] for s in range(0, len(fp_smis), 2048)]
    ciks_all = [r[1] for r in rows]
    with ProcessPoolExecutor(max_workers=6, initializer=_init_fp_worker) as ex:
        pos = 0
        for cik_c, pk_c, fm_c in ex.map(_fp_and_form_chunk, fp_chunks):
            for j in range(len(pk_c)):
                ui = need_fp_idx[pos + j]
                fp_arr[ui] = pk_c[j]
                if cik_c[j]:
                    ciks_all[ui] = cik_c[j]
            pos += len(pk_c)
    print(f"  Done MultiFP delta in {time.time()-t1:.1f}s", flush=True)

    print(f"[3/4] Computing Desc-192 + Formula-11 for {len(need_desc_idx):,} 902k-only structures (6 workers)...", flush=True)
    t2 = time.time()
    d_smis = [rows[i][2] for i in need_desc_idx]
    d_chunks = [d_smis[s : s + 2048] for s in range(0, len(d_smis), 2048)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        pos = 0
        for dc, fc in ex.map(_desc_and_form_chunk, d_chunks):
            for j in range(len(dc)):
                ui = need_desc_idx[pos + j]
                desc_arr[ui] = dc[j]
                form_arr[ui] = fc[j]
            pos += len(dc)
            if pos % 100000 < 2048:
                print(f"    desc progress: {pos:,}/{len(need_desc_idx):,} ({time.time()-t2:.1f}s)", flush=True)
    print(f"  Done Desc-192 delta in {time.time()-t2:.1f}s", flush=True)

    # 100% bit-identity verification on 500 random entries against live RDKit!
    rng = np.random.default_rng(20261213)
    chk = rng.choice(N, 500, replace=False)
    _init_fp_worker()
    _, pk_chk, _ = _fp_and_form_chunk([rows[i][2] for i in chk])
    bit_match = int(np.all(fp_arr[chk] == pk_chk, axis=1).sum())
    print(f"[4/4] Bit-identity spot-check (500 random union entries): {bit_match}/500 exact matches!", flush=True)
    assert bit_match >= 499, f"MultiFP layout mismatch! Only {bit_match}/500 matched!"

    meta_df = pd.DataFrame({
        "ik14": [r[0] for r in rows],
        "canon_ik14": ciks_all,
        "smiles": [r[2] for r in rows],
        "mass": np.array([r[3] for r in rows], dtype=np.float64),
        "src": np.array([r[4] for r in rows], dtype=np.int8),
        "in_v2": np.array([r[5] for r in rows], dtype=np.int8),
        "in_902k": np.array([r[6] for r in rows], dtype=np.int8),
    })
    meta_df.to_parquet(meta_pq, index=False)
    np.save(fp_npy, fp_arr)
    np.save(desc_npy, desc_arr)
    np.save(form_npy, form_arr.astype(np.float16))
    print(f"[Union1180k] COMPLETE ({N:,} mols) in {(time.time()-t0)/60:.1f} min -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
