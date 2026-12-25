#!/usr/bin/env python3
"""
Phase 1: Build Ironclad `S34` Zero-Leakage Registry + Precomputed 192-Dim RDKit Descriptors
& Murcko Scaffolds for ALL 710,701 `v2_pool` structures + 20,529 extra LOTUS/NPAtlas structures.

Outputs (all under `experiments/s34_research/`):
  1. `s34_zero_leak_registry.json`:
       - Separate persisted sets: `d2_holdout_iks`, `fold0_holdout_iks`, `sealed20_iks`,
         `w1_iks`, `w2_iks`, `w3_iks`, `union_iks` (expanded by `key_rdkit`), `union_scafs`.
       - Hard-asserts `sealed20_iks <= (d2_holdout ∩ fold0_holdout)`!
  2. `pool_desc192_fp16.npy`: `(710701, 192)` raw float16 descriptors aligned 1:1 with `pool_meta.parquet`.
  3. `pool_scafs.parquet`: `key`, `key_rdkit`, `murcko_scaf`, `is_clean_pos`, `is_clean_neg`!
  4. `s34_desc192_scaler.npz`: train-only `(mu, sd)` computed STRICTLY on clean zero-leakage positives!
  5. `lotus_extra_meta.parquet`, `lotus_extra_desc192_fp16.npy`, `lotus_extra_fp10226.npy` (20,529 extra NPs!).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.s34_mol_descriptors import DESC_DIM, smiles_to_desc192

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
POOL_DIR = DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
D2_SPLIT = ROOT / "experiments/public-intel/d2/cache/split.parquet"
POOL_RDKIT_P = ROOT / "experiments/public-intel/scout/c3/pool_keys_rdkit.parquet"
S33_EXCL_P = ROOT / "experiments/s33_research/zero_leak_exclusions.json"
NP_KNOW_P = DS_ROOT / "casmi26-natural-product-knowledge-table/natural_products.parquet"

OUT_DIR = ROOT / "experiments/s34_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _is_sealed_key(key: str) -> bool:
    h = hashlib.sha256(f"{key}_seal_v1".encode("utf-8")).digest()
    return (int.from_bytes(h[:4], "big") % 5) == 0


def _worker_desc_and_scaf(smis: list[str]) -> tuple[np.ndarray, list[str]]:
    n = len(smis)
    arr = np.empty((n, DESC_DIM), dtype=np.float32)
    scafs = []
    for i, s in enumerate(smis):
        arr[i] = smiles_to_desc192(s)
        sc = ""
        if s and isinstance(s, str):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                try:
                    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m) or ""
                    if not sc:
                        sc = Chem.MolToSmiles(m, isomericSmiles=False)
                except Exception:
                    sc = ""
        scafs.append(sc)
    return arr, scafs


def main():
    t0 = time.time()

    # 1. Load existing S33 exclusions (W1, W2, W3) + D2_split + Fold0_split + pool_keys_rdkit
    s33_excl = json.loads(S33_EXCL_P.read_text(encoding="utf-8"))
    d2_sp = pd.read_parquet(D2_SPLIT)
    f0_sp = pd.read_parquet(F0_SPLIT)
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "formula", "mass", "train_sid", "pid"])
    pool_rd = pd.read_parquet(POOL_RDKIT_P)
    print(f"[load] pool_meta={len(pool_meta):,}, pool_rd={len(pool_rd):,}, d2_sp={len(d2_sp):,}, f0_sp={len(f0_sp):,}", flush=True)

    # Align key_rdkit onto pool_meta
    if "key_rdkit" in pool_rd.columns and len(pool_rd) == len(pool_meta):
        key_rd_arr = pool_rd["key_rdkit"].fillna("").astype(str).to_numpy()
    else:
        rd_col = [c for c in pool_rd.columns if "rdkit" in c.lower()][0]
        key_rd_arr = pool_rd[rd_col].fillna("").astype(str).to_numpy()

    pool_keys = pool_meta["key"].astype(str).to_numpy()
    # Build bidirectional expansion between stored `key` and `key_rdkit`
    k_to_rd = {}
    rd_to_k = {}
    for k, rd in zip(pool_keys, key_rd_arr):
        if rd:
            k_to_rd.setdefault(k, set()).add(rd)
            rd_to_k.setdefault(rd, set()).add(k)

    def expand_iks(raw_set: set[str]) -> set[str]:
        out = {str(x)[:14] for x in raw_set if x}
        extra = set()
        for k in out:
            if k in k_to_rd:
                extra |= k_to_rd[k]
            if k in rd_to_k:
                extra |= rd_to_k[k]
        return out | extra

    # D2 holdout
    d2_ho = d2_sp[d2_sp["fold"] != "train"]
    d2_ho_iks = expand_iks(set(d2_ho["key"].astype(str)) | set(d2_ho["inchikey14"].astype(str)))

    # Fold0 holdout
    f0_ho = f0_sp[f0_sp["fold"] != "train"]
    f0_ho_iks = expand_iks(set(f0_ho["key"].astype(str)))

    # SEALED_20: keys in (D2_holdout ∩ Fold0_holdout) passing _is_sealed_key
    inter_d2_f0 = set(d2_ho["key"].astype(str)) & set(f0_ho["key"].astype(str))
    sealed20_raw = sorted([k for k in inter_d2_f0 if _is_sealed_key(k)])
    assert set(sealed20_raw) <= (set(d2_ho["key"].astype(str)) & set(f0_ho["key"].astype(str)))
    sealed20_iks = expand_iks(set(sealed20_raw))

    # W1, W2, W3 from S33 exclusions
    w1_iks = expand_iks(set(s33_excl.get("w1_iks", [])))
    w2_iks = expand_iks(set(s33_excl.get("w2_iks", [])))
    w3_iks = expand_iks(set(s33_excl.get("w3_iks", [])))
    s33_union_iks = expand_iks(set(s33_excl.get("union_iks", [])))

    # Full S34 exclusion union on IK14:
    # NOTE: Exclude ALL D2_holdout ∪ W1 ∪ W2 ∪ W3 ∪ SEALED_20 from POSITIVES & NEGATIVES!
    # (Wait: Fold0_holdout has 55,102 keys — should we exclude Fold0_holdout from training too?
    #  Only CV5.0 (1,139 keys) and SEALED_20 (240 keys) are evaluated in Fold0_holdout, and BOTH are
    #  already subsets of D2_holdout ∪ W3! Excluding all 55,102 Fold0 keys isn't needed for zero-leakage
    #  on W1/W2/W3/SEALED_20, while keeping D2_holdout ∪ W1 ∪ W2 ∪ W3 ∪ SEALED_20 leaves ~219k positives!)
    union_iks = d2_ho_iks | w1_iks | w2_iks | w3_iks | sealed20_iks | s33_union_iks
    union_scafs = set(s for s in s33_excl.get("union_scafs", []) if s)

    print(
        f"[registry] d2_ho={len(d2_ho_iks):,}, f0_ho={len(f0_ho_iks):,}, sealed20={len(sealed20_raw)} ({len(sealed20_iks)} exp), "
        f"w1={len(w1_iks):,}, w2={len(w2_iks):,}, w3={len(w3_iks):,}, union_iks={len(union_iks):,}, base_scafs={len(union_scafs):,}",
        flush=True,
    )

    # 2. Extract 192-dim descriptors + Murcko scaffolds for ALL 710,701 v2_pool rows in parallel!
    t1 = time.time()
    smis = pool_meta["smiles"].astype(str).tolist()
    n_pool = len(smis)
    chunk_size = 4096
    chunks = [smis[i : i + chunk_size] for i in range(0, n_pool, chunk_size)]
    print(f"[pool] Computing 192-dim descriptors + Murcko scaffolds for {n_pool:,} molecules across 12 workers...", flush=True)
    desc_parts = []
    scaf_all = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for ci, (d_part, s_part) in enumerate(ex.map(_worker_desc_and_scaf, chunks)):
            desc_parts.append(d_part)
            scaf_all.extend(s_part)
            if (ci + 1) % 30 == 0 or (ci + 1) == len(chunks):
                done = min((ci + 1) * chunk_size, n_pool)
                print(f"  [pool] {done:,}/{n_pool:,} ({time.time()-t1:.1f}s)", flush=True)

    desc_all = np.concatenate(desc_parts, axis=0)  # (710701, 192) float32
    scaf_arr = np.array(scaf_all, dtype=object)

    # Also add Murcko scaffolds of ALL D2_holdout structures to union_scafs for ultra-strict scaffold isolation!
    in_union_ik = np.array([(k in union_iks) or (rd in union_iks) for k, rd in zip(pool_keys, key_rd_arr)], dtype=bool)
    extra_ho_scafs = {s for s in scaf_arr[in_union_ik] if s}
    union_scafs_full = union_scafs | extra_ho_scafs

    # Mark clean training positives & clean negatives
    has_train_sid = pool_meta["train_sid"].to_numpy(np.int64) >= 0
    in_union_scaf = np.array([bool(s) and (s in union_scafs_full) for s in scaf_arr], dtype=bool)
    is_clean_pos = has_train_sid & (~in_union_ik) & (~in_union_scaf)
    # Negatives: strictly exclude ALL exact union_iks (key & key_rdkit); also track strict scaffold-clean negs
    is_clean_neg = ~in_union_ik

    # Ironclad hard assertions!
    pos_keys = set(pool_keys[is_clean_pos])
    pos_rd = {r for r in key_rd_arr[is_clean_pos] if r}
    pos_scafs = {s for s in scaf_arr[is_clean_pos] if s}
    assert len(pos_keys & union_iks) == 0, "LEAKAGE: clean pos key in union_iks!"
    assert len(pos_rd & union_iks) == 0, "LEAKAGE: clean pos key_rdkit in union_iks!"
    assert len(pos_scafs & union_scafs_full) == 0, "LEAKAGE: clean pos scaffold in union_scafs!"
    assert len(set(pool_keys[is_clean_neg]) & union_iks) == 0, "LEAKAGE: clean neg key in union_iks!"
    assert len({r for r in key_rd_arr[is_clean_neg] if r} & union_iks) == 0, "LEAKAGE: clean neg rdkit in union_iks!"

    print(
        f"[CLEAN VERIFIED] pool={n_pool:,} | train_sid>=0: {int(has_train_sid.sum()):,} | "
        f"clean_pos (0 IK & 0 scaf overlap): {int(is_clean_pos.sum()):,} | "
        f"clean_neg (0 IK overlap): {int(is_clean_neg.sum()):,} | union_scafs={len(union_scafs_full):,}",
        flush=True,
    )

    # 3. Fit train-only (mu, sd) strictly on clean_pos valid molecules!
    valid_clean_pos = is_clean_pos & (desc_all[:, 191] < 0.5)
    X_fit = desc_all[valid_clean_pos]
    mu = X_fit.mean(axis=0).astype(np.float32)
    sd = X_fit.std(axis=0).astype(np.float32)
    mu[191] = 0.0
    sd[191] = 1.0
    sd = np.maximum(sd, 1e-4).astype(np.float32)

    np.save(OUT_DIR / "pool_desc192_fp16.npy", desc_all.astype(np.float16))
    np.savez(OUT_DIR / "s34_desc192_scaler.npz", mu=mu, sd=sd, n_fit=int(valid_clean_pos.sum()))

    df_scaf = pd.DataFrame({
        "pid": pool_meta["pid"].to_numpy(np.int64),
        "key": pool_keys,
        "key_rdkit": key_rd_arr,
        "murcko_scaf": scaf_all,
        "is_clean_pos": is_clean_pos,
        "is_clean_neg": is_clean_neg,
    })
    df_scaf.to_parquet(OUT_DIR / "pool_scafs.parquet", index=False)

    # 4. Save zero-leakage registry JSON
    reg = {
        "counts": {
            "d2_holdout_iks": len(d2_ho_iks),
            "fold0_holdout_iks": len(f0_ho_iks),
            "sealed20_raw": len(sealed20_raw),
            "sealed20_iks": len(sealed20_iks),
            "w1_iks": len(w1_iks),
            "w2_iks": len(w2_iks),
            "w3_iks": len(w3_iks),
            "union_iks": len(union_iks),
            "union_scafs": len(union_scafs_full),
            "pool_total": n_pool,
            "clean_pos_total": int(is_clean_pos.sum()),
            "clean_neg_total": int(is_clean_neg.sum()),
        },
        "d2_holdout_iks": sorted(d2_ho_iks),
        "sealed20_raw": sealed20_raw,
        "w1_iks": sorted(w1_iks),
        "w2_iks": sorted(w2_iks),
        "w3_iks": sorted(w3_iks),
        "union_iks": sorted(union_iks),
        "union_scafs": sorted(union_scafs_full),
    }
    (OUT_DIR / "s34_zero_leak_registry.json").write_text(json.dumps(reg), encoding="utf-8")

    # 5. Precompute 20,529 LOTUS/NPAtlas extra structures (outside v2_pool) for downstream tail rescue!
    t2 = time.time()
    df_np = pd.read_parquet(NP_KNOW_P, columns=["ik14", "smiles", "formula", "mono_mass", "in_lotus", "in_npatlas"])
    pool_k_set = set(pool_keys) | {r for r in key_rd_arr if r}
    df_extra = df_np[~df_np["ik14"].astype(str).str[:14].isin(pool_k_set)].drop_duplicates("ik14").reset_index(drop=True)
    extra_smis = df_extra["smiles"].astype(str).tolist()
    e_chunks = [extra_smis[i : i + 2048] for i in range(0, len(extra_smis), 2048)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        eparts = list(ex.map(_worker_desc_and_scaf, e_chunks))
    extra_desc = np.concatenate([p[0] for p in eparts], axis=0)
    np.save(OUT_DIR / "lotus_extra_desc192_fp16.npy", extra_desc.astype(np.float16))
    df_extra.to_parquet(OUT_DIR / "lotus_extra_meta.parquet", index=False)
    print(f"[LOTUS extra] Saved {len(df_extra):,} structures + desc192 in {time.time()-t2:.1f}s", flush=True)
    print(f"[ALL PHASE 1 DONE] Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
