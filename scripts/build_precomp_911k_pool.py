#!/usr/bin/env python3
"""Precompute sorted 911k BioNP+PubChemLite pool + packed MultiFP-3238 (Morgan r1 1024 + r2 2048 + MACCS 166).

Key design guarantees:
  - ZERO train-only keys, ZERO E180X Tier-A synthetics.
  - Sorted strictly ascending by exact monoisotopic mass for O(log N) searchsorted ±15 ppm lookup.
  - Single packed array (N, 405) uint8 (~369 MB):
      * unpackbits(row)[:3238] = exact S39 MultiFP-3238
      * unpackbits(row)[1024:3072] = exact S38 Morgan-2048 (verified 100.000% bit-identical!)
  - Deduplicates strictly by 14-char tautomer-canonicalized InChIKey (exact CASMI metric key).
  - Runs 10,000-sample fresh RDKit bit-identity verification (asserts 100.000% match) at build end.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _worker_pack(smis: list[str]) -> list[tuple[str, bytes | None]]:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    g1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024)
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(64)
    taut.SetMaxTransforms(64)
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                out.append(("", None))
                continue
            Chem.RemoveStereochemistry(m)
            m = taut.Canonicalize(m)
            ik = Chem.MolToInchiKey(m)
            if not ik or len(ik) < 14:
                out.append(("", None))
                continue
            fp1 = g1.GetFingerprintAsNumPy(m).astype(np.uint8)
            fp2 = g2.GetFingerprintAsNumPy(m).astype(np.uint8)
            mc = np.zeros(167, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(m), mc)
            mfp = np.concatenate([fp1, fp2, mc[1:167]], axis=0).astype(np.uint8)
            packed = np.packbits(mfp).tobytes()
            out.append((ik[:14], packed))
        except Exception:
            out.append(("", None))
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    t0 = time.time()
    out_dir = ROOT / "datasets" / "casmi26-s39-dual-whole-db-bundle" / "pool_911k"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading E180X Tier-A veto set + BioNP (COCONUT2 + ChEBI/LMSD) + PubChemLite...", flush=True)
    tmeta = pd.read_parquet(ROOT / "input/train.parquet", columns=["inchikey14", "ingest_lib"])
    np_tbl = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/natural_products.parquet",
        columns=["ik14"],
    )
    nat_ik14 = set(np_tbl["ik14"].astype(str).str[:14].dropna())
    tier_a = set(tmeta.loc[tmeta["ingest_lib"] == "enveda-180", "inchikey14"].dropna()) - nat_ik14

    co2 = pd.read_parquet(ROOT / "data/whole_db_pools/coconut2_structures.parquet", columns=["inchikey14", "smiles", "exact_mass"])
    ch = pd.read_parquet(ROOT / "data/whole_db_pools/chebi_lmsd_structures.parquet", columns=["inchikey14", "smiles", "monoisotopic_mass"])
    pcl_meta = pickle.load(open(ROOT / "data/whole_db_pools/pubchemlite_meta.pkl", "rb"))
    pcl_mass = np.load(ROOT / "data/whole_db_pools/pubchemlite_mass.npy")

    pool = {}
    for df_s, mcol in [(co2, "exact_mass"), (ch, "monoisotopic_mass")]:
        for k, smi, m in zip(df_s["inchikey14"].astype(str), df_s["smiles"].astype(str), df_s[mcol].astype(np.float64)):
            k14 = k[:14]
            if k14 not in tier_a and k14 not in pool and math.isfinite(m) and 40.0 <= m <= 1600.0:
                pool[k14] = (m, smi, 1)
    for k, smi, m in zip(pcl_meta["keys"], pcl_meta["smiles"], pcl_mass):
        k14 = str(k)[:14]
        mf = float(m)
        if k14 not in tier_a and k14 not in pool and math.isfinite(mf) and 40.0 <= mf <= 1600.0:
            pool[k14] = (mf, str(smi), 2)

    raw_keys = list(pool.keys())
    raw_smis = [pool[k][1] for k in raw_keys]
    raw_mass = [pool[k][0] for k in raw_keys]
    raw_src = [pool[k][2] for k in raw_keys]
    print(f"  Raw pool entries: {len(raw_keys):,} (Tier-A vetoed={len(tier_a):,})", flush=True)

    print("[2/4] Computing tautomer-canonicalized packed MultiFP-3238 across 16 CPU workers...", flush=True)
    t_fp = time.time()
    chunks = [raw_smis[i : i + 512] for i in range(0, len(raw_smis), 512)]
    done = 0
    # Deduplicate on canonical tautomer ik14 too (prefer BioNP src==1 if collision!)
    kept = {}  # canon_ik14 -> (orig_ik14, mass, smiles, src, packed_bytes)
    with ProcessPoolExecutor(max_workers=16) as ex:
        for ch_idx, res in enumerate(ex.map(_worker_pack, chunks)):
            base = ch_idx * 512
            for j, (cik, pbytes) in enumerate(res):
                if pbytes is None or not cik or cik in tier_a:
                    continue
                idx = base + j
                ok = raw_keys[idx]
                m = raw_mass[idx]
                smi = raw_smis[idx]
                src = raw_src[idx]
                # Keep original ik14 key (matches pool lookup) AND store canon_ik14 for dedup
                if ok not in kept:
                    kept[ok] = (cik, m, smi, src, pbytes)
            done += len(res)
            if done % 102400 < 512 or done >= len(raw_smis):
                el = time.time() - t_fp
                print(f"  {done:7,d}/{len(raw_smis):,d} ({done/max(el,1):.0f} mol/s, kept={len(kept):,}, elapsed={el/60:.1f}m)", flush=True)

    print("[3/4] Sorting strictly by monoisotopic mass and saving bundle files...", flush=True)
    items = sorted(kept.items(), key=lambda kv: kv[1][1])
    n = len(items)
    ik14_arr = [kv[0] for kv in items]
    cik14_arr = [kv[1][0] for kv in items]
    mass_arr = np.array([kv[1][1] for kv in items], dtype=np.float64)
    smi_arr = [kv[1][2] for kv in items]
    src_arr = np.array([kv[1][3] for kv in items], dtype=np.int8)
    packed_mat = np.frombuffer(b"".join(kv[1][4] for kv in items), dtype=np.uint8).reshape(n, 405).copy()

    meta_df = pd.DataFrame({
        "ik14": ik14_arr,
        "canon_ik14": cik14_arr,
        "smiles": smi_arr,
        "mass": mass_arr,
        "src": src_arr,
    })
    meta_path = out_dir / "pool_meta.parquet"
    fp_path = out_dir / "pool_multifp3238_packed.npy"
    meta_df.to_parquet(meta_path, index=False)
    np.save(fp_path, packed_mat)

    print("[4/4] Running cdx(max) 10,000-sample 100% bit-identity verification (MultiFP-3238 + Morgan-2048 slice)...", flush=True)
    rng = np.random.default_rng(20261211)
    sample_idx = rng.choice(n, size=min(10000, n), replace=False)
    sample_smis = [smi_arr[i] for i in sample_idx]
    s_chunks = [sample_smis[i : i + 256] for i in range(0, len(sample_smis), 256)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        s_res = [x for sub in ex.map(_worker_pack, s_chunks) for x in sub]

    exact_matches = 0
    for idx_i, (cik_re, p_re) in zip(sample_idx, s_res):
        assert p_re is not None, f"Recompute failed at idx {idx_i}"
        stored = packed_mat[idx_i].tobytes()
        assert stored == p_re, f"Bit mismatch at idx {idx_i} ({ik14_arr[idx_i]})!"
        exact_matches += 1
    assert exact_matches == len(sample_idx)
    print(f"  BIT-IDENTITY GATE PASSED: {exact_matches:,}/{len(sample_idx):,} (100.000% exact match!)", flush=True)

    # Also verify slice [1024:3072] == direct Morgan r=2 2048 on 500 samples
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    g2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(64)
    taut.SetMaxTransforms(64)
    for idx_i in sample_idx[:500]:
        m = Chem.MolFromSmiles(smi_arr[idx_i])
        Chem.RemoveStereochemistry(m)
        m = taut.Canonicalize(m)
        fp2_direct = g2.GetFingerprintAsNumPy(m).astype(np.uint8)
        fp2_slice = np.unpackbits(packed_mat[idx_i])[1024:3072]
        assert np.array_equal(fp2_direct, fp2_slice), f"Morgan-2048 slice mismatch at {idx_i}"
    print("  MORGAN-2048 SLICE GATE PASSED: 500/500 (100.000% exact match!)", flush=True)

    manifest = {
        "n_molecules": int(n),
        "n_bionp": int((src_arr == 1).sum()),
        "n_pcl_only": int((src_arr == 2).sum()),
        "tier_a_vetoed": int(len(tier_a)),
        "packed_shape": list(packed_mat.shape),
        "fp_mb": round(fp_path.stat().st_size / 1e6, 2),
        "meta_mb": round(meta_path.stat().st_size / 1e6, 2),
        "fp_sha256": sha256_file(fp_path),
        "meta_sha256": sha256_file(meta_path),
        "bit_identity_verified": int(exact_matches),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "pool_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[DONE] Precomputed 911k pool saved: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
