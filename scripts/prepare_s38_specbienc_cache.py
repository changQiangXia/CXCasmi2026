#!/usr/bin/env python3
"""Build fast, connectivity-disjoint, adduct-verified training + eval cache for S38-SpecBiEnc.

Zero-NIST guarantee: uses ONLY competition `input/train.parquet` spectra.
External structure tables used strictly for:
  - LOTUS/NPAtlas `is_np` boolean flag (NP 4x upsampling, no spectra)
  - `fold_identity` connectivity-layer split (evaluation split, no spectra)
  - COCONUT-only decoy structures from `casmi26-v2-pool` (G1 evaluation decoys only, no spectra)
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s38_specbienc_features import (  # noqa: E402
    ADDUCT_VOCAB_SIZE,
    encode_metadata,
    encode_peaks,
    encode_structure,
    verify_adduct_vocab_against_parquets,
)

DS_ROOT = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
TRAIN_PATH = ROOT / "input" / "train.parquet"
TEST_PATH = ROOT / "input" / "test.parquet"
NP_TABLE_PATH = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-knowledge-table" / "natural_products.parquet"
STRUCT_FOLDS_PATH = (
    DS_ROOT
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
    / "casmi26-identity-disjoint-validation-folds"
    / "structures.parquet"
)
POOL_META_PATH = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets" / "casmi26-v2-pool" / "pool_meta.parquet"
OUT_DIR = ROOT / "data" / "s38_specbienc_cache"

MAX_PEAKS = 96
MIN_PEAKS = 3
FP_BITS = 2048


def _worker_struct(smiles: str):
    try:
        return smiles, encode_structure(smiles, FP_BITS)
    except Exception:
        return smiles, None


def _worker_extra_fp(args):
    key, smi = args
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize

        RDLogger.DisableLog("rdApp.*")
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
        fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS).GetFingerprintAsNumPy(mol)
        return key, fp.astype(np.uint8)
    except Exception:
        return None


def _worker_spectra_chunk(args):
    """Process a chunk of raw rows into (keys, lengths, aids, pk_f16, mt_f32, extras, digests, rejects)."""
    rows, smi_to_key = args
    n = len(rows)
    out_keys = []
    out_len = []
    out_aid = []
    out_pk = []
    out_mt = []
    out_extra = []  # (adduct, instrument_type, ingest_lib, ionization_mode)
    out_dig = []
    rej = {"invalid_structure": 0, "invalid_precursor": 0, "too_few_peaks": 0, "invalid_spectrum": 0}

    for r in rows:
        s, prec, mzs, its, ad, mode, ce, inst, lib = r
        k = smi_to_key.get(s)
        if k is None:
            rej["invalid_structure"] += 1
            continue
        try:
            pf = float(prec)
            if not np.isfinite(pf) or pf <= 0.0:
                rej["invalid_precursor"] += 1
                continue
            pk, length = encode_peaks(mzs, its, pf, MAX_PEAKS)
            if length < MIN_PEAKS:
                rej["too_few_peaks"] += 1
                continue
            mt, aid = encode_metadata(pf, ad, mode, ce)
            pk16 = pk.astype("<f2")
            mt32 = mt.astype("<f4")
            dig = hashlib.blake2b(k.encode() + pk16.tobytes() + mt32.tobytes() + bytes([aid]), digest_size=16).digest()
            out_keys.append(k)
            out_len.append(length)
            out_aid.append(aid)
            out_pk.append(pk16)
            out_mt.append(mt32)
            out_extra.append((str(ad or ""), str(inst or ""), str(lib or ""), str(mode or "")))
            out_dig.append(dig)
        except Exception:
            rej["invalid_spectrum"] += 1

    if out_pk:
        pk_arr = np.stack(out_pk, axis=0)
        mt_arr = np.stack(out_mt, axis=0)
    else:
        pk_arr = np.zeros((0, MAX_PEAKS, 4), dtype="<f2")
        mt_arr = np.zeros((0, 4), dtype="<f4")
    return out_keys, out_len, out_aid, pk_arr, mt_arr, out_extra, out_dig, rej


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_marker = OUT_DIR / "cache_ready.json"
    if done_marker.exists():
        print(f"[S38-Cache] Already ready: {done_marker}")
        return

    # 1. Hard adduct vocabulary unit test against actual train.parquet & test.parquet
    print("[1/5] Unit-testing adduct vocabulary against train.parquet & test.parquet...", flush=True)
    tr_add = pd.read_parquet(TRAIN_PATH, columns=["adduct"])["adduct"].value_counts().to_dict()
    te_add = pd.read_parquet(TEST_PATH, columns=["adduct"])["adduct"].value_counts().to_dict()
    vocab_audit = verify_adduct_vocab_against_parquets(tr_add, te_add, min_train_count=200)
    print(f"  PASS: {ADDUCT_VOCAB_SIZE} vocab ids, 0 test UNKs, 0 frequent-train UNKs", flush=True)

    # 2. Standardize unique normalized_smiles in parallel (12 cores)
    print("[2/5] Standardizing unique normalized_smiles across 12 CPU cores...", flush=True)
    uniq_smiles = pd.read_parquet(TRAIN_PATH, columns=["normalized_smiles"])["normalized_smiles"].astype(str).unique().tolist()
    print(f"  Unique raw normalized_smiles: {len(uniq_smiles):,}", flush=True)
    n_procs = min(12, os.cpu_count() or 8)
    with mp.get_context("fork").Pool(n_procs) as pool:
        results = list(pool.imap_unordered(_worker_struct, uniq_smiles, chunksize=512))
    smi_to_struct = {s: v for s, v in results if v is not None}
    smi_to_key = {s: v[0] for s, v in smi_to_struct.items()}
    print(f"  Valid structures: {len(smi_to_struct):,} / {len(uniq_smiles):,} ({time.time()-t0:.1f}s)", flush=True)

    # Build unique molecule table keyed by tautomer-canonical InChIKey14
    molecules = {}
    for s in sorted(smi_to_struct):
        key, canon, formula, mass, fp = smi_to_struct[s]
        if key not in molecules:
            molecules[key] = (canon, formula, mass, fp)
    keys = sorted(molecules)
    key_to_idx = {k: i for i, k in enumerate(keys)}
    print(f"  Unique connectivity-layer tautomer-canonical keys: {len(keys):,}", flush=True)

    # 3. Assign strict connectivity-layer fold_identity & LOTUS/NPAtlas is_np
    print("[3/5] Assigning strict connectivity-layer fold_identity & NP flags...", flush=True)
    st_df = pd.read_parquet(STRUCT_FOLDS_PATH, columns=["inchikey14", "scorer_key", "fold_identity"])
    fold_map = {}
    for ik, sk, fl in zip(st_df["inchikey14"].astype(str), st_df["scorer_key"].astype(str), st_df["fold_identity"].astype(int)):
        fold_map[sk[:14]] = fl
        fold_map.setdefault(ik[:14], fl)

    folds = []
    n_hashed = 0
    for k in keys:
        if k in fold_map:
            folds.append(int(fold_map[k]))
        else:
            # Deterministic connectivity-layer hash fallback
            folds.append(int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 5)
            n_hashed += 1
    folds = np.asarray(folds, dtype=np.int8)
    print(f"  Fold counts: { {int(f): int((folds==f).sum()) for f in range(5)} } (fallback hashed={n_hashed})", flush=True)

    np_df = pd.read_parquet(NP_TABLE_PATH, columns=["ik14", "scorer_key", "in_lotus", "in_npatlas"])
    np_mask = np_df["in_lotus"].fillna(False).astype(bool) | np_df["in_npatlas"].fillna(False).astype(bool)
    np_keys = set(np_df.loc[np_mask, "scorer_key"].dropna().astype(str).str[:14]) | set(
        np_df.loc[np_mask, "ik14"].dropna().astype(str).str[:14]
    )
    is_np = np.array([k in np_keys for k in keys], dtype=bool)
    print(f"  Natural-product flagged molecules (LOTUS/NPAtlas): {int(is_np.sum()):,} ({100*is_np.mean():.2f}%)", flush=True)

    mol_df = pd.DataFrame(
        [(k, molecules[k][0], molecules[k][1], molecules[k][2], int(folds[i]), "validation" if folds[i] == 0 else "train", bool(is_np[i])) for i, k in enumerate(keys)],
        columns=["key", "smiles", "formula", "mass", "fold_identity", "split", "is_np"],
    )
    # Hard assertion: zero InChIKey-14 overlap between train and validation
    val_keys = set(mol_df.loc[mol_df["split"] == "validation", "key"])
    trn_keys = set(mol_df.loc[mol_df["split"] == "train", "key"])
    assert len(val_keys & trn_keys) == 0, "LEAKAGE: key overlap between train and val!"
    fps = np.stack([molecules[k][3] for k in keys], axis=0).astype(np.uint8)
    mol_df.to_parquet(OUT_DIR / "molecules.parquet", index=False)
    np.save(OUT_DIR / "fingerprints.npy", fps)
    del molecules, smi_to_struct, fps

    # 4. Stream and encode all 2.54M spectra in parallel batches
    print("[4/5] Encoding all 2.54M spectra in parallel...", flush=True)
    pf = pq.ParquetFile(TRAIN_PATH)
    cols = [
        "normalized_smiles",
        "precursor_mz",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "adduct",
        "ionization_mode",
        "collision_energy_ev",
        "instrument_type",
        "ingest_lib",
    ]
    seen_dig = set()
    rej_tot = {"invalid_structure": 0, "invalid_precursor": 0, "too_few_peaks": 0, "invalid_spectrum": 0, "duplicate": 0}
    spec_mol_idx = []
    spec_len = []
    spec_aid = []
    spec_adduct = []
    spec_inst = []
    spec_lib = []
    spec_mode = []

    px_path = OUT_DIR / "peaks.bin"
    mx_path = OUT_DIR / "metadata.bin"
    total_in = 0
    total_acc = 0

    with open(px_path, "wb") as fpx, open(mx_path, "wb") as fmx, mp.get_context("fork").Pool(n_procs) as pool:
        batch_chunks = []
        for batch in pf.iter_batches(batch_size=32768, columns=cols):
            pdf = batch.to_pandas()
            total_in += len(pdf)
            tuples = list(
                zip(
                    pdf["normalized_smiles"].astype(str),
                    pdf["precursor_mz"],
                    pdf["ms2_mzs"],
                    pdf["ms2_normalized_intensities"],
                    pdf["adduct"],
                    pdf["ionization_mode"],
                    pdf["collision_energy_ev"],
                    pdf["instrument_type"],
                    pdf["ingest_lib"],
                )
            )
            step = max(1, len(tuples) // n_procs)
            sub_chunks = [(tuples[i : i + step], smi_to_key) for i in range(0, len(tuples), step)]
            for ok_k, ok_l, ok_a, pk_arr, mt_arr, ok_ex, ok_d, rj in pool.map(_worker_spectra_chunk, sub_chunks):
                for rk, rv in rj.items():
                    rej_tot[rk] += rv
                if not ok_k:
                    continue
                keep_ix = []
                for idx_local, dig in enumerate(ok_d):
                    if dig in seen_dig:
                        rej_tot["duplicate"] += 1
                    else:
                        seen_dig.add(dig)
                        keep_ix.append(idx_local)
                if keep_ix:
                    keep_ix_np = np.asarray(keep_ix, dtype=np.int64)
                    pk_arr[keep_ix_np].tofile(fpx)
                    mt_arr[keep_ix_np].tofile(fmx)
                    for il in keep_ix:
                        spec_mol_idx.append(key_to_idx[ok_k[il]])
                        spec_len.append(ok_l[il])
                        spec_aid.append(ok_a[il])
                        ad_s, in_s, lb_s, md_s = ok_ex[il]
                        spec_adduct.append(ad_s)
                        spec_inst.append(in_s)
                        spec_lib.append(lb_s)
                        spec_mode.append(md_s)
                    total_acc += len(keep_ix)
            if total_in % 262144 < 32768 or total_in >= pf.metadata.num_rows:
                print(f"  Processed {total_in:,} / {pf.metadata.num_rows:,} -> accepted {total_acc:,} ({time.time()-t0:.1f}s)", flush=True)

    spec_mol_idx_np = np.asarray(spec_mol_idx, dtype=np.int32)
    spec_df = pd.DataFrame(
        {
            "mol_idx": spec_mol_idx_np,
            "length": np.asarray(spec_len, dtype=np.int16),
            "adduct_id": np.asarray(spec_aid, dtype=np.int16),
            "split": mol_df["split"].values[spec_mol_idx_np],
            "adduct": spec_adduct,
            "instrument_type": spec_inst,
            "ingest_lib": spec_lib,
            "ionization_mode": spec_mode,
        }
    )
    spec_df.to_parquet(OUT_DIR / "spectra.parquet", index=False)
    print(f"  Saved spectra.parquet: {len(spec_df):,} rows, rejects={rej_tot} ({time.time()-t0:.1f}s)", flush=True)

    # 5. Build extra COCONUT-only decoys for G1 benchmark (c0nn1e protocol)
    print("[5/5] Building COCONUT-only extra decoy fingerprints for G1 benchmark...", flush=True)
    pm = pd.read_parquet(POOL_META_PATH, columns=["key", "smiles", "formula", "mass"])
    pm["key14"] = pm["key"].astype(str).str[:14]
    existing_keys = set(keys)
    extra_pm = pm[~pm["key14"].isin(existing_keys)].drop_duplicates(subset=["key14"]).reset_index(drop=True)
    print(f"  Extra COCONUT-only structures to fingerprint: {len(extra_pm):,}", flush=True)
    tasks = list(zip(extra_pm["key14"].tolist(), extra_pm["smiles"].tolist()))
    with mp.get_context("fork").Pool(n_procs) as pool:
        fp_res = [r for r in pool.imap_unordered(_worker_extra_fp, tasks, chunksize=512) if r is not None]
    fp_map = dict(fp_res)
    extra_pm = extra_pm[extra_pm["key14"].isin(fp_map)].reset_index(drop=True)
    extra_fps = np.stack([fp_map[k] for k in extra_pm["key14"]], axis=0).astype(np.uint8)
    extra_pm[["key14", "formula", "mass"]].rename(columns={"key14": "key"}).to_parquet(OUT_DIR / "extra_molecules.parquet", index=False)
    np.save(OUT_DIR / "extra_fingerprints.npy", extra_fps)
    print(f"  Saved extra COCONUT decoys: {len(extra_pm):,} ({time.time()-t0:.1f}s)", flush=True)

    summary = {
        "train_path": str(TRAIN_PATH),
        "vocab_audit": vocab_audit,
        "molecules": int(len(mol_df)),
        "train_molecules": int((mol_df["split"] == "train").sum()),
        "val_molecules": int((mol_df["split"] == "validation").sum()),
        "np_molecules": int(mol_df["is_np"].sum()),
        "spectra": int(len(spec_df)),
        "timstof_test10_spectra": int(
            ((spec_df["instrument_type"] == "timsTOF") & spec_df["adduct"].isin(vocab_audit["test_adduct_ids"].keys())).sum()
        ),
        "extra_coconut_decoys": int(len(extra_pm)),
        "rejects": rej_tot,
        "elapsed_s": round(time.time() - t0, 1),
    }
    done_marker.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
