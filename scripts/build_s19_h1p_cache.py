#!/usr/bin/env python3
"""Build Zero-Leakage, Exact-float64 Training Cache for `S19-H1P` (`data/s19_h1p_cache/`).

Zero-Leakage Guarantee:
  - Holds out 100% of `Val1000` (1,000 mols -> `split='val1000'`, used ONLY for early stopping & Val1000 comparison)
  - Holds out 100% of `P_CB (120) ∪ P_HARD (500) ∪ P_2K (2,000) ∪ P_NP1500 (1,500)` (`split='blind_holdout'`,
    NEVER seen in training, NEVER seen in early stopping, NEVER in pos_weight, NEVER in hard negative pools!)
  - Strict Zero-NIST assertion (`assert nist_rows == 0`).

Storage Layout (~3.2 GB total for ALL ~2.44M spectra, exact float64 m/z!):
  - `peaks_mz.bin`:  (N, 96) float64  (~1.87 GB)
  - `peaks_it.bin`:  (N, 96) float32  (~0.94 GB)
  - `meta.bin`:      (N, 18) float32  (~0.17 GB)
  - `prec_mz.bin`:   (N,)    float64  (~0.02 GB)
  - `spec_idx.npz`:  mol_idx (int32), lengths (int16), adduct_id (int8), lib_id (int8), is_tims (int8)
  - `molecules.parquet`: key, smiles, formula, mass, split, mol_idx
  - `fp_packed.npy`: (M, 533) uint8   (np.packbits of 4,263-bit Multi-FP, ~147 MB)
  - `formula_targets.npy`: (M, 11) float32
  - `audit.json`
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s19_h1p_model import (  # noqa: E402
    META_DIM,
    MULTI_FP_BITS,
    extract_raw_peaks_and_meta_s19,
    parse_formula_targets_11,
)

OUT_DIR = ROOT / "data/s19_h1p_cache"
TRAIN_PARQUET = ROOT / "input/train.parquet"
VAL1000_CSV = ROOT / "experiments/public-intel/long/validation_predictions.csv"
MAX_PEAKS = 96
MIN_PEAKS = 3
N_WORKERS = 10

_W_M2 = None
_W_M3 = None
_W_RD = None
_W_TE = None


def _init_mol_worker() -> None:
    global _W_M2, _W_M3, _W_RD, _W_TE
    RDLogger.DisableLog("rdApp.*")
    _W_M2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    _W_M3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
    _W_RD = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=1024)
    _W_TE = rdMolStandardize.TautomerEnumerator()


def _canon_and_fp_chunk(smis: list[str]) -> list[tuple[str, str | None, str | None, str | None, float, bytes | None]]:
    """Worker: raw smiles -> (raw_smi, key14, canon_smi, formula, mass, packed_fp_bytes)."""
    out = []
    mc_buf = np.zeros(167, dtype=np.uint8)
    for raw_s in smis:
        try:
            mol = Chem.MolFromSmiles(str(raw_s))
            if mol is None:
                out.append((raw_s, None, None, None, 0.0, None))
                continue
            Chem.RemoveStereochemistry(mol)
            try:
                mol = _W_TE.Canonicalize(mol)
            except Exception:
                pass
            key = Chem.MolToInchiKey(mol)[:14]
            if not key:
                out.append((raw_s, None, None, None, 0.0, None))
                continue
            csmi = Chem.MolToSmiles(mol, canonical=True)
            form = rdMolDescriptors.CalcMolFormula(mol)
            mass = float(rdMolDescriptors.CalcExactMolWt(mol))
            fp_m2 = _W_M2.GetFingerprintAsNumPy(mol)
            fp_m3 = _W_M3.GetFingerprintAsNumPy(mol)
            fp_rd = _W_RD.GetFingerprintAsNumPy(mol)
            DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), mc_buf)
            fp_all = np.concatenate([fp_m2, fp_m3, fp_rd, mc_buf]).astype(np.uint8)
            packed = np.packbits(fp_all).tobytes()
            out.append((raw_s, key, csmi, form, mass, packed))
        except Exception:
            out.append((raw_s, None, None, None, 0.0, None))
    return out


def _canon_keys_only_chunk(smis: list[str]) -> set[str]:
    keys: set[str] = set()
    te = rdMolStandardize.TautomerEnumerator()
    RDLogger.DisableLog("rdApp.*")
    for s in smis:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        try:
            keys.add(Chem.MolToInchiKey(m)[:14])
        except Exception:
            pass
        try:
            mc = te.Canonicalize(m)
            keys.add(Chem.MolToInchiKey(mc)[:14])
        except Exception:
            pass
    return keys


def _process_spec_chunk(args):
    """Worker: process a chunk of raw spectrum rows into packed binary numpy arrays."""
    (
        mol_idxs,
        mzs_list,
        its_list,
        precs,
        adducts,
        modes,
        ces,
        bpis,
        lib_ids,
        is_tims_arr,
    ) = args
    n = len(mol_idxs)
    mz_out = np.zeros((n, MAX_PEAKS), dtype=np.float64)
    it_out = np.zeros((n, MAX_PEAKS), dtype=np.float32)
    meta_out = np.zeros((n, META_DIM), dtype=np.float32)
    prec_out = np.zeros(n, dtype=np.float64)
    mid_out = np.zeros(n, dtype=np.int32)
    len_out = np.zeros(n, dtype=np.int16)
    add_out = np.zeros(n, dtype=np.int8)
    lib_out = np.zeros(n, dtype=np.int8)
    tims_out = np.zeros(n, dtype=np.int8)

    k = 0
    for i in range(n):
        pr = float(precs[i])
        if not math.isfinite(pr) or pr <= 20.0:
            continue
        mz_p, it_p, n_out, meta, aix = extract_raw_peaks_and_meta_s19(
            mzs_list[i],
            its_list[i],
            pr,
            adducts[i],
            modes[i],
            ces[i],
            bpis[i],
            max_peaks=MAX_PEAKS,
        )
        if n_out < MIN_PEAKS:
            continue
        mz_out[k] = mz_p
        it_out[k] = it_p
        meta_out[k] = meta
        prec_out[k] = pr
        mid_out[k] = mol_idxs[i]
        len_out[k] = n_out
        add_out[k] = aix
        lib_out[k] = lib_ids[i]
        tims_out[k] = is_tims_arr[i]
        k += 1

    return (
        mz_out[:k],
        it_out[:k],
        meta_out[:k],
        prec_out[:k],
        mid_out[:k],
        len_out[:k],
        add_out[:k],
        lib_out[:k],
        tims_out[:k],
    )


def collect_zero_leakage_holdouts() -> tuple[set[str], set[str]]:
    """Return `(val1000_keys, blind_panel_keys)` with BOTH raw and tautomer-canonical InChIKey14."""
    import scripts.eval_cv_v3 as cv3

    val1000_keys = set(pd.read_csv(VAL1000_CSV)["key"].astype(str))
    panels = cv3.load_base_panels()
    panel_smis: set[str] = set()
    panel_ik14: set[str] = set()
    for nm in ("cb", "hard", "tof2k", "np1500"):
        df = panels[nm]
        pos = df[df["label"] == 1]
        panel_smis.update(pos["smiles"].dropna().astype(str).unique().tolist())
        for col in ("inchikey14", "inchikey", "key", "scorer_key", "molecule_id"):
            if col in pos.columns:
                for v in pos[col].dropna().astype(str).unique():
                    v2 = v.replace("holdout_", "")[:14]
                    if len(v2) == 14 and v2.isalpha() and v2.isupper():
                        panel_ik14.add(v2)

    smi_list = sorted(panel_smis)
    chunks = [smi_list[i : i + 400] for i in range(0, len(smi_list), 400)]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for ks in ex.map(_canon_keys_only_chunk, chunks):
            panel_ik14.update(ks)

    blind_keys = panel_ik14 - val1000_keys
    return val1000_keys, blind_keys


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[build_s19_h1p_cache] Collecting zero-leakage holdouts...", flush=True)
    val1000_keys, blind_keys = collect_zero_leakage_holdouts()
    print(f"  val1000_keys={len(val1000_keys):,}, blind_panel_keys={len(blind_keys):,} ({time.time()-t0:.1f}s)", flush=True)

    # Pass 1: Read metadata columns from train.parquet to get unique normalized_smiles & domain vocab
    print(f"[build_s19_h1p_cache] Reading train.parquet metadata...", flush=True)
    meta_tbl = pq.read_table(
        TRAIN_PARQUET,
        columns=["normalized_smiles", "inchikey14", "ingest_lib", "instrument_type", "num_peaks"],
    ).to_pandas()
    nist_cnt = int(meta_tbl["ingest_lib"].fillna("").str.lower().str.contains("nist").sum())
    assert nist_cnt == 0, f"CRITICAL: Found {nist_cnt} NIST rows in train.parquet!"

    uniq_smis = sorted(meta_tbl["normalized_smiles"].dropna().astype(str).unique().tolist())
    lib_vocab = sorted(meta_tbl["ingest_lib"].fillna("unknown").astype(str).unique().tolist())
    lib_to_id = {lb: i for i, lb in enumerate(lib_vocab)}
    print(
        f"  rows={len(meta_tbl):,}, uniq_smiles={len(uniq_smis):,}, libs={len(lib_vocab)} ({lib_vocab}), NIST=0",
        flush=True,
    )
    del meta_tbl

    # Pass 2: Canonicalize all unique normalized_smiles + compute 4,263-bit Multi-FP in parallel!
    t_mol = time.time()
    chunk_sz = 2000
    smi_chunks = [uniq_smis[i : i + chunk_sz] for i in range(0, len(uniq_smis), chunk_sz)]
    raw_to_key: dict[str, str] = {}
    key_info: dict[str, tuple[str, str, float, bytes]] = {}
    invalid_smis = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_mol_worker) as ex:
        for bi, res in enumerate(ex.map(_canon_and_fp_chunk, smi_chunks)):
            for raw_s, key, csmi, form, mass, packed in res:
                if key is None or packed is None:
                    invalid_smis += 1
                    continue
                raw_to_key[raw_s] = key
                if key not in key_info:
                    key_info[key] = (csmi, form, mass, packed)
            if (bi + 1) % 30 == 0 or (bi + 1) == len(smi_chunks):
                print(
                    f"  [mol-fp] chunk {bi+1}/{len(smi_chunks)} -> uniq_keys={len(key_info):,} ({time.time()-t_mol:.1f}s)",
                    flush=True,
                )

    keys = sorted(key_info.keys())
    key_to_idx = {k: i for i, k in enumerate(keys)}
    splits = [
        "val1000" if k in val1000_keys else ("blind_holdout" if k in blind_keys else "train")
        for k in keys
    ]
    mol_df = pd.DataFrame(
        {
            "mol_idx": np.arange(len(keys), dtype=np.int32),
            "key": keys,
            "smiles": [key_info[k][0] for k in keys],
            "formula": [key_info[k][1] for k in keys],
            "mass": np.array([key_info[k][2] for k in keys], dtype=np.float64),
            "split": splits,
        }
    )
    # Zero-leakage sanity check!
    tr_keys = set(mol_df.loc[mol_df["split"] == "train", "key"])
    assert len(tr_keys & val1000_keys) == 0, "LEAKAGE: val1000 in train!"
    assert len(tr_keys & blind_keys) == 0, "LEAKAGE: blind_panel in train!"

    n_packed = (MULTI_FP_BITS + 7) // 8
    fp_packed = np.empty((len(keys), n_packed), dtype=np.uint8)
    form_targets = np.empty((len(keys), 11), dtype=np.float32)
    for i, k in enumerate(keys):
        fp_packed[i] = np.frombuffer(key_info[k][3], dtype=np.uint8)
        form_targets[i] = parse_formula_targets_11(key_info[k][1])

    mol_df.to_parquet(OUT_DIR / "molecules.parquet", index=False)
    np.save(OUT_DIR / "fp_packed.npy", fp_packed)
    np.save(OUT_DIR / "formula_targets.npy", form_targets)
    split_counts = mol_df["split"].value_counts().to_dict()
    print(f"  Saved molecules ({len(mol_df):,}), fp_packed {fp_packed.shape}, split={split_counts}", flush=True)
    del key_info, fp_packed, form_targets

    # Pass 3: Stream train.parquet spectra -> exact float64 peaks_mz.bin + float32 peaks_it.bin + meta.bin!
    t_sp = time.time()
    pf = pq.ParquetFile(TRAIN_PARQUET)
    cols = [
        "normalized_smiles",
        "precursor_mz",
        "adduct",
        "ionization_mode",
        "collision_energy_ev",
        "base_peak_intensity",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "ingest_lib",
        "instrument_type",
        "num_peaks",
    ]
    f_mz = open(OUT_DIR / "peaks_mz.bin", "wb")
    f_it = open(OUT_DIR / "peaks_it.bin", "wb")
    f_mt = open(OUT_DIR / "meta.bin", "wb")
    f_pr = open(OUT_DIR / "prec_mz.bin", "wb")

    all_mid = []
    all_len = []
    all_add = []
    all_lib = []
    all_tims = []
    total_in = 0
    total_kept = 0
    adduct_known = 0

    try:
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for bi, batch in enumerate(pf.iter_batches(batch_size=65536, columns=cols)):
                df = batch.to_pandas()
                total_in += len(df)
                # Fast pre-filter num_peaks >= MIN_PEAKS and valid molecule key
                keys_s = df["normalized_smiles"].astype(str).map(raw_to_key)
                mids = keys_s.map(key_to_idx)
                ok = mids.notna() & (df["num_peaks"].fillna(0) >= MIN_PEAKS) & np.isfinite(df["precursor_mz"].fillna(-1)) & (df["precursor_mz"].fillna(-1) > 20.0)
                df = df.loc[ok].reset_index(drop=True)
                if len(df) == 0:
                    continue
                mid_arr = mids.loc[ok].to_numpy(dtype=np.int32)
                lib_arr = df["ingest_lib"].fillna("unknown").astype(str).map(lib_to_id).fillna(0).to_numpy(dtype=np.int8)
                tims_arr = df["instrument_type"].fillna("").astype(str).str.lower().str.contains("tims").to_numpy(dtype=np.int8)
                mzs_col = df["ms2_mzs"].tolist()
                its_col = df["ms2_normalized_intensities"].tolist()
                precs_col = df["precursor_mz"].to_numpy(dtype=np.float64)
                adds_col = df["adduct"].fillna("").astype(str).tolist()
                modes_col = df["ionization_mode"].fillna("").astype(str).tolist()
                ces_col = df["collision_energy_ev"].tolist()
                bpis_col = df["base_peak_intensity"].to_numpy(dtype=np.float64)

                # Split into N_WORKERS subchunks
                sub_sz = max(512, (len(df) + N_WORKERS - 1) // N_WORKERS)
                jobs = []
                for st in range(0, len(df), sub_sz):
                    ed = min(len(df), st + sub_sz)
                    jobs.append((
                        mid_arr[st:ed],
                        mzs_col[st:ed],
                        its_col[st:ed],
                        precs_col[st:ed],
                        adds_col[st:ed],
                        modes_col[st:ed],
                        ces_col[st:ed],
                        bpis_col[st:ed],
                        lib_arr[st:ed],
                        tims_arr[st:ed],
                    ))
                for mz_o, it_o, mt_o, pr_o, mi_o, ln_o, ad_o, lb_o, tm_o in ex.map(_process_spec_chunk, jobs):
                    if len(mi_o) == 0:
                        continue
                    mz_o.tofile(f_mz)
                    it_o.tofile(f_it)
                    mt_o.tofile(f_mt)
                    pr_o.tofile(f_pr)
                    all_mid.append(mi_o)
                    all_len.append(ln_o)
                    all_add.append(ad_o)
                    all_lib.append(lb_o)
                    all_tims.append(tm_o)
                    total_kept += len(mi_o)
                    adduct_known += int((ad_o > 0).sum())
                if (bi + 1) % 5 == 0 or total_in >= pf.metadata.num_rows:
                    print(
                        f"  [spectra] batch {bi+1} in={total_in:,} kept={total_kept:,} "
                        f"adduct_cov={100*adduct_known/max(total_kept,1):.3f}% ({time.time()-t_sp:.1f}s)",
                        flush=True,
                    )
    finally:
        f_mz.close()
        f_it.close()
        f_mt.close()
        f_pr.close()

    mol_idx_all = np.concatenate(all_mid)
    lengths_all = np.concatenate(all_len)
    adduct_all = np.concatenate(all_add)
    lib_all = np.concatenate(all_lib)
    tims_all = np.concatenate(all_tims)
    np.savez(
        OUT_DIR / "spec_idx.npz",
        mol_idx=mol_idx_all,
        lengths=lengths_all,
        adduct_id=adduct_all,
        lib_id=lib_all,
        is_tims=tims_all,
    )

    # Also verify every train/val1000/blind split spectrum counts & zero overlap!
    mol_splits = mol_df["split"].to_numpy()
    spec_splits = mol_splits[mol_idx_all]
    spec_split_counts = {
        s: int((spec_splits == s).sum()) for s in ("train", "val1000", "blind_holdout")
    }
    audit = {
        "n_spectra": int(total_kept),
        "n_input_rows": int(total_in),
        "n_molecules": int(len(mol_df)),
        "invalid_smiles": int(invalid_smis),
        "max_peaks": MAX_PEAKS,
        "meta_dim": META_DIM,
        "fp_bits": MULTI_FP_BITS,
        "lib_vocab": lib_vocab,
        "adduct_29_coverage": round(float(adduct_known / max(total_kept, 1)), 6),
        "tims_fraction": round(float(tims_all.mean()), 5),
        "mol_split_counts": split_counts,
        "spec_split_counts": spec_split_counts,
        "nist_rows": 0,
        "leakage_train_vs_val1000": 0,
        "leakage_train_vs_blind_cv3": 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== S19-H1P CACHE BUILD COMPLETE ===", flush=True)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
