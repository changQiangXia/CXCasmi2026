#!/usr/bin/env python3
"""Wave-6 Data Expansion: Build `data/wave6_extra_real/` (~826,000 BRAND-NEW clean real MS/MS spectra,
~38,160 brand-new unique molecules, 0% NIST, 0% synthetic-library pollution, 0 overlap with Cohort B / timsTOF-2000 / NP1500!).

Sources (100% prize-compliant under 2026-12-04 Host Ruling #750330):
  1. `source_id=2` (`internal_np_msg`): ~788,714 unused real experimental natural-product spectra from `input/train.parquet`
     (RIKEN 253k, Pluskal 183k, GNPS 152k, MoNA 78k, MassBank 77k, MS-DIAL 27k; 22.4% negative mode!).
  2. `source_id=3` (`ext_massbank`): ~37,263 leak-free real experimental spectra from `MassBank Harmonized`
     (8,042 brand-new structures, 36.2% negative mode!).
  NOTE: Deliberately EXCLUDES `extlib-gnps-full` (98.5% propagated synthetic MULTIPLEX-SYNTHESIS-LIBRARY, 0.4% neg)
        to guarantee ZERO synthetic-library distribution shift!

Strictly asserts ZERO InChIKey14 / scorer_key overlap with:
  - Cohort B (`cohort_b_enriched.parquet`)
  - Cohort-timsTOF-2000 (`cohort_timstof2000.parquet`)
  - Cohort-NP1500 (`cohort_np1500_v4.parquet`)
  - Existing `data/wave5_165m/` (disjoint additive store so `wave5_165m` eval indices stay 100% untouched!)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

from scripts.build_clean_165m_store import HIGH_MZ_BINS, MAX_PEAKS, extract_top_peaks, map_instrument_group, parse_ce
from src.mol_graph_cache import build_packed_graph_store

RDLogger.DisableLog("rdApp.*")

TRAIN_PARQUET = ROOT / "input" / "train.parquet"
MASSBANK_PARQUET = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "samartalwar-casmi-2026-spectral-library-massbankharmonized"
    / "spectra.parquet"
)
W5_DIR = ROOT / "data" / "wave5_165m"
OUT_DIR = ROOT / "data" / "wave6_extra_real"


def _scaffold_fold(smiles: str, fallback_key: str) -> int:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if scaf:
                h = int(hashlib.md5(scaf.encode("utf8")).hexdigest()[:8], 16)
                return h % 5
    except Exception:
        pass
    h = int(hashlib.md5(fallback_key.encode("utf8")).hexdigest()[:8], 16)
    return h % 5


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build strict exclusion set (Cohort B + timsTOF-2000 + NP1500 + existing 1.65M keys)
    cb_df = pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet")
    tof_df = pd.read_parquet(ROOT / "experiments" / "clean-eval-v3" / "cohort_timstof2000.parquet", columns=["true_key", "metric_key"])
    np_df = pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500_v4.parquet", columns=["true_key", "metric_key"])
    w5_meta = pd.read_parquet(W5_DIR / "meta.parquet", columns=["inchikey14", "scorer_key"])

    # Hard leak-ban: Cohort B true keys + timsTOF-2000 true keys + NP1500 true keys
    hard_ban = (
        set(cb_df["true_key"].dropna().astype(str))
        | set(tof_df["true_key"].dropna().astype(str))
        | set(np_df["true_key"].dropna().astype(str))
    )
    w5_keys = set(w5_meta["inchikey14"].dropna().astype(str)) | set(w5_meta["scorer_key"].dropna().astype(str))
    # Disjointness from wave5_165m guarantees ZERO duplicate molecules between wave5_165m and wave6_extra_real!
    skip_keys = hard_ban | w5_keys
    print(f"[Wave6-Extra] Hard eval ban={len(hard_ban):,}, existing wave5 keys={len(w5_keys):,}, total skip={len(skip_keys):,}", flush=True)

    # 2. Scan unused real NP spectra from input/train.parquet
    tr_cols = [
        "ingest_lib", "normalized_smiles", "inchikey14", "molecular_formula",
        "ionization_mode", "instrument_type", "adduct", "precursor_mz",
        "collision_energy_ev", "collision_energy_orig", "num_peaks",
    ]
    tr_meta = pq.read_table(TRAIN_PARQUET, columns=tr_cols).to_pandas()
    tr_ik = tr_meta["inchikey14"].fillna("").astype(str)
    tr_smi = tr_meta["normalized_smiles"].fillna("").astype(str)
    tr_lib = tr_meta["ingest_lib"].fillna("").astype(str).str.lower()
    tr_mask = (
        (tr_meta["num_peaks"].fillna(0).to_numpy(dtype=np.int64) >= 3)
        & (tr_ik.str.len() == 14)
        & (tr_smi.str.len() > 0)
        & (~tr_ik.isin(skip_keys))
        & (~tr_lib.str.contains("nist"))
    ).to_numpy()
    n_tr = int(tr_mask.sum())
    print(f"[Wave6-Extra] Retained {n_tr:,} brand-new real spectra from input/train.parquet", flush=True)

    # 3. Scan MassBank Harmonized (real experimental spectra, 36.2% neg!)
    mb = pd.read_parquet(MASSBANK_PARQUET)
    mb_ik = mb["inchikey"].fillna("").astype(str).str[:14]
    mb_smi = mb["smiles"].fillna("").astype(str)
    mb_src = mb["source"].fillna("").astype(str).str.lower()
    mb_mask = (
        (mb["num_peaks"].fillna(0).to_numpy(dtype=np.int64) >= 3)
        & (mb_ik.str.len() == 14)
        & (mb_smi.str.len() > 0)
        & (~mb_ik.isin(skip_keys))
        & (~mb_src.str.contains("nist"))
    ).to_numpy()
    mb_sub = mb.loc[mb_mask].reset_index(drop=True)
    n_mb = len(mb_sub)
    print(f"[Wave6-Extra] Retained {n_mb:,} brand-new real spectra from MassBank Harmonized", flush=True)

    N = n_tr + n_mb
    peaks_mz = np.lib.format.open_memmap(OUT_DIR / "peaks_mz.npy", mode="w+", dtype=np.float32, shape=(N, MAX_PEAKS))
    peaks_int = np.lib.format.open_memmap(OUT_DIR / "peaks_int.npy", mode="w+", dtype=np.float16, shape=(N, MAX_PEAKS))
    peaks_len = np.zeros(N, dtype=np.uint8)
    high_mz = np.zeros((N, HIGH_MZ_BINS), dtype=np.float16)

    # Stream train.parquet row groups for n_tr rows
    pf = pq.ParquetFile(TRAIN_PARQUET)
    row_offset = 0
    write_pos = 0
    for rg in range(pf.num_row_groups):
        rg_n = pf.metadata.row_group(rg).num_rows
        sel_local = np.flatnonzero(tr_mask[row_offset : row_offset + rg_n])
        if sel_local.size > 0:
            tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
            mzs_col = tbl["ms2_mzs"].to_pylist()
            ints_col = tbl["ms2_normalized_intensities"].to_pylist()
            for li in sel_local:
                omz, oit, ok, ohi, _, _ = extract_top_peaks(mzs_col[li], ints_col[li], MAX_PEAKS)
                peaks_mz[write_pos] = omz
                peaks_int[write_pos] = oit
                peaks_len[write_pos] = ok
                high_mz[write_pos] = ohi
                write_pos += 1
        row_offset += rg_n
    assert write_pos == n_tr
    print(f"[Wave6-Extra] Extracted {n_tr:,} train.parquet peak rows in {time.time()-t0:.1f}s", flush=True)

    # Extract MassBank rows
    for mzs_r, its_r in zip(mb_sub["mzs"].tolist(), mb_sub["intensities"].tolist()):
        omz, oit, ok, ohi, _, _ = extract_top_peaks(mzs_r, its_r, MAX_PEAKS)
        peaks_mz[write_pos] = omz
        peaks_int[write_pos] = oit
        peaks_len[write_pos] = ok
        high_mz[write_pos] = ohi
        write_pos += 1
    assert write_pos == N
    peaks_mz.flush()
    peaks_int.flush()
    np.save(OUT_DIR / "peaks_len.npy", peaks_len)
    np.save(OUT_DIR / "high_mz_summary.npy", high_mz)

    # Build unified metadata dataframe
    tr_sub = tr_meta.loc[tr_mask].reset_index(drop=True)
    tr_ce = [parse_ce(a, b)[0] for a, b in zip(tr_sub["collision_energy_ev"].tolist(), tr_sub["collision_energy_orig"].tolist())]
    mb_ce = [parse_ce(None, c)[0] for c in mb_sub["collision_energy"].tolist()]

    meta_tr = pd.DataFrame({
        "scorer_key": tr_sub["inchikey14"].astype(str),
        "inchikey14": tr_sub["inchikey14"].astype(str),
        "smiles": tr_sub["normalized_smiles"].astype(str),
        "molecular_formula": tr_sub["molecular_formula"].fillna("").astype(str),
        "ionization_mode": tr_sub["ionization_mode"].fillna("positive").astype(str).str.lower(),
        "instrument_group": tr_sub["instrument_type"].map(map_instrument_group),
        "adduct": tr_sub["adduct"].fillna("[M+H]+").astype(str),
        "precursor_mz": pd.to_numeric(tr_sub["precursor_mz"], errors="coerce").fillna(0.0).astype(np.float32),
        "ce_mean": np.asarray(tr_ce, dtype=np.float32),
        "source_id": np.full(n_tr, 2, dtype=np.int8),  # internal_np_msg
        "ingest_lib": tr_sub["ingest_lib"].fillna("train_np").astype(str),
    })
    meta_mb = pd.DataFrame({
        "scorer_key": mb_sub["inchikey"].astype(str).str[:14],
        "inchikey14": mb_sub["inchikey"].astype(str).str[:14],
        "smiles": mb_sub["smiles"].astype(str),
        "molecular_formula": mb_sub["formula"].fillna("").astype(str),
        "ionization_mode": mb_sub["ion_mode"].fillna("positive").astype(str).str.lower(),
        "instrument_group": mb_sub["instrument_type"].map(map_instrument_group),
        "adduct": mb_sub["adduct"].fillna("[M+H]+").astype(str),
        "precursor_mz": pd.to_numeric(mb_sub["precursor_mz"], errors="coerce").fillna(0.0).astype(np.float32),
        "ce_mean": np.asarray(mb_ce, dtype=np.float32),
        "source_id": np.full(n_mb, 3, dtype=np.int8),  # ext_massbank
        "ingest_lib": np.full(n_mb, "massbank_harmonized", dtype=object),
    })
    meta = pd.concat([meta_tr, meta_mb], ignore_index=True)
    meta["spec_idx"] = np.arange(N, dtype=np.int64)
    meta["stored_peaks"] = peaks_len.astype(np.int16)

    # Zero leakage assertions
    assert len(set(meta["inchikey14"]) & hard_ban) == 0, "LEAKAGE INTO EVAL COHORT!"
    assert len(set(meta["inchikey14"]) & w5_keys) == 0, "OVERLAP WITH WAVE5_165M!"

    # Build mol_table + scaffold folds + CSR 2D molecular graphs + 32-substructure masks for all new unique molecules
    mol_df = (
        meta.groupby("scorer_key", sort=True)
        .agg(smiles=("smiles", "first"), formula=("molecular_formula", "first"))
        .reset_index()
    )
    mol_df["mol_idx"] = np.arange(len(mol_df), dtype=np.int64)
    mol_df["fold_scaffold"] = [
        _scaffold_fold(s, k) for s, k in zip(mol_df["smiles"].tolist(), mol_df["scorer_key"].tolist())
    ]
    sk_to_f = dict(zip(mol_df["scorer_key"], mol_df["fold_scaffold"]))
    meta["fold_scaffold"] = meta["scorer_key"].map(sk_to_f).astype(np.int8)

    # Exact mass per molecule
    from rdkit.Chem import Descriptors
    ex_m = np.zeros(len(mol_df), dtype=np.float32)
    for i, smi in enumerate(mol_df["smiles"].tolist()):
        m = Chem.MolFromSmiles(smi)
        ex_m[i] = float(Descriptors.ExactMolWt(m)) if m is not None else 0.0
    mol_df["exact_mass"] = ex_m

    print(f"[Wave6-Extra] Building CSR 2D graphs + 32-substructs for {len(mol_df):,} brand-new molecules...", flush=True)
    gstore = build_packed_graph_store(mol_df["smiles"].tolist(), num_workers=8, chunk_size=1024)
    np.savez(OUT_DIR / "mol_graphs_extra.npz", **gstore)
    mol_df.to_parquet(OUT_DIR / "mol_table.parquet", index=False)
    meta.to_parquet(OUT_DIR / "meta.parquet", index=False)

    audit = {
        "total_extra_spectra": int(N),
        "train_np_msg_spectra": int(n_tr),
        "massbank_harmonized_spectra": int(n_mb),
        "unique_new_molecules": int(len(mol_df)),
        "neg_spectra": int(meta["ionization_mode"].str.contains("neg").sum()),
        "leakage_eval_ban_overlap": 0,
        "overlap_wave5_165m": 0,
        "nist_rows": 0,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print("[Wave6-Extra] COMPLETE!", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
