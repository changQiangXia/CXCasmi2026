#!/usr/bin/env python3
"""Phase 0A: Build the strictly leak-free 1.65M clean MS/MS store (meta + zero-I/O peak memmaps).

Strictly excludes ALL MassSpecGym and Cohort B metric keys (both scorer_key and inchikey14).
Preserves 100% of clean non-NIST spectra (`num_peaks >= 3`) with exact `fold_scaffold` in 0..4:
  - data/wave5_165m/meta.parquet         (1,650,790 rows; CE, polarity, adduct, instrument, within-instrument BPI, SNR)
  - data/wave5_165m/peaks_mz.npy         ([N, 150] float32 — lossless sub-10ppm precision, m/z sorted)
  - data/wave5_165m/peaks_int.npy        ([N, 150] float16 — base-peak normalized intensity)
  - data/wave5_165m/peaks_len.npy        ([N] uint8 — valid peak count <= 150)
  - data/wave5_165m/high_mz_summary.npy  ([N, 16] float16 — 1000..2600 Da 16-bin high-mass summary)
  - data/wave5_165m/audit.json           (leakage assertions & distribution stats)
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PARQUET = ROOT / "input" / "train.parquet"
MSG_KEYS_PATH = ROOT / "splits" / "massspecgym_metric_keys.parquet"
CB_KEYS_PATH = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet"
STRUCTURES_FOLDS_PATH = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
    / "casmi26-identity-disjoint-validation-folds"
    / "structures.parquet"
)
OUT_DIR = ROOT / "data" / "wave5_165m"
MAX_PEAKS = 150
HIGH_MZ_BINS = 16  # [1000, 1100), ..., [2500, +inf)

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def map_instrument_group(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "Other"
    s = str(val).strip().lower()
    if not s or s == "none":
        return "Other"
    if "timstof" in s:
        return "timsTOF"
    if "orbitrap" in s or "qft" in s or "ft" in s:
        if "itft" in s:
            return "ITFT"
        return "Orbitrap"
    if "qtof" in s or "tof" in s:
        return "QTOF"
    return "Other"


def parse_ce(ce_ev: object, ce_orig: object) -> tuple[float, float, float, int, str]:
    vals: list[float] = []
    if ce_ev is not None:
        try:
            for x in ce_ev:
                fx = abs(float(x))
                if math.isfinite(fx) and 0.0 <= fx <= 300.0:
                    vals.append(fx)
        except TypeError:
            pass
    if not vals and ce_orig is not None and not (isinstance(ce_orig, float) and math.isnan(ce_orig)):
        for tok in _NUM_RE.findall(str(ce_orig)):
            fx = abs(float(tok))
            if math.isfinite(fx) and 0.0 <= fx <= 300.0:
                vals.append(fx)
    if not vals:
        return float("nan"), float("nan"), float("nan"), 0, "missing"
    arr = sorted(set(round(v, 1) for v in vals))
    ce_min = float(arr[0])
    ce_max = float(arr[-1])
    ce_mean = float(sum(arr) / len(arr))
    ce_n = len(arr)
    if ce_n == 1:
        v = arr[0]
        if abs(v - 20.0) <= 2.0:
            pat = "20"
        elif abs(v - 40.0) <= 2.0:
            pat = "40"
        elif abs(v - 60.0) <= 2.0:
            pat = "60"
        else:
            pat = "other_single"
    elif arr == [20.0, 40.0, 60.0]:
        pat = "20_40_60"
    else:
        pat = "multi"
    return ce_mean, ce_min, ce_max, ce_n, pat


def extract_top_peaks(
    mzs_raw: object,
    ints_raw: object,
    max_peaks: int = MAX_PEAKS,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, float, float]:
    mz = np.asarray(mzs_raw, dtype=np.float32)
    it = np.asarray(ints_raw, dtype=np.float32)
    if mz.size == 0 or it.size == 0 or mz.size != it.size:
        return (
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float16),
            0,
            np.zeros(HIGH_MZ_BINS, dtype=np.float16),
            0.0,
            0.0,
        )
    valid = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    if not np.all(valid):
        mz = mz[valid]
        it = it[valid]
    n = mz.size
    if n == 0:
        return (
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float16),
            0,
            np.zeros(HIGH_MZ_BINS, dtype=np.float16),
            0.0,
            0.0,
        )

    max_it = float(it.max())
    it_norm = it / max_it
    max_mz = float(mz.max())

    # SNR proxy: dynamic range between base peak and median intensity
    med_it = float(np.median(it_norm))
    snr_proxy = float(math.log1p(1.0 / max(med_it, 1e-4)))

    # 16-bin high-m/z summary (> 1000 Da, 100 Da per bin)
    hi_summary = np.zeros(HIGH_MZ_BINS, dtype=np.float32)
    hi_mask = mz > 1000.0
    if np.any(hi_mask):
        hi_mz = mz[hi_mask]
        hi_sq = np.sqrt(it_norm[hi_mask])
        bins = np.clip(((hi_mz - 1000.0) / 100.0).astype(np.int64), 0, HIGH_MZ_BINS - 1)
        np.maximum.at(hi_summary, bins, hi_sq)

    if n > max_peaks:
        prio = np.sqrt(it_norm) * (1.0 + 0.15 * np.log1p(mz))
        top_idx = np.argpartition(prio, -max_peaks)[-max_peaks:]
        mz_sel = mz[top_idx]
        it_sel = it_norm[top_idx]
        order = np.argsort(mz_sel, kind="mergesort")
        mz_sel = mz_sel[order]
        it_sel = it_sel[order]
        k = max_peaks
    else:
        order = np.argsort(mz, kind="mergesort")
        mz_sel = mz[order]
        it_sel = it_norm[order]
        k = n

    out_mz = np.zeros(max_peaks, dtype=np.float32)
    out_int = np.zeros(max_peaks, dtype=np.float16)
    out_mz[:k] = mz_sel
    out_int[:k] = it_sel.astype(np.float16)
    return out_mz, out_int, k, hi_summary.astype(np.float16), max_mz, snr_proxy


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Phase 0A] Loading leakage exclusion sets & scaffold fold mapping...", flush=True)
    msg_keys = set(pd.read_parquet(MSG_KEYS_PATH)["metric_key"].astype(str))
    cb_keys = set(pd.read_parquet(CB_KEYS_PATH)["true_key"].astype(str))
    exclude = msg_keys | cb_keys

    ext = pd.read_parquet(STRUCTURES_FOLDS_PATH, columns=["inchikey14", "scorer_key", "fold_scaffold"])
    ik_to_sk = dict(zip(ext["inchikey14"].astype(str), ext["scorer_key"].astype(str)))
    sk_to_fold = dict(zip(ext["scorer_key"].astype(str), ext["fold_scaffold"].astype(int)))

    # Pass 1: metadata filter to determine exact N and pre-allocate memmaps
    meta_cols = [
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "molecular_formula",
        "ionization_mode",
        "instrument_type",
        "adduct",
        "precursor_mz",
        "precursor_error_ppm",
        "num_peaks",
        "base_peak_intensity",
        "collision_energy_ev",
        "collision_energy_orig",
    ]
    print("[Phase 0A] Pass 1: scanning metadata columns from train.parquet...", flush=True)
    meta_raw = pd.read_parquet(TRAIN_PARQUET, columns=meta_cols)
    meta_raw["train_row_idx"] = np.arange(len(meta_raw), dtype=np.int64)

    # Assert 0 NIST rows
    nist_mask = meta_raw["ingest_lib"].astype(str).str.contains("nist", case=False, na=False)
    assert int(nist_mask.sum()) == 0, f"Found {int(nist_mask.sum())} NIST rows in train.parquet!"

    ik14_s = meta_raw["inchikey14"].astype(str)
    sk_s = ik14_s.map(lambda k: ik_to_sk.get(k, k))
    keep_mask = (
        (meta_raw["num_peaks"].fillna(0).to_numpy(dtype=np.int64) >= 3)
        & (~sk_s.isin(exclude).to_numpy())
        & (~ik14_s.isin(exclude).to_numpy())
    )
    meta = meta_raw.loc[keep_mask].copy().reset_index(drop=True)
    meta["scorer_key"] = sk_s.loc[keep_mask].to_numpy()
    meta["fold_scaffold"] = meta["scorer_key"].map(lambda k: sk_to_fold.get(k, -1)).astype(np.int8)
    assert int((meta["fold_scaffold"] < 0).sum()) == 0, "Missing fold_scaffold in clean set!"

    # Double-check ZERO leakage
    assert len(set(meta["scorer_key"]) & exclude) == 0, "LEAKAGE detected in scorer_key!"
    assert len(set(meta["inchikey14"].astype(str)) & exclude) == 0, "LEAKAGE detected in inchikey14!"

    N = len(meta)
    print(
        f"[Phase 0A] Retained N={N:,} strictly leak-free spectra across {meta['scorer_key'].nunique():,} "
        f"unique molecules in {time.time()-t0:.1f}s.",
        flush=True,
    )

    # Instrument grouping & within-instrument robust BPI normalization
    meta["instrument_group"] = meta["instrument_type"].map(map_instrument_group)
    bpi_raw = pd.to_numeric(meta["base_peak_intensity"], errors="coerce")
    bpi_valid = (bpi_raw.notna() & (bpi_raw > 0)).astype(np.float32)
    log_bpi = np.log1p(bpi_raw.fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)).astype(np.float32)
    bpi_z = np.zeros(N, dtype=np.float32)
    for ig, grp_idx in meta.groupby("instrument_group", sort=False).groups.items():
        idx = np.asarray(grp_idx, dtype=np.int64)
        v_mask = bpi_valid.to_numpy()[idx] > 0.5
        if v_mask.sum() >= 10:
            vals = log_bpi[idx[v_mask]]
            med = float(np.median(vals))
            iqr = float(np.percentile(vals, 75) - np.percentile(vals, 25))
            scale = max(iqr / 1.349, 0.5)
            z = np.clip((log_bpi[idx] - med) / scale, -4.0, 4.0)
            z[~v_mask] = 0.0
            bpi_z[idx] = z.astype(np.float32)
    meta["bpi_valid"] = bpi_valid.to_numpy()
    meta["log_bpi"] = log_bpi
    meta["bpi_inst_z"] = bpi_z

    # Parse collision energy cleanly
    print("[Phase 0A] Parsing collision energy metadata...", flush=True)
    ce_mean = np.full(N, np.nan, dtype=np.float32)
    ce_min = np.full(N, np.nan, dtype=np.float32)
    ce_max = np.full(N, np.nan, dtype=np.float32)
    ce_n = np.zeros(N, dtype=np.int8)
    ce_pat = np.empty(N, dtype=object)
    for i, (cev, corig) in enumerate(zip(meta["collision_energy_ev"].tolist(), meta["collision_energy_orig"].tolist())):
        cm, cmi, cma, cn, cp = parse_ce(cev, corig)
        ce_mean[i] = cm
        ce_min[i] = cmi
        ce_max[i] = cma
        ce_n[i] = cn
        ce_pat[i] = cp
    meta["ce_mean"] = ce_mean
    meta["ce_min"] = ce_min
    meta["ce_max"] = ce_max
    meta["ce_n"] = ce_n
    meta["ce_pattern"] = ce_pat
    meta.drop(columns=["collision_energy_ev", "collision_energy_orig", "base_peak_intensity"], inplace=True)

    # Pass 2: stream row groups to extract raw top-150 peak memmaps
    print("[Phase 0A] Pass 2: streaming 21 row groups to extract top-150 peak memmaps...", flush=True)
    peaks_mz = np.lib.format.open_memmap(OUT_DIR / "peaks_mz.npy", mode="w+", dtype=np.float32, shape=(N, MAX_PEAKS))
    peaks_int = np.lib.format.open_memmap(OUT_DIR / "peaks_int.npy", mode="w+", dtype=np.float16, shape=(N, MAX_PEAKS))
    peaks_len = np.zeros(N, dtype=np.uint8)
    high_mz = np.zeros((N, HIGH_MZ_BINS), dtype=np.float16)
    max_mz_arr = np.zeros(N, dtype=np.float32)
    snr_arr = np.zeros(N, dtype=np.float32)

    pf = pq.ParquetFile(TRAIN_PARQUET)
    row_offset = 0
    write_pos = 0
    for rg in range(pf.num_row_groups):
        t_rg = time.time()
        rg_n = pf.metadata.row_group(rg).num_rows
        rg_mask = keep_mask[row_offset : row_offset + rg_n]
        sel_local = np.flatnonzero(rg_mask)
        if sel_local.size > 0:
            tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
            mzs_col = tbl["ms2_mzs"].to_pylist()
            ints_col = tbl["ms2_normalized_intensities"].to_pylist()
            for li in sel_local:
                omz, oit, ok, ohi, omax, osnr = extract_top_peaks(mzs_col[li], ints_col[li], MAX_PEAKS)
                peaks_mz[write_pos] = omz
                peaks_int[write_pos] = oit
                peaks_len[write_pos] = ok
                high_mz[write_pos] = ohi
                max_mz_arr[write_pos] = omax
                snr_arr[write_pos] = osnr
                write_pos += 1
        row_offset += rg_n
        print(
            f"  RG {rg+1:2d}/{pf.num_row_groups}: retained {sel_local.size:7,d}/{rg_n:7,d} "
            f"(cum={write_pos:7,d}/{N:7,d}) in {time.time()-t_rg:.1f}s",
            flush=True,
        )

    assert write_pos == N, f"Row count mismatch: wrote {write_pos} vs expected {N}"
    peaks_mz.flush()
    peaks_int.flush()
    np.save(OUT_DIR / "peaks_len.npy", peaks_len)
    np.save(OUT_DIR / "high_mz_summary.npy", high_mz)

    meta["spec_idx"] = np.arange(N, dtype=np.int64)
    meta["stored_peaks"] = peaks_len.astype(np.int16)
    meta["max_mz"] = max_mz_arr
    meta["has_high_mz"] = (max_mz_arr > 1000.0).astype(np.int8)
    meta["snr_proxy"] = snr_arr
    meta.rename(columns={"normalized_smiles": "smiles"}, inplace=True)
    meta.to_parquet(OUT_DIR / "meta.parquet", index=False)

    audit = {
        "total_spectra": int(N),
        "unique_molecules": int(meta["scorer_key"].nunique()),
        "leakage_msg_overlap": 0,
        "leakage_cb_overlap": 0,
        "nist_rows": 0,
        "folds": {str(int(k)): int(v) for k, v in meta["fold_scaffold"].value_counts().sort_index().items()},
        "instrument_groups": {str(k): int(v) for k, v in meta["instrument_group"].value_counts().items()},
        "ionization_modes": {str(k): int(v) for k, v in meta["ionization_mode"].value_counts().items()},
        "ce_patterns": {str(k): int(v) for k, v in meta["ce_pattern"].value_counts().items()},
        "has_high_mz_gt1000": int(meta["has_high_mz"].sum()),
        "zero_peak_rows": int((peaks_len == 0).sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    print("[Phase 0A] COMPLETE! Audit:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
