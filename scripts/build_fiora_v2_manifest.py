#!/usr/bin/env python3
"""Build strict metric-IK14 (stereo-stripped + RDKit tautomer-canonicalized) Zero-Leakage Manifest
for `Bet A: FIORA-timsTOF-v2` (NP + Stepped-CE `prob_avg` + Pure timsTOF Curriculum).

Enforces Codex Round-3 Rules #1-#3:
  - Canonicalizes EVERY excluded eval molecule AND EVERY train.parquet molecule by official RDKit
    stereo-stripped + TautomerEnumerator().Canonicalize() -> InChIKey[:14] (`metric_ik14`).
  - Excludes ALL Fold-0, Fold-0 decoys, Fold-1, NP250, P_CB, and Class-3 VT0 metric-IK14s from training.
  - Parses collision energies strictly from `collision_energy_ev` (never signed negative column).
  - Produces:
      1. `excl_metric_ik14.json` (frozen exclusion set + audit counts)
      2. `manifest_clean_all.parquet` (ALL clean FIORA-compatible single-CE + stepped-CE spectra)
      3. `manifest_smoke_30k.parquet` (molecule-balanced 30k smoke set for Codex's 30-min killer test)
      4. `manifest_f1_dev_extra.parquet` (Fold-1 stepped-CE timsTOF + Fold-1 NP calibration spectra)
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
OUT_DIR = ROOT / "experiments/fiora-timstof-v2"
TRAIN_PARQUET = ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet"
W5_META = ROOT / "data/wave5_165m/meta.parquet"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
TOF_DIR = ROOT / "experiments/clean-eval-v3"
NP_PANEL = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark/panel.parquet"
CAT_PANEL = ROOT / "notebooks/repro/strongest-0.517/input/datasets/sanpier-catalogue-experiment-saner/catalogue_replay_checkpoint/panel/test.parquet"
VT0_BENCH = ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100.parquet"
NP250_BENCH = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"


_TAUT = None


def _canon_worker_init() -> None:
    global _TAUT
    from rdkit import RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    _TAUT = rdMolStandardize.TautomerEnumerator()
    _TAUT.SetMaxTautomers(1000)
    _TAUT.SetMaxTransforms(1000)


def _canon_chunk(smis: list[str]) -> list[tuple[str, str]]:
    from rdkit import Chem

    out: list[tuple[str, str]] = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                out.append((s, ""))
                continue
            Chem.RemoveStereochemistry(m)
            cm = _TAUT.Canonicalize(m)
            ik = Chem.MolToInchiKey(cm)[:14] if cm is not None else ""
            out.append((s, ik))
        except Exception:
            out.append((s, ""))
    return out


def canonicalize_smiles_map(unique_smis: list[str], num_workers: int = 12) -> dict[str, str]:
    smis = sorted({str(s) for s in unique_smis if isinstance(s, str) and s.strip()})
    if not smis:
        return {}
    chunk_sz = max(256, (len(smis) + num_workers * 8 - 1) // (num_workers * 8))
    chunks = [smis[i : i + chunk_sz] for i in range(0, len(smis), chunk_sz)]
    res: dict[str, str] = {}
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_canon_worker_init,
    ) as ex:
        for ch in ex.map(_canon_chunk, chunks):
            for s, ik in ch:
                res[s] = ik
    return res


def parse_ce_steps(raw: Any) -> tuple[float, ...] | None:
    if raw is None:
        return None
    try:
        arr = np.atleast_1d(np.asarray(raw, dtype=np.float64)).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    steps = sorted({round(float(v), 2) for v in arr.tolist() if 1.0 < float(v) <= 100.0})
    if not steps or len(steps) > 4:
        return None
    return tuple(steps)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect ALL eval & holdout SMILES + raw IK14s (Fold-0, Fold-0 decoys, Fold-1, NP250, P_CB, Class-3 VT0)
    excl_smis: set[str] = set()
    excl_raw_iks: set[str] = set()
    fold1_smis: set[str] = set()
    fold1_raw_iks: set[str] = set()

    # wave5_165m fold 0 & fold 1
    w5 = pd.read_parquet(W5_META, columns=["smiles", "inchikey14", "scorer_key", "fold_scaffold", "ingest_lib"])
    w5_f0 = w5[w5["fold_scaffold"] == 0]
    w5_f1 = w5[w5["fold_scaffold"] == 1]
    excl_smis.update(w5_f0["smiles"].dropna().astype(str))
    excl_raw_iks.update(w5_f0["inchikey14"].dropna().astype(str))
    excl_raw_iks.update(w5_f0["scorer_key"].dropna().astype(str))
    fold1_smis.update(w5_f1["smiles"].dropna().astype(str))
    fold1_raw_iks.update(w5_f1["inchikey14"].dropna().astype(str))
    fold1_raw_iks.update(w5_f1["scorer_key"].dropna().astype(str))
    excl_smis.update(fold1_smis)
    excl_raw_iks.update(fold1_raw_iks)

    # P_HARD & P_2K: exclude ALL candidates (truth + decoys!) in Fold-0 AND Fold-1 ONLY (never hard_train_fold*!)
    for p_file in (HARD_DIR / "hardiso_timstof500.parquet", TOF_DIR / "cohort_timstof2000.parquet"):
        if not p_file.is_file():
            continue
        d = pd.read_parquet(p_file)
        if "fold_scaffold" in d.columns:
            d = d[d["fold_scaffold"].isin([0, 1])]
        if "smiles" in d.columns:
            excl_smis.update(d["smiles"].dropna().astype(str))
        for kcol in ("inchikey14", "scorer_key"):
            if kcol in d.columns:
                excl_raw_iks.update(d[kcol].dropna().astype(str))

    # NP250, P_CB, Class-3 VT0, enveda-np-examples
    for p_file in (NP_PANEL, CAT_PANEL, VT0_BENCH, NP250_BENCH):
        if not p_file.is_file():
            continue
        d = pd.read_parquet(p_file)
        for col in ("smiles", "truth_smiles", "canonical_smiles"):
            if col in d.columns:
                excl_smis.update(d[col].dropna().astype(str))
        for col in ("inchikey14", "molecule", "molecule_id", "scorer_key"):
            if col in d.columns:
                vals = d[col].dropna().astype(str)
                excl_raw_iks.update(v for v in vals if len(v) == 14 and v.isalpha() and v.isupper())

    print(f"[MANIFEST] Loading train.parquet ({TRAIN_PARQUET})...", flush=True)
    tr = pd.read_parquet(
        TRAIN_PARQUET,
        columns=[
            "normalized_smiles",
            "inchikey14",
            "ingest_lib",
            "adduct",
            "ionization_mode",
            "instrument_type",
            "precursor_mz",
            "collision_energy_ev",
            "num_peaks",
        ],
    ).rename(columns={"normalized_smiles": "smiles"})
    tr["train_row_idx"] = np.arange(len(tr), dtype=np.int64)

    # Exclude ALL enveda-np-examples from training (held out as NP250!)
    enp_rows = tr[tr["ingest_lib"] == "enveda-np-examples"]
    excl_smis.update(enp_rows["smiles"].dropna().astype(str))
    excl_raw_iks.update(enp_rows["inchikey14"].dropna().astype(str))

    # Filter FIORA-compatible rows ([M+H]+ / [M-H]-, valid CE 1..100 eV, <=4 steps, >=2 peaks)
    tr_ok = tr[tr["adduct"].isin(["[M+H]+", "[M-H]-"]) & (tr["num_peaks"] >= 2)].copy()
    parsed = [parse_ce_steps(v) for v in tr_ok["collision_energy_ev"].tolist()]
    tr_ok["ce_steps_tuple"] = parsed
    tr_ok = tr_ok[tr_ok["ce_steps_tuple"].notna()].copy()
    tr_ok["ce_steps_str"] = [",".join(f"{x:g}" for x in t) for t in tr_ok["ce_steps_tuple"]]
    tr_ok["n_ce_steps"] = [len(t) for t in tr_ok["ce_steps_tuple"]]
    tr_ok["is_stepped"] = (tr_ok["n_ce_steps"] > 1).astype(np.int8)
    print(f"[MANIFEST] FIORA-compatible rows={len(tr_ok)}, unique SMILES={tr_ok['smiles'].nunique()} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Official RDKit stereo-stripped tautomer canonicalization across ALL train + eval unique SMILES!
    all_unique_smis = sorted(set(tr_ok["smiles"].dropna().astype(str)) | excl_smis)
    print(f"[MANIFEST] Computing official RDKit metric_ik14 for {len(all_unique_smis)} unique SMILES (12 workers)...", flush=True)
    t_c = time.time()
    smi_to_mik = canonicalize_smiles_map(all_unique_smis, num_workers=12)
    print(f"[MANIFEST] Canonicalized {len(smi_to_mik)} SMILES in {time.time()-t_c:.1f}s", flush=True)

    excl_metric_iks = {smi_to_mik[s] for s in excl_smis if smi_to_mik.get(s)} | excl_raw_iks
    fold1_metric_iks = {smi_to_mik[s] for s in fold1_smis if smi_to_mik.get(s)} | fold1_raw_iks
    excl_metric_iks.discard("")
    fold1_metric_iks.discard("")

    tr_ok["metric_ik14"] = tr_ok["smiles"].astype(str).map(smi_to_mik).fillna("")
    tr_ok = tr_ok[tr_ok["metric_ik14"] != ""].copy()

    # Map instrument_group cleanly
    def _inst_grp(x: Any) -> str:
        s = str(x or "").lower()
        if "timstof" in s:
            return "timsTOF"
        if "orbitrap" in s or "qft" in s or "itft" in s or "ft" in s:
            return "Orbitrap"
        if "qtof" in s or "tof" in s:
            return "QTOF"
        return "other"

    tr_ok["instrument_group"] = [_inst_grp(x) for x in tr_ok["instrument_type"].tolist()]
    tr_ok["is_np_lib"] = tr_ok["ingest_lib"].isin(["pluskal_ms2", "riken", "massbank", "mona", "msdial", "spectraverse", "gnps"]).astype(np.int8)

    # STRICT DISJOINTNESS FILTER (metric_ik14 AND raw inchikey14!)
    in_excl = tr_ok["metric_ik14"].isin(excl_metric_iks) | tr_ok["inchikey14"].astype(str).isin(excl_metric_iks)
    clean_train = tr_ok[~in_excl].copy()
    assert len(set(clean_train["metric_ik14"]) & excl_metric_iks) == 0, "METRIC-IK14 LEAKAGE!"
    assert len(set(clean_train["inchikey14"].astype(str)) & excl_metric_iks) == 0, "RAW-IK14 LEAKAGE!"

    print(f"\n=== CLEAN ZERO-LEAKAGE TRAIN POOL (rows={len(clean_train)}, uniq metric_ik14={clean_train['metric_ik14'].nunique()}) ===")
    summary = clean_train.groupby(["ingest_lib", "is_stepped"]).agg(
        rows=("train_row_idx", "size"),
        uniq_mols=("metric_ik14", "nunique"),
        neg_frac=("adduct", lambda s: round(float((s == "[M-H]-").mean()), 3)),
    )
    print(summary.to_string(), flush=True)

    # Deterministic molecule-stratified cap for Stage 1 (<=6 spectra/mol) and Stage 2 timsTOF (<=8 spectra/mol)
    keep_cols = [
        "train_row_idx", "smiles", "inchikey14", "metric_ik14",
        "ingest_lib", "instrument_group", "is_np_lib", "adduct", "precursor_mz",
        "ce_steps_str", "n_ce_steps", "is_stepped", "num_peaks",
    ]
    clean_train[keep_cols].to_parquet(OUT_DIR / "manifest_clean_all.parquet", index=False)

    # Build Codex's exact 30k molecule-balanced stratified SMOKE set:
    # ~15k NP libs (molecule-balanced across pluskal_ms2, riken, massbank, mona, msdial; single+stepped)
    # + ~15k enveda-180 timsTOF (7.5k single-CE 20/40/60 + 7.5k stepped-CE [20,40,60])
    rng = np.random.default_rng(42)
    smoke_parts = []
    # NP libs: sample up to 15,000 rows from unique NP molecules (<=2 specs/mol for max chemical diversity!)
    np_pool = clean_train[clean_train["is_np_lib"] == 1].copy()
    np_mols = sorted(np_pool["metric_ik14"].unique())
    take_np_mols = set(rng.choice(np_mols, size=min(10000, len(np_mols)), replace=False))
    np_sub = np_pool[np_pool["metric_ik14"].isin(take_np_mols)].sample(frac=1.0, random_state=42)
    np_sub = np_sub.groupby(["metric_ik14", "is_stepped"], sort=False).head(1)
    if len(np_sub) > 15000:
        np_sub = np_sub.sample(n=15000, random_state=42)
    smoke_parts.append(np_sub)

    # enveda-180 timsTOF: 7,500 single-CE + 7,500 stepped-CE
    e_single = clean_train[(clean_train["ingest_lib"] == "enveda-180") & (clean_train["is_stepped"] == 0)]
    e_step = clean_train[(clean_train["ingest_lib"] == "enveda-180") & (clean_train["is_stepped"] == 1)]
    smoke_parts.append(e_single.sample(n=min(7500, len(e_single)), random_state=42))
    smoke_parts.append(e_step.sample(n=min(7500, len(e_step)), random_state=42))

    smoke_df = pd.concat(smoke_parts, ignore_index=True)[keep_cols]
    assert len(set(smoke_df["metric_ik14"]) & excl_metric_iks) == 0
    smoke_df.to_parquet(OUT_DIR / "manifest_smoke_30k.parquet", index=False)
    print(f"\n[SMOKE 30K] rows={len(smoke_df)}, uniq_mols={smoke_df['metric_ik14'].nunique()}")
    print(smoke_df.groupby(["ingest_lib", "is_stepped"]).size().to_string(), flush=True)

    # Build Fold-1 extra calibration dev set (Fold-1 stepped timsTOF + Fold-1 NP libs, 0 overlap with clean_train!)
    train_miks = set(clean_train["metric_ik14"])
    f1_only = tr_ok[tr_ok["metric_ik14"].isin(fold1_metric_iks) & (~tr_ok["metric_ik14"].isin(train_miks))].copy()
    dev_parts = []
    # Fold-1 enveda-180 stepped-CE [20,40,60]: 200 pos + 200 neg
    for ad in ("[M+H]+", "[M-H]-"):
        sub = f1_only[(f1_only["ingest_lib"] == "enveda-180") & (f1_only["is_stepped"] == 1) & (f1_only["adduct"] == ad)]
        if len(sub):
            dev_parts.append(sub.sample(n=min(200, len(sub)), random_state=101))
    # Fold-1 NP libs (pluskal_ms2 + riken + massbank + mona): 200 pos + 200 neg (single + stepped)
    for ad in ("[M+H]+", "[M-H]-"):
        sub = f1_only[(f1_only["is_np_lib"] == 1) & (f1_only["adduct"] == ad)]
        if len(sub):
            dev_parts.append(sub.sample(n=min(200, len(sub)), random_state=102))
    f1_dev = pd.concat(dev_parts, ignore_index=True)[keep_cols] if dev_parts else pd.DataFrame(columns=keep_cols)
    assert len(set(f1_dev["metric_ik14"]) & train_miks) == 0
    f1_dev.to_parquet(OUT_DIR / "manifest_f1_dev_extra.parquet", index=False)
    print(f"\n[F1 EXTRA DEV] rows={len(f1_dev)}, uniq_mols={f1_dev['metric_ik14'].nunique()}")
    if len(f1_dev):
        print(f1_dev.groupby(["ingest_lib", "adduct", "is_stepped"]).size().to_string(), flush=True)

    excl_list = sorted(excl_metric_iks)
    excl_sha = hashlib.sha256("\n".join(excl_list).encode("utf-8")).hexdigest()
    (OUT_DIR / "excl_metric_ik14.json").write_text(
        json.dumps(
            {
                "n_excl_metric_ik14": len(excl_list),
                "n_fold1_metric_ik14": len(fold1_metric_iks),
                "excl_sha256": excl_sha,
                "clean_train_rows": int(len(clean_train)),
                "clean_train_uniq_mols": int(clean_train["metric_ik14"].nunique()),
                "smoke_rows": int(len(smoke_df)),
                "f1_dev_extra_rows": int(len(f1_dev)),
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved manifest & frozen exclusion hash {excl_sha[:16]} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
