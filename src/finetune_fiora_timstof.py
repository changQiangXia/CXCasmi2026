#!/usr/bin/env python3
"""Codex Round-2 Locked `FIORA-timsTOF` Transfer-Learning Fine-Tuning Pipeline.

Strictly enforces every Round-2 Codex lock:
  - Folds 2–4 single-CE (`20`, `40`, `60` eV) ONLY for training (ALL 7,296 eval true keys excluded;
    optional `--exclude-fold0-decoys` flag for the mirrored cold-decoy counterfactual sidecar!).
  - Fold 1 ONLY for inner-dev calibration (1,200 stratified specs) & MRR checkpoint selection
    (`M_fold1 = (100 * M_PHARD_f1 + 400 * M_P2K_f1) / 500`). Fold 0 is NEVER loaded here!
  - Precomputed immutable pure-NumPy graph + canonical `+=` target cache (`num_peak_matches >= 2`,
    deduplicated on `(inchikey14, adduct, ce_int, peak_hash)`, deterministic stratified cap `<= 8`
    spectra/mol, zero random subsampling).
  - Pure FP32 (`allow_tf32=False`, zero autocast, zero scaler), effective batch size = 64,
    AdamW discriminative LRs (`2.5e-5` / `5.0e-5` / `1.0e-4`), `wd=1e-5` (0 on bias & LayerNorm),
    600-step linear warmup + cosine decay to `5e-6`, `grad_clip=1.0`, `dropout=0.25`, 5 epochs.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import (
    MODES,
    _clean_spectrum,
    _decode_sim_spectrum,
    _extract_compact_metabolite,
    ensure_fiora_imports,
    entropy_sim,
)
from fiora_timstof_core import (
    build_fiora_param_groups,
    canonical_peak_hash,
    extract_mol_training_record,
    graphwise_kl_loss,
    load_fiora_strict_for_training,
    match_spectrum_canonical,
    set_pure_fp32_determinism,
)

FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
SITE_DIR = ROOT / "experiments/pretrained-wheels-bench/fiora_site"
W5_DIR = ROOT / "data/wave5_165m"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
TOF_DIR = ROOT / "experiments/clean-eval-v3"


def collect_excluded_eval_true_keys() -> set[str]:
    excl: set[str] = set()
    for p in (
        ROOT / "experiments/clean-eval-v2/cohort_b_v4.parquet",
        ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500.parquet",
        ROOT / "experiments/hardiso-timstof500/hardiso_timstof500.parquet",
        ROOT / "experiments/clean-eval-v3/cohort_timstof2000.parquet",
        ROOT / "experiments/clean-eval-v2/cohort_np1500.parquet",
        ROOT / "experiments/clean-eval-v1/cohort_a_np250.parquet",
    ):
        if not p.is_file():
            continue
        df = pd.read_parquet(p)
        for col in ("true_key", "inchikey14", "scorer_key"):
            if col in df.columns:
                excl |= set(df[col].dropna().astype(str).str[:14])
        if "molecule_id" in df.columns:
            excl |= {m.replace("holdout_", "")[:14] for m in df["molecule_id"].dropna().astype(str)}
    return excl


def collect_fold0_decoy_keys() -> set[str]:
    decs: set[str] = set()
    for p in (
        HARD_DIR / "hardiso_timstof500.parquet",
        TOF_DIR / "cohort_timstof2000.parquet",
    ):
        df = pd.read_parquet(p)
        f0 = df[(df["fold"] == 0) & (df["label"] == 0)]
        decs |= set(f0["metric_key"].dropna().astype(str).str[:14])
    return decs


def _stratified_cap_per_mol(df: pd.DataFrame, max_per_mol: int = 8) -> pd.DataFrame:
    """Deterministic round-robin stratified cap across `(adduct, ce_pattern)` per `inchikey14`."""
    df = df.sort_values(["inchikey14", "adduct", "ce_pattern", "spec_idx"], kind="mergesort").reset_index(drop=True)
    # Fast path: only molecules with > max_per_mol rows need capping
    counts = df["inchikey14"].value_counts()
    big_iks = set(counts[counts > max_per_mol].index)
    if not big_iks:
        return df

    keep_mask = np.ones(len(df), dtype=bool)
    big_df = df[df["inchikey14"].isin(big_iks)]
    for _ik, g in big_df.groupby("inchikey14", sort=False):
        keep_mask[g.index.to_numpy()] = False
        buckets: dict[tuple[str, str], list[int]] = {}
        for idx_row, ad, pat in zip(g.index.to_numpy(), g["adduct"], g["ce_pattern"]):
            buckets.setdefault((str(ad), str(pat)), []).append(int(idx_row))
        bkeys = sorted(buckets.keys())
        chosen: list[int] = []
        pos = {k: 0 for k in bkeys}
        while len(chosen) < max_per_mol:
            progressed = False
            for k in bkeys:
                if pos[k] < len(buckets[k]):
                    chosen.append(buckets[k][pos[k]])
                    pos[k] += 1
                    progressed = True
                    if len(chosen) == max_per_mol:
                        break
            if not progressed:
                break
        keep_mask[chosen] = True
    return df[keep_mask].reset_index(drop=True)


# --- Multiprocessing worker state for Stage-1 cache construction ---
_WCTX: dict[str, Any] = {}


def _cache_worker_init(fiora_root: str, site_dir: str, w5_dir: str) -> None:
    import json as _json

    mods = ensure_fiora_imports(Path(fiora_root), Path(site_dir))
    params = _json.loads((Path(fiora_root) / "models/fiora_OS_v1.0.0_params.json").read_text(encoding="utf8"))
    sets = params.get("setup_features_categorical_set")
    node = mods["AtomFeatureEncoder"](feature_list=["symbol", "num_hydrogen", "ring_type"])
    bond = mods["BondFeatureEncoder"](feature_list=["bond_type", "ring_type"])
    setup_enc = mods["CovariateFeatureEncoder"](
        feature_list=["collision_energy", "molecular_weight", "precursor_mode", "instrument", "element_composition"],
        sets_overwrite=sets,
    )
    rt_enc = mods["CovariateFeatureEncoder"](
        feature_list=["molecular_weight", "precursor_mode", "instrument"],
        sets_overwrite=sets,
    )
    setup_enc.normalize_features["collision_energy"]["max"] = 100.0
    setup_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    rt_enc.normalize_features["molecular_weight"]["max"] = 1000.0
    _WCTX.update(
        mods=mods,
        node=node,
        bond=bond,
        setup_enc=setup_enc,
        rt_enc=rt_enc,
        mz_arr=np.load(Path(w5_dir) / "peaks_mz.npy", mmap_mode="r"),
        it_arr=np.load(Path(w5_dir) / "peaks_int.npy", mmap_mode="r"),
        ln_arr=np.load(Path(w5_dir) / "peaks_len.npy", mmap_mode="r"),
    )


def _cache_worker_chunk(mol_jobs: list[tuple[str, str, list[tuple[int, str, float, float]]]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Process a chunk of `(smiles, inchikey14, [(spec_idx, adduct, ce_ev, prec_mz), ...])`.

    Builds `Metabolite + fragment_MOL(depth=1)` ONCE per unique SMILES, deduplicates spectra by
    `(inchikey14, adduct, ce_int, peak_hash)`, matches canonically (`+=`), keeps `num_peak_matches >= 2`,
    and returns compact pure-NumPy graph + target records (zero PyTorch tensor IPC!).
    """
    mz_arr = _WCTX["mz_arr"]
    it_arr = _WCTX["it_arr"]
    ln_arr = _WCTX["ln_arr"]
    out_mols: list[dict[str, Any]] = []
    counts = {"mol_ok": 0, "mol_fail": 0, "spec_in": 0, "spec_dedup": 0, "spec_keep": 0}

    for smi, ik14, spec_rows in mol_jobs:
        counts["spec_in"] += len(spec_rows)
        rec = extract_mol_training_record(
            smi, _WCTX["mods"], _WCTX["node"], _WCTX["bond"], _WCTX["setup_enc"], _WCTX["rt_enc"]
        )
        if rec is None:
            counts["mol_fail"] += 1
            continue
        # Safety check for int16 subgraph index packing
        if int(rec["node_features"].shape[0]) >= 32000:
            counts["mol_fail"] += 1
            continue

        seen_keys: set[tuple[str, int, str]] = set()
        kept_specs: list[dict[str, Any]] = []
        for spec_idx, ad, ce_ev, prec_mz in sorted(spec_rows, key=lambda t: t[0]):
            L = int(ln_arr[spec_idx])
            qmz, qit = _clean_spectrum(mz_arr[spec_idx, :L], it_arr[spec_idx, :L], prec_mz)
            if len(qmz) < 2:
                continue
            ph = canonical_peak_hash(qmz, qit)
            dkey = (ad, int(round(ce_ev)), ph)
            if dkey in seen_keys:
                counts["spec_dedup"] += 1
                continue
            seen_keys.add(dkey)
            tgt, st = match_spectrum_canonical(rec, qmz, qit)
            if tgt is None or st["num_peak_matches"] < 2:
                continue
            kept_specs.append(
                dict(
                    spec_idx=int(spec_idx),
                    inchikey14=ik14,
                    adduct=ad,
                    ce_ev=float(ce_ev),
                    num_peak_matches=int(st["num_peak_matches"]),
                    num_non_precursor_matches=int(st["num_non_precursor_matches"]),
                    coverage=float(st["coverage"]),
                    precursor_prob=float(st["precursor_prob"]),
                    target=tgt.numpy().astype(np.float32, copy=True),
                )
            )

        if not kept_specs:
            continue
        counts["mol_ok"] += 1
        counts["spec_keep"] += len(kept_specs)
        # Compact graph arrays (int16 subgraph indices save 4x RAM/disk with zero precision loss!)
        out_mols.append(
            dict(
                smiles=smi,
                inchikey14=ik14,
                ce_idx=int(rec["ce_idx"]),
                sf_pos=rec["sf_by_mode"]["[M+H]+"].astype(np.float32, copy=True),
                sf_neg=rec["sf_by_mode"]["[M-H]-"].astype(np.float32, copy=True),
                node_features=rec["node_features"].astype(np.int16, copy=True),
                edge_index=rec["edge_index"].astype(np.int16, copy=True),
                edge_type=rec["edge_type"].astype(np.int8, copy=True),
                edge_attr=rec["edge_attr"].astype(np.int16, copy=True),
                edge_elem_comp=rec["edge_elem_comp"].astype(np.float32, copy=True),
                subgraph_idx_left=rec["subgraph_idx_left"].astype(np.int16, copy=True),
                subgraph_idx_right=rec["subgraph_idx_right"].astype(np.int16, copy=True),
                n_nodes=int(rec["node_features"].shape[0]),
                n_edges=int(rec["n_edges"]),
                specs=kept_specs,
            )
        )
    return out_mols, counts


def build_single_ce_cache(cache_dir: Path, num_workers: int = 10) -> None:
    """Build contiguous binary cache for ALL clean single-CE folds 2–4 training spectra ONCE."""
    done_flag = cache_dir / ".cache_complete.json"
    if done_flag.is_file():
        print(f"[CACHE] Reusing existing verified cache at {cache_dir}", flush=True)
        return

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    excl_keys = collect_excluded_eval_true_keys()
    meta = pd.read_parquet(W5_DIR / "meta.parquet")
    pool = meta[
        (meta["instrument_group"] == "timsTOF")
        & (meta["ingest_lib"] == "enveda-180")
        & (meta["adduct"].isin(["[M+H]+", "[M-H]-"]))
        & (meta["ce_pattern"].isin(["20", "40", "60"]))
        & (meta["fold_scaffold"].isin([2, 3, 4]))
        & (~meta["inchikey14"].isin(excl_keys))
        & (~meta["scorer_key"].isin(excl_keys))
    ].copy()
    print(f"[CACHE] Raw folds 2-4 single-CE rows={len(pool)}, unique_mols={pool['inchikey14'].nunique()}", flush=True)
    assert len(set(pool["inchikey14"].astype(str)) & excl_keys) == 0, "LEAKAGE DETECTED!"

    # Deterministic stratified cap <= 8 per molecule BEFORE worker dispatch
    pool = _stratified_cap_per_mol(pool, max_per_mol=8)
    print(f"[CACHE] After deterministic stratified cap (<=8/mol): rows={len(pool)}, unique_mols={pool['inchikey14'].nunique()}", flush=True)

    # Group deterministically by (smiles, inchikey14)
    mol_jobs: list[tuple[str, str, list[tuple[int, str, float, float]]]] = []
    for (smi, ik14), g in pool.groupby(["smiles", "inchikey14"], sort=True):
        srows = [
            (int(r.spec_idx), str(r.adduct), float(r.ce_mean), float(r.precursor_mz))
            for r in g.itertuples(index=False)
        ]
        mol_jobs.append((str(smi), str(ik14), srows))
    print(f"[CACHE] Dispatching {len(mol_jobs)} unique molecule jobs across {num_workers} deterministic CPU workers...", flush=True)

    chunk_sz = 256
    chunks = [mol_jobs[i : i + chunk_sz] for i in range(0, len(mol_jobs), chunk_sz)]
    all_mols: list[dict[str, Any]] = []
    tot_counts = {"mol_ok": 0, "mol_fail": 0, "spec_in": 0, "spec_dedup": 0, "spec_keep": 0}

    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_cache_worker_init,
        initargs=(str(FIORA_ROOT), str(SITE_DIR), str(W5_DIR)),
    ) as ex:
        for ci, (m_list, c_dict) in enumerate(ex.map(_cache_worker_chunk, chunks)):
            all_mols.extend(m_list)
            for k, v in c_dict.items():
                tot_counts[k] += v
            if (ci + 1) % 40 == 0 or (ci + 1) == len(chunks):
                print(
                    f"  [CACHE] chunks {ci+1}/{len(chunks)} | mols_ok={tot_counts['mol_ok']} "
                    f"specs_kept={tot_counts['spec_keep']} dedup={tot_counts['spec_dedup']} "
                    f"elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    # Pack into contiguous flat NumPy arrays for instant O(1) loading & zero pickle bloat!
    n_mols = len(all_mols)
    node_ptr = np.zeros(n_mols + 1, dtype=np.int64)
    edge_ptr = np.zeros(n_mols + 1, dtype=np.int64)
    for i, m in enumerate(all_mols):
        node_ptr[i + 1] = node_ptr[i] + m["n_nodes"]
        edge_ptr[i + 1] = edge_ptr[i] + m["n_edges"]

    tot_nodes = int(node_ptr[-1])
    tot_edges = int(edge_ptr[-1])
    nf_dim = int(all_mols[0]["node_features"].shape[1])
    ea_dim = int(all_mols[0]["edge_attr"].shape[1])
    ec_dim = int(all_mols[0]["edge_elem_comp"].shape[1])
    sg_dim = int(all_mols[0]["subgraph_idx_left"].shape[1])
    sf_dim = int(all_mols[0]["sf_pos"].shape[1])
    ce_idx = int(all_mols[0]["ce_idx"])

    node_features = np.empty((tot_nodes, nf_dim), dtype=np.int16)
    edge_index = np.empty((2, tot_edges), dtype=np.int16)
    edge_type = np.empty((tot_edges,), dtype=np.int8)
    edge_attr = np.empty((tot_edges, ea_dim), dtype=np.int16)
    edge_elem_comp = np.empty((tot_edges, ec_dim), dtype=np.float32)
    subgraph_idx_left = np.empty((tot_edges, sg_dim), dtype=np.int16)
    subgraph_idx_right = np.empty((tot_edges, sg_dim), dtype=np.int16)
    sf_pos = np.empty((n_mols, sf_dim), dtype=np.float32)
    sf_neg = np.empty((n_mols, sf_dim), dtype=np.float32)

    spec_rows_meta: list[dict[str, Any]] = []
    tot_tgt_len = sum(len(s["target"]) for m in all_mols for s in m["specs"])
    targets_flat = np.empty((tot_tgt_len,), dtype=np.float32)
    tgt_cursor = 0

    for mi, m in enumerate(all_mols):
        n0, n1 = int(node_ptr[mi]), int(node_ptr[mi + 1])
        e0, e1 = int(edge_ptr[mi]), int(edge_ptr[mi + 1])
        node_features[n0:n1] = m["node_features"]
        edge_index[:, e0:e1] = m["edge_index"]
        edge_type[e0:e1] = m["edge_type"]
        edge_attr[e0:e1] = m["edge_attr"]
        edge_elem_comp[e0:e1] = m["edge_elem_comp"]
        subgraph_idx_left[e0:e1] = m["subgraph_idx_left"]
        subgraph_idx_right[e0:e1] = m["subgraph_idx_right"]
        sf_pos[mi] = m["sf_pos"][0]
        sf_neg[mi] = m["sf_neg"][0]
        for s in m["specs"]:
            t_arr = s["target"]
            tl = len(t_arr)
            targets_flat[tgt_cursor : tgt_cursor + tl] = t_arr
            spec_rows_meta.append(
                dict(
                    mol_idx=mi,
                    spec_idx=s["spec_idx"],
                    inchikey14=s["inchikey14"],
                    adduct=s["adduct"],
                    ce_ev=s["ce_ev"],
                    n_nodes=m["n_nodes"],
                    n_edges=m["n_edges"],
                    tgt_off=tgt_cursor,
                    tgt_len=tl,
                    num_peak_matches=s["num_peak_matches"],
                    num_non_precursor_matches=s["num_non_precursor_matches"],
                    coverage=s["coverage"],
                    precursor_prob=s["precursor_prob"],
                )
            )
            tgt_cursor += tl

    assert tgt_cursor == tot_tgt_len
    np.save(cache_dir / "node_ptr.npy", node_ptr)
    np.save(cache_dir / "edge_ptr.npy", edge_ptr)
    np.save(cache_dir / "node_features.npy", node_features)
    np.save(cache_dir / "edge_index.npy", edge_index)
    np.save(cache_dir / "edge_type.npy", edge_type)
    np.save(cache_dir / "edge_attr.npy", edge_attr)
    np.save(cache_dir / "edge_elem_comp.npy", edge_elem_comp)
    np.save(cache_dir / "subgraph_idx_left.npy", subgraph_idx_left)
    np.save(cache_dir / "subgraph_idx_right.npy", subgraph_idx_right)
    np.save(cache_dir / "sf_pos.npy", sf_pos)
    np.save(cache_dir / "sf_neg.npy", sf_neg)
    np.save(cache_dir / "targets_flat.npy", targets_flat)

    spec_df = pd.DataFrame(spec_rows_meta)
    spec_df.to_parquet(cache_dir / "train_specs.parquet", index=False)

    summary = dict(
        n_mols=n_mols,
        n_specs=len(spec_df),
        n_pos=int((spec_df["adduct"] == "[M+H]+").sum()),
        n_neg=int((spec_df["adduct"] == "[M-H]-").sum()),
        ce_counts=spec_df["ce_ev"].round().astype(int).value_counts().sort_index().to_dict(),
        tot_nodes=tot_nodes,
        tot_edges=tot_edges,
        ce_idx=ce_idx,
        counts=tot_counts,
        build_s=round(time.time() - t0, 1),
    )
    done_flag.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("[CACHE COMPLETE]", json.dumps(summary), flush=True)


class PackedFioraTrainStore:
    """Zero-copy in-RAM contiguous store that assembles PyG batches directly in milliseconds."""

    def __init__(self, cache_dir: Path, exclude_inchikey14: set[str] | None = None) -> None:
        self.meta_info = json.loads((cache_dir / ".cache_complete.json").read_text(encoding="utf8"))
        self.ce_idx = int(self.meta_info["ce_idx"])
        self.node_ptr = np.load(cache_dir / "node_ptr.npy")
        self.edge_ptr = np.load(cache_dir / "edge_ptr.npy")
        self.node_features = np.load(cache_dir / "node_features.npy")
        self.edge_index = np.load(cache_dir / "edge_index.npy")
        self.edge_type = np.load(cache_dir / "edge_type.npy")
        self.edge_attr = np.load(cache_dir / "edge_attr.npy")
        self.edge_elem_comp = np.load(cache_dir / "edge_elem_comp.npy")
        self.subgraph_idx_left = np.load(cache_dir / "subgraph_idx_left.npy")
        self.subgraph_idx_right = np.load(cache_dir / "subgraph_idx_right.npy")
        self.sf_pos = np.load(cache_dir / "sf_pos.npy")
        self.sf_neg = np.load(cache_dir / "sf_neg.npy")
        self.targets_flat = np.load(cache_dir / "targets_flat.npy")

        df = pd.read_parquet(cache_dir / "train_specs.parquet")
        if exclude_inchikey14:
            before = len(df)
            df = df[~df["inchikey14"].isin(exclude_inchikey14)].reset_index(drop=True)
            print(f"[STORE] Cold-decoy filter removed {before - len(df)} specs -> {len(df)} specs remaining", flush=True)
        self.mol_idx = df["mol_idx"].to_numpy(dtype=np.int64)
        self.is_pos = (df["adduct"].to_numpy() == "[M+H]+")
        self.ce_ev = df["ce_ev"].to_numpy(dtype=np.float32)
        self.n_edges = df["n_edges"].to_numpy(dtype=np.int32)
        self.tgt_off = df["tgt_off"].to_numpy(dtype=np.int64)
        self.tgt_len = df["tgt_len"].to_numpy(dtype=np.int64)
        self.n_specs = len(df)

    def make_batch(self, indices: np.ndarray, DataCls: Any, BatchCls: Any) -> Any:
        dlist = []
        for idx in indices.tolist():
            mi = int(self.mol_idx[idx])
            n0, n1 = int(self.node_ptr[mi]), int(self.node_ptr[mi + 1])
            e0, e1 = int(self.edge_ptr[mi]), int(self.edge_ptr[mi + 1])
            sf = (self.sf_pos[mi] if self.is_pos[idx] else self.sf_neg[mi]).copy()
            sf[self.ce_idx] = float(self.ce_ev[idx]) / 100.0
            sf_t = torch.from_numpy(sf).unsqueeze(0)  # (1, 18)
            ne = e1 - e0
            t0, tl = int(self.tgt_off[idx]), int(self.tgt_len[idx])
            dlist.append(
                DataCls(
                    x=torch.from_numpy(self.node_features[n0:n1].astype(np.int64)),
                    edge_index=torch.from_numpy(self.edge_index[:, e0:e1].astype(np.int64)),
                    edge_type=torch.from_numpy(self.edge_type[e0:e1].astype(np.int64)),
                    edge_attr=torch.from_numpy(self.edge_attr[e0:e1].astype(np.int64)),
                    edge_elem_comp=torch.from_numpy(self.edge_elem_comp[e0:e1].copy()),
                    subgraph_idx_left=torch.from_numpy(self.subgraph_idx_left[e0:e1].astype(np.int64)),
                    subgraph_idx_right=torch.from_numpy(self.subgraph_idx_right[e0:e1].astype(np.int64)),
                    static_graph_features=sf_t,
                    static_edge_features=sf_t.expand(ne, -1).contiguous(),
                    compiled_probsALL=torch.from_numpy(self.targets_flat[t0 : t0 + tl].copy()),
                )
            )
        return BatchCls.from_data_list(dlist)


# --- Inner-Dev (Fold 1 ONLY) Pre-Cached Evaluation Harness ---
class Fold1InnerDevEvaluator:
    """Evaluates fixed Fold-1 stratified calibration (1,200 specs) + full `P_HARD_f1` & `P_2K_f1` MRR.

    Precomputes ALL unique Molecule graphs ONCE in `__init__` so every epoch takes ~20 seconds!
    """

    def __init__(self, bundle: dict[str, Any], excl_keys: set[str], num_workers: int = 8) -> None:
        t0 = time.time()
        self.bundle = bundle
        self.Data = bundle["Data"]
        self.Batch = bundle["Batch"]
        self.device = bundle["device"]

        meta = pd.read_parquet(W5_DIR / "meta.parquet")
        mz_arr = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
        it_arr = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
        ln_arr = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")

        # 1. Fixed deterministic Fold-1 calibration sample: 2 polarities x 3 single CEs x 200 = 1,200
        f1 = meta[
            (meta["instrument_group"] == "timsTOF")
            & (meta["ingest_lib"] == "enveda-180")
            & (meta["fold_scaffold"] == 1)
            & (meta["adduct"].isin(["[M+H]+", "[M-H]-"]))
            & (meta["ce_pattern"].isin(["20", "40", "60"]))
            & (~meta["inchikey14"].isin(excl_keys))
            & (~meta["scorer_key"].isin(excl_keys))
        ].sort_values("spec_idx", kind="mergesort")
        rng = np.random.default_rng(20261206)
        cal_rows = []
        for ad in ("[M+H]+", "[M-H]-"):
            for pat in ("20", "40", "60"):
                sub = f1[(f1["adduct"] == ad) & (f1["ce_pattern"] == pat)]
                take = sub.iloc[rng.choice(len(sub), size=min(200, len(sub)), replace=False)]
                cal_rows.append(take)
        cal_df = pd.concat(cal_rows, ignore_index=True)

        self.cal_items: list[dict[str, Any]] = []
        for r in cal_df.itertuples(index=False):
            si = int(r.spec_idx); L = int(ln_arr[si])
            qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
            if len(qmz) < 2:
                continue
            self.cal_items.append(
                dict(
                    smiles=str(r.smiles),
                    adduct=str(r.adduct),
                    ce_pat=str(r.ce_pattern),
                    ce_ev=float(r.ce_mean),
                    prec_mz=float(r.precursor_mz),
                    qmz=qmz,
                    qit=qit,
                )
            )

        # 2. Load P_HARD fold==1 (N=100) and P_2K fold==1 (N=400) ONLY (Fold 0 strictly untouched!)
        self.panels: dict[str, dict[str, Any]] = {}
        needed_smis: set[str] = {x["smiles"] for x in self.cal_items}
        for pname, df_p, sp_p in (
            ("P_HARD_f1", HARD_DIR / "hardiso_timstof500.parquet", HARD_DIR / "hardiso_timstof500_spec_idx.parquet"),
            ("P_2K_f1", TOF_DIR / "cohort_timstof2000.parquet", TOF_DIR / "cohort_timstof2000_spec_idx.parquet"),
        ):
            df = pd.read_parquet(df_p)
            df = df[df["fold"] == 1].reset_index(drop=True)
            sp = pd.read_parquet(sp_p)
            mids_set = set(df["molecule_id"].astype(str))
            sp = sp[sp["molecule_id"].astype(str).isin(mids_set)].copy()
            specs_by_mid: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
            for r in sp.itertuples(index=False):
                ad = str(r.adduct)
                if ad not in MODES:
                    continue
                ev = float(r.ce_mean) if np.isfinite(r.ce_mean) else float("nan")
                if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
                    continue
                si = int(r.spec_idx); L = int(ln_arr[si])
                qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
                if len(qmz) > 0:
                    specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, qmz, qit))
            cands_by_mid = {
                str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist()))
                for m, g in df.groupby("molecule_id", sort=False)
            }
            for cs in cands_by_mid.values():
                needed_smis.update(cs)
            self.panels[pname] = dict(df=df, specs_by_mid=specs_by_mid, cands_by_mid=cands_by_mid)

        # Build compact Metabolite cache ONCE for all Fold-1 calibration + panel SMILES!
        from fiora_batched import _worker_featurize_chunk, _worker_init

        to_build = sorted(needed_smis)
        self.met_cache: dict[str, dict[str, Any] | None] = {}
        chunk_sz = max(32, (len(to_build) + num_workers * 4 - 1) // (num_workers * 4))
        chunks = [to_build[i : i + chunk_sz] for i in range(0, len(to_build), chunk_sz)]
        params_str = json.dumps(bundle["params"])
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(str(FIORA_ROOT), str(SITE_DIR), params_str),
        ) as ex:
            for res_chunk in ex.map(_worker_featurize_chunk, chunks):
                for s, ent in res_chunk:
                    self.met_cache[s] = ent

        # Precompute canonical KL targets for the 1,200 Fold-1 calibration spectra
        self.cal_ready: list[dict[str, Any]] = []
        cal_smis = sorted({x["smiles"] for x in self.cal_items})
        t_rec_map: dict[str, dict[str, Any] | None] = {}
        for s in cal_smis:
            t_rec_map[s] = extract_mol_training_record(
                s, bundle, bundle["node"], bundle["bond"], bundle["setup_enc"], bundle["rt_enc"]
            )
        for item in self.cal_items:
            ent = self.met_cache.get(item["smiles"])
            trec = t_rec_map.get(item["smiles"])
            if ent is None or trec is None:
                continue
            tgt, st = match_spectrum_canonical(trec, item["qmz"], item["qit"])
            if tgt is None or st["num_peak_matches"] < 2:
                continue
            # Also store precursor-excluded experimental spectrum
            prec_mask = np.abs(item["qmz"] - item["prec_mz"]) > 0.02
            self.cal_ready.append(
                dict(
                    **item,
                    tgt=tgt,
                    true_prec_prob=float(st["precursor_prob"]),
                    qmz_noprec=item["qmz"][prec_mask],
                    qit_noprec=item["qit"][prec_mask],
                )
            )
        print(
            f"[F1-DEV] Cached {len(self.met_cache)} unique Fold-1 SMILES & {len(self.cal_ready)} cal specs in {time.time()-t0:.1f}s",
            flush=True,
        )

    @torch.no_grad()
    def _predict_probs_batched(self, model: torch.nn.Module, jobs: list[tuple[str, str, float]], batch_size: int = 128) -> list[np.ndarray]:
        model.eval()
        out_probs: list[np.ndarray] = []
        for i0 in range(0, len(jobs), batch_size):
            chunk = jobs[i0 : i0 + batch_size]
            dlist = []
            for smi, ad, ce in chunk:
                ent = self.met_cache[smi]
                sf = ent["sf_by_mode"][ad].copy()
                sf[0, ent["ce_idx"]] = float(ce) / 100.0
                sf_t = torch.from_numpy(sf)
                dlist.append(
                    self.Data(
                        x=torch.from_numpy(ent["node_features"]),
                        edge_index=torch.from_numpy(ent["edge_index"]),
                        edge_type=torch.from_numpy(ent["edge_type"]),
                        edge_attr=torch.from_numpy(ent["edge_attr"]),
                        edge_elem_comp=torch.from_numpy(ent["edge_elem_comp"]),
                        subgraph_idx_left=torch.from_numpy(ent["subgraph_idx_left"]),
                        subgraph_idx_right=torch.from_numpy(ent["subgraph_idx_right"]),
                        static_graph_features=sf_t,
                        static_edge_features=sf_t.expand(ent["n_edges"], -1).contiguous(),
                    )
                )
            b = self.Batch.from_data_list(dlist).to(self.device)
            pred = model(b)
            fp = pred["fragment_probs"].detach().cpu().numpy()
            ptr = pred["segment_ptr"].detach().cpu().numpy()
            for j in range(len(chunk)):
                out_probs.append(fp[int(ptr[j]) : int(ptr[j + 1])].copy())
        return out_probs

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module) -> dict[str, Any]:
        t0 = time.time()
        model.eval()

        # 1. Stratified calibration on 1,200 Fold-1 specs
        cal_jobs = [(x["smiles"], x["adduct"], x["ce_ev"]) for x in self.cal_ready]
        cal_preds = self._predict_probs_batched(model, cal_jobs, batch_size=128)
        by_cell: dict[str, dict[str, list[float]]] = {}
        for item, probs in zip(self.cal_ready, cal_preds):
            ent = self.met_cache[item["smiles"]]
            smz, sit = _decode_sim_spectrum(ent, probs, item["adduct"])
            es = entropy_sim(item["qmz"], item["qit"], smz, sit)
            # Precursor-excluded entropy sim
            pm = np.abs(smz - item["prec_mz"]) > 0.02
            es_np = entropy_sim(item["qmz_noprec"], item["qit_noprec"], smz[pm], sit[pm]) if (len(item["qmz_noprec"]) > 0 and pm.any()) else float("nan")
            # Exact per-graph KL
            q = np.clip(probs.astype(np.float64), 1e-8, None)
            q /= q.sum()
            p = np.clip(item["tgt"].numpy().astype(np.float64), 0.0, None)
            p /= max(p.sum(), 1e-8)
            kl = float(np.sum(p * (np.log(np.clip(p, 1e-8, None)) - np.log(q))))
            pred_prec = float(probs[-1])
            ckey = f"{item['adduct']}_ce{item['ce_pat']}"
            d = by_cell.setdefault(ckey, {"ent": [], "ent_np": [], "kl": [], "pred_prec": [], "true_prec": []})
            d["ent"].append(es)
            if math.isfinite(es_np):
                d["ent_np"].append(es_np)
            d["kl"].append(kl)
            d["pred_prec"].append(pred_prec)
            d["true_prec"].append(item["true_prec_prob"])

        cell_summary = {}
        for k, d in sorted(by_cell.items()):
            cell_summary[k] = {
                "n": len(d["ent"]),
                "ent": round(float(np.mean(d["ent"])), 4),
                "ent_np": round(float(np.mean(d["ent_np"])), 4) if d["ent_np"] else None,
                "kl": round(float(np.mean(d["kl"])), 4),
                "pred_prec": round(float(np.mean(d["pred_prec"])), 4),
                "true_prec": round(float(np.mean(d["true_prec"])), 4),
            }
        macro_ent = float(np.mean([v["ent"] for v in cell_summary.values()]))
        macro_kl = float(np.mean([v["kl"] for v in cell_summary.values()]))

        # 2. Full P_HARD fold==1 (N=100) and P_2K fold==1 (N=400) standalone MRR (single-pass mean CE matching baseline!)
        panel_mrrs: dict[str, dict[str, float]] = {}
        for pname in ("P_HARD_f1", "P_2K_f1"):
            pdata = self.panels[pname]
            df = pdata["df"]
            specs_by_mid = pdata["specs_by_mid"]
            cands_by_mid = pdata["cands_by_mid"]
            job_set: set[tuple[str, str, float]] = set()
            for mid, cs in cands_by_mid.items():
                slist = specs_by_mid.get(mid, [])
                if not slist:
                    continue
                conds = {(ad, ev) for ad, ev, _, _ in slist}
                for s in cs:
                    if self.met_cache.get(s) is not None:
                        for ad, ev in conds:
                            job_set.add((s, ad, ev))
            jobs = sorted(job_set)
            preds = self._predict_probs_batched(model, jobs, batch_size=128)
            sim_cache: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray]] = {}
            for (s, ad, ev), pr in zip(jobs, preds):
                sim_cache[(s, ad, ev)] = _decode_sim_spectrum(self.met_cache[s], pr, ad)

            rrs_all, r1s_all, rrs_cov, rrs_neg = [], [], [], []
            for mid, g in df.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                slist = specs_by_mid.get(mid_s, [])
                sc = []
                for s in g["smiles"].astype(str):
                    if (not slist) or (self.met_cache.get(s) is None):
                        sc.append(-1.0)
                    else:
                        vs = [entropy_sim(qmz, qit, *sim_cache[(s, ad, ev)]) for ad, ev, qmz, qit in slist]
                        sc.append(float(np.mean(vs)))
                arr = np.asarray(sc, dtype=np.float64)
                lbl = g["label"].to_numpy()
                pos = np.where(lbl[np.argsort(-arr, kind="mergesort")] == 1)[0]
                rr = 1.0 / (pos[0] + 1) if len(pos) else 0.0
                rrs_all.append(rr)
                r1s_all.append(int(rr == 1.0))
                if slist and np.max(arr) >= 0.0:
                    rrs_cov.append(rr)
                    if str(g["polarity_stratum"].iloc[0]) == "neg_only":
                        rrs_neg.append(rr)
            panel_mrrs[pname] = dict(
                mrr_all=round(float(np.mean(rrs_all)), 5),
                r1_all=round(float(np.mean(r1s_all)), 4),
                mrr_cov=round(float(np.mean(rrs_cov)), 5) if rrs_cov else 0.0,
                n_cov=len(rrs_cov),
                mrr_neg=round(float(np.mean(rrs_neg)), 5) if rrs_neg else 0.0,
                n_neg=len(rrs_neg),
            )

        m_fold1 = (100.0 * panel_mrrs["P_HARD_f1"]["mrr_all"] + 400.0 * panel_mrrs["P_2K_f1"]["mrr_all"]) / 500.0
        return dict(
            M_fold1=round(m_fold1, 5),
            macro_ent=round(macro_ent, 4),
            macro_kl=round(macro_kl, 4),
            panels=panel_mrrs,
            cells=cell_summary,
            eval_s=round(time.time() - t0, 1),
        )


def train_fiora_timstof(
    out_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
    epochs: int = 5,
    eff_batch_size: int = 64,
    max_micro_edges: int = 6000,
    warmup_steps: int = 600,
    min_lr: float = 5e-6,
    grad_clip: float = 1.0,
    exclude_fold0_decoys: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    set_pure_fp32_determinism(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    excl_true = collect_excluded_eval_true_keys()
    excl_decs = collect_fold0_decoy_keys() if exclude_fold0_decoys else None

    print(f"[TRAIN] Loading PackedFioraTrainStore from {cache_dir} (cold_decoy={exclude_fold0_decoys})...", flush=True)
    store = PackedFioraTrainStore(cache_dir, exclude_inchikey14=excl_decs)
    print(f"[TRAIN] Loaded N_post={store.n_specs} specs | seed={seed} | eff_bsz={eff_batch_size} | epochs={epochs}", flush=True)

    bundle = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device)
    model = bundle["model"]
    DataCls = bundle["Data"]
    BatchCls = bundle["Batch"]

    dev_eval = Fold1InnerDevEvaluator(bundle, excl_true, num_workers=8)
    e0_metrics = dev_eval.evaluate(model)
    print(f"[EPOCH 0 FROZEN] {json.dumps(e0_metrics)}", flush=True)

    param_groups = build_fiora_param_groups(model)
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    steps_per_epoch = store.n_specs // eff_batch_size
    total_steps = steps_per_epoch * epochs
    print(f"[TRAIN] steps_per_epoch={steps_per_epoch} | total_steps={total_steps} | warmup={warmup_steps}", flush=True)

    history: list[dict[str, Any]] = [{"epoch": 0, "dev": e0_metrics}]
    best_key = (e0_metrics["M_fold1"], e0_metrics["macro_ent"], 0)
    best_ep = 0
    best_ckpt = out_dir / "best_fold1_state.pt"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, best_ckpt)

    global_step = 0
    t_train0 = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        perm = rng.permutation(store.n_specs)
        # Drop tail < eff_batch_size so EVERY optimizer update is strictly effective batch = 64!
        n_usable = steps_per_epoch * eff_batch_size
        perm = perm[:n_usable]

        ep_loss_sum = 0.0
        ep_loss_n = 0
        nan_skips = 0

        for step_i in range(steps_per_epoch):
            b_idx = perm[step_i * eff_batch_size : (step_i + 1) * eff_batch_size]

            # Update per-group cosine LR with 600-step linear warmup down to 5e-6
            for g in optimizer.param_groups:
                blr = g["base_lr"]
                if global_step < warmup_steps:
                    g["lr"] = blr * float(global_step + 1) / float(max(1, warmup_steps))
                else:
                    prog = min(1.0, float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                    g["lr"] = min_lr + 0.5 * (blr - min_lr) * (1.0 + math.cos(math.pi * prog))

            optimizer.zero_grad(set_to_none=True)

            # Dynamic edge-capped microbatching while strictly preserving effective batch = 64!
            tot_e = int(store.n_edges[b_idx].sum())
            if tot_e <= max_micro_edges:
                micros = [b_idx]
            else:
                micros = [b_idx[: eff_batch_size // 2], b_idx[eff_batch_size // 2 :]]

            step_loss_val = 0.0
            bad_step = False
            for mb in micros:
                batch = store.make_batch(mb, DataCls, BatchCls).to(device)
                pred = model(batch)
                loss = graphwise_kl_loss(pred["fragment_probs"], batch["compiled_probsALL"], pred["segment_ptr"])
                if not torch.isfinite(loss):
                    bad_step = True
                    break
                scale = float(len(mb)) / float(eff_batch_size)
                (loss * scale).backward()
                step_loss_val += float(loss.item()) * scale

            if bad_step:
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            global_step += 1
            ep_loss_sum += step_loss_val
            ep_loss_n += 1

            if (step_i + 1) % 1000 == 0 or (step_i + 1) == steps_per_epoch:
                el = time.time() - t_ep
                sps = float((step_i + 1) * eff_batch_size) / max(el, 1e-3)
                print(
                    f"  [EP {ep}/{epochs}] step {step_i+1}/{steps_per_epoch} | "
                    f"train_kl={ep_loss_sum/max(1,ep_loss_n):.4f} | head_lr={optimizer.param_groups[-1]['lr']:.2e} | "
                    f"{sps:.0f} spec/s | nan_skips={nan_skips}",
                    flush=True,
                )

        # Save per-epoch checkpoint and evaluate Fold-1 inner dev
        ep_ckpt = out_dir / f"checkpoint_ep{ep}_state.pt"
        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(sd_cpu, ep_ckpt)

        dev_m = dev_eval.evaluate(model)
        ep_rec = dict(
            epoch=ep,
            train_kl=round(ep_loss_sum / max(1, ep_loss_n), 5),
            nan_skips=nan_skips,
            ep_train_s=round(time.time() - t_ep, 1),
            dev=dev_m,
        )
        history.append(ep_rec)
        print(f"[EPOCH {ep} FOLD-1 DEV] {json.dumps(ep_rec)}", flush=True)

        # Codex tie-break: highest M_fold1, then highest macro_ent, then earlier epoch (-ep)
        cur_key = (dev_m["M_fold1"], dev_m["macro_ent"], -ep)
        if cur_key > best_key:
            best_key = cur_key
            best_ep = ep
            torch.save(sd_cpu, best_ckpt)
            print(f"  >>> NEW BEST FOLD-1 CKPT: epoch={ep} M_fold1={dev_m['M_fold1']:.5f} macro_ent={dev_m['macro_ent']:.4f}", flush=True)

        (out_dir / "train_history.json").write_text(
            json.dumps(
                dict(
                    seed=seed,
                    epochs=epochs,
                    n_post=store.n_specs,
                    exclude_fold0_decoys=exclude_fold0_decoys,
                    best_epoch=best_ep,
                    total_wall_s=round(time.time() - t_train0, 1),
                    history=history,
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[DONE] Best Fold-1 epoch={best_ep} saved -> {best_ckpt} | total_s={time.time()-t_train0:.1f}s", flush=True)
    return best_ckpt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "experiments/fiora-timstof/cache_single_ce_v1")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments/fiora-timstof/pilot_seed42")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--cache-workers", type=int, default=10)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--exclude-fold0-decoys", action="store_true")
    args = ap.parse_args()

    build_single_ce_cache(args.cache_dir, num_workers=args.cache_workers)
    if not args.cache_only:
        train_fiora_timstof(
            args.out_dir,
            args.cache_dir,
            seed=args.seed,
            epochs=args.epochs,
            exclude_fold0_decoys=args.exclude_fold0_decoys,
        )


if __name__ == "__main__":
    main()
