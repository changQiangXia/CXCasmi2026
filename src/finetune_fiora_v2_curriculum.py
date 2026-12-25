#!/usr/bin/env python3
"""Bet A: `FIORA-timsTOF-v2` Curriculum Trainer (NP + Stepped-CE `prob_avg` -> Pure timsTOF Calibration).

Implements ALL Codex Round-3 Rules (`documents/casmi26-codex-round3-gold-roadmap-20261206.md`):
  1. Strict official RDKit stereo-stripped tautomer-canonicalized `metric_ik14` disjointness
     (0 overlap with Fold-0, Fold-0 decoys, Fold-1, NP250, P_CB, and Class-3 VT0).
  2. Exact train-inference aligned Stepped-CE `prob_avg` KL loss:
       - Single-CE `(c,)`: 1 forward pass -> `KL(tgt || softmax(logits_c))`
       - Stepped-CE `(c1, ..., ck)`: `k` batched forward passes on same molecule -> `probs_avg = mean(probs_s)` -> `KL(tgt || probs_avg)`
  3. Pure FP32 (`allow_tf32=False`), grad clip `1.0`, EMA (`decay=0.995`), saves EVERY epoch + EMA checkpoint.
  4. Upgraded inference-matched Fold-1 Dev Evaluator (NEVER touches Fold-0 / NP250 / P_CB!):
       - `P_HARD_f1 (N=100)` + `P_2K_f1 (N=400)` scored with EXACT stepped-CE `prob_avg`!
       - Polarity floors (`pos_only`, `neg_only`, `dual`)
       - `F1_TIMSTOF_STEP` (Fold-1 stepped-CE `[20,40,60]` timsTOF `macro_ent` / `macro_kl`)
       - `F1_NP_LIB` (Fold-1 natural-product libraries `pluskal_ms2`/`riken`/`massbank`/`mona` `macro_ent` / `macro_kl`)
       - Paired molecule-level bootstrap 95% CI against `v1 (cold_decoy_seed42)` baseline!
  5. Supports:
       - `--stage smoke_30k` (Codex 30-min killer smoke test: head-only 500 steps + full gentle 2 epochs vs v1!)
       - `--stage stage1_all` (Full Stage 1: molecule-balanced ALL clean NP + Enveda single+stepped, 2 epochs)
       - `--stage stage2_timstof` (Full Stage 2: pure `enveda-180 timsTOF` single+stepped calibration, 3 epochs)
"""
from __future__ import annotations

import argparse
import copy
import gc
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
import pyarrow.parquet as pq
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import (
    MODES,
    _clean_spectrum,
    _decode_sim_spectrum,
    _worker_featurize_chunk,
    _worker_init,
    ensure_fiora_imports,
    entropy_sim,
    parse_ce_steps_tuple,
)
from fiora_timstof_core import (
    build_fiora_param_groups,
    canonical_peak_hash,
    extract_mol_training_record,
    load_fiora_strict_for_training,
    match_spectrum_canonical,
    set_pure_fp32_determinism,
)
from scripts.eval_fiora_timstof_gates import load_panel_with_base_families

FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
SITE_DIR = ROOT / "experiments/pretrained-wheels-bench/fiora_site"
TRAIN_PARQUET = ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet"
V2_ROOT = ROOT / "experiments/fiora-timstof-v2"
V1_COLD_SEED42 = ROOT / "experiments/fiora-timstof/cold_decoy_seed42/best_fold1_state.pt"


_WCTX: dict[str, Any] = {}


def _v2_cache_worker_init(fiora_root: str, site_dir: str) -> None:
    mods = ensure_fiora_imports(Path(fiora_root), Path(site_dir))
    params = json.loads((Path(fiora_root) / "models/fiora_OS_v1.0.0_params.json").read_text(encoding="utf8"))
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
    _WCTX.update(mods=mods, node=node, bond=bond, setup_enc=setup_enc, rt_enc=rt_enc)


def _v2_cache_worker_chunk(
    mol_jobs: list[tuple[str, str, list[tuple[int, str, str, str, float, np.ndarray, np.ndarray]]]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build FIORA graph ONCE per unique SMILES + canonical target vectors for single & stepped CE."""
    out_mols: list[dict[str, Any]] = []
    counts = {"mol_ok": 0, "mol_fail": 0, "spec_in": 0, "spec_dedup": 0, "spec_keep": 0}
    for smi, mik14, spec_rows in mol_jobs:
        counts["spec_in"] += len(spec_rows)
        rec = extract_mol_training_record(
            smi, _WCTX["mods"], _WCTX["node"], _WCTX["bond"], _WCTX["setup_enc"], _WCTX["rt_enc"]
        )
        if rec is None or int(rec["node_features"].shape[0]) >= 32000:
            counts["mol_fail"] += 1
            continue

        seen_keys: set[tuple[str, str, str]] = set()
        kept_specs: list[dict[str, Any]] = []
        for row_idx, ad, ce_str, lib, prec_mz, raw_mz, raw_it in sorted(spec_rows, key=lambda t: t[0]):
            qmz, qit = _clean_spectrum(raw_mz, raw_it, prec_mz)
            if len(qmz) < 2:
                continue
            ph = canonical_peak_hash(qmz, qit)
            dkey = (ad, ce_str, ph)
            if dkey in seen_keys:
                counts["spec_dedup"] += 1
                continue
            seen_keys.add(dkey)
            tgt, st = match_spectrum_canonical(rec, qmz, qit)
            if tgt is None or st["num_peak_matches"] < 2:
                continue
            kept_specs.append(
                dict(
                    train_row_idx=int(row_idx),
                    metric_ik14=mik14,
                    ingest_lib=lib,
                    adduct=ad,
                    ce_steps_str=ce_str,
                    n_ce_steps=len(ce_str.split(",")),
                    num_peak_matches=int(st["num_peak_matches"]),
                    coverage=float(st["coverage"]),
                    precursor_prob=float(st["precursor_prob"]),
                    target=tgt.numpy().astype(np.float32, copy=True),
                )
            )
        if not kept_specs:
            continue
        counts["mol_ok"] += 1
        counts["spec_keep"] += len(kept_specs)
        out_mols.append(
            dict(
                smiles=smi,
                metric_ik14=mik14,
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


def build_v2_packed_cache(manifest_df: pd.DataFrame, cache_dir: Path, num_workers: int = 10) -> None:
    """Stream required rows from train.parquet by row-group and pack binary FIORA v2 training cache."""
    done_flag = cache_dir / ".cache_complete.json"
    if done_flag.is_file():
        print(f"[V2-CACHE] Reusing existing verified cache at {cache_dir}", flush=True)
        return

    t0 = time.time()
    cache_dir.mkdir(parents=True, exist_ok=True)
    need_idx = set(manifest_df["train_row_idx"].astype(int).tolist())
    meta_by_row = {
        int(r.train_row_idx): (str(r.smiles), str(r.metric_ik14), str(r.adduct), str(r.ce_steps_str), str(r.ingest_lib), float(r.precursor_mz))
        for r in manifest_df.itertuples(index=False)
    }
    print(f"[V2-CACHE] Streaming {len(need_idx)} target rows from train.parquet...", flush=True)

    pf = pq.ParquetFile(TRAIN_PARQUET)
    mol_groups: dict[tuple[str, str], list[tuple[int, str, str, str, float, np.ndarray, np.ndarray]]] = {}
    row_offset = 0
    for rg in range(pf.num_row_groups):
        n_rg = pf.metadata.row_group(rg).num_rows
        rg_lo, rg_hi = row_offset, row_offset + n_rg
        row_offset = rg_hi
        # Fast skip if no needed rows fall in this row group
        hits = [i for i in range(rg_lo, rg_hi) if i in need_idx]
        if not hits:
            continue
        tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
        mzs_col = tbl.column("ms2_mzs")
        its_col = tbl.column("ms2_normalized_intensities")
        for global_i in hits:
            loc_i = global_i - rg_lo
            smi, mik14, ad, ce_str, lib, pmz = meta_by_row[global_i]
            mz_a = np.asarray(mzs_col[loc_i].as_py(), dtype=np.float64)
            it_a = np.asarray(its_col[loc_i].as_py(), dtype=np.float64)
            mol_groups.setdefault((smi, mik14), []).append((global_i, ad, ce_str, lib, pmz, mz_a, it_a))

    mol_jobs = [(smi, mik14, srows) for (smi, mik14), srows in sorted(mol_groups.items())]
    del mol_groups
    print(f"[V2-CACHE] Loaded spectra for {len(mol_jobs)} unique mols in {time.time()-t0:.1f}s. Building FIORA graphs...", flush=True)

    chunk_sz = 128
    chunks = [mol_jobs[i : i + chunk_sz] for i in range(0, len(mol_jobs), chunk_sz)]
    all_mols: list[dict[str, Any]] = []
    tot_counts = {"mol_ok": 0, "mol_fail": 0, "spec_in": 0, "spec_dedup": 0, "spec_keep": 0}
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_v2_cache_worker_init,
        initargs=(str(FIORA_ROOT), str(SITE_DIR)),
    ) as ex:
        for ci, (m_list, c_dict) in enumerate(ex.map(_v2_cache_worker_chunk, chunks)):
            all_mols.extend(m_list)
            for k, v in c_dict.items():
                tot_counts[k] += v
            if (ci + 1) % 30 == 0 or (ci + 1) == len(chunks):
                print(
                    f"  [V2-CACHE] chunks {ci+1}/{len(chunks)} | mols_ok={tot_counts['mol_ok']} "
                    f"specs_kept={tot_counts['spec_keep']} dedup={tot_counts['spec_dedup']} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    n_mols = len(all_mols)
    assert n_mols > 0, "No molecules survived caching!"
    node_ptr = np.zeros(n_mols + 1, dtype=np.int64)
    edge_ptr = np.zeros(n_mols + 1, dtype=np.int64)
    for i, m in enumerate(all_mols):
        node_ptr[i + 1] = node_ptr[i] + m["n_nodes"]
        edge_ptr[i + 1] = edge_ptr[i] + m["n_edges"]

    tot_nodes, tot_edges = int(node_ptr[-1]), int(edge_ptr[-1])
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

    tot_tgt_len = sum(len(s["target"]) for m in all_mols for s in m["specs"])
    targets_flat = np.empty((tot_tgt_len,), dtype=np.float32)
    tgt_cursor = 0
    spec_rows_meta: list[dict[str, Any]] = []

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
        sf_pos[mi] = m["sf_pos"]
        sf_neg[mi] = m["sf_neg"]
        for s in m["specs"]:
            tl = len(s["target"])
            targets_flat[tgt_cursor : tgt_cursor + tl] = s["target"]
            spec_rows_meta.append(
                dict(
                    mol_idx=mi,
                    train_row_idx=s["train_row_idx"],
                    metric_ik14=s["metric_ik14"],
                    ingest_lib=s["ingest_lib"],
                    adduct=s["adduct"],
                    ce_steps_str=s["ce_steps_str"],
                    n_ce_steps=s["n_ce_steps"],
                    tgt_start=tgt_cursor,
                    tgt_len=tl,
                    num_peak_matches=s["num_peak_matches"],
                    coverage=s["coverage"],
                    precursor_prob=s["precursor_prob"],
                )
            )
            tgt_cursor += tl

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
    pd.DataFrame(spec_rows_meta).to_parquet(cache_dir / "train_specs.parquet", index=False)
    done_flag.write_text(
        json.dumps(
            dict(
                n_mols=n_mols,
                n_specs=len(spec_rows_meta),
                ce_idx=ce_idx,
                counts=tot_counts,
                elapsed_s=round(time.time() - t0, 1),
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print(f"[V2-CACHE] Saved {n_mols} mols, {len(spec_rows_meta)} specs -> {cache_dir} in {time.time()-t0:.1f}s", flush=True)


class PackedV2SteppedStore:
    """Contiguous mmap-backed FIORA v2 store supporting BOTH single-CE and stepped-CE `prob_avg`."""

    def __init__(self, cache_dir: Path, *, libs_filter: set[str] | None = None) -> None:
        meta_info = json.loads((cache_dir / ".cache_complete.json").read_text(encoding="utf8"))
        self.ce_idx = int(meta_info["ce_idx"])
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
        if libs_filter is not None:
            df = df[df["ingest_lib"].isin(libs_filter)].reset_index(drop=True)
        self.spec_df = df
        self.n_specs = len(df)
        self.mol_idx = df["mol_idx"].to_numpy(dtype=np.int64)
        self.is_pos = (df["adduct"].astype(str) == "[M+H]+").to_numpy(dtype=bool)
        self.ce_steps: list[tuple[float, ...]] = [
            tuple(float(x) for x in s.split(",")) for s in df["ce_steps_str"].astype(str).tolist()
        ]
        self.n_steps = np.array([len(t) for t in self.ce_steps], dtype=np.int64)
        self.tgt_start = df["tgt_start"].to_numpy(dtype=np.int64)
        self.tgt_len = df["tgt_len"].to_numpy(dtype=np.int64)
        self.eff_edges = (self.edge_ptr[self.mol_idx + 1] - self.edge_ptr[self.mol_idx]) * self.n_steps
        self.metric_ik14 = df["metric_ik14"].astype(str).to_numpy()
        self.ingest_lib = df["ingest_lib"].astype(str).to_numpy()

    def make_batch_stepped(self, idxs: np.ndarray, DataCls: Any, BatchCls: Any) -> tuple[Any, list[int], list[torch.Tensor]]:
        dlist = []
        step_counts: list[int] = []
        targets: list[torch.Tensor] = []
        for si in idxs:
            mi = int(self.mol_idx[si])
            n0, n1 = int(self.node_ptr[mi]), int(self.node_ptr[mi + 1])
            e0, e1 = int(self.edge_ptr[mi]), int(self.edge_ptr[mi + 1])
            ne = e1 - e0
            x_t = torch.from_numpy(self.node_features[n0:n1].astype(np.int64))
            ei_t = torch.from_numpy(self.edge_index[:, e0:e1].astype(np.int64))
            et_t = torch.from_numpy(self.edge_type[e0:e1].astype(np.int64))
            ea_t = torch.from_numpy(self.edge_attr[e0:e1].astype(np.int64))
            ec_t = torch.from_numpy(self.edge_elem_comp[e0:e1].copy())
            sl_t = torch.from_numpy(self.subgraph_idx_left[e0:e1].astype(np.int64))
            sr_t = torch.from_numpy(self.subgraph_idx_right[e0:e1].astype(np.int64))
            sf_base = self.sf_pos[mi] if self.is_pos[si] else self.sf_neg[mi]
            steps = self.ce_steps[si]
            step_counts.append(len(steps))
            t0_i, tl_i = int(self.tgt_start[si]), int(self.tgt_len[si])
            targets.append(torch.from_numpy(self.targets_flat[t0_i : t0_i + tl_i].copy()))
            for ce in steps:
                sf = sf_base.copy()
                sf[self.ce_idx] = float(ce) / 100.0
                sf_t = torch.from_numpy(sf).unsqueeze(0)
                dlist.append(
                    DataCls(
                        x=x_t,
                        edge_index=ei_t,
                        edge_type=et_t,
                        edge_attr=ea_t,
                        edge_elem_comp=ec_t,
                        subgraph_idx_left=sl_t,
                        subgraph_idx_right=sr_t,
                        static_graph_features=sf_t,
                        static_edge_features=sf_t.expand(ne, -1).contiguous(),
                    )
                )
        return BatchCls.from_data_list(dlist), step_counts, targets


def stepped_prob_avg_kl_loss(
    fragment_probs: torch.Tensor,
    segment_ptr: torch.Tensor,
    step_counts: list[int],
    targets: list[torch.Tensor],
) -> torch.Tensor:
    """Exact differentiable Pure-FP32 KL loss with `prob_avg` across CE steps for stepped-CE spectra."""
    losses = []
    g_cur = 0
    for k, tgt in zip(step_counts, targets):
        p0 = int(segment_ptr[g_cur].item())
        p1 = int(segment_ptr[g_cur + 1].item())
        L = p1 - p0
        if k == 1:
            prob = fragment_probs[p0:p1]
        else:
            p_end = int(segment_ptr[g_cur + k].item())
            prob = fragment_probs[p0:p_end].view(k, L).mean(dim=0)
        g_cur += k
        q = prob.clamp(min=1e-8)
        q = q / q.sum()
        t = tgt.to(q.device, non_blocking=True).clamp(min=0.0)
        t = t / t.sum().clamp(min=1e-8)
        kl = torch.sum(t * (torch.log(t.clamp(min=1e-8)) - torch.log(q)))
        losses.append(kl)
    return torch.stack(losses).mean()


def paired_mol_boot(cand_rr: dict[str, float], base_rr: dict[str, float], n_boot: int = 4000, seed: int = 42) -> dict[str, float]:
    keys = sorted(set(cand_rr) & set(base_rr))
    d = np.array([cand_rr[k] - base_rr[k] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return {
        "delta": round(float(d.mean()), 5),
        "ci_lo": round(float(np.quantile(means, 0.025)), 5),
        "ci_hi": round(float(np.quantile(means, 0.975)), 5),
        "p_gt0": round(float((means > 0).mean()), 4),
    }


class Fold1V2DevEvaluator:
    """Codex Round-3 Inference-Matched Fold-1 Dev Evaluator (stepped-CE `prob_avg` + Fold-1 NP/timsTOF dev!)."""

    def __init__(self, bundle: dict[str, Any], f1_extra_manifest: Path, num_workers: int = 10) -> None:
        t0 = time.time()
        self.bundle = bundle
        self.Data = bundle["Data"]
        self.Batch = bundle["Batch"]
        self.device = bundle["device"]

        # 1. Load P_HARD_f1 (N=100) and P_2K_f1 (N=400) — strictly Fold 1 ONLY!
        self.panels: dict[str, tuple[pd.DataFrame, dict[str, list]]] = {}
        all_smis: set[str] = set()
        for pname in ("P_HARD", "P_2K"):
            df, sp = load_panel_with_base_families(pname, fold=1)
            self.panels[pname] = (df, sp)
            all_smis.update(df["smiles"].astype(str).unique())

        # 2. Load Fold-1 extra calibration specs (stepped timsTOF + Fold-1 NP libs) from train.parquet
        self.extra_items: list[dict[str, Any]] = []
        if f1_extra_manifest.is_file():
            em = pd.read_parquet(f1_extra_manifest)
            need_rows = set(em["train_row_idx"].astype(int).tolist())
            meta_map = {int(r.train_row_idx): r for r in em.itertuples(index=False)}
            pf = pq.ParquetFile(TRAIN_PARQUET)
            off = 0
            for rg in range(pf.num_row_groups):
                n_rg = pf.metadata.row_group(rg).num_rows
                hits = [i for i in range(off, off + n_rg) if i in need_rows]
                if hits:
                    tbl = pf.read_row_group(rg, columns=["ms2_mzs", "ms2_normalized_intensities"])
                    mc, ic = tbl.column("ms2_mzs"), tbl.column("ms2_normalized_intensities")
                    for gi in hits:
                        li = gi - off
                        r = meta_map[gi]
                        qmz, qit = _clean_spectrum(
                            np.asarray(mc[li].as_py(), dtype=np.float64),
                            np.asarray(ic[li].as_py(), dtype=np.float64),
                            float(r.precursor_mz),
                        )
                        if len(qmz) >= 2:
                            steps = tuple(float(x) for x in str(r.ce_steps_str).split(","))
                            grp = "timsTOF_step" if str(r.ingest_lib) == "enveda-180" else "NP_lib"
                            self.extra_items.append(
                                dict(
                                    smiles=str(r.smiles),
                                    adduct=str(r.adduct),
                                    steps=steps,
                                    group=f"{grp}_{r.adduct}",
                                    qmz=qmz,
                                    qit=qit,
                                )
                            )
                            all_smis.add(str(r.smiles))
                off += n_rg

        # 3. Build compact Metabolite cache across all Fold-1 SMILES ONCE
        to_build = sorted(all_smis)
        chunk_sz = max(32, (len(to_build) + num_workers * 4 - 1) // (num_workers * 4))
        chunks = [to_build[i : i + chunk_sz] for i in range(0, len(to_build), chunk_sz)]
        params_str = json.dumps(bundle["params"])
        self.met_cache: dict[str, dict[str, Any] | None] = {}
        with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_worker_init,
            initargs=(str(FIORA_ROOT), str(SITE_DIR), params_str),
        ) as ex:
            for ch in ex.map(_worker_featurize_chunk, chunks):
                for s, ent in ch:
                    self.met_cache[s] = ent

        # Precompute exact canonical targets for extra_items (for exact macro_kl!) using extract_mol_training_record!
        self.extra_ready: list[dict[str, Any]] = []
        extra_rec_cache: dict[str, dict[str, Any] | None] = {}
        mods_l = ensure_fiora_imports(FIORA_ROOT, SITE_DIR)
        for it in self.extra_items:
            smi = it["smiles"]
            if self.met_cache.get(smi) is None:
                continue
            if smi not in extra_rec_cache:
                extra_rec_cache[smi] = extract_mol_training_record(
                    smi, mods_l, bundle["node"], bundle["bond"], bundle["setup_enc"], bundle["rt_enc"]
                )
            rec = extra_rec_cache[smi]
            if rec is None:
                continue
            tgt, st = match_spectrum_canonical(rec, it["qmz"], it["qit"])
            if tgt is None or st["num_peak_matches"] < 2:
                continue
            it2 = dict(it, tgt=tgt.numpy().astype(np.float64))
            self.extra_ready.append(it2)

        print(
            f"[F1-V2-DEV] Cached {len(self.met_cache)} Fold-1 SMILES & {len(self.extra_ready)} extra dev specs in {time.time()-t0:.1f}s",
            flush=True,
        )

    @torch.no_grad()
    def _predict_probs(self, model: torch.nn.Module, jobs: list[tuple[str, str, float]], batch_size: int = 256) -> dict[tuple[str, str, float], np.ndarray]:
        model.eval()
        out: dict[tuple[str, str, float], np.ndarray] = {}
        for i0 in range(0, len(jobs), batch_size):
            ch = jobs[i0 : i0 + batch_size]
            dlist = []
            for smi, ad, ce in ch:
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
            for j, key in enumerate(ch):
                out[key] = fp[int(ptr[j]) : int(ptr[j + 1])].copy()
        return out

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, baseline_rrs: dict[str, dict[str, float]] | None = None) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
        t0 = time.time()
        model.eval()

        # Collect ALL unique (smiles, adduct, ce) jobs across P_HARD_f1, P_2K_f1 (exact stepped prob_avg!) & extra_ready
        jobs_set: set[tuple[str, str, float]] = set()
        for pname, (df, sp) in self.panels.items():
            for mid, g in df.groupby("molecule_id", sort=False):
                slist = sp.get(str(mid), [])
                if not slist:
                    continue
                conds = {(ad, c) for ad, ev, steps, _, _ in slist for c in (steps if steps else (ev,))}
                for s in g["smiles"].astype(str).unique():
                    if self.met_cache.get(s) is not None:
                        for ad, c in conds:
                            jobs_set.add((s, ad, float(c)))
        for it in self.extra_ready:
            for c in it["steps"]:
                jobs_set.add((it["smiles"], it["adduct"], float(c)))

        pmap = self._predict_probs(model, sorted(jobs_set), batch_size=256)

        # 1. Extra Fold-1 stepped timsTOF & NP lib calibration
        by_grp: dict[str, dict[str, list[float]]] = {}
        for it in self.extra_ready:
            ent = self.met_cache[it["smiles"]]
            probs = np.mean([pmap[(it["smiles"], it["adduct"], float(c))] for c in it["steps"]], axis=0)
            smz, sit = _decode_sim_spectrum(ent, probs, it["adduct"])
            es = entropy_sim(it["qmz"], it["qit"], smz, sit)
            q = np.clip(probs.astype(np.float64), 1e-8, None)
            q /= q.sum()
            p = np.clip(it["tgt"], 0.0, None)
            p /= max(p.sum(), 1e-8)
            kl = float(np.sum(p * (np.log(np.clip(p, 1e-8, None)) - np.log(q))))
            d = by_grp.setdefault(it["group"], {"ent": [], "kl": []})
            d["ent"].append(es)
            d["kl"].append(kl)
        extra_summary = {
            k: {"n": len(v["ent"]), "ent": round(float(np.mean(v["ent"])), 4), "kl": round(float(np.mean(v["kl"])), 4)}
            for k, v in sorted(by_grp.items())
        }
        macro_ent_extra = float(np.mean([v["ent"] for v in extra_summary.values()])) if extra_summary else 0.0
        macro_kl_extra = float(np.mean([v["kl"] for v in extra_summary.values()])) if extra_summary else 0.0

        # 2. P_HARD_f1 (N=100) & P_2K_f1 (N=400) with EXACT stepped-CE prob_avg!
        sim_cache: dict[tuple[str, str, tuple[float, ...]], tuple[np.ndarray, np.ndarray]] = {}

        def _get_sim(s: str, ad: str, steps: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
            ck = (s, ad, steps)
            if ck not in sim_cache:
                pr = np.mean([pmap[(s, ad, float(c))] for c in steps], axis=0)
                sim_cache[ck] = _decode_sim_spectrum(self.met_cache[s], pr, ad)
            return sim_cache[ck]

        panel_res: dict[str, Any] = {}
        rr_maps: dict[str, dict[str, float]] = {}
        comb_rr: dict[str, float] = {}
        for pname in ("P_HARD", "P_2K"):
            df, sp = self.panels[pname]
            rr_m: dict[str, float] = {}
            r1s, r5s, aucs, pos_rrs, neg_rrs = [], [], [], [], []
            for mid, g in df.groupby("molecule_id", sort=False):
                mid_s = str(mid)
                slist = sp.get(mid_s, [])
                sc = []
                for s in g["smiles"].astype(str):
                    if (not slist) or (self.met_cache.get(s) is None):
                        sc.append(-1.0)
                    else:
                        vs = [
                            entropy_sim(qmz, qit, *_get_sim(s, ad, tuple(float(c) for c in (steps if steps else (ev,)))))
                            for ad, ev, steps, qmz, qit in slist
                        ]
                        sc.append(float(np.mean(vs)))
                arr = np.asarray(sc, dtype=np.float64)
                lbl = g["label"].to_numpy()
                o = np.argsort(-arr, kind="mergesort")
                pos = np.where(lbl[o] == 1)[0]
                rr = 1.0 / (pos[0] + 1) if len(pos) else 0.0
                rr_m[mid_s] = rr
                comb_rr[f"{pname}_{mid_s}"] = rr
                r1s.append(1.0 if rr == 1.0 else 0.0)
                r5s.append(1.0 if (len(pos) and pos[0] < 5) else 0.0)
                # Hard-negative pairwise AUC (truth > decoys)
                t_sc = arr[lbl == 1]
                d_sc = arr[lbl == 0]
                if len(t_sc) and len(d_sc) and np.max(arr) >= 0.0:
                    aucs.append(float((t_sc[0] > d_sc).mean() + 0.5 * (t_sc[0] == d_sc).mean()))
                pol = str(g["polarity_stratum"].iloc[0])
                if pol == "pos_only":
                    pos_rrs.append(rr)
                elif pol == "neg_only":
                    neg_rrs.append(rr)

            rr_maps[pname] = rr_m
            mrr = float(np.mean(list(rr_m.values())))
            r1 = float(np.mean(r1s))
            r5 = float(np.mean(r5s))
            auc = float(np.mean(aucs)) if aucs else 0.0
            comp = 0.50 * mrr + 0.20 * r1 + 0.15 * r5 + 0.15 * auc
            panel_res[pname] = {
                "mrr": round(mrr, 5),
                "r1": round(r1, 4),
                "r5": round(r5, 4),
                "auc": round(auc, 4),
                "composite": round(comp, 5),
                "pos_only_mrr": round(float(np.mean(pos_rrs)), 5) if pos_rrs else 0.0,
                "neg_only_mrr": round(float(np.mean(neg_rrs)), 5) if neg_rrs else 0.0,
            }
            if baseline_rrs and pname in baseline_rrs:
                panel_res[pname]["boot_vs_v1"] = paired_mol_boot(rr_m, baseline_rrs[pname])

        rr_maps["COMB"] = comb_rr
        m_comb = float(np.mean(list(comb_rr.values())))
        comp_comb = (100.0 * panel_res["P_HARD"]["composite"] + 400.0 * panel_res["P_2K"]["composite"]) / 500.0
        res: dict[str, Any] = {
            "M_fold1_step": round(m_comb, 5),
            "composite_fold1": round(comp_comb, 5),
            "macro_ent_extra": round(macro_ent_extra, 4),
            "macro_kl_extra": round(macro_kl_extra, 4),
            "panels": panel_res,
            "extra_cells": extra_summary,
            "eval_s": round(time.time() - t0, 1),
        }
        if baseline_rrs and "COMB" in baseline_rrs:
            res["comb_boot_vs_v1"] = paired_mol_boot(comb_rr, baseline_rrs["COMB"])
        return res, rr_maps


def update_ema(ema_state: dict[str, torch.Tensor], model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                ema_state[k].mul_(decay).add_(v.detach().cpu(), alpha=1.0 - decay)
            else:
                ema_state[k].copy_(v.detach().cpu())


def sample_molecule_balanced_epoch(store: PackedV2SteppedStore, rng: np.random.Generator, max_per_mol: int = 3) -> np.ndarray:
    """Codex Stage-1 molecule-balanced sampler so enveda-180 never drowns out NP libraries!"""
    df_idx = pd.DataFrame({"si": np.arange(store.n_specs, dtype=np.int64), "mik": store.metric_ik14})
    # Shuffle globally then take at most `max_per_mol` spectra per unique metric_ik14 per epoch!
    perm_all = rng.permutation(store.n_specs)
    df_shuf = df_idx.iloc[perm_all]
    picked = df_shuf.groupby("mik", sort=False).head(max_per_mol)["si"].to_numpy(dtype=np.int64)
    return picked[rng.permutation(len(picked))]


def train_loop(
    model: torch.nn.Module,
    store: PackedV2SteppedStore,
    dev_eval: Fold1V2DevEvaluator,
    base_rrs: dict[str, dict[str, float]],
    out_dir: Path,
    *,
    epochs: int,
    seed: int = 42,
    eff_batch_size: int = 64,
    max_micro_edges: int = 6000,
    warmup_steps: int = 400,
    lr_scale: float = 1.0,
    min_lr: float = 5e-6,
    head_only: bool = False,
    max_steps: int | None = None,
    mol_balanced_cap: int | None = None,
    ema_decay: float = 0.995,
    tag: str = "run",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    set_pure_fp32_determinism(seed)
    device = next(model.parameters()).device
    DataCls = dev_eval.Data
    BatchCls = dev_eval.Batch

    if head_only:
        for name, p in model.named_parameters():
            is_head = any(k in name.lower() for k in ("edge_module", "precursor_module"))
            p.requires_grad = is_head
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_tr > 0, "head_only found 0 trainable parameters!"
        print(f"[{tag}] Head-only mode (edge_module + precursor_module): {n_tr:,} trainable params", flush=True)
        opt_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 1e-4 * lr_scale, "base_lr": 1e-4 * lr_scale, "weight_decay": 1e-5}]
    else:
        for p in model.parameters():
            p.requires_grad = True
        opt_groups = build_fiora_param_groups(model)
        for g in opt_groups:
            g["lr"] *= lr_scale
            g["base_lr"] *= lr_scale

    optimizer = torch.optim.AdamW(opt_groups, betas=(0.9, 0.999), eps=1e-8)
    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    rng_est = np.random.default_rng(seed)
    est_n = len(sample_molecule_balanced_epoch(store, rng_est, mol_balanced_cap)) if mol_balanced_cap else store.n_specs
    steps_per_ep_est = max(1, est_n // eff_batch_size)
    total_steps = min(max_steps, steps_per_ep_est * epochs) if max_steps else steps_per_ep_est * epochs
    print(f"[{tag}] est_specs/ep={est_n} | steps/ep≈{steps_per_ep_est} | total_steps={total_steps} | lr_scale={lr_scale}", flush=True)

    history: list[dict[str, Any]] = []
    global_step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        if mol_balanced_cap:
            perm = sample_molecule_balanced_epoch(store, rng, mol_balanced_cap)
        else:
            perm = rng.permutation(store.n_specs)
        n_steps_ep = len(perm) // eff_batch_size
        perm = perm[: n_steps_ep * eff_batch_size]

        ep_loss_sum = 0.0
        ep_loss_n = 0
        nan_skips = 0
        for step_i in range(n_steps_ep):
            if max_steps is not None and global_step >= max_steps:
                break
            b_idx = perm[step_i * eff_batch_size : (step_i + 1) * eff_batch_size]
            for g in optimizer.param_groups:
                blr = g["base_lr"]
                if global_step < warmup_steps:
                    g["lr"] = blr * float(global_step + 1) / float(max(1, warmup_steps))
                else:
                    prog = min(1.0, float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
                    g["lr"] = min_lr + 0.5 * (blr - min_lr) * (1.0 + math.cos(math.pi * prog))

            optimizer.zero_grad(set_to_none=True)
            # Dynamic edge-capped microbatching (accounts for stepped-CE k copies!)
            micros: list[np.ndarray] = []
            cur_m: list[int] = []
            cur_e = 0
            for idx_i in b_idx:
                e_i = int(store.eff_edges[idx_i])
                if cur_m and cur_e + e_i > max_micro_edges:
                    micros.append(np.asarray(cur_m, dtype=np.int64))
                    cur_m = [int(idx_i)]
                    cur_e = e_i
                else:
                    cur_m.append(int(idx_i))
                    cur_e += e_i
            if cur_m:
                micros.append(np.asarray(cur_m, dtype=np.int64))

            step_loss = 0.0
            bad = False
            for mb in micros:
                batch, step_counts, targets = store.make_batch_stepped(mb, DataCls, BatchCls)
                batch = batch.to(device)
                pred = model(batch)
                loss = stepped_prob_avg_kl_loss(pred["fragment_probs"], pred["segment_ptr"], step_counts, targets)
                if not torch.isfinite(loss):
                    bad = True
                    break
                scale = float(len(mb)) / float(eff_batch_size)
                (loss * scale).backward()
                step_loss += float(loss.item()) * scale

            if bad:
                nan_skips += 1
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            update_ema(ema_state, model, decay=ema_decay)
            global_step += 1
            ep_loss_sum += step_loss
            ep_loss_n += 1

            if (step_i + 1) % 250 == 0 or (step_i + 1) == n_steps_ep or (max_steps is not None and global_step == max_steps):
                el = time.time() - t_ep
                sps = float((step_i + 1) * eff_batch_size) / max(el, 1e-3)
                print(
                    f"  [{tag} EP {ep}/{epochs}] step {step_i+1}/{n_steps_ep} (g={global_step}) | "
                    f"train_kl={ep_loss_sum/max(1,ep_loss_n):.4f} | lr={optimizer.param_groups[-1]['lr']:.2e} | "
                    f"{sps:.0f} spec/s | nan_skips={nan_skips}",
                    flush=True,
                )

        sd_ep = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(sd_ep, out_dir / f"{tag}_ep{ep}_state.pt")
        torch.save(ema_state, out_dir / f"{tag}_ep{ep}_ema_state.pt")

        dev_raw, _ = dev_eval.evaluate(model, baseline_rrs=base_rrs)
        # Also evaluate EMA checkpoint cleanly!
        model.load_state_dict({k: v.to(device) for k, v in ema_state.items()}, strict=True)
        dev_ema, _ = dev_eval.evaluate(model, baseline_rrs=base_rrs)
        model.load_state_dict({k: v.to(device) for k, v in sd_ep.items()}, strict=True)

        rec = {
            "epoch": ep,
            "global_step": global_step,
            "train_kl": round(ep_loss_sum / max(1, ep_loss_n), 5),
            "nan_skips": nan_skips,
            "ep_train_s": round(time.time() - t_ep, 1),
            "dev_raw": dev_raw,
            "dev_ema": dev_ema,
        }
        history.append(rec)
        print(f"[{tag} EP {ep} RAW FOLD-1] {json.dumps(dev_raw)}", flush=True)
        print(f"[{tag} EP {ep} EMA FOLD-1] {json.dumps(dev_ema)}", flush=True)
        (out_dir / f"{tag}_history.json").write_text(
            json.dumps({"tag": tag, "elapsed_s": round(time.time() - t0, 1), "history": history}, indent=2),
            encoding="utf8",
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if max_steps is not None and global_step >= max_steps:
            break

    return {"tag": tag, "history": history, "elapsed_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["smoke_30k", "stage1_all", "stage2_timstof"])
    ap.add_argument("--init-ckpt", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--mol-cap", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    set_pure_fp32_determinism(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32

    f1_extra = V2_ROOT / "manifest_f1_dev_extra.parquet"

    if args.stage == "smoke_30k":
        out_dir = Path(args.out_dir) if args.out_dir else (V2_ROOT / "smoke_30k_run")
        cache_dir = V2_ROOT / "cache_smoke_30k"
        man = pd.read_parquet(V2_ROOT / "manifest_smoke_30k.parquet")
        build_v2_packed_cache(man, cache_dir, num_workers=args.workers)
        store = PackedV2SteppedStore(cache_dir)

        # Evaluate v1 cold_decoy_seed42 as our EXACT baseline on Fold-1!
        b_v1 = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=V1_COLD_SEED42)
        dev_eval = Fold1V2DevEvaluator(b_v1, f1_extra, num_workers=args.workers)
        v1_dev, v1_rrs = dev_eval.evaluate(b_v1["model"])
        print(f"[BASELINE V1 cold_decoy_seed42 FOLD-1] {json.dumps(v1_dev)}", flush=True)

        # Codex Killer Smoke Test A: Head-only adaptation (450 steps from v1 on 30k NP + stepped-CE!)
        res_head = train_loop(
            b_v1["model"], store, dev_eval, v1_rrs, out_dir,
            epochs=2, seed=args.seed, warmup_steps=50, lr_scale=0.5, head_only=True, max_steps=450,
            ema_decay=0.98, tag="smoke_head_from_v1",
        )

        # Codex Killer Smoke Test B: Full gentle adaptation (2 epochs from v1 on 30k NP + stepped-CE!)
        b_v1_full = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=V1_COLD_SEED42)
        res_full = train_loop(
            b_v1_full["model"], store, dev_eval, v1_rrs, out_dir,
            epochs=2, seed=args.seed, warmup_steps=100, lr_scale=0.35, head_only=False,
            ema_decay=0.99, tag="smoke_full_from_v1",
        )

        (out_dir / "smoke_summary.json").write_text(
            json.dumps({"v1_baseline": v1_dev, "smoke_head": res_head, "smoke_full": res_full}, indent=2),
            encoding="utf8",
        )
        print("[SMOKE_30K COMPLETE]", flush=True)

    elif args.stage == "stage1_all":
        out_dir = Path(args.out_dir) if args.out_dir else (V2_ROOT / f"stage1_all_seed{args.seed}")
        cache_dir = V2_ROOT / "cache_clean_all_v2"
        man = pd.read_parquet(V2_ROOT / "manifest_clean_all.parquet")
        # Cap <= 8 spectra per unique metric_ik14 stratified across (adduct, is_stepped) before caching
        # (preserves full pos+neg single+stepped timsTOF diversity for Stage 2; Stage 1 samples <= mol_cap per epoch!)
        man_s = man.sample(frac=1.0, random_state=args.seed).groupby(["metric_ik14", "adduct", "is_stepped"], sort=False).head(3)
        man_s = man_s.groupby("metric_ik14", sort=False).head(8).reset_index(drop=True)
        print(f"[STAGE1] Capped clean manifest: {len(man_s)} specs across {man_s['metric_ik14'].nunique()} unique metric_ik14s", flush=True)
        build_v2_packed_cache(man_s, cache_dir, num_workers=args.workers)
        store = PackedV2SteppedStore(cache_dir)

        b_v1 = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=V1_COLD_SEED42)
        dev_eval = Fold1V2DevEvaluator(b_v1, f1_extra, num_workers=args.workers)
        v1_dev, v1_rrs = dev_eval.evaluate(b_v1["model"])
        print(f"[BASELINE V1 FOLD-1] {json.dumps(v1_dev)}", flush=True)
        del b_v1
        torch.cuda.empty_cache()

        init_pt = Path(args.init_ckpt) if args.init_ckpt else None
        b_s1 = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=init_pt)
        train_loop(
            b_s1["model"], store, dev_eval, v1_rrs, out_dir,
            epochs=args.epochs, seed=args.seed, warmup_steps=600, lr_scale=args.lr_scale,
            mol_balanced_cap=args.mol_cap, ema_decay=0.995, tag="stage1_all",
        )

    elif args.stage == "stage2_timstof":
        assert args.init_ckpt is not None, "--init-ckpt required for stage2_timstof!"
        out_dir = Path(args.out_dir) if args.out_dir else (V2_ROOT / f"stage2_timstof_seed{args.seed}")
        cache_dir = V2_ROOT / "cache_clean_all_v2"
        store = PackedV2SteppedStore(cache_dir, libs_filter={"enveda-180"})
        print(f"[STAGE2] Pure timsTOF store: {store.n_specs} specs (single + stepped-CE prob_avg)", flush=True)

        b_v1 = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=V1_COLD_SEED42)
        dev_eval = Fold1V2DevEvaluator(b_v1, f1_extra, num_workers=args.workers)
        v1_dev, v1_rrs = dev_eval.evaluate(b_v1["model"])
        print(f"[BASELINE V1 FOLD-1] {json.dumps(v1_dev)}", flush=True)
        del b_v1
        torch.cuda.empty_cache()

        b_s2 = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=Path(args.init_ckpt))
        train_loop(
            b_s2["model"], store, dev_eval, v1_rrs, out_dir,
            epochs=args.epochs, seed=args.seed, warmup_steps=400, lr_scale=args.lr_scale,
            mol_balanced_cap=None, ema_decay=0.995, tag="stage2_timstof",
        )


if __name__ == "__main__":
    main()
