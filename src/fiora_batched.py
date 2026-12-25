#!/usr/bin/env python3
"""Fast, Pure-FP32, Batched FIORA-OS v1.0.0 Scorer (Exact Parity with Official `fiora_score.py`).

Optimizations over single-item `fiora_score.py` (zero algorithmic approximations):
  1. Unique-SMILES `Metabolite` graph + `fragment_MOL(depth=1)` caching with optional multi-process build.
  2. Batched PyG `Batch.from_data_list` Pure-FP32 GPU inference (`batch_size=128`) using native `segment_ptr`.
  3. Fast vectorized extraction of `(mz, intensity)` from `(fragment_probs, edge_map)` matching
     `SimulationFramework.simulate_spectrum(..., min_intensity=0.001, merge_fragment_duplicates=True)`
     and exact Li et al. (2021) weighted spectral entropy similarity (`tol=0.01 Da`).
"""
from __future__ import annotations

import glob
import math
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

MODES = ("[M+H]+", "[M-H]-", "[M]+", "[M]-")


def _clean_spectrum(mz: Any, it: Any, prec: float, floor: float = 0.01, topk: int = 150) -> tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if mz.ndim != 1 or it.ndim != 1 or len(mz) != len(it) or not np.isfinite(prec):
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    k = np.isfinite(mz) & (mz > 0.0) & (mz <= prec + 1.0) & np.isfinite(it) & (it > 0.0)
    mz, it = mz[k], it[k]
    if len(it) == 0:
        return mz, it
    k = it >= floor * it.max()
    mz, it = mz[k], it[k]
    if len(it) > topk:
        o = np.argsort(-it)[:topk]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    return mz[o], it[o]


def _entropy_weight(p: np.ndarray) -> np.ndarray:
    p = p / p.sum()
    s = float(-np.sum(p * np.log(p)))
    if s < 3.0:
        p = p ** (0.25 + 0.25 * s)
        p = p / p.sum()
    return p


def entropy_sim(mz1: np.ndarray, i1: np.ndarray, mz2: np.ndarray, i2: np.ndarray, tol: float = 0.01) -> float:
    """Exact Li et al. (2021) weighted spectral entropy similarity matching `fiora_score.py`."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0
    a = _entropy_weight(np.asarray(i1, dtype=np.float64))
    b = _entropy_weight(np.asarray(i2, dtype=np.float64))
    used = np.zeros(len(mz2), dtype=bool)
    ua = np.zeros(len(mz1), dtype=bool)
    merged: list[float] = []
    for i in np.argsort(-a):
        j0 = int(np.searchsorted(mz2, mz1[i] - tol))
        j1 = int(np.searchsorted(mz2, mz1[i] + tol, "right"))
        best, bj = -1.0, -1
        for j in range(j0, j1):
            if not used[j] and b[j] > best:
                best, bj = float(b[j]), j
        if bj >= 0:
            used[bj] = True
            ua[i] = True
            merged.append(float(a[i] + b[bj]))
    rest = np.concatenate([a[~ua], b[~used], np.asarray(merged, dtype=np.float64)])
    ab = rest * 0.5
    ab = ab[ab > 0.0]
    a_pos = a[a > 0.0]
    b_pos = b[b > 0.0]
    sa = float(-np.sum(a_pos * np.log(a_pos)))
    sb = float(-np.sum(b_pos * np.log(b_pos)))
    sab = float(-np.sum(ab * np.log(ab)))
    return float(max(0.0, 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)))


def energy_ev(ce_ev: Any) -> float | None:
    try:
        vals = np.atleast_1d(np.asarray(ce_ev, dtype=np.float64))
        if not np.isfinite(vals).all():
            return None
        ev = float(vals.mean()) if len(vals) else float("nan")
    except (ValueError, TypeError):
        return None
    return ev if np.isfinite(ev) and 1.0 < ev <= 100.0 else None


def ensure_fiora_imports(fiora_pkg_root: Path, site_dir: Path) -> dict[str, Any]:
    """Install offline wheels safely (Python 3.12 & 3.13 compatible) and import FIORA v1.0.0."""
    site_dir.mkdir(parents=True, exist_ok=True)
    if not (site_dir / ".installed_ok").is_file():
        all_whls = sorted(glob.glob(str(fiora_pkg_root / "wheels" / "*.whl")))
        # Always install pure-Python wheels (`*-none-any.whl`) first: works on Python 3.12 AND 3.13!
        pure_whls = [w for w in all_whls if w.endswith("-none-any.whl")]
        if pure_whls:
            r = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir)] + pure_whls,
                capture_output=True, text=True,
            )
            if r.returncode != 0:
                raise RuntimeError(f"FIORA pure-Python wheel install failed: {r.stderr[-400:]}")
        # Optional native wheels (e.g. torch_scatter cp312): install ONLY if matching current Python ABI;
        # PyG 2.6.1 has native PyTorch scatter built in so FIORA runs identically on Python 3.13 without torch_scatter!
        py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
        for w in all_whls:
            if w.endswith("-none-any.whl"):
                continue
            if py_tag in os.path.basename(w):
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--target", str(site_dir), w],
                    capture_output=True, text=True,
                )
        (site_dir / ".installed_ok").write_text("ok\n", encoding="utf8")

    for p in (str(site_dir), str(fiora_pkg_root / "source")):
        if p not in sys.path:
            sys.path.insert(0, p)

    warnings.filterwarnings("ignore")
    # Offline Kaggle safety: `FioraModel.load_from_state_dict` never calls `dill`, and `treelib`
    # only imports `six.python_2_unicode_compatible` & `six.iteritems`. Provide minimal fallbacks
    # ONLY if absent in the environment so offline inference never fails on optional pure-Python deps.
    import types as _types
    try:
        import dill  # noqa: F401
    except ImportError:
        sys.modules["dill"] = _types.ModuleType("dill")
    try:
        import six  # noqa: F401
    except ImportError:
        _six = _types.ModuleType("six")
        _six.python_2_unicode_compatible = lambda cls: cls
        _six.iteritems = lambda d: d.items()
        _six.itervalues = lambda d: d.values()
        _six.iterkeys = lambda d: d.keys()
        _six.string_types = (str,)
        _six.integer_types = (int,)
        _six.PY2 = False
        _six.PY3 = True
        sys.modules["six"] = _six
    import torch_geometric  # noqa: F401
    from torch_geometric.data import Batch, Data
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    from fiora.GNN.AtomFeatureEncoder import AtomFeatureEncoder
    from fiora.GNN.BondFeatureEncoder import BondFeatureEncoder
    from fiora.GNN.CovariateFeatureEncoder import CovariateFeatureEncoder
    from fiora.GNN.FioraModel import FioraModel
    from fiora.MOL.Metabolite import Metabolite
    from fiora.MOL.constants import DEFAULT_MODE_MAP

    return dict(
        Batch=Batch,
        Data=Data,
        AtomFeatureEncoder=AtomFeatureEncoder,
        BondFeatureEncoder=BondFeatureEncoder,
        CovariateFeatureEncoder=CovariateFeatureEncoder,
        FioraModel=FioraModel,
        Metabolite=Metabolite,
        DEFAULT_MODE_MAP=DEFAULT_MODE_MAP,
    )


def load_fiora_bundle(
    fiora_pkg_root: Path,
    site_dir: Path,
    *,
    device: str = "cuda",
    state_pt: Path | None = None,
) -> dict[str, Any]:
    mods = ensure_fiora_imports(fiora_pkg_root, site_dir)
    base_hits = sorted(glob.glob(str(fiora_pkg_root / "**" / "fiora_OS_v1.0.0_state.pt"), recursive=True))
    if not base_hits:
        raise FileNotFoundError(f"fiora_OS_v1.0.0_state.pt not found under {fiora_pkg_root}")
    base_state_pt = Path(base_hits[0])
    model = mods["FioraModel"].load_from_state_dict(str(base_state_pt).replace("_state.pt", ".pt"))
    if state_pt is not None and Path(state_pt).resolve() != base_state_pt.resolve():
        raw_sd = torch.load(str(state_pt), map_location="cpu", weights_only=True)
        sd = raw_sd["state_dict"] if (isinstance(raw_sd, dict) and "state_dict" in raw_sd) else raw_sd
        model.load_state_dict(sd, strict=True)
    model = model.eval().to(device)
    # Fix upstream FIORA batching bug: padding `-1` in `subgraph_idx_{left,right}` must be masked
    # BEFORE adding `batch.ptr[edge_batch_map]`, otherwise graph g>=1 turns `-1` into node `ptr[g]-1`!
    def _fixed_concat_node_pairs(X, batch, _em=model.edge_module):
        src, dst = batch["edge_index"]
        node_pairs = torch.cat([X[src], X[dst]], dim=1)
        if _em.subgraph_features:
            num_edges = batch.edge_index.size(1)
            edge_batch_map = batch.batch[batch.edge_index[0]]
            ptr_off = batch.ptr[edge_batch_map].unsqueeze(1)
            raw_left = batch.subgraph_idx_left
            raw_right = batch.subgraph_idx_right
            left_mask = raw_left.flatten() != -1
            right_mask = raw_right.flatten() != -1
            left_flat = (raw_left + ptr_off).flatten()
            right_flat = (raw_right + ptr_off).flatten()
            left_batch_vec = torch.arange(num_edges, device=X.device).repeat_interleave(raw_left.size(1))
            right_batch_vec = torch.arange(num_edges, device=X.device).repeat_interleave(raw_right.size(1))
            pooled_left = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
            pooled_right = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
            if left_mask.any():
                pooled_left = _em.pooling_func(X[left_flat[left_mask]], left_batch_vec[left_mask], size=num_edges)
            if right_mask.any():
                pooled_right = _em.pooling_func(X[right_flat[right_mask]], right_batch_vec[right_mask], size=num_edges)
            subgraph_features = torch.cat([pooled_left, pooled_right], dim=1)
            node_pairs = torch.cat([node_pairs, subgraph_features, batch["edge_elem_comp"]], dim=1)
        return node_pairs
    model.edge_module.concat_node_pairs = _fixed_concat_node_pairs
    params = model.model_params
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
    return dict(
        **mods,
        model=model,
        params=params,
        node=node,
        bond=bond,
        setup_enc=setup_enc,
        rt_enc=rt_enc,
        device=device,
        fiora_pkg_root=str(fiora_pkg_root),
        site_dir=str(site_dir),
    )


def _extract_compact_metabolite(smi: str, mods: dict[str, Any], node: Any, bond: Any, setup_enc: Any, rt_enc: Any) -> dict[str, Any] | None:
    """Build static graph tensors + compact fragment m/z map ONCE per unique SMILES."""
    try:
        m = mods["Metabolite"](smi)
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(node, bond)
        # Dummy metadata solely to allow fragment_MOL(depth=1) + extract_subgraph_features_from_edges
        m.add_metadata({"name": "q", "collision_energy": 40.0, "instrument": "HCD", "precursor_mode": "[M+H]+"}, setup_enc, rt_enc)
        m.fragment_MOL(depth=1)
        if m.edges is None or len(m.edges) == 0:
            return None
        mode_map = mods["DEFAULT_MODE_MAP"]
        n_modes = len(mode_map)
        edge_map = m.fragmentation_tree.edge_map
        prec_obj = edge_map[None]
        prec_mzs = {ad: float(prec_obj.mz[ad]) for ad in MODES if ad in prec_obj.mz}
        prec_smi = str(prec_obj.smiles)

        # Precompute flat (edge_flat_idx, mz, frag_smi, mode_key) entries for fast spectrum decoding
        flat_indices: list[int] = []
        flat_mzs: list[float] = []
        flat_ann_pos: list[str] = []
        flat_ann_neg: list[str] = []
        for i, edge in enumerate(m.edges_as_tuples):
            if edge[0] > edge[1]:
                continue
            frags = edge_map.get(edge)
            if not frags:
                continue
            lf = frags.get("left")
            if lf:
                for mode, idx in mode_map.items():
                    flat_indices.append(i * (2 * n_modes) + idx)
                    flat_mzs.append(float(lf.mz[mode]))
                    flat_ann_pos.append(lf.smiles + "//" + mode)
                    flat_ann_neg.append(lf.smiles + "//" + mode.replace("]+", "]-"))
            rf = frags.get("right")
            if rf:
                for mode, idx in mode_map.items():
                    ridx = (idx + n_modes) % (2 * n_modes)
                    flat_indices.append(i * (2 * n_modes) + ridx)
                    flat_mzs.append(float(rf.mz[mode]))
                    flat_ann_pos.append(rf.smiles + "//" + mode)
                    flat_ann_neg.append(rf.smiles + "//" + mode.replace("]+", "]-"))

        # Pre-encode static setup/rt arrays per precursor_mode (pure numpy, 100% pickleable with zero torch fd sharing!)
        sf_by_mode: dict[str, np.ndarray] = {}
        rf_by_mode: dict[str, np.ndarray] = {}
        ce_idx = int(setup_enc.one_hot_mapper["collision_energy"])
        for ad in MODES:
            md = {
                "name": "q",
                "collision_energy": 0.0,
                "molecular_weight": float(m.ExactMolWeight),
                "precursor_mode": ad,
                "instrument": "HCD",
            }
            sf_by_mode[ad] = setup_enc.encode(1, md, G=m.Graph).float().cpu().numpy().copy()
            rf_by_mode[ad] = rt_enc.encode(1, md, G=m.Graph).float().cpu().numpy().copy()

        return dict(
            smiles=smi,
            ce_idx=ce_idx,
            sf_by_mode=sf_by_mode,
            rf_by_mode=rf_by_mode,
            node_features=m.node_features.cpu().numpy().copy(),
            edge_index=m.edges.t().contiguous().cpu().numpy().copy(),
            edge_type=m.edge_bond_types.cpu().numpy().copy(),
            edge_attr=m.bond_features.cpu().numpy().copy(),
            edge_elem_comp=m.subgraph_elem_comp.cpu().numpy().copy(),
            subgraph_idx_left=m.subgraph_idx_left.cpu().numpy().copy(),
            subgraph_idx_right=m.subgraph_idx_right.cpu().numpy().copy(),
            n_edges=int(m.edges.shape[0]),
            prec_mzs=prec_mzs,
            prec_smi=prec_smi,
            flat_indices=np.asarray(flat_indices, dtype=np.int64),
            flat_mzs=np.asarray(flat_mzs, dtype=np.float64),
            flat_ann_pos=flat_ann_pos,
            flat_ann_neg=flat_ann_neg,
        )
    except Exception:
        return None


_WORKER_CTX: dict[str, Any] = {}


def _worker_init(fiora_pkg_root: str, site_dir: str, params_json_str: str) -> None:
    import json as _json
    mods = ensure_fiora_imports(Path(fiora_pkg_root), Path(site_dir))
    params = _json.loads(params_json_str)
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
    _WORKER_CTX.update(mods=mods, node=node, bond=bond, setup_enc=setup_enc, rt_enc=rt_enc)


def _worker_featurize_chunk(smis: list[str]) -> list[tuple[str, dict[str, Any] | None]]:
    out = []
    for s in smis:
        out.append((s, _extract_compact_metabolite(s, _WORKER_CTX["mods"], _WORKER_CTX["node"], _WORKER_CTX["bond"], _WORKER_CTX["setup_enc"], _WORKER_CTX["rt_enc"])))
    return out


def _decode_sim_spectrum(entry: dict[str, Any], sim_probs: np.ndarray, precursor_mode: str, min_intensity: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to `SimulationFramework.simulate_spectrum` (merged duplicates, sorted ascending mz)."""
    prec_mz = entry["prec_mzs"].get(precursor_mode)
    if prec_mz is None:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    prec_prob = float(sim_probs[-1])
    prec_ann = entry["prec_smi"] + "//" + precursor_mode

    peak_map: dict[tuple[float, str], float] = {(prec_mz, prec_ann): prec_prob}
    edge_probs = sim_probs[:-2]
    f_idx = entry["flat_indices"]
    if len(f_idx) > 0:
        vals = edge_probs[f_idx]
        keep = np.where(vals > min_intensity)[0]
        if len(keep) > 0:
            anns = entry["flat_ann_pos"] if precursor_mode == "[M+H]+" else entry["flat_ann_neg"]
            f_mzs = entry["flat_mzs"]
            for k in keep.tolist():
                key = (float(f_mzs[k]), anns[k])
                peak_map[key] = peak_map.get(key, 0.0) + float(vals[k])

    mzs = np.fromiter((k[0] for k in peak_map.keys()), dtype=np.float64, count=len(peak_map))
    its = np.fromiter(peak_map.values(), dtype=np.float64, count=len(peak_map))
    o = np.argsort(mzs)
    return mzs[o], its[o]


def score_fiora_batched(
    bundle: dict[str, Any],
    specs_by_mid: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]],
    cands_by_mid: dict[str, list[str]],
    *,
    batch_size: int = 128,
    num_workers: int = 4,
    met_cache: dict[str, dict[str, Any] | None] | None = None,
    log_prefix: str = "[FIORA-Batch]",
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, dict[str, float]]], dict[str, Any]]:
    """Score all `(mid, smiles)` pairs using batched GPU Pure-FP32 FIORA inference.

    Args:
        specs_by_mid: `{mid: [(adduct, ce_ev_float, clean_mz_arr, clean_it_arr), ...]}`
        cands_by_mid: `{mid: [smiles, ...]}`
    Returns:
        `(scores, by_mode_scores, stats)` matching `fiora_score.score_candidates`.
    """
    import json as _json

    t0 = time.time()
    cache = met_cache if met_cache is not None else {}

    # 1. Collect unique candidate SMILES that belong to molecules with >=1 valid query condition
    needed_smis: set[str] = set()
    mid_conds: dict[str, list[tuple[str, float]]] = {}
    for mid, cs in cands_by_mid.items():
        slist = specs_by_mid.get(mid, [])
        if not slist:
            continue
        conds = sorted({(ad, ev) for ad, ev, _, _ in slist})
        mid_conds[mid] = conds
        for s in cs:
            if s not in cache:
                needed_smis.add(s)

    # 2. Build missing Metabolite graphs (parallel CPU if num_workers > 1 and many SMILES)
    t_feat = time.time()
    to_build = sorted(needed_smis)
    if to_build:
        if num_workers > 1 and len(to_build) >= 64:
            chunk_sz = max(16, (len(to_build) + num_workers * 4 - 1) // (num_workers * 4))
            chunks = [to_build[i : i + chunk_sz] for i in range(0, len(to_build), chunk_sz)]
            params_str = _json.dumps(bundle["params"])
            import multiprocessing as _mp
            with ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=_mp.get_context("spawn"),
                initializer=_worker_init,
                initargs=(bundle["fiora_pkg_root"], bundle["site_dir"], params_str),
            ) as ex:
                for res_chunk in ex.map(_worker_featurize_chunk, chunks):
                    for s, entry in res_chunk:
                        cache[s] = entry
        else:
            for s in to_build:
                cache[s] = _extract_compact_metabolite(s, bundle, bundle["node"], bundle["bond"], bundle["setup_enc"], bundle["rt_enc"])
    dt_feat = time.time() - t_feat

    # 3. Collect unique `(smiles, adduct, ce_ev)` prediction jobs across ALL molecules!
    t_gpu = time.time()
    unique_jobs: dict[tuple[str, str, float], int] = {}
    job_list: list[tuple[str, str, float]] = []
    for mid, conds in mid_conds.items():
        for smi in cands_by_mid[mid]:
            if cache.get(smi) is None:
                continue
            for ad, ev in conds:
                key = (smi, ad, ev)
                if key not in unique_jobs:
                    unique_jobs[key] = len(job_list)
                    job_list.append(key)

    # Run batched Pure-FP32 PyG forward pass on GPU
    Data = bundle["Data"]
    Batch = bundle["Batch"]
    model = bundle["model"]
    setup_enc = bundle["setup_enc"]
    rt_enc = bundle["rt_enc"]
    device = bundle["device"]

    pred_spectra: dict[tuple[str, str, float], tuple[np.ndarray, np.ndarray]] = {}
    n_jobs = len(job_list)
    with torch.inference_mode():
        for start in range(0, n_jobs, batch_size):
            sub_jobs = job_list[start : start + batch_size]
            data_list = []
            valid_jobs = []
            for smi, ad, ev in sub_jobs:
                ent = cache[smi]
                assert ent is not None
                sf = torch.from_numpy(ent["sf_by_mode"][ad].copy())
                sf[0, ent["ce_idx"]] = float(ev) / 100.0
                rf = torch.from_numpy(ent["rf_by_mode"][ad])
                sf_edge = sf.repeat(ent["n_edges"], 1)
                data_list.append(
                    Data(
                        x=torch.from_numpy(ent["node_features"]),
                        edge_index=torch.from_numpy(ent["edge_index"]),
                        edge_type=torch.from_numpy(ent["edge_type"]),
                        edge_attr=torch.from_numpy(ent["edge_attr"]),
                        edge_elem_comp=torch.from_numpy(ent["edge_elem_comp"]),
                        subgraph_idx_left=torch.from_numpy(ent["subgraph_idx_left"]),
                        subgraph_idx_right=torch.from_numpy(ent["subgraph_idx_right"]),
                        static_graph_features=sf,
                        static_edge_features=sf_edge,
                        static_rt_features=rf,
                    )
                )
                valid_jobs.append((smi, ad, ev))
            if not data_list:
                continue
            batch = Batch.from_data_list(data_list).to(device)
            out_dict = model(batch, with_RT=False, with_CCS=False)
            probs = out_dict["fragment_probs"].detach().float().cpu().numpy()
            seg = out_dict["segment_ptr"].detach().cpu().numpy()
            for j, (smi, ad, ev) in enumerate(valid_jobs):
                p_slice = probs[int(seg[j]) : int(seg[j + 1])]
                if len(p_slice) > 2 and np.isfinite(p_slice).all():
                    pred_spectra[(smi, ad, ev)] = _decode_sim_spectrum(cache[smi], p_slice, ad)
    dt_gpu = time.time() - t_gpu

    # 4. Score query spectra with exact weighted spectral entropy similarity
    t_sim = time.time()
    scores: dict[str, dict[str, float | None]] = {}
    by_mode: dict[str, dict[str, dict[str, float]]] = {}
    n_valid = 0
    for mid, cs in cands_by_mid.items():
        slist = specs_by_mid.get(mid, [])
        conds = mid_conds.get(mid, [])
        res_m: dict[str, float | None] = {}
        bm_m: dict[str, dict[str, float]] = {}
        for smi in cs:
            if not conds or cache.get(smi) is None:
                res_m[smi] = None
                continue
            if not all((smi, ad, ev) in pred_spectra and len(pred_spectra[(smi, ad, ev)][1]) > 0 for ad, ev in conds):
                res_m[smi] = None
                continue
            sims: list[float] = []
            bm_acc: dict[str, list[float]] = {}
            ok = True
            for ad, ev, qmz, qit in slist:
                pm, pi = pred_spectra[(smi, ad, ev)]
                val = entropy_sim(qmz, qit, pm, pi)
                if not np.isfinite(val):
                    ok = False
                    break
                sims.append(val)
                bm_acc.setdefault(ad, []).append(val)
            if ok and sims:
                res_m[smi] = float(np.mean(sims))
                bm_m[smi] = {a: float(np.mean(v)) for a, v in bm_acc.items()}
                n_valid += 1
            else:
                res_m[smi] = None
        scores[mid] = res_m
        by_mode[mid] = bm_m
    dt_sim = time.time() - t_sim
    stats = dict(
        unique_smiles_built=len(to_build),
        unique_jobs=n_jobs,
        valid_scores=n_valid,
        feat_s=round(dt_feat, 2),
        gpu_s=round(dt_gpu, 2),
        sim_s=round(dt_sim, 2),
        total_s=round(time.time() - t0, 2),
    )
    print(f"{log_prefix} {stats}", flush=True)
    return scores, by_mode, stats


def parse_ce_steps_tuple(ce_ev: Any) -> tuple[float, ...] | None:
    """Parse scalar or stepped `collision_energy_ev` into sorted unique positive CE steps in (1, 100]."""
    try:
        vals = np.atleast_1d(np.asarray(ce_ev, dtype=np.float64))
    except (ValueError, TypeError):
        return None
    if vals.size == 0 or not np.isfinite(vals).all():
        return None
    steps = sorted({round(float(v), 3) for v in vals.tolist() if 1.0 < float(v) <= 100.0})
    return tuple(steps) if steps else None


def score_dual_fiora_stepped(
    bundle_frozen: dict[str, Any],
    bundle_timstof: dict[str, Any],
    specs_by_mid: dict[str, list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]]],
    cands_by_mid: dict[str, list[str]],
    *,
    batch_size: int = 128,
    num_workers: int = 1,
    met_cache: dict[str, dict[str, Any] | None] | None = None,
    log_prefix: str = "[Dual-FIORA-Stepped]",
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]], dict[str, Any]]:
    """Score all `(mid, smiles)` pairs with BOTH Frozen FIORA-OS and FIORA-timsTOF using
    shared Metabolite featurization and general stepped-CE `prob_avg` (average edge probs across CE steps
    BEFORE spectrum decoding). Pure FP32, zero approximations.
    """
    import json as _json

    t0 = time.time()
    cache = met_cache if met_cache is not None else {}

    needed_smis: set[str] = set()
    mid_conds: dict[str, list[tuple[str, float]]] = {}
    for mid, cs in cands_by_mid.items():
        slist = specs_by_mid.get(mid, [])
        if not slist:
            continue
        conds = sorted({(ad, c) for ad, steps, _, _ in slist for c in steps})
        mid_conds[mid] = conds
        for s in cs:
            if s not in cache:
                needed_smis.add(s)

    t_feat = time.time()
    to_build = sorted(needed_smis)
    if to_build:
        if num_workers > 1 and len(to_build) >= 64:
            chunk_sz = max(16, (len(to_build) + num_workers * 4 - 1) // (num_workers * 4))
            chunks = [to_build[i : i + chunk_sz] for i in range(0, len(to_build), chunk_sz)]
            params_str = _json.dumps(bundle_frozen["params"])
            import multiprocessing as _mp
            with ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=_mp.get_context("spawn"),
                initializer=_worker_init,
                initargs=(bundle_frozen["fiora_pkg_root"], bundle_frozen["site_dir"], params_str),
            ) as ex:
                for res_chunk in ex.map(_worker_featurize_chunk, chunks):
                    for s, entry in res_chunk:
                        cache[s] = entry
        else:
            for s in to_build:
                cache[s] = _extract_compact_metabolite(
                    s, bundle_frozen, bundle_frozen["node"], bundle_frozen["bond"],
                    bundle_frozen["setup_enc"], bundle_frozen["rt_enc"],
                )
    dt_feat = time.time() - t_feat

    t_gpu = time.time()
    unique_jobs: dict[tuple[str, str, float], int] = {}
    job_list: list[tuple[str, str, float]] = []
    for mid, conds in mid_conds.items():
        for smi in cands_by_mid[mid]:
            if cache.get(smi) is None:
                continue
            for ad, ev in conds:
                key = (smi, ad, ev)
                if key not in unique_jobs:
                    unique_jobs[key] = len(job_list)
                    job_list.append(key)

    Data = bundle_frozen["Data"]
    Batch = bundle_frozen["Batch"]
    device = bundle_frozen["device"]
    m_fr = bundle_frozen["model"]
    m_tm = bundle_timstof["model"]

    probs_fr: dict[tuple[str, str, float], np.ndarray] = {}
    probs_tm: dict[tuple[str, str, float], np.ndarray] = {}
    n_jobs = len(job_list)
    with torch.inference_mode():
        for start in range(0, n_jobs, batch_size):
            sub_jobs = job_list[start : start + batch_size]
            data_list = []
            valid_jobs = []
            for smi, ad, ev in sub_jobs:
                ent = cache[smi]
                if ent is None:
                    continue
                sf = torch.from_numpy(ent["sf_by_mode"][ad].copy())
                sf[0, ent["ce_idx"]] = float(ev) / 100.0
                rf = torch.from_numpy(ent["rf_by_mode"][ad])
                sf_edge = sf.repeat(ent["n_edges"], 1)
                data_list.append(
                    Data(
                        x=torch.from_numpy(ent["node_features"]),
                        edge_index=torch.from_numpy(ent["edge_index"]),
                        edge_type=torch.from_numpy(ent["edge_type"]),
                        edge_attr=torch.from_numpy(ent["edge_attr"]),
                        edge_elem_comp=torch.from_numpy(ent["edge_elem_comp"]),
                        subgraph_idx_left=torch.from_numpy(ent["subgraph_idx_left"]),
                        subgraph_idx_right=torch.from_numpy(ent["subgraph_idx_right"]),
                        static_graph_features=sf,
                        static_edge_features=sf_edge,
                        static_rt_features=rf,
                    )
                )
                valid_jobs.append((smi, ad, ev))
            if not data_list:
                continue
            batch = Batch.from_data_list(data_list).to(device)
            out_fr = m_fr(batch, with_RT=False, with_CCS=False)
            p_fr_all = out_fr["fragment_probs"].detach().float().cpu().numpy()
            seg_fr = out_fr["segment_ptr"].detach().cpu().numpy()

            out_tm = m_tm(batch, with_RT=False, with_CCS=False)
            p_tm_all = out_tm["fragment_probs"].detach().float().cpu().numpy()
            seg_tm = out_tm["segment_ptr"].detach().cpu().numpy()

            for j, key in enumerate(valid_jobs):
                s_fr = p_fr_all[int(seg_fr[j]) : int(seg_fr[j + 1])]
                if len(s_fr) > 2 and np.isfinite(s_fr).all():
                    probs_fr[key] = s_fr
                s_tm = p_tm_all[int(seg_tm[j]) : int(seg_tm[j + 1])]
                if len(s_tm) > 2 and np.isfinite(s_tm).all():
                    probs_tm[key] = s_tm
    dt_gpu = time.time() - t_gpu

    t_sim = time.time()

    def _score_one_map(pmap: dict[tuple[str, str, float], np.ndarray]) -> tuple[dict[str, dict[str, float | None]], int]:
        sim_cache: dict[tuple[str, str, tuple[float, ...]], tuple[np.ndarray, np.ndarray]] = {}
        out_scores: dict[str, dict[str, float | None]] = {}
        n_ok = 0
        for mid, cs in cands_by_mid.items():
            slist = specs_by_mid.get(mid, [])
            res_m: dict[str, float | None] = {}
            for smi in cs:
                ent = cache.get(smi)
                if (not slist) or (ent is None):
                    res_m[smi] = None
                    continue
                sims: list[float] = []
                ok = True
                for ad, steps, qmz, qit in slist:
                    if not all((smi, ad, c) in pmap for c in steps):
                        ok = False
                        break
                    ck = (smi, ad, steps)
                    if ck not in sim_cache:
                        pr = pmap[(smi, ad, steps[0])] if len(steps) == 1 else (
                            sum(pmap[(smi, ad, c)] for c in steps) / float(len(steps))
                        )
                        sim_cache[ck] = _decode_sim_spectrum(ent, pr, ad)
                    pm, pi = sim_cache[ck]
                    if len(pi) == 0:
                        ok = False
                        break
                    val = entropy_sim(qmz, qit, pm, pi)
                    if not np.isfinite(val):
                        ok = False
                        break
                    sims.append(val)
                if ok and sims:
                    res_m[smi] = float(np.mean(sims))
                    n_ok += 1
                else:
                    res_m[smi] = None
            out_scores[mid] = res_m
        return out_scores, n_ok

    scores_fr, n_ok_fr = _score_one_map(probs_fr)
    scores_tm, n_ok_tm = _score_one_map(probs_tm)
    dt_sim = time.time() - t_sim
    stats = dict(
        unique_smiles_built=len(to_build),
        unique_jobs=n_jobs,
        valid_scores_fr=n_ok_fr,
        valid_scores_tm=n_ok_tm,
        feat_s=round(dt_feat, 2),
        gpu_s=round(dt_gpu, 2),
        sim_s=round(dt_sim, 2),
        total_s=round(time.time() - t0, 2),
    )
    print(f"{log_prefix} {stats}", flush=True)
    return scores_fr, scores_tm, stats
