#!/usr/bin/env python3
"""Core building blocks for Codex-locked `FIORA-timsTOF` domain fine-tuning & evaluation.

Implements all Round-2 Codex-locked primitives with zero wheel reinvention:
  1. `patch_fiora_model_for_training(model)`:
     - Patches upstream `EdgePropertyPredictor.concat_node_pairs` padding bug (`raw_idx >= 0` BEFORE `+ ptr`).
     - Replaces `FioraModel._compile_output` in-place slice assignment with out-of-place `torch.cat`
       (bit-exact same-device `torch.equal` forward parity + clean autograd).
  2. `extract_mol_training_record(...)` + `match_spectrum_canonical(...)`:
     - Builds `Metabolite` + `fragment_MOL(depth=1)` ONCE per canonical SMILES (read-only NumPy arrays).
     - Accumulates `edge_count_matrix` with canonical `+=` sorted by `(channel_idx, peak_idx)` in float64
       for bit-exact (`torch.equal`, `max_diff == 0.0`) peak-order invariance and zero graph mutation/aliasing.
  3. `build_fiora_param_groups(model)`:
     - Exact discriminative AdamW groups (`2.5e-5` / `5.0e-5` / `1.0e-4`) and `weight_decay=1e-5`
       with `0.0` decay on `.bias` and `layer_norms.*.weight`.
  4. `graphwise_kl_loss(y_pred, y_true, segment_ptr)`:
     - Pure-FP32 exact match to official `GraphwiseKLLoss(normalize_targets=True, normalize_pred=True)`.
  5. Stepped-CE `(w20, w40, w60)` simplex mixing (both prob-space and spec-space) +
     dual-model (`0.5*frozen + 0.5*timsTOF`) prob-space and score-space evaluation.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from fiora_batched import (
    MODES,
    _clean_spectrum,
    _decode_sim_spectrum,
    _extract_compact_metabolite,
    ensure_fiora_imports,
    entropy_sim,
    load_fiora_bundle,
)

DEFAULT_PPM = 100.0 * 1e-6
MIN_ABS_TOLERANCE = 0.01


def set_pure_fp32_determinism(seed: int) -> None:
    """Enforce Codex-locked Pure FP32 (no TF32, no autocast) and deterministic seeds."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def patch_fiora_model_for_training(model: torch.nn.Module) -> torch.nn.Module:
    """Apply BOTH Codex-locked fixes to `FioraModel`:
      1. Fix `EdgePropertyPredictor.concat_node_pairs` PyG batching padding mask bug.
      2. Replace `FioraModel._compile_output` slice assignment with out-of-place `torch.cat`.
    """
    edge_mod = model.edge_module

    def _fixed_concat_node_pairs(X: torch.Tensor, batch: Any) -> torch.Tensor:
        src, dst = batch["edge_index"]
        node_pairs = torch.cat([X[src], X[dst]], dim=1)
        if edge_mod.subgraph_features:
            num_edges = batch.edge_index.size(1)
            edge_batch_map = batch.batch[batch.edge_index[0]]
            raw_left = batch.subgraph_idx_left
            raw_right = batch.subgraph_idx_right
            left_mask = raw_left.flatten() >= 0
            right_mask = raw_right.flatten() >= 0
            ptr_off = batch.ptr[edge_batch_map].unsqueeze(1)
            left_flat = (raw_left + ptr_off).flatten()
            right_flat = (raw_right + ptr_off).flatten()
            left_batch_vec = torch.arange(num_edges, device=X.device).repeat_interleave(raw_left.size(1))
            right_batch_vec = torch.arange(num_edges, device=X.device).repeat_interleave(raw_right.size(1))
            pooled_left = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
            pooled_right = torch.zeros(num_edges, X.size(1), device=X.device, dtype=X.dtype)
            if left_mask.any():
                pooled_left = edge_mod.pooling_func(X[left_flat[left_mask]], left_batch_vec[left_mask], size=num_edges)
            if right_mask.any():
                pooled_right = edge_mod.pooling_func(X[right_flat[right_mask]], right_batch_vec[right_mask], size=num_edges)
            subgraph_features = torch.cat([pooled_left, pooled_right], dim=1)
            node_pairs = torch.cat([node_pairs, subgraph_features, batch["edge_elem_comp"]], dim=1)
        return node_pairs

    def _out_of_place_compile_output(edge_values: torch.Tensor, graph_values: torch.Tensor, batch: Any):
        chunks = []
        segment_ptr = [0]
        edge_graph_map = batch["batch"][torch.repeat_interleave(batch["edge_index"][0, :], model.edge_dim)]
        flat_edges = edge_values.flatten()
        batch_ptr = 0
        for i in range(batch.num_graphs):
            edges = flat_edges[edge_graph_map == i]
            chunk = model.transform(torch.cat([edges, graph_values[i], graph_values[i]], dim=-1))
            chunks.append(chunk)
            batch_ptr += int(chunk.numel())
            segment_ptr.append(batch_ptr)
        output = torch.cat(chunks, dim=0)
        return output, torch.tensor(segment_ptr, device=edge_values.device, dtype=torch.long)

    edge_mod.concat_node_pairs = _fixed_concat_node_pairs
    model._compile_output = _out_of_place_compile_output
    return model


def load_fiora_strict_for_training(
    fiora_pkg_root: Path,
    site_dir: Path,
    device: str = "cuda",
    state_pt: Path | None = None,
) -> dict[str, Any]:
    """Load FIORA OS v1.0.0 with strict state_dict key check and training patches applied."""
    import json as _json

    mods = ensure_fiora_imports(fiora_pkg_root, site_dir)
    params_path = fiora_pkg_root / "models" / "fiora_OS_v1.0.0_params.json"
    st_path = Path(state_pt) if state_pt is not None else (fiora_pkg_root / "models" / "fiora_OS_v1.0.0_state.pt")
    params = _json.loads(params_path.read_text(encoding="utf8"))
    model = mods["FioraModel"](params)
    sd = torch.load(str(st_path), map_location="cpu", weights_only=True)
    expected_keys = set(model.state_dict().keys())
    loaded_keys = set(sd.keys())
    if expected_keys != loaded_keys:
        missing = sorted(expected_keys - loaded_keys)
        unexpected = sorted(loaded_keys - expected_keys)
        raise RuntimeError(f"Strict state_dict mismatch: missing={missing}, unexpected={unexpected}")
    res = model.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    model = patch_fiora_model_for_training(model).to(device)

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


def extract_mol_training_record(
    smi: str,
    mods: dict[str, Any],
    node: Any,
    bond: Any,
    setup_enc: Any,
    rt_enc: Any,
) -> dict[str, Any] | None:
    """Build immutable pure-NumPy molecular graph + fragment matching table ONCE per SMILES."""
    try:
        m = mods["Metabolite"](smi)
        m.create_molecular_structure_graph()
        m.compute_graph_attributes(node, bond)
        m.fragment_MOL(depth=1)
        if m.edges is None or len(m.edges) == 0:
            return None

        # Precompute adduct-conditioned static setup vectors (instrument strictly "HCD", CE=0 placeholder)
        sf_by_mode: dict[str, np.ndarray] = {}
        ce_idx = int(setup_enc.one_hot_mapper["collision_energy"])
        for ad in ("[M+H]+", "[M-H]-", "[M]+", "[M]-"):
            md = {
                "name": "q",
                "collision_energy": 0.0,
                "molecular_weight": float(m.ExactMolWeight),
                "precursor_mode": ad,
                "instrument": "HCD",
            }
            sf_by_mode[ad] = setup_enc.encode(1, md, G=m.Graph).float().cpu().numpy().copy()

        # Build immutable directed-edge lookup and deterministic fragment matching table
        edge_to_idx = {(int(u), int(v)): idx for idx, (u, v) in enumerate(m.edges_as_tuples)}
        default_modes = list(mods["DEFAULT_MODE_MAP"].keys())
        n_modes = len(default_modes)
        assert n_modes == 5, f"Expected 5 DEFAULT_MODES, got {n_modes}"

        frags = m.fragmentation_tree.get_all_fragments()
        frag_mzs_list: list[list[float]] = []
        frag_num_edges: list[int] = []
        # Each fragment has list of (is_prec, fwd_idx, bwd_idx, is_left)
        frag_edge_specs: list[list[tuple[bool, int, int, bool]]] = []
        for f in frags:
            frag_mzs_list.append([float(f.mz[md_name]) for md_name in default_modes])
            frag_num_edges.append(int(f.num_of_edges()))
            specs = []
            for e, bside in zip(f.edges, f.break_sides):
                if e is None:
                    specs.append((True, -1, -1, True))
                else:
                    u, v = int(e[0]), int(e[1])
                    fwd = edge_to_idx[(u, v)]
                    bwd = edge_to_idx[(v, u)]
                    specs.append((False, fwd, bwd, bool(bside == "left")))
            frag_edge_specs.append(specs)

        return dict(
            smiles=smi,
            ce_idx=ce_idx,
            sf_by_mode=sf_by_mode,
            node_features=m.node_features.cpu().numpy().copy(),
            edge_index=m.edges.t().contiguous().cpu().numpy().copy(),
            edge_type=m.edge_bond_types.cpu().numpy().copy(),
            edge_attr=m.bond_features.cpu().numpy().copy(),
            edge_elem_comp=m.subgraph_elem_comp.cpu().numpy().copy(),
            subgraph_idx_left=m.subgraph_idx_left.cpu().numpy().copy(),
            subgraph_idx_right=m.subgraph_idx_right.cpu().numpy().copy(),
            n_edges=int(m.edges.shape[0]),
            frag_mzs=np.asarray(frag_mzs_list, dtype=np.float64),  # (F, 5)
            frag_num_edges=np.asarray(frag_num_edges, dtype=np.int32),  # (F,)
            frag_edge_specs=frag_edge_specs,
        )
    except Exception:
        return None


def canonical_peak_hash(qmz: np.ndarray, qit: np.ndarray) -> str:
    """Order-invariant canonical hash of cleaned peaks `(mz, intensity)`."""
    if len(qmz) == 0:
        return "empty"
    pairs = sorted((round(float(m), 4), round(float(i), 5)) for m, i in zip(qmz, qit))
    buf = ";".join(f"{m:.4f}:{i:.5f}" for m, i in pairs).encode("ascii")
    return hashlib.sha1(buf).hexdigest()[:16]


def match_spectrum_canonical(
    mol_rec: dict[str, Any],
    qmz: np.ndarray,
    qit: np.ndarray,
    tolerance: float = DEFAULT_PPM,
) -> tuple[torch.Tensor | None, dict[str, Any]]:
    """Non-mutating, bit-exact peak-order-invariant canonical `+=` target builder.

    Implements Codex Round-2 exact formula:
        T_e += I_p / sum_{f in M(p)} num_edges(f)
    sorted by canonical `(channel_idx, peak_idx)` before float64 accumulation,
    guaranteeing exact `torch.equal` (`max_diff == 0.0`) under any peak permutation.
    """
    n_edges = int(mol_rec["n_edges"])
    n_channels = n_edges * 10 + 2
    if len(qmz) == 0 or len(qit) == 0:
        return None, {"num_peak_matches": 0, "num_non_precursor_matches": 0, "coverage": 0.0, "precursor_prob": 0.0}

    # Canonicalize peak sequence strictly by ascending (float64(mz), float64(it))
    mz_arr = np.asarray(qmz, dtype=np.float64)
    it_arr = np.asarray(qit, dtype=np.float64)
    valid = np.isfinite(mz_arr) & (mz_arr > 0.0) & np.isfinite(it_arr) & (it_arr > 0.0)
    mz_arr, it_arr = mz_arr[valid], it_arr[valid]
    if len(mz_arr) == 0:
        return None, {"num_peak_matches": 0, "num_non_precursor_matches": 0, "coverage": 0.0, "precursor_prob": 0.0}
    order = np.lexsort((it_arr, mz_arr))
    mz_arr = mz_arr[order]
    it_arr = it_arr[order]

    frag_mzs = mol_rec["frag_mzs"]  # (F, 5)
    frag_ne = mol_rec["frag_num_edges"]  # (F,)
    frag_specs = mol_rec["frag_edge_specs"]
    n_frags = int(frag_mzs.shape[0])

    # Vectorized tolerance matching for all peaks against all (F, 5) theoretical fragment m/zs
    # Matches official `Fragment.match_peak`: first mode in DEFAULT_MODES within max(tol*mz, 0.01)
    tols = np.maximum(tolerance * mz_arr, MIN_ABS_TOLERANCE)  # (P,)
    # diff: (P, F, 5)
    diff = np.abs(mz_arr[:, None, None] - frag_mzs[None, :, :]) <= tols[:, None, None]
    any_mode = diff.any(axis=2)  # (P, F)
    first_mode = np.argmax(diff, axis=2)  # (P, F), valid where any_mode is True

    contribs: list[tuple[int, int, float]] = []
    n_peak_matches = 0
    n_nonprec_matches = 0
    prec_sum = 0.0
    matched_intensity_sum = 0.0

    for p_idx in range(len(mz_arr)):
        f_idxs = np.flatnonzero(any_mode[p_idx])
        if len(f_idxs) == 0:
            continue
        n_peak_matches += 1
        inten = float(it_arr[p_idx])
        matched_intensity_sum += inten
        denom = int(frag_ne[f_idxs].sum())
        share = inten / float(denom)
        has_prec = False
        for f_i in f_idxs.tolist():
            mode_i = int(first_mode[p_idx, f_i])
            for is_prec, fwd, bwd, is_left in frag_specs[f_i]:
                if is_prec:
                    has_prec = True
                    contribs.append((n_edges * 10, p_idx, share))
                    contribs.append((n_edges * 10 + 1, p_idx, share))
                    prec_sum += share
                else:
                    col_fwd = mode_i if is_left else (mode_i + 5)
                    col_bwd = (col_fwd + 5) % 10
                    contribs.append((fwd * 10 + col_fwd, p_idx, share))
                    contribs.append((bwd * 10 + col_bwd, p_idx, share))
        if not has_prec:
            n_nonprec_matches += 1

    if not contribs:
        return None, {"num_peak_matches": 0, "num_non_precursor_matches": 0, "coverage": 0.0, "precursor_prob": 0.0}

    # Sort contributions canonically by (channel_idx, peak_idx, share) before float64 accumulation
    contribs.sort(key=lambda t: (t[0], t[1], t[2]))
    counts = np.zeros(n_channels, dtype=np.float64)
    for ch_idx, _p_idx, val in contribs:
        counts[ch_idx] += val

    total = float(counts.sum())
    if not (math.isfinite(total) and total > 0.0):
        return None, {"num_peak_matches": n_peak_matches, "num_non_precursor_matches": n_nonprec_matches, "coverage": 0.0, "precursor_prob": 0.0}

    probs = (2.0 * counts / total).astype(np.float32)
    if not np.isfinite(probs).all():
        return None, {"num_peak_matches": n_peak_matches, "num_non_precursor_matches": n_nonprec_matches, "coverage": 0.0, "precursor_prob": 0.0}

    total_spec_int = float(it_arr.sum())
    stats = {
        "num_peak_matches": int(n_peak_matches),
        "num_non_precursor_matches": int(n_nonprec_matches),
        "coverage": float((total / 2.0) / total_spec_int) if total_spec_int > 0.0 else 0.0,
        "precursor_prob": float(prec_sum / (total / 2.0)) if total > 0.0 else 0.0,
    }
    return torch.from_numpy(probs.copy()), stats


def build_fiora_param_groups(model: torch.nn.Module) -> list[dict[str, Any]]:
    """Codex Round-2 locked discriminative AdamW parameter groups:
      - `2.5e-5`: node_embedding, edge_embedding, GNN layers/layer_norms 0..4
      - `5.0e-5`: GNN layers/layer_norms 5..9
      - `1.0e-4`: edge_module, precursor_module
      - `weight_decay = 1e-5`, with `0.0` on `.bias` and `layer_norms.*.weight`.
    """
    buckets: dict[tuple[float, float], list[tuple[str, torch.nn.Parameter]]] = {}
    seen_ids: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert id(param) not in seen_ids, f"Duplicate param: {name}"
        seen_ids.add(id(param))

        is_no_decay = name.endswith(".bias") or ("layer_norms." in name and name.endswith(".weight"))
        wd = 0.0 if is_no_decay else 1e-5

        if name.startswith("node_embedding.") or name.startswith("edge_embedding."):
            lr = 2.5e-5
        elif name.startswith("GNN_module.graph_layers.") or name.startswith("GNN_module.layer_norms."):
            layer_idx = int(name.split(".")[2])
            if 0 <= layer_idx <= 4:
                lr = 2.5e-5
            elif 5 <= layer_idx <= 9:
                lr = 5.0e-5
            else:
                raise ValueError(f"Unexpected GNN layer index in {name}")
        elif name.startswith("edge_module.") or name.startswith("precursor_module."):
            lr = 1.0e-4
        else:
            raise ValueError(f"Unclassified trainable parameter: {name}")

        buckets.setdefault((lr, wd), []).append((name, param))

    groups = []
    for (lr, wd), items in sorted(buckets.items()):
        groups.append(
            {
                "params": [p for _, p in items],
                "param_names": [n for n, _ in items],
                "lr": lr,
                "base_lr": lr,
                "weight_decay": wd,
            }
        )

    total_assigned = sum(len(g["params"]) for g in groups)
    total_trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_assigned == total_trainable, f"Param partition mismatch: {total_assigned} != {total_trainable}"
    return groups


def graphwise_kl_loss(
    y_pred: torch.Tensor,
    y_true: torch.Tensor,
    segment_ptr: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Exact Pure-FP32 match to official `GraphwiseKLLoss(normalize_targets=True, normalize_pred=True)`."""
    assert segment_ptr.dim() == 1 and segment_ptr.numel() >= 2
    num_graphs = int(segment_ptr.numel()) - 1
    total = y_pred.new_tensor(0.0)
    ptr_cpu = segment_ptr.detach().cpu().tolist()
    for g in range(num_graphs):
        l, r = int(ptr_cpu[g]), int(ptr_cpu[g + 1])
        q = y_pred[l:r].clamp_min(eps)
        q = q / q.sum().clamp_min(eps)
        p = y_true[l:r].clamp_min(0.0)
        p = p / p.sum().clamp_min(eps)
        kl = (p * (p.clamp_min(eps).log() - q.log())).sum()
        total = total + kl
    return total / float(max(num_graphs, 1))


def make_pyg_data_for_training(
    mol_rec: dict[str, Any],
    adduct: str,
    ce_ev: float,
    target_probs: torch.Tensor | None,
    DataCls: Any,
    ce_norm_max: float = 100.0,
) -> Any:
    """Build a fresh independent PyG `Data` object without mutating `mol_rec`."""
    sf = mol_rec["sf_by_mode"][adduct].copy()
    sf[0, int(mol_rec["ce_idx"])] = float(ce_ev) / float(ce_norm_max)
    sf_t = torch.from_numpy(sf)
    sf_e = sf_t.expand(int(mol_rec["n_edges"]), -1).contiguous()
    kw: dict[str, Any] = dict(
        x=torch.from_numpy(mol_rec["node_features"].copy()),
        edge_index=torch.from_numpy(mol_rec["edge_index"].copy()),
        edge_type=torch.from_numpy(mol_rec["edge_type"].copy()),
        edge_attr=torch.from_numpy(mol_rec["edge_attr"].copy()),
        edge_elem_comp=torch.from_numpy(mol_rec["edge_elem_comp"].copy()),
        subgraph_idx_left=torch.from_numpy(mol_rec["subgraph_idx_left"].copy()),
        subgraph_idx_right=torch.from_numpy(mol_rec["subgraph_idx_right"].copy()),
        static_graph_features=sf_t,
        static_edge_features=sf_e,
    )
    if target_probs is not None:
        kw["compiled_probsALL"] = target_probs.clone()
    return DataCls(**kw)


def merge_weighted_spectra(
    spectra: list[tuple[np.ndarray, np.ndarray]],
    weights: list[float],
    tol: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge component simulated spectra in m/z space with simplex weights and renormalize."""
    assert len(spectra) == len(weights)
    w = np.asarray(weights, dtype=np.float64)
    assert np.all(np.isfinite(w)) and np.all(w >= 0.0) and abs(float(w.sum()) - 1.0) <= 1e-12
    # Collect weighted peaks sorted by mz
    all_mz: list[float] = []
    all_it: list[float] = []
    for (mz, it), wi in zip(spectra, w.tolist()):
        if wi <= 0.0 or len(mz) == 0:
            continue
        it_f = np.asarray(it, dtype=np.float64)
        s = float(it_f.sum())
        if s <= 0.0:
            continue
        it_n = (it_f / s) * wi
        all_mz.extend(np.asarray(mz, dtype=np.float64).tolist())
        all_it.extend(it_n.tolist())
    if not all_mz:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)
    mz_a = np.asarray(all_mz, dtype=np.float64)
    it_a = np.asarray(all_it, dtype=np.float64)
    o = np.argsort(mz_a)
    mz_a, it_a = mz_a[o], it_a[o]

    # Greedy ascending merge within tol (0.01 Da) keeping intensity-weighted mz centroid
    out_mz: list[float] = []
    out_it: list[float] = []
    cur_mz_w = float(mz_a[0] * it_a[0])
    cur_it = float(it_a[0])
    cur_anchor = float(mz_a[0])
    for i in range(1, len(mz_a)):
        if float(mz_a[i]) - cur_anchor <= tol:
            cur_mz_w += float(mz_a[i] * it_a[i])
            cur_it += float(it_a[i])
        else:
            out_mz.append(cur_mz_w / cur_it)
            out_it.append(cur_it)
            cur_anchor = float(mz_a[i])
            cur_mz_w = float(mz_a[i] * it_a[i])
            cur_it = float(it_a[i])
    out_mz.append(cur_mz_w / cur_it)
    out_it.append(cur_it)
    res_mz = np.asarray(out_mz, dtype=np.float64)
    res_it = np.asarray(out_it, dtype=np.float64)
    res_it = res_it / float(res_it.sum())
    return res_mz, res_it
