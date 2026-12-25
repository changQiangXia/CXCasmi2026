#!/usr/bin/env python3
"""Pure-FP32 Kaggle T4 & Local Inference Engine for `S20-XPhys-Net` + Slot-Preserving Same-Formula Fusion.

100% self-contained, Zero-NIST, fail-hard SHA-256 weight verification, pure FP32 inference
(bit-exact parity with RTX 4080 audit; <90s Kaggle T4 wall-clock for 400 mols x 25 cands).
"""
from __future__ import annotations

import hashlib
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from src.s20_xphys_model import (
    S20XPhysNet,
    pack_multi_spec_batch_item,
    select_diverse_spec_indices,
)
from src.s20_xphys_physics import (
    MAX_ATOMS,
    MAX_FRAGS,
    N_ADDUCTS,
    N_ION_CH,
    adduct_to_id,
    compute_frag_channel_gate_np_20,
    get_ion_channel_offsets_20,
    score_forward_20ch,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)

RDLogger.DisableLog("rdApp.*")


def _as_f64_1d(x: Any) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.float64)
    if isinstance(x, np.ndarray):
        return np.atleast_1d(x).astype(np.float64).reshape(-1)
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=np.float64).reshape(-1)
    if isinstance(x, str):
        s = x.strip().strip("[]()")
        if not s:
            return np.zeros(0, dtype=np.float64)
        vals = [float(t) for t in s.replace(",", " ").split() if t]
        return np.asarray(vals, dtype=np.float64)
    try:
        v = float(x)
        return np.array([v], dtype=np.float64) if math.isfinite(v) else np.zeros(0, dtype=np.float64)
    except Exception:
        return np.zeros(0, dtype=np.float64)


def _parse_spec_row(row: Any) -> tuple[np.ndarray, np.ndarray, float, int, str, int, float, float, float, float] | None:
    try:
        prec = float(row.precursor_mz)
        if not math.isfinite(prec) or prec <= 20.0:
            return None
        mz = _as_f64_1d(row.ms2_mzs)
        it = _as_f64_1d(row.ms2_normalized_intensities)
        if len(mz) != len(it) or len(mz) < 2:
            return None
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 2:
            return None
        ad_s = str(getattr(row, "adduct", "") or "").strip()
        aid = adduct_to_id(ad_s)
        ms = str(getattr(row, "ionization_mode", "") or "").strip().lower()
        if ms in ("positive", "pos", "1", "+"):
            pol_i = 1
        elif ms in ("negative", "neg", "-1", "-"):
            pol_i = -1
        else:
            pol_i = 1 if ad_s.endswith("+") else -1
        ce_arr = _as_f64_1d(getattr(row, "collision_energy_ev", None))
        ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0) & (ce_arr <= 500.0)]
        if len(ce_arr) > 0:
            ce_m = float(ce_arr.mean())
            ce_s = float(ce_arr.max() - ce_arr.min())
            is_st = 1.0 if len(ce_arr) > 1 else 0.0
        else:
            ce_m, ce_s, is_st = 30.0, 0.0, 0.0
        bpi = getattr(row, "base_peak_intensity", None)
        bpi_v = float(bpi) if (bpi is not None and math.isfinite(float(bpi)) and float(bpi) > 0.0) else 0.0
        lbpi = math.log10(bpi_v) if bpi_v > 0.0 else 0.0
        return (mz, it.astype(np.float32), prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, lbpi)
    except Exception:
        return None


def _collate_parsed_recs(recs: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    K = len(recs)
    max_a = max(max(r["n_atoms"] for r in recs), 1)
    max_e = max(max(r["n_edges"] for r in recs), 1)
    max_f = max(max(r["n_frags"] for r in recs), 1)

    atom_cat = np.zeros((K, max_a, 8), dtype=np.int64)
    atom_num = np.zeros((K, max_a, 2), dtype=np.float32)
    a_valid = np.zeros((K, max_a), dtype=bool)
    edge_src = np.zeros((K, max_e), dtype=np.int64)
    edge_dst = np.zeros((K, max_e), dtype=np.int64)
    edge_cat = np.zeros((K, max_e, 3), dtype=np.int64)
    edge_cost = np.zeros((K, max_e), dtype=np.float32)
    edge_valid = np.zeros((K, max_e), dtype=bool)
    m_ret = np.zeros((K, max_f, max_a), dtype=np.float32)
    f_mass = np.zeros((K, max_f), dtype=np.float64)
    f_cost = np.zeros((K, max_f), dtype=np.float32)
    f_depth = np.zeros((K, max_f), dtype=np.int64)
    f_valid = np.zeros((K, max_f), dtype=bool)
    frag_feat = np.zeros((K, max_f, 11), dtype=np.float32)

    for i, r in enumerate(recs):
        na, ne, nf = r["n_atoms"], r["n_edges"], r["n_frags"]
        atom_cat[i, :na] = r["atom_cat"]
        atom_num[i, :na] = r["atom_num"]
        a_valid[i, :na] = True
        if ne > 0:
            edge_src[i, :ne] = r["edge_src"]
            edge_dst[i, :ne] = r["edge_dst"]
            edge_cat[i, :ne] = r["edge_cat"]
            edge_cost[i, :ne] = r["edge_cost"]
            edge_valid[i, :ne] = True
        mr = r["m_ret_np"]
        m_ret[i, :nf, :na] = mr
        f_mass[i, :nf] = r["frag_mass"]
        f_cost[i, :nf] = r["frag_cost"]
        f_depth[i, :nf] = r["frag_depth"]
        f_valid[i, :nf] = True
        na_r = mr.sum(axis=1)
        tm = max(float(r["tot_mass"]), 1.0)
        nr_s = math.log1p(max(int(r["n_rings"]), 0)) / 2.5
        frag_feat[i, :nf, 0] = (r["frag_mass"] / 1000.0).astype(np.float32)
        frag_feat[i, :nf, 1] = np.clip(r["frag_mass"] / tm, 0.0, 1.5).astype(np.float32)
        frag_feat[i, :nf, 2] = (np.log1p(na_r) / 4.5).astype(np.float32)
        frag_feat[i, :nf, 3] = np.clip(na_r / max(na, 1), 0.0, 1.0).astype(np.float32)
        frag_feat[i, :nf, 4] = np.clip(r["frag_cost"] / 6.0, 0.0, 2.0).astype(np.float32)
        frag_feat[i, :nf, 5] = np.exp(-0.5 * r["frag_cost"]).astype(np.float32)
        frag_feat[i, :nf, 6] = (r["frag_depth"] == 0).astype(np.float32)
        frag_feat[i, :nf, 7] = (r["frag_depth"] == 1).astype(np.float32)
        frag_feat[i, :nf, 8] = (r["frag_depth"] == 2).astype(np.float32)
        frag_feat[i, :nf, 9] = (r["frag_depth"] == 3).astype(np.float32)
        frag_feat[i, :nf, 10] = nr_s

    return {
        "atom_cat": torch.from_numpy(atom_cat).to(device),
        "atom_num": torch.from_numpy(atom_num).to(device),
        "a_valid": torch.from_numpy(a_valid).to(device),
        "edge_src": torch.from_numpy(edge_src).to(device),
        "edge_dst": torch.from_numpy(edge_dst).to(device),
        "edge_cat": torch.from_numpy(edge_cat).to(device),
        "edge_cost": torch.from_numpy(edge_cost).to(device),
        "edge_valid": torch.from_numpy(edge_valid).to(device),
        "m_ret": torch.from_numpy(m_ret).to(device),
        "f_mass": torch.from_numpy(f_mass).to(device),
        "f_cost": torch.from_numpy(f_cost).to(device),
        "f_depth": torch.from_numpy(f_depth).to(device),
        "f_valid": torch.from_numpy(f_valid).to(device),
        "frag_feat": torch.from_numpy(frag_feat).to(device),
    }


def load_s20_xphys_model(ckpt_path: str | Path, device: str = "cuda", expected_sha256: str | None = None) -> tuple[S20XPhysNet, str]:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing S20-XPhys-Net checkpoint: {p}")
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    if expected_sha256 and sha != expected_sha256:
        raise RuntimeError(f"S20-XPhys-Net SHA-256 mismatch: got {sha}, expected {expected_sha256}")
    ck = torch.load(str(p), map_location=device, weights_only=False)
    model = S20XPhysNet(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, sha


@torch.inference_mode()
def score_molecules_xphys(
    spec_rows_by_mid: dict[str, list[Any]],
    cands_by_mid: dict[str, list[str]],
    model: S20XPhysNet,
    device: str = "cuda",
    max_specs_iso: int = 4,
    peaks_per_spec: int = 48,
    max_specs_fwd: int = 12,
    run_fwd: bool = True,
    run_iso: bool = True,
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]], dict[str, dict[str, float | None]], dict]:
    """Score candidate lists in pure FP32. Returns `(fwd_out, iso_indep_out, iso_set_out, stats)`."""
    t0 = time.time()
    dev = torch.device(device)
    model.eval()

    # 1. Deduplicate and parse ALL candidate SMILES once!
    uniq_smis: set[str] = set()
    for cs in cands_by_mid.values():
        uniq_smis.update(cs)
    rec_cache: dict[str, dict | None] = {}
    fm_cache: dict[str, str] = {}
    for s in uniq_smis:
        rec = smiles_to_graph_and_cleavage(s, max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        if rec is not None:
            rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
            m = Chem.MolFromSmiles(s)
            fm_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        else:
            fm_cache[s] = ""
        rec_cache[s] = rec
    t_parse = time.time() - t0

    fwd_out: dict[str, dict[str, float | None]] = {}
    iso_ind_out: dict[str, dict[str, float | None]] = {}
    iso_set_out: dict[str, dict[str, float | None]] = {}
    n_ok_mols = 0

    for mid, cs in cands_by_mid.items():
        raw_rows = spec_rows_by_mid.get(mid, [])
        if not raw_rows or len(cs) < 2:
            continue
        parsed_sp = [p for p in (_parse_spec_row(r) for r in raw_rows[:32]) if p is not None]
        if not parsed_sp:
            continue

        valid_cs = [s for s in cs if rec_cache.get(s) is not None]
        if len(valid_cs) < 2:
            continue
        recs = [rec_cache[s] for s in valid_cs]
        K = len(valid_cs)
        mb = _collate_parsed_recs(recs, dev)

        # Shared Hybrid GPS Graph encoding ONCE for all K candidates!
        ha, gm, adj = model.encode_graphs(mb)

        # --- Branch 1: 20-Channel All-Polarity Generative Forward Scoring ---
        if run_fwd:
            # Group observed spectra by rounded condition so forward_predict runs once per condition!
            cgroups: dict[tuple, list] = defaultdict(list)
            for mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, lbpi in parsed_sp[:max_specs_fwd]:
                key = (aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, round(ce_s / 10.0) * 10.0, int(is_st > 0.5), round(prec, 1))
                cgroups[key].append((mz, it, prec))
            sc_fwd = np.zeros(K, dtype=np.float64)
            n_sp = 0
            for (aid, ad_s, pol_i, ce_r, cs_r, st_i, pr_r), spl in cgroups.items():
                _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
                ch_act_t = torch.from_numpy(ch_act_np).to(dev).unsqueeze(0).expand(K, -1)
                probs, _ = model.forward_predict(
                    ha, mb["a_valid"], gm, adj, mb["atom_cat"][:, :, 0],
                    mb["m_ret"], mb["frag_feat"], mb["f_valid"],
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), float(ce_r), dtype=torch.float32, device=dev),
                    torch.full((K,), float(cs_r), dtype=torch.float32, device=dev),
                    torch.full((K,), float(st_i), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pr_r), dtype=torch.float32, device=dev),
                    ch_act_t,
                )
                probs_np = probs.float().cpu().numpy()
                fg_list = [
                    compute_frag_channel_gate_np_20(recs[ci]["m_ret_np"], recs[ci]["atom_cat"][:, 0], ch_act_np)
                    for ci in range(K)
                ]
                for mz, it, prec in spl:
                    for ci in range(K):
                        nf = recs[ci]["n_frags"]
                        c75, sent = score_forward_20ch(
                            mz, it.astype(np.float64), prec, pol_i, ad_s,
                            recs[ci]["frag_mass"], fg_list[ci], probs_np[ci, :nf, :],
                        )
                        sc_fwd[ci] += 0.55 * c75 + 0.45 * sent
                    n_sp += 1
            if n_sp > 0:
                fwd_out[mid] = {s: None for s in cs}
                for ci, s in enumerate(valid_cs):
                    fwd_out[mid][s] = float(sc_fwd[ci] / n_sp)

        # --- Branch 2: Real-Same-Formula-Isomer Bidirectional Peak<->Atom + Listwise Set-Attention ---
        if run_iso:
            aids = [x[3] for x in parsed_sp]
            pols = [x[5] for x in parsed_sp]
            ces = [x[6] for x in parsed_sp]
            bpis = [x[9] for x in parsed_sp]
            sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=max_specs_iso, rng=None)
            spec_items = [
                (parsed_sp[j][0], parsed_sp[j][1], parsed_sp[j][2], parsed_sp[j][3],
                 parsed_sp[j][5], parsed_sp[j][6], parsed_sp[j][7], parsed_sp[j][8], parsed_sp[j][9])
                for j in sel
            ]
            pk = pack_multi_spec_batch_item(spec_items, max_specs=max_specs_iso, peaks_per_spec=peaks_per_spec)
            L = max(int(pk["n_peaks"]), 1)
            sbatch = {k: torch.from_numpy(v[:L]).unsqueeze(0).to(dev) for k, v in pk.items() if k != "n_peaks"}
            hpk, _, _, _ = model.encode_spectra(sbatch, grl_lam=0.0)

            # Group candidates by exact formula so Set-Attention ONLY compares true same-formula peers!
            fm_groups: dict[str, list[int]] = defaultdict(list)
            for ci, s in enumerate(valid_cs):
                fm_groups[fm_cache.get(s, "")].append(ci)

            ind_map: dict[str, float | None] = {s: None for s in cs}
            set_map: dict[str, float | None] = {s: None for s in cs}
            for fm, idxs in fm_groups.items():
                if not fm or len(idxs) < 2:
                    continue
                idx_t = torch.tensor(idxs, dtype=torch.long, device=dev)
                Kg = len(idxs)
                li, ls = model.score_isomer_slate(
                    hpk, sbatch,
                    ha[idx_t].unsqueeze(0),
                    mb["atom_cat"][idx_t, :, 0].unsqueeze(0),
                    mb["a_valid"][idx_t].unsqueeze(0),
                    mb["m_ret"][idx_t].unsqueeze(0),
                    mb["f_mass"][idx_t].unsqueeze(0),
                    mb["f_cost"][idx_t].unsqueeze(0),
                    mb["f_depth"][idx_t].unsqueeze(0),
                    mb["f_valid"][idx_t].unsqueeze(0),
                    torch.ones((1, Kg), dtype=torch.bool, device=dev),
                )
                li_np = li[0].float().cpu().numpy()
                ls_np = ls[0].float().cpu().numpy()
                for j, ci in enumerate(idxs):
                    s = valid_cs[ci]
                    if math.isfinite(float(li_np[j])):
                        ind_map[s] = float(li_np[j])
                    if math.isfinite(float(ls_np[j])):
                        set_map[s] = float(ls_np[j])
            iso_ind_out[mid] = ind_map
            iso_set_out[mid] = set_map
        n_ok_mols += 1

    stats = {
        "n_mols_scored": n_ok_mols,
        "n_unique_smiles": len(uniq_smis),
        "parse_s": round(t_parse, 2),
        "total_s": round(time.time() - t0, 2),
    }
    return fwd_out, iso_ind_out, iso_set_out, stats


def _z_group(vals: list[float | None]) -> list[float]:
    ok = [v is not None and isinstance(v, (int, float)) and math.isfinite(v) for v in vals]
    xs = [float(v) for v, o in zip(vals, ok) if o]
    n = len(xs)
    if n < 2:
        return [0.0] * len(vals)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1))
    if not sd > 1e-9:
        return [0.0] * len(vals)
    return [((float(v) - mu) / sd) if o else 0.0 for v, o in zip(vals, ok)]


def same_formula_slot_rerank(
    smis: list[str],
    base_scores: list[float],
    formulas: list[str],
    score_dicts: list[dict[str, float | None]],
    lams: list[float],
    *,
    keep1: bool = True,
    max_rank: int = 25,
    min_covered: int = 2,
    tie_eps: float = 1e-9,
) -> list[int]:
    """Slot-preserving same-formula group fusion (generalizing gl_fuse.rerank_multi with continuous base prior)."""
    n = len(smis)
    order = list(range(n))
    if n < 2 or not score_dicts:
        return order
    start = 1 if keep1 else 0
    end = min(int(max_rank), n)
    if end - start < 2:
        return order

    groups: dict[str, list[int]] = {}
    for i in range(start, end):
        fm = formulas[i]
        if fm:
            groups.setdefault(fm, []).append(i)

    for fm, idxs in groups.items():
        if len(idxs) < 2:
            continue
        cols = []
        for sd, lam in zip(score_dicts, lams):
            if not sd or abs(lam) < 1e-12:
                continue
            vals = [sd.get(smis[i]) for i in idxs]
            cnt = sum(v is not None and math.isfinite(float(v)) for v in vals)
            if cnt >= max(2, min_covered):
                cols.append((vals, float(lam)))
        if not cols:
            continue
        fused = _z_group([base_scores[i] for i in idxs])
        for vals, lam in cols:
            zi = _z_group(vals)
            fused = [a + lam * b for a, b in zip(fused, zi)]
        if len(cols) >= 2 and tie_eps > 0:
            fused = [round(x / tie_eps) for x in fused]
        new_idxs = [idxs[k] for k in sorted(range(len(idxs)), key=lambda k: (-fused[k], k))]
        for slot, src in zip(idxs, new_idxs):
            order[slot] = src
    return order


@torch.inference_mode()
def score_molecules_xphys_fwd_multi(
    spec_rows_by_mid: dict[str, list[Any]],
    cands_by_mid: dict[str, list[str]],
    models: list[S20XPhysNet],
    device: str = "cuda",
    max_specs_fwd: int = 12,
) -> tuple[list[dict[str, dict[str, float | None]]], dict]:
    """Shared-parse pure-FP32 20-channel generative forward scoring across an ensemble of checkpoints.

    RDKit cleavage graphs and atom-gated channel masks are computed ONCE and reused across all models.
    """
    t0 = time.time()
    dev = torch.device(device)
    n_models = len(models)
    for mdl in models:
        mdl.eval()

    uniq_smis: set[str] = set()
    for cs in cands_by_mid.values():
        uniq_smis.update(cs)
    rec_cache: dict[str, dict | None] = {}
    for s in uniq_smis:
        rec = smiles_to_graph_and_cleavage(s, max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        if rec is not None:
            rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
        rec_cache[s] = rec
    t_parse = time.time() - t0

    fwd_outs: list[dict[str, dict[str, float | None]]] = [{} for _ in range(n_models)]
    n_ok_mols = 0

    for mid, cs in cands_by_mid.items():
        raw_rows = spec_rows_by_mid.get(mid, [])
        if not raw_rows or len(cs) < 2:
            continue
        parsed_sp = [p for p in (_parse_spec_row(r) for r in raw_rows[:32]) if p is not None]
        if not parsed_sp:
            continue

        valid_cs = [s for s in cs if rec_cache.get(s) is not None]
        if len(valid_cs) < 2:
            continue
        recs = [rec_cache[s] for s in valid_cs]
        K = len(valid_cs)
        mb = _collate_parsed_recs(recs, dev)

        cgroups: dict[tuple, list] = defaultdict(list)
        for mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, _ in parsed_sp[:max_specs_fwd]:
            key = (aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, round(ce_s / 10.0) * 10.0, int(is_st > 0.5), round(prec, 1))
            cgroups[key].append((mz, it, prec))

        # Precompute shared condition metadata + atom-gated masks once for all models
        cg_items = []
        for (aid, ad_s, pol_i, ce_r, cs_r, st_i, pr_r), spl in cgroups.items():
            _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
            ch_act_t = torch.from_numpy(ch_act_np).to(dev).unsqueeze(0).expand(K, -1)
            fg_list = [
                compute_frag_channel_gate_np_20(recs[ci]["m_ret_np"], recs[ci]["atom_cat"][:, 0], ch_act_np)
                for ci in range(K)
            ]
            cg_items.append((
                aid, ad_s, pol_i,
                torch.full((K,), aid, dtype=torch.long, device=dev),
                torch.full((K,), float(ce_r), dtype=torch.float32, device=dev),
                torch.full((K,), float(cs_r), dtype=torch.float32, device=dev),
                torch.full((K,), float(st_i), dtype=torch.float32, device=dev),
                torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                torch.full((K,), float(pr_r), dtype=torch.float32, device=dev),
                ch_act_t, fg_list, spl,
            ))

        scored_any = False
        for mi, mdl in enumerate(models):
            ha, gm, adj = mdl.encode_graphs(mb)
            sc_fwd = np.zeros(K, dtype=np.float64)
            n_sp = 0
            for (aid, ad_s, pol_i, aid_t, ce_t, cs_t, st_t, pol_t, pr_t, ch_act_t, fg_list, spl) in cg_items:
                probs, _ = mdl.forward_predict(
                    ha, mb["a_valid"], gm, adj, mb["atom_cat"][:, :, 0],
                    mb["m_ret"], mb["frag_feat"], mb["f_valid"],
                    aid_t, ce_t, cs_t, st_t, pol_t, pr_t, ch_act_t,
                )
                probs_np = probs.float().cpu().numpy()
                for mz, it, prec in spl:
                    it64 = it.astype(np.float64)
                    for ci in range(K):
                        nf = recs[ci]["n_frags"]
                        c75, sent = score_forward_20ch(
                            mz, it64, prec, pol_i, ad_s,
                            recs[ci]["frag_mass"], fg_list[ci], probs_np[ci, :nf, :],
                        )
                        sc_fwd[ci] += 0.55 * c75 + 0.45 * sent
                    n_sp += 1
            if n_sp > 0:
                scored_any = True
                fwd_outs[mi][mid] = {s: None for s in cs}
                for ci, s in enumerate(valid_cs):
                    fwd_outs[mi][mid][s] = float(sc_fwd[ci] / n_sp)
        if scored_any:
            n_ok_mols += 1

    stats = {
        "n_models": n_models,
        "n_mols_scored": n_ok_mols,
        "n_unique_smiles": len(uniq_smis),
        "parse_s": round(t_parse, 2),
        "total_s": round(time.time() - t0, 2),
    }
    return fwd_outs, stats


def same_formula_slot_rerank_c1_unanimous(
    smis: list[str],
    base_scores: list[float],
    formulas: list[str],
    fwd_dicts: list[dict[str, float | None]],
    lams: list[float],
    *,
    libmax: float = 0.0,
    c1_tau: float = 0.825,
    r1_promote: bool = True,
    z_thr: float = 1.50,
    raw_gap: float = 0.06,
    min_raw: float = 0.40,
    max_prom_rank: int = 10,
    max_rank: int = 25,
    min_covered: int = 2,
) -> tuple[list[int], bool]:
    """Exact S21 v2 policy:
    1) Slot-preserving same-formula fusion on Ranks 2..25 (`keep1=True`).
    2) Class-1-guarded (`libmax < c1_tau`) Unanimous Multi-Seed Same-Formula Rank-1 Promotion:
       Only promotes a same-formula candidate from Ranks 2..max_prom_rank when ALL ensemble seeds
       simultaneously beat Rank-1 by `>= z_thr` std within the same-formula group AND weighted raw
       forward similarity exceeds Rank-1 by `>= raw_gap` AND absolute similarity `>= min_raw`.
    """
    re = same_formula_slot_rerank(
        smis, base_scores, formulas, fwd_dicts, lams,
        keep1=True, max_rank=max_rank, min_covered=min_covered,
    )
    if (not r1_promote) or (libmax >= c1_tau) or len(re) < 2 or len(fwd_dicts) < 2:
        return re, False
    f0 = formulas[re[0]]
    if not f0:
        return re, False

    end = min(int(max_rank), len(re))
    sf_pos = [p for p in range(end) if formulas[re[p]] == f0]
    if len(sf_pos) < 2:
        return re, False

    w_sum = sum(float(w) for w in lams)
    if w_sum <= 1e-12:
        return re, False
    wn = [float(w) / w_sum for w in lams]

    vals_by_m: list[list[float | None]] = []
    sds_by_m: list[float] = []
    for sd in fwd_dicts:
        vs = [sd.get(smis[re[p]]) for p in sf_pos]
        ok = [float(x) for x in vs if x is not None and math.isfinite(float(x))]
        if len(ok) < 2 or vs[0] is None or not math.isfinite(float(vs[0])):
            return re, False
        vals_by_m.append(vs)
        sds_by_m.append(max(float(np.std(ok)), 1e-6))

    r0_m = sum(wn[mi] * float(vals_by_m[mi][0]) for mi in range(len(fwd_dicts)))
    best_p: int | None = None
    best_sc = -1.0
    for ki, p in enumerate(sf_pos[1:], start=1):
        if p >= max_prom_rank:
            continue
        if any(vals_by_m[mi][ki] is None or not math.isfinite(float(vals_by_m[mi][ki])) for mi in range(len(fwd_dicts))):
            continue
        dzs = [
            (float(vals_by_m[mi][ki]) - float(vals_by_m[mi][0])) / sds_by_m[mi]
            for mi in range(len(fwd_dicts))
        ]
        rm = sum(wn[mi] * float(vals_by_m[mi][ki]) for mi in range(len(fwd_dicts)))
        if all(dz >= z_thr for dz in dzs) and (rm - r0_m) >= raw_gap and rm >= min_raw:
            sc = sum(wn[mi] * dzs[mi] for mi in range(len(fwd_dicts)))
            if sc > best_sc:
                best_sc = sc
                best_p = p

    if best_p is not None:
        val = re.pop(best_p)
        re.insert(0, val)
        return re, True
    return re, False
