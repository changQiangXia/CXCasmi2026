#!/usr/bin/env python3
"""Step 2 of S26-FwdResid-SlateDiff Pilot:
Pure-FP32 Multi-Backbone Predicted-Spectrum Residual Feature Extraction
on the Common Observed-Peak Grid (`B=4`: S20-S2, S20-S3, V9, V10).

For every slate (K candidates, up to S=4 diverse measured spectra, P<=64 obs peaks/spec):
  - Projects ALL 4 forward backbones onto the EXACT same 3-mDa coalesced physical
    observed-peak grid using each backbone's exact adduct offsets, squaring (V9/V10),
    and atom gating (V10/S20).
  - Extracts per-peak (p_hat, matched_bits, signed_err_ppm), 15 per-(k,s,b) phantom &
    fidelity features, pairwise predicted-spectrum cosine matrix pred_cos[K,K,4], and
    switchable Morgan-2 2048-bit Tanimoto matrix tanimoto[K,K].
  - For eval panels (`cb`, `hard`, `np1500`), also caches compact coalesced predicted
    spectra `(pm_b, pi_b)` top-96 bins so 100x REAL mismatched-spectrum null tests
    re-project actual mismatched observed peaks without any shortcut!

STRICTLY PURE FP32 (`torch.float32`, zero autocast) and READ-ONLY on `experiments/cv42_ruler/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
QROOT = ROOT / "data/quarantine_dec7"
for p in [
    str(ROOT),
    str(ROOT / "scripts"),
    str(QROOT / "jnliang_v10_fwdfrag"),
    str(QROOT / "jnliang_v9_fwdfrag"),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
import magma_v2_kit as mk
import v6_phys_kit as v6k
import v9_fwdfrag_kit as v9k
import v10_fwdfrag_kit as v10k
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from src.s20_xphys_model import select_diverse_spec_indices
from src.s20_xphys_physics import (
    ID_TO_ADDUCT,
    MAX_ATOMS,
    MAX_FRAGS,
    adduct_to_id,
    compute_frag_channel_gate_np_20,
    get_ion_channel_offsets_20,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)
from src.s20_xphys_scores import _collate_parsed_recs, _parse_spec_row, load_s20_xphys_model

S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"
OUT_DIR = ROOT / "experiments/s26_fwdresid_slatediff"
CACHE_DIR = OUT_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

P_MAX = 64
N_BB = 4  # 0: S20-S2, 1: S20-S3, 2: V9, 3: V10
N_PHYS = 15
NULL_TOPK = 96

CKPT_S20_S2 = ROOT / "experiments/s20-xphys-fwd384-s2/best_fwd_model.pt"
CKPT_S20_S3 = ROOT / "experiments/s20-xphys-fwd384-s3/best_fwd_model.pt"
CKPT_V9 = QROOT / "jnliang_v9_fwdfrag/best_validation_v9_fwdfrag.pt"
CKPT_V10 = QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt"


def set_fp32_determinism(seed: int = 20261207) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def merge_and_filter_obs_spectrum(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    merge_da: float = 0.003,
    obs_min_rel: float = 0.002,
    p_max: int = P_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter to [40, prec-1.5), drop grass <0.002*max, 3-mDa merge, normalize.
    Returns `(om_full, oi_full, om_top, oi_top)` where `om_top/oi_top` are top-`p_max` by intensity sorted by m/z.
    """
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0) & np.isfinite(obs_mzs) & np.isfinite(obs_ints)
    if not np.any(keep):
        e = np.empty(0, dtype=np.float64)
        return e, e, e, e
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    mx = float(pi.max())
    if mx <= 0.0:
        e = np.empty(0, dtype=np.float64)
        return e, e, e, e
    km = pi >= mx * obs_min_rel
    if np.any(km):
        pm, pi = pm[km], pi[km]
    if len(pm) > 1:
        order = np.argsort(pm, kind="mergesort")
        pm_s, pi_s = pm[order], pi[order]
        br = np.empty(len(pm_s), dtype=np.int32)
        br[0] = 0
        br[1:] = (np.diff(pm_s) > merge_da).astype(np.int32)
        bids = np.cumsum(br, dtype=np.int32)
        U = int(bids[-1]) + 1
        pi_m = np.bincount(bids, weights=pi_s, minlength=U)
        pm_m = np.bincount(bids, weights=pm_s * pi_s, minlength=U) / np.maximum(pi_m, 1e-12)
    else:
        pm_m, pi_m = pm, pi
    tot = float(pi_m.sum())
    if tot <= 1e-12:
        e = np.empty(0, dtype=np.float64)
        return e, e, e, e
    oi_full = pi_m / tot
    om_full = pm_m
    if len(om_full) <= p_max:
        return om_full, oi_full, om_full, oi_full
    top_idx = np.argsort(-oi_full, kind="mergesort")[:p_max]
    top_idx.sort()
    return om_full, oi_full, om_full[top_idx], oi_full[top_idx]


def coalesce_pred_slots(
    frag_mass: np.ndarray,   # (F,) float64
    offs: np.ndarray,        # (C,) float64
    gate: np.ndarray,        # (F, C) bool
    pred_int: np.ndarray,    # (F, C) float64 non-negative raw intensities (already squared for V9/V10!)
    prec_mz: float,
    merge_da: float = 0.003,
    min_int: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 3-mDa single-linkage coalescing of active gated predicted ions in [40, prec-1.5).
    Returns normalized `(pm_b, pi_b)` sorted ascending by m/z.
    """
    F = len(frag_mass)
    if F == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e
    ion_mz = frag_mass[:, None] + offs[None, :]
    in_rng = (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5) & gate[:F, :] & (pred_int[:F, :] > min_int)
    flat_v = np.flatnonzero(in_rng.ravel())
    if len(flat_v) == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e
    pm_raw = ion_mz.ravel()[flat_v]
    pi_raw = pred_int[:F, :].ravel()[flat_v].astype(np.float64)
    order = np.argsort(pm_raw, kind="mergesort")
    pm_s = pm_raw[order]
    pi_s = pi_raw[order]
    if len(pm_s) == 1:
        pm_b = pm_s
        pi_b = np.ones(1, dtype=np.float64)
    else:
        br = np.empty(len(pm_s), dtype=np.int32)
        br[0] = 0
        br[1:] = (np.diff(pm_s) > merge_da).astype(np.int32)
        bids = np.cumsum(br, dtype=np.int32)
        U = int(bids[-1]) + 1
        pi_b = np.bincount(bids, weights=pi_s, minlength=U)
        pm_b = np.bincount(bids, weights=pm_s * pi_s, minlength=U) / np.maximum(pi_b, 1e-12)
        tot = float(pi_b.sum())
        if tot <= 1e-12:
            e = np.empty(0, dtype=np.float64)
            return e, e
        pi_b = pi_b / tot
    return pm_b, pi_b


def project_coalesced_to_obs(
    pm_b: np.ndarray,      # (U,) sorted coalesced predicted m/z
    pi_b: np.ndarray,      # (U,) normalized coalesced predicted prob (sum=1)
    om_full: np.ndarray,   # (Pf,) sorted obs m/z (full filtered)
    oi_full: np.ndarray,   # (Pf,) normalized obs intensity (sum=1)
    om_top: np.ndarray,    # (Pt,) top-P_MAX obs m/z sorted
    prec_mz: float,
    ppm_tol: float = 15.0,
    mz_exp: float = 0.75,  # 0.75 for S20 native cos75; 0.375 for V9/V10 native Stein-Scott (mz^0.75/2)
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project coalesced predicted spectrum `(pm_b, pi_b)` onto `(om_top, om_full)`.
    Returns:
      p_hat_top:   (Pt,) float32 predicted prob at each observed peak in om_top
      hit_top:     (Pt,) bool
      err_norm:    (Pt,) float32 signed error in [-1, 1] (err_ppm / ppm_tol)
      phys:        (15,) float32 phantom + fidelity summary vector
    """
    Pt = len(om_top)
    U = len(pm_b)
    p_hat_top = np.zeros(Pt, dtype=np.float32)
    hit_top = np.zeros(Pt, dtype=bool)
    err_norm = np.zeros(Pt, dtype=np.float32)
    phys = np.zeros(N_PHYS, dtype=np.float32)
    if U == 0 or len(om_full) == 0:
        if len(om_full) > 0:
            phys[13] = float(oi_full.max())
        return p_hat_top, hit_top, err_norm, phys

    # 1. Match full observed peaks to nearest coalesced predicted bin (for exact cos75, s_ent, and true phantom detection!)
    idx_f = np.searchsorted(pm_b, om_full)
    best_b = np.full(len(om_full), -1, dtype=np.int32)
    best_e = np.full(len(om_full), 1e9, dtype=np.float64)
    v1 = idx_f < U
    if np.any(v1):
        i1 = idx_f[v1]
        best_b[v1] = i1
        best_e[v1] = np.abs(pm_b[i1] - om_full[v1])
    v2 = idx_f > 0
    if np.any(v2):
        i2 = idx_f[v2] - 1
        e2 = np.abs(pm_b[i2] - om_full[v2])
        imp = e2 < best_e[v2]
        if np.any(imp):
            pidx = np.flatnonzero(v2)[imp]
            best_b[pidx] = i2[imp]
            best_e[pidx] = e2[imp]
    tol_f = np.maximum(0.005, om_full * (ppm_tol * 1e-6))
    hit_f = (best_b >= 0) & (best_e <= tol_f)

    bin_matched = np.zeros(U, dtype=bool)
    if np.any(hit_f):
        hb = best_b[hit_f]
        bin_matched[hb] = True
        obs_on_b = np.bincount(hb, weights=oi_full[hit_f], minlength=U)

        w_p = (pm_b ** mz_exp) * np.sqrt(np.maximum(pi_b, 0.0))
        w_o_all_sq = float(np.sum(((om_full ** mz_exp) ** 2) * np.maximum(oi_full, 0.0)))
        w_o_b = (pm_b ** mz_exp) * np.sqrt(np.maximum(obs_on_b, 0.0))
        denom = math.sqrt(max(float(np.dot(w_p, w_p)), 1e-12) * max(w_o_all_sq, 1e-12))
        cos75 = min(1.0, float(np.dot(w_p, w_o_b)) / denom)

        nz = (pi_b > 1e-12) & (obs_on_b > 1e-12)
        if np.any(nz):
            pmz, qmz = pi_b[nz], obs_on_b[nz]
            s_ent = float(np.sum((pmz + qmz) * np.log2(pmz + qmz) - pmz * np.log2(pmz) - qmz * np.log2(qmz))) * 0.5
            s_ent = max(0.0, min(1.0, s_ent))
        else:
            s_ent = 0.0
        obs_expl = float(oi_full[hit_f].sum())
        obs_unexpl_max = float(oi_full[~hit_f].max()) if np.any(~hit_f) else 0.0
    else:
        cos75 = 0.0
        s_ent = 0.0
        obs_expl = 0.0
        obs_unexpl_max = float(oi_full.max())

    # 2. Phantom peak statistics (all predicted bins NOT matched by any real peak in om_full)
    unm = ~bin_matched
    if np.any(unm):
        ph_i = pi_b[unm]
        ph_mz = pm_b[unm]
        ph_sum = float(ph_i.sum())
        n_ph = len(ph_i)
        if n_ph > 3:
            top3 = np.argpartition(-ph_i, 2)[:3]
            top3 = top3[np.argsort(-ph_i[top3], kind="mergesort")]
        else:
            top3 = np.argsort(-ph_i, kind="mergesort")
        ph_max = float(ph_i[top3[0]])
        t3_i = [float(ph_i[j]) for j in top3] + [0.0] * (3 - len(top3))
        t3_mz = [float(ph_mz[j] / max(prec_mz, 1.0)) for j in top3] + [0.0] * (3 - len(top3))
        cnt01 = float((ph_i > 0.01).sum()) / 20.0
        cnt05 = float((ph_i > 0.05).sum()) / 10.0
    else:
        ph_sum, ph_max = 0.0, 0.0
        t3_i = [0.0, 0.0, 0.0]
        t3_mz = [0.0, 0.0, 0.0]
        cnt01, cnt05 = 0.0, 0.0

    phys[:] = [
        ph_sum, ph_max,
        t3_i[0], t3_i[1], t3_i[2],
        t3_mz[0], t3_mz[1], t3_mz[2],
        cnt01, cnt05,
        cos75, s_ent, obs_expl, obs_unexpl_max,
        math.log1p(U) / 5.0,
    ]

    # 3. Project onto top-P_MAX observed peaks (reuse exact match if len(om_top)==len(om_full))
    if Pt > 0:
        if Pt == len(om_full):
            bb_t = best_b
            ht_t = hit_f
        else:
            idx_t = np.searchsorted(pm_b, om_top)
            bb_t = np.full(Pt, -1, dtype=np.int32)
            be_t = np.full(Pt, 1e9, dtype=np.float64)
            v1t = idx_t < U
            if np.any(v1t):
                i1t = idx_t[v1t]
                bb_t[v1t] = i1t
                be_t[v1t] = np.abs(pm_b[i1t] - om_top[v1t])
            v2t = idx_t > 0
            if np.any(v2t):
                i2t = idx_t[v2t] - 1
                e2t = np.abs(pm_b[i2t] - om_top[v2t])
                impt = e2t < be_t[v2t]
                if np.any(impt):
                    pidxt = np.flatnonzero(v2t)[impt]
                    bb_t[pidxt] = i2t[impt]
                    be_t[pidxt] = e2t[impt]
            tol_t = np.maximum(0.005, om_top * (ppm_tol * 1e-6))
            ht_t = (bb_t >= 0) & (be_t <= tol_t)
        if np.any(ht_t):
            h_idx = np.flatnonzero(ht_t)
            u_idx = bb_t[h_idx]
            p_hat_top[h_idx] = pi_b[u_idx].astype(np.float32)
            hit_top[h_idx] = True
            ppm_e = (pm_b[u_idx] - om_top[h_idx]) / np.maximum(om_top[h_idx] * 1e-6, 1e-3)
            err_norm[h_idx] = np.clip(ppm_e / ppm_tol, -1.0, 1.0).astype(np.float32)

    return p_hat_top, hit_top, err_norm, phys


def pairwise_pred_cosine(spec_list: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Vectorized exact 10-mDa-binned Stein-Scott mz^0.5 * sqrt(I) pairwise cosine for K predicted spectra."""
    K = len(spec_list)
    if K == 0:
        return np.zeros((0, 0), dtype=np.float32)
    lens = [len(pm) for pm, _ in spec_list]
    tot = sum(lens)
    if tot == 0:
        return np.eye(K, dtype=np.float32)
    all_q = np.empty(tot, dtype=np.int64)
    all_w = np.empty(tot, dtype=np.float32)
    all_k = np.empty(tot, dtype=np.int32)
    pos = 0
    for k, (pm, pi) in enumerate(spec_list):
        ln = len(pm)
        if ln == 0:
            continue
        all_q[pos : pos + ln] = np.rint(pm * 100.0).astype(np.int64)
        all_w[pos : pos + ln] = ((pm ** 0.5) * np.sqrt(np.maximum(pi, 0.0))).astype(np.float32)
        all_k[pos : pos + ln] = k
        pos += ln
    _, inv = np.unique(all_q, return_inverse=True)
    M = int(inv.max()) + 1
    W = np.zeros((K, M), dtype=np.float32)
    np.add.at(W, (all_k, inv), all_w)
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    W /= np.maximum(norms, 1e-8)
    C = W @ W.T
    np.clip(C, 0.0, 1.0, out=C)
    return C


def _parse_smiles_chunk(args_tuple: tuple[list[str], bool]) -> dict[str, dict]:
    smis, need_s20 = args_tuple
    RDLogger.DisableLog("rdApp.*")
    out: dict[str, dict] = {}
    for s in smis:
        fi = mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
        mol = Chem.MolFromSmiles(str(s))
        g6 = v6k.smiles_to_graph(str(s), max_atoms=96)
        if fi is not None and mol is not None:
            el6 = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
        else:
            el6 = np.zeros(1, dtype=np.uint8)
        if mol is not None:
            bv = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
            fp_arr = np.zeros(2048, dtype=np.uint8)
            DataStructs.ConvertToNumpyArray(bv, fp_arr)
            fp_u64 = np.packbits(fp_arr).view(np.uint64)
        else:
            fp_u64 = np.zeros(32, dtype=np.uint64)
        rec = {"fi": fi, "g6": g6, "el6": el6, "fp_u64": fp_u64}
        if need_s20:
            s20r = smiles_to_graph_and_cleavage(str(s), max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
            if s20r is not None:
                s20r["m_ret_np"] = unpack_frag_masks(s20r["frag_lo"], s20r["frag_hi"], s20r["n_atoms"])
            rec["s20"] = s20r
        out[s] = rec
    return out


def parse_smiles_parallel(uniq_smis: list[str], need_s20: bool, n_workers: int = 10) -> dict[str, dict]:
    if not uniq_smis:
        return {}
    chunk = max(1, (len(uniq_smis) + n_workers - 1) // n_workers)
    tasks = [(uniq_smis[i : i + chunk], need_s20) for i in range(0, len(uniq_smis), chunk)]
    merged: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for d in ex.map(_parse_smiles_chunk, tasks):
            merged.update(d)
    return merged


def tanimoto_matrix_from_u64(fp_u64: np.ndarray, pop_lut: np.ndarray) -> np.ndarray:
    """Exact Morgan-2 2048-bit KxK Tanimoto matrix from (K, 32) uint64."""
    K = fp_u64.shape[0]
    bits = pop_lut[fp_u64.view(np.uint8)].sum(axis=1).astype(np.float32)  # (K,)
    inter = pop_lut[np.bitwise_and(fp_u64[:, None, :], fp_u64[None, :, :]).view(np.uint8)].sum(axis=-1).astype(np.float32)
    union = bits[:, None] + bits[None, :] - inter
    T = inter / np.maximum(union, 1.0)
    np.fill_diagonal(T, 1.0)
    return T


class LocalS20Store:
    """Lightweight read-only loader for precomputed S20 cache (`data/s20_xphys_cache`) + S19 spectra."""

    def __init__(self) -> None:
        self.mols = pd.read_parquet(S19_CACHE / "molecules.parquet")
        self.mol_smis = self.mols["smiles"].astype(str).to_numpy()
        idx = np.load(S20_CACHE / "index.npz")
        self.atom_off = idx["atom_off"]
        self.edge_off = idx["edge_off"]
        self.frag_off = idx["frag_off"]
        self.n_rings = idx["n_rings"]
        self.tot_mass = idx["tot_mass"]
        tot_a, tot_e, tot_f = int(self.atom_off[-1]), int(self.edge_off[-1]), int(self.frag_off[-1])
        self.atom_cat = np.memmap(S20_CACHE / "atom_cat.bin", dtype=np.uint8, mode="r", shape=(tot_a, 8))
        self.atom_num = np.memmap(S20_CACHE / "atom_num.bin", dtype=np.float32, mode="r", shape=(tot_a, 2))
        self.edge_src = np.memmap(S20_CACHE / "edge_src.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_dst = np.memmap(S20_CACHE / "edge_dst.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_cat = np.memmap(S20_CACHE / "edge_cat.bin", dtype=np.uint8, mode="r", shape=(tot_e, 3))
        self.edge_cost = np.memmap(S20_CACHE / "edge_cost.bin", dtype=np.float32, mode="r", shape=(tot_e,))
        self.frag_lo = np.memmap(S20_CACHE / "frag_lo.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_hi = np.memmap(S20_CACHE / "frag_hi.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_mass = np.memmap(S20_CACHE / "frag_mass.bin", dtype=np.float64, mode="r", shape=(tot_f,))
        self.frag_cost = np.memmap(S20_CACHE / "frag_cost.bin", dtype=np.float32, mode="r", shape=(tot_f,))
        self.frag_depth = np.memmap(S20_CACHE / "frag_depth.bin", dtype=np.uint8, mode="r", shape=(tot_f,))

        sp = np.load(S19_CACHE / "spec_idx.npz")
        self.sp_len = sp["lengths"]
        self.sp_aid = sp["adduct_id"]
        N_sp = len(self.sp_len)
        self.peaks_mz = np.memmap(S19_CACHE / "peaks_mz.bin", dtype=np.float64, mode="r", shape=(N_sp, 96))
        self.peaks_it = np.memmap(S19_CACHE / "peaks_it.bin", dtype=np.float32, mode="r", shape=(N_sp, 96))
        self.prec_mz = np.memmap(S19_CACHE / "prec_mz.bin", dtype=np.float64, mode="r", shape=(N_sp,))
        self.meta = np.memmap(S19_CACHE / "meta.bin", dtype=np.float32, mode="r", shape=(N_sp, 18))

        fp_all = np.load(S19_CACHE / "fp_packed.npy", mmap_mode="r")
        self.fp_m2_u64 = np.ascontiguousarray(fp_all[:, :256]).view(np.uint64)

    def get_s20_rec(self, mi: int) -> dict:
        a0, a1 = int(self.atom_off[mi]), int(self.atom_off[mi + 1])
        e0, e1 = int(self.edge_off[mi]), int(self.edge_off[mi + 1])
        f0, f1 = int(self.frag_off[mi]), int(self.frag_off[mi + 1])
        na, ne, nf = a1 - a0, e1 - e0, f1 - f0
        flo = np.array(self.frag_lo[f0:f1], dtype=np.uint64)
        fhi = np.array(self.frag_hi[f0:f1], dtype=np.uint64)
        return {
            "n_atoms": na,
            "n_edges": ne,
            "n_frags": nf,
            "n_rings": int(self.n_rings[mi]),
            "tot_mass": float(self.tot_mass[mi]),
            "atom_cat": np.array(self.atom_cat[a0:a1], dtype=np.uint8),
            "atom_num": np.array(self.atom_num[a0:a1], dtype=np.float32),
            "edge_src": np.array(self.edge_src[e0:e1], dtype=np.uint8),
            "edge_dst": np.array(self.edge_dst[e0:e1], dtype=np.uint8),
            "edge_cat": np.array(self.edge_cat[e0:e1], dtype=np.uint8),
            "edge_cost": np.array(self.edge_cost[e0:e1], dtype=np.float32),
            "frag_mass": np.array(self.frag_mass[f0:f1], dtype=np.float64),
            "frag_cost": np.array(self.frag_cost[f0:f1], dtype=np.float32),
            "frag_depth": np.array(self.frag_depth[f0:f1], dtype=np.uint8),
            "m_ret_np": unpack_frag_masks(flo, fhi, na),
        }

    def get_spec_tuple(self, sid: int) -> tuple:
        L = int(self.sp_len[sid])
        mz = np.asarray(self.peaks_mz[sid, :L], dtype=np.float64)
        it = np.asarray(self.peaks_it[sid, :L], dtype=np.float64)
        prec = float(self.prec_mz[sid])
        aid = int(self.sp_aid[sid])
        ad_s = ID_TO_ADDUCT[aid] if 0 <= aid < len(ID_TO_ADDUCT) else ""
        mr = self.meta[sid]
        pol_i = 1 if float(mr[7]) >= 0.0 else -1
        ce_m = float(mr[2]) * 100.0
        ce_sp = float(mr[4]) * 100.0
        is_st = 1.0 if float(mr[5]) > 0.5 else 0.0
        ce_known = 1.0 if ce_m > 0.0 else 0.0
        if ce_m <= 0.0:
            ce_m = 30.0
        return (mz, it, prec, aid, ad_s, pol_i, ce_m, ce_sp, is_st, ce_known)


def load_models(device: torch.device) -> tuple[Any, Any, Any, Any, dict[str, str]]:
    shas = {}
    s20_s2, shas["s20_s2"] = load_s20_xphys_model(CKPT_S20_S2, device=str(device))
    s20_s2 = s20_s2.float().eval()
    s20_s3, shas["s20_s3"] = load_s20_xphys_model(CKPT_S20_S3, device=str(device))
    s20_s3 = s20_s3.float().eval()

    shas["v9"] = hashlib.sha256(CKPT_V9.read_bytes()).hexdigest()
    ck9 = torch.load(CKPT_V9, map_location=device, weights_only=False)
    v9 = v9k.V9TimsFwdFrag(ck9["cfg"]).to(device).float().eval()
    v9.load_state_dict(ck9["state_dict"], strict=True)

    shas["v10"] = hashlib.sha256(CKPT_V10.read_bytes()).hexdigest()
    ck10 = torch.load(CKPT_V10, map_location=device, weights_only=False)
    v10 = v10k.V10TimsFwdFragGPS(ck10["cfg"]).to(device).float().eval()
    v10.load_state_dict(ck10["state_dict"], strict=True)
    return s20_s2, s20_s3, v9, v10, shas


@torch.inference_mode()
def extract_split(
    split_name: str,
    slates: list[dict],
    s20_s2: Any,
    s20_s3: Any,
    v9: Any,
    v10: Any,
    device: torch.device,
    store: LocalS20Store | None,
    save_null_specs: bool = False,
    smoke_limit: int = 0,
) -> dict:
    t0 = time.time()
    if smoke_limit > 0:
        slates = slates[:smoke_limit]
    N = len(slates)
    is_local_cache = store is not None and ("cand_mol_idxs" in slates[0])

    # 1. Deduplicate and parse ALL unique SMILES for V9/V10 (and S20 if panel split)
    uniq_smis = sorted({s for sl in slates for s in sl["smis"]})
    t_p = time.time()
    parsed = parse_smiles_parallel(uniq_smis, need_s20=(not is_local_cache), n_workers=10)
    print(f"[{split_name}] Parsed {len(uniq_smis):,} unique SMILES in {time.time()-t_p:.1f}s", flush=True)

    dummy_g6 = v6k.smiles_to_graph("C", max_atoms=96)
    dummy_s20 = smiles_to_graph_and_cleavage("C", max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
    dummy_s20["m_ret_np"] = unpack_frag_masks(dummy_s20["frag_lo"], dummy_s20["frag_hi"], dummy_s20["n_atoms"])
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    # Pre-allocate compact ragged lists
    slate_ids: list[str] = []
    K_arr = np.zeros(N, dtype=np.int32)
    S_arr = np.zeros(N, dtype=np.int32)
    true_pos_arr = np.full(N, -1, dtype=np.int32)
    dev_fold_arr = np.full(N, -1, dtype=np.int32)

    obs_mz_list: list[np.ndarray] = []
    obs_q_list: list[np.ndarray] = []
    obs_val_list: list[np.ndarray] = []
    spec_meta_list: list[np.ndarray] = []

    p_hat_list: list[np.ndarray] = []
    matched_bits_list: list[np.ndarray] = []
    err_q_list: list[np.ndarray] = []
    phys_list: list[np.ndarray] = []

    pred_cos_list: list[np.ndarray] = []
    tanimoto_list: list[np.ndarray] = []

    null_pm_list: list[np.ndarray] = []
    null_pi_list: list[np.ndarray] = []

    t_gpu = time.time()
    bb_pool = ThreadPoolExecutor(max_workers=N_BB)
    for si, sl in enumerate(slates):
        slate_ids.append(str(sl["slate_id"]))
        smis = sl["smis"]
        K = len(smis)
        K_arr[si] = K
        true_pos_arr[si] = int(sl["true_pos"])
        dev_fold_arr[si] = int(sl.get("dev_fold", -1))

        # Parse & filter up to 4 diverse spectra
        raw_specs = sl["specs"]  # list of (mz, it, prec, aid, ad_s, pol_i, ce_m, ce_sp, is_st, ce_known)
        valid_specs = []
        for sp_t in raw_specs:
            om_f, oi_f, om_t, oi_t = merge_and_filter_obs_spectrum(sp_t[0], sp_t[1], sp_t[2])
            if len(om_f) >= 1:
                valid_specs.append((sp_t, om_f, oi_f, om_t, oi_t))
        S = len(valid_specs)
        S_arr[si] = S

        # Pairwise Tanimoto (exact Morgan-2 2048-bit)
        if is_local_cache:
            fp_u64 = store.fp_m2_u64[np.asarray(sl["cand_mol_idxs"], dtype=np.int64)]
        else:
            fp_u64 = np.stack([parsed[s]["fp_u64"] for s in smis], axis=0)
        tan_mat = tanimoto_matrix_from_u64(fp_u64, pop_lut).astype(np.float16)
        tanimoto_list.append(tan_mat.reshape(-1))

        if S == 0:
            pred_cos_list.append(np.broadcast_to(np.eye(K, dtype=np.float16)[:, :, None], (K, K, N_BB)).copy().reshape(-1, N_BB))
            continue

        # Store observed spectrum grid arrays for S spectra
        for sp_t, om_f, oi_f, om_t, oi_t in valid_specs:
            _, _, prec, aid, ad_s, pol_i, ce_m, ce_sp, is_st, ce_known = sp_t
            mz_pad = np.zeros(P_MAX, dtype=np.float32)
            q_pad = np.zeros(P_MAX, dtype=np.float32)
            v_pad = np.zeros(P_MAX, dtype=bool)
            pt = len(om_t)
            mz_pad[:pt] = om_t.astype(np.float32)
            q_pad[:pt] = oi_t.astype(np.float32)
            v_pad[:pt] = True
            obs_mz_list.append(mz_pad)
            obs_q_list.append(q_pad)
            obs_val_list.append(v_pad)
            spec_meta_list.append(
                np.array(
                    [prec / 1000.0, float(pol_i), ce_m / 100.0, ce_sp / 100.0, float(is_st), math.log1p(len(om_f)) / 5.0, float(aid) / 24.0],
                    dtype=np.float32,
                )
            )

        # ---- Prepare S20 recs & encode graphs ONCE for S20-S2 and S20-S3 ----
        if is_local_cache:
            s20_recs = [store.get_s20_rec(int(mi)) for mi in sl["cand_mol_idxs"]]
            s20_valid = [True] * K
        else:
            s20_recs = []
            s20_valid = []
            for s in smis:
                r = parsed[s]["s20"]
                s20_valid.append(r is not None)
                s20_recs.append(dummy_s20 if r is None else r)
        mb20 = _collate_parsed_recs(s20_recs, device)
        ha_s2, gm_s2, adj_s2 = s20_s2.encode_graphs(mb20)
        ha_s3, gm_s3, adj_s3 = s20_s3.encode_graphs(mb20)

        # ---- Prepare V6 graphs & MAGMa v2 frags & encode graphs ONCE for V9 and V10 ----
        gs6 = [dummy_g6 if parsed[s]["g6"] is None else parsed[s]["g6"] for s in smis]
        v6_valid = [parsed[s]["g6"] is not None for s in smis]
        gb6 = v6k.collate_graphs(gs6, device)
        H9, av9, gm9, adj9 = v9.encode_graphs(gb6, edge_drop=0.0)
        H10, av10, gm10, adj10, ae10 = v10.encode_graphs(gb6, edge_drop=0.0)
        Ag9, Ag10 = H9.shape[1], H10.shape[1]

        mr9_l, ff9_l, fm9_l, fn9_l = [], [], [], []
        mr10_l, ff10_l, fm10_l, el10_l, fn10_l = [], [], [], [], []
        for s in smis:
            fi = parsed[s]["fi"]
            mr9, ff9, fm9, fn9 = v9k.build_frag_tensors_from_finfo(fi, max_atoms=Ag9, max_frags=256)
            mr9_l.append(mr9); ff9_l.append(ff9); fm9_l.append(fm9); fn9_l.append(fn9)
            mr10, ff10, fm10, fn10 = v10k.build_frag_tensors_v10(fi, max_atoms=Ag10, max_frags=256)
            mr10_l.append(mr10); ff10_l.append(ff10); fm10_l.append(fm10); el10_l.append(parsed[s]["el6"]); fn10_l.append(fn10)

        mk9 = max(max(fn9_l), 1)
        mret9_t = torch.zeros((K, mk9, Ag9), dtype=torch.float32, device=device)
        ff9_t = torch.zeros((K, mk9, 10), dtype=torch.float32, device=device)
        fv9_t = torch.zeros((K, mk9), dtype=torch.bool, device=device)
        for ci in range(K):
            if fn9_l[ci] > 0:
                mret9_t[ci, : fn9_l[ci], :Ag9] = torch.from_numpy(mr9_l[ci][:, :Ag9]).to(device)
                ff9_t[ci, : fn9_l[ci]] = torch.from_numpy(ff9_l[ci]).to(device)
                fv9_t[ci, : fn9_l[ci]] = True

        mk10 = max(max(fn10_l), 1)
        mret10_t = torch.zeros((K, mk10, Ag10), dtype=torch.float32, device=device)
        ff10_t = torch.zeros((K, mk10, 11), dtype=torch.float32, device=device)
        fv10_t = torch.zeros((K, mk10), dtype=torch.bool, device=device)
        for ci in range(K):
            if fn10_l[ci] > 0:
                mret10_t[ci, : fn10_l[ci], :Ag10] = torch.from_numpy(mr10_l[ci][:, :Ag10]).to(device)
                ff10_t[ci, : fn10_l[ci]] = torch.from_numpy(ff10_l[ci]).to(device)
                fv10_t[ci, : fn10_l[ci]] = True

        # Batched GPU forward passes across ALL unique conditions in this slate (1 launch per backbone!)
        uniq_ck20_list: list[tuple] = []
        ck20_to_idx: dict[tuple, int] = {}
        uniq_ck6_list: list[tuple] = []
        ck6_to_idx: dict[tuple, int] = {}
        spec_ck20_i: list[int] = []
        spec_ck6_i: list[int] = []
        for sp_t, _, _, _, _ in valid_specs:
            _, _, prec, aid20, ad_s, pol_i, ce_m, ce_sp, is_st, ce_known = sp_t
            ce_r = round(float(ce_m) / 5.0) * 5.0
            cs_r = round(float(ce_sp) / 10.0) * 10.0
            st_i = int(is_st > 0.5)
            pr_r = round(float(prec), 1)
            ck20 = (aid20, ad_s, pol_i, ce_r, cs_r, st_i, pr_r)
            if ck20 not in ck20_to_idx:
                ck20_to_idx[ck20] = len(uniq_ck20_list)
                uniq_ck20_list.append(ck20)
            spec_ck20_i.append(ck20_to_idx[ck20])
            aid6 = v6k.adduct_to_index(ad_s)
            ck6 = (ad_s, aid6, ce_r, int(ce_known > 0.5), pol_i, pr_r)
            if ck6 not in ck6_to_idx:
                ck6_to_idx[ck6] = len(uniq_ck6_list)
                uniq_ck6_list.append(ck6)
            spec_ck6_i.append(ck6_to_idx[ck6])

        # --- S20-S2 & S20-S3 batched over C20 conditions ---
        C20 = len(uniq_ck20_list)
        offs20_by_c, fg20_by_c = [], []
        ch_act20_rows, aid20_rows, ce20_rows, cs20_rows, st20_rows, pol20_rows, pr20_rows = [], [], [], [], [], [], []
        for aid20, ad_s, pol_i, ce_r, cs_r, st_i, pr_r in uniq_ck20_list:
            offs20, ch_act20 = get_ion_channel_offsets_20(ad_s, pol_i)
            offs20_by_c.append(offs20)
            fg20_by_c.append([compute_frag_channel_gate_np_20(s20_recs[ci]["m_ret_np"], s20_recs[ci]["atom_cat"][:, 0], ch_act20) for ci in range(K)])
            ch_act20_rows.append(np.broadcast_to(ch_act20[None, :], (K, 20)))
            aid20_rows.append(np.full(K, aid20, dtype=np.int64))
            ce20_rows.append(np.full(K, float(ce_r), dtype=np.float32))
            cs20_rows.append(np.full(K, float(cs_r), dtype=np.float32))
            st20_rows.append(np.full(K, float(st_i), dtype=np.float32))
            pol20_rows.append(np.full(K, float(pol_i), dtype=np.float32))
            pr20_rows.append(np.full(K, float(pr_r), dtype=np.float32))

        def _rep_c(t: torch.Tensor, c: int) -> torch.Tensor:
            return t.contiguous() if c == 1 else t.repeat(c, *([1] * (t.ndim - 1))).contiguous()

        av20_r = _rep_c(mb20["a_valid"], C20)
        ae20_r = _rep_c(mb20["atom_cat"][:, :, 0], C20)
        mr20_r = _rep_c(mb20["m_ret"], C20)
        ff20_r = _rep_c(mb20["frag_feat"], C20)
        fv20_r = _rep_c(mb20["f_valid"], C20)
        aid20_t = torch.from_numpy(np.concatenate(aid20_rows)).to(device)
        ce20_t = torch.from_numpy(np.concatenate(ce20_rows)).to(device)
        cs20_t = torch.from_numpy(np.concatenate(cs20_rows)).to(device)
        st20_t = torch.from_numpy(np.concatenate(st20_rows)).to(device)
        pol20_t = torch.from_numpy(np.concatenate(pol20_rows)).to(device)
        pr20_t = torch.from_numpy(np.concatenate(pr20_rows)).to(device)
        ca20_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(ch_act20_rows, axis=0))).to(device)

        p_s2_all, _ = s20_s2.forward_predict(
            _rep_c(ha_s2, C20), av20_r, _rep_c(gm_s2, C20), _rep_c(adj_s2, C20), ae20_r, mr20_r, ff20_r, fv20_r,
            aid20_t, ce20_t, cs20_t, st20_t, pol20_t, pr20_t, ca20_t,
        )
        p_s3_all, _ = s20_s3.forward_predict(
            _rep_c(ha_s3, C20), av20_r, _rep_c(gm_s3, C20), _rep_c(adj_s3, C20), ae20_r, mr20_r, ff20_r, fv20_r,
            aid20_t, ce20_t, cs20_t, st20_t, pol20_t, pr20_t, ca20_t,
        )
        p_s2_np = p_s2_all.float().cpu().numpy().reshape(C20, K, -1, 20)
        p_s3_np = p_s3_all.float().cpu().numpy().reshape(C20, K, -1, 20)

        # --- V9 & V10 batched over C6 conditions ---
        C6 = len(uniq_ck6_list)
        offs9_by_c, ca9_by_c, offs10_by_c, fg10_by_c = [], [], [], []
        ca9_rows, ca10_rows, aid6_rows, ce6_rows, ck6_rows, pol6_rows, pr6_rows = [], [], [], [], [], [], []
        for ad_s, aid6, ce_r, cki, pol_i, pr_r in uniq_ck6_list:
            offs9, ca9 = v9k.get_ion_channel_offsets(ad_s, pol_i)
            offs10, ca10 = v10k.get_ion_channel_offsets_v10(ad_s, pol_i)
            offs9_by_c.append(offs9); ca9_by_c.append(ca9)
            offs10_by_c.append(offs10)
            fg10_by_c.append([v10k.compute_frag_channel_gate(mr10_l[ci], el10_l[ci], ca10)[0] if fn10_l[ci] > 0 else None for ci in range(K)])
            ca9_rows.append(np.broadcast_to(ca9[None, :], (K, 6)))
            ca10_rows.append(np.broadcast_to(ca10[None, :], (K, 14)))
            aid6_rows.append(np.full(K, aid6, dtype=np.int64))
            ce6_rows.append(np.full(K, float(ce_r), dtype=np.float32))
            ck6_rows.append(np.full(K, float(cki), dtype=np.float32))
            pol6_rows.append(np.full(K, float(pol_i), dtype=np.float32))
            pr6_rows.append(np.full(K, float(pr_r), dtype=np.float32))

        aid6_t = torch.from_numpy(np.concatenate(aid6_rows)).to(device)
        ce6_t = torch.from_numpy(np.concatenate(ce6_rows)).to(device)
        ck6_t = torch.from_numpy(np.concatenate(ck6_rows)).to(device)
        pol6_t = torch.from_numpy(np.concatenate(pol6_rows)).to(device)
        pr6_t = torch.from_numpy(np.concatenate(pr6_rows)).to(device)
        tims6_t = torch.ones_like(ce6_t)

        c9_all = v9.encode_condition(aid6_t, ce6_t, ck6_t, pol6_t, tims6_t, pr6_t)
        p9_all = v9.predict_from_graph_tokens(
            _rep_c(H9, C6), _rep_c(av9, C6), _rep_c(gm9, C6), _rep_c(adj9, C6),
            _rep_c(mret9_t, C6), _rep_c(ff9_t, C6), _rep_c(fv9_t, C6),
            c9_all, torch.from_numpy(np.concatenate(ca9_rows, axis=0)).to(device),
        )
        p9_int = (p9_all.float().cpu().numpy().reshape(C6, K, -1, 6)) ** 2

        c10_all = v10.encode_condition(aid6_t, ce6_t, ck6_t, pol6_t, tims6_t, pr6_t)
        p10_all = v10.predict_from_graph_tokens(
            _rep_c(H10, C6), _rep_c(av10, C6), _rep_c(gm10, C6), _rep_c(adj10, C6), _rep_c(ae10, C6),
            _rep_c(mret10_t, C6), _rep_c(ff10_t, C6), _rep_c(fv10_t, C6),
            c10_all, torch.from_numpy(np.concatenate(ca10_rows, axis=0)).to(device),
        )
        p10_int = (p10_all.float().cpu().numpy().reshape(C6, K, -1, 14)) ** 2

        p_hat_sl = np.zeros((K, S, P_MAX, N_BB), dtype=np.float16)
        mbits_sl = np.zeros((K, S, P_MAX), dtype=np.uint8)
        errq_sl = np.zeros((K, S, P_MAX, N_BB), dtype=np.int8)
        phys_sl = np.zeros((K, S, N_BB, N_PHYS), dtype=np.float32)
        pcos_acc = np.zeros((K, K, N_BB), dtype=np.float32)

        if save_null_specs:
            null_pm_sl = np.zeros((K, S, N_BB, NULL_TOPK), dtype=np.float32)
            null_pi_sl = np.zeros((K, S, N_BB, NULL_TOPK), dtype=np.float16)

        # Run all 4 backbones' CPU coalescing + projection + pairwise cosine in parallel across 4 threads (deterministic!)
        def _process_backbone(b_idx: int) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
            ph_b = np.zeros((K, S, P_MAX), dtype=np.float16)
            hb_b = np.zeros((K, S, P_MAX), dtype=np.uint8)
            eq_b = np.zeros((K, S, P_MAX), dtype=np.int8)
            py_b = np.zeros((K, S, N_PHYS), dtype=np.float32)
            pc_b = np.zeros((K, K), dtype=np.float32)
            npm_b = np.zeros((K, S, NULL_TOPK), dtype=np.float32) if save_null_specs else None
            npi_b = np.zeros((K, S, NULL_TOPK), dtype=np.float16) if save_null_specs else None
            local_coal: dict[tuple, tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]] = {}
            mz_exp_b = 0.75 if b_idx < 2 else 0.375

            for s_idx, (sp_t, om_f, oi_f, om_t, oi_t) in enumerate(valid_specs):
                prec = sp_t[2]
                pr2 = round(float(prec), 2)
                c20_i = spec_ck20_i[s_idx]
                c6_i = spec_ck6_i[s_idx]
                pt = len(om_t)
                cc_key = (c20_i if b_idx < 2 else c6_i, pr2)
                if cc_key not in local_coal:
                    coal_specs_k: list[tuple[np.ndarray, np.ndarray]] = []
                    for ci in range(K):
                        if b_idx == 0:
                            if s20_valid[ci]:
                                nf = s20_recs[ci]["n_frags"]
                                pm_b, pi_b = coalesce_pred_slots(s20_recs[ci]["frag_mass"], offs20_by_c[c20_i], fg20_by_c[c20_i][ci], p_s2_np[c20_i, ci, :nf, :], prec, min_int=1e-7)
                            else:
                                pm_b, pi_b = np.empty(0), np.empty(0)
                        elif b_idx == 1:
                            if s20_valid[ci]:
                                nf = s20_recs[ci]["n_frags"]
                                pm_b, pi_b = coalesce_pred_slots(s20_recs[ci]["frag_mass"], offs20_by_c[c20_i], fg20_by_c[c20_i][ci], p_s3_np[c20_i, ci, :nf, :], prec, min_int=1e-7)
                            else:
                                pm_b, pi_b = np.empty(0), np.empty(0)
                        elif b_idx == 2:
                            if v6_valid[ci] and fn9_l[ci] > 0:
                                gate9 = np.broadcast_to(ca9_by_c[c6_i][None, :], (fn9_l[ci], 6))
                                pm_b, pi_b = coalesce_pred_slots(fm9_l[ci], offs9_by_c[c6_i], gate9, p9_int[c6_i, ci, : fn9_l[ci], :], prec, min_int=1e-8)
                            else:
                                pm_b, pi_b = np.empty(0), np.empty(0)
                        else:
                            if v6_valid[ci] and fn10_l[ci] > 0 and fg10_by_c[c6_i][ci] is not None:
                                pm_b, pi_b = coalesce_pred_slots(fm10_l[ci], offs10_by_c[c6_i], fg10_by_c[c6_i][ci], p10_int[c6_i, ci, : fn10_l[ci], :], prec, min_int=1e-8)
                            else:
                                pm_b, pi_b = np.empty(0), np.empty(0)
                        coal_specs_k.append((pm_b, pi_b))
                    local_coal[cc_key] = (coal_specs_k, pairwise_pred_cosine(coal_specs_k))
                coal_specs_k, pcos_s = local_coal[cc_key]
                pc_b += pcos_s

                for ci in range(K):
                    pm_b, pi_b = coal_specs_k[ci]
                    if save_null_specs and len(pm_b) > 0:
                        if len(pm_b) <= NULL_TOPK:
                            kk = len(pm_b)
                            npm_b[ci, s_idx, :kk] = pm_b.astype(np.float32)
                            npi_b[ci, s_idx, :kk] = pi_b.astype(np.float16)
                        else:
                            ti = np.argpartition(-pi_b, NULL_TOPK - 1)[:NULL_TOPK]
                            ti.sort()
                            npm_b[ci, s_idx, :] = pm_b[ti].astype(np.float32)
                            npi_b[ci, s_idx, :] = pi_b[ti].astype(np.float16)

                    ph_top, h_top, en_top, phys_v = project_coalesced_to_obs(pm_b, pi_b, om_f, oi_f, om_t, prec, mz_exp=mz_exp_b)
                    if pt > 0:
                        ph_b[ci, s_idx, :pt] = ph_top.astype(np.float16)
                        hb_b[ci, s_idx, :pt] = h_top.astype(np.uint8) << b_idx
                        eq_b[ci, s_idx, :pt] = np.rint(en_top * 127.0).astype(np.int8)
                    py_b[ci, s_idx, :] = phys_v
            return b_idx, ph_b, hb_b, eq_b, py_b, pc_b, npm_b, npi_b

        for b_idx, ph_b, hb_b, eq_b, py_b, pc_b, npm_b, npi_b in bb_pool.map(_process_backbone, range(N_BB)):
            p_hat_sl[:, :, :, b_idx] = ph_b
            mbits_sl |= hb_b
            errq_sl[:, :, :, b_idx] = eq_b
            phys_sl[:, :, b_idx, :] = py_b
            pcos_acc[:, :, b_idx] = pc_b
            if save_null_specs:
                null_pm_sl[:, :, b_idx, :] = npm_b
                null_pi_sl[:, :, b_idx, :] = npi_b

        pcos_mean = (pcos_acc / float(S)).astype(np.float16)
        pred_cos_list.append(pcos_mean.reshape(-1, N_BB))
        p_hat_list.append(p_hat_sl.reshape(K * S, P_MAX, N_BB))
        matched_bits_list.append(mbits_sl.reshape(K * S, P_MAX))
        err_q_list.append(errq_sl.reshape(K * S, P_MAX, N_BB))
        phys_list.append(phys_sl.reshape(K * S, N_BB, N_PHYS))
        if save_null_specs:
            null_pm_list.append(null_pm_sl.reshape(K * S, N_BB, NULL_TOPK))
            null_pi_list.append(null_pi_sl.reshape(K * S, N_BB, NULL_TOPK))

        if (si + 1) % 500 == 0 or (si + 1) == N:
            el = time.time() - t_gpu
            rate = (si + 1) / max(el, 1e-6)
            eta = (N - si - 1) / max(rate, 1e-6)
            print(f"[{split_name}] {si+1}/{N} slates ({rate:.1f} slates/s, elapsed={el:.1f}s, ETA={eta:.1f}s)", flush=True)

    bb_pool.shutdown(wait=True)
    # Concatenate ragged arrays & save compactly
    cand_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(K_arr, out=cand_off[1:])
    spec_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(S_arr, out=spec_off[1:])
    ks_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(K_arr * S_arr, out=ks_off[1:])
    pair_off = np.zeros(N + 1, dtype=np.int64)
    np.cumsum(K_arr * K_arr, out=pair_off[1:])

    out_path = CACHE_DIR / (f"{split_name}_smoke_resid.npz" if smoke_limit > 0 else f"{split_name}_resid.npz")
    np.savez(
        out_path,
        slate_ids=np.asarray(slate_ids, dtype=object),
        K_arr=K_arr,
        S_arr=S_arr,
        true_pos=true_pos_arr,
        dev_fold=dev_fold_arr,
        cand_off=cand_off,
        spec_off=spec_off,
        ks_off=ks_off,
        pair_off=pair_off,
        obs_mz=np.stack(obs_mz_list, axis=0) if obs_mz_list else np.zeros((0, P_MAX), dtype=np.float32),
        obs_q=np.stack(obs_q_list, axis=0) if obs_q_list else np.zeros((0, P_MAX), dtype=np.float32),
        obs_valid=np.stack(obs_val_list, axis=0) if obs_val_list else np.zeros((0, P_MAX), dtype=bool),
        spec_meta=np.stack(spec_meta_list, axis=0) if spec_meta_list else np.zeros((0, 7), dtype=np.float32),
        p_hat=np.concatenate(p_hat_list, axis=0) if p_hat_list else np.zeros((0, P_MAX, N_BB), dtype=np.float16),
        matched_bits=np.concatenate(matched_bits_list, axis=0) if matched_bits_list else np.zeros((0, P_MAX), dtype=np.uint8),
        err_ppm_q=np.concatenate(err_q_list, axis=0) if err_q_list else np.zeros((0, P_MAX, N_BB), dtype=np.int8),
        spec_phys=np.concatenate(phys_list, axis=0) if phys_list else np.zeros((0, N_BB, N_PHYS), dtype=np.float32),
        pred_cos=np.concatenate(pred_cos_list, axis=0),
        tanimoto=np.concatenate(tanimoto_list, axis=0),
    )

    if save_null_specs and null_pm_list:
        null_path = CACHE_DIR / (f"{split_name}_smoke_pred_specs.npz" if smoke_limit > 0 else f"{split_name}_pred_specs.npz")
        np.savez(
            null_path,
            ks_off=ks_off,
            K_arr=K_arr,
            S_arr=S_arr,
            pred_mz=np.concatenate(null_pm_list, axis=0),
            pred_pi=np.concatenate(null_pi_list, axis=0),
        )

    # Quick standalone scalar MRR sanity diagnostic from extracted cos75 & s_ent!
    phys_all = np.concatenate(phys_list, axis=0) if phys_list else np.zeros((0, N_BB, N_PHYS), dtype=np.float32)
    bb_names = ["S20_S2", "S20_S3", "V9", "V10"]
    mrr_diag = {}
    for bi, bname in enumerate(bb_names):
        rrs = []
        for si in range(N):
            tp = int(true_pos_arr[si])
            K, S = int(K_arr[si]), int(S_arr[si])
            if tp < 0 or S == 0:
                rrs.append(0.0)
                continue
            sub = phys_all[ks_off[si] : ks_off[si + 1]].reshape(K, S, N_BB, N_PHYS)
            # S20 uses 0.55*cos75 + 0.45*s_ent; V9/V10 use cos75
            if bi in (0, 1):
                sc = (0.55 * sub[:, :, bi, 10] + 0.45 * sub[:, :, bi, 11]).mean(axis=1)
            else:
                sc = sub[:, :, bi, 10].mean(axis=1)
            ord_k = np.argsort(-sc, kind="mergesort")
            rk = int(np.flatnonzero(ord_k == tp)[0]) + 1
            rrs.append(1.0 / rk if rk <= 25 else 0.0)
        mrr_diag[bname] = round(float(np.mean(rrs)), 5)

    # Also 4-backbone average z-score standalone MRR!
    rrs_ens = []
    for si in range(N):
        tp = int(true_pos_arr[si])
        K, S = int(K_arr[si]), int(S_arr[si])
        if tp < 0 or S == 0:
            rrs_ens.append(0.0)
            continue
        sub = phys_all[ks_off[si] : ks_off[si + 1]].reshape(K, S, N_BB, N_PHYS)
        z_tot = np.zeros(K, dtype=np.float64)
        for bi in range(N_BB):
            sc = (0.55 * sub[:, :, bi, 10] + 0.45 * sub[:, :, bi, 11]).mean(axis=1) if bi in (0, 1) else sub[:, :, bi, 10].mean(axis=1)
            z_tot += (sc - sc.mean()) / (sc.std() + 1e-8)
        ord_k = np.argsort(-z_tot, kind="mergesort")
        rk = int(np.flatnonzero(ord_k == tp)[0]) + 1
        rrs_ens.append(1.0 / rk if rk <= 25 else 0.0)
    mrr_diag["4BB_ScalarZ_Avg"] = round(float(np.mean(rrs_ens)), 5)

    dt = time.time() - t0
    info = {
        "split": split_name,
        "n_slates": N,
        "elapsed_s": round(dt, 2),
        "file_mb": round(out_path.stat().st_size / 1e6, 2),
        "standalone_4spec_mrr": mrr_diag,
    }
    print(f"[{split_name}] DONE in {dt:.1f}s | {info['file_mb']} MB | standalone_4spec_mrr={mrr_diag}", flush=True)
    return info


def build_local_slates(df_path: Path, store: LocalS20Store) -> list[dict]:
    df = pd.read_parquet(df_path)
    out = []
    for r in df.itertuples(index=False):
        cmis = [int(x) for x in r.cand_mol_idxs]
        sids = [int(x) for x in r.spec_ids]
        out.append(
            {
                "slate_id": str(r.slate_id),
                "cand_mol_idxs": cmis,
                "smis": [str(store.mol_smis[m]) for m in cmis],
                "true_pos": int(r.true_pos),
                "dev_fold": int(r.dev_fold),
                "specs": [store.get_spec_tuple(s) for s in sids],
            }
        )
    return out


def build_panel_slates(panel_name: str, df: pd.DataFrame, rows_by_key: dict[str, list]) -> list[dict]:
    spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
    out = []
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        lbls = g["label"].to_numpy(dtype=np.int64)
        tp = int(np.flatnonzero(lbls == 1)[0]) if np.any(lbls == 1) else -1
        raw_rows = spec_map.get(ms, [])[:32]
        parsed_sp = [p for p in (_parse_spec_row(r) for r in raw_rows) if p is not None]
        if parsed_sp:
            aids = [x[3] for x in parsed_sp]
            pols = [x[5] for x in parsed_sp]
            ces = [x[6] for x in parsed_sp]
            bpis = [x[9] for x in parsed_sp]
            sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=4, rng=None)
            specs = []
            for j in sel:
                mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, _ = parsed_sp[j]
                ce_known = 1.0 if ce_m > 0.0 else 0.0
                specs.append((mz, it.astype(np.float64), prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, ce_known))
        else:
            specs = []
        out.append(
            {
                "slate_id": ms,
                "smis": smis,
                "true_pos": tp,
                "dev_fold": int(g["fold"].iloc[0]),
                "specs": specs,
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["cb", "hard", "np1500", "tof2k", "dev", "train"])
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    set_fp32_determinism(20261207)
    dev = torch.device(args.device)
    s20_s2, s20_s3, v9, v10, shas = load_models(dev)
    print(f"[Extract] Loaded 4 Pure-FP32 forward backbones: { {k: v[:10] for k, v in shas.items()} }", flush=True)

    need_local = any(s in ("train", "dev") for s in args.splits)
    need_panel = any(s in ("cb", "hard", "np1500", "tof2k") for s in args.splits)
    store = LocalS20Store() if need_local else None
    panels = cv3.load_base_panels() if need_panel else {}
    rows_by_key = load_blind_spec_rows_by_key() if need_panel else {}

    summary = {"precision": "fp32_strict", "backbone_shas": shas, "splits": {}}
    for sp_name in args.splits:
        if sp_name in ("train", "dev"):
            slates = build_local_slates(OUT_DIR / f"{sp_name}_slates.parquet", store)
            info = extract_split(sp_name, slates, s20_s2, s20_s3, v9, v10, dev, store=store, save_null_specs=False, smoke_limit=args.smoke)
        else:
            slates = build_panel_slates(sp_name, panels[sp_name], rows_by_key)
            save_null = sp_name in ("cb", "hard", "np1500")
            info = extract_split(sp_name, slates, s20_s2, s20_s3, v9, v10, dev, store=None, save_null_specs=save_null, smoke_limit=args.smoke)
        summary["splits"][sp_name] = info

    out_meta = CACHE_DIR / ("extract_smoke_summary.json" if args.smoke > 0 else "extract_summary.json")
    if out_meta.is_file() and args.smoke == 0:
        prev = json.loads(out_meta.read_text(encoding="utf-8"))
        prev["splits"].update(summary["splits"])
        summary = prev
    out_meta.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
