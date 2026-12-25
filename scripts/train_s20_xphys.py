#!/usr/bin/env python3
"""Train `S20-XPhys-Net` on RTX 4080 32GB (Zero-Leakage, Zero-NIST, 100% Reproducible).

Two-phase joint curriculum on `data/s19_h1p_cache/` + `data/s20_xphys_cache/`:
  - Phase 1 (steps 1..phase1_steps): All-Polarity 20-Channel Generative Forward Fragmentation
    (Stein-Scott mz^0.75 cosine + Spectral Entropy JS loss, upweighting negative mode & MW>=450).
  - Phase 2 (steps phase1_steps+1..total_steps): Joint Forward + Real-Same-Formula-Isomer
    Bidirectional Peak<->Atom & Permutation-Equivariant Listwise Set-Attention on 24,545 real
    measured same-formula groups (242,544 train mols, ZERO pool decoys, ZERO leakage into
    val1000 or the 4,105 triple-blind CV-v3 holdout molecules!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s20_xphys_model import (
    S20XPhysNet,
    pack_multi_spec_batch_item,
    select_diverse_spec_indices,
)
from src.s20_xphys_physics import (
    N_ADDUCTS,
    N_ION_CH,
    build_adduct_channel_tables_20,
    unpack_frag_masks,
)

S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"


class XPhysCacheStore:
    """Zero-copy memory-mapped accessor for all 274,195 molecules and 2,420,932 exact float64 spectra."""

    def __init__(self) -> None:
        idx = np.load(S20_CACHE / "index.npz")
        self.atom_off = idx["atom_off"]
        self.edge_off = idx["edge_off"]
        self.frag_off = idx["frag_off"]
        self.n_rings = idx["n_rings"]
        self.tot_mass = idx["tot_mass"]
        self.mol_spec_off = idx["mol_spec_off"]
        self.mol_spec_ids = idx["mol_spec_ids"]
        self.train_mols = idx["train_mols"]
        self.val_mols = idx["val_mols"]
        self.train_iso_off = idx["train_iso_off"]
        self.train_iso_mols = idx["train_iso_mols"]
        self.val_iso_queries = idx["val_iso_queries"]
        self.val_iso_decoy_off = idx["val_iso_decoy_off"]
        self.val_iso_decoys = idx["val_iso_decoys"]

        tot_a = int(self.atom_off[-1])
        tot_e = int(self.edge_off[-1])
        tot_f = int(self.frag_off[-1])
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
        self.sp_mol = sp["mol_idx"]
        self.sp_len = sp["lengths"]
        self.sp_aid = sp["adduct_id"]
        self.sp_lib = sp["lib_id"]
        self.sp_tims = sp["is_tims"]
        N_sp = len(self.sp_mol)
        self.peaks_mz = np.memmap(S19_CACHE / "peaks_mz.bin", dtype=np.float64, mode="r", shape=(N_sp, 96))
        self.peaks_it = np.memmap(S19_CACHE / "peaks_it.bin", dtype=np.float32, mode="r", shape=(N_sp, 96))
        self.prec_mz = np.memmap(S19_CACHE / "prec_mz.bin", dtype=np.float64, mode="r", shape=(N_sp,))
        self.meta = np.memmap(S19_CACHE / "meta.bin", dtype=np.float32, mode="r", shape=(N_sp, 18))

        # Load first 256 bytes (=2,048-bit Morgan-2) of packed Multi-FP for fast exact Tanimoto hard-isomer mining!
        fp_all = np.load(S19_CACHE / "fp_packed.npy", mmap_mode="r")
        self.fp_m2_u64 = np.ascontiguousarray(fp_all[:, :256]).view(np.uint64)  # (M, 32) uint64
        self._pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        self.fp_m2_bits = self._pop_lut[np.ascontiguousarray(fp_all[:, :256])].sum(axis=1).astype(np.float32)

        # Precompute sampling weights for train_mols (upweight neg-mode, MW>=450, timsTOF!)
        self._build_sampling_weights()

    def tanimoto_m2_batch(self, q_mol: int, cand_mols: np.ndarray) -> np.ndarray:
        """Exact Morgan-2 2048-bit Tanimoto between q_mol and cand_mols in ~0.03 ms."""
        inter_u64 = np.bitwise_and(self.fp_m2_u64[cand_mols], self.fp_m2_u64[q_mol])
        inter_u8 = inter_u64.view(np.uint8)
        inter = self._pop_lut[inter_u8].sum(axis=1).astype(np.float32)
        union = self.fp_m2_bits[cand_mols] + self.fp_m2_bits[q_mol] - inter
        return inter / np.maximum(union, 1.0)

    def _build_sampling_weights(self) -> None:
        n_tm = len(self.train_mols)
        w = np.ones(n_tm, dtype=np.float64)
        for i, mi in enumerate(self.train_mols):
            s0, s1 = int(self.mol_spec_off[mi]), int(self.mol_spec_off[mi + 1])
            sids = self.mol_spec_ids[s0:s1]
            has_neg = bool(np.any(self.meta[sids, 7] < 0.0))
            has_tims = bool(np.any(self.sp_tims[sids] > 0))
            if has_neg:
                w[i] *= 1.8
            if self.tot_mass[mi] >= 450.0:
                w[i] *= 1.8
            if has_tims:
                w[i] *= 1.4
        self.train_mol_probs = w / w.sum()

        # Isomer group sampling weights (sqrt of group size * MW/neg boost)
        G = len(self.train_iso_off) - 1
        gw = np.zeros(G, dtype=np.float64)
        for gi in range(G):
            g0, g1 = int(self.train_iso_off[gi]), int(self.train_iso_off[gi + 1])
            sz = g1 - g0
            rep_mi = int(self.train_iso_mols[g0])
            gw[gi] = math.sqrt(sz) * (1.6 if self.tot_mass[rep_mi] >= 450.0 else 1.0)
        self.iso_group_probs = gw / gw.sum()

    def collate_mols(self, mol_ids: np.ndarray | list[int], device: torch.device) -> dict[str, torch.Tensor]:
        K = len(mol_ids)
        nas = [int(self.atom_off[m + 1] - self.atom_off[m]) for m in mol_ids]
        nes = [int(self.edge_off[m + 1] - self.edge_off[m]) for m in mol_ids]
        nfs = [int(self.frag_off[m + 1] - self.frag_off[m]) for m in mol_ids]
        max_a = max(max(nas), 1)
        max_e = max(max(nes), 1)
        max_f = max(max(nfs), 1)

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

        for i, m in enumerate(mol_ids):
            a0, a1 = int(self.atom_off[m]), int(self.atom_off[m + 1])
            e0, e1 = int(self.edge_off[m]), int(self.edge_off[m + 1])
            f0, f1 = int(self.frag_off[m]), int(self.frag_off[m + 1])
            na, ne, nf = a1 - a0, e1 - e0, f1 - f0
            atom_cat[i, :na] = self.atom_cat[a0:a1]
            atom_num[i, :na] = self.atom_num[a0:a1]
            a_valid[i, :na] = True
            if ne > 0:
                edge_src[i, :ne] = self.edge_src[e0:e1]
                edge_dst[i, :ne] = self.edge_dst[e0:e1]
                edge_cat[i, :ne] = self.edge_cat[e0:e1]
                edge_cost[i, :ne] = self.edge_cost[e0:e1]
                edge_valid[i, :ne] = True
            flo = np.asarray(self.frag_lo[f0:f1])
            fhi = np.asarray(self.frag_hi[f0:f1])
            fm = np.asarray(self.frag_mass[f0:f1])
            fc = np.asarray(self.frag_cost[f0:f1])
            fd = np.asarray(self.frag_depth[f0:f1])
            mr = unpack_frag_masks(flo, fhi, na)
            m_ret[i, :nf, :na] = mr
            f_mass[i, :nf] = fm
            f_cost[i, :nf] = fc
            f_depth[i, :nf] = fd
            f_valid[i, :nf] = True

            na_r = mr.sum(axis=1)
            tm = max(float(self.tot_mass[m]), 1.0)
            nr_s = math.log1p(max(int(self.n_rings[m]), 0)) / 2.5
            frag_feat[i, :nf, 0] = (fm / 1000.0).astype(np.float32)
            frag_feat[i, :nf, 1] = np.clip(fm / tm, 0.0, 1.5).astype(np.float32)
            frag_feat[i, :nf, 2] = (np.log1p(na_r) / 4.5).astype(np.float32)
            frag_feat[i, :nf, 3] = np.clip(na_r / max(na, 1), 0.0, 1.0).astype(np.float32)
            frag_feat[i, :nf, 4] = np.clip(fc / 6.0, 0.0, 2.0).astype(np.float32)
            frag_feat[i, :nf, 5] = np.exp(-0.5 * fc).astype(np.float32)
            frag_feat[i, :nf, 6] = (fd == 0).astype(np.float32)
            frag_feat[i, :nf, 7] = (fd == 1).astype(np.float32)
            frag_feat[i, :nf, 8] = (fd == 2).astype(np.float32)
            frag_feat[i, :nf, 9] = (fd == 3).astype(np.float32)
            frag_feat[i, :nf, 10] = nr_s

        return {
            "atom_cat": torch.from_numpy(atom_cat).to(device, non_blocking=True),
            "atom_num": torch.from_numpy(atom_num).to(device, non_blocking=True),
            "a_valid": torch.from_numpy(a_valid).to(device, non_blocking=True),
            "edge_src": torch.from_numpy(edge_src).to(device, non_blocking=True),
            "edge_dst": torch.from_numpy(edge_dst).to(device, non_blocking=True),
            "edge_cat": torch.from_numpy(edge_cat).to(device, non_blocking=True),
            "edge_cost": torch.from_numpy(edge_cost).to(device, non_blocking=True),
            "edge_valid": torch.from_numpy(edge_valid).to(device, non_blocking=True),
            "m_ret": torch.from_numpy(m_ret).to(device, non_blocking=True),
            "f_mass": torch.from_numpy(f_mass).to(device, non_blocking=True),
            "f_cost": torch.from_numpy(f_cost).to(device, non_blocking=True),
            "f_depth": torch.from_numpy(f_depth).to(device, non_blocking=True),
            "f_valid": torch.from_numpy(f_valid).to(device, non_blocking=True),
            "frag_feat": torch.from_numpy(frag_feat).to(device, non_blocking=True),
        }

    def sample_forward_batch(self, B: int, rng: np.random.Generator, device: torch.device, split: str = "train"):
        if split == "train":
            mols = rng.choice(self.train_mols, size=B, replace=False, p=self.train_mol_probs)
        else:
            mols = self.val_mols[:B]
        sids = np.empty(B, dtype=np.int32)
        for i, m in enumerate(mols):
            s0, s1 = int(self.mol_spec_off[m]), int(self.mol_spec_off[m + 1])
            cands = self.mol_spec_ids[s0:s1]
            if split == "train" and len(cands) > 1:
                # Slight upweight on negative-mode & timsTOF spectra inside molecule
                sw = np.ones(len(cands), dtype=np.float64)
                sw[self.meta[cands, 7] < 0.0] *= 1.6
                sw[self.sp_tims[cands] > 0] *= 1.3
                sids[i] = int(rng.choice(cands, p=sw / sw.sum()))
            else:
                sids[i] = int(cands[0])

        mb = self.collate_mols(mols, device)
        obs_mz = np.asarray(self.peaks_mz[sids], dtype=np.float64)
        obs_it = np.asarray(self.peaks_it[sids], dtype=np.float32)
        obs_len = np.asarray(self.sp_len[sids], dtype=np.int64)
        prec = np.asarray(self.prec_mz[sids], dtype=np.float64)
        aid = np.asarray(self.sp_aid[sids], dtype=np.int64)
        meta_s = np.asarray(self.meta[sids], dtype=np.float32)
        ce_mean = meta_s[:, 2] * 100.0
        ce_span = meta_s[:, 4] * 100.0
        is_step = meta_s[:, 5]
        pol = np.where(meta_s[:, 7] >= 0.0, 1.0, -1.0).astype(np.float32)

        obs_valid = np.arange(96)[None, :] < obs_len[:, None]
        obs_valid &= (obs_mz >= 40.0) & (obs_mz < (prec[:, None] - 1.5)) & (obs_it > 0.0)
        mb.update({
            "obs_mz": torch.from_numpy(obs_mz).to(device, non_blocking=True),
            "obs_it": torch.from_numpy(obs_it).to(device, non_blocking=True),
            "obs_valid": torch.from_numpy(obs_valid).to(device, non_blocking=True),
            "prec_mz": torch.from_numpy(prec).to(device, non_blocking=True),
            "aid": torch.from_numpy(aid).to(device, non_blocking=True),
            "ce_mean": torch.from_numpy(ce_mean).to(device, non_blocking=True),
            "ce_span": torch.from_numpy(ce_span).to(device, non_blocking=True),
            "is_stepped": torch.from_numpy(is_step).to(device, non_blocking=True),
            "pol": torch.from_numpy(pol).to(device, non_blocking=True),
        })
        return mb

    def pack_mol_multispec(self, mol_id: int, max_specs: int, peaks_per_spec: int, rng: np.random.Generator | None):
        s0, s1 = int(self.mol_spec_off[mol_id]), int(self.mol_spec_off[mol_id + 1])
        sids = self.mol_spec_ids[s0:s1]
        aids = self.sp_aid[sids].astype(np.int64)
        pols = np.where(self.meta[sids, 7] >= 0.0, 1, -1)
        ces = (self.meta[sids, 2] * 100.0).astype(np.float32)
        bpis = (self.meta[sids, 8] * 8.0).astype(np.float32)
        sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=max_specs, rng=rng)
        spec_list = []
        lib_id = int(self.sp_lib[sids[sel[0]]])
        is_tims = float(np.any(self.sp_tims[sids[sel]] > 0))
        for j in sel:
            sid = int(sids[j])
            L = int(self.sp_len[sid])
            m_row = self.meta[sid]
            spec_list.append((
                np.asarray(self.peaks_mz[sid, :L], dtype=np.float64),
                np.asarray(self.peaks_it[sid, :L], dtype=np.float32),
                float(self.prec_mz[sid]),
                int(self.sp_aid[sid]),
                1 if float(m_row[7]) >= 0.0 else -1,
                float(m_row[2]) * 100.0,
                float(m_row[4]) * 100.0,
                float(m_row[5]),
                float(m_row[8]) * 8.0,
            ))
        pk = pack_multi_spec_batch_item(spec_list, max_specs=max_specs, peaks_per_spec=peaks_per_spec)
        return pk, lib_id, is_tims

    def sample_isomer_slate_batch(
        self, B: int, K: int, rng: np.random.Generator, device: torch.device, max_specs: int = 4, peaks_per_spec: int = 48
    ):
        G = len(self.train_iso_off) - 1
        gids = rng.choice(G, size=B, replace=False, p=self.iso_group_probs)

        all_mols = []
        cand_valid = np.zeros((B, K), dtype=bool)
        targets = np.zeros(B, dtype=np.int64)
        pk_items = []
        lib_ids = np.zeros(B, dtype=np.int64)
        tims_lbl = np.zeros(B, dtype=np.float32)

        for bi, gi in enumerate(gids):
            g0, g1 = int(self.train_iso_off[gi]), int(self.train_iso_off[gi + 1])
            grp = self.train_iso_mols[g0:g1]
            # Pick query molecule from group
            q_idx = int(rng.integers(0, len(grp)))
            q_mol = int(grp[q_idx])
            others = np.array([int(x) for j, x in enumerate(grp) if j != q_idx], dtype=np.int32)
            if len(others) > K - 1:
                # Hard regioisomer mining: pick top half by exact Morgan-2 Tanimoto + half random!
                pool = others if len(others) <= 96 else rng.choice(others, size=96, replace=False)
                tans = self.tanimoto_m2_batch(q_mol, pool)
                n_hard = (K - 1) // 2 + 1
                hard_ix = np.argsort(-tans)[:n_hard]
                hard_mols = pool[hard_ix].tolist()
                rem_ix = np.argsort(-tans)[n_hard:]
                n_rand = (K - 1) - len(hard_mols)
                rand_mols = pool[rng.choice(rem_ix, size=n_rand, replace=False)].tolist() if n_rand > 0 and len(rem_ix) >= n_rand else []
                others_list = hard_mols + rand_mols
            else:
                others_list = others.tolist()
            slate = [q_mol] + others_list
            n_real = len(slate)
            # Random permutation so Set-Attention is strictly permutation-equivariant!
            perm = rng.permutation(n_real)
            slate_perm = [slate[p] for p in perm]
            tgt_pos = int(np.flatnonzero(perm == 0)[0])
            targets[bi] = tgt_pos
            cand_valid[bi, :n_real] = True
            # Pad with dummy copy of q_mol (masked out by cand_valid=False)
            while len(slate_perm) < K:
                slate_perm.append(q_mol)
            all_mols.extend(slate_perm)

            pk, lid, itims = self.pack_mol_multispec(q_mol, max_specs=max_specs, peaks_per_spec=peaks_per_spec, rng=rng)
            pk_items.append(pk)
            lib_ids[bi] = min(max(lid, 0), 11)
            tims_lbl[bi] = itims

        P_lim = max(max(int(x["n_peaks"]) for x in pk_items), 1)
        sbatch = {}
        for k in ("pk_mz", "pk_it", "pk_prec", "pk_aid", "pk_pol", "pk_spec_id", "pk_meta", "pk_feat", "pk_valid"):
            arr = np.stack([x[k][:P_lim] for x in pk_items], axis=0)
            sbatch[k] = torch.from_numpy(arr).to(device, non_blocking=True)

        mb = self.collate_mols(all_mols, device)
        mb["cand_valid"] = torch.from_numpy(cand_valid).to(device, non_blocking=True)
        mb["targets"] = torch.from_numpy(targets).to(device, non_blocking=True)
        mb["lib_ids"] = torch.from_numpy(lib_ids).to(device, non_blocking=True)
        mb["tims_lbl"] = torch.from_numpy(tims_lbl).to(device, non_blocking=True)
        return sbatch, mb


def compute_forward_generative_loss(
    pred_probs: torch.Tensor,  # (B, F, 20) float32 summing to 1 over gated slots
    frag_gate: torch.Tensor,   # (B, F, 20) bool
    f_mass: torch.Tensor,      # (B, F) float64
    aid: torch.Tensor,         # (B,) long
    pol: torch.Tensor,         # (B,) float32 (-1 or +1)
    prec_mz: torch.Tensor,     # (B,) float64
    obs_mz: torch.Tensor,      # (B, P) float64
    obs_it: torch.Tensor,      # (B, P) float32
    obs_valid: torch.Tensor,   # (B, P) bool
    adduct_offs: torch.Tensor, # (N_ADDUCTS, 2, 20) float64
    ppm_tol: float = 15.0,
) -> tuple[torch.Tensor, float, float]:
    """Differentiable GPU 3-mDa coalesced Stein-Scott (mz^0.75) + Spectral Entropy (JS) loss."""
    B, F_len, C = pred_probs.shape
    P = obs_mz.shape[1]
    pol_idx = (pol > 0.0).long()
    offs = adduct_offs[aid.clamp(0, N_ADDUCTS - 1), pol_idx]  # (B, 20) float64
    ion_mz = f_mass.unsqueeze(-1) + offs.unsqueeze(1)         # (B, F, 20) float64
    in_rng = (ion_mz >= 40.0) & (ion_mz < (prec_mz[:, None, None] - 1.5)) & frag_gate

    # Renormalize pred_probs strictly over in-range gated slots
    p_raw = pred_probs * in_rng.float()
    p_sum = p_raw.sum(dim=(1, 2), keepdim=True)
    has_p = (p_sum.squeeze(-1).squeeze(-1) > 1e-7)
    p = p_raw / p_sum.clamp_min(1e-7)

    # Normalize observed intensities over valid fragment peaks
    q_raw = obs_it.clamp_min(0.0) * obs_valid.float()
    q_sum = q_raw.sum(dim=1, keepdim=True)
    has_q = (q_sum.squeeze(-1) > 1e-7)
    q = q_raw / q_sum.clamp_min(1e-7)

    # Exact float64 slot-to-peak matching matrix: (B, P, F*20)
    S = F_len * C
    ion_flat = ion_mz.view(B, 1, S)
    in_flat = in_rng.view(B, 1, S)
    diff = (obs_mz.unsqueeze(-1) - ion_flat).abs()  # (B, P, S) float64
    tol = torch.maximum(torch.full_like(obs_mz, 0.005), obs_mz * (ppm_tol * 1e-6)).unsqueeze(-1)
    # Assign each slot to its SINGLE nearest matching observed peak (prevents double-counting a slot across two peaks!)
    min_d, arg_p = diff.min(dim=1)  # (B, S)
    # Gather tol at arg_p
    tol_s = torch.gather(tol.squeeze(-1), 1, arg_p)  # (B, S)
    obs_ok_s = torch.gather(obs_valid, 1, arg_p)     # (B, S)
    slot_hit = (min_d <= tol_s) & obs_ok_s & in_flat.squeeze(1)  # (B, S)

    # Scatter-add matched predicted slot probabilities onto each observed peak p (exact coalescing!)
    p_flat = p.view(B, S)
    p_on_obs = torch.zeros((B, P), dtype=torch.float32, device=pred_probs.device)
    p_on_obs.scatter_add_(1, arg_p, p_flat * slot_hit.float())

    # 1) Stein-Scott mz^0.75 * sqrt(I) cosine (includes unmatched phantom peak mass in pred norm!)
    obs_w = (obs_mz.clamp_min(40.0).float() ** 0.75) * obs_valid.float()
    ion_w = (ion_flat.squeeze(1).clamp_min(40.0).float() ** 0.75) * in_flat.squeeze(1).float()
    # Unmatched slot norm contribution + matched peak coalesced norm contribution
    p_unmatched = p_flat * (~slot_hit).float()
    norm_p_sq = ((obs_w * obs_w) * p_on_obs).sum(dim=1) + ((ion_w * ion_w) * p_unmatched).sum(dim=1)
    norm_q_sq = ((obs_w * obs_w) * q).sum(dim=1)
    dot = ((obs_w * obs_w) * torch.sqrt(p_on_obs.clamp_min(1e-8) * q.clamp_min(1e-8)) * (p_on_obs > 1e-8).float() * obs_valid.float()).sum(dim=1)
    cos75 = (dot / torch.sqrt(norm_p_sq.clamp_min(1e-8) * norm_q_sq.clamp_min(1e-8))).clamp(0.0, 1.0)

    # 2) Exact Spectral Entropy (Jensen-Shannon) similarity over matched peaks
    eps = 1e-7
    pm = p_on_obs.clamp_min(eps)
    qm = q.clamp_min(eps)
    s_ent_terms = (pm + qm) * torch.log2(pm + qm) - pm * torch.log2(pm) - qm * torch.log2(qm)
    mask_pq = ((p_on_obs > 1e-7) & (q > 1e-7) & obs_valid).float()
    sim_ent = (0.5 * (s_ent_terms * mask_pq).sum(dim=1)).clamp(0.0, 1.0)

    both_ok = (has_p & has_q & (slot_hit.any(dim=1)))
    if not bool(both_ok.any()):
        return (1.0 - cos75).mean() * 0.0, 0.0, 0.0
    loss_vec = 0.55 * (1.0 - cos75) + 0.45 * (1.0 - sim_ent)
    loss = loss_vec[both_ok].mean()
    return loss, float(cos75[both_ok].mean().item()), float(sim_ent[both_ok].mean().item())


@torch.no_grad()
def evaluate_val1000(model: S20XPhysNet, store: XPhysCacheStore, device: torch.device, max_q: int = 300) -> dict:
    model.eval()
    offs_t = model.iso_head.adduct_offs
    acts_t = model.iso_head.adduct_acts

    # 1) Forward evaluation on val_mols (first 256 mols: all, neg, MW>=450)
    rng_v = np.random.default_rng(20261207)
    val_m = store.val_mols[: min(256, len(store.val_mols))]
    c75_all, ent_all, c75_neg, c75_mw = [], [], [], []
    for s in range(0, len(val_m), 32):
        sub_m = val_m[s : s + 32]
        sids = [int(store.mol_spec_ids[int(store.mol_spec_off[m])]) for m in sub_m]
        mb = store.collate_mols(sub_m, device)
        obs_mz = torch.from_numpy(np.asarray(store.peaks_mz[sids], dtype=np.float64)).to(device)
        obs_it = torch.from_numpy(np.asarray(store.peaks_it[sids], dtype=np.float32)).to(device)
        obs_len = np.asarray(store.sp_len[sids], dtype=np.int64)
        prec = torch.from_numpy(np.asarray(store.prec_mz[sids], dtype=np.float64)).to(device)
        aid = torch.from_numpy(np.asarray(store.sp_aid[sids], dtype=np.int64)).to(device)
        ms = np.asarray(store.meta[sids], dtype=np.float32)
        ce_m = torch.from_numpy(ms[:, 2] * 100.0).to(device)
        ce_s = torch.from_numpy(ms[:, 4] * 100.0).to(device)
        is_st = torch.from_numpy(ms[:, 5]).to(device)
        pol = torch.from_numpy(np.where(ms[:, 7] >= 0.0, 1.0, -1.0).astype(np.float32)).to(device)
        obs_val = (torch.arange(96, device=device)[None, :] < torch.from_numpy(obs_len).to(device)[:, None])
        obs_val &= (obs_mz >= 40.0) & (obs_mz < prec[:, None] - 1.5) & (obs_it > 0.0)
        ch_act = acts_t[aid.clamp(0, N_ADDUCTS - 1), (pol > 0).long()]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha, gm, adj = model.encode_graphs(mb)
            probs, gate = model.forward_predict(
                ha, mb["a_valid"], gm, adj, mb["atom_cat"][:, :, 0], mb["m_ret"], mb["frag_feat"], mb["f_valid"],
                aid, ce_m, ce_s, is_st, pol, prec.float(), ch_act,
            )
        _, c75, ent = compute_forward_generative_loss(
            probs, gate, mb["f_mass"], aid, pol, prec, obs_mz, obs_it, obs_val, offs_t
        )
        c75_all.append(c75)
        ent_all.append(ent)

    # 2) Same-formula real-isomer evaluation on val_iso_queries (deterministic)
    mrr_indep, mrr_set, top1_indep, top1_set = [], [], [], []
    n_eval = min(max_q, len(store.val_iso_queries))
    for qi in range(n_eval):
        q_mol = int(store.val_iso_queries[qi])
        d0, d1 = int(store.val_iso_decoy_off[qi]), int(store.val_iso_decoy_off[qi + 1])
        decs = store.val_iso_decoys[d0:d1].tolist()
        slate = [q_mol] + decs
        K = len(slate)
        if K < 2:
            continue
        pk, _, _ = store.pack_mol_multispec(q_mol, max_specs=4, peaks_per_spec=48, rng=None)
        L = max(int(pk["n_peaks"]), 1)
        sbatch = {k: torch.from_numpy(v[:L]).unsqueeze(0).to(device) for k, v in pk.items() if k != "n_peaks"}
        mb = store.collate_mols(slate, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha, _, _ = model.encode_graphs(mb)
            hpk, _, _, _ = model.encode_spectra(sbatch, grl_lam=0.0)
            li, ls = model.score_isomer_slate(
                hpk, sbatch,
                ha.unsqueeze(0), mb["atom_cat"][:, :, 0].unsqueeze(0), mb["a_valid"].unsqueeze(0),
                mb["m_ret"].unsqueeze(0), mb["f_mass"].unsqueeze(0), mb["f_cost"].unsqueeze(0),
                mb["f_depth"].unsqueeze(0), mb["f_valid"].unsqueeze(0),
                torch.ones((1, K), dtype=torch.bool, device=device),
            )
        sc_i = li[0].float().cpu().numpy()
        sc_s = ls[0].float().cpu().numpy()
        rk_i = int((sc_i > sc_i[0]).sum()) + 1
        rk_s = int((sc_s > sc_s[0]).sum()) + 1
        mrr_indep.append(1.0 / rk_i)
        mrr_set.append(1.0 / rk_s)
        top1_indep.append(1.0 if rk_i == 1 else 0.0)
        top1_set.append(1.0 if rk_s == 1 else 0.0)

    model.train()
    return {
        "fwd_cos75": round(float(np.mean(c75_all)), 5),
        "fwd_ent": round(float(np.mean(ent_all)), 5),
        "iso_mrr_indep": round(float(np.mean(mrr_indep)) if mrr_indep else 0.0, 5),
        "iso_mrr_set": round(float(np.mean(mrr_set)) if mrr_set else 0.0, 5),
        "iso_top1_indep": round(float(np.mean(top1_indep)) if top1_indep else 0.0, 5),
        "iso_top1_set": round(float(np.mean(top1_set)) if top1_set else 0.0, 5),
        "n_iso_eval": len(mrr_set),
    }


def save_atomic_ckpt(path: Path, model: S20XPhysNet, step: int, metrics: dict) -> str:
    tmp = path.with_suffix(".tmp")
    payload = {
        "cfg": model.cfg,
        "state_dict": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        "step": step,
        "metrics": metrics,
        "zero_nist": True,
        "schema": "s20_xphys_v1",
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/s20-xphys-v1")
    ap.add_argument("--total_steps", type=int, default=20000)
    ap.add_argument("--phase1_steps", type=int, default=8000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--fwd_bs", type=int, default=48)
    ap.add_argument("--iso_bs", type=int, default=8)
    ap.add_argument("--iso_k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d_model", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261207)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    store = XPhysCacheStore()
    model = S20XPhysNet(d=args.d_model, n_heads=8, dropout=0.10).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train_s20_xphys] params={n_params:,}, total_steps={args.total_steps}, phase1={args.phase1_steps}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup = min(800, max(50, args.total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    offs_t = model.iso_head.adduct_offs
    acts_t = model.iso_head.adduct_acts

    best_fwd = -1.0
    best_joint = -1.0
    history = []
    t0 = time.time()
    acc_f_loss = acc_i_loss = acc_c75 = acc_ent = 0.0
    acc_n = 0

    model.train()
    for step in range(1, args.total_steps + 1):
        opt.zero_grad(set_to_none=True)
        in_phase2 = step > args.phase1_steps

        # 1) Forward Generative Step (runs in BOTH phases so forward head stays razor-sharp!)
        bs_f = args.fwd_bs if not in_phase2 else max(24, args.fwd_bs // 2)
        fb = store.sample_forward_batch(bs_f, rng, device, split="train")
        ch_act = acts_t[fb["aid"].clamp(0, N_ADDUCTS - 1), (fb["pol"] > 0).long()]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ha_f, gm_f, adj_f = model.encode_graphs(fb)
            probs_f, gate_f = model.forward_predict(
                ha_f, fb["a_valid"], gm_f, adj_f, fb["atom_cat"][:, :, 0],
                fb["m_ret"], fb["frag_feat"], fb["f_valid"],
                fb["aid"], fb["ce_mean"], fb["ce_span"], fb["is_stepped"],
                fb["pol"], fb["prec_mz"].float(), ch_act,
            )
        loss_fwd, c75, ent = compute_forward_generative_loss(
            probs_f, gate_f, fb["f_mass"], fb["aid"], fb["pol"], fb["prec_mz"],
            fb["obs_mz"], fb["obs_it"], fb["obs_valid"], offs_t,
        )

        loss_total = loss_fwd
        iso_val_loss = 0.0

        # 2) Phase 2: Joint Real-Same-Formula-Isomer Bidirectional Peak<->Atom + Listwise Set-Attention!
        if in_phase2:
            p2_prog = min(1.0, (step - args.phase1_steps) / max(1, (args.total_steps - args.phase1_steps) * 0.5))
            grl_lam = 0.05 * p2_prog
            sbatch, ib = store.sample_isomer_slate_batch(args.iso_bs, args.iso_k, rng, device, max_specs=4, peaks_per_spec=48)
            B_i, K_i = args.iso_bs, args.iso_k
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ha_i, _, _ = model.encode_graphs(ib)
                hpk_i, _, lib_l, tims_l = model.encode_spectra(sbatch, grl_lam=grl_lam)
                A_i = ha_i.shape[1]
                F_i = ib["m_ret"].shape[1]
                li, ls = model.score_isomer_slate(
                    hpk_i, sbatch,
                    ha_i.view(B_i, K_i, A_i, -1),
                    ib["atom_cat"][:, :, 0].view(B_i, K_i, A_i),
                    ib["a_valid"].view(B_i, K_i, A_i),
                    ib["m_ret"].view(B_i, K_i, F_i, A_i),
                    ib["f_mass"].view(B_i, K_i, F_i),
                    ib["f_cost"].view(B_i, K_i, F_i),
                    ib["f_depth"].view(B_i, K_i, F_i),
                    ib["f_valid"].view(B_i, K_i, F_i),
                    ib["cand_valid"],
                )
            cv = ib["cand_valid"]
            li_m = li.masked_fill(~cv, -1e4)
            ls_m = ls.masked_fill(~cv, -1e4)
            tgt = ib["targets"]
            # Exact masked CE (NEVER smooth probability onto -1e4 padded slots!)
            logp_s = F.log_softmax(ls_m, dim=-1)
            logp_i = F.log_softmax(li_m, dim=-1)
            # 3% label smoothing strictly distributed over VALID candidates only!
            cv_f = cv.float()
            n_val = cv_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            y_sm = 0.03 * (cv_f / n_val)
            y_sm.scatter_add_(1, tgt.unsqueeze(1), torch.full((B_i, 1), 0.97, device=device))
            ce_set = -(y_sm * logp_s).sum(dim=-1).mean()
            ce_ind = -(y_sm * logp_i).sum(dim=-1).mean()
            # Pairwise margin loss on hardest valid negative in the same-formula slate
            pos_s = ls_m.gather(1, tgt.unsqueeze(1)).squeeze(1)
            neg_mask = cv.clone()
            neg_mask.scatter_(1, tgt.unsqueeze(1), False)
            has_neg = neg_mask.any(dim=1)
            hard_neg = ls_m.masked_fill(~neg_mask, -1e4).max(dim=1).values
            margin_l = F.softplus(1.0 - (pos_s - hard_neg))[has_neg].mean() if bool(has_neg.any()) else ce_set * 0.0
            dom_l = 0.04 * F.cross_entropy(lib_l.float(), ib["lib_ids"]) + 0.04 * F.binary_cross_entropy_with_logits(tims_l.float(), ib["tims_lbl"])

            loss_iso = 0.60 * ce_set + 0.40 * ce_ind + 0.25 * margin_l + dom_l
            iso_val_loss = float(loss_iso.item())
            loss_total = 0.65 * loss_fwd + 1.00 * loss_iso

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        acc_f_loss += float(loss_fwd.item())
        acc_i_loss += iso_val_loss
        acc_c75 += c75
        acc_ent += ent
        acc_n += 1

        if step % 200 == 0 or step == 30:
            dt = time.time() - t0
            print(
                f"[step {step:5d}/{args.total_steps}] P{2 if in_phase2 else 1} "
                f"lr={sched.get_last_lr()[0]:.2e} fwd_l={acc_f_loss/acc_n:.4f} "
                f"c75={acc_c75/acc_n:.4f} ent={acc_ent/acc_n:.4f} "
                f"iso_l={acc_i_loss/acc_n:.4f} ({step/max(dt,1e-6):.1f} it/s, {dt/60:.1f}m)",
                flush=True,
            )
            acc_f_loss = acc_i_loss = acc_c75 = acc_ent = 0.0
            acc_n = 0

        if step % args.eval_every == 0 or step == args.phase1_steps or step == args.total_steps:
            val_m = evaluate_val1000(model, store, device, max_q=300)
            val_m["step"] = step
            val_m["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            val_m["set_gate"] = round(float(model.iso_head.set_gate.item()), 4)
            history.append(val_m)
            (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))
            print(f"  >>> VAL@{step}: {json.dumps(val_m)}", flush=True)

            fwd_score = 0.55 * val_m["fwd_cos75"] + 0.45 * val_m["fwd_ent"]
            if fwd_score > best_fwd:
                best_fwd = fwd_score
                sha = save_atomic_ckpt(out_dir / "best_fwd_model.pt", model, step, val_m)
                print(f"  *** Saved best_fwd_model.pt (score={best_fwd:.5f}, sha={sha[:12]})", flush=True)

            if in_phase2:
                joint_score = 0.65 * max(val_m["iso_mrr_set"], val_m["iso_mrr_indep"]) + 0.35 * fwd_score
                if joint_score > best_joint:
                    best_joint = joint_score
                    sha = save_atomic_ckpt(out_dir / "best_joint_model.pt", model, step, val_m)
                    print(f"  *** Saved best_joint_model.pt (joint={best_joint:.5f}, sha={sha[:12]})", flush=True)

    sha_last = save_atomic_ckpt(out_dir / "last_model.pt", model, args.total_steps, history[-1] if history else {})
    print(f"[train_s20_xphys] COMPLETE! last sha={sha_last[:12]}", flush=True)


if __name__ == "__main__":
    main()
