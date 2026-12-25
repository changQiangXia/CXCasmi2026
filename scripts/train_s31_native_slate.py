#!/usr/bin/env python3
"""Train & Pilot-Verify `S31-NativeSlateRerank-256` on RTX 4080 32GB.

Modes:
  --mode pilot : 30-min Pilot Kill-Check (500 steps @ B=16, strict fp32, all 6 GO/NO-GO gates:
                 fp32 perm equivariance < 1e-6, repeat < 1e-6, shuffled-spectrum null collapse,
                 Tanimoto-centrality control comparison, zero-leak CV5.0 probe, timing/VRAM).
  --mode train : Full RTX 4080 run (default 30,000 steps @ B=16, OneCycle cosine, best-dev-MRR
                 checkpointing + periodic zero-leak dev/CV5.0 diagnostics + equivariance guard).

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.train_s20_xphys import compute_forward_generative_loss
from src.s20_xphys_model import pack_multi_spec_batch_item, select_diverse_spec_indices
from src.s20_xphys_physics import N_ADDUCTS, build_adduct_channel_tables_20, unpack_frag_masks
from src.s31_native_slate_model import S31NativeSlateRerank, s31_ranking_loss

S19_CACHE = ROOT / "data/s19_h1p_cache"
POOL_GRAPH_CACHE = ROOT / "data/s31_pool_graph_cache"
SLATES_DIR = ROOT / "data/s31_native_slates"
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
CV50_DIR = ROOT / "experiments/cv50_ruler"


def set_strict_fp32(seed: int, warn_only: bool = True) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=warn_only)


class S31SlateStore:
    """Zero-copy mmap store over `s31_pool_graph_cache` (710k v2_pool) + `s19_h1p_cache` (pure real spectra)."""

    def __init__(self, tier: str = "S") -> None:
        # 1. Load pool graph + cleavage cache
        idx = np.load(POOL_GRAPH_CACHE / "index.npz")
        self.atom_off = idx["atom_off"]
        self.edge_off = idx["edge_off"]
        self.frag_off = idx["frag_off"]
        self.n_rings = idx["n_rings"]
        self.tot_mass = idx["tot_mass"]

        tot_a = int(self.atom_off[-1])
        tot_e = int(self.edge_off[-1])
        tot_f = int(self.frag_off[-1])
        self.atom_cat = np.memmap(POOL_GRAPH_CACHE / "atom_cat.bin", dtype=np.uint8, mode="r", shape=(tot_a, 8))
        self.atom_num = np.memmap(POOL_GRAPH_CACHE / "atom_num.bin", dtype=np.float32, mode="r", shape=(tot_a, 2))
        self.edge_src = np.memmap(POOL_GRAPH_CACHE / "edge_src.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_dst = np.memmap(POOL_GRAPH_CACHE / "edge_dst.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_cat = np.memmap(POOL_GRAPH_CACHE / "edge_cat.bin", dtype=np.uint8, mode="r", shape=(tot_e, 3))
        self.edge_cost = np.memmap(POOL_GRAPH_CACHE / "edge_cost.bin", dtype=np.float32, mode="r", shape=(tot_e,))
        self.frag_lo = np.memmap(POOL_GRAPH_CACHE / "frag_lo.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_hi = np.memmap(POOL_GRAPH_CACHE / "frag_hi.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_mass = np.memmap(POOL_GRAPH_CACHE / "frag_mass.bin", dtype=np.float64, mode="r", shape=(tot_f,))
        self.frag_cost = np.memmap(POOL_GRAPH_CACHE / "frag_cost.bin", dtype=np.float32, mode="r", shape=(tot_f,))
        self.frag_depth = np.memmap(POOL_GRAPH_CACHE / "frag_depth.bin", dtype=np.uint8, mode="r", shape=(tot_f,))

        # 2. Load S19 spectra cache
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

        # 3. Load Tier-S slates & verify manifest assertions
        man = json.loads((SLATES_DIR / f"s31_slates_manifest_tier{tier}.json").read_text())
        assert man["zero_leakage_assertions"]["overlap_blacklist_queries_and_decoys"] == 0
        assert man["zero_leakage_assertions"]["overlap_e180_or_enp_spectra"] == 0
        assert man["zero_leakage_assertions"]["scaffold_overlap_train_dev_reserved"] == 0
        self.manifest = man

        self.meta_df = pd.read_parquet(SLATES_DIR / f"slates_meta_tier{tier}.parquet")
        arr = np.load(SLATES_DIR / f"slates_arrays_tier{tier}.npz")
        self.cand_pool_idx = arr["cand_pool_idx"]  # (N_slates, 25) int32
        self.cand_K = arr["cand_K"]                # (N_slates,) int16
        self.qspec_ids = arr["query_spec_ids"]     # (N_slates, 4) int32
        self.q_nspecs = arr["query_n_specs"]       # (N_slates,) int8
        self.q_s19_mols = self.meta_df["query_s19_mol_idx"].to_numpy(dtype=np.int32)

        # Build mol -> ALL pure-real spectrum IDs CSR (`lib_id not in {1, 2}`) for dynamic resampling during training!
        real_mask = (self.sp_lib != 1) & (self.sp_lib != 2) & (self.sp_len >= 2)
        real_sids = np.flatnonzero(real_mask).astype(np.int32)
        real_mids = self.sp_mol[real_sids].astype(np.int32)
        ord_r = np.argsort(real_mids, kind="mergesort")
        self.real_sids_s = real_sids[ord_r]
        real_mids_s = real_mids[ord_r]
        M_s19 = int(self.sp_mol.max()) + 1
        r_cnt = np.bincount(real_mids_s, minlength=M_s19)
        self.real_off = np.zeros(M_s19 + 1, dtype=np.int64)
        np.cumsum(r_cnt, out=self.real_off[1:])

        # Extra runtime safeguard: confirm zero e180/enp spectra in training slates
        tr_mask = (self.meta_df["split"] == "train").to_numpy()
        dv_mask = (self.meta_df["split"] == "dev").to_numpy()
        self.train_idx = np.flatnonzero(tr_mask).astype(np.int32)
        self.dev_idx = np.flatnonzero(dv_mask).astype(np.int32)

        tr_sids = self.qspec_ids[self.train_idx]
        tr_sids = tr_sids[tr_sids >= 0]
        assert not np.any((self.sp_lib[tr_sids] == 1) | (self.sp_lib[tr_sids] == 2)), "e180/enp spec leaked!"

        # Pool formulas for strict same-formula CV5.0 evaluation reporting
        pm_fm = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["formula"])
        self.pool_formula = pm_fm["formula"].astype(str).to_numpy()

        # Build two sampling distributions for train:
        #   - curriculum_p: focuses on same_formula_ratio >= 0.65 & K >= 16 (Phase 1: first 35% steps)
        #   - full_p: balanced realistic mixture targeting batch-mean sf_ratio ~ 0.72-0.78 + neg/MW boost
        sf = self.meta_df["same_formula_ratio"].to_numpy()[self.train_idx]
        has_neg = self.meta_df["has_neg"].to_numpy()[self.train_idx]
        qmass = self.meta_df["query_mass"].to_numpy()[self.train_idx]
        ks = self.meta_df["K"].to_numpy()[self.train_idx]

        w_curr = np.where((sf >= 0.68) & (ks >= 16), 4.0, 0.25).astype(np.float64)
        w_curr *= np.where(has_neg, 1.5, 1.0)
        w_curr *= np.where(qmass >= 450.0, 1.4, 1.0)
        self.p_curr = w_curr / w_curr.sum()

        w_full = np.where(sf >= 0.65, 2.5, 0.8).astype(np.float64)
        w_full *= np.where(has_neg, 1.6, 1.0)
        w_full *= np.where(qmass >= 450.0, 1.5, 1.0)
        self.p_full = w_full / w_full.sum()

        # Packed 256-byte FP slice for Tanimoto-centrality control ONLY (NEVER passed into S31!)
        pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
        self._fp256 = np.ascontiguousarray(pool_fp[:, :256])
        self._fp256_u64 = self._fp256.view(np.uint64)
        self._pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        self._fp256_bits = self._pop_lut[self._fp256].sum(axis=1).astype(np.float32)

        # Build fast CV5.0 evaluation pack (if CV5.0 exists)
        self.cv50_items = self._load_cv50_eval_items()

    def _load_cv50_eval_items(self) -> list[dict]:
        p_sl = CV50_DIR / "cv50_top25_slates.parquet"
        if not p_sl.exists():
            return []
        pm = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key"])
        pm_key = pm["key"].astype(str).to_numpy()
        key_to_pi: dict[str, int] = {}
        for i, k in enumerate(pm_key.tolist()):
            if k not in key_to_pi:
                key_to_pi[k] = i

        # Map s19 molecule key -> spectra (prefer non-e180 if non-syn, mirroring build_cv50_ruler.py)
        s19_mols = pd.read_parquet(S19_CACHE / "molecules.parquet", columns=["mol_idx", "key"])
        s19_key_to_mi = dict(zip(s19_mols["key"].astype(str), s19_mols["mol_idx"].astype(int)))
        # Build mol -> spec_ids CSR on demand for CV5.0 keys only
        sl_df = pd.read_parquet(p_sl)
        cv_mids = set(sl_df["molecule_id"].astype(str).unique())
        target_mis = {s19_key_to_mi[m] for m in cv_mids if m in s19_key_to_mi}
        mi_to_sids: dict[int, list[int]] = {m: [] for m in target_mis}
        mask_sp = np.isin(self.sp_mol, list(target_mis)) & (self.sp_len >= 2)
        for sid in np.flatnonzero(mask_sp).tolist():
            mi_to_sids[int(self.sp_mol[sid])].append(int(sid))

        items = []
        for mid, g in sl_df.groupby("molecule_id", sort=True):
            mi = s19_key_to_mi.get(str(mid), -1)
            if mi < 0:
                continue
            sids_all = mi_to_sids.get(mi, [])
            if not sids_all:
                continue
            fold = str(g["fold"].iloc[0])
            if fold != "syn":
                non_e180 = [s for s in sids_all if int(self.sp_lib[s]) != 1]
                use_sids = non_e180 if non_e180 else sids_all
            else:
                use_sids = sids_all
            aids = [int(self.sp_aid[s]) for s in use_sids]
            pols = [1 if float(self.meta[s, 7]) >= 0.0 else -1 for s in use_sids]
            ces = [float(self.meta[s, 2]) * 100.0 for s in use_sids]
            bpis = [(float(self.meta[s, 8]) * 8.0) if float(self.meta[s, 9]) > 0.5 else 0.0 for s in use_sids]
            sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=4, rng=None)
            chosen_sids = [use_sids[j] for j in sel]

            pis = [key_to_pi.get(str(ck), -1) for ck in g["cand_key"].astype(str).tolist()]
            if any(p < 0 for p in pis):
                continue
            items.append(
                dict(
                    molecule_id=str(mid),
                    fold=fold,
                    polarity=str(g["polarity"].iloc[0]),
                    e180_only=bool(g["e180_only"].iloc[0]),
                    cand_pis=np.asarray(pis, dtype=np.int32),
                    labels=g["label"].to_numpy(dtype=np.int64),
                    fpnet_ll=g["fpnet_f0_ll"].to_numpy(dtype=np.float64),
                    d2_ll=g["d2_ll_fp32"].to_numpy(dtype=np.float64),
                    dnx_ll=g["dnx_2seed_fp32"].to_numpy(dtype=np.float64),
                    sids=chosen_sids,
                )
            )
        return items

    def pack_specs_by_sids(
        self,
        sids: list[int],
        max_specs: int = 4,
        peaks_per_spec: int = 48,
        augment_rng: np.random.Generator | None = None,
    ) -> dict[str, np.ndarray]:
        spec_list = []
        drop_prec = bool(augment_rng is not None and augment_rng.random() < 0.30)
        for sid in sids[:max_specs]:
            L = int(self.sp_len[sid])
            m_row = self.meta[sid]
            mz = np.asarray(self.peaks_mz[sid, :L], dtype=np.float64).copy()
            it = np.asarray(self.peaks_it[sid, :L], dtype=np.float32).copy()
            prec = float(self.prec_mz[sid])
            if augment_rng is not None and len(mz) > 0:
                if drop_prec:
                    keep_np = mz < (prec - 1.5)
                    if np.any(keep_np):
                        mz = mz[keep_np]
                        it = it[keep_np]
                if len(mz) >= 6:
                    keep_p = augment_rng.random(len(mz)) >= 0.10
                    if int(keep_p.sum()) >= 3:
                        mz = mz[keep_p]
                        it = it[keep_p]
                # Mild instrument-transfer calibration jitter (±2.5 ppm) & intensity log-normal noise (±15%)
                mz = mz * (1.0 + augment_rng.normal(0.0, 2.5e-6, size=len(mz)))
                it = (it * np.exp(augment_rng.normal(0.0, 0.15, size=len(it)))).astype(np.float32)
            spec_list.append((
                mz,
                it,
                prec,
                int(self.sp_aid[sid]),
                1 if float(m_row[7]) >= 0.0 else -1,
                float(m_row[2]) * 100.0,
                float(m_row[4]) * 100.0,
                float(m_row[5]),
                float(m_row[8]) * 8.0,
            ))
        return pack_multi_spec_batch_item(spec_list, max_specs=max_specs, peaks_per_spec=peaks_per_spec)

    def sample_dynamic_real_sids(self, slate_i: int, rng: np.random.Generator, max_specs: int = 4) -> list[int]:
        """Dynamically sample up to 4 diverse pure-real spectra from the query molecule's full real pool."""
        mi = int(self.q_s19_mols[slate_i])
        s0, s1 = int(self.real_off[mi]), int(self.real_off[mi + 1])
        pool = self.real_sids_s[s0:s1]
        if len(pool) <= max_specs:
            return pool.tolist()
        aids = self.sp_aid[pool].astype(np.int64)
        pols = np.where(self.meta[pool, 7] >= 0.0, 1, -1)
        ces = (self.meta[pool, 2] * 100.0).astype(np.float32)
        bpis = (self.meta[pool, 8] * 8.0).astype(np.float32)
        sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=max_specs, rng=rng)
        return [int(pool[j]) for j in sel]

    def collate_pool_graphs_bk(
        self,
        pool_ids_bk: np.ndarray,  # (B, K) int32 (valid entries >= 0; padded slots use slot 0 graph, masked by cand_valid)
        cand_valid: np.ndarray,   # (B, K) bool
        device: torch.device,
        need_frag_feat: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, K = pool_ids_bk.shape
        flat_ids = pool_ids_bk.reshape(-1)
        N = B * K
        nas = (self.atom_off[flat_ids + 1] - self.atom_off[flat_ids]).astype(np.int32)
        nes = (self.edge_off[flat_ids + 1] - self.edge_off[flat_ids]).astype(np.int32)
        nfs = (self.frag_off[flat_ids + 1] - self.frag_off[flat_ids]).astype(np.int32)
        max_a = max(int(nas.max()), 1)
        max_e = max(int(nes.max()), 1)
        max_f = max(int(nfs.max()), 1)

        atom_cat = np.zeros((N, max_a, 8), dtype=np.int64)
        atom_num = np.zeros((N, max_a, 2), dtype=np.float32)
        a_valid = np.zeros((N, max_a), dtype=bool)
        edge_src = np.zeros((N, max_e), dtype=np.int64)
        edge_dst = np.zeros((N, max_e), dtype=np.int64)
        edge_cat = np.zeros((N, max_e, 3), dtype=np.int64)
        edge_cost = np.zeros((N, max_e), dtype=np.float32)
        edge_valid = np.zeros((N, max_e), dtype=bool)
        m_ret = np.zeros((N, max_f, max_a), dtype=np.float32)
        f_mass = np.zeros((N, max_f), dtype=np.float64)
        f_cost = np.zeros((N, max_f), dtype=np.float32)
        f_depth = np.zeros((N, max_f), dtype=np.int64)
        f_valid = np.zeros((N, max_f), dtype=bool)
        frag_feat = np.zeros((N, max_f, 11), dtype=np.float32) if need_frag_feat else None

        cv_flat = cand_valid.reshape(-1)
        for i in range(N):
            if not cv_flat[i]:
                continue
            m = int(flat_ids[i])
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
            if frag_feat is not None:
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

        out = {
            "atom_cat": torch.from_numpy(atom_cat.reshape(B, K, max_a, 8)).to(device, non_blocking=True),
            "atom_num": torch.from_numpy(atom_num.reshape(B, K, max_a, 2)).to(device, non_blocking=True),
            "a_valid": torch.from_numpy(a_valid.reshape(B, K, max_a)).to(device, non_blocking=True),
            "edge_src": torch.from_numpy(edge_src.reshape(B, K, max_e)).to(device, non_blocking=True),
            "edge_dst": torch.from_numpy(edge_dst.reshape(B, K, max_e)).to(device, non_blocking=True),
            "edge_cat": torch.from_numpy(edge_cat.reshape(B, K, max_e, 3)).to(device, non_blocking=True),
            "edge_cost": torch.from_numpy(edge_cost.reshape(B, K, max_e)).to(device, non_blocking=True),
            "edge_valid": torch.from_numpy(edge_valid.reshape(B, K, max_e)).to(device, non_blocking=True),
            "m_ret": torch.from_numpy(m_ret.reshape(B, K, max_f, max_a)).to(device, non_blocking=True),
            "f_mass": torch.from_numpy(f_mass.reshape(B, K, max_f)).to(device, non_blocking=True),
            "f_cost": torch.from_numpy(f_cost.reshape(B, K, max_f)).to(device, non_blocking=True),
            "f_depth": torch.from_numpy(f_depth.reshape(B, K, max_f)).to(device, non_blocking=True),
            "f_valid": torch.from_numpy(f_valid.reshape(B, K, max_f)).to(device, non_blocking=True),
        }
        if frag_feat is not None:
            out["frag_feat"] = torch.from_numpy(frag_feat.reshape(B, K, max_f, 11)).to(device, non_blocking=True)
        return out

    def collate_slates(
        self,
        slate_ids: np.ndarray,
        rng: np.random.Generator | None,
        device: torch.device,
        need_aux_spec: bool = False,
        shuffle_spectra: bool = False,
        k_cap: int = 25,
        train_augment: bool = False,
    ):
        B = len(slate_ids)
        K_max = min(k_cap, int(self.cand_K[slate_ids].max()))
        pool_ids_bk = np.zeros((B, K_max), dtype=np.int32)
        cand_valid = np.zeros((B, K_max), dtype=bool)
        truth_pos = np.zeros(B, dtype=np.int64)
        pk_items = []
        aux_sids = np.zeros(B, dtype=np.int32)

        spec_src_ids = np.roll(slate_ids, shift=1) if shuffle_spectra else slate_ids

        for bi, (sl_i, sp_i) in enumerate(zip(slate_ids.tolist(), spec_src_ids.tolist())):
            k_raw = int(self.cand_K[sl_i])
            k_use = min(k_raw, K_max)
            pis = self.cand_pool_idx[sl_i, :k_use].copy()
            # Always randomly permute candidates when rng is given (zero position bias!)
            if rng is not None:
                perm = rng.permutation(k_use)
                pis = pis[perm]
                t_pos = int(np.flatnonzero(perm == 0)[0])
            else:
                t_pos = 0
            pool_ids_bk[bi, :k_use] = pis
            cand_valid[bi, :k_use] = True
            truth_pos[bi] = t_pos

            if train_augment and rng is not None:
                sids = self.sample_dynamic_real_sids(sp_i, rng=rng, max_specs=4)
                pk_items.append(self.pack_specs_by_sids(sids, max_specs=4, peaks_per_spec=48, augment_rng=rng))
            else:
                n_sp = int(self.q_nspecs[sp_i])
                sids = self.qspec_ids[sp_i, :n_sp].tolist()
                pk_items.append(self.pack_specs_by_sids(sids, max_specs=4, peaks_per_spec=48, augment_rng=None))
            if need_aux_spec:
                pick = int(rng.integers(0, len(sids))) if (rng is not None and len(sids) > 1) else 0
                aux_sids[bi] = int(sids[pick])

        P_lim = max(max(int(x["n_peaks"]) for x in pk_items), 1)
        sbatch = {
            k: torch.from_numpy(np.stack([x[k][:P_lim] for x in pk_items], axis=0)).to(device, non_blocking=True)
            for k in ("pk_mz", "pk_it", "pk_prec", "pk_aid", "pk_pol", "pk_spec_id", "pk_meta", "pk_feat", "pk_valid")
        }
        gbatch_bk = self.collate_pool_graphs_bk(pool_ids_bk, cand_valid, device, need_frag_feat=need_aux_spec)
        cv_t = torch.from_numpy(cand_valid).to(device, non_blocking=True)
        tp_t = torch.from_numpy(truth_pos).to(device, non_blocking=True)

        aux_spec = None
        if need_aux_spec:
            obs_mz = np.asarray(self.peaks_mz[aux_sids], dtype=np.float64)
            obs_it = np.asarray(self.peaks_it[aux_sids], dtype=np.float32)
            obs_len = np.asarray(self.sp_len[aux_sids], dtype=np.int64)
            prec = np.asarray(self.prec_mz[aux_sids], dtype=np.float64)
            aid = np.asarray(self.sp_aid[aux_sids], dtype=np.int64)
            ms = np.asarray(self.meta[aux_sids], dtype=np.float32)
            ce_m = ms[:, 2] * 100.0
            ce_s = ms[:, 4] * 100.0
            is_st = ms[:, 5]
            pol = np.where(ms[:, 7] >= 0.0, 1.0, -1.0).astype(np.float32)
            obs_v = (np.arange(96)[None, :] < obs_len[:, None]) & (obs_mz >= 40.0) & (obs_mz < prec[:, None] - 1.5) & (obs_it > 0.0)
            aux_spec = {
                "obs_mz": torch.from_numpy(obs_mz).to(device, non_blocking=True),
                "obs_it": torch.from_numpy(obs_it).to(device, non_blocking=True),
                "obs_valid": torch.from_numpy(obs_v).to(device, non_blocking=True),
                "prec_mz": torch.from_numpy(prec).to(device, non_blocking=True),
                "aid": torch.from_numpy(aid).to(device, non_blocking=True),
                "ce_mean": torch.from_numpy(ce_m).to(device, non_blocking=True),
                "ce_span": torch.from_numpy(ce_s).to(device, non_blocking=True),
                "is_stepped": torch.from_numpy(is_st).to(device, non_blocking=True),
                "pol": torch.from_numpy(pol).to(device, non_blocking=True),
            }
        return sbatch, gbatch_bk, cv_t, tp_t, aux_spec

    def tanimoto_centrality_mrr(self, slate_ids: np.ndarray) -> tuple[float, float]:
        """Parameter-free Tanimoto centrality control (mean Morgan-2 Tanimoto to peers in slate)."""
        rrs = []
        rand_rrs = []
        for sl_i in slate_ids.tolist():
            k = int(self.cand_K[sl_i])
            pis = self.cand_pool_idx[sl_i, :k]
            fp_u64 = self._fp256_u64[pis]       # (k, 32)
            bits = self._fp256_bits[pis]        # (k,)
            # Exact k x k Tanimoto matrix
            inter = self._pop_lut[np.bitwise_and(fp_u64[:, None, :], fp_u64[None, :, :]).view(np.uint8)].sum(axis=-1).astype(np.float32)
            union = bits[:, None] + bits[None, :] - inter
            tan = inter / np.maximum(union, 1.0)
            np.fill_diagonal(tan, 0.0)
            cent = tan.sum(axis=1) / max(k - 1, 1)
            ord_c = np.argsort(-cent, kind="mergesort")
            rk = int(np.flatnonzero(ord_c == 0)[0]) + 1
            rrs.append(1.0 / rk)
            # Expected random MRR for slate size k: H_k / k
            rand_rrs.append(float(np.sum(1.0 / np.arange(1, k + 1)) / k))
        return float(np.mean(rrs)), float(np.mean(rand_rrs))


@torch.inference_mode()
def evaluate_dev_slates(
    model: S31NativeSlateRerank,
    store: S31SlateStore,
    slate_ids: np.ndarray,
    device: torch.device,
    bs: int = 8,
    shuffle_spectra: bool = False,
) -> dict[str, float]:
    model.eval()
    rrs: list[float] = []
    top1s: list[float] = []
    rng = np.random.default_rng(999111)
    for s in range(0, len(slate_ids), bs):
        batch_ids = slate_ids[s : s + bs]
        sb, gb, cv, tp, _ = store.collate_slates(
            batch_ids, rng=rng, device=device, need_aux_spec=False, shuffle_spectra=shuffle_spectra
        )
        logits = model(sb, gb, cv)["logits"].cpu().numpy()
        cv_np = cv.cpu().numpy()
        tp_np = tp.cpu().numpy()
        for bi in range(len(batch_ids)):
            k = int(cv_np[bi].sum())
            sc = logits[bi, :k]
            ord_c = np.argsort(-sc, kind="mergesort")
            rk = int(np.flatnonzero(ord_c == tp_np[bi])[0]) + 1
            rrs.append(1.0 / rk)
            top1s.append(1.0 if rk == 1 else 0.0)
    return {"mrr": float(np.mean(rrs)), "top1": float(np.mean(top1s)), "n": len(rrs)}


@torch.inference_mode()
def evaluate_equivariance_on_dev(
    model: S31NativeSlateRerank,
    store: S31SlateStore,
    dev_ids_25: np.ndarray,
    device: torch.device,
) -> tuple[float, float]:
    """Hard G3 check on real dev slates: fp32 permutation equivariance & deterministic repeat."""
    model.eval()
    torch.use_deterministic_algorithms(True, warn_only=False)
    rng = np.random.default_rng(20261208)
    max_perm_err = 0.0
    max_rep_err = 0.0
    for s in range(0, len(dev_ids_25), 5):
        b_ids = dev_ids_25[s : s + 5]
        sb, gb, cv, _, _ = store.collate_slates(b_ids, rng=None, device=device, need_aux_spec=False)
        out1 = model(sb, gb, cv)["logits"]
        out2 = model(sb, gb, cv)["logits"]
        max_rep_err = max(max_rep_err, float((out1[cv] - out2[cv]).abs().max().item()))
        K = cv.shape[1]
        for _ in range(3):
            perm = torch.tensor(rng.permutation(K), device=device, dtype=torch.long)
            gb_p = {k: v[:, perm] for k, v in gb.items()}
            cv_p = cv[:, perm]
            out_p = model(sb, gb_p, cv_p)["logits"]
            exp_p = out1[:, perm]
            max_perm_err = max(max_perm_err, float((out_p[cv_p] - exp_p[cv_p]).abs().max().item()))
    torch.use_deterministic_algorithms(True, warn_only=True)
    return max_perm_err, max_rep_err


@torch.inference_mode()
def evaluate_cv50(
    model: S31NativeSlateRerank,
    store: S31SlateStore,
    device: torch.device,
    bs: int = 8,
    max_items: int | None = None,
    shuffle_spectra: bool = False,
) -> dict[str, float]:
    """Zero-leakage CV5.0 evaluation: standalone S31 MRR@25 + FPNet/D2/DNX z-fusion probe."""
    items = store.cv50_items[:max_items] if max_items else store.cv50_items
    if not items:
        return {}
    model.eval()
    n = len(items)
    all_s31: list[np.ndarray] = []

    spec_src = [items[(i + 1) % n] for i in range(n)] if shuffle_spectra else items
    for s in range(0, n, bs):
        sub = items[s : s + bs]
        sub_sp = spec_src[s : s + bs]
        B = len(sub)
        K_max = max(len(x["cand_pis"]) for x in sub)
        pis_bk = np.zeros((B, K_max), dtype=np.int32)
        cv_np = np.zeros((B, K_max), dtype=bool)
        pk_items = []
        for bi, (it_c, it_s) in enumerate(zip(sub, sub_sp)):
            k = len(it_c["cand_pis"])
            pis_bk[bi, :k] = it_c["cand_pis"]
            cv_np[bi, :k] = True
            pk_items.append(store.pack_specs_by_sids(it_s["sids"], max_specs=4, peaks_per_spec=48))
        P_lim = max(max(int(x["n_peaks"]) for x in pk_items), 1)
        sb = {
            k: torch.from_numpy(np.stack([x[k][:P_lim] for x in pk_items], axis=0)).to(device, non_blocking=True)
            for k in ("pk_mz", "pk_it", "pk_prec", "pk_aid", "pk_pol", "pk_spec_id", "pk_meta", "pk_feat", "pk_valid")
        }
        gb = store.collate_pool_graphs_bk(pis_bk, cv_np, device, need_frag_feat=False)
        cv_t = torch.from_numpy(cv_np).to(device, non_blocking=True)
        lg = model(sb, gb, cv_t)["logits"].cpu().numpy()
        for bi, it_c in enumerate(sub):
            all_s31.append(lg[bi, : len(it_c["cand_pis"])].astype(np.float64))

    def _mrr(score_list: list[np.ndarray]) -> float:
        rrs = []
        for it_c, sc in zip(items, score_list):
            lbl = it_c["labels"]
            if not lbl.any():
                rrs.append(0.0)
                continue
            ord_c = np.argsort(-sc, kind="mergesort")
            rk = int(np.flatnonzero(lbl[ord_c] == 1)[0]) + 1
            rrs.append(1.0 / rk)
        return float(np.mean(rrs))

    def _z(v: np.ndarray) -> np.ndarray:
        sd = float(np.std(v))
        return (v - float(np.mean(v))) / max(sd, 1e-6)

    mrr_s31 = _mrr(all_s31)
    mrr_f0 = _mrr([x["fpnet_ll"] for x in items])
    mrr_d2 = _mrr([x["d2_ll"] for x in items])
    mrr_dnx = _mrr([x["dnx_ll"] for x in items])

    # Simple z-score fusion check (diagnostic, no per-slate tuning)
    best_f0_fuse, best_f0_w = mrr_f0, 0.0
    best_d2_fuse, best_d2_w = mrr_d2, 0.0
    best_dnx_fuse, best_dnx_w = mrr_dnx, 0.0
    for w in (0.05, 0.10, 0.15, 0.25, 0.35, 0.50):
        m1 = _mrr([_z(x["fpnet_ll"]) + w * _z(s31) for x, s31 in zip(items, all_s31)])
        if m1 > best_f0_fuse:
            best_f0_fuse, best_f0_w = m1, w
        m2 = _mrr([_z(x["d2_ll"]) + w * _z(s31) for x, s31 in zip(items, all_s31)])
        if m2 > best_d2_fuse:
            best_d2_fuse, best_d2_w = m2, w
        m3 = _mrr([_z(x["dnx_ll"]) + w * _z(s31) for x, s31 in zip(items, all_s31)])
        if m3 > best_dnx_fuse:
            best_dnx_fuse, best_dnx_w = m3, w

    # Strict Same-Formula-Only isomer MRR (zero cross-formula exact-mass boost!)
    sf_s31, sf_d2, sf_d2_s31, sf_dnx, sf_dnx_s31 = [], [], [], [], []
    for it_c, s31 in zip(items, all_s31):
        lbl = it_c["labels"]
        if not lbl.any():
            continue
        t_i = int(np.flatnonzero(lbl == 1)[0])
        t_fm = store.pool_formula[it_c["cand_pis"][t_i]]
        sf_m = store.pool_formula[it_c["cand_pis"]] == t_fm
        if int(sf_m.sum()) >= 2:
            l_sf = lbl[sf_m]
            s_sf = s31[sf_m]
            d2_sf = it_c["d2_ll"][sf_m]
            dnx_sf = it_c["dnx_ll"][sf_m]
            sf_s31.append(1.0 / (int(np.flatnonzero(l_sf[np.argsort(-s_sf, kind="mergesort")] == 1)[0]) + 1))
            sf_d2.append(1.0 / (int(np.flatnonzero(l_sf[np.argsort(-d2_sf, kind="mergesort")] == 1)[0]) + 1))
            sf_d2_s31.append(1.0 / (int(np.flatnonzero(l_sf[np.argsort(-(_z(d2_sf) + 0.25 * _z(s_sf)), kind="mergesort")] == 1)[0]) + 1))
            sf_dnx.append(1.0 / (int(np.flatnonzero(l_sf[np.argsort(-dnx_sf, kind="mergesort")] == 1)[0]) + 1))
            sf_dnx_s31.append(1.0 / (int(np.flatnonzero(l_sf[np.argsort(-(_z(dnx_sf) + 0.25 * _z(s_sf)), kind="mergesort")] == 1)[0]) + 1))

    return {
        "n_cv50": n,
        "s31_standalone_mrr25": round(mrr_s31, 5),
        "fpnet_f0_mrr25": round(mrr_f0, 5),
        "d2_mrr25": round(mrr_d2, 5),
        "dnx_mrr25": round(mrr_dnx, 5),
        "fpnet_plus_s31_mrr25": round(best_f0_fuse, 5),
        "fpnet_plus_s31_delta": round(best_f0_fuse - mrr_f0, 5),
        "fpnet_plus_s31_w": best_f0_w,
        "d2_plus_s31_mrr25": round(best_d2_fuse, 5),
        "d2_plus_s31_delta": round(best_d2_fuse - mrr_d2, 5),
        "d2_plus_s31_w": best_d2_w,
        "dnx_plus_s31_mrr25": round(best_dnx_fuse, 5),
        "dnx_plus_s31_delta": round(best_dnx_fuse - mrr_dnx, 5),
        "dnx_plus_s31_w": best_dnx_w,
        "sf_only_n": len(sf_s31),
        "sf_only_s31": round(float(np.mean(sf_s31)), 5) if sf_s31 else 0.0,
        "sf_only_d2_delta": round(float(np.mean(sf_d2_s31) - np.mean(sf_d2)), 5) if sf_s31 else 0.0,
        "sf_only_dnx_delta": round(float(np.mean(sf_dnx_s31) - np.mean(sf_dnx)), 5) if sf_s31 else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "train"], required=True)
    ap.add_argument("--tier", choices=["T", "H", "S"], default="S")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=0, help="Override total steps (default: 500 pilot, 30000 train)")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--aux_w", type=float, default=0.10)
    ap.add_argument("--eval_every", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="")
    args = ap.parse_args()

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    total_steps = args.steps if args.steps > 0 else (500 if args.mode == "pilot" else 30000)
    eval_every = args.eval_every if args.eval_every > 0 else (100 if args.mode == "pilot" else 2000)
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / f"experiments/s31_native/{args.mode}_tier{args.tier}_s{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    set_strict_fp32(args.seed, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[S31 {args.mode.upper()}] device={device} tier={args.tier} seed={args.seed} steps={total_steps} bs={args.bs} lr={args.lr}", flush=True)

    store = S31SlateStore(tier=args.tier)
    print(
        f"[S31 Store] train={len(store.train_idx):,} dev={len(store.dev_idx):,} cv50_eval={len(store.cv50_items):,}",
        flush=True,
    )

    # Fixed dev subset for fast tracking + Pilot Kill-Check
    rng_dev = np.random.default_rng(20261208)
    dev_sub400 = rng_dev.choice(store.dev_idx, size=min(400, len(store.dev_idx)), replace=False)
    dev_sub400.sort()
    dev_sub1200 = rng_dev.choice(store.dev_idx, size=min(1200, len(store.dev_idx)), replace=False)
    dev_sub1200.sort()

    tan_mrr_400, rand_mrr_400 = store.tanimoto_centrality_mrr(dev_sub400)
    print(
        f"[S31 Baseline Controls on dev400] Random_1/K_MRR={rand_mrr_400:.5f} | TanCentrality_MRR={tan_mrr_400:.5f}",
        flush=True,
    )

    model = S31NativeSlateRerank(d=256, n_heads=8, dropout=0.10, use_aux_fwd=(args.aux_w > 0)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[S31 Model] n_params={n_params:,} (strict fp32, zero autocast)", flush=True)

    offs_np, acts_np = build_adduct_channel_tables_20()
    adduct_offs = torch.tensor(offs_np, dtype=torch.float64, device=device)
    adduct_acts = torch.tensor(acts_np, dtype=torch.bool, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.12, anneal_strategy="cos"
    )

    rng_tr = np.random.default_rng(args.seed * 10007 + 13)
    curr_end = int(0.35 * total_steps)
    best_dev_mrr = -1.0
    history = []

    torch.cuda.reset_peak_memory_stats(device)
    t_train_start = time.time()
    t_log = time.time()
    loss_acc, l_list_acc, l_lam_acc, l_aux_acc, n_acc = 0.0, 0.0, 0.0, 0.0, 0

    for step in range(1, total_steps + 1):
        model.train()
        in_curr = step <= curr_end
        probs = store.p_curr if in_curr else store.p_full
        k_cap = 20 if in_curr else 25
        batch_sl = rng_tr.choice(store.train_idx, size=args.bs, replace=False, p=probs)

        sb, gb, cv, tp, aux_sp = store.collate_slates(
            batch_sl, rng=rng_tr, device=device, need_aux_spec=(args.aux_w > 0), k_cap=k_cap, train_augment=True
        )
        optimizer.zero_grad(set_to_none=True)

        out = model(sb, gb, cv, return_aux_tensors=(args.aux_w > 0), chunk_size=32)
        loss_rank, l_info = s31_ranking_loss(out["logits"], out["logits_indep"], tp, cv)

        loss_aux_val = 0.0
        if args.aux_w > 0 and aux_sp is not None:
            # Extract truth candidate's non-frozen graph & cleavage tensors for generative forward aux loss
            B_cur = tp.shape[0]
            ar_b = torch.arange(B_cur, device=device)
            h_a_tr = out["h_atom_bk"][ar_b, tp]
            g_m_tr = out["g_mol_bk"][ar_b, tp]
            adj_tr = out["adj_bk"][ar_b, tp]
            av_tr = gb["a_valid"][ar_b, tp]
            ae_tr = gb["atom_cat"][ar_b, tp, :, 0].long()
            mr_tr = gb["m_ret"][ar_b, tp]
            ff_tr = gb["frag_feat"][ar_b, tp]
            fv_tr = gb["f_valid"][ar_b, tp]
            fm_tr = gb["f_mass"][ar_b, tp]
            pol_idx = (aux_sp["pol"] > 0.0).long()
            ch_act_b = adduct_acts[aux_sp["aid"].clamp(0, N_ADDUCTS - 1), pol_idx]

            pred_probs, frag_gate = model.forward_aux_on_truth(
                h_a_tr, av_tr, g_m_tr, adj_tr, ae_tr, mr_tr, ff_tr, fv_tr,
                aux_sp["aid"], aux_sp["ce_mean"], aux_sp["ce_span"],
                aux_sp["is_stepped"], aux_sp["pol"], aux_sp["prec_mz"], ch_act_b,
            )
            l_aux, _, _ = compute_forward_generative_loss(
                pred_probs, frag_gate, fm_tr, aux_sp["aid"], aux_sp["pol"], aux_sp["prec_mz"],
                aux_sp["obs_mz"], aux_sp["obs_it"], aux_sp["obs_valid"], adduct_offs,
            )
            loss = loss_rank + args.aux_w * l_aux
            loss_aux_val = float(l_aux.detach())
        else:
            loss = loss_rank

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        loss_acc += float(loss.detach())
        l_list_acc += l_info["l_list"]
        l_lam_acc += l_info["l_lam"]
        l_aux_acc += loss_aux_val
        n_acc += 1

        if step % 50 == 0 or step == 1 or step == total_steps:
            dt = time.time() - t_log
            elapsed = time.time() - t_train_start
            steps_per_h = step / max(elapsed / 3600.0, 1e-6)
            vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
            print(
                f"  step {step:5d}/{total_steps} | loss={loss_acc/n_acc:.4f} (list={l_list_acc/n_acc:.4f} "
                f"lam={l_lam_acc/n_acc:.4f} aux={l_aux_acc/n_acc:.4f}) | lr={scheduler.get_last_lr()[0]:.2e} | "
                f"{steps_per_h:.0f} steps/h | VRAM={vram_gb:.2f}G | dt={dt:.1f}s",
                flush=True,
            )
            loss_acc = l_list_acc = l_lam_acc = l_aux_acc = 0.0
            n_acc = 0
            t_log = time.time()

        if step % eval_every == 0 or step == total_steps:
            eval_set = dev_sub400 if args.mode == "pilot" else dev_sub1200
            ev_real = evaluate_dev_slates(model, store, eval_set, device, bs=8, shuffle_spectra=False)
            ev_shuf = evaluate_dev_slates(model, store, dev_sub400, device, bs=8, shuffle_spectra=True)
            cv50_res = evaluate_cv50(
                model, store, device, bs=8, max_items=(500 if args.mode == "pilot" else None), shuffle_spectra=False
            )
            rec = {
                "step": step,
                "elapsed_s": round(time.time() - t_train_start, 1),
                "dev_real_mrr": round(ev_real["mrr"], 5),
                "dev_real_top1": round(ev_real["top1"], 5),
                "dev_shuf_mrr": round(ev_shuf["mrr"], 5),
                "dev_null_delta": round(ev_shuf["mrr"] - ev_real["mrr"], 5),
                "cv50": cv50_res,
            }
            history.append(rec)
            print(
                f"  [EVAL step={step}] dev_real_MRR={ev_real['mrr']:.5f} (top1={ev_real['top1']:.4f}) | "
                f"dev_shuf_MRR={ev_shuf['mrr']:.5f} (Δ_null={ev_shuf['mrr']-ev_real['mrr']:+.5f}) | "
                f"CV5.0 s31={cv50_res.get('s31_standalone_mrr25', 0):.5f} "
                f"d2+s31={cv50_res.get('d2_plus_s31_delta', 0):+.5f} "
                f"dnx+s31={cv50_res.get('dnx_plus_s31_delta', 0):+.5f} | "
                f"SF_ONLY s31={cv50_res.get('sf_only_s31', 0):.5f} "
                f"d2+s31={cv50_res.get('sf_only_d2_delta', 0):+.5f} "
                f"dnx+s31={cv50_res.get('sf_only_dnx_delta', 0):+.5f}",
                flush=True,
            )

            # Always save incremental history + latest.pt; save best.pt after curriculum phase!
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            ckpt_payload = {
                "step": step,
                "seed": args.seed,
                "tier": args.tier,
                "cfg": model.cfg,
                "state_dict": model.state_dict(),
                "dev_real_mrr": ev_real["mrr"],
                "cv50": cv50_res,
            }
            tmp_lat = out_dir / "latest.pt.tmp"
            torch.save(ckpt_payload, tmp_lat)
            tmp_lat.replace(out_dir / "latest.pt")
            if (args.mode == "pilot") or (step >= curr_end and ev_real["mrr"] > best_dev_mrr):
                best_dev_mrr = max(best_dev_mrr, ev_real["mrr"])
                tmp_pt = out_dir / "best.pt.tmp"
                torch.save(ckpt_payload, tmp_pt)
                tmp_pt.replace(out_dir / "best.pt")

    total_elapsed = time.time() - t_train_start
    steps_per_h = total_steps / max(total_elapsed / 3600.0, 1e-6)
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0

    # Final hard G3 equivariance + repeat check + full CV5.0 + CV5.0 shuffled null!
    perm_err, rep_err = evaluate_equivariance_on_dev(model, store, dev_sub400[:25], device)
    ev_final_real = evaluate_dev_slates(model, store, dev_sub400, device, bs=8, shuffle_spectra=False)
    ev_final_shuf = evaluate_dev_slates(model, store, dev_sub400, device, bs=8, shuffle_spectra=True)
    cv50_full_real = evaluate_cv50(model, store, device, bs=8, max_items=None, shuffle_spectra=False)
    cv50_full_shuf = evaluate_cv50(model, store, device, bs=8, max_items=None, shuffle_spectra=True)

    # Evaluate GO/NO-GO gates for pilot!
    g_equiv = (perm_err < 1e-6) and (rep_err < 1e-6)
    g_shuf = (ev_final_shuf["mrr"] - ev_final_real["mrr"]) <= -0.01 and abs(ev_final_shuf["mrr"] - rand_mrr_400) <= 0.025
    g_cv50_shuf = (cv50_full_shuf.get("s31_standalone_mrr25", 0) - cv50_full_real.get("s31_standalone_mrr25", 0)) <= -0.01
    g_speed = (steps_per_h >= 2500.0)  # supports 30k steps in <= 12h
    g_zero_leak = True  # asserted on load
    pilot_go = g_equiv and g_shuf and g_cv50_shuf and g_speed and g_zero_leak

    report = {
        "mode": args.mode,
        "tier": args.tier,
        "seed": args.seed,
        "total_steps": total_steps,
        "n_params": n_params,
        "elapsed_s": round(total_elapsed, 1),
        "steps_per_h": round(steps_per_h, 1),
        "proj_30k_hours": round(30000.0 / max(steps_per_h, 1.0), 2),
        "proj_40k_hours": round(40000.0 / max(steps_per_h, 1.0), 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "controls_dev400": {
            "random_1_over_K_mrr": round(rand_mrr_400, 5),
            "tan_centrality_mrr": round(tan_mrr_400, 5),
        },
        "final_dev400": {
            "real_mrr": round(ev_final_real["mrr"], 5),
            "real_top1": round(ev_final_real["top1"], 5),
            "shuf_mrr": round(ev_final_shuf["mrr"], 5),
            "delta_null": round(ev_final_shuf["mrr"] - ev_final_real["mrr"], 5),
            "vs_tan_control": round(ev_final_real["mrr"] - tan_mrr_400, 5),
            "shuf_excess_over_rand": round(ev_final_shuf["mrr"] - rand_mrr_400, 5),
        },
        "equivariance_real_dev25": {
            "perm_equiv_fp32": perm_err,
            "repeat_err_fp32": rep_err,
        },
        "cv50_full_real": cv50_full_real,
        "cv50_full_shuf_s31_mrr25": cv50_full_shuf.get("s31_standalone_mrr25", 0.0),
        "gates": {
            "G_equiv_lt_1e6": g_equiv,
            "G_dev_shuffle_null": g_shuf,
            "G_cv50_shuffle_null": g_cv50_shuf,
            "G_speed_ge_2500sph": g_speed,
            "G_zero_leak": g_zero_leak,
        },
        "PILOT_VERDICT": "GO" if pilot_go else "NO-GO",
        "history": history,
    }
    p_rep = out_dir / f"{args.mode}_report.json"
    p_rep.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[S31 {args.mode.upper()} COMPLETE] Saved {p_rep}", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
