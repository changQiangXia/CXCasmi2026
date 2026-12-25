#!/usr/bin/env python3
"""S34-DreamsCE-IsoX v2 Trainer:
  - D2-Residual-Anchored Peak-Token + Merged-Anchor Multi-CE Trajectory Transformer
  - Exact Zero-Leakage (`0` overlap with `union_iks` on BOTH `key` & `key_rdkit` across
    `D2_holdout ∪ W1 ∪ W2 ∪ W3 ∪ SEALED_20`, matching `D2/DNX/S22` parity without amputating 46% of NPs!)
  - Includes merged-per-polarity denoised anchor token(s) inside every multi-spectrum bag!
  - NP-aware balanced sampling (35% E180 / 65% other+NP, 50/50 pos/neg, monomer-only)
  - Direct supervision on `score = 0.60*s_bag + 0.40*s_ce` + `L_bag` + `L_ce_aux` + `L_robust_ce` + `L_in_batch` + `L_sf_margin`!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.s34_dreamsce_isox import S34DreamsCEIsoX, extract_dreams_tokens
from src.s34_mol_descriptors import standardize_desc192
from src.wave10_pubchem_d2_dnx import EXPECTED_D2_SHA256, _isolated_v4_casmi, sha256_file

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
D2_SPLIT = ROOT / "experiments/public-intel/d2/cache/split.parquet"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
NP_KNOW_P = DS_ROOT / "casmi26-natural-product-knowledge-table/natural_products.parquet"
S34_DIR = ROOT / "experiments/s34_research"


def ce_to_bin_id(ce: float) -> int:
    if not np.isfinite(ce) or ce <= 0:
        return 3
    if ce <= 25.0:
        return 0
    if ce <= 48.0:
        return 1
    return 2


class S34MultiCEDataV2:
    """Zero-leakage molecule-level multi-CE + merged-anchor bag & hard-isomer negative sampler."""

    def __init__(self, seed: int = 42, K: int = 63, ppm: float = 10.0, max_groups: int = 6, exclude_scafs: bool = False):
        t0 = time.time()
        self.rng = np.random.default_rng(seed)
        self.K = K
        self.ppm = ppm
        self.max_groups = max_groups

        reg_p = S34_DIR / "s34_zero_leak_registry.json"
        self.reg_sha = sha256_file(reg_p)
        reg = json.loads(reg_p.read_text(encoding="utf-8"))
        union_iks = set(reg["union_iks"])
        union_scafs = set(reg["union_scafs"])

        pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass", "formula", "train_sid"])
        pscaf = pd.read_parquet(S34_DIR / "pool_scafs.parquet")
        assert len(pool) == len(pscaf)

        self.pmass = pool["mass"].to_numpy(np.float64)
        self.pform = pool["formula"].fillna("").astype(str).to_numpy()
        self.pkey = pscaf["key"].astype(str).to_numpy()
        self.pkey_rd = pscaf["key_rdkit"].fillna("").astype(str).to_numpy()
        self.pscaf = pscaf["murcko_scaf"].fillna("").astype(str).to_numpy()

        eff_rd = np.where(self.pkey_rd != "", self.pkey_rd, self.pkey)
        uniq_k = {k: i for i, k in enumerate(pd.unique(self.pkey))}
        self.pid_k_id = np.array([uniq_k[k] for k in self.pkey], dtype=np.int64)
        uniq_rd = {k: i for i, k in enumerate(pd.unique(eff_rd))}
        self.pid_rd_id = np.array([uniq_rd[k] for k in eff_rd], dtype=np.int64)

        self.is_clean_neg_pool = pscaf["is_clean_neg"].to_numpy(bool)
        if exclude_scafs:
            self.is_clean_pos_pool = pscaf["is_clean_pos"].to_numpy(bool)
        else:
            # Exact-IK zero-leakage (0 overlap on BOTH key & key_rdkit across ALL D2_ho ∪ W1 ∪ W2 ∪ W3 ∪ SEALED_20!)
            self.is_clean_pos_pool = (pool["train_sid"].to_numpy(np.int64) >= 0) & self.is_clean_neg_pool

        self.pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
        sc_npz = np.load(S34_DIR / "s34_desc192_scaler.npz")
        self.desc_mu = sc_npz["mu"].astype(np.float32)
        self.desc_sd = sc_npz["sd"].astype(np.float32)
        raw_desc = np.load(S34_DIR / "pool_desc192_fp16.npy")
        self.pool_desc_std = standardize_desc192(raw_desc, self.desc_mu, self.desc_sd).astype(np.float16)
        del raw_desc

        # Deduplicate clean negatives: 1 rep per key & key_rdkit
        seen_k, seen_rd = set(), set()
        clean_mask = np.zeros(len(pool), dtype=bool)
        for pid in range(len(pool)):
            if not self.is_clean_neg_pool[pid]:
                continue
            k, kr = self.pkey[pid], eff_rd[pid]
            if k in seen_k or kr in seen_rd:
                continue
            seen_k.add(k)
            seen_rd.add(kr)
            clean_mask[pid] = True
        self.clean_pids = np.where(clean_mask)[0].astype(np.int64)
        self.clean_mass = self.pmass[self.clean_pids]
        assert np.all(np.diff(self.clean_mass) >= -1e-12)

        form_to_list: dict[str, list[int]] = {}
        for cp in self.clean_pids:
            f = self.pform[cp]
            if f:
                form_to_list.setdefault(f, []).append(int(cp))
        self.form_arr = {f: np.asarray(v, dtype=np.int64) for f, v in form_to_list.items() if len(v) >= 2}

        # Load spectra
        self.off = np.load(SPEC_DIR / "spec_off.npy", mmap_mode="r")
        self.mz = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
        meta = pd.read_parquet(
            SPEC_DIR / "spec_meta.parquet",
            columns=["sid", "adduct", "adduct_ix", "mode", "precursor_mz", "ce_mean", "ce_n", "lib"],
        )
        self.sid = meta["sid"].to_numpy(np.int64)
        self.adduct = meta["adduct_ix"].to_numpy(np.int64)
        self.mode = meta["mode"].to_numpy(np.int64)
        self.prec = meta["precursor_mz"].to_numpy(np.float64)
        self.ce = meta["ce_mean"].to_numpy(np.float64)
        self.ce_n = meta["ce_n"].to_numpy(np.int64)
        self.lib = meta["lib"].to_numpy(np.int64)
        ad_str = meta["adduct"].astype(str).to_numpy()
        is_dimer = np.array([("2M" in a or "3M" in a) for a in ad_str], dtype=bool)

        k2p = dict(zip(self.pkey, np.arange(len(pool))))
        st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
        max_sid = int(max(self.sid.max(), st["sid"].max())) + 1
        self.sid2pid = np.full(max_sid, -1, dtype=np.int64)
        for s_i, k_s in zip(st["sid"].to_numpy(np.int64), st["key"].astype(str).to_numpy()):
            self.sid2pid[s_i] = k2p.get(k_s, -1)

        pid_of_spec = self.sid2pid[self.sid]
        tr_ok = (pid_of_spec >= 0) & (~is_dimer) & self.is_clean_pos_pool[np.maximum(pid_of_spec, 0)]
        tr_idx = np.where(tr_ok)[0].astype(np.int64)

        # IRONCLAD ZERO-LEAKAGE HARD ASSERTIONS!
        tr_pids = np.unique(pid_of_spec[tr_idx])
        assert len(set(self.pkey[tr_pids]) & union_iks) == 0, "LEAKAGE: train pos key in union_iks!"
        assert len(set(eff_rd[tr_pids]) & union_iks) == 0, "LEAKAGE: train pos key_rdkit in union_iks!"
        if exclude_scafs:
            assert len({s for s in self.pscaf[tr_pids] if s} & union_scafs) == 0, "LEAKAGE: scaffold!"
        assert len(set(self.pkey[self.clean_pids]) & union_iks) == 0, "LEAKAGE: clean neg key!"
        assert len(set(eff_rd[self.clean_pids]) & union_iks) == 0, "LEAKAGE: clean neg rdkit!"
        assert not is_dimer[tr_idx].any(), "LEAKAGE: dimer!"

        # Group by (pid, pol_b, ce_b)
        ce_b = np.where((~np.isfinite(self.ce[tr_idx])) | (self.ce[tr_idx] <= 0), 3,
               np.where(self.ce[tr_idx] <= 25.0, 0,
               np.where(self.ce[tr_idx] <= 48.0, 1, 2))).astype(np.int64)
        pol_b = (self.mode[tr_idx] > 0).astype(np.int64)
        p_arr = pid_of_spec[tr_idx]
        ord_i = np.argsort(p_arr * 8 + pol_b * 4 + ce_b, kind="mergesort")
        tr_s = tr_idx[ord_i]
        p_s = p_arr[ord_i]
        grp_code_s = (pol_b * 4 + ce_b)[ord_i]

        p_bounds = np.flatnonzero(np.diff(p_s)) + 1
        p_starts = np.concatenate([[0], p_bounds])
        p_ends = np.concatenate([p_bounds, [len(p_s)]])

        self.mol_pids = p_s[p_starts]
        self.tr_s = tr_s
        self.grp_code_s = grp_code_s
        self.mol_s = p_starts
        self.mol_e = p_ends

        # NP-aware domain & polarity buckets!
        npk = pd.read_parquet(NP_KNOW_P, columns=["ik14"])
        np_set = set(npk["ik14"].astype(str).str[:14])
        mol_is_np = np.array([(self.pkey[p] in np_set) or (eff_rd[p] in np_set) for p in self.mol_pids], dtype=bool)
        is_e180 = (self.lib[tr_s] == 0).astype(np.int8)
        mol_e180 = (np.minimum.reduceat(is_e180, p_starts) == 1)
        mol_has_pos = (np.maximum.reduceat((self.mode[tr_s] > 0).astype(np.int8), p_starts) == 1)
        mol_has_neg = (np.maximum.reduceat((self.mode[tr_s] < 0).astype(np.int8), p_starts) == 1)

        self.b_e180_pos = np.where(mol_e180 & mol_has_pos)[0]
        self.b_e180_neg = np.where(mol_e180 & mol_has_neg)[0]
        self.b_oth_pos = np.where((~mol_e180) & (~mol_is_np) & mol_has_pos)[0]
        self.b_oth_neg = np.where((~mol_e180) & (~mol_is_np) & mol_has_neg)[0]
        self.b_np_pos = np.where(mol_is_np & mol_has_pos)[0]
        self.b_np_neg = np.where(mol_is_np & mol_has_neg)[0]

        # Live Val strictly from D2_holdout \ (Fold0_holdout ∪ W123)
        sp_d2 = pd.read_parquet(D2_SPLIT)
        sp_f0 = pd.read_parquet(F0_SPLIT)
        hold_d2 = sp_d2[sp_d2["fold"] != "train"]
        f0_hold_keys = set(sp_f0["key"].astype(str))
        w_keys = set(reg["w1_iks"]) | set(reg["w2_iks"]) | set(reg["w3_iks"]) | set(reg["sealed20_raw"])
        val_df = hold_d2[~hold_d2["key"].astype(str).isin(f0_hold_keys | w_keys)]
        self.val_bags = {}
        rng_v = np.random.default_rng(20261209)
        for dom, cap in (("nplib", 500), ("syn", 350), ("plusk", 250)):
            dsids = set(val_df.loc[val_df["fold"] == dom, "sid"].to_numpy(np.int64))
            vmask = np.isin(self.sid, list(dsids)) & (pid_of_spec >= 0) & (~is_dimer)
            by_pid: dict[int, dict[int, list[int]]] = {}
            for idx in np.where(vmask)[0]:
                pid = int(pid_of_spec[idx])
                gc = (1 if self.mode[idx] > 0 else 0) * 4 + ce_to_bin_id(float(self.ce[idx]))
                by_pid.setdefault(pid, {}).setdefault(gc, []).append(int(idx))
            pids_v = sorted(by_pid.keys())
            if len(pids_v) > cap:
                sel = sorted(rng_v.choice(len(pids_v), cap, replace=False))
                pids_v = [pids_v[j] for j in sel]
            bags_v = []
            for pid in pids_v:
                spec_ids = []
                for gc in sorted(by_pid[pid].keys()):
                    spec_ids.append(by_pid[pid][gc][0])
                    if len(spec_ids) == self.max_groups:
                        break
                bags_v.append((spec_ids, pid))
            self.val_bags[dom] = bags_v

        print(
            f"[S34MultiCEDataV2] Loaded in {time.time()-t0:.1f}s | clean_tr_mols={len(self.mol_pids):,} "
            f"(NP={int(mol_is_np.sum()):,}, specs={len(tr_s):,}) | clean_negs={len(self.clean_pids):,} | forms>=2={len(self.form_arr):,}",
            flush=True,
        )
        print(
            f"  buckets: e180(p={len(self.b_e180_pos):,},n={len(self.b_e180_neg):,}) "
            f"oth(p={len(self.b_oth_pos):,},n={len(self.b_oth_neg):,}) "
            f"np(p={len(self.b_np_pos):,},n={len(self.b_np_neg):,})",
            flush=True,
        )

    def _raw_mz_it(self, spec_i: int, aug: bool):
        mz = self.mz[self.off[spec_i] : self.off[spec_i + 1]].astype(np.float64)
        it = self.it[self.off[spec_i] : self.off[spec_i + 1]].astype(np.float64)
        if aug and len(mz) > 0:
            mz = mz + self.rng.normal(0.0, 0.0012, size=len(mz))
            it = it * np.exp(self.rng.normal(0.0, 0.15, size=len(it)))
            if len(mz) > 15:
                keep = self.rng.random(len(mz)) > 0.05
                if keep.any():
                    mz, it = mz[keep], it[keep]
        return mz, it

    def build_bag_items(self, spec_ids: list[int], fpnet_mod, merge_fn, n_peaks: int = 100, aug: bool = True) -> list[dict]:
        """Build BOTH unique-(pol, CE) single items AND merged-per-polarity denoised anchor item(s)!"""
        items = []
        by_pol: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = {1: [], -1: []}
        for sp_i in spec_ids:
            mz, it = self._raw_mz_it(sp_i, aug=aug)
            prec = float(self.prec[sp_i])
            pm, pi = fpnet_mod.prep_peaks(mz, it, prec, n_peaks)
            ce_v = float(self.ce[sp_i])
            ce_ok = np.isfinite(ce_v) and ce_v > 0
            md = 1 if self.mode[sp_i] > 0 else -1
            items.append(dict(
                mz=pm, it=pi, prec=prec,
                adduct_ix=int(self.adduct[sp_i]),
                ce=ce_v if ce_ok else 0.0,
                ce_known=1.0 if ce_ok else 0.0,
                n_merged=min(max(1, int(self.ce_n[sp_i])), 8),
                mode=float(md),
                is_merged=0.0,
            ))
            by_pol[md].append((mz, it, sp_i))

        # Add merged-per-polarity denoised anchor token whenever a polarity has >= 2 spectra!
        for md in (1, -1):
            grp = by_pol[md]
            if len(grp) >= 2:
                mm, ii = merge_fn([(x[0], x[1]) for x in grp])
                idxs = [x[2] for x in grp]
                prec = float(np.median([self.prec[j] for j in idxs]))
                pm, pi = fpnet_mod.prep_peaks(mm, ii, prec, n_peaks)
                ces = [float(self.ce[j]) for j in idxs if np.isfinite(self.ce[j]) and self.ce[j] > 0]
                ads = [int(self.adduct[j]) for j in idxs]
                ad_top = max(set(ads), key=ads.count)
                items.append(dict(
                    mz=pm, it=pi, prec=prec,
                    adduct_ix=ad_top,
                    ce=float(np.mean(ces)) if ces else 0.0,
                    ce_known=1.0 if ces else 0.0,
                    n_merged=min(len(grp), 8),
                    mode=float(md),
                    is_merged=1.0,
                ))
        return items

    def sample_batch_bags(self, B: int, fpnet_mod, merge_fn, n_peaks: int = 100):
        """35% E180 / 40% other / 25% NP-rich, balanced 50/50 pos/neg!"""
        n_e180 = int(round(B * 0.35))
        n_np = int(round(B * 0.25))
        n_oth = B - n_e180 - n_np
        m_idxs = np.concatenate([
            self.rng.choice(self.b_e180_pos, size=n_e180 // 2, replace=False),
            self.rng.choice(self.b_e180_neg, size=n_e180 - n_e180 // 2, replace=False),
            self.rng.choice(self.b_oth_pos, size=n_oth // 2, replace=False),
            self.rng.choice(self.b_oth_neg, size=n_oth - n_oth // 2, replace=False),
            self.rng.choice(self.b_np_pos, size=n_np // 2, replace=False),
            self.rng.choice(self.b_np_neg, size=n_np - n_np // 2, replace=False),
        ])
        self.rng.shuffle(m_idxs)

        items = []
        bag_slices = []
        pos_pids = np.empty(B, dtype=np.int64)
        for bi, mi in enumerate(m_idxs):
            pos_pids[bi] = self.mol_pids[mi]
            s0, s1 = self.mol_s[mi], self.mol_e[mi]
            specs = self.tr_s[s0:s1]
            codes = self.grp_code_s[s0:s1]
            u_codes = np.unique(codes)
            picked = [int(specs[codes == c][int(self.rng.integers(0, (codes == c).sum()))]) for c in u_codes]

            if len(picked) > 1:
                self.rng.shuffle(picked)
                if self.rng.random() < 0.20:
                    picked = picked[: int(self.rng.integers(1, min(2, len(picked)) + 1))]
                else:
                    picked = picked[: self.max_groups]
                    if len(picked) >= 4 and self.rng.random() < 0.30:
                        picked = picked[: int(self.rng.integers(3, len(picked)))]

            st = len(items)
            items.extend(self.build_bag_items(picked, fpnet_mod, merge_fn, n_peaks=n_peaks, aug=True))
            bag_slices.append((st, len(items)))
        return items, bag_slices, pos_pids

    def sample_negative_proposals(self, pos_pids: np.ndarray, n_sf_uni: int = 24, n_sf_prop: int = 128, n_of: int = 15):
        out = []
        N_clean = len(self.clean_pids)
        for pp in pos_pids:
            pp = int(pp)
            pk_id, prd_id = self.pid_k_id[pp], self.pid_rd_id[pp]
            form, mass = self.pform[pp], self.pmass[pp]
            sf_pool = self.form_arr.get(form)
            if sf_pool is not None and len(sf_pool) > 1:
                sf_cands = sf_pool[(self.pid_k_id[sf_pool] != pk_id) & (self.pid_rd_id[sf_pool] != prd_id)]
            else:
                sf_cands = np.empty(0, dtype=np.int64)

            of_cands = np.empty(0, dtype=np.int64)
            for ppm_try in (self.ppm, 30.0, 100.0):
                tol = max(mass * ppm_try * 1e-6, 0.003)
                lo = int(np.searchsorted(self.clean_mass, mass - tol, side="left"))
                hi = int(np.searchsorted(self.clean_mass, mass + tol, side="right"))
                if hi > lo:
                    win = self.clean_pids[lo:hi]
                    of_cands = win[(self.pid_k_id[win] != pk_id) & (self.pid_rd_id[win] != prd_id) & (self.pform[win] != form)]
                    if len(of_cands) >= n_of:
                        break
            if len(of_cands) < n_of:
                extra = self.clean_pids[self.rng.integers(0, N_clean, size=n_of * 3)]
                extra = extra[(self.pid_k_id[extra] != pk_id) & (self.pid_rd_id[extra] != prd_id)]
                of_cands = np.concatenate([of_cands, extra])[:n_of]
            else:
                of_cands = self.rng.choice(of_cands, size=n_of, replace=False)

            n_sf_total = len(sf_cands)
            if n_sf_total >= n_sf_uni + 24:
                perm = self.rng.choice(sf_cands, size=min(n_sf_total, n_sf_uni + n_sf_prop), replace=False)
                sf_uni, sf_prop = perm[:n_sf_uni], perm[n_sf_uni:]
            elif n_sf_total > 0:
                sf_uni = sf_cands[: min(n_sf_total, n_sf_uni)]
                sf_prop = sf_cands[min(n_sf_total, n_sf_uni) :]
            else:
                sf_uni = np.empty(0, dtype=np.int64)
                sf_prop = np.empty(0, dtype=np.int64)
            out.append((sf_uni, sf_prop, of_cands))
        return out

    def fetch_mol_tensors(self, pids: np.ndarray, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        raw_fp = np.asarray(self.pool_fp[pids])
        fp_u = np.unpackbits(raw_fp, axis=1)[:, :10226].astype(np.float32)
        desc = np.asarray(self.pool_desc_std[pids], dtype=np.float32)
        return (
            torch.from_numpy(fp_u).to(device, non_blocking=True),
            torch.from_numpy(desc).to(device, non_blocking=True),
        )


def pack_bags_to_padded(E_flat: torch.Tensor, items: list[dict], bag_slices: list[tuple[int, int]], device: str):
    B = len(bag_slices)
    S_max = max(e - s for s, e in bag_slices)
    d = E_flat.shape[-1]
    E_pad = torch.zeros((B, S_max, d), dtype=E_flat.dtype, device=device)
    bmask = torch.zeros((B, S_max), dtype=torch.bool, device=device)
    ce_pad = torch.zeros((B, S_max), dtype=torch.float32, device=device)
    cek_pad = torch.zeros((B, S_max), dtype=torch.float32, device=device)
    mode_pad = torch.ones((B, S_max), dtype=torch.float32, device=device)
    im_pad = torch.zeros((B, S_max), dtype=torch.float32, device=device)
    for bi, (s, e) in enumerate(bag_slices):
        L = e - s
        E_pad[bi, :L] = E_flat[s:e]
        bmask[bi, :L] = True
        for j in range(L):
            it = items[s + j]
            ce_pad[bi, j] = it["ce"]
            cek_pad[bi, j] = it["ce_known"]
            mode_pad[bi, j] = it["mode"]
            im_pad[bi, j] = it.get("is_merged", 0.0)
    return E_pad, bmask, ce_pad, cek_pad, mode_pad, im_pad


@torch.inference_mode()
def evaluate_live_val(model: S34DreamsCEIsoX, d2_model, dm_mod, fpnet_mod, merge_fn, data: S34MultiCEDataV2, device: str) -> dict:
    model.eval()
    res = {}
    all_mrr = []
    for dom, bags in data.val_bags.items():
        mrrs = []
        for i0 in range(0, len(bags), 64):
            sub = bags[i0 : i0 + 64]
            items, slices, pos_pids = [], [], []
            for spec_ids, pid in sub:
                st = len(items)
                items.extend(data.build_bag_items(spec_ids, fpnet_mod, merge_fn, n_peaks=100, aug=False))
                slices.append((st, len(items)))
                pos_pids.append(pid)

            inp = fpnet_mod.collate(items, device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                H, rp = extract_dreams_tokens(d2_model, dm_mod, inp)
            ce_t = torch.tensor([x["ce"] for x in items], device=device)
            cek_t = torch.tensor([x["ce_known"] for x in items], device=device)
            mode_t = torch.tensor([x["mode"] for x in items], device=device)
            ad_t = torch.tensor([x["adduct_ix"] for x in items], dtype=torch.long, device=device)
            prec_t = torch.tensor([x["prec"] for x in items], device=device)
            nm_t = torch.tensor([x["n_merged"] for x in items], device=device)
            im_t = torch.tensor([x["is_merged"] for x in items], device=device)

            E_flat = model.encode_single_spectra(H, rp, ce_t, cek_t, mode_t, ad_t, prec_t, nm_t, im_t)
            E_pad, bmask, ce_p, cek_p, mode_p, im_p = pack_bags_to_padded(E_flat, items, slices, device)
            bag = model.aggregate_trajectory(E_pad, bmask, ce_p, cek_p, mode_p, im_p)

            for bi, pid in enumerate(pos_pids):
                mass = data.pmass[pid]
                tol = max(mass * 10.0 * 1e-6, 0.003)
                lo = int(np.searchsorted(data.clean_mass, mass - tol, side="left"))
                hi = int(np.searchsorted(data.clean_mass, mass + tol, side="right"))
                negs = data.clean_pids[lo:hi]
                if len(negs) > 99:
                    step = max(1, len(negs) // 99)
                    negs = negs[::step][:99]
                cands = np.concatenate([[pid], negs])
                fp_c, desc_c = data.fetch_mol_tensors(cands, device)
                M_c = model.encode_mol(fp_c, desc_c).unsqueeze(0)
                sc, _, _, _ = model.score_bag_and_ce(bag[bi : bi + 1], E_pad[bi : bi + 1], bmask[bi : bi + 1], M_c)
                s_np = sc[0].cpu().numpy()
                rk = int((s_np[1:] >= s_np[0]).sum()) + 1
                mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        mu = float(np.mean(mrrs)) if mrrs else 0.0
        res[dom] = round(mu, 5)
        all_mrr.append(mu)
    res["macro"] = round(float(np.mean(all_mrr)), 5)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--semihard_start", type=int, default=400)
    ap.add_argument("--exclude_scafs", action="store_true")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--stage2_init", type=str, default="")
    ap.add_argument("--lr_backbone", type=float, default=7.5e-6)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda"

    data = S34MultiCEDataV2(seed=args.seed, K=63, ppm=10.0, max_groups=6, exclude_scafs=args.exclude_scafs)
    assert sha256_file(D2_PT) == EXPECTED_D2_SHA256

    with _isolated_v4_casmi(V4CODE):
        from casmi import dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra
        d2_model = dm.load_dreams_fp(str(D2_PT), device=device)
        fpnet.apply_dreams_recipe(d2_model, torch.bfloat16)

        stage2 = bool(args.stage2_init)
        if not stage2:
            d2_model.eval()
            for p in d2_model.parameters():
                p.requires_grad_(False)
            model = S34DreamsCEIsoX(v2_d2_residual=True).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        else:
            ck0 = torch.load(args.stage2_init, map_location="cpu", weights_only=False)
            model = S34DreamsCEIsoX(**ck0["model_cfg"]).to(device)
            model.load_state_dict(ck0["model_ema"], strict=True)
            for p in d2_model.parameters():
                p.requires_grad_(False)
            pg = d2_model.param_groups()
            bb_params = []
            for gname in ("backbone_L5", "backbone_L6", "backbone_norm"):
                for _, p in pg.get(gname, []):
                    p.requires_grad_(True)
                    bb_params.append(p)
            d2_model.train()
            print(f"[Stage-2] Unfroze L5+L6+norm: {sum(p.numel() for p in bb_params)/1e6:.2f}M params @ lr={args.lr_backbone}", flush=True)
            opt = torch.optim.AdamW([
                {"params": list(model.parameters()), "lr": args.lr, "weight_decay": args.wd},
                {"params": bb_params, "lr": args.lr_backbone, "weight_decay": 0.01},
            ])

        model_ema = copy.deepcopy(model).eval()
        for p in model_ema.parameters():
            p.requires_grad_(False)

        def lr_mult(step: int) -> float:
            if step < args.warmup:
                return float(step + 1) / max(1, args.warmup)
            prog = float(step - args.warmup) / max(1, args.steps - args.warmup)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)

        t_start = time.time()
        best_macro = -1.0
        history = []
        ema_decay = 0.999

        print(f"\n[TRAIN V2 START] seed={args.seed} steps={args.steps} B={args.batch_size} lr={args.lr} stage2={stage2} exclude_scafs={args.exclude_scafs}", flush=True)
        for step in range(1, args.steps + 1):
            model.train()
            if stage2:
                d2_model.train()
            else:
                d2_model.eval()

            items, bag_slices, pos_pids = data.sample_batch_bags(args.batch_size, fpnet, merge_spectra, n_peaks=100)
            inp = fpnet.collate(items, device)

            if stage2:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    H, rp = extract_dreams_tokens(d2_model, dm, inp)
            else:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    H, rp = extract_dreams_tokens(d2_model, dm, inp)

            ce_t = torch.tensor([x["ce"] for x in items], device=device)
            cek_t = torch.tensor([x["ce_known"] for x in items], device=device)
            mode_t = torch.tensor([x["mode"] for x in items], device=device)
            ad_t = torch.tensor([x["adduct_ix"] for x in items], dtype=torch.long, device=device)
            prec_t = torch.tensor([x["prec"] for x in items], device=device)
            nm_t = torch.tensor([x["n_merged"] for x in items], device=device)
            im_t = torch.tensor([x["is_merged"] for x in items], device=device)

            E_flat = model.encode_single_spectra(H, rp, ce_t, cek_t, mode_t, ad_t, prec_t, nm_t, im_t)
            E_pad, bmask, ce_p, cek_p, mode_p, im_p = pack_bags_to_padded(E_flat, items, bag_slices, device)
            bag = model.aggregate_trajectory(E_pad, bmask, ce_p, cek_p, mode_p, im_p)

            props = data.sample_negative_proposals(pos_pids, n_sf_uni=24, n_sf_prop=128, n_of=15)
            use_sh = step >= args.semihard_start
            cand_pids_mat = np.empty((args.batch_size, 1 + data.K), dtype=np.int64)
            is_sf_neg = np.zeros((args.batch_size, data.K), dtype=bool)

            if use_sh:
                all_prop_pids, prop_slices = [], []
                for _, sf_prop, _ in props:
                    st_i = len(all_prop_pids)
                    if len(sf_prop) > 0:
                        all_prop_pids.extend(sf_prop.tolist())
                    prop_slices.append((st_i, len(all_prop_pids)))
                if all_prop_pids:
                    with torch.no_grad():
                        u_pids, inv_idx = np.unique(np.asarray(all_prop_pids, dtype=np.int64), return_inverse=True)
                        fp_u, desc_u = data.fetch_mol_tensors(u_pids, device)
                        M_u = model.encode_mol(fp_u, desc_u)
                        M_all_prop = M_u[torch.from_numpy(inv_idx).to(device)]
                        bag_det = bag.detach()
                else:
                    M_all_prop = None

            N_clean = len(data.clean_pids)
            for bi, (sf_uni, sf_prop, of_c) in enumerate(props):
                pp = int(pos_pids[bi])
                cand_pids_mat[bi, 0] = pp
                picked_sf = list(sf_uni.tolist())
                need_sh = 48 - len(picked_sf)
                if len(sf_prop) > 0 and need_sh > 0:
                    if use_sh and M_all_prop is not None:
                        p0, p1 = prop_slices[bi]
                        if p1 > p0:
                            sims = (bag_det[bi : bi + 1] @ M_all_prop[p0:p1].T).squeeze(0).cpu().numpy()
                            picked_sf.extend(sf_prop[np.argsort(-sims)[:need_sh]].tolist())
                    else:
                        picked_sf.extend(sf_prop[:need_sh].tolist())
                n_sf_actual = len(picked_sf)
                negs = picked_sf + of_c.tolist()
                if len(negs) < data.K:
                    need = data.K - len(negs)
                    extra = data.clean_pids[data.rng.integers(0, N_clean, size=need * 3)]
                    pk_id, prd_id = data.pid_k_id[pp], data.pid_rd_id[pp]
                    extra = extra[(data.pid_k_id[extra] != pk_id) & (data.pid_rd_id[extra] != prd_id)]
                    negs.extend(extra[:need].tolist())
                cand_pids_mat[bi, 1:] = negs[: data.K]
                is_sf_neg[bi, : min(n_sf_actual, data.K)] = True

            flat_pids = cand_pids_mat.reshape(-1)
            u_pids, inv_idx = np.unique(flat_pids, return_inverse=True)
            fp_u, desc_u = data.fetch_mol_tensors(u_pids, device)
            M_u = model.encode_mol(fp_u, desc_u)
            M_cand = M_u[torch.from_numpy(inv_idx).to(device)].view(args.batch_size, 1 + data.K, -1)

            score, s_bag, s_ce, s_t = model.score_bag_and_ce(bag, E_pad, bmask, M_cand)
            tau = model.scale()
            targets = torch.zeros(args.batch_size, dtype=torch.long, device=device)

            L_score = F.cross_entropy(score * tau, targets)
            L_bag = F.cross_entropy(s_bag * tau, targets)
            valid_idx = bmask.view(-1)
            s_t_flat = s_t.view(-1, 1 + data.K)[valid_idx]
            L_ce_aux = F.cross_entropy(s_t_flat * tau, torch.zeros(s_t_flat.shape[0], dtype=torch.long, device=device))
            L_robust_ce = F.cross_entropy(s_ce * tau, targets)

            M_pos = M_cand[:, 0, :]
            ib_logits = (bag @ M_pos.T) * tau
            k_ids = torch.from_numpy(data.pid_k_id[pos_pids]).to(device)
            rd_ids = torch.from_numpy(data.pid_rd_id[pos_pids]).to(device)
            eye = torch.eye(args.batch_size, dtype=torch.bool, device=device)
            dup = ((k_ids[:, None] == k_ids[None, :]) | (rd_ids[:, None] == rd_ids[None, :])) & (~eye)
            ib_logits = ib_logits.masked_fill(dup, -1e9)
            L_in_batch = F.cross_entropy(ib_logits, torch.arange(args.batch_size, device=device))

            sf_mask_t = torch.from_numpy(is_sf_neg).to(device)
            has_sf = sf_mask_t.any(dim=1)
            if has_sf.any():
                neg_s = score[:, 1:].masked_fill(~sf_mask_t, -1e9)
                L_sf_margin = F.softplus(0.15 - score[:, 0] + neg_s.max(dim=1).values)[has_sf].mean()
            else:
                L_sf_margin = torch.tensor(0.0, device=device)

            loss = 0.60 * L_score + 0.50 * L_bag + 0.35 * L_ce_aux + 0.25 * L_robust_ce + 0.20 * L_in_batch + 0.15 * L_sf_margin

            if stage2:
                real_f = rp.float().unsqueeze(-1)
                mean_h = (H[:, 1:, :].float() * real_f).sum(1) / real_f.sum(1).clamp(min=1.0)
                z_d2 = d2_model.head(torch.cat([H[:, 0, :].float(), mean_h], dim=-1))
                spec_pos_pids = np.empty(len(items), dtype=np.int64)
                for bi, (s, e) in enumerate(bag_slices):
                    spec_pos_pids[s:e] = pos_pids[bi]
                fp_sp = torch.from_numpy(np.unpackbits(np.asarray(data.pool_fp[spec_pos_pids]), axis=1)[:, :10226].astype(np.float32)).to(device)
                loss = loss + 0.10 * F.binary_cross_entropy_with_logits(z_d2, fp_sp)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if stage2:
                torch.nn.utils.clip_grad_norm_(bb_params, 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                d_cur = min(ema_decay, (1.0 + step) / (10.0 + step))
                for p_e, p in zip(model_ema.parameters(), model.parameters()):
                    p_e.mul_(d_cur).add_(p, alpha=1.0 - d_cur)

            if step % 200 == 0 or step == 1:
                dt = time.time() - t_start
                print(
                    f"[step {step:5d}/{args.steps}] loss={loss.item():.4f} "
                    f"(sc={L_score.item():.3f} bag={L_bag.item():.3f} ce={L_ce_aux.item():.3f} "
                    f"ib={L_in_batch.item():.3f} sfm={L_sf_margin.item():.3f}) "
                    f"tau={tau.item():.1f} lr={sched.get_last_lr()[0]:.2e} t={dt:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == args.steps:
                val_res = evaluate_live_val(model_ema, d2_model, dm, fpnet, merge_spectra, data, device)
                history.append(dict(step=step, elapsed_s=round(time.time() - t_start, 1), loss=round(loss.item(), 4), val=val_res))
                print(f"  >>> [VAL step {step}] {val_res}", flush=True)

                ckpt = dict(
                    step=step, seed=args.seed, stage2=stage2, exclude_scafs=args.exclude_scafs,
                    model_cfg=model.cfg,
                    model_ema={k: v.half().cpu() for k, v in model_ema.state_dict().items()},
                    desc_mu=data.desc_mu, desc_sd=data.desc_sd,
                    zero_leak_registry_sha=data.reg_sha, val=val_res,
                )
                if stage2:
                    ckpt["d2_delta_fp16"] = {n: p.detach().half().cpu() for n, p in d2_model.named_parameters() if p.requires_grad}
                torch.save(ckpt, out_dir / f"step_{step}.pt")
                if val_res["macro"] > best_macro:
                    best_macro = val_res["macro"]
                    torch.save(ckpt, out_dir / "best.pt")

        (out_dir / "train_history.json").write_text(json.dumps(dict(args=vars(args), best_macro=best_macro, history=history), indent=2))
        print(f"\n[TRAIN V2 DONE] best_live_val_macro={best_macro:.5f} | saved -> {out_dir / 'best.pt'} ({time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
