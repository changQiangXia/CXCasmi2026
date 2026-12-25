#!/usr/bin/env python3
"""DreamsNX Trainer (Codex Round-6 Architecture & Hygiene Spec):
Frozen-D2 (Stage 1) + Optional Top-2-Layer Unfreeze (Stage 2) Nonlinear Isomer Adapter.

Architecture:
  - Backbone: dreamsfp_d2.pt (DreaMS 7x1024, 100 peaks, EMA weights, return_emb=True -> 2048-d pooled emb).
    * Stage 1: backbone 100% FROZEN in .eval() mode (zero catastrophic forgetting, zero extra Kaggle backbone pass!).
    * Stage 2 (optional): unfreeze ONLY backbone L5, L6, final norm at lr=5e-6 + 0.10*BCE + 0.25*rank anti-drift.
  - Spectrum Adapter (sproj): LayerNorm(2048) -> Linear(2048,1024) -> GELU -> Dropout(0.1) -> Linear(1024,512) -> L2 norm (FP32).
  - Element Aux Head: Linear(512, 10) -> 0.05 * SmoothL1 (FP32).
  - Molecule Tower (tower): Linear(10226,1024) -> GELU -> Dropout(0.1) -> 2x PreLNResBlock(1024, drop=0.1)
    -> LayerNorm(1024) -> Linear(1024,512) -> L2 norm (FP32). Pure matrix-mult on packed fp_bits (no BatchNorm, no live RDKit).
  - Loss (FP32): 1.0 * hard_InfoNCE(pos + 63 clean negs) + 0.25 * in_batch_InfoNCE(masking identical key/key_rdkit) + 0.05 * elem_SmoothL1.

Non-Negotiable Hygiene:
  - Excludes ALL D2 holdout keys (np, nplib, syn, plusk, twin = 5,347 mols) on BOTH stored `key` AND RDKit `key_rdkit`
    from positives, negatives, and fallback decoys (startup hard-assert = 0!).
  - Deduplicates clean negative pool to 1 representative per `key_rdkit` and `key`.
  - Excludes ALL dimer/multimer adducts (`2M`/`3M`) from contrastive training.
  - Curriculum: exact same-formula clean isomer share ramps 0.25 -> 0.50 over first 3,000 steps; remaining negatives
    are clean other-formula +-10 ppm pool isomers.
  - Structure-balanced sampling: 50/50 positive/negative polarity, single-source (`lib==0` E180) capped <= 40% per batch,
    merge_p=0.5 (up to 8 spectra per polarity group).
  - Live validation uses ONLY `D2_holdout \\ Fold0_holdout` (NEVER peeks at `D2_holdout ∩ Fold0_holdout`, NP250, or SEALED_20!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
D2_SPLIT = INTEL_DIR / "d2/cache/split.parquet"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
POOL_RDKIT_P = INTEL_DIR / "scout/c3/pool_keys_rdkit.parquet"
ELEMS = ["C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"]

sys.path.insert(0, str(V4CODE))


class PreLNResBlock(nn.Module):
    def __init__(self, d: int = 1024, drop: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(self.ln(x))))
        h = self.drop(self.fc2(h))
        return x + h


class DreamsNXAdapter(nn.Module):
    """Standalone nonlinear isomer adapter sitting on top of DreamsFP's 2048-d pooled spectrum emb."""

    def __init__(self, nbits: int = 10226, spec_dim: int = 2048, hidden: int = 1024, emb: int = 512, drop: float = 0.1):
        super().__init__()
        self.nbits = nbits
        self.spec_dim = spec_dim
        self.hidden = hidden
        self.emb_dim = emb
        self.drop_p = drop

        self.sproj = nn.Sequential(
            nn.LayerNorm(spec_dim),
            nn.Linear(spec_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, emb),
        )
        self.el_head = nn.Linear(emb, len(ELEMS))
        self.mol_in = nn.Sequential(
            nn.Linear(nbits, hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.mol_b1 = PreLNResBlock(hidden, drop)
        self.mol_b2 = PreLNResBlock(hidden, drop)
        self.mol_out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, emb),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_spec(self, emb2048: torch.Tensor):
        h = self.sproj(emb2048.float())
        el = self.el_head(h)
        s = F.normalize(h, dim=-1)
        return s, el

    def encode_mol(self, bits: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(bits)
        h = self.mol_b1(h)
        h = self.mol_b2(h)
        h = self.mol_out(h)
        return F.normalize(h.float(), dim=-1)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.float().exp().clamp(max=100.0)


def load_dreams_nx_adapter(ckpt_path: Path, device: str = "cuda") -> DreamsNXAdapter:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["adapter_cfg"]
    m = DreamsNXAdapter(**cfg)
    m.load_state_dict(ck["adapter"])
    return m.to(device).eval()


# ==============================================================================
# Clean Data & Curriculum Negative Sampler
# ==============================================================================
class CleanDreamsNXData:
    def __init__(self, seed: int = 42, K: int = 63, ppm: float = 10.0, e180_cap: float = 0.40):
        from casmi import chem, fpnet6 as fpnet
        from casmi.spectra import merge_spectra
        self._fpnet = fpnet
        self._merge = merge_spectra
        self.K = K
        self.ppm = ppm
        self.e180_cap = e180_cap
        self.rng = np.random.default_rng(seed)

        self.off = np.load(SPEC_DIR / "spec_off.npy", mmap_mode="r")
        self.mz = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
        meta = pd.read_parquet(
            SPEC_DIR / "spec_meta.parquet",
            columns=["sid", "adduct", "adduct_ix", "mode", "precursor_mz", "ce_mean", "ce_n", "lib"],
        )
        self.sid = meta["sid"].values.astype(np.int64)
        self.adduct = meta["adduct_ix"].values.astype(np.int64)
        self.mode = meta["mode"].values.astype(np.int64)
        self.prec = meta["precursor_mz"].values.astype(np.float64)
        self.ce = meta["ce_mean"].values.astype(np.float64)
        self.ce_n = meta["ce_n"].values.astype(np.int64)
        self.lib = meta["lib"].values.astype(np.int64)
        ad_str = meta["adduct"].astype(str).values
        is_dimer = np.array([("2M" in a or "3M" in a) for a in ad_str], dtype=bool)

        # Load pool + RDKit keys for air-tight dedup & holdout exclusion
        pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass", "formula"])
        pk_rd = pd.read_parquet(POOL_RDKIT_P, columns=["key", "key_rdkit"])
        assert len(pool) == len(pk_rd)
        self.pmass = pool["mass"].values.astype(np.float64)
        self.pform = pool["formula"].fillna("").astype(str).values
        self.pkey = pool["key"].astype(str).values
        self.pkey_rd = pk_rd["key_rdkit"].fillna(pool["key"]).astype(str).values

        # Assign dense integer identity IDs for in-batch collision masking (both key and key_rdkit!)
        # Union-find / map key_rdkit (primary canonical) + key
        uniq_rd = {k: i for i, k in enumerate(pd.unique(self.pkey_rd))}
        self.pid_rd_id = np.array([uniq_rd[k] for k in self.pkey_rd], dtype=np.int64)
        uniq_k = {k: i for i, k in enumerate(pd.unique(self.pkey))}
        self.pid_k_id = np.array([uniq_k[k] for k in self.pkey], dtype=np.int64)

        k2p = dict(zip(self.pkey, np.arange(len(pool))))
        st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
        self.sid2pid = np.full(int(st["sid"].max()) + 1, -1, dtype=np.int64)
        for s_i, k_s in zip(st["sid"].values.astype(np.int64), st["key"].astype(str).values):
            self.sid2pid[s_i] = k2p.get(k_s, -1)

        # Holdout sets: ALL 5 D2 holdout domains (np, nplib, syn, plusk, twin) — O(N) Python set lookup!
        sp_d2 = pd.read_parquet(D2_SPLIT)
        sp_f0 = pd.read_parquet(F0_SPLIT)
        hold_d2 = sp_d2[sp_d2["fold"] != "train"]
        hold_keys = set(hold_d2["key"].astype(str)) | set(hold_d2["inchikey14"].astype(str))
        # Also include RDKit keys of any pool entry matching hold_keys!
        pool_is_hold = np.array([(k in hold_keys) or (kr in hold_keys) for k, kr in zip(self.pkey, self.pkey_rd)], dtype=bool)
        hold_keys_expanded = hold_keys | set(self.pkey_rd[pool_is_hold]) | set(self.pkey[pool_is_hold])
        self.pool_is_hold = np.array([(k in hold_keys_expanded) or (kr in hold_keys_expanded) for k, kr in zip(self.pkey, self.pkey_rd)], dtype=bool)

        # Deduplicate clean pool negatives: 1 representative per (key_rdkit) AND per (key), strictly NOT holdout!
        seen_k, seen_rd = set(), set()
        clean_mask = np.zeros(len(pool), dtype=bool)
        for pid in range(len(pool)):
            if self.pool_is_hold[pid]:
                continue
            k, kr = self.pkey[pid], self.pkey_rd[pid]
            if k in seen_k or kr in seen_rd:
                continue
            seen_k.add(k)
            seen_rd.add(kr)
            clean_mask[pid] = True
        self.clean_pids = np.where(clean_mask)[0].astype(np.int64)
        self.clean_mass = self.pmass[self.clean_pids]
        self.clean_form = self.pform[self.clean_pids]
        assert not self.pool_is_hold[self.clean_pids].any(), "Holdout leaked into clean_pids!"

        # Build exact same-formula index over clean_pids ONLY (O(1) lookup per formula!)
        form_to_list: dict[str, list[int]] = {}
        for cp in self.clean_pids:
            f = self.pform[cp]
            if f:
                form_to_list.setdefault(f, []).append(int(cp))
        self.form_arr = {f: np.asarray(v, dtype=np.int64) for f, v in form_to_list.items() if len(v) >= 2}

        # Precompute +-10ppm clean pool index bounds in clean_mass (which is already sorted because pmass is sorted!)
        assert np.all(np.diff(self.clean_mass) >= -1e-12), "clean_mass must be sorted!"

        # Element targets (log1p counts) — cached over unique formulas (~116k instead of 710k)
        f_el_cache: dict[str, np.ndarray] = {}
        for f in pd.unique(self.pform):
            v = np.zeros(len(ELEMS), np.float32)
            c = chem.parse_formula(f)
            if c:
                for j, e in enumerate(ELEMS):
                    v[j] = c.get(e, 0)
            f_el_cache[f] = np.log1p(v)
        el = np.stack([f_el_cache[f] for f in self.pform], axis=0)
        self.elem = torch.from_numpy(el)
        self.nbits = int(np.load(POOL_DIR / "fp_bits.npy").shape[0])

        # Build training spectra & structure-balanced (sid, mode) groups:
        # Exclude ALL holdout structures AND ALL dimer/multimer spectra!
        max_sid = int(max(self.sid.max(), st["sid"].max())) + 1
        sid_is_hold = np.zeros(max_sid, dtype=bool)
        sid_is_hold[hold_d2["sid"].values.astype(np.int64)] = True
        sid_ok = (~sid_is_hold[self.sid]) & (self.sid2pid[self.sid] >= 0)
        pid_of_spec = np.where(self.sid2pid[self.sid] >= 0, self.sid2pid[self.sid], 0)
        sid_ok &= (~self.pool_is_hold[pid_of_spec])
        tr_ok = sid_ok & (~is_dimer)
        self.tr = np.where(tr_ok)[0].astype(np.int64)

        # Group training spectra by (sid, mode)
        gkey = self.sid[self.tr] * 2 + (self.mode[self.tr] > 0)
        order = np.argsort(gkey, kind="mergesort")
        tr_sorted = self.tr[order]
        ks = gkey[order]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        starts = np.concatenate([[0], bounds])
        ends = np.concatenate([bounds, [len(ks)]])
        self.grp_specs = tr_sorted
        self.gs = starts
        self.ge = ends
        # Classify each group into 4 buckets vectorized!
        rep_i = tr_sorted[starts]
        g_mode = self.mode[rep_i]
        is_e180_spec = (self.lib[tr_sorted] == 0).astype(np.int8)
        g_is_e180 = (np.minimum.reduceat(is_e180_spec, starts) == 1)
        self.b_pos_e180 = np.where((g_mode > 0) & g_is_e180)[0]
        self.b_pos_other = np.where((g_mode > 0) & (~g_is_e180))[0]
        self.b_neg_e180 = np.where((g_mode < 0) & g_is_e180)[0]
        self.b_neg_other = np.where((g_mode < 0) & (~g_is_e180))[0]

        # Hard startup hygiene assertions!
        tr_pids = np.unique(self.sid2pid[self.sid[self.tr]])
        assert not self.pool_is_hold[tr_pids].any(), "FATAL: holdout structure in training positives!"
        assert not is_dimer[self.tr].any(), "FATAL: dimer spectrum in training set!"

        # Build LIVE VALIDATION sets strictly from (D2_holdout \ Fold0_holdout) — NEVER touches NP250 or Fold0_hold!
        f0_hold_keys = set(sp_f0["key"].astype(str))
        val_df = hold_d2[~hold_d2["key"].astype(str).isin(f0_hold_keys)]
        self.val_sets = {}
        rng_v = np.random.default_rng(20261206)
        for dom, cap in (("nplib", 800), ("syn", 500), ("plusk", 300), ("twin", 120)):
            dsids = set(val_df.loc[val_df["fold"] == dom, "sid"].values.astype(np.int64))
            vmask = np.isin(self.sid, list(dsids)) & (self.sid2pid[self.sid] >= 0) & (~is_dimer)
            vg = {}
            for idx in np.where(vmask)[0]:
                vg.setdefault((int(self.sid[idx]), int(self.mode[idx])), []).append(int(idx))
            gks = sorted(vg)
            if len(gks) > cap:
                sel = sorted(rng_v.choice(len(gks), cap, replace=False))
                gks = [gks[j] for j in sel]
            self.val_sets[dom] = [(vg[gk][:8], int(self.sid2pid[gk[0]])) for gk in gks]

        print(
            f"[CleanData] tr_specs={len(self.tr):,} (dimers removed={int(is_dimer.sum()):,}), "
            f"tr_structs={len(tr_pids):,}, clean_neg_pool={len(self.clean_pids):,} "
            f"(holdout_excluded={int(self.pool_is_hold.sum()):,}), forms>=2={len(self.form_arr):,}",
            flush=True,
        )
        print(
            f"[CleanData] buckets: pos_e180={len(self.b_pos_e180):,} pos_other={len(self.b_pos_other):,} "
            f"neg_e180={len(self.b_neg_e180):,} neg_other={len(self.b_neg_other):,}",
            flush=True,
        )
        print(
            f"[CleanData] LIVE VAL (strictly D2_hold \\ Fold0_hold, zero NP/lockbox peek): "
            + str({k: len(v) for k, v in self.val_sets.items()}),
            flush=True,
        )

    def sample_group_ids(self, B: int) -> np.ndarray:
        """50/50 pos/neg polarity, e180 capped <= e180_cap (40%) per batch, structure-group uniform."""
        n_pos = B // 2
        n_neg = B - n_pos
        n_pe = int(round(n_pos * self.e180_cap))
        n_po = n_pos - n_pe
        n_ne = int(round(n_neg * self.e180_cap))
        n_no = n_neg - n_ne
        gids = np.concatenate([
            self.rng.choice(self.b_pos_e180, size=n_pe, replace=False),
            self.rng.choice(self.b_pos_other, size=n_po, replace=False),
            self.rng.choice(self.b_neg_e180, size=n_ne, replace=False),
            self.rng.choice(self.b_neg_other, size=n_no, replace=False),
        ])
        self.rng.shuffle(gids)
        return gids

    def item_from_group(self, g: int, merge_p: float = 0.5, aug: bool = True):
        members = self.grp_specs[self.gs[g] : self.ge[g]]
        if len(members) > 1 and self.rng.random() < merge_p:
            n = int(self.rng.integers(2, min(8, len(members)) + 1))
            idxs = self.rng.choice(members, size=n, replace=False)
        else:
            idxs = [int(members[int(self.rng.integers(0, len(members)))])]

        i0 = int(idxs[0])
        if len(idxs) == 1:
            mz = self.mz[self.off[i0] : self.off[i0 + 1]].astype(np.float64)
            it = self.it[self.off[i0] : self.off[i0 + 1]].astype(np.float64)
            ce = self.ce[i0]
            nm = max(1, int(self.ce_n[i0]))
        else:
            mz, it = self._merge([
                (self.mz[self.off[int(j)] : self.off[int(j) + 1]].astype(np.float64),
                 self.it[self.off[int(j)] : self.off[int(j) + 1]].astype(np.float64))
                for j in idxs
            ])
            ces = self.ce[idxs]
            ces = ces[~np.isnan(ces)]
            ce = float(ces.mean()) if len(ces) else np.nan
            nm = int(sum(max(1, int(self.ce_n[int(j)])) for j in idxs))

        prec = float(self.prec[i0])
        ce_known = 0.0 if np.isnan(ce) else 1.0
        if aug:
            if len(mz) > 4:
                keep = self.rng.random(len(mz)) > self.rng.uniform(0.0, 0.30)
                if keep.sum() >= 3:
                    mz, it = mz[keep], it[keep]
            it = it * np.exp(self.rng.normal(0.0, 0.25, size=len(it)))
            mz = mz * (1.0 + self.rng.normal(0.0, 4e-6, size=len(mz)))
            if ce_known > 0 and self.rng.random() < 0.10:
                ce_known = 0.0
        pm, pi = self._fpnet.prep_peaks(mz, it, prec)
        pos_pid = int(self.sid2pid[self.sid[i0]])
        return dict(
            mz=pm, it=pi, prec=prec, adduct_ix=int(self.adduct[i0]),
            ce=0.0 if np.isnan(ce) else float(ce), ce_known=ce_known,
            n_merged=min(nm, 8), mode=float(self.mode[i0]),
        ), pos_pid

    def sample_hard_negatives(self, pos: np.ndarray, sf_frac: float) -> np.ndarray:
        """Sample K=63 clean negatives per positive:
        up to int(round(K * sf_frac)) exact same-formula clean isomers,
        remaining from clean other-formula +-10 ppm isomers (clean fallback if small window).
        NEVER draws holdout structures or key/key_rdkit duplicates of pos!
        """
        B = len(pos)
        K = self.K
        n_sf_target = int(round(K * sf_frac))
        out = np.empty((B, K), dtype=np.int64)
        n_clean = len(self.clean_pids)

        for r in range(B):
            p = int(pos[r])
            p_rd = self.pid_rd_id[p]
            p_k = self.pid_k_id[p]
            f = self.pform[p]
            chosen = []

            # 1. Exact same-formula clean isomers
            fpool = self.form_arr.get(f)
            if fpool is not None and n_sf_target > 0:
                valid = fpool[(self.pid_rd_id[fpool] != p_rd) & (self.pid_k_id[fpool] != p_k)]
                nv = len(valid)
                if nv > 0:
                    take = min(n_sf_target, nv)
                    if take == nv:
                        chosen.append(valid)
                    else:
                        chosen.append(self.rng.choice(valid, size=take, replace=False))

            n_have = sum(len(c) for c in chosen)
            rem = K - n_have

            # 2. Other-formula +-10 ppm clean pool isomers
            if rem > 0:
                m = self.pmass[p]
                tol = m * self.ppm * 1e-6
                lo = int(np.searchsorted(self.clean_mass, m - tol, "left"))
                hi = int(np.searchsorted(self.clean_mass, m + tol, "right"))
                if hi > lo:
                    win = self.clean_pids[lo:hi]
                    # Exclude pos (key/key_rdkit) AND prefer other-formula if already drew same-formula
                    wmask = (self.pid_rd_id[win] != p_rd) & (self.pid_k_id[win] != p_k)
                    if n_have > 0:
                        wmask_other = wmask & (self.pform[win] != f)
                        win_use = win[wmask_other] if wmask_other.sum() >= min(rem, 4) else win[wmask]
                    else:
                        win_use = win[wmask]
                    nw = len(win_use)
                    if nw > 0:
                        if nw >= rem:
                            chosen.append(self.rng.choice(win_use, size=rem, replace=False))
                        else:
                            # Take all available +-10 ppm clean isomers; top up remaining with random clean decoys
                            chosen.append(win_use)

            n_have = sum(len(c) for c in chosen)
            rem = K - n_have
            if rem > 0:
                # Deterministic clean fallback (never holdout, never pos)
                fb = self.clean_pids[self.rng.integers(0, n_clean, size=rem + 8)]
                fb = fb[(self.pid_rd_id[fb] != p_rd) & (self.pid_k_id[fb] != p_k)][:rem]
                if len(fb) < rem:
                    fb = np.pad(fb, (0, rem - len(fb)), mode="wrap")
                chosen.append(fb)

            row = np.concatenate(chosen)[:K]
            out[r] = row
        return out


_G = {}


def _worker_fn(wid: int, q: mp.Queue, bs: int, merge_p: float, step_counter: mp.Value, ramp_steps: int, base_seed: int):
    torch.set_num_threads(1)
    D: CleanDreamsNXData = _G["D"]
    D.rng = np.random.default_rng(base_seed * 100 + wid + 17)
    fpnet = D._fpnet
    while True:
        st = int(step_counter.value)
        sf_frac = 0.25 + 0.25 * min(1.0, st / max(1, ramp_steps))
        gids = D.sample_group_ids(bs)
        items, pos_l = [], []
        for g in gids:
            it, pp = D.item_from_group(int(g), merge_p=merge_p, aug=True)
            items.append(it)
            pos_l.append(pp)
        pos = np.asarray(pos_l, dtype=np.int64)
        negs = D.sample_hard_negatives(pos, sf_frac=sf_frac)
        arrs = tuple(t.numpy() for t in fpnet.collate(items, "cpu"))
        q.put((arrs, pos, negs, float(sf_frac)))


def znorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-9 else 1.0)


@torch.no_grad()
def evaluate_live(d2_model, adapter, D: CleanDreamsNXData, PFP_gpu: torch.Tensor, fpnet, bs: int = 128):
    """Evaluate strictly on (D2_holdout \\ Fold0_holdout) — zero NP250/lockbox peek!"""
    d2_model.eval()
    adapter.eval()
    res = {}
    for dom, entries in D.val_sets.items():
        rk_d2, rk_dnx, rk_f05, rk_f10 = [], [], [], []
        corrs = []
        for s in range(0, len(entries), bs):
            chunk = entries[s : s + bs]
            items = []
            for idxs, _ in chunk:
                i0 = idxs[0]
                if len(idxs) == 1:
                    mz = D.mz[D.off[i0] : D.off[i0 + 1]].astype(np.float64)
                    it = D.it[D.off[i0] : D.off[i0 + 1]].astype(np.float64)
                    ce = D.ce[i0]
                    nm = max(1, int(D.ce_n[i0]))
                else:
                    mz, it = D._merge([
                        (D.mz[D.off[j] : D.off[j + 1]].astype(np.float64),
                         D.it[D.off[j] : D.off[j + 1]].astype(np.float64))
                        for j in idxs
                    ])
                    ces = D.ce[idxs]
                    ces = ces[~np.isnan(ces)]
                    ce = float(ces.mean()) if len(ces) else np.nan
                    nm = int(sum(max(1, int(D.ce_n[j])) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, float(D.prec[i0]))
                items.append(dict(
                    mz=pm, it=pi, prec=float(D.prec[i0]), adduct_ix=int(D.adduct[i0]),
                    ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                    n_merged=min(nm, 8), mode=float(D.mode[i0]),
                ))
            inp = fpnet.collate(items, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z, _, emb = d2_model(*inp, return_emb=True)
            z = z.float()
            s_emb, _ = adapter.encode_spec(emb)

            for r, (_, pid) in enumerate(chunk):
                m = D.pmass[pid]
                tol = m * 10e-6
                lo, hi = int(np.searchsorted(D.pmass, m - tol, "left")), int(np.searchsorted(D.pmass, m + tol, "right"))
                t = pid - lo
                F_g = fpnet.unpack_gpu(PFP_gpu[lo:hi], D.nbits)
                s_d2 = (F_g @ z[r]).cpu().numpy()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    m_e = adapter.encode_mol(F_g)
                s_dnx = (m_e @ s_emb[r]).cpu().numpy()
                if len(s_d2) >= 5:
                    corrs.append(float(np.corrcoef(s_d2, s_dnx)[0, 1]))
                zd2, zdnx = znorm(s_d2), znorm(s_dnx)
                for lst, sc in ((rk_d2, s_d2), (rk_dnx, s_dnx), (rk_f05, zd2 + 0.5 * zdnx), (rk_f10, zd2 + 1.0 * zdnx)):
                    lst.append(int((sc > sc[t]).sum()) + 1)

        def mrr(v):
            a = np.asarray(v, np.float64)
            return round(float(np.where(a <= 25, 1.0 / a, 0.0).mean()), 5)

        res[dom] = dict(
            n=len(entries),
            d2=mrr(rk_d2),
            dnx=mrr(rk_dnx),
            d2_plus_05dnx=mrr(rk_f05),
            d2_plus_10dnx=mrr(rk_f10),
            med_corr_d2_dnx=round(float(np.nanmedian(corrs)), 4) if corrs else 0.0,
        )
    # Macro score across the 4 live val domains (using d2_plus_05dnx as selection objective!)
    res["macro_dnx"] = round(float(np.mean([res[k]["dnx"] for k in D.val_sets])), 5)
    res["macro_fuse05"] = round(float(np.mean([res[k]["d2_plus_05dnx"] for k in D.val_sets])), 5)
    res["macro_fuse10"] = round(float(np.mean([res[k]["d2_plus_10dnx"] for k in D.val_sets])), 5)
    res["macro_d2"] = round(float(np.mean([res[k]["d2"] for k in D.val_sets])), 5)
    res["mean_corr"] = round(float(np.mean([res[k]["med_corr_d2_dnx"] for k in D.val_sets])), 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--stage", type=int, default=1, choices=[1, 2])
    ap.add_argument("--init_adapter", default="", help="Stage-1 adapter checkpoint for Stage-2 init")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_bb", type=float, default=5e-6)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warm", type=int, default=500)
    ap.add_argument("--ramp_steps", type=int, default=3000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--out_dir", default=str(ROOT / "experiments/dreams-nx"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from casmi import dreams_model as dm, fpnet6 as fpnet

    D = CleanDreamsNXData(seed=args.seed, K=63, ppm=10.0, e180_cap=0.40)
    _G["D"] = D

    step_counter = mp.Value("i", 0)
    ctx = mp.get_context("fork")
    q = ctx.Queue(maxsize=32)
    procs = [
        ctx.Process(
            target=_worker_fn,
            args=(w, q, args.bs, 0.5, step_counter, args.ramp_steps, args.seed),
            daemon=True,
        )
        for w in range(args.workers)
    ]
    for p in procs:
        p.start()

    dev = "cuda"
    PFP_gpu = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to(dev)
    ELEM_gpu = D.elem.to(dev)

    # Load immutable D2 backbone
    d2_model = dm.load_dreams_fp(str(D2_PT), device=dev)
    # Apply faithful D2 precision recipe (fourier_fp32=True, attn_bf16=True)
    d2_model.backbone.cfg.fourier_fp32 = True
    d2_model.backbone.cfg.attn_fp32 = False
    for att in d2_model.backbone.transformer_encoder.atts:
        att.fp32 = False

    adapter_cfg = dict(nbits=D.nbits, spec_dim=2048, hidden=1024, emb=512, drop=0.1)
    adapter = DreamsNXAdapter(**adapter_cfg).to(dev)
    if args.init_adapter:
        ck_a = torch.load(args.init_adapter, map_location="cpu", weights_only=False)
        adapter.load_state_dict(ck_a["adapter"])
        print(f"[DreamsNX] Loaded Stage-1 adapter from {args.init_adapter}", flush=True)

    # Freeze/unfreeze setup
    bb_trainable = []
    if args.stage == 1:
        for p in d2_model.parameters():
            p.requires_grad_(False)
        d2_model.eval()
        print("[DreamsNX] STAGE 1: D2 backbone 100% FROZEN in eval mode!", flush=True)
    else:
        for p in d2_model.parameters():
            p.requires_grad_(False)
        # Unfreeze ONLY top 2 transformer layers (L5, L6), final norm (scales.14), and head (for anti-drift)
        groups = d2_model.param_groups()
        for gname in ("backbone_L5", "backbone_L6", "backbone_norm"):
            for n, p in groups.get(gname, []):
                p.requires_grad_(True)
                bb_trainable.append((n, p))
        d2_model.train()
        # Keep frozen backbone layers' dropout OFF (eval) so frozen features match D2 exactly!
        d2_model.backbone.ff_fourier.eval()
        d2_model.backbone.ff_peak.eval()
        for i in range(5):
            d2_model.backbone.transformer_encoder.atts[i].eval()
            d2_model.backbone.transformer_encoder.ffs[i].eval()
        print(f"[DreamsNX] STAGE 2: Unfroze {len(bb_trainable)} top-2-layer tensors at lr={args.lr_bb}", flush=True)

    # Build AdamW optimizer (no weight decay on biases / LayerNorm / logit_scale)
    def split_wd(named_params, lr, wd):
        dec, nodec = [], []
        for n, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and "ln" not in n and "norm" not in n:
                dec.append(p)
            else:
                nodec.append(p)
        out = []
        if dec:
            out.append(dict(params=dec, lr=lr, weight_decay=wd, base_lr=lr))
        if nodec:
            out.append(dict(params=nodec, lr=lr, weight_decay=0.0, base_lr=lr))
        return out

    opt_groups = split_wd(list(adapter.named_parameters()), args.lr, args.wd)
    if bb_trainable:
        opt_groups += split_wd(bb_trainable, args.lr_bb, 0.01)
    opt = torch.optim.AdamW(opt_groups, betas=(0.9, 0.98), eps=1e-8, fused=True)

    ema_adapter = copy.deepcopy(adapter).eval()
    for p in ema_adapter.parameters():
        p.requires_grad_(False)
    ema_d2 = copy.deepcopy(d2_model).eval() if args.stage == 2 else d2_model
    if args.stage == 2:
        for p in ema_d2.parameters():
            p.requires_grad_(False)

    n_adapt_params = sum(p.numel() for p in adapter.parameters())
    print(f"[DreamsNX] Adapter params: {n_adapt_params/1e6:.2f}M | steps={args.steps} bs={args.bs}x{args.grad_accum} seed={args.seed}", flush=True)

    # Step 0 sanity baseline (proves D2 parity on live val!)
    hist = []
    v0 = evaluate_live(ema_d2, ema_adapter, D, PFP_gpu, fpnet)
    hist.append(dict(step=0, val=v0))
    print(f"  [VAL step 0] {json.dumps(v0)}", flush=True)

    best_score = -1.0
    best_val = None
    target_zero = torch.zeros(args.bs, dtype=torch.long, device=dev)
    ar_bs = torch.arange(args.bs, device=dev)
    eye_bs = torch.eye(args.bs, dtype=torch.bool, device=dev)

    ema_a_p = list(ema_adapter.parameters())
    mod_a_p = list(adapter.parameters())
    if args.stage == 2:
        ema_d_p = [p for n, p in ema_d2.named_parameters() if dict(d2_model.named_parameters())[n].requires_grad]
        mod_d_p = [p for p in d2_model.parameters() if p.requires_grad]

    t_log = time.time()
    acc = {"loss": 0.0, "hard": 0.0, "ib": 0.0, "el": 0.0, "top1": 0.0, "n": 0}

    for step in range(1, args.steps + 1):
        step_counter.value = step
        if step <= args.warm:
            lrs = step / max(1, args.warm)
        else:
            prog = (step - args.warm) / max(1, args.steps - args.warm)
            lrs = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g_ in opt.param_groups:
            g_["lr"] = g_["base_lr"] * lrs

        opt.zero_grad(set_to_none=True)
        adapter.train()
        if args.stage == 2:
            d2_model.backbone.transformer_encoder.atts[5].train()
            d2_model.backbone.transformer_encoder.atts[6].train()
            d2_model.backbone.transformer_encoder.ffs[5].train()
            d2_model.backbone.transformer_encoder.ffs[6].train()

        for _ in range(args.grad_accum):
            arrs, pos_np, negs_np, sf_frac = q.get()
            inp = tuple(torch.as_tensor(a, device=dev) for a in arrs)
            cand_np = np.concatenate([pos_np[:, None], negs_np], axis=1)
            cand = torch.as_tensor(cand_np, device=dev)
            pos_t = torch.as_tensor(pos_np, device=dev)
            bits = fpnet.unpack_gpu(PFP_gpu[cand], D.nbits)  # (B, 64, nbits) float32

            if args.stage == 1:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, emb = d2_model(*inp, return_emb=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    m = adapter.encode_mol(bits.reshape(-1, D.nbits)).reshape(args.bs, cand.shape[1], -1)
                s, el_pred = adapter.encode_spec(emb)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z, _, emb = d2_model(*inp, return_emb=True)
                    m = adapter.encode_mol(bits.reshape(-1, D.nbits)).reshape(args.bs, cand.shape[1], -1)
                s, el_pred = adapter.encode_spec(emb)

            # All contrastive & aux losses strictly in FP32!
            sc = adapter.scale()
            logits_hard = sc * torch.einsum("be,bke->bk", s.float(), m.float())
            l_hard = F.cross_entropy(logits_hard, target_zero)

            ib_logits = sc * (s.float() @ m[:, 0].float().T)
            rd_ids = D.pid_rd_id[pos_np]
            k_ids = D.pid_k_id[pos_np]
            same_np = (rd_ids[:, None] == rd_ids[None, :]) | (k_ids[:, None] == k_ids[None, :])
            same_t = torch.as_tensor(same_np, device=dev) & (~eye_bs)
            l_ib = F.cross_entropy(ib_logits.masked_fill(same_t, float("-inf")), ar_bs)

            l_el = F.smooth_l1_loss(el_pred.float(), ELEM_gpu[pos_t])
            loss = l_hard + 0.25 * l_ib + 0.05 * l_el

            if args.stage == 2:
                zf = z.float()
                l_bce = F.binary_cross_entropy_with_logits(zf, bits[:, 0])
                raw = torch.bmm(bits, zf.unsqueeze(-1)).squeeze(-1)
                sc_r = (raw - raw.mean(1, keepdim=True)) / math.sqrt(D.nbits)
                l_rank = F.cross_entropy(sc_r, target_zero)
                loss = loss + 0.10 * l_bce + 0.25 * l_rank

            (loss / args.grad_accum).backward()

            acc["loss"] += float(loss.item())
            acc["hard"] += float(l_hard.item())
            acc["ib"] += float(l_ib.item())
            acc["el"] += float(l_el.item())
            acc["top1"] += float((logits_hard.argmax(1) == 0).float().mean().item())
            acc["n"] += 1

        all_params = list(adapter.parameters()) + [p for _, p in bb_trainable]
        gn = torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        if torch.isfinite(gn):
            opt.step()
            with torch.no_grad():
                d_ema = min(args.ema, (1 + step) / (10 + step))
                torch._foreach_mul_(ema_a_p, d_ema)
                torch._foreach_add_(ema_a_p, mod_a_p, alpha=1.0 - d_ema)
                if args.stage == 2 and ema_d_p:
                    torch._foreach_mul_(ema_d_p, d_ema)
                    torch._foreach_add_(ema_d_p, mod_d_p, alpha=1.0 - d_ema)

        if step % args.log_every == 0 or step == args.steps:
            dt = max(time.time() - t_log, 1e-6)
            n = max(1, acc["n"])
            print(
                f"step {step:5d}/{args.steps} | loss={acc['loss']/n:.4f} hard={acc['hard']/n:.4f} "
                f"ib={acc['ib']/n:.4f} el={acc['el']/n:.3f} top1={acc['top1']/n:.3f} "
                f"scale={adapter.scale().item():.1f} sf={sf_frac:.2f} lr={opt.param_groups[0]['lr']:.1e} "
                f"({args.log_every/dt:.1f} it/s, q={q.qsize()}, mem={torch.cuda.max_memory_allocated()/1e9:.2f}GB)",
                flush=True,
            )
            acc = {"loss": 0.0, "hard": 0.0, "ib": 0.0, "el": 0.0, "top1": 0.0, "n": 0}
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.steps:
            tv = time.time()
            val = evaluate_live(ema_d2, ema_adapter, D, PFP_gpu, fpnet)
            score = val["macro_fuse05"]
            mark = " <- BEST" if score > best_score else ""
            print(
                f"  [VAL step {step:5d}] ({time.time()-tv:.1f}s) "
                f"d2={val['macro_d2']:.5f} dnx={val['macro_dnx']:.5f} "
                f"f05={val['macro_fuse05']:.5f} f10={val['macro_fuse10']:.5f} "
                f"corr={val['mean_corr']:.4f} | "
                + " ".join(f"{k}:{val[k]['d2']:.3f}->{val[k]['dnx']:.3f}/{val[k]['d2_plus_05dnx']:.3f}" for k in D.val_sets)
                + mark,
                flush=True,
            )
            hist.append(dict(step=step, val=val))
            if score > best_score:
                best_score = score
                best_val = val
                save_obj = dict(
                    stage=args.stage,
                    step=step,
                    seed=args.seed,
                    adapter_cfg=adapter_cfg,
                    adapter=ema_adapter.state_dict(),
                    val=val,
                    args=vars(args),
                )
                if args.stage == 2:
                    # Save only unfrozen backbone delta keys to keep checkpoint lightweight & clean!
                    save_obj["bb_delta"] = {n: p.detach().cpu() for n, p in ema_d2.named_parameters() if dict(d2_model.named_parameters())[n].requires_grad}
                torch.save(save_obj, out_dir / "best.pt")
            (out_dir / "history.json").write_text(json.dumps(hist, indent=2))

    # Save final EMA too
    fin_obj = dict(
        stage=args.stage, step=args.steps, seed=args.seed,
        adapter_cfg=adapter_cfg, adapter=ema_adapter.state_dict(), val=hist[-1]["val"], args=vars(args),
    )
    if args.stage == 2:
        fin_obj["bb_delta"] = {n: p.detach().cpu() for n, p in ema_d2.named_parameters() if dict(d2_model.named_parameters())[n].requires_grad}
    torch.save(fin_obj, out_dir / "final.pt")
    (out_dir / "summary.json").write_text(json.dumps(dict(name=args.name, best_score=best_score, best_val=best_val, secs=round(time.time() - t0, 1)), indent=2))

    for p in procs:
        p.terminate()
    print(f"[DreamsNX] DONE {args.name} in {time.time()-t0:.1f}s | best macro_fuse05={best_score:.5f} -> {out_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
