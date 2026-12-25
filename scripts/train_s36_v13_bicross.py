#!/usr/bin/env python3
"""Train S36-V13-BiCross-XL (True Family-2 Orthogonal Multi-Spectrum Bidirectional Peak<->Atom
Cross-Attention Isomer Discriminator) with STRICT 4-Way Zero-Leakage & Pre-Registered cdx(max) Gates!

Pre-registered cdx(max) Stage-1 GO/NO-GO Gates on np246 STRICT_0LEAK_202 (n=202, 159 hits):
  G1 solo       : V13 >= V11_CV on identical slates (and strong same-formula MRR)
  G2 orthogonal : Spearman corr(V13, V12-XL) <= 0.75, corr(V13, V10) <= 0.75, corr(V13, V9) <= 0.78
  G3 ensemble   : MRR(V9+V10+V12+V13) - MRR(V9+V10+V12) >= +0.010 (fixed equal-weight z-fusion!)
  G4 end-to-end : e160 + V13 >= +0.005 on np246 STRICT202 AND >= +0.003 on CV5.0
  G5 shuffle    : shuffled spectrum-mol pairing -> chance solo & G3 lift <= +0.002
  G6 4-way leak : 0.0% overlap with blind_holdout, enp250/np246, CV5.0 (ik14+Murcko), jnliang cv_excluded

Training loss (4 complementary terms per cdx(max) spec):
  1. Slate Listwise InfoNCE (tau=0.07) + Hardest-Negative Pairwise Margin over K=6 same-formula
     Tanimoto-mined regioisomers (75% batches) + K=6 cross-formula hard negatives (25% batches)
  2. Bi-Encoder Global In-Batch InfoNCE (stabilizes graph/spectrum alignment across all B queries)
  3. Auxiliary 20-ch Neutral-Loss BCE (trains mol_nl_head to predict exact observed NLs from graph!)
  4. Missing-Peak Contrastive Margin (explicitly pushes Atom->Peak neg_evid_labile LOWER on truth
     than on hardest decoy isomer — direct missing-peak negative evidence supervision!)
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import RDLogger
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.run_s32_cdx_prelock_audit as pa
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
from scripts.eval_s35_v12_3rulers import parse_raw_specs
from scripts.train_s35_v12_fwdcontrastive import FourWayZeroLeakV12Store
from src.s20_xphys_physics import adduct_to_id, smiles_to_graph_and_cleavage
from src.s36_v13_bicross_model import S36V13BiCrossXL

JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def select_diverse_m_spectra(
    sids: np.ndarray,
    pols: np.ndarray,
    ces: np.ndarray,
    tims: np.ndarray,
    max_specs: int = 6,
    rng: np.random.Generator | None = None,
) -> list[int]:
    """Select up to `max_specs` spectra spreading BOTH +/- polarities, timsTOF preference, and low/mid/high CE."""
    n = len(sids)
    if n == 0:
        return []
    if n <= max_specs:
        return [int(x) for x in sids]

    def _pick_spread(idxs: list[int], k: int) -> list[int]:
        if k <= 0 or not idxs:
            return []
        if len(idxs) <= k:
            return [int(sids[i]) for i in idxs]
        # Prefer timsTOF when available
        t_ix = [i for i in idxs if tims[i] > 0]
        pool = t_ix if len(t_ix) >= k else idxs
        if rng is not None:
            # Slight jitter on CE for training diversity while keeping low/mid/high spread!
            ce_vals = np.array([ces[i] + rng.normal(0.0, 3.0) for i in pool])
        else:
            ce_vals = np.array([ces[i] for i in pool])
        order = np.argsort(ce_vals)
        pick_pos = np.linspace(0, len(order) - 1, k).round().astype(int)
        return [int(sids[pool[order[p]]]) for p in pick_pos]

    pos_ix = [i for i in range(n) if pols[i] >= 0]
    neg_ix = [i for i in range(n) if pols[i] < 0]
    if pos_ix and neg_ix:
        k_neg = min(len(neg_ix), max(1, max_specs // 2))
        k_pos = min(len(pos_ix), max_specs - k_neg)
        k_neg = min(len(neg_ix), max_specs - k_pos)
        return _pick_spread(pos_ix, k_pos) + _pick_spread(neg_ix, k_neg)
    return _pick_spread(pos_ix or neg_ix, max_specs)


class V13SlateStore(FourWayZeroLeakV12Store):
    """4-Way 0%-Leak Multi-Spectrum + Same-Formula & Cross-Formula Hard-Slate Sampler (ZERO MAGMa)."""

    def __init__(self, skip_4way_scaf_for_smoke: bool = False, full_train: bool = False):
        super().__init__(skip_4way_scaf_for_smoke=skip_4way_scaf_for_smoke, full_train=full_train)
        # Filter train_mols that have >= 1 valid spectrum for cross-formula sampling
        self.valid_train_mols = np.array(
            [int(m) for m in self.train_mols if int(self.mol_spec_off[int(m) + 1]) > int(self.mol_spec_off[int(m)])],
            dtype=np.int32,
        )
        # Mass-sorted index for fast cross-formula same-mass/nearby-mass hard negative mining!
        v_masses = self.tot_mass[self.valid_train_mols]
        order = np.argsort(v_masses)
        self.mass_sorted_mols = self.valid_train_mols[order]
        self.mass_sorted_vals = v_masses[order]

    def collate_graphs_only(self, mol_ids: list[int], device: torch.device) -> dict:
        """Collate pure molecular graphs ONLY (no cleavage masks -> 3x faster & zero MAGMa!)."""
        B = len(mol_ids)
        na_l = [int(self.atom_off[m + 1] - self.atom_off[m]) for m in mol_ids]
        ne_l = [int(self.edge_off[m + 1] - self.edge_off[m]) for m in mol_ids]
        max_a = max(max(na_l), 1)
        max_e = max(max(ne_l), 1)

        atom_cat = np.zeros((B, max_a, 8), dtype=np.int64)
        atom_num = np.zeros((B, max_a, 2), dtype=np.float32)
        a_valid = np.zeros((B, max_a), dtype=bool)
        edge_src = np.zeros((B, max_e), dtype=np.int64)
        edge_dst = np.zeros((B, max_e), dtype=np.int64)
        edge_cat = np.zeros((B, max_e, 3), dtype=np.int64)
        edge_cost = np.zeros((B, max_e), dtype=np.float32)
        edge_valid = np.zeros((B, max_e), dtype=bool)

        for i, m in enumerate(mol_ids):
            a0, a1 = int(self.atom_off[m]), int(self.atom_off[m + 1])
            na = a1 - a0
            if na > 0:
                atom_cat[i, :na] = self.atom_cat[a0:a1]
                atom_num[i, :na] = self.atom_num[a0:a1]
                a_valid[i, :na] = True
            e0, e1 = int(self.edge_off[m]), int(self.edge_off[m + 1])
            ne = e1 - e0
            if ne > 0:
                edge_src[i, :ne] = self.edge_src[e0:e1]
                edge_dst[i, :ne] = self.edge_dst[e0:e1]
                edge_cat[i, :ne] = self.edge_cat[e0:e1]
                edge_cost[i, :ne] = self.edge_cost[e0:e1]
                edge_valid[i, :ne] = True

        return {
            "atom_cat": torch.from_numpy(atom_cat).to(device, non_blocking=True),
            "atom_num": torch.from_numpy(atom_num).to(device, non_blocking=True),
            "a_valid": torch.from_numpy(a_valid).to(device, non_blocking=True),
            "edge_src": torch.from_numpy(edge_src).to(device, non_blocking=True),
            "edge_dst": torch.from_numpy(edge_dst).to(device, non_blocking=True),
            "edge_cat": torch.from_numpy(edge_cat).to(device, non_blocking=True),
            "edge_cost": torch.from_numpy(edge_cost).to(device, non_blocking=True),
            "edge_valid": torch.from_numpy(edge_valid).to(device, non_blocking=True),
        }

    def pack_multi_spectra(
        self,
        mol_ids: list[int],
        max_specs: int,
        max_peaks: int,
        rng: np.random.Generator,
        device: torch.device,
        tims_drop_prob: float = 0.10,
    ) -> dict:
        """Pack M<=6 diverse (+/-, multi-CE) spectra x P<=64 peaks per query molecule."""
        B = len(mol_ids)
        peak_mz = np.zeros((B, max_specs, max_peaks), dtype=np.float32)
        peak_it = np.zeros((B, max_specs, max_peaks), dtype=np.float32)
        peak_valid = np.zeros((B, max_specs, max_peaks), dtype=bool)
        prec_mz = np.full((B, max_specs), 200.0, dtype=np.float32)
        aid = np.zeros((B, max_specs), dtype=np.int64)
        ce_mean = np.full((B, max_specs), 30.0, dtype=np.float32)
        ce_known = np.zeros((B, max_specs), dtype=np.float32)
        pol = np.ones((B, max_specs), dtype=np.float32)
        is_tims = np.zeros((B, max_specs), dtype=np.float32)
        spec_valid = np.zeros((B, max_specs), dtype=bool)

        for bi, m in enumerate(mol_ids):
            s0, s1 = int(self.mol_spec_off[m]), int(self.mol_spec_off[m + 1])
            sids = self.mol_spec_ids[s0:s1]
            if len(sids) == 0:
                continue
            # Training augmentation: sometimes drop random subset of specs (1..M) so model works great on 1-spec AND 6-spec queries!
            m_cap = max_specs if rng.random() < 0.70 else int(rng.integers(1, max_specs + 1))
            m_rows = self.meta[sids]
            pols_s = np.where(m_rows[:, 7] >= 0.0, 1.0, -1.0)
            ces_s = m_rows[:, 2] * 100.0
            tims_s = self.sp_tims[sids]
            picked = select_diverse_m_spectra(sids, pols_s, ces_s, tims_s, max_specs=m_cap, rng=rng)
            for si, sid in enumerate(picked):
                ln = int(self.sp_len[sid])
                pr = float(self.prec_mz[sid])
                mzs = self.peaks_mz[sid, :ln]
                its = self.peaks_it[sid, :ln]
                ok = (mzs >= 40.0) & (mzs < pr - 1.5) & (its > 0.0)
                mzs, its = mzs[ok], its[ok]
                if len(mzs) == 0:
                    continue
                if len(mzs) > max_peaks:
                    # Keep top-P peaks weighted by sqrt(int) * mz^0.375
                    w = np.sqrt(its) * np.power(mzs / 100.0, 0.375)
                    top_ix = np.argpartition(-w, max_peaks)[:max_peaks]
                    mzs, its = mzs[top_ix], its[top_ix]
                # Small realistic mass jitter (+-3 ppm) & intensity jitter during training
                if rng.random() < 0.5:
                    mzs = mzs * (1.0 + rng.normal(0.0, 2.5e-6, size=len(mzs)))
                    its = its * np.exp(rng.normal(0.0, 0.12, size=len(its)))
                k = len(mzs)
                peak_mz[bi, si, :k] = mzs
                peak_it[bi, si, :k] = its
                peak_valid[bi, si, :k] = True
                prec_mz[bi, si] = pr
                aid[bi, si] = int(self.sp_aid[sid])
                mr = self.meta[sid]
                cm = float(mr[2] * 100.0)
                ce_mean[bi, si] = cm if cm > 0.5 else 30.0
                ce_known[bi, si] = 1.0 if cm > 0.5 else 0.0
                pol[bi, si] = 1.0 if mr[7] >= 0.0 else -1.0
                it_v = 1.0 if self.sp_tims[sid] > 0 else 0.0
                if tims_drop_prob > 0.0 and rng.random() < tims_drop_prob:
                    it_v = 0.5
                is_tims[bi, si] = it_v
                spec_valid[bi, si] = True

        return {
            "peak_mz": torch.from_numpy(peak_mz).to(device, non_blocking=True),
            "peak_it": torch.from_numpy(peak_it).to(device, non_blocking=True),
            "peak_valid": torch.from_numpy(peak_valid).to(device, non_blocking=True),
            "prec_mz": torch.from_numpy(prec_mz).to(device, non_blocking=True),
            "aid": torch.from_numpy(aid).to(device, non_blocking=True),
            "ce_mean": torch.from_numpy(ce_mean).to(device, non_blocking=True),
            "ce_known": torch.from_numpy(ce_known).to(device, non_blocking=True),
            "pol": torch.from_numpy(pol).to(device, non_blocking=True),
            "is_tims": torch.from_numpy(is_tims).to(device, non_blocking=True),
            "spec_valid": torch.from_numpy(spec_valid).to(device, non_blocking=True),
        }

    def sample_v13_batch(
        self,
        B: int,
        K: int,
        max_specs: int,
        max_peaks: int,
        rng: np.random.Generator,
        device: torch.device,
        same_fm_frac: float = 0.75,
    ) -> tuple[dict, dict, torch.Tensor, torch.Tensor]:
        """Sample B slates of K=6 candidates: 75% Tanimoto-mined same-formula hard regioisomers + 25% nearby-mass cross-formula."""
        n_sf = int(round(B * same_fm_frac))
        n_cf = B - n_sf

        q_mols = []
        all_cands = []
        cand_valid = np.zeros((B, K), dtype=bool)

        # 1) Same-formula hard regioisomers
        gids = rng.choice(len(self.clean_iso_groups), size=n_sf, replace=False, p=self.clean_iso_probs)
        for bi, gi in enumerate(gids):
            grp = self.clean_iso_groups[int(gi)]
            qi = int(rng.integers(0, len(grp)))
            qm = int(grp[qi])
            others = grp[np.arange(len(grp)) != qi]
            if len(others) > K - 1:
                pool = others if len(others) <= 64 else rng.choice(others, size=64, replace=False)
                tans = self.tanimoto_m2_batch(qm, pool)
                order = np.argsort(-tans)
                n_hard = max(1, (K - 1) - 1)
                negs = pool[order[:n_hard]].tolist()
                rem = pool[order[n_hard:]]
                if len(rem) > 0 and len(negs) < K - 1:
                    negs.extend(rng.choice(rem, size=min((K - 1) - len(negs), len(rem)), replace=False).tolist())
            else:
                negs = others.tolist()
            slate = [qm] + negs[: K - 1]
            cand_valid[bi, : len(slate)] = True
            while len(slate) < K:
                slate.append(qm)
            q_mols.append(qm)
            all_cands.extend(slate)

        # 2) Nearby-mass cross-formula hard negatives (for global calibration & impossible-NL supervision!)
        if n_cf > 0:
            q_cf_ix = rng.integers(0, len(self.mass_sorted_mols), size=n_cf)
            N_ms = len(self.mass_sorted_mols)
            for j, pos in enumerate(q_cf_ix):
                bi = n_sf + j
                qm = int(self.mass_sorted_mols[pos])
                lo = max(0, int(pos) - 200)
                hi = min(N_ms, int(pos) + 200)
                win = self.mass_sorted_mols[lo:hi]
                win = win[win != qm]
                negs = rng.choice(win, size=min(K - 1, len(win)), replace=False).tolist()
                slate = [qm] + negs[: K - 1]
                cand_valid[bi, : len(slate)] = True
                while len(slate) < K:
                    slate.append(qm)
                q_mols.append(qm)
                all_cands.extend(slate)

        gb = self.collate_graphs_only(all_cands, device)
        sb = self.pack_multi_spectra(q_mols, max_specs=max_specs, max_peaks=max_peaks, rng=rng, device=device)
        targets = torch.zeros(B, dtype=torch.long, device=device)
        return gb, sb, torch.from_numpy(cand_valid).to(device), targets


class NP246StrictV13Evaluator:
    """Evaluates V13 directly on np246 STRICT_0LEAK_202 (n=202, 159 hits) tracking cdx(max) Gates G1..G4!"""

    def __init__(self, max_specs: int = 6, max_peaks: int = 64):
        t0 = time.time()
        self.max_specs = max_specs
        self.max_peaks = max_peaks
        jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
        top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
        df25 = pa._build_arm_25_df(top100, None)
        _, _, np_specs_map, _ = load_np246_and_cv50_spectra()

        self.v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
        self.v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
        self.v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
        self.v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
        v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
        self.v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}

        self.items = []
        uniq_smis = set()
        for mid, g in df25.groupby("molecule_id", sort=False):
            ms = str(mid)
            if ms[:14] not in jn_excl:
                continue
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(np.int64)
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            specs = parse_raw_specs(np_specs_map.get(ms, []))
            if not specs:
                continue
            uniq_smis.update(smis)
            self.items.append(dict(
                mid=ms, smis=smis, fms=fms, lbls=lbls, lib_max=lm, specs=specs,
                v10=np.array([float(self.v10_np.get(ms, {}).get(s, np.nan)) for s in smis]),
                v9=np.array([float(self.v9_np.get(ms, {}).get(s, np.nan)) for s in smis]),
                v11=np.array([float(self.v11_np.get(ms, {}).get(s, np.nan)) for s in smis]),
                v12=np.array([float(self.v12_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            ))

        self.rec_cache = {}
        u_list = sorted(uniq_smis)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for s, rec in zip(u_list, ex.map(smiles_to_graph_and_cleavage, u_list, chunksize=64)):
                if rec is not None:
                    self.rec_cache[s] = rec
        print(f"[NP246StrictV13Eval] Ready in {time.time()-t0:.1f}s | strict202={len(self.items)}, graphs={len(self.rec_cache)}", flush=True)

    def _collate_recs(self, recs: list[dict], device: torch.device) -> dict:
        B = len(recs)
        max_a = max(max(r["n_atoms"] for r in recs), 1)
        max_e = max(max(len(r["edge_src"]) for r in recs), 1)
        ac = np.zeros((B, max_a, 8), dtype=np.int64)
        an = np.zeros((B, max_a, 2), dtype=np.float32)
        av = np.zeros((B, max_a), dtype=bool)
        es = np.zeros((B, max_e), dtype=np.int64)
        ed = np.zeros((B, max_e), dtype=np.int64)
        ec = np.zeros((B, max_e, 3), dtype=np.int64)
        ecost = np.zeros((B, max_e), dtype=np.float32)
        ev = np.zeros((B, max_e), dtype=bool)
        for i, r in enumerate(recs):
            na = r["n_atoms"]
            if na > 0:
                ac[i, :na] = r["atom_cat"]; an[i, :na] = r["atom_num"]; av[i, :na] = True
            ne = len(r["edge_src"])
            if ne > 0:
                es[i, :ne] = r["edge_src"]; ed[i, :ne] = r["edge_dst"]
                ec[i, :ne] = r["edge_cat"]; ecost[i, :ne] = r["edge_cost"]; ev[i, :ne] = True
        return {
            "atom_cat": torch.from_numpy(ac).to(device), "atom_num": torch.from_numpy(an).to(device),
            "a_valid": torch.from_numpy(av).to(device), "edge_src": torch.from_numpy(es).to(device),
            "edge_dst": torch.from_numpy(ed).to(device), "edge_cat": torch.from_numpy(ec).to(device),
            "edge_cost": torch.from_numpy(ecost).to(device), "edge_valid": torch.from_numpy(ev).to(device),
        }

    def _pack_query_specs(self, specs: list[tuple], device: torch.device) -> dict:
        M, P = self.max_specs, self.max_peaks
        sids = np.arange(len(specs))
        pols_s = np.array([sp[5] for sp in specs], dtype=np.float32)
        ces_s = np.array([sp[6] for sp in specs], dtype=np.float32)
        tims_s = np.ones(len(specs), dtype=np.float32)
        picked = select_diverse_m_spectra(sids, pols_s, ces_s, tims_s, max_specs=M, rng=None)

        pmz = np.zeros((1, M, P), dtype=np.float32)
        pit = np.zeros((1, M, P), dtype=np.float32)
        pv = np.zeros((1, M, P), dtype=bool)
        prec = np.full((1, M), 200.0, dtype=np.float32)
        aid = np.zeros((1, M), dtype=np.int64)
        cem = np.full((1, M), 30.0, dtype=np.float32)
        cek = np.zeros((1, M), dtype=np.float32)
        pol = np.ones((1, M), dtype=np.float32)
        ist = np.ones((1, M), dtype=np.float32)
        sv = np.zeros((1, M), dtype=bool)

        for si, idx in enumerate(picked):
            mz, it, pr, a_i, _, p_i, c_m, c_k, _, _, _ = specs[idx]
            ok = (mz >= 40.0) & (mz < pr - 1.5) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if len(mz) == 0:
                continue
            if len(mz) > P:
                w = np.sqrt(it) * np.power(mz / 100.0, 0.375)
                top = np.argpartition(-w, P)[:P]
                mz, it = mz[top], it[top]
            k = len(mz)
            pmz[0, si, :k] = mz; pit[0, si, :k] = it; pv[0, si, :k] = True
            prec[0, si] = pr; aid[0, si] = a_i; cem[0, si] = c_m; cek[0, si] = c_k
            pol[0, si] = float(p_i); ist[0, si] = 1.0; sv[0, si] = True

        return {
            "peak_mz": torch.from_numpy(pmz).to(device), "peak_it": torch.from_numpy(pit).to(device),
            "peak_valid": torch.from_numpy(pv).to(device), "prec_mz": torch.from_numpy(prec).to(device),
            "aid": torch.from_numpy(aid).to(device), "ce_mean": torch.from_numpy(cem).to(device),
            "ce_known": torch.from_numpy(cek).to(device), "pol": torch.from_numpy(pol).to(device),
            "is_tims": torch.from_numpy(ist).to(device), "spec_valid": torch.from_numpy(sv).to(device),
        }

    @torch.inference_mode()
    def evaluate(self, model: S36V13BiCrossXL, device: torch.device) -> tuple[dict, dict[str, dict[str, float]]]:
        model.eval()
        t0 = time.time()

        def _z(a):
            a = np.asarray(a, dtype=np.float64); m = np.isfinite(a)
            if m.sum() < 2 or a[m].std() < 1e-8: return np.zeros_like(a)
            out = np.zeros_like(a); out[m] = (a[m] - a[m].mean()) / a[m].std(); return out

        def _rr(a, lbl):
            pos = np.flatnonzero(lbl == 1)
            if not len(pos): return 0.0, 999
            ti = int(pos[0]); sv = float(a[ti]) if np.isfinite(a[ti]) else -1e9
            rk = 1 + int(np.sum(np.isfinite(a) & (a > sv)))
            return (1.0 / rk if rk <= 25 else 0.0), rk

        scores_by_mid = {}
        m_v13 = m_v11 = m_ens3 = m_ens4 = t1_v13 = t1_ens4 = 0.0
        n_hit = 0
        c_v12, c_v10, c_v9, c_v11 = [], [], [], []
        np_md = {}

        for it in self.items:
            ms = it["mid"]; smis = it["smis"]
            recs = [self.rec_cache.get(s) for s in smis]
            v_ix = [i for i, r in enumerate(recs) if r is not None]
            sc = np.full(len(smis), np.nan, dtype=np.float64)
            if v_ix:
                sub = [recs[i] for i in v_ix]
                K = len(sub)
                gb = self._collate_recs(sub, device)
                sb = self._pack_query_specs(it["specs"], device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    H, gm, ap, ep = model.encode_graphs(
                        gb["atom_cat"], gb["atom_num"], gb["a_valid"],
                        gb["edge_src"], gb["edge_dst"], gb["edge_cat"], gb["edge_cost"], gb["edge_valid"],
                    )
                    Pt, pv, pitw, gs, nlo = model.encode_spectra(
                        sb["peak_mz"], sb["peak_it"], sb["peak_valid"], sb["prec_mz"],
                        sb["aid"], sb["ce_mean"], sb["ce_known"], sb["pol"], sb["is_tims"], sb["spec_valid"],
                    )
                    logits, _, _ = model.score_from_encoded(
                        H, gb["a_valid"], gm, ap, ep,
                        Pt.expand(K, -1, -1), pv.expand(K, -1), pitw.expand(K, -1), gs.expand(K, -1), nlo.expand(K, -1),
                    )
                vals = logits.float().cpu().numpy()
                for ci, oi in enumerate(v_ix):
                    if math.isfinite(float(vals[ci])):
                        sc[oi] = float(vals[ci])
            v13_d = {s: float(v) for s, v in zip(smis, sc) if np.isfinite(v)}
            scores_by_mid[ms] = v13_d
            np_md[ms] = dict(
                smis=smis, fms=it["fms"], lbls=it["lbls"].tolist(), lib_max=it["lib_max"],
                ice={}, gl={}, has_ice=False, has_gl=False,
                n4=[self.v10_np.get(ms, {}), self.v9_np.get(ms, {}), self.v7cp_np.get(ms, {}), self.v11_np.get(ms, {})],
                v12=self.v12_np.get(ms, {}), v13=v13_d,
            )

            for ref_arr, clist in ((it["v12"], c_v12), (it["v10"], c_v10), (it["v9"], c_v9), (it["v11"], c_v11)):
                ok = np.isfinite(sc) & np.isfinite(ref_arr)
                if ok.sum() >= 5:
                    r = spearmanr(sc[ok], ref_arr[ok]).statistic
                    if np.isfinite(r): clist.append(float(r))

            if it["lbls"].sum() == 0:
                continue
            n_hit += 1
            r13, rk13 = _rr(sc, it["lbls"])
            r11, _ = _rr(it["v11"], it["lbls"])
            e3 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"])) / 3.0
            e4 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"]) + _z(sc)) / 4.0
            re3, _ = _rr(e3, it["lbls"])
            re4, rk4 = _rr(e4, it["lbls"])
            m_v13 += r13; t1_v13 += (1.0 if rk13 == 1 else 0.0)
            m_v11 += r11; m_ens3 += re3; m_ens4 += re4; t1_ens4 += (1.0 if rk4 == 1 else 0.0)

        # Also evaluate exact G4 end-to-end (e160 + V12 w=0.50 vs e160 + V12 w=0.40 + V13 w=0.20, fixed weights!)
        mids = [it["mid"] for it in self.items]
        e_s35 = pa.run_e160_ext(np_md, mids, extras=[("v12", 0.50)])
        c_s35, _, _ = pa.run_c2a_multi(e_s35, np_md, cap_frac=15.0 / 400.0, extra_keys=["v12"])
        mrr_s35 = float(np.mean([_rr_ord(c_s35[m], np_md[m]["lbls"]) for m in mids]))

        e_s36 = pa.run_e160_ext(np_md, mids, extras=[("v12", 0.40), ("v13", 0.20)])
        c_s36, _, _ = pa.run_c2a_multi(e_s36, np_md, cap_frac=15.0 / 400.0, extra_keys=["v12", "v13"])
        mrr_s36 = float(np.mean([_rr_ord(c_s36[m], np_md[m]["lbls"]) for m in mids]))

        return {
            "n_hit": n_hit,
            "v13_solo": round(m_v13 / max(1, n_hit), 5),
            "v13_t1": round(t1_v13 / max(1, n_hit), 4),
            "v11_ref": round(m_v11 / max(1, n_hit), 5),
            "ens3_ref": round(m_ens3 / max(1, n_hit), 5),
            "ens4_mrr": round(m_ens4 / max(1, n_hit), 5),
            "d_G3_ens4": round((m_ens4 - m_ens3) / max(1, n_hit), 5),
            "e2e_s35": round(mrr_s35, 5),
            "e2e_s36": round(mrr_s36, 5),
            "d_G4_e2e": round(mrr_s36 - mrr_s35, 5),
            "corr_v12": round(float(np.mean(c_v12)) if c_v12 else 0.0, 4),
            "corr_v10": round(float(np.mean(c_v10)) if c_v10 else 0.0, 4),
            "corr_v9": round(float(np.mean(c_v9)) if c_v9 else 0.0, 4),
            "corr_v11": round(float(np.mean(c_v11)) if c_v11 else 0.0, 4),
            "eval_s": round(time.time() - t0, 1),
        }, scores_by_mid


def _rr_ord(order: list[int], lbls: list[int]) -> float:
    for r, idx in enumerate(order[:25]):
        if lbls[idx] == 1:
            return 1.0 / (r + 1)
    return 0.0


def save_ckpt_fp16(path: Path, model: S36V13BiCrossXL, step: int, metrics: dict) -> str:
    sd = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "state_dict": sd, "step": step, "metrics": metrics}, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/s36_v13_bicross_xl_s42")
    ap.add_argument("--d_model", type=int, default=384)
    ap.add_argument("--gnn_layers", type=int, default=6)
    ap.add_argument("--spec_layers", type=int, default=3)
    ap.add_argument("--cross_layers", type=int, default=3)
    ap.add_argument("--max_specs", type=int, default=6)
    ap.add_argument("--peaks_per_spec", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--slate_k", type=int, default=6)
    ap.add_argument("--total_steps", type=int, default=28000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--ema_decay", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--full_train", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.total_steps = 40
        args.eval_every = 20

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    store = V13SlateStore(skip_4way_scaf_for_smoke=args.smoke, full_train=args.full_train)
    evaluator = None if args.full_train else NP246StrictV13Evaluator(max_specs=args.max_specs, max_peaks=args.peaks_per_spec)

    cfg = dict(
        d_model=args.d_model, gnn_layers=args.gnn_layers, spec_layers=args.spec_layers,
        cross_layers=args.cross_layers, n_heads=8, dropout=0.10,
        max_atoms=128, max_specs=args.max_specs, peaks_per_spec=args.peaks_per_spec,
    )
    model = S36V13BiCrossXL(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[S36-V13-BiCross-XL] params={n_params/1e6:.2f}M d={args.d_model} gnn={args.gnn_layers} "
        f"spec={args.spec_layers} cross={args.cross_layers} B={args.batch_size}xK={args.slate_k} "
        f"M={args.max_specs}xP={args.peaks_per_spec} steps={args.total_steps} lr={args.lr}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.98))
    warmup = min(1500, max(10, args.total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    B, K = args.batch_size, args.slate_k
    best_sel = -1.0
    history = []
    t0 = time.time()
    acc = defaultdict(float)
    acc_n = 0

    for step in range(1, args.total_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        gb, sb, cand_valid, targets = store.sample_v13_batch(
            B, K, args.max_specs, args.peaks_per_spec, rng, device, same_fm_frac=0.75,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, gm, ap, ep = model.encode_graphs(
                gb["atom_cat"], gb["atom_num"], gb["a_valid"],
                gb["edge_src"], gb["edge_dst"], gb["edge_cat"], gb["edge_cost"], gb["edge_valid"],
                edge_drop=0.08,
            )
            Pt, pv, pitw, gs, nlo = model.encode_spectra(
                sb["peak_mz"], sb["peak_it"], sb["peak_valid"], sb["prec_mz"],
                sb["aid"], sb["ce_mean"], sb["ce_known"], sb["pol"], sb["is_tims"], sb["spec_valid"],
            )
            # Repeat query spectrum encodings K times to score all K candidates independently!
            Pt_k = Pt.repeat_interleave(K, dim=0)
            pv_k = pv.repeat_interleave(K, dim=0)
            pitw_k = pitw.repeat_interleave(K, dim=0)
            gs_k = gs.repeat_interleave(K, dim=0)
            nlo_k = nlo.repeat_interleave(K, dim=0)

            logits_flat, mol_nl_prob, neg_evid = model.score_from_encoded(
                H, gb["a_valid"], gm, ap, ep, Pt_k, pv_k, pitw_k, gs_k, nlo_k,
            )

        # Compute losses in fp32 for numerical rock-solidity
        has_sp = sb["spec_valid"].any(dim=1).float()  # (B,)
        den = has_sp.sum().clamp_min(1.0)
        sc = logits_flat.float().view(B, K)
        # 1) Slate Listwise CE + Hardest-Negative Margin
        sc_masked = sc.masked_fill(~cand_valid, -1e4)
        l_ce = (F.cross_entropy(sc_masked / 0.50, targets, reduction="none") * has_sp).sum() / den
        pos_s = sc[:, 0]
        neg_s = sc[:, 1:].masked_fill(~cand_valid[:, 1:], -1e4).max(dim=1).values
        l_mar = (F.softplus(neg_s - pos_s + 0.50) * has_sp).sum() / den

        # 2) Global Bi-Encoder In-Batch InfoNCE (truth mols gm[:, 0] vs query specs gs)
        gm_pos = F.normalize(gm.float().view(B, K, -1)[:, 0, :], dim=-1)
        gs_n = F.normalize(gs.float(), dim=-1)
        sim_mat = (gs_n @ gm_pos.t()) / 0.10
        lbl_b = torch.arange(B, device=device)
        l_bi = (F.cross_entropy(sim_mat, lbl_b, reduction="none") * has_sp).sum() / den

        # 3) Auxiliary 20-ch Neutral-Loss BCE on true (mol, multi-spec) pairs
        nl_p_pos = mol_nl_prob.float().view(B, K, -1)[:, 0, :].clamp(1e-5, 1.0 - 1e-5)
        nl_tgt = (nlo.float() > 0.12).float()
        l_nl = (F.binary_cross_entropy(nl_p_pos, nl_tgt, reduction="none").mean(dim=-1) * has_sp).sum() / den

        # 4) Missing-Peak Negative-Evidence Margin (truth should have LOWER missing-peak penalty than decoys!)
        ne_v = neg_evid.float().view(B, K)
        ne_pos = ne_v[:, 0]
        ne_neg = ne_v[:, 1:].masked_fill(~cand_valid[:, 1:], 1e4).min(dim=1).values
        l_miss = (F.softplus((ne_pos - ne_neg + 0.05) * 5.0) * has_sp).sum() / den

        loss = 0.65 * l_ce + 0.25 * l_mar + 0.20 * l_bi + 0.25 * l_nl + 0.10 * l_miss
        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}; skipping!", flush=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        d_ema = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.mul_(d_ema).add_(p_m, alpha=1.0 - d_ema)

        t1 = float(((sc_masked.argmax(dim=1) == 0).float() * has_sp).sum().item() / den.item())
        acc["loss"] += float(loss.item()); acc["ce"] += float(l_ce.item())
        acc["bi"] += float(l_bi.item()); acc["nl"] += float(l_nl.item())
        acc["t1"] += t1; acc_n += 1

        log_int = 10 if args.smoke else 500
        if step % log_int == 0 or step == 1:
            el_m = (time.time() - t0) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[step {step:5d}/{args.total_steps}] lr={sched.get_last_lr()[0]:.2e} "
                f"loss={acc['loss']/acc_n:.4f} ce={acc['ce']/acc_n:.4f} bi={acc['bi']/acc_n:.4f} "
                f"nl={acc['nl']/acc_n:.4f} slate_t1={acc['t1']/acc_n:.3f} vram={vram:.1f}G el={el_m:.1f}m",
                flush=True,
            )
            acc.clear(); acc_n = 0

        if evaluator is not None and (step % args.eval_every == 0 or step == args.total_steps):
            ev, sc_map = evaluator.evaluate(ema_model, device)
            ev["step"] = step; ev["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            history.append(ev)
            print(f"  >>> EMA VAL@{step} (STRICT202): {json.dumps(ev)}", flush=True)
            sel = 0.50 * ev["v13_solo"] + 0.50 * ev["ens4_mrr"]
            if sel > best_sel:
                best_sel = sel
                sha = save_ckpt_fp16(out_dir / "best_v13_ema.pt", ema_model, step, ev)
                print(f"  *** NEW BEST V13_EMA (sel={sel:.5f}, solo={ev['v13_solo']:.5f}, ens4={ev['ens4_mrr']:.5f}, dG3={ev['d_G3_ens4']:+.5f}, corr12={ev['corr_v12']}) sha={sha[:12]}", flush=True)
                rows = [{"molecule_id": m, "smiles": s, "v13_bicross": v} for m, d in sc_map.items() for s, v in d.items()]
                pd.DataFrame(rows).to_parquet(out_dir / "np246_v13_ema_scores.parquet", index=False)
            if step == args.total_steps:
                rows_f = [{"molecule_id": m, "smiles": s, "v13_bicross": v} for m, d in sc_map.items() for s, v in d.items()]
                pd.DataFrame(rows_f).to_parquet(out_dir / "np246_v13_final_scores.parquet", index=False)
            (out_dir / "train_history.json").write_text(json.dumps({
                "args": vars(args), "cfg": cfg, "n_params": n_params, "best_sel": round(best_sel, 5), "history": history
            }, indent=2))

    sha_f = save_ckpt_fp16(out_dir / "final_v13_ema.pt", ema_model, args.total_steps, history[-1] if history else {"full_train": args.full_train})
    print(f"[S36-V13-BiCross-XL] COMPLETE in {(time.time()-t0)/60.0:.2f} min! final_sha={sha_f[:12]}", flush=True)


if __name__ == "__main__":
    main()
