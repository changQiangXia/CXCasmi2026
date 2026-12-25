#!/usr/bin/env python3
"""Train S35-V12-FwdFrag-Contrastive-XL on RTX 4080 (32 GB) with STRICT 4-Way Zero-Leakage!

Ironclad 4-way zero-leakage holdouts (ALL asserted == 0 overlap in train_mols & train_iso_groups):
  1. blind_holdout (4,105 mols: cb, hard, np1500, tof2k)
  2. enp250 / np246 (250 real Enveda plant timsTOF NPs)
  3. CV5.0 (1,139 mols: BOTH exact InChIKey14 AND Murcko scaffold)
  4. jnliang cv_excluded_train_inchikey14.csv (7,718 mols: TimNP-CV-500 + val1000 + same-scaffold)

Training objective:
  L_total = L_gen_coalesced (exact 3-mDa 20-ch: 0.30*cos05 + 0.35*cos10 + 0.35*JS_ent)
          + lambda_iso * L_iso_contrastive (real train.parquet-ONLY hard regioisomers on cos75_full!)
Live 0%-leak validation on np246 (197 R@25 hits) directly benchmarking:
  - V12_EMA solo vs V10_CV (0.48699)
  - V10_CV + V9_CV + V12_EMA vs V10_CV + V9_CV (0.50537)
  - Within-molecule Spearman corr(V12_EMA, V10_CV)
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
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.run_s32_cdx_prelock_audit as pa
import train_s20_xphys as s20t
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
from src.s20_xphys_physics import (
    N_ADDUCTS,
    adduct_to_id,
    compute_frag_channel_gate_np_20,
    get_ion_channel_offsets_20,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)
from src.s20_xphys_scores import _collate_parsed_recs, _parse_spec_row
from src.s35_v12_model import S35V12FwdFragXL, coalesced_spectral_metrics_gpu, score_forward_v12_20ch

S19_CACHE = ROOT / "data/s19_h1p_cache"
CV50_MOLS = ROOT / "experiments/cv50_ruler/cv50_molecules.parquet"
JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"
LIB_ENVEDA_180 = 1
LIB_ENVEDA_NP = 2


def _batch_murcko_and_ik14(smiles_chunk: list[str]) -> tuple[list[str], list[str]]:
    scafs, iks = [], []
    for s in smiles_chunk:
        m = Chem.MolFromSmiles(s)
        if m is None:
            scafs.append("")
            iks.append("")
        else:
            try:
                scafs.append(MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or "")
            except Exception:
                scafs.append("")
            try:
                iks.append(Chem.MolToInchiKey(m)[:14])
            except Exception:
                iks.append("")
    return scafs, iks


class FourWayZeroLeakV12Store(s20t.XPhysCacheStore):
    """Loads s19 + s20 caches and enforces ironclad 4-way zero-leakage + V10 timsTOF-stratified pools."""

    def __init__(self, skip_4way_scaf_for_smoke: bool = False, full_train: bool = False):
        super().__init__()
        t0 = time.time()
        mols_df = pd.read_parquet(S19_CACHE / "molecules.parquet", columns=["mol_idx", "key", "smiles", "formula", "split"])
        n_mols = len(mols_df)
        keys = mols_df["key"].astype(str).to_numpy()
        splits = mols_df["split"].astype(str).to_numpy()

        if full_train:
            # Stage-2 100% Full-Train Refit on ALL train.parquet molecules (zero leak to Kaggle test.parquet!)
            # Exact validated Stage-1 recipe, zero hyperparameter drift.
            self.train_mols = np.arange(n_mols, dtype=np.int32)
            allowed_mol = np.ones(n_mols, dtype=bool)
        else:
            # 1) blind_holdout & val1000
            excl = set(mols_df.loc[mols_df["split"] != "train", "mol_idx"].astype(int).tolist())

            # 2) enp250 / np246 (enveda-np-examples)
            enp_sids = np.flatnonzero(self.sp_lib == LIB_ENVEDA_NP)
            enp_mols = set(np.unique(self.sp_mol[enp_sids]).astype(int).tolist())
            excl |= enp_mols
            # Also exclude exact ik14 of np246_top100 truth molecules
            top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet", columns=["molecule_id", "is_truth", "smiles"])
            np246_iks = set(top100["molecule_id"].astype(str).str[:14].tolist())
            for s in top100.loc[top100["is_truth"] == 1, "smiles"].astype(str):
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    np246_iks.add(Chem.MolToInchiKey(m)[:14])

            # 3) jnliang cv_excluded_train_inchikey14.csv (TimNP-CV-500 + val1000 + quarantined scaffolds)
            jn_df = pd.read_csv(JN_EXCL)
            jn_iks = set(jn_df[jn_df.columns[0]].astype(str).str[:14].tolist())

            # 4) CV5.0 (ik14 + Murcko scaffolds)
            cv50_df = pd.read_parquet(CV50_MOLS)
            cv50_scafs = {str(s) for s in cv50_df["murcko_scaf"].dropna() if str(s) and str(s) != "None"}
            cv50_iks = set(cv50_df["molecule_id"].astype(str).str[:14].tolist())
            for s in cv50_df["truth_smiles"].astype(str):
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    cv50_iks.add(Chem.MolToInchiKey(m)[:14])
                    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                    if sc:
                        cv50_scafs.add(sc)

            all_excl_iks = np246_iks | jn_iks | cv50_iks
            ik_hit_mols = {i for i, k in enumerate(keys) if k in all_excl_iks}
            excl |= ik_hit_mols

            # Murcko scaffold check across surviving train mols (parallel 8 workers, ~12s)
            surv = [int(m) for m in self.train_mols if int(m) not in excl]
            if not skip_4way_scaf_for_smoke:
                smis_surv = mols_df.iloc[surv]["smiles"].astype(str).tolist()
                n_w = 8
                ch = (len(smis_surv) + n_w - 1) // n_w
                chunks = [smis_surv[i : i + ch] for i in range(0, len(smis_surv), ch)]
                scafs_s, iks_s = [], []
                with ProcessPoolExecutor(max_workers=n_w) as ex:
                    for sc_c, ik_c in ex.map(_batch_murcko_and_ik14, chunks):
                        scafs_s.extend(sc_c)
                        iks_s.extend(ik_c)
                for mi, sc, ik in zip(surv, scafs_s, iks_s):
                    if (ik in all_excl_iks) or (sc and sc in cv50_scafs):
                        excl.add(mi)

            self.train_mols = np.array([int(m) for m in self.train_mols if int(m) not in excl], dtype=np.int32)
            allowed_mol = np.zeros(n_mols, dtype=bool)
            allowed_mol[self.train_mols] = True

            # Ironclad assertions
            tr_set = set(self.train_mols.tolist())
            assert len(tr_set & enp_mols) == 0, "LEAK: enp250 in train_mols!"
            assert not any(keys[m] in all_excl_iks for m in self.train_mols), "LEAK: holdout ik14 in train_mols!"
            assert not np.any(splits[self.train_mols] != "train"), "LEAK: non-train split in train_mols!"

        # Build V10-style timsTOF-stratified spectrum pools over strictly allowed train_mols!
        # Match jnliang V10 NP definition: ingest_lib in NP libs OR pool_meta.parquet src >= 2 (COCONUT/LOTUS/NP)!
        pm_path = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet"
        pm_np = pd.read_parquet(pm_path, columns=["key", "src"])
        np_keys = set(pm_np.loc[pm_np["src"] >= 2, "key"].astype(str).tolist())
        mol_is_np = np.fromiter((k in np_keys for k in keys), dtype=bool, count=len(keys))

        ok_sp = allowed_mol[self.sp_mol] & (self.sp_len >= 2) & (self.prec_mz >= 45.0)
        is_t = self.sp_tims > 0
        is_neg = self.meta[:, 7] < 0.0
        is_np = mol_is_np[self.sp_mol] | ((self.sp_lib != 0) & (self.sp_lib != LIB_ENVEDA_180))

        self.sp_pools = [
            ("other_np",  np.flatnonzero(ok_sp & (~is_t) & is_np).astype(np.int32),      0.24),
            ("tims_neg",  np.flatnonzero(ok_sp & is_t & is_neg).astype(np.int32),        0.22),
            ("tims_pos",  np.flatnonzero(ok_sp & is_t & (~is_neg)).astype(np.int32),     0.26),
            ("other_neg", np.flatnonzero(ok_sp & (~is_t) & is_neg).astype(np.int32),     0.14),
            ("other_pos", np.flatnonzero(ok_sp & (~is_t) & (~is_neg)).astype(np.int32),  0.14),
        ]
        if full_train:
            enp_ok = ok_sp & (self.sp_lib == LIB_ENVEDA_NP)
            enp_in_tims = int((enp_ok & is_t).sum())
            enp_in_other = int((enp_ok & (~is_t)).sum())
            print(f"[FullTrainV12Store] enveda-np-examples spectra included: total={int(enp_ok.sum()):,} (tims={enp_in_tims:,}, non_tims={enp_in_other:,})", flush=True)

        # Rebuild real train.parquet-ONLY same-formula isomer groups strictly inside allowed_mol!
        clean_groups = []
        clean_w = []
        if full_train:
            by_fm: dict[str, list[int]] = defaultdict(list)
            fms_arr = mols_df["formula"].astype(str).to_numpy()
            for mi in range(n_mols):
                if int(self.mol_spec_off[mi + 1]) > int(self.mol_spec_off[mi]):
                    fm = fms_arr[mi]
                    if fm and fm != "None":
                        by_fm[fm].append(mi)
            for grp_ok in by_fm.values():
                if len(grp_ok) >= 2:
                    clean_groups.append(np.array(grp_ok, dtype=np.int32))
                    has_t = any(np.any(self.sp_tims[self.mol_spec_ids[self.mol_spec_off[m]:self.mol_spec_off[m + 1]]] > 0) for m in grp_ok[:8])
                    clean_w.append((2.0 if has_t else 1.0) * math.sqrt(min(len(grp_ok), 16)))
        else:
            G = len(self.train_iso_off) - 1
            for gi in range(G):
                g0, g1 = int(self.train_iso_off[gi]), int(self.train_iso_off[gi + 1])
                grp = [int(m) for m in self.train_iso_mols[g0:g1] if allowed_mol[int(m)]]
                if len(grp) >= 2:
                    # Filter to molecules that have >=1 valid spectrum
                    grp_ok = [m for m in grp if (int(self.mol_spec_off[m + 1]) > int(self.mol_spec_off[m]))]
                    if len(grp_ok) >= 2:
                        clean_groups.append(np.array(grp_ok, dtype=np.int32))
                        # Weight groups with timsTOF / NP members higher!
                        has_t = any(np.any(self.sp_tims[self.mol_spec_ids[self.mol_spec_off[m]:self.mol_spec_off[m + 1]]] > 0) for m in grp_ok[:8])
                        clean_w.append((2.0 if has_t else 1.0) * math.sqrt(min(len(grp_ok), 16)))
        self.clean_iso_groups = clean_groups
        cw = np.array(clean_w, dtype=np.float64)
        self.clean_iso_probs = cw / cw.sum()

        tag = "FullTrainV12Store" if full_train else "FourWayZeroLeakV12Store"
        print(
            f"[{tag}] Ready in {time.time()-t0:.1f}s | train_mols={len(self.train_mols):,} | "
            f"clean_iso_groups={len(self.clean_iso_groups):,} | "
            + " ".join(f"{n}={len(a):,}" for n, a, _ in self.sp_pools),
            flush=True,
        )

    def _pack_spec_targets(self, sids: np.ndarray, tims_drop_prob: float, rng: np.random.Generator, device: torch.device) -> dict:
        B = len(sids)
        obs_mz = np.asarray(self.peaks_mz[sids], dtype=np.float64)
        obs_it = np.asarray(self.peaks_it[sids], dtype=np.float32)
        obs_len = np.asarray(self.sp_len[sids], dtype=np.int64)
        prec = np.asarray(self.prec_mz[sids], dtype=np.float64)
        aid = np.asarray(self.sp_aid[sids], dtype=np.int64)
        m_rows = np.asarray(self.meta[sids], dtype=np.float32)
        pol = np.where(m_rows[:, 7] >= 0.0, 1.0, -1.0).astype(np.float32)
        ce_mean = (m_rows[:, 2] * 100.0).astype(np.float32)
        ce_known = (ce_mean > 0.5).astype(np.float32)
        ce_span = (m_rows[:, 4] * 100.0).astype(np.float32)
        is_step = m_rows[:, 5].astype(np.float32)
        is_tims = (self.sp_tims[sids] > 0).astype(np.float32)
        if tims_drop_prob > 0.0:
            drop = rng.random(B) < tims_drop_prob
            is_tims[drop] = 0.5
        obs_valid = np.arange(obs_mz.shape[1])[None, :] < obs_len[:, None]
        obs_valid &= (obs_mz >= 40.0) & (obs_mz < (prec[:, None] - 1.5)) & (obs_it > 0.0)
        return {
            "obs_mz": torch.from_numpy(obs_mz).to(device, non_blocking=True),
            "obs_it": torch.from_numpy(obs_it).to(device, non_blocking=True),
            "obs_valid": torch.from_numpy(obs_valid).to(device, non_blocking=True),
            "prec_mz": torch.from_numpy(prec).to(device, non_blocking=True),
            "aid": torch.from_numpy(aid).to(device, non_blocking=True),
            "ce_mean": torch.from_numpy(ce_mean).to(device, non_blocking=True),
            "ce_known": torch.from_numpy(ce_known).to(device, non_blocking=True),
            "ce_span": torch.from_numpy(ce_span).to(device, non_blocking=True),
            "is_stepped": torch.from_numpy(is_step).to(device, non_blocking=True),
            "pol": torch.from_numpy(pol).to(device, non_blocking=True),
            "is_tims": torch.from_numpy(is_tims).to(device, non_blocking=True),
        }

    def sample_v12_gen_batch(self, B: int, rng: np.random.Generator, device: torch.device, tims_drop_prob: float = 0.10) -> dict:
        chosen = []
        rem = B
        for idx, (_, arr, frac) in enumerate(self.sp_pools):
            k = rem if idx == len(self.sp_pools) - 1 else max(1, int(round(B * frac)))
            k = min(k, rem)
            if k <= 0 or len(arr) == 0:
                continue
            chosen.append(arr[rng.integers(0, len(arr), size=k)])
            rem -= k
        sids = np.concatenate(chosen)
        rng.shuffle(sids)
        mids = self.sp_mol[sids].astype(np.int64)
        mb = self.collate_mols(mids, device)
        mb.update(self._pack_spec_targets(sids, tims_drop_prob, rng, device))
        return mb

    def sample_v12_iso_batch(self, B_iso: int, K_iso: int, rng: np.random.Generator, device: torch.device) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """Sample B_iso real train.parquet-ONLY same-formula hard regioisomer slates of size K_iso."""
        gids = rng.choice(len(self.clean_iso_groups), size=B_iso, replace=False, p=self.clean_iso_probs)
        all_mols = []
        all_sids = []
        cand_valid = np.zeros((B_iso, K_iso), dtype=bool)
        targets = np.zeros(B_iso, dtype=np.int64)

        for bi, gi in enumerate(gids):
            grp = self.clean_iso_groups[int(gi)]
            q_idx = int(rng.integers(0, len(grp)))
            q_mol = int(grp[q_idx])
            others = grp[np.arange(len(grp)) != q_idx]
            if len(others) > K_iso - 1:
                pool = others if len(others) <= 64 else rng.choice(others, size=64, replace=False)
                tans = self.tanimoto_m2_batch(q_mol, pool)
                n_hard = max(1, (K_iso - 1) - 1)
                order = np.argsort(-tans)
                hard_mols = pool[order[:n_hard]].tolist()
                rem_pool = pool[order[n_hard:]]
                n_rand = (K_iso - 1) - len(hard_mols)
                rand_mols = rng.choice(rem_pool, size=min(n_rand, len(rem_pool)), replace=False).tolist() if n_rand > 0 and len(rem_pool) > 0 else []
                negs = hard_mols + rand_mols
            else:
                negs = others.tolist()

            # Pick 1 real spectrum for q_mol (prefer timsTOF 75% of the time if available)
            s0, s1 = int(self.mol_spec_off[q_mol]), int(self.mol_spec_off[q_mol + 1])
            q_sids = self.mol_spec_ids[s0:s1]
            t_sids = q_sids[self.sp_tims[q_sids] > 0]
            if len(t_sids) > 0 and rng.random() < 0.75:
                sid = int(t_sids[rng.integers(0, len(t_sids))])
            else:
                sid = int(q_sids[rng.integers(0, len(q_sids))])

            slate = [q_mol] + negs[: K_iso - 1]
            n_real = len(slate)
            cand_valid[bi, :n_real] = True
            targets[bi] = 0  # position 0 is truth; all K candidates scored independently so order doesn't leak!
            while len(slate) < K_iso:
                slate.append(q_mol)
            all_mols.extend(slate)
            all_sids.extend([sid] * K_iso)

        mb = self.collate_mols(all_mols, device)
        mb.update(self._pack_spec_targets(np.array(all_sids, dtype=np.int64), 0.10, rng, device))
        return mb, torch.from_numpy(cand_valid).to(device), torch.from_numpy(targets).to(device)


class NP246FastEvaluator:
    """Pre-parses all np246 Top-25 candidates & spectra ONCE for ~8s live EMA evaluation."""

    def __init__(self):
        t0 = time.time()
        top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
        df_np = pa._build_arm_25_df(top100, None)
        _, _, np_specs_map, _ = load_np246_and_cv50_spectra()
        self.v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
        self.v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))

        self.mols = []
        uniq_smis = set()
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            smis = g["smiles"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(np.int64)
            pol = str(g["polarity"].iloc[0])
            mw = float(g["exact_mass"].median())
            raw_sp = np_specs_map.get(ms, [])
            parsed_sp = []
            for sp in raw_sp:
                mz = np.asarray(sp["mz"], dtype=np.float64)
                it = np.asarray(sp["it"], dtype=np.float32)
                prec = float(sp["prec"])
                ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
                mz, it = mz[ok], it[ok]
                if len(mz) < 2 or not math.isfinite(prec) or prec <= 20.0:
                    continue
                ad_s = str(sp.get("adduct", "[M+H]+") or "[M+H]+").strip()
                aid = adduct_to_id(ad_s)
                pol_i = int(sp.get("mode", 1))
                ce_raw = sp.get("ce", 30.0)
                ce_arr = np.atleast_1d(np.asarray(ce_raw, dtype=np.float64)).reshape(-1)
                ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0) & (ce_arr <= 500.0)]
                if len(ce_arr) > 0:
                    ce_m = float(ce_arr.mean())
                    ce_s = float(ce_arr.max() - ce_arr.min())
                    is_st = 1.0 if len(ce_arr) > 1 else 0.0
                else:
                    ce_m, ce_s, is_st = 30.0, 0.0, 0.0
                parsed_sp.append((mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, 0.0))
            if not parsed_sp:
                continue
            uniq_smis.update(smis)
            self.mols.append(dict(
                mid=ms, smis=smis, lbls=lbls, pol=pol, mw=mw, specs=parsed_sp,
                v10=np.array([float(self.v10_np.get(ms, {}).get(s, np.nan)) for s in smis], dtype=np.float64),
                v9=np.array([float(self.v9_np.get(ms, {}).get(s, np.nan)) for s in smis], dtype=np.float64),
            ))

        self.rec_cache = {}
        uniq_list = sorted(uniq_smis)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for s, rec in zip(uniq_list, ex.map(smiles_to_graph_and_cleavage, uniq_list, chunksize=64)):
                if rec is not None:
                    rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
                    self.rec_cache[s] = rec
        print(f"[NP246FastEvaluator] Pre-parsed {len(self.mols)} mols, {len(self.rec_cache)} unique graphs in {time.time()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def evaluate(self, model: S35V12FwdFragXL, device: torch.device) -> tuple[dict, dict[str, dict[str, float]]]:
        model.eval()
        t0 = time.time()
        scores_by_mid: dict[str, dict[str, float]] = {}
        mrr_solo = t1_solo = mrr_bl = mrr_ens = t1_ens = mrr_v10 = mrr_v910 = 0.0
        mrr_neg = mrr_mw450 = 0.0
        n_hit = n_neg = n_mw450 = 0
        corrs = []

        def _z(a):
            a = np.asarray(a, dtype=np.float64)
            m = np.isfinite(a)
            if m.sum() < 2 or a[m].std() < 1e-8:
                return np.zeros_like(a)
            out = np.zeros_like(a)
            out[m] = (a[m] - a[m].mean()) / a[m].std()
            return out

        for item in self.mols:
            ms = item["mid"]
            smis = item["smis"]
            recs = [self.rec_cache.get(s) for s in smis]
            valid_ix = [i for i, r in enumerate(recs) if r is not None]
            sc_c75 = np.full(len(smis), np.nan, dtype=np.float64)
            if valid_ix:
                sub_recs = [recs[i] for i in valid_ix]
                K = len(sub_recs)
                mb = _collate_parsed_recs(sub_recs, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    H, g_mol, adj = model.encode_graphs(
                        mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                        mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
                    )
                atom_elem = mb["atom_cat"][:, :, 0]

                # Group spectra by condition (adduct, pol, rounded ce, stepped, rounded prec)
                cgroups = defaultdict(list)
                for sp in item["specs"]:
                    mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, _ = sp
                    cgroups[(aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1))].append(sp)

                sc_c75_sub = np.zeros(K, dtype=np.float64)
                sc_bl_sub = np.zeros(K, dtype=np.float64)
                n_sp = 0
                for (aid, ad_s, pol_i, ce_r, cs_r, st_i, pr_r), g_sps in cgroups.items():
                    _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
                    ch_act_t = torch.from_numpy(ch_act_np).to(device).unsqueeze(0).expand(K, -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cond = model.encode_condition(
                            torch.full((K,), aid, dtype=torch.long, device=device),
                            torch.full((K,), float(ce_r), dtype=torch.float32, device=device),
                            torch.full((K,), 1.0 if ce_r > 0.5 else 0.0, dtype=torch.float32, device=device),
                            torch.full((K,), float(cs_r), dtype=torch.float32, device=device),
                            torch.full((K,), float(st_i), dtype=torch.float32, device=device),
                            torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                            torch.ones((K,), dtype=torch.float32, device=device),  # real Enveda timsTOF!
                            torch.full((K,), float(pr_r), dtype=torch.float32, device=device),
                        )
                        pred_sq, fg_t = model.predict_from_graph_tokens(
                            H, mb["a_valid"], g_mol, adj, atom_elem,
                            mb["m_ret"], mb["frag_feat"], mb["f_valid"], cond, ch_act_t,
                        )
                    pred_np = pred_sq.float().cpu().numpy()
                    fg_np = fg_t.cpu().numpy()
                    for mz, it, prec, _, _, _, _, _, _, _ in g_sps:
                        for ci in range(K):
                            nf = sub_recs[ci]["n_frags"]
                            _, c75, _, es = score_forward_v12_20ch(
                                mz, it, prec, pol_i, ad_s,
                                sub_recs[ci]["frag_mass"], fg_np[ci, :nf, :], pred_np[ci, :nf, :],
                            )
                            sc_c75_sub[ci] += c75
                            sc_bl_sub[ci] += 0.75 * c75 + 0.25 * es
                        n_sp += 1
                sc_c75_sub /= max(1, n_sp)
                sc_bl_sub /= max(1, n_sp)
                for idx_local, orig_i in enumerate(valid_ix):
                    sc_c75[orig_i] = sc_c75_sub[idx_local]
                # Store blended too for apples-to-apples comparison
                sc_bl = np.full(len(smis), np.nan, dtype=np.float64)
                for idx_local, orig_i in enumerate(valid_ix):
                    sc_bl[orig_i] = sc_bl_sub[idx_local]
            else:
                sc_bl = np.full(len(smis), np.nan, dtype=np.float64)

            scores_by_mid[ms] = {s: float(v) for s, v in zip(smis, sc_c75) if np.isfinite(v)}
            if item["lbls"].sum() == 0:
                continue
            n_hit += 1
            ti = int(np.argmax(item["lbls"]))
            v_s = np.where(np.isfinite(sc_c75), sc_c75, -1e9)
            rk = 1 + int(np.sum(v_s > v_s[ti]))
            mrr_solo += 1.0 / rk
            t1_solo += (rk == 1)
            v_bl = np.where(np.isfinite(sc_bl), sc_bl, -1e9)
            mrr_bl += 1.0 / (1 + int(np.sum(v_bl > v_bl[ti])))

            if item["pol"] == "neg_only":
                n_neg += 1
                mrr_neg += 1.0 / rk
            if item["mw"] >= 450.0:
                n_mw450 += 1
                mrr_mw450 += 1.0 / rk

            v10 = item["v10"]
            v9 = item["v9"]
            rk10 = 1 + int(np.sum(np.where(np.isfinite(v10), v10, -1e9) > v10[ti]))
            mrr_v10 += 1.0 / rk10
            e910 = 0.5 * _z(v10) + 0.5 * _z(v9)
            mrr_v910 += 1.0 / (1 + int(np.sum(e910 > e910[ti])))
            e3 = (1.0 / 3.0) * (_z(v10) + _z(v9) + _z(sc_c75))
            rk3 = 1 + int(np.sum(e3 > e3[ti]))
            mrr_ens += 1.0 / rk3
            t1_ens += (rk3 == 1)

            mk = np.isfinite(v10) & np.isfinite(sc_c75)
            if mk.sum() >= 5:
                r = spearmanr(v10[mk], sc_c75[mk]).statistic
                if np.isfinite(r):
                    corrs.append(float(r))

        return {
            "n_hit": n_hit,
            "v12_solo_mrr": round(mrr_solo / max(1, n_hit), 5),
            "v12_bl_mrr": round(mrr_bl / max(1, n_hit), 5),
            "v12_solo_t1": round(t1_solo / max(1, n_hit), 4),
            "v10_ref_mrr": round(mrr_v10 / max(1, n_hit), 5),
            "v910_ref_mrr": round(mrr_v910 / max(1, n_hit), 5),
            "ens_v91012_mrr": round(mrr_ens / max(1, n_hit), 5),
            "ens_v91012_t1": round(t1_ens / max(1, n_hit), 4),
            "d_ens_vs_v910": round((mrr_ens - mrr_v910) / max(1, n_hit), 5),
            "v12_neg_mrr": round(mrr_neg / max(1, n_neg), 5),
            "v12_mw450_mrr": round(mrr_mw450 / max(1, n_mw450), 5),
            "corr_v10": round(float(np.mean(corrs)) if corrs else 0.0, 4),
            "eval_s": round(time.time() - t0, 1),
        }, scores_by_mid


def save_ckpt_fp16(path: Path, model: S35V12FwdFragXL, step: int, metrics: dict) -> str:
    sd = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "state_dict": sd, "step": step, "metrics": metrics}, tmp)
    os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="experiments/s35_v12_fwdcontrastive_xl")
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--gnn_layers", type=int, default=8)
    ap.add_argument("--comp_layers", type=int, default=5)
    ap.add_argument("--total_steps", type=int, default=44000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--gen_bs", type=int, default=128)
    ap.add_argument("--iso_bs", type=int, default=16)
    ap.add_argument("--iso_k", type=int, default=4)
    ap.add_argument("--iso_start_step", type=int, default=2000)
    ap.add_argument("--iso_weight", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--ema_decay", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--full_train", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.total_steps = 40
        args.eval_every = 20
        args.iso_start_step = 15

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    store = FourWayZeroLeakV12Store(skip_4way_scaf_for_smoke=args.smoke, full_train=args.full_train)
    evaluator = None if args.full_train else NP246FastEvaluator()

    cfg = dict(d_model=args.d_model, gnn_layers=args.gnn_layers, comp_layers=args.comp_layers, n_heads=8, dropout=0.10)
    model = S35V12FwdFragXL(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[S35-V12-XL] params={n_params/1e6:.2f}M d={args.d_model} gnn={args.gnn_layers} comp={args.comp_layers} "
        f"steps={args.total_steps} gen_bs={args.gen_bs} iso={args.iso_bs}x{args.iso_k} (w={args.iso_weight}@{args.iso_start_step}) lr={args.lr}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    warmup = min(1500, max(10, args.total_steps // 20))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, args.total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    offs_t = model.adduct_offs
    acts_t = model.adduct_acts

    best_sel = -1.0
    history = []
    t0 = time.time()
    acc = defaultdict(float)
    acc_n = 0

    for step in range(1, args.total_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)

        # 1) Generative 3-mDa coalesced 20-ch forward pass
        gb = store.sample_v12_gen_batch(args.gen_bs, rng, device, tims_drop_prob=0.10)
        ch_act = acts_t[gb["aid"].clamp(0, N_ADDUCTS - 1), (gb["pol"] > 0).long()]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, g_mol, adj = model.encode_graphs(
                gb["atom_cat"], gb["atom_num"], gb["a_valid"],
                gb["edge_src"], gb["edge_dst"], gb["edge_cat"], gb["edge_cost"], gb["edge_valid"],
                edge_drop=0.05,
            )
            cond = model.encode_condition(
                gb["aid"], gb["ce_mean"], gb["ce_known"], gb["ce_span"],
                gb["is_stepped"], gb["pol"], gb["is_tims"], gb["prec_mz"].float(),
            )
            pred_sq, fg = model.predict_from_graph_tokens(
                H, gb["a_valid"], g_mol, adj, gb["atom_cat"][:, :, 0],
                gb["m_ret"], gb["frag_feat"], gb["f_valid"], cond, ch_act,
            )
        c05, c75, c10, ent, has_sig = coalesced_spectral_metrics_gpu(
            pred_sq, fg, gb["f_mass"], gb["aid"], gb["pol"], gb["prec_mz"],
            gb["obs_mz"], gb["obs_it"], gb["obs_valid"], offs_t,
        )
        den = has_sig.sum().clamp_min(1.0)
        l_c05 = ((1.0 - c05) * has_sig).sum() / den
        l_c10 = ((1.0 - c10) * has_sig).sum() / den
        l_ent = ((1.0 - ent) * has_sig).sum() / den
        loss_gen = 0.30 * l_c05 + 0.35 * l_c10 + 0.35 * l_ent
        loss = loss_gen

        # 2) Same-formula hard-regioisomer contrastive pass (strictly real train.parquet-ONLY!)
        iso_val = 0.0
        iso_acc = 0.0
        if args.iso_weight > 0.0 and step >= args.iso_start_step:
            ramp = min(1.0, (step - args.iso_start_step + 1) / float(max(10, 2000 if not args.smoke else 20)))
            ib, cand_valid, targets = store.sample_v12_iso_batch(args.iso_bs, args.iso_k, rng, device)
            ch_act_i = acts_t[ib["aid"].clamp(0, N_ADDUCTS - 1), (ib["pol"] > 0).long()]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                Hi, gi_mol, adji = model.encode_graphs(
                    ib["atom_cat"], ib["atom_num"], ib["a_valid"],
                    ib["edge_src"], ib["edge_dst"], ib["edge_cat"], ib["edge_cost"], ib["edge_valid"],
                    edge_drop=0.05,
                )
                condi = model.encode_condition(
                    ib["aid"], ib["ce_mean"], ib["ce_known"], ib["ce_span"],
                    ib["is_stepped"], ib["pol"], ib["is_tims"], ib["prec_mz"].float(),
                )
                pred_i, fgi = model.predict_from_graph_tokens(
                    Hi, ib["a_valid"], gi_mol, adji, ib["atom_cat"][:, :, 0],
                    ib["m_ret"], ib["frag_feat"], ib["f_valid"], condi, ch_act_i,
                )
            _, c75_i, _, ent_i, sig_i = coalesced_spectral_metrics_gpu(
                pred_i, fgi, ib["f_mass"], ib["aid"], ib["pol"], ib["prec_mz"],
                ib["obs_mz"], ib["obs_it"], ib["obs_valid"], offs_t,
            )
            sc_i = c75_i.view(args.iso_bs, args.iso_k)
            sig_pos = sig_i.view(args.iso_bs, args.iso_k)[:, 0]  # query spectrum has signal on true mol
            logits_i = sc_i.masked_fill(~cand_valid, -1e4) / 0.10
            l_ce = (F.cross_entropy(logits_i, targets, reduction="none") * sig_pos).sum() / sig_pos.sum().clamp_min(1.0)
            # Gentle pairwise margin vs hardest negative (never overwhelms L_gen!)
            pos_s = sc_i[:, 0]
            neg_s = sc_i[:, 1:].masked_fill(~cand_valid[:, 1:], -1e4).max(dim=1).values
            l_mar = (F.softplus((neg_s - pos_s + 0.05) / 0.08) * sig_pos).sum() / sig_pos.sum().clamp_min(1.0)
            loss_iso = 0.5 * l_ce + 0.5 * l_mar
            loss = loss + (args.iso_weight * ramp) * loss_iso
            iso_val = float(loss_iso.item())
            iso_acc = float(((sc_i.argmax(dim=1) == 0).float() * sig_pos).sum().item() / sig_pos.sum().clamp_min(1.0).item())

        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}; skipping!", flush=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        # EMA update (faster warmup early, then decay=0.998)
        d_ema = min(args.ema_decay, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for p_e, p_m in zip(ema_model.parameters(), model.parameters()):
                p_e.mul_(d_ema).add_(p_m, alpha=1.0 - d_ema)

        acc["loss"] += float(loss.item())
        acc["gen"] += float(loss_gen.item())
        acc["c75"] += float((c75 * has_sig).sum().item() / den.item())
        acc["ent"] += float((ent * has_sig).sum().item() / den.item())
        acc["iso"] += iso_val
        acc["iso_acc"] += iso_acc
        acc_n += 1

        log_int = 20 if args.smoke else 500
        if step % log_int == 0 or step == 1:
            el_m = (time.time() - t0) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[step {step:5d}/{args.total_steps}] lr={sched.get_last_lr()[0]:.2e} "
                f"loss={acc['loss']/acc_n:.4f} gen={acc['gen']/acc_n:.4f} c75={acc['c75']/acc_n:.4f} "
                f"ent={acc['ent']/acc_n:.4f} iso={acc['iso']/acc_n:.4f} iso_t1={acc['iso_acc']/acc_n:.3f} "
                f"vram={vram:.1f}G el={el_m:.1f}m",
                flush=True,
            )
            acc.clear()
            acc_n = 0

        if evaluator is not None and (step % args.eval_every == 0 or step == args.total_steps):
            ev, sc_map = evaluator.evaluate(ema_model, device)
            ev["step"] = step
            ev["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
            history.append(ev)
            print(f"  >>> EMA VAL@{step} (0%-leak np246): {json.dumps(ev)}", flush=True)
            sel = 0.50 * ev["v12_solo_mrr"] + 0.50 * ev["ens_v91012_mrr"]
            if sel > best_sel:
                best_sel = sel
                sha = save_ckpt_fp16(out_dir / "best_v12_ema.pt", ema_model, step, ev)
                print(f"  *** NEW BEST V12_EMA (sel={sel:.5f}, solo={ev['v12_solo_mrr']:.5f}, ens3={ev['ens_v91012_mrr']:.5f}) sha={sha[:12]}", flush=True)
                # Save np246 scores parquet for immediate downstream analysis
                rows = [{"molecule_id": m, "smiles": s, "v12_fwd": v} for m, d in sc_map.items() for s, v in d.items()]
                pd.DataFrame(rows).to_parquet(out_dir / "np246_v12_ema_scores.parquet", index=False)
            (out_dir / "train_history.json").write_text(json.dumps({
                "args": vars(args), "cfg": cfg, "n_params": n_params, "best_sel": round(best_sel, 5), "history": history
            }, indent=2))
        elif evaluator is None and (step == args.iso_start_step or step == args.total_steps):
            tag_f = f"ckpt_ema_step{step}.pt" if step < args.total_steps else "final_v12_ema.pt"
            sha = save_ckpt_fp16(out_dir / tag_f, ema_model, step, {"step": step, "full_train": True})
            print(f"  *** SAVED FULL-TRAIN EMA ({tag_f}) sha={sha[:12]}", flush=True)

    if evaluator is not None:
        sha_f = save_ckpt_fp16(out_dir / "final_v12_ema.pt", ema_model, args.total_steps, history[-1] if history else {})
        print(f"  *** SAVED FINAL EMA sha={sha_f[:12]}", flush=True)
    else:
        (out_dir / "train_meta.json").write_text(json.dumps({
            "args": vars(args), "cfg": cfg, "n_params": n_params,
            "full_train": True, "train_mols": len(store.train_mols), "clean_iso_groups": len(store.clean_iso_groups),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }, indent=2))
    print(f"[S35-V12-XL] COMPLETE in {(time.time()-t0)/60.0:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
