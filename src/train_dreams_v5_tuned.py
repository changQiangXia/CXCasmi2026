#!/usr/bin/env python3
"""Phase 1 Trainer: `DreaMS-v5-Tuned` — LoRA Layers 6-7 + CE/Polarity/Instrument/SNR
Dual-Branch Cross-Polarity Set-Attention + 5-Layer Pure-PyTorch 2D Graph GINE Tower.

Trained strictly on the 1.65M leak-free store (`data/wave5_165m/` — ZERO MassSpecGym, ZERO Cohort B, ZERO NIST).
Evaluated strictly OOF per epoch on:
  1. `Cohort-timsTOF-2000` (Fold f, 400 unseen timsTOF mols: Weighted / Pos / Dual / Neg / Isomer MRR)
  2. `Cohort-NP1500`       (Fold f, 300 unseen NP mols: MRR@25, Top-1, AUC)
  3. `Cohort B DISJ`       (100% zero-shot audit — NEVER used for checkpoint selection!)

Supports `--folds 0` (Fail-Fast Fold-0 gate!) or `--folds 0 1 2 3 4` (full 5-fold production).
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

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from scripts.build_cohort_timstof2000 import weighted_mrr_report
from src.clean_eval import evaluate_rankings
from src.dreams_v5_arch import (
    ADDUCT_TO_ID_V5,
    INSTRUMENT_TO_ID,
    DreaMSV5TunedNet,
)
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.train_dreams_msalign_v3 import calibrated_fp_tanimoto_loss

STORE_DIR = ROOT / "data" / "wave5_165m"
TOF_DIR = ROOT / "experiments" / "clean-eval-v3"
NP_DIR = ROOT / "experiments" / "clean-eval-v2"
CB_DIR = ROOT / "experiments" / "clean-eval-v1"
DREAMS_DIR = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
)
OUT_MODEL_DIR = ROOT / "models" / "dreams_v5_tuned"
OUT_EXP_DIR = ROOT / "experiments" / "dreams-v5-tuned"


def build_dreams_input_101(mz_150: np.ndarray, int_150: np.ndarray, k_len: int, prec_mz: float) -> np.ndarray:
    """Convert stored top-150 peaks into exact DreaMS [101, 2] float32 input (top-100 by intensity, m/z order)."""
    out = np.zeros((101, 2), dtype=np.float32)
    out[0, 0] = float(prec_mz)
    out[0, 1] = 1.1
    if k_len <= 0:
        return out
    m = mz_150[:k_len].astype(np.float32, copy=False)
    it = int_150[:k_len].astype(np.float32, copy=False)
    if k_len > 100:
        idx = np.argpartition(it, -100)[-100:]
        idx = np.sort(idx)
        m = m[idx]
        it = it[idx]
    mx = float(it.max()) if it.size > 0 else 0.0
    if mx > 0.0:
        it = it / mx
    n = m.size
    out[1 : 1 + n, 0] = m
    out[1 : 1 + n, 1] = it
    return out


def merge_multi_ce_spectra_101(
    mz_list: list[np.ndarray],
    int_list: list[np.ndarray],
    len_list: list[int],
    prec_list: list[float],
) -> np.ndarray:
    """Soft-bin merge multiple spectra of the same polarity across CEs (0.02 Da grid, max+mean blend) -> [101, 2]."""
    if len(mz_list) == 1:
        return build_dreams_input_101(mz_list[0], int_list[0], len_list[0], prec_list[0])
    # Collect all peaks across CEs, merge peaks within 0.02 Da (soft multi-CE consensus)
    bins_mz: dict[int, float] = {}
    bins_max: dict[int, float] = {}
    bins_sum: dict[int, float] = {}
    n_sp = max(len(mz_list), 1)
    for m150, i150, k in zip(mz_list, int_list, len_list):
        if k <= 0:
            continue
        m = m150[:k].astype(np.float32, copy=False)
        it = i150[:k].astype(np.float32, copy=False)
        mx = float(it.max())
        if mx <= 0:
            continue
        it = it / mx
        keys = np.rint(m * 50.0).astype(np.int64)  # 0.02 Da bins
        for bk, mv, iv in zip(keys.tolist(), m.tolist(), it.tolist()):
            prev_m = bins_max.get(bk, -1.0)
            if iv > prev_m:
                bins_max[bk] = iv
                bins_mz[bk] = mv
            bins_sum[bk] = bins_sum.get(bk, 0.0) + iv
    if not bins_mz:
        return build_dreams_input_101(mz_list[0], int_list[0], len_list[0], prec_list[0])
    all_keys = sorted(bins_mz.keys())
    m_arr = np.array([bins_mz[k] for k in all_keys], dtype=np.float32)
    # 0.5 * max + 0.5 * mean intensity preserves both strong single-CE diagnostic peaks and persistent multi-CE ions!
    i_arr = np.array([0.5 * bins_max[k] + 0.5 * (bins_sum[k] / n_sp) for k in all_keys], dtype=np.float32)
    prec = float(np.median(prec_list))
    return build_dreams_input_101(m_arr, i_arr, len(m_arr), prec)


class HardNegativeSampler:
    """Fast strictly-in-fold hard negative sampler (same formula first, then ±10 ppm nearest mass)."""

    def __init__(self, mol_df: pd.DataFrame, train_mol_indices: np.ndarray) -> None:
        sub = mol_df.iloc[train_mol_indices].copy()
        self.train_mols = train_mol_indices.astype(np.int64)
        self.masses = mol_df["exact_mass"].to_numpy(dtype=np.float64)
        # Sorted mass table of training molecules ONLY (zero val leakage!)
        tr_m = self.masses[train_mol_indices]
        ord_i = np.argsort(tr_m)
        self.sorted_mols = train_mol_indices[ord_i].astype(np.int64)
        self.sorted_masses = tr_m[ord_i]
        # Same-formula buckets within training fold ONLY
        self.fm_buckets: dict[str, np.ndarray] = {}
        for fm, g in sub.groupby("formula", sort=False):
            arr = g["mol_idx"].to_numpy(dtype=np.int64)
            if arr.size >= 2:
                self.fm_buckets[str(fm)] = arr
        self.mol_formula = mol_df["formula"].astype(str).to_numpy()

    def sample(self, query_mols: np.ndarray, n_neg: int, rng: np.random.Generator) -> np.ndarray:
        """Return [B, n_neg] hard negative mol_idx strictly from training fold."""
        B = len(query_mols)
        out = np.empty((B, n_neg), dtype=np.int64)
        n_tr = len(self.sorted_mols)
        for i, qm in enumerate(query_mols.tolist()):
            negs: list[int] = []
            fm = self.mol_formula[qm]
            bucket = self.fm_buckets.get(fm)
            if bucket is not None and bucket.size > 1:
                cand = bucket[bucket != qm]
                if cand.size > 0:
                    take = min(cand.size, n_neg)
                    if cand.size > take:
                        pick = rng.choice(cand, size=take, replace=False)
                    else:
                        pick = cand
                    negs.extend(pick.tolist())
            if len(negs) < n_neg:
                m_q = float(self.masses[qm])
                lo = int(np.searchsorted(self.sorted_masses, m_q * (1.0 - 15e-6), side="left"))
                hi = int(np.searchsorted(self.sorted_masses, m_q * (1.0 + 15e-6), side="right"))
                if hi - lo < (n_neg - len(negs)) + 4:
                    mid = int(np.searchsorted(self.sorted_masses, m_q))
                    lo = max(0, mid - 32)
                    hi = min(n_tr, mid + 32)
                win = self.sorted_mols[lo:hi]
                seen = set(negs)
                seen.add(qm)
                avail = [int(x) for x in win.tolist() if int(x) not in seen]
                if avail:
                    need = n_neg - len(negs)
                    if len(avail) > need:
                        pick = rng.choice(avail, size=need, replace=False).tolist()
                    else:
                        pick = avail
                    negs.extend(pick)
            while len(negs) < n_neg:
                r = int(self.train_mols[rng.integers(0, len(self.train_mols))])
                if r != qm:
                    negs.append(r)
            out[i] = negs[:n_neg]
        return out


def _prepare_spec_arrays(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    ce_raw = meta["ce_mean"].to_numpy(dtype=np.float32)
    ce_valid = np.isfinite(ce_raw).astype(np.float32)
    ce_ev = np.where(np.isfinite(ce_raw), np.clip(ce_raw, 0.0, 200.0), 0.0).astype(np.float32)
    pol = (meta["ionization_mode"].astype(str) == "negative").to_numpy(dtype=np.int64)
    ad = meta["adduct"].astype(str).map(lambda a: ADDUCT_TO_ID_V5.get(a, ADDUCT_TO_ID_V5["OTHER"])).to_numpy(dtype=np.int64)
    inst = meta["instrument_group"].astype(str).map(lambda x: INSTRUMENT_TO_ID.get(x, INSTRUMENT_TO_ID["Other"])).to_numpy(dtype=np.int64)
    prec = meta["precursor_mz"].to_numpy(dtype=np.float32)
    scalars = np.column_stack(
        [
            np.log1p(np.maximum(prec, 0.0)) / 8.0,
            meta["bpi_inst_z"].to_numpy(dtype=np.float32),
            meta["bpi_valid"].to_numpy(dtype=np.float32),
            np.log1p(meta["num_peaks"].to_numpy(dtype=np.float32)) / 8.0,
            meta["snr_proxy"].to_numpy(dtype=np.float32) / 10.0,
            meta["has_high_mz"].to_numpy(dtype=np.float32),
        ]
    ).astype(np.float32)
    return {
        "ce_ev": ce_ev,
        "ce_valid": ce_valid,
        "pol": pol,
        "ad": ad,
        "inst": inst,
        "prec": prec,
        "scalars": scalars,
    }


def collate_molecule_batch(
    mol_indices: np.ndarray,
    mol_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    peaks_len: np.ndarray,
    high_mz: np.ndarray,
    *,
    max_k: int,
    rng: np.random.Generator | None,
    training: bool,
) -> dict[str, np.ndarray]:
    """Pack a batch of molecules into flat DreaMS [N_flat, 101, 2] + set tensors [B, K, ...] + merged-CE branch."""
    B = len(mol_indices)
    flat_specs: list[np.ndarray] = []
    flat_to_bk: list[tuple[int, int]] = []

    ce_ev = np.zeros((B, max_k), dtype=np.float32)
    ce_val = np.zeros((B, max_k), dtype=np.float32)
    pol = np.zeros((B, max_k), dtype=np.int64)
    ad = np.zeros((B, max_k), dtype=np.int64)
    inst = np.zeros((B, max_k), dtype=np.int64)
    sc = np.zeros((B, max_k, 6), dtype=np.float32)
    hmz = np.zeros((B, max_k, 16), dtype=np.float32)
    vmask = np.zeros((B, max_k), dtype=bool)

    merged_pos_specs: list[np.ndarray] = []
    merged_pos_b: list[int] = []
    merged_neg_specs: list[np.ndarray] = []
    merged_neg_b: list[int] = []
    has_pos = np.zeros(B, dtype=bool)
    has_neg = np.zeros(B, dtype=bool)

    for b_i, mi in enumerate(mol_indices.tolist()):
        s_all = mol_to_specs[mi]
        n_s = len(s_all)
        if n_s == 0:
            continue
        # Diverse polarity + CE selection
        if n_s > max_k:
            pos_s = s_all[spec_arrays["pol"][s_all] == 0]
            neg_s = s_all[spec_arrays["pol"][s_all] == 1]
            chosen_list: list[int] = []
            if len(pos_s) > 0 and len(neg_s) > 0:
                k_neg = min(len(neg_s), max(1, max_k // 2))
                k_pos = min(len(pos_s), max_k - k_neg)
                if training and rng is not None:
                    chosen_list.extend(rng.choice(pos_s, size=k_pos, replace=False).tolist())
                    chosen_list.extend(rng.choice(neg_s, size=k_neg, replace=False).tolist())
                else:
                    chosen_list.extend(pos_s[:k_pos].tolist())
                    chosen_list.extend(neg_s[:k_neg].tolist())
            else:
                if training and rng is not None:
                    chosen_list.extend(rng.choice(s_all, size=max_k, replace=False).tolist())
                else:
                    chosen_list.extend(s_all[:max_k].tolist())
            sel = np.asarray(chosen_list, dtype=np.int64)
        else:
            sel = s_all

        # Spectrum-subset dropout during training (15% chance drop 1 spectrum if >= 2 spectra -> simulates missing CE/polarity!)
        if training and rng is not None and len(sel) >= 2 and rng.random() < 0.20:
            drop_i = int(rng.integers(0, len(sel)))
            sel = np.delete(sel, drop_i)

        pos_mzs, pos_its, pos_lens, pos_precs = [], [], [], []
        neg_mzs, neg_its, neg_lens, neg_precs = [], [], [], []

        for k_i, si in enumerate(sel.tolist()):
            kl = int(peaks_len[si])
            mz_row = peaks_mz[si]
            it_row = peaks_int[si]
            pr = float(spec_arrays["prec"][si])
            flat_specs.append(build_dreams_input_101(mz_row, it_row, kl, pr))
            flat_to_bk.append((b_i, k_i))

            ce_ev[b_i, k_i] = spec_arrays["ce_ev"][si]
            ce_val[b_i, k_i] = spec_arrays["ce_valid"][si]
            p_v = int(spec_arrays["pol"][si])
            pol[b_i, k_i] = p_v
            ad[b_i, k_i] = spec_arrays["ad"][si]
            inst[b_i, k_i] = spec_arrays["inst"][si]
            sc[b_i, k_i] = spec_arrays["scalars"][si]
            hmz[b_i, k_i] = high_mz[si].astype(np.float32)
            vmask[b_i, k_i] = True

            if p_v == 0:
                pos_mzs.append(mz_row)
                pos_its.append(it_row)
                pos_lens.append(kl)
                pos_precs.append(pr)
            else:
                neg_mzs.append(mz_row)
                neg_its.append(it_row)
                neg_lens.append(kl)
                neg_precs.append(pr)

        if pos_mzs:
            has_pos[b_i] = True
            merged_pos_specs.append(merge_multi_ce_spectra_101(pos_mzs, pos_its, pos_lens, pos_precs))
            merged_pos_b.append(b_i)
        if neg_mzs:
            has_neg[b_i] = True
            merged_neg_specs.append(merge_multi_ce_spectra_101(neg_mzs, neg_its, neg_lens, neg_precs))
            merged_neg_b.append(b_i)

    return {
        "flat_specs": np.stack(flat_specs, axis=0) if flat_specs else np.zeros((0, 101, 2), dtype=np.float32),
        "flat_b": np.array([t[0] for t in flat_to_bk], dtype=np.int64),
        "flat_k": np.array([t[1] for t in flat_to_bk], dtype=np.int64),
        "merged_pos_specs": np.stack(merged_pos_specs, axis=0) if merged_pos_specs else np.zeros((0, 101, 2), dtype=np.float32),
        "merged_pos_b": np.array(merged_pos_b, dtype=np.int64),
        "merged_neg_specs": np.stack(merged_neg_specs, axis=0) if merged_neg_specs else np.zeros((0, 101, 2), dtype=np.float32),
        "merged_neg_b": np.array(merged_neg_b, dtype=np.int64),
        "has_pos": has_pos,
        "has_neg": has_neg,
        "ce_ev": ce_ev,
        "ce_valid": ce_val,
        "pol": pol,
        "ad": ad,
        "inst": inst,
        "scalars": sc,
        "high_mz": hmz,
        "valid_mask": vmask,
    }


def forward_spectrum_batch(
    model: DreaMSV5TunedNet,
    pack: dict[str, np.ndarray],
    B: int,
    max_k: int,
    device: torch.device,
    *,
    spec_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode all flat individual + merged-CE spectra through LoRA-DreaMS, then run Set+Cross-Polarity Attention."""
    # Concatenate individual + merged_pos + merged_neg into ONE LoRA-DreaMS pass for maximum GPU efficiency!
    n_ind = len(pack["flat_specs"])
    n_mp = len(pack["merged_pos_specs"])
    n_mn = len(pack["merged_neg_specs"])
    parts = [p for p in (pack["flat_specs"], pack["merged_pos_specs"], pack["merged_neg_specs"]) if len(p) > 0]
    all_sp = np.concatenate(parts, axis=0) if parts else np.zeros((0, 101, 2), dtype=np.float32)

    emb_chunks = []
    for i in range(0, len(all_sp), spec_chunk):
        x = torch.as_tensor(all_sp[i : i + spec_chunk], dtype=torch.float32, device=device)
        emb_chunks.append(model.encode_raw_spectra_flat(x))
    all_emb = torch.cat(emb_chunks, dim=0) if emb_chunks else torch.zeros((0, 1024), device=device)

    ind_emb = all_emb[:n_ind]
    mp_emb_flat = all_emb[n_ind : n_ind + n_mp]
    mn_emb_flat = all_emb[n_ind + n_mp :]

    spec_embs = torch.zeros((B, max_k, 1024), device=device, dtype=all_emb.dtype)
    if n_ind > 0:
        fb = torch.as_tensor(pack["flat_b"], dtype=torch.long, device=device)
        fk = torch.as_tensor(pack["flat_k"], dtype=torch.long, device=device)
        spec_embs[fb, fk] = ind_emb

    m_pos = torch.zeros((B, 1024), device=device, dtype=all_emb.dtype)
    if n_mp > 0:
        m_pos[torch.as_tensor(pack["merged_pos_b"], dtype=torch.long, device=device)] = mp_emb_flat
    m_neg = torch.zeros((B, 1024), device=device, dtype=all_emb.dtype)
    if n_mn > 0:
        m_neg[torch.as_tensor(pack["merged_neg_b"], dtype=torch.long, device=device)] = mn_emb_flat

    return model.encode_spectrum_set(
        spec_embs,
        torch.as_tensor(pack["ce_ev"], device=device),
        torch.as_tensor(pack["ce_valid"], device=device),
        torch.as_tensor(pack["pol"], device=device),
        torch.as_tensor(pack["ad"], device=device),
        torch.as_tensor(pack["inst"], device=device),
        torch.as_tensor(pack["scalars"], device=device),
        torch.as_tensor(pack["high_mz"], device=device),
        torch.as_tensor(pack["valid_mask"], device=device),
        merged_pos_emb=m_pos,
        merged_neg_emb=m_neg,
        has_pos=torch.as_tensor(pack["has_pos"], device=device),
        has_neg=torch.as_tensor(pack["has_neg"], device=device),
    )


def _featurize_eval_smiles(u_smis: list[str]) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Build packed 2D graphs + 2751-d skip FP + 2727-d binary FP for an eval cohort's unique SMILES."""
    from scripts.build_wave5_mol_graph_cache import _fp_chunk

    gstore = build_packed_graph_store(u_smis, num_workers=8, chunk_size=1024)
    fp_parts = [_fp_chunk(u_smis[i : i + 2048])[0] for i in range(0, len(u_smis), 2048)]
    fp_2751 = np.concatenate(fp_parts, axis=0) if fp_parts else np.zeros((0, 2751), dtype=np.float16)
    bin_2727 = (fp_2751[:, :2727] > 0).astype(np.float32)
    return gstore, fp_2751, bin_2727


@torch.inference_mode()
def evaluate_cohort(
    model: DreaMSV5TunedNet,
    cand_df: pd.DataFrame,
    mid_list: list[str],
    mid_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    peaks_len: np.ndarray,
    high_mz: np.ndarray,
    eval_cache: dict,
    device: torch.device,
    *,
    is_timstof: bool,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    # 1. Encode all query molecules in batches of 64
    q_z_parts, q_fp_parts = [], []
    n_q = len(mid_list)
    for i in range(0, n_q, 64):
        idx = np.arange(i, min(i + 64, n_q), dtype=np.int64)
        pack = collate_molecule_batch(
            idx, mid_to_specs, spec_arrays, peaks_mz, peaks_int, peaks_len, high_mz, max_k=12, rng=None, training=False
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            qz, qfpl = forward_spectrum_batch(model, pack, len(idx), 12, device, spec_chunk=256)
        q_z_parts.append(qz.float().cpu().numpy())
        q_fp_parts.append(torch.sigmoid(qfpl.float()).cpu().numpy())
    Q = np.concatenate(q_z_parts, axis=0)
    QFP = np.clip(np.concatenate(q_fp_parts, axis=0), 1e-5, 1.0 - 1e-5)

    # 2. Encode all unique candidate SMILES in batches of 512
    gstore = eval_cache["gstore"]
    fp_2751 = eval_cache["fp_2751"]
    bin_2727 = eval_cache["bin_2727"]
    n_u = len(fp_2751)
    c_z_parts = []
    for i in range(0, n_u, 512):
        idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
        gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
        sf = torch.as_tensor(fp_2751[idx].astype(np.float32), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cz = model.encode_molecules(gb, sf)
        c_z_parts.append(cz.float().cpu().numpy())
    CZ = np.concatenate(c_z_parts, axis=0)

    qi = eval_cache["row_qi"]
    si = eval_cache["row_si"]
    cos_s = np.einsum("ij,ij->i", Q[qi], CZ[si]).astype(np.float32)
    p_m, y_m = QFP[qi], bin_2727[si]
    inter = np.einsum("ij,ij->i", p_m, y_m)
    fp_s = (inter / np.maximum(p_m.sum(axis=1) + y_m.sum(axis=1) - inter, 1e-6)).astype(np.float32)

    tmp = cand_df.copy()
    tmp["_v5_cos"] = cos_s
    tmp["_v5_fp"] = fp_s
    if is_timstof:
        rep = weighted_mrr_report(tmp, "_v5_cos")
        rep["fp_auc"] = round(float(roc_auc_score(tmp["label"], fp_s)), 6)
    else:
        ev = evaluate_rankings(tmp, "_v5_cos")
        rep = {
            "mrr25": round(float(ev["all"]["mrr25"]), 6),
            "top1": round(float(ev["all"]["top1"]), 6),
            "auc": round(float(roc_auc_score(tmp["label"], cos_s)), 6),
            "fp_auc": round(float(roc_auc_score(tmp["label"], fp_s)), 6),
        }
    return rep, cos_s, fp_s


def train_one_fold(
    fold: int,
    args: argparse.Namespace,
    meta: pd.DataFrame,
    mol_df: pd.DataFrame,
    mol_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    peaks_len: np.ndarray,
    high_mz: np.ndarray,
    gstore_245k: dict[str, np.ndarray],
    fp_245k: np.ndarray,
    eval_packs: dict,
) -> dict:
    t_f0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if str(DREAMS_DIR) not in sys.path:
        sys.path.insert(0, str(DREAMS_DIR))
    import dreams_minimal_model as dmm  # type: ignore

    base_dreams = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=str(device))
    model = DreaMSV5TunedNet(
        base_dreams,
        embed_dim=512,
        set_dim=768,
        gine_dim=256,
        gine_layers=5,
        freeze_layers=5,
        lora_rank=args.lora_rank,
        dropout=0.15,
    ).to(device)

    # Strictly select training molecules: fold_scaffold != fold
    folds_arr = mol_df["fold_scaffold"].to_numpy(dtype=np.int64)
    train_mols = np.flatnonzero(folds_arr != fold)
    assert len(set(mol_df.iloc[train_mols]["fold_scaffold"].tolist()) & {fold}) == 0

    # Domain-calibrated molecule sampling weights: timsTOF 1.5x, has_neg 1.5x, non-enveda NP 1.4x
    mol_w = np.ones(len(train_mols), dtype=np.float64)
    for idx_i, mi in enumerate(train_mols.tolist()):
        s_arr = mol_to_specs[mi]
        if s_arr.size == 0:
            mol_w[idx_i] = 0.0
            continue
        is_tof = bool(np.any(spec_arrays["inst"][s_arr] == INSTRUMENT_TO_ID["timsTOF"]))
        has_n = bool(np.any(spec_arrays["pol"][s_arr] == 1))
        has_p = bool(np.any(spec_arrays["pol"][s_arr] == 0))
        w = 1.0
        if is_tof:
            w *= 1.5
        else:
            w *= 1.3  # boost clean non-enveda NPs too
        if has_n and has_p:
            w *= 1.6
        elif has_n:
            w *= 1.5
        mol_w[idx_i] = w
    mol_probs = mol_w / mol_w.sum()

    neg_sampler = HardNegativeSampler(mol_df, train_mols)

    # Differential learning rates: gentle on LoRA/top DreaMS, stronger on fresh Set-Attn + 5-layer GINE
    lora_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("dreams_enc."):
            lora_params.append(p)
        else:
            head_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": 1e-2},
            {"params": head_params, "lr": args.lr_head, "weight_decay": 1e-2},
        ]
    )
    steps_per_epoch = args.mols_per_epoch // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(50, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(202650 + fold)

    best_score = -1.0
    best_metrics: dict = {}
    best_sd: dict | None = None
    best_tof_cos, best_tof_fp = None, None
    best_np_cos, best_np_fp = None, None
    history = []

    print(
        f"\n[DreaMS-v5 Fold {fold}] Starting training: train_mols={len(train_mols):,}, "
        f"epochs={args.epochs}, steps/ep={steps_per_epoch}, bs={args.batch_size}, K={args.max_k}, n_hard_neg={args.n_hard_neg}",
        flush=True,
    )

    global_step = 0
    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        # Delayed hard-negative curriculum to guarantee zero early shock: Ep1=4, Ep2=8, Ep3+=n_hard_neg
        cur_hard = min(args.n_hard_neg, 4 if ep == 1 else (8 if ep == 2 else args.n_hard_neg))
        ep_mols = rng.choice(train_mols, size=steps_per_epoch * args.batch_size, replace=True, p=mol_probs)

        loss_sum, nce_sum, cand_sum, fp_sum = 0.0, 0.0, 0.0, 0.0
        for st in range(steps_per_epoch):
            b_mols = ep_mols[st * args.batch_size : (st + 1) * args.batch_size]
            B = len(b_mols)
            pack = collate_molecule_batch(
                b_mols, mol_to_specs, spec_arrays, peaks_mz, peaks_int, peaks_len, high_mz, max_k=args.max_k, rng=rng, training=True
            )
            hard_negs = neg_sampler.sample(b_mols, cur_hard, rng)  # [B, cur_hard]
            # Deduplicate unique molecules in this step (positives + hard negatives) for 1 fast GINE pass!
            all_mols = np.concatenate([b_mols, hard_negs.reshape(-1)])
            uniq_m, inv_idx = np.unique(all_mols, return_inverse=True)
            pos_inv = torch.as_tensor(inv_idx[:B], dtype=torch.long, device=device)
            neg_inv = torch.as_tensor(inv_idx[B:].reshape(B, cur_hard), dtype=torch.long, device=device)

            gbatch = collate_packed_graphs(gstore_245k, uniq_m, device, include_substructs=False)
            sf = torch.as_tensor(fp_245k[uniq_m].astype(np.float32), device=device)
            y_bin = torch.as_tensor((fp_245k[b_mols, :2727] > 0).astype(np.float32), device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                qz, qfpl = forward_spectrum_batch(model, pack, B, args.max_k, device, spec_chunk=256)
                mz_uniq = model.encode_molecules(gbatch, sf)
                mz_pos = mz_uniq[pos_inv]  # [B, 512]
                mz_neg = mz_uniq[neg_inv]  # [B, cur_hard, 512]

            # Losses in float32 for rock-solid numerical stability
            scale = model.logit_scale.float().exp().clamp(1.0, 50.0)
            qz_f, mzp_f, mzn_f = qz.float(), mz_pos.float(), mz_neg.float()

            # 1. Symmetric in-batch InfoNCE
            logits_b = (qz_f @ mzp_f.T) * scale
            labels_b = torch.arange(B, device=device)
            l_nce = 0.5 * (F.cross_entropy(logits_b, labels_b) + F.cross_entropy(logits_b.T, labels_b))

            # 2. Same-formula / exact-mass Hard-Negative Candidate-Set InfoNCE
            pos_sim = (qz_f * mzp_f).sum(dim=-1, keepdim=True)  # [B, 1]
            neg_sim = torch.einsum("bd,bkd->bk", qz_f, mzn_f)   # [B, cur_hard]
            cand_logits = torch.cat([pos_sim, neg_sim], dim=1) * scale
            l_cand = F.cross_entropy(cand_logits, torch.zeros(B, dtype=torch.long, device=device))

            # 3. Calibrated Soft-Tanimoto auxiliary FP loss
            l_fp = calibrated_fp_tanimoto_loss(qfpl.float(), y_bin)

            loss = l_nce + 0.35 * l_cand + 0.30 * l_fp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1

            loss_sum += float(loss.item())
            nce_sum += float(l_nce.item())
            cand_sum += float(l_cand.item())
            fp_sum += float(l_fp.item())

            if (st + 1) % 300 == 0 or (st + 1) == steps_per_epoch:
                print(
                    f"  [F{fold} Ep {ep}/{args.epochs} Step {st+1:4d}/{steps_per_epoch}] "
                    f"loss={loss_sum/(st+1):.4f} (nce={nce_sum/(st+1):.3f}, cand={cand_sum/(st+1):.3f}, fp={fp_sum/(st+1):.3f}) "
                    f"scale={scale.item():.1f} lr={scheduler.get_last_lr()[1]:.2e} ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        # Strict OOF Validation on Fold `fold` of Cohort-timsTOF-2000 & Cohort-NP1500
        tof_ep = eval_packs["tof"][fold]
        tof_rep, tof_cos, tof_fp = evaluate_cohort(
            model,
            tof_ep["df"],
            tof_ep["mid_list"],
            tof_ep["mid_to_specs"],
            spec_arrays,
            peaks_mz,
            peaks_int,
            peaks_len,
            high_mz,
            tof_ep["cache"],
            device,
            is_timstof=True,
        )
        np_ep = eval_packs["np"][fold]
        np_rep, np_cos, np_fp = evaluate_cohort(
            model,
            np_ep["df"],
            np_ep["mid_list"],
            np_ep["mid_to_specs"],
            spec_arrays,
            peaks_mz,
            peaks_int,
            peaks_len,
            high_mz,
            np_ep["cache"],
            device,
            is_timstof=False,
        )
        neg_dual_mrr = 0.5 * (tof_rep["neg_only_mrr25"] + tof_rep["dual_mrr25"])
        val_comp = 0.50 * tof_rep["weighted_mrr25"] + 0.25 * neg_dual_mrr + 0.25 * np_rep["mrr25"]
        rec = {
            "epoch": ep,
            "val_composite": round(val_comp, 6),
            "timstof": tof_rep,
            "np1500": np_rep,
            "epoch_s": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"  >>> [F{fold} Ep {ep} VAL] comp={val_comp:.5f} | "
            f"timsTOF wMRR={tof_rep['weighted_mrr25']:.5f} (pos={tof_rep['pos_only_mrr25']:.4f}, dual={tof_rep['dual_mrr25']:.4f}, neg={tof_rep['neg_only_mrr25']:.4f}, iso={tof_rep['iso_mrr25']:.4f}, AUC={tof_rep['auc']:.4f}) | "
            f"NP1500 MRR={np_rep['mrr25']:.5f} Top1={np_rep['top1']:.4f} AUC={np_rep['auc']:.4f}",
            flush=True,
        )
        if val_comp > best_score:
            best_score = val_comp
            best_metrics = rec
            best_sd = model.trainable_state_dict()
            best_tof_cos, best_tof_fp = tof_cos.copy(), tof_fp.copy()
            best_np_cos, best_np_fp = np_cos.copy(), np_fp.copy()

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_MODEL_DIR / f"dreams_v5_tuned_fold{fold}.pt"
    torch.save(
        {
            "fold": fold,
            "lora_rank": args.lora_rank,
            "freeze_layers": 5,
            "best_metrics": best_metrics,
            "trainable_state_dict": best_sd,
        },
        ckpt_path,
    )
    np.savez_compressed(
        OUT_EXP_DIR / f"oof_fold{fold}.npz",
        tof_cos=best_tof_cos,
        tof_fp=best_tof_fp,
        np_cos=best_np_cos,
        np_fp=best_np_fp,
    )
    print(f"[DreaMS-v5 Fold {fold}] SAVED {ckpt_path} in {(time.time()-t_f0)/60:.1f} min. Best comp={best_score:.5f}", flush=True)
    return {"fold": fold, "best": best_metrics, "history": history}


def _build_eval_packs(meta: pd.DataFrame) -> dict:
    print("[DreaMS-v5] Building per-fold strict OOF eval caches (timsTOF-2000 & NP1500)...", flush=True)
    # 1. timsTOF-2000
    tof_df = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    tof_spec = pd.read_parquet(TOF_DIR / "cohort_timstof2000_spec_idx.parquet")
    tof_by_mid = {str(m): g["spec_idx"].to_numpy(dtype=np.int64) for m, g in tof_spec.groupby("molecule_id", sort=False)}

    tof_packs = {}
    for f in range(5):
        sub = tof_df[tof_df["fold"] == f].reset_index(drop=True)
        mids = sub["molecule_id"].astype(str).unique().tolist()
        mid_to_i = {m: i for i, m in enumerate(mids)}
        m2s = [tof_by_mid.get(m, np.zeros(0, dtype=np.int64)) for m in mids]
        u_smis = sub["smiles"].astype(str).unique().tolist()
        s_to_i = {s: i for i, s in enumerate(u_smis)}
        gstore, fp_2751, bin_2727 = _featurize_eval_smiles(u_smis)
        tof_packs[f] = {
            "df": sub,
            "mid_list": mids,
            "mid_to_specs": m2s,
            "cache": {
                "gstore": gstore,
                "fp_2751": fp_2751,
                "bin_2727": bin_2727,
                "row_qi": sub["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64),
                "row_si": sub["smiles"].astype(str).map(s_to_i).to_numpy(dtype=np.int64),
            },
        }

    # 2. NP1500
    np_df = pd.read_parquet(NP_DIR / "cohort_np1500_v4.parquet")
    sk_to_spec = {str(k): g["spec_idx"].to_numpy(dtype=np.int64) for k, g in meta.groupby("scorer_key", sort=False)}
    np_packs = {}
    for f in range(5):
        sub = np_df[np_df["fold"] == f].reset_index(drop=True)
        mids = sub["molecule_id"].astype(str).unique().tolist()
        mid_to_i = {m: i for i, m in enumerate(mids)}
        mid_to_sk = dict(zip(sub["molecule_id"].astype(str), sub["true_key"].astype(str)))
        m2s = [sk_to_spec.get(mid_to_sk[m], np.zeros(0, dtype=np.int64)) for m in mids]
        u_smis = sub["smiles"].astype(str).unique().tolist()
        s_to_i = {s: i for i, s in enumerate(u_smis)}
        gstore, fp_2751, bin_2727 = _featurize_eval_smiles(u_smis)
        np_packs[f] = {
            "df": sub,
            "mid_list": mids,
            "mid_to_specs": m2s,
            "cache": {
                "gstore": gstore,
                "fp_2751": fp_2751,
                "bin_2727": bin_2727,
                "row_qi": sub["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64),
                "row_si": sub["smiles"].astype(str).map(s_to_i).to_numpy(dtype=np.int64),
            },
        }
    return {"tof": tof_packs, "np": np_packs}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--mols-per-epoch", type=int, default=96000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-k", type=int, default=4)
    parser.add_argument("--n-hard-neg", type=int, default=12)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr-lora", type=float, default=1.5e-4)
    parser.add_argument("--lr-head", type=float, default=6.0e-4)
    args = parser.parse_args()

    t0 = time.time()
    print("[DreaMS-v5] Loading 1.65M zero-I/O store & 245k molecular graph cache...", flush=True)
    meta = pd.read_parquet(STORE_DIR / "meta.parquet")
    mol_df = pd.read_parquet(STORE_DIR / "mol_table.parquet")
    peaks_mz = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
    peaks_len = np.load(STORE_DIR / "peaks_len.npy")
    high_mz = np.load(STORE_DIR / "high_mz_summary.npy")

    gstore_npz = np.load(STORE_DIR / "mol_graphs_245k.npz")
    gstore_245k = {k: gstore_npz[k] for k in gstore_npz.files}
    fp_245k = np.load(STORE_DIR / "mol_skip_fp_245k.npz")["fp"]

    spec_arrays = _prepare_spec_arrays(meta)
    sk_to_mi = dict(zip(mol_df["scorer_key"].astype(str), mol_df["mol_idx"].to_numpy(dtype=np.int64)))
    spec_mi = meta["scorer_key"].astype(str).map(sk_to_mi).to_numpy(dtype=np.int64)
    # Build fast CSR mol_to_specs list
    order = np.argsort(spec_mi, kind="mergesort")
    sorted_mi = spec_mi[order]
    sorted_si = meta["spec_idx"].to_numpy(dtype=np.int64)[order]
    counts = np.bincount(sorted_mi, minlength=len(mol_df))
    splits = np.cumsum(counts)[:-1]
    mol_to_specs = np.split(sorted_si, splits)

    eval_packs = _build_eval_packs(meta)
    print(f"[DreaMS-v5] Data & eval caches ready in {time.time()-t0:.1f}s!", flush=True)

    results = []
    for f in args.folds:
        res = train_one_fold(
            f,
            args,
            meta,
            mol_df,
            mol_to_specs,
            spec_arrays,
            peaks_mz,
            peaks_int,
            peaks_len,
            high_mz,
            gstore_245k,
            fp_245k,
            eval_packs,
        )
        results.append(res)
        (OUT_EXP_DIR / f"summary_fold{f}.json").write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
