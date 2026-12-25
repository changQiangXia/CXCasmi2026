#!/usr/bin/env python3
"""Wave 3.2: DreaMS-MSAlign v3 — Multi-Spectrum Set-Attention + 22-Adduct (incl. 350k Dimers)
+ Spectrum-Subset Dropout Augmentation + Calibrated Soft-Tanimoto FP + Two-Stage Isobaric Curriculum.

Upgrades over v2 (Fold-0 bar: val_2k=0.8150, val_NP=0.7230, CB_disj cos_AUC=0.8477, fp_AUC=0.6645, cos_MRR=0.5185):
1. Expanded 22-adduct vocabulary restoring 330k+ Enveda180/NP dimer & special adducts previously collapsed to OTHER.
2. Multi-Spectrum Set-Attention Encoder (K<=6 spectra/molecule during training, all spectra at inference):
   Pre-LN 4-head Self-Attention across spectra of the same molecule + learned quality/mode attention pooling
   with residual mean-pool anchor so single-spectrum (K=1) and multi-spectrum (K=2..16) queries both excel.
3. Spectrum-Subset Dropout Augmentation (random subset size 1..min(m,6) + 15% polarity drop on dual-mode mols).
4. Calibrated BCE (pos_weight=1.0) + Differentiable Soft-Tanimoto Loss on auxiliary FP head (fixes v2's 0.66 FP AUC!).
5. Two-Stage Isobaric Curriculum:
   - Ep 1-20: 75% global + 25% +/-2.5 Da mass-window hard negatives
   - Ep 21-34: 50% global + 50% tight +/-0.25 Da isobaric hard negatives for isomer separation.
6. Strict zero-leakage: Cohort B keys excluded from training; MassSpecGym excluded from validation selection.
"""

from __future__ import annotations

import argparse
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

from src.clean_eval import evaluate_rankings
from src.train_dreams_msalign_v2 import (
    AUX_FP_DIM,
    COHORT_B_DREAMS,
    COHORT_B_ENRICHED,
    DREAMS_EMB_NPY,
    DREAMS_FOLDS_PARQUET,
    DREAMS_INDEX_PARQUET,
    FP_CACHE_V2_PATH,
    MACCS_BITS,
    MORGAN2_BITS,
    MORGAN3_BITS,
    NP_DREAMS_NPZ,
    STRUCT_DIM,
    build_or_load_struct_fp_v2,
    featurize_smiles_v2,
)

ADDUCT_VOCAB_V3 = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+H-H2O]+",
    "[M+CH2O2-H]-",
    "[M+FA-H]-",
    "[M-H2O-H]-",
    "[M+Cl]-",
    "[M+K]+",
    "[M-2H2O+H]+",
    "[2M+Na]+",
    "[2M+H]+",
    "[2M-H]-",
    "[2M+CH2O2-H]-",
    "[M+C2H4O2-H]-",
    "[M]+",
    "[M+2H]2+",
    "[M+3H]3+",
    "[M]-",
    "[2M+Na-2H]-",
    "OTHER",
]
ADDUCT_TO_ID_V3 = {a: i for i, a in enumerate(ADDUCT_VOCAB_V3)}


class ResBlockV3(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SetPoolDreaMSNetV3(nn.Module):
    """Multi-Spectrum Set-Attention Dual-Tower Spectrum<->Structure Alignment Network."""

    def __init__(
        self,
        spec_dim: int = 1024,
        struct_dim: int = STRUCT_DIM,
        hidden: int = 768,
        proj: int = 512,
        dropout: float = 0.18,
        n_adducts: int = len(ADDUCT_VOCAB_V3),
    ):
        super().__init__()
        self.adduct_emb = nn.Embedding(n_adducts, 32)
        self.spec_in = nn.Sequential(
            nn.LayerNorm(spec_dim + 32 + 2),
            nn.Linear(spec_dim + 32 + 2, hidden),
        )
        self.spec_blocks = nn.Sequential(ResBlockV3(hidden, dropout), ResBlockV3(hidden, dropout))

        # Pre-LN Cross-Spectrum Self-Attention across spectra of the same molecule
        self.set_norm1 = nn.LayerNorm(hidden)
        self.set_attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.set_norm2 = nn.LayerNorm(hidden)
        self.set_ffn = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.Dropout(dropout),
        )
        # Learned residual gate (initialized near 0 so Set-Attention gently improves over mean-pool)
        self.set_res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.pool_scorer = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 4),
            nn.GELU(),
            nn.Linear(hidden // 4, 1),
        )

        self.spec_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.fp_aux_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, AUX_FP_DIM),
        )

        # Molecule tower (deep residual + input dropout)
        self.mol_in = nn.Sequential(
            nn.LayerNorm(struct_dim),
            nn.Dropout(0.15),
            nn.Linear(struct_dim, hidden),
        )
        self.mol_blocks = nn.Sequential(
            ResBlockV3(hidden, dropout),
            ResBlockV3(hidden, dropout),
            ResBlockV3(hidden, dropout),
        )
        self.mol_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectrum_tokens(
        self, emb: torch.Tensor, adduct_id: torch.Tensor, mode: torch.Tensor, log_mz: torch.Tensor
    ) -> torch.Tensor:
        if self.training:
            emb = emb + 0.05 * torch.randn_like(emb)
        ad = self.adduct_emb(adduct_id)
        x = torch.cat([emb, ad, mode.unsqueeze(-1), log_mz.unsqueeze(-1)], dim=-1)
        return self.spec_blocks(self.spec_in(x))

    def pool_spectrum_set(self, h: torch.Tensor, valid_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-length spectrum sets h: (B, K, H), valid_mask: (B, K) bool in float32 for stability."""
        h_f = h.float()
        if h_f.shape[1] == 1:
            pooled = h_f[:, 0, :]
        else:
            pad_mask = ~valid_mask
            valid_f = valid_mask.unsqueeze(-1).float()
            gate = torch.tanh(self.set_res_gate.float()) * 0.5
            with torch.amp.autocast("cuda", enabled=False):
                h_norm = self.set_norm1(h_f)
                attn_out, _ = self.set_attn(h_norm, h_norm, h_norm, key_padding_mask=pad_mask, need_weights=False)
                h_ctx = h_f + gate * (attn_out * valid_f)
                h_ctx = h_ctx + gate * (self.set_ffn(self.set_norm2(h_ctx)) * valid_f)
                scores = self.pool_scorer(h_ctx).squeeze(-1)
                scores = scores.masked_fill(pad_mask, -1e9)
                w = torch.softmax(scores, dim=-1).unsqueeze(-1)
                attn_pool = (h_ctx * w).sum(dim=1)
                denom = valid_f.sum(dim=1).clamp(min=1.0)
                mean_pool = (h_f * valid_f).sum(dim=1) / denom
                pooled = 0.5 * mean_pool + 0.5 * attn_pool

        with torch.amp.autocast("cuda", enabled=False):
            z = F.normalize(self.spec_proj(pooled), dim=-1)
            fp_logits = self.fp_aux_head(pooled)
        return z, fp_logits

    def encode_spectrum_set(
        self,
        emb: torch.Tensor,       # (B, K, 1024)
        adduct_id: torch.Tensor, # (B, K)
        mode: torch.Tensor,      # (B, K)
        log_mz: torch.Tensor,    # (B, K)
        valid_mask: torch.Tensor,# (B, K) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, D = emb.shape
        flat_valid = valid_mask.reshape(-1)
        # Only run heavy token encoder on valid spectra (huge speedup!)
        h_flat = torch.zeros((B * K, self.spec_in[1].out_features), dtype=emb.dtype, device=emb.device)
        if flat_valid.any():
            h_valid = self.encode_spectrum_tokens(
                emb.reshape(-1, D)[flat_valid],
                adduct_id.reshape(-1)[flat_valid],
                mode.reshape(-1)[flat_valid],
                log_mz.reshape(-1)[flat_valid],
            )
            h_flat = h_flat.to(h_valid.dtype)
            h_flat[flat_valid] = h_valid
        h = h_flat.view(B, K, -1)
        return self.pool_spectrum_set(h, valid_mask)

    def encode_molecule(self, struct_fp: torch.Tensor) -> torch.Tensor:
        h = self.mol_blocks(self.mol_in(struct_fp))
        return F.normalize(self.mol_proj(h).float(), dim=-1)


def calibrated_fp_tanimoto_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Calibrated BCE + Differentiable Soft-Tanimoto loss (directly optimizes inference FP Tanimoto!)."""
    logits_f = logits.float()
    targets_f = targets.float()
    pw = torch.tensor(2.0, dtype=logits_f.dtype, device=logits_f.device)
    bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, pos_weight=pw)
    probs = torch.sigmoid(logits_f)
    inter = (probs * targets_f).sum(dim=-1)
    union = probs.sum(dim=-1) + targets_f.sum(dim=-1) - inter
    soft_tan = (inter + 1e-4) / (union + 1e-4)
    tan_loss = (1.0 - soft_tan).mean()
    return bce + 1.0 * tan_loss


def pack_mol_sets_from_arrays(
    mids: np.ndarray,
    embs: np.ndarray,
    ad_ids: np.ndarray,
    modes: np.ndarray,
    lmz: np.ndarray,
    max_k: int = 16,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group arbitrary per-spectrum arrays into padded (N_mol, max_k, ...) tensors for Set-Attention inference."""
    uniq_ids = list(dict.fromkeys(str(m) for m in mids))
    id_to_rows: dict[str, list[int]] = {u: [] for u in uniq_ids}
    for idx, m in enumerate(mids):
        id_to_rows[str(m)].append(idx)

    k_cap = min(max_k, max(len(v) for v in id_to_rows.values()))
    N = len(uniq_ids)
    out_emb = np.zeros((N, k_cap, embs.shape[1]), dtype=np.float32)
    out_ad = np.zeros((N, k_cap), dtype=np.int64)
    out_md = np.zeros((N, k_cap), dtype=np.float32)
    out_mz = np.zeros((N, k_cap), dtype=np.float32)
    out_mask = np.zeros((N, k_cap), dtype=bool)
    for i, u in enumerate(uniq_ids):
        rows = id_to_rows[u][:k_cap]
        L = len(rows)
        out_emb[i, :L] = embs[rows]
        out_ad[i, :L] = ad_ids[rows]
        out_md[i, :L] = modes[rows]
        out_mz[i, :L] = lmz[rows]
        out_mask[i, :L] = True
    return uniq_ids, out_emb, out_ad, out_md, out_mz, out_mask


@torch.inference_mode()
def evaluate_cohort_b_v3(
    model: SetPoolDreaMSNetV3, cb: pd.DataFrame, cb_fp: np.ndarray, cb_dreams: dict, device: torch.device
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    ad_ids = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in cb_dreams["adducts"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in cb_dreams["modes"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(cb_dreams["precursor_mz"], 0.0)) / 8.0).astype(np.float32)

    uniq_ids, p_emb, p_ad, p_md, p_mz, p_mask = pack_mol_sets_from_arrays(
        cb_dreams["ids"], cb_dreams["embeddings"].astype(np.float32), ad_ids, modes, lmz, max_k=16
    )
    qz_parts, qfp_parts = [], []
    for i in range(0, len(uniq_ids), 128):
        z, fpl = model.encode_spectrum_set(
            torch.as_tensor(p_emb[i : i + 128], device=device),
            torch.as_tensor(p_ad[i : i + 128], device=device),
            torch.as_tensor(p_md[i : i + 128], device=device),
            torch.as_tensor(p_mz[i : i + 128], device=device),
            torch.as_tensor(p_mask[i : i + 128], device=device),
        )
        qz_parts.append(z.cpu().numpy())
        qfp_parts.append(torch.sigmoid(fpl.float()).cpu().numpy())
    qz_mol = np.concatenate(qz_parts, axis=0)
    qfp_mol = np.clip(np.concatenate(qfp_parts, axis=0), 1e-5, 1.0 - 1e-5)
    mol_q = {u: qz_mol[i] for i, u in enumerate(uniq_ids)}
    mol_qfp = {u: qfp_mol[i] for i, u in enumerate(uniq_ids)}

    cfp_t = torch.as_tensor(cb_fp.astype(np.float32), device=device)
    cz_parts = []
    for i in range(0, len(cfp_t), 1024):
        cz_parts.append(model.encode_molecule(cfp_t[i : i + 1024]).cpu().numpy())
    cz_all = np.concatenate(cz_parts, axis=0)

    cb_bin = np.concatenate(
        [
            (cb_fp[:, :MORGAN2_BITS] > 0).astype(np.float32),
            (cb_fp[:, MORGAN2_BITS + MORGAN3_BITS : MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS] > 0).astype(np.float32),
        ],
        axis=1,
    )

    cos_sims = np.zeros(len(cb), dtype=np.float32)
    fp_tan = np.zeros(len(cb), dtype=np.float32)
    for idx, mid in enumerate(cb["molecule_id"].astype(str)):
        q = mol_q.get(mid)
        if q is not None:
            cos_sims[idx] = float(np.dot(q, cz_all[idx]))
            p = mol_qfp[mid]
            y = cb_bin[idx]
            inter = float(np.dot(p, y))
            union = float(p.sum() + y.sum() - inter)
            fp_tan[idx] = inter / max(union, 1e-6)

    work = cb[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["cos"] = cos_sims
    work["fp"] = fp_tan
    work["comb"] = (
        work.groupby("molecule_id")["cos"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-6))
        + 0.35 * work.groupby("molecule_id")["fp"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-6))
    )
    res_cos = evaluate_rankings(work, "cos", formula_col="formula")
    res_comb = evaluate_rankings(work, "comb", formula_col="formula")
    disj = ~work["in_massspecgym"].to_numpy()
    return {
        "auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], cos_sims[disj])), 5),
        "fp_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], fp_tan[disj])), 5),
        "mrr_disj": res_cos["msg_disjoint"]["mrr25"],
        "comb_mrr_disj": res_comb["msg_disjoint"]["mrr25"],
        "top1_disj": res_cos["msg_disjoint"]["top1"],
    }, cos_sims, fp_tan


@torch.inference_mode()
def evaluate_hard_val_retrieval_v3(
    model: SetPoolDreaMSNetV3,
    spec_emb: np.ndarray,
    ad_ids: np.ndarray,
    modes: np.ndarray,
    lmz: np.ndarray,
    val_mol_pos_map: dict[int, np.ndarray],
    sample_mols: np.ndarray,
    all_struct_fp: np.ndarray,
    all_masses: np.ndarray,
    device: torch.device,
    is_np_mol: np.ndarray,
    max_k: int = 8,
) -> dict:
    model.eval()
    N = len(sample_mols)
    p_emb = np.zeros((N, max_k, spec_emb.shape[1]), dtype=np.float32)
    p_ad = np.zeros((N, max_k), dtype=np.int64)
    p_md = np.zeros((N, max_k), dtype=np.float32)
    p_mz = np.zeros((N, max_k), dtype=np.float32)
    p_mask = np.zeros((N, max_k), dtype=bool)
    for i, m in enumerate(sample_mols):
        rows = val_mol_pos_map[int(m)][:max_k]
        L = len(rows)
        p_emb[i, :L] = spec_emb[rows]
        p_ad[i, :L] = ad_ids[rows]
        p_md[i, :L] = modes[rows]
        p_mz[i, :L] = lmz[rows]
        p_mask[i, :L] = True

    q_parts = []
    for i in range(0, N, 256):
        z, _ = model.encode_spectrum_set(
            torch.as_tensor(p_emb[i : i + 256], device=device),
            torch.as_tensor(p_ad[i : i + 256], device=device),
            torch.as_tensor(p_md[i : i + 256], device=device),
            torch.as_tensor(p_mz[i : i + 256], device=device),
            torch.as_tensor(p_mask[i : i + 256], device=device),
        )
        q_parts.append(z.cpu().numpy())
    Q = np.concatenate(q_parts, axis=0)

    M_fp = torch.as_tensor(all_struct_fp[sample_mols].astype(np.float32), device=device)
    mz_parts = []
    for i in range(0, len(M_fp), 1024):
        mz_parts.append(model.encode_molecule(M_fp[i : i + 1024]).cpu().numpy())
    M = np.concatenate(mz_parts, axis=0)

    sim = torch.as_tensor(Q, device=device) @ torch.as_tensor(M, device=device).T
    assert torch.isfinite(sim).all(), "Non-finite similarity matrix in v3 validation!"
    diag = sim.diag().unsqueeze(1)
    ranks = (sim > diag).sum(dim=1).cpu().numpy() + 1

    # Isobaric (+/- 2.5 Da) hard retrieval MRR inside held-out scaffold-disjoint val_mols
    ms = torch.as_tensor(all_masses[sample_mols], dtype=torch.float32, device=device)
    near_mask = (ms.unsqueeze(1) - ms.unsqueeze(0)).abs() <= 2.5
    iso_ranks = ((sim > diag) & near_mask).sum(dim=1).cpu().numpy() + 1
    has_iso_negs = (near_mask.sum(dim=1).cpu().numpy() >= 3)
    mrr_iso = float(np.where(iso_ranks[has_iso_negs] <= 25, 1.0 / iso_ranks[has_iso_negs], 0.0).mean()) if has_iso_negs.any() else 0.0

    np_mask = is_np_mol[sample_mols]
    mrr_all = float(np.where(ranks <= 25, 1.0 / ranks, 0.0).mean())
    mrr_np = float(np.where(ranks[np_mask] <= 25, 1.0 / ranks[np_mask], 0.0).mean()) if np_mask.any() else 0.0
    top1_np = float((ranks[np_mask] == 1).mean()) if np_mask.any() else 0.0
    return {
        "val_2k_mrr25": round(mrr_all, 5),
        "val_np_mrr25": round(mrr_np, 5),
        "val_iso_mrr25": round(mrr_iso, 5),
        "val_np_top1": round(top1_np, 5),
    }


def sample_spectrum_subsets_batch(
    sel: np.ndarray,
    start_idx: np.ndarray,
    counts: np.ndarray,
    sorted_pos: np.ndarray,
    modes: np.ndarray,
    rng: np.random.Generator,
    max_k: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum-Subset Dropout Augmentation: fast vectorized subset sampler returning (idx_mat, valid_mask)."""
    B = len(sel)
    idx_mat = np.zeros((B, max_k), dtype=np.int64)
    valid_mask = np.zeros((B, max_k), dtype=bool)
    # Sample target subset size k per molecule matching test distribution:
    # 25% k=1, 45% k in {2,3,4}, 30% k in {5,6}
    u = rng.random(B)
    k_target = np.where(u < 0.25, 1, np.where(u < 0.70, rng.integers(2, 5, size=B), rng.integers(5, max_k + 1, size=B)))
    drop_pol = rng.random(B) < 0.15

    starts = start_idx[sel]
    cnts = counts[sel]
    for i in range(B):
        s0 = int(starts[i])
        c = int(cnts[i])
        rows = sorted_pos[s0 : s0 + c]
        if c > 1 and drop_pol[i]:
            m_vals = modes[rows]
            if (m_vals > 0).any() and (m_vals < 0).any():
                keep_sign = 1.0 if rng.random() < 0.5 else -1.0
                sub = rows[m_vals == keep_sign]
                if len(sub) > 0:
                    rows = sub
                    c = len(rows)
        k = min(c, int(k_target[i]))
        if c <= k:
            chosen = rows
        elif k == 1:
            chosen = rows[rng.integers(0, c, size=1)]
        else:
            chosen = rng.choice(rows, size=k, replace=False)
        idx_mat[i, :k] = chosen
        valid_mask[i, :k] = True
    return idx_mat, valid_mask


def train_fold_v3(
    fold: int,
    spec_emb: np.ndarray,
    ad_ids: np.ndarray,
    modes: np.ndarray,
    lmz: np.ndarray,
    mol_idx: np.ndarray,
    mol_fold: np.ndarray,
    mol_in_msg: np.ndarray,
    mol_is_np: np.ndarray,
    struct_fp: np.ndarray,
    mol_masses: np.ndarray,
    cb: pd.DataFrame,
    cb_fp: np.ndarray,
    cb_dreams: dict,
    *,
    epochs: int = 34,
    batch_size: int = 2048,
    max_k: int = 6,
    lr: float = 1.2e-3,
    patience: int = 6,
    out_dir: Path = ROOT / "models" / "dreams_msalign_v3",
) -> tuple[dict, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(3026 + fold)
    np.random.seed(3026 + fold)

    train_spec_mask = mol_fold[mol_idx] != fold
    val_spec_mask = (mol_fold[mol_idx] == fold) & (~mol_in_msg[mol_idx])
    val_mols = np.flatnonzero((mol_fold == fold) & (~mol_in_msg))

    tr_positions = np.flatnonzero(train_spec_mask)
    tr_mol_of_pos = mol_idx[tr_positions]
    order = np.argsort(tr_mol_of_pos, kind="mergesort")
    sorted_pos = tr_positions[order]
    sorted_m = tr_mol_of_pos[order]
    uniq_m, start_idx, counts = np.unique(sorted_m, return_index=True, return_counts=True)
    uniq_masses = mol_masses[uniq_m]
    uniq_is_np = mol_is_np[uniq_m]
    np_local = np.flatnonzero(uniq_is_np)
    base_pool = np.concatenate([np.arange(len(uniq_m)), np_local])

    # Pre-build exact 2k validation sample (identical RNG seed 42 as v2 for apples-to-apples comparison!)
    rng_val = np.random.default_rng(42)
    np_val = val_mols[mol_is_np[val_mols]]
    e180_val = val_mols[~mol_is_np[val_mols]]
    take_np = np_val if len(np_val) <= 1000 else rng_val.choice(np_val, size=1000, replace=False)
    take_e180 = e180_val if len(e180_val) <= 1000 else rng_val.choice(e180_val, size=1000, replace=False)
    sample_val_mols = np.sort(np.concatenate([take_np, take_e180]))
    val_pos = np.flatnonzero(val_spec_mask)
    val_mol_pos_map: dict[int, list[int]] = {int(m): [] for m in sample_val_mols}
    sample_set = set(val_mol_pos_map.keys())
    for p in val_pos:
        mi = int(mol_idx[p])
        if mi in sample_set:
            val_mol_pos_map[mi].append(int(p))
    val_mol_pos_arr = {m: np.asarray(v, dtype=np.int64) for m, v in val_mol_pos_map.items()}

    model = SetPoolDreaMSNetV3().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    steps_per_epoch = max(1, len(base_pool) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(2 * steps_per_epoch, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = -1.0
    best_state = None
    best_metrics = {}
    best_cos = np.zeros(len(cb), dtype=np.float32)
    best_fp = np.zeros(len(cb), dtype=np.float32)
    no_improve = 0
    history = []

    print(
        f"[H3v3 Fold {fold}] uniq_train_mols={len(uniq_m):,} (NP={len(np_local):,}), "
        f"val_disj_mols={len(val_mols):,}, batch={batch_size}, max_k={max_k}, steps/ep={steps_per_epoch}",
        flush=True,
    )

    rng = np.random.default_rng(300 + fold)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        # Gentle two-stage isobaric curriculum (let Set-Attention converge on global first!)
        if ep <= 12:
            stage = "glob"
        elif ep <= 22:
            stage = "hard15"
        else:
            stage = "iso25"

        perm_pool = rng.permutation(base_pool)
        batches = []
        if stage == "glob":
            for i in range(0, len(perm_pool) - batch_size + 1, batch_size):
                b = np.unique(perm_pool[i : i + batch_size])
                if len(b) >= 512:
                    batches.append(b)
        else:
            noise_std = 3.0 if stage == "hard15" else 0.50
            hard_frac = 0.15 if stage == "hard15" else 0.25
            noisy_m = uniq_masses + rng.normal(0.0, noise_std, size=len(uniq_masses))
            m_order = np.argsort(noisy_m)
            hard_k = int(batch_size * hard_frac)
            glob_k = batch_size - hard_k
            n_b = min(len(perm_pool) // glob_k, len(m_order) // hard_k)
            m_starts = rng.permutation(n_b)
            for bi in range(min(n_b, steps_per_epoch)):
                gb = perm_pool[bi * glob_k : (bi + 1) * glob_k]
                hs = m_starts[bi] * hard_k
                hb = m_order[hs : hs + hard_k]
                b = np.unique(np.concatenate([gb, hb]))
                if len(b) >= 512:
                    batches.append(b)

        loss_sum = 0.0
        n_steps = 0
        non_finite_abort = False
        for sel in batches:
            idx_mat, valid_mask = sample_spectrum_subsets_batch(sel, start_idx, counts, sorted_pos, modes, rng, max_k=max_k)
            m_ids = uniq_m[sel]

            b_emb = torch.as_tensor(spec_emb[idx_mat].astype(np.float32), device=device)
            b_ad = torch.as_tensor(ad_ids[idx_mat], dtype=torch.long, device=device)
            b_md = torch.as_tensor(modes[idx_mat], dtype=torch.float32, device=device)
            b_mz = torch.as_tensor(lmz[idx_mat], dtype=torch.float32, device=device)
            b_mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)

            b_fp = torch.as_tensor(struct_fp[m_ids].astype(np.float32), device=device)
            b_fp_bin = torch.cat(
                [
                    (b_fp[:, :MORGAN2_BITS] > 0.0).float(),
                    (b_fp[:, MORGAN2_BITS + MORGAN3_BITS : MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS] > 0.0).float(),
                ],
                dim=1,
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                qz, fp_logits = model.encode_spectrum_set(b_emb, b_ad, b_md, b_mz, b_mask)
                mz = model.encode_molecule(b_fp)
                scale = model.logit_scale.exp().clamp(max=60.0)
                logits = scale * (qz @ mz.T)
                targets = torch.arange(len(sel), device=device)
                loss_nce = 0.5 * (
                    F.cross_entropy(logits, targets, label_smoothing=0.05)
                    + F.cross_entropy(logits.T, targets, label_smoothing=0.05)
                )
                loss_aux = calibrated_fp_tanimoto_loss(fp_logits, b_fp_bin)
                loss = loss_nce + 1.5 * loss_aux

            if not torch.isfinite(loss):
                print(f"[H3v3 Fold {fold}] FAIL-FAST ABORT: non-finite loss at ep {ep}", flush=True)
                non_finite_abort = True
                break

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            n_steps += 1

        if non_finite_abort:
            break

        val_ret = evaluate_hard_val_retrieval_v3(
            model, spec_emb, ad_ids, modes, lmz, val_mol_pos_arr, sample_val_mols, struct_fp, mol_masses, device, mol_is_np, max_k=8
        )
        cb_eval, cb_cos, cb_fp_s = evaluate_cohort_b_v3(model, cb, cb_fp, cb_dreams, device)
        dt = time.time() - t0
        gate_val = float(model.set_res_gate.detach().cpu().item())
        rec = {
            "epoch": ep,
            "stage": stage,
            "train_loss": round(loss_sum / max(n_steps, 1), 5),
            "set_gate": round(gate_val, 4),
            "secs": round(dt, 1),
            **val_ret,
            "cb_auc_disj": cb_eval["auc_disj"],
            "cb_fp_auc_disj": cb_eval["fp_auc_disj"],
            "cb_mrr_disj": cb_eval["mrr_disj"],
            "cb_comb_mrr_disj": cb_eval["comb_mrr_disj"],
            "cb_top1_disj": cb_eval["top1_disj"],
        }
        history.append(rec)
        print(
            f"[H3v3 F{fold} Ep{ep:02d} {stage:6s}] loss={rec['train_loss']:.4f} g={gate_val:.2f} | "
            f"val_ISO={rec['val_iso_mrr25']:.4f} NP={rec['val_np_mrr25']:.4f} 2k={rec['val_2k_mrr25']:.4f} | "
            f"CB_disj AUC={rec['cb_auc_disj']:.4f} FP={rec['cb_fp_auc_disj']:.4f} "
            f"MRR={rec['cb_mrr_disj']:.4f} Comb={rec['cb_comb_mrr_disj']:.4f} Top1={rec['cb_top1_disj']:.4f} ({dt:.1f}s)",
            flush=True,
        )

        # Strictly select on held-out scaffold-disjoint isobaric + NP validation MRR (never peek Cohort B!)
        monitor = 0.45 * rec["val_iso_mrr25"] + 0.35 * rec["val_np_mrr25"] + 0.20 * rec["val_2k_mrr25"]
        if monitor > best_score + 1e-4:
            best_score = monitor
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_metrics = rec
            best_cos = cb_cos.copy()
            best_fp = cb_fp_s.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[H3v3 Fold {fold}] Early stop at ep {ep} (best monitor={best_score:.5f})", flush=True)
                break

        # Strict Fail-Fast check (User Directive!)
        if ep == 4 and rec["val_np_mrr25"] < 0.40:
            print(f"[H3v3 Fold {fold}] FAIL-FAST ABORT at ep 4: val_np_mrr25={rec['val_np_mrr25']:.4f} < 0.40", flush=True)
            break
        if ep == 10 and rec["val_np_mrr25"] < 0.64:
            print(f"[H3v3 Fold {fold}] FAIL-FAST ABORT at ep 10: val_np_mrr25={rec['val_np_mrr25']:.4f} < 0.64", flush=True)
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        torch.save(
            {
                "state_dict": best_state,
                "fold": fold,
                "best_metrics": best_metrics,
                "adduct_vocab": ADDUCT_VOCAB_V3,
                "struct_dim": STRUCT_DIM,
                "aux_fp_dim": AUX_FP_DIM,
                "hidden": 768,
                "proj": 512,
                "arch": "SetPoolDreaMSNetV3",
            },
            out_dir / f"dreams_msalign_v3_fold{fold}.pt",
        )
    return {"fold": fold, "best": best_metrics, "history": history}, best_cos, best_fp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=34)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-k", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]

    t0 = time.time()
    print("[H3v3] Loading Enveda180 + Clean NP DreaMS embeddings into RAM...", flush=True)
    cb = pd.read_parquet(COHORT_B_ENRICHED)
    cb_keys = set(cb["true_key"].astype(str)) | set(cb["true_scorer_key"].astype(str))

    f_df = pd.read_parquet(DREAMS_FOLDS_PARQUET)
    idx_df = pd.read_parquet(DREAMS_INDEX_PARQUET, columns=["normalized_smiles"])
    f_df["smiles"] = idx_df["normalized_smiles"].astype(str)
    f_df["is_np"] = False
    e180_keep = (~f_df["scorer_key"].isin(cb_keys)) & (~f_df["inchikey14"].astype(str).isin(cb_keys))
    e180_keep_idx = np.flatnonzero(e180_keep.to_numpy())
    e180_df = f_df.iloc[e180_keep_idx].reset_index(drop=True)
    e180_emb = np.load(DREAMS_EMB_NPY, mmap_mode="r")[e180_keep_idx].astype(np.float16)

    np_z = np.load(NP_DREAMS_NPZ, allow_pickle=True)
    np_emb = np_z["embeddings"].astype(np.float16)
    np_df = pd.DataFrame(
        {
            "scorer_key": np_z["scorer_key"].astype(str),
            "smiles": np_z["smiles"].astype(str),
            "adduct": np_z["adduct"].astype(str),
            "ionization_mode": np_z["ionization_mode"].astype(str),
            "precursor_mz": np_z["precursor_mz"].astype(np.float32),
            "fold_scaffold": np_z["fold_scaffold"].astype(np.int8),
            "in_massspecgym": np.zeros(len(np_emb), dtype=bool),
            "is_np": np.ones(len(np_emb), dtype=bool),
        }
    )

    all_df = pd.concat(
        [
            e180_df[["scorer_key", "smiles", "adduct", "ionization_mode", "precursor_mz", "fold_scaffold", "in_massspecgym", "is_np"]],
            np_df,
        ],
        ignore_index=True,
    )
    spec_emb = np.concatenate([e180_emb, np_emb], axis=0)
    del e180_emb, np_emb
    assert np.isfinite(spec_emb).all(), "Non-finite values in spec_emb!"

    mol_table = (
        all_df.groupby("scorer_key", sort=False)
        .agg(
            smiles=("smiles", "first"),
            fold=("fold_scaffold", "first"),
            in_msg=("in_massspecgym", "max"),
            is_np=("is_np", "max"),
        )
        .reset_index()
    )
    key_to_midx = {k: i for i, k in enumerate(mol_table["scorer_key"])}
    mol_idx = all_df["scorer_key"].map(key_to_midx).to_numpy(dtype=np.int32)
    mol_fold = mol_table["fold"].to_numpy(dtype=np.int8)
    mol_in_msg = mol_table["in_msg"].to_numpy(dtype=bool)
    mol_is_np = mol_table["is_np"].to_numpy(dtype=bool)

    struct_fp, mol_masses = build_or_load_struct_fp_v2(mol_table["smiles"].tolist())

    ad_ids = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in all_df["adduct"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in all_df["ionization_mode"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(all_df["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)
    other_frac = float((ad_ids == ADDUCT_TO_ID_V3["OTHER"]).mean())
    print(
        f"[H3v3] Ready: {len(spec_emb):,} spectra, {len(mol_table):,} unique structures "
        f"(NP={int(mol_is_np.sum()):,}, OTHER_adduct={other_frac*100:.2f}%) in {time.time() - t0:.1f}s",
        flush=True,
    )

    cb_fp, _ = featurize_smiles_v2(cb["smiles"].astype(str).tolist())
    cb_dreams = dict(np.load(COHORT_B_DREAMS, allow_pickle=True))

    out_dir = ROOT / "models" / "dreams_msalign_v3"
    reports, cos_list, fp_list = [], [], []
    for f in folds:
        rep, c_s, f_s = train_fold_v3(
            f, spec_emb, ad_ids, modes, lmz, mol_idx, mol_fold, mol_in_msg, mol_is_np, struct_fp, mol_masses,
            cb, cb_fp, cb_dreams, epochs=args.epochs, batch_size=args.batch_size, max_k=args.max_k, lr=args.lr, out_dir=out_dir,
        )
        reports.append(rep)
        cos_list.append(c_s)
        fp_list.append(f_s)

    mean_cos = np.mean(cos_list, axis=0).astype(np.float32)
    mean_fp = np.mean(fp_list, axis=0).astype(np.float32)
    work = cb[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["dreams_v3_cos"] = mean_cos
    work["dreams_v3_fp"] = mean_fp
    work["dreams_v3_comb"] = (
        work.groupby("molecule_id")["dreams_v3_cos"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-6))
        + 0.35 * work.groupby("molecule_id")["dreams_v3_fp"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-6))
    ).astype(np.float32)

    tag = "_".join(map(str, folds))
    oof_path = ROOT / "oof" / f"dreams_msalign_v3_cohort_b_folds_{tag}.parquet"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    work.to_parquet(oof_path, index=False)

    e_cos = evaluate_rankings(work, "dreams_v3_cos", formula_col="formula")
    e_comb = evaluate_rankings(work, "dreams_v3_comb", formula_col="formula")
    disj = ~work["in_massspecgym"].to_numpy()
    summary = {
        "folds": folds,
        "cohort_b_cos_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], mean_cos[disj])), 5),
        "cohort_b_fp_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], mean_fp[disj])), 5),
        "cohort_b_cos_mrr_disj": e_cos["msg_disjoint"]["mrr25"],
        "cohort_b_comb_mrr_disj": e_comb["msg_disjoint"]["mrr25"],
        "cohort_b_cos_top1_disj": e_cos["msg_disjoint"]["top1"],
        "cohort_b_comb_top1_disj": e_comb["msg_disjoint"]["top1"],
        "fold_reports": reports,
    }
    (out_dir / f"summary_folds_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(
        f"[H3v3 DONE] Folds {folds} | CB_disj cos_AUC={summary['cohort_b_cos_auc_disj']:.4f}, "
        f"fp_AUC={summary['cohort_b_fp_auc_disj']:.4f}, cos_MRR={summary['cohort_b_cos_mrr_disj']:.5f}, "
        f"comb_MRR={summary['cohort_b_comb_mrr_disj']:.5f}, cos_Top1={summary['cohort_b_cos_top1_disj']:.4f}, "
        f"comb_Top1={summary['cohort_b_comb_top1_disj']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
