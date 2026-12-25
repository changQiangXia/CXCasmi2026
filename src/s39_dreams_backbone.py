"""S39 DreaMS SSL Foundation Backbone + Polarity-FiLM Multi-Adduct Dual-Encoder (MIT / CC-BY-4.0, 0 NIST).

Standalone pure-PyTorch DreaMS SSL backbone pinned to pluskal-lab/DreaMS commit
dbec3a0b514a99e5056cfccde4559fda8cfe8129 (MIT) for official Zenodo 10997887 ssl_model.ckpt
(CC-BY-4.0, pure GeMS SSL, ZERO NIST, explicitly host-approved).

Incorporates all cdx(max) co-design upgrades:
  1. Exact FP32 m/z precision into DreaMS FourierFeatures (never quantizes m/z to FP16).
  2. Extracts BOTH precursor token h_prec (1024-d) AND mean-pooled fragment token h_frag (1024-d).
  3. Polarity-conditioned FiLM (gamma, beta) inside BOTH residual adapter blocks to repair OOD
     negative-mode scaling from positive-heavy GeMS pretraining without invalidating cached h.
  4. Explicit metadata+adduct projection with masked CE (ce * ce_known), one-hot polarity,
     and learned <UNK> adduct embedding (all 27 competition adducts, 0 test UNKs).
  5. Zero-initialized residual block output scales (smooth identity start).
  6. Supports both 2048-bit Morgan r=2 AND multi-scale FP (Morgan r=1,2,3 + MACCS 166) molecule towers.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

try:
    from ref_dreams_backbone_mit import (
        DreaMS,
        DataFormatA,
        deserialize_ssl_args,
        load_dreams_ssl_backbone,
        serialize_ssl_args,
    )
except ImportError:
    from experiments.s39_dreams.ref_dreams_backbone_mit import (
        DreaMS,
        DataFormatA,
        deserialize_ssl_args,
        load_dreams_ssl_backbone,
        serialize_ssl_args,
    )


def encode_dreams_spectrum(mzs, intensities, precursor: float, max_peaks: int = 128) -> np.ndarray:
    """Format one MS/MS spectrum into DreaMS (L, 2) FP32 tensor with exact m/z precision."""
    mz = np.asarray(mzs, dtype=np.float32).reshape(-1)
    it = np.asarray(intensities, dtype=np.float32).reshape(-1)
    if len(mz) != len(it):
        raise ValueError("Peak and intensity lengths differ")
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        raise ValueError("No valid peaks")
    if len(mz) > max_peaks:
        ix = np.argsort(-it, kind="stable")[:max_peaks]
        ix = ix[np.argsort(mz[ix], kind="stable")]
        mz, it = mz[ix], it[ix]
    else:
        ix = np.argsort(mz, kind="stable")
        mz, it = mz[ix], it[ix]
    imax = float(it.max())
    if imax <= 0.0 or not math.isfinite(imax):
        raise ValueError("Invalid max intensity")
    it = it / imax
    out = np.zeros((max_peaks + 1, 2), dtype=np.float32)
    out[0, 0] = float(precursor)
    out[0, 1] = 1.1
    m = len(mz)
    out[1 : 1 + m, 0] = mz
    out[1 : 1 + m, 1] = it
    return out


@torch.inference_mode()
def extract_dreams_h_prec_h_frag(backbone: DreaMS, spec_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen DreaMS backbone and return (h_prec, h_frag) each of shape (B, 1024) in FP32."""
    embs = backbone(spec_t)
    h_prec = embs[:, 0, :].float()
    frag_valid = (spec_t[:, 1:, 0] > 0).to(embs.dtype).unsqueeze(-1)
    denom = frag_valid.sum(dim=1).clamp(min=1.0)
    h_frag = ((embs[:, 1:, :] * frag_valid).sum(dim=1) / denom).float()
    return h_prec, h_frag


def _expand_meta_features(meta: torch.Tensor) -> torch.Tensor:
    """Convert raw 4-d meta [prec/1000, ce/100, ce_known, pol(-1/0/+1)] into clean 6-d vector:
    [prec/1000, (ce/100)*ce_known, ce_known, is_pos, is_neg, is_unk_pol]."""
    prec = meta[:, 0:1]
    ce_known = meta[:, 2:3].clamp(0.0, 1.0)
    ce_masked = meta[:, 1:2] * ce_known
    pol = meta[:, 3:4]
    is_pos = (pol > 0.5).to(meta.dtype)
    is_neg = (pol < -0.5).to(meta.dtype)
    is_unk = ((pol >= -0.5) & (pol <= 0.5)).to(meta.dtype)
    return torch.cat([prec, ce_masked, ce_known, is_pos, is_neg, is_unk], dim=-1)


class PolarityFiLMResidualBlock(nn.Module):
    """Residual FFN block with polarity+adduct-conditioned FiLM (gamma, beta) and zero-init residual gate."""

    def __init__(self, d_hid: int, cond_dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(d_hid)
        self.film = nn.Linear(cond_dim, 2 * d_hid)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.ffn = nn.Sequential(
            nn.Linear(d_hid, d_hid * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hid * 2, d_hid),
            nn.Dropout(dropout),
        )
        self.res_scale = nn.Parameter(torch.full((d_hid,), 1e-2))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gb = self.film(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        return x + self.res_scale * self.ffn(h)


class S39DreaMSAdapterModel(nn.Module):
    """Paradigm-3 Polarity-FiLM Dual-Encoder over frozen GeMS DreaMS (h_prec, h_frag) + 27-adduct metadata."""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        d_in = int(cfg.get("dreams_dim", 1024))
        d_hid = int(cfg.get("hidden_dim", 1024))
        d_emb = int(cfg.get("embedding", 512))
        fp_bits = int(cfg.get("fp_bits", 2048))
        n_adducts = int(cfg.get("adduct_vocab_size", 27))
        drop = float(cfg.get("dropout", 0.15))
        cond_dim = 128

        self.in_norm_p = nn.LayerNorm(d_in)
        self.in_norm_f = nn.LayerNorm(d_in)

        # Learned adduct embedding (ID 0 is a trained <UNK> token, never forced zero)
        self.adduct_emb = nn.Embedding(n_adducts, 64)
        self.cond_proj = nn.Sequential(
            nn.Linear(6 + 64, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )
        self.meta_to_hid = nn.Linear(cond_dim, d_hid)

        self.spec_in = nn.Sequential(
            nn.Linear(2 * d_in, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.spec_block1 = PolarityFiLMResidualBlock(d_hid, cond_dim, dropout=drop)
        self.spec_block2 = PolarityFiLMResidualBlock(d_hid, cond_dim, dropout=drop)
        self.spec_out_norm = nn.LayerNorm(d_hid)
        self.spec_proj = nn.Linear(d_hid, d_emb)
        # Auxiliary FP head (trained with random bit-masking & only used for regularization unless fp_score_weight > 0)
        self.fp_head = nn.Linear(d_hid, fp_bits)

        # Molecule tower (residual MLP over FP, zero-init residual scale)
        self.mol_in = nn.Sequential(
            nn.Linear(fp_bits, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.mol_norm = nn.LayerNorm(d_hid)
        self.mol_ffn = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_hid, d_hid),
            nn.Dropout(drop),
        )
        self.mol_res_scale = nn.Parameter(torch.full((d_hid,), 1e-2))
        self.mol_out = nn.Sequential(
            nn.LayerNorm(d_hid),
            nn.Linear(d_hid, d_emb),
        )

    def encode_spectra_from_dreams(
        self, h_prec: torch.Tensor, h_frag: torch.Tensor, meta: torch.Tensor, adduct_id: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hp = self.in_norm_p(h_prec)
        hf = self.in_norm_f(h_frag)
        m6 = _expand_meta_features(meta)
        aid = adduct_id.clamp(0, self.adduct_emb.num_embeddings - 1)
        cond = self.cond_proj(torch.cat([m6, self.adduct_emb(aid)], dim=-1))

        x = self.spec_in(torch.cat([hp, hf], dim=-1)) + self.meta_to_hid(cond)
        x = self.spec_block1(x, cond)
        x = self.spec_block2(x, cond)
        h = self.spec_out_norm(x)
        z = F.normalize(self.spec_proj(h), dim=-1)
        fp_logits = self.fp_head(h)
        return z, fp_logits

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        x = self.mol_in(fp)
        x = x + self.mol_res_scale * self.mol_ffn(self.mol_norm(x))
        return F.normalize(self.mol_out(x), dim=-1)

    def forward(self, h_prec, h_frag, meta, adduct_id, fp):
        zs, fp_logits = self.encode_spectra_from_dreams(h_prec, h_frag, meta, adduct_id)
        zm = self.encode_molecules(fp)
        return zs, zm, fp_logits
