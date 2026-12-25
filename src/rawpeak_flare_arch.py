#!/usr/bin/env python3
"""Phase 2 Architecture: `RawPeak-FLARE` — 100% Zero-DreaMS Raw-Peak & Neutral-Loss
Transformer with Bidirectional Peak <-> 2D-Graph/Substructure Cross-Attention!

Strict Orthogonality Contract:
  - ZERO DreaMS embeddings, ZERO ICEBERG/GLACIER scores, ZERO library_max, ZERO bio-prior!
  - Sees raw Top-150 peaks (INCLUDING `m/z > 1000`!), exact neutral losses `precursor_mz - mz`,
    continuous Fourier embeddings of BOTH `m/z` and `neutral_loss`, continuous CE, polarity,
    adduct, and instrument (`timsTOF` vs `Orbitrap` vs `QTOF`).
  - Candidate molecule represented by 4-layer Pure-PyTorch GINE (atom tokens + 32 BRICS/SMARTS
    substructure tokens) — offline-cached for blazing training & < 2 min Kaggle GPU inference!
  - Two-stage interaction:
      1. Fast Peak-Set Transformer (2 layers, 4 heads, d=128) encodes query spectra once per molecule
         (aggregating multiple CEs / dual-polarity spectra cleanly via multi-spectrum peak fusion!).
      2. 2-layer Bidirectional FLARE Cross-Attention between Peak Tokens [N_p, 128] and Candidate
         Substructure+Global Tokens [34, 128], producing a fine-grained listwise compatibility score!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from dreams_v5_arch import ADDUCT_VOCAB_V5, INSTRUMENT_VOCAB, ContinuousCEEncoder
    from mol_graph_cache import N_SUBSTRUCTS, PureGINEBackbone
except ImportError:
    from src.dreams_v5_arch import ADDUCT_VOCAB_V5, INSTRUMENT_VOCAB, ContinuousCEEncoder
    from src.mol_graph_cache import N_SUBSTRUCTS, PureGINEBackbone


class DualMassFourier(nn.Module):
    """Multi-scale sinusoidal Fourier features for high-res m/z and neutral loss (up to 3000 Da)."""

    def __init__(self, out_dim: int = 48) -> None:
        super().__init__()
        half = out_dim // 2
        # Span fine sub-Dalton precision (freq ~ 50) to coarse 1000 Da scale (freq ~ 0.002)
        freqs = torch.exp(torch.linspace(math.log(0.002), math.log(40.0), half))
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            ang = x.float().unsqueeze(-1) * self.freqs.float()
            return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class BidirectionalCrossBlock(nn.Module):
    """One FLARE bidirectional cross-attention block: Candidate <-> Peak Tokens."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.c_norm1 = nn.LayerNorm(d_model)
        self.p_norm1 = nn.LayerNorm(d_model)
        self.c2p_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.p2c_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.c_norm2 = nn.LayerNorm(d_model)
        self.p_norm2 = nn.LayerNorm(d_model)
        self.c_ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.p_ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        cand_tok: torch.Tensor,   # [B, M, D]
        peak_tok: torch.Tensor,   # [B, P, D]
        cand_pad: torch.Tensor,   # [B, M] bool (True = padded)
        peak_pad: torch.Tensor,   # [B, P] bool (True = padded)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cn = self.c_norm1(cand_tok)
        pn = self.p_norm1(peak_tok)
        c_upd, _ = self.c2p_attn(cn, pn, pn, key_padding_mask=peak_pad, need_weights=False)
        p_upd, _ = self.p2c_attn(pn, cn, cn, key_padding_mask=cand_pad, need_weights=False)
        cand_tok = cand_tok + c_upd
        peak_tok = peak_tok + p_upd
        cand_tok = cand_tok + self.c_ff(self.c_norm2(cand_tok))
        peak_tok = peak_tok + self.p_ff(self.p_norm2(peak_tok))
        return cand_tok, peak_tok


class RawPeakFLARENet(nn.Module):
    """Lightweight 100% Zero-DreaMS Raw-Peak <-> 2D-Graph/Substructure Cross-Attention Reranker (~3.5-5M params)."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        peak_layers: int = 2,
        cross_layers: int = 2,
        gine_layers: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        # Raw peak tokenizer (m/z + neutral loss dual Fourier + intensity + metadata)
        self.mz_fourier = DualMassFourier(48)
        self.nl_fourier = DualMassFourier(48)
        self.ce_enc = ContinuousCEEncoder(16)
        self.pol_emb = nn.Embedding(2, 8)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB_V5), 16)
        self.inst_emb = nn.Embedding(len(INSTRUMENT_VOCAB), 8)

        # Scalar peak features: [mz/3000, sqrt(I), nl/3000, nl/prec, exp(-|prec-mz|/50), rank_pct, log1p(mz)/8] (7)
        peak_in_dim = 48 + 48 + 7 + 16 + 8 + 16 + 8  # 151
        self.peak_in = nn.Sequential(
            nn.Linear(peak_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        p_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.peak_encoder = nn.TransformerEncoder(p_layer, num_layers=peak_layers)
        self.peak_pool_gate = nn.Linear(d_model, 1)

        # Candidate 2D Molecular Graph GINE (outputs global readout + 32 substructure tokens)
        self.mol_gine = PureGINEBackbone(hidden_dim=d_model, num_layers=gine_layers, dropout=dropout)
        self.mol_global_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
        )

        # Bidirectional FLARE Peak <-> Substructure Cross-Attention
        self.cross_blocks = nn.ModuleList(
            [BidirectionalCrossBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(cross_layers)]
        )
        self.cand_attn_pool = nn.Linear(d_model, 1)
        self.peak_cross_pool = nn.Linear(d_model, 1)

        # Global contrastive cosine alignment head (aux regularization + fast retrieval!)
        self.spec_global_head = nn.Linear(d_model, d_model)
        self.cand_global_head = nn.Linear(d_model * 2, d_model)

        # Pair/Listwise FLARE compatibility scorer (takes cross-attended cand + cross-attended peak + product + diff + 16 high_mz)
        scorer_in = d_model * 4 + 16
        self.scorer = nn.Sequential(
            nn.LayerNorm(scorer_in),
            nn.Linear(scorer_in, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_peaks(
        self,
        peak_mz: torch.Tensor,        # [Q, P] float32 (0 = pad)
        peak_int: torch.Tensor,       # [Q, P] float32 in [0, 1]
        prec_mz: torch.Tensor,        # [Q] float32
        ce_ev: torch.Tensor,          # [Q] float32
        ce_valid: torch.Tensor,       # [Q] float32
        pol_id: torch.Tensor,         # [Q] long
        adduct_id: torch.Tensor,      # [Q] long
        inst_id: torch.Tensor,        # [Q] long
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one (or merged multi-CE/dual-polarity) query peak tensor [Q, P] into contextual peak tokens."""
        Q, P = peak_mz.shape
        valid = peak_mz > 0.0
        pad = ~valid

        mz = peak_mz.float()
        it = peak_int.float().clamp(min=0.0, max=1.0)
        prec = prec_mz.float().clamp(min=10.0).unsqueeze(1)  # [Q, 1]
        nl = (prec - mz).clamp(min=-50.0, max=3000.0)
        rel_nl = (nl / prec).clamp(min=-0.2, max=1.2)
        near_prec = torch.exp(-torch.abs(prec - mz) / 50.0)
        sq_it = torch.sqrt(it)

        # Intensity rank percentile within each spectrum
        rank_pct = torch.argsort(torch.argsort(it, dim=1), dim=1).float() / max(float(P - 1), 1.0)
        scalars = torch.stack(
            [mz / 3000.0, sq_it, nl / 3000.0, rel_nl, near_prec, rank_pct, torch.log1p(mz) / 8.0],
            dim=-1,
        )  # [Q, P, 7]

        meta = torch.cat(
            [
                self.ce_enc(ce_ev.float(), ce_valid.float()),
                self.pol_emb(pol_id),
                self.adduct_emb(adduct_id),
                self.inst_emb(inst_id),
            ],
            dim=-1,
        )  # [Q, 48]
        meta_exp = meta.unsqueeze(1).expand(Q, P, -1)

        feat = torch.cat([self.mz_fourier(mz), self.nl_fourier(nl.clamp(min=0.0)), scalars, meta_exp], dim=-1)
        tok = self.peak_in(feat)
        # Ensure at least token 0 is unmasked so Transformer never produces NaN on degenerate empty spectrum
        safe_pad = pad.clone()
        all_pad = safe_pad.all(dim=1)
        if all_pad.any():
            safe_pad[all_pad, 0] = False

        tok = self.peak_encoder(tok, src_key_padding_mask=safe_pad)
        tok = tok * (~safe_pad).unsqueeze(-1).to(tok.dtype)

        # Global peak vector for fast contrastive aux loss
        g_l = self.peak_pool_gate(tok).float().squeeze(-1).masked_fill(safe_pad, -1e9)
        g_w = torch.softmax(g_l, dim=1).to(tok.dtype).unsqueeze(-1)
        g_vec = F.normalize(self.spec_global_head((tok * g_w).sum(dim=1)), p=2, dim=-1)
        return tok, safe_pad, g_vec

    def encode_candidates(self, graph_batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode candidate molecular graphs once into [C, 34, D] tokens (2 global + 32 substructure) & global vec."""
        _, graph_h, sub_tok, sub_val = self.mol_gine(
            graph_batch["atom_x"],
            graph_batch["edge_index"],
            graph_batch["edge_attr"],
            graph_batch["batch"],
            graph_batch["num_graphs"],
            sub_g=graph_batch["sub_g"],
            sub_s=graph_batch["sub_s"],
            sub_a=graph_batch["sub_a"],
            sub_counts=graph_batch["sub_counts"],
        )
        assert sub_tok is not None and sub_val is not None
        C = graph_h.size(0)
        g2 = self.mol_global_proj(graph_h).view(C, 2, self.d_model)  # 2 global graph summary tokens
        cand_tok = torch.cat([g2, sub_tok], dim=1)  # [C, 34, D]
        g_valid = torch.ones((C, 2), dtype=torch.bool, device=graph_h.device)
        cand_pad = ~torch.cat([g_valid, sub_val], dim=1)  # [C, 34] bool (True = padded)
        cand_gvec = F.normalize(self.cand_global_head(graph_h), p=2, dim=-1)
        return cand_tok, cand_pad, cand_gvec

    def score_pairs(
        self,
        peak_tok: torch.Tensor,    # [N, P, D]
        peak_pad: torch.Tensor,    # [N, P] bool
        high_mz: torch.Tensor,     # [N, 16] float
        cand_tok: torch.Tensor,    # [N, 34, D]
        cand_pad: torch.Tensor,    # [N, 34] bool
    ) -> torch.Tensor:
        """Compute fine-grained bidirectional FLARE cross-attention scores for N (query, candidate) pairs."""
        c_t, p_t = cand_tok, peak_tok
        for blk in self.cross_blocks:
            c_t, p_t = blk(c_t, p_t, cand_pad, peak_pad)

        # Attention-pooled candidate & peak cross vectors
        cw = torch.softmax(self.cand_attn_pool(c_t).float().squeeze(-1).masked_fill(cand_pad, -1e9), dim=1).to(c_t.dtype)
        pw = torch.softmax(self.peak_cross_pool(p_t).float().squeeze(-1).masked_fill(peak_pad, -1e9), dim=1).to(p_t.dtype)
        c_vec = (c_t * cw.unsqueeze(-1)).sum(dim=1)
        p_vec = (p_t * pw.unsqueeze(-1)).sum(dim=1)

        joint = torch.cat([c_vec, p_vec, c_vec * p_vec, torch.abs(c_vec - p_vec), high_mz.to(c_vec.dtype)], dim=-1)
        return self.scorer(joint).squeeze(-1)
