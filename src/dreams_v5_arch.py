#!/usr/bin/env python3
"""Phase 1 Architecture: `DreaMS-v5-Tuned` — LoRA Layers 6-7 + CE/Polarity/Instrument/SNR
Dual-Branch Cross-Polarity Set-Attention + 5-Layer 2D Graph GINE Molecule Tower.

Key design guarantees:
1. Bit-for-bit pretrained parity at init (all LoRA B matrices zero-initialized; frozen layers 0-4
   run under `torch.no_grad()` to save VRAM & compute).
2. Explicit `timsTOF` / `Orbitrap` / `QTOF`, stepped-CE Fourier(32), polarity, adduct(22),
   within-instrument BPI_z, SNR, peak-count, and `m/z > 1000` 16-bin high-mass conditioning!
3. Dual-branch multi-spectrum encoder:
     - Branch A: Per-spectrum Set-Attention (2 layers, 4 heads, float32 stability) + learned quality
       pooling + bidirectional Pos<->Neg Cross-Polarity Attention (masked on single-polarity molecules).
     - Branch B: Polarity-merged Multi-CE soft-aligned spectrum branch (handles stepped 20/40/60 eV).
4. Truly non-MLP molecule tower: 5-layer Pure-PyTorch GINE (atom/bond graph) + physchem/OmniRep skip.
5. Tiny checkpoint export: saves ONLY trainable delta/head/GINE weights (~15-20 MB fp16 per fold),
   loading the frozen base `embedding_model_state_dict.pt` from disk/Kaggle input!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mol_graph_cache import PureGINEBackbone
except ImportError:
    from src.mol_graph_cache import PureGINEBackbone

INSTRUMENT_VOCAB = ("timsTOF", "Orbitrap", "QTOF", "ITFT", "Other")
INSTRUMENT_TO_ID = {k: i for i, k in enumerate(INSTRUMENT_VOCAB)}

ADDUCT_VOCAB_V5 = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+CH2O2-H]-",
    "[M+FA-H]-",
    "[M+Cl]-",
    "[M-H2O+H]+",
    "[M+H-H2O]+",
    "[M+K]+",
    "[2M+H]+",
    "[2M+Na]+",
    "[2M-H]-",
    "[M+C2H4O2-H]-",
    "[M-2H2O+H]+",
    "[M]+",
    "[M+2H]2+",
    "[M-H2O-H]-",
    "OTHER",
)
ADDUCT_TO_ID_V5 = {k: i for i, k in enumerate(ADDUCT_VOCAB_V5)}


class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around a frozen nn.Linear (zero-init B for exact pretrained init)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scale = alpha / float(rank)
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
        return out + delta


class LoRADreaMSAttention(nn.Module):
    """LoRA wrapper around DreaMS custom packed-QKVO MultiheadAttention (zero-init B)."""

    def __init__(self, base_att: nn.Module, rank: int = 8, alpha: float = 16.0, dropout: float = 0.05) -> None:
        super().__init__()
        self.base_att = base_att
        for p in self.base_att.parameters():
            p.requires_grad = False
        d_model = int(base_att.d_model)
        self.d_model = d_model
        self.n_heads = int(base_att.n_heads)
        self.head_dim = int(base_att.head_dim)
        self.scale_att = float(base_att.scale)
        self.att_dropout = float(base_att.dropout)
        self.lora_scale = alpha / float(rank)
        self.drop = nn.Dropout(dropout)

        # Low-rank adapters for Q, K, V (packed [3*D, r]) and O ([D, r])
        self.qkv_A = nn.Parameter(torch.empty(rank, d_model))
        self.qkv_B = nn.Parameter(torch.zeros(3 * d_model, rank))
        self.o_A = nn.Parameter(torch.empty(rank, d_model))
        self.o_B = nn.Parameter(torch.zeros(d_model, rank))
        nn.init.kaiming_uniform_(self.qkv_A, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.o_A, a=math.sqrt(5))

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        graphormer_dists: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bs, n, d = x.shape
        qkv = self.base_att._proj(x, end=3 * self.d_model) + F.linear(F.linear(self.drop(x), self.qkv_A), self.qkv_B) * self.lora_scale
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale_att
        if graphormer_dists is not None:
            att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
            scores = scores + att_bias
        if mask is not None:
            # Match exact DreaMS masking orientation for bit-for-bit pretrained parity!
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(-1), -1e9)
        attn = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        attn = F.dropout(attn, p=self.att_dropout, training=self.training)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bs, n, d)
        return self.base_att.proj_o(out) + F.linear(F.linear(self.drop(out), self.o_A), self.o_B) * self.lora_scale


class LoRADreaMSEncoder(nn.Module):
    """Wraps a loaded `dreams_minimal_model.DreaMSEmbeddingModel` with:
      - Frozen Layers 0..(freeze_layers-1) executed under `torch.no_grad()`
      - LoRA on Layers freeze_layers..6 (Attention Q/K/V/O + FFN in/out)
      - Trainable LayerNorms on top layers + trainable output head
    """

    def __init__(
        self,
        base_dreams_model: nn.Module,
        *,
        freeze_layers: int = 5,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.freeze_layers = freeze_layers
        self.model = base_dreams_model

        # Freeze entire base model first
        for p in self.model.parameters():
            p.requires_grad = False

        enc = self.model.backbone.transformer_encoder
        n_layers = len(enc.atts)
        for i in range(freeze_layers, n_layers):
            enc.atts[i] = LoRADreaMSAttention(enc.atts[i], rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
            enc.ffs[i].in_proj = LoRALinear(enc.ffs[i].in_proj, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
            enc.ffs[i].out_proj = LoRALinear(enc.ffs[i].out_proj, rank=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
            for p in enc.scales[2 * i].parameters():
                p.requires_grad = True
            for p in enc.scales[2 * i + 1].parameters():
                p.requires_grad = True
        for p in enc.scales[-1].parameters():
            p.requires_grad = True
        for p in self.model.head.parameters():
            p.requires_grad = True

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        """spec: [B, 101, 2] float32 -> [B, 1024] adapted DreaMS embedding."""
        bb = self.model.backbone
        enc = bb.transformer_encoder

        # Execute frozen stem (strictly FP32 for Fourier phase precision!) + layers 0..(freeze_layers-1) under no_grad
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=False):
                spec_f = spec.float()
                padding_mask = spec_f[:, :, 0] == 0
                norm = spec_f.new_tensor([1000.0, 1.0])
                peak_embs = bb.ff_peak(spec_f / norm)
                fourier_features = bb.ff_fourier(bb.fourier_enc(spec_f[..., [0]]))
                x = torch.cat([peak_embs, fourier_features], dim=-1)
                graphormer_dists = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)
            for i in range(self.freeze_layers):
                x = enc._layer_forward(i, x, padding_mask, graphormer_dists)

        # Detach at boundary, then run trainable LoRA layers freeze_layers..6
        x = x.detach()
        graphormer_dists = graphormer_dists.detach()
        for i in range(self.freeze_layers, len(enc.atts)):
            x = enc._layer_forward(i, x, padding_mask, graphormer_dists)
        x = enc.scales[-1](x)
        return self.model.head(x[:, 0, :])


class ContinuousCEEncoder(nn.Module):
    """Sinusoidal Fourier encoder for continuous collision energy in eV + missingness indicator."""

    def __init__(self, out_dim: int = 32) -> None:
        super().__init__()
        half = out_dim // 2
        freqs = torch.exp(torch.linspace(math.log(0.01), math.log(0.5), half))
        self.register_buffer("freqs", freqs)
        self.proj = nn.Linear(out_dim + 2, out_dim)

    def forward(self, ce_ev: torch.Tensor, ce_valid: torch.Tensor) -> torch.Tensor:
        # ce_ev: [...] float in [0, 200] (0 if missing); ce_valid: [...] float in {0, 1}
        ang = ce_ev.unsqueeze(-1) * self.freqs
        feat = torch.cat([torch.sin(ang), torch.cos(ang), (ce_ev / 100.0).unsqueeze(-1), ce_valid.unsqueeze(-1)], dim=-1)
        return F.gelu(self.proj(feat))


class DreaMSV5TunedNet(nn.Module):
    """Full Wave-5 Family-1 Model:
      - LoRA-adapted DreaMS Layers 6-7 (or direct cached emb pass for ablation/speed)
      - Per-spectrum rich metadata conditioning (CE Fourier, Polarity, Adduct, Instrument, BPI_z, SNR, High-m/z)
      - 2-layer float32 Set-Attention + Bidirectional Pos<->Neg Cross-Polarity Attention + Quality Pooling
      - Merged-Multi-CE dual branch
      - 5-layer Pure-PyTorch GINE Molecule Tower + Compact OmniRep/Physchem Residual
    """

    def __init__(
        self,
        base_dreams_model: nn.Module | None,
        *,
        embed_dim: int = 512,
        set_dim: int = 768,
        gine_dim: int = 256,
        gine_layers: int = 5,
        aux_fp_dim: int = 2727,  # Morgan1(512) + Morgan2(2048) + MACCS(167)
        mol_skip_dim: int = 2751,  # aux_fp_dim + 24 physchem/element/SMARTS
        freeze_layers: int = 5,
        lora_rank: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.set_dim = set_dim
        self.dreams_enc = (
            LoRADreaMSEncoder(base_dreams_model, freeze_layers=freeze_layers, lora_rank=lora_rank, lora_alpha=lora_rank * 2.0)
            if base_dreams_model is not None
            else None
        )

        # Spectrum metadata conditioning
        self.ce_enc = ContinuousCEEncoder(32)
        self.pol_emb = nn.Embedding(2, 8)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB_V5), 32)
        self.inst_emb = nn.Embedding(len(INSTRUMENT_VOCAB), 16)
        # Scalar stats: [log_prec, bpi_inst_z, bpi_valid, log_num_peaks, snr_proxy, has_high_mz] (6) + high_mz_summary (16)
        ctx_in = 32 + 8 + 32 + 16 + 6 + 16  # 110
        self.ctx_proj = nn.Sequential(
            nn.Linear(ctx_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, set_dim),
        )
        self.spec_in_proj = nn.Sequential(
            nn.Linear(1024, set_dim),
            nn.LayerNorm(set_dim),
            nn.GELU(),
        )

        # Per-spectrum Set-Attention (2 layers, 4 heads, Pre-LN)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=set_dim,
            nhead=4,
            dim_feedforward=set_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        # Bidirectional Cross-Polarity Attention (Pos attends to Neg, Neg attends to Pos)
        self.cross_pos_to_neg = nn.MultiheadAttention(set_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.cross_neg_to_pos = nn.MultiheadAttention(set_dim, num_heads=4, dropout=dropout, batch_first=True)
        self.cross_norm_p = nn.LayerNorm(set_dim)
        self.cross_norm_n = nn.LayerNorm(set_dim)
        self.cross_gate = nn.Parameter(torch.tensor(0.0))  # tanh(0)=0 smooth startup!

        # Quality-gated attention pooling over spectrum set
        self.pool_score = nn.Linear(set_dim, 1)
        self.set_out = nn.Sequential(
            nn.LayerNorm(set_dim * 2),
            nn.Linear(set_dim * 2, embed_dim),
            nn.GELU(),
        )

        # Merged-Multi-CE branch projection (pos merged + neg merged)
        self.merged_proj = nn.Sequential(
            nn.Linear(1024 + 8 + 16, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.dual_branch_fuse = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.aux_fp_head = nn.Linear(embed_dim, aux_fp_dim)

        # 5-Layer 2D Molecular Graph GINE Tower + Physchem/FP Residual Skip
        self.mol_gine = PureGINEBackbone(hidden_dim=gine_dim, num_layers=gine_layers, dropout=dropout)
        self.mol_skip = nn.Sequential(
            nn.Linear(mol_skip_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.mol_fuse = nn.Sequential(
            nn.Linear(gine_dim * 2 + 256, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

        self.logit_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def encode_raw_spectra_flat(self, spec_101: torch.Tensor) -> torch.Tensor:
        assert self.dreams_enc is not None, "dreams_enc not initialized"
        return self.dreams_enc(spec_101)

    def encode_spectrum_set(
        self,
        spec_embs: torch.Tensor,        # [B, K, 1024]
        ce_ev: torch.Tensor,            # [B, K]
        ce_valid: torch.Tensor,         # [B, K]
        pol_id: torch.Tensor,           # [B, K] long (0=pos, 1=neg)
        adduct_id: torch.Tensor,        # [B, K] long
        inst_id: torch.Tensor,          # [B, K] long
        scalars: torch.Tensor,          # [B, K, 6]
        high_mz: torch.Tensor,          # [B, K, 16]
        valid_mask: torch.Tensor,       # [B, K] bool (True = valid spectrum)
        merged_pos_emb: torch.Tensor | None = None,  # [B, 1024]
        merged_neg_emb: torch.Tensor | None = None,  # [B, 1024]
        has_pos: torch.Tensor | None = None,         # [B] bool
        has_neg: torch.Tensor | None = None,         # [B] bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Float32-safe multi-spectrum set + cross-polarity + merged-CE fusion."""
        with torch.amp.autocast("cuda", enabled=False):
            se = spec_embs.float()
            ctx = torch.cat(
                [
                    self.ce_enc(ce_ev.float(), ce_valid.float()),
                    self.pol_emb(pol_id),
                    self.adduct_emb(adduct_id),
                    self.inst_emb(inst_id),
                    scalars.float(),
                    high_mz.float(),
                ],
                dim=-1,
            )
            h = self.spec_in_proj(se) + self.ctx_proj(ctx)
            pad_mask = ~valid_mask  # True = padded
            h = self.set_transformer(h, src_key_padding_mask=pad_mask)

            # Bidirectional Pos <-> Neg Cross-Polarity Attention (only active on dual-polarity molecules!)
            pos_m = valid_mask & (pol_id == 0)
            neg_m = valid_mask & (pol_id == 1)
            both = pos_m.any(dim=1) & neg_m.any(dim=1)  # [B]
            if both.any():
                b_idx = torch.nonzero(both, as_tuple=False).squeeze(-1)
                hb = h[b_idx]
                pm_b = pos_m[b_idx]
                nm_b = neg_m[b_idx]
                # Pos queries attend to Neg keys/values
                p2n, _ = self.cross_pos_to_neg(hb, hb, hb, key_padding_mask=~nm_b, need_weights=False)
                # Neg queries attend to Pos keys/values
                n2p, _ = self.cross_neg_to_pos(hb, hb, hb, key_padding_mask=~pm_b, need_weights=False)
                g = torch.tanh(self.cross_gate)
                hb_new = hb + g * (
                    self.cross_norm_p(p2n) * pm_b.unsqueeze(-1).float()
                    + self.cross_norm_n(n2p) * nm_b.unsqueeze(-1).float()
                )
                h = h.clone()
                h[b_idx] = hb_new

            # Quality-gated attention pool + residual mean pool
            vf = valid_mask.float()
            denom = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean_h = (h * vf.unsqueeze(-1)).sum(dim=1) / denom

            att_l = self.pool_score(h).squeeze(-1).masked_fill(pad_mask, -1e9)
            att_w = torch.softmax(att_l, dim=1) * vf
            att_w = att_w / att_w.sum(dim=1, keepdim=True).clamp_min(1e-8)
            attn_h = (h * att_w.unsqueeze(-1)).sum(dim=1)
            set_vec = self.set_out(torch.cat([attn_h, mean_h], dim=-1))

            # Merged-Multi-CE branch (if provided; otherwise fallback cleanly to set_vec)
            if merged_pos_emb is not None and merged_neg_emb is not None and has_pos is not None and has_neg is not None:
                # Use dominant instrument embedding for merged branch
                inst0 = self.inst_emb(inst_id[:, 0])
                p_ctx = torch.cat([merged_pos_emb.float(), self.pol_emb(torch.zeros_like(pol_id[:, 0])), inst0], dim=-1)
                n_ctx = torch.cat([merged_neg_emb.float(), self.pol_emb(torch.ones_like(pol_id[:, 0])), inst0], dim=-1)
                mp = self.merged_proj(p_ctx) * has_pos.float().unsqueeze(-1)
                mn = self.merged_proj(n_ctx) * has_neg.float().unsqueeze(-1)
                m_cnt = (has_pos.float() + has_neg.float()).clamp_min(1.0).unsqueeze(-1)
                merged_vec = (mp + mn) / m_cnt
            else:
                merged_vec = set_vec

            z = self.dual_branch_fuse(torch.cat([set_vec, merged_vec], dim=-1))
            fp_logits = self.aux_fp_head(z)
            z = F.normalize(z, p=2, dim=-1)
            return z, fp_logits

    def encode_molecules(
        self,
        graph_batch: dict[str, Any],
        mol_skip_feats: torch.Tensor,
    ) -> torch.Tensor:
        _, graph_h, _, _ = self.mol_gine(
            graph_batch["atom_x"],
            graph_batch["edge_index"],
            graph_batch["edge_attr"],
            graph_batch["batch"],
            graph_batch["num_graphs"],
        )
        skip_h = self.mol_skip(mol_skip_feats.float())
        z = self.mol_fuse(torch.cat([graph_h.float(), skip_h], dim=-1))
        return F.normalize(z, p=2, dim=-1)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Export ONLY trainable parameters (LoRA + top norms + Set-Attn + GINE) -> ~18 MB fp16!"""
        keep = {name for name, p in self.named_parameters() if p.requires_grad}
        out = {}
        for k, v in self.state_dict().items():
            if k in keep or "ce_enc.freqs" in k:
                out[k] = v.detach().cpu().half() if v.is_floating_point() and v.dtype == torch.float32 else v.detach().cpu()
        return out

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        cur = self.state_dict()
        casted = {}
        for k, v in sd.items():
            if k in cur:
                casted[k] = v.to(dtype=cur[k].dtype)
        self.load_state_dict(casted, strict=False)
