#!/usr/bin/env python3
"""S37 Campaign C3: RegioSlate-XL Peak-Slate + Candidate-Set + Absent Head on Frozen V12/V14 Physics.

Key architectural synthesis (combining heliosli Regio-XL + PX v2 + V12/V14 exact-mass physics):
  1. Operates on EXACT-MASS peak-level alignment tables computed from our frozen V12-XL (20ch)
     and V14-Depth3 (28ch) forward-fragmentation models across up to M=6 multi-CE / dual-polarity
     spectra (P_tot <= 192 observed peaks), PLUS explicit absent-fragment & unexplained-peak stats.
  2. 2-Layer Peak-Slate Cross-Candidate Attention: for EACH observed peak p, all K candidates in
     the same-formula slate attend to each other to compare who explains peak p cleanly (1-bond vs
     rearrangement vs missing) relative to competing regioisomers!
  3. 2-Layer Within-Candidate Multi-Spectrum Peak Attention with PX-v2 41-channel neutral-loss
     relation bias (+-0.005 Da across 20 common monoisotopic neutral losses, fwd/bwd/self).
  4. 3-Layer Permutation-Invariant Candidate-Set Transformer across all K candidates (no positional
     ordering -> zero slate-size or order overfitting!).
  5. Residual Ranking Head (anchored to V12 + V14) + Explicit Slate-Level Absent/Novelty Head
     (`absent_logit`: detects when the true structure is ABSENT from the slate or Rank-1 contradicts
     major diagnostic peaks!).

Zero extra GNN cost at Kaggle inference: reuses V12/V14 forward predictions directly!
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# 20 common monoisotopic neutral losses (Da) from MS/MS chemistry & PX v2
NEUTRAL_LOSSES = [
    18.010565, 17.026549, 27.994915, 43.989829, 46.005479,
    28.031300, 32.026215, 30.010565, 35.976678, 42.010565,
    16.031300,  2.015650, 15.023475, 42.046950, 27.010899,
    79.956815, 162.052824, 176.032088, 146.057909, 132.042259,
]
N_NL_REL = 2 * len(NEUTRAL_LOSSES) + 1  # 41
NL_TOL_DA = 0.006


class PeakSlateBlock(nn.Module):
    """At each peak p, all K candidates in the slate attend to each other (permutation-invariant)."""

    def __init__(self, d: int = 192, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        # x: (B, K, P, d), cand_valid: (B, K) True = valid candidate
        B, K, P, D = x.shape
        # Transpose to (B*P, K, D) so candidates attend to candidates at each peak!
        xp = x.permute(0, 2, 1, 3).reshape(B * P, K, D)
        cm = cand_valid.unsqueeze(1).expand(B, P, K).reshape(B * P, K)  # (B*P, K)
        y = self.n1(xp)
        q, k, v = self.qkv(y).view(B * P, K, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        # Key padding mask: True = allowed
        attn_mask = cm[:, None, None, :]  # (B*P, 1, 1, K)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.drop.p if self.training else 0.0)
        xp = xp + self.drop(self.o(a.transpose(1, 2).reshape(B * P, K, D)))
        xp = xp + self.drop(self.ff(self.n2(xp)))
        return xp.view(B, P, K, D).permute(0, 2, 1, 3)


class PeakNLAttnBlock(nn.Module):
    """Within each candidate, peaks across all spectra attend with 41-ch Neutral-Loss relation bias."""

    def __init__(self, d: int = 192, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.rel_proj = nn.Linear(N_NL_REL, n_heads)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pk_valid: torch.Tensor, rel_bias_in: torch.Tensor) -> torch.Tensor:
        # x: (B, K, P, d), pk_valid: (B, P), rel_bias_in: (B, P, P, N_NL_REL)
        B, K, P, D = x.shape
        rb = self.rel_proj(rel_bias_in).permute(0, 3, 1, 2)  # (B, H, P, P)
        # Mask invalid keys
        rb = rb.masked_fill(~pk_valid[:, None, None, :], -1e4)
        rb = rb.unsqueeze(1).expand(B, K, self.n_heads, P, P).reshape(B * K, self.n_heads, P, P)

        xc = x.reshape(B * K, P, D)
        y = self.n1(xc)
        q, k, v = self.qkv(y).view(B * K, P, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=rb, dropout_p=self.drop.p if self.training else 0.0)
        xc = xc + self.drop(self.o(a.transpose(1, 2).reshape(B * K, P, D)))
        xc = xc + self.drop(self.ff(self.n2(xc)))
        return xc.view(B, K, P, D)


class CandSetBlock(nn.Module):
    """Permutation-invariant Candidate-Set Transformer block across K candidates."""

    def __init__(self, d: int = 192, n_heads: int = 6, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, d)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, c: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        # c: (B, K, D), cand_valid: (B, K)
        B, K, D = c.shape
        y = self.n1(c)
        q, k, v = self.qkv(y).view(B, K, 3, self.n_heads, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=cand_valid[:, None, None, :], dropout_p=self.drop.p if self.training else 0.0
        )
        c = c + self.drop(self.o(a.transpose(1, 2).reshape(B, K, D)))
        c = c + self.drop(self.ff(self.n2(c)))
        return c


class S37RegioSlateHead(nn.Module):
    """Peak-Slate + Neutral-Loss Peak-Attn + Candidate-Set + Absent/Unexplained Head."""

    def __init__(
        self,
        d_align: int = 22,
        d_cand: int = 18,
        d: int = 192,
        n_heads: int = 6,
        peak_slate_layers: int = 2,
        peak_nl_layers: int = 2,
        cand_set_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cfg = dict(
            d_align=d_align, d_cand=d_cand, d=d, n_heads=n_heads,
            peak_slate_layers=peak_slate_layers, peak_nl_layers=peak_nl_layers,
            cand_set_layers=cand_set_layers, dropout=dropout,
        )
        self.register_buffer("nl_table", torch.tensor(NEUTRAL_LOSSES, dtype=torch.float32), persistent=True)

        self.align_in = nn.Sequential(
            nn.Linear(d_align, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
        )
        # Interleave Peak-Slate (cross-candidate) and Peak-NL (within-candidate cross-spectrum)
        self.slate_blocks = nn.ModuleList([PeakSlateBlock(d, n_heads, dropout) for _ in range(peak_slate_layers)])
        self.nl_blocks = nn.ModuleList([PeakNLAttnBlock(d, n_heads, dropout) for _ in range(peak_nl_layers)])

        self.pk_pool_norm = nn.LayerNorm(d)
        self.pk_pool_w = nn.Linear(d, 1)

        self.cand_in = nn.Sequential(
            nn.Linear(d + d_cand, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
        )
        self.cand_blocks = nn.ModuleList([CandSetBlock(d, n_heads, dropout) for _ in range(cand_set_layers)])
        self.cand_norm = nn.LayerNorm(d)

        # Residual score head (initialized small so training starts cleanly from V12+V14 anchor!)
        self.score_head = nn.Sequential(
            nn.Linear(d + d_cand, d // 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d // 2, 1)
        )
        self.anchor_w = nn.Parameter(torch.tensor([0.5, 0.5], dtype=torch.float32))
        self.log_tau = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Explicit Unexplained-Peak & Slate-Level Truth-Absent Head
        self.unexp_peak_proj = nn.Sequential(
            nn.Linear(d + 4, d // 2), nn.LayerNorm(d // 2), nn.GELU()
        )
        self.unexp_pool_w = nn.Linear(d // 2, 1)
        self.absent_head = nn.Sequential(
            nn.Linear(d + d // 2 + 6, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
        )

    def _nl_relations(self, pk_mz: torch.Tensor) -> torch.Tensor:
        # pk_mz: (B, P) -> (B, P, P, 41)
        diff = pk_mz[:, :, None] - pk_mz[:, None, :]
        L = self.nl_table.to(dtype=pk_mz.dtype, device=pk_mz.device)
        fwd = (diff[..., None] - L).abs() <= NL_TOL_DA
        bwd = (-diff[..., None] - L).abs() <= NL_TOL_DA
        eye = torch.eye(pk_mz.shape[1], device=pk_mz.device, dtype=torch.bool).unsqueeze(0).expand(pk_mz.shape[0], -1, -1)[..., None]
        return torch.cat([fwd, bwd, eye], dim=-1).to(dtype=pk_mz.dtype)

    def forward(
        self,
        align_feat: torch.Tensor,   # (B, K, P, d_align)
        cand_feat: torch.Tensor,    # (B, K, d_cand)
        anchor_z: torch.Tensor,     # (B, K, 2) [z_v12, z_v14]
        pk_mz: torch.Tensor,        # (B, P)
        pk_int: torch.Tensor,       # (B, P) sqrt-normalized obs intensity
        pk_valid: torch.Tensor,     # (B, P) bool
        cand_valid: torch.Tensor,   # (B, K) bool
        pk_best_expl: torch.Tensor, # (B, P, 2) [max_c expl_v12, max_c expl_v14]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, P, _ = align_feat.shape
        x = self.align_in(align_feat)  # (B, K, P, d)
        rel = self._nl_relations(pk_mz)

        n_int = max(len(self.slate_blocks), len(self.nl_blocks))
        for i in range(n_int):
            if i < len(self.slate_blocks):
                x = self.slate_blocks[i](x, cand_valid)
            if i < len(self.nl_blocks):
                x = self.nl_blocks[i](x, pk_valid, rel)

        # Intensity-aware attention pooling over peaks per candidate -> (B, K, d)
        xn = self.pk_pool_norm(x)
        aw = self.pk_pool_w(xn).squeeze(-1)  # (B, K, P)
        aw = aw.masked_fill(~pk_valid[:, None, :], -1e4)
        w = torch.softmax(aw, dim=-1)
        c_pk = (w.unsqueeze(-1) * xn).sum(dim=2)  # (B, K, d)

        c = self.cand_in(torch.cat([c_pk, cand_feat], dim=-1))
        for blk in self.cand_blocks:
            c = blk(c, cand_valid)
        c = self.cand_norm(c)

        # Residual listwise ranking score
        delta_s = self.score_head(torch.cat([c, cand_feat], dim=-1)).squeeze(-1)  # (B, K)
        base_s = (anchor_z * self.anchor_w[None, None, :]).sum(dim=-1)
        scores = (base_s + delta_s) * torch.exp(self.log_tau.clamp(-2.0, 2.0))
        scores = scores.masked_fill(~cand_valid, -1e4)

        # Slate-level Absent / Novelty Head
        # Best candidate representation + slate max/margin + unexplained peak pooling
        best_w = torch.softmax(scores, dim=-1)  # (B, K)
        c_top = (best_w.unsqueeze(-1) * c).sum(dim=1)  # (B, d)

        # Peak-level best candidate embedding & unexplained peak features
        x_top = (best_w[:, :, None, None] * x).sum(dim=1)  # (B, P, d)
        unexp_in = torch.cat([
            x_top,
            pk_int.unsqueeze(-1),
            pk_best_expl,
            (1.0 - pk_best_expl.max(dim=-1, keepdim=True).values),
        ], dim=-1)  # (B, P, d+4)
        uh = self.unexp_peak_proj(unexp_in)  # (B, P, d//2)
        uw = self.unexp_pool_w(uh).squeeze(-1).masked_fill(~pk_valid, -1e4)
        u_pool = (torch.softmax(uw, dim=-1).unsqueeze(-1) * uh).sum(dim=1)  # (B, d//2)

        # Slate summary stats (top1 score, top1-top2 margin, mean/max cand coverage, entropy)
        top2 = torch.topk(scores, k=min(2, K), dim=-1).values
        s_top1 = top2[:, 0:1]
        s_gap = (top2[:, 0:1] - top2[:, 1:2]) if K >= 2 else torch.zeros_like(s_top1)
        s_ent = -(best_w * torch.log(best_w.clamp_min(1e-8))).sum(dim=-1, keepdim=True)
        # Mean unexplained intensity across valid peaks
        pv_f = pk_valid.float()
        w_int = pk_int * pv_f
        u_frac = ((1.0 - pk_best_expl.max(dim=-1).values) * w_int).sum(dim=-1, keepdim=True) / w_int.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        max_cov = (pk_best_expl.max(dim=-1).values * w_int).sum(dim=-1, keepdim=True) / w_int.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        n_cands_f = torch.log1p(cand_valid.float().sum(dim=-1, keepdim=True)) / 4.0
        slate_stats = torch.cat([s_top1, s_gap, s_ent, u_frac, max_cov, n_cands_f], dim=-1)  # (B, 6)

        absent_logit = self.absent_head(torch.cat([c_top, u_pool, slate_stats], dim=-1)).squeeze(-1)  # (B,)
        return scores, absent_logit
