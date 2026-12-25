#!/usr/bin/env python3
"""S26-FwdResid-SlateDiff: Multi-Backbone Predicted-Spectrum Differential Relational Slate Transformer.

Architecture strictly matching Codex-signed Stage-2.5 pilot specification:
  - ZERO raw molecular graph embedding, ZERO candidate position index, ZERO absolute positional encoding.
  - Strict candidate permutation equivariance (`max |f(P·X) - P·f(X)| < 1e-5`).
  - `d=128`, `n_heads=4`, ~1.3-1.6M parameters:
      1. 2-layer Differential Peak Residual Encoder on common observed-peak grid (up to 4 specs x 64 peaks).
      2. Slate-Differenced Phantom/Fidelity Encoder + Cross-CE & Polarity Consistency Aggregator.
      3. 3-layer Pairwise-Biased Candidate Relational Transformer (`pred_cos`, `peak_win_w`, `peak_win_cnt`,
         `phantom_win`, `cos_diff`, `ent_diff`, `shared_obs_cos`, and switchable `tanimoto`).
      4. Separate linear residual output `Delta_s_k` per candidate.
  - Supports Arm 1 (`S20-S2+S3` only), Arm 2 (`S20-S2+S3 + V9 + V10`), switchable `--use-tanimoto`,
    and dedicated `tanimoto_only` null-control mode (Criterion #9).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def leave_one_out_max(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Exact permutation-equivariant `max_{j != k} x_j` along dim=1 (`K`) in O(K) time.

    Args:
      x:     (B, K, ...) float32
      valid: (B, K) bool
    Returns:
      max_other: (B, K, ...) float32 (0.0 if fewer than 2 valid candidates).
    """
    K = x.shape[1]
    if K < 2:
        return torch.zeros_like(x)
    v_exp = valid.view(valid.shape[0], K, *([1] * (x.ndim - 2)))
    neg_inf = torch.full_like(x, -1e9)
    xm = torch.where(v_exp, x, neg_inf)
    top2_v, top2_i = torch.topk(xm, k=2, dim=1)  # (B, 2, ...)
    top1_i = top2_i[:, 0:1]
    k_idx = torch.arange(K, device=x.device).view(1, K, *([1] * (x.ndim - 2)))
    is_top1 = (k_idx == top1_i)
    out = torch.where(is_top1, top2_v[:, 1:2], top2_v[:, 0:1])
    # Zero out if <2 valid entries (value would be -1e9)
    out = torch.where(out > -1e8, out, torch.zeros_like(out))
    return out * v_exp.float()


def leave_one_out_min(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Exact permutation-equivariant `min_{j != k} x_j` along dim=1 (`K`)."""
    return -leave_one_out_max(-x, valid)


def slate_mean_std(x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact permutation-equivariant mean & std across valid candidates along dim=1 (`K`)."""
    v_f = valid.float().view(valid.shape[0], valid.shape[1], *([1] * (x.ndim - 2)))
    denom = v_f.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * v_f).sum(dim=1, keepdim=True) / denom
    var = (((x - mean) ** 2) * v_f).sum(dim=1, keepdim=True) / denom
    std = torch.sqrt(var.clamp_min(1e-8))
    return mean, std


class PeakTransformerBlock(nn.Module):
    """Pre-LN Self-Attention + FFN over observed peaks P within each (candidate, spectrum)."""

    def __init__(self, d: int = 128, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # x: (N, P, d), valid: (N, P) bool
        N, P, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(N, P, 3, self.n_heads, self.d_h)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_h))  # (N, H, P, P)
        # Ensure at least slot 0 is unmasked for all-empty padded rows to prevent NaN softmax
        any_v = valid.any(dim=1, keepdim=True)
        safe_v = valid.clone()
        safe_v[:, 0] = safe_v[:, 0] | (~any_v[:, 0])
        att = att.masked_fill(~safe_v[:, None, None, :], -1e9)
        w = torch.softmax(att, dim=-1)
        w = self.drop(w)
        out = torch.matmul(w, v).transpose(1, 2).reshape(N, P, d)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * valid.unsqueeze(-1).float()


class PairBiasedRelationalBlock(nn.Module):
    """Pre-LN Pairwise-Biased Candidate Relational Self-Attention + FFN (Zero Positional Encoding!)."""

    def __init__(self, d: int = 128, n_heads: int = 4, d_pair: int = 64, d_ff: int = 384, dropout: float = 0.1) -> None:
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.d_h = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.pair_bias = nn.Linear(d_pair, n_heads)
        self.pair_val = nn.Linear(d_pair, d)
        self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pair_emb: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        # x: (B, K, d), pair_emb: (B, K, K, d_pair), cand_valid: (B, K) bool
        B, K, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, K, self.n_heads, self.d_h).transpose(1, 2)  # (B, H, K, dh)
        k = self.k_proj(h).view(B, K, self.n_heads, self.d_h).transpose(1, 2)
        v = self.v_proj(h).view(B, K, self.n_heads, self.d_h).transpose(1, 2)

        pb = self.pair_bias(pair_emb).permute(0, 3, 1, 2)  # (B, H, K, K)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_h)) + pb
        any_v = cand_valid.any(dim=1, keepdim=True)
        safe_v = cand_valid.clone()
        safe_v[:, 0] = safe_v[:, 0] | (~any_v[:, 0])
        att = att.masked_fill(~safe_v[:, None, None, :], -1e9)
        w = self.drop(torch.softmax(att, dim=-1))  # (B, H, K, K)

        # Standard value aggregation + pairwise relational value messages
        pv = self.pair_val(pair_emb).view(B, K, K, self.n_heads, self.d_h).permute(0, 3, 1, 2, 4)  # (B, H, K, K, dh)
        v_msg = torch.matmul(w, v) + (w.unsqueeze(-1) * pv).sum(dim=3)  # (B, H, K, dh)
        out = v_msg.transpose(1, 2).reshape(B, K, d)
        x = x + self.drop(self.out_proj(out))
        x = x + self.ffn(self.norm2(x))
        return x * cand_valid.unsqueeze(-1).float()


class S26FwdResidSlateDiff(nn.Module):
    """Multi-Backbone Predicted-Spectrum Differential Relational Slate Transformer."""

    def __init__(
        self,
        active_bbs: Sequence[int] = (0, 1, 2, 3),
        d: int = 128,
        n_heads: int = 4,
        d_pair: int = 96,
        n_peak_layers: int = 2,
        n_rel_layers: int = 3,
        dropout: float = 0.12,
        use_tanimoto: bool = True,
        tanimoto_only: bool = False,
    ) -> None:
        super().__init__()
        self.active_bbs = tuple(int(i) for i in active_bbs)
        self.M = len(self.active_bbs)
        self.d = d
        self.use_tanimoto = bool(use_tanimoto)
        self.tanimoto_only = bool(tanimoto_only)

        # Peak-level feature dimensions: 17 per active backbone + 11 shared/consensus
        d_pk_in = 17 * self.M + 11
        self.peak_in = nn.Sequential(
            nn.Linear(d_pk_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.peak_blocks = nn.ModuleList([
            PeakTransformerBlock(d=d, n_heads=n_heads, d_ff=3 * d, dropout=dropout)
            for _ in range(n_peak_layers)
        ])
        self.peak_att_gate = nn.Linear(d, 1)
        self.peak_pool_proj = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # Spectrum-level slate-differenced phantom & fidelity encoder: 15 * 4 per backbone + 7 spec_meta
        d_phys_in = 60 * self.M + 7
        self.phys_enc = nn.Sequential(
            nn.Linear(d_phys_in, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # Combine peak representation + phantom/fidelity representation per spectrum
        self.spec_fuse = nn.Sequential(
            nn.Linear(2 * d + 7, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.spec_att_gate = nn.Linear(d, 1)

        # Candidate differential encoder: [att_mean, mean, min, max, std] over S spectra + 12 cross-CE/pol consistency
        self.cand_enc = nn.Sequential(
            nn.Linear(5 * d + 12, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Pairwise interaction encoder: 7 per backbone + is_self(1) + optional tanimoto(2)
        d_pair_in = 7 * self.M + 1 + (2 if (self.use_tanimoto or self.tanimoto_only) else 0)
        self.pair_enc = nn.Sequential(
            nn.Linear(d_pair_in, d_pair),
            nn.LayerNorm(d_pair),
            nn.GELU(),
            nn.Linear(d_pair, d_pair),
            nn.LayerNorm(d_pair),
        )

        # 3-layer Pairwise-Biased Candidate Relational Slate Transformer
        self.rel_blocks = nn.ModuleList([
            PairBiasedRelationalBlock(d=d, n_heads=n_heads, d_pair=d_pair, d_ff=3 * d, dropout=dropout)
            for _ in range(n_rel_layers)
        ])

        # Separate linear residual output Delta_s_k
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Linear(d, 1)

        # Optional lightweight learned initial node token for tanimoto_only control
        self.tan_only_tok = nn.Parameter(torch.zeros(1, 1, d))

    def _compute_peak_features(
        self,
        obs_mz: torch.Tensor,      # (B, S, P)
        obs_q: torch.Tensor,       # (B, S, P)
        spec_meta: torch.Tensor,   # (B, S, 7)
        p_hat: torch.Tensor,       # (B, K, S, P, M)
        matched: torch.Tensor,     # (B, K, S, P, M) float {0,1}
        err_norm: torch.Tensor,    # (B, K, S, P, M)
        cand_valid: torch.Tensor,  # (B, K) bool
        bb_mask: torch.Tensor,     # (B, M) float
    ) -> torch.Tensor:
        B, K, S, P, M = p_hat.shape
        q = obs_q.unsqueeze(1)  # (B, 1, S, P)
        q_exp = q.unsqueeze(-1)  # (B, 1, S, P, 1)
        sq_q = torch.sqrt(q_exp.clamp_min(0.0))
        log_q = torch.log(q_exp.clamp_min(0.0) + 1e-4)

        prec = (spec_meta[:, :, 0:1] * 1000.0).clamp_min(50.0)  # (B, S, 1)
        mz_rel = (obs_mz / prec).clamp(0.0, 1.5).unsqueeze(1).expand(B, K, S, P)
        mz_s = (obs_mz / 500.0).clamp(0.0, 3.0).unsqueeze(1).expand(B, K, S, P)

        p = p_hat.clamp_min(0.0)
        sq_p = torch.sqrt(p + 1e-10) * (p > 0).float()
        log_p = torch.log(p + 1e-4)
        log_p_s = log_p / 9.21034 + 1.0
        log_resid = (log_q - log_p) / 9.21034
        abs_sq_resid = torch.abs(sq_q - sq_p)

        # Slate-level differential peak ownership across K valid candidates!
        p_mean, p_std = slate_mean_std(p, cand_valid)
        p_z = ((p - p_mean) / (p_std + 1e-4)).clamp(-4.0, 4.0) / 4.0
        p_max_o = leave_one_out_max(p, cand_valid)
        sq_p_max_o = torch.sqrt(p_max_o.clamp_min(0.0) + 1e-10) * (p_max_o > 0).float()

        p_margin = p - p_max_o
        excl_gain = sq_q * F.relu(p_margin)
        miss_pen = sq_q * F.relu(-p_margin)
        sq_margin = sq_q * (sq_p - sq_p_max_o)

        h_mean, _ = slate_mean_std(matched, cand_valid)  # match_frac across slate
        uniq_hit = matched * (1.0 - h_mean)
        uniq_miss = (1.0 - matched) * h_mean * sq_q

        # Stack 17 features per backbone -> (B, K, S, P, M, 17)
        per_bb = torch.stack(
            [
                p, sq_p, log_p_s, log_resid, abs_sq_resid,
                matched, err_norm * matched,
                p_mean.expand_as(p), p_std.expand_as(p), p_z,
                p_margin, excl_gain, miss_pen, sq_margin,
                h_mean.expand_as(p), uniq_hit, uniq_miss,
            ],
            dim=-1,
        )
        bm = bb_mask.view(B, 1, 1, 1, M, 1)
        per_bb = per_bb * bm

        # Cross-backbone consensus features across active non-dropped backbones
        bm_sum = bb_mask.sum(dim=1).view(B, 1, 1, 1).clamp_min(1.0)
        bm_4 = bb_mask.view(B, 1, 1, 1, M)
        p_bb_mean = (p * bm_4).sum(dim=-1) / bm_sum
        p_bb_var = (((p - p_bb_mean.unsqueeze(-1)) ** 2) * bm_4).sum(dim=-1) / bm_sum
        p_bb_std = torch.sqrt(p_bb_var.clamp_min(1e-8))
        h_bb_mean = (matched * bm_4).sum(dim=-1) / bm_sum
        pz_bb_mean = (p_z * bm_4).sum(dim=-1) / bm_sum
        eg_bb_mean = (excl_gain * bm_4).sum(dim=-1) / bm_sum
        mp_bb_mean = (miss_pen * bm_4).sum(dim=-1) / bm_sum

        q_k = q.expand(B, K, S, P)
        shared = torch.stack(
            [
                q_k,
                torch.sqrt(q_k.clamp_min(0.0)),
                torch.log(q_k.clamp_min(0.0) + 1e-4) / 9.21034 + 1.0,
                mz_rel,
                mz_s,
                p_bb_mean,
                p_bb_std,
                h_bb_mean,
                pz_bb_mean,
                eg_bb_mean,
                mp_bb_mean,
            ],
            dim=-1,
        )
        return torch.cat([per_bb.reshape(B, K, S, P, 17 * M), shared], dim=-1)

    def _compute_phys_diff_features(
        self,
        spec_phys: torch.Tensor,   # (B, K, S, M, 15)
        spec_meta: torch.Tensor,   # (B, S, 7)
        cand_valid: torch.Tensor,  # (B, K) bool
        bb_mask: torch.Tensor,     # (B, M) float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, S, M, Fp = spec_phys.shape
        x = spec_phys
        xm, xs = slate_mean_std(x, cand_valid)
        xdiff = x - xm
        xz = (xdiff / (xs + 1e-4)).clamp(-4.0, 4.0) / 4.0
        # For phantom indices 0..9 and obs_unexpl_max (13): lower is better -> excess = x - min_other
        # For fidelity indices 10, 11, 12, 14: higher is better -> margin = x - max_other
        x_max_o = leave_one_out_max(x, cand_valid)
        x_min_o = leave_one_out_min(x, cand_valid)
        higher_better = torch.tensor(
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1],
            device=x.device,
            dtype=torch.bool,
        ).view(1, 1, 1, 1, Fp)
        x_margin = torch.where(higher_better, x - x_max_o, x_min_o - x)  # positive = beats every rival!

        feat = torch.cat([x, xdiff, xz, x_margin], dim=-1)  # (B, K, S, M, 60)
        feat = feat * bb_mask.view(B, 1, 1, M, 1)
        sm = spec_meta.unsqueeze(1).expand(B, K, S, 7)
        return torch.cat([feat.reshape(B, K, S, 60 * M), sm], dim=-1), xz

    def _compute_cross_spec_consistency(
        self,
        xz: torch.Tensor,          # (B, K, S, M, 15) slate-z scores
        spec_meta: torch.Tensor,   # (B, S, 7) -> col 1=pol, col 2=ce/100
        spec_valid: torch.Tensor,  # (B, S) bool
        bb_mask: torch.Tensor,     # (B, M) float
    ) -> torch.Tensor:
        B, K, S, M, _ = xz.shape
        bm = bb_mask.view(B, 1, 1, M)
        bm_den = bb_mask.sum(dim=1).view(B, 1, 1).clamp_min(1.0)
        # Aggregate across active backbones: cos75_z (10), s_ent_z (11), phantom_sum_z (0)
        cos_z = (xz[:, :, :, :, 10] * bm).sum(dim=-1) / bm_den  # (B, K, S)
        ent_z = (xz[:, :, :, :, 11] * bm).sum(dim=-1) / bm_den
        ph_z = (xz[:, :, :, :, 0] * bm).sum(dim=-1) / bm_den

        sv = spec_valid.unsqueeze(1).expand(B, K, S)  # (B, K, S)
        sv_f = sv.float()
        s_cnt = sv_f.sum(dim=-1).clamp_min(1.0)

        def _s_stats(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            mu = (v * sv_f).sum(dim=-1) / s_cnt
            sd = torch.sqrt((((v - mu.unsqueeze(-1)) ** 2) * sv_f).sum(dim=-1) / s_cnt + 1e-8)
            mn = torch.where(sv, v, torch.full_like(v, 1e9)).min(dim=-1).values
            mn = torch.where(sv.any(dim=-1), mn, torch.zeros_like(mn))
            return mu, mn, sd

        cos_mu, cos_mn, cos_sd = _s_stats(cos_z)
        ent_mu, ent_mn, _ = _s_stats(ent_z)
        ph_mu, _, ph_sd = _s_stats(ph_z)
        ph_mx = torch.where(sv, ph_z, torch.full_like(ph_z, -1e9)).max(dim=-1).values
        ph_mx = torch.where(sv.any(dim=-1), ph_mx, torch.zeros_like(ph_mx))

        # High-CE vs Low-CE delta
        ce = spec_meta[:, :, 2].unsqueeze(1).expand(B, K, S)  # (B, K, S)
        ce_hi_i = torch.where(sv, ce, torch.full_like(ce, -1e9)).argmax(dim=-1, keepdim=True)
        ce_lo_i = torch.where(sv, ce, torch.full_like(ce, 1e9)).argmin(dim=-1, keepdim=True)
        ce_span = (torch.gather(ce, -1, ce_hi_i) - torch.gather(ce, -1, ce_lo_i)).squeeze(-1)
        has_mce = (ce_span > 0.05).float()
        cos_ce_delta = (torch.gather(cos_z, -1, ce_hi_i) - torch.gather(cos_z, -1, ce_lo_i)).squeeze(-1) * has_mce
        ph_ce_delta = (torch.gather(ph_z, -1, ce_hi_i) - torch.gather(ph_z, -1, ce_lo_i)).squeeze(-1) * has_mce

        # Pos vs Neg polarity delta
        pol = spec_meta[:, :, 1].unsqueeze(1).expand(B, K, S)
        is_pos = sv & (pol > 0)
        is_neg = sv & (pol < 0)
        has_both_pol = (is_pos.any(dim=-1) & is_neg.any(dim=-1)).float()
        pos_cos = (cos_z * is_pos.float()).sum(dim=-1) / is_pos.float().sum(dim=-1).clamp_min(1.0)
        neg_cos = (cos_z * is_neg.float()).sum(dim=-1) / is_neg.float().sum(dim=-1).clamp_min(1.0)
        pol_cos_delta = (pos_cos - neg_cos) * has_both_pol

        return torch.stack(
            [
                cos_mu, cos_mn, cos_sd,
                ent_mu, ent_mn,
                ph_mu, ph_mx, ph_sd,
                cos_ce_delta, ph_ce_delta,
                pol_cos_delta,
                s_cnt / 4.0,
            ],
            dim=-1,
        )  # (B, K, 12)

    def _compute_pair_features(
        self,
        obs_q: torch.Tensor,       # (B, S, P)
        peak_valid: torch.Tensor,  # (B, S, P) bool
        spec_valid: torch.Tensor,  # (B, S) bool
        p_hat: torch.Tensor,       # (B, K, S, P, M)
        spec_phys: torch.Tensor,   # (B, K, S, M, 15)
        pred_cos: torch.Tensor,    # (B, K, K, M)
        tanimoto: torch.Tensor,    # (B, K, K)
        cand_valid: torch.Tensor,  # (B, K) bool
        bb_mask: torch.Tensor,     # (B, M) float
    ) -> torch.Tensor:
        B, K, S, P, M = p_hat.shape
        pv = (peak_valid & spec_valid.unsqueeze(-1)).float()  # (B, S, P)
        sq_q = torch.sqrt(obs_q.clamp_min(0.0)) * pv  # (B, S, P)
        s_den = spec_valid.float().sum(dim=1).view(B, 1, 1).clamp_min(1.0)
        sv_4 = spec_valid.float().view(B, 1, S, 1)

        # 1. Observed-weighted intensity win margin of i over j: mean_s sum_p sqrt(q)*(p_i - p_j)
        # Note: sum_p sqrt(q)*(p_i - p_j) = score_w[i] - score_w[j] (O(K) -> exact O(K^2) diff!)
        wp = (p_hat.clamp_min(0.0) * sq_q.view(B, 1, S, P, 1)).sum(dim=3)  # (B, K, S, M)
        wp_mean = (wp * sv_4).sum(dim=2) / s_den  # (B, K, M)
        peak_win_w = wp_mean.unsqueeze(2) - wp_mean.unsqueeze(1)  # (B, K, K, M)

        # 2. Observed-peak win-count margin: fraction of obs peaks where p_i > p_j + 0.002 minus reverse
        # Compute via (B, S, P, M, K) pairwise compare — tiny for K<=25, S<=4, P<=64!
        # Optimize: average over active (S, P) slots
        n_pk_tot = pv.sum(dim=(1, 2)).view(B, 1, 1, 1).clamp_min(1.0)
        # Reshape p_hat to (B, SP, M, K)
        p_flat = p_hat.clamp_min(0.0).permute(0, 2, 3, 4, 1).reshape(B, S * P, M, K)
        pv_flat = pv.reshape(B, S * P, 1, 1, 1)
        diff_ij = p_flat.unsqueeze(-1) - p_flat.unsqueeze(-2)  # (B, SP, M, K, K)
        wins = ((diff_ij > 0.002).float() - (diff_ij < -0.002).float()) * pv_flat
        peak_win_cnt = wins.sum(dim=1).permute(0, 2, 3, 1) / n_pk_tot  # (B, K, K, M)

        # 3. Shared observed-peak cosine similarity between candidate i and j
        obs_vec = (torch.sqrt(p_hat.clamp_min(0.0) + 1e-10) * (p_hat > 0).float()) * sq_q.view(B, 1, S, P, 1)
        obs_vec = obs_vec.reshape(B, K, S * P, M).permute(0, 3, 1, 2)  # (B, M, K, SP)
        obs_norm = obs_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        obs_u = obs_vec / obs_norm
        shared_obs_cos = torch.matmul(obs_u, obs_u.transpose(-2, -1)).permute(0, 2, 3, 1)  # (B, K, K, M)

        # 4. Phantom win, cos75 diff, s_ent diff (averaged over valid S)
        ph_m = (spec_phys[:, :, :, :, 0] * sv_4).sum(dim=2) / s_den  # (B, K, M)
        c75_m = (spec_phys[:, :, :, :, 10] * sv_4).sum(dim=2) / s_den
        ent_m = (spec_phys[:, :, :, :, 11] * sv_4).sum(dim=2) / s_den
        phantom_win = ph_m.unsqueeze(1) - ph_m.unsqueeze(2)  # positive when i has FEWER phantoms than j
        cos_diff = c75_m.unsqueeze(2) - c75_m.unsqueeze(1)
        ent_diff = ent_m.unsqueeze(2) - ent_m.unsqueeze(1)

        bb_pair = torch.stack(
            [pred_cos, peak_win_w, peak_win_cnt, phantom_win, cos_diff, ent_diff, shared_obs_cos],
            dim=-1,
        )  # (B, K, K, M, 7)
        bb_pair = bb_pair * bb_mask.view(B, 1, 1, M, 1)
        if self.tanimoto_only:
            bb_pair = torch.zeros_like(bb_pair)

        eye = torch.eye(K, device=p_hat.device, dtype=torch.float32).view(1, K, K, 1).expand(B, K, K, 1)
        parts = [bb_pair.reshape(B, K, K, 7 * M), eye]
        if self.use_tanimoto or self.tanimoto_only:
            # Mean tanimoto to OTHER valid candidates (permutation equivariant!)
            cv_j = cand_valid.float().view(B, 1, K)
            non_self = (1.0 - eye.squeeze(-1)) * cv_j
            tan_mean_o = (tanimoto * non_self).sum(dim=-1, keepdim=True) / non_self.sum(dim=-1, keepdim=True).clamp_min(1.0)
            tan_rel = (tanimoto - tan_mean_o) * non_self
            parts.extend([tanimoto.unsqueeze(-1), tan_rel.unsqueeze(-1)])
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        bb_drop_prob: float = 0.0,
        spec_drop_prob: float = 0.0,
        intensity_jitter: bool = False,
    ) -> torch.Tensor:
        """Return strictly permutation-equivariant candidate differential scores `Delta_s` of shape `(B, K)`."""
        obs_mz = batch["obs_mz"]          # (B, S, P)
        obs_q = batch["obs_q"]            # (B, S, P)
        peak_valid = batch["obs_valid"]   # (B, S, P) bool
        spec_meta = batch["spec_meta"]    # (B, S, 7)
        spec_valid = batch["spec_valid"]  # (B, S) bool
        cand_valid = batch["cand_valid"]  # (B, K) bool
        p_hat_all = batch["p_hat"]        # (B, K, S, P, 4)
        matched_all = batch["matched"]    # (B, K, S, P, 4) float
        err_all = batch["err_norm"]       # (B, K, S, P, 4)
        phys_all = batch["spec_phys"]     # (B, K, S, 4, 15)
        pcos_all = batch["pred_cos"]      # (B, K, K, 4)
        tanimoto = batch["tanimoto"]      # (B, K, K)

        B, K, S, P, _ = p_hat_all.shape
        bb_idx = torch.tensor(self.active_bbs, device=obs_mz.device, dtype=torch.long)
        p_hat = p_hat_all.index_select(-1, bb_idx)
        matched = matched_all.index_select(-1, bb_idx)
        err_norm = err_all.index_select(-1, bb_idx)
        spec_phys = phys_all.index_select(-2, bb_idx)
        pred_cos = pcos_all.index_select(-1, bb_idx)

        # Training-only augmentations (NEVER active during eval!)
        bb_mask = torch.ones((B, self.M), device=obs_mz.device, dtype=torch.float32)
        if self.training:
            if bb_drop_prob > 0.0 and self.M >= 2:
                # Drop at most 1 active backbone per slate with probability bb_drop_prob
                do_drop = torch.rand(B, device=obs_mz.device) < bb_drop_prob
                which = torch.randint(0, self.M, (B,), device=obs_mz.device)
                for bi in range(B):
                    if do_drop[bi]:
                        bb_mask[bi, which[bi]] = 0.0
            if spec_drop_prob > 0.0 and S >= 2:
                spec_valid = spec_valid.clone()
                n_sv = spec_valid.sum(dim=1)
                do_sdrop = (torch.rand(B, device=obs_mz.device) < spec_drop_prob) & (n_sv >= 2)
                for bi in range(B):
                    if do_sdrop[bi]:
                        valid_s = torch.nonzero(spec_valid[bi], as_tuple=False).flatten()
                        drop_j = valid_s[torch.randint(0, len(valid_s), (1,), device=obs_mz.device)]
                        spec_valid[bi, drop_j] = False
            if intensity_jitter:
                # Slate-level multiplicative power jitter on p_hat to defeat train-vs-blind sharpness shift!
                gamma = torch.empty((B, 1, 1, 1, 1), device=obs_mz.device).uniform_(0.80, 1.25)
                p_hat = torch.where(p_hat > 0, torch.pow(p_hat.clamp_min(1e-6), gamma), p_hat)

        if self.tanimoto_only:
            h_cand = self.tan_only_tok.expand(B, K, self.d) * cand_valid.unsqueeze(-1).float()
        else:
            # Stage A1: 2-Layer Differential Peak Encoder
            pk_x = self._compute_peak_features(obs_mz, obs_q, spec_meta, p_hat, matched, err_norm, cand_valid, bb_mask)
            N_ks = B * K * S
            h_pk = self.peak_in(pk_x.reshape(N_ks, P, -1))
            pv_ks = (peak_valid & spec_valid.unsqueeze(-1)).unsqueeze(1).expand(B, K, S, P).reshape(N_ks, P)
            for blk in self.peak_blocks:
                h_pk = blk(h_pk, pv_ks)

            # Multi-mode pooling over P observed peaks
            q_ks = obs_q.unsqueeze(1).expand(B, K, S, P).reshape(N_ks, P) * pv_ks.float()
            w_q = q_ks / q_ks.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            sq_ks = torch.sqrt(q_ks.clamp_min(0.0)) * pv_ks.float()
            w_sq = sq_ks / sq_ks.sum(dim=-1, keepdim=True).clamp_min(1e-6)

            att_lg = self.peak_att_gate(h_pk).squeeze(-1) + 0.5 * torch.log(q_ks + 1e-4)
            any_p = pv_ks.any(dim=1, keepdim=True)
            safe_p = pv_ks.clone()
            safe_p[:, 0] = safe_p[:, 0] | (~any_p[:, 0])
            att_lg = att_lg.masked_fill(~safe_p, -1e9)
            w_att = torch.softmax(att_lg, dim=-1) * pv_ks.float()

            pool_q = (h_pk * w_q.unsqueeze(-1)).sum(dim=1)
            pool_sq = (h_pk * w_sq.unsqueeze(-1)).sum(dim=1)
            pool_att = (h_pk * w_att.unsqueeze(-1)).sum(dim=1)
            h_pk_s = self.peak_pool_proj(torch.cat([pool_q, pool_sq, pool_att], dim=-1)).reshape(B, K, S, self.d)

            # Stage A2: Slate-Differenced Phantom & Fidelity Encoder
            phys_x, xz = self._compute_phys_diff_features(spec_phys, spec_meta, cand_valid, bb_mask)
            h_ph_s = self.phys_enc(phys_x)

            # Fuse per-spectrum peak + phantom reps
            sm_exp = spec_meta.unsqueeze(1).expand(B, K, S, 7)
            h_spec = self.spec_fuse(torch.cat([h_pk_s, h_ph_s, sm_exp], dim=-1)) * spec_valid.view(B, 1, S, 1).float()

            # Cross-Spectrum (Cross-CE & Polarity) Aggregation
            sv_k = spec_valid.unsqueeze(1).expand(B, K, S)
            sv_f = sv_k.float()
            s_den = sv_f.sum(dim=2).clamp_min(1.0).unsqueeze(-1)
            s_att = self.spec_att_gate(h_spec).squeeze(-1)
            any_s = sv_k.any(dim=2, keepdim=True)
            safe_s = sv_k.clone()
            safe_s[:, :, 0] = safe_s[:, :, 0] | (~any_s[:, :, 0])
            s_w = torch.softmax(s_att.masked_fill(~safe_s, -1e9), dim=-1) * sv_f
            hs_att = (h_spec * s_w.unsqueeze(-1)).sum(dim=2)
            hs_mean = (h_spec * sv_f.unsqueeze(-1)).sum(dim=2) / s_den
            hs_std = torch.sqrt((((h_spec - hs_mean.unsqueeze(2)) ** 2) * sv_f.unsqueeze(-1)).sum(dim=2) / s_den + 1e-8)
            hs_min = torch.where(sv_k.unsqueeze(-1), h_spec, torch.full_like(h_spec, 1e9)).min(dim=2).values
            hs_min = torch.where(any_s, hs_min, torch.zeros_like(hs_min))
            hs_max = torch.where(sv_k.unsqueeze(-1), h_spec, torch.full_like(h_spec, -1e9)).max(dim=2).values
            hs_max = torch.where(any_s, hs_max, torch.zeros_like(hs_max))

            xce_feat = self._compute_cross_spec_consistency(xz, spec_meta, spec_valid, bb_mask)
            h_cand = self.cand_enc(torch.cat([hs_att, hs_mean, hs_min, hs_max, hs_std, xce_feat], dim=-1))
            h_cand = h_cand * cand_valid.unsqueeze(-1).float()

        # Stage B: 3-Layer Pairwise-Biased Candidate Relational Slate Transformer
        pair_raw = self._compute_pair_features(obs_q, peak_valid, spec_valid, p_hat, spec_phys, pred_cos, tanimoto, cand_valid, bb_mask)
        pair_emb = self.pair_enc(pair_raw)
        for rblk in self.rel_blocks:
            h_cand = rblk(h_cand, pair_emb, cand_valid)

        # Stage C: Separate Linear Residual Output Delta_s_k
        logits = self.out_head(self.out_norm(h_cand)).squeeze(-1)  # (B, K)
        return logits.masked_fill(~cand_valid, 0.0)


def slatediff_loss(
    logits: torch.Tensor,      # (B, K)
    true_pos: torch.Tensor,    # (B,) long in [0, K-1]
    cand_valid: torch.Tensor,  # (B, K) bool
    label_smooth: float = 0.03,
    sim_pin_prob: float = 0.30,
    pair_margin: float = 1.0,
    pair_weight: float = 0.50,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tail-aware Listwise CE (with valid-only label smoothing) + RR-impact-weighted pairwise margin loss."""
    B, K = logits.shape
    dev = logits.device

    # Optional simulated wrong-R1 pinning on 30% of slates during training so tail-only (R2..K) is explicitly trained!
    eff_valid = cand_valid.clone()
    if sim_pin_prob > 0.0 and K >= 3:
        with torch.no_grad():
            do_pin = (torch.rand(B, device=dev) < sim_pin_prob) & (cand_valid.sum(dim=1) >= 3)
            sc_det = logits.detach().masked_fill(~cand_valid, -1e9)
            # Never mask the true candidate; mask the highest-scoring decoy!
            sc_det[torch.arange(B, device=dev), true_pos] = -1e9
            top_dec = sc_det.argmax(dim=1)
            for bi in range(B):
                if do_pin[bi]:
                    eff_valid[bi, top_dec[bi]] = False

    # 1. Valid-only label-smoothed Listwise Cross-Entropy
    masked_lg = logits.masked_fill(~eff_valid, -1e9)
    log_p = F.log_softmax(masked_lg, dim=-1)
    n_val = eff_valid.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    tgt = torch.zeros_like(logits)
    tgt.scatter_(1, true_pos.unsqueeze(1), 1.0 - label_smooth)
    tgt = tgt + (label_smooth / n_val) * eff_valid.float()
    # Renormalize strictly over eff_valid
    tgt = tgt * eff_valid.float()
    tgt = tgt / tgt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    l_ce = -(tgt * torch.where(eff_valid, log_p, torch.zeros_like(log_p))).sum(dim=-1).mean()

    # 2. RR-impact-weighted pairwise hard-negative margin loss
    s_true = logits.gather(1, true_pos.unsqueeze(1))  # (B, 1)
    is_neg = eff_valid.clone()
    is_neg.scatter_(1, true_pos.unsqueeze(1), False)
    with torch.no_grad():
        # Current ranks under detached logits (1-indexed)
        ord_idx = torch.argsort(-masked_lg.detach(), dim=-1)
        ranks = torch.empty_like(ord_idx)
        ranks.scatter_(1, ord_idx, torch.arange(1, K + 1, device=dev).unsqueeze(0).expand(B, K))
        rr = 1.0 / ranks.float()
        rr_true = rr.gather(1, true_pos.unsqueeze(1))
        # Emphasize rivals ranked ABOVE or near truth (high |rr_j - rr_true| or high rr_j)
        w_rr = (torch.abs(rr - rr_true) + 0.5 * rr) * is_neg.float()
        w_rr = w_rr / w_rr.sum(dim=-1, keepdim=True).clamp_min(1e-6)
    margin_loss = F.softplus(pair_margin - (s_true - logits))
    l_pair = (w_rr * margin_loss).sum(dim=-1).mean()

    return l_ce + pair_weight * l_pair, l_ce, l_pair


if __name__ == "__main__":
    torch.manual_seed(20261207)
    for name, bbs, use_tan, tan_only in [
        ("Arm1_S20Only_NoTan", (0, 1), False, False),
        ("Arm2_4BB_WithTan", (0, 1, 2, 3), True, False),
        ("Arm2_4BB_NoTan", (0, 1, 2, 3), False, False),
        ("Control_TanOnly", (0, 1, 2, 3), True, True),
    ]:
        net = S26FwdResidSlateDiff(active_bbs=bbs, use_tanimoto=use_tan, tanimoto_only=tan_only).eval()
        n_p = sum(p.numel() for p in net.parameters())
        B, K, S, P = 2, 17, 4, 48
        batch = {
            "obs_mz": torch.rand(B, S, P) * 400.0 + 50.0,
            "obs_q": torch.rand(B, S, P) * 0.2,
            "obs_valid": torch.rand(B, S, P) > 0.2,
            "spec_meta": torch.rand(B, S, 7),
            "spec_valid": torch.tensor([[True, True, True, False], [True, True, False, False]]),
            "cand_valid": torch.tensor([[True] * 14 + [False] * 3, [True] * 17]),
            "p_hat": torch.rand(B, K, S, P, 4) * 0.2,
            "matched": (torch.rand(B, K, S, P, 4) > 0.5).float(),
            "err_norm": torch.randn(B, K, S, P, 4).clamp(-1, 1),
            "spec_phys": torch.rand(B, K, S, 4, 15),
            "pred_cos": torch.rand(B, K, K, 4),
            "tanimoto": torch.rand(B, K, K),
        }
        batch["pred_cos"] = 0.5 * (batch["pred_cos"] + batch["pred_cos"].transpose(1, 2))
        batch["tanimoto"] = 0.5 * (batch["tanimoto"] + batch["tanimoto"].transpose(1, 2))
        with torch.inference_mode():
            y0 = net(batch)
            max_eq_err = 0.0
            for _ in range(10):
                perm = torch.randperm(K)
                pb = dict(batch)
                pb["cand_valid"] = batch["cand_valid"][:, perm]
                pb["p_hat"] = batch["p_hat"][:, perm]
                pb["matched"] = batch["matched"][:, perm]
                pb["err_norm"] = batch["err_norm"][:, perm]
                pb["spec_phys"] = batch["spec_phys"][:, perm]
                pb["pred_cos"] = batch["pred_cos"][:, perm][:, :, perm]
                pb["tanimoto"] = batch["tanimoto"][:, perm][:, :, perm]
                yp = net(pb)
                err = float((yp - y0[:, perm]).abs().max().item())
                max_eq_err = max(max_eq_err, err)
        assert max_eq_err < 1e-5, f"{name} permutation equivariance failed: {max_eq_err}"
        # Also verify finite backward gradients
        net.train()
        y_tr = net(batch, bb_drop_prob=0.25, spec_drop_prob=0.25, intensity_jitter=True)
        loss, lce, lpr = slatediff_loss(y_tr, torch.tensor([2, 5]), batch["cand_valid"])
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        print(f"[PASS] {name:22s}: params={n_p/1e6:.3f}M | max_perm_equiv_err={max_eq_err:.2e} | loss={loss.item():.3f} (grad finite OK)")
