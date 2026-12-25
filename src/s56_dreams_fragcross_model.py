#!/usr/bin/env python3
"""S56-DreaMS-FragCross: Dual-Stream Frozen-DreaMS Peak × Depth-3 Cleavage Fragment
Exact-Mass Physics-Biased Bidirectional Cross-Encoder + Permutation-Invariant Multi-Spectrum Scorer.

100% Zero-NIST (official Zenodo 10997887 DreaMS SSL + s20/s36 exact cleavage physics).
Implements ALL Gemini + cdx(max) Section 2 co-design specs:
  - Decoupled from S55 FIRST (uses frozen official DreaMS L=61 per-peak tokens -> independent error structure!)
  - Strictly slate-order-invariant `s_indep(cand, multi_spec)` (NO slate-dependent Δs_iso overfit!)
  - Exact-mass broadcast Peak(P<=60) × Frag(F<=256) physics bias across 8 polarity/adduct ion channels
    (including explicit single-bond complementary fragment stream + Depth-3 MAGMa subgraphs)
  - Explicit learnable Unexplained-Major-Peak Residual + Missing-Labile-Fragment Negative Evidence
    + O(L^2) Complementary-Ion-Pair detector (`mz_i + mz_j ≈ M + adduct`)
  - Anti-MW-300-450 drift: log(F)-normalized coverage counts + zero-init (MW, polarity) head calibration
  - Permutation-invariant CE/polarity-conditioned attention over M<=4 spectra per molecule!
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.s20_xphys_model import DenseGINELayer, GlobalAtomAttnBlock
from src.s20_xphys_physics import N_ADDUCTS, N_ELEM

PROTON = 1.007276466812
H_MASS = 1.00782503223
NA_ION = 22.989218
H2O = 18.010564684
CO = 27.994914620
CO2 = 43.989829240
NH3 = 17.026549101
CH3 = 15.023475096
HCOOH = 46.005479304

# 8 exact ion-offset channels for Positive and Negative modes (added to neutral fragment mass)
# Pos: [+H, 0H(rad), -H, +2H, +H-H2O, +H-CO, +H-NH3, +Na]
POS_OFFSETS_8 = [
    PROTON,
    PROTON - H_MASS,
    PROTON - 2 * H_MASS,
    PROTON + H_MASS,
    PROTON - H2O,
    PROTON - CO,
    PROTON - NH3,
    NA_ION,
]
# Neg: [-H, -2H, 0H(rad), -H-H2O, -H-CO2, -H-CO, -H-CH3, -H-HCOOH]
NEG_OFFSETS_8 = [
    -PROTON,
    -PROTON - H_MASS,
    -PROTON + H_MASS,
    -PROTON - H2O,
    -PROTON - CO2,
    -PROTON - CO,
    -PROTON - CH3,
    -PROTON - HCOOH,
]
N_CROSS_CH = 8


def compute_peak_frag_exact_matches(
    peak_mz: torch.Tensor,    # (B, P) fp32 (0 for pad)
    peak_it: torch.Tensor,    # (B, P) fp32 normalized [0, 1]
    peak_val: torch.Tensor,   # (B, P) bool
    prec_mz: torch.Tensor,    # (B,) fp32
    is_neg: torch.Tensor,     # (B,) bool
    is_na: torch.Tensor,      # (B,) bool
    frag_mz: torch.Tensor,    # (B, F) fp32
    frag_dep: torch.Tensor,   # (B, F) fp32 (0..3)
    frag_cost: torch.Tensor,  # (B, F) fp32
    frag_val: torch.Tensor,   # (B, F) bool
    mol_mass: torch.Tensor,   # (B,) fp32 neutral exact mass
    pos_offs: torch.Tensor,   # (8,) fp32
    neg_offs: torch.Tensor,   # (8,) fp32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-vectorized exact-mass Peak(P) × Frag(F) alignment + explicit unexplained/missing/complementary physics.

    Returns:
      match_bias : (B, P, F, 4) fp32 [any_ch_match, best_ppm_closeness, is_primary_ch, is_depth1_match]
      pk_phys    : (B, P, 8) fp32 per-peak explanation summary (incl. unexplained flag & complementary pair!)
      fr_phys    : (B, F, 6) fp32 per-fragment observation summary (incl. missing-peak negative evidence!)
      glob_phys  : (B, 14) fp32 log(F)-normalized global physics match & unexplained/missing/complementary stats
    """
    with torch.amp.autocast("cuda", enabled=False):
        B, P = peak_mz.shape
        F_n = frag_mz.shape[1]
        dev = peak_mz.device

        # Choose polarity-specific 8 ion offsets per item: (B, 8)
        offs = torch.where(is_neg.unsqueeze(1), neg_offs.unsqueeze(0), pos_offs.unsqueeze(0))
        ch_active = torch.ones((B, N_CROSS_CH), device=dev, dtype=torch.bool)
        # Channel 7 in pos mode is +Na (only active when Na adduct)
        ch_active[:, 7] = torch.where(is_neg, torch.ones(B, device=dev, dtype=torch.bool), is_na)

        # Theoretical ion masses: (B, F, 8)
        theo_mz = frag_mz.unsqueeze(-1) + offs.unsqueeze(1)
        # Broadcast diff: (B, P, F, 8) — at B=128, P=60, F=192 -> ~11M floats = 44 MB fp32 (blazingly fast!)
        # Compute per-channel match & keep best channel via streaming loop over 8 channels to keep peak mem < 15 MB!
        tol = torch.maximum(torch.full_like(peak_mz, 0.004), peak_mz * 18e-6)  # (B, P)
        valid_pf = peak_val.unsqueeze(2) & frag_val.unsqueeze(1)               # (B, P, F)

        best_close = torch.zeros((B, P, F_n), device=dev, dtype=torch.float32)
        any_match = torch.zeros((B, P, F_n), device=dev, dtype=torch.bool)
        prim_match = torch.zeros((B, P, F_n), device=dev, dtype=torch.bool)
        # Track primary channels (0..3 = H-shifts) vs NL channels (4..7)
        for ch in range(N_CROSS_CH):
            act_b = ch_active[:, ch].view(B, 1, 1)
            d = (peak_mz.unsqueeze(2) - theo_mz[:, :, ch].unsqueeze(1)).abs()  # (B, P, F)
            m_ch = (d <= tol.unsqueeze(2)) & valid_pf & act_b
            close_ch = torch.exp(-0.5 * (d / (tol.unsqueeze(2) * 0.5).clamp_min(1e-4)) ** 2) * m_ch.float()
            best_close = torch.maximum(best_close, close_ch)
            any_match = any_match | m_ch
            if ch <= 3:
                prim_match = prim_match | m_ch

        is_d1 = (frag_dep <= 1.5).unsqueeze(1) & any_match
        match_bias = torch.stack([
            any_match.float(),
            best_close,
            prim_match.float(),
            is_d1.float(),
        ], dim=-1)  # (B, P, F, 4)

        # --- Per-peak explanation summary (incl. EXPLICIT unexplained-major-peak residual!) ---
        n_m_pk = any_match.float().sum(dim=-1)                        # (B, P)
        max_close_pk = best_close.amax(dim=-1)                        # (B, P)
        has_m_pk = (n_m_pk > 0.5) & peak_val                          # (B, P)
        has_prim_pk = prim_match.any(dim=-1) & peak_val               # (B, P)
        # Best (lowest) cleavage cost & depth among fragments explaining this peak
        cost_masked = torch.where(any_match, frag_cost.unsqueeze(1), torch.full_like(best_close, 10.0))
        dep_masked = torch.where(any_match, frag_dep.unsqueeze(1), torch.full_like(best_close, 4.0))
        min_cost_pk = torch.where(has_m_pk, cost_masked.amin(dim=-1), torch.full_like(peak_mz, 10.0))
        min_dep_pk = torch.where(has_m_pk, dep_masked.amin(dim=-1), torch.full_like(peak_mz, 4.0))

        # O(P^2) Complementary-ion-pair detector: mz_i + mz_j ≈ mol_mass + 2*PROTON (pos) or mol_mass - 2*PROTON (neg)
        comp_target = torch.where(is_neg, mol_mass - 2.0 * PROTON, mol_mass + 2.0 * PROTON)  # (B,)
        pair_sum = peak_mz.unsqueeze(2) + peak_mz.unsqueeze(1)  # (B, P, P)
        pair_val = peak_val.unsqueeze(2) & peak_val.unsqueeze(1)
        eye = torch.eye(P, device=dev, dtype=torch.bool).unsqueeze(0)
        pair_val = pair_val & (~eye)
        comp_tol = torch.maximum(torch.full_like(mol_mass, 0.008), mol_mass * 20e-6).view(B, 1, 1)
        comp_hit = ((pair_sum - comp_target.view(B, 1, 1)).abs() <= comp_tol) & pair_val
        has_comp_pk = comp_hit.any(dim=-1).float() * peak_val.float()

        sqrt_it = torch.sqrt(peak_it.clamp_min(0.0)) * peak_val.float()
        it_sum = sqrt_it.sum(dim=1).clamp_min(1e-6)
        unexp_pk = (~has_m_pk) & peak_val & (peak_mz < prec_mz.unsqueeze(1) - 1.5)
        unexp_weight_pk = sqrt_it * unexp_pk.float()

        log_f = torch.log1p(frag_val.float().sum(dim=1, keepdim=True).clamp_min(1.0))  # Anti-MW drift!
        pk_phys = torch.stack([
            has_m_pk.float(),
            has_prim_pk.float(),
            max_close_pk,
            torch.log1p(n_m_pk) / log_f,      # log(F)-normalized hit multiplicity
            (1.0 - min_cost_pk.clamp(0.0, 5.0) / 5.0) * has_m_pk.float(),
            (1.0 - min_dep_pk.clamp(0.0, 3.0) / 3.0) * has_m_pk.float(),
            unexp_weight_pk / it_sum.unsqueeze(1),  # explicit unexplained major peak fraction!
            has_comp_pk,
        ], dim=-1)  # (B, P, 8)

        # --- Per-fragment observation summary (incl. EXPLICIT missing-labile-peak negative evidence!) ---
        n_m_fr = any_match.float().sum(dim=1)                  # (B, F)
        has_m_fr = (n_m_fr > 0.5) & frag_val                   # (B, F)
        max_close_fr = best_close.amax(dim=1)                  # (B, F)
        # Max observed peak intensity explained by this fragment
        it_exp = (any_match.float() * sqrt_it.unsqueeze(2)).amax(dim=1)
        # Missing-peak negative evidence: labile (depth 1 or low cost) fragment with NO matching peak!
        is_labile = ((frag_dep <= 1.5) | (frag_cost <= 1.5)) & frag_val & (frag_mz >= 45.0) & (frag_mz <= prec_mz.unsqueeze(1) - 14.0)
        missing_labile = (is_labile & (~has_m_fr)).float()
        fr_phys = torch.stack([
            has_m_fr.float(),
            max_close_fr,
            it_exp,
            torch.log1p(n_m_fr) / 4.0,
            is_labile.float(),
            missing_labile,
        ], dim=-1)  # (B, F, 6)

        # --- Global log(F)-normalized physics alignment summary (14-d) ---
        exp_it_frac = (sqrt_it * has_m_pk.float()).sum(dim=1) / it_sum
        prim_it_frac = (sqrt_it * has_prim_pk.float()).sum(dim=1) / it_sum
        unexp_it_frac = unexp_weight_pk.sum(dim=1) / it_sum
        # High-intensity unexplained peak count (>= 10% base peak!)
        major_unexp = ((peak_it >= 0.10) & unexp_pk).float().sum(dim=1) / 5.0
        # Weighted ppm closeness over matched peaks
        w_close = (sqrt_it * max_close_pk).sum(dim=1) / it_sum
        # Weighted average cleavage cost & depth of explained peaks
        w_cost = (sqrt_it * min_cost_pk * has_m_pk.float()).sum(dim=1) / (sqrt_it * has_m_pk.float()).sum(dim=1).clamp_min(1e-6)
        w_dep = (sqrt_it * min_dep_pk * has_m_pk.float()).sum(dim=1) / (sqrt_it * has_m_pk.float()).sum(dim=1).clamp_min(1e-6)
        # Fraction of labile fragments observed vs missing
        n_lab = is_labile.float().sum(dim=1).clamp_min(1.0)
        lab_obs_frac = (is_labile & has_m_fr).float().sum(dim=1) / n_lab
        lab_miss_frac = missing_labile.sum(dim=1) / n_lab
        # Complementary ion pair intensity & count (matched to candidate!)
        comp_it_frac = (sqrt_it * has_comp_pk * has_m_pk.float()).sum(dim=1) / it_sum
        comp_cnt = (has_comp_pk * has_m_pk.float()).sum(dim=1) / 6.0
        # Anti-MW-drift density control features
        log_f_s = log_f.squeeze(1) / 6.0
        frag_obs_rate = has_m_fr.float().sum(dim=1) / frag_val.float().sum(dim=1).clamp_min(1.0)
        # Neutral mass error check (prec_mz vs mol_mass)
        exp_prec_err = (prec_mz - mol_mass).abs() / 100.0

        glob_phys = torch.stack([
            exp_it_frac, prim_it_frac, unexp_it_frac, major_unexp,
            w_close, w_cost / 5.0, w_dep / 3.0,
            lab_obs_frac, lab_miss_frac,
            comp_it_frac, comp_cnt,
            log_f_s, frag_obs_rate, exp_prec_err,
        ], dim=-1)  # (B, 14)

        return match_bias, pk_phys, fr_phys, glob_phys


class PhysicsBiasedCrossAttnBlock(nn.Module):
    """Bidirectional Peak <-> Fragment Cross-Attention with exact-mass physics attention bias."""

    def __init__(self, d: int, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.scale = self.hd ** -0.5

        # Peak -> Fragment
        self.n_p1 = nn.LayerNorm(d)
        self.n_f1 = nn.LayerNorm(d)
        self.pq = nn.Linear(d, d)
        self.fk = nn.Linear(d, d)
        self.fv = nn.Linear(d, d)
        self.po = nn.Linear(d, d)
        self.bias_p2f = nn.Linear(4, n_heads, bias=False)
        self.n_p2 = nn.LayerNorm(d)
        self.p_ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout))

        # Fragment -> Peak (captures missing-peak negative evidence!)
        self.n_f2 = nn.LayerNorm(d)
        self.n_p3 = nn.LayerNorm(d)
        self.fq = nn.Linear(d, d)
        self.pk = nn.Linear(d, d)
        self.pv = nn.Linear(d, d)
        self.fo = nn.Linear(d, d)
        self.bias_f2p = nn.Linear(4, n_heads, bias=False)
        self.n_f3 = nn.LayerNorm(d)
        self.f_ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def _xattn(self, q_in, k_in, v_in, q_proj, k_proj, v_proj, o_proj, bias_h, kv_valid):
        B, Lq, _ = q_in.shape
        Lk = k_in.shape[1]
        q = q_proj(q_in).view(B, Lq, self.n_heads, self.hd).transpose(1, 2)
        k = k_proj(k_in).view(B, Lk, self.n_heads, self.hd).transpose(1, 2)
        v = v_proj(v_in).view(B, Lk, self.n_heads, self.hd).transpose(1, 2)
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale + bias_h.float()
        has_kv = kv_valid.any(dim=1, keepdim=True)
        mask = (~kv_valid) & has_kv
        logits = logits.masked_fill(mask[:, None, None, :], -1e4)
        attn = F.softmax(logits, dim=-1) * kv_valid[:, None, None, :].float()
        attn = self.drop(attn)
        out = torch.matmul(attn, v.float()).transpose(1, 2).reshape(B, Lq, self.d).to(q_in.dtype)
        return o_proj(out)

    def forward(
        self,
        hp: torch.Tensor,          # (B, P, d)
        hf: torch.Tensor,          # (B, F, d)
        pk_val: torch.Tensor,      # (B, P) bool
        fr_val: torch.Tensor,      # (B, F) bool
        match_bias: torch.Tensor,  # (B, P, F, 4)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b_p2f = self.bias_p2f(match_bias.to(hp.dtype)).permute(0, 3, 1, 2)  # (B, H, P, F)
        hp = hp + self.drop(self._xattn(self.n_p1(hp), self.n_f1(hf), self.n_f1(hf), self.pq, self.fk, self.fv, self.po, b_p2f, fr_val))
        hp = hp + self.p_ff(self.n_p2(hp))
        hp = hp * pk_val.unsqueeze(-1).to(hp.dtype)

        b_f2p = self.bias_f2p(match_bias.to(hf.dtype)).permute(0, 3, 2, 1)  # (B, H, F, P)
        hf = hf + self.drop(self._xattn(self.n_f2(hf), self.n_p3(hp), self.n_p3(hp), self.fq, self.pk, self.pv, self.fo, b_f2p, pk_val))
        hf = hf + self.f_ff(self.n_f3(hf))
        hf = hf * fr_val.unsqueeze(-1).to(hf.dtype)
        return hp, hf


class S56DreaMSFragCrossModel(nn.Module):
    """Dual-Stream Frozen-DreaMS Peak × Depth-3 Cleavage Fragment Bidirectional Physics Cross-Encoder."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        d = int(cfg.get("d_model", 256))
        gnn_layers = int(cfg.get("gnn_layers", 6))
        cross_layers = int(cfg.get("cross_layers", 3))
        n_heads = int(cfg.get("n_heads", 8))
        drop = float(cfg.get("dropout", 0.12))
        self.cfg = {
            "arch": "S56DreaMSFragCrossModel",
            "d_model": d,
            "gnn_layers": gnn_layers,
            "cross_layers": cross_layers,
            "n_heads": n_heads,
            "dropout": drop,
        }
        self.d = d

        self.register_buffer("pos_offs", torch.tensor(POS_OFFSETS_8, dtype=torch.float32), persistent=False)
        self.register_buffer("neg_offs", torch.tensor(NEG_OFFSETS_8, dtype=torch.float32), persistent=False)

        # --- Candidate Graph Encoder (compact Hybrid GPS over s20_xphys_cache schema!) ---
        self.atom_embs = nn.ModuleList([
            nn.Embedding(N_ELEM, 32), nn.Embedding(7, 8), nn.Embedding(6, 8),
            nn.Embedding(6, 8), nn.Embedding(6, 8), nn.Embedding(2, 4),
            nn.Embedding(2, 4), nn.Embedding(5, 8),
        ])
        self.atom_in = nn.Sequential(nn.Linear(80 + 2, d), nn.LayerNorm(d), nn.GELU())
        self.edge_embs = nn.ModuleList([nn.Embedding(5, 16), nn.Embedding(2, 4), nn.Embedding(2, 4)])
        self.edge_in = nn.Sequential(nn.Linear(24 + 1, d), nn.LayerNorm(d), nn.GELU())
        self.gine_layers = nn.ModuleList([DenseGINELayer(d, drop) for _ in range(gnn_layers)])
        self.gps_layers = nn.ModuleList([
            GlobalAtomAttnBlock(d, n_heads, drop) if (i % 2 == 1) else nn.Identity()
            for i in range(gnn_layers)
        ])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        # Fragment token builder: [ret_mean(d), ret_max(d), lost_mean(d), mol_g(d), frag_scalar(6)] -> d
        self.frag_proj = nn.Sequential(
            nn.Linear(d * 4 + 6, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
        )

        # --- Query Spectrum Stream (shared ONCE per spectrum across all K candidates!) ---
        self.adduct_emb = nn.Embedding(N_ADDUCTS, 16)
        self.spec_cond = nn.Sequential(
            nn.Linear(15 + 16, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        # Project DreaMS per-peak 1024-d contextual embedding + raw peak physics [mz/1000, sqrt_it, log_it, nl/1000, md_mz, md_nl]
        self.dreams_pk_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.raw_pk_proj = nn.Sequential(
            nn.Linear(6, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        self.dreams_prec_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # Physics-feature fusion into peak & fragment streams before cross-attention
        self.pk_phys_proj = nn.Linear(8, d)
        self.fr_phys_proj = nn.Linear(6, d)

        # 3 Bidirectional Exact-Mass Physics-Biased Cross-Attention Layers
        self.cross_blocks = nn.ModuleList([PhysicsBiasedCrossAttnBlock(d, n_heads, drop) for _ in range(cross_layers)])

        # Peak-explanation auxiliary head (trained with w <= 0.08 per cdx 2e)
        self.pk_exp_head = nn.Linear(d, 1)

        # Per-spectrum candidate representation + permutation-invariant CE-conditioned multi-spectrum attention
        # Pooled features: [pk_it_pool(d), pk_unexp_pool(d), fr_obs_pool(d), fr_miss_pool(d), prec_mol_prod(d), glob_phys(14)]
        self.pair_proj = nn.Sequential(
            nn.Linear(d * 5 + 14, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        # Spectrum attention weight gate (permutation-invariant over M<=4 spectra per molecule!)
        self.spec_attn_gate = nn.Sequential(
            nn.Linear(d * 2, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        # Final scalar score head + zero-init anti-MW-drift (MW, polarity, log_F) calibration residual
        self.score_head = nn.Sequential(
            nn.Linear(d * 2 + 14, d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d // 2, 1),
        )
        self.mw_pol_cal = nn.Linear(4, 1)
        nn.init.zeros_(self.mw_pol_cal.weight)
        nn.init.zeros_(self.mw_pol_cal.bias)

    def encode_candidates(
        self,
        atom_cat: torch.Tensor,   # (C, A, 8) long
        atom_num: torch.Tensor,   # (C, A, 2) float
        atom_val: torch.Tensor,   # (C, A) bool
        edge_src: torch.Tensor,   # (C, E) long
        edge_dst: torch.Tensor,   # (C, E) long
        edge_cat: torch.Tensor,   # (C, E, 3) long
        edge_cost: torch.Tensor,  # (C, E) float
        edge_val: torch.Tensor,   # (C, E) bool
        frag_ret: torch.Tensor,   # (C, F, A) float/bool (retained atom mask)
        frag_mz: torch.Tensor,    # (C, F) float
        frag_dep: torch.Tensor,   # (C, F) float
        frag_cost: torch.Tensor,  # (C, F) float
        frag_val: torch.Tensor,   # (C, F) bool
        mol_mass: torch.Tensor,   # (C,) float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode C unique candidates ONCE -> (mol_emb [C, d], frag_emb [C, F, d])."""
        a_parts = [emb(atom_cat[..., i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.atom_embs)]
        h = self.atom_in(torch.cat(a_parts + [atom_num.float()], dim=-1)) * atom_val.unsqueeze(-1).float()
        e_parts = [emb(edge_cat[..., i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.edge_embs)]
        e = self.edge_in(torch.cat(e_parts + [edge_cost.float().unsqueeze(-1)], dim=-1)) * edge_val.unsqueeze(-1).float()

        for gine, gps in zip(self.gine_layers, self.gps_layers):
            h = gine(h, edge_src, edge_dst, e, edge_val, atom_val)
            if not isinstance(gps, nn.Identity):
                h = gps(h, atom_val)
        h = self.atom_norm(h) * atom_val.unsqueeze(-1).float()

        av_f = atom_val.unsqueeze(-1).float()
        h_mean = h.sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = h.masked_fill(~atom_val.unsqueeze(-1), -1e4).amax(dim=1)
        mol_g = self.mol_proj(torch.cat([h_mean, h_max], dim=-1))  # (C, d)

        # Subgraph-pooled fragment tokens (C, F, d)
        ret = frag_ret.float() * atom_val.unsqueeze(1).float()  # (C, F, A)
        ret_cnt = ret.sum(dim=-1, keepdim=True).clamp_min(1.0)
        ret_mean = torch.bmm(ret, h.float()) / ret_cnt          # (C, F, d)
        # Approximate ret_max via smooth logsumexp or masked max (avoiding C*F*A*d memory!)
        lost = (atom_val.unsqueeze(1).float() - ret).clamp_min(0.0)
        lost_cnt = lost.sum(dim=-1, keepdim=True).clamp_min(1.0)
        lost_mean = torch.bmm(lost, h.float()) / lost_cnt
        # Retained-vs-lost difference (rich cleavage-site representation without huge 4D tensor!)
        ret_diff = ret_mean - lost_mean

        mol_exp = mol_g.unsqueeze(1).expand(-1, frag_mz.shape[1], -1)
        mass_r = (frag_mz / mol_mass.unsqueeze(1).clamp_min(50.0)).clamp(0.0, 1.5)
        n_at_tot = atom_val.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        ret_frac = ret.sum(dim=-1) / n_at_tot
        f_sc = torch.stack([
            frag_mz / 1000.0,
            mass_r,
            frag_dep / 3.0,
            frag_cost.clamp(0.0, 6.0) / 6.0,
            (frag_dep <= 1.5).float(),
            ret_frac,
        ], dim=-1)
        hf = self.frag_proj(torch.cat([ret_mean, lost_mean, ret_diff, mol_exp, f_sc], dim=-1))
        hf = hf * frag_val.unsqueeze(-1).to(hf.dtype)
        return mol_g, hf

    def encode_query_peaks(
        self,
        dreams_embs: torch.Tensor,  # (S, 61, 1024) frozen DreaMS per-token embeddings
        peak_mz: torch.Tensor,      # (S, 60) fp32
        peak_it: torch.Tensor,      # (S, 60) fp32
        peak_val: torch.Tensor,     # (S, 60) bool
        prec_mz: torch.Tensor,      # (S,) fp32
        meta15: torch.Tensor,       # (S, 15) fp32
        adduct_id: torch.Tensor,    # (S,) long
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode S query spectra ONCE -> (hp_base [S, 60, d], h_prec [S, d], s_cond [S, d])."""
        aid = adduct_id.long().clamp(0, N_ADDUCTS - 1)
        s_cond = self.spec_cond(torch.cat([meta15.float(), self.adduct_emb(aid)], dim=-1))
        h_prec = self.dreams_prec_proj(dreams_embs[:, 0, :].float()) + s_cond

        nl = (prec_mz.unsqueeze(1) - peak_mz).clamp_min(0.0)
        md_mz = peak_mz - torch.round(peak_mz)
        md_nl = nl - torch.round(nl)
        raw_f = torch.stack([
            peak_mz / 1000.0,
            torch.sqrt(peak_it.clamp_min(0.0)),
            torch.log1p(100.0 * peak_it.clamp_min(0.0)) / math.log(101.0),
            nl / 1000.0,
            md_mz,
            md_nl,
        ], dim=-1)
        hp = self.dreams_pk_proj(dreams_embs[:, 1:, :].float()) + self.raw_pk_proj(raw_f) + s_cond.unsqueeze(1)
        hp = hp * peak_val.unsqueeze(-1).to(hp.dtype)
        return hp, h_prec, s_cond

    def score_pairs(
        self,
        hp_base: torch.Tensor,      # (N, P, d) expanded per (spec, cand) pair
        h_prec: torch.Tensor,       # (N, d)
        s_cond: torch.Tensor,       # (N, d)
        peak_mz: torch.Tensor,      # (N, P)
        peak_it: torch.Tensor,      # (N, P)
        peak_val: torch.Tensor,     # (N, P) bool
        prec_mz: torch.Tensor,      # (N,)
        is_neg: torch.Tensor,       # (N,) bool
        is_na: torch.Tensor,        # (N,) bool
        mol_g: torch.Tensor,        # (N, d)
        hf_base: torch.Tensor,      # (N, F, d)
        frag_mz: torch.Tensor,      # (N, F)
        frag_dep: torch.Tensor,     # (N, F)
        frag_cost: torch.Tensor,    # (N, F)
        frag_val: torch.Tensor,     # (N, F) bool
        mol_mass: torch.Tensor,     # (N,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score N (spectrum, candidate) pairs -> (pair_emb [N, d], glob_phys [N, 14], pk_exp_logits [N, P], pk_matched_tgt [N, P])."""
        match_bias, pk_phys, fr_phys, glob_phys = compute_peak_frag_exact_matches(
            peak_mz, peak_it, peak_val, prec_mz, is_neg, is_na,
            frag_mz, frag_dep, frag_cost, frag_val, mol_mass,
            self.pos_offs, self.neg_offs,
        )
        hp = (hp_base + self.pk_phys_proj(pk_phys.to(hp_base.dtype))) * peak_val.unsqueeze(-1).to(hp_base.dtype)
        hf = (hf_base + self.fr_phys_proj(fr_phys.to(hf_base.dtype))) * frag_val.unsqueeze(-1).to(hf_base.dtype)

        for blk in self.cross_blocks:
            hp, hf = blk(hp, hf, peak_val, frag_val, match_bias)

        pk_exp_logits = self.pk_exp_head(hp).squeeze(-1)  # (N, P)

        # Intensity-weighted explained peak pool & unexplained peak pool
        sqrt_it = torch.sqrt(peak_it.clamp_min(0.0)) * peak_val.float()
        has_m_pk = pk_phys[:, :, 0]
        w_exp = sqrt_it * has_m_pk
        w_unx = sqrt_it * (1.0 - has_m_pk)
        pk_exp_pool = (hp.float() * w_exp.unsqueeze(-1)).sum(dim=1) / w_exp.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pk_unx_pool = (hp.float() * w_unx.unsqueeze(-1)).sum(dim=1) / w_unx.sum(dim=1, keepdim=True).clamp_min(1e-6)

        # Observed fragment pool & missing-labile-fragment pool
        w_f_obs = fr_phys[:, :, 0] * fr_phys[:, :, 2].clamp_min(0.05) * frag_val.float()
        w_f_mis = fr_phys[:, :, 5] * frag_val.float()
        fr_obs_pool = (hf.float() * w_f_obs.unsqueeze(-1)).sum(dim=1) / w_f_obs.sum(dim=1, keepdim=True).clamp_min(1e-6)
        fr_mis_pool = (hf.float() * w_f_mis.unsqueeze(-1)).sum(dim=1) / w_f_mis.sum(dim=1, keepdim=True).clamp_min(1e-6)

        prec_mol = h_prec.float() * mol_g.float()
        pair_emb = self.pair_proj(torch.cat([pk_exp_pool, pk_unx_pool, fr_obs_pool, fr_mis_pool, prec_mol, glob_phys], dim=-1))
        return pair_emb, glob_phys, pk_exp_logits, has_m_pk

    def aggregate_multi_spec_and_score(
        self,
        pair_emb: torch.Tensor,     # (Q, M, d)
        s_cond: torch.Tensor,       # (Q, M, d)
        glob_phys: torch.Tensor,    # (Q, M, 14)
        spec_valid: torch.Tensor,   # (Q, M) bool
        mol_mass: torch.Tensor,     # (Q,)
        has_pos: torch.Tensor,      # (Q,) float
        has_neg: torch.Tensor,      # (Q,) float
        log_f: torch.Tensor,        # (Q,) float
    ) -> torch.Tensor:
        """Permutation-invariant attention over M<=4 spectra per (query, candidate) -> strictly order-invariant scalar!"""
        attn_logits = self.spec_attn_gate(torch.cat([pair_emb, s_cond], dim=-1)).squeeze(-1)  # (Q, M)
        attn_logits = attn_logits.masked_fill(~spec_valid, -1e4)
        w = F.softmax(attn_logits.float(), dim=-1) * spec_valid.float()
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        p_attn = (pair_emb.float() * w.unsqueeze(-1)).sum(dim=1)
        p_max = pair_emb.float().masked_fill(~spec_valid.unsqueeze(-1), -1e4).amax(dim=1)
        g_attn = (glob_phys.float() * w.unsqueeze(-1)).sum(dim=1)

        raw_score = self.score_head(torch.cat([p_attn, p_max, g_attn], dim=-1)).squeeze(-1)
        cal_feat = torch.stack([mol_mass / 1000.0, has_pos, has_neg, log_f / 6.0], dim=-1)
        return raw_score + self.mw_pol_cal(cal_feat).squeeze(-1)
