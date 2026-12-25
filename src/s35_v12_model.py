#!/usr/bin/env python3
"""S35-V12-FwdFrag-Contrastive-XL: Next-Generation 20-Channel Atom-Gated Hybrid GPS
Forward-Fragmentation Generator with Differentiable Stevenson's Rule, Exact 3-mDa
Coalesced Multi-Scale Spectral Loss, and Same-Formula Hard-Regioisomer Contrastive Ranking.

100% original, MIT-licensed, Zero-NIST, fully reproducible PyTorch architecture.
Combines:
  - V10's proven physics: Differentiable Stevenson's Rule (u_ret_chg, max_chg_ret, chg_margin),
    both cleavage-interface sides (u_bnd_ret, u_bnd_lost, u_ret * u_lost, n_broken),
    16-center CE Gaussian RBF + explicit is_tims conditioning, sparse softplus(logits - 1.5)
    amplitude head, and exact 3-mDa single-linkage coalesced (0.30*cos05 + 0.35*cos10 + 0.35*JS).
  - S20's richer chemistry: 20 atom-gated ion channels (adds Cl-, -SO3, -HPO3, -H3PO4, -HCl,
    -HF, -CH3), max_atoms=128 (zero truncation on large NPs), rich 8-cat + 2-num atom features
    + bond-cost edges, stepped-CE & CE-span conditioning.
  - V12 structural upgrades: Scaled Hybrid GPS (d=512, 8 GINE + 4 Global Atom Attention,
    5 Fragment Competition Transformer blocks, ~38M params), EMA weights (decay=0.998), and
    differentiable same-formula hard-isomer contrastive loss directly on coalesced forward scores.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.s20_xphys_model import DenseGINELayer, GlobalAtomAttnBlock
from src.s20_xphys_physics import (
    N_ADDUCTS,
    N_ELEM,
    N_ION_CH,
    build_adduct_channel_tables_20,
    compute_frag_channel_gate_np_20,
    compute_frag_channel_gate_torch_20,
    get_ion_channel_offsets_20,
)


class FragCompBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + FFN across competing candidate fragments."""

    def __init__(self, d: int = 512, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.d = d
        self.nh = n_heads
        self.hd = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, K, d = x.shape
        xn = self.norm1(x)
        qkv = self.qkv(xn).view(B, K, 3, self.nh, self.hd)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        has_any = valid.any(dim=1)
        pad = (~valid)[:, None, None, :] & has_any[:, None, None, None]
        bias = torch.zeros((B, 1, 1, K), dtype=q.dtype, device=q.device).masked_fill(pad, -1e4)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=self.drop.p if self.training else 0.0)
        ctx = ctx.transpose(1, 2).contiguous().view(B, K, d) * has_any[:, None, None].to(x.dtype)
        x = x + self.drop(self.out(ctx))
        x = x + self.ffn(self.norm2(x))
        return x * valid.unsqueeze(-1).to(x.dtype)


class S35V12FwdFragXL(nn.Module):
    """Scaled Hybrid GPS + 20-Ch Atom-Gated Forward Fragmentation Generator (V12-XL)."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        cfg = dict(cfg or {})
        d = int(cfg.get("d_model", 512))
        gnn_layers = int(cfg.get("gnn_layers", 8))
        comp_layers = int(cfg.get("comp_layers", 5))
        n_heads = int(cfg.get("n_heads", 8))
        dropout = float(cfg.get("dropout", 0.10))
        self.cfg = {
            "arch": "S35V12FwdFragXL",
            "d_model": d,
            "gnn_layers": gnn_layers,
            "comp_layers": comp_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "n_ion_ch": N_ION_CH,
            "n_adducts": N_ADDUCTS,
        }
        self.d = d

        # Rich 8-cat + 2-num atom encoder & 3-cat + bond-cost edge encoder (matches s20_xphys_cache)
        self.atom_embs = nn.ModuleList([
            nn.Embedding(N_ELEM, 64),
            nn.Embedding(7, 16),
            nn.Embedding(6, 12),
            nn.Embedding(6, 16),
            nn.Embedding(6, 16),
            nn.Embedding(2, 8),
            nn.Embedding(2, 8),
            nn.Embedding(5, 12),
        ])
        self.atom_in = nn.Sequential(nn.Linear(152 + 2, d), nn.LayerNorm(d), nn.GELU())
        self.edge_embs = nn.ModuleList([
            nn.Embedding(5, 32),
            nn.Embedding(2, 8),
            nn.Embedding(2, 8),
        ])
        self.edge_in = nn.Sequential(nn.Linear(48 + 1, d), nn.LayerNorm(d), nn.GELU())

        self.gine_layers = nn.ModuleList([DenseGINELayer(d, dropout) for _ in range(gnn_layers)])
        self.gps_layers = nn.ModuleList([
            GlobalAtomAttnBlock(d, n_heads, dropout) if (i % 2 == 1) else nn.Identity()
            for i in range(gnn_layers)
        ])
        self.atom_norm = nn.LayerNorm(d)
        self.mol_proj = nn.Sequential(nn.Linear(d * 2, d), nn.LayerNorm(d), nn.GELU())

        # Instrument & multi-CE spectrum conditioning (V10 16-RBF + is_tims + stepped/span!)
        self.register_buffer("ce_centers", torch.linspace(0.0, 1.0, 16), persistent=False)
        self.adduct_emb = nn.Embedding(N_ADDUCTS, 32)
        # 32 (adduct) + 16 (ce_rbf) + 7 (ce_known, ce_span/100, is_stepped, pol, is_tims, prec/1000, log_prec)
        self.cond_mlp = nn.Sequential(
            nn.Linear(32 + 16 + 7, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.film_gamma = nn.Linear(d, d)
        self.film_beta = nn.Linear(d, d)

        # Differentiable Stevenson's Rule (charge-retention attention)
        self.chg_query = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

        # Fragment input: 7*d + frag_feat(11) + elem_feat(7) + [n_broken, max_chg_ret, chg_margin](3) = 7*d + 21
        self.frag_in = nn.Sequential(
            nn.Linear(d * 7 + 21, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.comp_blocks = nn.ModuleList([FragCompBlock(d, n_heads, dropout) for _ in range(comp_layers)])
        self.out_norm = nn.LayerNorm(d)
        self.out_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, N_ION_CH),
        )

        # Precompute adduct offset / active tables as non-persistent buffers
        offs, acts = build_adduct_channel_tables_20()
        self.register_buffer("adduct_offs", torch.from_numpy(offs), persistent=False)
        self.register_buffer("adduct_acts", torch.from_numpy(acts), persistent=False)

    def encode_graphs(
        self,
        atom_cat: torch.Tensor,
        atom_num: torch.Tensor,
        a_valid: torch.Tensor,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_cat: torch.Tensor,
        edge_cost: torch.Tensor,
        edge_valid: torch.Tensor,
        edge_drop: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ac = torch.cat([emb(atom_cat[:, :, i]) for i, emb in enumerate(self.atom_embs)], dim=-1)
        h = self.atom_in(torch.cat([ac, atom_num], dim=-1)) * a_valid.unsqueeze(-1).to(atom_num.dtype)

        if edge_src.shape[1] > 0:
            ec = torch.cat([emb(edge_cat[:, :, i]) for i, emb in enumerate(self.edge_embs)], dim=-1)
            eh = self.edge_in(torch.cat([ec, edge_cost.unsqueeze(-1)], dim=-1)) * edge_valid.unsqueeze(-1).to(h.dtype)
            ev = edge_valid
            if self.training and edge_drop > 0.0:
                keep = torch.rand(ev.shape, device=ev.device) >= edge_drop
                ev = ev & keep
        else:
            eh = torch.zeros((h.shape[0], 0, self.d), dtype=h.dtype, device=h.device)
            ev = edge_valid

        for gine, gps in zip(self.gine_layers, self.gps_layers):
            h = gine(h, edge_src, edge_dst, eh, ev, a_valid)
            if not isinstance(gps, nn.Identity):
                h = gps(h, a_valid)

        h = self.atom_norm(h) * a_valid.unsqueeze(-1).to(h.dtype)
        av_f = a_valid.unsqueeze(-1).float()
        h_mean = (h.float() * av_f).sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = h.float().masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(a_valid.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))
        g_mol = self.mol_proj(torch.cat([h_mean, h_max], dim=-1).to(h.dtype))

        N, A = a_valid.shape
        adj = torch.zeros((N, A, A), dtype=torch.float32, device=h.device)
        if edge_src.shape[1] > 0:
            b_idx = torch.arange(N, device=h.device).unsqueeze(1).expand_as(edge_src)
            adj[b_idx[edge_valid], edge_src[edge_valid], edge_dst[edge_valid]] = 1.0
        return h, g_mol, adj

    def encode_condition(
        self,
        aid: torch.Tensor,
        ce_ev: torch.Tensor,
        ce_known: torch.Tensor,
        ce_span: torch.Tensor,
        is_stepped: torch.Tensor,
        pol: torch.Tensor,
        is_tims: torch.Tensor,
        prec_mz: torch.Tensor,
    ) -> torch.Tensor:
        ce_n = (ce_ev.clamp(0.0, 100.0) / 100.0).unsqueeze(-1)
        ce_rbf = torch.exp(-0.5 * ((ce_n - self.ce_centers.unsqueeze(0)) / 0.10) ** 2) * ce_known.unsqueeze(-1)
        ae = self.adduct_emb(aid.clamp(0, N_ADDUCTS - 1))
        scal = torch.stack([
            ce_known,
            ce_span.clamp(0.0, 100.0) / 100.0,
            is_stepped,
            pol,
            is_tims,
            prec_mz.clamp(0.0, 2000.0) / 1000.0,
            torch.log1p(prec_mz.clamp_min(1.0)) / 7.0,
        ], dim=-1)
        return self.cond_mlp(torch.cat([ae, ce_rbf, scal], dim=-1))

    def predict_from_graph_tokens(
        self,
        H: torch.Tensor,
        a_valid: torch.Tensor,
        g_mol: torch.Tensor,
        adj: torch.Tensor,
        atom_elem: torch.Tensor,
        m_ret: torch.Tensor,
        frag_feat: torch.Tensor,
        frag_valid: torch.Tensor,
        cond: torch.Tensor,
        ch_active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, A_m = m_ret.shape
        A_g = H.shape[1]
        if A_m > A_g:
            m_ret = m_ret[:, :, :A_g]
        elif A_m < A_g:
            m_ret = F.pad(m_ret, (0, A_g - A_m))

        av_f = a_valid.float().unsqueeze(1)
        mr = m_ret * av_f
        ml = (av_f - mr).clamp_min(0.0)

        frag_gate, elem_feat = compute_frag_channel_gate_torch_20(mr, atom_elem, ch_active)
        frag_gate = frag_gate & frag_valid.unsqueeze(-1)

        w_ret = mr / mr.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_lost = ml / ml.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_ret = torch.bmm(w_ret.to(H.dtype), H)
        u_lost = torch.bmm(w_lost.to(H.dtype), H)

        ret_bnd_deg = mr * torch.bmm(ml, adj)
        lost_bnd_deg = ml * torch.bmm(mr, adj)
        n_broken = (ret_bnd_deg.sum(dim=-1, keepdim=True) / 4.0).clamp(0.0, 3.0)

        w_bnd_ret = ret_bnd_deg / ret_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        w_bnd_lost = lost_bnd_deg / lost_bnd_deg.sum(dim=-1, keepdim=True).clamp_min(1.0)
        u_bnd_ret = torch.bmm(w_bnd_ret.to(H.dtype), H)
        u_bnd_lost = torch.bmm(w_bnd_lost.to(H.dtype), H)

        # Differentiable Stevenson's Rule
        q_chg = self.chg_query(cond)
        chg_logit = ((H.float() * q_chg.float().unsqueeze(1)).sum(dim=-1) / math.sqrt(float(self.d))).clamp(-10.0, 10.0)
        ret_mask = mr > 0.5
        lost_mask = ml > 0.5
        ret_scores = chg_logit.unsqueeze(1).masked_fill(~ret_mask, -1e4)
        w_chg = torch.softmax(ret_scores, dim=-1) * mr
        w_chg = w_chg / w_chg.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ret_chg = torch.bmm(w_chg.to(H.dtype), H)

        has_ret = ret_mask.any(dim=-1, keepdim=True)
        has_lost = lost_mask.any(dim=-1, keepdim=True)
        max_chg_ret = torch.where(has_ret, ret_scores.max(dim=-1, keepdim=True).values, chg_logit.new_zeros((B, K, 1)))
        lost_scores = chg_logit.unsqueeze(1).masked_fill(~lost_mask, -1e4)
        max_chg_lost = torch.where(has_lost, lost_scores.max(dim=-1, keepdim=True).values, max_chg_ret)
        chg_margin = ((max_chg_ret - max_chg_lost) / 5.0).clamp(-3.0, 3.0)
        max_chg_ret_s = (max_chg_ret / 5.0).clamp(-3.0, 3.0)

        g_exp = g_mol.unsqueeze(1).expand(B, K, -1)
        f_ext = torch.cat([
            frag_feat.to(H.dtype), elem_feat.to(H.dtype),
            n_broken.to(H.dtype), max_chg_ret_s.to(H.dtype), chg_margin.to(H.dtype),
        ], dim=-1)
        fh = self.frag_in(torch.cat([
            u_ret, u_ret_chg, u_lost, u_bnd_ret, u_bnd_lost, u_ret * u_lost, g_exp, f_ext
        ], dim=-1))

        gamma = self.film_gamma(cond).unsqueeze(1)
        beta = self.film_beta(cond).unsqueeze(1)
        fh = (fh * (1.0 + 0.25 * torch.tanh(gamma)) + beta) * frag_valid.unsqueeze(-1).to(H.dtype)

        for blk in self.comp_blocks:
            fh = blk(fh, frag_valid)

        logits = self.out_head(self.out_norm(fh)).float()
        pred_sqrt = F.softplus(logits - 1.5)
        return pred_sqrt * frag_gate.float(), frag_gate


def coalesced_spectral_metrics_gpu(
    pred_sqrt: torch.Tensor,   # (B, F, 20) float32
    frag_gate: torch.Tensor,   # (B, F, 20) bool
    f_mass: torch.Tensor,      # (B, F) float64
    aid: torch.Tensor,         # (B,) long
    pol: torch.Tensor,         # (B,) float32 (-1 or +1)
    prec_mz: torch.Tensor,     # (B,) float64
    obs_mz: torch.Tensor,      # (B, P) float64
    obs_it: torch.Tensor,      # (B, P) float32
    obs_valid: torch.Tensor,   # (B, P) bool
    adduct_offs: torch.Tensor, # (N_ADDUCTS, 2, 20) float64
    merge_da: float = 0.003,
    ppm_tol: float = 15.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact differentiable 3-mDa coalesced (cos05, cos075, cos10, ent_sim, has_sig) on GPU!

    Vectorized exact 3-mDa bin coalescing over all (F, 20) slots -> identical physics to V10's
    `coalesced_spectral_loss_v10`, with zero CPU bottleneck and full differentiability for BOTH
    generative forward loss AND same-formula hard-isomer contrastive ranking loss!
    """
    B, F_len, C = pred_sqrt.shape
    S = F_len * C
    dev = pred_sqrt.device

    pol_idx = (pol > 0.0).long()
    offs = adduct_offs[aid.clamp(0, N_ADDUCTS - 1), pol_idx]  # (B, 20) float64
    ion_mz = f_mass.unsqueeze(-1) + offs.unsqueeze(1)         # (B, F, 20) float64
    in_rng = (ion_mz >= 40.0) & (ion_mz < (prec_mz[:, None, None] - 1.5)) & frag_gate

    ion_flat = ion_mz.view(B, S)
    in_flat = in_rng.view(B, S)
    pred_int = (pred_sqrt * pred_sqrt).view(B, S) * in_flat.float()

    # Exact GPU 3-mDa single-linkage coalescing via sorted m/z!
    # Push invalid slots to +1e9 so they sort to the end
    sort_key = torch.where(in_flat, ion_flat, torch.full_like(ion_flat, 1e9))
    s_mz, s_idx = torch.sort(sort_key, dim=1)
    s_valid = s_mz < 1e8
    s_int = torch.gather(pred_int, 1, s_idx) * s_valid.float()

    # Bin breaks where adjacent valid sorted m/z differ by > merge_da
    diff_mz = s_mz[:, 1:] - s_mz[:, :-1]
    breaks = torch.zeros((B, S), dtype=torch.long, device=dev)
    breaks[:, 1:] = ((diff_mz > merge_da) & s_valid[:, 1:]).long()
    bin_id = torch.cumsum(breaks, dim=1)  # (B, S), values in [0, U_max-1]
    n_bins_b = torch.where(s_valid, bin_id + 1, torch.zeros_like(bin_id)).max(dim=1).values
    U_max = int(n_bins_b.max().item())
    if U_max <= 0:
        z = torch.zeros(B, dtype=torch.float32, device=dev)
        return z, z, z, z, z

    # Scatter-add intensity & m/z mean into coalesced bins [B, U_max]
    bin_id_safe = bin_id.clamp(0, U_max - 1)
    pred_phys = torch.zeros((B, U_max), dtype=torch.float32, device=dev)
    pred_phys.scatter_add_(1, bin_id_safe, s_int)

    with torch.no_grad():
        cnt = torch.zeros((B, U_max), dtype=torch.float64, device=dev)
        cnt.scatter_add_(1, bin_id_safe, s_valid.double())
        mz_sum = torch.zeros((B, U_max), dtype=torch.float64, device=dev)
        mz_sum.scatter_add_(1, bin_id_safe, torch.where(s_valid, s_mz, torch.zeros_like(s_mz)))
        bin_valid = cnt > 0.5
        bin_mz = torch.where(bin_valid, mz_sum / cnt.clamp_min(1.0), torch.full_like(mz_sum, 100.0))

        # Match observed peaks to nearest coalesced bin within max(0.005 Da, 15 ppm)
        obs_ok = obs_valid & (obs_mz >= 40.0) & (obs_mz < (prec_mz[:, None] - 1.5)) & (obs_it > 0.0)
        q_raw = obs_it.clamp_min(0.0) * obs_ok.float()
        # Apply 0.002 base-peak filter matching V10!
        q_max = q_raw.max(dim=1, keepdim=True).values
        obs_ok = obs_ok & (q_raw >= q_max * 0.002)
        q_raw = obs_it.clamp_min(0.0) * obs_ok.float()
        q_tot = q_raw.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q_norm = q_raw / q_tot

        # Nearest bin per observed peak (using searchsorted on sorted bin_mz!)
        bin_mz_search = torch.where(bin_valid, bin_mz, torch.full_like(bin_mz, 1e9))
        idx_hi = torch.searchsorted(bin_mz_search, obs_mz)  # (B, P)
        idx_hi_c = idx_hi.clamp(0, U_max - 1)
        idx_lo_c = (idx_hi - 1).clamp(0, U_max - 1)
        d_hi = torch.where(idx_hi < U_max, (torch.gather(bin_mz_search, 1, idx_hi_c) - obs_mz).abs(), torch.full_like(obs_mz, 1e9))
        d_lo = torch.where(idx_hi > 0, (torch.gather(bin_mz_search, 1, idx_lo_c) - obs_mz).abs(), torch.full_like(obs_mz, 1e9))
        use_lo = d_lo < d_hi
        best_b = torch.where(use_lo, idx_lo_c, idx_hi_c)
        best_e = torch.where(use_lo, d_lo, d_hi)
        tol = torch.maximum(torch.full_like(obs_mz, 0.005), obs_mz * (ppm_tol * 1e-6))
        hit = obs_ok & (best_e <= tol) & torch.gather(bin_valid, 1, best_b)

        y_phys = torch.zeros((B, U_max), dtype=torch.float32, device=dev)
        y_phys.scatter_add_(1, best_b, q_norm * hit.float())
        y_cov = y_phys.sum(dim=-1)  # fraction of observed spectrum intensity explained by candidate's bins!

    bm = bin_valid.float()
    pred_phys = pred_phys * bm
    y_phys = y_phys * bm
    has_sig = (y_cov >= 0.05).float()

    p_dist = pred_phys / pred_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    # NOTE: for generative loss on true molecule, y_dist normalizes over matched bins (exact V10!).
    # For contrastive isomer scoring, we ALSO multiply by sqrt(y_cov) or keep unnormalized y_phys
    # so a decoy isomer that misses half the observed spectrum is strictly penalized!
    y_dist_cond = y_phys / y_phys.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    p_sq = torch.sqrt(p_dist + 1e-10) * bm
    y_sq_cond = torch.sqrt(y_dist_cond.clamp_min(0.0) + 1e-12) * (y_dist_cond > 0).float() * bm

    mz_s = bin_mz.float().clamp_min(40.0) / 100.0

    # cos05 (generative)
    w05 = torch.pow(mz_s, 0.25) * bm
    pw05, yw05 = p_sq * w05, y_sq_cond * w05
    cos05 = (pw05 * yw05).sum(dim=-1) / (pw05.norm(dim=-1).clamp_min(1e-6) * yw05.norm(dim=-1).clamp_min(1e-6))

    # cos10 (generative)
    w10 = torch.pow(mz_s, 0.50) * bm
    pw10, yw10 = p_sq * w10, y_sq_cond * w10
    cos10 = (pw10 * yw10).sum(dim=-1) / (pw10.norm(dim=-1).clamp_min(1e-6) * yw10.norm(dim=-1).clamp_min(1e-6))

    # Full-spectrum Stein-Scott cos075 (INCLUDING unmatched observed peaks in y norm -> exact inference score!)
    w75_b = torch.pow(mz_s, 0.375) * bm
    pw75 = p_sq * w75_b
    yw75_matched = torch.sqrt(y_phys.clamp_min(0.0) + 1e-12) * (y_phys > 0).float() * w75_b
    obs_w75_sq = torch.pow(obs_mz.float().clamp_min(40.0) / 100.0, 0.75) * q_norm * obs_ok.float()
    den_y75 = torch.sqrt(obs_w75_sq.sum(dim=-1).clamp_min(1e-8))
    cos75_full = ((pw75 * yw75_matched).sum(dim=-1) / (pw75.norm(dim=-1).clamp_min(1e-6) * den_y75)).clamp(0.0, 1.0)

    # JS entropy similarity (conditional on matched bins for generative loss, matching V10!)
    mid = 0.5 * (p_dist + y_dist_cond)
    kl_p = (p_dist * (torch.log(p_dist.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    kl_y = (y_dist_cond * (torch.log(y_dist_cond.clamp_min(1e-9)) - torch.log(mid.clamp_min(1e-9)))).sum(dim=-1)
    js_norm = (0.5 * (kl_p + kl_y) / math.log(2.0)).clamp(0.0, 1.0)
    ent_sim = 1.0 - js_norm

    return cos05, cos75_full, cos10, ent_sim, has_sig


def score_forward_v12_20ch(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    pol: int,
    adduct: str,
    frag_mass: np.ndarray,
    frag_gate: np.ndarray,
    pred_sqrt: np.ndarray,
    ppm_tol: float = 15.0,
    merge_da: float = 0.003,
    obs_min_rel: float = 0.002,
) -> tuple[float, float, float, float]:
    """Exact Cauchy-Schwarz (<= 1.0) 20-ch 3-mDa coalesced multi-metric scorer -> (cos05, cos075, cos10, ent_sim)."""
    F_len = len(frag_mass)
    if F_len == 0 or len(obs_mzs) == 0:
        return 0.0, 0.0, 0.0, 0.0
    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return 0.0, 0.0, 0.0, 0.0
    pm = obs_mzs[keep].astype(np.float64)
    pi = obs_ints[keep].astype(np.float64)
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm, pi = pm[km], pi[km]
    # Merge observed peaks within 3 mDa
    if len(pm) > 1:
        order = np.argsort(pm, kind="mergesort")
        pm, pi = pm[order], pi[order]
        if np.any(np.diff(pm) <= merge_da):
            br = np.empty(len(pm), dtype=np.int32)
            br[0] = 0
            br[1:] = (np.diff(pm) > merge_da).astype(np.int32)
            bid = np.cumsum(br, dtype=np.int32)
            U_o = int(bid[-1]) + 1
            oi = np.bincount(bid, weights=pi, minlength=U_o)
            pm = np.bincount(bid, weights=pm * pi, minlength=U_o) / np.maximum(oi, 1e-18)
            pi = oi
    tot_o = float(pi.sum())
    if tot_o <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    o_norm = pi / tot_o

    offs, _ = get_ion_channel_offsets_20(adduct, pol)
    ion_mz = frag_mass[:, None] + offs[None, :]  # (F, 20)
    in_rng = (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5) & frag_gate[:F_len, :]
    flat_valid = np.flatnonzero(in_rng.ravel())
    if len(flat_valid) == 0:
        return 0.0, 0.0, 0.0, 0.0

    mzs = ion_mz.ravel()[flat_valid]
    psq = np.maximum(pred_sqrt[:F_len, :].astype(np.float64), 0.0).ravel()[flat_valid]
    p_w = psq * psq
    nz_slot = p_w > 1e-15
    if not np.any(nz_slot):
        return 0.0, 0.0, 0.0, 0.0
    mzs = mzs[nz_slot]
    p_w = p_w[nz_slot]

    order = np.argsort(mzs, kind="mergesort")
    s_mzs = mzs[order]
    s_pw = p_w[order]
    if len(s_mzs) == 1:
        p_mz, p_int = s_mzs, s_pw
    else:
        br = np.empty(len(s_mzs), dtype=np.int32)
        br[0] = 0
        br[1:] = (np.diff(s_mzs) > merge_da).astype(np.int32)
        bid = np.cumsum(br, dtype=np.int32)
        U = int(bid[-1]) + 1
        p_int = np.bincount(bid, weights=s_pw, minlength=U)
        p_mz = np.bincount(bid, weights=s_mzs * s_pw, minlength=U) / np.maximum(p_int, 1e-18)

    tot_p = float(p_int.sum())
    if tot_p <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    p_norm = p_int / tot_p

    # Strict 1-to-1 greedy matching by smallest m/z error (exact V10 parity!)
    n_o, n_p = len(pm), len(p_mz)
    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    lo_idx = np.searchsorted(p_mz, pm - tol, side="left")
    hi_idx = np.searchsorted(p_mz, pm + tol, side="right")

    pairs_e, pairs_o, pairs_p = [], [], []
    for oi in range(n_o):
        a, b = int(lo_idx[oi]), int(hi_idx[oi])
        if a < b:
            m_o = pm[oi]
            for pi_i in range(a, b):
                pairs_e.append(abs(p_mz[pi_i] - m_o))
                pairs_o.append(oi)
                pairs_p.append(pi_i)

    used_o = np.zeros(n_o, dtype=bool)
    used_p = np.zeros(n_p, dtype=bool)
    m_o_list, m_p_list = [], []
    if pairs_e:
        for k in np.argsort(pairs_e):
            oi, pi_i = pairs_o[k], pairs_p[k]
            if not used_o[oi] and not used_p[pi_i]:
                used_o[oi] = True
                used_p[pi_i] = True
                m_o_list.append(oi)
                m_p_list.append(pi_i)

    if not m_o_list:
        return 0.0, 0.0, 0.0, 0.0

    mo = np.array(m_o_list, dtype=np.int32)
    mp_idx = np.array(m_p_list, dtype=np.int32)
    sq_prod = np.sqrt(o_norm[mo] * p_norm[mp_idx])

    c_vals = []
    pm100, pp100 = pm / 100.0, p_mz / 100.0
    for mp_pow in (0.50, 0.75, 1.00):
        hp = 0.5 * mp_pow
        wo, wp = np.power(pm100, hp), np.power(pp100, hp)
        den_o = float(np.sum((wo * wo) * o_norm))
        den_p = float(np.sum((wp * wp) * p_norm))
        num = float(np.sum(wo[mo] * wp[mp_idx] * sq_prod))
        c_vals.append(min(1.0, max(0.0, num / math.sqrt(max(den_o * den_p, 1e-18)))))

    ln2 = math.log(2.0)
    po, pp = o_norm[mo], p_norm[mp_idx]
    mid = 0.5 * (po + pp)
    js_m = float(np.sum(
        -2.0 * mid * np.log(np.maximum(mid, 1e-15))
        + po * np.log(np.maximum(po, 1e-15))
        + pp * np.log(np.maximum(pp, 1e-15))
    ))
    js2 = js_m + (float(o_norm[~used_o].sum()) + float(p_norm[~used_p].sum())) * ln2
    ent_sim = max(0.0, min(1.0, 1.0 - js2 / math.log(4.0)))
    return c_vals[0], c_vals[1], c_vals[2], ent_sim
