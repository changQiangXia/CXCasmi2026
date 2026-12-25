#!/usr/bin/env python3
"""S31-NativeSlateRerank-256: Strictly Permutation-Equivariant, Non-Frozen,
Spectrum-Conditioned Peak-Attribution & Leave-One-Out Diagnostic Contrast Reranker.

Anti-S26 Guarantees:
  1. Trained strictly FROM SCRATCH (NON-FROZEN) on pure-real non-`enveda-180` spectra.
  2. ZERO candidate-candidate Tanimoto, pred-cos, or structure-only centrality inputs.
  3. Unmatched peaks are strictly gated to zero (`match_gate == 0`, `bias=False`) and
     spectrum-independent `cand_phys` dims (`n_atoms`, `n_frags`) are DROPPED so a
     shuffled spectrum has zero structural shortcut channel.
  4. Exact fp64 K-axis reductions (LOO-mean, value-only LOO-max, fp64 softmax & value
     aggregation in Set Transformer) guarantee strict fp32 permutation equivariance
     `max |f(pi(X)) - pi(f(X))| < 1e-6` (empirically ~0.0).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.s20_xphys_model import (
    AllPolarity20ChForwardHead,
    HybridGPSGraphEncoder,
    MultiSpecFloat64PeakEncoder,
    compute_xphys_maps_gpu_20,
)
from src.s20_xphys_physics import N_ADDUCTS, N_ION_CH, build_adduct_channel_tables_20


def _fp64_loo_mean_max(
    A_fp64: torch.Tensor,    # (B, K, P, d) float64
    cand_valid: torch.Tensor, # (B, K) bool
    exact_sorted: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact permutation-equivariant Leave-One-Out mean & max over candidate axis K in fp64.

    Value-only top-2 max (`where(A == top1, top2, top1)`) has ZERO argmax-index dependence
    and is exact for both unique and tied maxima. When `exact_sorted=True` (eval mode),
    the K-axis sum sorts values first so addition is bitwise order-invariant at any scale.
    """
    B, K, P, d = A_fp64.shape
    cv_f = cand_valid.to(torch.float64)[:, :, None, None]  # (B, K, 1, 1)
    A_z = A_fp64 * cv_f
    n_valid = cv_f.sum(dim=1, keepdim=True)                # (B, 1, 1, 1)
    has_peer = (n_valid > 1.5).to(torch.float64) * cv_f

    # Exact LOO mean
    if exact_sorted:
        s_all = torch.sort(A_z, dim=1).values.sum(dim=1, keepdim=True)
    else:
        s_all = A_z.sum(dim=1, keepdim=True)
    loo_mean = (s_all - A_z) / (n_valid - 1.0).clamp_min(1.0)
    delta_mean = (A_z - loo_mean) * has_peer

    # Exact value-only LOO max (zero index dependence!)
    if K >= 2:
        A_masked = A_fp64.masked_fill(~cand_valid[:, :, None, None], -1e30)
        top2_vals = torch.topk(A_masked, k=2, dim=1, largest=True, sorted=True).values  # (B, 2, P, d)
        top1_v = top2_vals[:, 0:1]
        top2_v = top2_vals[:, 1:2]
        loo_max = torch.where(A_masked == top1_v, top2_v, top1_v)
        delta_max = (A_z - loo_max) * has_peer
    else:
        delta_max = torch.zeros_like(A_z)

    return delta_mean, delta_max


class EquivariantSetBlockFP64(nn.Module):
    """Pre-LN Permutation-Equivariant Set Self-Attention with fp64 K-axis reductions."""

    def __init__(self, d: int = 256, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.nh = n_heads
        self.hd = d // n_heads
        self.scale = 1.0 / math.sqrt(self.hd)

        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out_proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, cand_valid: torch.Tensor) -> torch.Tensor:
        """x: (B, K, d) fp32/fp64, cand_valid: (B, K) bool -> (B, K, d)."""
        B, K, d = x.shape
        orig_dtype = x.dtype
        if not self.training:
            # Execute tiny K<=25 block in exact fp64 so cuBLAS SGEMM row-tiling causes 0 ULP drift!
            x64 = x.to(torch.float64)
            cv64 = cand_valid.unsqueeze(-1).to(torch.float64)
            h = F.layer_norm(x64, (d,), self.norm1.weight.double(), self.norm1.bias.double(), self.norm1.eps)
            qkv = F.linear(h, self.qkv.weight.double(), self.qkv.bias.double()).view(B, K, 3, self.nh, self.hd)
            q = qkv[:, :, 0].permute(0, 2, 1, 3)
            k = qkv[:, :, 1].permute(0, 2, 1, 3)
            v = qkv[:, :, 2].permute(0, 2, 1, 3)
            att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            has_any = cand_valid.any(dim=1)
            pad_k = (~cand_valid)[:, None, None, :] & has_any[:, None, None, None]
            att = att.masked_fill(pad_k, -1e30)
            att_max = att.max(dim=-1, keepdim=True).values
            exp_a = torch.exp(att - att_max) * cand_valid[:, None, None, :].to(torch.float64)
            denom = torch.sort(exp_a, dim=-1).values.sum(dim=-1, keepdim=True).clamp_min(1e-30)
            w = exp_a / denom
            wv = w.unsqueeze(-1) * v.unsqueeze(2)
            ctx = torch.sort(wv, dim=3).values.sum(dim=3).transpose(1, 2).contiguous().view(B, K, d)
            ctx = ctx * has_any[:, None, None].to(torch.float64)
            out1 = F.linear(ctx, self.out_proj.weight.double(), self.out_proj.bias.double())
            x64 = (x64 + out1) * cv64
            h2 = F.layer_norm(x64, (d,), self.norm2.weight.double(), self.norm2.bias.double(), self.norm2.eps)
            ff = F.linear(h2, self.ffn[0].weight.double(), self.ffn[0].bias.double())
            ff = F.gelu(ff)
            ff = F.linear(ff, self.ffn[3].weight.double(), self.ffn[3].bias.double())
            x64 = (x64 + ff) * cv64
            return x64.to(orig_dtype)

        cv_mask = cand_valid.unsqueeze(-1).to(orig_dtype)
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, K, 3, self.nh, self.hd)
        q = qkv[:, :, 0].permute(0, 2, 1, 3).to(torch.float64)
        k = qkv[:, :, 1].permute(0, 2, 1, 3).to(torch.float64)
        v = qkv[:, :, 2].permute(0, 2, 1, 3).to(torch.float64)

        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        has_any = cand_valid.any(dim=1)
        pad_k = (~cand_valid)[:, None, None, :] & has_any[:, None, None, None]
        att = att.masked_fill(pad_k, -1e30)
        w = torch.softmax(att, dim=-1) * cand_valid[:, None, None, :].to(torch.float64)
        if self.drop.p > 0.0:
            w = F.dropout(w, p=self.drop.p, training=True)
        ctx = torch.matmul(w, v).to(orig_dtype)
        ctx = ctx.transpose(1, 2).contiguous().view(B, K, d)
        ctx = ctx * has_any[:, None, None].to(orig_dtype)

        x = (x + self.drop(self.out_proj(ctx))) * cv_mask
        x = (x + self.ffn(self.norm2(x))) * cv_mask
        return x


class DiagnosticContrastSlateHead(nn.Module):
    """Spectrum-conditioned Peak->Atom attribution + fp64 LOO Diagnostic Contrast + Equivariant Set Transformer."""

    def __init__(self, d: int = 256, n_heads: int = 8, n_set_layers: int = 2, dropout: float = 0.10):
        super().__init__()
        self.d = d
        self.pair_proj = nn.Linear(8, 1, bias=False)
        nn.init.zeros_(self.pair_proj.weight)

        # Strictly zero-preserving on unmatched peaks (`match_gate == 0`, `peak_phys == 0`)
        self.attr_fuse = nn.Linear(2 * d, d, bias=False)
        self.attr_norm = nn.LayerNorm(d)
        self.peak_proj = nn.Linear(6, d, bias=False)

        self.p_pool = nn.Linear(3 * d, 1)
        # Only 6 spectrum-conditioned cand_phys channels (n_atoms & n_frags DROPPED!)
        self.cand_proj = nn.Sequential(
            nn.Linear(2 * d + 6, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.indep_head = nn.Linear(d, 1)
        self.set_blocks = nn.ModuleList([
            EquivariantSetBlockFP64(d=d, n_heads=n_heads, dropout=dropout) for _ in range(n_set_layers)
        ])
        self.set_norm = nn.LayerNorm(d)
        self.set_head = nn.Linear(d, 1)
        self.set_gate = nn.Parameter(torch.tensor(0.25))

        offs, acts = build_adduct_channel_tables_20()
        self.register_buffer("adduct_offs", torch.tensor(offs, dtype=torch.float64), persistent=False)
        self.register_buffer("adduct_acts", torch.tensor(acts, dtype=torch.bool), persistent=False)

    def forward(
        self,
        h_pk: torch.Tensor,         # (B, P, d)
        pk_mz: torch.Tensor,        # (B, P) float64
        pk_it: torch.Tensor,        # (B, P) float32/float64
        pk_prec: torch.Tensor,      # (B, P) float64
        pk_aid: torch.Tensor,       # (B, P) long
        pk_pol: torch.Tensor,       # (B, P) long
        pk_valid: torch.Tensor,     # (B, P) bool
        h_atom: torch.Tensor,       # (B, K, A, d)
        atom_elem: torch.Tensor,    # (B, K, A) long
        a_valid: torch.Tensor,      # (B, K, A) bool
        m_ret: torch.Tensor,        # (B, K, F, A) float32
        f_mass: torch.Tensor,       # (B, K, F) float64
        f_cost: torch.Tensor,       # (B, K, F) float32
        f_depth: torch.Tensor,      # (B, K, F) long
        f_valid: torch.Tensor,      # (B, K, F) bool
        cand_valid: torch.Tensor,   # (B, K) bool
        chunk_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (logits_set (B, K), logits_indep (B, K)) in `h_pk.dtype`."""
        B, K, A, d = h_atom.shape
        P = h_pk.shape[1]
        F_len = m_ret.shape[2]
        N = B * K
        work_dtype = h_pk.dtype

        pk_mz_e = pk_mz.unsqueeze(1).expand(B, K, P).reshape(N, P)
        pk_it_e = pk_it.unsqueeze(1).expand(B, K, P).reshape(N, P)
        pk_pr_e = pk_prec.unsqueeze(1).expand(B, K, P).reshape(N, P)
        pk_aid_e = pk_aid.unsqueeze(1).expand(B, K, P).reshape(N, P)
        pk_pol_e = pk_pol.unsqueeze(1).expand(B, K, P).reshape(N, P)
        pk_val_e = pk_valid.unsqueeze(1).expand(B, K, P).reshape(N, P)

        ha_flat = h_atom.reshape(N, A, d)
        ae_flat = atom_elem.reshape(N, A)
        av_flat = a_valid.reshape(N, A)
        mr_flat = m_ret.reshape(N, F_len, A).float()
        fm_flat = f_mass.reshape(N, F_len)
        fc_flat = f_cost.reshape(N, F_len).float()
        fd_flat = f_depth.reshape(N, F_len)
        fv_flat = f_valid.reshape(N, F_len)

        pair_f, peak_phys, cand_phys = compute_xphys_maps_gpu_20(
            pk_mz_e, pk_it_e.float(), pk_pr_e, pk_aid_e, pk_pol_e, pk_val_e,
            mr_flat, fm_flat, fc_flat, fd_flat, fv_flat, ae_flat, av_flat,
            self.adduct_offs, self.adduct_acts, chunk_size=chunk_size,
        )
        pair_f = pair_f.to(work_dtype)
        peak_phys = peak_phys.to(work_dtype)
        cand_phys_6 = cand_phys[:, :6].to(work_dtype)  # Drop spectrum-independent n_atoms & n_frags!

        # 1. Per-peak matched atom attribution gated strictly by physical match strength
        att_a = self.pair_proj(pair_f).squeeze(-1)  # (N, P, A)
        has_atom = av_flat.any(dim=1)               # (N,)
        pad_a = (~av_flat)[:, None, :] & has_atom[:, None, None]
        att_a = att_a.masked_fill(pad_a, -1e9 if work_dtype == torch.float64 else -1e4)
        alpha = torch.softmax(att_a, dim=-1) * av_flat[:, None, :].to(work_dtype)
        v_atom = torch.bmm(alpha, ha_flat)          # (N, P, d)

        h_pk_e = h_pk.unsqueeze(1).expand(B, K, P, d).reshape(N, P, d)
        # match_gate = max(mx_dir, mx_re, mx_nl) in [0, 1] -> strictly 0 on unmatched peaks!
        match_gate = peak_phys[:, :, [0, 3, 4]].amax(dim=-1, keepdim=True)
        fused = self.attr_norm(self.attr_fuse(torch.cat([v_atom, v_atom * h_pk_e], dim=-1)))
        A_cp = (match_gate * fused + self.peak_proj(peak_phys)) * pk_val_e.unsqueeze(-1).to(work_dtype)
        A_bk = A_cp.view(B, K, P, d)

        # 2. Exact fp64 Leave-One-Out Diagnostic Peak Contrast
        A_fp64 = A_bk.to(torch.float64)
        delta_mean_64, delta_max_64 = _fp64_loo_mean_max(A_fp64, cand_valid, exact_sorted=(not self.training))

        # 3. Intensity-weighted deterministic peak pooling (fp64 reduction over P)
        if not self.training:
            pool_in64 = torch.cat([delta_mean_64, delta_max_64, A_fp64], dim=-1)
            p_logits = F.linear(pool_in64, self.p_pool.weight.double(), self.p_pool.bias.double()).squeeze(-1)
        else:
            pool_in = torch.cat([delta_mean_64.to(work_dtype), delta_max_64.to(work_dtype), A_bk], dim=-1)
            p_logits = self.p_pool(pool_in).squeeze(-1).to(torch.float64)  # (B, K, P)
        has_pk = pk_valid.any(dim=1)                                       # (B,)
        pad_p = (~pk_valid)[:, None, :] & has_pk[:, None, None]
        p_logits = p_logits.masked_fill(pad_p, -1e30)
        w_p = torch.softmax(p_logits, dim=-1) * pk_valid[:, None, :].to(torch.float64)
        it_tilde = torch.sqrt(pk_it.clamp_min(0.0).to(torch.float64)) * pk_valid.to(torch.float64)
        w_eff = w_p * it_tilde[:, None, :]                                 # (B, K, P)
        w_sum = w_eff.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        diag_cat_64 = torch.cat([delta_mean_64, delta_max_64], dim=-1)     # (B, K, P, 2d)
        h_diag_64 = (w_eff.unsqueeze(-1) * diag_cat_64).sum(dim=2) / w_sum
        h_diag_64 = h_diag_64 * (cand_valid & has_pk[:, None]).unsqueeze(-1).to(torch.float64)

        if not self.training:
            # Execute tiny K<=25 candidate projection + Set Transformer + heads in fp64 -> 0.000e+00 equivariance!
            cp_in = torch.cat([h_diag_64, cand_phys_6.view(B, K, 6).to(torch.float64)], dim=-1)
            hc64 = F.linear(cp_in, self.cand_proj[0].weight.double(), self.cand_proj[0].bias.double())
            hc64 = F.layer_norm(hc64, (d,), self.cand_proj[1].weight.double(), self.cand_proj[1].bias.double(), self.cand_proj[1].eps)
            hc64 = F.gelu(hc64) * cand_valid.unsqueeze(-1).to(torch.float64)
            li64 = F.linear(hc64, self.indep_head.weight.double(), self.indep_head.bias.double()).squeeze(-1)
            sh64 = hc64
            for blk in self.set_blocks:
                sh64 = blk(sh64, cand_valid)
            sh64 = F.layer_norm(sh64, (d,), self.set_norm.weight.double(), self.set_norm.bias.double(), self.set_norm.eps) * cand_valid.unsqueeze(-1).to(torch.float64)
            ld64 = F.linear(sh64, self.set_head.weight.double(), self.set_head.bias.double()).squeeze(-1)
            ls64 = li64 + self.set_gate.double() * ld64
            logits_set = ls64.to(work_dtype)
            logits_indep = li64.to(work_dtype)
        else:
            h_diag = h_diag_64.to(work_dtype)
            h_c = self.cand_proj(torch.cat([h_diag, cand_phys_6.view(B, K, 6)], dim=-1))
            h_c = h_c * cand_valid.unsqueeze(-1).to(work_dtype)
            logits_indep = self.indep_head(h_c).squeeze(-1)
            s_h = h_c
            for blk in self.set_blocks:
                s_h = blk(s_h, cand_valid)
            s_h = self.set_norm(s_h) * cand_valid.unsqueeze(-1).to(work_dtype)
            logits_delta = self.set_head(s_h).squeeze(-1)
            logits_set = logits_indep + self.set_gate.to(work_dtype) * logits_delta
        logits_set = logits_set.masked_fill(~cand_valid, -1e9 if work_dtype == torch.float64 else -1e4)
        logits_indep = logits_indep.masked_fill(~cand_valid, -1e9 if work_dtype == torch.float64 else -1e4)
        return logits_set, logits_indep


class S31NativeSlateRerank(nn.Module):
    """Unified S31-NativeSlateRerank-256 (~8.9M params, strict fp32 permutation equivariance)."""

    def __init__(self, d: int = 256, n_heads: int = 8, dropout: float = 0.10, use_aux_fwd: bool = True):
        super().__init__()
        self.cfg = {"d": d, "n_heads": n_heads, "dropout": dropout, "use_aux_fwd": use_aux_fwd}
        self.graph_enc = HybridGPSGraphEncoder(d=d, n_layers=6, n_heads=n_heads, dropout=dropout)
        self.peak_enc = MultiSpecFloat64PeakEncoder(d=d, n_layers=4, n_heads=n_heads, dropout=dropout)
        self.fwd_head = AllPolarity20ChForwardHead(d=d, n_heads=n_heads, n_layers=3, dropout=dropout) if use_aux_fwd else None
        self.slate_head = DiagnosticContrastSlateHead(d=d, n_heads=n_heads, n_set_layers=2, dropout=dropout)

        n_params = sum(p.numel() for p in self.parameters())
        assert 6_500_000 <= n_params <= 12_500_000, f"S31 param count {n_params:,} outside expected budget!"

    def forward(
        self,
        sbatch: dict[str, torch.Tensor],
        gbatch_bk: dict[str, torch.Tensor],
        cand_valid: torch.Tensor,
        return_aux_tensors: bool = False,
        chunk_size: int = 32,
    ) -> dict[str, torch.Tensor]:
        """End-to-end slate forward pass.

        gbatch_bk keys have shape (B, K, ...); sbatch keys have shape (B, P, ...).
        """
        # Anti-shortcut tensor audit: forbid any Tanimoto / centrality / pred_cos key!
        forbidden = {"tanimoto", "tan", "centrality", "pred_cos", "base_logit", "fpnet_score", "d2_score"}
        for d_in in (sbatch, gbatch_bk):
            bad = set(k.lower() for k in d_in.keys()) & forbidden
            assert not bad, f"ANTI-S26 VIOLATION: forbidden input keys {bad} reached S31 forward!"

        B, K = cand_valid.shape
        N = B * K
        A = gbatch_bk["atom_cat"].shape[2]
        E = gbatch_bk["edge_src"].shape[2]
        F_len = gbatch_bk["m_ret"].shape[2]

        # Encode candidate graphs (flatten N = B * K)
        h_atom_n, g_mol_n, adj_n = self.graph_enc(
            gbatch_bk["atom_cat"].reshape(N, A, 8),
            gbatch_bk["atom_num"].reshape(N, A, 2),
            gbatch_bk["a_valid"].reshape(N, A),
            gbatch_bk["edge_src"].reshape(N, E),
            gbatch_bk["edge_dst"].reshape(N, E),
            gbatch_bk["edge_cat"].reshape(N, E, 3),
            gbatch_bk["edge_cost"].reshape(N, E),
            gbatch_bk["edge_valid"].reshape(N, E),
        )
        # Encode query multi-spectra (GRL strictly disabled: grl_lam=0.0)
        h_pk, _, _, _ = self.peak_enc(
            sbatch["pk_feat"],
            sbatch["pk_meta"],
            sbatch["pk_mz"],
            sbatch["pk_aid"],
            sbatch["pk_spec_id"],
            sbatch["pk_valid"],
            grl_lam=0.0,
        )

        logits_set, logits_indep = self.slate_head(
            h_pk,
            sbatch["pk_mz"],
            sbatch["pk_it"],
            sbatch["pk_prec"],
            sbatch["pk_aid"],
            sbatch["pk_pol"],
            sbatch["pk_valid"],
            h_atom_n.view(B, K, A, -1),
            gbatch_bk["atom_cat"][:, :, :, 0].long(),
            gbatch_bk["a_valid"],
            gbatch_bk["m_ret"],
            gbatch_bk["f_mass"],
            gbatch_bk["f_cost"],
            gbatch_bk["f_depth"],
            gbatch_bk["f_valid"],
            cand_valid,
            chunk_size=chunk_size,
        )
        out: dict[str, torch.Tensor] = {
            "logits": logits_set,
            "logits_indep": logits_indep,
        }
        if return_aux_tensors:
            out["h_atom_bk"] = h_atom_n.view(B, K, A, -1)
            out["g_mol_bk"] = g_mol_n.view(B, K, -1)
            out["adj_bk"] = adj_n.view(B, K, A, A)
        return out

    def forward_aux_on_truth(
        self,
        h_atom_tr: torch.Tensor,    # (B, A, d)
        a_valid_tr: torch.Tensor,   # (B, A) bool
        g_mol_tr: torch.Tensor,     # (B, d)
        adj_tr: torch.Tensor,       # (B, A, A)
        atom_elem_tr: torch.Tensor, # (B, A) long
        m_ret_tr: torch.Tensor,     # (B, F, A)
        frag_feat_tr: torch.Tensor, # (B, F, 8)
        f_valid_tr: torch.Tensor,   # (B, F) bool
        aid: torch.Tensor,          # (B,) long
        ce_mean: torch.Tensor,      # (B,)
        ce_span: torch.Tensor,      # (B,)
        is_stepped: torch.Tensor,   # (B,)
        pol: torch.Tensor,          # (B,)
        prec_mz: torch.Tensor,      # (B,)
        ch_act: torch.Tensor,       # (B, 20) bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.fwd_head is not None
        cond = self.fwd_head.encode_condition(aid, ce_mean.float(), ce_span.float(), is_stepped.float(), pol.float(), prec_mz.float())
        return self.fwd_head(
            h_atom_tr, a_valid_tr, g_mol_tr, adj_tr, atom_elem_tr,
            m_ret_tr, frag_feat_tr, f_valid_tr, cond, ch_act,
        )


def s31_ranking_loss(
    logits: torch.Tensor,        # (B, K) fp32
    logits_indep: torch.Tensor,  # (B, K) fp32
    truth_idx: torch.Tensor,     # (B,) long
    cand_valid: torch.Tensor,    # (B, K) bool
    label_smooth: float = 0.03,
    margin: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact 0.5*ListNet + 0.5*RR-Weighted LambdaRank (+ 0.15 indep regularizer)."""
    B, K = logits.shape
    dev = logits.device
    neg_inf = torch.tensor(-1e4, device=dev, dtype=logits.dtype)

    def _listnet_and_lambda(sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc_m = sc.masked_fill(~cand_valid, neg_inf)
        log_p = F.log_softmax(sc_m, dim=-1)
        valid_f = cand_valid.float()
        n_v = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        one_hot = F.one_hot(truth_idx, num_classes=K).float()
        if label_smooth > 0.0:
            tgt = (1.0 - label_smooth) * one_hot + label_smooth * (valid_f / n_v)
        else:
            tgt = one_hot
        l_list = -(tgt * log_p * valid_f).sum(dim=-1).mean()

        # RR-weighted pairwise LambdaRank using detached current ranks
        with torch.no_grad():
            order = torch.argsort(-sc_m, dim=-1)
            ranks = torch.empty_like(order)
            ar = torch.arange(1, K + 1, device=dev).unsqueeze(0).expand(B, K)
            ranks.scatter_(1, order, ar)
            rr = 1.0 / ranks.float()
            rr_pos = rr.gather(1, truth_idx.unsqueeze(1))  # (B, 1)
            w_pair = (rr_pos - rr).abs() + 0.5 * rr_pos    # (B, K)
            is_neg = cand_valid & (one_hot < 0.5)
            w_pair = w_pair * is_neg.float()
            w_pair = w_pair / w_pair.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        s_pos = sc.gather(1, truth_idx.unsqueeze(1))       # (B, 1)
        pair_l = F.softplus(margin - (s_pos - sc))         # (B, K)
        l_lam = (w_pair * pair_l).sum(dim=-1).mean()
        return l_list, l_lam

    l_list, l_lam = _listnet_and_lambda(logits)
    l_list_i, l_lam_i = _listnet_and_lambda(logits_indep)
    loss = 0.5 * l_list + 0.5 * l_lam + 0.15 * (0.5 * l_list_i + 0.5 * l_lam_i)
    return loss, {
        "l_list": float(l_list.detach()),
        "l_lam": float(l_lam.detach()),
        "l_indep": float((0.5 * l_list_i + 0.5 * l_lam_i).detach()),
    }


def forward_aux_spectral_loss(
    pred_logits: torch.Tensor,   # (B, F, 20)
    gate: torch.Tensor,          # (B, F, 20) bool
    target_prob: torch.Tensor,   # (B, F, 20) non-negative target peak intensities matched to (F, 20)
    f_mass: torch.Tensor,        # (B, F) float64
    has_target: torch.Tensor,    # (B,) bool
) -> torch.Tensor:
    """Differentiable Stein-Scott (mz^0.75) cosine + Jensen-Shannon Entropy aux loss on real spectra."""
    if not bool(has_target.any()):
        return pred_logits.new_zeros(())
    B, F_len, C = pred_logits.shape
    mask = gate.view(B, F_len * C)
    lg = pred_logits.view(B, F_len * C).masked_fill(~mask, -1e4)
    p = torch.softmax(lg, dim=-1) * mask.float()
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    q = target_prob.view(B, F_len * C) * mask.float()
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    mz_w = (f_mass.clamp_min(40.0).float() ** 0.75).unsqueeze(-1).expand(B, F_len, C).reshape(B, F_len * C)
    wp = mz_w * torch.sqrt(p.clamp_min(1e-10))
    wq = mz_w * torch.sqrt(q.clamp_min(1e-10))
    cos75 = (wp * wq).sum(dim=-1) / (
        torch.sqrt((wp * wp).sum(dim=-1).clamp_min(1e-10)) * torch.sqrt((wq * wq).sum(dim=-1).clamp_min(1e-10))
    )

    m = 0.5 * (p + q)
    # Spectral entropy similarity = 1 - JS_div / ln(2)
    kl_pm = (p * (torch.log(p.clamp_min(1e-10)) - torch.log(m.clamp_min(1e-10)))).sum(dim=-1)
    kl_qm = (q * (torch.log(q.clamp_min(1e-10)) - torch.log(m.clamp_min(1e-10)))).sum(dim=-1)
    s_ent = (1.0 - 0.5 * (kl_pm + kl_qm) / math.log(2.0)).clamp(0.0, 1.0)

    per_item = 1.0 - 0.55 * cos75 - 0.45 * s_ent
    wt = has_target.float()
    return (per_item * wt).sum() / wt.sum().clamp_min(1.0)
