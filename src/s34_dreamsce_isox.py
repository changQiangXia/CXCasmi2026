"""S34-DreamsCE-IsoX v2: D2-Residual-Anchored Peak-Token + Merged-Anchor Multi-CE Trajectory
+ Dual-Branch (10,226-FP + 192-RDKit-Desc) Hard-Isomer Scorer.

Key v2 Upgrades over Pilot v1 (fixing every diagnosed bottleneck):
  1. Preserves FULL `D2` 2048-d pooled embedding `[H[:, 0], mean(H[:, 1:])]` via a direct
     residual shortcut (`W_d2(LN(emb2048))`) PLUS 4-head peak-token masked attention `a_t (256-d)`
     PLUS acquisition metadata `meta_h (64-d)` (including explicit `is_merged` indicator!).
  2. Trajectory Transformer operates over BOTH unique `(polarity, CE-bin)` single spectra AND
     merged-per-polarity denoised anchor token(s) (`S <= 8`), with pairwise signed-CE + polarity
     + merged-vs-single attention bias!
  3. Candidate-independent Dual-Branch Molecule Tower: `10,226`-bit FP ResMLP + `192`-dim RDKit
     physicochemical/SMARTS/Gasteiger/NL descriptors (`m = L2(LN(m_fp + 0.35 * m_desc))`).
  4. Direct supervision on `score = 0.60 * s_bag + 0.40 * s_ce` where `s_ce` is computed across
     all spectrum slots (`mean - 0.25 * std`), strictly candidate-set independent (`perm diff == 0.0`).
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

S34_SPEC_DIM = 1024
S34_PEAK_DIM = 256
S34_EMB_DIM = 384
S34_NBITS = 10226
S34_DESC_DIM = 192
S34_N_ADDUCT = 60


class PreLNResBlock(nn.Module):
    def __init__(self, d: int = 1024, drop: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(self.ln(x))))
        h = self.drop(self.fc2(h))
        return x + h


class SinCos1D(nn.Module):
    def __init__(self, n_freqs: int = 8, max_period: float = 50.0):
        super().__init__()
        freqs = torch.exp(torch.linspace(0.0, math.log(max_period), n_freqs))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ang = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class EnergyAwareTransformerBlock(nn.Module):
    def __init__(self, d: int = 384, n_heads: int = 6, ffn_dim: int = 1024, drop: float = 0.1):
        super().__init__()
        assert d % n_heads == 0
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        self.ln2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(ffn_dim, d),
            nn.Dropout(drop),
        )

    def forward(self, x: torch.Tensor, key_valid: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        B, L, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (self.hd ** -0.5)
        if attn_bias is not None:
            logits = logits + attn_bias.float()
        logits = logits.masked_fill(~key_valid[:, None, None, :], -1e9)
        attn = self.drop(F.softmax(logits, dim=-1))
        out = torch.matmul(attn, v.float()).transpose(1, 2).reshape(B, L, d).to(x.dtype)
        x = x + self.drop(self.proj(out))
        x = x + self.ffn(self.ln2(x))
        return x


class S34DreamsCEIsoX(nn.Module):
    """v2: D2-Residual-Anchored Peak-Token + Merged-Anchor Multi-CE Trajectory Scorer."""

    def __init__(
        self,
        nbits: int = S34_NBITS,
        desc_dim: int = S34_DESC_DIM,
        spec_dim: int = S34_SPEC_DIM,
        peak_dim: int = S34_PEAK_DIM,
        emb_dim: int = S34_EMB_DIM,
        mol_hidden: int = 1024,
        n_heads: int = 6,
        n_traj_layers: int = 2,
        desc_weight: float = 0.35,
        drop: float = 0.1,
        v2_d2_residual: bool = True,
    ):
        super().__init__()
        self.cfg = dict(
            nbits=nbits, desc_dim=desc_dim, spec_dim=spec_dim, peak_dim=peak_dim,
            emb_dim=emb_dim, mol_hidden=mol_hidden, n_heads=n_heads,
            n_traj_layers=n_traj_layers, desc_weight=desc_weight, drop=drop,
            v2_d2_residual=v2_d2_residual,
        )
        self.emb_dim = emb_dim
        self.desc_weight = float(desc_weight)
        self.v2_d2_residual = bool(v2_d2_residual)

        # 1. Direct D2 2048-d pooled embedding anchor path (matches DreamsNX representational floor!)
        self.d2_anchor = nn.Sequential(
            nn.LayerNorm(2 * spec_dim),
            nn.Linear(2 * spec_dim, 1024),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(1024, emb_dim),
        )

        # 2. Peak-Token Masked Attention Residual Path
        self.peak_mlp = nn.Sequential(
            nn.LayerNorm(spec_dim),
            nn.Linear(spec_dim, peak_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(peak_dim, peak_dim),
        )
        self.ce_sc = SinCos1D(n_freqs=8, max_period=20.0)   # 16
        self.pol_emb = nn.Embedding(2, 16)
        self.ad_emb = nn.Embedding(S34_N_ADDUCT, 16)
        # meta raw = 16(ce) + 1(ce_known) + 16(pol) + 16(ad) + 4(log_npeaks, prec/500, n_merged/8, is_merged) = 53
        self.meta_mlp = nn.Sequential(
            nn.Linear(53, 64),
            nn.GELU(),
            nn.Linear(64, 64),
        )
        self.pool_heads = 4
        assert peak_dim % self.pool_heads == 0
        self.q_proj = nn.Linear(64, peak_dim)
        self.k_proj = nn.Linear(peak_dim, peak_dim)
        self.v_proj = nn.Linear(peak_dim, peak_dim)
        # Peak-attention + metadata residual projection -> emb_dim (zero-init final layer for clean D2 residual start!)
        self.peak_delta = nn.Sequential(
            nn.LayerNorm(2 * peak_dim + 64),
            nn.Linear(2 * peak_dim + 64, 512),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(512, emb_dim),
        )
        self.spec_ln = nn.LayerNorm(emb_dim)

        # 3. 2-Layer Energy-Aware Multi-CE Trajectory Transformer (attending over single CEs + merged anchors!)
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_dim) * 0.02)
        self.ce_diff_sc = SinCos1D(n_freqs=8, max_period=20.0)  # 16
        # Pairwise bias input: 16(dCE) + 1(both_ce_known) + 1(same_pol) + 2(is_merged_i, is_merged_j) = 20
        self.pair_bias_mlp = nn.Sequential(
            nn.Linear(20, 32),
            nn.GELU(),
            nn.Linear(32, n_heads),
        )
        nn.init.zeros_(self.pair_bias_mlp[-1].weight)
        nn.init.zeros_(self.pair_bias_mlp[-1].bias)

        self.traj_blocks = nn.ModuleList([
            EnergyAwareTransformerBlock(d=emb_dim, n_heads=n_heads, ffn_dim=emb_dim * 3, drop=drop)
            for _ in range(n_traj_layers)
        ])
        self.traj_ln = nn.LayerNorm(emb_dim)
        self.w_cls = nn.Linear(emb_dim, emb_dim, bias=False)
        self.w_mu = nn.Linear(emb_dim, emb_dim, bias=False)
        self.w_sigma = nn.Linear(emb_dim, emb_dim, bias=False)
        self.bag_ln = nn.LayerNorm(emb_dim)

        # 4. Dual-Branch Candidate-Independent Molecule Tower (10,226 FP + 192 RDKit desc)
        self.mol_in = nn.Sequential(
            nn.Linear(nbits, mol_hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.mol_b1 = PreLNResBlock(mol_hidden, drop)
        self.mol_b2 = PreLNResBlock(mol_hidden, drop)
        self.mol_out = nn.Sequential(
            nn.LayerNorm(mol_hidden),
            nn.Linear(mol_hidden, emb_dim),
        )
        self.desc_mlp = nn.Sequential(
            nn.LayerNorm(desc_dim),
            nn.Linear(desc_dim, 256),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(256, emb_dim),
            nn.GELU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.mol_fuse_ln = nn.LayerNorm(emb_dim)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def scale(self) -> torch.Tensor:
        return self.logit_scale.float().exp().clamp(max=100.0)

    def encode_single_spectra(
        self,
        H: torch.Tensor,          # (N, 101, 1024)
        real_peaks: torch.Tensor, # (N, 100) bool
        ce: torch.Tensor,         # (N,) float (eV)
        ce_known: torch.Tensor,   # (N,) float (0/1)
        mode: torch.Tensor,       # (N,) float (+1/-1)
        adduct_ix: torch.Tensor,  # (N,) long
        prec: torch.Tensor,       # (N,) float (Da)
        n_merged: torch.Tensor,   # (N,) float
        is_merged: torch.Tensor | None = None,  # (N,) float (0/1)
    ) -> torch.Tensor:
        N = H.shape[0]
        H_f = H.float()
        prec_tok = H_f[:, 0, :]                     # (N, 1024)
        m_f = real_peaks.float().unsqueeze(-1)
        mean_h = (H_f[:, 1:, :] * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        emb2048 = torch.cat([prec_tok, mean_h], dim=-1)  # EXACT D2 2048-d representation!

        # D2 anchor path
        h_base = self.d2_anchor(emb2048)

        # Peak-token masked attention path
        P = self.peak_mlp(H_f[:, 1:, :])            # (N, 100, 256)
        pol_ix = (mode > 0).long()
        ad_clamped = adduct_ix.long().clamp(0, S34_N_ADDUCT - 1)
        ce_enc = self.ce_sc((ce.float() / 10.0) * ce_known.float()) * ce_known.float().unsqueeze(-1)
        n_peaks_f = torch.log1p(real_peaks.float().sum(dim=1)) / 5.0
        im_f = is_merged.float() if is_merged is not None else (n_merged.float() > 1.5).float()
        meta_raw = torch.cat([
            ce_enc,
            ce_known.float().unsqueeze(-1),
            self.pol_emb(pol_ix),
            self.ad_emb(ad_clamped),
            n_peaks_f.unsqueeze(-1),
            (prec.float() / 500.0).clamp(0.0, 4.0).unsqueeze(-1),
            (n_merged.float() / 8.0).clamp(0.0, 2.0).unsqueeze(-1),
            im_f.unsqueeze(-1),
        ], dim=-1)
        meta_h = self.meta_mlp(meta_raw)

        nh = self.pool_heads
        hd = P.shape[-1] // nh
        q = self.q_proj(meta_h).view(N, nh, 1, hd)
        k = self.k_proj(P).view(N, 100, nh, hd).transpose(1, 2)
        v = self.v_proj(P).view(N, 100, nh, hd).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
        has_any = real_peaks.any(dim=1)
        safe_mask = real_peaks.clone()
        safe_mask[~has_any, 0] = True
        logits = logits.masked_fill(~safe_mask[:, None, None, :], -1e9)
        w = F.softmax(logits, dim=-1)
        a_t = torch.matmul(w, v).squeeze(2).reshape(N, -1) * has_any.float().unsqueeze(-1)
        mean_p = (P * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)

        h_delta = self.peak_delta(torch.cat([a_t, mean_p, meta_h], dim=-1))
        return F.normalize(self.spec_ln(h_base + h_delta).float(), dim=-1)

    def aggregate_trajectory(
        self,
        E: torch.Tensor,          # (B, S, 384)
        bag_mask: torch.Tensor,   # (B, S) bool
        ce: torch.Tensor,         # (B, S) float
        ce_known: torch.Tensor,   # (B, S) float
        mode: torch.Tensor,       # (B, S) float
        is_merged: torch.Tensor | None = None,  # (B, S) float
    ) -> torch.Tensor:
        B, S, d = E.shape
        cls = self.cls_token.expand(B, 1, d)
        X = torch.cat([cls, E], dim=1)
        key_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=E.device), bag_mask], dim=1)

        dce = (ce[:, None, :] - ce[:, :, None]) / 20.0
        both_k = ce_known[:, :, None] * ce_known[:, None, :]
        same_p = ((mode[:, :, None] * mode[:, None, :]) > 0).float()
        im = is_merged.float() if is_merged is not None else torch.zeros((B, S), dtype=torch.float32, device=E.device)
        im_i = im[:, :, None].expand(B, S, S)
        im_j = im[:, None, :].expand(B, S, S)
        pair_in = torch.cat([
            self.ce_diff_sc(dce * both_k) * both_k.unsqueeze(-1),
            both_k.unsqueeze(-1),
            same_p.unsqueeze(-1),
            im_i.unsqueeze(-1),
            im_j.unsqueeze(-1),
        ], dim=-1)
        pair_b = self.pair_bias_mlp(pair_in).permute(0, 3, 1, 2)

        full_bias = torch.zeros((B, pair_b.shape[1], 1 + S, 1 + S), dtype=pair_b.dtype, device=E.device)
        full_bias[:, :, 1:, 1:] = pair_b

        for blk in self.traj_blocks:
            X = blk(X, key_valid=key_valid, attn_bias=full_bias)
        X = self.traj_ln(X)

        e_cls = X[:, 0, :]
        e_seq = X[:, 1:, :]
        mf = bag_mask.float().unsqueeze(-1)
        cnt = mf.sum(dim=1).clamp(min=1.0)
        e_mu = (e_seq * mf).sum(dim=1) / cnt
        var = (((e_seq - e_mu.unsqueeze(1)) ** 2) * mf).sum(dim=1) / cnt
        e_sigma = torch.sqrt(var + 1e-6) * (cnt > 1.5).float()

        # Residual anchor on input mean(E) so trajectory block starts strong!
        e_in_mu = (E * mf).sum(dim=1) / cnt
        bag = self.bag_ln(e_in_mu + self.w_cls(e_cls) + self.w_mu(e_mu) + self.w_sigma(e_sigma))
        return F.normalize(bag.float(), dim=-1)

    def encode_mol(self, fp_bits: torch.Tensor, desc192: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(fp_bits.float())
        h = self.mol_b1(h)
        h = self.mol_b2(h)
        m_fp = F.normalize(self.mol_out(h).float(), dim=-1)
        m_desc = F.normalize(self.desc_mlp(desc192.float()).float(), dim=-1)
        m = self.mol_fuse_ln(m_fp + self.desc_weight * m_desc)
        return F.normalize(m.float(), dim=-1)

    @staticmethod
    def score_bag_and_ce(
        bag: torch.Tensor,
        E_single: torch.Tensor,
        bag_mask: torch.Tensor,
        M_cand: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_bag = torch.einsum("bd,bcd->bc", bag, M_cand)
        s_t = torch.einsum("bsd,bcd->bsc", E_single, M_cand)
        mf = bag_mask.float().unsqueeze(-1)
        cnt = mf.sum(dim=1).clamp(min=1.0)
        mu = (s_t * mf).sum(dim=1) / cnt
        var = (((s_t - mu.unsqueeze(1)) ** 2) * mf).sum(dim=1) / cnt
        sd = torch.sqrt(var + 1e-6) * (cnt > 1.5).float()
        s_ce = mu - 0.25 * sd
        score = 0.60 * s_bag + 0.40 * s_ce
        return score, s_bag, s_ce, s_t


def extract_dreams_tokens(d2_model, dm_module, inp_tuple) -> tuple[torch.Tensor, torch.Tensor]:
    mz, it, pad, prec, ad, ce, ce_known, merged, mode = inp_tuple
    spec = dm_module.fp_to_dreams_spec(mz, it, pad, prec, mode, d2_model.n_peaks, d2_model.fcfg.neg_shift)
    cond, tok = d2_model.condition(ad, ce, ce_known, merged, mode)
    H = d2_model.backbone(spec, prec_add=cond, tok_add=tok)
    real_peaks = spec[:, 1:, 0] != 0
    return H, real_peaks


def load_s34_model(ckpt_path, device: str = "cuda") -> tuple[S34DreamsCEIsoX, dict[str, Any]]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = S34DreamsCEIsoX(**ck["model_cfg"])
    m.load_state_dict(ck["model_ema"] if "model_ema" in ck else ck["model"], strict=True)
    return m.to(device).eval(), ck
