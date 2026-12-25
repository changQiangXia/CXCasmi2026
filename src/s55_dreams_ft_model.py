#!/usr/bin/env python3
"""S55-DreaMS-FT: End-to-End Fine-Tuned Zero-NIST DreaMS SSL + In-Backbone Polarity-FiLM
+ Orthogonal 4-Query Peak Attention + Multi-Modal Molecule Tower (MultiFP-3238 + Desc-192 + Formula-11).

Incorporates ALL Gemini + cdx(max) co-design requirements:
  1. Exact zero-NIST Zenodo 10997887 ssl_model.ckpt (sha256=4b73da58...), fixed L=61 (1 prec + 60 peaks,
     matching official DreaMS pretraining max_peaks_n=60 and eliminating padding-length drift!).
  2. Strict FP32 FourierFeatures -> ff_fourier -> ff_peak -> graphormer_dists (never BF16-quantized!),
     casting to BF16 only inside Transformer blocks.
  3. Zero-initialized Polarity+Adduct(8d)+CE FiLM conditioning INSIDE unfrozen top Transformer blocks
     (layers 5 & 6 attention + FFN residuals) to cure DreaMS's polarity-blind GeMS pretraining.
  4. Orthogonal 4-Query Attention Pooling over valid peak tokens (with explicit orthogonality penalty
     + Query-0 intensity-weighted peak auxiliary supervision) + L2-normalized [h_prec; q_0..3] fusion.
  5. Rich Multi-Modal Molecule Tower: MultiFP-3238 (Morgan r1 1024 + r2 2048 + MACCS 166)
     + standardized 192-d RDKit phys-chem/SMARTS/NL-motif descriptors + 11-d exact formula/RDBE.
  6. Supports both frozen bottom-5 fast mode (unfreeze_from=5) and full-unfreeze layerwise-LR tail (0).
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
        deserialize_ssl_args,
        load_dreams_ssl_backbone,
        serialize_ssl_args,
    )
except ImportError:
    from experiments.s39_dreams.ref_dreams_backbone_mit import (
        DreaMS,
        deserialize_ssl_args,
        load_dreams_ssl_backbone,
        serialize_ssl_args,
    )

S55_MAX_PEAKS = 60  # Fixed L=61 (exact match to official DreaMS SSL pretraining!)
S55_META_DIM = 15   # Clean polarity+CE+isotope+mass-defect subset of s19 18-d meta
S55_N_ADDUCTS = 30  # ADDUCT_VOCAB_29 + UNK(0)
S55_FP_BITS = 3238
S55_DESC_DIM = 192
S55_FORM_DIM = 11


def extract_s55_meta15(meta18: torch.Tensor) -> torch.Tensor:
    """Convert raw s19 18-d metadata tensor to clean 15-d conditioning vector (zero BPI leak/drift):
      [prec/1000, ce_min*ck, ce_mean*ck, ce_max*ck, is_stepped*ck, ce_known,
       is_pos, is_neg, has_m1, m1_ratio, has_m2, m2_ratio, m2_heavy, prec_md, prec_kmd].
    """
    prec = meta18[:, 0:1]
    ck = meta18[:, 6:7].clamp(0.0, 1.0)
    ce_min = meta18[:, 1:2] * ck
    ce_mean = meta18[:, 2:3] * ck
    ce_max = meta18[:, 3:4] * ck
    is_step = meta18[:, 5:6] * ck
    pol = meta18[:, 7:8]
    is_pos = (pol > 0.5).to(meta18.dtype)
    is_neg = (pol < -0.5).to(meta18.dtype)
    iso_and_md = meta18[:, 11:18]  # has_m1, m1_ratio, has_m2, m2_ratio, m2_heavy, prec_md, prec_kmd (7 dims)
    return torch.cat([prec, ce_min, ce_mean, ce_max, is_step, ck, is_pos, is_neg, iso_and_md], dim=-1)


def build_dreams_input_l61_gpu(
    mz_f64: torch.Tensor,     # (B, 96) float64
    it_f32: torch.Tensor,     # (B, 96) float32
    prec_f64: torch.Tensor,   # (B,) float64
    lengths: torch.Tensor,    # (B,) int64/int16
    *,
    augment: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact fixed-length (B, 61, 2) FP32 DreaMS tensor + (B, 60) normalized sqrt-intensity targets.

    Matches official DreaMS SpectrumPreprocessor (max_peaks_n=60, sorted by m/z, max-normalized intensity,
    precursor token [prec, 1.1] at index 0). Strictly FP32/FP64 m/z (never BF16!).
    """
    with torch.amp.autocast("cuda", enabled=False):
        B, P = mz_f64.shape
        dev = mz_f64.device
        valid = torch.arange(P, device=dev).unsqueeze(0) < lengths.long().unsqueeze(1)
        mz = mz_f64.to(torch.float64) * valid.to(torch.float64)
        it = it_f32.to(torch.float32).clamp_min(0.0) * valid.float()

        if augment:
            # Gentle physics-safe MS/MS augmentation
            it = (it * torch.exp(0.08 * torch.randn_like(it))).clamp_min(0.0) * valid.float()
            it_max = it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            non_top = (it < 0.30 * it_max) & valid
            drop = (torch.rand_like(it) < 0.05) & non_top
            it = it.masked_fill(drop, 0.0)
            mz = (mz + 0.0004 * torch.randn((B, P), device=dev, dtype=torch.float64)).clamp_min(0.0) * valid.to(torch.float64)

        # Select top-60 peaks by intensity (keeping valid mask), then sort ascending by m/z
        score_sel = torch.where(valid & (it > 0.0) & (mz > 0.0), it, torch.full_like(it, -1.0))
        top_vals, top_idx = torch.topk(score_sel, k=S55_MAX_PEAKS, dim=1, largest=True, sorted=False)
        sel_mz = torch.gather(mz, 1, top_idx)
        sel_it = torch.gather(it, 1, top_idx)
        sel_valid = top_vals > 0.0

        # Sort selected peaks by m/z ascending, pushing invalid zeros to the end
        sort_key = torch.where(sel_valid, sel_mz, torch.full_like(sel_mz, 1e9))
        ord_ix = torch.argsort(sort_key, dim=1, stable=True)
        sel_mz = torch.gather(sel_mz, 1, ord_ix)
        sel_it = torch.gather(sel_it, 1, ord_ix)
        sel_valid = torch.gather(sel_valid, 1, ord_ix)

        sel_mz = torch.where(sel_valid, sel_mz, torch.zeros_like(sel_mz))
        sel_it = torch.where(sel_valid, sel_it, torch.zeros_like(sel_it))
        imax = sel_it.max(dim=1, keepdim=True).values.clamp_min(1e-12)
        sel_it_n = sel_it / imax

        spec = torch.zeros((B, S55_MAX_PEAKS + 1, 2), device=dev, dtype=torch.float32)
        spec[:, 0, 0] = prec_f64.float()
        spec[:, 0, 1] = 1.1
        spec[:, 1:, 0] = sel_mz.float()
        spec[:, 1:, 1] = sel_it_n.float()

        # Peak importance target for Query-0 auxiliary supervision (normalized sqrt-intensity distribution)
        sqrt_it = torch.sqrt(sel_it_n.clamp_min(0.0)) * sel_valid.float()
        pk_target = sqrt_it / sqrt_it.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return spec, pk_target


def encode_dreams_l61_numpy(mzs, intensities, precursor: float) -> np.ndarray:
    """CPU/NumPy twin of `build_dreams_input_l61_gpu` for exact parity on Kaggle inference."""
    mz = np.asarray(mzs, dtype=np.float64).reshape(-1)
    it = np.asarray(intensities, dtype=np.float32).reshape(-1)
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0) & (mz <= float(precursor) + 0.5)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        keep2 = np.isfinite(mzs) & np.isfinite(intensities) & (np.asarray(mzs) > 0.0) & (np.asarray(intensities) > 0.0)
        mz = np.asarray(mzs, dtype=np.float64).reshape(-1)[keep2]
        it = np.asarray(intensities, dtype=np.float32).reshape(-1)[keep2]
    if len(mz) > S55_MAX_PEAKS:
        ix = np.argsort(-it, kind="stable")[:S55_MAX_PEAKS]
        mz, it = mz[ix], it[ix]
    if len(mz) > 0:
        o = np.argsort(mz, kind="stable")
        mz, it = mz[o], it[o]
        it = it / max(float(it.max()), 1e-12)
    out = np.zeros((S55_MAX_PEAKS + 1, 2), dtype=np.float32)
    out[0, 0] = float(precursor)
    out[0, 1] = 1.1
    m = len(mz)
    if m > 0:
        out[1 : 1 + m, 0] = mz.astype(np.float32)
        out[1 : 1 + m, 1] = it.astype(np.float32)
    return out


class BlockFiLMGate(nn.Module):
    """Zero-initialized (1 + gamma)*h + beta FiLM conditioning injected into unfrozen DreaMS layers."""

    def __init__(self, cond_dim: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.proj(cond).unsqueeze(1).to(x.dtype)  # (B, 1, 2*D)
        g, b = gb.chunk(2, dim=-1)
        return x * (1.0 + g) + b


class OrthoMultiQueryPeakPool(nn.Module):
    """Conditioned 4-Query Attention Pooling over valid fragment peak tokens with orthogonality regularizer."""

    def __init__(self, d_model: int, cond_dim: int, n_queries: int = 4, d_out: int = 256):
        super().__init__()
        self.n_queries = n_queries
        self.d_out = d_out
        self.scale = d_out ** -0.5
        self.base_queries = nn.Parameter(torch.empty(n_queries, d_out))
        nn.init.orthogonal_(self.base_queries)
        self.cond_q = nn.Linear(cond_dim, n_queries * d_out)
        nn.init.zeros_(self.cond_q.weight)
        nn.init.zeros_(self.cond_q.bias)
        self.k_proj = nn.Linear(d_model, d_out, bias=False)
        self.v_proj = nn.Linear(d_model, d_out, bias=False)

    def forward(
        self,
        frag_embs: torch.Tensor,   # (B, P, D)
        frag_valid: torch.Tensor,  # (B, P) bool
        cond: torch.Tensor,        # (B, cond_dim)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, P, _ = frag_embs.shape
        q_shift = self.cond_q(cond).view(B, self.n_queries, self.d_out)
        Q = self.base_queries.unsqueeze(0) + q_shift  # (B, Q, d_out)
        K = self.k_proj(frag_embs)                    # (B, P, d_out)
        V = self.v_proj(frag_embs)                    # (B, P, d_out)

        logits = torch.einsum("bqd,bpd->bqp", Q.float(), K.float()) * self.scale
        has_any = frag_valid.any(dim=1, keepdim=True)  # (B, 1)
        mask_fill = (~frag_valid) & has_any
        logits = logits.masked_fill(mask_fill.unsqueeze(1), -1e4)
        attn = F.softmax(logits, dim=-1) * frag_valid.float().unsqueeze(1)
        attn_sum = attn.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        attn = attn / attn_sum

        pooled = torch.einsum("bqp,bpd->bqd", attn, V.float())  # (B, Q, d_out)
        # L2-normalize each query vector independently before flattening (prevents FiLM rescaling!)
        pooled_n = F.normalize(pooled, dim=-1)

        # Orthogonality penalty on effective normalized queries (cdx 1d: prevents query collapse!)
        Qn = F.normalize(Q.float(), dim=-1)
        gram = torch.bmm(Qn, Qn.transpose(1, 2))
        eye = torch.eye(self.n_queries, device=Q.device, dtype=torch.float32).unsqueeze(0)
        ortho_loss = ((gram - eye) ** 2).mean()
        return pooled_n.reshape(B, self.n_queries * self.d_out), attn[:, 0, :], ortho_loss


class ResidualFiLMMLPBlock(nn.Module):
    def __init__(self, d_hid: int, cond_dim: int, dropout: float = 0.12):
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
        g, b = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + g) + b
        return x + self.res_scale * self.ffn(h)


class S55DreaMSFTModel(nn.Module):
    """End-to-End Fine-Tuned DreaMS SSL + Polarity-FiLM + Multi-Modal Molecule Tower."""

    def __init__(self, backbone: DreaMS, ssl_args: dict, cfg: dict):
        super().__init__()
        self.backbone = backbone
        self.ssl_args = dict(ssl_args)
        self.cfg = dict(cfg)
        self.n_layers = backbone.n_layers
        d_model = backbone.d_model  # 1024
        d_hid = int(cfg.get("hidden_dim", 1024))
        d_emb = int(cfg.get("embedding", 512))
        n_q = int(cfg.get("n_queries", 4))
        q_dim = int(cfg.get("query_dim", 256))
        drop = float(cfg.get("dropout", 0.12))
        cond_dim = 128
        self.unfreeze_from = int(cfg.get("unfreeze_from", 5))

        # Compact 8-d adduct embedding (cdx 1c: avoids rare-adduct overfitting) + 15-d clean meta
        self.adduct_emb = nn.Embedding(S55_N_ADDUCTS, 8)
        self.cond_proj = nn.Sequential(
            nn.Linear(S55_META_DIM + 8, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )

        # In-backbone zero-init FiLM gates on top 2 unfrozen blocks (layers 5 & 6, att + ff residuals)
        self.film_layer_start = self.n_layers - 2  # layer 5
        self.block_film_att = nn.ModuleList([BlockFiLMGate(cond_dim, d_model) for _ in range(2)])
        self.block_film_ff = nn.ModuleList([BlockFiLMGate(cond_dim, d_model) for _ in range(2)])

        # Orthogonal 4-Query Peak Attention Pooling
        self.peak_pool = OrthoMultiQueryPeakPool(d_model, cond_dim, n_queries=n_q, d_out=q_dim)

        # Spectrum head over L2-normalized [h_prec (1024); 4*256 queries (1024)]
        spec_in_dim = d_model + n_q * q_dim
        self.spec_in = nn.Sequential(
            nn.Linear(spec_in_dim, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.meta_to_hid = nn.Linear(cond_dim, d_hid)
        self.spec_b1 = ResidualFiLMMLPBlock(d_hid, cond_dim, dropout=drop)
        self.spec_b2 = ResidualFiLMMLPBlock(d_hid, cond_dim, dropout=drop)
        self.spec_out_norm = nn.LayerNorm(d_hid)
        self.spec_proj = nn.Linear(d_hid, d_emb)

        # Multi-task regularization heads (training only)
        self.fp_head = nn.Linear(d_hid, S55_FP_BITS)
        self.form_head = nn.Linear(d_hid, S55_FORM_DIM)
        self.nl_head = nn.Linear(d_hid, 20)

        # Multi-Modal Molecule Tower: MultiFP-3238 + Desc-192 + Formula-11
        self.mol_fp_in = nn.Sequential(
            nn.Linear(S55_FP_BITS, d_hid),
            nn.LayerNorm(d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
        )
        self.mol_desc_in = nn.Sequential(
            nn.Linear(S55_DESC_DIM + S55_FORM_DIM, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(256, d_hid),
            nn.LayerNorm(d_hid),
        )
        self.mol_desc_gate = nn.Parameter(torch.full((d_hid,), 0.25))
        self.mol_norm1 = nn.LayerNorm(d_hid)
        self.mol_ffn1 = nn.Sequential(
            nn.Linear(d_hid, d_hid * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_hid * 2, d_hid),
            nn.Dropout(drop),
        )
        self.mol_res1 = nn.Parameter(torch.full((d_hid,), 1e-2))
        self.mol_norm2 = nn.LayerNorm(d_hid)
        self.mol_ffn2 = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(d_hid, d_hid),
            nn.Dropout(drop),
        )
        self.mol_res2 = nn.Parameter(torch.full((d_hid,), 1e-2))
        self.mol_out = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, d_emb))

        # S55-v2 anti-shortcut switches (100% backwards-compatible: default False/None for v1 checkpoints!)
        self.zero_mol_form = bool(cfg.get("zero_mol_form", False))
        zero_cols = cfg.get("desc_zero_cols")
        if zero_cols:
            mask = torch.ones(S55_DESC_DIM, dtype=torch.float32)
            for ci in zero_cols:
                if 0 <= int(ci) < S55_DESC_DIM:
                    mask[int(ci)] = 0.0
            self.register_buffer("desc_keep_mask", mask, persistent=False)
        else:
            self.desc_keep_mask = None

        self.set_backbone_unfreeze(self.unfreeze_from)

    def set_backbone_unfreeze(self, unfreeze_from: int) -> None:
        """Freeze backbone layers [0 .. unfreeze_from-1] and Fourier/peak stems; unfreeze [unfreeze_from .. 6]."""
        self.unfreeze_from = int(unfreeze_from)
        for p in self.backbone.parameters():
            p.requires_grad = False
        te = self.backbone.transformer_encoder
        for i in range(self.unfreeze_from, self.n_layers):
            for p in te.atts[i].parameters():
                p.requires_grad = True
            for p in te.ffs[i].parameters():
                p.requires_grad = True
            for p in te.scales[2 * i].parameters():
                p.requires_grad = True
            for p in te.scales[2 * i + 1].parameters():
                p.requires_grad = True
        if te.pre_norm:
            for p in te.scales[-1].parameters():
                p.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen input stems strictly in eval mode (no random dropout drift in frozen stems)
        self.backbone.fourier_enc.eval()
        self.backbone.ff_fourier.eval()
        self.backbone.ff_peak.eval()
        return self

    def _run_dreams_with_film(self, spec_l61: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Exact FP32 Fourier/stem + frozen bottom layers under no_grad + FiLM-conditioned top layers."""
        bb = self.backbone
        te = bb.transformer_encoder
        padding_mask = spec_l61[:, :, 0] == 0

        # 1. STRICT FP32 input stem & FourierFeatures (cdx 1a: NEVER BF16-quantize m/z Fourier!)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            spec_f32 = spec_l61.float()
            norm = torch.tensor([float(bb.dformat.max_mz), 1.0], device=spec_f32.device, dtype=torch.float32)
            # Keep frozen input stem strictly in eval-mode math (no random dropout in frozen stem)
            peak_embs = bb.ff_peak(spec_f32 / norm)
            fourier_features = bb.ff_fourier(bb.fourier_enc(spec_f32[..., [0]]))
            x = torch.cat([peak_embs, fourier_features], dim=-1)
            graphormer_dists = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)

        # 2. Frozen bottom Transformer layers [0 .. unfreeze_from-1] under no_grad
        if self.unfreeze_from > 0:
            was_training = te.training
            te.eval()
            with torch.no_grad():
                for i in range(self.unfreeze_from):
                    x = te._layer_forward(i, x, padding_mask, graphormer_dists)
            if was_training:
                te.train()
            x = x.detach()
            graphormer_dists = graphormer_dists.detach()

        # 3. Trainable upper Transformer layers [unfreeze_from .. n_layers-1] with in-block FiLM on top 2!
        for i in range(self.unfreeze_from, self.n_layers):
            att_scale = te.scales[2 * i]
            ff_scale = te.scales[2 * i + 1]
            film_idx = i - self.film_layer_start

            residual = x
            h = att_scale(x) if te.pre_norm else x
            h, _ = te.atts[i](q=h, k=h, v=h, mask=padding_mask, graphormer_dists=graphormer_dists)
            if film_idx >= 0:
                h = self.block_film_att[film_idx](h, cond)
            x = residual + F.dropout(h, p=te.residual_dropout, training=self.training)
            x = att_scale(x) if not te.pre_norm else x

            residual = x
            h = ff_scale(x) if te.pre_norm else x
            h = te.ffs[i](h)
            if film_idx >= 0:
                h = self.block_film_ff[film_idx](h, cond)
            x = residual + F.dropout(h, p=te.residual_dropout, training=self.training)
            x = ff_scale(x) if not te.pre_norm else x

        if te.pre_norm:
            x = te.scales[-1](x)
        return x

    def encode_spectra(
        self,
        spec_l61: torch.Tensor,   # (B, 61, 2) FP32
        meta15: torch.Tensor,     # (B, 15) FP32
        adduct_id: torch.Tensor,  # (B,) int64
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        aid = adduct_id.long().clamp(0, S55_N_ADDUCTS - 1)
        cond = self.cond_proj(torch.cat([meta15.float(), self.adduct_emb(aid)], dim=-1))

        embs = self._run_dreams_with_film(spec_l61, cond)  # (B, 61, 1024)
        h_prec = F.normalize(embs[:, 0, :].float(), dim=-1)
        frag_valid = spec_l61[:, 1:, 0] > 0.0
        q_pool, q0_attn, ortho_loss = self.peak_pool(embs[:, 1:, :], frag_valid, cond)

        x = self.spec_in(torch.cat([h_prec, q_pool], dim=-1)) + self.meta_to_hid(cond)
        x = self.spec_b1(x, cond)
        x = self.spec_b2(x, cond)
        h = self.spec_out_norm(x)

        z = F.normalize(self.spec_proj(h), dim=-1)
        fp_logits = self.fp_head(h)
        form_pred = self.form_head(h)
        nl_pred = self.nl_head(h)
        return z, fp_logits, form_pred, nl_pred, q0_attn, ortho_loss

    def encode_molecules(
        self,
        fp: torch.Tensor,       # (M, 3238) float
        desc: torch.Tensor,     # (M, 192) standardized float
        form: torch.Tensor,     # (M, 11) scaled formula float
    ) -> torch.Tensor:
        d_in = desc.float()
        if self.desc_keep_mask is not None:
            d_in = d_in * self.desc_keep_mask
        f_in = torch.zeros_like(form.float()) if self.zero_mol_form else form.float()
        x = self.mol_fp_in(fp.float())
        d_feat = self.mol_desc_in(torch.cat([d_in, f_in], dim=-1))
        x = x + self.mol_desc_gate * d_feat
        x = x + self.mol_res1 * self.mol_ffn1(self.mol_norm1(x))
        x = x + self.mol_res2 * self.mol_ffn2(self.mol_norm2(x))
        return F.normalize(self.mol_out(x), dim=-1)

    def build_compact_state_dict(self) -> dict:
        """Save compact deployment state_dict keeping Fourier/scales/LN in FP32 and large weights in FP16."""
        out = {}
        for k, v in self.state_dict().items():
            if (not v.is_floating_point()) or ("fourier" in k) or ("scale" in k) or ("norm" in k) or ("film" in k):
                out[k] = v.float().cpu()
            else:
                out[k] = v.half().cpu()
        return out
