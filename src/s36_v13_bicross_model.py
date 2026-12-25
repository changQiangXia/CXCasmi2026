#!/usr/bin/env python3
"""S36-V13-BiCross-XL: True Family-2 Orthogonal Multi-Spectrum Bidirectional Peak<->Atom
Cross-Attention & Neutral-Loss Localization Isomer Discriminator (~25M params, Zero-NIST).

ANTI-CORRELATION DESIGN (cdx(max) + kaggle-score-climb pre-registered spec):
  - ZERO MAGMa cleavage-tree input (strictly orthogonal to Forward-Frag V12/V10/V9/S20/ICE/GL!).
  - Joint Multi-Spectrum Encoder (`max_specs=6` across BOTH +/- polarities & low/mid/high CE,
    `64` peaks/spec): captures +/- complementarity, CE breakdown curves, exact-mass &
    neutral-loss (`prec - mz`) multi-scale Fourier features, and M+1/M+2 isotope spacing.
  - Hybrid GPS Molecular Graph Encoder (`d=384`, 6 GINE + 3 Global Atom Attention,
    `max_atoms=128`, 8-cat + 2-num atom features + bond-cost/labile-bond edge features +
    Differentiable Stevenson charge-propensity embeddings).
  - Exact-Mass 20-Channel Neutral-Loss Localization (`prec - peak_mz` matched within 15 ppm
    to 20 canonical NP neutral losses including glycosides/acyls/prenyls/sulfates/phosphates),
    coupled with candidate molecular motif gates (no MAGMa needed!).
  - True Bidirectional Cross-Attention (3 layers, `d=384`, 8 heads):
      1) Peak -> Atom (positive peak verification: which atoms/motifs explain each observed peak)
      2) Atom -> Peak (MISSING-PEAK NEGATIVE EVIDENCE: labile candidate atoms attend to all
         observed peaks to penalize expected fragments that are ABSENT from the spectrum!)
  - Strictly slate-order-invariant independent scalar score `s_indep(mol, multi_spec)` so it
    plugs cleanly into `e160` and `c2a` with zero order bias, plus auxiliary neutral-loss head.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.s20_xphys_model import DenseGINELayer, GlobalAtomAttnBlock
from src.s20_xphys_physics import N_ADDUCTS, N_ELEM

# 20 canonical natural-product & small-molecule neutral losses (monoisotopic exact mass in Da)
# Each tuple: (name, exact_mass_da, req_elem_mask_description)
# Element indices in s20_xphys_physics.ELEM_MAP:
#   1=C, 2=N, 3=O, 4=F, 5=P, 6=S, 7=Cl, 8=Br, 9=I
NEUTRAL_LOSSES_20 = [
    ("H2O",         18.010565, (3,)),          # O
    ("2H2O",        36.021129, (3,)),          # O
    ("CO",          27.994915, (1, 3)),        # C, O
    ("CO2",         43.989829, (1, 3)),        # C, O
    ("NH3",         17.026549, (2,)),          # N
    ("CH3",         15.023475, (1,)),          # C (radical methyl loss, methoxy/alkaloid!)
    ("CH4",         16.031300, (1,)),          # C
    ("C2H4",        28.031300, (1,)),          # C (ethyl/ring retro-Diels-Alder)
    ("CH2O",        30.010565, (1, 3)),        # C, O (formaldehyde / methoxyl)
    ("CH3OH",       32.026215, (1, 3)),        # C, O (methyl ester / methoxy)
    ("C2H2O",       42.010565, (1, 3)),        # C, O (ketene / acetyl loss!)
    ("HCOOH",       46.005479, (1, 3)),        # C, O (formic acid / carboxylic acid)
    ("CH3COOH",     60.021129, (1, 3)),        # C, O (acetic acid / O-acetyl NP!)
    ("C5H8_prenyl", 68.062600, (1,)),          # C (isoprene / prenyl flavonoid/terpenoid!)
    ("C4H8_isobut", 56.062600, (1,)),          # C (prenyl/tert-butyl cleavage!)
    ("SO3",         79.956815, (6, 3)),        # S, O (sulfate conjugate!)
    ("HPO3",        79.966331, (5, 3)),        # P, O (phosphate conjugate!)
    ("HCl",         35.976678, (7,)),          # Cl
    ("C5H8O4_pent", 132.042259, (1, 3)),       # C, O (pentoside sugar!)
    ("C6H10O5_hex", 162.052823, (1, 3)),       # C, O (hexoside/glucoside NP!)
]
N_NL = len(NEUTRAL_LOSSES_20)
NL_MASSES_NP = np.array([x[1] for x in NEUTRAL_LOSSES_20], dtype=np.float32)


def build_nl_elem_req_matrix() -> np.ndarray:
    """Return (N_NL, N_ELEM) binary matrix indicating required heavy elements for each neutral loss."""
    mat = np.zeros((N_NL, N_ELEM), dtype=np.float32)
    for i, (_, _, elems) in enumerate(NEUTRAL_LOSSES_20):
        for e in elems:
            if e < N_ELEM:
                mat[i, e] = 1.0
    return mat


def compute_peak_nl_and_iso_features(
    peak_mz: torch.Tensor,      # (B, M, P) float32
    peak_it: torch.Tensor,      # (B, M, P) float32
    peak_valid: torch.Tensor,   # (B, M, P) bool
    prec_mz: torch.Tensor,      # (B, M) float32
    nl_masses: torch.Tensor,    # (N_NL,) float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-vectorized exact-mass neutral-loss soft assignment + M+1/M+2 isotope-spacing detector.

    Returns:
      nl_soft : (B, M, P, N_NL) float32 in [0, 1] (Gaussian match within max(0.008 Da, 15 ppm))
      nl_obs_any : (B, N_NL) float32 max intensity-weighted presence of each NL across M spectra
      iso_feat : (B, M, P, 2) float32 ([has_M+1_peak, has_M+2_peak] intensity ratio cues)
    """
    B, M, P = peak_mz.shape
    nl = (prec_mz.unsqueeze(-1) - peak_mz).clamp_min(0.0)  # (B, M, P)
    # Neutral-loss soft Gaussian assignment: sigma = max(0.008 Da, 15 ppm * prec_mz)
    sigma = torch.maximum(torch.full_like(prec_mz, 0.008), prec_mz * 15e-6).unsqueeze(-1).unsqueeze(-1)
    diff = nl.unsqueeze(-1) - nl_masses.view(1, 1, 1, N_NL)
    nl_soft = torch.exp(-0.5 * (diff / sigma) ** 2) * peak_valid.unsqueeze(-1).float()

    # Observed neutral-loss summary per molecule across M spectra (for auxiliary NL supervision)
    it_sqrt = torch.sqrt(peak_it.clamp_min(0.0)) * peak_valid.float()
    nl_weighted = (nl_soft * it_sqrt.unsqueeze(-1)).amax(dim=2).amax(dim=1)  # (B, N_NL)

    # Fast pairwise M+1 (1.003355 Da) & M+2 (1.997..2.006 Da, Cl/Br/S/C13) isotope cue per peak
    dmz = peak_mz.unsqueeze(-1) - peak_mz.unsqueeze(-2)  # (B, M, P, P): mz_j - mz_i -> wait: mz_i - mz_j
    # We want j with mz_j - mz_i ~= +1.003355 or +2.002 -> use -dmz = mz_j - mz_i
    fwd_dmz = -dmz
    v_pair = peak_valid.unsqueeze(-1) & peak_valid.unsqueeze(-2)
    m1_hit = torch.exp(-0.5 * ((fwd_dmz - 1.003355) / 0.012) ** 2) * v_pair.float()
    m2_hit = torch.exp(-0.5 * ((fwd_dmz - 2.0000) / 0.020) ** 2) * v_pair.float()
    rel_it = (peak_it.unsqueeze(-2) / peak_it.unsqueeze(-1).clamp_min(1e-5)).clamp(0.0, 2.0)
    iso_m1 = (m1_hit * rel_it).amax(dim=-1).clamp(0.0, 2.0) * peak_valid.float()
    iso_m2 = (m2_hit * rel_it).amax(dim=-1).clamp(0.0, 2.0) * peak_valid.float()
    iso_feat = torch.stack([iso_m1, iso_m2], dim=-1)  # (B, M, P, 2)
    return nl_soft, nl_weighted, iso_feat


class MassFourierEnc(nn.Module):
    """Multi-scale exact-mass & mass-defect sinusoidal encoder (resolves 1 mDa to 1000 Da)."""

    def __init__(self, n_freqs: int = 16):
        super().__init__()
        # Logarithmically spaced frequencies from 2*pi/1000 to 2*pi/0.02 Da
        freqs = torch.logspace(math.log10(0.006), math.log10(314.0), n_freqs)
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = 2 * n_freqs + 2  # sin, cos, mz/500, mass_defect

    def forward(self, mz: torch.Tensor) -> torch.Tensor:
        # mz: (...,)
        ang = mz.unsqueeze(-1) * self.freqs
        md = mz - torch.round(mz)  # Kendrick/exact mass defect in [-0.5, 0.5]!
        return torch.cat([torch.sin(ang), torch.cos(ang), (mz / 500.0).unsqueeze(-1), md.unsqueeze(-1)], dim=-1)


class CrossAttnBlock(nn.Module):
    """Pre-LN Multi-Head Cross-Attention + FFN (used for BOTH Peak->Atom and Atom->Peak)."""

    def __init__(self, d: int = 384, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.nq = nn.LayerNorm(d)
        self.nkv = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, kv_valid: torch.Tensor, q_valid: torch.Tensor) -> torch.Tensor:
        # Guard against rows with zero valid kv tokens
        has_kv = kv_valid.any(dim=1)  # (B,)
        kpm = ~kv_valid
        if not bool(has_kv.all()):
            kpm = kpm.clone()
            kpm[~has_kv, 0] = False
        qn = self.nq(q)
        kvn = self.nkv(kv)
        out, _ = self.attn(qn, kvn, kvn, key_padding_mask=kpm, need_weights=False)
        out = out * has_kv.float().view(-1, 1, 1)
        x = q + out
        x = x + self.ffn(self.n2(x))
        return x * q_valid.unsqueeze(-1).float()


class SelfAttnBlock(nn.Module):
    def __init__(self, d: int = 384, n_heads: int = 8, dropout: float = 0.10):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d * 2, d),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        has_v = valid.any(dim=1)
        kpm = ~valid
        if not bool(has_v.all()):
            kpm = kpm.clone()
            kpm[~has_v, 0] = False
        xn = self.n1(x)
        out, _ = self.attn(xn, xn, xn, key_padding_mask=kpm, need_weights=False)
        out = out * has_v.float().view(-1, 1, 1)
        x = x + out
        x = x + self.ffn(self.n2(x))
        return x * valid.unsqueeze(-1).float()


class S36V13BiCrossXL(nn.Module):
    """Multi-Spectrum (+/- & Multi-CE) Bidirectional Peak<->Atom Cross-Attention Isomer Scorer."""

    def __init__(self, cfg: dict | None = None):
        super().__init__()
        c = dict(
            arch="S36V13BiCrossXL",
            d_model=384,
            gnn_layers=6,
            spec_layers=3,
            cross_layers=3,
            n_heads=8,
            dropout=0.10,
            max_atoms=128,
            max_specs=6,
            peaks_per_spec=64,
        )
        if cfg:
            c.update(cfg)
        self.cfg = c
        d = int(c["d_model"])
        nh = int(c["n_heads"])
        drop = float(c["dropout"])
        gnn_l = int(c["gnn_layers"])
        spec_l = int(c["spec_layers"])
        cross_l = int(c["cross_layers"])

        self.register_buffer("nl_masses", torch.from_numpy(NL_MASSES_NP), persistent=False)
        self.register_buffer("nl_elem_req", torch.from_numpy(build_nl_elem_req_matrix()), persistent=False)

        # 1) Molecular Graph Encoder (ZERO MAGMa input! Pure molecular graph + labile bond-cost edges!)
        self.e_elem = nn.Embedding(N_ELEM, 48)
        self.e_deg = nn.Embedding(8, 16)
        self.e_chg = nn.Embedding(7, 16)
        self.e_hyb = nn.Embedding(7, 16)
        self.e_hs = nn.Embedding(6, 16)
        self.e_arom = nn.Embedding(2, 12)
        self.e_ring = nn.Embedding(2, 12)
        self.e_rsz = nn.Embedding(6, 16)
        self.atom_in = nn.Sequential(
            nn.Linear(48 + 16 + 16 + 16 + 16 + 12 + 12 + 16 + 2, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.e_bt = nn.Embedding(5, 32)
        self.e_conj = nn.Embedding(2, 12)
        self.e_erng = nn.Embedding(2, 12)
        self.edge_in = nn.Sequential(
            nn.Linear(32 + 12 + 12 + 1, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.gnn_layers = nn.ModuleList([DenseGINELayer(d, dropout=drop) for _ in range(gnn_l)])
        self.global_blocks = nn.ModuleList([
            GlobalAtomAttnBlock(d, n_heads=nh, dropout=drop) if (li % 2 == 1) else None
            for li in range(gnn_l)
        ])
        self.gnn_norm = nn.LayerNorm(d)
        # Differentiable Stevenson charge-propensity & labile-atom propensity per atom (no MAGMa!)
        self.atom_phys_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),  # [stevenson_charge_affinity, labile_loss_propensity]
        )
        self.atom_phys_proj = nn.Linear(2, d)

        # 2) Multi-Spectrum Peak Encoder (6 specs x 64 peaks = up to 384 peaks jointly!)
        self.mz_fourier = MassFourierEnc(n_freqs=16)   # 34 dim
        self.nl_fourier = MassFourierEnc(n_freqs=16)   # 34 dim
        self.adduct_emb = nn.Embedding(N_ADDUCTS, 32)
        self.ce_centers = nn.Parameter(torch.linspace(5.0, 95.0, 12), requires_grad=False)
        # Peak input: mz_f(34) + nl_f(34) + nl_soft(20) + iso(2) + int_feats(4) + spec_ctx(32+12+5)
        peak_in_dim = self.mz_fourier.out_dim + self.nl_fourier.out_dim + N_NL + 2 + 4 + 32 + 12 + 5
        self.peak_in = nn.Sequential(
            nn.Linear(peak_in_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        # Within-spectrum & cross-spectrum joint peak transformer (sees +/- & CE breakdown curves!)
        self.spec_blocks = nn.ModuleList([SelfAttnBlock(d, n_heads=nh, dropout=drop) for _ in range(spec_l)])
        self.spec_norm = nn.LayerNorm(d)

        # 3) Bidirectional Peak <-> Atom Cross-Attention (3 layers: Peak->Atom + Atom->Peak!)
        self.p2a_blocks = nn.ModuleList([CrossAttnBlock(d, n_heads=nh, dropout=drop) for _ in range(cross_l)])
        self.a2p_blocks = nn.ModuleList([CrossAttnBlock(d, n_heads=nh, dropout=drop) for _ in range(cross_l)])

        # 4) Positive Peak-Verification Head + Missing-Peak Negative-Evidence Head + Global Match Head
        self.peak_explain_head = nn.Sequential(nn.Linear(d * 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.atom_missing_head = nn.Sequential(nn.Linear(d * 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.mol_nl_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, N_NL))

        self.peak_pool_w = nn.Linear(d, 1)
        self.atom_pool_w = nn.Linear(d, 1)

        # Final slate-order-invariant match head combining:
        #   - Attention-pooled cross-attended Peak & Atom summaries (and their elementwise product & diff)
        #   - Intensity-weighted Peak Verification score (Peak->Atom)
        #   - Labile-weighted Missing-Peak Penalty (Atom->Peak)
        #   - Candidate-vs-Observed 20-ch Neutral-Loss Consistency (dot product & missing-NL penalty)
        #   - Bi-encoder cosine similarity (pre-cross-attn graph vs spectrum)
        self.score_head = nn.Sequential(
            nn.Linear(d * 4 + 8, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode candidate graphs ONCE -> (H_atom [B,A,d], g_mol [B,d], atom_phys [B,A,2], elem_present [B,N_ELEM])."""
        a_in = torch.cat([
            self.e_elem(atom_cat[:, :, 0].clamp(0, N_ELEM - 1)),
            self.e_deg(atom_cat[:, :, 1].clamp(0, 7)),
            self.e_chg(atom_cat[:, :, 2].clamp(0, 6)),
            self.e_hyb(atom_cat[:, :, 3].clamp(0, 6)),
            self.e_hs(atom_cat[:, :, 4].clamp(0, 5)),
            self.e_arom(atom_cat[:, :, 5].clamp(0, 1)),
            self.e_ring(atom_cat[:, :, 6].clamp(0, 1)),
            self.e_rsz(atom_cat[:, :, 7].clamp(0, 5)),
            atom_num,
        ], dim=-1)
        x = self.atom_in(a_in) * a_valid.unsqueeze(-1).float()
        e_in = torch.cat([
            self.e_bt(edge_cat[:, :, 0].clamp(0, 4)),
            self.e_conj(edge_cat[:, :, 1].clamp(0, 1)),
            self.e_erng(edge_cat[:, :, 2].clamp(0, 1)),
            edge_cost.unsqueeze(-1),
        ], dim=-1)
        ef = self.edge_in(e_in) * edge_valid.unsqueeze(-1).float()
        ed = edge_drop if self.training else 0.0
        for gnn, gblk in zip(self.gnn_layers, self.global_blocks):
            if ed > 0.0 and edge_valid.shape[1] > 0:
                ev_use = edge_valid & (torch.rand(edge_valid.shape, device=edge_valid.device) > ed)
            else:
                ev_use = edge_valid
            x = gnn(x, edge_src, edge_dst, ef, ev_use, a_valid)
            if gblk is not None:
                x = gblk(x, a_valid)
        H = self.gnn_norm(x) * a_valid.unsqueeze(-1).float()
        atom_phys = self.atom_phys_head(H) * a_valid.unsqueeze(-1).float()
        H = H + self.atom_phys_proj(atom_phys) * a_valid.unsqueeze(-1).float()
        g_mol = H.sum(dim=1) / a_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)

        # Element presence per molecule (B, N_ELEM) for exact neutral-loss feasibility gating!
        B, A = a_valid.shape
        elem_id = atom_cat[:, :, 0].clamp(0, N_ELEM - 1)
        elem_oh = F.one_hot(elem_id, num_classes=N_ELEM).float() * a_valid.unsqueeze(-1).float()
        elem_present = (elem_oh.sum(dim=1) > 0.5).float()  # (B, N_ELEM)
        return H, g_mol, atom_phys, elem_present

    def encode_spectra(
        self,
        peak_mz: torch.Tensor,      # (B, M, P)
        peak_it: torch.Tensor,      # (B, M, P)
        peak_valid: torch.Tensor,   # (B, M, P) bool
        prec_mz: torch.Tensor,      # (B, M)
        aid: torch.Tensor,          # (B, M) long
        ce_mean: torch.Tensor,      # (B, M)
        ce_known: torch.Tensor,     # (B, M)
        pol: torch.Tensor,          # (B, M) in {-1, +1}
        is_tims: torch.Tensor,      # (B, M)
        spec_valid: torch.Tensor,   # (B, M) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode M<=6 joint multi-CE / +/- spectra -> (P_tok [B, T, d], p_val [B, T], p_itw [B, T], g_spec [B, d], nl_obs [B, N_NL])."""
        B, M, P = peak_mz.shape
        pv = peak_valid & spec_valid.unsqueeze(-1)
        nl_soft, nl_obs, iso_feat = compute_peak_nl_and_iso_features(peak_mz, peak_it, pv, prec_mz, self.nl_masses)

        mz_f = self.mz_fourier(peak_mz)
        nl_val = (prec_mz.unsqueeze(-1) - peak_mz).clamp_min(0.0)
        nl_f = self.nl_fourier(nl_val)

        # Intensity features per spectrum
        it_pos = peak_it.clamp_min(0.0) * pv.float()
        it_max = it_pos.amax(dim=-1, keepdim=True).clamp_min(1e-6)
        it_rel = it_pos / it_max
        it_sqrt = torch.sqrt(it_rel + 1e-8) * pv.float()
        it_log = torch.log1p(it_rel * 100.0) / math.log(101.0) * pv.float()
        mz_frac = (peak_mz / prec_mz.unsqueeze(-1).clamp_min(40.0)).clamp(0.0, 1.2) * pv.float()
        int_feats = torch.stack([it_rel, it_sqrt, it_log, mz_frac], dim=-1)  # (B, M, P, 4)

        # Spectrum context broadcast to each peak
        ce_rbf = torch.exp(-0.5 * ((ce_mean.unsqueeze(-1) - self.ce_centers.view(1, 1, -1)) / 12.0) ** 2) * ce_known.unsqueeze(-1)
        ad_e = self.adduct_emb(aid.clamp(0, N_ADDUCTS - 1))
        sc_num = torch.stack([
            pol, is_tims, ce_known, (prec_mz / 500.0).clamp(0.0, 3.0), (ce_mean / 100.0).clamp(0.0, 2.0)
        ], dim=-1)  # (B, M, 5)
        spec_ctx = torch.cat([ad_e, ce_rbf, sc_num], dim=-1).unsqueeze(2).expand(B, M, P, -1)

        p_in = torch.cat([mz_f, nl_f, nl_soft, iso_feat, int_feats, spec_ctx], dim=-1)
        T = M * P
        p_tok = self.peak_in(p_in.reshape(B, T, -1))
        p_val = pv.reshape(B, T)
        p_itw = (it_sqrt * torch.pow(peak_mz.clamp_min(40.0) / 100.0, 0.375)).reshape(B, T) * p_val.float()
        p_tok = p_tok * p_val.unsqueeze(-1).float()

        for blk in self.spec_blocks:
            p_tok = blk(p_tok, p_val)
        p_tok = self.spec_norm(p_tok) * p_val.unsqueeze(-1).float()
        g_spec = (p_tok * p_itw.unsqueeze(-1)).sum(dim=1) / p_itw.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return p_tok, p_val, p_itw, g_spec, nl_obs

    def score_from_encoded(
        self,
        H_atom: torch.Tensor,       # (B, A, d)
        a_valid: torch.Tensor,      # (B, A) bool
        g_mol: torch.Tensor,        # (B, d)
        atom_phys: torch.Tensor,    # (B, A, 2)
        elem_present: torch.Tensor, # (B, N_ELEM)
        P_tok: torch.Tensor,        # (B, T, d)
        p_valid: torch.Tensor,      # (B, T) bool
        p_itw: torch.Tensor,        # (B, T) float32
        g_spec: torch.Tensor,       # (B, d)
        nl_obs: torch.Tensor,       # (B, N_NL)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bidirectional Peak<->Atom Cross-Attention -> (match_logit [B], mol_nl_prob [B, N_NL], aux_stats dict-free tensors)."""
        H0, P0 = H_atom, P_tok
        H, P = H_atom, P_tok
        for p2a, a2p in zip(self.p2a_blocks, self.a2p_blocks):
            P_next = p2a(P, H, a_valid, p_valid)   # Peak -> Atom (positive peak verification)
            H_next = a2p(H, P, p_valid, a_valid)   # Atom -> Peak (missing-peak negative evidence!)
            H, P = H_next, P_next

        # 1) Positive peak-verification score (intensity-weighted fraction of observed peaks explained!)
        p_exp_logit = self.peak_explain_head(torch.cat([P0, P], dim=-1)).squeeze(-1)  # (B, T)
        p_exp_prob = torch.sigmoid(p_exp_logit) * p_valid.float()
        pos_verif = (p_exp_prob * p_itw).sum(dim=1) / p_itw.sum(dim=1, keepdim=True).squeeze(-1).clamp_min(1e-6)
        pos_verif_mean = (p_exp_prob * p_valid.float()).sum(dim=1) / p_valid.float().sum(dim=1).clamp_min(1.0)

        # 2) Missing-peak negative evidence (labile candidate atoms unexplained by ANY observed peak!)
        a_miss_logit = self.atom_missing_head(torch.cat([H0, H], dim=-1)).squeeze(-1)  # (B, A)
        labile_w = torch.sigmoid(atom_phys[:, :, 1]) * a_valid.float()
        a_miss_prob = torch.sigmoid(a_miss_logit) * a_valid.float()
        neg_evid_labile = (a_miss_prob * labile_w).sum(dim=1) / labile_w.sum(dim=1).clamp_min(1e-6)
        neg_evid_all = (a_miss_prob * a_valid.float()).sum(dim=1) / a_valid.float().sum(dim=1).clamp_min(1.0)

        # 3) Neutral-loss feasibility & consistency (molecule predicts which 20 NLs it should produce,
        #    physically gated by whether the molecule actually contains the required heavy elements!)
        # nl_feas: (B, N_NL) == 1 iff all required elements for NL_k are present in molecule
        req = self.nl_elem_req  # (N_NL, N_ELEM)
        req_cnt = req.sum(dim=-1).clamp_min(1.0)  # (N_NL,)
        nl_feas = ((elem_present @ req.t()) >= (req_cnt.unsqueeze(0) - 0.5)).float()  # (B, N_NL)
        mol_nl_logit = self.mol_nl_head(g_mol)
        mol_nl_prob = torch.sigmoid(mol_nl_logit) * nl_feas  # (B, N_NL)
        nl_obs_bin = (nl_obs > 0.15).float()
        # Positive NL match + impossible-NL penalty (spectrum shows SO3/Cl/hexose loss that mol CANNOT make!)
        nl_agree = (mol_nl_prob * nl_obs).sum(dim=-1) / (nl_obs.sum(dim=-1).clamp_min(0.2))
        nl_imposs = ((1.0 - nl_feas) * nl_obs).sum(dim=-1)
        nl_missing = (mol_nl_prob * (1.0 - nl_obs_bin)).mean(dim=-1)

        # 4) Global bi-encoder cosine
        bi_cos = F.cosine_similarity(g_mol, g_spec, dim=-1)

        # Attention pooling over cross-attended tokens
        pw = self.peak_pool_w(P).squeeze(-1).masked_fill(~p_valid, -1e4)
        pw = torch.softmax(pw, dim=-1) * p_valid.float()
        p_sum = (P * pw.unsqueeze(-1)).sum(dim=1)

        aw = self.atom_pool_w(H).squeeze(-1).masked_fill(~a_valid, -1e4)
        aw = torch.softmax(aw, dim=-1) * a_valid.float()
        a_sum = (H * aw.unsqueeze(-1)).sum(dim=1)

        phys_scalars = torch.stack([
            pos_verif, pos_verif_mean, neg_evid_labile, neg_evid_all,
            nl_agree, nl_imposs, nl_missing, bi_cos,
        ], dim=-1)  # (B, 8)
        feat = torch.cat([p_sum, a_sum, p_sum * a_sum, (p_sum - a_sum).abs(), phys_scalars], dim=-1)
        logit = self.score_head(feat).squeeze(-1)  # (B,)
        return logit, mol_nl_prob, neg_evid_labile


if __name__ == "__main__":
    net = S36V13BiCrossXL()
    n_p = sum(p.numel() for p in net.parameters())
    print(f"S36V13BiCrossXL params = {n_p/1e6:.2f}M")
    B, A, E, M, P = 4, 32, 64, 6, 64
    ac = torch.zeros(B, A, 8, dtype=torch.long); ac[:, :, 0] = 1; ac[:, :3, 0] = 3
    an = torch.randn(B, A, 2)
    av = torch.ones(B, A, dtype=torch.bool)
    es = torch.randint(0, A, (B, E)); ed = torch.randint(0, A, (B, E))
    ec = torch.zeros(B, E, 3, dtype=torch.long); ecost = torch.rand(B, E); ev = torch.ones(B, E, dtype=torch.bool)
    pmz = torch.rand(B, M, P) * 300.0 + 50.0; pit = torch.rand(B, M, P)
    pv = torch.ones(B, M, P, dtype=torch.bool); prec = torch.full((B, M), 400.0)
    aid = torch.ones(B, M, dtype=torch.long); ce = torch.full((B, M), 30.0); cek = torch.ones(B, M)
    pol = torch.ones(B, M); tims = torch.ones(B, M); sv = torch.ones(B, M, dtype=torch.bool)
    H, gm, ap, ep = net.encode_graphs(ac, an, av, es, ed, ec, ecost, ev)
    Pt, pval, pitw, gs, nlo = net.encode_spectra(pmz, pit, pv, prec, aid, ce, cek, pol, tims, sv)
    logit, nl_p, neg_e = net.score_from_encoded(H, av, gm, ap, ep, Pt, pval, pitw, gs, nlo)
    loss = logit.sum() + nl_p.sum()
    loss.backward()
    assert torch.isfinite(logit).all() and torch.isfinite(nl_p).all()
    print(f"[SMOKE PASS] logit={logit.detach().tolist()} nl_p_shape={tuple(nl_p.shape)}")
