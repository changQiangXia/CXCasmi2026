#!/usr/bin/env python3
"""`S19-H1P`: Next-Gen Physics-Guided Dual-Encoder Spectrum Model (`29-Adduct + float64 3.9mDa + P×P Pair-Bias + BPI Quality Gate + Multi-Lib GRL + 4,263-bit Multi-FP`).

Designed jointly by Claude × Codex (`documents/casmi26-codex-next-candidate-incubation-design-20261206.md`):
  1. 29-adduct canonical vocabulary + alias normalization (99.962% train coverage, 100% test coverage;
     fixes the 18.49% train & 31 test `[M+CH2O2-H]-` zero-mapping blind spot of `long/v80/v1`).
  2. Strict `float64` exact mass-defect & 6-base natural-product Kendrick phase pre-computation
     (`CH2, O, H2O, H2, C2H2O, C6H10O5`) + Nitrogen-rule parity + ultra-high-res Fourier up to
     `k=256` (~3.9 mDa resolution) with ZERO float32/FP16 phase wraparound corruption.
  3. Precursor-above `M+1 (13C)` / `M+2 (34S/37Cl/13C2)` isotope extraction BEFORE peak filtering,
     full stepped-CE vector `[ce_min, ce_mean, ce_max, ce_span, is_stepped]`, `log10(BPI)`, and
     2-stage physics peak curation (3 mDa weak-shoulder suppression + high-m/z backbone preservation).
  4. Evoformer-style `P × P` pairwise exact mass-difference 2D attention bias inside a 4-layer,
     8-head, `d=256` Pre-LN Peak Transformer (12 key cascade neutral-loss RBFs + fine `log1p(|Δm|)`).
  5. Learned BPI-conditioned Multi-Spectrum Quality Gate (`spec_quality_head`, replacing uniform mean)
     + Training-only Multi-Library & Instrument GRL (`domain_disc`, curing timsTOF/Enveda-180 shortcuts).
  6. 4,263-bit Multi-FP molecule tower (`Morgan-2 2048 + Morgan-3 1024 + RDKit Path 1024 + MACCS 167`)
     + Multi-FP BCE + 11-dim Elemental Formula/RDBE auxiliary head.
"""
from __future__ import annotations

import ast
import json
import math
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# 29-adduct canonical vocabulary covering 99.962% of train.parquet and 100% of test.parquet
ADDUCTS_29: tuple[str, ...] = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+CH2O2-H]-",
    "[M+C2H4O2-H]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+H-NH3]+",
    "[M-H-H2O]-",
    "[M-H-CO2]-",
    "[2M+H]+",
    "[2M+Na]+",
    "[2M+NH4]+",
    "[2M+K]+",
    "[2M-H]-",
    "[2M+CH2O2-H]-",
    "[2M+C2H4O2-H]-",
    "[M+2H]2+",
    "[M-2H]2-",
    "[M+H+Na]2+",
    "[M+CH3OH+H]+",
    "[M+ACN+H]+",
    "[M+ACN+Na]+",
    "[M+Br]-",
    "[M]+",
    "[M]-",
)

ADDUCT_ALIASES: dict[str, str] = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+HCOOH-H]-": "[M+CH2O2-H]-",
    "[M+Ac-H]-": "[M+C2H4O2-H]-",
    "[M+CH3COO]-": "[M+C2H4O2-H]-",
    "[M+HAc-H]-": "[M+C2H4O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
    "[M-NH3+H]+": "[M+H-NH3]+",
    "[M-H2O-H]-": "[M-H-H2O]-",
    "[M-CO2-H]-": "[M-H-CO2]-",
    "[2M+FA-H]-": "[2M+CH2O2-H]-",
    "[2M+Ac-H]-": "[2M+C2H4O2-H]-",
    "[M+H+CH3CN]+": "[M+ACN+H]+",
    "[M+Na+CH3CN]+": "[M+ACN+Na]+",
    "M+H": "[M+H]+",
    "M-H": "[M-H]-",
    "M+Na": "[M+Na]+",
    "M+NH4": "[M+NH4]+",
}

_ADDUCT_TO_IX: dict[str, int] = {a: i + 1 for i, a in enumerate(ADDUCTS_29)}
N_ADDUCT_VOCAB = len(ADDUCTS_29) + 1  # 0 = UNKNOWN, 1..29 = ADDUCTS_29

# 6-base natural-product Kendrick scaling ratios (computed strictly in float64!)
_KENDRICK_RATIOS_F64: tuple[float, ...] = (
    14.0 / 14.0156500642,    # CH2 (lipids / acyl / terpenoid chains)
    16.0 / 15.9949146196,    # O (hydroxylation / oxidation series)
    18.0 / 18.0105646840,    # H2O (dehydration series)
    2.0 / 2.0156500642,      # H2 (unsaturation / RDBE series)
    42.0 / 42.0105646840,    # C2H2O (acetylation / polyketide series)
    162.0 / 162.0528234200,  # C6H10O5 (hexoside / glycoside series)
)

# 23 curated MS2Analyzer direct precursor neutral losses (exact monoisotopic masses)
DIRECT_NL_MASSES: tuple[float, ...] = (
    15.023475,   # CH3 radical
    17.026549,   # NH3
    18.010565,   # H2O
    26.015650,   # C2H2
    27.994915,   # CO
    28.031300,   # C2H4
    30.010565,   # CH2O
    32.026215,   # CH3OH
    35.976678,   # HCl
    36.021129,   # 2*H2O
    42.010565,   # C2H2O (ketene / acetyl)
    42.046950,   # C3H6
    43.989829,   # CO2
    46.005479,   # HCOOH (formic acid!)
    56.062600,   # C4H8
    60.021129,   # C2H4O2 (acetic acid)
    68.062600,   # C5H8 (isoprene)
    79.956815,   # SO3 (sulfate!)
    79.966331,   # HPO3 (phosphate!)
    97.976895,   # H3PO4
    132.042259,  # C5H8O4 (pentose)
    146.057909,  # C6H10O4 (deoxyhexose)
    162.052823,  # C6H10O5 (hexose)
)

# 12 key cascade neutral losses for Evoformer-style P x P pairwise attention bias
PAIR_NL_MASSES: tuple[float, ...] = (
    2.015650,    # H2
    14.015650,   # CH2
    17.026549,   # NH3
    18.010565,   # H2O
    27.994915,   # CO
    32.026215,   # CH3OH
    42.010565,   # C2H2O
    43.989829,   # CO2
    46.005479,   # HCOOH
    79.956815,   # SO3
    132.042259,  # pentose
    162.052823,  # hexose
)

MULTI_FP_BITS = 4263  # 2048 Morgan-2 + 1024 Morgan-3 + 1024 RDKit Path + 167 MACCS
PEAK_RAW_DIM = 14     # [mz/1000, sqrt_it, log_it, nl/1000, md_mz, md_nl, kmd_0..5, n_parity, raw_mz_exact_f32]
META_DIM = 18         # rich spectrum metadata incl. stepped-CE, BPI, M+1/M+2, prec mass defect
FORMULA_DIM = 11      # [C, H, N, O, S, P, F, Cl, Br, RDBE, heavy_atoms]
_FORMULA_ELEMENTS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br")
_FORMULA_SCALES = np.array([40.0, 80.0, 10.0, 15.0, 4.0, 3.0, 6.0, 4.0, 3.0, 20.0, 50.0], dtype=np.float32)


def parse_formula_targets_11(formula: str) -> np.ndarray:
    """Parse molecular formula string into scaled 11-dim `[C,H,N,O,S,P,F,Cl,Br,RDBE,heavy]` target."""
    import re
    counts: dict[str, int] = {}
    for el, num in re.findall(r"([A-Z][a-z]?)(\d*)", str(formula or "")):
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
    c = float(counts.get("C", 0))
    h = float(counts.get("H", 0))
    n = float(counts.get("N", 0))
    o = float(counts.get("O", 0))
    s = float(counts.get("S", 0))
    p = float(counts.get("P", 0))
    f = float(counts.get("F", 0))
    cl = float(counts.get("Cl", 0))
    br = float(counts.get("Br", 0))
    i_cnt = float(counts.get("I", 0))
    hal = f + cl + br + i_cnt
    rdbe = max(0.0, c - 0.5 * (h + hal) + 0.5 * (n + p) + 1.0)
    heavy = float(sum(v for k, v in counts.items() if k != "H"))
    raw = np.array([c, h, n, o, s, p, f, cl, br, rdbe, heavy], dtype=np.float32)
    return np.clip(raw / _FORMULA_SCALES, 0.0, 3.0)


def build_peak_tensor_from_raw_f64(
    mz_f64: torch.Tensor,
    it_f32: torch.Tensor,
    prec_f64: torch.Tensor,
    lengths: torch.Tensor,
    *,
    augment: bool = False,
) -> torch.Tensor:
    """Exact float64 GPU peak featurizer matching `featurize_spectrum_s19` bit-for-bit, with physics-safe training aug."""
    with torch.amp.autocast("cuda", enabled=False):
        B, P = mz_f64.shape
        device = mz_f64.device
        valid = torch.arange(P, device=device).unsqueeze(0) < lengths.unsqueeze(1)  # (B, P)
        mz = mz_f64.to(torch.float64)
        it = it_f32.to(torch.float32).clamp_min(0.0) * valid.float()
        prec = prec_f64.to(torch.float64).unsqueeze(1)  # (B, 1)

        if augment:
            # 1. Intensity jitter (matching long's 0.08 log-normal jitter)
            it = (it * torch.exp(0.08 * torch.randn_like(it))).clamp_min(0.0) * valid.float()
            # 2. Gentle non-base-peak dropout (5% chance, never drop top-3 peaks)
            it_max = it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
            non_top = (it < 0.35 * it_max) & valid
            drop = (torch.rand_like(it) < 0.05) & non_top
            it = it.masked_fill(drop, 0.0)
            # 3. Micro m/z calibration jitter (sigma = 0.4 mDa in float64 -> simulates TOF/Orbitrap drift safely!)
            mz = (mz + (0.0004 * torch.randn((B, P), device=device, dtype=torch.float64))) * valid.to(torch.float64)

        it_n = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-12)
        nl_f64 = prec - mz
        md_mz = mz - torch.round(mz)
        md_nl = nl_f64 - torch.round(nl_f64)
        k_ratios = torch.tensor(_KENDRICK_RATIOS_F64, device=device, dtype=torch.float64).view(1, 1, 6)
        k_scaled = mz.unsqueeze(-1) * k_ratios
        kmds = k_scaled - torch.round(k_scaled)  # (B, P, 6)
        n_parity = ((torch.round(mz).to(torch.int64) & 1).to(torch.float32) * 2.0 - 1.0)

        vf = valid.float()
        out = torch.cat(
            [
                (mz / 1000.0).float().unsqueeze(-1),
                torch.sqrt(it_n).unsqueeze(-1),
                (torch.log1p(100.0 * it_n) / math.log(101.0)).unsqueeze(-1),
                (nl_f64 / 1000.0).float().unsqueeze(-1),
                md_mz.float().unsqueeze(-1),
                md_nl.float().unsqueeze(-1),
                kmds.float(),
                n_parity.unsqueeze(-1),
                mz.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        return out * vf.unsqueeze(-1)


def canonical_adduct_29(adduct: Any) -> str:
    s = str(adduct or "").strip()
    return ADDUCT_ALIASES.get(s, s)


def adduct_to_ix_29(adduct: Any) -> int:
    return _ADDUCT_TO_IX.get(canonical_adduct_29(adduct), 0)


def _as_f64_1d(x: Any) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.float64)
    if isinstance(x, str):
        s = x.strip()
        if not s or s.lower() in ("none", "nan"):
            return np.zeros(0, dtype=np.float64)
        try:
            x = json.loads(s)
        except Exception:
            try:
                x = ast.literal_eval(s)
            except Exception:
                x = [float(t) for t in s.replace(",", " ").split() if t]
    return np.atleast_1d(np.asarray(x, dtype=np.float64)).reshape(-1)


def _frac_centered_f64(x: np.ndarray | float) -> np.ndarray | float:
    """Exact fractional mass defect in [-0.5, +0.5] computed strictly in float64."""
    return x - np.round(x)


def extract_raw_peaks_and_meta_s19(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    adduct: Any,
    ionization_mode: Any,
    collision_energy_ev: Any,
    base_peak_intensity: float | None = None,
    *,
    max_peaks: int = 96,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, int]:
    """Single source of truth for S19-H1P peak curation + metadata extraction.
    Returns `(mz_f64 [max_peaks], it_f32 [max_peaks], n_out, meta [18], adduct_ix)`.
    """
    mz_raw = _as_f64_1d(mzs)
    it_raw = _as_f64_1d(intensities)
    prec = float(precursor_mz) if math.isfinite(float(precursor_mz)) else 0.0

    # 1. Extract precursor-above M+1/M+2 isotope signals in float64 BEFORE peak filtering!
    valid_all = np.isfinite(mz_raw) & np.isfinite(it_raw) & (mz_raw > 0.0) & (it_raw > 0.0)
    mz_v = mz_raw[valid_all]
    it_v = it_raw[valid_all]
    n_peaks_raw = len(mz_v)

    has_m1 = m1_ratio = has_m2 = m2_ratio = m2_heavy = 0.0
    if n_peaks_raw > 0 and prec > 20.0:
        it_norm_all = it_v / max(float(it_v.max()), 1e-12)
        p0_m = np.abs(mz_v - prec) <= 0.025
        if np.any(p0_m):
            i0 = float(it_norm_all[p0_m].max())
            if i0 >= 0.03:
                m1_m = np.abs(mz_v - (prec + 1.00335)) <= 0.015
                if np.any(m1_m):
                    r1 = float(it_norm_all[m1_m].max()) / i0
                    if 0.001 <= r1 <= 0.85:
                        has_m1 = 1.0
                        m1_ratio = min(r1, 0.85)
                m2_m = (mz_v >= prec + 1.985) & (mz_v <= prec + 2.018)
                if np.any(m2_m):
                    j2 = int(np.argmax(it_norm_all[m2_m]))
                    r2 = float(it_norm_all[m2_m][j2]) / i0
                    dm2 = float(mz_v[m2_m][j2]) - prec
                    if 0.001 <= r2 <= 1.25:
                        has_m2 = 1.0
                        m2_ratio = min(r2, 1.25)
                        if dm2 < 2.001 and r2 >= 0.03:
                            m2_heavy = 1.0

    # 2. Filter to valid MS2 peak window (<= prec + 0.5) & 3 mDa weak-shoulder suppression
    keep = (mz_v <= prec + 0.5) if prec > 20.0 else np.ones(n_peaks_raw, dtype=bool)
    mz = mz_v[keep]
    it = it_v[keep]
    if len(mz) == 0 and n_peaks_raw > 0:
        mz, it = mz_v, it_v

    if len(mz) > 1:
        o = np.argsort(mz, kind="stable")
        mz, it = mz[o], it[o]
        # Suppress weak ringing shoulders (<3 mDa from a >=20x stronger peak) while keeping dual-strong doublets!
        keep_sh = np.ones(len(mz), dtype=bool)
        dm = np.diff(mz)
        close_idx = np.where(dm < 0.003)[0]
        for idx in close_idx:
            if it[idx] < 0.05 * it[idx + 1]:
                keep_sh[idx] = False
            elif it[idx + 1] < 0.05 * it[idx]:
                keep_sh[idx + 1] = False
        mz, it = mz[keep_sh], it[keep_sh]

    # 3. Stratified peak retention: Top-72 by intensity + up to 24 high-m/z backbone peaks (>=0.002 rel_int)
    n_out = len(mz)
    if n_out > max_peaks:
        it_max = max(float(it.max()), 1e-12)
        n_top = min(72, max_peaks)
        top_ix = np.argsort(-it, kind="stable")[:n_top]
        top_set = set(top_ix.tolist())
        rem_budget = max_peaks - n_top
        rem_ix = [i for i in range(n_out) if (i not in top_set) and (it[i] >= 0.002 * it_max)]
        if len(rem_ix) > rem_budget:
            rem_ix.sort(key=lambda i: (-mz[i], -it[i]))
            rem_ix = rem_ix[:rem_budget]
        elif len(rem_ix) < rem_budget:
            used = top_set | set(rem_ix)
            rest = [i for i in np.argsort(-it, kind="stable") if int(i) not in used]
            rem_ix.extend(int(i) for i in rest[: (rem_budget - len(rem_ix))])
        sel = np.array(sorted(list(top_set) + rem_ix), dtype=np.int64)
        mz, it = mz[sel], it[sel]
        n_out = len(mz)
    elif n_out > 0:
        o = np.argsort(mz, kind="stable")
        mz, it = mz[o], it[o]

    mz_pad = np.zeros(max_peaks, dtype=np.float64)
    it_pad = np.zeros(max_peaks, dtype=np.float32)
    if n_out > 0:
        it_n = it / max(float(it.max()), 1e-12)
        mz_pad[:n_out] = mz
        it_pad[:n_out] = it_n.astype(np.float32)

    # 4. Rich metadata vector (18 dims)
    ce_arr = _as_f64_1d(collision_energy_ev)
    ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0) & (ce_arr <= 500.0)]
    if len(ce_arr) > 0:
        ce_min = float(ce_arr.min()) / 100.0
        ce_mean = float(ce_arr.mean()) / 100.0
        ce_max = float(ce_arr.max()) / 100.0
        ce_span = (float(ce_arr.max()) - float(ce_arr.min())) / 100.0
        is_stepped = 1.0 if len(ce_arr) > 1 else 0.0
        ce_known = 1.0
    else:
        ce_min = ce_mean = ce_max = ce_span = is_stepped = ce_known = 0.0

    ms = str(ionization_mode or "").strip().lower()
    ad_s = canonical_adduct_29(adduct)
    if ms in ("positive", "pos", "1", "+"):
        pol = 1.0
    elif ms in ("negative", "neg", "-1", "-"):
        pol = -1.0
    else:
        pol = 1.0 if ad_s.endswith("+") else (-1.0 if ad_s.endswith("-") else 0.0)

    bpi_v = float(base_peak_intensity) if (base_peak_intensity is not None and math.isfinite(float(base_peak_intensity)) and float(base_peak_intensity) > 0.0) else 0.0
    bpi_valid = 1.0 if bpi_v > 0.0 else 0.0
    log10_bpi = math.log10(bpi_v) / 8.0 if bpi_v > 0.0 else 0.0

    prec_md = float(_frac_centered_f64(prec)) if prec > 0.0 else 0.0
    prec_kmd = float(_frac_centered_f64(prec * _KENDRICK_RATIOS_F64[0])) if prec > 0.0 else 0.0

    meta = np.array(
        [
            prec / 1000.0,
            ce_min,
            ce_mean,
            ce_max,
            ce_span,
            is_stepped,
            ce_known,
            pol,
            log10_bpi,
            bpi_valid,
            math.log1p(n_peaks_raw) / 8.0,
            has_m1,
            m1_ratio,
            has_m2,
            m2_ratio,
            m2_heavy,
            prec_md,
            prec_kmd,
        ],
        dtype=np.float32,
    )
    return mz_pad, it_pad, int(n_out), meta, adduct_to_ix_29(ad_s)


def featurize_spectrum_s19(
    mzs: Any,
    intensities: Any,
    precursor_mz: float,
    adduct: Any,
    ionization_mode: Any,
    collision_energy_ev: Any,
    base_peak_intensity: float | None = None,
    *,
    max_peaks: int = 96,
) -> tuple[np.ndarray, int, np.ndarray, int]:
    """Extract float64-exact physics peak tensor `(max_peaks, 14)`, valid length, `meta (18,)`, `adduct_ix`."""
    mz_pad, it_pad, n_out, meta, aix = extract_raw_peaks_and_meta_s19(
        mzs, intensities, precursor_mz, adduct, ionization_mode, collision_energy_ev, base_peak_intensity, max_peaks=max_peaks
    )
    prec = float(precursor_mz) if math.isfinite(float(precursor_mz)) else 0.0
    out = np.zeros((max_peaks, PEAK_RAW_DIM), dtype=np.float32)
    if n_out > 0:
        mz = mz_pad[:n_out]
        it_n = it_pad[:n_out].astype(np.float64)
        nl_f64 = prec - mz
        md_mz = _frac_centered_f64(mz)
        md_nl = _frac_centered_f64(nl_f64)
        kmds = [_frac_centered_f64(mz * r) for r in _KENDRICK_RATIOS_F64]
        n_parity = (np.round(mz).astype(np.int64) & 1).astype(np.float64) * 2.0 - 1.0
        feats = np.stack(
            [
                mz / 1000.0,
                np.sqrt(it_n),
                np.log1p(100.0 * it_n) / math.log(101.0),
                nl_f64 / 1000.0,
                md_mz,
                md_nl,
                kmds[0],
                kmds[1],
                kmds[2],
                kmds[3],
                kmds[4],
                kmds[5],
                n_parity,
                mz,
            ],
            axis=1,
        )
        out[:n_out] = feats.astype(np.float32)
    return out, int(n_out), meta, aix


def compute_multi_fp_4263(smiles: str) -> np.ndarray | None:
    """Compute canonical 4,263-bit Multi-FP: Morgan-2(2048) + Morgan-3(1024) + RDKitPath(1024) + MACCS(167)."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    except Exception:
        pass
    fp_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(mol)
    fp_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024).GetFingerprintAsNumPy(mol)
    fp_rd = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=1024).GetFingerprintAsNumPy(mol)
    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    fp_mc = np.zeros(167, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(maccs_bv, fp_mc)
    return np.concatenate([fp_m2, fp_m3, fp_rd, fp_mc]).astype(np.uint8)


class _FastMultiFPBuilder:
    """Reusable RDKit generator cache for fast worker-process Multi-FP computation."""

    def __init__(self) -> None:
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.Chem.MolStandardize import rdMolStandardize

        self.g_m2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        self.g_m3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024)
        self.g_rd = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=1024)
        self.te = rdMolStandardize.TautomerEnumerator()

    def build(self, smiles: str, *, canonicalize_tautomer: bool = False) -> np.ndarray | None:
        from rdkit import Chem, DataStructs
        from rdkit.Chem import MACCSkeys

        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        if canonicalize_tautomer:
            try:
                mol = self.te.Canonicalize(mol)
            except Exception:
                pass
        fp_m2 = self.g_m2.GetFingerprintAsNumPy(mol)
        fp_m3 = self.g_m3.GetFingerprintAsNumPy(mol)
        fp_rd = self.g_rd.GetFingerprintAsNumPy(mol)
        maccs_bv = MACCSkeys.GenMACCSKeys(mol)
        fp_mc = np.zeros(167, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(maccs_bv, fp_mc)
        return np.concatenate([fp_m2, fp_m3, fp_rd, fp_mc]).astype(np.uint8)


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lam: float):
        ctx.lam = float(lam)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lam * grad_output, None


def grad_reverse(x: torch.Tensor, lam: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lam)


class PairBiasTransformerLayer(nn.Module):
    """Pre-LN Transformer Encoder Layer with Evoformer-style additive 2D pair attention bias `(B, H, L, L)`."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor, key_pad_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D), attn_bias: (B, H, L, L), key_pad_mask: (B, L) True=pad
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, dh)
        # Build combined additive mask for Flash/SDPA (keeping exact float32 precision for softmax!)
        bias = attn_bias.to(q.dtype)
        bias = bias.masked_fill(key_pad_mask[:, None, None, :], -1e4)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=bias, dropout_p=(self.drop.p if self.training else 0.0)
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.drop(self.proj(out))
        x = x + self.ff(self.norm2(x))
        return x


class S19H1PModel(nn.Module):
    """S19-H1P Physics Dual-Encoder (`29-adduct`, `float64 3.9mDa`, `P×P Pair-Bias`, `BPI Quality Gate`, `GRL`, `4263-bit Multi-FP`)."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        d = int(cfg.get("width", 256))
        heads = int(cfg.get("heads", 8))
        layers = int(cfg.get("layers", 4))
        emb = int(cfg.get("embedding", 256))
        fp_bits = int(cfg.get("fp_bits", MULTI_FP_BITS))
        dropout = float(cfg.get("dropout", 0.1))
        n_domains = int(cfg.get("n_domains", 16))

        # Exact float32 non-persistent physics buffers (NEVER quantized to FP16!)
        self.register_buffer("macro_freq", (2.0 ** torch.arange(8, dtype=torch.float32)) * math.pi, persistent=False)
        self.register_buffer("md_freq", (2.0 ** torch.arange(9, dtype=torch.float32)) * (2.0 * math.pi), persistent=False)  # 1..256 -> 3.9 mDa!
        self.register_buffer("direct_nl", torch.tensor(DIRECT_NL_MASSES, dtype=torch.float32), persistent=False)
        self.register_buffer("pair_nl", torch.tensor(PAIR_NL_MASSES, dtype=torch.float32), persistent=False)

        # Peak physics feature dimension:
        #   base (13: excluding slot 13 raw_mz) + macro_sin/cos (2*8*2=32) + md_sin/cos (2*9*2=36)
        #   + 6 Kendrick sin/cos (12) + 23 direct NL RBFs (23) = 116 dims!
        self.peak_in = nn.Sequential(
            nn.Linear(116, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.meta_in = nn.Sequential(
            nn.Linear(META_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.adduct_emb = nn.Embedding(N_ADDUCT_VOCAB, d)
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, d))

        # Evoformer-style P x P pairwise mass-difference bias: 12 cascade NL RBFs + log1p(|dm|/10) = 13 -> 32 -> n_heads
        self.pair_bias_proj = nn.Sequential(
            nn.Linear(len(PAIR_NL_MASSES) + 1, 32),
            nn.GELU(),
            nn.Linear(32, heads, bias=False),
        )
        nn.init.zeros_(self.pair_bias_proj[-1].weight)  # zero-init so training starts clean and activates smoothly!

        self.layers = nn.ModuleList([PairBiasTransformerLayer(d, heads, d * 4, dropout) for _ in range(layers)])
        self.s_norm = nn.LayerNorm(d)
        self.s_attn_pool = nn.Linear(d, 1)
        self.s_pool_merge = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())

        # Spectrum output heads
        self.spec_proj = nn.Linear(d, emb)
        self.fp_head = nn.Linear(d, fp_bits)
        self.formula_head = nn.Linear(d, FORMULA_DIM)
        # Learned BPI+CE+Polarity-conditioned spectrum quality gate (bounded in [-3, +3])
        self.spec_quality_head = nn.Sequential(
            nn.Linear(d + 5, d // 4),
            nn.GELU(),
            nn.Linear(d // 4, 1),
        )
        nn.init.zeros_(self.spec_quality_head[-1].weight)
        nn.init.zeros_(self.spec_quality_head[-1].bias)

        # Training-only Multi-Library + Instrument GRL discriminator
        self.domain_disc = nn.Sequential(
            nn.Linear(emb, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, n_domains),
        )
        self.inst_disc = nn.Sequential(
            nn.Linear(emb, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        # 4,263-bit Multi-FP Molecule Tower (residual MLP)
        self.mol_in = nn.Sequential(
            nn.Linear(fp_bits, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(768, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, emb),
        )

    def _build_physics_and_pair_bias(
        self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact float32 peak physics features `(B, P, 116)` and 2D pair bias `(B, H, P+1, P+1)`."""
        with torch.amp.autocast("cuda", enabled=False):
            xf = x.float()
            B, P, _ = xf.shape
            mz_norm = xf[:, :, 0:1]
            nl_norm = xf[:, :, 3:4]
            md_mz = xf[:, :, 4:5]
            md_nl = xf[:, :, 5:6]
            kmd = xf[:, :, 6:12]      # (B, P, 6)
            raw_mz = xf[:, :, 13]     # (B, P) exact m/z
            prec_mz = (meta.float()[:, 0:1]) * 1000.0  # (B, 1)
            obs_nl = (prec_mz - raw_mz).clamp_min(0.0) # (B, P)

            # Macro Fourier (mz/1000, nl/1000)
            a_mac = torch.cat([mz_norm, nl_norm], dim=-1).unsqueeze(-1) * self.macro_freq  # (B, P, 2, 8)
            f_mac = torch.cat([a_mac.sin().flatten(2), a_mac.cos().flatten(2)], dim=-1)    # (B, P, 32)

            # Ultra-high-res 3.9 mDa Mass-Defect Fourier on float64-centered md_mz, md_nl
            a_md = torch.cat([md_mz, md_nl], dim=-1).unsqueeze(-1) * self.md_freq          # (B, P, 2, 9)
            f_md = torch.cat([a_md.sin().flatten(2), a_md.cos().flatten(2)], dim=-1)       # (B, P, 36)

            # 6-base Kendrick phase sin/cos (12 dims)
            a_kmd = kmd * (2.0 * math.pi)
            f_kmd = torch.cat([a_kmd.sin(), a_kmd.cos()], dim=-1)                          # (B, P, 12)

            # 23 direct precursor neutral-loss RBFs (sigma = 6 mDa = 0.006 Da)
            d_nl = (obs_nl.unsqueeze(-1) - self.direct_nl.view(1, 1, -1)) / 0.006
            f_dnl = torch.exp((-0.5 * d_nl * d_nl).clamp_min(-25.0))                       # (B, P, 23)

            p_feat = torch.cat([xf[:, :, :13], f_mac, f_md, f_kmd, f_dnl], dim=-1)        # (B, P, 116)

            # Evoformer-style P x P pairwise mass-difference features (B, P, P, 13) -> (B, H, P+1, P+1)
            dm = (raw_mz.unsqueeze(2) - raw_mz.unsqueeze(1)).abs()                         # (B, P, P)
            # Zero out self-pairs and invalid/padded peaks cleanly
            valid_p = torch.arange(P, device=xf.device).unsqueeze(0) < lengths.unsqueeze(1) # (B, P)
            pair_ok = (valid_p.unsqueeze(2) & valid_p.unsqueeze(1)).float()                # (B, P, P)
            d_pair = (dm.unsqueeze(-1) - self.pair_nl.view(1, 1, 1, -1)) / 0.008           # sigma = 8 mDa
            rbf_pair = torch.exp((-0.5 * d_pair * d_pair).clamp_min(-25.0))                # (B, P, P, 12)
            log_dm = torch.log1p(dm / 10.0).unsqueeze(-1)                                  # (B, P, P, 1)
            pair_feat = torch.cat([rbf_pair, log_dm], dim=-1) * pair_ok.unsqueeze(-1)      # (B, P, P, 13)
            # Project to (B, H, P, P) and pad CLS row/col with 0
            pb_pp = self.pair_bias_proj(pair_feat).permute(0, 3, 1, 2).contiguous()        # (B, H, P, P)
            H = pb_pp.shape[1]
            pb_full = torch.zeros((B, H, P + 1, P + 1), dtype=torch.float32, device=xf.device)
            pb_full[:, :, 1:, 1:] = pb_pp
        return p_feat, pb_full

    def encode_spectra_full(
        self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(z_spec [B, E], fp_logits [B, F], formula_pred [B, 11], quality_logit [B])`."""
        p_feat, pb_full = self._build_physics_and_pair_bias(x, lengths, meta)
        tokens = self.peak_in(p_feat)
        cls = (
            self.cls_tok.expand(x.shape[0], -1, -1)
            + self.meta_in(meta).unsqueeze(1)
            + self.adduct_emb(adduct.clamp(0, N_ADDUCT_VOCAB - 1)).unsqueeze(1)
        )
        tokens = torch.cat([cls, tokens], dim=1)  # (B, P+1, D)
        pad_mask = torch.arange(x.shape[1] + 1, device=x.device).unsqueeze(0) > lengths.unsqueeze(1)

        h = tokens
        for blk in self.layers:
            h = blk(h, pb_full, pad_mask)
        h = self.s_norm(h)
        h_cls = h[:, 0]
        h_peaks = h[:, 1:]
        peak_pad = pad_mask[:, 1:]

        pl = self.s_attn_pool(h_peaks).squeeze(-1).masked_fill(peak_pad, -1e4)
        pw = torch.softmax(pl, dim=-1)
        has_p = (lengths > 0).float().unsqueeze(-1)
        h_pool = torch.bmm(pw.unsqueeze(1), h_peaks).squeeze(1) * has_p
        h_s = self.s_pool_merge(torch.cat([h_cls, h_pool], dim=-1))

        z_spec = F.normalize(self.spec_proj(h_s).float(), dim=-1)
        fp_logits = self.fp_head(h_s).float()
        form_pred = self.formula_head(h_s).float()
        # Quality gate explicitly sees [log10_bpi, bpi_valid, n_peaks_raw_log, is_stepped_ce, pol]!
        q_in = torch.cat([h_s, meta[:, [8, 9, 10, 5, 7]]], dim=-1)
        q_logit = 3.0 * torch.tanh(self.spec_quality_head(q_in).squeeze(-1).float() / 3.0)
        return z_spec, fp_logits, form_pred, q_logit

    def encode_spectra(
        self, x: torch.Tensor, lengths: torch.Tensor, meta: torch.Tensor, adduct: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop-in compatible interface matching `SpectrumCandidateModel.encode_spectra`."""
        z_spec, fp_logits, _, _ = self.encode_spectra_full(x, lengths, meta, adduct)
        return z_spec, fp_logits

    def encode_molecules(self, fp: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mol_in(fp).float(), dim=-1)

    def predict_domains_grl(self, z_spec: torch.Tensor, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
        z_rev = grad_reverse(z_spec, lam)
        return self.domain_disc(z_rev), self.inst_disc(z_rev).squeeze(-1)


def pool_molecule_spectra_quality(
    z_spec: torch.Tensor,
    fp_logits: torch.Tensor,
    q_logit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quality-gated multi-spectrum pooling for a single molecule's `(M, ...)` spectra."""
    w = torch.softmax(q_logit.float(), dim=0)  # (M,)
    z_bag = F.normalize((w.unsqueeze(-1) * z_spec.float()).sum(dim=0), dim=-1)
    fp_bag = (w.unsqueeze(-1) * fp_logits.float()).sum(dim=0)
    return z_bag, fp_bag, w
