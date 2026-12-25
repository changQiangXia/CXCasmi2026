#!/usr/bin/env python3
"""Pure-Physics MS/MS & Chemistry Plugin Treasure Engine (T1 + T2 + T3 + T4).

100% Zero-NIST, 0 learned parameters, 0 training-set leakage (`bias_gap = 0.0000`),
strictly offline RDKit + Numba + NumPy.

Components (pre-registered with Codex Round-1):
  - T3 (Keep #1): Pure-physics bond cleavage + spectral coverage:
      * MAGMa-v2 (`jnliang/magma_v2_kit.py`: 3-bond + ring cuts + BDE + ppm-Gauss + density cal)
      * MetFrag-lite (`sid0sid/frag_rescore.py`: Numba 0.005 Da strict tol, adduct-aware carriers)
      * Spectral Coverage (`mass-spectrometry/skills/spectral_coverage`: intensity & count coverage)
      * Converted to within-(query, formula, spectrum) percentile ranks:
            P_{qjc} = mean(r_magma, r_metfrag, r_cov)
        and condition-balanced across distinct (polarity, adduct, ce_bin) groups.
  - T1 (Keep #2): MS2Analyzer Table S-1 (30 curated closed-shell neutral losses + plant-NP
      isobaric conjugates: Hexose vs Caffeoyl, Rhamnose vs p-Coumaroyl, Glucuronide vs Feruloyl,
      SO3 vs HPO3) x prespecified RDKit SMARTS gates g_{ck} in {0, 1}:
            A_{qc} = sum_k w_k o_{qk} g_{ck} / (eps + sum_k w_k o_{qk})
            R_{qc} = sum_{k in D} w_k o_{qk} (1 - g_{ck}) / (eps + sum_{k in D} w_k o_{qk})
      Both centered within same-formula pool; NEVER uses g_{ck} alone without spectrum o_{qk}.
  - T2 (Keep #3, Gate Only): Chemistry Plugin ESI Polarity x Ionizability Consistency
      (`cheminformatics_core/standardize_physiological_ionization.py` + `protonate_ligands.py`):
            I_{qc} = z_neg * log(1 + min(a_c, 4)) + z_pos * log(1 + min(b_c, 4))
      Centered within same-formula pool (tested via polarity-label permutation null).
  - T4 (Keep-Lite #4): `swx7ppj` Multi-Spectrum Acquisition-Condition Adjudication (E1):
      Groups spectra by (polarity, adduct, ce_bin_10eV); each condition casts 1 median vote
      between candidate pair (c1, c2). Requires >=2 distinct conditions & win_frac >= 2/3.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from scipy.stats import rankdata

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
_JN_DIR = ROOT / "experiments/public_treasure_hunt_1208/datasets/jnliang__casmi26-scorers-training-code"
_FR_DIR = ROOT / "experiments/public_treasure_hunt_1208/datasets/sid0sid_frag/analog_src"
if not _FR_DIR.is_dir():
    _FR_DIR = ROOT / "experiments/public_treasure_hunt_1208/datasets/sid0sid_frag"

for _p in (str(_JN_DIR), str(_FR_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import frag_rescore as _fr_mod
import magma_v2_kit as _mg_mod

# ==============================================================================
# T1: MS2Analyzer Table S-1 + Plant-NP Isobaric Conjugates x SMARTS Gates
# ==============================================================================
# Each entry: (name, exact_mass, weight, is_diagnostic_D, list_of_SMARTS_any_match)
# Exact masses taken directly from:
#   /root/.gemini/config/plugins/mass-spectrometry/skills/neutral_loss_lookup/resources/neutral_losses_atlas.json
# plus high-resolution plant-NP phenolic acyl conjugates that separate from glycosides by 15-21 mDa.
_NL_SPEC_RAW: list[tuple[str, float, float, bool, list[str]]] = [
    # --- Plant-NP Glycosides & Phenolic Acyl Isobars (diagnostic, w=1.0, D=True) ---
    (
        "Hexose_C6H10O5",
        162.05282342015,
        1.0,
        True,
        [
            "[C;R]1([CH2][OX2H1,OX2])[O;R][C;R]([OX2,NX3,c,C])[C;R]([OX2H1,OX2])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
            "[C;R]1([CH2][OX2H1,OX2])[O;R][C;R]([OX2H1,OX2])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
        ],
    ),
    (
        "Caffeoyl_C9H6O3",
        162.03169405872,
        1.0,
        True,
        [
            "c1cc([OX2H1])c([OX2H1])cc1[CX3]=[CX3][CX3](=O)[OX2,NX3]",
            "c1cc([OX2H1])c([OX2H1])cc1[CX4][CX4][CX3](=O)[OX2,NX3]",
        ],
    ),
    (
        "Deoxyhexose_C6H10O4",
        146.05790880058,
        1.0,
        True,
        [
            "[C;R]1([CH3])[O;R][C;R]([OX2,NX3,c,C])[C;R]([OX2H1,OX2])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
            "[C;R]1([CH3])[O;R][C;R][C;R]([OX2H1,OX2])[C;R]([OX2H1,OX2])[C;R]1",
        ],
    ),
    (
        "Coumaroyl_C9H6O2",
        146.03677943915,
        1.0,
        True,
        [
            "c1ccc([OX2H1])cc1[CX3]=[CX3][CX3](=O)[OX2,NX3]",
            "c1cc([OX2H1])ccc1[CX3]=[CX3][CX3](=O)[OX2,NX3]",
        ],
    ),
    (
        "Pentose_C5H8O4",
        132.04225873612,
        1.0,
        True,
        [
            "[CH2;R]1[O;R][C;R]([OX2,NX3,c,C])[C;R]([OX2H1,OX2])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
            "[C;R]1([CH2][OX2H1,OX2])[O;R][C;R]([OX2,NX3,c,C])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
        ],
    ),
    (
        "Glucuronide_C6H8O6",
        176.03208797526,
        1.0,
        True,
        [
            "[C;R]1([CX3](=O)[OX2H1,OX1-,OX2])[O;R][C;R]([OX2,NX3,c,C])[C;R]([OX2H1,OX2])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
        ],
    ),
    (
        "Feruloyl_C10H8O3",
        176.04734412318,
        1.0,
        True,
        [
            "c1cc([OX2][CH3])c([OX2H1])cc1[CX3]=[CX3][CX3](=O)[OX2,NX3]",
            "c1cc([OX2H1])c([OX2][CH3])cc1[CX3]=[CX3][CX3](=O)[OX2,NX3]",
        ],
    ),
    (
        "HexNAc_C8H13NO5",
        203.07937252127,
        1.0,
        True,
        [
            "[C;R]1([CH2][OX2H1,OX2])[O;R][C;R][C;R]([NX3H1][CX3](=O)[CH3])[C;R]([OX2H1,OX2])[C;R]1([OX2H1,OX2])",
        ],
    ),
    (
        "Galloyl_C7H4O4",
        152.01095861383,
        1.0,
        True,
        [
            "c1c([OX2H1])c([OX2H1])c([OX2H1])cc1[CX3](=O)[OX2,NX3]",
        ],
    ),
    (
        "Malonyl_C3H2O3",
        86.00039392980,
        1.0,
        True,
        [
            "[OX2,NX3][CX3](=O)[CH2][CX3](=O)[OX2H1,OX1-,OX2]",
        ],
    ),
    # --- Heteroatom Isobars (SO3 vs HPO3 = 9.5 mDa separation!) & Halogens ---
    (
        "SO3",
        79.95681503311,
        1.0,
        True,
        [
            "[SX4](=O)(=O)([OX2H1,OX1-,OX2,NX3])",
        ],
    ),
    (
        "HPO3",
        79.96633088936,
        1.0,
        True,
        [
            "[PX4](=O)([OX2H1,OX1-,OX2])([OX2H1,OX1-,OX2])",
        ],
    ),
    (
        "H3PO4",
        97.97689557339,
        1.0,
        True,
        [
            "[PX4](=O)([OX2H1,OX1-,OX2])([OX2H1,OX1-,OX2])[OX2H1,OX1-,OX2]",
        ],
    ),
    (
        "SO2",
        63.96190041354,
        1.0,
        True,
        [
            "[SX4](=O)(=O)",
            "[SX3](=O)[OX2,NX3]",
        ],
    ),
    (
        "H2S",
        33.98772123886,
        1.0,
        True,
        [
            "[SX2H1]",
            "[SX2]([#6])[#6]",
            "[#6]=[SX1]",
        ],
    ),
    (
        "HF",
        20.00622819496,
        1.0,
        True,
        ["[#6][F]"],
    ),
    (
        "HCl",
        35.97667771423,
        1.0,
        True,
        ["[#6][Cl]"],
    ),
    (
        "HBr",
        79.92616263223,
        1.0,
        True,
        ["[#6][Br]"],
    ),
    (
        "HI",
        127.91229693223,
        1.0,
        True,
        ["[#6][I]"],
    ),
    # --- Diagnostic Functional-Group Closed-Shell Losses (w=1.0, D=True) ---
    (
        "Acetic_C2H4O2",
        60.02112936806,
        1.0,
        True,
        [
            "[CH3][CX3](=O)[OX2,NX3]",
            "[CH3][CX4]([OX2H1,OX2])[CX3](=O)[OX2]",
            "[OX2][CX3](=O)[CH2,CH1][OX2,NX3,#6]",
        ],
    ),
    (
        "Ketene_C2H2O",
        42.01056468403,
        1.0,
        True,
        [
            "[CH3,CH2][CX3](=O)[OX2,NX3,#6]",
            "[cX3](=[OX1])[cX3]",
        ],
    ),
    (
        "Formic_HCOOH",
        46.00547930360,
        1.0,
        True,
        [
            "[CX3](=O)[OX2H1,OX1-]",
            "[CX3H1](=O)[OX2,NX3]",
            "[CX3](=O)[CX4][OX2H1]",
            "[CX3;R](=O)[OX2;R]",
        ],
    ),
    (
        "Methanol_CH3OH",
        32.02621474849,
        1.0,
        True,
        [
            "[OX2][CH3]",
            "[CH2][OX2H1]",
        ],
    ),
    (
        "HNCO",
        43.00581365623,
        1.0,
        True,
        [
            "[NX3][CX3](=O)[NX3,OX2]",
            "[CX3](=O)[NX3H2]",
            "[CX3](=O)[NX3H1][CX3](=O)",
            "[nX3H1][cX3](=O)",
        ],
    ),
    # --- Generic Closed-Shell Losses (w=0.25, D=False -> Agreement only, NEVER veto!) ---
    (
        "CO2",
        43.98982923914,
        0.25,
        False,
        [
            "[CX3](=O)[OX2H1,OX1-,OX2]",
            "[cX3](=O)[oX2]",
        ],
    ),
    (
        "H2O",
        18.01056468403,
        0.25,
        False,
        [
            "[OX2H1]",
            "[CX3](=O)[CH2,CH1,CH3]",
        ],
    ),
    (
        "NH3",
        17.02654910112,
        0.25,
        False,
        [
            "[NX3H2]",
            "[NX3H1]C(=[NX2])[NX3]",
            "[NX3H1][CX4][CX3](=O)",
        ],
    ),
    (
        "CH2O",
        30.01056468403,
        0.25,
        False,
        [
            "[OX2][CH3]",
            "[OX2][CH2][OX2]",
            "[CH2][OX2H1]",
        ],
    ),
    (
        "CO",
        27.99491461957,
        0.25,
        False,
        [
            "[CX3]=O",
            "[c][OX2]",
        ],
    ),
    (
        "HCN",
        27.01089903666,
        0.25,
        False,
        [
            "[#6]#[NX1]",
            "[nX2]",
            "[CX3]=[NX2]",
            "[#6][NX3]",
        ],
    ),
]

NL_NAMES: list[str] = [x[0] for x in _NL_SPEC_RAW]
NL_MASSES: np.ndarray = np.array([x[1] for x in _NL_SPEC_RAW], dtype=np.float64)
NL_WEIGHTS: np.ndarray = np.array([x[2] for x in _NL_SPEC_RAW], dtype=np.float64)
NL_IS_DIAG: np.ndarray = np.array([x[3] for x in _NL_SPEC_RAW], dtype=bool)
_NL_PATTERNS: list[list[Chem.Mol]] = [
    [Chem.MolFromSmarts(sm) for sm in x[4]] for x in _NL_SPEC_RAW
]
assert all(all(p is not None for p in plist) for plist in _NL_PATTERNS), "Invalid NL SMARTS!"


# ==============================================================================
# T2: Chemistry Plugin ESI Polarity x Acid/Base Ionizability SMARTS
# Adapted directly from cheminformatics_core/standardize_physiological_ionization.py
# and cheminformatics_physics/protonate_ligands.py
# ==============================================================================
_ACID_SMARTS: list[tuple[Chem.Mol, float]] = [
    (Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]"), 1.0),                 # Carboxylic acid
    (Chem.MolFromSmarts("[SX4](=O)(=O)[OX2H1,OX1-]"), 1.0),             # Sulfonic / sulfate acid
    (Chem.MolFromSmarts("[PX4](=O)[OX2H1,OX1-]"), 1.0),                 # Phosphonic / phosphate acid
    (Chem.MolFromSmarts("[c,C]1[n,N][n,N][n,N][n,N;H1]1"), 1.0),        # Tetrazole
    (Chem.MolFromSmarts("[OX2H1][cX3]"), 0.5),                          # Phenol
    (Chem.MolFromSmarts("[OX2H1][CX3]=[CX3][CX3]=O"), 0.7),             # Enol / beta-dicarbonyl
    (Chem.MolFromSmarts("[CX3](=O)[CH2,CH1][CX3]=O"), 0.5),             # Active methylene beta-dicarbonyl
    (Chem.MolFromSmarts("[SX4](=O)(=O)[NX3H1,NX3H2]"), 0.7),            # Sulfonamide
    (Chem.MolFromSmarts("[CX3](=O)[NX3H1][CX3](=O)"), 0.7),             # Imide / uracil
]
_BASE_SMARTS: list[tuple[Chem.Mol, float]] = [
    (
        Chem.MolFromSmarts(
            "[NX3;H2,H1,H0;!$(NC=O);!$(NS(=O)=O);!$(Nc);!$(N=C);!$(N#C);!$(N-a)]"
        ),
        1.0,
    ),  # Aliphatic primary/secondary/tertiary amine
    (Chem.MolFromSmarts("[NX3]C(=[NH,NX2])[NX3,#6]"), 1.0),             # Guanidine / amidine
    (Chem.MolFromSmarts("[nX2;!$(n[O]);!$([n+])]"), 0.7),               # Basic aromatic N (pyridine/imidazole)
    (Chem.MolFromSmarts("[NX3;H2,H1][c]"), 0.5),                        # Aniline
    (Chem.MolFromSmarts("[N+;!$([N+]([O-]))]"), 1.0),                   # Quaternary ammonium alkaloid
]
assert all(p is not None for p, _ in _ACID_SMARTS)
assert all(p is not None for p, _ in _BASE_SMARTS)


# ==============================================================================
# Candidate Cache (structure-side precomputation, 0 spectrum dependence)
# ==============================================================================
class CandidatePhysicsCache:
    """Caches per-SMILES pure-physics fragmentation tables, NL SMARTS gates, and ESI counts."""

    def __init__(self) -> None:
        self._magma: dict[str, dict | None] = {}
        self._metfrag: dict[str, Any] = {}
        self._nl_gates: dict[str, np.ndarray] = {}
        self._esi_ab: dict[str, tuple[float, float]] = {}

    def get_magma(self, smi: str) -> dict | None:
        if smi not in self._magma:
            self._magma[smi] = _mg_mod.enumerate_cleavage_v2(smi, return_masks=False)
        return self._magma[smi]

    def get_nl_gates(self, smi: str) -> np.ndarray:
        g = self._nl_gates.get(smi)
        if g is not None:
            return g
        mol = Chem.MolFromSmiles(smi)
        arr = np.zeros(len(_NL_PATTERNS), dtype=np.float64)
        if mol is not None:
            for k, plist in enumerate(_NL_PATTERNS):
                for pat in plist:
                    if mol.HasSubstructMatch(pat):
                        arr[k] = 1.0
                        break
        self._nl_gates[smi] = arr
        return arr

    def get_esi_ab(self, smi: str) -> tuple[float, float]:
        ab = self._esi_ab.get(smi)
        if ab is not None:
            return ab
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            self._esi_ab[smi] = (0.0, 0.0)
            return (0.0, 0.0)
        a_cnt = 0.0
        for pat, w in _ACID_SMARTS:
            m = mol.GetSubstructMatches(pat)
            if m:
                a_cnt += w * len(m)
        b_cnt = 0.0
        for pat, w in _BASE_SMARTS:
            m = mol.GetSubstructMatches(pat)
            if m:
                b_cnt += w * len(m)
        res = (min(a_cnt, 4.0), min(b_cnt, 4.0))
        self._esi_ab[smi] = res
        return res

    @property
    def metfrag_cache(self) -> dict:
        return self._metfrag


# ==============================================================================
# Unified Spectrum Normalization & Acquisition Condition Grouping (T4 / swx7ppj)
# ==============================================================================
def _sp_get(sp: Any, key: str, default: Any = None) -> Any:
    if isinstance(sp, dict):
        return sp.get(key, default)
    return getattr(sp, key, default)


def normalize_spectrum_dict(sp: Any) -> dict[str, Any] | None:
    """Convert any panel/CV5.0 spectrum row (dict or SimpleNamespace) into canonical dict."""
    mzs = _sp_get(sp, "ms2_mzs", _sp_get(sp, "mz", None))
    its = _sp_get(sp, "ms2_normalized_intensities", _sp_get(sp, "it", None))
    prec = _sp_get(sp, "precursor_mz", _sp_get(sp, "prec", None))
    if mzs is None or its is None or prec is None:
        return None
    try:
        prec_f = float(prec)
    except Exception:
        return None
    if not math.isfinite(prec_f) or prec_f <= 0.0:
        return None
    mz_a = np.asarray(mzs, dtype=np.float64)
    it_a = np.asarray(its, dtype=np.float64)
    ok = np.isfinite(mz_a) & np.isfinite(it_a) & (mz_a > 0.0) & (it_a > 0.0)
    mz_a, it_a = mz_a[ok], it_a[ok]
    if len(mz_a) == 0:
        return None
    mx = float(it_a.max())
    if mx > 0.0:
        it_a = it_a / mx

    adduct = str(_sp_get(sp, "adduct", "") or "").strip()
    mode_raw = str(_sp_get(sp, "ionization_mode", _sp_get(sp, "mode", "")) or "").strip().lower()
    pol_raw = _sp_get(sp, "pol", None)
    if pol_raw is not None:
        pol = 1 if int(pol_raw) >= 0 else -1
    elif "neg" in mode_raw or mode_raw == "-" or adduct.endswith("-"):
        pol = -1
    else:
        pol = 1

    ce = _sp_get(sp, "collision_energy_ev", _sp_get(sp, "ce", None))
    ce_bins: tuple[int, ...] = ()
    if isinstance(ce, (list, tuple, np.ndarray)):
        bs = set()
        for x in ce:
            try:
                fx = float(x)
                if math.isfinite(fx) and fx >= 0.0:
                    bs.add(10 * int(math.floor(fx / 10.0)))
            except Exception:
                pass
        ce_bins = tuple(sorted(bs))
    elif ce is not None:
        try:
            fx = float(ce)
            if math.isfinite(fx) and fx >= 0.0:
                ce_bins = (10 * int(math.floor(fx / 10.0)),)
        except Exception:
            pass

    cond_key = ("pos" if pol >= 0 else "neg", adduct or ("pos_unk" if pol >= 0 else "neg_unk"), ce_bins)
    return {
        "mz": mz_a,
        "it": it_a,
        "prec": prec_f,
        "adduct": adduct if adduct else ("[M+H]+" if pol >= 0 else "[M-H]-"),
        "pol": pol,
        "mode": pol,  # expected by frag_rescore
        "ce_bins": ce_bins,
        "cond": cond_key,
    }


def select_diverse_spectra_cap(specs: list[dict[str, Any]], max_specs: int = 12) -> list[dict[str, Any]]:
    """Deterministic condition-balanced cap (keeps <=12 diverse spectra, covering all conditions first)."""
    if len(specs) <= max_specs:
        return specs
    by_cond: dict[tuple, list[dict[str, Any]]] = {}
    for sp in specs:
        by_cond.setdefault(sp["cond"], []).append(sp)
    # Sort within each condition by richness (number of peaks >= 0.01) descending
    for k in by_cond:
        by_cond[k].sort(key=lambda s: (-int((s["it"] >= 0.01).sum()), -len(s["mz"]), s["prec"]))
    out: list[dict[str, Any]] = []
    cond_keys = sorted(by_cond.keys())
    depth = 0
    while len(out) < max_specs:
        added = False
        for ck in cond_keys:
            lst = by_cond[ck]
            if depth < len(lst):
                out.append(lst[depth])
                added = True
                if len(out) >= max_specs:
                    break
        if not added:
            break
        depth += 1
    return out


# ==============================================================================
# T1 Spectrum Neutral-Loss Evidence Vector o_{qk}
# ==============================================================================
def compute_spec_nl_evidence(sp: dict[str, Any], max_peaks: int = 24) -> np.ndarray:
    """Compute observed neutral loss evidence o_{jk} (K,) for one spectrum.

    Uses BOTH precursor-to-fragment losses (prec - mz_b) AND canonical unique
    fragment-to-fragment differences (mz_a - mz_b, sub-precursor).
    Gaussian width sigma_k = max(0.0015 Da, 9 ppm * max(prec, 200.0)).
    """
    K = len(NL_MASSES)
    o = np.zeros(K, dtype=np.float64)
    mz = sp["mz"]
    it = sp["it"]
    prec = sp["prec"]
    if len(mz) == 0:
        return o

    # Keep sub-precursor peaks above noise floor
    sub_mask = (mz >= 40.0) & (mz < prec - 1.5) & (it >= 0.005)
    if not np.any(sub_mask):
        return o
    pm = mz[sub_mask]
    pi = it[sub_mask]
    if len(pm) > max_peaks:
        top = np.argsort(-pi)[:max_peaks]
        pm, pi = pm[top], pi[top]

    # Sort descending by m/z and deduplicate peaks within 5 mDa (keep highest intensity)
    ord_m = np.argsort(-pm)
    pm_d, pi_d = [], []
    for m_v, i_v in zip(pm[ord_m], pi[ord_m]):
        if pm_d and abs(pm_d[-1] - m_v) < 0.005:
            if i_v > pi_d[-1]:
                pm_d[-1] = m_v
                pi_d[-1] = i_v
        else:
            pm_d.append(float(m_v))
            pi_d.append(float(i_v))
    pm = np.asarray(pm_d, dtype=np.float64)
    pi = np.asarray(pi_d, dtype=np.float64)

    sigma = max(0.0015, 9e-6 * max(prec, 200.0))
    win = 3.5 * sigma
    inv_2s2 = -0.5 / (sigma * sigma)

    # 1. Precursor -> fragment losses (I_prec = 1.0 -> sqrt(1.0 * I_b))
    d_prec = prec - pm
    w_prec = np.sqrt(np.clip(pi, 0.0, 1.0))
    for dm, wv in zip(d_prec, w_prec):
        if dm < 15.0 or dm > 210.0:
            continue
        diffs = np.abs(NL_MASSES - dm)
        hits = np.flatnonzero(diffs <= win)
        for k in hits:
            val = float(wv * math.exp(inv_2s2 * diffs[k] * diffs[k]))
            if val > o[k]:
                o[k] = val

    # 2. Fragment -> fragment losses (unique sub-precursor pairs)
    n_p = len(pm)
    if n_p >= 2:
        # Pairwise upper-triangle differences (pm is sorted descending -> pm[i] > pm[j] for i < j)
        for i in range(n_p - 1):
            mi = pm[i]
            sqi = math.sqrt(max(pi[i], 0.0))
            dms = mi - pm[i + 1 :]
            # Vectorized range check
            in_rng = (dms >= 15.0) & (dms <= 210.0)
            if not np.any(in_rng):
                continue
            js = np.flatnonzero(in_rng) + (i + 1)
            for j in js:
                dm = float(mi - pm[j])
                diffs = np.abs(NL_MASSES - dm)
                hits = np.flatnonzero(diffs <= win)
                if len(hits) > 0:
                    wv = sqi * math.sqrt(max(pi[j], 0.0))
                    for k in hits:
                        val = float(wv * math.exp(inv_2s2 * diffs[k] * diffs[k]))
                        if val > o[k]:
                            o[k] = val
    return o


# ==============================================================================
# Core Query-Slate Pure-Physics Scorer (T1 + T2 + T3 + Per-Condition T4)
# ==============================================================================
def _within_formula_pct_ranks(vals: np.ndarray, formulas: list[str]) -> np.ndarray:
    """Convert raw score array (K,) to [0, 1] percentile ranks strictly within each formula group.

    Candidates in a singleton formula group or all-tied group get 0.5 (zero cross-formula bias!).
    """
    K = len(vals)
    out = np.full(K, 0.5, dtype=np.float64)
    by_f: dict[str, list[int]] = {}
    for i, fm in enumerate(formulas):
        by_f.setdefault(fm, []).append(i)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue
        sub = vals[idxs]
        if not np.all(np.isfinite(sub)):
            fin = sub[np.isfinite(sub)]
            fill = float(np.median(fin)) if len(fin) else 0.0
            sub = np.where(np.isfinite(sub), sub, fill)
        if float(sub.max() - sub.min()) <= 1e-12:
            continue
        rks = rankdata(sub, method="average")  # 1 .. m
        pct = (rks - 1.0) / float(len(idxs) - 1)
        for j, idx in enumerate(idxs):
            out[idx] = float(pct[j])
    return out


def _within_formula_center(vals: np.ndarray, formulas: list[str]) -> np.ndarray:
    """Center values to zero mean strictly within each same-formula group."""
    K = len(vals)
    out = np.zeros(K, dtype=np.float64)
    by_f: dict[str, list[int]] = {}
    for i, fm in enumerate(formulas):
        by_f.setdefault(fm, []).append(i)
    for idxs in by_f.values():
        if len(idxs) < 2:
            continue
        sub = vals[idxs]
        mu = float(np.mean(sub))
        for j, idx in enumerate(idxs):
            out[idx] = float(sub[j] - mu)
    return out


def score_query_physics(
    smis: list[str],
    formulas: list[str],
    raw_specs: list[Any],
    cache: CandidatePhysicsCache,
    *,
    max_specs: int = 12,
    override_pol_fracs: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Compute ALL pre-registered T1, T2, T3, and per-condition T4 signals for one query slate.

    Returns dict with arrays of shape (K,) where K = len(smis):
      - P_t3:           condition-balanced within-formula percentile rank mean(r_magma, r_metfrag, r_cov)
      - P_magma:        condition-balanced r_magma only
      - P_metfrag:      condition-balanced r_metfrag only
      - P_cov:          condition-balanced r_cov only
      - A_t1:           within-formula centered MS2Analyzer-32 x SMARTS Agreement
      - R_t1:           within-formula centered MS2Analyzer-32 x SMARTS Diagnostic Contradiction (Rejection)
      - R_t1_raw:       raw uncentered R_{qc} in [0, 1] (for hard unconditional veto checks)
      - nl_diag_sum:    scalar sum_{k in D} w_k o_{qk} (strength of observed diagnostic neutral losses)
      - I_t2:           within-formula centered ESI Polarity x Acid/Base Ionizability
      - cond_P:         dict[cond_key -> np.ndarray(K,)] median P_{qjc} per acquisition condition (for T4 E1 voting)
      - n_specs:        number of valid spectra used
      - n_conds:        number of distinct (polarity, adduct, ce_bin) conditions
    """
    K = len(smis)
    specs = []
    for sp in raw_specs:
        ns = normalize_spectrum_dict(sp)
        if ns is not None:
            specs.append(ns)
    specs = select_diverse_spectra_cap(specs, max_specs=max_specs)

    zeros = np.zeros(K, dtype=np.float64)
    if K == 0 or not specs:
        return {
            "P_t3": np.full(K, 0.5, dtype=np.float64),
            "P_magma": np.full(K, 0.5, dtype=np.float64),
            "P_metfrag": np.full(K, 0.5, dtype=np.float64),
            "P_cov": np.full(K, 0.5, dtype=np.float64),
            "A_t1": zeros.copy(),
            "R_t1": zeros.copy(),
            "R_t1_raw": zeros.copy(),
            "nl_diag_sum": 0.0,
            "I_t2": zeros.copy(),
            "cond_P": {},
            "n_specs": 0,
            "n_conds": 0,
        }

    # Pre-fetch candidate physics objects
    mg_infos = [cache.get_magma(s) for s in smis]
    nl_G = np.stack([cache.get_nl_gates(s) for s in smis], axis=0)  # (K, N_NL)
    esi_ab = [cache.get_esi_ab(s) for s in smis]

    # --- T3: Per-spectrum MAGMa-v2, MetFrag-lite, and Spectral Coverage ---
    by_cond_P: dict[tuple, list[np.ndarray]] = {}
    by_cond_mg: dict[tuple, list[np.ndarray]] = {}
    by_cond_mf: dict[tuple, list[np.ndarray]] = {}
    by_cond_cv: dict[tuple, list[np.ndarray]] = {}

    o_q = np.zeros(len(NL_MASSES), dtype=np.float64)

    for sp in specs:
        mz, it, prec, pol, add = sp["mz"], sp["it"], sp["prec"], sp["pol"], sp["adduct"]
        # 3a. MAGMa-v2 + 3c. Spectral Coverage (intensity + count)
        mg_cal = np.zeros(K, dtype=np.float64)
        cv_sc = np.zeros(K, dtype=np.float64)
        for ci, info in enumerate(mg_infos):
            cal, raw, _c1, fexp = _mg_mod.score_spectrum_magma_v2(mz, it, prec, pol, add, info)
            mg_cal[ci] = cal
            cv_sc[ci] = 0.5 * (raw + fexp)

        # 3b. MetFrag-lite (0.005 Da strict tol, Numba)
        mf_raw = _fr_mod.score_molecule([sp], smis, cache=cache.metfrag_cache)
        mf_arr = np.array([float(v) if (v is not None and np.isfinite(v)) else 0.0 for v in mf_raw], dtype=np.float64)

        r_mg = _within_formula_pct_ranks(mg_cal, formulas)
        r_mf = _within_formula_pct_ranks(mf_arr, formulas)
        r_cv = _within_formula_pct_ranks(cv_sc, formulas)
        p_jc = (r_mg + r_mf + r_cv) / 3.0

        ck = sp["cond"]
        by_cond_P.setdefault(ck, []).append(p_jc)
        by_cond_mg.setdefault(ck, []).append(r_mg)
        by_cond_mf.setdefault(ck, []).append(r_mf)
        by_cond_cv.setdefault(ck, []).append(r_cv)

        # T1: max observed neutral loss evidence across query's spectra
        o_j = compute_spec_nl_evidence(sp)
        o_q = np.maximum(o_q, o_j)

    # Condition-balanced aggregation (each distinct (pol, adduct, ce_bin) gets equal weight!)
    cond_P: dict[tuple, np.ndarray] = {ck: np.median(np.stack(vs, axis=0), axis=0) for ck, vs in by_cond_P.items()}
    P_t3 = np.mean(np.stack(list(cond_P.values()), axis=0), axis=0)
    P_magma = np.mean([np.median(np.stack(vs, axis=0), axis=0) for vs in by_cond_mg.values()], axis=0)
    P_metfrag = np.mean([np.median(np.stack(vs, axis=0), axis=0) for vs in by_cond_mf.values()], axis=0)
    P_cov = np.mean([np.median(np.stack(vs, axis=0), axis=0) for vs in by_cond_cv.values()], axis=0)

    # --- T1: MS2Analyzer-32 x SMARTS Agreement A_{qc} and Contradiction R_{qc} ---
    eps = 0.05
    wo = NL_WEIGHTS * o_q  # (N_NL,)
    wo_sum = float(wo.sum())
    if wo_sum > 1e-9:
        A_raw = (nl_G @ wo) / (eps + wo_sum)
    else:
        A_raw = np.zeros(K, dtype=np.float64)

    wo_d = wo * NL_IS_DIAG.astype(np.float64)
    wo_d_sum = float(wo_d.sum())
    if wo_d_sum > 1e-9:
        R_raw = ((1.0 - nl_G) @ wo_d) / (eps + wo_d_sum)
    else:
        R_raw = np.zeros(K, dtype=np.float64)

    A_t1 = _within_formula_center(A_raw, formulas)
    R_t1 = _within_formula_center(R_raw, formulas)

    # --- T2: ESI Polarity x Ionizability Consistency I_{qc} ---
    if override_pol_fracs is not None:
        z_neg, z_pos = override_pol_fracs
    else:
        # Compute condition-balanced polarity fractions
        cond_pols = [ck[0] for ck in cond_P.keys()]
        z_neg = sum(1 for p in cond_pols if p == "neg") / max(len(cond_pols), 1)
        z_pos = sum(1 for p in cond_pols if p == "pos") / max(len(cond_pols), 1)

    I_raw = np.array(
        [z_neg * math.log1p(a) + z_pos * math.log1p(b) for a, b in esi_ab],
        dtype=np.float64,
    )
    I_t2 = _within_formula_center(I_raw, formulas)

    return {
        "P_t3": P_t3,
        "P_magma": P_magma,
        "P_metfrag": P_metfrag,
        "P_cov": P_cov,
        "A_t1": A_t1,
        "R_t1": R_t1,
        "R_t1_raw": R_raw,
        "nl_diag_sum": wo_d_sum,
        "I_t2": I_t2,
        "cond_P": cond_P,
        "n_specs": len(specs),
        "n_conds": len(cond_P),
    }


# ==============================================================================
# T4: `swx7ppj` Multi-Spectrum Acquisition-Condition Pair Adjudicator
# ==============================================================================
def adjudicate_pair_e1(
    cond_P: dict[tuple, np.ndarray],
    idx_a: int,
    idx_b: int,
    *,
    min_groups: int = 2,
    win_frac: float = 2.0 / 3.0,
    deadzone: float = 1e-6,
) -> dict[str, Any]:
    """Compare candidate B (`idx_b`) vs leader A (`idx_a`) across distinct acquisition conditions.

    Returns dict:
      - n_groups: int
      - wins_b: int (conditions where median(P_b - P_a) > deadzone)
      - wins_a: int (conditions where median(P_b - P_a) < -deadzone)
      - vote_frac_b: float = wins_b / n_groups
      - vote_frac_a: float = wins_a / n_groups
      - mean_delta: float = mean_g (P_gb - P_ga)
      - passed_b: bool (n_groups >= min_groups and vote_frac_b >= win_frac)
      - vetoed_by_a: bool (n_groups >= min_groups and vote_frac_a >= win_frac)
    """
    ng = len(cond_P)
    if ng == 0:
        return dict(
            n_groups=0, wins_b=0, wins_a=0,
            vote_frac_b=0.0, vote_frac_a=0.0, mean_delta=0.0,
            passed_b=False, vetoed_by_a=False,
        )
    deltas = [float(arr[idx_b] - arr[idx_a]) for arr in cond_P.values()]
    wins_b = sum(1 for d in deltas if d > deadzone)
    wins_a = sum(1 for d in deltas if d < -deadzone)
    vfb = wins_b / float(ng)
    vfa = wins_a / float(ng)
    return dict(
        n_groups=ng,
        wins_b=wins_b,
        wins_a=wins_a,
        vote_frac_b=vfb,
        vote_frac_a=vfa,
        mean_delta=float(np.mean(deltas)),
        passed_b=bool(ng >= min_groups and vfb >= win_frac - 1e-12),
        vetoed_by_a=bool(ng >= min_groups and vfa >= win_frac - 1e-12),
    )


if __name__ == "__main__":
    import time
    t0 = time.time()
    cache = CandidatePhysicsCache()
    # Self-test on Isoquercitrin (quercetin-3-glucoside, C21H20O12) vs an isomeric non-glycoside ester
    smis = [
        "O=c1c(O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "COc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1OC(=O)CC(O)CC(=O)O",
    ]
    fms = ["C21H20O12", "C21H20O12"]
    specs = [
        {
            "mz": np.array([153.0182, 303.0499, 285.0394, 257.0444]),
            "it": np.array([0.5, 1.0, 0.3, 0.2]),
            "prec": 465.1028,
            "adduct": "[M+H]+",
            "ionization_mode": "positive",
            "collision_energy_ev": 20.0,
        },
        {
            "mz": np.array([151.0037, 301.0354, 271.0248, 255.0299]),
            "it": np.array([0.4, 1.0, 0.5, 0.3]),
            "prec": 463.0882,
            "adduct": "[M-H]-",
            "ionization_mode": "negative",
            "collision_energy_ev": 40.0,
        },
    ]
    out = score_query_physics(smis, fms, specs, cache)
    e1 = adjudicate_pair_e1(out["cond_P"], 1, 0)
    print(f"[SELF-TEST OK in {1000*(time.time()-t0):.1f} ms]")
    print("  P_t3:", np.round(out["P_t3"], 4), "A_t1:", np.round(out["A_t1"], 4), "R_t1:", np.round(out["R_t1"], 4), "I_t2:", np.round(out["I_t2"], 4))
    print("  E1(cand1->cand0):", e1)
