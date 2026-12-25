"""S34 Candidate-Independent 192-Dim RDKit Molecular Descriptor Extractor.

Strictly candidate-set independent (zero centrality / pool statistics).
Exact 192 dimensions per `cdx(xhigh)` S34-DreamsCE-IsoX blueprint:
  - [0:36]    36 global RDKit physicochemical & topological values
  - [36:68]   32 bond, ring-size, atom-degree, and element count descriptors
  - [68:132]  64 compiled SMARTS functional-group / NP / heterocycle motif counts
  - [132:156] 24 Gasteiger partial-charge summary statistics (global + per-element)
  - [156:176] 20 candidate-conditioned neutral-loss motif counts (H2O, CO2, NH3, sugar, SO3, PO3, acyl, etc.)
  - [176:192] 16 normalized element-fraction & validity flags (index 191 = invalid_smiles flag)

Runtime: ~4,000+ mols/s on 12 cores (~3s for 10,000 Kaggle test candidates on 4 cores).
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from typing import Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, QED, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

DESC_DIM = 192

# 64 functional-group, NP, heterocycle & ionizable SMARTS motifs
_SMARTS_64_RAW = [
    "[OX2H][CX4]",                          # 0 aliphatic alcohol
    "[OX2H]c1ccccc1",                       # 1 phenol
    "[OD2]([#6])[#6]",                      # 2 ether
    "[#6][CX3](=O)[OX2][#6]",               # 3 ester
    "[CX3](=O)[OX2H1]",                     # 4 carboxylic acid
    "[NX3][CX3](=[OX1])[#6]",               # 5 amide
    "[NX3][CX3](=[OX1])[NX3]",              # 6 urea
    "[NX3][CX3](=[OX1])[OX2][#6]",          # 7 carbamate
    "[#6][CX3](=O)[#6]",                    # 8 ketone
    "[CX3H1](=O)[#6]",                      # 9 aldehyde
    "[NX1]#[CX2]",                          # 10 nitrile
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",   # 11 nitro
    "[SX4](=O)(=O)[NX3]",                   # 12 sulfonamide
    "[SX4](=O)(=O)([OX2])[OX2]",            # 13 sulfate ester
    "[PX4](=O)([OX2])([OX2])[OX2]",         # 14 phosphate ester
    "[NX3;H2;!$(NC=O)]",                    # 15 primary amine
    "[NX3;H1;!$(NC=O)]",                    # 16 secondary amine
    "[NX3;H0;!$(NC=O);!$(N=O)]",            # 17 tertiary amine
    "[OX2][CX4;R]([OX2;R])[CX4;R]",         # 18 O-glycoside / acetal ring
    "[CX4]([OX2])([OX2])[#6]",              # 19 acetal/ketal
    "[OX2r3]1[#6r3][#6r3]1",                # 20 epoxide
    "c1ccncc1",                             # 21 pyridine
    "c1cncnc1",                             # 22 pyrimidine
    "c1cc[nH]c1",                           # 23 pyrrole
    "c1ccoc1",                              # 24 furan
    "c1ccsc1",                              # 25 thiophene
    "c1c[nH]cn1",                           # 26 imidazole
    "c1cnoc1",                              # 27 isoxazole/oxazole
    "c1cnsc1",                              # 28 thiazole
    "c1ccc2[nH]ccc2c1",                     # 29 indole
    "c1ccc2ncccc2c1",                       # 30 quinoline
    "c1ccc2ccccc2c1",                       # 31 naphthalene
    "O=C1CCc2ccccc2O1",                     # 32 chromanone/flavanone core
    "O=c1ccc2ccccc2o1",                     # 33 coumarin core
    "O=c1cc(-c2ccccc2)oc2ccccc12",          # 34 flavone core
    "[CX4;R]1[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R][OX2;R]1",  # 35 pyranose sugar
    "[CX4;R]1[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R][OX2;R]1",                 # 36 furanose sugar
    "[#6][F]",                              # 37 C-F
    "[#6][Cl]",                             # 38 C-Cl
    "[#6][Br]",                             # 39 C-Br
    "[#6][I]",                              # 40 C-I
    "c[F,Cl,Br,I]",                         # 41 aryl halide
    "[CX4](F)(F)F",                         # 42 CF3
    "[SX2H]",                               # 43 thiol
    "[SX2]([#6])[#6]",                      # 44 thioether
    "[SX3](=O)([#6])[#6]",                  # 45 sulfoxide
    "[SX4](=O)(=O)([#6])[#6]",              # 46 sulfone
    "[CX3](=[SX1])[NX3]",                   # 47 thioamide
    "[NX3][CX3](=[NX2])[NX3]",              # 48 guanidine
    "[CX3](=[OX1])[OX2][CX3](=[OX1])",      # 49 anhydride
    "[OX2]1[CX3](=O)[#6][#6][#6]1",         # 50 gamma-lactone
    "[OX2]1[CX3](=O)[#6][#6][#6][#6]1",     # 51 delta-lactone
    "[NX3]1[CX3](=O)[#6][#6][#6]1",         # 52 gamma-lactam
    "[CX2]#[CX2]",                          # 53 alkyne
    "[CX3]=[CX3]",                          # 54 alkene
    "c1ccccc1[OX2][CH3]",                   # 55 anisole / aryl-OMe
    "[OX2H]c1c([OX2H])cccc1",               # 56 catechol
    "[CX3](=O)[OX2][CH3]",                  # 57 methyl ester
    "[CX3](=O)[OX2][CH2][CH3]",             # 58 ethyl ester
    "[NX3]([CH3])[CH3]",                    # 59 dimethylamino
    "[OX2][CH2][OX2]",                      # 60 methylenedioxy
    "[#7;+]",                               # 61 quaternary/pos N
    "[#8;-]",                               # 62 neg O
    "[PX4](=O)([OX2])[#6]",                 # 63 phosphonate
]
assert len(_SMARTS_64_RAW) == 64

# 20 candidate-conditioned neutral-loss motif SMARTS
_NL_20_RAW = [
    "[OX2H]",                               # 0 H2O loss site (OH)
    "[CX3](=O)[OX2H1]",                     # 1 CO2 / HCOOH loss site
    "[NX3;H2]",                             # 2 NH3 loss site
    "[OX2][CH3]",                           # 3 CH3OH / CH3 radical loss (methoxy)
    "[OX2][CH2][CH3]",                      # 4 C2H4 / EtOH loss (ethoxy)
    "[CX3](=O)[CH3]",                       # 5 ketene / COCH2 loss (acetyl)
    "[OX2][CX3](=O)[CH3]",                  # 6 AcOH (-60 Da) / ketene (-42 Da)
    "[OX2][CX4;R]1[OX2;R][CX4;R]([CH2][OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1[OX2H]",  # 7 hexose (-162 Da)
    "[OX2][CX4;R]1[OX2;R][CX4;R]([CH3])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1[OX2H]",        # 8 deoxyhexose (-146 Da)
    "[OX2][CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1[OX2H]",               # 9 pentose (-132 Da)
    "[OX2][CX4;R]1[OX2;R][CX4;R]([CX3](=O)[OX2H])[CX4;R]([OX2H])[CX4;R]([OX2H])[CX4;R]1[OX2H]", # 10 glucuronide (-176 Da)
    "[OX2][SX4](=O)(=O)[OX2H1,O-]",         # 11 sulfate (-80 Da SO3)
    "[OX2][PX4](=O)([OX2H1,O-])[OX2H1,O-]", # 12 phosphate (-80/-98 Da)
    "[#6][CX3](=O)[NX3][CH2][CX3](=O)[OX2H1]", # 13 glycine conjugate (-75 Da)
    "[CX4](=O)[OX2][#6]",                   # 14 general ester cleavage
    "[#6][F]",                              # 15 HF (-20 Da)
    "[#6][Cl]",                             # 16 HCl (-36 Da)
    "[#6][Br]",                             # 17 HBr (-80 Da)
    "[NX3][CH3]",                           # 18 N-methyl loss
    "[CX3](=O)[#6]1ccccc1",                 # 19 benzoyl loss (-104/-122 Da)
]
assert len(_NL_20_RAW) == 20

_SMARTS_64 = [Chem.MolFromSmarts(s) for s in _SMARTS_64_RAW]
_NL_20 = [Chem.MolFromSmarts(s) for s in _NL_20_RAW]
assert all(m is not None for m in _SMARTS_64), "Bad SMARTS in _SMARTS_64"
assert all(m is not None for m in _NL_20), "Bad SMARTS in _NL_20"

_ELEM_Z = (6, 1, 7, 8, 15, 16, 9, 17, 35, 53)  # C, H, N, O, P, S, F, Cl, Br, I


def _safe(v: float, clip: float = 1e4) -> float:
    if v is None or not math.isfinite(v):
        return 0.0
    if v > clip:
        return clip
    if v < -clip:
        return -clip
    return float(v)


def smiles_to_desc192(smi: str) -> np.ndarray:
    """Extract deterministic 192-dim float32 descriptor vector for one SMILES."""
    out = np.zeros(DESC_DIM, dtype=np.float32)
    if not smi or not isinstance(smi, str):
        out[191] = 1.0
        return out
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        out[191] = 1.0
        return out

    # --- [0:36] 36 global RDKit physicochemical & topological descriptors ---
    mw = _safe(Descriptors.ExactMolWt(mol))
    n_heavy = float(mol.GetNumHeavyAtoms())
    n_atoms = float(mol.GetNumAtoms())
    n_bonds = float(mol.GetNumBonds())
    n_het = float(rdMolDescriptors.CalcNumHeteroatoms(mol))
    n_rings = float(rdMolDescriptors.CalcNumRings(mol))
    n_arom_rings = float(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_aliph_rings = float(rdMolDescriptors.CalcNumAliphaticRings(mol))
    n_sat_rings = float(rdMolDescriptors.CalcNumSaturatedRings(mol))
    n_arom_het = float(rdMolDescriptors.CalcNumAromaticHeterocycles(mol))
    n_aliph_het = float(rdMolDescriptors.CalcNumAliphaticHeterocycles(mol))
    n_spiro = float(rdMolDescriptors.CalcNumSpiroAtoms(mol))
    n_bridge = float(rdMolDescriptors.CalcNumBridgeheadAtoms(mol))
    n_rot = float(rdMolDescriptors.CalcNumRotatableBonds(mol))
    hbd = float(rdMolDescriptors.CalcNumHBD(mol))
    hba = float(rdMolDescriptors.CalcNumHBA(mol))
    tpsa = _safe(rdMolDescriptors.CalcTPSA(mol))
    asa = _safe(rdMolDescriptors.CalcLabuteASA(mol))
    logp = _safe(Crippen.MolLogP(mol))
    mr = _safe(Crippen.MolMR(mol))
    fsp3 = _safe(rdMolDescriptors.CalcFractionCSP3(mol))
    fchg = float(Chem.GetFormalCharge(mol))
    n_chiral = float(len(Chem.FindMolChiralCenters(mol, includeUnassigned=True)))
    n_amide = float(rdMolDescriptors.CalcNumAmideBonds(mol))
    n_arom_atoms = float(sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()))
    n_rad = float(Descriptors.NumRadicalElectrons(mol))
    n_val = float(Descriptors.NumValenceElectrons(mol))
    hall_kier = _safe(rdMolDescriptors.CalcHallKierAlpha(mol))
    kappa1 = _safe(rdMolDescriptors.CalcKappa1(mol))
    kappa2 = _safe(rdMolDescriptors.CalcKappa2(mol))
    kappa3 = _safe(rdMolDescriptors.CalcKappa3(mol))
    chi0v = _safe(rdMolDescriptors.CalcChi0v(mol))
    chi1v = _safe(rdMolDescriptors.CalcChi1v(mol))
    chi2v = _safe(rdMolDescriptors.CalcChi2v(mol))
    bertz = _safe(Descriptors.BertzCT(mol))
    try:
        qed_v = _safe(QED.qed(mol))
    except Exception:
        qed_v = 0.0

    out[0:36] = [
        mw / 500.0, math.log1p(max(mw, 0.0)), n_heavy / 40.0, n_bonds / 45.0,
        n_het / 15.0, n_rings / 6.0, n_arom_rings / 5.0, n_aliph_rings / 5.0,
        n_sat_rings / 5.0, n_arom_het / 4.0, n_aliph_het / 4.0, n_spiro,
        n_bridge, n_rot / 12.0, hbd / 8.0, hba / 12.0,
        tpsa / 150.0, asa / 200.0, logp / 5.0, mr / 120.0,
        fsp3, fchg, n_chiral / 8.0, n_amide / 4.0,
        n_arom_atoms / max(n_heavy, 1.0), n_rad, n_val / 150.0, hall_kier / 5.0,
        kappa1 / 30.0, kappa2 / 15.0, kappa3 / 10.0, chi0v / 20.0,
        chi1v / 15.0, chi2v / 12.0, math.log1p(max(bertz, 0.0)), qed_v,
    ]

    # --- [36:68] 32 bond, ring-size, atom-degree, and element count descriptors ---
    ecounts = {z: 0 for z in _ELEM_Z}
    n_h = 0
    deg_hist = [0, 0, 0, 0, 0]  # deg 0, 1, 2, 3, >=4
    hyb_hist = [0, 0, 0]        # SP, SP2, SP3
    n_in_ring_atoms = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z in ecounts:
            ecounts[z] += 1
        n_h += a.GetTotalNumHs()
        d = min(a.GetDegree(), 4)
        deg_hist[d] += 1
        hyb = a.GetHybridization()
        if hyb == Chem.rdchem.HybridizationType.SP:
            hyb_hist[0] += 1
        elif hyb == Chem.rdchem.HybridizationType.SP2:
            hyb_hist[1] += 1
        elif hyb == Chem.rdchem.HybridizationType.SP3:
            hyb_hist[2] += 1
        if a.IsInRing():
            n_in_ring_atoms += 1
    ecounts[1] = n_h

    b_single = b_double = b_triple = b_arom = b_ring = b_conj = 0
    for b in mol.GetBonds():
        bt = b.GetBondType()
        if bt == Chem.rdchem.BondType.SINGLE:
            b_single += 1
        elif bt == Chem.rdchem.BondType.DOUBLE:
            b_double += 1
        elif bt == Chem.rdchem.BondType.TRIPLE:
            b_triple += 1
        elif bt == Chem.rdchem.BondType.AROMATIC:
            b_arom += 1
        if b.IsInRing():
            b_ring += 1
        if b.GetIsConjugated():
            b_conj += 1

    ri = mol.GetRingInfo()
    r_sizes = [len(r) for r in ri.AtomRings()]
    r3 = sum(1 for s in r_sizes if s == 3)
    r4 = sum(1 for s in r_sizes if s == 4)
    r5 = sum(1 for s in r_sizes if s == 5)
    r6 = sum(1 for s in r_sizes if s == 6)
    r7p = sum(1 for s in r_sizes if s >= 7)
    max_r = float(max(r_sizes)) if r_sizes else 0.0
    # RDBE = C - H/2 + N/2 + P/2 - Hal/2 + 1
    n_hal = ecounts[9] + ecounts[17] + ecounts[35] + ecounts[53]
    rdbe = ecounts[6] - 0.5 * (ecounts[1] + n_hal) + 0.5 * (ecounts[7] + ecounts[15]) + 1.0

    out[36:68] = [
        ecounts[6] / 30.0, ecounts[1] / 50.0, ecounts[7] / 8.0, ecounts[8] / 12.0,
        ecounts[15] / 3.0, ecounts[16] / 3.0, ecounts[9] / 4.0, ecounts[17] / 3.0,
        ecounts[35] / 2.0, ecounts[53] / 2.0,
        b_single / 40.0, b_double / 10.0, b_triple / 3.0, b_arom / 20.0,
        b_ring / 30.0, b_conj / 20.0,
        deg_hist[0], deg_hist[1] / 15.0, deg_hist[2] / 20.0, deg_hist[3] / 15.0, deg_hist[4] / 6.0,
        hyb_hist[0] / 4.0, hyb_hist[1] / 20.0, hyb_hist[2] / 25.0,
        n_in_ring_atoms / max(n_heavy, 1.0),
        r3, r4, r5 / 4.0, r6 / 5.0, r7p / 2.0, max_r / 12.0, rdbe / 15.0,
    ]

    # --- [68:132] 64 SMARTS motif counts (log1p-compressed) ---
    for idx, pat in enumerate(_SMARTS_64):
        try:
            cnt = len(mol.GetSubstructMatches(pat))
        except Exception:
            cnt = 0
        out[68 + idx] = math.log1p(cnt)

    # --- [132:156] 24 Gasteiger partial-charge statistics ---
    try:
        AllChem.ComputeGasteigerCharges(mol)
        q_all = []
        q_by_z = {6: [], 7: [], 8: [], 16: []}
        for a in mol.GetAtoms():
            qv = float(a.GetProp("_GasteigerCharge")) if a.HasProp("_GasteigerCharge") else 0.0
            if not math.isfinite(qv):
                qv = 0.0
            qv = max(-2.0, min(2.0, qv))
            q_all.append(qv)
            z = a.GetAtomicNum()
            if z in q_by_z:
                q_by_z[z].append(qv)
        qa = np.asarray(q_all, dtype=np.float32)
        pos_q = qa[qa > 0]
        neg_q = qa[qa < 0]
        gstats = [
            float(qa.min()), float(qa.max()), float(qa.mean()), float(qa.std()),
            float(np.abs(qa).sum()) / max(n_heavy, 1.0),
            float(pos_q.sum()) / max(n_heavy, 1.0),
            float(neg_q.sum()) / max(n_heavy, 1.0),
            float(np.quantile(qa, 0.9) - np.quantile(qa, 0.1)),
        ]
        for z in (6, 7, 8, 16):
            arr = q_by_z[z]
            if arr:
                gstats.extend([float(min(arr)), float(max(arr)), float(np.mean(arr)), float(np.std(arr))])
            else:
                gstats.extend([0.0, 0.0, 0.0, 0.0])
        out[132:156] = gstats
    except Exception:
        pass

    # --- [156:176] 20 candidate-conditioned neutral-loss motif counts ---
    for idx, pat in enumerate(_NL_20):
        try:
            cnt = len(mol.GetSubstructMatches(pat))
        except Exception:
            cnt = 0
        out[156 + idx] = math.log1p(cnt)

    # --- [176:192] 16 normalized element fractions + structural ratios + validity ---
    denom = max(n_heavy, 1.0)
    c_cnt = max(float(ecounts[6]), 1.0)
    out[176:192] = [
        ecounts[6] / denom,
        ecounts[7] / denom,
        ecounts[8] / denom,
        ecounts[15] / denom,
        ecounts[16] / denom,
        ecounts[9] / denom,
        ecounts[17] / denom,
        ecounts[35] / denom,
        ecounts[53] / denom,
        ecounts[1] / c_cnt / 3.0,          # H/C ratio
        ecounts[8] / c_cnt,                # O/C ratio
        ecounts[7] / c_cnt,                # N/C ratio
        (ecounts[7] + ecounts[8]) / denom, # polar heavy fraction
        n_rot / max(n_bonds, 1.0),         # flexibility ratio
        tpsa / max(mw, 1.0),               # polarity density
        0.0,                               # valid flag (0 = valid, 1 = invalid)
    ]

    # Final finite guard
    np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def _worker_chunk(smis: Sequence[str]) -> np.ndarray:
    arr = np.empty((len(smis), DESC_DIM), dtype=np.float32)
    for i, s in enumerate(smis):
        arr[i] = smiles_to_desc192(s)
    return arr


def extract_desc192_batch(smis: Sequence[str], n_workers: int = 8, chunk_size: int = 2048) -> np.ndarray:
    """Parallel batch extraction returning (N, 192) float32 array."""
    n = len(smis)
    if n == 0:
        return np.zeros((0, DESC_DIM), dtype=np.float32)
    if n_workers <= 1 or n < 512:
        return _worker_chunk(smis)
    chunks = [smis[i : i + chunk_size] for i in range(0, n, chunk_size)]
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        parts = list(ex.map(_worker_chunk, chunks))
    return np.concatenate(parts, axis=0)


def standardize_desc192(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Standardize using train-only (mu, sd), clip to [-5, 5], keeping invalid flag [:, 191] untouched."""
    Z = (X.astype(np.float32) - mu[None, :]) / np.maximum(sd[None, :], 1e-4)
    np.clip(Z, -clip, clip, out=Z)
    inv = X[:, 191] > 0.5
    if np.any(inv):
        Z[inv, :191] = 0.0
        Z[inv, 191] = 1.0
    else:
        Z[:, 191] = 0.0
    return Z.astype(np.float32)
