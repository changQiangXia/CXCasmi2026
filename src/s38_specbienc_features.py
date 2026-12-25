"""S38 Spectrum-to-Structure Bi-Encoder features (Apache-2.0 derivative of sanpier/c0nn1e kit_v2).

Fixes the 4 hidden-test adduct spelling bugs in sanpier/casmi-spectrum-model-v1:
  [M+CH2O2-H]-, [M-H2O+H]+, [M-2H2O+H]+, [M-H2O-H]-
All 10 hidden-test adducts and all train adducts with >=200 spectra map to unique IDs 1..26.
"""
from __future__ import annotations

import ast
import json
import numpy as np

TEST_ADDUCTS = [
    "[M+H]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M+Na]+",
    "[M+K]+",
    "[M-H]-",
    "[M-H2O-H]-",
    "[M+CH2O2-H]-",
    "[M+Cl]-",
]

ADDUCTS = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+K]+",
    "[M+NH4]+",
    "[M+Cl]-",
    "[M+CH2O2-H]-",
    "[M-H2O+H]+",
    "[M+2H]2+",
    "[M-2H]2-",
    "[M-2H2O+H]+",
    "[M-H2O-H]-",
    "[2M+Na]+",
    "[2M+H]+",
    "[2M-H]-",
    "[M]+",
    "[M+C2H4O2-H]-",
    "[2M+Na-2H]-",
    "[2M+CH2O2-H]-",
    "[M-H2O]+",
    "[M-CH3]-",
    "[M-2H]-",
    "[M]-",
    "[2M+NH4]+",
    "[M-H5O3]+",
    "[2M+C2H4O2-H]-",
]

ADDUCT_TO_ID = {a: i + 1 for i, a in enumerate(ADDUCTS)}
ADDUCT_ALIAS = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+HCOO]-": "[M+CH2O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+H-2H2O]+": "[M-2H2O+H]+",
}
ADDUCT_VOCAB_SIZE = len(ADDUCTS) + 1  # 27 (0 = UNK, 1..26 = known)


def array_value(x) -> np.ndarray:
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except (ValueError, TypeError):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                x = x.replace(",", " ").split()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def encode_peaks(mzs, intensities, precursor: float, max_peaks: int = 96) -> tuple[np.ndarray, int]:
    mz = array_value(mzs)
    it = array_value(intensities)
    if len(mz) != len(it):
        raise ValueError("Peak and intensity lengths differ")
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    mz, it = mz[keep], it[keep]
    n = len(mz)
    if n == 0:
        raise ValueError("No valid peaks")
    if n > max_peaks:
        ix = np.argsort(-it, kind="stable")[:max_peaks]
        ix = ix[np.argsort(mz[ix], kind="stable")]
        mz, it = mz[ix], it[ix]
    else:
        ix = np.argsort(mz, kind="stable")
        mz, it = mz[ix], it[ix]
    it = it / float(it.max())
    out = np.zeros((max_peaks, 4), dtype=np.float32)
    m = len(mz)
    out[:m, 0] = mz / 1000.0
    out[:m, 1] = np.sqrt(it)
    out[:m, 2] = np.log1p(100.0 * it) / np.log(101.0)
    out[:m, 3] = (float(precursor) - mz) / 1000.0
    return out, m


def encode_metadata(precursor: float, adduct: str, mode: str, ce) -> tuple[np.ndarray, int]:
    try:
        if ce is None:
            ev, known = 0.0, 0.0
        else:
            a = array_value(ce)
            a = a[np.isfinite(a)]
            ev = float(a.mean()) if len(a) else 0.0
            known = float(len(a) > 0)
    except (ValueError, TypeError):
        ev, known = 0.0, 0.0
    ad_s = str(adduct or "").strip()
    ad_norm = ADDUCT_ALIAS.get(ad_s, ad_s)
    m_s = str(mode or "").strip().lower()
    if m_s in ("positive", "pos", "1", "+"):
        pol = 1.0
    elif m_s in ("negative", "neg", "-1", "-"):
        pol = -1.0
    elif ad_norm.endswith("+"):
        pol = 1.0
    elif ad_norm.endswith("-"):
        pol = -1.0
    else:
        pol = 0.0
    meta = np.array([float(precursor) / 1000.0, float(np.clip(ev, 0.0, 500.0)) / 100.0, known, pol], dtype=np.float32)
    aid = ADDUCT_TO_ID.get(ad_norm, 0)
    return meta, aid


def encode_structure(smiles: str, nbits: int = 2048):
    """Canonical stereo-stripped tautomer-canonical InChIKey14 + Morgan r=2 FP."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("Invalid structure")
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)
    ik = Chem.MolToInchiKey(mol)
    if not ik or len(ik) < 14:
        raise ValueError("No InChIKey")
    key = ik[:14]
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits).GetFingerprintAsNumPy(mol)
    return (
        key,
        Chem.MolToSmiles(mol),
        rdMolDescriptors.CalcMolFormula(mol),
        float(rdMolDescriptors.CalcExactMolWt(mol)),
        fp.astype(np.uint8),
    )


def verify_adduct_vocab_against_parquets(train_adducts: dict[str, int], test_adducts: dict[str, int], min_train_count: int = 200) -> dict:
    """Hard unit-test: zero test adducts and zero frequent train adducts may map to UNK (0)."""
    test_ids = {}
    for a in TEST_ADDUCTS:
        _, aid = encode_metadata(300.0, a, "", 20.0)
        assert aid > 0, f"CRITICAL: Hidden test adduct {a!r} mapped to UNK=0!"
        test_ids[a] = aid
    assert len(set(test_ids.values())) == len(TEST_ADDUCTS), f"Adduct ID collision: {test_ids}"

    for a, cnt in test_adducts.items():
        _, aid = encode_metadata(300.0, a, "", 20.0)
        assert aid > 0, f"CRITICAL: test.parquet adduct {a!r} (count={cnt}) mapped to UNK=0!"

    unmapped_freq = []
    for a, cnt in train_adducts.items():
        if cnt >= min_train_count:
            _, aid = encode_metadata(300.0, a, "", 20.0)
            if aid == 0:
                unmapped_freq.append((a, cnt))
    assert not unmapped_freq, f"CRITICAL: Frequent train adducts (>= {min_train_count}) mapped to UNK=0: {unmapped_freq}"
    return {"test_adduct_ids": test_ids, "adduct_vocab_size": ADDUCT_VOCAB_SIZE, "unmapped_freq_train": unmapped_freq}
