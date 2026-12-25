"""Adduct-aware MS2 and candidate chemistry features for CASMI 2026."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors


RDLogger.DisableLog("rdApp.*")

# Neutral-mass inversion convention: M = (precursor_mz - offset) / multiplier.
ADDUCT_OFFSETS = {
    "[M+H]+": 1.0072764668,
    "[M+NH4]+": 18.03437413,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.0072764668,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+C2H4O2-H]-": 59.013853,
    "[M+Cl]-": 34.969402,
    "[2M+H]+": 1.0072764668,
    "[2M+Na]+": 22.989218,
    "[2M-H]-": -1.0072764668,
    "[M]+": -0.0005486,
    "[M+2H]2+": 1.0072764668,
}
ADDUCT_MULT = {
    "[M+H]+": 1.0,
    "[M+NH4]+": 1.0,
    "[M+Na]+": 1.0,
    "[M+K]+": 1.0,
    "[M-H2O+H]+": 1.0,
    "[M+H-H2O]+": 1.0,
    "[M-2H2O+H]+": 1.0,
    "[M-H]-": 1.0,
    "[M-H2O-H]-": 1.0,
    "[M+CH2O2-H]-": 1.0,
    "[M+FA-H]-": 1.0,
    "[M+C2H4O2-H]-": 1.0,
    "[M+Cl]-": 1.0,
    "[2M+H]+": 2.0,
    "[2M+Na]+": 2.0,
    "[2M-H]-": 2.0,
    "[M]+": 1.0,
    "[M+2H]2+": 0.5,
}


def neutral_mass_from_adduct(precursor_mz: float, adduct: str) -> float:
    mz = float(precursor_mz)
    if not math.isfinite(mz):
        return float("nan")
    if adduct in ADDUCT_OFFSETS:
        return (mz - ADDUCT_OFFSETS[adduct]) / ADDUCT_MULT[adduct]
    if isinstance(adduct, str) and adduct.endswith("-"):
        return mz + 1.0072764668
    if isinstance(adduct, str) and adduct.endswith("+"):
        return mz - 1.0072764668
    return float("nan")


def _mode_of(adduct: str, mode: object = None) -> int:
    text = str(mode or "").lower()
    if "neg" in text:
        return -1
    if "pos" in text:
        return 1
    adduct = str(adduct)
    if adduct.endswith("-"):
        return -1
    if adduct.endswith("+"):
        return 1
    return 0


def _row_bpi(row: object) -> float:
    value = getattr(row, "base_peak_intensity", np.nan)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = float("nan")
    if math.isfinite(value) and value > 0:
        return value
    intensities = getattr(row, "ms2_normalized_intensities", None)
    try:
        arr = np.asarray(intensities, dtype=float)
        finite = arr[np.isfinite(arr)]
        return float(finite.max()) if len(finite) else 0.0
    except (TypeError, ValueError):
        return 0.0


def extract_mol_ionization_profile(spec_df: pd.DataFrame) -> pd.DataFrame:
    """One row per molecule with mode/adduct coverage and dual-mode BPI physics."""
    required = {"molecule_id"}
    missing = required - set(spec_df.columns)
    if missing:
        raise ValueError(f"missing profile columns: {sorted(missing)}")
    rows = []
    for molecule_id, group in spec_df.groupby("molecule_id", sort=False):
        modes: set[int] = set()
        adducts: set[str] = set()
        bpis = {-1: [], 1: []}
        for row in group.itertuples(index=False):
            adduct = str(getattr(row, "adduct", ""))
            mode = _mode_of(adduct, getattr(row, "ionization_mode", None))
            modes.add(mode)
            adducts.add(adduct)
            if mode in bpis:
                bpis[mode].append(_row_bpi(row))
        has_pos = 1 in modes
        has_neg = -1 in modes
        max_pos = max(bpis[1], default=0.0)
        max_neg = max(bpis[-1], default=0.0)
        has_dual_bpi = int(has_pos and has_neg and max_pos > 0 and max_neg > 0)
        bpi_ratio = (
            float(np.clip(math.log1p(max_pos) - math.log1p(max_neg), -6.0, 6.0))
            if has_dual_bpi
            else 0.0
        )
        rows.append(
            {
                "molecule_id": str(molecule_id),
                "has_pos": int(has_pos),
                "has_neg": int(has_neg),
                "has_dual_mode": int(has_pos and has_neg),
                "has_na_adduct": int(any("[M+Na]+" in a for a in adducts)),
                "has_nh4_adduct": int(any("[M+NH4]+" in a for a in adducts)),
                "has_fa_adduct": int(
                    any(("FA-H" in a or "CH2O2-H" in a or "C2H4O2-H" in a) for a in adducts)
                ),
                "has_cl_adduct": int(any("[M+Cl]-" in a for a in adducts)),
                "has_h2o_loss": int(any("H2O" in a for a in adducts)),
                "n_spectra": int(len(group)),
                "n_adducts": int(len(adducts)),
                "has_dual_bpi": has_dual_bpi,
                "max_pos_bpi": max_pos,
                "max_neg_bpi": max_neg,
                "log_pos_neg_bpi_ratio": bpi_ratio,
            }
        )
    return pd.DataFrame(rows).set_index("molecule_id")


@lru_cache(maxsize=50000)
def _smarts_physics_cached(smiles: str) -> tuple[float, ...]:
    empty = (0.0,) * 12
    if not isinstance(smiles, str) or not smiles:
        return empty
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return empty

    def count(pattern: str) -> int:
        query = Chem.MolFromSmarts(pattern)
        return len(mol.GetSubstructMatches(query)) if query is not None else 0

    n_carboxyl = count("[CX3](=O)[OX2H1,OX1-]")
    n_phenol = count("[OX2H]c")
    n_sulfonic = count("[SX4](=O)(=O)[OX2H1,OX1-]")
    n_phosphate = count("[PX4](=O)([OX2H1,OX1-])")
    n_basic_amine = count("[NX3;H2,H1,H0;!$(N-C=O);!$([n])]")
    n_hydroxyl = count("[OX2H]")
    n_sugar_like = count("[O;R;X2]")
    n_ester = count("[CX3](=O)[OX2][#6]")
    n_amide = count("[NX3][CX3](=O)")
    n_sulf_phos = count("[#16X4](=[OX1])") + count("[#15X4](=[OX1])")
    n_halogen = sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() in {"F", "Cl", "Br", "I"})
    return (
        float(n_carboxyl),
        float(n_phenol),
        float(n_carboxyl + n_sulfonic + n_phosphate),
        float(n_basic_amine),
        float(n_hydroxyl),
        float(n_sugar_like),
        float(n_ester),
        float(n_amide),
        float(n_sulf_phos),
        float(n_halogen),
        float(Descriptors.MolLogP(mol)),
        float(Descriptors.TPSA(mol)),
    )


PHYSICS_COLUMNS = [
    "n_carboxyl",
    "n_phenol",
    "n_acidic",
    "n_basic_amine",
    "n_hydroxyl",
    "n_sugar_like",
    "n_ester_lactone",
    "n_amide",
    "n_sulf_phos",
    "n_halogen",
    "logp",
    "tpsa",
]


def compute_candidate_smarts_physics(smiles_list: list[str]) -> pd.DataFrame:
    values = [_smarts_physics_cached(str(smiles)) for smiles in smiles_list]
    return pd.DataFrame(values, columns=PHYSICS_COLUMNS, dtype=np.float32)


def build_adduct_physics_features(
    cand_df: pd.DataFrame,
    spec_df: pd.DataFrame,
) -> pd.DataFrame:
    """Aligned query-adduct × candidate-SMARTS interaction feature frame."""
    required = {"molecule_id", "smiles"}
    missing = required - set(cand_df.columns)
    if missing:
        raise ValueError(f"missing candidate columns: {sorted(missing)}")
    physics = compute_candidate_smarts_physics(cand_df["smiles"].astype(str).tolist())
    physics.index = cand_df.index
    profile = extract_mol_ionization_profile(spec_df)
    query = profile.reindex(cand_df["molecule_id"].astype(str)).reset_index(drop=True)
    query.index = cand_df.index

    acid = physics["n_acidic"]
    phenol = physics["n_phenol"]
    amine = physics["n_basic_amine"]
    hydroxyl = physics["n_hydroxyl"]
    sugar = physics["n_sugar_like"]
    ester = physics["n_ester_lactone"]
    halogen = physics["n_halogen"]
    pos_match = query["has_pos"] * (0.8 * amine + 0.4 * sugar + 0.15 * hydroxyl)
    neg_match = query["has_neg"] * (1.2 * acid + 0.35 * phenol + 0.08 * halogen)
    na_match = query["has_na_adduct"] * (0.45 * hydroxyl + 0.55 * sugar + 0.25 * ester)
    fa_match = query["has_fa_adduct"] * (1.0 * amine + 0.35 * hydroxyl)
    h2o_match = query["has_h2o_loss"] * (0.55 * hydroxyl + 0.7 * sugar)
    ratio = query["log_pos_neg_bpi_ratio"]
    bpi_compat = query["has_dual_bpi"] * np.tanh(ratio) * (pos_match - neg_match)
    total = pos_match + neg_match + na_match + fa_match + h2o_match + bpi_compat

    frame = pd.DataFrame(
        {
            "adduct_smarts_neg_match": neg_match,
            "adduct_smarts_pos_match": pos_match,
            "adduct_smarts_na_match": na_match,
            "adduct_smarts_fa_match": fa_match,
            "adduct_smarts_h2o_match": h2o_match,
            "adduct_smarts_bpi_compat": bpi_compat,
            "adduct_smarts_total_compat": total,
        },
        index=cand_df.index,
    )
    for column in profile.columns:
        frame[column] = query[column].to_numpy()
    groups = cand_df["molecule_id"].astype(str)
    group_size = groups.groupby(groups, sort=False).transform("size")
    mean = total.groupby(groups, sort=False).transform("mean")
    std = total.groupby(groups, sort=False).transform("std").fillna(0.0)
    denominator = np.maximum(std.to_numpy(dtype=float), 0.5)
    z = (total.to_numpy(dtype=float) - mean.to_numpy(dtype=float)) / denominator
    small = group_size.to_numpy(dtype=int) <= 2
    z[small] = (total.to_numpy(dtype=float)[small] - mean.to_numpy(dtype=float)[small]) / np.maximum(
        std.to_numpy(dtype=float)[small], 0.5
    )
    frame["adduct_smarts_total_compat_z"] = z
    return frame.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

