"""Local implementation of the official CASMI 2026 MRR@25 metric."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

EXPECTED_RDKIT_VERSION = "2026.03.3"
RDLogger.DisableLog("rdApp.*")
_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


class MetricInputError(ValueError):
    """Raised when a solution or submission violates the metric contract."""


def canonicalize_smiles_to_ik14(smiles: str) -> str | None:
    if not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        canonical = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        return Chem.MolToInchiKey(canonical)[:14]
    except (ValueError, RuntimeError, TypeError):
        return None


def heavy_atom_composition(smiles: str) -> tuple[tuple[str, int], ...] | None:
    if not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol != "H":
            counts[symbol] = counts.get(symbol, 0) + 1
    return tuple(sorted(counts.items()))


def _parse_guesses(submission: pd.DataFrame, max_rank: int) -> dict[str, list[str]]:
    required = {"molecule_id", "smiles"}
    if not required.issubset(submission.columns):
        raise MetricInputError(f"Submission missing columns: {sorted(required)}")
    if submission.empty:
        raise MetricInputError("Submission is empty")
    if submission[list(required)].isna().any().any():
        raise MetricInputError("NaN in required columns")
    if submission["molecule_id"].duplicated().any():
        raise MetricInputError("Each molecule_id must appear exactly once")

    guesses: dict[str, list[str]] = {}
    for molecule_id, raw in submission[["molecule_id", "smiles"]].itertuples(index=False):
        candidates = [value.strip() for value in str(raw).split(";") if value.strip()]
        if not candidates:
            raise MetricInputError(f"No guesses for molecule_id {molecule_id}")
        if len(candidates) > max_rank:
            raise MetricInputError(
                f"At most {max_rank} guesses per molecule_id, got {len(candidates)} for {molecule_id}"
            )
        guesses[str(molecule_id)] = candidates
    return guesses


def _parse_solution(solution: pd.DataFrame) -> dict[str, tuple[set[str], set[tuple]]]:
    if "molecule_id" not in solution.columns or "smiles" not in solution.columns:
        raise MetricInputError("Solution must contain molecule_id and smiles")
    parsed: dict[str, tuple[set[str], set[tuple]]] = {}
    for molecule_id, raw in solution[["molecule_id", "smiles"]].itertuples(index=False):
        answers = [value for value in str(raw).split(",") if value]
        keys = {key for key in map(canonicalize_smiles_to_ik14, answers) if key}
        compositions = {value for value in map(heavy_atom_composition, answers) if value}
        if not keys or not compositions:
            raise MetricInputError(f"Solution SMILES could not be parsed for {molecule_id}: {raw!r}")
        parsed[str(molecule_id)] = (keys, compositions)
    return parsed


def score(
    solution: pd.DataFrame,
    submission: pd.DataFrame,
    max_rank: int = 25,
    *,
    strict_rdkit_version: bool = True,
) -> float:
    if not isinstance(max_rank, (int, np.integer)) or max_rank < 1:
        raise ValueError(f"max_rank must be a positive integer, got {max_rank!r}")
    if strict_rdkit_version and rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        raise RuntimeError(
            f"RDKit mismatch: expected {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}"
        )
    if not strict_rdkit_version and rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        warnings.warn(
            f"RDKit mismatch: expected {EXPECTED_RDKIT_VERSION}, got {rdkit.__version__}",
            stacklevel=2,
        )

    guesses_by_id = _parse_guesses(submission, max_rank)
    solution_by_id = _parse_solution(solution)
    canon_cache: dict[str, str | None] = {}
    scores: list[float] = []

    for molecule_id, (accepted_keys, accepted_compositions) in solution_by_id.items():
        reciprocal_rank = 0.0
        for rank, guess in enumerate(guesses_by_id.get(molecule_id, []), start=1):
            if guess not in canon_cache:
                canon_cache[guess] = canonicalize_smiles_to_ik14(guess)
            guess_key = canon_cache[guess]
            if (
                guess_key in accepted_keys
                and heavy_atom_composition(guess) in accepted_compositions
            ):
                reciprocal_rank = 1.0 / rank
                break
        scores.append(reciprocal_rank)

    return float(np.mean(scores))


if __name__ == "__main__":
    example_solution = pd.DataFrame(
        {
            "molecule_id": ["m_1", "m_2"],
            "smiles": ["CCO", "c1ccccc1"],
        }
    )
    example_submission = pd.DataFrame(
        {
            "molecule_id": ["m_1", "m_2"],
            "smiles": ["CCO;CC(=O)O", "CC(=O)O;c1ccccc1"],
        }
    )
    print(score(example_solution, example_submission))

