"""Build identity- and scaffold-disjoint fold maps from train.parquet."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

LIBRARY_PRIORITY = {
    "enveda-np-examples": 0,
    "riken": 1,
    "gnps": 2,
    "massbank": 3,
    "mona": 4,
    "spectraverse": 5,
    "msdial": 6,
    "enveda-180": 7,
}


def _assign_groups(groups: list[list[str]], n_splits: int, seed: int) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(groups)))
    order.sort(key=lambda i: (-len(groups[i]), i))
    sizes = [0] * n_splits
    folds: dict[str, int] = {}
    for index in order:
        fold = min(range(n_splits), key=lambda value: (sizes[value], value))
        for key in groups[index]:
            folds[key] = fold
        sizes[fold] += len(groups[index])
    return folds


def build(input_path: Path, output_path: Path, n_splits: int, seed: int) -> None:
    representatives: dict[str, dict] = {}
    parquet = pq.ParquetFile(input_path)
    for batch in parquet.iter_batches(
        batch_size=200_000,
        columns=["inchikey14", "normalized_smiles", "ingest_lib"],
    ):
        data = batch.to_pydict()
        for key, smiles, library in zip(
            data["inchikey14"], data["normalized_smiles"], data["ingest_lib"]
        ):
            record = representatives.setdefault(
                key,
                {
                    "smiles": smiles,
                    "priority": LIBRARY_PRIORITY.get(library, 99),
                    "libraries": set(),
                },
            )
            record["libraries"].add(library)
            priority = LIBRARY_PRIORITY.get(library, 99)
            if priority < record["priority"]:
                record["smiles"] = smiles
                record["priority"] = priority

    keys = list(representatives)
    scaffold_by_key: dict[str, str] = {}
    for key in keys:
        mol = Chem.MolFromSmiles(representatives[key]["smiles"])
        scaffold = "__UNPARSED__"
        if mol is not None:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol, includeChirality=False
            ) or "__ACYCLIC__"
        scaffold_by_key[key] = scaffold

    identity_fold = _assign_groups([[key] for key in keys], n_splits, seed)
    by_scaffold: dict[str, list[str]] = {}
    for key, scaffold in scaffold_by_key.items():
        by_scaffold.setdefault(scaffold, []).append(key)
    scaffold_fold = _assign_groups(list(by_scaffold.values()), n_splits, seed)

    rows = []
    for key, record in representatives.items():
        libraries = sorted(record["libraries"])
        rows.append(
            {
                "inchikey14": key,
                "smiles": record["smiles"],
                "scaffold": scaffold_by_key[key],
                "identity_fold": identity_fold[key],
                "scaffold_fold": scaffold_fold[key],
                "libraries": ";".join(libraries),
                "is_enveda_np_example": "enveda-np-examples" in record["libraries"],
            }
        )

    frame = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)

    assert frame["inchikey14"].is_unique
    identity_counts = frame["identity_fold"].value_counts()
    assert identity_counts.max() <= identity_counts.min() + 1
    nonempty_scaffolds = frame.loc[frame["scaffold"].ne("__ACYCLIC__")]
    assert nonempty_scaffolds.groupby("scaffold")["scaffold_fold"].nunique().max() == 1
    print(f"structures={len(frame)}")
    print(f"scaffolds={frame['scaffold'].nunique()}")
    print(f"identity_fold_counts={Counter(frame['identity_fold']).most_common()}")
    print(f"scaffold_fold_counts={Counter(frame['scaffold_fold']).most_common()}")
    print(f"enveda_np_examples={int(frame['is_enveda_np_example'].sum())}")
    print(f"wrote={output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("input/train.parquet"))
    parser.add_argument(
        "--output", type=Path, default=Path("splits/structure_folds.parquet")
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args.input, args.output, args.n_splits, args.seed)


if __name__ == "__main__":
    main()

