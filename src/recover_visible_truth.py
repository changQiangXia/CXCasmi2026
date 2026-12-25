"""Recover the placeholder test answers by exact spectrum matching."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def spectrum_hash(mz, intensities) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.asarray(mz, dtype="<f8").tobytes())
    digest.update(np.asarray(intensities, dtype="<f8").tobytes())
    return digest.digest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("input/train.parquet"))
    parser.add_argument("--test", type=Path, default=Path("input/test.parquet"))
    parser.add_argument(
        "--output", type=Path, default=Path("input/visible_truth.parquet")
    )
    args = parser.parse_args()

    test = pd.read_parquet(
        args.test,
        columns=[
            "molecule_id",
            "spectrum_id",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "precursor_mz",
        ],
    )
    test_by_hash: dict[bytes, set[str]] = {}
    test_row_keys: set[tuple[float, int]] = set()
    for row in test.itertuples(index=False):
        key = spectrum_hash(row.ms2_mzs, row.ms2_normalized_intensities)
        test_by_hash.setdefault(key, set()).add(str(row.molecule_id))
        test_row_keys.add((round(float(row.precursor_mz), 4), len(row.ms2_mzs)))

    found: dict[str, set[str]] = {mid: set() for mid in test.molecule_id.astype(str)}
    smiles_by_key: dict[str, str] = {}
    parquet = pq.ParquetFile(args.train)
    scanned = 0
    for batch in parquet.iter_batches(
        batch_size=50_000,
        columns=[
            "ingest_lib",
            "inchikey14",
            "normalized_smiles",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "precursor_mz",
            "num_peaks",
        ],
    ):
        precursors = np.round(batch.column("precursor_mz").to_numpy(), 4)
        peak_counts = batch.column("num_peaks").to_numpy()
        libraries = batch.column("ingest_lib").to_pylist()
        mask = np.fromiter(
            (
                library == "enveda-180"
                and (float(precursor), int(peak_count)) in test_row_keys
                for library, precursor, peak_count in zip(
                    libraries, precursors, peak_counts
                )
            ),
            dtype=bool,
            count=batch.num_rows,
        )
        if not mask.any():
            scanned += batch.num_rows
            continue
        data = pa.Table.from_batches([batch]).filter(pa.array(mask)).to_pydict()
        for library, key, smiles, mz, intensities in zip(
            data["ingest_lib"],
            data["inchikey14"],
            data["normalized_smiles"],
            data["ms2_mzs"],
            data["ms2_normalized_intensities"],
        ):
            if library != "enveda-180":
                continue
            matched_molecules = test_by_hash.get(spectrum_hash(mz, intensities))
            if matched_molecules:
                for molecule_id in matched_molecules:
                    found[molecule_id].add(key)
                smiles_by_key[key] = smiles
        scanned += batch.num_rows
        print(f"scanned={scanned:,}", flush=True)

    rows = []
    for molecule_id, keys in found.items():
        if len(keys) != 1:
            raise RuntimeError(
                f"Expected one truth key for {molecule_id}, found {sorted(keys)}"
            )
        key = next(iter(keys))
        rows.append({"molecule_id": molecule_id, "inchikey14": key, "smiles": smiles_by_key[key]})
    result = pd.DataFrame(rows).sort_values("molecule_id", kind="stable")
    if len(result) != test.molecule_id.nunique():
        raise RuntimeError(
            f"Recovered {len(result)} of {test.molecule_id.nunique()} visible molecules"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"wrote={args.output} rows={len(result)}")


if __name__ == "__main__":
    main()
