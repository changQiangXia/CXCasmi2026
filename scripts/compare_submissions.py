#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metric import canonicalize_smiles_to_ik14  # noqa: E402


def reciprocal_rank(candidates: str, truth_key: str, max_rank: int = 25) -> float:
    for rank, smiles in enumerate(candidates.split(";")[:max_rank], start=1):
        if canonicalize_smiles_to_ik14(smiles) == truth_key:
            return 1.0 / rank
    return 0.0


def read_submission(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
    if frame.molecule_id.duplicated().any():
        raise ValueError(f"Duplicate molecule IDs in {path}")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    solution = pd.read_parquet(args.solution)
    truth = {
        str(mid): canonicalize_smiles_to_ik14(smiles)
        for mid, smiles in solution[["molecule_id", "smiles"]].itertuples(index=False)
    }
    if any(key is None for key in truth.values()):
        raise ValueError("Solution contains unparseable SMILES")

    baseline = read_submission(args.baseline).set_index("molecule_id")
    candidate = read_submission(args.candidate).set_index("molecule_id")
    ids = list(truth)
    if set(baseline.index) != set(ids) or set(candidate.index) != set(ids):
        raise ValueError("Submission molecule IDs do not match the solution")

    base_rr = np.array(
        [reciprocal_rank(baseline.loc[mid, "smiles"], truth[mid]) for mid in ids]
    )
    cand_rr = np.array(
        [reciprocal_rank(candidate.loc[mid, "smiles"], truth[mid]) for mid in ids]
    )
    delta = cand_rr - base_rr
    rng = np.random.default_rng(args.seed)
    bootstrap = np.array(
        [
            delta[rng.integers(0, len(delta), len(delta))].mean()
            for _ in range(args.bootstrap)
        ]
    )
    changed = [
        baseline.loc[mid, "smiles"] != candidate.loc[mid, "smiles"] for mid in ids
    ]
    changed_top1 = [
        baseline.loc[mid, "smiles"].split(";")[0]
        != candidate.loc[mid, "smiles"].split(";")[0]
        for mid in ids
    ]
    report = {
        "molecules": len(ids),
        "baseline_mrr25": float(base_rr.mean()),
        "candidate_mrr25": float(cand_rr.mean()),
        "delta": float(delta.mean()),
        "delta_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "improved": int((delta > 0).sum()),
        "worsened": int((delta < 0).sum()),
        "changed_lists": int(sum(changed)),
        "changed_rank1": int(sum(changed_top1)),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

