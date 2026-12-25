#!/usr/bin/env python3
"""Evaluate C1's VT gap gate on cached labelled natural-product panel heads.

The public panel does not ship spectra, but it does ship the exact A+B and
fold-safe FPNet logits used by the public replay. For the VT z-score this is
sufficient: vt_core scores candidate fingerprints against one query logit
vector. We therefore reuse the published panel logits and the VT tier arrays
to audit the C1 head gate without rerunning spectrum inference.

This is a stress/calibration experiment, not hidden-test validation. The
cached panel logits may have model-exposure caveats, and this script evaluates
only the top-2 mapped candidates required by C1. Parent-spectrum evidence is
not shipped with the panel, so callers must provide an explicit optimistic
value; the report says so.
"""

from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input"
PANEL = (
    INPUT
    / "datasets"
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
)
ASSETS = (
    INPUT
    / "datasets"
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
)
POOL = ASSETS / "casmi26-v2-pool"
V3_CODE = ASSETS / "casmi26-v3-models" / "code"
VT = INPUT / "datasets" / "ishankarnick-casmi26-vt0"
VT_LP = INPUT / "datasets" / "ishankarnick-casmi26-vtlp" / "vt_lp_e1.npy"
VT_SOURCE = ROOT / "notebooks" / "repro" / "parent_extracted" / "cell_34_decoded.py"
RUN = ROOT / "experiments" / "panel-vt-gap-20261203"

sys.path.insert(0, str(ROOT / "src"))
from candidate_postprocess import (  # noqa: E402
    GapGateParams,
    apply_gap_gated_heads,
    metric_key,
)


TF_LOGODDS = [
    0.3349, 0.012, -0.5537, 1.5497, 0.8356, 0.4212, 0.9076, 1.1692,
    0.7372, -2.5843, 0.8339, -0.707, -0.4079, -1.5684, -3.6609, -1.2318,
    -1.8971, -2.153, -1.303, 2.864, 0.7239, 0.5063, 1.513, -1.8454,
    -0.5629, -2.5182, -0.2552, -1.5874, -1.9209, -1.8493, -1.686,
    -1.3101, 2.9383, 2.6771, 2.7168, 2.4284, 3.7848, 4.179, 4.0729,
    4.0958, 3.4503, 4.0102, 3.9344, 2.7271, 3.4293,
]


def extract_vt_core() -> Path:
    """Materialize the exact embedded vt_core source into the run directory."""
    tree = ast.parse(VT_SOURCE.read_text(encoding="utf8"))
    embedded = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(t, ast.Name) and t.id == "_VT_FILES" for t in node.targets):
            embedded = ast.literal_eval(node.value)
            break
    if not embedded or "vt_core.py" not in embedded:
        raise RuntimeError("Embedded vt_core.py source not found")
    runtime = RUN / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    target = runtime / "vt_core.py"
    target.write_bytes(base64.b64decode(embedded["vt_core.py"]))
    return target


def load_vt_core(path: Path):
    spec = importlib.util.spec_from_file_location("panel_vt_core", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def decode_tier_rows(
    rows: list[int],
    offsets: np.ndarray,
    smiles: np.ndarray,
) -> dict[int, str]:
    result = {}
    for row in sorted(set(rows)):
        start, end = int(offsets[row]), int(offsets[row + 1])
        result[int(row)] = bytes(smiles[start:end]).decode("ascii")
    return result


def build_panel_heads() -> tuple[dict[str, list[str]], dict[str, str], pd.DataFrame]:
    candidates = pd.read_parquet(
        PANEL / "main_candidates.parquet",
        columns=[
            "scenario",
            "molecule",
            "rank",
            "candidate_key",
            "pool_row",
            "is_truth",
        ],
    )
    candidates = candidates[
        candidates.scenario == "structure_removed_from_pool"
    ].copy()
    candidates["molecule"] = candidates.molecule.astype(str)
    candidates["candidate_key"] = candidates.candidate_key.astype(str)

    pool_meta = pd.read_parquet(POOL / "pool_meta.parquet", columns=["key", "smiles"])
    pool_meta["key"] = pool_meta.key.astype(str)
    pool_smiles = dict(zip(pool_meta.key, pool_meta.smiles))

    pubchem = pd.read_parquet(
        PANEL / "pubchem_candidates.parquet",
        columns=["molecule", "scorer_key", "tier_row"],
    )
    pubchem["molecule"] = pubchem.molecule.astype(str)
    pubchem["scorer_key"] = pubchem.scorer_key.astype(str)
    pubchem = pubchem.drop_duplicates(["molecule", "scorer_key"])
    pubchem_by_key = {
        (str(mid), str(key)): int(row)
        for mid, key, row in pubchem.itertuples(index=False, name=None)
    }

    needed_pc_rows = []
    for row in candidates.itertuples(index=False):
        key = str(row.candidate_key)
        if key not in pool_smiles:
            tier_row = pubchem_by_key.get((str(row.molecule), key))
            if tier_row is not None:
                needed_pc_rows.append(tier_row)
    pc_off = np.load(ASSETS / "pubchem_tier__pc_off.npy", mmap_mode="r")
    pc_smiles = np.load(ASSETS / "pubchem_tier__pc_smiles.npy", mmap_mode="r")
    pc_map = decode_tier_rows(needed_pc_rows, pc_off, pc_smiles)

    current: dict[str, list[str]] = {}
    truth: dict[str, str] = {}
    rows_out = []
    for molecule_id, group in candidates.groupby("molecule", sort=False):
        group = group.sort_values("rank", kind="stable")
        mapped = []
        mapped_rows = []
        for row in group.itertuples(index=False):
            key = str(row.candidate_key)
            if key in pool_smiles:
                smiles = pool_smiles[key]
            else:
                tier_row = pubchem_by_key.get((str(molecule_id), key))
                smiles = pc_map.get(int(tier_row)) if tier_row is not None else None
            if not smiles or metric_key(smiles) != key:
                continue
            mapped.append(smiles)
            mapped_rows.append(row)
            if len(mapped) == 2:
                break
        if len(mapped) != 2:
            continue
        current[str(molecule_id)] = mapped
        truth_rows = [row for row in mapped_rows if bool(row.is_truth)]
        if truth_rows:
            truth[str(molecule_id)] = str(truth_rows[0].candidate_key)
        rows_out.append(
            {
                "molecule": str(molecule_id),
                "rank1": str(mapped_rows[0].candidate_key),
                "rank2": str(mapped_rows[1].candidate_key),
                "truth_in_top2": bool(truth_rows),
            }
        )
    return current, truth, pd.DataFrame(rows_out)


def init_worker(vt_dir: str, bits: str, pool_meta: str, code_dir: str, cfg: str) -> None:
    import panel_vt_core as vc

    vc.init_worker(
        vt_dir,
        bits,
        pool_meta,
        code_dir,
        TF_LOGODDS,
        json.loads(cfg),
    )


def score_one(task):
    import panel_vt_core as vc

    return vc.score_one_safe(task)


def reciprocal_rank(candidates: list[str], truth: str) -> float:
    for rank, smiles in enumerate(candidates, start=1):
        if metric_key(smiles) == truth:
            return 1.0 / rank
    return 0.0


def bootstrap_ci(before: np.ndarray, after: np.ndarray) -> list[float]:
    rng = np.random.default_rng(20261203)
    delta = after - before
    draws = np.array(
        [delta[rng.integers(0, len(delta), len(delta))].mean() for _ in range(10000)]
    )
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-molecules", type=int, default=0)
    parser.add_argument("--parent-evidence", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=RUN / "panel_vt_gap.json")
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)

    started = time.time()
    vt_core_path = extract_vt_core()
    load_vt_core(vt_core_path)
    print(f"loaded vt_core in {time.time() - started:.1f}s", flush=True)
    current, truth, head_audit = build_panel_heads()
    print(
        f"mapped heads {len(current)} molecules ({len(truth)} with truth) "
        f"in {time.time() - started:.1f}s",
        flush=True,
    )
    if args.max_molecules:
        keep = list(current)[: args.max_molecules]
        current = {mid: current[mid] for mid in keep}
        truth = {mid: value for mid, value in truth.items() if mid in current}
        head_audit = head_audit[head_audit.molecule.isin(current)].copy()
    panel = pd.read_parquet(PANEL / "panel.parquet")
    panel = panel[panel.molecule.astype(str).isin(current)]
    panel = panel.set_index(panel.molecule.astype(str))
    logits = np.load(PANEL / "panel_logits.npz")
    logit_index = {str(key): i for i, key in enumerate(logits["keys"])}

    tasks = []
    for molecule_id, tower in current.items():
        i = logit_index[str(molecule_id)]
        # ModelBank averages A, B and fold-0 equally. The cached `ab` vector is
        # already the A+B average, hence the 2:1 mixture.
        z = (
            2.0 * logits["ab"][i].astype(np.float32)
            + logits["fold0"][i].astype(np.float32)
        ) / 3.0
        target = float(panel.loc[str(molecule_id), "measured_neutral_mass"])
        tasks.append((str(molecule_id), target, z, tower))

    cfg = json.dumps(
        {
            "ERR_LO": -3.0,
            "ERR_HI": 4.6,
            "W_TF": 0.0,
            "W_NP": 0.0,
            "W_LP": 0.25,
            "LP_PATH": str(VT_LP),
            "K": 50,
            "SKIP_PC": False,
        }
    )
    records = {}
    ctx = mp.get_context("fork")
    print(f"scoring {len(tasks)} VT heads with {max(1, args.workers)} workers", flush=True)
    with ctx.Pool(
        max(1, args.workers),
        initializer=init_worker,
        initargs=(
            str(VT),
            str(POOL / "fp_bits.npy"),
            str(POOL / "pool_meta.parquet"),
            str(V3_CODE),
            cfg,
        ),
    ) as pool:
        for index, (molecule_id, record) in enumerate(
            pool.imap_unordered(score_one, tasks, chunksize=1), start=1
        ):
            if record is not None:
                record["ps"] = [float(args.parent_evidence)] * len(record["smiles"])
                records[str(molecule_id)] = record
            if index % 25 == 0:
                print(f"panel VT {index}/{len(tasks)}", flush=True)
    print(f"VT scoring complete in {time.time() - started:.1f}s", flush=True)

    query_features = {
        str(row.molecule): {
            "n_spectra": int(row.n_spectra),
            "has_both_modes": int(
                "positive" in str(row.modes) and "negative" in str(row.modes)
            ),
            "n_unique_adducts": len(str(row.adducts).split(";")),
        }
        for row in panel.itertuples(index=False)
    }
    variants = {}
    for label, params in {
        "default": GapGateParams(),
        "z_gap_only": GapGateParams(
            min_parent_evidence=0.0,
            single_spectrum_parent_floor=0.0,
        ),
    }.items():
        revised, receipt = apply_gap_gated_heads(
            current,
            records,
            {},
            params=params,
            query_features=query_features,
        )
        before = np.array(
            [reciprocal_rank(current[mid], truth[mid]) for mid in truth]
        )
        after = np.array(
            [reciprocal_rank(revised[mid], truth[mid]) for mid in truth]
        )
        variants[label] = {
            "molecules_evaluated": len(truth),
            "baseline_mrr25": float(before.mean()) if len(before) else 0.0,
            "mrr25": float(after.mean()) if len(after) else 0.0,
            "delta": float((after - before).mean()) if len(before) else 0.0,
            "delta_ci95": bootstrap_ci(before, after) if len(before) else [0.0, 0.0],
            "changed_heads": int(receipt["counts"].get("changed_heads", 0)),
            "counts": receipt["counts"],
            "events": receipt["events"],
            "params": receipt["params"],
        }
    report = {
        "status": "experimental_cached_panel_stress_test",
        "source": str(PANEL / "main_candidates.parquet"),
        "scenario": "structure_removed_from_pool",
        "scope": "mapped top-2 heads only; not full-pipeline validation",
        "z_mixture": "(2*cached_ab + cached_fold0) / 3",
        "parent_evidence_input": float(args.parent_evidence),
        "parent_evidence_note": "Panel has no spectra; this value is an explicit optimistic proxy.",
        "runtime_seconds": round(time.time() - started, 2),
        "head_audit_rows": int(len(head_audit)),
        "vt_records": len(records),
        "variants": variants,
    }
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
