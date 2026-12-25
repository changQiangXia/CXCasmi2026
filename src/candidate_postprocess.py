"""Conservative post-processors for the Enveda CASMI 2026 candidate lists.

The functions operate on a completed V66AG-family prediction. They never read
labels and only modify the head of a small, explicitly gated subset.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.optimize import linear_sum_assignment


RDLogger.DisableLog("rdApp.*")
_TAUTOMERS = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=200_000)
def metric_key(smiles: str) -> str | None:
    """Connectivity key used by the official metric."""
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        Chem.RemoveStereochemistry(molecule)
        key = Chem.MolToInchiKey(_TAUTOMERS.Canonicalize(molecule))[:14]
        return key or None
    except (TypeError, ValueError, RuntimeError):
        return None


def stable_unique(
    values: Iterable[str],
    identity_fn: Callable[[str], str | None] = metric_key,
) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for smiles in values:
        key = identity_fn(smiles)
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append(smiles)
        if len(out) == 25:
            break
    return out


def load_submission(path: Path) -> dict[str, list[str]]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"Unexpected columns in {path}: {list(frame.columns)}")
    if frame.molecule_id.duplicated().any():
        raise ValueError(f"Duplicate molecule IDs in {path}")
    result: dict[str, list[str]] = {}
    for molecule_id, text in frame.itertuples(index=False, name=None):
        values = [value for value in text.split(";") if value]
        if not 1 <= len(values) <= 25:
            raise ValueError(f"Invalid candidate count for {molecule_id}: {len(values)}")
        result[str(molecule_id)] = values
    return result


def save_submission(values: Mapping[str, Sequence[str]], path: Path) -> None:
    rows = []
    for molecule_id, candidates in values.items():
        candidates = list(candidates)
        if not 1 <= len(candidates) <= 25:
            raise ValueError(f"Invalid candidate count for {molecule_id}: {len(candidates)}")
        if any(not candidate or ";" in candidate for candidate in candidates):
            raise ValueError(f"Invalid SMILES separator for {molecule_id}")
        rows.append((molecule_id, ";".join(candidates)))
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".pending")
    pd.DataFrame(rows, columns=["molecule_id", "smiles"]).to_csv(pending, index=False)
    pending.replace(path)


def load_candidate_support(
    evidence: pd.DataFrame,
    window: int = 3,
) -> dict[tuple[str, str], int]:
    """Candidate-specific support from the three independent retrieval engines."""
    result: dict[tuple[str, str], int] = {}
    required = {
        "molecule_id",
        "metric_key",
        "main_rank",
        "engine2_rank",
        "pubchem_rank",
    }
    if not required.issubset(evidence.columns):
        missing = sorted(required.difference(evidence.columns))
        raise ValueError(f"Candidate evidence is missing columns: {missing}")
    if "processed" in evidence.columns:
        evidence = evidence[evidence.processed.fillna(False).astype(bool)]
    for row in evidence.itertuples(index=False):
        key = getattr(row, "metric_key", None)
        if not key:
            continue
        ranks = (
            getattr(row, "main_rank", 0),
            getattr(row, "engine2_rank", 0),
            getattr(row, "pubchem_rank", 0),
        )
        result[(str(row.molecule_id), str(key))] = sum(
            0 < int(rank) <= window for rank in ranks if pd.notna(rank)
        )
    return result


def load_query_features(frame: pd.DataFrame) -> dict[str, dict]:
    """Small label-free query summaries used to widen guards on fragile inputs."""
    required = {"molecule_id", "adduct", "ionization_mode"}
    if not required.issubset(frame.columns):
        return {}
    result: dict[str, dict] = {}
    for molecule_id, rows in frame.groupby("molecule_id", sort=False):
        modes = {str(mode) for mode in rows.ionization_mode.dropna().unique()}
        adducts = {str(adduct) for adduct in rows.adduct.dropna().unique()}
        result[str(molecule_id)] = {
            "n_spectra": int(len(rows)),
            "has_both_modes": int({"positive", "negative"} <= modes),
            "n_unique_adducts": len(adducts),
        }
    return result


def _z_map(record: Mapping, values_name: str, fz_name: str) -> dict[str, float]:
    keys = record.get(values_name) or []
    values = record.get(fz_name) or []
    mean = float(record.get("fz_mean", 0.0))
    spread = float(record.get("fz_sd", 0.0))
    if not math.isfinite(spread) or abs(spread) < 1e-12:
        return {}
    return {
        str(key): (float(value) - mean) / spread
        for key, value in zip(keys, values)
        if key and value is not None and math.isfinite(float(value))
    }


def virtual_z_maps(record: Mapping) -> tuple[dict[str, float], dict[str, float]]:
    return (
        _z_map(record, "keys", "fz"),
        _z_map(record, "tower_keys", "tower_fz"),
    )


def _record_parent_evidence(record: Mapping, index: int = 0) -> float:
    values = record.get("ps") or []
    if index >= len(values):
        return 0.0
    try:
        value = float(values[index])
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def promote_identity(
    candidates: Sequence[str],
    identity: str,
    identity_fn: Callable[[str], str | None] = metric_key,
) -> list[str]:
    values = list(candidates)
    position = next(
        (index for index, smiles in enumerate(values) if identity_fn(smiles) == identity),
        None,
    )
    if position is None:
        return values
    return [values[position], *values[:position], *values[position + 1 :]]


def exact_vt_tail_restore(
    current: Mapping[str, Sequence[str]],
    before_vt: Mapping[str, Sequence[str]],
    cutoff: int = 4,
    identity_fn: Callable[[str], str | None] = metric_key,
) -> dict[str, list[str]]:
    """Reproduce the scored V66AG 0.517 finalization without importing vt_core."""
    if cutoff < 0:
        raise ValueError("cutoff must be non-negative")
    return {
        molecule_id: stable_unique(
            list(candidates)[:cutoff]
            + list(before_vt.get(molecule_id, []))
            + list(candidates)[cutoff:],
            identity_fn=identity_fn,
        )
        for molecule_id, candidates in current.items()
    }


def audit_candidate_application(
    original: Mapping[str, Sequence[str]],
    revised: Mapping[str, Sequence[str]],
    report: Mapping,
    identity_fn: Callable[[str], str | None] = metric_key,
) -> dict:
    """Fail closed if a candidate violates its row, set, count, or cap contract."""
    if list(original) != list(revised):
        raise ValueError("Candidate application changed molecule row order")

    changed_rows = 0
    changed_heads = 0
    for molecule_id, before_values in original.items():
        before = list(before_values)
        after = list(revised[molecule_id])
        if len(before) != len(after):
            raise ValueError(
                f"Candidate count changed for {molecule_id}: {len(before)} -> {len(after)}"
            )
        if Counter(before) != Counter(after):
            raise ValueError(
                f"Candidate membership changed for {molecule_id}"
            )
        changed_rows += int(before != after)
        before_head = identity_fn(before[0]) or before[0]
        after_head = identity_fn(after[0]) or after[0]
        changed_heads += int(before_head != after_head)

    counts = report.get("counts", {})
    reported_heads = int(counts.get("changed_heads", 0))
    if reported_heads != changed_heads:
        raise ValueError(
            "Candidate head-change receipt mismatch: "
            f"reported {reported_heads}, observed {changed_heads}"
        )
    if changed_rows != changed_heads:
        raise ValueError(
            "Candidate changed a non-head list position: "
            f"{changed_rows} rows, {changed_heads} heads"
        )
    max_changes = int(report.get("params", {}).get("max_changes", 0))
    if changed_heads > max_changes:
        raise ValueError(
            f"Candidate changed {changed_heads} heads above cap {max_changes}"
        )
    return {
        "rows": len(revised),
        "changed_rows": changed_rows,
        "changed_heads": changed_heads,
        "max_changes": max_changes,
        "candidate_membership_preserved": True,
    }


@dataclass(frozen=True)
class GapGateParams:
    min_vt_advantage: float = 1.5
    min_vt_z: float = 1.0
    min_parent_evidence: float = 0.10
    support_window: int = 3
    support_margin: int = 2
    max_challenger_rank: int = 2
    single_spectrum_parent_floor: float = 0.30
    single_spectrum_change_cap: int = 1
    max_changes: int = 4


def apply_gap_gated_heads(
    current: Mapping[str, Sequence[str]],
    vt_records: Mapping[str, Mapping],
    support_scores: Mapping[tuple[str, str], int],
    params: GapGateParams | None = None,
    identity_fn: Callable[[str], str | None] = metric_key,
    query_features: Mapping[str, Mapping] | None = None,
) -> tuple[dict[str, list[str]], dict]:
    """Promote a supported VT head only when it is stronger than the incumbent.

    The candidate set is preserved. If the VT head is absent from the current
    25, the molecule is skipped rather than sacrificing a tail candidate.
    """
    params = params or GapGateParams()
    revised = {str(mid): list(values) for mid, values in current.items()}
    counts: Counter[str] = Counter()
    events: list[dict] = []
    eligible: list[dict] = []
    query_features = query_features or {}
    single_spectrum_changes = 0

    for molecule_id, values in current.items():
        record = vt_records.get(str(molecule_id))
        if not record or not record.get("smiles") or not values:
            counts["no_vt_record"] += 1
            continue
        incumbent_smiles = values[0]
        challenger_smiles = record["smiles"][0]
        incumbent = identity_fn(incumbent_smiles)
        challenger = identity_fn(challenger_smiles)
        if not incumbent or not challenger:
            counts["unparseable_head"] += 1
            continue
        if incumbent == challenger:
            counts["heads_agree"] += 1
            continue

        counts["head_conflict"] += 1
        z_vt, z_tower = virtual_z_maps(record)
        incumbent_z = z_vt.get(incumbent, z_tower.get(incumbent))
        challenger_z = z_vt.get(challenger)
        if incumbent_z is None or challenger_z is None:
            counts["missing_z"] += 1
            continue

        incumbent_support = int(
            support_scores.get((str(molecule_id), incumbent), 0)
        )
        challenger_support = int(
            support_scores.get((str(molecule_id), challenger), 0)
        )
        parent = _record_parent_evidence(record, 0)
        advantage = challenger_z - incumbent_z
        query = query_features.get(str(molecule_id), {})
        # Missing query metadata must fail toward the stricter single-spectrum
        # guard, rather than silently disabling the parent-evidence floor.
        n_spectra = max(1, int(query.get("n_spectra", 1)))
        event = {
            "molecule_id": str(molecule_id),
            "incumbent": incumbent,
            "challenger": challenger,
            "incumbent_z": incumbent_z,
            "challenger_z": challenger_z,
            "advantage": advantage,
            "incumbent_support": incumbent_support,
            "challenger_support": challenger_support,
            "parent_evidence": parent,
            "n_spectra": n_spectra,
            "has_both_modes": int(query.get("has_both_modes", 0)),
            "n_unique_adducts": int(query.get("n_unique_adducts", 0)),
        }

        if incumbent_support - challenger_support >= params.support_margin:
            counts["blocked_by_engine_support"] += 1
            event["decision"] = "keep_incumbent_engine_support"
            events.append(event)
            continue
        if challenger_z < params.min_vt_z:
            counts["blocked_by_absolute_vt_z"] += 1
            event["decision"] = "keep_incumbent_absolute_vt_z"
            events.append(event)
            continue
        if advantage < params.min_vt_advantage:
            counts["blocked_by_gap"] += 1
            event["decision"] = "keep_incumbent_gap"
            events.append(event)
            continue
        required_parent = params.min_parent_evidence
        if n_spectra == 1:
            required_parent = max(required_parent, params.single_spectrum_parent_floor)
        if parent < required_parent:
            counts["blocked_by_parent_evidence"] += 1
            event["required_parent_evidence"] = required_parent
            event["decision"] = "keep_incumbent_parent"
            events.append(event)
            continue
        challenger_positions = [
            position
            for position, smiles in enumerate(values, start=1)
            if identity_fn(smiles) == challenger
        ]
        if not challenger_positions:
            counts["blocked_missing_candidate"] += 1
            event["decision"] = "keep_incumbent_candidate_set"
            events.append(event)
            continue
        challenger_position = challenger_positions[0]
        if challenger_position > params.max_challenger_rank:
            counts["blocked_by_challenger_rank"] += 1
            event["decision"] = "keep_incumbent_challenger_depth"
            event["challenger_rank"] = challenger_position
            events.append(event)
            continue

        event["decision"] = "candidate"
        event["challenger_rank"] = challenger_position
        eligible.append(event)

    eligible.sort(key=lambda item: (-item["advantage"], item["molecule_id"]))
    for event in eligible:
        if counts["changed_heads"] >= params.max_changes:
            counts["blocked_by_change_cap"] += 1
            event["decision"] = "keep_incumbent_change_cap"
            events.append(event)
            continue
        if (
            event["n_spectra"] == 1
            and single_spectrum_changes >= params.single_spectrum_change_cap
        ):
            counts["blocked_by_single_spectrum_cap"] += 1
            event["decision"] = "keep_incumbent_single_spectrum_cap"
            events.append(event)
            continue
        molecule_id = event["molecule_id"]
        revised[molecule_id] = promote_identity(
            revised[molecule_id], event["challenger"], identity_fn=identity_fn
        )
        counts["changed_heads"] += 1
        single_spectrum_changes += int(event["n_spectra"] == 1)
        event["decision"] = "promoted_challenger"
        events.append(event)

    counts["molecules"] = len(current)
    return revised, {
        "mode": "gap_gated_heads",
        "params": asdict(params),
        "counts": dict(counts),
        "events": sorted(events, key=lambda item: item["molecule_id"]),
    }


@dataclass(frozen=True)
class UniqueAssignmentParams:
    top_k: int = 2
    support_weight: float = 0.25
    vt_weight: float = 0.10
    max_component_size: int = 64
    max_changes: int = 4


def _sigmoid(value: float) -> float:
    value = min(8.0, max(-8.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _confidence(
    rank: int,
    identity: str,
    molecule_id: str,
    support_scores: Mapping[tuple[str, str], int],
    z_vt: Mapping[str, float],
    params: UniqueAssignmentParams,
) -> float:
    base = 1.0 / rank
    support = float(support_scores.get((molecule_id, identity), 0))
    z_signal = _sigmoid(z_vt.get(identity, 0.0)) - 0.5
    # The tiny rank term breaks exact ties in favor of the incumbent order
    # without materially changing any support or VT decision.
    return (
        base
        + params.support_weight * support
        + params.vt_weight * z_signal
        + 1e-6 / rank
    )


def _assign_component(
    molecule_ids: Sequence[str],
    candidate_ranks: Mapping[str, Mapping[str, int]],
    support_scores: Mapping[tuple[str, str], int],
    vt_records: Mapping[str, Mapping],
    params: UniqueAssignmentParams,
) -> dict[str, str]:
    identities = sorted(
        {
            identity
            for molecule_id in molecule_ids
            for identity in candidate_ranks[molecule_id]
        }
    )
    if not identities:
        return {}
    n_rows, n_real = len(molecule_ids), len(identities)
    # One private dummy per row guarantees a feasible assignment when all real
    # candidates are taken by higher-confidence claimants.
    cost = np.zeros((n_rows, n_real + n_rows), dtype=np.float64)
    missing = -1e6
    for row, molecule_id in enumerate(molecule_ids):
        z_vt, _ = virtual_z_maps(vt_records.get(molecule_id, {}))
        for column, identity in enumerate(identities):
            rank = candidate_ranks[molecule_id].get(identity)
            if rank is None:
                cost[row, column] = missing
            else:
                cost[row, column] = _confidence(
                    rank, identity, molecule_id, support_scores, z_vt, params
                )
        cost[row, n_real + row] = 0.0
    rows, columns = linear_sum_assignment(-cost)
    assigned: dict[str, str] = {}
    for row, column in zip(rows, columns):
        if column < n_real:
            assigned[molecule_ids[row]] = identities[column]
    return assigned


def apply_global_unique_heads(
    current: Mapping[str, Sequence[str]],
    processed_ids: Iterable[str],
    evidence: pd.DataFrame,
    vt_records: Mapping[str, Mapping] | None = None,
    params: UniqueAssignmentParams | None = None,
    identity_fn: Callable[[str], str | None] = metric_key,
) -> tuple[dict[str, list[str]], dict]:
    """Resolve Rank-1 collisions with exact matching inside each component.

    Only processed molecules can enter the assignment. This prevents placeholder
    rows from manufacturing hundreds of false duplicate claims during a Kaggle
    commit smoke run. Candidate lists keep their original membership.
    """
    params = params or UniqueAssignmentParams()
    vt_records = vt_records or {}
    support_scores = load_candidate_support(evidence)
    revised = {str(mid): list(values) for mid, values in current.items()}
    processed = sorted(
        {
            str(mid)
            for mid in processed_ids
            if str(mid) in current and current[str(mid)]
        }
    )
    candidate_ranks: dict[str, dict[str, int]] = {}
    top_claims: dict[str, list[str]] = defaultdict(list)
    counts: Counter[str] = Counter()

    for molecule_id in processed:
        identities: dict[str, int] = {}
        for rank, smiles in enumerate(current[molecule_id][: params.top_k], start=1):
            identity = identity_fn(smiles)
            if identity and identity not in identities:
                identities[identity] = rank
        candidate_ranks[molecule_id] = identities
        if identities:
            top_identity = next(iter(identities))
            top_claims[top_identity].append(molecule_id)

    candidate_to_molecules: dict[str, list[str]] = defaultdict(list)
    for molecule_id, identities in candidate_ranks.items():
        for identity in identities:
            candidate_to_molecules[identity].append(molecule_id)

    parent = {molecule_id: molecule_id for molecule_id in processed}

    def find(molecule_id: str) -> str:
        while parent[molecule_id] != molecule_id:
            parent[molecule_id] = parent[parent[molecule_id]]
            molecule_id = parent[molecule_id]
        return molecule_id

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    for claimants in candidate_to_molecules.values():
        if len(claimants) > 1:
            first = claimants[0]
            for claimant in claimants[1:]:
                union(first, claimant)

    connected: dict[str, list[str]] = defaultdict(list)
    for molecule_id in processed:
        connected[find(molecule_id)].append(molecule_id)
    collision_seeds = {
        molecule_id
        for claimants in top_claims.values()
        if len(claimants) > 1
        for molecule_id in claimants
    }
    components = []
    oversized_components = 0
    for members in connected.values():
        if not collision_seeds.intersection(members):
            continue
        if len(members) > params.max_component_size:
            oversized_components += 1
            continue
        components.append(sorted(members))
    counts["processed_molecules"] = len(processed)
    counts["collision_components"] = len(components)
    counts["collision_molecules"] = sum(len(values) for values in components)
    counts["oversized_components"] = oversized_components
    planned: list[tuple[float, list[str], dict[str, str]]] = []

    for component in components:
        assigned = _assign_component(
            component,
            candidate_ranks,
            support_scores,
            vt_records,
            params,
        )
        if len(assigned) != len(component):
            counts["skipped_infeasible_components"] += 1
            counts["skipped_infeasible_molecules"] += len(component)
            continue
        component_events = []
        for molecule_id in component:
            incumbent = next(iter(candidate_ranks[molecule_id]))
            challenger = assigned.get(molecule_id)
            if not challenger or challenger == incumbent:
                counts["kept_head"] += 1
                continue
            component_events.append(
                {
                    "molecule_id": molecule_id,
                    "incumbent": incumbent,
                    "assigned": challenger,
                    "incumbent_rank": candidate_ranks[molecule_id].get(incumbent),
                    "assigned_rank": candidate_ranks[molecule_id].get(challenger),
                }
            )
        if component_events:
            priority = float(
                sum(
                    support_scores.get((event["molecule_id"], event["assigned"]), 0)
                    for event in component_events
                )
            )
            planned.append((priority, component, assigned))

    events: list[dict] = []
    planned.sort(key=lambda item: (-item[0], item[1]))
    for priority, component, assigned in planned:
        component_changes = [
            molecule_id
            for molecule_id in component
            if assigned.get(molecule_id)
            and assigned[molecule_id] != next(iter(candidate_ranks[molecule_id]))
        ]
        if counts["changed_heads"] + len(component_changes) > params.max_changes:
            counts["blocked_by_change_cap"] += len(component_changes)
            counts["blocked_components_by_change_cap"] += 1
            continue
        for molecule_id in component:
            incumbent = next(iter(candidate_ranks[molecule_id]))
            challenger = assigned.get(molecule_id)
            if not challenger or challenger == incumbent:
                continue
            revised[molecule_id] = promote_identity(
                revised[molecule_id], challenger, identity_fn=identity_fn
            )
            counts["changed_heads"] += 1
            events.append(
                {
                    "molecule_id": molecule_id,
                    "incumbent": incumbent,
                    "assigned": challenger,
                    "incumbent_rank": candidate_ranks[molecule_id].get(incumbent),
                    "assigned_rank": candidate_ranks[molecule_id].get(challenger),
                    "component_priority": priority,
                }
            )

    return revised, {
        "mode": "global_unique_heads",
        "params": asdict(params),
        "counts": dict(counts),
        "events": events,
    }


def build_candidate(
    mode: str,
    submission_path: Path,
    evidence_path: Path,
    vt_path: Path | None,
    output_path: Path,
    report_path: Path,
) -> dict:
    current = load_submission(submission_path)
    evidence = pd.read_parquet(evidence_path)
    vt_records = {}
    if vt_path is not None and vt_path.is_file():
        vt_records = json.loads(vt_path.read_text(encoding="utf8"))
    if mode == "gap_gate":
        query_path = submission_path.parent / "effective_query_spectra.parquet"
        query_features = (
            load_query_features(pd.read_parquet(query_path))
            if query_path.is_file()
            else {}
        )
        revised, report = apply_gap_gated_heads(
            current,
            vt_records,
            load_candidate_support(evidence),
            query_features=query_features,
        )
    elif mode == "global_unique":
        processed = evidence.loc[
            evidence.processed.fillna(False).astype(bool), "molecule_id"
        ].astype(str)
        revised, report = apply_global_unique_heads(
            current, processed, evidence, vt_records
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")
    report["audit"] = audit_candidate_application(current, revised, report)
    save_submission(revised, output_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf8"
    )
    return report
