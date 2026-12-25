#!/usr/bin/env python3
"""T5: MS2-Verified Class-3 Analog Rescue (Upgrading koushikrudra 0.521 N34-A with FRNet + DreaMS-MSAlign v2).

Key upgrade over public koushikrudra 0.521 N34-A:
  - Public N34-A blindly inserts the #1 analog_ranker3 candidate at Rank 2 for top 50% of
    direct < 0.80 molecules, risking Class-2 Rank-2->3 regressions on false-positive analogs.
  - Our MS2-Verified Analog Rescue evaluates up to top-5 generated biotransformation analogs
    with unlocked FRNet (S1-v2 & S2-v2) + 5-fold DreaMS-MSAlign v2 (S2-v2):
      * Rank-1 is ALWAYS hard-locked (zero Rank-1 risk).
      * Class-1 molecules (library_max >= 0.85 or direct >= 0.80) are ALWAYS untouched.
      * Tier-1 (pred >= -0.50 AND ms2_corrob >= +0.35): corroborated above pool -> Rank 2.
      * Tier-2 (pred >= -0.25 AND ms2_corrob >=  0.00): MS2-consistent -> Rank 4 (zero risk to Ranks 1-3).
      * Tier-3 (ms2_corrob < 0.0): contradicted by MS/MS -> REJECTED (non-degradation gate).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")


def _canon_metric_key(smiles: str, te: Any) -> str:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return ""
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToInchiKey(te.Canonicalize(mol))[:14]
    except Exception:
        return ""


def apply_ms2_verified_analog_rescue(
    submission: dict[str, list[str]],
    analog_cands: dict[str, dict[str, Any]],
    *,
    lib_max_by_mid: dict[str, float],
    pool_ms2_stats: dict[str, dict[str, float]],
    score_analog_fn: Callable[[str, list[str]], dict[str, np.ndarray]],
    live: bool = True,
    direct_tau: float = 0.80,
    lib_tau: float = 0.85,
    min_pred_tier1: float = -0.50,
    min_pred_tier2: float = -0.25,
    corrob_tier1: float = 0.35,
    corrob_tier2: float = 0.00,
    top_share: float = 0.50,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Run MS2-verified Class-3 analog rescue on a reranked submission dict.

    Args:
        submission: {molecule_id: [smiles_1, ..., smiles_k]} (Rank-1 is strictly preserved).
        analog_cands: parsed analog_cands.json ({mid: {'direct': float, 'cands': {ik14: pred}, 'smiles': {ik14: smi}}}).
        lib_max_by_mid: {molecule_id: library_max}.
        pool_ms2_stats: {molecule_id: {'fr_med': float, 'fr_std': float, 'dreams_med': float, 'dreams_std': float}}.
        score_analog_fn: callable(mid, smiles_list) -> {'fr': np.ndarray, 'dreams': Optional[np.ndarray]}.
        live: True during Kaggle hidden-test rerun; False during commit dry run (exercises scoring, does not mutate).
    """
    te = rdMolStandardize.TautomerEnumerator()
    audit: dict[str, Any] = dict(
        live=bool(live),
        eligible_mols=0,
        scored_analogs=0,
        rejected_by_ms2=0,
        tier1_rank2=0,
        tier2_rank4=0,
        already_top=0,
        moved_existing=0,
        inserted_novel=0,
        changed=0,
        errors=0,
    )

    eff_direct_tau = direct_tau if live else 2.0
    eff_lib_tau = lib_tau if live else 2.0

    # Collect MS2-verified analog candidates per eligible molecule
    verified_proposals: list[tuple[float, str, str, str, int, float, float]] = []

    for mid, cur_list in submission.items():
        mid_s = str(mid)
        if len(cur_list) < 2:
            continue
        if float(lib_max_by_mid.get(mid_s, 0.0)) >= eff_lib_tau:
            continue
        a = analog_cands.get(mid_s)
        if not isinstance(a, dict):
            continue
        if float(a.get("direct", 1.0)) >= eff_direct_tau:
            continue
        cands_map = a.get("cands") or {}
        smiles_map = a.get("smiles") or {}
        if not cands_map or not smiles_map:
            continue

        # Top-5 analogs with valid SMILES & pred >= min_pred_tier1
        cand_items = []
        for ik, pr in sorted(cands_map.items(), key=lambda kv: -float(kv[1]))[:5]:
            smi = smiles_map.get(ik)
            if smi and isinstance(smi, str) and float(pr) >= min_pred_tier1:
                cand_items.append((str(ik), str(smi), float(pr)))
        if not cand_items:
            continue

        audit["eligible_mols"] += 1
        try:
            smis = [x[1] for x in cand_items]
            scores = score_analog_fn(mid_s, smis)
            fr_arr = np.asarray(scores.get("fr", np.full(len(smis), np.nan)), dtype=np.float64)
            dr_raw = scores.get("dreams")
            dr_arr = np.asarray(dr_raw, dtype=np.float64) if dr_raw is not None else None
            audit["scored_analogs"] += len(smis)
        except Exception:
            audit["errors"] += 1
            continue

        st = pool_ms2_stats.get(mid_s, {})
        fr_med = float(st.get("fr_med", np.nan))
        fr_std = max(float(st.get("fr_std", 0.25)), 0.15)
        dr_med = float(st.get("dreams_med", np.nan))
        dr_std = max(float(st.get("dreams_std", 0.08)), 0.05)

        best_choice = None
        for idx, (ik, smi, pr) in enumerate(cand_items):
            z_parts = []
            if idx < len(fr_arr) and math.isfinite(fr_arr[idx]) and math.isfinite(fr_med):
                z_parts.append(float(np.clip((fr_arr[idx] - fr_med) / fr_std, -3.0, 3.0)))
            if dr_arr is not None and idx < len(dr_arr) and math.isfinite(dr_arr[idx]) and math.isfinite(dr_med):
                z_parts.append(float(np.clip((dr_arr[idx] - dr_med) / dr_std, -3.0, 3.0)))
            if not z_parts:
                continue
            corrob = float(np.mean(z_parts))
            slot = None
            if pr >= min_pred_tier1 and corrob >= corrob_tier1:
                slot = 2
            elif pr >= min_pred_tier2 and corrob >= corrob_tier2:
                slot = 4
            if slot is None:
                continue
            priority = pr + 0.45 * corrob + (0.25 if slot == 2 else 0.0)
            if best_choice is None or priority > best_choice[0]:
                best_choice = (priority, mid_s, ik, smi, slot, pr, corrob)

        if best_choice is None:
            audit["rejected_by_ms2"] += 1
        else:
            verified_proposals.append(best_choice)

    verified_proposals.sort(key=lambda x: -x[0])
    keep_n = int(round(top_share * max(audit["eligible_mols"], len(verified_proposals))))
    if verified_proposals and keep_n == 0:
        keep_n = 1
    chosen = {p[1]: p for p in verified_proposals[:keep_n]}

    revised: dict[str, list[str]] = {}
    events: list[dict[str, Any]] = []
    for mid, cur_list in submission.items():
        mid_s = str(mid)
        prop = chosen.get(mid_s)
        if prop is None or not live:
            revised[mid_s] = list(cur_list)
            continue

        _, _, ik, smi, slot, pr, corrob = prop
        try:
            lst = list(cur_list)[:25]
            keys = [_canon_metric_key(s, te) for s in lst]
            new_k = _canon_metric_key(smi, te) or ik
            if new_k in keys[:slot]:
                audit["already_top"] += 1
                revised[mid_s] = list(cur_list)
                continue
            if new_k in keys:
                j = keys.index(new_k)
                s_move = lst.pop(j)
                out = lst[: slot - 1] + [s_move] + lst[slot - 1 :]
                audit["moved_existing"] += 1
            else:
                out = (lst[: slot - 1] + [smi] + lst[slot - 1 :])[:25]
                audit["inserted_novel"] += 1
            # Strict non-degradation invariants: Rank-1 locked, unique, non-empty
            if (
                out[0] != cur_list[0]
                or len(out) > 25
                or len(set(out)) != len(out)
                or any((not t) or (";" in t) for t in out)
            ):
                audit["errors"] += 1
                revised[mid_s] = list(cur_list)
                continue
            revised[mid_s] = out
            audit["changed"] += 1
            if slot == 2:
                audit["tier1_rank2"] += 1
            else:
                audit["tier2_rank4"] += 1
            events.append(
                {
                    "molecule_id": mid_s,
                    "slot": slot,
                    "analog_pred": round(pr, 4),
                    "ms2_corrob_z": round(corrob, 4),
                    "novel": new_k not in keys,
                }
            )
        except Exception:
            audit["errors"] += 1
            revised[mid_s] = list(cur_list)

    audit["events"] = events
    return revised, audit
