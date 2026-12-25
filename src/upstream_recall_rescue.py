#!/usr/bin/env python3
"""Wave 3.3: Top-100 Upstream Recall Rescue + Strict RDKit metric_key Dedup & Backfill.

Harvests candidates dropped by upstream stages (`submission_before_vt.csv`,
`submission_before_agree.csv`, `submission_pre_icegl2.csv`, `vt_lists.json`,
`analog_cands.json`), removes stereoisomer/tautomer duplicate slots from Top-25,
backfills freed slots, and performs dual-orthogonal (DreaMS + FRNet) high-confidence
recall rescue for Class-2/3 molecules while strictly protecting Rank-1.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


def _read_sub_csv_map(path: Path) -> dict[str, list[str]]:
    if not path.is_file():
        return {}
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return {}
    if "molecule_id" not in df.columns:
        return {}
    col = "smiles" if "smiles" in df.columns else ("predicted_smiles" if "predicted_smiles" in df.columns else None)
    if col is None:
        return {}
    out: dict[str, list[str]] = {}
    for mid, raw in zip(df["molecule_id"].astype(str), df[col].astype(str)):
        sep = ";" if ";" in raw else " "
        out[mid] = [s.strip() for s in raw.split(sep) if s.strip()]
    return out


def collect_upstream_extra_candidates(
    work_dir: Path,
    current_sub: dict[str, list[str]],
    key_fn: Callable[[str], str | None],
    *,
    max_extra_per_mol: int = 24,
    vt_top_k: int = 10,
    analog_min_pred: float = -0.5,
) -> dict[str, list[dict[str, Any]]]:
    """Collect unique novel metric_key candidates dropped upstream per molecule_id."""
    before_vt = _read_sub_csv_map(work_dir / "submission_before_vt.csv")
    before_agree = _read_sub_csv_map(work_dir / "submission_before_agree.csv")
    pre_icegl = _read_sub_csv_map(work_dir / "submission_pre_icegl2.csv")

    analog_data: dict[str, Any] = {}
    an_path = work_dir / "analog_cands.json"
    if an_path.is_file():
        try:
            analog_data = json.loads(an_path.read_text(encoding="utf8"))
        except Exception:
            analog_data = {}

    vt_data: dict[str, Any] = {}
    vt_path = work_dir / "vt_lists.json"
    if vt_path.is_file():
        try:
            vt_data = json.loads(vt_path.read_text(encoding="utf8"))
        except Exception:
            vt_data = {}

    extras: dict[str, list[dict[str, Any]]] = {}
    for mid, cur_list in current_sub.items():
        mid_s = str(mid)
        cur_keys: set[str] = set()
        for s in cur_list[:25]:
            k = key_fn(s)
            if k:
                cur_keys.add(k)

        seen_extra: set[str] = set()
        mol_extras: list[dict[str, Any]] = []

        def _try_add(smi: str, source: str, upstream_score: float = 0.0) -> None:
            if len(mol_extras) >= max_extra_per_mol:
                return
            if not isinstance(smi, str) or not smi.strip() or ";" in smi:
                return
            k = key_fn(smi)
            if not k or k in cur_keys or k in seen_extra:
                return
            seen_extra.add(k)
            mol_extras.append(
                {
                    "smiles": smi.strip(),
                    "metric_key": k,
                    "source": source,
                    "upstream_score": float(upstream_score),
                }
            )

        # Priority 1: Candidates beyond rank 25 already in current_sub (if any)
        for rank_i, s in enumerate(cur_list[25:], start=26):
            _try_add(s, "tail_overflow", 1.0 / rank_i)

        # Priority 2: Real pool structures displaced by VT
        for rank_i, s in enumerate(before_vt.get(mid_s, [])[:35], start=1):
            _try_add(s, "before_vt", 1.0 / rank_i)

        # Priority 3: Candidates present pre-agree / pre-icegl2
        for src_name, src_map in (("before_agree", before_agree), ("pre_icegl2", pre_icegl)):
            for rank_i, s in enumerate(src_map.get(mid_s, [])[:35], start=1):
                _try_add(s, src_name, 1.0 / rank_i)

        # Priority 4: Analog Top-5 SMILES (from patched Cell 32/33 dump)
        an_rec = analog_data.get(mid_s)
        if isinstance(an_rec, dict) and isinstance(an_rec.get("smiles"), dict):
            cands_scores = an_rec.get("cands") or {}
            an_items = sorted(
                ((float(cands_scores.get(k, -9.0)), k, s) for k, s in an_rec["smiles"].items() if s),
                reverse=True,
            )
            for pred_v, _, s in an_items:
                if pred_v >= analog_min_pred:
                    _try_add(s, "analog", pred_v)

        # Priority 5: Virtual NP tier candidates
        vt_rec = vt_data.get(mid_s)
        if isinstance(vt_rec, dict) and isinstance(vt_rec.get("smiles"), list):
            vt_scores = vt_rec.get("s") or []
            for idx_v, s in enumerate(vt_rec["smiles"][:vt_top_k]):
                sv = float(vt_scores[idx_v]) if idx_v < len(vt_scores) else 0.0
                _try_add(s, "vt", sv)

        if mol_extras:
            extras[mid_s] = mol_extras
    return extras


def dedup_and_rescue_molecule(
    ranked_smiles: list[str],
    top25_dreams: np.ndarray,
    top25_fr: np.ndarray,
    extra_records: list[dict[str, Any]],
    key_fn: Callable[[str], str | None],
    *,
    library_max: float = 0.0,
    top_k: int = 25,
    rescue_lib_tau: float = 0.80,
    rescue_z_dreams: float = 1.35,
    rescue_z_fr: float = 0.60,
    rescue_max_ppm: float = 15.0,
    max_rescues: int = 2,
    enable_novel_rescue: bool = True,
) -> tuple[list[str], dict[str, int]]:
    """Deduplicate Top-25 by strict metric_key, backfill empty slots, and rescue high-confidence hits.

    Each item in `extra_records` should provide:
      smiles, metric_key, dreams_score, fr_score, phys_score (opt), abs_ppm (opt), source.
    """
    audit = {"dups_removed": 0, "backfilled": 0, "rescued": 0}
    clean_smiles: list[str] = []
    seen_keys: set[str] = set()
    kept_idx: list[int] = []

    for i, smi in enumerate(ranked_smiles[:top_k]):
        if not isinstance(smi, str) or not smi.strip() or ";" in smi:
            continue
        k = key_fn(smi) or f"RAW:{smi.strip()}"
        if k in seen_keys:
            audit["dups_removed"] += 1
            continue
        seen_keys.add(k)
        clean_smiles.append(smi.strip())
        kept_idx.append(i)

    if not clean_smiles:
        return ranked_smiles[:top_k], audit

    # Compute reference Top-25 distributions on finite kept candidates
    d_arr = np.asarray(top25_dreams, dtype=np.float64)[kept_idx] if len(top25_dreams) >= len(ranked_smiles[:top_k]) else np.array([], dtype=np.float64)
    f_arr = np.asarray(top25_fr, dtype=np.float64)[kept_idx] if len(top25_fr) >= len(ranked_smiles[:top_k]) else np.array([], dtype=np.float64)

    d_fin = d_arr[np.isfinite(d_arr)]
    f_fin = f_arr[np.isfinite(f_arr)]
    d_mu = float(d_fin.mean()) if len(d_fin) >= 2 else 0.0
    d_sd = float(max(d_fin.std(ddof=0), 0.05)) if len(d_fin) >= 2 else 1.0
    f_mu = float(f_fin.mean()) if len(f_fin) >= 2 else 0.0
    f_sd = float(max(f_fin.std(ddof=0), 0.10)) if len(f_fin) >= 2 else 1.0

    # Rank extra candidates by dual-channel z-consensus
    scored_extras: list[tuple[float, float, float, dict[str, Any]]] = []
    for rec in extra_records:
        k = rec.get("metric_key") or key_fn(str(rec.get("smiles", "")))
        if not k or k in seen_keys:
            continue
        ppm = float(rec.get("abs_ppm", 0.0))
        if math.isfinite(ppm) and ppm > rescue_max_ppm * 1.5:
            continue
        ds = float(rec.get("dreams_score", float("nan")))
        fs = float(rec.get("fr_score", float("nan")))
        ps = float(rec.get("phys_score", 0.0))
        zd = (ds - d_mu) / d_sd if math.isfinite(ds) and len(d_fin) >= 2 else float("nan")
        zf = (fs - f_mu) / f_sd if math.isfinite(fs) and len(f_fin) >= 2 else float("nan")
        consensus = (
            (0.60 * zd if math.isfinite(zd) else 0.0)
            + (0.35 * zf if math.isfinite(zf) else 0.0)
            + 0.05 * max(-2.0, min(2.0, ps))
        )
        scored_extras.append((consensus, zd, zf, rec))
    scored_extras.sort(key=lambda t: t[0], reverse=True)

    # Phase 1: Zero-risk backfill if duplicates freed slots or shortlist < top_k (skip Class-1 exact matches!)
    used_extra_keys: set[str] = set()
    if len(clean_smiles) < top_k and scored_extras and (audit["dups_removed"] > 0 or library_max < 0.90):
        for _, _, _, rec in scored_extras:
            if len(clean_smiles) >= top_k:
                break
            k = rec["metric_key"]
            if k in seen_keys or k in used_extra_keys:
                continue
            clean_smiles.append(rec["smiles"])
            seen_keys.add(k)
            used_extra_keys.add(k)
            audit["backfilled"] += 1

    # Phase 2: High-confidence dual-orthogonal recall rescue (ONLY on non-Class-1, NEVER displaces Rank-1)
    if enable_novel_rescue and library_max < rescue_lib_tau and len(clean_smiles) >= 3 and scored_extras:
        rescues_added = 0
        for consensus, zd, zf, rec in scored_extras:
            if rescues_added >= max_rescues:
                break
            k = rec["metric_key"]
            if k in seen_keys or k in used_extra_keys:
                continue
            ppm = float(rec.get("abs_ppm", 0.0))
            if math.isfinite(ppm) and ppm > rescue_max_ppm:
                continue
            # Require strict dual-orthogonal MS2 agreement
            has_d = math.isfinite(zd)
            has_f = math.isfinite(zf)
            if has_d and has_f:
                ok = (zd >= rescue_z_dreams) and (zf >= rescue_z_fr)
            elif has_d:
                ok = zd >= (rescue_z_dreams + 0.50)
            elif has_f:
                ok = zf >= (rescue_z_fr + 1.25)
            else:
                ok = False
            if not ok:
                continue

            # Conservative slot placement: NEVER displace Rank-1 (index 0)
            if has_d and has_f and zd >= 2.0 and zf >= 1.1 and library_max < 0.65:
                insert_idx = min(2, len(clean_smiles))  # Rank 3 (0-based 2)
            else:
                insert_idx = min(5 + rescues_added * 2, len(clean_smiles))  # Rank 6 or 8
            clean_smiles.insert(insert_idx, rec["smiles"])
            seen_keys.add(k)
            used_extra_keys.add(k)
            rescues_added += 1
            audit["rescued"] += 1

    return clean_smiles[:top_k], audit
