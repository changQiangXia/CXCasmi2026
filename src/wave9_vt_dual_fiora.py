#!/usr/bin/env python3
"""Wave-9 Socket 2 (`S16a`): Dual-FIORA Stepped-CE Rerank of Class-3 Virtual Natural-Product Tier (`vt_lists.json`).

Codex Round-2 Adversarial Sign-Off (`documents/casmi26-codex-s16-signoff-20261206.md`):
  - Runs cleanly RIGHT AFTER Cell 35 (`_vt_agree`) and BEFORE Cell 36 (`exact_vt_tail_restore(cutoff=4)` + `S2-v2`).
  - Zero touch to `FROZEN_NB` (Cell 7) and zero touch to `S15c` (Cell 37).
  - Exact SHA-256 verification of `fiora_timstof_cold_seed42.pt` (zero glob ambiguity).
  - Strictly additive on `d['sn']` (preserving existing `0.65` NEURAL ensemble + `_vt_agree` analog overlap!):
        sn2[:K] = base_rank_score[:K] + w_fr * zs(fiora_fr[:K]) + w_tm * zs(fiora_tm[:K])
    Locked weights: `w_fr = 0.35`, `w_tm = 0.35`, general stepped-CE `prob_avg` for BOTH Frozen FIORA-OS
    and Cold-Decoy FIORA-timsTOF Seed-42.
  - Exact Codex invariants enforced per molecule:
      1. Only touches molecules where `VT` actually acted (`vt_core.merge(L, d, VT_RULE) == cur_before_agree`).
         All other molecules stay 100% byte-identical.
      2. Preserves exact `d['s']` values per candidate (reordered alongside all candidate-aligned arrays),
         so `VT_RULE` insertion thresholds (`s_j > tz_i + c`, `c1=1.5`, `fill=[3,8]`) stay 100% calibrated.
      3. Standardizes ONLY finite FIORA scores (`zs` clipped to `[-3, 3]`, missing -> `0.0`); skips molecule
         unchanged if `< 5` valid candidates or either model std `< 1e-9`.
      4. Mandatory forced-zero no-op (`w_fr=0.0, w_tm=0.0`) produces BIT-EXACT SHA-256 identical output!
      5. Per-molecule fail-closed (`try/except` preserves original `cur` on any exception).
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from fiora_batched import (
        MODES as FIORA_MODES,
        _clean_spectrum,
        load_fiora_bundle,
        parse_ce_steps_tuple,
        score_dual_fiora_stepped,
    )
    from wave3_runtime import _load_query_spectra
except ImportError:
    from src.fiora_batched import (
        MODES as FIORA_MODES,
        _clean_spectrum,
        load_fiora_bundle,
        parse_ce_steps_tuple,
        score_dual_fiora_stepped,
    )
    from src.wave3_runtime import _load_query_spectra

EXPECTED_COLD_SEED42_SHA256 = "00b35b90c07d11bc77fe1014df06a183c563db03ddd7e66e5beda7ea51e24a94"
ALIGNED_FIELDS = ("smiles", "keys", "fz", "prior", "pc", "s", "nb", "ps")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _zs_clipped(vals: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Exact `zs` matching `eval_cold_decoy_and_class3_vt0.py`: finite-only z-score clipped to [-3, 3], NaN -> 0.0."""
    a = np.asarray(vals, dtype=np.float64)
    m = np.isfinite(a)
    n_valid = int(m.sum())
    out = np.zeros_like(a)
    if n_valid < 2:
        return out, n_valid, 0.0
    sd = float(np.std(a[m]))
    if sd < 1e-9:
        return out, n_valid, sd
    out[m] = np.clip((a[m] - float(np.mean(a[m]))) / sd, -3.0, 3.0)
    return out, n_valid, sd


def _find_fiora_root(roots: list[Path]) -> Path | None:
    for r in roots:
        if not r.exists():
            continue
        hits = sorted(glob.glob(str(r / "**" / "fiora_OS_v1.0.0_state.pt"), recursive=True), key=len)
        if hits:
            return Path(hits[0]).parent.parent
    return None


def _find_cold_seed42_ckpt(roots: list[Path], explicit_path: Path | None = None) -> Path:
    """Locate `fiora_timstof_cold_seed42.pt` and strictly assert its exact SHA-256."""
    cands: list[Path] = []
    if explicit_path is not None and explicit_path.is_file():
        cands.append(explicit_path)
    for r in roots:
        if not r.exists():
            continue
        # Check exact known paths first before recursive scan
        for direct in (
            r / "casmi26-wave6-models" / "fiora_timstof_cold_seed42.pt",
            r / "datasets" / "intoxicatinglips" / "casmi26-wave6-models" / "fiora_timstof_cold_seed42.pt",
            r / "fiora_timstof_cold_seed42.pt",
        ):
            if direct.is_file() and direct not in cands:
                cands.append(direct)
        for h in sorted(glob.glob(str(r / "**" / "fiora_timstof_cold_seed42.pt"), recursive=True), key=len):
            p = Path(h)
            if p not in cands:
                cands.append(p)
    for p in cands:
        if _sha256_file(p) == EXPECTED_COLD_SEED42_SHA256:
            return p
    found_info = [(str(p), _sha256_file(p)[:12]) for p in cands]
    raise FileNotFoundError(
        f"Verified fiora_timstof_cold_seed42.pt (sha256={EXPECTED_COLD_SEED42_SHA256[:12]}) not found! Candidates={found_info}"
    )


def _build_stepped_specs_by_mid(
    qs_df: pd.DataFrame, target_mids: set[str]
) -> dict[str, list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]]]:
    specs: dict[str, list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]]] = {}
    if qs_df.empty:
        return specs
    sub = qs_df[qs_df["molecule_id"].astype(str).isin(target_mids)]
    for r in sub.itertuples(index=False):
        ad = str(getattr(r, "adduct", ""))
        if ad not in FIORA_MODES:
            continue
        steps = parse_ce_steps_tuple(getattr(r, "collision_energy_ev", None))
        if not steps:
            continue
        prec_raw = getattr(r, "precursor_mz", float("nan"))
        try:
            prec = float(prec_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(prec):
            continue
        mzs = getattr(r, "ms2_mzs", None)
        its = getattr(r, "ms2_normalized_intensities", None)
        if mzs is None or its is None:
            continue
        qmz, qit = _clean_spectrum(mzs, its, prec)
        if len(qmz) > 0:
            specs.setdefault(str(r.molecule_id), []).append((ad, steps, qmz, qit))
    return specs


def _reconstruct_agree_d(
    d: dict[str, Any],
    analog_entry: dict[str, Any] | None,
    agree_w: float = 0.5,
    agree_min_pred: float = -1.0,
    agree_direct_tau: float = 0.80,
) -> tuple[dict[str, Any], bool]:
    """Exact mirror of Cell 35 `_vt_agree`: returns `(d_after_agree, agree_changed)`."""
    if not analog_entry or float(analog_entry.get("direct", 0.0)) >= agree_direct_tau:
        return d, False
    cands = analog_entry.get("cands") or {}

    def _b(k: str) -> float:
        p = cands.get(k)
        return agree_w * (1.0 + max(-3.0, min(3.0, float(p))) / 3.0) if (p is not None and float(p) >= agree_min_pred) else 0.0

    bonus = [_b(str(k)) for k in (d.get("keys") or [])]
    if not any(bonus):
        return d, False
    s2 = [float(s) + float(x) for s, x in zip(d["s"], bonus)]
    order = sorted(range(len(s2)), key=lambda i: -s2[i])
    d2 = dict(d)
    for field in ALIGNED_FIELDS:
        if field in d and isinstance(d[field], list) and len(d[field]) == len(order):
            d2[field] = [d[field][i] for i in order]
    d2["s"] = [s2[i] for i in order]
    d2.pop("sn", None)
    return d2, True


def apply_wave9_vt_dual_fiora(
    work_dir: Path,
    vt_rule: dict[str, Any],
    *,
    w_fr: float = 0.35,
    w_tm: float = 0.35,
    max_k: int = 50,
    min_valid_cands: int = 5,
    agree_w: float = 0.5,
    agree_min_pred: float = -1.0,
    agree_direct_tau: float = 0.80,
    nb_t0: float | None = None,
    min_remaining_s: float = 1200.0,
    fiora_batch_size: int = 128,
    fiora_num_workers: int = 1,
    search_roots: list[Path] | None = None,
    cold_ckpt_path: Path | None = None,
    qs_df_override: pd.DataFrame | None = None,
    vt_core_module: Any = None,
    write_submission: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply Codex-locked Socket 2 Dual-FIORA Stepped-CE Rerank on `vt_lists.json` right after `_vt_agree`."""
    t0 = time.time()
    work_dir = Path(work_dir)
    sub_path = work_dir / "submission.csv"
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    pre_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()

    if isinstance(nb_t0, (int, float)):
        rem_s = 8.75 * 3600.0 - (time.time() - float(nb_t0))
        if rem_s < min_remaining_s:
            return sub, {
                "status": "skipped_time_budget",
                "remaining_s": round(rem_s, 1),
                "pre_sha256": pre_sha,
                "post_sha256": pre_sha,
            }

    vt_path = work_dir / "vt_lists.json"
    bvt_path = work_dir / "submission_before_vt.csv"
    if (not vt_path.is_file()) or (not bvt_path.is_file()):
        return sub, {
            "status": "skipped_no_vt_artifacts",
            "pre_sha256": pre_sha,
            "post_sha256": pre_sha,
        }

    # Import vt_core cleanly (from work_dir/vt_channel or override)
    if vt_core_module is None:
        vdir = work_dir / "vt_channel"
        if vdir.is_dir() and str(vdir) not in sys.path:
            sys.path.insert(0, str(vdir))
        import vt_core as vt_core_module  # type: ignore

    R: dict[str, dict[str, Any]] = json.loads(vt_path.read_text(encoding="utf-8"))
    before_vt = dict(pd.read_csv(bvt_path, dtype=str, keep_default_na=False).values)
    bagree_path = work_dir / "submission_before_agree.csv"
    before_agree = (
        dict(pd.read_csv(bagree_path, dtype=str, keep_default_na=False).values)
        if bagree_path.is_file()
        else dict(zip(sub.molecule_id, sub.smiles))
    )
    an_path = work_dir / "analog_cands.json"
    analog_map: dict[str, Any] = json.loads(an_path.read_text(encoding="utf-8")) if an_path.is_file() else {}

    # Step 1: Identify EXACT `VT`-active molecules (`notrestpos` where VT actually acted!).
    # All other molecules MUST remain 100% byte-identical!
    active_mids: list[str] = []
    active_ctx: dict[str, tuple[list[str], dict[str, Any], int, np.ndarray, bool]] = {}
    for mid, cur in zip(sub.molecule_id, sub.smiles):
        mid_s = str(mid)
        d = R.get(mid_s)
        b = before_vt.get(mid_s)
        b_ag = before_agree.get(mid_s, cur)
        if d is None or b is None or not d.get("smiles"):
            continue
        L = [t for t in str(b).split(";") if t][:25]
        # Verify exact match against VT's pre-agree output (proves molecule was in VT's stratum!)
        try:
            merged_vt = ";".join(vt_core_module.merge(L, d, vt_rule))
        except Exception:
            continue
        if merged_vt != str(b_ag):
            continue

        # Check whether `_vt_agree` modified this molecule after VT!
        if str(cur) != str(b_ag):
            d_base, ag_ok = _reconstruct_agree_d(d, analog_map.get(mid_s), agree_w, agree_min_pred, agree_direct_tau)
            try:
                if (not ag_ok) or (";".join(vt_core_module.merge(L, d_base, vt_rule)) != str(cur)):
                    # Unknown intermediate edit: fail closed, skip molecule unchanged!
                    continue
            except Exception:
                continue
            k_eff = min(int(max_k), len(d_base["smiles"]))
            base_rank_sc = np.asarray(d_base["s"][:k_eff], dtype=np.float64)
            is_agree_mod = True
        else:
            d_base = d
            # Preserve existing NEURAL `sn` (length NEURAL_K=40) without mixing scales!
            if isinstance(d_base.get("sn"), list) and len(d_base["sn"]) >= 2:
                k_eff = min(int(max_k), len(d_base["sn"]), len(d_base["smiles"]))
                base_rank_sc = np.asarray(d_base["sn"][:k_eff], dtype=np.float64)
            else:
                k_eff = min(int(max_k), len(d_base["smiles"]))
                base_rank_sc = np.asarray(d_base["s"][:k_eff], dtype=np.float64)
            is_agree_mod = False

        if k_eff < 2:
            continue
        active_mids.append(mid_s)
        active_ctx[mid_s] = (L, d_base, k_eff, base_rank_sc, is_agree_mod)

    # Step 2: Score active VT candidates with Dual-FIORA stepped-CE (unless forced zero-weight no-op!)
    is_zero_noop = (abs(float(w_fr)) < 1e-12) and (abs(float(w_tm)) < 1e-12)
    scores_fr: dict[str, dict[str, float | None]] = {}
    scores_tm: dict[str, dict[str, float | None]] = {}
    fiora_stats: dict[str, Any] = {}
    cold_sha_verified = ""
    fiora_status = "zero_noop" if is_zero_noop else "not_run"

    if active_mids and not is_zero_noop:
        roots = search_roots or [
            work_dir,
            Path("/kaggle/input"),
            Path("/root/autodl-tmp/enveda-casmi-2026/datasets"),
            Path("/root/autodl-tmp/enveda-casmi-2026/models"),
            Path("/root/autodl-tmp/enveda-casmi-2026/experiments/fiora-timstof/cold_decoy_seed42"),
        ]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        qs_df = qs_df_override if qs_df_override is not None else _load_query_spectra(work_dir, roots)
        fiora_root = _find_fiora_root(roots)
        if fiora_root is None:
            raise FileNotFoundError(f"Could not locate casmi26-fiora-os-v1 in {roots}")
        cold_pt = _find_cold_seed42_ckpt(roots, explicit_path=cold_ckpt_path)
        cold_sha_verified = _sha256_file(cold_pt)
        assert cold_sha_verified == EXPECTED_COLD_SEED42_SHA256

        specs_by_mid = _build_stepped_specs_by_mid(qs_df, set(active_mids))
        cands_by_mid = {m: list(dict.fromkeys(active_ctx[m][1]["smiles"][: active_ctx[m][2]])) for m in active_mids if m in specs_by_mid}
        if cands_by_mid:
            site_dir = work_dir / "fiora_site"
            b_fr = load_fiora_bundle(fiora_root, site_dir, device=device, state_pt=None)
            b_tm = load_fiora_bundle(fiora_root, site_dir, device=device, state_pt=cold_pt)
            scores_fr, scores_tm, fiora_stats = score_dual_fiora_stepped(
                b_fr,
                b_tm,
                specs_by_mid,
                cands_by_mid,
                batch_size=fiora_batch_size,
                num_workers=fiora_num_workers,
                log_prefix="[Wave9-VT-DualFIORA]",
            )
            fiora_status = "ok"
            del b_fr, b_tm
            if device == "cuda":
                torch.cuda.empty_cache()
        else:
            fiora_status = "no_eligible_spectra"

    # Step 3: Per-molecule additive-on-sn rerank + vt_core.merge (strictly fail-closed!)
    new_smiles_col: list[str] = []
    n_reranked_vt = 0
    n_sub_changed = 0
    n_top4_changed = 0
    n_r1_changed = 0
    n_skipped_low_valid = 0
    n_errors = 0
    n_agree_preserved = 0
    changed_mids: list[str] = []

    for mid, cur in zip(sub.molecule_id, sub.smiles):
        mid_s = str(mid)
        cur_s = str(cur)
        if mid_s not in active_ctx:
            new_smiles_col.append(cur_s)
            continue
        L, d_base, k_eff, base_rank_sc, is_agree_mod = active_ctx[mid_s]
        if is_agree_mod:
            n_agree_preserved += 1
        try:
            smis_k = d_base["smiles"][:k_eff]
            if is_zero_noop:
                comb = base_rank_sc.copy()
            else:
                m_fr = scores_fr.get(mid_s) or {}
                m_tm = scores_tm.get(mid_s) or {}
                arr_fr = np.array([float(m_fr[s]) if (s in m_fr and m_fr[s] is not None) else np.nan for s in smis_k], dtype=np.float64)
                arr_tm = np.array([float(m_tm[s]) if (s in m_tm and m_tm[s] is not None) else np.nan for s in smis_k], dtype=np.float64)
                z_fr, nv_fr, sd_fr = _zs_clipped(arr_fr)
                z_tm, nv_tm, sd_tm = _zs_clipped(arr_tm)
                if min(nv_fr, nv_tm) < int(min_valid_cands) or sd_fr < 1e-9 or sd_tm < 1e-9:
                    n_skipped_low_valid += 1
                    new_smiles_col.append(cur_s)
                    continue
                comb = base_rank_sc + float(w_fr) * z_fr + float(w_tm) * z_tm

            # Stable sort descending: at w=0,0 base_rank_sc is ALREADY sorted descending -> exact identity!
            order = [int(i) for i in np.argsort(-comb, kind="stable")]
            d2 = dict(d_base)
            for field in ALIGNED_FIELDS:
                if field in d_base and isinstance(d_base[field], list) and len(d_base[field]) >= k_eff:
                    d2[field] = [d_base[field][i] for i in order] + list(d_base[field][k_eff:])
            d2["sn"] = [float(comb[i]) for i in order]

            # Codex mandatory assertions: exact candidate set & exact `s` multiset preserved!
            assert set(d2["smiles"]) == set(d_base["smiles"]), f"{mid_s}: smiles set altered"
            assert sorted(float(x) for x in d2["s"]) == sorted(float(x) for x in d_base["s"]), f"{mid_s}: s values mutated"

            M = vt_core_module.merge(L, d2, vt_rule)
            assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ";" not in t for t in M)
            out_s = ";".join(M)
            n_reranked_vt += 1
            if out_s != cur_s:
                n_sub_changed += 1
                changed_mids.append(mid_s)
                old_list = cur_s.split(";")
                if M[:4] != old_list[:4]:
                    n_top4_changed += 1
                if M[0] != old_list[0]:
                    n_r1_changed += 1
            new_smiles_col.append(out_s)
        except Exception:
            n_errors += 1
            traceback.print_exc()
            new_smiles_col.append(cur_s)

    out_df = sub.copy()
    out_df["smiles"] = new_smiles_col
    assert len(out_df) == len(sub) and (out_df.molecule_id == sub.molecule_id).all()

    if write_submission:
        tmp = work_dir / "submission.wave9_vt.tmp.csv"
        out_df.to_csv(tmp, index=False)
        tmp.replace(sub_path)
        post_sha = hashlib.sha256(sub_path.read_bytes()).hexdigest()
    else:
        post_sha = hashlib.sha256(out_df.to_csv(index=False).encode("utf-8")).hexdigest()

    receipt = {
        "status": "applied",
        "mode": "wave9_s16a_vt_dual_fiora",
        "w_fr": float(w_fr),
        "w_tm": float(w_tm),
        "max_k": int(max_k),
        "min_valid_cands": int(min_valid_cands),
        "fiora_status": fiora_status,
        "cold_ckpt_sha256": cold_sha_verified,
        "fiora_stats": fiora_stats,
        "n_molecules": int(len(out_df)),
        "n_vt_active": int(len(active_mids)),
        "n_agree_preserved": int(n_agree_preserved),
        "n_reranked_vt": int(n_reranked_vt),
        "n_skipped_low_valid": int(n_skipped_low_valid),
        "n_errors": int(n_errors),
        "n_sub_changed": int(n_sub_changed),
        "n_top4_changed": int(n_top4_changed),
        "n_rank1_changed": int(n_r1_changed),
        "changed_mids_sample": changed_mids[:15],
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return out_df, receipt
