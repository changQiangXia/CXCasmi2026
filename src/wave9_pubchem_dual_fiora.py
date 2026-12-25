#!/usr/bin/env python3
"""Wave-9 Socket 1 (`S16b`): Pre-Merge PubChem Top-100 Dual-FIORA Rerank (`RawFI / 0.15`).

Codex Round-2 Adversarial Sign-Off (`documents/casmi26-codex-s16-signoff-20261206.md`):
  - Runs cleanly inside `FROZEN_NB` Cell 40: RIGHT AFTER Frozen Cell 39 (`BASE` computed, so `lib_max >= LIB_TAU`
    Class-1 library hits are skipped with 0 wasted compute and 100% invariance) and RIGHT BEFORE Frozen Cell 41
    (`ICEBERG + GLACIER`, so `p['pc_form']` and `ICE+GL` automatically score the newly rescued Top-25 with
    our updated `p['pc_fz'] = sc_new`!).
  - Candidate union `U` built in Frozen Cell 34 (`probe_one`):
        U = top25(old_sc) ∪ top75(raw_fz excluding top25(old_sc))   (up to 100 unique non-pool candidates)
    with `promotion_evidence[k]` populated for EVERY candidate in `U` (guaranteeing Frozen Cell 43's
    `candidate_promotion_evidence(p)` assertion NEVER fails when a rank 26..100 candidate reaches rank 1!).
  - Exact validated formula (`audit_codex_bet1_s16_gates.py`, 5-fold Murcko-scaffold nested CV):
        sc_new = old_sc + w_fr * (RawFr / 0.15) + w_tm * (RawTm / 0.15)
    Locked Pareto weights: `w_fr = 0.08`, `w_tm = 0.08`, stepped-CE `prob_avg` for BOTH Frozen FIORA-OS v1.0.0
    and Cold-Decoy FIORA-timsTOF Seed-42 (exact SHA-256 verified!).
  - Exact frozen invariants:
      1. `fz_top`, `best_pool_fz`, `S`, `top_pop`, `rel`, `SLOTS_AGG/GENTLE` stay 100% frozen.
      2. Molecules with `lib_max >= LIB_TAU` stay 100% untouched.
      3. Forced-zero no-op (`w_fr=0.0, w_tm=0.0`) produces 100.000% BIT-EXACT identical `p['pc'], p['pc_keys'], p['pc_fz']`.
      4. Molecules with `< min_valid_cands` finite FIORA scores stay untouched; per-molecule fail-closed.
"""
from __future__ import annotations

import hashlib
import json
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
    from fiora_batched import load_fiora_bundle, score_dual_fiora_stepped
    from wave9_vt_dual_fiora import (
        EXPECTED_COLD_SEED42_SHA256,
        _build_stepped_specs_by_mid,
        _find_cold_seed42_ckpt,
        _find_fiora_root,
        _sha256_file,
    )
except ImportError:
    from src.fiora_batched import load_fiora_bundle, score_dual_fiora_stepped
    from src.wave9_vt_dual_fiora import (
        EXPECTED_COLD_SEED42_SHA256,
        _build_stepped_specs_by_mid,
        _find_cold_seed42_ckpt,
        _find_fiora_root,
        _sha256_file,
    )


def _pc_state_sha256(pc_map: dict[str, dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for mid in sorted(pc_map.keys()):
        p = pc_map[mid] or {}
        rec = {
            "pc": list(p.get("pc") or []),
            "pc_keys": list(p.get("pc_keys") or []),
            "pc_fz": [round(float(x), 8) for x in (p.get("pc_fz") or [])],
            "fz_top": p.get("fz_top"),
            "best_pool_fz": p.get("best_pool_fz"),
            "S": p.get("S"),
            "top_pop": p.get("top_pop"),
        }
        h.update(f"{mid}:{json.dumps(rec, sort_keys=True)}\n".encode("utf-8"))
    return h.hexdigest()


def apply_wave9_pubchem_dual_fiora(
    pc_map: dict[str, dict[str, Any]],
    base_map: dict[str, Any],
    te_df: pd.DataFrame,
    *,
    lib_tau: float = 0.90,
    w_fr: float = 0.08,
    w_tm: float = 0.08,
    raw_scale: float = 0.15,
    top_k: int = 25,
    min_valid_cands: int = 5,
    work_dir: Path | None = None,
    nb_t0: float | None = None,
    min_remaining_s: float = 1200.0,
    fiora_batch_size: int = 128,
    fiora_num_workers: int = 1,
    search_roots: list[Path] | None = None,
    cold_ckpt_path: Path | None = None,
    strip_ext_fields: bool = True,
) -> dict[str, Any]:
    """In-place Pre-Merge PubChem Top-100 Dual-FIORA Rerank (`sc_new -> p['pc_fz']` BEFORE `ICE+GL`)."""
    t0 = time.time()
    wdir = Path(work_dir) if work_dir is not None else Path("/kaggle/working")
    pre_sha = _pc_state_sha256(pc_map)

    if isinstance(nb_t0, (int, float)):
        rem_s = 8.75 * 3600.0 - (time.time() - float(nb_t0))
        if rem_s < min_remaining_s:
            if strip_ext_fields:
                for p in pc_map.values():
                    if isinstance(p, dict):
                        for k in ("ext_pc", "ext_pc_fz", "ext_pc_keys"):
                            p.pop(k, None)
            return {
                "status": "skipped_time_budget",
                "mode": "wave9_s16b_pubchem_dual_fiora",
                "remaining_s": round(rem_s, 1),
                "pre_sha256": pre_sha,
                "post_sha256": _pc_state_sha256(pc_map),
            }

    # Step 1: Collect eligible non-library molecules (`lib_max < lib_tau` and non-empty `pc`)
    eligible_mids: list[str] = []
    n_lib_skipped = 0
    n_empty_pc = 0
    union_by_mid: dict[str, tuple[list[str], list[str], np.ndarray, int]] = {}

    for mid, p in pc_map.items():
        mid_s = str(mid)
        if not isinstance(p, dict) or not p.get("pc"):
            n_empty_pc += 1
            continue
        b_entry = base_map.get(mid) if mid in base_map else base_map.get(mid_s)
        lib_max = float(b_entry[2]) if (b_entry is not None and len(b_entry) >= 3) else 0.0
        if lib_max >= float(lib_tau):
            n_lib_skipped += 1
            continue

        pc_smis = list(p.get("pc") or [])
        pc_keys = list(p.get("pc_keys") or [])
        pc_fzs = [float(x) for x in (p.get("pc_fz") or [])]
        if not (len(pc_smis) == len(pc_keys) == len(pc_fzs) and len(pc_smis) > 0):
            continue

        ext_smis = list(p.get("ext_pc") or [])
        ext_keys = list(p.get("ext_pc_keys") or [])
        ext_fzs = [float(x) for x in (p.get("ext_pc_fz") or [])]
        if not (len(ext_smis) == len(ext_keys) == len(ext_fzs)):
            ext_smis, ext_keys, ext_fzs = [], [], []

        # Deduplicate defensively while preserving exact `pc` prefix order!
        seen_k = set(pc_keys)
        u_smis = list(pc_smis)
        u_keys = list(pc_keys)
        u_sc = list(pc_fzs)
        n_base_pc = len(pc_smis)
        for s, k, sc_v in zip(ext_smis, ext_keys, ext_fzs):
            if k not in seen_k:
                seen_k.add(k)
                u_smis.append(s)
                u_keys.append(k)
                u_sc.append(sc_v)

        eligible_mids.append(mid_s)
        union_by_mid[mid_s] = (u_smis, u_keys, np.asarray(u_sc, dtype=np.float64), n_base_pc)

    # Step 2: Run Dual-FIORA stepped-CE scoring (unless forced-zero no-op!)
    is_zero_noop = (abs(float(w_fr)) < 1e-12) and (abs(float(w_tm)) < 1e-12)
    scores_fr: dict[str, dict[str, float | None]] = {}
    scores_tm: dict[str, dict[str, float | None]] = {}
    fiora_stats: dict[str, Any] = {}
    cold_sha_verified = ""
    fiora_status = "zero_noop" if is_zero_noop else "not_run"

    if eligible_mids and not is_zero_noop:
        roots = search_roots or [
            wdir,
            Path("/kaggle/input"),
            Path("/root/autodl-tmp/enveda-casmi-2026/datasets"),
            Path("/root/autodl-tmp/enveda-casmi-2026/models"),
            Path("/root/autodl-tmp/enveda-casmi-2026/experiments/fiora-timstof/cold_decoy_seed42"),
        ]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        fiora_root = _find_fiora_root(roots)
        if fiora_root is None:
            raise FileNotFoundError(f"Could not locate casmi26-fiora-os-v1 in {roots}")
        cold_pt = _find_cold_seed42_ckpt(roots, explicit_path=cold_ckpt_path)
        cold_sha_verified = _sha256_file(cold_pt)
        assert cold_sha_verified == EXPECTED_COLD_SEED42_SHA256

        specs_by_mid = _build_stepped_specs_by_mid(te_df, set(eligible_mids))
        cands_by_mid = {
            m: list(dict.fromkeys(union_by_mid[m][0]))
            for m in eligible_mids
            if m in specs_by_mid
        }
        if cands_by_mid:
            site_dir = wdir / "fiora_site"
            b_fr = load_fiora_bundle(fiora_root, site_dir, device=device, state_pt=None)
            b_tm = load_fiora_bundle(fiora_root, site_dir, device=device, state_pt=cold_pt)
            scores_fr, scores_tm, fiora_stats = score_dual_fiora_stepped(
                b_fr,
                b_tm,
                specs_by_mid,
                cands_by_mid,
                batch_size=fiora_batch_size,
                num_workers=fiora_num_workers,
                log_prefix="[Wave9-PC100-DualFIORA]",
            )
            fiora_status = "ok"
            del b_fr, b_tm
            if device == "cuda":
                torch.cuda.empty_cache()
        else:
            fiora_status = "no_eligible_spectra"

    # Step 3: Per-molecule additive RawFI/0.15 rerank over U -> top_k=25 (strictly fail-closed!)
    n_reranked = 0
    n_changed_top25 = 0
    n_changed_top5 = 0
    n_changed_top1 = 0
    n_rescued_top25_cands = 0
    n_rescued_top25_mols = 0
    n_rescued_top5_mols = 0
    n_rescued_top1_mols = 0
    n_skipped_low_valid = 0
    n_errors = 0
    union_sizes: list[int] = []
    changed_mids: list[str] = []

    for mid_s in eligible_mids:
        p = pc_map[mid_s]
        u_smis, u_keys, old_sc, n_base_pc = union_by_mid[mid_s]
        union_sizes.append(len(u_smis))
        k_keep = min(int(top_k), len(u_smis))

        # Preserve frozen snapshot for fail-closed rollback & invariant check
        orig_pc = list(p["pc"])
        orig_keys = list(p["pc_keys"])
        orig_fz = list(p["pc_fz"])
        frozen_meta = (p.get("fz_top"), p.get("best_pool_fz"), p.get("S"), p.get("top_pop"))

        try:
            if is_zero_noop:
                # Forced-zero no-op: keep exact original order & scores bit-for-bit!
                order = list(range(len(orig_pc)))
                new_pc = list(orig_pc)
                new_keys = list(orig_keys)
                new_fz = list(orig_fz)
            else:
                m_fr = scores_fr.get(mid_s) or {}
                m_tm = scores_tm.get(mid_s) or {}
                arr_fr = np.array(
                    [float(m_fr[s]) if (s in m_fr and m_fr[s] is not None) else np.nan for s in u_smis],
                    dtype=np.float64,
                )
                arr_tm = np.array(
                    [float(m_tm[s]) if (s in m_tm and m_tm[s] is not None) else np.nan for s in u_smis],
                    dtype=np.float64,
                )
                nv_fr = int(np.isfinite(arr_fr).sum())
                nv_tm = int(np.isfinite(arr_tm).sum())
                if min(nv_fr, nv_tm) < min(int(min_valid_cands), len(u_smis)):
                    n_skipped_low_valid += 1
                    continue

                fi_fr = np.where(np.isfinite(arr_fr), arr_fr / float(raw_scale), 0.0)
                fi_tm = np.where(np.isfinite(arr_tm), arr_tm / float(raw_scale), 0.0)
                sc_new = old_sc + float(w_fr) * fi_fr + float(w_tm) * fi_tm
                assert np.isfinite(sc_new).all(), f"{mid_s}: non-finite sc_new"

                order = [int(i) for i in np.argsort(-sc_new, kind="stable")][:k_keep]
                new_pc = [u_smis[i] for i in order]
                new_keys = [u_keys[i] for i in order]
                new_fz = [float(sc_new[i]) for i in order]

            # Strict Codex Round-2 invariants (guarantees Frozen Cell 43 cannot fail!)
            assert len(new_pc) == len(new_keys) == len(new_fz) == k_keep
            assert len(set(new_keys)) == len(new_keys), f"{mid_s}: duplicate pc_keys"
            ev_map = p.get("promotion_evidence") or {}
            lead_ev = ev_map.get(new_keys[0])
            assert lead_ev is not None, f"{mid_s}: missing promotion_evidence for leader {new_keys[0]}"
            assert lead_ev["smiles"] == new_pc[0], f"{mid_s}: promotion_evidence smiles mismatch"
            assert all(np.isfinite(float(lead_ev[x])) for x in ("S", "pop", "raw_fz")), f"{mid_s}: nonfinite evidence"

            p["pc"] = new_pc
            p["pc_keys"] = new_keys
            p["pc_fz"] = new_fz
            # Verify frozen gate quantities stayed 100% untouched
            assert (p.get("fz_top"), p.get("best_pool_fz"), p.get("S"), p.get("top_pop")) == frozen_meta

            n_reranked += 1
            if new_pc != orig_pc:
                n_changed_top25 += 1
                changed_mids.append(mid_s)
                if new_pc[:5] != orig_pc[:5]:
                    n_changed_top5 += 1
                if new_pc[0] != orig_pc[0]:
                    n_changed_top1 += 1
            n_ext_in_25 = sum(1 for idx in order if idx >= n_base_pc)
            if n_ext_in_25 > 0:
                n_rescued_top25_cands += n_ext_in_25
                n_rescued_top25_mols += 1
            if any(idx >= n_base_pc for idx in order[:5]):
                n_rescued_top5_mols += 1
            if order[0] >= n_base_pc:
                n_rescued_top1_mols += 1
        except Exception:
            n_errors += 1
            traceback.print_exc()
            p["pc"] = orig_pc
            p["pc_keys"] = orig_keys
            p["pc_fz"] = orig_fz

    if strip_ext_fields:
        for p in pc_map.values():
            if isinstance(p, dict):
                for k in ("ext_pc", "ext_pc_fz", "ext_pc_keys"):
                    p.pop(k, None)

    post_sha = _pc_state_sha256(pc_map)
    return {
        "status": "applied",
        "mode": "wave9_s16b_pubchem_dual_fiora",
        "w_fr": float(w_fr),
        "w_tm": float(w_tm),
        "raw_scale": float(raw_scale),
        "lib_tau": float(lib_tau),
        "top_k": int(top_k),
        "min_valid_cands": int(min_valid_cands),
        "fiora_status": fiora_status,
        "cold_ckpt_sha256": cold_sha_verified,
        "fiora_stats": fiora_stats,
        "n_pc_total": int(len(pc_map)),
        "n_empty_pc": int(n_empty_pc),
        "n_lib_skipped": int(n_lib_skipped),
        "n_eligible_nonlib": int(len(eligible_mids)),
        "union_size_median": float(np.median(union_sizes)) if union_sizes else 0.0,
        "union_size_max": int(max(union_sizes)) if union_sizes else 0,
        "n_reranked": int(n_reranked),
        "n_skipped_low_valid": int(n_skipped_low_valid),
        "n_errors": int(n_errors),
        "n_changed_top25": int(n_changed_top25),
        "n_changed_top5": int(n_changed_top5),
        "n_changed_top1": int(n_changed_top1),
        "n_rescued_top25_cands": int(n_rescued_top25_cands),
        "n_rescued_top25_mols": int(n_rescued_top25_mols),
        "n_rescued_top5_mols": int(n_rescued_top5_mols),
        "n_rescued_top1_mols": int(n_rescued_top1_mols),
        "changed_mids_sample": changed_mids[:15],
        "pre_sha256": pre_sha,
        "post_sha256": post_sha,
        "elapsed_s": round(time.time() - t0, 2),
    }
