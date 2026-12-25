#!/usr/bin/env python3
"""Wave-8 Multi-Family Orthogonal Residual + Scale-Invariant 3-Way Consensus R1 Gate (`S15`).

Extends our verified `S12b (0.526)` (`S2-v2 + FLARE-v1/v2(120p)`) with pretrained, host-approved,
Zero-NIST `FIORA-OS v1.0.0` (MSnLib v7, Pos+Neg+CE exact-mass bond-cleavage GNN):
  1. Scores all Top-25 candidates of unguarded molecules (`library_max < 0.825`) with
     `FLARE-v1`, `FLARE-v2(120p)`, and batched Pure-FP32 `FIORA-OS v1.0.0` (`src/fiora_batched.py`).
  2. Ranks 2..10 Safe Residual (`KEEP1` backbone): `0.40*FIORA + 0.30*FLARE-v1 + 0.30*FLARE-v2`
     (falling back to exact `S12b` `0.50/0.50 FLARE` when FIORA is missing), `disp <= 2`,
     `TailLock 11..25`, anchored to continuous `S2-v2` `base_scores`.
  3. Blind-Verified Scale-Invariant 3-Way Consensus R1 Gate (`enable_r1_y2=True`):
     Fires ONLY when `lib_max < 0.825`, `processed=True`, challenger in original Ranks `2..3`,
     same canonical molecular formula as Rank 1, `FIORA` finite on both, and all three orthogonal
     newcomers (`FLARE-v1`, `FLARE-v2(120p)`, `FIORA-OS`) agree by `>= 0.30` SD (Top-25 z-score)
     with exact `argmax_FLARE == argmax_FIORA == challenger` -> move-to-front `[c] + rest`.
     Validated blind on `P_2K (N=2000)` (`+7/-0`, `harmW=0.0000`, `p=1.000`), `P_HARD (N=500)`
     (`+2/-0`, `harmW=0.0000`, `p=1.000`), and `P_CB (N=120)` (`+0.00556`, `+2/-1`).
"""
from __future__ import annotations

import glob
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from fiora_batched import MODES as FIORA_MODES
    from fiora_batched import _clean_spectrum, energy_ev, load_fiora_bundle, score_fiora_batched
    from mol_graph_cache import build_packed_graph_store
    from wave3_runtime import _load_json_dict, _load_query_spectra
    from wave5_runtime import _prepare_wave5_spec_tensors, _safe_float
    from wave6_runtime import _score_rawpeak_flare_v2_5fold
    from wave7_safe_residual import (
        _find_ckpt_dir,
        _score_rawpeak_flare_v1_ce_strat_5fold,
        reorder_molecule_safe_residual,
    )
except ImportError:
    from src.fiora_batched import MODES as FIORA_MODES
    from src.fiora_batched import _clean_spectrum, energy_ev, load_fiora_bundle, score_fiora_batched
    from src.mol_graph_cache import build_packed_graph_store
    from src.wave3_runtime import _load_json_dict, _load_query_spectra
    from src.wave5_runtime import _prepare_wave5_spec_tensors, _safe_float
    from src.wave6_runtime import _score_rawpeak_flare_v2_5fold
    from src.wave7_safe_residual import (
        _find_ckpt_dir,
        _score_rawpeak_flare_v1_ce_strat_5fold,
        reorder_molecule_safe_residual,
    )


def _z_arr_25(v: np.ndarray) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if int(m.sum()) < 2:
        return out
    s = float(np.std(a[m]))
    if s < 1e-6:
        return out
    out[m] = np.clip((a[m] - float(np.mean(a[m]))) / s, -3.0, 3.0)
    return out


def _canon_formula(smi: str) -> str:
    try:
        mol = Chem.MolFromSmiles(str(smi))
        return rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
    except Exception:
        return ""


def _find_fiora_root(roots: list[Path]) -> Path | None:
    for r in roots:
        if not r.exists():
            continue
        hits = sorted(glob.glob(str(r / "**" / "fiora_OS_v1.0.0_state.pt"), recursive=True), key=len)
        if hits:
            return Path(hits[0]).parent.parent
    return None


def _build_fiora_specs_by_mid(qs_df: pd.DataFrame, target_mids: set[str]) -> dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]]:
    specs: dict[str, list[tuple[str, float, np.ndarray, np.ndarray]]] = {}
    if qs_df.empty:
        return specs
    sub = qs_df[qs_df["molecule_id"].astype(str).isin(target_mids)]
    for r in sub.itertuples(index=False):
        ad = str(getattr(r, "adduct", ""))
        if ad not in FIORA_MODES:
            continue
        ce_raw = getattr(r, "collision_energy_ev", None)
        ev = energy_ev(ce_raw)
        if ev is None:
            continue
        prec = _safe_float(getattr(r, "precursor_mz", float("nan")), float("nan"))
        mzs = getattr(r, "ms2_mzs", None)
        its = getattr(r, "ms2_normalized_intensities", None)
        if mzs is None or its is None:
            continue
        qmz, qit = _clean_spectrum(mzs, its, prec)
        if len(qmz) > 0:
            specs.setdefault(str(r.molecule_id), []).append((ad, ev, qmz, qit))
    return specs


def apply_wave8_fiora_flare(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    *,
    base_scores_parquet: str | None = None,
    nb_t0: float | None = None,
    search_roots: list[Path] | None = None,
    guard_tau: float = 0.825,
    max_disp: int = 2,
    enable_r1_y2: bool = True,
    y2_tau_fl: float = 0.30,
    y2_tau_fi: float = 0.30,
    y2_max_rank: int = 3,
    fiora_batch_size: int = 128,
    fiora_num_workers: int = 1,
    fiora_state_pt: Path | None = None,
    min_remaining_s: float = 900.0,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Production Wave-8 post-hook (`S15`: `S2-v2 + FLARE-v1/v2(120p) + Batched FIORA-OS`)."""
    t0 = time.time()
    timings: dict[str, float] = {}

    if isinstance(nb_t0, (int, float)):
        rem_s = 8.75 * 3600.0 - (time.time() - float(nb_t0))
        if rem_s < min_remaining_s:
            return dict(base_submission), {
                "status": "skipped_time_budget",
                "remaining_s": round(rem_s, 1),
                "n_molecules": len(base_submission),
                "rank1_changed": 0,
                "exact_candidate_set_preserved": True,
            }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = search_roots or [
        work_dir,
        Path("/kaggle/input"),
        Path("/root/autodl-tmp/enveda-casmi-2026/datasets"),
        Path("/root/autodl-tmp/enveda-casmi-2026/models"),
        Path("/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"),
    ]

    t_s = time.time()
    qs_df = _load_query_spectra(work_dir, roots)
    ev_path = work_dir / "frozen_candidate_evidence.parquet"
    ev_df = pd.read_parquet(ev_path) if ev_path.is_file() else pd.DataFrame()
    analog_json = _load_json_dict(work_dir / "analog_cands.json")

    mol_lib: dict[str, float] = {}
    mol_proc: dict[str, bool] = {}
    if not ev_df.empty:
        ev_sub = ev_df.copy()
        ev_sub["molecule_id"] = ev_sub["molecule_id"].astype(str)
        if "library_max" in ev_sub.columns:
            mol_lib = {str(k): _safe_float(v, 0.0) for k, v in ev_sub.groupby("molecule_id")["library_max"].max().items()}
        if "processed" in ev_sub.columns:
            mol_proc = {str(k): bool(v) for k, v in ev_sub.groupby("molecule_id")["processed"].any().items()}

    if base_scores_parquet is not None:
        bs_path = Path(base_scores_parquet) if Path(base_scores_parquet).is_absolute() else (work_dir / base_scores_parquet)
    else:
        bs_path = work_dir / "s2_v2_base_scores.parquet"

    base_score_map: dict[tuple[str, str], float] = {}
    if bs_path.is_file():
        bs_df = pd.read_parquet(bs_path)
        for r in bs_df.itertuples(index=False):
            m_s = str(getattr(r, "molecule_id"))
            sm_s = str(getattr(r, "smiles"))
            fs = _safe_float(getattr(r, "fused_score", float("nan")), float("nan"))
            if math.isfinite(fs):
                base_score_map[(m_s, sm_s)] = fs
            lb = _safe_float(getattr(r, "library_max", float("nan")), float("nan"))
            if math.isfinite(lb):
                mol_lib[m_s] = max(mol_lib.get(m_s, 0.0), lb)

    mol_meta: dict[str, tuple[float, bool]] = {}
    probe_mids: list[str] = []
    unguarded_mids: list[str] = []
    n_class1_0825 = 0
    for mid, cands in base_submission.items():
        mid_s = str(mid)
        an_m = analog_json.get(mid_s) if isinstance(analog_json.get(mid_s), dict) else {}
        an_dir = _safe_float(an_m.get("direct_top_sim", an_m.get("direct", 0.0)), 0.0) if isinstance(an_m, dict) else 0.0
        q_lib = max(mol_lib.get(mid_s, 0.0), an_dir)
        q_proc = mol_proc.get(mid_s, True)
        mol_meta[mid_s] = (q_lib, q_proc)
        if q_proc and len(cands) > 2:
            if q_lib >= guard_tau:
                n_class1_0825 += 1
                probe_mids.append(mid_s)
            else:
                unguarded_mids.append(mid_s)

    # Score full Top-25 for unguarded mols (needed for exact win=25 standardization & Y2 R1 gate).
    # During small dry runs with 0 unguarded processed mols, probe up to 8 guarded mols end-to-end!
    target_mids = list(unguarded_mids)
    is_dry_probe = False
    if not target_mids and probe_mids:
        target_mids = probe_mids[:8]
        is_dry_probe = True

    active_rows = []
    cands_by_mid_target: dict[str, list[str]] = {}
    for mid_s in target_mids:
        cands = [str(s) for s in base_submission[mid_s][:25]]
        cands_by_mid_target[mid_s] = list(dict.fromkeys(cands))
        for smi in cands:
            active_rows.append({"molecule_id": mid_s, "smiles": smi})
    timings["load_meta_s"] = round(time.time() - t_s, 1)

    active_df = pd.DataFrame(active_rows)
    n_active_rows = len(active_df)
    sc_fl1 = np.full(n_active_rows, np.nan, dtype=np.float32)
    sc_fl2 = np.full(n_active_rows, np.nan, dtype=np.float32)
    sc_fiora = np.full(n_active_rows, np.nan, dtype=np.float32)
    fiora_status = "not_run"
    fiora_stats: dict[str, Any] = {}
    fiora_error: str | None = None

    if n_active_rows > 0:
        t_s = time.time()
        u_smis = active_df["smiles"].astype(str).unique().tolist()
        smi_to_i = {s: i for i, s in enumerate(u_smis)}
        row_si = active_df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)
        gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
        qs_sub = qs_df[qs_df["molecule_id"].astype(str).isin(set(target_mids))].copy()
        spec_pack = _prepare_wave5_spec_tensors(qs_sub)
        timings["featurize_s"] = round(time.time() - t_s, 1)

        t_s = time.time()
        v1_dir = _find_ckpt_dir(roots, "rawpeak_flare_fold*.pt")
        sc_fl1 = _score_rawpeak_flare_v1_ce_strat_5fold(active_df, spec_pack, gstore, row_si, v1_dir, device, max_specs_per_mol=8)
        timings["flare_v1_5f_s"] = round(time.time() - t_s, 1)

        t_s = time.time()
        v2_dir = _find_ckpt_dir(roots, "rawpeak_flare_v2_large_fold*.pt")
        sc_fl2 = _score_rawpeak_flare_v2_5fold(
            active_df,
            spec_pack,
            gstore,
            row_si,
            v2_dir,
            device,
            fold_aggregation="raw_mean",
            max_specs_per_mol=8,
        )
        timings["flare_v2_5f_s"] = round(time.time() - t_s, 1)

        # Batched Pure-FP32 FIORA-OS scoring (fail-closed: falls back cleanly to exact S12b on any error!)
        t_s = time.time()
        try:
            fiora_root = _find_fiora_root(roots)
            if fiora_root is None:
                fiora_status = "missing_dataset"
            else:
                site_dir = work_dir / "fiora_site"
                fiora_specs = _build_fiora_specs_by_mid(qs_df, set(target_mids))
                if not fiora_specs:
                    fiora_status = "no_eligible_spectra"
                else:
                    bundle = load_fiora_bundle(fiora_root, site_dir, device=str(device), state_pt=fiora_state_pt)
                    f_scores, _, fiora_stats = score_fiora_batched(
                        bundle,
                        fiora_specs,
                        cands_by_mid_target,
                        batch_size=fiora_batch_size,
                        num_workers=fiora_num_workers,
                        log_prefix="[Wave8-FIORA]",
                    )
                    for i, r in enumerate(active_df.itertuples(index=False)):
                        v = (f_scores.get(str(r.molecule_id)) or {}).get(str(r.smiles))
                        if v is not None and math.isfinite(float(v)):
                            sc_fiora[i] = float(v)
                    fiora_status = "ok"
                    del bundle
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
        except Exception as exc:
            fiora_status = "fallback_error"
            fiora_error = f"{type(exc).__name__}: {str(exc)[:300]} | {traceback.format_exc()[-300:]}"
            sc_fiora[:] = np.nan
        timings["fiora_s"] = round(time.time() - t_s, 1)

    pair_scores: dict[tuple[str, str], tuple[float, float, float]] = {}
    if n_active_rows > 0:
        for i, r in enumerate(active_df.itertuples(index=False)):
            pair_scores[(str(r.molecule_id), str(r.smiles))] = (float(sc_fl1[i]), float(sc_fl2[i]), float(sc_fiora[i]))

    t_s = time.time()
    out_sub: dict[str, list[str]] = {}
    alpha_hist: dict[str, int] = {"0.15": 0, "0.075": 0, "0.0375": 0, "0.0": 0}
    agree_fracs: list[float] = []
    n_reranked = 0
    n_fallback_inv = 0
    r1_changed = 0
    r1_y2_events: list[dict[str, Any]] = []
    tail_changed = 0
    max_disp_obs = 0
    exact_cand_ok = True

    for mid, cands in base_submission.items():
        mid_s = str(mid)
        q_lib, q_proc = mol_meta[mid_s]
        n_c = len(cands)
        if (not q_proc) or n_c <= 2 or q_lib >= guard_tau:
            out_sub[mid_s] = list(cands)
            continue

        fl1_arr = np.full(n_c, np.nan, dtype=np.float64)
        fl2_arr = np.full(n_c, np.nan, dtype=np.float64)
        fi_arr = np.full(n_c, np.nan, dtype=np.float64)
        base_arr = np.full(n_c, np.nan, dtype=np.float64)
        for pos in range(min(25, n_c)):
            sm = str(cands[pos])
            sc_t = pair_scores.get((mid_s, sm))
            if sc_t is not None:
                fl1_arr[pos], fl2_arr[pos], fi_arr[pos] = sc_t
            if (mid_s, sm) in base_score_map:
                base_arr[pos] = base_score_map[(mid_s, sm)]

        # Step 1: Bounded Consensus Safe Residual strictly on Ranks 2..10 (KEEP1 backbone!)
        # Uses `s13_pub0522_fr_flare` tri-blend (0.40 FIORA + 0.30 FL1 + 0.30 FL2 when FIORA finite,
        # falling back seamlessly to 0.50/0.50 FLARE when FIORA is NaN).
        new_cands, m_info = reorder_molecule_safe_residual(
            cands,
            fl1_arr,
            fl2_arr,
            fr_scores=fi_arr,
            base_scores=(base_arr if base_score_map else None),
            library_max=q_lib,
            processed=q_proc,
            mode="s13_pub0522_fr_flare",
            guard_tau=guard_tau,
            max_disp=max_disp,
        )

        # Step 2: Blind-Verified Scale-Invariant 3-Way Consensus R1 Gate (win=25, original Ranks 2..y2_max_rank)
        y2_fired = False
        if enable_r1_y2 and fiora_status == "ok":
            nw = min(25, n_c)
            fi_w = fi_arr[:nw]
            if np.isfinite(fi_w[0]) and np.isfinite(fl1_arr[0]) and np.isfinite(fl2_arr[0]):
                zf1 = _z_arr_25(fl1_arr[:nw])
                zf2 = _z_arr_25(fl2_arr[:nw])
                zfi = _z_arr_25(fi_w)
                zf = 0.5 * zf1 + 0.5 * zf2
                f0 = _canon_formula(cands[0])
                k_lim = min(int(y2_max_rank), nw)
                if f0 and k_lim >= 2:
                    qual = []
                    for idx in range(1, k_lim):
                        if not (np.isfinite(fi_w[idx]) and np.isfinite(fl1_arr[idx]) and np.isfinite(fl2_arr[idx])):
                            continue
                        if _canon_formula(cands[idx]) != f0:
                            continue
                        df1 = float(zf1[idx] - zf1[0])
                        df2 = float(zf2[idx] - zf2[0])
                        dfi = float(zfi[idx] - zfi[0])
                        if df1 >= y2_tau_fl and df2 >= y2_tau_fl and dfi >= y2_tau_fi:
                            qual.append((float(zf[idx] + zfi[idx]), idx, df1, df2, dfi))
                    if qual:
                        _, best_idx, df1, df2, dfi = max(qual, key=lambda x: x[0])
                        top_fl = int(np.argmax(zf[1:k_lim])) + 1
                        fi_slice = np.where(np.isfinite(fi_w[1:k_lim]), zfi[1:k_lim], -99.0)
                        top_fi = int(np.argmax(fi_slice)) + 1
                        if best_idx == top_fl == top_fi:
                            chal = str(cands[best_idx])
                            promoted = [chal] + [x for x in new_cands if x != chal]
                            if len(promoted) == len(cands) and sorted(promoted) == sorted(cands):
                                new_cands = promoted
                                y2_fired = True
                                r1_y2_events.append(
                                    dict(
                                        mid=mid_s,
                                        orig_rank=best_idx + 1,
                                        lib_max=round(q_lib, 4),
                                        df1=round(df1, 3),
                                        df2=round(df2, 3),
                                        dfi=round(dfi, 3),
                                    )
                                )

        out_sub[mid_s] = new_cands
        if new_cands[0] != cands[0]:
            r1_changed += 1
        if (not y2_fired) and new_cands[min(10, n_c) :] != cands[min(10, n_c) :]:
            tail_changed += 1
        if sorted(new_cands) != sorted(cands):
            exact_cand_ok = False
        if m_info["fallback_invariant"]:
            n_fallback_inv += 1
        if m_info["reranked"] or y2_fired:
            n_reranked += 1
        ak = str(m_info["alpha"])
        alpha_hist[ak] = alpha_hist.get(ak, 0) + 1
        agree_fracs.append(float(m_info["agree_frac"]))
        max_disp_obs = max(max_disp_obs, int(m_info["max_disp"]))

    if not enable_r1_y2:
        assert r1_changed == 0, f"KEEP1 violated: {r1_changed}"
    assert tail_changed == 0, f"TailLock(11-25) violated: {tail_changed}"
    assert exact_cand_ok, "Exact candidate-set preservation violated!"
    assert max_disp_obs <= max_disp, f"Displacement cap violated: {max_disp_obs}"
    timings["reorder_s"] = round(time.time() - t_s, 2)
    timings["total_s"] = round(time.time() - t0, 1)

    v1_fin = float(np.isfinite(sc_fl1).mean()) if n_active_rows > 0 else 1.0
    v2_fin = float(np.isfinite(sc_fl2).mean()) if n_active_rows > 0 else 1.0
    fi_fin = float(np.isfinite(sc_fiora).mean()) if n_active_rows > 0 else 0.0
    mask_v12 = np.isfinite(sc_fl1) & np.isfinite(sc_fl2)
    mask_all3 = mask_v12 & np.isfinite(sc_fiora)
    v12_rho = float(spearmanr(sc_fl1[mask_v12], sc_fl2[mask_v12]).statistic) if int(mask_v12.sum()) >= 3 else None
    fl_fi_rho = float(spearmanr(sc_fl2[mask_all3], sc_fiora[mask_all3]).statistic) if int(mask_all3.sum()) >= 3 else None

    receipt: dict[str, Any] = {
        "status": "applied",
        "mode": "s15_s2base_flare_fiora_y2" if enable_r1_y2 else "s15_s2base_flare_fiora_keep1",
        "guard_tau": float(guard_tau),
        "max_disp_cap": int(max_disp),
        "enable_r1_y2": bool(enable_r1_y2),
        "y2_params": {"tau_fl": y2_tau_fl, "tau_fi": y2_tau_fi, "max_rank": y2_max_rank, "window": 25},
        "fiora_status": fiora_status,
        "fiora_error": fiora_error,
        "fiora_stats": fiora_stats,
        "is_dry_probe": bool(is_dry_probe),
        "n_molecules": len(out_sub),
        "n_unguarded_active": len(unguarded_mids),
        "n_scored_mols": len(target_mids),
        "n_scored_rows": n_active_rows,
        "class1_guarded_0825": int(n_class1_0825),
        "n_reranked": int(n_reranked),
        "rank1_changed": int(r1_changed),
        "r1_y2_events": r1_y2_events[:25],
        "tail_changed": int(tail_changed),
        "max_displacement": int(max_disp_obs),
        "exact_candidate_set_preserved": bool(exact_cand_ok),
        "fallback_invariant_count": int(n_fallback_inv),
        "alpha_hist": alpha_hist,
        "mean_flare_agree_frac": round(float(np.mean(agree_fracs)), 4) if agree_fracs else 0.0,
        "flare_v1_v2_spearman": round(v12_rho, 4) if (v12_rho is not None and math.isfinite(v12_rho)) else None,
        "flare2_fiora_spearman": round(fl_fi_rho, 4) if (fl_fi_rho is not None and math.isfinite(fl_fi_rho)) else None,
        "channel_finite_frac": {
            "flare_v1": round(v1_fin, 4),
            "flare_v2": round(v2_fin, 4),
            "fiora_os": round(fi_fin, 4),
        },
        "base_scores_loaded_pairs": len(base_score_map),
        "timings": timings,
    }
    return out_sub, receipt
