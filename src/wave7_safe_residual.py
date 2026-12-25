#!/usr/bin/env python3
"""Wave-7 Bounded Consensus Permutation Guard (`S12` & `S13`).

Implements the Codex-audited safe residual architecture on top of frozen strong bases:
  - Active window strictly `A = {c : 2 <= p0(c) <= min(10, len(C))}`.
  - Hard invariants:
      * Exact candidate multiset preserved (`sorted(P_final) == sorted(C)`)
      * Rank 1 (`C[0]`) byte-identical (`KEEP1=True`)
      * Tail (`C[10:]`, Ranks 11-25) byte-identical (`TailLock(11-25)`)
      * Class-1 protection strictly enforced for `library_max >= 0.825`
      * Hard displacement cap `|rank_new(c) - p0(c)| <= 2` via weight halving `alpha in [0.15, 0.075, 0.0375, 0.0]`
  - Scoring engines (100% Pure-FP32, sequential 1-fold GPU loading, `ce_strat k=8` Raw Mean):
      * `s12_s2base_flare`: `FLARE-v1` + `FLARE-v2-Large` consensus (`0.50/0.50`) anchored to continuous `S2-v2` score (or monotone rank prior fallback)
      * `s13_pub0522_fr_flare`: `Unlocked FRNet` (`0.40`) + `FLARE-v1` (`0.30`) + `FLARE-v2-Large` (`0.30`) gated by `FLARE v1/v2` direction & distance agreement on top of public `0.522` (`mizero/v214`).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from mol_graph_cache import build_packed_graph_store, collate_packed_graphs
    from rawpeak_flare_arch import RawPeakFLARENet
    from wave3_runtime import (
        _build_spec_dict,
        _find_asset,
        _load_json_dict,
        _load_query_spectra,
        _score_fr_smiles_batch,
    )
    from wave5_runtime import _prepare_wave5_spec_tensors, _safe_float
    from wave6_runtime import _choose_mol_specs, _score_rawpeak_flare_v2_5fold
except ImportError:
    from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
    from src.rawpeak_flare_arch import RawPeakFLARENet
    from src.wave3_runtime import (
        _build_spec_dict,
        _find_asset,
        _load_json_dict,
        _load_query_spectra,
        _score_fr_smiles_batch,
    )
    from src.wave5_runtime import _prepare_wave5_spec_tensors, _safe_float
    from src.wave6_runtime import _choose_mol_specs, _score_rawpeak_flare_v2_5fold


def _robust_z_window(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Robustly standardize scores strictly within the active window `A` (`|A| >= 2`)."""
    v = np.asarray(vals, dtype=np.float64)
    avail = np.isfinite(v)
    z = np.zeros(len(v), dtype=np.float64)
    if not np.any(avail):
        return z, avail
    vf = v[avail]
    med = float(np.median(vf))
    mad = float(np.median(np.abs(vf - med)))
    iqr = float(np.percentile(vf, 75) - np.percentile(vf, 25))
    scale = max(1.4826 * mad, 1.349 * iqr, 1e-6)
    z[avail] = np.clip((v[avail] - med) / scale, -3.0, 3.0)
    return z, avail


def _bounded_base_window(base_scores: np.ndarray | None, ranks_a: np.ndarray) -> np.ndarray:
    """Compute bounded anchor score `B_c in [-1, 1]` strictly within `A`."""
    if base_scores is not None and len(base_scores) == len(ranks_a) and np.all(np.isfinite(base_scores)):
        b = np.asarray(base_scores, dtype=np.float64)
        med = float(np.median(b))
        mad = float(np.median(np.abs(b - med)))
        iqr = float(np.percentile(b, 75) - np.percentile(b, 25))
        scale = max(1.4826 * mad, 1.349 * iqr, 0.0)
        if scale > 1e-8:
            return np.clip((b - med) / (3.0 * scale), -1.0, 1.0)
    u = -np.log1p(np.asarray(ranks_a, dtype=np.float64))
    span = float(np.max(u) - np.min(u))
    if span <= 1e-12:
        return np.zeros(len(ranks_a), dtype=np.float64)
    return 2.0 * (u - float(np.min(u))) / span - 1.0


def reorder_molecule_safe_residual(
    cands: list[str],
    flare1_scores: np.ndarray,
    flare2_scores: np.ndarray,
    *,
    fr_scores: np.ndarray | None = None,
    base_scores: np.ndarray | None = None,
    library_max: float = 0.0,
    processed: bool = True,
    mode: str = "s12_s2base_flare",
    guard_tau: float = 0.825,
    max_disp: int = 2,
) -> tuple[list[str], dict[str, Any]]:
    """Apply Codex-audited Bounded Consensus Permutation Guard strictly to Ranks `2..10`.

    Guarantees byte-identical Rank 1, byte-identical Ranks `11..n`, preserved candidate multiset,
    and `|rank_new - p0| <= max_disp` via weight halving `[0.15, 0.075, 0.0375, 0.0]`.
    """
    n = len(cands)
    meta = {
        "guarded_lib": False,
        "skipped_unproc": False,
        "alpha": 0.0,
        "agree_frac": 0.0,
        "max_disp": 0,
        "reranked": False,
        "fallback_invariant": False,
    }
    if not processed or n <= 2:
        meta["skipped_unproc"] = True
        return list(cands), meta
    if not math.isfinite(library_max) or float(library_max) >= float(guard_tau):
        meta["guarded_lib"] = True
        return list(cands), meta

    a_end = min(10, n)
    idx_a = np.arange(1, a_end, dtype=np.int64)  # 0-based indices for ranks 2..10
    if len(idx_a) < 2:
        meta["skipped_unproc"] = True
        return list(cands), meta

    p0_a = np.arange(2, a_end + 1, dtype=np.int64)
    s1_a = np.asarray(flare1_scores, dtype=np.float64)[idx_a]
    s2_a = np.asarray(flare2_scores, dtype=np.float64)[idx_a]
    z1, av1 = _robust_z_window(s1_a)
    z2, av2 = _robust_z_window(s2_a)
    avail = av1 & av2
    if int(avail.sum()) < 2:
        return list(cands), meta

    agree_mask = avail & ((z1 * z2) > 0.0)
    a_wt = np.where(agree_mask, np.maximum(0.0, 1.0 - np.abs(z1 - z2) / 3.0), 0.0)
    meta["agree_frac"] = float(np.mean(a_wt > 0.0))
    sum_a = float(np.sum(a_wt))
    if sum_a <= 1e-9:
        return list(cands), meta

    if mode == "s13_pub0522_fr_flare":
        if fr_scores is not None:
            sfr_a = np.asarray(fr_scores, dtype=np.float64)[idx_a]
            zfr, avfr = _robust_z_window(sfr_a)
        else:
            zfr = np.zeros(len(idx_a), dtype=np.float64)
            avfr = np.zeros(len(idx_a), dtype=bool)
        c_both = 0.50 * z1 + 0.50 * z2
        c_tri = 0.40 * zfr + 0.30 * z1 + 0.30 * z2
        c_vec = np.where(avfr, c_tri, c_both)
    else:
        c_vec = 0.50 * z1 + 0.50 * z2

    mu = float(np.sum(a_wt * c_vec) / sum_a)
    d_vec = np.where(a_wt > 0.0, a_wt * (c_vec - mu), 0.0)
    d_max = max(1.0, float(np.max(np.abs(d_vec))))
    h_vec = d_vec / d_max

    b_sub = np.asarray(base_scores, dtype=np.float64)[idx_a] if base_scores is not None else None
    b_vec = _bounded_base_window(b_sub, p0_a)

    chosen_alpha = 0.0
    chosen_order_a: list[int] = list(range(len(idx_a)))
    chosen_disp = 0
    cand_a = [cands[i] for i in idx_a.tolist()]

    for alpha in (0.15, 0.075, 0.0375, 0.0):
        if alpha == 0.0:
            chosen_alpha = 0.0
            chosen_order_a = list(range(len(idx_a)))
            chosen_disp = 0
            break
        t_vec = (1.0 - alpha) * b_vec + alpha * h_vec
        order_a = sorted(range(len(idx_a)), key=lambda i: (-float(t_vec[i]), int(p0_a[i])))
        disp = max(abs((new_pos + 2) - int(p0_a[old_i])) for new_pos, old_i in enumerate(order_a))
        if disp <= max_disp:
            chosen_alpha = alpha
            chosen_order_a = order_a
            chosen_disp = disp
            break

    p_final = [cands[0]] + [cand_a[i] for i in chosen_order_a] + cands[a_end:]

    # Strict invariant verification: fail closed to exact base order!
    try:
        assert len(p_final) == n
        assert p_final[0] == cands[0]
        assert p_final[a_end:] == cands[a_end:]
        assert sorted(p_final) == sorted(cands)
        assert chosen_disp <= max_disp
    except AssertionError:
        meta["fallback_invariant"] = True
        return list(cands), meta

    meta["alpha"] = float(chosen_alpha)
    meta["max_disp"] = int(chosen_disp)
    meta["reranked"] = p_final != cands
    return p_final, meta


def _find_ckpt_dir(roots: list[Path], pattern: str) -> Path:
    hits: list[Path] = []
    for r in roots:
        if not r.exists():
            continue
        if r.is_dir():
            hits.extend(r.glob(pattern))
            hits.extend(r.rglob(pattern))
    assert hits, f"No checkpoints matching {pattern} in {roots}"
    hits.sort(key=lambda p: (len(str(p)), str(p)))
    return hits[0].parent


@torch.inference_mode()
def _score_rawpeak_flare_v1_ce_strat_5fold(
    cand_df: pd.DataFrame,
    spec_pack: dict[str, Any],
    gstore: dict[str, np.ndarray],
    row_si: np.ndarray,
    flare_dir: Path,
    device: torch.device,
    *,
    max_specs_per_mol: int = 8,
) -> np.ndarray:
    """100% Pure-FP32 5-fold `RawPeak-FLARE-v1` scoring with `ce_strat k=8` & sequential fold loading."""
    ckpts = sorted(flare_dir.glob("rawpeak_flare_fold*.pt"))
    assert ckpts, f"No RawPeak-FLARE checkpoints found in {flare_dir}"
    mids = cand_df["molecule_id"].astype(str).unique().tolist()
    mid_to_i = {m: i for i, m in enumerate(mids)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64)

    sel_specs: list[int] = []
    mol_slices: list[tuple[int, int]] = []
    for m in mids:
        s_arr = spec_pack["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64))
        st = len(sel_specs)
        ch = _choose_mol_specs(s_arr, spec_pack, max_specs_per_mol)
        sel_specs.extend(ch.tolist())
        mol_slices.append((st, len(sel_specs)))

    if not sel_specs:
        return np.zeros(len(cand_df), dtype=np.float32)

    sel_idx = np.asarray(sel_specs, dtype=np.int64)
    p_row_l, p_sp_l, p_c_l = [], [], []
    for r_i, (qi, si) in enumerate(zip(row_qi.tolist(), row_si.tolist())):
        s0, s1 = mol_slices[qi]
        for sp_p in range(s0, s1):
            p_row_l.append(r_i)
            p_sp_l.append(sp_p)
            p_c_l.append(si)
    p_row = np.asarray(p_row_l, dtype=np.int64)
    p_sp = np.asarray(p_sp_l, dtype=np.int64)
    p_c = np.asarray(p_c_l, dtype=np.int64)

    n_u = len(gstore["node_ptr"]) - 1
    ens = np.zeros(len(cand_df), dtype=np.float64)

    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = RawPeakFLARENet(
            d_model=int(ck.get("d_model", 192)),
            n_heads=4,
            peak_layers=2,
            cross_layers=2,
            gine_layers=4,
            dropout=0.0,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        pt_l, pp_l = [], []
        for i in range(0, len(sel_idx), 256):
            si = sel_idx[i : i + 256]
            pt, pp, _ = model.encode_peaks(
                torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu())
            pp_l.append(pp.cpu())
        P_TOK = torch.cat(pt_l, dim=0)
        P_PAD = torch.cat(pp_l, dim=0)
        P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

        ct_l, cp_l = [], []
        for i in range(0, n_u, 512):
            idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu())
            cp_l.append(cpad.cpu())
        C_TOK = torch.cat(ct_l, dim=0)
        C_PAD = torch.cat(cp_l, dim=0)

        sc_sum = np.zeros(len(cand_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
        for i in range(0, len(p_row), 1024):
            sb = p_sp[i : i + 1024]
            cbi = p_c[i : i + 1024]
            sc = model.score_pairs(
                P_TOK[sb].to(device),
                P_PAD[sb].to(device),
                P_HMZ[sb].to(device),
                C_TOK[cbi].to(device),
                C_PAD[cbi].to(device),
            )
            np.add.at(sc_sum, p_row[i : i + 1024], sc.cpu().numpy().astype(np.float64))
            np.add.at(sc_cnt, p_row[i : i + 1024], 1.0)
        fold_s = np.where(sc_cnt > 0, sc_sum / np.maximum(sc_cnt, 1.0), 0.0)
        ens += np.nan_to_num(fold_s, nan=0.0) / float(len(ckpts))

        del model, P_TOK, P_PAD, C_TOK, C_PAD
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return ens.astype(np.float32)


def _score_frnet_active(
    active_df: pd.DataFrame,
    qs_df: pd.DataFrame,
    roots: list[Path],
    device: torch.device,
) -> np.ndarray:
    """Pure-FP32 Unlocked FRNet scoring strictly over active window rows."""
    fr_ckpt = _find_asset("fr_model.pt", roots, prefer="fr3to25")
    if fr_ckpt is None:
        return np.full(len(active_df), np.nan, dtype=np.float32)
    if str(fr_ckpt.parent) not in sys.path:
        sys.path.insert(0, str(fr_ckpt.parent))
    import fragfeat  # type: ignore
    from model import FRNet  # type: ignore

    fragfeat.warmup()
    ck_fr = torch.load(fr_ckpt, map_location="cpu", weights_only=False)
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device).eval()
    fr_model.load_state_dict(ck_fr["state"] if isinstance(ck_fr, dict) and "state" in ck_fr else ck_fr)

    spec_by_mid = _build_spec_dict(qs_df)
    fr_scores = np.full(len(active_df), np.nan, dtype=np.float32)
    for mid, g in active_df.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        fs, _ = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid.get(str(mid), []), g["smiles"].astype(str).tolist(), device)
        fr_scores[idxs] = fs
    del fr_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return fr_scores


def apply_wave7_safe_residual(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    *,
    mode: str = "s12_s2base_flare",
    base_scores_parquet: str | None = None,
    nb_t0: float | None = None,
    search_roots: list[Path] | None = None,
    guard_tau: float = 0.825,
    max_disp: int = 2,
    min_remaining_s: float = 900.0,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Production Wave-7 safe post-hook over frozen `S2-v2 (0.524)` or public `0.522` submissions."""
    t0 = time.time()
    timings: dict[str, float] = {}

    if isinstance(nb_t0, (int, float)):
        rem_s = 8.75 * 3600.0 - (time.time() - float(nb_t0))
        if rem_s < min_remaining_s:
            return dict(base_submission), {
                "status": "skipped_time_budget",
                "mode": mode,
                "remaining_s": round(rem_s, 1),
                "n_molecules": len(base_submission),
                "rank1_changed": 0,
                "tail_changed": 0,
                "max_displacement": 0,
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

    # Score unguarded active-window rows (Ranks 2..10); during small dry runs with 0 unguarded processed mols,
    # also probe up to 12 guarded processed mols so encoder pipelines & finiteness are verified end-to-end!
    target_mids = list(unguarded_mids)
    if not target_mids and probe_mids:
        target_mids = probe_mids[:12]

    active_rows = []
    for mid_s in target_mids:
        cands = base_submission[mid_s]
        for smi in cands[1:min(10, len(cands))]:
            active_rows.append({"molecule_id": mid_s, "smiles": str(smi)})
    timings["load_meta_s"] = round(time.time() - t_s, 1)

    active_df = pd.DataFrame(active_rows)
    n_active_rows = len(active_df)
    sc_fl1 = np.zeros(n_active_rows, dtype=np.float32)
    sc_fl2 = np.zeros(n_active_rows, dtype=np.float32)
    sc_fr = np.full(n_active_rows, np.nan, dtype=np.float32)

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

        if mode == "s13_pub0522_fr_flare":
            t_s = time.time()
            sc_fr = _score_frnet_active(active_df, qs_sub, roots, device)
            timings["frnet_s"] = round(time.time() - t_s, 1)

    pair_scores: dict[tuple[str, str], tuple[float, float, float]] = {}
    if n_active_rows > 0:
        for i, r in enumerate(active_df.itertuples(index=False)):
            pair_scores[(str(r.molecule_id), str(r.smiles))] = (float(sc_fl1[i]), float(sc_fl2[i]), float(sc_fr[i]))

    t_s = time.time()
    out_sub: dict[str, list[str]] = {}
    alpha_hist = {"0.15": 0, "0.075": 0, "0.0375": 0, "0.0": 0}
    agree_fracs: list[float] = []
    n_reranked = 0
    n_fallback_inv = 0
    r1_changed = 0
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
        fr_arr = np.full(n_c, np.nan, dtype=np.float64)
        base_arr = np.full(n_c, np.nan, dtype=np.float64)
        for pos in range(1, min(10, n_c)):
            sm = str(cands[pos])
            sc_t = pair_scores.get((mid_s, sm))
            if sc_t is not None:
                fl1_arr[pos], fl2_arr[pos], fr_arr[pos] = sc_t
            if (mid_s, sm) in base_score_map:
                base_arr[pos] = base_score_map[(mid_s, sm)]

        new_cands, m_info = reorder_molecule_safe_residual(
            cands,
            fl1_arr,
            fl2_arr,
            fr_scores=(fr_arr if mode == "s13_pub0522_fr_flare" else None),
            base_scores=(base_arr if base_score_map else None),
            library_max=q_lib,
            processed=q_proc,
            mode=mode,
            guard_tau=guard_tau,
            max_disp=max_disp,
        )
        out_sub[mid_s] = new_cands
        if new_cands[0] != cands[0]:
            r1_changed += 1
        if new_cands[min(10, n_c):] != cands[min(10, n_c):]:
            tail_changed += 1
        if sorted(new_cands) != sorted(cands):
            exact_cand_ok = False
        if m_info["fallback_invariant"]:
            n_fallback_inv += 1
        if m_info["reranked"]:
            n_reranked += 1
        ak = str(m_info["alpha"])
        if ak not in alpha_hist:
            alpha_hist[ak] = 0
        alpha_hist[ak] += 1
        agree_fracs.append(float(m_info["agree_frac"]))
        max_disp_obs = max(max_disp_obs, int(m_info["max_disp"]))

    assert r1_changed == 0, f"Rank-1 invariance violated: {r1_changed}"
    assert tail_changed == 0, f"TailLock(11-25) invariance violated: {tail_changed}"
    assert exact_cand_ok, "Exact candidate-set preservation violated!"
    assert max_disp_obs <= max_disp, f"Displacement cap violated: {max_disp_obs}"
    timings["reorder_s"] = round(time.time() - t_s, 2)
    timings["total_s"] = round(time.time() - t0, 1)

    pk_lens = np.asarray([len(x) if x is not None else 0 for x in qs_df["ms2_mzs"]], dtype=np.int64) if "ms2_mzs" in qs_df.columns else np.zeros(1, dtype=np.int64)
    v1_fin = float(np.isfinite(sc_fl1).mean()) if n_active_rows > 0 else 1.0
    v2_fin = float(np.isfinite(sc_fl2).mean()) if n_active_rows > 0 else 1.0
    fr_fin = float(np.isfinite(sc_fr).mean()) if (n_active_rows > 0 and mode == "s13_pub0522_fr_flare") else None
    v12_rho = float(spearmanr(sc_fl1, sc_fl2).statistic) if (n_active_rows >= 3 and np.isfinite(sc_fl1).all() and np.isfinite(sc_fl2).all()) else None

    receipt: dict[str, Any] = {
        "status": "applied",
        "mode": mode,
        "guard_tau": float(guard_tau),
        "max_disp_cap": int(max_disp),
        "n_molecules": len(out_sub),
        "n_unguarded_active": len(unguarded_mids),
        "n_scored_mols": len(target_mids),
        "n_scored_rows": n_active_rows,
        "class1_guarded_0825": int(n_class1_0825),
        "n_reranked": int(n_reranked),
        "rank1_changed": int(r1_changed),
        "tail_changed": int(tail_changed),
        "max_displacement": int(max_disp_obs),
        "exact_candidate_set_preserved": bool(exact_cand_ok),
        "fallback_invariant_count": int(n_fallback_inv),
        "alpha_hist": alpha_hist,
        "mean_flare_agree_frac": round(float(np.mean(agree_fracs)), 4) if agree_fracs else 0.0,
        "flare_v1_v2_spearman": round(v12_rho, 4) if (v12_rho is not None and math.isfinite(v12_rho)) else None,
        "channel_finite_frac": {
            "flare_v1": round(v1_fin, 4),
            "flare_v2": round(v2_fin, 4),
            **({"frnet": round(fr_fin, 4)} if fr_fin is not None else {}),
        },
        "base_scores_loaded_pairs": len(base_score_map),
        "peak_count_quantiles": {
            "p25": int(np.percentile(pk_lens, 25)),
            "p50": int(np.percentile(pk_lens, 50)),
            "p75": int(np.percentile(pk_lens, 75)),
            "max": int(np.max(pk_lens)),
        },
        "timings": timings,
    }
    return out_sub, receipt
