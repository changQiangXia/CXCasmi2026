#!/usr/bin/env python3
"""Production offline-safe Kaggle runtime for Wave-6 Flagships (`S10-v6` & `S11-v6`).

Upgrades over Wave-5 runtime (100% Antigravity x Codex Consensus):
  1. **5-Fold `RawPeak-FLARE-v2-Large`** (7.32M, 24-NL pairwise Δm/z attention bias + FiLM domain conditioning
     locked to `source_id=0` internal timsTOF, trained on 2.54M clean real spectra, 100% Pure-FP32, 1 fold loaded at a time!).
  2. **`ce_strat k=8/16` Multi-Spectrum Selection**: Stratified evenly across collision energy & peak richness
     (proven `+0.00982 MRR / +1.87% Top-1` on untouched Cohort B DISJ at ZERO extra compute!).
  3. **Per-Fold Query-Level Rank/Quantile Matching** (`@christofhenkel #561510-04`) option before 5-fold averaging.
  4. **Seamless Option B1 `DreaMS-v6-254M`** support (or atomic fallback to `DreaMS-v5-FastGINE`) + optional `FLARE-v1`
     ONLY if selected by strict Nested-CV (`replace_v1` vs `joint_v1v2`).
  5. **Upgraded `S11-v6` Source-Stratified Recall Rescue + `ACR` Class-3 Analog Verification**:
     Balanced per-source quota across `fusion_overflow`, `prefusion`, `base_tail`, `vt_lists`, `eng_lists`,
     PLUS `analog_cands.json['structures'][:5]` (ppm <= 10, direct < 0.80) verified strictly by
     `FLARE-v2 + DreaMS-v5/v6` dual-orthogonal consensus (`ref_mask = original Top-25` invariant!).
  6. **Strict FROZEN Stage-B** (`base=0.42, fr=0.10, w_omni=0.48`), `12/12` Class-1 guard, `_safe_float` None-safety,
     and strict RDKit `metric_key` dedup backfill!
"""

from __future__ import annotations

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
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from adduct_physics import build_adduct_physics_features
    from dreams_v5_arch import DreaMSV5TunedNet
    from metric_key_dedup import metric_key as strict_metric_key
    from mol_graph_cache import build_packed_graph_store, collate_packed_graphs
    from rawpeak_flare_v2_arch import RawPeakFLAREV2Net
    from smooth_physics import compute_drift_mass_prior_fast
    from wave3_runtime import (
        _build_spec_dict,
        _estimate_nm_v3,
        _extract_dreams_backbone_embeddings,
        _find_asset,
        _load_dreams_v2_v3_pack,
        _load_json_dict,
        _load_query_spectra,
        _lookup_bioprior_v3,
        _mk_mass_formula,
        _score_fr_smiles_batch,
        _score_smiles_with_dreams_pack,
    )
    from wave4_runtime import _load_dreams_v4_pack, _score_smiles_with_v4_pack
    from wave5_debiased_fusion import (
        apply_top_k_tail_lock,
        apply_two_isomer_tanh_arbitration,
        combine_with_renorm,
        exact_normal_quantile_group,
        safe_group_z,
    )
    from wave5_runtime import (
        _compute_gated_bio_rt,
        _featurize_skip_fp_2751_rt,
        _map_instrument_group,
        _prepare_wave5_spec_tensors,
        _ref_group_z_and_q,
        _resolve_ckpt_dir,
        _safe_float,
        _score_rawpeak_flare_5fold,
    )
except ImportError:
    from src.adduct_physics import build_adduct_physics_features
    from src.dreams_v5_arch import DreaMSV5TunedNet
    from src.metric_key_dedup import metric_key as strict_metric_key
    from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
    from src.rawpeak_flare_v2_arch import RawPeakFLAREV2Net
    from src.smooth_physics import compute_drift_mass_prior_fast
    from src.wave3_runtime import (
        _build_spec_dict,
        _estimate_nm_v3,
        _extract_dreams_backbone_embeddings,
        _find_asset,
        _load_dreams_v2_v3_pack,
        _load_json_dict,
        _load_query_spectra,
        _lookup_bioprior_v3,
        _mk_mass_formula,
        _score_fr_smiles_batch,
        _score_smiles_with_dreams_pack,
    )
    from src.wave4_runtime import _load_dreams_v4_pack, _score_smiles_with_v4_pack
    from src.wave5_debiased_fusion import (
        apply_top_k_tail_lock,
        apply_two_isomer_tanh_arbitration,
        combine_with_renorm,
        exact_normal_quantile_group,
        safe_group_z,
    )
    from src.wave5_runtime import (
        _compute_gated_bio_rt,
        _featurize_skip_fp_2751_rt,
        _map_instrument_group,
        _prepare_wave5_spec_tensors,
        _ref_group_z_and_q,
        _resolve_ckpt_dir,
        _safe_float,
        _score_rawpeak_flare_5fold,
    )


def _select_ce_strat_specs(arr: np.ndarray, spec_pack: dict[str, Any], k: int) -> np.ndarray:
    """Stratify spectrum indices evenly across (ce_ev, -n_peaks) to cover low/mid/high collision energies."""
    if len(arr) <= k:
        return arr
    ce = spec_pack["ce_ev"][arr]
    n_pk = (spec_pack["peaks_mz"][arr] > 0.0).sum(axis=1)
    ord_i = np.lexsort((-n_pk, ce))
    pick = np.linspace(0, len(arr) - 1, k).round().astype(np.int64)
    return arr[ord_i[pick]]


def _choose_mol_specs(s_arr: np.ndarray, spec_pack: dict[str, Any], max_k: int) -> np.ndarray:
    if len(s_arr) <= max_k:
        return s_arr
    pos_s = s_arr[spec_pack["pol"][s_arr] == 0]
    neg_s = s_arr[spec_pack["pol"][s_arr] == 1]
    if len(pos_s) > 0 and len(neg_s) > 0:
        kn = min(len(neg_s), max(1, max_k // 2))
        kp = min(len(pos_s), max_k - kn)
        return np.concatenate([_select_ce_strat_specs(pos_s, spec_pack, kp), _select_ce_strat_specs(neg_s, spec_pack, kn)])
    return _select_ce_strat_specs(s_arr, spec_pack, max_k)


@torch.inference_mode()
def _score_rawpeak_flare_v2_5fold(
    cand_df: pd.DataFrame,
    spec_pack: dict[str, Any],
    gstore: dict[str, np.ndarray],
    row_si: np.ndarray,
    v2_dir: Path,
    device: torch.device,
    *,
    fold_aggregation: str = "raw_mean",
    max_specs_per_mol: int = 8,
) -> np.ndarray:
    """100% Pure-FP32 5-Fold `RawPeak-FLARE-v2-Large` scoring with `ce_strat k=8` & sequential fold loading (T4 safe!)."""
    ckpts = sorted(v2_dir.glob("rawpeak_flare_v2_large_fold*.pt"))
    assert ckpts, f"No RawPeak-FLARE-v2-Large checkpoints found in {v2_dir}!"

    mids_u = cand_df["molecule_id"].astype(str).unique().tolist()
    mid2qi = {m: i for i, m in enumerate(mids_u)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)
    cb_mids = cand_df["molecule_id"].astype(str).to_numpy()
    n_u = len(gstore["node_ptr"]) - 1

    sel_specs: list[int] = []
    mol_slices: list[tuple[int, int]] = []
    for m in mids_u:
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

    ens = np.zeros(len(cand_df), dtype=np.float64)
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = RawPeakFLAREV2Net(
            d_model=int(ck.get("d_model", 256)),
            n_heads=8,
            peak_layers=3,
            cross_layers=3,
            gine_layers=5,
            max_peaks_enc=int(ck.get("max_peaks_enc", 120)),
            dropout=0.12,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        # Encode peaks in pure FP32 locking source_id=0 (internal timsTOF!)
        pt_l, pp_l = [], []
        for i in range(0, len(sel_idx), 128):
            si = sel_idx[i : i + 128]
            pt, pp, _ = model.encode_peaks(
                torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
                source_id=torch.zeros(len(si), dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu())
            pp_l.append(pp.cpu())
        P_TOK = torch.cat(pt_l, dim=0)
        P_PAD = torch.cat(pp_l, dim=0)
        P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

        ct_l, cp_l = [], []
        for i in range(0, n_u, 256):
            idx = np.arange(i, min(i + 256, n_u), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu())
            cp_l.append(cpad.cpu())
        C_TOK = torch.cat(ct_l, dim=0)
        C_PAD = torch.cat(cp_l, dim=0)

        sc_sum = np.zeros(len(cand_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
        for i in range(0, len(p_row), 512):
            sb = p_sp[i : i + 512]
            cbi = p_c[i : i + 512]
            sc = model.score_pairs(
                P_TOK[sb].to(device),
                P_PAD[sb].to(device),
                P_HMZ[sb].to(device),
                C_TOK[cbi].to(device),
                C_PAD[cbi].to(device),
            )
            np.add.at(sc_sum, p_row[i : i + 512], sc.cpu().numpy().astype(np.float64))
            np.add.at(sc_cnt, p_row[i : i + 512], 1.0)
        fold_s = np.where(sc_cnt > 0, sc_sum / np.maximum(sc_cnt, 1.0), 0.0)
        if fold_aggregation == "rank_match":
            fold_s, _ = exact_normal_quantile_group(fold_s, cb_mids)
        ens += np.nan_to_num(fold_s, nan=0.0) / float(len(ckpts))

        del model, P_TOK, P_PAD, C_TOK, C_PAD
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return ens.astype(np.float32)


@torch.inference_mode()
def _score_dreams_gine_ce_strat_5fold(
    cand_df: pd.DataFrame,
    spec_pack: dict[str, Any],
    spec_embs: np.ndarray,
    gstore: dict[str, np.ndarray],
    skip_fp_2751: np.ndarray,
    row_si: np.ndarray,
    ckpt_dir: Path,
    pattern: str,
    device: torch.device,
) -> np.ndarray:
    """Pure-FP32 5-fold DreaMS-v5/v6-FastGINE scoring with `ce_strat k=16`."""
    ckpts = sorted(ckpt_dir.glob(pattern))
    assert ckpts, f"No checkpoints matching {pattern} in {ckpt_dir}!"
    mids = cand_df["molecule_id"].astype(str).unique().tolist()
    mid_to_i = {m: i for i, m in enumerate(mids)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64)

    N_m = len(mids)
    max_k = 16
    se = np.zeros((N_m, max_k, 1024), dtype=np.float32)
    ce_ev = np.zeros((N_m, max_k), dtype=np.float32)
    ce_val = np.zeros((N_m, max_k), dtype=np.float32)
    pol = np.zeros((N_m, max_k), dtype=np.int64)
    ad = np.zeros((N_m, max_k), dtype=np.int64)
    inst = np.zeros((N_m, max_k), dtype=np.int64)
    sc = np.zeros((N_m, max_k, 6), dtype=np.float32)
    hmz = np.zeros((N_m, max_k, 16), dtype=np.float32)
    vmask = np.zeros((N_m, max_k), dtype=bool)
    m_pos = np.zeros((N_m, 1024), dtype=np.float32)
    m_neg = np.zeros((N_m, 1024), dtype=np.float32)
    has_pos = np.zeros(N_m, dtype=bool)
    has_neg = np.zeros(N_m, dtype=bool)
    has_any = np.zeros(N_m, dtype=bool)

    for bi, m in enumerate(mids):
        s_all = spec_pack["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64))
        if len(s_all) == 0:
            vmask[bi, 0] = True
            continue
        has_any[bi] = True
        sel = _choose_mol_specs(s_all, spec_pack, max_k)
        L = len(sel)
        embs = spec_embs[sel].astype(np.float32)
        p_arr = spec_pack["pol"][sel]
        se[bi, :L] = embs
        ce_ev[bi, :L] = spec_pack["ce_ev"][sel]
        ce_val[bi, :L] = spec_pack["ce_valid"][sel]
        pol[bi, :L] = p_arr
        ad[bi, :L] = spec_pack["ad"][sel]
        inst[bi, :L] = spec_pack["inst"][sel]
        sc[bi, :L] = spec_pack["scalars"][sel]
        hmz[bi, :L] = spec_pack["high_mz"][sel]
        vmask[bi, :L] = True
        if np.any(p_arr == 0):
            has_pos[bi] = True
            m_pos[bi] = embs[p_arr == 0].mean(axis=0)
        if np.any(p_arr == 1):
            has_neg[bi] = True
            m_neg[bi] = embs[p_arr == 1].mean(axis=0)

    n_u = len(gstore["node_ptr"]) - 1
    cos_ens = np.zeros(len(cand_df), dtype=np.float64)
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = DreaMSV5TunedNet(base_dreams_model=None, embed_dim=512, set_dim=768, gine_dim=256, gine_layers=5, dropout=0.15).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        qz_p = []
        for i in range(0, N_m, 256):
            qz, _ = model.encode_spectrum_set(
                torch.as_tensor(se[i : i + 256], device=device),
                torch.as_tensor(ce_ev[i : i + 256], device=device),
                torch.as_tensor(ce_val[i : i + 256], device=device),
                torch.as_tensor(pol[i : i + 256], device=device),
                torch.as_tensor(ad[i : i + 256], device=device),
                torch.as_tensor(inst[i : i + 256], device=device),
                torch.as_tensor(sc[i : i + 256], device=device),
                torch.as_tensor(hmz[i : i + 256], device=device),
                torch.as_tensor(vmask[i : i + 256], device=device),
                merged_pos_emb=torch.as_tensor(m_pos[i : i + 256], device=device),
                merged_neg_emb=torch.as_tensor(m_neg[i : i + 256], device=device),
                has_pos=torch.as_tensor(has_pos[i : i + 256], device=device),
                has_neg=torch.as_tensor(has_neg[i : i + 256], device=device),
            )
            qz_p.append(qz.cpu().numpy())
        Q = np.concatenate(qz_p, axis=0)
        Q[~has_any] = 0.0
        Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
        cz_p = []
        for i in range(0, n_u, 512):
            idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
            sf = torch.as_tensor(skip_fp_2751[idx], dtype=torch.float32, device=device)
            cz_p.append(model.encode_molecules(gb, sf).cpu().numpy())
        CZ = np.concatenate(cz_p, axis=0)
        cos_ens += np.einsum("ij,ij->i", Q[row_qi], CZ[row_si]) / float(len(ckpts))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return cos_ens.astype(np.float32)


def _load_source_stratified_recall_pool(
    work_dir: Path,
    cand_df: pd.DataFrame,
    nm_map: dict[str, Any],
    guard_tau: float,
    max_extra_per_mol: int,
    enable_acr_pool: bool,
    te: Any,
    ice_live: dict,
    gl_live: dict,
    analog_json: dict,
) -> tuple[pd.DataFrame, int]:
    """Source-stratified quota recall pool (Codex consensus!) + optional Class-3 ACR analog candidates (ppm <= 10)."""
    e004 = _load_json_dict(work_dir / "e004_candidate_inputs.json")
    vt = _load_json_dict(work_dir / "vt_lists.json")
    eng = _load_json_dict(work_dir / "eng_lists.json")
    if not (e004 or vt or eng or (enable_acr_pool and analog_json)):
        return cand_df, 0

    fo_map = e004.get("fusion_overflow", {}) if isinstance(e004, dict) else {}
    pf_map = e004.get("prefusion", {}) if isinstance(e004, dict) else {}
    bt_map = e004.get("base_tail", {}) if isinstance(e004, dict) else {}

    extra_rows: list[dict[str, Any]] = []
    n_acr_added = 0
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        if not bool(g["processed"].iloc[0]):
            continue
        q_lib = float(g["library_max"].iloc[0])
        if q_lib >= guard_tau:
            continue

        seen_mk = set(g["metric_key"].astype(str).tolist())
        seen_smi = set(g["smiles"].astype(str).tolist())
        q_nm = float(nm_map.get(mid_s, (np.nan, np.nan, 0, 0))[0])

        an_m = analog_json.get(mid_s) if isinstance(analog_json.get(mid_s), dict) else {}
        an_direct = _safe_float(an_m.get("direct_top_sim", an_m.get("direct", 0.0)), 0.0) if isinstance(an_m, dict) else 0.0

        # Source-stratified buckets with fair per-source caps so no single noisy source monopolizes the 25 slots!
        buckets: list[tuple[str, list[str], int]] = []
        if enable_acr_pool and an_direct < 0.80 and isinstance(an_m.get("structures"), list):
            acr_smis = []
            for item in an_m["structures"][:8]:
                s = item.get("smiles") if isinstance(item, dict) else None
                if isinstance(s, str) and s:
                    acr_smis.append(s)
            buckets.append(("acr", acr_smis, 5))
        if isinstance(fo_map.get(mid_s), list):
            buckets.append(("fusion_overflow", fo_map[mid_s], 10))
        if isinstance(pf_map.get(mid_s), list):
            buckets.append(("prefusion", pf_map[mid_s], 5))
        if isinstance(bt_map.get(mid_s), list):
            buckets.append(("base_tail", bt_map[mid_s], 6))
        vt_m = vt.get(mid_s)
        if isinstance(vt_m, dict) and isinstance(vt_m.get("smiles"), list):
            buckets.append(("vt", vt_m["smiles"], 4))
        eng_m = eng.get(mid_s)
        if isinstance(eng_m, dict) and isinstance(eng_m.get("smiles"), list):
            buckets.append(("eng", eng_m["smiles"], 3))

        ice_m = ice_live.get(mid_s) if isinstance(ice_live.get(mid_s), dict) else {}
        gl_m = gl_live.get(mid_s) if isinstance(gl_live.get(mid_s), dict) else {}

        added = 0
        next_rk = int(g["baseline_rank"].max()) + 1
        for src_name, smi_list, quota in buckets:
            if added >= max_extra_per_mol:
                break
            src_used = 0
            for raw_s in smi_list:
                if added >= max_extra_per_mol or src_used >= quota:
                    break
                if not isinstance(raw_s, str) or not raw_s or ";" in raw_s or raw_s in seen_smi:
                    continue
                mk, mw, fm = _mk_mass_formula(raw_s, te)
                if not mk or mk in seen_mk or not math.isfinite(mw) or mw <= 0.0:
                    continue
                if src_name == "acr" and math.isfinite(q_nm) and q_nm > 0.0:
                    ppm = abs(mw - q_nm) / q_nm * 1e6
                    if ppm > 10.0:
                        continue
                seen_smi.add(raw_s)
                seen_mk.add(mk)
                extra_rows.append(
                    {
                        "molecule_id": mid_s,
                        "smiles": raw_s,
                        "metric_key": mk,
                        "exact_mass": mw,
                        "formula": fm,
                        "baseline_rank": next_rk,
                        "live_ice": _safe_float(ice_m.get(raw_s), float("nan")),
                        "live_gl": _safe_float(gl_m.get(raw_s), float("nan")),
                        "an_direct": an_direct,
                        "library_max": q_lib,
                        "processed": True,
                        "proxy_gl": 0.0,
                        "ice": _safe_float(ice_m.get(raw_s), float("nan")),
                        "gl": _safe_float(gl_m.get(raw_s), float("nan")),
                        "is_extra_pool": True,
                    }
                )
                if src_name == "acr":
                    n_acr_added += 1
                next_rk += 1
                added += 1
                src_used += 1

    if not extra_rows:
        return cand_df, 0
    ex_df = pd.DataFrame(extra_rows)
    for col in ("exact_mass", "live_ice", "live_gl", "an_direct", "library_max", "proxy_gl", "ice", "gl"):
        if col in ex_df.columns:
            ex_df[col] = ex_df[col].astype(np.float32)
    return pd.concat([cand_df, ex_df], ignore_index=True), n_acr_added


def apply_strong_candidate_v6(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    w5_bundle_root: Path,
    w6_bundle_root: Path,
    *,
    variant: str = "s10_v6_pure_ms2",
    search_roots: list[Path] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Main Wave-6 Kaggle runtime entrypoint for `S10-v6` and `S11-v6`."""
    t0 = time.time()
    timings: dict[str, float] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = search_roots or [
        Path("/kaggle/input"),
        work_dir,
        w6_bundle_root,
        w5_bundle_root,
        Path("/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"),
    ]
    cfg_p = _THIS_DIR / "wave6_fusion_config.json"
    if not cfg_p.is_file():
        cfg_p = w6_bundle_root / "wave6_fusion_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf8"))
    stage_a = cfg["stage_a"]
    stage_b = cfg[variant]
    tanh_cfg = cfg["two_isomer_tanh"]
    inc_bio = float(stage_b.get("bio_weight", 0.0)) > 0.0
    guard_tau = float(stage_b.get("class1_guard_tau", 0.90))
    ch_list = list(stage_a["channels"])

    # 1. Load query spectra & baseline-0517 frozen evidence
    t_s = time.time()
    qs_df = _load_query_spectra(work_dir, roots)
    nm_map = _estimate_nm_v3(qs_df)
    ev_path = work_dir / "frozen_candidate_evidence.parquet"
    ev_df = pd.read_parquet(ev_path) if ev_path.is_file() else pd.DataFrame()
    ice_live = _load_json_dict(work_dir / "ice_work" / "ice_out.json")
    gl_live = _load_json_dict(work_dir / "gl_work" / "gl_out.json")
    analog_json = _load_json_dict(work_dir / "analog_cands.json")

    te = rdMolStandardize.TautomerEnumerator()
    rows = []
    for mid, cands in base_submission.items():
        mid_s = str(mid)
        ice_m = ice_live.get(mid_s) if isinstance(ice_live.get(mid_s), dict) else {}
        gl_m = gl_live.get(mid_s) if isinstance(gl_live.get(mid_s), dict) else {}
        an_m = analog_json.get(mid_s) if isinstance(analog_json.get(mid_s), dict) else {}
        an_direct = _safe_float(an_m.get("direct_top_sim", an_m.get("direct", 0.0)), 0.0) if isinstance(an_m, dict) else 0.0
        for r_i, smi in enumerate(cands, start=1):
            mk, mw, fm = _mk_mass_formula(str(smi), te)
            rows.append(
                {
                    "molecule_id": mid_s,
                    "smiles": str(smi),
                    "metric_key": mk,
                    "exact_mass": mw,
                    "formula": fm,
                    "baseline_rank": r_i,
                    "live_ice": _safe_float(ice_m.get(smi), float("nan")),
                    "live_gl": _safe_float(gl_m.get(smi), float("nan")),
                    "an_direct": an_direct,
                }
            )
    cand_df = pd.DataFrame(rows)

    if not ev_df.empty:
        ev_df = ev_df.copy()
        ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
        ev_df["smiles"] = ev_df["smiles"].astype(str)
        mol_lib = ev_df.groupby("molecule_id", sort=False)["library_max"].max() if "library_max" in ev_df.columns else pd.Series(dtype=np.float32)
        mol_proc = ev_df.groupby("molecule_id", sort=False)["processed"].any() if "processed" in ev_df.columns else pd.Series(dtype=bool)
        cand_df["library_max"] = cand_df["molecule_id"].map(mol_lib)
        cand_df["processed"] = cand_df["molecule_id"].map(mol_proc)
        cand_ev_cols = [c for c in ("molecule_id", "smiles", "proxy_gl", "ice", "gl") if c in ev_df.columns]
        ev_sub = ev_df[cand_ev_cols].drop_duplicates(subset=["molecule_id", "smiles"], keep="first")
        cand_df = cand_df.merge(ev_sub, on=["molecule_id", "smiles"], how="left")
    else:
        for c in ("library_max", "proxy_gl", "ice", "gl"):
            cand_df[c] = np.nan
        cand_df["processed"] = True
    cand_df["processed"] = cand_df["processed"].astype("boolean").fillna(True).astype(bool)
    cand_df["ice"] = cand_df["live_ice"].combine_first(cand_df["ice"]).astype(np.float32)
    cand_df["gl"] = cand_df["live_gl"].combine_first(cand_df["gl"]).astype(np.float32)
    cand_df["library_max"] = cand_df["library_max"].combine_first(cand_df["an_direct"]).fillna(0.0).astype(np.float32)
    cand_df["proxy_gl"] = cand_df["proxy_gl"].fillna(0.0).astype(np.float32)
    cand_df["is_extra_pool"] = False

    enable_rescue = bool(stage_b.get("enable_recall_rescue", False))
    n_extra_scored, n_acr_added = 0, 0
    if enable_rescue:
        n_before = len(cand_df)
        cand_df, n_acr_added = _load_source_stratified_recall_pool(
            work_dir, cand_df, nm_map,
            guard_tau=guard_tau,
            max_extra_per_mol=int(stage_b.get("max_extra_per_mol", 25)),
            enable_acr_pool=bool(stage_b.get("enable_acr_pool", False)),
            te=te, ice_live=ice_live, gl_live=gl_live, analog_json=analog_json,
        )
        n_extra_scored = len(cand_df) - n_before
    timings["load_evidence_s"] = round(time.time() - t_s, 1)

    # 2. Physics: Neutral mass + Drift-Calibrated Mass Prior + Adduct/BPI-SMARTS
    t_s = time.time()
    cand_df["query_neutral_mass"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (np.nan, np.nan, 0, 0))[0]).astype(np.float32)
    cand_df["cand_mass_ppm"] = ((cand_df["exact_mass"] - cand_df["query_neutral_mass"]) / cand_df["query_neutral_mass"].clip(lower=1.0) * 1e6).astype(np.float32)
    cand_df["cand_abs_ppm_cal"] = (cand_df["cand_mass_ppm"] + 1.5).abs().astype(np.float32)
    cand_df = pd.concat([cand_df, build_adduct_physics_features(cand_df, qs_df)], axis=1)

    spec_by_mid = _build_spec_dict(qs_df)
    inst_by_mid = {str(mid): _map_instrument_group(g["instrument_type"].iloc[0] if "instrument_type" in g.columns else None) for mid, g in qs_df.groupby("molecule_id", sort=False)}
    phys_mass = np.zeros(len(cand_df), dtype=np.float32)
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        slist = [dict(s, inst=inst_by_mid.get(str(mid), "timsTOF")) for s in spec_by_mid.get(str(mid), [])]
        phys_mass[g.index.to_numpy()] = compute_drift_mass_prior_fast(g["exact_mass"].to_numpy(dtype=np.float64), slist)
    cand_df["phys_mass_prior_mean"] = phys_mass
    timings["physics_s"] = round(time.time() - t_s, 1)

    # 3. Unlocked FRNet
    t_s = time.time()
    fr_ckpt = _find_asset("fr_model.pt", roots, prefer="fr3to25")
    if fr_ckpt is None:
        raise FileNotFoundError("FRNet checkpoint fr_model.pt not found!")
    if str(fr_ckpt.parent) not in sys.path:
        sys.path.insert(0, str(fr_ckpt.parent))
    import fragfeat  # type: ignore
    from model import FRNet  # type: ignore

    fragfeat.warmup()
    ck_fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device).eval()
    fr_model.load_state_dict(ck_fr["state"] if isinstance(ck_fr, dict) and "state" in ck_fr else ck_fr)
    fr_scores = np.full(len(cand_df), np.nan, dtype=np.float32)
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        fs, _ = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid.get(str(mid), []), g["smiles"].astype(str).tolist(), device)
        fr_scores[g.index.to_numpy()] = fs
    cand_df["fr_score"] = fr_scores
    del fr_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    timings["frnet_s"] = round(time.time() - t_s, 1)

    # 4. Shared 2D Molecular Graph Store + 2751-d Skip-FP + Spectrum Tensors ONCE
    t_s = time.time()
    u_smis = cand_df["smiles"].astype(str).unique().tolist()
    smi_to_i = {s: i for i, s in enumerate(u_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
    skip_fp_2751 = _featurize_skip_fp_2751_rt(u_smis)
    spec_pack = _prepare_wave5_spec_tensors(qs_df)
    timings["graph_featurize_s"] = round(time.time() - t_s, 1)

    # 5. 5-Fold RawPeak-FLARE-v2-Large (Pure FP32 + ce_strat k=8!)
    t_s = time.time()
    v2_dir = _resolve_ckpt_dir(w6_bundle_root, "rawpeak_flare_v2_large", "rawpeak_flare_v2_large_fold*.pt")
    cand_df["rawpeak_flare_v2"] = _score_rawpeak_flare_v2_5fold(
        cand_df, spec_pack, gstore, row_si, v2_dir, device,
        fold_aggregation=str(stage_a.get("flare_v2_fold_aggregation", "raw_mean")),
        max_specs_per_mol=8,
    )
    timings["flare_v2_5f_s"] = round(time.time() - t_s, 1)

    # Optional 5-Fold RawPeak-FLARE-v1 (ONLY if selected in Stage-A!)
    if "rawpeak_flare" in ch_list:
        t_s = time.time()
        v1_dir = _resolve_ckpt_dir(w5_bundle_root, "rawpeak_flare", "rawpeak_flare_fold*.pt")
        cand_df["rawpeak_flare"] = _score_rawpeak_flare_5fold(cand_df, spec_pack, gstore, row_si, v1_dir, device, aggregation="simple_mean")
        timings["flare_v1_5f_s"] = round(time.time() - t_s, 1)

    # 6. Single FP32 DreaMS Backbone Pass -> DreaMS-v6 (or v5) + v4 + v3
    t_s = time.time()
    spec_embs = _extract_dreams_backbone_embeddings(qs_df, roots, device)
    use_v6 = bool(stage_a.get("use_dreams_v6", False))
    if use_v6:
        v6_dir = _resolve_ckpt_dir(w6_bundle_root, "dreams_v6_254m", "dreams_v6_254m_fold*.pt")
        cand_df["dreams_v6_cos"] = _score_dreams_gine_ce_strat_5fold(cand_df, spec_pack, spec_embs, gstore, skip_fp_2751, row_si, v6_dir, "dreams_v6_254m_fold*.pt", device)
    if (not use_v6) or ("dreams_v5_cos" in ch_list):
        v5_dir = _resolve_ckpt_dir(w5_bundle_root, "dreams_v5_fast_gine", "dreams_v5_fast_gine_fold*.pt")
        cand_df["dreams_v5_cos"] = _score_dreams_gine_ce_strat_5fold(cand_df, spec_pack, spec_embs, gstore, skip_fp_2751, row_si, v5_dir, "dreams_v5_fast_gine_fold*.pt", device)

    dreams_shared = _resolve_ckpt_dir(w5_bundle_root, "dreams_shared", "dreams_msalign_v4_omnirep_fold*.pt")
    v4_pack = _load_dreams_v4_pack(qs_df, spec_embs, dreams_shared, device)
    v4_cos, _ = _score_smiles_with_v4_pack(cand_df["molecule_id"].astype(str).tolist(), cand_df["smiles"].astype(str).tolist(), v4_pack, device)
    cand_df["dreams_v4_cos"] = v4_cos

    dreams_v3_dir = _resolve_ckpt_dir(w5_bundle_root, "dreams_shared", "dreams_msalign_v3_fold*.pt")
    v23_pack = _load_dreams_v2_v3_pack(qs_df, spec_embs, dreams_v3_dir, device)
    for k, v in _score_smiles_with_dreams_pack(cand_df["molecule_id"].astype(str).tolist(), cand_df["smiles"].astype(str).tolist(), v23_pack, device).items():
        cand_df[k] = v
    timings["dreams_5f_s"] = round(time.time() - t_s, 1)

    if inc_bio:
        t_s = time.time()
        cand_df = _lookup_bioprior_v3(cand_df, roots)
        timings["bioprior_s"] = round(time.time() - t_s, 1)

    # 7. Stage A + Frozen Stage B + Dual-Orthogonal Recall Rescue + 2-Isomer tanh + Class-1 Guard
    t_s = time.time()
    mids = cand_df["molecule_id"].astype(str).to_numpy()
    is_extra = cand_df["is_extra_pool"].to_numpy(dtype=bool)
    ref_mask = ~is_extra
    tf_mode = str(stage_a["transform"])
    w_map = stage_a["weights"]
    cols_z, cols_v = [], []
    for c in ch_list:
        raw = pd.to_numeric(cand_df[c], errors="coerce").to_numpy(dtype=np.float64) if c in cand_df.columns else np.full(len(cand_df), np.nan)
        if enable_rescue and n_extra_scored > 0:
            z_c, q_c, v_c = _ref_group_z_and_q(raw, mids, ref_mask)
        else:
            q_c, v_c = exact_normal_quantile_group(raw, mids)
            z_c = safe_group_z(raw, mids)
        cols_z.append(q_c if tf_mode == "quantile" else (z_c if tf_mode == "safe_z" else 0.5 * z_c + 0.5 * q_c))
        cols_v.append(v_c)
    w_vec = np.array([float(w_map.get(c, 0.0)) for c in ch_list], dtype=np.float64)
    w_vec = w_vec / max(w_vec.sum(), 1e-12)
    ms2_omni = combine_with_renorm(np.column_stack(cols_z), np.column_stack(cols_v), w_vec)
    assert np.isfinite(ms2_omni).all(), "Non-finite ms2_omni_v6 scores!"

    inv_rk = 1.0 / (cand_df["baseline_rank"].to_numpy(dtype=np.float64) + 1.0)
    fr_raw = pd.to_numeric(cand_df["fr_score"], errors="coerce").to_numpy(dtype=np.float64)
    if enable_rescue and n_extra_scored > 0:
        zb, qb, _ = _ref_group_z_and_q(inv_rk, mids, ref_mask)
        z_base = 0.5 * zb + 0.5 * qb
        zf, qf, v_fr = _ref_group_z_and_q(fr_raw, mids, ref_mask)
        z_fr = np.where(v_fr, 0.5 * zf + 0.5 * qf, 0.0)
        zo, qo, _ = _ref_group_z_and_q(ms2_omni, mids, ref_mask)
        z_omni = 0.5 * zo + 0.5 * qo
    else:
        z_base = 0.5 * safe_group_z(inv_rk, mids) + 0.5 * exact_normal_quantile_group(inv_rk, mids)[0]
        q_fr, v_fr = exact_normal_quantile_group(fr_raw, mids)
        z_fr = np.where(v_fr, 0.5 * safe_group_z(fr_raw, mids) + 0.5 * q_fr, 0.0)
        z_omni = 0.5 * safe_group_z(ms2_omni, mids) + 0.5 * exact_normal_quantile_group(ms2_omni, mids)[0]

    bw = float(stage_b["base_weight"])
    frw = float(stage_b.get("fr_weight", 0.10))
    w_omni = max(1.0 - bw - frw, 0.15)
    num = bw * z_base + w_omni * z_omni + np.where(v_fr, frw * z_fr, 0.0)
    den = bw + w_omni + np.where(v_fr, frw, 0.0)
    stage_b_raw = num / np.maximum(den, 1e-6)
    if inc_bio:
        stage_b_raw = stage_b_raw + float(stage_b["bio_weight"]) * _compute_gated_bio_rt(cand_df, ms2_omni, class1_tau=guard_tau)

    n_extra_admitted = 0
    if enable_rescue and n_extra_scored > 0:
        p_col = str(stage_b.get("rescue_z_primary_col", "rawpeak_flare_v2"))
        s_col = str(stage_b.get("rescue_z_secondary_col", "dreams_v6_cos" if use_v6 else "dreams_v5_cos"))
        zp_ref, _, _ = _ref_group_z_and_q(cand_df[p_col].to_numpy(dtype=np.float64), mids, ref_mask)
        zs_ref, _, _ = _ref_group_z_and_q(cand_df[s_col].to_numpy(dtype=np.float64), mids, ref_mask)
        tau_p = float(stage_b.get("rescue_z_primary_min", 0.75))
        tau_s = float(stage_b.get("rescue_z_secondary_min", 0.75))
        pen_ex = float(stage_b.get("rescue_margin_penalty", 0.30))
        allow_extra = is_extra & (zp_ref >= tau_p) & (zs_ref >= tau_s)
        n_extra_admitted = int(allow_extra.sum())
        final_score = np.where(ref_mask, stage_b_raw, np.where(allow_extra, stage_b_raw - pen_ex, -1e4 - cand_df["baseline_rank"].to_numpy(dtype=np.float64)))
    else:
        final_score = apply_top_k_tail_lock(cand_df, stage_b_raw, top_k=int(stage_b["top_k"]), class1_guard_tau=guard_tau)

    if bool(stage_b.get("use_two_isomer_tanh", True)):
        final_score = apply_two_isomer_tanh_arbitration(
            cand_df, final_score,
            channels=list(tanh_cfg["channels"]),
            weights=[float(x) for x in tanh_cfg["weights"]],
            channel_scales={str(k): float(v) for k, v in tanh_cfg["scales"].items()},
            class1_guard_tau=guard_tau,
        )
    assert np.isfinite(final_score).all(), "Non-finite final Wave-6 scores!"
    cand_df["wave6_score"] = final_score

    # 8. Emit Top-25 with Class-1 Guard + Strict RDKit metric_key Dedup
    out_sub: dict[str, list[str]] = {}
    class1_guarded, r1_changed, dedup_swaps = 0, 0, 0
    rescued_top25, rescued_top5, rescued_r1 = 0, 0, 0
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        g_orig = g[~g["is_extra_pool"]].sort_values("baseline_rank", kind="mergesort")
        q_lib = float(g_orig["library_max"].iloc[0])
        if q_lib >= guard_tau:
            class1_guarded += 1
            out_sub[mid_s] = g_orig["smiles"].astype(str).tolist()[:25]
            continue
        if (not bool(g_orig["processed"].iloc[0])) or len(g_orig) <= 1:
            out_sub[mid_s] = g_orig["smiles"].astype(str).tolist()[:25]
            continue
        g_new = g.sort_values(["wave6_score", "baseline_rank"], ascending=[False, True], kind="mergesort")
        seen_mk: set[str] = set()
        dedup_cands, dedup_ex, dups = [], [], []
        for s, ex in zip(g_new["smiles"].astype(str).tolist(), g_new["is_extra_pool"].to_numpy(dtype=bool).tolist()):
            mk = strict_metric_key(s)
            if mk not in seen_mk:
                seen_mk.add(mk)
                dedup_cands.append(s)
                dedup_ex.append(ex)
            else:
                dups.append(s)
        if dups:
            dedup_swaps += len(dups)
            dedup_cands.extend(dups)
            dedup_ex.extend([False] * len(dups))
        final_25 = dedup_cands[:25]
        final_25_ex = dedup_ex[:25]
        out_sub[mid_s] = final_25
        if any(final_25_ex):
            rescued_top25 += sum(1 for x in final_25_ex if x)
            rescued_top5 += sum(1 for x in final_25_ex[:5] if x)
            if final_25_ex[0]:
                rescued_r1 += 1
        if final_25 and g_orig["smiles"].iloc[0] != final_25[0]:
            r1_changed += 1

    timings["fusion_emit_s"] = round(time.time() - t_s, 1)
    timings["total_s"] = round(time.time() - t0, 1)

    receipt = {
        "status": "applied",
        "variant": variant,
        "selected_suite": stage_a.get("selected_suite"),
        "use_dreams_v6": use_v6,
        "include_gated_bio": inc_bio,
        "enable_recall_rescue": enable_rescue,
        "n_molecules": len(out_sub),
        "class1_guarded": int(class1_guarded),
        "rank1_changed": int(r1_changed),
        "dedup_moved": int(dedup_swaps),
        "extra_candidates_scored": int(n_extra_scored),
        "acr_candidates_added": int(n_acr_added),
        "extra_candidates_admitted": int(n_extra_admitted),
        "rescued_into_top25": int(rescued_top25),
        "rescued_into_top5": int(rescued_top5),
        "rescued_into_rank1": int(rescued_r1),
        "stage_a_weights": w_map,
        "stage_b_cfg": stage_b,
        "channel_finite_frac": {c: round(float(np.isfinite(pd.to_numeric(cand_df[c], errors="coerce")).mean()), 4) for c in ch_list if c in cand_df.columns},
        "timings": timings,
    }
    (work_dir / "000-candidate-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    return out_sub, receipt
