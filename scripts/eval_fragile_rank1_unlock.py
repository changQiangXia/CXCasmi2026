#!/usr/bin/env python3
"""Controlled 3-Family Unanimous Fragile Rank-1 Unlock Audit across ALL 3 anchors:
  1. `HardIso-timsTOF-500-v2` (N=500) over strict OOF `base_oof_dreams34` (`0.67446`)
  2. `HardIso-timsTOF-500-v2` (N=500) over strong `FRNet` proxy (`0.75022`)
  3. `Cohort B` (N=120) over real `baseline-0517` (`0.91630`) with real `library_max >= 0.825` guard.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from scripts.build_hardiso_timstof500 import _prepare_spec_pack_from_store
from scripts.eval_wave7_hardiso120_v3_oof import _score_ens_cohort_b, _score_oof_hardiso
from src.mol_graph_cache import build_packed_graph_store
from src.rawpeak_flare_arch import RawPeakFLARENet
from src.wave5_debiased_fusion import paired_bootstrap_delta
from src.wave5_runtime import _prepare_wave5_spec_tensors
from src.wave6_runtime import _choose_mol_specs
from src.wave7_safe_residual import _robust_z_window, reorder_molecule_safe_residual

HARDISO_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"
V1_DIR = ROOT / "models" / "rawpeak_flare"
V2_DIR = ROOT / "models" / "rawpeak_flare_v2_large"
PANEL_TEST = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "sanpier-catalogue-experiment-saner"
    / "catalogue_replay_checkpoint"
    / "panel"
    / "test.parquet"
)


@torch.inference_mode()
def _score_v1_ens_cb(cb_df: pd.DataFrame, cb_pack: dict, cb_gstore: dict, row_si: np.ndarray, sel_idx: np.ndarray, pr: np.ndarray, psp: np.ndarray, pc: np.ndarray, device: torch.device) -> np.ndarray:
    ckpts = [V1_DIR / f"rawpeak_flare_fold{f}.pt" for f in range(5)]
    ens = np.zeros(len(cb_df), dtype=np.float64)
    n_u = len(cb_gstore["node_ptr"]) - 1
    P_HMZ = torch.as_tensor(cb_pack["high_mz"][sel_idx], dtype=torch.float32)
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = RawPeakFLARENet(d_model=int(ck.get("d_model", 192)), n_heads=4, peak_layers=2, cross_layers=2, gine_layers=4, dropout=0.0).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        ct_l, cp_l = [], []
        for i in range(0, n_u, 512):
            from src.mol_graph_cache import collate_packed_graphs
            gb = collate_packed_graphs(cb_gstore, np.arange(i, min(i + 512, n_u), dtype=np.int64), device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu()); cp_l.append(cpad.cpu())
        C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)
        pt_l, pp_l = [], []
        for i in range(0, len(sel_idx), 128):
            si = sel_idx[i : i + 128]
            pt, pp, _ = model.encode_peaks(
                torch.as_tensor(cb_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(cb_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(cb_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(cb_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(cb_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(cb_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(cb_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(cb_pack["inst"][si], dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu()); pp_l.append(pp.cpu())
        P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)
        sc_sum = np.zeros(len(cb_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cb_df), dtype=np.float64)
        for i in range(0, len(pr), 1024):
            sc = model.score_pairs(P_TOK[psp[i:i+1024]].to(device), P_PAD[psp[i:i+1024]].to(device), P_HMZ[psp[i:i+1024]].to(device), C_TOK[pc[i:i+1024]].to(device), C_PAD[pc[i:i+1024]].to(device))
            np.add.at(sc_sum, pr[i:i+1024], sc.cpu().numpy())
            np.add.at(sc_cnt, pr[i:i+1024], 1.0)
        ens += (sc_sum / np.maximum(sc_cnt, 1.0)) / float(len(ckpts))
        del model, P_TOK, P_PAD, C_TOK, C_PAD
        torch.cuda.empty_cache()
    return ens.astype(np.float32)


def _apply_fragile_r1_unlock(
    cands: list[str],
    fl1: np.ndarray,
    fl2: np.ndarray,
    dv4: np.ndarray,
    base_scores: np.ndarray,
    lib_max: float,
    processed: bool,
    is_neg_only: bool,
    tau_m: float,
    tau_z: float,
) -> tuple[list[str], str]:
    p_s12, _ = reorder_molecule_safe_residual(
        cands, fl1, fl2, base_scores=base_scores, library_max=lib_max, processed=processed, mode="s12_s2base_flare"
    )
    if (not processed) or lib_max >= 0.825 or len(cands) < 3:
        return p_s12, "none"

    idx_map = {s: i for i, s in enumerate(cands)}
    ord_s12 = [idx_map[s] for s in p_s12]
    b_ord = np.asarray(base_scores, dtype=np.float64)[ord_s12]
    b_top = b_ord[: min(10, len(b_ord))]
    b_med = float(np.median(b_top))
    b_mad = float(np.median(np.abs(b_top - b_med)))
    b_iqr = float(np.percentile(b_top, 75) - np.percentile(b_top, 25))
    b_scale = max(1.4826 * b_mad, 1.349 * b_iqr, 1e-6)
    base_gap = float((b_ord[0] - b_ord[1]) / b_scale)
    if base_gap > tau_m:
        return p_s12, "none"

    top_n = min(10, len(ord_s12))
    sl = ord_s12[:top_n]
    z1, av1 = _robust_z_window(np.asarray(fl1, dtype=np.float64)[sl])
    z2, av2 = _robust_z_window(np.asarray(fl2, dtype=np.float64)[sl])
    z4, av4 = _robust_z_window(np.asarray(dv4, dtype=np.float64)[sl])
    if not (av1[0] and av2[0]):
        return p_s12, "none"

    best_pos = -1
    best_sc = -1e9
    for pos in range(1, min(5, top_n)):  # Ranks 2..5
        if not (av1[pos] and av2[pos]):
            continue
        d1 = float(z1[pos] - z1[0])
        d2 = float(z2[pos] - z2[0])
        if is_neg_only or not (av4[0] and av4[pos]):
            if min(d1, d2) >= (tau_z + 0.25):
                sc = 0.5 * (d1 + d2)
                if sc > best_sc:
                    best_sc = sc
                    best_pos = pos
        else:
            d4 = float(z4[pos] - z4[0])
            if min(d1, d2, d4) >= tau_z:
                sc = (d1 + d2 + d4) / 3.0
                if sc > best_sc:
                    best_sc = sc
                    best_pos = pos

    if best_pos < 1:
        return p_s12, "none"

    out = list(p_s12)
    challenger = out[best_pos]
    out[best_pos] = out[0]
    out[0] = challenger
    return out, challenger


def _audit_anchor(df: pd.DataFrame, order_col: str, score_col: str, name: str, tau_grid: list[tuple[float, float]]) -> dict:
    base_rr, s12_rr = [], []
    mol_groups = []
    for mid, g in df.groupby("molecule_id", sort=False):
        gs = g.sort_values(order_col, ascending=(order_col == "baseline_rank"), kind="mergesort")
        cands = gs["smiles"].astype(str).tolist()
        ymap = dict(zip(gs["smiles"].astype(str), gs["label"].to_numpy(dtype=np.int64)))
        lib_max = float(gs["library_max"].max()) if "library_max" in gs.columns else 0.0
        proc = bool(gs["processed"].any()) if "processed" in gs.columns else True
        if "polarity_stratum" in gs.columns:
            is_neg = str(gs["polarity_stratum"].iloc[0]) == "neg_only"
        else:
            is_neg = bool((not bool(gs["has_pos"].any())) and bool(gs["has_neg"].any()))
        b_sc = gs[score_col].to_numpy(dtype=np.float64)
        fl1 = gs["fl1"].to_numpy(dtype=np.float64)
        fl2 = gs["fl2"].to_numpy(dtype=np.float64)
        dv4 = gs["dv4"].to_numpy(dtype=np.float64)

        brk = next((i + 1 for i, s in enumerate(cands) if ymap[s] == 1), 999)
        base_rr.append(1.0 / brk if brk <= 25 else 0.0)
        p12, _ = reorder_molecule_safe_residual(cands, fl1, fl2, base_scores=b_sc, library_max=lib_max, processed=proc, mode="s12_s2base_flare")
        rk12 = next((i + 1 for i, s in enumerate(p12) if ymap[s] == 1), 999)
        s12_rr.append(1.0 / rk12 if rk12 <= 25 else 0.0)
        mol_groups.append((cands, ymap, b_sc, fl1, fl2, dv4, lib_max, proc, is_neg, p12))

    b_a = np.asarray(base_rr)
    s12_a = np.asarray(s12_rr)
    grid_res = {}
    for tm, tz in tau_grid:
        u_rr = []
        good = bad = neutral = 0
        for cands, ymap, b_sc, fl1, fl2, dv4, lib_max, proc, is_neg, p12 in mol_groups:
            pu, chal = _apply_fragile_r1_unlock(cands, fl1, fl2, dv4, b_sc, lib_max, proc, is_neg, tm, tz)
            if chal != "none":
                old_true = ymap[p12[0]] == 1
                new_true = ymap[pu[0]] == 1
                if new_true and not old_true:
                    good += 1
                elif old_true and not new_true:
                    bad += 1
                else:
                    neutral += 1
            rku = next((i + 1 for i, s in enumerate(pu) if ymap[s] == 1), 999)
            u_rr.append(1.0 / rku if rku <= 25 else 0.0)
        u_a = np.asarray(u_rr)
        flips = good + bad + neutral
        prec = round(good / max(good + bad, 1), 4) if (good + bad) > 0 else None
        grid_res[f"tm{tm:.2f}_tz{tz:.2f}"] = {
            "mrr25": round(float(u_a.mean()), 5),
            "boot_vs_s12": paired_bootstrap_delta(u_a, s12_a),
            "flips": flips,
            "good": good,
            "bad": bad,
            "neutral": neutral,
            "precision_gb": prec,
        }
    return {
        "anchor": name,
        "base_mrr25": round(float(b_a.mean()), 5),
        "s12_keep1_mrr25": round(float(s12_a.mean()), 5),
        "grid": grid_res,
    }


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. HardIso-timsTOF-500-v2 (reuse fl2_120 from Step 2 marason_arm_u_oof.parquet if present!)
    cand_df = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500.parquet")
    oof_p = HARDISO_DIR / "marason_arm_u_oof.parquet"
    if oof_p.is_file():
        m_df = pd.read_parquet(oof_p)
        cand_df["fl2"] = m_df["fl2_120"].to_numpy(dtype=np.float32)
    else:
        spec_df = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500_spec_idx.parquet")
        meta = pd.read_parquet(ROOT / "data" / "wave5_165m" / "meta.parquet")
        spec_pack, _ = _prepare_spec_pack_from_store(spec_df, meta)
        u_smis = cand_df["smiles"].astype(str).unique().tolist()
        smi2i = {s: i for i, s in enumerate(u_smis)}
        row_si = cand_df["smiles"].astype(str).map(smi2i).to_numpy(dtype=np.int64)
        gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
        mids_u = cand_df["molecule_id"].astype(str).unique().tolist()
        mid2qi = {m: i for i, m in enumerate(mids_u)}
        row_qi = cand_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)
        sel_specs, mol_slices = [], []
        for m in mids_u:
            st = len(sel_specs); ch = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, 8)
            sel_specs.extend(ch.tolist()); mol_slices.append((st, len(sel_specs)))
        v2_ckpts = [V2_DIR / f"rawpeak_flare_v2_large_fold{f}.pt" for f in range(5)]
        cand_df["fl2"] = _score_oof_hardiso(v2_ckpts, cand_df, spec_pack, gstore, row_si, np.asarray(sel_specs, dtype=np.int64), mol_slices, row_qi, 120, device)

    cand_df["fl1"] = cand_df["rawpeak_flare"].to_numpy(dtype=np.float32)
    cand_df["dv4"] = cand_df["dreams_v4_cos"].to_numpy(dtype=np.float32)

    # 2. Cohort B (N=120) with real baseline-0517 + FLARE-v1 + FLARE-v2(120p) + DreaMS-v4
    cb_df = pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v4.parquet")
    qs_df = pd.read_parquet(PANEL_TEST)
    qs_df = qs_df[qs_df["molecule_id"].astype(str).isin(set(cb_df["molecule_id"].astype(str)))].reset_index(drop=True)
    cb_u = cb_df["smiles"].astype(str).unique().tolist()
    cb_s2i = {s: i for i, s in enumerate(cb_u)}
    cb_rsi = cb_df["smiles"].astype(str).map(cb_s2i).to_numpy(dtype=np.int64)
    cb_gs = build_packed_graph_store(cb_u, num_workers=4, chunk_size=512)
    cb_pk = _prepare_wave5_spec_tensors(qs_df)
    cb_mu = cb_df["molecule_id"].astype(str).unique().tolist()
    cb_m2q = {m: i for i, m in enumerate(cb_mu)}
    cb_rqi = cb_df["molecule_id"].astype(str).map(cb_m2q).to_numpy(dtype=np.int64)
    cb_sel, cb_sl = [], []
    for m in cb_mu:
        st = len(cb_sel); ch = _choose_mol_specs(cb_pk["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64)), cb_pk, 8)
        cb_sel.extend(ch.tolist()); cb_sl.append((st, len(cb_sel)))
    cb_sidx = np.asarray(cb_sel, dtype=np.int64)
    pr, psp, pc = [], [], []
    for ri, (qi, si) in enumerate(zip(cb_rqi.tolist(), cb_rsi.tolist())):
        s0, s1 = cb_sl[qi]
        for sp_p in range(s0, s1):
            pr.append(ri); psp.append(sp_p); pc.append(si)
    pra, pspa, pca = np.asarray(pr, dtype=np.int64), np.asarray(psp, dtype=np.int64), np.asarray(pc, dtype=np.int64)

    v2_ckpts = [V2_DIR / f"rawpeak_flare_v2_large_fold{f}.pt" for f in range(5)]
    cb_df["fl1"] = _score_v1_ens_cb(cb_df, cb_pk, cb_gs, cb_rsi, cb_sidx, pra, pspa, pca, device)
    cb_df["fl2"] = _score_ens_cohort_b(v2_ckpts, cb_df, cb_pk, cb_gs, cb_rsi, cb_sidx, pra, pspa, pca, 120, device)
    cb_df["dv4"] = cb_df["dreams_v4_cos"].to_numpy(dtype=np.float32)

    tau_grid = [
        (0.20, 0.50), (0.20, 0.75), (0.20, 1.00),
        (0.35, 0.50), (0.35, 0.75), (0.35, 1.00),
        (0.50, 0.50), (0.50, 0.75), (0.50, 1.00),
    ]
    res = {
        "hardiso_dreams34": _audit_anchor(cand_df, "base_oof_dreams34", "base_oof_dreams34", "HardIso_OOF_DreaMS34", tau_grid),
        "hardiso_frnet": _audit_anchor(cand_df, "fr_score", "fr_score", "HardIso_FRNet", tau_grid),
        "cohort_b_baseline0517": _audit_anchor(cb_df, "baseline_rank", "base_score", "CohortB_Real_0517", tau_grid),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (HARDISO_DIR / "fragile_rank1_unlock_audit.json").write_text(json.dumps(res, indent=2), encoding="utf8")
    print("[Fragile Rank-1 Unlock COMPLETE]\n" + json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
