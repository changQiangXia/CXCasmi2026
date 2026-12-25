#!/usr/bin/env python3
"""Evaluate S14 Polarity-Aware 3-Family Safe Residual (Rule A vs Rule B) on `HardIso-timsTOF-500-v2` (N=500)."""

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
from scripts.eval_wave7_hardiso120_v3_oof import _score_oof_hardiso
from src.mol_graph_cache import build_packed_graph_store
from src.wave5_debiased_fusion import compute_weighted_mrr, paired_bootstrap_delta, safe_group_z
from src.wave6_runtime import _choose_mol_specs
from src.wave7_safe_residual import _bounded_base_window, _robust_z_window, reorder_molecule_safe_residual

HARDISO_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"
V2_DIR = ROOT / "models" / "rawpeak_flare_v2_large"


def _reorder_s14_candidate(
    cands: list[str],
    fl1: np.ndarray,
    fl2: np.ndarray,
    dv4: np.ndarray,
    base_scores: np.ndarray,
    is_neg_only: bool,
    rule: str,
) -> list[str]:
    n = len(cands)
    if n <= 2:
        return list(cands)
    a_end = min(10, n)
    idx_a = np.arange(1, a_end, dtype=np.int64)
    p0_a = np.arange(2, a_end + 1, dtype=np.int64)
    z1, av1 = _robust_z_window(np.asarray(fl1, dtype=np.float64)[idx_a])
    z2, av2 = _robust_z_window(np.asarray(fl2, dtype=np.float64)[idx_a])
    z4, av4 = _robust_z_window(np.asarray(dv4, dtype=np.float64)[idx_a])
    av12 = av1 & av2
    if int(av12.sum()) < 2:
        return list(cands)

    a12 = np.where(av12 & ((z1 * z2) > 0.0), np.maximum(0.0, 1.0 - np.abs(z1 - z2) / 3.0), 0.0)
    if is_neg_only:
        a_wt = a12
        c_vec = 0.40 * z1 + 0.60 * z2
    else:
        use4 = bool(np.all(av4))
        if rule == "B" and use4:
            a14 = np.where((z1 * z4) > 0.0, np.maximum(0.0, 1.0 - np.abs(z1 - z4) / 3.0), 0.0)
            a24 = np.where((z2 * z4) > 0.0, np.maximum(0.0, 1.0 - np.abs(z2 - z4) / 3.0), 0.0)
            a_wt = (a12 + a14 + a24) / 3.0
        else:
            a_wt = a12
        c_vec = (0.35 * z1 + 0.35 * z2 + 0.30 * z4) if use4 else (0.50 * z1 + 0.50 * z2)

    sum_a = float(np.sum(a_wt))
    if sum_a <= 1e-9:
        return list(cands)
    mu = float(np.sum(a_wt * c_vec) / sum_a)
    d_vec = np.where(a_wt > 0.0, a_wt * (c_vec - mu), 0.0)
    d_max = max(1.0, float(np.max(np.abs(d_vec))))
    h_vec = d_vec / d_max
    b_vec = _bounded_base_window(np.asarray(base_scores, dtype=np.float64)[idx_a], p0_a)

    chosen_order_a = list(range(len(idx_a)))
    for alpha in (0.15, 0.075, 0.0375, 0.0):
        if alpha == 0.0:
            chosen_order_a = list(range(len(idx_a)))
            break
        t_vec = (1.0 - alpha) * b_vec + alpha * h_vec
        order_a = sorted(range(len(idx_a)), key=lambda i: (-float(t_vec[i]), int(p0_a[i])))
        disp = max(abs((new_pos + 2) - int(p0_a[old_i])) for new_pos, old_i in enumerate(order_a))
        if disp <= 2:
            chosen_order_a = order_a
            break
    cand_a = [cands[i] for i in idx_a.tolist()]
    return [cands[0]] + [cand_a[i] for i in chosen_order_a] + cands[a_end:]


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cand_df = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500.parquet")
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
        st = len(sel_specs)
        ch = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, 8)
        sel_specs.extend(ch.tolist())
        mol_slices.append((st, len(sel_specs)))
    sel_idx = np.asarray(sel_specs, dtype=np.int64)

    v2_ckpts = [V2_DIR / f"rawpeak_flare_v2_large_fold{f}.pt" for f in range(5)]
    fl2_120 = _score_oof_hardiso(v2_ckpts, cand_df, spec_pack, gstore, row_si, sel_idx, mol_slices, row_qi, 120, device)
    cand_df["fl2_120"] = fl2_120

    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    labels_arr = cand_df["label"].to_numpy(dtype=np.int64)
    neg_mask = (cand_df["polarity_stratum"] == "neg_only").to_numpy()
    hi_mask = (cand_df["max_peaks"] >= 150).to_numpy()

    z1 = safe_group_z(cand_df["rawpeak_flare"].to_numpy(dtype=np.float64), mids_arr)
    z2 = safe_group_z(fl2_120.astype(np.float64), mids_arr)
    z4 = safe_group_z(cand_df["dreams_v4_cos"].to_numpy(dtype=np.float64), mids_arr)

    sc_2m = 0.50 * z1 + 0.50 * z2
    sc_3m_pol = np.where(neg_mask, 0.40 * z1 + 0.60 * z2, 0.35 * z1 + 0.35 * z2 + 0.30 * z4)

    def _srep(vals: np.ndarray):
        ma, _ = compute_weighted_mrr(mids_arr, labels_arr, vals)
        mh, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], vals[hi_mask])
        mn, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], vals[neg_mask])
        return {"mrr25": round(float(ma), 5), "high_peak_mrr25": round(float(mh), 5), "neg_only_mrr25": round(float(mn), 5)}

    base_rr, s12_rr, rA_rr, rB_rr = [], [], [], []
    for _, g in cand_df.groupby("molecule_id", sort=False):
        gs = g.sort_values("dreams_v3_cos", ascending=False, kind="mergesort")
        cands = gs["smiles"].astype(str).tolist()
        ymap = dict(zip(gs["smiles"].astype(str), gs["label"].to_numpy(dtype=np.int64)))
        is_neg = str(gs["polarity_stratum"].iloc[0]) == "neg_only"
        brk = next((i + 1 for i, s in enumerate(cands) if ymap[s] == 1), 999)
        base_rr.append(1.0 / brk if brk <= 25 else 0.0)

        p12, _ = reorder_molecule_safe_residual(
            cands, gs["rawpeak_flare"].to_numpy(), gs["fl2_120"].to_numpy(), base_scores=gs["dreams_v3_cos"].to_numpy(), library_max=0.0, processed=True, mode="s12_s2base_flare"
        )
        pA = _reorder_s14_candidate(cands, gs["rawpeak_flare"].to_numpy(), gs["fl2_120"].to_numpy(), gs["dreams_v4_cos"].to_numpy(), gs["dreams_v3_cos"].to_numpy(), is_neg, "A")
        pB = _reorder_s14_candidate(cands, gs["rawpeak_flare"].to_numpy(), gs["fl2_120"].to_numpy(), gs["dreams_v4_cos"].to_numpy(), gs["dreams_v3_cos"].to_numpy(), is_neg, "B")
        for lst, arr in ((p12, s12_rr), (pA, rA_rr), (pB, rB_rr)):
            rk = next((i + 1 for i, s in enumerate(lst) if ymap[s] == 1), 999)
            arr.append(1.0 / rk if rk <= 25 else 0.0)

    b_a, s12_a, a_a, b_res = np.asarray(base_rr), np.asarray(s12_rr), np.asarray(rA_rr), np.asarray(rB_rr)
    out = {
        "standalone_2model_fl1_fl2_120": _srep(sc_2m),
        "standalone_polarity_aware_3fam": _srep(sc_3m_pol),
        "replay_over_dreams3": {
            "base_mrr25": round(float(b_a.mean()), 5),
            "s12_2fam_mrr25": round(float(s12_a.mean()), 5),
            "s12_boot": paired_bootstrap_delta(s12_a, b_a),
            "ruleA_mrr25": round(float(a_a.mean()), 5),
            "ruleA_boot_vs_base": paired_bootstrap_delta(a_a, b_a),
            "ruleA_boot_vs_s12": paired_bootstrap_delta(a_a, s12_a),
            "ruleB_mrr25": round(float(b_res.mean()), 5),
            "ruleB_boot_vs_base": paired_bootstrap_delta(b_res, b_a),
            "ruleB_boot_vs_s12": paired_bootstrap_delta(b_res, s12_a),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = HARDISO_DIR / "eval_s14_3fam_design.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
