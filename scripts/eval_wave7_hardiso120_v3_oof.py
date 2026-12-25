#!/usr/bin/env python3
"""Full 5-fold OOF bootstrap audit of `FLARE-v2-HardIso120-v3` on `HardIso-timsTOF-500-v2` (N=500) & `Cohort B`."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from scripts.build_hardiso_timstof500 import _prepare_spec_pack_from_store
from src.clean_eval import evaluate_rankings
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from src.wave5_debiased_fusion import compute_weighted_mrr, paired_bootstrap_delta, safe_group_z
from src.wave5_runtime import _prepare_wave5_spec_tensors
from src.wave6_runtime import _choose_mol_specs
from src.wave7_safe_residual import reorder_molecule_safe_residual

HARDISO_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"
V2_DIR = ROOT / "models" / "rawpeak_flare_v2_large"
V3_DIR = ROOT / "models" / "rawpeak_flare_v2_hardiso120_v3_frozen_cross"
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
def _score_oof_hardiso(
    ckpt_paths: list[Path],
    cand_df: pd.DataFrame,
    spec_pack: dict,
    gstore: dict,
    row_si: np.ndarray,
    sel_idx: np.ndarray,
    mol_slices: list[tuple[int, int]],
    row_qi: np.ndarray,
    max_peaks_enc: int,
    device: torch.device,
) -> np.ndarray:
    row_folds = cand_df["fold"].to_numpy(dtype=np.int64)
    oof = np.zeros(len(cand_df), dtype=np.float32)
    n_u = len(gstore["node_ptr"]) - 1
    P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

    for f, cp in enumerate(ckpt_paths):
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = RawPeakFLAREV2Net(
            d_model=int(ck.get("d_model", 256)),
            n_heads=8,
            peak_layers=3,
            cross_layers=3,
            gine_layers=5,
            max_peaks_enc=int(ck.get("max_peaks_enc", max_peaks_enc)) if max_peaks_enc is None else max_peaks_enc,
            dropout=0.12,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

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
        P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)

        ct_l, cp_l = [], []
        for i in range(0, n_u, 512):
            gb = collate_packed_graphs(gstore, np.arange(i, min(i + 512, n_u), dtype=np.int64), device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu())
            cp_l.append(cpad.cpu())
        C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)

        rows = np.flatnonzero(row_folds == f)
        pr_l, psp_l, pc_l = [], [], []
        for r_i in rows.tolist():
            s0, s1 = mol_slices[row_qi[r_i]]
            for sp_p in range(s0, s1):
                pr_l.append(r_i); psp_l.append(sp_p); pc_l.append(row_si[r_i])
        p_row = np.asarray(pr_l, dtype=np.int64)
        p_sp = np.asarray(psp_l, dtype=np.int64)
        p_c = np.asarray(pc_l, dtype=np.int64)

        sc_sum = np.zeros(len(cand_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
        for i in range(0, len(p_row), 512):
            sc = model.score_pairs(
                P_TOK[p_sp[i : i + 512]].to(device),
                P_PAD[p_sp[i : i + 512]].to(device),
                P_HMZ[p_sp[i : i + 512]].to(device),
                C_TOK[p_c[i : i + 512]].to(device),
                C_PAD[p_c[i : i + 512]].to(device),
            )
            np.add.at(sc_sum, p_row[i : i + 512], sc.cpu().numpy().astype(np.float64))
            np.add.at(sc_cnt, p_row[i : i + 512], 1.0)
        oof[rows] = (sc_sum[rows] / np.maximum(sc_cnt[rows], 1.0)).astype(np.float32)
        del model, P_TOK, P_PAD, C_TOK, C_PAD
        torch.cuda.empty_cache()
    return oof


@torch.inference_mode()
def _score_ens_cohort_b(
    ckpt_paths: list[Path],
    cb_df: pd.DataFrame,
    spec_pack: dict,
    gstore: dict,
    row_si: np.ndarray,
    sel_idx: np.ndarray,
    pair_r_arr: np.ndarray,
    pair_sp_arr: np.ndarray,
    pair_c_arr: np.ndarray,
    max_peaks_enc: int,
    device: torch.device,
) -> np.ndarray:
    ens = np.zeros(len(cb_df), dtype=np.float64)
    n_u = len(gstore["node_ptr"]) - 1
    P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)
    for cp in ckpt_paths:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = RawPeakFLAREV2Net(
            d_model=int(ck.get("d_model", 256)),
            n_heads=8,
            peak_layers=3,
            cross_layers=3,
            gine_layers=5,
            max_peaks_enc=max_peaks_enc,
            dropout=0.12,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        ct_l, cp_l = [], []
        for i in range(0, n_u, 512):
            gb = collate_packed_graphs(gstore, np.arange(i, min(i + 512, n_u), dtype=np.int64), device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu()); cp_l.append(cpad.cpu())
        C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)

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
            pt_l.append(pt.cpu()); pp_l.append(pp.cpu())
        P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)

        sc_sum = np.zeros(len(cb_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cb_df), dtype=np.float64)
        for i in range(0, len(pair_r_arr), 1024):
            sp_b, c_b = pair_sp_arr[i : i + 1024], pair_c_arr[i : i + 1024]
            sc = model.score_pairs(P_TOK[sp_b].to(device), P_PAD[sp_b].to(device), P_HMZ[sp_b].to(device), C_TOK[c_b].to(device), C_PAD[c_b].to(device))
            np.add.at(sc_sum, pair_r_arr[i : i + 1024], sc.cpu().numpy())
            np.add.at(sc_cnt, pair_r_arr[i : i + 1024], 1.0)
        ens += (sc_sum / np.maximum(sc_cnt, 1.0)) / float(len(ckpt_paths))
        del model, P_TOK, P_PAD, C_TOK, C_PAD
        torch.cuda.empty_cache()
    return ens.astype(np.float32)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    v2_ckpts = [V2_DIR / f"rawpeak_flare_v2_large_fold{f}.pt" for f in range(5)]
    v3_ckpts = [V3_DIR / f"rawpeak_flare_v2_hardiso120_fold{f}.pt" for f in range(5)]
    for p in v2_ckpts + v3_ckpts:
        assert p.is_file(), f"Missing checkpoint: {p}"

    # 1. HardIso-timsTOF-500-v2 full 5-fold strict OOF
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

    v2_80 = cand_df["rawpeak_flare_v2"].to_numpy(dtype=np.float32)
    v2_120 = _score_oof_hardiso(v2_ckpts, cand_df, spec_pack, gstore, row_si, sel_idx, mol_slices, row_qi, 120, device)
    v3_120 = _score_oof_hardiso(v3_ckpts, cand_df, spec_pack, gstore, row_si, sel_idx, mol_slices, row_qi, 120, device)
    v1_150 = cand_df["rawpeak_flare"].to_numpy(dtype=np.float32)
    dv4 = cand_df["dreams_v4_cos"].to_numpy(dtype=np.float32)
    dv3 = cand_df["dreams_v3_cos"].to_numpy(dtype=np.float32)
    base_34 = cand_df["base_oof_dreams34"].to_numpy(dtype=np.float32)

    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    labels_arr = cand_df["label"].to_numpy(dtype=np.int64)
    hi_mask = (cand_df["max_peaks"] >= 150).to_numpy()
    neg_mask = (cand_df["polarity_stratum"] == "neg_only").to_numpy()

    def _metrics(scores: np.ndarray):
        mrr_a, rr_a = compute_weighted_mrr(mids_arr, labels_arr, scores.astype(np.float64))
        mrr_h, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], scores[hi_mask].astype(np.float64))
        mrr_n, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], scores[neg_mask].astype(np.float64))
        return {
            "mrr25": round(float(mrr_a), 5),
            "top1": round(float((rr_a == 1.0).mean()), 4),
            "high_peak_mrr25": round(float(mrr_h), 5),
            "neg_only_mrr25": round(float(mrr_n), 5),
        }, rr_a

    rep_v2_80, rr_v2_80 = _metrics(v2_80)
    rep_v2_120, rr_v2_120 = _metrics(v2_120)
    rep_v3_120, rr_v3_120 = _metrics(v3_120)

    z1 = safe_group_z(v1_150.astype(np.float64), mids_arr)
    z2_120 = safe_group_z(v2_120.astype(np.float64), mids_arr)
    z3_120 = safe_group_z(v3_120.astype(np.float64), mids_arr)
    zv4 = safe_group_z(dv4.astype(np.float64), mids_arr)

    rep_b2_old, rr_b2_old = _metrics(0.50 * z1 + 0.50 * z2_120)
    rep_b2_new, rr_b2_new = _metrics(0.50 * z1 + 0.50 * z3_120)
    rep_b3, rr_b3 = _metrics(0.35 * z1 + 0.35 * z3_120 + 0.30 * zv4)
    rep_b3_old, rr_b3_old = _metrics(0.35 * z1 + 0.35 * z2_120 + 0.30 * zv4)

    # Safe Bounded Residual replay over strict OOF dreams_v3_cos (and base_oof_dreams34)
    tmp_df = cand_df[["molecule_id", "smiles", "label"]].copy()
    tmp_df["base3"] = dv3
    tmp_df["base34"] = base_34
    tmp_df["v1"] = v1_150
    tmp_df["v2_80"] = v2_80
    tmp_df["v2_120"] = v2_120
    tmp_df["v3_120"] = v3_120

    def _safe_replay(base_col: str, fl2_col: str):
        b_rrs, s_rrs = [], []
        for _, g in tmp_df.groupby("molecule_id", sort=False):
            gs = g.sort_values(base_col, ascending=False, kind="mergesort")
            cands = gs["smiles"].astype(str).tolist()
            ymap = dict(zip(gs["smiles"].astype(str), gs["label"].to_numpy(dtype=np.int64)))
            brk = next((i + 1 for i, s in enumerate(cands) if ymap[s] == 1), 999)
            b_rrs.append(1.0 / brk if brk <= 25 else 0.0)
            p_new, _ = reorder_molecule_safe_residual(
                cands, gs["v1"].to_numpy(), gs[fl2_col].to_numpy(), base_scores=gs[base_col].to_numpy(), library_max=0.0, processed=True, mode="s12_s2base_flare"
            )
            nrk = next((i + 1 for i, s in enumerate(p_new) if ymap[s] == 1), 999)
            s_rrs.append(1.0 / nrk if nrk <= 25 else 0.0)
        b_a, s_a = np.asarray(b_rrs), np.asarray(s_rrs)
        return {"base_mrr25": round(float(b_a.mean()), 5), "safe_mrr25": round(float(s_a.mean()), 5), "boot": paired_bootstrap_delta(s_a, b_a)}

    # 2. Cohort B 5-fold ensemble check
    cb_df = pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v4.parquet")
    cb_enr = pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet")
    tof_mids = set(cb_enr[cb_enr["has_timstof"] == 1]["molecule_id"].astype(str)) if "has_timstof" in cb_enr.columns else set()
    qs_df = pd.read_parquet(PANEL_TEST)
    qs_df = qs_df[qs_df["molecule_id"].astype(str).isin(set(cb_df["molecule_id"].astype(str)))].reset_index(drop=True)
    cb_u_smis = cb_df["smiles"].astype(str).unique().tolist()
    cb_smi2i = {s: i for i, s in enumerate(cb_u_smis)}
    cb_row_si = cb_df["smiles"].astype(str).map(cb_smi2i).to_numpy(dtype=np.int64)
    cb_gstore = build_packed_graph_store(cb_u_smis, num_workers=4, chunk_size=512)
    cb_pack = _prepare_wave5_spec_tensors(qs_df)
    cb_mids_u = cb_df["molecule_id"].astype(str).unique().tolist()
    cb_m2q = {m: i for i, m in enumerate(cb_mids_u)}
    cb_row_qi = cb_df["molecule_id"].astype(str).map(cb_m2q).to_numpy(dtype=np.int64)
    cb_sel, cb_slices = [], []
    for m in cb_mids_u:
        st = len(cb_sel)
        ch = _choose_mol_specs(cb_pack["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64)), cb_pack, 8)
        cb_sel.extend(ch.tolist()); cb_slices.append((st, len(cb_sel)))
    cb_sel_idx = np.asarray(cb_sel, dtype=np.int64)
    pr, psp, pc = [], [], []
    for r_i, (qi, si) in enumerate(zip(cb_row_qi.tolist(), cb_row_si.tolist())):
        s0, s1 = cb_slices[qi]
        for sp_p in range(s0, s1):
            pr.append(r_i); psp.append(sp_p); pc.append(si)
    pr_a, psp_a, pc_a = np.asarray(pr, dtype=np.int64), np.asarray(psp, dtype=np.int64), np.asarray(pc, dtype=np.int64)

    def _eval_cb(scores: np.ndarray):
        ev = evaluate_rankings(cb_df.assign(_s=scores), "_s")
        out = {
            "all_mrr25": round(float(ev["all"]["mrr25"]), 5),
            "all_top1": round(float(ev["all"]["top1"]), 4),
            "disj_mrr25": round(float(ev["msg_disjoint"]["mrr25"]), 5),
            "all_auc": round(float(roc_auc_score(cb_df["label"], scores)), 5),
        }
        if tof_mids:
            tm = cb_df["molecule_id"].astype(str).isin(tof_mids).to_numpy()
            out["timstof_mrr25"] = round(float(compute_weighted_mrr(cb_df.loc[tm, "molecule_id"].astype(str).to_numpy(), cb_df.loc[tm, "label"].to_numpy(dtype=np.int64), scores[tm].astype(np.float64))[0]), 5)
        return out

    cb_v2_80 = _score_ens_cohort_b(v2_ckpts, cb_df, cb_pack, cb_gstore, cb_row_si, cb_sel_idx, pr_a, psp_a, pc_a, 80, device)
    cb_v2_120 = _score_ens_cohort_b(v2_ckpts, cb_df, cb_pack, cb_gstore, cb_row_si, cb_sel_idx, pr_a, psp_a, pc_a, 120, device)
    cb_v3_120 = _score_ens_cohort_b(v3_ckpts, cb_df, cb_pack, cb_gstore, cb_row_si, cb_sel_idx, pr_a, psp_a, pc_a, 120, device)

    report = {
        "hardiso500_v2_strict_oof": {
            "v2_80": rep_v2_80,
            "v2_120": rep_v2_120,
            "v3_120_frozen_cross": rep_v3_120,
            "boot_v3_vs_v2_120": paired_bootstrap_delta(rr_v3_120, rr_v2_120),
            "boot_v3_vs_v2_80": paired_bootstrap_delta(rr_v3_120, rr_v2_80),
            "blend2_v1_v2_120": rep_b2_old,
            "blend2_v1_v3_120": rep_b2_new,
            "boot_blend2_v3_vs_v2_120": paired_bootstrap_delta(rr_b2_new, rr_b2_old),
            "blend3_with_v2_120": rep_b3_old,
            "blend3_with_v3_120": rep_b3,
            "boot_blend3_vs_blend2_v3": paired_bootstrap_delta(rr_b3, rr_b2_new),
        },
        "safe_residual_replay_over_dreams34": {
            "with_v2_80": _safe_replay("base34", "v2_80"),
            "with_v2_120": _safe_replay("base34", "v2_120"),
            "with_v3_120": _safe_replay("base34", "v3_120"),
        },
        "safe_residual_replay_over_dreams3": {
            "with_v2_80": _safe_replay("base3", "v2_80"),
            "with_v2_120": _safe_replay("base3", "v2_120"),
            "with_v3_120": _safe_replay("base3", "v3_120"),
        },
        "cohort_b_5fold_ensemble": {
            "v2_80": _eval_cb(cb_v2_80),
            "v2_120": _eval_cb(cb_v2_120),
            "v3_120_frozen_cross": _eval_cb(cb_v3_120),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = HARDISO_DIR / "eval_v3_frozen_cross_5fold.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf8")
    print("[Eval 5-Fold COMPLETE]\n" + json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
