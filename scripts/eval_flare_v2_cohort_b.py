#!/usr/bin/env python3
"""Evaluate trained RawPeak-FLARE-v2-Large fold(s) on untouched Cohort B DISJ (100% Pure FP32, source_id=0)
and audit standalone + orthogonal ensemble lift on Cohort-timsTOF-2000!
"""

from __future__ import annotations

import argparse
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.clean_eval import evaluate_rankings
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from src.wave5_runtime import _prepare_wave5_spec_tensors

NP_DIR = ROOT / "experiments" / "clean-eval-v2"
PANEL_TEST = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets" / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint" / "panel" / "test.parquet"
MODEL_DIR = ROOT / "models" / "rawpeak_flare_v2_large"
OUT_EXP = ROOT / "experiments" / "rawpeak-flare-v2-large"


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cb_df = pd.read_parquet(NP_DIR / "cohort_b_v4.parquet")
    qs_df = pd.read_parquet(PANEL_TEST)
    qs_df = qs_df[qs_df["molecule_id"].astype(str).isin(set(cb_df["molecule_id"].astype(str)))].reset_index(drop=True)

    u_smis = cb_df["smiles"].astype(str).unique().tolist()
    smi2i = {s: i for i, s in enumerate(u_smis)}
    row_si = cb_df["smiles"].astype(str).map(smi2i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
    spec_pack = _prepare_wave5_spec_tensors(qs_df)

    mid_list = cb_df["molecule_id"].astype(str).unique().tolist()
    mid2qi = {m: i for i, m in enumerate(mid_list)}
    row_qi = cb_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)

    sel_specs: list[int] = []
    mol_slices: list[tuple[int, int]] = []
    max_specs = 8

    def _sel_ce_strat(arr: np.ndarray, k: int) -> np.ndarray:
        if len(arr) <= k:
            return arr
        ce = spec_pack["ce_ev"][arr]
        n_pk = (spec_pack["peaks_mz"][arr] > 0).sum(axis=1)
        ord_i = np.lexsort((-n_pk, ce))
        pick = np.linspace(0, len(arr) - 1, k).round().astype(np.int64)
        return arr[ord_i[pick]]

    for mid in mid_list:
        s_arr = spec_pack["mid_to_specs"].get(mid, np.zeros(0, dtype=np.int64))
        st = len(sel_specs)
        if len(s_arr) > max_specs:
            pos_s = s_arr[spec_pack["pol"][s_arr] == 0]
            neg_s = s_arr[spec_pack["pol"][s_arr] == 1]
            if len(pos_s) > 0 and len(neg_s) > 0:
                kn = min(len(neg_s), max(1, max_specs // 2))
                kp = min(len(pos_s), max_specs - kn)
                chosen = np.concatenate([_sel_ce_strat(pos_s, kp), _sel_ce_strat(neg_s, kn)])
            else:
                chosen = _sel_ce_strat(s_arr, max_specs)
        else:
            chosen = s_arr
        sel_specs.extend(chosen.tolist())
        mol_slices.append((st, len(sel_specs)))

    sel_idx = np.asarray(sel_specs, dtype=np.int64)
    pair_r, pair_sp, pair_c = [], [], []
    for r_i, (qi, si) in enumerate(zip(row_qi.tolist(), row_si.tolist())):
        s0, s1 = mol_slices[qi]
        for sp_pos in range(s0, s1):
            pair_r.append(r_i)
            pair_sp.append(sp_pos)
            pair_c.append(si)
    pair_r_arr = np.asarray(pair_r, dtype=np.int64)
    pair_sp_arr = np.asarray(pair_sp, dtype=np.int64)
    pair_c_arr = np.asarray(pair_c, dtype=np.int64)

    ckpts = [MODEL_DIR / f"rawpeak_flare_v2_large_fold{f}.pt" for f in args.folds if (MODEL_DIR / f"rawpeak_flare_v2_large_fold{f}.pt").is_file()]
    assert ckpts, f"No checkpoints found for folds {args.folds} in {MODEL_DIR}"
    ens_scores = np.zeros(len(cb_df), dtype=np.float64)
    ens_rank_match = np.zeros(len(cb_df), dtype=np.float64)
    from src.wave5_debiased_fusion import exact_normal_quantile_group
    cb_mids = cb_df["molecule_id"].astype(str).to_numpy()

    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = RawPeakFLAREV2Net(d_model=int(ck.get("d_model", 256)), n_heads=8, peak_layers=3, cross_layers=3, gine_layers=5).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        # Pure FP32 (matching Kaggle runtime 100%!)
        n_u = len(u_smis)
        ct_l, cp_l = [], []
        for i in range(0, n_u, 512):
            gb = collate_packed_graphs(gstore, np.arange(i, min(i + 512, n_u), dtype=np.int64), device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu()); cp_l.append(cpad.cpu())
        C_TOK = torch.cat(ct_l, dim=0)
        C_PAD = torch.cat(cp_l, dim=0)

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
                source_id=torch.zeros(len(si), dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu()); pp_l.append(pp.cpu())
        P_TOK = torch.cat(pt_l, dim=0)
        P_PAD = torch.cat(pp_l, dim=0)
        P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

        sc_sum = np.zeros(len(cb_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cb_df), dtype=np.float64)
        for i in range(0, len(pair_r_arr), 1024):
            sp_b = pair_sp_arr[i : i + 1024]
            c_b = pair_c_arr[i : i + 1024]
            sc = model.score_pairs(P_TOK[sp_b].to(device), P_PAD[sp_b].to(device), P_HMZ[sp_b].to(device), C_TOK[c_b].to(device), C_PAD[c_b].to(device))
            np.add.at(sc_sum, pair_r_arr[i : i + 1024], sc.cpu().numpy())
            np.add.at(sc_cnt, pair_r_arr[i : i + 1024], 1.0)
        f_scores = (sc_sum / np.maximum(sc_cnt, 1.0)).astype(np.float32)
        ev_f = evaluate_rankings(cb_df.assign(_s=f_scores), "_s")
        print(f"  [{cp.name}] CB ALL MRR={ev_f['all']['mrr25']:.5f} Top1={ev_f['all']['top1']:.4f} | DISJ MRR={ev_f['msg_disjoint']['mrr25']:.5f} Top1={ev_f['msg_disjoint']['top1']:.4f}", flush=True)
        ens_scores += f_scores / float(len(ckpts))
        q_f, _ = exact_normal_quantile_group(f_scores.astype(np.float64), cb_mids)
        ens_rank_match += q_f / float(len(ckpts))

    cb_out = cb_df[["molecule_id", "smiles", "label", "in_massspecgym"]].copy()
    cb_out["flare_v2_score"] = ens_scores.astype(np.float32)
    cb_out["flare_v2_rank_match"] = ens_rank_match.astype(np.float32)
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    if len(ckpts) == 5:
        cb_out.to_parquet(OUT_EXP / "cohort_b_preds.parquet", index=False)

    ev = evaluate_rankings(cb_df.assign(_s=ens_scores), "_s")
    ev_rm = evaluate_rankings(cb_df.assign(_s=ens_rank_match), "_s")
    disj = ~cb_df["in_massspecgym"].to_numpy(dtype=bool)
    auc_disj = float(roc_auc_score(cb_df.loc[disj, "label"], ens_scores[disj]))
    fl_v1 = pd.read_parquet(ROOT / "experiments" / "rawpeak-flare" / "cohort_b_preds.parquet")["flare_score"].to_numpy()
    rho_v1 = float(spearmanr(ens_scores[disj], fl_v1[disj]).statistic)
    print(
        f"\n[FLARE-v2-Large {len(ckpts)}-Fold Pure-FP32 CB Audit ({time.time()-t0:.1f}s)]\n"
        f"  [Raw Mean  ] ALL MRR={ev['all']['mrr25']:.5f} Top1={ev['all']['top1']:.4f} | "
        f"DISJ MRR={ev['msg_disjoint']['mrr25']:.5f} Top1={ev['msg_disjoint']['top1']:.4f} AUC={auc_disj:.5f} | rho_v1={rho_v1:.4f}\n"
        f"  [Rank Match] ALL MRR={ev_rm['all']['mrr25']:.5f} Top1={ev_rm['all']['top1']:.4f} | "
        f"DISJ MRR={ev_rm['msg_disjoint']['mrr25']:.5f} Top1={ev_rm['msg_disjoint']['top1']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
