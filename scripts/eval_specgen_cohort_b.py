#!/usr/bin/env python3
"""Evaluate trained 5-fold `TimSTOF-SpecGen` (Forward Generative MS/MS) on untouched Cohort B DISJ (Pure FP32)."""

from __future__ import annotations

import argparse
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
from src.specgen_arch import TimSTOFSpecGenNet, bin_spectra_frag_nl_torch, spectral_entropy_similarity
from src.wave5_runtime import _featurize_skip_fp_2751_rt, _prepare_wave5_spec_tensors

NP_DIR = ROOT / "experiments" / "clean-eval-v2"
PANEL_TEST = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets" / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint" / "panel" / "test.parquet"
MODEL_DIR = ROOT / "models" / "specgen_timstof"
OUT_EXP = ROOT / "experiments" / "specgen-timstof"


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
    skip_fp_u = _featurize_skip_fp_2751_rt(u_smis)
    spec_pack = _prepare_wave5_spec_tensors(qs_df)

    mid_list = cb_df["molecule_id"].astype(str).unique().tolist()
    mid2qi = {m: i for i, m in enumerate(mid_list)}
    row_qi = cb_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)

    sel_specs: list[int] = []
    mol_slices: list[tuple[int, int]] = []
    for mid in mid_list:
        s_arr = spec_pack["mid_to_specs"].get(mid, np.zeros(0, dtype=np.int64))
        st = len(sel_specs)
        if len(s_arr) > 8:
            pos_s = s_arr[spec_pack["pol"][s_arr] == 0]
            neg_s = s_arr[spec_pack["pol"][s_arr] == 1]
            if len(pos_s) > 0 and len(neg_s) > 0:
                kn = min(len(neg_s), 4)
                kp = min(len(pos_s), 8 - kn)
                chosen = np.concatenate([pos_s[:kp], neg_s[:kn]])
            else:
                chosen = s_arr[:8]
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

    ckpts = [MODEL_DIR / f"specgen_timstof_fold{f}.pt" for f in args.folds if (MODEL_DIR / f"specgen_timstof_fold{f}.pt").is_file()]
    assert ckpts, f"No checkpoints found in {MODEL_DIR}"
    ens_scores = np.zeros(len(cb_df), dtype=np.float64)

    tf_all, tn_all = bin_spectra_frag_nl_torch(
        torch.as_tensor(spec_pack["peaks_mz"][sel_idx], dtype=torch.float32),
        torch.as_tensor(spec_pack["peaks_int"][sel_idx], dtype=torch.float32),
        torch.as_tensor(spec_pack["prec"][sel_idx], dtype=torch.float32),
    )
    prec_t = torch.as_tensor(spec_pack["prec"][sel_idx], dtype=torch.float32)

    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = TimSTOFSpecGenNet(hidden_dim=384, gine_dim=192, gine_layers=4, skip_fp_dim=2751, dropout=0.12).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        mh_l = []
        for i in range(0, len(u_smis), 512):
            idx = np.arange(i, min(i + 512, len(u_smis)), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
            sf = torch.as_tensor(skip_fp_u[idx], dtype=torch.float32, device=device)
            mh_l.append(model.encode_molecules(gb, sf).cpu())
        MOL_H = torch.cat(mh_l, dim=0)

        ch_l = []
        for i in range(0, len(sel_idx), 512):
            si = sel_idx[i : i + 512]
            ch = model.encode_condition(
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                source_id=torch.zeros(len(si), dtype=torch.long, device=device),
            )
            ch_l.append(ch.cpu())
        COND_H = torch.cat(ch_l, dim=0)

        sc_sum = np.zeros(len(cb_df), dtype=np.float64)
        sc_cnt = np.zeros(len(cb_df), dtype=np.float64)
        for i in range(0, len(pair_r_arr), 2048):
            sp_b = pair_sp_arr[i : i + 2048]
            c_b = pair_c_arr[i : i + 2048]
            pf, pn = model.decode_spectra(MOL_H[c_b].to(device), COND_H[sp_b].to(device), prec_t[sp_b].to(device))
            tf_b = tf_all[sp_b].to(device)
            tn_b = tn_all[sp_b].to(device)
            sim = (
                0.40 * (pf * tf_b).sum(dim=-1)
                + 0.30 * (pn * tn_b).sum(dim=-1)
                + 0.15 * spectral_entropy_similarity(pf, tf_b)
                + 0.15 * spectral_entropy_similarity(pn, tn_b)
            ).cpu().numpy()
            np.add.at(sc_sum, pair_r_arr[i : i + 2048], sim)
            np.add.at(sc_cnt, pair_r_arr[i : i + 2048], 1.0)
        f_scores = (sc_sum / np.maximum(sc_cnt, 1.0)).astype(np.float32)
        ens_scores += f_scores / float(len(ckpts))

    cb_out = cb_df[["molecule_id", "smiles", "label", "in_massspecgym"]].copy()
    cb_out["specgen_score"] = ens_scores.astype(np.float32)
    OUT_EXP.mkdir(parents=True, exist_ok=True)
    if len(ckpts) == 5:
        cb_out.to_parquet(OUT_EXP / "cohort_b_preds.parquet", index=False)

    ev = evaluate_rankings(cb_df.assign(_s=ens_scores), "_s")
    disj = ~cb_df["in_massspecgym"].to_numpy(dtype=bool)
    auc_disj = float(roc_auc_score(cb_df.loc[disj, "label"], ens_scores[disj]))
    fl_v1 = pd.read_parquet(ROOT / "experiments" / "rawpeak-flare" / "cohort_b_preds.parquet")["flare_score"].to_numpy()
    rho_v1 = float(spearmanr(ens_scores[disj], fl_v1[disj]).statistic)
    print(
        f"[TimSTOF-SpecGen {len(ckpts)}-Fold Pure-FP32 CB Audit ({time.time()-t0:.1f}s)] "
        f"ALL MRR={ev['all']['mrr25']:.5f} Top1={ev['all']['top1']:.4f} | "
        f"DISJ MRR={ev['msg_disjoint']['mrr25']:.5f} Top1={ev['msg_disjoint']['top1']:.4f} AUC={auc_disj:.5f} | "
        f"rho_vs_FLARE_v1={rho_v1:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
