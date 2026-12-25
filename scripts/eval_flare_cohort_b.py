#!/usr/bin/env python3
"""Evaluate saved RawPeak-FLARE checkpoint(s) 100% ZERO-SHOT on Cohort B (ALL & DISJ)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.build_clean_165m_store import extract_top_peaks, map_instrument_group, parse_ce
from src.clean_eval import evaluate_rankings
from src.dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_arch import RawPeakFLARENet

CATALOGUE_PANEL_TEST = (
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
COHORT_B_V4 = ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v4.parquet"
FLARE_DIR = ROOT / "models" / "rawpeak_flare"


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cb = pd.read_parquet(COHORT_B_V4)
    spec_df = pd.read_parquet(CATALOGUE_PANEL_TEST)
    wanted_mids = set(cb["molecule_id"].astype(str))
    spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(wanted_mids)].reset_index(drop=True)

    N = len(spec_df)
    pmz = np.zeros((N, 150), dtype=np.float32)
    pint = np.zeros((N, 150), dtype=np.float32)
    hmz = np.zeros((N, 16), dtype=np.float32)
    prec = np.zeros(N, dtype=np.float32)
    ce_ev = np.zeros(N, dtype=np.float32)
    ce_val = np.zeros(N, dtype=np.float32)
    pol = np.zeros(N, dtype=np.int64)
    ad = np.zeros(N, dtype=np.int64)
    inst = np.zeros(N, dtype=np.int64)

    for i, r in enumerate(spec_df.itertuples(index=False)):
        omz, oit, _, ohi, _, _ = extract_top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, 150)
        pmz[i] = omz
        pint[i] = oit.astype(np.float32)
        hmz[i] = ohi.astype(np.float32)
        prec[i] = float(r.precursor_mz)
        cm, _, _, _, _ = parse_ce(getattr(r, "collision_energy_ev", None), getattr(r, "collision_energy_orig", None))
        if np.isfinite(cm):
            ce_ev[i] = float(cm)
            ce_val[i] = 1.0
        pol[i] = 1 if "neg" in str(getattr(r, "ionization_mode", "positive")).lower() else 0
        ad[i] = ADDUCT_TO_ID_V5.get(str(getattr(r, "adduct", "")), ADDUCT_TO_ID_V5["OTHER"])
        inst[i] = INSTRUMENT_TO_ID.get(map_instrument_group(getattr(r, "instrument_type", None)), INSTRUMENT_TO_ID["Other"])

    mid_to_sp: dict[str, list[int]] = {}
    for i, m in enumerate(spec_df["molecule_id"].astype(str).tolist()):
        mid_to_sp.setdefault(m, []).append(i)

    u_smis = cb["smiles"].astype(str).unique().tolist()
    s_to_i = {s: i for i, s in enumerate(u_smis)}
    row_si = cb["smiles"].astype(str).map(s_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=8, chunk_size=512)

    # Build (row_idx, spec_idx, cand_idx) flat pairs
    p_rows, p_sps, p_cs = [], [], []
    for ri, (m, si) in enumerate(zip(cb["molecule_id"].astype(str).tolist(), row_si.tolist())):
        for sp_i in mid_to_sp.get(m, [])[:8]:
            p_rows.append(ri)
            p_sps.append(sp_i)
            p_cs.append(si)
    p_rows_a = np.asarray(p_rows, dtype=np.int64)
    p_sps_a = np.asarray(p_sps, dtype=np.int64)
    p_cs_a = np.asarray(p_cs, dtype=np.int64)

    ckpts = sorted(FLARE_DIR.glob("rawpeak_flare_fold*.pt"))
    assert ckpts, "No RawPeak-FLARE checkpoints found!"
    ens_scores = np.zeros(len(cb), dtype=np.float64)

    for cp in ckpts:
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = RawPeakFLARENet(d_model=int(ck.get("d_model", 192)), n_heads=4, peak_layers=2, cross_layers=2, gine_layers=4).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        # Encode peaks
        pt_l, pp_l = [], []
        for i in range(0, N, 256):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pt, pp, _ = model.encode_peaks(
                    torch.as_tensor(pmz[i : i + 256], device=device),
                    torch.as_tensor(pint[i : i + 256], device=device),
                    torch.as_tensor(prec[i : i + 256], device=device),
                    torch.as_tensor(ce_ev[i : i + 256], device=device),
                    torch.as_tensor(ce_val[i : i + 256], device=device),
                    torch.as_tensor(pol[i : i + 256], device=device),
                    torch.as_tensor(ad[i : i + 256], device=device),
                    torch.as_tensor(inst[i : i + 256], device=device),
                )
            pt_l.append(pt.float().cpu())
            pp_l.append(pp.cpu())
        P_TOK = torch.cat(pt_l, dim=0)
        P_PAD = torch.cat(pp_l, dim=0)
        P_HMZ = torch.as_tensor(hmz)

        # Encode candidates
        ct_l, cp_l = [], []
        for i in range(0, len(u_smis), 512):
            idx = np.arange(i, min(i + 512, len(u_smis)), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.float().cpu())
            cp_l.append(cpad.cpu())
        C_TOK = torch.cat(ct_l, dim=0)
        C_PAD = torch.cat(cp_l, dim=0)

        sc_sum = np.zeros(len(cb), dtype=np.float64)
        sc_cnt = np.zeros(len(cb), dtype=np.float64)
        for i in range(0, len(p_rows_a), 1024):
            sb = p_sps_a[i : i + 1024]
            cb_i = p_cs_a[i : i + 1024]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                sc = model.score_pairs(P_TOK[sb].to(device), P_PAD[sb].to(device), P_HMZ[sb].to(device), C_TOK[cb_i].to(device), C_PAD[cb_i].to(device))
            np.add.at(sc_sum, p_rows_a[i : i + 1024], sc.float().cpu().numpy())
            np.add.at(sc_cnt, p_rows_a[i : i + 1024], 1.0)
        ens_scores += (sc_sum / np.maximum(sc_cnt, 1.0)) / len(ckpts)

    cb["rawpeak_flare"] = ens_scores.astype(np.float32)
    out_exp = ROOT / "experiments" / "rawpeak-flare"
    out_exp.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "molecule_id": cb["molecule_id"],
            "smiles": cb["smiles"],
            "flare_score": cb["rawpeak_flare"],
        }
    ).to_parquet(out_exp / "cohort_b_preds.parquet", index=False)
    disj = cb[~cb["in_massspecgym"]].copy()

    d34 = 0.5 * cb["dreams_v3_cos"].to_numpy() + 0.5 * cb["dreams_v4_cos"].to_numpy()
    cb["dreams_v34"] = d34
    # Within-mol z blend
    for col in ("rawpeak_flare", "dreams_v34", "fr_score"):
        if col in cb.columns:
            s = pd.to_numeric(cb[col], errors="coerce").fillna(0.0)
            g = s.groupby(cb["molecule_id"], sort=False)
            cb[f"z_{col}"] = ((s - g.transform("mean")) / g.transform("std").clip(lower=0.05)).clip(-4, 4)
    cb["blend_d34_flare"] = 0.55 * cb["z_dreams_v34"] + 0.45 * cb["z_rawpeak_flare"]
    disj = cb[~cb["in_massspecgym"]].copy()

    ev_flare = evaluate_rankings(cb, "rawpeak_flare")
    ev_d34 = evaluate_rankings(cb, "dreams_v34")
    ev_bl = evaluate_rankings(cb, "blend_d34_flare")
    out = {
        "n_folds_loaded": len(ckpts),
        "cohort_b_disj_standalone": {
            "rawpeak_flare_auc": round(float(roc_auc_score(disj["label"], disj["rawpeak_flare"])), 5),
            "rawpeak_flare_mrr25": ev_flare["msg_disjoint"]["mrr25"],
            "rawpeak_flare_top1": ev_flare["msg_disjoint"]["top1"],
            "dreams_v34_5fold_auc": round(float(roc_auc_score(disj["label"], disj["dreams_v34"])), 5),
            "dreams_v34_5fold_mrr25": ev_d34["msg_disjoint"]["mrr25"],
            "dreams_v34_5fold_top1": ev_d34["msg_disjoint"]["top1"],
            "blend_d34_flare_auc": round(float(roc_auc_score(disj["label"], disj["blend_d34_flare"])), 5),
            "blend_d34_flare_mrr25": ev_bl["msg_disjoint"]["mrr25"],
            "blend_d34_flare_top1": ev_bl["msg_disjoint"]["top1"],
        },
        "orthogonality_disj": {
            "spearman_vs_dreams_v34": round(float(spearmanr(disj["rawpeak_flare"], disj["dreams_v34"]).statistic), 4),
            "spearman_vs_frnet": round(float(spearmanr(disj["rawpeak_flare"].fillna(0), disj["fr_score"].fillna(0)).statistic), 4),
        },
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
