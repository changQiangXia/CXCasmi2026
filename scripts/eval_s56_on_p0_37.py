#!/usr/bin/env python3
"""Evaluate S56-DreaMS-FragCross on ALL 1,485 zero-leakage P0 molecules × 37 candidates
(`p0_expanded37_with_s55_f0_s3full.parquet`), measuring:
  1. Solo MRR@25 on ALL, e180_only (pure Aryan S2!), class2, class3, neg_unl, MW 300-450 dual!
  2. Median Spearman orthogonality vs V14, V12, ICE, S55, S39 (target < 0.70 per cdx 2a!).
  3. Full 4-Paradigm-Blocked Consensus lift with BOTH S55-DreaMS-FT + S56-DreaMS-FragCross joined!
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from scripts.train_s56_dreams_fragcross import (
    NA_S19_AIDS,
    _parse_v14_rec,
    collate_parsed_recs,
    run_frozen_dreams_l61,
)
from src.s19_h1p_model import extract_raw_peaks_and_meta_s19
from src.s39_dreams_backbone import DreaMS, deserialize_ssl_args
from src.s55_dreams_ft_model import encode_dreams_l61_numpy, extract_s55_meta15
from src.s56_dreams_fragcross_model import S56DreaMSFragCrossModel
from src.s56_v2_model import S56PhysDualXAttnV2

P0_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s54_breakthrough"
PQ_IN = OUT_DIR / "p0_expanded37_with_s55_f0_s3full.parquet"


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="s56_f0")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    df37 = pd.read_parquet(PQ_IN)
    pm = pd.read_parquet(P0_DIR / "p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    with open(P0_DIR / "p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    # Load frozen DreaMS FP16 + S56 checkpoint
    bb_ck = torch.load(ROOT / "data/dreams_ssl/dreams_backbone_fp16.pt", map_location="cpu", weights_only=False)
    bb = DreaMS(deserialize_ssl_args(bb_ck["ssl_args"])).to(dev)
    bb.load_state_dict({k: v.float() for k, v in bb_ck["state_dict"].items()}, strict=True)
    bb.eval()

    s56_ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    is_v2 = s56_ck.get("cfg", {}).get("arch") == "S56PhysDualXAttnV2"
    model = (S56PhysDualXAttnV2(s56_ck["cfg"]) if is_v2 else S56DreaMSFragCrossModel(s56_ck["cfg"])).to(dev)
    model.load_state_dict({k: v.float() for k, v in s56_ck["state_dict"].items()}, strict=True)
    model.eval()
    gp_dim = 19 if is_v2 else 14
    print(f"[S56-P0-37] Loaded {args.ckpt} (arch={'V2' if is_v2 else 'V1'}, step={s56_ck.get('step')})", flush=True)

    uniq_smis = sorted(df37["smiles"].astype(str).unique().tolist())
    print(f"[1/3] Parsing {len(uniq_smis):,} unique SMILES (Depth-3 cleavage graphs)...", flush=True)
    rec_cache = {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for s, r in ex.map(_parse_v14_rec, uniq_smis, chunksize=64):
            rec_cache[s] = r

    print("[2/3] Scoring all 1,485 P0 molecules × 37 candidates with S56-DreaMS-FragCross...", flush=True)
    na_ids_t = torch.tensor(list(NA_S19_AIDS), device=dev, dtype=torch.long)
    score_map = {}

    for mid, g in df37.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        smis = g["smiles"].astype(str).tolist()
        slist = qspec.get(mid_s, [])
        if not slist:
            continue
        neg_sp = [sp for sp in slist if (int(sp["mode"]) < 0 or str(sp["adduct"]).endswith("-"))]
        pos_sp = [sp for sp in slist if not (int(sp["mode"]) < 0 or str(sp["adduct"]).endswith("-"))]
        chosen = (pos_sp[:2] + neg_sp[:2]) if (pos_sp and neg_sp) else slist[:4]

        sp_dr, sp_mt15, sp_aid, sp_prec = [], [], [], []
        for sp in chosen:
            _, _, n_o, mt18, aid = extract_raw_peaks_and_meta_s19(
                sp["mz"], sp["it"], float(sp["prec"]), str(sp["adduct"]),
                ("positive" if int(sp["mode"]) == 1 else "negative"), sp.get("ce"), None, max_peaks=96,
            )
            if n_o < 2:
                continue
            sp_dr.append(encode_dreams_l61_numpy(sp["mz"], sp["it"], float(sp["prec"])))
            sp_mt15.append(extract_s55_meta15(torch.from_numpy(mt18).unsqueeze(0)).squeeze(0).numpy())
            sp_aid.append(int(aid))
            sp_prec.append(float(sp["prec"]))
        if not sp_dr:
            continue

        K = len(smis)
        M = len(sp_dr)
        recs = [rec_cache.get(s) for s in smis]
        cb, vc = collate_parsed_recs(recs, dev)
        dr_raw = torch.from_numpy(np.stack(sp_dr)).to(dev)
        dr_e = run_frozen_dreams_l61(bb, dr_raw)
        pk_mz = dr_raw[:, 1:, 0]
        pk_it = dr_raw[:, 1:, 1]
        pk_val = pk_mz > 0.0
        pr_t = torch.tensor(sp_prec, device=dev, dtype=torch.float32)
        mt_t = torch.from_numpy(np.stack(sp_mt15)).to(dev)
        ai_t = torch.tensor(sp_aid, device=dev, dtype=torch.long)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mol_g, hf = model.encode_candidates(**cb)
            hp_s, hprec_s, scond_s = model.encode_query_peaks(dr_e, pk_mz, pk_it, pk_val, pr_t, mt_t, ai_t)
            is_neg_s = mt_t[:, 7] > 0.5
            is_na_s = torch.isin(ai_t, na_ids_t)
            sp_out = model.score_pairs(
                hp_s.unsqueeze(0).expand(K, M, 60, -1).reshape(K * M, 60, -1),
                hprec_s.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1),
                scond_s.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1),
                pk_mz.unsqueeze(0).expand(K, M, 60).reshape(K * M, 60),
                pk_it.unsqueeze(0).expand(K, M, 60).reshape(K * M, 60),
                pk_val.unsqueeze(0).expand(K, M, 60).reshape(K * M, 60),
                pr_t.unsqueeze(0).expand(K, M).reshape(K * M),
                is_neg_s.unsqueeze(0).expand(K, M).reshape(K * M),
                is_na_s.unsqueeze(0).expand(K, M).reshape(K * M),
                mol_g.unsqueeze(1).expand(K, M, -1).reshape(K * M, -1),
                hf.unsqueeze(1).expand(K, M, -1, -1).reshape(K * M, hf.shape[1], -1),
                cb["frag_mz"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1),
                cb["frag_dep"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1),
                cb["frag_cost"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1),
                cb["frag_val"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1),
                cb["mol_mass"].unsqueeze(1).expand(K, M).reshape(K * M),
            )
            pe, gp = sp_out[0], sp_out[1]
            has_pos = (mt_t[:, 6] > 0.5).any().float().expand(K)
            has_neg = is_neg_s.any().float().expand(K)
            log_f = torch.log1p(cb["frag_val"].float().sum(dim=1).clamp_min(1.0))
            scores = model.aggregate_multi_spec_and_score(
                pe.view(K, M, -1), scond_s.unsqueeze(0).expand(K, M, -1).reshape(K, M, -1), gp.view(K, M, gp_dim),
                torch.ones((K, M), device=dev, dtype=torch.bool),
                cb["mol_mass"], has_pos, has_neg, log_f,
            ).float().cpu().numpy()

        for s, sc_v, ok in zip(smis, scores, vc):
            score_map[(mid_s, s)] = float(sc_v) if (ok and math.isfinite(float(sc_v))) else np.nan

    df37["s56_score"] = [score_map.get((str(m), str(s)), np.nan) for m, s in zip(df37["molecule_id"], df37["smiles"])]
    out_pq = OUT_DIR / f"p0_expanded37_all12_{args.tag}.parquet"
    df37.to_parquet(out_pq, index=False)

    print("[3/3] Computing solo MRR@25, Spearman orthogonality, and 12-model synergy...", flush=True)
    def znorm(x):
        x = np.asarray(x, dtype=np.float64)
        m = np.isfinite(x)
        if m.sum() < 2 or np.std(x[m]) < 1e-8: return np.zeros_like(x)
        o = np.zeros_like(x); o[m] = (x[m] - np.mean(x[m])) / np.std(x[m])
        return o

    rhos = {c: [] for c in ("v14_bl75", "v12_bl75", "ice", "v10_cv", "s55_score", "s39_score")}
    mrrs = {m: {"all": [], "tims": [], "e180": [], "c2": [], "c3": [], "neg_unl": [], "mw300_450_dual": []}
            for m in ("s56_solo", "v12v14", "v12v14_s56", "all10", "all12_s55_s56")}

    for mid, g in df37.groupby("molecule_id", sort=False):
        lbl = g["label"].values
        cls = str(g["true_class"].iloc[0])
        pol = str(g["polarity"].iloc[0])
        lm = float(g["lib_max"].iloc[0])
        tims = bool(g["has_tims"].iloc[0])
        e180 = bool(g["e180_only"].iloc[0])
        mw = float(pm.loc[str(mid), "truth_mass"])

        s56 = g["s56_score"].values
        for c in rhos:
            v = g[c].values
            m = np.isfinite(s56) & np.isfinite(v)
            if m.sum() >= 5:
                r = spearmanr(s56[m], v[m]).statistic
                if math.isfinite(r): rhos[c].append(float(r))

        combos = {
            "s56_solo": s56,
            "v12v14": 0.5 * znorm(g["v12_bl75"]) + 0.5 * znorm(g["v14_bl75"]),
            "v12v14_s56": 0.35 * znorm(g["v12_bl75"]) + 0.35 * znorm(g["v14_bl75"]) + 0.30 * znorm(s56),
            "all10": (
                1.0 * znorm(g["ice"]) + 0.7 * znorm(g["gl"]) + 0.8 * znorm(g["v10_cv"]) + 0.4 * znorm(g["v9_cv"]) +
                0.35 * znorm(g["v7cp_cv"]) + 0.35 * znorm(g["v11_cv_37"]) + 0.85 * znorm(g["v12_bl75"]) + 0.85 * znorm(g["v14_bl75"]) +
                0.45 * znorm(g["s38_score"]) + 0.55 * znorm(g["s39_score"])
            ),
            "all12_s55_s56": (
                0.9 * znorm(g["ice"]) + 0.65 * znorm(g["gl"]) + 0.8 * znorm(g["v10_cv"]) + 0.4 * znorm(g["v9_cv"]) +
                0.35 * znorm(g["v7cp_cv"]) + 0.35 * znorm(g["v11_cv_37"]) + 0.85 * znorm(g["v12_bl75"]) + 0.85 * znorm(g["v14_bl75"]) +
                0.35 * znorm(g["s38_score"]) + 0.40 * znorm(g["s39_score"]) + 0.55 * znorm(g["s55_score"]) + 0.90 * znorm(s56)
            ),
        }
        for cname, sc_arr in combos.items():
            if (lbl == 1).any():
                o = np.argsort(-np.nan_to_num(sc_arr, nan=-1e9), kind="stable")[:25]
                h = np.flatnonzero(lbl[o] == 1)
                rr = 1.0 / (int(h[0]) + 1) if len(h) else 0.0
            else:
                rr = 0.0
            d = mrrs[cname]
            d["all"].append(rr)
            if tims: d["tims"].append(rr)
            if e180: d["e180"].append(rr)
            if cls == "class2": d["c2"].append(rr)
            if cls == "class3": d["c3"].append(rr)
            if pol == "neg_only" and lm < 0.80: d["neg_unl"].append(rr)
            if pol == "dual" and 300.0 <= mw <= 450.0: d["mw300_450_dual"].append(rr)

    rep = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "median_spearman_vs_s56": {k: round(float(np.median(v)), 4) for k, v in rhos.items() if v},
        "mrr25": {m: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for m, d in mrrs.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(rep, indent=2), flush=True)
    (OUT_DIR / f"{args.tag}_p0_37_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
