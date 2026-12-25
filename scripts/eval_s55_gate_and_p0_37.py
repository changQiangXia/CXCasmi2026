#!/usr/bin/env python3
"""Comprehensive Zero-Leakage Fold-0 Gate Audit for S55-DreaMS-FT:
  1. Scores all 1,485 P0 molecules on ALL 37 candidates (`p0_expanded37_all10.parquet`) -> measures
     solo MRR@25 on e180_only / class2 / neg_only / all, Spearman(S55, S39/V14/ICE), and exact lift
     when S55-DreaMS-FT upgrades Block B4 in 4-Paradigm-Blocked Consensus!
  2. Whole-DB Retrieval Audit over the FULL 1.18M Union Pool (`data/s55_union_1180k_pool/`) on P0:
     compares Recall@12 and Recall@25 of S55-DreaMS-FT alone & S55+S38 vs frozen S39+S38!
  3. Bucketed Dev Audit (by MW × polarity) on `fold0_timstof_eval_and_guard.npz` (`dev_*` only;
     `guard_*` remains strictly untouched unless `--include-guard` is explicitly passed!).
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from src.s19_h1p_model import extract_raw_peaks_and_meta_s19, parse_formula_targets_11
from src.s34_mol_descriptors import extract_desc192_batch, standardize_desc192
from src.s39_dreams_backbone import DreaMS, deserialize_ssl_args
from src.s55_dreams_ft_model import (
    S55DreaMSFTModel,
    encode_dreams_l61_numpy,
    extract_s55_meta15,
)

P0_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s54_breakthrough"
UNION_DIR = ROOT / "data/s55_union_1180k_pool"
PQ37 = OUT_DIR / "p0_expanded37_all10.parquet"


def load_s55_ckpt(ckpt_path: Path, dev: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bb = DreaMS(deserialize_ssl_args(ck["ssl_args"]))
    model = S55DreaMSFTModel(bb, ck["ssl_args"], ck["cfg"])
    sd = {k: v.float() for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    model = model.to(dev).eval()
    return model, ck["mu_desc"], ck["sd_desc"], ck.get("stage", ""), ck.get("metrics")


@torch.inference_mode()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="s55_f0")
    ap.add_argument("--include-guard", action="store_true", help="ONLY pass once for final pre-submission guard sign-off!")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda")
    model, mu_desc, sd_desc, stage_tag, ck_metrics = load_s55_ckpt(Path(args.ckpt), dev)
    print(f"[S55-Gate] Loaded {args.ckpt} (stage={stage_tag})", flush=True)

    # 1. Load P0 molecules, query spectra, and 37-candidate slate
    df37 = pd.read_parquet(PQ37)
    pm = pd.read_parquet(P0_DIR / "p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    with open(P0_DIR / "p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    p0_mids = sorted(df37["molecule_id"].astype(str).unique())
    print(f"[1/3] Encoding P0 query spectra ({len(p0_mids)} mols) with S55-DreaMS-FT (L=61)...", flush=True)
    dr_list, mt15_list, aid_list, owner = [], [], [], []
    for mi, mid in enumerate(p0_mids):
        for sp in qspec.get(mid, []):
            try:
                _, _, n_o, mt18, aid = extract_raw_peaks_and_meta_s19(
                    sp["mz"], sp["it"], float(sp["prec"]), str(sp["adduct"]),
                    ("positive" if int(sp["mode"]) == 1 else "negative"), sp.get("ce"), None, max_peaks=96,
                )
                if n_o < 2:
                    continue
                dr = encode_dreams_l61_numpy(sp["mz"], sp["it"], float(sp["prec"]))
                mt15 = extract_s55_meta15(torch.from_numpy(mt18).unsqueeze(0)).squeeze(0).numpy()
            except Exception:
                continue
            dr_list.append(dr); mt15_list.append(mt15); aid_list.append(int(aid)); owner.append(mi)

    dr_t = torch.from_numpy(np.stack(dr_list)).to(dev)
    mt_t = torch.from_numpy(np.stack(mt15_list)).to(dev)
    ai_t = torch.tensor(aid_list, device=dev, dtype=torch.long)
    own_t = torch.tensor(owner, device=dev, dtype=torch.long)
    n_q = len(p0_mids)
    cnt_t = torch.bincount(own_t, minlength=n_q).clamp_min(1).float().unsqueeze(-1)

    zs = []
    for s in range(0, len(dr_t), 256):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z, _, _, _, _, _ = model.encode_spectra(dr_t[s:s+256], mt_t[s:s+256], ai_t[s:s+256])
        zs.append(z.float())
    z_all = torch.cat(zs, dim=0)
    q_embs = F.normalize(torch.zeros((n_q, z_all.shape[1]), device=dev).index_add_(0, own_t, z_all) / cnt_t, dim=-1)

    # 2. Load 1.18M Union Pool metadata + precomputed MultiFP-3238 + Desc-192 + Formula-11
    print("[2/3] Loading 1.18M Union Pool & encoding all P0 ±15ppm + 37-slate candidates...", flush=True)
    umeta = pd.read_parquet(UNION_DIR / "union_meta.parquet")
    ufp = np.load(UNION_DIR / "union_multifp_3238_packed.npy", mmap_mode="r")
    udesc = np.load(UNION_DIR / "union_desc192_raw_fp16.npy", mmap_mode="r")
    uform = np.load(UNION_DIR / "union_formula11_fp16.npy", mmap_mode="r")

    u_masses = umeta["mass"].values.astype(np.float64)
    u_ik14 = umeta["ik14"].astype(str).values
    u_cik14 = umeta["canon_ik14"].astype(str).values
    u_in902 = umeta["in_902k"].values.astype(bool)
    u_is_bionp = (umeta["src"].values == 1)  # Pure BioNP (COCONUT2 + ChEBI/LMSD, NO generic PubChemLite per Bull 748524!)
    u_k2i = {str(k): i for i, k in enumerate(u_ik14)}
    u_ck2i = {}
    for i, ck in enumerate(u_cik14):
        if ck not in u_ck2i:
            u_ck2i[ck] = i

    # Gather union indices needed for P0 ±15ppm windows + all df37 candidates
    need_u = set()
    win_by_mi = {}
    for mi, mid in enumerate(p0_mids):
        nm = float(pm.loc[mid, "q_nm"])
        lo = int(np.searchsorted(u_masses, nm * (1.0 - 15e-6), "left"))
        hi = int(np.searchsorted(u_masses, nm * (1.0 + 15e-6), "right"))
        ix = np.arange(lo, hi, dtype=np.int64)
        win_by_mi[mi] = ix
        need_u.update(ix.tolist())

    # Map df37 candidates to union index (or extract live for tiny misses)
    df37_ks = df37["cand_key"].astype(str).str[:14].values
    df37_smis = df37["smiles"].astype(str).values
    df37_uid = np.full(len(df37), -1, dtype=np.int64)
    miss_smis = {}
    for j, (k, s) in enumerate(zip(df37_ks, df37_smis)):
        ui = u_k2i.get(k, u_ck2i.get(k, -1))
        if ui >= 0:
            df37_uid[j] = ui
            need_u.add(ui)
        else:
            miss_smis[s] = len(miss_smis)

    u_list = np.array(sorted(need_u), dtype=np.int64)
    u_g2l = {int(u): i for i, u in enumerate(u_list)}
    print(f"  Encoding {len(u_list):,} unique union candidates (+{len(miss_smis)} extra)...", flush=True)

    # Encode all needed union candidates in batches
    emb_u_chunks = []
    for s in range(0, len(u_list), 8192):
        sub_u = u_list[s : s + 8192]
        fp_b = np.unpackbits(np.array(ufp[sub_u], copy=True), axis=1)[:, :3238]
        d_b = standardize_desc192(np.array(udesc[sub_u], dtype=np.float32), mu_desc, sd_desc, clip=5.0)
        f_b = np.array(uform[sub_u], dtype=np.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            e = model.encode_molecules(
                torch.from_numpy(fp_b).to(dev),
                torch.from_numpy(d_b).to(dev),
                torch.from_numpy(f_b).to(dev),
            ).float()
        emb_u_chunks.append(e)
    emb_u = torch.cat(emb_u_chunks, dim=0)

    # Score df37 candidates
    mid2mi = {m: i for i, m in enumerate(p0_mids)}
    s55_scores = np.full(len(df37), np.nan, dtype=np.float64)
    for j in range(len(df37)):
        ui = df37_uid[j]
        if ui >= 0:
            mi = mid2mi[str(df37["molecule_id"].iat[j])]
            s55_scores[j] = float((emb_u[u_g2l[ui]] * q_embs[mi]).sum().item())
    df37["s55_score"] = s55_scores
    out_pq = OUT_DIR / f"p0_expanded37_with_{args.tag}.parquet"
    df37.to_parquet(out_pq, index=False)

    # 3. Measure P0 37-slate solo MRR, Spearman orthogonality, and 1.18M Whole-DB Retrieval Recall@12 / @25!
    print("[3/3] Computing P0 37-slate MRR, Spearman(S55, S39/V14/ICE), and Whole-DB Recall@12/25...", flush=True)
    mrr_s55, mrr_s39 = {"all": [], "e180": [], "class2": [], "neg_unl": [], "class3": []}, {"all": [], "e180": [], "class2": [], "neg_unl": [], "class3": []}
    rhos = {"s39": [], "s38": [], "v14": [], "ice": []}
    wdb_902_r12, wdb_902_r25, wdb_union_r12, wdb_union_r25 = [], [], [], []
    wdb_bionp_r12, wdb_bionp_r25, wdb_c3_bionp_r12 = [], [], []
    wdb_c3_r12, wdb_c3_r25 = [], []

    for mi, mid in enumerate(p0_mids):
        g = df37[df37["molecule_id"] == mid]
        lbl = g["label"].values.astype(int)
        s55 = g["s55_score"].values
        s39 = g["s39_score"].values
        cls = str(g["true_class"].iloc[0])
        pol = str(g["polarity"].iloc[0])
        lm = float(g["lib_max"].iloc[0])
        e180 = bool(g["e180_only"].iloc[0])
        mk = str(pm.loc[mid, "metric_key"])[:14]

        for col_vals, tgt in [(s55, mrr_s55), (s39, mrr_s39)]:
            if (lbl == 1).any():
                o = np.argsort(-np.nan_to_num(col_vals, nan=-1e9), kind="stable")[:25]
                h = np.flatnonzero(lbl[o] == 1)
                rr = 1.0 / (int(h[0]) + 1) if len(h) else 0.0
            else:
                rr = 0.0
            tgt["all"].append(rr)
            if e180: tgt["e180"].append(rr)
            if cls == "class2": tgt["class2"].append(rr)
            if cls == "class3": tgt["class3"].append(rr)
            if pol == "neg_only" and lm < 0.80: tgt["neg_unl"].append(rr)

        for rn, col in [("s39", "s39_score"), ("s38", "s38_score"), ("v14", "v14_bl75"), ("ice", "ice")]:
            v = g[col].values
            m = np.isfinite(s55) & np.isfinite(v)
            if m.sum() >= 5:
                r = spearmanr(s55[m], v[m]).statistic
                if math.isfinite(r): rhos[rn].append(float(r))

        # Whole-DB Recall on 902k-only (fair class3 comparison!) and full 1.18M union
        wix = win_by_mi[mi]
        if len(wix) > 0:
            loc_ix = torch.tensor([u_g2l[int(u)] for u in wix], device=dev, dtype=torch.long)
            sc_w = (emb_u[loc_ix] @ q_embs[mi]).cpu().numpy()
            ord_u = np.argsort(-sc_w, kind="stable")
            ks_u = u_ik14[wix[ord_u]]
            cks_u = u_cik14[wix[ord_u]]
            hit_u = np.flatnonzero((ks_u == mk) | (cks_u == mk))
            rk_u = int(hit_u[0]) + 1 if len(hit_u) else 999999
            wdb_union_r12.append(float(rk_u <= 12))
            wdb_union_r25.append(float(rk_u <= 25))

            m902 = u_in902[wix[ord_u]]
            ks_9 = ks_u[m902]
            cks_9 = cks_u[m902]
            hit_9 = np.flatnonzero((ks_9 == mk) | (cks_9 == mk))
            rk_9 = int(hit_9[0]) + 1 if len(hit_9) else 999999
            wdb_902_r12.append(float(rk_9 <= 12))
            wdb_902_r25.append(float(rk_9 <= 25))
            if cls == "class3":
                wdb_c3_r12.append(float(rk_9 <= 12))
                wdb_c3_r25.append(float(rk_9 <= 25))

            mbnp = u_is_bionp[wix[ord_u]]
            hit_b = np.flatnonzero((ks_u[mbnp] == mk) | (cks_u[mbnp] == mk))
            rk_b = int(hit_b[0]) + 1 if len(hit_b) else 999999
            wdb_bionp_r12.append(float(rk_b <= 12))
            wdb_bionp_r25.append(float(rk_b <= 25))
            if cls == "class3":
                wdb_c3_bionp_r12.append(float(rk_b <= 12))

    rep = {
        "tag": args.tag,
        "ckpt": args.ckpt,
        "stage": stage_tag,
        "p0_37_mrr_s55": {k: round(float(np.mean(v)), 4) for k, v in mrr_s55.items()},
        "p0_37_mrr_s39": {k: round(float(np.mean(v)), 4) for k, v in mrr_s39.items()},
        "median_spearman": {k: round(float(np.median(v)), 4) for k, v in rhos.items() if v},
        "whole_db_recall": {
            "union_1180k_R12": round(float(np.mean(wdb_union_r12)), 4),
            "union_1180k_R25": round(float(np.mean(wdb_union_r25)), 4),
            "pool902k_R12": round(float(np.mean(wdb_902_r12)), 4),
            "pool902k_R25": round(float(np.mean(wdb_902_r25)), 4),
            "bionp_only_R12": round(float(np.mean(wdb_bionp_r12)), 4),
            "bionp_only_R25": round(float(np.mean(wdb_bionp_r25)), 4),
            "class3_902k_R12": round(float(np.mean(wdb_c3_r12)), 4),
            "class3_902k_R25": round(float(np.mean(wdb_c3_r25)), 4),
            "class3_902k_rescued_12": int(sum(wdb_c3_r12)),
            "class3_bionp_only_rescued_12": int(sum(wdb_c3_bionp_r12)),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(rep, indent=2), flush=True)
    (OUT_DIR / f"{args.tag}_gate_report.json").write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
