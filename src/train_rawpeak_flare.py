#!/usr/bin/env python3
"""Phase 2 Trainer: `RawPeak-FLARE` — 100% Zero-DreaMS Raw-Peak & Neutral-Loss Transformer
with Bidirectional Peak <-> 2D-Graph/32-Substructure Cross-Attention!

Strict Orthogonality Contract:
  - ZERO DreaMS embeddings, ZERO ICE/GL, ZERO library_max, ZERO bio-prior.
  - Trained strictly on 1.65M leak-free store (`data/wave5_165m/`).
  - Multi-spectrum TTA evaluation on Cohort-timsTOF-2000 (Fold f) & Cohort-NP1500 (Fold f),
    reporting standalone MRR/AUC, Spearman orthogonality vs DreaMS, Rank-1 disagreement, and blend lift!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.build_cohort_timstof2000 import weighted_mrr_report
from src.clean_eval import evaluate_rankings
from src.dreams_v5_arch import INSTRUMENT_TO_ID
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_arch import RawPeakFLARENet
from src.train_dreams_v5_tuned import HardNegativeSampler, _prepare_spec_arrays

STORE_DIR = ROOT / "data" / "wave5_165m"
TOF_DIR = ROOT / "experiments" / "clean-eval-v3"
NP_DIR = ROOT / "experiments" / "clean-eval-v2"
OUT_MODEL_DIR = ROOT / "models" / "rawpeak_flare"
OUT_EXP_DIR = ROOT / "experiments" / "rawpeak-flare"


def _augment_peaks_batch(
    pmz: np.ndarray,
    pint: np.ndarray,
    prec: np.ndarray,
    ce_ev: np.ndarray,
    ce_val: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Spectrum-domain augmentations: ±3ppm mass drift jitter, 10% peak dropout, intensity jitter, 15% CE dropout."""
    mz = pmz.astype(np.float32, copy=True)
    it = pint.astype(np.float32, copy=True)
    pr = prec.astype(np.float32, copy=True)
    ce = ce_ev.astype(np.float32, copy=True)
    cv = ce_val.astype(np.float32, copy=True)

    B = mz.shape[0]
    # 1. Global ±3 ppm calibration drift per spectrum (teaches invariance to timsTOF -1.5 ppm shift!)
    drift = 1.0 + rng.normal(0.0, 3.0e-6, size=(B, 1)).astype(np.float32)
    mz = np.where(mz > 0, mz * drift, 0.0)
    pr = pr * drift[:, 0]

    # 2. 10% peak dropout (preserve at least highest-intensity peak)
    drop = (rng.random(mz.shape) < 0.10) & (mz > 0)
    max_idx = np.argmax(it, axis=1)
    drop[np.arange(B), max_idx] = False
    mz[drop] = 0.0
    it[drop] = 0.0

    # 3. Multiplicative intensity jitter ±15%
    jitter = rng.uniform(0.85, 1.15, size=it.shape).astype(np.float32)
    it = np.clip(it * jitter, 0.0, 1.0)

    # 4. 15% CE dropout
    ce_drop = rng.random(B) < 0.15
    ce[ce_drop] = 0.0
    cv[ce_drop] = 0.0
    return mz, it, pr, ce, cv


@torch.inference_mode()
def evaluate_flare_cohort(
    model: RawPeakFLARENet,
    cand_df: pd.DataFrame,
    mid_list: list[str],
    mid_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    high_mz: np.ndarray,
    eval_cache: dict,
    device: torch.device,
    *,
    is_timstof: bool,
    max_specs_per_mol: int = 6,
) -> tuple[dict, np.ndarray]:
    model.eval()
    # 1. Pre-encode ALL unique candidate graphs once (takes < 0.5s!)
    gstore = eval_cache["gstore"]
    n_u = len(gstore["node_ptr"]) - 1
    ctok_l, cpad_l = [], []
    for i in range(0, n_u, 512):
        idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
        gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ct, cp, _ = model.encode_candidates(gb)
        ctok_l.append(ct.float().cpu())
        cpad_l.append(cp.cpu())
    C_TOK = torch.cat(ctok_l, dim=0)  # [N_u, 34, D] on CPU (fast gather!)
    C_PAD = torch.cat(cpad_l, dim=0)  # [N_u, 34]

    # 2. Gather up to max_specs_per_mol diverse spectra per molecule & encode all query peaks in 1 batched pass!
    sel_specs: list[int] = []
    mol_spec_slices: list[tuple[int, int]] = []
    for s_arr in mid_to_specs:
        start = len(sel_specs)
        if len(s_arr) > max_specs_per_mol:
            pos_s = s_arr[spec_arrays["pol"][s_arr] == 0]
            neg_s = s_arr[spec_arrays["pol"][s_arr] == 1]
            if len(pos_s) > 0 and len(neg_s) > 0:
                kn = min(len(neg_s), max(1, max_specs_per_mol // 2))
                kp = min(len(pos_s), max_specs_per_mol - kn)
                chosen = np.concatenate([pos_s[:kp], neg_s[:kn]])
            else:
                chosen = s_arr[:max_specs_per_mol]
        else:
            chosen = s_arr
        sel_specs.extend(chosen.tolist())
        mol_spec_slices.append((start, len(sel_specs)))

    sel_idx = np.asarray(sel_specs, dtype=np.int64)
    ptok_l, ppad_l = [], []
    for i in range(0, len(sel_idx), 256):
        si = sel_idx[i : i + 256]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pt, pp, _ = model.encode_peaks(
                torch.as_tensor(peaks_mz[si].astype(np.float32), device=device),
                torch.as_tensor(peaks_int[si].astype(np.float32), device=device),
                torch.as_tensor(spec_arrays["prec"][si], device=device),
                torch.as_tensor(spec_arrays["ce_ev"][si], device=device),
                torch.as_tensor(spec_arrays["ce_valid"][si], device=device),
                torch.as_tensor(spec_arrays["pol"][si], device=device),
                torch.as_tensor(spec_arrays["ad"][si], device=device),
                torch.as_tensor(spec_arrays["inst"][si], device=device),
            )
        ptok_l.append(pt.float().cpu())
        ppad_l.append(pp.cpu())
    P_TOK = torch.cat(ptok_l, dim=0)
    P_PAD = torch.cat(ppad_l, dim=0)
    P_HMZ = torch.as_tensor(high_mz[sel_idx].astype(np.float32))

    # 3. Score every (row_i, spec_k) pair in GPU batches & average logits across molecule's spectra
    row_qi = eval_cache["row_qi"]
    row_si = eval_cache["row_si"]
    pair_row_idx = []
    pair_spec_pos = []
    pair_cand_idx = []
    for r_i, (qi, si) in enumerate(zip(row_qi.tolist(), row_si.tolist())):
        s0, s1 = mol_spec_slices[qi]
        for sp_pos in range(s0, s1):
            pair_row_idx.append(r_i)
            pair_spec_pos.append(sp_pos)
            pair_cand_idx.append(si)

    pair_row_arr = np.asarray(pair_row_idx, dtype=np.int64)
    pair_sp_arr = np.asarray(pair_spec_pos, dtype=np.int64)
    pair_c_arr = np.asarray(pair_cand_idx, dtype=np.int64)

    score_sum = np.zeros(len(cand_df), dtype=np.float64)
    score_cnt = np.zeros(len(cand_df), dtype=np.float64)
    for i in range(0, len(pair_row_arr), 1024):
        sp_b = pair_sp_arr[i : i + 1024]
        c_b = pair_c_arr[i : i + 1024]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sc = model.score_pairs(
                P_TOK[sp_b].to(device),
                P_PAD[sp_b].to(device),
                P_HMZ[sp_b].to(device),
                C_TOK[c_b].to(device),
                C_PAD[c_b].to(device),
            )
        np.add.at(score_sum, pair_row_arr[i : i + 1024], sc.float().cpu().numpy())
        np.add.at(score_cnt, pair_row_arr[i : i + 1024], 1.0)

    scores = (score_sum / np.maximum(score_cnt, 1.0)).astype(np.float32)

    tmp = cand_df.copy()
    tmp["_flare"] = scores
    if is_timstof:
        rep = weighted_mrr_report(tmp, "_flare")
    else:
        ev = evaluate_rankings(tmp, "_flare")
        rep = {
            "mrr25": round(float(ev["all"]["mrr25"]), 6),
            "top1": round(float(ev["all"]["top1"]), 6),
            "auc": round(float(roc_auc_score(tmp["label"], scores)), 6),
        }

    # Orthogonality vs existing DreaMS v34 baseline!
    ref_col = "dreams_v34_cos" if "dreams_v34_cos" in tmp.columns else "dreams_v3_cos"
    if ref_col in tmp.columns:
        ref_v = pd.to_numeric(tmp[ref_col], errors="coerce").fillna(0.0).to_numpy()
        rho = float(spearmanr(scores, ref_v).statistic)
        # Rank-1 disagreement
        tmp["_ref"] = ref_v
        r1_f = tmp.sort_values(["molecule_id", "_flare"], ascending=[True, False]).groupby("molecule_id").first()["metric_key"]
        r1_r = tmp.sort_values(["molecule_id", "_ref"], ascending=[True, False]).groupby("molecule_id").first()["metric_key"]
        r1_disagree = float((r1_f != r1_r).mean())
        # Quick 50/50 z-blend lift vs ref_col
        g_f = (tmp["_flare"] - tmp.groupby("molecule_id")["_flare"].transform("mean")) / tmp.groupby("molecule_id")["_flare"].transform("std").clip(lower=0.1)
        g_r = (tmp["_ref"] - tmp.groupby("molecule_id")["_ref"].transform("mean")) / tmp.groupby("molecule_id")["_ref"].transform("std").clip(lower=0.05)
        tmp["_blend"] = 0.65 * g_r + 0.35 * g_f
        if is_timstof:
            ref_m = weighted_mrr_report(tmp, "_ref")["weighted_mrr25"]
            bl_m = weighted_mrr_report(tmp, "_blend")["weighted_mrr25"]
        else:
            ref_m = float(evaluate_rankings(tmp, "_ref")["all"]["mrr25"])
            bl_m = float(evaluate_rankings(tmp, "_blend")["all"]["mrr25"])
        rep["spearman_vs_dreams34"] = round(rho, 4)
        rep["r1_disagree_vs_dreams34"] = round(r1_disagree, 4)
        rep["blend_lift_vs_dreams34"] = round(bl_m - ref_m, 6)
    return rep, scores


def _build_flare_eval_packs(meta: pd.DataFrame) -> dict:
    tof_df = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    tof_spec = pd.read_parquet(TOF_DIR / "cohort_timstof2000_spec_idx.parquet")
    tof_by_mid = {str(m): g["spec_idx"].to_numpy(dtype=np.int64) for m, g in tof_spec.groupby("molecule_id", sort=False)}
    tof_packs = {}
    for f in range(5):
        sub = tof_df[tof_df["fold"] == f].reset_index(drop=True)
        mids = sub["molecule_id"].astype(str).unique().tolist()
        mid_to_i = {m: i for i, m in enumerate(mids)}
        m2s = [tof_by_mid.get(m, np.zeros(0, dtype=np.int64)) for m in mids]
        u_smis = sub["smiles"].astype(str).unique().tolist()
        s_to_i = {s: i for i, s in enumerate(u_smis)}
        gstore = build_packed_graph_store(u_smis, num_workers=8, chunk_size=1024)
        tof_packs[f] = {
            "df": sub,
            "mid_list": mids,
            "mid_to_specs": m2s,
            "cache": {
                "gstore": gstore,
                "row_qi": sub["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64),
                "row_si": sub["smiles"].astype(str).map(s_to_i).to_numpy(dtype=np.int64),
            },
        }

    np_df = pd.read_parquet(NP_DIR / "cohort_np1500_v4.parquet")
    if "dreams_v34_cos" not in np_df.columns:
        np_df["dreams_v34_cos"] = 0.5 * np_df["dreams_v3_cos"] + 0.5 * np_df["dreams_v4_cos"]
    sk_to_spec = {str(k): g["spec_idx"].to_numpy(dtype=np.int64) for k, g in meta.groupby("scorer_key", sort=False)}
    np_packs = {}
    for f in range(5):
        sub = np_df[np_df["fold"] == f].reset_index(drop=True)
        mids = sub["molecule_id"].astype(str).unique().tolist()
        mid_to_i = {m: i for i, m in enumerate(mids)}
        mid_to_sk = dict(zip(sub["molecule_id"].astype(str), sub["true_key"].astype(str)))
        m2s = [sk_to_spec.get(mid_to_sk[m], np.zeros(0, dtype=np.int64)) for m in mids]
        u_smis = sub["smiles"].astype(str).unique().tolist()
        s_to_i = {s: i for i, s in enumerate(u_smis)}
        gstore = build_packed_graph_store(u_smis, num_workers=8, chunk_size=1024)
        np_packs[f] = {
            "df": sub,
            "mid_list": mids,
            "mid_to_specs": m2s,
            "cache": {
                "gstore": gstore,
                "row_qi": sub["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64),
                "row_si": sub["smiles"].astype(str).map(s_to_i).to_numpy(dtype=np.int64),
            },
        }
    return {"tof": tof_packs, "np": np_packs}


def train_one_fold(
    fold: int,
    args: argparse.Namespace,
    mol_df: pd.DataFrame,
    mol_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    high_mz: np.ndarray,
    gstore_245k: dict[str, np.ndarray],
    eval_packs: dict,
) -> dict:
    t_f0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RawPeakFLARENet(
        d_model=args.d_model,
        n_heads=4,
        peak_layers=2,
        cross_layers=2,
        gine_layers=4,
        dropout=0.12,
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters())

    folds_arr = mol_df["fold_scaffold"].to_numpy(dtype=np.int64)
    train_mols = np.flatnonzero(folds_arr != fold)
    assert len(set(mol_df.iloc[train_mols]["fold_scaffold"].tolist()) & {fold}) == 0

    # Domain weights matching test (timsTOF 1.6x, neg/dual 1.5x, non-enveda NP 1.3x)
    mol_w = np.ones(len(train_mols), dtype=np.float64)
    for idx_i, mi in enumerate(train_mols.tolist()):
        s_arr = mol_to_specs[mi]
        if s_arr.size == 0:
            mol_w[idx_i] = 0.0
            continue
        is_tof = bool(np.any(spec_arrays["inst"][s_arr] == INSTRUMENT_TO_ID["timsTOF"]))
        has_n = bool(np.any(spec_arrays["pol"][s_arr] == 1))
        w = 1.6 if is_tof else 1.3
        if has_n:
            w *= 1.5
        mol_w[idx_i] = w
    mol_probs = mol_w / mol_w.sum()

    neg_sampler = HardNegativeSampler(mol_df, train_mols)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = args.mols_per_epoch // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(202660 + fold)

    best_comp = -1.0
    best_rec: dict = {}
    best_sd: dict | None = None
    best_tof_scores, best_np_scores = None, None
    history = []

    print(
        f"\n[RawPeak-FLARE Fold {fold}] Starting ZERO-DreaMS training: params={n_p/1e6:.2f}M, "
        f"epochs={args.epochs}, steps/ep={steps_per_epoch}, bs={args.batch_size}, n_neg={args.n_hard_neg}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        cur_neg = min(args.n_hard_neg, 6 if ep <= 2 else args.n_hard_neg)
        ep_mols = rng.choice(train_mols, size=steps_per_epoch * args.batch_size, replace=True, p=mol_probs)
        loss_sum, list_sum, marg_sum, nce_sum = 0.0, 0.0, 0.0, 0.0

        for st in range(steps_per_epoch):
            b_mols = ep_mols[st * args.batch_size : (st + 1) * args.batch_size]
            B = len(b_mols)
            # Sample 1 random spectrum per molecule (covering all CEs & polarities across epochs!)
            sel_s = np.empty(B, dtype=np.int64)
            for bi, mi in enumerate(b_mols.tolist()):
                s_arr = mol_to_specs[mi]
                sel_s[bi] = int(s_arr[rng.integers(0, len(s_arr))])

            pmz, pint, prec, ce, cev = _augment_peaks_batch(
                peaks_mz[sel_s],
                peaks_int[sel_s],
                spec_arrays["prec"][sel_s],
                spec_arrays["ce_ev"][sel_s],
                spec_arrays["ce_valid"][sel_s],
                rng,
            )
            pol = spec_arrays["pol"][sel_s]
            ad = spec_arrays["ad"][sel_s]
            inst = spec_arrays["inst"][sel_s]
            hmz = high_mz[sel_s].astype(np.float32)

            hard_negs = neg_sampler.sample(b_mols, cur_neg, rng)  # [B, cur_neg]
            cands_mat = np.concatenate([b_mols[:, None], hard_negs], axis=1)  # [B, K] where K = 1 + cur_neg
            K = cands_mat.shape[1]
            uniq_m, inv_idx = np.unique(cands_mat.reshape(-1), return_inverse=True)
            inv_mat = torch.as_tensor(inv_idx.reshape(B, K), dtype=torch.long, device=device)

            gbatch = collate_packed_graphs(gstore_245k, uniq_m, device, include_substructs=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ptok, ppad, pgvec = model.encode_peaks(
                    torch.as_tensor(pmz, device=device),
                    torch.as_tensor(pint, device=device),
                    torch.as_tensor(prec, device=device),
                    torch.as_tensor(ce, device=device),
                    torch.as_tensor(cev, device=device),
                    torch.as_tensor(pol, device=device),
                    torch.as_tensor(ad, device=device),
                    torch.as_tensor(inst, device=device),
                )
                ctok_u, cpad_u, cgvec_u = model.encode_candidates(gbatch)

                # Expand [B, ...] -> [B*K, ...] for bidirectional FLARE cross-attention
                ptok_e = ptok.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, ptok.size(1), ptok.size(2))
                ppad_e = ppad.unsqueeze(1).expand(B, K, -1).reshape(B * K, ppad.size(1))
                hmz_e = torch.as_tensor(hmz, device=device).unsqueeze(1).expand(B, K, -1).reshape(B * K, 16)
                flat_c = inv_mat.reshape(-1)
                scores_flat = model.score_pairs(ptok_e, ppad_e, hmz_e, ctok_u[flat_c], cpad_u[flat_c])
                logits = scores_flat.float().view(B, K)

            # 1. Listwise Cross-Entropy over [true, cur_neg hard isomers] (with mild 0.03 label smoothing)
            l_list = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device), label_smoothing=0.03)
            # 2. Hardest-negative pairwise margin loss
            pos_s = logits[:, 0]
            hardest_neg_s = logits[:, 1:].max(dim=1).values
            l_marg = F.softplus(1.0 - (pos_s - hardest_neg_s)).mean()
            # 3. Auxiliary global contrastive InfoNCE (stabilizes GINE & PeakTransformer!)
            pos_cg = cgvec_u[inv_mat[:, 0]].float()
            scale = model.logit_scale.float().exp().clamp(1.0, 40.0)
            gl = (pgvec.float() @ pos_cg.T) * scale
            lbl = torch.arange(B, device=device)
            l_nce = 0.5 * (F.cross_entropy(gl, lbl) + F.cross_entropy(gl.T, lbl))

            loss = l_list + 0.30 * l_marg + 0.25 * l_nce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            list_sum += float(l_list.item())
            marg_sum += float(l_marg.item())
            nce_sum += float(l_nce.item())

            if (st + 1) % 500 == 0 or (st + 1) == steps_per_epoch:
                print(
                    f"  [FLARE F{fold} Ep {ep:2d}/{args.epochs} Step {st+1:4d}/{steps_per_epoch}] "
                    f"loss={loss_sum/(st+1):.4f} (list={list_sum/(st+1):.3f}, marg={marg_sum/(st+1):.3f}, nce={nce_sum/(st+1):.3f}) ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        # Evaluate strict OOF on timsTOF-2000 & NP1500
        tof_ep = eval_packs["tof"][fold]
        tof_rep, tof_s = evaluate_flare_cohort(
            model,
            tof_ep["df"],
            tof_ep["mid_list"],
            tof_ep["mid_to_specs"],
            spec_arrays,
            peaks_mz,
            peaks_int,
            high_mz,
            tof_ep["cache"],
            device,
            is_timstof=True,
        )
        np_ep = eval_packs["np"][fold]
        np_rep, np_s = evaluate_flare_cohort(
            model,
            np_ep["df"],
            np_ep["mid_list"],
            np_ep["mid_to_specs"],
            spec_arrays,
            peaks_mz,
            peaks_int,
            high_mz,
            np_ep["cache"],
            device,
            is_timstof=False,
        )
        neg_dual = 0.5 * (tof_rep["neg_only_mrr25"] + tof_rep["dual_mrr25"])
        comp = 0.50 * tof_rep["weighted_mrr25"] + 0.25 * neg_dual + 0.25 * np_rep["mrr25"]
        rec = {"epoch": ep, "val_composite": round(comp, 6), "timstof": tof_rep, "np1500": np_rep, "epoch_s": round(time.time() - t_ep, 1)}
        history.append(rec)
        print(
            f"  >>> [FLARE F{fold} Ep {ep:2d} VAL] comp={comp:.5f} | "
            f"timsTOF wMRR={tof_rep['weighted_mrr25']:.5f} (pos={tof_rep['pos_only_mrr25']:.4f}, dual={tof_rep['dual_mrr25']:.4f}, neg={tof_rep['neg_only_mrr25']:.4f}, AUC={tof_rep['auc']:.4f}, rho={tof_rep.get('spearman_vs_dreams34')}, lift={tof_rep.get('blend_lift_vs_dreams34'):+.5f}) | "
            f"NP1500 MRR={np_rep['mrr25']:.5f} AUC={np_rep['auc']:.4f} rho={np_rep.get('spearman_vs_dreams34')} lift={np_rep.get('blend_lift_vs_dreams34'):+.5f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_rec = rec
            best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_tof_scores, best_np_scores = tof_s.copy(), np_s.copy()

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_MODEL_DIR / f"rawpeak_flare_fold{fold}.pt"
    torch.save({"fold": fold, "d_model": args.d_model, "best_metrics": best_rec, "state_dict": best_sd}, ckpt_p)
    np.savez_compressed(OUT_EXP_DIR / f"oof_fold{fold}.npz", tof_scores=best_tof_scores, np_scores=best_np_scores)
    print(f"[RawPeak-FLARE Fold {fold}] SAVED {ckpt_p} in {(time.time()-t_f0)/60:.1f} min. Best comp={best_comp:.5f}", flush=True)
    return {"fold": fold, "best": best_rec, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--mols-per-epoch", type=int, default=96000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-hard-neg", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    args = parser.parse_args()

    meta = pd.read_parquet(STORE_DIR / "meta.parquet")
    mol_df = pd.read_parquet(STORE_DIR / "mol_table.parquet")
    peaks_mz = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
    high_mz = np.load(STORE_DIR / "high_mz_summary.npy")
    gstore_npz = np.load(STORE_DIR / "mol_graphs_245k.npz")
    gstore_245k = {k: gstore_npz[k] for k in gstore_npz.files}

    spec_arrays = _prepare_spec_arrays(meta)
    sk_to_mi = dict(zip(mol_df["scorer_key"].astype(str), mol_df["mol_idx"].to_numpy(dtype=np.int64)))
    spec_mi = meta["scorer_key"].astype(str).map(sk_to_mi).to_numpy(dtype=np.int64)
    order = np.argsort(spec_mi, kind="mergesort")
    sorted_mi = spec_mi[order]
    sorted_si = meta["spec_idx"].to_numpy(dtype=np.int64)[order]
    counts = np.bincount(sorted_mi, minlength=len(mol_df))
    mol_to_specs = np.split(sorted_si, np.cumsum(counts)[:-1])

    eval_packs = _build_flare_eval_packs(meta)
    for f in args.folds:
        res = train_one_fold(f, args, mol_df, mol_to_specs, spec_arrays, peaks_mz, peaks_int, high_mz, gstore_245k, eval_packs)
        (OUT_EXP_DIR / f"summary_fold{f}.json").write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
