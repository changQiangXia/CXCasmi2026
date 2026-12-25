#!/usr/bin/env python3
"""Wave-6 Main P0 Trainer: `RawPeak-FLARE-v2-Large` on ALL 2.54M Clean Real Spectra!

Combines:
  - `data/wave5_165m/` (1,650,790 spectra, 244,908 mols; `source_id=0` timsTOF, `source_id=1` other internal)
  - `data/wave6_extra_real/` (894,168 brand-new real experimental spectra: 788k train.parquet NP + 105k MassBank,
    0% NIST, 0% synthetic-library trap, 0 overlap with Cohort B / timsTOF-2000 / NP1500!)

Anti-Distribution-Shift Protocol (Antigravity x Codex):
  1. Strict fixed per-batch sampling mixture:
       - `65%` internal `timsTOF` (`source_id=0`)
       - `20%` internal other instruments (`source_id=1`)
       - `15%` extra real experimental NP + MassBank (`source_id=2, 3`)
     with `1.6x` negative-mode upweighting inside each bucket.
  2. FiLM domain conditioning with `12%` source_id & instrument_id dropout during training;
     at validation/test inference ALWAYS locked to `source_id=0 (internal_timstof)`!
  3. Model selection STRICTLY on target cohorts (`Cohort-timsTOF-2000` + `Cohort-NP1500`, ZERO external val!).
  4. Exponential Moving Average (`EMA`, decay=0.997) evaluated alongside raw weights for smoother generalization!
"""

from __future__ import annotations

import argparse
import copy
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
from src.dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID
from src.mol_graph_cache import collate_packed_graphs
from src.rawpeak_flare_v2_arch import SOURCE_TO_ID_V6, RawPeakFLAREV2Net
from src.train_dreams_v5_tuned import HardNegativeSampler, _prepare_spec_arrays
from src.train_rawpeak_flare import _augment_peaks_batch, _build_flare_eval_packs

W5_DIR = ROOT / "data" / "wave5_165m"
W6_DIR = ROOT / "data" / "wave6_extra_real"
OUT_MODEL_DIR = ROOT / "models" / "rawpeak_flare_v2_large"
OUT_EXP_DIR = ROOT / "experiments" / "rawpeak-flare-v2-large"


def _merge_graph_stores(g1: dict[str, np.ndarray], g2: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Concatenate two CSR packed molecular graph stores seamlessly into one zero-copy index space."""
    n1_nodes = int(g1["node_ptr"][-1])
    n1_edges = int(g1["edge_ptr"][-1])
    out = {
        "atom_x": np.concatenate([g1["atom_x"], g2["atom_x"]], axis=0),
        "edge_index": np.concatenate([g1["edge_index"], g2["edge_index"]], axis=1),
        "edge_attr": np.concatenate([g1["edge_attr"], g2["edge_attr"]], axis=0),
        "node_ptr": np.concatenate([g1["node_ptr"], g2["node_ptr"][1:] + n1_nodes], axis=0),
        "edge_ptr": np.concatenate([g1["edge_ptr"], g2["edge_ptr"][1:] + n1_edges], axis=0),
        "sub_counts": np.concatenate([g1["sub_counts"], g2["sub_counts"]], axis=0),
    }
    if "sub_pair_ptr" in g1 and "sub_pair_ptr" in g2:
        n1_sp = int(g1["sub_pair_ptr"][-1])
        out["sub_pair_s"] = np.concatenate([g1["sub_pair_s"], g2["sub_pair_s"]], axis=0)
        out["sub_pair_a"] = np.concatenate([g1["sub_pair_a"], g2["sub_pair_a"]], axis=0)
        out["sub_pair_ptr"] = np.concatenate([g1["sub_pair_ptr"], g2["sub_pair_ptr"][1:] + n1_sp], axis=0)
    return out


def _prepare_extra_spec_arrays(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    ce_raw = pd.to_numeric(meta["ce_mean"], errors="coerce").to_numpy(dtype=np.float32)
    ce_valid = np.isfinite(ce_raw).astype(np.float32)
    ce_ev = np.where(np.isfinite(ce_raw), ce_raw, 0.0).astype(np.float32)
    pol = meta["ionization_mode"].astype(str).str.lower().str.contains("neg").to_numpy(dtype=np.int64)
    ad = meta["adduct"].astype(str).map(lambda a: ADDUCT_TO_ID_V5.get(a, ADDUCT_TO_ID_V5["OTHER"])).to_numpy(dtype=np.int64)
    inst = meta["instrument_group"].astype(str).map(lambda g: INSTRUMENT_TO_ID.get(g, INSTRUMENT_TO_ID["Other"])).to_numpy(dtype=np.int64)
    prec = pd.to_numeric(meta["precursor_mz"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    src = meta["source_id"].to_numpy(dtype=np.int64)
    return {"ce_ev": ce_ev, "ce_valid": ce_valid, "pol": pol, "ad": ad, "inst": inst, "prec": prec, "src": src}


@torch.inference_mode()
def evaluate_flare_v2_cohort(
    model: RawPeakFLAREV2Net,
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
    max_specs_per_mol: int = 8,
) -> tuple[dict, np.ndarray]:
    model.eval()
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
    C_TOK = torch.cat(ctok_l, dim=0)
    C_PAD = torch.cat(cpad_l, dim=0)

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
        # ALWAYS lock source_id=0 (internal_timstof) at evaluation/test inference!
        src_zero = torch.zeros(len(si), dtype=torch.long, device=device)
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
                source_id=src_zero,
            )
        ptok_l.append(pt.float().cpu())
        ppad_l.append(pp.cpu())
    P_TOK = torch.cat(ptok_l, dim=0)
    P_PAD = torch.cat(ppad_l, dim=0)
    P_HMZ = torch.as_tensor(high_mz[sel_idx].astype(np.float32))

    row_qi = eval_cache["row_qi"]
    row_si = eval_cache["row_si"]
    pair_row_idx, pair_spec_pos, pair_cand_idx = [], [], []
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
    tmp["_v2"] = scores
    if is_timstof:
        rep = weighted_mrr_report(tmp, "_v2")
    else:
        ev = evaluate_rankings(tmp, "_v2")
        rep = {
            "mrr25": round(float(ev["all"]["mrr25"]), 6),
            "top1": round(float(ev["all"]["top1"]), 6),
            "auc": round(float(roc_auc_score(tmp["label"], scores)), 6),
        }

    # Check orthogonality vs DreaMS v34
    ref_col = "dreams_v34_cos" if "dreams_v34_cos" in tmp.columns else "dreams_v3_cos"
    if ref_col in tmp.columns:
        ref_v = pd.to_numeric(tmp[ref_col], errors="coerce").fillna(0.0).to_numpy()
        rep["spearman_vs_dreams34"] = round(float(spearmanr(scores, ref_v).statistic), 4)
    return rep, scores


def train_one_fold(
    fold: int,
    args: argparse.Namespace,
    mol_df_all: pd.DataFrame,
    n_w5_mols: int,
    w5_mol_to_specs: list[np.ndarray],
    w6_mol_to_specs: list[np.ndarray],
    w5_spec: dict[str, np.ndarray],
    w6_spec: dict[str, np.ndarray],
    w5_peaks: tuple[np.ndarray, np.ndarray, np.ndarray],
    w6_peaks: tuple[np.ndarray, np.ndarray, np.ndarray],
    gstore_all: dict[str, np.ndarray],
    eval_packs: dict,
) -> dict:
    t_f0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RawPeakFLAREV2Net(
        d_model=args.d_model,
        n_heads=8,
        peak_layers=3,
        cross_layers=3,
        gine_layers=5,
        max_peaks_enc=80,
        dropout=0.12,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())

    # Strict fold isolation across BOTH wave5_165m and wave6_extra_real!
    folds_arr = mol_df_all["fold_scaffold"].to_numpy(dtype=np.int64)
    train_mols_all = np.flatnonzero(folds_arr != fold)
    assert len(set(mol_df_all.iloc[train_mols_all]["fold_scaffold"].tolist()) & {fold}) == 0

    # Build 3 explicit anti-distribution-shift sampling buckets:
    #   Bucket 0 (65%): internal timsTOF (wave5_165m)
    #   Bucket 1 (20%): internal other instruments (wave5_165m)
    #   Bucket 2 (15%): extra clean real NP + MassBank (wave6_extra_real)
    b0_m, b0_w = [], []
    b1_m, b1_w = [], []
    b2_m, b2_w = [], []
    for mi in train_mols_all.tolist():
        if mi < n_w5_mols:
            s_arr = w5_mol_to_specs[mi]
            if s_arr.size == 0:
                continue
            is_tof = bool(np.any(w5_spec["inst"][s_arr] == INSTRUMENT_TO_ID["timsTOF"]))
            has_n = bool(np.any(w5_spec["pol"][s_arr] == 1))
            w = 1.6 if has_n else 1.0
            if is_tof:
                b0_m.append(mi)
                b0_w.append(w)
            else:
                b1_m.append(mi)
                b1_w.append(w)
        else:
            s_arr = w6_mol_to_specs[mi - n_w5_mols]
            if s_arr.size == 0:
                continue
            has_n = bool(np.any(w6_spec["pol"][s_arr] == 1))
            is_mb = bool(np.any(w6_spec["src"][s_arr] == 3))
            # Slightly upweight MassBank (36.2% neg!) and neg-mode real NP
            w = (1.6 if has_n else 1.0) * (1.3 if is_mb else 1.0)
            b2_m.append(mi)
            b2_w.append(w)

    b0_m = np.asarray(b0_m, dtype=np.int64)
    b1_m = np.asarray(b1_m, dtype=np.int64)
    b2_m = np.asarray(b2_m, dtype=np.int64)
    b0_p = np.asarray(b0_w, dtype=np.float64); b0_p /= b0_p.sum()
    b1_p = np.asarray(b1_w, dtype=np.float64); b1_p /= b1_p.sum()
    b2_p = np.asarray(b2_w, dtype=np.float64); b2_p /= b2_p.sum()

    neg_sampler = HardNegativeSampler(mol_df_all, train_mols_all)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-2)
    steps_per_epoch = args.mols_per_epoch // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(120, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(202690 + fold)

    B = args.batch_size
    n_b0 = int(round(B * 0.65))
    n_b1 = int(round(B * 0.20))
    n_b2 = B - n_b0 - n_b1

    best_comp = -1.0
    best_rec: dict = {}
    best_sd: dict | None = None
    best_tof_scores, best_np_scores = None, None
    history = []

    print(
        f"\n[RawPeak-FLARE-v2-Large Fold {fold}] params={n_p/1e6:.2f}M, d={args.d_model}, "
        f"buckets=(timsTOF:{len(b0_m):,}, other:{len(b1_m):,}, extra_real:{len(b2_m):,}), "
        f"batch_mix=({n_b0}/{n_b1}/{n_b2}), epochs={args.epochs}, steps/ep={steps_per_epoch}, n_neg={args.n_hard_neg}",
        flush=True,
    )

    w5_mz, w5_it, w5_hmz = w5_peaks
    w6_mz, w6_it, w6_hmz = w6_peaks
    ema_decay = 0.996

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        cur_neg = min(args.n_hard_neg, 8 if ep <= 2 else args.n_hard_neg)
        loss_sum, list_sum, marg_sum, nce_sum = 0.0, 0.0, 0.0, 0.0

        ep_b0 = rng.choice(b0_m, size=steps_per_epoch * n_b0, replace=True, p=b0_p)
        ep_b1 = rng.choice(b1_m, size=steps_per_epoch * n_b1, replace=True, p=b1_p)
        ep_b2 = rng.choice(b2_m, size=steps_per_epoch * n_b2, replace=True, p=b2_p)

        for st in range(steps_per_epoch):
            m0 = ep_b0[st * n_b0 : (st + 1) * n_b0]
            m1 = ep_b1[st * n_b1 : (st + 1) * n_b1]
            m2 = ep_b2[st * n_b2 : (st + 1) * n_b2]
            b_mols = np.concatenate([m0, m1, m2], axis=0)

            pmz_b = np.zeros((B, 150), dtype=np.float32)
            pit_b = np.zeros((B, 150), dtype=np.float32)
            hmz_b = np.zeros((B, 16), dtype=np.float32)
            prec_b = np.zeros(B, dtype=np.float32)
            ce_b = np.zeros(B, dtype=np.float32)
            cev_b = np.zeros(B, dtype=np.float32)
            pol_b = np.zeros(B, dtype=np.int64)
            ad_b = np.zeros(B, dtype=np.int64)
            inst_b = np.zeros(B, dtype=np.int64)
            src_b = np.zeros(B, dtype=np.int64)

            for bi, mi in enumerate(b_mols.tolist()):
                if mi < n_w5_mols:
                    s_arr = w5_mol_to_specs[mi]
                    si = int(s_arr[rng.integers(0, len(s_arr))])
                    pmz_b[bi] = w5_mz[si]
                    pit_b[bi] = w5_it[si]
                    hmz_b[bi] = w5_hmz[si]
                    prec_b[bi] = w5_spec["prec"][si]
                    ce_b[bi] = w5_spec["ce_ev"][si]
                    cev_b[bi] = w5_spec["ce_valid"][si]
                    pol_b[bi] = w5_spec["pol"][si]
                    ad_b[bi] = w5_spec["ad"][si]
                    inst_b[bi] = w5_spec["inst"][si]
                    src_b[bi] = 0 if inst_b[bi] == INSTRUMENT_TO_ID["timsTOF"] else 1
                else:
                    s_arr = w6_mol_to_specs[mi - n_w5_mols]
                    si = int(s_arr[rng.integers(0, len(s_arr))])
                    pmz_b[bi] = w6_mz[si]
                    pit_b[bi] = w6_it[si]
                    hmz_b[bi] = w6_hmz[si]
                    prec_b[bi] = w6_spec["prec"][si]
                    ce_b[bi] = w6_spec["ce_ev"][si]
                    cev_b[bi] = w6_spec["ce_valid"][si]
                    pol_b[bi] = w6_spec["pol"][si]
                    ad_b[bi] = w6_spec["ad"][si]
                    inst_b[bi] = w6_spec["inst"][si]
                    src_b[bi] = w6_spec["src"][si]

            # 12% domain & instrument token dropout (prevents provenance shortcuts!)
            dom_drop = rng.random(B) < 0.12
            src_b[dom_drop] = SOURCE_TO_ID_V6["unknown"]
            inst_b[dom_drop] = INSTRUMENT_TO_ID["Other"]

            pmz_b, pit_b, prec_b, ce_b, cev_b = _augment_peaks_batch(pmz_b, pit_b, prec_b, ce_b, cev_b, rng)

            hard_negs = neg_sampler.sample(b_mols, cur_neg, rng)
            cands_mat = np.concatenate([b_mols[:, None], hard_negs], axis=1)
            K = cands_mat.shape[1]
            uniq_m, inv_idx = np.unique(cands_mat.reshape(-1), return_inverse=True)
            inv_mat = torch.as_tensor(inv_idx.reshape(B, K), dtype=torch.long, device=device)

            gbatch = collate_packed_graphs(gstore_all, uniq_m, device, include_substructs=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                ptok, ppad, pgvec = model.encode_peaks(
                    torch.as_tensor(pmz_b, device=device),
                    torch.as_tensor(pit_b, device=device),
                    torch.as_tensor(prec_b, device=device),
                    torch.as_tensor(ce_b, device=device),
                    torch.as_tensor(cev_b, device=device),
                    torch.as_tensor(pol_b, device=device),
                    torch.as_tensor(ad_b, device=device),
                    torch.as_tensor(inst_b, device=device),
                    source_id=torch.as_tensor(src_b, device=device),
                )
                ctok_u, cpad_u, cgvec_u = model.encode_candidates(gbatch)

                ptok_e = ptok.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, ptok.size(1), ptok.size(2))
                ppad_e = ppad.unsqueeze(1).expand(B, K, -1).reshape(B * K, ppad.size(1))
                hmz_e = torch.as_tensor(hmz_b, device=device).unsqueeze(1).expand(B, K, -1).reshape(B * K, 16)
                flat_c = inv_mat.reshape(-1)
                scores_flat = model.score_pairs(ptok_e, ppad_e, hmz_e, ctok_u[flat_c], cpad_u[flat_c])
                logits = scores_flat.float().view(B, K)

            l_list = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device), label_smoothing=0.03)
            pos_s = logits[:, 0]
            hardest_neg_s = logits[:, 1:].max(dim=1).values
            l_marg = F.softplus(1.0 - (pos_s - hardest_neg_s)).mean()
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

            # EMA update
            with torch.no_grad():
                for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(ema_decay).add_(p_cur.data, alpha=1.0 - ema_decay)

            loss_sum += float(loss.item())
            list_sum += float(l_list.item())
            marg_sum += float(l_marg.item())
            nce_sum += float(l_nce.item())

            if (st + 1) % 400 == 0 or (st + 1) == steps_per_epoch:
                print(
                    f"  [FLARE-v2 F{fold} Ep {ep:2d}/{args.epochs} Step {st+1:4d}/{steps_per_epoch}] "
                    f"loss={loss_sum/(st+1):.4f} (list={list_sum/(st+1):.3f}, marg={marg_sum/(st+1):.3f}, nce={nce_sum/(st+1):.3f}) ({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        # Evaluate raw model (and EMA from Ep 8 onward) on target cohorts ONLY!
        eval_net = ema_model if ep >= 8 else model
        tof_ep = eval_packs["tof"][fold]
        tof_rep, tof_s = evaluate_flare_v2_cohort(
            eval_net, tof_ep["df"], tof_ep["mid_list"], tof_ep["mid_to_specs"],
            w5_spec, w5_mz, w5_it, w5_hmz, tof_ep["cache"], device, is_timstof=True,
        )
        np_ep = eval_packs["np"][fold]
        np_rep, np_s = evaluate_flare_v2_cohort(
            eval_net, np_ep["df"], np_ep["mid_list"], np_ep["mid_to_specs"],
            w5_spec, w5_mz, w5_it, w5_hmz, np_ep["cache"], device, is_timstof=False,
        )
        neg_dual = 0.5 * (tof_rep["neg_only_mrr25"] + tof_rep["dual_mrr25"])
        comp = 0.50 * tof_rep["weighted_mrr25"] + 0.25 * neg_dual + 0.25 * np_rep["mrr25"]
        rec = {
            "epoch": ep, "used_ema": ep >= 8, "val_composite": round(comp, 6),
            "timstof": tof_rep, "np1500": np_rep, "epoch_s": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"  >>> [FLARE-v2 F{fold} Ep {ep:2d} VAL ({'EMA' if ep>=8 else 'RAW'})] comp={comp:.5f} | "
            f"timsTOF wMRR={tof_rep['weighted_mrr25']:.5f} (pos={tof_rep['pos_only_mrr25']:.4f}, dual={tof_rep['dual_mrr25']:.4f}, neg={tof_rep['neg_only_mrr25']:.4f}, AUC={tof_rep['auc']:.4f}, rho={tof_rep.get('spearman_vs_dreams34')}) | "
            f"NP1500 MRR={np_rep['mrr25']:.5f} AUC={np_rep['auc']:.4f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_rec = rec
            best_sd = {k: v.detach().cpu() for k, v in eval_net.state_dict().items()}
            best_tof_scores, best_np_scores = tof_s.copy(), np_s.copy()

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_MODEL_DIR / f"rawpeak_flare_v2_large_fold{fold}.pt"
    torch.save({"fold": fold, "d_model": args.d_model, "best_metrics": best_rec, "state_dict": best_sd}, ckpt_p)
    np.savez_compressed(OUT_EXP_DIR / f"oof_fold{fold}.npz", tof_scores=best_tof_scores, np_scores=best_np_scores)
    print(f"[RawPeak-FLARE-v2-Large Fold {fold}] SAVED {ckpt_p} in {(time.time()-t_f0)/60:.1f} min. Best comp={best_comp:.5f}", flush=True)
    return {"fold": fold, "best": best_rec, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--mols-per-epoch", type=int, default=76800)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--n-hard-neg", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5.0e-4)
    args = parser.parse_args()

    print("[Wave6 FLARE-v2] Loading 1.65M internal + 0.89M extra real clean stores (2.54M total)...", flush=True)
    w5_meta = pd.read_parquet(W5_DIR / "meta.parquet")
    w5_mol = pd.read_parquet(W5_DIR / "mol_table.parquet")
    w5_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    w5_it = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    w5_hmz = np.load(W5_DIR / "high_mz_summary.npy")
    g5_npz = np.load(W5_DIR / "mol_graphs_245k.npz")
    g5 = {k: g5_npz[k] for k in g5_npz.files}

    w6_meta = pd.read_parquet(W6_DIR / "meta.parquet")
    w6_mol = pd.read_parquet(W6_DIR / "mol_table.parquet")
    w6_mz = np.load(W6_DIR / "peaks_mz.npy", mmap_mode="r")
    w6_it = np.load(W6_DIR / "peaks_int.npy", mmap_mode="r")
    w6_hmz = np.load(W6_DIR / "high_mz_summary.npy")
    g6_npz = np.load(W6_DIR / "mol_graphs_extra.npz")
    g6 = {k: g6_npz[k] for k in g6_npz.files}

    n_w5_mols = len(w5_mol)
    w6_mol_shifted = w6_mol.copy()
    w6_mol_shifted["mol_idx"] = w6_mol_shifted["mol_idx"] + n_w5_mols
    cols_keep = ["mol_idx", "scorer_key", "smiles", "formula", "exact_mass", "fold_scaffold"]
    mol_df_all = pd.concat([w5_mol[cols_keep], w6_mol_shifted[cols_keep]], ignore_index=True)
    gstore_all = _merge_graph_stores(g5, g6)
    print(f"[Wave6 FLARE-v2] Merged molecule universe: {len(mol_df_all):,} unique mols ({n_w5_mols:,} w5 + {len(w6_mol):,} extra)!", flush=True)

    w5_spec = _prepare_spec_arrays(w5_meta)
    w6_spec = _prepare_extra_spec_arrays(w6_meta)

    def _index_specs(meta_df: pd.DataFrame, mol_df: pd.DataFrame) -> list[np.ndarray]:
        sk2mi = dict(zip(mol_df["scorer_key"].astype(str), np.arange(len(mol_df), dtype=np.int64)))
        smi = meta_df["scorer_key"].astype(str).map(sk2mi).to_numpy(dtype=np.int64)
        ord_i = np.argsort(smi, kind="mergesort")
        s_mi = smi[ord_i]
        s_si = meta_df["spec_idx"].to_numpy(dtype=np.int64)[ord_i]
        cnt = np.bincount(s_mi, minlength=len(mol_df))
        return np.split(s_si, np.cumsum(cnt)[:-1])

    w5_m2s = _index_specs(w5_meta, w5_mol)
    w6_m2s = _index_specs(w6_meta, w6_mol)
    eval_packs = _build_flare_eval_packs(w5_meta)

    for f in args.folds:
        res = train_one_fold(
            f, args, mol_df_all, n_w5_mols, w5_m2s, w6_m2s,
            w5_spec, w6_spec, (w5_mz, w5_it, w5_hmz), (w6_mz, w6_it, w6_hmz),
            gstore_all, eval_packs,
        )
        (OUT_EXP_DIR / f"summary_fold{f}.json").write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
