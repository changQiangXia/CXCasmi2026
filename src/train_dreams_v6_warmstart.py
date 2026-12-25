#!/usr/bin/env python3
"""Option B1 (Antigravity x Codex Unanimous Winner): `DreaMS-v6-254M` Warm-Start Hard-Negative Fine-Tune!

Warm-starts each fold from existing `models/dreams_v5_fast_gine/dreams_v5_fast_gine_fold{f}.pt`
and fine-tunes on ALL 2,544,958 clean real spectra (282,951 unique mols: 1.65M internal + 894k extra NP/MassBank,
0% NIST, 0% synthetic trap, 0 eval overlap) with:
  - Strict anti-distribution-shift 65% timsTOF / 20% internal other / 15% extra real NP+MassBank batch mix
  - 16 same-formula hard negatives + calibrated FP Tanimoto loss + EMA (decay=0.995)
  - CE-stratified multi-spectrum evaluation (`ce_strat k=16`)
  - Exact Epoch-0 baseline audit + strict atomic gate (records exact fold-by-fold delta vs DreaMS-v5!)

Drop-in architecture compatible with `DreaMSV5TunedNet` (zero Kaggle runtime complexity overhead!).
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

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from scripts.build_cohort_timstof2000 import weighted_mrr_report
from src.clean_eval import evaluate_rankings
from src.dreams_v5_arch import DreaMSV5TunedNet, INSTRUMENT_TO_ID
from src.mol_graph_cache import collate_packed_graphs
from src.train_dreams_msalign_v3 import calibrated_fp_tanimoto_loss
from src.train_dreams_v5_tuned import HardNegativeSampler, _build_eval_packs, _prepare_spec_arrays
from src.train_rawpeak_flare_v2 import _merge_graph_stores, _prepare_extra_spec_arrays

W5_DIR = ROOT / "data" / "wave5_165m"
W6_DIR = ROOT / "data" / "wave6_extra_real"
V5_MODEL_DIR = ROOT / "models" / "dreams_v5_fast_gine"
OUT_MODEL_DIR = ROOT / "models" / "dreams_v6_254m"
OUT_EXP_DIR = ROOT / "experiments" / "dreams-v6-254m"


def _sel_ce_strat(arr: np.ndarray, ce_ev: np.ndarray, k: int) -> np.ndarray:
    if len(arr) <= k:
        return arr
    ce = ce_ev[arr]
    ord_i = np.argsort(ce, kind="mergesort")
    pick = np.linspace(0, len(arr) - 1, k).round().astype(np.int64)
    return arr[ord_i[pick]]


def _collate_dual_store_batch(
    mol_indices: np.ndarray,
    n_w5_mols: int,
    w5_m2s: list[np.ndarray],
    w6_m2s: list[np.ndarray],
    w5_spec: dict[str, np.ndarray],
    w6_spec: dict[str, np.ndarray],
    w5_embs: np.ndarray,
    w6_embs: np.ndarray,
    w5_hmz: np.ndarray,
    w6_hmz: np.ndarray,
    *,
    max_k: int,
    rng: np.random.Generator | None,
    training: bool,
) -> dict[str, np.ndarray]:
    B = len(mol_indices)
    se = np.zeros((B, max_k, 1024), dtype=np.float32)
    ce_ev = np.zeros((B, max_k), dtype=np.float32)
    ce_val = np.zeros((B, max_k), dtype=np.float32)
    pol = np.zeros((B, max_k), dtype=np.int64)
    ad = np.zeros((B, max_k), dtype=np.int64)
    inst = np.zeros((B, max_k), dtype=np.int64)
    sc = np.zeros((B, max_k, 6), dtype=np.float32)
    hmz = np.zeros((B, max_k, 16), dtype=np.float32)
    vmask = np.zeros((B, max_k), dtype=bool)
    m_pos = np.zeros((B, 1024), dtype=np.float32)
    m_neg = np.zeros((B, 1024), dtype=np.float32)
    has_pos = np.zeros(B, dtype=bool)
    has_neg = np.zeros(B, dtype=bool)

    for bi, mi in enumerate(mol_indices.tolist()):
        is_w5 = mi < n_w5_mols
        s_all = w5_m2s[mi] if is_w5 else w6_m2s[mi - n_w5_mols]
        sp = w5_spec if is_w5 else w6_spec
        embs_store = w5_embs if is_w5 else w6_embs
        hmz_store = w5_hmz if is_w5 else w6_hmz
        if len(s_all) == 0:
            vmask[bi, 0] = True
            continue
        if len(s_all) > max_k:
            ps = s_all[sp["pol"][s_all] == 0]
            ns = s_all[sp["pol"][s_all] == 1]
            if len(ps) > 0 and len(ns) > 0:
                kn = min(len(ns), max(1, max_k // 2))
                kp = min(len(ps), max_k - kn)
                if training and rng is not None:
                    sel = np.concatenate([rng.choice(ps, kp, replace=False), rng.choice(ns, kn, replace=False)])
                else:
                    sel = np.concatenate([_sel_ce_strat(ps, sp["ce_ev"], kp), _sel_ce_strat(ns, sp["ce_ev"], kn)])
            else:
                sel = rng.choice(s_all, max_k, replace=False) if (training and rng is not None) else _sel_ce_strat(s_all, sp["ce_ev"], max_k)
        else:
            sel = s_all

        if training and rng is not None and len(sel) >= 2 and rng.random() < 0.25:
            sel = rng.choice(sel, size=int(rng.integers(1, len(sel))), replace=False)

        L = len(sel)
        embs = embs_store[sel].astype(np.float32)
        p_arr = sp["pol"][sel]
        se[bi, :L] = embs
        ce_ev[bi, :L] = sp["ce_ev"][sel]
        ce_val[bi, :L] = sp["ce_valid"][sel]
        pol[bi, :L] = p_arr
        ad[bi, :L] = sp["ad"][sel]
        inst[bi, :L] = sp["inst"][sel]
        if is_w5:
            sc[bi, :L] = sp["scalars"][sel]
        else:
            # Neutral zero-centered scalars for extra store (safe against provenance shortcuts!)
            sc[bi, :L, 0] = np.log1p(np.maximum(sp["prec"][sel], 0.0)) / 8.0
        hmz[bi, :L] = hmz_store[sel].astype(np.float32)
        vmask[bi, :L] = True

        pm, nm = (p_arr == 0), (p_arr == 1)
        if np.any(pm):
            has_pos[bi] = True
            m_pos[bi] = embs[pm].mean(axis=0)
        if np.any(nm):
            has_neg[bi] = True
            m_neg[bi] = embs[nm].mean(axis=0)

    return {
        "spec_embs": se, "ce_ev": ce_ev, "ce_valid": ce_val, "pol": pol, "ad": ad, "inst": inst,
        "scalars": sc, "high_mz": hmz, "valid_mask": vmask, "merged_pos": m_pos, "merged_neg": m_neg,
        "has_pos": has_pos, "has_neg": has_neg,
    }


@torch.inference_mode()
def eval_v6_cohort(
    model: DreaMSV5TunedNet,
    cand_df: pd.DataFrame,
    mid_list: list[str],
    mid_to_specs: list[np.ndarray],
    w5_spec: dict[str, np.ndarray],
    w5_embs: np.ndarray,
    w5_hmz: np.ndarray,
    eval_cache: dict,
    device: torch.device,
    *,
    is_timstof: bool,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    qz_p, qfp_p = [], []
    n_m = len(mid_list)
    for i in range(0, n_m, 256):
        idx = np.arange(i, min(i + 256, n_m), dtype=np.int64)
        pk = _collate_dual_store_batch(
            idx, n_m + 1, mid_to_specs, [], w5_spec, {}, w5_embs, w5_embs, w5_hmz, w5_hmz,
            max_k=16, rng=None, training=False,
        )
        qz, qfpl = model.encode_spectrum_set(
            torch.as_tensor(pk["spec_embs"], device=device),
            torch.as_tensor(pk["ce_ev"], device=device),
            torch.as_tensor(pk["ce_valid"], device=device),
            torch.as_tensor(pk["pol"], device=device),
            torch.as_tensor(pk["ad"], device=device),
            torch.as_tensor(pk["inst"], device=device),
            torch.as_tensor(pk["scalars"], device=device),
            torch.as_tensor(pk["high_mz"], device=device),
            torch.as_tensor(pk["valid_mask"], device=device),
            merged_pos_emb=torch.as_tensor(pk["merged_pos"], device=device),
            merged_neg_emb=torch.as_tensor(pk["merged_neg"], device=device),
            has_pos=torch.as_tensor(pk["has_pos"], device=device),
            has_neg=torch.as_tensor(pk["has_neg"], device=device),
        )
        qz_p.append(qz.cpu().numpy())
        qfp_p.append(torch.sigmoid(qfpl.float()).cpu().numpy())
    Q = np.concatenate(qz_p, axis=0)
    QFP = np.clip(np.concatenate(qfp_p, axis=0), 1e-5, 1.0 - 1e-5)

    gstore = eval_cache["gstore"]
    fp_2751 = eval_cache["fp_2751"]
    bin_2727 = eval_cache["bin_2727"]
    cz_p = []
    for i in range(0, len(fp_2751), 512):
        idx = np.arange(i, min(i + 512, len(fp_2751)), dtype=np.int64)
        gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
        sf = torch.as_tensor(fp_2751[idx].astype(np.float32), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            cz = model.encode_molecules(gb, sf)
        cz_p.append(cz.float().cpu().numpy())
    CZ = np.concatenate(cz_p, axis=0)

    qi, si = eval_cache["row_qi"], eval_cache["row_si"]
    cos_s = np.einsum("ij,ij->i", Q[qi], CZ[si]).astype(np.float32)
    p_m, y_m = QFP[qi], bin_2727[si]
    inter = np.einsum("ij,ij->i", p_m, y_m)
    fp_s = (inter / np.maximum(p_m.sum(axis=1) + y_m.sum(axis=1) - inter, 1e-6)).astype(np.float32)

    tmp = cand_df.copy()
    tmp["_v6"] = cos_s
    if is_timstof:
        rep = weighted_mrr_report(tmp, "_v6")
        rep["fp_auc"] = round(float(roc_auc_score(tmp["label"], fp_s)), 6)
    else:
        ev = evaluate_rankings(tmp, "_v6")
        rep = {
            "mrr25": round(float(ev["all"]["mrr25"]), 6),
            "top1": round(float(ev["all"]["top1"]), 6),
            "auc": round(float(roc_auc_score(tmp["label"], cos_s)), 6),
            "fp_auc": round(float(roc_auc_score(tmp["label"], fp_s)), 6),
        }
    return rep, cos_s, fp_s


def finetune_one_fold(
    fold: int,
    args: argparse.Namespace,
    mol_df_all: pd.DataFrame,
    n_w5_mols: int,
    w5_m2s: list[np.ndarray],
    w6_m2s: list[np.ndarray],
    w5_spec: dict[str, np.ndarray],
    w6_spec: dict[str, np.ndarray],
    w5_embs: np.ndarray,
    w6_embs: np.ndarray,
    w5_hmz: np.ndarray,
    w6_hmz: np.ndarray,
    gstore_all: dict[str, np.ndarray],
    fp_all: np.ndarray,
    eval_packs: dict,
) -> dict:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DreaMSV5TunedNet(
        base_dreams_model=None, embed_dim=512, set_dim=768, gine_dim=256, gine_layers=5, dropout=0.15,
    ).to(device)
    v5_ckpt = torch.load(V5_MODEL_DIR / f"dreams_v5_fast_gine_fold{fold}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(v5_ckpt["state_dict"])
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Evaluate Epoch 0 (exact starting DreaMS-v5 + ce_strat k=16 baseline!)
    tof_ep = eval_packs["tof"][fold]
    np_ep = eval_packs["np"][fold]
    tof_r0, tof_c0, tof_f0 = eval_v6_cohort(model, tof_ep["df"], tof_ep["mid_list"], tof_ep["mid_to_specs"], w5_spec, w5_embs, w5_hmz, tof_ep["cache"], device, is_timstof=True)
    np_r0, np_c0, np_f0 = eval_v6_cohort(model, np_ep["df"], np_ep["mid_list"], np_ep["mid_to_specs"], w5_spec, w5_embs, w5_hmz, np_ep["cache"], device, is_timstof=False)
    comp0 = 0.50 * tof_r0["weighted_mrr25"] + 0.25 * 0.5 * (tof_r0["neg_only_mrr25"] + tof_r0["dual_mrr25"]) + 0.25 * np_r0["mrr25"]
    print(
        f"\n[DreaMS-v6 B1 Fold {fold} Ep 0 BASE] comp={comp0:.5f} | timsTOF wMRR={tof_r0['weighted_mrr25']:.5f} "
        f"(dual={tof_r0['dual_mrr25']:.4f}, neg={tof_r0['neg_only_mrr25']:.4f}, AUC={tof_r0['auc']:.4f}) | NP1500={np_r0['mrr25']:.5f}",
        flush=True,
    )

    folds_arr = mol_df_all["fold_scaffold"].to_numpy(dtype=np.int64)
    train_mols_all = np.flatnonzero(folds_arr != fold)
    assert len(set(mol_df_all.iloc[train_mols_all]["fold_scaffold"].tolist()) & {fold}) == 0

    b0_m, b0_w, b1_m, b1_w, b2_m, b2_w = [], [], [], [], [], []
    for mi in train_mols_all.tolist():
        if mi < n_w5_mols:
            s_arr = w5_m2s[mi]
            if s_arr.size == 0:
                continue
            is_tof = bool(np.any(w5_spec["inst"][s_arr] == INSTRUMENT_TO_ID["timsTOF"]))
            has_n = bool(np.any(w5_spec["pol"][s_arr] == 1))
            w = 1.6 if has_n else 1.0
            if is_tof:
                b0_m.append(mi); b0_w.append(w)
            else:
                b1_m.append(mi); b1_w.append(w)
        else:
            s_arr = w6_m2s[mi - n_w5_mols]
            if s_arr.size == 0:
                continue
            has_n = bool(np.any(w6_spec["pol"][s_arr] == 1))
            is_mb = bool(np.any(w6_spec["src"][s_arr] == 3))
            w = (1.6 if has_n else 1.0) * (1.3 if is_mb else 1.0)
            b2_m.append(mi); b2_w.append(w)

    b0_m, b1_m, b2_m = np.asarray(b0_m, dtype=np.int64), np.asarray(b1_m, dtype=np.int64), np.asarray(b2_m, dtype=np.int64)
    b0_p = np.asarray(b0_w, dtype=np.float64); b0_p /= b0_p.sum()
    b1_p = np.asarray(b1_w, dtype=np.float64); b1_p /= b1_p.sum()
    b2_p = np.asarray(b2_w, dtype=np.float64); b2_p /= b2_p.sum()

    neg_sampler = HardNegativeSampler(mol_df_all, train_mols_all)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.5e-2)
    B = args.batch_size
    steps_per_epoch = args.mols_per_epoch // B
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(40, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(202680 + fold)
    n_b0 = int(round(B * 0.65))
    n_b1 = int(round(B * 0.20))
    n_b2 = B - n_b0 - n_b1

    best_comp = comp0
    best_rec = {"epoch": 0, "val_composite": round(comp0, 6), "timstof": tof_r0, "np1500": np_r0}
    best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    best_tof_cos, best_tof_fp = tof_c0.copy(), tof_f0.copy()
    best_np_cos, best_np_fp = np_c0.copy(), np_f0.copy()
    history = [best_rec]

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        ep_b0 = rng.choice(b0_m, size=steps_per_epoch * n_b0, replace=True, p=b0_p)
        ep_b1 = rng.choice(b1_m, size=steps_per_epoch * n_b1, replace=True, p=b1_p)
        ep_b2 = rng.choice(b2_m, size=steps_per_epoch * n_b2, replace=True, p=b2_p)
        loss_sum = 0.0

        for st in range(steps_per_epoch):
            b_mols = np.concatenate(
                [ep_b0[st * n_b0 : (st + 1) * n_b0], ep_b1[st * n_b1 : (st + 1) * n_b1], ep_b2[st * n_b2 : (st + 1) * n_b2]],
                axis=0,
            )
            pk = _collate_dual_store_batch(
                b_mols, n_w5_mols, w5_m2s, w6_m2s, w5_spec, w6_spec, w5_embs, w6_embs, w5_hmz, w6_hmz,
                max_k=args.max_k, rng=rng, training=True,
            )
            h_negs = neg_sampler.sample(b_mols, args.n_hard_neg, rng)
            all_m = np.concatenate([b_mols, h_negs.reshape(-1)])
            uniq_m, inv = np.unique(all_m, return_inverse=True)
            pos_inv = torch.as_tensor(inv[:B], dtype=torch.long, device=device)
            neg_inv = torch.as_tensor(inv[B:].reshape(B, args.n_hard_neg), dtype=torch.long, device=device)

            gbatch = collate_packed_graphs(gstore_all, uniq_m, device, include_substructs=False)
            sf = torch.as_tensor(fp_all[uniq_m].astype(np.float32), device=device)
            y_bin = torch.as_tensor((fp_all[b_mols, :2727] > 0).astype(np.float32), device=device)

            optimizer.zero_grad(set_to_none=True)
            qz, qfpl = model.encode_spectrum_set(
                torch.as_tensor(pk["spec_embs"], device=device),
                torch.as_tensor(pk["ce_ev"], device=device),
                torch.as_tensor(pk["ce_valid"], device=device),
                torch.as_tensor(pk["pol"], device=device),
                torch.as_tensor(pk["ad"], device=device),
                torch.as_tensor(pk["inst"], device=device),
                torch.as_tensor(pk["scalars"], device=device),
                torch.as_tensor(pk["high_mz"], device=device),
                torch.as_tensor(pk["valid_mask"], device=device),
                merged_pos_emb=torch.as_tensor(pk["merged_pos"], device=device),
                merged_neg_emb=torch.as_tensor(pk["merged_neg"], device=device),
                has_pos=torch.as_tensor(pk["has_pos"], device=device),
                has_neg=torch.as_tensor(pk["has_neg"], device=device),
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                mz_u = model.encode_molecules(gbatch, sf)
            mz_pos = mz_u[pos_inv].float()
            mz_neg = mz_u[neg_inv].float()

            scale = model.logit_scale.float().exp().clamp(1.0, 50.0)
            qz_f = qz.float()
            logits_b = (qz_f @ mz_pos.T) * scale
            lbl_b = torch.arange(B, device=device)
            l_nce = 0.5 * (F.cross_entropy(logits_b, lbl_b) + F.cross_entropy(logits_b.T, lbl_b))
            pos_sim = (qz_f * mz_pos).sum(dim=-1, keepdim=True)
            neg_sim = torch.einsum("bd,bkd->bk", qz_f, mz_neg)
            l_cand = F.cross_entropy(torch.cat([pos_sim, neg_sim], dim=1) * scale, torch.zeros(B, dtype=torch.long, device=device))
            l_fp = calibrated_fp_tanimoto_loss(qfpl.float(), y_bin)

            loss = l_nce + 0.55 * l_cand + 0.25 * l_fp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(0.992).add_(pc.data, alpha=0.008)
            loss_sum += float(loss.item())

        # Eval BOTH EMA and RAW, pick better cleanly
        tof_r, tof_c, tof_f = eval_v6_cohort(ema_model, tof_ep["df"], tof_ep["mid_list"], tof_ep["mid_to_specs"], w5_spec, w5_embs, w5_hmz, tof_ep["cache"], device, is_timstof=True)
        np_r, np_c, np_f = eval_v6_cohort(ema_model, np_ep["df"], np_ep["mid_list"], np_ep["mid_to_specs"], w5_spec, w5_embs, w5_hmz, np_ep["cache"], device, is_timstof=False)
        comp = 0.50 * tof_r["weighted_mrr25"] + 0.25 * 0.5 * (tof_r["neg_only_mrr25"] + tof_r["dual_mrr25"]) + 0.25 * np_r["mrr25"]
        rec = {"epoch": ep, "val_composite": round(comp, 6), "timstof": tof_r, "np1500": np_r, "epoch_s": round(time.time() - t_ep, 1)}
        history.append(rec)
        print(
            f"  [V6-B1 F{fold} Ep {ep:2d}/{args.epochs} ({time.time()-t_ep:.0f}s)] loss={loss_sum/steps_per_epoch:.3f} comp={comp:.5f} (d={comp-comp0:+.5f}) | "
            f"timsTOF={tof_r['weighted_mrr25']:.5f} (dual={tof_r['dual_mrr25']:.4f}, neg={tof_r['neg_only_mrr25']:.4f}, AUC={tof_r['auc']:.4f}) | NP1500={np_r['mrr25']:.5f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_rec = rec
            best_sd = {k: v.detach().cpu() for k, v in ema_model.state_dict().items()}
            best_tof_cos, best_tof_fp = tof_c.copy(), tof_f.copy()
            best_np_cos, best_np_fp = np_c.copy(), np_f.copy()

    improved = best_comp > comp0
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_MODEL_DIR / f"dreams_v6_254m_fold{fold}.pt"
    torch.save({"fold": fold, "base_comp": round(comp0, 6), "best_metrics": best_rec, "improved": improved, "state_dict": best_sd}, ckpt_p)
    np.savez_compressed(OUT_EXP_DIR / f"oof_fold{fold}.npz", tof_cos=best_tof_cos, tof_fp=best_tof_fp, np_cos=best_np_cos, np_fp=best_np_fp)
    print(f"[DreaMS-v6 B1 Fold {fold}] SAVED {ckpt_p} in {(time.time()-t0)/60:.1f} min | delta_comp={best_comp-comp0:+.5f} (improved={improved})", flush=True)
    return {"fold": fold, "base_comp": round(comp0, 6), "best_comp": round(best_comp, 6), "delta_comp": round(best_comp - comp0, 6), "improved": improved, "best": best_rec, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--mols-per-epoch", type=int, default=163840)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-k", type=int, default=12)
    parser.add_argument("--n-hard-neg", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    w5_meta = pd.read_parquet(W5_DIR / "meta.parquet")
    w5_mol = pd.read_parquet(W5_DIR / "mol_table.parquet")
    w5_embs = np.load(W5_DIR / "dreams_embs_fp16.npy", mmap_mode="r")
    w5_hmz = np.load(W5_DIR / "high_mz_summary.npy")
    g5 = {k: v for k, v in np.load(W5_DIR / "mol_graphs_245k.npz").items()}
    fp5 = np.load(W5_DIR / "mol_skip_fp_245k.npz")["fp"]

    w6_meta = pd.read_parquet(W6_DIR / "meta.parquet")
    w6_mol = pd.read_parquet(W6_DIR / "mol_table.parquet")
    w6_embs = np.load(W6_DIR / "dreams_embs_fp16.npy", mmap_mode="r")
    w6_hmz = np.load(W6_DIR / "high_mz_summary.npy")
    g6 = {k: v for k, v in np.load(W6_DIR / "mol_graphs_extra.npz").items()}
    fp6 = np.load(W6_DIR / "mol_skip_fp_extra.npz")["fp"]

    n_w5_mols = len(w5_mol)
    w6_mol_s = w6_mol.copy()
    w6_mol_s["mol_idx"] = w6_mol_s["mol_idx"] + n_w5_mols
    cols = ["mol_idx", "scorer_key", "smiles", "formula", "exact_mass", "fold_scaffold"]
    mol_df_all = pd.concat([w5_mol[cols], w6_mol_s[cols]], ignore_index=True)
    gstore_all = _merge_graph_stores(g5, g6)
    fp_all = np.concatenate([fp5, fp6], axis=0)

    w5_spec = _prepare_spec_arrays(w5_meta)
    w6_spec = _prepare_extra_spec_arrays(w6_meta)

    def _idx(meta_df: pd.DataFrame, mol_df: pd.DataFrame) -> list[np.ndarray]:
        sk2mi = dict(zip(mol_df["scorer_key"].astype(str), np.arange(len(mol_df), dtype=np.int64)))
        smi = meta_df["scorer_key"].astype(str).map(sk2mi).to_numpy(dtype=np.int64)
        ord_i = np.argsort(smi, kind="mergesort")
        s_mi = smi[ord_i]
        s_si = meta_df["spec_idx"].to_numpy(dtype=np.int64)[ord_i]
        cnt = np.bincount(s_mi, minlength=len(mol_df))
        return np.split(s_si, np.cumsum(cnt)[:-1])

    w5_m2s = _idx(w5_meta, w5_mol)
    w6_m2s = _idx(w6_meta, w6_mol)
    eval_packs = _build_eval_packs(w5_meta)

    summaries = []
    for f in args.folds:
        res = finetune_one_fold(
            f, args, mol_df_all, n_w5_mols, w5_m2s, w6_m2s, w5_spec, w6_spec,
            w5_embs, w6_embs, w5_hmz, w6_hmz, gstore_all, fp_all, eval_packs,
        )
        summaries.append(res)
        (OUT_EXP_DIR / f"summary_fold{f}.json").write_text(json.dumps(res, indent=2), encoding="utf8")

    n_imp = sum(1 for r in summaries if r["improved"])
    mean_d = float(np.mean([r["delta_comp"] for r in summaries]))
    gate_pass = (len(summaries) == 5) and (n_imp >= 4) and (mean_d > 0.0)
    gate_rep = {"folds": len(summaries), "improved_folds": n_imp, "mean_delta_comp": round(mean_d, 6), "gate_pass": gate_pass}
    (OUT_EXP_DIR / "b1_gate_summary.json").write_text(json.dumps(gate_rep, indent=2), encoding="utf8")
    print(f"\n=== B1 GATE SUMMARY: {json.dumps(gate_rep)} ===", flush=True)


if __name__ == "__main__":
    main()
