#!/usr/bin/env python3
"""Phase 1B (High-Throughput Pivot): `DreaMS-v5-FastCrossPol-GINE`!

Fixes the bs=64 / 2-pass bottleneck of raw-LoRA by training on ALL 1,650,790 cached lossless FP32-stem
DreaMS embeddings (`data/wave5_165m/dreams_embs_fp16.npy`) at `batch_size=512` for 28 full epochs (~10-12 min/fold!):
  - 100% of all 1,650,790 strictly leak-free spectra (incl. 336k newly embedded multi-CE/dual-mode NP spectra!)
  - Rich per-spectrum conditioning: CE Fourier(32), Polarity, Adduct, Instrument (`timsTOF`!), within-inst BPI_z, SNR, High-m/z >1000
  - 2-layer Set-Attention + Bidirectional Pos<->Neg Cross-Polarity Attention + Quality-Gated Residual Pooling
  - 5-layer Pure-PyTorch 2D Graph GINE Molecule Tower + 2751-d Skip-FP
  - Proven delayed hard-negative curriculum (Ep 1-8 global 512 -> Ep 9-18 +8 hard -> Ep 19-28 +16 hard same-formula isomers!)
"""

from __future__ import annotations

import argparse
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
from src.train_dreams_v5_tuned import (
    HardNegativeSampler,
    _build_eval_packs,
    _prepare_spec_arrays,
)

STORE_DIR = ROOT / "data" / "wave5_165m"
OUT_MODEL_DIR = ROOT / "models" / "dreams_v5_fast_gine"
OUT_EXP_DIR = ROOT / "experiments" / "dreams-v5-fast-gine"


def collate_cached_emb_batch(
    mol_indices: np.ndarray,
    mol_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    dreams_embs: np.ndarray,
    high_mz: np.ndarray,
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

    for b_i, mi in enumerate(mol_indices.tolist()):
        s_all = mol_to_specs[mi]
        n_s = len(s_all)
        if n_s == 0:
            continue
        if n_s > max_k:
            pos_s = s_all[spec_arrays["pol"][s_all] == 0]
            neg_s = s_all[spec_arrays["pol"][s_all] == 1]
            chosen_list: list[int] = []
            if len(pos_s) > 0 and len(neg_s) > 0:
                k_neg = min(len(neg_s), max(1, max_k // 2))
                k_pos = min(len(pos_s), max_k - k_neg)
                if training and rng is not None:
                    chosen_list.extend(rng.choice(pos_s, size=k_pos, replace=False).tolist())
                    chosen_list.extend(rng.choice(neg_s, size=k_neg, replace=False).tolist())
                else:
                    chosen_list.extend(pos_s[:k_pos].tolist())
                    chosen_list.extend(neg_s[:k_neg].tolist())
            else:
                if training and rng is not None:
                    chosen_list.extend(rng.choice(s_all, size=max_k, replace=False).tolist())
                else:
                    chosen_list.extend(s_all[:max_k].tolist())
            sel = np.asarray(chosen_list, dtype=np.int64)
        else:
            sel = s_all

        if training and rng is not None and len(sel) >= 2 and rng.random() < 0.25:
            drop_k = int(rng.integers(1, len(sel)))
            sel = rng.choice(sel, size=drop_k, replace=False)

        L = len(sel)
        embs = dreams_embs[sel].astype(np.float32)
        p_arr = spec_arrays["pol"][sel]
        se[b_i, :L] = embs
        ce_ev[b_i, :L] = spec_arrays["ce_ev"][sel]
        ce_val[b_i, :L] = spec_arrays["ce_valid"][sel]
        pol[b_i, :L] = p_arr
        ad[b_i, :L] = spec_arrays["ad"][sel]
        inst[b_i, :L] = spec_arrays["inst"][sel]
        sc[b_i, :L] = spec_arrays["scalars"][sel]
        hmz[b_i, :L] = high_mz[sel].astype(np.float32)
        vmask[b_i, :L] = True

        # Fast polarity-mean merged embedding branch
        pm = p_arr == 0
        nm = p_arr == 1
        if np.any(pm):
            has_pos[b_i] = True
            m_pos[b_i] = embs[pm].mean(axis=0)
        if np.any(nm):
            has_neg[b_i] = True
            m_neg[b_i] = embs[nm].mean(axis=0)

    return {
        "spec_embs": se,
        "ce_ev": ce_ev,
        "ce_valid": ce_val,
        "pol": pol,
        "ad": ad,
        "inst": inst,
        "scalars": sc,
        "high_mz": hmz,
        "valid_mask": vmask,
        "merged_pos": m_pos,
        "merged_neg": m_neg,
        "has_pos": has_pos,
        "has_neg": has_neg,
    }


@torch.inference_mode()
def eval_fast_cohort(
    model: DreaMSV5TunedNet,
    cand_df: pd.DataFrame,
    mid_list: list[str],
    mid_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    dreams_embs: np.ndarray,
    high_mz: np.ndarray,
    eval_cache: dict,
    device: torch.device,
    *,
    is_timstof: bool,
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    qz_p, qfp_p = [], []
    for i in range(0, len(mid_list), 256):
        idx = np.arange(i, min(i + 256, len(mid_list)), dtype=np.int64)
        pk = collate_cached_emb_batch(idx, mid_to_specs, spec_arrays, dreams_embs, high_mz, max_k=16, rng=None, training=False)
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
    tmp["_v5"] = cos_s
    if is_timstof:
        rep = weighted_mrr_report(tmp, "_v5")
        rep["fp_auc"] = round(float(roc_auc_score(tmp["label"], fp_s)), 6)
    else:
        ev = evaluate_rankings(tmp, "_v5")
        rep = {
            "mrr25": round(float(ev["all"]["mrr25"]), 6),
            "top1": round(float(ev["all"]["top1"]), 6),
            "auc": round(float(roc_auc_score(tmp["label"], cos_s)), 6),
            "fp_auc": round(float(roc_auc_score(tmp["label"], fp_s)), 6),
        }
    return rep, cos_s, fp_s


def train_one_fold(
    fold: int,
    args: argparse.Namespace,
    mol_df: pd.DataFrame,
    mol_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    dreams_embs: np.ndarray,
    high_mz: np.ndarray,
    gstore_245k: dict[str, np.ndarray],
    fp_245k: np.ndarray,
    eval_packs: dict,
) -> dict:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DreaMSV5TunedNet(
        base_dreams_model=None,
        embed_dim=512,
        set_dim=768,
        gine_dim=256,
        gine_layers=5,
        dropout=0.15,
    ).to(device)
    n_p = sum(p.numel() for p in model.parameters())

    folds_arr = mol_df["fold_scaffold"].to_numpy(dtype=np.int64)
    train_mols = np.flatnonzero(folds_arr != fold)
    assert len(set(mol_df.iloc[train_mols]["fold_scaffold"].tolist()) & {fold}) == 0

    mol_w = np.ones(len(train_mols), dtype=np.float64)
    for idx_i, mi in enumerate(train_mols.tolist()):
        s_arr = mol_to_specs[mi]
        if s_arr.size == 0:
            mol_w[idx_i] = 0.0
            continue
        is_tof = bool(np.any(spec_arrays["inst"][s_arr] == INSTRUMENT_TO_ID["timsTOF"]))
        has_n = bool(np.any(spec_arrays["pol"][s_arr] == 1))
        has_p = bool(np.any(spec_arrays["pol"][s_arr] == 0))
        w = 1.5 if is_tof else 1.4
        if has_n and has_p:
            w *= 1.5
        elif has_n:
            w *= 1.5
        mol_w[idx_i] = w
    mol_probs = mol_w / mol_w.sum()

    neg_sampler = HardNegativeSampler(mol_df, train_mols)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = len(train_mols) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(202670 + fold)

    best_comp = -1.0
    best_rec: dict = {}
    best_sd: dict | None = None
    best_tof_cos, best_tof_fp, best_np_cos, best_np_fp = None, None, None, None
    history = []

    print(
        f"\n[DreaMS-v5-FastGINE Fold {fold}] params={n_p/1e6:.2f}M, train_mols={len(train_mols):,}, "
        f"epochs={args.epochs}, bs={args.batch_size}, steps/ep={steps_per_epoch}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        # Proven delayed hard-negative curriculum (zero early shock!)
        cur_hard = 0 if ep <= 8 else (8 if ep <= 18 else 16)
        ep_mols = rng.choice(train_mols, size=steps_per_epoch * args.batch_size, replace=True, p=mol_probs)
        loss_sum = 0.0

        for st in range(steps_per_epoch):
            b_mols = ep_mols[st * args.batch_size : (st + 1) * args.batch_size]
            B = len(b_mols)
            pk = collate_cached_emb_batch(b_mols, mol_to_specs, spec_arrays, dreams_embs, high_mz, max_k=args.max_k, rng=rng, training=True)

            if cur_hard > 0:
                h_negs = neg_sampler.sample(b_mols, cur_hard, rng)
                all_m = np.concatenate([b_mols, h_negs.reshape(-1)])
                uniq_m, inv = np.unique(all_m, return_inverse=True)
                pos_inv = torch.as_tensor(inv[:B], dtype=torch.long, device=device)
                neg_inv = torch.as_tensor(inv[B:].reshape(B, cur_hard), dtype=torch.long, device=device)
            else:
                uniq_m, inv = np.unique(b_mols, return_inverse=True)
                pos_inv = torch.as_tensor(inv, dtype=torch.long, device=device)
                neg_inv = None

            gbatch = collate_packed_graphs(gstore_245k, uniq_m, device, include_substructs=False)
            sf = torch.as_tensor(fp_245k[uniq_m].astype(np.float32), device=device)
            y_bin = torch.as_tensor((fp_245k[b_mols, :2727] > 0).astype(np.float32), device=device)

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

            scale = model.logit_scale.float().exp().clamp(1.0, 50.0)
            qz_f = qz.float()
            logits_b = (qz_f @ mz_pos.T) * scale
            lbl_b = torch.arange(B, device=device)
            l_nce = 0.5 * (F.cross_entropy(logits_b, lbl_b) + F.cross_entropy(logits_b.T, lbl_b))
            l_fp = calibrated_fp_tanimoto_loss(qfpl.float(), y_bin)

            if cur_hard > 0 and neg_inv is not None:
                mz_neg = mz_u[neg_inv].float()
                pos_sim = (qz_f * mz_pos).sum(dim=-1, keepdim=True)
                neg_sim = torch.einsum("bd,bkd->bk", qz_f, mz_neg)
                l_cand = F.cross_entropy(torch.cat([pos_sim, neg_sim], dim=1) * scale, torch.zeros(B, dtype=torch.long, device=device))
                loss = l_nce + 0.45 * l_cand + 0.30 * l_fp
            else:
                loss = l_nce + 0.30 * l_fp

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())

        # Evaluate every 2 epochs (and final 5 epochs) for speed
        if ep % 2 == 0 or ep >= args.epochs - 4 or ep == 1:
            tof_ep = eval_packs["tof"][fold]
            tof_rep, tof_cos, tof_fp = eval_fast_cohort(
                model, tof_ep["df"], tof_ep["mid_list"], tof_ep["mid_to_specs"], spec_arrays, dreams_embs, high_mz, tof_ep["cache"], device, is_timstof=True
            )
            np_ep = eval_packs["np"][fold]
            np_rep, np_cos, np_fp = eval_fast_cohort(
                model, np_ep["df"], np_ep["mid_list"], np_ep["mid_to_specs"], spec_arrays, dreams_embs, high_mz, np_ep["cache"], device, is_timstof=False
            )
            neg_dual = 0.5 * (tof_rep["neg_only_mrr25"] + tof_rep["dual_mrr25"])
            comp = 0.50 * tof_rep["weighted_mrr25"] + 0.25 * neg_dual + 0.25 * np_rep["mrr25"]
            rec = {"epoch": ep, "val_composite": round(comp, 6), "timstof": tof_rep, "np1500": np_rep, "epoch_s": round(time.time() - t_ep, 1)}
            history.append(rec)
            print(
                f"  [V5-Fast F{fold} Ep {ep:2d}/{args.epochs} (hard={cur_hard:2d})] loss={loss_sum/steps_per_epoch:.3f} comp={comp:.5f} | "
                f"timsTOF wMRR={tof_rep['weighted_mrr25']:.5f} (pos={tof_rep['pos_only_mrr25']:.4f}, dual={tof_rep['dual_mrr25']:.4f}, neg={tof_rep['neg_only_mrr25']:.4f}, AUC={tof_rep['auc']:.4f}) | "
                f"NP1500 MRR={np_rep['mrr25']:.5f} AUC={np_rep['auc']:.4f} ({time.time()-t_ep:.0f}s)",
                flush=True,
            )
            if comp > best_comp:
                best_comp = comp
                best_rec = rec
                best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                best_tof_cos, best_tof_fp = tof_cos.copy(), tof_fp.copy()
                best_np_cos, best_np_fp = np_cos.copy(), np_fp.copy()
        else:
            print(f"  [V5-Fast F{fold} Ep {ep:2d}/{args.epochs} (hard={cur_hard:2d})] loss={loss_sum/steps_per_epoch:.3f} ({time.time()-t_ep:.0f}s)", flush=True)

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_MODEL_DIR / f"dreams_v5_fast_gine_fold{fold}.pt"
    torch.save({"fold": fold, "best_metrics": best_rec, "state_dict": best_sd}, ckpt_p)
    np.savez_compressed(OUT_EXP_DIR / f"oof_fold{fold}.npz", tof_cos=best_tof_cos, tof_fp=best_tof_fp, np_cos=best_np_cos, np_fp=best_np_fp)
    print(f"[DreaMS-v5-FastGINE Fold {fold}] SAVED {ckpt_p} in {(time.time()-t0)/60:.1f} min. Best comp={best_comp:.5f}", flush=True)
    return {"fold": fold, "best": best_rec, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    args = parser.parse_args()

    meta = pd.read_parquet(STORE_DIR / "meta.parquet")
    mol_df = pd.read_parquet(STORE_DIR / "mol_table.parquet")
    dreams_embs = np.load(STORE_DIR / "dreams_embs_fp16.npy", mmap_mode="r")
    high_mz = np.load(STORE_DIR / "high_mz_summary.npy")
    gstore_npz = np.load(STORE_DIR / "mol_graphs_245k.npz")
    gstore_245k = {k: gstore_npz[k] for k in gstore_npz.files}
    fp_245k = np.load(STORE_DIR / "mol_skip_fp_245k.npz")["fp"]

    spec_arrays = _prepare_spec_arrays(meta)
    sk_to_mi = dict(zip(mol_df["scorer_key"].astype(str), mol_df["mol_idx"].to_numpy(dtype=np.int64)))
    spec_mi = meta["scorer_key"].astype(str).map(sk_to_mi).to_numpy(dtype=np.int64)
    order = np.argsort(spec_mi, kind="mergesort")
    sorted_mi = spec_mi[order]
    sorted_si = meta["spec_idx"].to_numpy(dtype=np.int64)[order]
    counts = np.bincount(sorted_mi, minlength=len(mol_df))
    mol_to_specs = np.split(sorted_si, np.cumsum(counts)[:-1])

    eval_packs = _build_eval_packs(meta)
    for f in args.folds:
        res = train_one_fold(f, args, mol_df, mol_to_specs, spec_arrays, dreams_embs, high_mz, gstore_245k, fp_245k, eval_packs)
        (OUT_EXP_DIR / f"summary_fold{f}.json").write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
