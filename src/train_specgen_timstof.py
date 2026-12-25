#!/usr/bin/env python3
"""Wave-6 Orthogonal Paradigm Trainer: `TimSTOF-SpecGen` (100% Non-NIST Forward Generative MS/MS Simulator).

Trains `TimSTOFSpecGenNet` across ALL 2.54M clean real spectra (`wave5_165m` + `wave6_extra_real`,
0% NIST, 0% synthetic trap, 0 eval overlap) using the exact same anti-distribution-shift protocol
(`65% timsTOF / 20% internal other / 15% extra real NP+MassBank` + 12% FiLM source/inst dropout,
locking `source_id=0` at validation/test inference!).

At evaluation, predicts forward `(frag_1024, nl_1024)` spectra for every candidate conditioned on each
query spectrum's `(CE, polarity, adduct, instrument)` and scores via exact Fragment Cosine + Neutral-Loss
Cosine + Spectral Entropy Similarity -> saves strict 5-fold OOF on `timsTOF-2000` & `NP1500`!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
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
from src.mol_graph_cache import collate_packed_graphs
from src.rawpeak_flare_v2_arch import SOURCE_TO_ID_V6
from src.specgen_arch import TimSTOFSpecGenNet, bin_spectra_frag_nl_torch, spectral_entropy_similarity
from src.train_dreams_v5_tuned import _prepare_spec_arrays
from src.train_rawpeak_flare import _build_flare_eval_packs
from src.train_rawpeak_flare_v2 import _merge_graph_stores, _prepare_extra_spec_arrays
from src.wave5_runtime import _featurize_skip_fp_2751_rt

W5_DIR = ROOT / "data" / "wave5_165m"
W6_DIR = ROOT / "data" / "wave6_extra_real"
OUT_MODEL_DIR = ROOT / "models" / "specgen_timstof"
OUT_EXP_DIR = ROOT / "experiments" / "specgen-timstof"


def _fp_chunk(smis: list[str]) -> np.ndarray:
    return _featurize_skip_fp_2751_rt(smis).astype(np.float16)


def ensure_extra_skip_fp(w6_mol: pd.DataFrame) -> np.ndarray:
    p = W6_DIR / "mol_skip_fp_extra.npz"
    if p.is_file():
        return np.load(p)["fp"]
    t0 = time.time()
    smis = w6_mol["smiles"].astype(str).tolist()
    chunks = [smis[i : i + 1024] for i in range(0, len(smis), 1024)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(_fp_chunk, chunks))
    fp = np.concatenate(parts, axis=0)
    np.savez_compressed(p, fp=fp, masses=w6_mol["exact_mass"].to_numpy(dtype=np.float32))
    print(f"[SpecGen] Built extra Skip-FP cache {fp.shape} in {time.time()-t0:.1f}s -> {p}", flush=True)
    return fp


@torch.inference_mode()
def evaluate_specgen_cohort(
    model: TimSTOFSpecGenNet,
    cand_df: pd.DataFrame,
    mid_list: list[str],
    mid_to_specs: list[np.ndarray],
    spec_arrays: dict[str, np.ndarray],
    peaks_mz: np.ndarray,
    peaks_int: np.ndarray,
    eval_cache: dict,
    skip_fp_u: np.ndarray,
    device: torch.device,
    *,
    is_timstof: bool,
    max_specs_per_mol: int = 8,
) -> tuple[dict, np.ndarray]:
    model.eval()
    gstore = eval_cache["gstore"]
    n_u = len(gstore["node_ptr"]) - 1

    mol_h_l = []
    for i in range(0, n_u, 512):
        idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
        gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
        sf = torch.as_tensor(skip_fp_u[idx], dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            mh = model.encode_molecules(gb, sf)
        mol_h_l.append(mh.float().cpu())
    MOL_H = torch.cat(mol_h_l, dim=0)  # [n_u, H]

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
    cond_l, tf_l, tn_l = [], [], []
    prec_sel = spec_arrays["prec"][sel_idx]
    for i in range(0, len(sel_idx), 512):
        si = sel_idx[i : i + 512]
        pmz_t = torch.as_tensor(peaks_mz[si].astype(np.float32), device=device)
        pit_t = torch.as_tensor(peaks_int[si].astype(np.float32), device=device)
        pr_t = torch.as_tensor(spec_arrays["prec"][si], device=device)
        tf, tn = bin_spectra_frag_nl_torch(pmz_t, pit_t, pr_t)
        src_zero = torch.zeros(len(si), dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ch = model.encode_condition(
                torch.as_tensor(spec_arrays["ce_ev"][si], device=device),
                torch.as_tensor(spec_arrays["ce_valid"][si], device=device),
                torch.as_tensor(spec_arrays["pol"][si], device=device),
                torch.as_tensor(spec_arrays["ad"][si], device=device),
                torch.as_tensor(spec_arrays["inst"][si], device=device),
                pr_t,
                source_id=src_zero,
            )
        cond_l.append(ch.float().cpu())
        tf_l.append(tf.cpu())
        tn_l.append(tn.cpu())
    COND_H = torch.cat(cond_l, dim=0)
    TRUE_F = torch.cat(tf_l, dim=0)
    TRUE_N = torch.cat(tn_l, dim=0)
    PREC_T = torch.as_tensor(prec_sel, dtype=torch.float32)

    row_qi = eval_cache["row_qi"]
    row_si = eval_cache["row_si"]
    pair_r, pair_sp, pair_c = [], [], []
    for r_i, (qi, si) in enumerate(zip(row_qi.tolist(), row_si.tolist())):
        s0, s1 = mol_spec_slices[qi]
        for sp_pos in range(s0, s1):
            pair_r.append(r_i)
            pair_sp.append(sp_pos)
            pair_c.append(si)

    pair_r_arr = np.asarray(pair_r, dtype=np.int64)
    pair_sp_arr = np.asarray(pair_sp, dtype=np.int64)
    pair_c_arr = np.asarray(pair_c, dtype=np.int64)

    sc_sum = np.zeros(len(cand_df), dtype=np.float64)
    sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
    for i in range(0, len(pair_r_arr), 2048):
        sp_b = pair_sp_arr[i : i + 2048]
        c_b = pair_c_arr[i : i + 2048]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pf, pn = model.decode_spectra(MOL_H[c_b].to(device), COND_H[sp_b].to(device), PREC_T[sp_b].to(device))
        tf_b = TRUE_F[sp_b].to(device)
        tn_b = TRUE_N[sp_b].to(device)
        cos_f = (pf * tf_b).sum(dim=-1)
        cos_n = (pn * tn_b).sum(dim=-1)
        ent_f = spectral_entropy_similarity(pf, tf_b)
        ent_n = spectral_entropy_similarity(pn, tn_b)
        sim = (0.40 * cos_f + 0.30 * cos_n + 0.15 * ent_f + 0.15 * ent_n).cpu().numpy()
        np.add.at(sc_sum, pair_r_arr[i : i + 2048], sim)
        np.add.at(sc_cnt, pair_r_arr[i : i + 2048], 1.0)

    scores = (sc_sum / np.maximum(sc_cnt, 1.0)).astype(np.float32)
    tmp = cand_df.copy()
    tmp["_sg"] = scores
    if is_timstof:
        rep = weighted_mrr_report(tmp, "_sg")
    else:
        ev = evaluate_rankings(tmp, "_sg")
        rep = {
            "mrr25": round(float(ev["all"]["mrr25"]), 6),
            "top1": round(float(ev["all"]["top1"]), 6),
            "auc": round(float(roc_auc_score(tmp["label"], scores)), 6),
        }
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
    w5_m2s: list[np.ndarray],
    w6_m2s: list[np.ndarray],
    w5_spec: dict[str, np.ndarray],
    w6_spec: dict[str, np.ndarray],
    w5_peaks: tuple[np.ndarray, np.ndarray],
    w6_peaks: tuple[np.ndarray, np.ndarray],
    gstore_all: dict[str, np.ndarray],
    fp_all: np.ndarray,
    eval_packs: dict,
    eval_skip_fps: dict,
) -> dict:
    t_f0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TimSTOFSpecGenNet(hidden_dim=384, gine_dim=192, gine_layers=4, skip_fp_dim=2751, dropout=0.12).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in model.parameters())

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

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    B = args.batch_size
    steps_per_epoch = args.specs_per_epoch // B
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(80, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    rng = np.random.default_rng(202677 + fold)

    n_b0 = int(round(B * 0.65))
    n_b1 = int(round(B * 0.20))
    n_b2 = B - n_b0 - n_b1

    w5_mz, w5_it = w5_peaks
    w6_mz, w6_it = w6_peaks
    best_comp = -1.0
    best_rec, best_sd = {}, None
    best_tof_s, best_np_s = None, None
    history = []

    print(
        f"\n[TimSTOF-SpecGen Fold {fold}] params={n_p/1e6:.2f}M, batch={B} ({n_b0}/{n_b1}/{n_b2}), "
        f"epochs={args.epochs}, steps/ep={steps_per_epoch}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        loss_sum, cf_sum, cn_sum, ent_sum = 0.0, 0.0, 0.0, 0.0
        ep_b0 = rng.choice(b0_m, size=steps_per_epoch * n_b0, replace=True, p=b0_p)
        ep_b1 = rng.choice(b1_m, size=steps_per_epoch * n_b1, replace=True, p=b1_p)
        ep_b2 = rng.choice(b2_m, size=steps_per_epoch * n_b2, replace=True, p=b2_p)

        for st in range(steps_per_epoch):
            b_mols = np.concatenate(
                [ep_b0[st * n_b0 : (st + 1) * n_b0], ep_b1[st * n_b1 : (st + 1) * n_b1], ep_b2[st * n_b2 : (st + 1) * n_b2]],
                axis=0,
            )
            pmz_b = np.zeros((B, 150), dtype=np.float32)
            pit_b = np.zeros((B, 150), dtype=np.float32)
            prec_b = np.zeros(B, dtype=np.float32)
            ce_b = np.zeros(B, dtype=np.float32)
            cev_b = np.zeros(B, dtype=np.float32)
            pol_b = np.zeros(B, dtype=np.int64)
            ad_b = np.zeros(B, dtype=np.int64)
            inst_b = np.zeros(B, dtype=np.int64)
            src_b = np.zeros(B, dtype=np.int64)

            for bi, mi in enumerate(b_mols.tolist()):
                if mi < n_w5_mols:
                    s_arr = w5_m2s[mi]
                    si = int(s_arr[rng.integers(0, len(s_arr))])
                    pmz_b[bi] = w5_mz[si]
                    pit_b[bi] = w5_it[si]
                    prec_b[bi] = w5_spec["prec"][si]
                    ce_b[bi] = w5_spec["ce_ev"][si]
                    cev_b[bi] = w5_spec["ce_valid"][si]
                    pol_b[bi] = w5_spec["pol"][si]
                    ad_b[bi] = w5_spec["ad"][si]
                    inst_b[bi] = w5_spec["inst"][si]
                    src_b[bi] = 0 if inst_b[bi] == INSTRUMENT_TO_ID["timsTOF"] else 1
                else:
                    s_arr = w6_m2s[mi - n_w5_mols]
                    si = int(s_arr[rng.integers(0, len(s_arr))])
                    pmz_b[bi] = w6_mz[si]
                    pit_b[bi] = w6_it[si]
                    prec_b[bi] = w6_spec["prec"][si]
                    ce_b[bi] = w6_spec["ce_ev"][si]
                    cev_b[bi] = w6_spec["ce_valid"][si]
                    pol_b[bi] = w6_spec["pol"][si]
                    ad_b[bi] = w6_spec["ad"][si]
                    inst_b[bi] = w6_spec["inst"][si]
                    src_b[bi] = w6_spec["src"][si]

            dom_drop = rng.random(B) < 0.12
            src_b[dom_drop] = SOURCE_TO_ID_V6["unknown"]
            inst_b[dom_drop] = INSTRUMENT_TO_ID["Other"]

            gb = collate_packed_graphs(gstore_all, b_mols, device, include_substructs=False)
            sf = torch.as_tensor(fp_all[b_mols], dtype=torch.float32, device=device)
            pr_t = torch.as_tensor(prec_b, device=device)
            tf, tn = bin_spectra_frag_nl_torch(torch.as_tensor(pmz_b, device=device), torch.as_tensor(pit_b, device=device), pr_t)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                mh = model.encode_molecules(gb, sf)
                ch = model.encode_condition(
                    torch.as_tensor(ce_b, device=device),
                    torch.as_tensor(cev_b, device=device),
                    torch.as_tensor(pol_b, device=device),
                    torch.as_tensor(ad_b, device=device),
                    torch.as_tensor(inst_b, device=device),
                    pr_t,
                    source_id=torch.as_tensor(src_b, device=device),
                )
                pf, pn = model.decode_spectra(mh, ch, pr_t)

            cos_f = (pf * tf).sum(dim=-1).mean()
            cos_n = (pn * tn).sum(dim=-1).mean()
            ent_f = spectral_entropy_similarity(pf, tf).mean()
            ent_n = spectral_entropy_similarity(pn, tn).mean()
            loss = 0.40 * (1.0 - cos_f) + 0.30 * (1.0 - cos_n) + 0.15 * (1.0 - ent_f) + 0.15 * (1.0 - ent_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                for pe, pc in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(0.995).add_(pc.data, alpha=0.005)

            loss_sum += float(loss.item())
            cf_sum += float(cos_f.item())
            cn_sum += float(cos_n.item())
            ent_sum += 0.5 * float(ent_f.item() + ent_n.item())

        eval_net = ema_model if ep >= 6 else model
        tof_ep = eval_packs["tof"][fold]
        tof_rep, tof_s = evaluate_specgen_cohort(
            eval_net, tof_ep["df"], tof_ep["mid_list"], tof_ep["mid_to_specs"],
            w5_spec, w5_mz, w5_it, tof_ep["cache"], eval_skip_fps["tof"][fold], device, is_timstof=True,
        )
        np_ep = eval_packs["np"][fold]
        np_rep, np_s = evaluate_specgen_cohort(
            eval_net, np_ep["df"], np_ep["mid_list"], np_ep["mid_to_specs"],
            w5_spec, w5_mz, w5_it, np_ep["cache"], eval_skip_fps["np"][fold], device, is_timstof=False,
        )
        neg_dual = 0.5 * (tof_rep["neg_only_mrr25"] + tof_rep["dual_mrr25"])
        comp = 0.50 * tof_rep["weighted_mrr25"] + 0.25 * neg_dual + 0.25 * np_rep["mrr25"]
        rec = {
            "epoch": ep, "val_composite": round(comp, 6), "timstof": tof_rep, "np1500": np_rep,
            "train_cos_frag": round(cf_sum / steps_per_epoch, 4), "train_cos_nl": round(cn_sum / steps_per_epoch, 4),
            "epoch_s": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        print(
            f"  [SpecGen F{fold} Ep {ep:2d}/{args.epochs} ({time.time()-t_ep:.0f}s)] "
            f"tr_cos=(f:{cf_sum/steps_per_epoch:.3f}, nl:{cn_sum/steps_per_epoch:.3f}, ent:{ent_sum/steps_per_epoch:.3f}) | "
            f"timsTOF wMRR={tof_rep['weighted_mrr25']:.5f} (pos={tof_rep['pos_only_mrr25']:.4f}, dual={tof_rep['dual_mrr25']:.4f}, neg={tof_rep['neg_only_mrr25']:.4f}, AUC={tof_rep['auc']:.4f}, rho={tof_rep.get('spearman_vs_dreams34')}) | "
            f"NP1500 MRR={np_rep['mrr25']:.5f}",
            flush=True,
        )
        if comp > best_comp:
            best_comp = comp
            best_rec = rec
            best_sd = {k: v.detach().cpu() for k, v in eval_net.state_dict().items()}
            best_tof_s, best_np_s = tof_s.copy(), np_s.copy()

    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_p = OUT_MODEL_DIR / f"specgen_timstof_fold{fold}.pt"
    torch.save({"fold": fold, "best_metrics": best_rec, "state_dict": best_sd}, ckpt_p)
    np.savez_compressed(OUT_EXP_DIR / f"oof_fold{fold}.npz", tof_scores=best_tof_s, np_scores=best_np_s)
    print(f"[TimSTOF-SpecGen Fold {fold}] SAVED {ckpt_p} in {(time.time()-t_f0)/60:.1f} min. Best comp={best_comp:.5f}", flush=True)
    return {"fold": fold, "best": best_rec, "history": history}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--specs-per-epoch", type=int, default=204800)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    args = parser.parse_args()

    w5_meta = pd.read_parquet(W5_DIR / "meta.parquet")
    w5_mol = pd.read_parquet(W5_DIR / "mol_table.parquet")
    w5_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    w5_it = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    g5 = {k: v for k, v in np.load(W5_DIR / "mol_graphs_245k.npz").items()}
    fp5 = np.load(W5_DIR / "mol_skip_fp_245k.npz")["fp"]

    w6_meta = pd.read_parquet(W6_DIR / "meta.parquet")
    w6_mol = pd.read_parquet(W6_DIR / "mol_table.parquet")
    w6_mz = np.load(W6_DIR / "peaks_mz.npy", mmap_mode="r")
    w6_it = np.load(W6_DIR / "peaks_int.npy", mmap_mode="r")
    g6 = {k: v for k, v in np.load(W6_DIR / "mol_graphs_extra.npz").items()}
    fp6 = ensure_extra_skip_fp(w6_mol)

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
    eval_packs = _build_flare_eval_packs(w5_meta)

    # Precompute skip_fp for eval unique SMILES once
    eval_skip_fps = {"tof": {}, "np": {}}
    for f in args.folds:
        for key in ("tof", "np"):
            u_smis = eval_packs[key][f]["cache"]["u_smis"]
            eval_skip_fps[key][f] = _featurize_skip_fp_2751_rt(u_smis)

    for f in args.folds:
        res = train_one_fold(
            f, args, mol_df_all, n_w5_mols, w5_m2s, w6_m2s,
            w5_spec, w6_spec, (w5_mz, w5_it), (w6_mz, w6_it),
            gstore_all, fp_all, eval_packs, eval_skip_fps,
        )
        (OUT_EXP_DIR / f"summary_fold{f}.json").write_text(json.dumps(res, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
