#!/usr/bin/env python3
"""Step 3-5 of S26-FwdResid-SlateDiff Pilot:
Train Arm 1 (S20-only), Arm 2 (S20+V9+V10 NoTan & WithTan), and Control (TanOnly),
calibrate temperature & fusion lambda strictly on 5 nested clean dev folds,
and execute the complete 11-Criterion Codex Pass/Kill Audit Suite.

STRICTLY PURE FP32 (`torch.float32`, zero autocast) and READ-ONLY on `experiments/cv42_ruler/`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_eval_ruler import _col_dict, live_gl_fuse, paired_boot, structure_clustered_boot
from scripts.s26_extract_residuals import N_BB, N_PHYS, P_MAX, project_coalesced_to_obs
from src.s26_slatediff_model import S26FwdResidSlateDiff, slatediff_loss

OUT_DIR = ROOT / "experiments/s26_fwdresid_slatediff"
CACHE_DIR = OUT_DIR / "cache"
CKPT_DIR = OUT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"
TOF_JN_SCORES = OUT_DIR / "tof2k_jn_scores"
CV42_MANIFEST = ROOT / "experiments/cv42_ruler/cv42_manifest.json"
EXPECTED_CV42_SHA = "7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a"

BOOT_SEED = 20261206
N_BOOT = 10000


def set_strict_fp32(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def murcko_scaffold(smi: str) -> str:
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return f"BAD:{smi}"
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf if scaf else f"ACYCLIC:{Chem.MolToSmiles(mol, isomericSmiles=False)}"
    except Exception:
        return f"ERR:{smi}"


class CachedSplit:
    """In-memory accessor for `<split>_resid.npz` with O(1) slate slicing & fast GPU collation."""

    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        d = np.load(path, allow_pickle=True)
        self.slate_ids = [str(x) for x in d["slate_ids"].tolist()]
        self.K_arr = d["K_arr"].astype(np.int32)
        self.S_arr = d["S_arr"].astype(np.int32)
        self.true_pos = d["true_pos"].astype(np.int32)
        self.dev_fold = d["dev_fold"].astype(np.int32)
        self.cand_off = d["cand_off"].astype(np.int64)
        self.spec_off = d["spec_off"].astype(np.int64)
        self.ks_off = d["ks_off"].astype(np.int64)
        self.pair_off = d["pair_off"].astype(np.int64)
        self.obs_mz = d["obs_mz"].astype(np.float32)
        self.obs_q = d["obs_q"].astype(np.float32)
        self.obs_valid = d["obs_valid"].astype(bool)
        self.spec_meta = d["spec_meta"].astype(np.float32)
        self.p_hat = d["p_hat"]  # float16
        self.matched_bits = d["matched_bits"]  # uint8
        self.err_ppm_q = d["err_ppm_q"]  # int8
        self.spec_phys = d["spec_phys"].astype(np.float32)
        self.pred_cos = d["pred_cos"]  # float16
        self.tanimoto = d["tanimoto"]  # float16
        self.N = len(self.K_arr)

        # Precompute per-slate scalar forward baseline scores (for curriculum hard-decoy K=8 slicing!)
        self.scalar_s20 = []
        self.scalar_4bb = []
        for si in range(self.N):
            K, S = int(self.K_arr[si]), int(self.S_arr[si])
            if S == 0:
                self.scalar_s20.append(np.zeros(K, dtype=np.float32))
                self.scalar_4bb.append(np.zeros(K, dtype=np.float32))
                continue
            sub = self.spec_phys[self.ks_off[si] : self.ks_off[si + 1]].reshape(K, S, N_BB, N_PHYS)
            s0 = (0.55 * sub[:, :, 0, 10] + 0.45 * sub[:, :, 0, 11]).mean(axis=1)
            s1 = (0.55 * sub[:, :, 1, 10] + 0.45 * sub[:, :, 1, 11]).mean(axis=1)
            s2 = sub[:, :, 2, 10].mean(axis=1)
            s3 = sub[:, :, 3, 10].mean(axis=1)
            z = lambda v: (v - v.mean()) / (v.std() + 1e-8)
            self.scalar_s20.append((0.5 * z(s0) + 0.5 * z(s1)).astype(np.float32))
            self.scalar_4bb.append((0.25 * z(s0) + 0.25 * z(s1) + 0.25 * z(s2) + 0.25 * z(s3)).astype(np.float32))

    def collate_indices(
        self,
        idxs: list[int] | np.ndarray,
        device: torch.device,
        k_cap: int = 0,
        rng: np.random.Generator | None = None,
    ) -> tuple[dict[str, torch.Tensor], np.ndarray]:
        """Build padded FP32 batch dict on `device` + true_pos array."""
        B = len(idxs)
        sel_cands: list[np.ndarray] = []
        new_tp = np.full(B, -1, dtype=np.int64)
        for bi, si in enumerate(idxs):
            K = int(self.K_arr[si])
            tp = int(self.true_pos[si])
            if k_cap > 0 and K > k_cap and tp >= 0:
                # Keep truth + top-(k_cap-1) hardest decoys by scalar 4BB score, then randomly permute!
                sc = self.scalar_4bb[si].copy()
                sc[tp] = -1e9
                top_dec = np.argsort(-sc, kind="mergesort")[: k_cap - 1]
                sub_c = np.concatenate([np.array([tp], dtype=np.int64), top_dec])
                if rng is not None:
                    sub_c = sub_c[rng.permutation(len(sub_c))]
                sel_cands.append(sub_c)
                new_tp[bi] = int(np.flatnonzero(sub_c == tp)[0])
            else:
                sub_c = np.arange(K, dtype=np.int64)
                if rng is not None and tp >= 0:
                    # Randomly permute candidate order during training to enforce zero position bias!
                    sub_c = sub_c[rng.permutation(K)]
                    new_tp[bi] = int(np.flatnonzero(sub_c == tp)[0])
                else:
                    new_tp[bi] = tp
                sel_cands.append(sub_c)

        K_max = max(max(len(c) for c in sel_cands), 2)
        S_max = max(max(int(self.S_arr[si]) for si in idxs), 1)
        # Dynamic P_max within batch to save compute!
        P_max = 1
        for si in idxs:
            s0, s1 = int(self.spec_off[si]), int(self.spec_off[si + 1])
            if s1 > s0:
                lv = int(self.obs_valid[s0:s1].sum(axis=1).max())
                # obs_valid is packed left-aligned [:pt]
                P_max = max(P_max, lv)
        P_max = min(P_MAX, max(P_max, 1))

        obs_mz = np.zeros((B, S_max, P_max), dtype=np.float32)
        obs_q = np.zeros((B, S_max, P_max), dtype=np.float32)
        obs_valid = np.zeros((B, S_max, P_max), dtype=bool)
        spec_meta = np.zeros((B, S_max, 7), dtype=np.float32)
        spec_valid = np.zeros((B, S_max), dtype=bool)
        cand_valid = np.zeros((B, K_max), dtype=bool)
        p_hat = np.zeros((B, K_max, S_max, P_max, N_BB), dtype=np.float32)
        matched = np.zeros((B, K_max, S_max, P_max, N_BB), dtype=np.float32)
        err_norm = np.zeros((B, K_max, S_max, P_max, N_BB), dtype=np.float32)
        spec_phys = np.zeros((B, K_max, S_max, N_BB, N_PHYS), dtype=np.float32)
        pred_cos = np.zeros((B, K_max, K_max, N_BB), dtype=np.float32)
        tanimoto = np.zeros((B, K_max, K_max), dtype=np.float32)

        for bi, si in enumerate(idxs):
            K_orig = int(self.K_arr[si])
            S = int(self.S_arr[si])
            sub_c = sel_cands[bi]
            Kc = len(sub_c)
            cand_valid[bi, :Kc] = True

            p0, p1 = int(self.pair_off[si]), int(self.pair_off[si + 1])
            pc_full = self.pred_cos[p0:p1].reshape(K_orig, K_orig, N_BB).astype(np.float32)
            tn_full = self.tanimoto[p0:p1].reshape(K_orig, K_orig).astype(np.float32)
            pred_cos[bi, :Kc, :Kc] = pc_full[np.ix_(sub_c, sub_c)]
            tanimoto[bi, :Kc, :Kc] = tn_full[np.ix_(sub_c, sub_c)]

            if S == 0:
                continue
            s0, s1 = int(self.spec_off[si]), int(self.spec_off[si + 1])
            obs_mz[bi, :S, :P_max] = self.obs_mz[s0:s1, :P_max]
            obs_q[bi, :S, :P_max] = self.obs_q[s0:s1, :P_max]
            obs_valid[bi, :S, :P_max] = self.obs_valid[s0:s1, :P_max]
            spec_meta[bi, :S] = self.spec_meta[s0:s1]
            spec_valid[bi, :S] = True

            k0, k1 = int(self.ks_off[si]), int(self.ks_off[si + 1])
            ph_sub = self.p_hat[k0:k1, :P_max, :].reshape(K_orig, S, P_max, N_BB)[sub_c].astype(np.float32)
            mb_sub = self.matched_bits[k0:k1, :P_max].reshape(K_orig, S, P_max)[sub_c]
            eq_sub = self.err_ppm_q[k0:k1, :P_max, :].reshape(K_orig, S, P_max, N_BB)[sub_c].astype(np.float32) / 127.0
            py_sub = self.spec_phys[k0:k1].reshape(K_orig, S, N_BB, N_PHYS)[sub_c]

            p_hat[bi, :Kc, :S] = ph_sub
            for b_i in range(N_BB):
                matched[bi, :Kc, :S, :, b_i] = ((mb_sub & (1 << b_i)) != 0).astype(np.float32)
            err_norm[bi, :Kc, :S] = eq_sub
            spec_phys[bi, :Kc, :S] = py_sub

        batch = {
            "obs_mz": torch.from_numpy(obs_mz).to(device),
            "obs_q": torch.from_numpy(obs_q).to(device),
            "obs_valid": torch.from_numpy(obs_valid).to(device),
            "spec_meta": torch.from_numpy(spec_meta).to(device),
            "spec_valid": torch.from_numpy(spec_valid).to(device),
            "cand_valid": torch.from_numpy(cand_valid).to(device),
            "p_hat": torch.from_numpy(p_hat).to(device),
            "matched": torch.from_numpy(matched).to(device),
            "err_norm": torch.from_numpy(err_norm).to(device),
            "spec_phys": torch.from_numpy(spec_phys).to(device),
            "pred_cos": torch.from_numpy(pred_cos).to(device),
            "tanimoto": torch.from_numpy(tanimoto).to(device),
        }
        return batch, new_tp


@torch.inference_mode()
def predict_split(
    model: S26FwdResidSlateDiff,
    split: CachedSplit,
    device: torch.device,
    batch_size: int = 32,
) -> list[np.ndarray]:
    """Run Pure-FP32 inference over all slates in `split`; returns list of (K,) float64 score arrays."""
    model.eval()
    preds: list[np.ndarray] = []
    for st in range(0, split.N, batch_size):
        idxs = list(range(st, min(st + batch_size, split.N)))
        batch, _ = split.collate_indices(idxs, device, k_cap=0, rng=None)
        lg = model(batch).float().cpu().numpy()
        for bi, si in enumerate(idxs):
            K = int(split.K_arr[si])
            preds.append(lg[bi, :K].astype(np.float64))
    return preds


def eval_standalone_mrr(preds: list[np.ndarray], true_pos: np.ndarray) -> tuple[float, float, np.ndarray]:
    rrs = np.zeros(len(preds), dtype=np.float64)
    top1 = np.zeros(len(preds), dtype=np.float64)
    for i, sc in enumerate(preds):
        tp = int(true_pos[i])
        if tp < 0:
            continue
        ord_k = np.argsort(-sc, kind="mergesort")
        rk = int(np.flatnonzero(ord_k == tp)[0]) + 1
        rrs[i] = 1.0 / rk if rk <= 25 else 0.0
        top1[i] = 1.0 if rk == 1 else 0.0
    return float(rrs.mean()), float(top1.mean()), rrs


def train_one_model(
    arm_name: str,
    active_bbs: tuple[int, ...],
    use_tanimoto: bool,
    tanimoto_only: bool,
    seed: int,
    train_sp: CachedSplit,
    dev_sp: CachedSplit,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 6e-4,
) -> tuple[S26FwdResidSlateDiff, dict]:
    ckpt_path = CKPT_DIR / f"{arm_name}_s{seed}.pt"
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = S26FwdResidSlateDiff(**ck["cfg"]).to(device).float().eval()
        model.load_state_dict(ck["state_dict"], strict=True)
        print(f"  [RESUME {arm_name} s{seed}] Loaded existing ckpt {ckpt_path.name} (best_ep={ck['best_epoch']}, dev_mrr={ck['best_dev_mrr']:.5f})", flush=True)
        return model, {"best_epoch": ck["best_epoch"], "best_dev_mrr": round(float(ck["best_dev_mrr"]), 5), "elapsed_s": 0.0, "resumed": True, "history": ck.get("history", [])}

    t0 = time.time()
    set_strict_fp32(seed)
    rng = np.random.default_rng(seed)

    model = S26FwdResidSlateDiff(
        active_bbs=active_bbs,
        d=128,
        n_heads=4,
        d_pair=96,
        n_peak_layers=2,
        n_rel_layers=3,
        dropout=0.12,
        use_tanimoto=use_tanimoto,
        tanimoto_only=tanimoto_only,
    ).to(device).float()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    valid_train_idxs = np.flatnonzero((train_sp.true_pos >= 0) & (train_sp.S_arr > 0) & (train_sp.K_arr >= 2))
    steps_per_ep = max(1, (len(valid_train_idxs) + batch_size - 1) // batch_size)
    tot_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=tot_steps, pct_start=0.12, anneal_strategy="cos")

    # Curriculum: first 35% of epochs at K<=8, remaining 65% at full K (8..25, >=50% steps at K=16/25!)
    curric_ep = max(1, int(round(epochs * 0.35)))

    best_dev_mrr = -1.0
    best_ep = 0
    best_state = None
    hist = []

    for ep in range(1, epochs + 1):
        model.train()
        k_cap = 8 if ep <= curric_ep else 0
        perm = rng.permutation(valid_train_idxs)
        loss_acc = ce_acc = pr_acc = 0.0
        n_b = 0
        for st in range(0, len(perm), batch_size):
            idxs = perm[st : st + batch_size]
            if len(idxs) < 2:
                continue
            batch, tp_np = train_sp.collate_indices(idxs, device, k_cap=k_cap, rng=rng)
            tp_t = torch.from_numpy(tp_np).to(device=device, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            lg = model(
                batch,
                bb_drop_prob=(0.25 if (len(active_bbs) >= 2 and not tanimoto_only) else 0.0),
                spec_drop_prob=(0.25 if not tanimoto_only else 0.0),
                intensity_jitter=(not tanimoto_only),
            )
            loss, l_ce, l_pr = slatediff_loss(
                lg, tp_t, batch["cand_valid"],
                label_smooth=0.03,
                sim_pin_prob=(0.30 if k_cap == 0 else 0.15),
                pair_margin=1.0,
                pair_weight=0.50,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_acc += float(loss.item())
            ce_acc += float(l_ce.item())
            pr_acc += float(l_pr.item())
            n_b += 1

        # Eval strictly on clean scaffold-disjoint dev split
        dev_preds = predict_split(model, dev_sp, device, batch_size=64)
        dev_mrr, dev_t1, _ = eval_standalone_mrr(dev_preds, dev_sp.true_pos)
        hist.append(
            dict(
                epoch=ep,
                k_cap=k_cap,
                train_loss=round(loss_acc / max(n_b, 1), 4),
                dev_mrr=round(dev_mrr, 5),
                dev_top1=round(dev_t1, 5),
            )
        )
        # Only allow best checkpoint selection AFTER full-K phase starts (ep > curric_ep)
        if ep > curric_ep and dev_mrr > best_dev_mrr:
            best_dev_mrr = dev_mrr
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state, strict=True)
    model.eval()

    ckpt_path = CKPT_DIR / f"{arm_name}_s{seed}.pt"
    torch.save(
        {
            "arm_name": arm_name,
            "seed": seed,
            "cfg": dict(active_bbs=active_bbs, d=128, n_heads=4, d_pair=96, n_peak_layers=2, n_rel_layers=3, dropout=0.12, use_tanimoto=use_tanimoto, tanimoto_only=tanimoto_only),
            "best_epoch": best_ep,
            "best_dev_mrr": best_dev_mrr,
            "state_dict": best_state,
            "history": hist,
        },
        ckpt_path,
    )
    dt = time.time() - t0
    print(f"  [TRAIN {arm_name} s{seed}] best_ep={best_ep}/{epochs} dev_mrr={best_dev_mrr:.5f} in {dt:.1f}s (ckpt={ckpt_path.name})", flush=True)
    return model, {"best_epoch": best_ep, "best_dev_mrr": round(best_dev_mrr, 5), "elapsed_s": round(dt, 1), "history": hist}


def fit_nested_dev_temp_and_lambda(
    dev_sp: CachedSplit,
    dev_preds: list[np.ndarray],
) -> dict:
    """Fit post-hoc temperature T & fusion weight lambda STRICTLY on 5 nested clean dev folds (ZERO eval panel exposure!)."""
    folds = dev_sp.dev_fold
    uniq_folds = sorted(int(f) for f in set(folds.tolist()) if f >= 0)
    lam_grid = [0.15, 0.25, 0.35, 0.50, 0.65]

    # Build deterministic V9+V10 proxy C1 baseline on dev (using V9 & V10 scalar cos75 from dev_sp)
    # with realistic upstream incumbent noise (std=0.35, matching real-panel 6P total weight budget 1.0)
    rng_p = np.random.default_rng(20261207)
    proxy_base = []
    v9_dev = []
    v10_dev = []
    for si in range(dev_sp.N):
        K, S = int(dev_sp.K_arr[si]), int(dev_sp.S_arr[si])
        if S == 0:
            proxy_base.append(np.zeros(K)); v9_dev.append(np.zeros(K)); v10_dev.append(np.zeros(K))
            continue
        sub = dev_sp.spec_phys[dev_sp.ks_off[si] : dev_sp.ks_off[si + 1]].reshape(K, S, N_BB, N_PHYS)
        s9 = sub[:, :, 2, 10].mean(axis=1)
        s10 = sub[:, :, 3, 10].mean(axis=1)
        v9_dev.append(s9)
        v10_dev.append(s10)
        z = lambda v: (v - v.mean()) / (v.std() + 1e-8)
        pb = 0.65 * z(s10) + 0.35 * z(s9) + rng_p.normal(0.0, 0.35, size=K)
        proxy_base.append(pb)

    fold_temps = []
    fold_lams = []
    oof_rr_base = np.zeros(dev_sp.N, dtype=np.float64)
    oof_rr_treat = np.zeros(dev_sp.N, dtype=np.float64)

    def _pin_r1_dev_rr(si: int, lam: float, T: float) -> tuple[float, float]:
        K = int(dev_sp.K_arr[si])
        tp = int(dev_sp.true_pos[si])
        if tp < 0 or K < 2:
            return 0.0, 0.0
        # Parent order by proxy_base -> pin Rank-1!
        p_ord = np.argsort(-proxy_base[si], kind="mergesort")
        r1 = int(p_ord[0])
        if r1 == tp:
            return 1.0, 1.0
        rest = p_ord[1:]
        z = lambda v: (v - v.mean()) / (v.std() + 1e-8)
        mono = np.minimum.accumulate(proxy_base[si][rest])
        base_r = z(mono) + 0.68 * z(v10_dev[si][rest]) + 0.32 * z(v9_dev[si][rest])
        s26_r = z(dev_preds[si][rest] / T)
        tr_r = base_r + lam * s26_r
        o_b = rest[np.argsort(-base_r, kind="mergesort")]
        o_t = rest[np.argsort(-tr_r, kind="mergesort")]
        rk_b = int(np.flatnonzero(o_b == tp)[0]) + 2
        rk_t = int(np.flatnonzero(o_t == tp)[0]) + 2
        return (1.0 / rk_b if rk_b <= 25 else 0.0), (1.0 / rk_t if rk_t <= 25 else 0.0)

    for f in uniq_folds:
        tr_idx = np.flatnonzero((folds != f) & (dev_sp.true_pos >= 0) & (dev_sp.S_arr > 0))
        va_idx = np.flatnonzero((folds == f) & (dev_sp.true_pos >= 0) & (dev_sp.S_arr > 0))

        # Fit post-hoc temperature T on inner train folds (minimize listwise NLL)
        best_t, best_nll = 1.0, 1e9
        for cand_t in (0.5, 0.7, 0.85, 1.0, 1.25, 1.5, 2.0, 3.0):
            nll = 0.0
            for si in tr_idx:
                sc = dev_preds[si] / cand_t
                sc = sc - sc.max()
                lp = sc[int(dev_sp.true_pos[si])] - math.log(float(np.exp(sc).sum()) + 1e-12)
                nll -= lp
            if nll < best_nll:
                best_nll = nll
                best_t = cand_t
        fold_temps.append(best_t)

        # Fit lambda strictly on inner train folds
        best_lam, best_m = 0.50, -1.0
        for lam in lam_grid:
            m = float(np.mean([_pin_r1_dev_rr(int(si), lam, best_t)[1] for si in tr_idx]))
            if m > best_m:
                best_m = m
                best_lam = lam
        fold_lams.append(best_lam)

        for si in va_idx:
            rb, rt = _pin_r1_dev_rr(int(si), best_lam, best_t)
            oof_rr_base[si] = rb
            oof_rr_treat[si] = rt

    T_frozen = float(np.median(fold_temps))
    lam_frozen = float(np.median(fold_lams))
    return {
        "T_frozen": round(T_frozen, 4),
        "lam_frozen": round(lam_frozen, 4),
        "fold_temps": fold_temps,
        "fold_lams": fold_lams,
        "nested_dev_pinr1_base_mrr": round(float(oof_rr_base.mean()), 5),
        "nested_dev_pinr1_treat_mrr": round(float(oof_rr_treat.mean()), 5),
        "nested_dev_pinr1_delta": round(float((oof_rr_treat - oof_rr_base).mean()), 5),
    }


def load_panel_eval_context(panel_name: str, df: pd.DataFrame) -> dict:
    """Load exact parent orders, 6P/4P score dicts, continuous scores, Murcko scaffolds, and overlap tertiles."""
    p_ords = cv3.compute_s12b_parent_orders(panel_name, df)
    score_root = TOF_JN_SCORES if panel_name == "tof2k" else JN_SCORES
    jn = {n: _load_score_pq(score_root / f"{panel_name}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    has_icegl = (panel_name == "cb")
    ice_d = _col_dict(df, "ice") if has_icegl else {}
    gl_d = _col_dict(df, "gl") if has_icegl else {}
    cont_col = "oof_s2v2" if panel_name == "cb" else "strong_incumbent"

    ov_all = pd.read_parquet(OUT_DIR / "panel_overlap_metadata.parquet")
    ov_p = ov_all[ov_all["panel"] == panel_name].set_index("molecule_id")

    mols = []
    for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
        ms = str(mid)
        smis_o = g["smiles"].astype(str).tolist()
        fms_o = g["formula"].astype(str).tolist()
        lbls_o = g["label"].to_numpy(dtype=np.int64)
        smis = [smis_o[i] for i in p_ord]
        fms = [fms_o[i] for i in p_ord]
        lbls = [int(lbls_o[i]) for i in p_ord]
        c_orig = g[cont_col].to_numpy(dtype=np.float64)
        cont_sc = np.array([c_orig[i] for i in p_ord], dtype=np.float64)
        if not np.isfinite(cont_sc).all():
            cont_sc = np.array([1.0 / (i + 1) for i in range(len(smis))], dtype=np.float64)

        if has_icegl:
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            if hi and hg:
                d_list = [id_, gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})]
                l_list = [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            elif hi:
                d_list = [id_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})]
                l_list = [0.34, 0.26, 0.14, 0.14, 0.12]
            elif hg:
                d_list = [gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})]
                l_list = [0.34, 0.26, 0.14, 0.14, 0.12]
            else:
                d_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})]
                l_list = [0.48, 0.22, 0.16, 0.14]
        else:
            d_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})]
            l_list = [0.48, 0.22, 0.16, 0.14]

        t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
        scaf_s = murcko_scaffold(smis[t_idx]) if t_idx is not None else f"NO_TRUTH:{ms}"
        mols.append(
            dict(
                mid=ms,
                fold=int(g["fold"].iloc[0]),
                scaffold=scaf_s,
                tertile=int(ov_p.loc[ms, "overlap_tertile"]),
                smis_orig=smis_o,
                p_ord=p_ord,
                smis=smis,
                fms=fms,
                lbls=lbls,
                cont_sc=cont_sc,
                d_list=d_list,
                l_list=l_list,
            )
        )
    return {"panel": panel_name, "mols": mols}


def score_panel_with_extra(
    ctx: dict,
    extra_scores_by_mid: dict[str, dict[str, float]] | None,
    lam_extra: float,
    base_mode: str = "C1",  # "C0" (Live 0.527 1/(i+2)) or "C1" (StrictMonoCont_PinR1)
) -> dict:
    """Exact Rank-1 pinned evaluation via `live_gl_fuse.rerank_multi`."""
    mols = ctx["mols"]
    rrs = np.zeros(len(mols), dtype=np.float64)
    r2_10_hits = np.zeros(len(mols), dtype=np.float64)
    rec25 = np.zeros(len(mols), dtype=np.float64)
    r1_flips = 0
    for i, m in enumerate(mols):
        smis, fms, lbls = m["smis"], m["fms"], m["lbls"]
        n = len(smis)
        if n <= 2:
            ord_m = list(range(n))
        else:
            rest = smis[1:]
            k_r = len(rest)
            if base_mode == "C0":
                b = [1.0 / (j + 2) for j in range(k_r)]
            elif base_mode == "C1":
                mono = np.minimum.accumulate(m["cont_sc"][1:])
                b = [float(x) for x in mono]
            else:
                raise ValueError(base_mode)
            d_l = list(m["d_list"])
            l_l = list(m["l_list"])
            if extra_scores_by_mid is not None and lam_extra > 0.0:
                ed = extra_scores_by_mid.get(m["mid"], {})
                if ed:
                    d_l.append(ed)
                    l_l.append(float(lam_extra))
            ord_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], d_l, l_l, top_n=k_r, min_covered=2)
            ord_m = [0] + [1 + j for j in ord_r]
        if ord_m[0] != 0:
            r1_flips += 1
        hits = [rk for rk, idx_p in enumerate(ord_m[:25], 1) if lbls[idx_p] == 1]
        if hits:
            rk = hits[0]
            rrs[i] = 1.0 / rk
            rec25[i] = 1.0
            if 2 <= rk <= 10:
                r2_10_hits[i] = 1.0
    return {
        "mrr": float(rrs.mean()),
        "rec25": float(rec25.mean()),
        "r1_flips": int(r1_flips),
        "rrs": rrs,
        "folds": np.array([m["fold"] for m in mols], dtype=np.int64),
        "scaffolds": np.array([m["scaffold"] for m in mols]),
        "tertiles": np.array([m["tertile"] for m in mols], dtype=np.int64),
        "r1_truth_mask": np.array([m["lbls"][0] == 1 for m in mols], dtype=bool),
    }


def compare_vs_baseline(treat: dict, base: dict) -> dict:
    a, b = treat["rrs"], base["rrs"]
    scaf = treat["scaffolds"]
    folds = treat["folds"]
    terts = treat["tertiles"]
    # Exact stratified-by-fold Murcko-scaffold-clustered paired bootstrap (10,000 draws, seed=20261206)
    scaf_boot = structure_clustered_boot(a, b, scaf, n_boot=N_BOOT, seed=BOOT_SEED)
    mol_boot = paired_boot(a, b, n_boot=N_BOOT, seed=BOOT_SEED)
    by_fold = {str(f): round(float((a[folds == f] - b[folds == f]).mean()), 5) for f in sorted(set(folds.tolist()))}
    folds_pos = int(sum(1 for v in by_fold.values() if v > 0.0))
    by_tertile = {
        f"T{t}": round(float((a[terts == t] - b[terts == t]).mean()), 5)
        for t in (0, 1, 2)
    }
    # R2-10 tail MRR lift (molecules where truth is NOT at Rank-1)
    tail = ~treat["r1_truth_mask"]
    r2_10_lift = float((a[tail] - b[tail]).mean()) if np.any(tail) else 0.0
    return {
        "mrr_treat": round(float(a.mean()), 5),
        "mrr_base": round(float(b.mean()), 5),
        "delta": round(float((a - b).mean()), 5),
        "rec25_delta": round(float(treat["rec25"] - base["rec25"]), 5),
        "r1_flips": int(treat["r1_flips"]),
        "r2_25_tail_delta": round(r2_10_lift, 5),
        "w": int(mol_boot["w"]),
        "l": int(mol_boot["l"]),
        "mol_ci95": mol_boot["ci95"],
        "scaf_eq_delta": scaf_boot["equal_struct"]["delta"],
        "scaf_eq_ci95": scaf_boot["equal_struct"]["ci95"],
        "scaf_gw_delta": scaf_boot["cluster_group_weighted"]["delta"],
        "scaf_gw_ci95": scaf_boot["cluster_group_weighted"]["ci95"],
        "by_fold": by_fold,
        "folds_pos": folds_pos,
        "by_overlap_tertile": by_tertile,
    }


def preds_to_mid_dict(split: CachedSplit, ctx: dict, preds: list[np.ndarray]) -> dict[str, dict[str, float]]:
    out = {}
    for si, (m, sc) in enumerate(zip(ctx["mols"], preds)):
        assert m["mid"] == split.slate_ids[si]
        smis_o = m["smis_orig"]
        out[m["mid"]] = {smis_o[k]: float(sc[k]) for k in range(len(smis_o))}
    return out


@torch.inference_mode()
def run_real_shuffled_spectrum_null_all_arms(
    arms_models: dict[str, list[S26FwdResidSlateDiff]],
    panel_name: str,
    split: CachedSplit,
    pred_specs_path: Path,
    device: torch.device,
    n_runs: int = 100,
    max_slates: int = 500,
) -> dict[str, dict]:
    """100x REAL Mismatched-Spectrum Physical Re-Projection Null Test across ALL arms simultaneously (Criteria #8 & #9)."""
    t0 = time.time()
    ps = np.load(pred_specs_path)
    pred_mz_all = ps["pred_mz"]  # (M_ks, 4, 96) float32
    pred_pi_all = ps["pred_pi"]  # (M_ks, 4, 96) float16

    N_use = min(split.N, max_slates)
    valid_idxs = [i for i in range(N_use) if split.true_pos[i] >= 0 and split.S_arr[i] > 0 and split.K_arr[i] >= 2]
    N_v = len(valid_idxs)

    obs_list = []
    cand_specs = []
    for si in valid_idxs:
        s0, s1 = int(split.spec_off[si]), int(split.spec_off[si + 1])
        S = s1 - s0
        sp_entry = []
        for s_i in range(S):
            v = split.obs_valid[s0 + s_i]
            om = split.obs_mz[s0 + s_i, v].astype(np.float64)
            oi = split.obs_q[s0 + s_i, v].astype(np.float64)
            tot = float(oi.sum())
            if tot > 1e-12:
                oi = oi / tot
            prec = float(split.spec_meta[s0 + s_i, 0] * 1000.0)
            sp_entry.append((om, oi, prec, split.spec_meta[s0 + s_i]))
        obs_list.append(sp_entry)

        K = int(split.K_arr[si])
        k0, k1 = int(split.ks_off[si]), int(split.ks_off[si + 1])
        pm_k = pred_mz_all[k0:k1].reshape(K, S, N_BB, -1)[:, 0, :, :]
        pi_k = pred_pi_all[k0:k1].reshape(K, S, N_BB, -1)[:, 0, :, :].astype(np.float64)
        c_entry = []
        for ci in range(K):
            bb_l = []
            for bi in range(N_BB):
                nz = (pm_k[ci, bi] > 0.0) & (pi_k[ci, bi] > 0.0)
                pm_c = pm_k[ci, bi, nz].astype(np.float64)
                pi_c = pi_k[ci, bi, nz]
                if len(pi_c) > 0:
                    pi_c = pi_c / max(float(pi_c.sum()), 1e-12)
                bb_l.append((pm_c, pi_c))
            c_entry.append(bb_l)
        cand_specs.append(c_entry)

    Ks = np.array([int(split.K_arr[si]) for si in valid_idxs], dtype=np.float64)
    exp_top1 = float(np.mean(1.0 / Ks))
    exp_mrr = float(np.mean([sum(1.0 / r for r in range(1, min(int(k), 25) + 1)) / k for k in Ks]))
    se_t1_single = math.sqrt(exp_top1 * (1.0 - exp_top1) / N_v)
    band95_single = [round(exp_top1 - 1.96 * se_t1_single, 5), round(exp_top1 + 1.96 * se_t1_single, 5)]

    rng = np.random.default_rng(9991207)
    arm_names = list(arms_models.keys())
    run_top1s = {a: np.zeros(n_runs, dtype=np.float64) for a in arm_names}
    run_mrrs = {a: np.zeros(n_runs, dtype=np.float64) for a in arm_names}

    K_max = max(int(split.K_arr[si]) for si in valid_idxs)
    pool = ThreadPoolExecutor(max_workers=8)

    def _build_chunk(args_c: tuple[int, int, int, np.ndarray]) -> tuple[int, int, dict[str, np.ndarray]]:
        st, ed, r_i, perm_arr = args_c
        B = ed - st
        obs_mz_b = np.zeros((B, 1, P_MAX), dtype=np.float32)
        obs_q_b = np.zeros((B, 1, P_MAX), dtype=np.float32)
        obs_val_b = np.zeros((B, 1, P_MAX), dtype=bool)
        smeta_b = np.zeros((B, 1, 7), dtype=np.float32)
        sval_b = np.ones((B, 1), dtype=bool)
        cval_b = np.zeros((B, K_max), dtype=bool)
        phat_b = np.zeros((B, K_max, 1, P_MAX, N_BB), dtype=np.float32)
        mat_b = np.zeros((B, K_max, 1, P_MAX, N_BB), dtype=np.float32)
        err_b = np.zeros((B, K_max, 1, P_MAX, N_BB), dtype=np.float32)
        phys_b = np.zeros((B, K_max, 1, N_BB, N_PHYS), dtype=np.float32)
        pcos_b = np.zeros((B, K_max, K_max, N_BB), dtype=np.float32)
        tan_b = np.zeros((B, K_max, K_max), dtype=np.float32)

        for bi, loc_i in enumerate(range(st, ed)):
            si = valid_idxs[loc_i]
            K = int(split.K_arr[si])
            cval_b[bi, :K] = True
            p0, p1 = int(split.pair_off[si]), int(split.pair_off[si + 1])
            pcos_b[bi, :K, :K] = split.pred_cos[p0:p1].reshape(K, K, N_BB).astype(np.float32)
            tan_b[bi, :K, :K] = split.tanimoto[p0:p1].reshape(K, K).astype(np.float32)

            don_specs = obs_list[int(perm_arr[loc_i])]
            om, oi, prec, sm = don_specs[r_i % len(don_specs)]
            pt = min(len(om), P_MAX)
            obs_mz_b[bi, 0, :pt] = om[:pt].astype(np.float32)
            obs_q_b[bi, 0, :pt] = oi[:pt].astype(np.float32)
            obs_val_b[bi, 0, :pt] = True
            smeta_b[bi, 0] = sm

            for ci in range(K):
                for b_i in range(N_BB):
                    pm_c, pi_c = cand_specs[loc_i][ci][b_i]
                    ph_t, h_t, en_t, pv = project_coalesced_to_obs(pm_c, pi_c, om, oi, om[:pt], prec, mz_exp=(0.75 if b_i < 2 else 0.375))
                    if pt > 0:
                        phat_b[bi, ci, 0, :pt, b_i] = ph_t
                        mat_b[bi, ci, 0, :pt, b_i] = h_t.astype(np.float32)
                        err_b[bi, ci, 0, :pt, b_i] = en_t
                    phys_b[bi, ci, 0, b_i] = pv

        return st, ed, {
            "obs_mz": obs_mz_b, "obs_q": obs_q_b, "obs_valid": obs_val_b,
            "spec_meta": smeta_b, "spec_valid": sval_b, "cand_valid": cval_b,
            "p_hat": phat_b, "matched": mat_b, "err_norm": err_b,
            "spec_phys": phys_b, "pred_cos": pcos_b, "tanimoto": tan_b,
        }

    for r in range(n_runs):
        perm = rng.permutation(N_v)
        for ii in range(N_v):
            if perm[ii] == ii:
                j = (ii + 1) % N_v
                perm[ii], perm[j] = perm[j], perm[ii]

        tasks = [(st, min(st + 64, N_v), r, perm) for st in range(0, N_v, 64)]
        rr_r = {a: np.zeros(N_v, dtype=np.float64) for a in arm_names}
        t1_r = {a: np.zeros(N_v, dtype=np.float64) for a in arm_names}

        for st, ed, np_batch in pool.map(_build_chunk, tasks):
            batch = {k: torch.from_numpy(v).to(device) for k, v in np_batch.items()}
            for a_name, models in arms_models.items():
                lg_sum = None
                for m in models:
                    m.eval()
                    y = m(batch).float().cpu().numpy()
                    lg_sum = y if lg_sum is None else (lg_sum + y)
                lg_avg = lg_sum / len(models)
                for bi, loc_i in enumerate(range(st, ed)):
                    si = valid_idxs[loc_i]
                    K = int(split.K_arr[si])
                    tp = int(split.true_pos[si])
                    ord_k = np.argsort(-lg_avg[bi, :K], kind="mergesort")
                    rk = int(np.flatnonzero(ord_k == tp)[0]) + 1
                    rr_r[a_name][loc_i] = 1.0 / rk if rk <= 25 else 0.0
                    t1_r[a_name][loc_i] = 1.0 if rk == 1 else 0.0

        for a_name in arm_names:
            run_top1s[a_name][r] = float(t1_r[a_name].mean())
            run_mrrs[a_name][r] = float(rr_r[a_name].mean())
        if (r + 1) % 25 == 0 or (r + 1) == n_runs:
            print(f"  [NULL {panel_name}] {r+1}/{n_runs} real mismatched-spectrum runs done ({time.time()-t0:.1f}s)", flush=True)

    pool.shutdown(wait=True)

    rand_mrrs = np.zeros(n_runs, dtype=np.float64)
    for r in range(n_runs):
        rks = np.array([int(rng.integers(1, int(k) + 1)) for k in Ks])
        rand_mrrs[r] = float(np.mean(np.where(rks <= 25, 1.0 / rks, 0.0)))
    rand_ci = [round(float(np.quantile(rand_mrrs, 0.025)), 5), round(float(np.quantile(rand_mrrs, 0.975)), 5)]

    out_all = {}
    for a_name in arm_names:
        mean_t1 = float(run_top1s[a_name].mean())
        mean_mrr = float(run_mrrs[a_name].mean())
        std_mrr = float(run_mrrs[a_name].std())
        ci_mrr = [round(float(np.quantile(run_mrrs[a_name], 0.025)), 5), round(float(np.quantile(run_mrrs[a_name], 0.975)), 5)]
        pass_t1 = (band95_single[0] <= mean_t1 <= band95_single[1])
        pass_mrr = (rand_ci[0] - 0.002 <= mean_mrr <= rand_ci[1] + 0.002)
        out_all[a_name] = {
            "panel": panel_name,
            "n_slates": N_v,
            "n_runs": n_runs,
            "elapsed_s": round(time.time() - t0, 1),
            "expected_1_over_K": round(exp_top1, 5),
            "binomial_95_band_single": band95_single,
            "null_top1_mean": round(mean_t1, 5),
            "null_top1_sd": round(float(run_top1s[a_name].std()), 5),
            "expected_random_mrr": round(exp_mrr, 5),
            "random_mrr_95_band": rand_ci,
            "null_mrr_mean": round(mean_mrr, 5),
            "null_mrr_sd": round(std_mrr, 5),
            "null_mrr_95_band": ci_mrr,
            "null_mrr_excess_over_random": round(mean_mrr - exp_mrr, 5),
            "pass_top1_in_band": bool(pass_t1),
            "pass_mrr_indistinguishable": bool(pass_mrr),
        }
    return out_all


@torch.inference_mode()
def verify_permutation_equivariance_real(
    model: S26FwdResidSlateDiff,
    split: CachedSplit,
    device: torch.device,
    n_slates: int = 25,
    n_perms: int = 2,
) -> tuple[float, float, float]:
    """Return `(fp32_raw_max_err, fp32_z_max_err, fp64_exact_max_err)`."""
    model.eval()
    rng = np.random.default_rng(20261207)
    max_err_raw = 0.0
    max_err_z = 0.0
    for si in range(min(n_slates, split.N)):
        batch, _ = split.collate_indices([si], device, k_cap=0, rng=None)
        K = int(split.K_arr[si])
        y0 = model(batch)[0, :K].float().cpu().numpy()
        z0 = (y0 - y0.mean()) / (y0.std() + 1e-8)
        for _ in range(n_perms):
            perm = torch.from_numpy(rng.permutation(K)).to(device=device, dtype=torch.long)
            Km = batch["cand_valid"].shape[1]
            full_p = torch.cat([perm, torch.arange(K, Km, device=device, dtype=torch.long)]) if Km > K else perm
            pb = dict(batch)
            pb["cand_valid"] = batch["cand_valid"][:, full_p]
            pb["p_hat"] = batch["p_hat"][:, full_p]
            pb["matched"] = batch["matched"][:, full_p]
            pb["err_norm"] = batch["err_norm"][:, full_p]
            pb["spec_phys"] = batch["spec_phys"][:, full_p]
            pb["pred_cos"] = batch["pred_cos"][:, full_p][:, :, full_p]
            pb["tanimoto"] = batch["tanimoto"][:, full_p][:, :, full_p]
            yp = model(pb)[0, :K].float().cpu().numpy()
            zp = (yp - yp.mean()) / (yp.std() + 1e-8)
            p_np = perm.cpu().numpy()
            max_err_raw = max(max_err_raw, float(np.max(np.abs(yp - y0[p_np]))))
            max_err_z = max(max_err_z, float(np.max(np.abs(zp - z0[p_np]))))

    # Also verify exact FP64 machine-precision equivariance on 5 real slates!
    m64 = S26FwdResidSlateDiff(
        active_bbs=model.active_bbs, d=model.d, n_heads=4, d_pair=96,
        n_peak_layers=len(model.peak_blocks), n_rel_layers=len(model.rel_blocks),
        dropout=0.0, use_tanimoto=model.use_tanimoto, tanimoto_only=model.tanimoto_only,
    ).to(device).double().eval()
    m64.load_state_dict({k: v.detach().double() for k, v in model.state_dict().items()}, strict=True)
    max_err_64 = 0.0
    for si in range(min(5, split.N)):
        batch, _ = split.collate_indices([si], device, k_cap=0, rng=None)
        b64 = {k: (v.double() if v.is_floating_point() else v) for k, v in batch.items()}
        K = int(split.K_arr[si])
        y0 = m64(b64)[0, :K].cpu().numpy()
        perm = torch.from_numpy(rng.permutation(K)).to(device=device, dtype=torch.long)
        Km = batch["cand_valid"].shape[1]
        full_p = torch.cat([perm, torch.arange(K, Km, device=device, dtype=torch.long)]) if Km > K else perm
        pb = dict(b64)
        for k in ("cand_valid", "p_hat", "matched", "err_norm", "spec_phys"):
            pb[k] = b64[k][:, full_p]
        for k in ("pred_cos", "tanimoto"):
            pb[k] = b64[k][:, full_p][:, :, full_p]
        yp = m64(pb)[0, :K].cpu().numpy()
        max_err_64 = max(max_err_64, float(np.max(np.abs(yp - y0[perm.cpu().numpy()]))))
    del m64
    return max_err_raw, max_err_z, max_err_64


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--null-runs", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t_all = time.time()
    set_strict_fp32(20261207)
    dev = torch.device(args.device)

    # 0. Verify CV4.2 protected manifest SHA-256 untouched!
    cv42_sha = hashlib.sha256(CV42_MANIFEST.read_bytes()).hexdigest()
    assert cv42_sha == EXPECTED_CV42_SHA, f"CV4.2 manifest altered! {cv42_sha}"
    print(f"[Audit] Protected CV4.2 manifest SHA-256 verified: {cv42_sha[:16]}...", flush=True)

    # 1. Load all cached splits
    print("[Load] Loading cached multi-backbone residual tensors...", flush=True)
    splits = {
        name: CachedSplit(name, CACHE_DIR / f"{name}_resid.npz")
        for name in ("train", "dev", "cb", "hard", "np1500", "tof2k")
    }
    for k, sp in splits.items():
        print(f"  split={k:8s}: N={sp.N:5d}, mean_K={sp.K_arr.mean():.2f}, mean_S={sp.S_arr.mean():.2f}", flush=True)

    # 2. Load exact eval contexts & hard 5-decimal C0/C1 parity checks!
    panels = cv3.load_base_panels()
    ctxs = {pn: load_panel_eval_context(pn, panels[pn]) for pn in ("cb", "hard", "np1500", "tof2k")}
    c0_base = {pn: score_panel_with_extra(ctxs[pn], None, 0.0, base_mode="C0") for pn in ("cb", "hard", "np1500", "tof2k")}
    c1_base = {pn: score_panel_with_extra(ctxs[pn], None, 0.0, base_mode="C1") for pn in ("cb", "hard", "np1500", "tof2k")}

    assert abs(c0_base["cb"]["mrr"] - 0.93169) < 5e-5, f"cb C0 parity fail: {c0_base['cb']['mrr']:.5f}"
    assert abs(c0_base["hard"]["mrr"] - 0.77617) < 5e-5, f"hard C0 parity fail: {c0_base['hard']['mrr']:.5f}"
    assert abs(c0_base["np1500"]["mrr"] - 0.87313) < 5e-5, f"np1500 C0 parity fail: {c0_base['np1500']['mrr']:.5f}"
    assert abs(c1_base["hard"]["mrr"] - 0.78296) < 5e-5, f"hard C1 parity fail: {c1_base['hard']['mrr']:.5f}"
    assert abs(c1_base["np1500"]["mrr"] - 0.87569) < 5e-5, f"np1500 C1 parity fail: {c1_base['np1500']['mrr']:.5f}"
    print(
        f"[PARITY PASS] C0: cb={c0_base['cb']['mrr']:.5f} hard={c0_base['hard']['mrr']:.5f} np1500={c0_base['np1500']['mrr']:.5f} tof2k={c0_base['tof2k']['mrr']:.5f} | "
        f"C1: cb={c1_base['cb']['mrr']:.5f} hard={c1_base['hard']['mrr']:.5f} np1500={c1_base['np1500']['mrr']:.5f} tof2k={c1_base['tof2k']['mrr']:.5f}",
        flush=True,
    )

    # Extra honesty baselines: C1 + Scalar S20 (2-seed avg) and C1 + Scalar 4BB Avg (with same dev-scale lambda=0.40)
    scalar_baselines = {}
    for tag, attr in [("Scalar_S20_2seed", "scalar_s20"), ("Scalar_4BB_Avg", "scalar_4bb")]:
        sb = {}
        for pn in ("cb", "hard", "np1500", "tof2k"):
            ed = preds_to_mid_dict(splits[pn], ctxs[pn], getattr(splits[pn], attr))
            sc_c1 = score_panel_with_extra(ctxs[pn], ed, lam_extra=0.40, base_mode="C1")
            st_mrr, _, _ = eval_standalone_mrr(getattr(splits[pn], attr), splits[pn].true_pos)
            sb[pn] = {
                "standalone_mrr": round(st_mrr, 5),
                "vs_C0": compare_vs_baseline(sc_c1, c0_base[pn]),
                "vs_C1": compare_vs_baseline(sc_c1, c1_base[pn]),
            }
        scalar_baselines[tag] = sb
        print(
            f"  [Scalar Honesty Baseline {tag} lam=0.40] "
            f"hard={sb['hard']['vs_C1']['mrr_treat']:.5f} (vsC0={sb['hard']['vs_C0']['delta']:+.5f}, vsC1={sb['hard']['vs_C1']['delta']:+.5f}) | "
            f"np1500={sb['np1500']['vs_C1']['mrr_treat']:.5f} (vsC0={sb['np1500']['vs_C0']['delta']:+.5f}, vsC1={sb['np1500']['vs_C1']['delta']:+.5f}) | "
            f"tof2k={sb['tof2k']['vs_C1']['mrr_treat']:.5f} (vsC0={sb['tof2k']['vs_C0']['delta']:+.5f}, vsC1={sb['tof2k']['vs_C1']['delta']:+.5f}) | "
            f"cb={sb['cb']['vs_C1']['mrr_treat']:.5f} (vsC0={sb['cb']['vs_C0']['delta']:+.5f})",
            flush=True,
        )

    # 3. Train ALL required pilot arms (2 seeds each + Tanimoto-only control!)
    arm_specs = [
        ("Arm1_S20Only_NoTan", (0, 1), False, False, [42, 1337]),
        ("Arm2_4BB_NoTan", (0, 1, 2, 3), False, False, [42, 1337]),
        ("Arm2_4BB_WithTan", (0, 1, 2, 3), True, False, [42, 1337]),
        ("Control_TanOnly", (0, 1, 2, 3), True, True, [42]),
    ]

    report: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cv42_manifest_sha256": cv42_sha,
        "precision": "fp32_strict",
        "baselines": {
            pn: {"C0_live_0527": round(c0_base[pn]["mrr"], 5), "C1_StrictMonoCont_PinR1": round(c1_base[pn]["mrr"], 5)}
            for pn in ("cb", "hard", "np1500", "tof2k")
        },
        "scalar_honesty_baselines": scalar_baselines,
        "arms": {},
    }

    trained_models: dict[str, list[S26FwdResidSlateDiff]] = {}
    for arm_name, bbs, use_tan, tan_only, seeds in arm_specs:
        print(f"\n==================== TRAINING {arm_name} (bbs={bbs}, use_tan={use_tan}, tan_only={tan_only}) ====================", flush=True)
        models_arm = []
        train_meta = {}
        for sd in seeds:
            m, info = train_one_model(
                arm_name, bbs, use_tan, tan_only, sd, splits["train"], splits["dev"], dev,
                epochs=args.epochs, batch_size=args.batch_size,
            )
            models_arm.append(m)
            train_meta[f"s{sd}"] = info
        trained_models[arm_name] = models_arm

        # Pure-FP32 repeat determinism & permutation equivariance check (Criterion #10)
        p1 = predict_split(models_arm[0], splits["hard"], dev, batch_size=64)
        p2 = predict_split(models_arm[0], splits["hard"], dev, batch_size=64)
        rep_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(p1, p2))
        perm_err_raw, perm_err_z, perm_err_64 = verify_permutation_equivariance_real(models_arm[0], splits["hard"], dev, n_slates=25, n_perms=2)
        assert perm_err_64 < 1e-10, f"{arm_name} exact FP64 permutation equivariance violated: {perm_err_64}"

        # Timed cached-scorer overhead per 400 molecules on RTX 4080 -> conservative 3.5x T4 projection!
        torch.cuda.synchronize()
        t_inf0 = time.time()
        _ = predict_split(models_arm[0], splits["hard"], dev, batch_size=64)
        torch.cuda.synchronize()
        t_500 = time.time() - t_inf0
        t4_400_s = (t_500 * (400.0 / 500.0)) * 3.5 * len(models_arm)

        # Ensemble predictions on dev & all 4 panels (also keep per-seed predictions for 2-seed agreement check!)
        dev_preds_by_seed = [predict_split(m, splits["dev"], dev, batch_size=64) for m in models_arm]
        dev_preds_ens = [np.mean([ps[i] for ps in dev_preds_by_seed], axis=0) for i in range(splits["dev"].N)]
        dev_st_mrr, dev_st_t1, _ = eval_standalone_mrr(dev_preds_ens, splits["dev"].true_pos)

        # Fit post-hoc temperature T & lambda STRICTLY on 5 nested dev folds
        dev_cal = fit_nested_dev_temp_and_lambda(splits["dev"], dev_preds_ens)
        lam_frozen = dev_cal["lam_frozen"]
        T_frozen = dev_cal["T_frozen"]
        print(
            f"  [DEV {arm_name}] standalone_mrr={dev_st_mrr:.5f} | dev_frozen_T={T_frozen} dev_frozen_lam={lam_frozen} | "
            f"perm_fp32_z={perm_err_z:.2e} (raw={perm_err_raw:.2e}, fp64={perm_err_64:.2e}) | fp32_repeat_diff={rep_diff:.2e} | proj_T4_400mol={t4_400_s:.2f}s",
            flush=True,
        )

        # Evaluate on ALL 4 panels: standalone, C1+S26(dev-frozen lam), C0+S26(dev-frozen lam), per-seed agreement, lambda sweep!
        panel_res = {}
        for pn in ("cb", "hard", "np1500", "tof2k"):
            sp_p = splits[pn]
            p_by_seed = [predict_split(m, sp_p, dev, batch_size=64) for m in models_arm]
            p_ens = [np.mean([ps[i] for ps in p_by_seed], axis=0) for i in range(sp_p.N)]
            st_mrr, st_t1, _ = eval_standalone_mrr(p_ens, sp_p.true_pos)

            # Save ensemble raw scores to parquet for Codex independent verification!
            rows_pq = []
            for si, m_rec in enumerate(ctxs[pn]["mols"]):
                for ki, smi in enumerate(m_rec["smis_orig"]):
                    rows_pq.append({"molecule_id": m_rec["mid"], "smiles": smi, "score": float(p_ens[si][ki])})
            pd.DataFrame(rows_pq).to_parquet(OUT_DIR / f"preds_{arm_name}_{pn}.parquet", index=False)

            ed_ens = preds_to_mid_dict(sp_p, ctxs[pn], p_ens)
            tr_c1 = score_panel_with_extra(ctxs[pn], ed_ens, lam_extra=lam_frozen, base_mode="C1")
            tr_c0 = score_panel_with_extra(ctxs[pn], ed_ens, lam_extra=lam_frozen, base_mode="C0")

            # Per-seed evaluation at same dev-frozen lambda for Kill Gate seed-agreement check!
            seed_vs_c1 = {}
            for s_i, sd in enumerate(seeds):
                ed_s = preds_to_mid_dict(sp_p, ctxs[pn], p_by_seed[s_i])
                tr_s = score_panel_with_extra(ctxs[pn], ed_s, lam_extra=lam_frozen, base_mode="C1")
                seed_vs_c1[f"s{sd}"] = round(float((tr_s["rrs"] - c1_base[pn]["rrs"]).mean()), 5)

            # Diagnostic sensitivity grid across lambda (for transparency only — NEVER used as headline!)
            lam_diag = {}
            for ld in (0.25, 0.40, 0.60, 0.80, 1.00):
                tr_l = score_panel_with_extra(ctxs[pn], ed_ens, lam_extra=ld, base_mode="C1")
                lam_diag[str(ld)] = {
                    "mrr": round(tr_l["mrr"], 5),
                    "vs_C0": round(tr_l["mrr"] - c0_base[pn]["mrr"], 5),
                    "vs_C1": round(tr_l["mrr"] - c1_base[pn]["mrr"], 5),
                }

            c1_vs_c0 = compare_vs_baseline(tr_c1, c0_base[pn])
            c1_vs_c1 = compare_vs_baseline(tr_c1, c1_base[pn])
            c0_vs_c0 = compare_vs_baseline(tr_c0, c0_base[pn])
            panel_res[pn] = {
                "standalone_mrr": round(st_mrr, 5),
                "standalone_top1": round(st_t1, 5),
                "C1_plus_S26_vs_C0": c1_vs_c0,
                "C1_plus_S26_vs_C1": c1_vs_c1,
                "C0_plus_S26_vs_C0": c0_vs_c0,
                "per_seed_vs_C1": seed_vs_c1,
                "diag_lam_grid_on_C1": lam_diag,
            }
            print(
                f"  [{arm_name:18s} | {pn:6s}] st={st_mrr:.5f} | C1+S26(lam={lam_frozen})={c1_vs_c1['mrr_treat']:.5f} "
                f"| vsC0={c1_vs_c0['delta']:+.5f} (scafCI={c1_vs_c0['scaf_eq_ci95']}) "
                f"| vsC1={c1_vs_c1['delta']:+.5f} (scafCI={c1_vs_c1['scaf_eq_ci95']}, folds={c1_vs_c1['folds_pos']}/5, T0={c1_vs_c1['by_overlap_tertile']['T0']:+.5f}) "
                f"| seeds={seed_vs_c1} | C0+S26={c0_vs_c0['delta']:+.5f}",
                flush=True,
            )

        report["arms"][arm_name] = {
            "active_bbs": list(bbs),
            "use_tanimoto": use_tan,
            "tanimoto_only": tan_only,
            "seeds": list(seeds),
            "n_params": int(sum(p.numel() for p in models_arm[0].parameters())),
            "train_meta": train_meta,
            "dev_standalone_mrr": round(dev_st_mrr, 5),
            "dev_standalone_top1": round(dev_st_t1, 5),
            "dev_nested_calibration": dev_cal,
            "perm_equiv_fp32_raw_err": float(f"{perm_err_raw:.3e}"),
            "perm_equiv_fp32_z_err": float(f"{perm_err_z:.3e}"),
            "perm_equiv_fp64_err": float(f"{perm_err_64:.3e}"),
            "perm_equiv_max_err": float(f"{perm_err_z:.3e}"),
            "fp32_repeat_max_diff": float(f"{rep_diff:.3e}"),
            "rtx4080_500mol_s": round(t_500, 3),
            "proj_t4_400mol_s": round(t4_400_s, 3),
            "panels": panel_res,
        }

    # 4. Run 100x REAL physical mismatched-spectrum null ONCE across ALL trained arms simultaneously!
    print(f"\n==================== 100x REAL SHUFFLED-SPECTRUM NULL (ALL {len(trained_models)} ARMS ON HARD 500 SLATES) ====================", flush=True)
    null_all = run_real_shuffled_spectrum_null_all_arms(
        trained_models, "hard", splits["hard"], CACHE_DIR / "hard_pred_specs.npz", dev,
        n_runs=args.null_runs, max_slates=500,
    )

    for arm_name, arm_rec in report["arms"].items():
        null_hard = null_all[arm_name]
        arm_rec["shuffled_spectrum_null_hard"] = null_hard
        print(
            f"  [NULL {arm_name:18s}] top1={null_hard['null_top1_mean']:.5f} (exp={null_hard['expected_1_over_K']:.5f}, band={null_hard['binomial_95_band_single']}, pass={null_hard['pass_top1_in_band']}) | "
            f"mrr={null_hard['null_mrr_mean']:.5f} (exp={null_hard['expected_random_mrr']:.5f}, excess={null_hard['null_mrr_excess_over_random']:+.5f}, pass={null_hard['pass_mrr_indistinguishable']})",
            flush=True,
        )

        panel_res = arm_rec["panels"]
        seeds = arm_rec["seeds"]
        perm_err = arm_rec["perm_equiv_fp32_z_err"]
        perm_err_64 = arm_rec["perm_equiv_fp64_err"]
        t4_400_s = arm_rec["proj_t4_400mol_s"]
        h_c0 = panel_res["hard"]["C1_plus_S26_vs_C0"]
        h_c1 = panel_res["hard"]["C1_plus_S26_vs_C1"]
        n_c0 = panel_res["np1500"]["C1_plus_S26_vs_C0"]
        n_c1 = panel_res["np1500"]["C1_plus_S26_vs_C1"]
        t_c0 = panel_res["tof2k"]["C1_plus_S26_vs_C0"]
        t_c1 = panel_res["tof2k"]["C1_plus_S26_vs_C1"]
        cb_c0 = panel_res["cb"]["C1_plus_S26_vs_C0"]
        cb_c0_direct = panel_res["cb"]["C0_plus_S26_vs_C0"]

        seed_ok = True
        if len(seeds) >= 2:
            sd_h = abs(panel_res["hard"]["per_seed_vs_C1"][f"s{seeds[0]}"] - panel_res["hard"]["per_seed_vs_C1"][f"s{seeds[1]}"])
            sd_n = abs(panel_res["np1500"]["per_seed_vs_C1"][f"s{seeds[0]}"] - panel_res["np1500"]["per_seed_vs_C1"][f"s{seeds[1]}"])
            seed_ok = (sd_h <= max(0.001, 0.5 * abs(h_c1["delta"]))) and (sd_n <= max(0.001, 0.5 * abs(n_c1["delta"])))

        crit = {
            "C1_hard_vs_C0_ge_0050": h_c0["delta"] >= 0.0050,
            "C2_np1500_vs_C0_ge_0050": n_c0["delta"] >= 0.0050,
            "C3_both_vs_C1_ge_0020": (h_c1["delta"] >= 0.0020) and (n_c1["delta"] >= 0.0020),
            "C4_scaf_CI_pos_and_4of5_folds": (
                h_c1["scaf_eq_ci95"][0] > 0.0 and h_c1["folds_pos"] >= 4
                and n_c1["scaf_eq_ci95"][0] > 0.0 and n_c1["folds_pos"] >= 4
            ),
            "C5_tof2k_ge_0020_vs_C0_and_ge_m0005_vs_C1": (t_c0["delta"] >= 0.0020) and (t_c1["delta"] >= -0.0005),
            "C6_cb_ge_m0010_and_0_r1_flips": (cb_c0["delta"] >= -0.0010) and (cb_c0["r1_flips"] == 0),
            "C6_cb_direct_C0_plus_S26_ge_m0010": (cb_c0_direct["delta"] >= -0.0010) and (cb_c0_direct["r1_flips"] == 0),
            "C7_rec25_non_decreasing": all(panel_res[p]["C1_plus_S26_vs_C0"]["rec25_delta"] >= -1e-9 for p in ("cb", "hard", "np1500", "tof2k")),
            "C8_shuffled_null_pass": null_hard["pass_top1_in_band"] and null_hard["pass_mrr_indistinguishable"],
            "C9_tanimoto_null_excess_le_0020": null_hard["null_mrr_excess_over_random"] <= 0.0020,
            "C10_perm_equiv_lt_1e5": (perm_err < 1e-5) and (perm_err_64 < 1e-10),
            "C11_lowest_overlap_tertile_pos": (h_c1["by_overlap_tertile"]["T0"] > 0.0) and (n_c1["by_overlap_tertile"]["T0"] > 0.0),
            "KG_t4_400mol_le_30s": t4_400_s <= 30.0,
            "KG_seed_agreement_ok": seed_ok,
        }
        hard_pass = (h_c0["delta"] >= 0.0050) and (h_c1["delta"] >= 0.0020) and (h_c1["scaf_eq_ci95"][0] > 0.0) and (h_c1["folds_pos"] >= 4)
        np_pass = (n_c0["delta"] >= 0.0050) and (n_c1["delta"] >= 0.0020) and (n_c1["scaf_eq_ci95"][0] > 0.0) and (n_c1["folds_pos"] >= 4)
        all_keep = all(v for k, v in crit.items() if k != "C6_cb_direct_C0_plus_S26_ge_m0010")
        if all_keep:
            verdict = "PASS (KEEP)"
        elif (hard_pass ^ np_pass) and crit["C8_shuffled_null_pass"] and crit["C10_perm_equiv_lt_1e5"]:
            verdict = "SILVER (ONE PRIMARY PANEL ONLY)"
        else:
            verdict = "KILL"
        arm_rec["criteria"] = crit
        arm_rec["verdict"] = verdict
        print(f"  >>> VERDICT [{arm_name:18s}]: {verdict} | criteria_passed={sum(crit.values())}/{len(crit)}", flush=True)

    # Final CV4.2 integrity re-check
    assert hashlib.sha256(CV42_MANIFEST.read_bytes()).hexdigest() == EXPECTED_CV42_SHA
    report["total_elapsed_s"] = round(time.time() - t_all, 1)

    out_json = OUT_DIR / "s26_pilot_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete S26 pilot report to {out_json} in {report['total_elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
