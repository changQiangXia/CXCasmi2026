#!/usr/bin/env python3
"""Train S55-DreaMS-FT: End-to-End Fine-Tuned Zero-NIST DreaMS SSL + In-Backbone Polarity-FiLM
+ Orthogonal 4-Query Peak Attention + Multi-Modal Molecule Tower (MultiFP-3238 + Desc-192 + Formula-11).

Implements ALL Gemini + cdx(max) co-design upgrades:
  - Fixed L=61 (1 prec + 60 peaks, exact official DreaMS pretraining length -> zero padding drift!)
  - Strict FP32 FourierFeatures -> ff_fourier -> ff_peak -> graphormer_dists; BF16 only inside Transformer
  - Zero-init Polarity+Adduct(8d)+CE FiLM inside unfrozen Transformer blocks (layers 5, 6)
  - Orthogonal 4-Query Attention Pooling + Query-0 intensity KL supervision + L2-normed branch fusion
  - Anti-Decoy-Prior loss (arXiv 2610.37979): dominant symmetric in-batch InfoNCE (1.0) + hard-isomer (0.22)
  - 3-Stage Curriculum:
      Stage 1: Broad multi-domain (2.42M spectra, NP 4x, timsTOF 2x, 35% neg, layers 5-6 unfrozen)
      Stage 2a: timsTOF + NP + NEG specialization (layers 5-6 unfrozen, cosine decay)
      Stage 2b: Slate-Adaptation (actual 37-candidate same-formula/exact-mass slates -> Rank-1 sharpening!)
      Stage 3: 20-min Full-Unfreeze Layerwise-LR tail ablation (layers 0-4: 1e-6, 5-6: 5e-6, head: 1.5e-4)
  - Strict Fold-0 Dev validation (`dev_tims_all`, `dev_tims_neg`, `dev_all_np`); NEVER touches `guard_*`!
  - Disk-frugal: saves compact mixed-FP16 checkpoints (~230 MB) keeping Fourier/scales/LN in FP32.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from scripts.train_s38_specbienc import build_hard_pools
from src.s34_mol_descriptors import standardize_desc192
from src.s39_dreams_backbone import load_dreams_ssl_backbone
from src.s55_dreams_ft_model import (
    S55DreaMSFTModel,
    build_dreams_input_l61_gpu,
    extract_s55_meta15,
)

EXPECTED_SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
SSL_CKPT_PATH = ROOT / "data/dreams_ssl/ssl_model.ckpt"
S19_CACHE = ROOT / "data/s19_h1p_cache"
S38_CACHE = ROOT / "data/s38_specbienc_cache"
S39_CACHE = ROOT / "data/s39_dreams_cache"
S55_CACHE = ROOT / "data/s55_dreams_ft_cache"
EVAL_NPZ = ROOT / "experiments/s54_breakthrough/fold0_timstof_eval_and_guard.npz"

NEG_S19_AIDS = {2, 6, 7, 12}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(16 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class TrainableEMA:
    """Memory-frugal EMA tracking ONLY trainable parameters (keeps VRAM & step overhead tiny!)."""

    def __init__(self, model: S55DreaMSFTModel, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        self.sync_trainable(model)

    def sync_trainable(self, model: S55DreaMSFTModel) -> None:
        for n, p in model.named_parameters():
            if p.requires_grad and n not in self.shadow:
                self.shadow[n] = p.detach().float().clone()

    @torch.no_grad()
    def update(self, model: S55DreaMSFTModel) -> None:
        d = self.decay
        for n, p in model.named_parameters():
            if p.requires_grad:
                s = self.shadow.get(n)
                if s is None:
                    self.shadow[n] = p.detach().float().clone()
                else:
                    s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: S55DreaMSFTModel) -> None:
        self.backup.clear()
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.backup[n] = p.detach().clone()
                p.data.copy_(self.shadow[n].to(dtype=p.dtype, device=p.device))

    def restore(self, model: S55DreaMSFTModel) -> None:
        for n, p in model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup.clear()


@torch.inference_mode()
def evaluate_dev_strata(
    model: S55DreaMSFTModel,
    dev: torch.device,
    eval_data: dict,
    fp_gpu: torch.Tensor,
    desc_gpu: torch.Tensor,
    form_gpu: torch.Tensor,
    mz_ram: np.ndarray,
    it_ram: np.ndarray,
    prec_ram: np.ndarray,
    len_ram: np.ndarray,
    meta_ram: np.ndarray,
    aid_ram: np.ndarray,
    strata_names: tuple[str, ...] = ("dev_tims_all", "dev_tims_neg", "dev_all_np"),
) -> dict:
    """Strictly evaluates ONLY `dev_*` strata (NEVER touches `guard_*`!)."""
    model.eval()
    # Gather all unique candidate molecules across requested strata
    u_mols = np.unique(np.concatenate([eval_data[f"{s}_cands"].reshape(-1) for s in strata_names]))
    g2l = np.full(len(fp_gpu), -1, dtype=np.int32)
    g2l[u_mols] = np.arange(len(u_mols), dtype=np.int32)

    u_t = torch.from_numpy(u_mols).to(dev, dtype=torch.long)
    emb_chunks = []
    for s in range(0, len(u_t), 16384):
        ix = u_t[s : s + 16384]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb_chunks.append(model.encode_molecules(fp_gpu[ix], desc_gpu[ix], form_gpu[ix]).float())
    emb_u = torch.cat(emb_chunks, dim=0)

    out = {}
    for sname in strata_names:
        rows = eval_data[f"{sname}_rows"]
        owner = eval_data[f"{sname}_owner"]
        aidw = eval_data[f"{sname}_aidw"]
        cands_g = eval_data[f"{sname}_cands"]  # (N_q, 256)
        cands_l = torch.from_numpy(g2l[cands_g]).to(dev, dtype=torch.long)
        n_q = len(cands_g)

        zs = []
        for s in range(0, len(rows), 256):
            r = rows[s : s + 256]
            mz_b = torch.from_numpy(mz_ram[r]).to(dev)
            it_b = torch.from_numpy(it_ram[r]).to(dev)
            pr_b = torch.from_numpy(prec_ram[r]).to(dev)
            ln_b = torch.from_numpy(len_ram[r]).to(dev)
            mt_b = extract_s55_meta15(torch.from_numpy(meta_ram[r]).to(dev))
            ai_b = torch.from_numpy(aid_ram[r]).to(dev, dtype=torch.long)
            spec_l61, _ = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, _, _, _, _, _ = model.encode_spectra(spec_l61, mt_b, ai_b)
            zs.append(z.float())
        z_all = torch.cat(zs, dim=0)

        own_t = torch.from_numpy(owner).to(dev, dtype=torch.long)
        cnt_t = torch.bincount(own_t, minlength=n_q).clamp_min(1).float().unsqueeze(-1)
        zm = torch.zeros((n_q, z_all.shape[1]), device=dev).index_add_(0, own_t, z_all) / cnt_t
        zm = F.normalize(zm, dim=-1)

        # Effective rank check (anti-collapse detector!)
        cov = (zm[: min(n_q, 1024)].T @ zm[: min(n_q, 1024)]) / min(n_q, 1024)
        sv = torch.linalg.svdvals(cov).clamp_min(1e-12)
        p_sv = sv / sv.sum()
        eff_rank = float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())

        ranks = []
        for b in range(0, n_q, 256):
            ce = emb_u[cands_l[b : b + 256]]
            sc = (ce @ zm[b : b + 256, :, None]).squeeze(-1)
            rk = 1 + (sc[:, 1:] >= sc[:, :1]).sum(dim=1)
            ranks.append(rk.cpu().numpy())
        rk_np = np.concatenate(ranks)
        rr = np.where(rk_np <= 25, 1.0 / rk_np, 0.0)

        # Test-adduct-weighted MRR (mean of query's adduct weights)
        q_w = np.bincount(owner, weights=aidw, minlength=n_q) / np.maximum(np.bincount(owner, minlength=n_q), 1)
        w_mrr = float(np.sum(rr * q_w) / np.maximum(np.sum(q_w), 1e-12))

        out[sname] = {
            "n": int(n_q),
            "mrr25": round(float(rr.mean()), 4),
            "w_mrr25": round(w_mrr, 4),
            "r1": round(float((rk_np == 1).mean()), 4),
            "r5": round(float((rk_np <= 5).mean()), 4),
            "r25": round(float((rk_np <= 25).mean()), 4),
            "eff_rank": round(eff_rank, 1),
        }
    model.train()
    return out


def make_csr(mol_of: np.ndarray, mask: np.ndarray, n_mol: int):
    rows_k = np.flatnonzero(mask)
    m_k = mol_of[rows_k]
    o = np.argsort(m_k, kind="stable")
    r_s = rows_k[o].astype(np.int32)
    ms = m_k[o]
    st = np.searchsorted(ms, np.arange(n_mol), side="left").astype(np.int32)
    en = np.searchsorted(ms, np.arange(n_mol), side="right").astype(np.int32)
    return r_s, st, (en - st).astype(np.int32)


def sample_spec_rows_cpu(
    mids: np.ndarray,
    csr_rows: np.ndarray,
    csr_starts: np.ndarray,
    csr_counts: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    cnts = csr_counts[mids]
    offs = (rng.random(len(mids)) * cnts).astype(np.int64)
    return csr_rows[csr_starts[mids] + offs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default="", help="Optional compact checkpoint to resume model & EMA weights from")
    ap.add_argument("--fold", type=int, default=0, help="0..4 holdout fold, -1 = full train refit")
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--s1-steps", type=int, default=12000)
    ap.add_argument("--s2-steps", type=int, default=4000)
    ap.add_argument("--slate-steps", type=int, default=1500)
    ap.add_argument("--s3-steps", type=int, default=2000, help="Full-unfreeze layerwise-LR tail ablation (0 to skip)")
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--hard-k", type=int, default=32)
    ap.add_argument("--hard-weight", type=float, default=0.22, help="<=0.25 per cdx 1e anti-decoy-prior")
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--backbone-lr", type=float, default=1.5e-5)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--np-weight", type=float, default=4.0)
    ap.add_argument("--tims-weight", type=float, default=2.0)
    ap.add_argument("--neg-prob", type=float, default=0.35)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("[1/5] Verifying official zero-NIST Zenodo 10997887 DreaMS ssl_model.ckpt...", flush=True)
    got_sha = sha256_file(SSL_CKPT_PATH)
    assert got_sha == EXPECTED_SSL_SHA256, f"SSL SHA256 mismatch: {got_sha}"
    backbone, ssl_args = load_dreams_ssl_backbone(SSL_CKPT_PATH, device=dev)

    print("[2/5] Loading 100% row-aligned molecule features (MultiFP-3238 + Desc-192 + Formula-11) to GPU...", flush=True)
    mol_df = pd.read_parquet(S38_CACHE / "molecules.parquet")
    n_mol = len(mol_df)
    fp_packed = np.load(S39_CACHE / "multifp_3238_packed.npy")
    fp_bits = np.unpackbits(fp_packed, axis=1)[:, :3238]
    desc_raw = np.load(S55_CACHE / "train_desc192_raw_fp16.npy").astype(np.float32)
    scalers = np.load(S55_CACHE / "train_desc192_scalers.npz")
    sc_tag = "full" if args.fold < 0 else f"f{args.fold}"
    mu_desc = scalers[f"mu_{sc_tag}"]
    sd_desc = scalers[f"sd_{sc_tag}"]
    desc_std = standardize_desc192(desc_raw, mu_desc, sd_desc, clip=5.0)
    nl_raw = np.clip(desc_raw[:, 156:176], 0.0, 5.0).astype(np.float32)
    form_np = np.load(S19_CACHE / "formula_targets.npy").astype(np.float32)

    fp_gpu = torch.from_numpy(fp_bits).to(dev)                      # uint8 ~888 MB
    desc_gpu = torch.from_numpy(desc_std.astype(np.float16)).to(dev) # fp16 ~105 MB
    form_gpu = torch.from_numpy(form_np).to(dev)                    # fp32 ~12 MB
    nl_gpu = torch.from_numpy(nl_raw.astype(np.float16)).to(dev)    # fp16 ~11 MB
    del fp_packed, fp_bits, desc_raw, desc_std, nl_raw

    print("[3/5] Loading 2.42M s19_h1p_cache exact-FP64 spectra into CPU RAM (~3.1 GB)...", flush=True)
    idx19 = np.load(S19_CACHE / "spec_idx.npz")
    n_spec = len(idx19["mol_idx"])
    mol_of = idx19["mol_idx"].astype(np.int32)
    len_ram = idx19["lengths"].astype(np.int16)
    aid_ram = idx19["adduct_id"].astype(np.int16)
    is_tims_spec = idx19["is_tims"].astype(bool)
    is_neg_spec = np.isin(aid_ram, list(NEG_S19_AIDS))

    mz_ram = np.array(np.memmap(S19_CACHE / "peaks_mz.bin", mode="r", dtype="<f8", shape=(n_spec, 96)), copy=True)
    it_ram = np.array(np.memmap(S19_CACHE / "peaks_it.bin", mode="r", dtype="<f4", shape=(n_spec, 96)), copy=True)
    prec_ram = np.array(np.memmap(S19_CACHE / "prec_mz.bin", mode="r", dtype="<f8", shape=(n_spec,)), copy=True)
    meta_ram = np.array(np.memmap(S19_CACHE / "meta.bin", mode="r", dtype="<f4", shape=(n_spec, 18)), copy=True)
    print(f"  Loaded {n_spec:,} spectra into RAM in {time.time()-t0:.1f}s (VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    # CSR indices: all, neg-only, timsTOF-only, timsTOF+neg
    all_rows, all_st, all_cnt = make_csr(mol_of, np.ones(n_spec, dtype=bool), n_mol)
    neg_rows, neg_st, neg_cnt = make_csr(mol_of, is_neg_spec, n_mol)
    tims_rows, tims_st, tims_cnt = make_csr(mol_of, is_tims_spec, n_mol)
    tneg_rows, tneg_st, tneg_cnt = make_csr(mol_of, is_tims_spec & is_neg_spec, n_mol)

    fold_arr = mol_df["fold_identity"].values
    is_np = mol_df["is_np"].values.astype(bool)
    trn_mask = (all_cnt > 0) if args.fold < 0 else ((fold_arr != args.fold) & (all_cnt > 0))
    trn_ids = np.flatnonzero(trn_mask).astype(np.int32)
    neg_trn_ids = np.flatnonzero(trn_mask & (neg_cnt > 0)).astype(np.int32)
    tims_trn_ids = np.flatnonzero(trn_mask & (tims_cnt > 0)).astype(np.int32)
    tneg_trn_ids = np.flatnonzero(trn_mask & (tneg_cnt > 0)).astype(np.int32)
    np_trn_ids = np.flatnonzero(trn_mask & is_np).astype(np.int32)
    print(
        f"  Train fold={args.fold}: mols={len(trn_ids):,} (NP={len(np_trn_ids):,}, tims={len(tims_trn_ids):,}, "
        f"neg={len(neg_trn_ids):,}, tims+neg={len(tneg_trn_ids):,})",
        flush=True,
    )

    # Hard same-formula / exact-mass negative pools (128 per train molecule, strictly train-only!)
    pool_tag = f"hard_pools_f{args.fold}_tims0_p128.npy"
    hard_pools = build_hard_pools(mol_df, trn_ids, pool_size=128, cache_path=S38_CACHE / pool_tag)
    g2loc = np.full(n_mol, -1, dtype=np.int32)
    g2loc[trn_ids] = np.arange(len(trn_ids), dtype=np.int32)

    # Positive-bit weights for masked MultiFP-3238 auxiliary BCE (train-only)
    fp_trn_sum = fp_gpu[torch.from_numpy(trn_ids).to(dev, dtype=torch.long)].float().sum(dim=0)
    pos_weight = ((len(trn_ids) - fp_trn_sum) / (fp_trn_sum + 1.0)).clamp(1.0, 20.0)

    # Sampling probabilities
    def norm_w(w):
        w = np.asarray(w, dtype=np.float64)
        return w / w.sum()

    has_tims_m = tims_cnt > 0
    p_s1_all = norm_w(np.where(is_np[trn_ids], args.np_weight, 1.0) * np.where(has_tims_m[trn_ids], args.tims_weight, 1.0))
    p_s1_neg = norm_w(np.where(is_np[neg_trn_ids], args.np_weight, 1.0) * np.where(has_tims_m[neg_trn_ids], args.tims_weight, 1.0))
    p_s2_tims = norm_w(np.where(is_np[tims_trn_ids], args.np_weight, 1.0))
    p_s2_tneg = norm_w(np.where(is_np[tneg_trn_ids], args.np_weight, 1.0))

    # Load Fold-0 Dev eval pack (strictly NEVER touches guard_*!)
    eval_data = dict(np.load(EVAL_NPZ)) if args.fold == 0 else None

    cfg = {
        "arch": "S55DreaMSFTModel",
        "hidden_dim": 1024,
        "embedding": 512,
        "n_queries": 4,
        "query_dim": 256,
        "dropout": 0.12,
        "unfreeze_from": 5,
        "temperature": args.temperature,
        "hard_k": args.hard_k,
        "hard_weight": args.hard_weight,
        "fold": args.fold,
        "seed": args.seed,
        "ssl_sha256": got_sha,
    }
    model = S55DreaMSFTModel(backbone, ssl_args, cfg).to(dev)
    best_score = -1.0
    best_stage_tag = ""
    if args.resume:
        rck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() for k, v in rck["state_dict"].items()}, strict=True)
        if isinstance(rck.get("metrics"), dict) and "dev_tims_all" in rck["metrics"]:
            m0 = rck["metrics"]
            best_score = 0.45 * m0["dev_tims_all"]["w_mrr25"] + 0.30 * m0["dev_tims_neg"]["w_mrr25"] + 0.25 * m0["dev_all_np"]["w_mrr25"]
            best_stage_tag = str(rck.get("stage", "resumed"))
        print(f"  [RESUME] Loaded {args.resume} (stage={best_stage_tag}, best_score={best_score:.4f})", flush=True)
    ema = TrainableEMA(model, decay=args.ema_decay)
    n_tot = sum(p.numel() for p in model.parameters())
    n_trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[4/5] Built S55-DreaMS-FT: total={n_tot:,}, trainable(Stage1/2)={n_trn:,}", flush=True)

    rng = np.random.default_rng(args.seed + 7)
    history = []

    def save_ckpt(path: Path, stage_tag: str, step: int, metrics: dict | None) -> None:
        ema.apply_to(model)
        sd_compact = model.build_compact_state_dict()
        ema.restore(model)
        torch.save(
            {
                "cfg": cfg,
                "ssl_args": ssl_args,
                "state_dict": sd_compact,
                "mu_desc": mu_desc,
                "sd_desc": sd_desc,
                "stage": stage_tag,
                "step": step,
                "metrics": metrics,
            },
            path,
        )

    def score_composite(m: dict) -> float:
        # Balanced test-aligned composite: 0.45*tims_all + 0.30*tims_neg + 0.25*all_np (all weighted MRR@25)
        return 0.45 * m["dev_tims_all"]["w_mrr25"] + 0.30 * m["dev_tims_neg"]["w_mrr25"] + 0.25 * m["dev_all_np"]["w_mrr25"]

    def make_optimizer(bb_lr_top: float, head_lr: float, bb_lr_bot: float = 0.0):
        bot_params, top_params, head_params = [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("backbone."):
                # Check layer index
                is_top = any(f".{i}." in n for i in (5, 6)) or "scales.10." in n or "scales.11." in n or "scales.12." in n or "scales.13." in n or "scales.14." in n
                if is_top:
                    top_params.append(p)
                else:
                    bot_params.append(p)
            else:
                head_params.append(p)
        groups = []
        if bot_params and bb_lr_bot > 0:
            groups.append({"params": bot_params, "lr": bb_lr_bot, "weight_decay": 0.01})
        if top_params:
            groups.append({"params": top_params, "lr": bb_lr_top, "weight_decay": 0.01})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr, "weight_decay": 0.02})
        return torch.optim.AdamW(groups, fused=True)

    def run_contrastive_stage(stage_name: str, n_steps: int, bb_lr_top: float, head_lr: float, mode: str, bb_lr_bot: float = 0.0):
        nonlocal best_score, best_stage_tag
        if n_steps <= 0:
            return
        print(f"\n=== [{stage_name}] steps={n_steps}, mode={mode}, bb_top_lr={bb_lr_top}, bb_bot_lr={bb_lr_bot}, head_lr={head_lr} ===", flush=True)
        opt = make_optimizer(bb_lr_top, head_lr, bb_lr_bot)
        warmup = max(100, int(0.08 * n_steps))

        def lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, n_steps - warmup))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        model.train()
        B = args.batch_size
        K_H = args.hard_k
        tau = args.temperature
        hw = args.hard_weight
        t_st = time.time()
        loss_acc = {"tot": 0.0, "ib": 0.0, "hd": 0.0, "aux": 0.0}
        n_log = 0

        for step in range(1, n_steps + 1):
            if mode == "broad":
                b_neg = int(round(B * args.neg_prob))
                b_all = B - b_neg
                m_all = rng.choice(trn_ids, size=b_all, replace=False, p=p_s1_all)
                m_neg = rng.choice(neg_trn_ids, size=b_neg, replace=False, p=p_s1_neg)
                r_all = sample_spec_rows_cpu(m_all, all_rows, all_st, all_cnt, rng)
                r_neg = sample_spec_rows_cpu(m_neg, neg_rows, neg_st, neg_cnt, rng)
                mids = np.concatenate([m_all, m_neg])
                rows = np.concatenate([r_all, r_neg])
            else:
                # Stage 2a / Stage 3: timsTOF + NP + NEG specialization WITH 25% broad anchor (prevents Orbitrap/QTOF forgetting!)
                b_tneg = int(round(B * 0.28))
                b_np = int(round(B * 0.17))
                b_broad = int(round(B * 0.25))
                b_tims = B - b_tneg - b_np - b_broad
                m_tims = rng.choice(tims_trn_ids, size=b_tims, replace=False, p=p_s2_tims)
                m_tneg = rng.choice(tneg_trn_ids, size=b_tneg, replace=False, p=p_s2_tneg)
                m_np = rng.choice(np_trn_ids, size=b_np, replace=(b_np > len(np_trn_ids)))
                m_broad = rng.choice(trn_ids, size=b_broad, replace=False, p=p_s1_all)
                r_tims = sample_spec_rows_cpu(m_tims, tims_rows, tims_st, tims_cnt, rng)
                r_tneg = sample_spec_rows_cpu(m_tneg, tneg_rows, tneg_st, tneg_cnt, rng)
                r_np = sample_spec_rows_cpu(m_np, all_rows, all_st, all_cnt, rng)
                r_broad = sample_spec_rows_cpu(m_broad, all_rows, all_st, all_cnt, rng)
                mids = np.concatenate([m_tims, m_tneg, m_np, m_broad])
                rows = np.concatenate([r_tims, r_tneg, r_np, r_broad])

            # Sample K_H hard same-formula / exact-mass negatives per positive
            locs = g2loc[mids]
            pick_h = rng.integers(0, hard_pools.shape[1], size=(B, K_H))
            h_mids = hard_pools[locs[:, None], pick_h]  # (B, K_H)
            # Dedupe unique molecules for fast single-pass molecule tower encoding
            all_m_flat = np.concatenate([mids, h_mids.reshape(-1)])
            u_m, inv_m = np.unique(all_m_flat, return_inverse=True)
            pos_inv = inv_m[:B]
            hard_inv = inv_m[B:].reshape(B, K_H)

            mz_b = torch.from_numpy(mz_ram[rows]).to(dev, non_blocking=True)
            it_b = torch.from_numpy(it_ram[rows]).to(dev, non_blocking=True)
            pr_b = torch.from_numpy(prec_ram[rows]).to(dev, non_blocking=True)
            ln_b = torch.from_numpy(len_ram[rows]).to(dev, non_blocking=True)
            mt_b = extract_s55_meta15(torch.from_numpy(meta_ram[rows]).to(dev, non_blocking=True))
            ai_b = torch.from_numpy(aid_ram[rows]).to(dev, dtype=torch.long, non_blocking=True)

            u_m_t = torch.from_numpy(u_m).to(dev, dtype=torch.long, non_blocking=True)
            pos_inv_t = torch.from_numpy(pos_inv).to(dev, dtype=torch.long, non_blocking=True)
            hard_inv_t = torch.from_numpy(hard_inv).to(dev, dtype=torch.long, non_blocking=True)
            mids_t = torch.from_numpy(mids).to(dev, dtype=torch.long, non_blocking=True)

            spec_l61, pk_tgt = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zs, fp_lg, fm_pr, nl_pr, q0_attn, ortho_l = model.encode_spectra(spec_l61, mt_b, ai_b)
                zm_u = model.encode_molecules(fp_gpu[u_m_t], desc_gpu[u_m_t], form_gpu[u_m_t])

            zs_f = zs.float()
            zm_pos = zm_u[pos_inv_t].float()
            zm_hard = zm_u[hard_inv_t].float()

            # 1. Primary Symmetric In-Batch InfoNCE (ZERO decoy prior!)
            sim_ib = (zs_f @ zm_pos.T) / tau
            same_m = mids_t.unsqueeze(1) == mids_t.unsqueeze(0)
            same_m.fill_diagonal_(False)
            sim_ib_masked = sim_ib.masked_fill(same_m, -1e4)
            ib_lbl = torch.arange(B, device=dev)
            loss_ib = 0.5 * (F.cross_entropy(sim_ib_masked, ib_lbl) + F.cross_entropy(sim_ib_masked.T, ib_lbl))

            # 2. Auxiliary Hard-Isomer InfoNCE (weight <= 0.25 per cdx 1e!)
            pos_dot = (zs_f * zm_pos).sum(dim=-1, keepdim=True) / tau
            hard_dot = torch.bmm(zm_hard, zs_f.unsqueeze(-1)).squeeze(-1) / tau
            hard_logits = torch.cat([pos_dot, hard_dot], dim=1)
            loss_hard = F.cross_entropy(hard_logits, torch.zeros(B, device=dev, dtype=torch.long))

            # 3. Multi-task physics & anti-collapse regularizers
            fp_tgt = fp_gpu[mids_t].float()
            bit_mask = (torch.rand_like(fp_tgt) < 0.50).float()
            bce_raw = F.binary_cross_entropy_with_logits(fp_lg.float(), fp_tgt, pos_weight=pos_weight, reduction="none")
            loss_fp = (bce_raw * bit_mask).sum() / bit_mask.sum().clamp_min(1.0)
            loss_fm = F.smooth_l1_loss(fm_pr.float(), form_gpu[mids_t].float())
            loss_nl = F.smooth_l1_loss(nl_pr.float(), nl_gpu[mids_t].float())
            loss_q0 = F.kl_div(torch.log(q0_attn.float().clamp_min(1e-7)), pk_tgt.float(), reduction="batchmean")
            loss_aux = 0.20 * loss_fp + 0.10 * loss_fm + 0.10 * loss_nl + 0.05 * loss_q0 + 0.05 * ortho_l.float()

            loss = loss_ib + hw * loss_hard + loss_aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)

            loss_acc["tot"] += float(loss.item())
            loss_acc["ib"] += float(loss_ib.item())
            loss_acc["hd"] += float(loss_hard.item())
            loss_acc["aux"] += float(loss_aux.item())
            n_log += 1

            if step % 500 == 0 or step == n_steps:
                dt = time.time() - t_st
                sps = (step * B) / max(dt, 1e-6)
                print(
                    f"  [{stage_name}] step {step:5d}/{n_steps} | tot={loss_acc['tot']/n_log:.4f} "
                    f"(ib={loss_acc['ib']/n_log:.4f}, hd={loss_acc['hd']/n_log:.4f}, aux={loss_acc['aux']/n_log:.4f}) "
                    f"| {sps:.0f} spec/s | {dt/60:.1f}m",
                    flush=True,
                )
                loss_acc = {"tot": 0.0, "ib": 0.0, "hd": 0.0, "aux": 0.0}
                n_log = 0

            if eval_data is not None and (step % args.val_every == 0 or step == n_steps):
                ema.apply_to(model)
                ev = evaluate_dev_strata(
                    model, dev, eval_data, fp_gpu, desc_gpu, form_gpu,
                    mz_ram, it_ram, prec_ram, len_ram, meta_ram, aid_ram,
                )
                ema.restore(model)
                sc = score_composite(ev)
                rec = {"stage": stage_name, "step": step, "comp": round(sc, 4), "metrics": ev}
                history.append(rec)
                print(
                    f"  >>> [VAL {stage_name} @{step}] comp={sc:.4f} | "
                    f"tims_all: wMRR={ev['dev_tims_all']['w_mrr25']:.4f} R1={ev['dev_tims_all']['r1']*100:.1f}% R25={ev['dev_tims_all']['r25']*100:.1f}% (rk={ev['dev_tims_all']['eff_rank']}) | "
                    f"tims_neg: wMRR={ev['dev_tims_neg']['w_mrr25']:.4f} R1={ev['dev_tims_neg']['r1']*100:.1f}% | "
                    f"all_np: wMRR={ev['dev_all_np']['w_mrr25']:.4f} R1={ev['dev_all_np']['r1']*100:.1f}%",
                    flush=True,
                )
                if sc > best_score:
                    best_score = sc
                    best_stage_tag = f"{stage_name}@{step}"
                    save_ckpt(out_dir / "best_overall.pt", best_stage_tag, step, ev)
                    print(f"      *** NEW BEST ({best_stage_tag}): comp={sc:.4f} -> saved best_overall.pt ***", flush=True)

    def run_slate_adaptation_stage(n_steps: int, bb_lr_top: float, head_lr: float, bb_lr_bot: float = 0.0):
        """cdx(max) 1e killer upgrade: 37-candidate exact-mass/same-formula slate adaptation!"""
        nonlocal best_score, best_stage_tag
        if n_steps <= 0:
            return
        print(f"\n=== [Stage2b-SlateAdapt37] steps={n_steps}, K=37, bb_top={bb_lr_top}, bb_bot={bb_lr_bot}, head_lr={head_lr} ===", flush=True)
        opt = make_optimizer(bb_lr_top, head_lr, bb_lr_bot)
        warmup = max(50, int(0.10 * n_steps))

        def lr_fn(st: int) -> float:
            if st < warmup:
                return float(st + 1) / float(warmup)
            prog = float(st - warmup) / float(max(1, n_steps - warmup))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
        model.train()
        B = 192
        K_SL = 36  # 1 pos + 36 hardest same-formula / exact-mass neighbors = 37-cand slate!
        tau = args.temperature
        t_st = time.time()
        l_sl_acc = 0.0
        l_ib_acc = 0.0
        n_log = 0

        for step in range(1, n_steps + 1):
            b_tneg = int(round(B * 0.28))
            b_np = int(round(B * 0.17))
            b_broad = int(round(B * 0.25))
            b_tims = B - b_tneg - b_np - b_broad
            m_tims = rng.choice(tims_trn_ids, size=b_tims, replace=False, p=p_s2_tims)
            m_tneg = rng.choice(tneg_trn_ids, size=b_tneg, replace=False, p=p_s2_tneg)
            m_np = rng.choice(np_trn_ids, size=b_np, replace=(b_np > len(np_trn_ids)))
            m_broad = rng.choice(trn_ids, size=b_broad, replace=False, p=p_s1_all)
            r_tims = sample_spec_rows_cpu(m_tims, tims_rows, tims_st, tims_cnt, rng)
            r_tneg = sample_spec_rows_cpu(m_tneg, tneg_rows, tneg_st, tneg_cnt, rng)
            r_np = sample_spec_rows_cpu(m_np, all_rows, all_st, all_cnt, rng)
            r_broad = sample_spec_rows_cpu(m_broad, all_rows, all_st, all_cnt, rng)
            mids = np.concatenate([m_tims, m_tneg, m_np, m_broad])
            rows = np.concatenate([r_tims, r_tneg, r_np, r_broad])

            # Pick the top-36 HARDEST same-formula / closest-mass decoys (index 0..35 of hard_pools!)
            # Mix top-24 hardest + 12 random from pool[:96] so it mimics 25 base + 12 whole-DB novel!
            locs = g2loc[mids]
            top24 = hard_pools[locs, :24]
            rand12_ix = rng.integers(24, 96, size=(B, 12))
            rand12 = hard_pools[locs[:, None], rand12_ix]
            sl_negs = np.concatenate([top24, rand12], axis=1)  # (B, 36)

            all_m = np.concatenate([mids, sl_negs.reshape(-1)])
            u_m, inv_m = np.unique(all_m, return_inverse=True)
            pos_inv = inv_m[:B]
            neg_inv = inv_m[B:].reshape(B, K_SL)

            mz_b = torch.from_numpy(mz_ram[rows]).to(dev, non_blocking=True)
            it_b = torch.from_numpy(it_ram[rows]).to(dev, non_blocking=True)
            pr_b = torch.from_numpy(prec_ram[rows]).to(dev, non_blocking=True)
            ln_b = torch.from_numpy(len_ram[rows]).to(dev, non_blocking=True)
            mt_b = extract_s55_meta15(torch.from_numpy(meta_ram[rows]).to(dev, non_blocking=True))
            ai_b = torch.from_numpy(aid_ram[rows]).to(dev, dtype=torch.long, non_blocking=True)

            u_m_t = torch.from_numpy(u_m).to(dev, dtype=torch.long, non_blocking=True)
            pos_inv_t = torch.from_numpy(pos_inv).to(dev, dtype=torch.long, non_blocking=True)
            neg_inv_t = torch.from_numpy(neg_inv).to(dev, dtype=torch.long, non_blocking=True)
            mids_t = torch.from_numpy(mids).to(dev, dtype=torch.long, non_blocking=True)

            spec_l61, _ = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=True)
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zs, _, _, _, _, ortho_l = model.encode_spectra(spec_l61, mt_b, ai_b)
                zm_u = model.encode_molecules(fp_gpu[u_m_t], desc_gpu[u_m_t], form_gpu[u_m_t])

            zs_f = zs.float()
            zm_pos = zm_u[pos_inv_t].float()
            zm_neg = zm_u[neg_inv_t].float()

            # 37-candidate within-slate InfoNCE (0.65) + in-batch anchor (0.35, prevents global drift!)
            pos_dot = (zs_f * zm_pos).sum(dim=-1, keepdim=True) / tau
            neg_dot = torch.bmm(zm_neg, zs_f.unsqueeze(-1)).squeeze(-1) / tau
            loss_sl = F.cross_entropy(torch.cat([pos_dot, neg_dot], dim=1), torch.zeros(B, device=dev, dtype=torch.long))

            sim_ib = (zs_f @ zm_pos.T) / tau
            same_m = mids_t.unsqueeze(1) == mids_t.unsqueeze(0)
            same_m.fill_diagonal_(False)
            sim_ib = sim_ib.masked_fill(same_m, -1e4)
            ib_lbl = torch.arange(B, device=dev)
            loss_ib = 0.5 * (F.cross_entropy(sim_ib, ib_lbl) + F.cross_entropy(sim_ib.T, ib_lbl))

            loss = 0.65 * loss_sl + 0.35 * loss_ib + 0.05 * ortho_l.float()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)

            l_sl_acc += float(loss_sl.item())
            l_ib_acc += float(loss_ib.item())
            n_log += 1
            if step % 500 == 0 or step == n_steps:
                dt = time.time() - t_st
                print(
                    f"  [Stage2b-Slate37] step {step:4d}/{n_steps} | sl37={l_sl_acc/n_log:.4f}, ib={l_ib_acc/n_log:.4f} | {dt/60:.1f}m",
                    flush=True,
                )
                l_sl_acc = l_ib_acc = 0.0
                n_log = 0

        if eval_data is not None:
            ema.apply_to(model)
            ev = evaluate_dev_strata(
                model, dev, eval_data, fp_gpu, desc_gpu, form_gpu,
                mz_ram, it_ram, prec_ram, len_ram, meta_ram, aid_ram,
            )
            ema.restore(model)
            sc = score_composite(ev)
            history.append({"stage": "Stage2b-Slate37", "step": n_steps, "comp": round(sc, 4), "metrics": ev})
            print(
                f"  >>> [VAL Stage2b-Slate37] comp={sc:.4f} | "
                f"tims_all: wMRR={ev['dev_tims_all']['w_mrr25']:.4f} R1={ev['dev_tims_all']['r1']*100:.1f}% R25={ev['dev_tims_all']['r25']*100:.1f}% | "
                f"tims_neg: wMRR={ev['dev_tims_neg']['w_mrr25']:.4f} R1={ev['dev_tims_neg']['r1']*100:.1f}% | "
                f"all_np: wMRR={ev['dev_all_np']['w_mrr25']:.4f} R1={ev['dev_all_np']['r1']*100:.1f}%",
                flush=True,
            )
            save_ckpt(out_dir / "stage2b_slate.pt", "Stage2b-Slate37", n_steps, ev)
            if sc > best_score:
                best_score = sc
                best_stage_tag = "Stage2b-Slate37"
                save_ckpt(out_dir / "best_overall.pt", best_stage_tag, n_steps, ev)
                print(f"      *** NEW BEST (Stage2b-Slate37): comp={sc:.4f} -> saved best_overall.pt ***", flush=True)

    # Execute 3-Stage Curriculum!
    # Order: Stage1-Broad -> Stage2a-TimsNP -> Stage3-FullUnfreezeTail -> Stage2b-SlateAdapt37 (sharpen final full-unfreeze weights!)
    print("[5/5] Starting S55-DreaMS-FT training...", flush=True)
    run_contrastive_stage("Stage1-Broad", args.s1_steps, args.backbone_lr, args.head_lr, mode="broad")
    run_contrastive_stage("Stage2a-TimsNP", args.s2_steps, args.backbone_lr / 3.0, args.head_lr / 3.0, mode="tims_np")

    if args.s3_steps > 0:
        model.set_backbone_unfreeze(0)
        ema.sync_trainable(model)
        run_contrastive_stage(
            "Stage3-FullUnfreezeTail", args.s3_steps,
            bb_lr_top=5e-6, head_lr=1.2e-4, mode="tims_np", bb_lr_bot=1e-6,
        )
        if args.fold < 0:
            save_ckpt(out_dir / "stage3_pre_slate_refit.pt", "Stage3-PreSlate", args.s3_steps, None)

    run_slate_adaptation_stage(args.slate_steps, bb_lr_top=3e-6, head_lr=8e-5, bb_lr_bot=5e-7)
    if args.fold < 0:
        save_ckpt(out_dir / "best_overall.pt", "Stage3+Slate37-FullRefit", args.s1_steps + args.s2_steps + args.s3_steps + args.slate_steps, None)

    (out_dir / "train_history.json").write_text(json.dumps({
        "cfg": cfg, "best_score": best_score, "best_stage": best_stage_tag,
        "elapsed_min": round((time.time() - t0) / 60.0, 2), "history": history,
    }, indent=2))
    print(f"\n[S55-DreaMS-FT] ALL COMPLETE in {(time.time()-t0)/60:.1f} min! best={best_stage_tag} ({best_score:.4f})", flush=True)


if __name__ == "__main__":
    main()
