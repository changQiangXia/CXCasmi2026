#!/usr/bin/env python3
"""GPU-resident trainer for S38-SpecBiEnc (NP-4x Base + Stage-2 timsTOF/10-Test-Adduct Fine-Tune).

Zero-NIST: trains strictly on competition `input/train.parquet` cache built by prepare_s38_specbienc_cache.py.
Strict connectivity-layer disjoint Fold-0 holdout when `--fold 0`, full data refit when `--fold -1`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s38_specbienc_features import ADDUCT_VOCAB_SIZE, TEST_ADDUCTS  # noqa: E402
from src.s38_specbienc_model import SpectrumCandidateModel  # noqa: E402

CACHE_DIR = ROOT / "data" / "s38_specbienc_cache"


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_hard_pools(mol_df: pd.DataFrame, allowed_ids: np.ndarray, pool_size: int = 128, cache_path: Path | None = None) -> np.ndarray:
    """Vectorized same-formula-first then nearest-mass hard negative pools (strictly within allowed_ids)."""
    if cache_path is not None and cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (len(allowed_ids), pool_size):
            return arr
    t0 = time.time()
    sub_f = mol_df["formula"].values[allowed_ids]
    sub_m = mol_df["mass"].values[allowed_ids].astype(np.float64)
    codes, uniq_f = pd.factorize(sub_f)
    by_f = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniq_f)))]
    order = np.argsort(sub_m, kind="stable")
    sorted_m = sub_m[order]
    n = len(allowed_ids)
    out = np.empty((n, pool_size), dtype=np.int32)
    win = pool_size + 4
    for loc_i in range(n):
        c = codes[loc_i]
        same = by_f[bounds[c] : bounds[c + 1]]
        same = same[same != loc_i]
        if len(same) >= pool_size:
            out[loc_i] = allowed_ids[same[:pool_size]]
            continue
        pos = int(np.searchsorted(sorted_m, sub_m[loc_i]))
        lo = max(0, pos - win)
        hi = min(n, pos + win + 1)
        nb = order[lo:hi]
        nb = nb[nb != loc_i]
        nb = nb[np.argsort(np.abs(sub_m[nb] - sub_m[loc_i]), kind="stable")]
        if len(same):
            nb = nb[~np.isin(nb, same)]
            cat = np.concatenate([same, nb])[:pool_size]
        else:
            cat = nb[:pool_size]
        out[loc_i] = allowed_ids[cat]
    if cache_path is not None:
        np.save(cache_path, out)
    print(f"  Built hard_pools {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def augment_peaks_gpu(x: torch.Tensor, lengths: torch.Tensor, mz_ppm: float = 10.0, int_sigma: float = 0.10, drop_p: float = 0.10) -> tuple[torch.Tensor, torch.Tensor]:
    """Physically consistent GPU MS2 augmentation (mz jitter, intensity jitter, peak dropout)."""
    B, L, _ = x.shape
    dev = x.device
    out = x.clone()
    pos = torch.arange(L, device=dev)[None, :]
    valid = pos < lengths[:, None]

    # 1. m/z jitter (10 ppm) applied oppositely to mz/1000 and (prec - mz)/1000
    if mz_ppm > 0.0:
        delta = out[:, :, 0] * (torch.randn((B, L), device=dev, dtype=out.dtype) * (mz_ppm * 1e-6))
        delta = delta * valid
        out[:, :, 0] = (out[:, :, 0] + delta).clamp_min(0.0)
        out[:, :, 3] = out[:, :, 3] - delta

    # 2. Intensity multiplicative noise -> recompute sqrt & log1p(100*it)/log(101)
    if int_sigma > 0.0:
        it = (out[:, :, 1].clamp_min(0.0) ** 2) * valid
        noise = torch.exp(torch.randn((B, L), device=dev, dtype=out.dtype) * int_sigma)
        it = it * noise * valid
        mx = it.amax(dim=1, keepdim=True).clamp_min(1e-6)
        it = it / mx
        out[:, :, 1] = torch.sqrt(it.clamp_min(0.0)) * valid
        out[:, :, 2] = (torch.log1p(100.0 * it.clamp_min(0.0)) / math.log(101.0)) * valid

    # 3. Random peak dropout (only on molecules with > 6 peaks; preserve top-3 peaks by intensity)
    if drop_p > 0.0:
        can_drop = valid & (lengths[:, None] > 6)
        # Keep top-3 intense peaks always
        top3_vals = torch.topk(out[:, :, 1], k=3, dim=1).values[:, -1:]
        not_top3 = out[:, :, 1] < top3_vals
        drop_mask = can_drop & not_top3 & (torch.rand((B, L), device=dev) < drop_p)
        if drop_mask.any():
            out = out.masked_fill(drop_mask.unsqueeze(-1), 0.0)
    return out, lengths


@torch.inference_mode()
def fast_validate(
    model: SpectrumCandidateModel,
    cfg: dict,
    dev: torch.device,
    fp_gpu: torch.Tensor,
    peaks_gpu: torch.Tensor,
    meta_gpu: torch.Tensor,
    len_gpu: torch.Tensor,
    aid_gpu: torch.Tensor,
    val_eval_pack: dict,
) -> dict:
    """Fast Fold-0 diagnostic on 2,500 val molecules across all / np / timstof / neg strata."""
    model.eval()
    # Encode all unique candidate molecule IDs needed for diagnostic
    u_mols = val_eval_pack["unique_mols_gpu"]
    emb_chunks = []
    for s in range(0, len(u_mols), 32768):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            emb_chunks.append(model.encode_molecules(fp_gpu[u_mols[s : s + 32768]].float()).float())
    emb_u = torch.cat(emb_chunks, dim=0)
    # Build dense table only over val_eval_pack size (indexed via local_idx)
    res = {}
    for sname, sdata in val_eval_pack["strata"].items():
        rows_gpu = sdata["rows_gpu"]
        owner_gpu = sdata["owner_gpu"]
        cnt_gpu = sdata["cnt_gpu"]
        cands_loc = sdata["cands_loc_gpu"]  # [M, 256] index into emb_u
        cands_glob = sdata["cands_glob_gpu"]  # [M, 256] global mol_idx for fp_gpu
        n_q = len(cnt_gpu)
        zs, ps = [], []
        for s in range(0, len(rows_gpu), 1024):
            r = rows_gpu[s : s + 1024]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                z, p = model.encode_spectra(peaks_gpu[r].float(), len_gpu[r].long(), meta_gpu[r].float(), aid_gpu[r].long())
            zs.append(z.float())
            ps.append(p.float())
        z_all = torch.cat(zs, dim=0)
        p_all = torch.cat(ps, dim=0)
        zm = torch.zeros((n_q, z_all.shape[1]), device=dev, dtype=torch.float32).index_add_(0, owner_gpu, z_all) / cnt_gpu
        pm = torch.zeros((n_q, p_all.shape[1]), device=dev, dtype=torch.float32).index_add_(0, owner_gpu, p_all) / cnt_gpu

        ranks = []
        for b in range(0, n_q, 256):
            cl = cands_loc[b : b + 256]
            cg = cands_glob[b : b + 256]
            ce = emb_u[cl]
            cf = fp_gpu[cg].float()
            sc = (ce @ zm[b : b + 256, :, None]).squeeze(-1) / cfg["temperature"] + (
                cfg["fp_score_weight"] * (cf @ pm[b : b + 256, :, None]).squeeze(-1) / cfg["fp_bits"]
            )
            rk = 1 + (sc[:, 1:] >= sc[:, :1]).sum(dim=1)
            ranks.append(rk.cpu().numpy())
        rk_np = np.concatenate(ranks)
        rr = np.where(rk_np <= 25, 1.0 / rk_np, 0.0)
        res[sname] = {"n": int(n_q), "mrr25": float(rr.mean()), "top1": float((rk_np == 1).mean())}
    model.train()
    return res


def build_fast_val_pack(mol_df: pd.DataFrame, spec_df: pd.DataFrame, dev: torch.device, max_q_per_stratum: int = 2000, val_fold: int = 0) -> dict:
    """Builds fixed validation queries for val_fold (up to 4 test-adduct spectra/mol, 256 hard candidates)."""
    rng = np.random.default_rng(20261211 + val_fold)
    if val_fold == 0:
        val_ids = np.flatnonzero(mol_df["split"].values == "validation")
    else:
        val_ids = np.flatnonzero(mol_df["fold_identity"].values == val_fold)
    is_np = mol_df["is_np"].values
    is_t10 = spec_df["adduct"].isin(TEST_ADDUCTS).values
    is_tims = (spec_df["instrument_type"].values == "timsTOF") & is_t10
    is_neg = (spec_df["adduct"].str.endswith("-").values) & is_t10

    mol_of = spec_df["mol_idx"].values
    order = np.argsort(mol_of, kind="stable")
    owner_s = mol_of[order]
    starts = np.searchsorted(owner_s, val_ids, "left")
    ends = np.searchsorted(owner_s, val_ids, "right")

    raw_q = {"all": {}, "np": {}, "timstof": {}, "neg": {}}
    for m_id, s0, e0 in zip(val_ids, starts, ends):
        rows = order[s0:e0]
        r_t10 = rows[is_t10[rows]]
        if len(r_t10):
            pick = np.sort(rng.choice(r_t10, min(4, len(r_t10)), replace=False))
            raw_q["all"][int(m_id)] = pick
            if is_np[m_id]:
                raw_q["np"][int(m_id)] = pick
        r_tm = rows[is_tims[rows]]
        if len(r_tm):
            raw_q["timstof"][int(m_id)] = np.sort(rng.choice(r_tm, min(4, len(r_tm)), replace=False))
        r_ng = rows[is_neg[rows]]
        if len(r_ng):
            raw_q["neg"][int(m_id)] = np.sort(rng.choice(r_ng, min(4, len(r_ng)), replace=False))

    # Subsample strata for fast per-epoch diagnostic
    sub_q = {}
    for k, d in raw_q.items():
        ks = sorted(d.keys())
        if len(ks) > max_q_per_stratum:
            ks = sorted(rng.choice(ks, max_q_per_stratum, replace=False).tolist())
        sub_q[k] = {i: d[i] for i in ks}

    all_targets = sorted(set().union(*[q.keys() for q in sub_q.values()]))
    # Build 255 decoys from all molecules in cache
    formulas = mol_df["formula"].values
    masses = mol_df["mass"].values.astype(np.float64)
    codes, uniq_f = pd.factorize(formulas)
    by_f = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniq_f)))]
    m_ord = np.argsort(masses, kind="stable")
    m_sorted = masses[m_ord]
    cands = {}
    for i in all_targets:
        c = codes[i]
        same = by_f[bounds[c] : bounds[c + 1]]
        same = same[same != i]
        pos = int(np.searchsorted(m_sorted, masses[i]))
        nb = m_ord[max(0, pos - 260) : min(len(masses), pos + 261)]
        nb = nb[nb != i]
        nb = nb[np.argsort(np.abs(masses[nb] - masses[i]), kind="stable")]
        if len(same):
            nb = nb[~np.isin(nb, same)]
            cat = np.concatenate([same, nb])[:255]
        else:
            cat = nb[:255]
        cands[i] = np.r_[i, cat].astype(np.int64)

    uniq_mols = np.unique(np.concatenate(list(cands.values())))
    g2l = np.full(len(mol_df), -1, dtype=np.int64)
    g2l[uniq_mols] = np.arange(len(uniq_mols), dtype=np.int64)

    strata_gpu = {}
    for sname, q in sub_q.items():
        ids = sorted(q.keys())
        rows = np.concatenate([q[i] for i in ids]).astype(np.int64)
        owner = np.repeat(np.arange(len(ids), dtype=np.int64), [len(q[i]) for i in ids])
        cnt = np.bincount(owner, minlength=len(ids)).astype(np.float32)[:, None]
        cg = np.stack([cands[i] for i in ids], axis=0)
        cl = g2l[cg]
        strata_gpu[sname] = {
            "rows_gpu": torch.tensor(rows, device=dev, dtype=torch.long),
            "owner_gpu": torch.tensor(owner, device=dev, dtype=torch.long),
            "cnt_gpu": torch.tensor(cnt, device=dev, dtype=torch.float32),
            "cands_glob_gpu": torch.tensor(cg, device=dev, dtype=torch.long),
            "cands_loc_gpu": torch.tensor(cl, device=dev, dtype=torch.long),
        }
    return {"unique_mols_gpu": torch.tensor(uniq_mols, device=dev, dtype=torch.long), "strata": strata_gpu}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--embedding", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--hard-negatives", type=int, default=32)
    ap.add_argument("--negative-pool", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps-per-epoch", type=int, default=500)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--np-weight", type=float, default=4.0)
    ap.add_argument("--fold", type=int, default=0, help="0 = Fold-0 holdout, -1 = full refit")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--mz-ppm", type=float, default=0.0)
    ap.add_argument("--int-sigma", type=float, default=0.08)
    ap.add_argument("--drop-p", type=float, default=0.0)
    # Stage-2 timsTOF fine-tune options
    ap.add_argument("--finetune-timstof", action="store_true")
    ap.add_argument("--init-ckpt", type=str, default=None)
    ap.add_argument("--patience", type=int, default=100)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = {
        "width": args.width,
        "layers": args.layers,
        "heads": args.heads,
        "embedding": args.embedding,
        "fp_bits": 2048,
        "max_peaks": 96,
        "min_peaks": 3,
        "dropout": args.dropout,
        "temperature": 0.1,
        "aux_weight": 0.5,
        "fp_score_weight": 2.0,
        "adduct_vocab": ADDUCT_VOCAB_SIZE,
        "batch_size": args.batch_size,
        "hard_negatives": args.hard_negatives,
        "negative_pool": args.negative_pool,
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "weight_decay": args.weight_decay,
        "np_weight": args.np_weight,
        "fold": args.fold,
        "seed": args.seed,
        "finetune_timstof": args.finetune_timstof,
        "init_ckpt": args.init_ckpt,
        "mz_ppm": args.mz_ppm,
        "int_sigma": args.int_sigma,
        "drop_p": args.drop_p,
    }
    print(f"[S38-Train] Config: {json.dumps(cfg)}", flush=True)

    # Load cache into RAM + GPU VRAM (RTX 4080 32GB easily fits all ~2.7 GB!)
    mol_df = pd.read_parquet(CACHE_DIR / "molecules.parquet")
    spec_df = pd.read_parquet(CACHE_DIR / "spectra.parquet")
    n_spec = len(spec_df)
    n_mol = len(mol_df)
    print(f"[S38-Train] Loading cache: {n_mol:,} mols, {n_spec:,} spectra -> GPU VRAM...", flush=True)

    fp_np = np.load(CACHE_DIR / "fingerprints.npy")
    peaks_mm = np.memmap(CACHE_DIR / "peaks.bin", mode="r", dtype="<f2", shape=(n_spec, 96, 4))
    meta_mm = np.memmap(CACHE_DIR / "metadata.bin", mode="r", dtype="<f4", shape=(n_spec, 4))

    fp_gpu = torch.from_numpy(fp_np).to(dev)
    peaks_gpu = torch.from_numpy(np.array(peaks_mm, copy=True)).to(dev)
    meta_gpu = torch.from_numpy(np.array(meta_mm, copy=True)).to(dev)
    len_gpu = torch.from_numpy(spec_df["length"].values.astype(np.int16)).to(dev)
    aid_gpu = torch.from_numpy(spec_df["adduct_id"].values.astype(np.int16)).to(dev)
    print(f"  GPU VRAM allocated after cache load: {torch.cuda.memory_allocated()/1e9:.2f} GB ({time.time()-t0:.1f}s)", flush=True)

    # Filter spectra if Stage-2 timsTOF fine-tuning
    if args.finetune_timstof:
        keep_spec = ((spec_df["instrument_type"].values == "timsTOF") & spec_df["adduct"].isin(TEST_ADDUCTS).values)
        print(f"  [timsTOF FT] Filtered spectra: {int(keep_spec.sum()):,} / {n_spec:,}", flush=True)
    else:
        keep_spec = np.ones(n_spec, dtype=bool)

    # Build fast CSR index of spectra per molecule
    spec_rows_kept = np.flatnonzero(keep_spec)
    mol_of_kept = spec_df["mol_idx"].values[spec_rows_kept]
    ord_s = np.argsort(mol_of_kept, kind="stable")
    csr_rows = spec_rows_kept[ord_s].astype(np.int64)
    mol_sorted = mol_of_kept[ord_s]
    csr_starts = np.searchsorted(mol_sorted, np.arange(n_mol), side="left").astype(np.int64)
    csr_ends = np.searchsorted(mol_sorted, np.arange(n_mol), side="right").astype(np.int64)
    csr_counts = csr_ends - csr_starts

    if args.fold == 0:
        trn_mask = (mol_df["split"].values == "train") & (csr_counts > 0)
    elif args.fold > 0:
        trn_mask = (mol_df["fold_identity"].values != args.fold) & (csr_counts > 0)
    else:
        trn_mask = csr_counts > 0
    trn_ids = np.flatnonzero(trn_mask).astype(np.int32)
    print(f"  Train molecules: {len(trn_ids):,} (NP={int(mol_df['is_np'].values[trn_ids].sum()):,})", flush=True)

    # Build/load hard negative pools strictly over trn_ids
    pool_tag = f"hard_pools_f{args.fold}_tims{int(args.finetune_timstof)}_p{args.negative_pool}.npy"
    hard_pools = build_hard_pools(mol_df, trn_ids, pool_size=args.negative_pool, cache_path=CACHE_DIR / pool_tag)

    # Sampling weights (NP 4x)
    w_trn = np.where(mol_df["is_np"].values[trn_ids], float(args.np_weight), 1.0).astype(np.float64)
    p_trn = w_trn / w_trn.sum()
    p_trn_gpu = torch.tensor(p_trn, device=dev, dtype=torch.float32)
    trn_ids_gpu = torch.tensor(trn_ids, device=dev, dtype=torch.long)
    hard_pools_gpu = torch.tensor(hard_pools, device=dev, dtype=torch.long)
    csr_rows_gpu = torch.tensor(csr_rows, device=dev, dtype=torch.long)
    csr_starts_gpu = torch.tensor(csr_starts, device=dev, dtype=torch.long)
    csr_counts_gpu = torch.tensor(csr_counts, device=dev, dtype=torch.long)

    # Positive class weights for auxiliary 2048-bit FP BCE
    counts = fp_np[trn_ids].sum(axis=0, dtype=np.float64)
    pos_weight = torch.tensor(np.clip((len(trn_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=dev, dtype=torch.float32)

    val_pack = build_fast_val_pack(mol_df, spec_df, dev, val_fold=args.fold) if args.fold >= 0 else None

    # Build model
    model = SpectrumCandidateModel(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model params: {n_params:,}", flush=True)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(ck["state_dict"])
        print(f"  Initialized weights from {args.init_ckpt}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
    total_steps = args.epochs * args.steps_per_epoch
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # If fine-tuning, log epoch-0 baseline before any update!
    history = []
    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    select_key = "timstof" if args.finetune_timstof else "np"

    if val_pack is not None and args.finetune_timstof:
        v0 = fast_validate(model, cfg, dev, fp_gpu, peaks_gpu, meta_gpu, len_gpu, aid_gpu, val_pack)
        print(
            f"  [EP 00 INIT] all={v0['all']['mrr25']:.4f} np={v0['np']['mrr25']:.4f} "
            f"tims={v0['timstof']['mrr25']:.4f} neg={v0['neg']['mrr25']:.4f}",
            flush=True,
        )
        history.append({"epoch": 0, "val": v0})
        best_score = v0[select_key]["mrr25"]

    B = args.batch_size
    K_NEG = args.hard_negatives
    labels = torch.arange(B, device=dev, dtype=torch.long)

    global_step = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = 0.0
        ret_sum = 0.0
        aux_sum = 0.0

        for _ in range(args.steps_per_epoch):
            # Sample B unique train indices without replacement weighted by p_trn_gpu
            loc_idx = torch.multinomial(p_trn_gpu, B, replacement=False)
            bid = trn_ids_gpu[loc_idx]  # [B] global mol_idx

            # Sample 1 random spectrum per molecule on GPU
            cnts = csr_counts_gpu[bid]
            offsets = (torch.rand(B, device=dev) * cnts.float()).long().clamp_max(cnts - 1)
            sr = csr_rows_gpu[csr_starts_gpu[bid] + offsets]

            # Sample K_NEG DISTINCT hard negatives per molecule (without replacement)
            pool_loc = hard_pools_gpu[loc_idx]  # [B, 128]
            neg_cols = torch.rand((B, args.negative_pool), device=dev).argsort(dim=1)[:, :K_NEG]
            neg_ids = torch.gather(pool_loc, 1, neg_cols)  # [B, K_NEG]

            # Mask collisions between neg_ids and in-batch positives bid
            dup = (neg_ids.unsqueeze(-1) == bid.view(1, 1, B)).any(dim=-1)

            x_raw = peaks_gpu[sr].float()
            l_raw = len_gpu[sr].long()
            x_aug, l_aug = augment_peaks_gpu(x_raw, l_raw, args.mz_ppm, args.int_sigma, args.drop_p)
            m_raw = meta_gpu[sr].float()
            a_raw = aid_gpu[sr].long()

            fp_pos = fp_gpu[bid].float()
            fp_neg = fp_gpu[neg_ids.reshape(-1)].float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                z, pred = model.encode_spectra(x_aug, l_aug, m_raw, a_raw)
                m_pos = model.encode_molecules(fp_pos)
                m_neg = model.encode_molecules(fp_neg).view(B, K_NEG, -1)

                pos_logits = (z.float() @ m_pos.float().T) / cfg["temperature"]
                neg_logits = torch.einsum("bd,bkd->bk", z.float(), m_neg.float()) / cfg["temperature"]
                neg_logits = neg_logits.masked_fill(dup, -1e9)
                ret_loss = F.cross_entropy(torch.cat([pos_logits, neg_logits], dim=1), labels)
                aux_loss = F.binary_cross_entropy_with_logits(pred.float(), fp_pos, pos_weight=pos_weight)
                loss = ret_loss + cfg["aux_weight"] * aux_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1

            loss_sum += float(loss.detach())
            ret_sum += float(ret_loss.detach())
            aux_sum += float(aux_loss.detach())

        rec = {
            "epoch": ep,
            "loss": round(loss_sum / args.steps_per_epoch, 5),
            "ret": round(ret_sum / args.steps_per_epoch, 5),
            "aux": round(aux_sum / args.steps_per_epoch, 5),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "sec": round(time.time() - ep_t0, 1),
        }

        do_val = val_pack is not None and (ep % args.val_every == 0 or ep == args.epochs or args.finetune_timstof)
        if do_val:
            vm = fast_validate(model, cfg, dev, fp_gpu, peaks_gpu, meta_gpu, len_gpu, aid_gpu, val_pack)
            rec["val"] = vm
            cur = vm[select_key]["mrr25"]
            mark = ""
            if cur > best_score:
                best_score = cur
                best_epoch = ep
                bad_epochs = 0
                mark = " *BEST*"
                torch.save(
                    {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": ep, "cfg": cfg, "val": vm},
                    out_dir / "best_validation_model.pt",
                )
            else:
                bad_epochs += 1
            print(
                f"  EP {ep:02d}/{args.epochs} loss={rec['loss']:.4f} (ret={rec['ret']:.4f} aux={rec['aux']:.4f}) "
                f"lr={rec['lr']:.2e} {rec['sec']:.1f}s | "
                f"all={vm['all']['mrr25']:.4f} np={vm['np']['mrr25']:.4f} "
                f"tims={vm['timstof']['mrr25']:.4f} neg={vm['neg']['mrr25']:.4f}{mark}",
                flush=True,
            )
        else:
            print(
                f"  EP {ep:02d}/{args.epochs} loss={rec['loss']:.4f} (ret={rec['ret']:.4f} aux={rec['aux']:.4f}) "
                f"lr={rec['lr']:.2e} {rec['sec']:.1f}s",
                flush=True,
            )

        history.append(rec)
        (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))
        if val_pack is not None and bad_epochs >= args.patience:
            print(f"  Early stopping at epoch {ep} (best_epoch={best_epoch}, best_{select_key}={best_score:.4f})", flush=True)
            break

    final_name = "final_model.pt" if args.fold == -1 else "last_model.pt"
    torch.save(
        {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": ep, "cfg": cfg},
        out_dir / final_name,
    )
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    summary = {
        "best_epoch": best_epoch,
        "best_select_key": select_key,
        "best_score": best_score,
        "final_epoch": ep,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "training_result.json").write_text(json.dumps(summary, indent=2))
    print(f"[S38-Train] DONE in {summary['total_minutes']:.2f} min: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
