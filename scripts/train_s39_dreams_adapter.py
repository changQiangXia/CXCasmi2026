#!/usr/bin/env python3
"""GPU-resident trainer for S39-DreaMS-NP4 (Paradigm-3: GeMS DreaMS SSL + Polarity-FiLM + Cross-Batch Queue).

Incorporates ALL cdx(max) co-design upgrades:
  1. Polarity-conditioned FiLM residual blocks (fixes positive-heavy GeMS OOD negative mode).
  2. Explicit masked-CE metadata + learned <UNK> adduct embedding (all 27 adducts, 0 test UNKs).
  3. Multi-Scale Molecule FP option (--fp-mode morgan2048 | multifp3238 = Morgan r1 1024 + r2 2048 + MACCS 166).
  4. 4,096-slot cross-batch MoCo-style negative queue (excluding same mol_idx collisions) + 32 hard negatives.
  5. Polarity-balanced sampling (35% neg / 65% pos spectrum draws) + NP 4x oversampling.
  6. Decoupled auxiliary head (random 50% bit-masking, pure contrastive scoring fp_score_weight=0.0 by default
     to prevent triple-counting the same FP representation).
  7. Multi-fold support (--fold 0..4 for OOF gating & Fold-1 confirmation, --fold -1 for full refit).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s38_specbienc_features import ADDUCT_VOCAB_SIZE, TEST_ADDUCTS
from src.s39_dreams_backbone import S39DreaMSAdapterModel
from scripts.train_s38_specbienc import build_hard_pools, seed_all

S38_CACHE = ROOT / "data" / "s38_specbienc_cache"
S39_CACHE = ROOT / "data" / "s39_dreams_cache"


def load_fp_matrix(fp_mode: str) -> np.ndarray:
    if fp_mode == "morgan2048":
        return np.load(S38_CACHE / "fingerprints.npy")
    if fp_mode == "multifp3238":
        p = S39_CACHE / "multifp_3238_packed.npy"
        packed = np.load(p)
        bits = np.unpackbits(packed, axis=1)[:, :3238]
        return bits
    raise ValueError(f"Unknown fp_mode={fp_mode}")


def build_fold_val_pack(mol_df: pd.DataFrame, spec_df: pd.DataFrame, val_fold: int, dev: torch.device, max_q_per_stratum: int = 2000) -> dict:
    rng = np.random.default_rng(20261211 + val_fold)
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

    sub_q = {}
    for k, d in raw_q.items():
        ks = sorted(d.keys())
        if len(ks) > max_q_per_stratum:
            ks = sorted(rng.choice(ks, max_q_per_stratum, replace=False).tolist())
        sub_q[k] = {i: d[i] for i in ks}

    all_targets = sorted(set().union(*[q.keys() for q in sub_q.values()]))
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


@torch.inference_mode()
def fast_validate_s39(
    model: S39DreaMSAdapterModel,
    cfg: dict,
    dev: torch.device,
    fp_gpu: torch.Tensor,
    hp_gpu: torch.Tensor,
    hf_gpu: torch.Tensor,
    meta_gpu: torch.Tensor,
    aid_gpu: torch.Tensor,
    val_eval_pack: dict,
) -> dict:
    model.eval()
    u_mols = val_eval_pack["unique_mols_gpu"]
    emb_chunks = []
    for s in range(0, len(u_mols), 32768):
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            emb_chunks.append(model.encode_molecules(fp_gpu[u_mols[s : s + 32768]].float()).float())
    emb_u = torch.cat(emb_chunks, dim=0)

    fp_sw = float(cfg.get("fp_score_weight", 0.0))
    res = {}
    for sname, sdata in val_eval_pack["strata"].items():
        rows_gpu = sdata["rows_gpu"]
        owner_gpu = sdata["owner_gpu"]
        cnt_gpu = sdata["cnt_gpu"]
        cands_loc = sdata["cands_loc_gpu"]
        cands_glob = sdata["cands_glob_gpu"]
        n_q = len(cnt_gpu)
        zs, ps = [], []
        for s in range(0, len(rows_gpu), 2048):
            r = rows_gpu[s : s + 2048]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                z, p = model.encode_spectra_from_dreams(
                    hp_gpu[r].float(), hf_gpu[r].float(), meta_gpu[r].float(), aid_gpu[r].long()
                )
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
            sc = (ce @ zm[b : b + 256, :, None]).squeeze(-1) / cfg["temperature"]
            if fp_sw > 0.0:
                cf = fp_gpu[cg].float()
                sc = sc + fp_sw * (cf @ pm[b : b + 256, :, None]).squeeze(-1) / cfg["fp_bits"]
            rk = 1 + (sc[:, 1:] >= sc[:, :1]).sum(dim=1)
            ranks.append(rk.cpu().numpy())
        rk_np = np.concatenate(ranks)
        rr = np.where(rk_np <= 25, 1.0 / rk_np, 0.0)
        res[sname] = {"n": int(n_q), "mrr25": float(rr.mean()), "top1": float((rk_np == 1).mean())}
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp-mode", choices=["morgan2048", "multifp3238"], default="multifp3238")
    ap.add_argument("--hidden-dim", type=int, default=1024)
    ap.add_argument("--embedding", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--noise-std", type=float, default=0.03)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--hard-negatives", type=int, default=32)
    ap.add_argument("--negative-pool", type=int, default=128)
    ap.add_argument("--queue-size", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--aux-weight", type=float, default=0.25)
    ap.add_argument("--fp-score-weight", type=float, default=0.0)
    ap.add_argument("--neg-spec-prob", type=float, default=0.35, help="Fraction of batch preferentially drawn from neg-mode spectra when available")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--warmup-steps", type=int, default=800)
    ap.add_argument("--weight-decay", type=float, default=0.02)
    ap.add_argument("--np-weight", type=float, default=4.0)
    ap.add_argument("--fold", type=int, default=0, help="0..4 = strict holdout fold, -1 = full train")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--val-every", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    fp_np = load_fp_matrix(args.fp_mode)
    fp_bits = int(fp_np.shape[1])

    cfg = {
        "dreams_dim": 1024,
        "fp_mode": args.fp_mode,
        "fp_bits": fp_bits,
        "hidden_dim": args.hidden_dim,
        "embedding": args.embedding,
        "adduct_vocab_size": ADDUCT_VOCAB_SIZE,
        "dropout": args.dropout,
        "noise_std": args.noise_std,
        "temperature": args.temperature,
        "aux_weight": args.aux_weight,
        "fp_score_weight": args.fp_score_weight,
        "queue_size": args.queue_size,
        "neg_spec_prob": args.neg_spec_prob,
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
    }
    print(f"[S39-Train] Config: {json.dumps(cfg)}", flush=True)

    mol_df = pd.read_parquet(S38_CACHE / "molecules.parquet")
    spec_df = pd.read_parquet(S39_CACHE / "spectra.parquet")
    n_mol = len(mol_df)
    n_spec = len(spec_df)
    print(f"[S39-Train] Loading cache: {n_mol:,} mols, {n_spec:,} spectra, fp={fp_np.shape} -> GPU VRAM...", flush=True)

    hp_mm = np.memmap(S39_CACHE / "h_prec.bin", mode="r", dtype="<f2", shape=(n_spec, 1024))
    hf_mm = np.memmap(S39_CACHE / "h_frag.bin", mode="r", dtype="<f2", shape=(n_spec, 1024))
    mt_mm = np.memmap(S39_CACHE / "metadata.bin", mode="r", dtype="<f4", shape=(n_spec, 4))

    fp_gpu = torch.from_numpy(fp_np).to(dev)
    hp_gpu = torch.from_numpy(np.array(hp_mm, copy=True)).to(dev)
    hf_gpu = torch.from_numpy(np.array(hf_mm, copy=True)).to(dev)
    meta_gpu = torch.from_numpy(np.array(mt_mm, copy=True)).to(dev)
    aid_gpu = torch.from_numpy(spec_df["adduct_id"].values.astype(np.int16)).to(dev)
    print(f"  GPU VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB ({time.time()-t0:.1f}s)", flush=True)

    # CSR indices: all spectra + negative-only spectra (for polarity-balanced batching!)
    mol_of = spec_df["mol_idx"].values
    is_neg_spec = (meta_gpu[:, 3].cpu().numpy() < -0.5)

    def make_csr(mask_s):
        rows_k = np.flatnonzero(mask_s)
        m_k = mol_of[rows_k]
        o = np.argsort(m_k, kind="stable")
        r_s = rows_k[o].astype(np.int64)
        ms = m_k[o]
        st = np.searchsorted(ms, np.arange(n_mol), side="left").astype(np.int64)
        en = np.searchsorted(ms, np.arange(n_mol), side="right").astype(np.int64)
        return r_s, st, en - st

    csr_rows, csr_starts, csr_counts = make_csr(np.ones(n_spec, dtype=bool))
    neg_rows, neg_starts, neg_counts = make_csr(is_neg_spec)

    if args.fold >= 0:
        trn_mask = (mol_df["fold_identity"].values != args.fold) & (csr_counts > 0)
    else:
        trn_mask = csr_counts > 0
    trn_ids = np.flatnonzero(trn_mask).astype(np.int32)
    neg_trn_mask = trn_mask & (neg_counts > 0)
    neg_trn_ids = np.flatnonzero(neg_trn_mask).astype(np.int32)
    print(f"  Train mols: {len(trn_ids):,} (NP={int(mol_df['is_np'].values[trn_ids].sum()):,}, with_neg={len(neg_trn_ids):,})", flush=True)

    pool_tag = f"hard_pools_f{args.fold}_tims0_p{args.negative_pool}.npy"
    hard_pools = build_hard_pools(mol_df, trn_ids, pool_size=args.negative_pool, cache_path=S38_CACHE / pool_tag)
    glob_to_loc = np.full(n_mol, -1, dtype=np.int32)
    glob_to_loc[trn_ids] = np.arange(len(trn_ids), dtype=np.int32)
    neg_trn_loc = glob_to_loc[neg_trn_ids]

    w_trn = np.where(mol_df["is_np"].values[trn_ids], float(args.np_weight), 1.0).astype(np.float64)
    p_trn_gpu = torch.tensor(w_trn / w_trn.sum(), device=dev, dtype=torch.float32)
    w_neg = np.where(mol_df["is_np"].values[neg_trn_ids], float(args.np_weight), 1.0).astype(np.float64)
    p_neg_gpu = torch.tensor(w_neg / w_neg.sum(), device=dev, dtype=torch.float32)

    trn_ids_gpu = torch.tensor(trn_ids, device=dev, dtype=torch.long)
    neg_trn_loc_gpu = torch.tensor(neg_trn_loc, device=dev, dtype=torch.long)
    hard_pools_gpu = torch.tensor(hard_pools, device=dev, dtype=torch.long)
    csr_rows_gpu = torch.tensor(csr_rows, device=dev, dtype=torch.long)
    csr_starts_gpu = torch.tensor(csr_starts, device=dev, dtype=torch.long)
    csr_counts_gpu = torch.tensor(csr_counts, device=dev, dtype=torch.long)
    neg_rows_gpu = torch.tensor(neg_rows, device=dev, dtype=torch.long)
    neg_starts_gpu = torch.tensor(neg_starts, device=dev, dtype=torch.long)
    neg_counts_gpu = torch.tensor(neg_counts, device=dev, dtype=torch.long)

    counts = fp_np[trn_ids].sum(axis=0, dtype=np.float64)
    pos_weight = torch.tensor(np.clip((len(trn_ids) - counts) / (counts + 1.0), 1.0, 20.0), device=dev, dtype=torch.float32)

    val_pack = build_fold_val_pack(mol_df, spec_df, args.fold, dev) if args.fold >= 0 else None

    model = S39DreaMSAdapterModel(cfg).to(dev)
    print(f"  S39 Adapter params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, fused=True)
    total_steps = args.epochs * args.steps_per_epoch
    warmup = min(args.warmup_steps, max(1, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    B = args.batch_size
    B_neg = int(round(B * args.neg_spec_prob))
    B_all = B - B_neg
    K_NEG = args.hard_negatives
    Q_SZ = args.queue_size
    if Q_SZ > 0:
        queue_z = F.normalize(torch.randn((Q_SZ, args.embedding), device=dev, dtype=torch.float32), dim=-1)
        queue_ids = torch.full((Q_SZ,), -1, device=dev, dtype=torch.long)
        q_ptr = 0
    else:
        queue_z = None
        queue_ids = None
        q_ptr = 0

    labels = torch.arange(B, device=dev, dtype=torch.long)
    history = []
    best_score = -1.0
    best_epoch = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sum = ret_sum = aux_sum = 0.0

        for _ in range(args.steps_per_epoch):
            # Polarity-balanced unique molecule draw (dedup across all & neg halves)
            if B_neg > 0:
                loc_neg_pick = neg_trn_loc_gpu[torch.multinomial(p_neg_gpu, B_neg, replacement=False)]
                loc_all_pick = torch.multinomial(p_trn_gpu, B_all + B_neg, replacement=False)
                in_neg = torch.isin(loc_all_pick, loc_neg_pick)
                loc_all_clean = loc_all_pick[~in_neg][:B_all]
                loc_idx = torch.cat([loc_all_clean, loc_neg_pick], dim=0)
                bid = trn_ids_gpu[loc_idx]

                bid_a, bid_n = bid[:B_all], bid[B_all:]
                ca = csr_counts_gpu[bid_a]
                oa = (torch.rand(B_all, device=dev) * ca.float()).long().clamp_max(ca - 1)
                sr_a = csr_rows_gpu[csr_starts_gpu[bid_a] + oa]

                cn = neg_counts_gpu[bid_n]
                on = (torch.rand(B_neg, device=dev) * cn.float()).long().clamp_max(cn - 1)
                sr_n = neg_rows_gpu[neg_starts_gpu[bid_n] + on]
                sr = torch.cat([sr_a, sr_n], dim=0)
            else:
                loc_idx = torch.multinomial(p_trn_gpu, B, replacement=False)
                bid = trn_ids_gpu[loc_idx]
                ca = csr_counts_gpu[bid]
                oa = (torch.rand(B, device=dev) * ca.float()).long().clamp_max(ca - 1)
                sr = csr_rows_gpu[csr_starts_gpu[bid] + oa]

            pool_loc = hard_pools_gpu[loc_idx]
            neg_cols = torch.rand((B, args.negative_pool), device=dev).argsort(dim=1)[:, :K_NEG]
            neg_ids = torch.gather(pool_loc, 1, neg_cols)
            dup_h = (neg_ids.unsqueeze(-1) == bid.view(1, 1, B)).any(dim=-1)
            dup_q = ((queue_ids.unsqueeze(0) == bid.unsqueeze(1)) | (queue_ids.unsqueeze(0) < 0)) if Q_SZ > 0 else None

            hp_b = hp_gpu[sr].float()
            hf_b = hf_gpu[sr].float()
            if args.noise_std > 0.0:
                hp_b = hp_b + torch.randn_like(hp_b) * args.noise_std
                hf_b = hf_b + torch.randn_like(hf_b) * args.noise_std
            m_b = meta_gpu[sr].float()
            a_b = aid_gpu[sr].long()
            fp_pos = fp_gpu[bid].float()
            fp_neg = fp_gpu[neg_ids.reshape(-1)].float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                z, pred = model.encode_spectra_from_dreams(hp_b, hf_b, m_b, a_b)
                m_pos = model.encode_molecules(fp_pos)
                m_neg = model.encode_molecules(fp_neg).view(B, K_NEG, -1)

                zf, mpf, mnf = z.float(), m_pos.float(), m_neg.float()
                pos_logits = (zf @ mpf.T) / cfg["temperature"]
                hard_logits = (torch.einsum("bd,bkd->bk", zf, mnf) / cfg["temperature"]).masked_fill(dup_h, -1e9)
                if Q_SZ > 0:
                    q_logits = ((zf @ queue_z.T) / cfg["temperature"]).masked_fill(dup_q, -1e9)
                    logits = torch.cat([pos_logits, hard_logits, q_logits], dim=1)
                else:
                    logits = torch.cat([pos_logits, hard_logits], dim=1)
                ret_loss = F.cross_entropy(logits, labels)

                if cfg["aux_weight"] > 0.0:
                    # 50% random bit masking per batch to decouple aux target from direct lookup
                    bmask = (torch.rand((1, fp_bits), device=dev) < 0.5).float()
                    bce = F.binary_cross_entropy_with_logits(pred.float(), fp_pos, pos_weight=pos_weight, reduction="none")
                    aux_loss = (bce * bmask).sum() / (bmask.sum() * B).clamp_min(1.0)
                    loss = ret_loss + cfg["aux_weight"] * aux_loss
                else:
                    aux_loss = torch.zeros((), device=dev)
                    loss = ret_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if Q_SZ > 0:
                with torch.no_grad():
                    end_p = q_ptr + B
                    if end_p <= Q_SZ:
                        queue_z[q_ptr:end_p] = mpf.detach()
                        queue_ids[q_ptr:end_p] = bid
                    else:
                        first = Q_SZ - q_ptr
                        queue_z[q_ptr:] = mpf[:first].detach()
                        queue_ids[q_ptr:] = bid[:first]
                        rem = B - first
                        queue_z[:rem] = mpf[first:].detach()
                        queue_ids[:rem] = bid[first:]
                    q_ptr = end_p % Q_SZ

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

        if val_pack is not None and (ep % args.val_every == 0 or ep == args.epochs):
            vm = fast_validate_s39(model, cfg, dev, fp_gpu, hp_gpu, hf_gpu, meta_gpu, aid_gpu, val_pack)
            rec["val"] = vm
            # Composite selection: 0.6*NP + 0.4*NEG to protect negative-mode FiLM!
            cur = 0.6 * vm["np"]["mrr25"] + 0.4 * vm["neg"]["mrr25"]
            mark = ""
            if cur > best_score:
                best_score = cur
                best_epoch = ep
                mark = " *BEST*"
                torch.save(
                    {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": ep, "cfg": cfg, "val": vm},
                    out_dir / "best_validation_model.pt",
                )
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

    final_name = "final_model.pt" if args.fold == -1 else "last_model.pt"
    torch.save(
        {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "epoch": ep, "cfg": cfg},
        out_dir / final_name,
    )
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    summary = {
        "best_epoch": best_epoch,
        "best_composite_np60_neg40": best_score,
        "final_epoch": ep,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "training_result.json").write_text(json.dumps(summary, indent=2))
    print(f"[S39-Train] DONE in {summary['total_minutes']:.2f} min: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
