#!/usr/bin/env python3
"""Train `S19-H1P` Physics Dual-Encoder on RTX 4080 (`BF16` + exact `float64` GPU physics frontend).

Key Upgrades over `long/v80/v1`:
  1. 100% zero-leakage split (`Val1000` early stop ONLY; ALL 4,120 `CV-v3` mols strictly blind!).
  2. Exact `float64` GPU mass defects (`3.9 mDa` Fourier), 6-base Kendrick, 29-adduct, stepped-CE, M+1/M+2, `P×P` pair-bias.
  3. Multi-spectrum bag training (`K=2` distinct spectra/molecule -> end-to-end learned `spec_quality_head`!).
  4. Hard same-formula negative mining (`B=128` mols + `32` hard negatives/mol = `160` candidates/query).
  5. Multi-Library (11 libs) + Instrument (`is_tims`) ramped GRL (`0 -> 0.05`) + 4,263-bit Multi-FP BCE + 11-dim Formula SmoothL1.
  6. Warmup (1k) + Cosine LR (`4e-4 -> 2e-5` over `--total-steps 80000`) with seamless `--resume` across `2k smoke -> 10k pilot -> 80k full`!
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s19_h1p_model import (  # noqa: E402
    META_DIM,
    MULTI_FP_BITS,
    S19H1PModel,
    build_peak_tensor_from_raw_f64,
    pool_molecule_spectra_quality,
)

CACHE_DIR = ROOT / "data/s19_h1p_cache"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def build_hard_pools(mol_df: pd.DataFrame, allowed_ids: np.ndarray, pool_size: int = 128) -> dict[int, np.ndarray]:
    """Same-formula isomers first, then closest exact-mass neighbors — strictly within `allowed_ids`."""
    allowed = np.asarray(allowed_ids, dtype=np.int64)
    formulas = mol_df["formula"].to_numpy()
    masses_all = mol_df["mass"].to_numpy(dtype=np.float64)
    by_form: dict[str, list[int]] = collections.defaultdict(list)
    for i in allowed:
        by_form[str(formulas[i])].append(int(i))

    order = allowed[np.argsort(masses_all[allowed], kind="stable")]
    sorted_m = masses_all[order]
    n_ord = len(order)
    pools: dict[int, np.ndarray] = {}
    for i in allowed:
        ii = int(i)
        same = [j for j in by_form[str(formulas[ii])] if j != ii]
        if len(same) >= pool_size:
            pools[ii] = np.asarray(same[:pool_size], dtype=np.int64)
            continue
        pos = int(np.searchsorted(sorted_m, masses_all[ii]))
        lo = max(0, pos - pool_size)
        hi = min(n_ord, pos + pool_size + 1)
        nearby = order[lo:hi].tolist()
        nearby.sort(key=lambda j: (abs(masses_all[j] - masses_all[ii]), j))
        seen = {ii}
        out: list[int] = []
        for j in same + nearby:
            if j not in seen:
                seen.add(j)
                out.append(j)
                if len(out) >= pool_size:
                    break
        pools[ii] = np.asarray(out, dtype=np.int64)
    return pools


class S19CacheData:
    def __init__(self, cache_dir: Path) -> None:
        t0 = time.time()
        self.root = cache_dir
        self.audit = json.loads((cache_dir / "audit.json").read_text(encoding="utf-8"))
        assert self.audit["nist_rows"] == 0
        assert self.audit["leakage_train_vs_val1000"] == 0
        assert self.audit["leakage_train_vs_blind_cv3"] == 0

        self.mol = pd.read_parquet(cache_dir / "molecules.parquet")
        idx = np.load(cache_dir / "spec_idx.npz")
        self.mol_idx = idx["mol_idx"]
        self.lengths = idx["lengths"]
        self.adduct_id = idx["adduct_id"]
        self.lib_id = idx["lib_id"]
        self.is_tims = idx["is_tims"]
        n = len(self.mol_idx)
        p = int(self.audit["max_peaks"])

        self.peaks_mz = np.memmap(cache_dir / "peaks_mz.bin", mode="r", dtype=np.float64, shape=(n, p))
        self.peaks_it = np.memmap(cache_dir / "peaks_it.bin", mode="r", dtype=np.float32, shape=(n, p))
        self.meta = np.memmap(cache_dir / "meta.bin", mode="r", dtype=np.float32, shape=(n, META_DIM))
        self.prec_mz = np.memmap(cache_dir / "prec_mz.bin", mode="r", dtype=np.float64, shape=(n,))

        fp_packed = np.load(cache_dir / "fp_packed.npy")
        self.fp = np.unpackbits(fp_packed, axis=1)[:, :MULTI_FP_BITS]  # uint8 (M, 4263) ~1.17 GB in RAM!
        self.formula_targets = np.load(cache_dir / "formula_targets.npy")  # float32 (M, 11)

        # Group spectrum indices by mol_idx (vectorized fast groupby!)
        order = np.argsort(self.mol_idx, kind="stable")
        sorted_m = self.mol_idx[order]
        uniq_m, start_ix, counts = np.unique(sorted_m, return_index=True, return_counts=True)
        self.by_mol: dict[int, np.ndarray] = {}
        for m, st, ct in zip(uniq_m.tolist(), start_ix.tolist(), counts.tolist()):
            self.by_mol[m] = order[st : st + ct]

        has_spec = np.array([i in self.by_mol for i in range(len(self.mol))], dtype=bool)
        self.train_ids = np.where((self.mol["split"].to_numpy() == "train") & has_spec)[0]
        self.val1000_ids = np.where((self.mol["split"].to_numpy() == "val1000") & has_spec)[0]
        self.blind_ids = np.where((self.mol["split"].to_numpy() == "blind_holdout") & has_spec)[0]
        assert not (set(self.train_ids) & set(self.val1000_ids))
        assert not (set(self.train_ids) & set(self.blind_ids))
        print(
            f"[S19CacheData] Loaded {n:,} specs, {len(self.mol):,} mols in {time.time()-t0:.1f}s | "
            f"train={len(self.train_ids):,}, val1000={len(self.val1000_ids):,}, blind={len(self.blind_ids):,}",
            flush=True,
        )

    def fetch_spectra_gpu(
        self, spec_rows: np.ndarray, device: torch.device, *, augment: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mz = torch.from_numpy(np.array(self.peaks_mz[spec_rows], copy=True)).to(device, non_blocking=True)
        it = torch.from_numpy(np.array(self.peaks_it[spec_rows], copy=True)).to(device, non_blocking=True)
        pr = torch.from_numpy(np.array(self.prec_mz[spec_rows], copy=True)).to(device, non_blocking=True)
        ln = torch.from_numpy(self.lengths[spec_rows].astype(np.int64)).to(device, non_blocking=True)
        mt = torch.from_numpy(np.array(self.meta[spec_rows], copy=True)).to(device, non_blocking=True)
        ad = torch.from_numpy(self.adduct_id[spec_rows].astype(np.int64)).to(device, non_blocking=True)
        lb = torch.from_numpy(self.lib_id[spec_rows].astype(np.int64)).to(device, non_blocking=True)
        tm = torch.from_numpy(self.is_tims[spec_rows].astype(np.float32)).to(device, non_blocking=True)
        x = build_peak_tensor_from_raw_f64(mz, it, pr, ln, augment=augment)
        return x, ln, mt, ad, lb, tm


@torch.inference_mode()
def validate_val1000(
    model: S19H1PModel,
    data: S19CacheData,
    val_candidates: dict[int, np.ndarray],
    device: torch.device,
    tau: float,
    fp_score_weight: float,
) -> dict[str, float]:
    model.eval()
    mrrs_q, top1_q, mrrs_u, top1_u = [], [], [], []
    q_stds = []
    for mid, cand_ids in val_candidates.items():
        sr = data.by_mol[mid]
        if len(sr) == 0:
            continue
        # Cap at 32 spectra per validation molecule for speed (exact deterministic head)
        if len(sr) > 32:
            sr = sr[:32]
        zs, ps, qs = [], [], []
        for st in range(0, len(sr), 64):
            x, ln, mt, ad, _, _ = data.fetch_spectra_gpu(sr[st : st + 64], device, augment=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, p, _, q = model.encode_spectra_full(x, ln, mt, ad)
            zs.append(z.float())
            ps.append(p.float())
            qs.append(q.float())
        z_all = torch.cat(zs, dim=0)
        p_all = torch.cat(ps, dim=0)
        q_all = torch.cat(qs, dim=0)
        if len(q_all) > 1:
            q_stds.append(float(q_all.std().item()))

        z_q, p_q, _ = pool_molecule_spectra_quality(z_all, p_all, q_all)
        z_u = F.normalize(z_all.mean(dim=0), dim=-1)
        p_u = p_all.mean(dim=0)

        fp = torch.from_numpy(data.fp[cand_ids].astype(np.float32)).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zm = model.encode_molecules(fp).float()

        sc_q = ((zm @ z_q) / tau + fp_score_weight * (fp @ p_q) / float(MULTI_FP_BITS)).cpu().numpy()
        sc_u = ((zm @ z_u) / tau + fp_score_weight * (fp @ p_u) / float(MULTI_FP_BITS)).cpu().numpy()

        rk_q = 1 + int(np.sum(sc_q[1:] >= sc_q[0]))
        rk_u = 1 + int(np.sum(sc_u[1:] >= sc_u[0]))
        mrrs_q.append(1.0 / rk_q if rk_q <= 25 else 0.0)
        top1_q.append(1.0 if rk_q == 1 else 0.0)
        mrrs_u.append(1.0 / rk_u if rk_u <= 25 else 0.0)
        top1_u.append(1.0 if rk_u == 1 else 0.0)

    return {
        "mrr25_qgate": round(float(np.mean(mrrs_q)), 5),
        "top1_qgate": round(float(np.mean(top1_q)), 5),
        "mrr25_unif": round(float(np.mean(mrrs_u)), 5),
        "top1_unif": round(float(np.mean(top1_u)), 5),
        "qgate_gain": round(float(np.mean(mrrs_q) - np.mean(mrrs_u)), 5),
        "q_logit_std": round(float(np.mean(q_stds)) if q_stds else 0.0, 4),
        "n_val": len(mrrs_q),
    }


def lr_at_step(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    prog = min(1.0, float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def grl_lambda_at_step(step: int, max_lam: float, start_step: int = 2000, end_step: int = 20000) -> float:
    if step <= start_step or max_lam <= 0.0:
        return 0.0
    if step >= end_step:
        return max_lam
    return max_lam * float(step - start_step) / float(max(end_step - start_step, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(ROOT / "experiments/s19-h1p-v1"))
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--batch-mols", type=int, default=128)
    ap.add_argument("--hard-negs", type=int, default=32)
    ap.add_argument("--neg-pool", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--fp-score-weight", type=float, default=2.0)
    ap.add_argument("--aux-fp-weight", type=float, default=0.5)
    ap.add_argument("--aux-form-weight", type=float, default=0.10)
    ap.add_argument("--single-ret-weight", type=float, default=0.50)
    ap.add_argument("--grl-max-lam", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--min-lr", type=float, default=2e-5)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--total-steps", type=int, default=80000)
    ap.add_argument("--stop-step", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--refit-full", action="store_true", help="Full-data refit ONLY AFTER validation sign-off (NEVER evaluate on Val1000/CV-v3!)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(4)
    seed_all(args.seed + (17 if args.refit_full else 0))

    data = S19CacheData(CACHE_DIR)
    n_domains = len(data.audit["lib_vocab"])
    cfg = {
        "model_type": "S19H1PModel",
        "width": 256,
        "heads": 8,
        "layers": 4,
        "embedding": 256,
        "fp_bits": MULTI_FP_BITS,
        "max_peaks": int(data.audit["max_peaks"]),
        "meta_dim": META_DIM,
        "dropout": 0.1,
        "n_domains": n_domains,
        "temperature": args.tau,
        "fp_score_weight": args.fp_score_weight,
        "seed": args.seed,
        "lib_vocab": data.audit["lib_vocab"],
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Training IDs: STRICTLY train_ids during validation stage; all mols ONLY if --refit-full
    active_ids = np.concatenate([data.train_ids, data.val1000_ids, data.blind_ids]) if args.refit_full else data.train_ids
    pool_file = out_dir / ("hard_pools_refit.npy" if args.refit_full else "hard_pools_train.npy")
    if pool_file.is_file():
        pools_arr = np.load(pool_file)
        print(f"[train_s19_h1p] Loaded cached hard pools {pools_arr.shape}", flush=True)
    else:
        print(f"[train_s19_h1p] Building hard negative pools ({len(active_ids):,} mols, pool={args.neg_pool})...", flush=True)
        t_pool = time.time()
        pools_dict = build_hard_pools(data.mol, active_ids, pool_size=args.neg_pool)
        pools_arr = np.zeros((len(data.mol), args.neg_pool), dtype=np.int32)
        for k_id, v_arr in pools_dict.items():
            if len(v_arr) >= args.neg_pool:
                pools_arr[k_id] = v_arr[: args.neg_pool]
            else:
                pools_arr[k_id] = np.resize(v_arr, args.neg_pool)
        np.save(pool_file, pools_arr)
        print(f"  Built & cached hard pools {pools_arr.shape} in {time.time()-t_pool:.1f}s", flush=True)

    # Pin uint8 Multi-FP (1.17 GB) + formula_targets (12 MB) directly on RTX 4080 GPU -> ZERO PCIe bottleneck!
    fp_gpu = torch.from_numpy(data.fp).to(device)
    form_gpu = torch.from_numpy(data.formula_targets).to(device)
    print(f"  Pinned fp_gpu ({fp_gpu.numel()/1e9:.2f} GB uint8) on GPU", flush=True)

    # Validation candidate sets (fixed across epochs: 256 candidates per Val1000 molecule)
    val_cands: dict[int, np.ndarray] = {}
    if not args.refit_full:
        cand_cache = out_dir / "val1000_diag_candidates.npz"
        if cand_cache.is_file():
            z = np.load(cand_cache)
            val_cands = {int(k): z[k] for k in z.files}
        else:
            all_ids = np.arange(len(data.mol), dtype=np.int64)
            vpools = build_hard_pools(data.mol, all_ids, pool_size=255)
            val_cands = {int(i): np.r_[int(i), vpools[int(i)]] for i in data.val1000_ids}
            np.savez_compressed(cand_cache, **{str(k): v for k, v in val_cands.items()})
        print(f"  Prepared Val1000 diagnostic candidates: {len(val_cands)} mols × 256 cands", flush=True)

    # Training-only Multi-FP pos_weight (STRICTLY from active_ids -> ZERO val/blind leakage!)
    fp_counts = np.zeros(MULTI_FP_BITS, dtype=np.float64)
    for st in range(0, len(active_ids), 8192):
        fp_counts += data.fp[active_ids[st : st + 8192]].sum(axis=0)
    pos_weight = torch.tensor(
        np.clip((len(active_ids) - fp_counts) / (fp_counts + 1.0), 1.0, 20.0),
        device=device,
        dtype=torch.float32,
    )

    model = S19H1PModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_step = 0
    best_mrr = -1.0
    best_step = 0
    history: list[dict] = []
    hist_path = out_dir / ("refit_history.json" if args.refit_full else "training_history.json")
    state_path = out_dir / ("refit_state.pt" if args.refit_full else "train_state.pt")

    if args.resume and state_path.is_file():
        ck = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_step = int(ck["step"])
        best_mrr = float(ck.get("best_mrr", -1.0))
        best_step = int(ck.get("best_step", 0))
        if hist_path.is_file():
            history = json.loads(hist_path.read_text(encoding="utf-8"))
        print(f"[train_s19_h1p] Resumed from step={start_step}, best_mrr={best_mrr:.5f} @ step={best_step}", flush=True)

    rng = np.random.default_rng(args.seed + start_step + (99 if args.refit_full else 0))
    B = args.batch_mols
    H = args.hard_negs
    eye_labels = torch.arange(B, device=device, dtype=torch.long)

    print(
        f"[train_s19_h1p] Starting steps {start_step+1}..{args.stop_step} (total_sched={args.total_steps}, "
        f"B={B} mols × K=2 specs, H={H} hard negs, params={sum(p.numel() for p in model.parameters()):,})",
        flush=True,
    )
    model.train()
    t_win = time.time()
    acc_loss = acc_ret = acc_sret = acc_fp = acc_form = acc_dom = acc_tims = 0.0
    win_n = 0

    for step in range(start_step + 1, args.stop_step + 1):
        cur_lr = lr_at_step(step - 1, args.total_steps, args.lr, args.min_lr, args.warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        grl_lam = grl_lambda_at_step(step, args.grl_max_lam)

        # 1. Sample B distinct molecules + K=2 distinct spectra per molecule (when available!)
        batch_ids = rng.choice(active_ids, size=B, replace=False)
        s0 = np.empty(B, dtype=np.int64)
        s1 = np.empty(B, dtype=np.int64)
        has_s1 = np.zeros(B, dtype=bool)
        for bi, mid in enumerate(batch_ids):
            arr = data.by_mol[int(mid)]
            if len(arr) >= 2:
                pick = rng.choice(arr, size=2, replace=False)
                s0[bi] = pick[0]
                s1[bi] = pick[1]
                has_s1[bi] = True
            else:
                s0[bi] = arr[0]
                s1[bi] = arr[0]
                has_s1[bi] = False

        # Sample H distinct hard negatives per molecule (vectorized argpartition -> 0.1 ms, zero within-row dups!)
        col_pick = np.argpartition(rng.random((B, args.neg_pool)), H, axis=1)[:, :H]
        neg = pools_arr[batch_ids[:, None], col_pick].astype(np.int64)  # (B, H)

        # Deduplicate molecule IDs across batch_ids + neg for fast single-pass molecule encoding!
        flat_all = np.concatenate([batch_ids, neg.reshape(-1)])
        uniq_mols, inv_ix = np.unique(flat_all, return_inverse=True)
        uniq_mols_t = torch.from_numpy(uniq_mols).to(device, non_blocking=True)
        pos_u_ix = torch.from_numpy(inv_ix[:B]).to(device, non_blocking=True)
        neg_u_ix = torch.from_numpy(inv_ix[B:].reshape(B, H)).to(device, non_blocking=True)

        # Vectorized GPU duplicate mask (mask any hard neg that also appears in in-batch positives!)
        batch_ids_t = torch.from_numpy(batch_ids).to(device, non_blocking=True)
        neg_t = torch.from_numpy(neg).to(device, non_blocking=True)
        dup_t = (neg_t.unsqueeze(2) == batch_ids_t.view(1, 1, B)).any(dim=-1)

        spec_pair = np.concatenate([s0, s1])  # (2*B,)
        x, ln, mt, ad, lb, tm = data.fetch_spectra_gpu(spec_pair, device, augment=True)
        fp_uniq = fp_gpu[uniq_mols_t].float()
        fp_pos = fp_uniq[pos_u_ix]  # (B, 4263)
        form_pos = form_gpu[batch_ids_t]
        has_s1_t = torch.from_numpy(has_s1).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_all, fp_all, form_all, q_all = model.encode_spectra_full(x, ln, mt, ad)
            z_mol_uniq = model.encode_molecules(fp_uniq)
            dom_logits, inst_logits = model.predict_domains_grl(z_all, grl_lam)

        # Compute ALL losses strictly in FP32!
        z_all_f = z_all.float()
        fp_all_f = fp_all.float()
        form_all_f = form_all.float()
        q_all_f = q_all.float()
        z_mol_u = z_mol_uniq.float()

        z0, z1 = z_all_f[:B], z_all_f[B:]
        fp0, fp1 = fp_all_f[:B], fp_all_f[B:]
        fm0, fm1 = form_all_f[:B], form_all_f[B:]
        q_pair = torch.stack([q_all_f[:B], q_all_f[B:]], dim=1)  # (B, 2)
        bag_mask = torch.stack([torch.ones(B, device=device, dtype=torch.bool), has_s1_t], dim=1)
        q_pair = q_pair.masked_fill(~bag_mask, -1e9)
        w = torch.softmax(q_pair, dim=1)  # (B, 2)

        z_bag = F.normalize(w[:, 0:1] * z0 + w[:, 1:2] * z1, dim=-1)
        fp_bag = w[:, 0:1] * fp0 + w[:, 1:2] * fp1
        fm_bag = w[:, 0:1] * fm0 + w[:, 1:2] * fm1

        m_pos = z_mol_u[pos_u_ix]  # (B, E)
        m_neg = z_mol_u[neg_u_ix]  # (B, H, E)

        def _ret_loss(zq: torch.Tensor) -> torch.Tensor:
            pos_l = (zq @ m_pos.T) / args.tau
            neg_l = torch.einsum("bd,bkd->bk", zq, m_neg) / args.tau
            neg_l = neg_l.masked_fill(dup_t, float("-inf"))
            return F.cross_entropy(torch.cat([pos_l, neg_l], dim=1), eye_labels)

        l_ret_bag = _ret_loss(z_bag)
        l_ret_s0 = _ret_loss(z0)
        if has_s1_t.any():
            # Single-spectrum loss on valid 2nd spectra too!
            pos_l1 = (z1 @ m_pos.T) / args.tau
            neg_l1 = torch.einsum("bd,bkd->bk", z1, m_neg) / args.tau
            neg_l1 = neg_l1.masked_fill(dup_t, float("-inf"))
            ce1 = F.cross_entropy(torch.cat([pos_l1, neg_l1], dim=1), eye_labels, reduction="none")
            l_ret_s1 = (ce1 * has_s1_t.float()).sum() / has_s1_t.float().sum().clamp_min(1.0)
            l_ret_single = 0.5 * (l_ret_s0 + l_ret_s1)
        else:
            l_ret_single = l_ret_s0

        l_fp = F.binary_cross_entropy_with_logits(fp_bag, fp_pos, pos_weight=pos_weight) + 0.25 * F.binary_cross_entropy_with_logits(fp0, fp_pos, pos_weight=pos_weight)
        l_form = F.smooth_l1_loss(fm_bag, form_pos)

        # GRL domain + timsTOF adversarial loss (valid indices only)
        valid_spec = torch.cat([torch.ones(B, device=device, dtype=torch.bool), has_s1_t], dim=0)
        l_dom = F.cross_entropy(dom_logits.float()[valid_spec], lb[valid_spec])
        l_tims = F.binary_cross_entropy_with_logits(inst_logits.float()[valid_spec], tm[valid_spec])

        loss = (
            l_ret_bag
            + args.single_ret_weight * l_ret_single
            + args.aux_fp_weight * l_fp
            + args.aux_form_weight * l_form
            + 0.5 * (l_dom + l_tims)
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc_loss += float(loss.detach())
        acc_ret += float(l_ret_bag.detach())
        acc_sret += float(l_ret_single.detach())
        acc_fp += float(l_fp.detach())
        acc_form += float(l_form.detach())
        acc_dom += float(l_dom.detach())
        acc_tims += float(l_tims.detach())
        win_n += 1

        if step % args.log_every == 0:
            dt = time.time() - t_win
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[step {step:6d}/{args.total_steps}] lr={cur_lr:.2e} grl={grl_lam:.3f} | "
                f"loss={acc_loss/win_n:.4f} ret={acc_ret/win_n:.4f} sret={acc_sret/win_n:.4f} "
                f"fp={acc_fp/win_n:.4f} form={acc_form/win_n:.4f} dom={acc_dom/win_n:.3f} tims={acc_tims/win_n:.3f} | "
                f"{dt/win_n*1000:.1f}ms/st VRAM={vram:.2f}GB",
                flush=True,
            )
            acc_loss = acc_ret = acc_sret = acc_fp = acc_form = acc_dom = acc_tims = 0.0
            win_n = 0
            t_win = time.time()

        if step % args.eval_every == 0 or step == args.stop_step:
            ck_infer = {
                "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "cfg": cfg,
                "step": step,
                "stage": "full_refit" if args.refit_full else "holdout",
            }
            rec = {"step": step, "lr": round(cur_lr, 7), "grl_lam": round(grl_lam, 4)}
            if args.refit_full:
                atomic_save(ck_infer, out_dir / "final_model.pt")
            else:
                t_ev = time.time()
                val_res = validate_val1000(model, data, val_cands, device, args.tau, args.fp_score_weight)
                rec.update(val_res)
                rec["val_seconds"] = round(time.time() - t_ev, 1)
                ck_infer["val_metrics"] = val_res
                atomic_save(ck_infer, out_dir / "last_validation_model.pt")
                if val_res["mrr25_qgate"] > best_mrr:
                    best_mrr = val_res["mrr25_qgate"]
                    best_step = step
                    atomic_save(ck_infer, out_dir / "best_validation_model.pt")
                model.train()
                print(
                    f"  >>> [VAL1000 step={step}] MRR25_qgate={val_res['mrr25_qgate']:.5f} (top1={val_res['top1_qgate']:.4f}) | "
                    f"MRR25_unif={val_res['mrr25_unif']:.5f} (qgate_gain={val_res['qgate_gain']:+.5f}, q_std={val_res['q_logit_std']:.3f}) | "
                    f"BEST={best_mrr:.5f}@{best_step} ({rec['val_seconds']}s)",
                    flush=True,
                )
            history.append(rec)
            hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            atomic_save(
                {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best_mrr": best_mrr, "best_step": best_step},
                state_path,
            )

    print(f"[train_s19_h1p] Finished at step={args.stop_step}! best_mrr={best_mrr:.5f} @ step={best_step}", flush=True)


if __name__ == "__main__":
    main()
