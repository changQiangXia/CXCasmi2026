#!/usr/bin/env python3
"""Wave-7 Track C: Hard-Negative Listwise Fine-Tuning of `RawPeak-FLARE-v2` (`max_peaks_enc=120`).

Warm-starts from `models/rawpeak_flare_v2_large/rawpeak_flare_v2_large_fold{f}.pt` and fine-tunes on
strictly in-fold, zero-leak timsTOF molecules paired with their TOP-15 hardest same-formula Tanimoto
near-isomers from `unified_pool_structures_v1.parquet` (`< 0.85` tautomer-guarded).
Evaluates Epoch-0 sanity baseline + per-epoch RAW & EMA weights strictly on Fold-`f` of
`HardIso-timsTOF-500-v2` (`N=100`, `ce_strat k=8` Raw Mean, `source_id=0`).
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
from typing import Any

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
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from scripts.build_hardiso_timstof500 import _prepare_spec_pack_from_store
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_v2_arch import SOURCE_TO_ID_V6, RawPeakFLAREV2Net
from src.train_dreams_v5_tuned import _prepare_spec_arrays
from src.train_rawpeak_flare import _augment_peaks_batch
from src.wave5_debiased_fusion import compute_weighted_mrr
from src.wave6_runtime import _choose_mol_specs

RDLogger.DisableLog("rdApp.*")

W5_DIR = ROOT / "data" / "wave5_165m"
POOL_PATH = ROOT / "data" / "unified_pool_structures_v1.parquet"
HARDISO_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"


@torch.inference_mode()
def evaluate_hardiso_fold(
    model: RawPeakFLAREV2Net,
    cand_df: pd.DataFrame,
    spec_pack: dict[str, Any],
    gstore: dict[str, np.ndarray],
    row_si: np.ndarray,
    sel_idx: np.ndarray,
    mol_slices: list[tuple[int, int]],
    row_qi: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate single-fold FLARE-v2 model on Fold-`f` of `HardIso-timsTOF-500-v2` (`ce_strat k=8`, `source_id=0`)."""
    model.eval()
    pt_l, pp_l = [], []
    for i in range(0, len(sel_idx), 128):
        si = sel_idx[i : i + 128]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pt, pp, _ = model.encode_peaks(
                torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
                source_id=torch.zeros(len(si), dtype=torch.long, device=device),
            )
        pt_l.append(pt.float().cpu())
        pp_l.append(pp.cpu())
    P_TOK = torch.cat(pt_l, dim=0)
    P_PAD = torch.cat(pp_l, dim=0)
    P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

    n_u = len(gstore["node_ptr"]) - 1
    ct_l, cp_l = [], []
    for i in range(0, n_u, 512):
        idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
        gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ct, cpad, _ = model.encode_candidates(gb)
        ct_l.append(ct.float().cpu())
        cp_l.append(cpad.cpu())
    C_TOK = torch.cat(ct_l, dim=0)
    C_PAD = torch.cat(cp_l, dim=0)

    pr_l, psp_l, pc_l = [], [], []
    for r_i in range(len(cand_df)):
        s0, s1 = mol_slices[row_qi[r_i]]
        for sp_p in range(s0, s1):
            pr_l.append(r_i)
            psp_l.append(sp_p)
            pc_l.append(row_si[r_i])
    p_row = np.asarray(pr_l, dtype=np.int64)
    p_sp = np.asarray(psp_l, dtype=np.int64)
    p_c = np.asarray(pc_l, dtype=np.int64)

    sc_sum = np.zeros(len(cand_df), dtype=np.float64)
    sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
    for i in range(0, len(p_row), 512):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sc = model.score_pairs(
                P_TOK[p_sp[i : i + 512]].to(device),
                P_PAD[p_sp[i : i + 512]].to(device),
                P_HMZ[p_sp[i : i + 512]].to(device),
                C_TOK[p_c[i : i + 512]].to(device),
                C_PAD[p_c[i : i + 512]].to(device),
            )
        np.add.at(sc_sum, p_row[i : i + 512], sc.float().cpu().numpy().astype(np.float64))
        np.add.at(sc_cnt, p_row[i : i + 512], 1.0)
    scores = (sc_sum / np.maximum(sc_cnt, 1.0)).astype(np.float32)

    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    labels_arr = cand_df["label"].to_numpy(dtype=np.int64)
    hi_mask = (cand_df["max_peaks"] >= 150).to_numpy()
    neg_mask = (cand_df["polarity_stratum"] == "neg_only").to_numpy()

    mrr_all, rr_all = compute_weighted_mrr(mids_arr, labels_arr, scores.astype(np.float64))
    mrr_hi, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], scores[hi_mask].astype(np.float64))
    mrr_neg = 0.0
    if np.any(neg_mask):
        mrr_neg, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], scores[neg_mask].astype(np.float64))

    return {
        "mrr25": round(float(mrr_all), 5),
        "top1": round(float((rr_all == 1.0).mean()), 4),
        "high_peak_mrr25": round(float(mrr_hi), 5),
        "neg_only_mrr25": round(float(mrr_neg), 5),
    }, scores


def _mine_or_load_hard_train(
    fold: int,
    n_mols: int,
    k_neg: int,
    w5_meta: pd.DataFrame,
    w5_mol: pd.DataFrame,
    blocked_keys: set[str],
    neg_weight: float = 3.0,
    nbr_cap: int = 120,
    min_max_tan: float = 0.0,
) -> pd.DataFrame:
    cache_p = HARDISO_DIR / f"hard_train_fold{fold}_n{n_mols}_k{k_neg}_nw{neg_weight:.1f}_mt{min_max_tan:.2f}.parquet"
    if cache_p.is_file():
        df = pd.read_parquet(cache_p)
        assert len(set(df["scorer_key"].astype(str)) & blocked_keys) == 0, "Leakage in cached hard train!"
        assert not (df["fold_scaffold"] == fold).any(), "Fold leakage in cached hard train!"
        print(f"[HardTrain F{fold}] Loaded cached {len(df):,} mined mols from {cache_p}", flush=True)
        return df

    t0 = time.time()
    print(f"[HardTrain F{fold}] Mining up to {n_mols:,} in-fold timsTOF mols x {k_neg} same-formula hard negatives...", flush=True)
    # Build molecule-level polarity info strictly from internal timsTOF spectra
    tof_m = w5_meta[w5_meta["instrument_group"] == "timsTOF"]
    pol_grp = tof_m.groupby("scorer_key", sort=False)["ionization_mode"].agg(
        has_pos=lambda s: any("pos" in str(x).lower() for x in s),
        has_neg=lambda s: any("neg" in str(x).lower() for x in s),
    )
    eligible_keys = set(pol_grp.index.astype(str))

    tr_mols = w5_mol[
        (w5_mol["fold_scaffold"] != fold)
        & (~w5_mol["scorer_key"].astype(str).isin(blocked_keys))
        & (w5_mol["scorer_key"].astype(str).isin(eligible_keys))
        & (w5_mol["exact_mass"] >= 140.0)
        & (w5_mol["exact_mass"] <= 1000.0)
    ].copy()
    assert len(set(tr_mols["scorer_key"].astype(str)) & blocked_keys) == 0

    pool = pd.read_parquet(POOL_PATH).sort_values("mass").reset_index(drop=True)
    pool_masses = pool["mass"].to_numpy(dtype=np.float64)
    pool_keys = pool["metric_key"].astype(str).to_numpy()
    pool_smis = pool["smiles"].astype(str).to_numpy()
    pool_fms = pool["formula"].astype(str).to_numpy()

    fm_groups: dict[str, np.ndarray] = {}
    for fm, idxs in pool.groupby("formula", sort=False).groups.items():
        if len(idxs) >= 20:
            fm_groups[str(fm)] = np.asarray(list(idxs), dtype=np.int64)

    tr_mols = tr_mols[tr_mols["formula"].astype(str).isin(fm_groups)].reset_index(drop=True)
    has_neg_arr = tr_mols["scorer_key"].astype(str).map(pol_grp["has_neg"]).fillna(False).to_numpy(dtype=bool)
    weights = np.where(has_neg_arr, float(neg_weight), 1.0).astype(np.float64)
    weights /= weights.sum()

    rng = np.random.default_rng(202612050 + fold)
    take_n = len(tr_mols) if min_max_tan > 0.0 else min(len(tr_mols), int(n_mols * 1.45))
    cand_order = rng.choice(len(tr_mols), size=take_n, replace=False, p=weights)

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _fp(smi: str):
        f = fp_cache.get(smi)
        if f is not None:
            return f
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        f = mgen.GetFingerprint(m)
        fp_cache[smi] = f
        return f

    rows = []
    for row_pos in cand_order.tolist():
        if len(rows) >= n_mols:
            break
        r = tr_mols.iloc[row_pos]
        tkey = str(r["scorer_key"])
        tsmi = str(r["smiles"])
        tfm = str(r["formula"])
        tmass = float(r["exact_mass"])
        tfp = _fp(tsmi)
        if tfp is None:
            continue

        sf_pool = fm_groups[tfm]
        if len(sf_pool) > nbr_cap:
            nbrs = rng.choice(sf_pool, size=nbr_cap, replace=False).tolist()
        else:
            nbrs = sf_pool.tolist()

        fps, smis = [], []
        seen = {tkey, tsmi}
        for ci in nbrs:
            mk = pool_keys[ci]
            sm = pool_smis[ci]
            if mk in seen or sm in seen:
                continue
            fp = _fp(sm)
            if fp is None:
                continue
            seen.add(mk)
            seen.add(sm)
            fps.append(fp)
            smis.append(sm)

        picked: list[tuple[float, str]] = []
        if fps:
            tans = DataStructs.BulkTanimotoSimilarity(tfp, fps)
            for sm, tan in zip(smis, tans):
                if tan < 0.85:
                    picked.append((float(tan), sm))
            picked.sort(key=lambda x: x[0], reverse=True)
            picked = picked[:k_neg]

        # Fill remainder from ±5 ppm mass window if same-formula yielded < k_neg
        if len(picked) < k_neg:
            lo = int(np.searchsorted(pool_masses, tmass * (1.0 - 5e-6), side="left"))
            hi = int(np.searchsorted(pool_masses, tmass * (1.0 + 5e-6), side="right"))
            extras = [ci for ci in range(lo, hi) if pool_keys[ci] not in seen and pool_smis[ci] not in seen]
            if len(extras) > 40:
                extras = rng.choice(extras, size=40, replace=False).tolist()
            for ci in extras:
                sm = pool_smis[ci]
                fp = _fp(sm)
                if fp is None:
                    continue
                tan = float(DataStructs.TanimotoSimilarity(tfp, fp))
                if tan < 0.85:
                    seen.add(pool_keys[ci]); seen.add(sm)
                    picked.append((tan, sm))
                    if len(picked) >= k_neg:
                        break

        if len(picked) != k_neg:
            continue
        max_t = max(t for t, _ in picked)
        if min_max_tan > 0.0 and max_t < min_max_tan:
            continue

        rows.append(
            {
                "mol_idx": int(r["mol_idx"]),
                "scorer_key": tkey,
                "fold_scaffold": int(r["fold_scaffold"]),
                "smiles": tsmi,
                "decoy_smiles_json": json.dumps([sm for _, sm in picked]),
                "med_decoy_tan": float(np.median([t for t, _ in picked])),
                "max_decoy_tan": float(max_t),
            }
        )
        if len(rows) % 2000 == 0:
            print(f"    Mined {len(rows):,}/{n_mols:,} hard-neg molecules ({time.time()-t0:.1f}s)...", flush=True)

    df = pd.DataFrame(rows)
    assert len(df) >= min(n_mols, 8000), f"Too few mined training mols: {len(df)}"
    df.to_parquet(cache_p, index=False)
    print(
        f"[HardTrain F{fold}] Mined {len(df):,} mols in {time.time()-t0:.1f}s "
        f"(med_tan={df['med_decoy_tan'].mean():.3f}, max_tan={df['max_decoy_tan'].mean():.3f}) -> {cache_p}",
        flush=True,
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-peaks-enc", type=int, default=120)
    parser.add_argument("--n-mols", type=int, default=12000)
    parser.add_argument("--k-neg", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=4.0e-5)
    parser.add_argument("--batch-mols", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--neg-weight", type=float, default=3.0)
    parser.add_argument("--l2sp-lambda", type=float, default=1.0e-3)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--freeze-encoders", action="store_true")
    parser.add_argument("--nbr-cap", type=int, default=120)
    parser.add_argument("--min-max-tan", type=float, default=0.0)
    parser.add_argument("--tag", type=str, default="v2")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()
    if not args.out_dir:
        args.out_dir = str(ROOT / "models" / f"rawpeak_flare_v2_hardiso{args.max_peaks_enc}_{args.tag}")

    t0 = time.time()
    f = int(args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load metadata + strict zero-leak exclusion keys
    w5_meta = pd.read_parquet(W5_DIR / "meta.parquet")
    w5_mol = pd.read_parquet(W5_DIR / "mol_table.parquet")
    w5_peaks_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    w5_peaks_int = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    w5_hmz = np.load(W5_DIR / "high_mz_summary.npy")
    w5_spec = _prepare_spec_arrays(w5_meta)

    msg_keys = set(pd.read_parquet(ROOT / "splits" / "massspecgym_metric_keys.parquet")["metric_key"].astype(str))
    cb_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet")["true_key"].astype(str))
    np_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500.parquet")["true_key"].astype(str))
    tof2k_keys = set(pd.read_parquet(ROOT / "experiments" / "clean-eval-v3" / "cohort_timstof2000.parquet")["true_key"].astype(str))
    hard_cand_all = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500.parquet")
    hard_keys = set(hard_cand_all["true_key"].astype(str))
    blocked_keys = msg_keys | cb_keys | np_keys | tof2k_keys | hard_keys

    # 2. Mine / load hard-negative training cohort
    train_df = _mine_or_load_hard_train(
        f,
        args.n_mols,
        args.k_neg,
        w5_meta,
        w5_mol,
        blocked_keys,
        neg_weight=args.neg_weight,
        nbr_cap=args.nbr_cap,
        min_max_tan=args.min_max_tan,
    )

    # Index internal timsTOF spectra strictly for sampled training keys
    tr_keys_set = set(train_df["scorer_key"].astype(str))
    tof_sub = w5_meta[(w5_meta["instrument_group"] == "timsTOF") & (w5_meta["scorer_key"].astype(str).isin(tr_keys_set))]
    key_to_specs: dict[str, np.ndarray] = {
        str(k): g["spec_idx"].to_numpy(dtype=np.int64)
        for k, g in tof_sub.groupby("scorer_key", sort=False)
    }

    # Pre-build packed graph store for ALL unique SMILES in train_df (1 + k_neg per mol)
    decoy_lists = [json.loads(s) for s in train_df["decoy_smiles_json"].tolist()]
    true_smis = train_df["smiles"].astype(str).tolist()
    u_tr_smis = list(dict.fromkeys(true_smis + [sm for d in decoy_lists for sm in d]))
    smi2idx = {s: i for i, s in enumerate(u_tr_smis)}
    cand_gi_mat = np.zeros((len(train_df), 1 + args.k_neg), dtype=np.int64)
    for ri, (ts, ds) in enumerate(zip(true_smis, decoy_lists)):
        cand_gi_mat[ri, 0] = smi2idx[ts]
        for j, dsm in enumerate(ds):
            cand_gi_mat[ri, 1 + j] = smi2idx[dsm]
    tr_gstore = build_packed_graph_store(u_tr_smis, num_workers=8, chunk_size=512)
    print(f"[HardTrain F{f}] Graph store built: {len(u_tr_smis):,} unique SMILES in {time.time()-t0:.1f}s", flush=True)

    # 3. Prepare Fold-`f` validation slice of HardIso-timsTOF-500-v2 (N=100 mols)
    val_cand = hard_cand_all[hard_cand_all["fold"] == f].reset_index(drop=True)
    hard_spec_all = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500_spec_idx.parquet")
    val_mids_set = set(val_cand["molecule_id"].astype(str))
    val_spec_df = hard_spec_all[hard_spec_all["molecule_id"].astype(str).isin(val_mids_set)].reset_index(drop=True)
    val_pack, _ = _prepare_spec_pack_from_store(val_spec_df, w5_meta)
    u_val_smis = val_cand["smiles"].astype(str).unique().tolist()
    vsmi2i = {s: i for i, s in enumerate(u_val_smis)}
    val_row_si = val_cand["smiles"].astype(str).map(vsmi2i).to_numpy(dtype=np.int64)
    val_gstore = build_packed_graph_store(u_val_smis, num_workers=4, chunk_size=512)
    val_mids = val_cand["molecule_id"].astype(str).unique().tolist()
    vmid2qi = {m: i for i, m in enumerate(val_mids)}
    val_row_qi = val_cand["molecule_id"].astype(str).map(vmid2qi).to_numpy(dtype=np.int64)
    val_sel, val_slices = [], []
    for m in val_mids:
        st = len(val_sel)
        ch = _choose_mol_specs(val_pack["mid_to_specs"][m], val_pack, 8)
        val_sel.extend(ch.tolist())
        val_slices.append((st, len(val_sel)))
    val_sel_idx = np.asarray(val_sel, dtype=np.int64)

    # 4. Warm-start model from FLARE-v2-Large fold checkpoint
    ckpt_in = ROOT / "models" / "rawpeak_flare_v2_large" / f"rawpeak_flare_v2_large_fold{f}.pt"
    ck = torch.load(ckpt_in, map_location="cpu", weights_only=False)
    model = RawPeakFLAREV2Net(
        d_model=int(ck.get("d_model", 256)),
        n_heads=8,
        peak_layers=3,
        cross_layers=3,
        gine_layers=5,
        max_peaks_enc=args.max_peaks_enc,
        dropout=0.12,
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    if args.freeze_encoders:
        train_prefixes = ("cross_blocks.", "high_mz_proj.", "score_head.")
        n_tr_p = 0
        for name, p in model.named_parameters():
            keep = name.startswith(train_prefixes)
            p.requires_grad_(keep)
            if keep:
                n_tr_p += p.numel()
        print(f"[HardTrain F{f}] Froze encoders! Trainable cross+head params: {n_tr_p:,}", flush=True)
    init_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    n_param_tensors = max(len(init_params), 1)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ep0_rep, _ = evaluate_hardiso_fold(
        model, val_cand, val_pack, val_gstore, val_row_si, val_sel_idx, val_slices, val_row_qi, device
    )
    print(f"[HardTrain F{f}] Ep 0 BASELINE (max_peaks={args.max_peaks_enc}): {ep0_rep}", flush=True)

    # 5. Optimizer & cosine LR schedule over optimizer steps
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-2)
    micro_per_ep = len(train_df) // args.batch_mols
    opt_steps_per_ep = math.ceil(micro_per_ep / args.grad_accum)
    total_opt_steps = opt_steps_per_ep * args.epochs
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    def _lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_opt_steps - warmup_steps, 1))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)
    rng = np.random.default_rng(202612059 + f)
    ema_decay = float(args.ema_decay)
    tr_keys_arr = train_df["scorer_key"].astype(str).to_numpy()

    best_mrr = ep0_rep["mrr25"]
    best_tag = "ep0_baseline"
    best_rec = ep0_rep
    best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "tag": "baseline", "metrics": ep0_rep}]

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(train_df))
        optimizer.zero_grad(set_to_none=True)
        loss_sum = list_sum = marg_sum = 0.0
        n_micro = 0

        for m_step in range(micro_per_ep):
            bm_idx = perm[m_step * args.batch_mols : (m_step + 1) * args.batch_mols]
            B = len(bm_idx)
            pmz_b = np.zeros((B, 150), dtype=np.float32)
            pit_b = np.zeros((B, 150), dtype=np.float32)
            hmz_b = np.zeros((B, 16), dtype=np.float32)
            prec_b = np.zeros(B, dtype=np.float32)
            ce_b = np.zeros(B, dtype=np.float32)
            cev_b = np.zeros(B, dtype=np.float32)
            pol_b = np.zeros(B, dtype=np.int64)
            ad_b = np.zeros(B, dtype=np.int64)
            inst_b = np.zeros(B, dtype=np.int64)
            src_b = np.zeros(B, dtype=np.int64)  # internal_timstof = 0

            for bi, ri in enumerate(bm_idx.tolist()):
                s_arr = key_to_specs[tr_keys_arr[ri]]
                if len(s_arr) > 1:
                    sp_pols = w5_spec["pol"][s_arr]
                    sw = np.where(sp_pols == 1, float(args.neg_weight), 1.0)
                    sw /= sw.sum()
                    si = int(rng.choice(s_arr, p=sw))
                else:
                    si = int(s_arr[0])
                pmz_b[bi] = w5_peaks_mz[si]
                pit_b[bi] = w5_peaks_int[si]
                hmz_b[bi] = w5_hmz[si]
                prec_b[bi] = w5_spec["prec"][si]
                ce_b[bi] = w5_spec["ce_ev"][si]
                cev_b[bi] = w5_spec["ce_valid"][si]
                pol_b[bi] = w5_spec["pol"][si]
                ad_b[bi] = w5_spec["ad"][si]
                inst_b[bi] = w5_spec["inst"][si]

            dom_drop = rng.random(B) < 0.10
            src_b[dom_drop] = SOURCE_TO_ID_V6["unknown"]
            pmz_b, pit_b, prec_b, ce_b, cev_b = _augment_peaks_batch(pmz_b, pit_b, prec_b, ce_b, cev_b, rng)

            cmat = cand_gi_mat[bm_idx]  # [B, 1 + K]
            K = cmat.shape[1]
            uniq_c, inv_idx = np.unique(cmat.reshape(-1), return_inverse=True)
            inv_mat = torch.as_tensor(inv_idx.reshape(B, K), dtype=torch.long, device=device)
            gb = collate_packed_graphs(tr_gstore, uniq_c, device, include_substructs=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                with torch.set_grad_enabled(not args.freeze_encoders):
                    ptok, ppad, _ = model.encode_peaks(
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
                    ctok_u, cpad_u, _ = model.encode_candidates(gb)
                ptok_e = ptok.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, ptok.size(1), ptok.size(2))
                ppad_e = ppad.unsqueeze(1).expand(B, K, -1).reshape(B * K, ppad.size(1))
                hmz_e = torch.as_tensor(hmz_b, device=device).unsqueeze(1).expand(B, K, -1).reshape(B * K, 16)
                logits = model.score_pairs(ptok_e, ppad_e, hmz_e, ctok_u[inv_mat.reshape(-1)], cpad_u[inv_mat.reshape(-1)]).float().view(B, K)

            l_list = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long, device=device), label_smoothing=0.02)
            top3_hard = logits[:, 1:].topk(min(3, K - 1), dim=1).values.mean(dim=1)
            l_marg = F.softplus(0.75 - (logits[:, 0] - top3_hard)).mean()
            l_sp = sum(((p - init_params[n]) ** 2).mean() for n, p in model.named_parameters() if p.requires_grad) / float(n_param_tensors)
            loss = l_list + 0.30 * l_marg + float(args.l2sp_lambda) * l_sp
            (loss / float(args.grad_accum)).backward()

            loss_sum += float(loss.item())
            list_sum += float(l_list.item())
            marg_sum += float(l_marg.item())
            n_micro += 1

            is_step = ((m_step + 1) % args.grad_accum == 0) or ((m_step + 1) == micro_per_ep)
            if is_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    for p_e, p_c in zip(ema_model.parameters(), model.parameters()):
                        p_e.data.mul_(ema_decay).add_(p_c.data, alpha=1.0 - ema_decay)

            if (m_step + 1) % 300 == 0 or (m_step + 1) == micro_per_ep:
                print(
                    f"  [HardTrain F{f} Ep {ep}/{args.epochs} step {m_step+1}/{micro_per_ep}] "
                    f"loss={loss_sum/n_micro:.4f} (list={list_sum/n_micro:.4f}, marg={marg_sum/n_micro:.4f}) "
                    f"({time.time()-t_ep:.0f}s)",
                    flush=True,
                )

        raw_rep, _ = evaluate_hardiso_fold(
            model, val_cand, val_pack, val_gstore, val_row_si, val_sel_idx, val_slices, val_row_qi, device
        )
        ema_rep, _ = evaluate_hardiso_fold(
            ema_model, val_cand, val_pack, val_gstore, val_row_si, val_sel_idx, val_slices, val_row_qi, device
        )
        print(f"  >>> [HardTrain F{f} Ep {ep} VAL] RAW={raw_rep} | EMA={ema_rep}", flush=True)
        history.append({"epoch": ep, "raw": raw_rep, "ema": ema_rep, "epoch_s": round(time.time() - t_ep, 1)})

        for tag, rep, net in [(f"ep{ep}_raw", raw_rep, model), (f"ep{ep}_ema", ema_rep, ema_model)]:
            if rep["mrr25"] > best_mrr:
                best_mrr = rep["mrr25"]
                best_tag = tag
                best_rec = rep
                best_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / f"rawpeak_flare_v2_hardiso{args.max_peaks_enc}_fold{f}.pt"
    torch.save(
        {
            "fold": f,
            "d_model": int(ck.get("d_model", 256)),
            "max_peaks_enc": int(args.max_peaks_enc),
            "best_tag": best_tag,
            "val_hardiso_metrics": best_rec,
            "state_dict": best_sd,
        },
        ckpt_out,
    )
    summary = {
        "fold": f,
        "tag": args.tag,
        "max_peaks_enc": int(args.max_peaks_enc),
        "n_train_mols": int(len(train_df)),
        "k_neg": int(args.k_neg),
        "neg_weight": float(args.neg_weight),
        "l2sp_lambda": float(args.l2sp_lambda),
        "ema_decay": float(args.ema_decay),
        "ep0_baseline": ep0_rep,
        "best_tag": best_tag,
        "best_val_hardiso": best_rec,
        "delta_mrr25": round(float(best_rec["mrr25"] - ep0_rep["mrr25"]), 5),
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    met_p = HARDISO_DIR / f"finetune_fold{f}_{args.tag}_metrics.json"
    met_p.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[HardTrain F{f}] COMPLETE in {(time.time()-t0)/60:.1f} min -> {ckpt_out}\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
