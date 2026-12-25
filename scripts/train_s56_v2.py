#!/usr/bin/env python3
"""Train S56-v2 (`S56PhysDualXAttnV2`): Pure Same-Formula Isomer + Dense 8-Channel Fragment Intensity
+ Predicted-vs-Observed Intensity Residual Bidirectional Cross-Encoder.

Fixes ALL root causes diagnosed in S56-v1 Fold-0 forensics:
  1. 100% Pure Exact-Same-Formula Isomer Slates (ZERO different-formula/mass decoys; masked padding
     when group size < K; Tanimoto-hardest exact-same-formula isomers prioritized in large groups!).
  2. ZERO precursor-mass shortcut (removed `exp_prec_err` completely!).
  3. 100x denser cleavage physics supervision via Pre-Cross-Attention 8-Channel Fragment Intensity Head
     (`0.35*(1-cos_f75) + 0.25*(1-cos_f0) + 0.25*(1-ent_f) + 0.15*(1-cos_full_ss75)`) + forward
     same-formula isomer contrastive auxiliary loss (`w=0.30`).
  4. Cleaved-bond endpoint pooling (`ret_bnd_mean`, `lost_bnd_mean`, `n_broken`) + global-max-normalized
     predicted-vs-observed intensity residuals fed into 3 Bidirectional Cross-Attention layers!

100% Zero-NIST (official Zenodo 10997887 DreaMS SSL L=61 + precomputed s20/s36 exact cleavage graphs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from scripts.train_s38_specbienc import build_hard_pools
from scripts.train_s56_dreams_fragcross import (
    EXPECTED_SSL_SHA256,
    NA_S19_AIDS,
    NEG_S19_AIDS,
    P0_DIR,
    S19_CACHE,
    S38_CACHE,
    SSL_CKPT_PATH,
    GraphFragStore,
    ModelEMA,
    _parse_v14_rec,
    collate_parsed_recs,
    make_csr,
    run_frozen_dreams_l61,
    seed_all,
    sha256_file,
)
from src.s19_h1p_model import extract_raw_peaks_and_meta_s19
from src.s39_dreams_backbone import load_dreams_ssl_backbone
from src.s55_dreams_ft_model import (
    build_dreams_input_l61_gpu,
    encode_dreams_l61_numpy,
    extract_s55_meta15,
)
from src.s56_v2_model import S56PhysDualXAttnV2


class P0ZeroLeakEvaluatorV2:
    """Fast live evaluator on Fold-0 P0 Top-25 slates (e180, class2, neg_unl, mw300_450_dual, rho vs V14/V12)."""

    def __init__(self, bb, dev: torch.device, max_mols: int = 600):
        t0 = time.time()
        sc = pd.read_parquet(P0_DIR / "p0_all8_scores.parquet")
        mols = pd.read_parquet(P0_DIR / "p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
        with open(P0_DIR / "p0_query_spectra.pkl", "rb") as f:
            qspec = pickle.load(f)

        present_mids = sc.groupby("molecule_id")["label"].max()
        hit_mids = set(present_mids[present_mids == 1].index.astype(str))
        sel_mids = []
        for mid in sorted(hit_mids):
            r = mols.loc[mid]
            if bool(r["e180_only"]) or (str(r["polarity"]) == "neg_only" and float(r["lib_max"]) < 0.80):
                sel_mids.append(mid)
        for mid in sorted(hit_mids):
            if len(sel_mids) >= max_mols:
                break
            if mid not in sel_mids and str(mols.loc[mid, "true_class"]) == "class2":
                sel_mids.append(mid)
        sel_mids = sorted(set(sel_mids))

        sub = sc[sc["molecule_id"].isin(sel_mids)]
        uniq_smis = sorted(sub["smiles"].astype(str).unique().tolist())
        self.rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for s, r in ex.map(_parse_v14_rec, uniq_smis, chunksize=64):
                self.rec_cache[s] = r

        self.items = []
        all_dr, item_slices = [], []
        for mid in sel_mids:
            g = sub[sub["molecule_id"] == mid].sort_values("base_rank")
            slist = qspec.get(mid, [])
            if not slist:
                continue
            neg_sp = [sp for sp in slist if (int(sp["mode"]) < 0 or str(sp["adduct"]).endswith("-"))]
            pos_sp = [sp for sp in slist if not (int(sp["mode"]) < 0 or str(sp["adduct"]).endswith("-"))]
            chosen = []
            if pos_sp and neg_sp:
                chosen.extend(pos_sp[:2])
                chosen.extend(neg_sp[:2])
            else:
                chosen.extend(slist[:4])

            sp_dr, sp_mt15, sp_aid, sp_prec = [], [], [], []
            for sp in chosen:
                _, _, n_o, mt18, aid = extract_raw_peaks_and_meta_s19(
                    sp["mz"], sp["it"], float(sp["prec"]), str(sp["adduct"]),
                    ("positive" if int(sp["mode"]) == 1 else "negative"), sp.get("ce"), None, max_peaks=96,
                )
                if n_o < 2:
                    continue
                dr = encode_dreams_l61_numpy(sp["mz"], sp["it"], float(sp["prec"]))
                sp_dr.append(dr)
                mt_t = extract_s55_meta15(torch.from_numpy(mt18).unsqueeze(0)).squeeze(0).numpy()
                sp_mt15.append(mt_t)
                sp_aid.append(int(aid))
                sp_prec.append(float(sp["prec"]))
            if not sp_dr:
                continue
            st = len(all_dr)
            all_dr.extend(sp_dr)
            item_slices.append((st, len(all_dr)))
            r_m = mols.loc[mid]
            self.items.append(dict(
                mid=mid,
                smis=g["smiles"].astype(str).tolist(),
                lbls=g["label"].values.astype(np.int64),
                v14=g["v14_bl75"].values.astype(np.float64),
                v12=g["v12_bl75"].values.astype(np.float64),
                e180=bool(r_m["e180_only"]),
                cls=str(r_m["true_class"]),
                pol=str(r_m["polarity"]),
                lm=float(r_m["lib_max"]),
                mw=float(r_m["truth_mass"]),
                dr=np.stack(sp_dr, axis=0),
                mt15=np.stack(sp_mt15, axis=0),
                aid=np.asarray(sp_aid, dtype=np.int64),
                prec=np.asarray(sp_prec, dtype=np.float32),
            ))

        dr_all_t = torch.from_numpy(np.stack(all_dr, axis=0)).to(dev)
        embs_chunks = []
        for s in range(0, len(dr_all_t), 128):
            embs_chunks.append(run_frozen_dreams_l61(bb, dr_all_t[s : s + 128]).half().cpu())
        embs_all = torch.cat(embs_chunks, dim=0)
        for it, (s0, s1) in zip(self.items, item_slices):
            it["dreams_embs_fp16"] = embs_all[s0:s1]
        print(f"[P0-EvalV2] Cached {len(self.items)} zero-leak P0 mols ({len(uniq_smis):,} SMILES) in {time.time()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def evaluate(self, model: S56PhysDualXAttnV2, dev: torch.device) -> dict:
        model.eval()
        mrr_by = {"all": [], "e180": [], "class2": [], "neg_unl": [], "mw300_450_dual": [], "fwd_all": []}
        sp_v14, sp_v12 = [], []
        na_ids_t = torch.tensor(list(NA_S19_AIDS), device=dev, dtype=torch.long)

        for it in self.items:
            smis = it["smis"]
            K = len(smis)
            recs = [self.rec_cache.get(s) for s in smis]
            cb, vc = collate_parsed_recs(recs, dev)
            if vc.sum() < 2:
                continue
            M = len(it["aid"])
            dr_e = it["dreams_embs_fp16"].to(dev, dtype=torch.float32)
            dr_raw = torch.from_numpy(it["dr"]).to(dev)
            pk_mz = dr_raw[:, 1:, 0]
            pk_it = dr_raw[:, 1:, 1]
            pk_val = pk_mz > 0.0
            pr_t = torch.from_numpy(it["prec"]).to(dev)
            mt_t = torch.from_numpy(it["mt15"]).to(dev)
            ai_t = torch.from_numpy(it["aid"]).to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mol_g, hf = model.encode_candidates(**cb)
                hp_s, hprec_s, scond_s = model.encode_query_peaks(dr_e, pk_mz, pk_it, pk_val, pr_t, mt_t, ai_t)

                hp_p = hp_s.unsqueeze(0).expand(K, M, -1, -1).reshape(K * M, 60, -1)
                hpr_p = hprec_s.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1)
                sc_p = scond_s.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1)
                pmz_p = pk_mz.unsqueeze(0).expand(K, M, -1).reshape(K * M, 60)
                pit_p = pk_it.unsqueeze(0).expand(K, M, -1).reshape(K * M, 60)
                pval_p = pk_val.unsqueeze(0).expand(K, M, -1).reshape(K * M, 60)
                pr_p = pr_t.unsqueeze(0).expand(K, M).reshape(K * M)
                is_neg_s = (mt_t[:, 7] > 0.5)
                is_na_s = torch.isin(ai_t, na_ids_t)
                ineg_p = is_neg_s.unsqueeze(0).expand(K, M).reshape(K * M)
                ina_p = is_na_s.unsqueeze(0).expand(K, M).reshape(K * M)

                mg_p = mol_g.unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                hf_p = hf.unsqueeze(1).expand(K, M, -1, -1).reshape(K * M, hf.shape[1], -1)
                fmz_p = cb["frag_mz"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                fdep_p = cb["frag_dep"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                fcst_p = cb["frag_cost"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                fval_p = cb["frag_val"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                mm_p = cb["mol_mass"].unsqueeze(1).expand(K, M).reshape(K * M)

                pe, gp, _, _, _ = model.score_pairs(
                    hp_p, hpr_p, sc_p, pmz_p, pit_p, pval_p, pr_p, ineg_p, ina_p,
                    mg_p, hf_p, fmz_p, fdep_p, fcst_p, fval_p, mm_p,
                )
                has_pos = (mt_t[:, 6] > 0.5).any().float().expand(K)
                has_neg = is_neg_s.any().float().expand(K)
                log_f = torch.log1p(cb["frag_val"].float().sum(dim=1).clamp_min(1.0))
                scores = model.aggregate_multi_spec_and_score(
                    pe.view(K, M, -1), sc_p.view(K, M, -1), gp.view(K, M, 19),
                    torch.ones((K, M), device=dev, dtype=torch.bool),
                    cb["mol_mass"], has_pos, has_neg, log_f,
                ).float().cpu().numpy()
                fwd_scores = gp.view(K, M, 19)[:, :, 1].mean(dim=1).float().cpu().numpy()

            scores = np.where(vc, scores, -1e9)
            fwd_scores = np.where(vc, fwd_scores, -1e9)
            o = np.argsort(-scores, kind="stable")
            hits = np.flatnonzero(it["lbls"][o] == 1)
            rr = 1.0 / (int(hits[0]) + 1) if len(hits) else 0.0
            o_f = np.argsort(-fwd_scores, kind="stable")
            hits_f = np.flatnonzero(it["lbls"][o_f] == 1)
            rr_f = 1.0 / (int(hits_f[0]) + 1) if len(hits_f) else 0.0

            mrr_by["all"].append(rr)
            mrr_by["fwd_all"].append(rr_f)
            if it["e180"]:
                mrr_by["e180"].append(rr)
            if it["cls"] == "class2":
                mrr_by["class2"].append(rr)
            if it["pol"] == "neg_only" and it["lm"] < 0.80:
                mrr_by["neg_unl"].append(rr)
            if it["pol"] == "dual" and 300.0 <= it["mw"] <= 450.0:
                mrr_by["mw300_450_dual"].append(rr)

            v_ok = vc & np.isfinite(it["v14"])
            if v_ok.sum() >= 5:
                r14 = spearmanr(scores[v_ok], it["v14"][v_ok]).statistic
                if math.isfinite(r14):
                    sp_v14.append(float(r14))
            v12_ok = vc & np.isfinite(it["v12"])
            if v12_ok.sum() >= 5:
                r12 = spearmanr(scores[v12_ok], it["v12"][v12_ok]).statistic
                if math.isfinite(r12):
                    sp_v12.append(float(r12))

        model.train()
        out = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in mrr_by.items()}
        out["med_rho_v14"] = round(float(np.median(sp_v14)), 4) if sp_v14 else 0.0
        out["med_rho_v12"] = round(float(np.median(sp_v12)), 4) if sp_v12 else 0.0
        out["n_eval"] = len(self.items)
        return out


def build_pure_formula_isomer_index(
    mol_df: pd.DataFrame,
    trn_ids: np.ndarray,
    hard_pools: np.ndarray,
    g2loc: np.ndarray,
):
    """Build exact-same-formula isomer lookup + Tanimoto-hardest same-formula neighbor lists."""
    t0 = time.time()
    forms = mol_df["formula"].astype(str).values
    by_form: dict[str, list[int]] = defaultdict(list)
    for m in trn_ids:
        by_form[forms[int(m)]].append(int(m))

    form_arrs: dict[str, np.ndarray] = {}
    mol_form_group: list[np.ndarray | None] = [None] * len(mol_df)
    mol_hard_iso: list[np.ndarray | None] = [None] * len(mol_df)
    iso_trn_list: list[int] = []

    for f, mids in by_form.items():
        if len(mids) >= 2:
            arr = np.asarray(mids, dtype=np.int32)
            form_arrs[f] = arr
            for m in mids:
                mol_form_group[m] = arr
                iso_trn_list.append(m)

    # Pre-filter Tanimoto-hardest neighbors to STRICT exact-same-formula isomers for large groups (> 12)
    n_hard_hits = 0
    for m in iso_trn_list:
        arr = mol_form_group[m]
        if arr is not None and len(arr) > 12:
            loc = int(g2loc[m])
            if loc >= 0:
                cands = hard_pools[loc]
                f_m = forms[m]
                same_f = cands[(forms[cands] == f_m) & (cands != m)]
                if len(same_f) > 0:
                    mol_hard_iso[m] = same_f.astype(np.int32)
                    n_hard_hits += 1

    iso_trn_ids = np.asarray(iso_trn_list, dtype=np.int32)
    print(
        f"[PureIsoIndex] Built in {time.time()-t0:.1f}s | pure_iso_mols={len(iso_trn_ids):,}/{len(trn_ids):,} "
        f"| groups>=2={len(form_arrs):,} | hard_tanimoto_iso_mols={n_hard_hits:,}",
        flush=True,
    )
    return iso_trn_ids, mol_form_group, mol_hard_iso


def save_ckpt_fp16(path: Path, model: S56PhysDualXAttnV2, step: int, metrics: dict) -> None:
    sd = {k: (v.half().cpu() if v.is_floating_point() else v.cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save({"cfg": model.cfg, "state_dict": sd, "step": step, "metrics": metrics}, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0, help="0 = Fold-0 holdout, -1 = full refit")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-mols", type=int, default=10)
    ap.add_argument("--slate-k", type=int, default=12)
    ap.add_argument("--max-specs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--w-gen", type=float, default=1.2)
    ap.add_argument("--w-fwd-iso", type=float, default=0.30)
    ap.add_argument("--w-margin", type=float, default=0.30)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 40
        args.val_every = 40

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("[1/4] Loading verified zero-NIST frozen DreaMS SSL backbone (L=61)...", flush=True)
    assert sha256_file(SSL_CKPT_PATH) == EXPECTED_SSL_SHA256
    bb, _ = load_dreams_ssl_backbone(SSL_CKPT_PATH, device=dev)
    bb.eval()
    for p in bb.parameters():
        p.requires_grad = False

    print("[2/4] Loading s19 spectra into RAM + s20/s36 Depth-3 cleavage memmaps + Pure Formula Isomer Index...", flush=True)
    mol_df = pd.read_parquet(S38_CACHE / "molecules.parquet")
    n_mol = len(mol_df)
    store = GraphFragStore()

    idx19 = np.load(S19_CACHE / "spec_idx.npz")
    n_spec = len(idx19["mol_idx"])
    mol_of = idx19["mol_idx"].astype(np.int32)
    len_ram = idx19["lengths"].astype(np.int16)
    aid_ram = idx19["adduct_id"].astype(np.int16)
    is_tims_s = idx19["is_tims"].astype(bool)
    is_neg_s = np.isin(aid_ram, list(NEG_S19_AIDS))

    mz_ram = np.array(np.memmap(S19_CACHE / "peaks_mz.bin", mode="r", dtype="<f8", shape=(n_spec, 96)), copy=True)
    it_ram = np.array(np.memmap(S19_CACHE / "peaks_it.bin", mode="r", dtype="<f4", shape=(n_spec, 96)), copy=True)
    pr_ram = np.array(np.memmap(S19_CACHE / "prec_mz.bin", mode="r", dtype="<f8", shape=(n_spec,)), copy=True)
    mt_ram = np.array(np.memmap(S19_CACHE / "meta.bin", mode="r", dtype="<f4", shape=(n_spec, 18)), copy=True)

    all_r, all_st, all_cnt = make_csr(mol_of, np.ones(n_spec, dtype=bool), n_mol)
    neg_r, neg_st, neg_cnt = make_csr(mol_of, is_neg_s, n_mol)
    pos_r, pos_st, pos_cnt = make_csr(mol_of, ~is_neg_s, n_mol)
    tims_r, tims_st, tims_cnt = make_csr(mol_of, is_tims_s, n_mol)

    fold_arr = mol_df["fold_identity"].values
    is_np = mol_df["is_np"].values.astype(bool)
    trn_mask = (all_cnt > 0) if args.fold < 0 else ((fold_arr != args.fold) & (all_cnt > 0))
    trn_ids = np.flatnonzero(trn_mask).astype(np.int32)
    g2loc = np.full(n_mol, -1, dtype=np.int32)
    g2loc[trn_ids] = np.arange(len(trn_ids), dtype=np.int32)

    pool_tag = f"hard_pools_f{args.fold}_tims0_p128.npy"
    hard_pools = build_hard_pools(mol_df, trn_ids, pool_size=128, cache_path=S38_CACHE / pool_tag)
    iso_trn_ids, mol_form_group, mol_hard_iso = build_pure_formula_isomer_index(mol_df, trn_ids, hard_pools, g2loc)

    # Sampling probabilities:
    # - p_iso: pure same-formula isomer queries (80% of batch) weighted by NP x timsTOF x neg x sqrt(group_size)
    g_sizes = np.array([len(mol_form_group[m]) for m in iso_trn_ids], dtype=np.float64)
    w_iso = (
        np.where(is_np[iso_trn_ids], 4.0, 1.0)
        * np.where(tims_cnt[iso_trn_ids] > 0, 2.5, 1.0)
        * np.where(neg_cnt[iso_trn_ids] > 0, 1.5, 1.0)
        * np.minimum(3.5, np.sqrt(g_sizes))
    )
    p_iso = w_iso / w_iso.sum()

    # - p_all: ALL training molecules (20% of batch -> ensures rare singleton high-MW timsTOF NPs teach fr_int_head!)
    w_all = (
        np.where(is_np[trn_ids], 4.0, 1.0)
        * np.where(tims_cnt[trn_ids] > 0, 2.5, 1.0)
        * np.where(neg_cnt[trn_ids] > 0, 1.5, 1.0)
    )
    p_all = w_all / w_all.sum()

    p0_eval = P0ZeroLeakEvaluatorV2(bb, dev, max_mols=120 if args.smoke else 600) if args.fold == 0 else None

    model = S56PhysDualXAttnV2({"d_model": 320, "gnn_layers": 7, "cross_layers": 3, "n_heads": 8, "dropout": 0.10}).to(dev)
    ema = ModelEMA(model, decay=args.ema_decay)
    print(f"[3/4] Built S56-v2 (`S56PhysDualXAttnV2`): params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.015, fused=True)
    warmup = max(20, int(0.06 * args.steps))

    def lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(args.seed + 37)
    na_ids_t = torch.tensor(list(NA_S19_AIDS), device=dev, dtype=torch.long)

    B = args.batch_mols
    B_iso = max(1, int(round(B * 0.8)))
    B_any = B - B_iso
    K = args.slate_k
    M = args.max_specs

    best_comp = -1.0
    history = []
    acc = defaultdict(float)
    n_log = 0
    t_tr = time.time()

    print(f"[4/4] Training S56-v2 ({args.steps} steps, B={B} [iso={B_iso}, any={B_any}], K={K}, M={M})...", flush=True)
    model.train()
    for step in range(1, args.steps + 1):
        q_iso = rng.choice(iso_trn_ids, size=B_iso, replace=False, p=p_iso)
        if B_any > 0:
            q_any = rng.choice(trn_ids, size=B_any, replace=False, p=p_all)
            q_mols = np.concatenate([q_iso, q_any])
        else:
            q_mols = q_iso

        # Build STRICT exact-same-formula slates with cand_valid mask (ZERO mass/formula shortcuts!)
        slates = np.empty((B, K), dtype=np.int32)
        cand_valid_np = np.zeros((B, K), dtype=bool)
        slates[:, 0] = q_mols
        cand_valid_np[:, 0] = True

        for bi, m in enumerate(q_mols):
            m_int = int(m)
            grp = mol_form_group[m_int]
            if grp is None or len(grp) < 2:
                # Singleton formula: contributes dense fragment intensity loss only, no ranking negatives!
                slates[bi, 1:] = m_int
                continue
            others = grp[grp != m_int]
            n_avail = len(others)
            if n_avail <= K - 1:
                slates[bi, 1 : 1 + n_avail] = others
                cand_valid_np[bi, 1 : 1 + n_avail] = True
                if n_avail < K - 1:
                    slates[bi, 1 + n_avail :] = m_int
            else:
                # Mix Tanimoto-hardest exact-same-formula isomers (up to 6) + random same-formula isomers
                hard_iso = mol_hard_iso[m_int]
                chosen_neg: list[int] = []
                if hard_iso is not None and len(hard_iso) > 0:
                    nh = min(6, len(hard_iso), K - 1)
                    pick_h = rng.choice(hard_iso, size=nh, replace=False) if len(hard_iso) > nh else hard_iso
                    chosen_neg.extend(pick_h.tolist())
                need = (K - 1) - len(chosen_neg)
                if need > 0:
                    if chosen_neg:
                        rem = others[~np.isin(others, chosen_neg)]
                    else:
                        rem = others
                    if len(rem) >= need:
                        chosen_neg.extend(rng.choice(rem, size=need, replace=False).tolist())
                    else:
                        chosen_neg.extend(rem.tolist())
                n_got = len(chosen_neg)
                slates[bi, 1 : 1 + n_got] = chosen_neg
                cand_valid_np[bi, 1 : 1 + n_got] = True
                if n_got < K - 1:
                    slates[bi, 1 + n_got :] = m_int

        # Sample up to M=2 diverse spectra per query (prefer +/- dual or timsTOF when available!)
        spec_rows = np.zeros((B, M), dtype=np.int32)
        spec_val_np = np.zeros((B, M), dtype=bool)
        for bi, m in enumerate(q_mols):
            has_p = pos_cnt[m] > 0
            has_n = neg_cnt[m] > 0
            if M >= 2 and has_p and has_n and rng.random() < 0.70:
                r0 = pos_r[pos_st[m] + int(rng.integers(0, pos_cnt[m]))]
                r1 = neg_r[neg_st[m] + int(rng.integers(0, neg_cnt[m]))]
                spec_rows[bi, 0], spec_rows[bi, 1] = r0, r1
                spec_val_np[bi, :2] = True
            else:
                use_tims = (tims_cnt[m] > 0) and (rng.random() < 0.75)
                arr_r, st_m, cnt_m = (tims_r, tims_st[m], tims_cnt[m]) if use_tims else (all_r, all_st[m], all_cnt[m])
                n_pick = min(M, int(cnt_m))
                if n_pick == 1:
                    spec_rows[bi, 0] = arr_r[st_m]
                    spec_val_np[bi, 0] = True
                else:
                    picks = rng.choice(cnt_m, size=n_pick, replace=False)
                    for mi in range(n_pick):
                        spec_rows[bi, mi] = arr_r[st_m + int(picks[mi])]
                        spec_val_np[bi, mi] = True
                for mi in range(n_pick, M):
                    spec_rows[bi, mi] = spec_rows[bi, 0]

        sr_flat = spec_rows.reshape(-1)
        mz_b = torch.from_numpy(mz_ram[sr_flat]).to(dev, non_blocking=True)
        it_b = torch.from_numpy(it_ram[sr_flat]).to(dev, non_blocking=True)
        pr_b = torch.from_numpy(pr_ram[sr_flat]).to(dev, non_blocking=True)
        ln_b = torch.from_numpy(len_ram[sr_flat]).to(dev, non_blocking=True)
        mt_b = extract_s55_meta15(torch.from_numpy(mt_ram[sr_flat]).to(dev, non_blocking=True))
        ai_b = torch.from_numpy(aid_ram[sr_flat]).to(dev, dtype=torch.long, non_blocking=True)

        spec_l61, _ = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=True)
        dreams_e = run_frozen_dreams_l61(bb, spec_l61)

        u_c, inv_c = np.unique(slates.reshape(-1), return_inverse=True)
        cb = store.collate(u_c, dev)
        inv_c_t = torch.from_numpy(inv_c.reshape(B, K)).to(dev, dtype=torch.long)
        cand_val_t = torch.from_numpy(cand_valid_np).to(dev)
        sv_t = torch.from_numpy(spec_val_np).to(dev)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mol_g_u, hf_u = model.encode_candidates(**cb)
            pk_mz_s = spec_l61[:, 1:, 0]
            pk_it_s = spec_l61[:, 1:, 1]
            pk_val_s = pk_mz_s > 0.0
            hp_s, hprec_s, scond_s = model.encode_query_peaks(dreams_e, pk_mz_s, pk_it_s, pk_val_s, pr_b.float(), mt_b, ai_b)

            hp_bm = hp_s.view(B, M, 60, -1).unsqueeze(1).expand(B, K, M, 60, -1).reshape(B * K * M, 60, -1)
            hpr_bm = hprec_s.view(B, M, -1).unsqueeze(1).expand(B, K, M, -1).reshape(B * K * M, -1)
            sc_bm = scond_s.view(B, M, -1).unsqueeze(1).expand(B, K, M, -1).reshape(B * K * M, -1)
            pmz_bm = pk_mz_s.view(B, M, 60).unsqueeze(1).expand(B, K, M, 60).reshape(B * K * M, 60)
            pit_bm = pk_it_s.view(B, M, 60).unsqueeze(1).expand(B, K, M, 60).reshape(B * K * M, 60)
            pval_bm = pk_val_s.view(B, M, 60).unsqueeze(1).expand(B, K, M, 60).reshape(B * K * M, 60)
            pr_bm = pr_b.float().view(B, M).unsqueeze(1).expand(B, K, M).reshape(B * K * M)
            is_neg_s = (mt_b[:, 7] > 0.5).view(B, M)
            is_pos_s = (mt_b[:, 6] > 0.5).view(B, M)
            is_na_s = torch.isin(ai_b, na_ids_t).view(B, M)
            ineg_bm = is_neg_s.unsqueeze(1).expand(B, K, M).reshape(B * K * M)
            ina_bm = is_na_s.unsqueeze(1).expand(B, K, M).reshape(B * K * M)

            flat_ci = inv_c_t.reshape(-1)
            mg_bk = mol_g_u[flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            hf_bk = hf_u[flat_ci].view(B, K, hf_u.shape[1], -1).unsqueeze(2).expand(B, K, M, hf_u.shape[1], -1).reshape(B * K * M, hf_u.shape[1], -1)
            fmz_bk = cb["frag_mz"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            fdep_bk = cb["frag_dep"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            fcst_bk = cb["frag_cost"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            fval_bk = cb["frag_val"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            mm_bk = cb["mol_mass"][flat_ci].view(B, K).unsqueeze(2).expand(B, K, M).reshape(B * K * M)

            pe, gp, _, _, has_obs_sig = model.score_pairs(
                hp_bm, hpr_bm, sc_bm, pmz_bm, pit_bm, pval_bm, pr_bm, ineg_bm, ina_bm,
                mg_bk, hf_bk, fmz_bk, fdep_bk, fcst_bk, fval_bk, mm_bk,
            )

            sv_bk = sv_t.unsqueeze(1).expand(B, K, M).reshape(B * K, M)
            has_pos_bk = (is_pos_s & sv_t).any(dim=1).float().unsqueeze(1).expand(B, K).reshape(B * K)
            has_neg_bk = (is_neg_s & sv_t).any(dim=1).float().unsqueeze(1).expand(B, K).reshape(B * K)
            log_f_bk = torch.log1p(cb["frag_val"][flat_ci].float().sum(dim=1).clamp_min(1.0))

            scores_bk = model.aggregate_multi_spec_and_score(
                pe.view(B * K, M, -1), sc_bm.view(B * K, M, -1), gp.view(B * K, M, 19),
                sv_bk, cb["mol_mass"][flat_ci], has_pos_bk, has_neg_bk, log_f_bk,
            ).view(B, K)

        # --- Loss 1: Pure Exact-Same-Formula Isomer Listwise CE + Hard-Negative Margin ---
        has_iso = cand_val_t[:, 1:].any(dim=1)
        scores_f = scores_bk.float().masked_fill(~cand_val_t, -1e9)
        if has_iso.any():
            sc_i = scores_f[has_iso]
            loss_ce = F.cross_entropy(sc_i, torch.zeros(sc_i.shape[0], device=dev, dtype=torch.long))
            neg_max = sc_i[:, 1:].amax(dim=1)
            loss_mar = F.softplus(neg_max - sc_i[:, 0] + 0.5).mean()
            loss_list = loss_ce + args.w_margin * loss_mar
            iso_t1 = float((sc_i.argmax(dim=1) == 0).float().mean().item())
        else:
            loss_ce = loss_mar = loss_list = torch.tensor(0.0, device=dev)
            iso_t1 = 0.0

        # --- Loss 2: Dense 8-Channel Pre-Cross-Attention Forward Fragment Intensity Loss (POSITIVE pairs!) ---
        gp_bkm = gp.view(B, K, M, 19).float()
        hsig_pos = has_obs_sig.view(B, K, M)[:, 0, :] & sv_t
        gp_pos = gp_bkm[:, 0, :, :]  # (B, M, 19)
        if hsig_pos.any():
            m_pos = hsig_pos.float()
            den = m_pos.sum().clamp_min(1.0)
            c75_p = gp_pos[:, :, 0]
            css_p = gp_pos[:, :, 1]
            cf0_p = gp_pos[:, :, 3]
            ent_p = gp_pos[:, :, 4]
            loss_gen = (
                (0.35 * (1.0 - c75_p) + 0.25 * (1.0 - cf0_p) + 0.25 * (1.0 - ent_p) + 0.15 * (1.0 - css_p)) * m_pos
            ).sum() / den
            mean_c75 = float((c75_p * m_pos).sum().item() / den.item())
            mean_ent = float((ent_p * m_pos).sum().item() / den.item())
        else:
            loss_gen = torch.tensor(0.0, device=dev)
            mean_c75 = mean_ent = 0.0

        # --- Loss 3: Auxiliary Pure-Isomer Forward Cosine Contrastive Loss (sharpens fr_int_head!) ---
        fwd_ramp = 1.0 if args.smoke else min(1.0, max(0.0, (step - 1000) / 2000.0))
        if has_iso.any() and args.w_fwd_iso > 0.0 and fwd_ramp > 0.0:
            sv_f = sv_t.unsqueeze(1).float()  # (B, 1, M)
            fwd_slate = (gp_bkm[:, :, :, 1] * sv_f).sum(dim=2) / sv_f.sum(dim=2).clamp_min(1.0)
            fwd_logits = fwd_slate.masked_fill(~cand_val_t, -1e9)[has_iso] / 0.10
            loss_fwd_iso = F.cross_entropy(fwd_logits, torch.zeros(fwd_logits.shape[0], device=dev, dtype=torch.long))
        else:
            loss_fwd_iso = torch.tensor(0.0, device=dev)

        loss = loss_list + args.w_gen * loss_gen + (args.w_fwd_iso * fwd_ramp) * loss_fwd_iso
        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss at step {step}; skipping!", flush=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
        ema.update(model)

        acc["list"] += float(loss_list.item())
        acc["gen"] += float(loss_gen.item())
        acc["fwd_iso"] += float(loss_fwd_iso.item())
        acc["c75"] += mean_c75
        acc["ent"] += mean_ent
        acc["iso_t1"] += iso_t1
        n_log += 1

        log_every = 20 if args.smoke else 500
        if step % log_every == 0 or step == args.steps:
            dt = time.time() - t_tr
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [S56v2] step {step:5d}/{args.steps} | list={acc['list']/n_log:.4f} gen={acc['gen']/n_log:.4f} "
                f"fwd_iso={acc['fwd_iso']/n_log:.4f} | c75={acc['c75']/n_log:.4f} ent={acc['ent']/n_log:.4f} "
                f"iso_t1={acc['iso_t1']/n_log:.3f} | vram={vram:.1f}G {step/dt:.2f} st/s ({dt/60:.1f}m)",
                flush=True,
            )
            acc.clear()
            n_log = 0

        if p0_eval is not None and (step % args.val_every == 0 or step == args.steps):
            ema.apply_to(model)
            ev = p0_eval.evaluate(model, dev)
            ema.restore(model)
            comp = 0.35 * ev["e180"] + 0.30 * ev["class2"] + 0.20 * ev["neg_unl"] + 0.15 * ev["mw300_450_dual"]
            history.append({"step": step, "comp": round(comp, 4), "metrics": ev})
            print(
                f"  >>> [P0-VAL @{step}] comp={comp:.4f} | e180={ev['e180']:.4f} class2={ev['class2']:.4f} "
                f"neg_unl={ev['neg_unl']:.4f} mw300_450_dual={ev['mw300_450_dual']:.4f} | "
                f"fwd_all={ev['fwd_all']:.4f} | rho(V14)={ev['med_rho_v14']:.3f} rho(V12)={ev['med_rho_v12']:.3f}",
                flush=True,
            )
            if comp > best_comp:
                best_comp = comp
                ema.apply_to(model)
                save_ckpt_fp16(out_dir / "best_s56v2_ema.pt", model, step, ev)
                ema.restore(model)
                print(f"      *** NEW BEST S56-v2 @{step}: comp={comp:.4f} -> saved best_s56v2_ema.pt ***", flush=True)

    if args.fold < 0:
        ema.apply_to(model)
        save_ckpt_fp16(out_dir / "final_s56v2_ema.pt", model, args.steps, {"step": args.steps, "full_train": True})
        ema.restore(model)

    (out_dir / "train_history.json").write_text(json.dumps({
        "cfg": model.cfg, "best_comp": round(best_comp, 4),
        "elapsed_min": round((time.time() - t0) / 60.0, 2), "history": history,
    }, indent=2))
    print(f"\n[S56-v2] COMPLETE in {(time.time()-t0)/60:.1f} min! best={best_comp:.4f}", flush=True)


if __name__ == "__main__":
    main()
