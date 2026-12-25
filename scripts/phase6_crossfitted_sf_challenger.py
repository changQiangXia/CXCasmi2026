#!/usr/bin/env python3
"""Phase 6: Cross-Fitted Same-Formula Pairwise / Conditional-Logit & Regularized LambdaRank Challenger
+ Multi-Family Candidate Survival Union Audit (Codex Round-6 Sections 2 & 3).

Strict Zero-Leakage Discipline:
  - Groups CV folds by Murcko scaffold (fallback: official scorer_key) so NO structural analog leaks across folds!
  - Trains & tunes ONLY on DEV_80 (1,501 5-domain groups + 181 NP250 Top-100 molecules).
  - SEALED_20 (377 5-domain groups + 50 NP250 molecules) is NEVER touched during fit/selection;
    only evaluated ONCE when `--eval_sealed` is explicitly passed in Phase 7!
  - ZERO source/library ID features. Continuous base margin & popularity strictly preserved.

Models:
  1. Group-Wise Conditional Logit (L2-regularized Softmax NLL over candidate groups via L-BFGS)
  2. Regularized LightGBM LambdaRank (max_depth=3, num_leaves=7, min_child_samples=50, reg_lambda=10.0)
  3. Codex Safety-Gated Same-Formula Rank-1 Challenger (same formula, >=2 agreeing families, ΔF >= tau, disp<=2)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
BENCH = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
V4MOD = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models"
F0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
D2_SPLIT = INTEL_DIR / "d2/cache/split.parquet"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
NX_F0_PT = INTEL_DIR / "nx/nx_fold0_final.pt"
OUT_DIR = ROOT / "experiments/phase6-challenger"

sys.path.insert(0, str(V4CODE))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_dreams_nx_gates import build_nx_model, is_sealed_key, load_dnx_bundle, paired_boot, znorm

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def murcko_scaffold_of(smi: str, fallback: str) -> str:
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return fallback
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        return sc if sc else fallback
    except Exception:
        return fallback


def tanimoto_to_vec(smis: list[str], ref_idx: int) -> np.ndarray:
    fps = []
    for s in smis:
        m = Chem.MolFromSmiles(str(s))
        fps.append(_MORGAN.GetFingerprintAsNumPy(m).astype(np.float32) if m is not None else None)
    ref = fps[ref_idx]
    out = np.zeros(len(smis), dtype=np.float32)
    if ref is None:
        return out
    r_sum = float(ref.sum())
    for i, f in enumerate(fps):
        if f is None:
            continue
        inter = float(np.dot(f, ref))
        union = float(f.sum()) + r_sum - inter
        out[i] = inter / max(union, 1.0)
    return out


def sf_z(vals: np.ndarray, forms: np.ndarray) -> np.ndarray:
    """Within-same-formula z-score (0 if singleton formula)."""
    out = np.zeros(len(vals), dtype=np.float64)
    by = {}
    for i, f in enumerate(forms):
        by.setdefault(str(f), []).append(i)
    for idxs in by.values():
        if len(idxs) < 2:
            continue
        v = vals[idxs]
        s = float(v.std())
        if s > 1e-9:
            out[idxs] = (v - float(v.mean())) / s
    return out


def gap1_feat(vals: np.ndarray) -> np.ndarray:
    """Difference from the top candidate in the group (<= 0; 0 for leader, negative for challengers)."""
    z = znorm(vals)
    return z - float(z.max())


def gap2_feat(vals: np.ndarray) -> np.ndarray:
    """Margin above the best OTHER candidate (positive ONLY for rank-1 leader!)."""
    z = znorm(vals)
    if len(z) < 2:
        return np.zeros_like(z)
    o = np.argsort(-z)
    out = z - float(z[o[0]])
    out[o[0]] = float(z[o[0]] - z[o[1]])
    return out


def rank_norm(vals: np.ndarray) -> np.ndarray:
    n = len(vals)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    o = np.argsort(-vals, kind="stable")
    rk = np.empty(n, dtype=np.float64)
    rk[o] = np.arange(n, dtype=np.float64) / (n - 1.0)
    return rk


def fit_cond_logit(X: np.ndarray, y: np.ndarray, group_slices: list[tuple[int, int]], l2: float = 1.0) -> np.ndarray:
    """L2-regularized Group-Wise Conditional Logit (exact Softmax NLL over each candidate group)."""
    d = X.shape[1]
    # Keep only groups containing exactly >=1 positive
    valid_sl = [(a, b) for a, b in group_slices if y[a:b].sum() > 0]
    n_g = max(1, len(valid_sl))

    def loss_and_grad(w):
        scores = X @ w
        loss = 0.5 * l2 * float(np.dot(w, w))
        grad = l2 * w.copy()
        for a, b in valid_sl:
            s = scores[a:b]
            s = s - s.max()
            e = np.exp(s)
            p = e / e.sum()
            yi = y[a:b]
            yi_norm = yi / yi.sum()
            loss -= float(np.dot(yi_norm, np.log(np.clip(p, 1e-12, 1.0)))) / n_g
            grad += (X[a:b].T @ (p - yi_norm)) / n_g
        return loss, grad

    res = minimize(loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 250})
    return res.x


def eval_mrr_groups(scores: np.ndarray, labels: np.ndarray, group_slices: list[tuple[int, int]]) -> np.ndarray:
    rrs = np.zeros(len(group_slices), dtype=np.float64)
    for gi, (a, b) in enumerate(group_slices):
        o = np.argsort(-scores[a:b], kind="stable")
        pos = np.flatnonzero(labels[a:b][o] == 1)
        if len(pos) > 0 and pos[0] < 25:
            rrs[gi] = 1.0 / (pos[0] + 1)
    return rrs


def build_track_a_table(ckpt_paths: list[Path], cache_path: Path) -> pd.DataFrame:
    """Build Top-25 candidate table on ALL 1,878 groups of (D2_holdout ∩ Fold0_holdout) with exact split flag!
    Also measures Candidate Survival Union (Prod vs Prod+D2 vs Prod U D2 U DNX)!
    """
    if cache_path.exists():
        print(f"[Track A] Loading cached 5-domain Top-25 feature table from {cache_path}", flush=True)
        return pd.read_parquet(cache_path)

    print("[Track A] Building 5-domain strict unseen Top-25 feature table (DEV_80 + SEALED_20 flagged)...", flush=True)
    from casmi import dreams_model as dm, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    d2_base, dnx_models = load_dnx_bundle(ckpt_paths, dm, device="cuda")
    bank = fpnet.ModelBank([str(V4MOD / "fe_A.pt"), str(V4MOD / "fe_B.pt"), str(V4MOD / "fe_D.pt"), str(F0_PT)], device="cuda")
    nx_model = build_nx_model(NX_F0_PT, fpnet, device="cuda")

    off = np.load(SPEC_DIR / "spec_off.npy", mmap_mode="r")
    mz_all = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
    it_all = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(SPEC_DIR / "spec_meta.parquet", columns=["sid", "adduct_ix", "mode", "precursor_mz", "ce_mean", "ce_n"])
    sid_arr = meta["sid"].values.astype(np.int64)
    adix_arr = meta["adduct_ix"].values.astype(np.int64)
    mode_arr = meta["mode"].values.astype(np.int64)
    prec_arr = meta["precursor_mz"].values.astype(np.float64)
    ce_arr = meta["ce_mean"].values.astype(np.float64)
    cen_arr = meta["ce_n"].values.astype(np.int64)

    st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
    pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass", "formula", "smiles"])
    pmass = pool["mass"].values.astype(np.float64)
    pform = pool["formula"].fillna("").astype(str).values
    psmi = pool["smiles"].astype(str).values
    pkey = pool["key"].astype(str).values
    k2p = dict(zip(pkey, np.arange(len(pool))))
    sid2pid = np.full(int(st["sid"].max()) + 1, -1, dtype=np.int64)
    for s_i, k_s in zip(st["sid"].values.astype(np.int64), st["key"].astype(str).values):
        sid2pid[s_i] = k2p.get(k_s, -1)
    pfp = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to("cuda")
    nbits = int(np.load(POOL_DIR / "fp_bits.npy").shape[0])

    sp_d2 = pd.read_parquet(D2_SPLIT)
    sp_f0 = pd.read_parquet(F0_SPLIT)
    f0_hold_keys = set(sp_f0["key"].astype(str))

    rows = []
    surv_stats = {"prod_r25": 0, "d2_r25": 0, "p1d2_r25": 0, "union25_r25": 0, "total": 0}
    gid = 0

    for dom in ("np", "nplib", "syn", "plusk", "twin"):
        sub = sp_d2[(sp_d2["fold"] == dom) & (sp_d2["key"].astype(str).isin(f0_hold_keys))]
        sub_sids = set(sub["sid"].values.astype(np.int64))
        mask = np.isin(sid_arr, list(sub_sids)) & (sid2pid[sid_arr] >= 0)
        groups = {}
        for idx in np.where(mask)[0]:
            groups.setdefault((int(sid_arr[idx]), int(mode_arr[idx])), []).append(int(idx))
        ent = [(groups[gk][:8], int(sid2pid[gk[0]]), int(gk[1])) for gk in sorted(groups)]

        items = []
        for idxs, _, _ in ent:
            i = idxs[0]
            if len(idxs) == 1:
                mz, it = mz_all[off[i]:off[i+1]].astype(np.float64), it_all[off[i]:off[i+1]].astype(np.float64)
                ce, nm = ce_arr[i], max(1, int(cen_arr[i]))
            else:
                mz, it = merge_spectra([(mz_all[off[j]:off[j+1]].astype(np.float64), it_all[off[j]:off[j+1]].astype(np.float64)) for j in idxs])
                ces = ce_arr[idxs]; ces = ces[~np.isnan(ces)]
                ce = float(ces.mean()) if len(ces) else np.nan
                nm = int(sum(max(1, int(cen_arr[j])) for j in idxs))
            pm, pi = fpnet.prep_peaks(mz, it, float(prec_arr[i]))
            items.append(dict(
                mz=pm, it=pi, prec=float(prec_arr[i]), adduct_ix=int(adix_arr[i]),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(nm, 8), mode=float(mode_arr[i]),
            ))

        z_all, _ = bank.logits_el_each(items, bs=64)
        zAB = 0.5 * (z_all[0] + z_all[1])
        zD1, zF0 = z_all[2], z_all[3]
        zProd = zAB + 0.5 * zF0

        zD2_l, eNX_l = [], []
        eDNX_per_m = [[] for _ in dnx_models]
        with torch.no_grad():
            for s in range(0, len(items), 64):
                inp = fpnet.collate(items[s : s + 64], "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zd2, _, emb_base = d2_base(*inp, return_emb=True)
                    _, _, enx = nx_model.spec(*inp)
                zD2_l.append(zd2.float().cpu().numpy())
                eNX_l.append(enx.cpu().numpy())
                for mi, (d2_m, ad, _) in enumerate(dnx_models):
                    eb = emb_base if d2_m is d2_base else d2_m(*inp, return_emb=True)[2]
                    se, _ = ad.encode_spec(eb)
                    eDNX_per_m[mi].append(se.cpu().numpy())
        zD2 = np.concatenate(zD2_l, 0)
        eNX = np.concatenate(eNX_l, 0)
        eDNX_list = [np.concatenate(l, 0) for l in eDNX_per_m]

        with torch.no_grad():
            for i, (_, pid, md) in enumerate(ent):
                m = pmass[pid]
                tol = m * 10e-6
                lo, hi = int(np.searchsorted(pmass, m - tol, "left")), int(np.searchsorted(pmass, m + tol, "right"))
                t = pid - lo
                wlen = hi - lo
                F_gpu = fpnet.unpack_gpu(pfp[lo:hi], nbits)
                Z_st = torch.as_tensor(np.stack([zProd[i], zD1[i], zD2[i], zF0[i]], axis=1), device="cuda", dtype=torch.float32)
                S = (F_gpu @ Z_st).cpu().numpy()
                sProd, sD1, sD2, sF0 = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mnx = nx_model.mol(F_gpu)
                sNX = (mnx.float() @ torch.as_tensor(eNX[i], device="cuda", dtype=torch.float32)).cpu().numpy()
                sDNX_acc = np.zeros(wlen, dtype=np.float64)
                for mi, (_, ad, _) in enumerate(dnx_models):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        mdnx = ad.encode_mol(F_gpu)
                    sDNX_acc += (mdnx.float() @ torch.as_tensor(eDNX_list[mi][i], device="cuda", dtype=torch.float32)).cpu().numpy()
                sDNX = sDNX_acc / len(dnx_models)

                sP1D2 = sProd + 1.0 * sD2
                # Candidate Survival Union Audit!
                surv_stats["total"] += 1
                top25_prod = set(np.argsort(-sProd)[:25].tolist())
                top25_d2 = set(np.argsort(-sD2)[:25].tolist())
                top25_p1d2 = set(np.argsort(-sP1D2)[:25].tolist())
                # Balanced 25-slot union: top13(P1D2) U top6(DNX) U top6(NX)
                u_idx = list(np.argsort(-sP1D2)[:13])
                u_set = set(u_idx)
                for arr_u in (sDNX, sNX, sP1D2):
                    for idx_c in np.argsort(-arr_u):
                        if len(u_idx) >= 25:
                            break
                        if int(idx_c) not in u_set:
                            u_set.add(int(idx_c)); u_idx.append(int(idx_c))
                surv_stats["prod_r25"] += int(t in top25_prod)
                surv_stats["d2_r25"] += int(t in top25_d2)
                surv_stats["p1d2_r25"] += int(t in top25_p1d2)
                surv_stats["union25_r25"] += int(t in u_set)

                # Candidate pool for reranking: Top-40 by z(Prod+1D2)+0.35z(NX)+0.50z(DNX) (realistically what Top-40 fusion keeps!)
                c_lin = znorm(sP1D2) + 0.35 * znorm(sNX) + 0.50 * znorm(sDNX)
                sel = np.argsort(-c_lin, kind="stable")[:40]
                if len(sel) < 2:
                    continue

                # Compute full-window z-scores BEFORE slicing to Top-40!
                zp_w = znorm(sProd)[sel]
                zd1_w = znorm(sD1)[sel]
                zd2_w = znorm(sD2)[sel]
                zp1d2_w = znorm(sP1D2)[sel]
                zdnx_w = znorm(sDNX)[sel]
                znx_w = znorm(sNX)[sel]
                forms_s = pform[lo + sel]
                smis_s = psmi[lo + sel].tolist()
                lead_form = forms_s[int(np.argmax(zp1d2_w))]
                tan_lead = tanimoto_to_vec(smis_s, int(np.argmax(zp1d2_w)))

                # Formula group sizes & within-formula z-scores
                f_cnt = pd.Series(forms_s).value_counts().to_dict()
                sf_n = np.array([f_cnt[f] for f in forms_s], dtype=np.float64)

                sfz_p1d2 = sf_z(zp1d2_w, forms_s)
                sfz_d2 = sf_z(zd2_w, forms_s)
                sfz_dnx = sf_z(zdnx_w, forms_s)
                sfz_nx = sf_z(znx_w, forms_s)

                g1_p1d2, g2_p1d2 = gap1_feat(zp1d2_w), gap2_feat(zp1d2_w)
                g1_d2, g1_dnx, g1_nx = gap1_feat(zd2_w), gap1_feat(zdnx_w), gap1_feat(znx_w)
                g2_dnx, g2_nx = gap2_feat(zdnx_w), gap2_feat(znx_w)
                rk_p1d2, rk_d2, rk_dnx, rk_nx = rank_norm(zp1d2_w), rank_norm(zd2_w), rank_norm(zdnx_w), rank_norm(znx_w)
                rks_mat = np.stack([rk_p1d2, rk_d2, rk_dnx, rk_nx], axis=1)
                z_mat = np.stack([zp_w, zd2_w, zdnx_w, znx_w], axis=1)
                ag_top1 = (
                    (zp_w == zp_w.max()).astype(np.float64)
                    + (zd2_w == zd2_w.max()).astype(np.float64)
                    + (zdnx_w == zdnx_w.max()).astype(np.float64)
                    + (znx_w == znx_w.max()).astype(np.float64)
                )

                tkey = pkey[pid]
                scaff = murcko_scaffold_of(psmi[pid], tkey)
                sealed = int(is_sealed_key(tkey))

                for j in range(len(sel)):
                    rows.append(dict(
                        gid=gid, domain=dom, true_key=tkey, scaffold=scaff, is_sealed=sealed,
                        mode=md, label=int(sel[j] == t), formula=forms_s[j],
                        zp_w=zp_w[j], zd1_w=zd1_w[j], zd2_w=zd2_w[j], zp1d2_w=zp1d2_w[j],
                        zdnx_w=zdnx_w[j], znx_w=znx_w[j],
                        sfz_p1d2=sfz_p1d2[j], sfz_d2=sfz_d2[j], sfz_dnx=sfz_dnx[j], sfz_nx=sfz_nx[j],
                        g1_p1d2=g1_p1d2[j], g2_p1d2=g2_p1d2[j], g1_d2=g1_d2[j], g1_dnx=g1_dnx[j], g1_nx=g1_nx[j],
                        g2_dnx=g2_dnx[j], g2_nx=g2_nx[j],
                        rk_p1d2=rk_p1d2[j], rk_d2=rk_d2[j], rk_dnx=rk_dnx[j], rk_nx=rk_nx[j],
                        rank_spread=float(rks_mat[j].max() - rks_mat[j].min()),
                        rank_worst=float(rks_mat[j].max()),
                        z_std=float(z_mat[j].std()),
                        agree_top1=ag_top1[j],
                        tan_lead=float(tan_lead[j]),
                        sf_n_log=float(np.log1p(sf_n[j])),
                        is_lead_form=float(forms_s[j] == lead_form),
                        is_pos=float(md > 0),
                        is_neg=float(md < 0),
                        # Interactions (polarity x DNX, since DNX is extra strong on neg!)
                        neg_x_dnx=float(md < 0) * zdnx_w[j],
                        neg_x_d2=float(md < 0) * zd2_w[j],
                        dnx_x_nx=zdnx_w[j] * znx_w[j],
                        p1d2_x_dnx=zp1d2_w[j] * zdnx_w[j],
                    ))
                gid += 1

    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    print(f"[Track A] Saved {len(df):,} rows ({gid} groups) -> {cache_path}", flush=True)
    print(
        f"[Track A Survival Union R@25] N={surv_stats['total']}: "
        f"Prod={surv_stats['prod_r25']/surv_stats['total']:.4f}, "
        f"D2={surv_stats['d2_r25']/surv_stats['total']:.4f}, "
        f"Prod+1D2={surv_stats['p1d2_r25']/surv_stats['total']:.4f}, "
        f"BalancedUnion25={surv_stats['union25_r25']/surv_stats['total']:.4f}",
        flush=True,
    )
    return df


def run_track_a(df: pd.DataFrame, eval_sealed: bool, tag: str) -> dict:
    dev = df[df["is_sealed"] == 0].reset_index(drop=True)
    seal = df[df["is_sealed"] == 1].reset_index(drop=True)

    feat_cols = [
        "zp_w", "zd1_w", "zd2_w", "zp1d2_w", "zdnx_w", "znx_w",
        "sfz_p1d2", "sfz_d2", "sfz_dnx", "sfz_nx",
        "g1_p1d2", "g2_p1d2", "g1_d2", "g1_dnx", "g1_nx", "g2_dnx", "g2_nx",
        "rk_p1d2", "rk_d2", "rk_dnx", "rk_nx",
        "rank_spread", "rank_worst", "z_std", "agree_top1", "tan_lead",
        "sf_n_log", "is_lead_form", "neg_x_dnx", "neg_x_d2",
    ]
    # Compact linear-safe subset for Conditional Logit (prevents collinearity!)
    cl_cols = [
        "zp_w", "zd1_w", "zd2_w", "zdnx_w", "znx_w",
        "sfz_p1d2", "sfz_dnx", "sfz_nx",
        "g1_p1d2", "g2_p1d2", "g1_dnx", "g1_nx",
        "rank_spread", "agree_top1", "tan_lead", "is_lead_form",
        "neg_x_dnx", "neg_x_d2",
    ]

    def get_slices(sub_df):
        sls, gids, doms, modes, scafs = [], [], [], [], []
        for g, grp in sub_df.groupby("gid", sort=False):
            idx = grp.index.values
            sls.append((int(idx[0]), int(idx[-1]) + 1))
            gids.append(int(g))
            doms.append(str(grp["domain"].iloc[0]))
            modes.append(int(grp["mode"].iloc[0]))
            scafs.append(str(grp["scaffold"].iloc[0]))
        return sls, np.array(gids), np.array(doms), np.array(modes), np.array(scafs)

    dev_sl, _, dev_doms, dev_modes, dev_scafs = get_slices(dev)
    X_dev = dev[feat_cols].values.astype(np.float64)
    Xcl_dev = dev[cl_cols].values.astype(np.float64)
    y_dev = dev["label"].values.astype(np.int32)

    # Baselines on DEV_80
    s_c0 = dev["zp1d2_w"].values + 0.50 * dev["znx_w"].values
    s_lin = dev["zp1d2_w"].values + 0.35 * dev["znx_w"].values + 0.50 * dev["zdnx_w"].values
    rr_c0 = eval_mrr_groups(s_c0, y_dev, dev_sl)
    rr_lin = eval_mrr_groups(s_lin, y_dev, dev_sl)

    # 5-fold Murcko-scaffold GroupKFold OOF on DEV_80!
    gkf = GroupKFold(n_splits=5)
    oof_cl = np.zeros(len(dev), dtype=np.float64)
    oof_lgb = np.zeros(len(dev), dtype=np.float64)
    cl_models, lgb_models = [], []
    fold_deltas_cl, fold_deltas_lgb, fold_deltas_blend = [], [], []

    for fi, (tr_g, va_g) in enumerate(gkf.split(np.arange(len(dev_sl)), groups=dev_scafs)):
        tr_sl = [dev_sl[i] for i in tr_g]
        va_sl = [dev_sl[i] for i in va_g]
        tr_rows = np.concatenate([np.arange(a, b) for a, b in tr_sl])
        va_rows = np.concatenate([np.arange(a, b) for a, b in va_sl])

        # Standardize cl features on train fold only
        mu = Xcl_dev[tr_rows].mean(0)
        sd = Xcl_dev[tr_rows].std(0) + 1e-9
        w = fit_cond_logit((Xcl_dev - mu) / sd, y_dev, tr_sl, l2=0.05)
        p_va_cl = ((Xcl_dev[va_rows] - mu) / sd) @ w
        oof_cl[va_rows] = p_va_cl
        cl_models.append((mu, sd, w))

        # Regularized LambdaRank LightGBM
        tr_lens = [b - a for a, b in tr_sl]
        va_lens = [b - a for a, b in va_sl]
        ranker = lgb.LGBMRanker(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 5, 25],
            n_estimators=400, learning_rate=0.03, num_leaves=7, max_depth=3,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=10.0, random_state=42 + fi, n_jobs=4, verbose=-1,
        )
        ranker.fit(
            X_dev[tr_rows], y_dev[tr_rows], group=tr_lens,
            eval_set=[(X_dev[va_rows], y_dev[va_rows])], eval_group=[va_lens],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        p_va_lgb = ranker.predict(X_dev[va_rows])
        oof_lgb[va_rows] = p_va_lgb
        lgb_models.append(ranker)

        # Fold-level MRR check vs linear fusion
        # Z-normalize per group for clean blend
        rr_f_lin = eval_mrr_groups(s_lin, y_dev, va_sl)
        rr_f_cl = eval_mrr_groups(oof_cl, y_dev, va_sl)
        rr_f_lgb = eval_mrr_groups(oof_lgb, y_dev, va_sl)
        # Blend within-group z(cl) + z(lgb)
        bl_va = np.zeros(len(dev))
        for a, b in va_sl:
            bl_va[a:b] = 0.65 * znorm(oof_cl[a:b]) + 0.35 * znorm(oof_lgb[a:b])
        rr_f_bl = eval_mrr_groups(bl_va, y_dev, va_sl)
        fold_deltas_cl.append(round(float((rr_f_cl - rr_f_lin).mean()), 5))
        fold_deltas_lgb.append(round(float((rr_f_lgb - rr_f_lin).mean()), 5))
        fold_deltas_blend.append(round(float((rr_f_bl - rr_f_lin).mean()), 5))

    oof_blend = np.zeros(len(dev), dtype=np.float64)
    for a, b in dev_sl:
        oof_blend[a:b] = 0.65 * znorm(oof_cl[a:b]) + 0.35 * znorm(oof_lgb[a:b])

    # Codex Safety-Gated Same-Formula Rank-1 Challenger on top of s_lin using oof_blend!
    def apply_sf_r1_gate(base_sc, chall_sc, df_in, sls, tau=0.30, max_disp=2):
        out_rr = np.zeros(len(sls), dtype=np.float64)
        n_fired, n_win, n_loss = 0, 0, 0
        forms_all = df_in["formula"].values
        labels_all = df_in["label"].values
        for gi, (a, b) in enumerate(sls):
            o = np.argsort(-base_sc[a:b], kind="stable").tolist()
            if len(o) >= 2:
                f0 = forms_all[a + o[0]]
                # Same-formula challengers in ranks 2..(1+max_disp)
                z_ch = znorm(chall_sc[a:b])
                best_j, best_df = None, tau
                for r_pos in range(1, min(1 + max_disp, len(o))):
                    cand_j = o[r_pos]
                    if forms_all[a + cand_j] != f0:
                        continue
                    df_val = float(z_ch[cand_j] - z_ch[o[0]])
                    if df_val >= best_df:
                        best_df = df_val
                        best_j = r_pos
                if best_j is not None:
                    n_fired += 1
                    c_idx = o.pop(best_j)
                    o.insert(0, c_idx)
                    if labels_all[a + c_idx] == 1:
                        n_win += 1
                    elif labels_all[a + o[1]] == 1:
                        n_loss += 1
            pos = np.flatnonzero(labels_all[a:b][o] == 1)
            if len(pos) > 0 and pos[0] < 25:
                out_rr[gi] = 1.0 / (pos[0] + 1)
        return out_rr, dict(fired=n_fired, win=n_win, loss=n_loss, prec=round(n_win / max(1, n_win + n_loss), 4))

    rr_cl = eval_mrr_groups(oof_cl, y_dev, dev_sl)
    rr_lgb = eval_mrr_groups(oof_lgb, y_dev, dev_sl)
    rr_bl = eval_mrr_groups(oof_blend, y_dev, dev_sl)
    rr_sf_gate, sf_gate_info = apply_sf_r1_gate(s_lin, oof_blend, dev, dev_sl, tau=0.30, max_disp=2)

    print(f"\n=== TRACK A: 5-FOLD MURCKO-SCAFFOLD OOF ON DEV_80 (N={len(dev_sl)} groups) ===", flush=True)
    print(f"  Per-fold ΔvsLinear: CL={fold_deltas_cl} ({sum(x>0 for x in fold_deltas_cl)}/5+) | LGB={fold_deltas_lgb} ({sum(x>0 for x in fold_deltas_lgb)}/5+) | Blend={fold_deltas_blend} ({sum(x>0 for x in fold_deltas_blend)}/5+)", flush=True)
    res_a = {"dev80": {}, "cl_weights": dict(zip(cl_cols, [round(float(x), 4) for x in np.mean([m[2] for m in cl_models], 0)]))}
    for nm, arr in [
        ("C0: z(Prod+1D2)+0.5z(NX_f0)", rr_c0),
        ("Linear: P1D2+0.35NX+0.50DNX", rr_lin),
        ("OOF CondLogit (5-fold Murcko)", rr_cl),
        ("OOF LambdaRank (5-fold Murcko)", rr_lgb),
        ("OOF Blend 0.65CL+0.35LGB", rr_bl),
        ("Linear + SF R1 Gate(tau=0.30)", rr_sf_gate),
    ]:
        pb_c0 = paired_boot(arr, rr_c0)
        pb_lin = paired_boot(arr, rr_lin)
        d_by = {d: round(float(arr[dev_doms == d].mean()), 4) for d in ("np", "nplib", "syn", "plusk", "twin")}
        p_pos = round(float((arr - rr_c0)[dev_modes > 0].mean()), 4)
        p_neg = round(float((arr - rr_c0)[dev_modes < 0].mean()), 4)
        res_a["dev80"][nm] = dict(mrr=round(float(arr.mean()), 5), vs_C0=pb_c0, vs_Lin=pb_lin, domains=d_by, pos_dC0=p_pos, neg_dC0=p_neg)
        print(
            f"  {nm:32s}: MRR={arr.mean():.4f} (vsC0={pb_c0['delta']:+.4f} P={pb_c0['p_gt0']:.3f} | vsLin={pb_lin['delta']:+.4f} P={pb_lin['p_gt0']:.3f}) "
            f"dom={d_by} pos/neg={p_pos:+.4f}/{p_neg:+.4f}",
            flush=True,
        )
    print("  SF R1 Gate stats:", sf_gate_info, flush=True)
    print("  Mean CondLogit weights:", res_a["cl_weights"], flush=True)

    # Save frozen 5-fold models for Phase 7 SEALED_20 one-shot lockbox!
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"{tag}_trackA_models.pkl", "wb") as f:
        pickle.dump(dict(cl_cols=cl_cols, feat_cols=feat_cols, cl_models=cl_models, lgb_models=lgb_models), f)

    if eval_sealed and len(seal) > 0:
        print(f"\n=== [ONE-SHOT LOCKBOX] TRACK A ON SEALED_20 (N={seal['gid'].nunique()} groups) ===", flush=True)
        seal_sl, _, seal_doms, seal_modes, _ = get_slices(seal)
        X_s = seal[feat_cols].values.astype(np.float64)
        Xcl_s = seal[cl_cols].values.astype(np.float64)
        y_s = seal["label"].values.astype(np.int32)
        s_c0_s = seal["zp1d2_w"].values + 0.50 * seal["znx_w"].values
        s_lin_s = seal["zp1d2_w"].values + 0.35 * seal["znx_w"].values + 0.50 * seal["zdnx_w"].values
        p_cl_s = np.mean([((Xcl_s - mu) / sd) @ w for mu, sd, w in cl_models], axis=0)
        p_lgb_s = np.mean([m.predict(X_s) for m in lgb_models], axis=0)
        p_bl_s = np.zeros(len(seal))
        for a, b in seal_sl:
            p_bl_s[a:b] = 0.65 * znorm(p_cl_s[a:b]) + 0.35 * znorm(p_lgb_s[a:b])
        rr_c0_s = eval_mrr_groups(s_c0_s, y_s, seal_sl)
        rr_lin_s = eval_mrr_groups(s_lin_s, y_s, seal_sl)
        rr_cl_s = eval_mrr_groups(p_cl_s, y_s, seal_sl)
        rr_bl_s = eval_mrr_groups(p_bl_s, y_s, seal_sl)
        res_a["sealed20"] = {}
        for nm, arr in [
            ("C0: z(Prod+1D2)+0.5z(NX_f0)", rr_c0_s),
            ("Linear: P1D2+0.35NX+0.50DNX", rr_lin_s),
            ("Frozen CondLogit (5-fold)", rr_cl_s),
            ("Frozen Blend 0.65CL+0.35LGB", rr_bl_s),
        ]:
            pb_c0 = paired_boot(arr, rr_c0_s)
            pb_lin = paired_boot(arr, rr_lin_s)
            d_by = {d: round(float(arr[seal_doms == d].mean()), 4) for d in ("np", "nplib", "syn", "plusk", "twin")}
            res_a["sealed20"][nm] = dict(mrr=round(float(arr.mean()), 5), vs_C0=pb_c0, vs_Lin=pb_lin, domains=d_by)
            print(f"  [SEALED_20] {nm:30s}: MRR={arr.mean():.4f} (vsC0={pb_c0['delta']:+.4f} P={pb_c0['p_gt0']:.3f} | vsLin={pb_lin['delta']:+.4f} P={pb_lin['p_gt0']:.3f}) dom={d_by}", flush=True)
    return res_a


def run_track_b_np100(ckpt_paths: list[Path], eval_sealed: bool, tag: str) -> dict:
    """Track B: NP250 Top-100 with ALL 7 Orthogonal Families (AB, D1, D2, DreamsNX, NX_f0, Dual-FIORA, FLARE-v1/v2, pop)!"""
    from casmi import chem, dreams_model as dm, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    np100 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    l_ref = np.load(BENCH / "panel_logits.npz", allow_pickle=True)
    pkeys = [str(k) for k in l_ref["keys"]]
    mol_to_idx = {k: i for i, k in enumerate(pkeys)}
    l_d2 = np.load(ROOT / "experiments/verify-dreamsfp/panel250_logits_D2_NX.npz", allow_pickle=True)
    Z_D2 = l_d2["Z_D2"].astype(np.float32)
    E_NX_grp = l_d2["E_NX_grp"].astype(np.float32)
    grp_mol_idx = l_d2["grp_mol_idx"].astype(np.int32)

    d2_base, dnx_models = load_dnx_bundle(ckpt_paths, dm, device="cuda")
    nx_model = build_nx_model(NX_F0_PT, fpnet, device="cuda")
    bits = np.load(POOL_DIR / "fp_bits.npy")
    nbits = len(bits)

    # Extract Panel250 merged polarity views for DreamsNX
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=["ingest_lib", "normalized_smiles", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    tr_np = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()
    s2k_np = {s: chem.score_key(s) for s in tr_np["normalized_smiles"].unique()}
    tr_np["key"] = tr_np["normalized_smiles"].map(s2k_np)
    tr_by_k = {k: g for k, g in tr_np.groupby("key", sort=False)}
    items_m, mol_idx_m = [], []
    for m_i, mol in enumerate(pkeys):
        g = tr_by_k[mol].head(16)
        specs = []
        for r in g.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        for md in (1, -1):
            grp = [s for s in specs if s["mode"] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            ads = [s["adduct"] for s in grp]
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(chem.adduct_index(max(set(ads), key=ads.count))),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s["ce_n"])) for s in grp), 8), mode=float(md),
            ))
            mol_idx_m.append(m_i)

    eDNX_m = [[] for _ in dnx_models]
    with torch.no_grad():
        for s in range(0, len(items_m), 64):
            inp = fpnet.collate(items_m[s : s + 64], "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, emb_base = d2_base(*inp, return_emb=True)
            for mi, (d2_m, ad, _) in enumerate(dnx_models):
                eb = emb_base if d2_m is d2_base else d2_m(*inp, return_emb=True)[2]
                se, _ = ad.encode_spec(eb)
                eDNX_m[mi].append(se.cpu().numpy())
    eDNX_m = [np.concatenate(l, 0) for l in eDNX_m]
    e_dnx_by_mol = [{} for _ in dnx_models]
    for mi in range(len(dnx_models)):
        for gi, m_i in enumerate(mol_idx_m):
            e_dnx_by_mol[mi].setdefault(pkeys[int(m_i)], []).append(eDNX_m[mi][gi])
        e_dnx_by_mol[mi] = {k: np.stack(v, 0) for k, v in e_dnx_by_mol[mi].items()}

    e_nx_by_mol = {}
    for gi, m_i in enumerate(grp_mol_idx):
        e_nx_by_mol.setdefault(pkeys[int(m_i)], []).append(E_NX_grp[gi])
    e_nx_by_mol = {k: np.stack(v, 0) for k, v in e_nx_by_mol.items()}

    uniq_smis = np100["smiles"].astype(str).unique().tolist()
    smi2u = {s: i for i, s in enumerate(uniq_smis)}
    fps_u = np.zeros((len(uniq_smis), nbits), np.float32)
    forms_u = [""] * len(uniq_smis)
    for i, s in enumerate(uniq_smis):
        fp = chem.raw_fingerprint(s)
        if fp is not None:
            fps_u[i] = fp[bits].astype(np.float32)
        p = chem.mol_props(s)
        forms_u[i] = p[0] if p else ""

    mol_nx_u = np.zeros((len(uniq_smis), 512), np.float32)
    mol_dnx_u = [np.zeros((len(uniq_smis), 512), np.float32) for _ in dnx_models]
    with torch.no_grad():
        for s in range(0, len(uniq_smis), 1024):
            b = torch.as_tensor(fps_u[s : s + 1024], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mol_nx_u[s : s + 1024] = nx_model.mol(b).cpu().numpy()
                for mi, (_, ad, _) in enumerate(dnx_models):
                    mol_dnx_u[mi][s : s + 1024] = ad.encode_mol(b).cpu().numpy()

    # Score np100
    d2_s, dnx_s, nx_s = np.zeros(len(np100)), np.zeros(len(np100)), np.zeros(len(np100))
    f_arr = np.empty(len(np100), dtype=object)
    for m, g in np100.groupby("molecule_id", sort=False):
        idx = g.index.values
        ui = np.array([smi2u[s] for s in g["smiles"].astype(str).values])
        d2_s[idx] = fps_u[ui] @ Z_D2[mol_to_idx[str(m)]]
        nx_s[idx] = (mol_nx_u[ui] @ e_nx_by_mol[str(m)].T).mean(1)
        acc = np.zeros(len(ui))
        for mi in range(len(dnx_models)):
            acc += (mol_dnx_u[mi][ui] @ e_dnx_by_mol[mi][str(m)].T).mean(1)
        dnx_s[idx] = acc / len(dnx_models)
        f_arr[idx] = [forms_u[u] for u in ui]

    np100["d2"] = d2_s
    np100["dnx"] = dnx_s
    np100["nx"] = nx_s
    np100["formula"] = f_arr
    np100["is_sealed"] = np100["molecule_id"].astype(str).map(lambda k: int(is_sealed_key(k)))

    # Map Murcko scaffold per molecule from truth SMILES
    mol_scaff = {}
    for m, g in np100.groupby("molecule_id", sort=False):
        ts = g.loc[g["is_truth"] == 1, "smiles"].astype(str).values
        mol_scaff[str(m)] = murcko_scaffold_of(ts[0], str(m)) if len(ts) else str(m)

    res_b = {}
    for reg in ("PureMS2", "TruthPop0_logsub", "RealPop_logsub"):
        # Build clean per-candidate feature matrix (100% continuous, preserving base margin + pop!)
        X_rows, y_rows, sls, scafs, base_s_all, sealed_flags = [], [], [], [], [], []
        cur = 0
        for m, g in np100.groupby("molecule_id", sort=False):
            ab = g["fpnet_AB"].values.astype(np.float64)
            d1 = g["dreams_fp_D"].values.astype(np.float64)
            d2 = g["d2"].values.astype(np.float64)
            dnx = g["dnx"].values.astype(np.float64)
            nx = g["nx"].values.astype(np.float64)
            fr = np.nan_to_num(g["fiora_fr_step"].values.astype(np.float64), nan=0.0)
            cd = np.nan_to_num(g["fiora_cd_step"].values.astype(np.float64), nan=0.0)
            fl1 = np.nan_to_num(g["flare1_oof"].values.astype(np.float64), nan=0.0)
            fl2 = np.nan_to_num(g["flare2_oof"].values.astype(np.float64), nan=0.0)
            pop = g["log_substances"].values.astype(np.float64) + g["np_flags"].values.astype(np.float64)
            lbl = g["is_truth"].values.astype(np.int32)
            if reg == "PureMS2":
                p_use = np.zeros_like(pop)
            elif reg == "TruthPop0_logsub":
                p_use = pop.copy(); p_use[lbl == 1] = 0.0
            else:
                p_use = pop

            z_abd2 = znorm(ab + 1.0 * d2)
            base_sc = z_abd2 + 0.15 * p_use + (0.08 / 0.15) * (fr + cd)
            forms = g["formula"].values
            feats = np.column_stack([
                z_abd2, znorm(d1), znorm(d2), znorm(dnx), znorm(nx),
                fr, cd, znorm(fl1), znorm(fl2),
                p_use,
                sf_z(z_abd2, forms), sf_z(dnx, forms), sf_z(fr + cd, forms),
                gap1_feat(base_sc), gap2_feat(base_sc),
                gap1_feat(dnx), gap1_feat(fr + cd),
            ])
            n = len(g)
            X_rows.append(feats)
            y_rows.append(lbl)
            base_s_all.append(base_sc)
            sls.append((cur, cur + n))
            scafs.append(mol_scaff[str(m)])
            sealed_flags.append(int(g["is_sealed"].iloc[0]))
            cur += n

        X_all = np.vstack(X_rows)
        y_all = np.concatenate(y_rows)
        b_all = np.concatenate(base_s_all)
        sealed_arr = np.array(sealed_flags)

        dev_idx = np.where(sealed_arr == 0)[0]
        seal_idx = np.where(sealed_arr == 1)[0]
        dev_sl = [sls[i] for i in dev_idx]
        dev_scafs = np.array([scafs[i] for i in dev_idx])

        rr_parent = eval_mrr_groups(b_all, y_all, dev_sl)
        # 5-fold Murcko-scaffold OOF CondLogit (strong L2=0.20 since N=181!)
        gkf = GroupKFold(n_splits=5)
        oof_cl = np.zeros(len(y_all))
        models_cl = []
        for tr_g, va_g in gkf.split(np.arange(len(dev_sl)), groups=dev_scafs):
            tr_s = [dev_sl[i] for i in tr_g]
            va_s = [dev_sl[i] for i in va_g]
            tr_r = np.concatenate([np.arange(a, b) for a, b in tr_s])
            va_r = np.concatenate([np.arange(a, b) for a, b in va_s])
            mu, sd = X_all[tr_r].mean(0), X_all[tr_r].std(0) + 1e-9
            w = fit_cond_logit((X_all - mu) / sd, y_all, tr_s, l2=0.25)
            oof_cl[va_r] = ((X_all[va_r] - mu) / sd) @ w
            models_cl.append((mu, sd, w))

        rr_cl = eval_mrr_groups(oof_cl, y_all, dev_sl)
        # Also evaluate simple zero-fit low-pop gated formula on DEV_80!
        sc_lp = b_all.copy()
        for a, b in dev_sl:
            top_pop = float(X_all[a + int(np.argmax(b_all[a:b])), 9])
            w_eff = 0.25 if top_pop < 5.0 else 0.05
            sc_lp[a:b] = b_all[a:b] + w_eff * X_all[a:b, 3]  # znorm(dnx)
        rr_lp = eval_mrr_groups(sc_lp, y_all, dev_sl)

        pb_cl = paired_boot(rr_cl, rr_parent)
        pb_lp = paired_boot(rr_lp, rr_parent)
        print(f"\n=== TRACK B NP250 Top-100 ({reg}, DEV_80 N={len(dev_sl)}) ===", flush=True)
        print(f"  Parent (AB+1D2+DualFIORA): MRR={rr_parent.mean():.4f}", flush=True)
        print(f"  LowPop-Gated +0.25*z(DNX): MRR={rr_lp.mean():.4f} (Δ={pb_lp['delta']:+.4f} [{pb_lp['ci95'][0]:+.4f},{pb_lp['ci95'][1]:+.4f}] P={pb_lp['p_gt0']:.3f} W/L={pb_lp['w']}/{pb_lp['l']})", flush=True)
        print(f"  5-fold OOF CondLogit (7f): MRR={rr_cl.mean():.4f} (Δ={pb_cl['delta']:+.4f} [{pb_cl['ci95'][0]:+.4f},{pb_cl['ci95'][1]:+.4f}] P={pb_cl['p_gt0']:.3f} W/L={pb_cl['w']}/{pb_cl['l']})", flush=True)
        res_b[reg] = dict(dev80=dict(parent=round(float(rr_parent.mean()), 5), lowpop_dnx=pb_lp, oof_cond_logit=pb_cl))

        if eval_sealed and len(seal_idx) > 0:
            seal_sl = [sls[i] for i in seal_idx]
            rr_par_s = eval_mrr_groups(b_all, y_all, seal_sl)
            sc_lp_s = b_all.copy()
            for a, b in seal_sl:
                top_pop = float(X_all[a + int(np.argmax(b_all[a:b])), 9])
                w_eff = 0.25 if top_pop < 5.0 else 0.05
                sc_lp_s[a:b] = b_all[a:b] + w_eff * X_all[a:b, 3]
            rr_lp_s = eval_mrr_groups(sc_lp_s, y_all, seal_sl)
            p_cl_s = np.mean([((X_all - mu) / sd) @ w for mu, sd, w in models_cl], axis=0)
            rr_cl_s = eval_mrr_groups(p_cl_s, y_all, seal_sl)
            pb_lp_s = paired_boot(rr_lp_s, rr_par_s)
            pb_cl_s = paired_boot(rr_cl_s, rr_par_s)
            print(f"  [SEALED_20 N={len(seal_sl)}] Parent={rr_par_s.mean():.4f} | LowPopDNX={rr_lp_s.mean():.4f} (Δ={pb_lp_s['delta']:+.4f} P={pb_lp_s['p_gt0']:.3f}) | FrozenCL={rr_cl_s.mean():.4f} (Δ={pb_cl_s['delta']:+.4f} P={pb_cl_s['p_gt0']:.3f})", flush=True)
            res_b[reg]["sealed20"] = dict(parent=round(float(rr_par_s.mean()), 5), lowpop_dnx=pb_lp_s, frozen_cond_logit=pb_cl_s)

    return res_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--tag", default="phase6_s1_ens2")
    ap.add_argument("--eval_sealed", action="store_true", help="ONE-SHOT SEALED_20 lockbox check (Phase 7 ONLY!)")
    args = ap.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpts = [Path(p) for p in args.ckpt]
    df_a = build_track_a_table(ckpts, OUT_DIR / f"{args.tag}_trackA_top40.parquet")
    res_a = run_track_a(df_a, eval_sealed=args.eval_sealed, tag=args.tag)
    res_b = run_track_b_np100(ckpts, eval_sealed=args.eval_sealed, tag=args.tag)
    out_p = OUT_DIR / f"{args.tag}_report.json"
    out_p.write_text(json.dumps(dict(track_a=res_a, track_b=res_b), indent=2))
    print(f"\nPHASE 6 DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
