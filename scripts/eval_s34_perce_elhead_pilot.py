#!/usr/bin/env python3
"""
Track 2A (#4/#5 + el_head): Zero-Fit GPU Pilot on Per-CE Unmerged Scoring,
Dual-Polarity Adjudication, CE-Trajectory Consistency, and FREE `DreamsNX el_head`!

Evaluates simultaneously on:
  1. World 2 (`np246_base_fp25` + `np246` Top-100 Recall@25)
  2. World 3 (`CV5.0`, n=1,101 zero-leakage slates)

Measures:
  - Production parity baselines: D2 (`0.5*(single+merged)`), DNX (`merged` ONLY)
  - New zero-extra-backbone signals (all from the EXACT SAME single DreamsFP-D2 forward pass!):
      * `dnx_single_mean`: DNX on every individual spectrum embedding (currently unused!)
      * `dnx_hybrid`: `0.5*(dnx_single_mean + dnx_merged)`
      * `dnx_ce_bal` / `d2_ce_bal`: balanced across `(polarity, CE_bin)` groups (<=25, 26..45, >45, unk)
      * `dnx_pol_bal` / `d2_pol_bal`: balanced 50/50 pos vs neg on dual-polarity mols
      * `dnx_ce_lcb` / `d2_ce_lcb`: `mean_ce - lam * std_ce` (penalizes single-CE spikes!)
      * `dnx_dual_min`: on dual mols, adds harmonic/min z-agreement between pos & neg!
      * `el_head_neg_l1` / `el_head_neg_sl1`: FREE element-count match from `DreamsNX.el_head`!
      * `d2_dnx_perce_combo`: clean zero-fit combination vs production `d2 + 0.5*dnx`!
  - Strict matched-spectrum shuffle negative control (`shuf_spec`).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.bench_dreams_np_and_dnx_vs_8p import build_fp10226_cache
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from src.wave10_pubchem_d2_dnx import (
    ELEMS,
    EXPECTED_D2_SHA256,
    EXPECTED_DNX_SEED42_SHA256,
    EXPECTED_DNX_SEED1337_SHA256,
    _isolated_v4_casmi,
    load_dreams_nx_adapter,
)

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
DNX_42 = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_1337 = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"
OUT_JSON = ROOT / "experiments/s34_research/track2a_perce_elhead_pilot.json"

FORM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
ELEM_IDX = {e: i for i, e in enumerate(ELEMS)}


def formula_to_elem_vec(formula: str) -> np.ndarray:
    v = np.zeros(len(ELEMS), dtype=np.float32)
    if not formula:
        return v
    for el, cnt in FORM_RE.findall(str(formula)):
        idx = ELEM_IDX.get(el)
        if idx is not None:
            v[idx] += float(int(cnt) if cnt else 1)
    return v


def ce_to_bin(ce_val) -> str:
    if ce_val is None or not np.isfinite(ce_val) or ce_val <= 0:
        return "unk"
    if ce_val <= 25.0:
        return "low"
    if ce_val <= 48.0:
        return "mid"
    return "high"


def znorm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = float(x.std())
    return (x - float(x.mean())) / (s if s > 1e-9 else 1.0)


def mrr_from_scores(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    for rank, idx in enumerate(order):
        if labels[idx] == 1:
            return 1.0 / (rank + 1)
    return 0.0


def parse_ce(ce_v):
    if isinstance(ce_v, (list, tuple, np.ndarray)):
        arr = [float(x) for x in ce_v if x is not None and np.isfinite(x)]
        return (float(np.mean(arr)) if arr else None), (len(arr) if arr else 1)
    if ce_v is not None and np.isfinite(ce_v):
        return float(ce_v), 1
    return None, 1


def load_np246_and_cv50_spectra():
    t0 = time.time()
    # Target keys
    np100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    np_mids = sorted(np100["molecule_id"].astype(str).unique().tolist())

    s50 = pd.read_parquet(CV50_SLATES)
    cv50_mids = sorted(s50["molecule_id"].astype(str).unique().tolist())
    d2_sp = pd.read_parquet(ROOT / "experiments/public-intel/d2/cache/split.parquet")
    ho = d2_sp[d2_sp["fold"] != "train"].copy()
    ho["key"] = ho["key"].astype(str)
    ho["inchikey14"] = ho["inchikey14"].astype(str)
    ik_to_cv50 = {}
    cv50_fold = {}
    cv50_set = set(cv50_mids)
    for r in ho.itertuples(index=False):
        if r.key in cv50_set:
            ik_to_cv50[r.inchikey14] = r.key
            ik_to_cv50[r.key] = r.key
            cv50_fold[r.key] = r.fold

    print(f"[load] Reading input/train.parquet for np246 ({len(np_mids)}) & CV5.0 ({len(cv50_mids)})...", flush=True)
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "ingest_lib", "inchikey14", "normalized_smiles", "ms2_mzs",
            "ms2_normalized_intensities", "precursor_mz", "adduct",
            "ionization_mode", "collision_energy_ev",
        ],
    )

    # 1) np246 spectra (enveda-np-examples joined by official chem.score_key)
    enp = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem
        uniq_smis = sorted(enp["normalized_smiles"].dropna().astype(str).unique().tolist())
        smi2sk = {s: str(chem.score_key(s)) for s in uniq_smis}
    enp["sk"] = enp["normalized_smiles"].astype(str).map(smi2sk)
    enp = enp[enp["sk"].isin(set(np_mids))].copy()

    np_specs = {}
    for mid, g in enp.groupby("sk", sort=True):
        lst = []
        for r in g.itertuples(index=False):
            mode = 1 if str(r.ionization_mode or "positive").lower().startswith("pos") else -1
            ce_m, ce_n = parse_ce(r.collision_energy_ev)
            lst.append(dict(
                mz=np.asarray(r.ms2_mzs, dtype=np.float64),
                it=np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                prec=float(r.precursor_mz),
                adduct=str(r.adduct or ""),
                mode=mode, ce=ce_m, ce_n=ce_n,
            ))
        lst.sort(key=lambda x: (-x["mode"], x["adduct"], x["ce"] if x["ce"] is not None else -1.0, -len(x["mz"])))
        np_specs[mid] = lst[:16]

    # 2) CV5.0 spectra (identical logic to build_cv50_ruler.py)
    tr["ik"] = tr["inchikey14"].astype(str)
    sub50 = tr[tr["ik"].isin(set(ik_to_cv50.keys()))].copy()
    sub50["cv_key"] = sub50["ik"].map(ik_to_cv50)
    cv50_specs = {}
    for mid, g in sub50.groupby("cv_key", sort=True):
        fold = cv50_fold.get(mid, "")
        libs = sorted(set(g["ingest_lib"].astype(str)))
        e180_only = (libs == ["enveda-180"])
        if fold != "syn" and not e180_only:
            g_use = g[g["ingest_lib"].astype(str) != "enveda-180"]
            if len(g_use) == 0:
                g_use = g
        else:
            g_use = g
        lst = []
        for r in g_use.itertuples(index=False):
            mode = 1 if str(r.ionization_mode or "positive").lower().startswith("pos") else -1
            ce_m, ce_n = parse_ce(r.collision_energy_ev)
            lst.append(dict(
                mz=np.asarray(r.ms2_mzs, dtype=np.float64),
                it=np.asarray(r.ms2_normalized_intensities, dtype=np.float64),
                prec=float(r.precursor_mz),
                adduct=str(r.adduct or ""),
                mode=mode, ce=ce_m, ce_n=ce_n,
            ))
        lst.sort(key=lambda x: (-x["mode"], x["adduct"], x["ce"] if x["ce"] is not None else -1.0, -len(x["mz"])))
        cv50_specs[mid] = lst[:16]

    print(f"[load] Loaded np246={len(np_specs)} mols, cv50={len(cv50_specs)} mols in {time.time()-t0:.1f}s", flush=True)
    return np100, s50, np_specs, cv50_specs


@torch.inference_mode()
def run_d2_dnx_per_spectrum(specs_by_mid: dict[str, list[dict]], device: str = "cuda"):
    """ONE forward pass of DreamsFP-D2 returning BOTH single-spec and merged-pol logits + 2048d embs,
    then BOTH DreamsNX adapters returning per-spec & merged 512d spec embeddings + 10d el_head predictions!"""
    t0 = time.time()
    mids = sorted(specs_by_mid.keys())
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem, dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra

        model = dm.load_dreams_fp(str(D2_PT), device=device)
        model.eval()
        n_peaks = int(getattr(model, "n_peaks", 100))

        items_s, meta_s = [], []
        items_m, meta_m = [], []
        for mi, mid in enumerate(mids):
            specs = specs_by_mid[mid]
            for s in specs:
                pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"], n_peaks)
                ce_v = s.get("ce")
                ce_ok = ce_v is not None and np.isfinite(ce_v)
                items_s.append(dict(
                    mz=pm, it=pi, prec=float(s["prec"]),
                    adduct_ix=int(chem.adduct_index(s["adduct"])),
                    ce=float(ce_v) if ce_ok else 0.0,
                    ce_known=1.0 if ce_ok else 0.0,
                    n_merged=min(max(1, int(s.get("ce_n", 1))), 8),
                    mode=float(s["mode"]),
                ))
                meta_s.append((mi, int(s["mode"]), ce_to_bin(ce_v), str(s["adduct"])))

            for md in (1, -1):
                grp = [s for s in specs if int(s["mode"]) == md]
                if not grp:
                    continue
                mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
                prec = float(np.median([s["prec"] for s in grp]))
                pm, pi = fpnet.prep_peaks(mm, ii, prec, n_peaks)
                ces = [float(s["ce"]) for s in grp if s.get("ce") is not None and np.isfinite(s["ce"])]
                ads = [s["adduct"] for s in grp]
                ad_top = max(set(ads), key=ads.count)
                items_m.append(dict(
                    mz=pm, it=pi, prec=prec,
                    adduct_ix=int(chem.adduct_index(ad_top)),
                    ce=float(np.mean(ces)) if ces else 0.0,
                    ce_known=1.0 if ces else 0.0,
                    n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8),
                    mode=float(md),
                ))
                meta_m.append((mi, md))

        def run_batch(items):
            Z_all, E_all = [], []
            bs = 128
            for i in range(0, len(items), bs):
                inp = fpnet.collate(items[i:i + bs], device)
                # Pure FP32 for exact determinism
                z, _, e = model(*inp, return_emb=True)
                Z_all.append(z.float().cpu().numpy())
                E_all.append(e.float().cpu().numpy())
            return np.concatenate(Z_all, axis=0), np.concatenate(E_all, axis=0)

        Zs, Es = run_batch(items_s)
        Zm, Em = run_batch(items_m)
        del model
        torch.cuda.empty_cache()

    # Load 2-seed DreamsNX adapters and encode BOTH Es and Em
    a42, _ = load_dreams_nx_adapter(DNX_42, device=device, expected_sha=EXPECTED_DNX_SEED42_SHA256)
    a1337, _ = load_dreams_nx_adapter(DNX_1337, device=device, expected_sha=EXPECTED_DNX_SEED1337_SHA256)

    def encode_nx(E_np):
        s42_l, e42_l, s13_l, e13_l = [], [], [], []
        bs = 512
        for i in range(0, len(E_np), bs):
            t = torch.from_numpy(E_np[i:i + bs]).to(device=device, dtype=torch.float32)
            s1, el1 = a42.encode_spec(t)
            s2, el2 = a1337.encode_spec(t)
            s42_l.append(s1.cpu().numpy()); e42_l.append(el1.cpu().numpy())
            s13_l.append(s2.cpu().numpy()); e13_l.append(el2.cpu().numpy())
        return (
            np.concatenate(s42_l, axis=0),
            np.concatenate(s13_l, axis=0),
            0.5 * (np.concatenate(e42_l, axis=0) + np.concatenate(e13_l, axis=0)),
        )

    Ns42_s, Ns13_s, El_s = encode_nx(Es)
    Ns42_m, Ns13_m, El_m = encode_nx(Em)
    print(f"[GPU] Forward pass done: single={len(items_s)}, merged={len(items_m)} in {time.time()-t0:.1f}s", flush=True)

    # Group per mid
    by_mid = {mid: {"s_idx": [], "s_meta": [], "m_idx": [], "m_pol": []} for mid in mids}
    for gi, (mi, md, ceb, ad) in enumerate(meta_s):
        by_mid[mids[mi]]["s_idx"].append(gi)
        by_mid[mids[mi]]["s_meta"].append((md, ceb, ad))
    for gi, (mi, md) in enumerate(meta_m):
        by_mid[mids[mi]]["m_idx"].append(gi)
        by_mid[mids[mi]]["m_pol"].append(md)

    return dict(
        mids=mids, by_mid=by_mid,
        Zs=Zs, Zm=Zm,
        Ns42_s=Ns42_s, Ns13_s=Ns13_s, El_s=El_s,
        Ns42_m=Ns42_m, Ns13_m=Ns13_m, El_m=El_m,
        a42=a42, a1337=a1337,
    )


@torch.inference_mode()
def evaluate_panel(name: str, df_slates: pd.DataFrame, res_gpu: dict, label_col: str, device: str = "cuda", topk_recall: bool = False):
    t0 = time.time()
    mids = sorted(set(df_slates["molecule_id"].astype(str)) & set(res_gpu["mids"]))
    uniq_smis = sorted(df_slates["smiles"].dropna().astype(str).unique().tolist())

    # Build 10226-bit FP cache & DreamsNX mol embeddings (unpack bit-packed uint8 -> float32)
    fp_cache = build_fp10226_cache(uniq_smis)
    valid_smis = [s for s in uniq_smis if s in fp_cache]
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    X_raw = np.stack([fp_cache[s] for s in valid_smis], axis=0)
    if X_raw.dtype == np.uint8 and X_raw.shape[1] != 10226:
        X_fp = np.unpackbits(X_raw, axis=1)[:, :10226].astype(np.float32)
    else:
        X_fp = X_raw.astype(np.float32)

    a42, a1337 = res_gpu["a42"], res_gpu["a1337"]
    m42_l, m13_l = [], []
    bs = 1024
    for i in range(0, len(X_fp), bs):
        t = torch.from_numpy(X_fp[i:i + bs]).to(device=device, dtype=torch.float32)
        m42_l.append(a42.encode_mol(t).cpu().numpy())
        m13_l.append(a1337.encode_mol(t).cpu().numpy())
    M42 = np.concatenate(m42_l, axis=0)
    M13 = np.concatenate(m13_l, axis=0)

    # Precompute element vectors for unique formulas
    uniq_forms = df_slates["formula"].dropna().astype(str).unique().tolist()
    form_vec = {f: formula_to_elem_vec(f) for f in uniq_forms}

    # Log-sigmoid helper for D2 LL: sum_b [y_b * log(sig(z_b)) + (1-y_b) * log(sig(-z_b))]
    # = z @ y - sum(softplus(z)) = z @ y + const(z) => up to per-spectrum constant, LL(z, y) = z @ y + sum(log_sig(-z))!
    # Wait: for multi-spectrum comparison across candidates for the SAME spectrum, sum(log_sig(-z)) is constant per spectrum,
    # HOWEVER across spectra of different CEs, let's compute EXACT bernoulli LL so scales match!
    def exact_d2_ll(Z_mat: np.ndarray, FP_cand: np.ndarray) -> np.ndarray:
        # Z_mat: (S, 10226), FP_cand: (C, 10226) -> returns (S, C)
        # log(sig(z)) = -log1p(exp(-z)), log(sig(-z)) = -log1p(exp(z))
        # y*log(sig(z)) + (1-y)*log(sig(-z)) = y*z - softplus(z)
        sp = np.logaddexp(0.0, Z_mat).sum(axis=1, keepdims=True)  # (S, 1)
        return (Z_mat @ FP_cand.T) - sp

    # Group slates by mid
    groups = {str(k): g for k, g in df_slates.groupby("molecule_id", sort=False)}
    rng = np.random.default_rng(42)
    shuf_perm = rng.permutation(len(mids))

    method_mrrs = defaultdict(list)
    slice_mrrs = defaultdict(lambda: defaultdict(list))
    top25_recalls = defaultdict(int)
    n_mols = 0
    n_has_truth = 0
    el_formula_acc_m = []
    el_formula_acc_s = []

    for mi_pos, mid in enumerate(mids):
        g = groups[mid]
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g[label_col].to_numpy(np.int64)
        c_idx = [smi_to_idx.get(s, -1) for s in smis]
        if any(i < 0 for i in c_idx) or len(smis) < 2:
            continue
        n_mols += 1
        has_t = int(lbls.sum() > 0)
        n_has_truth += has_t

        FP_c = X_fp[c_idx]
        M42_c = M42[c_idx]
        M13_c = M13[c_idx]
        EL_c = np.stack([form_vec.get(f, np.zeros(len(ELEMS), np.float32)) for f in fms], axis=0)

        info = res_gpu["by_mid"][mid]
        s_idx = info["s_idx"]
        s_meta = info["s_meta"]
        m_idx = info["m_idx"]
        m_pol = info["m_pol"]

        # Polarity & CE slice tags
        pol_set = set(m_pol)
        pol_tag = "dual" if len(pol_set) == 2 else ("pos_only" if 1 in pol_set else "neg_only")
        ce_bins_uniq = set(ceb for _, ceb, _ in s_meta if ceb != "unk")
        ce_tag = "multi_ce" if len(ce_bins_uniq) >= 2 else "single_ce"
        same_fm_tag = "same_fm" if len(set(fms)) == 1 else "mixed_fm"

        # 1) D2 per-spectrum & merged LL
        d2_s_mat = exact_d2_ll(res_gpu["Zs"][s_idx], FP_c)  # (S, C)
        d2_m_mat = exact_d2_ll(res_gpu["Zm"][m_idx], FP_c)  # (P, C)
        d2_prod = 0.5 * (d2_s_mat.mean(axis=0) + d2_m_mat.mean(axis=0))
        d2_single_mean = d2_s_mat.mean(axis=0)
        d2_merged_mean = d2_m_mat.mean(axis=0)

        # 2) DNX per-spectrum & merged cosine
        dnx_s_mat = 0.5 * (res_gpu["Ns42_s"][s_idx] @ M42_c.T + res_gpu["Ns13_s"][s_idx] @ M13_c.T)  # (S, C)
        dnx_m_mat = 0.5 * (res_gpu["Ns42_m"][m_idx] @ M42_c.T + res_gpu["Ns13_m"][m_idx] @ M13_c.T)  # (P, C)
        dnx_prod = dnx_m_mat.mean(axis=0)
        dnx_single_mean = dnx_s_mat.mean(axis=0)
        dnx_hybrid = 0.5 * (dnx_prod + dnx_single_mean)

        # 3) CE-bin balanced averaging: group by (pol, ce_bin) first so duplicate scans don't double-vote!
        grp_map = defaultdict(list)
        for li, (md, ceb, _) in enumerate(s_meta):
            grp_map[(md, ceb)].append(li)
        d2_ce_vecs = np.stack([d2_s_mat[idxs].mean(axis=0) for idxs in grp_map.values()], axis=0)
        dnx_ce_vecs = np.stack([dnx_s_mat[idxs].mean(axis=0) for idxs in grp_map.values()], axis=0)
        d2_ce_bal = d2_ce_vecs.mean(axis=0)
        dnx_ce_bal = dnx_ce_vecs.mean(axis=0)

        # 4) Z-scored per-(pol, ce_bin) averaging (acquisition-normalized voting: swx7ppj / cdx #4!)
        d2_ce_z_vecs = np.stack([znorm(v) for v in d2_ce_vecs], axis=0)
        dnx_ce_z_vecs = np.stack([znorm(v) for v in dnx_ce_vecs], axis=0)
        d2_ce_z_mean = d2_ce_z_vecs.mean(axis=0)
        dnx_ce_z_mean = dnx_ce_z_vecs.mean(axis=0)

        # 5) CE-trajectory consistency LCB: reward candidates that hold up across ALL CE bins (penalize high std across CEs!)
        d2_ce_lcb025 = d2_ce_z_mean - 0.25 * d2_ce_z_vecs.std(axis=0)
        dnx_ce_lcb025 = dnx_ce_z_mean - 0.25 * dnx_ce_z_vecs.std(axis=0)
        # Softmax / log-sum-exp across CE bins (captures best-CE matching!)
        dnx_ce_max = dnx_ce_z_vecs.max(axis=0)
        dnx_ce_lse = np.log(np.mean(np.exp(2.0 * dnx_ce_z_vecs), axis=0)) / 2.0

        # 6) Dual-polarity balanced & cross-polarity consistency (cdx #5)
        if len(m_idx) == 2:
            # pos & neg merged + single
            pos_s = [li for li, (md, _, _) in enumerate(s_meta) if md == 1]
            neg_s = [li for li, (md, _, _) in enumerate(s_meta) if md == -1]
            dnx_pos = 0.5 * (znorm(dnx_m_mat[m_pol.index(1)]) + znorm(dnx_s_mat[pos_s].mean(axis=0)))
            dnx_neg = 0.5 * (znorm(dnx_m_mat[m_pol.index(-1)]) + znorm(dnx_s_mat[neg_s].mean(axis=0)))
            dnx_dual_agree = 0.5 * (dnx_pos + dnx_neg) + 0.20 * np.minimum(dnx_pos, dnx_neg)
            d2_pos = 0.5 * (znorm(d2_m_mat[m_pol.index(1)]) + znorm(d2_s_mat[pos_s].mean(axis=0)))
            d2_neg = 0.5 * (znorm(d2_m_mat[m_pol.index(-1)]) + znorm(d2_s_mat[neg_s].mean(axis=0)))
            d2_dual_agree = 0.5 * (d2_pos + d2_neg) + 0.20 * np.minimum(d2_pos, d2_neg)
        else:
            dnx_dual_agree = znorm(dnx_hybrid)
            d2_dual_agree = znorm(d2_prod)

        # 7) FREE `el_head` element-composition log-likelihood!
        el_pred_m = res_gpu["El_m"][m_idx].mean(axis=0)  # (10,)
        el_pred_s = res_gpu["El_s"][s_idx].mean(axis=0)  # (10,)
        el_pred_hyb = 0.5 * (el_pred_m + el_pred_s)
        el_neg_l1_m = -np.abs(EL_c - el_pred_m[None, :]).sum(axis=1)
        el_neg_l1_hyb = -np.abs(EL_c - el_pred_hyb[None, :]).sum(axis=1)
        # SmoothL1 (Huber beta=1.0)
        diff_el = np.abs(EL_c - el_pred_hyb[None, :])
        el_neg_sl1 = -np.where(diff_el < 1.0, 0.5 * diff_el**2, diff_el - 0.5).sum(axis=1)
        if has_t and len(set(fms)) > 1:
            t_idx = int(np.argmax(lbls))
            el_formula_acc_m.append(float(fms[int(np.argmax(el_neg_l1_m))] == fms[t_idx]))
            el_formula_acc_s.append(float(fms[int(np.argmax(el_neg_l1_hyb))] == fms[t_idx]))

        # 8) Production blend vs upgraded blends!
        prod_blend = znorm(d2_prod) + 0.50 * znorm(dnx_prod)
        # Replace DNX(merged) with DNX(hybrid = 0.5*single + 0.5*merged)
        up_dnx_hyb = znorm(d2_prod) + 0.50 * znorm(dnx_hybrid)
        # Replace both with CE-bin z-averaged + merged
        d2_hyb_ce = 0.5 * znorm(d2_merged_mean) + 0.5 * d2_ce_z_mean
        dnx_hyb_ce = 0.5 * znorm(dnx_prod) + 0.5 * dnx_ce_z_mean
        up_ce_bal = znorm(d2_hyb_ce) + 0.50 * znorm(dnx_hyb_ce)
        up_ce_lcb = znorm(0.5 * znorm(d2_merged_mean) + 0.5 * d2_ce_lcb025) + 0.50 * znorm(0.5 * znorm(dnx_prod) + 0.5 * dnx_ce_lcb025)
        up_dual = znorm(d2_dual_agree) + 0.50 * znorm(dnx_dual_agree)
        # Add FREE el_head (small calibrated weights 0.05 / 0.10 / 0.15)
        up_prod_el05 = prod_blend + 0.05 * znorm(el_neg_sl1)
        up_prod_el10 = prod_blend + 0.10 * znorm(el_neg_sl1)
        up_prod_el15 = prod_blend + 0.15 * znorm(el_neg_sl1)
        up_full = znorm(d2_hyb_ce) + 0.50 * znorm(dnx_hyb_ce) + 0.08 * znorm(el_neg_sl1)
        up_full_dual = 0.5 * up_ce_bal + 0.5 * up_dual + 0.08 * znorm(el_neg_sl1)

        # 9) Matched-spectrum shuffle negative control
        sh_mid = mids[shuf_perm[mi_pos]]
        sh_info = res_gpu["by_mid"][sh_mid]
        sh_dnx_s = 0.5 * (res_gpu["Ns42_s"][sh_info["s_idx"]] @ M42_c.T + res_gpu["Ns13_s"][sh_info["s_idx"]] @ M13_c.T).mean(axis=0)
        sh_el = -np.abs(EL_c - res_gpu["El_s"][sh_info["s_idx"]].mean(axis=0)[None, :]).sum(axis=1)
        ctrl_shuf_dnx = znorm(d2_prod) + 0.50 * znorm(0.5 * dnx_prod + 0.5 * sh_dnx_s)
        ctrl_shuf_el = prod_blend + 0.10 * znorm(sh_el)

        scores_dict = {
            "01_d2_prod": d2_prod,
            "02_d2_single_mean": d2_single_mean,
            "03_d2_merged_mean": d2_merged_mean,
            "04_d2_ce_bal": d2_ce_bal,
            "05_d2_ce_z_mean": d2_ce_z_mean,
            "06_d2_hyb_ce": d2_hyb_ce,
            "07_d2_ce_lcb025": d2_ce_lcb025,
            "11_dnx_prod_merged": dnx_prod,
            "12_dnx_single_mean": dnx_single_mean,
            "13_dnx_hybrid_50_50": dnx_hybrid,
            "14_dnx_ce_bal": dnx_ce_bal,
            "15_dnx_ce_z_mean": dnx_ce_z_mean,
            "16_dnx_hyb_ce": dnx_hyb_ce,
            "17_dnx_ce_lcb025": dnx_ce_lcb025,
            "18_dnx_ce_max": dnx_ce_max,
            "19_dnx_ce_lse": dnx_ce_lse,
            "20_dnx_dual_agree": dnx_dual_agree,
            "21_el_head_neg_l1_m": el_neg_l1_m,
            "22_el_head_neg_sl1": el_neg_sl1,
            "30_PROD_d2_05dnx": prod_blend,
            "31_UP_dnx_hybrid": up_dnx_hyb,
            "32_UP_ce_bal": up_ce_bal,
            "33_UP_ce_lcb": up_ce_lcb,
            "34_UP_dual_agree": up_dual,
            "35_UP_prod_el05": up_prod_el05,
            "36_UP_prod_el10": up_prod_el10,
            "37_UP_prod_el15": up_prod_el15,
            "38_UP_full_ce_el08": up_full,
            "39_UP_full_ce_dual_el08": up_full_dual,
            "90_CTRL_shuf_dnx": ctrl_shuf_dnx,
            "91_CTRL_shuf_el10": ctrl_shuf_el,
        }

        for k, sc in scores_dict.items():
            m = mrr_from_scores(sc, lbls)
            method_mrrs[k].append(m)
            for tag in (pol_tag, ce_tag, same_fm_tag):
                slice_mrrs[k][tag].append(m)
            if topk_recall and has_t:
                order = np.argsort(-sc, kind="stable")[:25]
                if lbls[order].sum() > 0:
                    top25_recalls[k] += 1

    # Summarize
    base_d2 = float(np.mean(method_mrrs["01_d2_prod"]))
    base_dnx = float(np.mean(method_mrrs["11_dnx_prod_merged"]))
    base_blend = float(np.mean(method_mrrs["30_PROD_d2_05dnx"]))

    print(f"\n================ [{name}] n={n_mols} (truths={n_has_truth}) | elapsed={time.time()-t0:.1f}s ================", flush=True)
    summary = {}
    for k in sorted(method_mrrs.keys()):
        arr = np.asarray(method_mrrs[k], dtype=np.float64)
        mu = float(arr.mean())
        ref = base_d2 if k.startswith("0") else (base_dnx if k.startswith("1") or k.startswith("20") else base_blend)
        diff = mu - ref
        sl = {t: round(float(np.mean(v)), 5) for t, v in slice_mrrs[k].items()}
        rec = int(top25_recalls[k]) if topk_recall else None
        summary[k] = {"mrr": round(mu, 5), "delta_vs_ref": round(diff, 5), "slices": sl}
        if topk_recall:
            summary[k]["r25_hits"] = rec
        rec_s = f" | R@25={rec}" if topk_recall else ""
        print(
            f"  {k:24s} | MRR={mu:.5f} ({diff:+.5f}){rec_s} | "
            f"dual={sl.get('dual',0):.4f} pos={sl.get('pos_only',0):.4f} neg={sl.get('neg_only',0):.4f} "
            f"mce={sl.get('multi_ce',0):.4f} sfm={sl.get('same_fm',0):.4f}",
            flush=True,
        )
    if el_formula_acc_m:
        print(f"  [el_head top-1 formula acc on mixed_fm] merged={np.mean(el_formula_acc_m):.4f}, hybrid={np.mean(el_formula_acc_s):.4f} (n={len(el_formula_acc_m)})")
    return {
        "n_mols": n_mols,
        "n_has_truth": n_has_truth,
        "el_formula_acc_merged": round(float(np.mean(el_formula_acc_m)), 4) if el_formula_acc_m else None,
        "el_formula_acc_hybrid": round(float(np.mean(el_formula_acc_s)), 4) if el_formula_acc_s else None,
        "methods": summary,
    }


def main():
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    np100, s50, np_specs, cv50_specs = load_np246_and_cv50_spectra()

    all_specs = {}
    all_specs.update({f"NP::{k}": v for k, v in np_specs.items()})
    all_specs.update({f"CV::{k}": v for k, v in cv50_specs.items()})
    res_gpu = run_d2_dnx_per_spectrum(all_specs, device="cuda")

    # Remap prefixes for clean panel eval
    def strip_prefix(res, pref):
        bm = {k[len(pref):]: v for k, v in res["by_mid"].items() if k.startswith(pref)}
        out = dict(res)
        out["by_mid"] = bm
        out["mids"] = sorted(bm.keys())
        return out

    res_np = strip_prefix(res_gpu, "NP::")
    res_cv = strip_prefix(res_gpu, "CV::")

    np25 = np100[np100["fpnet_rank"] <= 25].copy()
    out = {
        "np246_top25": evaluate_panel("np246_base_fp25 (Top-25)", np25, res_np, "is_truth", topk_recall=False),
        "np246_top100": evaluate_panel("np246_full_Top100 (Recall@25 & MRR)", np100, res_np, "is_truth", topk_recall=True),
        "cv50_top25": evaluate_panel("CV5.0 (n=1101, Zero-Leakage)", s50, res_cv, "label", topk_recall=False),
    }

    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
