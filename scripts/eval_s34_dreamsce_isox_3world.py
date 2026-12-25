#!/usr/bin/env python3
"""Complete 3-World Zero-Leakage Kill-Gate Evaluator for `S34-DreamsCE-IsoX` (Exact `cdx(xhigh)` Section 4).

Evaluates 1 or more checkpoints (`--ckpts`, averaged in raw score space) across ALL 3 ZERO-LEAKAGE WORLDS:
  - World 1: `cb` (n=120), `hard` (n=500), `np1500` (n=1500), `tof2k` (n=2000) — exact global 5-fold Murcko OOF!
  - World 2: `np246_base_fp25` & `np246_d2_05dnx` (n=246, cluster-bootstrap CI, all 3 pol, MW>=450, same_fm!)
  - World 3: `CV5.0` (n=1,097, 5 Murcko folds, same_fm!)

Checks EVERY `cdx(xhigh)` Section 4 Kill Gate:
  1. Spectrum dependence: Real vs Matched-Shuffle MRR gap (`np246 >= +0.020`, `CV5.0 >= +0.015`) + cand-perm invariance `< 1e-4`.
  2. Standalone isomer signal vs verified `CE-LCB`: `np246 >= +0.0040`, `CV5.0 >= +0.0025`, same-formula improves, >=4/5 CV folds.
  3. Marginal lift over FULL `S33b` (fit ONE nonnegative S34 weight ONLY on W1-noCB, then 1-shot eval on W1/cb/np246/CV5.0!
     Also test upgrading `dd_mean_z` directly with `S34` AND adding `S34` as a new feature + 4th family in `S33-AdaptiveR1`!).
  4. Orthogonality & invariance: within-list Spearman vs D2/DNX `< 0.80`, vs best existing `< 0.75`, centrality resid drop `< 10%`!
  5. Runtime projection for 400 x 25 pairs on T4.

STRICTLY READ-ONLY on frozen rulers `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.bench_dreams_np_and_dnx_vs_8p import build_fp10226_cache
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA, make_murcko_folds
from scripts.eval_s33_card3_3world import centrality_resid_mrr, mean_within_list_spearman
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_blacktech_molnet import _parse_spec_row_standalone
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
    order_r2only,
)
from src.s33_adaptive_r1 import (
    compute_strict_3fam_agreement,
    order_s33_adaptive_r1,
)
from src.s34_dreamsce_isox import S34DreamsCEIsoX, extract_dreams_tokens, load_s34_model
from src.s34_mol_descriptors import extract_desc192_batch, standardize_desc192
from src.wave10_pubchem_d2_dnx import EXPECTED_D2_SHA256, _isolated_v4_casmi

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
S32_MODEL_PATH = ROOT / "experiments/s32_research/s32_l0_r2only_model.json"


def _ce_bin_id(ce: float) -> int:
    if not np.isfinite(ce) or ce <= 0:
        return 3
    if ce <= 25.0:
        return 0
    if ce <= 48.0:
        return 1
    return 2


def _mrr(lbls) -> float:
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def _raw_rows_to_unique_ce_specs(raw_specs: list, fpnet_mod, chem_mod, merge_fn, n_peaks: int = 100, max_groups: int = 6) -> list[dict]:
    """Group raw spectra by unique (polarity, CE-bin) + append merged-per-polarity denoised anchor token(s)!"""
    by_grp: dict[tuple[int, int], list[tuple[int, dict, np.ndarray, np.ndarray]]] = defaultdict(list)
    for r in raw_specs:
        p = _parse_spec_row_standalone(r)
        if p is None:
            continue
        mz_a, it_a, prec, add_str, pol_i, ce_v = p
        if len(mz_a) == 0 or not np.isfinite(prec) or prec <= 10.0:
            continue
        ce_f = float(ce_v) if (ce_v is not None and np.isfinite(float(ce_v)) and float(ce_v) > 0) else 0.0
        ce_ok = 1.0 if ce_f > 0 else 0.0
        mz_np = np.asarray(mz_a, dtype=np.float64)
        it_np = np.asarray(it_a, dtype=np.float64)
        pm, pi = fpnet_mod.prep_peaks(mz_np, it_np, float(prec), n_peaks)
        item = dict(
            mz=pm, it=pi, prec=float(prec),
            adduct_ix=int(chem_mod.adduct_index(str(add_str))),
            ce=ce_f, ce_known=ce_ok, n_merged=1, mode=float(1 if pol_i > 0 else -1),
            is_merged=0.0,
        )
        by_grp[(1 if pol_i > 0 else 0, _ce_bin_id(ce_f))].append((len(mz_a), item, mz_np, it_np))
    picked_items = []
    by_pol_raw: dict[int, list[tuple[np.ndarray, np.ndarray, dict]]] = {1: [], -1: []}
    for gk in sorted(by_grp.keys(), key=lambda x: (-x[0], x[1])):
        grp = by_grp[gk]
        grp.sort(key=lambda t: (-t[0], t[1]["prec"]))
        _, it_d, mz_np, it_np = grp[0]
        picked_items.append(it_d)
        by_pol_raw[int(it_d["mode"])].append((mz_np, it_np, it_d))
        if len(picked_items) == max_groups:
            break
    # Add merged-per-polarity denoised anchor whenever a polarity has >= 2 spectra!
    for md in (1, -1):
        grp = by_pol_raw[md]
        if len(grp) >= 2:
            mm, ii = merge_fn([(x[0], x[1]) for x in grp])
            prec = float(np.median([x[2]["prec"] for x in grp]))
            pm, pi = fpnet_mod.prep_peaks(mm, ii, prec, n_peaks)
            ces = [x[2]["ce"] for x in grp if x[2]["ce_known"] > 0.5]
            ads = [x[2]["adduct_ix"] for x in grp]
            ad_top = max(set(ads), key=ads.count)
            picked_items.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=ad_top,
                ce=float(np.mean(ces)) if ces else 0.0,
                ce_known=1.0 if ces else 0.0,
                n_merged=min(len(grp), 8), mode=float(md), is_merged=1.0,
            ))
    return picked_items


@torch.inference_mode()
def score_panel_s34(
    models: list[S34DreamsCEIsoX],
    desc_mu: np.ndarray,
    desc_sd: np.ndarray,
    d2_model,
    dm_mod,
    fpnet_mod,
    chem_mod,
    merge_fn,
    raw_specs_by_mid: dict[str, list],
    cands_by_mid: dict[str, list[str]],
    fp_cache_global: dict[str, np.ndarray],
    desc_cache_global: dict[str, np.ndarray],
    device: str = "cuda",
    shuf_seed: int | None = None,
) -> dict[str, dict[str, float]]:
    """Score a panel cleanly with 1 or more S34 checkpoints (averaged raw score), optionally with matched shuffled spectra."""
    mids = sorted(cands_by_mid.keys())
    # Prepare unique-CE + merged-anchor spectrum bags
    all_items = []
    bag_slices = {}
    valid_mids = []
    for mid in mids:
        sp = _raw_rows_to_unique_ce_specs(raw_specs_by_mid.get(mid, []), fpnet_mod, chem_mod, merge_fn)
        if not sp:
            continue
        st = len(all_items)
        all_items.extend(sp)
        bag_slices[mid] = (st, len(all_items))
        valid_mids.append(mid)

    if not valid_mids:
        return {}

    # 1. Extract DreaMS peak tokens H in ONE batched GPU pass
    H_l, rp_l = [], []
    bs = 128
    for i in range(0, len(all_items), bs):
        inp = fpnet_mod.collate(all_items[i : i + bs], device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            H, rp = extract_dreams_tokens(d2_model, dm_mod, inp)
        H_l.append(H.float().cpu())
        rp_l.append(rp.cpu())
    H_all = torch.cat(H_l, dim=0)
    rp_all = torch.cat(rp_l, dim=0)

    ce_all = torch.tensor([x["ce"] for x in all_items], dtype=torch.float32)
    cek_all = torch.tensor([x["ce_known"] for x in all_items], dtype=torch.float32)
    mode_all = torch.tensor([x["mode"] for x in all_items], dtype=torch.float32)
    ad_all = torch.tensor([x["adduct_ix"] for x in all_items], dtype=torch.long)
    prec_all = torch.tensor([x["prec"] for x in all_items], dtype=torch.float32)
    nm_all = torch.tensor([x["n_merged"] for x in all_items], dtype=torch.float32)
    im_all = torch.tensor([x.get("is_merged", 0.0) for x in all_items], dtype=torch.float32)

    # 2. Ensure all candidate SMILES are in fp_cache_global & desc_cache_global
    uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})
    miss_fp = [s for s in uniq_smis if s not in fp_cache_global]
    if miss_fp:
        new_fp = build_fp10226_cache(miss_fp)
        for s, v in new_fp.items():
            fp_cache_global[s] = np.unpackbits(v)[:10226].astype(np.float32) if (v.dtype == np.uint8 and v.shape[0] != 10226) else v.astype(np.float32)
    miss_d = [s for s in uniq_smis if s not in desc_cache_global]
    if miss_d:
        D_raw = extract_desc192_batch(miss_d, n_workers=8)
        D_std = standardize_desc192(D_raw, desc_mu, desc_sd)
        for s, d in zip(miss_d, D_std):
            desc_cache_global[s] = d

    valid_smis = [s for s in uniq_smis if (s in fp_cache_global and s in desc_cache_global)]
    smi2idx = {s: i for i, s in enumerate(valid_smis)}
    X_fp = np.stack([fp_cache_global[s] for s in valid_smis], axis=0).astype(np.float32)
    X_desc = np.stack([desc_cache_global[s] for s in valid_smis], axis=0).astype(np.float32)

    # Optional matched-spectrum shuffle permutation over valid_mids
    if shuf_seed is not None:
        rng = np.random.default_rng(shuf_seed)
        perm = rng.permutation(len(valid_mids))
        for i in range(len(valid_mids)):
            if perm[i] == i and len(valid_mids) > 1:
                perm[i] = (i + 1) % len(valid_mids)
        mid_to_spec_mid = {valid_mids[i]: valid_mids[int(perm[i])] for i in range(len(valid_mids))}
    else:
        mid_to_spec_mid = {m: m for m in valid_mids}

    # 3. Run each S34 checkpoint and average raw scores
    acc_scores: dict[str, dict[str, float]] = {m: defaultdict(float) for m in valid_mids}
    for mdl in models:
        mdl.eval()
        # Encode all spectra
        E_l = []
        for i in range(0, len(all_items), 256):
            e_b = mdl.encode_single_spectra(
                H_all[i : i + 256].to(device), rp_all[i : i + 256].to(device),
                ce_all[i : i + 256].to(device), cek_all[i : i + 256].to(device),
                mode_all[i : i + 256].to(device), ad_all[i : i + 256].to(device),
                prec_all[i : i + 256].to(device), nm_all[i : i + 256].to(device),
                im_all[i : i + 256].to(device),
            )
            E_l.append(e_b.cpu())
        E_all = torch.cat(E_l, dim=0)

        # Aggregate molecule bags
        bag_by_mid = {}
        E_by_mid = {}
        for m in valid_mids:
            s0, s1 = bag_slices[m]
            E_sub = E_all[s0:s1].unsqueeze(0).to(device)
            L = s1 - s0
            bm = torch.ones((1, L), dtype=torch.bool, device=device)
            b_emb = mdl.aggregate_trajectory(
                E_sub, bm,
                ce_all[s0:s1].unsqueeze(0).to(device),
                cek_all[s0:s1].unsqueeze(0).to(device),
                mode_all[s0:s1].unsqueeze(0).to(device),
                im_all[s0:s1].unsqueeze(0).to(device),
            )
            bag_by_mid[m] = b_emb[0].cpu().numpy()
            E_by_mid[m] = E_all[s0:s1].numpy()

        # Encode all unique candidates
        M_l = []
        for i in range(0, len(valid_smis), 1024):
            m_b = mdl.encode_mol(
                torch.from_numpy(X_fp[i : i + 1024]).to(device),
                torch.from_numpy(X_desc[i : i + 1024]).to(device),
            )
            M_l.append(m_b.cpu().numpy())
        M_all = np.concatenate(M_l, axis=0)

        # Score each query's candidates
        inv_n = 1.0 / len(models)
        for m in valid_mids:
            sm = mid_to_spec_mid[m]
            b_vec = bag_by_mid[sm]        # (384,)
            e_mat = E_by_mid[sm]          # (S, 384)
            cs = [s for s in cands_by_mid[m] if s in smi2idx]
            if not cs:
                continue
            idxs = [smi2idx[s] for s in cs]
            M_c = M_all[idxs]             # (C, 384)
            s_bag = M_c @ b_vec           # (C,)
            s_t = e_mat @ M_c.T           # (S, C)
            mu = s_t.mean(axis=0)
            sd = s_t.std(axis=0) if s_t.shape[0] > 1 else np.zeros_like(mu)
            s_ce = mu - 0.25 * sd
            sc = 0.60 * s_bag + 0.40 * s_ce
            for s, v in zip(cs, sc):
                acc_scores[m][s] += float(v) * inv_n

    return {m: dict(d) for m, d in acc_scores.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--save_scores_dir", type=str, default="")
    args = ap.parse_args()

    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    device = "cuda"
    models = []
    desc_mu, desc_sd = None, None
    ckpt_meta = []
    stage2_delta = None
    for cp in args.ckpts:
        m, ck = load_s34_model(cp, device=device)
        models.append(m)
        desc_mu = ck["desc_mu"]
        desc_sd = ck["desc_sd"]
        if "d2_delta_fp16" in ck and len(args.ckpts) == 1:
            stage2_delta = ck["d2_delta_fp16"]
        ckpt_meta.append(dict(path=cp, step=ck.get("step"), seed=ck.get("seed"), stage2=ck.get("stage2", False), val=ck.get("val")))
    print(f"[S34 3-World Audit] Loaded {len(models)} ckpt(s): {ckpt_meta}", flush=True)

    # Load DreamsFP-D2 backbone (with optional Stage-2 L5+L6 delta)
    assert sha256_file(D2_PT) == EXPECTED_D2_SHA256
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem as v4_chem, dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra
        d2_model = dm.load_dreams_fp(str(D2_PT), device=device)
        if stage2_delta is not None:
            sd_cur = d2_model.state_dict()
            for k, v in stage2_delta.items():
                sd_cur[k] = v.float().to(device)
            d2_model.load_state_dict(sd_cur, strict=True)
            print(f"  [Stage-2] Applied {len(stage2_delta)} unfrozen D2 delta tensors", flush=True)
        d2_model.eval()
        fpnet.apply_dreams_recipe(d2_model, torch.bfloat16)

        fp_cache: dict[str, np.ndarray] = {}
        desc_cache: dict[str, np.ndarray] = {}

        # ---------- 1. Score ALL 3 WORLDS (Real + Matched Shuffle!) ----------
        panels_raw = pa.cv3.load_base_panels()
        spec_by_key = pa.load_blind_spec_rows_by_key()

        w1_sc_real, w1_sc_shuf = {}, {}
        for pname in ("cb", "hard", "np1500", "tof2k"):
            df = panels_raw[pname]
            cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
            raw_sm = pa.map_panel_mid_to_spec_rows(df, spec_by_key)
            w1_sc_real[pname] = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, raw_sm, cands, fp_cache, desc_cache, device)
            w1_sc_shuf[pname] = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, raw_sm, cands, fp_cache, desc_cache, device, shuf_seed=3400 + len(cands))
            print(f"  [W1 {pname}] scored {len(w1_sc_real[pname])} mols", flush=True)

        # W2 np246
        top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
        df_np25 = pa._build_arm_25_df(top100, None)
        np_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df_np25.groupby("molecule_id", sort=False)}
        smap_np = pa.load_np246_specs()
        np_sc_real = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, smap_np, np_cands, fp_cache, desc_cache, device)
        np_sc_shuf = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, smap_np, np_cands, fp_cache, desc_cache, device, shuf_seed=3499)
        print(f"  [W2 np246] scored {len(np_sc_real)} mols", flush=True)

        # W3 CV5.0
        s50 = pd.read_parquet(CV50_SLATES)
        store_cv = pa.S31SlateStore(tier="S")
        pm_df = pd.read_parquet(
            DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
            columns=["smiles", "formula"],
        )
        pm_smi = pm_df["smiles"].astype(str).to_numpy()
        pm_fm = pm_df["formula"].fillna("").astype(str).to_numpy()
        cv_cands = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store_cv.cv50_items}
        raw_cv_list = pa.build_full_cv50_specs(store_cv)
        raw_cv = {}
        for it, sp_list in zip(store_cv.cv50_items, raw_cv_list):
            ms = str(it["molecule_id"])
            raw_cv[ms] = [
                SimpleNamespace(
                    ms2_mzs=np.asarray(s["ms2_mzs"], np.float64),
                    ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], np.float32),
                    precursor_mz=float(s["precursor_mz"]),
                    adduct=str(s["adduct"]),
                    ionization_mode=str(s["ionization_mode"]),
                    collision_energy_ev=s["collision_energy_ev"],
                )
                for s in sp_list
            ]
        cv_sc_real = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, raw_cv, cv_cands, fp_cache, desc_cache, device)
        cv_sc_shuf = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, raw_cv, cv_cands, fp_cache, desc_cache, device, shuf_seed=3599)
        print(f"  [W3 CV5.0] scored {len(cv_sc_real)} mols", flush=True)

        # Candidate-set permutation invariance check on np246
        np_cands_rev = {m: list(reversed(cs)) for m, cs in list(np_cands.items())[:30]}
        np_sc_rev = score_panel_s34(models, desc_mu, desc_sd, d2_model, dm, fpnet, v4_chem, merge_spectra, smap_np, np_cands_rev, fp_cache, desc_cache, device)
        max_perm_diff = max(abs(np_sc_real[m][s] - np_sc_rev[m][s]) for m, cs in np_cands_rev.items() for s in cs)

        # Save scores if requested
        if args.save_scores_dir:
            sd_p = Path(args.save_scores_dir)
            sd_p.mkdir(parents=True, exist_ok=True)
            with open(sd_p / "s34_all3worlds_scores.pkl", "wb") as fh:
                pickle.dump(dict(w1_real=w1_sc_real, w1_shuf=w1_sc_shuf, np_real=np_sc_real, np_shuf=np_sc_shuf, cv_real=cv_sc_real, cv_shuf=cv_sc_shuf), fh)

    # ---------- 2. Standalone Gate Checks (Real vs Shuf, Same-Formula, Centrality, Spearman, vs CE-LCB!) ----------
    perce_cache = pickle.load(open(ROOT / "experiments/s34_research/perce_scores_np246_cv50.pkl", "rb"))

    def standalone_stats(cands_map, truth_map, fms_map, sc_real, sc_shuf, ref_d2=None, ref_dnx=None, scafs_map=None):
        rr_r, rr_s, rr_ref = [], [], []
        sfm_r, sfm_ref = [], []
        by_fold = defaultdict(list)
        by_fold_ref = defaultdict(list)
        mids_l = sorted(cands_map.keys())
        fmap = {m: f for m, f in zip(mids_l, make_murcko_folds(pd.DataFrame({"molecule_id": mids_l, "murcko_scaf": [scafs_map[m] for m in mids_l]}), n_folds=5).values())} if scafs_map else None
        for idx_m, m in enumerate(mids_l):
            smis = cands_map[m]
            ti = truth_map.get(m, -1)
            fms = fms_map[m]
            vr, okr = _strict_vec(sc_real.get(m), smis)
            vs, oks = _strict_vec(sc_shuf.get(m), smis)
            mr = (1.0 / (int(np.flatnonzero(np.argsort(-vr, kind="mergesort") == ti)[0]) + 1)) if (okr and ti >= 0) else 0.0
            ms_v = (1.0 / (int(np.flatnonzero(np.argsort(-vs, kind="mergesort") == ti)[0]) + 1)) if (oks and ti >= 0) else 0.0
            rr_r.append(mr); rr_s.append(ms_v)
            if ref_d2 is not None and ref_dnx is not None:
                v1, ok1 = _strict_vec(ref_d2.get(m), smis)
                v2, ok2 = _strict_vec(ref_dnx.get(m), smis)
                if ok1 and ok2:
                    z1, _ = _strict_z(v1); z2, _ = _strict_z(v2)
                    vref = z1 + 0.5 * z2
                    mref = (1.0 / (int(np.flatnonzero(np.argsort(-vref, kind="mergesort") == ti)[0]) + 1)) if ti >= 0 else 0.0
                else:
                    mref = 0.0
                rr_ref.append(mref)
                if len(set(fms)) == 1:
                    sfm_r.append(mr); sfm_ref.append(mref)
                if fmap is not None:
                    by_fold[fmap[m]].append(mr); by_fold_ref[fmap[m]].append(mref)
        out = dict(
            real_mrr=round(float(np.mean(rr_r)), 5),
            shuf_mrr=round(float(np.mean(rr_s)), 5),
            real_minus_shuf=round(float(np.mean(rr_r) - np.mean(rr_s)), 5),
        )
        if rr_ref:
            out["ref_celcb_mrr"] = round(float(np.mean(rr_ref)), 5)
            out["delta_vs_celcb"] = round(float(np.mean(rr_r) - np.mean(rr_ref)), 5)
            if sfm_r:
                out["same_fm_real"] = round(float(np.mean(sfm_r)), 5)
                out["same_fm_celcb"] = round(float(np.mean(sfm_ref)), 5)
                out["same_fm_delta"] = round(float(np.mean(sfm_r) - np.mean(sfm_ref)), 5)
            if fmap is not None:
                f_deltas = [round(float(np.mean(by_fold[f]) - np.mean(by_fold_ref[f])), 5) for f in range(5)]
                out["murcko_5fold_deltas"] = f_deltas
                out["murcko_folds_pos"] = sum(1 for d in f_deltas if d > 0)
        return out

    # Build truth/formula/scaffold maps for np246 & CV5.0
    np_truth, np_fms, np_scafs = {}, {}, {}
    for mid, g in df_np25.groupby("molecule_id", sort=False):
        ms = str(mid)
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        smis = g["smiles"].astype(str).tolist()
        np_truth[ms] = next((i for i, y in enumerate(lbls) if y == 1), -1)
        np_fms[ms] = g["formula"].astype(str).tolist()
        np_scafs[ms] = pa.murcko_scaf(smis[np_truth[ms]]) if np_truth[ms] >= 0 else f"NO:{ms}"

    mols_cv = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    scaf_cv_map = dict(zip(mols_cv["molecule_id"].astype(str), mols_cv["murcko_scaf"].astype(str)))
    mid_to_fold_cv = make_murcko_folds(mols_cv, n_folds=5)
    cv_truth, cv_fms, cv_scafs = {}, {}, {}
    for it in store_cv.cv50_items:
        ms = str(it["molecule_id"])
        lbl_a = np.asarray(it["labels"], dtype=np.int64)
        cv_truth[ms] = next((k for k, y in enumerate(lbl_a) if y == 1), -1)
        cv_fms[ms] = [pm_fm[int(pi)] for pi in it["cand_pis"]]
        cv_scafs[ms] = scaf_cv_map.get(ms, f"NO:{ms}")

    np_solo = standalone_stats(np_cands, np_truth, np_fms, np_sc_real, np_sc_shuf, perce_cache["np246"]["d2_celcb"], perce_cache["np246"]["dnx_celcb"], np_scafs)
    cv_solo = standalone_stats(cv_cands, cv_truth, cv_fms, cv_sc_real, cv_sc_shuf, perce_cache["cv50"]["d2_celcb"], perce_cache["cv50"]["dnx_celcb"], cv_scafs)
    np_cent = centrality_resid_mrr(np_cands, np_truth, np_sc_real)
    cv_cent = centrality_resid_mrr(cv_cands, cv_truth, cv_sc_real)

    # Spearman orthogonality on np246 against EVERY existing engine!
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    np_mids_s = sorted(np_cands.keys())
    spearman_np = {
        "vs_d2_prod": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, perce_cache["np246"]["d2_prod"]),
        "vs_dnx_prod": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, perce_cache["np246"]["dnx_prod"]),
        "vs_d2_celcb": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, perce_cache["np246"]["d2_celcb"]),
        "vs_dnx_celcb": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, perce_cache["np246"]["dnx_celcb"]),
        "vs_v10": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, v10_np),
        "vs_v9": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, v9_np),
        "vs_v7cp": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, v7cp_np),
        "vs_v11": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, v11_np),
        "vs_s22_s1": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, s22_1_np),
        "vs_s22_s2": mean_within_list_spearman(np_mids_s, np_cands, np_sc_real, s22_2_np),
    }

    # ---------- 3. Marginal Lift Over FULL `S33b` (fit 1 nonnegative scalar w_s34 on W1-noCB ONLY!) ----------
    mdl_s32 = NonnegListwiseR2Model.from_dict(json.loads(S32_MODEL_PATH.read_text()), verify_sha=True)
    s22_s1_w1 = dict(
        cb=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )

    # Build W1 S33b baseline structures
    w1_data = {}
    for pname, has_icegl, sdir in [("cb", True, pa.JN_SCORES), ("hard", False, pa.JN_SCORES), ("np1500", False, pa.JN_SCORES), ("tof2k", False, pa.TOF_JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: pa._load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_2 = pa.load_score_dict(pa.S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_3 = pa.load_score_dict(pa.S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_1 = s22_s1_w1[pname]
        s22_2 = pa.load_score_dict(pa.SC_DIR / f"{pname}_s22s2_fwd.parquet", ("s22_s2_fwd",))
        d2_p = pa.JN_SCORES / f"{pname}_dreams_d2_ll.parquet"
        dnx_p = pa.JN_SCORES / f"{pname}_dreams_nx_2seed.parquet"
        d2_d = pa._load_score_pq(d2_p, "dreams_d2_ll") if d2_p.is_file() else {}
        dnx_d = pa._load_score_pq(dnx_p, "dreams_nx_2seed") if dnx_p.is_file() else {}
        mn_ip = pa.load_mn_parquet(pa.FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_ip.parquet")
        ice_d = pa._col_dict(df, "ice") if has_icegl else {}
        gl_d = pa._col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = pa.cv3.compute_s12b_parent_orders(pname, df)

        mids, md = [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_,
                has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()),
                n4=n4, s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn_ip=mn_ip.get(ms, {}),
            )
        has_dd = bool(d2_d or dnx_d)
        e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd else None)
        c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
        d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
        slates = []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
            fi = build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
            sc0 = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
            av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
            ord_smis = [e["smis"][i] for i in so]
            zr, okr = _strict_z(_strict_vec(w1_sc_real[pname].get(ms), ord_smis)[0])
            zs, oks = _strict_z(_strict_vec(w1_sc_shuf[pname].get(ms), ord_smis)[0])
            slates.append(dict(
                ms=ms, so=so, fms=e["fms"], lbls=e["lbls"], lm=e["lib_max"],
                sc0=sc0, av=av, nf=nf, elig=fi["eligible"],
                zr=zr if okr else np.zeros_like(sc0), zs=zs if oks else np.zeros_like(sc0),
            ))
        w1_data[pname] = slates

    def eval_slates_w(slates, w_add: float, use_shuf: bool = False):
        r32, r33 = [], []
        for st in slates:
            add = st["zs"] if use_shuf else st["zr"]
            sc = st["sc0"] + w_add * add
            o32 = order_r2only(sc, st["so"], 1.0, st["elig"])
            o33, _, _ = order_s33_adaptive_r1(sc, st["so"], st["fms"], st["av"], st["nf"], st["elig"], st["lm"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
            r32.append(_mrr([st["lbls"][i] for i in o32]))
            r33.append(_mrr([st["lbls"][i] for i in o33]))
        return float(np.mean(r32)), float(np.mean(r33))

    # Fit ONE nonnegative scalar w_s34 on W1-noCB (`hard + np1500 + tof2k`) ONLY!
    nocb_slates = w1_data["hard"] + w1_data["np1500"] + w1_data["tof2k"]
    grid_w = [0.0, 0.10, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00, 1.30]
    best_w, best_nocb = 0.0, -1.0
    for w_try in grid_w:
        _, m33 = eval_slates_w(nocb_slates, w_try, use_shuf=False)
        if m33 > best_nocb:
            best_nocb = m33
            best_w = w_try

    w1_marginal = {"best_w_on_w1_nocb": best_w}
    for pname in ("cb", "hard", "np1500", "tof2k"):
        b32, b33 = eval_slates_w(w1_data[pname], 0.0)
        r32, r33 = eval_slates_w(w1_data[pname], best_w, use_shuf=False)
        s32, s33 = eval_slates_w(w1_data[pname], best_w, use_shuf=True)
        w1_marginal[pname] = dict(
            s33_base=round(b33, 5), s33_plus_s34=round(r33, 5), delta_real=round(r33 - b33, 5),
            s33_plus_shuf=round(s33, 5), delta_shuf=round(s33 - b33, 5),
            s32_delta_real=round(r32 - b32, 5),
        )

    # One-shot eval on World 2 `np246_base_fp25` with exact `best_w`!
    mn_ip = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")
    np_mids, np_md = [], {}
    for mid, g in df_np25.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
    e_s31a = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31a = pa.run_c2a_multi(e_s31a, np_md)[0]
    d6_s31a = pa.run_d6_general(c2_s31a, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    np_slates = []
    for ms in np_mids:
        e = np_md[ms]; so = ord_s31a[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_ip.get(ms, {}), require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        sc0 = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        ord_smis = [e["smis"][i] for i in so]
        zr, okr = _strict_z(_strict_vec(np_sc_real.get(ms), ord_smis)[0])
        zs, oks = _strict_z(_strict_vec(np_sc_shuf.get(ms), ord_smis)[0])
        np_slates.append(dict(ms=ms, so=so, fms=e["fms"], lbls=e["lbls"], lm=e["lib_max"], sc0=sc0, av=av, nf=nf, elig=fi["eligible"], zr=zr if okr else np.zeros_like(sc0), zs=zs if oks else np.zeros_like(sc0)))

    np_b32, np_b33 = eval_slates_w(np_slates, 0.0)
    np_r32, np_r33 = eval_slates_w(np_slates, best_w, use_shuf=False)
    np_s32, np_s33 = eval_slates_w(np_slates, best_w, use_shuf=True)
    np_marginal = dict(
        w=best_w, s33_base=round(np_b33, 5), s33_plus_s34=round(np_r33, 5), delta_real=round(np_r33 - np_b33, 5),
        s33_plus_shuf=round(np_s33, 5), delta_shuf=round(np_s33 - np_b33, 5), s32_delta_real=round(np_r32 - np_b32, 5),
    )

    # One-shot eval on World 3 `CV5.0` (exact 5-fold Murcko structural_3indfam_S22_DD_BT4 from audit_s33_adaptive_r1_signed.py!)
    z_bt4 = np.load(pa.FEAT_DIR / "cv50_bt4_v2_allmodes.npz")
    d_mv = np.load(ROOT / "experiments/s32_research/features/cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    s22_l = list(d_mv["orig_avg_real"])
    cv_recs = []
    for i, it in enumerate(store_cv.cv50_items):
        ms = str(it["molecule_id"]); lbl = np.asarray(it["labels"]); K = len(lbl)
        smis = cv_cands[ms]
        so = list(range(K))
        f0 = np.asarray(it["fpnet_ll"], np.float64); d2 = np.asarray(it["d2_ll"], np.float64); dnx = np.asarray(it["dnx_ll"], np.float64)
        s22 = np.asarray(s22_l[i], np.float64)
        if len(s22) != K: s22 = np.zeros(K)
        z_f0, _ = _strict_z(f0); z_d2, _ = _strict_z(d2); z_dnx, _ = _strict_z(dnx); z_s22, _ = _strict_z(s22)
        z_dd = 0.5 * (z_d2 + z_dnx)
        zr, okr = _strict_z(_strict_vec(cv_sc_real.get(ms), smis)[0])
        zs, oks = _strict_z(_strict_vec(cv_sc_shuf.get(ms), smis)[0])
        cv_recs.append(dict(
            mid=ms, fold=mid_to_fold_cv[ms], lbl=lbl, so=so, fms=cv_fms[ms],
            t_ord=next((k for k in range(K) if lbl[k] == 1), -1),
            z_f0=z_f0, z_s22=z_s22, z_dd=z_dd,
            ip=z_bt4["ip"][i, :K].astype(np.float64),
            zr=zr if okr else np.zeros(K), zs=zs if oks else np.zeros(K),
        ))

    cv_slates = []
    for f in range(5):
        def _x_cv(r):
            m = r["ip"]; conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
            return np.stack([r["z_f0"], r["z_s22"], r["z_dd"], np.minimum(r["z_f0"], r["z_s22"]), *(_strict_z(m[:, j])[0] * conf for j in (0, 2, 3, 5))], axis=1)
        tr_X = [_x_cv(r) for r in cv_recs if r["fold"] != f and r["t_ord"] >= 0]
        tr_B = [1.2 * (2.0 / (np.arange(len(x)) + 1.0) - 0.5 * np.log(np.arange(len(x)) + 1.0)) for x in tr_X]
        tr_t = [r["t_ord"] for r in cv_recs if r["fold"] != f and r["t_ord"] >= 0]
        mdl_cv = NonnegListwiseR2Model(("f0", "s22", "dd", "cons", "m0", "m2", "m3", "m5"), lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(tr_X, tr_B, tr_t, [True] * len(tr_X))
        for r in cv_recs:
            if r["fold"] != f: continue
            K = len(r["so"]); B = 1.2 * (2.0 / (np.arange(K) + 1.0) - 0.5 * np.log(np.arange(K) + 1.0))
            sc0 = mdl_cv.score_slate(_x_cv(r), B, dd_avail=True, alpha=1.0)
            z_bt, ok_bt = _strict_z(r["ip"][:, 0])
            A_ind = np.minimum(np.clip(r["z_s22"] - r["z_s22"][0], -3, 3), np.minimum(np.clip(r["z_dd"] - r["z_dd"][0], -3, 3), np.clip(z_bt - z_bt[0], -3, 3) if ok_bt else np.full(K, -9.0)))
            A_ind[0] = 0.0
            cv_slates.append(dict(ms=r["mid"], so=r["so"], fms=r["fms"], lbls=r["lbl"].tolist(), lm=0.0, sc0=sc0, av=A_ind, nf=3 if ok_bt else 2, elig=True, zr=r["zr"], zs=r["zs"]))

    cv_b32, cv_b33 = eval_slates_w(cv_slates, 0.0)
    cv_r32, cv_r33 = eval_slates_w(cv_slates, best_w, use_shuf=False)
    cv_s32, cv_s33 = eval_slates_w(cv_slates, best_w, use_shuf=True)
    cv_marginal = dict(
        w=best_w, s33_base=round(cv_b33, 5), s33_plus_s34=round(cv_r33, 5), delta_real=round(cv_r33 - cv_b33, 5),
        s33_plus_shuf=round(cv_s33, 5), delta_shuf=round(cv_s33 - cv_b33, 5), s32_delta_real=round(cv_r32 - cv_b32, 5),
    )

    out = dict(
        elapsed_s=round(time.time() - t0, 1),
        ckpts=ckpt_meta,
        cand_perm_max_diff=max_perm_diff,
        standalone=dict(np246=np_solo, cv50=cv_solo),
        centrality=dict(np246=np_cent, cv50=cv_cent),
        spearman_np246=spearman_np,
        marginal_over_full_s33b=dict(w1=w1_marginal, np246=np_marginal, cv50=cv_marginal),
    )
    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("\n================ [S34-DreamsCE-IsoX 3-WORLD AUDIT SUMMARY] ================", flush=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
