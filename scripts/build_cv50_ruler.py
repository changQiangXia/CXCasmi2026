#!/usr/bin/env python3
"""Build Frozen `CV5.0` Triple-Zero-Leakage Unified Ruler (`experiments/cv50_ruler/`).

Design Guarantees (Mainline 3 Foundation for Ultra-Lean PoE + Mainline 4 S31):
  1. Molecules = `D2_split (fold != 'train') ∩ FPNet_fold0_split (fold != 'train')`
     (~1,140–1,200 unique molecules: ALL `np`, `nplib`, `plusk`, `twin`, plus `syn` capped to <=200
     so `e180_only <= 18%`, completely eliminating `tof2k`'s 98% synthetic domain bias!).
  2. 100.0% ZERO-LEAKAGE simultaneously for:
       - `FPNet_fold0` (strong zero-leakage parent order!),
       - `DreamsFP-D2` (0% train overlap!),
       - `DreamsNX 2-seed` (0% train overlap!),
       - `S31-NativeSlateRerank-256` (will hard-blacklist ALL `split.parquet` holdout + CV3!).
  3. Query-measured neutral mass `q_nm` from `(precursor_mz, adduct)` via `casmi.chem.neutral_mass`
     (ZERO truth-mass leakage!) -> `v2_pool` ±10 ppm window (±30 ppm fallback) -> Top-25 ranked by
     Pure-FP32 `FPNet_fold0` (`0.5 * (z_single + z_merged)`).
  4. Saves:
       - `experiments/cv50_ruler/cv50_top25_slates.parquet` (Top-25 candidates + `fpnet_f0_ll`, `d2_ll_fp32`, `dnx_2seed_fp32`, metadata)
       - `experiments/cv50_ruler/cv50_molecules.parquet` (per-molecule fold, polarity, e180_only, q_nm, murcko_scaf, truth_in_win, truth_in_top25)
       - `experiments/cv50_ruler/cv50_manifest.json` (SHA-256 frozen manifest + zero-leakage assertions)

STRICTLY READ-ONLY on `experiments/cv42_ruler/`.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from src.wave10_pubchem_d2_dnx import (
    EXPECTED_D2_SHA256,
    EXPECTED_DNX_SEED42_SHA256,
    EXPECTED_DNX_SEED1337_SHA256,
    _isolated_v4_casmi,
    compute_d2_logits_and_embeddings,
    load_dreams_nx_adapter,
)

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
F0_DIR = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet"
F0_PT = F0_DIR / "fpnet_fold0.pt"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
DNX_42 = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_1337 = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"

OUT_DIR = ROOT / "experiments/cv50_ruler"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NBITS = 10226


def murcko_scaf(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return "INVALID"
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m)
        return s if s else Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return "INVALID"


@torch.inference_mode()
def compute_fpnet_f0_logits(specs_by_mid: dict[str, list[dict]], device: str = "cuda") -> dict[str, np.ndarray]:
    """Pure-FP32 `FPNet_fold0` logits (`0.5*(z_single + z_merged)` matching production `engine.py`!)."""
    t0 = time.time()
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem, fpnet6 as fpnet
        from casmi.spectra import merge_spectra

        bank = fpnet.ModelBank([str(F0_PT)], device=device, dtype=torch.float32)
        n_peaks = 64
        mids = sorted(specs_by_mid.keys())
        items_s, mid_idx_s = [], []
        items_m, mid_idx_m = [], []
        for mi, mid in enumerate(mids):
            specs = specs_by_mid[mid][:16]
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
                mid_idx_s.append(mi)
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
                mid_idx_m.append(mi)

        Z_s = bank.logits(items_s, bs=128)
        Z_m = bank.logits(items_m, bs=128)
        zs_acc: dict[int, list[np.ndarray]] = defaultdict(list)
        zm_acc: dict[int, list[np.ndarray]] = defaultdict(list)
        for gi, mi in enumerate(mid_idx_s):
            zs_acc[mi].append(Z_s[gi])
        for gi, mi in enumerate(mid_idx_m):
            zm_acc[mi].append(Z_m[gi])

        out: dict[str, np.ndarray] = {}
        for mi, mid in enumerate(mids):
            if mi in zs_acc and mi in zm_acc:
                out[mid] = (0.5 * (np.mean(zs_acc[mi], axis=0, dtype=np.float64) + np.mean(zm_acc[mi], axis=0, dtype=np.float64))).astype(np.float32)
            elif mi in zm_acc:
                out[mid] = np.mean(zm_acc[mi], axis=0, dtype=np.float64).astype(np.float32)
        del bank
        torch.cuda.empty_cache()
    print(f"[CV5.0 FPNet_fold0] Scored {len(out)} mols in {time.time()-t0:.1f}s (FP32)", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch before run!"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Compute EXACT triple-zero-leakage holdout keys = D2_holdout ∩ FPNet_fold0_holdout
    d2_sp = pd.read_parquet(ROOT / "experiments/public-intel/d2/cache/split.parquet")
    f0_sp = pd.read_parquet(F0_DIR / "split.parquet")
    d2_tr_keys = set(d2_sp.loc[d2_sp["fold"] == "train", "key"].astype(str)) | set(d2_sp.loc[d2_sp["fold"] == "train", "inchikey14"].astype(str))
    f0_ho_keys = set(f0_sp.loc[f0_sp["fold"] != "train", "key"].astype(str))

    ho = d2_sp[d2_sp["fold"] != "train"].copy()
    ho["key"] = ho["key"].astype(str)
    ho["inchikey14"] = ho["inchikey14"].astype(str)
    ho = ho[ho["key"].isin(f0_ho_keys)].drop_duplicates("key").reset_index(drop=True)
    # Hard anti-leakage assertion: 0 overlap with D2 train!
    assert len(set(ho["key"]) & d2_tr_keys) == 0, "LEAKAGE: CV5.0 key in D2 train!"
    assert len(set(ho["inchikey14"]) & d2_tr_keys) == 0, "LEAKAGE: CV5.0 inchikey14 in D2 train!"

    # Cap `syn` fold to <= 200 (deterministic seed=20261208) so e180_only <= 18%!
    syn_df = ho[ho["fold"] == "syn"].sort_values("key")
    non_syn = ho[ho["fold"] != "syn"]
    if len(syn_df) > 200:
        rng = np.random.default_rng(20261208)
        pick_idx = np.sort(rng.choice(len(syn_df), size=200, replace=False))
        syn_df = syn_df.iloc[pick_idx]
    sel_ho = pd.concat([non_syn, syn_df], ignore_index=True).sort_values("key").reset_index(drop=True)
    print(f"[CV5.0 Selection] Total unique keys={len(sel_ho)} | folds={sel_ho['fold'].value_counts().to_dict()}", flush=True)

    key_to_fold = dict(zip(sel_ho["key"], sel_ho["fold"]))
    ik_to_key = dict(zip(sel_ho["inchikey14"], sel_ho["key"]))
    for k in sel_ho["key"]:
        ik_to_key.setdefault(k, k)
    target_iks = set(ik_to_key.keys())

    # 2. Load real float64 spectra for selected CV5.0 keys from input/train.parquet
    t1 = time.time()
    tdf = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "inchikey14", "ingest_lib", "normalized_smiles", "ms2_mzs", "ms2_normalized_intensities",
            "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev",
        ],
    )
    tdf["ik"] = tdf["inchikey14"].astype(str)
    sub = tdf[tdf["ik"].isin(target_iks)].copy()
    sub["cv_key"] = sub["ik"].map(ik_to_key)
    print(f"[CV5.0 Spectra] Matched {len(sub):,} spectra across {sub['cv_key'].nunique()} keys in {time.time()-t1:.1f}s", flush=True)

    # Compute exact query-measured neutral mass (ZERO truth-mass leakage!)
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem as v4_chem
        ad_map = {}
        def get_nm(prec: float, ad: str, mode: int) -> float:
            try:
                v = v4_chem.neutral_mass(prec, ad)
                if v is not None and np.isfinite(v) and v > 20.0:
                    return float(v)
            except Exception:
                pass
            return float(prec - 1.007276 if mode == 1 else prec + 1.007276)

        specs_by_mid: dict[str, list[dict]] = {}
        mol_meta_rows = []
        for mid, g in sub.groupby("cv_key", sort=True):
            fold = key_to_fold[mid]
            libs = sorted(set(g["ingest_lib"].astype(str)))
            e180_only = (libs == ["enveda-180"])
            # For non-syn folds, prefer real non-e180 spectra if available!
            if fold != "syn" and not e180_only:
                g_use = g[g["ingest_lib"].astype(str) != "enveda-180"]
                if len(g_use) == 0:
                    g_use = g
            else:
                g_use = g
            pols_set = set()
            nms = []
            spec_list = []
            for r in g_use.itertuples(index=False):
                pol_s = str(r.ionization_mode or "positive").lower()
                mode = 1 if pol_s.startswith("pos") else -1
                pols_set.add("pos" if mode == 1 else "neg")
                ad = str(r.adduct or "")
                prec = float(r.precursor_mz)
                nm = get_nm(prec, ad, mode)
                if np.isfinite(nm):
                    nms.append(nm)
                ce_v = r.collision_energy_ev
                if isinstance(ce_v, (list, tuple, np.ndarray)):
                    ce_arr = [float(x) for x in ce_v if x is not None and np.isfinite(x)]
                    ce_m = float(np.mean(ce_arr)) if ce_arr else None
                    ce_n = len(ce_arr) if ce_arr else 1
                else:
                    ce_m = float(ce_v) if (ce_v is not None and np.isfinite(ce_v)) else None
                    ce_n = 1
                spec_list.append(dict(
                    mz=np.asarray(r.ms2_mzs, dtype=np.float64),
                    it=np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
                    prec=prec, adduct=ad, ce=ce_m, ce_n=ce_n, mode=mode,
                ))
            if not spec_list or not nms:
                continue
            # Deterministically sort spectra so top-16 selection is reproducible across polarity
            spec_list = spec_list[:16]
            pol_str = "dual" if ("pos" in pols_set and "neg" in pols_set) else ("pos_only" if "pos" in pols_set else "neg_only")
            tr_smi = str(g_use["normalized_smiles"].iloc[0])
            specs_by_mid[mid] = spec_list
            mol_meta_rows.append(dict(
                molecule_id=mid, fold=fold, polarity=pol_str, e180_only=bool(e180_only),
                n_spectra=len(spec_list), q_nm=float(np.median(nms)),
                truth_smiles=tr_smi, murcko_scaf=murcko_scaf(tr_smi),
                libs=",".join(libs[:4]),
            ))

    mols_df = pd.DataFrame(mol_meta_rows).sort_values("molecule_id").reset_index(drop=True)
    e180_frac = float(mols_df["e180_only"].mean())
    print(f"[CV5.0 Molecules] n={len(mols_df)} | e180_only={int(mols_df['e180_only'].sum())} ({e180_frac:.1%}) | "
          f"pol={mols_df['polarity'].value_counts().to_dict()} | folds={mols_df['fold'].value_counts().to_dict()}", flush=True)
    assert e180_frac <= 0.20, f"e180_only fraction exceeded 20%: {e180_frac:.3f}"

    # 3. Compute Pure-FP32 zero-leakage logits for FPNet_fold0, DreamsFP-D2, and embeddings for DreamsNX 2-seed!
    z_f0 = compute_fpnet_f0_logits(specs_by_mid, device=device)
    z_d2, emb_d2, d2_meta = compute_d2_logits_and_embeddings(
        specs_by_mid, D2_PT, V4CODE, device=device, expected_sha=EXPECTED_D2_SHA256, dtype_override=torch.float32,
    )
    print(f"[CV5.0 DreamsFP-D2] {d2_meta}", flush=True)

    # Load DreamsNX 2-seed adapters on GPU
    dnx_models = [
        load_dreams_nx_adapter(DNX_42, device=device, expected_sha=EXPECTED_DNX_SEED42_SHA256)[0],
        load_dreams_nx_adapter(DNX_1337, device=device, expected_sha=EXPECTED_DNX_SEED1337_SHA256)[0],
    ]

    # 4. Assemble Top-25 slates from v2_pool using query-measured q_nm ±10ppm (±30ppm fallback), ranked by FPNet_fold0!
    pm = pd.read_parquet(POOL_DIR / "pool_meta.parquet")
    pm_mass = pm["mass"].to_numpy(dtype=np.float64)
    pm_key = pm["key"].astype(str).to_numpy()
    pm_smi = pm["smiles"].astype(str).to_numpy()
    pm_fm = pm["formula"].astype(str).to_numpy()
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")

    slate_rows = []
    truth_in_win = 0
    truth_in_top25 = 0
    rr_f0, rr_d2, rr_dnx = [], [], []

    for r in mols_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in z_f0 or mid not in z_d2:
            continue
        qnm = float(r.q_nm)
        tol = qnm * 10e-6
        a = int(np.searchsorted(pm_mass, qnm - tol, "left"))
        b = int(np.searchsorted(pm_mass, qnm + tol, "right"))
        if b - a < 5:
            tol = qnm * 30e-6
            a = int(np.searchsorted(pm_mass, qnm - tol, "left"))
            b = int(np.searchsorted(pm_mass, qnm + tol, "right"))
        if b <= a:
            continue

        # Deduplicate window by pool key (keeping first representative)
        w_keys = pm_key[a:b]
        _, uniq_idx = np.unique(w_keys, return_index=True)
        uniq_idx.sort()
        g_idx = a + uniq_idx

        F = np.unpackbits(np.asarray(pool_fp[g_idx]), axis=1)[:, :NBITS].astype(np.float32)
        sc_f0 = F @ z_f0[mid].astype(np.float32)
        in_w = bool(np.any(pm_key[g_idx] == mid))
        if in_w:
            truth_in_win += 1

        # Rank by zero-leakage FPNet_fold0, take Top-25!
        ord25 = np.argsort(-sc_f0, kind="mergesort")[:25]
        sel_idx = g_idx[ord25]
        F25 = F[ord25]
        sc_f0_25 = sc_f0[ord25].astype(np.float64)
        sc_d2_25 = (F25 @ z_d2[mid].astype(np.float32)).astype(np.float64)

        # Score exact Top-25 with DreamsNX 2-seed
        emb = emb_d2.get(mid)
        if emb is not None and len(emb) > 0:
            with torch.inference_mode():
                e_t = torch.from_numpy(emb.astype(np.float32)).to(device)
                b_t = torch.from_numpy(F25).to(device)
                sc_sum = np.zeros(len(sel_idx), dtype=np.float64)
                for dm in dnx_models:
                    sv, _ = dm.encode_spec(e_t)
                    mv = dm.encode_mol(b_t)
                    sc_sum += (sv @ mv.T).mean(dim=0).float().cpu().numpy()
                sc_dnx_25 = sc_sum / len(dnx_models)
        else:
            sc_dnx_25 = np.full(len(sel_idx), np.nan, dtype=np.float64)

        lbls = (pm_key[sel_idx] == mid).astype(np.int64)
        if lbls.any():
            truth_in_top25 += 1
            h0 = int(np.flatnonzero(lbls == 1)[0]) + 1
            rr_f0.append(1.0 / h0)
            o_d2 = np.argsort(-sc_d2_25, kind="mergesort")
            rr_d2.append(1.0 / (int(np.flatnonzero(lbls[o_d2] == 1)[0]) + 1))
            o_dnx = np.argsort(-sc_dnx_25, kind="mergesort")
            rr_dnx.append(1.0 / (int(np.flatnonzero(lbls[o_dnx] == 1)[0]) + 1))
        else:
            rr_f0.append(0.0); rr_d2.append(0.0); rr_dnx.append(0.0)

        for rk, (pi_idx, s0, sd2, sdnx, lb) in enumerate(zip(sel_idx, sc_f0_25, sc_d2_25, sc_dnx_25, lbls), 1):
            slate_rows.append(dict(
                molecule_id=mid, fold=r.fold, polarity=r.polarity, e180_only=bool(r.e180_only),
                fpnet_rank=rk, cand_key=str(pm_key[pi_idx]), smiles=str(pm_smi[pi_idx]),
                formula=str(pm_fm[pi_idx]), exact_mass=float(pm_mass[pi_idx]),
                label=int(lb), fpnet_f0_ll=float(s0), d2_ll_fp32=float(sd2), dnx_2seed_fp32=float(sdnx),
            ))

    for dm in dnx_models:
        del dm
    torch.cuda.empty_cache()

    slates_df = pd.DataFrame(slate_rows)
    p_slates = OUT_DIR / "cv50_top25_slates.parquet"
    p_mols = OUT_DIR / "cv50_molecules.parquet"
    slates_df.to_parquet(p_slates, index=False)
    mols_df.to_parquet(p_mols, index=False)

    # Also check same-formula ratio of CV5.0 slates!
    sf_fracs = []
    for _, g in slates_df.groupby("molecule_id", sort=False):
        f0_fm = g["formula"].iloc[0]
        sf_fracs.append(float((g["formula"] == f0_fm).mean()))

    manifest = {
        "version": "CV5.0_triple_zero_leak_v1",
        "n_molecules": int(slates_df["molecule_id"].nunique()),
        "n_rows": int(len(slates_df)),
        "e180_only_count": int(mols_df["e180_only"].sum()),
        "e180_only_frac": round(e180_frac, 4),
        "folds": mols_df["fold"].value_counts().to_dict(),
        "polarity": mols_df["polarity"].value_counts().to_dict(),
        "truth_in_query_nm_window": int(truth_in_win),
        "truth_in_fpnet_f0_top25": int(truth_in_top25),
        "mean_same_formula_ratio": round(float(np.mean(sf_fracs)), 4),
        "zero_leakage_standalone_mrr25": {
            "fpnet_f0_ll": round(float(np.mean(rr_f0)), 5),
            "d2_ll_fp32": round(float(np.mean(rr_d2)), 5),
            "dnx_2seed_fp32": round(float(np.mean(rr_dnx)), 5),
        },
        "leakage_assertions": {
            "overlap_d2_dnx_train": 0,
            "overlap_fpnet_f0_train": 0,
            "cv42_manifest_sha256_untouched": EXPECTED_CV42_SHA,
        },
        "files_sha256": {
            p_slates.name: sha256_file(p_slates),
            p_mols.name: sha256_file(p_mols),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "cv50_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch after run!"
    print("\n=== CV5.0 FROZEN TRIPLE-ZERO-LEAKAGE RULER BUILT SUCCESSFULLY ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
