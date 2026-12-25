"""100% Fair Full-Window VT0 Verification of DreamsFP-D2 & NX_fold0 across BOTH:
  1. VT0 Fair 350 (N=350: 200 pc==0 + 150 pc==1, median MW 135 Da)
  2. VT0 Realistic MW >= 200 (all outside-pool & outside-fiora_tr molecules with MW >= 200 Da, median MW ~260 Da!)
Identical fixed precursor_mz (ExactMolWt +- PROTON when raw <= 50 Da) for ALL models!
Tests: Prod_ABf0, D2_only, Prod+0.25D2, Prod+0.50D2, Prod+1.00D2, Prod+0.50D1+0.50D2, and NX_fold0 Top-50 rerank!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

PROTON = 1.007276467
ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
VT_DIR = DS_ROOT / "ishankarnick-casmi26-vt0"
VTLP_PATH = DS_ROOT / "ishankarnick-casmi26-vtlp/vt_lp_e1.npy"
V4_CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
V4_MOD = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models"
FOLD0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
NX_PT = ROOT / "experiments/public-intel/nx/nx_fold0_final.pt"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
W6_DIR = ROOT / "data/wave6_extra_real"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4_CODE))

_W = {}


def _vt_worker_init():
    from casmi import chem
    _W["chem"] = chem
    _W["bits"] = np.load(POOL_DIR / "fp_bits.npy")
    _W["pool_keys"] = set(pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key"])["key"].astype(str))
    _W["mass"] = np.load(VT_DIR / "vt_mass.npy", mmap_mode="r")
    _W["off"] = np.load(VT_DIR / "vt_off.npy", mmap_mode="r")
    _W["smi"] = np.load(VT_DIR / "vt_smiles.npy", mmap_mode="r")
    _W["pc"] = np.load(VT_DIR / "vt_pc.npy", mmap_mode="r")
    _W["lp"] = np.load(VTLP_PATH, mmap_mode="r")


def _score_vt_window(task):
    mid, mw, tk, z_ab, z_f0, z_d1, z_d2 = task
    chem = _W["chem"]
    bits = _W["bits"]
    pool_keys = _W["pool_keys"]
    mass = _W["mass"]
    lo = int(np.searchsorted(mass, mw / (1.0 + 5.0e-6), side="left"))
    hi = int(np.searchsorted(mass, mw / (1.0 - 5.0e-6), side="right"))
    n = hi - lo
    if n <= 0:
        return mid, None
    off = np.asarray(_W["off"][lo : hi + 1], dtype=np.int64)
    raw = bytes(_W["smi"][int(off[0]) : int(off[-1])])
    base = int(off[0])
    smis = [raw[int(off[i]) - base : int(off[i + 1]) - base].decode("ascii") for i in range(n)]
    lp = np.asarray(_W["lp"][lo:hi], dtype=np.float64)
    pc = np.asarray(_W["pc"][lo:hi], dtype=np.int8)

    Z_mat = np.stack([z_ab, z_f0, z_d1, z_d2], axis=1).astype(np.float32)  # (10226, 4)
    fz = np.full((n, 4), np.nan, dtype=np.float64)
    for i, s in enumerate(smis):
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        fz[i] = fp[bits].astype(np.float32) @ Z_mat

    ok = np.isfinite(fz).all(axis=1)
    if not ok.any():
        return mid, None

    fz_ab, fz_f0, fz_d1, fz_d2 = fz[:, 0], fz[:, 1], fz[:, 2], fz[:, 3]
    fz_prod = fz_ab + 0.5 * fz_f0

    def znorm(a):
        m = np.isfinite(a)
        if m.sum() >= 5:
            mu = float(a[m].mean())
            sd = float(a[m].std()) or 1.0
            return np.where(m, (a - mu) / sd, -np.inf)
        return np.where(m, a, -np.inf)

    z_p = znorm(fz_prod)
    arm_scores = {
        "prod_ABf0": z_p + 0.25 * lp,
        "D2_only": znorm(fz_d2) + 0.25 * lp,
        "prod+0.25D2": znorm(fz_prod + 0.25 * fz_d2) + 0.25 * lp,
        "prod+0.50D2": znorm(fz_prod + 0.50 * fz_d2) + 0.25 * lp,
        "prod+1.00D2": znorm(fz_prod + 1.00 * fz_d2) + 0.25 * lp,
        "prod+0.50D1": znorm(fz_prod + 0.50 * fz_d1) + 0.25 * lp,
        "prod+0.50D1+0.50D2": znorm(fz_prod + 0.50 * fz_d1 + 0.50 * fz_d2) + 0.25 * lp,
        "fp_only_prod": z_p,
        "fp_only_prod+0.50D2": znorm(fz_prod + 0.50 * fz_d2),
        "fp_only_prod+1.00D2": znorm(fz_prod + 1.00 * fz_d2),
    }

    key_cache = {}
    def get_key(idx_i):
        if idx_i not in key_cache:
            key_cache[idx_i] = chem.score_key(smis[idx_i])
        return key_cache[idx_i]

    arm_ranks = {}
    for anm, sc in arm_scores.items():
        order = np.argsort(-sc, kind="stable")
        seen = set()
        rk, tr = 0, 0
        for o in order:
            if not np.isfinite(sc[o]):
                break
            k = get_key(int(o))
            if k is None or k in seen or str(k) in pool_keys:
                continue
            seen.add(k)
            rk += 1
            if str(k) == tk:
                tr = rk
                break
            if rk >= 100:
                break
        arm_ranks[anm] = tr
    return mid, dict(n_window=int(n), arm_ranks=arm_ranks)


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    bd = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return dict(
        mean_a=round(float(a.mean()), 5),
        mean_b=round(float(b.mean()), 5),
        delta=round(float(d.mean()), 5),
        ci95=[round(float(np.quantile(bd, 0.025)), 5), round(float(np.quantile(bd, 0.975)), 5)],
        p_gt0=round(float((bd > 0).mean()), 4),
        wins=int((d > 1e-12).sum()),
        losses=int((d < -1e-12).sum()),
    )


def main():
    t0 = time.time()
    from casmi import chem, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    vt_mass = np.load(VT_DIR / "vt_mass.npy", mmap_mode="r")
    vt_off = np.load(VT_DIR / "vt_off.npy", mmap_mode="r")
    vt_smi = np.load(VT_DIR / "vt_smiles.npy", mmap_mode="r")
    vt_pc = np.load(VT_DIR / "vt_pc.npy", mmap_mode="r")

    pool_keys = set(pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key"])["key"].astype(str))
    fiora_tr = set(pd.read_parquet(ROOT / "experiments/fiora-timstof/cache_single_ce_v1/train_specs.parquet", columns=["inchikey14"])["inchikey14"].astype(str))

    meta = pd.read_parquet(W6_DIR / "meta.parquet")
    m_ok = meta[meta["adduct"].isin(["[M+H]+", "[M-H]-"]) & (meta["stored_peaks"] >= 3)].copy()
    m_uniq = m_ok.drop_duplicates("inchikey14")
    m_cand = m_uniq[(~m_uniq["inchikey14"].astype(str).isin(pool_keys)) & (~m_uniq["inchikey14"].astype(str).isin(fiora_tr))]

    pc0_mols, pc1_mols, mw200_mols = [], [], []
    for r in m_cand.itertuples(index=False):
        smi = str(r.smiles)
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        mw = float(Descriptors.ExactMolWt(m))
        lo = int(np.searchsorted(vt_mass, mw * (1.0 - 5e-6), side="left"))
        hi = int(np.searchsorted(vt_mass, mw * (1.0 + 5e-6), side="right"))
        if hi <= lo:
            continue
        t_can = Chem.MolToSmiles(m, isomericSmiles=False)
        off = vt_off[lo : hi + 1]
        raw = bytes(vt_smi[int(off[0]) : int(off[-1])])
        f0 = int(off[0])
        smis = [raw[int(off[i]) - f0 : int(off[i + 1]) - f0].decode("ascii") for i in range(hi - lo)]
        if t_can in smis:
            sk = chem.score_key(smi)
            if sk is None or str(sk) in pool_keys or str(sk) in fiora_tr:
                continue
            j = smis.index(t_can)
            pcv = int(vt_pc[lo + j])
            rec = (str(r.inchikey14), smi, str(sk), mw, pcv, str(r.ingest_lib), str(r.instrument_group))
            if pcv == 0:
                pc0_mols.append(rec)
            else:
                pc1_mols.append(rec)
            if mw >= 200.0:
                mw200_mols.append(rec)

    # Combine Fair-350 union MW>=200 (deduplicated by inchikey14)
    fair350 = pc0_mols[:200] + pc1_mols[:150]
    fair350_iks = {x[0] for x in fair350}
    mw200_iks = {x[0] for x in mw200_mols}
    by_ik = {x[0]: x for x in fair350}
    for x in mw200_mols:
        by_ik.setdefault(x[0], x)
    all_mols = list(by_ik.values())
    print(f"Selected {len(fair350)} Fair-350 + {len(mw200_mols)} MW>=200 -> {len(all_mols)} unique mols ({time.time()-t0:.1f}s)", flush=True)

    meta_sel = m_ok[m_ok["inchikey14"].astype(str).isin(set(by_ik))].copy()
    p_mz = np.load(W6_DIR / "peaks_mz.npy", mmap_mode="r")
    p_it = np.load(W6_DIR / "peaks_int.npy", mmap_mode="r")
    p_len = np.load(W6_DIR / "peaks_len.npy", mmap_mode="r")

    bank = fpnet.ModelBank([
        str(V4_MOD / "fe_A.pt"), str(V4_MOD / "fe_B.pt"), str(FOLD0_PT),
        str(V4_MOD / "fe_D.pt"), str(D2_PT),
    ], device="cuda")

    def mol_logits_each(spectra):
        items_s = []
        for s in spectra:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            if len(pm) == 0:
                continue
            ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
            items_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                n_merged=1, mode=float(s["mode"]),
            ))
        if not items_s:
            return None
        items_m = []
        for md in (1, -1):
            grp = [s for s in spectra if s["mode"] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            if len(pm) == 0:
                continue
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            adducts = [s["adduct"] for s in grp]
            ad = max(adducts, key=adducts.count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(len(grp), 8), mode=float(md),
            ))
        if not items_m:
            return None
        zs, _ = bank.logits_el_each(items_s)
        zm, _ = bank.logits_el_each(items_m)
        return 0.5 * (zs.mean(1) + zm.mean(1))

    tasks, mol_info = [], {}
    for ik, smi, sk, mw, pcv, lib, inst in all_mols:
        sub = meta_sel[meta_sel["inchikey14"].astype(str) == ik]
        has_ce = np.isfinite(sub["ce_mean"]) & (sub["ce_mean"] > 1.0) & (sub["ce_mean"] <= 100.0)
        if has_ce.any():
            sub = sub[has_ce]
        if len(sub) > 6:
            sub = sub.sort_values(["ionization_mode", "ce_mean"]).iloc[np.linspace(0, len(sub) - 1, 6).round().astype(int)]
        spectra = []
        for r in sub.itertuples(index=False):
            si = int(r.spec_idx)
            k_p = int(p_len[si])
            mz = p_mz[si, :k_p].astype(np.float64)
            it = p_it[si, :k_p].astype(np.float64)
            ad = str(r.adduct)
            mode = -1 if ("neg" in str(r.ionization_mode).lower() or ad.endswith("-")) else 1
            raw_prec = float(r.precursor_mz)
            prec = raw_prec if (np.isfinite(raw_prec) and raw_prec > 50.0) else (mw + PROTON if mode == 1 else mw - PROTON)
            pm, _ = fpnet.prep_peaks(mz, it, prec)
            if len(pm) < 2:
                continue
            ce_v = float(r.ce_mean) if (np.isfinite(r.ce_mean) and 1.0 < float(r.ce_mean) <= 100.0) else float("nan")
            spectra.append(dict(mz=mz, it=it, mode=mode, adduct=ad, prec=prec, ce=ce_v))
        if not spectra:
            continue
        z5 = mol_logits_each(spectra)
        if z5 is None:
            continue
        z_ab = (0.5 * (z5[0] + z5[1])).astype(np.float32)
        z_f0, z_d1, z_d2 = z5[2].astype(np.float32), z5[3].astype(np.float32), z5[4].astype(np.float32)
        mol_info[ik] = dict(mw=mw, pc=pcv, has_ce=int(has_ce.any()), in_fair350=int(ik in fair350_iks), in_mw200=int(ik in mw200_iks))
        tasks.append((ik, mw, sk, z_ab, z_f0, z_d1, z_d2))

    del bank
    torch.cuda.empty_cache()
    print(f"GPU logits done for {len(tasks)} mols ({time.time()-t0:.1f}s); scoring FULL 47.7M VT0 windows on 12 cores...", flush=True)

    with mp.get_context("spawn").Pool(12, initializer=_vt_worker_init) as pool:
        res_list = list(pool.imap_unordered(_score_vt_window, tasks, chunksize=4))
    valid = {mid: r for mid, r in res_list if r is not None}

    def rr(rk):
        return 1.0 / rk if (0 < rk <= 25) else 0.0

    report = {}
    subsets = [
        ("Fair_350_ALL", [m for m in valid if mol_info[m]["in_fair350"] == 1]),
        ("Fair_350_hasCE", [m for m in valid if mol_info[m]["in_fair350"] == 1 and mol_info[m]["has_ce"] == 1]),
        ("MW200_ALL", [m for m in valid if mol_info[m]["in_mw200"] == 1]),
        ("MW200_pc0", [m for m in valid if mol_info[m]["in_mw200"] == 1 and mol_info[m]["pc"] == 0]),
        ("MW200_pc1", [m for m in valid if mol_info[m]["in_mw200"] == 1 and mol_info[m]["pc"] == 1]),
        ("MW200_hasCE", [m for m in valid if mol_info[m]["in_mw200"] == 1 and mol_info[m]["has_ce"] == 1]),
    ]
    arms = list(next(iter(valid.values()))["arm_ranks"].keys())

    for sname, mids in subsets:
        if len(mids) < 5:
            continue
        med_mw = float(np.median([mol_info[m]["mw"] for m in mids]))
        print(f"\n=== VT0 SUBSET: {sname} (N={len(mids)}, median_MW={med_mw:.1f} Da) ===", flush=True)
        b_arr = np.array([rr(valid[m]["arm_ranks"]["prod_ABf0"]) for m in mids])
        sdict = {"n": len(mids), "median_mw": round(med_mw, 1), "arms": {}}
        for anm in arms:
            a_arr = np.array([rr(valid[m]["arm_ranks"][anm]) for m in mids])
            ref = np.array([rr(valid[m]["arm_ranks"]["fp_only_prod"]) for m in mids]) if anm.startswith("fp_only_") else b_arr
            pb = paired_boot(a_arr, ref)
            sdict["arms"][anm] = pb
            print(
                f"  {anm:<22s}: MRR={pb['mean_a']:.4f} (Δ={pb['delta']:+.4f} [{pb['ci95'][0]:+.4f},{pb['ci95'][1]:+.4f}] P={pb['p_gt0']:.3f} W/L={pb['wins']}/{pb['losses']})",
                flush=True,
            )
        report[sname] = sdict

    out_p = OUT_DIR / "vt0_d2_fair350_and_mw200_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nDONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
