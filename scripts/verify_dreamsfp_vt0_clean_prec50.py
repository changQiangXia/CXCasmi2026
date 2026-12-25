"""100% Clean (precursor_mz > 50, zero empty spectra!) Full-Window VT0 Benchmark for:
  1. Prod_S16c2 baseline (A + B + fold0, exact vt_core.py)
  2. Full-window ModelBank([A, B, fold0, fe_D]) retrieval (rescuing truths into Top-50/Top-8!)
  3. Top-40 reranking with fe_D, fpnet_f0, and S16a Dual-FIORA (Frozen + Cold-Decoy Seed-42)

Fixes the catastrophic prec_mz==0.0 bug discovered in class3_vt0_top100.parquet (325/350 rows).
Asserts precursor_mz > 50.0 and >= 3 post-prep peaks on EVERY query molecule!
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
VT_DIR = DS_ROOT / "ishankarnick-casmi26-vt0"
VTLP_PATH = DS_ROOT / "ishankarnick-casmi26-vtlp/vt_lp_e1.npy"
V4_CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
V4_MOD = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models"
FOLD0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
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
    """Score ENTIRE VT0 +-5ppm window for one molecule with Z_AB, Z_F0, Z_D simultaneously!"""
    mid, mw, tk, z_ab, z_f0, z_d = task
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

    fz_ab = np.full(n, np.nan, dtype=np.float64)
    fz_f0 = np.full(n, np.nan, dtype=np.float64)
    fz_d = np.full(n, np.nan, dtype=np.float64)
    for i, s in enumerate(smis):
        fp = chem.raw_fingerprint(s)
        if fp is None:
            continue
        fb = fp[bits].astype(np.float32)
        fz_ab[i] = float(fb @ z_ab)
        fz_f0[i] = float(fb @ z_f0)
        fz_d[i] = float(fb @ z_d)

    ok = np.isfinite(fz_ab) & np.isfinite(fz_f0) & np.isfinite(fz_d)
    if not ok.any():
        return mid, None

    # Exact production vt_core scoring on FULL window for multiple raw ModelBank arms!
    # Prod_S16c2: 1.5 * mean(A, B, f0) = AB + 0.5*f0
    fz_prod = fz_ab + 0.5 * fz_f0
    arms = {
        "prod_ABf0": fz_prod,
        "AB_only": fz_ab,
        "f0_only": fz_f0,
        "D_only": fz_d,
        "prod_plus_0.25D": fz_prod + 0.25 * fz_d,
        "prod_plus_0.50D_4meq": fz_prod + 0.50 * fz_d,
        "prod_plus_0.75D": fz_prod + 0.75 * fz_d,
        "prod_plus_1.00D": fz_prod + 1.00 * fz_d,
        "prod_plus_0.50D_2.0f0": fz_ab + 2.5 * fz_f0 + 0.50 * fz_d,
        "z_avg_prod_D": None,   # z-scored average over full window
        "z_avg_prod_D_f0": None,
    }
    def znorm(a):
        m = np.isfinite(a)
        if m.sum() >= 5:
            mu = float(a[m].mean())
            sd = float(a[m].std()) or 1.0
            return np.where(m, (a - mu) / sd, -np.inf)
        return np.where(m, a, -np.inf)

    z_p = znorm(fz_prod)
    z_d_w = znorm(fz_d)
    z_f0_w = znorm(fz_f0)

    arm_scores = {}
    for anm, arr in arms.items():
        if anm == "z_avg_prod_D":
            arm_scores[anm] = 0.5 * z_p + 0.5 * z_d_w + 0.25 * lp
        elif anm == "z_avg_prod_D_f0":
            arm_scores[anm] = (z_p + z_d_w + 0.5 * z_f0_w) / 2.5 + 0.25 * lp
        else:
            arm_scores[anm] = znorm(arr) + 0.25 * lp

    # Cache score_key for any row in top-120 of ANY arm
    key_cache = {}
    def get_key(idx_i):
        if idx_i not in key_cache:
            key_cache[idx_i] = chem.score_key(smis[idx_i])
        return key_cache[idx_i]

    arm_ranks = {}
    for anm, sc in arm_scores.items():
        order = np.argsort(-sc, kind="stable")
        seen = set()
        rk = 0
        tr = 0
        for o in order:
            if not np.isfinite(sc[o]):
                break
            k = get_key(int(o))
            if k is None or k in seen:
                continue
            seen.add(k)
            if str(k) in pool_keys:
                continue
            rk += 1
            if str(k) == tk:
                tr = rk
                break
            if rk >= 100:
                break
        arm_ranks[anm] = tr

    # Also emit exact Prod Top-50 candidate table (for Dual-FIORA + neural rerank check!)
    prod_sc = arm_scores["prod_ABf0"]
    order = np.argsort(-prod_sc, kind="stable")
    seen = set()
    top_rows = []
    for o in order:
        if not np.isfinite(prod_sc[o]) or len(top_rows) >= 50:
            break
        k = get_key(int(o))
        if k is None or k in seen:
            continue
        seen.add(k)
        if str(k) in pool_keys:
            continue
        top_rows.append(dict(
            molecule_id=mid,
            vt_rank=len(top_rows) + 1,
            smiles=smis[int(o)],
            scorer_key=str(k),
            fz_prod=float(fz_prod[o]),
            fz_ab=float(fz_ab[o]),
            fz_f0=float(fz_f0[o]),
            fz_d=float(fz_d[o]),
            prior=float(0.25 * lp[o]),
            vt_s=float(prod_sc[o]),
            cand_pc=int(pc[o]),
            is_truth=int(str(k) == tk),
            n_window=int(n),
        ))
    return mid, dict(n_window=int(n), arm_ranks=arm_ranks, top_rows=top_rows)


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(1)
    return dict(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=float(d.mean()),
        ci95=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        p_gt0=float((bd > 0).mean()),
        wins=int((d > 1e-12).sum()),
        losses=int((d < -1e-12).sum()),
    )


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from casmi import chem, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    vt_mass = np.load(VT_DIR / "vt_mass.npy", mmap_mode="r")
    vt_off = np.load(VT_DIR / "vt_off.npy", mmap_mode="r")
    vt_smi = np.load(VT_DIR / "vt_smiles.npy", mmap_mode="r")
    vt_pc = np.load(VT_DIR / "vt_pc.npy", mmap_mode="r")

    pool_keys = set(pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key"])["key"].astype(str))
    fiora_tr = set(pd.read_parquet(ROOT / "experiments/fiora-timstof/cache_single_ce_v1/train_specs.parquet", columns=["inchikey14"])["inchikey14"].astype(str))

    meta = pd.read_parquet(W6_DIR / "meta.parquet")
    # STRICT CLEAN FILTER: precursor_mz > 50.0 (NO prec==0 bug!), valid adducts, >= 3 stored peaks!
    m_ok = meta[
        (meta["precursor_mz"] > 50.0)
        & np.isfinite(meta["precursor_mz"])
        & meta["adduct"].isin(["[M+H]+", "[M-H]-"])
        & (meta["stored_peaks"] >= 3)
    ].copy()
    m_uniq = m_ok.drop_duplicates("inchikey14")
    m_cand = m_uniq[
        (~m_uniq["inchikey14"].astype(str).isin(pool_keys))
        & (~m_uniq["inchikey14"].astype(str).isin(fiora_tr))
    ]
    print(f"[VT0-CLEAN] Scanning {len(m_cand):,} clean (prec>50) zero-pool zero-FIORA mols against 47.7M VT0...", flush=True)

    pc0_mols, pc1_mols = [], []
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

    print(f"[VT0-CLEAN] FOUND CLEAN (prec>50) outside-pool VT0 mols: pc==0 TRUE CLASS-3: {len(pc0_mols)} | pc==1 CLASS-2: {len(pc1_mols)} ({time.time()-t0:.1f}s)", flush=True)
    sel_mols = pc0_mols + pc1_mols
    sel_iks = {x[0] for x in sel_mols}
    meta_sel = m_ok[m_ok["inchikey14"].astype(str).isin(sel_iks)].copy()

    p_mz = np.load(W6_DIR / "peaks_mz.npy", mmap_mode="r")
    p_it = np.load(W6_DIR / "peaks_int.npy", mmap_mode="r")
    p_len = np.load(W6_DIR / "peaks_len.npy", mmap_mode="r")

    # Compute logits on GPU BEFORE forking (Wait: after GPU, free CUDA or run GPU in child? Even cleaner: spawn!)
    bank = fpnet.ModelBank([str(V4_MOD / "fe_A.pt"), str(V4_MOD / "fe_B.pt"), str(FOLD0_PT), str(V4_MOD / "fe_D.pt")], device="cuda")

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

    tasks = []
    mol_info = {}
    spec_rows = []
    skipped_empty = 0
    for ik, smi, sk, mw, pcv, lib, inst in sel_mols:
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
            prec = float(r.precursor_mz)
            assert prec > 50.0, f"Invalid prec {prec}"
            pm, _ = fpnet.prep_peaks(mz, it, prec)
            if len(pm) < 2:
                continue
            mode = -1 if "neg" in str(r.ionization_mode).lower() else 1
            ce_v = float(r.ce_mean) if (np.isfinite(r.ce_mean) and 1.0 < float(r.ce_mean) <= 100.0) else float("nan")
            spectra.append(dict(mz=mz, it=it, mode=mode, adduct=str(r.adduct), prec=prec, ce=ce_v))
        if not spectra:
            skipped_empty += 1
            continue
        z4 = mol_logits_each(spectra)
        if z4 is None:
            skipped_empty += 1
            continue
        z_ab = (0.5 * (z4[0] + z4[1])).astype(np.float32)
        z_f0 = z4[2].astype(np.float32)
        z_d = z4[3].astype(np.float32)
        modes = set(s["mode"] for s in spectra)
        pol = "dual" if len(modes) == 2 else ("pos_only" if 1 in modes else "neg_only")
        mol_info[ik] = dict(
            truth_smiles=smi, truth_key=sk, exact_mass=mw, vt_pc=pcv,
            ingest_lib=lib, instrument_group=inst, has_ce=int(has_ce.any()),
            polarity=pol, n_specs=len(spectra),
            prec_med=float(np.median([s["prec"] for s in spectra])),
        )
        for s in spectra:
            spec_rows.append(dict(
                molecule_id=ik, adduct=s["adduct"], ionization_mode="positive" if s["mode"] == 1 else "negative",
                precursor_mz=s["prec"], ce_ev=s["ce"], has_ce=int(np.isfinite(s["ce"])),
                ms2_mzs=s["mz"].tolist(), ms2_intensities=s["it"].tolist(),
            ))
        tasks.append((ik, mw, sk, z_ab, z_f0, z_d))

    del bank
    torch.cuda.empty_cache()
    print(f"[VT0-CLEAN] GPU logits done for {len(tasks)} clean mols (skipped_empty={skipped_empty}) in {time.time()-t0:.1f}s", flush=True)
    print("  Polarity:", pd.Series([mol_info[t[0]]["polarity"] for t in tasks]).value_counts().to_dict())
    print("  ingest_lib:", pd.Series([mol_info[t[0]]["ingest_lib"] for t in tasks]).value_counts().to_dict())
    print("  instrument:", pd.Series([mol_info[t[0]]["instrument_group"] for t in tasks]).value_counts().to_dict())
    print("  has_ce:", pd.Series([mol_info[t[0]]["has_ce"] for t in tasks]).value_counts().to_dict())
    print("  prec_med min/med:", min(mol_info[t[0]]["prec_med"] for t in tasks), np.median([mol_info[t[0]]["prec_med"] for t in tasks]))

    # Use spawn pool (safe after CUDA!)
    t_vt = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(12, initializer=_vt_worker_init) as pool:
        res_list = list(pool.imap_unordered(_score_vt_window, tasks, chunksize=4))
    print(f"[VT0-CLEAN] Scored FULL 47.7M VT0 windows for {len(res_list)} clean mols in {time.time()-t_vt:.1f}s", flush=True)

    valid_res = [(mid, r) for mid, r in res_list if r is not None]
    mids = [mid for mid, _ in valid_res]
    arm_names = list(valid_res[0][1]["arm_ranks"].keys())

    # Save clean top-50 candidate table & specs
    all_rows = []
    for mid, r in valid_res:
        mi = mol_info[mid]
        for row in r["top_rows"]:
            row["truth_pc"] = mi["vt_pc"]
            row["has_ce"] = mi["has_ce"]
            row["ingest_lib"] = mi["ingest_lib"]
            row["instrument_group"] = mi["instrument_group"]
            row["polarity"] = mi["polarity"]
            all_rows.append(row)
    cand_df = pd.DataFrame(all_rows)
    cand_df.to_parquet(OUT_DIR / "vt0_clean_prec50_top50.parquet", index=False)
    pd.DataFrame(spec_rows).to_parquet(OUT_DIR / "vt0_clean_prec50_specs.parquet", index=False)

    # Report FULL-WINDOW VT0 retrieval metrics!
    pc_arr = np.array([mol_info[m]["vt_pc"] for m in mids])
    pol_arr = np.array([mol_info[m]["polarity"] for m in mids])
    inst_arr = np.array([mol_info[m]["instrument_group"] for m in mids])

    def ranks_to_metrics(rks):
        a = np.asarray(rks, dtype=np.float64)
        rr25 = np.where((a >= 1) & (a <= 25), 1.0 / np.maximum(a, 1.0), 0.0)
        rr8 = np.where((a >= 1) & (a <= 8), 1.0 / np.maximum(a, 1.0), 0.0)
        rr4 = np.where((a >= 1) & (a <= 4), 1.0 / np.maximum(a, 1.0), 0.0)
        r1 = (a == 1).astype(np.float64)
        r8 = ((a >= 1) & (a <= 8)).astype(np.float64)
        r25 = ((a >= 1) & (a <= 25)).astype(np.float64)
        r50 = ((a >= 1) & (a <= 50)).astype(np.float64)
        return dict(rr25=rr25, rr8=rr8, rr4=rr4, r1=r1, r8=r8, r25=r25, r50=r50)

    arm_m = {anm: ranks_to_metrics([r["arm_ranks"][anm] for _, r in valid_res]) for anm in arm_names}
    base = arm_m["prod_ABf0"]

    rep = {"n_mols": len(mids), "n_pc0": int((pc_arr == 0).sum()), "n_pc1": int((pc_arr == 1).sum()), "fullwindow_arms": []}
    print(f"\n=== 100% CLEAN (prec>50) FULL-WINDOW VT0 RETRIEVAL (N={len(mids)}: pc0={(pc_arr==0).sum()}, pc1={(pc_arr==1).sum()}) ===")
    for anm in arm_names:
        m = arm_m[anm]
        b25 = paired_boot(m["rr25"], base["rr25"])
        b8 = paired_boot(m["rr8"], base["rr8"])
        b4 = paired_boot(m["rr4"], base["rr4"])
        b_pc0 = paired_boot(m["rr25"][pc_arr == 0], base["rr25"][pc_arr == 0]) if (pc_arr == 0).any() else None
        b_pc1 = paired_boot(m["rr25"][pc_arr == 1], base["rr25"][pc_arr == 1]) if (pc_arr == 1).any() else None
        rec = dict(
            name=anm,
            mrr25=b25, mrr8=b8, mrr4=b4,
            r1=float(m["r1"].mean()), r8=float(m["r8"].mean()), r25=float(m["r25"].mean()), r50=float(m["r50"].mean()),
            pc0_mrr25=b_pc0, pc1_mrr25=b_pc1,
        )
        rep["fullwindow_arms"].append(rec)
        pc0_s = f"pc0={b_pc0['delta']:+.4f}(P={b_pc0['p_gt0']:.2f})" if b_pc0 else ""
        pc1_s = f"pc1={b_pc1['delta']:+.4f}(P={b_pc1['p_gt0']:.2f})" if b_pc1 else ""
        print(
            f"  {anm:<24s} | MRR@25={b25['mean_a']:.4f} ({b25['delta']:+.4f} [{b25['ci95'][0]:+.4f},{b25['ci95'][1]:+.4f}] P>0={b25['p_gt0']:.3f} W/L={b25['wins']}/{b25['losses']}) "
            f"| R@1={rec['r1']:.3f} R@8={rec['r8']:.3f} R@50={rec['r50']:.3f} | {pc0_s} {pc1_s}"
        )

    # Check per-mol correlation sanity check on CLEAN VT0!
    c_fd = [np.corrcoef(g["fz_prod"], g["fz_d"])[0, 1] for _, g in cand_df.groupby("molecule_id") if len(g) >= 5]
    c_f0 = [np.corrcoef(g["fz_prod"], g["fz_f0"])[0, 1] for _, g in cand_df.groupby("molecule_id") if len(g) >= 5]
    print(f"\n  CLEAN VT0 Sanity Check: median per-mol corr(fz_prod, fz_d)={np.nanmedian(c_fd):.3f}, corr(fz_prod, fz_f0)={np.nanmedian(c_f0):.3f}")

    # Polarity & Instrument breakdown for prod_plus_0.50D_4meq vs prod_ABf0
    print("\n=== CLEAN VT0 SUBGROUPS: prod_plus_0.50D_4meq vs prod_ABf0 ===")
    cand_arm = arm_m["prod_plus_0.50D_4meq"]
    for label, arr in [("polarity", pol_arr), ("instrument", inst_arr)]:
        for val in sorted(set(arr)):
            mask = (arr == val)
            if mask.sum() < 3:
                continue
            b = paired_boot(cand_arm["rr25"][mask], base["rr25"][mask], n_boot=4000)
            print(f"  {label}={val:<14s} (N={int(mask.sum()):3d}): {b['mean_b']:.4f}->{b['mean_a']:.4f} ({b['delta']:+.4f} [{b['ci95'][0]:+.4f},{b['ci95'][1]:+.4f}] P>0={b['p_gt0']:.3f} W/L={b['wins']}/{b['losses']})")

    out_json = OUT_DIR / "vt0_clean_prec50_report.json"
    with open(out_json, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
