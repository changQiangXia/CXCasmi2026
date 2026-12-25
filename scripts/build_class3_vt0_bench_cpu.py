#!/usr/bin/env python3
"""Build a Statistically Powered, 100% Truly Outside-Pool (chem.score_key NOT in pool_keys!)
Zero-FIORA-Overlap Real Class-3 (pc==0) & Class-2 (pc==1) VT0 Top-100 Benchmark on CPU!"""
from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
VT_DIR = DS_ROOT / "ishankarnick-casmi26-vt0"
VTLP_PATH = DS_ROOT / "ishankarnick-casmi26-vtlp/vt_lp_e1.npy"
V3_CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v3-models/code"
V3_MOD = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v3-models"
FOLD0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
VT_CORE_DIR = ROOT / "experiments/panel-vt-gap-20261203/runtime"
W6_DIR = ROOT / "data/wave6_extra_real"
OUT_DIR = ROOT / "experiments/bet1-class3-vt0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V3_CODE))
sys.path.insert(0, str(VT_CORE_DIR))


def main() -> None:
    t0 = time.time()
    from casmi import chem, fpnet
    import vt_core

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
    print(f"[VT0-C3-FULL] Scanning {len(m_cand):,} zero-pool zero-FIORA mols against 47.7M VT0...", flush=True)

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
                continue  # strictly outside pool even after tautomer canonicalization!
            j = smis.index(t_can)
            pcv = int(vt_pc[lo + j])
            rec = (str(r.inchikey14), smi, str(sk), mw, pcv, str(r.ingest_lib), str(r.instrument_group))
            if pcv == 0:
                pc0_mols.append(rec)
            else:
                pc1_mols.append(rec)

    print(f"[VT0-C3-FULL] TRULY outside-pool (post-tautomer!): pc==0 TRUE CLASS-3: {len(pc0_mols)} | pc==1 CLASS-2: {len(pc1_mols)} ({time.time()-t0:.1f}s)", flush=True)
    sel_mols = pc0_mols[:200] + pc1_mols[:150]
    sel_iks = {x[0] for x in sel_mols}
    meta_sel = m_ok[m_ok["inchikey14"].astype(str).isin(sel_iks)].copy()

    p_mz = np.load(W6_DIR / "peaks_mz.npy", mmap_mode="r")
    p_it = np.load(W6_DIR / "peaks_int.npy", mmap_mode="r")
    p_len = np.load(W6_DIR / "peaks_len.npy", mmap_mode="r")

    bank = fpnet.ModelBank([str(V3_MOD / "fpnet_0.pt"), str(V3_MOD / "fpnet_1.pt"), str(FOLD0_PT)], device="cpu")
    t_fp = time.time()
    tasks, spec_rows = [], []
    mol_info = {}
    for ik, smi, sk, mw, pcv, lib, inst in sel_mols:
        sub = meta_sel[meta_sel["inchikey14"].astype(str) == ik]
        # Prefer valid-CE spectra first if available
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
            mode = -1 if "neg" in str(r.ionization_mode).lower() else 1
            ce_v = float(r.ce_mean) if (np.isfinite(r.ce_mean) and 1.0 < float(r.ce_mean) <= 100.0) else float("nan")
            spectra.append(dict(mz=mz, it=it, mode=mode, adduct=str(r.adduct), prec=float(r.precursor_mz), ce=ce_v, ce_n=1))
            spec_rows.append(
                dict(
                    molecule_id=ik,
                    adduct=str(r.adduct),
                    ionization_mode=str(r.ionization_mode),
                    precursor_mz=float(r.precursor_mz),
                    ce_ev=ce_v,
                    has_ce=int(np.isfinite(ce_v)),
                    ms2_mzs=mz.tolist(),
                    ms2_intensities=it.tolist(),
                )
            )
        z = vt_core.molecule_logits(bank, spectra)
        if z is None:
            continue
        mol_info[ik] = dict(truth_smiles=smi, truth_key=sk, exact_mass=mw, vt_pc=pcv, ingest_lib=lib, instrument_group=inst, has_ce=int(has_ce.any()))
        tasks.append((ik, mw, z, []))
    print(f"[VT0-C3-FULL] FPNet logits done for {len(tasks)} mols ({len(spec_rows)} specs) in {time.time()-t_fp:.1f}s", flush=True)

    cfg = dict(ERR_LO=-5.0, ERR_HI=5.0, W_TF=0.0, W_NP=0.0, W_LP=0.25, LP_PATH=str(VTLP_PATH), K=100, SKIP_PC=False)
    t_vt = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(
        10,
        initializer=vt_core.init_worker,
        initargs=(str(VT_DIR), str(POOL_DIR / "fp_bits.npy"), str(POOL_DIR / "pool_meta.parquet"), str(V3_CODE), [0.0] * 64, cfg),
    ) as pool:
        results = list(pool.imap_unordered(vt_core.score_one_safe, tasks, chunksize=4))
    print(f"[VT0-C3-FULL] VT0 scored {len(results)} mols (K=100) in {time.time()-t_vt:.1f}s", flush=True)

    cand_rows = []
    for mid, rec in results:
        if rec is None or not rec.get("smiles"):
            continue
        mi = mol_info[mid]
        tk = mi["truth_key"]
        for rk, (s, k, fz, pr, sc, pc_f) in enumerate(
            zip(rec["smiles"], rec["keys"], rec["fz"], rec["prior"], rec["s"], rec["pc"]), 1
        ):
            cand_rows.append(
                dict(
                    molecule_id=mid,
                    vt_rank=rk,
                    smiles=str(s),
                    scorer_key=str(k),
                    fz=float(fz),
                    fz_mean=float(rec["fz_mean"]),
                    fz_sd=float(rec["fz_sd"]),
                    prior=float(pr),
                    vt_s=float(sc),
                    cand_pc=int(pc_f),
                    truth_pc=int(mi["vt_pc"]),
                    has_ce=int(mi["has_ce"]),
                    n_window=int(rec["n_window"]),
                    is_truth=int(str(k) == tk),
                    ingest_lib=mi["ingest_lib"],
                    instrument_group=mi["instrument_group"],
                )
            )
    cand_df = pd.DataFrame(cand_rows)
    spec_df = pd.DataFrame(spec_rows)
    cand_df.to_parquet(OUT_DIR / "class3_vt0_top100.parquet", index=False)
    spec_df.to_parquet(OUT_DIR / "class3_vt0_top100_specs.parquet", index=False)

    for pc_flag, label in [(0, "TRUE CLASS-3 (pc==0, NOT in PubChem)"), (1, "CLASS-2 ZERO-POOL (pc==1)")]:
        sub = cand_df[cand_df["truth_pc"] == pc_flag]
        rks = []
        for mid, g in sub.groupby("molecule_id", sort=False):
            g = g.sort_values("vt_rank")
            pos = np.where(g["is_truth"].to_numpy() == 1)[0]
            rks.append(int(pos[0] + 1) if len(pos) else 999)
        a = np.asarray(rks)
        print(
            f"[BASELINE VT0 K=100] {label:38s} (N={len(a):3d}, med_win={sub.groupby('molecule_id')['n_window'].first().median():.0f}): "
            f"MRR25={np.mean(np.where(a<=25,1/a,0)):.4f} | R@1={np.mean(a==1):.3f} | R@5={np.mean(a<=5):.3f} | "
            f"R@8={np.mean(a<=8):.3f} | R@25={np.mean(a<=25):.3f} | R@50={np.mean(a<=50):.3f} | R@100={np.mean(a<=100):.3f}",
            flush=True,
        )
    print(f"Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
