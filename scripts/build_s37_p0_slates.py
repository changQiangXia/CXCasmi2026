#!/usr/bin/env python3
"""Build S37 P0 0.531-Faithful Zero-Leakage Ruler Slates (n~1,200, 100% 0-leak for ALL 9 models).

Zero-Leakage Guarantee:
  Every molecule is strictly in `FPNet_fold0 (fold != 'train') ∩ jnliang cv_excluded_train_inchikey14`
  (0% train overlap with FPNet_fold0, V10_CV, V9_CV, V7CP, V11_CV, S35-V12-XL Stage-1, S36-V14-Depth3 Stage-1,
   ICEBERG 2.1, and GLACIER!).

3-Class Realistic CASMI 2026 Split (~32% Class-1, ~48% Class-2, ~20% Class-3):
  - Class 1 (cross-library): molecules with >=2 distinct ingest_libs in train.parquet.
    Query uses ONE library (preferring enveda-np-examples / timsTOF / gnps / pluskal);
    reference library retains ALL OTHER libraries' spectra -> real cross-library `lib_max`!
  - Class 2 (unseen-in-lib, present-in-pool): ALL self spectra masked from train.parquet;
    truth structure remains in v2-pool.
  - Class 3 (absent): ALL self spectra masked from train.parquet AND truth key14 removed from v2-pool.

Outputs (`experiments/s37_p0_ruler/`):
  - p0_molecules.parquet
  - p0_top25_slates.parquet
  - p0_top100_slates.parquet
  - p0_lib_matches.parquet
  - p0_query_spectra.pkl
  - p0_build_summary.json
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.build_cv50_ruler import compute_fpnet_f0_logits, murcko_scaf
from src.s34_downstream_rescue import SafeTautScoreKey
from src.wave10_pubchem_d2_dnx import _isolated_v4_casmi

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
F0_DIR = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet"
PC_DIR = DS_ROOT / "dmitriigluzdov-casmi26-pubchem-popularity-prior"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"
TRAIN_PQ = ROOT / "input/train.parquet"
OUT_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_ADDUCTS = {
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+",
    "[M-H2O+H]+", "[M+CH2O2-H]-", "[M+Cl]-", "[M+H-2H2O]+",
}
LIB_PREF = {
    "enveda-np-examples": 0,
    "gnps": 1,
    "pluskal_ms2": 2,
    "massbank": 3,
    "mona": 4,
    "riken": 5,
    "msdial": 6,
    "spectraverse": 7,
    "drug_plus": 8,
    "masaryk": 9,
    "enveda-180": 10,
}


def _prep_cos_vec(mz: np.ndarray, it: np.ndarray, prec: float) -> tuple[np.ndarray, np.ndarray]:
    """0.01 Da binned sqrt-intensity L2-normalized peaks below prec - 1.5."""
    m = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz < prec - 1.5) & (it > 0.0)
    if int(m.sum()) < 2:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    b = np.rint(mz[m] * 100.0).astype(np.int32)
    v = np.sqrt(it[m].astype(np.float64))
    order = np.argsort(b, kind="mergesort")
    b, v = b[order], v[order]
    ub, idx = np.unique(b, return_index=True)
    if len(ub) < len(b):
        vv = np.zeros(len(ub), dtype=np.float64)
        for k in range(len(ub)):
            j0 = idx[k]
            j1 = idx[k + 1] if k + 1 < len(ub) else len(b)
            vv[k] = v[j0:j1].max()
        b, v = ub, vv
    nrm = float(np.linalg.norm(v))
    if nrm <= 1e-12:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return b, (v / nrm).astype(np.float32)


@numba.njit(cache=True)
def _bin_cosine_1to1(b1: np.ndarray, v1: np.ndarray, b2: np.ndarray, v2: np.ndarray) -> tuple[float, int]:
    """Exact 0.01 Da +-1 bin greedy 1-to-1 cosine (matches UNIQ/V66AG library matcher)."""
    n1 = b1.shape[0]
    n2 = b2.shape[0]
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    i = 0
    j = 0
    s = 0.0
    hits = 0
    while i < n1 and j < n2:
        d = int(b1[i]) - int(b2[j])
        if -1 <= d <= 1:
            s += float(v1[i]) * float(v2[j])
            hits += 1
            i += 1
            j += 1
        elif d < -1:
            i += 1
        else:
            j += 1
    return s, hits


def _parse_ce(v) -> tuple[float, int]:
    if v is None:
        return float("nan"), 1
    try:
        arr = np.atleast_1d(np.asarray(v, dtype=np.float64)).reshape(-1)
        arr = arr[np.isfinite(arr) & (arr > 0.0) & (arr <= 500.0)]
        if len(arr) > 0:
            return float(arr.mean()), len(arr)
    except Exception:
        pass
    return float("nan"), 1


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261210)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Exact ALL-9-MODEL 0%-leak universe: FPNet fold0 held-out (split.parquet) ∩ jnliang cv_excluded
    f0_sp = pd.read_parquet(F0_DIR / "split.parquet")
    f0_ho = set(f0_sp.loc[f0_sp["fold"].isin(["hold", "np"]), "inchikey14"].astype(str).str[:14])
    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].dropna().astype(str).str[:14])
    universe = f0_ho & jn_excl
    print(f"[P0-1] Strict 0-leak universe: f0_ho={len(f0_ho)}, jn_excl={len(jn_excl)} -> inter={len(universe)}", flush=True)

    # 2. Load ALL train.parquet metadata for universe molecules
    meta_df = pd.read_parquet(
        TRAIN_PQ,
        columns=[
            "inchikey14", "ingest_lib", "normalized_smiles", "molecular_formula",
            "ionization_mode", "instrument_type", "adduct", "precursor_mz", "num_peaks",
        ],
    )
    meta_df["ik14"] = meta_df["inchikey14"].astype(str).str[:14]
    sub_m = meta_df[
        meta_df["ik14"].isin(universe)
        & meta_df["adduct"].isin(TEST_ADDUCTS)
        & (meta_df["num_peaks"] >= 3)
        & np.isfinite(meta_df["precursor_mz"])
        & (meta_df["precursor_mz"] >= 100.0)
        & (meta_df["precursor_mz"] <= 1250.0)
    ].copy()
    del meta_df

    # Also check which universe ik14 exist in v2-pool (for Class 1 & Class 2)
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet")
    pool_keys_all = set(pool_meta["key"].astype(str))
    sk = SafeTautScoreKey()

    mol_cand_rows = []
    for ik, g in sub_m.groupby("ik14", sort=True):
        smi = str(g["normalized_smiles"].iloc[0])
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        mw = float(Descriptors.ExactMolWt(mol))
        if not (100.0 <= mw <= 1200.0):
            continue
        mkey = sk(smi)
        if not mkey:
            continue
        libs = sorted(set(g["ingest_lib"].astype(str)), key=lambda x: (LIB_PREF.get(x, 99), x))
        has_tims = bool(g["instrument_type"].astype(str).str.lower().str.contains("tims").any())
        e180_only = (libs == ["enveda-180"])
        in_pool = (mkey in pool_keys_all) or (ik in pool_keys_all)
        mol_cand_rows.append(dict(
            ik14=ik,
            metric_key=mkey,
            truth_smiles=smi,
            truth_formula=rdMolDescriptors.CalcMolFormula(mol),
            truth_mass=mw,
            n_libs=len(libs),
            libs=libs,
            has_tims=has_tims,
            e180_only=e180_only,
            in_pool=in_pool,
        ))
    cand_df = pd.DataFrame(mol_cand_rows).sort_values("ik14").reset_index(drop=True)
    print(f"[P0-2] Valid candidate mols={len(cand_df)}, in_pool={cand_df['in_pool'].sum()}, "
          f"n_libs>=2={(cand_df['n_libs']>=2).sum()}, e180_only={cand_df['e180_only'].sum()}", flush=True)

    # Deterministic 3-Class assignment (~1,200 mols: ~380 Class-1, ~580 Class-2, ~240 Class-3)
    c1_pool = cand_df[(cand_df["n_libs"] >= 2) & cand_df["in_pool"]].copy()
    c1_iks = set(c1_pool["ik14"])
    rem = cand_df[~cand_df["ik14"].isin(c1_iks)].copy()
    # Cap e180_only to <=180 so biological extract NP mix dominates (~15% e180_only)
    rem_non_e180 = rem[~rem["e180_only"]].copy()
    rem_e180 = rem[rem["e180_only"]].copy()
    if len(rem_e180) > 180:
        pick_e180 = np.sort(rng.choice(len(rem_e180), size=180, replace=False))
        rem_e180 = rem_e180.iloc[pick_e180]
    rem_all = pd.concat([rem_non_e180, rem_e180], ignore_index=True).sort_values("ik14").reset_index(drop=True)
    # Assign ~240 Class-3 (absent) and remaining (~580) Class-2 (must be in_pool!)
    rem_in_pool = rem_all[rem_all["in_pool"]].copy()
    rem_not_pool = rem_all[~rem_all["in_pool"]].copy()
    n_c3_needed = max(0, 240 - len(rem_not_pool))
    perm = rng.permutation(len(rem_in_pool))
    c3_from_pool = rem_in_pool.iloc[perm[:n_c3_needed]]
    c2_df = rem_in_pool.iloc[perm[n_c3_needed:]].copy()
    if len(c2_df) > 580:
        c2_df = c2_df.iloc[:580].copy()
    c3_df = pd.concat([rem_not_pool, c3_from_pool], ignore_index=True).iloc[:240].copy()

    c1_pool["true_class"] = "class1"
    c2_df["true_class"] = "class2"
    c3_df["true_class"] = "class3"
    sel_df = pd.concat([c1_pool, c2_df, c3_df], ignore_index=True).sort_values("ik14").reset_index(drop=True)
    sel_iks = set(sel_df["ik14"])
    cls_map = dict(zip(sel_df["ik14"], sel_df["true_class"]))
    # For Class-1, pick ONE query library (preferring enveda-np-examples / timsTOF / gnps / pluskal)
    qlib_map: dict[str, str] = {}
    for r in sel_df.itertuples(index=False):
        if r.true_class == "class1":
            qlib_map[r.ik14] = r.libs[0]
        else:
            qlib_map[r.ik14] = "__ALL__"
    print(f"[P0-3] Selected N={len(sel_df)}: {sel_df['true_class'].value_counts().to_dict()} "
          f"| e180_only={sel_df['e180_only'].sum()} ({sel_df['e180_only'].mean():.1%})", flush=True)

    # 3. Extract full query spectra for the selected ~1,200 molecules from train.parquet
    t1 = time.time()
    q_rows_list = []
    pf = pq.ParquetFile(TRAIN_PQ)
    q_cols = [
        "inchikey14", "ingest_lib", "normalized_smiles", "ionization_mode",
        "instrument_type", "adduct", "precursor_mz", "ms2_mzs",
        "ms2_normalized_intensities", "collision_energy_ev", "num_peaks",
    ]
    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=q_cols).to_pandas()
        ik_s = df["inchikey14"].astype(str).str[:14]
        mask = ik_s.isin(sel_iks) & df["adduct"].isin(TEST_ADDUCTS) & (df["num_peaks"] >= 3)
        if not mask.any():
            continue
        part = df.loc[mask].copy()
        part["ik14"] = ik_s.loc[mask].values
        q_rows_list.append(part)
    q_all = pd.concat(q_rows_list, ignore_index=True)
    print(f"[P0-4] Loaded {len(q_all):,} raw spectra for {q_all['ik14'].nunique()} mols in {time.time()-t1:.1f}s", flush=True)

    with _isolated_v4_casmi(V4CODE):
        from casmi import chem as v4_chem

        ADDUCT_DELTA = {
            "[M+H]+": 1.007276466812,
            "[M-H]-": -1.007276466812,
            "[M+Na]+": 22.989218,
            "[M+NH4]+": 18.033823,
            "[M+K]+": 38.963158,
            "[M-H2O+H]+": -17.003288,
            "[M+CH2O2-H]-": 44.998201,
            "[M+Cl]-": 34.969402,
            "[M+H-2H2O]+": -35.013853,
        }

        def get_nm(prec: float, ad: str, mode: int) -> float:
            if ad in ADDUCT_DELTA:
                return float(prec - ADDUCT_DELTA[ad])
            try:
                v = v4_chem.neutral_mass(prec, ad)
                if v is not None and np.isfinite(v) and v > 20.0:
                    return float(v)
            except Exception:
                pass
            return float(prec - 1.007276 if mode == 1 else prec + 1.007276)

        specs_by_mid: dict[str, list[dict]] = {}
        cos_vecs_by_mid: dict[str, list[tuple[int, float, np.ndarray, np.ndarray, str]]] = {}
        mol_extra = {}
        for r in sel_df.itertuples(index=False):
            mid = r.ik14
            g = q_all[q_all["ik14"] == mid]
            if r.true_class == "class1":
                g = g[g["ingest_lib"].astype(str) == qlib_map[mid]]
            if len(g) == 0:
                continue
            # Prefer timsTOF / diverse CE up to 12 spectra per molecule
            slist = []
            cvecs = []
            nms = []
            pols = set()
            adducts_obs = set()
            ice_cov = False
            for sr in g.itertuples(index=False):
                pol_s = str(sr.ionization_mode or "positive").lower()
                mode = 1 if pol_s.startswith("pos") else -1
                ad_s = str(sr.adduct)
                prec = float(sr.precursor_mz)
                mz = np.asarray(sr.ms2_mzs, dtype=np.float64)
                it = np.asarray(sr.ms2_normalized_intensities, dtype=np.float64)
                ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
                if int(ok.sum()) < 3:
                    continue
                mz, it = mz[ok], it[ok]
                ce_m, ce_n = _parse_ce(sr.collision_energy_ev)
                inst = str(sr.instrument_type or "")
                slist.append(dict(
                    mz=mz, it=it, prec=prec, adduct=ad_s, mode=mode,
                    ce=ce_m, ce_n=ce_n, instrument=inst,
                    is_tims=(1.0 if "tims" in inst.lower() else 0.0),
                    ingest_lib=str(sr.ingest_lib),
                ))
                nms.append(get_nm(prec, ad_s, mode))
                pols.add("pos" if mode == 1 else "neg")
                adducts_obs.add(ad_s)
                if mode == 1 and ad_s in ("[M+H]+", "[M+Na]+"):
                    ice_cov = True
            if not slist:
                continue
            # Keep up to 12 spectra, prioritizing distinct (mode, adduct, CE bin)
            seen_b = set()
            first, rest = [], []
            for sp in slist:
                cb = int(round(sp["ce"] / 10.0)) if np.isfinite(sp["ce"]) else -1
                k = (sp["mode"], sp["adduct"], cb)
                if k not in seen_b:
                    seen_b.add(k)
                    first.append(sp)
                else:
                    rest.append(sp)
            slist = (first + rest)[:12]
            for sp in slist:
                b, v = _prep_cos_vec(sp["mz"], sp["it"], sp["prec"])
                if len(b) >= 4:
                    cvecs.append((sp["mode"], sp["prec"], b, v, sp["instrument"]))
            specs_by_mid[mid] = slist
            cos_vecs_by_mid[mid] = cvecs
            pol_str = "dual" if len(pols) == 2 else ("pos_only" if "pos" in pols else "neg_only")
            mol_extra[mid] = dict(
                q_nm=float(np.median(nms)),
                polarity=pol_str,
                n_spectra=len(slist),
                ice_covered=bool(ice_cov),
                adducts_obs=";".join(sorted(adducts_obs)),
                query_lib=qlib_map[mid],
                murcko_scaf=murcko_scaf(r.truth_smiles),
            )

    sel_df = sel_df[sel_df["ik14"].isin(specs_by_mid)].copy().reset_index(drop=True)
    for col in ["q_nm", "polarity", "n_spectra", "ice_covered", "adducts_obs", "query_lib", "murcko_scaf"]:
        sel_df[col] = [mol_extra[m][col] for m in sel_df["ik14"]]
    print(f"[P0-5] Final molecules with clean spectra: N={len(sel_df)} | "
          f"pol={sel_df['polarity'].value_counts().to_dict()} | ice_cov={sel_df['ice_covered'].sum()}", flush=True)

    # 4. REAL Spectral Library Matching against ALL 2.54M spectra in train.parquet (strictly masked, cached!)
    lib_pq_path = OUT_DIR / "p0_lib_matches.parquet"
    if lib_pq_path.exists():
        print(f"[P0-4b] Reusing cached {lib_pq_path}...", flush=True)
        lib_df_c = pd.read_parquet(lib_pq_path)
        lib_max_map = {m: 0.0 for m in sel_df["ik14"]}
        top_lib_map = {m: None for m in sel_df["ik14"]}
        for r1 in lib_df_c[lib_df_c["rank"] == 1].itertuples(index=False):
            mid_s = str(r1.molecule_id)
            if mid_s in lib_max_map:
                lib_max_map[mid_s] = float(r1.cosine)
                top_lib_map[mid_s] = (str(r1.ref_ik14), float(r1.cosine), str(r1.ref_smiles))
    else:
        t2 = time.time()
        q_by_mode: dict[int, list[tuple[float, str, np.ndarray, np.ndarray]]] = {1: [], -1: []}
        for mid, cvecs in cos_vecs_by_mid.items():
            for md, prec, b, v, _ in cvecs:
                q_by_mode[md].append((prec, mid, b, v))
        q_prec_arr = {}
        q_entries = {}
        for md in (1, -1):
            arr = sorted(q_by_mode[md], key=lambda x: x[0])
            q_entries[md] = arr
            q_prec_arr[md] = np.array([x[0] for x in arr], dtype=np.float64)

        lib_hits: dict[str, dict[str, tuple[float, int, str, str]]] = {m: {} for m in specs_by_mid}
        ref_cols = [
            "inchikey14", "ingest_lib", "normalized_smiles", "ionization_mode",
            "instrument_type", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
        ]
        n_ref_checked = 0
        for rg in range(pf.metadata.num_row_groups):
            df = pf.read_row_group(rg, columns=ref_cols).to_pandas()
            precs = df["precursor_mz"].to_numpy(dtype=np.float64)
            npk = df["num_peaks"].to_numpy(dtype=np.int64)
            modes = np.where(df["ionization_mode"].astype(str).str.lower().str.startswith("pos"), 1, -1)
            for md in (1, -1):
                qa = q_prec_arr[md]
                if len(qa) == 0:
                    continue
                rmask = (modes == md) & (npk >= 4) & np.isfinite(precs) & (precs >= 100.0)
                ridx = np.flatnonzero(rmask)
                if len(ridx) == 0:
                    continue
                rp = precs[ridx]
                tol = np.maximum(0.005, rp * 10e-6)
                lo = np.searchsorted(qa, rp - tol, side="left")
                hi = np.searchsorted(qa, rp + tol, side="right")
                hit_pos = np.flatnonzero(hi > lo)
                if len(hit_pos) == 0:
                    continue
                qe = q_entries[md]
                iks = df["inchikey14"].values
                libs = df["ingest_lib"].values
                smis = df["normalized_smiles"].values
                insts = df["instrument_type"].values
                mzs = df["ms2_mzs"].values
                its = df["ms2_normalized_intensities"].values
                for hp in hit_pos:
                    row_i = int(ridx[hp])
                    rik = str(iks[row_i])[:14]
                    rlib = str(libs[row_i])
                    rb, rv = _prep_cos_vec(
                        np.asarray(mzs[row_i], dtype=np.float64),
                        np.asarray(its[row_i], dtype=np.float64),
                        float(precs[row_i]),
                    )
                    if len(rb) < 4:
                        continue
                    n_ref_checked += 1
                    l0, h0 = int(lo[hp]), int(hi[hp])
                    for qi in range(l0, h0):
                        _, qmid, qb, qv = qe[qi]
                        if rik == qmid:
                            if cls_map[qmid] != "class1":
                                continue
                            if rlib == qlib_map[qmid]:
                                continue
                        cval, nh = _bin_cosine_1to1(qb, qv, rb, rv)
                        if nh >= 4 and cval >= 0.40:
                            d_m = lib_hits[qmid]
                            prev = d_m.get(rik)
                            if prev is None or cval > prev[0]:
                                d_m[rik] = (float(cval), int(nh), str(smis[row_i]), str(insts[row_i] or ""))
            if (rg + 1) % 3 == 0 or rg + 1 == pf.metadata.num_row_groups:
                print(f"  [lib_match] rg {rg+1}/{pf.metadata.num_row_groups}, refs_scored={n_ref_checked:,} ({time.time()-t2:.1f}s)", flush=True)

        lib_rows = []
        lib_max_map = {}
        top_lib_map = {}
        for mid in sel_df["ik14"]:
            d_m = lib_hits[mid]
            if not d_m:
                lib_max_map[mid] = 0.0
                top_lib_map[mid] = None
                continue
            ranked = sorted(d_m.items(), key=lambda kv: -kv[1][0])[:5]
            lib_max_map[mid] = float(ranked[0][1][0])
            top_lib_map[mid] = (ranked[0][0], ranked[0][1][0], ranked[0][1][2])
            for rk_i, (rik, (cv, nh, rsmi, rinst)) in enumerate(ranked, 1):
                lib_rows.append(dict(
                    molecule_id=mid, rank=rk_i, ref_ik14=rik, cosine=cv,
                    n_hits=nh, ref_smiles=rsmi, ref_instrument=rinst,
                    is_truth=(rik == mid),
                ))
        pd.DataFrame(lib_rows).to_parquet(lib_pq_path, index=False)
    sel_df["lib_max"] = [lib_max_map[m] for m in sel_df["ik14"]]
    sel_df["weak"] = (sel_df["polarity"] == "pos_only") & (sel_df["lib_max"] < 0.825)
    for cls, g in sel_df.groupby("true_class"):
        lm = g["lib_max"]
        print(f"  [lib_max {cls:6s}] n={len(g):3d} | >=0.825={(lm>=0.825).mean():.3f} | "
              f"[0.78,0.84]={((lm>=0.78)&(lm<=0.84)).mean():.3f} | med={lm.median():.3f} | weak={g['weak'].mean():.3f}", flush=True)

    # 5. Compute REAL FPNet fold0 logits (Pure FP32 on GPU)
    fp_logits = compute_fpnet_f0_logits(specs_by_mid, device=device)

    # 6. Retrieve v2-pool +-10ppm (+-30ppm fallback), score with FPNet fold0 + 0.25*pop + direct lib hit!
    t3 = time.time()
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
    pool_lsid = np.nan_to_num(np.load(PC_DIR / "pool_lsid.npy").astype(np.float32), nan=0.0, posinf=13.0, neginf=0.0)
    pool_lpmid = np.nan_to_num(np.load(PC_DIR / "pool_lpmid.npy").astype(np.float32), nan=0.0, posinf=13.0, neginf=0.0)
    pool_np = np.load(PC_DIR / "pool_np.npy").astype(np.uint8)
    pool_pop = 0.5 * pool_lsid + 0.5 * pool_lpmid

    p_mass = pool_meta["mass"].to_numpy(dtype=np.float64)
    p_order = np.argsort(p_mass, kind="mergesort")
    p_mass_s = p_mass[p_order]
    p_key = pool_meta["key"].astype(str).to_numpy()
    p_smi = pool_meta["smiles"].astype(str).to_numpy()
    p_form = pool_meta["formula"].astype(str).to_numpy()
    p_src = pool_meta["src"].to_numpy(dtype=np.int32)
    p_tsid = pool_meta["train_sid"].to_numpy(dtype=np.int64)
    p_npl = pool_meta["np_likeness"].to_numpy(dtype=np.float32)

    top25_rows, top100_rows = [], []
    hit_stats = defaultdict(lambda: [0, 0, 0, 0])  # [n, in_win, in_top100, in_top25]

    for r in sel_df.itertuples(index=False):
        mid = r.ik14
        tkey = r.metric_key
        q_nm = float(r.q_nm)
        z = fp_logits[mid]
        p_vec = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        w_log_pos = np.log(np.clip(p_vec, 1e-6, 1.0 - 1e-6))
        w_log_neg = np.log(np.clip(1.0 - p_vec, 1e-6, 1.0 - 1e-6))
        # Exact Bernoulli log-likelihood dot product: sum_b [fp_b * log p_b + (1-fp_b)*log(1-p_b)]
        # = sum_b log(1-p_b) + fp @ (log p - log(1-p)) = const + fp @ z!
        z_f32 = z.astype(np.float32)

        idx = np.empty(0, dtype=np.int64)
        for ppm in (10.0, 30.0):
            tol = max(0.005, q_nm * ppm * 1e-6)
            lo = int(np.searchsorted(p_mass_s, q_nm - tol, side="left"))
            hi = int(np.searchsorted(p_mass_s, q_nm + tol, side="right"))
            cand = p_order[lo:hi]
            if r.true_class == "class3":
                # STRICT CLASS-3: remove truth from candidate universe!
                keep = (p_key[cand] != tkey) & (p_key[cand] != mid)
                cand = cand[keep]
            if len(cand) >= 5 or ppm == 30.0:
                idx = cand
                break

        if len(idx) == 0:
            continue
        # Unpack bits for window candidates and compute FPNet log-likelihood
        bits = np.unpackbits(np.asarray(pool_fp[idx]), axis=1)[:, : len(z_f32)].astype(np.float32)
        ll = (bits @ z_f32).astype(np.float64)
        pop = pool_pop[idx].astype(np.float64)
        # V66AG main-channel score: z(fpnet_ll) + 0.25 * z(pop) (with safe std)
        ll_z = (ll - ll.mean()) / (ll.std() if ll.std() > 1e-9 else 1.0)
        pop_z = (pop - pop.mean()) / (pop.std() if pop.std() > 1e-9 else 1.0)
        v66_s = ll_z + 0.25 * pop_z

        # Inject direct library match when lib_max >= 0.70 (V66AG spectral library channel!)
        extra_cands = []
        tl = top_lib_map.get(mid)
        if tl is not None and tl[1] >= 0.70:
            l_ik, l_cos, l_smi = tl
            l_key = sk(l_smi) or l_ik
            if r.true_class == "class3" and (l_key == tkey or l_key == mid):
                tl = None  # Strict Class-3: block tautomer-equivalent ref hit!
            else:
                l_bonus = 20.0 + l_cos if l_cos >= 0.80 else (float(v66_s.max()) + 1.5 * (l_cos - 0.70) * 10.0)
                extra_cands.append((l_key, l_smi, l_bonus, float(ll.max()), -1, 0.0, 1, True))

        # Merge & deduplicate by tautomer-canonical metric_key
        order = np.argsort(-v66_s, kind="mergesort")
        best_by_key: dict[str, tuple] = {}
        for ec in extra_cands:
            best_by_key[ec[0]] = ec

        # Check truth in full window
        win_keys = set(p_key[idx].tolist())
        truth_in_win = (tkey in win_keys) or (mid in win_keys) or (tl is not None and tl[0] == mid and tl[1] >= 0.70)

        for oi in order[:250]:
            pid = int(idx[oi])
            smi = p_smi[pid]
            ck = p_key[pid]
            sc_v = float(v66_s[oi])
            ll_v = float(ll[oi])
            in_tr = bool(p_tsid[pid] >= 0)
            prev = best_by_key.get(ck)
            if prev is None or sc_v > prev[2]:
                best_by_key[ck] = (ck, smi, sc_v, ll_v, pid, float(pop[oi]), int(pool_np[pid]), in_tr)

        ranked = sorted(best_by_key.values(), key=lambda x: -x[2])
        truth_rk = 999
        for rk, tup in enumerate(ranked[:100], 1):
            ck, smi, sc_v, ll_v, pid, pop_v, np_v, in_tr = tup
            is_t = int(ck == tkey or ck == mid)
            if is_t and truth_rk == 999:
                truth_rk = rk
            if pid >= 0:
                fm = p_form[pid]
                mw_c = float(p_mass[pid])
            else:
                mol_c = Chem.MolFromSmiles(smi)
                fm = rdMolDescriptors.CalcMolFormula(mol_c) if mol_c is not None else ""
                mw_c = float(Descriptors.ExactMolWt(mol_c)) if mol_c is not None else q_nm
            row_d = dict(
                molecule_id=mid,
                true_class=r.true_class,
                polarity=r.polarity,
                weak=bool(r.weak),
                ice_covered=bool(r.ice_covered),
                lib_max=float(r.lib_max),
                base_rank=rk,
                cand_key=ck,
                smiles=smi,
                formula=fm,
                exact_mass=mw_c,
                v66_score=sc_v,
                fpnet_f0_ll=ll_v,
                pool_pid=pid,
                pop_prior=pop_v,
                np_flags=np_v,
                in_train=bool(in_tr),
                label=is_t,
            )
            top100_rows.append(row_d)
            if rk <= 25:
                top25_rows.append(row_d)

        hs = hit_stats[r.true_class]
        hs[0] += 1
        hs[1] += int(truth_in_win)
        hs[2] += int(truth_rk <= 100)
        hs[3] += int(truth_rk <= 25)

    assert hit_stats["class3"][3] == 0, f"Class-3 leak detected: {hit_stats['class3']}"
    t25_df = pd.DataFrame(top25_rows)
    t100_df = pd.DataFrame(top100_rows)
    sel_df.to_parquet(OUT_DIR / "p0_molecules.parquet", index=False)
    t25_df.to_parquet(OUT_DIR / "p0_top25_slates.parquet", index=False)
    t100_df.to_parquet(OUT_DIR / "p0_top100_slates.parquet", index=False)
    with open(OUT_DIR / "p0_query_spectra.pkl", "wb") as f:
        pickle.dump(specs_by_mid, f)

    # Print exact baseline summary
    mrr_all = []
    r1_all = []
    r2_all = []
    weak_r2_25 = []
    nonweak_r2 = []
    for mid, g in t25_df.groupby("molecule_id", sort=False):
        pos = g[g["label"] == 1]
        rk = int(pos["base_rank"].iloc[0]) if len(pos) > 0 else 999
        rr = 1.0 / rk if rk <= 25 else 0.0
        is_w = bool(g["weak"].iloc[0])
        mrr_all.append(rr)
        r1_all.append(1.0 if rk == 1 else 0.0)
        r2_all.append(0.5 if rk == 2 else 0.0)
        if is_w:
            weak_r2_25.append(rr if rk >= 2 else 0.0)
        else:
            nonweak_r2.append(0.5 if rk == 2 else 0.0)

    summary = dict(
        n_mols=int(len(sel_df)),
        elapsed_s=round(time.time() - t0, 1),
        class_counts=sel_df["true_class"].value_counts().to_dict(),
        hit_stats={k: dict(n=v[0], in_win=v[1], r100=v[2], r25=v[3]) for k, v in hit_stats.items()},
        base_v66_mrr25=round(float(np.mean(mrr_all)), 5),
        base_v66_top1=round(float(np.mean(r1_all)), 5),
        base_v66_r2_mass=round(float(np.mean(r2_all)), 5),
        weak_frac=round(float(sel_df["weak"].mean()), 4),
        weak_r2_25_mass=round(float(np.mean(weak_r2_25)) * float(sel_df["weak"].mean()), 5),
        nonweak_r2_share_of_score=round(
            (float(np.mean(nonweak_r2)) * float((~sel_df["weak"]).mean())) / max(float(np.mean(mrr_all)), 1e-9), 4
        ),
    )
    (OUT_DIR / "p0_build_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== S37 P0 RULER SLATES BUILT ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
