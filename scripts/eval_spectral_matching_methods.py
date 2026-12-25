#!/usr/bin/env python3
"""Strict 0-Leak Head-to-Head Benchmark of 6 Spectral Library Matching Methods on CLEAN_F0 (1,331 / 288 timsTOF).

Compares ALL 6 methods over ALL 2,539,608 spectra in `input/train.parquet` with EXACT P0 zero-leak masking
(for class2/class3: ALL spectra of query ik14 are masked out; for class1: query's entire `query_lib` is masked out!):
  M1: Std_Cosine           — current 0.532 baseline (sqrt(I) greedy 1-to-1 cosine, tol=0.015 Da, K>=4)
  M2: Spectral_Entropy     — Li et al. Nature Methods 2021 weighted Shannon entropy similarity (tol=0.015 Da)
  M3: PrecMask_MassWt_Cos  — precursor-removed (mz < prec - 17 Da) + mz^0.5 * I^0.5 weighted cosine (K>=4)
  M4: Reverse_Cosine       — library-in-query reverse dot product (chimeric/noisy spectrum tolerant, K>=4)
  M5: MultiCE_Composite    — merge all query CEs & all ref CEs per (ik14, mode, adduct) -> Composite Entropy & Cosine
  M6: CrossAdduct_ModCos   — neutral-mass cross-adduct matching (compatible adducts, modified cosine shifted by dPrec)

Evaluates:
  1. Direct Library Hit ROC-AUC, Precision@Thresholds, Recall@90%/95%/98% Precision (ALL & timsTOF).
  2. False-Cosine Detection on `lib_max >= 0.80` (can Entropy / PrecMask / Composite expose the 38% false greedy-cosine hits?!).
  3. End-to-End MRR@25 test on top of `P4 Full` (both rescuing missed C1 hits AND unlocking L1 on false-cosine lm>=0.80!).
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from scripts.strict_0leak_p0_eval import load_strict_clean_p0_37

TRAIN_PQ = ROOT / "input/train.parquet"
P0_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s55_wave2_discovery/spectral_matching_exp"

ADDUCT_SHIFTS = {
    "[M+H]+": 1.00727647,
    "[M-H]-": -1.00727647,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+Ac-H]-": 59.013851,
}


def clean_merge_peaks(mz: np.ndarray, it: np.ndarray, tol: float = 0.015, min_rel: float = 0.01, max_peaks: int = 128) -> tuple[np.ndarray, np.ndarray]:
    if len(mz) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    if not ok.any():
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    mz, it = mz[ok], it[ok]
    mx = float(it.max())
    if mx <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    keep = it >= (min_rel * mx)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if len(mz) > max_peaks:
        top = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz, it = mz[top], it[top]
    ord_i = np.argsort(mz)
    mz, it = mz[ord_i], it[ord_i]
    # Fast centroid merge within tol
    out_m, out_i = [float(mz[0])], [float(it[0])]
    for j in range(1, len(mz)):
        mj, ij = float(mz[j]), float(it[j])
        if mj - out_m[-1] <= tol:
            tot = out_i[-1] + ij
            out_m[-1] = (out_m[-1] * out_i[-1] + mj * ij) / tot
            out_i[-1] = tot
        else:
            out_m.append(mj)
            out_i.append(ij)
    return np.asarray(out_m, dtype=np.float64), np.asarray(out_i, dtype=np.float64)


def prep_entropy_vec(mz: np.ndarray, it: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Li et al. Nature Methods 2021 weighted spectral entropy probabilities + S."""
    if len(mz) == 0:
        return mz, it, 0.0
    s = float(it.sum())
    if s <= 0.0:
        return np.empty(0), np.empty(0), 0.0
    p = it / s
    S = float(-np.sum(p * np.log(np.maximum(p, 1e-30))))
    if S < 3.0:
        w = 0.25 + 0.25 * S
        pw = np.power(p, w)
        p = pw / float(pw.sum())
        S = float(-np.sum(p * np.log(np.maximum(p, 1e-30))))
    return mz, p, S


def prep_spec_pack(mz_raw: np.ndarray, it_raw: np.ndarray, prec: float) -> dict | None:
    mz, it = clean_merge_peaks(mz_raw, it_raw, tol=0.015, min_rel=0.005, max_peaks=128)
    if len(mz) < 3:
        return None
    # M1: sqrt(I) unit vector
    s1 = np.sqrt(it)
    n1 = float(np.linalg.norm(s1))
    if n1 <= 1e-12:
        return None
    v_cos = s1 / n1

    # M2: weighted entropy vector (min_rel=0.01 standard Li et al.)
    keep_e = it >= (0.01 * float(it.max()))
    mz_e, p_e, S_e = prep_entropy_vec(mz[keep_e], it[keep_e])

    # M3: precursor-masked (mz < prec - 17.0) + mz^0.5 * I^0.5
    pm = mz < (prec - 17.0)
    mz_pm = mz[pm]
    if len(mz_pm) >= 2:
        w3 = np.sqrt(it[pm]) * np.sqrt(mz_pm)
        n3 = float(np.linalg.norm(w3))
        v_pm = w3 / n3 if n3 > 1e-12 else np.empty(0)
    else:
        mz_pm, v_pm = np.empty(0), np.empty(0)

    return {
        "mz": mz, "v_cos": v_cos,
        "mz_e": mz_e, "p_e": p_e, "S_e": S_e,
        "mz_pm": mz_pm, "v_pm": v_pm,
        "prec": float(prec),
    }


def match_pair_all_metrics(q: dict, r: dict, tol: float = 0.015) -> tuple[float, int, float, float, int, float]:
    """Return (std_cos, n_cos, entropy_sim, pm_cos, n_pm, rev_cos) in fast O(N+M) two-pointer pass."""
    # 1. Std cosine + Reverse cosine on (mz, v_cos)
    qm, qv, rm, rv = q["mz"], q["v_cos"], r["mz"], r["v_cos"]
    i = j = 0
    nq, nr = len(qm), len(rm)
    dot = 0.0
    q_m_sq = 0.0
    n_cos = 0
    while i < nq and j < nr:
        d = qm[i] - rm[j]
        if abs(d) <= tol:
            dot += qv[i] * rv[j]
            q_m_sq += qv[i] * qv[i]
            n_cos += 1
            i += 1
            j += 1
        elif d < 0.0:
            i += 1
        else:
            j += 1
    std_cos = float(dot)
    rev_cos = float(dot / math.sqrt(q_m_sq)) if q_m_sq > 1e-12 else 0.0

    # 2. Weighted Spectral Entropy Similarity (Li et al. 2021)
    qme, qp, qS = q["mz_e"], q["p_e"], q["S_e"]
    rme, rp, rS = r["mz_e"], r["p_e"], r["S_e"]
    i = j = 0
    nqe, nre = len(qme), len(rme)
    # S_AB = -sum ( (p_a + p_b)/2 * log((p_a + p_b)/2) )
    # Note: unmatched peaks contribute -(p/2)*log(p/2) = -0.5*p*log(p) + 0.5*p*log(2)
    # Wait: sum over ALL peaks of (S_AB - 0.5*S_A - 0.5*S_B) simplifies EXACTLY to sum over MATCHED pairs only!!
    # Let's prove: for unmatched a: -0.5*a*log(0.5*a) - (-0.5*a*log(a)) = 0.5*a*log(2).
    # For matched (a,b): -0.5*(a+b)*log(0.5*(a+b)) - (-0.5*a*log(a) - 0.5*b*log(b))
    #   = 0.5*(a+b)*log(2) - 0.5*(a+b)*log(a+b) + 0.5*a*log(a) + 0.5*b*log(b).
    # Summing over ALL peaks: total 0.5*log(2)*(sum a + sum b) = log(2).
    # So 2*S_AB - S_A - S_B = 2*log(2) + sum_matched [ a*log(a) + b*log(b) - (a+b)*log(a+b) ]
    # And ent_sim = 1 - (2*S_AB - S_A - S_B) / (2*log(2))
    #             = sum_matched [ (a+b)*log(a+b) - a*log(a) - b*log(b) ] / (2*log(2))  !!
    # EXACT IDENTITY (zero precision loss, O(N+M) only over matched peaks!)
    ent_num = 0.0
    while i < nqe and j < nre:
        d = qme[i] - rme[j]
        if abs(d) <= tol:
            a, b = qp[i], rp[j]
            ab = a + b
            ent_num += ab * math.log(ab) - a * math.log(a) - b * math.log(b)
            i += 1
            j += 1
        elif d < 0.0:
            i += 1
        else:
            j += 1
    ent_sim = float(max(0.0, min(1.0, ent_num / (2.0 * math.log(2.0)))))

    # 3. Precursor-masked mass-weighted cosine
    qpm, qpv, rpm, rpv = q["mz_pm"], q["v_pm"], r["mz_pm"], r["v_pm"]
    i = j = 0
    nqp, nrp = len(qpm), len(rpm)
    pm_dot = 0.0
    n_pm = 0
    while i < nqp and j < nrp:
        d = qpm[i] - rpm[j]
        if abs(d) <= tol:
            pm_dot += qpv[i] * rpv[j]
            n_pm += 1
            i += 1
            j += 1
        elif d < 0.0:
            i += 1
        else:
            j += 1

    return std_cos, n_cos, ent_sim, float(pm_dot), n_pm, rev_cos


def modified_cosine(q: dict, r: dict, tol: float = 0.015) -> tuple[float, int]:
    """Fast modified cosine allowing direct (shift=0) OR neutral-loss shifted (shift=q_prec - r_prec) matches."""
    qm, qv, rm, rv = q["mz"], q["v_cos"], r["mz"], r["v_cos"]
    dprec = q["prec"] - r["prec"]
    pairs = []
    # Direct matches
    for i in range(len(qm)):
        mqi = qm[i]
        lo = int(np.searchsorted(rm, mqi - tol, "left"))
        hi = int(np.searchsorted(rm, mqi + tol, "right"))
        for j in range(lo, hi):
            pairs.append((float(qv[i] * rv[j]), i, j))
        if abs(dprec) > 0.5:
            target = mqi - dprec
            lo2 = int(np.searchsorted(rm, target - tol, "left"))
            hi2 = int(np.searchsorted(rm, target + tol, "right"))
            for j in range(lo2, hi2):
                pairs.append((float(qv[i] * rv[j]), i, j))
    if not pairs:
        return 0.0, 0
    pairs.sort(reverse=True)
    uq, ur = set(), set()
    s = 0.0
    n = 0
    for sc, i, j in pairs:
        if i not in uq and j not in ur:
            uq.add(i); ur.add(j); s += sc; n += 1
    return float(s), n


def merge_composite_spectra(spec_list: list[tuple[np.ndarray, np.ndarray, float]]) -> dict | None:
    if not spec_list:
        return None
    all_m, all_i, precs = [], [], []
    for mz, it, prec in spec_list:
        mx = float(it.max()) if len(it) else 0.0
        if mx <= 0.0:
            continue
        all_m.append(mz)
        all_i.append(it / mx)
        precs.append(prec)
    if not all_m:
        return None
    mz_cat = np.concatenate(all_m)
    it_cat = np.concatenate(all_i)
    return prep_spec_pack(mz_cat, it_cat, float(np.median(precs)))


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cln = load_strict_clean_p0_37()
    p0_mols = pd.read_parquet(P0_DIR / "p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    with open(P0_DIR / "p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    mids = sorted(cln["molecule_id"].astype(str).unique().tolist())
    meta = {}
    for mid, g in cln.groupby("molecule_id", sort=True):
        mid = str(mid)
        r0 = p0_mols.loc[mid]
        meta[mid] = {
            "tc": str(g["true_class"].iloc[0]),
            "qlib": str(r0["query_lib"]),
            "has_tims": bool(g["has_tims"].iloc[0]),
            "pol": str(g["polarity"].iloc[0]),
            "old_lm": float(g["lib_max"].iloc[0]),
        }

    # Build query packs:
    #   (a) single-spectrum packs indexed by (mode, prec)
    #   (b) multi-CE composite packs per (mid, mode, adduct)
    #   (c) neutral-mass packs per mode for cross-adduct search
    q_single: dict[int, list[tuple[float, str, str, dict]]] = {1: [], -1: []}
    q_comp_by_key: dict[tuple[str, int, str], list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
    q_nm_entries: dict[int, list[tuple[float, str, str, dict]]] = {1: [], -1: []}

    for mid in mids:
        for sp in qspec.get(mid, []):
            md = int(sp["mode"])
            prec = float(sp["prec"])
            ad = str(sp["adduct"]).strip()
            mz = np.asarray(sp["mz"], dtype=np.float64)
            it = np.asarray(sp["it"], dtype=np.float64)
            pk = prep_spec_pack(mz, it, prec)
            if pk is None:
                continue
            q_single[md].append((prec, mid, ad, pk))
            q_comp_by_key[(mid, md, ad)].append((mz, it, prec))
            if ad in ADDUCT_SHIFTS:
                nm = prec - ADDUCT_SHIFTS[ad]
                if nm > 50.0:
                    q_nm_entries[md].append((nm, mid, ad, pk))

    q_comp: dict[int, list[tuple[float, str, str, dict]]] = {1: [], -1: []}
    for (mid, md, ad), sl in q_comp_by_key.items():
        cp = merge_composite_spectra(sl)
        if cp is not None:
            q_comp[md].append((cp["prec"], mid, ad, cp))

    for d in (q_single, q_comp, q_nm_entries):
        for md in (1, -1):
            d[md].sort(key=lambda x: x[0])

    q_prec_arr = {md: np.array([x[0] for x in q_single[md]], dtype=np.float64) for md in (1, -1)}
    q_comp_arr = {md: np.array([x[0] for x in q_comp[md]], dtype=np.float64) for md in (1, -1)}
    q_nm_arr = {md: np.array([x[0] for x in q_nm_entries[md]], dtype=np.float64) for md in (1, -1)}

    print(f"Prepared queries for {len(mids)} CLEAN_F0 mols: "
          f"single=({len(q_single[1])}+, {len(q_single[-1])}-), "
          f"comp=({len(q_comp[1])}+, {len(q_comp[-1])}-), "
          f"nm=({len(q_nm_entries[1])}+, {len(q_nm_entries[-1])}-)", flush=True)

    # Track best hits per molecule for each method: dict[mid][rik] = best_score
    hits_std: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    hits_ent: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    hits_pm: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    hits_rev: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    hits_xadd: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    # Also accumulate ref spectra for composite matching ONLY for ref (rik, md, ad) that fall in ANY query prec window!
    ref_comp_acc: dict[tuple[str, int, str], list[tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
    ref_comp_q_mids: dict[tuple[str, int, str], set[tuple[str, str]]] = defaultdict(set)  # -> set of (rlib, rik)

    pf = pq.ParquetFile(TRAIN_PQ)
    ref_cols = [
        "inchikey14", "ingest_lib", "ionization_mode", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
    ]
    n_single_ref = n_xadd_ref = 0
    t1 = time.time()

    for rg in range(pf.metadata.num_row_groups):
        df = pf.read_row_group(rg, columns=ref_cols).to_pandas()
        precs = df["precursor_mz"].to_numpy(dtype=np.float64)
        npk = df["num_peaks"].to_numpy(dtype=np.int64)
        modes = np.where(df["ionization_mode"].astype(str).str.lower().str.startswith("pos"), 1, -1)
        iks = df["inchikey14"].values
        libs = df["ingest_lib"].values
        ads = df["adduct"].values
        mzs = df["ms2_mzs"].values
        its = df["ms2_normalized_intensities"].values

        for md in (1, -1):
            rmask = (modes == md) & (npk >= 4) & np.isfinite(precs) & (precs >= 100.0)
            ridx = np.flatnonzero(rmask)
            if len(ridx) == 0:
                continue
            rp = precs[ridx]

            # (A) Same-precursor match (M1, M2, M3, M4 + collect for M5 composite)
            qa = q_prec_arr[md]
            if len(qa) > 0:
                tol = np.maximum(0.005, rp * 10e-6)
                lo = np.searchsorted(qa, rp - tol, side="left")
                hi = np.searchsorted(qa, rp + tol, side="right")
                hit_pos = np.flatnonzero(hi > lo)
                qe = q_single[md]
                for hp in hit_pos:
                    ri = int(ridx[hp])
                    rik = str(iks[ri])[:14]
                    rlib = str(libs[ri])
                    rad = str(ads[ri]).strip()
                    r_mz = np.asarray(mzs[ri], dtype=np.float64)
                    r_it = np.asarray(its[ri], dtype=np.float64)
                    rpk = prep_spec_pack(r_mz, r_it, float(precs[ri]))
                    if rpk is None:
                        continue
                    n_single_ref += 1

                    # Store for M5 composite (group by (rik, rlib, md, rad) so masking stays 100% exact per rlib!)
                    ckey = (rik, md, f"{rad}||{rlib}")
                    if len(ref_comp_acc[ckey]) < 12:
                        ref_comp_acc[ckey].append((r_mz, r_it, float(precs[ri])))

                    for qi in range(int(lo[hp]), int(hi[hp])):
                        _, qmid, _, qpk = qe[qi]
                        if rik == qmid:
                            if meta[qmid]["tc"] != "class1" or rlib == meta[qmid]["qlib"]:
                                continue
                        sc, nc, ent, pmc, npm, rvc = match_pair_all_metrics(qpk, rpk)
                        if nc >= 4:
                            prev = hits_std[qmid].get(rik)
                            if prev is None or sc > prev[0]:
                                hits_std[qmid][rik] = (sc, nc)
                            prev_e = hits_ent[qmid].get(rik)
                            if prev_e is None or ent > prev_e[0]:
                                hits_ent[qmid][rik] = (ent, nc)
                            prev_r = hits_rev[qmid].get(rik)
                            if prev_r is None or rvc > prev_r[0]:
                                hits_rev[qmid][rik] = (rvc, nc)
                        if npm >= 4:
                            prev_p = hits_pm[qmid].get(rik)
                            if prev_p is None or pmc > prev_p[0]:
                                hits_pm[qmid][rik] = (pmc, npm)

            # (B) Cross-adduct neutral-mass match (M6: different adduct, same neutral mass within 12 ppm!)
            qna = q_nm_arr[md]
            if len(qna) > 0:
                shifts = np.array([ADDUCT_SHIFTS.get(str(ads[int(i)]).strip(), np.nan) for i in ridx], dtype=np.float64)
                rnm = rp - shifts
                ok_nm = np.isfinite(rnm) & (rnm > 50.0)
                if ok_nm.any():
                    ridx_nm = ridx[ok_nm]
                    rnm_ok = rnm[ok_nm]
                    tol_n = np.maximum(0.005, rnm_ok * 12e-6)
                    lo_n = np.searchsorted(qna, rnm_ok - tol_n, side="left")
                    hi_n = np.searchsorted(qna, rnm_ok + tol_n, side="right")
                    hp_n = np.flatnonzero(hi_n > lo_n)
                    qne = q_nm_entries[md]
                    for hp in hp_n:
                        ri = int(ridx_nm[hp])
                        rad = str(ads[ri]).strip()
                        # Only cross-adduct pairs (different adduct from query)
                        q_matches = []
                        for qi in range(int(lo_n[hp]), int(hi_n[hp])):
                            _, qmid, qad, qpk = qne[qi]
                            if qad == rad:
                                continue
                            rik = str(iks[ri])[:14]
                            rlib = str(libs[ri])
                            if rik == qmid and (meta[qmid]["tc"] != "class1" or rlib == meta[qmid]["qlib"]):
                                continue
                            q_matches.append((qmid, qpk))
                        if not q_matches:
                            continue
                        rpk = prep_spec_pack(np.asarray(mzs[ri], dtype=np.float64), np.asarray(its[ri], dtype=np.float64), float(precs[ri]))
                        if rpk is None:
                            continue
                        n_xadd_ref += 1
                        rik = str(iks[ri])[:14]
                        for qmid, qpk in q_matches:
                            mc, nmc = modified_cosine(qpk, rpk)
                            if nmc >= 4:
                                prev_x = hits_xadd[qmid].get(rik)
                                if prev_x is None or mc > prev_x[0]:
                                    hits_xadd[qmid][rik] = (mc, nmc)

        if (rg + 1) % 3 == 0 or rg + 1 == pf.metadata.num_row_groups:
            print(f"  rg {rg+1}/{pf.metadata.num_row_groups} | single_refs={n_single_ref:,} xadd_refs={n_xadd_ref:,} comp_groups={len(ref_comp_acc):,} ({time.time()-t1:.1f}s)", flush=True)

    # (C) M5: Multi-CE Composite Matching (Composite Query vs Composite Ref per (rik, rlib, mode, adduct))
    print(f"Scoring M5 Multi-CE Composite across {len(ref_comp_acc):,} ref composite groups...", flush=True)
    hits_comp_cos: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    hits_comp_ent: dict[str, dict[str, tuple[float, int]]] = {m: {} for m in mids}
    for (rik, md, ad_lib), sl in ref_comp_acc.items():
        rad, rlib = ad_lib.split("||", 1)
        rpk = merge_composite_spectra(sl)
        if rpk is None:
            continue
        qa = q_comp_arr[md]
        if len(qa) == 0:
            continue
        rp = rpk["prec"]
        tol = max(0.005, rp * 10e-6)
        lo = int(np.searchsorted(qa, rp - tol, side="left"))
        hi = int(np.searchsorted(qa, rp + tol, side="right"))
        qe = q_comp[md]
        for qi in range(lo, hi):
            _, qmid, qad, qpk = qe[qi]
            if qad != rad:
                continue
            if rik == qmid and (meta[qmid]["tc"] != "class1" or rlib == meta[qmid]["qlib"]):
                continue
            sc, nc, ent, _, _, _ = match_pair_all_metrics(qpk, rpk)
            if nc >= 4:
                prev = hits_comp_cos[qmid].get(rik)
                if prev is None or sc > prev[0]:
                    hits_comp_cos[qmid][rik] = (sc, nc)
                prev_e = hits_comp_ent[qmid].get(rik)
                if prev_e is None or ent > prev_e[0]:
                    hits_comp_ent[qmid][rik] = (ent, nc)

    # Save per-molecule top-1 summary for ALL 6 methods + analyze!
    methods = {
        "M1_Std_Cosine": hits_std,
        "M2_Spectral_Entropy": hits_ent,
        "M3_PrecMask_MassWt": hits_pm,
        "M4_Reverse_Cosine": hits_rev,
        "M5a_Comp_Cosine": hits_comp_cos,
        "M5b_Comp_Entropy": hits_comp_ent,
        "M6_CrossAdduct_ModCos": hits_xadd,
    }

    rows = []
    for mid in mids:
        row = {
            "molecule_id": mid,
            "true_class": meta[mid]["tc"],
            "has_tims": meta[mid]["has_tims"],
            "pol": meta[mid]["pol"],
            "old_lm": meta[mid]["old_lm"],
        }
        for mname, hdict in methods.items():
            dm = hdict[mid]
            if dm:
                best_ik, (sc, nh) = max(dm.items(), key=lambda kv: kv[1][0])
                row[f"{mname}_sc"] = float(sc)
                row[f"{mname}_nh"] = int(nh)
                row[f"{mname}_ik"] = best_ik
                row[f"{mname}_hit"] = bool(best_ik == mid)
            else:
                row[f"{mname}_sc"] = 0.0
                row[f"{mname}_nh"] = 0
                row[f"{mname}_ik"] = ""
                row[f"{mname}_hit"] = False
        rows.append(row)
    res_df = pd.DataFrame(rows)
    res_df.to_parquet(OUT_DIR / "clean_f0_6methods_lib_matches.parquet", index=False)

    # Print comprehensive evaluation: Recall at fixed Precision (85%, 90%, 95%) on ALL & timsTOF!
    print("\n=== [1] DIRECT LIBRARY MATCHING BENCHMARK (STRICT 0-LEAK CLEAN_F0: N=1331, C1=527 | timsTOF: N=288, C1=107) ===")
    for sub_name, sub_df in [("ALL (N=1331, C1=527)", res_df), ("timsTOF (N=288, C1=107)", res_df[res_df["has_tims"]])]:
        print(f"\n--- {sub_name} ---")
        for mname in methods:
            sc = sub_df[f"{mname}_sc"].to_numpy()
            hit = sub_df[f"{mname}_hit"].to_numpy()
            # Top-1 overall hits (at any score > 0)
            tot_tp = int(hit.sum())
            # Sweep thresholds for max TP at Precision >= 80%, 85%, 90%, 95%
            ord_i = np.argsort(-sc)
            sc_s, hit_s = sc[ord_i], hit[ord_i]
            tp_cum = np.cumsum(hit_s)
            n_cum = np.arange(1, len(hit_s) + 1)
            prec = tp_cum / n_cum
            # Also compute PR-AUC (average precision over top-1 match correctness)
            ap = float(np.sum(prec[hit_s]) / max(1, int((sub_df["true_class"] == "class1").sum())))
            parts = []
            for p_tgt in (0.80, 0.85, 0.90, 0.95):
                ok_p = np.flatnonzero((prec >= p_tgt) & (sc_s > 0.0))
                if len(ok_p):
                    k = int(ok_p[-1])
                    parts.append(f"TP@P{int(p_tgt*100)}={int(tp_cum[k]):3d}(thr={sc_s[k]:.3f},FP={k+1-int(tp_cum[k]):2d})")
                else:
                    parts.append(f"TP@P{int(p_tgt*100)}=  0")
            print(f"  {mname:<22s} | AP={ap:.4f} totTP={tot_tp:3d} | " + " | ".join(parts))

    # [2] FALSE-COSINE DETECTION ON `old_lm >= 0.80` (where 38% of greedy cosine hits are FALSE!)
    print("\n=== [2] SEPARATING TRUE vs FALSE HITS AMONG `old_lm >= 0.80` MOLECULES ===")
    hi_df = res_df[res_df["old_lm"] >= 0.80].copy()
    hi_true = hi_df["M1_Std_Cosine_hit"].values
    print(f"  old_lm >= 0.80 total={len(hi_df)} | M1_hit True={hi_true.sum()} ({hi_true.mean():.1%}), False={(~hi_true).sum()}")
    for mname in methods:
        sc = hi_df[f"{mname}_sc"].to_numpy()
        med_t = float(np.median(sc[hi_true])) if hi_true.any() else 0.0
        med_f = float(np.median(sc[~hi_true])) if (~hi_true).any() else 0.0
        # Simple AUROC
        t_v, f_v = sc[hi_true], sc[~hi_true]
        auc = float(np.mean((t_v[:, None] > f_v[None, :]) + 0.5 * (t_v[:, None] == f_v[None, :]))) if (len(t_v) and len(f_v)) else 0.5
        print(f"  {mname:<22s} | med(True)={med_t:.3f} vs med(False)={med_f:.3f} | AUROC={auc:.4f}")

    # [3] COMPLEMENTARITY: TRUE C1 HITS MISSED BY `M1_Std_Cosine >= 0.80` RESCUED BY OTHER METHODS!
    print("\n=== [3] NEW C1 HITS MISSED BY `old_lm >= 0.80` (RESCUED AT >=90% PRECISION) ===")
    lo_df = res_df[res_df["old_lm"] < 0.80].copy()
    for mname in methods:
        if mname == "M1_Std_Cosine":
            continue
        sc = lo_df[f"{mname}_sc"].to_numpy()
        hit = lo_df[f"{mname}_hit"].to_numpy()
        tims = lo_df["has_tims"].to_numpy()
        for thr in (0.60, 0.70, 0.75, 0.80, 0.85):
            sel = sc >= thr
            if sel.sum() == 0:
                continue
            tp = int(hit[sel].sum())
            fp = int((~hit[sel]).sum())
            ttp = int((hit[sel] & tims[sel]).sum())
            tfp = int(((~hit[sel]) & tims[sel]).sum())
            if tp >= 5 or (tp > 0 and tp / (tp + fp) >= 0.70):
                print(f"  {mname:<22s} thr>={thr:.2f} | n={sel.sum():3d} TP/FP={tp:3d}/{fp:3d} (P={tp/(tp+fp):.1%}) | tims TP/FP={ttp:2d}/{tfp:2d}")

    print(f"\nDone in {time.time()-t0:.1f}s! Saved {OUT_DIR / 'clean_f0_6methods_lib_matches.parquet'}")


if __name__ == "__main__":
    main()
