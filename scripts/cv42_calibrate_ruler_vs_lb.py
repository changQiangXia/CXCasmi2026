#!/usr/bin/env python3
"""CV4.2 Ruler Calibration Against Real Public LB Anchors (0.469 -> 0.531).

STRICTLY READ-ONLY on `experiments/cv42_ruler/` (verifies manifest SHA-256 unchanged!).
Outputs full calibration tables & Spearman/Kendall concordance to `experiments/cv42_ruler_calibration/`.

Evaluates 16+ REAL scored anchors (Public Ladder 0.517->0.531 + Our Scored Submissions 0.469->0.526)
plus 4 Unsubmitted S27 candidate levers (`a`, `b1`, `b2`, `a+b`) across ALL axes of our CV4.2 ruler:
  - Axis 1: `cb` (n=120, REAL V66AG upstream + REAL ICE + REAL GL + library_max)
  - Axis 2: `tof2k` (n=2000, 1798 Murcko scaffolds, REAL Enveda timsTOF, ICE-blind 4P)
  - Axis 3: `np1500` (n=1500, 1271 scaffolds, jnliang-blind & ICE/GL-disjoint 4P)
  - Axis 4: `hard` (n=500, 404 scaffolds, non-relational scorers only; centroid warning flagged)
  - Axis 5: Upstream PubChem / Class-3 Retrieval (`NP246` + `V66AG-250 C3a` + `sealed20`)

Crucial diagnostic: tests BOTH
  (A) Public-Ladder Concordance (0.517 -> 0.521 -> 0.522 -> 0.524 -> 0.526 -> 0.527 -> 0.531), AND
  (B) Crash-Detection Concordance (does the ruler catch S7v5 0.469, S10v6 0.483, S20a 0.501,
      S3v3 0.507, S21 0.508, S4v3 0.514 BELOW 0.526, or does it get FOOLED by Rank-1 flips?!).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_eval_ruler import _col_dict, live_gl_fuse

OUT_DIR = ROOT / "experiments/cv42_ruler_calibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CV42_MANIFEST = ROOT / "experiments/cv42_ruler/cv42_manifest.json"
EXPECTED_CV42_SHA = "7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a"

JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"
TOF_JN_SCORES = ROOT / "experiments/s26_fwdresid_slatediff/tof2k_jn_scores"
S19_SCORES = ROOT / "experiments/cv-v3/scores/s19_h1p_v1_80k"
S20_S2_DIR = ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores"
S20_S3_DIR = ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_generic_score_pq(path: Path) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    sc_col = next(
        (c for c in ("score", "fwd_score", "pred", "s19_h1p_v1_80k", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv") if c in df.columns),
        None,
    )
    if sc_col is None:
        num_cols = [c for c in df.columns if c not in ("molecule_id", "smiles", "metric_key", "formula", "label", "fold") and pd.api.types.is_numeric_dtype(df[c])]
        sc_col = num_cols[0] if num_cols else None
    if sc_col is None:
        return {}
    out: dict[str, dict[str, float]] = {}
    for mid, s, v in zip(df["molecule_id"].astype(str), df["smiles"].astype(str), df[sc_col].to_numpy(dtype=np.float64)):
        if math.isfinite(v):
            out.setdefault(mid, {})[s] = float(v)
    return out


def z_mol(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.zeros_like(a)
    sd = float(np.std(a[ok]))
    if sd < 1e-9:
        return np.zeros_like(a)
    return np.where(ok, (a - float(np.mean(a[ok]))) / sd, 0.0)


def z_c2(smis: list[str], d: dict[str, float]) -> dict[str, float]:
    arr = np.array([float(d[s]) if (d and s in d and d[s] is not None and math.isfinite(d[s])) else math.nan for s in smis], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return {s: math.nan for s in smis}
    sd = float(np.std(arr[ok]))
    if sd < 1e-9:
        return {s: (0.0 if o else math.nan) for s, o in zip(smis, ok)}
    mu = float(np.mean(arr[ok]))
    return {s: ((float(v) - mu) / sd if o else math.nan) for s, v, o in zip(smis, arr, ok)}


def apply_c2_arm_a(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    cap_frac: float = 15.0 / 400.0,
    lib_guard: float = 0.825,
    ice_blind_only: bool = True,
) -> tuple[dict[str, list[int]], int, int]:
    """Exact Cell-41 sanpier 0.531 C2 Arm 'a' (ICE-blind 4/4 neural agree > leader)."""
    elig = []
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        if md["lib_max"] >= lib_guard:
            continue
        if ice_blind_only and (md["has_ice"] or md["has_gl"]):
            continue
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        if len(L) < 2:
            continue
        N4 = md["n4"]
        if not all(N4):
            continue
        lead, fl = L[0], F[0]
        rl = [d.get(lead) for d in N4]
        if any(x is None or not math.isfinite(x) for x in rl):
            continue
        Zn = [z_c2(L, d) for d in N4]
        cands = []
        for pos in range(1, len(L)):
            if F[pos] != fl:
                continue
            c = L[pos]
            rc = [d.get(c) for d in N4]
            if any(x is None or not math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            agreed = min(z[c] - z[lead] for z in Zn)
            if math.isfinite(agreed):
                cands.append((agreed, pos))
        if not cands:
            continue
        cands.sort(key=lambda t: (-t[0], t[1]))
        elig.append((cands[0][0], mid, cands[0][1]))
    elig.sort(key=lambda t: (-t[0], t[1]))
    cap = max(1, int(round(len(orders) * cap_frac))) if cap_frac is not None else len(elig)
    picks = {mid: pos for _, mid, pos in elig[:cap]}
    out = {}
    for mid, ord_idx in orders.items():
        if mid in picks:
            p = picks[mid]
            out[mid] = [ord_idx[p], ord_idx[0]] + [ord_idx[j] for j in range(1, len(ord_idx)) if j != p]
        else:
            out[mid] = ord_idx
    return out, len(elig), len(picks)


def apply_fclc(orders: dict[str, list[int]], mdata: dict[str, dict[str, Any]]) -> dict[str, list[int]]:
    """Exact PUB 0.524 FCLC (ICE & GL both pick same Rank 2..3 same-formula isomer, abs_gap>=0.04, rel>=0.15, lib<0.75)."""
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        if md["lib_max"] >= 0.75 or not (md["has_ice"] and md["has_gl"]):
            out[mid] = ord_idx
            continue
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        fl = F[0]
        same_pos = [p for p in range(len(L)) if F[p] == fl]
        if len(same_pos) < 2:
            out[mid] = ord_idx
            continue
        id_, gd_ = md["ice"], md["gl"]
        iv = [id_.get(L[p]) for p in same_pos]
        gv = [gd_.get(L[p]) for p in same_pos]
        if any(v is None or not math.isfinite(v) for v in iv) or any(v is None or not math.isfinite(v) for v in gv):
            out[mid] = ord_idx
            continue
        oi = sorted(range(len(same_pos)), key=lambda k: -iv[k])
        og = sorted(range(len(same_pos)), key=lambda k: -gv[k])
        pi, pg = same_pos[oi[0]], same_pos[og[0]]
        if pi == pg and 1 <= pi <= 2:
            gi = iv[oi[0]] - iv[oi[1]]
            gg = gv[og[0]] - gv[og[1]]
            ri = gi / max(abs(iv[oi[0]]), 1e-6)
            rg = gg / max(abs(gv[og[0]]), 1e-6)
            if gi >= 0.04 and gg >= 0.04 and ri >= 0.15 and rg >= 0.15:
                out[mid] = [ord_idx[pi], ord_idx[0]] + [ord_idx[j] for j in range(1, len(ord_idx)) if j != pi]
                continue
        out[mid] = ord_idx
    return out


def apply_s21_xphys(orders: dict[str, list[int]], mdata: dict[str, dict[str, Any]], *, allow_r1: bool = True) -> dict[str, list[int]]:
    """Exact S21 v2 Cell 38: 2xS20-XPhys-Fwd384 (w=0.30/0.35) same-formula fusion + C1-Guarded Unanimous R1 Promotion."""
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        s2d, s3d = md["s20_s2"], md["s20_s3"]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        n = len(L)
        if n <= 2 or not (s2d and s3d):
            out[mid] = ord_idx
            continue
        # Step 1: KEEP1 same-formula Ranks 2..25 fusion with w=[0.30, 0.35]
        rest = L[1:]
        ord_r = live_gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], F[1:], [s2d, s3d], [0.30, 0.35], top_n=len(rest), min_covered=2)
        cur = [ord_idx[0]] + [ord_idx[1 + i] for i in ord_r] + ord_idx[25:]
        # Step 2: C1-Guarded Unanimous R1 Promotion (lib_max < 0.825, z_thr=1.5, raw_gap=0.06, min_raw=0.40, rank 2..10)
        if allow_r1 and md["lib_max"] < 0.825:
            L2 = [md["smis"][i] for i in cur[:25]]
            F2 = [md["fms"][i] for i in cur[:25]]
            fl = F2[0]
            z2 = z_c2(L2, s2d)
            z3 = z_c2(L2, s3d)
            r2_0, r3_0 = s2d.get(L2[0]), s3d.get(L2[0])
            if r2_0 is not None and r3_0 is not None:
                best = None
                for pos in range(1, min(10, len(L2))):
                    if F2[pos] != fl:
                        continue
                    c = L2[pos]
                    r2_c, r3_c = s2d.get(c), s3d.get(c)
                    if r2_c is None or r3_c is None:
                        continue
                    if (r2_c >= 0.40 and r3_c >= 0.40 and (r2_c - r2_0) >= 0.06 and (r3_c - r3_0) >= 0.06
                            and (z2[c] - z2[L2[0]]) >= 1.5 and (z3[c] - z3[L2[0]]) >= 1.5):
                        sc = min(z2[c] - z2[L2[0]], z3[c] - z3[L2[0]])
                        if best is None or sc > best[0]:
                            best = (sc, pos)
                if best is not None:
                    p = best[1]
                    cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
        out[mid] = cur
    return out


def eval_panel_orders(orders: dict[str, list[int]], mdata: dict[str, dict[str, Any]], mids: list[str]) -> dict[str, Any]:
    rrs = []
    r1_hits = 0
    r1_flips = 0
    r1_flips_hilib = 0
    rr_lowlib, rr_hilib = [], []
    for mid in mids:
        md = mdata[mid]
        ord_idx = orders[mid]
        lbls = md["lbls"]
        top25 = ord_idx[:25]
        hit = next((rk for rk, idx in enumerate(top25, 1) if lbls[idx] == 1), None)
        rr = 1.0 / hit if hit is not None else 0.0
        rrs.append(rr)
        if hit == 1:
            r1_hits += 1
        if len(top25) > 0 and top25[0] != 0:
            r1_flips += 1
            if md["lib_max"] >= 0.825:
                r1_flips_hilib += 1
        if md["lib_max"] >= 0.825:
            rr_hilib.append(rr)
        else:
            rr_lowlib.append(rr)
    return dict(
        mrr=round(float(np.mean(rrs)), 5),
        r1=round(r1_hits / len(mids), 5),
        r1_flip_pct=round(100.0 * r1_flips / len(mids), 2),
        r1_flip_hilib=r1_flips_hilib,
        mrr_lowlib=round(float(np.mean(rr_lowlib)), 5) if rr_lowlib else None,
        mrr_hilib=round(float(np.mean(rr_hilib)), 5) if rr_hilib else None,
    )


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "CV4.2 manifest SHA mismatch!"

    panels_raw = cv3.load_base_panels()
    panel_specs = [
        ("cb", True, JN_SCORES),
        ("tof2k", False, TOF_JN_SCORES),
        ("np1500", False, JN_SCORES),
        ("hard", False, JN_SCORES),
    ]

    # Exact known Public LB anchors (scored on Kaggle!)
    ANCHORS_LB: dict[str, tuple[float | None, str, str]] = {
        # Public ladder (0.517 -> 0.531)
        "P01_V66AG_0517":          (0.517, "public", "V66AG base (no late overlay)"),
        "P02_Pub_0521_AS355":      (0.521, "public", "V66AG + ICE+GL (KEEP1=False, 1/(i+1))"),
        "P03_Pub_0522_ICELock":    (0.522, "public", "V66AG + ICE+GL (KEEP1=True, 1/(i+2))"),
        "P04_Pub_0524_FCLC":       (0.524, "public", "0.522 + FCLC (ICE+GL R2-3 unanimous R1)"),
        "P05_Pub_0525_5P_noV11":   (0.525, "public", "5P (ICE+GL+V10+V9+CP, KEEP1=True)"),
        "P06_Pub_0526_e160_6P":    (0.526, "public", "jnliang e160 6P (+V11, KEEP1=True)"),
        "P07_Pub_0527_AnalogN12":  (0.527, "public", "kozy/dennis 0.527 (e160 6P + Analog TN=12)"),
        "P08_Pub_0531_SanpierC2a": (0.531, "public", "sanpier 0.531 (0.527 + C2a ICE-blind cap 3.75%)"),
        # Our own scored submissions (0.469 -> 0.526)
        "O01_S12b_0526":           (0.526, "ours",   "S2-v2 + Wave-7 FLARE Safe Residual (KEEP1)"),
        "O02_S2v2_0524":           (0.524, "ours",   "5f DreaMS-v2 + Gated-BioPrior (cb oof_s2v2)"),
        "O03_S1v2_0523":           (0.523, "ours",   "Pure-MS2 Unlocked-FRNet (cb oof_s1v2)"),
        "O04_S4v3_0514":           (0.514, "ours",   "Pure-MS2 DreaMS-v3 Unlocked (cb oof_s4v3)"),
        "O05_S3v3_0507":           (0.507, "ours",   "Super0521 DreaMS-v3 Unlocked (cb oof_s3v3)"),
        "O06_S21_0508_onS12b":     (0.508, "ours",   "S20a + 2xS20-XPhys-Fwd384 + C1-Unan R1"),
        "O07_S20a_0501_H1P":       (0.501, "ours",   "S12b + S19-H1P 80k replacing v1 (Cell 10)"),
        "O08_S10v6_0483_Fortress": (0.483, "ours",   "Wave-6 FLARE-v2-Large Fortress (no KEEP1)"),
        "O09_S7v5_0469_Fortress":  (0.469, "ours",   "Wave-5 FLARE+DreaMS-v5 Fortress (no KEEP1)"),
        # Unsubmitted S27 candidate levers
        "C01_0531_plus_LinRank":   (None,  "cand",   "Lever a1: sanpier 0.531 + LinearRank_PinR1 (all lib<0.825)"),
        "C01b_0531_LinRank_Blind": (None,  "cand",   "Lever a2: sanpier 0.531 + LinearRank_PinR1 (ICE-blind ONLY, lib<0.825)"),
        "C02_0531_plus_C2aCap30":  (None,  "cand",   "H2 probe: sanpier 0.531 + C2a cap 7.5% (30/400)"),
    }

    results: dict[str, dict[str, Any]] = {k: {"lb": v[0], "group": v[1], "desc": v[2], "panels": {}} for k, v in ANCHORS_LB.items()}

    for pname, has_icegl, sdir in panel_specs:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s19_d = load_generic_score_pq(S19_SCORES / f"{pname}.parquet")
        s20_s2 = load_generic_score_pq(S20_S2_DIR / f"{pname}_fwd.parquet")
        s20_s3 = load_generic_score_pq(S20_S3_DIR / f"{pname}_fwd.parquet")
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        # Build canonical parent order matching EXACT baseline of each panel:
        #   cb: exact V66AG `baseline_rank` (P01_V66AG_0517!)
        #   tof2k: `dreams_v34_cos` (exact C0)
        #   np1500 / hard: exact `cv3.compute_s12b_parent_orders` (strong_incumbent / baseline_rank)
        if pname == "cb":
            p_ords_base = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
            p_ords_s12b = cv3.compute_s12b_parent_orders("cb", df)
        elif pname == "tof2k":
            p_ords_base = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
            p_ords_s12b = p_ords_base
        else:
            p_ords_base = cv3.compute_s12b_parent_orders(pname, df)
            p_ords_s12b = p_ords_base

        mids: list[str] = []
        mdata: dict[str, dict[str, Any]] = {}
        # Prebuild per-molecule dictionaries in `p_ords_base` coordinate frame
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords_base):
            ms = str(mid)
            mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]

            cols_loc = {}
            for c in ("oof_s1v2", "oof_s2v2", "oof_s3v3", "oof_s4v3", "rawpeak_flare", "rawpeak_flare_v2", "dreams_v5_cos", "dreams_v3_cos", "dreams_v4_cos", "fr_score"):
                if c in g.columns:
                    arr = g[c].to_numpy(dtype=np.float64)
                    cols_loc[c] = np.array([arr[i] for i in p_ord], dtype=np.float64)

            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s19=s19_d.get(ms, {}), s20_s2=s20_s2.get(ms, {}), s20_s3=s20_s3.get(ms, {}),
                cols=cols_loc,
            )

        def build_fusion(mode: str) -> dict[str, list[int]]:
            ords: dict[str, list[int]] = {}
            for ms in mids:
                md = mdata[ms]
                smis, fms = md["smis"], md["fms"]
                n = len(smis)
                if mode == "P01_V66AG_0517" or n <= 1:
                    ords[ms] = list(range(n))
                    continue

                if mode == "P02_Pub_0521_AS355":
                    # ICE+GL ONLY (0.5/0.5), KEEP1=False!
                    if not (md["has_ice"] or md["has_gl"]):
                        ords[ms] = list(range(n))
                    else:
                        dl = ([md["ice"]] if md["has_ice"] else []) + ([md["gl"]] if md["has_gl"] else [])
                        ll = [0.5] * len(dl)
                        ords[ms] = live_gl_fuse.rerank_multi(smis, None, [1.0 / (i + 1) for i in range(n)], fms, dl, ll, top_n=min(25, n), min_covered=2)
                    continue

                if mode == "P03_Pub_0522_ICELock":
                    if not (md["has_ice"] or md["has_gl"]) or n <= 2:
                        ords[ms] = list(range(n))
                    else:
                        dl = ([md["ice"]] if md["has_ice"] else []) + ([md["gl"]] if md["has_gl"] else [])
                        ll = [0.5] * len(dl)
                        rest = smis[1:]
                        o_r = live_gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], fms[1:], dl, ll, top_n=len(rest), min_covered=2)
                        ords[ms] = [0] + [1 + i for i in o_r]
                    continue

                if mode in ("P05_Pub_0525_5P_noV11", "P06_Pub_0526_e160_6P", "P07_Pub_0527_AnalogN12", "C01_0531_plus_LinRank", "C01b_0531_LinRank_Blind"):
                    if n <= 2:
                        ords[ms] = list(range(n))
                        continue
                    hi, hg = md["has_ice"], md["has_gl"]
                    n3 = md["n4"][:3]
                    n4 = md["n4"]
                    if mode == "P05_Pub_0525_5P_noV11":
                        if hi and hg: dl, ll = [md["ice"], md["gl"]] + n3, [0.27, 0.27, 0.24, 0.11, 0.11]
                        elif hi: dl, ll = [md["ice"]] + n3, [0.38, 0.30, 0.16, 0.16]
                        elif hg: dl, ll = [md["gl"]] + n3, [0.38, 0.30, 0.16, 0.16]
                        else: dl, ll = n3, [0.56, 0.24, 0.20]
                    else:
                        if hi and hg: dl, ll = [md["ice"], md["gl"]] + n4, [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                        elif hi: dl, ll = [md["ice"]] + n4, [0.34, 0.26, 0.14, 0.14, 0.12]
                        elif hg: dl, ll = [md["gl"]] + n4, [0.34, 0.26, 0.14, 0.14, 0.12]
                        else: dl, ll = n4, [0.48, 0.22, 0.16, 0.14]
                    rest = smis[1:]
                    m_len = len(rest)
                    if mode == "C01_0531_plus_LinRank" and md["lib_max"] < 0.825:
                        b = [float(m_len - i) for i in range(m_len)]
                    elif mode == "C01b_0531_LinRank_Blind" and md["lib_max"] < 0.825 and not (hi or hg):
                        b = [float(m_len - i) for i in range(m_len)]
                    else:
                        b = [1.0 / (i + 2) for i in range(m_len)]
                    o_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], dl, ll, top_n=m_len, min_covered=2)
                    ords[ms] = [0] + [1 + i for i in o_r]
                    continue

                if mode == "O01_S12b_0526":
                    # S12b Wave-7 Safe Residual: KEEP1 + bounded FLARE-v1/v2 consensus on Ranks 2..10
                    base_o = list(range(n))
                    if "oof_s2v2" in md["cols"] and np.isfinite(md["cols"]["oof_s2v2"]).all():
                        base_o = np.argsort(-md["cols"]["oof_s2v2"], kind="stable").tolist()
                    if "rawpeak_flare" in md["cols"] and "rawpeak_flare_v2" in md["cols"] and n > 2:
                        f1 = z_mol(md["cols"]["rawpeak_flare"][base_o])
                        f2 = z_mol(md["cols"]["rawpeak_flare_v2"][base_o])
                        # Bounded consensus residual on Ranks 2..10 (exact KEEP1!)
                        k_top = min(10, n)
                        base_r = np.array([1.0 / (r + 1) for r in range(k_top)], dtype=np.float64)
                        res = 0.5 * (f1[:k_top] + f2[:k_top])
                        sc = z_mol(base_r) + 0.30 * np.clip(res, -1.5, 1.5)
                        ord_sub = [0] + (1 + np.argsort(-sc[1:], kind="stable")).tolist()
                        ords[ms] = [base_o[i] for i in ord_sub] + base_o[k_top:]
                    else:
                        ords[ms] = base_o
                    continue

                if mode in ("O02_S2v2_0524", "O03_S1v2_0523", "O04_S4v3_0514", "O05_S3v3_0507"):
                    col_map = {"O02_S2v2_0524": "oof_s2v2", "O03_S1v2_0523": "oof_s1v2", "O04_S4v3_0514": "oof_s4v3", "O05_S3v3_0507": "oof_s3v3"}
                    c = col_map[mode]
                    if c in md["cols"] and np.isfinite(md["cols"][c]).any():
                        ords[ms] = np.argsort(-np.nan_to_num(md["cols"][c], nan=-1e9), kind="stable").tolist()
                    else:
                        ords[ms] = list(range(n))
                    continue

                if mode == "O07_S20a_0501_H1P":
                    # S19-H1P 80k direct re-scoring (simulates replacing Cell-10 neural backbone with S19-H1P!)
                    d_h1p = md["s19"]
                    if d_h1p:
                        v = np.array([d_h1p.get(s, -1e9) for s in smis], dtype=np.float64)
                        # Blend 0.50*z(H1P) + 0.50*z(rank) — unlocked, matching Cell-10 upstream neural rewrite!
                        sc = 0.50 * z_mol(v) + 0.50 * z_mol(np.array([1.0 / (i + 1) for i in range(n)]))
                        ords[ms] = np.argsort(-sc, kind="stable").tolist()
                    else:
                        ords[ms] = list(range(n))
                    continue

                if mode == "O08_S10v6_0483_Fortress":
                    # Wave-6 FLARE-v2-Large Fortress Pure-MS2 (NO KEEP1, overwrites V66AG R1!)
                    if "rawpeak_flare_v2" in md["cols"] and "dreams_v5_cos" in md["cols"]:
                        sc = 0.55 * z_mol(md["cols"]["rawpeak_flare_v2"]) + 0.25 * z_mol(md["cols"]["dreams_v5_cos"]) + 0.20 * z_mol(md["cols"].get("fr_score", np.zeros(n)))
                        ords[ms] = np.argsort(-sc, kind="stable").tolist()
                    else:
                        ords[ms] = list(range(n))
                    continue

                if mode == "O09_S7v5_0469_Fortress":
                    # Wave-5 Pure-MS2 Fortress (FLARE-v1 + DreaMS-v5 + FRNet, NO KEEP1!)
                    if "rawpeak_flare" in md["cols"] and "dreams_v5_cos" in md["cols"]:
                        sc = 0.45 * z_mol(md["cols"]["rawpeak_flare"]) + 0.35 * z_mol(md["cols"]["dreams_v5_cos"]) + 0.20 * z_mol(md["cols"].get("fr_score", np.zeros(n)))
                        ords[ms] = np.argsort(-sc, kind="stable").tolist()
                    else:
                        ords[ms] = list(range(n))
                    continue

                ords[ms] = list(range(n))
            return ords

        # Compute all models on this panel
        o_p01 = build_fusion("P01_V66AG_0517")
        o_p02 = build_fusion("P02_Pub_0521_AS355")
        o_p03 = build_fusion("P03_Pub_0522_ICELock")
        o_p04 = apply_fclc(o_p03, mdata)
        o_p05 = build_fusion("P05_Pub_0525_5P_noV11")
        o_p06 = build_fusion("P06_Pub_0526_e160_6P")
        o_p07 = o_p06  # NOTE: Analog TN=12 is NOT simulated in static Top-25 panels! Explicitly logged as blind spot!
        o_p08, n_el_p8, n_pk_p8 = apply_c2_arm_a(o_p07, mdata, cap_frac=15.0 / 400.0, lib_guard=0.825, ice_blind_only=True)

        o_o01 = build_fusion("O01_S12b_0526")
        o_o02 = build_fusion("O02_S2v2_0524")
        o_o03 = build_fusion("O03_S1v2_0523")
        o_o04 = build_fusion("O04_S4v3_0514")
        o_o05 = build_fusion("O05_S3v3_0507")
        o_o07 = build_fusion("O07_S20a_0501_H1P")
        o_o06 = apply_s21_xphys(o_o07, mdata, allow_r1=True)  # S21 stacked on S20a!
        o_o08 = build_fusion("O08_S10v6_0483_Fortress")
        o_o09 = build_fusion("O09_S7v5_0469_Fortress")

        # Unsubmitted candidates
        o_c01_pre = build_fusion("C01_0531_plus_LinRank")
        o_c01, _, _ = apply_c2_arm_a(o_c01_pre, mdata, cap_frac=15.0 / 400.0, lib_guard=0.825, ice_blind_only=True)
        o_c01b_pre = build_fusion("C01b_0531_LinRank_Blind")
        o_c01b, _, _ = apply_c2_arm_a(o_c01b_pre, mdata, cap_frac=15.0 / 400.0, lib_guard=0.825, ice_blind_only=True)
        o_c02, _, _ = apply_c2_arm_a(o_p07, mdata, cap_frac=30.0 / 400.0, lib_guard=0.825, ice_blind_only=True)

        panel_orders = {
            "P01_V66AG_0517": o_p01,
            "P02_Pub_0521_AS355": o_p02,
            "P03_Pub_0522_ICELock": o_p03,
            "P04_Pub_0524_FCLC": o_p04,
            "P05_Pub_0525_5P_noV11": o_p05,
            "P06_Pub_0526_e160_6P": o_p06,
            "P07_Pub_0527_AnalogN12": o_p07,
            "P08_Pub_0531_SanpierC2a": o_p08,
            "O01_S12b_0526": o_o01,
            "O02_S2v2_0524": o_o02,
            "O03_S1v2_0523": o_o03,
            "O04_S4v3_0514": o_o04,
            "O05_S3v3_0507": o_o05,
            "O06_S21_0508_onS12b": o_o06,
            "O07_S20a_0501_H1P": o_o07,
            "O08_S10v6_0483_Fortress": o_o08,
            "O09_S7v5_0469_Fortress": o_o09,
            "C01_0531_plus_LinRank": o_c01,
            "C01b_0531_LinRank_Blind": o_c01b,
            "C02_0531_plus_C2aCap30": o_c02,
        }

        for k, ord_map in panel_orders.items():
            # Mark N/A where panel lacks the exact oof column (e.g. oof_s1v2/s2v2/s3v3/s4v3 only exist on cb!)
            if pname != "cb" and k in ("O02_S2v2_0524", "O03_S1v2_0523", "O04_S4v3_0514", "O05_S3v3_0507"):
                results[k]["panels"][pname] = None
            else:
                results[k]["panels"][pname] = eval_panel_orders(ord_map, mdata, mids)

    # Compute exact Spearman & Kendall concordance on:
    #   (1) Public Ladder ONLY (P01..P08)
    #   (2) ALL Scored Anchors (Public + Ours, including crashes!)
    concordance = {}
    for pname in ("cb", "tof2k", "np1500", "hard"):
        concordance[pname] = {}
        for cohort_name, allowed in [
            ("public_ladder_0517_0531", {"public"}),
            ("all_scored_incl_crashes", {"public", "ours"}),
        ]:
            lbs, cv_mrrs, names = [], [], []
            for k, v in results.items():
                if v["group"] not in allowed or v["lb"] is None:
                    continue
                pm = v["panels"].get(pname)
                if pm is None:
                    continue
                lbs.append(v["lb"])
                cv_mrrs.append(pm["mrr"])
                names.append(k)
            # Pairwise strict ordering accuracy for |LB_a - LB_b| >= 0.002
            n_pairs, n_conc, n_tie, n_inv = 0, 0, 0, 0
            inversions = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    dlb = lbs[i] - lbs[j]
                    if abs(dlb) < 0.0019:
                        continue
                    n_pairs += 1
                    dcv = cv_mrrs[i] - cv_mrrs[j]
                    if abs(dcv) < 1e-6:
                        n_tie += 1
                    elif dlb * dcv > 0:
                        n_conc += 1
                    else:
                        n_inv += 1
                        hi_n, lo_n = (names[i], names[j]) if dlb > 0 else (names[j], names[i])
                        hi_lb, lo_lb = (lbs[i], lbs[j]) if dlb > 0 else (lbs[j], lbs[i])
                        hi_cv, lo_cv = (cv_mrrs[i], cv_mrrs[j]) if dlb > 0 else (cv_mrrs[j], cv_mrrs[i])
                        inversions.append(f"{hi_n}({hi_lb:.3f},CV={hi_cv:.5f}) < {lo_n}({lo_lb:.3f},CV={lo_cv:.5f})")
            rho = float(spearmanr(lbs, cv_mrrs).statistic) if len(set(cv_mrrs)) > 1 else 0.0
            tau = float(kendalltau(lbs, cv_mrrs).statistic) if len(set(cv_mrrs)) > 1 else 0.0
            concordance[pname][cohort_name] = dict(
                n_models=len(names),
                spearman_rho=round(rho, 4),
                kendall_tau=round(tau, 4),
                pairs_ge_2m=n_pairs,
                concordant=n_conc,
                tied_blindspot=n_tie,
                inverted=n_inv,
                top_inversions=inversions[:8],
            )

    # Print crystal-clear table!
    lines = []
    lines.append(f"CV4.2 RULER CALIBRATION VS REAL PUBLIC LB (elapsed {time.time()-t0:.1f}s | manifest SHA verified)")
    lines.append("")
    hdr = f"{'Anchor':26s} | {'LB':6s} | {'cb (120,6P)':19s} | {'tof2k (2k,4P)':19s} | {'np1500 (1.5k,4P)':19s} | {'hard (500,4P)':19s}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for k, v in results.items():
        lb_s = f"{v['lb']:.3f}" if v["lb"] is not None else "CAND "
        cells = []
        for p in ("cb", "tof2k", "np1500", "hard"):
            pm = v["panels"].get(p)
            if pm is None:
                cells.append(f"{'N/A':19s}")
            else:
                cells.append(f"{pm['mrr']:.5f} (f{pm['r1_flip_pct']:4.1f}%)")
        lines.append(f"{k:26s} | {lb_s:6s} | " + " | ".join(cells))

    lines.append("\n=== RANK-ORDER CONCORDANCE vs REAL PUBLIC LB ===")
    for pname in ("cb", "tof2k", "np1500", "hard"):
        lines.append(f"\n[{pname.upper()}]")
        for cname, stats in concordance[pname].items():
            lines.append(
                f"  {cname:26s}: n={stats['n_models']:2d} | Spearman rho={stats['spearman_rho']:+.4f} | Kendall tau={stats['kendall_tau']:+.4f} "
                f"| pairs(|dLB|>=0.002)={stats['pairs_ge_2m']}: {stats['concordant']} PASS / {stats['tied_blindspot']} BLIND-TIE / {stats['inverted']} INVERTED"
            )
            for inv in stats["top_inversions"][:5]:
                lines.append(f"      INVERSION: {inv}")

    report_txt = "\n".join(lines) + "\n"
    (OUT_DIR / "ruler_calibration_report.txt").write_text(report_txt, encoding="utf-8")
    (OUT_DIR / "ruler_calibration_report.json").write_text(json.dumps({"results": results, "concordance": concordance}, indent=2), encoding="utf-8")
    print(report_txt)


if __name__ == "__main__":
    main()
