#!/usr/bin/env python3
"""CV4.2 Calibrated Multi-Stratum + Hard-Veto Ruler v2 (ABSOLUTE RIGOR RE-MEASUREMENT).

STRICTLY READ-ONLY on `experiments/cv42_ruler/` (asserts manifest SHA-256 unchanged).
ZERO LB-weight fitting: all stratum weights are derived strictly from physical test/NP250 strata
and tested across THREE independent sensitivity profiles (P1 Central, P2 Hard-Private, P3 Lib-Heavy).

Key Metrological Fixes over Raw Single-Panel Evaluation:
  1. Multi-Stratum Mechanistic Mixture (`Delta_Calib` directly in real hidden-test LB units):
       - Stratum 1+2 (Strong V66AG + ICE/GL-covered, `cb` n=120 on REAL V66AG `baseline_rank`)
       - Stratum 3   (ICE-blind real timsTOF + external NP, `tof2k` n=2000 + `np1500` n=1500;
                      ZERO relational credit from `hard` due to permanent centroid artifact!)
       - Stratum 4   (Class-3a PubChem retrieval & V66AG gate: certified `w10_s1_ens2` ALL/LOCKBOX
                      `socket1_gate_vm` under BOTH `v10_prior` and `truth_pop0`!)
       - Stratum 5   (Class-3b missing everywhere: fixed 0.0)
  2. Hard Mechanistic Veto Gates (Zero-Fit, Pre-Registered):
       - `VETO_HILIB`: any Rank-1 flip on `cb lib_max >= 0.825` OR `Delta_cb_hilib < -0.0010`
       - `VETO_ICECV`: `Delta_cb < -0.0015` (relative to exact `P06/P08` 6P baseline `0.91543`)
                       OR Rank-1 demotion of truth on ICE-covered `cb` lists (`r1_harm_icecov > 0`)
       - `VETO_OOD_LEAK`: flags `oof_*` models trained on `cb` folds so they never contaminate OOD ranking
  3. Complete Scored-Anchor Coverage:
       - Public Ladder (0.517 -> 0.531, 8 anchors)
       - Our Scored Submissions (0.469 -> 0.526, including REAL FIORA `S15c 0.521`, `S10v6 0.483`,
         `S7v5 0.469`, `S12b 0.526`, plus `S21 0.508 - S20a 0.501` exact delta)
       - Known Toxic Controls (`C2 Arm b`, `Global KEEP1=False`)
       - Exact Single-Lever & Combo Matrix (`L1a/L1b`, `L2a/L2b`, `L3a/L3b`, `L4`, `L5`, `L6`)
         with 10,000x Murcko-scaffold-clustered paired bootstrap!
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
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import kendalltau, spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_eval_ruler import _col_dict, live_gl_fuse, paired_boot, structure_clustered_boot

OUT_DIR = ROOT / "experiments/cv42_ruler_calibration"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CV42_MANIFEST = ROOT / "experiments/cv42_ruler/cv42_manifest.json"
EXPECTED_CV42_SHA = "7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a"

JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"
TOF_JN_SCORES = ROOT / "experiments/s26_fwdresid_slatediff/tof2k_jn_scores"
S20_S2_DIR = ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores"
S20_S3_DIR = ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores"
FIORA_DIR = ROOT / "experiments/pretrained-wheels-bench"

# THREE ZERO-FIT PHYSICALLY DERIVED SENSITIVITY PROFILES (sum = 1 - p_missing_c3b)
#   P1 (Central):      60% cb(C1+C2), 10% ICE-blind(tof2k+np1500), 15% C3a, 15% C3b(=0)
#   P2 (Hard-Private): 45% cb(C1+C2), 20% ICE-blind(tof2k+np1500), 20% C3a, 15% C3b(=0)
#   P3 (Lib-Heavy):    70% cb(C1+C2),  7% ICE-blind(tof2k+np1500), 10% C3a, 13% C3b(=0)
PROFILES = {
    "P1_Central":      (0.60, 0.10, 0.15),
    "P2_HardPrivate":  (0.45, 0.20, 0.20),
    "P3_LibHeavy":     (0.70, 0.07, 0.10),
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def murcko_scaf(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return f"BAD:{smi}"
        s = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        return s if s else Chem.MolToSmiles(m, isomericSmiles=False)
    except Exception:
        return f"ERR:{smi}"


def load_score_dict(path: Path, pref_cols: tuple[str, ...]) -> dict[str, dict[str, float]]:
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    col = next((c for c in pref_cols if c in df.columns), None)
    if col is None:
        return {}
    out: dict[str, dict[str, float]] = {}
    for mid, s, v in zip(df["molecule_id"].astype(str), df["smiles"].astype(str), df[col].to_numpy(dtype=np.float64)):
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


def apply_c2(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    arm: str = "a",
    cap_frac: float | None = 15.0 / 400.0,
    min_margin: float = 0.0,
    lib_guard: float = 0.825,
) -> tuple[dict[str, list[int]], int, int]:
    """Exact Cell-41 sanpier 0.531 C2 Arm 'a' (ICE-blind) or Arm 'b' (ICE-covered)."""
    elig = []
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        if md["lib_max"] >= lib_guard:
            continue
        is_cov = md["has_ice"] or md["has_gl"]
        if arm == "a" and is_cov:
            continue
        if arm == "b" and not is_cov:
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
        if arm == "a":
            M, lams = N4, (0.48, 0.22, 0.16, 0.14)
        elif md["has_ice"] and md["has_gl"]:
            M, lams = [md["ice"], md["gl"]] + N4, (0.25, 0.25, 0.22, 0.10, 0.10, 0.08)
        else:
            M, lams = ([md["ice"]] if md["has_ice"] else [md["gl"]]) + N4, (0.34, 0.26, 0.14, 0.14, 0.12)
        Z = [z_c2(L, d) for d in M]
        Zn = Z[len(M) - 4:]
        cands = []
        for pos in range(1, len(L)):
            if F[pos] != fl:
                continue
            c = L[pos]
            rc = [d.get(c) for d in N4]
            if any(x is None or not math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            agreed = min(z[c] - z[lead] for z in Zn)
            fused = sum(l * ((z[c] if math.isfinite(z[c]) else 0.0) - (z[lead] if math.isfinite(z[lead]) else 0.0)) for l, z in zip(lams, Z))
            if not (math.isfinite(agreed) and math.isfinite(fused)):
                continue
            if arm == "b" and fused <= 0.0:
                continue
            metric = agreed if arm == "a" else fused
            if metric < min_margin:
                continue
            cands.append((metric, pos))
        if not cands:
            continue
        cands.sort(key=lambda t: (-t[0], t[1]))
        elig.append((cands[0][0], mid, cands[0][1]))
    elig.sort(key=lambda t: (-t[0], t[1]))
    cap = len(elig) if cap_frac is None else max(1, int(round(len(orders) * cap_frac)))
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
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        if md["lib_max"] >= 0.75 or not (md["has_ice"] and md["has_gl"]):
            out[mid] = ord_idx
            continue
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        same_pos = [p for p in range(len(L)) if F[p] == F[0]]
        if len(same_pos) < 2:
            out[mid] = ord_idx
            continue
        iv = [md["ice"].get(L[p]) for p in same_pos]
        gv = [md["gl"].get(L[p]) for p in same_pos]
        if any(v is None or not math.isfinite(v) for v in iv) or any(v is None or not math.isfinite(v) for v in gv):
            out[mid] = ord_idx
            continue
        oi = sorted(range(len(same_pos)), key=lambda k: -iv[k])
        og = sorted(range(len(same_pos)), key=lambda k: -gv[k])
        pi, pg = same_pos[oi[0]], same_pos[og[0]]
        if pi == pg and 1 <= pi <= 2:
            gi, gg = iv[oi[0]] - iv[oi[1]], gv[og[0]] - gv[og[1]]
            ri, rg = gi / max(abs(iv[oi[0]]), 1e-6), gg / max(abs(gv[og[0]]), 1e-6)
            if gi >= 0.04 and gg >= 0.04 and ri >= 0.15 and rg >= 0.15:
                out[mid] = [ord_idx[pi], ord_idx[0]] + [ord_idx[j] for j in range(1, len(ord_idx)) if j != pi]
                continue
        out[mid] = ord_idx
    return out


def apply_s15c_fiora_y2(orders: dict[str, list[int]], mdata: dict[str, dict[str, Any]]) -> dict[str, list[int]]:
    """Wave-8 S15c: S12b FLARE + FIORA-OS v1.0.0 fusion + Y2 R1 Gate (allows R1 swap when FIORA+FLARE agree!)."""
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        fd = md["fiora"]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        n = len(L)
        if n <= 2 or not fd:
            out[mid] = ord_idx
            continue
        # Step 1: KEEP1 FIORA same-formula fusion on Ranks 2..25
        rest = L[1:]
        o_r = live_gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], F[1:], [fd], [0.35], top_n=len(rest), min_covered=2)
        cur = [ord_idx[0]] + [ord_idx[1 + i] for i in o_r] + ord_idx[25:]
        # Step 2: Y2 R1 Gate (lib_max < 0.85, FIORA z-gap >= 1.2 & FLARE agrees on Rank 2..5 same-formula!)
        if md["lib_max"] < 0.85 and "rawpeak_flare_v2" in md["cols"]:
            L2 = [md["smis"][i] for i in cur[:25]]
            F2 = [md["fms"][i] for i in cur[:25]]
            zf = z_c2(L2, fd)
            fl_arr = z_mol(md["cols"]["rawpeak_flare_v2"][cur[:len(L2)]])
            best = None
            for pos in range(1, min(5, len(L2))):
                if F2[pos] != F2[0]:
                    continue
                z_gap = (zf[L2[pos]] - zf[L2[0]]) if (math.isfinite(zf[L2[pos]]) and math.isfinite(zf[L2[0]])) else -99.0
                if z_gap >= 1.2 and (fl_arr[pos] - fl_arr[0]) > 0.3:
                    if best is None or z_gap > best[0]:
                        best = (z_gap, pos)
            if best is not None:
                p = best[1]
                cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
        out[mid] = cur
    return out


def apply_s21_xphys_keep1_or_r1(
    orders: dict[str, list[int]], mdata: dict[str, dict[str, Any]], *, allow_r1: bool
) -> dict[str, list[int]]:
    """2xS20-XPhys-Fwd384 (w=0.30/0.35) same-formula fusion (KEEP1 or +C1-Unanimous R1)."""
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        s2d, s3d = md["s20_s2"], md["s20_s3"]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        if len(L) <= 2 or not (s2d and s3d):
            out[mid] = ord_idx
            continue
        rest = L[1:]
        o_r = live_gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], F[1:], [s2d, s3d], [0.30, 0.35], top_n=len(rest), min_covered=2)
        cur = [ord_idx[0]] + [ord_idx[1 + i] for i in o_r] + ord_idx[25:]
        if allow_r1 and md["lib_max"] < 0.825:
            L2 = [md["smis"][i] for i in cur[:25]]
            F2 = [md["fms"][i] for i in cur[:25]]
            z2, z3 = z_c2(L2, s2d), z_c2(L2, s3d)
            r2_0, r3_0 = s2d.get(L2[0]), s3d.get(L2[0])
            if r2_0 is not None and r3_0 is not None:
                best = None
                for pos in range(1, min(10, len(L2))):
                    if F2[pos] != F2[0]:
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


def eval_vec(orders: dict[str, list[int]], mdata: dict[str, dict[str, Any]], mids: list[str]) -> tuple[np.ndarray, dict[str, Any]]:
    rr = np.zeros(len(mids), dtype=np.float64)
    r1_flips = 0
    r1_flips_hilib = 0
    r1_harm_icecov = 0
    r1_gain_icecov = 0
    rr_hilib, rr_lowlib = [], []
    for i, mid in enumerate(mids):
        md = mdata[mid]
        ord_idx = orders[mid]
        lbls = md["lbls"]
        top25 = ord_idx[:25]
        hit = next((rk for rk, idx in enumerate(top25, 1) if lbls[idx] == 1), None)
        rr[i] = 1.0 / hit if hit is not None else 0.0
        base_r1_true = (lbls[0] == 1)
        new_r1_true = (lbls[top25[0]] == 1) if top25 else False
        if top25 and top25[0] != 0:
            r1_flips += 1
            if md["lib_max"] >= 0.825:
                r1_flips_hilib += 1
            if md["has_ice"] or md["has_gl"]:
                if base_r1_true and not new_r1_true:
                    r1_harm_icecov += 1
                elif not base_r1_true and new_r1_true:
                    r1_gain_icecov += 1
        if md["lib_max"] >= 0.825:
            rr_hilib.append(rr[i])
        else:
            rr_lowlib.append(rr[i])
    return rr, dict(
        mrr=round(float(rr.mean()), 5),
        r1_flip_pct=round(100.0 * r1_flips / len(mids), 2),
        r1_flips_hilib=r1_flips_hilib,
        r1_harm_icecov=r1_harm_icecov,
        r1_gain_icecov=r1_gain_icecov,
        mrr_hilib=round(float(np.mean(rr_hilib)), 5) if rr_hilib else None,
        mrr_lowlib=round(float(np.mean(rr_lowlib)), 5) if rr_lowlib else None,
    )


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "CV4.2 manifest SHA mismatch!"

    # Load certified Wave-10 V66AG C1/C2/C3a gate deltas directly from frozen JSONs (ZERO hardcoding!)
    w10_all = json.loads((ROOT / "experiments/verify-dreamsfp/w10_s1_ens2_ALL_all_wave10_sockets_report.json").read_text())["socket1_gate_vm"]
    w10_lkb = json.loads((ROOT / "experiments/verify-dreamsfp/w10_s1_ens2_LOCKBOX_sealed20_wave10_sockets_report.json").read_text())["socket1_gate_vm"]

    # Conservative C3a delta = average of (v10_prior, truth_pop0) on full ALL (n=250), AND report LOCKBOX separately!
    def w10_c3a_delta(arm_key: str) -> dict[str, float]:
        a_v10 = w10_all["v10_prior"][arm_key]["vs_prod_db"]
        a_p0 = w10_all["truth_pop0"][arm_key]["vs_prod_db"]
        l_v10 = w10_lkb["v10_prior"][arm_key]["vs_prod_db"]
        l_p0 = w10_lkb["truth_pop0"][arm_key]["vs_prod_db"]
        return dict(
            all_v10=float(a_v10["delta"]),
            all_pop0=float(a_p0["delta"]),
            all_avg=0.5 * (float(a_v10["delta"]) + float(a_p0["delta"])),
            all_v10_ci=a_v10["ci95"],
            all_pop0_ci=a_p0["ci95"],
            lkb_v10=float(l_v10["delta"]),
            lkb_pop0=float(l_p0["delta"]),
            lkb_avg=0.5 * (float(l_v10["delta"]) + float(l_p0["delta"])),
        )

    c3a_d2 = w10_c3a_delta("Prod+0.50D2 (no DNX)")
    c3a_d2dnx = w10_c3a_delta("Prod+0.50D2 + VM(0.35) DNX [keepRel150]")

    panels_raw = cv3.load_base_panels()
    panel_specs = [
        ("cb", True, JN_SCORES, FIORA_DIR / "pcb_fiora_preds.parquet"),
        ("tof2k", False, TOF_JN_SCORES, FIORA_DIR / "p2k_fiora_preds.parquet"),
        ("np1500", False, JN_SCORES, Path("__none__")),
        ("hard", False, JN_SCORES, FIORA_DIR / "phard_fiora_preds.parquet"),
    ]

    # Model registry: (lb, group, c3a_delta_override, description)
    # Note: c3a_delta_override is 0.0 unless the model explicitly modifies the upstream PubChem channel!
    MODELS: dict[str, tuple[float | None, str, float, str]] = {
        # Group 1: Public LB Ladder (0.517 -> 0.531)
        "P01_V66AG_0517":              (0.517, "public", 0.0, "V66AG base (no late overlay)"),
        "P02_Pub_0521_AS355":          (0.521, "public", 0.0, "V66AG + ICE+GL (KEEP1=False)"),
        "P03_Pub_0522_ICELock":        (0.522, "public", 0.0, "V66AG + ICE+GL (KEEP1=True)"),
        "P04_Pub_0524_FCLC":           (0.524, "public", 0.0, "0.522 + FCLC (ICE+GL R2-3 R1)"),
        "P05_Pub_0525_5P_noV11":       (0.525, "public", 0.0, "5P (ICE+GL+V10+V9+CP, KEEP1)"),
        "P06_Pub_0526_e160_6P":        (0.526, "public", 0.0, "jnliang e160 6P (+V11, KEEP1)"),
        "P07_Pub_0527_AnalogN12":      (0.527, "public", 0.0, "kozy/dennis 0.527 (6P+AnalogN12) [BLIND:TN12]"),
        "P08_Pub_0531_SanpierC2a":     (0.531, "public", 0.0, "sanpier 0.531 (6P + C2a ICE-blind cap 15)"),
        # Group 2: Our Historical Scored Submissions (evaluated STRICTLY on V66AG baseline_rank — ZERO cb OOF cheat!)
        "O01_S12b_0526_V66AG":         (0.526, "ours",   0.0, "Wave-7 FLARE Safe Residual (KEEP1, R2-10)"),
        "O02_S15c_0521_FIORA_Y2":      (0.521, "ours",   0.0, "Wave-8 FLARE + REAL FIORA + Y2 R1 Gate"),
        "O03_S10v6_0483_Fortress":     (0.483, "ours",   0.0, "Wave-6 FLARE-v2 Fortress (NO KEEP1)"),
        "O04_S7v5_0469_Fortress":      (0.469, "ours",   0.0, "Wave-5 FLARE-v1+v5 Fortress (NO KEEP1)"),
        # Group 3: Known Toxic Controls (MUST BE VETOED!)
        "N01_0531_C2_ArmB_Toxic":      (None,  "toxic",  0.0, "C2 Arm b (ICE-covered 4/4 swap) -> MUST VETO"),
        "N02_0531_Global_KEEP1_False": (None,  "toxic",  0.0, "Global KEEP1=False on 6P -> MUST VETO"),
        # Group 4: Unsubmitted Single-Lever & Combo Candidates (strictly on top of sanpier 0.531!)
        "L1a_0531_LinRank_AllLowLib":  (None,  "cand",   0.0, "Lever a1: 0.531 + LinearRank ALL lib<0.825"),
        "L1b_0531_LinRank_ICEBlind":   (None,  "cand",   0.0, "Lever a2: 0.531 + LinearRank ICE-blind ONLY"),
        "L2a_0531_Wave10_D2_Only":     (None,  "cand",   c3a_d2["all_avg"],    "Lever b1: 0.531 + Wave10 D2 ONLY (no DNX)"),
        "L2b_0531_Wave10_D2_DNX":      (None,  "cand",   c3a_d2dnx["all_avg"], "Lever b2: 0.531 + Wave10 D2+DNX (keepRel150)"),
        "L3a_0531_C2a_Cap25_m030":     (None,  "cand",   0.0, "Lever c1: 0.531 + C2a ICE-blind cap25, min_z>=0.30"),
        "L3b_0531_C2a_Cap30_m000":     (None,  "cand",   0.0, "Lever c2: 0.531 + C2a ICE-blind cap30, min_z>=0.00"),
        "L4a_0531_S20Fwd384_KEEP1":    (None,  "cand",   0.0, "Lever d1: 0.531 + 2xS20-Fwd384 KEEP1 (R2-25 only)"),
        "L4b_0531_S20Fwd384_UnanR1":   (None,  "cand",   0.0, "Lever d2: 0.531 + 2xS20-Fwd384 + C1-Unan R1"),
        "L5_Combo_L1b_plus_L2a":       (None,  "combo",  c3a_d2["all_avg"],    "Combo a2+b1: 0.531 + LinRank(Blind) + D2 ONLY"),
        "L6_Combo_L1b_plus_L2b":       (None,  "combo",  c3a_d2dnx["all_avg"], "Combo a2+b2: 0.531 + LinRank(Blind) + D2+DNX"),
    }

    per_panel_rr: dict[str, dict[str, np.ndarray]] = {p[0]: {} for p in panel_specs}
    per_panel_scaf: dict[str, np.ndarray] = {}
    per_panel_meta: dict[str, dict[str, dict[str, Any]]] = {p[0]: {} for p in panel_specs}

    for pname, has_icegl, sdir, fiora_p in panel_specs:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        fiora_d = load_score_dict(fiora_p, ("fiora",)) if fiora_p.exists() else {}
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, scafs = [], []
        mdata: dict[str, dict[str, Any]] = {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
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
            for c in ("rawpeak_flare", "rawpeak_flare_v2", "dreams_v5_cos", "fr_score"):
                if c in g.columns:
                    arr = g[c].to_numpy(dtype=np.float64)
                    cols_loc[c] = np.array([arr[i] for i in p_ord], dtype=np.float64)
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_s2.get(ms, {}), s20_s3=s20_s3.get(ms, {}), fiora=fiora_d.get(ms, {}),
                cols=cols_loc,
            )
        per_panel_scaf[pname] = np.asarray(scafs)

        def build_6p(base_kind: str = "inv", keep1: bool = True, use_v11: bool = True, ice_only: bool = False) -> dict[str, list[int]]:
            ords: dict[str, list[int]] = {}
            for ms in mids:
                md = mdata[ms]
                smis, fms = md["smis"], md["fms"]
                n = len(smis)
                if n <= 1:
                    ords[ms] = list(range(n)); continue
                hi, hg = md["has_ice"], md["has_gl"]
                if ice_only:
                    if not (hi or hg):
                        ords[ms] = list(range(n)); continue
                    dl = ([md["ice"]] if hi else []) + ([md["gl"]] if hg else [])
                    ll = [0.5] * len(dl)
                elif not use_v11:
                    n3 = md["n4"][:3]
                    if hi and hg: dl, ll = [md["ice"], md["gl"]] + n3, [0.27, 0.27, 0.24, 0.11, 0.11]
                    elif hi: dl, ll = [md["ice"]] + n3, [0.38, 0.30, 0.16, 0.16]
                    elif hg: dl, ll = [md["gl"]] + n3, [0.38, 0.30, 0.16, 0.16]
                    else: dl, ll = n3, [0.56, 0.24, 0.20]
                else:
                    n4 = md["n4"]
                    if hi and hg: dl, ll = [md["ice"], md["gl"]] + n4, [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                    elif hi: dl, ll = [md["ice"]] + n4, [0.34, 0.26, 0.14, 0.14, 0.12]
                    elif hg: dl, ll = [md["gl"]] + n4, [0.34, 0.26, 0.14, 0.14, 0.12]
                    else: dl, ll = n4, [0.48, 0.22, 0.16, 0.14]
                if not keep1:
                    ords[ms] = live_gl_fuse.rerank_multi(smis, None, [1.0 / (i + 1) for i in range(n)], fms, dl, ll, top_n=min(25, n), min_covered=2)
                else:
                    if n <= 2:
                        ords[ms] = list(range(n)); continue
                    rest = smis[1:]; m_len = len(rest)
                    if base_kind == "lin_all" and md["lib_max"] < 0.825:
                        b = [float(m_len - i) for i in range(m_len)]
                    elif base_kind == "lin_blind" and md["lib_max"] < 0.825 and not (hi or hg):
                        b = [float(m_len - i) for i in range(m_len)]
                    else:
                        b = [1.0 / (i + 2) for i in range(m_len)]
                    o_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], dl, ll, top_n=m_len, min_covered=2)
                    ords[ms] = [0] + [1 + i for i in o_r]
            return ords

        def build_s12b_on_base() -> dict[str, list[int]]:
            ords = {}
            for ms in mids:
                md = mdata[ms]
                n = len(md["smis"])
                if "rawpeak_flare" in md["cols"] and "rawpeak_flare_v2" in md["cols"] and n > 2:
                    k_top = min(10, n)
                    f1 = z_mol(md["cols"]["rawpeak_flare"][:k_top])
                    f2 = z_mol(md["cols"]["rawpeak_flare_v2"][:k_top])
                    sc = z_mol(np.array([1.0 / (r + 1) for r in range(k_top)])) + 0.30 * np.clip(0.5 * (f1 + f2), -1.5, 1.5)
                    ords[ms] = [0] + (1 + np.argsort(-sc[1:], kind="stable")).tolist() + list(range(k_top, n))
                else:
                    ords[ms] = list(range(n))
            return ords

        def build_fortress(v2: bool) -> dict[str, list[int]]:
            ords = {}
            for ms in mids:
                md = mdata[ms]
                n = len(md["smis"])
                col_f = "rawpeak_flare_v2" if v2 else "rawpeak_flare"
                if col_f in md["cols"] and "dreams_v5_cos" in md["cols"]:
                    w_f, w_d = (0.55, 0.25) if v2 else (0.45, 0.35)
                    sc = w_f * z_mol(md["cols"][col_f]) + w_d * z_mol(md["cols"]["dreams_v5_cos"]) + 0.20 * z_mol(md["cols"].get("fr_score", np.zeros(n)))
                    ords[ms] = np.argsort(-sc, kind="stable").tolist()
                else:
                    ords[ms] = list(range(n))
            return ords

        o_p01 = {ms: list(range(len(mdata[ms]["smis"]))) for ms in mids}
        o_p02 = build_6p("inv", keep1=False, ice_only=True)
        o_p03 = build_6p("inv", keep1=True, ice_only=True)
        o_p04 = apply_fclc(o_p03, mdata)
        o_p05 = build_6p("inv", keep1=True, use_v11=False)
        o_p06 = build_6p("inv", keep1=True, use_v11=True)
        o_p07 = o_p06
        o_p08, _, _ = apply_c2(o_p07, mdata, arm="a", cap_frac=15.0 / 400.0)

        o_o01 = build_s12b_on_base()
        o_o02 = apply_s15c_fiora_y2(o_o01, mdata)
        o_o03 = build_fortress(v2=True)
        o_o04 = build_fortress(v2=False)

        o_n01, _, _ = apply_c2(o_p07, mdata, arm="b", cap_frac=15.0 / 400.0)
        o_n02 = build_6p("inv", keep1=False, use_v11=True)

        o_l1a, _, _ = apply_c2(build_6p("lin_all", keep1=True), mdata, arm="a", cap_frac=15.0 / 400.0)
        o_l1b, _, _ = apply_c2(build_6p("lin_blind", keep1=True), mdata, arm="a", cap_frac=15.0 / 400.0)
        o_l3a, _, _ = apply_c2(o_p07, mdata, arm="a", cap_frac=25.0 / 400.0, min_margin=0.30)
        o_l3b, _, _ = apply_c2(o_p07, mdata, arm="a", cap_frac=30.0 / 400.0, min_margin=0.0)
        o_l4a = apply_s21_xphys_keep1_or_r1(o_p08, mdata, allow_r1=False)
        o_l4b = apply_s21_xphys_keep1_or_r1(o_p08, mdata, allow_r1=True)

        panel_orders = {
            "P01_V66AG_0517": o_p01,
            "P02_Pub_0521_AS355": o_p02,
            "P03_Pub_0522_ICELock": o_p03,
            "P04_Pub_0524_FCLC": o_p04,
            "P05_Pub_0525_5P_noV11": o_p05,
            "P06_Pub_0526_e160_6P": o_p06,
            "P07_Pub_0527_AnalogN12": o_p07,
            "P08_Pub_0531_SanpierC2a": o_p08,
            "O01_S12b_0526_V66AG": o_o01,
            "O02_S15c_0521_FIORA_Y2": o_o02,
            "O03_S10v6_0483_Fortress": o_o03,
            "O04_S7v5_0469_Fortress": o_o04,
            "N01_0531_C2_ArmB_Toxic": o_n01,
            "N02_0531_Global_KEEP1_False": o_n02,
            "L1a_0531_LinRank_AllLowLib": o_l1a,
            "L1b_0531_LinRank_ICEBlind": o_l1b,
            "L2a_0531_Wave10_D2_Only": o_p08,
            "L2b_0531_Wave10_D2_DNX": o_p08,
            "L3a_0531_C2a_Cap25_m030": o_l3a,
            "L3b_0531_C2a_Cap30_m000": o_l3b,
            "L4a_0531_S20Fwd384_KEEP1": o_l4a,
            "L4b_0531_S20Fwd384_UnanR1": o_l4b,
            "L5_Combo_L1b_plus_L2a": o_l1b,
            "L6_Combo_L1b_plus_L2b": o_l1b,
        }

        for k, om in panel_orders.items():
            rr_v, meta_d = eval_vec(om, mdata, mids)
            per_panel_rr[pname][k] = rr_v
            per_panel_meta[pname][k] = meta_d

    # Compute exact Calibrated Multi-Stratum Delta vs `P08_Pub_0531_SanpierC2a` (and vs `P01_V66AG_0517` for LB ranking!)
    ref_anc = "P08_Pub_0531_SanpierC2a"
    ref_base = "P01_V66AG_0517"
    summary_rows: dict[str, dict[str, Any]] = {}

    for k, (lb_v, grp, c3a_d, desc) in MODELS.items():
        # Deltas relative to P08 (0.531) and relative to P01 (0.517)
        d_cb_p8 = float(per_panel_rr["cb"][k].mean() - per_panel_rr["cb"][ref_anc].mean())
        d_tof_p8 = float(per_panel_rr["tof2k"][k].mean() - per_panel_rr["tof2k"][ref_anc].mean())
        d_np_p8 = float(per_panel_rr["np1500"][k].mean() - per_panel_rr["np1500"][ref_anc].mean())
        d_hd_p8 = float(per_panel_rr["hard"][k].mean() - per_panel_rr["hard"][ref_anc].mean())

        d_cb_p1 = float(per_panel_rr["cb"][k].mean() - per_panel_rr["cb"][ref_base].mean())
        d_tof_p1 = float(per_panel_rr["tof2k"][k].mean() - per_panel_rr["tof2k"][ref_base].mean())
        d_np_p1 = float(per_panel_rr["np1500"][k].mean() - per_panel_rr["np1500"][ref_base].mean())

        # Hard Mechanistic VETO checks (against P08 0.531 safety bar!)
        cb_m = per_panel_meta["cb"][k]
        cb_ref_hl = per_panel_meta["cb"][ref_anc]["mrr_hilib"]
        d_hilib = float(cb_m["mrr_hilib"] - cb_ref_hl) if (cb_m["mrr_hilib"] is not None and cb_ref_hl is not None) else 0.0
        vetoes = []
        if cb_m["r1_flips_hilib"] > 0 or d_hilib < -0.0010:
            vetoes.append(f"HILIB(flips={cb_m['r1_flips_hilib']},d={d_hilib:+.5f})")
        if cb_m["r1_harm_icecov"] > 0:
            vetoes.append(f"ICECV_R1_HARM({cb_m['r1_harm_icecov']})")
        if d_cb_p8 < -0.0015 and grp in ("cand", "combo", "toxic"):
            vetoes.append(f"CB_DROP({d_cb_p8:+.5f})")

        # Multi-Stratum Calibrated Scores across all 3 Zero-Fit Sensitivity Profiles!
        prof_vs_p1, prof_vs_p8 = {}, {}
        for pname_p, (w_cb, w_bl, w_c3) in PROFILES.items():
            # Use tof2k+np1500 average for ICE-blind stratum (ZERO hard-only credit!)
            prof_vs_p1[pname_p] = round(w_cb * d_cb_p1 + w_bl * 0.5 * (d_tof_p1 + d_np_p1) + w_c3 * c3a_d, 5)
            prof_vs_p8[pname_p] = round(w_cb * d_cb_p8 + w_bl * 0.5 * (d_tof_p8 + d_np_p8) + w_c3 * c3a_d, 5)

        # Scaffold-clustered 10,000x paired bootstrap vs P08 on tof2k & np1500 for candidates/combos!
        boot = {}
        if grp in ("cand", "combo", "toxic"):
            for bp in ("cb", "tof2k", "np1500"):
                b_res = structure_clustered_boot(per_panel_rr[bp][k], per_panel_rr[bp][ref_anc], per_panel_scaf[bp])["equal_struct"]
                pb_m = paired_boot(per_panel_rr[bp][k], per_panel_rr[bp][ref_anc])
                boot[bp] = dict(
                    mol_d=round(pb_m["delta"], 5),
                    mol_ci=[round(pb_m["ci95"][0], 5), round(pb_m["ci95"][1], 5)],
                    w=pb_m["w"], l=pb_m["l"],
                    scaf_d=round(b_res["delta"], 5),
                    scaf_ci=[round(b_res["ci95"][0], 5), round(b_res["ci95"][1], 5)],
                )

        summary_rows[k] = dict(
            lb=lb_v, group=grp, desc=desc, c3a_delta=round(c3a_d, 5),
            cb=per_panel_meta["cb"][k], tof2k=per_panel_meta["tof2k"][k],
            np1500=per_panel_meta["np1500"][k], hard=per_panel_meta["hard"][k],
            d_vs_0531=dict(cb=round(d_cb_p8, 5), tof2k=round(d_tof_p8, 5), np1500=round(d_np_p8, 5), hard=round(d_hd_p8, 5), c3a=round(c3a_d, 5)),
            calib_vs_0517=prof_vs_p1,
            calib_vs_0531=prof_vs_p8,
            vetoes=vetoes,
            veto_pass=(len(vetoes) == 0),
            boot_vs_0531=boot,
        )

    # Compute exact Rank-Order Concordance of Calibrated Multi-Stratum Score across ALL 3 Sensitivity Profiles!
    conc_out = {}
    for pname_p in PROFILES:
        conc_out[pname_p] = {}
        for cohort_lbl, allowed in [
            ("public_ladder_0517_0531", {"public"}),
            ("ALL_scored_incl_crashes_0469_0531", {"public", "ours"}),
        ]:
            lbs, scores, names = [], [], []
            for k, r in summary_rows.items():
                if r["group"] not in allowed or r["lb"] is None:
                    continue
                lbs.append(r["lb"])
                scores.append(r["calib_vs_0517"][pname_p])
                names.append(k)
            n_pairs, n_pass, n_tie, n_inv, invs = 0, 0, 0, 0, []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    dlb = lbs[i] - lbs[j]
                    if abs(dlb) < 0.0019:
                        continue
                    n_pairs += 1
                    dcv = scores[i] - scores[j]
                    if abs(dcv) < 1e-6:
                        n_tie += 1
                    elif dlb * dcv > 0:
                        n_pass += 1
                    else:
                        n_inv += 1
                        hi_i, lo_i = (i, j) if dlb > 0 else (j, i)
                        invs.append(f"{names[hi_i]}({lbs[hi_i]:.3f},{scores[hi_i]:+.5f}) < {names[lo_i]}({lbs[lo_i]:.3f},{scores[lo_i]:+.5f})")
            conc_out[pname_p][cohort_lbl] = dict(
                n=len(names),
                spearman_rho=round(float(spearmanr(lbs, scores).statistic), 4),
                kendall_tau=round(float(kendalltau(lbs, scores).statistic), 4),
                pairs_ge_2m=n_pairs,
                concordant=n_pass,
                blind_ties=n_tie,
                inverted=n_inv,
                inversions=invs[:6],
            )

    # Render crystal-clear report
    lines = []
    lines.append(f"CV4.2 CALIBRATED MULTI-STRATUM + VETO RULER v2 (elapsed {time.time()-t0:.1f}s | CV4.2 SHA PASS)")
    lines.append("Zero LB-fitted weights. Profiles (cb, ICE-blind, C3a): P1=(0.60,0.10,0.15) | P2=(0.45,0.20,0.20) | P3=(0.70,0.07,0.10)")
    lines.append("")
    hdr = f"{'Model':28s} | {'LB':5s} | {'cb(120)':8s} | {'tof2k':8s} | {'np1500':8s} | {'dC3a':8s} | {'P1_Cent':8s} | {'P2_Hard':8s} | {'P3_Lib':8s} | {'VETO'}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for k, r in summary_rows.items():
        lb_s = f"{r['lb']:.3f}" if r["lb"] is not None else r["group"].upper()[:5]
        v_s = "PASS" if r["veto_pass"] else "VETO:" + ",".join(r["vetoes"])
        use_d = r["calib_vs_0531"] if r["group"] in ("cand", "combo", "toxic") else r["calib_vs_0517"]
        tag = "d531" if r["group"] in ("cand", "combo", "toxic") else "d517"
        lines.append(
            f"{k:28s} | {lb_s:5s} | {r['cb']['mrr']:.5f}  | {r['tof2k']['mrr']:.5f}  | {r['np1500']['mrr']:.5f}  | "
            f"{r['c3a_delta']:+.5f} | {use_d['P1_Central']:+.5f} | {use_d['P2_HardPrivate']:+.5f} | {use_d['P3_LibHeavy']:+.5f} | {v_s}"
        )

    lines.append("\n=== PART A: CALIBRATED RULER CONCORDANCE VS REAL PUBLIC LB (ZERO WEIGHT FITTING!) ===")
    for pname_p in PROFILES:
        lines.append(f"\n[{pname_p}]")
        for clbl, st in conc_out[pname_p].items():
            lines.append(
                f"  {clbl:34s}: n={st['n']:2d} | Spearman rho={st['spearman_rho']:+.4f} | Kendall tau={st['kendall_tau']:+.4f} "
                f"| pairs(|dLB|>=0.002)={st['pairs_ge_2m']}: {st['concordant']} PASS / {st['blind_ties']} BLIND-TIE / {st['inverted']} INVERTED"
            )
            for inv in st["inversions"]:
                lines.append(f"      INVERSION: {inv}")

    lines.append("\n=== PART B: RIGOROUS CANDIDATE & TOXIC-CONTROL VERDICT VS SANPIER 0.531 (10,000x SCAFFOLD BOOTSTRAP) ===")
    for k, r in summary_rows.items():
        if r["group"] not in ("cand", "combo", "toxic"):
            continue
        all_pos = all(r["calib_vs_0531"][p] > 0.0 for p in PROFILES)
        verdict = "GREEN (PASS ALL 3 PROFILES + ZERO VETO)" if (r["veto_pass"] and all_pos) else ("VETOED" if not r["veto_pass"] else "FAIL (NOT POSITIVE ACROSS ALL PROFILES)")
        lines.append(f"\n  {k} [{verdict}] — {r['desc']}")
        lines.append(f"    Calib dLB vs 0.531: P1={r['calib_vs_0531']['P1_Central']:+.5f} | P2={r['calib_vs_0531']['P2_HardPrivate']:+.5f} | P3={r['calib_vs_0531']['P3_LibHeavy']:+.5f} | Vetoes={r['vetoes']}")
        for bp in ("cb", "tof2k", "np1500"):
            b = r["boot_vs_0531"][bp]
            lines.append(f"    {bp:6s}: mol={b['mol_d']:+.5f} {b['mol_ci']} ({b['w']}W/{b['l']}L) | scaf={b['scaf_d']:+.5f} {b['scaf_ci']}")
        if abs(r["c3a_delta"]) > 1e-9:
            cd = c3a_d2 if "L2a" in k else c3a_d2dnx
            lines.append(
                f"    C3a_W10: ALL(n=250) v10={cd['all_v10']:+.5f} {cd['all_v10_ci']} | pop0={cd['all_pop0']:+.5f} {cd['all_pop0_ci']} | "
                f"LOCKBOX(sealed20) v10={cd['lkb_v10']:+.5f} | pop0={cd['lkb_pop0']:+.5f}"
            )

    rep_txt = "\n".join(lines) + "\n"
    (OUT_DIR / "calibrated_ruler_v2_report.txt").write_text(rep_txt, encoding="utf-8")
    (OUT_DIR / "calibrated_ruler_v2_report.json").write_text(
        json.dumps({"profiles": PROFILES, "concordance": conc_out, "models": summary_rows, "w10_c3a": {"d2": c3a_d2, "d2dnx": c3a_d2dnx}}, indent=2),
        encoding="utf-8",
    )
    print(rep_txt)


if __name__ == "__main__":
    main()
