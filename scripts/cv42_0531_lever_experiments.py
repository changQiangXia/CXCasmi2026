#!/usr/bin/env python3
"""Systematic Single & Embedded (嵌合) Lever Experiment Matrix on `sanpier 0.531`
Measured Strictly on CV4.2 Calibrated Multi-Stratum + Hard-Veto Ruler v2.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` (asserts manifest SHA-256 unchanged).
Writes all outputs cleanly to `experiments/cv42_0531_lever_matrix/`.

Tests:
  - Base: Exact `sanpier 0.531` (`e160 6P KEEP1=True 1/(i+2)` + `C2a` ICE-blind cap 15/400)
  - Family A: ICE-blind `LinearRank_PinR1` de-walling
  - Family B: Upstream Wave-10 PubChem (`B1` pure `D2`, `B2` `D2+DNX keepRel150`)
  - Family C: Cell-41 `C2a` ICE-blind cap & margin-threshold sweeps (`cap25/30/40`, `NoCap + min_z`)
  - Family D: `2xS20-XPhys-Fwd384` standalone AND 6 embedded (嵌合) designs:
      * `D1`: KEEP1 R2-25 only
      * `D2`: UnanR1 all `lib<0.825`
      * `D3`: UnanR1 ICE-blind ONLY
      * `D4`: Embedded into C2a as 5/5 unanimous (`V10+V9+CP+V11+S20`, cap30)
      * `D5`: Embedded into C2a as 5/5 unanimous (`min_z>=0.20`, NoCap)
      * `D6`: `S20` UnanR1 GATED by `4/4` (`V10+V9+CP+V11` ALL > leader)
      * `D7`: `S20` UnanR1 GATED by `>=3/4` (`V10+V9+CP+V11`)
      * `D8`: `S20` embedded directly inside `e160` 7P/5P `rerank_multi` + `C2a 5/5`
  - Family M: 9 Multi-Lever Combos (`a+b`, `b+c`, `b+d`, `a+b+c`, `a+b+d`) with EXACT Synergy/Interaction check!
  - Bonus Family E (on `cb + np1500 + hard` where `dreams_d2_ll`/`dreams_nx_2seed` are precomputed):
      * Orthogonal `DreamsFP-D2` & `DreamsNX` embedded into `e160` R2-25 and `C2a 5/5`!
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

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_calibrated_ruler_v2 import (
    CV42_MANIFEST,
    EXPECTED_CV42_SHA,
    JN_SCORES,
    PROFILES,
    S20_S2_DIR,
    S20_S3_DIR,
    TOF_JN_SCORES,
    eval_vec,
    load_score_dict,
    murcko_scaf,
    sha256_file,
    z_c2,
)
from scripts.cv42_eval_ruler import _col_dict, live_gl_fuse, paired_boot, structure_clustered_boot

OUT_DIR = ROOT / "experiments/cv42_0531_lever_matrix"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_e160(
    mdata: dict[str, dict[str, Any]],
    mids: list[str],
    *,
    lin_blind: bool = False,
    embed_s20: bool = False,
    embed_d2_w: float = 0.0,
    embed_dnx_w: float = 0.0,
) -> dict[str, list[int]]:
    """Run exact e160 Step 6 KEEP1=True fusion with optional embedded levers."""
    ords: dict[str, list[int]] = {}
    for ms in mids:
        md = mdata[ms]
        smis, fms = md["smis"], md["fms"]
        n = len(smis)
        if n <= 2:
            ords[ms] = list(range(n))
            continue
        hi, hg = md["has_ice"], md["has_gl"]
        n4 = md["n4"]
        if hi and hg:
            dl, ll = [md["ice"], md["gl"]] + n4, [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
        elif hi:
            dl, ll = [md["ice"]] + n4, [0.34, 0.26, 0.14, 0.14, 0.12]
        elif hg:
            dl, ll = [md["gl"]] + n4, [0.34, 0.26, 0.14, 0.14, 0.12]
        else:
            dl, ll = list(n4), [0.48, 0.22, 0.16, 0.14]

        if embed_s20 and md["s20_avg"]:
            # Embed S20-Fwd384 inside e160 with sum(lams) preserved = 1.00 (scale existing by 0.82, add 0.18 S20)
            ll = [x * 0.82 for x in ll] + [0.18]
            dl = dl + [md["s20_avg"]]
        if embed_d2_w > 0.0 and md.get("d2_ll"):
            ll = [x * (1.0 - embed_d2_w) for x in ll] + [embed_d2_w]
            dl = dl + [md["d2_ll"]]
        if embed_dnx_w > 0.0 and md.get("dnx"):
            ll = [x * (1.0 - embed_dnx_w) for x in ll] + [embed_dnx_w]
            dl = dl + [md["dnx"]]

        rest = smis[1:]
        m_len = len(rest)
        if lin_blind and md["lib_max"] < 0.825 and not (hi or hg):
            b = [float(m_len - i) for i in range(m_len)]
        else:
            b = [1.0 / (i + 2) for i in range(m_len)]
        o_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], dl, ll, top_n=m_len, min_covered=2)
        ords[ms] = [0] + [1 + i for i in o_r]
    return ords


def run_c2a_general(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    cap_frac: float | None = 15.0 / 400.0,
    min_z: float = 0.0,
    lib_guard: float = 0.825,
    extra_key: str | None = None,
    require_all_extra: bool = True,
) -> tuple[dict[str, list[int]], int, int]:
    """ICE-blind unanimous neural Rank-1 swap (4/4 standard, or 5/5 embedded with S20/D2/DNX!)."""
    elig = []
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        if md["lib_max"] >= lib_guard or md["has_ice"] or md["has_gl"]:
            continue
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        if len(L) < 2:
            continue
        voters = list(md["n4"])
        if extra_key is not None:
            ex = md.get(extra_key) or {}
            if ex:
                voters.append(ex)
            elif require_all_extra:
                continue
        if not all(voters):
            continue
        lead, fl = L[0], F[0]
        rl = [d.get(lead) for d in voters]
        if any(x is None or not math.isfinite(x) for x in rl):
            continue
        Zv = [z_c2(L, d) for d in voters]
        cands = []
        for pos in range(1, len(L)):
            if F[pos] != fl:
                continue
            c = L[pos]
            rc = [d.get(c) for d in voters]
            if any(x is None or not math.isfinite(x) for x in rc) or not all(x > y for x, y in zip(rc, rl)):
                continue
            agreed = min(z[c] - z[lead] for z in Zv)
            if math.isfinite(agreed) and agreed >= min_z:
                cands.append((agreed, pos))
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


def run_s20_stage(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    do_keep1_r225: bool = True,
    allow_r1: bool = False,
    r1_ice_blind_only: bool = False,
    min_4p_agree_for_r1: int = 0,
    z_thr: float = 1.5,
    raw_gap: float = 0.06,
    min_raw: float = 0.40,
) -> dict[str, list[int]]:
    """2xS20-XPhys-Fwd384 post-stage with configurable R1 regime & 4P-agreement guard."""
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        s2d, s3d = md["s20_s2"], md["s20_s3"]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        if len(L) <= 2 or not (s2d and s3d):
            out[mid] = ord_idx
            continue
        if do_keep1_r225:
            rest = L[1:]
            o_r = live_gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], F[1:], [s2d, s3d], [0.30, 0.35], top_n=len(rest), min_covered=2)
            cur = [ord_idx[0]] + [ord_idx[1 + i] for i in o_r] + ord_idx[25:]
        else:
            cur = list(ord_idx)

        can_r1 = allow_r1 and (md["lib_max"] < 0.825) and (not r1_ice_blind_only or not (md["has_ice"] or md["has_gl"]))
        if can_r1:
            L2 = [md["smis"][i] for i in cur[:25]]
            F2 = [md["fms"][i] for i in cur[:25]]
            lead, fl = L2[0], F2[0]
            z2, z3 = z_c2(L2, s2d), z_c2(L2, s3d)
            r2_0, r3_0 = s2d.get(lead), s3d.get(lead)
            if r2_0 is not None and r3_0 is not None:
                N4 = md["n4"]
                rl4 = [d.get(lead) for d in N4]
                best = None
                for pos in range(1, min(10, len(L2))):
                    if F2[pos] != fl:
                        continue
                    c = L2[pos]
                    r2_c, r3_c = s2d.get(c), s3d.get(c)
                    if r2_c is None or r3_c is None:
                        continue
                    if not (
                        r2_c >= min_raw and r3_c >= min_raw
                        and (r2_c - r2_0) >= raw_gap and (r3_c - r3_0) >= raw_gap
                        and (z2[c] - z2[lead]) >= z_thr and (z3[c] - z3[lead]) >= z_thr
                    ):
                        continue
                    if min_4p_agree_for_r1 > 0:
                        n_ag = 0
                        for d4, v0 in zip(N4, rl4):
                            vc = d4.get(c)
                            if vc is not None and v0 is not None and math.isfinite(vc) and math.isfinite(v0) and vc > v0:
                                n_ag += 1
                        if n_ag < min_4p_agree_for_r1:
                            continue
                    sc = min(z2[c] - z2[lead], z3[c] - z3[lead])
                    if best is None or sc > best[0]:
                        best = (sc, pos)
                if best is not None:
                    p = best[1]
                    cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
        out[mid] = cur
    return out


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "CV4.2 manifest SHA mismatch!"

    # Load certified Wave-10 V66AG C3a deltas (exact ALL n=250 avg of v10_prior + truth_pop0)
    w10_all = json.loads((ROOT / "experiments/verify-dreamsfp/w10_s1_ens2_ALL_all_wave10_sockets_report.json").read_text())["socket1_gate_vm"]
    c3a_d2 = 0.5 * (float(w10_all["v10_prior"]["Prod+0.50D2 (no DNX)"]["vs_prod_db"]["delta"]) + float(w10_all["truth_pop0"]["Prod+0.50D2 (no DNX)"]["vs_prod_db"]["delta"]))
    c3a_d2dnx = 0.5 * (float(w10_all["v10_prior"]["Prod+0.50D2 + VM(0.35) DNX [keepRel150]"]["vs_prod_db"]["delta"]) + float(w10_all["truth_pop0"]["Prod+0.50D2 + VM(0.35) DNX [keepRel150]"]["vs_prod_db"]["delta"]))

    panels_raw = cv3.load_base_panels()
    panel_specs = [
        ("cb", True, JN_SCORES),
        ("tof2k", False, TOF_JN_SCORES),
        ("np1500", False, JN_SCORES),
        ("hard", False, JN_SCORES),
    ]

    # Prebuild mdata for all 4 panels
    mdata_by_p: dict[str, dict[str, dict[str, Any]]] = {}
    mids_by_p: dict[str, list[str]] = {}
    scaf_by_p: dict[str, np.ndarray] = {}
    pol_tof2k: dict[str, str] = {}

    for pname, has_icegl, sdir in panel_specs:
        df = panels_raw[pname]
        if pname == "tof2k":
            pol_tof2k = df.groupby("molecule_id")["polarity_stratum"].first().astype(str).to_dict()
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        d2_ll = load_score_dict(JN_SCORES / f"{pname}_dreams_d2_ll.parquet", ("dreams_d2_ll",))
        dnx_2 = load_score_dict(JN_SCORES / f"{pname}_dreams_nx_2seed.parquet", ("dreams_nx_2seed",))
        dnp_c = load_score_dict(JN_SCORES / f"{pname}_dreams_np_cos.parquet", ("dreams_np_cos",))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, scafs, mdata = [], [], {}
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
            d_s2, d_s3 = s20_s2.get(ms, {}), s20_s3.get(ms, {})
            d_savg = {s: 0.5 * (d_s2[s] + d_s3[s]) for s in smis if s in d_s2 and s in d_s3}
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=d_s2, s20_s3=d_s3, s20_avg=d_savg,
                d2_ll=d2_ll.get(ms, {}), dnx=dnx_2.get(ms, {}), dnp=dnp_c.get(ms, {}),
            )
        mdata_by_p[pname], mids_by_p[pname], scaf_by_p[pname] = mdata, mids, np.asarray(scafs)

    # Experiment definitions: name -> (family, c3a_delta, components_for_synergy, desc)
    EXPS: dict[str, tuple[str, float, list[str], str]] = {
        "BASE_0531":                  ("base",   0.0,       [], "Exact sanpier 0.531 (e160 6P KEEP1 + C2a cap15)"),
        # Singles
        "A1_LinRank_Blind":           ("single", 0.0,       [], "LinearRank_PinR1 ONLY on ICE-blind (lib<0.825)"),
        "B1_W10_D2_Only":             ("single", c3a_d2,    [], "Wave-10 upstream PubChem Prod+0.50D2 (NO DNX)"),
        "B2_W10_D2_DNX":              ("single", c3a_d2dnx, [], "Wave-10 upstream PubChem Prod+0.50D2 + DNX(0.35,kRel)"),
        "C1_C2a_Cap25_m030":          ("single", 0.0,       [], "C2a ICE-blind cap25, min_z>=0.30"),
        "C2_C2a_Cap30_m020":          ("single", 0.0,       [], "C2a ICE-blind cap30, min_z>=0.20"),
        "C3_C2a_Cap30_m000":          ("single", 0.0,       [], "C2a ICE-blind cap30, min_z>=0.00"),
        "C4_C2a_Cap40_m015":          ("single", 0.0,       [], "C2a ICE-blind cap40, min_z>=0.15"),
        "C5_C2a_NoCap_m025":          ("single", 0.0,       [], "C2a ICE-blind NO CAP, min_z>=0.25"),
        "C6_C2a_NoCap_m035":          ("single", 0.0,       [], "C2a ICE-blind NO CAP, min_z>=0.35"),
        "D1_S20_KEEP1_All":           ("single", 0.0,       [], "2xS20-Fwd384 KEEP1 R2-25 only (all lists)"),
        "D2_S20_UnanR1_All":          ("single", 0.0,       [], "2xS20-Fwd384 KEEP1 + UnanR1 (all lib<0.825)"),
        "D3_S20_UnanR1_ICEBlind":     ("embed",  0.0,       [], "EMBED: 2xS20-Fwd384 R1 ONLY on ICE-blind (lib<0.825)"),
        "D4_C2a_5of5_S20_Cap30":      ("embed",  0.0,       [], "EMBED: C2a 5/5 unanimous (4P+S20), cap30"),
        "D5_C2a_5of5_S20_NoCap_m020": ("embed",  0.0,       [], "EMBED: C2a 5/5 unanimous (4P+S20), NoCap min_z>=0.20"),
        "D6_S20_UnanR1_Guard4of4":    ("embed",  0.0,       [], "EMBED: 2xS20 UnanR1 GATED by 4/4 (V10+V9+CP+V11) > leader"),
        "D7_S20_UnanR1_Guard3of4":    ("embed",  0.0,       [], "EMBED: 2xS20 UnanR1 GATED by >=3/4 (V10+V9+CP+V11) > leader"),
        "D8_e160_7P_S20_plus_C2a5":   ("embed",  0.0,       [], "EMBED: S20 inside e160 7P/5P (w=0.18) + C2a 5/5 cap30"),
        "D9_S20_Blind_Guard4of4":     ("embed",  0.0,       [], "EMBED: 2xS20 UnanR1 ICE-blind ONLY + GATED by 4/4 4P"),
        # Multi-Lever Combos (explicitly tracking additivity/synergy!)
        "M1_B1_plus_C2":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "C2_C2a_Cap30_m020"], "Combo: W10_D2 + C2a(cap30,m>=0.20)"),
        "M2_B1_plus_C5":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "C5_C2a_NoCap_m025"], "Combo: W10_D2 + C2a(NoCap,m>=0.25)"),
        "M3_B1_plus_D4":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D4_C2a_5of5_S20_Cap30"], "Combo: W10_D2 + C2a_5of5_S20(cap30)"),
        "M4_B1_plus_D6":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D6_S20_UnanR1_Guard4of4"], "Combo: W10_D2 + S20_UnanR1_Guard4of4"),
        "M5_B1_plus_D9":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D9_S20_Blind_Guard4of4"], "Combo: W10_D2 + S20_Blind_Guard4of4"),
        "M6_C2_plus_D6":              ("combo",  0.0,       ["C2_C2a_Cap30_m020", "D6_S20_UnanR1_Guard4of4"], "Combo: C2a(cap30,m>=0.20) + S20_Guard4of4"),
        "M7_B1_C2_D6_A1":             ("combo",  c3a_d2,    ["B1_W10_D2_Only", "C2_C2a_Cap30_m020", "D6_S20_UnanR1_Guard4of4", "A1_LinRank_Blind"], "Full-Safe 4-Lever: D2 + C2a(30,.2) + S20_G4 + LinBlind"),
        "M8_B1_D4_A1":                ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D4_C2a_5of5_S20_Cap30", "A1_LinRank_Blind"], "Clean 3-Lever: D2 + C2a_5of5_S20(30) + LinBlind"),
        "M9_B1_D8_A1":                ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D8_e160_7P_S20_plus_C2a5", "A1_LinRank_Blind"], "Embedded 3-Lever: D2 + e160_7P_S20 + C2a5 + LinBlind"),
        "M10_B1_D2_A1":               ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D2_S20_UnanR1_All", "A1_LinRank_Blind"], "Max-Power 3-Lever: D2 + S20_UnanR1_All + LinBlind"),
    }

    rr_map: dict[str, dict[str, np.ndarray]] = {p[0]: {} for p in panel_specs}
    meta_map: dict[str, dict[str, dict[str, Any]]] = {p[0]: {} for p in panel_specs}

    for pname, _, _ in panel_specs:
        md = mdata_by_p[pname]
        mids = mids_by_p[pname]

        e_std = run_e160(md, mids, lin_blind=False)
        e_lin = run_e160(md, mids, lin_blind=True)
        e_7p = run_e160(md, mids, lin_blind=False, embed_s20=True)
        e_7p_lin = run_e160(md, mids, lin_blind=True, embed_s20=True)

        o_base, _, _ = run_c2a_general(e_std, md, cap_frac=15.0 / 400.0)
        o_a1, _, _ = run_c2a_general(e_lin, md, cap_frac=15.0 / 400.0)

        o_c1, _, _ = run_c2a_general(e_std, md, cap_frac=25.0 / 400.0, min_z=0.30)
        o_c2, _, _ = run_c2a_general(e_std, md, cap_frac=30.0 / 400.0, min_z=0.20)
        o_c3, _, _ = run_c2a_general(e_std, md, cap_frac=30.0 / 400.0, min_z=0.00)
        o_c4, _, _ = run_c2a_general(e_std, md, cap_frac=40.0 / 400.0, min_z=0.15)
        o_c5, _, _ = run_c2a_general(e_std, md, cap_frac=None, min_z=0.25)
        o_c6, _, _ = run_c2a_general(e_std, md, cap_frac=None, min_z=0.35)

        o_d1 = run_s20_stage(o_base, md, do_keep1_r225=True, allow_r1=False)
        o_d2 = run_s20_stage(o_base, md, do_keep1_r225=True, allow_r1=True, r1_ice_blind_only=False, min_4p_agree_for_r1=0)
        o_d3 = run_s20_stage(o_base, md, do_keep1_r225=False, allow_r1=True, r1_ice_blind_only=True, min_4p_agree_for_r1=0)
        o_d4, _, _ = run_c2a_general(e_std, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="s20_avg")
        o_d5, _, _ = run_c2a_general(e_std, md, cap_frac=None, min_z=0.20, extra_key="s20_avg")
        o_d6 = run_s20_stage(o_base, md, do_keep1_r225=False, allow_r1=True, r1_ice_blind_only=False, min_4p_agree_for_r1=4)
        o_d7 = run_s20_stage(o_base, md, do_keep1_r225=False, allow_r1=True, r1_ice_blind_only=False, min_4p_agree_for_r1=3)
        o_d8, _, _ = run_c2a_general(e_7p, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="s20_avg")
        o_d9 = run_s20_stage(o_base, md, do_keep1_r225=False, allow_r1=True, r1_ice_blind_only=True, min_4p_agree_for_r1=4)

        # Combos
        o_m6 = run_s20_stage(o_c2, md, do_keep1_r225=False, allow_r1=True, r1_ice_blind_only=False, min_4p_agree_for_r1=4)
        o_m7_c2, _, _ = run_c2a_general(e_lin, md, cap_frac=30.0 / 400.0, min_z=0.20)
        o_m7 = run_s20_stage(o_m7_c2, md, do_keep1_r225=False, allow_r1=True, r1_ice_blind_only=False, min_4p_agree_for_r1=4)
        o_m8, _, _ = run_c2a_general(e_lin, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="s20_avg")
        o_m9, _, _ = run_c2a_general(e_7p_lin, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="s20_avg")
        o_m10 = run_s20_stage(o_a1, md, do_keep1_r225=True, allow_r1=True, r1_ice_blind_only=False, min_4p_agree_for_r1=0)

        p_orders = {
            "BASE_0531": o_base,
            "A1_LinRank_Blind": o_a1,
            "B1_W10_D2_Only": o_base,
            "B2_W10_D2_DNX": o_base,
            "C1_C2a_Cap25_m030": o_c1,
            "C2_C2a_Cap30_m020": o_c2,
            "C3_C2a_Cap30_m000": o_c3,
            "C4_C2a_Cap40_m015": o_c4,
            "C5_C2a_NoCap_m025": o_c5,
            "C6_C2a_NoCap_m035": o_c6,
            "D1_S20_KEEP1_All": o_d1,
            "D2_S20_UnanR1_All": o_d2,
            "D3_S20_UnanR1_ICEBlind": o_d3,
            "D4_C2a_5of5_S20_Cap30": o_d4,
            "D5_C2a_5of5_S20_NoCap_m020": o_d5,
            "D6_S20_UnanR1_Guard4of4": o_d6,
            "D7_S20_UnanR1_Guard3of4": o_d7,
            "D8_e160_7P_S20_plus_C2a5": o_d8,
            "D9_S20_Blind_Guard4of4": o_d9,
            "M1_B1_plus_C2": o_c2,
            "M2_B1_plus_C5": o_c5,
            "M3_B1_plus_D4": o_d4,
            "M4_B1_plus_D6": o_d6,
            "M5_B1_plus_D9": o_d9,
            "M6_C2_plus_D6": o_m6,
            "M7_B1_C2_D6_A1": o_m7,
            "M8_B1_D4_A1": o_m8,
            "M9_B1_D8_A1": o_m9,
            "M10_B1_D2_A1": o_m10,
        }
        for k, om in p_orders.items():
            rr_v, m_d = eval_vec(om, md, mids)
            rr_map[pname][k] = rr_v
            meta_map[pname][k] = m_d

    # Evaluate every experiment against BASE_0531 with 10,000x scaffold bootstrap + polarity + VETO + synergy!
    ref = "BASE_0531"
    cb_ref_hl = meta_map["cb"][ref]["mrr_hilib"]
    tof_pol_arr = np.asarray([pol_tof2k[m] for m in mids_by_p["tof2k"]])

    summary: dict[str, dict[str, Any]] = {}
    for k, (fam, c3a_d, comps, desc) in EXPS.items():
        d_cb = float(rr_map["cb"][k].mean() - rr_map["cb"][ref].mean())
        d_tof = float(rr_map["tof2k"][k].mean() - rr_map["tof2k"][ref].mean())
        d_np = float(rr_map["np1500"][k].mean() - rr_map["np1500"][ref].mean())
        d_hd = float(rr_map["hard"][k].mean() - rr_map["hard"][ref].mean())

        cb_m = meta_map["cb"][k]
        d_hl = float(cb_m["mrr_hilib"] - cb_ref_hl) if (cb_m["mrr_hilib"] is not None and cb_ref_hl is not None) else 0.0
        vetoes = []
        if cb_m["r1_flips_hilib"] > 0 or d_hl < -0.0010:
            vetoes.append(f"HILIB(flips={cb_m['r1_flips_hilib']},d={d_hl:+.5f})")
        if cb_m["r1_harm_icecov"] > 0:
            vetoes.append(f"ICECV_R1_HARM({cb_m['r1_harm_icecov']})")
        if d_cb < -0.0015:
            vetoes.append(f"CB_DROP({d_cb:+.5f})")

        prof = {
            pn: round(w_cb * d_cb + w_bl * 0.5 * (d_tof + d_np) + w_c3 * c3a_d, 5)
            for pn, (w_cb, w_bl, w_c3) in PROFILES.items()
        }

        boot = {}
        if k != ref:
            for bp in ("cb", "tof2k", "np1500"):
                pb = paired_boot(rr_map[bp][k], rr_map[bp][ref])
                sb = structure_clustered_boot(rr_map[bp][k], rr_map[bp][ref], scaf_by_p[bp])["equal_struct"]
                boot[bp] = dict(
                    mol_d=round(pb["delta"], 5), w=pb["w"], l=pb["l"],
                    scaf_d=round(sb["delta"], 5), scaf_ci=[round(sb["ci95"][0], 5), round(sb["ci95"][1], 5)],
                )
        # tof2k polarity breakdown (neg_only / dual / pos_only)
        tof_diff = rr_map["tof2k"][k] - rr_map["tof2k"][ref]
        pol_d = {}
        for pl in ("neg_only", "dual", "pos_only"):
            m_pl = (tof_pol_arr == pl)
            pol_d[pl] = dict(
                d=round(float(tof_diff[m_pl].mean()), 5),
                w=int((tof_diff[m_pl] > 1e-9).sum()),
                l=int((tof_diff[m_pl] < -1e-9).sum()),
            )

        summary[k] = dict(
            family=fam, desc=desc, comps=comps, c3a_d=round(c3a_d, 5),
            d_cb=round(d_cb, 5), d_tof=round(d_tof, 5), d_np=round(d_np, 5), d_hd=round(d_hd, 5),
            profiles=prof, vetoes=vetoes, veto_pass=(len(vetoes) == 0),
            boot=boot, tof_pol=pol_d,
            r1_flip_cb=cb_m["r1_flip_pct"], r1_flip_tof=meta_map["tof2k"][k]["r1_flip_pct"], r1_flip_np=meta_map["np1500"][k]["r1_flip_pct"],
        )

    # Compute exact synergy = Combo - sum(Singles) on P1_Central & tof2k & np1500!
    for k, r in summary.items():
        if r["comps"]:
            exp_p1 = sum(summary[c]["profiles"]["P1_Central"] for c in r["comps"])
            exp_tof = sum(summary[c]["d_tof"] for c in r["comps"])
            exp_np = sum(summary[c]["d_np"] for c in r["comps"])
            r["synergy"] = dict(
                p1_sum=round(exp_p1, 5), p1_int=round(r["profiles"]["P1_Central"] - exp_p1, 5),
                tof_int=round(r["d_tof"] - exp_tof, 5), np_int=round(r["d_np"] - exp_np, 5),
            )

    # BONUS FAMILY E: Orthogonal DreamsFP-D2 & DreamsNX embedded into e160 & C2a on `cb + np1500 + hard`!
    bonus_e = {}
    for pname in ("cb", "np1500", "hard"):
        md = mdata_by_p[pname]
        mids = mids_by_p[pname]
        e_std = run_e160(md, mids)
        o_base, _, _ = run_c2a_general(e_std, md, cap_frac=15.0 / 400.0)
        rr_b, _ = eval_vec(o_base, md, mids)
        bonus_e[pname] = {}
        e_configs = [
            ("E1_e160_plus_D2_w10",       run_c2a_general(run_e160(md, mids, embed_d2_w=0.10), md, cap_frac=15.0 / 400.0)[0]),
            ("E2_e160_plus_DNX_w10",      run_c2a_general(run_e160(md, mids, embed_dnx_w=0.10), md, cap_frac=15.0 / 400.0)[0]),
            ("E3_C2a_5of5_D2_Cap30",      run_c2a_general(e_std, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="d2_ll")[0]),
            ("E4_C2a_5of5_DNX_Cap30",     run_c2a_general(e_std, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="dnx")[0]),
        ]
        if pname in ("cb", "hard"):
            e_configs.append(("E5_C2a_5of5_DreamsNP_Cap30", run_c2a_general(e_std, md, cap_frac=30.0 / 400.0, min_z=0.0, extra_key="dnp")[0]))
        for ek, om in e_configs:
            rr_e, m_e = eval_vec(om, md, mids)
            pb = paired_boot(rr_e, rr_b)
            sb = structure_clustered_boot(rr_e, rr_b, scaf_by_p[pname])["equal_struct"]
            bonus_e[pname][ek] = dict(
                mol_d=round(pb["delta"], 5), w=pb["w"], l=pb["l"],
                scaf_d=round(sb["delta"], 5), scaf_ci=[round(sb["ci95"][0], 5), round(sb["ci95"][1], 5)],
                r1_harm_icecov=m_e["r1_harm_icecov"],
            )

    # Render report
    lines = []
    lines.append(f"SANPIER 0.531 SINGLE & EMBEDDED LEVER EXPERIMENT MATRIX (elapsed {time.time()-t0:.1f}s | CV4.2 SHA PASS)")
    lines.append("Measured vs BASE_0531 on Calibrated Multi-Stratum + Veto Ruler v2 (10,000x Murcko-scaffold bootstrap).")
    lines.append("")
    hdr = (
        f"{'Experiment':26s} | {'Fam':6s} | {'P1_Cent':8s} | {'P2_Hard':8s} | {'P3_Lib':8s} | "
        f"{'d_cb(W/L)':14s} | {'d_tof2k(W/L)':16s} | {'d_np1500(W/L)':15s} | {'dC3a':7s} | {'VETO'}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for k, r in summary.items():
        if k == ref:
            lines.append(
                f"{k:26s} | {'base':6s} | +0.00000 | +0.00000 | +0.00000 | "
                f"{meta_map['cb'][ref]['mrr']:.5f}(ref)  | {meta_map['tof2k'][ref]['mrr']:.5f}(ref)    | "
                f"{meta_map['np1500'][ref]['mrr']:.5f}(ref)   | +0.0000 | PASS"
            )
            continue
        bc, bt, bn = r["boot"]["cb"], r["boot"]["tof2k"], r["boot"]["np1500"]
        v_s = "PASS" if r["veto_pass"] else "VETO:" + ",".join(r["vetoes"])
        lines.append(
            f"{k:26s} | {r['family']:6s} | {r['profiles']['P1_Central']:+.5f} | {r['profiles']['P2_HardPrivate']:+.5f} | {r['profiles']['P3_LibHeavy']:+.5f} | "
            f"{bc['mol_d']:+.5f}({bc['w']:d}/{bc['l']:d}) | {bt['mol_d']:+.5f}({bt['w']:3d}/{bt['l']:2d}) | "
            f"{bn['mol_d']:+.5f}({bn['w']:2d}/{bn['l']:2d}) | {r['c3a_d']:+.4f} | {v_s}"
        )

    lines.append("\n=== DETAILED SCAFFOLD-CLUSTERED CI, POLARITY BREAKDOWN (tof2k), & SYNERGY AUDIT ===")
    for k, r in summary.items():
        if k == ref:
            continue
        bt, bn = r["boot"]["tof2k"], r["boot"]["np1500"]
        pneg, pdua, ppos = r["tof_pol"]["neg_only"], r["tof_pol"]["dual"], r["tof_pol"]["pos_only"]
        syn_s = ""
        if "synergy" in r:
            sy = r["synergy"]
            syn_s = f" | SYNERGY: P1_int={sy['p1_int']:+.5f} (tof_int={sy['tof_int']:+.5f}, np_int={sy['np_int']:+.5f})"
        # Check strict universal-panel non-harm (cb >= 0, tof2k scaf CI_lo > 0 or 0, np1500 W >= L)
        np_wl_ok = (bn["w"] >= bn["l"])
        lines.append(
            f"  {k:26s}: tof_scaf={bt['scaf_d']:+.5f} {bt['scaf_ci']} [neg:{pneg['d']:+.4f}({pneg['w']}W/{pneg['l']}L) dual:{pdua['d']:+.4f}({pdua['w']}W/{pdua['l']}L) pos:{ppos['d']:+.4f}({ppos['w']}W/{ppos['l']}L)] "
            f"| np_scaf={bn['scaf_d']:+.5f} {bn['scaf_ci']} (W>=L:{np_wl_ok}){syn_s}"
        )

    lines.append("\n=== BONUS FAMILY E: ORTHOGONAL D2 / DNX / DreamsNP EMBEDDED DOWNSTREAM (cb + np1500 + hard) ===")
    for ek in ("E1_e160_plus_D2_w10", "E2_e160_plus_DNX_w10", "E3_C2a_5of5_D2_Cap30", "E4_C2a_5of5_DNX_Cap30", "E5_C2a_5of5_DreamsNP_Cap30"):
        parts = []
        for pname in ("cb", "np1500", "hard"):
            if ek in bonus_e[pname]:
                b = bonus_e[pname][ek]
                parts.append(f"{pname}={b['mol_d']:+.5f}({b['w']}W/{b['l']}L,scaf={b['scaf_d']:+.5f}{b['scaf_ci']})")
        lines.append(f"  {ek:28s}: " + " | ".join(parts))

    rep = "\n".join(lines) + "\n"
    (OUT_DIR / "lever_matrix_report.txt").write_text(rep, encoding="utf-8")
    (OUT_DIR / "lever_matrix_report.json").write_text(json.dumps({"summary": summary, "bonus_e": bonus_e}, indent=2), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
