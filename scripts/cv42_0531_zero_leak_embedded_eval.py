#!/usr/bin/env python3
"""100.0% ZERO-LEAKAGE Single & Embedded (嵌合) Lever Evaluation on `sanpier 0.531`.

Strictly separates models by exact train/eval disjointness (ZERO contaminated numbers!):
  - WORLD 1 (`cb=120`, `tof2k=2000`, `np1500=1500`, `hard=500` -> Calibrated Ruler v2):
      * 100.0% ZERO-LEAKAGE for `2xS20-XPhys-Fwd384` (`0` train scored!), `S22-XPhys-NP384-s1` (`0` train!),
        and `3xXPhys` (`2xS20 + S22`).
      * NEVER evaluates `DreamsFP-D2` or `DreamsNX` downstream here (97-99% in D2/DNX train fold!).
      * `B1 (W10 D2)` / `B2 (W10 D2+DNX)` C3a deltas come strictly from zero-leakage `np250/C3a` (`0/250` in D2/DNX train!).
  - WORLD 2 (`np246` = 246 REAL Enveda plant timsTOF NPs in `cv42_ruler/np246_top100_enriched_fp32.parquet`):
      * 100.0% ZERO-LEAKAGE SIMULTANEOUSLY for `DreamsFP-D2` (`0/246` train), `DreamsNX 2-seed` (`0/246` train),
        AND `S22-XPhys-NP384-s1` (`0/246` train)!
      * Tests true zero-leakage `E1..E5` (downstream `D2`/`DNX` in `e160` & `C2a 5/5`), Double-Duty `D2`
        (`F7a_D2 + E1 + E3`), `S22-Fwd384-NP`, Dual-Core `D2 + S22` (`6/6`), AND mandatory shuffled-score controls!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` (hard-asserts manifest SHA-256 unchanged).
Outputs written to `experiments/cv42_0531_lever_matrix/zero_leak_embedded_report.{txt,json}`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_0531_lever_experiments import run_c2a_general, run_e160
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
from scripts.cv42_eval_ruler import (
    CV42_DIR,
    CV42_SCORES,
    _build_arm_25_df,
    _col_dict,
    live_gl_fuse,
    paired_boot,
    structure_clustered_boot,
)

OUT_DIR = ROOT / "experiments/cv42_0531_lever_matrix"
OUT_DIR.mkdir(parents=True, exist_ok=True)
S22_CV4_DIR = ROOT / "experiments/cv4_enp231_s22/scores"


def run_e160_ext(
    mdata: dict[str, dict[str, Any]],
    mids: list[str],
    *,
    lin_blind: bool = False,
    extras: list[tuple[str, float]] | None = None,
) -> dict[str, list[int]]:
    """Exact e160 Step 6 KEEP1=True fusion with arbitrary extra score dicts (preserving sum(lams)=1.0)."""
    extras = extras or []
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

        add_dl, add_ll = [], []
        for ek, ew in extras:
            ed = md.get(ek)
            if ew > 0.0 and ed:
                add_dl.append(ed)
                add_ll.append(ew)
        if add_ll:
            tot_ex = sum(add_ll)
            scale = max(0.0, 1.0 - tot_ex)
            ll = [x * scale for x in ll] + add_ll
            dl = dl + add_dl

        rest = smis[1:]
        m_len = len(rest)
        if lin_blind and md["lib_max"] < 0.825 and not (hi or hg):
            b = [float(m_len - i) for i in range(m_len)]
        else:
            b = [1.0 / (i + 2) for i in range(m_len)]
        o_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], dl, ll, top_n=m_len, min_covered=2)
        ords[ms] = [0] + [1 + i for i in o_r]
    return ords


def run_c2a_multi(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    cap_frac: float | None = 15.0 / 400.0,
    min_z: float = 0.0,
    lib_guard: float = 0.825,
    extra_keys: list[str] | None = None,
) -> tuple[dict[str, list[int]], int, int]:
    """ICE-blind unanimous neural Rank-1 swap with 0, 1, or 2+ extra voters (4/4, 5/5, 6/6!)."""
    extra_keys = extra_keys or []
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
        ok = True
        for ek in extra_keys:
            ex = md.get(ek) or {}
            if ex:
                voters.append(ex)
            else:
                ok = False
                break
        if not ok or not all(voters):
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


def run_xphys_stage(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    model_keys: list[str],
    keep1_lams: list[float] | None = None,
    do_keep1_r225: bool = False,
    allow_r1: bool = True,
    r1_ice_blind_only: bool = False,
    min_4p_agree_for_r1: int = 0,
    extra_guard_keys: list[str] | None = None,
    z_thr: float = 1.5,
    raw_gap: float = 0.06,
    min_raw: float = 0.40,
    top_k_r1: int = 10,
) -> dict[str, list[int]]:
    """Generalized XPhys post-stage supporting 1-model (`S22`), 2-model (`2xS20`), or 3-model (`2xS20+S22`) unanimous R1!"""
    extra_guard_keys = extra_guard_keys or []
    out = {}
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        mds = [md.get(mk, {}) for mk in model_keys]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        if len(L) <= 2 or not all(mds):
            out[mid] = ord_idx
            continue
        if do_keep1_r225 and keep1_lams:
            rest = L[1:]
            o_r = live_gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(len(rest))], F[1:], mds, keep1_lams, top_n=len(rest), min_covered=2)
            cur = [ord_idx[0]] + [ord_idx[1 + i] for i in o_r] + ord_idx[25:]
        else:
            cur = list(ord_idx)

        can_r1 = allow_r1 and (md["lib_max"] < 0.825) and (not r1_ice_blind_only or not (md["has_ice"] or md["has_gl"]))
        if can_r1:
            L2 = [md["smis"][i] for i in cur[:25]]
            F2 = [md["fms"][i] for i in cur[:25]]
            lead, fl = L2[0], F2[0]
            Zs = [z_c2(L2, d) for d in mds]
            r0s = [d.get(lead) for d in mds]
            if all(r0 is not None and math.isfinite(r0) for r0 in r0s):
                N4 = md["n4"]
                rl4 = [d.get(lead) for d in N4]
                egs = [md.get(ek, {}) for ek in extra_guard_keys]
                rl_eg = [d.get(lead) for d in egs]
                best = None
                for pos in range(1, min(top_k_r1, len(L2))):
                    if F2[pos] != fl:
                        continue
                    c = L2[pos]
                    rcs = [d.get(c) for d in mds]
                    if any(rc is None or not math.isfinite(rc) for rc in rcs):
                        continue
                    # Every model in model_keys must pass min_raw, raw_gap, and z_thr!
                    if not all(
                        rc >= min_raw and (rc - r0) >= raw_gap and (zm[c] - zm[lead]) >= z_thr
                        for rc, r0, zm in zip(rcs, r0s, Zs)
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
                    if egs:
                        ok_eg = True
                        for deg, v0 in zip(egs, rl_eg):
                            vc = deg.get(c)
                            if vc is None or v0 is None or not (math.isfinite(vc) and math.isfinite(v0) and vc > v0):
                                ok_eg = False
                                break
                        if not ok_eg:
                            continue
                    sc = min(zm[c] - zm[lead] for zm in Zs)
                    if best is None or sc > best[0]:
                        best = (sc, pos)
                if best is not None:
                    p = best[1]
                    cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
        out[mid] = cur
    return out


def eval_world1_cv3_zero_leak(c3a_d2: float, c3a_d2dnx: float) -> tuple[dict, list[str]]:
    """WORLD 1: 100.0% ZERO-LEAKAGE XPhys (2xS20, S22-NP, 3xXPhys) + Upstream Wave-10 on Calibrated Ruler v2."""
    panels_raw = cv3.load_base_panels()
    panel_specs = [
        ("cb", True, JN_SCORES, S22_CV4_DIR / "cb_s22_fwd_np.parquet"),
        ("tof2k", False, TOF_JN_SCORES, OUT_DIR / "s22_fwd_np_tof2k.parquet"),
        ("np1500", False, JN_SCORES, OUT_DIR / "s22_fwd_np_np1500.parquet"),
        ("hard", False, JN_SCORES, S22_CV4_DIR / "hard_s22_fwd_np.parquet"),
    ]

    mdata_by_p, mids_by_p, scaf_by_p = {}, {}, {}
    pol_tof2k = {}
    for pname, has_icegl, sdir, s22_path in panel_specs:
        df = panels_raw[pname]
        if pname == "tof2k":
            pol_tof2k = df.groupby("molecule_id")["polarity_stratum"].first().astype(str).to_dict()
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s22_np = load_score_dict(s22_path, ("s22_fwd_np", "xphys_fwd", "score"))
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
            d_s2, d_s3, d_22 = s20_s2.get(ms, {}), s20_s3.get(ms, {}), s22_np.get(ms, {})
            d_s20avg = {s: 0.5 * (d_s2[s] + d_s3[s]) for s in smis if s in d_s2 and s in d_s3}
            d_x3avg = {s: (d_s2[s] + d_s3[s] + d_22[s]) / 3.0 for s in smis if s in d_s2 and s in d_s3 and s in d_22}
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=d_s2, s20_s3=d_s3, s20_avg=d_s20avg,
                s22_np=d_22, x3_avg=d_x3avg,
            )
        mdata_by_p[pname], mids_by_p[pname], scaf_by_p[pname] = mdata, mids, np.asarray(scafs)

    EXPS: dict[str, tuple[str, float, list[str], str]] = {
        "BASE_0531":                 ("base",   0.0,       [], "Exact sanpier 0.531 (e160 6P KEEP1 + C2a cap15)"),
        # Benchmarks from before
        "B1_W10_D2_Only":            ("upstr",  c3a_d2,    [], "Wave-10 upstream PubChem Prod+0.50D2 (0% leak on C3a)"),
        "D6_S20_Guard4of4":          ("s20",    0.0,       [], "2xS20 UnanR1 gated by 4/4 (V10+V9+CP+V11)"),
        "D7_S20_Guard3of4":          ("s20",    0.0,       [], "2xS20 UnanR1 gated by >=3/4 (V10+V9+CP+V11)"),
        "D9_S20_Blind_Guard4of4":    ("s20",    0.0,       [], "2xS20 UnanR1 ICE-blind ONLY gated by 4/4"),
        # S22-Fwd384-NP (100% zero-leakage NP-domain physics!)
        "S22_KEEP1_R225":            ("s22",    0.0,       [], "S22-Fwd384-NP KEEP1 R2-25 post-stage only"),
        "S22_UnanR1_All":            ("s22",    0.0,       [], "S22-Fwd384-NP R1 all lib<0.825 (no 4P guard)"),
        "S22_Guard4of4":             ("s22",    0.0,       [], "S22-Fwd384-NP R1 gated by 4/4 4P"),
        "S22_Guard3of4":             ("s22",    0.0,       [], "S22-Fwd384-NP R1 gated by >=3/4 4P"),
        "S22_Blind_Guard4of4":       ("s22",    0.0,       [], "S22-Fwd384-NP R1 ICE-blind ONLY gated by 4/4 4P"),
        "S22_C2a_5of5_Cap30":        ("s22",    0.0,       [], "EMBED: C2a 5/5 (4P + S22-NP), cap30"),
        "S22_e160_7P_w15":           ("s22",    0.0,       [], "EMBED: S22-NP inside e160 (w=0.15) + std C2a cap15"),
        "S22_e160_plus_Guard4of4":   ("s22",    0.0,       [], "EMBED: S22-NP in e160 (w=0.15) + S22 R1 Guard4of4"),
        # 3xXPhys = 2xS20 + S22-NP (2 timsTOF + 1 NP-diverse!)
        "X3_UnanR1_All":             ("3xphys", 0.0,       [], "3xXPhys (S20s2+S20s3+S22) UnanR1 all lib<0.825 (no 4P guard)"),
        "X3_UnanR1_Guard4of4":       ("3xphys", 0.0,       [], "3xXPhys (S20s2+S20s3+S22) UnanR1 + 4/4 4P (7/7 unanimous!)"),
        "X3_UnanR1_Guard3of4":       ("3xphys", 0.0,       [], "3xXPhys (S20s2+S20s3+S22) UnanR1 + >=3/4 4P"),
        "X3_Avg_e160_w18_plus_G4":   ("3xphys", 0.0,       [], "EMBED: X3_avg in e160 (w=0.18) + 2xS20 R1 Guard4of4"),
        "X3_Avg_C2a_5of5_Cap30":     ("3xphys", 0.0,       [], "EMBED: C2a 5/5 (4P + X3_avg), cap30"),
        "X3_S20G4_plus_S22_e160":    ("3xphys", 0.0,       [], "EMBED: S22 in e160 (w=0.15) + 2xS20 R1 Guard4of4"),
        "X3_S20G3_plus_S22_e160":    ("3xphys", 0.0,       [], "EMBED: S22 in e160 (w=0.15) + 2xS20 R1 Guard3of4"),
        "X3_S20_G4_plus_S22_Guard":  ("3xphys", 0.0,       [], "EMBED: 2xS20 UnanR1 gated by 4/4 4P AND S22 > leader (5/5)"),
        # Top Factorial Combos with Upstream B1 (W10 D2)
        "C_B1_plus_D6":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D6_S20_Guard4of4"], "a+b: W10_D2 + 2xS20 Guard4of4"),
        "C_B1_plus_D7":              ("combo",  c3a_d2,    ["B1_W10_D2_Only", "D7_S20_Guard3of4"], "a+b: W10_D2 + 2xS20 Guard3of4"),
        "C_B1_plus_S22G4":           ("combo",  c3a_d2,    ["B1_W10_D2_Only", "S22_Guard4of4"], "a+b: W10_D2 + S22-NP Guard4of4"),
        "C_B1_plus_X3G4":            ("combo",  c3a_d2,    ["B1_W10_D2_Only", "X3_UnanR1_Guard4of4"], "a+b: W10_D2 + 3xXPhys Guard4of4 (7/7)"),
        "C_B1_plus_X3G3":            ("combo",  c3a_d2,    ["B1_W10_D2_Only", "X3_UnanR1_Guard3of4"], "a+b: W10_D2 + 3xXPhys Guard3of4"),
        "C_B1_plus_X3e160_S20G4":    ("combo",  c3a_d2,    ["B1_W10_D2_Only", "X3_S20G4_plus_S22_e160"], "a+b: W10_D2 + S22_e160 + 2xS20_G4"),
        "C_B1_plus_S20G4_S22G":      ("combo",  c3a_d2,    ["B1_W10_D2_Only", "X3_S20_G4_plus_S22_Guard"], "a+b: W10_D2 + 2xS20_G4_and_S22>lead"),
    }

    rr_map = {p[0]: {} for p in panel_specs}
    meta_map = {p[0]: {} for p in panel_specs}

    for pname, _, _, _ in panel_specs:
        md = mdata_by_p[pname]
        mids = mids_by_p[pname]

        e_std = run_e160_ext(md, mids)
        e_s22 = run_e160_ext(md, mids, extras=[("s22_np", 0.15)])
        e_x3 = run_e160_ext(md, mids, extras=[("x3_avg", 0.18)])

        o_base, _, _ = run_c2a_multi(e_std, md, cap_frac=15.0 / 400.0)
        o_s22_e160, _, _ = run_c2a_multi(e_s22, md, cap_frac=15.0 / 400.0)
        o_x3_e160, _, _ = run_c2a_multi(e_x3, md, cap_frac=15.0 / 400.0)

        o_d6 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_d7 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=3)
        o_d9 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, r1_ice_blind_only=True, min_4p_agree_for_r1=4)

        o_s22_k1 = run_xphys_stage(o_base, md, model_keys=["s22_np"], keep1_lams=[0.45], do_keep1_r225=True, allow_r1=False)
        o_s22_all = run_xphys_stage(o_base, md, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=0)
        o_s22_g4 = run_xphys_stage(o_base, md, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=4)
        o_s22_g3 = run_xphys_stage(o_base, md, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=3)
        o_s22_bg4 = run_xphys_stage(o_base, md, model_keys=["s22_np"], allow_r1=True, r1_ice_blind_only=True, min_4p_agree_for_r1=4)
        o_s22_c2a5, _, _ = run_c2a_multi(e_std, md, cap_frac=30.0 / 400.0, extra_keys=["s22_np"])
        o_s22_eg4 = run_xphys_stage(o_s22_e160, md, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=4)

        o_x3_all = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3", "s22_np"], allow_r1=True, min_4p_agree_for_r1=0)
        o_x3_g4 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3", "s22_np"], allow_r1=True, min_4p_agree_for_r1=4)
        o_x3_g3 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3", "s22_np"], allow_r1=True, min_4p_agree_for_r1=3)
        o_x3_eg4 = run_xphys_stage(o_x3_e160, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_x3_c2a5, _, _ = run_c2a_multi(e_std, md, cap_frac=30.0 / 400.0, extra_keys=["x3_avg"])
        o_x3_s20g4_s22e = run_xphys_stage(o_s22_e160, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_x3_s20g3_s22e = run_xphys_stage(o_s22_e160, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=3)
        o_x3_s20g4_s22g = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4, extra_guard_keys=["s22_np"])

        p_orders = {
            "BASE_0531": o_base,
            "B1_W10_D2_Only": o_base,
            "D6_S20_Guard4of4": o_d6,
            "D7_S20_Guard3of4": o_d7,
            "D9_S20_Blind_Guard4of4": o_d9,
            "S22_KEEP1_R225": o_s22_k1,
            "S22_UnanR1_All": o_s22_all,
            "S22_Guard4of4": o_s22_g4,
            "S22_Guard3of4": o_s22_g3,
            "S22_Blind_Guard4of4": o_s22_bg4,
            "S22_C2a_5of5_Cap30": o_s22_c2a5,
            "S22_e160_7P_w15": o_s22_e160,
            "S22_e160_plus_Guard4of4": o_s22_eg4,
            "X3_UnanR1_All": o_x3_all,
            "X3_UnanR1_Guard4of4": o_x3_g4,
            "X3_UnanR1_Guard3of4": o_x3_g3,
            "X3_Avg_e160_w18_plus_G4": o_x3_eg4,
            "X3_Avg_C2a_5of5_Cap30": o_x3_c2a5,
            "X3_S20G4_plus_S22_e160": o_x3_s20g4_s22e,
            "X3_S20G3_plus_S22_e160": o_x3_s20g3_s22e,
            "X3_S20_G4_plus_S22_Guard": o_x3_s20g4_s22g,
            "C_B1_plus_D6": o_d6,
            "C_B1_plus_D7": o_d7,
            "C_B1_plus_S22G4": o_s22_g4,
            "C_B1_plus_X3G4": o_x3_g4,
            "C_B1_plus_X3G3": o_x3_g3,
            "C_B1_plus_X3e160_S20G4": o_x3_s20g4_s22e,
            "C_B1_plus_S20G4_S22G": o_x3_s20g4_s22g,
        }
        for k, om in p_orders.items():
            rr_v, m_d = eval_vec(om, md, mids)
            rr_map[pname][k] = rr_v
            meta_map[pname][k] = m_d

    ref = "BASE_0531"
    cb_ref_hl = meta_map["cb"][ref]["mrr_hilib"]
    tof_pol_arr = np.asarray([pol_tof2k[m] for m in mids_by_p["tof2k"]])

    summary = {}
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
            for bp in ("cb", "tof2k", "np1500", "hard"):
                pb = paired_boot(rr_map[bp][k], rr_map[bp][ref])
                sb = structure_clustered_boot(rr_map[bp][k], rr_map[bp][ref], scaf_by_p[bp])["equal_struct"]
                boot[bp] = dict(
                    mol_d=round(pb["delta"], 5), w=pb["w"], l=pb["l"],
                    scaf_d=round(sb["delta"], 5), scaf_ci=[round(sb["ci95"][0], 5), round(sb["ci95"][1], 5)],
                )
        tof_diff = rr_map["tof2k"][k] - rr_map["tof2k"][ref]
        pol_d = {
            pl: dict(
                d=round(float(tof_diff[tof_pol_arr == pl].mean()), 5),
                w=int((tof_diff[tof_pol_arr == pl] > 1e-9).sum()),
                l=int((tof_diff[tof_pol_arr == pl] < -1e-9).sum()),
            )
            for pl in ("neg_only", "dual", "pos_only")
        }
        summary[k] = dict(
            family=fam, desc=desc, comps=comps, c3a_d=round(c3a_d, 5),
            d_cb=round(d_cb, 5), d_tof=round(d_tof, 5), d_np=round(d_np, 5), d_hd=round(d_hd, 5),
            profiles=prof, vetoes=vetoes, veto_pass=(len(vetoes) == 0),
            boot=boot, tof_pol=pol_d,
        )

    lines = [
        "=== WORLD 1: 100.0% ZERO-LEAKAGE CV3 4-PANEL CALIBRATED RULER V2 (2xS20 / S22-NP / 3xXPhys + W10_D2) ===",
        "Leakage Status: 2xS20=0/4119 train | S22-NP=0/4120 train | W10_D2(C3a)=0/250 train (D2/DNX NEVER run downstream on CV3!)",
        "",
    ]
    hdr = f"{'Experiment':26s} | {'Fam':6s} | {'P1_Cent':8s} | {'P2_Hard':8s} | {'P3_Lib':8s} | {'d_cb(W/L)':14s} | {'d_tof2k(W/L)':16s} | {'d_np1500(W/L)':15s} | {'d_hard(W/L)':15s} | {'VETO'}"
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for k, r in summary.items():
        if k == ref:
            lines.append(
                f"{k:26s} | {'base':6s} | +0.00000 | +0.00000 | +0.00000 | "
                f"{meta_map['cb'][ref]['mrr']:.5f}(ref)  | {meta_map['tof2k'][ref]['mrr']:.5f}(ref)    | "
                f"{meta_map['np1500'][ref]['mrr']:.5f}(ref)   | {meta_map['hard'][ref]['mrr']:.5f}(ref)   | PASS"
            )
            continue
        bc, bt, bn, bh = r["boot"]["cb"], r["boot"]["tof2k"], r["boot"]["np1500"], r["boot"]["hard"]
        v_s = "PASS" if r["veto_pass"] else "VETO:" + ",".join(r["vetoes"])
        lines.append(
            f"{k:26s} | {r['family']:6s} | {r['profiles']['P1_Central']:+.5f} | {r['profiles']['P2_HardPrivate']:+.5f} | {r['profiles']['P3_LibHeavy']:+.5f} | "
            f"{bc['mol_d']:+.5f}({bc['w']:d}/{bc['l']:d}) | {bt['mol_d']:+.5f}({bt['w']:3d}/{bt['l']:2d}) | "
            f"{bn['mol_d']:+.5f}({bn['w']:2d}/{bn['l']:2d}) | {bh['mol_d']:+.5f}({bh['w']:2d}/{bh['l']:2d}) | {v_s}"
        )
    lines.append("\n--- World 1 Scaffold-Clustered 95% CI & tof2k Polarity Breakdown ---")
    for k, r in summary.items():
        if k == ref:
            continue
        bt, bn = r["boot"]["tof2k"], r["boot"]["np1500"]
        pneg, pdua, ppos = r["tof_pol"]["neg_only"], r["tof_pol"]["dual"], r["tof_pol"]["pos_only"]
        lines.append(
            f"  {k:26s}: tof_scaf={bt['scaf_d']:+.5f} {bt['scaf_ci']} [neg:{pneg['d']:+.4f}({pneg['w']}W/{pneg['l']}L) dual:{pdua['d']:+.4f}({pdua['w']}W/{pdua['l']}L) pos:{ppos['d']:+.4f}({ppos['w']}W/{ppos['l']}L)] "
            f"| np_scaf={bn['scaf_d']:+.5f} {bn['scaf_ci']}"
        )
    return summary, lines


def eval_world2_np246_zero_leak() -> tuple[dict, list[str]]:
    """WORLD 2: 100.0% ZERO-LEAKAGE `np246` (246 real Enveda plant timsTOF NPs) where D2, DNX, AND S22-NP ALL have ZERO leakage!"""
    top100 = pd.read_parquet(CV42_DIR / "np246_top100_enriched_fp32.parquet")
    mids = sorted(top100["molecule_id"].astype(str).unique().tolist())
    assert len(mids) == 246

    v10 = _load_score_pq(CV42_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    v9 = _load_score_pq(CV42_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    v7cp = _load_score_pq(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")
    s22_np = load_score_dict(OUT_DIR / "s22_fwd_np_np246.parquet", ("s22_fwd_np",))

    # Build mdata for BOTH base_fp25 AND f7a_d2 (upstream D2 recall rescue) AND f7a_d2_05dnx!
    rng = np.random.default_rng(20261208)

    def build_arm_mdata(sel_col: str | None, v11_fname: str) -> tuple[dict[str, dict[str, Any]], np.ndarray, np.ndarray]:
        arm_df = _build_arm_25_df(top100, sel_col)
        v11 = _load_score_pq(CV42_SCORES / v11_fname, "v11_cv")
        d2_all = _col_dict(arm_df, "d2_ll_fp32")
        dnx_all = _col_dict(arm_df, "dnx_2seed_fp32")
        blend_all = _col_dict(arm_df, "blend_d2_05dnx")
        by_mid = {str(m): g for m, g in arm_df.groupby("molecule_id", sort=True)}
        mdata, scafs, pols = {}, [], []
        for ms in mids:
            g = by_mid[ms]
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            pols.append(str(g["polarity"].iloc[0]))
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")

            # Mandatory shuffled-score negative controls (permute candidate scores within molecule!)
            d2_d = d2_all.get(ms, {})
            s22_d = s22_np.get(ms, {})
            d2_vals = [d2_d.get(s) for s in smis]
            s22_vals = [s22_d.get(s) for s in smis]
            p_d2 = rng.permutation(len(smis))
            p_s22 = rng.permutation(len(smis))
            d2_shuf = {smis[i]: d2_vals[p_d2[i]] for i in range(len(smis)) if d2_vals[p_d2[i]] is not None}
            s22_shuf = {smis[i]: s22_vals[p_s22[i]] for i in range(len(smis)) if s22_vals[p_s22[i]] is not None}

            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice={}, gl={}, has_ice=False, has_gl=False,
                n4=[v10.get(ms, {}), v9.get(ms, {}), v7cp.get(ms, {}), v11.get(ms, {})],
                d2_ll=d2_d, dnx=dnx_all.get(ms, {}), d2_dnx=blend_all.get(ms, {}),
                s22_np=s22_d, d2_shuf=d2_shuf, s22_shuf=s22_shuf,
            )
        return mdata, np.asarray(scafs), np.asarray(pols)

    md_base, scafs, pols = build_arm_mdata(None, "np246_base_fp25_v11_fp32.parquet")
    md_f7d2, _, _ = build_arm_mdata("d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet")
    md_f7bl, _, _ = build_arm_mdata("blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet")

    # Sanity-check exact CV4.2 parity of e160 (0.527) on base_fp25 == 0.42716!
    e_b_std = run_e160_ext(md_base, mids)
    rr_0527, _ = eval_vec(e_b_std, md_base, mids)
    assert abs(float(rr_0527.mean()) - 0.42716) < 5e-5, f"np246 0.527 parity mismatch: {rr_0527.mean():.5f}"

    # Base = Exact sanpier 0.531 (e160 + C2a cap 15/400 on lib_max_c2 < 0.825)
    o_0531, _, _ = run_c2a_multi(e_b_std, md_base, cap_frac=15.0 / 400.0)
    rr_ref, _ = eval_vec(o_0531, md_base, mids)

    # Downstream experiments on base_fp25 (pure downstream attribution, 0% leakage!)
    e_b_lin = run_e160_ext(md_base, mids, lin_blind=True)
    e_b_d2_10 = run_e160_ext(md_base, mids, extras=[("d2_ll", 0.10)])
    e_b_d2_20 = run_e160_ext(md_base, mids, extras=[("d2_ll", 0.20)])
    e_b_dnx_10 = run_e160_ext(md_base, mids, extras=[("dnx", 0.10)])
    e_b_dnx_20 = run_e160_ext(md_base, mids, extras=[("dnx", 0.20)])
    e_b_s22_15 = run_e160_ext(md_base, mids, extras=[("s22_np", 0.15)])
    e_b_d2s22 = run_e160_ext(md_base, mids, extras=[("d2_ll", 0.15), ("s22_np", 0.15)])
    e_b_d2shuf = run_e160_ext(md_base, mids, extras=[("d2_shuf", 0.20)])

    # Upstream F7a_D2 (top12 FPNet + top13 D2) & F7a_D2+0.5DNX
    e_f7d2_std = run_e160_ext(md_f7d2, mids)
    e_f7d2_d2_15 = run_e160_ext(md_f7d2, mids, extras=[("d2_ll", 0.15)])
    e_f7d2_d2_20 = run_e160_ext(md_f7d2, mids, extras=[("d2_ll", 0.20)])
    e_f7d2_d2s22 = run_e160_ext(md_f7d2, mids, extras=[("d2_ll", 0.15), ("s22_np", 0.15)])
    e_f7bl_std = run_e160_ext(md_f7bl, mids)

    # Build full np246 experiment dictionary: name -> (md, orders, desc)
    exps_np246: dict[str, tuple[dict, dict, str]] = {
        "N0_BASE_0527_e160":          (md_base, e_b_std, "Public 0.527 (e160 4P KEEP1, NO C2a)"),
        "N1_BASE_0531_C2a15":         (md_base, o_0531, "Exact sanpier 0.531 (e160 + C2a 4/4 cap15)"),
        # Pure Downstream D2 / DNX (0% LEAKAGE!)
        "N2_A1_LinRank_Blind":        (md_base, run_c2a_multi(e_b_lin, md_base, cap_frac=15.0 / 400.0)[0], "LinearRank_PinR1 on lib<0.825"),
        "N3_C2_C2a_Cap30_m020":       (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=30.0 / 400.0, min_z=0.20)[0], "C2a 4/4 cap30 min_z>=0.20"),
        "N4_E1a_e160_D2_w10":         (md_base, run_c2a_multi(e_b_d2_10, md_base, cap_frac=15.0 / 400.0)[0], "ZERO-LEAK E1a: D2 in e160 (w=0.10) + std C2a"),
        "N5_E1b_e160_D2_w20":         (md_base, run_c2a_multi(e_b_d2_20, md_base, cap_frac=15.0 / 400.0)[0], "ZERO-LEAK E1b: D2 in e160 (w=0.20) + std C2a"),
        "N6_E2a_e160_DNX_w10":        (md_base, run_c2a_multi(e_b_dnx_10, md_base, cap_frac=15.0 / 400.0)[0], "ZERO-LEAK E2a: DNX in e160 (w=0.10) + std C2a"),
        "N7_E2b_e160_DNX_w20":        (md_base, run_c2a_multi(e_b_dnx_20, md_base, cap_frac=15.0 / 400.0)[0], "ZERO-LEAK E2b: DNX in e160 (w=0.20) + std C2a"),
        "N8_E3a_C2a_5of5_D2_Cap15":   (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=15.0 / 400.0, extra_keys=["d2_ll"])[0], "ZERO-LEAK E3a: C2a 5/5 (4P+D2) cap15"),
        "N9_E3b_C2a_5of5_D2_Cap30":   (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=30.0 / 400.0, extra_keys=["d2_ll"])[0], "ZERO-LEAK E3b: C2a 5/5 (4P+D2) cap30"),
        "N10_E3c_C2a_5of5_D2_NoCap":  (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=None, min_z=0.0, extra_keys=["d2_ll"])[0], "ZERO-LEAK E3c: C2a 5/5 (4P+D2) NoCap"),
        "N11_E4_C2a_5of5_DNX_Cap30":  (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=30.0 / 400.0, extra_keys=["dnx"])[0], "ZERO-LEAK E4: C2a 5/5 (4P+DNX) cap30"),
        "N12_E5_C2a_6of6_D2_DNX":     (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=30.0 / 400.0, extra_keys=["d2_ll", "dnx"])[0], "ZERO-LEAK E5: C2a 6/6 (4P+D2+DNX) cap30"),
        "N13_E1b_plus_E3b_DownD2":    (md_base, run_c2a_multi(e_b_d2_20, md_base, cap_frac=30.0 / 400.0, extra_keys=["d2_ll"])[0], "ZERO-LEAK DownD2: D2 in e160(0.20) + C2a 5/5 D2(30)"),
        # Pure Downstream S22-Fwd384-NP (0% LEAKAGE!)
        "N14_S22_e160_w15":           (md_base, run_c2a_multi(e_b_s22_15, md_base, cap_frac=15.0 / 400.0)[0], "ZERO-LEAK S22-NP in e160 (w=0.15) + std C2a"),
        "N15_S22_C2a_5of5_Cap30":     (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=30.0 / 400.0, extra_keys=["s22_np"])[0], "ZERO-LEAK C2a 5/5 (4P+S22-NP) cap30"),
        "N16_S22_Guard4of4":          (md_base, run_xphys_stage(o_0531, md_base, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=4), "ZERO-LEAK S22-NP R1 Guard4of4"),
        "N17_S22_Guard3of4":          (md_base, run_xphys_stage(o_0531, md_base, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=3), "ZERO-LEAK S22-NP R1 Guard3of4"),
        # Dual-Core Downstream D2 + S22-NP (0% LEAKAGE!)
        "N18_DC_e160_D2S22_C2a6of6":  (md_base, run_c2a_multi(e_b_d2s22, md_base, cap_frac=30.0 / 400.0, extra_keys=["d2_ll", "s22_np"])[0], "ZERO-LEAK DualCore: e160(D2+S22) + C2a 6/6 (4P+D2+S22)"),
        "N19_DC_S22_R1_Guard4P_D2":   (md_base, run_xphys_stage(o_0531, md_base, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=4, extra_guard_keys=["d2_ll"]), "ZERO-LEAK DualCore: S22 R1 gated by 4/4 4P + D2"),
        # Upstream F7a_D2 + Double-Duty D2 + Dual-Core D2+S22 (0% LEAKAGE!)
        "N20_F7a_D2_Std0531":         (md_f7d2, run_c2a_multi(e_f7d2_std, md_f7d2, cap_frac=15.0 / 400.0)[0], "Upstream F7a_D2 + std 0531 (e160 + C2a15)"),
        "N21_F7a_D2DNX_Std0531":      (md_f7bl, run_c2a_multi(e_f7bl_std, md_f7bl, cap_frac=15.0 / 400.0)[0], "Upstream F7a_D2+0.5DNX + std 0531"),
        "N22_DD_F7aD2_E1_w15":        (md_f7d2, run_c2a_multi(e_f7d2_d2_15, md_f7d2, cap_frac=15.0 / 400.0)[0], "DOUBLE-DUTY D2: F7a_D2 + D2 in e160(0.15) + C2a15"),
        "N23_DD_F7aD2_E1w20_E3_5of5": (md_f7d2, run_c2a_multi(e_f7d2_d2_20, md_f7d2, cap_frac=30.0 / 400.0, extra_keys=["d2_ll"])[0], "DOUBLE-DUTY D2: F7a_D2 + D2 in e160(0.20) + C2a 5/5 D2(30)"),
        "N24_DC_F7aD2_D2S22_C2a6":    (md_f7d2, run_c2a_multi(e_f7d2_d2s22, md_f7d2, cap_frac=30.0 / 400.0, extra_keys=["d2_ll", "s22_np"])[0], "DUAL-CORE FULL: F7a_D2 + e160(D2+S22) + C2a 6/6"),
        "N25_DC_F7aD2_E1E3_S22G4":    (md_f7d2, run_xphys_stage(run_c2a_multi(e_f7d2_d2_20, md_f7d2, cap_frac=30.0 / 400.0, extra_keys=["d2_ll"])[0], md_f7d2, model_keys=["s22_np"], allow_r1=True, min_4p_agree_for_r1=4), "DUAL-CORE FULL: F7a_D2 + D2(e160+C2a5) + S22 Guard4of4"),
        # Mandatory Shuffled-Score Negative Controls!
        "CTRL_SHUF_D2_e160_w20":      (md_base, run_c2a_multi(e_b_d2shuf, md_base, cap_frac=15.0 / 400.0)[0], "NEG-CTRL: Shuffled D2 in e160(0.20)"),
        "CTRL_SHUF_D2_C2a_5of5":      (md_base, run_c2a_multi(e_b_std, md_base, cap_frac=30.0 / 400.0, extra_keys=["d2_shuf"])[0], "NEG-CTRL: Shuffled D2 in C2a 5/5"),
        "CTRL_SHUF_S22_Guard4of4":    (md_base, run_xphys_stage(o_0531, md_base, model_keys=["s22_shuf"], allow_r1=True, min_4p_agree_for_r1=4), "NEG-CTRL: Shuffled S22 R1 Guard4of4"),
    }

    res = {}
    lines = [
        "\n=== WORLD 2: 100.0% ZERO-LEAKAGE `np246` (246 REAL ENVEDA PLANT timsTOF NPs — 0/246 IN D2, DNX, OR S22 TRAIN!) ===",
        "Reference: N1_BASE_0531_C2a15 (exact sanpier 0.531 on lib_max_c2<0.825). 10,000x Murcko-scaffold-clustered CI.",
        "",
    ]
    hdr = f"{'Experiment':28s} | {'MRR@25':7s} | {'d_mol (W/L)':16s} | {'d_scaf [95% CI]':28s} | {'p>0':6s} | {'dual/pos/neg delta'}"
    lines.append(hdr)
    lines.append("-" * len(hdr))

    for k, (md_k, ords_k, desc) in exps_np246.items():
        rr, meta = eval_vec(ords_k, md_k, mids)
        pb = paired_boot(rr, rr_ref)
        sb = structure_clustered_boot(rr, rr_ref, scafs)["equal_struct"]
        diff = rr - rr_ref
        p_str = " ".join(f"{pl[:3]}:{diff[pols == pl].mean():+.4f}" for pl in ("dual", "pos_only", "neg_only"))
        res[k] = dict(
            desc=desc, mrr25=round(float(rr.mean()), 5),
            mol_d=pb["delta"], w=pb["w"], l=pb["l"],
            scaf_d=sb["delta"], scaf_ci=sb["ci95"], p_gt0=sb["p_gt0"],
            r1_flip_pct=meta["r1_flip_pct"], r1_flips_hilib=meta["r1_flips_hilib"],
            pol={pl: round(float(diff[pols == pl].mean()), 5) for pl in ("dual", "pos_only", "neg_only")},
        )
        if k == "N1_BASE_0531_C2a15":
            lines.append(f"{k:28s} | {rr.mean():.5f} | +0.00000(ref)    | +0.00000 [+0.00000,+0.00000] | 0.0000 | ref")
        else:
            lines.append(
                f"{k:28s} | {rr.mean():.5f} | {pb['delta']:+.5f}({pb['w']:2d}/{pb['l']:2d}) | "
                f"{sb['delta']:+.5f} [{sb['ci95'][0]:+.5f},{sb['ci95'][1]:+.5f}] | {sb['p_gt0']:.4f} | {p_str}"
            )
    return res, lines


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch before run!"

    w10_all = json.loads((ROOT / "experiments/verify-dreamsfp/w10_s1_ens2_ALL_all_wave10_sockets_report.json").read_text())["socket1_gate_vm"]
    c3a_d2 = 0.5 * (float(w10_all["v10_prior"]["Prod+0.50D2 (no DNX)"]["vs_prod_db"]["delta"]) + float(w10_all["truth_pop0"]["Prod+0.50D2 (no DNX)"]["vs_prod_db"]["delta"]))
    c3a_d2dnx = 0.5 * (float(w10_all["v10_prior"]["Prod+0.50D2 + VM(0.35) DNX [keepRel150]"]["vs_prod_db"]["delta"]) + float(w10_all["truth_pop0"]["Prod+0.50D2 + VM(0.35) DNX [keepRel150]"]["vs_prod_db"]["delta"]))

    w1_res, w1_lines = eval_world1_cv3_zero_leak(c3a_d2, c3a_d2dnx)
    w2_res, w2_lines = eval_world2_np246_zero_leak()

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch after run!"

    header = [
        f"100.0% ZERO-LEAKAGE EMBEDDED LEVER EVALUATION ON SANPIER 0.531 (elapsed {time.time()-t0:.1f}s | CV4.2 SHA PASS)",
        "",
    ]
    rep = "\n".join(header + w1_lines + w2_lines) + "\n"
    (OUT_DIR / "zero_leak_embedded_report.txt").write_text(rep, encoding="utf-8")
    (OUT_DIR / "zero_leak_embedded_report.json").write_text(json.dumps({"world1_cv3": w1_res, "world2_np246": w2_res}, indent=2), encoding="utf-8")
    print(rep)


if __name__ == "__main__":
    main()
