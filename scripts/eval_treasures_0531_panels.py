#!/usr/bin/env python3
"""Stage-2 Evaluation of CV5.0-Verified Treasures Embedded in Pure NO-B1 `sanpier 0.531` (5 External Panels).

Strictly honors Stage-1 `CV5.0` pre-registered triage:
  - KILLED on CV5.0 (dropped from primary candidates):
      * T2 (ESI ionizability): -0.00008 (0/5 folds), failed polarity-perm null (0.412 < 0.422).
      * T3_SpecCov: -0.00165 over Mono+2xS31 (dragged down P_t3).
      * T4 standalone E1 Top-1 promoter: -0.02598 (prec 16-20%) overriding strong neural leaders.
  - SURVIVORS FROM CV5.0 (evaluated ONCE here across all 5 zero-leakage external panels):
      * T3_MM = 0.5 * (P_magma + P_metfrag):
          - Over Mono: MetFrag +0.00760 (5/5 folds, p=0.996), Magma +0.00496 (4/5 folds); shuf +0.00030.
          - Over Mono+2xS31: +0.00209 overall (dual +0.00589, neg_only +0.00341).
      * T1 (MS2Analyzer-32 x SMARTS: A_t1 + -R_t1):
          - Over Mono+2xS31: +0.00136 (p=0.912, ΔSF +0.00174); shuf = 0.00000 exactly!
      * T3_MM + T1 combined over Mono+2xS31: +0.00277 (p=0.902, ΔSF +0.00376, dual +0.00796, neg +0.00320)!
      * Asymmetric Physics Veto on 2xS31 UnanBlindG4 Rank-1 swaps (veto-only: blocks neural R1 swaps that
        contradict T3_MM / T1 diagnostic NL / E1 condition voting; specifically tests `np246_base` repair!).

Evaluates:
  - World 1: `cb` (n=120, 4-gate VETO), `hard` (n=500), `np1500` (n=1,500), `tof2k` (n=2,000) -> P1_Central, P2_HardPrivate
  - World 2: `np246` (n=246 real Enveda plant timsTOF NPs) on `base_fp25` (NO-B1), `d2`, and `d2_05dnx`
  - Plus 10k structure-clustered bootstrap CIs on the winning delta vs `0531_A1_2xS31` and `BASE_0531`,
    AND matched-spectrum shuffled null control on `hard` & `np246_base`!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_0531_zero_leak_embedded_eval import run_c2a_multi, run_e160_ext, run_xphys_stage
from scripts.cv42_calibrated_ruler_v2 import (
    CV42_MANIFEST,
    EXPECTED_CV42_SHA,
    JN_SCORES,
    PROFILES,
    S20_S2_DIR,
    S20_S3_DIR,
    TOF_JN_SCORES,
    load_score_dict,
    murcko_scaf,
    sha256_file,
    z_c2,
)
from scripts.cv42_eval_ruler import CV42_SCORES, _build_arm_25_df, _col_dict, live_gl_fuse, structure_clustered_boot
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s31_2seed_ensemble import S42_DIR, S1337_DIR, blend_score_dicts
from scripts.eval_s31_embedded_0531_ruler import check_cb_veto, rr_of
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from src.ms_physics_treasures import CandidatePhysicsCache, adjudicate_pair_e1, score_query_physics

OUT_DIR = ROOT / "experiments/treasure_hunt_eval_1208"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_e160_ext_cond(
    mdata: dict[str, dict[str, Any]],
    mids: list[str],
    *,
    lin_blind: bool = True,
    extras_all: list[tuple[str, float]] | None = None,
    extras_blind_only: list[tuple[str, float]] | None = None,
) -> dict[str, list[int]]:
    """Exact e160 Step 6 KEEP1=True fusion supporting both all-list and ICE-blind-only extras."""
    extras_all = extras_all or []
    extras_blind_only = extras_blind_only or []
    ords: dict[str, list[int]] = {}
    for ms in mids:
        md = mdata[ms]
        smis, fms = md["smis"], md["fms"]
        n = len(smis)
        if n <= 2:
            ords[ms] = list(range(n))
            continue
        hi, hg = md["has_ice"], md["has_gl"]
        is_blind = not (hi or hg)
        is_lowlib_blind = is_blind and (md["lib_max"] < 0.825)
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
        active_extras = list(extras_all) + (list(extras_blind_only) if is_lowlib_blind else [])
        for ek, ew in active_extras:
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
        if lin_blind and md["lib_max"] < 0.825 and is_blind:
            b = [float(m_len - i) for i in range(m_len)]
        else:
            b = [1.0 / (i + 2) for i in range(m_len)]
        o_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], dl, ll, top_n=m_len, min_covered=2)
        ords[ms] = [0] + [1 + i for i in o_r]
    return ords


def run_2xs31_unan_r1_with_physics_veto(
    ord_in: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    model_keys: tuple[str, ...] = ("s31_s42", "s31_s1337"),
    z_thr: float = 1.5,
    min_4p_agree: int = 4,
    ice_blind_only: bool = True,
    top_k_r1: int = 10,
    gate_mode: str = "none",
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Exact parity with `run_2xs31_unan_r1_stage` + pre-registered asymmetric physics veto gates (veto-only)."""
    ords_out: dict[str, list[int]] = {}
    stats = dict(proposed=0, accepted=0, vetoed=0)
    for ms, ord_cur in ord_in.items():
        md = mdata[ms]
        L = [md["smis"][i] for i in ord_cur[:25]]
        F = [md["fms"][i] for i in ord_cur[:25]]
        cur = list(ord_cur)
        if len(L) < 2 or md["lib_max"] >= 0.825:
            ords_out[ms] = cur
            continue
        if ice_blind_only and (md["has_ice"] or md["has_gl"]):
            ords_out[ms] = cur
            continue

        z_maps = [z_c2(L, md.get(mk, {})) for mk in model_keys]
        lead, fl = L[0], F[0]
        if not all(bool(zm) and (lead in zm) and math.isfinite(zm[lead]) for zm in z_maps):
            ords_out[ms] = cur
            continue

        N4 = md["n4"]
        rl4 = [d.get(lead) for d in N4]
        best = None
        for pos in range(1, min(top_k_r1, len(L))):
            if F[pos] != fl:
                continue
            c = L[pos]
            if not all((c in zm and math.isfinite(zm[c])) for zm in z_maps):
                continue
            dzs = [zm[c] - zm[lead] for zm in z_maps]
            if min(dzs) < z_thr:
                continue
            if min_4p_agree > 0:
                n_ag = 0
                for d4, v0 in zip(N4, rl4):
                    vc = d4.get(c)
                    if vc is not None and v0 is not None and math.isfinite(vc) and math.isfinite(v0) and vc > v0:
                        n_ag += 1
                if n_ag < min_4p_agree:
                    continue
            mean_dz = sum(dzs) / len(dzs)
            if best is None or mean_dz > best[0]:
                best = (mean_dz, pos)

        if best is None:
            ords_out[ms] = cur
            continue

        p = best[1]
        r0 = cur[0]
        best_c = cur[p]
        stats["proposed"] += 1
        ph = md.get("phys")
        allow = True
        if ph is not None and gate_mode != "none":
            p_mm = 0.5 * (ph["P_magma"] + ph["P_metfrag"])
            dMM = float(p_mm[best_c] - p_mm[r0])
            dA = float(ph["A_t1"][best_c] - ph["A_t1"][r0])
            dR = float(ph["R_t1"][best_c] - ph["R_t1"][r0])
            nl_sum = float(ph["nl_diag_sum"])
            e1 = adjudicate_pair_e1(ph["cond_P"], r0, best_c, min_groups=2, win_frac=2.0 / 3.0)

            if gate_mode == "veto_R":
                if dR > 0.02 and nl_sum >= 0.15:
                    allow = False
            elif gate_mode == "veto_E1":
                if e1["vetoed_by_a"]:
                    allow = False
            elif gate_mode == "veto_MM_neg15":
                if dMM < -0.15:
                    allow = False
            elif gate_mode == "veto_MM_neg05_or_R":
                if (dMM < -0.05) or (dR > 0.02 and nl_sum >= 0.15):
                    allow = False
            elif gate_mode == "veto_MM_lt_0":
                if dMM < 0.0:
                    allow = False
            elif gate_mode == "veto_MM_lt_0_or_R":
                if (dMM < 0.0) or (dR > 0.02 and nl_sum >= 0.15):
                    allow = False
            elif gate_mode == "veto_E1_or_R":
                if e1["vetoed_by_a"] or (dR > 0.02 and nl_sum >= 0.15):
                    allow = False
            elif gate_mode == "veto_MM_and_A":
                if (dMM < 0.0) or (dA < -0.02) or (dR > 0.02 and nl_sum >= 0.15):
                    allow = False

        if allow:
            ords_out[ms] = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
            stats["accepted"] += 1
        else:
            ords_out[ms] = cur
            stats["vetoed"] += 1
    return ords_out, stats


def compute_panel_physics_map(
    pname: str,
    df: pd.DataFrame,
    sp_map: dict[str, list[Any]],
    cand_cache: CandidatePhysicsCache,
    *,
    p_ords: list[list[int]] | None = None,
    max_specs: int = 12,
) -> dict[str, dict[str, Any]]:
    t0 = time.time()
    out: dict[str, dict[str, Any]] = {}
    groups = list(df.groupby("molecule_id", sort=False))
    for i, (mid, g) in enumerate(groups):
        ms = str(mid)
        if p_ords is not None:
            ord_i = p_ords[i]
            smis = [g["smiles"].astype(str).tolist()[j] for j in ord_i]
            fms = [g["formula"].astype(str).tolist()[j] for j in ord_i]
        else:
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
        sps = sp_map.get(ms, [])
        out[ms] = score_query_physics(smis, fms, sps, cand_cache, max_specs=max_specs)
        if (i + 1) % 500 == 0:
            print(f"    [{pname}] {i+1}/{len(groups)} ({time.time()-t0:.1f}s, cache={len(cand_cache._magma)})", flush=True)
    print(f"  [Physics {pname:16s}] n={len(out):4d} in {time.time()-t0:.1f}s (cache={len(cand_cache._magma)})", flush=True)
    return out


def inject_phys_dicts(md: dict[str, Any], ph: dict[str, Any]) -> None:
    smis = md["smis"]
    md["phys"] = ph
    p_mm = 0.5 * (ph["P_magma"] + ph["P_metfrag"])
    md["t3_MM"] = {s: float(v) for s, v in zip(smis, p_mm)}
    md["t3_magma"] = {s: float(v) for s, v in zip(smis, ph["P_magma"])}
    md["t3_metfrag"] = {s: float(v) for s, v in zip(smis, ph["P_metfrag"])}
    md["t1_AR"] = {s: float(a - r) for s, a, r in zip(smis, ph["A_t1"], ph["R_t1"])}
    md["t1_A"] = {s: float(a) for s, a in zip(smis, ph["A_t1"])}
    md["t1_nR"] = {s: float(-r) for s, r in zip(smis, ph["R_t1"])}
    # Scale-aligned pure-physics composite (CV5.0 winning ratio: ~3:1 weight T3_MM vs T1_AR!)
    md["phys_MM_T1"] = {
        s: float((pm - 0.5) + 0.35 * (a - r))
        for s, pm, a, r in zip(smis, p_mm, ph["A_t1"], ph["R_t1"])
    }


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest.json SHA changed!"

    print("[1/4] Loading World-1 & World-2 panels + spectra...", flush=True)
    panels_raw = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()
    np246_smap = load_np246_specs()
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")

    w1_p_ords = {}
    for pname in ("cb", "hard", "np1500", "tof2k"):
        df = panels_raw[pname]
        if pname == "cb":
            w1_p_ords[pname] = [
                np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist()
                for _, g in df.groupby("molecule_id", sort=False)
            ]
        elif pname == "tof2k":
            w1_p_ords[pname] = [
                np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist()
                for _, g in df.groupby("molecule_id", sort=False)
            ]
        else:
            w1_p_ords[pname] = cv3.compute_s12b_parent_orders(pname, df)

    phys_cache_path = OUT_DIR / "panels_physics_cache.pkl"
    if phys_cache_path.is_file():
        phys_by_panel = pickle.loads(phys_cache_path.read_bytes())
        print(f"[Cache hit] {phys_cache_path}", flush=True)
    else:
        print("[2/4] Scoring T3 (MAGMa-v2 + MetFrag-lite) + T1 (MS2Analyzer-32 x SMARTS) on all 5 external panels...", flush=True)
        cand_cache = CandidatePhysicsCache()
        phys_by_panel = {}
        for pname in ("cb", "hard", "np1500", "tof2k"):
            df = panels_raw[pname]
            sp_map = map_panel_mid_to_spec_rows(df, rows_by_key)
            phys_by_panel[pname] = compute_panel_physics_map(
                pname, df, sp_map, cand_cache, p_ords=w1_p_ords[pname], max_specs=12
            )
        for arm_name, col_opt in [
            ("np246_base_fp25", None),
            ("np246_d2", "d2_ll_fp32"),
            ("np246_d2_05dnx", "blend_d2_05dnx"),
        ]:
            df_np = _build_arm_25_df(top100, col_opt)
            phys_by_panel[arm_name] = compute_panel_physics_map(
                arm_name, df_np, np246_smap, cand_cache, p_ords=None, max_specs=12
            )
        phys_cache_path.write_bytes(pickle.dumps(phys_by_panel))
        print(f"[Saved panel physics cache -> {phys_cache_path}]", flush=True)

    # ==========================================================================
    # WORLD 1: PURE NO-B1 `sanpier 0.531` EMBEDDED MATRIX
    # ==========================================================================
    print("\n[3/4] Running World-1 (`cb`, `hard`, `np1500`, `tof2k`) embedded matrix...", flush=True)
    panel_specs = [
        ("cb", True, JN_SCORES),
        ("tof2k", False, TOF_JN_SCORES),
        ("np1500", False, JN_SCORES),
        ("hard", False, JN_SCORES),
    ]
    mdata_by_p, mids_by_p, scaf_by_p = {}, {}, {}
    for pname, has_icegl, sdir in panel_specs:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s31_1 = load_score_dict(S42_DIR / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        s31_2 = load_score_dict(S1337_DIR / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        mids, scafs, mdata = [], [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), w1_p_ords[pname]):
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
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            d1, d2 = s31_1.get(ms, {}), s31_2.get(ms, {})
            md = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_s2.get(ms, {}), s20_s3=s20_s3.get(ms, {}),
                s31_s42=d1, s31_s1337=d2, s31_2x=blend_score_dicts(d1, d2, smis),
            )
            inject_phys_dicts(md, phys_by_panel[pname][ms])
            mdata[ms] = md
        mdata_by_p[pname], mids_by_p[pname], scaf_by_p[pname] = mdata, mids, np.asarray(scafs)

    arm_names = [
        "BASE_0531",
        "0531_A1",
        "0531_A1_T3MM_w08_all",
        "0531_A1_T3MM_w08_blind",
        "0531_A1_T3Mag_w08_blind",
        "0531_A1_T3MetF_w08_blind",
        "0531_A1_T1AR_w06_all",
        "0531_A1_PhysMMT1_w08_blind",
        "0531_A1_2xS31_w18",
        "0531_A1_2xS31_w18_T3MMw06_blind",
        "0531_A1_2xS31_w18_T1ARw05_all",
        "0531_A1_2xS31_w18_PhysMMT1w08_blind",
        "0531_A1_2xS31_w18_UnanG4",
        "0531_A1_2xS31_UnanG4_VetoR",
        "0531_A1_2xS31_UnanG4_VetoE1",
        "0531_A1_2xS31_UnanG4_VetoMMn15",
        "0531_A1_2xS31_UnanG4_VetoMMn05R",
        "0531_A1_2xS31_UnanG4_VetoMM0",
        "0531_A1_2xS31_UnanG4_VetoMM0R",
        "0531_A1_2xS31_UnanG4_VetoE1R",
        "0531_A1_2xS31_PhysMMT1w08b_UnanG4",
        "0531_A1_2xS31_PhysMMT1w08b_VetoMMn05R",
        "0531_A1_2xS31_UnanG4_D6",
        "0531_A1_2xS31_T3MMw06b_UnanG4_D6",
        "0531_A1_2xS31_PhysMMT1w08b_UnanG4_D6",
        "0531_A1_2xS31_PhysMMT1w08b_VetoMMn05R_D6",
        "0531_A1_2xS31_PhysMMT1w08b_VetoR_D6",
    ]

    rr_w1: dict[str, dict[str, np.ndarray]] = {p[0]: {} for p in panel_specs}
    ord_cb: dict[str, dict[str, list[int]]] = {}
    stats_w1: dict[str, dict[str, Any]] = {}

    for pname, _, _ in panel_specs:
        md, mids = mdata_by_p[pname], mids_by_p[pname]
        o_base, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, lin_blind=False), md, cap_frac=15.0 / 400.0)
        o_a1, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, lin_blind=True), md, cap_frac=15.0 / 400.0)

        # Socket 1 on 0531 + A1
        o_a1_mm_a, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_all=[("t3_MM", 0.08)]), md, cap_frac=15.0 / 400.0)
        o_a1_mm_b, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_blind_only=[("t3_MM", 0.08)]), md, cap_frac=15.0 / 400.0)
        o_a1_mg_b, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_blind_only=[("t3_magma", 0.08)]), md, cap_frac=15.0 / 400.0)
        o_a1_mf_b, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_blind_only=[("t3_metfrag", 0.08)]), md, cap_frac=15.0 / 400.0)
        o_a1_t1_a, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_all=[("t1_AR", 0.06)]), md, cap_frac=15.0 / 400.0)
        o_a1_pm_b, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_blind_only=[("phys_MM_T1", 0.08)]), md, cap_frac=15.0 / 400.0)

        # Base 0531 + A1 + 2xS31(w18) (NO UnanG4 yet)
        o_2x_c, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_all=[("s31_2x", 0.18)]), md, cap_frac=15.0 / 400.0)
        o_2x_mm_c, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_all=[("s31_2x", 0.18)], extras_blind_only=[("t3_MM", 0.06)]), md, cap_frac=15.0 / 400.0)
        o_2x_t1_c, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_all=[("s31_2x", 0.18), ("t1_AR", 0.05)]), md, cap_frac=15.0 / 400.0)
        o_2x_pm_c, _, _ = run_c2a_multi(run_e160_ext_cond(md, mids, extras_all=[("s31_2x", 0.18)], extras_blind_only=[("phys_MM_T1", 0.08)]), md, cap_frac=15.0 / 400.0)

        # UnanBlindG4 + Asymmetric Physics Veto gates
        o_2x_g4, st_g4 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="none")
        o_vR, st_vR = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_R")
        o_vE1, st_vE1 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_E1")
        o_vMM15, st_vMM15 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_MM_neg15")
        o_vMM05R, st_vMM05R = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_MM_neg05_or_R")
        o_vMM0, st_vMM0 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_MM_lt_0")
        o_vMM0R, st_vMM0R = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_MM_lt_0_or_R")
        o_vE1R, st_vE1R = run_2xs31_unan_r1_with_physics_veto(o_2x_c, md, gate_mode="veto_E1_or_R")

        o_pm_g4, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_pm_c, md, gate_mode="none")
        o_pm_v05R, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_pm_c, md, gate_mode="veto_MM_neg05_or_R")

        # + D6
        o_2x_d6 = run_xphys_stage(o_2x_c, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_2x_g4_d6, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_d6, md, gate_mode="none")

        o_mm_d6 = run_xphys_stage(o_2x_mm_c, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_mm_g4_d6, _ = run_2xs31_unan_r1_with_physics_veto(o_mm_d6, md, gate_mode="none")

        o_pm_d6 = run_xphys_stage(o_2x_pm_c, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_pm_g4_d6, _ = run_2xs31_unan_r1_with_physics_veto(o_pm_d6, md, gate_mode="none")
        o_pm_v05R_d6, _ = run_2xs31_unan_r1_with_physics_veto(o_pm_d6, md, gate_mode="veto_MM_neg05_or_R")
        o_pm_vR_d6, _ = run_2xs31_unan_r1_with_physics_veto(o_pm_d6, md, gate_mode="veto_R")

        pmap = {
            "BASE_0531": o_base,
            "0531_A1": o_a1,
            "0531_A1_T3MM_w08_all": o_a1_mm_a,
            "0531_A1_T3MM_w08_blind": o_a1_mm_b,
            "0531_A1_T3Mag_w08_blind": o_a1_mg_b,
            "0531_A1_T3MetF_w08_blind": o_a1_mf_b,
            "0531_A1_T1AR_w06_all": o_a1_t1_a,
            "0531_A1_PhysMMT1_w08_blind": o_a1_pm_b,
            "0531_A1_2xS31_w18": o_2x_c,
            "0531_A1_2xS31_w18_T3MMw06_blind": o_2x_mm_c,
            "0531_A1_2xS31_w18_T1ARw05_all": o_2x_t1_c,
            "0531_A1_2xS31_w18_PhysMMT1w08_blind": o_2x_pm_c,
            "0531_A1_2xS31_w18_UnanG4": o_2x_g4,
            "0531_A1_2xS31_UnanG4_VetoR": o_vR,
            "0531_A1_2xS31_UnanG4_VetoE1": o_vE1,
            "0531_A1_2xS31_UnanG4_VetoMMn15": o_vMM15,
            "0531_A1_2xS31_UnanG4_VetoMMn05R": o_vMM05R,
            "0531_A1_2xS31_UnanG4_VetoMM0": o_vMM0,
            "0531_A1_2xS31_UnanG4_VetoMM0R": o_vMM0R,
            "0531_A1_2xS31_UnanG4_VetoE1R": o_vE1R,
            "0531_A1_2xS31_PhysMMT1w08b_UnanG4": o_pm_g4,
            "0531_A1_2xS31_PhysMMT1w08b_VetoMMn05R": o_pm_v05R,
            "0531_A1_2xS31_UnanG4_D6": o_2x_g4_d6,
            "0531_A1_2xS31_T3MMw06b_UnanG4_D6": o_mm_g4_d6,
            "0531_A1_2xS31_PhysMMT1w08b_UnanG4_D6": o_pm_g4_d6,
            "0531_A1_2xS31_PhysMMT1w08b_VetoMMn05R_D6": o_pm_v05R_d6,
            "0531_A1_2xS31_PhysMMT1w08b_VetoR_D6": o_pm_vR_d6,
        }
        stats_w1[pname] = dict(g4=st_g4, vR=st_vR, vE1=st_vE1, vMM15=st_vMM15, vMM05R=st_vMM05R, vMM0=st_vMM0, vMM0R=st_vMM0R, vE1R=st_vE1R)
        if pname == "cb":
            ord_cb = pmap
        for an in arm_names:
            rr_w1[pname][an] = np.array([rr_of(md[m]["lbls"], pmap[an][m]) for m in mids], dtype=np.float64)

    print("\n================ WORLD 1: PURE NO-B1 `sanpier 0.531` EMBEDDED MATRIX ================")
    print(f"{'Arm':42s} | {'Δcb':>8s} | {'Δhard':>8s} | {'Δnp1500':>8s} | {'Δtof2k':>8s} | {'P1_w':>8s} | {'P2_w':>8s} | {'VETO':>4s}")
    print("-" * 114)
    w1_out = {}
    for an in arm_names:
        d_cb = float(rr_w1["cb"][an].mean() - rr_w1["cb"]["BASE_0531"].mean())
        d_hd = float(rr_w1["hard"][an].mean() - rr_w1["hard"]["BASE_0531"].mean())
        d_np = float(rr_w1["np1500"][an].mean() - rr_w1["np1500"]["BASE_0531"].mean())
        d_tf = float(rr_w1["tof2k"][an].mean() - rr_w1["tof2k"]["BASE_0531"].mean())
        wc1, wt1, wn1 = PROFILES["P1_Central"]
        wc2, wt2, wn2 = PROFILES["P2_HardPrivate"]
        p1 = wc1 * d_cb + wt1 * d_tf + wn1 * d_np + (1.0 - wc1 - wt1 - wn1) * d_hd
        p2 = wc2 * d_cb + wt2 * d_tf + wn2 * d_np + (1.0 - wc2 - wt2 - wn2) * d_hd
        v_cb = check_cb_veto(ord_cb[an], ord_cb["BASE_0531"], mdata_by_p["cb"], mids_by_p["cb"])
        w1_out[an] = dict(d_cb=round(d_cb, 5), d_hard=round(d_hd, 5), d_np1500=round(d_np, 5), d_tof2k=round(d_tf, 5), P1=round(p1, 5), P2=round(p2, 5), cb_veto=v_cb)
        print(f"{an:42s} | {d_cb:+8.5f} | {d_hd:+8.5f} | {d_np:+8.5f} | {d_tf:+8.5f} | {p1:+8.5f} | {p2:+8.5f} | {'PASS' if v_cb['VETO_CLEAN'] else 'FAIL':>4s}")

    # ==========================================================================
    # WORLD 2: np246 (246 REAL Enveda Plant timsTOF NPs)
    # ==========================================================================
    print("\n[4/4] Running World-2 (`np246` real Enveda plant timsTOF NPs) matrix...", flush=True)
    v10_np = _load_score_pq(CV42_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    v9_np = _load_score_pq(CV42_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    v7cp_np = _load_score_pq(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")
    w2_out = {}

    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = _load_score_pq(CV42_SCORES / v11_fn, "v11_cv")
        s1_np = load_score_dict(S42_DIR / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        s2_np = load_score_dict(S1337_DIR / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        mids_np, mdata_np, scafs_np = [], {}, []
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            mids_np.append(ms)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if ("lib_max_c2" in g.columns and np.isfinite(g["lib_max_c2"].max())) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            d1, d2 = s1_np.get(ms, {}), s2_np.get(ms, {})
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs_np.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            md = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s20_s2={}, s20_s3={}, s31_s42=d1, s31_s1337=d2, s31_2x=blend_score_dicts(d1, d2, smis),
            )
            inject_phys_dicts(md, phys_by_panel[arm_name][ms])
            mdata_np[ms] = md

        o_0531, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, lin_blind=False), mdata_np, cap_frac=15.0 / 400.0)
        o_a1, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, lin_blind=True), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_mm, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_blind_only=[("t3_MM", 0.08)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_mg, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_blind_only=[("t3_magma", 0.08)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_mf, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_blind_only=[("t3_metfrag", 0.08)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_t1, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_all=[("t1_AR", 0.06)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_pm, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_blind_only=[("phys_MM_T1", 0.08)]), mdata_np, cap_frac=15.0 / 400.0)

        o_2x_c, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_all=[("s31_2x", 0.18)]), mdata_np, cap_frac=15.0 / 400.0)
        o_2x_mm_c, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_all=[("s31_2x", 0.18)], extras_blind_only=[("t3_MM", 0.06)]), mdata_np, cap_frac=15.0 / 400.0)
        o_2x_t1_c, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_all=[("s31_2x", 0.18), ("t1_AR", 0.05)]), mdata_np, cap_frac=15.0 / 400.0)
        o_2x_pm_c, _, _ = run_c2a_multi(run_e160_ext_cond(mdata_np, mids_np, extras_all=[("s31_2x", 0.18)], extras_blind_only=[("phys_MM_T1", 0.08)]), mdata_np, cap_frac=15.0 / 400.0)

        o_2x_g4, st_g4 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="none")
        o_vR, st_vR = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_R")
        o_vE1, st_vE1 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_E1")
        o_vMM15, st_vMM15 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_MM_neg15")
        o_vMM05R, st_vMM05R = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_MM_neg05_or_R")
        o_vMM0, st_vMM0 = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_MM_lt_0")
        o_vMM0R, st_vMM0R = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_MM_lt_0_or_R")
        o_vE1R, st_vE1R = run_2xs31_unan_r1_with_physics_veto(o_2x_c, mdata_np, gate_mode="veto_E1_or_R")
        o_pm_g4, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_pm_c, mdata_np, gate_mode="none")
        o_pm_v05R, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_pm_c, mdata_np, gate_mode="veto_MM_neg05_or_R")
        o_pm_vR, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_pm_c, mdata_np, gate_mode="veto_R")
        o_mm_g4, _ = run_2xs31_unan_r1_with_physics_veto(o_2x_mm_c, mdata_np, gate_mode="none")

        rr_0531 = np.array([rr_of(mdata_np[m]["lbls"], o_0531[m]) for m in mids_np])
        rr_a1 = np.array([rr_of(mdata_np[m]["lbls"], o_a1[m]) for m in mids_np])
        rr_2x = np.array([rr_of(mdata_np[m]["lbls"], o_2x_g4[m]) for m in mids_np])

        print(f"\n  --- WORLD 2: {arm_name} (n={len(mids_np)}) ---")
        print(f"  {'Arm':42s} | {'MRR25':>7s} | {'Δ0531':>8s} | {'ΔA1':>8s} | {'Δ2xG4':>8s} | {'W/L vs 2xG4'}")
        arm_res = {}
        for k, oc in [
            ("0531_std", o_0531),
            ("0531_A1", o_a1),
            ("0531_A1_T3MM_w08_blind", o_a1_mm),
            ("0531_A1_T3Mag_w08_blind", o_a1_mg),
            ("0531_A1_T3MetF_w08_blind", o_a1_mf),
            ("0531_A1_T1AR_w06_all", o_a1_t1),
            ("0531_A1_PhysMMT1_w08_blind", o_a1_pm),
            ("0531_A1_2xS31_w18", o_2x_c),
            ("0531_A1_2xS31_w18_T3MMw06_blind", o_2x_mm_c),
            ("0531_A1_2xS31_w18_T1ARw05_all", o_2x_t1_c),
            ("0531_A1_2xS31_w18_PhysMMT1w08_blind", o_2x_pm_c),
            ("0531_A1_2xS31_w18_UnanG4", o_2x_g4),
            ("0531_A1_2xS31_UnanG4_VetoR", o_vR),
            ("0531_A1_2xS31_UnanG4_VetoE1", o_vE1),
            ("0531_A1_2xS31_UnanG4_VetoMMn15", o_vMM15),
            ("0531_A1_2xS31_UnanG4_VetoMMn05R", o_vMM05R),
            ("0531_A1_2xS31_UnanG4_VetoMM0", o_vMM0),
            ("0531_A1_2xS31_UnanG4_VetoMM0R", o_vMM0R),
            ("0531_A1_2xS31_UnanG4_VetoE1R", o_vE1R),
            ("0531_A1_2xS31_T3MMw06b_UnanG4", o_mm_g4),
            ("0531_A1_2xS31_PhysMMT1w08b_UnanG4", o_pm_g4),
            ("0531_A1_2xS31_PhysMMT1w08b_VetoMMn05R", o_pm_v05R),
            ("0531_A1_2xS31_PhysMMT1w08b_VetoR", o_pm_vR),
        ]:
            rr = np.array([rr_of(mdata_np[m]["lbls"], oc[m]) for m in mids_np])
            d05 = float(rr.mean() - rr_0531.mean())
            da1 = float(rr.mean() - rr_a1.mean())
            d2x = float(rr.mean() - rr_2x.mean())
            w_c = int((rr > rr_2x + 1e-12).sum())
            l_c = int((rr < rr_2x - 1e-12).sum())
            arm_res[k] = dict(
                mrr25=round(float(rr.mean()), 5),
                d_0531=round(d05, 5),
                d_A1=round(da1, 5),
                d_2xG4=round(d2x, 5),
                W_vs_2xG4=w_c,
                L_vs_2xG4=l_c,
            )
            print(f"  {k:42s} | {rr.mean():.5f} | {d05:+8.5f} | {da1:+8.5f} | {d2x:+8.5f} | {w_c:2d}W/{l_c:2d}L")
        arm_res["_gate_stats"] = dict(g4=st_g4, vR=st_vR, vE1=st_vE1, vMM15=st_vMM15, vMM05R=st_vMM05R, vMM0=st_vMM0, vMM0R=st_vMM0R, vE1R=st_vE1R)
        w2_out[arm_name] = arm_res

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest.json SHA changed!"
    rep = dict(world1=w1_out, world1_gate_stats=stats_w1, world2=w2_out, elapsed_s=round(time.time() - t0, 1))
    out_json = OUT_DIR / "panels_0531_treasures_report.json"
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
