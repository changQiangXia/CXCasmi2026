#!/usr/bin/env python3
"""CV4.2 Item 2 — Exact Additive Error-Budget & Gold-Headroom Decomposition.

READ-ONLY on certified `experiments/cv42_ruler/` (zero modifications to CV4.2!).
Writes all outputs cleanly to `experiments/cv42_error_budget/`.

Decomposes `Total Loss = 1.0 - MRR@25_live` via EXACT telescoping identities (`err < 1e-14`) across:
  1. Live 0.527 `gl_fuse.rerank_multi` panels (`cb`, `hard`, `np1500`, `NP246`):
       1 - MRR_live = (1 - R@25)                            [Bucket A: Retrieval / Recall Deficit]
                    + (R@25 - Oracle_SF_Unlock1)            [Bucket D: Cross-Formula Slot Loss (invisible to 6P!)]
                    + (Oracle_SF_Unlock1 - Oracle_SF_Keep1) [Bucket C: Same-Formula KEEP1 Rank-1 Lock Tax]
                    + (Oracle_SF_Keep1 - MRR_live)          [Bucket E: Same-Formula Ranks 2..25 6P Ranking Loss]
  2. Live V66AG Cross-Source Merge/Promotion pipeline (`250` mols x Class-1 / Class-2 / Class-3a):
       1 - MRR_live = A1 (Absent both channels)
                    + A2 (Present in PC/Main, dropped outside Top-25)
                    + B1 (Truth is PC #1, yet UNPROMOTED to Rank-1!)
                    + B2 (Truth in PC Top-25 rank >= 2)
                    + B3 (Truth from Main at rank >= 2)
     Plus C1/C2 collateral hazard & promotion-feature separability audit.
  3. KEEP1 Unlock & Cross-Formula Signal Diagnostics (stratified by observable confidence, ZERO fitting!).
  4. Unconditional Retrieval & Window-Miss Anatomy (`sealed20` 377 groups + `NP250` funnel).
  5. Chemical / Spectral Failure-Slice & Scorer-Oracle Coverage Anatomy (`0/all` unanimous failure ceiling).
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
ASSETS = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
POOL_DIR = ASSETS / "casmi26-v2-pool"
GL_FUSE_PY = DS_ROOT / "ahmedberatozer-casmi26-glacier/gl_fuse.py"
SPEC_META_PQ = ROOT / "remote_outputs/s9_v6_v2/work/spec_meta.parquet"
CV42_DIR = ROOT / "experiments/cv42_ruler"
CV42_SCORES = CV42_DIR / "scores"
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"

OUT_DIR = ROOT / "experiments/cv42_error_budget"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_eval_ruler import (
    _build_arm_25_df,
    _build_main_list_mu15,
    _col_dict,
    _live_0527_rerank_one,
    _rr25,
    _v66ag_merge,
    _v66ag_promote,
    paired_boot,
    structure_clustered_boot,
)


def _znorm_arr(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    mu = float(v[ok].mean())
    sd = float(v[ok].std(ddof=1))
    if not (sd > 1e-12):
        return np.zeros_like(v)
    out = np.zeros_like(v)
    out[ok] = (v[ok] - mu) / sd
    return out


def _eval_telescoping_one(
    smis: list[str],
    fms: list[str],
    lbls: list[int],
    d_list: list[dict],
    l_list: list[float],
    extra_scorers: dict[str, dict],
) -> dict:
    """Compute exact telescoping 4-bucket decomposition + diagnostic rerankers for ONE molecule (Top-25)."""
    n = min(len(smis), 25)
    smis, fms, lbls = smis[:n], fms[:n], lbls[:n]

    # Exact live 0.527 KEEP1=True and KEEP1=False
    ord_k1 = _live_0527_rerank_one(smis, fms, d_list, l_list, keep1=True)
    ord_u = _live_0527_rerank_one(smis, fms, d_list, l_list, keep1=False)

    def _rr_of_ord(order: list[int]) -> tuple[float, int]:
        for rk, idx in enumerate(order[:25], 1):
            if lbls[idx] == 1:
                return 1.0 / rk, rk
        return 0.0, 0

    rr_pre, rk_pre = _rr_of_ord(list(range(n)))
    rr_live, rk_live = _rr_of_ord(ord_k1)
    rr_unlock, rk_unlock = _rr_of_ord(ord_u)

    truth_idxs = [i for i, y in enumerate(lbls) if y == 1]
    has_truth = len(truth_idxs) > 0
    r25 = 1.0 if has_truth else 0.0

    if not has_truth:
        o_sf_unlock = 0.0
        o_sf_keep1 = 0.0
        truth_fm = ""
        r1_fm = fms[0] if n > 0 else ""
        same_fm_as_r1 = False
        fm_group_size = 0
        fm_first_slot = 0
        n_unique_fms = len(set(fms))
        n_same_fm_r1 = sum(1 for f in fms if f == r1_fm) if n > 0 else 0
    else:
        t_idx = truth_idxs[0]
        truth_fm = fms[t_idx]
        r1_fm = fms[0]
        same_fm_as_r1 = (truth_fm == r1_fm)
        # All 1-based slots of ANY truth formula (handles rare multiple truth rows with same/diff formula safely)
        truth_fms = {fms[i] for i in truth_idxs}
        fm_slots = [i + 1 for i in range(n) if fms[i] in truth_fms]
        fm_group_size = len(fm_slots)
        fm_first_slot = fm_slots[0]
        n_unique_fms = len(set(fms))
        n_same_fm_r1 = sum(1 for f in fms if f == r1_fm)

        # Best slot achievable by ANY same-formula slot-preserving reranker with KEEP1=False:
        o_sf_unlock = 1.0 / fm_first_slot
        # Best slot achievable by ANY same-formula slot-preserving reranker with KEEP1=True (slot 1 locked):
        if lbls[0] == 1:
            o_sf_keep1 = 1.0
        else:
            unlocked_slots = [s for s in fm_slots if s >= 2]
            o_sf_keep1 = (1.0 / unlocked_slots[0]) if unlocked_slots else 0.0

    # Assert exact monotonicity & telescoping identity!
    assert r25 + 1e-12 >= o_sf_unlock >= o_sf_keep1 - 1e-12 and o_sf_keep1 + 1e-12 >= rr_live, (
        f"Monotonicity violated: r25={r25}, o_u={o_sf_unlock}, o_k1={o_sf_keep1}, live={rr_live}"
    )

    b_a = 1.0 - r25
    b_d = r25 - o_sf_unlock
    b_c = o_sf_unlock - o_sf_keep1
    b_e = o_sf_keep1 - rr_live
    total_loss = 1.0 - rr_live
    assert abs((b_a + b_d + b_c + b_e) - total_loss) < 1e-12

    # Diagnostic 1: GLOBAL (cross-formula!) 6P z-fusion (no formula fence!)
    # Compare `base + lam * z_6p_global` for both KEEP1=True and KEEP1=False
    base_s = np.array([1.0 / (i + 1) for i in range(n)], dtype=np.float64)
    z_base_all = _znorm_arr(base_s)
    z_6p_all = np.zeros(n, dtype=np.float64)
    sc_top1_votes = []
    any_scorer_sf_r1 = False
    any_scorer_global_r1 = False
    n_scorers_avail = 0
    scorer_r1_hit = {}
    scorer_sf_hit = {}

    for sname, sdict in extra_scorers.items():
        vals = np.array(
            [float(sdict[s]) if (s in sdict and sdict[s] is not None and math.isfinite(float(sdict[s]))) else np.nan for s in smis],
            dtype=np.float64,
        )
        ok = np.isfinite(vals)
        if ok.sum() >= 2:
            n_scorers_avail += 1
            best_g = int(np.nanargmax(vals))
            hit_g = (lbls[best_g] == 1)
            scorer_r1_hit[sname] = hit_g
            if hit_g:
                any_scorer_global_r1 = True
            if has_truth:
                sf_idx = [i for i in range(n) if fms[i] == truth_fm and ok[i]]
                if sf_idx:
                    best_sf = max(sf_idx, key=lambda i: vals[i])
                    hit_sf = (lbls[best_sf] == 1)
                    scorer_sf_hit[sname] = hit_sf
                    if hit_sf:
                        any_scorer_sf_r1 = True
                else:
                    scorer_sf_hit[sname] = False
        else:
            scorer_r1_hit[sname] = False
            scorer_sf_hit[sname] = False

    # Compute global 6P score (exact same weights l_list, z-normalized across ALL Top-25 instead of within-formula)
    n_act_g = 0
    r1_disagree_cnt = 0
    r1_sf_disagree_cnt = 0
    n_6p_sf_members = 0
    r1_fm_idxs = [i for i in range(n) if fms[i] == fms[0]] if n > 0 else []
    for d_, lam_ in zip(d_list, l_list):
        vals = np.array(
            [float(d_[s]) if (s in d_ and d_[s] is not None and math.isfinite(float(d_[s]))) else np.nan for s in smis],
            dtype=np.float64,
        )
        if np.isfinite(vals).sum() >= 2:
            z_6p_all += float(lam_) * _znorm_arr(vals)
            n_act_g += 1
            if int(np.nanargmax(vals)) != 0:
                r1_disagree_cnt += 1
            if len(r1_fm_idxs) >= 2:
                sf_v = [vals[i] for i in r1_fm_idxs]
                if sum(np.isfinite(x) for x in sf_v) >= 2:
                    n_6p_sf_members += 1
                    best_sf_r1 = max((i for i in r1_fm_idxs if np.isfinite(vals[i])), key=lambda i: vals[i])
                    if best_sf_r1 != 0:
                        r1_sf_disagree_cnt += 1

    # Global 6P cross-formula rerank (w=1.0 on z_6p_all, both KEEP1=True & KEEP1=False)
    ord_g_k1 = [0] + sorted(range(1, n), key=lambda i: (-(z_base_all[i] + z_6p_all[i]), i)) if n > 1 else list(range(n))
    ord_g_u = sorted(range(n), key=lambda i: (-(z_base_all[i] + z_6p_all[i]), i))
    rr_g_k1, _ = _rr_of_ord(ord_g_k1)
    rr_g_u, _ = _rr_of_ord(ord_g_u)

    # Pure global 6P (ignoring base rank) & formula-mean 6P rank of truth formula!
    ord_pure_6p = sorted(range(n), key=lambda i: (-z_6p_all[i], i)) if n_act_g > 0 else list(range(n))
    rr_pure_6p, _ = _rr_of_ord(ord_pure_6p)

    # Does global 6P top-1 pick the TRUE FORMULA on cross-formula errors?
    pure_6p_top1_true_fm = bool(has_truth and (fms[ord_pure_6p[0]] == truth_fm))
    # Formula-max 6P score: rank unique formulas by max z_6p_all in each formula
    fm_max_6p = {}
    for i in range(n):
        fm_max_6p[fms[i]] = max(fm_max_6p.get(fms[i], -1e18), float(z_6p_all[i]))
    fm_ranked_6p = sorted(fm_max_6p.keys(), key=lambda f: -fm_max_6p[f])
    fm_rk_6p = (fm_ranked_6p.index(truth_fm) + 1) if (has_truth and truth_fm in fm_ranked_6p) else 0

    return dict(
        n_cands=n,
        has_truth=int(has_truth),
        rr_pre=rr_pre,
        rk_pre=rk_pre,
        rr_live=rr_live,
        rk_live=rk_live,
        rr_unlock=rr_unlock,
        rk_unlock=rk_unlock,
        rr_global6p_k1=rr_g_k1,
        rr_global6p_u=rr_g_u,
        rr_pure6p_global=rr_pure_6p,
        o_sf_unlock=o_sf_unlock,
        o_sf_keep1=o_sf_keep1,
        total_loss=total_loss,
        b_a_recall=b_a,
        b_d_cross_formula=b_d,
        b_c_keep1_sf=b_c,
        b_e_sf_r2_25=b_e,
        same_fm_as_r1=int(same_fm_as_r1),
        fm_group_size=fm_group_size,
        fm_first_slot=fm_first_slot,
        n_unique_fms=n_unique_fms,
        n_same_fm_r1=n_same_fm_r1,
        r1_correct_live=int(rk_live == 1),
        r1_correct_unlock=int(rk_unlock == 1),
        r1_moved_unlock=int(ord_u[0] != 0) if n > 0 else 0,
        r1_sf_disagree_frac=(r1_sf_disagree_cnt / n_6p_sf_members) if n_6p_sf_members > 0 else 0.0,
        r1_global_disagree_frac=(r1_disagree_cnt / n_act_g) if n_act_g > 0 else 0.0,
        any_scorer_sf_r1=int(any_scorer_sf_r1),
        any_scorer_global_r1=int(any_scorer_global_r1),
        pure_6p_top1_true_fm=int(pure_6p_top1_true_fm),
        fm_rk_6p=fm_rk_6p,
        scorer_r1_hit=scorer_r1_hit,
        scorer_sf_hit=scorer_sf_hit,
    )


def run_section1_and_3_and_5_live_0527_panels() -> tuple[dict, pd.DataFrame, list[str]]:
    lines = ["\n==================== SECTION 1: EXACT 4-BUCKET TELESCOPING ERROR BUDGET (LIVE 0.527 `gl_fuse`) ===================="]
    panels = cv3.load_base_panels()
    expected = {"cb": 0.93169, "hard": 0.77617, "np1500": 0.87313, "np246": 0.42716}
    cond_recall = {"cb": False, "hard": True, "np1500": True, "np246": False}

    # Load NP246 CV4.2 certified data
    top100 = pd.read_parquet(CV42_DIR / "np246_top100_enriched_fp32.parquet")
    np246_base = _build_arm_25_df(top100, None)
    np246_v10 = _load_score_pq(CV42_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    np246_v9 = _load_score_pq(CV42_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    np246_v7cp = _load_score_pq(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")
    np246_v11 = _load_score_pq(CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", "v11_cv")
    np_diff = pd.read_parquet(NP_DIR / "panel_difficulty.parquet").set_index("molecule")
    np_pnl = pd.read_parquet(NP_DIR / "panel.parquet").set_index("molecule")

    all_rows = []
    panel_summaries = {}

    # Evaluate cb, hard, np1500
    for pname, has_icegl in [("cb", True), ("hard", False), ("np1500", False)]:
        df = panels[pname]
        p_ords = cv3.compute_s12b_parent_orders(pname, df)
        jn = {n: _load_score_pq(JN_SCORES / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        d2_d = _load_score_pq(JN_SCORES / f"{pname}_dreams_d2_ll.parquet", "dreams_d2_ll")
        dnx_d = _load_score_pq(JN_SCORES / f"{pname}_dreams_nx_2seed.parquet", "dreams_nx_2seed")
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        p_recs = []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            smis_o = g["smiles"].astype(str).tolist()
            fms_o = g["formula"].astype(str).tolist()
            lbls_o = g["label"].to_numpy(dtype=np.int64)
            smis = [smis_o[i] for i in p_ord]
            fms = [fms_o[i] for i in p_ord]
            lbls = [int(lbls_o[i]) for i in p_ord]

            if has_icegl:
                id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
                hi = any(v is not None for v in id_.values())
                hg = any(v is not None for v in gd_.values())
                if hi and hg:
                    d_list, l_list = [id_, gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                elif hi:
                    d_list, l_list = [id_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.34, 0.26, 0.14, 0.14, 0.12]
                elif hg:
                    d_list, l_list = [gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.34, 0.26, 0.14, 0.14, 0.12]
                else:
                    d_list, l_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.48, 0.22, 0.16, 0.14]
            else:
                d_list, l_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.48, 0.22, 0.16, 0.14]

            extra_sc = {
                "v10": jn["v10_cv"].get(ms, {}),
                "v9": jn["v9_cv"].get(ms, {}),
                "v7cp": jn["v7cp_cv"].get(ms, {}),
                "v11": jn["v11_cv"].get(ms, {}),
                "d2": d2_d.get(ms, {}),
                "dnx": dnx_d.get(ms, {}),
            }
            if has_icegl:
                extra_sc["ice"] = ice_d.get(ms, {})
                extra_sc["gl"] = gl_d.get(ms, {})

            rec = _eval_telescoping_one(smis, fms, lbls, d_list, l_list, extra_sc)
            rec["panel"] = pname
            rec["molecule_id"] = ms
            # Observable chemical/spectral attributes (strictly query/candidate metadata)
            rec["lib_max"] = float(g["library_max"].max()) if "library_max" in g.columns else np.nan
            rec["n_spectra"] = int(g["n_spectra"].iloc[0]) if "n_spectra" in g.columns else -1
            rec["query_mass"] = float(g["query_neutral_mass"].iloc[0]) if "query_neutral_mass" in g.columns else float(g["exact_mass"].iloc[0])
            if "polarity_stratum" in g.columns:
                rec["polarity"] = str(g["polarity_stratum"].iloc[0])
            elif "has_pos" in g.columns and "has_neg" in g.columns:
                hp, hn = int(g["has_pos"].iloc[0]), int(g["has_neg"].iloc[0])
                rec["polarity"] = "both" if (hp and hn) else ("pos" if hp else "neg")
            else:
                rec["polarity"] = "unknown"
            rec["in_massspecgym"] = int(g["in_massspecgym"].max()) if "in_massspecgym" in g.columns else -1
            rec["r1_tanimoto_to_true"] = float(g["tanimoto_to_true"].iloc[p_ord[0]]) if "tanimoto_to_true" in g.columns else np.nan
            rec["cand_abs_ppm_r1"] = float(g["cand_abs_ppm_cal"].iloc[p_ord[0]]) if "cand_abs_ppm_cal" in g.columns else np.nan
            # Does cand_abs_ppm_cal favor truth over Rank-1?
            if "cand_abs_ppm_cal" in g.columns and rec["has_truth"]:
                t_i = next(i for i, y in enumerate(lbls) if y == 1)
                rec["cand_abs_ppm_truth"] = float(g["cand_abs_ppm_cal"].iloc[p_ord[t_i]])
            else:
                rec["cand_abs_ppm_truth"] = np.nan
            rec["np_pathway"] = "n/a"
            p_recs.append(rec)
        all_rows.extend(p_recs)

    # Evaluate NP246 (CV4.2 certified)
    np246_recs = []
    for mid, g in np246_base.groupby("molecule_id", sort=True):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
        d_list = [np246_v10.get(ms, {}), np246_v9.get(ms, {}), np246_v7cp.get(ms, {}), np246_v11.get(ms, {})]
        l_list = [0.48, 0.22, 0.16, 0.14]
        d2_m = dict(zip(smis, g["d2_ll_fp32"].to_numpy(dtype=np.float64)))
        dnx_m = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(dtype=np.float64)))
        fp_m = dict(zip(smis, g["fpnet_score"].to_numpy(dtype=np.float64)))
        extra_sc = {
            "v10": np246_v10.get(ms, {}),
            "v9": np246_v9.get(ms, {}),
            "v7cp": np246_v7cp.get(ms, {}),
            "v11": np246_v11.get(ms, {}),
            "d2": d2_m,
            "dnx": dnx_m,
            "fpnet": fp_m,
        }
        rec = _eval_telescoping_one(smis, fms, lbls, d_list, l_list, extra_sc)
        rec["panel"] = "np246"
        rec["molecule_id"] = ms
        rec["lib_max"] = float(g["lib_max_c3"].iloc[0])
        rec["n_spectra"] = int(np_pnl.loc[ms, "n_spectra"]) if ms in np_pnl.index else -1
        rec["query_mass"] = float(np_pnl.loc[ms, "measured_neutral_mass"]) if ms in np_pnl.index else float(g["exact_mass"].iloc[0])
        rec["polarity"] = str(g["polarity"].iloc[0])
        rec["in_massspecgym"] = -1
        rec["r1_tanimoto_to_true"] = np.nan
        rec["cand_abs_ppm_r1"] = np.nan
        rec["cand_abs_ppm_truth"] = np.nan
        rec["np_pathway"] = str(np_diff.loc[ms, "np_pathway"]) if ms in np_diff.index else "unknown"
        np246_recs.append(rec)
    all_rows.extend(np246_recs)

    df_all = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, dict)} for r in all_rows])
    # Verify exact 5-decimal live 0.527 parity on ALL 4 panels!
    for pname in ("cb", "hard", "np1500", "np246"):
        sub = df_all[df_all["panel"] == pname]
        got = float(sub["rr_live"].mean())
        assert abs(got - expected[pname]) < 5e-5, f"{pname} parity fail: {got:.5f} vs {expected[pname]:.5f}"

        tot_l = float(sub["total_loss"].mean())
        ba = float(sub["b_a_recall"].mean())
        bd = float(sub["b_d_cross_formula"].mean())
        bc = float(sub["b_c_keep1_sf"].mean())
        be = float(sub["b_e_sf_r2_25"].mean())
        assert abs((ba + bd + bc + be) - tot_l) < 1e-12

        # Paired bootstraps for key counterfactuals
        pb_unlock = paired_boot(sub["rr_unlock"].to_numpy(), sub["rr_live"].to_numpy())
        pb_glob_k1 = paired_boot(sub["rr_global6p_k1"].to_numpy(), sub["rr_live"].to_numpy())
        pb_glob_u = paired_boot(sub["rr_global6p_u"].to_numpy(), sub["rr_live"].to_numpy())
        pb_pure_g = paired_boot(sub["rr_pure6p_global"].to_numpy(), sub["rr_live"].to_numpy())

        # Sub-counts among Truth in Top-25 & Rank-1 WRONG
        in25 = sub[sub["has_truth"] == 1]
        r1_wrong = in25[in25["r1_correct_live"] == 0]
        r1_wrong_sf = r1_wrong[r1_wrong["same_fm_as_r1"] == 1]
        r1_wrong_cf = r1_wrong[r1_wrong["same_fm_as_r1"] == 0]

        # Scorer oracle stats among R1 wrong
        unanimous_fail_sf = int((r1_wrong_sf["any_scorer_sf_r1"] == 0).sum())
        unanimous_fail_all = int((r1_wrong["any_scorer_global_r1"] == 0).sum())

        # Per-scorer standalone accuracy on Cross-Formula R1 errors & Same-Formula R1 errors
        p_raw = [r for r in all_rows if r["panel"] == pname]
        r1w_cf_raw = [r for r in p_raw if r["has_truth"] == 1 and r["r1_correct_live"] == 0 and r["same_fm_as_r1"] == 0]
        r1w_sf_raw = [r for r in p_raw if r["has_truth"] == 1 and r["r1_correct_live"] == 0 and r["same_fm_as_r1"] == 1]
        sc_names = sorted(p_raw[0]["scorer_r1_hit"].keys())
        scorer_cf_hit = {s: int(sum(r["scorer_r1_hit"].get(s, False) for r in r1w_cf_raw)) for s in sc_names}
        scorer_sf_hit = {s: int(sum(r["scorer_sf_hit"].get(s, False) for r in r1w_sf_raw)) for s in sc_names}

        # Stratified KEEP1=False diagnostics (observable regimes — NO fitting!)
        keep1_strata = {}
        # 1. By lib_max if available
        if sub["lib_max"].notna().any():
            for s_lbl, mask in [
                ("lib_max<0.50", sub["lib_max"] < 0.50),
                ("0.50<=lib_max<0.85", (sub["lib_max"] >= 0.50) & (sub["lib_max"] < 0.85)),
                ("lib_max>=0.85", sub["lib_max"] >= 0.85),
            ]:
                ss = sub[mask]
                if len(ss) > 0:
                    w = int(((ss["rr_unlock"] - ss["rr_live"]) > 1e-12).sum())
                    l = int(((ss["rr_unlock"] - ss["rr_live"]) < -1e-12).sum())
                    r1w = int(((ss["r1_correct_unlock"] == 1) & (ss["r1_correct_live"] == 0)).sum())
                    r1l = int(((ss["r1_correct_unlock"] == 0) & (ss["r1_correct_live"] == 1)).sum())
                    keep1_strata[s_lbl] = dict(
                        n=len(ss),
                        delta=round(float((ss["rr_unlock"] - ss["rr_live"]).mean()), 5),
                        w=w, l=l, r1_w=r1w, r1_l=r1l,
                    )
        # 2. By 6P same-formula R1 disagreement fraction (unanimous vs majority)
        for s_lbl, mask in [
            ("6P_SF_disagree==1.0 (unanimous)", sub["r1_sf_disagree_frac"] >= 0.999),
            ("6P_SF_disagree>=0.75", sub["r1_sf_disagree_frac"] >= 0.75),
            ("6P_SF_disagree<0.75", sub["r1_sf_disagree_frac"] < 0.75),
        ]:
            ss = sub[mask]
            if len(ss) > 0:
                r1w = int(((ss["r1_correct_unlock"] == 1) & (ss["r1_correct_live"] == 0)).sum())
                r1l = int(((ss["r1_correct_unlock"] == 0) & (ss["r1_correct_live"] == 1)).sum())
                keep1_strata[s_lbl] = dict(
                    n=len(ss),
                    delta=round(float((ss["rr_unlock"] - ss["rr_live"]).mean()), 5),
                    r1_moves=int(ss["r1_moved_unlock"].sum()),
                    r1_w=r1w, r1_l=r1l,
                )

        # Slice failure anatomy (polarity, n_spectra, MW bin, isomer group size)
        slices = {}
        for col, bins_fn in [
            ("polarity", lambda s: s["polarity"]),
            ("n_spectra_bin", lambda s: pd.cut(s["n_spectra"], [-2, 0, 1, 4, 10000], labels=["unk", "1", "2-4", "5+"])),
            ("mw_bin", lambda s: pd.cut(s["query_mass"], [0, 300, 500, 700, 1e9], labels=["<300", "300-500", "500-700", ">700"])),
            ("fm_group_bin", lambda s: pd.cut(s["fm_group_size"], [-1, 0, 1, 4, 10, 100], labels=["no_t", "1", "2-4", "5-10", ">10"])),
        ]:
            grp_s = bins_fn(sub).astype(str)
            sl_d = {}
            for k, g_sl in sub.groupby(grp_s, sort=True):
                sl_d[str(k)] = dict(
                    n=int(len(g_sl)),
                    mrr_live=round(float(g_sl["rr_live"].mean()), 5),
                    loss=round(float(g_sl["total_loss"].mean()), 5),
                    b_a=round(float(g_sl["b_a_recall"].mean()), 5),
                    b_d_cf=round(float(g_sl["b_d_cross_formula"].mean()), 5),
                    b_c_k1=round(float(g_sl["b_c_keep1_sf"].mean()), 5),
                    b_e_sf=round(float(g_sl["b_e_sf_r2_25"].mean()), 5),
                )
            slices[col] = sl_d
        if pname == "np246":
            sl_np = {}
            for k, g_sl in sub.groupby("np_pathway", sort=True):
                sl_np[str(k)] = dict(
                    n=int(len(g_sl)),
                    mrr_live=round(float(g_sl["rr_live"].mean()), 5),
                    b_a=round(float(g_sl["b_a_recall"].mean()), 5),
                    b_d_cf=round(float(g_sl["b_d_cross_formula"].mean()), 5),
                    b_c_k1=round(float(g_sl["b_c_keep1_sf"].mean()), 5),
                    b_e_sf=round(float(g_sl["b_e_sf_r2_25"].mean()), 5),
                )
            slices["np_pathway"] = sl_np
        if pname == "hard":
            tani_sub = r1_wrong["r1_tanimoto_to_true"].dropna()
            slices["r1_wrong_tanimoto_quantiles"] = {
                "n": int(len(tani_sub)),
                "p25": round(float(tani_sub.quantile(0.25)), 4),
                "median": round(float(tani_sub.median()), 4),
                "p75": round(float(tani_sub.quantile(0.75)), 4),
                "ge_080": int((tani_sub >= 0.80).sum()),
                "lt_040": int((tani_sub < 0.40).sum()),
            }

        panel_summaries[pname] = dict(
            n=int(len(sub)),
            conditional_recall_panel=cond_recall[pname],
            mrr_pre_6p=round(float(sub["rr_pre"].mean()), 5),
            mrr_live_0527=round(got, 5),
            total_loss=round(tot_l, 5),
            buckets_additive=dict(
                A_recall_loss=round(ba, 5),
                D_cross_formula_slot_loss=round(bd, 5),
                C_same_formula_keep1_lock_loss=round(bc, 5),
                E_same_formula_r2_25_6p_loss=round(be, 5),
            ),
            bucket_shares_pct=dict(
                A_recall_pct=round(100.0 * ba / tot_l, 2) if tot_l > 0 else 0.0,
                D_cross_formula_pct=round(100.0 * bd / tot_l, 2) if tot_l > 0 else 0.0,
                C_keep1_sf_pct=round(100.0 * bc / tot_l, 2) if tot_l > 0 else 0.0,
                E_sf_r2_25_pct=round(100.0 * be / tot_l, 2) if tot_l > 0 else 0.0,
            ),
            oracles=dict(
                R25=round(float(sub["has_truth"].mean()), 5),
                Oracle_SF_Unlock1=round(float(sub["o_sf_unlock"].mean()), 5),
                Oracle_SF_Keep1=round(float(sub["o_sf_keep1"].mean()), 5),
            ),
            r1_error_counts=dict(
                n_in_top25=int(len(in25)),
                n_r1_correct=int((in25["r1_correct_live"] == 1).sum()),
                n_r1_wrong=int(len(r1_wrong)),
                n_r1_wrong_same_formula=int(len(r1_wrong_sf)),
                n_r1_wrong_cross_formula=int(len(r1_wrong_cf)),
                pure6p_top1_true_fm_on_cf_errors=int((r1_wrong_cf["pure_6p_top1_true_fm"] == 1).sum()),
                fm_rk_6p_eq1_on_cf_errors=int((r1_wrong_cf["fm_rk_6p"] == 1).sum()),
                unanimous_fail_sf_r1=unanimous_fail_sf,
                unanimous_fail_global_r1=unanimous_fail_all,
                scorer_global_r1_hits_on_cf_errors=scorer_cf_hit,
                scorer_sf_r1_hits_on_sf_errors=scorer_sf_hit,
            ),
            counterfactuals_vs_live=dict(
                same_formula_KEEP1_false=pb_unlock,
                global_cross_formula_6p_KEEP1_true=pb_glob_k1,
                global_cross_formula_6p_KEEP1_false=pb_glob_u,
                pure_global_6p_no_base=pb_pure_g,
            ),
            keep1_unlock_strata=keep1_strata,
            slices=slices,
        )

        ctag = " [CONDITIONAL R@25=100%]" if cond_recall[pname] else " [UNCONDITIONAL]"
        lines.append(
            f"\n  [{pname.upper()} n={len(sub)}{ctag}] Live 0.527 MRR@25 = {got:.5f} (Pre-6P={sub['rr_pre'].mean():.5f}) | Total Loss = {tot_l:.5f}"
        )
        lines.append(
            f"    Bucket A (Recall Miss)         : {ba:.5f} ({100*ba/tot_l:5.1f}%) | R@25 = {int(sub['has_truth'].sum())}/{len(sub)}"
        )
        lines.append(
            f"    Bucket D (Cross-Formula Slot)  : {bd:.5f} ({100*bd/tot_l:5.1f}%) | Invisible to ALL same-formula 6P! ({len(r1_wrong_cf)} R1-wrong cross-fm mols)"
        )
        lines.append(
            f"    Bucket C (KEEP1 Lock, Same-Fm) : {bc:.5f} ({100*bc/tot_l:5.1f}%) | ({len(r1_wrong_sf)} R1-wrong same-fm mols)"
        )
        lines.append(
            f"    Bucket E (Same-Fm R2..25 6P)   : {be:.5f} ({100*be/tot_l:5.1f}%) | Oracle_SF_Keep1={sub['o_sf_keep1'].mean():.5f} -> Live={got:.5f}"
        )
        lines.append(
            f"    [Diag Counterfactuals vs Live 0.527]"
        )
        lines.append(
            f"      Same-Fm KEEP1=False          : {pb_unlock['mean_a']:.5f} ({pb_unlock['delta']:+.5f} [{pb_unlock['ci95'][0]:+.5f},{pb_unlock['ci95'][1]:+.5f}]) {pb_unlock['w']}W/{pb_unlock['l']}L"
        )
        lines.append(
            f"      GLOBAL 6P (Cross-Fm) KEEP1=T : {pb_glob_k1['mean_a']:.5f} ({pb_glob_k1['delta']:+.5f} [{pb_glob_k1['ci95'][0]:+.5f},{pb_glob_k1['ci95'][1]:+.5f}]) {pb_glob_k1['w']}W/{pb_glob_k1['l']}L"
        )
        lines.append(
            f"      GLOBAL 6P (Cross-Fm) KEEP1=F : {pb_glob_u['mean_a']:.5f} ({pb_glob_u['delta']:+.5f} [{pb_glob_u['ci95'][0]:+.5f},{pb_glob_u['ci95'][1]:+.5f}]) {pb_glob_u['w']}W/{pb_glob_u['l']}L"
        )
        lines.append(
            f"      Pure GLOBAL 6P (no base)     : {pb_pure_g['mean_a']:.5f} ({pb_pure_g['delta']:+.5f} [{pb_pure_g['ci95'][0]:+.5f},{pb_pure_g['ci95'][1]:+.5f}])"
        )
        lines.append(
            f"    [R1-Wrong Anatomy] Same-Fm={len(r1_wrong_sf)} (0/all scorer SF-R1 hits={unanimous_fail_sf}/{len(r1_wrong_sf)}) | "
            f"Cross-Fm={len(r1_wrong_cf)} (6P-max picks TRUE formula on {int((r1_wrong_cf['fm_rk_6p']==1).sum())}/{len(r1_wrong_cf)}! | 0/all global R1={unanimous_fail_all}/{len(r1_wrong)})"
        )
        lines.append(f"      Cross-Fm R1 hits by single scorer : {scorer_cf_hit}")
        lines.append(f"      Same-Fm  R1 hits by single scorer : {scorer_sf_hit}")
        lines.append(f"      KEEP1=False strata                : {keep1_strata}")

    return panel_summaries, df_all, lines


def run_section2_v66ag_cross_source_audit() -> tuple[dict, pd.DataFrame, list[str]]:
    lines = ["\n==================== SECTION 2: LIVE V66AG CROSS-SOURCE MERGE & PROMOTION TAX (250 MOLS x C1/C2/C3a) ===================="]
    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet")
    pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet")
    psig = pd.read_parquet(NP_DIR / "pubchem_signals.parquet")
    pnl = pd.read_parquet(NP_DIR / "panel.parquet").set_index("molecule")
    all_mids = sorted(mc["molecule"].astype(str).unique().tolist())
    assert len(all_mids) == 250

    # Join pubchem_signals onto pubchem_candidates row-aligned (verify exact alignment!)
    assert len(pc) == len(psig) and (pc["molecule"].values == psig["molecule"].values).all() and (pc["tier_row"].values == psig["tier_row"].values).all()
    pc = pc.copy()
    pc["prior_v10"] = psig["prior_v10"].values
    pc["lotus_refs"] = psig["lotus_refs"].values
    pc["pubchemlite_member"] = psig["pubchemlite_member"].values
    pc["same_formula_truth"] = psig["same_formula"].values

    pcl = {}
    best_incl, best_excl = {}, {}
    pc_meta = {}
    for mol, g in pc.groupby("molecule", sort=True, observed=True):
        ms = str(mol)
        fz = g["fpnet_score"].to_numpy(dtype=np.float64)
        sc1 = g["partial_score"].to_numpy(dtype=np.float64)
        pop = g["log_substances"].to_numpy(dtype=np.float32) + g["log_pubmed"].to_numpy(dtype=np.float32)
        inpool = g["in_pool"].to_numpy(dtype=bool)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        sk = g["scorer_key"].astype(str).to_numpy()
        pv10 = g["prior_v10"].to_numpy(dtype=np.float64)
        lotus = g["lotus_refs"].to_numpy(dtype=np.float64)
        pclite = g["pubchemlite_member"].to_numpy(dtype=bool)
        ok = np.isfinite(fz)
        nok = int(ok.sum())
        if nok == 0:
            continue
        m_in = inpool & ok
        m_ex = inpool & (~is_t) & ok
        best_incl[ms] = float(fz[m_in].max()) if m_in.any() else np.nan
        best_excl[ms] = float(fz[m_ex].max()) if m_ex.any() else np.nan

        short = np.where(ok)[0] if 5000 >= nok else np.argpartition(-np.where(ok, sc1, -np.inf), 4999)[:5000]
        short = np.union1d(short[ok[short]], np.argpartition(-np.where(ok, pop, -np.inf), min(200, nok) - 1)[:min(200, nok)])
        f = fz[short].astype(np.float64)
        z = (f - f.mean()) / (f.std() + 1e-9)
        sc = z + 0.25 * pop[short]

        out = {}
        meta_m = {"truth_in_pc_raw": int(is_t.any()), "truth_in_pc_short": int(is_t[short].any())}
        for tag, excl in (("A", inpool), ("B", inpool & ~is_t)):
            order = short[np.argsort(-sc, kind="stable")]
            scs = np.sort(sc)[::-1]
            lst, seen = [], set()
            top_sc, top_sc2, top_pop, top_fz, top_pv10, top_lotus, top_pclite = None, None, 0.0, np.nan, np.nan, 0.0, 0
            truth_pc_rk = 0
            for j, i in enumerate(order):
                kk = sk[i]
                if kk in seen:
                    continue
                seen.add(kk)
                if excl[i]:
                    continue
                if top_sc is None:
                    top_sc = float(scs[j])
                    top_pop = float(pop[i])
                    top_fz = float(fz[i])
                    top_pv10 = float(pv10[i])
                    top_lotus = float(lotus[i])
                    top_pclite = int(pclite[i])
                elif top_sc2 is None:
                    top_sc2 = float(scs[j])
                key_out = ms if is_t[i] else kk
                lst.append(key_out)
                if is_t[i] and truth_pc_rk == 0:
                    truth_pc_rk = len(lst)
                if len(lst) >= 100 and truth_pc_rk > 0:
                    break
            m = ~excl[short]
            fz_top = float(f[m].max()) if m.any() else None
            out[tag] = (lst[:25], fz_top, top_sc, top_pop)
            meta_m[tag] = dict(
                top_sc=top_sc,
                top_sc2=top_sc2,
                pc_margin=(top_sc - top_sc2) if (top_sc is not None and top_sc2 is not None) else np.nan,
                top_pop=top_pop,
                top_fz=top_fz,
                fz_top_max=fz_top if fz_top is not None else np.nan,
                top_pv10=top_pv10,
                top_lotus=top_lotus,
                top_pclite=top_pclite,
                truth_pc_rank=truth_pc_rk,
                truth_is_pc1=int(truth_pc_rk == 1),
            )
        pcl[ms] = out
        pc_meta[ms] = meta_m

    AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    LIB_TAU, REL_TH = 0.9, 600.0
    scenarios = [
        ("Class1_ref_in_other_libs", "reference_in_other_libraries", "A"),
        ("Class2_in_pool_no_ref", "structure_in_pool_no_reference", "A"),
        ("Class3a_removed_from_pool", "structure_removed_from_pool", "B"),
    ]

    diag_rows = []
    for sc_l, sc_val, tag in scenarios:
        sub = mc[mc["scenario"] == sc_val]
        for mol, g in sub.groupby("molecule", sort=True, observed=True):
            ms = str(mol)
            gs = g.sort_values("rank", kind="mergesort")
            lm = float(gs["lib_max"].max())
            main25 = _build_main_list_mu15(gs, mu=0.15, topn=60)
            # Extract main Rank-1 observable properties (after mu=0.15 rerank!)
            r1_key = main25[0] if main25 else ""
            r1_rows = gs[gs["candidate_key"].astype(str) == r1_key]
            r1_pool_row = int(r1_rows["pool_row"].iloc[0]) if len(r1_rows) else -99
            r1_is_gen = int(r1_pool_row < 0)
            r1_score = float(r1_rows["ranker_score"].iloc[0]) if len(r1_rows) else np.nan
            r1_pop = float(r1_rows["popularity"].iloc[0]) if len(r1_rows) else np.nan
            r1_is_truth = int(r1_key == ms)
            # Margin between rank-1 and rank-2 in main raw ranker_score
            top_scores = gs.drop_duplicates("candidate_key")["ranker_score"].to_numpy(dtype=np.float64)
            main_margin = float(top_scores[0] - top_scores[1]) if len(top_scores) >= 2 else np.nan
            truth_in_main_any = int(ms in set(gs["candidate_key"].astype(str)))
            truth_in_main25 = int(ms in set(main25))

            has_pc = (ms in pcl) and bool(pcl[ms][tag][0])
            if (not has_pc) or (lm >= LIB_TAU):
                v19_25 = list(main25)
                prom_s6p5_25 = list(main25)
                prom_early_25 = list(main25)
                rel = np.nan
                top_sc = np.nan
                top_pop = np.nan
                pc_margin = np.nan
                fz_top = np.nan
                bp = np.nan
                truth_pc_rk = pc_meta[ms][tag]["truth_pc_rank"] if ms in pc_meta else 0
                truth_is_pc1 = pc_meta[ms][tag]["truth_is_pc1"] if ms in pc_meta else 0
                top_pv10 = np.nan
                top_lotus = np.nan
                top_pclite = 0
                did_prom = 0
                used_agg = 0
            else:
                lst, fz_top, top_sc, top_pop = pcl[ms][tag]
                bp = best_excl[ms] if tag == "B" else best_incl[ms]
                rel = (fz_top - bp) if (fz_top is not None and np.isfinite(bp)) else 1e9
                slots = AGG if rel > REL_TH else GENTLE
                v19_25 = _v66ag_merge(main25, lst, slots)
                did_prom = int(top_sc > 6.0 and top_pop >= 5.0)
                prom_s6p5_25 = _v66ag_promote(main25, lst, slots) if did_prom else list(v19_25)
                if did_prom:
                    prom_early_25 = _v66ag_promote(main25, lst, slots)
                    used_agg = int(rel > REL_TH)
                else:
                    used_agg = int(top_sc > 5.0 or rel > REL_TH)
                    slots_e = AGG if used_agg else GENTLE
                    prom_early_25 = _v66ag_merge(main25, lst, slots_e)
                pm = pc_meta[ms][tag]
                pc_margin = pm["pc_margin"]
                truth_pc_rk = pm["truth_pc_rank"]
                truth_is_pc1 = pm["truth_is_pc1"]
                top_pv10 = pm["top_pv10"]
                top_lotus = pm["top_lotus"]
                top_pclite = pm["top_pclite"]

            # Also compute what happens if we promote PC#1 unconditionally (when lib_max < 0.9 & has_pc)
            if has_pc and lm < LIB_TAU:
                lst_u = pcl[ms][tag][0]
                prom_all_25 = _v66ag_promote(main25, lst_u, AGG)
            else:
                prom_all_25 = list(main25)

            diag_rows.append(dict(
                scenario=sc_l,
                molecule=ms,
                true_mass=float(pnl.loc[ms, "true_mass"]),
                n_pubchem_window=int(pnl.loc[ms, "n_pubchem_window"]),
                in_coconut=int(pnl.loc[ms, "in_coconut"]),
                lib_max=lm,
                r1_pool_row=r1_pool_row,
                r1_is_gen=r1_is_gen,
                r1_score=r1_score,
                r1_pop=r1_pop,
                r1_is_truth=r1_is_truth,
                main_margin=main_margin,
                truth_in_main_any=truth_in_main_any,
                truth_in_main25=truth_in_main25,
                truth_in_pc_raw=int(pc_meta[ms]["truth_in_pc_raw"]) if ms in pc_meta else 0,
                truth_pc_rank=int(truth_pc_rk),
                truth_is_pc1=int(truth_is_pc1),
                top_sc=float(top_sc) if top_sc is not None else np.nan,
                top_pop=float(top_pop) if top_pop is not None else np.nan,
                pc_margin=float(pc_margin) if pc_margin is not None else np.nan,
                fz_top=float(fz_top) if fz_top is not None else np.nan,
                best_pool_fz=float(bp) if bp is not None else np.nan,
                rel=float(rel) if rel is not None else np.nan,
                top_pv10=float(top_pv10) if top_pv10 is not None else np.nan,
                top_lotus=float(top_lotus) if top_lotus is not None else np.nan,
                top_pclite=int(top_pclite),
                did_prom_s6p5=did_prom,
                rr_premerge=_rr25(main25, ms),
                rr_v19=_rr25(v19_25, ms),
                rr_prom_s6p5=_rr25(prom_s6p5_25, ms),
                rr_early_s5=_rr25(prom_early_25, ms),
                rr_prom_all_pc1=_rr25(prom_all_25, ms),
            ))

    ddf = pd.DataFrame(diag_rows)
    # Parity check against certified CV4.2!
    for sc_l, col, exp in [
        ("Class1_ref_in_other_libs", "rr_prom_s6p5", 0.97960),
        ("Class2_in_pool_no_ref", "rr_prom_s6p5", 0.98824),
        ("Class3a_removed_from_pool", "rr_premerge", 0.36053),
        ("Class3a_removed_from_pool", "rr_v19", 0.51912),
        ("Class3a_removed_from_pool", "rr_prom_s6p5", 0.68079),
        ("Class3a_removed_from_pool", "rr_early_s5", 0.71849),
    ]:
        got = float(ddf[ddf["scenario"] == sc_l][col].mean())
        assert abs(got - exp) < 5e-5, f"V66AG parity fail {sc_l}/{col}: {got:.5f} vs {exp:.5f}"

    res = {"baselines_decomposition": {}, "c3a_9_misses": [], "c3a_unpromoted_pc1_vs_c1_c2": {}, "c1_c2_safe_promotion_headroom": {}}

    # Exact additive decomposition of Class-3a loss for all 3 live baselines
    c3 = ddf[ddf["scenario"] == "Class3a_removed_from_pool"].copy()
    for bcol in ("rr_v19", "rr_prom_s6p5", "rr_early_s5"):
        rr = c3[bcol].to_numpy(dtype=np.float64)
        loss = 1.0 - rr
        # Mutually exclusive exhaustive category for every molecule!
        cat = []
        for row in c3.itertuples(index=False):
            rv = getattr(row, bcol)
            if rv == 0.0:
                if row.truth_in_main_any == 0 and row.truth_in_pc_raw == 0:
                    cat.append("A1_absent_both_channels")
                else:
                    cat.append("A2_in_channel_dropped_out_top25")
            elif rv == 1.0:
                cat.append("HIT_rank1")
            else:
                if row.truth_is_pc1 == 1 and row.lib_max < LIB_TAU:
                    cat.append("B1_unpromoted_PC1_tax")
                elif row.truth_pc_rank >= 2 and row.lib_max < LIB_TAU:
                    cat.append("B2_PC_rank_ge2_tax")
                else:
                    cat.append("B3_main_or_highlib_rank_ge2_tax")
        c3[f"cat_{bcol}"] = cat
        bd = {}
        tot_check = 0.0
        for cname in [
            "A1_absent_both_channels",
            "A2_in_channel_dropped_out_top25",
            "B1_unpromoted_PC1_tax",
            "B2_PC_rank_ge2_tax",
            "B3_main_or_highlib_rank_ge2_tax",
            "HIT_rank1",
        ]:
            m = np.array([c == cname for c in cat], dtype=bool)
            l_val = float(loss[m].sum() / len(c3))
            tot_check += l_val
            bd[cname] = dict(n=int(m.sum()), loss_mrr=round(l_val, 5), share_of_loss_pct=round(100.0 * l_val / loss.mean(), 2) if loss.mean() > 0 else 0.0)
        assert abs(tot_check - float(loss.mean())) < 1e-12
        res["baselines_decomposition"][bcol] = dict(
            c3a_mrr=round(float(rr.mean()), 5),
            total_loss=round(float(loss.mean()), 5),
            buckets=bd,
        )
        lines.append(f"\n  [V66AG Class-3a `{bcol}` MRR={rr.mean():.5f} | Total Loss={loss.mean():.5f}]")
        for cname, info in bd.items():
            if cname == "HIT_rank1":
                lines.append(f"    {cname:34s}: n={info['n']:3d}/250")
            else:
                lines.append(f"    {cname:34s}: n={info['n']:3d}/250 | loss={info['loss_mrr']:.5f} ({info['share_of_loss_pct']:5.1f}% of loss)")

    # Autopsy of ALL 9 Class-3a misses in live_prom_S6p5 (rr_prom_s6p5 == 0)
    m9 = c3[c3["rr_prom_s6p5"] == 0.0]
    lines.append(f"\n  [Autopsy of ALL {len(m9)} Class-3a R@25 Misses in `live_prom_S6p5`]")
    for r in m9.itertuples(index=False):
        reason = (
            f"mass={r.true_mass:.2f} (<150 Da cutoff, n_pc_win=0)"
            if r.truth_in_pc_raw == 0
            else f"lib_max={r.lib_max:.3f} (>={LIB_TAU} bypassed PC!)" if r.lib_max >= LIB_TAU
            else f"truth_pc_rank={r.truth_pc_rank} (outside 5-slot PC budget!)"
        )
        rec_m = dict(molecule=r.molecule, true_mass=round(r.true_mass, 4), lib_max=round(r.lib_max, 4), truth_in_pc_raw=r.truth_in_pc_raw, truth_pc_rank=r.truth_pc_rank, in_coconut=r.in_coconut, reason=reason)
        res["c3a_9_misses"].append(rec_m)
        lines.append(f"    {r.molecule}: {reason}")

    # Separability audit: Class-3a Unpromoted PC#1 Truths vs Class-2 (lib<0.9) vs Class-1 (lib<0.9)
    c1 = ddf[ddf["scenario"] == "Class1_ref_in_other_libs"]
    c2 = ddf[ddf["scenario"] == "Class2_in_pool_no_ref"]
    c3_unprom = c3[(c3["rr_prom_s6p5"] > 0.0) & (c3["rr_prom_s6p5"] < 1.0) & (c3["truth_is_pc1"] == 1) & (c3["lib_max"] < LIB_TAU)]
    c2_hazard = c2[(c2["lib_max"] < LIB_TAU) & (c2["top_sc"].notna())]
    c1_hazard = c1[(c1["lib_max"] < LIB_TAU) & (c1["top_sc"].notna())]

    lines.append(
        f"\n  [Cross-Source Promotion Separability Audit: C3a Unpromoted PC#1 Truths (n={len(c3_unprom)}) vs C2 hazard (n={len(c2_hazard)}) vs C1 hazard (n={len(c1_hazard)})]"
    )
    for feat in ("top_sc", "top_pop", "rel", "pc_margin", "r1_score", "main_margin", "r1_is_gen", "r1_pop", "top_pv10", "top_lotus", "top_pclite"):
        row_s = {}
        for gname, gdf in [("C3a_unprom_PC1", c3_unprom), ("C2_lib_lt09", c2_hazard), ("C1_lib_lt09", c1_hazard)]:
            v = gdf[feat].dropna()
            row_s[gname] = dict(
                n=int(len(v)),
                p10=round(float(v.quantile(0.10)), 3) if len(v) else None,
                med=round(float(v.median()), 3) if len(v) else None,
                p90=round(float(v.quantile(0.90)), 3) if len(v) else None,
                mean=round(float(v.mean()), 3) if len(v) else None,
            )
        res["c3a_unpromoted_pc1_vs_c1_c2"][feat] = row_s
        lines.append(
            f"    {feat:14s} | C3a_unprom med={row_s['C3a_unprom_PC1']['med']} [p10={row_s['C3a_unprom_PC1']['p10']}, p90={row_s['C3a_unprom_PC1']['p90']}] "
            f"| C2 med={row_s['C2_lib_lt09']['med']} [p90={row_s['C2_lib_lt09']['p90']}] "
            f"| C1 med={row_s['C1_lib_lt09']['med']} [p90={row_s['C1_lib_lt09']['p90']}]"
        )

    # Check EXACT Class-2 vs Class-3a Rank-1 generated (`pool_row < 0`) prevalence!
    lines.append(
        f"\n  [Main Rank-1 Generated (`pool_row < 0`) Rate] "
        f"C1={int(c1['r1_is_gen'].sum())}/250 | C2={int(c2['r1_is_gen'].sum())}/250 | "
        f"C3a_all={int(c3['r1_is_gen'].sum())}/250 | C3a_unprom_PC1={int(c3_unprom['r1_is_gen'].sum())}/{len(c3_unprom)}"
    )

    # Compute Oracle & Observable-Signal Promotion Headroom (IN-PANEL DIAGNOSTIC ONLY — flagged explicitly!)
    # 1. Theoretical Oracle: promote PC#1 on C3a whenever truth_is_pc1 (C1/C2 untouched)
    c3_oracle_pc1 = np.where((c3["truth_is_pc1"] == 1) & (c3["lib_max"] < LIB_TAU), 1.0, c3["rr_prom_s6p5"])
    c3_oracle_pc1_gain = float(c3_oracle_pc1.mean() - c3["rr_prom_s6p5"].mean())
    c3_oracle_early_gain = float(np.maximum(c3_oracle_pc1, c3["rr_early_s5"]).mean() - c3["rr_early_s5"].mean())
    # 2. Diagnostic check of pure observable feature `r1_is_gen == 1` OR `rel > X` OR `S > X` (strictly zero-C1/C2-harm diagnostic!)
    c2_max_rel = float(c2_hazard["rel"].max()) if len(c2_hazard) else -1e9
    c1_max_rel = float(c1_hazard["rel"].max()) if len(c1_hazard) else -1e9
    c2_max_S = float(c2_hazard["top_sc"].max()) if len(c2_hazard) else -1e9
    c1_max_S = float(c1_hazard["top_sc"].max()) if len(c1_hazard) else -1e9
    c2_max_S_pop5 = float(c2_hazard[c2_hazard["top_pop"] >= 5.0]["top_sc"].max()) if len(c2_hazard[c2_hazard["top_pop"] >= 5.0]) else -1e9
    c1_max_S_pop5 = float(c1_hazard[c1_hazard["top_pop"] >= 5.0]["top_sc"].max()) if len(c1_hazard[c1_hazard["top_pop"] >= 5.0]) else -1e9
    c2_max_S_pop3 = float(c2_hazard[c2_hazard["top_pop"] >= 3.0]["top_sc"].max()) if len(c2_hazard[c2_hazard["top_pop"] >= 3.0]) else -1e9

    # Test single clean observable signal: how much of C3a_unprom_PC1 has rel > max(C1,C2) or S > max(C1,C2) or r1_is_gen?
    n_c3u_rel_above_c12 = int((c3_unprom["rel"] > max(c1_max_rel, c2_max_rel)).sum())
    n_c3u_r1_gen = int((c3_unprom["r1_is_gen"] == 1).sum())
    # Compute exact MRR if promoting when `r1_is_gen == 1` (among lib<0.9) — pure diagnostic!
    def _eval_rule_diag(pred_fn, name: str) -> dict:
        out_r = {}
        e2e_vs_s6p5 = 0.0
        e2e_vs_early = 0.0
        wts = {"Class1_ref_in_other_libs": 0.25, "Class2_in_pool_no_ref": 0.35, "Class3a_removed_from_pool": 0.20}
        for sc_l, sub_s in [("Class1_ref_in_other_libs", c1), ("Class2_in_pool_no_ref", c2), ("Class3a_removed_from_pool", c3)]:
            fire = pred_fn(sub_s) & (sub_s["lib_max"] < LIB_TAU) & (sub_s["top_sc"].notna())
            rr_new = np.where(fire, sub_s["rr_prom_all_pc1"], sub_s["rr_prom_s6p5"])
            rr_new_e = np.where(fire, sub_s["rr_prom_all_pc1"], sub_s["rr_early_s5"])
            d_s6 = float(rr_new.mean() - sub_s["rr_prom_s6p5"].mean())
            d_ea = float(rr_new_e.mean() - sub_s["rr_early_s5"].mean())
            r1_chg = int((fire & (sub_s["did_prom_s6p5"] == 0)).sum())
            disp = int(((sub_s["rr_prom_s6p5"] > 0) & (rr_new == 0)).sum())
            e2e_vs_s6p5 += wts[sc_l] * d_s6
            e2e_vs_early += wts[sc_l] * d_ea
            out_r[sc_l] = dict(mrr_vs_s6p5=round(float(rr_new.mean()), 5), d_s6p5=round(d_s6, 5), d_early=round(d_ea, 5), new_fires=r1_chg, disp=disp)
        out_r["weighted_e2e_vs_s6p5"] = round(e2e_vs_s6p5, 5)
        out_r["weighted_e2e_vs_earlyS5"] = round(e2e_vs_early, 5)
        return out_r

    diag_rules = {
        "Oracle_promote_all_true_PC1_C3a_only": dict(
            c3a_mrr=round(float(c3_oracle_pc1.mean()), 5),
            c3a_gain_vs_s6p5=round(c3_oracle_pc1_gain, 5),
            c3a_gain_vs_earlyS5=round(c3_oracle_early_gain, 5),
            e2e_20pct_vs_s6p5=round(0.20 * c3_oracle_pc1_gain, 5),
            e2e_20pct_vs_earlyS5=round(0.20 * c3_oracle_early_gain, 5),
        ),
        "Diag_rel_gt_150_raw": _eval_rule_diag(lambda s: (s["rel"] > 150.0) | ((s["top_sc"] > 6.0) & (s["top_pop"] >= 5.0)), "rel>150"),
        "Diag_rel_gt_250": _eval_rule_diag(lambda s: (s["rel"] > 250.0) | ((s["top_sc"] > 6.0) & (s["top_pop"] >= 5.0)), "rel>250"),
        "Diag_rel_gt_maxC1C2": _eval_rule_diag(lambda s: (s["rel"] > max(c1_max_rel, c2_max_rel)) | ((s["top_sc"] > 6.0) & (s["top_pop"] >= 5.0)), "rel>maxC1C2"),
        "Diag_r1_is_gen_and_S_gt_4": _eval_rule_diag(lambda s: ((s["r1_is_gen"] == 1) & (s["top_sc"] > 4.0)) | ((s["top_sc"] > 6.0) & (s["top_pop"] >= 5.0)), "gen&S>4"),
        "Diag_S_gt_5_and_rel_gt_0": _eval_rule_diag(lambda s: ((s["top_sc"] > 5.0) & (s["rel"] > 0.0)) | ((s["top_sc"] > 6.0) & (s["top_pop"] >= 5.0)), "S>5&rel>0"),
        "Diag_rel_gt_0_and_pop_ge_3": _eval_rule_diag(lambda s: ((s["rel"] > 0.0) & (s["top_pop"] >= 3.0)) | ((s["top_sc"] > 6.0) & (s["top_pop"] >= 5.0)), "rel>0&pop>=3"),
    }
    res["c1_c2_safe_promotion_headroom"] = dict(
        c1_hazard_max_rel=round(c1_max_rel, 2),
        c2_hazard_max_rel=round(c2_max_rel, 2),
        c1_hazard_max_S=round(c1_max_S, 3),
        c2_hazard_max_S=round(c2_max_S, 3),
        c2_hazard_max_S_pop5=round(c2_max_S_pop5, 3),
        c2_hazard_max_S_pop3=round(c2_max_S_pop3, 3),
        n_c3u_rel_above_c12=n_c3u_rel_above_c12,
        n_c3u_r1_gen=n_c3u_r1_gen,
        in_panel_diagnostic_rules=diag_rules,
    )
    lines.append(
        f"\n  [IN-PANEL DIAGNOSTIC HEADROOM — NOT A TUNED RULE! C1_max_rel={c1_max_rel:.1f}, C2_max_rel={c2_max_rel:.1f}, C2_max_S={c2_max_S:.2f}]"
    )
    lines.append(
        f"    Oracle promote all true PC#1 on C3a : C3a={c3_oracle_pc1.mean():.5f} (vs S6p5: +{c3_oracle_pc1_gain:.5f} => E2E@20% +{0.20*c3_oracle_pc1_gain:.5f} | vs earlyS5: +{c3_oracle_early_gain:.5f} => E2E@20% +{0.20*c3_oracle_early_gain:.5f})"
    )
    for rname, rv in diag_rules.items():
        if rname.startswith("Oracle"):
            continue
        lines.append(
            f"    {rname:28s}: C1_d={rv['Class1_ref_in_other_libs']['d_s6p5']:+.5f}(f={rv['Class1_ref_in_other_libs']['new_fires']}) "
            f"| C2_d={rv['Class2_in_pool_no_ref']['d_s6p5']:+.5f}(f={rv['Class2_in_pool_no_ref']['new_fires']}) "
            f"| C3a={rv['Class3a_removed_from_pool']['mrr_vs_s6p5']:.5f}({rv['Class3a_removed_from_pool']['d_s6p5']:+.5f}) "
            f"| E2E vs S6p5={rv['weighted_e2e_vs_s6p5']:+.5f} | vs earlyS5={rv['weighted_e2e_vs_earlyS5']:+.5f}"
        )

    return res, ddf, lines


def run_section4_retrieval_and_window_misses() -> tuple[dict, pd.DataFrame, list[str]]:
    lines = ["\n==================== SECTION 4: UNCONDITIONAL RETRIEVAL & WINDOW-MISS ANATOMY (`sealed20` + `NP250`) ===================="]
    s20 = pd.read_parquet(CV42_SCORES / "sealed20_fp32_nm_per_group_rr.parquet")
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet")
    sm = pd.read_parquet(SPEC_META_PQ, columns=["sid", "mode", "adduct", "precursor_mz", "precursor_error_ppm", "nm", "lib", "instr", "num_peaks", "n_clean"])

    # Map sid -> pid -> true_mass, formula
    sid_to_row = pool_meta[pool_meta["train_sid"] >= 0].drop_duplicates("train_sid").set_index("train_sid")
    key_to_row = pool_meta.drop_duplicates("key").set_index("key")

    # Decompose sealed20 (377 groups, 240 clusters) for Prod+1D2 and Fusion
    res_s20 = {"overall": {}, "by_domain": {}, "window_misses_22": []}
    for arm in ("Prod+1.0D2", "Fusion: z(Prod+1D2)+0.50z(DNX)"):
        rr = s20[arm].to_numpy(dtype=np.float64)
        in_w = s20["truth_in_window"].to_numpy(dtype=bool)
        tot_l = 1.0 - rr
        b_win = (~in_w).astype(np.float64)
        b_rec = (in_w & (rr == 0.0)).astype(np.float64)
        b_rk = np.where(in_w & (rr > 0.0), 1.0 - rr, 0.0)
        assert np.abs((b_win + b_rec + b_rk) - tot_l).max() < 1e-12
        # Both group-weighted and equal-structure weighted!
        ck = s20["scorer_key"].astype(str).to_numpy()
        g_df = pd.DataFrame(dict(ck=ck, rr=rr, tot=tot_l, bw=b_win, br=b_rec, bk=b_rk))
        eq_df = g_df.groupby("ck").mean()
        res_s20["overall"][arm] = dict(
            grp_mrr=round(float(rr.mean()), 5),
            grp_loss=round(float(tot_l.mean()), 5),
            grp_window_miss=round(float(b_win.mean()), 5),
            grp_inwin_recall_miss=round(float(b_rec.mean()), 5),
            grp_top25_rank_loss=round(float(b_rk.mean()), 5),
            eq_mrr=round(float(eq_df["rr"].mean()), 5),
            eq_loss=round(float(eq_df["tot"].mean()), 5),
            eq_window_miss=round(float(eq_df["bw"].mean()), 5),
            eq_inwin_recall_miss=round(float(eq_df["br"].mean()), 5),
            eq_top25_rank_loss=round(float(eq_df["bk"].mean()), 5),
            n_window_miss=int((~in_w).sum()),
            n_inwin_recall_miss=int((in_w & (rr == 0.0)).sum()),
            n_top25_rank_2_25=int((in_w & (rr > 0.0) & (rr < 1.0)).sum()),
            n_rank1=int((rr == 1.0).sum()),
        )
        lines.append(
            f"  [sealed20 `{arm}`] eq_str={eq_df['rr'].mean():.5f} (loss={eq_df['tot'].mean():.5f}) | "
            f"WinMiss={eq_df['bw'].mean():.5f} ({int((~in_w).sum())}/377) | "
            f"InWin>25={eq_df['br'].mean():.5f} ({int((in_w & (rr==0)).sum())}/377) | "
            f"Top25_Rk2..25={eq_df['bk'].mean():.5f} ({int((in_w & (rr>0) & (rr<1)).sum())}/377) | R1={int((rr==1).sum())}/377"
        )

    for dom, gd in s20.groupby("domain", sort=True):
        rr = gd["Fusion: z(Prod+1D2)+0.50z(DNX)"].to_numpy(dtype=np.float64)
        in_w = gd["truth_in_window"].to_numpy(dtype=bool)
        res_s20["by_domain"][str(dom)] = dict(
            n=int(len(gd)),
            mrr_fusion=round(float(rr.mean()), 5),
            n_win_miss=int((~in_w).sum()),
            n_inwin_gt25=int((in_w & (rr == 0.0)).sum()),
            n_r2_25=int((in_w & (rr > 0.0) & (rr < 1.0)).sum()),
            n_r1=int((rr == 1.0).sum()),
            med_ncands=int(gd["n_cands"].median()),
        )

    # Autopsy of ALL 22 sealed20 window misses!
    misses = s20[s20["truth_in_window"] == 0].copy()
    miss_rows = []
    sm_grp = sm[sm["sid"].isin(set(misses["sid"].astype(int)))].groupby(["sid", "mode"])
    for r in misses.itertuples(index=False):
        sid_v = int(r.sid)
        md_v = int(r.mode)
        if sid_v in sid_to_row.index:
            tm = float(sid_to_row.loc[sid_v, "mass"])
            fm = str(sid_to_row.loc[sid_v, "formula"])
        else:
            tm = float(key_to_row.loc[str(r.scorer_key), "mass"])
            fm = str(key_to_row.loc[str(r.scorer_key), "formula"])
        da_err = float(r.q_nm - tm)
        ppm_err = 1e6 * da_err / tm
        sub_sm = sm_grp.get_group((sid_v, md_v)) if (sid_v, md_v) in sm_grp.groups else pd.DataFrame()
        adducts = ";".join(sorted(set(sub_sm["adduct"].astype(str)))) if len(sub_sm) else ""
        libs = ";".join(sorted(set(sub_sm["lib"].astype(str)))) if len(sub_sm) else ""
        instrs = ";".join(sorted(set(sub_sm["instr"].astype(str)))) if len(sub_sm) else ""
        ap = abs(ppm_err)
        ad = abs(da_err)
        if ap <= 20.0:
            cause = "ppm_10_to_20"
        elif ap <= 50.0:
            cause = "ppm_20_to_50"
        elif ap <= 500.0:
            cause = "ppm_50_to_500"
        elif abs(ad - 1.00335) < 0.05:
            cause = "isotope_13C_1Da"
        else:
            cause = "large_mass_or_adduct_err"
        rec_m = dict(
            domain=str(r.domain), sid=sid_v, mode=md_v, scorer_key=str(r.scorer_key),
            formula=fm, true_mass=round(tm, 5), q_nm=round(float(r.q_nm), 5),
            da_err=round(da_err, 5), ppm_err=round(ppm_err, 2), cause=cause,
            adducts=adducts, libs=libs, instrs=instrs, n_spec=int(len(sub_sm)),
        )
        miss_rows.append(rec_m)
    miss_df = pd.DataFrame(miss_rows)
    cause_cnt = miss_df["cause"].value_counts().to_dict() if len(miss_df) else {}
    res_s20["window_misses_22_causes"] = cause_cnt
    res_s20["window_misses_22"] = miss_rows
    lines.append(f"  [sealed20 22 Window-Miss Causes] {cause_cnt}")
    for r in miss_rows[:25]:
        lines.append(
            f"    dom={r['domain']:5s} sid={r['sid']:6d} mode={r['mode']:+d} ppm={r['ppm_err']:+8.2f} da={r['da_err']:+8.4f} cause={r['cause']:22s} add={r['adducts']} lib={r['libs']}"
        )

    # NP250 Funnel: 250 -> 246 -> 230 (Top-100) -> 197 (Top-25)
    np_id = pd.read_parquet(CV42_DIR / "np250_identity_map.parquet")
    top100 = pd.read_parquet(CV42_DIR / "np246_top100_enriched_fp32.parquet")
    np_diff = pd.read_parquet(NP_DIR / "panel_difficulty.parquet").set_index("molecule")
    np_pnl = pd.read_parquet(NP_DIR / "panel.parquet").set_index("molecule")

    t_rows = top100[top100["is_truth"] == 1].copy()
    t_rows = t_rows.sort_values("fpnet_rank").drop_duplicates("molecule_id")
    # Compute D2 & DNX ranks inside Top-100 for the 33 truths in fpnet_rank 26..100!
    d2_rk_map, dnx_rk_map, s_rk_map = {}, {}, {}
    for mid, g in top100.groupby("molecule_id", sort=True):
        ms = str(mid)
        if not (g["is_truth"] == 1).any():
            continue
        pop = g["log_substances"].to_numpy(dtype=np.float64) + g["log_pubmed"].to_numpy(dtype=np.float64)
        for name_m, col_v, dst in [
            ("d2", g["d2_ll_fp32"].to_numpy(dtype=np.float64), d2_rk_map),
            ("dnx", g["dnx_2seed_fp32"].to_numpy(dtype=np.float64), dnx_rk_map),
            ("fpnet_S", g["fpnet_score_z"].to_numpy(dtype=np.float64) + 0.25 * pop, s_rk_map),
        ]:
            ord_i = np.argsort(-col_v, kind="stable")
            t_pos = next(rk for rk, i in enumerate(ord_i, 1) if int(g["is_truth"].iloc[i]) == 1)
            dst[ms] = t_pos

    r26_100 = t_rows[t_rows["fpnet_rank"] > 25]
    mids_246 = set(np_id[np_id["in_pubchem_candidates"] == 1]["molecule_id"].astype(str))
    mids_top100_t = set(t_rows["molecule_id"].astype(str))
    mids_drop_gt100 = sorted(mids_246 - mids_top100_t)
    mids_miss_pc = sorted(np_id[np_id["in_pubchem_candidates"] == 0]["molecule_id"].astype(str))

    r26_d2_top25 = sum(1 for m in r26_100["molecule_id"].astype(str) if d2_rk_map.get(m, 999) <= 25)
    r26_dnx_top25 = sum(1 for m in r26_100["molecule_id"].astype(str) if dnx_rk_map.get(m, 999) <= 25)
    r26_s_top25 = sum(1 for m in r26_100["molecule_id"].astype(str) if s_rk_map.get(m, 999) <= 25)

    np_funnel = dict(
        total=250,
        missing_pubchem_lt150Da=len(mids_miss_pc),
        in_pubchem_window=len(mids_246),
        dropped_rank_gt100=len(mids_drop_gt100),
        in_top100=len(mids_top100_t),
        dropped_rank_26_to_100=len(r26_100),
        in_fpnet_top25=int((t_rows["fpnet_rank"] <= 25).sum()),
        r26_100_rescued_by_D2_MS2_top25=r26_d2_top25,
        r26_100_rescued_by_DNX_MS2_top25=r26_dnx_top25,
        r26_100_rescued_by_FPNet_plus_025pop_top25=r26_s_top25,
        drop_gt100_median_window=int(np_pnl.loc[mids_drop_gt100, "n_pubchem_window"].median()) if mids_drop_gt100 else 0,
        drop_gt100_median_fpnet_win_rank=int(np_diff.loc[mids_drop_gt100, "fpnet_score_window_rank_min"].median()) if mids_drop_gt100 else 0,
        drop_gt100_in_coconut=int(np_pnl.loc[mids_drop_gt100, "in_coconut"].sum()) if mids_drop_gt100 else 0,
    )
    lines.append(
        f"\n  [NP250 Retrieval Funnel] 250 total -> {len(mids_246)} in PubChem window ({len(mids_miss_pc)} missing ALL <150 Da!) "
        f"-> {len(mids_top100_t)} in FPNet Top-100 ({len(mids_drop_gt100)} dropped >100, med win={np_funnel['drop_gt100_median_window']}, med fpnet_rk={np_funnel['drop_gt100_median_fpnet_win_rank']}) "
        f"-> {np_funnel['in_fpnet_top25']} in FPNet Top-25 ({len(r26_100)} in ranks 26..100)"
    )
    lines.append(
        f"    Of the {len(r26_100)} truths in FPNet ranks 26..100: D2_MS2 puts {r26_d2_top25} in Top-25 | DNX_MS2 puts {r26_dnx_top25} in Top-25 | FPNet+0.25*pop puts {r26_s_top25} in Top-25!"
    )

    return dict(sealed20=res_s20, np250_funnel=np_funnel), miss_df, lines


def main() -> None:
    t0 = time.time()
    p1_res, df_panels, l1 = run_section1_and_3_and_5_live_0527_panels()
    p2_res, df_v66, l2 = run_section2_v66ag_cross_source_audit()
    p4_res, df_s20_miss, l4 = run_section4_retrieval_and_window_misses()

    # Self-Audit Addendum: Model train-overlap + fold asymmetry + PURE-MS2 vs pop separability + frozen_0465 candidate_rel>150!
    d2_sp = pd.read_parquet(ROOT / "experiments/public-intel/d2/cache/split.parquet")
    d2_train_keys = set(d2_sp[d2_sp["fold"] == "train"]["key"].astype(str))
    panels_cv3 = cv3.load_base_panels()
    leakage_audit = {}
    for pname in ("cb", "hard", "np1500"):
        dfp = panels_cv3[pname]
        tk_col = "true_scorer_key" if "true_scorer_key" in dfp.columns else "true_key"
        mols = dfp.groupby("molecule_id").first()
        tks = set(mols[tk_col].astype(str))
        sub = df_panels[df_panels["panel"] == pname].copy()
        sub["fold"] = sub["molecule_id"].map(mols["fold"].to_dict())
        by_f = {}
        for f, g in sub.groupby("fold", sort=True):
            by_f[str(int(f))] = dict(
                n=int(len(g)),
                live=round(float(g["rr_live"].mean()), 5),
                unlock=round(float(g["rr_unlock"].mean()), 5),
                pure6p=round(float(g["rr_pure6p_global"].mean()), 5),
                d_pure6p=round(float(g["rr_pure6p_global"].mean() - g["rr_live"].mean()), 5),
            )
        leakage_audit[pname] = dict(
            n=int(len(tks)),
            in_d2_train=int(len(tks & d2_train_keys)),
            by_fold=by_f,
        )
    np_id = pd.read_parquet(CV42_DIR / "np250_identity_map.parquet")
    np_tks = set(np_id["molecule_id"].astype(str))
    leakage_audit["np250"] = dict(n=int(len(np_tks)), in_d2_train=int(len(np_tks & d2_train_keys)))

    # PURE-MS2 z_margin & exact frozen_0465 `candidate_rel = top_fz - best_pool_fz > 150` audit on V66AG
    pc_raw = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet")
    ms2_z1, ms2_z_margin, cand_rel = {}, {}, {}
    for mol, g in pc_raw.groupby("molecule", sort=True, observed=True):
        ms = str(mol)
        fz = g["fpnet_score"].to_numpy(dtype=np.float64)
        sc1 = g["partial_score"].to_numpy(dtype=np.float64)
        pop = g["log_substances"].to_numpy(dtype=np.float32) + g["log_pubmed"].to_numpy(dtype=np.float32)
        inpool = g["in_pool"].to_numpy(dtype=bool)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        sk = g["scorer_key"].astype(str).to_numpy()
        ok = np.isfinite(fz)
        nok = int(ok.sum())
        if nok == 0:
            continue
        bp_A = float(fz[inpool & ok].max()) if (inpool & ok).any() else np.nan
        bp_B = float(fz[inpool & (~is_t) & ok].max()) if (inpool & (~is_t) & ok).any() else np.nan
        short = np.where(ok)[0] if 5000 >= nok else np.argpartition(-np.where(ok, sc1, -np.inf), 4999)[:5000]
        short = np.union1d(short[ok[short]], np.argpartition(-np.where(ok, pop, -np.inf), min(200, nok) - 1)[:min(200, nok)])
        f = fz[short]
        z = (f - f.mean()) / (f.std() + 1e-9)
        sc = z + 0.25 * pop[short]
        ord_s = short[np.argsort(-sc, kind="stable")]
        ord_z = np.argsort(-z, kind="stable")
        for tag, excl, bp in (("A", inpool, bp_A), ("B", inpool & ~is_t, bp_B)):
            for i in ord_s:
                if not excl[i]:
                    cand_rel[(ms, tag)] = (float(fz[i]) - bp) if np.isfinite(bp) else 1e9
                    break
            top2, seen = [], set()
            for j in ord_z:
                i = short[j]
                kk = sk[i]
                if kk in seen:
                    continue
                seen.add(kk)
                if excl[i]:
                    continue
                top2.append(float(z[j]))
                if len(top2) == 2:
                    break
            if len(top2) == 2:
                ms2_z1[(ms, tag)] = top2[0]
                ms2_z_margin[(ms, tag)] = top2[0] - top2[1]

    df_v66["cand_rel_leader"] = [
        cand_rel.get((m, "B" if s == "Class3a_removed_from_pool" else "A"), np.nan)
        for m, s in zip(df_v66["molecule"], df_v66["scenario"])
    ]
    df_v66["ms2_z1"] = [
        ms2_z1.get((m, "B" if s == "Class3a_removed_from_pool" else "A"), np.nan)
        for m, s in zip(df_v66["molecule"], df_v66["scenario"])
    ]
    df_v66["ms2_z_margin"] = [
        ms2_z_margin.get((m, "B" if s == "Class3a_removed_from_pool" else "A"), np.nan)
        for m, s in zip(df_v66["molecule"], df_v66["scenario"])
    ]

    frozen_crel_audit = {}
    e2e_crel = 0.0
    wts = {"Class1_ref_in_other_libs": 0.25, "Class2_in_pool_no_ref": 0.35, "Class3a_removed_from_pool": 0.20}
    for sc_l in ("Class1_ref_in_other_libs", "Class2_in_pool_no_ref", "Class3a_removed_from_pool"):
        sub = df_v66[df_v66["scenario"] == sc_l]
        fire = (sub["lib_max"] < 0.9) & (sub["cand_rel_leader"].notna()) & (
            (sub["cand_rel_leader"] > 150.0) | ((sub["top_sc"] > 6.0) & (sub["top_pop"] >= 5.0))
        )
        rr_new = np.where(fire, sub["rr_prom_all_pc1"], sub["rr_prom_s6p5"])
        d_m = float(rr_new.mean() - sub["rr_prom_s6p5"].mean())
        e2e_crel += wts[sc_l] * d_m
        frozen_crel_audit[sc_l] = dict(
            cand_rel_gt150_fires=int(((sub["lib_max"] < 0.9) & (sub["cand_rel_leader"] > 150.0)).sum()),
            total_prom=int(fire.sum()),
            mrr_s6p5=round(float(sub["rr_prom_s6p5"].mean()), 5),
            mrr_with_crel150=round(float(rr_new.mean()), 5),
            delta=round(d_m, 5),
            ms2_z_margin_med=round(float(sub[(sub["lib_max"] < 0.9) & sub["ms2_z_margin"].notna()]["ms2_z_margin"].median()), 4),
        )
    frozen_crel_audit["weighted_e2e_delta_vs_s6p5"] = round(e2e_crel, 5)
    c3u_m = df_v66[(df_v66["scenario"] == "Class3a_removed_from_pool") & (df_v66["rr_prom_s6p5"] > 0) & (df_v66["rr_prom_s6p5"] < 1) & (df_v66["truth_is_pc1"] == 1) & (df_v66["lib_max"] < 0.9)]
    frozen_crel_audit["c3a_unprom_ms2_z_margin_med"] = round(float(c3u_m["ms2_z_margin"].median()), 4)

    l5 = [
        "\n==================== SECTION 5: SELF-AUDIT TRAPS (LEAKAGE, SELECTION BIAS & FROZEN_0465 `candidate_rel>150`) ====================",
        f"  [D2_train Overlap] cb={leakage_audit['cb']['in_d2_train']}/120 | hard={leakage_audit['hard']['in_d2_train']}/500 | np1500={leakage_audit['np1500']['in_d2_train']}/1500 | NP250={leakage_audit['np250']['in_d2_train']}/250",
        f"  [hard Pure-6P Fold Asymmetry] fold0={leakage_audit['hard']['by_fold']['0']['d_pure6p']:+.5f} vs fold1={leakage_audit['hard']['by_fold']['1']['d_pure6p']:+.5f}, fold2={leakage_audit['hard']['by_fold']['2']['d_pure6p']:+.5f}, fold3={leakage_audit['hard']['by_fold']['3']['d_pure6p']:+.5f}, fold4={leakage_audit['hard']['by_fold']['4']['d_pure6p']:+.5f}",
        f"  [PURE-MS2 z_margin (NO pop!) on V66AG] C3a_unprom={frozen_crel_audit['c3a_unprom_ms2_z_margin_med']:.4f} vs C2={frozen_crel_audit['Class2_in_pool_no_ref']['ms2_z_margin_med']:.4f} vs C1={frozen_crel_audit['Class1_ref_in_other_libs']['ms2_z_margin_med']:.4f} (ZERO MS2 separation -> pc_margin 1.686 vs 0.156 was pop selection bias!)",
        f"  [frozen_0465:2381 `candidate_rel>150` Audit on V66AG] C1={frozen_crel_audit['Class1_ref_in_other_libs']['delta']:+.5f} (fires={frozen_crel_audit['Class1_ref_in_other_libs']['cand_rel_gt150_fires']}) | C2={frozen_crel_audit['Class2_in_pool_no_ref']['delta']:+.5f} (fires={frozen_crel_audit['Class2_in_pool_no_ref']['cand_rel_gt150_fires']}) | C3a={frozen_crel_audit['Class3a_removed_from_pool']['delta']:+.5f} (fires={frozen_crel_audit['Class3a_removed_from_pool']['cand_rel_gt150_fires']}) | E2E={frozen_crel_audit['weighted_e2e_delta_vs_s6p5']:+.5f}",
    ]

    # Save audit tables & JSON report cleanly under experiments/cv42_error_budget/
    df_panels.to_parquet(OUT_DIR / "live_0527_panels_telescoping_audit.parquet", index=False)
    df_v66.to_parquet(OUT_DIR / "v66ag_250_cross_source_audit.parquet", index=False)
    df_s20_miss.to_parquet(OUT_DIR / "sealed20_22_window_misses.parquet", index=False)

    report = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_s=round(time.time() - t0, 2),
        note="READ-ONLY diagnostic on certified CV4.2 ruler; zero modifications to experiments/cv42_ruler/.",
        section1_3_5_live_0527_panels=p1_res,
        section2_v66ag_cross_source=p2_res,
        section4_retrieval_and_window_misses=p4_res,
        section5_self_audit_traps=dict(leakage_and_fold_asymmetry=leakage_audit, frozen_0465_candidate_rel_and_ms2_margin=frozen_crel_audit),
    )
    (OUT_DIR / "item2_error_budget_report.json").write_text(json.dumps(report, indent=2))

    header = [
        f"CV4.2 ITEM-2 ERROR-BUDGET & GOLD-HEADROOM DECOMPOSITION (elapsed {report['elapsed_s']:.1f}s)",
        "Exact telescoping identities verified (<1e-12) + 5-decimal live 0.527 & V66AG parity verified.",
    ]
    summary_txt = "\n".join(header + l1 + l2 + l4 + l5) + "\n"
    (OUT_DIR / "item2_error_budget_summary.txt").write_text(summary_txt)
    print(summary_txt, flush=True)


if __name__ == "__main__":
    main()
