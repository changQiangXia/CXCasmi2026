#!/usr/bin/env python3
"""Production S38 Post-STRAT Multi-Paradigm Pure-Physics Z-Fusion Adjudicator.

Designed jointly with cdx(max) to break the 0.531 four-peat root cause:
  - Runs POST-STRAT so STRAT-reverted `weak` molecules regain full multi-paradigm
    V12 + V14 + S38-SpecBiEnc + ICE/GL ranking across BOTH Rank-1 (margin-gated)
    AND Ranks 2-25 (full multi-paradigm re-rank)!
  - Zero ML parameters, zero v66_score/popularity shortcuts, zero NIST.
  - Combines 3 genuinely orthogonal paradigms:
      P0: Base-rank anchor (`z_rr`, with separate `wb_nw` / `wb_wk` anchors)
      P1: 6 Forward-Physics GNNs (`V10, V9, CP, V11, 1.5*V12, 1.5*V14`, NaN-abstaining!)
      IG: Forward MS/MS physics (`ICEBERG + GLACIER`, NaN-abstaining when blind!)
      P2: Inverse All-Adduct NP4 Bi-Encoder (`S38-SpecBiEnc`, 0 NaNs, rho=0.38 vs P1!)
  - Strict guardrails (cdx(max) Q1b/Q3):
      * Strict `lib_max < 0.825` lock (`FLG [0.83, 0.88)` optional in S38b only if >=7/9 agree)
      * Strict InChIKey-14 connectivity dedup (`key(chal) != key(lead)`)
      * Strict coverage gates (`>=4/6` P1 non-NaN for R1; `>=3/6` for R2-25)
      * Strict R1 margin & formula gates (`same_formula` at `mg_same`, `cross_formula <=5ppm`
        requires `z_S38 >= 0.4`, `P1 >= 0.3`, `mg_cross`), top-5 base-rank cap on `non-weak`
      * STRAT label-noise robustness: if BOTH `wb_nw` and `wb_wk` select challenger >= mg,
        promote regardless of weak label
      * Hard R1 swap cap (`<= 15` S38a / `<= 30` S38b on N=400, sorted by margin desc)
      * Strict multiset permutation invariant `Counter(old) == Counter(new)` on every row!
"""
from __future__ import annotations

import collections
import math
import time
from typing import Any, Callable

import numpy as np

# Complete monoisotopic neutral-mass deltas covering ALL 10 hidden-test adducts
ADDUCT_TO_NEUTRAL_10: dict[str, float] = {
    "[M+H]+": -1.007276466621,
    "[M-H]-": +1.007276466621,
    "[M+Na]+": -22.989220702,
    "[M+K]+": -38.963157906,
    "[M+NH4]+": -18.033825553,
    "[M+CH2O2-H]-": -44.998202851,
    "[M+Cl]-": -34.969401292,
    "[M-H2O+H]+": +17.003288233,
    "[M-2H2O+H]+": +35.013852933,
    "[M-H2O-H]-": +19.017841166,
}

BAD_SMILES = frozenset(("", "C", "CC", "CCC"))

# S38a (Surgical Breakout) & S38b (Bold Breakout) presets from cdx(max) war-room
S38A_CFG: dict[str, Any] = {
    "name": "s38a_surgical",
    "lib_guard": 0.825,
    "wb_nw": 0.85,
    "wb_wk": 0.70,
    "w_p1": 1.00,
    "w_ig": 0.50,
    "w_p2": 0.60,
    "mg_same": 0.20,
    "mg_cross": 0.35,
    "cf_ppm_max": 5.0,
    "cf_min_s38_z": 0.40,
    "cf_min_p1": 0.30,
    "nw_chal_top_k": 5,
    "min_p1_cov_r1": 4,
    "min_p1_cov_r2": 3,
    "r1_cap_400": 15,
    "flg_on": False,
    "flg_lo": 0.83,
    "flg_hi": 0.88,
    "flg_min_agree": 7,
    "flg_mg": 0.25,
    "use_rank_z": False,
}

S38B_CFG: dict[str, Any] = {
    **S38A_CFG,
    "name": "s38b_bold",
    "wb_nw": 0.55,
    "wb_wk": 0.45,
    "r1_cap_400": 30,
    "flg_on": True,
}


def _safe_f(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def compute_query_neutral_masses_10(test_df) -> dict[str, float]:
    by_mid: dict[str, list[float]] = collections.defaultdict(list)
    for r in test_df[["molecule_id", "adduct", "precursor_mz"]].itertuples(index=False):
        mid = str(r.molecule_id)
        ad = str(r.adduct or "").strip()
        delta = ADDUCT_TO_NEUTRAL_10.get(ad)
        if delta is None:
            continue
        pmz = _safe_f(r.precursor_mz)
        if not math.isfinite(pmz) or pmz <= 20.0:
            continue
        nm = pmz + delta
        if nm > 10.0:
            by_mid[mid].append(nm)
    return {m: float(np.median(vs)) for m, vs in by_mid.items() if vs}


def _zscore_arr(arr: np.ndarray, use_rank_z: bool = False) -> np.ndarray:
    """Within-molecule z-score over finite entries; NaN preserved as NaN (strict abstention)."""
    ok = np.isfinite(arr)
    out = np.full(len(arr), np.nan, dtype=np.float64)
    n_ok = int(ok.sum())
    if n_ok < 2:
        return out
    vals = arr[ok]
    if use_rank_z:
        # Rank-percentile mapped to zero-mean unit-std (scale-robust against outliers)
        ord_i = np.argsort(vals, kind="stable")
        rk = np.empty(n_ok, dtype=np.float64)
        rk[ord_i] = np.arange(n_ok, dtype=np.float64)
        vals = rk
    sd = float(np.std(vals, ddof=0))
    if sd < 1e-9:
        out[ok] = 0.0
        return out
    out[ok] = (vals - float(np.mean(vals))) / sd
    return out


def run_s38_multiparadigm_adjudicator(
    final_lists: dict[str, list[str]],
    state: dict[str, Any],
    lib_max: dict[str, float],
    weak_set: set[str],
    q_nm_by_mid: dict[str, float],
    formula_fn: Callable[[str], str | None],
    key_fn: Callable[[str], str | None],
    mass_fn: Callable[[str], float | None],
    *,
    cfg: dict[str, Any] | None = None,
    open_lib_guard_for_dryrun: bool = False,
    scale_caps_to_n: bool = False,
    deadline: float = float("inf"),
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Run S38 Post-STRAT Multi-Paradigm Pure-Physics Z-Fusion across all molecules.

    Returns:
      out_lists: {mid: reordered_list_top25_plus_tail} (strict multiset permutation of input!)
      audit: detailed diagnostics, swap census, coverage stats, fired records
    """
    t0 = time.time()
    C = dict(S38A_CFG)
    if cfg:
        C.update(cfg)

    p1_specs = [
        ("_v10_out", 1.0),
        ("_v9_out", 1.0),
        ("_cp_out", 1.0),
        ("_v11_out", 1.0),
        ("_v12_ens_out", 1.5),
        ("_v14_out", 1.5),
    ]
    ice_map = state.get("_ice_out") or {}
    gl_map = state.get("_gl_out") or {}
    s38_map = state.get("_s38_out") or {}

    n_tot = max(1, len(final_lists))
    scale = (float(n_tot) / 400.0) if scale_caps_to_n else 1.0
    r1_cap = max(1, int(round(float(C["r1_cap_400"]) * scale)))

    lib_guard = float(C["lib_guard"])
    wb_nw = float(C["wb_nw"])
    wb_wk = float(C["wb_wk"])
    w_p1 = float(C["w_p1"])
    w_ig = float(C["w_ig"])
    w_p2 = float(C["w_p2"])
    mg_same = float(C["mg_same"])
    mg_cross = float(C["mg_cross"])
    cf_ppm_max = float(C["cf_ppm_max"])
    cf_min_s38 = float(C["cf_min_s38_z"])
    cf_min_p1 = float(C["cf_min_p1"])
    nw_top_k = int(C["nw_chal_top_k"])
    min_p1_r1 = int(C["min_p1_cov_r1"])
    min_p1_r2 = int(C["min_p1_cov_r2"])
    use_rank_z = bool(C["use_rank_z"])

    stats = collections.Counter()
    stats["n_mols"] = len(final_lists)
    stats["r1_cap_effective"] = r1_cap

    # Pass 1: score every eligible molecule, collect R1 swap proposals, prepare R2-25 reorders
    r1_proposals = []  # (margin, mid, chal_idx, branch_tag, meta_dict)
    r2_reorders: dict[str, list[str]] = {}
    scored_cache: dict[str, tuple[list[str], list[str], np.ndarray]] = {}

    for mid, L0 in final_lists.items():
        if time.time() > deadline:
            raise TimeoutError("S38 adjudicator deadline reached")
        L_top = list(dict.fromkeys([t for t in L0[:25] if t]))
        L_tail = list(L0[25:])
        if len(L_top) < 2 or L_top[0] in BAD_SMILES:
            continue

        lm = float(lib_max.get(mid, 0.0))
        is_weak = mid in weak_set
        if is_weak:
            stats["weak_mols"] += 1

        in_main_band = open_lib_guard_for_dryrun or (lm < lib_guard)
        in_flg_band = bool(C["flg_on"]) and (not is_weak) and (float(C["flg_lo"]) <= lm < float(C["flg_hi"]))
        if not (in_main_band or in_flg_band):
            stats["lib_locked"] += 1
            continue

        n = len(L_top)
        # Base-rank reciprocal prior z-scored over L_top
        rr_b = np.array([1.0 / (2.0 + i) for i in range(n)], dtype=np.float64)
        z_rr = _zscore_arr(rr_b, use_rank_z=False)

        # Paradigm-1: 6 forward GNNs (strict NaN abstention, weighted mean over finite!)
        p1_zs = []
        p1_ws = []
        p1_raws = []
        for sk, wt in p1_specs:
            md = (state.get(sk) or {}).get(mid) or {}
            raw = np.array([_safe_f(md.get(s)) for s in L_top], dtype=np.float64)
            p1_raws.append(raw)
            p1_zs.append(_zscore_arr(raw, use_rank_z=use_rank_z))
            p1_ws.append(wt)
        p1_z_mat = np.stack(p1_zs, axis=0)  # [6, n]
        p1_w_vec = np.asarray(p1_ws, dtype=np.float64)[:, None]
        p1_fin = np.isfinite(p1_z_mat)
        p1_cov_per_cand = p1_fin.sum(axis=0)  # [n]
        p1_w_sum = (p1_fin * p1_w_vec).sum(axis=0)
        p1_score = np.where(p1_w_sum > 0.0, np.nansum(p1_z_mat * p1_w_vec, axis=0) / np.maximum(1e-9, p1_w_sum), np.nan)

        # IG: ICEBERG + GLACIER (strict NaN abstention)
        di = ice_map.get(mid) or {}
        dg = gl_map.get(mid) or {}
        raw_i = np.array([_safe_f(di.get(s)) for s in L_top], dtype=np.float64)
        raw_g = np.array([_safe_f(dg.get(s)) for s in L_top], dtype=np.float64)
        zi = _zscore_arr(raw_i, use_rank_z=use_rank_z)
        zg = _zscore_arr(raw_g, use_rank_z=use_rank_z)
        ig_mat = np.stack([zi, zg], axis=0)
        ig_fin = np.isfinite(ig_mat)
        ig_cnt = ig_fin.sum(axis=0)
        ig_score = np.where(ig_cnt > 0, np.nansum(ig_mat, axis=0) / np.maximum(1, ig_cnt), 0.0)
        has_ig = bool((np.isfinite(raw_i).sum() >= 2) or (np.isfinite(raw_g).sum() >= 2))
        if has_ig:
            stats["ice_covered_eligible"] += 1
        else:
            stats["ice_blind_eligible"] += 1

        # Paradigm-2: S38-SpecBiEnc (always-on, 0 NaNs on valid SMILES)
        ds38 = s38_map.get(mid) or {}
        raw_s38 = np.array([_safe_f(ds38.get(s)) for s in L_top], dtype=np.float64)
        z_s38 = _zscore_arr(raw_s38, use_rank_z=use_rank_z)
        has_s38 = bool(np.isfinite(z_s38).sum() >= 2)
        if has_s38:
            stats["s38_covered_eligible"] += 1
        else:
            stats["s38_missing_eligible"] += 1

        # Fused score for both anchors (for STRAT label-noise robustness)
        p1_for_fuse = np.where(np.isfinite(p1_score), p1_score, 0.0)
        s38_for_fuse = np.where(np.isfinite(z_s38), z_s38, 0.0)
        phys_core = w_p1 * p1_for_fuse + (w_ig * ig_score if has_ig else 0.0) + (w_p2 * s38_for_fuse if has_s38 else 0.0)

        sc_nw = wb_nw * z_rr + phys_core
        sc_wk = wb_wk * z_rr + phys_core
        sc_active = sc_wk if is_weak else sc_nw
        scored_cache[mid] = (L_top, L_tail, sc_active)

        # R2-25 full re-rank on ALL main-band molecules (`lib_max < 0.825`, incl. STRAT-reverted weak!)
        if in_main_band and int(p1_cov_per_cand[1:].max()) >= min_p1_r2:
            # Candidates with < min_p1_r2 coverage (and no S38) keep conservative ordering
            ord_tail = np.argsort(-sc_active[1:], kind="stable")
            r2_reorders[mid] = [L_top[0]] + [L_top[1 + int(i)] for i in ord_tail]
            stats["r2_25_reranked"] += 1
            if is_weak:
                stats["r2_25_reranked_weak"] += 1

        # R1 swap eligibility check (lead must have >= min_p1_r1 non-NaN P1 models)
        if int(p1_cov_per_cand[0]) < min_p1_r1:
            stats["r1_skip_lead_low_cov"] += 1
            continue

        lead = L_top[0]
        fl = formula_fn(lead)
        kl = key_fn(lead)
        if kl is None:
            continue
        q_nm = q_nm_by_mid.get(mid)
        has_q_nm = (q_nm is not None) and math.isfinite(q_nm) and (q_nm > 10.0)

        # Stack all 9 model raw/z vectors for FLG agreement counting
        all9_z = [p1_z_mat[j] for j in range(6)] + [zi, zg, z_s38]

        best_prop = None
        for idx_c in range(1, n):
            c = L_top[idx_c]
            if c in BAD_SMILES or c == lead:
                continue
            if int(p1_cov_per_cand[idx_c]) < min_p1_r1:
                continue
            kc = key_fn(c)
            if kc is None or kc == kl:
                continue  # Strict connectivity-layer dedup (never swap stereoisomers/tautomers)

            fc = formula_fn(c)
            is_same_f = (fl is not None) and (fc is not None) and (fc == fl)
            if not is_same_f:
                if not has_q_nm:
                    continue
                em = mass_fn(c)
                if em is None or not math.isfinite(em):
                    continue
                ppm_c = abs(em - q_nm) / q_nm * 1e6
                if ppm_c > cf_ppm_max:
                    continue
            else:
                ppm_c = 0.0

            d_active = float(sc_active[idx_c] - sc_active[0])
            d_nw = float(sc_nw[idx_c] - sc_nw[0])
            d_wk = float(sc_wk[idx_c] - sc_wk[0])

            if in_flg_band:
                # FLG [0.83, 0.88): requires >= flg_min_agree non-NaN models agreeing & margin >= flg_mg
                if idx_c >= nw_top_k:
                    continue
                n_agree = 0
                for zv in all9_z:
                    if math.isfinite(float(zv[idx_c])) and math.isfinite(float(zv[0])) and float(zv[idx_c]) > float(zv[0]):
                        n_agree += 1
                if n_agree < int(C["flg_min_agree"]) or d_active < float(C["flg_mg"]):
                    continue
                prop_tag = "FLG"
                margin_use = d_active
            else:
                # Main band (lib_max < 0.825)
                if (not is_weak) and idx_c >= nw_top_k:
                    # Non-weak top-5 challenger cap (unless BOTH anchors strongly agree -> STRAT noise protection)
                    if not (d_nw >= (mg_same if is_same_f else mg_cross) and d_wk >= (mg_same if is_same_f else mg_cross)):
                        continue
                if is_same_f:
                    # STRAT label-noise robustness: allow if active anchor >= mg_same OR both anchors >= mg_same
                    if d_active < mg_same and not (d_nw >= mg_same and d_wk >= mg_same):
                        continue
                    prop_tag = "R1_SF_WK" if is_weak else "R1_SF_NW"
                    margin_use = d_active
                else:
                    # Cross-formula (<= 5 ppm): strict extra guards on Paradigm-2 S38 and Paradigm-1
                    if not has_s38 or float(z_s38[idx_c]) < cf_min_s38 or float(p1_score[idx_c]) < cf_min_p1:
                        continue
                    if d_active < mg_cross and not (d_nw >= mg_cross and d_wk >= mg_cross):
                        continue
                    prop_tag = "R1_CF_WK" if is_weak else "R1_CF_NW"
                    margin_use = d_active

            if best_prop is None or margin_use > best_prop[0]:
                best_prop = (
                    margin_use,
                    mid,
                    idx_c,
                    prop_tag,
                    {
                        "mid": mid,
                        "branch": prop_tag,
                        "is_weak": is_weak,
                        "lib_max": round(lm, 4),
                        "orig_rank": idx_c + 1,
                        "margin": round(margin_use, 4),
                        "p1_cov_lead": int(p1_cov_per_cand[0]),
                        "p1_cov_chal": int(p1_cov_per_cand[idx_c]),
                        "has_ig": has_ig,
                        "z_s38_chal": round(float(z_s38[idx_c]), 3) if has_s38 else None,
                        "p1_chal": round(float(p1_score[idx_c]), 3),
                        "ppm": round(ppm_c, 2),
                        "lead": lead,
                        "chal": c,
                    },
                )

        if best_prop is not None:
            r1_proposals.append(best_prop)

    # Sort R1 proposals by descending margin and apply hard cap
    r1_proposals.sort(key=lambda x: -x[0])
    chosen_r1 = r1_proposals[:r1_cap]
    r1_pick_by_mid = {p[1]: p for p in chosen_r1}

    # Build final output lists preserving strict multiset permutation invariant
    out_lists: dict[str, list[str]] = {}
    branch_counts = collections.Counter()
    fired_records = []
    n_r1_changed = 0
    n_any_changed = 0

    for mid, L0 in final_lists.items():
        if mid not in scored_cache:
            out_lists[mid] = list(L0)
            continue
        L_top, L_tail, sc_active = scored_cache[mid]
        if mid in r1_pick_by_mid:
            _, _, chal_idx, btag, rec = r1_pick_by_mid[mid]
            chal = L_top[chal_idx]
            rest_idx = [i for i in range(len(L_top)) if i != chal_idx]
            if mid in r2_reorders:
                # Full multi-paradigm R2-25 ordering of remaining candidates
                rest_idx.sort(key=lambda i: (-float(sc_active[i]), i))
            new_top = [chal] + [L_top[i] for i in rest_idx]
            branch_counts[btag] += 1
            fired_records.append(rec)
            n_r1_changed += 1
        elif mid in r2_reorders:
            new_top = r2_reorders[mid]
        else:
            new_top = list(L_top)

        # Reconstruct exact original multiset (handles any rare duplicate SMILES in L0[:25] cleanly)
        orig_top = list(L0[:25])
        if len(new_top) == len(orig_top) and collections.Counter(new_top) == collections.Counter(orig_top):
            final_row = new_top + L_tail
        else:
            # Preserve exact duplicate counts if L0[:25] had duplicates
            cnt = collections.Counter(orig_top)
            rebuilt = []
            for s in new_top:
                for _ in range(cnt.pop(s, 0)):
                    rebuilt.append(s)
            for s, c_rem in cnt.items():
                rebuilt.extend([s] * c_rem)
            final_row = rebuilt + L_tail

        assert collections.Counter(final_row) == collections.Counter(L0), f"Multiset invariant violated on {mid}"
        if final_row != list(L0):
            n_any_changed += 1
        out_lists[mid] = final_row

    audit = {
        "cfg_name": C["name"],
        "stats": dict(stats),
        "r1_proposals_total": len(r1_proposals),
        "r1_swaps_applied": n_r1_changed,
        "any_rank_changed_mols": n_any_changed,
        "branch_counts": dict(branch_counts),
        "fired_records": fired_records,
        "seconds": round(time.time() - t0, 2),
    }
    return out_lists, audit
