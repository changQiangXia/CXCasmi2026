#!/usr/bin/env python3
"""Exact 2^n Full-Factorial Ablation, Pairwise Synergy/Antagonism Matrix & Shapley Value Analyzer
strictly anchored on `kozykappa 0.527 (6P)` across `enp231_pop`, `enp231_fpnet`, `cb (120)`, `hard (500)`.

Anti-redundancy & anti-negative-interaction protocol:
  - Evaluates ALL 2^n subsets (empty set = exact 0.527 6P base, plus all 2^n - 1 non-empty combinations)
    under STRICT sum_lam = 1.00 with pre-registered fixed factor weights (no post-hoc tuning!).
  - Computes:
      1. Exact Main Effects: Score({i}) - Score(empty)
      2. Exact Pairwise Interaction I(i, j) = Score({i,j}) - Score({i}) - Score({j}) + Score(empty)
         (>0 = true synergy, <0 = redundancy / negative interference!)
      3. Exact Shapley Value of each factor across all 2^(n-1) coalitions
      4. Coalition win/loss rate: in how many of the 2^(n-1) contexts does adding factor i help vs hurt?
      5. Cross-panel Pareto check (zero-harm filter across enp231_pop, enp231_fpnet, cb, hard, MW>=450, neg).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
CV4_DIR = ROOT / "experiments/cv4_enp231_s22"
CV4_SCORES = CV4_DIR / "scores"
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq, rerank_multi_exact
from scripts.eval_cv4_enp250_and_all_panels import load_enp231_panel_and_specs
from scripts.eval_s20_xphys_fwd_sweep import mrr_by_mid


# Pre-registered fixed factor weight budgets inside STRICT sum_lam = 1.00 (no grid tuning!)
FACTOR_NAMES_5 = ["Fwd_NP", "IsoSet_NP", "D2_NX", "FLARE_120p", "GuardR1"]
FACTOR_W_BUDGET = {
    "Fwd_NP": 0.22,
    "IsoSet_NP": 0.16,
    "D2_NX": 0.18,
    "FLARE_120p": 0.12,
    "GuardR1": 0.0,  # decision-layer gate (not a linear weight)
}


def _col_dict(df: pd.DataFrame, col: str) -> dict[str, dict[str, float | None]]:
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        out[str(mid)] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(g["smiles"].astype(str), g[col])}
    return out


def _zv_sf(d: dict[str, float | None], sf_smis: list[str]) -> np.ndarray | None:
    raw = [d.get(s) for s in sf_smis]
    vs = [v for v in raw if v is not None and math.isfinite(v)]
    if len(vs) < 2:
        return None
    st = float(np.std(vs))
    if st <= 1e-12:
        return None
    mu = float(np.mean(vs))
    return np.array([(float(v) - mu) / st if (v is not None and math.isfinite(v)) else -1e9 for v in raw], dtype=np.float64)


def eval_subset_on_panel(
    df: pd.DataFrame,
    p_ords: list[list[int]],
    jn: dict,
    scorers: dict,
    active: tuple[str, ...],
    has_icegl: bool,
) -> dict:
    act_set = set(active)
    use_gr1 = "GuardR1" in act_set
    # Compute strict sum_lam = 1.00 weights for active ranking factors + 0.527 6P base
    add_w_sum = sum(FACTOR_W_BUDGET[f] for f in active if f != "GuardR1")
    w_6p = max(0.32, 1.0 - add_w_sum)
    # Re-normalize so w_6p + sum(active) == 1.0 exactly
    tot = w_6p + add_w_sum
    w_6p /= tot
    eff_w = {f: FACTOR_W_BUDGET[f] / tot for f in active if f != "GuardR1"}

    ords = []
    r1_m = r1_w = r1_l = 0
    for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
        ms = str(mid)
        smis_all = g["smiles"].astype(str).tolist()
        fms_all = g["formula"].astype(str).tolist()
        lbls = g["label"].to_numpy()
        smis = [smis_all[i] for i in p_ord]
        fms = [fms_all[i] for i in p_ord]

        v10d = jn["v10_cv"].get(ms, {})
        v9d = jn["v9_cv"].get(ms, {})
        cpd = jn["v7cp_cv"].get(ms, {})
        v11d = jn["v11_cv"].get(ms, {})

        if has_icegl:
            id_, gd_ = scorers["ice"].get(ms, {}), scorers["gl"].get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            if hi and hg:
                sdicts, lams = [id_, gd_, v10d, v9d, cpd, v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            elif hi:
                sdicts, lams = [id_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
            elif hg:
                sdicts, lams = [gd_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
            else:
                sdicts, lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]
        else:
            sdicts, lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]

        lams = [x * w_6p for x in lams]

        if "Fwd_NP" in eff_w:
            wf = eff_w["Fwd_NP"]
            if "x20_s2" in scorers and "x20_s3" in scorers:
                sdicts += [scorers["s22_fwd_np"].get(ms, {}), scorers["x20_s2"].get(ms, {}), scorers["x20_s3"].get(ms, {})]
                lams += [0.50 * wf, 0.25 * wf, 0.25 * wf]
            else:
                sdicts += [scorers["s22_fwd_np"].get(ms, {})]
                lams += [wf]

        if "IsoSet_NP" in eff_w:
            wi = eff_w["IsoSet_NP"]
            sdicts += [scorers["s22_iso_set"].get(ms, {}), scorers["s22_iso_indep"].get(ms, {})]
            lams += [0.60 * wi, 0.40 * wi]

        if "D2_NX" in eff_w:
            wd = eff_w["D2_NX"]
            sdicts += [scorers["d2"].get(ms, {}), scorers["dnx"].get(ms, {})]
            lams += [0.65 * wd, 0.35 * wd]

        if "FLARE_120p" in eff_w and "flare1" in scorers:
            wl = eff_w["FLARE_120p"]
            sdicts += [scorers["flare1"].get(ms, {}), scorers["flare2"].get(ms, {})]
            lams += [0.40 * wl, 0.60 * wl]

        if len(smis) > 2:
            rest = rerank_multi_exact(smis[1:], [1.0 / (i + 2) for i in range(len(smis) - 1)], fms[1:], sdicts, lams, min_covered=2)
            local_ord = [0] + [1 + j for j in rest]
        else:
            local_ord = list(range(len(smis)))

        # Guarded Unanimous R1 strictly using whichever paradigms are active in `act_set` (plus 0.527 6P!)
        if use_gr1 and len(local_ord) >= 2:
            fm0 = fms[local_ord[0]]
            sf_pos = [p for p in range(min(10, len(local_ord))) if fms[local_ord[p]] == fm0]
            if len(sf_pos) >= 2:
                sf_smis = [smis[local_ord[p]] for p in sf_pos]
                # Collect independent paradigm z-vectors from active factors + 0.527 6P
                p_vecs = []
                # Paradigm 1: Forward (v10 + active Fwd_NP)
                zv10 = _zv_sf(v10d, sf_smis)
                zv9 = _zv_sf(v9d, sf_smis)
                z_f = None
                if "Fwd_NP" in act_set:
                    zs22 = _zv_sf(scorers["s22_fwd_np"].get(ms, {}), sf_smis)
                    if zs22 is not None and zv10 is not None:
                        z_f = 0.55 * zs22 + 0.45 * zv10
                    elif zs22 is not None:
                        z_f = zs22
                elif zv10 is not None and zv9 is not None:
                    z_f = 0.65 * zv10 + 0.35 * zv9
                if z_f is not None:
                    p_vecs.append(("fwd", z_f))

                # Paradigm 2: Cross-Attention (v11 + active IsoSet_NP)
                zv11 = _zv_sf(v11d, sf_smis)
                z_c = None
                if "IsoSet_NP" in act_set:
                    ziso = _zv_sf(scorers["s22_iso_set"].get(ms, {}), sf_smis)
                    if ziso is not None and zv11 is not None:
                        z_c = 0.65 * ziso + 0.35 * zv11
                    elif ziso is not None:
                        z_c = ziso
                elif zv11 is not None:
                    z_c = zv11
                if z_c is not None:
                    p_vecs.append(("iso", z_c))

                # Paradigm 3: Foundation D2+NX (only if active)
                if "D2_NX" in act_set:
                    zd2 = _zv_sf(scorers["d2"].get(ms, {}), sf_smis)
                    zdnx = _zv_sf(scorers["dnx"].get(ms, {}), sf_smis)
                    if zd2 is not None:
                        p_vecs.append(("d2nx", 0.65 * zd2 + (0.35 * zdnx if zdnx is not None else 0.35 * zd2)))

                # Paradigm 4: FLARE (only if active and present)
                if "FLARE_120p" in act_set and "flare2" in scorers:
                    zfl = _zv_sf(scorers["flare2"].get(ms, {}), sf_smis)
                    if zfl is not None:
                        p_vecs.append(("flare", zfl))

                # Require >=2 independent paradigms unanimously choosing the EXACT same non-R1 challenger
                # with strong lead over R1 (z_gap >= 1.25) and runner-up margin (>= 0.30), plus ICE/GL non-veto!
                if len(p_vecs) >= 2:
                    bests = [int(np.argmax(zv)) for _, zv in p_vecs]
                    b0 = bests[0]
                    if b0 > 0 and all(b == b0 for b in bests):
                        gaps = [float(zv[b0] - zv[0]) for _, zv in p_vecs]
                        margs = [float(np.sort(zv)[::-1][0] - np.sort(zv)[::-1][1]) for _, zv in p_vecs]
                        ok_ig = True
                        if has_icegl:
                            zi = _zv_sf(scorers["ice"].get(ms, {}), sf_smis)
                            zg = _zv_sf(scorers["gl"].get(ms, {}), sf_smis)
                            if zi is not None and float(zi[b0] - zi[0]) <= 0.0:
                                ok_ig = False
                            if zg is not None and float(zg[b0] - zg[0]) <= 0.0:
                                ok_ig = False
                        # Slight threshold relaxation when >=3 independent paradigms agree unanimously!
                        g_req = 1.00 if len(p_vecs) >= 3 else 1.35
                        m_req = 0.25 if len(p_vecs) >= 3 else 0.35
                        if ok_ig and min(gaps) >= g_req and min(margs) >= m_req:
                            win_p = sf_pos[b0]
                            old_r1 = p_ord[local_ord[0]]
                            new_r1 = p_ord[local_ord[win_p]]
                            local_ord = [local_ord[win_p]] + [local_ord[k] for k in range(len(local_ord)) if k != win_p]
                            r1_m += 1
                            if lbls[new_r1] == 1 and lbls[old_r1] == 0:
                                r1_w += 1
                            elif lbls[new_r1] == 0 and lbls[old_r1] == 1:
                                r1_l += 1

        ords.append([p_ord[j] for j in local_ord])

    mm = mrr_by_mid(df, ords)
    res = {
        "mrr": round(float(np.mean(list(mm.values()))), 5),
        "r1_moves": r1_m,
        "r1_W": r1_w,
        "r1_L": r1_l,
    }
    if "polarity_stratum" in df.columns:
        neg = set(df.loc[df["polarity_stratum"].astype(str) == "neg_only", "molecule_id"].astype(str))
        if neg:
            res["neg"] = round(float(np.mean([v for k, v in mm.items() if k in neg])), 5)
    if "exact_mass" in df.columns:
        mw = set(df.loc[(df["label"] == 1) & (df["exact_mass"] >= 450.0), "molecule_id"].astype(str))
        if mw:
            res["mw450"] = round(float(np.mean([v for k, v in mm.items() if k in mw])), 5)
    return res


def analyze_2n_panel(
    panel_label: str,
    df: pd.DataFrame,
    p_ords: list[list[int]],
    jn: dict,
    scorers: dict,
    factors: list[str],
    has_icegl: bool,
) -> dict:
    n = len(factors)
    all_arms = {}
    for mask in range(1 << n):
        active = tuple(factors[i] for i in range(n) if (mask >> i) & 1)
        key = "+".join(active) if active else "BASE_0527_6P"
        all_arms[key] = eval_subset_on_panel(df, p_ords, jn, scorers, active, has_icegl)

    base_mrr = all_arms["BASE_0527_6P"]["mrr"]
    # 1. Main effects
    main_eff = {f: round(all_arms[f]["mrr"] - base_mrr, 5) for f in factors}
    # 2. Pairwise interaction matrix I(i, j) = S({i,j}) - S({i}) - S({j}) + S(empty)
    interactions = {}
    for i in range(n):
        for j in range(i + 1, n):
            fi, fj = factors[i], factors[j]
            s_ij = all_arms[f"{fi}+{fj}"]["mrr"]
            s_i = all_arms[fi]["mrr"]
            s_j = all_arms[fj]["mrr"]
            interactions[f"{fi} x {fj}"] = round(s_ij - s_i - s_j + base_mrr, 5)

    # 3. Exact Shapley values + coalition consistency across ALL 2^(n-1) contexts!
    shapley = {}
    coalition_stats = {}
    fact = [math.factorial(k) for k in range(n + 1)]
    for idx_f, f in enumerate(factors):
        phi = 0.0
        pos_c = zero_c = neg_c = 0
        min_d, max_d = 1e9, -1e9
        for mask in range(1 << n):
            if (mask >> idx_f) & 1:
                continue
            s_sz = bin(mask).count("1")
            w = fact[s_sz] * fact[n - s_sz - 1] / fact[n]
            act_s = tuple(factors[k] for k in range(n) if (mask >> k) & 1)
            act_sf = tuple(factors[k] for k in range(n) if ((mask | (1 << idx_f)) >> k) & 1)
            k_s = "+".join(act_s) if act_s else "BASE_0527_6P"
            k_sf = "+".join(act_sf)
            delta = all_arms[k_sf]["mrr"] - all_arms[k_s]["mrr"]
            phi += w * delta
            if delta > 1e-6:
                pos_c += 1
            elif delta < -1e-6:
                neg_c += 1
            else:
                zero_c += 1
            min_d = min(min_d, delta)
            max_d = max(max_d, delta)
        shapley[f] = round(phi, 5)
        coalition_stats[f] = {
            "shapley": round(phi, 5),
            "main_effect": main_eff[f],
            "pos_zero_neg": f"{pos_c}/{zero_c}/{neg_c}",
            "min_marginal": round(min_d, 5),
            "max_marginal": round(max_d, 5),
        }

    # Sort arms by MRR descending
    ranked = sorted(
        [(k, v["mrr"], round(v["mrr"] - base_mrr, 5), v) for k, v in all_arms.items()],
        key=lambda x: -x[1],
    )
    print(f"\n==================== 2^{n} FACTORIAL: {panel_label} (base={base_mrr:.5f}) ====================", flush=True)
    print("Shapley & Coalition Consistency:", flush=True)
    for f, st in coalition_stats.items():
        print(f"  {f:12s}: Shapley={st['shapley']:+.5f} | Main={st['main_effect']:+.5f} | (+/0/-)={st['pos_zero_neg']:8s} | range=[{st['min_marginal']:+.5f}, {st['max_marginal']:+.5f}]", flush=True)
    print("Pairwise Synergy (>0) / Antagonism (<0):", flush=True)
    for pk, iv in sorted(interactions.items(), key=lambda x: -abs(x[1])):
        tag = "SYNERGY" if iv > 1e-4 else ("ANTAGONISM" if iv < -1e-4 else "additive")
        print(f"  {pk:26s}: I={iv:+.5f} ({tag})", flush=True)
    print("Top 10 Arms + Base + Bottom 3 Arms:", flush=True)
    show = ranked[:10] + [("...", 0.0, 0.0, {})] + ranked[-3:]
    for k, m, d, v in show:
        if k == "...":
            print("  ...", flush=True)
            continue
        extra = {kk: vv for kk, vv in v.items() if kk != "mrr"}
        print(f"  {k:44s}: mrr={m:.5f} ({d:+.5f}) | {extra}", flush=True)

    return {
        "n_factors": n,
        "factors": factors,
        "base_mrr": base_mrr,
        "shapley_and_coalitions": coalition_stats,
        "pairwise_interactions": interactions,
        "arms": all_arms,
    }


def main():
    out = {}

    # 1. SEALED enp231 (ALL 5 FACTORS -> 2^5 = 32 ARMS!)
    enp_df, _ = load_enp231_panel_and_specs()
    jn_enp = {n: _load_score_pq(JN_SCORES / f"enp231_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    sc_enp = {
        "s22_fwd_np": _load_score_pq(CV4_SCORES / "enp231_s22_fwd_np.parquet", "s22_fwd_np"),
        "s22_iso_set": _load_score_pq(CV4_SCORES / "enp231_s22_iso_set.parquet", "s22_iso_set"),
        "s22_iso_indep": _load_score_pq(CV4_SCORES / "enp231_s22_iso_indep.parquet", "s22_iso_indep"),
        "d2": _load_score_pq(CV4_SCORES / "enp231_d2.parquet", "d2"),
        "dnx": _load_score_pq(CV4_SCORES / "enp231_dnx.parquet", "dnx"),
        "flare1": _col_dict(enp_df, "flare1_oof"),
        "flare2": _col_dict(enp_df, "flare2_oof"),
    }
    p_ords_fp = [list(range(len(g))) for _, g in enp_df.groupby("molecule_id", sort=False)]
    p_ords_pop = []
    for _, g in enp_df.groupby("molecule_id", sort=False):
        sc = g["fpnet_score"].to_numpy(dtype=np.float64) + 0.15 * g["log_substances"].fillna(0.0).to_numpy(dtype=np.float64)
        p_ords_pop.append(np.argsort(-sc, kind="mergesort").tolist())

    out["enp231_pop"] = analyze_2n_panel("ENP231_POP (SEALED REAL PLANT)", enp_df, p_ords_pop, jn_enp, sc_enp, FACTOR_NAMES_5, False)
    out["enp231_fpnet"] = analyze_2n_panel("ENP231_FPNET (SEALED NO-PRIOR)", enp_df, p_ords_fp, jn_enp, sc_enp, FACTOR_NAMES_5, False)

    # 2. CB (120, WITH real ICE+GL -> ALL 5 FACTORS -> 2^5 = 32 ARMS!)
    panels = cv3.load_base_panels()
    cb_df = panels["cb"]
    jn_cb = {n: _load_score_pq(JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    sc_cb = {
        "s22_fwd_np": _load_score_pq(CV4_SCORES / "cb_s22_fwd_np.parquet", "s22_fwd_np"),
        "s22_iso_set": _load_score_pq(CV4_SCORES / "cb_s22_iso_set.parquet", "s22_iso_set"),
        "s22_iso_indep": _load_score_pq(CV4_SCORES / "cb_s22_iso_indep.parquet", "s22_iso_indep"),
        "x20_s2": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/cb_fwd.parquet", "xphys_fwd"),
        "x20_s3": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/cb_fwd.parquet", "xphys_fwd"),
        "d2": _load_score_pq(JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll"),
        "dnx": _load_score_pq(JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed"),
        "flare1": _col_dict(cb_df, "rawpeak_flare"),
        "flare2": _col_dict(cb_df, "rawpeak_flare_v2"),
        "ice": _col_dict(cb_df, "ice"),
        "gl": _col_dict(cb_df, "gl"),
    }
    p_ords_cb = cv3.compute_s12b_parent_orders("cb", cb_df)
    out["cb"] = analyze_2n_panel("CB_120 (WITH ICE+GL)", cb_df, p_ords_cb, jn_cb, sc_cb, FACTOR_NAMES_5, True)

    # 3. HARD (500 -> 4 FACTORS without FLARE -> 2^4 = 16 ARMS!)
    hd_df = panels["hard"]
    jn_hd = {n: _load_score_pq(JN_SCORES / f"hard_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    sc_hd = {
        "s22_fwd_np": _load_score_pq(CV4_SCORES / "hard_s22_fwd_np.parquet", "s22_fwd_np"),
        "s22_iso_set": _load_score_pq(CV4_SCORES / "hard_s22_iso_set.parquet", "s22_iso_set"),
        "s22_iso_indep": _load_score_pq(CV4_SCORES / "hard_s22_iso_indep.parquet", "s22_iso_indep"),
        "x20_s2": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/hard_fwd.parquet", "xphys_fwd"),
        "x20_s3": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/hard_fwd.parquet", "xphys_fwd"),
        "d2": _load_score_pq(JN_SCORES / "hard_dreams_d2_ll.parquet", "dreams_d2_ll"),
        "dnx": _load_score_pq(JN_SCORES / "hard_dreams_nx_2seed.parquet", "dreams_nx_2seed"),
    }
    p_ords_hd = cv3.compute_s12b_parent_orders("hard", hd_df)
    factors_4 = ["Fwd_NP", "IsoSet_NP", "D2_NX", "GuardR1"]
    out["hard"] = analyze_2n_panel("HARD_500 (BLIND ISOMERS)", hd_df, p_ords_hd, jn_hd, sc_hd, factors_4, False)

    # 4. Cross-panel Consensus Table over the 16 shared combinations (4 core factors across ALL 4 panels!)
    print("\n==================== CROSS-PANEL CONSENSUS (ALL 16 SHARED COMBINATIONS) ====================", flush=True)
    consensus = []
    for mask in range(1 << 4):
        active = tuple(factors_4[i] for i in range(4) if (mask >> i) & 1)
        k = "+".join(active) if active else "BASE_0527_6P"
        deltas = {
            pn: round(out[pn]["arms"][k]["mrr"] - out[pn]["base_mrr"], 5)
            for pn in ("enp231_pop", "enp231_fpnet", "cb", "hard")
        }
        min_d = min(deltas.values())
        mean_d = round(float(np.mean(list(deltas.values()))), 5)
        n_pos = sum(1 for v in deltas.values() if v > 0)
        n_neg = sum(1 for v in deltas.values() if v < -1e-5)
        r1_w = sum(out[pn]["arms"][k]["r1_W"] for pn in ("enp231_pop", "enp231_fpnet", "cb", "hard"))
        r1_l = sum(out[pn]["arms"][k]["r1_L"] for pn in ("enp231_pop", "enp231_fpnet", "cb", "hard"))
        consensus.append((k, mean_d, min_d, n_pos, n_neg, r1_w, r1_l, deltas))
    consensus.sort(key=lambda x: (x[4] > 0, -x[1]))
    for k, md, mind, np_, nn_, rw, rl, ds in consensus:
        flag = "ZERO-HARM" if nn_ == 0 else f"HARM({nn_})"
        print(f"  {k:34s} | mean={md:+.5f} min={mind:+.5f} | {flag:9s} | R1={rw}W/{rl}L | {ds}", flush=True)

    out["cross_panel_consensus_16"] = [
        {"arm": k, "mean_delta": md, "min_delta": mind, "n_pos": np_, "n_neg": nn_, "r1_W": rw, "r1_L": rl, "deltas": ds}
        for k, md, mind, np_, nn_, rw, rl, ds in consensus
    ]
    (CV4_DIR / "factorial_2n_report.json").write_text(json.dumps(out, indent=2))
    print(f"\nSAVED -> {CV4_DIR / 'factorial_2n_report.json'}", flush=True)


if __name__ == "__main__":
    main()
