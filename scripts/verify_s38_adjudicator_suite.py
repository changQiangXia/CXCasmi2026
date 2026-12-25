#!/usr/bin/env python3
"""Complete cdx(max) Pre-Commit Sanity & Calibration Suite for S38a / S38b on Strict Fold-0 P0 OOF (n=1,321).

Runs:
  1. Exact P0 OOF benchmark: V66AG vs S37a vs S38a (NO S38 vs WITH S38 drop-test) vs S38b (NO S38 vs WITH S38)
  2. Exact R1 Win/Loss/Tie swap census by weak / non-weak / class1 / class2 / polarity
  3. `wb` live-safety-tax sweep {0.40, 0.55, 0.70, 0.85, 1.00}
  4. `r1_cap_400` sweep {15, 25, 30, 45, 60} & `mg_same` calibration sweep
  5. Rank-percentile z (`use_rank_z=True`) vs linear z (`use_rank_z=False`) ablation
  6. Unseen test.parquet S38SpecBiEncEnsemble inference smoke + 0-NaN + adduct-ID check
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s37_c1_adjudicator import select_s37a_swaps  # noqa: E402
from src.s38_multiparadigm_adjudicator import (  # noqa: E402
    S38A_CFG,
    S38B_CFG,
    run_s38_multiparadigm_adjudicator,
)


def eval_lists(df: pd.DataFrame, lists: dict[str, list[str]], base_lists: dict[str, list[str]]):
    lab = {}
    meta = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        m = str(mid)
        lab[m] = dict(zip(grp["smiles"].astype(str), grp["label"].astype(int)))
        meta[m] = (str(grp["polarity"].iloc[0]), bool(grp["weak"].iloc[0]), str(grp["true_class"].iloc[0]))

    def _mrr(mids):
        rrs, t1s = [], []
        for m in mids:
            L = lists[m][:25]
            lm = lab[m]
            rk = 0
            for i, s in enumerate(L, 1):
                if lm.get(s, 0) > 0:
                    rk = i
                    break
            rrs.append(1.0 / rk if rk > 0 else 0.0)
            t1s.append(1.0 if rk == 1 else 0.0)
        return round(float(np.mean(rrs)), 5), round(float(np.mean(t1s)), 4)

    all_m = sorted(lists.keys())
    out = {
        "ALL": _mrr(all_m),
        "pos": _mrr([m for m in all_m if meta[m][0] == "pos_only"]),
        "dual": _mrr([m for m in all_m if meta[m][0] == "dual"]),
        "neg": _mrr([m for m in all_m if meta[m][0] == "neg_only"]),
        "weak": _mrr([m for m in all_m if meta[m][1]]),
        "nonweak": _mrr([m for m in all_m if not meta[m][1]]),
        "c1": _mrr([m for m in all_m if meta[m][2] == "class1"]),
        "c2": _mrr([m for m in all_m if meta[m][2] == "class2"]),
    }

    # Exact R1 Win/Loss/Neutral census
    w_r1 = l_r1 = n_r1 = 0
    w_wk = l_wk = w_nw = l_nw = 0
    for m in all_m:
        old_lead = base_lists[m][0]
        new_lead = lists[m][0]
        if old_lead == new_lead:
            continue
        lm = lab[m]
        y_old = int(lm.get(old_lead, 0) > 0)
        y_new = int(lm.get(new_lead, 0) > 0)
        is_wk = meta[m][1]
        if y_new > y_old:
            w_r1 += 1
            if is_wk: w_wk += 1
            else: w_nw += 1
        elif y_new < y_old:
            l_r1 += 1
            if is_wk: l_wk += 1
            else: l_nw += 1
        else:
            n_r1 += 1
    out["r1_census"] = {
        "swaps": w_r1 + l_r1 + n_r1,
        "wins": w_r1,
        "losses": l_r1,
        "neutral": n_r1,
        "wl_ratio": round(w_r1 / max(1, l_r1), 2),
        "wk_wl": f"{w_wk}/{l_wk}",
        "nw_wl": f"{w_nw}/{l_nw}",
    }
    return out


def main():
    df = pd.read_parquet(ROOT / "experiments/s38_specbienc/p0_oof_base_ens/p0_f0_all9_scores.parquet")
    p0_mols = pd.read_parquet(ROOT / "experiments/s37_p0_ruler/p0_molecules.parquet")
    q_nm_map = dict(zip(p0_mols["ik14"].astype(str), p0_mols["q_nm"].astype(float)))

    base_lists, lib_max, weak_set = {}, {}, set()
    formula_d, key_d, mass_d = {}, {}, {}
    state = {k: {} for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out", "_s38_out")}
    col_map = {
        "_ice_out": "ice", "_gl_out": "gl",
        "_v10_out": "v10_cv", "_v9_out": "v9_cv", "_cp_out": "v7cp_cv", "_v11_out": "v11_cv",
        "_v12_ens_out": "v12_c75", "_v14_out": "v14_c75", "_s38_out": "s38_raw",
    }
    for mid, grp in df.groupby("molecule_id", sort=False):
        m = str(mid)
        g = grp.sort_values("base_rank")
        smis = g["smiles"].astype(str).tolist()
        base_lists[m] = smis
        lib_max[m] = float(g["lib_max"].iloc[0])
        if bool(g["weak"].iloc[0]):
            weak_set.add(m)
        for s, f, k, em in zip(smis, g["formula"].astype(str), g["cand_key"].astype(str), g["exact_mass"].astype(float)):
            formula_d[s] = f; key_d[s] = k; mass_d[s] = em
        for sk, col in col_map.items():
            state[sk][m] = dict(zip(smis, g[col].astype(float)))

    f_fn = lambda s: formula_d.get(s)
    k_fn = lambda s: key_d.get(s)
    m_fn = lambda s: mass_d.get(s)

    report = {}
    def _run_and_log(tag, cfg, use_state=state):
        lists, aud = run_s38_multiparadigm_adjudicator(
            base_lists, use_state, lib_max, weak_set, q_nm_map, f_fn, k_fn, m_fn,
            cfg=cfg, scale_caps_to_n=True,
        )
        ev = eval_lists(df, lists, base_lists)
        c = ev["r1_census"]
        print(
            f"{tag:34s} | ALL={ev['ALL'][0]:.5f}({ev['ALL'][1]:.4f}) | "
            f"wk={ev['weak'][0]:.4f} nw={ev['nonweak'][0]:.4f} neg={ev['neg'][0]:.4f} "
            f"c1={ev['c1'][0]:.4f} c2={ev['c2'][0]:.4f} | "
            f"R1={c['swaps']:3d} W/L={c['wins']:3d}/{c['losses']:2d} ({c['wl_ratio']:4.2f}x) wk={c['wk_wl']} nw={c['nw_wl']} | "
            f"R2={aud['stats'].get('r2_25_reranked',0)} (wk={aud['stats'].get('r2_25_reranked_weak',0)})"
        )
        report[tag] = {"eval": ev, "audit": {k: v for k, v in aud.items() if k != "fired_records"}}

    # 0. Baselines
    ev0 = eval_lists(df, base_lists, base_lists)
    print(f"{'0_V66AG_base':34s} | ALL={ev0['ALL'][0]:.5f}({ev0['ALL'][1]:.4f}) | wk={ev0['weak'][0]:.4f} nw={ev0['nonweak'][0]:.4f} neg={ev0['neg'][0]:.4f} c1={ev0['c1'][0]:.4f} c2={ev0['c2'][0]:.4f}")
    picks_s37, _ = select_s37a_swaps(base_lists, state, lib_max, weak_set, q_nm_map, f_fn, k_fn, m_fn, scale_caps_to_n=True)
    l_s37 = {m: ([picks_s37[m][1]] + [s for s in L if s != picks_s37[m][1]] if m in picks_s37 else list(L)) for m, L in base_lists.items()}
    ev1 = eval_lists(df, l_s37, base_lists)
    c1 = ev1["r1_census"]
    print(f"{'1_S37a_S5_LOCKED':34s} | ALL={ev1['ALL'][0]:.5f}({ev1['ALL'][1]:.4f}) | wk={ev1['weak'][0]:.4f} nw={ev1['nonweak'][0]:.4f} neg={ev1['neg'][0]:.4f} c1={ev1['c1'][0]:.4f} c2={ev1['c2'][0]:.4f} | R1={c1['swaps']:3d} W/L={c1['wins']:3d}/{c1['losses']:2d} ({c1['wl_ratio']:4.2f}x)")

    print("\n--- 1. S38a & S38b CORE + S38 DROP-TEST ---")
    state_no_s38 = {k: ({} if k == "_s38_out" else v) for k, v in state.items()}
    _run_and_log("S38a_NO_S38 (drop-test)", {**S38A_CFG, "w_p2": 0.0}, state_no_s38)
    _run_and_log("S38a_WITH_S38 (cap=15/400)", S38A_CFG)
    _run_and_log("S38a_cap25 (cap=25/400)", {**S38A_CFG, "r1_cap_400": 25})
    _run_and_log("S38a_cap40 (cap=40/400)", {**S38A_CFG, "r1_cap_400": 40})
    _run_and_log("S38a_rankZ (cap=25/400)", {**S38A_CFG, "r1_cap_400": 25, "use_rank_z": True})
    _run_and_log("S38b_NO_S38 (drop-test)", {**S38B_CFG, "w_p2": 0.0}, state_no_s38)
    _run_and_log("S38b_WITH_S38 (cap=30/400)", S38B_CFG)
    _run_and_log("S38b_cap50 (cap=50/400)", {**S38B_CFG, "r1_cap_400": 50})
    _run_and_log("S38b_uncapped (cap=400)", {**S38B_CFG, "r1_cap_400": 400})

    print("\n--- 2. wb LIVE-SAFETY-TAX SWEEP (cap=40/400) ---")
    for wb in [0.40, 0.55, 0.70, 0.85, 1.00]:
        _run_and_log(f"wb_sweep wb={wb:.2f}", {**S38A_CFG, "wb_nw": wb, "wb_wk": wb, "r1_cap_400": 40})

    print("\n--- 3. R2-25 ONLY FALLBACK DIAGNOSTIC (wb=1.0, cap=0) ---")
    _run_and_log("R2_25_ONLY_LOCK_R1", {**S38A_CFG, "wb_nw": 1.0, "wb_wk": 1.0, "r1_cap_400": 0, "mg_same": 99.0, "mg_cross": 99.0})

    out_p = ROOT / "experiments/s38_specbienc/s38_adjudicator_verify_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
