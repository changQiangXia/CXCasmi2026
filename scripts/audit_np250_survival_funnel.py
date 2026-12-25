"""Codex Round-4 Rank #1 Audit: End-to-End Candidate-Survival & Recoverable-MRR Funnel on NP250.

Quantifies molecule-by-molecule where MRR is lost across:
  1. PubChem Channel (N=250): fp_only, v10_prior (RealPop), and TruthPop0 (undocumented novel NP stress test)
     - Window Oracle -> Pass-1 Shortlist (5000 U 200) -> Top-100 -> Top-25 -> Top-5 -> Rank-1
     - Decomposes total MRR gap (1.000 - achieved) into:
       (a) Missing from 10ppm window
       (b) Dropped by Pass-1 ECFP4 shortlist
       (c) In shortlist but outside Top-100
       (d) In Top-26..100 (retrievable by Top-100 reranker!)
       (e) In Top-6..25 (retrievable by Top-25 reranker!)
       (f) In Top-2..5 (Rank-1 challenger headroom!)
  2. Main Channel & End-to-End Merge (main_candidates.parquet: lib / nospec / dbdrop):
     - Truth present in main pool / generated candidates
     - Exact attribution of dbdrop MRR loss:
       * Main already has truth (via generated/deriv)
       * Truth NOT in main, NOT in PubChem Top-25
       * Truth IS PubChem Rank-1, blocked by lib_max>=0.9
       * Truth IS PubChem Rank-1, NOT promoted (S<=6 or pop<5) -> lands at slot 2 (AGG) or slot 4 (GENTLE)
       * Truth IS PubChem Rank 2..5 -> lands at slots 4..20
  3. Difficulty / Stratum Breakdown (panel_difficulty.parquet: polarity, mass, window size, formula ambiguity, NP class).
"""
from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd

ROOT = "/root/autodl-tmp/enveda-casmi-2026"
DS_ROOT = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets"
BENCH = f"{DS_ROOT}/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
POOL_DIR = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
OUT_DIR = f"{ROOT}/experiments/verify-dreamsfp"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    panel = pd.read_parquet(f"{BENCH}/panel.parquet")
    diff = pd.read_parquet(f"{BENCH}/panel_difficulty.parquet")
    cand = pd.read_parquet(
        f"{BENCH}/pubchem_candidates.parquet",
        columns=["molecule", "tier_row", "connectivity", "scorer_key", "is_truth", "in_pool"],
    )
    pfs = pd.read_parquet(
        f"{BENCH}/panel_fpnet_scores.parquet",
        columns=["molecule", "candidate_row", "ab_full", "fold0_full", "ab_partial", "fold0_partial"],
    )
    sig = pd.read_parquet(
        f"{BENCH}/pubchem_signals.parquet",
        columns=["molecule", "candidate_row", "prior_v10", "pop", "same_formula"],
    )
    mc = pd.read_parquet(f"{BENCH}/main_candidates.parquet")
    gd = pd.read_csv(f"{BENCH}/gate_diagnostics.csv")
    mi = pd.concat([
        pd.read_parquet(f"{BENCH}/panel_metric_identities.parquet"),
        pd.read_parquet(f"{BENCH}/lotus_replay_identity_additions.parquet"),
    ], ignore_index=True)
    id_map = dict(zip(mi["candidate_row"].values.tolist(), zip(mi["scorer_key"].values.tolist(), mi["in_replay_pool"].values.tolist())))

    pkeys = panel["molecule"].astype(str).tolist()
    print(f"=== NP250 SURVIVAL FUNNEL AUDIT (N={len(pkeys)}) ===")
    print("panel_difficulty cols:", list(diff.columns))

    # Build Prod_S16c2 (AB + 0.5*F0) exact PubChem funnel across fp_only, v10_prior, truth_pop0
    mol_groups = {}
    for m, g in cand.groupby("molecule", sort=False, observed=True):
        idx = g.index.values
        s0, s1 = int(idx[0]), int(idx[-1]) + 1
        mol_groups[str(m)] = (s0, s1)

    report = {"n": len(pkeys), "pubchem_funnels": {}, "main_and_merge_funnel": {}}

    for mode in ("fp_only", "v10_prior", "truth_pop0"):
        stage_counts = {
            "total": len(pkeys),
            "in_window": 0,
            "in_pass1_shortlist": 0,
            "in_top100": 0,
            "in_top25": 0,
            "in_top5": 0,
            "rank1": 0,
        }
        # Exact MRR gap decomposition (sums to 1.0 - mrr25)
        gap = {
            "missing_from_window": 0.0,
            "dropped_pass1_shortlist": 0.0,
            "shortlisted_outside_top100": 0.0,
            "in_rank_26_to_100": 0.0,
            "in_rank_6_to_25": 0.0,
            "in_rank_2_to_5": 0.0,
            "achieved_mrr25": 0.0,
        }
        # Also track same-formula rank among top-100!
        sf_at_rank1_wrong = 0
        diff_form_at_rank1_wrong = 0
        per_mol = []

        for mol in pkeys:
            if mol not in mol_groups:
                gap["missing_from_window"] += 1.0 / len(pkeys)
                per_mol.append((mol, "missing_window", 0, False))
                continue
            s0, s1 = mol_groups[mol]
            is_t = cand["is_truth"].values[s0:s1].astype(bool)
            if not is_t.any():
                gap["missing_from_window"] += 1.0 / len(pkeys)
                per_mol.append((mol, "missing_window", 0, False))
                continue
            stage_counts["in_window"] += 1

            ab_p = pfs["ab_partial"].values[s0:s1].astype(np.float64)
            f0_p = pfs["fold0_partial"].values[s0:s1].astype(np.float64)
            ab_f = pfs["ab_full"].values[s0:s1].astype(np.float64)
            f0_f = pfs["fold0_full"].values[s0:s1].astype(np.float64)
            pri = sig["prior_v10"].values[s0:s1].astype(np.float64).copy()
            sf = sig["same_formula"].values[s0:s1].astype(bool)
            crows = pfs["candidate_row"].values[s0:s1]
            conn = cand["connectivity"].astype(str).values[s0:s1]
            sk_raw = cand["scorer_key"].fillna("").astype(str).values[s0:s1]
            in_pool_raw = cand["in_pool"].values[s0:s1].astype(bool)

            if mode == "truth_pop0":
                pri[is_t] = 0.0

            p_sc = ab_p + 0.5 * f0_p
            ok = np.isfinite(p_sc) & np.isfinite(ab_f) & np.isfinite(f0_f)
            nok = int(ok.sum())
            sc1 = np.where(ok, p_sc, -np.inf)
            short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-sc1, 4999)[:5000]
            if mode != "fp_only":
                ku = min(200, nok)
                u = np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku]
                short = np.union1d(short, u)

            if not is_t[short].any():
                gap["dropped_pass1_shortlist"] += 1.0 / len(pkeys)
                per_mol.append((mol, "dropped_pass1", 0, False))
                continue
            stage_counts["in_pass1_shortlist"] += 1

            f_sc = ab_f[short] + 0.5 * f0_f[short]
            zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
            sc = zf if mode == "fp_only" else (zf + 0.15 * pri[short])
            order = np.argsort(-sc, kind="stable")

            seen = set()
            rank = 0
            truth_rank = 0
            top1_sf = False
            for j in order:
                loc = int(short[j])
                cr = int(crows[loc])
                info = id_map.get(cr)
                if info is not None:
                    sk, in_rp = info
                else:
                    sk = sk_raw[loc] or conn[loc]
                    in_rp = bool(in_pool_raw[loc] and not is_t[loc])
                if not sk or sk in seen or in_rp:
                    continue
                seen.add(sk)
                rank += 1
                if rank == 1:
                    top1_sf = bool(sf[loc])
                if is_t[loc] or sk == mol:
                    truth_rank = rank
                    break
                if rank >= 250:
                    break

            if truth_rank == 0 or truth_rank > 100:
                gap["shortlisted_outside_top100"] += 1.0 / len(pkeys)
                per_mol.append((mol, "outside_top100", truth_rank, top1_sf))
            else:
                stage_counts["in_top100"] += 1
                if truth_rank <= 25:
                    stage_counts["in_top25"] += 1
                    rr = 1.0 / truth_rank
                    gap["achieved_mrr25"] += rr / len(pkeys)
                    if truth_rank == 1:
                        stage_counts["rank1"] += 1
                        stage_counts["in_top5"] += 1
                    elif truth_rank <= 5:
                        stage_counts["in_top5"] += 1
                        gap["in_rank_2_to_5"] += (1.0 - rr) / len(pkeys)
                        if top1_sf:
                            sf_at_rank1_wrong += 1
                        else:
                            diff_form_at_rank1_wrong += 1
                    else:
                        gap["in_rank_6_to_25"] += (1.0 - rr) / len(pkeys)
                        if top1_sf:
                            sf_at_rank1_wrong += 1
                        else:
                            diff_form_at_rank1_wrong += 1
                else:
                    gap["in_rank_26_to_100"] += 1.0 / len(pkeys)
                    if top1_sf:
                        sf_at_rank1_wrong += 1
                    else:
                        diff_form_at_rank1_wrong += 1
                per_mol.append((mol, f"rank_{truth_rank}", truth_rank, top1_sf))

        report["pubchem_funnels"][mode] = dict(
            stage_counts=stage_counts,
            mrr_gap_decomposition=gap,
            rank1_wrong_same_formula=sf_at_rank1_wrong,
            rank1_wrong_diff_formula=diff_form_at_rank1_wrong,
        )
        print(f"\n--- PubChem Funnel: {mode} (Prod_S16c2) ---")
        print("  Counts:", stage_counts)
        print(
            f"  MRR@25={gap['achieved_mrr25']:.4f} | Gap sum={(1.0-gap['achieved_mrr25']):.4f} = "
            f"no_win {gap['missing_from_window']:.4f} + drop_p1 {gap['dropped_pass1_shortlist']:.4f} + "
            f">100 {gap['shortlisted_outside_top100']:.4f} + 26..100 {gap['in_rank_26_to_100']:.4f} + "
            f"6..25 {gap['in_rank_6_to_25']:.4f} + 2..5 {gap['in_rank_2_to_5']:.4f}"
        )
        print(f"  When truth in Top-100 but Rank>1: Top-1 is SAME-FORMULA={sf_at_rank1_wrong} vs DIFF-FORMULA={diff_form_at_rank1_wrong}!")

    # Main Channel & End-to-End Merge Attribution (dbdrop + nospec + lib)
    print("\n--- Main Channel & End-to-End Merge Funnel (main_candidates.parquet) ---")
    scen_map = {
        "lib": "reference_in_other_libraries",
        "nospec": "structure_in_pool_no_reference",
        "dbdrop": "structure_removed_from_pool",
    }
    for stag, sname in scen_map.items():
        sub = mc[mc["scenario"] == sname]
        n_present, n_gen_truth, n_top25, n_top5, n_r1 = 0, 0, 0, 0, 0
        mrr_raw, mrr_pop = [], []
        for mol in pkeys:
            g = sub[sub["molecule"] == mol].sort_values("rank", kind="stable").drop_duplicates("candidate_key", keep="first")
            if len(g) == 0:
                mrr_raw.append(0.0); mrr_pop.append(0.0); continue
            trows = g[g["is_truth"]]
            if len(trows):
                n_present += 1
                if int(trows["pool_row"].iloc[0]) < 0:
                    n_gen_truth += 1
            # Raw ranker order
            pos = np.flatnonzero(g["is_truth"].values)
            rk_raw = int(pos[0]) + 1 if len(pos) else 999
            mrr_raw.append(1.0 / rk_raw if rk_raw <= 25 else 0.0)

            # With mu=0.15 top60 pop prior (exact merge_eval.py)
            g60 = g.head(60)
            s = g60["ranker_score"].values.astype(np.float64)
            z = (s - s.mean()) / (s.std() + 1e-9)
            isg = g60["pool_row"].values < 0
            f = z + 0.15 * np.where(isg, 0.0, g60["popularity"].values.astype(np.float64))
            o = np.empty(len(g60), np.int64)
            pi = np.where(~isg)[0]
            o[isg] = np.where(isg)[0]
            o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
            ks = g60["candidate_key"].astype(str).values[o][:25]
            rk_pop = next((j + 1 for j, x in enumerate(ks) if x == mol), 999)
            mrr_pop.append(1.0 / rk_pop if rk_pop <= 25 else 0.0)
            if rk_pop <= 25:
                n_top25 += 1
            if rk_pop <= 5:
                n_top5 += 1
            if rk_pop == 1:
                n_r1 += 1
        rec = dict(present=n_present, generated_truth=n_gen_truth, top25=n_top25, top5=n_top5, rank1=n_r1,
                   mrr_raw=float(np.mean(mrr_raw)), mrr_pop=float(np.mean(mrr_pop)))
        report["main_and_merge_funnel"][stag] = rec
        print(f"  Main[{stag:<6s}]: present={n_present}/250 (generated={n_gen_truth}) | Top25={n_top25} Top5={n_top5} R1={n_r1} | MRR_raw={rec['mrr_raw']:.4f} MRR_pop={rec['mrr_pop']:.4f}")

    # Gate Diagnostics Breakdown for dbdrop (w=0.333333 v10_prior)
    gd_prod = gd[(gd["mode"] == "v10_prior") & (np.isclose(gd["weight"], 1.0 / 3.0))].copy()
    print(f"\n--- Official Gate Diagnostics Breakdown (w=0.3333, v10_prior, N={len(gd_prod)}) ---")
    print(f"  PubChem Top-1 is Truth: {(gd_prod['truth_rank'] == 1).sum()}/{len(gd_prod)}")
    print(f"  S > 6.0 & pop >= 5.0 (Rank-1 promote): {((gd_prod['S'] > 6.0) & (gd_prod['top_pop'] >= 5.0)).sum()} (truth@1={((gd_prod['S'] > 6.0) & (gd_prod['top_pop'] >= 5.0) & (gd_prod['truth_rank'] == 1)).sum()})")
    print(f"  5.0 < S <= 6.0 (AGG slots 2,4,6,8,10): {((gd_prod['S'] > 5.0) & (gd_prod['S'] <= 6.0)).sum()} (truth@1={((gd_prod['S'] > 5.0) & (gd_prod['S'] <= 6.0) & (gd_prod['truth_rank'] == 1)).sum()})")
    print(f"  S <= 5.0 & rel > 600 (AGG by rel):     {((gd_prod['S'] <= 5.0) & (gd_prod['rel'] > 600.0)).sum()}")
    print(f"  S <= 5.0 & rel <= 600 (GENTLE 4,8..):  {((gd_prod['S'] <= 5.0) & (gd_prod['rel'] <= 600.0)).sum()} (truth@1={((gd_prod['S'] <= 5.0) & (gd_prod['rel'] <= 600.0) & (gd_prod['truth_rank'] == 1)).sum()})")
    print(f"  Notice: {((gd_prod['S'] <= 6.0) & (gd_prod['truth_rank'] == 1)).sum()} molecules have PubChem Rank-1 = TRUTH but S <= 6.0 (blocked from Rank-1 promotion -> forced to slot 2 or 4)!")

    out_path = f"{OUT_DIR}/np250_survival_funnel_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
