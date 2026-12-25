#!/usr/bin/env python3
"""Exact V66AG End-to-End Merge Replay (`lib`, `nospec`, `dbdrop`) on Strict Zero-Overlap NP250 (N=219).

Uses the EXACT V66AG `main_candidates.parquet`, `pubchem_signals.parquet` (`prior_v10`),
`pubchem_candidates.parquet` (full parent window moments), and our scored `Dual-FIORA`
(`Frozen FIORA-OS stepped` + `FIORA-timsTOF stepped`) on Top-100 PubChem candidates.

Tests BOTH:
  - Famous NPs (real `prior_v10`)
  - Novel / Undocumented NPs (`truth prior_v10 = 0`, decoys keep real `prior_v10`!)
  - Zero-Prior Pure MS2 (`all prior_v10 = 0`)
across all 3 official V66AG merge scenarios (`lib`, `nospec`, `dbdrop`), using exact V66AG
`SLOTS_AGG = [2, 4, 6, 8, 10]` / `SLOTS_GENTLE = [4, 8, 12, 16, 20]` and `LIB_TAU = 0.90`!
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
NP_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
SCORES_PQ = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"

LIB_TAU = 0.90
REL_TH = 600.0
AGG = [2, 4, 6, 8, 10]
GENTLE = [4, 8, 12, 16, 20]


def main_list_v66ag(g: pd.DataFrame, mu: float = 0.15, topn: int = 60) -> tuple[list[str], float]:
    g = g.sort_values("rank", ascending=True)
    seen, rows = set(), []
    for r in g.itertuples(index=False):
        k = str(r.candidate_key)
        if k in seen:
            continue
        seen.add(k)
        rows.append((k, float(r.ranker_score), int(r.pool_row), float(r.popularity)))
        if len(rows) >= topn:
            break
    if not rows:
        return [], 0.0
    ks = [x[0] for x in rows]
    sc = np.array([x[1] for x in rows], dtype=np.float64)
    pid = np.array([x[2] for x in rows], dtype=np.int64)
    pop = np.array([x[3] for x in rows], dtype=np.float64)
    z = (sc - sc.mean()) / (sc.std() + 1e-9)
    isg = pid < 0
    f = z + mu * np.where(isg, 0.0, pop)
    o = np.empty(len(rows), dtype=np.int64)
    pi = np.where(~isg)[0]
    o[isg] = np.where(isg)[0]
    o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
    lib_max = float(g["lib_max"].iloc[0])
    return [ks[i] for i in o][:25], lib_max


def merge_v66ag(base: list[str], pc: list[str], slots: list[int], n: int = 25) -> list[str]:
    bk = set(base)
    pcs = [x for x in pc if x not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def main() -> None:
    df = pd.read_parquet(SCORES_PQ)
    df = df[df["w5_clean"]].copy()
    mids = sorted(df["molecule_id"].astype(str).unique().tolist())
    mid_set = set(mids)

    # Join exact `prior_v10` and `tier_row` from `pubchem_candidates.parquet` + `pubchem_signals.parquet`
    pc_full = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet", columns=["molecule", "tier_row", "scorer_key", "fpnet_score"])
    pc_sub = pc_full[pc_full["molecule"].astype(str).isin(mid_set)].copy()
    pstats = {}
    for m, g in pc_sub.groupby("molecule", observed=True):
        v = g["fpnet_score"].to_numpy(float); v = v[np.isfinite(v)]
        pstats[str(m)] = (float(np.mean(v)), max(float(np.std(v)), 1e-9))

    # Map (molecule, scorer_key) -> max prior_v10 (matching our deduplicated scorer_key in df)
    ps = pd.read_parquet(NP_DIR / "pubchem_signals.parquet", columns=["molecule", "tier_row", "prior_v10", "pop"])
    ps_sub = ps[ps["molecule"].astype(str).isin(mid_set)].copy()
    pc_j = pc_sub.merge(ps_sub, on=["molecule", "tier_row"], how="left")
    pc_j["prior_v10"] = pc_j["prior_v10"].fillna(0.0).astype(np.float64)
    # Keep first row per (molecule, scorer_key) sorted by fpnet_score desc (same as exp_bet1!)
    pc_j = pc_j.sort_values("fpnet_score", ascending=False, kind="mergesort").drop_duplicates(["molecule", "scorer_key"], keep="first")
    df = df.merge(
        pc_j[["molecule", "scorer_key", "prior_v10", "pop"]].rename(columns={"molecule": "molecule_id"}),
        on=["molecule_id", "scorer_key"],
        how="left",
    )
    df["prior_v10"] = df["prior_v10"].fillna(0.0).astype(np.float64)
    print(f"Joined exact V66AG prior_v10: finite={np.isfinite(df['prior_v10']).mean():.3f}, "
          f"truth_med={df.loc[df['is_truth']==1, 'prior_v10'].median():.2f}, decoy_med={df.loc[df['is_truth']==0, 'prior_v10'].median():.2f}", flush=True)

    # Load main_candidates for all 3 scenarios
    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet")
    mc = mc[mc["molecule"].astype(str).isin(mid_set)].copy()
    scen_map = {
        "lib": "reference_in_other_libraries",
        "nospec": "structure_in_pool_no_reference",
        "dbdrop": "structure_removed_from_pool",
    }
    base_lists = {sc: {} for sc in scen_map}
    lib_maxs = {sc: {} for sc in scen_map}
    for sc, sname in scen_map.items():
        for m, g in mc[mc["scenario"] == sname].groupby("molecule", observed=True):
            bl, lm = main_list_v66ag(g)
            base_lists[sc][str(m)] = bl
            lib_maxs[sc][str(m)] = lm

    # Load gate_diagnostics.csv (exact `rel` = fz_top - best_pool_fz!)
    gd_path = NP_DIR / "gate_diagnostics.csv"
    rel_map = {}
    if gd_path.is_file():
        gd = pd.read_csv(gd_path)
        gd0 = gd[(gd["weight"] == 0.0) & (gd["mode"] == "v10_prior")]
        for r in gd0.itertuples(index=False):
            rel_map[str(r.molecule)] = float(r.rel)

    # Pool keys to replicate tag A (inpool excluded) vs tag B (inpool except truth excluded)
    pm = pd.read_parquet(ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet", columns=["key"])
    pool_keys = set(pm["key"].astype(str))
    df["in_pool"] = df["scorer_key"].astype(str).isin(pool_keys)

    # Pre-group df by molecule
    pc_groups = {str(m): g.reset_index(drop=True) for m, g in df.groupby("molecule_id", sort=False)}
    eval_mids = [m for m in mids if m in base_lists["dbdrop"] and m in pc_groups]
    print(f"Evaluating exact V66AG merge replay across {len(eval_mids)} strict 0-overlap NP250 mols!", flush=True)

    for regime in ["RealPrior_v10 (Famous NP)", "TruthPrior0 (Novel NP, decoys keep real prior_v10)", "ZeroPrior (Pure MS2)"]:
        print(f"\n==================== {regime} ====================", flush=True)
        for name, w_fr, w_tm, fiora_r1_promo in [
            ("V66AG current (w=0,0, no FIORA)", 0.0, 0.0, False),
            ("S16b Dual-FIORA w=(0.08, 0.08) RawFI/0.15", 0.08, 0.08, False),
            ("S16b Dual-FIORA w=(0.12, 0.15) RawFI/0.15", 0.12, 0.15, False),
            ("S16b Dual-FIORA w=(0.15, 0.20) RawFI/0.15", 0.15, 0.20, False),
            ("S16b Dual-FIORA w=(0.20, 0.20) RawFI/0.15", 0.20, 0.20, False),
            ("S16b Dual-FIORA w=(0.12, 0.15) + FIORA-gated R1 promo", 0.12, 0.15, True),
        ]:
            out_s = []
            for sc in ("lib", "nospec", "dbdrop"):
                mrrs, top1s, r25s = [], [], []
                for m in eval_mids:
                    base = base_lists[sc][m]
                    lm = lib_maxs[sc][m]
                    if lm >= LIB_TAU:
                        final = base
                    else:
                        g = pc_groups[m]
                        # Exclude pool keys (in dbdrop, truth is removed from pool so truth stays in PubChem!)
                        if sc == "dbdrop":
                            mask = (~g["in_pool"].to_numpy()) | (g["is_truth"].to_numpy() == 1)
                        else:
                            mask = ~g["in_pool"].to_numpy()
                        g2 = g[mask]
                        if len(g2) == 0:
                            final = base
                        else:
                            mu, sd = pstats[m]
                            zf = (g2["fpnet_score"].to_numpy(float) - mu) / sd
                            if "ZeroPrior" in regime:
                                pr = np.zeros(len(g2))
                            else:
                                pr = g2["prior_v10"].to_numpy(float).copy()
                                if "TruthPrior0" in regime:
                                    pr = np.where(g2["is_truth"].to_numpy() == 1, 0.0, pr)
                            fi_fr = np.where(np.isfinite(g2["fiora_fr_step"]), g2["fiora_fr_step"] / 0.15, 0.0)
                            fi_tm = np.where(np.isfinite(g2["fiora_tm_step"]), g2["fiora_tm_step"] / 0.15, 0.0)
                            sc_pc = zf + 0.15 * pr + w_fr * fi_fr + w_tm * fi_tm
                            o = np.argsort(-sc_pc, kind="mergesort")
                            pc_keys = [m if int(g2["is_truth"].iloc[i]) == 1 else str(g2["scorer_key"].iloc[i]) for i in o[:25]]
                            # Use AGG slots when rel > REL_TH else GENTLE (matching V66AG merge_eval!)
                            rel = rel_map.get(m, 0.0) if sc == "dbdrop" else -999.0
                            slots = AGG if rel > REL_TH else GENTLE
                            final = merge_v66ag(base, pc_keys, slots, 25)
                            if fiora_r1_promo and len(o) > 0:
                                # Promote top PubChem candidate to R1 ONLY if Dual-FIORA strongly confirms (both > 0.45) AND sc_pc[0] > 5.0
                                i0 = o[0]
                                vfr0 = float(g2["fiora_fr_step"].iloc[i0])
                                vtm0 = float(g2["fiora_tm_step"].iloc[i0])
                                if np.isfinite(vfr0) and np.isfinite(vtm0) and vfr0 >= 0.45 and vtm0 >= 0.45 and sc_pc[i0] >= 5.0:
                                    top_k = pc_keys[0]
                                    final = ([top_k] + [x for x in final if x != top_k])[:25]
                    rk = next((j + 1 for j, x in enumerate(final[:25]) if x == m), 999)
                    mrrs.append(1.0 / rk if rk <= 25 else 0.0)
                    top1s.append(1.0 if rk == 1 else 0.0)
                    r25s.append(1.0 if rk <= 25 else 0.0)
                out_s.append(f"{sc}:MRR={np.mean(mrrs):.4f}(R1={np.mean(top1s):.3f},R25={np.mean(r25s):.3f})")
            print(f"  {name:52s} | " + " | ".join(out_s), flush=True)


if __name__ == "__main__":
    main()
