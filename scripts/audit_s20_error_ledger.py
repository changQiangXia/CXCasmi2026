#!/usr/bin/env python3
"""S20-0 Counterfactual Recall Ceiling & Stratified Error Ledger Audit.

Zero-leakage diagnostic across:
1. Enveda timsTOF signed precursor mass offset (constant mDa vs proportional ppm).
2. CV-v3 panels (cb=120, hard=500, hard_highpeak=269, tof2k=2000, np1500=1500):
   - Rank buckets (@1, @2-4, @5-10, @11-25, miss@25)
   - Same-formula vs cross-formula error split + Oracle MRR ceilings (KEEP1 vs Full-Rank)
   - Stratified by polarity, MW>=450, WEAK vs NONWEAK, ICE+GL_blind
3. Direct replay of gl_fuse.rerank_multi & STRAT on cb (N=120) against S12b.
4. Real measured same-formula isomer group inventory in data/s19_h1p_cache/molecules.parquet
   (strictly using train=269,090, zero leakage into val1000 / blind_holdout).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "notebooks/repro/strongest-0.517/input/datasets/ahmedberatozer-casmi26-glacier"))

import eval_cv_v3 as cv3
import gl_fuse


def audit_timstof_mass_offset() -> dict:
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=["instrument_type", "adduct", "precursor_mz", "normalized_smiles"],
    )
    tims = tr[tr["instrument_type"].astype(str).str.contains("tims", case=False, na=False)]
    # Deterministic stride subsample ~25k spectra across all adducts
    sub = tims.iloc[:: max(1, len(tims) // 25000)].copy()
    # Standard ionic offsets (with electron mass properly accounted for)
    ION_OFF = {
        "[M+H]+": 1.007276466621,
        "[M-H]-": -1.007276466621,
        "[M+Na]+": 22.989218,
        "[M+NH4]+": 18.033823,
        "[M+CH2O2-H]-": 44.998201,
        "[M-H2O+H]+": -17.003289,
    }
    rows = []
    for r in sub.itertuples(index=False):
        ad = str(r.adduct)
        off = ION_OFF.get(ad)
        if off is None or not np.isfinite(r.precursor_mz):
            continue
        m = Chem.MolFromSmiles(str(r.normalized_smiles))
        if m is None:
            continue
        exact = float(rdMolDescriptors.CalcExactMolWt(m))
        d_da = (float(r.precursor_mz) - off) - exact
        ppm = d_da / exact * 1e6
        if abs(ppm) < 25.0:
            rows.append((ad, exact, d_da * 1000.0, ppm))
    df = pd.DataFrame(rows, columns=["adduct", "exact_mass", "delta_mda", "delta_ppm"])
    out = {"n_total": int(len(df)), "by_adduct": {}, "by_mw_bin": {}}
    for ad, g in df.groupby("adduct"):
        if len(g) < 30:
            continue
        out["by_adduct"][ad] = {
            "n": int(len(g)),
            "med_mda": round(float(g["delta_mda"].median()), 4),
            "iqr_mda": [round(float(g["delta_mda"].quantile(0.25)), 4), round(float(g["delta_mda"].quantile(0.75)), 4)],
            "med_ppm": round(float(g["delta_ppm"].median()), 4),
            "iqr_ppm": [round(float(g["delta_ppm"].quantile(0.25)), 4), round(float(g["delta_ppm"].quantile(0.75)), 4)],
        }
    # Check [M+H]+ across MW bins to separate constant mDa (electron mass) vs proportional ppm!
    mh = df[df["adduct"] == "[M+H]+"]
    for lo, hi in [(100, 250), (250, 400), (400, 600), (600, 1200)]:
        g = mh[(mh["exact_mass"] >= lo) & (mh["exact_mass"] < hi)]
        if len(g) < 20:
            continue
        out["by_mw_bin"][f"MH_{lo}_{hi}"] = {
            "n": int(len(g)),
            "med_mda": round(float(g["delta_mda"].median()), 4),
            "med_ppm": round(float(g["delta_ppm"].median()), 4),
        }
    return out


def audit_panel_ceilings(panels: dict[str, pd.DataFrame]) -> dict:
    out = {}
    for pn in ["cb", "hard", "hard_highpeak", "tof2k", "np1500"]:
        df = panels[pn]
        orders = cv3.compute_s12b_parent_orders(pn, df)
        stats = {
            "n": 0,
            "mrr_s12b": 0.0,
            "mrr_oracle_keep1_samefm": 0.0,
            "mrr_oracle_keep1_all": 0.0,
            "mrr_oracle_full_samefm": 0.0,
            "mrr_oracle_full_all25": 0.0,
            "buckets": Counter(),
            "in25_r1_err_same_fm": 0,
            "in25_r1_err_diff_fm": 0,
            "by_stratum": {},
        }
        strata_rows = []
        for (mid, g), ord_idx in zip(df.groupby("molecule_id", sort=False), orders):
            top25 = g.iloc[list(ord_idx[:25])]
            labs = top25["label"].to_numpy(dtype=np.int64)
            fms = [
                str(x) if pd.notna(x) and str(x) else ""
                for x in (top25["formula"].tolist() if "formula" in top25.columns else [""] * len(top25))
            ]
            if not any(fms):
                fms = []
                for s in top25["smiles"].tolist():
                    m = Chem.MolFromSmiles(str(s))
                    fms.append(rdMolDescriptors.CalcMolFormula(m) if m is not None else "")
            hits = np.flatnonzero(labs == 1)
            stats["n"] += 1
            if len(hits) == 0:
                stats["buckets"]["miss@25"] += 1
                mrr_cur = mrr_k1_sf = mrr_k1_all = mrr_f_sf = mrr_f_all = 0.0
            else:
                rk = int(hits[0]) + 1
                mrr_cur = 1.0 / rk
                if rk == 1:
                    stats["buckets"]["@1"] += 1
                    mrr_k1_sf = mrr_k1_all = mrr_f_sf = mrr_f_all = 1.0
                else:
                    if rk <= 4:
                        stats["buckets"]["@2-4"] += 1
                    elif rk <= 10:
                        stats["buckets"]["@5-10"] += 1
                    else:
                        stats["buckets"]["@11-25"] += 1
                    ft = fms[hits[0]]
                    same_as_r1 = bool(ft and ft == fms[0])
                    if same_as_r1:
                        stats["in25_r1_err_same_fm"] += 1
                    else:
                        stats["in25_r1_err_diff_fm"] += 1
                    # Best slot in top25[1:] sharing truth's formula (slot-preserving KEEP1)
                    sf_slots_k1 = [j + 1 for j in range(1, len(fms)) if fms[j] == ft]
                    sf_slots_all = [j + 1 for j in range(0, len(fms)) if fms[j] == ft]
                    mrr_k1_sf = 1.0 / min(sf_slots_k1) if sf_slots_k1 else mrr_cur
                    mrr_k1_all = 0.5  # Rank 2
                    mrr_f_sf = 1.0 / min(sf_slots_all) if sf_slots_all else mrr_cur
                    mrr_f_all = 1.0
            stats["mrr_s12b"] += mrr_cur
            stats["mrr_oracle_keep1_samefm"] += mrr_k1_sf
            stats["mrr_oracle_keep1_all"] += mrr_k1_all
            stats["mrr_oracle_full_samefm"] += mrr_f_sf
            stats["mrr_oracle_full_all25"] += mrr_f_all

            # Stratum tags
            mw = float(top25["exact_mass"].iloc[0]) if "exact_mass" in top25.columns and pd.notna(top25["exact_mass"].iloc[0]) else 0.0
            pol = str(top25["polarity_stratum"].iloc[0]) if "polarity_stratum" in top25.columns else (
                "dual" if ("has_dual_mode" in top25.columns and float(top25["has_dual_mode"].max()) > 0.5)
                else ("neg" if ("has_neg" in top25.columns and float(top25["has_neg"].max()) > 0.5) else "pos_or_unk")
            )
            strata_rows.append((pol, mw >= 450.0, mrr_cur, mrr_k1_sf, mrr_f_sf))

        n = max(stats["n"], 1)
        for k in ["mrr_s12b", "mrr_oracle_keep1_samefm", "mrr_oracle_keep1_all", "mrr_oracle_full_samefm", "mrr_oracle_full_all25"]:
            stats[k] = round(stats[k] / n, 5)
        stats["headroom_keep1_samefm"] = round(stats["mrr_oracle_keep1_samefm"] - stats["mrr_s12b"], 5)
        stats["headroom_full_samefm"] = round(stats["mrr_oracle_full_samefm"] - stats["mrr_s12b"], 5)
        stats["headroom_full_all25"] = round(stats["mrr_oracle_full_all25"] - stats["mrr_s12b"], 5)
        stats["buckets"] = dict(stats["buckets"])

        sdf = pd.DataFrame(strata_rows, columns=["pol", "mw450", "cur", "k1_sf", "f_sf"])
        for col_name, col_vals in [("pol", sdf["pol"]), ("mw450", sdf["mw450"])]:
            for v, gg in sdf.groupby(col_vals):
                stats["by_stratum"][f"{col_name}={v}"] = {
                    "n": int(len(gg)),
                    "mrr_s12b": round(float(gg["cur"].mean()), 5),
                    "headroom_k1_sf": round(float((gg["k1_sf"] - gg["cur"]).mean()), 5),
                    "headroom_full_sf": round(float((gg["f_sf"] - gg["cur"]).mean()), 5),
                }
        out[pn] = stats
    return out


def audit_cb_strat_and_rerank_multi(cb: pd.DataFrame) -> dict:
    """Direct replay of STRAT + same-formula rerank_multi on cb (N=120)."""
    s12b_orders = cv3.compute_s12b_parent_orders("cb", cb)
    mids = []
    res = {}
    for (mid, g), ord_idx in zip(cb.groupby("molecule_id", sort=False), s12b_orders):
        m = str(mid)
        mids.append(m)
        lm = float(g["library_max"].max())
        has_pos = float(g["has_pos"].max()) > 0.5
        has_neg = float(g["has_neg"].max()) > 0.5
        is_weak = (lm < 0.825) and has_pos and (not has_neg)

        # Base order (baseline_rank)
        br = g["baseline_rank"].to_numpy(dtype=np.float64)
        o_base = np.argsort(br, kind="mergesort")
        o_s12b = np.asarray(ord_idx, dtype=np.int64)
        o_ov = np.argsort(-g["public_0521_overlay_score"].to_numpy(dtype=np.float64), kind="mergesort")
        o_ig = np.argsort(-g["public_0521_icegl_score"].to_numpy(dtype=np.float64), kind="mergesort")

        # Test gl_fuse.rerank_multi on top of S12b (KEEP1=True) using ICE + GL
        g_s12 = g.iloc[o_s12b[:25]]
        smis = g_s12["smiles"].astype(str).tolist()
        fms = g_s12["formula"].astype(str).tolist()
        ice_d = {s: (float(v) if np.isfinite(v) else None) for s, v in zip(smis, g_s12["ice"])}
        gl_d = {s: (float(v) if np.isfinite(v) else None) for s, v in zip(smis, g_s12["gl"])}
        s2_cont = g_s12["oof_s2v2"].to_numpy(dtype=np.float64)
        inv_rk = [1.0 / (i + 2) for i in range(len(smis) - 1)]

        # 1) inv_rank prior + ICE/GL (keep1)
        ord_inv = [0] + [1 + i for i in gl_fuse.rerank_multi(smis[1:], None, inv_rk, fms[1:], [ice_d, gl_d], [0.5, 0.5], top_n=len(smis) - 1, min_covered=2)]
        # 2) continuous S2 prior + ICE/GL (keep1)
        ord_cont = [0] + [1 + i for i in gl_fuse.rerank_multi(smis[1:], None, s2_cont[1:].tolist(), fms[1:], [ice_d, gl_d], [0.5, 0.5], top_n=len(smis) - 1, min_covered=2)]
        # 3) inv_rank prior + ICE/GL (keep1=False)
        ord_inv_f = gl_fuse.rerank_multi(smis, None, [1.0 / (i + 1) for i in range(len(smis))], fms, [ice_d, gl_d], [0.5, 0.5], top_n=len(smis), min_covered=2)

        def mrr_of(idx_arr, df_ref):
            lab = df_ref["label"].to_numpy()[idx_arr[:25]]
            h = np.flatnonzero(lab == 1)
            return 1.0 / (h[0] + 1) if len(h) else 0.0

        res[m] = {
            "weak": is_weak,
            "base": mrr_of(o_base, g),
            "s12b": mrr_of(o_s12b, g),
            "pub_ov": mrr_of(o_ov, g),
            "pub_ig": mrr_of(o_ig, g),
            "strat_pub_on_v66": mrr_of(o_base if is_weak else o_ig, g),
            "s12b_plus_ig_k1_inv": mrr_of(np.asarray(ord_inv), g_s12),
            "s12b_plus_ig_k1_cont": mrr_of(np.asarray(ord_cont), g_s12),
            "s12b_plus_ig_full_inv": mrr_of(np.asarray(ord_inv_f), g_s12),
            "s12b_strat_nonweak_ig_k1_cont": mrr_of(np.arange(len(g_s12)) if is_weak else np.asarray(ord_cont), g_s12),
        }

    rdf = pd.DataFrame.from_dict(res, orient="index")
    out = {}
    for gname, sub in [("ALL", rdf), ("WEAK", rdf[rdf["weak"]]), ("NONWEAK", rdf[~rdf["weak"]])]:
        out[gname] = {
            "n": int(len(sub)),
            **{c: round(float(sub[c].mean()), 5) for c in sub.columns if c != "weak"},
        }
    return out


def audit_train_real_isomer_groups() -> dict:
    mols = pd.read_parquet(ROOT / "data/s19_h1p_cache/molecules.parquet")
    tr = mols[mols["split"] == "train"].copy()
    vc = tr["formula"].value_counts()
    iso_ge2 = vc[vc >= 2]
    iso_ge4 = vc[vc >= 4]
    iso_ge8 = vc[vc >= 8]
    # Also check how many blind_holdout formulas overlap vs are formula-disjoint
    bh = mols[mols["split"] == "blind_holdout"]
    val = mols[mols["split"] == "val1000"]
    return {
        "n_train_mols": int(len(tr)),
        "n_unique_formulas_train": int(len(vc)),
        "formulas_ge2_isomers": int(len(iso_ge2)),
        "mols_in_formulas_ge2": int(iso_ge2.sum()),
        "frac_mols_in_formulas_ge2": round(float(iso_ge2.sum() / len(tr)), 4),
        "formulas_ge4_isomers": int(len(iso_ge4)),
        "mols_in_formulas_ge4": int(iso_ge4.sum()),
        "formulas_ge8_isomers": int(len(iso_ge8)),
        "mols_in_formulas_ge8": int(iso_ge8.sum()),
        "max_group_size": int(vc.max()),
        "median_group_size_ge2": float(iso_ge2.median()),
        "val1000_mols": int(len(val)),
        "blind_holdout_mols": int(len(bh)),
        "val1000_exact_key_overlap_train": int(len(set(val["key"]) & set(tr["key"]))),
        "blind_exact_key_overlap_train": int(len(set(bh["key"]) & set(tr["key"]))),
    }


def main():
    t0 = time.time()
    out_dir = ROOT / "experiments/s20"
    out_dir.mkdir(parents=True, exist_ok=True)
    panels = cv3.load_base_panels()
    report = {
        "timstof_mass_offset": audit_timstof_mass_offset(),
        "panel_ceilings": audit_panel_ceilings(panels),
        "cb_strat_and_rerank_multi": audit_cb_strat_and_rerank_multi(panels["cb"]),
        "train_real_isomer_groups": audit_train_real_isomer_groups(),
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = out_dir / "error_ledger_20261207.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
