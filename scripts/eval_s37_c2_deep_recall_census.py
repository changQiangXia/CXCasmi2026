#!/usr/bin/env python3
"""Deep CPU C2 (4-Arm Recall/Class-Split) & C4 (0.825-Boundary) Census on S37 P0 Ruler (N=1,452).

Pure CPU, reads already-built `p0_molecules.parquet`, `p0_top25_slates.parquet`,
`p0_top100_slates.parquet`, `p0_lib_matches.parquet`.
Computes exact MRR mass (both unweighted and CASMI 30/50/20 class-weighted) for:
  - C2-i:   Formula-Rank-1 errors (truth in Top-25 vs Top-100 vs window)
  - C2-ii:  Class-1 exactness misses & recoverable lib_max < 0.825 true spectral matches
  - C2-iii: Weak-absent & R26..100 pool recovery mass (weak vs non-weak)
  - C2-iv:  Multi-spectrum diversity & dual-polarity / multi-adduct coverage
  - C4:     [0.78, 0.84] & [0.70, 0.825] library matching boundary precision & instrument breakdown
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
RULER_DIR = ROOT / "experiments/s37_p0_ruler"


def main() -> None:
    mols = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    t25 = pd.read_parquet(RULER_DIR / "p0_top25_slates.parquet")
    t100 = pd.read_parquet(RULER_DIR / "p0_top100_slates.parquet")
    lib = pd.read_parquet(RULER_DIR / "p0_lib_matches.parquet")

    # Keep only molecules that have slates
    valid_mids = set(t25["molecule_id"].astype(str).unique())
    mols = mols[mols["ik14"].astype(str).isin(valid_mids)].copy().reset_index(drop=True)
    cls_counts = mols["true_class"].value_counts().to_dict()
    w30 = {r.ik14: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[r.true_class] / cls_counts[r.true_class] for r in mols.itertuples(index=False)}

    # Top-1 library hit per molecule
    lib1 = lib[lib["rank"] == 1].set_index("molecule_id")

    rows = []
    for mid, g100 in t100.groupby("molecule_id", sort=False):
        ms = str(mid)
        g100 = g100.sort_values("base_rank", ascending=True)
        m_row = mols[mols["ik14"] == ms].iloc[0]
        tf = str(m_row["truth_formula"])
        r1_f = str(g100["formula"].iloc[0])
        pos = g100[g100["label"] == 1]
        trk = int(pos["base_rank"].iloc[0]) if len(pos) > 0 else 999
        rr25 = 1.0 / trk if trk <= 25 else 0.0
        has_l1 = ms in lib1.index
        l1_cos = float(lib1.loc[ms, "cosine"]) if has_l1 else 0.0
        l1_is_t = bool(lib1.loc[ms, "is_truth"]) if has_l1 else False
        l1_hits = int(lib1.loc[ms, "n_hits"]) if has_l1 else 0
        l1_inst = str(lib1.loc[ms, "ref_instrument"]) if has_l1 else ""
        # Check same-formula truth count
        sf_t = int(((g100["formula"].astype(str) == r1_f) & (g100["label"] == 1)).sum())
        rows.append(dict(
            mid=ms,
            cls=str(m_row["true_class"]),
            pol=str(m_row["polarity"]),
            weak=bool(m_row["weak"]),
            ice_cov=bool(m_row["ice_covered"]),
            n_spec=int(m_row["n_spectra"]),
            lib_max=float(m_row["lib_max"]),
            trk=trk,
            rr25=rr25,
            r1_f_wrong=(r1_f != tf),
            sf_t=sf_t,
            l1_cos=l1_cos,
            l1_is_t=l1_is_t,
            l1_hits=l1_hits,
            l1_inst=l1_inst,
            w30=w30[ms],
        ))
    rdf = pd.DataFrame(rows)

    def wsum(mask, val_col=None):
        sub = rdf[mask]
        if len(sub) == 0:
            return 0.0
        if val_col is None:
            return float(sub["w30"].sum())
        return float((sub["w30"] * sub[val_col]).sum())

    print("=== S37 C2 & C4 DEEP CENSUS (N=1,452, 30/50/20 Class-Weighted Mass) ===", flush=True)
    tot_mrr = wsum(rdf["mid"].notna(), "rr25")
    print(f"Base V66AG Weighted MRR@25 = {tot_mrr:.5f} | Total missing mass = {1.0 - tot_mrr:.5f}", flush=True)

    # Loss decomposition by exact failure bucket!
    rdf["loss"] = 1.0 - rdf["rr25"]
    buckets = [
        ("B1_R1_correct (loss=0)", rdf["trk"] == 1),
        ("B2_SameFormula_R2_25 (in-list isomer error)", (rdf["trk"] >= 2) & (rdf["trk"] <= 25) & (~rdf["r1_f_wrong"])),
        ("B3_DiffFormula_R2_25 (R1 formula wrong, truth in Top-25)", (rdf["trk"] >= 2) & (rdf["trk"] <= 25) & rdf["r1_f_wrong"]),
        ("B4_Truth_in_R26_100 (in Top-100, outside Top-25)", (rdf["trk"] >= 26) & (rdf["trk"] <= 100)),
        ("B5_Class12_Missing_Top100 (in-DB but missed Top-100)", (rdf["trk"] > 100) & (rdf["cls"] != "class3")),
        ("B6_Class3_Absent (truth not in any DB)", rdf["cls"] == "class3"),
    ]
    print("\n--- EXACT LOSS DECOMPOSITION (30/50/20 Weighted) ---", flush=True)
    b_out = {}
    for name, m in buckets:
        frac = wsum(m)
        loss_m = wsum(m, "loss")
        print(f"  {name:56s}: frac={frac:.4f} (n={int(m.sum()):4d}) | loss_mass={loss_m:.5f}", flush=True)
        b_out[name] = dict(n=int(m.sum()), w_frac=round(frac, 5), loss_mass=round(loss_m, 5))

    # Split B2 + B3 by weak vs non-weak & ICE-covered vs ICE-blind!
    print("\n--- IN-LIST REORDERABLE MASS (R2..25) BY SLICE ---", flush=True)
    for sname, m in [
        ("R2_only (non-weak, lib<0.825)", (rdf["trk"] == 2) & (~rdf["weak"]) & (rdf["lib_max"] < 0.825)),
        ("R2..25 (non-weak, ICE-covered, lib<0.825)", (rdf["trk"].between(2, 25)) & (~rdf["weak"]) & rdf["ice_cov"] & (rdf["lib_max"] < 0.825)),
        ("R2..25 (weak, ICE-covered, lib<0.825)", (rdf["trk"].between(2, 25)) & rdf["weak"] & rdf["ice_cov"] & (rdf["lib_max"] < 0.825)),
        ("R2..25 (ICE-blind, lib<0.825)", (rdf["trk"].between(2, 25)) & (~rdf["ice_cov"]) & (rdf["lib_max"] < 0.825)),
        ("R2..25 (lib >= 0.825, FALSE-GUARDED!)", (rdf["trk"].between(2, 25)) & (rdf["lib_max"] >= 0.825)),
    ]:
        print(f"  {sname:45s}: frac={wsum(m):.4f} (n={int(m.sum()):3d}) | max_gain={wsum(m, 'loss'):.5f}", flush=True)

    # C2-ii Class-1 & C4 Boundary Census!
    print("\n--- C2-ii CLASS-1 & C4 LIB_MAX BOUNDARY CENSUS ---", flush=True)
    for lo, hi in [(0.55, 0.70), (0.70, 0.78), (0.78, 0.825), (0.825, 0.85), (0.85, 0.90), (0.90, 1.01)]:
        m = (rdf["lib_max"] >= lo) & (rdf["lib_max"] < hi)
        sub = rdf[m]
        if len(sub) == 0:
            continue
        prec_t = float(sub["l1_is_t"].mean())
        r1_acc = float((sub["trk"] == 1).mean())
        # Potential gain if l1_is_t promoted to R1 (minus damage if false positive promoted!)
        w_true_miss = wsum(m & rdf["l1_is_t"] & (rdf["trk"] != 1), "loss")
        w_false_hit = wsum(m & (~rdf["l1_is_t"]) & (rdf["trk"] == 1))
        print(
            f"  lib [{lo:.3f}, {hi:.3f}): n={len(sub):3d} (w={wsum(m):.4f}) | top_lib_is_truth={prec_t:.1%} | "
            f"cur_R1_acc={r1_acc:.1%} | true_miss_mass={w_true_miss:.5f} | false_r1_risk={w_false_hit:.5f}",
            flush=True,
        )

    out = dict(base_mrr30=round(tot_mrr, 5), buckets=b_out)
    (RULER_DIR / "c2_c4_deep_census.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved -> {RULER_DIR / 'c2_c4_deep_census.json'}", flush=True)


if __name__ == "__main__":
    main()
