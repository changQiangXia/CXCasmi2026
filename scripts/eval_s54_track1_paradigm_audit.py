#!/usr/bin/env python3
"""cdx(max) Section 3 Audit on `p0_expanded37_all10.parquet`:
  1. Paradigm-Blocked Consensus (B1={ICE,GL}, B2={V10,V9,V7CP,V11}, B3={V12,V14}, B4={S38,S39})
     with within-slate MAD-normalized z-margins (replaces raw vote counts!).
  2. Exact lib_max bucket precision-coverage audit INCLUDING the previously missing (0.80, 0.90] bucket!
  3. Wilson 95% lower-bound precision gate (>= 0.72) across swap caps (<= 6%, <= 10%, <= 12%).
  4. Reproduces 0.531/0.532 ICE-blind R1 swap fidelity directly inside P0 for P0->LB calibration!
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
OUT_DIR = ROOT / "experiments/s54_breakthrough"
PQ37 = OUT_DIR / "p0_expanded37_all10.parquet"


def wilson_lb(k: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2 * n)
    rad = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return max(0.0, (center - rad) / denom)


def mad_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x)
    if m.sum() < 2:
        return np.zeros_like(x)
    med = np.median(x[m])
    mad = np.median(np.abs(x[m] - med)) * 1.4826
    scale = max(mad, float(np.std(x[m])) * 0.5, 1e-8)
    out = np.zeros_like(x)
    out[m] = np.clip((x[m] - med) / scale, -5.0, 5.0)
    return out


def block_ranks_and_margins(g: pd.DataFrame) -> dict:
    """Compute per-block median rank & MAD-z score across 4 independent paradigm blocks."""
    BLOCKS = {
        "B1_ICEGL": ["ice", "gl"],
        "B2_JN4P": ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv_37"],
        "B3_V12V14": ["v12_bl75", "v14_bl75"],
        "B4_RETR": ["s38_score", "s39_score"],
    }
    n = len(g)
    out = {}
    for bname, cols in BLOCKS.items():
        ranks_list = []
        z_list = []
        for c in cols:
            v = g[c].values.astype(np.float64)
            if np.isfinite(v).sum() >= 2 and np.nanstd(v) > 1e-8:
                ord_v = np.argsort(-np.nan_to_num(v, nan=-1e9), kind="stable")
                rk = np.empty(n, dtype=np.float64)
                rk[ord_v] = np.arange(1, n + 1, dtype=np.float64)
                ranks_list.append(rk)
                z_list.append(mad_z(v))
        if ranks_list:
            out[bname] = {
                "med_rank": np.median(np.stack(ranks_list, axis=0), axis=0),
                "mean_z": np.mean(np.stack(z_list, axis=0), axis=0),
                "n_judges": len(ranks_list),
            }
    return out


def main() -> None:
    df = pd.read_parquet(PQ37)
    recs = []
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank").reset_index(drop=True)
        lbl = g["label"].values.astype(int)
        is_nov = g["is_novel"].values.astype(bool)
        lm = float(g["lib_max"].iloc[0])
        cls = str(g["true_class"].iloc[0])
        pol = str(g["polarity"].iloc[0])
        tims = bool(g["has_tims"].iloc[0])
        e180 = bool(g["e180_only"].iloc[0])
        ice_cov = bool(g["ice_covered"].iloc[0])

        g25 = g[~is_nov]
        rr_base25 = (1.0 / (int(np.flatnonzero(g25["label"].values == 1)[0]) + 1)) if (g25["label"].values == 1).any() else 0.0

        binfo = block_ranks_and_margins(g)
        avail_blocks = list(binfo.keys())
        if not avail_blocks or len(g) < 2:
            recs.append(dict(
                mid=mid, cls=cls, pol=pol, tims=tims, e180=e180, ice_cov=ice_cov, lm=lm,
                n_blocks=0, blocks_top1=0, blocks_beat_r0=0,
                min_bm=-99.0, mean_bm=-99.0,
                cand_is_nov=False, cand_true=0, r0_true=int(lbl[0]) if len(lbl) else 0,
                rr_base25=rr_base25, rr_c2a=rr_base25, c2a_fire=False,
                rr_k1_37=rr_base25, rr_swap=rr_base25,
            ))
            continue
        # Fused mean_z across available paradigm blocks (equal block weight -> zero over-counting!)
        fused_z = np.mean([binfo[b]["mean_z"] for b in avail_blocks], axis=0)
        # Also block-weighted mean rank (lower is better)
        fused_rk = np.mean([binfo[b]["med_rank"] for b in avail_blocks], axis=0)

        # KEEP1 37-cand ordering
        br = g["base_rank"].values.astype(np.float64)
        prior_37 = np.where(is_nov, -math.log1p(12.0), -np.log1p(br - 1.0))
        sc_k1_37 = prior_37 + 1.1 * fused_z
        sc_k1_37[0] = 1e9
        o_k1 = np.argsort(-sc_k1_37, kind="stable")[:25]
        hits_k1 = np.flatnonzero(lbl[o_k1] == 1)
        rr_k1_37 = (1.0 / (int(hits_k1[0]) + 1)) if len(hits_k1) else 0.0

        # Best challenger among indices 1..n-1
        cand = int(1 + np.argmax(fused_z[1:])) if len(g) > 1 else 0
        # Count how many INDEPENDENT paradigm blocks rank `cand` as their #1 (argmin med_rank) OR strictly above R1!
        blocks_top1 = sum(1 for b in avail_blocks if int(np.argmin(binfo[b]["med_rank"])) == cand)
        blocks_beat_r0 = sum(1 for b in avail_blocks if binfo[b]["med_rank"][cand] < binfo[b]["med_rank"][0])
        min_block_margin = min(float(binfo[b]["mean_z"][cand] - binfo[b]["mean_z"][0]) for b in avail_blocks)
        mean_block_margin = float(fused_z[cand] - fused_z[0])

        # Exact RR if swapped (promote cand to pos 0, push old R1 to pos 1, rest sorted by sc_k1_37)
        sc_swap = sc_k1_37.copy()
        sc_swap[0] = 5e8
        sc_swap[cand] = 1e9
        o_sw = np.argsort(-sc_swap, kind="stable")[:25]
        hits_sw = np.flatnonzero(lbl[o_sw] == 1)
        rr_swap = (1.0 / (int(hits_sw[0]) + 1)) if len(hits_sw) else 0.0

        # Also reproduce 0.531 ICE-blind 4/4 JN4P same-formula swap!
        f0 = str(g["formula"].iloc[0])
        same_f_mask = (g["formula"].astype(str).values == f0) & (~is_nov)
        jn_cols = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv_37"]
        jn_valid = all(np.isfinite(g[c].values[:len(g25)]).sum() >= 2 for c in jn_cols)
        c2a_fire = False
        rr_c2a = rr_base25
        if (not ice_cov) and lm < 0.825 and jn_valid:
            best_c, best_min_m = -1, -1e9
            for ci in range(1, len(g25)):
                if not same_f_mask[ci]:
                    continue
                ms = [float(g[c].iat[ci] - g[c].iat[0]) for c in jn_cols]
                if all(np.isfinite(m) and m > 0 for m in ms):
                    mm = min(ms)
                    if mm > best_min_m:
                        best_min_m = mm
                        best_c = ci
            if best_c > 0:
                c2a_fire = True
                sc_c2a = -br[:len(g25)].copy()
                sc_c2a[0] = -1.5
                sc_c2a[best_c] = 10.0
                o_c = np.argsort(-sc_c2a, kind="stable")
                h_c = np.flatnonzero(g25["label"].values[o_c] == 1)
                rr_c2a = (1.0 / (int(h_c[0]) + 1)) if len(h_c) else 0.0

        recs.append(dict(
            mid=mid, cls=cls, pol=pol, tims=tims, e180=e180, ice_cov=ice_cov, lm=lm,
            n_blocks=len(avail_blocks), blocks_top1=blocks_top1, blocks_beat_r0=blocks_beat_r0,
            min_bm=min_block_margin, mean_bm=mean_block_margin,
            cand_is_nov=bool(is_nov[cand]), cand_true=int(lbl[cand]), r0_true=int(lbl[0]),
            rr_base25=rr_base25, rr_c2a=rr_c2a, c2a_fire=c2a_fire,
            rr_k1_37=rr_k1_37, rr_swap=rr_swap,
        ))

    rdf = pd.DataFrame(recs)

    print("=== 1. P0->LB 0.531 ICE-Blind 4/4 Swap Fidelity Check ===")
    print(f"  base25={rdf['rr_base25'].mean():.4f} -> 0.531_c2a={rdf['rr_c2a'].mean():.4f} (Δ={rdf['rr_c2a'].mean()-rdf['rr_base25'].mean():+.4f}, fired={int(rdf['c2a_fire'].sum())})")

    print("\n=== 2. lib_max Bucket Audit (INCLUDING (0.80, 0.90] per cdx 3a!) ===")
    rdf["lm_bin"] = pd.cut(rdf["lm"], [-1, 0.50, 0.70, 0.80, 0.85, 0.90, 2.0])
    # Trigger: cand beats R0 in >= (n_blocks - 1) and at least 3 blocks (or all 3 if n_blocks==3) AND mean_bm >= 0.8
    trig_all = (rdf["blocks_beat_r0"] >= np.minimum(rdf["n_blocks"], 3)) & (rdf["blocks_top1"] >= 2) & (rdf["mean_bm"] >= 0.80)
    for b, g in rdf.groupby("lm_bin", observed=False):
        t = trig_all.loc[g.index]
        nf = int(t.sum())
        tp = int((t & (g["cand_true"] == 1) & (g["r0_true"] == 0)).sum())
        fp = int((t & (g["cand_true"] == 0) & (g["r0_true"] == 1)).sum())
        prec = tp / max(tp + fp, 1)
        wlb = wilson_lb(tp, tp + fp)
        d_mrr = float(np.where(t, g["rr_swap"], g["rr_k1_37"]).mean() - g["rr_k1_37"].mean())
        print(f"  lib={str(b):14s} n={len(g):3d} | fired={nf:3d} | TP/FP={tp:3d}/{fp:2d} (prec={prec*100:5.1f}%, wilsonLB={wlb*100:5.1f}%) | ΔMRR={d_mrr:+.4f}")

    print("\n=== 3. Paradigm-Blocked Consensus Precision-Coverage Curve (Wilson 95% LB >= 72% Gate!) ===")
    curve = []
    for tau_lib in (0.75, 0.80, 0.85):
        for min_top1, min_bm in [(2, 0.60), (2, 0.90), (2, 1.20), (3, 0.50), (3, 0.80), (3, 1.10)]:
            fire = (
                ((rdf["lm"] < tau_lib) | (rdf["cand_is_nov"] & (rdf["lm"] < 0.85)))
                & (rdf["blocks_beat_r0"] >= rdf["n_blocks"] - 0)  # unanimous or check >= max(3, n_blocks-1)
            )
            # Use paradigm-blocked rule: >=3 of 4 blocks (or >=3 of 3 when B1 missing) beat R0, AND >=min_top1 blocks put cand #1
            fire = (
                (rdf["lm"] < tau_lib)
                & (rdf["blocks_beat_r0"] >= np.minimum(rdf["n_blocks"], 3))
                & (rdf["blocks_top1"] >= np.minimum(rdf["n_blocks"], min_top1))
                & (rdf["mean_bm"] >= min_bm)
            )
            nf = int(fire.sum())
            nov_f = int((fire & rdf["cand_is_nov"]).sum())
            nov_tp = int((fire & rdf["cand_is_nov"] & (rdf["cand_true"] == 1)).sum())
            tp = int((fire & (rdf["cand_true"] == 1) & (rdf["r0_true"] == 0)).sum())
            fp = int((fire & (rdf["cand_true"] == 0) & (rdf["r0_true"] == 1)).sum())
            prec = tp / max(tp + fp, 1)
            wlb = wilson_lb(tp, tp + fp)
            rr_after = np.where(fire, rdf["rr_swap"], rdf["rr_k1_37"])
            d_all = float(rr_after.mean() - rdf["rr_c2a"].mean())
            d_tims = float(rr_after[rdf["tims"]].mean() - rdf.loc[rdf["tims"], "rr_c2a"].mean())
            d_e180 = float(rr_after[rdf["e180"]].mean() - rdf.loc[rdf["e180"], "rr_c2a"].mean())
            d_neg = float(rr_after[rdf["pol"] == "neg_only"].mean() - rdf.loc[rdf["pol"] == "neg_only", "rr_c2a"].mean())
            rec = dict(
                tau_lib=tau_lib, min_top1=min_top1, min_bm=min_bm,
                fired=nf, pct=round(100 * nf / len(rdf), 1),
                nov_f=nov_f, nov_tp=nov_tp, tp=tp, fp=fp,
                prec=round(prec, 3), wilson_lb=round(wlb, 3),
                d_all_vs_c2a=round(d_all, 4), d_tims=round(d_tims, 4), d_e180=round(d_e180, 4), d_neg=round(d_neg, 4),
            )
            curve.append(rec)
            ok = "PASS" if wlb >= 0.72 else "    "
            print(
                f"  [{ok}] lib<{tau_lib:.2f} top1>={min_top1} bm>={min_bm:.2f} | fired={nf:3d} ({rec['pct']:4.1f}%, nov={nov_f:2d}/tp={nov_tp:2d}) | "
                f"TP/FP={tp:3d}/{fp:2d} prec={prec*100:5.1f}% wLB={wlb*100:5.1f}% | Δvs0531={d_all:+.4f} tims={d_tims:+.4f} e180={d_e180:+.4f} neg={d_neg:+.4f}"
            )

    (OUT_DIR / "track1_paradigm_blocked_audit.json").write_text(json.dumps(curve, indent=2))


if __name__ == "__main__":
    main()
