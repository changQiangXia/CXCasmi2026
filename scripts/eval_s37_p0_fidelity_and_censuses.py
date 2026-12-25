#!/usr/bin/env python3
"""Evaluate S37 P0 Ruler Fidelity Gates, S35 Duel Dilution, Flip Ledger, and C2/C4 Censuses.

Strictly zero-leakage CPU evaluation over `experiments/s37_p0_ruler/p0_all8_scores.parquet`
+ `p0_top100_slates.parquet` + `p0_lib_matches.parquet`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
RULER_DIR = ROOT / "experiments/s37_p0_ruler"


def _z(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(a)
    if int(m.sum()) < 2:
        return np.zeros_like(a)
    sd = float(a[m].std())
    if sd < 1e-9:
        return np.zeros_like(a)
    out = np.zeros_like(a)
    out[m] = (a[m] - float(a[m].mean())) / sd
    return out


def _z_nan(arr: np.ndarray) -> np.ndarray:
    """Exact C2 z-score: preserves NaN for unscored candidates."""
    a = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(a)
    out = np.full_like(a, np.nan)
    if int(m.sum()) < 2:
        return out
    sd = float(a[m].std())
    if sd < 1e-9:
        out[m] = 0.0
        return out
    out[m] = (a[m] - float(a[m].mean())) / sd
    return out


def _mrr_from_order(order: list[int], labels: np.ndarray) -> tuple[float, int]:
    for rk, idx in enumerate(order[:25], 1):
        if labels[idx] == 1:
            return 1.0 / rk, rk
    return 0.0, 999


def replay_e160_keep1(
    g: pd.DataFrame,
    include_v12: bool = False,
    v12_w: float = 0.50,
    lib_guard: float = 0.825,
) -> tuple[list[int], dict]:
    """Exact sanpier 0.531 e160 6P H1N1 KEEP1=True on same-formula Ranks 2..25."""
    n = len(g)
    base_ord = list(range(n))
    lm = float(g["lib_max"].iloc[0])
    if n < 3 or lm >= lib_guard:
        return base_ord, {}

    f0 = str(g["formula"].iloc[0])
    forms = g["formula"].astype(str).tolist()
    ice = g["ice"].to_numpy(dtype=np.float64)
    gl = g["gl"].to_numpy(dtype=np.float64)
    v10 = g["v10_cv"].to_numpy(dtype=np.float64)
    v9 = g["v9_cv"].to_numpy(dtype=np.float64)
    cp = g["v7cp_cv"].to_numpy(dtype=np.float64)
    v11 = g["v11_cv"].to_numpy(dtype=np.float64)
    v12 = g["v12_c75"].to_numpy(dtype=np.float64)

    has_ice = int(np.isfinite(ice).sum()) >= 2
    has_gl = int(np.isfinite(gl).sum()) >= 2
    if has_ice and has_gl:
        sig = 0.25 * _z(ice) + 0.25 * _z(gl) + 0.22 * _z(v10) + 0.10 * _z(v9) + 0.10 * _z(cp) + 0.08 * _z(v11)
    elif has_ice:
        sig = 0.34 * _z(ice) + 0.26 * _z(v10) + 0.14 * _z(v9) + 0.14 * _z(cp) + 0.12 * _z(v11)
    elif has_gl:
        sig = 0.34 * _z(gl) + 0.26 * _z(v10) + 0.14 * _z(v9) + 0.14 * _z(cp) + 0.12 * _z(v11)
    else:
        sig = 0.48 * _z(v10) + 0.22 * _z(v9) + 0.16 * _z(cp) + 0.14 * _z(v11)

    if include_v12 and int(np.isfinite(v12).sum()) >= 2:
        sig = sig + v12_w * _z(v12)

    # Same-formula Ranks 2..25 rerank with -log(1+rank) + 0.50*sig (KEEP1=True)
    sf_idx = [i for i in range(1, n) if forms[i] == f0]
    if len(sf_idx) < 2:
        return base_ord, {}
    keys = {i: -math.log(1.0 + (i + 1)) + 0.50 * float(sig[i]) for i in sf_idx}
    sf_sorted = sorted(sf_idx, key=lambda i: (-keys[i], i))
    new_ord = list(base_ord)
    for slot_pos, cand_i in zip(sf_idx, sf_sorted):
        new_ord[slot_pos] = cand_i
    return new_ord, dict(has_ice=has_ice, has_gl=has_gl)


def apply_c2_arm(
    mols_data: dict[str, dict],
    orders: dict[str, list[int]],
    arm: str = "a",
    include_v12: bool = False,
    cap_frac: float = 15.0 / 400.0,
    lib_guard: float = 0.825,
) -> tuple[dict[str, list[int]], list[dict]]:
    """Exact sanpier Cell 41 C2 Arm A (ICE-blind) or Arm B (ICE-covered) swap."""
    n_tot = len(mols_data)
    cap = max(1, int(round(cap_frac * n_tot)))
    proposals = []
    for mid, md in mols_data.items():
        if md["lib_max"] >= lib_guard:
            continue
        ord_cur = orders[mid]
        if len(ord_cur) < 2:
            continue
        g = md["df"].iloc[ord_cur].reset_index(drop=True)
        has_ice = int(np.isfinite(g["ice"]).sum()) >= 2
        has_gl = int(np.isfinite(g["gl"]).sum()) >= 2
        is_covered = has_ice or has_gl
        if arm == "a" and is_covered:
            continue
        if arm == "b" and not is_covered:
            continue

        f0 = str(g["formula"].iloc[0])
        cols = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv"]
        if include_v12:
            cols.append("v12_c75")
        if arm == "b":
            if has_ice:
                cols.append("ice")
            if has_gl:
                cols.append("gl")
        zs = {c: _z_nan(g[c].to_numpy(dtype=np.float64)) for c in cols}

        best_c = None
        best_margin = -1e9
        for ci in range(1, len(g)):
            if str(g["formula"].iloc[ci]) != f0:
                continue
            diffs = []
            ok = True
            for c in cols:
                d = zs[c][ci] - zs[c][0]
                if not np.isfinite(d) or d <= 0.0:
                    ok = False
                    break
                diffs.append(float(d))
            if not ok:
                continue
            margin = float(min(diffs)) if arm == "a" else float(np.mean(diffs))
            if margin > best_margin:
                best_margin = margin
                best_c = ci
        if best_c is not None:
            proposals.append((best_margin, mid, best_c))

    proposals.sort(key=lambda x: -x[0])
    fired = proposals[:cap]
    new_orders = {k: list(v) for k, v in orders.items()}
    audit = []
    for margin, mid, ci in fired:
        o = list(new_orders[mid])
        lbls = mols_data[mid]["labels"]
        old_rr, old_rk = _mrr_from_order(o, lbls)
        cand_orig = o.pop(ci)
        o.insert(0, cand_orig)
        new_orders[mid] = o
        new_rr, new_rk = _mrr_from_order(o, lbls)
        audit.append(dict(
            molecule_id=mid, true_class=mols_data[mid]["true_class"],
            weak=mols_data[mid]["weak"], margin=margin,
            old_rk=old_rk, new_rk=new_rk, delta_rr=new_rr - old_rr,
        ))
    return new_orders, audit


def main() -> None:
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    t100 = pd.read_parquet(RULER_DIR / "p0_top100_slates.parquet")
    lib_df = pd.read_parquet(RULER_DIR / "p0_lib_matches.parquet")

    # Build per-molecule dict
    mols_data = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mols_data[str(mid)] = dict(
            df=g,
            labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]),
            polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]),
            ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
        )

    # Exact class weights matching CASMI hidden test (35% Class-1, 45% Class-2, 20% Class-3)
    cls_counts = pd.Series([v["true_class"] for v in mols_data.values()]).value_counts().to_dict()
    target_w = {"class1": 0.35, "class2": 0.45, "class3": 0.20}
    mol_w = {m: target_w[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_data.items()}
    # Also test 30/50/20 weights
    target_w30 = {"class1": 0.30, "class2": 0.50, "class3": 0.20}
    mol_w30 = {m: target_w30[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_data.items()}

    def eval_orders(ords: dict[str, list[int]], wmap: dict[str, float] | None = None) -> dict:
        tot_w = 0.0
        mrr = r1 = r2 = weak_tail = nonweak_r2 = 0.0
        by_cls = {}
        for m, md in mols_data.items():
            w = 1.0 / len(mols_data) if wmap is None else wmap[m]
            rr, rk = _mrr_from_order(ords[m], md["labels"])
            tot_w += w
            mrr += w * rr
            if rk == 1:
                r1 += w
            if rk == 2:
                r2 += w * 0.5
            if md["weak"] and rk >= 2:
                weak_tail += w * rr
            if (not md["weak"]) and rk == 2:
                nonweak_r2 += w * 0.5
            c = md["true_class"]
            by_cls.setdefault(c, [0.0, 0.0, 0.0])
            by_cls[c][0] += w
            by_cls[c][1] += w * rr
            by_cls[c][2] += w * (1.0 if rk == 1 else 0.0)
        return dict(
            mrr=mrr / tot_w,
            top1=r1 / tot_w,
            r2_mass=r2 / tot_w,
            weak_r2_25_mass=weak_tail / tot_w,
            nonweak_r2_mass=nonweak_r2 / tot_w,
            nonweak_r2_share=(nonweak_r2 / max(mrr, 1e-9)),
            by_class={c: dict(mrr=v[1] / v[0], top1=v[2] / v[0]) for c, v in sorted(by_cls.items())},
        )

    # Replay Stages 0..4
    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_data.items()}
    ord_e160 = {}
    ord_e160_v12 = {}
    for m, md in mols_data.items():
        ord_e160[m], _ = replay_e160_keep1(md["df"], include_v12=False)
        ord_e160_v12[m], _ = replay_e160_keep1(md["df"], include_v12=True, v12_w=0.50)

    # STRAT weak revert
    ord_strat = {m: (ord_base[m] if md["weak"] else ord_e160[m]) for m, md in mols_data.items()}
    ord_strat_v12 = {m: (ord_base[m] if md["weak"] else ord_e160_v12[m]) for m, md in mols_data.items()}

    # C2 Arm A (exact sanpier 0.531) and S35a
    ord_0531, aud_c2a = apply_c2_arm(mols_data, ord_strat, arm="a", include_v12=False)
    ord_s35a, aud_s35a = apply_c2_arm(mols_data, ord_strat_v12, arm="a", include_v12=True)
    # Preview C2 Arm B (ICE-covered!)
    ord_armb, aud_armb = apply_c2_arm(mols_data, ord_0531, arm="b", include_v12=False)
    ord_armb_v12, aud_armb_v12 = apply_c2_arm(mols_data, ord_s35a, arm="b", include_v12=True)

    stages = {
        "S0_v66_base": ord_base,
        "S1_e160_noSTRAT": ord_e160,
        "S2_e160_STRAT": ord_strat,
        "S3_sanpier_0531_c2a": ord_0531,
        "S4_S35a_v12xl": ord_s35a,
        "P1_C2_ArmB_4P": ord_armb,
        "P2_C2_ArmB_V12": ord_armb_v12,
    }

    print("=== P0 FIDELITY REPLAY (30/50/20 Class-Weighted | 35/45/20 | Unweighted) ===", flush=True)
    res_all = {}
    for wname, wmap in [("w30_50_20", mol_w30), ("w35_45_20", mol_w), ("unweighted", None)]:
        print(f"\n--- Weighting: {wname} ---", flush=True)
        res_all[wname] = {}
        for sname, ords in stages.items():
            r = eval_orders(ords, wmap)
            res_all[wname][sname] = r
            print(
                f"  {sname:22s}: MRR={r['mrr']:.5f} Top1={r['top1']:.5f} | "
                f"weak_R2_25={r['weak_r2_25_mass']:.5f} nonweak_R2_share={r['nonweak_r2_share']:.4f} | "
                f"C1={r['by_class']['class1']['mrr']:.4f} C2={r['by_class']['class2']['mrr']:.4f} C3={r['by_class']['class3']['mrr']:.4f}",
                flush=True,
            )

    # Check exact fidelity deltas on w30_50_20 & w35_45_20
    for wname in ("w30_50_20", "w35_45_20"):
        rw = res_all[wname]
        d_c2a = rw["S3_sanpier_0531_c2a"]["mrr"] - rw["S2_e160_STRAT"]["mrr"]
        d_s35 = rw["S4_S35a_v12xl"]["mrr"] - rw["S3_sanpier_0531_c2a"]["mrr"]
        d_armb = rw["P1_C2_ArmB_4P"]["mrr"] - rw["S3_sanpier_0531_c2a"]["mrr"]
        d_armb_v12 = rw["P2_C2_ArmB_V12"]["mrr"] - rw["S3_sanpier_0531_c2a"]["mrr"]
        print(f"\n[FIDELITY DELTAS {wname}]", flush=True)
        print(f"  C2 Arm-A vs STRAT:       {d_c2a:+.5f}  (target +0.004 +- 0.002) | fired={len(aud_c2a)} ({sum(x['delta_rr']>0 for x in aud_c2a)}W/{sum(x['delta_rr']<0 for x in aud_c2a)}L)", flush=True)
        print(f"  S35a vs sanpier 0.531:   {d_s35:+.5f}  (target < +0.0015!)", flush=True)
        print(f"  C2 Arm-B (4P) vs 0.531:  {d_armb:+.5f}  | fired={len(aud_armb)} ({sum(x['delta_rr']>0 for x in aud_armb)}W/{sum(x['delta_rr']<0 for x in aud_armb)}L)", flush=True)
        print(f"  C2 Arm-B (+V12) vs 0.531:{d_armb_v12:+.5f}  | fired={len(aud_armb_v12)} ({sum(x['delta_rr']>0 for x in aud_armb_v12)}W/{sum(x['delta_rr']<0 for x in aud_armb_v12)}L)", flush=True)

    # Build Per-Molecule Flip Ledger + Duel-Dilution Audit
    ledger_rows = []
    for m, md in mols_data.items():
        g = md["df"].iloc[ord_0531[m]].reset_index(drop=True)
        lbl = g["label"].to_numpy(dtype=np.int64)
        rr0531, rk0531 = _mrr_from_order(list(range(len(g))), lbl)
        f0 = str(g["formula"].iloc[0])
        sf_mask = (g["formula"].astype(str) == f0).to_numpy()
        v12 = _z(g["v12_c75"].to_numpy(dtype=np.float64))
        v14 = _z(g["v14_c75"].to_numpy(dtype=np.float64))
        v1214 = 0.5 * v12 + 0.5 * v14
        ice = _z(g["ice"].to_numpy(dtype=np.float64))
        gl = _z(g["gl"].to_numpy(dtype=np.float64))
        # Best same-formula challenger by V12+V14
        sf_cands = np.flatnonzero(sf_mask)
        best_v12_i = int(sf_cands[np.argmax(v12[sf_cands])]) if len(sf_cands) else 0
        best_v1214_i = int(sf_cands[np.argmax(v1214[sf_cands])]) if len(sf_cands) else 0
        ledger_rows.append(dict(
            molecule_id=m,
            true_class=md["true_class"],
            polarity=md["polarity"],
            weak=md["weak"],
            ice_covered=md["ice_covered"],
            lib_max=md["lib_max"],
            rk_0531=rk0531,
            rr_0531=rr0531,
            r1_in_train=bool(g["in_train"].iloc[0]),
            v12_disagrees=(best_v12_i != 0),
            v12_top1_is_truth=bool(lbl[best_v12_i] == 1),
            v12_margin=float(v12[best_v12_i] - v12[0]),
            v1214_disagrees=(best_v1214_i != 0),
            v1214_top1_is_truth=bool(lbl[best_v1214_i] == 1),
            v1214_margin=float(v1214[best_v1214_i] - v1214[0]),
            r1_is_truth=bool(lbl[0] == 1),
        ))
    ledger = pd.DataFrame(ledger_rows)
    ledger.to_parquet(RULER_DIR / "flip_ledger.parquet", index=False)

    print("\n=== DUEL-DILUTION AUDIT (When V12+V14 Disagrees With sanpier 0.531 Rank-1) ===", flush=True)
    for sl_name, mask in [
        ("ALL (lib<0.825)", ledger["lib_max"] < 0.825),
        ("ICE-covered non-weak (lib<0.825)", ledger["ice_covered"] & (~ledger["weak"]) & (ledger["lib_max"] < 0.825)),
        ("ICE-covered weak (lib<0.825)", ledger["ice_covered"] & ledger["weak"] & (ledger["lib_max"] < 0.825)),
        ("ICE-blind (lib<0.825)", (~ledger["ice_covered"]) & (ledger["lib_max"] < 0.825)),
        ("lib >= 0.825", ledger["lib_max"] >= 0.825),
    ]:
        sub = ledger[mask & ledger["v1214_disagrees"]]
        if len(sub) == 0:
            continue
        w_v1214 = int(sub["v1214_top1_is_truth"].sum())
        w_r1 = int(sub["r1_is_truth"].sum())
        hi_m = sub[sub["v1214_margin"] >= 1.5]
        print(
            f"  {sl_name:35s}: n_dis={len(sub):3d} | V12+14_right={w_v1214:3d} vs R1_right={w_r1:3d} "
            f"(prec={w_v1214/max(w_v1214+w_r1,1):.1%}) | margin>=1.5: n={len(hi_m):3d} "
            f"({int(hi_m['v1214_top1_is_truth'].sum())}W/{int(hi_m['r1_is_truth'].sum())}L)",
            flush=True,
        )

    # C2 4-ARM RECALL / CLASS-SPLIT CENSUS + C4 BOUNDARY CENSUS
    print("\n=== C2 RECALL/CLASS-SPLIT CENSUS & C4 0.825-BOUNDARY CENSUS ===", flush=True)
    truth_f_map = dict(zip(mols_df["ik14"].astype(str), mols_df["truth_formula"].astype(str)))
    c2_stats = dict(
        formula_r1_wrong=0, formula_r1_wrong_truth_in_top25=0, formula_r1_wrong_truth_in_top100=0,
        truth_in_r26_100=0, truth_in_r26_100_weak=0, truth_in_r26_100_nonweak=0,
        c1_total=0, c1_miss_r1=0, c1_lib_hit_correct_below_825=0,
        band_78_84_n=0, band_78_84_r1_acc=0, band_78_84_top_lib_is_truth=0,
    )
    top_lib_is_t = dict(zip(lib_df[lib_df["rank"] == 1]["molecule_id"].astype(str), lib_df[lib_df["rank"] == 1]["is_truth"].astype(bool)))

    for m, g100 in t100.groupby("molecule_id", sort=False):
        ms = str(m)
        if ms not in mols_data:
            continue
        md = mols_data[ms]
        g100 = g100.sort_values("base_rank", ascending=True)
        r1_f = str(g100["formula"].iloc[0])
        tf = truth_f_map.get(ms, "")
        pos = g100[g100["label"] == 1]
        trk = int(pos["base_rank"].iloc[0]) if len(pos) > 0 else 999

        if tf and r1_f != tf:
            c2_stats["formula_r1_wrong"] += 1
            if trk <= 25:
                c2_stats["formula_r1_wrong_truth_in_top25"] += 1
            if trk <= 100:
                c2_stats["formula_r1_wrong_truth_in_top100"] += 1
        if 26 <= trk <= 100:
            c2_stats["truth_in_r26_100"] += 1
            if md["weak"]:
                c2_stats["truth_in_r26_100_weak"] += 1
            else:
                c2_stats["truth_in_r26_100_nonweak"] += 1
        if md["true_class"] == "class1":
            c2_stats["c1_total"] += 1
            if trk != 1:
                c2_stats["c1_miss_r1"] += 1
            if md["lib_max"] < 0.825 and top_lib_is_t.get(ms, False):
                c2_stats["c1_lib_hit_correct_below_825"] += 1
        if 0.78 <= md["lib_max"] <= 0.84:
            c2_stats["band_78_84_n"] += 1
            if trk == 1:
                c2_stats["band_78_84_r1_acc"] += 1
            if top_lib_is_t.get(ms, False):
                c2_stats["band_78_84_top_lib_is_truth"] += 1

    print(json.dumps(c2_stats, indent=2), flush=True)

    # Solo model MRR comparison on P0 Top-25 (where truth in Top-25, non-class3)
    print("\n=== SOLO MODEL MRR ON P0 TOP-25 (Class 1+2 hits) ===", flush=True)
    for col in ("v66_score", "fpnet_f0_ll", "ice", "gl", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v12_bl75", "v14_c75", "v14_bl75"):
        rrs = []
        n_cov = 0
        for m, md in mols_data.items():
            if md["true_class"] == "class3":
                continue
            g = md["df"]
            if int(g["label"].sum()) == 0:
                continue
            vals = g[col].to_numpy(dtype=np.float64)
            if int(np.isfinite(vals).sum()) < 2:
                continue
            n_cov += 1
            o = np.argsort(-np.where(np.isfinite(vals), vals, -1e18), kind="mergesort")
            rr, _ = _mrr_from_order(o.tolist(), md["labels"])
            rrs.append(rr)
        print(f"  {col:12s}: MRR={np.mean(rrs):.5f} (n_cov={n_cov})", flush=True)

    report = dict(
        n_mols=len(mols_data),
        class_counts=cls_counts,
        replay=res_all,
        c2_c4_census=c2_stats,
        c2a_audit=aud_c2a,
        armb_audit=aud_armb,
        armb_v12_audit=aud_armb_v12,
    )
    out_json = RULER_DIR / "p0_fidelity_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full P0 Fidelity & Census Report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
