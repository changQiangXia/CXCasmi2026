#!/usr/bin/env python3
"""Experiment E1 (Pre-Registered 0%-Leakage Factorial):
Evaluates Route 1 (Multi-Paradigm Unanimous C2 Rank-1 Unlock) x Route 3 (MetFrag-lite + 2xS22)
strictly on 0%-leakage rulers:
  1) CV5.0 (n=1,097 Murcko-scaffold-disjoint) with REAL + SHUFFLE null controls
  2) np246 (n=246 PURE S28b production baseline) with REAL + SHUFFLE null controls

HARD RULES:
  - ZERO W1 files (cb/hard/np1500/tof2k strictly banned)
  - ZERO D2/DNX in Rank-1 or Rank 2-25 reranking
  - Pre-registered fixed thresholds / weights (ZERO fitting on np246 or CV5.0!)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
import scripts.run_s32_cdx_prelock_audit as pa

OUT_JSON = ROOT / "experiments/public_intel_1209/e1_factorial_0leak_report.json"


def _z(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    m = np.isfinite(a)
    if m.sum() < 2:
        return np.zeros_like(a)
    mu = float(a[m].mean())
    sd = float(a[m].std())
    if sd < 1e-8:
        return np.zeros_like(a)
    out = np.zeros_like(a)
    out[m] = np.clip((a[m] - mu) / sd, -4.0, 4.0)
    return out


def cluster_boot(diffs: np.ndarray, clusters: list[str], n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    by_c: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        by_c.setdefault(str(c), []).append(i)
    grps = [np.asarray(v, dtype=np.int64) for v in by_c.values()]
    G = len(grps)
    bs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = np.concatenate([grps[j] for j in rng.integers(0, G, size=G)])
        bs[b] = float(diffs[idx].mean())
    return {
        "delta": round(float(diffs.mean()), 5),
        "ci95": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)],
        "p_gt_0": round(float((bs > 0).mean()), 4),
    }


def mrr_of_order(order: list[int], lbls: list[int]) -> float:
    for r, idx in enumerate(order[:25]):
        if lbls[idx] == 1:
            return 1.0 / (r + 1)
    return 0.0


def same_formula_keep1_rerank(order: list[int], fms: list[str], score_vecs: list[np.ndarray], weights: list[float]) -> list[int]:
    """Re-ranks slots 1..K-1 ONLY within each formula group, strictly locking slot 0 (KEEP1=True)."""
    if len(order) < 3:
        return list(order)
    # Compute z-scores over the full slate for each model
    comb = np.zeros(len(fms), dtype=np.float64)
    for vec, w in zip(score_vecs, weights):
        zv = _z(vec)
        comb += float(w) * zv
    # Anchor to base rank order (like e160 H1N1: base rank + neural z)
    # Wait: keep exact same-formula slot permutation as e160!
    out = list(order)
    by_fm: dict[str, list[int]] = {}
    for pos in range(1, len(out)):
        fm = fms[out[pos]]
        by_fm.setdefault(fm, []).append(pos)
    for fm, slots in by_fm.items():
        if len(slots) < 2:
            continue
        cands = [out[p] for p in slots]
        cands_sorted = sorted(cands, key=lambda idx: (-comb[idx], order.index(idx)))
        for p, idx in zip(slots, cands_sorted):
            out[p] = idx
    return out


def apply_unanimous_c2_swap(
    order: list[int],
    fms: list[str],
    model_vecs: list[np.ndarray],
    z_thr: float,
    metfrag_vec: np.ndarray | None = None,
    require_mf_nonveto: bool = False,
    require_mf_pos_gap: float = 0.0,
    lib_max: float = 0.0,
    lib_guard: float = 0.825,
) -> tuple[list[int], bool, float]:
    """Pre-registered unanimous same-formula Rank-1 challenger swap."""
    if len(order) < 2 or lib_max >= lib_guard:
        return list(order), False, 0.0
    lead = order[0]
    fl = fms[lead]
    same = [idx for idx in order[1:25] if fl and fms[idx] == fl]
    if not same:
        return list(order), False, 0.0
    z_list = [_z(v) for v in model_vecs]
    mf_z = _z(metfrag_vec) if metfrag_vec is not None else None

    best_c = None
    best_margin = -1e9
    for c in same:
        # All neural models must be finite and agree c > lead by at least z_thr
        ok = True
        min_dz = 1e9
        for raw, zv in zip(model_vecs, z_list):
            if not (np.isfinite(raw[c]) and np.isfinite(raw[lead])):
                ok = False
                break
            dz = float(zv[c] - zv[lead])
            if dz < z_thr or float(raw[c]) <= float(raw[lead]):
                ok = False
                break
            if dz < min_dz:
                min_dz = dz
        if not ok:
            continue
        if require_mf_nonveto and metfrag_vec is not None:
            if not (np.isfinite(metfrag_vec[c]) and np.isfinite(metfrag_vec[lead])):
                continue
            if float(metfrag_vec[c]) < float(metfrag_vec[lead]) + require_mf_pos_gap:
                continue
        if min_dz > best_margin:
            best_margin = min_dz
            best_c = c
    if best_c is None:
        return list(order), False, 0.0
    out = [best_c] + [idx for idx in order if idx != best_c]
    return out, True, best_margin


def eval_cv50():
    print("=" * 80)
    print("PART 1: 0%-LEAKAGE CV5.0 (n=1,097 Murcko-scaffold-disjoint)")
    print("=" * 80)
    mols_df = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    sl = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet")
    sl["molecule_id"] = sl["molecule_id"].astype(str)
    mols_df["molecule_id"] = mols_df["molecule_id"].astype(str)
    scaf_map = dict(zip(mols_df["molecule_id"], mols_df["murcko_scaf"].astype(str)))
    pol_map = dict(zip(mols_df["molecule_id"], mols_df["polarity"].astype(str)))
    fold_map = dict(zip(mols_df["molecule_id"], mols_df["fold"].astype(str)))
    mw_map = dict(zip(mols_df["molecule_id"], mols_df["q_nm"].astype(float)))

    xp = np.load(ROOT / "experiments/s31_research_1208/cv50_xphys_scores.npz", allow_pickle=True)
    s22s2_z = np.load(ROOT / "experiments/s22-xphys-np384-s2/scores/cv50_s22s2_fwd.npz", allow_pickle=True)
    with open(ROOT / "experiments/treasure_hunt_eval_1208/cv50_physics_treasures_cache.pkl", "rb") as f:
        phys = pickle.load(f)

    # Align exact 1,097 molecules with cv50_xphys_scores & phys['real']
    # Verify alignment via slate lengths!
    from scripts.train_s31_native_slate import S31SlateStore
    store = S31SlateStore(tier="S")
    items = store.cv50_items
    assert len(items) == len(xp["s20_s2"]) == len(phys["real"]), (
        len(items), len(xp["s20_s2"]), len(phys["real"])
    )
    print(f"Aligned CV5.0 items: {len(items)} (s22s2 keys: {list(s22s2_z.keys())})")

    # Check s22s2 alignment
    s22_s2_arr = s22s2_z["real"] if "real" in s22s2_z else None
    s22_s2_sh_arr = s22s2_z["shuf"] if "shuf" in s22s2_z else None

    # Build molecule records in exact order
    recs = []
    sl_by_mid = {str(m): g.sort_values("fpnet_rank", kind="mergesort") for m, g in sl.groupby("molecule_id", sort=False)}
    for i, it in enumerate(items):
        mid = str(it["molecule_id"])
        g = sl_by_mid[mid]
        K = len(g)
        assert K == len(xp["s20_s2"][i]) == len(phys["real"][i]["P_metfrag"]), (mid, K, len(xp["s20_s2"][i]))
        fms = g["formula"].astype(str).tolist()
        lbls = g["label"].to_numpy(np.int64).tolist()
        base_fp = g["fpnet_f0_ll"].to_numpy(np.float64)
        s20_2 = np.asarray(xp["s20_s2"][i], dtype=np.float64)
        s20_3 = np.asarray(xp["s20_s3"][i], dtype=np.float64)
        s22_1 = np.asarray(xp["s22_np"][i], dtype=np.float64)
        s22_2 = np.asarray(s22_s2_arr[i], dtype=np.float64) if s22_s2_arr is not None else None
        s20_2_sh = np.asarray(xp["s20_s2_shuf"][i], dtype=np.float64)
        s20_3_sh = np.asarray(xp["s20_s3_shuf"][i], dtype=np.float64)
        s22_1_sh = np.asarray(xp["s22_np_shuf"][i], dtype=np.float64)
        mf = np.asarray(phys["real"][i]["P_metfrag"], dtype=np.float64)
        mg = np.asarray(phys["real"][i]["P_magma"], dtype=np.float64)
        mf_sh = [np.asarray(phys["shuf_seeds"][s][i]["P_metfrag"], dtype=np.float64) for s in range(len(phys["shuf_seeds"]))]
        recs.append(dict(
            mid=mid, K=K, fms=fms, lbls=lbls, base_fp=base_fp,
            s20_2=s20_2, s20_3=s20_3, s22_1=s22_1, s22_2=s22_2,
            s20_2_sh=s20_2_sh, s20_3_sh=s20_3_sh, s22_1_sh=s22_1_sh,
            mf=mf, mg=mg, mf_sh=mf_sh,
            scaf=scaf_map.get(mid, f"NO:{mid}"),
            pol=pol_map.get(mid, "unk"),
            fold=fold_map.get(mid, "unk"),
            mw=mw_map.get(mid, 0.0),
        ))

    scafs = [r["scaf"] for r in recs]
    folds = np.asarray([r["fold"] for r in recs])
    pols = np.asarray([r["pol"] for r in recs])
    mws = np.asarray([r["mw"] for r in recs])

    # Baseline A0: fpnet raw order; Baseline A1: S28b-like same-formula KEEP1 using (fpnet + 2xS20)
    a0_mrr = np.array([mrr_of_order(list(range(r["K"])), r["lbls"]) for r in recs])
    a1_orders = []
    for r in recs:
        ord1 = same_formula_keep1_rerank(
            list(range(r["K"])), r["fms"],
            [r["base_fp"], r["s20_2"], r["s20_3"]],
            [1.0, 0.5, 0.5],
        )
        a1_orders.append(ord1)
    a1_mrr = np.array([mrr_of_order(o, r["lbls"]) for o, r in zip(a1_orders, recs)])
    print(f"CV5.0 A0 (FPNet raw)          : MRR={a0_mrr.mean():.5f}")
    print(f"CV5.0 A1 (KEEP1 fp+2xS20 base): MRR={a1_mrr.mean():.5f} (d vs A0 = {a1_mrr.mean()-a0_mrr.mean():+.5f})")

    results = {"n": len(recs), "A0_fpnet": round(float(a0_mrr.mean()), 5), "A1_keep1_s20": round(float(a1_mrr.mean()), 5), "arms": {}}

    def run_arm(name, r2_models_fn, c2_fn):
        mrrs = np.empty(len(recs))
        n_swaps = r1_w = r1_l = 0
        for i, r in enumerate(recs):
            o = list(range(r["K"]))
            vecs, ws = r2_models_fn(r)
            o = same_formula_keep1_rerank(o, r["fms"], vecs, ws)
            if c2_fn is not None:
                o_new, swapped, _ = c2_fn(o, r)
                if swapped:
                    n_swaps += 1
                    m_old = mrr_of_order(o, r["lbls"])
                    m_new = mrr_of_order(o_new, r["lbls"])
                    if m_new > m_old + 1e-9:
                        r1_w += 1
                    elif m_new < m_old - 1e-9:
                        r1_l += 1
                o = o_new
            mrrs[i] = mrr_of_order(o, r["lbls"])
        diffs = mrrs - a1_mrr
        st = cluster_boot(diffs, scafs)
        by_fold = {f: round(float(diffs[folds == f].mean()), 5) for f in sorted(set(folds))}
        pos_folds = sum(v > 0 for v in by_fold.values())
        by_pol = {p: round(float(diffs[pols == p].mean()), 5) for p in sorted(set(pols))}
        prec = round(r1_w / max(1, r1_w + r1_l), 4) if n_swaps else None
        rec = dict(
            mrr=round(float(mrrs.mean()), 5), **st,
            n_swaps=n_swaps, r1_w=r1_w, r1_l=r1_l, swap_prec=prec,
            pos_folds=f"{pos_folds}/{len(by_fold)}", by_fold=by_fold, by_pol=by_pol,
            mw_ge_450=round(float(diffs[mws >= 450].mean()), 5) if (mws >= 450).any() else 0.0,
        )
        results["arms"][name] = rec
        print(
            f"  {name:34s} | MRR={rec['mrr']:.5f} d={rec['delta']:+.5f} CI={rec['ci95']} p={rec['p_gt_0']:.4f} "
            f"| swaps={n_swaps:3d} ({r1_w}W/{r1_l}L prec={prec}) | folds={rec['pos_folds']} | pol={by_pol}"
        )

    # Route 3: +2xS22 and/or +MetFrag-lite in R2-25 (KEEP1=True)
    run_arm("R3_plus_S22_R225", lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"], r["s22_1"]], [1.0, 0.5, 0.5, 0.5]), None)
    run_arm("R3_plus_MF_w015_R225", lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"], r["mf"]], [1.0, 0.5, 0.5, 0.15]), None)
    run_arm("R3_plus_MF_w025_R225", lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"], r["mf"]], [1.0, 0.5, 0.5, 0.25]), None)
    run_arm("R3_plus_S22_MF_w025_R225", lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"], r["s22_1"], r["mf"]], [1.0, 0.5, 0.5, 0.5, 0.25]), None)
    run_arm("R3_SHUF_MF_w025_R225", lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"], r["mf_sh"][0]], [1.0, 0.5, 0.5, 0.25]), None)

    # Route 1: Unanimous C2 Rank-1 unlock (2xS20 + 2xS22 = 4/4) at pre-registered z thresholds, with/without MetFrag non-veto!
    for zt in [0.5, 0.8, 1.0, 1.2, 1.5, 1.8]:
        run_arm(
            f"R1_C2_4of4_z{zt:.1f}",
            lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"]], [1.0, 0.5, 0.5]),
            lambda o, r, zt=zt: apply_unanimous_c2_swap(
                o, r["fms"], [r["s20_2"], r["s20_3"], r["s22_1"], r["s22_2"]], zt
            ),
        )
        run_arm(
            f"R1_C2_4of4_MFveto_z{zt:.1f}",
            lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"]], [1.0, 0.5, 0.5]),
            lambda o, r, zt=zt: apply_unanimous_c2_swap(
                o, r["fms"], [r["s20_2"], r["s20_3"], r["s22_1"], r["s22_2"]], zt,
                metfrag_vec=r["mf"], require_mf_nonveto=True,
            ),
        )
    # Factorial D = B + C
    run_arm(
        "D_C2_3of3_MFveto_z1.0_plus_S22MF",
        lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"], r["s22_1"], r["mf"]], [1.0, 0.5, 0.5, 0.5, 0.25]),
        lambda o, r: apply_unanimous_c2_swap(
            o, r["fms"], [r["s20_2"], r["s20_3"], r["s22_1"]], 1.0,
            metfrag_vec=r["mf"], require_mf_nonveto=True,
        ),
    )
    # Shuffle Null for C2
    run_arm(
        "R1_SHUF_C2_3of3_z1.0",
        lambda r: ([r["base_fp"], r["s20_2"], r["s20_3"]], [1.0, 0.5, 0.5]),
        lambda o, r: apply_unanimous_c2_swap(o, r["fms"], [r["s20_2_sh"], r["s20_3_sh"], r["s22_1_sh"]], 1.0),
    )
    return results


def eval_np246():
    print("\n" + "=" * 80)
    print("PART 2: 0%-LEAKAGE np246 (n=246 PURE S28b production baseline)")
    print("=" * 80)
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s20_2_np = pa.load_score_dict(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/np246_fwd.parquet", ("xphys_fwd",))
    s20_3_np = pa.load_score_dict(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/np246_fwd.parquet", ("xphys_fwd",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))

    with open(ROOT / "experiments/treasure_hunt_eval_1208/panels_physics_cache.pkl", "rb") as f:
        pp = pickle.load(f)["np246_base_fp25"]

    np_mids, np_md, np_scafs, np_pols, np_mws = [], {}, [], [], []
    mf_by_mid = {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        tr = top100.loc[(top100["molecule_id"].astype(str) == ms) & (top100["is_truth"] == 1), "smiles"]
        sc = pa.murcko_scaf(str(tr.iloc[0])) if len(tr) else ""
        np_scafs.append(sc if sc else f"NO:{ms}")
        np_pols.append(str(g["polarity"].iloc[0]))
        np_mws.append(float(g["exact_mass"].median()))
        np_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm,
            ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            s20_s2=s20_2_np.get(ms, {}), s20_s3=s20_3_np.get(ms, {}),
            s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}),
        )
        # MetFrag-lite array aligned to smis
        p_rec = pp.get(ms, {})
        mf_arr = np.asarray(p_rec.get("P_metfrag", np.full(len(smis), np.nan)), dtype=np.float64)
        if len(mf_arr) != len(smis):
            mf_arr = np.full(len(smis), np.nan, dtype=np.float64)
        mf_by_mid[ms] = mf_arr
        np_md[ms]["metfrag"] = dict(zip(smis, mf_arr))

    # Check s20 coverage
    s20_cov = sum(len(np_md[m]["s20_s2"]) > 0 for m in np_mids)
    s22_cov = sum(len(np_md[m]["s22_s1"]) > 0 for m in np_mids)
    mf_cov = sum(np.isfinite(mf_by_mid[m]).any() for m in np_mids)
    print(f"np246 coverage: n={len(np_mids)}, s20_s2={s20_cov}, s22_s1={s22_cov}, metfrag={mf_cov}")

    # Pure S28b baseline (e160 + c2a; note e160 already runs V10+V9+V7CP+V11 KEEP1, c2a runs cap=15 4/4 R1 swap!)
    e_28 = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=[])
    c2_28 = pa.run_c2a_multi(e_28, np_md)[0]
    base_mrr = np.array([mrr_of_order(c2_28[m], np_md[m]["lbls"]) for m in np_mids])
    pols = np.asarray(np_pols)
    mws = np.asarray(np_mws)
    libs = np.asarray([np_md[m]["lib_max"] for m in np_mids])
    print(f"np246 PURE S28b base: MRR={base_mrr.mean():.5f} (R@25={int((base_mrr>0).sum())}/246, R@1={int((base_mrr==1.0).sum())}/246)")

    results = {"n": len(np_mids), "pure_s28b_mrr": round(float(base_mrr.mean()), 5), "arms": {}}

    def get_vec(d_map, smis):
        return np.array([float(d_map.get(s, np.nan)) for s in smis], dtype=np.float64)

    def eval_orders(name, orders_by_mid, swapped_mids=None):
        mrrs = np.array([mrr_of_order(orders_by_mid[m], np_md[m]["lbls"]) for m in np_mids])
        diffs = mrrs - base_mrr
        st = cluster_boot(diffs, np_scafs)
        nW = int((diffs > 1e-9).sum())
        nL = int((diffs < -1e-9).sum())
        r1_chg = sum(orders_by_mid[m][0] != c2_28[m][0] for m in np_mids)
        r1_w = sum((orders_by_mid[m][0] != c2_28[m][0]) and (mrrs[i] > base_mrr[i] + 1e-9) for i, m in enumerate(np_mids))
        r1_l = sum((orders_by_mid[m][0] != c2_28[m][0]) and (mrrs[i] < base_mrr[i] - 1e-9) for i, m in enumerate(np_mids))
        by_pol = {p: round(float(diffs[pols == p].mean()), 5) for p in sorted(set(pols))}
        by_lib = {
            "lt050": round(float(diffs[libs < 0.50].mean()), 5),
            "050_0825": round(float(diffs[(libs >= 0.50) & (libs < 0.825)].mean()), 5),
            "ge0825": round(float(diffs[libs >= 0.825].mean()), 5),
        }
        rec = dict(
            mrr=round(float(mrrs.mean()), 5), **st,
            W=nW, L=nL, r1_chg=r1_chg, r1_w=r1_w, r1_l=r1_l,
            r1_prec=round(r1_w / max(1, r1_w + r1_l), 4) if r1_chg else None,
            by_pol=by_pol, by_lib=by_lib,
            mw_ge_450=round(float(diffs[mws >= 450].mean()), 5),
        )
        results["arms"][name] = rec
        print(
            f"  {name:36s} | MRR={rec['mrr']:.5f} d={rec['delta']:+.5f} CI={rec['ci95']} p={rec['p_gt_0']:.4f} "
            f"| {nW}W/{nL}L | R1={r1_chg}({r1_w}W/{r1_l}L p={rec['r1_prec']}) | pol={by_pol}"
        )

    # 1) Route 3: Add MetFrag-lite and/or 2xS22 to e160 (KEEP1=True, before c2a)
    for w_mf in [0.10, 0.15, 0.25]:
        e_mf = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=[("metfrag", w_mf)])
        c_mf = pa.run_c2a_multi(e_mf, np_md)[0]
        eval_orders(f"R3_e160_plus_MF_w{w_mf:.2f}", c_mf)

    for w_s22 in [0.25, 0.40]:
        e_s22 = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=[("s22_s1", w_s22), ("s22_s2", w_s22)])
        c_s22 = pa.run_c2a_multi(e_s22, np_md)[0]
        eval_orders(f"R3_e160_plus_2xS22_w{w_s22:.2f}", c_s22)

    # Combined 2xS22 + MetFrag in e160 R2-25
    e_both = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=[("s22_s1", 0.30), ("s22_s2", 0.30), ("metfrag", 0.15)])
    c_both = pa.run_c2a_multi(e_both, np_md)[0]
    eval_orders("R3_e160_plus_2xS22_030_MF_015", c_both)

    # 2) Route 1: Multi-paradigm Unanimous C2 Rank-1 Unlock on top of PURE S28b!
    # Scorers: 4P (V10, V9, V7CP, V11) + 2xS20 + 2xS22 = 8 scorers (or 4P + 2xS22 = 6 scorers), with/without MetFrag non-veto!
    for zt in [0.5, 0.8, 1.0, 1.2, 1.5]:
        for use_mf in [False, True]:
            ords_6 = {}
            ords_8 = {}
            for m in np_mids:
                md = np_md[m]
                smis = md["smis"]
                v4 = [get_vec(d, smis) for d in md["n4"]]
                v_s22 = [get_vec(md["s22_s1"], smis), get_vec(md["s22_s2"], smis)]
                v_s20 = [get_vec(md["s20_s2"], smis), get_vec(md["s20_s3"], smis)] if s20_cov == len(np_mids) else []
                o6, _, _ = apply_unanimous_c2_swap(
                    c2_28[m], md["fms"], v4 + v_s22, zt,
                    metfrag_vec=mf_by_mid[m], require_mf_nonveto=use_mf, lib_max=md["lib_max"], lib_guard=0.825,
                )
                ords_6[m] = o6
                if v_s20:
                    o8, _, _ = apply_unanimous_c2_swap(
                        c2_28[m], md["fms"], v4 + v_s22 + v_s20, zt,
                        metfrag_vec=mf_by_mid[m], require_mf_nonveto=use_mf, lib_max=md["lib_max"], lib_guard=0.825,
                    )
                    ords_8[m] = o8
            tag = "MFveto" if use_mf else "noMF"
            eval_orders(f"R1_C2_4P2S22_{tag}_z{zt:.1f}", ords_6)
            if ords_8:
                eval_orders(f"R1_C2_4P2S222S20_{tag}_z{zt:.1f}", ords_8)

    # 3) Factorial D: R3 (2xS22 + MF) + R1 (C2 4P+2S22+2S20 MFveto z=0.8 & z=1.0)
    for zt in [0.8, 1.0]:
        ords_d = {}
        for m in np_mids:
            md = np_md[m]
            smis = md["smis"]
            v4 = [get_vec(d, smis) for d in md["n4"]]
            v_s22 = [get_vec(md["s22_s1"], smis), get_vec(md["s22_s2"], smis)]
            v_s20 = [get_vec(md["s20_s2"], smis), get_vec(md["s20_s3"], smis)] if s20_cov == len(np_mids) else []
            od, _, _ = apply_unanimous_c2_swap(
                c_both[m], md["fms"], v4 + v_s22 + v_s20, zt,
                metfrag_vec=mf_by_mid[m], require_mf_nonveto=True, lib_max=md["lib_max"], lib_guard=0.825,
            )
            ords_d[m] = od
        eval_orders(f"D_R3_plus_R1_8of8_MFveto_z{zt:.1f}", ords_d)

    # 4) Shuffle null on np246 (permute candidate scores within each molecule)
    rng = np.random.default_rng(42)
    ords_sh = {}
    for m in np_mids:
        md = np_md[m]
        smis = md["smis"]
        perm = rng.permutation(len(smis))
        v4 = [get_vec(d, smis)[perm] for d in md["n4"]]
        v_s22 = [get_vec(md["s22_s1"], smis)[perm], get_vec(md["s22_s2"], smis)[perm]]
        osh, _, _ = apply_unanimous_c2_swap(
            c2_28[m], md["fms"], v4 + v_s22, 0.8,
            metfrag_vec=mf_by_mid[m][perm], require_mf_nonveto=True, lib_max=md["lib_max"], lib_guard=0.825,
        )
        ords_sh[m] = osh
    eval_orders("SHUF_R1_C2_6of6_MFveto_z0.8", ords_sh)
    return results


def main():
    t0 = time.time()
    r_cv50 = eval_cv50()
    r_np246 = eval_np246()
    out = {"elapsed_s": round(time.time() - t0, 2), "cv50": r_cv50, "np246": r_np246}
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nSaved E1 factorial report to {OUT_JSON} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
