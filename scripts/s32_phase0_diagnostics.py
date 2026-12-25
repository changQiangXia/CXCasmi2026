#!/usr/bin/env python3
"""S32 Phase-0 Fast Diagnostic Triad (Strictly Read-Only on Frozen Rulers!):
  - Exp 0A: Official Tautomer-Canonical IK14 Slot Duplicate Audit across ALL panels & np246 Top-25/Top-100
  - Exp 0B: Shadow Candidate Recall Census across np246 (Top-25 vs Top-60 vs Top-100) & CV5.0 (nm_window vs Top-25)
  - Exp 0C: Detailed Anatomy of Frozen `cb` (13 misses: 8 ICE + 5 hilib) & `np246` (26 hilib misses) + Gray-Zone `[0.70, 0.95]`

Outputs: `experiments/s32_research/phase0_diagnostics.json`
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

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import (
    CV42_SCORES,
    CV50_SLATES,
    EXPECTED_CV50_SHA,
    JN_SCORES,
    S20_S2_DIR,
    S20_S3_DIR,
    SC_DIR,
    _build_arm_25_df,
    _col_dict,
    _load_score_pq,
    cv3,
    load_score_dict,
    run_c2a_multi,
    run_d6_general,
    run_e160_ext,
    run_post_d6_4px_overflow,
)

OUT_DIR = ROOT / "experiments/s32_research"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _taut_worker(chunk: list[str]) -> list[tuple[str, str | None, str | None]]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    te.SetMaxTautomers(64)
    te.SetMaxTransforms(64)
    te.SetRemoveSp3Stereo(False)
    te.SetRemoveBondStereo(False)
    out = []
    for s in chunk:
        raw_k, taut_k = None, None
        try:
            m = Chem.MolFromSmiles(s) if s else None
            if m is not None:
                raw_k = Chem.MolToInchiKey(m)[:14]
                if m.GetNumHeavyAtoms() <= 60:
                    cm = te.Canonicalize(m)
                    taut_k = Chem.MolToInchiKey(cm)[:14]
                else:
                    taut_k = raw_k
        except Exception:
            pass
        out.append((s, raw_k, taut_k))
    return out


def batch_official_keys(smiles_list: list[str]) -> dict[str, str | None]:
    from concurrent.futures import ProcessPoolExecutor
    uniq = list(dict.fromkeys(smiles_list))
    if not uniq:
        return {}
    n_workers = 8
    chunks = [uniq[i::n_workers] for i in range(n_workers)]
    chunks = [c for c in chunks if c]
    cache: dict[str, str | None] = {}
    with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
        for res in ex.map(_taut_worker, chunks):
            for s, raw_k, taut_k in res:
                cache[s] = taut_k or raw_k
    return cache


def exp_0a_ik14_audit() -> dict:
    print("\n================ [EXP 0A] OFFICIAL TAUTOMER-IK14 DUPLICATE SLOT AUDIT ================", flush=True)
    res = {}
    panels = cv3.load_base_panels()
    # Collect all SMILES needed (up to top 40 per mol for panels, full top100 for np246)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    all_smis = set(top100["smiles"].astype(str).tolist())
    for pname in ("cb", "hard", "np1500", "tof2k"):
        all_smis.update(panels[pname]["smiles"].astype(str).tolist())
    t0 = time.time()
    kmap = batch_official_keys(list(all_smis))
    print(f"  [IK14 batch computed {len(kmap)} unique SMILES in {time.time()-t0:.1f}s]", flush=True)
    key14 = lambda s: kmap.get(s)

    for pname in ("cb", "hard", "np1500", "tof2k"):
        df = panels[pname]
        n_mols = 0
        n_mols_with_dup = 0
        total_dup_slots = 0
        dup_before_truth = 0
        mrr_raw, mrr_dedup = [], []
        for mid, g in df.groupby("molecule_id", sort=False):
            n_mols += 1
            if pname == "cb":
                g = g.sort_values("baseline_rank", kind="stable")
            elif pname == "tof2k":
                g = g.sort_values("dreams_v34_cos", ascending=False, kind="stable")
            smis = g["smiles"].astype(str).tolist()
            lbls = g["label"].to_numpy(dtype=np.int64).tolist()
            keys = [key14(s) for s in smis]
            top25_k = keys[:25]
            top25_l = lbls[:25]
            seen = set()
            dups = 0
            dedup_l = []
            for k, lb in zip(keys, lbls):
                if k is None:
                    continue
                if k in seen:
                    if len(dedup_l) < 25:
                        dups += 1
                    continue
                seen.add(k)
                dedup_l.append(lb)
                if len(dedup_l) >= 25:
                    break
            # Check raw top25 duplicates
            seen25 = set()
            dups25 = 0
            for k in top25_k:
                if k is not None:
                    if k in seen25:
                        dups25 += 1
                    else:
                        seen25.add(k)
            if dups25 > 0:
                n_mols_with_dup += 1
                total_dup_slots += dups25
            t_raw = next((i for i, y in enumerate(top25_l) if y == 1), -1)
            t_dd = next((i for i, y in enumerate(dedup_l) if y == 1), -1)
            rr_r = 1.0 / (t_raw + 1) if t_raw >= 0 else 0.0
            rr_d = 1.0 / (t_dd + 1) if t_dd >= 0 else 0.0
            if rr_d > rr_r + 1e-12:
                dup_before_truth += 1
            mrr_raw.append(rr_r)
            mrr_dedup.append(rr_d)
        r = dict(
            n_mols=n_mols,
            n_mols_with_dup=n_mols_with_dup,
            pct_mols_with_dup=round(100.0 * n_mols_with_dup / n_mols, 2),
            total_dup_slots=total_dup_slots,
            n_truth_helped=dup_before_truth,
            mrr_raw=round(float(np.mean(mrr_raw)), 5),
            mrr_dedup=round(float(np.mean(mrr_dedup)), 5),
            delta_mrr=round(float(np.mean(mrr_dedup) - np.mean(mrr_raw)), 5),
        )
        res[pname] = r
        print(f"  [{pname:6s}] dup_mols={n_mols_with_dup}/{n_mols} ({r['pct_mols_with_dup']}%) | dup_slots={total_dup_slots} | helped={dup_before_truth} | dMRR={r['delta_mrr']:+.5f}", flush=True)

    # Also check np246 Top-25 & Top-100!
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    for arm_name, col_opt in [("np246_base", None), ("np246_d2_05dnx", "blend_d2_05dnx")]:
        n_mols = 0; n_dup25 = 0; n_dup100 = 0; slots25 = 0; slots100 = 0; helped = 0
        mrr_r, mrr_d = [], []
        for mid, g in top100.groupby("molecule_id", sort=False):
            n_mols += 1
            if col_opt is not None:
                g = g.sort_values(col_opt, ascending=False, kind="mergesort")
            smis = g["smiles"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            keys = [key14(s) for s in smis]
            # Check raw top25 dups
            s25, d25 = set(), 0
            for k in keys[:25]:
                if k is not None:
                    if k in s25: d25 += 1
                    else: s25.add(k)
            s100, d100 = set(), 0
            for k in keys:
                if k is not None:
                    if k in s100: d100 += 1
                    else: s100.add(k)
            if d25 > 0: n_dup25 += 1; slots25 += d25
            if d100 > 0: n_dup100 += 1; slots100 += d100
            # Deduplicate full top100 -> take top25 unique IK14!
            seen, ded_l = set(), []
            for k, lb in zip(keys, lbls):
                if k is None or k in seen:
                    continue
                seen.add(k)
                ded_l.append(lb)
                if len(ded_l) >= 25:
                    break
            t_r = next((i for i, y in enumerate(lbls[:25]) if y == 1), -1)
            t_d = next((i for i, y in enumerate(ded_l) if y == 1), -1)
            rr0 = 1.0 / (t_r + 1) if t_r >= 0 else 0.0
            rr1 = 1.0 / (t_d + 1) if t_d >= 0 else 0.0
            if rr1 > rr0 + 1e-12: helped += 1
            mrr_r.append(rr0); mrr_d.append(rr1)
        r = dict(
            n_mols=n_mols, dup25_mols=n_dup25, dup25_slots=slots25,
            dup100_mols=n_dup100, dup100_slots=slots100, helped=helped,
            mrr_raw=round(float(np.mean(mrr_r)), 5), mrr_dedup=round(float(np.mean(mrr_d)), 5),
            delta_mrr=round(float(np.mean(mrr_d) - np.mean(mrr_r)), 5),
        )
        res[arm_name] = r
        print(f"  [{arm_name:14s}] dup25={n_dup25}/{n_mols} ({slots25} slots) | dup100={n_dup100}/{n_mols} ({slots100} slots) | helped={helped} | dMRR={r['delta_mrr']:+.5f}", flush=True)

    # Check live S30a smoke submission too if available!
    s30a_sub = ROOT / "remote_outputs/s19_v4_smoke/submission.csv"
    if s30a_sub.is_file():
        df_s = pd.read_csv(s30a_sub, dtype=str, keep_default_na=False)
        n_live, n_d, tot_d = 0, 0, 0
        for mid, raw in df_s.itertuples(index=False, name=None):
            cs = [t.strip() for t in str(raw).split(";") if t.strip()]
            if len(cs) < 2 or cs[0] == "C":
                continue
            n_live += 1
            ks = [key14(s) for s in cs[:25]]
            s25, d25 = set(), 0
            for k in ks:
                if k is not None:
                    if k in s25: d25 += 1
                    else: s25.add(k)
            if d25 > 0: n_d += 1; tot_d += d25
        res["live_smoke12"] = dict(n_live=n_live, dup_mols=n_d, dup_slots=tot_d)
        print(f"  [live_smoke12] dup_mols={n_d}/{n_live} dup_slots={tot_d}", flush=True)
    return res


def exp_0b_recall_census() -> dict:
    print("\n================ [EXP 0B] SHADOW CANDIDATE RECALL CENSUS ================", flush=True)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    res = {"np246": {}, "cv50": {}}
    # Analyze where truth sits in top100 for each ranking column!
    cols = {
        "orig_pc_order": None,
        "d2_ll_fp32": "d2_ll_fp32",
        "dnx_2seed_fp32": "dnx_2seed_fp32",
        "blend_d2_05dnx": "blend_d2_05dnx",
    }
    # Also check union of Top-25 across sources!
    in25_sets = {}
    for name, col in cols.items():
        r25 = r40 = r60 = r100 = 0
        mids_in25 = set()
        for mid, g in top100.groupby("molecule_id", sort=False):
            if col is not None:
                g = g.sort_values(col, ascending=False, kind="mergesort")
            lbls = g["is_truth"].to_numpy(dtype=np.int64)
            t = int(np.flatnonzero(lbls == 1)[0]) if (lbls == 1).any() else -1
            if t >= 0:
                r100 += 1
                if t < 60: r60 += 1
                if t < 40: r40 += 1
                if t < 25: r25 += 1; mids_in25.add(str(mid))
        in25_sets[name] = mids_in25
        res["np246"][name] = dict(
            r25=r25, r40=r40, r60=r60, r100=r100,
            pct25=round(100 * r25 / 246, 2), pct60=round(100 * r60 / 246, 2), pct100=round(100 * r100 / 246, 2),
        )
        print(f"  [np246 | {name:16s}] R@25={r25}/246 ({100*r25/246:.1f}%) | R@40={r40} ({100*r40/246:.1f}%) | R@60={r60} ({100*r60/246:.1f}%) | R@100={r100} ({100*r100/246:.1f}%)", flush=True)

    # Check union Top-25 (orig ∪ blend) and gap between blend@25 (214) and top100 (230): 16 truths in ranks 26..100!
    u_orig_blend = in25_sets["orig_pc_order"] | in25_sets["blend_d2_05dnx"]
    u_all = in25_sets["orig_pc_order"] | in25_sets["d2_ll_fp32"] | in25_sets["dnx_2seed_fp32"] | in25_sets["blend_d2_05dnx"]
    res["np246"]["union_orig_blend_r25"] = len(u_orig_blend)
    res["np246"]["union_all_4_r25"] = len(u_all)
    res["np246"]["extra_in_orig_only_vs_blend"] = len(in25_sets["orig_pc_order"] - in25_sets["blend_d2_05dnx"])
    res["np246"]["extra_in_26_to_100_beyond_blend25"] = res["np246"]["blend_d2_05dnx"]["r100"] - res["np246"]["blend_d2_05dnx"]["r25"]
    print(f"  [np246 UNION] orig∪blend R@25={len(u_orig_blend)}/246 (+{len(u_orig_blend)-len(in25_sets['blend_d2_05dnx'])} vs blend25, +{len(u_orig_blend)-len(in25_sets['orig_pc_order'])} vs orig25) | orig-only={res['np246']['extra_in_orig_only_vs_blend']} | 26..100 ceiling=+{res['np246']['extra_in_26_to_100_beyond_blend25']} (+{100*res['np246']['extra_in_26_to_100_beyond_blend25']/246:.1f}pp)", flush=True)

    # CV5.0 manifest summary
    cv5_man = json.loads((ROOT / "experiments/cv50_ruler/cv50_manifest.json").read_text(encoding="utf-8"))
    res["cv50"] = dict(
        n_mols=cv5_man["n_molecules"],
        truth_in_nm_window=cv5_man["truth_in_query_nm_window"],
        truth_in_fpnet_f0_top25=cv5_man["truth_in_fpnet_f0_top25"],
        lost_inside_v2pool_beyond_top25=cv5_man["truth_in_query_nm_window"] - cv5_man["truth_in_fpnet_f0_top25"],
        absent_from_v2pool_nm_window=cv5_man["n_molecules"] - cv5_man["truth_in_query_nm_window"],
    )
    print(f"  [CV5.0] n={cv5_man['n_molecules']} | in_v2pool_nm_win={cv5_man['truth_in_query_nm_window']} ({100*cv5_man['truth_in_query_nm_window']/cv5_man['n_molecules']:.1f}%) | in_fpnet_top25={cv5_man['truth_in_fpnet_f0_top25']} ({100*cv5_man['truth_in_fpnet_f0_top25']/cv5_man['n_molecules']:.1f}%) | lost_in_v2pool_tail={res['cv50']['lost_inside_v2pool_beyond_top25']} ({100*res['cv50']['lost_inside_v2pool_beyond_top25']/cv5_man['n_molecules']:.2f}pp) | absent_from_v2pool={res['cv50']['absent_from_v2pool_nm_window']}", flush=True)
    return res


def exp_0c_gray_zone_anatomy() -> dict:
    print("\n================ [EXP 0C] `cb` (13 MISSES) & `np246` `hilib` GRAY-ZONE ANATOMY ================", flush=True)
    panels = cv3.load_base_panels()
    df_cb = panels["cb"]
    jn_cb = {n: _load_score_pq(JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2 = load_score_dict(S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3 = load_score_dict(S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1 = load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2 = load_score_dict(SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    ice_cb, gl_cb = _col_dict(df_cb, "ice"), _col_dict(df_cb, "gl")

    cb_misses = []
    cb_lib_bins = Counter()
    for mid, g in df_cb.groupby("molecule_id", sort=False):
        ms = str(mid)
        g = g.sort_values("baseline_rank", kind="stable")
        smis = g["smiles"].astype(str).tolist()[:25]
        fms = g["formula"].astype(str).tolist()[:25]
        lbls = g["label"].to_numpy(dtype=np.int64)[:25]
        lm = float(g["library_max"].max()) if np.isfinite(g["library_max"].max()) else 0.0
        b_lbl = "<0.75" if lm < 0.75 else ("0.75-0.825" if lm < 0.825 else ("0.825-0.90" if lm < 0.90 else ">=0.90"))
        cb_lib_bins[b_lbl] += 1
        t = int(np.flatnonzero(lbls == 1)[0]) if (lbls == 1).any() else -1
        if t <= 0:
            continue
        lead, truth = smis[0], smis[t]
        id_, gd_ = ice_cb.get(ms, {}), gl_cb.get(ms, {})
        has_ig = any(v is not None for v in id_.values()) or any(v is not None for v in gd_.values())
        n4_beats = sum(1 for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv") if jn_cb[k].get(ms, {}).get(truth, -1e9) > jn_cb[k].get(ms, {}).get(lead, 1e9))
        x4_beats = sum(1 for d in (s20_2, s20_3, s22_1, s22_2) if d.get(ms, {}).get(truth, -1e9) > d.get(ms, {}).get(lead, 1e9))
        ice_beat = (id_.get(truth) is not None and id_.get(lead) is not None and id_[truth] > id_[lead])
        gl_beat = (gd_.get(truth) is not None and gd_.get(lead) is not None and gd_[truth] > gd_[lead])
        rec = dict(
            mid=ms, truth_rank=t + 1, same_fm=(fms[t] == fms[0]), lib_max=round(lm, 4),
            has_ig=has_ig, n4_beats=n4_beats, x4_beats=x4_beats, ice_beat=ice_beat, gl_beat=gl_beat,
        )
        cb_misses.append(rec)
        print(f"  [cb MISS] {ms:14s} rank={t+1:2d} sameFM={str(rec['same_fm']):5s} lib={lm:.3f} ig={str(has_ig):5s} | 4P={n4_beats}/4 4xX={x4_beats}/4 ICE={int(ice_beat)} GL={int(gl_beat)}", flush=True)
    print(f"  [cb lib_max bins] {dict(cb_lib_bins)}", flush=True)

    # Also check np246_d2_05dnx lib_max distribution & hilib misses!
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    df_np = _build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = load_score_dict(CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = load_score_dict(SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))

    np_bins = {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(dtype=np.int64)
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        b_lbl = "<0.75" if lm < 0.75 else ("0.75-0.825" if lm < 0.825 else ("0.825-0.90" if lm < 0.90 else ">=0.90"))
        st = np_bins.setdefault(b_lbl, {"n": 0, "r1_hit": 0, "samefm_miss": 0, "miss_4p4_x2": 0})
        st["n"] += 1
        t = int(np.flatnonzero(lbls == 1)[0]) if (lbls == 1).any() else -1
        if t == 0:
            st["r1_hit"] += 1
        elif t > 0 and fms[t] == fms[0]:
            st["samefm_miss"] += 1
            lead, truth = smis[0], smis[t]
            n4b = sum(1 for d in (v10_np, v9_np, v7cp_np, v11_np) if d.get(ms, {}).get(truth, -1e9) > d.get(ms, {}).get(lead, 1e9))
            x2b = sum(1 for d in (s22_1_np, s22_2_np) if d.get(ms, {}).get(truth, -1e9) > d.get(ms, {}).get(lead, 1e9))
            if n4b == 4 and x2b == 2:
                st["miss_4p4_x2"] += 1
    print(f"  [np246_d2_05dnx lib_max bins] {json.dumps(np_bins, sort_keys=True)}", flush=True)
    return dict(cb_lib_bins=dict(cb_lib_bins), cb_misses=cb_misses, np246_lib_bins=np_bins)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    r0a = exp_0a_ik14_audit()
    r0b = exp_0b_recall_census()
    r0c = exp_0c_gray_zone_anatomy()

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    out = dict(exp0a_ik14=r0a, exp0b_recall=r0b, exp0c_gray_zone=r0c, elapsed_s=round(time.time() - t0, 1))
    out_p = OUT_DIR / "phase0_diagnostics.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== PHASE-0 DIAGNOSTICS COMPLETE ({out['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
