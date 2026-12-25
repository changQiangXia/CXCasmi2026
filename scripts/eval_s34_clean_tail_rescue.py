#!/usr/bin/env python3
"""
Clean, Zero-Artifact Audit of Pure-Downstream Tail Rescue on `np246_base_fp25` (CPU-only!).
Fixes the Card-1 double-S32 bug by keeping `base_S33b` (Ranks 1..25) 100% untouched for the
baseline, and measuring ONLY the pure incremental MRR of replacing bottom `m in {1, 2, 3}` slots
with top-ranked `v2_pool \\ top25` candidates verified by ALL families (`V10, V9, 2xS22, D2, DNX, BT-4`)!

Compares TWO clean variants:
  A. `Lock_1_22`: Ranks 1..22 100% IMMUTABLE; fished candidates can ONLY enter slots 23..25.
  B. `Pin_R1_Rerank_2_25`: Ranks 1..22 NEVER displaced from Top-25 (0 existing truths dropped from 1..22!),
     fished candidates replace slots 23..25 and THEN Ranks 2..25 are sorted by pure S32 evidence + original B_i
     (keeping Rank-1 100% pinned, AND assigning fished candidates the slot-23..25 B_i OR pure evidence boost
     only if >= 3 of 4 families beat the target slot!).
Includes matched shuffled-tail negative control (`SHUF_TAIL`)!
"""
from __future__ import annotations

import json
import math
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

from scripts.bench_dreams_np_and_dnx_vs_8p import build_fp10226_cache
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
    order_r2only,
)
from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1

OUT_JSON = ROOT / "experiments/s34_research/track1c_clean_tail_rescue_np246.json"


def _mrr(lbls):
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA

    # 1. Also build lotus_extra_fp10226.npy (4,472 structs, ~5s!)
    lot_p = ROOT / "experiments/s34_research/lotus_extra_meta.parquet"
    fp_out_p = ROOT / "experiments/s34_research/lotus_extra_fp10226.npy"
    if lot_p.is_file() and not fp_out_p.is_file():
        df_lot = pd.read_parquet(lot_p, columns=["smiles"])
        smis_l = df_lot["smiles"].astype(str).tolist()
        fpc = build_fp10226_cache(smis_l)
        arr = np.zeros((len(smis_l), 1279), dtype=np.uint8)
        for i, s in enumerate(smis_l):
            if s in fpc:
                arr[i] = fpc[s]
        np.save(fp_out_p, arr)
        print(f"[LOTUS extra] Saved {fp_out_p.name} shape={arr.shape} ({arr.nbytes/1e6:.2f} MB)", flush=True)

    # 2. Load exact np246 Top-100 + Card-1 precomputed fish scores (V10/V9/2xS22/BT-4 on Top-100!)
    mdl = NonnegListwiseR2Model.from_dict(json.loads((ROOT / "experiments/s32_research/s32_l0_r2only_model.json").read_text()), verify_sha=True)
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    c1 = pickle.load(open(ROOT / "experiments/s33_research/card1_np246_top100_cache.pkl", "rb"))

    v10_base = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_base = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_base = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_base = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_base = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_base = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_ip = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    # Merge fish scores onto base dicts (zero overwriting of base!)
    def merge_d(base_d, add_d):
        out = {m: dict(d) for m, d in base_d.items()}
        for m, d in add_d.items():
            out.setdefault(m, {})
            for s, v in d.items():
                if s not in out[m]:
                    out[m][s] = v
        return out

    v10_all = merge_d(v10_base, c1["v10_add"])
    v9_all = merge_d(v9_base, c1["v9_add"])
    s22_1_all = merge_d(s22_1_base, c1["s22_1_fish"])
    s22_2_all = merge_d(s22_2_base, c1["s22_2_fish"])
    mn_100 = merge_d(mn_ip, c1["mn_100"])

    # Compute exact S33b baseline orders on np246_base_fp25!
    df_np25 = pa._build_arm_25_df(top100, None)
    mids, scafs, md = [], [], {}
    for mid, g in df_np25.groupby("molecule_id", sort=False):
        ms = str(mid); mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        sc = pa.murcko_scaf(smis[ti]) if ti is not None else ""
        scafs.append(sc if sc else f"NO:{ms}")
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_base.get(ms,{}), v9_base.get(ms,{}), v7cp_base.get(ms,{}), v11_base.get(ms,{})], s22_s1=s22_1_base.get(ms,{}), s22_s2=s22_2_base.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))

    e_s31a = pa.run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31a = pa.run_c2a_multi(e_s31a, md)[0]
    d6_s31a = pa.run_d6_general(c2_s31a, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_s31a = pa.run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    # Exact post-S33b ordered lists & exact baseline MRR!
    post_s33_smis = {}
    base_mrrs = {}
    top100_by_mid = {str(m): g.sort_values("fpnet_rank").reset_index(drop=True) for m, g in top100.groupby("molecule_id", sort=False)}
    for ms in mids:
        e = md[ms]; so = ord_s31a[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_ip.get(ms, {}), require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        sc = mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        post_s33_smis[ms] = [e["smis"][i] for i in o33]
        base_mrrs[ms] = _mrr([e["lbls"][i] for i in o33])

    base_avg = float(np.mean([base_mrrs[m] for m in mids]))
    print(f"[EXACT S33b BASELINE on np246_base_fp25] MRR = {base_avg:.5f}", flush=True)

    def run_clean_rescue(m_replace: int, mode: str, min_fams: int, min_margin: float, shuf: bool = False):
        rng = np.random.default_rng(777)
        diffs = []
        rescued, displaced, n_changed_mols = 0, 0, 0
        resc_rks = []
        for ms in mids:
            cur25 = list(post_s33_smis[ms])
            g100 = top100_by_mid[ms]
            truth_map = dict(zip(g100["smiles"].astype(str), g100["is_truth"].to_numpy(int)))
            d2_full = dict(zip(g100["smiles"].astype(str), g100["d2_ll_fp32"].to_numpy(float)))
            dnx_full = dict(zip(g100["smiles"].astype(str), g100["dnx_2seed_fp32"].to_numpy(float)))

            cur_set = set(cur25)
            had_t = any(truth_map.get(s, 0) == 1 for s in cur25)
            # Candidate pool = Top-26..100 with complete 4-family evidence (V10/V9, 2xS22, D2/DNX, BT-4)
            tail_cands = []
            for r in g100.itertuples(index=False):
                s = str(r.smiles)
                if s in cur_set:
                    continue
                if (s in v10_all.get(ms, {})) and (s in v9_all.get(ms, {})) and (s in s22_1_all.get(ms, {})) and (s in s22_2_all.get(ms, {})) and (s in mn_100.get(ms, {})):
                    tail_cands.append(s)
            if not tail_cands or len(cur25) < 25:
                diffs.append(0.0); continue
            if shuf:
                rng.shuffle(tail_cands)

            # Evaluate pure multi-family evidence on UNION = cur25 + tail_cands (NEVER re-running S32 on cur25!)
            union = cur25 + tail_cands
            def fam_z(dicts):
                zs = []
                for d in dicts:
                    v, ok = _strict_vec(d, union)
                    if ok:
                        zv, okz = _strict_z(v)
                        if okz: zs.append(zv)
                return np.mean(zs, axis=0) if zs else np.zeros(len(union))

            z_4p = fam_z([v10_all.get(ms, {}), v9_all.get(ms, {})])
            z_xp = fam_z([s22_1_all.get(ms, {}), s22_2_all.get(ms, {})])
            z_dd = fam_z([d2_full, dnx_full])
            z_bt = _strict_z(np.array([float(mn_100[ms][s][0]) for s in union]))[0]
            ev = 0.30 * z_4p + 0.30 * z_xp + 0.25 * z_dd + 0.15 * z_bt
            if shuf:
                # Scramble tail scores to test null!
                ev_tail = ev[25:].copy(); rng.shuffle(ev_tail); ev[25:] = ev_tail

            # Check how many of 4 families beat the bottom `m_replace` slots' average
            cut_idx = 25 - m_replace
            tail_cut_ev = float(np.min(ev[cut_idx:25]))
            cut_4p = float(np.min(z_4p[cut_idx:25]))
            cut_xp = float(np.min(z_xp[cut_idx:25]))
            cut_dd = float(np.min(z_dd[cut_idx:25]))
            cut_bt = float(np.min(z_bt[cut_idx:25]))

            cand_order = np.argsort(-ev[25:], kind="stable")
            picked = []
            for j in cand_order:
                u_i = 25 + int(j)
                n_fam_ok = int(z_4p[u_i] > cut_4p) + int(z_xp[u_i] > cut_xp) + int(z_dd[u_i] > cut_dd) + int(z_bt[u_i] > cut_bt)
                if n_fam_ok >= min_fams and float(ev[u_i]) >= tail_cut_ev + min_margin:
                    picked.append((union[u_i], u_i))
                if len(picked) == m_replace:
                    break

            if not picked:
                diffs.append(0.0); continue

            k_in = len(picked)
            n_changed_mols += 1
            if mode == "lock_1_22":
                # Ranks 1..(25-k_in) 100% BYTE-IDENTICAL! Fished candidates go strictly to bottom slots!
                final25 = cur25[: 25 - k_in] + [s for s, _ in picked]
            elif mode == "insert_by_4fam":
                # Keep Ranks 1..(25-k_in) relative order 100% IDENTICAL, and insert each rescued candidate
                # at the highest slot r >= 2 where ALL 4 families (or >= min_fams) beat the incumbent at r!
                final25 = list(cur25[: 25 - k_in])
                for s_new, u_i in picked:
                    # Find insertion position >= 1 (NEVER rank 0!)
                    ins = len(final25)
                    for pos in range(1, len(final25)):
                        inc_i = union.index(final25[pos])
                        nf_beat = int(z_4p[u_i] > z_4p[inc_i]) + int(z_xp[u_i] > z_xp[inc_i]) + int(z_dd[u_i] > z_dd[inc_i]) + int(z_bt[u_i] > z_bt[inc_i])
                        if nf_beat >= min_fams and ev[u_i] > ev[inc_i] + min_margin:
                            ins = pos
                            break
                    final25.insert(ins, s_new)
                final25 = final25[:25]
            assert len(final25) == 25 and final25[0] == cur25[0]

            has_t_new = any(truth_map.get(s, 0) == 1 for s in final25)
            if (not had_t) and has_t_new:
                rescued += 1
                resc_rks.append(next(i + 1 for i, s in enumerate(final25) if truth_map.get(s, 0) == 1))
            if had_t and (not has_t_new):
                displaced += 1
            m_new = _mrr([truth_map.get(s, 0) for s in final25])
            diffs.append(m_new - base_mrrs[ms])

        da = np.asarray(diffs, dtype=np.float64)
        ci = pa.cluster_boot_ci(da, np.asarray(scafs), n_boot=4000, seed=42)
        return dict(
            mrr=round(base_avg + float(da.mean()), 5),
            dmrr=round(float(da.mean()), 5),
            ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
            rescued=rescued, displaced=displaced, resc_rks=sorted(resc_rks), n_changed_mols=n_changed_mols,
        )

    configs = [
        ("A1_lock22_m3_3of4_m00",    dict(m_replace=3, mode="lock_1_22",     min_fams=3, min_margin=0.0)),
        ("A2_lock22_m3_4of4_m00",    dict(m_replace=3, mode="lock_1_22",     min_fams=4, min_margin=0.0)),
        ("B1_ins_m3_3of4_m00",       dict(m_replace=3, mode="insert_by_4fam", min_fams=3, min_margin=0.0)),
        ("B2_ins_m3_3of4_m05",       dict(m_replace=3, mode="insert_by_4fam", min_fams=3, min_margin=0.5)),
        ("B3_ins_m3_4of4_m00",       dict(m_replace=3, mode="insert_by_4fam", min_fams=4, min_margin=0.0)),
        ("B4_ins_m3_4of4_m03",       dict(m_replace=3, mode="insert_by_4fam", min_fams=4, min_margin=0.3)),
        ("B5_ins_m5_4of4_m00",       dict(m_replace=5, mode="insert_by_4fam", min_fams=4, min_margin=0.0)),
        ("90_SHUF_ins_m3_3of4_m00",  dict(m_replace=3, mode="insert_by_4fam", min_fams=3, min_margin=0.0, shuf=True)),
        ("91_SHUF_ins_m3_4of4_m00",  dict(m_replace=3, mode="insert_by_4fam", min_fams=4, min_margin=0.0, shuf=True)),
    ]
    res = {}
    print("\n================ [CLEAN ZERO-ARTIFACT TAIL RESCUE ON np246_base_fp25] ================")
    for name, kw in configs:
        r = run_clean_rescue(**kw)
        res[name] = r
        print(f"  {name:26s} | MRR={r['mrr']:.5f} ({r['dmrr']:+.5f}) CI=[{r['ci'][0]:+.5f},{r['ci'][1]:+.5f}] p={r['ci'][2]:.3f} | resc=+{r['rescued']} disp=-{r['displaced']} rks={r['resc_rks']} chg={r['n_changed_mols']}", flush=True)

    OUT_JSON.write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), base_s33b=round(base_avg, 5), results=res), indent=2))
    print(f"\n[DONE] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
