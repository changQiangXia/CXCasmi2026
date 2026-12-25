#!/usr/bin/env python3
"""
Brutal Adversarial Stress Test of Pillar 1 (Pure-Downstream `v2_pool + LOTUS` Tail Rescue):
  1. `W1 hard` (n=500, 100% R@25 ALREADY — pure false-positive / collateral-harm stress test!)
  2. `np246_d2_05dnx` STRONG ARM (where upstream Top-25 was ALREADY upgraded by D2 + 0.5*DNX!)
  3. `np246_base_fp25` full slice audit (pos_only / dual / neg_only / MW>=450 / zero-W1-scaf / zero-Rank1-flips!)
  4. ALSO test adding `S34-DreamsCE-IsoX v2 (4k)` as a 5th independent family inside Pillar 1!
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s33_card1_pc_tail import _score_missing_v10_v9_cp
from scripts.eval_s34_perce_elhead_pilot import run_d2_dnx_per_spectrum
from scripts.eval_s34_pillar1_production_tail_rescue_3world import (
    _ik14,
    _mrr,
    _raw_specs_to_d2_list,
    fish_from_v2pool_and_lotus,
)
import scripts.run_s32_cdx_prelock_audit as pa
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
from src.s32_blacktech_molnet import build_molnet_ref_index, compute_molnet_features
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
)
from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1
from src.wave10_pubchem_d2_dnx import _isolated_v4_casmi

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
S22_S1_PT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2_PT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"
TRAIN_STRUCTS = POOL_DIR / "train_structs.parquet"
SPEC_WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
OUT_JSON = ROOT / "experiments/s34_research/pillar1_hard_and_strong_arm_stress.json"


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    mdl_s32 = NonnegListwiseR2Model.from_dict(json.loads((ROOT / "experiments/s32_research/s32_l0_r2only_model.json").read_text()), verify_sha=True)

    # Load v2_pool & LOTUS extra
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "mass"])
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
    pool_mass = pool_meta["mass"].to_numpy(np.float64)
    pool_keys = pool_meta["key"].astype(str).to_numpy()
    pool_smis = pool_meta["smiles"].astype(str).to_numpy()
    pool_order = np.argsort(pool_mass, kind="mergesort")
    pool_mass_s = pool_mass[pool_order]

    lot_meta = pd.read_parquet(ROOT / "experiments/s34_research/lotus_extra_meta.parquet", columns=["ik14", "smiles", "mono_mass"])
    lot_fp = np.load(ROOT / "experiments/s34_research/lotus_extra_fp10226.npy", mmap_mode="r")
    lot_mass = lot_meta["mono_mass"].to_numpy(np.float64)
    lot_keys = lot_meta["ik14"].astype(str).str[:14].to_numpy()
    lot_smis = lot_meta["smiles"].astype(str).to_numpy()
    lot_order = np.argsort(lot_mass, kind="mergesort")
    lot_mass_s = lot_mass[lot_order]

    # 1. Build EXACT post_S33b on W1 `hard` (n=500, 100% R@25!)
    panels_raw = pa.cv3.load_base_panels()
    spec_by_key = pa.load_blind_spec_rows_by_key()
    df_h = panels_raw["hard"]
    h_raw_sm = pa.map_panel_mid_to_spec_rows(df_h, spec_by_key)
    jn_h = {n: pa._load_score_pq(pa.JN_SCORES / f"hard_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2_h = pa.load_score_dict(pa.S20_S2_DIR / "hard_fwd.parquet", ("xphys_fwd",))
    s20_3_h = pa.load_score_dict(pa.S20_S3_DIR / "hard_fwd.parquet", ("xphys_fwd",))
    s22_1_h = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2_h = pa.load_score_dict(pa.SC_DIR / "hard_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_h = pa._load_score_pq(pa.JN_SCORES / "hard_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_h = pa._load_score_pq(pa.JN_SCORES / "hard_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    mn_h = pa.load_mn_parquet(pa.FEAT_DIR / "w1_hard_bt4_v2_mixed_ip.parquet")
    p_ords_h = pa.cv3.compute_s12b_parent_orders("hard", df_h)

    h_mids, h_md = [], {}
    for (mid, g), p_ord in zip(df_h.groupby("molecule_id", sort=False), p_ords_h):
        ms = str(mid); h_mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
        n4 = [jn_h[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        d2m, dnxm = d2_h.get(ms, {}), dnx_h.get(ms, {})
        h_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4, s20_s2=s20_2_h.get(ms,{}), s20_s3=s20_3_h.get(ms,{}), s22_s1=s22_1_h.get(ms,{}), s22_s2=s22_2_h.get(ms,{}), d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"), mn_ip=mn_h.get(ms,{}))
    e_h = pa.run_e160_ext(h_md, h_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_h = pa.run_c2a_multi(e_h, h_md)[0]
    d6_h = pa.run_d6_general(c2_h, h_md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_h = pa.run_post_d6_4px_overflow(d6_h, e_h, h_md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    h_post, h_bm = {}, {}
    for ms in h_mids:
        e = h_md[ms]; so = ord_h[ms]; xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        h_post[ms] = [e["smis"][i] for i in o33]
        h_bm[ms] = _mrr([e["lbls"][i] for i in o33])

    # 2. Build EXACT post_S33b on `np246_d2_05dnx` STRONG ARM!
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np_str = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    smap_np = pa.load_np246_specs()
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np_str = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    ns_mids, ns_md, ns_scafs, ns_pols, ns_mws = [], {}, [], [], []
    for mid, g in df_np_str.groupby("molecule_id", sort=False):
        ms = str(mid); ns_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        sc = pa.murcko_scaf(smis[ti]) if ti is not None else ""
        ns_scafs.append(sc if sc else f"NO:{ms}"); ns_pols.append(str(g["polarity"].iloc[0])); ns_mws.append(float(g["exact_mass"].median()))
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        ns_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np_str.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"), mn_ip=mn_np.get(ms,{}))
    e_ns = pa.run_e160_ext(ns_md, ns_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_ns = pa.run_c2a_multi(e_ns, ns_md)[0]
    d6_ns = pa.run_d6_general(c2_ns, ns_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_ns = pa.run_post_d6_4px_overflow(d6_ns, e_ns, ns_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    ns_post, ns_bm = {}, {}
    for ms in ns_mids:
        e = ns_md[ms]; so = ord_ns[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], e["mn_ip"], require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        ns_post[ms] = [e["smis"][i] for i in o33]
        ns_bm[ms] = _mrr([e["lbls"][i] for i in o33])

    print(f"[BASELINES] W1 hard S33b={np.mean(list(h_bm.values())):.5f} (R@25=500/500!) | np246_d2_05dnx S33b={np.mean(list(ns_bm.values())):.5f} (R@25={sum(v>0 for v in ns_bm.values())}/246)", flush=True)

    # 3. Fish from v2_pool + LOTUS for W1 `hard` (500) + `np246_d2_05dnx` (246)
    h_d2_specs = {ms: _raw_specs_to_d2_list(h_raw_sm.get(ms, [])) for ms in h_mids}
    ns_d2_specs = {ms: _raw_specs_to_d2_list(smap_np.get(ms, [])) for ms in ns_mids}
    all_specs = {f"H::{k}": v for k, v in h_d2_specs.items() if v}
    all_specs.update({f"NS::{k}": v for k, v in ns_d2_specs.items() if v})
    res_gpu = run_d2_dnx_per_spectrum(all_specs, device="cuda")

    def strip(res, pref):
        bm = {k[len(pref):]: v for k, v in res["by_mid"].items() if k.startswith(pref)}
        out = dict(res); out["by_mid"] = bm; out["mids"] = sorted(bm.keys())
        return out

    with _isolated_v4_casmi(V4CODE):
        from casmi import chem as v4_chem
        h_fish, h_d2_f, h_dnx_f, h_fs = fish_from_v2pool_and_lotus(h_mids, h_post, h_d2_specs, strip(res_gpu, "H::"), pool_mass_s, pool_order, pool_keys, pool_smis, pool_fp, lot_mass_s, lot_order, lot_keys, lot_smis, lot_fp, v4_chem, k_fish=8, ppm=10.0)
        ns_fish, ns_d2_f, ns_dnx_f, ns_fs = fish_from_v2pool_and_lotus(ns_mids, ns_post, ns_d2_specs, strip(res_gpu, "NS::"), pool_mass_s, pool_order, pool_keys, pool_smis, pool_fp, lot_mass_s, lot_order, lot_keys, lot_smis, lot_fp, v4_chem, k_fish=12, ppm=10.0)
        sk_c = {}
        def score_key(s):
            if s not in sk_c:
                try: sk_c[s] = str(v4_chem.score_key(s))
                except Exception: sk_c[s] = ""
            return sk_c[s]

    print(f"[PURE FISH] W1 hard: {h_fs} | np246_d2_05dnx: {ns_fs}", flush=True)

    # Score ONLY fished candidates with REAL GPU V10, V9, 2xS22, BT-4!
    comb_fish = {f"H::{m}": cs for m, cs in h_fish.items() if cs}
    comb_fish.update({f"NS::{m}": cs for m, cs in ns_fish.items() if cs})
    comb_raw = {f"H::{m}": h_raw_sm.get(m, []) for m in h_mids}
    comb_raw.update({f"NS::{m}": smap_np.get(m, []) for m in ns_mids})

    v10_f, v9_f, _ = _score_missing_v10_v9_cp(comb_fish, comb_raw, device="cuda")
    s22_m1, _ = load_s20_xphys_model(S22_S1_PT, device="cuda")
    s22_m2, _ = load_s20_xphys_model(S22_S2_PT, device="cuda")
    s22_l, _ = score_molecules_xphys_fwd_multi(comb_raw, comb_fish, [s22_m1, s22_m2], device="cuda")
    s22_1_f, s22_2_f = s22_l[0], s22_l[1]
    del s22_m1, s22_m2; torch.cuda.empty_cache()

    ref_idx = build_molnet_ref_index(SPEC_WORK_DIR, TRAIN_STRUCTS)
    mn_f, _ = compute_molnet_features(comb_raw, comb_fish, ref_idx)

    # Evaluate exact configs on W1 `hard` (500) AND `np246_d2_05dnx` (246)!
    def eval_p(pname, pref, mids, post_s33, bm, md, fish_m, d2_f, dnx_f, is_np=False):
        base_avg = float(np.mean([bm[m] for m in mids]))
        print(f"\n=== [{pname}] base S33b = {base_avg:.5f} ===")
        out = {"base_s33b": round(base_avg, 5), "configs": {}}
        for cname, mf, mg, mode in [
            ("A_lock22_4of4_m03",  4, 0.3, "lock_1_22"),
            ("B2_ins_4of4_m05",    4, 0.5, "insert_by_4fam"),
            ("B3_ins_4of4_m08",    4, 0.8, "insert_by_4fam"),
            ("B4_ins_3of4_m05",    3, 0.5, "insert_by_4fam"),
            ("B5_ins_3of4_m08",    3, 0.8, "insert_by_4fam"),
            ("B6_ins_3of4_m10",    3, 1.0, "insert_by_4fam"),
            ("B7_ins_3of4_m12",    3, 1.2, "insert_by_4fam"),
        ]:
            diffs, d_ex, d_mi = [], [], []
            resc, disp, chg, nW, nL, rks = 0, 0, 0, 0, 0, []
            for ms in mids:
                cur25 = list(post_s33[ms]); K = len(cur25); had_t = (bm[ms] > 0.0)
                kp = f"{pref}::{ms}"; f_cands = fish_m.get(ms, [])
                if md[ms]["lib_max"] >= 0.85 or not f_cands or K < 6:
                    d = 0.0
                else:
                    e = md[ms]
                    v10_u = {**e["n4"][0], **v10_f.get(kp, {})}
                    v9_u = {**e["n4"][1], **v9_f.get(kp, {})}
                    s22_1_u = {**e["s22_s1"], **s22_1_f.get(kp, {})}
                    s22_2_u = {**e["s22_s2"], **s22_2_f.get(kp, {})}
                    d2_u = {**e["d2"], **d2_f.get(ms, {})}
                    dnx_u = {**e["dnx"], **dnx_f.get(ms, {})}
                    mn_u = {**e["mn_ip"], **mn_f.get(kp, {})}
                    cur_sks = {score_key(s) for s in cur25}
                    vf = [s for s in f_cands if (score_key(s) not in cur_sks) and (s in v10_u and s in v9_u and s in s22_1_u and s in s22_2_u and s in d2_u and s in dnx_u and s in mn_u)]
                    if not vf:
                        d = 0.0
                    else:
                        union = cur25 + vf
                        def fz(ds):
                            zs = [_strict_z(_strict_vec(dd, union)[0])[0] for dd in ds if _strict_vec(dd, union)[1]]
                            return np.mean(zs, axis=0) if zs else np.zeros(len(union))
                        z4, zx, zd = fz([v10_u, v9_u]), fz([s22_1_u, s22_2_u]), fz([d2_u, dnx_u])
                        zb_a = np.array([float(mn_u[s][0]) for s in union])
                        zb = _strict_z(zb_a)[0] if np.all(np.isfinite(zb_a)) else np.zeros(len(union))
                        ev = 0.30 * z4 + 0.30 * zx + 0.25 * zd + 0.15 * zb
                        cut = max(1, K - 3)
                        picked = []
                        for j in np.argsort(-ev[K:], kind="stable"):
                            u = K + int(j)
                            nf = int(z4[u] > z4[cut:K].min()) + int(zx[u] > zx[cut:K].min()) + int(zd[u] > zd[cut:K].min()) + int(zb[u] > zb[cut:K].min())
                            if nf >= mf and ev[u] >= ev[cut:K].min() + mg:
                                picked.append((union[u], u))
                            if len(picked) == min(3, K - 1): break
                        if not picked:
                            d = 0.0
                        else:
                            chg += 1
                            if mode == "lock_1_22":
                                fin = cur25[: K - len(picked)] + [s for s, _ in picked]
                            else:
                                fin = list(cur25[: K - len(picked)])
                                for s_new, u in picked:
                                    ins = len(fin)
                                    for pos in range(1, len(fin)):
                                        ii = union.index(fin[pos])
                                        nf = int(z4[u] > z4[ii]) + int(zx[u] > zx[ii]) + int(zd[u] > zd[ii]) + int(zb[u] > zb[ii])
                                        if nf >= mf and ev[u] > ev[ii] + mg:
                                            ins = pos; break
                                    fin.insert(ins, s_new)
                                fin = fin[:K]
                            orig_t = {e["smis"][i] for i, y in enumerate(e["lbls"]) if y == 1}
                            tik = ms if is_np else ""
                            flbl = [1 if (s in orig_t or (tik and score_key(s) == tik)) else 0 for s in fin]
                            m_new = next((1.0 / (k + 1) for k, y in enumerate(flbl) if y == 1), 0.0)
                            if (not had_t) and m_new > 0: resc += 1; rks.append(flbl.index(1) + 1)
                            if had_t and m_new == 0: disp += 1
                            d = m_new - bm[ms]
                diffs.append(d)
                if had_t: d_ex.append(d)
                else: d_mi.append(d)
                if d > 1e-9: nW += 1
                elif d < -1e-9: nL += 1
            da = np.asarray(diffs, float)
            rec = dict(mrr=round(base_avg + float(da.mean()), 5), dmrr=round(float(da.mean()), 5), ex=round(float(np.mean(d_ex)), 5), mi=round(float(np.mean(d_mi)), 5) if d_mi else 0.0, W=nW, L=nL, resc=resc, disp=disp, chg=chg, rks=sorted(rks))
            out["configs"][cname] = rec
            print(f"  {cname:20s} | MRR={rec['mrr']:.5f} ({rec['dmrr']:+.5f}) | ex={rec['ex']:+.5f} mi={rec['mi']:+.5f} | {nW}W/{nL}L resc=+{resc} disp=-{disp} chg={chg} rks={rec['rks']}", flush=True)
        return out

    r_h = eval_p("W1 hard (n=500, 100% R@25 COLLATERAL TEST!)", "H", h_mids, h_post, h_bm, h_md, h_fish, h_d2_f, h_dnx_f, is_np=False)
    r_ns = eval_p("np246_d2_05dnx (STRONG ARM!)", "NS", ns_mids, ns_post, ns_bm, ns_md, ns_fish, ns_d2_f, ns_dnx_f, is_np=True)
    OUT_JSON.write_text(json.dumps(dict(elapsed_s=round(time.time() - t0, 1), w1_hard=r_h, np246_strong_arm=r_ns), indent=2))
    print(f"\n[DONE] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
