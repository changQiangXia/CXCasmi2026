#!/usr/bin/env python3
"""
Forensic Autopsy: Why did S28b (0.531) -> S32b v3 (0.516, -0.015) -> S33b v1 (0.508, -0.023)?

Checks THREE concrete, falsifiable hypotheses on disk:
  H1. Is DreamsFP-D2 / DreamsNX buggy or weak on real `input/test.parquet` timsTOF spectra?
      -> Measure within-list Spearman of D2, DNX, V10, V9, 2xS20, 2xS22 vs S28b's actual Top-25
         rank (`ICE+GL+6P+FPNet+PubChemPrior`) on the 12 real S28b smoke molecules + 50 real test mols!
  H2. How violently does `S32-L0-R2ONLY` (`w_dd=1.382` vs `base_scale=1.2`, ZERO ICE/GL & lib_max guard!)
      destroy `S28b`'s `ICEBERG + GLACIER + PubChem Prior` Ranks 2..25 ordering?
      -> Measure exact Ranks 2..25 Spearman, Top-3/Top-5 preservation, AND test on `W1 cb`
         separating `ICE/GL` vs `ICE-blind`, AND simulate what happens when `base_rank` is strong (like 0.531)!
  H3. Did `Outer[42]` `S31a` (`2xS22 + 4PX_Ovf`) vs `S28b` (`2xS20 Guard4of4`) OR `S32-L0-R2ONLY`
      cause the `-0.015` drop? Check `S28b` vs `S31a` vs `S32` vs `S33` component-by-component on `W1 cb/hard/np1500/tof2k`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.cv42_build_ruler as c42b
import scripts.run_s32_cdx_prelock_audit as pa
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
from src.s32_listwise_mrr import NonnegListwiseR2Model, build_r2only_slate_features, order_r2only
from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1
from src.s34_downstream_rescue import SafeTautScoreKey, load_effective_query_spectra, score_fish_v10_v9_gpu
from src.wave10_pubchem_d2_dnx import (
    EXPECTED_D2_SHA256,
    EXPECTED_DNX_SEED42_SHA256,
    EXPECTED_DNX_SEED1337_SHA256,
    _isolated_v4_casmi,
    compute_d2_logits_and_embeddings,
    load_dreams_nx_adapter,
)

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
V4CODE = ASSETS / "casmi26-v4b-models/code"
POOL_DIR = ASSETS / "casmi26-v2-pool"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
DNX42 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt"
DNX1337 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt"
S20_S2 = ROOT / "datasets/casmi26-s20-xphys/s20_xphys_fwd384_s2.pt"
S20_S3 = ROOT / "datasets/casmi26-s20-xphys/s20_xphys_fwd384_s3.pt"
S22_S1 = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2 = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"


def main():
    t0 = time.time()
    # === PART A: Real 12 S28b Smoke Molecules from input/test.parquet ===
    te = pd.read_parquet(ROOT / "input/test.parquet")
    sub = pd.read_csv(ROOT / "experiments/s33_stress_test/t4_smoke_receipts/s32b_v3/submission.csv", dtype=str, keep_default_na=False)
    cands12 = {}
    for mid, raw_s in sub.itertuples(index=False, name=None):
        cs = [t.strip() for t in raw_s.split(";") if t.strip()]
        if len(cs) >= 10 and cs[0] not in ("", "C", "CC"):
            cands12[str(mid)] = cs[:25]
    mids12 = sorted(cands12.keys())
    print(f"[PART A] Real S28b smoke molecules: n={len(mids12)}", flush=True)

    spec_rows12 = {str(m): list(g.itertuples(index=False)) for m, g in te[te["molecule_id"].astype(str).isin(set(mids12))].groupby("molecule_id", sort=False)}
    specs_d2_12, _ = load_effective_query_spectra(ROOT / "input/test.parquet", set(mids12), is_rerun=True)

    # 1) D2 + DNX (exact S33b Outer[37] pipeline!)
    z_by_mid, emb_by_mid, _ = compute_d2_logits_and_embeddings(specs_d2_12, D2_PT, V4CODE, device="cuda", batch_size=32, expected_sha=EXPECTED_D2_SHA256)
    a42, _ = load_dreams_nx_adapter(DNX42, device="cuda", expected_sha=EXPECTED_DNX_SEED42_SHA256)
    a13, _ = load_dreams_nx_adapter(DNX1337, device="cuda", expected_sha=EXPECTED_DNX_SEED1337_SHA256)
    bits = np.load(POOL_DIR / "fp_bits.npy")
    uniq = sorted({s for cs in cands12.values() for s in cs})
    fp_map = {}
    with _isolated_v4_casmi(V4CODE):
        from casmi import chem
        for s in uniq:
            rf = chem.raw_fingerprint(s)
            if rf is not None:
                fp_map[s] = rf[bits].astype(np.float32)

    d2_sc, dnx_sc = {}, {}
    with torch.inference_mode():
        for m in mids12:
            cs = [s for s in cands12[m] if s in fp_map]
            FP = np.stack([fp_map[s] for s in cs], axis=0)
            tfp = torch.from_numpy(FP).cuda()
            m42 = a42.encode_mol(tfp).cpu().numpy()
            m13 = a13.encode_mol(tfp).cpu().numpy()
            et = torch.from_numpy(emb_by_mid[m].astype(np.float32)).cuda()
            s42, _ = a42.encode_spec(et); s42 = s42.cpu().numpy()
            s13, _ = a13.encode_spec(et); s13 = s13.cpu().numpy()
            v_d2 = FP.astype(np.float64) @ z_by_mid[m].astype(np.float64)
            v_dnx = 0.5 * ((m42 @ s42.T).mean(axis=1) + (m13 @ s13.T).mean(axis=1))
            d2_sc[m] = dict(zip(cs, v_d2.tolist()))
            dnx_sc[m] = dict(zip(cs, v_dnx.tolist()))
    del a42, a13; torch.cuda.empty_cache()

    # 2) V10 + V9
    v10_fn = c42b.QROOT / "jnliang_v10_fwdfrag/final_v10_fwdfrag.pt"
    v10_cv = c42b.QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt"
    v9_fn = c42b.QROOT / "jnliang_v9_fwdfrag/final_v9_fwdfrag.pt"
    cp_fn = c42b.QROOT / "jnliang_v7_crossphys/final_crossphys.pt"
    v6_kit = next(c42b.QROOT.rglob("v6_phys_kit.py"))
    v10_sc, v9_sc, _ = score_fish_v10_v9_gpu(cands12, spec_rows12, v10_ckpts=[v10_fn, v10_cv], v9_ckpt=v9_fn, kit_dirs=[v10_fn.parent, v9_fn.parent, cp_fn.parent, v6_kit.parent], device="cuda", force_fp16=True)

    # 3) 2xS20 + 2xS22
    ms = [load_s20_xphys_model(p, device="cuda")[0] for p in (S20_S2, S20_S3, S22_S1, S22_S2)]
    xp_l, _ = score_molecules_xphys_fwd_multi(spec_rows12, cands12, ms, device="cuda", max_specs_fwd=12)
    del ms; torch.cuda.empty_cache()
    s20_2, s20_3, s22_1, s22_2 = xp_l

    fams = {
        "S28b_rank": {m: {s: -i for i, s in enumerate(cands12[m])} for m in mids12},
        "D2": d2_sc,
        "DNX": dnx_sc,
        "V10": v10_sc,
        "V9": v9_sc,
        "S20_s2": s20_2,
        "S20_s3": s20_3,
        "S22_s1": s22_1,
        "S22_s2": s22_2,
    }
    names = list(fams.keys())
    print("\n=== WITHIN-LIST SPEARMAN ON 12 REAL S28b TEST MOLECULES (Ranks 1..25) ===")
    header = "          " + " ".join(f"{n:>8s}" for n in names)
    print(header)
    for n1 in names:
        row = f"{n1:10s}"
        for n2 in names:
            rhos = []
            for m in mids12:
                cs = [s for s in cands12[m] if s in fams[n1].get(m, {}) and s in fams[n2].get(m, {})]
                if len(cs) >= 5:
                    r = spearmanr([fams[n1][m][s] for s in cs], [fams[n2][m][s] for s in cs]).statistic
                    if np.isfinite(r): rhos.append(r)
            row += f" {np.mean(rhos):8.3f}"
        print(row)

    print("\n=== RANK-1 AGREEMENT WITH S28b TOP-1 (out of 12 real smoke mols) ===")
    for n in names[1:]:
        top1_eq = 0; top3_in = 0; r1_ranks = []
        for m in mids12:
            cs = [s for s in cands12[m] if s in fams[n].get(m, {})]
            lead = cands12[m][0]
            if lead not in fams[n].get(m, {}): continue
            ord_s = sorted(cs, key=lambda s: -fams[n][m][s])
            rk = ord_s.index(lead) + 1
            r1_ranks.append(rk)
            if rk == 1: top1_eq += 1
            if rk <= 3: top3_in += 1
        print(f"  {n:10s} | R1_match={top1_eq:2d}/12 | in_Top3={top3_in:2d}/12 | med_rank_of_S28b_R1={np.median(r1_ranks):.1f} | ranks={r1_ranks}")

    # Check how violently S32-L0-R2ONLY scrambles Ranks 2..25 on the 12 real S28b molecules!
    mdl_s32 = NonnegListwiseR2Model.from_dict(json.loads((ROOT / "kaggle_datasets/casmi26-s32-meta/s32_l0_r2only_model.json").read_text()), verify_sha=True)
    r2_rhos, r2_top3_ov, r2_r2_kept = [], [], 0
    for m in mids12:
        cs = cands12[m]
        n4_l = [v10_sc.get(m, {}), v9_sc.get(m, {}), v10_sc.get(m, {}), v9_sc.get(m, {})]  # proxy for 4P
        xp_l_m = [s20_2.get(m, {}), s20_3.get(m, {}), s22_1.get(m, {}), s22_2.get(m, {})]
        mn_zero = {s: (0.0, 0.0, 0.0, 0.0) for s in cs}
        fi = build_r2only_slate_features(cs, list(range(len(cs))), n4_l, xp_l_m, d2_sc.get(m, {}), dnx_sc.get(m, {}), mn_zero, require_all_4p=False, require_all_xphys=True, require_dd=True, require_bt4=False, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        o32 = order_r2only(sc, list(range(len(cs))), alpha=1.0, eligible=fi["eligible"])
        # Compare Ranks 2..25 (indices 1..24)
        orig_tail = list(range(1, len(cs)))
        new_tail = o32[1:]
        pos_new = [new_tail.index(i) for i in orig_tail]
        r2_rhos.append(float(spearmanr(orig_tail, pos_new).statistic))
        r2_top3_ov.append(len(set(orig_tail[:3]) & set(new_tail[:3])) / 3.0)
        if new_tail[0] == orig_tail[0]: r2_r2_kept += 1
    print(f"\n=== S32-L0-R2ONLY SCRAMBLING OF S28b RANKS 2..25 (12 real S28b mols, even w/o BT4!) ===")
    print(f"  Mean Spearman(S28b R2..25, S32 R2..25) = {np.mean(r2_rhos):.3f} | S28b Rank-2 preserved = {r2_r2_kept}/12 | Top-3 overlap = {np.mean(r2_top3_ov):.1%}")

    # === PART B: Exact S28b vs S31a vs S32 vs S33 Component Ablation on W1 cb (ICE/GL vs blind!) ===
    print("\n=== PART B: W1 cb (n=120) ABLATION — S28b vs S31a vs S32 vs S33 ===")
    panels = pa.cv3.load_base_panels()
    df_cb = panels["cb"]
    jn_cb = {n: pa._load_score_pq(pa.JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2_cb = pa.load_score_dict(pa.S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3_cb = pa.load_score_dict(pa.S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1_cb = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2_cb = pa.load_score_dict(pa.SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    mn_cb = pa.load_mn_parquet(pa.FEAT_DIR / "w1_cb_bt4_v2_mixed_ip.parquet")
    ice_cb = pa._col_dict(df_cb, "ice"); gl_cb = pa._col_dict(df_cb, "gl")
    p_ords_cb = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df_cb.groupby("molecule_id", sort=False)]
    cb_mids, cb_md = [], {}
    for (mid, g), p_ord in zip(df_cb.groupby("molecule_id", sort=False), p_ords_cb):
        ms = str(mid); cb_mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
        n4 = [jn_cb[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        d2m, dnxm = d2_cb.get(ms, {}), dnx_cb.get(ms, {})
        cb_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=ice_cb.get(ms,{}), gl=gl_cb.get(ms,{}), has_ice=any(v is not None for v in ice_cb.get(ms,{}).values()), has_gl=any(v is not None for v in gl_cb.get(ms,{}).values()), n4=n4, s20_s2=s20_2_cb.get(ms,{}), s20_s3=s20_3_cb.get(ms,{}), s22_s1=s22_1_cb.get(ms,{}), s22_s2=s22_2_cb.get(ms,{}), d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"), mn_ip=mn_cb.get(ms,{}))

    def eval_ord(name, ord_map):
        all_m, ice_m, r2_m = [], [], []
        for ms in cb_mids:
            lbls = cb_md[ms]["lbls"]
            base_r = next((i+1 for i, y in enumerate(lbls) if y == 1), 99)
            mrr = next((1.0/(k+1) for k, i in enumerate(ord_map[ms]) if lbls[i] == 1), 0.0)
            all_m.append(mrr)
            if cb_md[ms]["has_ice"] or cb_md[ms]["has_gl"]: ice_m.append(mrr)
            if base_r >= 2: r2_m.append(mrr)
        print(f"  {name:28s} | ALL(120)={np.mean(all_m):.5f} | ICE/GL(108)={np.mean(ice_m):.5f} | Base_R>=2(15)={np.mean(r2_m):.5f}")

    # Exact S28b (no A1, no D2DNX, 2xS20 D6 only!)
    e_s28 = pa.run_e160_ext(cb_md, cb_mids, lin_blind=False, extras=[])
    c2_s28 = pa.run_c2a_multi(e_s28, cb_md)[0]
    d6_s28 = pa.run_d6_general(c2_s28, cb_md, model_keys=["s20_s2", "s20_s3"], mode="mean_z_min_raw")[0]
    eval_ord("1. S28b (0.531 exact)", d6_s28)

    # Exact S31a (A1 + D2DNX + 4xXPhys D6 + 4PX_Ovf)
    e_s31 = pa.run_e160_ext(cb_md, cb_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31 = pa.run_c2a_multi(e_s31, cb_md)[0]
    d6_s31 = pa.run_d6_general(c2_s31, cb_md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ovf_s31 = pa.run_post_d6_4px_overflow(d6_s31, e_s31, cb_md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    eval_ord("2. S31a (Outer[42])", ovf_s31)

    # Exact S32b (S31a + S32-L0-R2ONLY) & S33b (+ AdaptiveR1)
    ord_s32, ord_s33 = {}, {}
    for ms in cb_mids:
        e = cb_md[ms]; so = ovf_s31[ms]; xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        ord_s32[ms] = order_r2only(sc, so, alpha=1.0, eligible=fi["eligible"])
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        ord_s33[ms] = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)[0]
    eval_ord("3. S32b (S31a+S32 R2ONLY)", ord_s32)
    eval_ord("4. S33b (S32b+AdaptiveR1)", ord_s33)

    print(f"\n[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
