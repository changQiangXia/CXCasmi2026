#!/usr/bin/env python3
"""S32 Black-Tech #2 (Symbolic Bond-Cleavage + Neutral-Loss Physics) &
Black-Tech #3 (Acquisition-Conditioned Multi-Spectrum + Multi-View 4xXPhys — Zero Retrain!)
Full 3-World Zero-Leakage Falsification & Feature Caching Benchmark.

Strictly READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
Outputs cached features to `experiments/s32_research/features/` and summary JSON to
`experiments/s32_research/bt2_bt3_falsification_report.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s22_s2_3way0leak_master import (
    CV42_SCORES,
    CV50_DIR,
    CV50_SLATES,
    EXPECTED_CV50_SHA,
    JN_SCORES,
    TOF_JN_SCORES,
    _build_arm_25_df,
    _col_dict,
    _load_score_pq,
    check_cb_veto,
    cluster_boot_ci,
    cv3,
    family_avg_dict,
    fit_listnet_ridge,
    load_score_dict,
    make_murcko_folds,
    murcko_scaf,
    prof_w,
    rr_vec,
    run_c2a_multi,
    run_d6_general,
    run_e160_ext,
    run_post_d6_4px_overflow,
    transform_vec,
)
from scripts.run_e1_s31_best_and_xphys_cv50 import build_full_cv50_specs
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore
from src.s20_xphys_scores import load_s20_xphys_model
from src.s32_blacktech_physics import (
    SYM_FEAT_NAMES,
    compute_symbolic_physics_features,
    score_molecules_xphys_multiview,
)

OUT_DIR = ROOT / "experiments/s32_research"
FEAT_DIR = OUT_DIR / "features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

S20_S2_CKPT = ROOT / "datasets/casmi26-s20-xphys/s20_xphys_fwd384_s2.pt"
S20_S3_CKPT = ROOT / "datasets/casmi26-s20-xphys/s20_xphys_fwd384_s3.pt"
S22_S1_CKPT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2_CKPT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"


def save_sym_parquet(path: Path, sym_map: dict[str, dict[str, np.ndarray]]) -> None:
    rows = []
    for mid, sd in sym_map.items():
        for smi, vec in sd.items():
            rec = {"molecule_id": mid, "smiles": smi}
            for k, fn in enumerate(SYM_FEAT_NAMES):
                rec[fn] = float(vec[k])
            rows.append(rec)
    pd.DataFrame(rows).to_parquet(path, index=False)


def save_mv_parquet(path: Path, mv_res: dict[str, list[dict[str, dict[str, float]]]], tags: list[str]) -> None:
    # Flatten all (view, model_tag) columns into one clean parquet keyed by (molecule_id, smiles)
    key_set: dict[tuple[str, str], dict] = {}
    for vn, mlist in mv_res.items():
        for mi, tag in enumerate(tags):
            col = f"{tag}_{vn}"
            for mid, sd in mlist[mi].items():
                for smi, val in sd.items():
                    rec = key_set.setdefault((mid, smi), {"molecule_id": mid, "smiles": smi})
                    rec[col] = float(val)
    pd.DataFrame(list(key_set.values())).to_parquet(path, index=False)


def run_world3_cv50(device: str) -> dict:
    print("\n================ [WORLD 3: CV5.0 n=1,097] BT-2 SYMBOLIC + BT-3 MULTI-VIEW S22-s2 ================", flush=True)
    store = S31SlateStore(tier="S")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    sym_npz = FEAT_DIR / "cv50_bt2_sym.npz"
    mv_npz = FEAT_DIR / "cv50_bt3_s22s2_mv.npz"

    if not (sym_npz.is_file() and mv_npz.is_file()):
        raw_specs = build_full_cv50_specs(store)
        spec_real, mids = {}, []
        for it, sp_list in zip(store.cv50_items, raw_specs):
            ms = str(it["molecule_id"])
            mids.append(ms)
            spec_real[ms] = [
                SimpleNamespace(
                    ms2_mzs=np.asarray(s["ms2_mzs"], dtype=np.float64),
                    ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], dtype=np.float32),
                    precursor_mz=float(s["precursor_mz"]),
                    adduct=str(s["adduct"]),
                    ionization_mode=str(s["ionization_mode"]),
                    collision_energy_ev=s["collision_energy_ev"],
                    base_peak_intensity=1.0,
                )
                for s in sp_list
            ]
        rng_sh = np.random.default_rng(7000)
        perm = rng_sh.permutation(len(mids))
        for i in range(len(mids)):
            if perm[i] == i:
                perm[i] = (i + 1) % len(mids)
        spec_shuf = {mids[i]: spec_real[mids[int(perm[i])]] for i in range(len(mids))}
        pm_smi = pd.read_parquet(
            ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
            columns=["smiles"],
        )["smiles"].astype(str).to_numpy()
        cand_exact = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store.cv50_items}

        if not sym_npz.is_file():
            rec_c, sm_c = {}, {}
            sym_r, st_r = compute_symbolic_physics_features(spec_real, cand_exact, rec_cache=rec_c, sm_cache=sm_c)
            sym_s, st_s = compute_symbolic_physics_features(spec_shuf, cand_exact, rec_cache=rec_c, sm_cache=sm_c)
            print(f"  [BT-2 CV5.0 computed] real={st_r} | shuf={st_s}", flush=True)
            arr_r, arr_s = [], []
            for it in store.cv50_items:
                ms = str(it["molecule_id"]); smis = cand_exact[ms]
                dr, ds = sym_r.get(ms, {}), sym_s.get(ms, {})
                arr_r.append(np.stack([dr.get(s, np.zeros(len(SYM_FEAT_NAMES), np.float32)) for s in smis], axis=0))
                arr_s.append(np.stack([ds.get(s, np.zeros(len(SYM_FEAT_NAMES), np.float32)) for s in smis], axis=0))
            np.savez(sym_npz, real=np.array(arr_r, dtype=object), shuf=np.array(arr_s, dtype=object))

        if not mv_npz.is_file():
            mdl, _ = load_s20_xphys_model(S22_S2_CKPT, device=device)
            mv_r, st_mr = score_molecules_xphys_multiview(spec_real, cand_exact, [mdl], device=device, max_specs_fwd=16)
            mv_s, st_ms = score_molecules_xphys_multiview(spec_shuf, cand_exact, [mdl], device=device, max_specs_fwd=16)
            print(f"  [BT-3 CV5.0 computed] real={st_mr} | shuf={st_ms}", flush=True)
            del mdl
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pack = {}
            for vn in mv_r:
                ar, as_ = [], []
                for it in store.cv50_items:
                    ms = str(it["molecule_id"]); smis = cand_exact[ms]
                    dr, ds = mv_r[vn][0].get(ms, {}), mv_s[vn][0].get(ms, {})
                    ar.append(np.array([float(dr.get(s, np.nan)) for s in smis], dtype=np.float64))
                    as_.append(np.array([float(ds.get(s, np.nan)) for s in smis], dtype=np.float64))
                pack[f"{vn}_real"] = np.array(ar, dtype=object)
                pack[f"{vn}_shuf"] = np.array(as_, dtype=object)
            np.savez(mv_npz, **pack)

    d_sym = np.load(sym_npz, allow_pickle=True)
    d_mv = np.load(mv_npz, allow_pickle=True)
    sym_r_l, sym_s_l = list(d_sym["real"]), list(d_sym["shuf"])

    recs = []
    for idx, it in enumerate(store.cv50_items):
        lbl = it["labels"]
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        ms = str(it["molecule_id"])
        r = dict(
            mid=ms, fold=mid_to_fold[ms], scaf=mid_to_scaf[ms], polarity=str(it["polarity"]), t_idx=t_idx,
            f0=it["fpnet_ll"].astype(np.float64), d2=it["d2_ll"].astype(np.float64), dnx=it["dnx_ll"].astype(np.float64),
            sym_r=sym_r_l[idx].astype(np.float64), sym_s=sym_s_l[idx].astype(np.float64),
        )
        for vn in ("orig_avg", "acq_relw", "clean_mv", "blend_mv", "min_cons"):
            r[f"{vn}_r"] = d_mv[f"{vn}_real"][idx].astype(np.float64)
            r[f"{vn}_s"] = d_mv[f"{vn}_shuf"][idx].astype(np.float64)
        recs.append(r)

    scafs = np.array([r["scaf"] for r in recs])
    folds = np.array([r["fold"] for r in recs])
    pols = np.array([r["polarity"] for r in recs])

    # 1) Standalone BT-3 Multi-View comparison on S22-s2
    res = {"bt3_standalone": {}, "bt2_individual": {}, "oof_fusion": {}}
    print("\n  --- [BT-3 Standalone S22-s2 Multi-View on CV5.0] ---", flush=True)
    rr_orig_st = np.array([
        1.0 / (int(np.flatnonzero(np.argsort(-r["orig_avg_r"], kind="mergesort") == r["t_idx"])[0]) + 1)
        if r["t_idx"] >= 0 else 0.0 for r in recs
    ])
    for vn in ("orig_avg", "acq_relw", "clean_mv", "blend_mv", "min_cons"):
        rr_v = np.array([
            1.0 / (int(np.flatnonzero(np.argsort(-r[f"{vn}_r"], kind="mergesort") == r["t_idx"])[0]) + 1)
            if r["t_idx"] >= 0 else 0.0 for r in recs
        ])
        rr_sh = np.array([
            1.0 / (int(np.flatnonzero(np.argsort(-r[f"{vn}_s"], kind="mergesort") == r["t_idx"])[0]) + 1)
            if r["t_idx"] >= 0 else 0.0 for r in recs
        ])
        d_st = rr_v - rr_orig_st
        ci = cluster_boot_ci(d_st, scafs, n_boot=5000, seed=42)
        pold = {p: round(float(d_st[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        res["bt3_standalone"][vn] = dict(
            mrr=round(float(rr_v.mean()), 5), shuf=round(float(rr_sh.mean()), 5),
            d_vs_orig=round(float(d_st.mean()), 5), ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], pol=pold,
        )
        print(f"    {vn:10s}: MRR={rr_v.mean():.5f} (shuf={rr_sh.mean():.5f}) | dOrig={d_st.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | pol={pold}", flush=True)

    # 2) Individual BT-2 Symbolic Features: Standalone MRR, Shuffled Null, Max Spearman Corr vs S22/D2/DNX/FPNet!
    print("\n  --- [BT-2 Individual Symbolic Features: Real vs Shuf & Max Corr vs Neural Experts] ---", flush=True)
    for fi, fn in enumerate(SYM_FEAT_NAMES):
        rr_r, rr_s, corrs_x, corrs_d2 = [], [], [], []
        for r in recs:
            if r["t_idx"] < 0:
                rr_r.append(0.0); rr_s.append(0.0); continue
            vr = r["sym_r"][:, fi]
            vs = r["sym_s"][:, fi]
            rr_r.append(1.0 / (int(np.flatnonzero(np.argsort(-vr, kind="mergesort") == r["t_idx"])[0]) + 1))
            rr_s.append(1.0 / (int(np.flatnonzero(np.argsort(-vs, kind="mergesort") == r["t_idx"])[0]) + 1))
            if np.std(vr) > 1e-9:
                c1 = spearmanr(vr, r["orig_avg_r"]).statistic
                c2 = spearmanr(vr, r["d2"]).statistic
                if np.isfinite(c1): corrs_x.append(c1)
                if np.isfinite(c2): corrs_d2.append(c2)
        mr, ms_ = float(np.mean(rr_r)), float(np.mean(rr_s))
        cx, cd = float(np.mean(corrs_x)) if corrs_x else 0.0, float(np.mean(corrs_d2)) if corrs_d2 else 0.0
        res["bt2_individual"][fn] = dict(real_mrr=round(mr, 5), shuf_mrr=round(ms_, 5), gap=round(mr - ms_, 5), corr_s22=round(cx, 3), corr_d2=round(cd, 3))
        print(f"    {fn:20s}: real={mr:.5f} shuf={ms_:.5f} gap={mr-ms_:+.5f} | corr_S22={cx:+.3f} corr_D2={cd:+.3f}", flush=True)

    # 3) 5-Fold Murcko OOF Fusion: Mono+S22(orig) vs Mono+S22(blend_mv) vs +BT2_Sym(all 11) vs +BT2_Sym+min_cons!
    def eval_oof(feat_fn, shuf_fn, n_cols, anchor):
        oof_rr = np.zeros(len(recs), dtype=np.float64)
        sh_rr = np.zeros(len(recs), dtype=np.float64)
        ws = []
        lam = np.array([0.05] * 4 + [0.5] * (n_cols - 4), dtype=np.float64)
        for f in range(5):
            tr_X = [feat_fn(r) for r in recs if r["fold"] != f]
            tr_t = [r["t_idx"] for r in recs if r["fold"] != f]
            w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anchor, nonneg=True)
            ws.append(w.tolist())
            for i, r in enumerate(recs):
                if r["fold"] != f or r["t_idx"] < 0:
                    continue
                sc = feat_fn(r) @ w
                sc_s = shuf_fn(r) @ w
                oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == r["t_idx"])[0]) + 1)
                sh_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc_s, kind="mergesort") == r["t_idx"])[0]) + 1)
        return oof_rr, sh_rr, np.mean(ws, axis=0).tolist()

    def f_base(r):
        return np.stack([transform_vec(r["f0"], "raw_z"), transform_vec(r["d2"], "raw_z"),
                         transform_vec(r["dnx"], "raw_z"), transform_vec(r["orig_avg_r"], "raw_z")], axis=1)
    def f_bt3_acq(r):
        return np.stack([transform_vec(r["f0"], "raw_z"), transform_vec(r["d2"], "raw_z"),
                         transform_vec(r["dnx"], "raw_z"), transform_vec(r["acq_relw_r"], "raw_z")], axis=1)
    def f_bt3_mv(r):
        return np.stack([transform_vec(r["f0"], "raw_z"), transform_vec(r["d2"], "raw_z"),
                         transform_vec(r["dnx"], "raw_z"), transform_vec(r["blend_mv_r"], "raw_z")], axis=1)
    def f_bt3_mv_sh(r):
        return np.stack([transform_vec(r["f0"], "raw_z"), transform_vec(r["d2"], "raw_z"),
                         transform_vec(r["dnx"], "raw_z"), transform_vec(r["blend_mv_s"], "raw_z")], axis=1)
    def f_sym_only(r, shuf=False):
        sm = r["sym_s"] if shuf else r["sym_r"]
        cols = [transform_vec(sm[:, j], "raw_z") for j in range(len(SYM_FEAT_NAMES))]
        return np.stack(cols, axis=1)
    def f_base_plus_sym(r):
        return np.concatenate([f_base(r), f_sym_only(r, False)], axis=1)
    def f_base_plus_sym_sh(r):
        return np.concatenate([f_base(r), f_sym_only(r, True)], axis=1)
    def f_bt3_plus_sym(r):
        return np.concatenate([f_bt3_mv(r), transform_vec(r["min_cons_r"], "raw_z")[:, None], f_sym_only(r, False)], axis=1)
    def f_bt3_plus_sym_sh(r):
        return np.concatenate([f_bt3_mv(r), transform_vec(r["min_cons_s"], "raw_z")[:, None], f_sym_only(r, True)], axis=1)

    print("\n  --- [5-Fold Murcko OOF Fusion on CV5.0 vs Mono+S22(orig)] ---", flush=True)
    rr_b, _, w_b = eval_oof(f_base, f_base, 4, np.array([0.5, 1.0, 1.0, 0.0]))
    for nm, fn, sfn, nc in [
        ("Ref: Mono+S22(orig)", f_base, f_base, 4),
        ("Mono+S22(BT3_acq_relw)", f_bt3_acq, f_bt3_mv_sh, 4),
        ("Mono+S22(BT3_blend_mv)", f_bt3_mv, f_bt3_mv_sh, 4),
        ("Mono+S22(orig)+BT2_Sym(11)", f_base_plus_sym, f_base_plus_sym_sh, 4 + len(SYM_FEAT_NAMES)),
        ("Mono+S22(BT3_mv+minC)+BT2_Sym", f_bt3_plus_sym, f_bt3_plus_sym_sh, 5 + len(SYM_FEAT_NAMES)),
    ]:
        anc = np.array([0.5, 1.0, 1.0] + [0.0] * (nc - 3))
        rr_c, sh_c, wc = eval_oof(fn, sfn, nc, anc)
        d = rr_c - rr_b
        ci = cluster_boot_ci(d, scafs, n_boot=10000, seed=42)
        minf = float(min(d[folds == f].mean() for f in range(5)))
        pold = {p: round(float(d[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        sh_d = float((sh_c - rr_b).mean())
        res["oof_fusion"][nm] = dict(
            mrr=round(float(rr_c.mean()), 5), d_ref=round(float(d.mean()), 5),
            ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], minF=round(minf, 5),
            shuf_d=round(sh_d, 5), pol=pold, w=[round(x, 3) for x in wc],
        )
        print(f"    {nm:30s}: MRR={rr_c.mean():.5f} | dRef={d.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | minF={minf:+.5f} | shuf={sh_d:+.5f} | pol={pold}", flush=True)
    return res


def run_world2_np246_and_world1_cache(device: str) -> dict:
    print("\n================ [WORLD 2: np246 & WORLD 1: cb/hard/np1500/tof2k] COMPUTE & CACHE BT-2 + BT-3 ================", flush=True)
    res = {"np246": {}, "world1": {}}

    # 1) np246 union candidates
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    u_df = pd.concat(
        [_build_arm_25_df(top100, c) for c in (None, "d2_ll_fp32", "dnx_2seed_fp32", "blend_d2_05dnx")],
        ignore_index=True,
    ).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)
    cands_np = {str(mid): g["smiles"].astype(str).tolist() for mid, g in u_df.groupby("molecule_id", sort=False)}
    smap_np = load_np246_specs()

    np_sym_pq = FEAT_DIR / "np246_bt2_sym.parquet"
    if not np_sym_pq.is_file():
        sym_np, st = compute_symbolic_physics_features(smap_np, cands_np)
        save_sym_parquet(np_sym_pq, sym_np)
        print(f"  [Saved np246_bt2_sym.parquet] {st}", flush=True)

    np_mv_pq = FEAT_DIR / "np246_bt3_2xs22_mv.parquet"
    if not np_mv_pq.is_file():
        m1, _ = load_s20_xphys_model(S22_S1_CKPT, device=device)
        m2, _ = load_s20_xphys_model(S22_S2_CKPT, device=device)
        mv_np, st = score_molecules_xphys_multiview(smap_np, cands_np, [m1, m2], device=device, max_specs_fwd=16)
        save_mv_parquet(np_mv_pq, mv_np, ["s22_s1", "s22_s2"])
        del m1, m2
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        print(f"  [Saved np246_bt3_2xs22_mv.parquet] {st}", flush=True)

    # Evaluate BT-3 Multi-View inside exact S31a pipeline on np246_d2_05dnx!
    mv_df = pd.read_parquet(np_mv_pq)
    def col_map(col_name):
        out = {}
        for mid, smi, val in zip(mv_df["molecule_id"].astype(str), mv_df["smiles"].astype(str), mv_df[col_name].to_numpy(np.float64)):
            out.setdefault(mid, {})[smi] = float(val)
        return out

    df_np = _build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = load_score_dict(CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))

    mv_maps = {f"{t}_{v}": col_map(f"{t}_{v}") for t in ("s22_s1", "s22_s2") for v in ("orig_avg", "acq_relw", "clean_mv", "blend_mv")}
    mids, scafs, pols, md = [], [], [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        scafs.append(murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
        pols.append(str(g["polarity"].iloc[0]))
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        entry = dict(
            smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            f_d2dnx_z=family_avg_dict(smis, [d2_d, dnx_d], "raw_z"),
        )
        for k, mp in mv_maps.items():
            entry[k] = mp.get(ms, {})
        md[ms] = entry
    scafs = np.asarray(scafs); pols = np.asarray(pols)
    e_s31a = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_s31a = run_c2a_multi(e_s31a, md)[0]

    print("\n  --- [World 2 np246_d2_05dnx: S31a Pipeline with BT-3 Views] ---", flush=True)
    rr_orig = None
    for vn in ("orig_avg", "acq_relw", "clean_mv", "blend_mv"):
        xk = [f"s22_s1_{vn}", f"s22_s2_{vn}"]
        o_d6, n_d6 = run_d6_general(c2_s31a, md, model_keys=xk, mode="mean_z_min_raw")
        o_fin, n_ovf = run_post_d6_4px_overflow(o_d6, e_s31a, md, xk, min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")
        rr_v = rr_vec(o_fin, md, mids)
        if rr_orig is None:
            rr_orig = rr_v
        ci = cluster_boot_ci(rr_v - rr_orig, scafs, n_boot=5000, seed=42)
        pold = {p: round(float((rr_v - rr_orig)[pols == p].mean()), 4) for p in ("pos_only", "dual", "neg_only")}
        res["np246"][vn] = dict(
            mrr=round(float(rr_v.mean()), 5), d_orig=round(float((rr_v - rr_orig).mean()), 5),
            ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], n_d6=n_d6, n_ovf=n_ovf, pol=pold,
        )
        print(f"    S31a({vn:8s}): MRR={rr_v.mean():.5f} (d6={n_d6}, ovf={n_ovf}) | dOrig={(rr_v-rr_orig).mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.3f} | pol={pold}", flush=True)

    # 2) Cache World 1 BT-2 Symbolic Physics + BT-3 Multi-View 4xXPhys on cb, hard, np1500, tof2k!
    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()
    need_w1_mv = any(not (FEAT_DIR / f"{p}_bt3_4xx_mv.parquet").is_file() for p in ("cb", "hard", "np1500", "tof2k"))
    models4 = None
    if need_w1_mv:
        models4 = [
            load_s20_xphys_model(p, device=device)[0]
            for p in (S20_S2_CKPT, S20_S3_CKPT, S22_S1_CKPT, S22_S2_CKPT)
        ]
    for pname in ("cb", "hard", "np1500", "tof2k"):
        df = panels[pname]
        smap = map_panel_mid_to_spec_rows(df, rows_by_key)
        cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
        spq = FEAT_DIR / f"{pname}_bt2_sym.parquet"
        if not spq.is_file():
            sym_p, st = compute_symbolic_physics_features(smap, cands)
            save_sym_parquet(spq, sym_p)
            print(f"  [Saved {pname}_bt2_sym.parquet] {st}", flush=True)
        mpq = FEAT_DIR / f"{pname}_bt3_4xx_mv.parquet"
        if not mpq.is_file():
            mv_p, st = score_molecules_xphys_multiview(smap, cands, models4, device=device, max_specs_fwd=16)
            save_mv_parquet(mpq, mv_p, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"])
            print(f"  [Saved {pname}_bt3_4xx_mv.parquet] {st}", flush=True)
    if models4 is not None:
        del models4
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Quick World 1 S31a comparison across BT-3 views!
    rr_w1 = {p: {} for p in ("cb", "hard", "np1500", "tof2k")}
    ord_cb = {}
    for pname, hi_g, sdir in [("cb", True, JN_SCORES), ("tof2k", False, TOF_JN_SCORES), ("np1500", False, JN_SCORES), ("hard", False, JN_SCORES)]:
        df = panels[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        mv_p = pd.read_parquet(FEAT_DIR / f"{pname}_bt3_4xx_mv.parquet")
        ice_d = _col_dict(df, "ice") if hi_g else {}
        gl_d = _col_dict(df, "gl") if hi_g else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)
        mv_d = {}
        for c in mv_p.columns:
            if c in ("molecule_id", "smiles"): continue
            mp = {}
            for mid, smi, val in zip(mv_p["molecule_id"].astype(str), mv_p["smiles"].astype(str), mv_p[c].to_numpy(np.float64)):
                mp.setdefault(mid, {})[smi] = float(val)
            mv_d[c] = mp
        mids, md = [], {}
        for (mid, g), po in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in po]
            fms = [g["formula"].astype(str).tolist()[i] for i in po]
            lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in po]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            e = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_,
                     has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()),
                     n4=[jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")])
            for k, mp in mv_d.items():
                e[k] = mp.get(ms, {})
            md[ms] = e
        e_std = run_e160_ext(md, mids, lin_blind=False)
        e_a1 = run_e160_ext(md, mids, lin_blind=True)
        o_base = run_c2a_multi(e_std, md)[0]
        c2_a1 = run_c2a_multi(e_a1, md)[0]
        rr_w1[pname]["BASE"] = rr_vec(o_base, md, mids)
        if pname == "cb":
            ord_cb["BASE"] = o_base; md_cb, mids_cb = md, mids
        for vn in ("orig_avg", "acq_relw", "clean_mv", "blend_mv"):
            xk = [f"{t}_{vn}" for t in ("s20_s2", "s20_s3", "s22_s1", "s22_s2")]
            o_d6 = run_d6_general(c2_a1, md, model_keys=xk, mode="mean_z_min_raw")[0]
            o_fin = run_post_d6_4px_overflow(o_d6, e_a1, md, xk, min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
            rr_w1[pname][vn] = rr_vec(o_fin, md, mids)
            if pname == "cb":
                ord_cb[vn] = o_fin

    print("\n  --- [World 1: S31a Pipeline across BT-3 Views] ---", flush=True)
    for vn in ("orig_avg", "acq_relw", "clean_mv", "blend_mv"):
        ds = {p: float((rr_w1[p][vn] - rr_w1[p]["BASE"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1, p2 = prof_w(ds, "P1_Central"), prof_w(ds, "P2_HardPrivate")
        v = check_cb_veto(ord_cb[vn], ord_cb["BASE"], md_cb, mids_cb)["VETO_CLEAN"]
        res["world1"][vn] = dict(d_cb=round(ds["cb"],5), d_hard=round(ds["hard"],5), d_np1500=round(ds["np1500"],5),
                                 d_tof2k=round(ds["tof2k"],5), P1=round(p1,5), P2=round(p2,5), veto=v)
        print(f"    {vn:10s}: cb={ds['cb']:+.5f} hd={ds['hard']:+.5f} np={ds['np1500']:+.5f} tf={ds['tof2k']:+.5f} | P1={p1:+.5f} P2={p2:+.5f} | VETO={'PASS' if v else 'FAIL'}", flush=True)
    return res


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    device = "cuda" if torch.cuda.is_available() else "cpu"

    w3 = run_world3_cv50(device)
    w12 = run_world2_np246_and_world1_cache(device)

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    out = dict(world3_cv50=w3, world1_world2=w12, elapsed_s=round(time.time() - t0, 1))
    out_p = OUT_DIR / "bt2_bt3_falsification_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== BT-2 + BT-3 FALSIFICATION & FEATURE CACHING COMPLETE ({out['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
