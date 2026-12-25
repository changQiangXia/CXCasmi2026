#!/usr/bin/env python3
"""S32 Black-Tech #4: Zero-Leakage Biosynthetic Spectral Molecular Networking Falsification & Feature Caching.

100% [CLEAN-INTERNAL] using official train.parquet / Frozen[36] CSR cache (`spec_meta.parquet`, `spec_off/mz/it.npy`)
and `train_structs.parquet`. Strictly READ-ONLY on frozen `cv42_ruler` and `cv50_ruler`.

Tests across all 3 zero-leakage worlds:
  - World 3 (`CV5.0`, n=1,097): strict IK14 exclusion + shuffled-spectrum null + same-Murcko-scaffold exclusion ablation + 5-fold Murcko OOF fusion vs Mono+S22!
  - World 2 (`np246`, ALL Top-100 candidates!): strict IK14 exclusion + shuffled-spectrum null + standalone & 5-fold Murcko OOF marginal gain over S31a!
  - World 1 (`cb`, `hard`, `np1500`, `tof2k`): strict `|dM|>=0.05 Da` + panel truth IK14 exclusion + feature caching for S32 Listwise MRR Meta-Model!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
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
    SC_DIR,
    _build_arm_25_df,
    cluster_boot_ci,
    cv3,
    fit_listnet_ridge,
    load_score_dict,
    make_murcko_folds,
    murcko_scaf,
    transform_vec,
)
from scripts.run_e1_s31_best_and_xphys_cv50 import build_full_cv50_specs
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore
from src.s32_blacktech_molnet import MN_FEAT_NAMES, build_molnet_ref_index, compute_molnet_features

OUT_DIR = ROOT / "experiments/s32_research"
FEAT_DIR = OUT_DIR / "features"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
TRAIN_STRUCTS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet"
REF_CACHE = FEAT_DIR / "molnet_ref_index_v1.npz"


def smi_to_ik14_set(smiles_iter) -> set[str]:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out: set[str] = set()
    for s in set(smiles_iter):
        try:
            m = Chem.MolFromSmiles(str(s)) if s else None
            if m is not None:
                out.add(Chem.MolToInchiKey(m)[:14])
        except Exception:
            continue
    return out


def save_mn_parquet(path: Path, mn_map: dict[str, dict[str, np.ndarray]]) -> None:
    rows = []
    for mid, sd in mn_map.items():
        for smi, vec in sd.items():
            rec = {"molecule_id": mid, "smiles": smi}
            for k, fn in enumerate(MN_FEAT_NAMES):
                rec[fn] = float(vec[k])
            rows.append(rec)
    pd.DataFrame(rows).to_parquet(path, index=False)


def run_world3_cv50(ref_index: dict) -> dict:
    print("\n================ [BT-4 WORLD 3: CV5.0 n=1,097] MOLECULAR NETWORKING FALSIFICATION ================", flush=True)
    store = S31SlateStore(tier="S")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    pm_smi = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
        columns=["smiles"],
    )["smiles"].astype(str).to_numpy()
    cand_exact = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store.cv50_items}

    excl_ik14s = set(mols_df["inchikey14"].astype(str).tolist()) if "inchikey14" in mols_df.columns else set()
    truth_smis_cv = []
    for it in store.cv50_items:
        lbl = np.asarray(it["labels"])
        ti = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        smis = cand_exact[str(it["molecule_id"])]
        if 0 <= ti < len(smis):
            truth_smis_cv.append(smis[ti])
    excl_ik14s |= smi_to_ik14_set(truth_smis_cv)
    print(f"  [CV5.0 strict zero-leakage] excluding {len(excl_ik14s)} truth IK14s + |dM|>=0.05 Da", flush=True)

    mn_npz = FEAT_DIR / "cv50_bt4_molnet.npz"
    if not mn_npz.is_file():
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
        rng = np.random.default_rng(7000)
        perm = rng.permutation(len(mids))
        for i in range(len(mids)):
            if perm[i] == i:
                perm[i] = (i + 1) % len(mids)
        spec_shuf = {mids[i]: spec_real[mids[int(perm[i])]] for i in range(len(mids))}
        cands = cand_exact

        mn_r, st_r = compute_molnet_features(spec_real, cands, ref_index, exclude_ik14s=excl_ik14s)
        mn_s, st_s = compute_molnet_features(spec_shuf, cands, ref_index, exclude_ik14s=excl_ik14s)
        mn_nosc, st_nosc = compute_molnet_features(
            spec_real, cands, ref_index, exclude_ik14s=excl_ik14s, exclude_scafs_by_mid=mid_to_scaf
        )
        print(f"  [BT-4 CV5.0] real={st_r} | shuf={st_s} | no_same_scaf={st_nosc}", flush=True)

        Kmax = max(len(cand_exact[str(it["molecule_id"])]) for it in store.cv50_items)
        N = len(store.cv50_items)
        arr_r = np.zeros((N, Kmax, len(MN_FEAT_NAMES)), dtype=np.float32)
        arr_s = np.zeros((N, Kmax, len(MN_FEAT_NAMES)), dtype=np.float32)
        arr_ns = np.zeros((N, Kmax, len(MN_FEAT_NAMES)), dtype=np.float32)
        for i, it in enumerate(store.cv50_items):
            ms = str(it["molecule_id"])
            for k, smi in enumerate(cand_exact[ms]):
                if ms in mn_r and smi in mn_r[ms]:
                    arr_r[i, k] = mn_r[ms][smi]
                if ms in mn_s and smi in mn_s[ms]:
                    arr_s[i, k] = mn_s[ms][smi]
                if ms in mn_nosc and smi in mn_nosc[ms]:
                    arr_ns[i, k] = mn_nosc[ms][smi]
        np.savez_compressed(mn_npz, real=arr_r, shuf=arr_s, no_scaf=arr_ns, names=np.array(MN_FEAT_NAMES))

    z_mn = np.load(mn_npz)
    arr_r, arr_s, arr_ns = z_mn["real"], z_mn["shuf"], z_mn["no_scaf"]

    # Load CV5.0 Mono + TRUE S22-s2 scores (from cached cv50_bt3_s22s2_mv.npz) for correlation & 5-fold Murcko OOF fusion!
    d_mv = np.load(FEAT_DIR / "cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    s22_orig_l = list(d_mv["orig_avg_real"])
    recs = []
    for i, it in enumerate(store.cv50_items):
        ms = str(it["molecule_id"])
        smis = cand_exact[ms]
        K = len(smis)
        s22_v = np.asarray(s22_orig_l[i], dtype=np.float64)
        if len(s22_v) != K or np.isnan(s22_v).any():
            s22_v = np.zeros(K, dtype=np.float64)
        lbl = np.asarray(it["labels"])
        ti = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        recs.append(
            dict(
                mid=ms, scaf=mid_to_scaf.get(ms, f"S:{ms}"), fold=mid_to_fold.get(ms, 0),
                pol=str(it["polarity"]), t_idx=ti,
                f0=np.asarray(it["fpnet_ll"], dtype=np.float64),
                d2=np.asarray(it["d2_ll"], dtype=np.float64),
                dnx=np.asarray(it["dnx_ll"], dtype=np.float64),
                s22=s22_v,
                mn_r=arr_r[i, :K].astype(np.float64),
                mn_s=arr_s[i, :K].astype(np.float64),
                mn_ns=arr_ns[i, :K].astype(np.float64),
            )
        )

    scafs = np.array([r["scaf"] for r in recs])
    folds = np.array([r["fold"] for r in recs])
    pols = np.array([r["pol"] for r in recs])

    def solo_mrr(key, col_idx):
        rr = np.zeros(len(recs), dtype=np.float64)
        for i, r in enumerate(recs):
            if r["t_idx"] < 0:
                continue
            v = r[key][:, col_idx]
            # Break all-zero ties randomly (deterministic seed) so constant-0 features don't inherit slate order!
            if np.ptp(v) < 1e-12:
                rr[i] = 1.0 / ((len(v) + 1) / 2.0)  # expected random RR (~0.08)
                continue
            ord_i = np.argsort(-v, kind="mergesort")
            rr[i] = 1.0 / (int(np.flatnonzero(ord_i == r["t_idx"])[0]) + 1)
        return rr

    res = {"standalone": {}, "oof_fusion": {}}
    print("\n  --- [BT-4 Individual Molecular-Network Features on CV5.0: Real vs NoSameScaf vs Shuf & Corr] ---", flush=True)
    for j, fn in enumerate(MN_FEAT_NAMES[:8]):
        rr_r = solo_mrr("mn_r", j)
        rr_ns = solo_mrr("mn_ns", j)
        rr_s = solo_mrr("mn_s", j)
        c_s22, c_d2, c_f0 = [], [], []
        nz_mols = 0
        for r in recs:
            v = r["mn_r"][:, j]
            if np.std(v) > 1e-9:
                nz_mols += 1
                if np.std(r["s22"]) > 1e-9:
                    c_s22.append(spearmanr(v, r["s22"]).statistic)
                if np.std(r["d2"]) > 1e-9:
                    c_d2.append(spearmanr(v, r["d2"]).statistic)
                if np.std(r["f0"]) > 1e-9:
                    c_f0.append(spearmanr(v, r["f0"]).statistic)
        res["standalone"][fn] = dict(
            mrr_real=round(float(rr_r.mean()), 5),
            mrr_noscaf=round(float(rr_ns.mean()), 5),
            mrr_shuf=round(float(rr_s.mean()), 5),
            real_minus_shuf=round(float(rr_r.mean() - rr_s.mean()), 5),
            n_nonzero_mols=nz_mols,
            corr_s22=round(float(np.nanmean(c_s22)) if c_s22 else 0.0, 3),
            corr_d2=round(float(np.nanmean(c_d2)) if c_d2 else 0.0, 3),
            corr_f0=round(float(np.nanmean(c_f0)) if c_f0 else 0.0, 3),
        )
        print(
            f"    {fn:16s}: real={rr_r.mean():.5f} noScaf={rr_ns.mean():.5f} shuf={rr_s.mean():.5f} "
            f"(gap={rr_r.mean()-rr_s.mean():+.5f}, nz={nz_mols}/{len(recs)}) | "
            f"corr S22={res['standalone'][fn]['corr_s22']:+.3f} D2={res['standalone'][fn]['corr_d2']:+.3f} F0={res['standalone'][fn]['corr_f0']:+.3f}",
            flush=True,
        )

    # 5-fold Murcko OOF Fusion vs Mono+S22(orig)!
    def eval_oof(feat_fn, shuf_fn, anc, lam=10.0):
        oof_rr = np.zeros(len(recs), dtype=np.float64)
        sh_rr = np.zeros(len(recs), dtype=np.float64)
        ws = []
        for f in range(5):
            tr_X = [feat_fn(r) for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anc, nonneg=True)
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
        return np.stack([
            transform_vec(r["f0"], "raw_z"),
            transform_vec(r["d2"], "raw_z"),
            transform_vec(r["dnx"], "raw_z"),
            transform_vec(r["s22"], "raw_z"),
        ], axis=1)

    def _mn_cols(r, key, idxs):
        m = r[key]
        # Scale within-slate z-score by confidence gate (mn_best_nbr_sim) so low-sim molecules get ~0 noise!
        conf = float(np.clip((m[0, 8] - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
        cols = [transform_vec(m[:, j], "raw_z") * conf for j in idxs]
        return np.stack(cols, axis=1)

    def make_plus(key, idxs):
        return lambda r: np.concatenate([f_base(r), _mn_cols(r, key, idxs)], axis=1)

    print("\n  --- [5-Fold Murcko OOF Fusion on CV5.0 vs Mono+S22] ---", flush=True)
    rr_b, _, _ = eval_oof(f_base, f_base, np.array([0.5, 1.0, 1.0, 0.0]))
    for nm, idxs, key in [
        ("Ref: Mono+S22", [], "mn_r"),
        ("+BT4(mod_w+max+bio_w) [REAL]", [0, 2, 5], "mn_r"),
        ("+BT4(mod_w+max+bio_w) [NoSameScaf]", [0, 2, 5], "mn_ns"),
        ("+BT4(all 8 conf-gated) [REAL]", [0, 1, 2, 3, 4, 5, 6, 7], "mn_r"),
        ("+BT4(mod_w+nl_w+bio_max+scaf) [REAL]", [0, 3, 6, 7], "mn_r"),
    ]:
        if not idxs:
            fn, sfn = f_base, f_base
            anc = np.array([0.5, 1.0, 1.0, 0.0])
        else:
            fn = make_plus(key, idxs)
            sfn = make_plus("mn_s", idxs)
            anc = np.array([0.5, 1.0, 1.0, 0.0] + [0.0] * len(idxs))
        rr_c, sh_c, wc = eval_oof(fn, sfn, anc)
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
        print(
            f"    {nm:38s}: MRR={rr_c.mean():.5f} | dRef={d.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] "
            f"p={ci['p_gt_0']:.4f} | minF={minf:+.5f} | shuf={sh_d:+.5f} | pol={pold} | w={[round(x,2) for x in wc]}",
            flush=True,
        )
    return res


def run_world2_np246_and_world1(ref_index: dict) -> dict:
    print("\n================ [BT-4 WORLD 2: np246 (ALL TOP-100!) & WORLD 1: cb/hard/np1500/tof2k] ================", flush=True)
    res = {"np246": {}, "world1": {}}

    # 1) World 2: np246 ALL Top-100 candidates (real + shuffled null)!
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    cands_np = {str(mid): g["smiles"].astype(str).tolist() for mid, g in top100.groupby("molecule_id", sort=False)}
    truth_smis_np = top100.loc[top100["is_truth"] == 1, "smiles"].astype(str).tolist()
    excl_np = smi_to_ik14_set(truth_smis_np)
    smap_np = load_np246_specs()

    np_mn_pq = FEAT_DIR / "np246_top100_bt4_molnet.parquet"
    np_mn_sh_pq = FEAT_DIR / "np246_top100_bt4_molnet_shuf.parquet"
    if not (np_mn_pq.is_file() and np_mn_sh_pq.is_file()):
        mids_np = list(cands_np.keys())
        rng = np.random.default_rng(20261209)
        perm = rng.permutation(len(mids_np))
        for i in range(len(mids_np)):
            if perm[i] == i:
                j = (i + 1) % len(mids_np)
                perm[i], perm[j] = perm[j], perm[i]
        smap_np_shuf = {mids_np[i]: smap_np.get(mids_np[perm[i]], []) for i in range(len(mids_np))}

        mn_r, st_r = compute_molnet_features(smap_np, cands_np, ref_index, exclude_ik14s=excl_np)
        mn_s, st_s = compute_molnet_features(smap_np_shuf, cands_np, ref_index, exclude_ik14s=excl_np)
        save_mn_parquet(np_mn_pq, mn_r)
        save_mn_parquet(np_mn_sh_pq, mn_s)
        print(f"  [Saved np246_top100_bt4_molnet] real={st_r} | shuf={st_s}", flush=True)

    # Evaluate standalone Real vs Shuf on np246_d2_05dnx Top-25 AND check Top-100 recall signal!
    mn_df = pd.read_parquet(np_mn_pq)
    mn_sh_df = pd.read_parquet(np_mn_sh_pq)
    df25 = _build_arm_25_df(top100, "blend_d2_05dnx")
    m25_r = df25.merge(mn_df, on=["molecule_id", "smiles"], how="left")
    m25_s = df25.merge(mn_sh_df, on=["molecule_id", "smiles"], how="left")

    print("\n  --- [World 2 np246_d2_05dnx Top-25 Standalone BT-4 Real vs Shuf] ---", flush=True)
    for fn in MN_FEAT_NAMES[:8]:
        rr_r, rr_s = [], []
        for (mid, gr), (_, gs) in zip(m25_r.groupby("molecule_id", sort=False), m25_s.groupby("molecule_id", sort=False)):
            lbl = gr["is_truth"].to_numpy(dtype=np.int64)
            t = int(np.flatnonzero(lbl == 1)[0]) if (lbl == 1).any() else -1
            if t < 0:
                rr_r.append(0.0); rr_s.append(0.0); continue
            vr = gr[fn].fillna(0.0).to_numpy(dtype=np.float64)
            vs = gs[fn].fillna(0.0).to_numpy(dtype=np.float64)
            rr_r.append(1.0 / (int(np.flatnonzero(np.argsort(-vr, kind="mergesort") == t)[0]) + 1) if np.ptp(vr) > 1e-12 else 1.0 / 13.0)
            rr_s.append(1.0 / (int(np.flatnonzero(np.argsort(-vs, kind="mergesort") == t)[0]) + 1) if np.ptp(vs) > 1e-12 else 1.0 / 13.0)
        res["np246"][fn] = dict(
            mrr_real=round(float(np.mean(rr_r)), 5),
            mrr_shuf=round(float(np.mean(rr_s)), 5),
            gap=round(float(np.mean(rr_r) - np.mean(rr_s)), 5),
        )
        print(f"    {fn:16s}: real={np.mean(rr_r):.5f} shuf={np.mean(rr_s):.5f} (gap={np.mean(rr_r)-np.mean(rr_s):+.5f})", flush=True)

    # Check if BT-4 helps np246 Top-100 recall (Recall@25 of blend_d2_05dnx + gamma * mn_mod_w_tan)!
    m100 = top100.merge(mn_df, on=["molecule_id", "smiles"], how="left")
    for gamma in (0.0, 0.25, 0.50, 0.75, 1.0):
        hits25 = 0
        for mid, g in m100.groupby("molecule_id", sort=False):
            b = transform_vec(g["blend_d2_05dnx"].to_numpy(np.float64), "raw_z")
            mn = transform_vec(g["mn_mod_w_tan"].fillna(0.0).to_numpy(np.float64), "raw_z")
            conf = float(np.clip((float(g["mn_best_nbr_sim"].fillna(0.0).iloc[0]) - 0.20) / 0.40, 0.0, 1.0))
            sc = b + gamma * conf * mn
            top25_lbl = g["is_truth"].to_numpy(np.int64)[np.argsort(-sc, kind="mergesort")[:25]]
            if (top25_lbl == 1).any():
                hits25 += 1
        print(f"    [np246 Top-100 -> Top-25 Recall] blend + {gamma:.2f}*conf*mn_mod_w_tan: R@25 = {hits25}/246 ({100*hits25/246:.1f}%)", flush=True)
        res["np246"][f"recall25_gamma_{gamma:.2f}"] = hits25

    # 2) World 1 panels (`cb`, `hard`, `np1500`, `tof2k`)
    panels = cv3.load_base_panels()
    spec_by_key = load_blind_spec_rows_by_key()
    for pname in ("cb", "hard", "np1500", "tof2k"):
        pq_p = FEAT_DIR / f"w1_{pname}_bt4_molnet.parquet"
        if pq_p.is_file():
            print(f"  [Cached] {pq_p.name}", flush=True)
            continue
        df = panels[pname]
        cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
        smap = map_panel_mid_to_spec_rows(df, spec_by_key)
        truth_smis = df.loc[df["label"] == 1, "smiles"].astype(str).tolist()
        excl_p = smi_to_ik14_set(truth_smis)
        mn_p, st_p = compute_molnet_features(smap, cands, ref_index, exclude_ik14s=excl_p)
        save_mn_parquet(pq_p, mn_p)
        # Quick standalone MRR check
        rrs = []
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid)
            lbl = g["label"].to_numpy(np.int64)
            t = int(np.flatnonzero(lbl == 1)[0]) if (lbl == 1).any() else -1
            if t < 0:
                rrs.append(0.0); continue
            smis = g["smiles"].astype(str).tolist()
            v = np.array([mn_p.get(ms, {}).get(s, np.zeros(len(MN_FEAT_NAMES)))[0] for s in smis], dtype=np.float64)
            rrs.append(1.0 / (int(np.flatnonzero(np.argsort(-v, kind="mergesort") == t)[0]) + 1) if np.ptp(v) > 1e-12 else 1.0 / ((len(v)+1)/2.0))
        res["world1"][pname] = dict(st=st_p, solo_mrr_mod_w=round(float(np.mean(rrs)), 5))
        print(f"  [Saved {pq_p.name}] {st_p} | solo_MRR(mn_mod_w_tan)={np.mean(rrs):.5f}", flush=True)

    return res


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    ref_index = build_molnet_ref_index(WORK_DIR, TRAIN_STRUCTS, cache_path=REF_CACHE)
    r3 = run_world3_cv50(ref_index)
    r21 = run_world2_np246_and_world1(ref_index)

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    out = dict(world3_cv50=r3, world2_1=r21, elapsed_s=round(time.time() - t0, 1))
    out_p = OUT_DIR / "bt4_molnet_falsification_report.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== BT-4 MOLNET FALSIFICATION COMPLETE ({out['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
