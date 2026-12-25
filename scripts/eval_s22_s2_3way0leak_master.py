#!/usr/bin/env python3
"""Master 3-World 100% Zero-Leakage Evaluation after `S22-NP384-s2` (3-Way Zero-Leak) Completes!

1. Scores `experiments/s22-xphys-np384-s2/best_fwd_model.pt` on:
   - World 1: `cb`, `hard`, `np1500`, `tof2k` (0% leak!)
   - World 2: `np246` union of base/d2/dnx/blend (0% leak!)
   - World 3: `CV5.0 (n=1,097)` REAL + 1-perm shuffled-spectrum null (0% molecule + 0% Murcko-scaffold leak!)
2. Produces the COMPLETE 3-WORLD ZERO-LEAKAGE COMPARISON TABLE for Codex Round-2 Final Review:
   - World 3 (`CV5.0 n=1,097`, 0% leak for Mono, S22-s2, 2xS31): Mono vs +S22-s2 vs +2xS31 vs +S22-s2+2xS31
     (+ polarity breakdown, 5-fold minF, 10k Murcko bootstrap, real-vs-shuffled gap!).
   - World 1 (`cb, hard, np1500, tof2k`, 0% leak for 4P, 2xS20, 2xS22-NP, 2xS31):
     S30a (`2xS20`) vs `2xS22` vs `4xXPhys (2xS20 + 2xS22)` vs `+ R2(X4 / SX)` vs `+ S31X_rem` (+ `cb VETO`!).
   - World 2 (`np246_{base, d2, d2_05dnx}`, 0% leak for 4P, 2xS22-NP, 2xS31, D2, DNX — ZERO S20!):
     A1 vs `D6(S22_s1)` vs `D6(S22_s2)` vs `D6(2xS22 Unan / MeanZ)` vs `+ R2(D2+DNX 0.25/0.30)`
     vs `+ D2Xrem10 (z1.5 / z1.8)` vs `+ S31_D2X_rem` (+ per-polarity, MW>=450, 10k Murcko bootstrap, shuffled-DNX null!).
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

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.bench_jnliang6p_plus_xphys2x384 import _save_score_pq
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.run_e2_multifamily_rankmatch_matrix import (
    CV42_MANIFEST,
    CV42_SCORES,
    CV50_DIR,
    CV50_SLATES,
    EXPECTED_CV42_SHA,
    EXPECTED_CV50_SHA,
    JN_SCORES,
    S20_S2_DIR,
    S20_S3_DIR,
    S31_ROOT,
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
    rr_vec,
    run_c2a_multi,
    run_e160_ext,
    sha256_file,
    transform_dict,
    transform_vec,
)
from scripts.run_e3_gold_architecture_probe import (
    prof_w,
    run_d6_general,
    run_secondary_r1_if_unmoved,
)
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys
import math
from scripts.run_e2_multifamily_rankmatch_matrix import z_c2


def run_post_d6_4px_overflow(
    orders_after: dict[str, list[int]],
    orders_orig: dict[str, list[int]],
    md: dict[str, dict],
    x_keys: list[str],
    *,
    min_x_dz: float = 0.8,
    min_4p_mean_dz: float = 0.8,
    top_k: int = 10,
    x_mode: str = "mean",  # "all" | "mean"
) -> tuple[dict[str, list[int]], int]:
    """Post-(C2a4 -> D6) 2-family unanimous overflow (4P 4/4 + Forward XPhys)."""
    out, n_sw = {}, 0
    for mid, cur in orders_after.items():
        if cur[0] != orders_orig[mid][0]:
            out[mid] = list(cur); continue
        d = md[mid]
        if d["lib_max"] >= 0.825 or d["has_ice"] or d["has_gl"] or len(cur) < 2:
            out[mid] = list(cur); continue
        L = [d["smis"][i] for i in cur[:25]]
        F = [d["fms"][i] for i in cur[:25]]
        lead, fl = L[0], F[0]
        z_n4 = [z_c2(L, m) for m in d["n4"]]
        z_xs = [z_c2(L, d.get(k, {})) for k in x_keys]
        if any(lead not in z or not math.isfinite(z[lead]) for z in z_n4 + z_xs):
            out[mid] = list(cur); continue
        best = None
        for pos in range(1, min(top_k, len(L))):
            if F[pos] != fl:
                continue
            c = L[pos]
            if any(c not in z or not math.isfinite(z[c]) for z in z_n4 + z_xs):
                continue
            dz4 = [z[c] - z[lead] for z in z_n4]
            dzx = [z[c] - z[lead] for z in z_xs]
            x_ok = all(v > min_x_dz for v in dzx) if x_mode == "all" else (all(v > 0.0 for v in dzx) and float(np.mean(dzx)) > min_x_dz)
            if not (all(v > 0.0 for v in dz4) and float(np.mean(dz4)) >= min_4p_mean_dz and x_ok):
                continue
            sc = 0.5 * float(np.mean(dz4)) + 0.5 * float(np.mean(dzx))
            if best is None or sc > best[0]:
                best = (sc, pos)
        if best is not None:
            p = best[1]
            out[mid] = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
            n_sw += 1
        else:
            out[mid] = list(cur)
    return out, n_sw

S22_S2_CKPT = ROOT / "experiments/s22-xphys-np384-s2/best_fwd_model.pt"
SC_DIR = ROOT / "experiments/s22-xphys-np384-s2/scores"
SC_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR = ROOT / "experiments/s31_research_1208"


def score_s22_s2_everywhere(device: str) -> tuple[str, dict]:
    """Score S22-NP384-s2 on World 1 (4 panels), World 2 (np246), and World 3 (CV5.0 real+shuf)."""
    sha = sha256_file(S22_S2_CKPT)
    need_w12 = any(not (SC_DIR / f"{p}_s22s2_fwd.parquet").is_file() for p in ("cb", "hard", "np1500", "tof2k", "np246"))
    cv50_npz = SC_DIR / "cv50_s22s2_fwd.npz"
    need_cv50 = not cv50_npz.is_file()

    if need_w12 or need_cv50:
        mdl, sha_l = load_s20_xphys_model(S22_S2_CKPT, device=device)
        assert sha_l == sha
        print(f"[S22-NP384-s2] Loaded {S22_S2_CKPT} sha={sha[:12]} on {device}", flush=True)

        if need_w12:
            panels = cv3.load_base_panels()
            rows_by_key = load_blind_spec_rows_by_key()
            for pname in ("cb", "hard", "np1500", "tof2k"):
                op = SC_DIR / f"{pname}_s22s2_fwd.parquet"
                if op.is_file():
                    continue
                t1 = time.time()
                df = panels[pname]
                smap = map_panel_mid_to_spec_rows(df, rows_by_key)
                cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
                fd, _, _, st = score_molecules_xphys(smap, cands, mdl, device=device, run_fwd=True, run_iso=False)
                _save_score_pq(op, fd, "s22_s2_fwd")
                print(f"  [Scored {pname}] {len(fd)} mols in {time.time()-t1:.1f}s | {st}", flush=True)

            op_np = SC_DIR / "np246_s22s2_fwd.parquet"
            if not op_np.is_file():
                t1 = time.time()
                top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
                u_df = pd.concat(
                    [_build_arm_25_df(top100, c) for c in (None, "d2_ll_fp32", "dnx_2seed_fp32", "blend_d2_05dnx")],
                    ignore_index=True,
                ).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)
                cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in u_df.groupby("molecule_id", sort=False)}
                smap = load_np246_specs()
                fd, _, _, st = score_molecules_xphys(smap, cands, mdl, device=device, run_fwd=True, run_iso=False)
                _save_score_pq(op_np, fd, "s22_s2_fwd")
                print(f"  [Scored np246] {len(fd)} mols in {time.time()-t1:.1f}s | {st}", flush=True)

        if need_cv50:
            t1 = time.time()
            from scripts.run_e1_s31_best_and_xphys_cv50 import build_full_cv50_specs
            store = S31SlateStore(tier="S")
            raw_specs = build_full_cv50_specs(store)
            assert len(raw_specs) == len(store.cv50_items)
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
            perm_sh = rng_sh.permutation(len(mids))
            for i in range(len(mids)):
                if perm_sh[i] == i:
                    perm_sh[i] = (i + 1) % len(mids)
            spec_shuf = {mids[i]: spec_real[mids[int(perm_sh[i])]] for i in range(len(mids))}
            pm_smi = pd.read_parquet(
                ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
                columns=["smiles"],
            )["smiles"].astype(str).to_numpy()
            cand_exact = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store.cv50_items}
            fd_r, _, _, st_r = score_molecules_xphys(spec_real, cand_exact, mdl, device=device, run_fwd=True, run_iso=False)
            fd_s, _, _, _ = score_molecules_xphys(spec_shuf, cand_exact, mdl, device=device, run_fwd=True, run_iso=False)
            arr_r, arr_s = [], []
            for it in store.cv50_items:
                ms = str(it["molecule_id"])
                smis = cand_exact[ms]
                dr, ds = fd_r.get(ms, {}), fd_s.get(ms, {})
                arr_r.append(np.array([float(dr.get(s, np.nan)) for s in smis], dtype=np.float64))
                arr_s.append(np.array([float(ds.get(s, np.nan)) for s in smis], dtype=np.float64))
            np.savez(cv50_npz, real=np.array(arr_r, dtype=object), shuf=np.array(arr_s, dtype=object))
            print(f"  [Scored CV5.0 real+shuf] {len(arr_r)} mols in {time.time()-t1:.1f}s | {st_r}", flush=True)

        del mdl
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    d_cv = np.load(cv50_npz, allow_pickle=True)
    return sha, dict(real=list(d_cv["real"]), shuf=list(d_cv["shuf"]))


def eval_world3_cv50_0leak(cv50_s22s2: dict) -> dict:
    """100% TRUE ZERO-LEAKAGE CV5.0 (n=1,097) comparing Mono, +S22-s2, +2xS31, +S22-s2+2xS31."""
    store = S31SlateStore(tier="S")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)
    s31_c = np.load(RES_DIR / "cv50_s31_all4_cache.npz", allow_pickle=True)
    s42_l, s42_ls = list(s31_c["s42_latest"]), list(s31_c["s42_latest_shuf0"])
    s13_b, s13_bs = list(s31_c["s1337_best"]), list(s31_c["s1337_best_shuf0"])

    recs = []
    for idx, it in enumerate(store.cv50_items):
        lbl = it["labels"]
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        pis = it["cand_pis"]
        t_fm = store.pool_formula[pis[t_idx]] if t_idx >= 0 else ""
        sf_mask = (store.pool_formula[pis] == t_fm) if t_idx >= 0 else np.zeros(len(pis), dtype=bool)
        recs.append(dict(
            mid=str(it["molecule_id"]), fold=mid_to_fold[str(it["molecule_id"])],
            scaf=mid_to_scaf[str(it["molecule_id"])], polarity=str(it["polarity"]),
            t_idx=t_idx, sf_mask=sf_mask,
            f0=it["fpnet_ll"].astype(np.float64), d2=it["d2_ll"].astype(np.float64), dnx=it["dnx_ll"].astype(np.float64),
            s42=s42_l[idx].astype(np.float64), s42_s=s42_ls[idx].astype(np.float64),
            s13=s13_b[idx].astype(np.float64), s13_s=s13_bs[idx].astype(np.float64),
            x22=cv50_s22s2["real"][idx].astype(np.float64), x22_s=cv50_s22s2["shuf"][idx].astype(np.float64),
        ))

    scafs = np.array([r["scaf"] for r in recs])
    folds = np.array([r["fold"] for r in recs])
    pols = np.array([r["polarity"] for r in recs])

    def run_5fold(mode: str, feat_fn, shuf_fn, lam, anchor):
        oof_rr = np.zeros(len(recs), dtype=np.float64)
        sh_rr = np.zeros(len(recs), dtype=np.float64)
        sf_rr = []
        ws = []
        for f in range(5):
            tr_X = [feat_fn(r, mode) for r in recs if r["fold"] != f]
            tr_t = [r["t_idx"] for r in recs if r["fold"] != f]
            w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anchor, nonneg=True)
            ws.append(w.tolist())
            for i, r in enumerate(recs):
                if r["fold"] != f:
                    continue
                t = r["t_idx"]
                if t >= 0:
                    sc = feat_fn(r, mode) @ w
                    sc_s = shuf_fn(r, mode) @ w
                    oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == t)[0]) + 1)
                    sh_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc_s, kind="mergesort") == t)[0]) + 1)
                    if int(r["sf_mask"].sum()) >= 2:
                        sf_m = r["sf_mask"]
                        l_sf = np.zeros(len(sc), dtype=np.int64); l_sf[t] = 1
                        sf_rr.append(1.0 / (int(np.flatnonzero(l_sf[sf_m][np.argsort(-sc[sf_m], kind="mergesort")] == 1)[0]) + 1))
        return oof_rr, sh_rr, float(np.mean(sf_rr)), np.mean(ws, axis=0).tolist()

    def f_mono(r, m):
        return np.stack([transform_vec(r["f0"], m), transform_vec(r["d2"], m), transform_vec(r["dnx"], m)], axis=1)
    def f_s31(r, m):
        fs = transform_vec(0.5 * (transform_vec(r["s42"], m) + transform_vec(r["s13"], m)), m)
        return np.concatenate([f_mono(r, m), fs[:, None]], axis=1)
    def f_s31_sh(r, m):
        fs = transform_vec(0.5 * (transform_vec(r["s42_s"], m) + transform_vec(r["s13_s"], m)), m)
        return np.concatenate([f_mono(r, m), fs[:, None]], axis=1)
    def f_x22(r, m):
        fx = transform_vec(r["x22"], m)
        return np.concatenate([f_mono(r, m), fx[:, None]], axis=1)
    def f_x22_sh(r, m):
        fx = transform_vec(r["x22_s"], m)
        return np.concatenate([f_mono(r, m), fx[:, None]], axis=1)
    def f_both(r, m):
        fs = transform_vec(0.5 * (transform_vec(r["s42"], m) + transform_vec(r["s13"], m)), m)
        fx = transform_vec(r["x22"], m)
        return np.concatenate([f_mono(r, m), fs[:, None], fx[:, None]], axis=1)
    def f_both_sh(r, m):
        fs = transform_vec(0.5 * (transform_vec(r["s42_s"], m) + transform_vec(r["s13_s"], m)), m)
        fx = transform_vec(r["x22_s"], m)
        return np.concatenate([f_mono(r, m), fs[:, None], fx[:, None]], axis=1)

    # Standalone S22-s2 real & shuf MRR on CV5.0
    st_r = float(np.mean([1.0 / (int(np.flatnonzero(np.argsort(-r["x22"], kind="mergesort") == r["t_idx"])[0]) + 1) for r in recs if r["t_idx"] >= 0]))
    st_s = float(np.mean([1.0 / (int(np.flatnonzero(np.argsort(-r["x22_s"], kind="mergesort") == r["t_idx"])[0]) + 1) for r in recs if r["t_idx"] >= 0]))
    print(f"\n================ WORLD 3: 100% 3-WAY ZERO-LEAK CV5.0 (n={len(recs)}) ================", flush=True)
    print(f"  [Standalone S22-NP384-s2 0% leak] real MRR25={st_r:.5f} | shuf0 MRR25={st_s:.5f} (gap={st_r-st_s:+.5f})", flush=True)

    out = dict(standalone_s22s2_real=round(st_r, 5), standalone_s22s2_shuf=round(st_s, 5), modes={})
    for mode in ("raw_z", "probit"):
        rr_m, _, sf_m, w_m = run_5fold(mode, f_mono, f_mono, np.array([0.05]*3), np.array([0.5, 1.0, 1.0]))
        rr_s, sh_s, sf_s, w_s = run_5fold(mode, f_s31, f_s31_sh, np.array([0.05]*4), np.array([0.5, 1.0, 1.0, 0.0]))
        rr_x, sh_x, sf_x, w_x = run_5fold(mode, f_x22, f_x22_sh, np.array([0.05]*4), np.array([0.5, 1.0, 1.0, 0.0]))
        rr_b, sh_b, sf_b, w_b = run_5fold(mode, f_both, f_both_sh, np.array([0.05]*5), np.array([0.5, 1.0, 1.0, 0.0, 0.0]))

        mres = {}
        for nm, rr, sh, sf, w in [
            ("Mono", rr_m, rr_m, sf_m, w_m),
            ("Mono+2xS31", rr_s, sh_s, sf_s, w_s),
            ("Mono+S22_s2", rr_x, sh_x, sf_x, w_x),
            ("Mono+2xS31+S22_s2", rr_b, sh_b, sf_b, w_b),
        ]:
            d = rr - rr_m
            ci = cluster_boot_ci(d, scafs, n_boot=10000, seed=42)
            minf = float(min(d[folds == f].mean() for f in range(5)))
            pold = {p: round(float(d[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only") if (pols == p).any()}
            mres[nm] = dict(
                mrr=round(float(rr.mean()), 5), sf=round(sf, 5), d_mono=round(float(d.mean()), 5),
                ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]], minF=round(minf, 5),
                shuf_d=round(float((sh - rr_m).mean()), 5), pol=pold, w=[round(x, 3) for x in w],
            )
            print(f"  [{mode:6s} | {nm:18s}] MRR={rr.mean():.5f} (SF={sf:.5f}) | dMono={d.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | minF={minf:+.5f} | shuf={float((sh-rr_m).mean()):+.5f} | pol={pold}", flush=True)
        ci_bx = cluster_boot_ci(rr_b - rr_x, scafs, n_boot=10000, seed=42)
        ci_bs = cluster_boot_ci(rr_b - rr_s, scafs, n_boot=10000, seed=42)
        mres["marginal_both_vs_x22"] = dict(delta=round(float((rr_b-rr_x).mean()), 5), ci=[ci_bx["ci_lo_95"], ci_bx["ci_hi_95"], ci_bx["p_gt_0"]])
        mres["marginal_both_vs_s31"] = dict(delta=round(float((rr_b-rr_s).mean()), 5), ci=[ci_bs["ci_lo_95"], ci_bs["ci_hi_95"], ci_bs["p_gt_0"]])
        print(f"  [{mode:6s} | MARGINAL] +S31 over S22_s2: {float((rr_b-rr_x).mean()):+.5f} (p={ci_bx['p_gt_0']:.4f}) | +S22_s2 over S31: {float((rr_b-rr_s).mean()):+.5f} (p={ci_bs['p_gt_0']:.4f})", flush=True)
        out["modes"][mode] = mres
    return out


def eval_world1_and_world2() -> tuple[dict, dict]:
    # World 1: 100% zero-leak for 4P, 2xS20, 2xS22-NP, 2xS31
    panels_raw = cv3.load_base_panels()
    s22_s1_map = dict(
        cb=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )
    w1_md, w1_mids = {}, {}
    for pname, has_icegl, sdir in [("cb", True, JN_SCORES), ("tof2k", False, TOF_JN_SCORES), ("np1500", False, JN_SCORES), ("hard", False, JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_1 = s22_s1_map[pname]
        s22_2 = load_score_dict(SC_DIR / f"{pname}_s22s2_fwd.parquet", ("s22_s2_fwd",))
        s42_l = load_score_dict(S31_ROOT / "eval_scores" / f"{pname}_s31_scores.parquet", ("s31_logit",))
        s13_b = load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{pname}_s31_scores.parquet", ("s31_logit",))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)
        mids, md = [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values()); hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            x20_2, x20_3, x22_1, x22_2 = s20_2.get(ms, {}), s20_3.get(ms, {}), s22_1.get(ms, {}), s22_2.get(ms, {})
            d42, d13 = s42_l.get(ms, {}), s13_b.get(ms, {})
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=x20_2, s20_s3=x20_3, s22_s1=x22_1, s22_s2=x22_2, s42_l=d42, s13_b=d13,
                f_x4_p=family_avg_dict(smis, [x20_2, x20_3, x22_1, x22_2], "probit"),
                f_x4_z=family_avg_dict(smis, [x20_2, x20_3, x22_1, x22_2], "raw_z"),
                f_s31_p=family_avg_dict(smis, [d42, d13], "probit"),
            )
        w1_md[pname], w1_mids[pname] = md, mids

    w1_arms = [
        ("BASE_0531", lambda c: run_c2a_multi(c["e_std"], c["md"])[0]),
        ("S30a_A1_D6(2xS20)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3"])[0]),
        ("A1_D6(S22_s1_only)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s22_s1"])[0]),
        ("A1_D6(S22_s2_only)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s22_s2"])[0]),
        ("A1_D6(2xS22_Unan)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s22_s1", "s22_s2"], mode="unanimous")[0]),
        ("A1_D6(2xS22_MeanZ)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]),
        ("A1_D6(4xXPhys_Unan)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="unanimous")[0]),
        ("A1_D6(4xXPhys_MeanZ)", lambda c: run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]),
        ("A1_D6(4xX_MeanZ)+4PX_Ovf(all.8,.8)", lambda c: run_post_d6_4px_overflow(run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0], c["e_a1"], c["md"], ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="all")[0]),
        ("A1_D6(4xX_MeanZ)+4PX_Ovf(mean.8,.8)", lambda c: run_post_d6_4px_overflow(run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0], c["e_a1"], c["md"], ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]),
        ("A1_D6(4xX_MeanZ)+4PX_Ovf(mean.5,.8)", lambda c: run_post_d6_4px_overflow(run_d6_general(run_c2a_multi(c["e_a1"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0], c["e_a1"], c["md"], ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.5, min_4p_mean_dz=0.8, x_mode="mean")[0]),
        ("R2(X4p15)_C2a4_D6(4xX)+4PX(m.8,.8)", lambda c: run_post_d6_4px_overflow(run_d6_general(run_c2a_multi(c["e_r2_x4"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0], c["e_r2_x4"], c["md"], ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]),
        ("R2(SX4p)_C2a4_D6(4xX)+4PX(m.8,.8)", lambda c: run_post_d6_4px_overflow(run_d6_general(run_c2a_multi(c["e_r2_sx4"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0], c["e_r2_sx4"], c["md"], ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]),
        ("R2(SX4p)_C2a4_D6(4xX_MeanZ)_S31rem", lambda c: run_secondary_r1_if_unmoved(run_d6_general(run_c2a_multi(c["e_r2_sx4"], c["md"])[0], c["md"], model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0], c["e_r2_sx4"], c["md"], model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x4_z"])[0]),
    ]
    rr_w1 = {p: {} for p in ("cb", "hard", "np1500", "tof2k")}
    ord_cb = {}
    for pname in ("cb", "hard", "np1500", "tof2k"):
        md, mids = w1_md[pname], w1_mids[pname]
        ctx = dict(
            md=md, mids=mids,
            e_std=run_e160_ext(md, mids, lin_blind=False),
            e_a1=run_e160_ext(md, mids, lin_blind=True),
            e_r2_x4=run_e160_ext(md, mids, lin_blind=True, extras=[("f_x4_p", 0.15)]),
            e_r2_sx4=run_e160_ext(md, mids, lin_blind=True, extras=[("f_s31_p", 0.16), ("f_x4_p", 0.12)]),
        )
        for nm, fn in w1_arms:
            oo = fn(ctx)
            rr_w1[pname][nm] = rr_vec(oo, md, mids)
            if pname == "cb":
                ord_cb[nm] = oo
    ds_s30a = {p: float((rr_w1[p]["S30a_A1_D6(2xS20)"] - rr_w1[p]["BASE_0531"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
    p1_s30a, p2_s30a = prof_w(ds_s30a, "P1_Central"), prof_w(ds_s30a, "P2_HardPrivate")
    print("\n================ WORLD 1: 100% ZERO-LEAK (4P + 2xS20 + 2xS22-NP + 2xS31) ================", flush=True)
    print(f"{'Arm':36s} | {'d_cb':>8s} | {'d_hard':>8s} | {'d_np15':>8s} | {'d_tof2k':>8s} | {'P1':>8s} | {'P2':>8s} | {'dP1_S30a':>8s} | {'dP2_S30a':>8s} | VETO", flush=True)
    print("-" * 132, flush=True)
    w1_res = {}
    for nm, _ in w1_arms:
        ds = {p: float((rr_w1[p][nm] - rr_w1[p]["BASE_0531"]).mean()) for p in ("cb", "hard", "np1500", "tof2k")}
        p1, p2 = prof_w(ds, "P1_Central"), prof_w(ds, "P2_HardPrivate")
        v = check_cb_veto(ord_cb[nm], ord_cb["BASE_0531"], w1_md["cb"], w1_mids["cb"])
        w1_res[nm] = dict(d_cb=round(ds["cb"],5), d_hard=round(ds["hard"],5), d_np1500=round(ds["np1500"],5), d_tof2k=round(ds["tof2k"],5),
                          P1=round(p1,5), P2=round(p2,5), dP1_S30a=round(p1-p1_s30a,5), dP2_S30a=round(p2-p2_s30a,5), veto=v["VETO_CLEAN"])
        print(f"{nm:36s} | {ds['cb']:+8.5f} | {ds['hard']:+8.5f} | {ds['np1500']:+8.5f} | {ds['tof2k']:+8.5f} | {p1:+8.5f} | {p2:+8.5f} | {p1-p1_s30a:+8.5f} | {p2-p2_s30a:+8.5f} | {'PASS' if v['VETO_CLEAN'] else 'FAIL'}", flush=True)

    # World 2: 100% TRUE ZERO-LEAK np246 (4P + 2xS22-NP + 2xS31 + D2 + DNX — ZERO S20!)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_1_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = load_score_dict(SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))

    w2_res = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = load_score_dict(CV42_SCORES / v11_fn, ("v11_cv",))
        s42_l = load_score_dict(S31_ROOT / "eval_scores" / f"{arm_name}_s31_scores.parquet", ("s31_logit",))
        s13_b = load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{arm_name}_s31_scores.parquet", ("s31_logit",))
        mids, scafs, pols, mws, md = [], [], [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            pols.append(str(g["polarity"].iloc[0])); mws.append(float(g["exact_mass"].median()))
            d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(dtype=np.float64)))
            dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(dtype=np.float64)))
            shuf_dnx_d = dict(zip(smis, g["shuf_dnx_z"].to_numpy(dtype=np.float64)))
            x1, x2 = s22_1_np.get(ms, {}), s22_2_np.get(ms, {})
            d42, d13 = s42_l.get(ms, {}), s13_b.get(ms, {})
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s22_s1=x1, s22_s2=x2, d2=d2_d, dnx=dnx_d, shuf_dnx=shuf_dnx_d, s42_l=d42, s13_b=d13,
                f_x2_z=family_avg_dict(smis, [x1, x2], "raw_z"),
                f_x2_p=family_avg_dict(smis, [x1, x2], "probit"),
                f_d2dnx_z=family_avg_dict(smis, [d2_d, dnx_d], "raw_z"),
                f_s31_p=family_avg_dict(smis, [d42, d13], "probit"),
            )
        scafs = np.asarray(scafs); pols = np.asarray(pols); mws = np.asarray(mws)
        e_std = run_e160_ext(md, mids, lin_blind=False)
        e_a1 = run_e160_ext(md, mids, lin_blind=True)
        e_d2_25 = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.25)])
        e_d2_30 = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
        e_d2_30_x10 = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30), ("f_x2_p", 0.10)])
        e_shuf = run_e160_ext(md, mids, lin_blind=True, extras=[("shuf_dnx", 0.30)])

        c4_a1 = run_c2a_multi(e_a1, md)[0]
        c4_d25 = run_c2a_multi(e_d2_25, md)[0]
        c4_d30 = run_c2a_multi(e_d2_30, md)[0]
        c4_d30x = run_c2a_multi(e_d2_30_x10, md)[0]

        o_ref_2x = run_d6_general(c4_a1, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        o_d25_2x = run_d6_general(c4_d25, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        o_d30_2x = run_d6_general(c4_d30, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        o_d30_2xu = run_d6_general(c4_d30, md, model_keys=["s22_s1", "s22_s2"], mode="unanimous")[0]
        o_d30x_2x = run_d6_general(c4_d30x, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        o_d30_2x_rem15, n15 = run_secondary_r1_if_unmoved(o_d30_2x, e_d2_30, md, model_keys=("d2", "dnx"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x2_z"], top_k=10)
        o_d30_2x_rem18, n18 = run_secondary_r1_if_unmoved(o_d30_2x, e_d2_30, md, model_keys=("d2", "dnx"), z_thr=1.8, min_4p_agree=4, extra_agree_keys=["f_x2_z"], top_k=10)
        o_d25_2x_rem15, n25_15 = run_secondary_r1_if_unmoved(o_d25_2x, e_d2_25, md, model_keys=("d2", "dnx"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x2_z"], top_k=10)
        o_d30_2x_s31d2, ns31 = run_secondary_r1_if_unmoved(o_d30_2x_rem15, e_d2_30, md, model_keys=("s42_l", "s13_b"), z_thr=1.5, min_4p_agree=4, extra_agree_keys=["f_x2_z", "f_d2dnx_z"], top_k=10)
        o_pure_ov88, np88 = run_post_d6_4px_overflow(o_ref_2x, e_a1, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")
        o_d25_ov88, n25_88 = run_post_d6_4px_overflow(o_d25_2x, e_d2_25, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")
        o_d30_ov88m, n30_88m = run_post_d6_4px_overflow(o_d30_2x, e_d2_30, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")
        o_d30_ov88a, n30_88a = run_post_d6_4px_overflow(o_d30_2x, e_d2_30, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="all")
        o_d30_ov58m, n30_58m = run_post_d6_4px_overflow(o_d30_2x, e_d2_30, md, ["s22_s1", "s22_s2"], min_x_dz=0.5, min_4p_mean_dz=0.8, x_mode="mean")

        w2_arms = [
            ("0531_std", run_c2a_multi(e_std, md)[0]),
            ("0531_A1", c4_a1),
            ("A1_D6(S22_s1_only)", run_d6_general(c4_a1, md, model_keys=["s22_s1"])[0]),
            ("A1_D6(S22_s2_only)", run_d6_general(c4_a1, md, model_keys=["s22_s2"])[0]),
            ("A1_D6(2xS22_Unan)", run_d6_general(c4_a1, md, model_keys=["s22_s1", "s22_s2"], mode="unanimous")[0]),
            ("Ref: A1_D6(2xS22_MeanZ)", o_ref_2x),
            (f"Pure A1+D6(2xS22)+4PX_Ovf(m.8,.8)({np88})", o_pure_ov88),
            ("R2(D2DNX25)+D6(2xS22_MeanZ)", o_d25_2x),
            ("R2(D2DNX30)+D6(2xS22_MeanZ)", o_d30_2x),
            ("R2(D2DNX30)+D6(2xS22_Unan)", o_d30_2xu),
            ("R2(D2DNX30+X2p10)+D6(2xS22_MeanZ)", o_d30x_2x),
            (f"R2(D2DNX25)+D6(2xS22)+4PX_Ovf(m.8,.8)({n25_88})", o_d25_ov88),
            (f"R2(D2DNX30)+D6(2xS22)+4PX_Ovf(m.8,.8)({n30_88m})", o_d30_ov88m),
            (f"R2(D2DNX30)+D6(2xS22)+4PX_Ovf(a.8,.8)({n30_88a})", o_d30_ov88a),
            (f"R2(D2DNX30)+D6(2xS22)+4PX_Ovf(m.5,.8)({n30_58m})", o_d30_ov58m),
            (f"R2(D2DNX25)+D6(2xS22)+D2Xrem15({n25_15})", o_d25_2x_rem15),
            (f"R2(D2DNX30)+D6(2xS22)+D2Xrem15({n15})", o_d30_2x_rem15),
            (f"R2(D2DNX30)+D6(2xS22)+D2Xrem18({n18})", o_d30_2x_rem18),
            (f"R2(D2DNX30)+D6+D2Xrem+S31D2rem({ns31})", o_d30_2x_s31d2),
            ("NULL_R2(SHUF_DNX)+D6(2xS22_MeanZ)", run_d6_general(run_c2a_multi(e_shuf, md)[0], md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]),
        ]
        rr_ref = rr_vec(o_ref_2x, md, mids)
        rr_a1 = rr_vec(c4_a1, md, mids)
        w2_res[arm_name] = {}
        print(f"\n=== WORLD 2 TRUE 0-LEAK {arm_name} (Ref=A1+D6(2xS22_MeanZ)={rr_ref.mean():.5f}) ===", flush=True)
        for nm, oo in w2_arms:
            rr = rr_vec(oo, md, mids)
            ci = cluster_boot_ci(rr - rr_ref, scafs, n_boot=10000, seed=42)
            ci_a1 = cluster_boot_ci(rr - rr_a1, scafs, n_boot=10000, seed=42)
            pold = {p: round(float((rr[pols == p] - rr_ref[pols == p]).mean()), 4) for p in ("pos_only", "dual", "neg_only")}
            mw450 = round(float((rr[mws >= 450] - rr_ref[mws >= 450]).mean()), 4)
            w2_res[arm_name][nm] = dict(
                mrr=round(float(rr.mean()), 5), d_A1=round(float(rr.mean()-rr_a1.mean()), 5),
                ci_A1=[ci_a1["ci_lo_95"], ci_a1["ci_hi_95"], ci_a1["p_gt_0"]],
                d_ref=round(float(rr.mean()-rr_ref.mean()), 5),
                ci_ref=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
                pol=pold, mw450=mw450,
            )
            print(f"  {nm:40s} | {rr.mean():.5f} | dA1={rr.mean()-rr_a1.mean():+.5f} | dRef={rr.mean()-rr_ref.mean():+.5f} [{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.3f} | mw450={mw450:+.4f}", flush=True)
    return w1_res, w2_res


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sha, cv50_s22s2 = score_s22_s2_everywhere(device)
    w3_res = eval_world3_cv50_0leak(cv50_s22s2)
    w1_res, w2_res = eval_world1_and_world2()
    out = dict(s22_s2_sha256=sha, world3_cv50=w3_res, world1=w1_res, world2_np246=w2_res, elapsed_s=round(time.time()-t0, 1))
    (RES_DIR / "master_3world_0leak_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    print(f"\n=== MASTER 3-WORLD 0-LEAK REPORT SAVED ({time.time()-t0:.1f}s) -> {RES_DIR / 'master_3world_0leak_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
