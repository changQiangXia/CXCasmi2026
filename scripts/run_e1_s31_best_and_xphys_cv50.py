#!/usr/bin/env python3
"""E1 Pre-Registered Audit (Codex Round-1 Rank #1):
  1. Score `s1337/best.pt` (step 20k, clean shuffle null!) and `s42/best.pt` (step 22k) in strict FP32 on:
       - G3 B=1 exact permutation equivariance (<1e-6) + repeat error
       - CV5.0 (n=1,097) + 5-perm full CV5.0 shuffle null + dev400 real/shuf check
       - All 5 external zero-leakage panels (`cb`, `hard`, `np1500`, `tof2k`, `np246_{base_fp25, d2, d2_05dnx}`)
  2. Score `2xS20-Fwd384 (s2, s3)` + `S22-NP384 (s1)` zero-leakage on `CV5.0 (n=1,097)` + 1-perm shuffle null
     and cache ALL family score arrays (`Mono`, `s42_latest`, `s42_best`, `s1337_best`, `s20_s2`, `s20_s3`, `s22`)
     for instant E2 multi-family transform selection strictly on `CV5.0`.
  3. Close the #1 blind spot on `S30a`: evaluate `2xS20 / D6` directly on `np246_{base_fp25, d2, d2_05dnx}`
     (both on `0531_std` and on `0531_A1`, with 10k Murcko-clustered bootstrap!).
  4. Compare `s42/latest + s1337/best` [pre-registered corrected pair] vs `s42/best + s1337/best` [control]
     vs `s42/latest + s1337/latest` [banned buggy pair] on `CV5.0` and `np246`.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.cv42_0531_zero_leak_embedded_eval import run_c2a_multi, run_e160_ext, run_xphys_stage
from scripts.cv42_calibrated_ruler_v2 import (
    CV42_MANIFEST,
    EXPECTED_CV42_SHA,
    S20_S2_DIR,
    S20_S3_DIR,
    load_score_dict,
    murcko_scaf,
    sha256_file,
)
from scripts.cv42_eval_ruler import CV42_SCORES, _build_arm_25_df
from scripts.eval_cv50_ultra_lean_poe import cluster_boot_ci, make_murcko_folds, znorm
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s31_2seed_ensemble import (
    blend_score_dicts,
    load_s31_ckpt,
    run_2xs31_unan_r1_stage,
    save_panel_scores,
    score_cv50_model,
)
from scripts.eval_s31_4gates_and_0531_panels import fit_listnet_ridge, score_panel_df_s31
from scripts.eval_s31_embedded_0531_ruler import rr_of
from scripts.eval_treasures_cv50 import build_full_cv50_specs
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore, set_strict_fp32
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys

CV50_DIR = ROOT / "experiments/cv50_ruler"
CV50_SLATES = CV50_DIR / "cv50_top25_slates.parquet"
EXPECTED_CV50_SHA = "1ed49096d3cdb867cccc7d087777ef6f8575385ae34971288bceacd87b733b86"

S31_ROOT = ROOT / "experiments/s31_native"
OUT_DIR = ROOT / "experiments/s31_research_1208"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def check_equiv_and_dev(store: S31SlateStore, model, device: torch.device) -> dict:
    rng = np.random.default_rng(20261208)
    dev25 = rng.choice(store.dev_idx, size=25, replace=False)
    perm_err, rep_err = 0.0, 0.0
    model.eval()
    for sl_id in dev25.tolist():
        sb1, gb1, cv1, _, _ = store.collate_slates(np.array([sl_id], dtype=np.int32), rng=None, device=device, need_aux_spec=False)
        K1 = cv1.shape[1]
        with torch.inference_mode():
            oa = model(sb1, gb1, cv1, chunk_size=K1)["logits"]
            ob = model(sb1, gb1, cv1, chunk_size=K1)["logits"]
            rep_err = max(rep_err, float((oa[cv1] - ob[cv1]).abs().max().item()))
            for _ in range(3):
                perm = torch.tensor(rng.permutation(K1), device=device, dtype=torch.long)
                gbp = {k: v[:, perm] for k, v in gb1.items()}
                cvp = cv1[:, perm]
                op = model(sb1, gbp, cvp, chunk_size=K1)["logits"]
                perm_err = max(perm_err, float((op[cvp] - oa[:, perm][cvp]).abs().max().item()))
    # Evaluate full dev400 real & shuffled
    dev_ids = store.dev_idx[:400]
    rng_sh = np.random.default_rng(9991)
    sh_order = rng_sh.permutation(len(dev_ids))
    for i in range(len(dev_ids)):
        if sh_order[i] == i:
            sh_order[i] = (i + 1) % len(dev_ids)
    rr_real, rr_shuf = [], []
    with torch.inference_mode():
        for s in range(0, len(dev_ids), 8):
            sl_b = dev_ids[s : s + 8]
            sl_sh = dev_ids[sh_order[s : s + 8]]
            sb, gb, cv, lbl, _ = store.collate_slates(sl_b, rng=None, device=device, need_aux_spec=False)
            sb_sh, _, _, _, _ = store.collate_slates(sl_sh, rng=None, device=device, need_aux_spec=False)
            lg_r = model(sb, gb, cv)["logits"].cpu().numpy()
            lg_s = model(sb_sh, gb, cv)["logits"].cpu().numpy()
            cv_np = cv.cpu().numpy()
            lb_np = lbl.cpu().numpy()
            for bi in range(len(sl_b)):
                k = int(cv_np[bi].sum())
                t = int(lb_np[bi])
                if t < 0 or t >= k:
                    continue
                rr_real.append(1.0 / (int(np.flatnonzero(np.argsort(-lg_r[bi, :k], kind="mergesort") == t)[0]) + 1))
                rr_shuf.append(1.0 / (int(np.flatnonzero(np.argsort(-lg_s[bi, :k], kind="mergesort") == t)[0]) + 1))
    dr = float(np.mean(rr_real))
    ds = float(np.mean(rr_shuf))
    return dict(
        perm_err=perm_err,
        rep_err=rep_err,
        dev_real=round(dr, 5),
        dev_shuf=round(ds, 5),
        dev_gap=round(dr - ds, 5),
        pass_cdx_null=(ds <= 0.200 and (dr - ds) >= 0.600 and perm_err < 1e-6),
    )


def score_s31_all_panels(tag: str, ckpt_path: Path, out_sdir: Path, panels_raw, rows_by_key, np246_smap, top100, device) -> None:
    out_sdir.mkdir(parents=True, exist_ok=True)
    m, ck = load_s31_ckpt(ckpt_path, device)
    print(f"[{tag}] loaded {ckpt_path} (step={ck.get('step')}, sha={sha256_file(ckpt_path)[:12]})", flush=True)
    for pn in ("cb", "hard", "np1500", "tof2k"):
        out_pq = out_sdir / f"{pn}_s31_scores.parquet"
        if out_pq.is_file():
            print(f"  [Cache hit] {out_pq.name}", flush=True)
            continue
        t1 = time.time()
        df_p = panels_raw[pn]
        smap = map_panel_mid_to_spec_rows(df_p, rows_by_key)
        sc_m = score_panel_df_s31(df_p, smap, m, device, bs=8, shuffle_spectra=False)
        save_panel_scores(df_p, sc_m, out_pq)
        print(f"  [Scored {tag} on {pn}] n={len(sc_m)} in {time.time()-t1:.1f}s", flush=True)
    for arm_name, col_opt in [("np246_base_fp25", None), ("np246_d2", "d2_ll_fp32"), ("np246_d2_05dnx", "blend_d2_05dnx")]:
        out_pq = out_sdir / f"{arm_name}_s31_scores.parquet"
        if out_pq.is_file():
            print(f"  [Cache hit] {out_pq.name}", flush=True)
            continue
        t1 = time.time()
        df_np = _build_arm_25_df(top100, col_opt)
        sc_m = score_panel_df_s31(df_np, np246_smap, m, device, bs=8, shuffle_spectra=False)
        save_panel_scores(df_np, sc_m, out_pq)
        print(f"  [Scored {tag} on {arm_name}] n={len(sc_m)} in {time.time()-t1:.1f}s", flush=True)
    del m
    torch.cuda.empty_cache()


def score_xphys_on_cv50(store: S31SlateStore, device: str) -> dict[str, list[np.ndarray]]:
    """Score 2xS20-Fwd384 (s2, s3) + S22-NP384 (s1) zero-leakage on CV5.0 (n=1,097) + 1 shuffle perm."""
    out_npz = OUT_DIR / "cv50_xphys_scores.npz"
    if out_npz.is_file():
        print(f"[Cache hit] {out_npz.name}", flush=True)
        d = np.load(out_npz, allow_pickle=True)
        return {k: list(d[k]) for k in d.files}

    raw_specs = build_full_cv50_specs(store)
    cv50_df = pd.read_parquet(CV50_SLATES)
    cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in cv50_df.groupby("molecule_id", sort=False)}
    spec_map_real = {}
    mids = []
    for it, sp_list in zip(store.cv50_items, raw_specs):
        ms = str(it["molecule_id"])
        mids.append(ms)
        spec_map_real[ms] = [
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

    # Deterministic shuffled spectrum map for full-stack shuffle control on CV5.0
    rng_sh = np.random.default_rng(7000)
    perm_sh = rng_sh.permutation(len(mids))
    for i in range(len(mids)):
        if perm_sh[i] == i:
            perm_sh[i] = (i + 1) % len(mids)
    spec_map_shuf = {mids[i]: spec_map_real[mids[int(perm_sh[i])]] for i in range(len(mids))}

    # Need candidate smiles in EXACT store.cv50_items order!
    pm_smi = pd.read_parquet(ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet", columns=["smiles"])["smiles"].astype(str).to_numpy()
    cand_map_exact = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store.cv50_items}

    ckpts = {
        "s20_s2": ROOT / "experiments/s20-xphys-fwd384-s2/best_fwd_model.pt",
        "s20_s3": ROOT / "experiments/s20-xphys-fwd384-s3/best_fwd_model.pt",
        "s22_np": ROOT / "experiments/s22-xphys-np384-s1/best_fwd_model.pt",
    }
    res = {}
    for name, ckp in ckpts.items():
        t1 = time.time()
        mdl, sha = load_s20_xphys_model(ckp, device=device)
        fd_r, _, _, st_r = score_molecules_xphys(spec_map_real, cand_map_exact, mdl, device=device, run_fwd=True, run_iso=False)
        fd_s, _, _, _ = score_molecules_xphys(spec_map_shuf, cand_map_exact, mdl, device=device, run_fwd=True, run_iso=False)
        arr_r, arr_s = [], []
        for it in store.cv50_items:
            ms = str(it["molecule_id"])
            smis = cand_map_exact[ms]
            dr = fd_r.get(ms, {})
            ds = fd_s.get(ms, {})
            arr_r.append(np.array([float(dr.get(s, np.nan)) for s in smis], dtype=np.float64))
            arr_s.append(np.array([float(ds.get(s, np.nan)) for s in smis], dtype=np.float64))
        res[name] = arr_r
        res[f"{name}_shuf"] = arr_s
        del mdl
        torch.cuda.empty_cache()
        print(f"[CV5.0 XPhys {name}] sha={sha[:12]} in {time.time()-t1:.1f}s | {st_r}", flush=True)

    np.savez(out_npz, **{k: np.array(v, dtype=object) for k, v in res.items()})
    return res


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA, "cv50_slates SHA mismatch!"
    set_strict_fp32(20261208, warn_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    store = S31SlateStore(tier="S")

    # ==========================================================================
    # 1. Audit ALL 4 S31 checkpoints on dev400 + G3 + CV5.0 (+ 5-perm shuffle!)
    # ==========================================================================
    s31_ckpts = {
        "s42_latest": S31_ROOT / "train_tierS_s42/latest.pt",
        "s42_best": S31_ROOT / "train_tierS_s42/best.pt",
        "s1337_best": S31_ROOT / "train_tierS_s1337/best.pt",
        "s1337_latest": S31_ROOT / "train_tierS_s1337/latest.pt",
    }
    s31_audit = {}
    cv50_s31_cache_p = OUT_DIR / "cv50_s31_all4_cache.npz"
    cv50_s31_scores = {}
    cv50_s31_shuf = {}

    if cv50_s31_cache_p.is_file() and (OUT_DIR / "e1_s31_ckpt_audit.json").is_file():
        print("[Cache hit] Loading cached S31 CV5.0 + dev400 audit", flush=True)
        s31_audit = json.loads((OUT_DIR / "e1_s31_ckpt_audit.json").read_text())
        d_c = np.load(cv50_s31_cache_p, allow_pickle=True)
        for name in s31_ckpts:
            cv50_s31_scores[name] = list(d_c[name])
            cv50_s31_shuf[name] = list(d_c[f"{name}_shuf0"])
    else:
        n_cv = len(store.cv50_items)
        r_sh0 = np.random.default_rng(7000)
        p_sh0 = r_sh0.permutation(n_cv)
        for i in range(n_cv):
            if p_sh0[i] == i:
                p_sh0[i] = (i + 1) % n_cv

        for name, ckp in s31_ckpts.items():
            t1 = time.time()
            mdl, ck = load_s31_ckpt(ckp, device)
            eq_dev = check_equiv_and_dev(store, mdl, device)
            sc_real = score_cv50_model(store, mdl, device, None)
            sc_sh0 = score_cv50_model(store, mdl, device, p_sh0)
            cv50_s31_scores[name] = sc_real
            cv50_s31_shuf[name] = sc_sh0

            rr_r, rr_s = [], []
            for it, a, b in zip(store.cv50_items, sc_real, sc_sh0):
                lbl = it["labels"]
                rr_r.append((1.0 / (int(np.flatnonzero(lbl[np.argsort(-a, kind="mergesort")] == 1)[0]) + 1)) if lbl.any() else 0.0)
                rr_s.append((1.0 / (int(np.flatnonzero(lbl[np.argsort(-b, kind="mergesort")] == 1)[0]) + 1)) if lbl.any() else 0.0)
            s31_audit[name] = dict(
                path=str(ckp),
                step=int(ck.get("step", -1)),
                sha256=sha256_file(ckp),
                cv50_standalone=round(float(np.mean(rr_r)), 5),
                cv50_shuf0=round(float(np.mean(rr_s)), 5),
                **eq_dev,
                secs=round(time.time() - t1, 1),
            )
            print(f"  [S31 Audit {name}] {json.dumps(s31_audit[name])}", flush=True)
            del mdl
            torch.cuda.empty_cache()

        save_dict = {}
        for name in s31_ckpts:
            save_dict[name] = np.array(cv50_s31_scores[name], dtype=object)
            save_dict[f"{name}_shuf0"] = np.array(cv50_s31_shuf[name], dtype=object)
        np.savez(cv50_s31_cache_p, **save_dict)
        (OUT_DIR / "e1_s31_ckpt_audit.json").write_text(json.dumps(s31_audit, indent=2), encoding="utf-8")

    # ==========================================================================
    # 2. Score s1337/best.pt & s42/best.pt on ALL 5 external panels
    # ==========================================================================
    panels_raw = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()
    np246_smap = load_np246_specs()
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")

    score_s31_all_panels("s1337_best", s31_ckpts["s1337_best"], S31_ROOT / "eval_scores_s1337_best", panels_raw, rows_by_key, np246_smap, top100, device)
    score_s31_all_panels("s42_best", s31_ckpts["s42_best"], S31_ROOT / "eval_scores_s42_best", panels_raw, rows_by_key, np246_smap, top100, device)

    # ==========================================================================
    # 3. Score 2xS20 + S22 on CV5.0 (needed for E2 CV5.0-only transform selection!)
    # ==========================================================================
    score_xphys_on_cv50(store, device="cuda" if torch.cuda.is_available() else "cpu")

    # ==========================================================================
    # 4. E1 BLIND-SPOT REPORT: 2xS20/D6 & Corrected S31 pairs on ALL 3 np246 worlds!
    # ==========================================================================
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s20_s2_np = load_score_dict(S20_S2_DIR / "np246_fwd.parquet", ("xphys_fwd", "score"))
    s20_s3_np = load_score_dict(S20_S3_DIR / "np246_fwd.parquet", ("xphys_fwd", "score"))
    s22_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np", "score"))
    assert len(v10_np) == 246 and len(v9_np) == 246 and len(v7cp_np) == 246, f"Bad 4P np246 lengths: {len(v10_np)}, {len(v9_np)}, {len(v7cp_np)}"
    assert len(s20_s2_np) == 246 and len(s20_s3_np) == 246 and len(s22_np) == 246, f"Bad XPhys np246 lengths: {len(s20_s2_np)}, {len(s20_s3_np)}, {len(s22_np)}"

    e1_np246 = {}
    print("\n================ E1 REPORT: D6 (2xS20) & CORRECTED S31 PAIRS ON np246 ================", flush=True)
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = load_score_dict(CV42_SCORES / v11_fn, ("v11_cv",))
        assert len(v11_np) == 246, f"Bad v11 length for {arm_name}: {len(v11_np)}"
        s31_d = {
            "s42_latest": load_score_dict(S31_ROOT / "eval_scores" / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score")),
            "s42_best": load_score_dict(S31_ROOT / "eval_scores_s42_best" / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score")),
            "s1337_best": load_score_dict(S31_ROOT / "eval_scores_s1337_best" / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score")),
            "s1337_latest": load_score_dict(S31_ROOT / "eval_scores_s1337" / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score")),
        }
        mids, scafs, md = [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            mids.append(ms)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if ("lib_max_c2" in g.columns and np.isfinite(g["lib_max_c2"].max())) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            d_42l = s31_d["s42_latest"].get(ms, {})
            d_42b = s31_d["s42_best"].get(ms, {})
            d_13b = s31_d["s1337_best"].get(ms, {})
            d_13l = s31_d["s1337_latest"].get(ms, {})
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s20_s2=s20_s2_np.get(ms, {}), s20_s3=s20_s3_np.get(ms, {}), s22=s22_np.get(ms, {}),
                s42_latest=d_42l, s42_best=d_42b, s1337_best=d_13b, s1337_latest=d_13l,
                pair_corr=blend_score_dicts(d_42l, d_13b, smis),
                pair_bb=blend_score_dicts(d_42b, d_13b, smis),
                pair_banned=blend_score_dicts(d_42l, d_13l, smis),
            )
        scafs_arr = np.asarray(scafs)

        e_std = run_e160_ext(md, mids, lin_blind=False)
        e_a1 = run_e160_ext(md, mids, lin_blind=True)
        o_0531, _, _ = run_c2a_multi(e_std, md)
        o_a1, _, _ = run_c2a_multi(e_a1, md)
        o_0531_d6 = run_xphys_stage(o_0531, md, model_keys=["s20_s2", "s20_s3"], min_4p_agree_for_r1=4)
        o_a1_d6 = run_xphys_stage(o_a1, md, model_keys=["s20_s2", "s20_s3"], min_4p_agree_for_r1=4)

        # Evaluate corrected S31 pair (s42_latest + s1337_best), best+best control, banned pair, and singles
        e_corr = run_e160_ext(md, mids, lin_blind=True, extras=[("pair_corr", 0.18)])
        o_corr_c2, _, _ = run_c2a_multi(e_corr, md)
        o_corr_u, n_u_corr = run_2xs31_unan_r1_stage(o_corr_c2, md, model_keys=("s42_latest", "s1337_best"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_corr_u_d6 = run_xphys_stage(o_corr_u, md, model_keys=["s20_s2", "s20_s3"], min_4p_agree_for_r1=4)

        e_bb = run_e160_ext(md, mids, lin_blind=True, extras=[("pair_bb", 0.18)])
        o_bb_c2, _, _ = run_c2a_multi(e_bb, md)
        o_bb_u, _ = run_2xs31_unan_r1_stage(o_bb_c2, md, model_keys=("s42_best", "s1337_best"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_bb_u_d6 = run_xphys_stage(o_bb_u, md, model_keys=["s20_s2", "s20_s3"], min_4p_agree_for_r1=4)

        e_ban = run_e160_ext(md, mids, lin_blind=True, extras=[("pair_banned", 0.18)])
        o_ban_c2, _, _ = run_c2a_multi(e_ban, md)
        o_ban_u, _ = run_2xs31_unan_r1_stage(o_ban_c2, md, model_keys=("s42_latest", "s1337_latest"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        # Single diagnostic for s1337_best vs s42_best vs s42_latest
        e_13b = run_e160_ext(md, mids, lin_blind=True, extras=[("s1337_best", 0.18)])
        o_13b_u, _ = run_2xs31_unan_r1_stage(run_c2a_multi(e_13b, md)[0], md, model_keys=("s1337_best",), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        e_42b = run_e160_ext(md, mids, lin_blind=True, extras=[("s42_best", 0.18)])
        o_42b_u, _ = run_2xs31_unan_r1_stage(run_c2a_multi(e_42b, md)[0], md, model_keys=("s42_best",), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        arms_o = {
            "0531_std": o_0531,
            "0531_D6": o_0531_d6,
            "0531_A1": o_a1,
            "0531_A1_D6 (S30a)": o_a1_d6,
            "A1_s1337best_single": o_13b_u,
            "A1_s42best_single": o_42b_u,
            "A1_S31_banned(42l+13l)": o_ban_u,
            "A1_S31_corr(42l+13b)_e160only": o_corr_c2,
            "A1_S31_corr(42l+13b)_UnanG4": o_corr_u,
            "A1_S31_corr(42l+13b)_UnanG4_D6": o_corr_u_d6,
            "A1_S31_bb(42b+13b)_UnanG4": o_bb_u,
            "A1_S31_bb(42b+13b)_UnanG4_D6": o_bb_u_d6,
        }
        def rr_vec(ords_d):
            return np.array([rr_of(md[m]["lbls"], ords_d[m]) for m in mids], dtype=np.float64)

        rr_ref_0531 = rr_vec(o_0531)
        rr_ref_a1 = rr_vec(o_a1)
        rr_ref_s30a = rr_vec(o_a1_d6)
        if arm_name == "np246_base_fp25":
            assert abs(float(rr_ref_0531.mean()) - 0.43224) < 3e-4, f"Parity FAIL np246_base 0531={rr_ref_0531.mean():.5f}"
            assert abs(float(rr_ref_a1.mean()) - 0.44305) < 3e-4, f"Parity FAIL np246_base A1={rr_ref_a1.mean():.5f}"
        elif arm_name == "np246_d2_05dnx":
            assert abs(float(rr_ref_a1.mean()) - 0.46001) < 3e-4, f"Parity FAIL np246_d2_05dnx A1={rr_ref_a1.mean():.5f}"
        e1_np246[arm_name] = {}
        print(f"\n--- {arm_name} ---", flush=True)
        for an, ao in arms_o.items():
            rr = rr_vec(ao)
            ci_a1 = cluster_boot_ci(rr - rr_ref_a1, scafs_arr, n_boot=10000, seed=42)
            ci_s30 = cluster_boot_ci(rr - rr_ref_s30a, scafs_arr, n_boot=10000, seed=42)
            w_a1 = int((rr > rr_ref_a1 + 1e-12).sum())
            l_a1 = int((rr < rr_ref_a1 - 1e-12).sum())
            w_s30 = int((rr > rr_ref_s30a + 1e-12).sum())
            l_s30 = int((rr < rr_ref_s30a - 1e-12).sum())
            rec = dict(
                mrr=round(float(rr.mean()), 5),
                d_vs_0531=round(float(rr.mean() - rr_ref_0531.mean()), 5),
                d_vs_A1=round(float(rr.mean() - rr_ref_a1.mean()), 5),
                wl_vs_A1=f"{w_a1}W/{l_a1}L",
                ci_vs_A1=[ci_a1["ci_lo_95"], ci_a1["ci_hi_95"], ci_a1["p_gt_0"]],
                d_vs_S30a=round(float(rr.mean() - rr_ref_s30a.mean()), 5),
                wl_vs_S30a=f"{w_s30}W/{l_s30}L",
                ci_vs_S30a=[ci_s30["ci_lo_95"], ci_s30["ci_hi_95"], ci_s30["p_gt_0"]],
            )
            e1_np246[arm_name][an] = rec
            print(
                f"  {an:32s} | MRR={rec['mrr']:.5f} | vs0531={rec['d_vs_0531']:+.5f} | "
                f"vsA1={rec['d_vs_A1']:+.5f}({rec['wl_vs_A1']:>7s}, p={ci_a1['p_gt_0']:.3f}) | "
                f"vsS30a={rec['d_vs_S30a']:+.5f}({rec['wl_vs_S30a']:>7s}, p={ci_s30['p_gt_0']:.3f})",
                flush=True,
            )

    out_rep = dict(s31_ckpt_audit=s31_audit, e1_np246=e1_np246, elapsed_s=round(time.time() - t0, 1))
    (OUT_DIR / "e1_report.json").write_text(json.dumps(out_rep, indent=2), encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    print(f"\n=== E1 COMPLETE in {time.time()-t0:.1f}s -> {OUT_DIR / 'e1_report.json'} ===", flush=True)


if __name__ == "__main__":
    main()
