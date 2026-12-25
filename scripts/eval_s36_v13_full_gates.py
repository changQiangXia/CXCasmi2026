#!/usr/bin/env python3
"""Dual-Ruler Zero-Leakage Gate Evaluator for S36-V13-BiCross-XL (cdx(max) Gates G1..G6).

Evaluates ANY S36-V13-BiCross-XL checkpoint strictly on TRUE 0%-leakage slices:
  1) np246 STRICT_0LEAK_202 (n=202, 159 R@25 hits):
     - G1 solo (all & same-formula-only) vs V11_CV, V9_CV, V10_CV, V12_XL
     - G2 orthogonality (Spearman corr vs V12_XL, V10, V9, V7CP, V11)
     - G3 equal-weight z-fusion ensemble lift: (V9+V10+V12+V13) - (V9+V10+V12)
     - G4 end-to-end (e160 + V12 + V13 with single fixed scalar weight w=0.20, + c2a 6/6 cap=15)
       on BOTH weak FPNet R1 AND STRONG V66AG-Sim R1!
     - G5 shuffle-null (exact spectrum<->mol permutation control!)
     - Polarity slices (pos/neg/both), MW>=450, Murcko cluster bootstrap 95% CI!
  2) CV5.0 (n=1,097 Murcko-scaffold-disjoint, 5 folds):
     - Solo V13 vs S20_s2/s3, S22_s1, V12_XL + Spearman correlations
     - Ensemble lift (2xS20+S22+V12+V13) - (2xS20+S22+V12)
     - G4 end-to-end KEEP1 R2..25 across all 5 Murcko folds (k/5 positive, CI95, p_gt0)
     - G5 shuffle-null control on CV5.0!
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.run_s32_cdx_prelock_audit as pa
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
from scripts.eval_s35_e1_factorial_0leak import cluster_boot, mrr_of_order, same_formula_keep1_rerank
from scripts.eval_s35_v12_3rulers import parse_raw_specs
from scripts.train_s31_native_slate import S31SlateStore
from scripts.train_s36_v13_bicross import select_diverse_m_spectra
from src.s20_xphys_physics import smiles_to_graph_and_cleavage
from src.s36_v13_bicross_model import S36V13BiCrossXL

JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def _z(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    if m.sum() < 2 or a[m].std() < 1e-8:
        return np.zeros_like(a)
    out = np.zeros_like(a)
    out[m] = (a[m] - a[m].mean()) / a[m].std()
    return out


def _rr(scores: np.ndarray, lbls: np.ndarray) -> tuple[float, int]:
    pos = np.flatnonzero(lbls == 1)
    if len(pos) == 0:
        return 0.0, 999
    ti = int(pos[0])
    sv = float(scores[ti]) if np.isfinite(scores[ti]) else -1e9
    valid = np.isfinite(scores)
    rk = 1 + int(np.sum(valid & (scores > sv)))
    return (1.0 / rk if rk <= 25 else 0.0), rk


def _collate_recs_v13(recs: list[dict], device: torch.device) -> dict:
    B = len(recs)
    max_a = max(max(r["n_atoms"] for r in recs), 1)
    max_e = max(max(len(r["edge_src"]) for r in recs), 1)
    ac = np.zeros((B, max_a, 8), dtype=np.int64)
    an = np.zeros((B, max_a, 2), dtype=np.float32)
    av = np.zeros((B, max_a), dtype=bool)
    es = np.zeros((B, max_e), dtype=np.int64)
    ed = np.zeros((B, max_e), dtype=np.int64)
    ec = np.zeros((B, max_e, 3), dtype=np.int64)
    ecost = np.zeros((B, max_e), dtype=np.float32)
    ev = np.zeros((B, max_e), dtype=bool)
    for i, r in enumerate(recs):
        na = r["n_atoms"]
        if na > 0:
            ac[i, :na] = r["atom_cat"]
            an[i, :na] = r["atom_num"]
            av[i, :na] = True
        ne = len(r["edge_src"])
        if ne > 0:
            es[i, :ne] = r["edge_src"]
            ed[i, :ne] = r["edge_dst"]
            ec[i, :ne] = r["edge_cat"]
            ecost[i, :ne] = r["edge_cost"]
            ev[i, :ne] = True
    return {
        "atom_cat": torch.from_numpy(ac).to(device),
        "atom_num": torch.from_numpy(an).to(device),
        "a_valid": torch.from_numpy(av).to(device),
        "edge_src": torch.from_numpy(es).to(device),
        "edge_dst": torch.from_numpy(ed).to(device),
        "edge_cat": torch.from_numpy(ec).to(device),
        "edge_cost": torch.from_numpy(ecost).to(device),
        "edge_valid": torch.from_numpy(ev).to(device),
    }


def _pack_specs_v13(specs: list[tuple], max_specs: int, max_peaks: int, device: torch.device) -> dict:
    sids = np.arange(len(specs))
    pols_s = np.array([sp[5] for sp in specs], dtype=np.float32)
    ces_s = np.array([sp[6] for sp in specs], dtype=np.float32)
    tims_s = np.array([sp[10] for sp in specs], dtype=np.float32)
    picked = select_diverse_m_spectra(sids, pols_s, ces_s, tims_s, max_specs=max_specs, rng=None)

    pmz = np.zeros((1, max_specs, max_peaks), dtype=np.float32)
    pit = np.zeros((1, max_specs, max_peaks), dtype=np.float32)
    pv = np.zeros((1, max_specs, max_peaks), dtype=bool)
    prec = np.full((1, max_specs), 200.0, dtype=np.float32)
    aid = np.zeros((1, max_specs), dtype=np.int64)
    cem = np.full((1, max_specs), 30.0, dtype=np.float32)
    cek = np.zeros((1, max_specs), dtype=np.float32)
    pol = np.ones((1, max_specs), dtype=np.float32)
    ist = np.ones((1, max_specs), dtype=np.float32)
    sv = np.zeros((1, max_specs), dtype=bool)

    for si, idx in enumerate(picked):
        mz, it, pr, a_i, _, p_i, c_m, c_k, _, _, is_t = specs[idx]
        ok = (mz >= 40.0) & (mz < pr - 1.5) & (it > 0.0)
        mz, it = mz[ok], it[ok]
        if len(mz) == 0:
            continue
        if len(mz) > max_peaks:
            w = np.sqrt(it) * np.power(mz / 100.0, 0.375)
            top = np.argpartition(-w, max_peaks)[:max_peaks]
            mz, it = mz[top], it[top]
        k = len(mz)
        pmz[0, si, :k] = mz
        pit[0, si, :k] = it
        pv[0, si, :k] = True
        prec[0, si] = pr
        aid[0, si] = a_i
        cem[0, si] = c_m
        cek[0, si] = c_k
        pol[0, si] = float(p_i)
        ist[0, si] = float(is_t)
        sv[0, si] = True

    return {
        "peak_mz": torch.from_numpy(pmz).to(device),
        "peak_it": torch.from_numpy(pit).to(device),
        "peak_valid": torch.from_numpy(pv).to(device),
        "prec_mz": torch.from_numpy(prec).to(device),
        "aid": torch.from_numpy(aid).to(device),
        "ce_mean": torch.from_numpy(cem).to(device),
        "ce_known": torch.from_numpy(cek).to(device),
        "pol": torch.from_numpy(pol).to(device),
        "is_tims": torch.from_numpy(ist).to(device),
        "spec_valid": torch.from_numpy(sv).to(device),
    }


@torch.inference_mode()
def score_items_v13(
    model: S36V13BiCrossXL,
    items: list[dict],
    rec_cache: dict,
    device: torch.device,
    *,
    shuffle_specs: bool = False,
    seed: int = 20261210,
) -> dict[str, np.ndarray]:
    model.eval()
    M = int(model.cfg["max_specs"])
    P = int(model.cfg["peaks_per_spec"])
    perm = np.arange(len(items))
    if shuffle_specs:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(items))
        for i in range(len(items)):
            if perm[i] == i:
                perm[i] = (i + 1) % len(items)

    out = {}
    for idx, it in enumerate(items):
        ms = it["mid"]
        smis = it["smis"]
        specs = items[int(perm[idx])]["specs"]
        recs = [rec_cache.get(s) for s in smis]
        v_ix = [i for i, r in enumerate(recs) if r is not None]
        sc = np.full(len(smis), np.nan, dtype=np.float64)
        if v_ix and specs:
            sub = [recs[i] for i in v_ix]
            K = len(sub)
            gb = _collate_recs_v13(sub, device)
            sb = _pack_specs_v13(specs, M, P, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                H, gm, ap, ep = model.encode_graphs(
                    gb["atom_cat"], gb["atom_num"], gb["a_valid"],
                    gb["edge_src"], gb["edge_dst"], gb["edge_cat"], gb["edge_cost"], gb["edge_valid"],
                )
                Pt, pv, pitw, gs, nlo = model.encode_spectra(
                    sb["peak_mz"], sb["peak_it"], sb["peak_valid"], sb["prec_mz"],
                    sb["aid"], sb["ce_mean"], sb["ce_known"], sb["pol"], sb["is_tims"], sb["spec_valid"],
                )
                logits, _, _ = model.score_from_encoded(
                    H, gb["a_valid"], gm, ap, ep,
                    Pt.expand(K, -1, -1), pv.expand(K, -1), pitw.expand(K, -1), gs.expand(K, -1), nlo.expand(K, -1),
                )
            vals = logits.float().cpu().numpy()
            for ci, oi in enumerate(v_ix):
                if math.isfinite(float(vals[ci])):
                    sc[oi] = float(vals[ci])
        out[ms] = sc
    return out


def eval_np246_gates(model: S36V13BiCrossXL, device: torch.device, np_specs_map: dict, out_dir: Path, tag: str) -> dict:
    print("\n" + "=" * 88)
    print(f"RULER 1: np246 STRICT_0LEAK_202 (n=202, 159 hits) — GATES G1..G5 [{tag}]")
    print("=" * 88)
    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df25 = pa._build_arm_25_df(top100, None)

    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
    v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}

    items, uniq_smis = [], set()
    for mid, g in df25.groupby("molecule_id", sort=False):
        ms = str(mid)
        if ms[:14] not in jn_excl:
            continue
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64)
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        specs = parse_raw_specs(np_specs_map.get(ms, []))
        uniq_smis.update(smis)
        items.append(dict(
            mid=ms, smis=smis, fms=fms, lbls=lbls, lib_max=lm, specs=specs,
            scaf=pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}",
            pol=str(g["polarity"].iloc[0]), mw=float(g["exact_mass"].median()),
            v10=np.array([float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            v9=np.array([float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            v7cp=np.array([float(v7cp_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            v11=np.array([float(v11_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            v12=np.array([float(v12_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            fpnet=g["fpnet_score"].to_numpy(np.float64),
            d2=g["d2_ll_fp32"].to_numpy(np.float64),
            dnx=g["dnx_2seed_fp32"].to_numpy(np.float64),
            log_sub=g["log_substances"].fillna(0.0).to_numpy(np.float64),
            np_flags=g["np_flags"].fillna(0.0).to_numpy(np.float64),
        ))

    rec_cache = {}
    u_list = sorted(uniq_smis)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, rec in zip(u_list, ex.map(smiles_to_graph_and_cleavage, u_list, chunksize=64)):
            if rec is not None:
                rec_cache[s] = rec

    t0 = time.time()
    v13_real = score_items_v13(model, items, rec_cache, device, shuffle_specs=False)
    v13_shuf = score_items_v13(model, items, rec_cache, device, shuffle_specs=True, seed=777)
    print(f"[np246] Scored real + shuffle-null in {time.time()-t0:.1f}s", flush=True)

    # Save raw scores
    rows = [{"molecule_id": it["mid"], "smiles": s, "v13_bicross": float(v13_real[it["mid"]][i]), "v13_shuf": float(v13_shuf[it["mid"]][i])}
            for it in items for i, s in enumerate(it["smis"]) if np.isfinite(v13_real[it["mid"]][i])]
    pd.DataFrame(rows).to_parquet(out_dir / f"np246_{tag}_scores.parquet", index=False)

    # G1, G2, G3, G5 on identical Top-25 slates (and same-formula-only slates!)
    corrs = {k: [] for k in ("v12", "v10", "v9", "v7cp", "v11")}
    m_solo = {k: [] for k in ("V13", "V13_SHUF", "V11", "V7CP", "V9", "V10", "V12", "ENS3", "ENS4", "ENS4_SHUF", "ENS5_n4V12", "ENS6_n4V12V13")}
    m_sf = {k: [] for k in ("V13", "V13_SHUF", "V11", "V12", "ENS3", "ENS4", "ENS4_SHUF")}
    t1_v13, t1_v11, t1_ens3, t1_ens4 = [], [], [], []
    hit_scafs = []
    for it in items:
        ms = it["mid"]
        s13, s13_sh = v13_real[ms], v13_shuf[ms]
        for k in corrs:
            ok = np.isfinite(s13) & np.isfinite(it[k])
            if ok.sum() >= 5:
                r = spearmanr(s13[ok], it[k][ok]).statistic
                if np.isfinite(r):
                    corrs[k].append(float(r))
        if it["lbls"].sum() == 0:
            continue
        hit_scafs.append(it["scaf"])
        e3 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"])) / 3.0
        e4 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"]) + _z(s13)) / 4.0
        e4_sh = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"]) + _z(s13_sh)) / 4.0
        e5 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v7cp"]) + _z(it["v11"]) + _z(it["v12"])) / 5.0
        e6 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v7cp"]) + _z(it["v11"]) + _z(it["v12"]) + _z(s13)) / 6.0
        vecs = dict(V13=s13, V13_SHUF=s13_sh, V11=it["v11"], V7CP=it["v7cp"], V9=it["v9"], V10=it["v10"], V12=it["v12"],
                    ENS3=e3, ENS4=e4, ENS4_SHUF=e4_sh, ENS5_n4V12=e5, ENS6_n4V12V13=e6)
        for k, v in vecs.items():
            rr, rk = _rr(v, it["lbls"])
            m_solo[k].append(rr)
            if k == "V13": t1_v13.append(1.0 if rk == 1 else 0.0)
            if k == "V11": t1_v11.append(1.0 if rk == 1 else 0.0)
            if k == "ENS3": t1_ens3.append(1.0 if rk == 1 else 0.0)
            if k == "ENS4": t1_ens4.append(1.0 if rk == 1 else 0.0)
        # Same-formula-only slice (mask out candidates whose formula != truth formula)
        ti = int(np.flatnonzero(it["lbls"] == 1)[0])
        tfm = it["fms"][ti]
        sf_mask = np.array([f == tfm for f in it["fms"]], dtype=bool)
        if sf_mask.sum() >= 2:
            for k in m_sf:
                rr, _ = _rr(vecs[k][sf_mask], it["lbls"][sf_mask])
                m_sf[k].append(rr)

    g3_diff = np.array(m_solo["ENS4"]) - np.array(m_solo["ENS3"])
    g3_boot = cluster_boot(g3_diff, hit_scafs)
    g3_sh_diff = np.array(m_solo["ENS4_SHUF"]) - np.array(m_solo["ENS3"])

    print("\n--- [G1/G2/G3/G5: Solo, Same-Formula, Orthogonality, Equal-Weight Ensemble] ---")
    for k in ("V13", "V13_SHUF", "V11", "V7CP", "V9", "V10", "V12", "ENS3", "ENS4", "ENS4_SHUF", "ENS5_n4V12", "ENS6_n4V12V13"):
        sf_s = f" | SF_MRR={np.mean(m_sf[k]):.5f} (n={len(m_sf[k])})" if k in m_sf else ""
        print(f"  {k:15s} | MRR={np.mean(m_solo[k]):.5f}{sf_s}")
    corr_mean = {k: round(float(np.mean(v)), 4) for k, v in corrs.items()}
    print(f"  [G2 Spearman corr] {corr_mean}")
    print(f"  [G3 ENS4 - ENS3]   delta={g3_boot['delta']:+.5f} CI={g3_boot['ci95']} p={g3_boot['p_gt_0']:.4f} | SHUF_G3={g3_sh_diff.mean():+.5f}")

    # G4 End-to-End on BOTH Weak FPNet R1 AND Strong V66AG-Sim R1!
    mids = [it["mid"] for it in items]
    scafs = [it["scaf"] for it in items]
    pols = np.array([it["pol"] for it in items])
    mws = np.array([it["mw"] for it in items])

    np_md = {}
    strong_md = {}
    for it in items:
        ms = it["mid"]
        smis = it["smis"]
        v13_d = {s: float(v) for s, v in zip(smis, v13_real[ms]) if np.isfinite(v)}
        v13_sh_d = {s: float(v) for s, v in zip(smis, v13_shuf[ms]) if np.isfinite(v)}
        base_rec = dict(
            smis=smis, fms=it["fms"], lbls=it["lbls"].tolist(), lib_max=it["lib_max"],
            ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            v12=v12_np.get(ms, {}), v13=v13_d, v13_shuf=v13_sh_d,
        )
        np_md[ms] = base_rec
        up = _z(it["fpnet"]) + _z(it["d2"]) + _z(it["dnx"]) + 0.25 * _z(it["log_sub"]) + 0.20 * _z(it["np_flags"])
        ou = np.argsort(-up, kind="mergesort").tolist()
        strong_md[ms] = dict(
            smis=[smis[i] for i in ou], fms=[it["fms"][i] for i in ou], lbls=[int(it["lbls"][i]) for i in ou],
            lib_max=it["lib_max"], ice={}, gl={}, has_ice=False, has_gl=False,
            n4=base_rec["n4"], v12=base_rec["v12"], v13=v13_d, v13_shuf=v13_sh_d,
        )

    e2e_out = {}
    for bname, md_use in [("WEAK_FPNet_R1", np_md), ("STRONG_V66AG_Sim_R1", strong_md)]:
        print(f"\n--- [G4 End-to-End on {bname} (n=202)] ---")
        e_s35 = pa.run_e160_ext(md_use, mids, extras=[("v12", 0.50)])
        c_s35, _, _ = pa.run_c2a_multi(e_s35, md_use, cap_frac=15.0 / 400.0, extra_keys=["v12"])
        m_e35 = np.array([mrr_of_order(e_s35[m], md_use[m]["lbls"]) for m in mids])
        m_c35 = np.array([mrr_of_order(c_s35[m], md_use[m]["lbls"]) for m in mids])
        print(f"  S35 BASE: e160={m_e35.mean():.5f} | +c2a(5/5)={m_c35.mean():.5f}")

        sub = {"s35_e160": round(float(m_e35.mean()), 5), "s35_c2a": round(float(m_c35.mean()), 5), "arms": {}}
        for aname, ex_list, c2_ex in [
            ("V13_w0.15_c2a5", [("v12", 0.425), ("v13", 0.15)], ["v12"]),
            ("V13_w0.20_c2a5 (PRE-REG)", [("v12", 0.40), ("v13", 0.20)], ["v12"]),
            ("V13_w0.20_c2a6", [("v12", 0.40), ("v13", 0.20)], ["v12", "v13"]),
            ("V13_w0.25_c2a6", [("v12", 0.375), ("v13", 0.25)], ["v12", "v13"]),
            ("V13_SHUF_w0.20_c2a6", [("v12", 0.40), ("v13_shuf", 0.20)], ["v12", "v13_shuf"]),
        ]:
            eo = pa.run_e160_ext(md_use, mids, extras=ex_list)
            co, _, _ = pa.run_c2a_multi(eo, md_use, cap_frac=15.0 / 400.0, extra_keys=c2_ex)
            me = np.array([mrr_of_order(eo[m], md_use[m]["lbls"]) for m in mids])
            mc = np.array([mrr_of_order(co[m], md_use[m]["lbls"]) for m in mids])
            de = cluster_boot(me - m_e35, scafs)
            dc = cluster_boot(mc - m_c35, scafs)
            sub["arms"][aname] = dict(
                e160_mrr=round(float(me.mean()), 5), e160_d=de,
                c2a_mrr=round(float(mc.mean()), 5), c2a_d=dc,
                by_pol={p: round(float((mc - m_c35)[pols == p].mean()), 5) for p in sorted(set(pols))},
                mw450=round(float((mc - m_c35)[mws >= 450].mean()), 5),
            )
            print(
                f"  {aname:24s} | e160={me.mean():.5f} (d={de['delta']:+.5f} p={de['p_gt_0']:.3f})"
                f" | +c2a={mc.mean():.5f} (d={dc['delta']:+.5f} CI={dc['ci95']} p={dc['p_gt_0']:.3f})"
            )
        e2e_out[bname] = sub

    return {
        "n_hit": len(m_solo["V13"]),
        "solo_mrr": {k: round(float(np.mean(v)), 5) for k, v in m_solo.items()},
        "same_fm_mrr": {k: round(float(np.mean(v)), 5) for k, v in m_sf.items()},
        "t1": {"V13": round(float(np.mean(t1_v13)), 4), "V11": round(float(np.mean(t1_v11)), 4),
               "ENS3": round(float(np.mean(t1_ens3)), 4), "ENS4": round(float(np.mean(t1_ens4)), 4)},
        "G2_corrs": corr_mean,
        "G3_ens4_vs_ens3": g3_boot,
        "G5_shuf_G3": round(float(g3_sh_diff.mean()), 5),
        "G4_e2e": e2e_out,
    }


def eval_cv50_gates(model: S36V13BiCrossXL, device: torch.device, cv_specs_map: dict, out_dir: Path, tag: str) -> dict:
    print("\n" + "=" * 88)
    print(f"RULER 2: CV5.0 (n=1,097 Murcko-scaffold-disjoint, 5 folds) — GATES G1..G5 [{tag}]")
    print("=" * 88)
    st = S31SlateStore(tier="S")
    sl = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet")
    sl["molecule_id"] = sl["molecule_id"].astype(str)
    sl_by_mid = {str(m): g.sort_values("fpnet_rank", kind="mergesort") for m, g in sl.groupby("molecule_id", sort=False)}
    xp = np.load(ROOT / "experiments/s31_research_1208/cv50_xphys_scores.npz", allow_pickle=True)
    v12_cv = np.load(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/cv50_final36k_scores.npz", allow_pickle=True)["v12_c75"]
    cv50_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    cv50_mols["molecule_id"] = cv50_mols["molecule_id"].astype(str)
    scaf_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["murcko_scaf"].fillna("").astype(str)))
    pol_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["polarity"].astype(str)))
    fold_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["fold"].astype(str)))
    mw_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["q_nm"].astype(float)))

    items, uniq_smis = [], set()
    for i, it in enumerate(st.cv50_items):
        mid = str(it["molecule_id"])
        g = sl_by_mid[mid]
        smis = g["smiles"].astype(str).tolist()
        uniq_smis.update(smis)
        items.append(dict(
            mid=mid, smis=smis, fms=g["formula"].astype(str).tolist(), lbls=g["label"].to_numpy(np.int64),
            specs=parse_raw_specs(cv_specs_map.get(mid, [])),
            base_fp=g["fpnet_f0_ll"].to_numpy(np.float64),
            s20_2=np.asarray(xp["s20_s2"][i], dtype=np.float64),
            s20_3=np.asarray(xp["s20_s3"][i], dtype=np.float64),
            s22_1=np.asarray(xp["s22_np"][i], dtype=np.float64),
            v12=np.asarray(v12_cv[i], dtype=np.float64),
            scaf=scaf_map.get(mid, f"NO:{mid}"), pol=pol_map.get(mid, "unk"),
            fold=fold_map.get(mid, "unk"), mw=mw_map.get(mid, 0.0),
        ))

    rec_cache = {}
    u_list = sorted(uniq_smis)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, rec in zip(u_list, ex.map(smiles_to_graph_and_cleavage, u_list, chunksize=128)):
            if rec is not None:
                rec_cache[s] = rec

    t0 = time.time()
    v13_real = score_items_v13(model, items, rec_cache, device, shuffle_specs=False)
    v13_shuf = score_items_v13(model, items, rec_cache, device, shuffle_specs=True, seed=777)
    print(f"[CV5.0] Scored {len(items)} mols (real + shuf) in {time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(
        out_dir / f"cv50_{tag}_scores.npz",
        v13=np.array([v13_real[it["mid"]].astype(np.float32) for it in items], dtype=object),
        v13_shuf=np.array([v13_shuf[it["mid"]].astype(np.float32) for it in items], dtype=object),
    )

    corrs = {k: [] for k in ("s20_2", "s20_3", "s22_1", "v12")}
    solo = {k: [] for k in ("V13", "V13_SHUF", "S20_s2", "S22_s1", "V12", "ENS_BASE4", "ENS_PLUS_V13", "ENS_PLUS_SHUF")}
    for it in items:
        s13, s13_sh = v13_real[it["mid"]], v13_shuf[it["mid"]]
        for k in corrs:
            ok = np.isfinite(s13) & np.isfinite(it[k])
            if ok.sum() >= 5:
                r = spearmanr(s13[ok], it[k][ok]).statistic
                if np.isfinite(r):
                    corrs[k].append(float(r))
        b4 = 0.25 * _z(it["s20_2"]) + 0.25 * _z(it["s20_3"]) + 0.20 * _z(it["s22_1"]) + 0.30 * _z(it["v12"])
        p5 = 0.20 * _z(it["s20_2"]) + 0.20 * _z(it["s20_3"]) + 0.16 * _z(it["s22_1"]) + 0.24 * _z(it["v12"]) + 0.20 * _z(s13)
        ps = 0.20 * _z(it["s20_2"]) + 0.20 * _z(it["s20_3"]) + 0.16 * _z(it["s22_1"]) + 0.24 * _z(it["v12"]) + 0.20 * _z(s13_sh)
        for k, v in (("V13", s13), ("V13_SHUF", s13_sh), ("S20_s2", it["s20_2"]), ("S22_s1", it["s22_1"]),
                     ("V12", it["v12"]), ("ENS_BASE4", b4), ("ENS_PLUS_V13", p5), ("ENS_PLUS_SHUF", ps)):
            solo[k].append(_rr(v, it["lbls"])[0])
    corr_m = {k: round(float(np.mean(v)), 4) for k, v in corrs.items()}
    print("\n--- [CV5.0 Solo & Ensemble MRR (n=1,097)] ---")
    for k, v in solo.items():
        print(f"  {k:15s} | MRR={np.mean(v):.5f}")
    print(f"  [CV5.0 Spearman corr] {corr_m}")

    # End-to-End KEEP1 R2..25 vs S35 base (fp + 2xS20 + S22 + V12)
    scafs = [it["scaf"] for it in items]
    folds = np.array([it["fold"] for it in items])
    pols = np.array([it["pol"] for it in items])
    mws = np.array([it["mw"] for it in items])
    base_mrr = np.array([
        mrr_of_order(
            same_formula_keep1_rerank(list(range(len(it["smis"]))), it["fms"],
                                      [it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"], it["v12"]],
                                      [1.0, 0.5, 0.5, 0.35, 0.65]),
            it["lbls"].tolist(),
        )
        for it in items
    ])
    print(f"\n--- [CV5.0 G4 End-to-End KEEP1 R2..25 vs S35 Base={base_mrr.mean():.5f}] ---")
    e2e = {"s35_base": round(float(base_mrr.mean()), 5), "arms": {}}
    for aname, w13, use_shuf in [
        ("plus_V13_w0.35", 0.35, False),
        ("plus_V13_w0.50 (PRE-REG)", 0.50, False),
        ("plus_V13_w0.75", 0.75, False),
        ("plus_V13_SHUF_w0.50", 0.50, True),
    ]:
        mrrs = np.array([
            mrr_of_order(
                same_formula_keep1_rerank(list(range(len(it["smis"]))), it["fms"],
                                          [it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"], it["v12"],
                                           v13_shuf[it["mid"]] if use_shuf else v13_real[it["mid"]]],
                                          [1.0, 0.5, 0.5, 0.35, 0.65, w13]),
                it["lbls"].tolist(),
            )
            for it in items
        ])
        d = mrrs - base_mrr
        bst = cluster_boot(d, scafs)
        by_f = {f: round(float(d[folds == f].mean()), 5) for f in sorted(set(folds))}
        pf = sum(v > 0 for v in by_f.values())
        e2e["arms"][aname] = dict(mrr=round(float(mrrs.mean()), 5), **bst, pos_folds=f"{pf}/5", by_fold=by_f,
                                  by_pol={p: round(float(d[pols == p].mean()), 5) for p in sorted(set(pols))},
                                  mw450=round(float(d[mws >= 450].mean()), 5))
        print(f"  {aname:24s} | MRR={mrrs.mean():.5f} d={bst['delta']:+.5f} CI={bst['ci95']} p={bst['p_gt_0']:.4f} folds={pf}/5")

    return {
        "solo_mrr": {k: round(float(np.mean(v)), 5) for k, v in solo.items()},
        "corrs": corr_m,
        "G4_e2e": e2e,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="final32k")
    ap.add_argument("--out_dir", default="experiments/s36_v13_bicross_xl_clean_s42/eval_gates")
    args = ap.parse_args()

    device = torch.device("cuda")
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    model = S36V13BiCrossXL(ck["cfg"]).to(device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    model.eval()
    print(f"[Loaded {args.ckpt}] step={ck.get('step')} cfg={ck['cfg']}", flush=True)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _, _, np_specs_map, cv_specs_map = load_np246_and_cv50_spectra()
    r_np = eval_np246_gates(model, device, np_specs_map, out_dir, args.tag)
    r_cv = eval_cv50_gates(model, device, cv_specs_map, out_dir, args.tag)

    # Pre-registered Gate Summary (G1..G5)
    g1_pass = r_np["solo_mrr"]["V13"] >= r_np["solo_mrr"]["V11"]
    g2_pass = (r_np["G2_corrs"]["v12"] <= 0.75 and r_np["G2_corrs"]["v10"] <= 0.75 and r_np["G2_corrs"]["v9"] <= 0.78)
    g3_pass = r_np["G3_ens4_vs_ens3"]["delta"] >= 0.010
    g4_np = r_np["G4_e2e"]["WEAK_FPNet_R1"]["arms"]["V13_w0.20_c2a5 (PRE-REG)"]["e160_d"]["delta"]
    g4_cv = r_cv["G4_e2e"]["arms"]["plus_V13_w0.50 (PRE-REG)"]["delta"]
    g4_pass = (g4_np >= 0.005 and g4_cv >= 0.003)
    g5_pass = (r_np["G5_shuf_G3"] <= 0.002 and r_np["solo_mrr"]["V13_SHUF"] < r_np["solo_mrr"]["V13"] - 0.05)

    verdict = {
        "G1_solo_ge_V11": {"pass": g1_pass, "V13": r_np["solo_mrr"]["V13"], "V11": r_np["solo_mrr"]["V11"], "V13_SF": r_np["same_fm_mrr"]["V13"]},
        "G2_orthogonal": {"pass": g2_pass, **r_np["G2_corrs"]},
        "G3_ens4_ge_0.010": {"pass": g3_pass, **r_np["G3_ens4_vs_ens3"]},
        "G4_e2e_dual_ruler": {"pass": g4_pass, "np246_d": g4_np, "cv50_d": g4_cv},
        "G5_shuffle_null": {"pass": g5_pass, "shuf_G3": r_np["G5_shuf_G3"], "shuf_solo": r_np["solo_mrr"]["V13_SHUF"]},
        "ALL_GATES_PASS": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass),
    }
    print("\n" + "=" * 88)
    print("PRE-REGISTERED cdx(max) GATE VERDICT:")
    print(json.dumps(verdict, indent=2))
    print("=" * 88)

    rep = {"ckpt": args.ckpt, "step": ck.get("step"), "verdict": verdict, "np246": r_np, "cv50": r_cv}
    (out_dir / f"report_{args.tag}.json").write_text(json.dumps(rep, indent=2))
    print(f"[Saved full gate report -> {out_dir / f'report_{args.tag}.json'}]")


if __name__ == "__main__":
    main()
