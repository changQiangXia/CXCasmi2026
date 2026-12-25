#!/usr/bin/env python3
"""Unified Zero-Leakage CV-v4 (`enveda-np-examples 231` SEALED REAL ENVEDA PLANT timsTOF NPs!)
+ CV-v3 (`cb 120` + `hard 500`) Head-to-Head Evaluator for `S22-XPhys-NP-384` + `12P Cross-Paradigm Fusion`.

Evaluates with 100% ZERO LEAKAGE on `enp231`, `cb`, `hard`:
  - Public `0.527` scorers: `jnliang best_validation` (`v10_cv`, `v9_cv`, `v7cp_cv`, `v11_cv`) + `ICE/GL` (on `cb`)
  - Paradigm 3 Foundation: `DreamsFP-D2` + `DreamsNX (2-seed)`
  - Our `2xS20-XPhys-Fwd384` (on `cb`/`hard`; note `S20` saw `enp231` so EXCLUDED from `enp231` blind claims!)
  - BRAND-NEW `S22-Fwd384-NP` (`best_fwd_model.pt`, 100% BLIND on ALL of `enp231`, `cb`, `hard`!)
  - BRAND-NEW `S22-IsoSet384-NP` (`best_joint_model.pt`: `iso_indep` & `iso_set`, 100% BLIND on ALL of `enp231`, `cb`, `hard`!)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
OUT_DIR = ROOT / "experiments/cv4_enp231_s22"
SCORE_DIR = OUT_DIR / "scores"
SCORE_DIR.mkdir(parents=True, exist_ok=True)
JN_SCORE_DIR = ROOT / "experiments/jnliang6p_vs_xphys/scores"

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_dreams_np_and_dnx_vs_8p import (
    DNX_S42_PT,
    DNX_S1337_PT,
    DREAMS_D2_PT,
    V4CODE,
    build_fp10226_cache,
    score_dreams_nx,
    score_logits_against_fp,
    spec_rows_to_d2_format,
)
from scripts.bench_jnliang6p_plus_xphys2x384 import (
    _load_score_pq,
    _median_spearman,
    _save_score_pq,
    _standalone_mrr,
    rerank_multi_exact,
    score_jnliang_4models,
)
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s20_xphys_fwd_sweep import mrr_by_mid
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys
from src.wave10_pubchem_d2_dnx import compute_d2_logits_and_embeddings


def load_enp231_panel_and_specs() -> tuple[pd.DataFrame, dict[str, list]]:
    """Build exact Top-25 sealed real-Enveda plant timsTOF benchmark from enveda-np-examples."""
    np250 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    df = np250[np250["fpnet_rank"] <= 25].copy()
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["label"] = df["is_truth"].astype(int)
    # Compute exact formula & molecular weight for every candidate
    uniq = df["smiles"].astype(str).unique()
    s2fm, s2mw = {}, {}
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        s2fm[s] = rdMolDescriptors.CalcMolFormula(m) if m else ""
        s2mw[s] = float(rdMolDescriptors.CalcExactMolWt(m)) if m else 0.0
    df["formula"] = df["smiles"].astype(str).map(s2fm)
    df["exact_mass"] = df["smiles"].astype(str).map(s2mw)
    df["polarity_stratum"] = df["polarity"].astype(str)
    df = df.sort_values(["molecule_id", "fpnet_rank"]).reset_index(drop=True)

    # Load exact raw float64 spectra for enveda-np-examples from input/train.parquet
    tdf = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "ingest_lib", "inchikey14", "ms2_mzs", "ms2_normalized_intensities",
            "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "base_peak_intensity",
        ],
    )
    enp = tdf[tdf["ingest_lib"] == "enveda-np-examples"]
    spec_map: dict[str, list] = defaultdict(list)
    for r in enp.itertuples(index=False):
        mid = str(r.inchikey14)
        spec_map[mid].append(SimpleNamespace(
            ms2_mzs=np.asarray(r.ms2_mzs, dtype=np.float64),
            ms2_normalized_intensities=np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
            precursor_mz=float(r.precursor_mz),
            adduct=str(r.adduct or ""),
            ionization_mode=str(r.ionization_mode or ""),
            collision_energy_ev=r.collision_energy_ev,
            base_peak_intensity=float(r.base_peak_intensity) if (r.base_peak_intensity is not None and np.isfinite(r.base_peak_intensity)) else 0.0,
        ))
    return df, dict(spec_map)


def score_s22_panel(
    pn: str,
    df: pd.DataFrame,
    spec_map: dict[str, list],
    fwd_ckpt: Path | None,
    joint_ckpt: Path | None,
    device: str = "cuda",
) -> dict[str, dict[str, dict[str, float | None]]]:
    cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
    out = {}
    if fwd_ckpt is not None and fwd_ckpt.is_file():
        p_f = SCORE_DIR / f"{pn}_s22_fwd_np.parquet"
        if p_f.is_file():
            out["s22_fwd_np"] = _load_score_pq(p_f, "s22_fwd_np")
        else:
            m, sha = load_s20_xphys_model(fwd_ckpt, device=device)
            fd, _, _, st = score_molecules_xphys(spec_map, cands_by_mid, m, device=device, run_fwd=True, run_iso=False)
            del m; torch.cuda.empty_cache()
            _save_score_pq(p_f, fd, "s22_fwd_np")
            out["s22_fwd_np"] = fd
            print(f"[{pn}] s22_fwd_np ({sha[:10]}): {st}", flush=True)

    if joint_ckpt is not None and joint_ckpt.is_file():
        p_jf = SCORE_DIR / f"{pn}_s22_joint_fwd.parquet"
        p_ji = SCORE_DIR / f"{pn}_s22_iso_indep.parquet"
        p_js = SCORE_DIR / f"{pn}_s22_iso_set.parquet"
        if p_jf.is_file() and p_ji.is_file() and p_js.is_file():
            out["s22_joint_fwd"] = _load_score_pq(p_jf, "s22_joint_fwd")
            out["s22_iso_indep"] = _load_score_pq(p_ji, "s22_iso_indep")
            out["s22_iso_set"] = _load_score_pq(p_js, "s22_iso_set")
        else:
            m, sha = load_s20_xphys_model(joint_ckpt, device=device)
            fd, id_, sd_, st = score_molecules_xphys(spec_map, cands_by_mid, m, device=device, run_fwd=True, run_iso=True)
            del m; torch.cuda.empty_cache()
            _save_score_pq(p_jf, fd, "s22_joint_fwd")
            _save_score_pq(p_ji, id_, "s22_iso_indep")
            _save_score_pq(p_js, sd_, "s22_iso_set")
            out["s22_joint_fwd"] = fd; out["s22_iso_indep"] = id_; out["s22_iso_set"] = sd_
            print(f"[{pn}] s22_joint ({sha[:10]}): {st}", flush=True)
    return out


def eval_panel_all(
    pn: str,
    df: pd.DataFrame,
    p_ords: list[list[int]],
    jn: dict,
    d2_ll: dict,
    dnx: dict,
    s22: dict,
    x20_s2: dict | None = None,
    x20_s3: dict | None = None,
    has_icegl: bool = False,
) -> dict:
    ice_d, gl_d = {}, {}
    if has_icegl:
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid); smis = g["smiles"].astype(str).tolist()
            ice_d[ms] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(smis, g["ice"])}
            gl_d[ms] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(smis, g["gl"])}

    # Standalone MRR
    standalone = {"parent_base": round(float(np.mean(list(mrr_by_mid(df, p_ords).values()))), 5)}
    all_sc = {
        "jn_v10_cv": jn["v10_cv"],
        "jn_v9_cv": jn["v9_cv"],
        "jn_v7cp_cv": jn["v7cp_cv"],
        "jn_v11_cv": jn["v11_cv"],
        "dreams_d2": d2_ll,
        "dreams_nx": dnx,
        **s22,
    }
    if x20_s2 and x20_s3:
        all_sc["s20_fwd384_s3"] = x20_s3
    if has_icegl:
        all_sc["ice"] = ice_d; all_sc["gl"] = gl_d
    for k, d in all_sc.items():
        standalone[k] = _standalone_mrr(df, p_ords, d)

    # Orthogonality of our new S22 levers!
    ortho = {}
    if "s22_fwd_np" in s22:
        for ref_k in ("jn_v10_cv", "jn_v11_cv", "dreams_d2", "s20_fwd384_s3", "s22_iso_set"):
            if ref_k in all_sc:
                ortho[f"rho(s22_fwd_np,{ref_k})"] = _median_spearman(df, s22["s22_fwd_np"], all_sc[ref_k])
    if "s22_iso_set" in s22:
        for ref_k in ("jn_v10_cv", "jn_v11_cv", "jn_v7cp_cv", "dreams_d2", "dreams_nx", "s20_fwd384_s3"):
            if ref_k in all_sc:
                ortho[f"rho(s22_iso_set,{ref_k})"] = _median_spearman(df, s22["s22_iso_set"], all_sc[ref_k])

    def run_fusion(w6, wx20, ws22f, ws22i, wd2, wdnx, keep1=True):
        ords = []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            smis_all = g["smiles"].astype(str).tolist(); fms_all = g["formula"].astype(str).tolist()
            smis = [smis_all[i] for i in p_ord]; fms = [fms_all[i] for i in p_ord]
            v10d, v9d, cpd, v11d = jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})
            if has_icegl:
                id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
                hi = any(v is not None for v in id_.values()); hg = any(v is not None for v in gd_.values())
                if hi and hg: sdicts, lams = [id_, gd_, v10d, v9d, cpd, v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                elif hi: sdicts, lams = [id_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
                elif hg: sdicts, lams = [gd_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
                else: sdicts, lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]
            else:
                sdicts, lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]
            lams = [x * w6 for x in lams]
            if wx20 > 0 and x20_s2 and x20_s3:
                sdicts += [x20_s2.get(ms, {}), x20_s3.get(ms, {})]; lams += [0.5 * wx20, 0.5 * wx20]
            if ws22f > 0 and "s22_fwd_np" in s22:
                sdicts += [s22["s22_fwd_np"].get(ms, {})]; lams += [ws22f]
            if ws22i > 0 and "s22_iso_set" in s22:
                sdicts += [s22["s22_iso_set"].get(ms, {}), s22["s22_iso_indep"].get(ms, {})]; lams += [0.6 * ws22i, 0.4 * ws22i]
            if wd2 > 0:
                sdicts += [d2_ll.get(ms, {})]; lams += [wd2]
            if wdnx > 0:
                sdicts += [dnx.get(ms, {})]; lams += [wdnx]

            if keep1 and len(smis) > 2:
                rest = rerank_multi_exact(smis[1:], [1.0 / (i + 2) for i in range(len(smis) - 1)], fms[1:], sdicts, lams, min_covered=2)
                local_ord = [0] + [1 + j for j in rest]
            else:
                local_ord = rerank_multi_exact(smis, [1.0 / (i + 1) for i in range(len(smis))], fms, sdicts, lams, min_covered=2)
            ords.append([p_ord[j] for j in local_ord])
        mm = mrr_by_mid(df, ords)
        res = {"mrr": round(float(np.mean(list(mm.values()))), 5)}
        if "polarity_stratum" in df.columns:
            neg = set(df.loc[df["polarity_stratum"].astype(str) == "neg_only", "molecule_id"].astype(str))
            if neg:
                res["neg"] = round(float(np.mean([v for k, v in mm.items() if k in neg])), 5)
        if "exact_mass" in df.columns:
            mw = set(df.loc[(df["label"] == 1) & (df["exact_mass"] >= 450.0), "molecule_id"].astype(str))
            if mw:
                res["mw450"] = round(float(np.mean([v for k, v in mm.items() if k in mw])), 5)
        return res

    has20 = (x20_s2 is not None and x20_s3 is not None)
    arms = {
        "public_0527_6P_k1":               run_fusion(1.00, 0.00, 0.00, 0.00, 0.00, 0.00, True),
        "S22_only_k1":                     run_fusion(0.00, 0.00, 0.60, 0.40, 0.00, 0.00, True),
        "6P50_s22f25_d2_25_k1":            run_fusion(0.50, 0.00, 0.25, 0.00, 0.25, 0.00, True),
        "6P45_s22f20_s22i15_d2_20_k1":     run_fusion(0.45, 0.00, 0.20, 0.15, 0.20, 0.00, True),
        "6P40_s22f20_s22i15_d2_15_dnx10":  run_fusion(0.40, 0.00, 0.20, 0.15, 0.15, 0.10, True),
        "public_0527_6P_full":             run_fusion(1.00, 0.00, 0.00, 0.00, 0.00, 0.00, False),
        "6P45_s22f20_s22i15_d2_20_full":   run_fusion(0.45, 0.00, 0.20, 0.15, 0.20, 0.00, False),
        "6P40_s22f20_s22i15_d2_15_dnx10_F":run_fusion(0.40, 0.00, 0.20, 0.15, 0.15, 0.10, False),
    }
    if has20:
        arms["12P_6P35_x20_15_s22f15_s22i15_d2_15_dnx05_k1"] = run_fusion(0.35, 0.15, 0.15, 0.15, 0.15, 0.05, True)
        arms["12P_6P35_x20_15_s22f15_s22i15_d2_15_dnx05_F"]  = run_fusion(0.35, 0.15, 0.15, 0.15, 0.15, 0.05, False)
    return {"standalone": standalone, "orthogonality": ortho, "arms": arms}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s22_dir", default="experiments/s22-xphys-np384-s1")
    args = ap.parse_args()

    s22_dir = ROOT / args.s22_dir
    fwd_ckpt = s22_dir / "best_fwd_model.pt"
    joint_ckpt = s22_dir / "best_joint_model.pt"
    out = {}

    # 1. SEALED LOCKBOX enveda-np-examples 231 (ZERO LEAKAGE!)
    enp_df, enp_specs = load_enp231_panel_and_specs()
    # Score jnliang 4 models on enp231 (caches to experiments/jnliang6p_vs_xphys/scores/enp231_*.parquet)
    jn_enp = score_jnliang_4models("enp231", enp_df, enp_specs, device="cuda")
    # Score DreamsFP-D2 + DreamsNX on enp231
    p_d2 = SCORE_DIR / "enp231_d2.parquet"; p_dnx = SCORE_DIR / "enp231_dnx.parquet"
    if p_d2.is_file() and p_dnx.is_file():
        d2_enp = _load_score_pq(p_d2, "d2"); dnx_enp = _load_score_pq(p_dnx, "dnx")
    else:
        cands_enp = {str(m): g["smiles"].astype(str).tolist() for m, g in enp_df.groupby("molecule_id", sort=False)}
        fp_enp = build_fp10226_cache(sorted({s for cs in cands_enp.values() for s in cs}))
        z_d2, e_d2, _ = compute_d2_logits_and_embeddings(spec_rows_to_d2_format(enp_specs), DREAMS_D2_PT, V4CODE, device="cuda", expected_sha=None)
        d2_enp, _ = score_logits_against_fp(cands_enp, z_d2, fp_enp)
        dnx_enp = score_dreams_nx(cands_enp, e_d2, fp_enp, [DNX_S42_PT, DNX_S1337_PT], device="cuda")
        _save_score_pq(p_d2, d2_enp, "d2"); _save_score_pq(p_dnx, dnx_enp, "dnx")
    s22_enp = score_s22_panel("enp231", enp_df, enp_specs, fwd_ckpt, joint_ckpt, device="cuda")

    # Parent orders on enp231: (A) fpnet_rank (no prior), (B) realistic V66AG-like fpnet + pop prior
    p_ords_fp = [list(range(len(g))) for _, g in enp_df.groupby("molecule_id", sort=False)]
    p_ords_pop = []
    for _, g in enp_df.groupby("molecule_id", sort=False):
        sc = g["fpnet_score"].to_numpy(dtype=np.float64) + 0.15 * g["log_substances"].fillna(0.0).to_numpy(dtype=np.float64)
        p_ords_pop.append(np.argsort(-sc, kind="mergesort").tolist())

    out["enp231_fpnet"] = eval_panel_all("enp231_fpnet", enp_df, p_ords_fp, jn_enp, d2_enp, dnx_enp, s22_enp, None, None, False)
    out["enp231_pop"]   = eval_panel_all("enp231_pop",   enp_df, p_ords_pop, jn_enp, d2_enp, dnx_enp, s22_enp, None, None, False)

    # 2. CV-v3 `cb (120)` and `hard (500)` (ALL jnliang/d2/dnx/s20 ALREADY CACHED!)
    panels = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()
    for pn in ("cb", "hard"):
        df = panels[pn]
        spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
        jn = {n: _load_score_pq(JN_SCORE_DIR / f"{pn}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        d2 = _load_score_pq(JN_SCORE_DIR / f"{pn}_dreams_d2_ll.parquet", "dreams_d2_ll")
        dnx = _load_score_pq(JN_SCORE_DIR / f"{pn}_dreams_nx_2seed.parquet", "dreams_nx_2seed")
        x20_s2 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s2/cv3_scores/{pn}_fwd.parquet", "xphys_fwd")
        x20_s3 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s3/cv3_scores/{pn}_fwd.parquet", "xphys_fwd")
        s22_p = score_s22_panel(pn, df, spec_map, fwd_ckpt, joint_ckpt, device="cuda")
        p_ords = cv3.compute_s12b_parent_orders(pn, df)
        out[pn] = eval_panel_all(pn, df, p_ords, jn, d2, dnx, s22_p, x20_s2, x20_s3, has_icegl=(pn == "cb"))

    for key, res in out.items():
        print(f"\n================ {key.upper()} ================", flush=True)
        print("Standalone:", json.dumps(res["standalone"], indent=2), flush=True)
        print("Ortho     :", json.dumps(res["orthogonality"], indent=2), flush=True)
        b6 = res["arms"]["public_0527_6P_k1"]["mrr"]
        for k, v in res["arms"].items():
            print(f"  {k:44s}: mrr={v['mrr']:.5f} (vs 6P_k1: {v['mrr']-b6:+.5f}) | { {kk: vv for kk, vv in v.items() if kk != 'mrr'} }", flush=True)

    (OUT_DIR / "cv4_s22_full_report.json").write_text(json.dumps(out, indent=2))
    print(f"\nSAVED -> {OUT_DIR / 'cv4_s22_full_report.json'}", flush=True)


if __name__ == "__main__":
    main()
