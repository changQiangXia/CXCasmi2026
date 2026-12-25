#!/usr/bin/env python3
"""STRICT Fold-1 (`P_HARD_f1 N=100` + `P_2K_f1 N=400`) CPU Benchmark for
Analytical-Chemistry Hierarchical FIORA Proxy Adducts:
  - Pos polarity: native `[M+H]+`/`[M]+` -> else `[2M+H]+` (`eff_prec = 0.5*(prec + H)`)
  - Neg polarity: native `[M-H]-`/`[M]-` -> else `[M+CH2O2-H]-`/`[M+HCOO]-`/`[M+CHO2]-` (`prec - 46.005479`)
                  & `[2M-H]-` (`0.5*(prec - H)`)
  - Optional 0->1 fallback: if STILL 0 specs for molecule, `[M+NH4]+` (`prec - 17.026549`) -> `[M+H]+`

NEVER touches Fold-0, NP250, or P_CB! Runs on CPU only (zero GPU contention).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import _clean_spectrum, _decode_sim_spectrum, entropy_sim, load_fiora_bundle
from scripts.eval_fiora_timstof_gates import (
    build_met_cache,
    eval_per_mol_mrr,
    load_panel_with_base_families,
    predict_probs_map,
    z_arr,
)
from scripts.eval_seed1337_marginal_diversity import paired_boot

FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
SITE_DIR = ROOT / "experiments/fiora-timstof/_fiora_site_eval"
V1_CKPT = ROOT / "experiments/fiora-timstof/cold_decoy_seed42/best_fold1_state.pt"
W5_DIR = ROOT / "data/wave5_165m"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
TOF_DIR = ROOT / "experiments/clean-eval-v3"

H_MASS = 1.007276466621
NATIVE_POS = {"[M+H]+", "[M]+"}
NATIVE_NEG = {"[M-H]-", "[M]-"}
PROXY_POS = {"[2M+H]+"}
PROXY_NEG = {"[M+CH2O2-H]-", "[M+HCOO]-", "[M+CHO2]-", "[M+FA-H]-", "[2M-H]-"}
FALLBACK_NH4 = {"[M+NH4]+"}


def parse_ce_steps(ce_mean: float, ce_pattern: str) -> tuple[float, tuple[float, ...]]:
    s = str(ce_pattern or "")
    if "20" in s and "40" in s and "60" in s:
        return 40.0, (20.0, 40.0, 60.0)
    try:
        ev = float(ce_mean)
        if np.isfinite(ev) and 1.0 < ev <= 100.0:
            return round(ev, 3), (round(ev, 3),)
    except (TypeError, ValueError):
        pass
    return 40.0, (40.0,)


def eff_prec_and_mode(ad: str, prec: float) -> tuple[str | None, float]:
    if ad in NATIVE_POS:
        return "[M+H]+", prec
    if ad in NATIVE_NEG:
        return "[M-H]-", prec
    if ad == "[2M+H]+":
        return "[M+H]+", 0.5 * (prec + H_MASS)
    if ad == "[2M-H]-":
        return "[M-H]-", 0.5 * (prec - H_MASS)
    if ad in {"[M+CH2O2-H]-", "[M+HCOO]-", "[M+CHO2]-", "[M+FA-H]-"}:
        return "[M-H]-", prec - 46.005479
    if ad == "[M+NH4]+":
        return "[M+H]+", prec - 17.026549
    return None, prec


def build_hierarchical_specs(
    sp_df: pd.DataFrame,
    meta: pd.DataFrame,
    mz_arr: np.ndarray,
    it_arr: np.ndarray,
    ln_arr: np.ndarray,
    policy: str,  # "native" | "tier2_dual" | "tier2_dual_nh4" | "tier2_0to1_only"
) -> dict[str, list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]]]:
    raw_by_mid: dict[str, list[tuple[str, str, float, tuple[float, ...], np.ndarray, np.ndarray]]] = {}
    ce_pats = meta.iloc[sp_df["spec_idx"].to_numpy()]["ce_pattern"].to_numpy()
    for r, cp in zip(sp_df.itertuples(index=False), ce_pats):
        ad = str(r.adduct)
        pmode, p_eff = eff_prec_and_mode(ad, float(r.precursor_mz))
        if pmode is None or p_eff <= 20.0:
            continue
        ev, steps = parse_ce_steps(r.ce_mean, str(cp))
        if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
            continue
        si = int(r.spec_idx)
        L = int(ln_arr[si])
        qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], p_eff)
        if len(qmz) > 0:
            raw_by_mid.setdefault(str(r.molecule_id), []).append((ad, pmode, ev, steps, qmz, qit))

    out: dict[str, list[tuple[str, tuple[float, ...], np.ndarray, np.ndarray]]] = {}
    for mid, items in raw_by_mid.items():
        nat_pos = [(pm, st, mz, it) for ad, pm, _, st, mz, it in items if ad in NATIVE_POS]
        nat_neg = [(pm, st, mz, it) for ad, pm, _, st, mz, it in items if ad in NATIVE_NEG]
        prx_pos = [(pm, st, mz, it) for ad, pm, _, st, mz, it in items if ad in PROXY_POS]
        prx_neg = [(pm, st, mz, it) for ad, pm, _, st, mz, it in items if ad in PROXY_NEG]
        nh4_pos = [(pm, st, mz, it) for ad, pm, _, st, mz, it in items if ad in FALLBACK_NH4]

        if policy == "native":
            sel = nat_pos + nat_neg
        elif policy == "tier2_0to1_only":
            sel = nat_pos + nat_neg
            if not sel:
                sel = prx_pos + prx_neg
        elif policy == "tier2_dual":
            sel = (nat_pos if nat_pos else prx_pos) + (nat_neg if nat_neg else prx_neg)
        elif policy == "tier2_dual_nh4":
            sel = (nat_pos if nat_pos else prx_pos) + (nat_neg if nat_neg else prx_neg)
            if not sel:
                sel = nh4_pos
        else:
            raise ValueError(policy)
        if sel:
            out[mid] = sel
    return out


def eval_ens_mrr(df: pd.DataFrame, fiora_col: np.ndarray) -> dict[str, float]:
    has_dr = "dreams_v3_cos" in df.columns
    rr = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        idx = grp.index.to_numpy()
        parts = [
            z_arr(grp["fr_score"].to_numpy()),
            z_arr(grp["rawpeak_flare"].to_numpy()),
            z_arr(grp["rawpeak_flare_v2"].to_numpy()),
            z_arr(fiora_col[idx]),
        ]
        if has_dr:
            parts.append(z_arr(grp["dreams_v3_cos"].to_numpy()))
        sc = np.mean(parts, axis=0)
        lb = grp["label"].to_numpy(dtype=np.int8)
        o = np.argsort(-sc, kind="mergesort")
        pos = np.where(lb[o] == 1)[0]
        rr[str(mid)] = 1.0 / float(pos[0] + 1) if (len(pos) > 0 and pos[0] < 25) else 0.0
    return rr


def main() -> None:
    t0 = time.time()
    print("=== STRICT Fold-1 Hierarchical Proxy-Adduct FIORA Benchmark (CPU ONLY) ===", flush=True)
    meta = pd.read_parquet(W5_DIR / "meta.parquet", columns=["ce_pattern"])
    mz_arr = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    it_arr = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    ln_arr = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")

    df_ph, _ = load_panel_with_base_families("P_HARD", fold=1)
    df_p2, _ = load_panel_with_base_families("P_2K", fold=1)
    sp_ph = pd.read_parquet(HARD_DIR / "hardiso_timstof500_spec_idx.parquet")
    sp_ph = sp_ph[sp_ph["molecule_id"].astype(str).isin(set(df_ph["molecule_id"].astype(str)))].copy()
    sp_p2 = pd.read_parquet(TOF_DIR / "cohort_timstof2000_spec_idx.parquet")
    sp_p2 = sp_p2[sp_p2["molecule_id"].astype(str).isin(set(df_p2["molecule_id"].astype(str)))].copy()

    policies = ["native", "tier2_0to1_only", "tier2_dual", "tier2_dual_nh4"]
    specs_by_p = {
        "P_HARD_f1": {p: build_hierarchical_specs(sp_ph, meta, mz_arr, it_arr, ln_arr, p) for p in policies},
        "P_2K_f1": {p: build_hierarchical_specs(sp_p2, meta, mz_arr, it_arr, ln_arr, p) for p in policies},
    }
    for pname, dfp in [("P_HARD_f1", df_ph), ("P_2K_f1", df_p2)]:
        nm = dfp["molecule_id"].nunique()
        s_nat = specs_by_p[pname]["native"]
        for p in policies:
            sp = specs_by_p[pname][p]
            n_cov = len(sp)
            n_changed = sum(1 for m in sp if len(sp[m]) != len(s_nat.get(m, [])))
            print(f"  [{pname}] {p:16s}: covered={n_cov}/{nm} ({n_cov/nm:.1%}) | mols_with_extra_specs={n_changed}", flush=True)

    # Identify ONLY molecules whose spec list differs between native and tier2_dual_nh4 so CPU inference takes <15s!
    affected_smis = set()
    affected_jobs = set()
    for pname, dfp in [("P_HARD_f1", df_ph), ("P_2K_f1", df_p2)]:
        s_nat = specs_by_p[pname]["native"]
        s_full = specs_by_p[pname]["tier2_dual_nh4"]
        aff_mids = {m for m in dfp["molecule_id"].astype(str).unique() if len(s_full.get(m, [])) != len(s_nat.get(m, []))}
        sub = dfp[dfp["molecule_id"].astype(str).isin(aff_mids)]
        for m, grp in sub.groupby("molecule_id", sort=False):
            smis = grp["smiles"].astype(str).unique().tolist()
            affected_smis.update(smis)
            for pmode, steps, _, _ in s_full.get(str(m), []):
                for s in smis:
                    for ce in steps:
                        affected_jobs.add((s, pmode, float(ce)))

    print(f"  Scoring {len(affected_smis)} unique SMILES ({len(affected_jobs)} jobs) for affected Fold-1 mols on CPU...", flush=True)
    bundle = load_fiora_bundle(FIORA_ROOT, SITE_DIR, device="cpu", state_pt=V1_CKPT)
    met_cache = build_met_cache(sorted(affected_smis), bundle["params"], num_workers=8)
    valid_jobs = [j for j in sorted(affected_jobs) if met_cache.get(j[0]) is not None]
    probs = predict_probs_map(bundle["model"], met_cache, valid_jobs, bundle["Data"], bundle["Batch"], "cpu", batch_size=128)

    sim_cache = {}
    def get_sim(s, pm, steps):
        ck = (s, pm, steps)
        if ck not in sim_cache:
            p_avg = np.mean([probs[(s, pm, float(ce))] for ce in steps], axis=0)
            sim_cache[ck] = _decode_sim_spectrum(met_cache[s], p_avg, pm)
        return sim_cache[ck]

    out = {}
    for pname, dfp in [("P_HARD_f1", df_ph), ("P_2K_f1", df_p2)]:
        s_nat = specs_by_p[pname]["native"]
        s_full = specs_by_p[pname]["tier2_dual_nh4"]
        aff_mids = sorted({m for m in dfp["molecule_id"].astype(str).unique() if len(s_full.get(m, [])) != len(s_nat.get(m, []))})
        sub = dfp[dfp["molecule_id"].astype(str).isin(aff_mids)].reset_index(drop=True)
        print(f"\n=== [{pname}] Affected molecules ONLY (N={len(aff_mids)} of {dfp['molecule_id'].nunique()}) ===", flush=True)
        scores_by_pol = {}
        for pol in policies:
            sp = specs_by_p[pname][pol]
            arr = np.full(len(sub), np.nan, dtype=np.float64)
            for i, (m, smi) in enumerate(zip(sub["molecule_id"].astype(str), sub["smiles"].astype(str))):
                sl = sp.get(m, [])
                if (not sl) or (met_cache.get(smi) is None):
                    continue
                arr[i] = float(np.mean([entropy_sim(qmz, qit, *get_sim(smi, pm, st)) for pm, st, qmz, qit in sl]))
            scores_by_pol[pol] = arr

        # Standalone & Ensemble on affected subset (and scaled to full panel delta!)
        n_total = dfp["molecule_id"].nunique()
        rr_nat_st, _, _ = eval_per_mol_mrr(sub, scores_by_pol["native"])
        rr_nat_en = eval_ens_mrr(sub, scores_by_pol["native"])
        out[pname] = {"n_total": n_total, "n_affected": len(aff_mids), "policies": {}}
        for pol in policies[1:]:
            rr_st, _, _ = eval_per_mol_mrr(sub, scores_by_pol[pol])
            rr_en = eval_ens_mrr(sub, scores_by_pol[pol])
            ks = sorted(rr_nat_st.keys())
            b_st = paired_boot(np.array([rr_st[k] for k in ks]), np.array([rr_nat_st[k] for k in ks]), n_boot=5000)
            b_en = paired_boot(np.array([rr_en[k] for k in ks]), np.array([rr_nat_en[k] for k in ks]), n_boot=5000)
            w_en = int(sum((rr_en[k] - rr_nat_en[k]) > 1e-12 for k in ks))
            l_en = int(sum((rr_en[k] - rr_nat_en[k]) < -1e-12 for k in ks))
            full_en_delta = b_en["delta"] * len(aff_mids) / n_total
            out[pname]["policies"][pol] = dict(standalone=b_st, ens=b_en, w_en=w_en, l_en=l_en, full_panel_ens_delta=round(full_en_delta, 5))
            print(
                f"  {pol:16s} | Standalone(aff): {b_st['mean_b']:.4f}->{b_st['mean_a']:.4f} ({b_st['delta']:+.4f}, p={b_st['p_gt0']:.3f}) | "
                f"Ens(aff): {b_en['mean_b']:.4f}->{b_en['mean_a']:.4f} ({b_en['delta']:+.4f}, CI [{b_en['ci_lo']:+.4f},{b_en['ci_hi']:+.4f}], "
                f"p={b_en['p_gt0']:.3f}, W/L={w_en}/{l_en}) | Full-panel Ens delta={full_en_delta:+.5f}",
                flush=True,
            )

    out_path = ROOT / "experiments/proxy_adducts_fold1_bench.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"\nSaved -> {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
