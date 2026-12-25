#!/usr/bin/env python3
"""Post-Cold-Decoy Joint Verification + Real Class-3 VT0 Dual-FIORA Rescoring Benchmark.

Runs immediately after `cold_decoy_seed42` finishes on RTX 4080:
  Part 1: Evaluates `cold_decoy_seed42/best_fold1_state.pt` on `NP250` Top-100 (`N=219` strict zero-overlap)
          against `Frozen FIORA-OS` and `pilot_seed42` (exact parent-universe FPNet normalization + RawFI/0.15
          across `RealPop`, `PureMS2`, and `TruthPop0`!).
  Part 2: Scores the Real Truly-Outside-Pool Class-3 (`pc==0`) & Class-2 (`pc==1`) `VT0` Top-100 Benchmark
          (`experiments/bet1-class3-vt0/class3_vt0_top100.parquet`) with `Frozen FIORA-OS`, `pilot_seed42`,
          and `cold_decoy_seed42` (using true CE when finite, and `[20, 40, 60]` stepped average when CE is NaN!).
          Reports `MRR25`, `R@1`, `R@5`, `R@8` (matching `VT_RULE fill=[3,8]`), `R@25`, and net rescues!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import MODES, _clean_spectrum, _decode_sim_spectrum, entropy_sim
from fiora_timstof_core import load_fiora_strict_for_training, set_pure_fp32_determinism
from scripts.eval_fiora_timstof_gates import (
    FIORA_ROOT,
    SITE_DIR,
    build_met_cache,
    parse_ce_steps,
    predict_probs_map,
)

NP_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
TRAIN_PARQUET = ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet"
NP_SCORES_PQ = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"
VT_DIR = ROOT / "experiments/bet1-class3-vt0"
CKPT_SEED42 = ROOT / "experiments/fiora-timstof/pilot_seed42/best_fold1_state.pt"
CKPT_COLD = ROOT / "experiments/fiora-timstof/cold_decoy_seed42/best_fold1_state.pt"


def eval_np250_cold_decoy(device: torch.device, b_cd: dict) -> None:
    print("\n================ PART 1: COLD-DECOY CHECK ON NP250 TOP-100 (N=219 STRICT 0-OVERLAP) ================", flush=True)
    df = pd.read_parquet(NP_SCORES_PQ)
    tr = pd.read_parquet(TRAIN_PARQUET)
    enp_mols = set(df["molecule_id"].astype(str).unique())
    enp = tr[(tr["inchikey14"].isin(enp_mols)) & (tr["ingest_lib"] == "enveda-np-examples")].copy()
    enp["molecule_id"] = enp["inchikey14"].astype(str)

    specs_by_mid = {}
    for r in enp.itertuples(index=False):
        ad = str(r.adduct)
        if ad not in MODES:
            continue
        ev, steps = parse_ce_steps(r.collision_energy_ev, None)
        if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
            continue
        qmz, qit = _clean_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
        if len(qmz) > 0:
            specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, steps, qmz, qit))

    u_smis = df["smiles"].astype(str).unique().tolist()
    mcache = build_met_cache(u_smis, b_cd["params"], num_workers=8)
    jobs = set()
    for mid, g in df.groupby("molecule_id", sort=False):
        slist = specs_by_mid.get(str(mid), [])
        if not slist:
            continue
        conds = set()
        for ad, ev, steps, _, _ in slist:
            conds.add((ad, round(ev, 3)))
            for c in steps:
                conds.add((ad, round(c, 3)))
        for s in g["smiles"].astype(str).unique():
            if mcache.get(s) is not None:
                for ad, ce in conds:
                    jobs.add((s, ad, ce))
    jobs_list = sorted(jobs)
    p_cd = predict_probs_map(b_cd["model"], mcache, jobs_list, b_cd["Data"], b_cd["Batch"], str(device), batch_size=128)

    sim_c = {}
    out_step = np.full(len(df), np.nan, dtype=np.float64)
    for i, (mid, smi) in enumerate(zip(df["molecule_id"], df["smiles"])):
        slist = specs_by_mid.get(mid, [])
        ent = mcache.get(smi)
        if (not slist) or (ent is None):
            continue
        vs = []
        for ad, ev, steps, qmz, qit in slist:
            ks = steps if len(steps) > 1 else (round(ev, 3),)
            ck = (smi, ad, ks)
            if ck not in sim_c:
                pr = p_cd[(smi, ad, ks[0])] if len(ks) == 1 else sum(p_cd[(smi, ad, c)] for c in ks) / float(len(ks))
                sim_c[ck] = _decode_sim_spectrum(ent, pr, ad)
            vs.append(entropy_sim(qmz, qit, *sim_c[ck]))
        out_step[i] = float(np.mean(vs))
    df["fiora_cd_step"] = out_step
    df.to_parquet(NP_SCORES_PQ, index=False)

    sub = df[df["w5_clean"]].copy()
    mids = sorted(sub["molecule_id"].unique().tolist())
    pc_full = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet", columns=["molecule", "fpnet_score"])
    pc_sub = pc_full[pc_full["molecule"].astype(str).isin(set(mids))]
    pstats = {}
    for m, g in pc_sub.groupby("molecule", observed=True):
        v = g["fpnet_score"].to_numpy(float); v = v[np.isfinite(v)]
        pstats[str(m)] = (float(np.mean(v)), max(float(np.std(v)), 1e-9))

    # Compare standalone & Dual-FIORA: Frozen vs Seed-42 vs Cold-Decoy!
    for label, col in [("Frozen FIORA-OS (step)", "fiora_fr_step"), ("Pilot Seed-42 (step)", "fiora_tm_step"), ("Cold-Decoy Seed-42 (step)", "fiora_cd_step")]:
        rks = []
        for m, g in sub.groupby("molecule_id", sort=False):
            sc = np.where(np.isfinite(g[col].to_numpy(float)), g[col].to_numpy(float), -1e9)
            o = np.argsort(-sc, kind="mergesort")
            pos = np.where(g["is_truth"].to_numpy()[o] == 1)[0]
            rks.append(int(pos[0] + 1) if len(pos) else 999)
        a = np.asarray(rks)
        print(f"  STANDALONE {label:26s} | MRR25={np.mean(np.where(a<=25,1/a,0)):.4f} R@1={np.mean(a==1):.3f} R@5={np.mean(a<=5):.3f} R@25={np.mean(a<=25):.3f}", flush=True)

    print("  Cross-regime ParentFP + 0.08*Frozen + 0.08*timsTOF (RawFI/0.15):")
    for tag_m, tm_col in [("Baseline (0,0)", None), ("Frozen+PilotSeed42", "fiora_tm_step"), ("Frozen+ColdDecoy42", "fiora_cd_step")]:
        parts = []
        for pop_mode, pname in [("real", "RealPop"), ("all_zero", "PureMS2"), ("truth_zero", "TruthPop0")]:
            rks = []
            for m, g in sub.groupby("molecule_id", sort=False):
                mu, sd = pstats[str(m)]
                zf = (g["fpnet_score"].to_numpy(float) - mu) / sd
                if pop_mode == "all_zero":
                    pop = np.zeros(len(g))
                else:
                    pop = g["log_substances"].to_numpy(float) + 1.0 * (g["np_flags"].to_numpy(float) > 0)
                    if pop_mode == "truth_zero":
                        pop = np.where(g["is_truth"].to_numpy() == 1, 0.0, pop)
                if tm_col is None:
                    sc = zf + 0.15 * pop
                else:
                    fi_fr = np.where(np.isfinite(g["fiora_fr_step"]), g["fiora_fr_step"] / 0.15, 0.0)
                    fi_tm = np.where(np.isfinite(g[tm_col]), g[tm_col] / 0.15, 0.0)
                    sc = zf + 0.15 * pop + 0.08 * fi_fr + 0.08 * fi_tm
                o = np.argsort(-sc, kind="mergesort")
                pos = np.where(g["is_truth"].to_numpy()[o] == 1)[0]
                rks.append(int(pos[0] + 1) if len(pos) else 999)
            a = np.asarray(rks)
            parts.append(f"{pname}:MRR={np.mean(np.where(a<=25,1/a,0)):.4f}/R25={np.mean(a<=25):.3f}")
        print(f"    {tag_m:22s} | " + " | ".join(parts), flush=True)


def eval_class3_vt0(device: torch.device, b_fr: dict, b_s42: dict, b_cd: dict) -> None:
    cand_p = VT_DIR / "class3_vt0_top100.parquet"
    spec_p = VT_DIR / "class3_vt0_top100_specs.parquet"
    if not cand_p.is_file():
        print("Skipping Part 2: class3_vt0_top100.parquet not found!", flush=True)
        return
    print("\n================ PART 2: REAL CLASS-3 (pc==0) & CLASS-2 (pc==1) VT0 TOP-100 DUAL-FIORA ================", flush=True)
    df = pd.read_parquet(cand_p)
    sp = pd.read_parquet(spec_p)

    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    mol_mw = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        m = Chem.MolFromSmiles(str(g["smiles"].iloc[0]))
        mol_mw[str(mid)] = float(Descriptors.ExactMolWt(m)) if m is not None else 300.0
    H_MASS = 1.007276466812

    specs_by_mid = {}
    repaired_prec = 0
    for r in sp.itertuples(index=False):
        ad = str(r.adduct)
        if ad not in MODES:
            continue
        prec = float(r.precursor_mz)
        if not (np.isfinite(prec) and prec > 10.0):
            mw = mol_mw.get(str(r.molecule_id), 300.0)
            prec = (mw + H_MASS) if ad == "[M+H]+" else (mw - H_MASS)
            repaired_prec += 1
        qmz, qit = _clean_spectrum(r.ms2_mzs, r.ms2_intensities, prec)
        if len(qmz) == 0:
            continue
        if int(r.has_ce) == 1 and np.isfinite(float(r.ce_ev)):
            steps = (round(float(r.ce_ev), 3),)
        else:
            steps = (20.0, 40.0, 60.0)  # general stepped average when CE is missing!
        specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, steps, qmz, qit))
    print(f"[VT0-FIORA] Eligible molecules: {len(specs_by_mid)}/{df['molecule_id'].nunique()} (repaired prec={repaired_prec})", flush=True)

    u_smis = df["smiles"].astype(str).unique().tolist()
    mcache = build_met_cache(u_smis, b_fr["params"], num_workers=8)
    jobs = set()
    for mid, g in df.groupby("molecule_id", sort=False):
        slist = specs_by_mid.get(str(mid), [])
        if not slist:
            continue
        conds = {(ad, c) for ad, steps, _, _ in slist for c in steps}
        for s in g["smiles"].astype(str).unique():
            if mcache.get(s) is not None:
                for ad, ce in conds:
                    jobs.add((s, ad, ce))
    jobs_list = sorted(jobs)
    print(f"[VT0-FIORA] Scoring {len(df)} pairs ({len(u_smis)} unique SMILES, {len(jobs_list)} GPU jobs) across 3 FIORA models...", flush=True)
    p_fr = predict_probs_map(b_fr["model"], mcache, jobs_list, b_fr["Data"], b_fr["Batch"], str(device), batch_size=128)
    p_s42 = predict_probs_map(b_s42["model"], mcache, jobs_list, b_s42["Data"], b_s42["Batch"], str(device), batch_size=128)
    p_cd = predict_probs_map(b_cd["model"], mcache, jobs_list, b_cd["Data"], b_cd["Batch"], str(device), batch_size=128)

    def score_df(pmap: dict) -> np.ndarray:
        sim_c = {}
        out = np.full(len(df), np.nan, dtype=np.float64)
        for i, (mid, smi) in enumerate(zip(df["molecule_id"], df["smiles"])):
            slist = specs_by_mid.get(mid, [])
            ent = mcache.get(smi)
            if (not slist) or (ent is None):
                continue
            vs = []
            for ad, steps, qmz, qit in slist:
                ck = (smi, ad, steps)
                if ck not in sim_c:
                    pr = pmap[(smi, ad, steps[0])] if len(steps) == 1 else sum(pmap[(smi, ad, c)] for c in steps) / float(len(steps))
                    sim_c[ck] = _decode_sim_spectrum(ent, pr, ad)
                vs.append(entropy_sim(qmz, qit, *sim_c[ck]))
            out[i] = float(np.mean(vs))
        return out

    df["fiora_fr"] = score_df(p_fr)
    df["fiora_s42"] = score_df(p_s42)
    df["fiora_cd"] = score_df(p_cd)
    df.to_parquet(VT_DIR / "class3_vt0_top100_fiora_scores.parquet", index=False)

    def zs(x):
        a = np.asarray(x, float); m = np.isfinite(a); out = np.zeros_like(a)
        if m.sum() >= 2 and np.std(a[m]) > 1e-9:
            out[m] = np.clip((a[m] - np.mean(a[m])) / np.std(a[m]), -3.0, 3.0)
        return out

    for sub_name, mask in [
        ("TRUE CLASS-3 (pc==0, NOT in PubChem) ALL", df["truth_pc"] == 0),
        ("TRUE CLASS-3 (pc==0) valid-CE only", (df["truth_pc"] == 0) & (df["has_ce"] == 1)),
        ("CLASS-2 ZERO-POOL (pc==1) ALL", df["truth_pc"] == 1),
        ("CLASS-2 ZERO-POOL (pc==1) valid-CE only", (df["truth_pc"] == 1) & (df["has_ce"] == 1)),
    ]:
        sub = df[mask]
        if sub.empty:
            continue
        nm = sub["molecule_id"].nunique()
        print(f"\n--- {sub_name} (N={nm} mols) ---", flush=True)
        for cut_name, max_k in [("Top-50 (V66AG current K=50)", 50), ("Top-100 (Expanded K=100)", 100)]:
            sub_k = sub[sub["vt_rank"] <= max_k]
            print(f"  [{cut_name}]")
            for mname, fn in [
                ("VT0 baseline (s = z(fz)+0.25*lp)", lambda g: g["vt_s"].to_numpy(float)),
                ("Frozen FIORA alone", lambda g: g["fiora_fr"].to_numpy(float)),
                ("FIORA-timsTOF(s42) alone", lambda g: g["fiora_s42"].to_numpy(float)),
                ("FIORA-timsTOF(cold) alone", lambda g: g["fiora_cd"].to_numpy(float)),
                ("VT0 + 0.25*Frozen + 0.25*S42 (Raw/0.15)", lambda g: g["vt_s"].to_numpy(float) + 0.25*np.nan_to_num(g["fiora_fr"]/0.15, nan=0.0) + 0.25*np.nan_to_num(g["fiora_s42"]/0.15, nan=0.0)),
                ("VT0 + 0.15*Frozen + 0.15*S42 (Raw/0.15)", lambda g: g["vt_s"].to_numpy(float) + 0.15*np.nan_to_num(g["fiora_fr"]/0.15, nan=0.0) + 0.15*np.nan_to_num(g["fiora_s42"]/0.15, nan=0.0)),
                ("VT0 + 0.15*Frozen + 0.15*Cold (Raw/0.15)", lambda g: g["vt_s"].to_numpy(float) + 0.15*np.nan_to_num(g["fiora_fr"]/0.15, nan=0.0) + 0.15*np.nan_to_num(g["fiora_cd"]/0.15, nan=0.0)),
                ("VT0 + 0.35*zs(Frozen) + 0.35*zs(S42)", lambda g: g["vt_s"].to_numpy(float) + 0.35*zs(g["fiora_fr"]) + 0.35*zs(g["fiora_s42"])),
            ]:
                rks = []
                for mid, g in sub_k.groupby("molecule_id", sort=False):
                    sc = np.where(np.isfinite(fn(g)), fn(g), -1e9)
                    o = np.argsort(-sc, kind="mergesort")
                    pos = np.where(g["is_truth"].to_numpy()[o] == 1)[0]
                    rks.append(int(pos[0] + 1) if len(pos) else 999)
                a = np.asarray(rks)
                print(
                    f"    {mname:42s} | MRR25={np.mean(np.where(a<=25,1/a,0)):.4f} "
                    f"R@1={np.mean(a==1):.3f} R@5={np.mean(a<=5):.3f} R@8={np.mean(a<=8):.3f} R@25={np.mean(a<=25):.3f}",
                    flush=True,
                )


def main() -> None:
    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_fr = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=None)
    b_s42 = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=CKPT_SEED42)
    b_cd = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=CKPT_COLD)
    if "--part2-only" not in sys.argv:
        eval_np250_cold_decoy(device, b_cd)
    eval_class3_vt0(device, b_fr, b_s42, b_cd)
    print(f"\nALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
