#!/usr/bin/env python3
"""Codex Bet-1 Fixed-Universe Top-100 PubChem Rescoring Benchmark on Real Enveda timsTOF Natural Products (`NP250`).

Uses the 234 zero-overlap `enveda-np-examples` Enveda timsTOF natural products (`0` overlap with `FIORA-timsTOF`
train cache, and also reports the strict `0`-overlap `220/234` subset excluding the 14 mols in `wave5_165m` for FLARE!).
Scores `FPNet` Top-100 unique `scorer_key` PubChem candidates (from `pubchem_candidates.parquet` + 105M
`pubchem_tier__pc_smiles.npy`) with ZERO bio/popularity prior:
  - `FPNet` alone (V66AG current PubChem channel)
  - `FLARE-v1` + `FLARE-v2(120p)` (pure MS2)
  - `Frozen FIORA-OS v1.0.0` (`mean_ce` & general `unif_stepped_prob` across all CE steps)
  - `FIORA-timsTOF` Seed-42 (`mean_ce` & general `unif_stepped_prob`)
  - Combined pure-MS2 rescoring (`FPNet + FLARE + Frozen FIORA + FIORA-timsTOF`)

Reports Codex-required stats: `R@1`, `R@5`, `R@25`, `MRR@25`, `MRR@100`, net rescued truths (ranks 26-100 -> 1-25
minus displaced 1-25 -> 26-100), and polarity breakdown (`pos_only`, `dual`, `neg_only`)!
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
from mol_graph_cache import build_packed_graph_store
from scripts.eval_fiora_timstof_gates import (
    FIORA_ROOT,
    SITE_DIR,
    build_met_cache,
    parse_ce_steps,
    predict_probs_map,
    z_arr,
)
from wave5_runtime import _prepare_wave5_spec_tensors
from wave6_runtime import _score_rawpeak_flare_v2_5fold
from wave7_safe_residual import _score_rawpeak_flare_v1_ce_strat_5fold

NP_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
TRAIN_PARQUET = ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet"
OUT_DIR = ROOT / "experiments/bet1-np250-top100"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    panel = pd.read_parquet(NP_DIR / "panel.parquet")
    pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet")
    p_mols = set(panel["molecule"].astype(str))

    # Strict zero-overlap audit
    train_iks_fiora = set(pd.read_parquet(ROOT / "experiments/fiora-timstof/cache_single_ce_v1/train_specs.parquet")["inchikey14"].astype(str))
    meta_w5 = pd.read_parquet(ROOT / "data/wave5_165m/meta.parquet", columns=["inchikey14", "ingest_lib"])
    w5_enp_iks = set(meta_w5.loc[meta_w5["ingest_lib"] == "enveda-np-examples", "inchikey14"].astype(str))
    assert len(p_mols & train_iks_fiora) == 0, "FIORA-timsTOF overlap with NP250!"

    # Load ONLY real Enveda timsTOF `enveda-np-examples` spectra from train.parquet!
    tr = pd.read_parquet(TRAIN_PARQUET)
    enp = tr[(tr["inchikey14"].isin(p_mols)) & (tr["ingest_lib"] == "enveda-np-examples")].copy()
    enp["molecule_id"] = enp["inchikey14"].astype(str)
    enp_mols = set(enp["molecule_id"].unique())
    print(f"[NP250-TOP100] Real Enveda timsTOF enveda-np-examples: {len(enp)} spectra across {len(enp_mols)} mols (FIORA overlap=0, w5 overlap={len(enp_mols & w5_enp_iks)})", flush=True)

    # Extract FPNet Top-100 deduplicated `scorer_key` PubChem candidates per molecule + SMILES from 105M PubChem!
    pc_off = np.load(ASSETS / "pubchem_tier__pc_off.npy", mmap_mode="r")
    pc_smi = np.load(ASSETS / "pubchem_tier__pc_smiles.npy", mmap_mode="r")

    rows = []
    for mid, g in pc[pc["molecule"].astype(str).isin(enp_mols)].groupby("molecule", sort=True):
        g2 = g.sort_values("fpnet_score", ascending=False, kind="mergesort").drop_duplicates("scorer_key", keep="first").head(100)
        for rk, r in enumerate(g2.itertuples(index=False), 1):
            tr_i = int(r.tier_row)
            smi = bytes(pc_smi[int(pc_off[tr_i]) : int(pc_off[tr_i + 1])]).decode("ascii")
            rows.append(
                dict(
                    molecule_id=str(mid),
                    fpnet_rank=rk,
                    scorer_key=str(r.scorer_key),
                    smiles=smi,
                    fpnet_score=float(r.fpnet_score),
                    is_truth=int(bool(r.is_truth)),
                    log_substances=float(r.log_substances),
                    np_flags=int(r.np_flags),
                )
            )
    cand_df = pd.DataFrame(rows)
    # Polarity stratum per molecule
    pol_by_mid: dict[str, str] = {}
    for mid, g in enp.groupby("molecule_id", sort=False):
        modes = set(g["ionization_mode"].astype(str))
        if "positive" in modes and "negative" in modes:
            pol_by_mid[str(mid)] = "dual"
        elif "negative" in modes:
            pol_by_mid[str(mid)] = "neg_only"
        else:
            pol_by_mid[str(mid)] = "pos_only"
    cand_df["polarity"] = cand_df["molecule_id"].map(pol_by_mid)
    cand_df["w5_clean"] = ~cand_df["molecule_id"].isin(w5_enp_iks)
    print(f"[NP250-TOP100] Built candidate table: {len(cand_df)} rows across {cand_df['molecule_id'].nunique()} mols | truth in Top-100: {cand_df.groupby('molecule_id')['is_truth'].max().sum()}", flush=True)

    # 1. Score FLARE-v1 & FLARE-v2(120p) on all ~23K Top-100 PubChem candidates
    t_fl = time.time()
    u_smis = cand_df["smiles"].astype(str).unique().tolist()
    smi_to_i = {s: i for i, s in enumerate(u_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=8, chunk_size=512)
    spec_pack = _prepare_wave5_spec_tensors(enp)
    v1_dir = ROOT / "models/rawpeak_flare"
    v2_dir = ROOT / "datasets/casmi26-wave6-models"
    cand_df["fl1"] = _score_rawpeak_flare_v1_ce_strat_5fold(cand_df, spec_pack, gstore, row_si, v1_dir, device, max_specs_per_mol=8)
    cand_df["fl2"] = _score_rawpeak_flare_v2_5fold(cand_df, spec_pack, gstore, row_si, v2_dir, device, fold_aggregation="raw_mean", max_specs_per_mol=8)
    print(f"[NP250-TOP100] FLARE-v1 & FLARE-v2(120p) scored {len(cand_df)} pairs in {time.time()-t_fl:.1f}s", flush=True)

    # 2. Score Frozen FIORA-OS v1.0.0 AND FIORA-timsTOF Seed-42 on all ~23K Top-100 PubChem candidates!
    t_fi = time.time()
    specs_by_mid: dict[str, list[tuple[str, float, tuple[float, ...], np.ndarray, np.ndarray]]] = {}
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
    print(f"[NP250-TOP100] FIORA-eligible molecules: {len(specs_by_mid)}/{cand_df['molecule_id'].nunique()}", flush=True)

    ckpt_tims = ROOT / "experiments/fiora-timstof/pilot_seed42/best_fold1_state.pt"
    b_fr = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=None)
    b_tm = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=ckpt_tims)

    mcache = build_met_cache(u_smis, b_fr["params"], num_workers=8)
    jobs: set[tuple[str, str, float]] = set()
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        slist = specs_by_mid.get(str(mid), [])
        if not slist:
            continue
        conds: set[tuple[str, float]] = set()
        for ad, ev, steps, _, _ in slist:
            conds.add((ad, round(ev, 3)))
            for c in steps:
                conds.add((ad, round(c, 3)))
        for s in g["smiles"].astype(str).unique():
            if mcache.get(s) is not None:
                for ad, ce in conds:
                    jobs.add((s, ad, ce))
    jobs_list = sorted(jobs)
    print(f"[NP250-TOP100] Running {len(jobs_list)} unique FIORA (smi,adduct,ce) GPU jobs for frozen & timsTOF...", flush=True)
    p_fr = predict_probs_map(b_fr["model"], mcache, jobs_list, b_fr["Data"], b_fr["Batch"], str(device), batch_size=128)
    p_tm = predict_probs_map(b_tm["model"], mcache, jobs_list, b_tm["Data"], b_tm["Batch"], str(device), batch_size=128)

    def score_all_rows(pmap: dict, use_stepped: bool) -> np.ndarray:
        sim_c: dict[tuple[str, str, tuple[float, ...]], tuple[np.ndarray, np.ndarray]] = {}
        out = np.full(len(cand_df), np.nan, dtype=np.float64)
        for i, (mid, smi) in enumerate(zip(cand_df["molecule_id"], cand_df["smiles"])):
            slist = specs_by_mid.get(mid, [])
            ent = mcache.get(smi)
            if (not slist) or (ent is None):
                continue
            vs = []
            for ad, ev, steps, qmz, qit in slist:
                ks = steps if (use_stepped and len(steps) > 1) else (round(ev, 3),)
                ck = (smi, ad, ks)
                if ck not in sim_c:
                    if len(ks) == 1:
                        pr = pmap[(smi, ad, ks[0])]
                    else:
                        pr = sum(pmap[(smi, ad, c)] for c in ks) / float(len(ks))
                    sim_c[ck] = _decode_sim_spectrum(ent, pr, ad)
                vs.append(entropy_sim(qmz, qit, *sim_c[ck]))
            out[i] = float(np.mean(vs))
        return out

    cand_df["fiora_fr_mean"] = score_all_rows(p_fr, False)
    cand_df["fiora_fr_step"] = score_all_rows(p_fr, True)
    cand_df["fiora_tm_mean"] = score_all_rows(p_tm, False)
    cand_df["fiora_tm_step"] = score_all_rows(p_tm, True)
    cand_df["fiora_bl_step"] = 0.5 * cand_df["fiora_fr_step"] + 0.5 * cand_df["fiora_tm_step"]
    print(f"[NP250-TOP100] FIORA scoring done in {time.time()-t_fi:.1f}s", flush=True)

    cand_df.to_parquet(OUT_DIR / "np250_pubchem_top100_scores.parquet", index=False)

    # 3. Evaluate EXACT Codex Fixed-Universe Top-100 Rescoring Metrics (100% Zero Bio/Popularity Prior!)
    def evaluate_subset(sub_df: pd.DataFrame, title: str) -> None:
        print(f"\n==================== {title} (N={sub_df['molecule_id'].nunique()} mols) ====================", flush=True)
        # Baseline FPNet ranks
        base_rk: dict[str, int] = {}
        for mid, g in sub_df.groupby("molecule_id", sort=False):
            g = g.sort_values("fpnet_rank", ascending=True)
            pos = np.where(g["is_truth"].to_numpy() == 1)[0]
            base_rk[str(mid)] = int(pos[0] + 1) if len(pos) else 999

        methods = [
            ("FPNet alone (V66AG current)", lambda g: g["fpnet_score"].to_numpy(float)),
            ("FLARE-v1/v2(120p) alone", lambda g: 0.5 * z_arr(g["fl1"]) + 0.5 * z_arr(g["fl2"])),
            ("Frozen FIORA-OS (meanCE) alone", lambda g: g["fiora_fr_mean"].to_numpy(float)),
            ("Frozen FIORA-OS (stepped) alone", lambda g: g["fiora_fr_step"].to_numpy(float)),
            ("FIORA-timsTOF (meanCE) alone", lambda g: g["fiora_tm_mean"].to_numpy(float)),
            ("FIORA-timsTOF (stepped) alone", lambda g: g["fiora_tm_step"].to_numpy(float)),
            ("Blend50 FIORA (stepped) alone", lambda g: g["fiora_bl_step"].to_numpy(float)),
            ("FPNet + FLARE (0.50/0.50)", lambda g: 0.50 * z_arr(g["fpnet_score"]) + 0.25 * z_arr(g["fl1"]) + 0.25 * z_arr(g["fl2"])),
            ("FPNet + Frozen FIORA (0.50/0.50)", lambda g: 0.50 * z_arr(g["fpnet_score"]) + 0.50 * z_arr(g["fiora_fr_mean"])),
            ("FPNet + FIORA-timsTOF (0.50/0.50)", lambda g: 0.50 * z_arr(g["fpnet_score"]) + 0.50 * z_arr(g["fiora_tm_step"])),
            ("FPNet+FLARE+FrozenFIORA (PureMS2)", lambda g: 0.35 * z_arr(g["fpnet_score"]) + 0.20 * z_arr(g["fl1"]) + 0.20 * z_arr(g["fl2"]) + 0.25 * z_arr(g["fiora_fr_mean"])),
            ("FPNet+FLARE+FIORA-tims (PureMS2)", lambda g: 0.35 * z_arr(g["fpnet_score"]) + 0.20 * z_arr(g["fl1"]) + 0.20 * z_arr(g["fl2"]) + 0.25 * z_arr(g["fiora_tm_step"])),
            ("FPNet+FLARE+BothFIORA (PureMS2)", lambda g: 0.30 * z_arr(g["fpnet_score"]) + 0.175 * z_arr(g["fl1"]) + 0.175 * z_arr(g["fl2"]) + 0.15 * z_arr(g["fiora_fr_step"]) + 0.20 * z_arr(g["fiora_tm_step"])),
        ]
        for name, fn in methods:
            rks = []
            rescued_26_100 = 0
            displaced_1_25 = 0
            by_pol: dict[str, list[float]] = {}
            for mid, g in sub_df.groupby("molecule_id", sort=False):
                sc = np.asarray(fn(g), dtype=np.float64)
                sc_c = np.where(np.isfinite(sc), sc, -1e9)
                ord_i = np.argsort(-sc_c, kind="mergesort")
                pos = np.where(g["is_truth"].to_numpy()[ord_i] == 1)[0]
                rk = int(pos[0] + 1) if len(pos) else 999
                rks.append(rk)
                brk = base_rk[str(mid)]
                if 26 <= brk <= 100 and rk <= 25:
                    rescued_26_100 += 1
                if brk <= 25 and rk > 25:
                    displaced_1_25 += 1
                by_pol.setdefault(str(g["polarity"].iloc[0]), []).append(1.0 / rk if rk <= 25 else 0.0)
            a = np.asarray(rks)
            mrr25 = float(np.mean(np.where(a <= 25, 1.0 / a, 0.0)))
            mrr100 = float(np.mean(np.where(a <= 100, 1.0 / a, 0.0)))
            pol_s = " | ".join(f"{k}:{np.mean(v):.3f}" for k, v in sorted(by_pol.items()))
            print(
                f"  {name:35s} | MRR25={mrr25:.4f} R@1={np.mean(a<=1):.3f} R@5={np.mean(a<=5):.3f} "
                f"R@25={np.mean(a<=25):.3f} (net26->25={rescued_26_100-displaced_1_25:+3d}: +{rescued_26_100}/-{displaced_1_25}) | {pol_s}",
                flush=True,
            )

    evaluate_subset(cand_df, "ALL NP250 REAL ENVEDA timsTOF (0 FIORA overlap)")
    evaluate_subset(cand_df[cand_df["w5_clean"]], "STRICT ZERO-OVERLAP (0 FIORA & 0 FLARE overlap)")
    print(f"\nTotal elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
