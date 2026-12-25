#!/usr/bin/env python3
"""Stage-1 Pre-Registered Evaluation of Mined Treasures (T1, T2, T3, T4) on Triple-Zero-Leakage CV5.0 (n=1,097).

Tests every Codex Round-1 pre-registered hypothesis & null control with 5-fold Murcko GroupKFold OOF
+ 10,000 Murcko-clustered bootstrap:
  - T3: Pure-physics bond cleavage + spectral coverage (MAGMa-v2, MetFrag-lite 0.005 Da, SpecCov -> P_t3)
  - T1: MS2Analyzer-32 + Plant-NP Isobars x RDKit SMARTS (Agreement A_t1, Diagnostic Contradiction R_t1)
  - T2: Chemistry Plugin ESI Polarity x Acid/Base Ionizability (I_t2)
  - T4: `swx7ppj` Multi-Spectrum Acquisition-Condition Adjudication (E1) on Top-2 same-formula pairs
  - Mandatory Null Controls:
      * Matched-spectrum shuffle (preserves precursor_mz, polarity, adduct, CE bin; swaps fragment peaks
        from another query of similar precursor mass, 3 seeds averaged) for T3, T1, T4!
      * Polarity-label permutation (swaps (z_neg, z_pos) across queries, 3 seeds averaged) for T2!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
Caches computed physics & 2xS31 CV5.0 scores to `experiments/treasure_hunt_eval_1208/` for instant re-analysis.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_cv50_ultra_lean_poe import cluster_boot_ci, make_murcko_folds, znorm
from scripts.eval_s31_2seed_ensemble import load_s31_ckpt, score_cv50_model
from scripts.eval_s31_4gates_and_0531_panels import fit_listnet_ridge
from scripts.train_s31_native_slate import POOL_DIR, S31SlateStore, set_strict_fp32
from src.ms_physics_treasures import (
    CandidatePhysicsCache,
    adjudicate_pair_e1,
    normalize_spectrum_dict,
    score_query_physics,
)
from src.s20_xphys_physics import ID_TO_ADDUCT

CV50_DIR = ROOT / "experiments/cv50_ruler"
OUT_DIR = ROOT / "experiments/treasure_hunt_eval_1208"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_cv50_raw_specs(store: S31SlateStore, item: dict[str, Any], max_specs: int = 12) -> list[dict[str, Any]]:
    """Extract ALL (up to max_specs diverse) normalized spectrum dicts for a CV5.0 item."""
    # Use full sids available for this molecule from store (store.cv50_items already selected up to 4 diverse;
    # let's ALSO check if we can gather up to 12 diverse sids from store.real_sids_s / sp_mol for richer E1!).
    sids = item["sids"]
    out = []
    for sid in sids[:max_specs]:
        L = int(store.sp_len[sid])
        if L <= 0:
            continue
        mz = np.asarray(store.peaks_mz[sid, :L], dtype=np.float64)
        it = np.asarray(store.peaks_it[sid, :L], dtype=np.float64)
        prec = float(store.prec_mz[sid])
        aid = int(store.sp_aid[sid])
        adduct = ID_TO_ADDUCT[aid] if 0 <= aid < len(ID_TO_ADDUCT) else "[M+H]+"
        m_row = store.meta[sid]
        pol = 1 if float(m_row[7]) >= 0.0 else -1
        ce = float(m_row[2]) * 100.0
        out.append({
            "ms2_mzs": mz,
            "ms2_normalized_intensities": it,
            "precursor_mz": prec,
            "adduct": adduct,
            "pol": pol,
            "ionization_mode": "positive" if pol >= 0 else "negative",
            "collision_energy_ev": ce,
        })
    return out


def build_full_cv50_specs(store: S31SlateStore) -> list[list[dict[str, Any]]]:
    """Gather ALL non-e180 (or all if e180-only) spectra per CV5.0 molecule directly from store."""
    # Map mol_idx -> all sids in store
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    # S31SlateStore stores mol_idx per cv50 item? Let's check keys on item[0]
    has_mi = "mol_idx" in store.cv50_items[0]
    if not has_mi:
        return [extract_cv50_raw_specs(store, it, max_specs=12) for it in store.cv50_items]

    target_mis = {int(it["mol_idx"]) for it in store.cv50_items}
    mi_to_sids: dict[int, list[int]] = {m: [] for m in target_mis}
    # Fast vectorized lookup over store.sp_mol
    sp_mol = store.sp_mol
    mask = np.isin(sp_mol, list(target_mis))
    for sid in np.flatnonzero(mask).tolist():
        mi_to_sids[int(sp_mol[sid])].append(int(sid))

    all_specs = []
    for it in store.cv50_items:
        mi = int(it["mol_idx"])
        sids_all = mi_to_sids.get(mi, it["sids"])
        if not it.get("e180_only", False):
            non_e = [s for s in sids_all if int(store.sp_lib[s]) != 1]
            use_sids = non_e if non_e else sids_all
        else:
            use_sids = sids_all
        sp_list = []
        for sid in use_sids:
            L = int(store.sp_len[sid])
            if L <= 0:
                continue
            m_row = store.meta[sid]
            aid = int(store.sp_aid[sid])
            adduct = ID_TO_ADDUCT[aid] if 0 <= aid < len(ID_TO_ADDUCT) else "[M+H]+"
            pol = 1 if float(m_row[7]) >= 0.0 else -1
            sp_list.append({
                "ms2_mzs": np.asarray(store.peaks_mz[sid, :L], dtype=np.float64),
                "ms2_normalized_intensities": np.asarray(store.peaks_it[sid, :L], dtype=np.float64),
                "precursor_mz": float(store.prec_mz[sid]),
                "adduct": adduct,
                "pol": pol,
                "ionization_mode": "positive" if pol >= 0 else "negative",
                "collision_energy_ev": float(m_row[2]) * 100.0,
            })
        all_specs.append(sp_list)
    return all_specs


def make_matched_shuffled_specs(
    all_specs: list[list[dict[str, Any]]],
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Matched-spectrum shuffle (Codex Round-1): preserves precursor_mz, polarity, adduct, CE bin,
    swapping ONLY fragment (ms2_mzs, ms2_normalized_intensities) from another query of similar
    median precursor mass (within ±40 queries in mass-sorted order, strictly donor != query).
    """
    n = len(all_specs)
    med_prec = np.array(
        [float(np.median([s["precursor_mz"] for s in sps])) if sps else 0.0 for sps in all_specs],
        dtype=np.float64,
    )
    order = np.argsort(med_prec, kind="stable")
    inv_pos = np.empty(n, dtype=np.int64)
    inv_pos[order] = np.arange(n)

    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        sps = all_specs[i]
        if not sps:
            out.append([])
            continue
        pos = int(inv_pos[i])
        lo = max(0, pos - 40)
        hi = min(n, pos + 41)
        cand_pos = [p for p in range(lo, hi) if p != pos and len(all_specs[int(order[p])]) > 0]
        donor_idx = int(order[cand_pos[int(rng.integers(0, len(cand_pos)))]])
        donor_sps = all_specs[donor_idx]
        shuf_sps = []
        for j, sp in enumerate(sps):
            dsp = donor_sps[j % len(donor_sps)]
            # Preserve query's EXACT precursor_mz, adduct, pol, ionization_mode, CE; swap ONLY peaks!
            shuf_sps.append({
                "ms2_mzs": dsp["ms2_mzs"],
                "ms2_normalized_intensities": dsp["ms2_normalized_intensities"],
                "precursor_mz": sp["precursor_mz"],
                "adduct": sp["adduct"],
                "pol": sp["pol"],
                "ionization_mode": sp["ionization_mode"],
                "collision_energy_ev": sp["collision_energy_ev"],
            })
        out.append(shuf_sps)
    return out


def eval_5fold_oof(
    records: list[dict[str, Any]],
    feat_fn,
    lam: np.ndarray,
    anchor: np.ndarray,
    *,
    nonneg: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[float], list[np.ndarray]]:
    oof_rr = np.zeros(len(records), dtype=np.float64)
    oof_sf_rr = []
    oof_scores: list[np.ndarray] = [None] * len(records)  # type: ignore
    ws = []
    for f in range(5):
        tr_X = [feat_fn(r) for r in records if r["fold"] != f]
        tr_t = [r["t_idx"] for r in records if r["fold"] != f]
        w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anchor, nonneg=nonneg)
        ws.append(w.tolist())
        for i, r in enumerate(records):
            if r["fold"] != f:
                continue
            sc = feat_fn(r) @ w
            oof_scores[i] = sc
            t = r["t_idx"]
            if t >= 0:
                oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == t)[0]) + 1)
                if int(r["sf_mask"].sum()) >= 2:
                    sf_m = r["sf_mask"]
                    l_sf = np.zeros(len(sc), dtype=np.int64)
                    l_sf[t] = 1
                    oof_sf_rr.append(
                        1.0 / (int(np.flatnonzero(l_sf[sf_m][np.argsort(-sc[sf_m], kind="mergesort")] == 1)[0]) + 1)
                    )
    return oof_rr, np.asarray(oof_sf_rr, dtype=np.float64), np.mean(ws, axis=0).tolist(), oof_scores


def fold_deltas(rr_new: np.ndarray, rr_base: np.ndarray, folds: list[int]) -> list[float]:
    out = []
    f_arr = np.asarray(folds)
    for f in range(5):
        m = f_arr == f
        out.append(round(float((rr_new[m] - rr_base[m]).mean()), 5))
    return out


def eval_e1_on_scores(
    records: list[dict[str, Any]],
    base_scores: list[np.ndarray],
    phys_list: list[dict[str, Any]],
    *,
    mode: str = "e1_only",
    min_groups: int = 2,
    win_frac: float = 2.0 / 3.0,
) -> dict[str, Any]:
    """Run T4 E1 condition-voting Top-1 <-> Top-2 adjudication on same-formula top-2 pairs."""
    rr_before = np.zeros(len(records), dtype=np.float64)
    rr_after = np.zeros(len(records), dtype=np.float64)
    n_eligible = 0
    n_swaps = 0
    n_wins = 0
    n_losses = 0
    n_neutral = 0

    for i, (r, sc, ph) in enumerate(zip(records, base_scores, phys_list)):
        ord0 = np.argsort(-sc, kind="mergesort").tolist()
        t = r["t_idx"]
        rb = (1.0 / (ord0.index(t) + 1)) if (t >= 0 and t in ord0) else 0.0
        rr_before[i] = rb
        ord1 = list(ord0)

        if len(ord0) >= 2 and r["formulas"][ord0[0]] == r["formulas"][ord0[1]]:
            a, b = ord0[0], ord0[1]
            vote = adjudicate_pair_e1(ph["cond_P"], a, b, min_groups=min_groups, win_frac=win_frac)
            if vote["n_groups"] >= min_groups:
                n_eligible += 1
            dP = float(ph["P_t3"][b] - ph["P_t3"][a])
            dA = float(ph["A_t1"][b] - ph["A_t1"][a])
            dR = float(ph["R_t1"][b] - ph["R_t1"][a])
            dI = float(ph["I_t2"][b] - ph["I_t2"][a])

            fire = False
            if mode == "e1_only":
                fire = vote["passed_b"]
            elif mode == "e1_plus_t1_veto":
                fire = vote["passed_b"] and (dR <= 1e-9)
            elif mode == "e1_full_codex_gate":
                fire = vote["passed_b"] and (dP > 0.0) and (dA > 0.0) and (dR <= 1e-9) and (dI >= -1e-9)
            elif mode == "e1_soft_t1_t2":
                fire = vote["passed_b"] and (dP > 0.0) and (dA >= -1e-9) and (dR <= 1e-9) and (dI >= -1e-9)

            if fire:
                ord1[0], ord1[1] = ord1[1], ord1[0]
                n_swaps += 1
                if t == b:
                    n_wins += 1
                elif t == a:
                    n_losses += 1
                else:
                    n_neutral += 1

        ra = (1.0 / (ord1.index(t) + 1)) if (t >= 0 and t in ord1) else 0.0
        rr_after[i] = ra

    clusters = [r["scaf"] for r in records]
    boot = cluster_boot_ci(rr_after - rr_before, clusters)
    prec = (n_wins / n_swaps) if n_swaps > 0 else 0.0
    decided = n_wins + n_losses
    dec_prec = (n_wins / decided) if decided > 0 else 0.0
    return {
        "mode": mode,
        "n_eligible": n_eligible,
        "n_swaps": n_swaps,
        "wins": n_wins,
        "losses": n_losses,
        "neutral": n_neutral,
        "new_top1_prec": round(prec, 4),
        "decided_prec": round(dec_prec, 4),
        "mrr_before": round(float(rr_before.mean()), 5),
        "mrr_after": round(float(rr_after.mean()), 5),
        "delta_boot": boot,
        "fold_deltas": fold_deltas(rr_after, rr_before, [r["fold"] for r in records]),
    }


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest.json SHA changed!"
    set_strict_fp32(42)

    print("[1/5] Loading S31SlateStore (CV5.0 n=1,097)...", flush=True)
    store = S31SlateStore(tier="S")
    pool_smiles = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["smiles"])["smiles"].astype(str).to_numpy()
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))

    # Score or load cached 2xS31 CV5.0 predictions
    s31_cache_pkl = OUT_DIR / "cv50_2xs31_cache.pkl"
    if s31_cache_pkl.is_file():
        s31_data = pickle.loads(s31_cache_pkl.read_bytes())
        s1_list, s2_list = s31_data["s42"], s31_data["s1337"]
        print(f"[Cache hit] {s31_cache_pkl}", flush=True)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        m1, _ = load_s31_ckpt(ROOT / "experiments/s31_native/train_tierS_s42/latest.pt", device)
        m2, _ = load_s31_ckpt(ROOT / "experiments/s31_native/train_tierS_s1337/latest.pt", device)
        s1_list = score_cv50_model(store, m1, device)
        s2_list = score_cv50_model(store, m2, device)
        s31_cache_pkl.write_bytes(pickle.dumps({"s42": s1_list, "s1337": s2_list}))
        del m1, m2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[Scored 2xS31 on CV5.0 in {time.time()-t0:.1f}s]", flush=True)

    # Extract full spectra per CV5.0 molecule
    print("[2/5] Extracting CV5.0 spectra & scoring T1/T2/T3/T4 (real + matched-shuffled nulls)...", flush=True)
    all_specs = build_full_cv50_specs(store)
    n_q = len(store.cv50_items)
    n_conds_arr = []
    for sps in all_specs:
        cs = {normalize_spectrum_dict(sp)["cond"] for sp in sps if normalize_spectrum_dict(sp) is not None}
        n_conds_arr.append(len(cs))
    print(
        f"  CV5.0 n={n_q}, median_specs={np.median([len(x) for x in all_specs]):.1f}, "
        f">=2_conds={sum(c>=2 for c in n_conds_arr)} ({100*np.mean([c>=2 for c in n_conds_arr]):.1f}%)",
        flush=True,
    )

    phys_cache_pkl = OUT_DIR / "cv50_physics_treasures_cache.pkl"
    if phys_cache_pkl.is_file():
        cached = pickle.loads(phys_cache_pkl.read_bytes())
        phys_real = cached["real"]
        phys_shuf_seeds = cached["shuf_seeds"]
        phys_polperm_seeds = cached["polperm_seeds"]
        print(f"[Cache hit] {phys_cache_pkl}", flush=True)
    else:
        t_p = time.time()
        cand_cache = CandidatePhysicsCache()
        phys_real = []
        for idx, (it, sps) in enumerate(zip(store.cv50_items, all_specs)):
            pis = it["cand_pis"]
            smis = [str(pool_smiles[pi]) for pi in pis]
            fms = [str(store.pool_formula[pi]) for pi in pis]
            phys_real.append(score_query_physics(smis, fms, sps, cand_cache, max_specs=12))
            if (idx + 1) % 250 == 0 or (idx + 1) == n_q:
                print(
                    f"  [Real physics] {idx+1}/{n_q} ({time.time()-t_p:.1f}s, unique_smis={len(cand_cache._magma)})",
                    flush=True,
                )

        # Matched-spectrum shuffle nulls (3 seeds, reuses exact cand_cache -> blazing fast!)
        phys_shuf_seeds = []
        for s_seed in (101, 202, 303):
            t_s = time.time()
            shuf_specs = make_matched_shuffled_specs(all_specs, seed=s_seed)
            shuf_res = []
            for it, sps in zip(store.cv50_items, shuf_specs):
                pis = it["cand_pis"]
                smis = [str(pool_smiles[pi]) for pi in pis]
                fms = [str(store.pool_formula[pi]) for pi in pis]
                shuf_res.append(score_query_physics(smis, fms, sps, cand_cache, max_specs=12))
            phys_shuf_seeds.append(shuf_res)
            print(f"  [Matched-shuffle seed={s_seed}] done in {time.time()-t_s:.1f}s", flush=True)

        # Polarity-label permutation nulls for T2 (3 seeds)
        # Extract true query (z_neg, z_pos) condition-balanced fracs
        true_pol_fracs = []
        for ph in phys_real:
            cps = [ck[0] for ck in ph["cond_P"].keys()]
            zn = sum(1 for p in cps if p == "neg") / max(len(cps), 1)
            zp = sum(1 for p in cps if p == "pos") / max(len(cps), 1)
            true_pol_fracs.append((zn, zp))

        phys_polperm_seeds = []
        for p_seed in (404, 505, 606):
            rng = np.random.default_rng(p_seed)
            perm = rng.permutation(n_q)
            perm_I = []
            for i, it in enumerate(store.cv50_items):
                pis = it["cand_pis"]
                smis = [str(pool_smiles[pi]) for pi in pis]
                fms = [str(store.pool_formula[pi]) for pi in pis]
                zn, zp = true_pol_fracs[int(perm[i])]
                ab = [cand_cache.get_esi_ab(s) for s in smis]
                I_raw = np.array([zn * math.log1p(a) + zp * math.log1p(b) for a, b in ab], dtype=np.float64)
                # Center within formula
                I_c = np.zeros(len(smis), dtype=np.float64)
                by_f: dict[str, list[int]] = {}
                for j, fm in enumerate(fms):
                    by_f.setdefault(fm, []).append(j)
                for idxs in by_f.values():
                    if len(idxs) >= 2:
                        mu = float(np.mean(I_raw[idxs]))
                        for j in idxs:
                            I_c[j] = float(I_raw[j] - mu)
                perm_I.append(I_c)
            phys_polperm_seeds.append(perm_I)

        phys_cache_pkl.write_bytes(
            pickle.dumps(
                {"real": phys_real, "shuf_seeds": phys_shuf_seeds, "polperm_seeds": phys_polperm_seeds}
            )
        )
        print(f"[Saved physics cache -> {phys_cache_pkl}]", flush=True)

    # Build unified CV5.0 evaluation records
    print("[3/5] Running standalone & 5-fold Murcko OOF incremental evaluations...", flush=True)
    records = []
    for i, (it, s1, s2, ph) in enumerate(zip(store.cv50_items, s1_list, s2_list, phys_real)):
        pis = it["cand_pis"]
        smis = [str(pool_smiles[pi]) for pi in pis]
        fms = [str(store.pool_formula[pi]) for pi in pis]
        lbl = it["labels"]
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        t_fm = fms[t_idx] if t_idx >= 0 else ""
        sf_mask = np.array([fm == t_fm for fm in fms], dtype=bool) if t_idx >= 0 else np.zeros(len(pis), dtype=bool)
        se = 0.5 * (znorm(s1) + znorm(s2))
        records.append({
            "mid": it["molecule_id"],
            "fold": mid_to_fold[it["molecule_id"]],
            "scaf": mid_to_scaf[it["molecule_id"]],
            "polarity": it["polarity"],
            "formulas": fms,
            "t_idx": t_idx,
            "sf_mask": sf_mask,
            "z_f0": znorm(it["fpnet_ll"]),
            "z_d2": znorm(it["d2_ll"]),
            "z_dnx": znorm(it["dnx_ll"]),
            "z_2xs31": znorm(se),
            "P_t3": ph["P_t3"] - 0.5,        # centered at 0
            "P_magma": ph["P_magma"] - 0.5,
            "P_metfrag": ph["P_metfrag"] - 0.5,
            "P_cov": ph["P_cov"] - 0.5,
            "A_t1": ph["A_t1"],
            "negR_t1": -ph["R_t1"],
            "AR_t1": ph["A_t1"] - ph["R_t1"],
            "I_t2": ph["I_t2"],
            "z_Pt3": znorm(ph["P_t3"]),
            "z_At1": znorm(ph["A_t1"]),
            "z_negRt1": znorm(-ph["R_t1"]),
            "z_ARt1": znorm(ph["A_t1"] - ph["R_t1"]),
            "z_It2": znorm(ph["I_t2"]),
            "shuf_Pt3": [znorm(phys_shuf_seeds[k][i]["P_t3"]) for k in range(3)],
            "shuf_ARt1": [znorm(phys_shuf_seeds[k][i]["A_t1"] - phys_shuf_seeds[k][i]["R_t1"]) for k in range(3)],
            "shuf_At1": [znorm(phys_shuf_seeds[k][i]["A_t1"]) for k in range(3)],
            "shuf_negRt1": [znorm(-phys_shuf_seeds[k][i]["R_t1"]) for k in range(3)],
            "polperm_It2": [znorm(phys_polperm_seeds[k][i]) for k in range(3)],
        })

    clusters = [r["scaf"] for r in records]
    folds = [r["fold"] for r in records]

    # --- A. Standalone within-SF MRR@25 (since all features are strictly within-formula!) ---
    def standalone_sf_mrr(arr_fn) -> float:
        vals = []
        for r in records:
            t = r["t_idx"]
            if t >= 0 and int(r["sf_mask"].sum()) >= 2:
                sf_m = r["sf_mask"]
                sc = arr_fn(r)[sf_m]
                l_sf = np.zeros(len(r["formulas"]), dtype=np.int64)
                l_sf[t] = 1
                ord_s = np.argsort(-sc, kind="mergesort")
                vals.append(1.0 / (int(np.flatnonzero(l_sf[sf_m][ord_s] == 1)[0]) + 1))
        return round(float(np.mean(vals)), 5)

    standalone_sf = {
        "n_sf": sum(1 for r in records if r["t_idx"] >= 0 and int(r["sf_mask"].sum()) >= 2),
        "P_t3_real": standalone_sf_mrr(lambda r: r["P_t3"]),
        "P_t3_shuf_mean": round(float(np.mean([standalone_sf_mrr(lambda r, k=k: r["shuf_Pt3"][k]) for k in range(3)])), 5),
        "P_magma_real": standalone_sf_mrr(lambda r: r["P_magma"]),
        "P_metfrag_real": standalone_sf_mrr(lambda r: r["P_metfrag"]),
        "P_cov_real": standalone_sf_mrr(lambda r: r["P_cov"]),
        "A_t1_real": standalone_sf_mrr(lambda r: r["A_t1"]),
        "negR_t1_real": standalone_sf_mrr(lambda r: r["negR_t1"]),
        "AR_t1_real": standalone_sf_mrr(lambda r: r["AR_t1"]),
        "AR_t1_shuf_mean": round(float(np.mean([standalone_sf_mrr(lambda r, k=k: r["shuf_ARt1"][k]) for k in range(3)])), 5),
        "I_t2_real": standalone_sf_mrr(lambda r: r["I_t2"]),
        "I_t2_polperm_mean": round(float(np.mean([standalone_sf_mrr(lambda r, k=k: r["polperm_It2"][k]) for k in range(3)])), 5),
        "2xS31_ref": standalone_sf_mrr(lambda r: r["z_2xs31"]),
    }
    print("\n=== A. STANDALONE WITHIN-FORMULA (SF_ONLY n=%d) MRR@25 ===" % standalone_sf["n_sf"])
    print(json.dumps(standalone_sf, indent=2), flush=True)

    # --- B. 5-Fold Murcko OOF Incremental Tests over Mono AND over Mono+2xS31 ---
    rr_mono, sf_mono, w_mono, sc_mono = eval_5fold_oof(
        records, lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"]], axis=1),
        lam=np.array([0.05] * 3), anchor=np.array([0.5, 1.0, 1.0]),
    )
    rr_2x, sf_2x, w_2x, sc_2x = eval_5fold_oof(
        records, lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_2xs31"]], axis=1),
        lam=np.array([0.05] * 4), anchor=np.array([0.5, 1.0, 1.0, 0.0]),
    )

    def run_inc_suite(base_name: str, base_feats, base_lam, base_anc, rr_base, sf_base):
        suite = {}
        tests = [
            ("T3_Pt3", lambda r: base_feats(r) + [r["z_Pt3"]], [0.2], [0.0]),
            ("T3_Magma", lambda r: base_feats(r) + [znorm(r["P_magma"])], [0.2], [0.0]),
            ("T3_MetFrag", lambda r: base_feats(r) + [znorm(r["P_metfrag"])], [0.2], [0.0]),
            ("T3_SpecCov", lambda r: base_feats(r) + [znorm(r["P_cov"])], [0.2], [0.0]),
            ("T1_A_only", lambda r: base_feats(r) + [r["z_At1"]], [0.2], [0.0]),
            ("T1_negR_only", lambda r: base_feats(r) + [r["z_negRt1"]], [0.2], [0.0]),
            ("T1_A_and_negR", lambda r: base_feats(r) + [r["z_At1"], r["z_negRt1"]], [0.2, 0.2], [0.0, 0.0]),
            ("T1_AR_comb", lambda r: base_feats(r) + [r["z_ARt1"]], [0.2], [0.0]),
            ("T2_ESI_I", lambda r: base_feats(r) + [r["z_It2"]], [0.2], [0.0]),
            ("T3_plus_T1", lambda r: base_feats(r) + [r["z_Pt3"], r["z_At1"], r["z_negRt1"]], [0.2, 0.2, 0.2], [0.0, 0.0, 0.0]),
            ("T3_plus_T1_plus_T2", lambda r: base_feats(r) + [r["z_Pt3"], r["z_At1"], r["z_negRt1"], r["z_It2"]], [0.2]*4, [0.0]*4),
        ]
        print(f"\n=== B. 5-FOLD MURCKO OOF INCREMENTAL OVER {base_name} (MRR25={rr_base.mean():.5f}, SF={sf_base.mean():.5f}) ===")
        print(f"{'Arm':22s} | {'MRR25':>7s} | {'ΔMRR':>8s} | {'95% CI':>19s} | {'p>0':>6s} | {'ΔSF':>8s} | {'Folds+':>6s} | {'w_new'}")
        print("-" * 108)
        for name, fn, xl, xa in tests:
            rr, sf, w, _ = eval_5fold_oof(
                records,
                lambda r, fn=fn: np.stack(fn(r), axis=1),
                lam=np.array(base_lam + xl, dtype=np.float64),
                anchor=np.array(base_anc + xa, dtype=np.float64),
            )
            boot = cluster_boot_ci(rr - rr_base, clusters)
            fds = fold_deltas(rr, rr_base, folds)
            pos_f = sum(1 for d in fds if d > 0)
            dsf = round(float(sf.mean() - sf_base.mean()), 5)
            pol_d = {}
            for pn in ("pos_only", "dual", "neg_only"):
                ix = [j for j, r in enumerate(records) if r["polarity"] == pn]
                if ix:
                    pol_d[pn] = round(float((rr[ix] - rr_base[ix]).mean()), 5)
            w_new = [round(x, 4) for x in w[len(base_lam):]]
            suite[name] = {
                "mrr25": round(float(rr.mean()), 5),
                "boot": boot,
                "sf_mrr": round(float(sf.mean()), 5),
                "d_sf": dsf,
                "fold_deltas": fds,
                "pos_folds": pos_f,
                "pol_deltas": pol_d,
                "w_new": w_new,
            }
            print(
                f"{name:22s} | {rr.mean():.5f} | {boot['mean']:+8.5f} | [{boot['ci_lo_95']:+.5f},{boot['ci_hi_95']:+.5f}] | "
                f"{boot['p_gt_0']:6.4f} | {dsf:+8.5f} | {pos_f}/5    | {w_new}"
            )

        # Matched-shuffle & polarity-perm null checks for T3, T1, T2
        nulls = {}
        for ntag, getter in [
            ("T3_Pt3_SHUF", lambda r, k: r["shuf_Pt3"][k]),
            ("T1_AR_SHUF", lambda r, k: r["shuf_ARt1"][k]),
            ("T2_ESI_POLPERM", lambda r, k: r["polperm_It2"][k]),
        ]:
            ds = []
            for k in range(3):
                rr_n, _, _, _ = eval_5fold_oof(
                    records,
                    lambda r, k=k, g=getter: np.stack(base_feats(r) + [g(r, k)], axis=1),
                    lam=np.array(base_lam + [0.2], dtype=np.float64),
                    anchor=np.array(base_anc + [0.0], dtype=np.float64),
                )
                ds.append(float((rr_n - rr_base).mean()))
            nulls[ntag] = {"mean_delta": round(float(np.mean(ds)), 5), "per_seed": [round(x, 5) for x in ds]}
        print("  NULL CONTROLS:", json.dumps(nulls))
        suite["null_controls"] = nulls
        return suite

    inc_mono = run_inc_suite(
        "Mono", lambda r: [r["z_f0"], r["z_d2"], r["z_dnx"]], [0.05] * 3, [0.5, 1.0, 1.0], rr_mono, sf_mono
    )
    inc_2x = run_inc_suite(
        "Mono+2xS31", lambda r: [r["z_f0"], r["z_d2"], r["z_dnx"], r["z_2xs31"]], [0.05] * 4, [0.5, 1.0, 1.0, 0.0], rr_2x, sf_2x
    )

    # --- C. T4 (E1) Acquisition-Condition Adjudication on CV5.0 ---
    print("\n=== C. T4 (swx7ppj E1) ACQUISITION-CONDITION ADJUDICATION ON CV5.0 (Top-1 vs Top-2 SF) ===")
    e1_res = {}
    for bname, bsc in [("Mono", sc_mono), ("Mono+2xS31", sc_2x)]:
        e1_res[bname] = {}
        for mode in ("e1_only", "e1_plus_t1_veto", "e1_soft_t1_t2", "e1_full_codex_gate"):
            res = eval_e1_on_scores(records, bsc, phys_real, mode=mode)
            e1_res[bname][mode] = res
            print(
                f"  [{bname:10s}] {mode:20s}: swaps={res['n_swaps']:3d} ({res['wins']:2d}W/{res['losses']:2d}L/{res['neutral']:2d}N) "
                f"prec={res['new_top1_prec']:.3f} dec_prec={res['decided_prec']:.3f} "
                f"ΔMRR={res['delta_boot']['mean']:+.5f} CI=[{res['delta_boot']['ci_lo_95']:+.5f},{res['delta_boot']['ci_hi_95']:+.5f}]"
            )
        # Shuffled null for E1
        sh_ds = []
        for k in range(3):
            sr = eval_e1_on_scores(records, bsc, phys_shuf_seeds[k], mode="e1_only")
            sh_ds.append(sr["delta_boot"]["mean"])
        e1_res[bname]["e1_only_SHUF"] = {"mean_delta": round(float(np.mean(sh_ds)), 5), "per_seed": sh_ds}
        print(f"  [{bname:10s}] e1_only_SHUF        : mean ΔMRR={np.mean(sh_ds):+.5f} ({sh_ds})")

    # Verify manifest untouched
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest.json SHA changed!"

    report = {
        "n_cv50": n_q,
        "standalone_sf": standalone_sf,
        "base_mrr25": {"mono": round(float(rr_mono.mean()), 5), "mono_2xs31": round(float(rr_2x.mean()), 5)},
        "incremental_over_mono": inc_mono,
        "incremental_over_mono_2xs31": inc_2x,
        "e1_adjudication": e1_res,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json = OUT_DIR / "cv50_treasures_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} in {report['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
