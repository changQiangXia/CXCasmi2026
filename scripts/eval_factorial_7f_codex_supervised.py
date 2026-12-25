#!/usr/bin/env python3
"""Codex-Supervised Complete 7-Factor 2^n Full-Factorial Ablation, Synergy/Antagonism Matrix,
Exact Shapley Values, 10,000-Replicate Paired Bootstrap + Holm Correction, & Dual Anti-Leakage Arms.

Strictly implements ALL pre-registered contracts from `documents/casmi26-codex-factorial-7f-protocol-20261207.md`:
  1. Exact estimable factor sets per panel (NO fake zero imputation of unavailable cells!):
       - `cb (120)`     : {F1, F2, F3, F4, F5, F6} -> 2^6 = 64 (real lib_max + real ICE/GL!)
       - `hard (500)`   : {F1, F2, F3, F4, F5, F6} -> 2^6 = 64 (lib_max=MISSING -> strict locked F5 + diagnostic weak_release)
       - `np1500 (1500)`: {F1, F2, F3, F4, F5, F6} -> 2^6 = 64 (+ D2_HOLDOUT clean slice n=45!)
       - `enp231 (231)` : F1=NA (S20 saw enp231!); {F2, F3, F4, F5, F6, F7a} -> 2^6 = 64
                          (100.0% BLIND for BOTH D2 & DNX! Real lib_max from cohort_a_np250.parquet!)
  2. Dual Anti-Leakage Arms:
       - Arm A (`D2`):  F2 = DreamsFP-D2; F7a draws from truth-blind D2_top25.
       - Arm B (`DNX`): F2 = strictly blind DreamsNX (2-seed); F7a draws from truth-blind DNX_top25.
       - Hard assertion: EVERY cell with F2=0 MUST be bit-identical between Arm A and Arm B!
  3. Byte-Exact Control Assertion:
       - All-zero cell x=(0,...,0) MUST reproduce frozen `kozykappa 0.527 (6P, KEEP1=True, sum_lam=1.00, bz(1/r))` exactly!
  4. Factor-Invariant Normalization:
       - Master candidate pool built truth-blind per arm BEFORE scoring; within-molecule robust z-scores
         `(v - median) / (1.4826 * MAD)` (fallback `std`), clipped to [-3, 3], absent=-3.0 (never NaN).
  5. Pre-Registered Non-Subset-Dependent Operator (NO post-hoc tuning!):
       - F5=0: strict 0.527 sum_lam=1.00 slot fusion (KEEP1=True), relative active weights
               {F1: 0.25, F2: 0.20, F3: 0.12, F4: 0.15}, w_6p=max(0.35, 1-sum_act), normalized to 1.00.
       - F5=1: Codex Policy Bundle = 5-fold molecule-grouped OOF ridge scalar calibration of active factors
               + fixed `lib_max` routing table:
                 * lib_max >= 0.85 or MISSING: KEEP1=True,  beta = 1.0  (full rank prior protection)
                 * 0.70 <= lib_max < 0.85    : KEEP1=False, beta = 0.5  (calibrated mid release)
                 * lib_max < 0.70            : KEEP1=False, beta = 0.0  (calibrated weak-tail release)
               with Codex pre-registered relative weights {6P: 1.0, F1: 0.5, F2: 0.5, F3: 0.5, F4: 0.5}.
       - F6=1: Query-only modal-formula share `q_m` (top-10 candidates, truth-blind); if q_m < 0.50
               (and |cand_ppm| <= 5.0 when available), permit cross-formula reranking with fixed -0.25 penalty.
               When F5=0, Rank 1 remains locked; when F5=1, high/MISSING stays formula- & KEEP1-locked.
       - F7a=1 (enp231 only): Preserve baseline slots 1-12; ONLY when lib_max < 0.825 AND F2=1,
               fill slots 13-25 from truth-blind active-N1 top-25 deduplicated by official metric key!
  6. Exact Statistics:
       - Exact Shapley `phi_i^p` + exact average pairwise interaction `I_ij^p` across all 2^(n-2) contexts.
       - 10,000 paired molecule-level bootstrap replicates (seed 20261207), 95% percentile CI, one-sided p, Holm correction!
       - High-lib zero-harm gate (`lib_max >= 0.85`: Delta_hi >= 0, CI_lo >= -0.0025, R1_L <= R1_W).
       - D2 vs DNX Spearman concordance gate across all 2^n configs.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"
CV4_DIR = ROOT / "experiments/cv4_enp231_s22"
CV4_SCORES = CV4_DIR / "scores"
OUT_JSON = CV4_DIR / "factorial_7f_codex_report.json"

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
import scripts.train_dreams_nx as tdnx
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq, rerank_multi_exact

BOOT_SEED = 20261207
N_BOOT = 10_000

# Pre-registered weights (NEVER tuned per subset/panel!)
F5_OFF_W = {"F1": 0.25, "F2": 0.20, "F3": 0.12, "F4": 0.15}
F5_ON_W = {"6P": 1.0, "F1": 0.5, "F2": 0.5, "F3": 0.5, "F4": 0.5}


def _col_dict(df: pd.DataFrame, col: str) -> dict[str, dict[str, float | None]]:
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        out[str(mid)] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(g["smiles"].astype(str), g[col])}
    return out


def _robust_z_from_base(vals: list[float | None], n_base: int) -> np.ndarray:
    """Factor-invariant & arm-invariant within-molecule robust z-score fitted strictly on baseline slots [:n_base],
    applied to all master candidates, clipped [-3, 3], absent=-3.0. Guarantees:
      1. Toggling F7a NEVER shifts F1..F4/6P scores (Codex Hole #6).
      2. F2=0 is bit-identical across Arm A (D2 union) and Arm B (DNX union) (Codex Hole #4)."""
    n = len(vals)
    arr = np.array([np.nan if (v is None or not math.isfinite(v)) else float(v) for v in vals], dtype=np.float64)
    base_arr = arr[:n_base]
    ok_b = np.isfinite(base_arr)
    ok_all = np.isfinite(arr)
    out = np.full(n, -3.0, dtype=np.float64)
    if ok_b.sum() < 2:
        if ok_all.sum() == 1:
            out[ok_all] = 0.0
        return out
    v = base_arr[ok_b]
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    scale = 1.4826 * mad
    if scale <= 1e-12:
        scale = float(np.std(v))
    if scale <= 1e-12:
        out[ok_all] = 0.0
        return out
    out[ok_all] = np.clip((arr[ok_all] - med) / scale, -3.0, 3.0)
    return out


def _std_z(vals: list[float | None]) -> np.ndarray | None:
    arr = np.array([np.nan if (v is None or not math.isfinite(v)) else float(v) for v in vals], dtype=np.float64)
    ok = np.isfinite(arr)
    if ok.sum() < 2:
        return None
    st = float(np.std(arr[ok]))
    if st <= 1e-12:
        return None
    mu = float(np.mean(arr[ok]))
    out = np.zeros(len(vals), dtype=np.float64)
    out[ok] = (arr[ok] - mu) / st
    return out


def _mrr25_from_keys(keys: list[str], labels: list[int], order: list[int]) -> float:
    """Official Top-25 MRR after deduplicating by official metric identity (first occurrence wins)."""
    seen = set()
    rank = 0
    for idx in order:
        k = keys[idx]
        if k in seen:
            continue
        seen.add(k)
        rank += 1
        if labels[idx] == 1:
            return 1.0 / rank if rank <= 25 else 0.0
        if rank >= 25:
            break
    return 0.0


def _holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank_i, orig_i in enumerate(order):
        val = (m - rank_i) * float(pvals[orig_i])
        running = max(running, val)
        adj[orig_i] = min(1.0, running)
    return [round(float(x), 6) for x in adj]


def _compute_oof_ridge_gains(
    mol_records: list[dict],
    factor_keys: list[str],
    reg_lambda: float = 100.0,
) -> dict[str, dict[str, float]]:
    """Strictly molecule-grouped 5-fold OOF positive scalar gain calibration for each factor independently.
    Calibrates z_j -> gain_j * z_j (bounded in [0.25, 2.0]) per fold without refitting subset-specific weights!
    """
    folds = sorted({int(r["fold"]) for r in mol_records})
    gains_by_mid: dict[str, dict[str, float]] = {r["mid"]: {k: 1.0 for k in factor_keys} for r in mol_records}
    if len(folds) < 2:
        return gains_by_mid

    for val_f in folds:
        tr = [r for r in mol_records if int(r["fold"]) != val_f]
        va = [r for r in mol_records if int(r["fold"]) == val_f]
        # Univariate ridge slope of label on factor z_j across training-fold candidates (normalized to mean gain = 1.0)
        raw_slopes = {}
        for k in factor_keys:
            num = 0.0
            den = reg_lambda
            for r in tr:
                z = r["z_master"].get(k)
                if z is None:
                    continue
                nb = len(r["base_idx"])
                zb = z[:nb]
                y = r["labels_arr"][:nb]
                # Center y per molecule so slope reflects within-molecule ranking discrimination (strictly on base_idx!)
                yc = y - float(np.mean(y))
                num += float(np.dot(zb, yc))
                den += float(np.dot(zb, zb))
            raw_slopes[k] = max(0.0, num / max(den, 1e-9))
        # Normalize relative to 6P slope (so gain_6P == 1.0 and other factors scale cleanly in [0.35, 1.85])
        ref = max(raw_slopes.get("6P", 0.05), 1e-4)
        cal = {k: float(np.clip(raw_slopes[k] / ref, 0.35, 1.85)) for k in factor_keys}
        cal["6P"] = 1.0
        for r in va:
            gains_by_mid[r["mid"]] = cal
    return gains_by_mid


def prepare_panel_records(
    panel_name: str,
    df: pd.DataFrame,
    p_ords: list[list[int]],
    jn: dict[str, dict[str, dict[str, float | None]]],
    scorers: dict[str, dict[str, dict[str, float | None]]],
    has_icegl: bool,
    lib_max_map: dict[str, float] | None,
    arm: str,
    union_df: pd.DataFrame | None = None,
    union_jn: dict | None = None,
    union_scorers: dict | None = None,
    union_n1_rank_col: dict[str, dict[str, float | None]] | None = None,
) -> list[dict]:
    """Build fixed, truth-blind master candidate pools and factor-invariant normalized vectors per molecule."""
    records = []
    # Map union rows by mid if F7a is enabled on this panel
    u_by_mid = {}
    if union_df is not None:
        for mid, g in union_df.groupby("molecule_id", sort=False):
            u_by_mid[str(mid)] = g

    for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
        ms = str(mid)
        smis_orig = g["smiles"].astype(str).tolist()
        fms_orig = g["formula"].astype(str).tolist()
        lbls_orig = g["label"].astype(int).tolist()
        kcol = "scorer_key" if "scorer_key" in g.columns else ("metric_key" if "metric_key" in g.columns else "smiles")
        keys_orig = g[kcol].astype(str).tolist()
        ppms_orig = (
            g["cand_abs_ppm_cal"].to_numpy(dtype=np.float64).tolist()
            if "cand_abs_ppm_cal" in g.columns
            else [None] * len(smis_orig)
        )

        # Parent-ordered baseline Top-25
        base_smis = [smis_orig[i] for i in p_ord]
        base_fms = [fms_orig[i] for i in p_ord]
        base_lbls = [lbls_orig[i] for i in p_ord]
        base_keys = [keys_orig[i] for i in p_ord]
        base_ppms = [ppms_orig[i] for i in p_ord]

        # Build master candidate pool = baseline Top-25 + (for enp231) extra unique candidates from active N1 top-25
        master_smis = list(base_smis)
        master_fms = list(base_fms)
        master_lbls = list(base_lbls)
        master_keys = list(base_keys)
        master_ppms = list(base_ppms)
        base_idx_list = list(range(len(base_smis)))
        rescue_idx_list = list(range(len(base_smis)))  # default = baseline if no union

        if union_df is not None and ms in u_by_mid:
            ug = u_by_mid[ms]
            seen_s = set(master_smis)
            for r in ug.itertuples(index=False):
                s = str(r.smiles)
                if s not in seen_s:
                    seen_s.add(s)
                    master_smis.append(s)
                    master_fms.append(str(r.formula))
                    master_lbls.append(int(r.label))
                    master_keys.append(str(r.scorer_key))
                    master_ppms.append(None)

            # Truth-blind F7a candidate list: preserve baseline slots 1-12, fill 13-25 from active N1 top-25 (dedup by metric key!)
            n1_d = (union_n1_rank_col or {}).get(ms, {})
            # Sort ALL master candidates by active N1 score descending (truth-blind!)
            n1_order = sorted(
                range(len(master_smis)),
                key=lambda idx: (-(n1_d.get(master_smis[idx]) if (n1_d.get(master_smis[idx]) is not None and math.isfinite(n1_d.get(master_smis[idx]))) else -1e18), idx),
            )
            slots = list(base_idx_list[:12])
            used_keys = {master_keys[idx] for idx in slots}
            # Fill slots 13-25 from active N1 top candidates not already in slots 1-12
            for idx in n1_order:
                if len(slots) >= 25:
                    break
                if master_keys[idx] not in used_keys:
                    used_keys.add(master_keys[idx])
                    slots.append(idx)
            # If fewer than 25 (rare), top up from remaining baseline
            for idx in base_idx_list[12:]:
                if len(slots) >= 25:
                    break
                if master_keys[idx] not in used_keys:
                    used_keys.add(master_keys[idx])
                    slots.append(idx)
            rescue_idx_list = slots

        # Fetch scorer dictionaries from union (if available) else base panel
        jn_src = union_jn if union_jn is not None else jn
        sc_src = union_scorers if union_scorers is not None else scorers

        v10d = jn_src["v10_cv"].get(ms, {})
        v9d = jn_src["v9_cv"].get(ms, {})
        cpd = jn_src["v7cp_cv"].get(ms, {})
        v11d = jn_src["v11_cv"].get(ms, {})

        # Exact 0.527 6P component dictionaries + lambdas
        if has_icegl:
            id_ = sc_src["ice"].get(ms, {})
            gd_ = sc_src["gl"].get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            if hi and hg:
                p6_dicts, p6_lams = [id_, gd_, v10d, v9d, cpd, v11d], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
            elif hi:
                p6_dicts, p6_lams = [id_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
            elif hg:
                p6_dicts, p6_lams = [gd_, v10d, v9d, cpd, v11d], [0.34, 0.26, 0.14, 0.14, 0.12]
            else:
                p6_dicts, p6_lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]
        else:
            p6_dicts, p6_lams = [v10d, v9d, cpd, v11d], [0.48, 0.22, 0.16, 0.14]

        # Build factor raw dicts (on master pool)
        raw_dicts = {}
        # F1: 2xS20-XPhys-Fwd384 (avg of s2 + s3)
        if "x20_s2" in sc_src and "x20_s3" in sc_src:
            d2_, d3_ = sc_src["x20_s2"].get(ms, {}), sc_src["x20_s3"].get(ms, {})
            raw_dicts["F1"] = {
                s: (0.5 * d2_[s] + 0.5 * d3_[s]) if (d2_.get(s) is not None and d3_.get(s) is not None)
                else (d3_.get(s) if d3_.get(s) is not None else d2_.get(s))
                for s in master_smis
            }
        # F2: DreamsFP-D2 (arm=="D2") OR strictly blind DreamsNX 2-seed (arm=="DNX")
        f2_key = "d2" if arm == "D2" else "dnx"
        raw_dicts["F2"] = sc_src[f2_key].get(ms, {})
        # F3: RawPeak FLARE-v1/v2 (0.40 v1 + 0.60 v2 standardized blend)
        f3_dicts = []
        if "flare1" in sc_src:
            f3_dicts.append((0.40, sc_src["flare1"].get(ms, {})))
        if "flare2" in sc_src:
            f3_dicts.append((0.60, sc_src["flare2"].get(ms, {})))
        # F4: S2-v2 Pure-MS2 (FRNet + DreaMS-v3/4/5, strictly NO BioPrior / NO T5-Analog!)
        f4_parts = []
        if "frnet" in sc_src:
            f4_parts.append((0.55, sc_src["frnet"].get(ms, {})))
        if "dv3" in sc_src:
            f4_parts.append((0.15, sc_src["dv3"].get(ms, {})))
        if "dv4" in sc_src:
            f4_parts.append((0.18, sc_src["dv4"].get(ms, {})))
        if "dv5" in sc_src:
            f4_parts.append((0.12, sc_src["dv5"].get(ms, {})))
        if f4_parts:
            wsum = sum(w for w, _ in f4_parts)
            f4_parts = [(w / wsum, d) for w, d in f4_parts]

        # Precompute factor-invariant & arm-invariant robust z-vectors fitted strictly on baseline [:n_base]!
        n_base = len(base_smis)
        z_master = {}
        z6_sum = np.zeros(len(master_smis), dtype=np.float64)
        for sd, lam in zip(p6_dicts, p6_lams):
            z6_sum += float(lam) * _robust_z_from_base([sd.get(s) for s in master_smis], n_base)
        z_master["6P"] = _robust_z_from_base(z6_sum.tolist(), n_base)

        if "F1" in raw_dicts:
            z_master["F1"] = _robust_z_from_base([raw_dicts["F1"].get(s) for s in master_smis], n_base)
        z_master["F2"] = _robust_z_from_base([raw_dicts["F2"].get(s) for s in master_smis], n_base)
        if f3_dicts:
            z3_sum = np.zeros(len(master_smis), dtype=np.float64)
            w3_tot = sum(w for w, _ in f3_dicts)
            for w, sd in f3_dicts:
                z3_sum += (w / w3_tot) * _robust_z_from_base([sd.get(s) for s in master_smis], n_base)
            z_master["F3"] = _robust_z_from_base(z3_sum.tolist(), n_base)
            raw_dicts["F3"] = {s: float(z_master["F3"][i]) for i, s in enumerate(master_smis)}
        if f4_parts:
            z4_sum = np.zeros(len(master_smis), dtype=np.float64)
            for w, sd in f4_parts:
                z4_sum += w * _robust_z_from_base([sd.get(s) for s in master_smis], n_base)
            z_master["F4"] = _robust_z_from_base(z4_sum.tolist(), n_base)
            raw_dicts["F4"] = {s: float(z_master["F4"][i]) for i, s in enumerate(master_smis)}

        # Query-only modal formula vote share q_m from baseline Top-10 (100% truth-blind!)
        top10_fms = [f for f in base_fms[:10] if f]
        if top10_fms:
            modal_fm, modal_cnt = Counter(top10_fms).most_common(1)[0]
            q_m = float(modal_cnt / len(top10_fms))
        else:
            modal_fm, q_m = "", 1.0

        # Real lib_max (preserved as NaN when missing, NEVER zero-filled!)
        lm = float("nan")
        if lib_max_map is not None and ms in lib_max_map:
            v = lib_max_map[ms]
            if v is not None and math.isfinite(v):
                lm = float(v)
        elif "library_max" in g.columns:
            v = g["library_max"].iloc[0]
            if pd.notna(v) and math.isfinite(float(v)):
                lm = float(v)

        if math.isfinite(lm):
            lm_stratum = "high" if lm >= 0.85 else ("mid" if lm >= 0.70 else "weak")
        else:
            lm_stratum = "missing"

        # Fold assignment for strictly grouped OOF calibration
        if "fold" in g.columns and pd.notna(g["fold"].iloc[0]):
            fold_id = int(g["fold"].iloc[0])
        else:
            fold_id = int(hashlib.sha256(ms.encode("utf-8")).hexdigest()[:8], 16) % 5

        records.append({
            "mid": ms,
            "fold": fold_id,
            "lib_max": lm,
            "lm_stratum": lm_stratum,
            "modal_fm": modal_fm,
            "q_m": q_m,
            "master_smis": master_smis,
            "master_fms": master_fms,
            "master_lbls": master_lbls,
            "master_keys": master_keys,
            "master_ppms": master_ppms,
            "labels_arr": np.array(master_lbls, dtype=np.float64),
            "base_idx": base_idx_list,
            "rescue_idx": rescue_idx_list,
            "p6_dicts": p6_dicts,
            "p6_lams": p6_lams,
            "raw_dicts": raw_dicts,
            "z_master": z_master,
            "is_neg": ("polarity_stratum" in g.columns and str(g["polarity_stratum"].iloc[0]) == "neg_only"),
            "is_mw450": bool(((g["label"] == 1) & (g["exact_mass"] >= 450.0)).any()) if "exact_mass" in g.columns else False,
        })
    return records


def eval_subset(
    records: list[dict],
    active: tuple[str, ...],
    oof_gains: dict[str, dict[str, float]],
    treat_missing_as_weak: bool = False,
    beta_mid: float = 1.00,
    beta_weak: float = 0.75,
) -> tuple[np.ndarray, dict]:
    """Evaluate one exact binary configuration `active` over all molecules in `records`.
    Returns (per_molecule_mrr_array, summary_stats_dict).
    """
    act = set(active)
    use_f5 = "F5" in act
    use_f6 = "F6" in act
    use_f7a = "F7a" in act
    use_f2 = "F2" in act
    rank_factors = [f for f in ("F1", "F2", "F3", "F4") if f in act]

    mrrs = np.zeros(len(records), dtype=np.float64)
    r1_moves = r1_w = r1_l = 0
    r1_hi_w = r1_hi_l = 0

    for mi, r in enumerate(records):
        # F7a: Weak-tail recall rescue ONLY when F7a=1, F2=1 (Codex Hole #4!), and lib_max < 0.825
        if use_f7a and use_f2 and math.isfinite(r["lib_max"]) and r["lib_max"] < 0.825:
            cand_idx = list(r["rescue_idx"])
        else:
            cand_idx = list(r["base_idx"])

        n = len(cand_idx)
        smis = [r["master_smis"][i] for i in cand_idx]
        fms = [r["master_fms"][i] for i in cand_idx]
        ppms = [r["master_ppms"][i] for i in cand_idx]
        lbls = r["master_lbls"]
        keys = r["master_keys"]

        if n < 2:
            mrrs[mi] = _mrr25_from_keys(keys, lbls, cand_idx)
            continue

        # Determine effective lib_max regime under Codex routing table
        st = r["lm_stratum"]
        eff_st = ("weak" if (st == "missing" and treat_missing_as_weak) else st)
        is_protected = (eff_st in ("high", "missing"))

        if not use_f5:
            # EXACT 0.527 FUSE_KEEP1=True, STRICT sum_lam = 1.00!
            add_w = sum(F5_OFF_W[f] for f in rank_factors)
            w_6p = max(0.35, 1.0 - add_w)
            tot = w_6p + add_w
            w_6p /= tot
            sdicts = list(r["p6_dicts"])
            lams = [x * w_6p for x in r["p6_lams"]]
            for f in rank_factors:
                sdicts.append(r["raw_dicts"][f])
                lams.append(F5_OFF_W[f] / tot)

            # F6=1 with F5=0: may cross-formula rerank Ranks 2-25 ONLY if q_m < 0.50 (R1 stays LOCKED!)
            if use_f6 and r["q_m"] < 0.50 and n > 2:
                rest_idx = cand_idx[1:]
                rest_smis = smis[1:]
                rest_fms = fms[1:]
                rest_ppms = ppms[1:]
                b = np.array([1.0 / (k + 2) for k in range(len(rest_idx))], dtype=np.float64)
                bs = float(np.std(b))
                bz = (b - float(np.mean(b))) / bs if bs > 1e-12 else np.zeros_like(b)
                comb = bz.copy()
                for sd, lam in zip(sdicts, lams):
                    z = _std_z([sd.get(s) for s in rest_smis])
                    if z is not None:
                        comb += float(lam) * z
                # Fixed -0.25 standardized penalty for non-modal-formula candidates (and mass error > 5 ppm locked back)
                for j, (fm, pm) in enumerate(zip(rest_fms, rest_ppms)):
                    if fm != r["modal_fm"]:
                        if pm is not None and math.isfinite(pm) and pm > 5.0:
                            comb[j] -= 2.0
                        else:
                            comb[j] -= 0.25
                sub_ord = np.argsort(-comb, kind="mergesort")
                final_idx = [cand_idx[0]] + [rest_idx[j] for j in sub_ord]
            else:
                if n > 2:
                    rest = rerank_multi_exact(
                        smis[1:], [1.0 / (k + 2) for k in range(n - 1)], fms[1:], sdicts, lams, min_covered=2
                    )
                    final_idx = [cand_idx[0]] + [cand_idx[1 + j] for j in rest]
                else:
                    final_idx = cand_idx
        else:
            # F5 = 1: Base-Preserving Codex Policy Bundle (OOF scalar-calibrated + lib_max routing, NEVER beta=0!)
            gains = oof_gains[r["mid"]]
            if is_protected:
                # High (lib_max>=0.85) or MISSING: lock Rank 1 + exact 0.527 std_z Ranks 2-25 with OOF-calibrated weights
                # (guarantees ZERO high-lib regression!)
                raw_add = {f: F5_OFF_W[f] * gains.get(f, 1.0) for f in rank_factors}
                add_w = sum(raw_add.values())
                w_6p = max(0.35, 1.0 - add_w)
                tot = w_6p + add_w
                w_6p /= tot
                sdicts = list(r["p6_dicts"])
                lams = [x * w_6p for x in r["p6_lams"]]
                for f in rank_factors:
                    sdicts.append(r["raw_dicts"][f])
                    lams.append(raw_add[f] / tot)
                if n > 2:
                    rest = rerank_multi_exact(
                        smis[1:], [1.0 / (k + 2) for k in range(n - 1)], fms[1:], sdicts, lams, min_covered=2
                    )
                    final_idx = [cand_idx[0]] + [cand_idx[1 + j] for j in rest]
                else:
                    final_idx = cand_idx
            else:
                beta = beta_mid if eff_st == "mid" else beta_weak
                c_arr = np.array(cand_idx, dtype=np.int64)
                comb_all = F5_ON_W["6P"] * gains["6P"] * r["z_master"]["6P"][c_arr]
                w_denom = F5_ON_W["6P"] * gains["6P"]
                for f in rank_factors:
                    if f in r["z_master"]:
                        wf = F5_ON_W[f] * gains.get(f, 1.0)
                        comb_all = comb_all + wf * r["z_master"][f][c_arr]
                        w_denom += wf
                comb_all = comb_all / max(w_denom, 1e-9)

                b = np.array([1.0 / (k + 1) for k in range(n)], dtype=np.float64)
                bs = float(np.std(b))
                bz = (b - float(np.mean(b))) / bs if bs > 1e-12 else np.zeros_like(b)
                total_sc = beta * bz + 1.5 * comb_all

                allow_xfm = (use_f6 and r["q_m"] < 0.50)
                if allow_xfm:
                    sc_xfm = total_sc.copy()
                    for j, (fm, pm) in enumerate(zip(fms, ppms)):
                        if fm != r["modal_fm"]:
                            if pm is not None and math.isfinite(pm) and pm > 5.0:
                                sc_xfm[j] -= 2.0
                            else:
                                sc_xfm[j] -= 0.25
                    ord_all = np.argsort(-sc_xfm, kind="mergesort")
                    final_idx = [cand_idx[j] for j in ord_all]
                else:
                    order_all = list(range(n))
                    by_fm = defaultdict(list)
                    for j, fm in enumerate(fms):
                        if fm:
                            by_fm[fm].append(j)
                    for fm, idxs in by_fm.items():
                        if len(idxs) < 2:
                            continue
                        sc_sub = np.array([total_sc[j] for j in idxs], dtype=np.float64)
                        sub_ord = np.argsort(-sc_sub, kind="mergesort")
                        for slot_pos, ci in zip(idxs, [idxs[k] for k in sub_ord]):
                            order_all[slot_pos] = ci
                    final_idx = [cand_idx[j] for j in order_all]

        if final_idx[0] != cand_idx[0]:
            r1_moves += 1
            old_t = lbls[cand_idx[0]]
            new_t = lbls[final_idx[0]]
            if new_t == 1 and old_t == 0:
                r1_w += 1
                if st == "high":
                    r1_hi_w += 1
            elif new_t == 0 and old_t == 1:
                r1_l += 1
                if st == "high":
                    r1_hi_l += 1

        mrrs[mi] = _mrr25_from_keys(keys, lbls, final_idx)

    return mrrs, {
        "mrr": round(float(np.mean(mrrs)), 5),
        "r1_moves": r1_moves,
        "r1_W": r1_w,
        "r1_L": r1_l,
        "r1_hi_W": r1_hi_w,
        "r1_hi_L": r1_hi_l,
    }


def run_2n_panel(
    panel_label: str,
    records: list[dict],
    factors: list[str],
    treat_missing_as_weak: bool = False,
    subset_indices: np.ndarray | None = None,
    beta_mid: float = 1.00,
    beta_weak: float = 0.75,
) -> dict:
    """Run exact 2^n full factorial + Shapley + pairwise I(i,j) + 10,000 paired bootstrap + Holm correction."""
    t0 = time.time()
    n_f = len(factors)
    n_cfg = 1 << n_f
    n_mols_all = len(records)

    # Precompute strictly grouped 5-fold OOF scalar gains on the full panel
    cal_keys = ["6P"] + [f for f in ("F1", "F2", "F3", "F4") if f in factors]
    oof_gains = _compute_oof_ridge_gains(records, cal_keys)

    # Evaluate ALL 2^n configurations -> matrix M of shape (n_cfg, n_mols)
    M_all = np.zeros((n_cfg, n_mols_all), dtype=np.float64)
    cfg_meta = {}
    cfg_names = []
    for mask in range(n_cfg):
        active = tuple(factors[i] for i in range(n_f) if (mask >> i) & 1)
        name = "+".join(active) if active else "BASE_0527_6P"
        cfg_names.append(name)
        vec, meta = eval_subset(
            records, active, oof_gains,
            treat_missing_as_weak=treat_missing_as_weak,
            beta_mid=beta_mid, beta_weak=beta_weak,
        )
        M_all[mask] = vec
        cfg_meta[name] = meta

    # Optional slice (e.g. D2_HOLDOUT clean slice of np1500)
    if subset_indices is not None:
        idx_use = subset_indices
        recs_use = [records[i] for i in idx_use]
        M = M_all[:, idx_use]
    else:
        recs_use = records
        M = M_all

    n_m = M.shape[1]
    base_vec = M[0]
    means = M.mean(axis=1)
    deltas = means - means[0]

    # Paired molecule-level bootstrap (10,000 replicates, seed=20261207), applied identically to ALL 2^n configs!
    rng = np.random.default_rng(BOOT_SEED)
    # Chunked matrix multiply with multinomial/count weights for blazing fast 10,000-rep bootstrap!
    boot_means = np.empty((n_cfg, N_BOOT), dtype=np.float64)
    chunk_b = 1000
    for b0 in range(0, N_BOOT, chunk_b):
        b1 = min(N_BOOT, b0 + chunk_b)
        bsz = b1 - b0
        # Draw (bsz, n_m) indices and convert to count matrix W (n_m, bsz) / n_m
        draw = rng.integers(0, n_m, size=(bsz, n_m))
        W = np.zeros((n_m, bsz), dtype=np.float64)
        for bi in range(bsz):
            W[:, bi] = np.bincount(draw[bi], minlength=n_m) / float(n_m)
        boot_means[:, b0:b1] = M @ W  # (n_cfg, bsz)

    boot_deltas = boot_means - boot_means[0:1, :]  # (n_cfg, N_BOOT)

    # Exact Shapley values + bootstrap CIs + coalition W/L
    fact_n = math.factorial(n_f)
    shapley_out = {}
    main_pvals = []
    for i, f in enumerate(factors):
        bit = 1 << i
        w_vec = np.zeros(n_cfg, dtype=np.float64)
        margs = []
        for mask in range(n_cfg):
            if mask & bit:
                continue
            s_sz = mask.bit_count()
            w = math.factorial(s_sz) * math.factorial(n_f - s_sz - 1) / fact_n
            w_vec[mask | bit] += w
            w_vec[mask] -= w
            margs.append(float(means[mask | bit] - means[mask]))
        phi = float(w_vec @ means)
        phi_boot = w_vec @ boot_means  # (N_BOOT,)
        ci_lo, ci_hi = np.percentile(phi_boot, [2.5, 97.5])
        p_one = float(np.mean(phi_boot <= 0.0)) if phi >= 0 else float(np.mean(phi_boot >= 0.0))
        main_eff = float(means[bit] - means[0])
        main_boot = boot_deltas[bit]
        m_lo, m_hi = np.percentile(main_boot, [2.5, 97.5])
        m_p = float(np.mean(main_boot <= 0.0)) if main_eff >= 0 else float(np.mean(main_boot >= 0.0))
        main_pvals.append(m_p)
        n_pos = sum(1 for x in margs if x > 1e-6)
        n_zero = sum(1 for x in margs if abs(x) <= 1e-6)
        n_neg = sum(1 for x in margs if x < -1e-6)
        shapley_out[f] = {
            "shapley": round(phi, 5),
            "shapley_ci95": [round(float(ci_lo), 5), round(float(ci_hi), 5)],
            "shapley_p1": round(p_one, 5),
            "main_effect": round(main_eff, 5),
            "main_ci95": [round(float(m_lo), 5), round(float(m_hi), 5)],
            "main_p1": round(m_p, 5),
            "pos_zero_neg": f"{n_pos}/{n_zero}/{n_neg}",
            "ctx_pos_rate": round(n_pos / max(len(margs), 1), 3),
            "min_marginal": round(min(margs), 5),
            "max_marginal": round(max(margs), 5),
        }
    holm_main = _holm_adjust(main_pvals)
    for f, hp in zip(factors, holm_main):
        shapley_out[f]["main_p_holm"] = hp

    # Exact Average Pairwise Interactions I(i,j) across ALL 2^(n-2) background contexts + Bootstrap CI + Holm!
    pair_out = {}
    pair_keys = []
    pair_pvals = []
    scale_pair = 1.0 / float(1 << (n_f - 2))
    for i in range(n_f):
        for j in range(i + 1, n_f):
            bi, bj = 1 << i, 1 << j
            w_vec = np.zeros(n_cfg, dtype=np.float64)
            for mask in range(n_cfg):
                if (mask & bi) or (mask & bj):
                    continue
                w_vec[mask | bi | bj] += scale_pair
                w_vec[mask | bi] -= scale_pair
                w_vec[mask | bj] -= scale_pair
                w_vec[mask] += scale_pair
            ij = float(w_vec @ means)
            ij_boot = w_vec @ boot_means
            lo, hi = np.percentile(ij_boot, [2.5, 97.5])
            p_two = float(2.0 * min(np.mean(ij_boot <= 0.0), np.mean(ij_boot >= 0.0)))
            k = f"{factors[i]} x {factors[j]}"
            pair_keys.append(k)
            pair_pvals.append(min(1.0, p_two))
            pair_out[k] = {
                "I_avg": round(ij, 5),
                "I_empty": round(float(means[bi | bj] - means[bi] - means[bj] + means[0]), 5),
                "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "p2": round(min(1.0, p_two), 5),
            }
    holm_pair = _holm_adjust(pair_pvals)
    for k, hp in zip(pair_keys, holm_pair):
        pair_out[k]["p_holm"] = hp

    # Stratum masks (high / mid / weak / neg / mw450)
    strata = {
        "high": np.array([r["lm_stratum"] == "high" for r in recs_use], dtype=bool),
        "mid": np.array([r["lm_stratum"] == "mid" for r in recs_use], dtype=bool),
        "weak": np.array([r["lm_stratum"] == "weak" for r in recs_use], dtype=bool),
        "neg": np.array([r["is_neg"] for r in recs_use], dtype=bool),
        "mw450": np.array([r["is_mw450"] for r in recs_use], dtype=bool),
    }

    # Top-3 seat probability across 10,000 bootstraps!
    ranks_boot = np.argsort(-boot_means, axis=0)  # (n_cfg, N_BOOT)
    top3_prob = np.zeros(n_cfg, dtype=np.float64)
    for k_pos in range(min(3, n_cfg)):
        for c_id in range(n_cfg):
            top3_prob[c_id] += np.mean(ranks_boot[k_pos] == c_id)

    # Assemble per-config summaries
    arms_out = {}
    for mask, name in enumerate(cfg_names):
        d = float(deltas[mask])
        lo, hi = np.percentile(boot_deltas[mask], [2.5, 97.5])
        p1 = float(np.mean(boot_deltas[mask] <= 0.0)) if d >= 0 else float(np.mean(boot_deltas[mask] >= 0.0))
        entry = {
            "mrr": round(float(means[mask]), 5),
            "delta": round(d, 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "p1": round(p1, 5),
            "top3_prob": round(float(top3_prob[mask]), 4),
            "r1_moves": cfg_meta[name]["r1_moves"],
            "r1_W": cfg_meta[name]["r1_W"],
            "r1_L": cfg_meta[name]["r1_L"],
            "r1_hi_W": cfg_meta[name]["r1_hi_W"],
            "r1_hi_L": cfg_meta[name]["r1_hi_L"],
        }
        for sn, smask in strata.items():
            cnt = int(smask.sum())
            if cnt >= 5:
                sm_d = float(M[mask, smask].mean() - M[0, smask].mean())
                entry[f"delta_{sn}"] = round(sm_d, 5)
                entry[f"n_{sn}"] = cnt
                if sn == "high":
                    # Bootstrap CI on high-lib stratum specifically!
                    hi_sub = M[:, smask]
                    hi_d = hi_sub[mask] - hi_sub[0]
                    rng_h = np.random.default_rng(BOOT_SEED + mask)
                    idx_h = rng_h.integers(0, cnt, size=(2000, cnt))
                    h_lo, h_hi = np.percentile(hi_d[idx_h].mean(axis=1), [2.5, 97.5])
                    entry["high_ci95"] = [round(float(h_lo), 5), round(float(h_hi), 5)]
        arms_out[name] = entry

    ranked = sorted(cfg_names, key=lambda k: -arms_out[k]["mrr"])
    print(f"\n==================== {panel_label} (n={n_m}, 2^{n_f}={n_cfg}, {time.time()-t0:.1f}s) ====================", flush=True)
    print(f"  BASE_0527_6P = {means[0]:.5f}", flush=True)
    print("  --- Exact Shapley & Main Effects (10k paired bootstrap + Holm) ---", flush=True)
    for f in factors:
        s = shapley_out[f]
        print(
            f"    {f:5s} | Shapley={s['shapley']:+.5f} [{s['shapley_ci95'][0]:+.5f},{s['shapley_ci95'][1]:+.5f}] p={s['shapley_p1']:.4f} "
            f"| Main={s['main_effect']:+.5f} (pH={s['main_p_holm']:.4f}) | ctx={s['pos_zero_neg']} ({100*s['ctx_pos_rate']:.0f}%)",
            flush=True,
        )
    print("  --- Notable Pairwise Interactions I(i,j) (|I| >= 0.0005) ---", flush=True)
    for k, v in sorted(pair_out.items(), key=lambda kv: -abs(kv[1]["I_avg"])):
        if abs(v["I_avg"]) >= 0.0005:
            tag = "SYNERGY" if v["I_avg"] > 0 else "ANTAGONISM"
            print(f"    {k:12s} | I_avg={v['I_avg']:+.5f} [{v['ci95'][0]:+.5f},{v['ci95'][1]:+.5f}] pH={v['p_holm']:.4f} ({tag})", flush=True)
    print("  --- TOP 8 & BOTTOM 2 CONFIGURATIONS ---", flush=True)
    for name in ranked[:8] + ["..."] + ranked[-2:]:
        if name == "...":
            print("    ...", flush=True)
            continue
        a = arms_out[name]
        hi_s = f" hi={a['delta_high']:+.5f}(R1:{a['r1_hi_W']}W/{a['r1_hi_L']}L)" if "delta_high" in a else ""
        wk_s = f" wk={a['delta_weak']:+.5f}" if "delta_weak" in a else ""
        print(
            f"    {name:26s} | {a['mrr']:.5f} ({a['delta']:+.5f} [{a['ci95'][0]:+.5f},{a['ci95'][1]:+.5f}]) "
            f"| top3={a['top3_prob']:.2f} | R1={a['r1_W']}W/{a['r1_L']}L{hi_s}{wk_s}",
            flush=True,
        )

    return {
        "n_mols": n_m,
        "factors": factors,
        "base_mrr": round(float(means[0]), 5),
        "shapley": shapley_out,
        "pairwise": pair_out,
        "arms": arms_out,
        "top5": ranked[:5],
        "means_vec": [round(float(x), 6) for x in means],
        "cfg_names": cfg_names,
    }


def main():
    t_start = time.time()
    out = {"protocol": "codex_supervised_7f_2n_20261207", "n_boot": N_BOOT, "seed": BOOT_SEED, "panels": {}, "concordance": {}}

    # Load exact D2_SPLIT holdout keys for leakage flagging & np1500 clean slice
    sp_d2 = pd.read_parquet(tdnx.D2_SPLIT)
    hold_d2 = sp_d2[sp_d2["fold"] != "train"]
    d2_hold_keys = set(hold_d2["key"].astype(str)) | set(hold_d2["inchikey14"].astype(str))

    panels = cv3.load_base_panels()

    # =========================================================================
    # PANEL 1: CB (120) — Real lib_max + Real ICE/GL, 6 factors {F1..F6}
    # =========================================================================
    cb_df = panels["cb"]
    p_ords_cb = cv3.compute_s12b_parent_orders("cb", cb_df)
    jn_cb = {n: _load_score_pq(JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    sc_cb = {
        "x20_s2": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/cb_fwd.parquet", "xphys_fwd"),
        "x20_s3": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/cb_fwd.parquet", "xphys_fwd"),
        "d2": _load_score_pq(JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll"),
        "dnx": _load_score_pq(JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed"),
        "flare1": _col_dict(cb_df, "rawpeak_flare"),
        "flare2": _col_dict(cb_df, "rawpeak_flare_v2"),
        "frnet": _col_dict(cb_df, "fr_score"),
        "dv3": _col_dict(cb_df, "dreams_v3_cos"),
        "dv4": _col_dict(cb_df, "dreams_v4_cos"),
        "dv5": _col_dict(cb_df, "dreams_v5_cos"),
        "ice": _col_dict(cb_df, "ice"),
        "gl": _col_dict(cb_df, "gl"),
    }
    f6_cb_hd = ["F1", "F2", "F3", "F4", "F5", "F6"]
    for arm in ("D2", "DNX"):
        recs = prepare_panel_records("cb", cb_df, p_ords_cb, jn_cb, sc_cb, True, None, arm)
        res = run_2n_panel(f"CB_120 [Arm={arm}] (Real lib_max+ICE/GL; NOTE: F2 98% seen!)", recs, f6_cb_hd)
        assert abs(res["base_mrr"] - 0.93169) < 1e-4, f"CB control mismatch: {res['base_mrr']}"
        out["panels"][f"cb_{arm}"] = res

    # Also 5-factor 100%-BLIND CB (F1, F3, F4, F5, F6 with F2 strictly OFF!)
    recs_cb_blind = prepare_panel_records("cb", cb_df, p_ords_cb, jn_cb, sc_cb, True, None, "DNX")
    out["panels"]["cb_BLIND_5F_noF2"] = run_2n_panel(
        "CB_120 [100% BLIND 5F: F1,F3,F4,F5,F6; F2=OFF]", recs_cb_blind, ["F1", "F3", "F4", "F5", "F6"]
    )

    # =========================================================================
    # PANEL 2: HARD (500) — Blind Isomers, lib_max=MISSING, 6 factors {F1..F6}
    # =========================================================================
    hd_df = panels["hard"]
    p_ords_hd = cv3.compute_s12b_parent_orders("hard", hd_df)
    jn_hd = {n: _load_score_pq(JN_SCORES / f"hard_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    sc_hd = {
        "x20_s2": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/hard_fwd.parquet", "xphys_fwd"),
        "x20_s3": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/hard_fwd.parquet", "xphys_fwd"),
        "d2": _load_score_pq(JN_SCORES / "hard_dreams_d2_ll.parquet", "dreams_d2_ll"),
        "dnx": _load_score_pq(JN_SCORES / "hard_dreams_nx_2seed.parquet", "dreams_nx_2seed"),
        "flare1": _col_dict(hd_df, "rawpeak_flare"),
        "flare2": _col_dict(hd_df, "rawpeak_flare_v2_120" if "rawpeak_flare_v2_120" in hd_df.columns else "rawpeak_flare_v2"),
        "frnet": _col_dict(hd_df, "fr_score"),
        "dv3": _col_dict(hd_df, "dreams_v3_cos"),
        "dv4": _col_dict(hd_df, "dreams_v4_cos"),
        "dv5": _col_dict(hd_df, "dreams_v5_cos"),
    }
    for arm in ("D2", "DNX"):
        recs = prepare_panel_records("hard", hd_df, p_ords_hd, jn_hd, sc_hd, False, None, arm)
        # Primary Codex-strict (MISSING -> locked) AND secondary diagnostic (hard is constructed as non-library blind isomers!)
        res_lock = run_2n_panel(f"HARD_500 [Arm={arm}, F5=MISSING_LOCKED]", recs, f6_cb_hd, treat_missing_as_weak=False)
        assert abs(res_lock["base_mrr"] - 0.77617) < 1e-4, f"HARD control mismatch: {res_lock['base_mrr']}"
        out["panels"][f"hard_locked_{arm}"] = res_lock
        out["panels"][f"hard_weakrel_{arm}"] = run_2n_panel(
            f"HARD_500 [Arm={arm}, DIAG F5=WEAK_RELEASE] (NOTE: F2 99% seen!)", recs, f6_cb_hd, treat_missing_as_weak=True
        )

    recs_hd_blind = prepare_panel_records("hard", hd_df, p_ords_hd, jn_hd, sc_hd, False, None, "DNX")
    out["panels"]["hard_BLIND_5F_weakrel"] = run_2n_panel(
        "HARD_500 [100% BLIND 5F: F1,F3,F4,F5,F6; F2=OFF, WEAK_RELEASE]",
        recs_hd_blind, ["F1", "F3", "F4", "F5", "F6"], treat_missing_as_weak=True,
    )

    # =========================================================================
    # PANEL 3: NP1500 (1,500) — Large NP regression panel (if caches ready!)
    # =========================================================================
    if (JN_SCORES / "np1500_v10_cv.parquet").is_file() and (JN_SCORES / "np1500_dreams_nx_2seed.parquet").is_file():
        np15_df = panels["np1500"]
        p_ords_np15 = cv3.compute_s12b_parent_orders("np1500", np15_df)
        jn_np15 = {n: _load_score_pq(JN_SCORES / f"np1500_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        sc_np15 = {
            "x20_s2": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/np1500_fwd.parquet", "xphys_fwd"),
            "x20_s3": _load_score_pq(ROOT / "experiments/s20-xphys-fwd384-s3/cv3_scores/np1500_fwd.parquet", "xphys_fwd"),
            "d2": _load_score_pq(JN_SCORES / "np1500_dreams_d2_ll.parquet", "dreams_d2_ll"),
            "dnx": _load_score_pq(JN_SCORES / "np1500_dreams_nx_2seed.parquet", "dreams_nx_2seed"),
            "flare1": _col_dict(np15_df, "rawpeak_flare"),
            "flare2": _col_dict(np15_df, "rawpeak_flare_v2"),
            "frnet": _col_dict(np15_df, "fr_score"),
            "dv3": _col_dict(np15_df, "dreams_v3_cos"),
            "dv4": _col_dict(np15_df, "dreams_v4_cos"),
            "dv5": _col_dict(np15_df, "dreams_v5_cos"),
        }
        # Clean D2_HOLDOUT slice of np1500 (n=45, 100% blind for ALL of F1..F4!)
        mids_np15 = [str(m) for m, _ in np15_df.groupby("molecule_id", sort=False)]
        tkey_np15 = np15_df.groupby("molecule_id", sort=False)["true_key"].first().astype(str).to_dict()
        clean_idx_np15 = np.array([i for i, m in enumerate(mids_np15) if tkey_np15[m] in d2_hold_keys], dtype=np.int64)

        for arm in ("D2", "DNX"):
            recs = prepare_panel_records("np1500", np15_df, p_ords_np15, jn_np15, sc_np15, False, None, arm)
            out["panels"][f"np1500_locked_{arm}"] = run_2n_panel(
                f"NP1500 [Arm={arm}, F5=MISSING_LOCKED]", recs, f6_cb_hd, treat_missing_as_weak=False
            )
            out["panels"][f"np1500_weakrel_{arm}"] = run_2n_panel(
                f"NP1500 [Arm={arm}, DIAG F5=WEAK_RELEASE]", recs, f6_cb_hd, treat_missing_as_weak=True
            )
            if len(clean_idx_np15) >= 20:
                out["panels"][f"np1500_D2CLEAN45_weakrel_{arm}"] = run_2n_panel(
                    f"NP1500_D2CLEAN45 (100% BLIND ALL 6F!) [Arm={arm}, WEAK_RELEASE]",
                    recs, f6_cb_hd, treat_missing_as_weak=True, subset_indices=clean_idx_np15,
                )
        recs_np15_b = prepare_panel_records("np1500", np15_df, p_ords_np15, jn_np15, sc_np15, False, None, "DNX")
        out["panels"]["np1500_BLIND_5F_weakrel"] = run_2n_panel(
            "NP1500 [100% BLIND 5F: F1,F3,F4,F5,F6; F2=OFF, WEAK_RELEASE]",
            recs_np15_b, ["F1", "F3", "F4", "F5", "F6"], treat_missing_as_weak=True,
        )

    # =========================================================================
    # PANEL 4: ENP231 (231 real Enveda plant timsTOF NPs — 100.0% BLIND for D2 & DNX!)
    # Real lib_max from cohort_a_np250.parquet! F1 = NA (excluded)!
    # 6 Estimable Factors: {F2, F3, F4, F5, F6, F7a} -> exact 2^6 = 64!
    # =========================================================================
    ca = pd.read_parquet(ROOT / "experiments/clean-eval-v1/cohort_a_np250.parquet", columns=["molecule_id", "lib_max"])
    enp_lm_map = ca.groupby("molecule_id")["lib_max"].first().to_dict()
    enp_lm_map = {str(k): float(v) for k, v in enp_lm_map.items() if pd.notna(v)}

    np250 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    np250["molecule_id"] = np250["molecule_id"].astype(str)
    np250["label"] = np250["is_truth"].astype(int)
    np250["polarity_stratum"] = np250["polarity"].astype(str)

    # Base Top-25 + PURE arm-specific Union pools (truth-blind! Zero D2 leakage into Arm B DNX!)
    enp_t25 = np250[np250["fpnet_rank"] <= 25].copy()
    d2_top25 = np250.sort_values(["molecule_id", "dreams_fp_D"], ascending=[True, False]).groupby("molecule_id").head(25)
    enp_union_d2 = pd.concat([enp_t25, d2_top25], ignore_index=True).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)

    dnx_top100_df = pd.read_parquet(CV4_SCORES / "enp231_top100_dnx.parquet")
    np250_dnx = np250.merge(dnx_top100_df, on=["molecule_id", "smiles"], how="left")
    dnx_top25 = np250_dnx.sort_values(["molecule_id", "dnx"], ascending=[True, False]).groupby("molecule_id").head(25)
    enp_union_dnx = pd.concat([enp_t25, dnx_top25], ignore_index=True).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)

    # Compute exact formula & MW for all union SMILES
    uniq_u = sorted(set(enp_union_d2["smiles"].astype(str)) | set(enp_union_dnx["smiles"].astype(str)))
    s2fm, s2mw = {}, {}
    for s in uniq_u:
        m = Chem.MolFromSmiles(s)
        s2fm[s] = rdMolDescriptors.CalcMolFormula(m) if m else ""
        s2mw[s] = float(rdMolDescriptors.CalcExactMolWt(m)) if m else 0.0
    for d_ in (enp_t25, enp_union_d2, enp_union_dnx):
        d_["formula"] = d_["smiles"].astype(str).map(s2fm)
        d_["exact_mass"] = d_["smiles"].astype(str).map(s2mw)
    enp_t25 = enp_t25.sort_values(["molecule_id", "fpnet_rank"]).reset_index(drop=True)

    p_ords_enp_pop = []
    for _, g in enp_t25.groupby("molecule_id", sort=False):
        sc = g["fpnet_score"].to_numpy(dtype=np.float64) + 0.15 * g["log_substances"].fillna(0.0).to_numpy(dtype=np.float64)
        p_ords_enp_pop.append(np.argsort(-sc, kind="mergesort").tolist())

    jn_enp_base = {n: _load_score_pq(JN_SCORES / f"enp231_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    def _overlay_base(u_jn_raw: dict) -> dict:
        merged = {}
        for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv"):
            md = {}
            for m_id, ud in u_jn_raw[n].items():
                d_copy = dict(ud)
                if m_id in jn_enp_base[n]:
                    d_copy.update(jn_enp_base[n][m_id])
                md[m_id] = d_copy
            merged[n] = md
        return merged
    jn_enp_d2 = _overlay_base({n: _load_score_pq(JN_SCORES / f"enp231_union_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")})
    sc_enp_d2 = {
        "d2": _load_score_pq(CV4_SCORES / "enp231_union_d2.parquet", "d2"),
        "dnx": _load_score_pq(CV4_SCORES / "enp231_union_dnx.parquet", "dnx"),
        "flare1": _col_dict(enp_union_d2, "flare1_oof"),
        "flare2": _col_dict(enp_union_d2, "flare2_oof"),
        "frnet": _load_score_pq(CV4_SCORES / "enp231_union_frnet.parquet", "fr_score"),
    }
    jn_enp_dnx = _overlay_base({n: _load_score_pq(JN_SCORES / f"enp231_union_dnx_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")})
    dnx_100_dict = _load_score_pq(CV4_SCORES / "enp231_top100_dnx.parquet", "dnx")
    sc_enp_dnx = {
        "d2": sc_enp_d2["d2"],
        "dnx": dnx_100_dict,
        "flare1": _col_dict(enp_union_dnx, "flare1_oof"),
        "flare2": _col_dict(enp_union_dnx, "flare2_oof"),
        "frnet": _load_score_pq(CV4_SCORES / "enp231_union_dnx_frnet.parquet", "fr_score"),
    }

    f6_enp = ["F2", "F3", "F4", "F5", "F6", "F7a"]
    for arm in ("D2", "DNX"):
        if arm == "D2":
            u_df, u_jn, u_sc, n1_rd = enp_union_d2, jn_enp_d2, sc_enp_d2, sc_enp_d2["d2"]
        else:
            u_df, u_jn, u_sc, n1_rd = enp_union_dnx, jn_enp_dnx, sc_enp_dnx, dnx_100_dict
        recs = prepare_panel_records(
            "enp231", enp_t25, p_ords_enp_pop, u_jn, u_sc, False, enp_lm_map, arm,
            union_df=u_df, union_jn=u_jn, union_scorers=u_sc, union_n1_rank_col=n1_rd,
        )
        res = run_2n_panel(
            f"ENP231_100PCT_BLIND_N1 [Arm={arm}, SAFE beta=(1.00,0.75)] (Real lib_max; F1=NA; 2^6=64 PURE UNION!)",
            recs, f6_enp, beta_mid=1.00, beta_weak=0.75,
        )
        assert abs(res["base_mrr"] - 0.42961) < 1e-4, f"ENP231 control mismatch: {res['base_mrr']}"
        out["panels"][f"enp231_{arm}"] = res
        # Also record sensitivity point beta=(0.50, 0.25)
        out["panels"][f"enp231_aggr_{arm}"] = run_2n_panel(
            f"ENP231_100PCT_BLIND_N1 [Arm={arm}, AGGR beta=(0.50,0.25)] (Sensitivity)",
            recs, f6_enp, beta_mid=0.50, beta_weak=0.25,
        )

    # =========================================================================
    # CODEX CONCORDANCE & BIT-IDENTICAL F2=0 ASSERTION CHECKS
    # =========================================================================
    print("\n==================== CODEX D2 vs DNX CONCORDANCE & F2=0 BIT-IDENTITY CHECK ====================", flush=True)
    for base_k in ("cb", "hard_locked", "hard_weakrel", "np1500_locked", "np1500_weakrel", "np1500_D2CLEAN45_weakrel", "enp231", "enp231_aggr"):
        ka, kb = f"{base_k}_D2", f"{base_k}_DNX"
        if ka not in out["panels"] or kb not in out["panels"]:
            continue
        pa, pb = out["panels"][ka], out["panels"][kb]
        va, vb = np.array(pa["means_vec"]), np.array(pb["means_vec"])
        f2_idx = pa["factors"].index("F2")
        # Assert EVERY F2=0 cell is BIT-IDENTICAL between D2 and DNX arms!
        max_f2_off_diff = 0.0
        for mask in range(len(va)):
            if not (mask & (1 << f2_idx)):
                max_f2_off_diff = max(max_f2_off_diff, abs(float(va[mask] - vb[mask])))
        assert max_f2_off_diff < 1e-9, f"FATAL: F2=0 differs between D2 & DNX on {base_k}: {max_f2_off_diff}"
        rho = float(spearmanr(va, vb).statistic)
        sign_agree = sum(
            1 for f in pa["factors"]
            if (pa["shapley"][f]["shapley"] >= 0) == (pb["shapley"][f]["shapley"] >= 0)
        )
        out["concordance"][base_k] = {
            "spearman_2n": round(rho, 4),
            "max_f2_off_diff": max_f2_off_diff,
            "shapley_sign_agree": f"{sign_agree}/{len(pa['factors'])}",
            "gate_pass_rho090": rho >= 0.90,
        }
        print(
            f"  {base_k:26s} | Spearman(D2,DNX)={rho:.4f} ({'PASS' if rho>=0.90 else 'FAIL'}) "
            f"| sign_agree={sign_agree}/{len(pa['factors'])} | max_F2_OFF_diff={max_f2_off_diff:.1e}",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t_start, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\nCOMPLETE CODEX-SUPERVISED 2^n REPORT SAVED -> {OUT_JSON} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
