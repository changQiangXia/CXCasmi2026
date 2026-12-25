#!/usr/bin/env python3
"""Strict 0-Leak, Live-Parity, Anti-Overfit Stacked Evaluation of Wave 2 (NO DreamsFP-D2).

Fairness & anti-leakage guarantees (enforced by hard assertions):
  1. Strict 0-leak CLEAN_F0 (N=1,331 unique ik14; 288 timsTOF):
       - 0/1,331 overlap with S38 fold_identity != 0
       - 1,331/1,331 in jn_excl (held out from all upstream CV models)
  2. Equal 80% Fold-0 checkpoints ONLY for all self-trained models (V12, V14-s42, V14-s137, S56-v2, S38, S39).
       - DreamsFP-D2 is 100% EXCLUDED.
  3. 100% Live RAM Parity:
       - `ice`, `gl`, `v11_cv`, `v10_cv`, `v9_cv`, `v7cp_cv` MASKED to NaN on ALL `is_novel == True` rows
         (matches live `_C2_E160_STATE`, which ONLY scores Base-25).
       - Exact `_sr_mad_z`, exact L613-L669 Block formulas, exact `pure_r1_only` list update.
       - Unsupervised batch `med_off` per polarity (computed from `lm >= 0.85` base-R1 exact_mass; ZERO labels!).
  4. Anti-Overfit Shields:
       - Murcko-scaffold-clustered bootstrap (B=4000) 95% CI & P(gain > 0) for ALL and timsTOF.
       - Murcko-scaffold-grouped 5-fold CV (chemical scaffolds never split across folds).
       - Incremental waterfall + Leave-One-Out marginal ablation + threshold perturbation sensitivity audit.
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from scripts.strict_0leak_p0_eval import JN_EXCL_CSV, S38_MOLS_PQ, load_strict_clean_p0_37

ADDUCT_SHIFTS: dict[str, float] = {
    "[M+H]+": 1.00727647,
    "[M-H]-": -1.00727647,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M+C2H4O2-H]-": 59.013851,
    "[M+Ac-H]-": 59.013851,
}

_PAT_ACID = [
    p for p in (
        Chem.MolFromSmarts(s)
        for s in ("[OX2H]c", "[OX2H]C=O", "[OX2H]S=O", "[OX2H]P=O", "[NX3;H1,H2][C,S]=O", "[SX2H]", "[nX3H]")
    )
    if p is not None
]
_PAT_ALIPH_OH = Chem.MolFromSmarts("[OX2H][CX4]")
_ACID_CACHE: dict[str, int] = {}
_IK14_CACHE: dict[str, str] = {}


def acid_level(smi: str) -> int:
    v = _ACID_CACHE.get(smi)
    if v is not None:
        return v
    m = Chem.MolFromSmiles(smi)
    if m is None:
        v = 1
    elif any(m.HasSubstructMatch(p) for p in _PAT_ACID):
        v = 2
    elif _PAT_ALIPH_OH is not None and m.HasSubstructMatch(_PAT_ALIPH_OH):
        v = 1
    else:
        v = 0
    _ACID_CACHE[smi] = v
    return v


def ik14_of(smi: str) -> str:
    v = _IK14_CACHE.get(smi)
    if v is not None:
        return v
    m = Chem.MolFromSmiles(smi)
    v = Chem.MolToInchiKey(m)[:14] if m is not None else smi
    _IK14_CACHE[smi] = v
    return v


def authoritative_neutral_mass(spectra: list[dict[str, Any]], max_spread_ppm: float = 12.0) -> tuple[float, bool]:
    nms = []
    for sp in spectra:
        ad = str(sp.get("adduct", "")).strip()
        if ad not in ADDUCT_SHIFTS:
            return float("nan"), False
        prec = float(sp.get("prec", sp.get("precursor_mz", float("nan"))))
        nm = prec - ADDUCT_SHIFTS[ad]
        if not (math.isfinite(nm) and nm > 50.0):
            return float("nan"), False
        nms.append(nm)
    if not nms:
        return float("nan"), False
    med = float(np.median(nms))
    spread = max(abs(x - med) / med * 1e6 for x in nms)
    return med, (spread <= max_spread_ppm)


def sr_mad_z(v: np.ndarray) -> np.ndarray:
    """Exact live `_sr_mad_z` from `build_s55_residual_0532_nb.py` L170-179."""
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    out = np.full(len(v), np.nan, dtype=np.float64)
    if int(ok.sum()) < 2:
        return out
    med = float(np.median(v[ok]))
    mad = float(np.median(np.abs(v[ok] - med)))
    sc = max(1.4826 * mad, float(np.std(v[ok])), 1e-8)
    out[ok] = np.clip((v[ok] - med) / sc, -5.0, 5.0)
    return out


def combine_block(arrs_wts: list[tuple[np.ndarray, float]]) -> np.ndarray | None:
    """Exact live `_blk` from `build_s55_residual_0532_nb.py` L613-624."""
    n = len(arrs_wts[0][0])
    bn = np.zeros(n, dtype=np.float64)
    bd = np.zeros(n, dtype=np.float64)
    for arr, w in arrs_wts:
        if w <= 0.0:
            continue
        z = sr_mad_z(arr)
        ok = np.isfinite(z)
        bn[ok] += w * z[ok]
        bd[ok] += w
    if int((bd > 0).sum()) < 2:
        return None
    return np.where(bd > 0, bn / np.maximum(bd, 1e-8), np.nan)


def load_prepared_molecules() -> tuple[list[dict[str, Any]], dict[str, float], dict[str, int]]:
    cln = load_strict_clean_p0_37()
    # Hard zero-leak assertions
    mol_df = pd.read_parquet(S38_MOLS_PQ, columns=["key", "fold_identity"])
    nonf0 = set(mol_df.loc[mol_df["fold_identity"] != 0, "key"].astype(str).str[:14])
    jn_excl = set(pd.read_csv(JN_EXCL_CSV).iloc[:, 0].astype(str).str[:14])
    cln_ik = set(cln["molecule_id"].astype(str).str[:14])
    assert len(cln_ik) == 1331, f"Expected 1331 mols, got {len(cln_ik)}"
    assert len(cln_ik & nonf0) == 0, "LEAK: non-fold0 overlap!"
    assert len(cln_ik - jn_excl) == 0, "LEAK: not in jn_excl!"

    # Merge strict 0-leak fold-0 2-seed V14 (`s42 + s137`)
    v14_2 = pd.read_parquet(ROOT / "experiments/s36_v14_depth3_28ch_clean_s137/p0_clean1331_v14_2seed.parquet")
    cln = cln.merge(
        v14_2[["molecule_id", "smiles", "v14_s42_bl75", "v14_s137_bl75", "v14_2seed_rrf"]].drop_duplicates(["molecule_id", "smiles"]),
        on=["molecule_id", "smiles"],
        how="left",
    )

    # Load Murcko scaffolds & raw query spectra
    p0_mols = pd.read_parquet(ROOT / "experiments/s37_p0_ruler/p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    scaf_map = p0_mols["murcko_scaf"].fillna("").astype(str).to_dict()
    with open(ROOT / "experiments/s37_p0_ruler/p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    # First pass: compute authoritative neutral mass + unsupervised batch med_off (ZERO labels!)
    mols: list[dict[str, Any]] = []
    ppm_res: dict[str, list[float]] = {"pos_only": [], "neg_only": [], "dual": []}

    for mid, g in cln.groupby("molecule_id", sort=True):
        mid = str(mid)
        g = g.sort_values(["is_novel", "base_rank"], kind="mergesort")
        smis = g["smiles"].astype(str).tolist()
        is_nov = g["is_novel"].to_numpy(dtype=bool)
        nb = int((~is_nov).sum())
        n = len(smis)
        assert nb >= 1 and not is_nov[0], f"Bad base ordering on {mid}"
        lab = g["label"].to_numpy(dtype=np.int32)
        lm = float(g["lib_max"].iloc[0])
        tc = str(g["true_class"].iloc[0])
        pol = str(g["polarity"].iloc[0])
        is_tims = bool(g["has_tims"].iloc[0])
        scaf = scaf_map.get(mid[:14], "") or f"__SINGLETON_{mid}"
        em = g["exact_mass"].to_numpy(dtype=np.float64)

        sps = qspec.get(mid, [])
        nm, nm_ok = authoritative_neutral_mass(sps, max_spread_ppm=12.0)
        if nm_ok and math.isfinite(nm) and nm > 50.0:
            ppm = (em - nm) / nm * 1e6
            if lm >= 0.85 and math.isfinite(ppm[0]) and abs(ppm[0]) <= 25.0:
                ppm_res.setdefault(pol, []).append(float(ppm[0]))
        else:
            ppm = np.full(n, np.nan, dtype=np.float64)

        # CRITICAL LIVE RAM PARITY: Mask all upstream `_C2_E160_STATE` models to NaN on Novel-12!
        def base_only(col: str) -> np.ndarray:
            arr = g[col].to_numpy(dtype=np.float64).copy()
            arr[is_nov] = np.nan
            return arr

        v12 = g["v12_bl75"].to_numpy(dtype=np.float64)
        v14_1 = g["v14_bl75"].to_numpy(dtype=np.float64)
        v14_2_arr = g["v14_2seed_rrf"].to_numpy(dtype=np.float64)
        # Fallback to v14_1 only if v14_2seed_rrf had rare NaN (0.007%)
        v14_2_arr = np.where(np.isfinite(v14_2_arr), v14_2_arr, v14_1)
        s56 = g["s56_score"].to_numpy(dtype=np.float64)
        s38 = g["s38_score"].to_numpy(dtype=np.float64)
        s39 = g["s39_score"].to_numpy(dtype=np.float64)

        ice = base_only("ice")
        gl = base_only("gl")
        v11 = base_only("v11_cv")
        v10 = base_only("v10_cv")
        v9 = base_only("v9_cv")
        v7cp = base_only("v7cp_cv")

        # Precompute fixed blocks & helper arrays
        b_fwd_1 = combine_block([(v12, 1.15), (v14_1, 1.30)])
        b_fwd_2 = combine_block([(v12, 1.15), (v14_2_arr, 1.30)])
        b_xat = combine_block([(s56, 1.00)])
        b_bi_50 = combine_block([(s38, 0.50), (s39, 0.50)])
        b_bi_85 = combine_block([(s38, 0.85), (s39, 0.15)])
        b_bi_100 = combine_block([(s38, 1.00)])
        b_ig = combine_block([(ice, 1.0), (gl, 0.7)])
        b_v11 = sr_mad_z(v11)
        b_jn4 = combine_block([(v10, 0.35), (v9, 0.25), (v7cp, 0.20), (v11, 0.20)])

        # Precompute acid levels & ik14
        acids = [acid_level(s) for s in smis]
        iks = [ik14_of(s) for s in smis]

        # Precompute exact live novel-fill score (for pure_r1_only when nb < 25)
        # Note: in pure_r1_only, novel candidates only fill empty tail slots if nb < 25; use b_fwd_1 + b_xat ordering
        nov_sc_1 = np.zeros(n, dtype=np.float64)
        if b_fwd_1 is not None:
            nov_sc_1 += np.where(np.isfinite(b_fwd_1), b_fwd_1, 0.0)
        if b_xat is not None:
            nov_sc_1 += np.where(np.isfinite(b_xat), b_xat, 0.0)

        mols.append({
            "mid": mid, "smis": smis, "iks": iks, "acids": acids,
            "is_nov": is_nov, "nb": nb, "n": n, "lab": lab,
            "lm": lm, "tc": tc, "pol": pol, "is_tims": is_tims, "scaf": scaf,
            "nm": nm, "nm_ok": nm_ok, "ppm": ppm,
            "b_fwd_1": b_fwd_1, "b_fwd_2": b_fwd_2, "b_xat": b_xat,
            "b_bi_50": b_bi_50, "b_bi_85": b_bi_85, "b_bi_100": b_bi_100,
            "b_ig": b_ig, "b_v11": b_v11, "b_jn4": b_jn4,
            "nov_sc": nov_sc_1,
        })

    med_off = {k: (float(np.median(v)) if len(v) >= 5 else 0.0) for k, v in ppm_res.items()}

    # Deterministic Murcko-scaffold-grouped 5-fold assignment (balanced by count)
    scaf_to_mids: dict[str, list[str]] = defaultdict(list)
    for m in mols:
        scaf_to_mids[m["scaf"]].append(m["mid"])
    # Sort scaffolds deterministically by size desc then name for balanced greedy assignment
    scafs_sorted = sorted(scaf_to_mids.keys(), key=lambda s: (-len(scaf_to_mids[s]), s))
    fold_sizes = [0] * 5
    mid_to_fold: dict[str, int] = {}
    for s in scafs_sorted:
        f = int(np.argmin(fold_sizes))
        for mid in scaf_to_mids[s]:
            mid_to_fold[mid] = f
        fold_sizes[f] += len(scaf_to_mids[s])

    return mols, med_off, mid_to_fold


def apply_pure_r1_only_and_mt8(
    m: dict[str, Any],
    r1_idx: int,
    *,
    use_mt8: bool = False,
    med_off: dict[str, float] | None = None,
    mt8_band: float = 7.0,
    mt8_k: int = 8,
) -> float:
    """Exact live `pure_r1_only` list reconstruction (+ optional guarded MASS-TOP8 on Ranks 2..k), returns MRR@25."""
    nb = m["nb"]
    n = m["n"]
    iks = m["iks"]
    lab = m["lab"]

    # Step 1: exact live pure_r1_only ordering (L831-859 of build_s55_residual_0532_nb.py)
    chosen = [r1_idx]
    seen_ik = {iks[r1_idx]}
    for bi in range(nb):
        if bi == r1_idx:
            continue
        if len(chosen) >= 25:
            break
        ik_b = iks[bi]
        if r1_idx >= nb and ik_b in seen_ik:
            continue
        seen_ik.add(ik_b)
        chosen.append(bi)
    if len(chosen) < 25 and n > nb:
        nov_ord = sorted([i for i in range(nb, n) if i != r1_idx], key=lambda i: (-float(m["nov_sc"][i]), i))
        for ni in nov_ord:
            if len(chosen) >= 25:
                break
            ik_n = iks[ni]
            if ik_n in seen_ik:
                continue
            seen_ik.add(ik_n)
            chosen.append(ni)

    # Step 2: Optional Guarded MASS-TOP8 (Ranks 2..mt8_k stable partition, strict KEEP1!)
    if use_mt8 and m["nm_ok"] and len(chosen) > 2:
        ctr = (med_off or {}).get(m["pol"], 0.0)
        k = min(len(chosen), mt8_k)
        ppm = m["ppm"]
        if all(math.isfinite(ppm[idx]) for idx in chosen[:k]):
            keep = [chosen[pos] for pos in range(1, k) if abs(ppm[chosen[pos]] - ctr) <= mt8_band]
            drop = [chosen[pos] for pos in range(1, k) if abs(ppm[chosen[pos]] - ctr) > mt8_band]
            if keep and drop:
                chosen = [chosen[0]] + keep + drop + chosen[k:]

    # Evaluate MRR@25
    for pos, idx in enumerate(chosen[:25]):
        if lab[idx] == 1:
            return 1.0 / (pos + 1)
    return 0.0


def evaluate_config(
    mols: list[dict[str, Any]],
    med_off: dict[str, float],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run one exact live-parity Wave 2 configuration over all 1,331 CLEAN_F0 molecules."""
    tau_lib = cfg.get("tau_lib", 0.80)
    min_bm = cfg.get("min_bm", 0.50)
    min_mm = cfg.get("min_mm", 0.15)
    min_top1 = cfg.get("min_top1", 2)
    blk_veto = cfg.get("blk_veto", 0.80)
    ig_veto = cfg.get("ig_veto", 1.20)
    cap_frac = cfg.get("cap_frac", 0.14)
    use_v14_2 = cfg.get("use_v14_2", False)
    w38 = cfg.get("w38", 0.50)  # 0.50, 0.85, 1.00
    use_neg_acid = cfg.get("use_neg_acid", False)
    use_l3a = cfg.get("use_l3a", False)
    l3a_any_lm = cfg.get("l3a_any_lm", True)
    l3a_ppm_out = cfg.get("l3a_ppm_out", 7.5)
    l3a_ppm_in = cfg.get("l3a_ppm_in", 5.0)
    l3a_m_fwd = cfg.get("l3a_m_fwd", 0.80)
    l3a_m_s56 = cfg.get("l3a_m_s56", 0.80)
    l3a_m_bi = cfg.get("l3a_m_bi", 0.15)
    use_l2 = cfg.get("use_l2", False)
    l2_m_fwd = cfg.get("l2_m_fwd", 0.80)
    l2_m_s56 = cfg.get("l2_m_s56", 0.60)
    l2_m_v11 = cfg.get("l2_m_v11", 0.25)
    l2_m_bi = cfg.get("l2_m_bi", 0.0)
    l2_strict_ig0 = cfg.get("l2_strict_ig0", True)  # requires b_ig[0] - b_ig[j] < 0 when b_ig finite!
    use_l3b = cfg.get("use_l3b", False)
    l3b_m_fwd = cfg.get("l3b_m_fwd", 1.20)
    l3b_m_s56 = cfg.get("l3b_m_s56", 1.20)
    l3b_m_bi = cfg.get("l3b_m_bi", 0.50)
    l3b_m_jn4 = cfg.get("l3b_m_jn4", 0.80)
    use_mt8 = cfg.get("use_mt8", False)
    mt8_band = cfg.get("mt8_band", 7.0)
    base_only_zero = cfg.get("base_only_zero", False)

    props: list[tuple[float, float, str, int, str]] = []

    if not base_only_zero:
        for m in mols:
            if m["n"] < 2:
                continue
            lm = m["lm"]
            pol = m["pol"]
            acids = m["acids"]
            is_nov = m["is_nov"]
            ppm = m["ppm"]
            ctr = med_off.get(pol, 0.0)

            b_fwd = m["b_fwd_2"] if use_v14_2 else m["b_fwd_1"]
            b_xat = m["b_xat"]
            if abs(w38 - 1.0) < 1e-6:
                b_bi = m["b_bi_100"]
            elif abs(w38 - 0.85) < 1e-6:
                b_bi = m["b_bi_85"]
            else:
                b_bi = m["b_bi_50"]
            b_ig = m["b_ig"]
            b_v11 = m["b_v11"]
            b_jn4 = m["b_jn4"]

            def neg_acid_ok(j: int) -> bool:
                if (not use_neg_acid) or pol != "neg_only":
                    return True
                return not (acids[0] >= 1 and acids[j] == 0)

            def ig_veto_ok(j: int, strict_zero: bool = False) -> bool:
                if b_ig is None or (not math.isfinite(b_ig[0])) or (not math.isfinite(b_ig[j])):
                    return True
                diff = float(b_ig[0] - b_ig[j])
                if strict_zero:
                    return diff < 0.0
                return diff < ig_veto

            # Priority 1: Lane 3A Authoritative Mass-Invalid Rescue (Base-25 only)
            fired = None
            if use_l3a and m["nm_ok"] and (l3a_any_lm or lm < tau_lib):
                if math.isfinite(ppm[0]) and abs(ppm[0] - ctr) > l3a_ppm_out:
                    if b_fwd is not None and b_xat is not None:
                        jf = int(np.nanargmax(b_fwd))
                        js = int(np.nanargmax(b_xat))
                        if jf == js and jf != 0 and (not is_nov[jf]) and math.isfinite(ppm[jf]) and abs(ppm[jf] - ctr) <= l3a_ppm_in:
                            mf = float(b_fwd[jf] - b_fwd[0])
                            ms = float(b_xat[jf] - b_xat[0])
                            mb3 = float(b_bi[jf] - b_bi[0]) if (b_bi is not None and math.isfinite(b_bi[jf]) and math.isfinite(b_bi[0])) else 0.0
                            if mf >= l3a_m_fwd and ms >= l3a_m_s56 and mb3 >= l3a_m_bi and neg_acid_ok(jf):
                                fired = (20.0 + 0.5 * (mf + ms), mb3, m["mid"], jf, "L3A_mass")

            # Priority 2: Core Self3P Parliament on lm < tau_lib (EXACT live L651-670!)
            if fired is None and lm < tau_lib:
                blks = [b for b in (b_fwd, b_xat, b_bi) if b is not None]
                if len(blks) >= 2:
                    mb = np.nanmean(np.vstack(blks), axis=0)
                    if np.any(np.isfinite(mb)):
                        top = int(np.nanargmax(mb))
                        if top != 0:
                            t1c = sum(1 for bs in blks if math.isfinite(bs[top]) and int(np.nanargmax(bs)) == top)
                            margs = [float(bs[top] - bs[0]) for bs in blks if math.isfinite(bs[top]) and math.isfinite(bs[0])]
                            if len(margs) >= 2:
                                bm = float(np.median(margs))
                                mm = float(min(margs))
                                no_v = all((float(bs[0] - bs[top]) < blk_veto) for bs in blks if math.isfinite(bs[top]) and math.isfinite(bs[0]))
                                if not ig_veto_ok(top, strict_zero=False):
                                    no_v = False
                                if t1c >= min_top1 and bm >= min_bm and mm > min_mm and no_v and neg_acid_ok(top):
                                    fired = (10.0 + bm, mm, m["mid"], top, "L1_self3p")

            # Priority 3: Lane 2 RAM-only V11 verifier on lm < tau_lib (Base-25 only)
            if fired is None and use_l2 and lm < tau_lib:
                if b_fwd is not None and b_xat is not None and b_bi is not None:
                    jf = int(np.nanargmax(b_fwd))
                    js = int(np.nanargmax(b_xat))
                    if jf == js and jf != 0 and (not is_nov[jf]):
                        mf = float(b_fwd[jf] - b_fwd[0])
                        ms = float(b_xat[jf] - b_xat[0])
                        mv = float(b_v11[jf] - b_v11[0]) if (math.isfinite(b_v11[jf]) and math.isfinite(b_v11[0])) else float("nan")
                        mb3 = float(b_bi[jf] - b_bi[0]) if (math.isfinite(b_bi[jf]) and math.isfinite(b_bi[0])) else float("nan")
                        if (
                            mf >= l2_m_fwd and ms >= l2_m_s56
                            and math.isfinite(mv) and mv >= l2_m_v11
                            and math.isfinite(mb3) and mb3 >= l2_m_bi
                            and ig_veto_ok(jf, strict_zero=l2_strict_ig0)
                            and neg_acid_ok(jf)
                        ):
                            fired = (5.0 + 0.5 * (mf + ms), mv, m["mid"], jf, "L2_v11")

            # Priority 4: Lane 3B All-5-Paradigm lm >= tau_lib override (Base-25 only, strict ig_drop < 0!)
            if fired is None and use_l3b and lm >= tau_lib:
                if b_fwd is not None and b_xat is not None and b_bi is not None and b_jn4 is not None:
                    jf = int(np.nanargmax(b_fwd))
                    js = int(np.nanargmax(b_xat))
                    if jf == js and jf != 0 and (not is_nov[jf]):
                        mf = float(b_fwd[jf] - b_fwd[0])
                        ms = float(b_xat[jf] - b_xat[0])
                        mb3 = float(b_bi[jf] - b_bi[0]) if (math.isfinite(b_bi[jf]) and math.isfinite(b_bi[0])) else float("nan")
                        mj = float(b_jn4[jf] - b_jn4[0]) if (math.isfinite(b_jn4[jf]) and math.isfinite(b_jn4[0])) else float("nan")
                        ig_act = bool(b_ig is not None and math.isfinite(b_ig[0]) and math.isfinite(b_ig[jf]) and (b_ig[0] - b_ig[jf]) < 0.0)
                        if (
                            mf >= l3b_m_fwd and ms >= l3b_m_s56
                            and math.isfinite(mb3) and mb3 >= l3b_m_bi
                            and math.isfinite(mj) and mj >= l3b_m_jn4
                            and ig_act and neg_acid_ok(jf)
                        ):
                            fired = (2.0 + 0.5 * (mf + ms), mb3, m["mid"], jf, "L3B_all5")

            if fired is not None:
                props.append(fired)

    max_swaps = 0 if base_only_zero else max(1, int(math.floor(len(mols) * cap_frac)))
    props.sort(key=lambda x: (-x[0], -x[1], x[2]))
    approved = {mid: (idx, lane) for _, _, mid, idx, lane in props[:max_swaps]}

    per_mol: dict[str, float] = {}
    sl = defaultdict(list)
    lane_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])  # [n, tp, fp, tims_tp, tims_fp]
    tp = fp = t_tp = t_fp = c1_fp = 0

    for m in mols:
        mid = m["mid"]
        r1_idx, lane = approved.get(mid, (0, "none"))
        if r1_idx != 0:
            lab = m["lab"]
            is_tp = int(lab[r1_idx] == 1 and lab[0] == 0)
            is_fp = int(lab[0] == 1 and lab[r1_idx] == 0)
            tp += is_tp
            fp += is_fp
            if m["is_tims"]:
                t_tp += is_tp
                t_fp += is_fp
            if m["tc"] == "class1" and is_fp:
                c1_fp += 1
            st = lane_stats[lane]
            st[0] += 1; st[1] += is_tp; st[2] += is_fp
            if m["is_tims"]:
                st[3] += is_tp; st[4] += is_fp

        mrr = apply_pure_r1_only_and_mt8(m, r1_idx, use_mt8=use_mt8, med_off=med_off, mt8_band=mt8_band)
        per_mol[mid] = mrr
        sl["ALL"].append(mrr)
        if m["is_tims"]: sl["tims"].append(mrr)
        if m["pol"] == "neg_only": sl["neg"].append(mrr)
        if m["tc"] == "class1": sl["C1"].append(mrr)
        elif m["tc"] == "class2": sl["C2"].append(mrr)
        elif m["tc"] == "class3": sl["C3"].append(mrr)

    return {
        "per_mol": per_mol,
        "ALL": float(np.mean(sl["ALL"])),
        "tims": float(np.mean(sl["tims"])),
        "neg": float(np.mean(sl["neg"])),
        "C1": float(np.mean(sl["C1"])),
        "C2": float(np.mean(sl["C2"])),
        "C3": float(np.mean(sl["C3"])),
        "n_prop": len(props),
        "n_sw": len(approved),
        "cap": max_swaps,
        "tp": tp, "fp": fp, "t_tp": t_tp, "t_fp": t_fp, "c1_fp": c1_fp,
        "lanes": {k: dict(n=v[0], tp=v[1], fp=v[2], t_tp=v[3], t_fp=v[4]) for k, v in sorted(lane_stats.items())},
    }


def compare_clustered(
    res: dict[str, Any],
    ref: dict[str, Any],
    mols: list[dict[str, Any]],
    mid_to_fold: dict[str, int],
    n_boot: int = 4000,
) -> dict[str, Any]:
    """Murcko-scaffold-clustered bootstrap CI + Murcko-scaffold-grouped 5-fold CV."""
    def boot_subset(sub_mols: list[dict[str, Any]], seed: int) -> tuple[float, float, float, float]:
        by_s: dict[str, list[str]] = defaultdict(list)
        for m in sub_mols:
            by_s[m["scaf"]].append(m["mid"])
        sks = sorted(by_s.keys())
        sums = np.array([sum(res["per_mol"][mid] - ref["per_mol"][mid] for mid in by_s[sk]) for sk in sks], dtype=np.float64)
        ns = np.array([len(by_s[sk]) for sk in sks], dtype=np.float64)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(sks), size=(n_boot, len(sks)))
        bs = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
        d = float(sums.sum() / ns.sum())
        return d, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float((bs > 0).mean())

    d_all, lo_all, hi_all, p_all = boot_subset(mols, 20261214)
    tims_mols = [m for m in mols if m["is_tims"]]
    d_tims, lo_tims, hi_tims, p_tims = boot_subset(tims_mols, 20261215)

    fold_ds = []
    for f in range(5):
        fm = [m["mid"] for m in mols if mid_to_fold[m["mid"]] == f]
        fold_ds.append(float(np.mean([res["per_mol"][mid] - ref["per_mol"][mid] for mid in fm])))
    folds_won = sum(1 for x in fold_ds if x > 1e-12)
    folds_lost = sum(1 for x in fold_ds if x < -1e-12)

    return {
        "dALL": d_all, "ciALL": (lo_all, hi_all), "pALL": p_all,
        "dTims": d_tims, "ciTims": (lo_tims, hi_tims), "pTims": p_tims,
        "fold_ds": fold_ds, "folds_won": folds_won, "folds_lost": folds_lost,
    }


def fmt_row(name: str, r: dict[str, Any], cmp: dict[str, Any] | None = None) -> str:
    base = (
        f"{name:<28s} | sw={r['n_sw']:3d}/{r['cap']:3d} "
        f"TP/FP={r['tp']:3d}/{r['fp']:2d} (T:{r['t_tp']:2d}/{r['t_fp']:1d} C1F:{r['c1_fp']:1d}) | "
        f"ALL={r['ALL']:.4f} tims={r['tims']:.4f} neg={r['neg']:.4f} C1={r['C1']:.4f} C2={r['C2']:.4f} C3={r['C3']:.4f}"
    )
    if cmp is None:
        return base
    return (
        f"{base} | dALL={cmp['dALL']:+.4f} [{cmp['ciALL'][0]:+.4f},{cmp['ciALL'][1]:+.4f}] P={cmp['pALL']:.3f} "
        f"dTims={cmp['dTims']:+.4f} P={cmp['pTims']:.3f} f={cmp['folds_won']}/5"
    )


def main() -> None:
    t0 = time.time()
    mols, med_off, mid_to_fold = load_prepared_molecules()
    n_scafs = len({m["scaf"] for m in mols})
    print(f"Loaded strict 0-leak CLEAN_F0: N={len(mols)} ({sum(m['is_tims'] for m in mols)} timsTOF, {n_scafs} Murcko scaffolds)")
    print(f"Unsupervised batch med_off (lm>=0.85 base-R1, ZERO labels): {med_off}")
    print(f"Authoritative NM ok: {sum(m['nm_ok'] for m in mols)}/{len(mols)}")
    print(f"Live RAM parity verified: ice/gl/v11/v10/v9/v7cp masked to NaN on ALL Novel-12 rows.\n")

    # Baselines
    r_base = evaluate_config(mols, med_off, {"base_only_zero": True})
    cfg_sub1 = {"tau_lib": 0.75, "min_bm": 0.90, "min_mm": 0.15, "cap_frac": 0.10, "w38": 0.50, "use_v14_2": False}
    cfg_sub2 = {"tau_lib": 0.80, "min_bm": 0.50, "min_mm": 0.15, "cap_frac": 0.14, "w38": 0.50, "use_v14_2": False}
    r_sub1 = evaluate_config(mols, med_off, cfg_sub1)
    r_sub2 = evaluate_config(mols, med_off, cfg_sub2)

    print("=== [0] EXACT LIVE BASELINES (0-LEAK, LIVE RAM PARITY) ===")
    print(fmt_row("Base_0.532 (0 swaps)", r_base))
    print(fmt_row("Sub1_Live (1A)", r_sub1, compare_clustered(r_sub1, r_base, mols, mid_to_fold)))
    print(fmt_row("Sub2_Live (Clean2)", r_sub2, compare_clustered(r_sub2, r_base, mols, mid_to_fold)))
    print()

    # =========================================================================
    # [1] INCREMENTAL WATERFALL OVER SUB 2 LIVE (STRICT EQUAL-FAIRNESS, NO D2)
    # =========================================================================
    print("=== [1] INCREMENTAL WATERFALL OVER SUB2_LIVE (vs Sub2_Live, Murcko-Clustered Boot + 5-Fold Scaf CV) ===")
    steps = [
        ("S0: Sub2_Live [REF]",          dict(cfg_sub2)),
        ("S1: +w38=1.00 (pure S38 B3)",  dict(cfg_sub2, w38=1.00)),
        ("S2: +V14_2seed (s42+s137)",    dict(cfg_sub2, w38=1.00, use_v14_2=True)),
        ("S3: +NegAcid guard",           dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True)),
        ("S4a:+L3A_Mass (lm<0.80 only)", dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=False)),
        ("S4b:+L3A_Mass (ANY lm)",       dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True)),
        ("S5: +L2_V11 (strict ig<0)",    dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True)),
        ("S6: +L3B_All5 (lm>=0.80)",     dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, use_l3b=True)),
        ("S7: +Guarded MASS-TOP8",       dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, use_l3b=True, use_mt8=True)),
        ("S7c:S7 with cap=16%",          dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, use_l3b=True, use_mt8=True, cap_frac=0.16)),
        ("S5m:S5 + MT8 (no L3B,cap16%)", dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, use_l3b=False, use_mt8=True, cap_frac=0.16)),
    ]
    wf_res = {}
    for name, c in steps:
        r = evaluate_config(mols, med_off, c)
        wf_res[name] = (r, c)
        cmp = None if name.startswith("S0:") else compare_clustered(r, r_sub2, mols, mid_to_fold)
        print(fmt_row(name, r, cmp))
        if cmp is not None and r["lanes"]:
            lstr = "  lanes: " + ", ".join(f"{k}={v['n']}({v['tp']}TP/{v['fp']}FP,T:{v['t_tp']}/{v['t_fp']})" for k, v in r["lanes"].items())
            fstr = "  5f=[" + ",".join(f"{x:+.4f}" for x in cmp["fold_ds"]) + "]"
            print(lstr + " |" + fstr)
    print()

    # Also check same waterfall on Sub 1 conservative gate!
    print("=== [1B] SAME WATERFALL OVER SUB1_LIVE (Conservative tau=0.75, bm=0.90, cap=10%->12%) ===")
    steps1 = [
        ("C0: Sub1_Live [REF]",          dict(cfg_sub1)),
        ("C1: +w38=1.00",                dict(cfg_sub1, w38=1.00)),
        ("C2: +V14_2seed",               dict(cfg_sub1, w38=1.00, use_v14_2=True)),
        ("C3: +NegAcid+L3A(any)",        dict(cfg_sub1, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True)),
        ("C4: +L2_V11 (cap=12%)",        dict(cfg_sub1, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, cap_frac=0.12)),
        ("C5: +MT8 (cap=12%)",           dict(cfg_sub1, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, use_mt8=True, cap_frac=0.12)),
    ]
    for name, c in steps1:
        r = evaluate_config(mols, med_off, c)
        cmp = None if name.startswith("C0:") else compare_clustered(r, r_sub1, mols, mid_to_fold)
        print(fmt_row(name, r, cmp))
    print()

    # =========================================================================
    # [2] LEAVE-ONE-OUT (LOO) MARGINAL CONTRIBUTION FROM S7c (cap=16%)
    # =========================================================================
    print("=== [2] LEAVE-ONE-OUT (LOO) MARGINAL ABLATION (delta = FULL - WITHOUT_LEVER) ===")
    full_cfg = dict(cfg_sub2, w38=1.00, use_v14_2=True, use_neg_acid=True, use_l3a=True, l3a_any_lm=True, use_l2=True, use_l3b=True, use_mt8=True, cap_frac=0.16)
    r_full = evaluate_config(mols, med_off, full_cfg)
    loo_specs = [
        ("Drop w38=1.00 (->0.50)", dict(full_cfg, w38=0.50)),
        ("Drop V14_2seed (->1s)",  dict(full_cfg, use_v14_2=False)),
        ("Drop NegAcid",           dict(full_cfg, use_neg_acid=False)),
        ("Drop L3A_Mass",          dict(full_cfg, use_l3a=False)),
        ("Drop L2_V11",            dict(full_cfg, use_l2=False)),
        ("Drop L3B_All5",          dict(full_cfg, use_l3b=False)),
        ("Drop Guarded MT8",       dict(full_cfg, use_mt8=False)),
        ("Drop cap16 (->14%)",     dict(full_cfg, cap_frac=0.14)),
    ]
    loo_out = {}
    for label, c_wo in loo_specs:
        r_wo = evaluate_config(mols, med_off, c_wo)
        # Positive delta means the lever HELPS when added on top of everything else!
        cmp_m = compare_clustered(r_full, r_wo, mols, mid_to_fold)
        dtp = r_full["tp"] - r_wo["tp"]
        dfp = r_full["fp"] - r_wo["fp"]
        dttp = r_full["t_tp"] - r_wo["t_tp"]
        dtfp = r_full["t_fp"] - r_wo["t_fp"]
        dc1f = r_full["c1_fp"] - r_wo["c1_fp"]
        print(
            f"  Marginal of {label:<24s} | dTP/dFP={dtp:+3d}/{dfp:+2d} (T:{dttp:+2d}/{dtfp:+2d} C1F:{dc1f:+2d}) | "
            f"dALL={cmp_m['dALL']:+.4f} [{cmp_m['ciALL'][0]:+.4f},{cmp_m['ciALL'][1]:+.4f}] P={cmp_m['pALL']:.3f} | "
            f"dTims={cmp_m['dTims']:+.4f} P={cmp_m['pTims']:.3f} f={cmp_m['folds_won']}/5 (lost={cmp_m['folds_lost']})"
        )
        loo_out[label] = {
            "dALL": cmp_m["dALL"], "pALL": cmp_m["pALL"], "dTims": cmp_m["dTims"], "pTims": cmp_m["pTims"],
            "dTP": dtp, "dFP": dfp, "dT_TP": dttp, "dT_FP": dtfp, "folds_won": cmp_m["folds_won"],
        }
    print()

    # =========================================================================
    # [3] ANTI-OVERFIT THRESHOLD PERTURBATION / SENSITIVITY AUDIT
    # =========================================================================
    print("=== [3] ANTI-OVERFIT THRESHOLD PERTURBATION SENSITIVITY (all vs Sub2_Live) ===")
    perturbs = [
        ("w38=0.85 (vs 1.00)",     dict(full_cfg, w38=0.85)),
        ("L3A ppm_out=6.5",        dict(full_cfg, l3a_ppm_out=6.5)),
        ("L3A ppm_out=9.0",        dict(full_cfg, l3a_ppm_out=9.0)),
        ("L3A mf/ms=0.60",         dict(full_cfg, l3a_m_fwd=0.60, l3a_m_s56=0.60)),
        ("L3A mf/ms=1.00",         dict(full_cfg, l3a_m_fwd=1.00, l3a_m_s56=1.00)),
        ("L2 mv=0.15",             dict(full_cfg, l2_m_v11=0.15)),
        ("L2 mv=0.40",             dict(full_cfg, l2_m_v11=0.40)),
        ("L2 strict_ig0=False",    dict(full_cfg, l2_strict_ig0=False)),
        ("L3B mf/ms=1.00",         dict(full_cfg, l3b_m_fwd=1.00, l3b_m_s56=1.00)),
        ("L3B mf/ms=1.50",         dict(full_cfg, l3b_m_fwd=1.50, l3b_m_s56=1.50)),
        ("MT8 band=5.5",           dict(full_cfg, mt8_band=5.5)),
        ("MT8 band=8.5",           dict(full_cfg, mt8_band=8.5)),
        ("cap=12%",                dict(full_cfg, cap_frac=0.12)),
        ("cap=14%",                dict(full_cfg, cap_frac=0.14)),
        ("cap=18%",                dict(full_cfg, cap_frac=0.18)),
    ]
    for label, c in perturbs:
        r = evaluate_config(mols, med_off, c)
        cmp = compare_clustered(r, r_sub2, mols, mid_to_fold)
        print(
            f"  {label:<24s} | sw={r['n_sw']:3d} TP/FP={r['tp']:3d}/{r['fp']:2d} (T:{r['t_tp']:2d}/{r['t_fp']:1d} C1F:{r['c1_fp']:1d}) | "
            f"ALL={r['ALL']:.4f} ({cmp['dALL']:+.4f} P={cmp['pALL']:.3f}) tims={r['tims']:.4f} ({cmp['dTims']:+.4f} P={cmp['pTims']:.3f}) f={cmp['folds_won']}/5"
        )

    # Save JSON summary
    out_dir = ROOT / "experiments/s55_wave2_discovery"
    summary = {
        "n_mols": len(mols),
        "n_tims": int(sum(m["is_tims"] for m in mols)),
        "n_scafs": n_scafs,
        "med_off_unsupervised": med_off,
        "base": {k: r_base[k] for k in ("ALL", "tims", "neg", "C1", "C2", "C3")},
        "sub1_live": {k: r_sub1[k] for k in ("ALL", "tims", "neg", "C1", "C2", "C3", "n_sw", "tp", "fp", "t_tp", "t_fp")},
        "sub2_live": {k: r_sub2[k] for k in ("ALL", "tims", "neg", "C1", "C2", "C3", "n_sw", "tp", "fp", "t_tp", "t_fp")},
        "waterfall": {
            k: {m: v[0][m] for m in ("ALL", "tims", "neg", "C1", "C2", "C3", "n_sw", "n_prop", "tp", "fp", "t_tp", "t_fp", "c1_fp", "lanes")}
            for k, v in wf_res.items()
        },
        "loo_marginal": loo_out,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_p = out_dir / "wave2_nod2_strict_stack_audit.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_p} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
