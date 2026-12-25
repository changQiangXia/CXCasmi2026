#!/usr/bin/env python3
"""S32 Black-Tech #2 (Explicit Symbolic MS/MS Physics & Neutral-Loss SMARTS) +
Black-Tech #3 (Acquisition-Conditioned Multi-Spectrum Reliability Aggregation & Multi-View Denoising).

100% [CLEAN-INTERNAL], deterministic, zero-NIST, zero-retraining, Kaggle T4 offline-ready!
Reuses `src/s20_xphys_physics.py` cleavage graphs (`smiles_to_graph_and_cleavage`) with ZERO redundant RDKit parsing.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from src.s20_xphys_physics import (
    MAX_ATOMS,
    MAX_FRAGS,
    N_ION_CH,
    compute_frag_channel_gate_np_20,
    get_ion_channel_offsets_20,
    score_forward_20ch,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)
from src.s20_xphys_scores import _collate_parsed_recs, _parse_spec_row

RDLogger.DisableLog("rdApp.*")

# ==============================================================================
# 1. Curated High-Precision MS/MS & Natural-Product Neutral-Loss <-> SMARTS Table
# ==============================================================================
# (name, exact_loss_da, smarts_list, is_highly_specific, is_super_labile_conjugate)
NL_SMARTS_SPECS: list[tuple[str, float, list[str], bool, bool]] = [
    ("hexose", 162.052823, [
        "[#6,O,N][OX2][CH1]1[OX2][CH1]([CH2][OX2H,OX2])[CH1]([OX2H,OX2])[CH1]([OX2H,OX2])[CH1]1[OX2H,OX2]",
        "[OX2][CH1]1[OX2][CH1]([CH2]O)[CH1](O)[CH1](O)[CH1]1O",
    ], True, True),
    ("deoxyhexose", 146.057909, [
        "[OX2][CH1]1[OX2][CH1]([CH3])[CH1]([OX2H,OX2])[CH1]([OX2H,OX2])[CH1]1[OX2H,OX2]",
    ], True, True),
    ("pentose", 132.042259, [
        "[OX2][CH1]1[OX2][CH2][CH1]([OX2H,OX2])[CH1]([OX2H,OX2])[CH1]1[OX2H,OX2]",
        "[OX2][CH1]1[OX2][CH1]([CH2][OX2H,OX2])[CH1]([OX2H,OX2])[CH1]1[OX2H,OX2]",
    ], True, True),
    ("glucuronide", 176.032088, [
        "O=C([OX2H,O-])[CH1]1[OX2][CH1]([OX2])[CH1]([OX2H,OX2])[CH1]([OX2H,OX2])[CH1]1[OX2H,OX2]",
    ], True, True),
    ("sulfate", 79.956815, [
        "[OX2]S(=O)(=O)[OX2H,O-]",
        "[NX3]S(=O)(=O)[OX2H,O-]",
    ], True, True),
    ("phosphate", 79.966331, [
        "[OX2]P(=O)([OX2H,O-])[OX2H,O-]",
        "[OX2]P(=O)([OX2H,O-])[OX2]",
    ], True, True),
    ("h3po4", 97.976895, [
        "[OX2]P(=O)([OX2H,O-])[OX2H,O-]",
    ], True, False),
    ("acetyl", 42.010565, [
        "[OX2,NX3][CX3](=O)[CH3]",
    ], False, False),
    ("co2", 43.989829, [
        "[CX3](=O)[OX2H1,O-]",
        "[CX3](=O)[OX2][#6]",
    ], False, False),
    ("h2o", 18.010565, [
        "[CX4][OX2H]",
        "[CX3](=O)[OX2H]",
    ], False, False),
    ("nh3", 17.026549, [
        "[NX3;H2,H3+]",
    ], True, False),
    ("ch3_rad", 15.023475, [
        "c[OX2][CH3]",
        "[n,N][CH3]",
    ], False, False),
    ("prenyl_c5h8", 68.062600, [
        "[CH2][CH]=[C]([CH3])[CH3]",
        "[CH]([CH3])([CH3])[CH]=[CH]",
    ], True, False),
    ("isobutene_c4h8", 56.062600, [
        "c[CH2][CH]=[C]([CH3])[CH3]",
        "[OX2][CH2][CH]=[C]([CH3])[CH3]",
        "[CX4]([CH3])([CH3])[CH3]",
    ], False, False),
]

_COMPILED_NL_SMARTS: list[tuple[str, float, list[Any], bool, bool]] = [
    (nm, dm, [Chem.MolFromSmarts(p) for p in pats if Chem.MolFromSmarts(p) is not None], spec, lab)
    for nm, dm, pats, spec, lab in NL_SMARTS_SPECS
]


def extract_cand_smarts_flags(smiles: str) -> dict[str, Any] | None:
    """Compute compact substructure & structural fragility descriptors once per unique SMILES."""
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    nl_has = np.zeros(len(_COMPILED_NL_SMARTS), dtype=bool)
    for idx, (_, _, qms, _, _) in enumerate(_COMPILED_NL_SMARTS):
        nl_has[idx] = any(mol.HasSubstructMatch(q) for q in qms)
    n_bonds = max(mol.GetNumBonds(), 1)
    n_rot = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
    n_rings = int(mol.GetRingInfo().NumRings())
    n_arom = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    n_hbd = int(rdMolDescriptors.CalcNumHBD(mol))
    n_hba = int(rdMolDescriptors.CalcNumHBA(mol))
    # Ionizability cues (basic N favors pos; acidic OH/COOH/SO3H/PO4H favors neg)
    has_acid = mol.HasSubstructMatch(Chem.MolFromSmarts("[$([CX3](=O)[OX2H1,O-]),$([SX4](=O)(=O)[OX2H1,O-]),$([PX4](=O)([OX2H1,O-])),$(c[OX2H])]"))
    has_basic_n = mol.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O);!$(N=O)]"))
    return {
        "nl_has": nl_has,
        "rot_frac": float(n_rot) / float(n_bonds),
        "arom_frac": float(n_arom) / float(max(n_rings, 1)),
        "has_acid": float(has_acid),
        "has_basic_n": float(has_basic_n),
        "n_hbd": n_hbd,
        "n_hba": n_hba,
    }


def spectrum_reliability_weight(mz: np.ndarray, it: np.ndarray, prec: float) -> tuple[float, float, int]:
    """Compute information richness of a single MS2 spectrum (fragment intensity fraction, entropy, n_frag_peaks)."""
    tot_i = float(it.sum())
    if tot_i <= 0.0:
        return 0.0, 0.0, 0
    keep = (mz >= 40.0) & (mz < prec - 1.5) & (it > 0.0)
    if not np.any(keep):
        return 0.05, 0.0, 0
    fi = it[keep].astype(np.float64)
    mx = float(fi.max())
    km = fi >= mx * 0.005
    fi = fi[km] if np.any(km) else fi
    frag_frac = float(fi.sum()) / tot_i
    n_pk = int(len(fi))
    p = fi / max(float(fi.sum()), 1e-12)
    ent = float(-np.sum(p * np.log2(np.maximum(p, 1e-12))))
    norm_ent = min(1.0, ent / 4.0)
    # Rich fragmented spectra get strong weight; 1-peak precursor-only spectra get low weight (0.05..1.0)
    w = max(0.05, (0.25 + 0.75 * frag_frac) * math.sqrt(min(n_pk, 25) / 25.0) * (0.35 + 0.65 * norm_ent))
    return float(w), float(frag_frac), n_pk


def select_diverse_spectra_for_fwd(parsed_sp: list[tuple], max_specs: int = 16) -> list[tuple]:
    """Select up to `max_specs` spectra prioritizing BOTH polarities, distinct CE tiers, and highest richness."""
    if len(parsed_sp) <= max_specs:
        return list(parsed_sp)
    # Bucket by (pol_i, ce_tier, aid) and pick richest spectrum per bucket round-robin!
    buckets: dict[tuple, list[tuple[float, int]]] = defaultdict(list)
    for idx, sp in enumerate(parsed_sp):
        mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, lbpi = sp
        ce_t = 0 if ce_m < 25.0 else (1 if ce_m <= 45.0 else 2)
        w, _, _ = spectrum_reliability_weight(mz, it, prec)
        buckets[(pol_i, ce_t, aid)].append((w, idx))
    for k in buckets:
        buckets[k].sort(key=lambda x: -x[0])
    # Alternate polarities first!
    bkeys = sorted(buckets.keys(), key=lambda k: (k[1], -buckets[k][0][0]))
    pos_keys = [k for k in bkeys if k[0] > 0]
    neg_keys = [k for k in bkeys if k[0] < 0]
    interleaved = []
    for i in range(max(len(pos_keys), len(neg_keys))):
        if i < len(pos_keys): interleaved.append(pos_keys[i])
        if i < len(neg_keys): interleaved.append(neg_keys[i])
    chosen = []
    used = set()
    ptr = {k: 0 for k in interleaved}
    while len(chosen) < max_specs:
        progressed = False
        for k in interleaved:
            if ptr[k] < len(buckets[k]):
                idx = buckets[k][ptr[k]][1]
                ptr[k] += 1
                if idx not in used:
                    used.add(idx)
                    chosen.append(parsed_sp[idx])
                    progressed = True
                    if len(chosen) >= max_specs:
                        break
        if not progressed:
            break
    return chosen


def compute_polarity_balanced_weights(parsed_sp: list[tuple]) -> np.ndarray:
    """Compute reliability-weighted AND polarity-balanced weights summing to 1.0 across `parsed_sp`."""
    n = len(parsed_sp)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    raw_w = np.zeros(n, dtype=np.float64)
    pols = np.zeros(n, dtype=np.int32)
    for i, sp in enumerate(parsed_sp):
        w, _, _ = spectrum_reliability_weight(sp[0], sp[1], sp[2])
        raw_w[i] = w
        pols[i] = int(sp[5])
    has_pos = bool(np.any(pols > 0))
    has_neg = bool(np.any(pols < 0))
    out = np.zeros(n, dtype=np.float64)
    if has_pos and has_neg:
        pm = pols > 0
        nm = pols < 0
        out[pm] = 0.5 * raw_w[pm] / max(float(raw_w[pm].sum()), 1e-12)
        out[nm] = 0.5 * raw_w[nm] / max(float(raw_w[nm].sum()), 1e-12)
    else:
        out = raw_w / max(float(raw_w.sum()), 1e-12)
    return out


# ==============================================================================
# 2. Pure Symbolic Bond-Cleavage + Neutral-Loss Physics Scorer (Zero Neural Nets!)
# ==============================================================================
SYM_FEAT_NAMES = [
    "sym_int_cov_all",      # fraction of obs fragment intensity explained by ANY valid cleavage
    "sym_int_cov_lowcost",  # fraction explained by easy low-cost cleavages (depth<=2, cost<=2.4)
    "sym_ss_cov_lowcost",   # mz^0.75 * sqrt(I) weighted low-cost symbolic coverage
    "sym_cost_exp_score",   # intensity-weighted exp(-0.5 * min_cleavage_cost)
    "sym_top5_unexp_pen",   # fraction of top-5 strongest obs peaks UNEXPLAINED (negated so higher=better!)
    "sym_strict8ppm_cov",   # tight 8-ppm intensity coverage
    "sym_parsimony_cov",    # Occam's razor: lowcost_cov / log1p(n_unique_ion_bins / 50)
    "nl_pos_match",         # diagnostic neutral losses BOTH observed & present in SMARTS
    "nl_false_obs_pen",     # specific neutral loss observed (>=5%) yet ABSENT in candidate (negated!)
    "nl_absent_pen",        # super-labile conjugate in candidate yet loss ABSENT at CE>=15 (negated!)
    "ce_frag_consistency",  # precursor-depletion vs structural lability + polarity ionizability match
]


def _score_symbolic_single_spec(
    obs_mzs: np.ndarray,
    obs_ints: np.ndarray,
    prec_mz: float,
    pol: int,
    adduct: str,
    ce_m: float,
    frag_mass: np.ndarray,
    frag_cost: np.ndarray,
    frag_depth: np.ndarray,
    frag_gate: np.ndarray,
    sm_info: dict[str, Any],
) -> np.ndarray:
    """Compute the 11 pure symbolic physics features for one (candidate, spectrum) pair."""
    out = np.zeros(len(SYM_FEAT_NAMES), dtype=np.float64)
    F = len(frag_mass)
    if F == 0 or len(obs_mzs) == 0:
        return out

    # Precursor survival fraction for CE consistency
    tot_all = float(obs_ints.sum())
    prec_mask = (np.abs(obs_mzs - prec_mz) <= 1.5) & (obs_ints > 0.0)
    prec_surv = float(obs_ints[prec_mask].sum()) / max(tot_all, 1e-12)

    keep = (obs_mzs >= 40.0) & (obs_mzs < prec_mz - 1.5) & (obs_ints > 0.0)
    if not np.any(keep):
        return out
    om = obs_mzs[keep].astype(np.float64)
    oi = obs_ints[keep].astype(np.float64)
    mx = float(oi.max())
    if mx <= 0.0:
        return out
    km = oi >= mx * 0.005
    if np.any(km):
        om = om[km]
        oi = oi[km]
    oi_rel_max = oi / mx
    oi_norm = oi / max(float(oi.sum()), 1e-12)

    # All physically valid cleavage ion masses
    offs, _ = get_ion_channel_offsets_20(adduct, pol)
    ion_mz = frag_mass[:, None] + offs[None, :]
    in_rng = (ion_mz >= 40.0) & (ion_mz < prec_mz - 1.5) & frag_gate[:F, :]
    # Effective cleavage cost per (frag, ch): base frag_cost + slight rearrangement penalty for ch>=6
    ch_pen = np.zeros(N_ION_CH, dtype=np.float64)
    ch_pen[0] = 0.25; ch_pen[4] = 0.25  # ±2H shift slightly costlier than ±1H/0H
    ch_pen[6:] = 0.45                   # concerted neutral loss rearrangement
    ion_cost = frag_cost[:F, None].astype(np.float64) + ch_pen[None, :]
    ion_low = ((frag_depth[:F] <= 2) & (frag_cost[:F] <= 2.4))[:, None] & in_rng

    # Collect sorted valid ions & their minimum cleavage cost
    fv = np.flatnonzero(in_rng.ravel())
    if len(fv) > 0:
        pm = ion_mz.ravel()[fv]
        pc = ion_cost.ravel()[fv]
        pl = ion_low.ravel()[fv]
        ord_i = np.argsort(pm, kind="mergesort")
        pm = pm[ord_i]; pc = pc[ord_i]; pl = pl[ord_i]
        # Count unique 10-mDa bins for Occam's razor parsimony
        n_uniq_bins = int(1 + np.sum(np.diff(pm) > 0.010)) if len(pm) > 1 else 1

        # Match each observed peak to ALL predicted ions within tol15 = max(0.005, 15 ppm)
        tol15 = np.maximum(0.005, om * 15e-6)
        tol8 = np.maximum(0.003, om * 8e-6)
        lo = np.searchsorted(pm, om - tol15, side="left")
        hi = np.searchsorted(pm, om + tol15, side="right")

        hit_all = np.zeros(len(om), dtype=bool)
        hit_low = np.zeros(len(om), dtype=bool)
        hit_8 = np.zeros(len(om), dtype=bool)
        min_c = np.full(len(om), 99.0, dtype=np.float64)

        for pi in range(len(om)):
            l0, h0 = int(lo[pi]), int(hi[pi])
            if h0 > l0:
                hit_all[pi] = True
                mc = float(pc[l0:h0].min())
                min_c[pi] = mc
                if np.any(pl[l0:h0]):
                    hit_low[pi] = True
                if float(np.min(np.abs(pm[l0:h0] - om[pi]))) <= tol8[pi]:
                    hit_8[pi] = True

        cov_all = float(oi_norm[hit_all].sum())
        cov_low = float(oi_norm[hit_low].sum())
        cov_8 = float(oi_norm[hit_8].sum())

        w_ss = (om ** 0.75) * np.sqrt(np.maximum(oi_norm, 0.0))
        ss_low = float(w_ss[hit_low].sum()) / max(float(w_ss.sum()), 1e-12)
        cost_exp = float(np.sum(oi_norm[hit_all] * np.exp(-0.5 * min_c[hit_all])))

        # Top-5 strongest observed peaks unexplained penalty (negated -> higher is better!)
        t5_idx = np.argsort(-oi_norm)[: min(5, len(om))]
        t5_unexp = float(oi_norm[t5_idx][~hit_all[t5_idx]].sum()) / max(float(oi_norm[t5_idx].sum()), 1e-12)

        pars_cov = cov_low / math.log1p(max(n_uniq_bins, 1) / 50.0)
        out[0] = cov_all
        out[1] = cov_low
        out[2] = ss_low
        out[3] = cost_exp
        out[4] = -t5_unexp
        out[5] = cov_8
        out[6] = pars_cov

    # Diagnostic Neutral Losses (prec_mz - om) <-> SMARTS consistency
    nl_obs_masses = prec_mz - om
    nl_has = sm_info["nl_has"]
    nl_pos = 0.0
    nl_false = 0.0
    nl_abs = 0.0
    for idx, (_, dm, _, is_spec, is_labile) in enumerate(_COMPILED_NL_SMARTS):
        if dm >= prec_mz - 40.0:
            continue
        tol_nl = max(0.010, prec_mz * 20e-6)
        m_nl = np.abs(nl_obs_masses - dm) <= tol_nl
        obs_rel = float(oi_rel_max[m_nl].max()) if np.any(m_nl) else 0.0
        has_sub = bool(nl_has[idx])
        if obs_rel >= 0.015:
            w_obs = math.log1p(10.0 * obs_rel)
            if has_sub:
                nl_pos += w_obs * (1.5 if is_spec else 0.7)
            elif is_spec and obs_rel >= 0.05:
                nl_false += w_obs
        elif is_labile and has_sub and (ce_m >= 15.0) and (prec_surv < 0.85):
            # Super-labile glycoside/sulfate/phosphate present in candidate, spectrum DID fragment, yet loss is absent!
            nl_abs += 1.0
    out[7] = nl_pos
    out[8] = -nl_false
    out[9] = -nl_abs

    # Structural fragility & polarity ionizability match
    frag_deg = 1.0 - prec_surv  # 0=intact, 1=fully fragmented
    labile_est = min(1.0, 0.5 * sm_info["rot_frac"] + 0.5 * (1.0 - sm_info["arom_frac"]))
    ce_cons = -abs(frag_deg - labile_est)
    pol_match = (0.3 * sm_info["has_basic_n"] if pol > 0 else 0.3 * sm_info["has_acid"])
    out[10] = ce_cons + pol_match
    return out


def compute_symbolic_physics_features(
    spec_rows_by_mid: dict[str, list[Any]],
    cands_by_mid: dict[str, list[str]],
    rec_cache: dict[str, dict | None] | None = None,
    sm_cache: dict[str, dict | None] | None = None,
    max_specs: int = 16,
) -> tuple[dict[str, dict[str, np.ndarray]], dict]:
    """Compute the 11-dim reliability-weighted symbolic MS/MS physics vector for every (mid, smiles)."""
    t0 = time.time()
    uniq_smis: set[str] = set()
    for cs in cands_by_mid.values():
        uniq_smis.update(cs)
    if rec_cache is None:
        rec_cache = {}
    if sm_cache is None:
        sm_cache = {}
    for s in uniq_smis:
        if s not in rec_cache:
            rec = smiles_to_graph_and_cleavage(s, max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
            if rec is not None:
                rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
            rec_cache[s] = rec
        if s not in sm_cache:
            sm_cache[s] = extract_cand_smarts_flags(s)
    t_parse = time.time() - t0

    out: dict[str, dict[str, np.ndarray]] = {}
    n_ok = 0
    for mid, cs in cands_by_mid.items():
        raw_rows = spec_rows_by_mid.get(mid, [])
        if not raw_rows:
            continue
        parsed_all = [p for p in (_parse_spec_row(r) for r in raw_rows[:48]) if p is not None]
        if not parsed_all:
            continue
        sel_sp = select_diverse_spectra_for_fwd(parsed_all, max_specs=max_specs)
        ws = compute_polarity_balanced_weights(sel_sp)

        # Precompute channel gates per unique (ad_s, pol_i) for this molecule's valid candidates
        valid_cs = list(dict.fromkeys([s for s in cs if rec_cache.get(s) is not None and sm_cache.get(s) is not None]))
        if not valid_cs:
            continue
        gate_cache: dict[tuple[str, int, str], np.ndarray] = {}
        mol_out: dict[str, np.ndarray] = {}
        for s in valid_cs:
            rec = rec_cache[s]
            sm_i = sm_cache[s]
            acc = np.zeros(len(SYM_FEAT_NAMES), dtype=np.float64)
            for sp, w in zip(sel_sp, ws):
                if w <= 0.0:
                    continue
                mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, lbpi = sp
                gk = (s, pol_i, ad_s)
                if gk not in gate_cache:
                    _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
                    gate_cache[gk] = compute_frag_channel_gate_np_20(rec["m_ret_np"], rec["atom_cat"][:, 0], ch_act_np)
                v = _score_symbolic_single_spec(
                    mz, it.astype(np.float64), prec, pol_i, ad_s, ce_m,
                    rec["frag_mass"], rec["frag_cost"], rec["frag_depth"], gate_cache[gk], sm_i,
                )
                acc += float(w) * v
            mol_out[s] = acc.astype(np.float32)
        out[mid] = mol_out
        n_ok += 1

    return out, dict(n_mols=n_ok, n_uniq=len(uniq_smis), parse_s=round(t_parse, 2), total_s=round(time.time() - t0, 2))


# ==============================================================================
# 3. Black-Tech #3: Acquisition-Conditioned Multi-Spectrum + Multi-View XPhys Scorer
# ==============================================================================
@torch.inference_mode()
def score_molecules_xphys_multiview(
    spec_rows_by_mid: dict[str, list[Any]],
    cands_by_mid: dict[str, list[str]],
    models: list[Any],
    device: str = "cuda",
    max_specs_fwd: int = 16,
) -> tuple[dict[str, list[dict[str, dict[str, float]]]], dict]:
    """Single GPU forward pass returning 4 zero-retrain aggregation views per model:
      - `orig_avg`:   exact legacy unweighted average (0.55*c75 + 0.45*sent, obs_min_rel=0.002, ppm=15)
      - `acq_relw`:   reliability-weighted + polarity-balanced across diverse CE/polarity spectra
      - `clean_mv`:   reliability-weighted + polarity-balanced on denoised view (obs_min_rel=0.015, ppm=10)
      - `blend_mv`:   0.60 * acq_relw + 0.40 * clean_mv (multi-view!)
      - `min_cons`:   worst-spectrum score across top informative spectra (consistency signal!)
    """
    t0 = time.time()
    dev = torch.device(device)
    n_models = len(models)
    for mdl in models:
        mdl.eval()

    uniq_smis: set[str] = set()
    for cs in cands_by_mid.values():
        uniq_smis.update(cs)
    rec_cache: dict[str, dict | None] = {}
    for s in uniq_smis:
        rec = smiles_to_graph_and_cleavage(s, max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        if rec is not None:
            rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
        rec_cache[s] = rec
    t_parse = time.time() - t0

    views = ("orig_avg", "acq_relw", "clean_mv", "blend_mv", "min_cons")
    res: dict[str, list[dict[str, dict[str, float]]]] = {vn: [{} for _ in range(n_models)] for vn in views}
    n_ok = 0

    for mid, cs in cands_by_mid.items():
        raw_rows = spec_rows_by_mid.get(mid, [])
        if not raw_rows or len(cs) < 2:
            continue
        parsed_all = [p for p in (_parse_spec_row(r) for r in raw_rows[:48]) if p is not None]
        if not parsed_all:
            continue
        sel_sp = select_diverse_spectra_for_fwd(parsed_all, max_specs=max_specs_fwd)
        ws = compute_polarity_balanced_weights(sel_sp)

        valid_cs = list(dict.fromkeys([s for s in cs if rec_cache.get(s) is not None]))
        if len(valid_cs) < 2:
            continue
        recs = [rec_cache[s] for s in valid_cs]
        K = len(valid_cs)
        mb = _collate_parsed_recs(recs, dev)

        # Group selected spectra by rounded condition (preserving original index to align weights!)
        cgroups: dict[tuple, list[tuple[int, np.ndarray, np.ndarray, float]]] = defaultdict(list)
        for si, sp in enumerate(sel_sp):
            mz, it, prec, aid, ad_s, pol_i, ce_m, ce_s, is_st, lbpi = sp
            key = (aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, round(ce_s / 10.0) * 10.0, int(is_st > 0.5), round(prec, 1))
            cgroups[key].append((si, mz, it, prec))

        # Precompute channel gates ONCE per condition across all models
        cond_gates = {}
        for key in cgroups:
            _, ad_s, pol_i = key[:3]
            _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
            cond_gates[key] = (
                ch_act_np,
                [compute_frag_channel_gate_np_20(recs[ci]["m_ret_np"], recs[ci]["atom_cat"][:, 0], ch_act_np) for ci in range(K)],
            )

        n_s = len(sel_sp)
        for mi, mdl in enumerate(models):
            ha, gm, adj = mdl.encode_graphs(mb)
            mat_raw = np.zeros((n_s, K), dtype=np.float64)
            mat_cln = np.zeros((n_s, K), dtype=np.float64)
            for key, spl in cgroups.items():
                aid, ad_s, pol_i, ce_r, cs_r, st_i, pr_r = key
                ch_act_np, fg_list = cond_gates[key]
                ch_act_t = torch.from_numpy(ch_act_np).to(dev).unsqueeze(0).expand(K, -1)
                probs, _ = mdl.forward_predict(
                    ha, mb["a_valid"], gm, adj, mb["atom_cat"][:, :, 0],
                    mb["m_ret"], mb["frag_feat"], mb["f_valid"],
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), float(ce_r), dtype=torch.float32, device=dev),
                    torch.full((K,), float(cs_r), dtype=torch.float32, device=dev),
                    torch.full((K,), float(st_i), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pr_r), dtype=torch.float32, device=dev),
                    ch_act_t,
                )
                probs_np = probs.float().cpu().numpy()
                for si, mz, it, prec in spl:
                    it64 = it.astype(np.float64)
                    for ci in range(K):
                        nf = recs[ci]["n_frags"]
                        c75_r, se_r = score_forward_20ch(
                            mz, it64, prec, pol_i, ad_s, recs[ci]["frag_mass"], fg_list[ci], probs_np[ci, :nf, :],
                            ppm_tol=15.0, obs_min_rel=0.002,
                        )
                        c75_c, se_c = score_forward_20ch(
                            mz, it64, prec, pol_i, ad_s, recs[ci]["frag_mass"], fg_list[ci], probs_np[ci, :nf, :],
                            ppm_tol=10.0, obs_min_rel=0.015,
                        )
                        mat_raw[si, ci] = 0.55 * c75_r + 0.45 * se_r
                        mat_cln[si, ci] = 0.55 * c75_c + 0.45 * se_c

            v_orig = mat_raw.mean(axis=0)
            v_acqw = (ws[:, None] * mat_raw).sum(axis=0)
            v_clnw = (ws[:, None] * mat_cln).sum(axis=0)
            v_blnd = 0.60 * v_acqw + 0.40 * v_clnw
            # Consistency: min score across spectra carrying >= 50% of max weight
            hi_w = ws >= (0.5 * float(ws.max()))
            v_minc = mat_raw[hi_w].min(axis=0) if np.any(hi_w) else v_orig

            for vn, vec in (
                ("orig_avg", v_orig), ("acq_relw", v_acqw), ("clean_mv", v_clnw),
                ("blend_mv", v_blnd), ("min_cons", v_minc),
            ):
                res[vn][mi][mid] = {s: float(vec[ci]) for ci, s in enumerate(valid_cs)}
        n_ok += 1

    return res, dict(n_models=n_models, n_mols=n_ok, parse_s=round(t_parse, 2), total_s=round(time.time() - t0, 2))
