#!/usr/bin/env python3
"""Production offline-safe Kaggle runtime for Wave-5 Strong Candidates:
  - `S7-v5 Pure-MS2 Fortress` (100% ZERO Bio-Prior)
  - `S8-v5 Hybrid` (MS2-Consensus-Gated Bio-Prior, ZERO on Class-1)

Built cleanly on top of our proven zero-skew `baseline-0517` runtime (`frozen_candidate_evidence.parquet`,
`effective_query_spectra.parquet`, live `ice_out.json` / `gl_out.json`):
  1. 100% Pure-FP32 inference on Kaggle P100/T4 (ZERO `bfloat16`, ZERO FP16 Fourier phase/NaN risk!).
  2. Full 5-fold Orthogonal MS2 Ensemble:
       - `RawPeak-FLARE` (5-fold, 100% Zero-DreaMS raw-peak+NL Transformer <-> 2D GINE/32-substructure!)
         with Polarity-Balanced Quality-Weighted multi-spectrum aggregation!
       - `DreaMS-v5-FastGINE` (5-fold, ALL 1.65M clean spectra + CE/Inst/BPI_z + Bidir Cross-Polarity + 5-layer GINE)
       - `DreaMS-v4-OmniRep` (5-fold) + `DreaMS-v3` (5-fold) — single FP32 DreaMS backbone forward pass!
       - `Unlocked FRNet` (`fr_score`)
       - Drift-calibrated continuous Gaussian mass prior (`phys_mass_prior_mean`, Phase 3 survivor)
       - `Adduct/BPI-SMARTS` (`adduct_smarts_total_compat_z`)
  3. Zero-Eyeballing Stage-A `ms2_omni_v5` + Stage-B Coupling + `2-isomer continuous tanh arbitration`
     (eliminates `kozykappa`'s exact-tie bug!) + `Top-K Tail-Lock` + Query-Level Class-1 Guard (`12/12` smoke guard!)
     + Strict RDKit Tautomer-Canonical `metric_key` Dedup Backfill!
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from adduct_physics import build_adduct_physics_features
    from dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID, DreaMSV5TunedNet
    from metric_key_dedup import metric_key as strict_metric_key
    from mol_graph_cache import build_packed_graph_store, collate_packed_graphs
    from rawpeak_flare_arch import RawPeakFLARENet
    from smooth_physics import compute_drift_mass_prior_fast
    from wave3_runtime import (
        _build_spec_dict,
        _estimate_nm_v3,
        _extract_dreams_backbone_embeddings,
        _find_asset,
        _load_dreams_v2_v3_pack,
        _load_json_dict,
        _load_query_spectra,
        _lookup_bioprior_v3,
        _mk_mass_formula,
        _score_fr_smiles_batch,
        _score_smiles_with_dreams_pack,
    )
    from wave4_runtime import _load_dreams_v4_pack, _score_smiles_with_v4_pack
    from wave5_debiased_fusion import (
        apply_top_k_tail_lock,
        apply_two_isomer_tanh_arbitration,
        combine_with_renorm,
        exact_normal_quantile_group,
        safe_group_z,
    )
except ImportError:
    from src.adduct_physics import build_adduct_physics_features
    from src.dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID, DreaMSV5TunedNet
    from src.metric_key_dedup import metric_key as strict_metric_key
    from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
    from src.rawpeak_flare_arch import RawPeakFLARENet
    from src.smooth_physics import compute_drift_mass_prior_fast
    from src.wave3_runtime import (
        _build_spec_dict,
        _estimate_nm_v3,
        _extract_dreams_backbone_embeddings,
        _find_asset,
        _load_dreams_v2_v3_pack,
        _load_json_dict,
        _load_query_spectra,
        _lookup_bioprior_v3,
        _mk_mass_formula,
        _score_fr_smiles_batch,
        _score_smiles_with_dreams_pack,
    )
    from src.wave4_runtime import _load_dreams_v4_pack, _score_smiles_with_v4_pack
    from src.wave5_debiased_fusion import (
        apply_top_k_tail_lock,
        apply_two_isomer_tanh_arbitration,
        combine_with_renorm,
        exact_normal_quantile_group,
        safe_group_z,
    )

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
MAX_PEAKS = 150
HIGH_MZ_BINS = 16


def _safe_float(val: Any, default: float = float("nan")) -> float:
    if val is None:
        return default
    try:
        fv = float(val)
        return fv if math.isfinite(fv) else default
    except (TypeError, ValueError):
        return default


def _map_instrument_group(val: object) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "Other"
    s = str(val).strip().lower()
    if not s or s == "none":
        return "Other"
    if "timstof" in s:
        return "timsTOF"
    if "orbitrap" in s or "qft" in s or "ft" in s:
        return "ITFT" if "itft" in s else "Orbitrap"
    if "qtof" in s or "tof" in s:
        return "QTOF"
    return "Other"


def _parse_ce_mean(ce_ev: object, ce_orig: object) -> tuple[float, float]:
    vals: list[float] = []
    if ce_ev is not None:
        try:
            for x in ce_ev:
                fx = abs(_safe_float(x, float("nan")))
                if math.isfinite(fx) and 0.0 <= fx <= 300.0:
                    vals.append(fx)
        except TypeError:
            pass
    if not vals and ce_orig is not None and not (isinstance(ce_orig, float) and math.isnan(ce_orig)):
        for tok in _NUM_RE.findall(str(ce_orig)):
            fx = abs(float(tok))
            if math.isfinite(fx) and 0.0 <= fx <= 300.0:
                vals.append(fx)
    if not vals:
        return 0.0, 0.0
    arr = sorted(set(round(v, 1) for v in vals))
    return float(sum(arr) / len(arr)), 1.0


def _extract_top_peaks_rt(
    mzs_raw: object,
    ints_raw: object,
    max_peaks: int = MAX_PEAKS,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, float, float]:
    mz = np.asarray(mzs_raw, dtype=np.float32)
    it = np.asarray(ints_raw, dtype=np.float32)
    if mz.size == 0 or it.size == 0 or mz.size != it.size:
        return (
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float32),
            0,
            np.zeros(HIGH_MZ_BINS, dtype=np.float32),
            0.0,
            0.0,
        )
    valid = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
    if not np.all(valid):
        mz, it = mz[valid], it[valid]
    n = mz.size
    if n == 0:
        return (
            np.zeros(max_peaks, dtype=np.float32),
            np.zeros(max_peaks, dtype=np.float32),
            0,
            np.zeros(HIGH_MZ_BINS, dtype=np.float32),
            0.0,
            0.0,
        )
    it_norm = it / float(it.max())
    max_mz = float(mz.max())
    snr_proxy = float(math.log1p(1.0 / max(float(np.median(it_norm)), 1e-4)))

    hi_summary = np.zeros(HIGH_MZ_BINS, dtype=np.float32)
    hi_mask = mz > 1000.0
    if np.any(hi_mask):
        hi_mz = mz[hi_mask]
        hi_sq = np.sqrt(it_norm[hi_mask])
        bins = np.clip(((hi_mz - 1000.0) / 100.0).astype(np.int64), 0, HIGH_MZ_BINS - 1)
        np.maximum.at(hi_summary, bins, hi_sq)

    if n > max_peaks:
        prio = np.sqrt(it_norm) * (1.0 + 0.15 * np.log1p(mz))
        top_idx = np.argpartition(prio, -max_peaks)[-max_peaks:]
        mz_sel, it_sel = mz[top_idx], it_norm[top_idx]
        order = np.argsort(mz_sel, kind="mergesort")
        mz_sel, it_sel = mz_sel[order], it_sel[order]
        k = max_peaks
    else:
        order = np.argsort(mz, kind="mergesort")
        mz_sel, it_sel = mz[order], it_norm[order]
        k = n

    out_mz = np.zeros(max_peaks, dtype=np.float32)
    out_it = np.zeros(max_peaks, dtype=np.float32)
    out_mz[:k] = mz_sel
    out_it[:k] = it_sel
    return out_mz, out_it, int(k), hi_summary, max_mz, snr_proxy


def _featurize_skip_fp_2751_rt(smiles_list: list[str]) -> np.ndarray:
    """Bit-for-bit identical 2751-d Skip-FP matching `scripts/build_wave5_mol_graph_cache.py`."""
    m1_bits, m2_bits, maccs_bits, phys_dims = 512, 2048, 167, 24
    skip_dim = m1_bits + m2_bits + maccs_bits + phys_dims
    mgen1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=m1_bits, includeChirality=False)
    mgen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=m2_bits, includeChirality=False)
    p_carboxyl = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
    p_phenol = Chem.MolFromSmarts("[OX2H]c")
    p_amine = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N-C=O);!$([n])]")
    p_hydroxyl = Chem.MolFromSmarts("[OX2H]")
    p_ester = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]")
    p_amide = Chem.MolFromSmarts("[NX3][CX3](=O)")

    out = np.zeros((len(smiles_list), skip_dim), dtype=np.float32)
    off1, off2, off3 = m1_bits, m1_bits + m2_bits, m1_bits + m2_bits + maccs_bits
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        out[i, :off1] = np.log1p(mgen1.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        out[i, off1:off2] = np.log1p(mgen2.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        on = list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())
        if on:
            out[i, off2 + np.asarray(on, dtype=np.int64)] = 1.0
        mw = float(Descriptors.ExactMolWt(mol))
        nh = max(mol.GetNumHeavyAtoms(), 1)
        syms = [a.GetSymbol() for a in mol.GetAtoms()]
        n_c, n_n, n_o = syms.count("C"), syms.count("N"), syms.count("O")
        n_s, n_p = syms.count("S"), syms.count("P")
        n_hal = sum(1 for s in syms if s in ("F", "Cl", "Br", "I"))
        n_h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
        dbe = max(0.0, n_c - 0.5 * (n_h + n_hal) + 0.5 * n_n + 1.0)
        out[i, off3 : off3 + phys_dims] = np.array(
            [
                mw / 1000.0,
                nh / 60.0,
                n_c / nh,
                n_n / nh,
                n_o / nh,
                n_s / nh,
                n_p / nh,
                n_hal / nh,
                dbe / 25.0,
                Descriptors.NumAromaticRings(mol) / 6.0,
                Descriptors.NumAliphaticRings(mol) / 6.0,
                Descriptors.FractionCSP3(mol),
                Descriptors.TPSA(mol) / 250.0,
                np.clip(Descriptors.MolLogP(mol), -5.0, 10.0) / 10.0,
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 15.0,
                Descriptors.NumRotatableBonds(mol) / 15.0,
                1.0 if mol.HasSubstructMatch(p_carboxyl) else 0.0,
                1.0 if mol.HasSubstructMatch(p_phenol) else 0.0,
                1.0 if mol.HasSubstructMatch(p_amine) else 0.0,
                1.0 if mol.HasSubstructMatch(p_hydroxyl) else 0.0,
                1.0 if mol.HasSubstructMatch(p_ester) else 0.0,
                1.0 if mol.HasSubstructMatch(p_amide) else 0.0,
                np.log1p(mw) / 8.0,
            ],
            dtype=np.float32,
        )
    return out


def _prepare_wave5_spec_tensors(qs_df: pd.DataFrame) -> dict[str, Any]:
    N = len(qs_df)
    peaks_mz = np.zeros((N, MAX_PEAKS), dtype=np.float32)
    peaks_int = np.zeros((N, MAX_PEAKS), dtype=np.float32)
    peaks_len = np.zeros(N, dtype=np.int32)
    high_mz = np.zeros((N, HIGH_MZ_BINS), dtype=np.float32)
    ce_ev = np.zeros(N, dtype=np.float32)
    ce_valid = np.zeros(N, dtype=np.float32)
    pol = np.zeros(N, dtype=np.int64)
    ad = np.zeros(N, dtype=np.int64)
    inst = np.zeros(N, dtype=np.int64)
    prec = np.zeros(N, dtype=np.float32)
    scalars = np.zeros((N, 6), dtype=np.float32)
    bpi_log = np.full(N, np.nan, dtype=np.float64)

    for i, r in enumerate(qs_df.itertuples(index=False)):
        omz, oit, ok, ohi, omax, osnr = _extract_top_peaks_rt(r.ms2_mzs, r.ms2_normalized_intensities, MAX_PEAKS)
        peaks_mz[i], peaks_int[i], peaks_len[i], high_mz[i] = omz, oit, ok, ohi
        pr = _safe_float(getattr(r, "precursor_mz", 0.0), 0.0)
        prec[i] = pr
        cm, cv = _parse_ce_mean(getattr(r, "collision_energy_ev", None), getattr(r, "collision_energy_orig", None))
        ce_ev[i], ce_valid[i] = cm, cv
        pol[i] = 1 if "neg" in str(getattr(r, "ionization_mode", "positive")).lower() else 0
        ad[i] = ADDUCT_TO_ID_V5.get(str(getattr(r, "adduct", "")), ADDUCT_TO_ID_V5["OTHER"])
        inst[i] = INSTRUMENT_TO_ID.get(_map_instrument_group(getattr(r, "instrument_type", None)), INSTRUMENT_TO_ID["Other"])
        bpi = _safe_float(getattr(r, "base_peak_intensity", None), float("nan"))
        if math.isfinite(bpi) and bpi > 0.0:
            bpi_log[i] = math.log1p(bpi)
        n_raw = len(r.ms2_mzs) if r.ms2_mzs is not None else ok
        scalars[i] = [
            math.log1p(max(prec[i], 0.0)) / 8.0,
            0.0,
            1.0 if math.isfinite(bpi_log[i]) else 0.0,
            math.log1p(n_raw) / 8.0,
            osnr / 10.0,
            1.0 if omax > 1000.0 else 0.0,
        ]

    # Within-instrument BPI z-score (test-batch standardized, zero labels!)
    fin_bpi = np.isfinite(bpi_log)
    if np.sum(fin_bpi) >= 10:
        mu = float(np.mean(bpi_log[fin_bpi]))
        sd = max(float(np.std(bpi_log[fin_bpi])), 1e-3)
        scalars[fin_bpi, 1] = np.clip((bpi_log[fin_bpi] - mu) / sd, -4.0, 4.0).astype(np.float32)

    mid_to_specs: dict[str, list[int]] = {}
    for i, m in enumerate(qs_df["molecule_id"].astype(str).tolist()):
        mid_to_specs.setdefault(m, []).append(i)

    return {
        "peaks_mz": peaks_mz,
        "peaks_int": peaks_int,
        "peaks_len": peaks_len,
        "high_mz": high_mz,
        "ce_ev": ce_ev,
        "ce_valid": ce_valid,
        "pol": pol,
        "ad": ad,
        "inst": inst,
        "prec": prec,
        "scalars": scalars,
        "mid_to_specs": {m: np.asarray(v, dtype=np.int64) for m, v in mid_to_specs.items()},
    }


@torch.inference_mode()
def _score_rawpeak_flare_5fold(
    cand_df: pd.DataFrame,
    spec_pack: dict[str, Any],
    gstore: dict[str, np.ndarray],
    row_si: np.ndarray,
    flare_dir: Path,
    device: torch.device,
    *,
    aggregation: str = "polarity_balanced_mean",
    max_specs_per_mol: int = 8,
) -> np.ndarray:
    """100% Pure-FP32 5-fold RawPeak-FLARE scoring (P100/T4 safe, ZERO BF16!)."""
    ckpts = sorted(flare_dir.glob("rawpeak_flare_fold*.pt"))
    assert ckpts, f"No RawPeak-FLARE checkpoints found in {flare_dir}!"
    mids = cand_df["molecule_id"].astype(str).unique().tolist()
    mid_to_i = {m: i for i, m in enumerate(mids)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64)

    # Gather up to max_specs_per_mol balanced spectra per molecule
    sel_specs: list[int] = []
    mol_slices: list[tuple[int, int]] = []
    for m in mids:
        s_arr = spec_pack["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64))
        st = len(sel_specs)
        if len(s_arr) > max_specs_per_mol:
            ps = s_arr[spec_pack["pol"][s_arr] == 0]
            ns = s_arr[spec_pack["pol"][s_arr] == 1]
            if len(ps) > 0 and len(ns) > 0:
                kn = min(len(ns), max(1, max_specs_per_mol // 2))
                kp = min(len(ps), max_specs_per_mol - kn)
                chosen = np.concatenate([ps[:kp], ns[:kn]])
            else:
                chosen = s_arr[:max_specs_per_mol]
        else:
            chosen = s_arr
        sel_specs.extend(chosen.tolist())
        mol_slices.append((st, len(sel_specs)))

    sel_idx = np.asarray(sel_specs, dtype=np.int64)
    sel_pol = spec_pack["pol"][sel_idx]
    sel_qwt = np.sqrt(np.log1p(np.maximum(spec_pack["peaks_len"][sel_idx].astype(np.float64), 1.0)))

    pair_row, pair_sp, pair_c, pair_pol, pair_qw = [], [], [], [], []
    for r_i, (qi, si) in enumerate(zip(row_qi.tolist(), row_si.tolist())):
        s0, s1 = mol_slices[qi]
        for sp_pos in range(s0, s1):
            pair_row.append(r_i)
            pair_sp.append(sp_pos)
            pair_c.append(si)
            pair_pol.append(int(sel_pol[sp_pos]))
            pair_qw.append(float(sel_qwt[sp_pos]))

    p_row = np.asarray(pair_row, dtype=np.int64)
    p_sp = np.asarray(pair_sp, dtype=np.int64)
    p_c = np.asarray(pair_c, dtype=np.int64)
    p_pol = np.asarray(pair_pol, dtype=np.int64)
    p_qw = np.asarray(pair_qw, dtype=np.float64)

    n_u = len(gstore["node_ptr"]) - 1
    ens = np.zeros(len(cand_df), dtype=np.float64)

    for cp in ckpts:
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = RawPeakFLARENet(
            d_model=int(ck.get("d_model", 192)),
            n_heads=4,
            peak_layers=2,
            cross_layers=2,
            gine_layers=4,
            dropout=0.0,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        # Encode spectra in pure FP32
        pt_l, pp_l = [], []
        for i in range(0, len(sel_idx), 256):
            si = sel_idx[i : i + 256]
            pt, pp, _ = model.encode_peaks(
                torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
            )
            pt_l.append(pt.cpu())
            pp_l.append(pp.cpu())
        P_TOK = torch.cat(pt_l, dim=0)
        P_PAD = torch.cat(pp_l, dim=0)
        P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

        # Encode unique candidate graphs in pure FP32
        ct_l, cp_l = [], []
        for i in range(0, n_u, 512):
            idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
            ct, cpad, _ = model.encode_candidates(gb)
            ct_l.append(ct.cpu())
            cp_l.append(cpad.cpu())
        C_TOK = torch.cat(ct_l, dim=0)
        C_PAD = torch.cat(cp_l, dim=0)

        # Score pairs in microbatches (pure FP32, low VRAM!)
        pair_sc = np.empty(len(p_row), dtype=np.float64)
        for i in range(0, len(p_row), 1024):
            sb = p_sp[i : i + 1024]
            cb_i = p_c[i : i + 1024]
            sc = model.score_pairs(
                P_TOK[sb].to(device),
                P_PAD[sb].to(device),
                P_HMZ[sb].to(device),
                C_TOK[cb_i].to(device),
                C_PAD[cb_i].to(device),
            )
            pair_sc[i : i + 1024] = sc.cpu().numpy().astype(np.float64)

        if aggregation == "polarity_balanced_mean":
            pos_m = p_pol == 0
            neg_m = p_pol == 1
            pos_num = np.zeros(len(cand_df), dtype=np.float64)
            pos_den = np.zeros(len(cand_df), dtype=np.float64)
            neg_num = np.zeros(len(cand_df), dtype=np.float64)
            neg_den = np.zeros(len(cand_df), dtype=np.float64)
            if np.any(pos_m):
                np.add.at(pos_num, p_row[pos_m], pair_sc[pos_m] * p_qw[pos_m])
                np.add.at(pos_den, p_row[pos_m], p_qw[pos_m])
            if np.any(neg_m):
                np.add.at(neg_num, p_row[neg_m], pair_sc[neg_m] * p_qw[neg_m])
                np.add.at(neg_den, p_row[neg_m], p_qw[neg_m])
            has_p = pos_den > 0
            has_n = neg_den > 0
            s_p = np.where(has_p, pos_num / np.maximum(pos_den, 1e-12), 0.0)
            s_n = np.where(has_n, neg_num / np.maximum(neg_den, 1e-12), 0.0)
            fold_s = np.where(has_p & has_n, 0.5 * (s_p + s_n), np.where(has_p, s_p, np.where(has_n, s_n, np.nan)))
        else:
            tot_num = np.zeros(len(cand_df), dtype=np.float64)
            tot_den = np.zeros(len(cand_df), dtype=np.float64)
            np.add.at(tot_num, p_row, pair_sc)
            np.add.at(tot_den, p_row, 1.0)
            fold_s = np.where(tot_den > 0, tot_num / np.maximum(tot_den, 1.0), np.nan)

        ens += np.nan_to_num(fold_s, nan=0.0) / float(len(ckpts))
        del model, P_TOK, P_PAD, C_TOK, C_PAD
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return ens.astype(np.float32)


@torch.inference_mode()
def _score_dreams_v5_fast_gine_5fold(
    cand_df: pd.DataFrame,
    spec_pack: dict[str, Any],
    spec_embs: np.ndarray,
    gstore: dict[str, np.ndarray],
    skip_fp_2751: np.ndarray,
    row_si: np.ndarray,
    v5_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """100% Pure-FP32 5-fold DreaMS-v5-FastGINE scoring (P100/T4 safe!)."""
    ckpts = sorted(v5_dir.glob("dreams_v5_fast_gine_fold*.pt"))
    assert ckpts, f"No DreaMS-v5-FastGINE checkpoints found in {v5_dir}!"
    mids = cand_df["molecule_id"].astype(str).unique().tolist()
    mid_to_i = {m: i for i, m in enumerate(mids)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64)

    N_m = len(mids)
    max_k = 16
    se = np.zeros((N_m, max_k, 1024), dtype=np.float32)
    ce_ev = np.zeros((N_m, max_k), dtype=np.float32)
    ce_val = np.zeros((N_m, max_k), dtype=np.float32)
    pol = np.zeros((N_m, max_k), dtype=np.int64)
    ad = np.zeros((N_m, max_k), dtype=np.int64)
    inst = np.zeros((N_m, max_k), dtype=np.int64)
    sc = np.zeros((N_m, max_k, 6), dtype=np.float32)
    hmz = np.zeros((N_m, max_k, 16), dtype=np.float32)
    vmask = np.zeros((N_m, max_k), dtype=bool)
    m_pos = np.zeros((N_m, 1024), dtype=np.float32)
    m_neg = np.zeros((N_m, 1024), dtype=np.float32)
    has_pos = np.zeros(N_m, dtype=bool)
    has_neg = np.zeros(N_m, dtype=bool)

    has_any = np.zeros(N_m, dtype=bool)
    for bi, m in enumerate(mids):
        s_all = spec_pack["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64))
        if len(s_all) == 0:
            # Keep slot 0 unmasked to avoid all-masked Transformer NaN; zeroed after encoding!
            vmask[bi, 0] = True
            continue
        has_any[bi] = True
        if len(s_all) > max_k:
            ps = s_all[spec_pack["pol"][s_all] == 0]
            ns = s_all[spec_pack["pol"][s_all] == 1]
            if len(ps) > 0 and len(ns) > 0:
                kn = min(len(ns), max(1, max_k // 2))
                kp = min(len(ps), max_k - kn)
                sel = np.concatenate([ps[:kp], ns[:kn]])
            else:
                sel = s_all[:max_k]
        else:
            sel = s_all
        L = len(sel)
        embs = spec_embs[sel].astype(np.float32)
        p_arr = spec_pack["pol"][sel]
        se[bi, :L] = embs
        ce_ev[bi, :L] = spec_pack["ce_ev"][sel]
        ce_val[bi, :L] = spec_pack["ce_valid"][sel]
        pol[bi, :L] = p_arr
        ad[bi, :L] = spec_pack["ad"][sel]
        inst[bi, :L] = spec_pack["inst"][sel]
        sc[bi, :L] = spec_pack["scalars"][sel]
        hmz[bi, :L] = spec_pack["high_mz"][sel]
        vmask[bi, :L] = True
        pm = p_arr == 0
        nm = p_arr == 1
        if np.any(pm):
            has_pos[bi] = True
            m_pos[bi] = embs[pm].mean(axis=0)
        if np.any(nm):
            has_neg[bi] = True
            m_neg[bi] = embs[nm].mean(axis=0)

    bin_2727 = (skip_fp_2751[:, :2727] > 0).astype(np.float32)
    n_u = len(skip_fp_2751)
    cos_ens = np.zeros(len(cand_df), dtype=np.float64)
    fp_ens = np.zeros(len(cand_df), dtype=np.float64)

    for cp in ckpts:
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = DreaMSV5TunedNet(
            base_dreams_model=None,
            embed_dim=512,
            set_dim=768,
            gine_dim=256,
            gine_layers=5,
            dropout=0.0,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        qz_p, qfp_p = [], []
        for i in range(0, N_m, 256):
            qz, qfpl = model.encode_spectrum_set(
                torch.as_tensor(se[i : i + 256], device=device),
                torch.as_tensor(ce_ev[i : i + 256], device=device),
                torch.as_tensor(ce_val[i : i + 256], device=device),
                torch.as_tensor(pol[i : i + 256], device=device),
                torch.as_tensor(ad[i : i + 256], device=device),
                torch.as_tensor(inst[i : i + 256], device=device),
                torch.as_tensor(sc[i : i + 256], device=device),
                torch.as_tensor(hmz[i : i + 256], device=device),
                torch.as_tensor(vmask[i : i + 256], device=device),
                merged_pos_emb=torch.as_tensor(m_pos[i : i + 256], device=device),
                merged_neg_emb=torch.as_tensor(m_neg[i : i + 256], device=device),
                has_pos=torch.as_tensor(has_pos[i : i + 256], device=device),
                has_neg=torch.as_tensor(has_neg[i : i + 256], device=device),
            )
            qz_p.append(qz.cpu().numpy())
            qfp_p.append(torch.sigmoid(qfpl).cpu().numpy())
        Q = np.concatenate(qz_p, axis=0)
        Q[~has_any] = 0.0
        Q = np.nan_to_num(Q, nan=0.0, posinf=0.0, neginf=0.0)
        QFP = np.clip(np.nan_to_num(np.concatenate(qfp_p, axis=0), nan=0.5), 1e-5, 1.0 - 1e-5)

        cz_p = []
        for i in range(0, n_u, 512):
            idx = np.arange(i, min(i + 512, n_u), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
            sf = torch.as_tensor(skip_fp_2751[idx], dtype=torch.float32, device=device)
            cz = model.encode_molecules(gb, sf)
            cz_p.append(cz.cpu().numpy())
        CZ = np.concatenate(cz_p, axis=0)

        cos_ens += np.einsum("ij,ij->i", Q[row_qi], CZ[row_si]) / float(len(ckpts))
        p_m, y_m = QFP[row_qi], bin_2727[row_si]
        inter = np.einsum("ij,ij->i", p_m, y_m)
        fp_ens += (inter / np.maximum(p_m.sum(axis=1) + y_m.sum(axis=1) - inter, 1e-6)) / float(len(ckpts))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return cos_ens.astype(np.float32), fp_ens.astype(np.float32)


def _compute_gated_bio_rt(df: pd.DataFrame, ms2_omni: np.ndarray, class1_tau: float = 0.90) -> np.ndarray:
    if "bio_docs" not in df.columns:
        return np.zeros(len(df), dtype=np.float64)
    mids = df["molecule_id"].astype(str).to_numpy()
    bio_raw = (
        0.55 * pd.to_numeric(df["bio_docs"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        + 0.25 * pd.to_numeric(df.get("bio_agreement", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        + 0.20 * pd.to_numeric(df.get("bio_formula_consensus", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    )
    z_bio = safe_group_z(bio_raw, mids)
    z_ms2 = safe_group_z(ms2_omni, mids)
    gate = 1.0 / (1.0 + np.exp(-np.clip((z_ms2 + 0.25) * 1.5, -10.0, 10.0)))
    out = z_bio * gate
    lib = pd.to_numeric(df.get("library_max", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    rk = pd.to_numeric(df.get("baseline_rank", 999), errors="coerce").fillna(999).to_numpy(dtype=np.int64)
    for _, idx in df.groupby("molecule_id", sort=False).groups.items():
        ii = np.asarray(idx, dtype=np.int64)
        r1 = ii[int(np.argmin(rk[ii]))]
        if float(lib[r1]) >= class1_tau:
            out[ii] = 0.0
    return out


def _ref_group_z_and_q(
    values: np.ndarray,
    mids: np.ndarray,
    ref_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-molecule (z_score, normal_quantile, finite_mask) fit STRICTLY on `ref_mask` (original Top-25).

    Guarantees original Top-25 candidate statistics are 100% invariant to any extra-pool candidates,
    while evaluating extra candidates cleanly on the exact same reference scale!
    """
    from scipy.stats import norm

    n = len(values)
    vals = np.asarray(values, dtype=np.float64)
    z_out = np.zeros(n, dtype=np.float64)
    q_out = np.zeros(n, dtype=np.float64)
    v_out = np.isfinite(vals)
    df_idx = pd.DataFrame({"m": mids})
    for _, idx in df_idx.groupby("m", sort=False).groups.items():
        ii = np.asarray(idx, dtype=np.int64)
        ir = ii[ref_mask[ii] & v_out[ii]]
        if len(ir) < 2:
            continue
        rv = vals[ir]
        mu = float(rv.mean())
        sd = float(rv.std())
        if sd > 1e-8:
            z_out[ii] = np.where(v_out[ii], np.clip((vals[ii] - mu) / sd, -4.0, 4.0), 0.0)
        # Exact normal quantile fit on ref set: exact rank-based for ref, empirical CDF interpolation for extra
        r_sorted = np.sort(rv)
        nr = len(r_sorted)
        # For every valid element in ii, compute Blom-like empirical CDF position in r_sorted
        iv = ii[v_out[ii]]
        left = np.searchsorted(r_sorted, vals[iv], side="left")
        right = np.searchsorted(r_sorted, vals[iv], side="right")
        # Mid-rank in [0.5, nr + 0.5] mapped cleanly to (0, 1)
        pos = 0.5 * (left + right)
        p = np.clip((pos + 0.5) / float(nr + 1.0), 1e-3, 1.0 - 1e-3)
        q_out[iv] = norm.ppf(p)
    return z_out, q_out, v_out


def _load_extra_recall_pool(
    work_dir: Path,
    cand_df: pd.DataFrame,
    guard_tau: float,
    max_extra_per_mol: int,
    te: Any,
    ice_live: dict,
    gl_live: dict,
    analog_json: dict,
) -> pd.DataFrame:
    """Pull up to `max_extra_per_mol` unique-metric_key candidates beyond Top-25 already computed by baseline-0517."""
    e004 = _load_json_dict(work_dir / "e004_candidate_inputs.json")
    vt = _load_json_dict(work_dir / "vt_lists.json")
    eng = _load_json_dict(work_dir / "eng_lists.json")
    if not (e004 or vt or eng):
        return cand_df

    fo_map = e004.get("fusion_overflow", {}) if isinstance(e004, dict) else {}
    pf_map = e004.get("prefusion", {}) if isinstance(e004, dict) else {}
    bt_map = e004.get("base_tail", {}) if isinstance(e004, dict) else {}

    extra_rows: list[dict[str, Any]] = []
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        if not bool(g["processed"].iloc[0]):
            continue
        q_lib = float(g["library_max"].iloc[0])
        if q_lib >= guard_tau:
            continue  # NEVER touch Class-1 guarded molecules!

        seen_mk = set(g["metric_key"].astype(str).tolist())
        seen_smi = set(g["smiles"].astype(str).tolist())
        sources: list[str] = []
        if isinstance(fo_map.get(mid_s), list):
            sources.extend(fo_map[mid_s])
        if isinstance(pf_map.get(mid_s), list):
            sources.extend(pf_map[mid_s])
        if isinstance(bt_map.get(mid_s), list):
            sources.extend(bt_map[mid_s][:20])
        vt_m = vt.get(mid_s)
        if isinstance(vt_m, dict) and isinstance(vt_m.get("smiles"), list):
            sources.extend(vt_m["smiles"][:10])
        eng_m = eng.get(mid_s)
        if isinstance(eng_m, dict) and isinstance(eng_m.get("smiles"), list):
            sources.extend(eng_m["smiles"][:10])

        ice_m = ice_live.get(mid_s) if isinstance(ice_live.get(mid_s), dict) else {}
        gl_m = gl_live.get(mid_s) if isinstance(gl_live.get(mid_s), dict) else {}
        an_m = analog_json.get(mid_s) if isinstance(analog_json.get(mid_s), dict) else {}
        an_direct = _safe_float(an_m.get("direct_top_sim", an_m.get("direct", 0.0)), 0.0) if isinstance(an_m, dict) else 0.0

        added = 0
        next_rk = int(g["baseline_rank"].max()) + 1
        for raw_s in sources:
            if added >= max_extra_per_mol:
                break
            if not isinstance(raw_s, str) or not raw_s or ";" in raw_s or raw_s in seen_smi:
                continue
            mk, mw, fm = _mk_mass_formula(raw_s, te)
            if not mk or mk in seen_mk or not math.isfinite(mw) or mw <= 0.0:
                continue
            seen_smi.add(raw_s)
            seen_mk.add(mk)
            extra_rows.append(
                {
                    "molecule_id": mid_s,
                    "smiles": raw_s,
                    "metric_key": mk,
                    "exact_mass": mw,
                    "formula": fm,
                    "baseline_rank": next_rk,
                    "live_ice": _safe_float(ice_m.get(raw_s), float("nan")),
                    "live_gl": _safe_float(gl_m.get(raw_s), float("nan")),
                    "an_direct": an_direct,
                    "library_max": q_lib,
                    "processed": True,
                    "proxy_gl": 0.0,
                    "ice": _safe_float(ice_m.get(raw_s), float("nan")),
                    "gl": _safe_float(gl_m.get(raw_s), float("nan")),
                    "is_extra_pool": True,
                }
            )
            next_rk += 1
            added += 1

    if not extra_rows:
        return cand_df
    ex_df = pd.DataFrame(extra_rows)
    for col in ("exact_mass", "live_ice", "live_gl", "an_direct", "library_max", "proxy_gl", "ice", "gl"):
        if col in ex_df.columns:
            ex_df[col] = ex_df[col].astype(np.float32)
    return pd.concat([cand_df, ex_df], ignore_index=True)


def _resolve_ckpt_dir(bundle_root: Path, subdir: str, pattern: str) -> Path:
    """Locate checkpoint directory robustly even if Kaggle `--dir-mode zip` nests or flattens subdirs."""
    direct = bundle_root / subdir
    if direct.is_dir() and list(direct.glob(pattern)):
        return direct
    hits = sorted(bundle_root.rglob(pattern))
    if hits:
        return hits[0].parent
    return direct


def apply_strong_candidate_v5(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    bundle_root: Path,
    *,
    variant: str = "s7_v5_pure_ms2",
    search_roots: list[Path] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Main Wave-5 inference entrypoint called right after `baseline-0517` finishes."""
    t0 = time.time()
    timings: dict[str, float] = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = search_roots or [
        Path("/kaggle/input"),
        work_dir,
        bundle_root,
        Path("/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"),
    ]
    # Prefer config shipped inside the fast code dataset (`_THIS_DIR`), falling back to weights bundle
    cfg_p = _THIS_DIR / "wave5_fusion_config.json"
    if not cfg_p.is_file():
        cfg_p = bundle_root / "wave5_fusion_config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf8"))
    stage_a = cfg["stage_a"]
    stage_b = cfg[variant]
    tanh_cfg = cfg["two_isomer_tanh"]
    inc_bio = float(stage_b.get("bio_weight", 0.0)) > 0.0
    guard_tau = float(stage_b.get("class1_guard_tau", 0.90))

    # 1. Load query spectra & baseline-0517 frozen evidence
    t_s = time.time()
    qs_df = _load_query_spectra(work_dir, roots)
    ev_path = work_dir / "frozen_candidate_evidence.parquet"
    ev_df = pd.read_parquet(ev_path) if ev_path.is_file() else pd.DataFrame()
    ice_live = _load_json_dict(work_dir / "ice_work" / "ice_out.json")
    gl_live = _load_json_dict(work_dir / "gl_work" / "gl_out.json")
    analog_json = _load_json_dict(work_dir / "analog_cands.json")

    te = rdMolStandardize.TautomerEnumerator()
    rows = []
    for mid, cands in base_submission.items():
        mid_s = str(mid)
        ice_m = ice_live.get(mid_s) if isinstance(ice_live.get(mid_s), dict) else {}
        gl_m = gl_live.get(mid_s) if isinstance(gl_live.get(mid_s), dict) else {}
        an_m = analog_json.get(mid_s) if isinstance(analog_json.get(mid_s), dict) else {}
        an_direct = _safe_float(an_m.get("direct_top_sim", an_m.get("direct", 0.0)), 0.0) if isinstance(an_m, dict) else 0.0
        for r_i, smi in enumerate(cands, start=1):
            mk, mw, fm = _mk_mass_formula(str(smi), te)
            rows.append(
                {
                    "molecule_id": mid_s,
                    "smiles": str(smi),
                    "metric_key": mk,
                    "exact_mass": mw,
                    "formula": fm,
                    "baseline_rank": r_i,
                    "live_ice": _safe_float(ice_m.get(smi), float("nan")),
                    "live_gl": _safe_float(gl_m.get(smi), float("nan")),
                    "an_direct": an_direct,
                }
            )
    cand_df = pd.DataFrame(rows)

    if not ev_df.empty:
        ev_df = ev_df.copy()
        ev_df["molecule_id"] = ev_df["molecule_id"].astype(str)
        ev_df["smiles"] = ev_df["smiles"].astype(str)
        # Query-level fields (`library_max`, `processed`) merged strictly by `molecule_id` so
        # any post-VT SMILES edit/swap NEVER drops Class-1 protection!
        mol_lib = ev_df.groupby("molecule_id", sort=False)["library_max"].max() if "library_max" in ev_df.columns else pd.Series(dtype=np.float32)
        mol_proc = ev_df.groupby("molecule_id", sort=False)["processed"].any() if "processed" in ev_df.columns else pd.Series(dtype=bool)
        cand_df["library_max"] = cand_df["molecule_id"].map(mol_lib)
        cand_df["processed"] = cand_df["molecule_id"].map(mol_proc)

        cand_ev_cols = [c for c in ("molecule_id", "smiles", "proxy_gl", "ice", "gl") if c in ev_df.columns]
        ev_sub = ev_df[cand_ev_cols].drop_duplicates(subset=["molecule_id", "smiles"], keep="first")
        cand_df = cand_df.merge(ev_sub, on=["molecule_id", "smiles"], how="left")
    else:
        for c in ("library_max", "proxy_gl", "ice", "gl"):
            cand_df[c] = np.nan
        cand_df["processed"] = True
    cand_df["processed"] = cand_df["processed"].astype("boolean").fillna(True).astype(bool)

    cand_df["ice"] = cand_df["live_ice"].combine_first(cand_df["ice"]).astype(np.float32)
    cand_df["gl"] = cand_df["live_gl"].combine_first(cand_df["gl"]).astype(np.float32)
    cand_df["library_max"] = cand_df["library_max"].combine_first(cand_df["an_direct"]).fillna(0.0).astype(np.float32)
    cand_df["proxy_gl"] = cand_df["proxy_gl"].fillna(0.0).astype(np.float32)
    cand_df["is_extra_pool"] = False

    enable_rescue = bool(stage_b.get("enable_recall_rescue", False))
    n_extra_scored = 0
    if enable_rescue:
        n_before = len(cand_df)
        cand_df = _load_extra_recall_pool(
            work_dir,
            cand_df,
            guard_tau=guard_tau,
            max_extra_per_mol=int(stage_b.get("max_extra_per_mol", 25)),
            te=te,
            ice_live=ice_live,
            gl_live=gl_live,
            analog_json=analog_json,
        )
        n_extra_scored = len(cand_df) - n_before
    timings["load_evidence_s"] = round(time.time() - t_s, 1)

    # 2. Neutral mass + Smooth Drift-Calibrated Mass Prior + Adduct/BPI-SMARTS
    t_s = time.time()
    nm_map = _estimate_nm_v3(qs_df)
    cand_df["query_neutral_mass"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (np.nan, np.nan, 0, 0))[0]).astype(np.float32)
    cand_df["cand_mass_ppm"] = (
        (cand_df["exact_mass"] - cand_df["query_neutral_mass"]) / cand_df["query_neutral_mass"].clip(lower=1.0) * 1e6
    ).astype(np.float32)
    cand_df["cand_abs_ppm_cal"] = (cand_df["cand_mass_ppm"] + 1.5).abs().astype(np.float32)
    ap_df = build_adduct_physics_features(cand_df, qs_df)
    cand_df = pd.concat([cand_df, ap_df], axis=1)

    spec_by_mid = _build_spec_dict(qs_df)
    # Attach instrument group for drift-calibrated smooth mass prior
    inst_by_mid: dict[str, str] = {}
    for mid, g in qs_df.groupby("molecule_id", sort=False):
        inst_by_mid[str(mid)] = _map_instrument_group(g["instrument_type"].iloc[0] if "instrument_type" in g.columns else None)
    phys_mass = np.zeros(len(cand_df), dtype=np.float32)
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        slist = [dict(s, inst=inst_by_mid.get(str(mid), "timsTOF")) for s in spec_by_mid.get(str(mid), [])]
        phys_mass[idxs] = compute_drift_mass_prior_fast(
            g["exact_mass"].to_numpy(dtype=np.float64),
            slist,
        )
    cand_df["phys_mass_prior_mean"] = phys_mass
    timings["physics_s"] = round(time.time() - t_s, 1)

    # 3. Unlocked FRNet (exact zero-skew loader)
    t_s = time.time()
    fr_ckpt = _find_asset("fr_model.pt", roots, prefer="fr3to25")
    if fr_ckpt is None:
        raise FileNotFoundError("FRNet checkpoint fr_model.pt not found!")
    if str(fr_ckpt.parent) not in sys.path:
        sys.path.insert(0, str(fr_ckpt.parent))
    import fragfeat  # type: ignore
    from model import FRNet  # type: ignore

    fragfeat.warmup()
    ck_fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device).eval()
    fr_model.load_state_dict(ck_fr["state"] if isinstance(ck_fr, dict) and "state" in ck_fr else ck_fr)
    fr_scores = np.full(len(cand_df), np.nan, dtype=np.float32)
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        fs, _ = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid.get(str(mid), []), g["smiles"].astype(str).tolist(), device)
        fr_scores[idxs] = fs
    cand_df["fr_score"] = fr_scores
    del fr_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    timings["frnet_s"] = round(time.time() - t_s, 1)

    # 4. Build Shared 2D Molecular Graph Store + 2751-d Skip-FP ONCE for all unique candidate SMILES!
    t_s = time.time()
    u_smis = cand_df["smiles"].astype(str).unique().tolist()
    smi_to_i = {s: i for i, s in enumerate(u_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
    skip_fp_2751 = _featurize_skip_fp_2751_rt(u_smis)
    spec_pack = _prepare_wave5_spec_tensors(qs_df)
    timings["graph_featurize_s"] = round(time.time() - t_s, 1)

    # 5. 5-Fold RawPeak-FLARE (100% Zero-DreaMS, Pure FP32!)
    t_s = time.time()
    flare_dir = _resolve_ckpt_dir(bundle_root, "rawpeak_flare", "rawpeak_flare_fold*.pt")
    cand_df["rawpeak_flare"] = _score_rawpeak_flare_5fold(
        cand_df,
        spec_pack,
        gstore,
        row_si,
        flare_dir,
        device,
        aggregation=str(stage_a.get("flare_aggregation", "simple_mean")),
    )
    timings["rawpeak_flare_5f_s"] = round(time.time() - t_s, 1)

    # 6. Single FP32 DreaMS Backbone Pass -> DreaMS-v5-FastGINE (5f) + DreaMS-v4 (5f) + DreaMS-v3 (5f)!
    t_s = time.time()
    spec_embs = _extract_dreams_backbone_embeddings(qs_df, roots, device)
    v5_dir = _resolve_ckpt_dir(bundle_root, "dreams_v5_fast_gine", "dreams_v5_fast_gine_fold*.pt")
    v5_cos, v5_fp = _score_dreams_v5_fast_gine_5fold(
        cand_df,
        spec_pack,
        spec_embs,
        gstore,
        skip_fp_2751,
        row_si,
        v5_dir,
        device,
    )
    cand_df["dreams_v5_cos"] = v5_cos
    cand_df["dreams_v5_fp"] = v5_fp

    dreams_shared = _resolve_ckpt_dir(bundle_root, "dreams_shared", "dreams_msalign_v4_omnirep_fold*.pt")
    v4_pack = _load_dreams_v4_pack(qs_df, spec_embs, dreams_shared, device)
    v4_cos, v4_fp = _score_smiles_with_v4_pack(cand_df["molecule_id"].astype(str).tolist(), cand_df["smiles"].astype(str).tolist(), v4_pack, device)
    cand_df["dreams_v4_cos"] = v4_cos
    cand_df["dreams_v4_fp"] = v4_fp

    dreams_v3_dir = _resolve_ckpt_dir(bundle_root, "dreams_shared", "dreams_msalign_v3_fold*.pt")
    v23_pack = _load_dreams_v2_v3_pack(qs_df, spec_embs, dreams_v3_dir, device)
    dr_res = _score_smiles_with_dreams_pack(cand_df["molecule_id"].astype(str).tolist(), cand_df["smiles"].astype(str).tolist(), v23_pack, device)
    for k, v in dr_res.items():
        cand_df[k] = v
    timings["dreams_v345_5f_s"] = round(time.time() - t_s, 1)

    # 7. Bio-Prior ONLY for S8-v5 Hybrid (NEVER touched for S7-v5 Pure-MS2!)
    if inc_bio:
        t_s = time.time()
        cand_df = _lookup_bioprior_v3(cand_df, roots)
        timings["bioprior_s"] = round(time.time() - t_s, 1)

    # 8. Stage A (`ms2_omni_v5`) + Stage B Debiased Coupling + Dual-Orthogonal Recall Rescue + 2-Isomer tanh + Class-1 Guard
    t_s = time.time()
    mids = cand_df["molecule_id"].astype(str).to_numpy()
    is_extra = cand_df["is_extra_pool"].to_numpy(dtype=bool)
    ref_mask = ~is_extra
    ch_list = list(stage_a["channels"])
    tf_mode = str(stage_a["transform"])
    w_map = stage_a["weights"]
    cols_z, cols_v = [], []
    for c in ch_list:
        raw = pd.to_numeric(cand_df[c], errors="coerce").to_numpy(dtype=np.float64) if c in cand_df.columns else np.full(len(cand_df), np.nan)
        if enable_rescue and n_extra_scored > 0:
            z_c, q_c, v_c = _ref_group_z_and_q(raw, mids, ref_mask)
        else:
            q_c, v_c = exact_normal_quantile_group(raw, mids)
            z_c = safe_group_z(raw, mids)
        cols_z.append(q_c if tf_mode == "quantile" else (z_c if tf_mode == "safe_z" else 0.5 * z_c + 0.5 * q_c))
        cols_v.append(v_c)
    w_vec = np.array([float(w_map.get(c, 0.0)) for c in ch_list], dtype=np.float64)
    w_vec = w_vec / max(w_vec.sum(), 1e-12)
    ms2_omni = combine_with_renorm(np.column_stack(cols_z), np.column_stack(cols_v), w_vec)
    assert np.isfinite(ms2_omni).all(), "Non-finite ms2_omni_v5 scores!"

    inv_rk = 1.0 / (cand_df["baseline_rank"].to_numpy(dtype=np.float64) + 1.0)
    fr_raw = pd.to_numeric(cand_df["fr_score"], errors="coerce").to_numpy(dtype=np.float64)
    ice = pd.to_numeric(cand_df["ice"], errors="coerce").to_numpy(dtype=np.float64)
    gl = pd.to_numeric(cand_df["gl"], errors="coerce").to_numpy(dtype=np.float64)
    ice_gl = np.where(np.isfinite(ice) & np.isfinite(gl), 0.5 * (ice + gl), np.where(np.isfinite(ice), ice, gl))

    if enable_rescue and n_extra_scored > 0:
        zb, qb, _ = _ref_group_z_and_q(inv_rk, mids, ref_mask)
        z_base = 0.5 * zb + 0.5 * qb
        zf, qf, v_fr = _ref_group_z_and_q(fr_raw, mids, ref_mask)
        z_fr = np.where(v_fr, 0.5 * zf + 0.5 * qf, 0.0)
        zig, qig, v_ig = _ref_group_z_and_q(ice_gl, mids, ref_mask)
        z_ig = np.where(v_ig, 0.5 * zig + 0.5 * qig, 0.0)
        zo, qo, _ = _ref_group_z_and_q(ms2_omni, mids, ref_mask)
        z_omni = 0.5 * zo + 0.5 * qo
    else:
        z_base = 0.5 * safe_group_z(inv_rk, mids) + 0.5 * exact_normal_quantile_group(inv_rk, mids)[0]
        q_fr, v_fr = exact_normal_quantile_group(fr_raw, mids)
        z_fr = np.where(v_fr, 0.5 * safe_group_z(fr_raw, mids) + 0.5 * q_fr, 0.0)
        q_ig, v_ig = exact_normal_quantile_group(ice_gl, mids)
        z_ig = np.where(v_ig, 0.5 * safe_group_z(ice_gl, mids) + 0.5 * q_ig, 0.0)
        z_omni = 0.5 * safe_group_z(ms2_omni, mids) + 0.5 * exact_normal_quantile_group(ms2_omni, mids)[0]

    bw = float(stage_b["base_weight"])
    frw = float(stage_b.get("fr_weight", 0.0))
    igw = float(stage_b["ice_gl_weight"])
    w_omni = max(1.0 - bw - frw - igw, 0.15)
    num = bw * z_base + w_omni * z_omni + np.where(v_fr, frw * z_fr, 0.0) + np.where(v_ig, igw * z_ig, 0.0)
    den = bw + w_omni + np.where(v_fr, frw, 0.0) + np.where(v_ig, igw, 0.0)
    stage_b_raw = num / np.maximum(den, 1e-6)
    if inc_bio:
        stage_b_raw = stage_b_raw + float(stage_b["bio_weight"]) * _compute_gated_bio_rt(cand_df, ms2_omni, class1_tau=guard_tau)

    n_extra_admitted = 0
    if enable_rescue and n_extra_scored > 0:
        z_fl_ref, _, _ = _ref_group_z_and_q(cand_df["rawpeak_flare"].to_numpy(dtype=np.float64), mids, ref_mask)
        z_v5_ref, _, _ = _ref_group_z_and_q(cand_df["dreams_v5_cos"].to_numpy(dtype=np.float64), mids, ref_mask)
        tau_fl = float(stage_b.get("rescue_z_flare_min", 0.75))
        tau_v5 = float(stage_b.get("rescue_z_v5_min", 0.75))
        pen_ex = float(stage_b.get("rescue_margin_penalty", 0.30))
        allow_extra = is_extra & (z_fl_ref >= tau_fl) & (z_v5_ref >= tau_v5)
        n_extra_admitted = int(allow_extra.sum())
        # Extra candidates passing dual-orthogonal consensus compete cleanly with `-pen_ex`; rejected extras sit at `-1e4` (dedup backfill only!)
        stage_b_raw = np.where(ref_mask, stage_b_raw, np.where(allow_extra, stage_b_raw - pen_ex, -1e4 - cand_df["baseline_rank"].to_numpy(dtype=np.float64)))
        # Top-K tail lock applies strictly to original candidates if top_k < 25; admitted extras already gated above
        eff_top_k = int(stage_b["top_k"])
        if eff_top_k < 25:
            final_score = apply_top_k_tail_lock(cand_df, stage_b_raw, top_k=eff_top_k, class1_guard_tau=guard_tau)
        else:
            final_score = stage_b_raw.copy()
    else:
        final_score = apply_top_k_tail_lock(
            cand_df,
            stage_b_raw,
            top_k=int(stage_b["top_k"]),
            class1_guard_tau=guard_tau,
        )
    if bool(stage_b.get("use_two_isomer_tanh", True)):
        # Only run 2-isomer tanh on original 2-candidate molecules (zero extra pool)
        final_score = apply_two_isomer_tanh_arbitration(
            cand_df,
            final_score,
            channels=list(tanh_cfg["channels"]),
            weights=[float(x) for x in tanh_cfg["weights"]],
            channel_scales={str(k): float(v) for k, v in tanh_cfg["scales"].items()},
            class1_guard_tau=guard_tau,
        )
    assert np.isfinite(final_score).all(), "Non-finite final Wave-5 scores!"
    cand_df["wave5_score"] = final_score

    # 9. Emit exact Top-25 with Class-1 Guard Verification + Strict RDKit metric_key Dedup!
    out_sub: dict[str, list[str]] = {}
    class1_guarded = 0
    r1_changed = 0
    dedup_swaps = 0
    rescued_into_top25 = 0
    rescued_into_top5 = 0
    rescued_into_rank1 = 0
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        g_orig = g[~g["is_extra_pool"]].sort_values("baseline_rank", kind="mergesort")
        q_lib = float(g_orig["library_max"].iloc[0])
        if q_lib >= guard_tau:
            class1_guarded += 1
            out_sub[mid_s] = g_orig["smiles"].astype(str).tolist()[:25]
            continue
        if (not bool(g_orig["processed"].iloc[0])) or len(g_orig) <= 1:
            out_sub[mid_s] = g_orig["smiles"].astype(str).tolist()[:25]
            continue
        g_new = g.sort_values(["wave5_score", "baseline_rank"], ascending=[False, True], kind="mergesort")
        raw_cands = g_new["smiles"].astype(str).tolist()
        raw_extra = g_new["is_extra_pool"].to_numpy(dtype=bool).tolist()
        seen_mk: set[str] = set()
        dedup_cands: list[str] = []
        dedup_extra: list[bool] = []
        dups: list[str] = []
        for s, is_ex in zip(raw_cands, raw_extra):
            mk = strict_metric_key(s)
            if mk not in seen_mk:
                seen_mk.add(mk)
                dedup_cands.append(s)
                dedup_extra.append(is_ex)
            else:
                dups.append(s)
        if dups:
            dedup_swaps += len(dups)
            dedup_cands.extend(dups)
            dedup_extra.extend([False] * len(dups))
        final_25 = dedup_cands[:25]
        final_25_ex = dedup_extra[:25]
        out_sub[mid_s] = final_25
        if any(final_25_ex):
            rescued_into_top25 += sum(1 for x in final_25_ex if x)
            rescued_into_top5 += sum(1 for x in final_25_ex[:5] if x)
            if final_25_ex[0]:
                rescued_into_rank1 += 1
        if final_25 and g_orig["smiles"].iloc[0] != final_25[0]:
            r1_changed += 1

    timings["fusion_emit_s"] = round(time.time() - t_s, 1)
    timings["total_s"] = round(time.time() - t0, 1)

    receipt = {
        "status": "applied",
        "variant": variant,
        "include_gated_bio": inc_bio,
        "enable_recall_rescue": enable_rescue,
        "n_molecules": len(out_sub),
        "class1_guarded": int(class1_guarded),
        "rank1_changed": int(r1_changed),
        "dedup_moved": int(dedup_swaps),
        "extra_candidates_scored": int(n_extra_scored),
        "extra_candidates_admitted": int(n_extra_admitted),
        "rescued_into_top25": int(rescued_into_top25),
        "rescued_into_top5": int(rescued_into_top5),
        "rescued_into_rank1": int(rescued_into_rank1),
        "stage_a_transform": tf_mode,
        "stage_a_weights": w_map,
        "stage_b_cfg": stage_b,
        "channel_finite_frac": {
            c: round(float(np.isfinite(pd.to_numeric(cand_df[c], errors="coerce")).mean()), 4)
            for c in ch_list
            if c in cand_df.columns
        },
        "timings": timings,
    }
    (work_dir / "000-candidate-receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    return out_sub, receipt
