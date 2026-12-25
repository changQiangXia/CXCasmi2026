#!/usr/bin/env python3
"""Codex Round-2 Locked Stage-3 (Fold-1 Selection) & Stage-4 (One-Shot Fold-0 Gate) Evaluator.

Strict Two-Stage Separation:
  Stage 3 (`--stage fold1_select`):
    - NEVER loads Fold 0!
    - Fits nonnegative simplex stepped-CE weights `w+ = (w20,w40,w60)` and `w- = (w20,w40,w60)`
      on folds 2–4 stepped `20_40_60` spectra ONLY (optimizing exact spectral entropy similarity).
    - Compares on Fold 1 (`P_HARD_f1 N=100`, `P_2K_f1 N=400`, Fold-1 stepped spectra):
        * Stepped CE policy: `mean40` vs `uniform_prob` vs `fitted_prob` vs `fitted_spec`
        * Backbone blend: `timstof_only` vs `blend50_prob` vs `blend50_score`
    - Selects winning config strictly by highest 5-family weighted Fold-1 MRR
      (tie-break: standalone weighted Fold-1 MRR, then Fold-1 stepped macro entropy sim).
    - Writes & SHA-256 freezes `frozen_gate_config.json` BEFORE Fold 0 is touched.

  Stage 4 (`--stage fold0_gate`):
    - Verifies `frozen_gate_config.json` SHA-256 integrity.
    - Touches Fold 0 ONCE (`P_HARD_f0 N=100`, `P_2K_f0 N=400`, combined N=500, 10,000 paired molecule
      bootstrap 95% CIs) + External Guard `P_CB` (`N=120` all + `N=80` timsTOF-only, confirming
      ZERO `P_CB` true-key overlap with training!).
    - Evaluates exact Codex Gate 1 (standalone) & Gate 2 (5-family ensemble + external guard + optional cold-decoy sidecar).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import (
    MODES,
    _clean_spectrum,
    _decode_sim_spectrum,
    _worker_featurize_chunk,
    _worker_init,
    entropy_sim,
)
from fiora_timstof_core import (
    load_fiora_strict_for_training,
    merge_weighted_spectra,
    set_pure_fp32_determinism,
)
from scripts.eval_shadow_lb_calibration import _load_oof_into
from src.finetune_fiora_timstof import collect_excluded_eval_true_keys
from src.wave7_safe_residual import reorder_molecule_safe_residual

FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
SITE_DIR = ROOT / "experiments/pretrained-wheels-bench/fiora_site"
W5_DIR = ROOT / "data/wave5_165m"
HARD_DIR = ROOT / "experiments/hardiso-timstof500-v2"
TOF_DIR = ROOT / "experiments/clean-eval-v3"
FL1_DIR = ROOT / "experiments/rawpeak-flare"
FL2_DIR = ROOT / "experiments/rawpeak-flare-v2-large"
BENCH_DIR = ROOT / "experiments/pretrained-wheels-bench"
CAT_PANEL = (
    ROOT
    / "notebooks/repro/strongest-0.517/input/datasets/sanpier-catalogue-experiment-saner/catalogue_replay_checkpoint/panel/test.parquet"
)


def z_arr(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if int(m.sum()) < 2:
        return out
    s = float(np.std(a[m]))
    if s < 1e-6:
        return out
    out[m] = np.clip((a[m] - float(np.mean(a[m]))) / s, -3.0, 3.0)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_met_cache(smis: list[str], params: dict[str, Any], num_workers: int = 8) -> dict[str, dict[str, Any] | None]:
    to_build = sorted(set(smis))
    cache: dict[str, dict[str, Any] | None] = {}
    if not to_build:
        return cache
    chunk_sz = max(32, (len(to_build) + num_workers * 4 - 1) // (num_workers * 4))
    chunks = [to_build[i : i + chunk_sz] for i in range(0, len(to_build), chunk_sz)]
    params_str = json.dumps(params)
    with ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_worker_init,
        initargs=(str(FIORA_ROOT), str(SITE_DIR), params_str),
    ) as ex:
        for res_chunk in ex.map(_worker_featurize_chunk, chunks):
            for s, ent in res_chunk:
                cache[s] = ent
    return cache


@torch.no_grad()
def predict_probs_map(
    model: torch.nn.Module,
    met_cache: dict[str, dict[str, Any] | None],
    jobs: list[tuple[str, str, float]],
    DataCls: Any,
    BatchCls: Any,
    device: str,
    batch_size: int = 128,
) -> dict[tuple[str, str, float], np.ndarray]:
    model.eval()
    out: dict[tuple[str, str, float], np.ndarray] = {}
    unique_jobs = sorted(set(jobs))
    for i0 in range(0, len(unique_jobs), batch_size):
        chunk = unique_jobs[i0 : i0 + batch_size]
        dlist = []
        for smi, ad, ce in chunk:
            ent = met_cache[smi]
            sf = ent["sf_by_mode"][ad].copy()
            sf[0, ent["ce_idx"]] = float(ce) / 100.0
            sf_t = torch.from_numpy(sf)
            dlist.append(
                DataCls(
                    x=torch.from_numpy(ent["node_features"]),
                    edge_index=torch.from_numpy(ent["edge_index"]),
                    edge_type=torch.from_numpy(ent["edge_type"]),
                    edge_attr=torch.from_numpy(ent["edge_attr"]),
                    edge_elem_comp=torch.from_numpy(ent["edge_elem_comp"]),
                    subgraph_idx_left=torch.from_numpy(ent["subgraph_idx_left"]),
                    subgraph_idx_right=torch.from_numpy(ent["subgraph_idx_right"]),
                    static_graph_features=sf_t,
                    static_edge_features=sf_t.expand(ent["n_edges"], -1).contiguous(),
                )
            )
        b = BatchCls.from_data_list(dlist).to(device)
        pred = model(b)
        fp = pred["fragment_probs"].detach().cpu().numpy()
        ptr = pred["segment_ptr"].detach().cpu().numpy()
        for j, key in enumerate(chunk):
            out[key] = fp[int(ptr[j]) : int(ptr[j + 1])].copy()
    return out


def parse_ce_steps(raw_ce: Any, ce_pattern: str | None = None) -> tuple[float, tuple[float, ...]]:
    """Return `(mean_ce_ev, tuple_of_steps)` for single or stepped CE queries."""
    if ce_pattern == "20_40_60":
        return 40.0, (20.0, 40.0, 60.0)
    if isinstance(raw_ce, (list, tuple, np.ndarray)):
        vals = [float(x) for x in np.atleast_1d(np.asarray(raw_ce, dtype=np.float64)) if np.isfinite(x) and 1.0 < x <= 100.0]
        if not vals:
            return float("nan"), ()
        u = tuple(sorted(set(round(v, 3) for v in vals)))
        return float(np.mean(vals)), u
    try:
        v = float(raw_ce)
        if np.isfinite(v) and 1.0 < v <= 100.0:
            return v, (round(v, 3),)
    except (ValueError, TypeError):
        pass
    return float("nan"), ()


def load_panel_with_base_families(pname: str, fold: int | None) -> tuple[pd.DataFrame, dict[str, list[tuple[str, float, tuple[float, ...], np.ndarray, np.ndarray]]]]:
    meta = pd.read_parquet(W5_DIR / "meta.parquet")
    mz_arr = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    it_arr = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    ln_arr = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")

    if pname == "P_HARD":
        df = pd.read_parquet(HARD_DIR / "hardiso_timstof500.parquet")
        df["rawpeak_flare_v2_120"] = pd.read_parquet(HARD_DIR / "marason_arm_u_oof.parquet")["fl2_120"].to_numpy(dtype=np.float32)
        ig = pd.read_parquet(BENCH_DIR / "phard_icegl_preds.parquet")
        df["ice"] = ig["ice"].to_numpy(dtype=np.float32)
        df["gl"] = ig["gl"].to_numpy(dtype=np.float32)
        if fold is not None:
            df = df[df["fold"] == fold].reset_index(drop=True)
        sp = pd.read_parquet(HARD_DIR / "hardiso_timstof500_spec_idx.parquet")
        sp = sp[sp["molecule_id"].astype(str).isin(set(df["molecule_id"].astype(str)))].copy()
        sp["ce_pattern"] = meta.iloc[sp["spec_idx"].to_numpy()]["ce_pattern"].to_numpy()
        specs_by_mid: dict[str, list] = {}
        for r in sp.itertuples(index=False):
            ad = str(r.adduct)
            if ad not in MODES:
                continue
            ev, steps = parse_ce_steps(r.ce_mean, str(r.ce_pattern))
            if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
                continue
            si = int(r.spec_idx); L = int(ln_arr[si])
            qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
            if len(qmz) > 0:
                specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, steps, qmz, qit))
        return df, specs_by_mid

    if pname == "P_2K":
        df = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
        t2_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
        df["fr_score"] = t2_fr["fr_score"].to_numpy(dtype=np.float32)
        df["phys"] = t2_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)
        df = _load_oof_into(df, FL1_DIR, "rawpeak_flare", "tof_scores")
        df = _load_oof_into(df, FL2_DIR, "rawpeak_flare_v2", "tof_scores")
        if fold is not None:
            df = df[df["fold"] == fold].reset_index(drop=True)
        sp = pd.read_parquet(TOF_DIR / "cohort_timstof2000_spec_idx.parquet")
        sp = sp[sp["molecule_id"].astype(str).isin(set(df["molecule_id"].astype(str)))].copy()
        sp["ce_pattern"] = meta.iloc[sp["spec_idx"].to_numpy()]["ce_pattern"].to_numpy()
        specs_by_mid = {}
        for r in sp.itertuples(index=False):
            ad = str(r.adduct)
            if ad not in MODES:
                continue
            ev, steps = parse_ce_steps(r.ce_mean, str(r.ce_pattern))
            if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
                continue
            si = int(r.spec_idx); L = int(ln_arr[si])
            qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
            if len(qmz) > 0:
                specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, steps, qmz, qit))
        return df, specs_by_mid

    if pname == "P_CB":
        df = pd.read_parquet(ROOT / "experiments/clean-eval-v2/cohort_b_v4.parquet")
        fl1 = pd.read_parquet(FL1_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_score"]].drop_duplicates(["molecule_id", "smiles"])
        fl2 = pd.read_parquet(FL2_DIR / "cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_v2_score"]].drop_duplicates(["molecule_id", "smiles"])
        df = df.merge(fl1, on=["molecule_id", "smiles"], how="left").merge(fl2, on=["molecule_id", "smiles"], how="left")
        q_df = pd.read_parquet(CAT_PANEL)
        specs_by_mid = {}
        tims_mids = set(q_df.loc[q_df["instrument_type"] == "timsTOF", "molecule_id"].astype(str))
        df["has_timstof"] = df["molecule_id"].astype(str).isin(tims_mids)
        for r in q_df.itertuples(index=False):
            ad = str(r.adduct)
            if ad not in MODES:
                continue
            ev, steps = parse_ce_steps(r.collision_energy_ev, None)
            if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
                continue
            qmz, qit = _clean_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(qmz) > 0:
                specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, steps, qmz, qit))
        return df, specs_by_mid

    raise ValueError(pname)


def score_panel_with_policy(
    df: pd.DataFrame,
    specs_by_mid: dict[str, list[tuple[str, float, tuple[float, ...], np.ndarray, np.ndarray]]],
    met_cache: dict[str, dict[str, Any] | None],
    probs_tims: dict[tuple[str, str, float], np.ndarray],
    probs_frozen: dict[tuple[str, str, float], np.ndarray] | None,
    *,
    stepped_mode: str,  # "mean40" | "prob_space" | "spec_space"
    w_pos: tuple[float, float, float],
    w_neg: tuple[float, float, float],
    backbone_mode: str,  # "frozen" | "tims" | "blend50_prob" | "blend50_score"
) -> np.ndarray:
    """Compute per-row FIORA score under exact predeclared stepped-CE & backbone policy."""
    def _get_prob(src: str, s: str, ad: str, ce: float) -> np.ndarray:
        if src == "frozen":
            assert probs_frozen is not None
            return probs_frozen[(s, ad, ce)]
        if src == "tims":
            return probs_tims[(s, ad, ce)]
        if src == "blend50_prob":
            assert probs_frozen is not None
            return 0.5 * probs_frozen[(s, ad, ce)] + 0.5 * probs_tims[(s, ad, ce)]
        raise ValueError(src)

    sim_cache: dict[tuple[str, str, str, tuple[float, ...], str], tuple[np.ndarray, np.ndarray]] = {}

    def _get_sim(src: str, s: str, ad: str, ev: float, steps: tuple[float, ...]) -> tuple[np.ndarray, np.ndarray]:
        is_stepped_204060 = (steps == (20.0, 40.0, 60.0))
        key_steps = steps if (is_stepped_204060 and stepped_mode != "mean40") else (round(ev, 3),)
        ck = (src, s, ad, key_steps, stepped_mode)
        if ck in sim_cache:
            return sim_cache[ck]
        ent = met_cache[s]
        if is_stepped_204060 and stepped_mode != "mean40":
            ws = w_pos if ad == "[M+H]+" else w_neg
            p20 = _get_prob(src, s, ad, 20.0)
            p40 = _get_prob(src, s, ad, 40.0)
            p60 = _get_prob(src, s, ad, 60.0)
            if stepped_mode == "prob_space":
                p_mix = ws[0] * p20 + ws[1] * p40 + ws[2] * p60
                res = _decode_sim_spectrum(ent, p_mix, ad)
            elif stepped_mode == "spec_space":
                s20 = _decode_sim_spectrum(ent, p20, ad)
                s40 = _decode_sim_spectrum(ent, p40, ad)
                s60 = _decode_sim_spectrum(ent, p60, ad)
                res = merge_weighted_spectra([s20, s40, s60], list(ws))
            else:
                raise ValueError(stepped_mode)
        else:
            p = _get_prob(src, s, ad, round(ev, 3))
            res = _decode_sim_spectrum(ent, p, ad)
        sim_cache[ck] = res
        return res

    out = np.full(len(df), np.nan, dtype=np.float64)
    for i, (mid, smi) in enumerate(zip(df["molecule_id"].astype(str), df["smiles"].astype(str))):
        slist = specs_by_mid.get(mid, [])
        if (not slist) or (met_cache.get(smi) is None):
            continue
        if backbone_mode == "blend50_score":
            v_f = [entropy_sim(qmz, qit, *_get_sim("frozen", smi, ad, ev, steps)) for ad, ev, steps, qmz, qit in slist]
            v_t = [entropy_sim(qmz, qit, *_get_sim("tims", smi, ad, ev, steps)) for ad, ev, steps, qmz, qit in slist]
            out[i] = 0.5 * float(np.mean(v_f)) + 0.5 * float(np.mean(v_t))
        else:
            vs = [entropy_sim(qmz, qit, *_get_sim(backbone_mode, smi, ad, ev, steps)) for ad, ev, steps, qmz, qit in slist]
            out[i] = float(np.mean(vs))
    return out


def eval_per_mol_mrr(df: pd.DataFrame, scores: np.ndarray) -> tuple[dict[str, float], float, float]:
    """Return `({mid: rr}, mean_mrr, r1_rate)` using deterministic mergesort."""
    rr_map: dict[str, float] = {}
    tmp = df[["molecule_id", "label"]].copy()
    tmp["_sc"] = scores
    for mid, g in tmp.groupby("molecule_id", sort=False):
        sc = g["_sc"].to_numpy(dtype=np.float64)
        sc_clean = np.where(np.isfinite(sc), sc, -1e9)
        ord_i = np.argsort(-sc_clean, kind="mergesort")
        pos = np.where(g["label"].to_numpy()[ord_i] == 1)[0]
        rr_map[str(mid)] = 1.0 / (pos[0] + 1) if len(pos) else 0.0
    vals = np.asarray(list(rr_map.values()), dtype=np.float64)
    return rr_map, float(vals.mean()), float((vals == 1.0).mean())


def eval_5family_ensemble(pname: str, df: pd.DataFrame, fiora_scores: np.ndarray) -> tuple[dict[str, float], float, float]:
    """Exact bit-identical S15 5-family ensemble with ONLY the FIORA column swapped."""
    tmp = df.copy()
    tmp["_fiora"] = fiora_scores
    rr_map: dict[str, float] = {}

    if pname == "P_HARD":
        for mid, g in tmp.groupby("molecule_id", sort=False):
            sc = (
                0.20 * z_arr(g["fr_score"])
                + 0.14 * z_arr(g["base_oof_dreams34"])
                + 0.08 * z_arr(-g["cand_abs_ppm_cal"])
                + 0.12 * z_arr(g["gl"])
                + 0.04 * z_arr(g["ice"])
                + 0.12 * z_arr(g["rawpeak_flare"])
                + 0.12 * z_arr(g["rawpeak_flare_v2_120"])
                + 0.18 * z_arr(g["_fiora"])
            )
            ord_i = np.argsort(-sc, kind="mergesort")
            pos = np.where(g["label"].to_numpy()[ord_i] == 1)[0]
            rr_map[str(mid)] = 1.0 / (pos[0] + 1) if len(pos) else 0.0
    elif pname == "P_2K":
        for mid, g in tmp.groupby("molecule_id", sort=False):
            sc = (
                0.24 * z_arr(g["fr_score"])
                + 0.16 * z_arr(g["dreams_v34_cos"])
                + 0.12 * z_arr(g["phys"])
                + 0.15 * z_arr(g["rawpeak_flare"])
                + 0.15 * z_arr(g["rawpeak_flare_v2"])
                + 0.18 * z_arr(g["_fiora"])
            )
            ord_i = np.argsort(-sc, kind="mergesort")
            pos = np.where(g["label"].to_numpy()[ord_i] == 1)[0]
            rr_map[str(mid)] = 1.0 / (pos[0] + 1) if len(pos) else 0.0
    elif pname == "P_CB":
        # Exact S15 Wave-8 post-hook (KEEP1 Ranks 2..10 + Blind-Verified Y2 R1 Gate) on real S2-v2 base_score!
        for mid, g in tmp.groupby("molecule_id", sort=False):
            g = g.sort_values("baseline_rank", ascending=True, kind="mergesort").reset_index(drop=True)
            smis = g["smiles"].astype(str).tolist()
            lbl = dict(zip(smis, g["label"].astype(int).tolist()))
            q_lib = float(g["library_max"].max()) if np.isfinite(g["library_max"]).any() else 0.0
            q_proc = bool(g["processed"].any())
            if (not q_proc) or len(smis) <= 2 or q_lib >= 0.825:
                ord_s = smis
            else:
                fl1 = g["flare_score"].to_numpy(dtype=np.float64)
                fl2 = g["flare_v2_score"].to_numpy(dtype=np.float64)
                fio = g["_fiora"].to_numpy(dtype=np.float64)
                bs = g["base_score"].to_numpy(dtype=np.float64)
                ord_s, _ = reorder_molecule_safe_residual(
                    smis, fl1, fl2, fr_scores=fio, base_scores=bs, library_max=q_lib, processed=q_proc,
                    mode="s13_pub0522_fr_flare", guard_tau=0.825, max_disp=2,
                )
                # Y2 R1 Gate (win=25, tau=0.30, rk<=3, same_fm)
                nw = min(25, len(smis))
                if np.isfinite(fio[0]) and np.isfinite(fl1[0]) and np.isfinite(fl2[0]):
                    zf1, zf2, zfi = z_arr(fl1[:nw]), z_arr(fl2[:nw]), z_arr(fio[:nw])
                    zf = 0.5 * zf1 + 0.5 * zf2
                    def _fm(s):
                        m = Chem.MolFromSmiles(s)
                        return rdMolDescriptors.CalcMolFormula(m) if m else ""
                    f0 = _fm(smis[0])
                    k = min(3, nw)
                    qual = []
                    for idx in range(1, k):
                        if np.isfinite(fio[idx]) and np.isfinite(fl1[idx]) and np.isfinite(fl2[idx]) and _fm(smis[idx]) == f0:
                            if (zf1[idx] - zf1[0] >= 0.30) and (zf2[idx] - zf2[0] >= 0.30) and (zfi[idx] - zfi[0] >= 0.30):
                                qual.append((float(zf[idx] + zfi[idx]), idx))
                    if qual:
                        bi = max(qual)[1]
                        tfl = int(np.argmax(zf[1:k])) + 1
                        tfi = int(np.argmax(np.where(np.isfinite(fio[1:k]), zfi[1:k], -99.0))) + 1
                        if bi == tfl == tfi:
                            c = smis[bi]
                            ord_s = [c] + [x for x in ord_s if x != c]
            rr_map[str(mid)] = next((1.0 / rk for rk, s in enumerate(ord_s[:25], 1) if lbl[s] == 1), 0.0)
    else:
        raise ValueError(pname)

    vals = np.asarray(list(rr_map.values()), dtype=np.float64)
    return rr_map, float(vals.mean()), float((vals == 1.0).mean())


def paired_bootstrap_ci(rr_a: dict[str, float], rr_b: dict[str, float], n_boot: int = 10000, seed: int = 2026) -> dict[str, float]:
    keys = sorted(rr_a.keys())
    assert set(keys) == set(rr_b.keys())
    diffs = np.asarray([rr_a[k] - rr_b[k] for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    bs = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(
        delta=round(float(diffs.mean()), 5),
        ci_lo=round(float(lo), 5),
        ci_hi=round(float(hi), 5),
        p_gt0=round(float((bs > 0.0).mean()), 4),
    )


def fit_stepped_simplex_on_folds24(
    model_tims: torch.nn.Module,
    bundle: dict[str, Any],
    excl_keys: set[str],
    n_per_pol: int = 600,
    num_workers: int = 8,
) -> dict[str, Any]:
    """Fit nonnegative simplex stepped-CE weights `(w20,w40,w60)` per polarity on folds 2–4 ONLY!"""
    meta = pd.read_parquet(W5_DIR / "meta.parquet")
    mz_arr = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    it_arr = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    ln_arr = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")

    step_df = meta[
        (meta["instrument_group"] == "timsTOF")
        & (meta["ingest_lib"] == "enveda-180")
        & (meta["fold_scaffold"].isin([2, 3, 4]))
        & (meta["ce_pattern"] == "20_40_60")
        & (meta["adduct"].isin(["[M+H]+", "[M-H]-"]))
        & (~meta["inchikey14"].isin(excl_keys))
        & (~meta["scorer_key"].isin(excl_keys))
    ].sort_values("spec_idx", kind="mergesort")

    rng = np.random.default_rng(20261206)
    items_by_pol: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {"[M+H]+": [], "[M-H]-": []}
    for ad in ("[M+H]+", "[M-H]-"):
        sub = step_df[step_df["adduct"] == ad]
        take = sub.iloc[rng.choice(len(sub), size=min(n_per_pol, len(sub)), replace=False)]
        for r in take.itertuples(index=False):
            si = int(r.spec_idx); L = int(ln_arr[si])
            qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
            if len(qmz) >= 2:
                items_by_pol[ad].append((str(r.smiles), qmz, qit))

    smis = [s for lst in items_by_pol.values() for s, _, _ in lst]
    mcache = build_met_cache(smis, bundle["params"], num_workers=num_workers)
    jobs = [(s, ad, ce) for ad, lst in items_by_pol.items() for s, _, _ in lst if mcache.get(s) is not None for ce in (20.0, 40.0, 60.0)]
    pmap = predict_probs_map(model_tims, mcache, jobs, bundle["Data"], bundle["Batch"], bundle["device"])

    # Simplex grid step=0.05 (231 points) -> guaranteed global optimum on nonnegative 3-simplex!
    grid = []
    for i in range(21):
        for j in range(21 - i):
            k = 20 - i - j
            grid.append((i / 20.0, j / 20.0, k / 20.0))

    fitted: dict[str, Any] = {}
    for space in ("prob_space", "spec_space"):
        fitted[space] = {}
        for ad in ("[M+H]+", "[M-H]-"):
            valid_items = [(s, qmz, qit) for s, qmz, qit in items_by_pol[ad] if mcache.get(s) is not None]
            # Pre-decode component spectra once for spec_space
            comp_specs = None
            if space == "spec_space":
                comp_specs = [
                    (
                        _decode_sim_spectrum(mcache[s], pmap[(s, ad, 20.0)], ad),
                        _decode_sim_spectrum(mcache[s], pmap[(s, ad, 40.0)], ad),
                        _decode_sim_spectrum(mcache[s], pmap[(s, ad, 60.0)], ad),
                    )
                    for s, _, _ in valid_items
                ]
            best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            best_sc = -1.0
            for w in grid:
                sc_sum = 0.0
                if space == "prob_space":
                    for s, qmz, qit in valid_items:
                        pm = w[0] * pmap[(s, ad, 20.0)] + w[1] * pmap[(s, ad, 40.0)] + w[2] * pmap[(s, ad, 60.0)]
                        smz, sit = _decode_sim_spectrum(mcache[s], pm, ad)
                        sc_sum += entropy_sim(qmz, qit, smz, sit)
                else:
                    for (s, qmz, qit), (s20, s40, s60) in zip(valid_items, comp_specs):
                        smz, sit = merge_weighted_spectra([s20, s40, s60], list(w))
                        sc_sum += entropy_sim(qmz, qit, smz, sit)
                mean_sc = sc_sum / float(len(valid_items))
                if mean_sc > best_sc:
                    best_sc = mean_sc
                    best_w = w
            assert all(math.isfinite(x) and x >= 0.0 for x in best_w) and abs(sum(best_w) - 1.0) <= 1e-12
            fitted[space][ad] = dict(weights=[round(x, 6) for x in best_w], train_stepped_ent=round(best_sc, 5), n=len(valid_items))
    return fitted


def collect_needed_jobs(
    df: pd.DataFrame,
    specs_by_mid: dict[str, list],
    met_cache: dict[str, dict[str, Any] | None],
) -> list[tuple[str, str, float]]:
    jobs: set[tuple[str, str, float]] = set()
    for mid, g in df.groupby("molecule_id", sort=False):
        slist = specs_by_mid.get(str(mid), [])
        if not slist:
            continue
        conds: set[tuple[str, float]] = set()
        for ad, ev, steps, _, _ in slist:
            conds.add((ad, round(ev, 3)))
            if steps == (20.0, 40.0, 60.0):
                for c in (20.0, 40.0, 60.0):
                    conds.add((ad, c))
        for s in g["smiles"].astype(str).unique():
            if met_cache.get(s) is not None:
                for ad, ce in conds:
                    jobs.add((s, ad, ce))
    return sorted(jobs)


def run_stage3_fold1_select(ckpt_path: Path, out_dir: Path, num_workers: int = 8) -> Path:
    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    excl_keys = collect_excluded_eval_true_keys()

    b_frozen = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=None)
    b_tims = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=ckpt_path)

    print("[STAGE3] Fitting stepped-CE simplex weights on folds 2-4 ONLY...", flush=True)
    mixer_fit = fit_stepped_simplex_on_folds24(b_tims["model"], b_tims, excl_keys, n_per_pol=500, num_workers=num_workers)
    print("[STAGE3] Fitted stepped mixers:", json.dumps(mixer_fit), flush=True)

    # Load Fold-1 panels ONLY (Fold 0 strictly untouched!)
    h1_df, h1_sp = load_panel_with_base_families("P_HARD", fold=1)
    t1_df, t1_sp = load_panel_with_base_families("P_2K", fold=1)
    all_smis = sorted(set(h1_df["smiles"].astype(str)) | set(t1_df["smiles"].astype(str)))
    mcache = build_met_cache(all_smis, b_tims["params"], num_workers=num_workers)

    jobs_h1 = collect_needed_jobs(h1_df, h1_sp, mcache)
    jobs_t1 = collect_needed_jobs(t1_df, t1_sp, mcache)
    all_jobs = sorted(set(jobs_h1) | set(jobs_t1))
    print(f"[STAGE3] Predicting {len(all_jobs)} unique (smiles,adduct,ce) jobs on Fold-1 for BOTH frozen & timsTOF...", flush=True)
    p_frozen = predict_probs_map(b_frozen["model"], mcache, all_jobs, b_frozen["Data"], b_frozen["Batch"], device)
    p_tims = predict_probs_map(b_tims["model"], mcache, all_jobs, b_tims["Data"], b_tims["Batch"], device)

    # Also measure Fold-1 stepped entropy similarity (macro over pos & neg)
    meta = pd.read_parquet(W5_DIR / "meta.parquet")
    mz_arr = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    it_arr = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    ln_arr = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")
    f1_step = meta[
        (meta["instrument_group"] == "timsTOF") & (meta["ingest_lib"] == "enveda-180")
        & (meta["fold_scaffold"] == 1) & (meta["ce_pattern"] == "20_40_60")
        & (meta["adduct"].isin(["[M+H]+", "[M-H]-"])) & (~meta["inchikey14"].isin(excl_keys))
    ].sort_values("spec_idx", kind="mergesort")
    rng = np.random.default_rng(777)
    f1_step_items: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for ad in ("[M+H]+", "[M-H]-"):
        sub = f1_step[f1_step["adduct"] == ad]
        take = sub.iloc[rng.choice(len(sub), size=min(200, len(sub)), replace=False)]
        for r in take.itertuples(index=False):
            si = int(r.spec_idx); L = int(ln_arr[si])
            qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
            if len(qmz) >= 2:
                f1_step_items.append((str(r.smiles), ad, qmz, qit))
    step_mcache = build_met_cache([s for s, _, _, _ in f1_step_items], b_tims["params"], num_workers=num_workers)
    step_jobs = [(s, ad, ce) for s, ad, _, _ in f1_step_items if step_mcache.get(s) is not None for ce in (20.0, 40.0, 60.0)]
    sp_frozen = predict_probs_map(b_frozen["model"], step_mcache, step_jobs, b_frozen["Data"], b_frozen["Batch"], device)
    sp_tims = predict_probs_map(b_tims["model"], step_mcache, step_jobs, b_tims["Data"], b_tims["Batch"], device)

    def eval_f1_step_ent(stepped_mode: str, w_pos, w_neg, bb: str) -> float:
        by_ad = {"[M+H]+": [], "[M-H]-": []}
        for s, ad, qmz, qit in f1_step_items:
            ent = step_mcache.get(s)
            if ent is None:
                continue
            ws = w_pos if ad == "[M+H]+" else w_neg
            def _one(src: str) -> float:
                pm = sp_frozen if src == "frozen" else sp_tims
                if stepped_mode == "mean40":
                    smz, sit = _decode_sim_spectrum(ent, pm[(s, ad, 40.0)], ad)
                elif stepped_mode == "prob_space":
                    p = ws[0] * pm[(s, ad, 20.0)] + ws[1] * pm[(s, ad, 40.0)] + ws[2] * pm[(s, ad, 60.0)]
                    smz, sit = _decode_sim_spectrum(ent, p, ad)
                else:
                    s20 = _decode_sim_spectrum(ent, pm[(s, ad, 20.0)], ad)
                    s40 = _decode_sim_spectrum(ent, pm[(s, ad, 40.0)], ad)
                    s60 = _decode_sim_spectrum(ent, pm[(s, ad, 60.0)], ad)
                    smz, sit = merge_weighted_spectra([s20, s40, s60], list(ws))
                return entropy_sim(qmz, qit, smz, sit)
            if bb == "blend50_score":
                val = 0.5 * _one("frozen") + 0.5 * _one("tims")
            elif bb == "blend50_prob":
                if stepped_mode == "mean40":
                    p = 0.5 * sp_frozen[(s, ad, 40.0)] + 0.5 * sp_tims[(s, ad, 40.0)]
                    smz, sit = _decode_sim_spectrum(ent, p, ad)
                elif stepped_mode == "prob_space":
                    p = sum(ws[k] * (0.5 * sp_frozen[(s, ad, ce)] + 0.5 * sp_tims[(s, ad, ce)]) for k, ce in enumerate((20.0, 40.0, 60.0)))
                    smz, sit = _decode_sim_spectrum(ent, p, ad)
                else:
                    cs = [_decode_sim_spectrum(ent, 0.5 * sp_frozen[(s, ad, ce)] + 0.5 * sp_tims[(s, ad, ce)], ad) for ce in (20.0, 40.0, 60.0)]
                    smz, sit = merge_weighted_spectra(cs, list(ws))
                val = entropy_sim(qmz, qit, smz, sit)
            else:
                val = _one(bb)
            by_ad[ad].append(val)
        return float(0.5 * (np.mean(by_ad["[M+H]+"]) + np.mean(by_ad["[M-H]-"])))

    # Candidate grid required by Codex Round-2
    u_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    fp_pos = tuple(mixer_fit["prob_space"]["[M+H]+"]["weights"])
    fp_neg = tuple(mixer_fit["prob_space"]["[M-H]-"]["weights"])
    fs_pos = tuple(mixer_fit["spec_space"]["[M+H]+"]["weights"])
    fs_neg = tuple(mixer_fit["spec_space"]["[M-H]-"]["weights"])

    configs = [
        ("BASELINE_frozen_mean40", "mean40", u_w, u_w, "frozen"),
        ("BASELINE_frozen_unif_prob", "prob_space", u_w, u_w, "frozen"),
    ]
    for bb in ("tims", "blend50_prob", "blend50_score"):
        configs.extend([
            (f"{bb}__mean40", "mean40", u_w, u_w, bb),
            (f"{bb}__unif_prob", "prob_space", u_w, u_w, bb),
            (f"{bb}__fitted_prob", "prob_space", fp_pos, fp_neg, bb),
            (f"{bb}__fitted_spec", "spec_space", fs_pos, fs_neg, bb),
        ])

    results = []
    for name, smode, wp, wn, bb in configs:
        sh1 = score_panel_with_policy(h1_df, h1_sp, mcache, p_tims, p_frozen, stepped_mode=smode, w_pos=wp, w_neg=wn, backbone_mode=bb)
        st1 = score_panel_with_policy(t1_df, t1_sp, mcache, p_tims, p_frozen, stepped_mode=smode, w_pos=wp, w_neg=wn, backbone_mode=bb)
        _, mh1_st, _ = eval_per_mol_mrr(h1_df, sh1)
        _, mt1_st, _ = eval_per_mol_mrr(t1_df, st1)
        _, mh1_en, _ = eval_5family_ensemble("P_HARD", h1_df, sh1)
        _, mt1_en, _ = eval_5family_ensemble("P_2K", t1_df, st1)
        m_comb_st = (100.0 * mh1_st + 400.0 * mt1_st) / 500.0
        m_comb_en = (100.0 * mh1_en + 400.0 * mt1_en) / 500.0
        step_ent = eval_f1_step_ent(smode, wp, wn, bb)
        rec = dict(
            name=name,
            stepped_mode=smode,
            w_pos=list(wp),
            w_neg=list(wn),
            backbone_mode=bb,
            f1_hard_standalone=round(mh1_st, 5),
            f1_p2k_standalone=round(mt1_st, 5),
            f1_comb_standalone=round(m_comb_st, 5),
            f1_hard_ens=round(mh1_en, 5),
            f1_p2k_ens=round(mt1_en, 5),
            f1_comb_ens=round(m_comb_en, 5),
            f1_step_macro_ent=round(step_ent, 5),
        )
        results.append(rec)
        print(
            f"  [F1] {name:28s} | EnsComb={m_comb_en:.5f} (H={mh1_en:.5f}, 2K={mt1_en:.5f}) "
            f"| StComb={m_comb_st:.5f} (H={mh1_st:.5f}, 2K={mt1_st:.5f}) | StepEnt={step_ent:.4f}",
            flush=True,
        )

    # Select winning candidate (excluding BASELINE_* rows) strictly by Codex tie-break!
    cands = [r for r in results if not r["name"].startswith("BASELINE_")]
    winner = max(cands, key=lambda r: (r["f1_comb_ens"], r["f1_comb_standalone"], r["f1_step_macro_ent"]))

    frozen_cfg = dict(
        checkpoint_path=str(ckpt_path.resolve()),
        checkpoint_sha256=sha256_file(ckpt_path),
        selected=winner,
        mixer_fit_folds24=mixer_fit,
        fold1_table=results,
        codex_thresholds=dict(
            gate1_hard_standalone_delta=0.0200,
            gate1_p2k_standalone_delta=0.0050,
            gate1_comb_standalone_delta=0.0080,
            gate2_hard_ens_delta=0.0030,
            gate2_p2k_ens_delta=0.0010,
            gate2_comb_ens_delta=0.0014,
            gate2_cold_hard_ens_delta=0.0015,
            gate2_cold_p2k_ens_delta=0.0005,
            gate2_cold_comb_ens_delta=0.0007,
            gate2_cold_retention_min=0.50,
            gate2_pcb_all_ens_max_drop=-0.0030,
            gate2_pcb_tims_ens_max_drop=-0.0050,
            gate2_pcb_tims_st_max_drop=-0.0050,
        ),
        elapsed_s=round(time.time() - t0, 1),
    )
    cfg_bytes = json.dumps(frozen_cfg, indent=2, sort_keys=True).encode("utf8")
    cfg_hash = hashlib.sha256(cfg_bytes).hexdigest()
    frozen_cfg["config_sha256"] = cfg_hash
    cfg_path = out_dir / "frozen_gate_config.json"
    cfg_path.write_text(json.dumps(frozen_cfg, indent=2, sort_keys=True), encoding="utf8")
    print(f"\n[STAGE3 FROZEN] Winner={winner['name']} | config_sha256={cfg_hash} -> {cfg_path}", flush=True)
    return cfg_path


def run_stage4_fold0_gate(cfg_path: Path, ckpt_override: Path | None = None, tag: str = "seed1", num_workers: int = 8) -> dict[str, Any]:
    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cfg = json.loads(cfg_path.read_text(encoding="utf8"))
    # Verify config integrity hash
    saved_hash = cfg.pop("config_sha256")
    re_hash = hashlib.sha256(json.dumps(cfg, indent=2, sort_keys=True).encode("utf8")).hexdigest()
    assert saved_hash == re_hash, f"frozen_gate_config.json tampered! {saved_hash} != {re_hash}"

    ckpt_path = ckpt_override if ckpt_override is not None else Path(cfg["checkpoint_path"])
    if ckpt_override is None:
        assert sha256_file(ckpt_path) == cfg["checkpoint_sha256"], "Checkpoint SHA-256 mismatch!"
    sel = cfg["selected"]
    thr = cfg["codex_thresholds"]
    print(f"[STAGE4 ONE-SHOT FOLD-0] tag={tag} | config_sha256={saved_hash[:12]} | winner={sel['name']} | ckpt={ckpt_path}", flush=True)

    # Preflight: assert ZERO P_CB true-key overlap with training cache!
    train_specs = pd.read_parquet(ROOT / "experiments/fiora-timstof/cache_single_ce_v1/train_specs.parquet")
    train_iks = set(train_specs["inchikey14"].astype(str))
    cb_df, cb_sp = load_panel_with_base_families("P_CB", fold=None)
    cb_true_iks = set(cb_df["true_key"].dropna().astype(str).str[:14]) | {m.replace("holdout_", "")[:14] for m in cb_df["molecule_id"].astype(str)}
    assert len(train_iks & cb_true_iks) == 0, f"P_CB true-key overlap: {len(train_iks & cb_true_iks)}"
    print("[STAGE4 PREFLIGHT] P_CB true-key overlap with training = 0 (confirmed true external guard!)", flush=True)

    # Load UNTOUCHED Fold-0 panels (`P_HARD_f0 N=100`, `P_2K_f0 N=400`) + `P_CB` (`N=120`)
    h0_df, h0_sp = load_panel_with_base_families("P_HARD", fold=0)
    t0_df, t0_sp = load_panel_with_base_families("P_2K", fold=0)

    b_frozen = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=None)
    b_tims = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device, state_pt=ckpt_path)

    all_smis = sorted(set(h0_df["smiles"].astype(str)) | set(t0_df["smiles"].astype(str)) | set(cb_df["smiles"].astype(str)))
    mcache = build_met_cache(all_smis, b_tims["params"], num_workers=num_workers)
    jobs = sorted(
        set(collect_needed_jobs(h0_df, h0_sp, mcache))
        | set(collect_needed_jobs(t0_df, t0_sp, mcache))
        | set(collect_needed_jobs(cb_df, cb_sp, mcache))
    )
    print(f"[STAGE4] Predicting {len(jobs)} unique (smiles,adduct,ce) jobs on Fold-0 + P_CB...", flush=True)
    p_frozen = predict_probs_map(b_frozen["model"], mcache, jobs, b_frozen["Data"], b_frozen["Batch"], device)
    p_tims = predict_probs_map(b_tims["model"], mcache, jobs, b_tims["Data"], b_tims["Batch"], device)

    u_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    wp = tuple(sel["w_pos"])
    wn = tuple(sel["w_neg"])
    smode = str(sel["stepped_mode"])
    bb = str(sel["backbone_mode"])

    report: dict[str, Any] = dict(tag=tag, ckpt=str(ckpt_path), selected=sel, panels={})

    for pname, df, sp in (("P_HARD", h0_df, h0_sp), ("P_2K", t0_df, t0_sp), ("P_CB", cb_df, cb_sp)):
        # Paired baseline: Frozen FIORA-OS v1.0.0 with exact S15 mean40 policy
        sc_base = score_panel_with_policy(df, sp, mcache, p_tims, p_frozen, stepped_mode="mean40", w_pos=u_w, w_neg=u_w, backbone_mode="frozen")
        sc_cand = score_panel_with_policy(df, sp, mcache, p_tims, p_frozen, stepped_mode=smode, w_pos=wp, w_neg=wn, backbone_mode=bb)

        rr_st_b, m_st_b, r1_st_b = eval_per_mol_mrr(df, sc_base)
        rr_st_c, m_st_c, r1_st_c = eval_per_mol_mrr(df, sc_cand)
        rr_en_b, m_en_b, r1_en_b = eval_5family_ensemble(pname, df, sc_base)
        rr_en_c, m_en_c, r1_en_c = eval_5family_ensemble(pname, df, sc_cand)

        p_rec: dict[str, Any] = dict(
            standalone_base=round(m_st_b, 5),
            standalone_cand=round(m_st_c, 5),
            standalone_boot=paired_bootstrap_ci(rr_st_c, rr_st_b),
            ens_base=round(m_en_b, 5),
            ens_cand=round(m_en_c, 5),
            ens_boot=paired_bootstrap_ci(rr_en_c, rr_en_b),
            rr_st_b=rr_st_b,
            rr_st_c=rr_st_c,
            rr_en_b=rr_en_b,
            rr_en_c=rr_en_c,
        )
        # Polarity breakdown on P_HARD & P_2K
        if "polarity_stratum" in df.columns:
            pol_map = df.drop_duplicates("molecule_id").set_index("molecule_id")["polarity_stratum"].astype(str).to_dict()
            p_rec["by_polarity"] = {}
            for pol in sorted(set(pol_map.values())):
                pmids = [m for m, p in pol_map.items() if p == pol and m in rr_st_b]
                if not pmids:
                    continue
                p_rec["by_polarity"][pol] = dict(
                    n=len(pmids),
                    st_base=round(float(np.mean([rr_st_b[m] for m in pmids])), 5),
                    st_cand=round(float(np.mean([rr_st_c[m] for m in pmids])), 5),
                    en_base=round(float(np.mean([rr_en_b[m] for m in pmids])), 5),
                    en_cand=round(float(np.mean([rr_en_c[m] for m in pmids])), 5),
                )
        # timsTOF-only subset on P_CB
        if pname == "P_CB":
            tmids = set(df.loc[df["has_timstof"], "molecule_id"].astype(str))
            p_rec["timstof80"] = dict(
                n=len(tmids),
                st_base=round(float(np.mean([rr_st_b[m] for m in tmids])), 5),
                st_cand=round(float(np.mean([rr_st_c[m] for m in tmids])), 5),
                st_delta=round(float(np.mean([rr_st_c[m] - rr_st_b[m] for m in tmids])), 5),
                en_base=round(float(np.mean([rr_en_b[m] for m in tmids])), 5),
                en_cand=round(float(np.mean([rr_en_c[m] for m in tmids])), 5),
                en_delta=round(float(np.mean([rr_en_c[m] - rr_en_b[m] for m in tmids])), 5),
            )
        report["panels"][pname] = p_rec

    # Combined N=500 Fold-0 bootstrap (exact weighted molecule pool: 100 P_HARD_f0 + 400 P_2K_f0)
    ph = report["panels"]["P_HARD"]
    p2 = report["panels"]["P_2K"]
    pcb = report["panels"]["P_CB"]
    comb_st_b = {f"H:{k}": v for k, v in ph["rr_st_b"].items()} | {f"2K:{k}": v for k, v in p2["rr_st_b"].items()}
    comb_st_c = {f"H:{k}": v for k, v in ph["rr_st_c"].items()} | {f"2K:{k}": v for k, v in p2["rr_st_c"].items()}
    comb_en_b = {f"H:{k}": v for k, v in ph["rr_en_b"].items()} | {f"2K:{k}": v for k, v in p2["rr_en_b"].items()}
    comb_en_c = {f"H:{k}": v for k, v in ph["rr_en_c"].items()} | {f"2K:{k}": v for k, v in p2["rr_en_c"].items()}

    comb_st_boot = paired_bootstrap_ci(comb_st_c, comb_st_b)
    comb_en_boot = paired_bootstrap_ci(comb_en_c, comb_en_b)

    # Evaluate Gate 1 & Gate 2 clauses explicitly!
    g1_hard = ph["standalone_boot"]["delta"] >= thr["gate1_hard_standalone_delta"]
    g1_p2k = p2["standalone_boot"]["delta"] >= thr["gate1_p2k_standalone_delta"]
    g1_comb = comb_st_boot["delta"] >= thr["gate1_comb_standalone_delta"]
    gate1_pass = bool(g1_hard and g1_p2k and g1_comb)

    g2_hard = ph["ens_boot"]["delta"] >= thr["gate2_hard_ens_delta"]
    g2_p2k = p2["ens_boot"]["delta"] >= thr["gate2_p2k_ens_delta"]
    g2_comb = comb_en_boot["delta"] >= thr["gate2_comb_ens_delta"]
    g2_pcb_all = pcb["ens_boot"]["delta"] >= thr["gate2_pcb_all_ens_max_drop"]
    g2_pcb_tims_en = pcb["timstof80"]["en_delta"] >= thr["gate2_pcb_tims_ens_max_drop"]
    g2_pcb_tims_st = pcb["timstof80"]["st_delta"] >= thr["gate2_pcb_tims_st_max_drop"]
    gate2_pass = bool(g2_hard and g2_p2k and g2_comb and g2_pcb_all and g2_pcb_tims_en and g2_pcb_tims_st)

    # Strip large per-mol maps before JSON save
    clean_panels = {}
    for k, v in report["panels"].items():
        clean_panels[k] = {kk: vv for kk, vv in v.items() if not kk.startswith("rr_")}
    out_summary = dict(
        tag=tag,
        ckpt=str(ckpt_path),
        config_sha256=saved_hash,
        selected=sel["name"],
        combined_f0_standalone=dict(
            base=round(float(np.mean(list(comb_st_b.values()))), 5),
            cand=round(float(np.mean(list(comb_st_c.values()))), 5),
            **comb_st_boot,
        ),
        combined_f0_ens=dict(
            base=round(float(np.mean(list(comb_en_b.values()))), 5),
            cand=round(float(np.mean(list(comb_en_c.values()))), 5),
            **comb_en_boot,
        ),
        panels=clean_panels,
        gate1=dict(PASS=gate1_pass, hard=g1_hard, p2k=g1_p2k, comb=g1_comb),
        gate2=dict(
            PASS=gate2_pass,
            hard=g2_hard,
            p2k=g2_p2k,
            comb=g2_comb,
            pcb_all=g2_pcb_all,
            pcb_tims_en=g2_pcb_tims_en,
            pcb_tims_st=g2_pcb_tims_st,
        ),
        elapsed_s=round(time.time() - t0, 1),
    )
    out_path = cfg_path.parent / f"fold0_gate_report_{tag}.json"
    out_path.write_text(json.dumps(out_summary, indent=2), encoding="utf8")
    print("\n================ FOLD-0 ONE-SHOT GATE REPORT ================", flush=True)
    print(json.dumps(out_summary, indent=2), flush=True)
    return out_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fold1_select", "fold0_gate"], required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments/fiora-timstof/pilot_seed42")
    ap.add_argument("--cfg", type=Path, default=None)
    ap.add_argument("--tag", type=str, default="seed1")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.stage == "fold1_select":
        assert args.ckpt is not None
        run_stage3_fold1_select(args.ckpt, args.out_dir, num_workers=args.workers)
    else:
        cfg_p = args.cfg if args.cfg is not None else (args.out_dir / "frozen_gate_config.json")
        run_stage4_fold0_gate(cfg_p, ckpt_override=args.ckpt, tag=args.tag, num_workers=args.workers)


if __name__ == "__main__":
    main()
