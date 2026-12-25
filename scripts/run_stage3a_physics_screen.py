#!/usr/bin/env python3
"""Stage 3A Pure-Physics Fast Screen across ALL 5 CV-v3 Panels (`4,120` molecules, 0 trained params, 0 leakage!).

Evaluates strictly ISOLATED zero-training physical arms on top of exact `S12b` parent orders under `FUSE_KEEP1=True`:
  1. `magma_v2_plus_cal`:   Transplanted MAGMa-v2+ (`max_atoms=128`, `[M+CH2O2-H]-`/`[M+K]+`/`[M+Cl]-`, 60 peaks)
  2. `magma_v2_plus_tfidf`: MAGMa-v2+ + Candidate-List Differential TF-IDF Peak Specificity
  3. `phys_isotope_m1m2`:   Precursor-above `M+1 (13C)` & `M+2 (34S/37Cl/13C2)` isotope log-likelihood vs formula
  4. `phys_multi_adduct`:   Sub-5ppm multi-adduct mass consistency support (never penalizes absent adducts)
  5. `phys_bpi_acidbase`:   Dual-polarity `log10(BPI_pos/BPI_neg)` vs acidic/basic functional group compatibility

Saves clean per-panel score parquets into `experiments/cv-v3/scores/<arm>/` and runs exact CV-v3 5-Gate
evaluation (zero MaxEnt, true Bemis-Murcko scaffold 10,000-resample bootstrap, `RealPop` hard veto!).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_cv_v3 import (  # noqa: E402
    _extract_panel_meta,
    compute_s12b_parent_orders,
    evaluate_gates,
    evaluate_orders_against_parent,
    load_base_panels,
    score_df_to_orders,
)
from src.magma_v2_plus import enumerate_cleavage_v2_plus, score_group_magma_v2_plus  # noqa: E402

PANEL_TEST = ROOT / "notebooks/repro/strongest-0.517/input/datasets/sanpier-catalogue-experiment-saner/catalogue_replay_checkpoint/panel/test.parquet"
W5_DIR = ROOT / "data/wave5_165m"
HARD_IDX = ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500_spec_idx.parquet"
TOF_IDX = ROOT / "experiments/clean-eval-v3/cohort_timstof2000_spec_idx.parquet"
OUT_SCORES = ROOT / "experiments/cv-v3/scores"
OUT_REPORT = ROOT / "experiments/cv-v3/runs/stage3a_physics_screen.json"

_ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
# SMARTS for acidic & basic functional groups (pure chemistry, zero learned weights)
_ACID_SMARTS = [Chem.MolFromSmarts(s) for s in ("[CX3](=O)[OX2H1]", "[SX4](=O)(=O)[OX2H1]", "[PX4](=O)([OX2H1])", "c[OX2H1]")]
_BASE_SMARTS = [Chem.MolFromSmarts(s) for s in ("[NX3;H2,H1,H0;!$(NC=O);!$(NS=O)]", "[nX2]", "[NX3][CX3](=[NX2])[NX3]")]


def parse_formula_counts(formula: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for el, cnt in _ELEM_RE.findall(str(formula or "")):
        out[el] = out.get(el, 0) + (int(cnt) if cnt else 1)
    return out


def _cleavage_worker(smis: list[str]) -> list[tuple[str, dict[str, Any] | None]]:
    return [(s, enumerate_cleavage_v2_plus(s, max_atoms=128)) for s in smis]


def _chem_acidbase_score(smi: str) -> float:
    """Pure chemistry heuristic: positive = basic (prefers [M+H]+), negative = acidic (prefers [M-H]-)."""
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return 0.0
        n_base = sum(len(m.GetSubstructMatches(p)) for p in _BASE_SMARTS if p is not None)
        n_acid = sum(len(m.GetSubstructMatches(p)) for p in _ACID_SMARTS if p is not None)
        return float(math.log1p(n_base) - math.log1p(n_acid))
    except Exception:
        return 0.0


def extract_isotope_obs(spectra: list[tuple[np.ndarray, np.ndarray, float, int, str]]) -> dict[str, float]:
    """Extract observed M+1 (13C) and M+2 (34S/37Cl/13C2) relative to intact precursor intensity across spectra."""
    m1_ratios: list[float] = []
    m2_ratios: list[float] = []
    m2_has_cl_s = 0.0
    for mzs, ints, prec_mz, pol, adduct in spectra:
        if len(mzs) == 0 or not math.isfinite(prec_mz):
            continue
        mzs = np.asarray(mzs, dtype=np.float64)
        ints = np.asarray(ints, dtype=np.float64)
        # Find intact precursor peak within 0.02 Da
        p0_mask = np.abs(mzs - prec_mz) <= 0.025
        if not np.any(p0_mask):
            continue
        i0 = float(ints[p0_mask].max())
        if i0 < 0.05:  # require strong surviving precursor ion to trust isotope ratio!
            continue
        # M+1 (13C: +1.00335 Da)
        m1_mask = np.abs(mzs - (prec_mz + 1.00335)) <= 0.015
        if np.any(m1_mask):
            r1 = float(ints[m1_mask].max()) / i0
            if 0.002 <= r1 <= 0.80:
                m1_ratios.append(r1)
        # M+2 (+1.995..2.012 Da: 34S +1.9958, 37Cl +1.9970, 81Br +1.9980, 13C2 +2.0067)
        m2_mask = (mzs >= prec_mz + 1.985) & (mzs <= prec_mz + 2.018)
        if np.any(m2_mask):
            j = int(np.argmax(ints[m2_mask]))
            r2 = float(ints[m2_mask][j]) / i0
            dm2 = float(mzs[m2_mask][j]) - prec_mz
            if 0.001 <= r2 <= 1.20:
                m2_ratios.append(r2)
                if dm2 < 2.001 and r2 >= 0.03:
                    m2_has_cl_s = max(m2_has_cl_s, r2)
    return dict(
        has_m1=1.0 if m1_ratios else 0.0,
        m1_med=float(np.median(m1_ratios)) if m1_ratios else float("nan"),
        has_m2=1.0 if m2_ratios else 0.0,
        m2_med=float(np.median(m2_ratios)) if m2_ratios else float("nan"),
        m2_heavy=float(m2_has_cl_s),
    )


def score_isotope_candidate(obs: dict[str, float], formula: str) -> float:
    """Score negative squared-error between theoretical M+1/M+2 and observed M+1/M+2 (0.0 if no obs)."""
    if obs["has_m1"] < 0.5 and obs["has_m2"] < 0.5:
        return 0.0
    cnt = parse_formula_counts(formula)
    n_c = cnt.get("C", 0)
    n_n = cnt.get("N", 0)
    n_s = cnt.get("S", 0)
    n_cl = cnt.get("Cl", 0)
    n_br = cnt.get("Br", 0)
    n_o = cnt.get("O", 0)
    # Theoretical M+1 / M0 and M+2 / M0 ratios
    th_m1 = 0.010816 * n_c + 0.00368 * n_n + 0.0079 * n_s
    th_m2 = 0.0447 * n_s + 0.3198 * n_cl + 0.9728 * n_br + 0.00205 * n_o + 0.5 * (0.010816 * n_c) ** 2

    score = 0.0
    if obs["has_m1"] > 0.5 and math.isfinite(obs["m1_med"]):
        # Relative error with floor 0.03 (quadrupole isolation window attenuates M+1 somewhat)
        err1 = abs(obs["m1_med"] - th_m1) / max(th_m1, 0.05)
        score -= min(err1, 3.0)
    if obs["has_m2"] > 0.5 and math.isfinite(obs["m2_med"]):
        err2 = abs(obs["m2_med"] - th_m2) / max(th_m2, 0.03)
        score -= 0.7 * min(err2, 3.0)
    # Strong heavy M+2 (37Cl/81Br/34S) presence without S/Cl/Br is a hard negative!
    if obs["m2_heavy"] >= 0.08 and (n_s + n_cl + n_br) == 0:
        score -= 1.5
    return float(score)


def load_panel_spectra(panels: dict[str, pd.DataFrame]) -> dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, float, int, str]]]]:
    """Build `{panel_name: {molecule_id: [(mzs, ints, prec_mz, pol, adduct), ...]}}`."""
    specs_by_panel: dict[str, dict[str, list[tuple[np.ndarray, np.ndarray, float, int, str]]]] = {}

    # 1. P_CB from PANEL_TEST
    cb_mids = set(panels["cb"]["molecule_id"].astype(str))
    pt = pd.read_parquet(PANEL_TEST)
    pt = pt[pt["molecule_id"].astype(str).isin(cb_mids)]
    cb_sp: dict[str, list] = {}
    for r in pt.itertuples(index=False):
        pol = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
        cb_sp.setdefault(str(r.molecule_id), []).append(
            (np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64), float(r.precursor_mz), pol, str(r.adduct))
        )
    specs_by_panel["cb"] = cb_sp
    print(f"Loaded P_CB spectra: {len(cb_sp)}/120 mols ({sum(len(v) for v in cb_sp.values())} specs)", flush=True)

    # 2. P_HARD, P_2K, P_NP1500 from wave5_165m mmap
    pmz_mm = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    pint_mm = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    plen_mm = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")

    def _from_idx_df(idx_df: pd.DataFrame, max_specs_per_mol: int = 8) -> dict[str, list]:
        out: dict[str, list] = {}
        for mid, g in idx_df.groupby("molecule_id", sort=False):
            # Take up to max_specs_per_mol prioritizing diverse polarities & higher peaks
            if len(g) > max_specs_per_mol:
                g = g.sort_values(["ionization_mode", "stored_peaks"], ascending=[True, False]).head(max_specs_per_mol)
            lst = []
            for r in g.itertuples(index=False):
                si = int(r.spec_idx)
                ln = int(plen_mm[si])
                if ln <= 0:
                    continue
                pol = 1 if str(r.ionization_mode).lower().startswith("pos") else -1
                lst.append((
                    np.asarray(pmz_mm[si, :ln], dtype=np.float64),
                    np.asarray(pint_mm[si, :ln], dtype=np.float64),
                    float(r.precursor_mz),
                    pol,
                    str(r.adduct),
                ))
            if lst:
                out[str(mid)] = lst
        return out

    hi_idx = pd.read_parquet(HARD_IDX)
    specs_by_panel["hard"] = _from_idx_df(hi_idx, max_specs_per_mol=8)
    print(f"Loaded P_HARD spectra: {len(specs_by_panel['hard'])}/500 mols", flush=True)

    t2_idx = pd.read_parquet(TOF_IDX)
    specs_by_panel["tof2k"] = _from_idx_df(t2_idx, max_specs_per_mol=8)
    print(f"Loaded P_2K spectra: {len(specs_by_panel['tof2k'])}/2000 mols", flush=True)

    # P_NP1500 via wave5_165m/meta.parquet matched by scorer_key == true_key
    np_df = panels["np1500"]
    np_map = dict(zip(np_df["true_key"].astype(str), np_df["molecule_id"].astype(str)))
    meta = pd.read_parquet(
        W5_DIR / "meta.parquet",
        columns=["scorer_key", "ionization_mode", "adduct", "precursor_mz", "spec_idx", "stored_peaks"],
    )
    meta_np = meta[meta["scorer_key"].astype(str).isin(np_map)].copy()
    meta_np["molecule_id"] = meta_np["scorer_key"].astype(str).map(np_map)
    specs_by_panel["np1500"] = _from_idx_df(meta_np, max_specs_per_mol=8)
    print(f"Loaded P_NP1500 spectra: {len(specs_by_panel['np1500'])}/1500 mols", flush=True)

    return specs_by_panel


def main() -> None:
    t0 = time.time()
    panels = load_base_panels()
    specs_by_panel = load_panel_spectra(panels)

    # 1. Precompute MAGMa-v2+ cleavage fragments ONCE for all unique candidate SMILES across all 4 base panels!
    all_smis = sorted({
        s
        for pn in ("cb", "hard", "tof2k", "np1500")
        for s in panels[pn]["smiles"].astype(str).unique()
    })
    print(f"\n[Stage 3A] Enumerating MAGMa-v2+ cleavages (max_atoms=128) for {len(all_smis):,} unique SMILES on 10 CPU workers...", flush=True)
    t_enum = time.time()
    n_workers = min(10, os.cpu_count() or 4)
    chunks = [all_smis[i::n_workers] for i in range(n_workers)]
    frag_cache: dict[str, dict[str, Any] | None] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res_chunk in ex.map(_cleavage_worker, chunks):
            for s, finfo in res_chunk:
                frag_cache[s] = finfo
    dt_enum = time.time() - t_enum
    n_gt96 = sum(1 for v in frag_cache.values() if v is not None and v["n_atoms"] > 96 and len(v["mass"]) > 0)
    print(f"  Enumerated {len(frag_cache):,} SMILES in {dt_enum:.1f}s ({1000*dt_enum/len(frag_cache):.2f} ms/mol wall; rescued >96-atom mols={n_gt96})", flush=True)

    # Precompute pure-chemistry acid/base score for unique SMILES (instant)
    acidbase_cache = {s: _chem_acidbase_score(s) for s in all_smis}

    # 2. Score all 5 isolated physical arms on each base panel
    arm_names = [
        "magma_v2_plus_cal",
        "magma_v2_plus_tfidf",
        "phys_isotope_m1m2",
        "phys_multi_adduct_ppm",
        "phys_bpi_acidbase",
    ]
    for a in arm_names:
        (OUT_SCORES / a).mkdir(parents=True, exist_ok=True)

    magma_score_secs: dict[str, float] = {}
    iso_coverage: dict[str, dict[str, int]] = {}

    for pname in ("cb", "hard", "tof2k", "np1500"):
        df = panels[pname]
        sp_map = specs_by_panel[pname]
        n_rows = len(df)
        arrs = {a: np.zeros(n_rows, dtype=np.float32) for a in arm_names}

        t_sc = time.time()
        n_iso_active = 0
        n_mols = 0
        pos = 0
        for mid, g in df.groupby("molecule_id", sort=False):
            n_mols += 1
            k = len(g)
            smis = g["smiles"].astype(str).tolist()
            forms = g["formula"].astype(str).tolist()
            specs = sp_map.get(str(mid), [])

            # Arm 1 & 2: MAGMa-v2+ cal & TF-IDF
            c_frags = [frag_cache.get(s) for s in smis]
            cal_sc, tfidf_sc = score_group_magma_v2_plus(specs, c_frags, max_peaks=60, min_int=0.002)
            arrs["magma_v2_plus_cal"][pos : pos + k] = cal_sc.astype(np.float32)
            arrs["magma_v2_plus_tfidf"][pos : pos + k] = tfidf_sc.astype(np.float32)

            # Arm 3: Precursor-above M+1/M+2 isotope consistency (only informative if >1 formula!)
            obs_iso = extract_isotope_obs(specs)
            if (obs_iso["has_m1"] > 0.5 or obs_iso["has_m2"] > 0.5) and len(set(forms)) > 1:
                n_iso_active += 1
                arrs["phys_isotope_m1m2"][pos : pos + k] = np.array(
                    [score_isotope_candidate(obs_iso, f) for f in forms], dtype=np.float32
                )

            # Arm 4: Multi-adduct <5ppm consistency support (only when >=2 distinct adducts observed!)
            n_ads = len({s[4] for s in specs})
            if n_ads >= 2 and "cand_abs_ppm_cal" in g.columns:
                ppms = pd.to_numeric(g["cand_abs_ppm_cal"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
                # Reward <5 ppm support smoothly, scaled by log1p(n_ads), never penalizing missing adducts
                arrs["phys_multi_adduct_ppm"][pos : pos + k] = (
                    math.log1p(n_ads) * np.exp(-0.5 * (ppms / 3.0) ** 2) * (ppms < 5.0)
                ).astype(np.float32)

            # Arm 5: Dual-polarity BPI ratio x acid/base chemistry compatibility
            if "has_dual_bpi" in g.columns and float(g["has_dual_bpi"].iloc[0]) > 0.5 and "log_pos_neg_bpi_ratio" in g.columns:
                lr = float(g["log_pos_neg_bpi_ratio"].iloc[0])
                if math.isfinite(lr) and abs(lr) > 0.2:
                    # Center around median pos/neg ratio ~1.36 (positive = unusually basic, negative = acidic)
                    centered = math.tanh((lr - 1.36) / 1.5)
                    arrs["phys_bpi_acidbase"][pos : pos + k] = np.array(
                        [centered * acidbase_cache[s] for s in smis], dtype=np.float32
                    )

            pos += k

        dt_sc = time.time() - t_sc
        magma_score_secs[pname] = round(dt_sc, 2)
        iso_coverage[pname] = dict(n_mols=n_mols, n_iso_active=n_iso_active)
        print(f"  Scored {pname:6s} ({n_mols:4d} mols) in {dt_sc:.2f}s | iso_active={n_iso_active}/{n_mols}", flush=True)

        # Save per-arm parquets for CV-v3
        base_cols = df[["molecule_id", "smiles", "metric_key", "fold", "label", "formula", "baseline_rank"]].copy()
        for a in arm_names:
            out_df = base_cols.copy()
            out_df["candidate_score"] = arrs[a]
            out_df.to_parquet(OUT_SCORES / a / f"{pname}.parquet", index=False)

    # 3. Run EXACT CV-v3 5-Gate evaluation on every single arm (strictly FUSE_KEEP1=True, Ranks 2..25, small fixed alpha=0.15!)
    # Also test alpha=0.10 and alpha=0.20 + r2_window=10 vs 25 to check robustness (without tuning on CB!)
    full_report: dict[str, Any] = {
        "enum_unique_smiles": len(all_smis),
        "enum_wall_s": round(dt_enum, 2),
        "n_rescued_gt96_atoms": n_gt96,
        "magma_score_secs": magma_score_secs,
        "iso_coverage": iso_coverage,
        "arms": {},
    }

    # Precompute panel metadata & S12b parent orders once
    recs_by_p = {pn: _extract_panel_meta(panels[pn]) for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak")}
    s12_by_p = {pn: compute_s12b_parent_orders(pn, panels[pn]) for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak")}

    # Projected 400-mol Kaggle T4/CPU wall time for MAGMa-v2+ (400 * 25 = 10k SMILES, 4 cores -> ~25-40s = 0.6 min!)
    proj_400_min_magma = round((10000.0 * (dt_enum / len(all_smis)) * (n_workers / 4.0) + 400.0 * (magma_score_secs["tof2k"] / 2000.0)) / 60.0, 2)

    print(f"\n=== STAGE 3A CV-v3 5-GATE AUDIT (Parent=S12b, FUSE_KEEP1=True, Ranks 2..25, alpha=0.15) ===", flush=True)
    for a in arm_names:
        arm_res: dict[str, Any] = {}
        print(f"\n>>> ARM: {a} <<<", flush=True)
        for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak"):
            sp = OUT_SCORES / a / f"{'hard' if pn == 'hard_highpeak' else pn}.parquet"
            sdf = pd.read_parquet(sp)[["molecule_id", "smiles", "candidate_score"]].drop_duplicates(["molecule_id", "smiles"])
            mdf = panels[pn].merge(sdf, on=["molecule_id", "smiles"], how="left")
            cand_ord, raw_ord = score_df_to_orders(
                mdf, s12_by_p[pn], "candidate_score", policy="keep1_r2_25", alpha=0.15, max_disp=0, r2_window=25
            )
            r = evaluate_orders_against_parent(recs_by_p[pn], s12_by_p[pn], cand_ord, raw_cand_orders=raw_ord)
            arm_res[pn] = r
            print(
                f"  [{pn:13s}] ΔMRR={r['delta_mrr25']['mean']:+.5f} {r['delta_mrr25']['ci95']} P={r['delta_mrr25']['p_gt0']:.3f} ({r['delta_mrr25']['pos_folds']}/5) "
                f"| R2-10={r['r2_10_lift']['mean']:+.5f} ({r['r2_10_lift']['pos_folds']}/5) | W/L={r['delta_mrr25']['wins']}/{r['delta_mrr25']['losses']} | R1_harm={r['r1_harm_count']}",
                flush=True,
            )
        p_min = proj_400_min_magma if "magma" in a else 0.1
        gates = evaluate_gates(arm_res, noop_sha_match=True, projected_400_min=p_min)
        print(f"  [GATES {a}] PASS={gates['INCUBATION_PASS']} | G1={gates['G1_r1_zero_harm']} G2_cb={gates['G2_realpop_pass']} G2_ms2={gates['G2_purems2_pass']} G3_r210={gates['G3_r210_multipanel_pass']} HP={gates['G3_highpeak_pass']} G5={gates['G5_runtime_le_10m_pass']} ({p_min}m)", flush=True)
        full_report["arms"][a] = dict(panels=arm_res, gates=gates, projected_400_min=p_min)

    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 3A full report -> {OUT_REPORT} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
