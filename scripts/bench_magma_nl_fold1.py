#!/usr/bin/env python3
"""Fast CPU Orthogonality Benchmark on STRICT Fold-1 `P_HARD_f1 (N=100, 2500 cands)`.

Evaluates Zero-NIST, physics/rule-based signals from the newly installed
`mass-spectrometry` plugin:
  1. `MAGMa 1.3` (Apache-2.0, pure Python + RDKit): depth=2 (w=1) and depth=3 (w=1)
     exact published intensity-weighted bond-break penalty score + coverage.
  2. `neutral-loss-lookup` (MS2Analyzer Table S-1 atlas): neutral-loss <-> RDKit
     substructure SMARTS consistency score.

STRICT DISJOINTNESS: Touches ONLY `P_HARD` `fold == 1` (`N=100`). Never touches
Fold-0, NP250, or P_CB!
"""
from __future__ import annotations

import importlib
import json
import math
import multiprocessing as mp
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

MAGMA_PKG_DIR = str(
    ROOT / "tools/magma_src/MAGMa-bfad0ccf165e4af0b9f69e4a0f9235c0b28576d3/job/magma"
)
NL_ATLAS_PATH = Path(
    "/root/.gemini/config/plugins/mass-spectrometry/skills/neutral_loss_lookup/resources/neutral_losses_atlas.json"
)
BENCH_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_PATH = ROOT / "experiments/magma_nl_fold1_bench.json"

from scripts.eval_fiora_timstof_gates import load_panel_with_base_families


# Functional-group SMARTS compatibility rules for MS2Analyzer Table S-1 neutral losses.
# Each entry maps atlas formula -> list of RDKit SMARTS (candidate is compatible if ANY matches).
# Only includes losses that discriminate structural isomers (same molecular formula!).
NL_SMARTS_RULES: dict[str, list[str]] = {
    "H2O": ["[OX2H]", "[OX1]=[#6]", "[#8]"],  # stronger when -OH present; tracked separately below
    "NH3": ["[NX3;H2,H3]", "[NX3H1]", "[#7;H1,H2,H3]"],
    "CH3OH": ["[CH3][OX2]", "[CH3]OC=O", "[OX2H][CH2]"],
    "CO2": ["C(=O)[OX2]", "O=C([OX2])[OX2]", "O=C([NX3])[OX2]"],
    "HCOOH": ["C(=O)[OX2H]", "[CX3H1](=O)", "C(=O)[OX2]"],
    "C2H2O": ["[CH3]C(=O)[OX2,NX3,SX2]", "[CH2]C(=O)[OX2,NX3]"],
    "C2H4O2": ["[CH3]C(=O)[OX2]", "C(=O)[OX2][CH2][CH3]"],
    "HNCO": ["[NX3]C(=O)[OX2,NX3]", "[NX3H1]C(=O)"],
    "SO3": ["[SX4](=O)(=O)[OX2]", "[SX4](=O)(=O)[NX3]"],
    "SO2": ["[SX4](=O)(=O)"],
    "HPO3": ["[PX4](=O)([OX2])[OX2]"],
    "H3PO4": ["[PX4](=O)([OX2])([OX2])[OX2]"],
    "HCN": ["C#N", "[nX2,nX3]", "[NX3]"],
    "C6H10O5": [
        # Hexose / pyranose or furanose ring with >=3 oxygens attached
        "[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1[CX4][OX2]",
        "[OX2;r5,r6]1[CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1",
    ],
    "C6H10O4": [
        # Deoxyhexose (e.g., rhamnose/fucose)
        "[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1[CH3]",
        "[OX2;r6]1[CX4][CX4][CX4]([OX2])[CX4]([OX2])[CX4]1[CX4][OX2]",
    ],
    "C5H8O4": [
        # Pentose ring
        "[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1",
        "[OX2;r5]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]1[CX4][OX2]",
    ],
    "C6H8O6": [
        # Glucuronide ring
        "[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1C(=O)[OX2]",
    ],
    "C8H13NO5": [
        # N-acetylhexosamine
        "[OX2;r6]1[CX4][CX4]([NX3]C(=O)[CH3])[CX4]([OX2])[CX4]([OX2])[CX4]1",
    ],
}

# Tighter, higher-specificity isomer-discriminating subset (excludes trivial element/carbonyl H2O)
NL_STRICT_SMARTS: dict[str, list[str]] = {
    "H2O": ["[OX2H]"],  # specifically hydroxyl -OH vs ether/ketone isomers!
    "NH3": ["[NX3;H2]"],  # primary amine vs tertiary/aromatic N!
    "CH3OH": ["[CH3][OX2]"],  # methoxy / methyl ester vs ethyl/hydroxy isomers!
    "CO2": ["C(=O)[OX2]"],  # carboxyl / ester / lactone vs diketone/hydroxy-ketone!
    "HCOOH": ["C(=O)[OX2H]", "[CX3H1](=O)[OX2]"],  # carboxylic acid / formate!
    "C2H2O": ["[CH3]C(=O)[OX2,NX3,SX2]"],  # O/N/S-acetyl!
    "C2H4O2": ["[CH3]C(=O)[OX2]"],  # acetate ester!
    "HNCO": ["[NX3]C(=O)[OX2,NX3]"],  # urea / carbamate!
    "SO3": ["[SX4](=O)(=O)[OX2]"],  # sulfate / sulfonate ester!
    "SO2": ["[SX4](=O)(=O)"],  # sulfone / sulfonamide vs sulfoxide/thioether!
    "HPO3": ["[PX4](=O)([OX2])[OX2]"],
    "H3PO4": ["[PX4](=O)([OX2])([OX2])[OX2]"],
    "C6H10O5": ["[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1[CX4][OX2]"],
    "C6H10O4": ["[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1[CH3]"],
    "C5H8O4": [
        "[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1",
        "[OX2;r5]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]1[CX4][OX2]",
    ],
    "C6H8O6": ["[OX2;r6]1[CX4][CX4]([OX2])[CX4]([OX2])[CX4]([OX2])[CX4]1C(=O)[OX2]"],
    "C8H13NO5": ["[OX2;r6]1[CX4][CX4]([NX3]C(=O)[CH3])[CX4]([OX2])[CX4]([OX2])[CX4]1"],
}


_W: dict[str, Any] = {}


def _worker_init() -> None:
    pkg = types.ModuleType("magma")
    pkg.__path__ = [MAGMA_PKG_DIR]
    sys.modules["magma"] = pkg
    frag_py = importlib.import_module("magma.fragmentation_py")
    mpars = importlib.import_module("magma.pars")

    atlas = json.loads(NL_ATLAS_PATH.read_text(encoding="utf8"))
    atlas_by_f = {row["formula"]: float(row["exact_mass"]) for row in atlas}
    compiled_strict = {
        f: [Chem.MolFromSmarts(s) for s in sm_list]
        for f, sm_list in NL_STRICT_SMARTS.items()
        if f in atlas_by_f
    }
    _W.update(
        frag_py=frag_py,
        mpars=mpars,
        atlas_by_f=atlas_by_f,
        compiled_strict=compiled_strict,
    )


def _score_magma_for_mode(
    molblock: str,
    specs: list[tuple[np.ndarray, np.ndarray]],
    ion_mode: int,
    max_broken_bonds: int,
    max_water_losses: int,
    frag_ppm: float = 15.0,
    frag_da: float = 0.005,
) -> tuple[float, float, float, float, int]:
    """Run MAGMa once per (candidate, ion_mode) and score all spectra of that polarity.

    Returns: (neg_penalty, sqrt_cov, int_cov, elapsed_ms, n_frags)
    """
    frag_py = _W["frag_py"]
    mpars = _W["mpars"]
    t0 = time.perf_counter()
    try:
        eng = frag_py.FragmentEngine(
            mol=molblock,
            max_broken_bonds=max_broken_bonds,
            max_water_losses=max_water_losses,
            ionisation_mode=ion_mode,
            skip_fragmentation=False,
            molcharge=0,
        )
        if not eng.accepted():
            return float("nan"), float("nan"), float("nan"), (time.perf_counter() - t0) * 1000.0, 0
        eng.generate_fragments()
    except Exception:
        return float("nan"), float("nan"), float("nan"), (time.perf_counter() - t0) * 1000.0, 0

    n_frags = len(eng.fragment_info) - 1
    masses_np = eng.fragment_masses_np  # shape (N_rows, W); row 0 is dummy [0,...]
    scores_arr = np.array([info[1] for info in eng.fragment_info], dtype=np.float64)
    # Mask out dummy row 0 so it never matches
    valid_masses = masses_np[1:]
    valid_scores = scores_arr[1:]
    if len(valid_scores) == 0:
        return float("nan"), float("nan"), float("nan"), (time.perf_counter() - t0) * 1000.0, 0

    precision = 1.0 + frag_ppm * 1e-6
    elmass = mpars.elmass
    miss_pen = float(mpars.missingfragmentpenalty)  # 10.0

    pen_list = []
    scov_list = []
    icov_list = []
    for qmz, qit in specs:
        if len(qmz) == 0:
            continue
        # Normalize intensities to max=1, filter tiny noise < 0.005
        it = np.asarray(qit, dtype=np.float64)
        mz = np.asarray(qmz, dtype=np.float64)
        mx = float(it.max()) if len(it) > 0 else 0.0
        if mx <= 0:
            continue
        it = it / mx
        keep = it >= 0.005
        if not np.any(keep):
            keep = np.ones_like(it, dtype=bool)
        mz = mz[keep]
        it = it[keep]
        # Keep top 50 peaks by intensity (standard MS2 noise cap, prevents slow huge peak lists)
        if len(mz) > 50:
            top_idx = np.argsort(-it)[:50]
            mz = mz[top_idx]
            it = it[top_idx]

        w_sqrt = np.sqrt(it)
        tot_w = float(w_sqrt.sum())
        tot_i = float(it.sum())
        if tot_w <= 0:
            continue

        total_pen = 0.0
        matched_w = 0.0
        matched_i = 0.0
        for p_mz, p_w, p_i in zip(mz, w_sqrt, it):
            m_neut = float(p_mz) + ion_mode * elmass
            hi = max(m_neut * precision, m_neut + frag_da)
            lo = min(m_neut / precision, m_neut - frag_da)
            # Fast vectorized check against (N_frags, W)
            hit_rows = np.any((valid_masses > lo) & (valid_masses < hi), axis=1)
            if np.any(hit_rows):
                best_sc = float(valid_scores[hit_rows].min())
                total_pen += min(best_sc, miss_pen) * float(p_w)
                matched_w += float(p_w)
                matched_i += float(p_i)
            else:
                total_pen += miss_pen * float(p_w)
        pen_list.append(-(total_pen / tot_w))
        scov_list.append(matched_w / tot_w)
        icov_list.append(matched_i / tot_i)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if not pen_list:
        return float("nan"), float("nan"), float("nan"), dt_ms, n_frags
    return (
        float(np.mean(pen_list)),
        float(np.mean(scov_list)),
        float(np.mean(icov_list)),
        dt_ms,
        n_frags,
    )


def _score_nl_for_mol(
    mol: Chem.Mol,
    spec_nls: list[list[tuple[str, float]]],
) -> float:
    """Compute Neutral-Loss <-> SMARTS consistency score across molecule's spectra."""
    if not spec_nls:
        return 0.0
    compiled = _W["compiled_strict"]
    # Evaluate SMARTS support once per candidate molecule
    has_fg: dict[str, bool] = {}
    for formula, patts in compiled.items():
        has_fg[formula] = any(mol.HasSubstructMatch(p) for p in patts if p is not None)

    scores = []
    for nl_hits in spec_nls:
        if not nl_hits:
            scores.append(0.0)
            continue
        s = 0.0
        w_tot = 0.0
        for formula, weight in nl_hits:
            if formula not in has_fg:
                continue
            w_tot += weight
            s += weight if has_fg[formula] else -weight
        scores.append(s / w_tot if w_tot > 0 else 0.0)
    return float(np.mean(scores))


def _worker_score_mol_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Score all 25 candidates of one Fold-1 molecule."""
    pos_specs = job["pos_specs"]  # list of (qmz, qit)
    neg_specs = job["neg_specs"]
    spec_nls = job["spec_nls"]  # pre-extracted observed neutral losses per spectrum
    cands = job["cands"]  # list of (row_idx, smiles)

    rows_out = []
    for row_idx, smi in cands:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            rows_out.append(
                dict(
                    row_idx=row_idx,
                    d2_pen=np.nan,
                    d2_scov=np.nan,
                    d2_icov=np.nan,
                    d2_ms=0.0,
                    d2_frags=0,
                    d3_pen=np.nan,
                    d3_scov=np.nan,
                    d3_icov=np.nan,
                    d3_ms=0.0,
                    d3_frags=0,
                    nl_score=0.0,
                    natoms=0,
                )
            )
            continue
        natoms = int(mol.GetNumAtoms())
        molblock = Chem.MolToMolBlock(mol)
        nl_sc = _score_nl_for_mol(mol, spec_nls)

        # Safety cap only for pathological huge macrocycles on depth=3
        res_by_d = {}
        for d in (2, 3):
            if d == 3 and natoms > 55:
                # Fallback to depth=2 for >55 heavy atoms to bound worst-case time
                res_by_d[d] = res_by_d[2]
                continue
            pens, scovs, icovs = [], [], []
            tot_ms = 0.0
            tot_frags = 0
            if pos_specs:
                p, sc, ic, ms, nf = _score_magma_for_mode(molblock, pos_specs, +1, d, 1)
                tot_ms += ms
                tot_frags = max(tot_frags, nf)
                if np.isfinite(p):
                    pens.append(p)
                    scovs.append(sc)
                    icovs.append(ic)
            if neg_specs:
                p, sc, ic, ms, nf = _score_magma_for_mode(molblock, neg_specs, -1, d, 1)
                tot_ms += ms
                tot_frags = max(tot_frags, nf)
                if np.isfinite(p):
                    pens.append(p)
                    scovs.append(sc)
                    icovs.append(ic)
            res_by_d[d] = (
                float(np.mean(pens)) if pens else np.nan,
                float(np.mean(scovs)) if scovs else np.nan,
                float(np.mean(icovs)) if icovs else np.nan,
                tot_ms,
                tot_frags,
            )

        rows_out.append(
            dict(
                row_idx=row_idx,
                d2_pen=res_by_d[2][0],
                d2_scov=res_by_d[2][1],
                d2_icov=res_by_d[2][2],
                d2_ms=res_by_d[2][3],
                d2_frags=res_by_d[2][4],
                d3_pen=res_by_d[3][0],
                d3_scov=res_by_d[3][1],
                d3_icov=res_by_d[3][2],
                d3_ms=res_by_d[3][3],
                d3_frags=res_by_d[3][4],
                nl_score=nl_sc,
                natoms=natoms,
            )
        )
    return rows_out


def z_within_mol(df: pd.DataFrame, col: str) -> np.ndarray:
    vals = df[col].to_numpy(dtype=np.float64)
    out = np.zeros(len(df), dtype=np.float64)
    for _, idx in df.groupby("molecule_id", sort=False).groups.items():
        arr = vals[idx]
        m = np.isfinite(arr)
        if int(m.sum()) >= 2:
            s = float(np.std(arr[m]))
            if s > 1e-8:
                out[idx[m]] = np.clip((arr[m] - float(np.mean(arr[m]))) / s, -3.0, 3.0)
    return out


def eval_mrr_map(df: pd.DataFrame, score: np.ndarray) -> dict[str, float]:
    rr: dict[str, float] = {}
    labels = df["label"].to_numpy(dtype=np.int8)
    for mid, idx in df.groupby("molecule_id", sort=False).groups.items():
        sc = np.nan_to_num(score[idx], nan=-1e9)
        lb = labels[idx]
        order = np.argsort(-sc, kind="mergesort")
        pos = np.where(lb[order] == 1)[0]
        if len(pos) > 0 and pos[0] < 25:
            rr[str(mid)] = 1.0 / float(pos[0] + 1)
        else:
            rr[str(mid)] = 0.0
    return rr


def paired_boot(base_rr: dict[str, float], new_rr: dict[str, float], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    keys = sorted(base_rr.keys())
    b = np.array([base_rr[k] for k in keys], dtype=np.float64)
    n = np.array([new_rr[k] for k in keys], dtype=np.float64)
    d = n - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = d[idx].mean(axis=1)
    return dict(
        base_mrr=float(b.mean()),
        new_mrr=float(n.mean()),
        delta=float(d.mean()),
        ci_lo=float(np.percentile(boots, 2.5)),
        ci_hi=float(np.percentile(boots, 97.5)),
        p_pos=float(np.mean(boots > 0)),
        base_r1=float(np.mean(b == 1.0)),
        new_r1=float(np.mean(n == 1.0)),
        n_win=int(np.sum(d > 1e-12)),
        n_loss=int(np.sum(d < -1e-12)),
    )


def main() -> None:
    t_start = time.perf_counter()
    print("=== Loading STRICT Fold-1 P_HARD_f1 (N=100, ZERO Fold-0/NP250/P_CB!) ===", flush=True)
    df, specs_by_mid = load_panel_with_base_families("P_HARD", fold=1)
    # Merge cached FIORA-OS and MIST scores on P_HARD (ice & gl & rawpeak_flare_v2_120 already loaded!)
    fiora_df = pd.read_parquet(BENCH_DIR / "phard_fiora_preds.parquet")[["molecule_id", "smiles", "fiora"]].drop_duplicates(["molecule_id", "smiles"])
    mist_df = pd.read_parquet(BENCH_DIR / "phard_mist_preds.parquet")[["molecule_id", "smiles", "mist"]].drop_duplicates(["molecule_id", "smiles"])
    df = (
        df.merge(fiora_df, on=["molecule_id", "smiles"], how="left")
        .merge(mist_df, on=["molecule_id", "smiles"], how="left")
    )
    print(f"Loaded P_HARD_f1: {len(df)} rows, {df['molecule_id'].nunique()} mols, strata={df.groupby('molecule_id')['polarity_stratum'].first().value_counts().to_dict()}", flush=True)

    # Load neutral-loss atlas and pre-extract observed neutral losses per molecule spectrum
    atlas = json.loads(NL_ATLAS_PATH.read_text(encoding="utf8"))
    atlas_strict = [(r["formula"], float(r["exact_mass"])) for r in atlas if r["formula"] in NL_STRICT_SMARTS]

    # Need precursor_mz per spectrum to compute neutral losses accurately!
    sp_hard = pd.read_parquet(ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500_spec_idx.parquet")
    sp_hard = sp_hard[sp_hard["molecule_id"].astype(str).isin(set(df["molecule_id"].astype(str)))]
    prec_by_mid_ad: dict[tuple[str, str], float] = {}
    for r in sp_hard.itertuples(index=False):
        prec_by_mid_ad[(str(r.molecule_id), str(r.adduct))] = float(r.precursor_mz)

    jobs = []
    n_mols_with_nl = 0
    nl_freq: dict[str, int] = {}
    for mid, grp in df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        slist = specs_by_mid.get(mid_s, [])
        pos_specs = []
        neg_specs = []
        spec_nls = []
        mol_has_nl = False
        for ad, ev, steps, qmz, qit in slist:
            if ad == "[M+H]+":
                pos_specs.append((qmz, qit))
            elif ad == "[M-H]-":
                neg_specs.append((qmz, qit))
            pmz = prec_by_mid_ad.get((mid_s, ad))
            hits = []
            if pmz is not None and len(qmz) > 0:
                it = np.asarray(qit, dtype=np.float64)
                mx = float(it.max()) if len(it) > 0 else 0.0
                if mx > 0:
                    it_n = it / mx
                    losses = pmz - np.asarray(qmz, dtype=np.float64)
                    for f_name, f_mass in atlas_strict:
                        tol = max(0.005, pmz * 15e-6)
                        m = (it_n >= 0.02) & (np.abs(losses - f_mass) <= tol)
                        if np.any(m):
                            w = float(np.sqrt(it_n[m].max()))
                            hits.append((f_name, w))
                            nl_freq[f_name] = nl_freq.get(f_name, 0) + 1
                            mol_has_nl = True
            spec_nls.append(hits)
        if mol_has_nl:
            n_mols_with_nl += 1
        jobs.append(
            dict(
                molecule_id=mid_s,
                pos_specs=pos_specs,
                neg_specs=neg_specs,
                spec_nls=spec_nls,
                cands=[(int(idx), str(smi)) for idx, smi in zip(grp.index, grp["smiles"])],
            )
        )

    print(f"Neutral-loss atlas hits: {n_mols_with_nl}/100 mols have >=1 strict isomer-discriminating NL; top={sorted(nl_freq.items(), key=lambda x: -x[1])[:10]}", flush=True)

    t_run = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=8, mp_context=mp.get_context("spawn"), initializer=_worker_init) as ex:
        for batch in ex.map(_worker_score_mol_job, jobs):
            results.extend(batch)
    wall_s = time.perf_counter() - t_run
    res_df = pd.DataFrame(results).set_index("row_idx").sort_index()
    for c in res_df.columns:
        df[c] = res_df[c].to_numpy()

    print(f"\n=== Timing (8 CPU workers, {len(df)} cands across 100 mols, wall={wall_s:.2f}s) ===", flush=True)
    for d in (2, 3):
        ms = df[f"d{d}_ms"].to_numpy()
        nf = df[f"d{d}_frags"].to_numpy()
        cov_ok = float(np.isfinite(df[f"d{d}_pen"]).mean())
        print(
            f"  MAGMa depth={d} (w=1): valid={cov_ok:.4f} | mean={ms.mean():.2f} ms/cand | "
            f"median={np.median(ms):.2f} | p95={np.percentile(ms,95):.2f} | max={ms.max():.1f} | "
            f"avg_frags={nf.mean():.1f}",
            flush=True,
        )

    # Standalone MRR@25 & R@1
    print("\n=== Standalone P_HARD_f1 (N=100) MRR@25 & R@1 ===", flush=True)
    strata_by_mol = df.groupby("molecule_id")["polarity_stratum"].first().to_dict()
    feats = [
        ("fr_score", "FPNet"),
        ("rawpeak_flare", "FLARE-v1"),
        ("rawpeak_flare_v2", "FLARE-v2"),
        ("dreams_v3_cos", "DreaMS-v3"),
        ("fiora", "FIORA-OS"),
        ("ice", "ICEBERG"),
        ("gl", "GL"),
        ("mist", "MIST"),
        ("d2_pen", "MAGMa-d2-pen"),
        ("d2_scov", "MAGMa-d2-sqrtCov"),
        ("d2_icov", "MAGMa-d2-intCov"),
        ("d3_pen", "MAGMa-d3-pen"),
        ("d3_scov", "MAGMa-d3-sqrtCov"),
        ("nl_score", "NL-SMARTS"),
    ]
    standalone_summary = {}
    for col, label in feats:
        rr = eval_mrr_map(df, df[col].to_numpy(dtype=np.float64))
        all_mrr = float(np.mean(list(rr.values())))
        all_r1 = float(np.mean([v == 1.0 for v in rr.values()]))
        by_s = {}
        for st in ["pos_only", "neg_only", "dual"]:
            vals = [v for k, v in rr.items() if strata_by_mol.get(k) == st]
            by_s[st] = float(np.mean(vals)) if vals else float("nan")
        standalone_summary[label] = dict(mrr=all_mrr, r1=all_r1, **by_s)
        print(
            f"  {label:18s}: MRR={all_mrr:.4f} R@1={all_r1:.3f} | "
            f"pos={by_s['pos_only']:.4f} neg={by_s['neg_only']:.4f} dual={by_s['dual']:.4f}",
            flush=True,
        )

    # Within-molecule z-score Pearson correlation matrix
    print("\n=== Orthogonality (Within-Mol Z-Score Pearson r with Existing Families) ===", flush=True)
    z_map = {col: z_within_mol(df, col) for col, _ in feats}
    corr_summary = {}
    for new_col, new_lbl in [("d2_pen", "MAGMa-d2-pen"), ("d3_pen", "MAGMa-d3-pen"), ("nl_score", "NL-SMARTS")]:
        row_c = {}
        parts = []
        for ex_col, ex_lbl in [("fr_score", "FPNet"), ("rawpeak_flare", "FL1"), ("rawpeak_flare_v2", "FL2"), ("dreams_v3_cos", "DrMS"), ("fiora", "FIORA"), ("ice", "ICE"), ("gl", "GL"), ("mist", "MIST")]:
            r = float(np.corrcoef(z_map[new_col], z_map[ex_col])[0, 1])
            row_c[ex_lbl] = round(r, 4)
            parts.append(f"{ex_lbl}={r:+.3f}")
        corr_summary[new_lbl] = row_c
        print(f"  {new_lbl:14s}: " + "  ".join(parts), flush=True)

    # Ensemble Orthogonality Tests (Paired Molecule Bootstrap, 5000 resamples)
    bases = {
        "FIORA-OS_only": z_map["fiora"],
        "Base_5fam (FP+FL1+FL2+DrMS+FIORA)": (
            z_map["fr_score"]
            + z_map["rawpeak_flare"]
            + z_map["rawpeak_flare_v2"]
            + z_map["dreams_v3_cos"]
            + z_map["fiora"]
        ) / 5.0,
        "Full_7fam (+ICE+GL)": (
            z_map["fr_score"]
            + z_map["rawpeak_flare"]
            + z_map["rawpeak_flare_v2"]
            + z_map["dreams_v3_cos"]
            + z_map["fiora"]
            + z_map["ice"]
            + z_map["gl"]
        ) / 7.0,
    }
    print("\n=== Paired Molecule Bootstrap (5000 resamples) on P_HARD_f1 (N=100) ===", flush=True)
    ens_summary: dict[str, Any] = {}
    for bname, bscore in bases.items():
        base_rr = eval_mrr_map(df, bscore)
        print(f"\n  [BASE: {bname}] MRR={np.mean(list(base_rr.values())):.4f} R@1={np.mean([v==1.0 for v in base_rr.values()]):.3f}", flush=True)
        ens_summary[bname] = {}
        for add_col, add_lbl in [
            ("d2_pen", "MAGMa-d2-pen"),
            ("d3_pen", "MAGMa-d3-pen"),
            ("d2_scov", "MAGMa-d2-sqrtCov"),
            ("nl_score", "NL-SMARTS"),
        ]:
            best_res = None
            best_w = None
            for w in (0.05, 0.10, 0.15, 0.25, 0.40):
                new_rr = eval_mrr_map(df, bscore + w * z_map[add_col])
                res = paired_boot(base_rr, new_rr)
                if best_res is None or res["delta"] > best_res["delta"]:
                    best_res = res
                    best_w = w
            assert best_res is not None
            # Also report by stratum for best_w
            new_rr = eval_mrr_map(df, bscore + float(best_w) * z_map[add_col])
            st_d = {}
            for st in ["pos_only", "neg_only", "dual"]:
                ks = [k for k in base_rr if strata_by_mol.get(k) == st]
                st_d[st] = float(np.mean([new_rr[k] - base_rr[k] for k in ks])) if ks else 0.0
            ens_summary[bname][add_lbl] = dict(best_w=best_w, **best_res, by_stratum=st_d)
            print(
                f"    +{add_lbl:16s} (best w={best_w:.2f}): {best_res['base_mrr']:.4f} -> {best_res['new_mrr']:.4f} "
                f"({best_res['delta']:+.4f}, CI [{best_res['ci_lo']:+.4f}, {best_res['ci_hi']:+.4f}], "
                f"p={best_res['p_pos']:.3f}, W/L={best_res['n_win']}/{best_res['n_loss']}, R@1 {best_res['base_r1']:.2f}->{best_res['new_r1']:.2f}) | "
                f"pos={st_d['pos_only']:+.4f} neg={st_d['neg_only']:+.4f} dual={st_d['dual']:+.4f}",
                flush=True,
            )

    OUT_PATH.write_text(
        json.dumps(
            dict(
                wall_s=round(wall_s, 2),
                total_s=round(time.perf_counter() - t_start, 2),
                n_mols=int(df["molecule_id"].nunique()),
                n_rows=len(df),
                n_mols_with_nl=n_mols_with_nl,
                nl_freq=nl_freq,
                timing={
                    f"d{d}": dict(
                        mean_ms=round(float(df[f"d{d}_ms"].mean()), 2),
                        median_ms=round(float(np.median(df[f"d{d}_ms"])), 2),
                        p95_ms=round(float(np.percentile(df[f"d{d}_ms"], 95)), 2),
                        max_ms=round(float(df[f"d{d}_ms"].max()), 2),
                        avg_frags=round(float(df[f"d{d}_frags"].mean()), 1),
                    )
                    for d in (2, 3)
                },
                standalone=standalone_summary,
                correlations=corr_summary,
                ensemble=ens_summary,
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    print(f"\nSaved full benchmark JSON -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
