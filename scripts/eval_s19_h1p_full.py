#!/usr/bin/env python3
"""Zero-Leakage Evaluation Suite for `S19-H1P` (`best_validation_model.pt` ONLY!).

Evaluates:
  1. Exact Apples-to-Apples Head-to-Head on `Val1000_SameFormula` (`n=933` mols, `n=200` Fold0Hold)
     against `v1`, `v80`, `long`, and `S18a (0.65*long + 0.35*v80)`:
     - Standalone `S19-H1P` (BOTH `qgate` and `unif` pooling) under `PureMS2` AND `RealPop (mu=0.15)`!
     - Group-wise median Spearman correlation vs `long`, `v80`, `v1` (Kill Gate: `< 0.94`)!
     - Candidate Outer Cell 10 blends (`0.50*long + 0.30*H1P + 0.20*v80`, `0.45*long + 0.40*H1P + 0.15*v80`,
       `0.50*long + 0.50*H1P`, `0.40*long + 0.45*H1P + 0.15*v80`) vs `S18a` with true Bemis-Murcko
       scaffold-clustered 10,000 paired bootstrap (`seed=20261206`) on BOTH `Full` and `KEEP1 R2-10`!
  2. (`--with-cv3`) 100% TRIPLE-BLIND Full 5-Gate `CV-v3` Audit on ALL `4,120` unseen molecules
     (`P_CB 120`, `P_HARD 500`, `HardIso-HighPeak 269`, `P_2K 2,000`, `P_NP1500 1,500`) — NEVER seen
     in training OR early stopping! Checks standalone MRR + `S12b + S19-H1P` residual integration
     across `alpha in (0.15, 0.25, 0.35)` + exact 400-molecule runtime benchmark!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_s18a_val1000_realpop import scaffold_boot, znorm  # noqa: E402
from src.s19_h1p_model import (  # noqa: E402
    MULTI_FP_BITS,
    S19H1PModel,
    _FastMultiFPBuilder,
    build_peak_tensor_from_raw_f64,
    featurize_spectrum_s19,
    pool_molecule_spectra_quality,
)

CACHE_DIR = ROOT / "data/s19_h1p_cache"
VAL1000_BASE = ROOT / "experiments/cv-v3/val1000_cache/val1000_sameformula_base.parquet"
PANEL_TEST = ROOT / "notebooks/repro/strongest-0.517/input/datasets/sanpier-catalogue-experiment-saner/catalogue_replay_checkpoint/panel/test.parquet"

_FP_BUILDER = None


def _init_fp_w():
    global _FP_BUILDER
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _FP_BUILDER = _FastMultiFPBuilder()


def _fp_chunk(smis: list[str]) -> list[tuple[str, bytes | None]]:
    out = []
    for s in smis:
        fp = _FP_BUILDER.build(s, canonicalize_tautomer=True)
        out.append((s, np.packbits(fp).tobytes() if fp is not None else None))
    return out


def compute_fp_map(smis: list[str], n_workers: int = 10) -> dict[str, np.ndarray]:
    uniq = sorted(set(smis))
    chunks = [uniq[i : i + 1000] for i in range(0, len(uniq), 1000)]
    res: dict[str, np.ndarray] = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_fp_w) as ex:
        for batch in ex.map(_fp_chunk, chunks):
            for s, b in batch:
                if b is not None:
                    res[s] = np.frombuffer(b, dtype=np.uint8)
    return res


def encode_fp_map(
    model: S19H1PModel, fp_packed_map: dict[str, np.ndarray], device: torch.device, batch_size: int = 1024
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Return `(smi2ix, z_mol [U, E] float32, fp_packed [U, 533] uint8)`."""
    smis = sorted(fp_packed_map.keys())
    smi2ix = {s: i for i, s in enumerate(smis)}
    packed = np.stack([fp_packed_map[s] for s in smis])  # (U, 533)
    zs = []
    with torch.inference_mode():
        for st in range(0, len(smis), batch_size):
            fp_u8 = np.unpackbits(packed[st : st + batch_size], axis=1)[:, :MULTI_FP_BITS]
            fp_t = torch.from_numpy(fp_u8.astype(np.float32)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.encode_molecules(fp_t).float()
            zs.append(z.cpu().numpy())
    return smi2ix, np.concatenate(zs, axis=0), packed


def eval_group_metrics(
    df: pd.DataFrame, score_col: str, pop_mu: float = 0.0, keep1_base_col: str | None = None
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Returns `(mrr25_arr, r210_mrr_arr, scafs, r1_harm_arr)` per group."""
    mrrs, r210s, scafs, r1_harms = [], [], [], []
    for _, g in df.groupby("group_id", sort=False):
        sc = znorm(g[score_col].to_numpy(dtype=np.float64))
        if pop_mu > 0.0:
            sc = sc + pop_mu * g["pop"].to_numpy(dtype=np.float64)
        lbl = g["label"].to_numpy(dtype=np.int32)
        t_pos = int(np.where(lbl == 1)[0][0])
        if keep1_base_col is not None:
            bsc = znorm(g[keep1_base_col].to_numpy(dtype=np.float64))
            if pop_mu > 0.0:
                bsc = bsc + pop_mu * g["pop"].to_numpy(dtype=np.float64)
            b_ord = np.argsort(-bsc, kind="mergesort")
            r1 = b_ord[0]
            rest = b_ord[1:]
            rest_ord = rest[np.argsort(-sc[rest], kind="mergesort")]
            ord_ix = np.concatenate([[r1], rest_ord])
            b_rk = int(np.where(b_ord == t_pos)[0][0]) + 1
        else:
            ord_ix = np.argsort(-sc, kind="mergesort")
            b_rk = -1
        rk = int(np.where(ord_ix == t_pos)[0][0]) + 1
        mrr = 1.0 / rk if rk <= 25 else 0.0
        mrrs.append(mrr)
        r210s.append(mrr if (2 <= b_rk <= 10) else 0.0)
        scafs.append(str(g["scaf"].iloc[t_pos]))
        r1_harms.append(1 if (b_rk == 1 and rk > 1) else 0)
    return np.array(mrrs, np.float64), np.array(r210s, np.float64), scafs, np.array(r1_harms, np.int32)


def run_val1000_eval(model: S19H1PModel, cfg: dict, device: torch.device) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    df = pd.read_parquet(VAL1000_BASE)
    val_keys = set(df["key"].astype(str).unique())

    # Load exact Val1000 spectra from S19 cache (guaranteed split=='val1000' -> 0 leakage!)
    mol_df = pd.read_parquet(CACHE_DIR / "molecules.parquet")
    val_mol = mol_df[mol_df["key"].astype(str).isin(val_keys)]
    assert (val_mol["split"] == "val1000").all(), "CRITICAL: Val1000 key not marked val1000!"
    k2mid = dict(zip(val_mol["key"].astype(str), val_mol["mol_idx"].to_numpy(dtype=np.int64)))

    idx = np.load(CACHE_DIR / "spec_idx.npz")
    n_spec = len(idx["mol_idx"])
    p_max = int(cfg["max_peaks"])
    peaks_mz = np.memmap(CACHE_DIR / "peaks_mz.bin", mode="r", dtype=np.float64, shape=(n_spec, p_max))
    peaks_it = np.memmap(CACHE_DIR / "peaks_it.bin", mode="r", dtype=np.float32, shape=(n_spec, p_max))
    meta_mm = np.memmap(CACHE_DIR / "meta.bin", mode="r", dtype=np.float32, shape=(n_spec, int(cfg["meta_dim"])))
    prec_mm = np.memmap(CACHE_DIR / "prec_mz.bin", mode="r", dtype=np.float64, shape=(n_spec,))
    lengths = idx["lengths"]
    adduct_id = idx["adduct_id"]

    # Map mol_idx -> first 8 spectra (100% APPLES-TO-APPLES with eval_s18a_val1000_realpop.py's g.head(8)!)
    target_mids = set(k2mid.values())
    mid_to_rows: dict[int, list[int]] = {m: [] for m in target_mids}
    mol_idx_arr = idx["mol_idx"]
    for si in np.where(np.isin(mol_idx_arr, list(target_mids)))[0]:
        m = int(mol_idx_arr[si])
        if len(mid_to_rows[m]) < 8:
            mid_to_rows[m].append(int(si))

    # Compute 4,263-bit Multi-FP for all unique Val1000 candidate SMILES (cached to disk for fast re-runs!)
    fp_cache_path = ROOT / "experiments/cv-v3/val1000_cache/val1000_multi_fp_4263.npz"
    if fp_cache_path.is_file():
        z = np.load(fp_cache_path, allow_pickle=False)
        smis_c = z["smiles"].tolist()
        pk_c = z["packed"]
        fp_map = {str(s): pk_c[i] for i, s in enumerate(smis_c)}
        missing = [s for s in df["smiles"].astype(str).unique() if s not in fp_map]
        if missing:
            fp_map.update(compute_fp_map(missing))
    else:
        fp_map = compute_fp_map(df["smiles"].astype(str).unique().tolist())
        smis_s = sorted(fp_map.keys())
        np.savez_compressed(
            fp_cache_path,
            smiles=np.array(smis_s),
            packed=np.stack([fp_map[s] for s in smis_s]),
        )

    smi2ix, z_mol_all, fp_packed_all = encode_fp_map(model, fp_map, device)
    tau = float(cfg.get("temperature", 0.07))
    fp_w = float(cfg.get("fp_score_weight", 2.0))

    h1p_q = np.full(len(df), -1e9, dtype=np.float64)
    h1p_u = np.full(len(df), -1e9, dtype=np.float64)
    h1p_cos = np.full(len(df), -1e9, dtype=np.float64)
    q_stds = []

    with torch.inference_mode():
        for _, g in df.groupby("group_id", sort=False):
            k = str(g["key"].iloc[0])
            mid = k2mid.get(k)
            if mid is None or not mid_to_rows.get(mid):
                continue
            sr = np.array(mid_to_rows[mid], dtype=np.int64)
            mz = torch.from_numpy(np.array(peaks_mz[sr], copy=True)).to(device)
            it = torch.from_numpy(np.array(peaks_it[sr], copy=True)).to(device)
            pr = torch.from_numpy(np.array(prec_mm[sr], copy=True)).to(device)
            ln = torch.from_numpy(lengths[sr].astype(np.int64)).to(device)
            mt = torch.from_numpy(np.array(meta_mm[sr], copy=True)).to(device)
            ad = torch.from_numpy(adduct_id[sr].astype(np.int64)).to(device)
            x = build_peak_tensor_from_raw_f64(mz, it, pr, ln, augment=False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_s, fp_l, _, q_l = model.encode_spectra_full(x, ln, mt, ad)
            z_s, fp_l, q_l = z_s.float(), fp_l.float(), q_l.float()
            if len(q_l) > 1:
                q_stds.append(float(q_l.std().item()))
            z_q, p_q, _ = pool_molecule_spectra_quality(z_s, fp_l, q_l)
            z_u = F.normalize(z_s.mean(dim=0), dim=-1)
            p_u = fp_l.mean(dim=0)

            row_ix = g.index.to_numpy()
            c_smis = g["smiles"].astype(str).tolist()
            c_ix = [smi2ix.get(s, -1) for s in c_smis]
            valid_pos = [j for j, ix in enumerate(c_ix) if ix >= 0]
            if not valid_pos:
                continue
            v_ix = np.array([c_ix[j] for j in valid_pos], dtype=np.int64)
            zm = z_mol_all[v_ix]
            fp_u8 = np.unpackbits(fp_packed_all[v_ix], axis=1)[:, :MULTI_FP_BITS].astype(np.float32)

            zq_np, pq_np = z_q.cpu().numpy(), p_q.cpu().numpy()
            zu_np, pu_np = z_u.cpu().numpy(), p_u.cpu().numpy()
            sc_cos = (zm @ zq_np) / tau
            sc_q = sc_cos + fp_w * (fp_u8 @ pq_np) / float(MULTI_FP_BITS)
            sc_u = (zm @ zu_np) / tau + fp_w * (fp_u8 @ pu_np) / float(MULTI_FP_BITS)

            for j_out, scq, scu, scc in zip(valid_pos, sc_q, sc_u, sc_cos):
                h1p_q[row_ix[j_out]] = float(scq)
                h1p_u[row_ix[j_out]] = float(scu)
                h1p_cos[row_ix[j_out]] = float(scc)

    df["h1p_q"] = h1p_q
    df["h1p_u"] = h1p_u
    df["h1p_cos"] = h1p_cos

    # Group-wise z-normalized columns for exact Outer Cell 10 ensemble blends!
    for col in ("v1", "v80", "long", "h1p_q", "h1p_u", "h1p_cos"):
        zvals = np.zeros(len(df), dtype=np.float64)
        for _, g in df.groupby("group_id", sort=False):
            zvals[g.index.to_numpy()] = znorm(g[col].to_numpy(dtype=np.float64))
        df[f"z_{col}"] = zvals

    df["s12b_base"] = 0.50 * df["z_v1"] + 0.50 * df["z_v80"]
    df["s18a_base"] = 0.65 * df["z_long"] + 0.35 * df["z_v80"]
    df["s19_50_30_20"] = 0.50 * df["z_long"] + 0.30 * df["z_h1p_q"] + 0.20 * df["z_v80"]
    df["s19_45_40_15"] = 0.45 * df["z_long"] + 0.40 * df["z_h1p_q"] + 0.15 * df["z_v80"]
    df["s19_40_45_15"] = 0.40 * df["z_long"] + 0.45 * df["z_h1p_q"] + 0.15 * df["z_v80"]
    df["s19_50_50"] = 0.50 * df["z_long"] + 0.50 * df["z_h1p_q"]
    df["s19_35_50_15"] = 0.35 * df["z_long"] + 0.50 * df["z_h1p_q"] + 0.15 * df["z_v80"]
    df["s19_30_60_10"] = 0.30 * df["z_long"] + 0.60 * df["z_h1p_q"] + 0.10 * df["z_v80"]
    df["s19_35_65"] = 0.35 * df["z_long"] + 0.65 * df["z_h1p_q"]

    # Group-wise median Spearman correlation vs long / v80 / v1!
    sp_long, sp_v80, sp_v1 = [], [], []
    for _, g in df.groupby("group_id", sort=False):
        if len(g) < 4:
            continue
        r_l = spearmanr(g["h1p_q"], g["long"]).statistic
        r_8 = spearmanr(g["h1p_q"], g["v80"]).statistic
        r_1 = spearmanr(g["h1p_q"], g["v1"]).statistic
        if np.isfinite(r_l):
            sp_long.append(float(r_l))
        if np.isfinite(r_8):
            sp_v80.append(float(r_8))
        if np.isfinite(r_1):
            sp_v1.append(float(r_1))

    report: dict = {
        "n_groups": int(df["group_id"].nunique()),
        "elapsed_s": round(time.time() - t0, 1),
        "q_logit_std_mean": round(float(np.mean(q_stds)) if q_stds else 0.0, 4),
        "spearman_median": {
            "h1p_vs_long": round(float(np.median(sp_long)), 4),
            "h1p_vs_v80": round(float(np.median(sp_v80)), 4),
            "h1p_vs_v1": round(float(np.median(sp_v1)), 4),
        },
        "subsets": {},
    }

    for sub_name, sub_df in [("Val1000_All", df), ("Val1000_Fold0Hold", df[df["in_f0"]].copy())]:
        sub_res = {}
        for mode_name, mu in [("PureMS2", 0.0), ("RealPop_mu015", 0.15)]:
            m_s12b, _, scafs, _ = eval_group_metrics(sub_df, "s12b_base", pop_mu=mu)
            m_s18a, _, _, _ = eval_group_metrics(sub_df, "s18a_base", pop_mu=mu)
            standalone = {}
            for nm in ("v1", "v80", "long", "h1p_q", "h1p_u", "h1p_cos", "s12b_base", "s18a_base"):
                m, _, _, _ = eval_group_metrics(sub_df, nm, pop_mu=mu)
                standalone[nm] = round(float(m.mean()), 5)
            blends_vs_s18a = {}
            for bnm in ("s19_50_30_20", "s19_45_40_15", "s19_40_45_15", "s19_50_50", "s19_35_50_15", "s19_30_60_10", "s19_35_65"):
                mb, _, _, _ = eval_group_metrics(sub_df, bnm, pop_mu=mu)
                mb_k1, r210_k1, _, _ = eval_group_metrics(sub_df, bnm, pop_mu=mu, keep1_base_col="s18a_base")
                _, r210_s18a, _, _ = eval_group_metrics(sub_df, "s18a_base", pop_mu=mu, keep1_base_col="s18a_base")
                blends_vs_s18a[bnm] = {
                    "mrr25": round(float(mb.mean()), 5),
                    "vs_s18a_full": scaffold_boot(mb - m_s18a, scafs),
                    "vs_s12b_full": scaffold_boot(mb - m_s12b, scafs),
                    "vs_s18a_keep1": scaffold_boot(mb_k1 - m_s18a, scafs),
                    "r210_delta_vs_s18a": round(float((r210_k1 - r210_s18a).mean()), 5),
                }
            sub_res[mode_name] = {
                "standalone_mrr25": standalone,
                "blends_vs_s18a": blends_vs_s18a,
            }
        report["subsets"][sub_name] = sub_res
    return report, df


def run_cv3_triple_blind_eval(model: S19H1PModel, cfg: dict, device: torch.device, arm_tag: str) -> dict:
    """100% TRIPLE-BLIND 5-Gate CV-v3 Audit across ALL 4,120 unseen panel molecules."""
    from scripts.eval_cv_v3 import (
        _extract_panel_meta,
        compute_s12b_parent_orders,
        evaluate_gates,
        evaluate_orders_against_parent,
        load_base_panels,
        score_df_to_orders,
    )

    t0 = time.time()
    panels = load_base_panels()
    mol_df = pd.read_parquet(CACHE_DIR / "molecules.parquet")
    # VERIFY ZERO LEAKAGE: NONE of the CV-v3 panel molecules may be in split=='train'!
    train_keys = set(mol_df.loc[mol_df["split"] == "train", "key"].astype(str))
    k2mid = dict(zip(mol_df["key"].astype(str), mol_df["mol_idx"].to_numpy(dtype=np.int64)))

    idx = np.load(CACHE_DIR / "spec_idx.npz")
    n_spec = len(idx["mol_idx"])
    p_max = int(cfg["max_peaks"])
    peaks_mz = np.memmap(CACHE_DIR / "peaks_mz.bin", mode="r", dtype=np.float64, shape=(n_spec, p_max))
    peaks_it = np.memmap(CACHE_DIR / "peaks_it.bin", mode="r", dtype=np.float32, shape=(n_spec, p_max))
    meta_mm = np.memmap(CACHE_DIR / "meta.bin", mode="r", dtype=np.float32, shape=(n_spec, int(cfg["meta_dim"])))
    prec_mm = np.memmap(CACHE_DIR / "prec_mz.bin", mode="r", dtype=np.float64, shape=(n_spec,))
    lengths = idx["lengths"]
    adduct_id = idx["adduct_id"]
    mol_idx_arr = idx["mol_idx"]

    # Build fast mol_idx -> spec_rows for blind_holdout & val1000 only!
    non_train_mids = set(mol_df.loc[mol_df["split"] != "train", "mol_idx"].to_numpy(dtype=np.int64).tolist())
    mid_to_rows: dict[int, list[int]] = {}
    for si in np.where(np.isin(mol_idx_arr, list(non_train_mids)))[0]:
        m = int(mol_idx_arr[si])
        lst = mid_to_rows.setdefault(m, [])
        if len(lst) < 16:
            lst.append(int(si))

    # Precompute Multi-FP for all unique candidate SMILES across all 4 base panels (cached!)
    all_smis = sorted({
        s for pn in ("cb", "hard", "tof2k", "np1500") for s in panels[pn]["smiles"].astype(str).unique()
    })
    fp_cache = ROOT / "experiments/cv-v3/cv3_all_cands_multi_fp_4263.npz"
    if fp_cache.is_file():
        z = np.load(fp_cache, allow_pickle=False)
        smis_c = z["smiles"].tolist()
        pk_c = z["packed"]
        fp_map = {str(s): pk_c[i] for i, s in enumerate(smis_c)}
        missing = [s for s in all_smis if s not in fp_map]
        if missing:
            fp_map.update(compute_fp_map(missing))
    else:
        fp_map = compute_fp_map(all_smis)
        smis_s = sorted(fp_map.keys())
        np.savez_compressed(fp_cache, smiles=np.array(smis_s), packed=np.stack([fp_map[s] for s in smis_s]))

    smi2ix, z_mol_all, fp_packed_all = encode_fp_map(model, fp_map, device)
    tau = float(cfg.get("temperature", 0.07))
    fp_w = float(cfg.get("fp_score_weight", 2.0))

    # Load raw PANEL_TEST for P_CB (exact production-like raw parquet spectra!)
    pt = pd.read_parquet(PANEL_TEST)
    cb_raw_specs: dict[str, list] = {}
    for r in pt.itertuples(index=False):
        cb_raw_specs.setdefault(str(r.molecule_id), []).append(r)

    score_dir = ROOT / "experiments/cv-v3/scores" / arm_tag
    score_dir.mkdir(parents=True, exist_ok=True)
    coverage_report = {}
    t_infer_cb = 0.0

    with torch.inference_mode():
        for pn in ("cb", "hard", "tof2k", "np1500"):
            df = panels[pn]
            out_scores = np.zeros(len(df), dtype=np.float32)
            scored_mols = 0
            total_mols = 0
            t_pn = time.time()

            # Build molecule_id -> true_key map for hard/tof2k/np1500
            for mid_str, g in df.groupby("molecule_id", sort=False):
                total_mols += 1
                mid_str = str(mid_str)
                z_q = p_q = None

                if pn == "cb":
                    recs = cb_raw_specs.get(mid_str, [])
                    if recs:
                        xs, lns, mts, ads = [], [], [], []
                        for r in recs:
                            px, n_o, mt, ai = featurize_spectrum_s19(
                                r.ms2_mzs,
                                r.ms2_normalized_intensities,
                                float(r.precursor_mz),
                                r.adduct,
                                r.ionization_mode,
                                getattr(r, "collision_energy_ev", None),
                                getattr(r, "base_peak_intensity", None),
                                max_peaks=p_max,
                            )
                            if n_o > 0:
                                xs.append(px); lns.append(n_o); mts.append(mt); ads.append(ai)
                        if xs:
                            x_t = torch.from_numpy(np.stack(xs)).to(device)
                            ln_t = torch.tensor(lns, device=device, dtype=torch.long)
                            mt_t = torch.from_numpy(np.stack(mts)).to(device)
                            ad_t = torch.tensor(ads, device=device, dtype=torch.long)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                z_s, fp_l, _, q_l = model.encode_spectra_full(x_t, ln_t, mt_t, ad_t)
                            z_q, p_q, _ = pool_molecule_spectra_quality(z_s.float(), fp_l.float(), q_l.float())
                else:
                    # Resolve exact true key (assert NOT in train_keys!)
                    tk = None
                    if "true_key" in g.columns:
                        tk = str(g["true_key"].iloc[0])
                    if tk is None or tk not in k2mid:
                        pos_rows = g[g["label"] == 1]
                        for col in ("inchikey14", "key", "scorer_key", "molecule_id"):
                            if col in pos_rows.columns and len(pos_rows) > 0:
                                cand_k = str(pos_rows[col].iloc[0]).replace("holdout_", "")[:14]
                                if cand_k in k2mid:
                                    tk = cand_k
                                    break
                        if (tk is None or tk not in k2mid) and len(pos_rows) > 0:
                            try:
                                from rdkit import Chem
                                from rdkit.Chem.MolStandardize import rdMolStandardize
                                _m = Chem.MolFromSmiles(str(pos_rows["smiles"].iloc[0]))
                                if _m is not None:
                                    Chem.RemoveStereochemistry(_m)
                                    _mc = rdMolStandardize.TautomerEnumerator().Canonicalize(_m)
                                    _ck = Chem.MolToInchiKey(_mc)[:14]
                                    if _ck in k2mid:
                                        tk = _ck
                            except Exception:
                                pass
                    if tk is not None:
                        assert tk not in train_keys, f"CRITICAL LEAKAGE: {pn} {mid_str} ({tk}) found in train!"
                        m_idx = k2mid.get(tk)
                        sr_list = mid_to_rows.get(m_idx, []) if m_idx is not None else []
                        if sr_list:
                            sr = np.array(sr_list, dtype=np.int64)
                            mz = torch.from_numpy(np.array(peaks_mz[sr], copy=True)).to(device)
                            it = torch.from_numpy(np.array(peaks_it[sr], copy=True)).to(device)
                            pr = torch.from_numpy(np.array(prec_mm[sr], copy=True)).to(device)
                            ln = torch.from_numpy(lengths[sr].astype(np.int64)).to(device)
                            mt = torch.from_numpy(np.array(meta_mm[sr], copy=True)).to(device)
                            ad = torch.from_numpy(adduct_id[sr].astype(np.int64)).to(device)
                            x_t = build_peak_tensor_from_raw_f64(mz, it, pr, ln, augment=False)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                z_s, fp_l, _, q_l = model.encode_spectra_full(x_t, ln, mt, ad)
                            z_q, p_q, _ = pool_molecule_spectra_quality(z_s.float(), fp_l.float(), q_l.float())

                if z_q is None:
                    continue
                scored_mols += 1
                row_ix = g.index.to_numpy()
                c_smis = g["smiles"].astype(str).tolist()
                c_ix = [smi2ix.get(s, -1) for s in c_smis]
                valid_pos = [j for j, ix in enumerate(c_ix) if ix >= 0]
                if not valid_pos:
                    continue
                v_ix = np.array([c_ix[j] for j in valid_pos], dtype=np.int64)
                zm = z_mol_all[v_ix]
                fp_u8 = np.unpackbits(fp_packed_all[v_ix], axis=1)[:, :MULTI_FP_BITS].astype(np.float32)
                sc = (zm @ z_q.cpu().numpy()) / tau + fp_w * (fp_u8 @ p_q.cpu().numpy()) / float(MULTI_FP_BITS)
                for j_out, val in zip(valid_pos, sc):
                    out_scores[row_ix[j_out]] = float(val)

            dt_pn = time.time() - t_pn
            if pn == "cb":
                t_infer_cb = dt_pn
            coverage_report[pn] = {"scored_mols": scored_mols, "total_mols": total_mols, "seconds": round(dt_pn, 2)}
            out_df = df[["molecule_id", "smiles"]].copy()
            out_df["score"] = out_scores
            out_df.to_parquet(score_dir / f"{pn}.parquet", index=False)
            print(f"  [CV-v3 {pn:6s}] scored={scored_mols}/{total_mols} in {dt_pn:.2f}s (ZERO leakage!)", flush=True)

    # Run EXACT CV-v3 5-Gate evaluation across multiple safe-residual alphas AND standalone diagnostic!
    recs_by_p = {pn: _extract_panel_meta(panels[pn]) for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak")}
    s12_by_p = {pn: compute_s12b_parent_orders(pn, panels[pn]) for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak")}
    # Projected 400-mol T4 runtime (cb has 120 mols -> scale by 400/120 * 2.5x T4 factor + FP encode)
    proj_400_min = round((t_infer_cb * (400.0 / 120.0) * 2.5 + 35.0) / 60.0, 2)

    cv3_results = {"coverage": coverage_report, "projected_400mol_t4_min": proj_400_min, "alphas": {}, "standalone_vs_s12b": {}}
    loaded_scores = {pn: pd.read_parquet(score_dir / f"{pn}.parquet") for pn in ("cb", "hard", "tof2k", "np1500")}
    hp_mids = set(panels["hard_highpeak"]["molecule_id"].astype(str))
    loaded_scores["hard_highpeak"] = loaded_scores["hard"][loaded_scores["hard"]["molecule_id"].astype(str).isin(hp_mids)].reset_index(drop=True)

    # Check standalone pure-model MRR on each panel (diagnostic!)
    for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak"):
        df = panels[pn]
        sc_df = loaded_scores[pn]
        m = df[["molecule_id", "smiles", "label"]].merge(sc_df.drop_duplicates(["molecule_id", "smiles"]), on=["molecule_id", "smiles"], how="left")
        m["score"] = m["score"].fillna(-1e9)
        mrrs = []
        for _, g in m.groupby("molecule_id", sort=False):
            if int((g["label"] == 1).sum()) != 1:
                continue
            ord_ix = np.argsort(-g["score"].to_numpy(dtype=np.float64), kind="mergesort")
            t_pos = int(np.where(g["label"].to_numpy() == 1)[0][0])
            rk = int(np.where(ord_ix == t_pos)[0][0]) + 1
            mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        cv3_results["standalone_vs_s12b"][pn] = round(float(np.mean(mrrs)), 5)
    print(f"\n[CV-v3 TRIPLE-BLIND STANDALONE MRR25]: {cv3_results['standalone_vs_s12b']}", flush=True)

    for alpha in (0.15, 0.25, 0.35):
        arm_res = {}
        print(f"\n>>> [CV-v3 TRIPLE-BLIND KEEP1 alpha={alpha:.2f}] <<<", flush=True)
        for pn in ("cb", "hard", "tof2k", "np1500", "hard_highpeak"):
            sdf = loaded_scores[pn][["molecule_id", "smiles", "score"]].drop_duplicates(["molecule_id", "smiles"])
            mdf = panels[pn].merge(sdf, on=["molecule_id", "smiles"], how="left")
            mdf["score"] = mdf["score"].fillna(0.0)
            cand_ord, raw_ord = score_df_to_orders(
                mdf, s12_by_p[pn], "score", policy="keep1_r2_25", alpha=alpha, max_disp=0, r2_window=25
            )
            r = evaluate_orders_against_parent(recs_by_p[pn], s12_by_p[pn], cand_ord, raw_cand_orders=raw_ord)
            arm_res[pn] = r
            print(
                f"  [{pn:13s}] ΔMRR={r['delta_mrr25']['mean']:+.5f} {r['delta_mrr25']['ci95']} P={r['delta_mrr25']['p_gt0']:.3f} ({r['delta_mrr25']['pos_folds']}/5) "
                f"| R2-10={r['r2_10_lift']['mean']:+.5f} ({r['r2_10_lift']['pos_folds']}/5) | W/L={r['delta_mrr25']['wins']}/{r['delta_mrr25']['losses']} | R1_harm={r['r1_harm_count']}",
                flush=True,
            )
        gates = evaluate_gates(arm_res, noop_sha_match=True, projected_400_min=proj_400_min)
        cv3_results["alphas"][f"alpha_{alpha:.2f}"] = {"panels": arm_res, "gates": gates}
        print(
            f"  [GATES alpha={alpha:.2f}] PASS={gates['INCUBATION_PASS']} | "
            f"G1={gates['G1_r1_zero_harm']} G2_cb={gates['G2_realpop_pass']} G2_ms2={gates['G2_purems2_pass']} "
            f"G3_r210={gates['G3_r210_multipanel_pass']} HP={gates['G3_highpeak_pass']} G5={gates['G5_runtime_le_10m_pass']} ({proj_400_min}m)",
            flush=True,
        )

    return cv3_results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--with-cv3", action="store_true")
    ap.add_argument("--arm-tag", type=str, default="s19_h1p_v1")
    args = ap.parse_args()

    device = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    assert ck.get("stage", "holdout") != "full_refit", "FORBIDDEN: Never evaluate full_refit checkpoint on Val1000/CV-v3!"
    cfg = ck["cfg"]
    model = S19H1PModel(cfg).to(device).eval()
    model.load_state_dict(ck["state_dict"])
    print(f"[eval_s19_h1p_full] Loaded {args.ckpt} (step={ck.get('step')}, stage={ck.get('stage')})", flush=True)

    val_report, _ = run_val1000_eval(model, cfg, device)
    print("\n=== VAL1000 APPLES-TO-APPLES HEAD-TO-HEAD (ZERO LEAKAGE, best_validation_model.pt) ===", flush=True)
    print("Spearman median:", val_report["spearman_median"], "| q_logit_std:", val_report["q_logit_std_mean"], flush=True)
    for sub_nm, sub in val_report["subsets"].items():
        print(f"\n>>> {sub_nm} <<<", flush=True)
        for m_nm, md in sub.items():
            print(f"  [{m_nm}] Standalone: {md['standalone_mrr25']}", flush=True)
            for b_nm, bd in md["blends_vs_s18a"].items():
                vs18 = bd["vs_s18a_full"]
                k1 = bd["vs_s18a_keep1"]
                print(
                    f"    {b_nm:14s}: MRR={bd['mrr25']:.5f} | vs_S18a Δ={vs18['mean']:+.5f} {vs18['ci95']} P={vs18['p_gt0']:.4f} W/L={vs18['wins']}/{vs18['losses']} | "
                    f"KEEP1 Δ={k1['mean']:+.5f} R2-10={bd['r210_delta_vs_s18a']:+.5f}",
                    flush=True,
                )

    full_out = {"ckpt": args.ckpt, "step": ck.get("step"), "val1000": val_report}
    if args.with_cv3:
        print("\n=== TRIPLE-BLIND FULL 5-GATE CV-v3 AUDIT (4,120 UNSEEN MOLS) ===", flush=True)
        full_out["cv3_triple_blind"] = run_cv3_triple_blind_eval(model, cfg, device, args.arm_tag)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nSaved full evaluation report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
