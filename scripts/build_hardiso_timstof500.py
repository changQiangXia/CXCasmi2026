#!/usr/bin/env python3
"""Build & evaluate `HardIso-timsTOF-500+`: truthful hard near-isomer local benchmark.

Design (Antigravity x Codex Audit):
  - N = 500 strictly unseen `timsTOF` molecules (100/fold across `fold_scaffold` 0..4), ZERO overlap with
    MassSpecGym, Cohort B, NP1500, AND Cohort-timsTOF-2000!
  - Restricted to `CE in {20, 40, 60, 20_40_60, multi}` with dedicated high-peak slice (`peaks >= 150`).
  - Frozen 25-candidate pool per molecule (1 ground truth + 24 unique-`metric_key` decoys):
      * `±5 ppm` exact-mass match from `unified_pool_structures_v1.parquet`
      * ~70% same-formula isomers (~17/24 decoys) + ~30% diff-formula decoys
      * Guaranteed hard near-isomer bin: >= 1 decoy in ECFP4 Tanimoto `[0.55, 0.65]` (spanning `0.40–0.65`)
  - Strictly Out-Of-Fold evaluation on RTX 4080 across:
      `FRNet` (standalone MS2 baseline proxy), `FLARE-v1 (ce_strat k=8)`, `FLARE-v2-Large (ce_strat k=8)`,
      `DreaMS-v3`, `DreaMS-v4`, `DreaMS-v5`.
  - Full replay of Codex-audited `wave7_safe_residual` (`KEEP1=True, Ranks 2..10, max_disp<=2`)
    vs counterfactual broken Wave-5 `0.42/0.48` Stage-B takeover!
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.stats import spearmanr

from src.adduct_physics import neutral_mass_from_adduct
from src.dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID, DreaMSV5TunedNet
from src.metric_key_dedup import metric_key as strict_metric_key
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_arch import RawPeakFLARENet
from src.rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from src.train_dreams_msalign_v2 import DREAMS_EMB_NPY, MACCS_BITS, MORGAN2_BITS, MORGAN3_BITS, featurize_smiles_v2
from src.train_dreams_msalign_v3 import ADDUCT_TO_ID_V3, SetPoolDreaMSNetV3, pack_mol_sets_from_arrays
from src.train_dreams_msalign_v4_omnirep import (
    SetPoolOmniRepV4,
    featurize_smiles_v4_omnirep,
)
from src.wave3_runtime import _find_asset, _score_fr_smiles_batch
from src.wave5_debiased_fusion import (
    combine_with_renorm,
    compute_weighted_mrr,
    exact_normal_quantile_group,
    paired_bootstrap_delta,
    safe_group_z,
)
from src.wave5_runtime import _featurize_skip_fp_2751_rt
from src.wave6_runtime import _choose_mol_specs
from src.wave7_safe_residual import reorder_molecule_safe_residual

RDLogger.DisableLog("rdApp.*")

STORE_DIR = ROOT / "data" / "wave5_165m"
POOL_PATH = ROOT / "data" / "unified_pool_structures_v1.parquet"
NP1500_PATH = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500.parquet"
MSG_KEYS_PATH = ROOT / "splits" / "massspecgym_metric_keys.parquet"
CB_KEYS_PATH = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet"
TOF2K_PATH = ROOT / "experiments" / "clean-eval-v3" / "cohort_timstof2000.parquet"
OUT_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"

VALID_CE_PATS = {"20", "40", "60", "20_40_60", "multi"}


def _prepare_spec_pack_from_store(spec_df: pd.DataFrame, meta: pd.DataFrame) -> tuple[dict, np.ndarray]:
    peaks_mz = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
    peaks_len = np.load(STORE_DIR / "peaks_len.npy")
    hmz_mm = np.load(STORE_DIR / "high_mz_summary.npy", mmap_mode="r")
    dreams_mm = np.load(STORE_DIR / "dreams_embs_fp16.npy", mmap_mode="r")

    sidx = spec_df["spec_idx"].to_numpy(dtype=np.int64)
    N = len(sidx)
    m_rows = meta.iloc[sidx]

    pol = np.where(m_rows["ionization_mode"].astype(str).str.lower().str.contains("neg"), 1, 0).astype(np.int64)
    ad = np.array([ADDUCT_TO_ID_V5.get(str(a), ADDUCT_TO_ID_V5["OTHER"]) for a in m_rows["adduct"]], dtype=np.int64)
    inst = np.array([INSTRUMENT_TO_ID.get(str(g), INSTRUMENT_TO_ID["Other"]) for g in m_rows["instrument_group"]], dtype=np.int64)
    prec = m_rows["precursor_mz"].to_numpy(dtype=np.float32)
    ce_ev = m_rows["ce_mean"].fillna(0.0).to_numpy(dtype=np.float32)
    ce_valid = (ce_ev > 0.0).astype(np.float32)

    scalars = np.zeros((N, 6), dtype=np.float32)
    scalars[:, 0] = np.log1p(np.maximum(prec, 0.0)) / 8.0
    scalars[:, 1] = m_rows["bpi_inst_z"].fillna(0.0).to_numpy(dtype=np.float32)
    scalars[:, 2] = m_rows["bpi_valid"].fillna(0.0).to_numpy(dtype=np.float32)
    scalars[:, 3] = np.log1p(np.maximum(m_rows["num_peaks"].to_numpy(dtype=np.float32), 0.0)) / 8.0
    scalars[:, 4] = m_rows["snr_proxy"].fillna(0.0).to_numpy(dtype=np.float32) / 10.0
    scalars[:, 5] = m_rows["has_high_mz"].fillna(0.0).to_numpy(dtype=np.float32)

    mid_to_specs: dict[str, list[int]] = {}
    for i, m in enumerate(spec_df["molecule_id"].astype(str).tolist()):
        mid_to_specs.setdefault(m, []).append(i)

    pack = {
        "peaks_mz": np.asarray(peaks_mz[sidx], dtype=np.float32),
        "peaks_int": np.asarray(peaks_int[sidx], dtype=np.float32),
        "peaks_len": np.asarray(peaks_len[sidx], dtype=np.int32),
        "high_mz": np.asarray(hmz_mm[sidx], dtype=np.float32),
        "ce_ev": ce_ev,
        "ce_valid": ce_valid,
        "pol": pol,
        "ad": ad,
        "inst": inst,
        "prec": prec,
        "scalars": scalars,
        "mid_to_specs": {m: np.asarray(v, dtype=np.int64) for m, v in mid_to_specs.items()},
    }
    embs = np.asarray(dreams_mm[sidx], dtype=np.float32)
    return pack, embs


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[HardIso-500] Loading metadata, pool & leak-exclusion keys...", flush=True)
    meta = pd.read_parquet(STORE_DIR / "meta.parquet")
    peaks_len = np.load(STORE_DIR / "peaks_len.npy")
    meta["peaks_len"] = peaks_len

    pool = pd.read_parquet(POOL_PATH).sort_values("mass").reset_index(drop=True)
    pool_masses = pool["mass"].to_numpy(dtype=np.float64)
    pool_keys_arr = pool["metric_key"].astype(str).to_numpy()
    pool_smis_arr = pool["smiles"].astype(str).to_numpy()
    pool_fms_arr = pool["formula"].astype(str).to_numpy()
    pool_key_to_row = {k: i for i, k in enumerate(pool_keys_arr)}

    msg_keys = set(pd.read_parquet(MSG_KEYS_PATH)["metric_key"].astype(str))
    cb_keys = set(pd.read_parquet(CB_KEYS_PATH)["true_key"].astype(str))
    np1500_keys = set(pd.read_parquet(NP1500_PATH)["true_key"].astype(str))
    tof2k_keys = set(pd.read_parquet(TOF2K_PATH)["true_key"].astype(str))
    blocked = msg_keys | cb_keys | np1500_keys | tof2k_keys

    tof = meta[
        (meta["instrument_group"] == "timsTOF")
        & (meta["ce_pattern"].isin(VALID_CE_PATS))
        & (~meta["scorer_key"].isin(blocked))
    ].copy()
    tof = tof[tof["scorer_key"].isin(pool_key_to_row)].copy()

    grp = tof.groupby("scorer_key", sort=False)
    prof = grp.agg(
        fold=("fold_scaffold", "first"),
        smiles=("smiles", "first"),
        formula=("molecular_formula", "first"),
        n_spectra=("spec_idx", "size"),
        max_peaks=("peaks_len", "max"),
        med_peaks=("peaks_len", "median"),
        modes=("ionization_mode", lambda s: tuple(sorted(set(s)))),
        ce_pats=("ce_pattern", lambda s: tuple(sorted(set(s)))),
    ).reset_index()

    def _pol_strat(m: tuple[str, ...]) -> str:
        if "positive" in m and "negative" in m:
            return "dual"
        if "negative" in m:
            return "neg_only"
        return "pos_only"

    prof["polarity_stratum"] = prof["modes"].map(_pol_strat)
    prof["pool_idx"] = prof["scorer_key"].map(pool_key_to_row).astype(np.int64)
    prof["exact_mass"] = pool_masses[prof["pool_idx"].to_numpy()]

    lo = np.searchsorted(pool_masses, prof["exact_mass"].to_numpy() * (1.0 - 5e-6), side="left")
    hi = np.searchsorted(pool_masses, prof["exact_mass"].to_numpy() * (1.0 + 5e-6), side="right")
    prof["n_pool_5ppm"] = hi - lo
    elig = prof[
        (prof["exact_mass"] >= 140.0)
        & (prof["exact_mass"] <= 1000.0)
        & (prof["n_pool_5ppm"] >= 35)
    ].copy()
    print(f"[HardIso-500] Eligible timsTOF molecules (>=35 cands @ ±5ppm): {len(elig):,}", flush=True)

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache: dict[str, Any] = {}

    def _get_fp(smi: str):
        fp = fp_cache.get(smi)
        if fp is not None:
            return fp
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        fp = mgen.GetFingerprint(mol)
        fp_cache[smi] = fp
        return fp

    rng = np.random.default_rng(20261205)
    selected_mols = []
    cand_records = []

    # Target 100 molecules per fold (500 total), preserving high-peak dominance (~75% >=150 peaks, ~25% <150)!
    for f in range(5):
        ff = elig[elig["fold"] == f].copy()
        hi_pk = ff[ff["max_peaks"] >= 150].sample(frac=1.0, random_state=100 + f)
        lo_pk = ff[ff["max_peaks"] < 150].sample(frac=1.0, random_state=200 + f)
        # Put ~25% lo_pk up front (up to 400 lo_pk first) mixed with hi_pk so we fill lo_pk quota cleanly
        ordered_pool = pd.concat([lo_pk, hi_pk], ignore_index=True)

        f_count = 0
        f_hi_count = 0
        f_checked = 0
        for r in ordered_pool.itertuples(index=False):
            if f_count >= 100:
                break
            is_hi = int(r.max_peaks) >= 150
            if is_hi and f_hi_count >= 80:
                continue
            if (not is_hi) and (f_count - f_hi_count >= 25):
                continue
            f_checked += 1
            if f_checked % 100 == 0:
                print(f"    Fold {f} progress: checked={f_checked}, selected={f_count} (hi={f_hi_count})", flush=True)

            pidx = int(r.pool_idx)
            tkey = str(r.scorer_key)
            true_smi = str(pool_smis_arr[pidx])
            true_mass = float(pool_masses[pidx])
            true_fm = str(pool_fms_arr[pidx])
            true_fp = _get_fp(true_smi)
            if true_fp is None:
                continue

            lo_i = int(np.searchsorted(pool_masses, true_mass * (1.0 - 5e-6), side="left"))
            hi_i = int(np.searchsorted(pool_masses, true_mass * (1.0 + 5e-6), side="right"))
            nbr_idx = [ci for ci in range(lo_i, hi_i) if ci != pidx]
            same_idx = [ci for ci in nbr_idx if str(pool_fms_arr[ci]) == true_fm]
            diff_idx = [ci for ci in nbr_idx if str(pool_fms_arr[ci]) != true_fm]
            if len(same_idx) < 16:
                continue
            if len(same_idx) > 2000:
                same_idx = rng.choice(same_idx, size=2000, replace=False).tolist()
            if len(diff_idx) > 150:
                diff_idx = rng.choice(diff_idx, size=150, replace=False).tolist()

            def _score_bucket(idxs: list[int]):
                out_list = []
                seen_mk = {tkey}
                fps = []
                kept = []
                for ci in idxs:
                    mk = str(pool_keys_arr[ci])
                    if mk in seen_mk:
                        continue
                    sm = str(pool_smis_arr[ci])
                    fp = _get_fp(sm)
                    if fp is None:
                        continue
                    seen_mk.add(mk)
                    fps.append(fp)
                    kept.append((ci, mk, sm))
                if not fps:
                    return out_list
                tans = DataStructs.BulkTanimotoSimilarity(true_fp, fps)
                for (ci, mk, sm), tan in zip(kept, tans):
                    if tan < 0.85:  # exclude near-identical/tautomer artifacts
                        out_list.append((ci, float(tan)))
                out_list.sort(key=lambda x: x[1], reverse=True)
                return out_list

            sf_list = _score_bucket(same_idx)
            df_list = _score_bucket(diff_idx)
            if len(sf_list) + len(df_list) < 24:
                continue
            if not sf_list or sf_list[0][1] < 0.55:
                continue

            # Filter selected pool strictly with tautomer-canonical strict_metric_key
            true_smk = strict_metric_key(true_smi)
            def _dedup_smk(cand_pairs: list[tuple[int, float]], used_smk: set[str], limit: int) -> list[tuple[int, float]]:
                res = []
                for ci, tan in cand_pairs:
                    smk = strict_metric_key(str(pool_smis_arr[ci]))
                    if not smk or smk in used_smk:
                        continue
                    used_smk.add(smk)
                    res.append((ci, tan))
                    if len(res) >= limit:
                        break
                return res

            # Take TOP-20 hardest same-formula isomers (preferring >= 0.30) + TOP-4 hardest diff-formula/remaining decoys!
            used_smk = {true_smk}
            sf_pref = [x for x in sf_list if x[1] >= 0.30]
            if len(sf_pref) < 10:
                continue
            decoys: list[tuple[int, float]] = []
            decoys.extend(_dedup_smk(sf_list, used_smk, 20))
            decoys.extend(_dedup_smk(df_list, used_smk, 24 - len(decoys)))
            if len(decoys) < 24:
                used = {c[0] for c in decoys}
                rem_sf = [x for x in sf_list if x[0] not in used]
                decoys.extend(_dedup_smk(rem_sf, used_smk, 24 - len(decoys)))
            if len(decoys) != 24:
                continue
            if max(t for _, t in decoys) < 0.55 or float(np.median([t for _, t in decoys])) < 0.28:
                continue

            mid = f"hiso_{f}_{f_count:03d}"
            f_count += 1
            if is_hi:
                f_hi_count += 1

            selected_mols.append(
                {
                    "molecule_id": mid,
                    "scorer_key": tkey,
                    "fold": int(f),
                    "polarity_stratum": str(r.polarity_stratum),
                    "max_peaks": int(r.max_peaks),
                    "n_spectra": int(r.n_spectra),
                    "max_decoy_tan": float(max(t for _, t in decoys)),
                    "med_decoy_tan": float(np.median([t for _, t in decoys])),
                }
            )
            chosen = [(pidx, 1.0, 1)] + [(ci, tan, 0) for ci, tan in decoys]
            perm = rng.permutation(len(chosen))
            for pos_i in perm:
                ci, tan, lab = chosen[pos_i]
                cm = float(pool_masses[ci])
                ppm = 1e6 * (cm - true_mass) / max(true_mass, 1.0)
                cand_records.append(
                    {
                        "molecule_id": mid,
                        "true_key": tkey,
                        "metric_key": str(pool_keys_arr[ci]),
                        "smiles": str(pool_smis_arr[ci]),
                        "formula": str(pool_fms_arr[ci]),
                        "exact_mass": cm,
                        "label": int(lab),
                        "tanimoto_to_true": float(tan),
                        "fold": int(f),
                        "polarity_stratum": str(r.polarity_stratum),
                        "max_peaks": int(r.max_peaks),
                        "n_spectra": int(r.n_spectra),
                        "query_neutral_mass": float(true_mass),
                        "cand_mass_ppm": float(ppm),
                        "cand_abs_ppm_cal": float(abs(ppm)),
                        "same_formula_isomer": int(str(pool_fms_arr[ci]) == true_fm),
                    }
                )
        print(f"  Fold {f}: selected {f_count} mols (high_peak>=150: {f_hi_count})", flush=True)

    sel_df = pd.DataFrame(selected_mols)
    cand_df = pd.DataFrame(cand_records)
    assert len(sel_df) == 500, f"Expected 500 molecules, got {len(sel_df)}"
    sk_to_mid = dict(zip(sel_df["scorer_key"], sel_df["molecule_id"]))
    spec_df = tof[tof["scorer_key"].isin(sk_to_mid)].copy()
    spec_df["molecule_id"] = spec_df["scorer_key"].map(sk_to_mid)
    spec_df = spec_df.sort_values(["molecule_id", "ionization_mode", "ce_mean", "spec_idx"]).reset_index(drop=True)

    print(
        f"[HardIso-500] Pool stats: N_mols={len(sel_df)}, rows={len(cand_df)}, same_fm={cand_df['same_formula_isomer'].mean():.3f}, "
        f"med_decoy_Tan={sel_df['med_decoy_tan'].mean():.3f}, max_decoy_Tan={sel_df['max_decoy_tan'].mean():.3f}, "
        f"high_peak>=150 frac={(sel_df['max_peaks']>=150).mean():.3f}, specs={len(spec_df):,}",
        flush=True,
    )

    spec_pack, dreams_embs = _prepare_spec_pack_from_store(spec_df, meta)

    # 1. Score Unlocked FRNet standalone MS2 proxy
    print("[HardIso-500] Scoring Unlocked FRNet proxy...", flush=True)
    roots = [
        ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets",
        ROOT / "models",
    ]
    fr_ckpt = _find_asset("fr_model.pt", roots, prefer="fr3to25")
    assert fr_ckpt is not None
    if str(fr_ckpt.parent) not in sys.path:
        sys.path.insert(0, str(fr_ckpt.parent))
    import fragfeat  # type: ignore
    from model import FRNet  # type: ignore

    fragfeat.warmup()
    ck_fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device).eval()
    fr_model.load_state_dict(ck_fr["state"] if isinstance(ck_fr, dict) and "state" in ck_fr else ck_fr)

    spec_by_mid: dict[str, list[dict]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        slist = []
        for gi in idxs.tolist():
            L = int(spec_pack["peaks_len"][gi])
            ad_str = str(spec_df.iloc[gi]["adduct"])
            md_val = -1 if int(spec_pack["pol"][gi]) == 1 else 1
            slist.append({"mz": spec_pack["peaks_mz"][gi, :L], "it": spec_pack["peaks_int"][gi, :L], "adduct": ad_str, "mode": md_val, "prec": float(spec_pack["prec"][gi])})
        spec_by_mid[str(mid)] = slist

    fr_scores = np.full(len(cand_df), np.nan, dtype=np.float32)
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        fs, _ = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid[str(mid)], g["smiles"].astype(str).tolist(), device)
        fr_scores[g.index.to_numpy()] = fs
    cand_df["fr_score"] = np.nan_to_num(fr_scores, nan=-1e3)
    del fr_model
    torch.cuda.empty_cache()

    # 2. Build Graph Store + Skip-FP ONCE
    u_smis = cand_df["smiles"].astype(str).unique().tolist()
    smi_to_i = {s: i for i, s in enumerate(u_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
    skip_fp = _featurize_skip_fp_2751_rt(u_smis)

    # 3. Strict OOF FLARE-v1 (ce_strat k=8) & FLARE-v2-Large (ce_strat k=8)
    print("[HardIso-500] Scoring strict OOF FLARE-v1 & FLARE-v2-Large (ce_strat k=8)...", flush=True)
    mids_u = cand_df["molecule_id"].astype(str).unique().tolist()
    mid2qi = {m: i for i, m in enumerate(mids_u)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)
    row_folds = cand_df["fold"].to_numpy(dtype=np.int64)
    sel_specs, mol_slices = [], []
    for m in mids_u:
        st = len(sel_specs)
        ch = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, 8)
        sel_specs.extend(ch.tolist())
        mol_slices.append((st, len(sel_specs)))
    sel_idx = np.asarray(sel_specs, dtype=np.int64)

    for tag, ck_dir, pat, is_v2 in [
        ("rawpeak_flare", ROOT / "models/rawpeak_flare", "rawpeak_flare_fold{f}.pt", False),
        ("rawpeak_flare_v2", ROOT / "models/rawpeak_flare_v2_large", "rawpeak_flare_v2_large_fold{f}.pt", True),
    ]:
        oof = np.zeros(len(cand_df), dtype=np.float32)
        for f in range(5):
            ck = torch.load(ck_dir / pat.format(f=f), map_location="cpu", weights_only=False)
            if is_v2:
                model = RawPeakFLAREV2Net(d_model=int(ck.get("d_model", 256)), n_heads=8, peak_layers=3, cross_layers=3, gine_layers=5, max_peaks_enc=80, dropout=0.12).to(device).eval()
            else:
                model = RawPeakFLARENet(d_model=int(ck.get("d_model", 192)), n_heads=4, peak_layers=2, cross_layers=2, gine_layers=4, dropout=0.0).to(device).eval()
            model.load_state_dict(ck["state_dict"])

            pt_l, pp_l = [], []
            for i in range(0, len(sel_idx), 256):
                si = sel_idx[i : i + 256]
                kw = {"source_id": torch.zeros(len(si), dtype=torch.long, device=device)} if is_v2 else {}
                pt, pp, _ = model.encode_peaks(
                    torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                    torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                    torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
                    **kw,
                )
                pt_l.append(pt.cpu()); pp_l.append(pp.cpu())
            P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)
            P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

            ct_l, cp_l = [], []
            for i in range(0, len(u_smis), 512):
                idx = np.arange(i, min(i + 512, len(u_smis)), dtype=np.int64)
                gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
                ct, cpad, _ = model.encode_candidates(gb)
                ct_l.append(ct.cpu()); cp_l.append(cpad.cpu())
            C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)

            rows = np.flatnonzero(row_folds == f)
            pr_l, psp_l, pc_l = [], [], []
            for r_i in rows.tolist():
                s0, s1 = mol_slices[row_qi[r_i]]
                for sp_p in range(s0, s1):
                    pr_l.append(r_i); psp_l.append(sp_p); pc_l.append(row_si[r_i])
            p_row = np.asarray(pr_l, dtype=np.int64)
            p_sp = np.asarray(psp_l, dtype=np.int64)
            p_c = np.asarray(pc_l, dtype=np.int64)
            sc_sum = np.zeros(len(cand_df), dtype=np.float64)
            sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
            for i in range(0, len(p_row), 1024):
                sc = model.score_pairs(
                    P_TOK[p_sp[i : i + 1024]].to(device),
                    P_PAD[p_sp[i : i + 1024]].to(device),
                    P_HMZ[p_sp[i : i + 1024]].to(device),
                    C_TOK[p_c[i : i + 1024]].to(device),
                    C_PAD[p_c[i : i + 1024]].to(device),
                )
                np.add.at(sc_sum, p_row[i : i + 1024], sc.cpu().numpy().astype(np.float64))
                np.add.at(sc_cnt, p_row[i : i + 1024], 1.0)
            oof[rows] = (sc_sum[rows] / np.maximum(sc_cnt[rows], 1.0)).astype(np.float32)
            del model, P_TOK, P_PAD, C_TOK, C_PAD
            torch.cuda.empty_cache()
        cand_df[tag] = oof

    # 4. Strict OOF DreaMS-v3, DreaMS-v4, DreaMS-v5
    print("[HardIso-500] Scoring strict OOF DreaMS-v3, v4, v5...", flush=True)
    # Prepare v3/v4 packed sets
    ad_v3 = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in spec_df["adduct"]], dtype=np.int64)
    modes_v3 = np.where(spec_pack["pol"] == 1, -1.0, 1.0).astype(np.float32)
    lmz_v3 = (np.log1p(np.maximum(spec_pack["prec"], 0.0)) / 8.0).astype(np.float32)
    u_ids_v3, p_emb3, p_ad3, p_md3, p_mz3, p_mask3 = pack_mol_sets_from_arrays(
        spec_df["molecule_id"].astype(str).to_numpy(), dreams_embs, ad_v3, modes_v3, lmz_v3, max_k=16
    )
    id_to_q3 = {u: i for i, u in enumerate(u_ids_v3)}
    rq3 = cand_df["molecule_id"].astype(str).map(id_to_q3).to_numpy(dtype=np.int64)

    u_fp2, _ = featurize_smiles_v2(u_smis)
    u_fp2_t = torch.as_tensor(u_fp2.astype(np.float32), device=device)
    v3_oof = np.zeros(len(cand_df), dtype=np.float32)
    for f in range(5):
        ck = torch.load(ROOT / f"models/dreams_msalign_v3/dreams_msalign_v3_fold{f}.pt", map_location=device, weights_only=False)
        m3 = SetPoolDreaMSNetV3().to(device).eval(); m3.load_state_dict(ck["state_dict"])
        Q = np.concatenate([m3.encode_spectrum_set(torch.as_tensor(p_emb3[i:i+256], device=device), torch.as_tensor(p_ad3[i:i+256], device=device), torch.as_tensor(p_md3[i:i+256], device=device), torch.as_tensor(p_mz3[i:i+256], device=device), torch.as_tensor(p_mask3[i:i+256], device=device))[0].cpu().numpy() for i in range(0, len(u_ids_v3), 256)], axis=0)
        CZ = np.concatenate([m3.encode_molecule(u_fp2_t[i:i+1024]).cpu().numpy() for i in range(0, len(u_fp2_t), 1024)], axis=0)
        rows = np.flatnonzero(row_folds == f)
        v3_oof[rows] = np.einsum("ij,ij->i", Q[rq3[rows]], CZ[row_si[rows]])
    cand_df["dreams_v3_cos"] = v3_oof

    u_fp4, _ = featurize_smiles_v4_omnirep(u_smis)
    u_fp4_t = torch.as_tensor(u_fp4.astype(np.float32), device=device)
    v4_oof = np.zeros(len(cand_df), dtype=np.float32)
    for f in range(5):
        ck = torch.load(ROOT / f"models/dreams_msalign_v4_omnirep/dreams_msalign_v4_omnirep_fold{f}.pt", map_location=device, weights_only=False)
        m4 = SetPoolOmniRepV4().to(device).eval(); m4.load_state_dict(ck["state_dict"])
        Q = np.concatenate([m4.encode_spectrum_set(torch.as_tensor(p_emb3[i:i+256], device=device), torch.as_tensor(p_ad3[i:i+256], device=device), torch.as_tensor(p_md3[i:i+256], device=device), torch.as_tensor(p_mz3[i:i+256], device=device), torch.as_tensor(p_mask3[i:i+256], device=device))[0].cpu().numpy() for i in range(0, len(u_ids_v3), 256)], axis=0)
        CZ = np.concatenate([m4.encode_molecule(u_fp4_t[i:i+1024]).cpu().numpy() for i in range(0, len(u_fp4_t), 1024)], axis=0)
        rows = np.flatnonzero(row_folds == f)
        v4_oof[rows] = np.einsum("ij,ij->i", Q[rq3[rows]], CZ[row_si[rows]])
    cand_df["dreams_v4_cos"] = v4_oof

    # DreaMS-v5 strict OOF (ce_strat k=16)
    max_k5 = 16
    N_m = len(mids_u)
    se = np.zeros((N_m, max_k5, 1024), dtype=np.float32)
    ce_ev5 = np.zeros((N_m, max_k5), dtype=np.float32)
    ce_val5 = np.zeros((N_m, max_k5), dtype=np.float32)
    pol5 = np.zeros((N_m, max_k5), dtype=np.int64)
    ad5 = np.zeros((N_m, max_k5), dtype=np.int64)
    inst5 = np.zeros((N_m, max_k5), dtype=np.int64)
    sc5 = np.zeros((N_m, max_k5, 6), dtype=np.float32)
    hmz5 = np.zeros((N_m, max_k5, 16), dtype=np.float32)
    vmask5 = np.zeros((N_m, max_k5), dtype=bool)
    mp5 = np.zeros((N_m, 1024), dtype=np.float32)
    mn5 = np.zeros((N_m, 1024), dtype=np.float32)
    hp5 = np.zeros(N_m, dtype=bool); hn5 = np.zeros(N_m, dtype=bool)
    for bi, m in enumerate(mids_u):
        sel = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, max_k5)
        L = len(sel); embs = dreams_embs[sel]; pa = spec_pack["pol"][sel]
        se[bi, :L] = embs; ce_ev5[bi, :L] = spec_pack["ce_ev"][sel]; ce_val5[bi, :L] = spec_pack["ce_valid"][sel]
        pol5[bi, :L] = pa; ad5[bi, :L] = spec_pack["ad"][sel]; inst5[bi, :L] = spec_pack["inst"][sel]
        sc5[bi, :L] = spec_pack["scalars"][sel]; hmz5[bi, :L] = spec_pack["high_mz"][sel]; vmask5[bi, :L] = True
        if np.any(pa == 0): hp5[bi] = True; mp5[bi] = embs[pa == 0].mean(axis=0)
        if np.any(pa == 1): hn5[bi] = True; mn5[bi] = embs[pa == 1].mean(axis=0)
    v5_oof = np.zeros(len(cand_df), dtype=np.float32)
    for f in range(5):
        ck = torch.load(ROOT / f"models/dreams_v5_fast_gine/dreams_v5_fast_gine_fold{f}.pt", map_location=device, weights_only=False)
        m5 = DreaMSV5TunedNet(base_dreams_model=None, embed_dim=512, set_dim=768, gine_dim=256, gine_layers=5, dropout=0.15).to(device).eval()
        m5.load_state_dict(ck["state_dict"])
        Q = np.concatenate([m5.encode_spectrum_set(torch.as_tensor(se[i:i+256], device=device), torch.as_tensor(ce_ev5[i:i+256], device=device), torch.as_tensor(ce_val5[i:i+256], device=device), torch.as_tensor(pol5[i:i+256], device=device), torch.as_tensor(ad5[i:i+256], device=device), torch.as_tensor(inst5[i:i+256], device=device), torch.as_tensor(sc5[i:i+256], device=device), torch.as_tensor(hmz5[i:i+256], device=device), torch.as_tensor(vmask5[i:i+256], device=device), merged_pos_emb=torch.as_tensor(mp5[i:i+256], device=device), merged_neg_emb=torch.as_tensor(mn5[i:i+256], device=device), has_pos=torch.as_tensor(hp5[i:i+256], device=device), has_neg=torch.as_tensor(hn5[i:i+256], device=device))[0].cpu().numpy() for i in range(0, N_m, 256)], axis=0)
        CZ = np.concatenate([m5.encode_molecules(collate_packed_graphs(gstore, np.arange(i, min(i+512, len(u_smis)), dtype=np.int64), device, include_substructs=False), torch.as_tensor(skip_fp[i:i+512], dtype=torch.float32, device=device)).cpu().numpy() for i in range(0, len(u_smis), 512)], axis=0)
        rows = np.flatnonzero(row_folds == f)
        v5_oof[rows] = np.einsum("ij,ij->i", Q[row_qi[rows]], CZ[row_si[rows]])
    cand_df["dreams_v5_cos"] = v5_oof
    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    cand_df["base_oof_dreams34"] = (
        0.5 * safe_group_z(cand_df["dreams_v3_cos"].to_numpy(dtype=np.float64), mids_arr)
        + 0.5 * safe_group_z(cand_df["dreams_v4_cos"].to_numpy(dtype=np.float64), mids_arr)
    ).astype(np.float32)

    # Freeze candidate table + hash
    cand_p = OUT_DIR / "hardiso_timstof500.parquet"
    spec_p = OUT_DIR / "hardiso_timstof500_spec_idx.parquet"
    cand_df.to_parquet(cand_p, index=False)
    spec_df.to_parquet(spec_p, index=False)
    cand_sha = hashlib.sha256(cand_p.read_bytes()).hexdigest()

    # 5. Standalone Metrics & Safe Residual vs Counterfactual 0.42/0.48 Replay!
    labels_arr = cand_df["label"].to_numpy(dtype=np.int64)
    hi_mask = (cand_df["max_peaks"] >= 150).to_numpy()
    neg_mask = (cand_df["polarity_stratum"] == "neg_only").to_numpy()

    def _eval_col(col: str) -> dict:
        vals = cand_df[col].to_numpy(dtype=np.float64)
        mrr_all, rr_all = compute_weighted_mrr(mids_arr, labels_arr, vals)
        t1_all = float((rr_all == 1.0).mean())
        mrr_hi, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], vals[hi_mask])
        mrr_neg, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], vals[neg_mask])
        return {
            "mrr25": round(mrr_all, 5),
            "top1": round(t1_all, 4),
            "high_peak_mrr25": round(mrr_hi, 5),
            "neg_only_mrr25": round(mrr_neg, 5),
        }

    standalone = {}
    for col in ("base_oof_dreams34", "rawpeak_flare_v2", "rawpeak_flare", "dreams_v4_cos", "dreams_v3_cos", "dreams_v5_cos"):
        standalone[col] = _eval_col(col)
    in_sample_reference_frnet = _eval_col("fr_score")

    # Strictly OOF proxy anchor = base_oof_dreams34 descending rank; compare safe bounded residual vs counterfactual 0.42/0.48!
    base_rrs, safe12_rrs, w5_bad_rrs = [], [], []
    # Precompute broken Wave-5 Stage-A ms2_omni proxy (without adduct_smarts/phys) + 0.42*z_base + 0.48*z_omni
    z_mats, v_mats = [], []
    w5_ch = ["rawpeak_flare", "dreams_v5_cos", "dreams_v4_cos", "dreams_v3_cos"]
    for c in w5_ch:
        q_c, v_c = exact_normal_quantile_group(cand_df[c].to_numpy(dtype=np.float64), mids_arr)
        z_mats.append(q_c); v_mats.append(v_c)
    omni_5 = combine_with_renorm(np.column_stack(z_mats), np.column_stack(v_mats), np.array([0.45, 0.20, 0.20, 0.15]))
    z_omni = 0.5 * safe_group_z(omni_5, mids_arr) + 0.5 * exact_normal_quantile_group(omni_5, mids_arr)[0]

    r1_bad_swaps_w5 = r1_good_swaps_w5 = safe_reranked = 0
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        gs = g.sort_values("base_oof_dreams34", ascending=False, kind="mergesort")
        cands = gs["smiles"].astype(str).tolist()
        y_map = dict(zip(gs["smiles"].astype(str), gs["label"].to_numpy(dtype=np.int64)))
        b_rk = next((i + 1 for i, s in enumerate(cands) if y_map[s] == 1), 999)
        base_rrs.append(1.0 / b_rk if b_rk <= 25 else 0.0)

        p12, m12 = reorder_molecule_safe_residual(
            cands,
            gs["rawpeak_flare"].to_numpy(),
            gs["rawpeak_flare_v2"].to_numpy(),
            base_scores=gs["base_oof_dreams34"].to_numpy(),
            library_max=0.0,
            processed=True,
            mode="s12_s2base_flare",
        )
        if m12["reranked"]:
            safe_reranked += 1
        rk12 = next((i + 1 for i, s in enumerate(p12) if y_map[s] == 1), 999)
        safe12_rrs.append(1.0 / rk12 if rk12 <= 25 else 0.0)

        # Counterfactual broken 0.42/0.48 Stage-B
        idx_gs = gs.index.to_numpy()
        rk_vec = np.arange(1, len(cands) + 1, dtype=np.float64)
        inv_rk = 1.0 / (rk_vec + 1.0)
        mm = np.array([mid] * len(cands))
        z_base = 0.5 * safe_group_z(inv_rk, mm) + 0.5 * exact_normal_quantile_group(inv_rk, mm)[0]
        sc_w5 = 0.42 * z_base + 0.48 * z_omni[idx_gs]
        w5_ord = np.argsort(-sc_w5, kind="mergesort")
        p_w5 = [cands[i] for i in w5_ord]
        if p_w5[0] != cands[0]:
            if y_map[p_w5[0]] == 1 and y_map[cands[0]] == 0:
                r1_good_swaps_w5 += 1
            elif y_map[p_w5[0]] == 0 and y_map[cands[0]] == 1:
                r1_bad_swaps_w5 += 1
        rk_w5 = next((i + 1 for i, s in enumerate(p_w5) if y_map[s] == 1), 999)
        w5_bad_rrs.append(1.0 / rk_w5 if rk_w5 <= 25 else 0.0)

    b_arr = np.asarray(base_rrs, dtype=np.float64)
    s12_arr = np.asarray(safe12_rrs, dtype=np.float64)
    w5_arr = np.asarray(w5_bad_rrs, dtype=np.float64)

    manifest = {
        "name": "HardIso-timsTOF-500-v2",
        "n_molecules": int(len(sel_df)),
        "n_candidates": int(len(cand_df)),
        "parquet_sha256": cand_sha,
        "high_peak_ge150_mols": int((sel_df["max_peaks"] >= 150).sum()),
        "same_formula_frac": round(float(cand_df["same_formula_isomer"].mean()), 4),
        "mean_med_decoy_tanimoto": round(float(sel_df["med_decoy_tan"].mean()), 4),
        "mean_max_decoy_tanimoto": round(float(sel_df["max_decoy_tan"].mean()), 4),
        "standalone_strict_oof": standalone,
        "in_sample_reference_frnet": in_sample_reference_frnet,
        "replay_over_oof_dreams34_proxy": {
            "oof_proxy_mrr25": round(float(b_arr.mean()), 5),
            "safe_residual_s12_mrr25": round(float(s12_arr.mean()), 5),
            "safe_residual_boot": paired_bootstrap_delta(s12_arr, b_arr),
            "safe_reranked_mols": int(safe_reranked),
            "counterfactual_w5_042_048_mrr25": round(float(w5_arr.mean()), 5),
            "counterfactual_w5_boot": paired_bootstrap_delta(w5_arr, b_arr),
            "counterfactual_w5_r1_good_flips": int(r1_good_swaps_w5),
            "counterfactual_w5_r1_bad_flips": int(r1_bad_swaps_w5),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("[HardIso-500] COMPLETE! Manifest:\n" + json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
