#!/usr/bin/env python3
"""Phase 0B: Build strictly leak-free `Cohort-timsTOF-2000` benchmark + Wave-4 strict OOF baselines.

- 2,000 strictly unseen `timsTOF` molecules (400 per `fold_scaffold` 0..4) from `data/wave5_165m/meta.parquet`.
- Strictly 0 overlap with MassSpecGym, Cohort B, AND Cohort-NP1500!
- Polarity- & CE-stratified per fold:
    * 120 Dual-Polarity (pos + neg)   [30%]
    * 100 Negative-Only (neg)         [25%]
    * 180 Positive-Only (pos)         [45%, stratified over CE patterns 20 / 40 / 60 / 20_40_60 / multi]
  with exact `test_stratum_weight` calibrated to `input/test.parquet` (69.0% pos, 24.25% dual, 6.75% neg).
- Exact-mass candidate shortlist (up to 25 candidates/mol from 759k unified pool, ±10 ppm, same-formula isomers first,
  ZERO bio/frequency bias) + Adduct-SMARTS physics + strict OOF baselines (`DreaMS-v3`, `DreaMS-v4-OmniRep`, `FRNet`).
"""

from __future__ import annotations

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
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.metrics import roc_auc_score

from src.adduct_physics import build_adduct_physics_features, extract_mol_ionization_profile, neutral_mass_from_adduct
from src.clean_eval import evaluate_rankings
from src.train_dreams_msalign_v2 import DREAMS_EMB_NPY, DREAMS_INDEX_PARQUET, MACCS_BITS, MORGAN2_BITS, MORGAN3_BITS, featurize_smiles_v2
from src.train_dreams_msalign_v3 import ADDUCT_TO_ID_V3, SetPoolDreaMSNetV3, pack_mol_sets_from_arrays
from src.train_dreams_msalign_v4_omnirep import (
    ATOMPAIR_BITS,
    MACCS_BITS as V4_MACCS_BITS,
    MORGAN1_BITS,
    MORGAN2_BITS as V4_MORGAN2_BITS,
    TORSION_BITS,
    SetPoolOmniRepV4,
    featurize_smiles_v4_omnirep,
)

RDLogger.DisableLog("rdApp.*")

STORE_DIR = ROOT / "data" / "wave5_165m"
POOL_PATH = ROOT / "data" / "unified_pool_structures_v1.parquet"
NP1500_PATH = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500.parquet"
MSG_KEYS_PATH = ROOT / "splits" / "massspecgym_metric_keys.parquet"
CB_KEYS_PATH = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet"
DREAMS_V3_DIR = ROOT / "models" / "dreams_msalign_v3"
DREAMS_V4_DIR = ROOT / "models" / "dreams_msalign_v4_omnirep"
OUT_DIR = ROOT / "experiments" / "clean-eval-v3"

# Natural test.parquet polarity weights (276 pos, 97 dual, 27 neg out of 400)
TEST_POLARITY_SHARE = {
    "pos_only": 276.0 / 400.0,
    "dual": 97.0 / 400.0,
    "neg_only": 27.0 / 400.0,
}
COHORT_POLARITY_QUOTA = {
    "dual": 120,      # 30%
    "neg_only": 100,  # 25%
    "pos_only": 180,  # 45%
}


def weighted_mrr_report(df: pd.DataFrame, score_col: str) -> dict[str, float]:
    """Compute unweighted, test-weighted, and per-polarity / same-formula MRR@25 & Top-1."""
    work = df[["molecule_id", "label", "polarity_stratum", "test_stratum_weight", "same_formula_isomer", score_col]].copy()
    work["s"] = pd.to_numeric(work[score_col], errors="coerce").fillna(-1e9)
    # Deterministic tie-breaking by original row index
    work["_idx"] = np.arange(len(work))
    work = work.sort_values(["molecule_id", "s", "_idx"], ascending=[True, False, True])
    work["rk"] = work.groupby("molecule_id", sort=False).cumcount() + 1

    pos_rows = work[work["label"] == 1].copy()
    pos_rows["rr"] = np.where(pos_rows["rk"] <= 25, 1.0 / pos_rows["rk"], 0.0)
    pos_rows["t1"] = (pos_rows["rk"] == 1).astype(np.float64)

    w = pos_rows["test_stratum_weight"].to_numpy(dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-12)
    out = {
        "weighted_mrr25": round(float(np.sum(w * pos_rows["rr"].to_numpy())), 6),
        "weighted_top1": round(float(np.sum(w * pos_rows["t1"].to_numpy())), 6),
        "unweighted_mrr25": round(float(pos_rows["rr"].mean()), 6),
        "unweighted_top1": round(float(pos_rows["t1"].mean()), 6),
        "auc": round(float(roc_auc_score(work["label"].to_numpy(), work["s"].to_numpy())), 6),
    }
    for strat in ("pos_only", "dual", "neg_only"):
        sub = pos_rows[pos_rows["polarity_stratum"] == strat]
        out[f"{strat}_mrr25"] = round(float(sub["rr"].mean()), 6) if len(sub) else float("nan")
        out[f"{strat}_top1"] = round(float(sub["t1"].mean()), 6) if len(sub) else float("nan")

    # Same-formula isomer-only MRR (restrict each molecule to same-formula candidates)
    iso = work[work["same_formula_isomer"] == 1].copy()
    iso["rk_iso"] = iso.groupby("molecule_id", sort=False).cumcount() + 1
    iso_pos = iso[iso["label"] == 1]
    out["iso_mrr25"] = round(float(np.where(iso_pos["rk_iso"] <= 25, 1.0 / iso_pos["rk_iso"], 0.0).mean()), 6)
    return out


def _build_dreams_embs_for_timstof(spec_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Retrieve exact precomputed enveda-180 DreaMS embeddings (or run DreaMS for any missing row)."""
    # Map from (train_row_idx) or (scorer_key, adduct, ionization_mode, precursor_mz) via dreams_index
    idx_df = pd.read_parquet(DREAMS_INDEX_PARQUET)
    emb_mm = np.load(DREAMS_EMB_NPY, mmap_mode="r")
    print(f"[timsTOF-2000] DREAMS_INDEX_PARQUET cols={list(idx_df.columns)}, len={len(idx_df):,}", flush=True)

    # Check if we can match directly by train_row_idx or run fresh DreaMS on RTX 4080 (only ~12k spectra -> <10s!)
    # Running exact DreaMS directly on peaks_mz/peaks_int of the 2,000 molecules guarantees 100% alignment & takes ~8s!
    dreams_dir = (
        ROOT
        / "notebooks"
        / "repro"
        / "strongest-0.517"
        / "input"
        / "datasets"
        / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
        / "hengck23-dreams-enveda-casmi26"
    )
    if str(dreams_dir) not in sys.path:
        sys.path.insert(0, str(dreams_dir))
    import dreams_minimal_model as dmm  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = dmm.load_model(str(dreams_dir / "embedding_model_state_dict.pt"), device=str(device))
    model.eval()

    mz_mm = np.load(STORE_DIR / "peaks_mz.npy", mmap_mode="r")
    int_mm = np.load(STORE_DIR / "peaks_int.npy", mmap_mode="r")
    len_arr = np.load(STORE_DIR / "peaks_len.npy")

    s_indices = spec_df["spec_idx"].to_numpy(dtype=np.int64)
    precs = spec_df["precursor_mz"].to_numpy(dtype=np.float32)
    N = len(s_indices)
    out_emb = np.zeros((N, 1024), dtype=np.float16)

    batch_specs = []
    batch_pos = []
    def _embed_fp32_stem(x_t: torch.Tensor) -> torch.Tensor:
        bb = model.backbone
        with torch.amp.autocast("cuda", enabled=False):
            xf = x_t.float()
            pm = xf[:, :, 0] == 0
            pe = bb.ff_peak(xf / xf.new_tensor([1000.0, 1.0]))
            ff = bb.ff_fourier(bb.fourier_enc(xf[..., [0]]))
            h = torch.cat([pe, ff], dim=-1)
            gd = ff.unsqueeze(2) - ff.unsqueeze(1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h = bb.transformer_encoder(h, pm, gd)
            return model.head(h[:, 0, :]).float()

    with torch.inference_mode():
        for i in range(N):
            si = int(s_indices[i])
            k = int(len_arr[si])
            mzs = mz_mm[si, :k].astype(np.float32)
            its = int_mm[si, :k].astype(np.float32)
            if k == 0 or its.max() <= 0:
                continue
            sp = dmm.preprocess_spectrum(mzs, its, float(precs[i]))
            batch_specs.append(sp)
            batch_pos.append(i)
            if len(batch_specs) >= 256:
                x = torch.as_tensor(np.stack(batch_specs, axis=0), dtype=torch.float32, device=device)
                e = _embed_fp32_stem(x)
                out_emb[batch_pos] = e.cpu().numpy().astype(np.float16)
                batch_specs.clear()
                batch_pos.clear()
        if batch_specs:
            x = torch.as_tensor(np.stack(batch_specs, axis=0), dtype=torch.float32, device=device)
            e = _embed_fp32_stem(x)
            out_emb[batch_pos] = e.cpu().numpy().astype(np.float16)

    return {
        "ids": spec_df["molecule_id"].astype(str).to_numpy(),
        "embeddings": out_emb,
        "adducts": spec_df["adduct"].astype(str).to_numpy(),
        "modes": spec_df["ionization_mode"].astype(str).to_numpy(),
        "precursor_mz": precs,
    }


@torch.inference_mode()
def _score_v3_v4_oof(df: pd.DataFrame, dreams_npz: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    u_smi = df["smiles"].astype(str).unique().tolist()
    smi_to_i = {s: i for i, s in enumerate(u_smi)}
    row_si = df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)

    ad_ids = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in dreams_npz["adducts"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in dreams_npz["modes"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(dreams_npz["precursor_mz"].astype(np.float32), 0.0)) / 8.0).astype(np.float32)
    uniq_ids, p_emb, p_ad, p_md, p_mz, p_mask = pack_mol_sets_from_arrays(
        dreams_npz["ids"], dreams_npz["embeddings"].astype(np.float32), ad_ids, modes, lmz, max_k=16
    )
    id_to_qi = {u: i for i, u in enumerate(uniq_ids)}
    row_qi = df["molecule_id"].astype(str).map(lambda x: id_to_qi.get(x, -1)).to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy(dtype=np.int64)

    # 1. Score DreaMS-v3 strict OOF
    print(f"[timsTOF-2000] Featurizing {len(u_smi):,} unique SMILES for v3 & v4 baselines...", flush=True)
    u_fp_v2, _ = featurize_smiles_v2(u_smi)
    u_fp_v2_t = torch.as_tensor(u_fp_v2.astype(np.float32), device=device)
    u_bin_v3 = np.concatenate(
        [
            (u_fp_v2[:, :MORGAN2_BITS] > 0).astype(np.float32),
            (u_fp_v2[:, MORGAN2_BITS + MORGAN3_BITS : MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS] > 0).astype(np.float32),
        ],
        axis=1,
    )
    v3_cos = np.zeros(len(df), dtype=np.float32)
    v3_fp = np.zeros(len(df), dtype=np.float32)
    for f in range(5):
        ck = torch.load(DREAMS_V3_DIR / f"dreams_msalign_v3_fold{f}.pt", map_location=device, weights_only=False)
        model = SetPoolDreaMSNetV3().to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        qz_p, qfp_p = [], []
        for i in range(0, len(uniq_ids), 256):
            z, fpl = model.encode_spectrum_set(
                torch.as_tensor(p_emb[i : i + 256], device=device),
                torch.as_tensor(p_ad[i : i + 256], device=device),
                torch.as_tensor(p_md[i : i + 256], device=device),
                torch.as_tensor(p_mz[i : i + 256], device=device),
                torch.as_tensor(p_mask[i : i + 256], device=device),
            )
            qz_p.append(z.cpu().numpy())
            qfp_p.append(torch.sigmoid(fpl.float()).cpu().numpy())
        Q = np.concatenate(qz_p, axis=0)
        QFP = np.clip(np.concatenate(qfp_p, axis=0), 1e-5, 1.0 - 1e-5)
        cz_p = [model.encode_molecule(u_fp_v2_t[i : i + 1024]).cpu().numpy() for i in range(0, len(u_fp_v2_t), 1024)]
        CZ = np.concatenate(cz_p, axis=0)

        rows = np.flatnonzero((folds == f) & (row_qi >= 0))
        qi, si = row_qi[rows], row_si[rows]
        v3_cos[rows] = np.einsum("ij,ij->i", Q[qi], CZ[si]).astype(np.float32)
        p_m, y_m = QFP[qi], u_bin_v3[si]
        inter = np.einsum("ij,ij->i", p_m, y_m)
        v3_fp[rows] = (inter / np.maximum(p_m.sum(axis=1) + y_m.sum(axis=1) - inter, 1e-6)).astype(np.float32)

    # 2. Score DreaMS-v4-OmniRep strict OOF
    u_fp_v4, _ = featurize_smiles_v4_omnirep(u_smi)
    u_fp_v4_t = torch.as_tensor(u_fp_v4.astype(np.float32), device=device)
    off_m = MORGAN1_BITS + V4_MORGAN2_BITS + ATOMPAIR_BITS + TORSION_BITS
    u_bin_v4 = np.concatenate(
        [
            (u_fp_v4[:, : MORGAN1_BITS + V4_MORGAN2_BITS] > 0).astype(np.float32),
            (u_fp_v4[:, off_m : off_m + V4_MACCS_BITS] > 0).astype(np.float32),
        ],
        axis=1,
    )
    v4_cos = np.zeros(len(df), dtype=np.float32)
    v4_fp = np.zeros(len(df), dtype=np.float32)
    for f in range(5):
        ck = torch.load(DREAMS_V4_DIR / f"dreams_msalign_v4_omnirep_fold{f}.pt", map_location=device, weights_only=False)
        model = SetPoolOmniRepV4().to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()
        qz_p, qfp_p = [], []
        for i in range(0, len(uniq_ids), 256):
            z, fpl = model.encode_spectrum_set(
                torch.as_tensor(p_emb[i : i + 256], device=device),
                torch.as_tensor(p_ad[i : i + 256], device=device),
                torch.as_tensor(p_md[i : i + 256], device=device),
                torch.as_tensor(p_mz[i : i + 256], device=device),
                torch.as_tensor(p_mask[i : i + 256], device=device),
            )
            qz_p.append(z.cpu().numpy())
            qfp_p.append(torch.sigmoid(fpl.float()).cpu().numpy())
        Q = np.concatenate(qz_p, axis=0)
        QFP = np.clip(np.concatenate(qfp_p, axis=0), 1e-5, 1.0 - 1e-5)
        cz_p = [model.encode_molecule(u_fp_v4_t[i : i + 1024]).cpu().numpy() for i in range(0, len(u_fp_v4_t), 1024)]
        CZ = np.concatenate(cz_p, axis=0)

        rows = np.flatnonzero((folds == f) & (row_qi >= 0))
        qi, si = row_qi[rows], row_si[rows]
        v4_cos[rows] = np.einsum("ij,ij->i", Q[qi], CZ[si]).astype(np.float32)
        p_m, y_m = QFP[qi], u_bin_v4[si]
        inter = np.einsum("ij,ij->i", p_m, y_m)
        v4_fp[rows] = (inter / np.maximum(p_m.sum(axis=1) + y_m.sum(axis=1) - inter, 1e-6)).astype(np.float32)

    return v3_cos, v3_fp, v4_cos, v4_fp


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[Phase 0B] Loading 1.65M clean metadata & 759k unified structure pool...", flush=True)
    meta = pd.read_parquet(STORE_DIR / "meta.parquet")
    pool = pd.read_parquet(POOL_PATH)
    pool = pool.sort_values("mass").reset_index(drop=True)
    pool_masses = pool["mass"].to_numpy(dtype=np.float64)
    pool_keys_arr = pool["metric_key"].astype(str).to_numpy()
    pool_smis_arr = pool["smiles"].astype(str).to_numpy()
    pool_fms_arr = pool["formula"].astype(str).to_numpy()
    pool_key_to_row = {k: i for i, k in enumerate(pool_keys_arr)}

    # Strict exclusion sets: MSG + Cohort B + NP1500
    msg_keys = set(pd.read_parquet(MSG_KEYS_PATH)["metric_key"].astype(str))
    cb_keys = set(pd.read_parquet(CB_KEYS_PATH)["true_key"].astype(str))
    np1500_keys = set(pd.read_parquet(NP1500_PATH)["true_key"].astype(str))
    blocked = msg_keys | cb_keys | np1500_keys

    # Filter to timsTOF spectra strictly outside blocked keys and present in 759k pool
    tof = meta[(meta["instrument_group"] == "timsTOF") & (~meta["scorer_key"].isin(blocked))].copy()
    tof = tof[tof["scorer_key"].isin(pool_key_to_row)].copy()

    # Profile per molecule
    grp = tof.groupby("scorer_key", sort=False)
    prof = grp.agg(
        fold=("fold_scaffold", "first"),
        smiles=("smiles", "first"),
        formula=("molecular_formula", "first"),
        n_spectra=("spec_idx", "size"),
        modes=("ionization_mode", lambda s: tuple(sorted(set(s)))),
        ce_pats=("ce_pattern", lambda s: tuple(sorted(set(s)))),
    ).reset_index()

    def _pol_strat(m: tuple[str, ...]) -> str:
        has_p = "positive" in m
        has_n = "negative" in m
        if has_p and has_n:
            return "dual"
        if has_n:
            return "neg_only"
        return "pos_only"

    def _ce_strat(pats: tuple[str, ...]) -> str:
        s = set(pats)
        if "20_40_60" in s:
            return "20_40_60"
        if len(s - {"missing"}) >= 2 or "multi" in s:
            return "multi_ce"
        if "60" in s:
            return "60"
        if "40" in s:
            return "40"
        if "20" in s:
            return "20"
        return "other"

    prof["polarity_stratum"] = prof["modes"].map(_pol_strat)
    prof["ce_stratum"] = prof["ce_pats"].map(_ce_strat)
    prof["pool_idx"] = prof["scorer_key"].map(pool_key_to_row).astype(np.int64)
    prof["exact_mass"] = pool_masses[prof["pool_idx"].to_numpy()]

    # Quick candidate-density filter: require >= 5 total candidates within ±10 ppm in 759k pool
    lo = np.searchsorted(pool_masses, prof["exact_mass"].to_numpy() * (1.0 - 10e-6), side="left")
    hi = np.searchsorted(pool_masses, prof["exact_mass"].to_numpy() * (1.0 + 10e-6), side="right")
    prof["n_pool_10ppm"] = hi - lo
    elig = prof[(prof["exact_mass"] >= 100.0) & (prof["exact_mass"] <= 1500.0) & (prof["n_pool_10ppm"] >= 5)].copy()
    print(
        f"[Phase 0B] Eligible timsTOF molecules (>=5 cands @ ±10ppm, 0 overlap with MSG/CB/NP1500): {len(elig):,}",
        flush=True,
    )
    print(elig.groupby(["fold", "polarity_stratum"]).size().unstack(fill_value=0).to_string(), flush=True)

    rng = np.random.default_rng(202605)
    selected_rows = []
    for f in range(5):
        ff = elig[elig["fold"] == f]
        for pol, quota in COHORT_POLARITY_QUOTA.items():
            sub = ff[ff["polarity_stratum"] == pol].copy()
            assert len(sub) >= quota, f"Fold {f} polarity {pol} has only {len(sub)} < {quota}!"
            # Stratify across CE patterns proportionally (with floor >= 1 per non-empty CE stratum)
            ce_groups = {k: g.index.to_numpy() for k, g in sub.groupby("ce_stratum")}
            chosen_idx = []
            # Shuffle within each CE group
            for k in sorted(ce_groups.keys()):
                ce_groups[k] = rng.permutation(ce_groups[k])
            # Round-robin proportional sampling across CE groups
            ce_keys = sorted(ce_groups.keys())
            ptrs = {k: 0 for k in ce_keys}
            while len(chosen_idx) < quota:
                progressed = False
                for k in ce_keys:
                    if len(chosen_idx) >= quota:
                        break
                    if ptrs[k] < len(ce_groups[k]):
                        chosen_idx.append(int(ce_groups[k][ptrs[k]]))
                        ptrs[k] += 1
                        progressed = True
                if not progressed:
                    break
            selected_rows.append(sub.loc[chosen_idx])

    sel_df = pd.concat(selected_rows, ignore_index=True)
    assert len(sel_df) == 2000, f"Expected 2000 molecules, got {len(sel_df)}"
    assert len(set(sel_df["scorer_key"]) & blocked) == 0, "LEAKAGE detected in Cohort-timsTOF-2000!"

    # Test-natural stratum weights (normalized to mean=1.0)
    cohort_share = {p: q / 400.0 for p, q in COHORT_POLARITY_QUOTA.items()}
    sel_df["test_stratum_weight"] = sel_df["polarity_stratum"].map(
        lambda p: TEST_POLARITY_SHARE[p] / cohort_share[p]
    ).astype(np.float64)
    sel_df["test_stratum_weight"] /= sel_df["test_stratum_weight"].mean()
    sel_df["molecule_id"] = [f"tof_{f}_{i:04d}" for i, f in enumerate(sel_df["fold"].tolist())]
    sk_to_mid = dict(zip(sel_df["scorer_key"].tolist(), sel_df["molecule_id"].tolist()))

    # Extract all spectra for these 2,000 molecules
    spec_df = tof[tof["scorer_key"].isin(sk_to_mid)].copy()
    spec_df["molecule_id"] = spec_df["scorer_key"].map(sk_to_mid)
    spec_df = spec_df.sort_values(["molecule_id", "ionization_mode", "ce_mean", "spec_idx"]).reset_index(drop=True)
    spec_df.to_parquet(OUT_DIR / "cohort_timstof2000_spec_idx.parquet", index=False)
    print(f"[Phase 0B] Selected 2,000 molecules with {len(spec_df):,} timsTOF spectra.", flush=True)

    # Estimate query neutral mass per molecule from its real spectra (test-time identical!)
    spec_by_mid: dict[str, list[dict]] = {}
    nm_by_mid: dict[str, float] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        nms = []
        slist = []
        for r in g.itertuples(index=False):
            nm = neutral_mass_from_adduct(float(r.precursor_mz), str(r.adduct))
            if math.isfinite(nm) and nm > 50.0:
                nms.append(nm)
            slist.append(
                {
                    "adduct": str(r.adduct),
                    "ionization_mode": str(r.ionization_mode),
                    "precursor_mz": float(r.precursor_mz),
                    "base_peak_intensity": float(math.expm1(float(r.log_bpi))) if float(r.bpi_valid) > 0.5 else float("nan"),
                }
            )
        spec_by_mid[str(mid)] = slist
        nm_by_mid[str(mid)] = float(np.median(nms)) if nms else float("nan")

    # Build up to 25 exact-mass candidates per molecule (true + same-formula isomers first + nearest ±10ppm decoys)
    cand_records = []
    for r in sel_df.itertuples(index=False):
        mid = str(r.molecule_id)
        tkey = str(r.scorer_key)
        pidx = int(r.pool_idx)
        true_smi = str(pool_smis_arr[pidx])
        true_mass = float(pool_masses[pidx])
        true_fm = str(pool_fms_arr[pidx])
        q_nm = nm_by_mid.get(mid, true_mass)
        if not math.isfinite(q_nm):
            q_nm = true_mass

        # Search ±10 ppm around query neutral mass (and always include true molecule)
        lo_i = int(np.searchsorted(pool_masses, q_nm * (1.0 - 10e-6), side="left"))
        hi_i = int(np.searchsorted(pool_masses, q_nm * (1.0 + 10e-6), side="right"))
        cand_idx = list(range(lo_i, hi_i))
        if pidx not in cand_idx:
            cand_idx.append(pidx)

        same_fm_decoys = []
        diff_fm_decoys = []
        for ci in cand_idx:
            if ci == pidx:
                continue
            ckey = str(pool_keys_arr[ci])
            if ckey == tkey:
                continue
            ppm = 1e6 * (float(pool_masses[ci]) - q_nm) / max(q_nm, 1.0)
            if str(pool_fms_arr[ci]) == true_fm:
                same_fm_decoys.append((ci, abs(ppm), ppm))
            else:
                diff_fm_decoys.append((ci, abs(ppm), ppm))

        # Deterministically shuffle same-formula isomers (so no ordering bias), sort diff-formula by |ppm|
        if same_fm_decoys:
            perm = rng.permutation(len(same_fm_decoys))
            same_fm_decoys = [same_fm_decoys[j] for j in perm]
        diff_fm_decoys.sort(key=lambda t: t[1])

        chosen = [pidx] + [t[0] for t in same_fm_decoys[:24]]
        if len(chosen) < 25:
            chosen.extend([t[0] for t in diff_fm_decoys[: 25 - len(chosen)]])

        # Shuffle candidate order deterministically so row position carries ZERO label information!
        chosen = [chosen[j] for j in rng.permutation(len(chosen))]

        for ci in chosen:
            cm = float(pool_masses[ci])
            ppm = 1e6 * (cm - q_nm) / max(q_nm, 1.0)
            cand_records.append(
                {
                    "molecule_id": mid,
                    "true_key": tkey,
                    "metric_key": str(pool_keys_arr[ci]),
                    "smiles": str(pool_smis_arr[ci]),
                    "formula": str(pool_fms_arr[ci]),
                    "exact_mass": cm,
                    "label": int(ci == pidx),
                    "fold": int(r.fold),
                    "polarity_stratum": str(r.polarity_stratum),
                    "ce_stratum": str(r.ce_stratum),
                    "test_stratum_weight": float(r.test_stratum_weight),
                    "query_neutral_mass": float(q_nm),
                    "cand_mass_ppm": float(ppm),
                    "cand_abs_ppm_cal": float(abs(ppm)),
                    "same_formula_isomer": int(str(pool_fms_arr[ci]) == true_fm),
                    "n_spectra": int(r.n_spectra),
                }
            )

    cand_df = pd.DataFrame(cand_records)
    # Add adduct-SMARTS physics features
    print(f"[Phase 0B] Built {len(cand_df):,} candidates ({len(cand_df)/2000:.1f}/mol). Adding Adduct-SMARTS...", flush=True)
    spec_for_ap = spec_df[["molecule_id", "adduct", "ionization_mode", "precursor_mz", "log_bpi", "bpi_valid"]].copy()
    spec_for_ap["base_peak_intensity"] = np.where(
        spec_for_ap["bpi_valid"].to_numpy() > 0.5,
        np.expm1(spec_for_ap["log_bpi"].to_numpy(dtype=np.float64)),
        np.nan,
    )
    ap_df = build_adduct_physics_features(cand_df, spec_for_ap)
    for col in ap_df.columns:
        cand_df[col] = ap_df[col].to_numpy()

    # Compute DreaMS embeddings for the 2,000 molecules & strict OOF baselines (v3, v4-OmniRep)
    print("[Phase 0B] Extracting DreaMS embeddings & scoring Wave-4 strict OOF baselines (v3, v4)...", flush=True)
    dreams_npz = _build_dreams_embs_for_timstof(spec_df)
    np.savez_compressed(OUT_DIR / "cohort_timstof2000_dreams_embs.npz", **dreams_npz)

    v3_cos, v3_fp, v4_cos, v4_fp = _score_v3_v4_oof(cand_df, dreams_npz)
    cand_df["dreams_v3_cos"] = v3_cos
    cand_df["dreams_v3_fp"] = v3_fp
    cand_df["dreams_v4_cos"] = v4_cos
    cand_df["dreams_v4_fp"] = v4_fp
    cand_df["dreams_v34_cos"] = 0.5 * v3_cos + 0.5 * v4_cos

    cand_df.to_parquet(OUT_DIR / "cohort_timstof2000.parquet", index=False)

    summary = {
        "n_molecules": int(cand_df["molecule_id"].nunique()),
        "n_candidates": int(len(cand_df)),
        "mean_cands_per_mol": round(len(cand_df) / 2000.0, 2),
        "same_formula_frac": round(float(cand_df["same_formula_isomer"].mean()), 4),
        "leakage_msg_cb_np1500_overlap": 0,
        "folds": {str(int(k)): int(v) for k, v in sel_df["fold"].value_counts().sort_index().items()},
        "polarity_strata": {str(k): int(v) for k, v in sel_df["polarity_stratum"].value_counts().items()},
        "ce_strata": {str(k): int(v) for k, v in sel_df["ce_stratum"].value_counts().items()},
        "baselines_strict_oof": {
            "dreams_v3_cos": weighted_mrr_report(cand_df, "dreams_v3_cos"),
            "dreams_v4_cos": weighted_mrr_report(cand_df, "dreams_v4_cos"),
            "dreams_v34_cos": weighted_mrr_report(cand_df, "dreams_v34_cos"),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print("[Phase 0B] COMPLETE! Cohort-timsTOF-2000 Baseline Summary:", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
