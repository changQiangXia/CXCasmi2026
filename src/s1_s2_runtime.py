#!/usr/bin/env python3
"""Production offline-safe runtime for Strong Candidates S1 & S2 (Kaggle + local smoke).

Guarantees:
- Exact feature parity with training (`src/s1_s2_features.py`) — zero train-serve skew.
- Exact candidate-set preservation (every molecule's output is a strict permutation of
  the verified 0.517 control's candidate list).
- Pure float32 DreaMS inference (never float16 autocast).
- Fail-closed fallback: any per-molecule issue preserves exact 0.517 control ordering.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Exact neutral-mass offsets matching score_cohort_b_extra_channels.py
ADDUCT_OFFSETS = {
    "[M+H]+": 1.0072764668,
    "[M+NH4]+": 18.03437413,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H2O+H]+": -17.003288,
    "[M+H-H2O]+": -17.003288,
    "[M-2H2O+H]+": -35.013853,
    "[M-H]-": -1.0072764668,
    "[M-H2O-H]-": -19.017841,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+Cl]-": 34.969402,
}

ADDUCT_VOCAB = [
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M-H2O+H]+",
    "[M+H-H2O]+",
    "[M+CH2O2-H]-",
    "[M+FA-H]-",
    "[M-H2O-H]-",
    "[M+Cl]-",
    "[M+K]+",
    "[M-2H2O+H]+",
    "OTHER",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

MORGAN2_BITS = 2048
MORGAN3_BITS = 2048
MACCS_BITS = 167
PHYS_DIMS = 12
STRUCT_DIM = MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS + PHYS_DIMS  # 4275
AUX_FP_DIM = MORGAN2_BITS + MACCS_BITS  # 2215

# Inline copies of feature constants so runtime works standalone inside Kaggle cell
S1_DIRECT_CHANNELS = [
    "inv_baseline_rank",
    "ice",
    "gl",
    "ice_gl_mean",
    "fr_score",
    "frag_share_le2",
    "frag_sqrt_share_le2",
    "frag_top5_le2",
    "frag_top10_le2",
    "neg_frag_n_unexpl_top10",
    "neg_cand_abs_ppm_cal",
]
S1_CONTEXT_COLS = [
    "library_max",
    "proxy_gl",
    "frag_only1cut",
    "frag_neg_mode",
    "query_mass_iqr_ppm",
]
DREAMS_CHANNELS = ["dreams_v2_cos", "dreams_v2_fp", "dreams_v2_comb"]
S1_CONSENSUS_CHANNELS = [
    "fr_score",
    "gl",
    "ice",
    "frag_top10_le2",
    "frag_sqrt_share_le2",
    "neg_cand_abs_ppm_cal",
]
S2_CONSENSUS_CHANNELS = S1_CONSENSUS_CHANNELS + ["dreams_v2_cos", "dreams_v2_fp"]


class _ResBlockV2(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _DreaMSAlignNetV2(nn.Module):
    def __init__(self, spec_dim: int = 1024, struct_dim: int = STRUCT_DIM, hidden: int = 768, proj: int = 512, dropout: float = 0.18):
        super().__init__()
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), 32)
        self.spec_in = nn.Sequential(nn.LayerNorm(spec_dim + 32 + 2), nn.Linear(spec_dim + 32 + 2, hidden))
        self.spec_blocks = nn.Sequential(_ResBlockV2(hidden, dropout), _ResBlockV2(hidden, dropout))
        self.spec_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.fp_aux_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, AUX_FP_DIM))
        self.mol_in = nn.Sequential(nn.LayerNorm(struct_dim), nn.Dropout(0.15), nn.Linear(struct_dim, hidden))
        self.mol_blocks = nn.Sequential(_ResBlockV2(hidden, dropout), _ResBlockV2(hidden, dropout))
        self.mol_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectrum(self, emb: torch.Tensor, adduct_id: torch.Tensor, mode: torch.Tensor, log_mz: torch.Tensor):
        ad = self.adduct_emb(adduct_id)
        x = torch.cat([emb, ad, mode.unsqueeze(-1), log_mz.unsqueeze(-1)], dim=-1)
        h = self.spec_blocks(self.spec_in(x))
        return F.normalize(self.spec_proj(h), dim=-1), self.fp_aux_head(h)

    def encode_molecule(self, struct_fp: torch.Tensor):
        return F.normalize(self.mol_proj(self.mol_blocks(self.mol_in(struct_fp))), dim=-1)


class _CrossCandidateSetMLP(nn.Module):
    """Compact residual permutation-equivariant SetMLP anchored on baseline_rank (feature 0)."""

    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.35):
        super().__init__()
        self.base_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.set_block = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h_mean = h.mean(dim=0, keepdim=True).expand_as(h)
        h_max = h.max(dim=0, keepdim=True).values.expand_as(h)
        delta = self.set_block(torch.cat([h, h_mean, h - h_max], dim=-1)).squeeze(-1)
        return self.base_scale * x[:, 0] + 0.5 * delta


def _find_asset(filename: str, search_roots: list[Path]) -> Path | None:
    for root in search_roots:
        if not root.exists():
            continue
        direct = root / filename
        if direct.is_file():
            return direct
        hits = sorted(glob.glob(str(root / "**" / filename), recursive=True))
        if hits:
            return Path(hits[0])
    return None


def _metric_key_and_mass(smiles: str, te: Any) -> tuple[str, float]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return f"RAW:{smiles}", float("nan")
        Chem.RemoveStereochemistry(mol)
        mw = float(Descriptors.ExactMolWt(mol))
        canon = te.Canonicalize(mol)
        return Chem.MolToInchiKey(canon)[:14], mw
    except Exception:
        return f"RAW:{smiles}", float("nan")


def _estimate_neutral_mass_runtime(spec_df: pd.DataFrame) -> dict[str, tuple[float, float, int, int]]:
    out: dict[str, tuple[float, float, int, int]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        masses = []
        adducts = set()
        for row in g.itertuples(index=False):
            ad = str(getattr(row, "adduct", ""))
            adducts.add(ad)
            off = ADDUCT_OFFSETS.get(ad)
            pmz = float(getattr(row, "precursor_mz", float("nan")))
            if off is not None and math.isfinite(pmz):
                masses.append(pmz - off)
        n_spec = len(g)
        n_add = len(adducts)
        if masses:
            arr = np.asarray(masses, dtype=float)
            med = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) > 1 else 0.0
            iqr_ppm = (iqr / max(med, 1.0)) * 1e6
            out[str(mid)] = (med, iqr_ppm, n_spec, n_add)
        else:
            out[str(mid)] = (float("nan"), float("nan"), n_spec, n_add)
    return out


def _score_frnet_runtime(
    cand_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    fr_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    if str(fr_dir) not in sys.path:
        sys.path.insert(0, str(fr_dir))
    import fragfeat
    from model import FRNet

    fragfeat.warmup()

    spec_by_mid: dict[str, list[dict]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        lst = []
        for row in g.itertuples(index=False):
            mode_str = str(getattr(row, "ionization_mode", "positive")).lower()
            lst.append(
                dict(
                    mz=row.ms2_mzs,
                    it=row.ms2_normalized_intensities,
                    adduct=str(row.adduct),
                    mode=-1 if "neg" in mode_str else 1,
                    prec=float(row.precursor_mz),
                )
            )
        spec_by_mid[str(mid)] = lst

    ckpt = torch.load(fr_dir / "fr_model.pt", map_location=device, weights_only=False)
    state = ckpt["state"] if isinstance(ckpt, dict) and "state" in ckpt else ckpt
    fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device)
    fr_model.load_state_dict(state)
    fr_model.eval()

    fr_scores = np.full(len(cand_df), np.nan, dtype=np.float32)
    glob_mat = np.full((len(cand_df), len(fragfeat.GLOB_NAMES)), np.nan, dtype=np.float32)

    with torch.inference_mode():
        for mid, g in cand_df.groupby("molecule_id", sort=False):
            slist = spec_by_mid.get(str(mid), [])
            if not slist:
                continue
            spec = fragfeat.merge_spectra(slist)
            if spec is None or len(spec["mz"]) < 3:
                continue
            qtab = fragfeat.query_table(spec)
            row_idxs = g.index.to_numpy()
            feats = [fragfeat.featurize(spec, qtab, str(s)) for s in g["smiles"].astype(str)]
            valid_pos = [k for k, f in enumerate(feats) if f is not None]
            if not valid_pos:
                continue
            valid_feats = [feats[k] for k in valid_pos]
            for k, f in zip(valid_pos, valid_feats):
                glob_mat[row_idxs[k]] = f["glob_x"]

            node_cat = np.concatenate([f["node_cat"] for f in valid_feats], axis=0)
            node_x = np.concatenate([f["node_x"] for f in valid_feats], axis=0)
            nn_ = np.array([len(f["node_cat"]) for f in valid_feats], dtype=np.int64)
            node_shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
            edges = np.concatenate(
                [f["edge"].astype(np.int64) + s for f, s in zip(valid_feats, node_shift)], axis=0
            )
            edge_cat = np.concatenate([f["edge_cat"] for f in valid_feats], axis=0)
            edge_x = np.concatenate([f["edge_x"] for f in valid_feats], axis=0)
            P = max(len(f["peak_x"]) for f in valid_feats)
            peak_x = np.zeros((len(valid_feats), P, 7), dtype=np.float32)
            peak_mask = np.zeros((len(valid_feats), P), dtype=bool)
            for j, f in enumerate(valid_feats):
                lp = len(f["peak_x"])
                peak_x[j, :lp] = f["peak_x"]
                peak_mask[j, :lp] = True
            glob_x = np.stack([f["glob_x"] for f in valid_feats], axis=0)
            graph = np.repeat(np.arange(len(valid_feats), dtype=np.int64), nn_)
            batch = dict(
                node_cat=torch.as_tensor(node_cat, dtype=torch.long, device=device),
                node_x=torch.as_tensor(node_x, dtype=torch.float32, device=device),
                edge=torch.as_tensor(edges, dtype=torch.long, device=device),
                edge_cat=torch.as_tensor(edge_cat, dtype=torch.long, device=device),
                edge_x=torch.as_tensor(edge_x, dtype=torch.float32, device=device),
                peak_x=torch.as_tensor(peak_x, dtype=torch.float32, device=device),
                peak_mask=torch.as_tensor(peak_mask, dtype=torch.bool, device=device),
                glob_x=torch.as_tensor(glob_x, dtype=torch.float32, device=device),
                graph=torch.as_tensor(graph, dtype=torch.long, device=device),
                n_graphs=len(valid_feats),
            )
            preds = fr_model(batch).detach().cpu().numpy().astype(np.float32)
            for k, val in zip(valid_pos, preds):
                fr_scores[row_idxs[k]] = val

    out = cand_df.copy()
    out["fr_score"] = fr_scores
    for j, name in enumerate(fragfeat.GLOB_NAMES):
        out[f"frag_{name}"] = glob_mat[:, j]
    return out


def _featurize_smiles_v2_runtime(smiles_list: list[str]) -> np.ndarray:
    mgen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN2_BITS, includeChirality=False)
    mgen3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=MORGAN3_BITS, includeChirality=False)
    out = np.zeros((len(smiles_list), STRUCT_DIM), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        c2 = mgen2.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        c3 = mgen3.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        out[i, :MORGAN2_BITS] = np.log1p(c2)
        out[i, MORGAN2_BITS : MORGAN2_BITS + MORGAN3_BITS] = np.log1p(c3)
        on_bits = list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())
        if on_bits:
            out[i, MORGAN2_BITS + MORGAN3_BITS + np.asarray(on_bits, dtype=np.int64)] = 1.0
        mw = float(Descriptors.ExactMolWt(mol))
        n_heavy = max(mol.GetNumHeavyAtoms(), 1)
        phys = np.array(
            [
                math.log1p(mw) / 8.0,
                n_heavy / 60.0,
                Descriptors.FractionCSP3(mol),
                Descriptors.RingCount(mol) / 10.0,
                Descriptors.NumAromaticRings(mol) / 6.0,
                Descriptors.NumAliphaticRings(mol) / 6.0,
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 15.0,
                Descriptors.TPSA(mol) / 200.0,
                Descriptors.MolLogP(mol) / 8.0,
                Descriptors.NumRotatableBonds(mol) / 15.0,
                sum(1 for a in mol.GetAtoms() if a.GetSymbol() not in ("C", "H")) / n_heavy,
            ],
            dtype=np.float32,
        )
        out[i, MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS :] = np.clip(phys, -5.0, 5.0)
    return out


@torch.inference_mode()
def _score_dreams_v2_runtime(
    cand_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    dreams_dir: Path,
    dreams_ckpt_paths: list[Path],
    device: torch.device,
) -> pd.DataFrame:
    if str(dreams_dir) not in sys.path:
        sys.path.insert(0, str(dreams_dir))
    import dreams_minimal_model as dmm

    # Pure float32 DreaMS inference (CRITICAL: never float16 autocast!)
    dmm_model = dmm.load_model(str(dreams_dir / "embedding_model_state_dict.pt"), device=str(device))
    xs = []
    for row in spec_df.itertuples(index=False):
        mzs = np.asarray(row.ms2_mzs, dtype=np.float32)
        its = np.asarray(row.ms2_normalized_intensities, dtype=np.float32)
        xs.append(dmm.preprocess_spectrum(mzs, its, float(row.precursor_mz)))
    x_arr = np.stack(xs, axis=0)
    emb_parts = [dmm.embed_preprocessed(dmm_model, x_arr[i : i + 256]) for i in range(0, len(x_arr), 256)]
    spec_embs = np.concatenate(emb_parts, axis=0).astype(np.float32)
    assert np.isfinite(spec_embs).all(), "Non-finite DreaMS embeddings at runtime!"
    del dmm_model

    spec_t = torch.as_tensor(spec_embs, dtype=torch.float32, device=device)
    ad_t = torch.as_tensor([ADDUCT_TO_ID.get(str(a), ADDUCT_TO_ID["OTHER"]) for a in spec_df["adduct"]], dtype=torch.long, device=device)
    md_t = torch.as_tensor([-1.0 if "neg" in str(m).lower() else 1.0 for m in spec_df["ionization_mode"]], dtype=torch.float32, device=device)
    lmz_t = torch.as_tensor(np.log1p(np.maximum(spec_df["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0, dtype=torch.float32, device=device)
    spec_mids = spec_df["molecule_id"].astype(str).to_numpy()

    cand_fp = _featurize_smiles_v2_runtime(cand_df["smiles"].astype(str).tolist())
    cand_bin = np.concatenate(
        [
            (cand_fp[:, :MORGAN2_BITS] > 0.0).astype(np.float32),
            (cand_fp[:, MORGAN2_BITS + MORGAN3_BITS : MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS] > 0.0).astype(np.float32),
        ],
        axis=1,
    )
    cand_fp_t = torch.as_tensor(cand_fp, dtype=torch.float32, device=device)
    cand_mids = cand_df["molecule_id"].astype(str).to_numpy()

    cos_acc = np.zeros(len(cand_df), dtype=np.float64)
    fp_acc = np.zeros(len(cand_df), dtype=np.float64)

    for ckpt_p in dreams_ckpt_paths:
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        net = _DreaMSAlignNetV2(hidden=int(ck.get("hidden", 768)), proj=int(ck.get("proj", 512))).to(device)
        net.load_state_dict(ck["state_dict"])
        net.eval()

        qz_parts, qfp_parts = [], []
        for i in range(0, len(spec_t), 512):
            z, fpl = net.encode_spectrum(spec_t[i : i + 512], ad_t[i : i + 512], md_t[i : i + 512], lmz_t[i : i + 512])
            qz_parts.append(z.cpu().numpy())
            qfp_parts.append(torch.sigmoid(fpl).cpu().numpy())
        qz_all = np.concatenate(qz_parts, axis=0)
        qfp_all = np.concatenate(qfp_parts, axis=0)

        mol_q, mol_qfp = {}, {}
        for mid in np.unique(spec_mids):
            mask = spec_mids == mid
            v = qz_all[mask].mean(axis=0)
            mol_q[str(mid)] = v / max(float(np.linalg.norm(v)), 1e-8)
            mol_qfp[str(mid)] = np.clip(qfp_all[mask].mean(axis=0), 1e-5, 1.0 - 1e-5)

        cz_parts = [net.encode_molecule(cand_fp_t[i : i + 1024]).cpu().numpy() for i in range(0, len(cand_fp_t), 1024)]
        cz_all = np.concatenate(cz_parts, axis=0)

        for idx, mid in enumerate(cand_mids):
            q = mol_q.get(mid)
            if q is not None:
                cos_acc[idx] += float(np.dot(q, cz_all[idx])) / len(dreams_ckpt_paths)
                p = mol_qfp[mid]
                y = cand_bin[idx]
                inter = float(np.dot(p, y))
                union = float(p.sum() + y.sum() - inter)
                fp_acc[idx] += (inter / max(union, 1e-6)) / len(dreams_ckpt_paths)

    out = cand_df.copy()
    out["dreams_v2_cos"] = cos_acc.astype(np.float32)
    out["dreams_v2_fp"] = fp_acc.astype(np.float32)
    out["dreams_v2_comb"] = (
        out.groupby("molecule_id")["dreams_v2_cos"].transform(lambda s: (s - s.mean()) / max(float(s.std(ddof=0)), 1e-6))
        + 0.35 * out.groupby("molecule_id")["dreams_v2_fp"].transform(lambda s: (s - s.mean()) / max(float(s.std(ddof=0)), 1e-6))
    ).astype(np.float32)
    return out


def _build_features_runtime(df: pd.DataFrame, include_dreams: bool) -> pd.DataFrame:
    base = pd.DataFrame(index=df.index)
    br = pd.to_numeric(df["baseline_rank"], errors="coerce").fillna(25.0).to_numpy(dtype=np.float32)
    base["inv_baseline_rank"] = np.where(br > 0.0, 1.0 / (br + 1.0), 0.0).astype(np.float32)

    for col in ["library_max", "ice", "gl"]:
        base[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce").astype(np.float32)
    base["proxy_gl"] = pd.to_numeric(df.get("proxy_gl", 0.0), errors="coerce").fillna(0.0).astype(np.float32)
    ice_a = base["ice"].to_numpy(dtype=np.float32)
    gl_a = base["gl"].to_numpy(dtype=np.float32)
    both_nan = np.isnan(ice_a) & np.isnan(gl_a)
    base["ice_gl_mean"] = np.where(
        both_nan, np.nan, np.where(np.isnan(ice_a), gl_a, np.where(np.isnan(gl_a), ice_a, 0.5 * (ice_a + gl_a)))
    ).astype(np.float32)

    for col in [
        "fr_score", "frag_share_le1", "frag_share_le2", "frag_sqrt_share_le1", "frag_sqrt_share_le2",
        "frag_top5_le2", "frag_top10_le2", "frag_n_peaks", "frag_n_heavy", "frag_n_bonds",
        "frag_only1cut", "frag_neg_mode", "query_neutral_mass", "query_mass_iqr_ppm", "n_spectra", "n_adducts",
    ]:
        base[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce").astype(np.float32)

    base["neg_frag_n_unexpl_top10"] = -pd.to_numeric(df.get("frag_n_unexpl_top10", np.nan), errors="coerce").astype(np.float32)
    base["neg_cand_abs_ppm_cal"] = -np.clip(pd.to_numeric(df.get("cand_abs_ppm_cal", np.nan), errors="coerce").astype(np.float32), 0.0, 50.0)

    direct_channels = list(S1_DIRECT_CHANNELS)
    consensus_channels = list(S1_CONSENSUS_CHANNELS)
    if include_dreams:
        for col in DREAMS_CHANNELS:
            base[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce").astype(np.float32)
        direct_channels = direct_channels + list(DREAMS_CHANNELS)
        consensus_channels = list(S2_CONSENSUS_CHANNELS)

    groups = df["molecule_id"]
    qr_blocks, cons_top1, cons_top3, cons_z = {}, [], [], []
    for col in direct_channels:
        vals = base[col]
        grp = vals.groupby(groups, sort=False)
        mean = grp.transform("mean")
        std = grp.transform("std").replace(0.0, np.nan)
        z = ((vals - mean) / std).clip(-4.0, 4.0)
        max_v = grp.transform("max")
        rnk = grp.rank(method="min", ascending=False)
        cnt = grp.transform("count").clip(lower=1)
        recip = 1.0 / (rnk + 1.0)
        sec = grp.transform(lambda s: s.nlargest(2).iloc[-1] if s.notna().sum() >= 2 else s.max()).fillna(max_v)
        qr_blocks[f"qr_{col}_z"] = z
        qr_blocks[f"qr_{col}_diff_max"] = vals - max_v
        qr_blocks[f"qr_{col}_recip"] = recip
        qr_blocks[f"qr_{col}_rfrac"] = 1.0 - (rnk - 1.0) / cnt
        qr_blocks[f"qr_{col}_margin12"] = max_v - sec
        if col in consensus_channels:
            cons_top1.append((rnk == 1).astype(np.float32))
            cons_top3.append((rnk <= 3).astype(np.float32))
            cons_z.append(z.fillna(0.0))

    qr_df = pd.DataFrame(qr_blocks, index=df.index)
    qr_df["qr_ms2_top1_count"] = pd.concat(cons_top1, axis=1).sum(axis=1).astype(np.float32)
    qr_df["qr_ms2_top3_mean"] = pd.concat(cons_top3, axis=1).mean(axis=1).astype(np.float32)
    qr_df["qr_ms2_z_mean"] = pd.concat(cons_z, axis=1).mean(axis=1).astype(np.float32)
    qr_df["qr_ms2_z_std"] = pd.concat(cons_z, axis=1).std(axis=1).fillna(0.0).astype(np.float32)
    qr_df["qr_fr_minus_base_z"] = qr_df["qr_fr_score_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
    qr_df["qr_gl_minus_base_z"] = qr_df["qr_gl_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
    qr_df["qr_frag_minus_base_z"] = qr_df["qr_frag_top10_le2_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
    if include_dreams:
        qr_df["qr_dreams_minus_base_z"] = qr_df["qr_dreams_v2_cos_z"].fillna(0.0) - qr_df["qr_inv_baseline_rank_z"].fillna(0.0)
        qr_df["qr_dreams_plus_fr_z"] = 0.5 * (qr_df["qr_dreams_v2_cos_z"].fillna(0.0) + qr_df["qr_fr_score_z"].fillna(0.0))

    raw_cols = direct_channels + S1_CONTEXT_COLS
    full = pd.concat([base[raw_cols], qr_df], axis=1)
    return full.replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)


def _rank_match_runtime(scores: np.ndarray, mol_ids: np.ndarray) -> np.ndarray:
    out = np.zeros(len(scores), dtype=np.float64)
    order: dict[str, list[int]] = {}
    for i, m in enumerate(mol_ids):
        order.setdefault(str(m), []).append(i)
    for idxs_l in order.values():
        idxs = np.asarray(idxs_l, dtype=np.int64)
        v = scores[idxs].astype(np.float64)
        sd = float(np.std(v))
        z = (v - float(np.mean(v))) / sd if sd > 1e-8 else np.zeros_like(v)
        ord_desc = np.argsort(-v, kind="mergesort")
        ranks = np.empty(len(v), dtype=np.float64)
        ranks[ord_desc] = np.arange(1, len(v) + 1, dtype=np.float64)
        rr = 1.0 / (ranks + 1.0)
        rr_sd = float(np.std(rr))
        rr_z = (rr - float(np.mean(rr))) / rr_sd if rr_sd > 1e-8 else np.zeros_like(rr)
        out[idxs] = 0.55 * np.clip(z, -3.5, 3.5) + 0.45 * rr_z
    return out


def apply_strong_candidate(
    control_submission: dict[str, list[str]],
    work_dir: Path,
    bundle_dir: Path,
    *,
    mode: str = "s1",
    search_roots: list[Path] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Run S1 or S2 reranking over control_submission with strict candidate-set preservation."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = search_roots or [
        Path("/kaggle/input"),
        work_dir,
        bundle_dir,
        Path("/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"),
    ]

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf8"))
    include_dreams = bool(manifest["include_dreams"])
    include_setmlp = bool(manifest["include_setmlp"])
    feat_names = list(manifest["feature_names"])
    lin_cols = list(manifest["linear_cols"])
    fusion_w = manifest["fusion"]["mean_weights"]
    guard_tau = float(manifest["fusion"]["median_guard_tau"])

    ev_path = work_dir / "frozen_candidate_evidence.parquet"
    qs_path = work_dir / "effective_query_spectra.parquet"
    if not (ev_path.is_file() and qs_path.is_file()):
        raise FileNotFoundError(f"Missing required runtime artifacts in {work_dir}: ev={ev_path.is_file()}, qs={qs_path.is_file()}")

    ev_df = pd.read_parquet(ev_path)
    qs_df = pd.read_parquet(qs_path)

    # Build exact row table matching control_submission's exact molecules & candidate SMILES
    te = rdMolStandardize.TautomerEnumerator()
    rows = []
    for mid, cands in control_submission.items():
        for rank_idx, smi in enumerate(cands, start=1):
            mk, mw = _metric_key_and_mass(smi, te)
            rows.append(
                {
                    "molecule_id": str(mid),
                    "smiles": str(smi),
                    "metric_key": mk,
                    "exact_mass": mw,
                    "baseline_rank": rank_idx,
                    "base_score": 1.0 / (rank_idx + 1.0),
                }
            )
    cand_df = pd.DataFrame(rows)

    # Join upstream evidence by (molecule_id, metric_key) with deduplication
    ev_cols = [c for c in ["molecule_id", "metric_key", "library_max", "proxy_gl", "ice", "gl", "main_rank", "prefusion_rank", "engine2_rank", "pubchem_rank"] if c in ev_df.columns]
    ev_dedup = ev_df[ev_cols].copy()
    ev_dedup["molecule_id"] = ev_dedup["molecule_id"].astype(str)
    ev_dedup["metric_key"] = ev_dedup["metric_key"].astype(str)
    ev_dedup = ev_dedup.drop_duplicates(subset=["molecule_id", "metric_key"], keep="first")
    cand_df = cand_df.merge(ev_dedup, on=["molecule_id", "metric_key"], how="left")

    # Cross-adduct neutral mass & query spectrum counts
    nm_map = _estimate_neutral_mass_runtime(qs_df)
    cand_df["query_neutral_mass"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (float("nan"), float("nan"), 0, 0))[0])
    cand_df["query_mass_iqr_ppm"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (float("nan"), float("nan"), 0, 0))[1])
    cand_df["n_spectra"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (float("nan"), float("nan"), 0, 0))[2])
    cand_df["n_adducts"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (float("nan"), float("nan"), 0, 0))[3])
    cand_df["cand_mass_ppm"] = (cand_df["exact_mass"] - cand_df["query_neutral_mass"]) / cand_df["query_neutral_mass"].clip(lower=1.0) * 1e6
    cand_df["cand_abs_ppm_cal"] = (cand_df["cand_mass_ppm"] + 1.5).abs()

    # Unlocked FRNet (Ranks 1-25) + 12 physical frag_* features
    fr_model_p = _find_asset("fr_model.pt", roots)
    if fr_model_p is None:
        raise FileNotFoundError("Could not locate fr_model.pt (casmi26-fr3to25-clean)")
    cand_df = _score_frnet_runtime(cand_df, qs_df, fr_model_p.parent, device=device)

    # S2: DreaMS + 5-fold DreaMS-MSAlign v2
    if include_dreams:
        dreams_wt = _find_asset("embedding_model_state_dict.pt", roots)
        if dreams_wt is None:
            raise FileNotFoundError("Could not locate embedding_model_state_dict.pt (DreaMS)")
        dreams_ckpts = sorted(bundle_dir.glob("dreams_msalign_v2_fold*.pt"))
        if not dreams_ckpts:
            dreams_ckpts = sorted((bundle_dir / "dreams_v2").glob("dreams_msalign_v2_fold*.pt"))
        if not dreams_ckpts:
            raise FileNotFoundError(f"No dreams_msalign_v2_fold*.pt checkpoints found in {bundle_dir}")
        cand_df = _score_dreams_v2_runtime(cand_df, qs_df, dreams_wt.parent, dreams_ckpts, device=device)

    # Build aligned features matching exact training column order
    X_df = _build_features_runtime(cand_df, include_dreams=include_dreams)
    for col in feat_names:
        if col not in X_df.columns:
            X_df[col] = 0.0
    X = X_df[feat_names].to_numpy(dtype=np.float32)
    X_lin = X_df[lin_cols].to_numpy(dtype=np.float32)
    mids = cand_df["molecule_id"].astype(str).to_numpy()

    # 1. LightGBM LambdaRank 5-fold x 3-seed ensemble
    lgb_files = sorted(bundle_dir.glob("lgb_fold*_seed*.txt"))
    if not lgb_files:
        raise FileNotFoundError(f"No lgb_fold*_seed*.txt models found in {bundle_dir}")
    pred_lgb = np.mean([lgb.Booster(model_file=str(p)).predict(X) for p in lgb_files], axis=0)

    # 2. Regularized Linear Listwise 5-fold ensemble
    lin_cfgs = json.loads((bundle_dir / "linear_calibrators.json").read_text(encoding="utf8"))
    pred_lin = np.zeros(len(cand_df), dtype=np.float64)
    for cfg in lin_cfgs.values():
        w = np.asarray(cfg["weight"], dtype=np.float32)
        mu = np.asarray(cfg["mu"], dtype=np.float32)
        sd = np.asarray(cfg["sd"], dtype=np.float32)
        Xs = np.clip((X_lin - mu) / sd, -6.0, 6.0)
        pred_lin += (Xs @ w) / len(lin_cfgs)

    # 3. PyTorch Cross-Candidate SetMLP (S2)
    pred_mlp = np.zeros(len(cand_df), dtype=np.float64)
    if include_setmlp:
        mlp_files = sorted(bundle_dir.glob("setmlp_fold*.pt"))
        if not mlp_files:
            raise FileNotFoundError(f"No setmlp_fold*.pt models found in {bundle_dir}")
        mol_slices: dict[str, np.ndarray] = {}
        for i, m in enumerate(mids):
            mol_slices.setdefault(m, []).append(i)
        mol_slices_arr = {m: np.asarray(v, dtype=np.int64) for m, v in mol_slices.items()}
        n_nets = 0
        with torch.inference_mode():
            for mf in mlp_files:
                states = torch.load(mf, map_location=device, weights_only=False)
                for st in states:
                    Xs = np.clip((X_lin - st["mu"]) / st["sd"], -6.0, 6.0).astype(np.float32)
                    net = _CrossCandidateSetMLP(st["in_dim"], hidden=st["hidden"], dropout=st["dropout"]).to(device)
                    net.load_state_dict(st["state_dict"])
                    net.eval()
                    for idxs in mol_slices_arr.values():
                        gx = torch.as_tensor(Xs[idxs], dtype=torch.float32, device=device)
                        pred_mlp[idxs] += net(gx).cpu().numpy()
                    n_nets += 1
        pred_mlp /= max(n_nets, 1)

    # 4. H6 Rank-Matching Fusion
    base_s = cand_df["base_score"].to_numpy(dtype=np.float64)
    fused = fusion_w["base"] * _rank_match_runtime(base_s, mids)
    fused += fusion_w["lgb"] * _rank_match_runtime(pred_lgb, mids)
    fused += fusion_w["lin"] * _rank_match_runtime(pred_lin, mids)
    if include_setmlp and "setmlp" in fusion_w:
        fused += fusion_w["setmlp"] * _rank_match_runtime(pred_mlp, mids)

    assert np.isfinite(fused).all(), "Non-finite fused scores produced!"
    cand_df["fused_score"] = fused

    # 5. Build reranked submission preserving exact candidate sets + H5 Class-1 Guard
    revised: dict[str, list[str]] = {}
    events: list[dict[str, Any]] = []
    n_changed = 0
    n_r1_changed = 0
    n_c1_guarded = 0

    for mid, g in cand_df.groupby("molecule_id", sort=False):
        orig_list = list(control_submission[str(mid)])
        lib_max = float(g["library_max"].fillna(0.0).max())
        g_work = g.copy()
        guarded = lib_max >= guard_tau
        if guarded:
            n_c1_guarded += 1
            revised[str(mid)] = orig_list
            continue

        g_sorted = g_work.sort_values(["fused_score", "baseline_rank"], ascending=[False, True], kind="mergesort")
        new_list = g_sorted["smiles"].astype(str).tolist()

        # Hard invariant check per molecule
        if len(new_list) != len(orig_list) or sorted(new_list) != sorted(orig_list):
            revised[str(mid)] = orig_list
            continue

        revised[str(mid)] = new_list
        if new_list != orig_list:
            n_changed += 1
            r1_diff = new_list[0] != orig_list[0]
            if r1_diff:
                n_r1_changed += 1
            new_r1_orig_rank = int(g_sorted["baseline_rank"].iloc[0])
            events.append(
                {
                    "molecule_id": str(mid),
                    "library_max": round(lib_max, 4),
                    "class1_guarded": guarded,
                    "rank1_changed": r1_diff,
                    "promoted_from_rank": new_r1_orig_rank,
                    "old_r1_fr": round(float(g.loc[g["baseline_rank"] == 1, "fr_score"].iloc[0]), 4) if np.isfinite(g.loc[g["baseline_rank"] == 1, "fr_score"].iloc[0]) else None,
                    "new_r1_fr": round(float(g_sorted["fr_score"].iloc[0]), 4) if np.isfinite(g_sorted["fr_score"].iloc[0]) else None,
                }
            )

    report = {
        "mode": mode,
        "elapsed_s": round(time.time() - t0, 2),
        "molecules": len(revised),
        "changed_molecules": n_changed,
        "rank1_changed": n_r1_changed,
        "class1_guarded": n_c1_guarded,
        "guard_tau": guard_tau,
        "fusion_weights": fusion_w,
        "include_dreams": include_dreams,
        "include_setmlp": include_setmlp,
        "fr_valid_fraction": round(float(np.isfinite(cand_df["fr_score"]).mean()), 4),
        "events": events,
    }
    return revised, report


def audit_strong_submission(
    before: dict[str, list[str]],
    after: dict[str, list[str]],
) -> dict[str, Any]:
    """Verify strict competition & candidate-set invariants before atomic save."""
    if list(before.keys()) != list(after.keys()):
        raise RuntimeError("Molecule ID ordering mismatch!")
    for mid, b_list in before.items():
        a_list = after[mid]
        if len(a_list) != len(b_list):
            raise RuntimeError(f"Candidate count changed for {mid}: {len(b_list)} -> {len(a_list)}")
        if sorted(a_list) != sorted(b_list):
            raise RuntimeError(f"Candidate set mutated for {mid}!")
        if any((not isinstance(s, str)) or (not s.strip()) or (";" in s) for s in a_list):
            raise RuntimeError(f"Malformed SMILES in {mid}")
    payload = "\n".join(f"{m},{';'.join(after[m])}" for m in after).encode("utf8")
    return {
        "molecules": len(after),
        "exact_candidate_set_preserved": True,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
