#!/usr/bin/env python3
"""Production offline-safe runtime for Wave-3 Strong Candidates (S3-v3 & S4-v3).

Integrates:
  - 5-fold zero-NIST DreaMS-MSAlign v3 (SetPoolDreaMSNetV3, 22 adducts incl. dimers)
    + 5-fold zero-NIST DreaMS-MSAlign v2 (single-spectrum mean-pool) dual-architecture ensemble
  - Unlocked FRNet (all Top-25 + rescued upstream candidates) + 12 physical frag_*
  - Adduct/BPI-SMARTS Ionization Physics (src/adduct_physics.py)
  - Live AS355+N1 ICEBERG + GLACIER scores (ice_work/ice_out.json, gl_work/gl_out.json)
  - Two-Level Stacking:
      * Level-1: NP1500 Pure-MS2+Physics Core (trained on 1,500 real NPs, ZERO bio-prior)
      * Level-2: 3-Family Fréchet Ensemble (LGBM + Residual-SetMLP + Linear)
        + Top-K Fréchet Anchor + Tail-Lock(K+1..25) + H5 Class-1 Gate (tau=0.90)
  - Strict RDKit metric_key Dedup + Backfill + Dual-Orthogonal Top-100 Recall Rescue
  - T5 DreaMS(v2+v3)+FRNet Dual-Verified Class-3 Analog Rescue (Rank-1 locked)
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.stats import norm

RDLogger.DisableLog("rdApp.*")

# Ensure sibling modules in bundle `code/` or repo `src/` are importable
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from adduct_physics import build_adduct_physics_features, neutral_mass_from_adduct
    from metric_key_dedup import metric_key as strict_metric_key
    from upstream_recall_rescue import collect_upstream_extra_candidates, dedup_and_rescue_molecule
    from wave3_features import build_level1_np_features, build_level2_rerank_features
except ImportError:
    from src.adduct_physics import build_adduct_physics_features, neutral_mass_from_adduct
    from src.metric_key_dedup import metric_key as strict_metric_key
    from src.upstream_recall_rescue import collect_upstream_extra_candidates, dedup_and_rescue_molecule
    from src.wave3_features import build_level1_np_features, build_level2_rerank_features

ADDUCT_VOCAB_V2 = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+H-H2O]+",
    "[M+CH2O2-H]-", "[M+FA-H]-", "[M-H2O-H]-", "[M+Cl]-", "[M+K]+", "[M-2H2O+H]+", "OTHER",
]
ADDUCT_TO_ID_V2 = {a: i for i, a in enumerate(ADDUCT_VOCAB_V2)}

ADDUCT_VOCAB_V3 = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+H-H2O]+",
    "[M+CH2O2-H]-", "[M+FA-H]-", "[M-H2O-H]-", "[M+Cl]-", "[M+K]+", "[M-2H2O+H]+",
    "[2M+Na]+", "[2M+H]+", "[2M-H]-", "[2M+CH2O2-H]-", "[M+C2H4O2-H]-",
    "[M]+", "[M+2H]2+", "[M+3H]3+", "[M]-", "[2M+Na-2H]-", "OTHER",
]
ADDUCT_TO_ID_V3 = {a: i for i, a in enumerate(ADDUCT_VOCAB_V3)}

MORGAN2_BITS, MORGAN3_BITS, MACCS_BITS, PHYS_DIMS = 2048, 2048, 167, 12
STRUCT_DIM = MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS + PHYS_DIMS
AUX_FP_DIM = MORGAN2_BITS + MACCS_BITS
MASSES = dict(
    C=12.0, H=1.00782503223, N=14.00307400443, O=15.99491461957,
    S=31.9720711744, P=30.97376199842, F=18.99840316273,
    Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535,
)


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.18):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim), nn.Dropout(dropout),
            nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class _DreaMSAlignNetV2(nn.Module):
    def __init__(self, spec_dim: int = 1024, struct_dim: int = STRUCT_DIM, hidden: int = 768, proj: int = 512, dropout: float = 0.18):
        super().__init__()
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB_V2), 32)
        self.spec_in = nn.Sequential(nn.LayerNorm(spec_dim + 32 + 2), nn.Linear(spec_dim + 32 + 2, hidden))
        self.spec_blocks = nn.Sequential(_ResBlock(hidden, dropout), _ResBlock(hidden, dropout))
        self.spec_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.fp_aux_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, AUX_FP_DIM))
        self.mol_in = nn.Sequential(nn.LayerNorm(struct_dim), nn.Dropout(0.15), nn.Linear(struct_dim, hidden))
        self.mol_blocks = nn.Sequential(_ResBlock(hidden, dropout), _ResBlock(hidden, dropout))
        self.mol_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectrum(self, emb: torch.Tensor, adduct_id: torch.Tensor, mode: torch.Tensor, log_mz: torch.Tensor):
        ad = self.adduct_emb(adduct_id)
        h = self.spec_blocks(self.spec_in(torch.cat([emb, ad, mode.unsqueeze(-1), log_mz.unsqueeze(-1)], dim=-1)))
        return F.normalize(self.spec_proj(h).float(), dim=-1), self.fp_aux_head(h)

    def encode_molecule(self, struct_fp: torch.Tensor):
        return F.normalize(self.mol_proj(self.mol_blocks(self.mol_in(struct_fp))).float(), dim=-1)


class _SetPoolDreaMSNetV3(nn.Module):
    def __init__(self, spec_dim: int = 1024, struct_dim: int = STRUCT_DIM, hidden: int = 768, proj: int = 512, dropout: float = 0.18):
        super().__init__()
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB_V3), 32)
        self.spec_in = nn.Sequential(nn.LayerNorm(spec_dim + 32 + 2), nn.Linear(spec_dim + 32 + 2, hidden))
        self.spec_blocks = nn.Sequential(_ResBlock(hidden, dropout), _ResBlock(hidden, dropout))
        self.set_norm1 = nn.LayerNorm(hidden)
        self.set_attn = nn.MultiheadAttention(embed_dim=hidden, num_heads=4, dropout=dropout, batch_first=True)
        self.set_norm2 = nn.LayerNorm(hidden)
        self.set_ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.Dropout(dropout))
        self.set_res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.pool_scorer = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 4), nn.GELU(), nn.Linear(hidden // 4, 1))
        self.spec_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.fp_aux_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, AUX_FP_DIM))
        self.mol_in = nn.Sequential(nn.LayerNorm(struct_dim), nn.Dropout(0.15), nn.Linear(struct_dim, hidden))
        self.mol_blocks = nn.Sequential(_ResBlock(hidden, dropout), _ResBlock(hidden, dropout), _ResBlock(hidden, dropout))
        self.mol_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectrum_set(self, emb: torch.Tensor, adduct_id: torch.Tensor, mode: torch.Tensor, log_mz: torch.Tensor, valid_mask: torch.Tensor):
        B, K, D = emb.shape
        flat_valid = valid_mask.reshape(-1)
        h_flat = torch.zeros((B * K, self.spec_in[1].out_features), dtype=torch.float32, device=emb.device)
        if flat_valid.any():
            ad = self.adduct_emb(adduct_id.reshape(-1)[flat_valid])
            x = torch.cat(
                [emb.reshape(-1, D)[flat_valid].float(), ad.float(), mode.reshape(-1)[flat_valid].float().unsqueeze(-1), log_mz.reshape(-1)[flat_valid].float().unsqueeze(-1)],
                dim=-1,
            )
            h_flat[flat_valid] = self.spec_blocks(self.spec_in(x)).float()
        h = h_flat.view(B, K, -1)
        if K == 1:
            pooled = h[:, 0, :]
        else:
            pad_mask = ~valid_mask
            valid_f = valid_mask.unsqueeze(-1).float()
            gate = torch.tanh(self.set_res_gate.float()) * 0.5
            h_norm = self.set_norm1(h)
            attn_out, _ = self.set_attn(h_norm, h_norm, h_norm, key_padding_mask=pad_mask, need_weights=False)
            h_ctx = h + gate * (attn_out * valid_f)
            h_ctx = h_ctx + gate * (self.set_ffn(self.set_norm2(h_ctx)) * valid_f)
            scores = self.pool_scorer(h_ctx).squeeze(-1).masked_fill(pad_mask, -1e9)
            w = torch.softmax(scores, dim=-1).unsqueeze(-1)
            attn_pool = (h_ctx * w).sum(dim=1)
            mean_pool = (h * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            pooled = 0.5 * mean_pool + 0.5 * attn_pool
        return F.normalize(self.spec_proj(pooled), dim=-1), self.fp_aux_head(pooled)

    def encode_molecule(self, struct_fp: torch.Tensor):
        return F.normalize(self.mol_proj(self.mol_blocks(self.mol_in(struct_fp.float()))), dim=-1)


class _CrossCandidateSetMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32, dropout: float = 0.35):
        super().__init__()
        self.base_scale = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(), nn.Dropout(dropout))
        self.set_block = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Dropout(dropout), nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h_mean = h.mean(dim=0, keepdim=True).expand_as(h)
        h_max = h.max(dim=0, keepdim=True).values.expand_as(h)
        delta = self.set_block(torch.cat([h, h_mean, h - h_max], dim=-1)).squeeze(-1)
        return self.base_scale * x[:, 0] + 0.5 * delta


def _find_asset(filename: str, roots: list[Path], prefer: str = "") -> Path | None:
    hits = []
    for r in roots:
        if not r.exists():
            continue
        if (r / filename).is_file():
            hits.append(r / filename)
        else:
            hits.extend(Path(p) for p in glob.glob(str(r / "**" / filename), recursive=True))
    if not hits:
        return None
    hits.sort(key=lambda p: (0 if (prefer and prefer in str(p)) else 1, len(str(p))))
    return hits[0]


def _mk_mass_formula(smiles: str, te: Any) -> tuple[str, float, str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return f"RAW:{smiles}", float("nan"), ""
        Chem.RemoveStereochemistry(mol)
        mw = float(Descriptors.ExactMolWt(mol))
        fm = rdMolDescriptors.CalcMolFormula(mol)
        mk = strict_metric_key(smiles) or Chem.MolToInchiKey(te.Canonicalize(mol))[:14]
        return mk, mw, fm
    except Exception:
        return f"RAW:{smiles}", float("nan"), ""


def _formula_mass(formula: str) -> float | None:
    import re
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", str(formula))
    if not parts or "".join(a + b for a, b in parts) != str(formula) or any(a not in MASSES for a, _ in parts):
        return None
    return float(sum(MASSES[a] * int(b or 1) for a, b in parts))


def _lookup_bioprior_v3(cand_df: pd.DataFrame, roots: list[Path]) -> pd.DataFrame:
    from collections import Counter
    pool_p = _find_asset("pool_meta.parquet", roots, prefer="casmi26-v2-pool")
    ann_p = _find_asset("pubchemlite_annotations.parquet", roots, prefer="casmi26-pubchem-popularity-prior")
    priors: dict[str, tuple[float, float, float, int, int]] = {}
    wanted = set(cand_df["metric_key"].astype(str)) - {""}
    if pool_p is not None and ann_p is not None and (ann_p.parent / "pool_lsid.npy").is_file():
        cols = ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]
        pool = pd.read_parquet(pool_p, columns=["key"])
        mask = pool["key"].isin(wanted).to_numpy()
        ix = np.flatnonzero(mask)
        nums = []
        for c in cols:
            fp_npy = ann_p.parent / f"pool_{c}.npy"
            nums.append(np.load(fp_npy, mmap_mode="r")[ix] if fp_npy.is_file() else np.zeros(len(ix), dtype=np.float32))
        for k, *vals in zip(pool["key"].to_numpy()[mask], *nums):
            priors[str(k)] = (float(vals[0]), float(vals[1]), float(vals[2]), int(vals[3]), int(vals[4]))
        lite = pd.read_parquet(ann_p, columns=["ik14", *cols])
        for k, *vals in lite[lite["ik14"].isin(wanted)].itertuples(index=False, name=None):
            ks = str(k)
            old = priors.get(ks, (0.0, 0.0, 0.0, 0, 0))
            priors[ks] = (
                max(old[0], float(vals[0])), max(old[1], float(vals[1])), max(old[2], float(vals[2])),
                int(old[3]) | int(vals[3]), int(old[4]) | int(vals[4]),
            )

    out = cand_df.copy()
    n = len(out)
    arrs = {k: np.zeros(n, dtype=np.float32) for k in (
        "bio_citation", "bio_origin", "bio_substances", "bio_breadth", "bio_docs",
        "bio_agreement", "bio_mass_score", "bio_formula_consensus", "bio_overlay_signal",
    )}
    for _, g in out.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        fms = g["formula"].fillna("").astype(str).tolist()
        neutral = float(g["query_neutral_mass"].iloc[0]) if np.isfinite(g["query_neutral_mass"].iloc[0]) else float("nan")
        f_cnt: Counter = Counter()
        for rank_i, fm in enumerate(fms[:10]):
            if fm:
                f_cnt[fm] += 1.0 / math.sqrt(1.0 + rank_i)
        f_tot = sum(f_cnt.values())
        for loc_i, r_idx in enumerate(idxs):
            mk = str(out.at[r_idx, "metric_key"])
            fm = fms[loc_i]
            lsid, lpmid, lotus, npf, src = priors.get(mk, (0.0, 0.0, 0.0, 0, 0))
            cit = min(1.0, lpmid / 3.0)
            ori = min(1.0, math.log1p(max(lotus, 0.0)) / 2.0)
            sub = min(1.0, lsid / 5.0)
            brd = min(1.0, int(src).bit_count() / 4.0)
            doc = 0.46 * cit + 0.31 * ori + 0.13 * sub + 0.10 * brd
            agr = min(cit, max(ori, 0.65 * bool(npf)))
            fm_m = _formula_mass(fm)
            ms = math.exp(-0.5 * ((abs(fm_m - neutral) / neutral * 1e6) / 5.0) ** 2) if (math.isfinite(neutral) and neutral > 0 and fm_m) else 0.5
            fc = (f_cnt[fm] / f_tot) if (f_tot > 0 and fm) else 0.0
            arrs["bio_citation"][r_idx], arrs["bio_origin"][r_idx] = cit, ori
            arrs["bio_substances"][r_idx], arrs["bio_breadth"][r_idx] = sub, brd
            arrs["bio_docs"][r_idx], arrs["bio_agreement"][r_idx] = doc, agr
            arrs["bio_mass_score"][r_idx], arrs["bio_formula_consensus"][r_idx] = ms, fc
            arrs["bio_overlay_signal"][r_idx] = 0.75 * ms + 0.50 * fc + 1.10 * doc
    for k, v in arrs.items():
        out[k] = v
    return out


def _estimate_nm_v3(spec_df: pd.DataFrame) -> dict[str, tuple[float, float, int, int]]:
    out: dict[str, tuple[float, float, int, int]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        masses, adducts = [], set()
        for row in g.itertuples(index=False):
            ad = str(getattr(row, "adduct", ""))
            adducts.add(ad)
            nm = neutral_mass_from_adduct(float(getattr(row, "precursor_mz", float("nan"))), ad)
            if math.isfinite(nm) and nm > 0:
                masses.append(nm)
        if masses:
            arr = np.asarray(masses, dtype=float)
            med = float(np.median(arr))
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) > 1 else 0.0
            out[str(mid)] = (med, (iqr / max(med, 1.0)) * 1e6, len(g), len(adducts))
        else:
            out[str(mid)] = (float("nan"), float("nan"), len(g), len(adducts))
    return out


def _build_spec_dict(spec_df: pd.DataFrame) -> dict[str, list[dict]]:
    spec_by_mid: dict[str, list[dict]] = {}
    for mid, g in spec_df.groupby("molecule_id", sort=False):
        lst = []
        for row in g.itertuples(index=False):
            mode_str = str(getattr(row, "ionization_mode", "positive")).lower()
            lst.append(dict(mz=row.ms2_mzs, it=row.ms2_normalized_intensities, adduct=str(row.adduct), mode=-1 if "neg" in mode_str else 1, prec=float(row.precursor_mz)))
        spec_by_mid[str(mid)] = lst
    return spec_by_mid


def _score_fr_smiles_batch(fragfeat: Any, fr_model: Any, slist: list[dict], smiles_list: list[str], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    n = len(smiles_list)
    fr_out = np.full(n, np.nan, dtype=np.float32)
    glob_out = np.full((n, len(fragfeat.GLOB_NAMES)), np.nan, dtype=np.float32)
    if not slist:
        return fr_out, glob_out
    spec = fragfeat.merge_spectra(slist)
    if spec is None or len(spec["mz"]) < 3:
        return fr_out, glob_out
    qtab = fragfeat.query_table(spec)
    feats = [fragfeat.featurize(spec, qtab, str(s)) for s in smiles_list]
    valid_pos = [k for k, f in enumerate(feats) if f is not None]
    if not valid_pos:
        return fr_out, glob_out
    vf = [feats[k] for k in valid_pos]
    for k, f in zip(valid_pos, vf):
        glob_out[k] = f["glob_x"]
    nn_ = np.array([len(f["node_cat"]) for f in vf], dtype=np.int64)
    nshift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
    P = max(len(f["peak_x"]) for f in vf)
    px = np.zeros((len(vf), P, 7), dtype=np.float32)
    pm = np.zeros((len(vf), P), dtype=bool)
    for j, f in enumerate(vf):
        lp = len(f["peak_x"])
        px[j, :lp], pm[j, :lp] = f["peak_x"], True
    batch = dict(
        node_cat=torch.as_tensor(np.concatenate([f["node_cat"] for f in vf]), dtype=torch.long, device=device),
        node_x=torch.as_tensor(np.concatenate([f["node_x"] for f in vf]), dtype=torch.float32, device=device),
        edge=torch.as_tensor(np.concatenate([f["edge"].astype(np.int64) + s for f, s in zip(vf, nshift)]), dtype=torch.long, device=device),
        edge_cat=torch.as_tensor(np.concatenate([f["edge_cat"] for f in vf]), dtype=torch.long, device=device),
        edge_x=torch.as_tensor(np.concatenate([f["edge_x"] for f in vf]), dtype=torch.float32, device=device),
        peak_x=torch.as_tensor(px, dtype=torch.float32, device=device),
        peak_mask=torch.as_tensor(pm, dtype=torch.bool, device=device),
        glob_x=torch.as_tensor(np.stack([f["glob_x"] for f in vf]), dtype=torch.float32, device=device),
        graph=torch.as_tensor(np.repeat(np.arange(len(vf), dtype=np.int64), nn_), dtype=torch.long, device=device),
        n_graphs=len(vf),
    )
    with torch.inference_mode():
        preds = fr_model(batch).detach().cpu().numpy().astype(np.float32)
    for k, v in zip(valid_pos, preds):
        fr_out[k] = v
    return fr_out, glob_out


def _featurize_smiles_rt(smiles_list: list[str]) -> np.ndarray:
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
        out[i, :MORGAN2_BITS] = np.log1p(mgen2.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        out[i, MORGAN2_BITS : MORGAN2_BITS + MORGAN3_BITS] = np.log1p(mgen3.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        on_bits = list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())
        if on_bits:
            out[i, MORGAN2_BITS + MORGAN3_BITS + np.asarray(on_bits, dtype=np.int64)] = 1.0
        mw = float(Descriptors.ExactMolWt(mol))
        nh = max(mol.GetNumHeavyAtoms(), 1)
        phys = np.array([
            math.log1p(mw) / 8.0, nh / 60.0, Descriptors.FractionCSP3(mol),
            Descriptors.RingCount(mol) / 10.0, Descriptors.NumAromaticRings(mol) / 6.0,
            Descriptors.NumAliphaticRings(mol) / 6.0, Descriptors.NumHDonors(mol) / 10.0,
            Descriptors.NumHAcceptors(mol) / 15.0, Descriptors.TPSA(mol) / 200.0,
            Descriptors.MolLogP(mol) / 8.0, Descriptors.NumRotatableBonds(mol) / 15.0,
            sum(1 for a in mol.GetAtoms() if a.GetSymbol() not in ("C", "H")) / nh,
        ], dtype=np.float32)
        out[i, MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS :] = np.clip(phys, -5.0, 5.0)
    return out


def _extract_dreams_backbone_embeddings(spec_df: pd.DataFrame, roots: list[Path], device: torch.device) -> np.ndarray:
    d_wt = _find_asset("embedding_model_state_dict.pt", roots, prefer="hengck23-dreams")
    if d_wt is None:
        raise FileNotFoundError("Could not locate DreaMS embedding_model_state_dict.pt")
    if str(d_wt.parent) not in sys.path:
        sys.path.insert(0, str(d_wt.parent))
    import dreams_minimal_model as dmm  # type: ignore

    dmm_model = dmm.load_model(str(d_wt), device=str(device))
    xs = [
        dmm.preprocess_spectrum(
            np.asarray(r.ms2_mzs, dtype=np.float32),
            np.asarray(r.ms2_normalized_intensities, dtype=np.float32),
            float(r.precursor_mz),
        )
        for r in spec_df.itertuples(index=False)
    ]
    x_arr = np.stack(xs, axis=0)
    # ALWAYS pure float32 (no float16 autocast -> zero NaN risk!)
    embs = np.concatenate(
        [dmm.embed_preprocessed(dmm_model, x_arr[i : i + 256]) for i in range(0, len(x_arr), 256)],
        axis=0,
    ).astype(np.float32)
    assert np.isfinite(embs).all(), "Non-finite DreaMS backbone embeddings!"
    del dmm_model
    return embs


def _load_dreams_v2_v3_pack(
    spec_df: pd.DataFrame,
    spec_embs: np.ndarray,
    shared_dreams_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Encode all query molecules ONCE with 5-fold DreaMS v2 AND 5-fold DreaMS v3."""
    mids = spec_df["molecule_id"].astype(str).to_numpy()
    adducts = spec_df["adduct"].astype(str).to_numpy()
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in spec_df["ionization_mode"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(spec_df["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)

    # 1. DreaMS v2 (5 folds)
    ad_v2 = np.array([ADDUCT_TO_ID_V2.get(a, ADDUCT_TO_ID_V2["OTHER"]) for a in adducts], dtype=np.int64)
    v2_models, v2_mq, v2_mqfp = [], [], []
    for ckpt_p in sorted(shared_dreams_dir.glob("dreams_msalign_v2_fold*.pt")):
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        net = _DreaMSAlignNetV2().to(device).eval()
        net.load_state_dict(ck["state_dict"])
        qz_p, qfp_p = [], []
        with torch.inference_mode():
            for i in range(0, len(spec_embs), 512):
                z, fpl = net.encode_spectrum(
                    torch.as_tensor(spec_embs[i : i + 512], device=device),
                    torch.as_tensor(ad_v2[i : i + 512], device=device),
                    torch.as_tensor(modes[i : i + 512], device=device),
                    torch.as_tensor(lmz[i : i + 512], device=device),
                )
                qz_p.append(z.cpu().numpy())
                qfp_p.append(torch.sigmoid(fpl.float()).cpu().numpy())
        qz_all, qfp_all = np.concatenate(qz_p, axis=0), np.concatenate(qfp_p, axis=0)
        mq, mqfp = {}, {}
        for mid in np.unique(mids):
            msk = mids == mid
            v = qz_all[msk].mean(axis=0)
            mq[str(mid)] = v / max(float(np.linalg.norm(v)), 1e-8)
            mqfp[str(mid)] = np.clip(qfp_all[msk].mean(axis=0), 1e-5, 1.0 - 1e-5)
        v2_models.append(net)
        v2_mq.append(mq)
        v2_mqfp.append(mqfp)

    # 2. DreaMS v3 (5 folds, Multi-Spectrum Set-Attention!)
    ad_v3 = np.array([ADDUCT_TO_ID_V3.get(a, ADDUCT_TO_ID_V3["OTHER"]) for a in adducts], dtype=np.int64)
    uniq_ids = list(dict.fromkeys(mids.tolist()))
    id_to_rows: dict[str, list[int]] = {u: [] for u in uniq_ids}
    for idx, m in enumerate(mids):
        id_to_rows[m].append(idx)
    max_k = min(16, max(len(v) for v in id_to_rows.values()))
    N = len(uniq_ids)
    p_emb = np.zeros((N, max_k, spec_embs.shape[1]), dtype=np.float32)
    p_ad = np.zeros((N, max_k), dtype=np.int64)
    p_md = np.zeros((N, max_k), dtype=np.float32)
    p_mz = np.zeros((N, max_k), dtype=np.float32)
    p_mask = np.zeros((N, max_k), dtype=bool)
    for i, u in enumerate(uniq_ids):
        rows = id_to_rows[u][:max_k]
        L = len(rows)
        p_emb[i, :L], p_ad[i, :L], p_md[i, :L], p_mz[i, :L], p_mask[i, :L] = spec_embs[rows], ad_v3[rows], modes[rows], lmz[rows], True

    v3_models, v3_mq, v3_mqfp = [], [], []
    for ckpt_p in sorted(shared_dreams_dir.glob("dreams_msalign_v3_fold*.pt")):
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        net = _SetPoolDreaMSNetV3().to(device).eval()
        net.load_state_dict(ck["state_dict"])
        qz_p, qfp_p = [], []
        with torch.inference_mode():
            for i in range(0, N, 256):
                z, fpl = net.encode_spectrum_set(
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
        v3_models.append(net)
        v3_mq.append({u: Q[i] for i, u in enumerate(uniq_ids)})
        v3_mqfp.append({u: QFP[i] for i, u in enumerate(uniq_ids)})

    return {
        "v2_models": v2_models, "v2_mq": v2_mq, "v2_mqfp": v2_mqfp,
        "v3_models": v3_models, "v3_mq": v3_mq, "v3_mqfp": v3_mqfp,
    }


def _score_smiles_with_dreams_pack(
    mids_col: list[str],
    smiles_col: list[str],
    pack: dict[str, Any],
    device: torch.device,
) -> dict[str, np.ndarray]:
    """Batch-encode unique SMILES ONCE and score with both 5-fold DreaMS v2 and 5-fold DreaMS v3."""
    u_smi = list(dict.fromkeys(smiles_col))
    u_fp = _featurize_smiles_rt(u_smi)
    u_fp_t = torch.as_tensor(u_fp, dtype=torch.float32, device=device)
    u_bin = np.concatenate(
        [
            (u_fp[:, :MORGAN2_BITS] > 0).astype(np.float32),
            (u_fp[:, MORGAN2_BITS + MORGAN3_BITS : MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS] > 0).astype(np.float32),
        ],
        axis=1,
    )
    smi_to_i = {s: i for i, s in enumerate(u_smi)}
    row_si = np.array([smi_to_i[s] for s in smiles_col], dtype=np.int64)
    n = len(smiles_col)

    def _run_family(models: list[nn.Module], mqs: list[dict], mqfps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
        cos_a = np.zeros(n, dtype=np.float64)
        fp_a = np.zeros(n, dtype=np.float64)
        if not models:
            return cos_a.astype(np.float32), fp_a.astype(np.float32)
        for net, mq, mqfp in zip(models, mqs, mqfps):
            cz_p = []
            with torch.inference_mode():
                for i in range(0, len(u_fp_t), 1024):
                    cz_p.append(net.encode_molecule(u_fp_t[i : i + 1024]).cpu().numpy())
            CZ = np.concatenate(cz_p, axis=0)
            for idx, (mid, si) in enumerate(zip(mids_col, row_si)):
                q = mq.get(mid)
                if q is not None:
                    cos_a[idx] += float(np.dot(q, CZ[si]))
                    p, y = mqfp[mid], u_bin[si]
                    inter = float(np.dot(p, y))
                    fp_a[idx] += inter / max(float(p.sum() + y.sum() - inter), 1e-6)
        cos_a /= float(len(models))
        fp_a /= float(len(models))
        return cos_a.astype(np.float32), fp_a.astype(np.float32)

    v2_cos, v2_fp = _run_family(pack["v2_models"], pack["v2_mq"], pack["v2_mqfp"])
    v3_cos, v3_fp = _run_family(pack["v3_models"], pack["v3_mq"], pack["v3_mqfp"])
    return {"dreams_v2_cos": v2_cos, "dreams_v2_fp": v2_fp, "dreams_v3_cos": v3_cos, "dreams_v3_fp": v3_fp}


def _exact_quantile_rank_match(scores: np.ndarray, mids: np.ndarray, baseline_ranks: np.ndarray) -> np.ndarray:
    out = np.zeros(len(scores), dtype=np.float64)
    start = 0
    while start < len(mids):
        end = start + 1
        while end < len(mids) and mids[end] == mids[start]:
            end += 1
        loc = np.arange(start, end)
        n = len(loc)
        if n > 1:
            order = np.lexsort((baseline_ranks[loc], -scores[loc]))
            out[loc[order]] = norm.ppf((np.arange(n, dtype=np.float64) + 0.5) / n)[::-1]
        start = end
    return out


def _frechet_blend(channel_map: dict[str, np.ndarray], mids: np.ndarray, br: np.ndarray, weights: list[float]) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    M = np.column_stack([_exact_quantile_rank_match(v, mids, br) for v in channel_map.values()])
    out = np.zeros(len(mids), dtype=np.float64)
    start = 0
    while start < len(mids):
        end = start + 1
        while end < len(mids) and mids[end] == mids[start]:
            end += 1
        G = M[start:end]
        if len(G) <= 1:
            out[start:end] = 0.0
        else:
            X = G.T
            norms = np.linalg.norm(X, axis=1, keepdims=True)
            valid = (norms[:, 0] > 1e-8) & (w > 0)
            if not valid.any():
                out[start:end] = 0.0
            else:
                U = X[valid] / norms[valid]
                wv = w[valid] / w[valid].sum()
                mu = (wv[:, None] * U).sum(axis=0)
                mu = mu / max(float(np.linalg.norm(mu)), 1e-8)
                for _ in range(5):
                    dots = np.clip(U @ mu, -1.0, 1.0)
                    thetas = np.arccos(dots)
                    sins = np.sin(thetas)
                    scales = np.where(sins > 1e-6, thetas / np.where(sins > 1e-6, sins, 1.0), 1.0)
                    tangent = (wv * scales)[:, None] * (U - dots[:, None] * mu[None, :])
                    step = tangent.sum(axis=0)
                    sn = float(np.linalg.norm(step))
                    if sn < 1e-6:
                        break
                    mu = math.cos(sn) * mu + math.sin(sn) * (step / sn)
                    mu = mu / max(float(np.linalg.norm(mu)), 1e-8)
                out[start:end] = mu
        start = end
    return out


def _apply_top_k_tail_lock_rt(df: pd.DataFrame, raw_score: np.ndarray, *, base_weight: float, top_k: int, guard_tau: float) -> np.ndarray:
    mids = df["molecule_id"].astype(str).to_numpy()
    br = df["baseline_rank"].to_numpy(dtype=np.float64)
    base_s = df["base_score"].to_numpy(dtype=np.float64)
    lib_max = df["library_max"].fillna(0.0).to_numpy(dtype=np.float64)
    blended = _frechet_blend({"base": base_s, "model": raw_score}, mids, br, [base_weight, 1.0 - base_weight])
    out = np.zeros(len(df), dtype=np.float64)
    start = 0
    while start < len(mids):
        end = start + 1
        while end < len(mids) and mids[end] == mids[start]:
            end += 1
        loc = np.arange(start, end)
        if float(lib_max[loc[0]]) >= guard_tau:
            out[loc] = base_s[loc]
        else:
            loc_br = br[loc]
            hm = loc_br <= float(top_k)
            sc = np.empty(len(loc), dtype=np.float64)
            if hm.any():
                hv = blended[loc[hm]]
                hmin, hmax = float(hv.min()), float(hv.max())
                sc[hm] = 2.0 + 2.0 * ((hv - hmin) / max(hmax - hmin, 1e-6))
            if (~hm).any():
                sc[~hm] = 1.0 / np.maximum(loc_br[~hm], 1.0)
            out[loc] = sc
        start = end
    return out


def _load_query_spectra(work_dir: Path, roots: list[Path]) -> pd.DataFrame:
    eff = work_dir / "effective_query_spectra.parquet"
    if eff.is_file():
        return pd.read_parquet(eff)
    hits = []
    for r in roots:
        if not r.exists():
            continue
        hits.extend(
            p for p in r.rglob("test.parquet")
            if "sample_submission" not in str(p) and "catalogue_replay" not in str(p)
        )
    if not hits:
        raise FileNotFoundError("Could not locate effective_query_spectra.parquet or test.parquet")
    hits.sort(key=lambda p: len(str(p)))
    return pd.read_parquet(hits[0])


def _load_json_dict(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def apply_strong_candidate_v3(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    bundle_root: Path,
    *,
    subdir: str = "s3_v3",
    mode: str = "s3_v3_super0521_dreams",
    live_rescue: bool = False,
    search_roots: list[Path] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = search_roots or [
        Path("/kaggle/input"),
        work_dir,
        bundle_root,
        Path("/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"),
    ]
    cand_dir = bundle_root / subdir
    l1_dir = bundle_root / "l1_np_core"
    dreams_dir = bundle_root / "dreams_shared"
    manifest = json.loads((cand_dir / "manifest.json").read_text(encoding="utf8"))
    l1_manifest = json.loads((l1_dir / "l1_manifest.json").read_text(encoding="utf8"))
    inc_bio = bool(manifest["include_gated_bio"])
    tl_cfg = manifest["tail_lock_cfg"]
    guard_tau = float(tl_cfg["guard_tau"])

    # 1. Load query spectra + live evidence + live AS355+N1 ICE/GL json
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
        an_direct = float(analog_json[mid_s].get("direct", 0.0)) if isinstance(analog_json.get(mid_s), dict) else float("nan")
        for rk, smi in enumerate(cands[:25], start=1):
            mk, mw, fm = _mk_mass_formula(smi, te)
            iv = ice_m.get(smi, ice_m.get(mk, np.nan))
            gv = gl_m.get(smi, gl_m.get(mk, np.nan))
            rows.append(
                dict(
                    molecule_id=mid_s, smiles=str(smi), metric_key=mk, exact_mass=mw, formula=fm,
                    baseline_rank=rk, base_score=1.0 / (rk + 1.0),
                    live_ice=float(iv) if (iv is not None and math.isfinite(float(iv))) else float("nan"),
                    live_gl=float(gv) if (gv is not None and math.isfinite(float(gv))) else float("nan"),
                    an_direct=an_direct,
                )
            )
    cand_df = pd.DataFrame(rows)

    if len(ev_df) > 0:
        ev_cols = [c for c in ["molecule_id", "metric_key", "library_max", "proxy_gl", "ice", "gl"] if c in ev_df.columns]
        ev_dedup = ev_df[ev_cols].copy()
        ev_dedup["molecule_id"] = ev_dedup["molecule_id"].astype(str)
        ev_dedup["metric_key"] = ev_dedup["metric_key"].astype(str)
        ev_dedup = ev_dedup.drop_duplicates(subset=["molecule_id", "metric_key"], keep="first")
        cand_df = cand_df.merge(ev_dedup, on=["molecule_id", "metric_key"], how="left")
    for c in ("library_max", "proxy_gl", "ice", "gl"):
        if c not in cand_df.columns:
            cand_df[c] = np.nan
    # Prefer live AS355+N1 ICE/GL whenever present!
    cand_df["ice"] = cand_df["live_ice"].combine_first(cand_df["ice"]).astype(np.float32)
    cand_df["gl"] = cand_df["live_gl"].combine_first(cand_df["gl"]).astype(np.float32)
    cand_df["library_max"] = cand_df["library_max"].combine_first(cand_df["an_direct"]).fillna(0.0).astype(np.float32)
    cand_df["proxy_gl"] = cand_df["proxy_gl"].fillna(0.0).astype(np.float32)

    # 2. Neutral mass + Adduct/BPI-SMARTS Ionization Physics
    nm_map = _estimate_nm_v3(qs_df)
    cand_df["query_neutral_mass"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (np.nan, np.nan, 0, 0))[0]).astype(np.float32)
    cand_df["query_mass_iqr_ppm"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (np.nan, np.nan, 0, 0))[1]).astype(np.float32)
    cand_df["cand_mass_ppm"] = (
        (cand_df["exact_mass"] - cand_df["query_neutral_mass"]) / cand_df["query_neutral_mass"].clip(lower=1.0) * 1e6
    ).astype(np.float32)
    cand_df["cand_abs_ppm_cal"] = (cand_df["cand_mass_ppm"] + 1.5).abs().astype(np.float32)
    ap_df = build_adduct_physics_features(cand_df, qs_df)
    cand_df = pd.concat([cand_df, ap_df], axis=1)

    # 3. Unlocked FRNet + 12 physical frag_* (exact loader matching taeyangg4-casmi26-fr3to25-clean)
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
    spec_by_mid = _build_spec_dict(qs_df)

    fr_scores = np.full(len(cand_df), np.nan, dtype=np.float32)
    glob_mat = np.full((len(cand_df), len(fragfeat.GLOB_NAMES)), np.nan, dtype=np.float32)
    for mid, g in cand_df.groupby("molecule_id", sort=False):
        idxs = g.index.to_numpy()
        fs, gm = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid.get(str(mid), []), g["smiles"].astype(str).tolist(), device)
        fr_scores[idxs] = fs
        glob_mat[idxs] = gm
    cand_df["fr_score"] = fr_scores
    for gi, gn in enumerate(fragfeat.GLOB_NAMES):
        cand_df[f"frag_{gn}"] = glob_mat[:, gi]

    # 4. 5-Fold DreaMS-MSAlign v2 + 5-Fold DreaMS-MSAlign v3 (single DreaMS backbone forward pass!)
    spec_embs = _extract_dreams_backbone_embeddings(qs_df, roots, device)
    dreams_pack = _load_dreams_v2_v3_pack(qs_df, spec_embs, dreams_dir, device)
    dr_res = _score_smiles_with_dreams_pack(cand_df["molecule_id"].astype(str).tolist(), cand_df["smiles"].astype(str).tolist(), dreams_pack, device)
    for k, v in dr_res.items():
        cand_df[k] = v

    # 5. Bio-prior ONLY for S3-v3 (NEVER loaded or touched for S4-v3!)
    if inc_bio:
        cand_df = _lookup_bioprior_v3(cand_df, roots)

    # 6. Level-1 NP1500 Pure-MS2+Physics Core inference (15 LGBM boosters + 5 Linear models)
    X_l1_df, l1_feats, _ = build_level1_np_features(cand_df)
    assert l1_feats == l1_manifest["feature_names"], "L1 feature parity mismatch!"
    X_l1 = X_l1_df.to_numpy(dtype=np.float32)
    X_l1_lin = X_l1_df[l1_manifest["lin_cols"]].to_numpy(dtype=np.float32)

    l1_lgb_p = np.mean([lgb.Booster(model_file=str(l1_dir / fn)).predict(X_l1) for fn in l1_manifest["lgb_files"]], axis=0)
    l1_lin_p = np.zeros(len(cand_df), dtype=np.float64)
    for lc in l1_manifest["lin_models"]:
        mu, sd, wt = np.asarray(lc["mu"], np.float32), np.asarray(lc["sd"], np.float32), np.asarray(lc["weight"], np.float32)
        sd = np.where(sd < 1e-6, 1.0, sd)
        l1_lin_p += ((np.nan_to_num(X_l1_lin, nan=0.0) - mu) / sd) @ wt / len(l1_manifest["lin_models"])

    g_s = cand_df["molecule_id"].astype(str)
    s1, s2 = pd.Series(l1_lgb_p), pd.Series(l1_lin_p)
    z1 = ((s1 - s1.groupby(g_s).transform("mean")) / s1.groupby(g_s).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
    z2 = ((s2 - s2.groupby(g_s).transform("mean")) / s2.groupby(g_s).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
    cand_df["np_ms2_lgb"] = l1_lgb_p.astype(np.float32)
    cand_df["np_ms2_lin"] = l1_lin_p.astype(np.float32)
    cand_df["np_ms2_core"] = (0.70 * z1 + 0.30 * z2).to_numpy(dtype=np.float32)

    # 7. Level-2 3-Family Fréchet Inference (LGBM + Residual-SetMLP + Linear) + Top-K Tail-Lock
    X_l2_df, l2_feats, _ = build_level2_rerank_features(cand_df, include_gated_bio=inc_bio, class1_tau=guard_tau)
    assert l2_feats == manifest["feature_names"], "L2 feature parity mismatch!"
    X_l2 = X_l2_df.to_numpy(dtype=np.float32)
    X_l2_lin = X_l2_df[manifest["lin_cols"]].to_numpy(dtype=np.float32)

    lgb_files = sorted(cand_dir.glob("lgb_fold*_seed*.txt"))
    l2_lgb = np.mean([lgb.Booster(model_file=str(p)).predict(X_l2) for p in lgb_files], axis=0)

    l2_lin = np.zeros(len(cand_df), dtype=np.float64)
    lin_models = manifest["lin_models"]
    for lc in lin_models.values():
        mu, sd, wt = np.asarray(lc["mu"], np.float32), np.asarray(lc["sd"], np.float32), np.asarray(lc["weight"], np.float32)
        sd = np.where(sd < 1e-6, 1.0, sd)
        l2_lin += ((np.nan_to_num(X_l2_lin, nan=0.0) - mu) / sd) @ wt / len(lin_models)

    l2_mlp = np.zeros(len(cand_df), dtype=np.float64)
    mlp_files = sorted(cand_dir.glob("setmlp_fold*.pt"))
    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    for mp in mlp_files:
        states = torch.load(mp, map_location="cpu", weights_only=False)
        fold_acc = np.zeros(len(cand_df), dtype=np.float64)
        for st in states:
            sd = np.where(st["sd"] < 1e-6, 1.0, st["sd"])
            Xs = (np.nan_to_num(X_l2_lin, nan=0.0) - st["mu"]) / sd
            net = _CrossCandidateSetMLP(st["in_dim"], hidden=st["hidden"], dropout=st["dropout"]).eval()
            net.load_state_dict(st["state_dict"])
            with torch.inference_mode():
                start = 0
                while start < len(mids_arr):
                    end = start + 1
                    while end < len(mids_arr) and mids_arr[end] == mids_arr[start]:
                        end += 1
                    fold_acc[start:end] += net(torch.as_tensor(Xs[start:end], dtype=torch.float32)).numpy() / len(states)
                    start = end
        l2_mlp += fold_acc / len(mlp_files)

    fw = manifest["fam_weights"]
    br_arr = cand_df["baseline_rank"].to_numpy(dtype=np.float64)
    raw_3fam = _frechet_blend(
        {"lgb": l2_lgb, "setmlp": l2_mlp, "lin": l2_lin},
        mids_arr,
        br_arr,
        [fw["lgb"], fw["setmlp"], fw["lin"]],
    )
    final_scores = _apply_top_k_tail_lock_rt(
        cand_df,
        raw_3fam,
        base_weight=float(tl_cfg["base_weight"]),
        top_k=int(tl_cfg["top_k"]),
        guard_tau=guard_tau,
    )
    cand_df["final_score"] = final_scores

    # Build reranked submission
    revised: dict[str, list[str]] = {}
    lib_max_by_mid: dict[str, float] = {}
    top25_dreams_by_mid: dict[str, np.ndarray] = {}
    top25_fr_by_mid: dict[str, np.ndarray] = {}
    changed_mols = 0
    r1_changed = 0
    c1_guarded = 0

    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        lm = float(g["library_max"].iloc[0])
        lib_max_by_mid[mid_s] = lm
        orig = g["smiles"].astype(str).tolist()
        if lm >= guard_tau or len(orig) < 2:
            if lm >= guard_tau and len(orig) >= 2:
                c1_guarded += 1
            revised[mid_s] = orig
            top25_dreams_by_mid[mid_s] = (0.65 * g["dreams_v3_cos"].to_numpy() + 0.35 * g["dreams_v2_cos"].to_numpy())
            top25_fr_by_mid[mid_s] = g["fr_score"].to_numpy()
            continue
        order = np.lexsort((g["baseline_rank"].to_numpy(dtype=np.float64), -g["final_score"].to_numpy(dtype=np.float64)))
        new_list = [orig[i] for i in order]
        revised[mid_s] = new_list
        top25_dreams_by_mid[mid_s] = (0.65 * g["dreams_v3_cos"].to_numpy()[order] + 0.35 * g["dreams_v2_cos"].to_numpy()[order])
        top25_fr_by_mid[mid_s] = g["fr_score"].to_numpy()[order]
        if new_list != orig:
            changed_mols += 1
            if new_list[0] != orig[0]:
                r1_changed += 1

    # 8. Strict RDKit metric_key Dedup + Backfill + Dual-Orthogonal Top-100 Upstream Recall Rescue
    rescue_audit = {"dups_removed": 0, "backfilled": 0, "rescued": 0, "mols_with_extras": 0, "extra_scored": 0}
    extras_by_mid = collect_upstream_extra_candidates(work_dir, revised, strict_metric_key, max_extra_per_mol=20)
    # Score extra candidates in one fast batch with DreaMS v2+v3 + FRNet
    ex_mids, ex_smis, ex_refs = [], [], []
    for mid_s, recs in extras_by_mid.items():
        if lib_max_by_mid.get(mid_s, 0.0) >= guard_tau:
            continue
        for r in recs:
            ex_mids.append(mid_s)
            ex_smis.append(r["smiles"])
            ex_refs.append(r)

    if ex_smis:
        rescue_audit["mols_with_extras"] = len(set(ex_mids))
        rescue_audit["extra_scored"] = len(ex_smis)
        ex_dr = _score_smiles_with_dreams_pack(ex_mids, ex_smis, dreams_pack, device)
        ex_dreams_comb = 0.65 * ex_dr["dreams_v3_cos"] + 0.35 * ex_dr["dreams_v2_cos"]
        # Group extra FRNet scoring by molecule
        ex_idx_by_mid: dict[str, list[int]] = {}
        for idx, m in enumerate(ex_mids):
            ex_idx_by_mid.setdefault(m, []).append(idx)
        ex_fr = np.full(len(ex_smis), np.nan, dtype=np.float32)
        for m, idxs in ex_idx_by_mid.items():
            fs, _ = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid.get(m, []), [ex_smis[i] for i in idxs], device)
            for i, fv in zip(idxs, fs):
                ex_fr[i] = fv
        for idx, r in enumerate(ex_refs):
            m = ex_mids[idx]
            nm = nm_map.get(m, (float("nan"),))[0]
            _, mw, _ = _mk_mass_formula(r["smiles"], te)
            ppm = abs(mw - nm) / nm * 1e6 if (math.isfinite(nm) and nm > 0 and math.isfinite(mw)) else float("nan")
            r["dreams_score"] = float(ex_dreams_comb[idx])
            r["fr_score"] = float(ex_fr[idx])
            r["abs_ppm"] = float(ppm)

    for mid_s in list(revised.keys()):
        out_list, ma = dedup_and_rescue_molecule(
            revised[mid_s],
            top25_dreams_by_mid.get(mid_s, np.array([])),
            top25_fr_by_mid.get(mid_s, np.array([])),
            extras_by_mid.get(mid_s, []),
            strict_metric_key,
            library_max=lib_max_by_mid.get(mid_s, 0.0),
            top_k=25,
            enable_novel_rescue=bool(live_rescue),
        )
        revised[mid_s] = out_list
        rescue_audit["dups_removed"] += ma["dups_removed"]
        rescue_audit["backfilled"] += ma["backfilled"]
        rescue_audit["rescued"] += ma["rescued"]

    report = {
        "version": "v3",
        "mode": mode,
        "subdir": subdir,
        "include_gated_bio": inc_bio,
        "molecules": len(revised),
        "changed_molecules": changed_mols,
        "rank1_changed": r1_changed,
        "class1_guarded": c1_guarded,
        "fr_valid_fraction": round(float(np.isfinite(cand_df["fr_score"]).mean()), 4),
        "dreams_v2_folds": len(dreams_pack["v2_models"]),
        "dreams_v3_folds": len(dreams_pack["v3_models"]),
        "live_ice_mols": len(ice_live),
        "live_gl_mols": len(gl_live),
        "tail_lock_cfg": tl_cfg,
        "upstream_rescue": rescue_audit,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return revised, report


def audit_strong_submission_v3(base_sub: dict[str, list[str]], revised: dict[str, list[str]], *, allow_novel: bool = False) -> dict[str, Any]:
    if list(base_sub.keys()) != list(revised.keys()):
        raise AssertionError("Molecule ID order changed!")
    exact_sets = True
    for mid, orig in base_sub.items():
        new = revised[mid]
        if not (1 <= len(new) <= 25):
            raise AssertionError(f"Invalid candidate count for {mid}: {len(new)}")
        if any((not s) or (";" in s) for s in new):
            raise AssertionError(f"Invalid SMILES token for {mid}")
        if sorted(orig[:25]) != sorted(new[:25]):
            exact_sets = False
            if not allow_novel:
                raise AssertionError(f"Candidate set mutated for {mid} when allow_novel=False!")
    payload = "\n".join(f"{m},{';'.join(revised[m])}" for m in revised)
    return {
        "molecules": len(revised),
        "exact_candidate_set_preserved": exact_sets,
        "sha256": hashlib.sha256(payload.encode("utf8")).hexdigest(),
    }
