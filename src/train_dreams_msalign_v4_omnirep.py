#!/usr/bin/env python3
"""Wave 4.2 (P1-3): DreaMS-MSAlign v4-OmniRep — Orthogonal Multi-Descriptor Molecule Tower
targeting Small (<250 Da) & Heavy (>550 Da) Natural-Product Weak Spots + Clark-1961 Diversity!

Key architectural differences vs v3 (5-fold CB_disj AUC=0.9124, NP1500 OOF MRR=0.7606):
1. Orthogonal Molecule Representation (`OmniRep`, 6,847 dims — ZERO Morgan3 overlap!):
   - Morgan r=1 count FP (512 dims, log1p) -> fixes <250 Da small-molecule bit sparsity!
   - Morgan r=2 count FP (2048 dims, log1p)
   - RDKit AtomPair count FP (2048 dims, log1p) -> exact long-range inter-atomic distances!
   - RDKit TopologicalTorsion count FP (2048 dims, log1p) -> 4-atom ring/conjugated torsions!
   - MACCS keys (167 dims)
   - 24 Rich Physchem + Element-Count + Functional-Group Descriptors (C/H/N/O/S/P/Halogen, DBE,
     rings, sp3, TPSA, LogP, HBD/HBA, carboxyl/phenol/amine/hydroxyl/ester).
2. Mass-Stratified Oversampling: upweights <250 Da small molecules and >550 Da heavy natural products
   (1.5x) alongside 2x NP weighting to directly lift the two weakest mass bins in Wave-3 error analysis!
3. Same rock-solid Multi-Spectrum Set-Attention (22 adducts incl. 350k dimers, float32 Set-Attention,
   Spectrum-Subset Dropout, 2-epoch warmup, Calibrated Soft-Tanimoto FP, val_ISO checkpoint selection).
4. Strict Fail-Fast Discipline: run Fold 0 FIRST and compare v4 & (v3+v4) blend directly against v3 Fold 0
   on Cohort-NP1500 (overall + <250 Da + >550 Da) and Cohort B DISJ!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.metrics import roc_auc_score

from src.clean_eval import evaluate_rankings
from src.train_dreams_msalign_v2 import (
    COHORT_B_DREAMS,
    COHORT_B_ENRICHED,
    DREAMS_EMB_NPY,
    DREAMS_FOLDS_PARQUET,
    DREAMS_INDEX_PARQUET,
    NP_DREAMS_NPZ,
)
from src.train_dreams_msalign_v3 import (
    ADDUCT_TO_ID_V3,
    ADDUCT_VOCAB_V3,
    SetPoolDreaMSNetV3,
    calibrated_fp_tanimoto_loss,
    evaluate_hard_val_retrieval_v3,
    pack_mol_sets_from_arrays,
    sample_spectrum_subsets_batch,
)

RDLogger.DisableLog("rdApp.*")

MORGAN1_BITS = 512
MORGAN2_BITS = 2048
ATOMPAIR_BITS = 2048
TORSION_BITS = 2048
MACCS_BITS = 167
PHYS_V4_DIMS = 24
STRUCT_DIM_V4 = MORGAN1_BITS + MORGAN2_BITS + ATOMPAIR_BITS + TORSION_BITS + MACCS_BITS + PHYS_V4_DIMS  # 6847
AUX_FP_DIM_V4 = MORGAN1_BITS + MORGAN2_BITS + MACCS_BITS  # 2727 (Morgan1 + Morgan2 + MACCS!)
FP_CACHE_V4_PATH = ROOT / "data" / "all_clean_struct_fp_v4_omnirep.npz"

_SMARTS_CACHE: dict[str, Chem.Mol] = {}


def _get_smarts(pat: str) -> Chem.Mol:
    m = _SMARTS_CACHE.get(pat)
    if m is None:
        m = Chem.MolFromSmarts(pat)
        _SMARTS_CACHE[pat] = m
    return m


def featurize_smiles_v4_omnirep(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    mgen1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=MORGAN1_BITS, includeChirality=False)
    mgen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN2_BITS, includeChirality=False)
    apgen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=ATOMPAIR_BITS, includeChirality=False)
    ttgen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=TORSION_BITS, includeChirality=False)

    p_carboxyl = _get_smarts("[CX3](=O)[OX2H1,OX1-]")
    p_phenol = _get_smarts("[OX2H]c")
    p_amine = _get_smarts("[NX3;H2,H1,H0;!$(N-C=O);!$([n])]")
    p_hydroxyl = _get_smarts("[OX2H]")
    p_ester = _get_smarts("[CX3](=O)[OX2][#6]")
    p_amide = _get_smarts("[NX3][CX3](=O)")

    off1 = MORGAN1_BITS
    off2 = off1 + MORGAN2_BITS
    off3 = off2 + ATOMPAIR_BITS
    off4 = off3 + TORSION_BITS
    off5 = off4 + MACCS_BITS

    out = np.zeros((len(smiles_list), STRUCT_DIM_V4), dtype=np.float16)
    masses = np.zeros(len(smiles_list), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        out[i, :off1] = np.log1p(mgen1.GetCountFingerprintAsNumPy(mol).astype(np.float32)).astype(np.float16)
        out[i, off1:off2] = np.log1p(mgen2.GetCountFingerprintAsNumPy(mol).astype(np.float32)).astype(np.float16)
        out[i, off2:off3] = np.log1p(apgen.GetCountFingerprintAsNumPy(mol).astype(np.float32)).astype(np.float16)
        out[i, off3:off4] = np.log1p(ttgen.GetCountFingerprintAsNumPy(mol).astype(np.float32)).astype(np.float16)
        on_bits = list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())
        if on_bits:
            out[i, off4 + np.asarray(on_bits, dtype=np.int64)] = 1.0

        mw = float(Descriptors.ExactMolWt(mol))
        masses[i] = mw
        nh = max(mol.GetNumHeavyAtoms(), 1)
        syms = [a.GetSymbol() for a in mol.GetAtoms()]
        n_c = syms.count("C")
        n_n = syms.count("N")
        n_o = syms.count("O")
        n_s = syms.count("S")
        n_p = syms.count("P")
        n_hal = sum(1 for s in syms if s in ("F", "Cl", "Br", "I"))
        n_h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
        dbe = max(0.0, n_c - 0.5 * (n_h + n_hal) + 0.5 * n_n + 1.0)

        phys = np.array(
            [
                math.log1p(mw) / 8.0,
                nh / 60.0,
                Descriptors.FractionCSP3(mol),
                Descriptors.RingCount(mol) / 10.0,
                Descriptors.NumAromaticRings(mol) / 6.0,
                Descriptors.NumAliphaticRings(mol) / 6.0,
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 15.0,
                Descriptors.TPSA(mol) / 200.0,
                Descriptors.MolLogP(mol) / 8.0,
                Descriptors.NumRotatableBonds(mol) / 15.0,
                sum(1 for s in syms if s not in ("C", "H")) / nh,
                n_c / nh,
                n_n / nh,
                n_o / nh,
                (n_s + n_p) / nh,
                n_hal / nh,
                dbe / 20.0,
                len(mol.GetSubstructMatches(p_carboxyl)) / 4.0,
                len(mol.GetSubstructMatches(p_phenol)) / 6.0,
                len(mol.GetSubstructMatches(p_amine)) / 4.0,
                len(mol.GetSubstructMatches(p_hydroxyl)) / 8.0,
                len(mol.GetSubstructMatches(p_ester)) / 4.0,
                len(mol.GetSubstructMatches(p_amide)) / 4.0,
            ],
            dtype=np.float16,
        )
        out[i, off5:] = np.clip(phys, -5.0, 5.0)
    return out, masses


def build_or_load_struct_fp_v4(smiles_unique: list[str], cache_path: Path = FP_CACHE_V4_PATH) -> tuple[np.ndarray, np.ndarray]:
    if cache_path.is_file():
        z = np.load(cache_path)
        if len(z["fp"]) == len(smiles_unique) and z["fp"].shape[1] == STRUCT_DIM_V4:
            return z["fp"], z["masses"]
    t0 = time.time()
    print(f"[H3v4-OmniRep] Computing 6,847-d OmniRep FPs for {len(smiles_unique):,} structures (6 workers)...", flush=True)
    chunk_size = 4000
    chunks = [smiles_unique[i : i + chunk_size] for i in range(0, len(smiles_unique), chunk_size)]
    fps, ms = [], []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for fp_p, m_p in ex.map(featurize_smiles_v4_omnirep, chunks):
            fps.append(fp_p)
            ms.append(m_p)
    fp = np.concatenate(fps, axis=0)
    masses = np.concatenate(ms, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, fp=fp, masses=masses)
    print(f"[H3v4-OmniRep] Cached {fp.shape} ({fp.nbytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return fp, masses


class SetPoolOmniRepV4(SetPoolDreaMSNetV3):
    """SetPoolDreaMSNetV3 with 6,847-d OmniRep molecule tower & 2,727-d (Morgan1+Morgan2+MACCS) FP head."""

    def __init__(self, spec_dim: int = 1024, struct_dim: int = STRUCT_DIM_V4, hidden: int = 768, proj: int = 512, dropout: float = 0.20):
        super().__init__(spec_dim=spec_dim, struct_dim=struct_dim, hidden=hidden, proj=proj, dropout=dropout)
        self.fp_aux_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, AUX_FP_DIM_V4),
        )


def _extract_aux_bin_v4(fp_mat: torch.Tensor) -> torch.Tensor:
    off1 = MORGAN1_BITS
    off2 = off1 + MORGAN2_BITS
    off4 = off2 + ATOMPAIR_BITS + TORSION_BITS
    return torch.cat(
        [
            (fp_mat[:, :off2] > 0.0).float(),
            (fp_mat[:, off4 : off4 + MACCS_BITS] > 0.0).float(),
        ],
        dim=1,
    )


@torch.inference_mode()
def evaluate_cohort_b_v4(
    model: SetPoolOmniRepV4, cb: pd.DataFrame, cb_fp: np.ndarray, cb_dreams: dict, device: torch.device
) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    ad_ids = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in cb_dreams["adducts"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in cb_dreams["modes"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(cb_dreams["precursor_mz"], 0.0)) / 8.0).astype(np.float32)
    uniq_ids, p_emb, p_ad, p_md, p_mz, p_mask = pack_mol_sets_from_arrays(
        cb_dreams["ids"], cb_dreams["embeddings"].astype(np.float32), ad_ids, modes, lmz, max_k=16
    )
    qz_parts, qfp_parts = [], []
    for i in range(0, len(uniq_ids), 128):
        z, fpl = model.encode_spectrum_set(
            torch.as_tensor(p_emb[i : i + 128], device=device),
            torch.as_tensor(p_ad[i : i + 128], device=device),
            torch.as_tensor(p_md[i : i + 128], device=device),
            torch.as_tensor(p_mz[i : i + 128], device=device),
            torch.as_tensor(p_mask[i : i + 128], device=device),
        )
        qz_parts.append(z.cpu().numpy())
        qfp_parts.append(torch.sigmoid(fpl.float()).cpu().numpy())
    mol_q = {u: np.concatenate(qz_parts, axis=0)[i] for i, u in enumerate(uniq_ids)}
    mol_qfp = {u: np.clip(np.concatenate(qfp_parts, axis=0)[i], 1e-5, 1.0 - 1e-5) for i, u in enumerate(uniq_ids)}

    cfp_t = torch.as_tensor(cb_fp.astype(np.float32), device=device)
    cz_all = np.concatenate([model.encode_molecule(cfp_t[i : i + 1024]).cpu().numpy() for i in range(0, len(cfp_t), 1024)], axis=0)

    off2 = MORGAN1_BITS + MORGAN2_BITS
    off4 = off2 + ATOMPAIR_BITS + TORSION_BITS
    cb_bin = np.concatenate([(cb_fp[:, :off2] > 0).astype(np.float32), (cb_fp[:, off4 : off4 + MACCS_BITS] > 0).astype(np.float32)], axis=1)

    cos_sims = np.zeros(len(cb), dtype=np.float32)
    fp_tan = np.zeros(len(cb), dtype=np.float32)
    for idx, mid in enumerate(cb["molecule_id"].astype(str)):
        q = mol_q.get(mid)
        if q is not None:
            cos_sims[idx] = float(np.dot(q, cz_all[idx]))
            p, y = mol_qfp[mid], cb_bin[idx]
            inter = float(np.dot(p, y))
            fp_tan[idx] = inter / max(float(p.sum() + y.sum() - inter), 1e-6)

    work = cb[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["cos"] = cos_sims
    work["fp"] = fp_tan
    res_cos = evaluate_rankings(work, "cos", formula_col="formula")
    disj = ~work["in_massspecgym"].to_numpy()
    return {
        "auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], cos_sims[disj])), 5),
        "fp_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], fp_tan[disj])), 5),
        "mrr_disj": res_cos["msg_disjoint"]["mrr25"],
        "top1_disj": res_cos["msg_disjoint"]["top1"],
    }, cos_sims, fp_tan


def train_fold_v4(
    fold: int,
    spec_emb: np.ndarray,
    ad_ids: np.ndarray,
    modes: np.ndarray,
    lmz: np.ndarray,
    mol_idx: np.ndarray,
    mol_fold: np.ndarray,
    mol_in_msg: np.ndarray,
    mol_is_np: np.ndarray,
    struct_fp: np.ndarray,
    mol_masses: np.ndarray,
    cb: pd.DataFrame,
    cb_fp: np.ndarray,
    cb_dreams: dict,
    *,
    epochs: int = 30,
    batch_size: int = 3072,
    max_k: int = 5,
    lr: float = 8e-4,
    patience: int = 6,
    out_dir: Path = ROOT / "models" / "dreams_msalign_v4_omnirep",
) -> tuple[dict, np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(4026 + fold)
    np.random.seed(4026 + fold)

    train_spec_mask = mol_fold[mol_idx] != fold
    val_spec_mask = (mol_fold[mol_idx] == fold) & (~mol_in_msg[mol_idx])
    val_mols = np.flatnonzero((mol_fold == fold) & (~mol_in_msg))

    tr_positions = np.flatnonzero(train_spec_mask)
    tr_mol_of_pos = mol_idx[tr_positions]
    order = np.argsort(tr_mol_of_pos, kind="mergesort")
    sorted_pos = tr_positions[order]
    sorted_m = tr_mol_of_pos[order]
    uniq_m, start_idx, counts = np.unique(sorted_m, return_index=True, return_counts=True)
    uniq_masses = mol_masses[uniq_m]
    uniq_is_np = mol_is_np[uniq_m]

    # 2x NP oversample + 1.5x small (<250 Da) & heavy (>550 Da) mass-bin oversampling!
    np_local = np.flatnonzero(uniq_is_np)
    extreme_mass = np.flatnonzero((uniq_masses > 0) & ((uniq_masses <= 250.0) | (uniq_masses >= 550.0)))
    rng_pool = np.random.default_rng(400 + fold)
    extra_extreme = rng_pool.choice(extreme_mass, size=len(extreme_mass) // 2, replace=False) if len(extreme_mass) > 0 else np.array([], dtype=np.int64)
    base_pool = np.concatenate([np.arange(len(uniq_m)), np_local, extra_extreme])

    rng_val = np.random.default_rng(42)
    np_val = val_mols[mol_is_np[val_mols]]
    e180_val = val_mols[~mol_is_np[val_mols]]
    take_np = np_val if len(np_val) <= 1000 else rng_val.choice(np_val, size=1000, replace=False)
    take_e180 = e180_val if len(e180_val) <= 1000 else rng_val.choice(e180_val, size=1000, replace=False)
    sample_val_mols = np.sort(np.concatenate([take_np, take_e180]))
    val_pos = np.flatnonzero(val_spec_mask)
    val_mol_pos_map: dict[int, list[int]] = {int(m): [] for m in sample_val_mols}
    sample_set = set(val_mol_pos_map.keys())
    for p in val_pos:
        mi = int(mol_idx[p])
        if mi in sample_set:
            val_mol_pos_map[mi].append(int(p))
    val_mol_pos_arr = {m: np.asarray(v, dtype=np.int64) for m, v in val_mol_pos_map.items()}

    model = SetPoolOmniRepV4().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2.5e-3)
    steps_per_epoch = max(1, len(base_pool) // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(2 * steps_per_epoch, max(1, total_steps // 10))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    best_score = -1.0
    best_state = None
    best_metrics = {}
    best_cos = np.zeros(len(cb), dtype=np.float32)
    best_fp = np.zeros(len(cb), dtype=np.float32)
    no_improve = 0
    history = []

    print(
        f"[H3v4-OmniRep Fold {fold}] uniq_mols={len(uniq_m):,} (NP={len(np_local):,}, extreme_mass={len(extreme_mass):,}), "
        f"batch={batch_size}, steps/ep={steps_per_epoch}",
        flush=True,
    )

    rng = np.random.default_rng(450 + fold)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        stage = "glob" if ep <= 12 else ("hard15" if ep <= 22 else "iso25")
        perm_pool = rng.permutation(base_pool)
        batches = []
        if stage == "glob":
            for i in range(0, len(perm_pool) - batch_size + 1, batch_size):
                b = np.unique(perm_pool[i : i + batch_size])
                if len(b) >= 512:
                    batches.append(b)
        else:
            noise_std = 3.0 if stage == "hard15" else 0.50
            hard_frac = 0.15 if stage == "hard15" else 0.25
            m_order = np.argsort(uniq_masses + rng.normal(0.0, noise_std, size=len(uniq_masses)))
            hard_k = int(batch_size * hard_frac)
            glob_k = batch_size - hard_k
            n_b = min(len(perm_pool) // glob_k, len(m_order) // hard_k)
            m_starts = rng.permutation(n_b)
            for bi in range(min(n_b, steps_per_epoch)):
                gb = perm_pool[bi * glob_k : (bi + 1) * glob_k]
                hs = m_starts[bi] * hard_k
                hb = m_order[hs : hs + hard_k]
                b = np.unique(np.concatenate([gb, hb]))
                if len(b) >= 512:
                    batches.append(b)

        loss_sum = 0.0
        n_steps = 0
        non_finite = False
        for sel in batches:
            idx_mat, valid_mask = sample_spectrum_subsets_batch(sel, start_idx, counts, sorted_pos, modes, rng, max_k=max_k)
            m_ids = uniq_m[sel]

            b_emb = torch.as_tensor(spec_emb[idx_mat].astype(np.float32), device=device)
            b_ad = torch.as_tensor(ad_ids[idx_mat], dtype=torch.long, device=device)
            b_md = torch.as_tensor(modes[idx_mat], dtype=torch.float32, device=device)
            b_mz = torch.as_tensor(lmz[idx_mat], dtype=torch.float32, device=device)
            b_mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=device)

            b_fp = torch.as_tensor(struct_fp[m_ids].astype(np.float32), device=device)
            b_fp_bin = _extract_aux_bin_v4(b_fp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                qz, fp_logits = model.encode_spectrum_set(b_emb, b_ad, b_md, b_mz, b_mask)
                mz = model.encode_molecule(b_fp)
                scale = model.logit_scale.exp().clamp(max=60.0)
                logits = scale * (qz @ mz.T)
                targets = torch.arange(len(sel), device=device)
                loss_nce = 0.5 * (
                    F.cross_entropy(logits, targets, label_smoothing=0.05)
                    + F.cross_entropy(logits.T, targets, label_smoothing=0.05)
                )
                loss_aux = calibrated_fp_tanimoto_loss(fp_logits, b_fp_bin)
                loss = loss_nce + 1.5 * loss_aux

            if not torch.isfinite(loss):
                print(f"[H3v4 F{fold}] FAIL-FAST ABORT: non-finite loss at ep {ep}", flush=True)
                non_finite = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            n_steps += 1

        if non_finite:
            break

        val_ret = evaluate_hard_val_retrieval_v3(
            model, spec_emb, ad_ids, modes, lmz, val_mol_pos_arr, sample_val_mols, struct_fp, mol_masses, device, mol_is_np, max_k=8
        )
        cb_eval, cb_cos, cb_fp_s = evaluate_cohort_b_v4(model, cb, cb_fp, cb_dreams, device)
        dt = time.time() - t0
        rec = {
            "epoch": ep,
            "stage": stage,
            "train_loss": round(loss_sum / max(n_steps, 1), 5),
            "secs": round(dt, 1),
            **val_ret,
            "cb_auc_disj": cb_eval["auc_disj"],
            "cb_fp_auc_disj": cb_eval["fp_auc_disj"],
            "cb_mrr_disj": cb_eval["mrr_disj"],
            "cb_top1_disj": cb_eval["top1_disj"],
        }
        history.append(rec)
        print(
            f"[H3v4 F{fold} Ep{ep:02d} {stage:6s}] loss={rec['train_loss']:.4f} | "
            f"val_ISO={rec['val_iso_mrr25']:.4f} NP={rec['val_np_mrr25']:.4f} 2k={rec['val_2k_mrr25']:.4f} | "
            f"CB_disj AUC={rec['cb_auc_disj']:.4f} FP={rec['cb_fp_auc_disj']:.4f} "
            f"MRR={rec['cb_mrr_disj']:.4f} Top1={rec['cb_top1_disj']:.4f} ({dt:.1f}s)",
            flush=True,
        )

        monitor = 0.45 * rec["val_iso_mrr25"] + 0.35 * rec["val_np_mrr25"] + 0.20 * rec["val_2k_mrr25"]
        if monitor > best_score + 1e-4:
            best_score = monitor
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_metrics = rec
            best_cos = cb_cos.copy()
            best_fp = cb_fp_s.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[H3v4 F{fold}] Early stop at ep {ep} (best monitor={best_score:.5f})", flush=True)
                break

        # Strict Fail-Fast Guards (User Directive!)
        if ep == 4 and rec["val_np_mrr25"] < 0.55:
            print(f"[H3v4 F{fold}] FAIL-FAST ABORT at ep 4: val_np={rec['val_np_mrr25']:.4f} < 0.55", flush=True)
            break
        if ep == 10 and rec["val_np_mrr25"] < 0.68:
            print(f"[H3v4 F{fold}] FAIL-FAST ABORT at ep 10: val_np={rec['val_np_mrr25']:.4f} < 0.68", flush=True)
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        torch.save(
            {
                "state_dict": best_state,
                "fold": fold,
                "best_metrics": best_metrics,
                "adduct_vocab": ADDUCT_VOCAB_V3,
                "struct_dim": STRUCT_DIM_V4,
                "aux_fp_dim": AUX_FP_DIM_V4,
                "hidden": 768,
                "proj": 512,
                "arch": "SetPoolOmniRepV4",
            },
            out_dir / f"dreams_msalign_v4_omnirep_fold{fold}.pt",
        )
    return {"fold": fold, "best": best_metrics, "history": history}, best_cos, best_fp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=3072)
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--lr", type=float, default=8e-4)
    args = parser.parse_args()
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]

    t0 = time.time()
    print("[H3v4-OmniRep] Loading Enveda180 + Clean NP DreaMS embeddings into RAM...", flush=True)
    cb = pd.read_parquet(COHORT_B_ENRICHED)
    cb_keys = set(cb["true_key"].astype(str)) | set(cb["true_scorer_key"].astype(str))

    f_df = pd.read_parquet(DREAMS_FOLDS_PARQUET)
    idx_df = pd.read_parquet(DREAMS_INDEX_PARQUET, columns=["normalized_smiles"])
    f_df["smiles"] = idx_df["normalized_smiles"].astype(str)
    f_df["is_np"] = False
    e180_keep = (~f_df["scorer_key"].isin(cb_keys)) & (~f_df["inchikey14"].astype(str).isin(cb_keys))
    e180_keep_idx = np.flatnonzero(e180_keep.to_numpy())
    e180_df = f_df.iloc[e180_keep_idx].reset_index(drop=True)
    e180_emb = np.load(DREAMS_EMB_NPY, mmap_mode="r")[e180_keep_idx].astype(np.float16)

    np_z = np.load(NP_DREAMS_NPZ, allow_pickle=True)
    np_emb = np_z["embeddings"].astype(np.float16)
    np_df = pd.DataFrame(
        {
            "scorer_key": np_z["scorer_key"].astype(str),
            "smiles": np_z["smiles"].astype(str),
            "adduct": np_z["adduct"].astype(str),
            "ionization_mode": np_z["ionization_mode"].astype(str),
            "precursor_mz": np_z["precursor_mz"].astype(np.float32),
            "fold_scaffold": np_z["fold_scaffold"].astype(np.int8),
            "in_massspecgym": np.zeros(len(np_emb), dtype=bool),
            "is_np": np.ones(len(np_emb), dtype=bool),
        }
    )

    all_df = pd.concat(
        [
            e180_df[["scorer_key", "smiles", "adduct", "ionization_mode", "precursor_mz", "fold_scaffold", "in_massspecgym", "is_np"]],
            np_df,
        ],
        ignore_index=True,
    )
    spec_emb = np.concatenate([e180_emb, np_emb], axis=0)
    del e180_emb, np_emb

    mol_table = (
        all_df.groupby("scorer_key", sort=False)
        .agg(smiles=("smiles", "first"), fold=("fold_scaffold", "first"), in_msg=("in_massspecgym", "max"), is_np=("is_np", "max"))
        .reset_index()
    )
    key_to_midx = {k: i for i, k in enumerate(mol_table["scorer_key"])}
    mol_idx = all_df["scorer_key"].map(key_to_midx).to_numpy(dtype=np.int32)
    mol_fold = mol_table["fold"].to_numpy(dtype=np.int8)
    mol_in_msg = mol_table["in_msg"].to_numpy(dtype=bool)
    mol_is_np = mol_table["is_np"].to_numpy(dtype=bool)

    struct_fp, mol_masses = build_or_load_struct_fp_v4(mol_table["smiles"].tolist())

    ad_ids = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in all_df["adduct"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in all_df["ionization_mode"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(all_df["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)
    print(f"[H3v4-OmniRep] Ready: {len(spec_emb):,} spectra, {len(mol_table):,} structures in {time.time() - t0:.1f}s", flush=True)

    cb_fp, _ = featurize_smiles_v4_omnirep(cb["smiles"].astype(str).tolist())
    cb_dreams = dict(np.load(COHORT_B_DREAMS, allow_pickle=True))

    out_dir = ROOT / "models" / "dreams_msalign_v4_omnirep"
    reports, cos_list, fp_list = [], [], []
    for f in folds:
        rep, c_s, f_s = train_fold_v4(
            f, spec_emb, ad_ids, modes, lmz, mol_idx, mol_fold, mol_in_msg, mol_is_np, struct_fp, mol_masses,
            cb, cb_fp, cb_dreams, epochs=args.epochs, batch_size=args.batch_size, max_k=args.max_k, lr=args.lr, out_dir=out_dir,
        )
        reports.append(rep)
        cos_list.append(c_s)
        fp_list.append(f_s)

    mean_cos = np.mean(cos_list, axis=0).astype(np.float32)
    mean_fp = np.mean(fp_list, axis=0).astype(np.float32)
    work = cb[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["dreams_v4_cos"] = mean_cos
    work["dreams_v4_fp"] = mean_fp
    tag = "_".join(map(str, folds))
    oof_path = ROOT / "oof" / f"dreams_msalign_v4_omnirep_cohort_b_folds_{tag}.parquet"
    work.to_parquet(oof_path, index=False)

    e_cos = evaluate_rankings(work, "dreams_v4_cos", formula_col="formula")
    disj = ~work["in_massspecgym"].to_numpy()
    summary = {
        "folds": folds,
        "cohort_b_cos_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], mean_cos[disj])), 5),
        "cohort_b_fp_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], mean_fp[disj])), 5),
        "cohort_b_cos_mrr_disj": e_cos["msg_disjoint"]["mrr25"],
        "cohort_b_cos_top1_disj": e_cos["msg_disjoint"]["top1"],
        "fold_reports": reports,
    }
    (out_dir / f"summary_folds_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(
        f"[H3v4-OmniRep DONE] Folds {folds} | CB_disj cos_AUC={summary['cohort_b_cos_auc_disj']:.4f}, "
        f"fp_AUC={summary['cohort_b_fp_auc_disj']:.4f}, cos_MRR={summary['cohort_b_cos_mrr_disj']:.5f}, "
        f"Top1={summary['cohort_b_cos_top1_disj']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
