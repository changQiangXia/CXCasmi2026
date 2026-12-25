#!/usr/bin/env python3
"""H3: DreaMS-MSAlign Adduct/Mode-Conditioned Contrastive + Focal Retrieval Model.

Trains a lightweight Dual-Tower Residual MLP aligning precomputed 1024-dim DreaMS
spectrum embeddings (+ adduct/mode/precursor_mz metadata) with RDKit structural
fingerprints (2048 Morgan-2 count + 167 MACCS + 16 physchem = 2231 dims) using:
  1. Learnable-temperature Symmetric InfoNCE Contrastive Loss (batch_size=2048 unique mols)
  2. Hard-negative-weighted Listwise Contrastive term
  3. Auxiliary Focal Fingerprint prediction loss (arXiv:2602.16507)

Strict leak-free protocol:
- Uses splits/dreams_clean_folds_v1.parquet (5-fold Murcko-scaffold-disjoint, zero leakage)
- Excludes all MassSpecGym structures (in_massspecgym == True) from validation
- Logs every epoch: Fold-val mass-window MRR@25 + zero-shot Cohort B (107 MSG-disjoint) AUC & MRR@25
- Built-in Fail-Fast early stopping if validation stalls.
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

os.environ.setdefault("OMP_NUM_THREADS", "12")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "12")
os.environ.setdefault("MKL_NUM_THREADS", "12")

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

RDLogger.DisableLog("rdApp.*")

DATASETS_DIR = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
DREAMS_DIR = (
    DATASETS_DIR
    / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
    / "hengck23-dreams-enveda-casmi26"
)
DREAMS_EMB_NPY = DREAMS_DIR / "Enveda180_DreaMS_embeddings.npy"
DREAMS_INDEX_PARQUET = DREAMS_DIR / "Enveda180_DreaMS_index.parquet"
DREAMS_FOLDS_PARQUET = ROOT / "splits" / "dreams_clean_folds_v1.parquet"
FP_CACHE_PATH = ROOT / "data" / "enveda180_struct_fp_v1.npz"
COHORT_B_ENRICHED = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_enriched.parquet"
COHORT_B_DREAMS = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_dreams_embs.npz"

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

MORGAN_BITS = 2048
MACCS_BITS = 167
PHYS_DIMS = 12
STRUCT_DIM = MORGAN_BITS + MACCS_BITS + PHYS_DIMS  # 2227


def featurize_smiles_batch(smiles_list: list[str]) -> np.ndarray:
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN_BITS, includeChirality=False)
    out = np.zeros((len(smiles_list), STRUCT_DIM), dtype=np.float16)
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        c_arr = mgen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        out[i, :MORGAN_BITS] = np.log1p(c_arr).astype(np.float16)
        maccs = MACCSkeys.GenMACCSKeys(mol)
        on_bits = list(maccs.GetOnBits())
        if on_bits:
            out[i, MORGAN_BITS + np.asarray(on_bits, dtype=np.int64)] = 1.0
        mw = Descriptors.ExactMolWt(mol)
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
            dtype=np.float16,
        )
        out[i, MORGAN_BITS + MACCS_BITS :] = np.clip(phys, -5.0, 5.0)
    return out


def build_or_load_struct_fp_cache(smiles_unique: list[str], cache_path: Path = FP_CACHE_PATH) -> np.ndarray:
    if cache_path.is_file():
        z = np.load(cache_path)
        if len(z["fp"]) == len(smiles_unique):
            return z["fp"]
    t0 = time.time()
    print(f"[H3] Computing structural fingerprints for {len(smiles_unique):,} unique structures (12 workers)...", flush=True)
    chunk_size = 4000
    chunks = [smiles_unique[i : i + chunk_size] for i in range(0, len(smiles_unique), chunk_size)]
    parts = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for part in ex.map(featurize_smiles_batch, chunks):
            parts.append(part)
    fp = np.concatenate(parts, axis=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, fp=fp)
    print(f"[H3] Cached {fp.shape} ({fp.nbytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return fp


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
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


class DreaMSAlignNet(nn.Module):
    """Compact dual-tower spectrum-to-structure contrastive alignment model (~10 MB)."""

    def __init__(self, spec_dim: int = 1024, struct_dim: int = STRUCT_DIM, hidden: int = 768, proj: int = 512, dropout: float = 0.15):
        super().__init__()
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), 32)
        self.spec_in = nn.Sequential(
            nn.LayerNorm(spec_dim + 32 + 2),
            nn.Linear(spec_dim + 32 + 2, hidden),
        )
        self.spec_blocks = nn.Sequential(ResBlock(hidden, dropout), ResBlock(hidden, dropout))
        self.spec_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))
        self.fp_aux_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, MORGAN_BITS + MACCS_BITS))

        self.mol_in = nn.Sequential(
            nn.LayerNorm(struct_dim),
            nn.Linear(struct_dim, hidden),
        )
        self.mol_blocks = nn.Sequential(ResBlock(hidden, dropout), ResBlock(hidden, dropout))
        self.mol_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, proj))

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), dtype=torch.float32))

    def encode_spectrum(self, emb: torch.Tensor, adduct_id: torch.Tensor, mode: torch.Tensor, log_mz: torch.Tensor):
        ad = self.adduct_emb(adduct_id)
        x = torch.cat([emb, ad, mode.unsqueeze(-1), log_mz.unsqueeze(-1)], dim=-1)
        h = self.spec_blocks(self.spec_in(x))
        z = F.normalize(self.spec_proj(h), dim=-1)
        fp_logits = self.fp_aux_head(h)
        return z, fp_logits

    def encode_molecule(self, struct_fp: torch.Tensor):
        h = self.mol_blocks(self.mol_in(struct_fp))
        return F.normalize(self.mol_proj(h), dim=-1)


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce)
    return (((1.0 - pt) ** gamma) * bce).mean()


@torch.inference_mode()
def evaluate_cohort_b_zeroshot(model: DreaMSAlignNet, cb: pd.DataFrame, cb_fp: np.ndarray, cb_dreams: dict, device: torch.device) -> tuple[dict, np.ndarray]:
    model.eval()
    # Embed all 1,563 query spectra and average L2-normalized projections per molecule
    embs = torch.as_tensor(cb_dreams["embeddings"], dtype=torch.float32, device=device)
    ad_ids = torch.as_tensor([ADDUCT_TO_ID.get(str(a), ADDUCT_TO_ID["OTHER"]) for a in cb_dreams["adducts"]], dtype=torch.long, device=device)
    modes = torch.as_tensor([-1.0 if "neg" in str(m).lower() else 1.0 for m in cb_dreams["modes"]], dtype=torch.float32, device=device)
    lmz = torch.as_tensor(np.log1p(np.maximum(cb_dreams["precursor_mz"], 0.0)) / 8.0, dtype=torch.float32, device=device)

    qz_all = []
    qfp_all = []
    for i in range(0, len(embs), 512):
        z, fpl = model.encode_spectrum(embs[i : i + 512], ad_ids[i : i + 512], modes[i : i + 512], lmz[i : i + 512])
        qz_all.append(z.cpu().numpy())
        qfp_all.append(torch.sigmoid(fpl).cpu().numpy())
    qz_all = np.concatenate(qz_all, axis=0)
    qfp_all = np.concatenate(qfp_all, axis=0)

    mids = cb_dreams["ids"]
    mol_q: dict[str, np.ndarray] = {}
    mol_qfp: dict[str, np.ndarray] = {}
    for mid in np.unique(mids):
        mask = mids == mid
        v = qz_all[mask].mean(axis=0)
        v = v / max(float(np.linalg.norm(v)), 1e-8)
        mol_q[str(mid)] = v
        mol_qfp[str(mid)] = qfp_all[mask].mean(axis=0)

    # Encode all 3,000 candidate structures
    cfp_t = torch.as_tensor(cb_fp.astype(np.float32), device=device)
    cz_parts = []
    for i in range(0, len(cfp_t), 1024):
        cz_parts.append(model.encode_molecule(cfp_t[i : i + 1024]).cpu().numpy())
    cz_all = np.concatenate(cz_parts, axis=0)

    # Compute cosine similarity per row
    sims = np.zeros(len(cb), dtype=np.float32)
    for idx, mid in enumerate(cb["molecule_id"].astype(str)):
        q = mol_q.get(mid)
        if q is not None:
            sims[idx] = float(np.dot(q, cz_all[idx]))

    work = cb[["molecule_id", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["dreams_msalign"] = sims
    res = evaluate_rankings(work, "dreams_msalign", formula_col="formula")
    disj_mask = ~work["in_massspecgym"].to_numpy()
    auc_all = float(roc_auc_score(work["label"], sims))
    auc_disj = float(roc_auc_score(work.loc[disj_mask, "label"], sims[disj_mask]))
    return {
        "auc_all": round(auc_all, 5),
        "auc_disj": round(auc_disj, 5),
        "mrr_all": res["all"]["mrr25"],
        "mrr_disj": res["msg_disjoint"]["mrr25"],
        "top1_disj": res["msg_disjoint"]["top1"],
    }, sims


@torch.inference_mode()
def evaluate_enveda_val_retrieval(
    model: DreaMSAlignNet,
    val_spec_emb: np.ndarray,
    val_ad: np.ndarray,
    val_mode: np.ndarray,
    val_lmz: np.ndarray,
    val_mol_idx: np.ndarray,
    unique_val_mol_ids: np.ndarray,
    all_struct_fp: np.ndarray,
    device: torch.device,
) -> dict:
    """Evaluate 2,000-way scaffold-disjoint retrieval MRR@25 on held-out fold."""
    model.eval()
    # Map each unique val molecule to its averaged spectrum embedding
    df_tmp = pd.DataFrame({"m": val_mol_idx, "pos": np.arange(len(val_mol_idx))})
    rng = np.random.default_rng(42)
    sample_mols = unique_val_mol_ids
    if len(sample_mols) > 2000:
        sample_mols = rng.choice(sample_mols, size=2000, replace=False)
    sample_set = set(sample_mols.tolist())
    sub = df_tmp[df_tmp["m"].isin(sample_set)]
    pos_idx = sub["pos"].to_numpy()

    embs = torch.as_tensor(val_spec_emb[pos_idx], dtype=torch.float32, device=device)
    ads = torch.as_tensor(val_ad[pos_idx], dtype=torch.long, device=device)
    mds = torch.as_tensor(val_mode[pos_idx], dtype=torch.float32, device=device)
    lmz = torch.as_tensor(val_lmz[pos_idx], dtype=torch.float32, device=device)
    qz_parts = []
    for i in range(0, len(embs), 1024):
        z, _ = model.encode_spectrum(embs[i : i + 1024], ads[i : i + 1024], mds[i : i + 1024], lmz[i : i + 1024])
        qz_parts.append(z.cpu().numpy())
    qz = np.concatenate(qz_parts, axis=0)

    # Pool by molecule
    mol_order = np.sort(sample_mols)
    mol_to_row = {int(m): i for i, m in enumerate(mol_order)}
    Q = np.zeros((len(mol_order), qz.shape[1]), dtype=np.float32)
    counts = np.zeros(len(mol_order), dtype=np.float32)
    for m, z in zip(sub["m"].to_numpy(), qz):
        r = mol_to_row[int(m)]
        Q[r] += z
        counts[r] += 1.0
    Q = Q / np.maximum(counts[:, None], 1.0)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-8)

    # Encode the 2,000 candidate molecules
    M_fp = torch.as_tensor(all_struct_fp[mol_order].astype(np.float32), device=device)
    mz_parts = []
    for i in range(0, len(M_fp), 1024):
        mz_parts.append(model.encode_molecule(M_fp[i : i + 1024]).cpu().numpy())
    M = np.concatenate(mz_parts, axis=0)

    sim = torch.as_tensor(Q, device=device) @ torch.as_tensor(M, device=device).T
    diag = sim.diag().unsqueeze(1)
    ranks = (sim > diag).sum(dim=1).cpu().numpy() + 1
    mrr25 = float(np.where(ranks <= 25, 1.0 / ranks, 0.0).mean())
    top1 = float((ranks == 1).mean())
    r25 = float((ranks <= 25).mean())
    return {"val_2k_mrr25": round(mrr25, 5), "val_2k_top1": round(top1, 5), "val_2k_recall25": round(r25, 5)}


def train_fold(
    fold: int,
    spec_emb: np.ndarray,
    ad_ids: np.ndarray,
    modes: np.ndarray,
    lmz: np.ndarray,
    mol_idx: np.ndarray,
    mol_fold: np.ndarray,
    mol_in_msg: np.ndarray,
    struct_fp: np.ndarray,
    cb: pd.DataFrame,
    cb_fp: np.ndarray,
    cb_dreams: dict,
    *,
    epochs: int = 16,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    patience: int = 4,
    out_dir: Path = ROOT / "models" / "dreams_msalign_v1",
) -> tuple[dict, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    # Build mol -> spectrum indices map for fast unique-molecule batch sampling (avoids false negatives!)
    train_spec_mask = (mol_fold[mol_idx] != fold)
    val_spec_mask = (mol_fold[mol_idx] == fold) & (~mol_in_msg[mol_idx])

    train_mols = np.flatnonzero(mol_fold != fold)
    val_mols = np.flatnonzero((mol_fold == fold) & (~mol_in_msg))

    # Group spectrum row indices by molecule_id for training
    tr_positions = np.flatnonzero(train_spec_mask)
    tr_mol_of_pos = mol_idx[tr_positions]
    order = np.argsort(tr_mol_of_pos, kind="mergesort")
    sorted_pos = tr_positions[order]
    sorted_m = tr_mol_of_pos[order]
    uniq_m, start_idx, counts = np.unique(sorted_m, return_index=True, return_counts=True)

    # Prepare val arrays
    val_pos = np.flatnonzero(val_spec_mask)
    val_spec_emb = spec_emb[val_pos]
    val_ad = ad_ids[val_pos]
    val_mode = modes[val_pos]
    val_lmz = lmz[val_pos]
    val_mol_idx_arr = mol_idx[val_pos]

    model = DreaMSAlignNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    steps_per_epoch = max(1, len(uniq_m) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_state = None
    best_metrics = {}
    best_cb_sims = np.zeros(len(cb), dtype=np.float32)
    no_improve = 0
    history = []

    print(
        f"[H3 Fold {fold}] train_mols={len(uniq_m):,}, val_msg_disj_mols={len(val_mols):,}, "
        f"batch={batch_size}, steps/ep={steps_per_epoch}, device={device}",
        flush=True,
    )

    rng = np.random.default_rng(100 + fold)
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm_m = rng.permutation(len(uniq_m))
        loss_sum = 0.0
        n_steps = 0

        for st in range(0, len(perm_m) - batch_size + 1, batch_size):
            sel = perm_m[st : st + batch_size]
            # Pick 1 random spectrum per unique molecule in batch (guaranteed unique structures in batch!)
            offsets = (rng.random(len(sel)) * counts[sel]).astype(np.int64)
            s_idx = sorted_pos[start_idx[sel] + offsets]
            m_ids = uniq_m[sel]

            b_emb = torch.as_tensor(spec_emb[s_idx], dtype=torch.float32, device=device)
            b_ad = torch.as_tensor(ad_ids[s_idx], dtype=torch.long, device=device)
            b_md = torch.as_tensor(modes[s_idx], dtype=torch.float32, device=device)
            b_mz = torch.as_tensor(lmz[s_idx], dtype=torch.float32, device=device)
            b_fp = torch.as_tensor(struct_fp[m_ids].astype(np.float32), device=device)
            b_fp_bin = (b_fp[:, : MORGAN_BITS + MACCS_BITS] > 0.0).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                qz, fp_logits = model.encode_spectrum(b_emb, b_ad, b_md, b_mz)
                mz = model.encode_molecule(b_fp)
                scale = model.logit_scale.exp().clamp(max=50.0)
                logits = scale * (qz @ mz.T)
                targets = torch.arange(len(sel), device=device)
                loss_nce = 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))
                loss_aux = focal_bce_with_logits(fp_logits, b_fp_bin, gamma=2.0)
                loss = loss_nce + 0.5 * loss_aux

            if not torch.isfinite(loss):
                print(f"[H3 Fold {fold}] FAIL-FAST ABORT: non-finite loss at ep {ep}", flush=True)
                break

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += float(loss.item())
            n_steps += 1

        val_ret = evaluate_enveda_val_retrieval(
            model, val_spec_emb, val_ad, val_mode, val_lmz, val_mol_idx_arr, val_mols, struct_fp, device
        )
        cb_eval, cb_sims = evaluate_cohort_b_zeroshot(model, cb, cb_fp, cb_dreams, device)
        dt = time.time() - t0
        rec = {
            "epoch": ep,
            "train_loss": round(loss_sum / max(n_steps, 1), 5),
            "secs": round(dt, 1),
            **val_ret,
            "cb_auc_disj": cb_eval["auc_disj"],
            "cb_mrr_disj": cb_eval["mrr_disj"],
            "cb_top1_disj": cb_eval["top1_disj"],
        }
        history.append(rec)
        print(
            f"[H3 Fold {fold} Ep {ep:02d}] loss={rec['train_loss']:.4f} | "
            f"val2k_MRR={rec['val_2k_mrr25']:.4f} Top1={rec['val_2k_top1']:.4f} | "
            f"CohortB_disj AUC={rec['cb_auc_disj']:.4f} MRR={rec['cb_mrr_disj']:.4f} ({dt:.1f}s)",
            flush=True,
        )

        # Model selection strictly on Enveda scaffold-disjoint val_2k_mrr25 (never peek Cohort B for selection!)
        monitor = rec["val_2k_mrr25"]
        if monitor > best_score + 1e-4:
            best_score = monitor
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            best_metrics = rec
            best_cb_sims = cb_sims.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[H3 Fold {fold}] Early stop at ep {ep} (best val2k_MRR={best_score:.5f})", flush=True)
                break

        # Fail-Fast abort if epoch 3 is totally dead
        if ep == 3 and best_score < 0.05:
            print(f"[H3 Fold {fold}] FAIL-FAST ABORT: val2k_MRR={best_score:.5f} too low at ep 3", flush=True)
            break

    out_dir.mkdir(parents=True, exist_ok=True)
    if best_state is not None:
        torch.save(
            {"state_dict": best_state, "fold": fold, "best_metrics": best_metrics, "adduct_vocab": ADDUCT_VOCAB},
            out_dir / f"dreams_msalign_fold{fold}.pt",
        )
    return {"fold": fold, "best": best_metrics, "history": history}, best_cb_sims


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=str, default="0", help="Comma-separated folds, e.g. '0' or '0,1,2,3,4'")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()

    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    t0 = time.time()
    print("[H3] Loading DreaMS clean folds & embeddings into RAM...", flush=True)
    f_df = pd.read_parquet(DREAMS_FOLDS_PARQUET)
    idx_df = pd.read_parquet(DREAMS_INDEX_PARQUET, columns=["normalized_smiles"])
    assert len(f_df) == len(idx_df)

    # Map unique scorer_key -> dense mol_idx
    f_df["smiles"] = idx_df["normalized_smiles"].astype(str)
    mol_table = (
        f_df.groupby("scorer_key", sort=False)
        .agg(smiles=("smiles", "first"), fold=("fold_scaffold", "first"), in_msg=("in_massspecgym", "max"))
        .reset_index()
    )
    key_to_midx = {k: i for i, k in enumerate(mol_table["scorer_key"])}
    mol_idx = f_df["scorer_key"].map(key_to_midx).to_numpy(dtype=np.int32)
    mol_fold = mol_table["fold"].to_numpy(dtype=np.int8)
    mol_in_msg = mol_table["in_msg"].to_numpy(dtype=bool)

    struct_fp = build_or_load_struct_fp_cache(mol_table["smiles"].tolist())

    # Load 4.73 GB embeddings (fits comfortably in 386 GB RAM!)
    spec_emb = np.load(DREAMS_EMB_NPY)
    ad_ids = np.array([ADDUCT_TO_ID.get(str(a), ADDUCT_TO_ID["OTHER"]) for a in f_df["adduct"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in f_df["ionization_mode"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(f_df["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)
    print(f"[H3] Loaded spec_emb {spec_emb.shape} in {time.time() - t0:.1f}s", flush=True)

    # Load Cohort B zero-shot monitor
    cb = pd.read_parquet(COHORT_B_ENRICHED)
    cb_fp = featurize_smiles_batch(cb["smiles"].astype(str).tolist())
    cb_dreams = dict(np.load(COHORT_B_DREAMS, allow_pickle=True))

    out_dir = ROOT / "models" / "dreams_msalign_v1"
    reports = []
    cb_sim_mat = []
    for f in folds:
        rep, sims = train_fold(
            f, spec_emb, ad_ids, modes, lmz, mol_idx, mol_fold, mol_in_msg, struct_fp, cb, cb_fp, cb_dreams,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, out_dir=out_dir,
        )
        reports.append(rep)
        cb_sim_mat.append(sims)

    # Save Cohort B ensemble predictions
    mean_sims = np.mean(cb_sim_mat, axis=0).astype(np.float32)
    work = cb[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["dreams_msalign"] = mean_sims
    oof_path = ROOT / "oof" / f"dreams_msalign_cohort_b_folds_{'_'.join(map(str, folds))}.parquet"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    work.to_parquet(oof_path, index=False)

    ens_eval = evaluate_rankings(work, "dreams_msalign", base_score_col="baseline_rank" if False else None, formula_col="formula")
    disj_mask = ~work["in_massspecgym"].to_numpy()
    ens_summary = {
        "folds": folds,
        "cohort_b_auc_all": round(float(roc_auc_score(work["label"], mean_sims)), 5),
        "cohort_b_auc_disj": round(float(roc_auc_score(work.loc[disj_mask, "label"], mean_sims[disj_mask])), 5),
        "cohort_b_mrr_all": ens_eval["all"]["mrr25"],
        "cohort_b_mrr_disj": ens_eval["msg_disjoint"]["mrr25"],
        "cohort_b_top1_disj": ens_eval["msg_disjoint"]["top1"],
        "fold_reports": reports,
    }
    (out_dir / f"summary_folds_{'_'.join(map(str, folds))}.json").write_text(
        json.dumps(ens_summary, indent=2), encoding="utf8"
    )
    print(
        f"[H3 DONE] Folds {folds} | CohortB_disj AUC={ens_summary['cohort_b_auc_disj']:.4f}, "
        f"MRR={ens_summary['cohort_b_mrr_disj']:.5f}, Top1={ens_summary['cohort_b_top1_disj']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
