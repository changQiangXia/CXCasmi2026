#!/usr/bin/env python3
"""Train S56-DreaMS-FragCross: Dual-Stream Frozen-DreaMS Peak × Depth-3 Cleavage Fragment
Exact-Mass Physics-Biased Bidirectional Cross-Encoder + Multi-Spectrum Attention Scorer.

100% Zero-NIST (official Zenodo 10997887 DreaMS SSL L=61 + precomputed s20/s36 exact cleavage graphs).
Strictly decoupled from S55 first per cdx(max) 2d -> independent error structure!
Evaluates live on 100% zero-leakage Fold-0 P0 Top-25 slates (reporting MRR on ALL, e180_only,
class2, neg_only unlocked, MW 300-450 dual, AND median Spearman(S56, V14) orthogonality!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))

from scripts.train_s38_specbienc import build_hard_pools
from src.s19_h1p_model import extract_raw_peaks_and_meta_s19
from src.s20_xphys_physics import unpack_frag_masks
from src.s36_v14_physics import smiles_to_graph_and_cleavage_v14
from src.s39_dreams_backbone import load_dreams_ssl_backbone
from src.s55_dreams_ft_model import (
    build_dreams_input_l61_gpu,
    encode_dreams_l61_numpy,
    extract_s55_meta15,
)
from src.s56_dreams_fragcross_model import S56DreaMSFragCrossModel

EXPECTED_SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
SSL_CKPT_PATH = ROOT / "data/dreams_ssl/ssl_model.ckpt"
S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"
V14_FRAG_CACHE = ROOT / "data/s36_v14_frag_cache"
S38_CACHE = ROOT / "data/s38_specbienc_cache"
P0_DIR = ROOT / "experiments/s37_p0_ruler"

NEG_S19_AIDS = {2, 6, 7, 12}
NA_S19_AIDS = {3, 15, 23, 26}  # [M+Na]+, [2M+Na]+, [M+H+Na]2+, [M+ACN+Na]+


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(16 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class ModelEMA:
    def __init__(self, model: S56DreaMSFragCrossModel, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {k: v.detach().float().clone() for k, v in model.state_dict().items() if v.is_floating_point()}
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: S56DreaMSFragCrossModel) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: S56DreaMSFragCrossModel) -> None:
        self.backup.clear()
        sd = model.state_dict()
        for k, s in self.shadow.items():
            self.backup[k] = sd[k].detach().clone()
            sd[k].copy_(s.to(dtype=sd[k].dtype, device=sd[k].device))

    def restore(self, model: S56DreaMSFragCrossModel) -> None:
        sd = model.state_dict()
        for k, b in self.backup.items():
            sd[k].copy_(b)
        self.backup.clear()


class GraphFragStore:
    """Zero-copy memmap store over precomputed s20 atom/edge graphs + s36 Depth-3/4 F<=256 cleavage fragments."""

    def __init__(self):
        idx = np.load(S20_CACHE / "index.npz")
        self.atom_off = idx["atom_off"]
        self.edge_off = idx["edge_off"]
        self.tot_mass = idx["tot_mass"].astype(np.float32)
        self.frag_off = np.load(V14_FRAG_CACHE / "frag_off.npy")

        tot_a = int(self.atom_off[-1])
        tot_e = int(self.edge_off[-1])
        tot_f = int(self.frag_off[-1])
        self.atom_cat = np.memmap(S20_CACHE / "atom_cat.bin", dtype=np.uint8, mode="r", shape=(tot_a, 8))
        self.atom_num = np.memmap(S20_CACHE / "atom_num.bin", dtype=np.float32, mode="r", shape=(tot_a, 2))
        self.edge_src = np.memmap(S20_CACHE / "edge_src.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_dst = np.memmap(S20_CACHE / "edge_dst.bin", dtype=np.uint8, mode="r", shape=(tot_e,))
        self.edge_cat = np.memmap(S20_CACHE / "edge_cat.bin", dtype=np.uint8, mode="r", shape=(tot_e, 3))
        self.edge_cost = np.memmap(S20_CACHE / "edge_cost.bin", dtype=np.float32, mode="r", shape=(tot_e,))
        self.frag_lo = np.memmap(V14_FRAG_CACHE / "frag_lo.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_hi = np.memmap(V14_FRAG_CACHE / "frag_hi.bin", dtype=np.uint64, mode="r", shape=(tot_f,))
        self.frag_mass = np.memmap(V14_FRAG_CACHE / "frag_mass.bin", dtype=np.float64, mode="r", shape=(tot_f,))
        self.frag_cost = np.memmap(V14_FRAG_CACHE / "frag_cost.bin", dtype=np.float32, mode="r", shape=(tot_f,))
        self.frag_depth = np.memmap(V14_FRAG_CACHE / "frag_depth.bin", dtype=np.uint8, mode="r", shape=(tot_f,))

    def collate(self, mol_ids: np.ndarray, dev: torch.device) -> dict[str, torch.Tensor]:
        C = len(mol_ids)
        a_lens = [int(self.atom_off[m + 1] - self.atom_off[m]) for m in mol_ids]
        e_lens = [int(self.edge_off[m + 1] - self.edge_off[m]) for m in mol_ids]
        f_lens = [int(self.frag_off[m + 1] - self.frag_off[m]) for m in mol_ids]
        max_a = max(max(a_lens), 1)
        max_e = max(max(e_lens), 1)
        max_f = max(max(f_lens), 1)

        atom_cat = np.zeros((C, max_a, 8), dtype=np.int64)
        atom_num = np.zeros((C, max_a, 2), dtype=np.float32)
        atom_val = np.zeros((C, max_a), dtype=bool)
        edge_src = np.zeros((C, max_e), dtype=np.int64)
        edge_dst = np.zeros((C, max_e), dtype=np.int64)
        edge_cat = np.zeros((C, max_e, 3), dtype=np.int64)
        edge_cost = np.zeros((C, max_e), dtype=np.float32)
        edge_val = np.zeros((C, max_e), dtype=bool)

        frag_ret = np.zeros((C, max_f, max_a), dtype=np.float32)
        frag_mz = np.zeros((C, max_f), dtype=np.float32)
        frag_dep = np.zeros((C, max_f), dtype=np.float32)
        frag_cost = np.zeros((C, max_f), dtype=np.float32)
        frag_val = np.zeros((C, max_f), dtype=bool)
        mol_mass = np.empty(C, dtype=np.float32)

        for i, m in enumerate(mol_ids):
            a0, a1 = int(self.atom_off[m]), int(self.atom_off[m + 1])
            e0, e1 = int(self.edge_off[m]), int(self.edge_off[m + 1])
            f0, f1 = int(self.frag_off[m]), int(self.frag_off[m + 1])
            na, ne, nf = a1 - a0, e1 - e0, f1 - f0
            mol_mass[i] = self.tot_mass[m]
            if na > 0:
                atom_cat[i, :na] = self.atom_cat[a0:a1]
                atom_num[i, :na] = self.atom_num[a0:a1]
                atom_val[i, :na] = True
            if ne > 0:
                edge_src[i, :ne] = self.edge_src[e0:e1]
                edge_dst[i, :ne] = self.edge_dst[e0:e1]
                edge_cat[i, :ne] = self.edge_cat[e0:e1]
                edge_cost[i, :ne] = self.edge_cost[e0:e1]
                edge_val[i, :ne] = True
            if nf > 0 and na > 0:
                frag_ret[i, :nf, :na] = unpack_frag_masks(self.frag_lo[f0:f1], self.frag_hi[f0:f1], na)
                frag_mz[i, :nf] = self.frag_mass[f0:f1].astype(np.float32)
                frag_dep[i, :nf] = self.frag_depth[f0:f1].astype(np.float32)
                frag_cost[i, :nf] = self.frag_cost[f0:f1]
                frag_val[i, :nf] = True

        return {
            "atom_cat": torch.from_numpy(atom_cat).to(dev, non_blocking=True),
            "atom_num": torch.from_numpy(atom_num).to(dev, non_blocking=True),
            "atom_val": torch.from_numpy(atom_val).to(dev, non_blocking=True),
            "edge_src": torch.from_numpy(edge_src).to(dev, non_blocking=True),
            "edge_dst": torch.from_numpy(edge_dst).to(dev, non_blocking=True),
            "edge_cat": torch.from_numpy(edge_cat).to(dev, non_blocking=True),
            "edge_cost": torch.from_numpy(edge_cost).to(dev, non_blocking=True),
            "edge_val": torch.from_numpy(edge_val).to(dev, non_blocking=True),
            "frag_ret": torch.from_numpy(frag_ret).to(dev, non_blocking=True),
            "frag_mz": torch.from_numpy(frag_mz).to(dev, non_blocking=True),
            "frag_dep": torch.from_numpy(frag_dep).to(dev, non_blocking=True),
            "frag_cost": torch.from_numpy(frag_cost).to(dev, non_blocking=True),
            "frag_val": torch.from_numpy(frag_val).to(dev, non_blocking=True),
            "mol_mass": torch.from_numpy(mol_mass).to(dev, non_blocking=True),
        }


def _parse_v14_rec(smi: str):
    r = smiles_to_graph_and_cleavage_v14(smi, max_atoms=128, max_frags=256)
    if r is None:
        return smi, None
    r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
    return smi, r


def collate_parsed_recs(recs: list[dict | None], dev: torch.device) -> tuple[dict[str, torch.Tensor], np.ndarray]:
    C = len(recs)
    valid_c = np.array([r is not None for r in recs], dtype=bool)
    max_a = max([int(r["n_atoms"]) for r in recs if r is not None] or [1])
    max_e = max([len(r["edge_src"]) for r in recs if r is not None] or [1])
    max_f = max([len(r["frag_mass"]) for r in recs if r is not None] or [1])

    atom_cat = np.zeros((C, max_a, 8), dtype=np.int64)
    atom_num = np.zeros((C, max_a, 2), dtype=np.float32)
    atom_val = np.zeros((C, max_a), dtype=bool)
    edge_src = np.zeros((C, max_e), dtype=np.int64)
    edge_dst = np.zeros((C, max_e), dtype=np.int64)
    edge_cat = np.zeros((C, max_e, 3), dtype=np.int64)
    edge_cost = np.zeros((C, max_e), dtype=np.float32)
    edge_val = np.zeros((C, max_e), dtype=bool)
    frag_ret = np.zeros((C, max_f, max_a), dtype=np.float32)
    frag_mz = np.zeros((C, max_f), dtype=np.float32)
    frag_dep = np.zeros((C, max_f), dtype=np.float32)
    frag_cost = np.zeros((C, max_f), dtype=np.float32)
    frag_val = np.zeros((C, max_f), dtype=bool)
    mol_mass = np.full(C, 300.0, dtype=np.float32)

    for i, r in enumerate(recs):
        if r is None:
            continue
        na = int(r["n_atoms"])
        ne = len(r["edge_src"])
        nf = len(r["frag_mass"])
        mol_mass[i] = float(r.get("tot_mass", r.get("mol_mass", 300.0)))
        if na > 0:
            atom_cat[i, :na] = r["atom_cat"][:na]
            atom_num[i, :na] = r["atom_num"][:na]
            atom_val[i, :na] = True
        if ne > 0:
            edge_src[i, :ne] = r["edge_src"][:ne]
            edge_dst[i, :ne] = r["edge_dst"][:ne]
            edge_cat[i, :ne] = r["edge_cat"][:ne]
            edge_cost[i, :ne] = r["edge_cost"][:ne]
            edge_val[i, :ne] = True
        if nf > 0 and na > 0:
            frag_ret[i, :nf, :na] = r["m_ret_np"][:nf, :na]
            frag_mz[i, :nf] = np.asarray(r["frag_mass"][:nf], dtype=np.float32)
            frag_dep[i, :nf] = np.asarray(r["frag_depth"][:nf], dtype=np.float32)
            frag_cost[i, :nf] = np.asarray(r["frag_cost"][:nf], dtype=np.float32)
            frag_val[i, :nf] = True

    batch = {
        "atom_cat": torch.from_numpy(atom_cat).to(dev),
        "atom_num": torch.from_numpy(atom_num).to(dev),
        "atom_val": torch.from_numpy(atom_val).to(dev),
        "edge_src": torch.from_numpy(edge_src).to(dev),
        "edge_dst": torch.from_numpy(edge_dst).to(dev),
        "edge_cat": torch.from_numpy(edge_cat).to(dev),
        "edge_cost": torch.from_numpy(edge_cost).to(dev),
        "edge_val": torch.from_numpy(edge_val).to(dev),
        "frag_ret": torch.from_numpy(frag_ret).to(dev),
        "frag_mz": torch.from_numpy(frag_mz).to(dev),
        "frag_dep": torch.from_numpy(frag_dep).to(dev),
        "frag_cost": torch.from_numpy(frag_cost).to(dev),
        "frag_val": torch.from_numpy(frag_val).to(dev),
        "mol_mass": torch.from_numpy(mol_mass).to(dev),
    }
    return batch, valid_c


@torch.no_grad()
def run_frozen_dreams_l61(bb, spec_l61: torch.Tensor) -> torch.Tensor:
    """Strict FP32 Fourier/stem + BF16 frozen DreaMS forward -> (B, 61, 1024) float32."""
    with torch.amp.autocast("cuda", enabled=False):
        spec_f32 = spec_l61.float()
        padding_mask = spec_f32[:, :, 0] == 0
        norm = torch.tensor([float(bb.dformat.max_mz), 1.0], device=spec_f32.device, dtype=torch.float32)
        peak_embs = bb.ff_peak(spec_f32 / norm)
        fourier_features = bb.ff_fourier(bb.fourier_enc(spec_f32[..., [0]]))
        x = torch.cat([peak_embs, fourier_features], dim=-1)
        gd = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = bb.transformer_encoder(x, padding_mask, gd)
    return out.float()


class P0ZeroLeakEvaluator:
    """Fast live evaluator on Fold-0 P0 Top-25 slates (class2 + e180_only + neg_only + Spearman vs V14!)."""

    def __init__(self, bb, dev: torch.device, max_mols: int = 600):
        t0 = time.time()
        sc = pd.read_parquet(P0_DIR / "p0_all8_scores.parquet")
        mols = pd.read_parquet(P0_DIR / "p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
        with open(P0_DIR / "p0_query_spectra.pkl", "rb") as f:
            qspec = pickle.load(f)

        # Pick ALL e180_only (180) + ALL neg_only unlocked + remaining class2 up to max_mols!
        present_mids = sc.groupby("molecule_id")["label"].max()
        hit_mids = set(present_mids[present_mids == 1].index.astype(str))
        sel_mids = []
        for mid in sorted(hit_mids):
            r = mols.loc[mid]
            if bool(r["e180_only"]) or (str(r["polarity"]) == "neg_only" and float(r["lib_max"]) < 0.80):
                sel_mids.append(mid)
        for mid in sorted(hit_mids):
            if len(sel_mids) >= max_mols:
                break
            if mid not in sel_mids and str(mols.loc[mid, "true_class"]) == "class2":
                sel_mids.append(mid)
        sel_mids = sorted(set(sel_mids))

        sub = sc[sc["molecule_id"].isin(sel_mids)]
        uniq_smis = sorted(sub["smiles"].astype(str).unique().tolist())
        self.rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for s, r in ex.map(_parse_v14_rec, uniq_smis, chunksize=64):
                self.rec_cache[s] = r

        # Pre-extract frozen DreaMS per-peak embeddings for these ~600 P0 molecules (fits in <200 MB RAM!)
        self.items = []
        all_dr, item_slices = [], []
        for mid in sel_mids:
            g = sub[sub["molecule_id"] == mid].sort_values("base_rank")
            slist = qspec.get(mid, [])
            if not slist:
                continue
            # Pick up to 4 diverse spectra (prefer +/- & distinct CE)
            neg_sp = [sp for sp in slist if (int(sp["mode"]) < 0 or str(sp["adduct"]).endswith("-"))]
            pos_sp = [sp for sp in slist if not (int(sp["mode"]) < 0 or str(sp["adduct"]).endswith("-"))]
            chosen = []
            if pos_sp and neg_sp:
                chosen.extend(pos_sp[:2])
                chosen.extend(neg_sp[:2])
            else:
                chosen.extend(slist[:4])

            sp_dr, sp_mt15, sp_aid, sp_prec = [], [], [], []
            for sp in chosen:
                _, _, n_o, mt18, aid = extract_raw_peaks_and_meta_s19(
                    sp["mz"], sp["it"], float(sp["prec"]), str(sp["adduct"]),
                    ("positive" if int(sp["mode"]) == 1 else "negative"), sp.get("ce"), None, max_peaks=96,
                )
                if n_o < 2:
                    continue
                dr = encode_dreams_l61_numpy(sp["mz"], sp["it"], float(sp["prec"]))
                sp_dr.append(dr)
                mt_t = extract_s55_meta15(torch.from_numpy(mt18).unsqueeze(0)).squeeze(0).numpy()
                sp_mt15.append(mt_t)
                sp_aid.append(int(aid))
                sp_prec.append(float(sp["prec"]))
            if not sp_dr:
                continue
            st = len(all_dr)
            all_dr.extend(sp_dr)
            item_slices.append((st, len(all_dr)))
            r_m = mols.loc[mid]
            self.items.append(dict(
                mid=mid,
                smis=g["smiles"].astype(str).tolist(),
                lbls=g["label"].values.astype(np.int64),
                v14=g["v14_bl75"].values.astype(np.float64),
                v12=g["v12_bl75"].values.astype(np.float64),
                e180=bool(r_m["e180_only"]),
                cls=str(r_m["true_class"]),
                pol=str(r_m["polarity"]),
                lm=float(r_m["lib_max"]),
                mw=float(r_m["truth_mass"]),
                dr=np.stack(sp_dr, axis=0),
                mt15=np.stack(sp_mt15, axis=0),
                aid=np.asarray(sp_aid, dtype=np.int64),
                prec=np.asarray(sp_prec, dtype=np.float32),
            ))

        # Run frozen DreaMS ONCE on all P0 validation spectra (~1.5s!)
        dr_all_t = torch.from_numpy(np.stack(all_dr, axis=0)).to(dev)
        embs_chunks = []
        for s in range(0, len(dr_all_t), 128):
            embs_chunks.append(run_frozen_dreams_l61(bb, dr_all_t[s : s + 128]).half().cpu())
        embs_all = torch.cat(embs_chunks, dim=0)
        for it, (s0, s1) in zip(self.items, item_slices):
            it["dreams_embs_fp16"] = embs_all[s0:s1]  # (M, 61, 1024) fp16 on CPU
        print(f"[P0-Eval] Cached {len(self.items)} zero-leak P0 mols ({len(uniq_smis):,} SMILES) in {time.time()-t0:.1f}s", flush=True)

    @torch.inference_mode()
    def evaluate(self, model: S56DreaMSFragCrossModel, dev: torch.device) -> dict:
        model.eval()
        mrr_by = {"all": [], "e180": [], "class2": [], "neg_unl": [], "mw300_450_dual": []}
        sp_v14, sp_v12 = [], []
        for it in self.items:
            smis = it["smis"]
            K = len(smis)
            recs = [self.rec_cache.get(s) for s in smis]
            cb, vc = collate_parsed_recs(recs, dev)
            if vc.sum() < 2:
                continue
            M = len(it["aid"])
            dr_e = it["dreams_embs_fp16"].to(dev, dtype=torch.float32)  # (M, 61, 1024)
            dr_raw = torch.from_numpy(it["dr"]).to(dev)
            pk_mz = dr_raw[:, 1:, 0]
            pk_it = dr_raw[:, 1:, 1]
            pk_val = pk_mz > 0.0
            pr_t = torch.from_numpy(it["prec"]).to(dev)
            mt_t = torch.from_numpy(it["mt15"]).to(dev)
            ai_t = torch.from_numpy(it["aid"]).to(dev)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mol_g, hf = model.encode_candidates(**cb)
                hp_s, hprec_s, scond_s = model.encode_query_peaks(dr_e, pk_mz, pk_it, pk_val, pr_t, mt_t, ai_t)

                # Expand to N = K * M pairs
                hp_p = hp_s.unsqueeze(0).expand(K, M, -1, -1).reshape(K * M, 60, -1)
                hpr_p = hprec_s.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1)
                sc_p = scond_s.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1)
                pmz_p = pk_mz.unsqueeze(0).expand(K, M, -1).reshape(K * M, 60)
                pit_p = pk_it.unsqueeze(0).expand(K, M, -1).reshape(K * M, 60)
                pval_p = pk_val.unsqueeze(0).expand(K, M, -1).reshape(K * M, 60)
                pr_p = pr_t.unsqueeze(0).expand(K, M).reshape(K * M)
                is_neg_s = (mt_t[:, 7] > 0.5)
                is_na_s = torch.isin(ai_t, torch.tensor(list(NA_S19_AIDS), device=dev))
                ineg_p = is_neg_s.unsqueeze(0).expand(K, M).reshape(K * M)
                ina_p = is_na_s.unsqueeze(0).expand(K, M).reshape(K * M)

                mg_p = mol_g.unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                hf_p = hf.unsqueeze(1).expand(K, M, -1, -1).reshape(K * M, hf.shape[1], -1)
                fmz_p = cb["frag_mz"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                fdep_p = cb["frag_dep"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                fcst_p = cb["frag_cost"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                fval_p = cb["frag_val"].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1)
                mm_p = cb["mol_mass"].unsqueeze(1).expand(K, M).reshape(K * M)

                pe, gp, _, _ = model.score_pairs(
                    hp_p, hpr_p, sc_p, pmz_p, pit_p, pval_p, pr_p, ineg_p, ina_p,
                    mg_p, hf_p, fmz_p, fdep_p, fcst_p, fval_p, mm_p,
                )
                has_pos = (mt_t[:, 6] > 0.5).any().float().expand(K)
                has_neg = is_neg_s.any().float().expand(K)
                log_f = torch.log1p(cb["frag_val"].float().sum(dim=1).clamp_min(1.0))
                scores = model.aggregate_multi_spec_and_score(
                    pe.view(K, M, -1), sc_p.view(K, M, -1), gp.view(K, M, 14),
                    torch.ones((K, M), device=dev, dtype=torch.bool),
                    cb["mol_mass"], has_pos, has_neg, log_f,
                ).float().cpu().numpy()

            scores = np.where(vc, scores, -1e9)
            o = np.argsort(-scores, kind="stable")
            hits = np.flatnonzero(it["lbls"][o] == 1)
            rr = 1.0 / (int(hits[0]) + 1) if len(hits) else 0.0
            mrr_by["all"].append(rr)
            if it["e180"]:
                mrr_by["e180"].append(rr)
            if it["cls"] == "class2":
                mrr_by["class2"].append(rr)
            if it["pol"] == "neg_only" and it["lm"] < 0.80:
                mrr_by["neg_unl"].append(rr)
            if it["pol"] == "dual" and 300.0 <= it["mw"] <= 450.0:
                mrr_by["mw300_450_dual"].append(rr)

            v_ok = vc & np.isfinite(it["v14"])
            if v_ok.sum() >= 5:
                r14 = spearmanr(scores[v_ok], it["v14"][v_ok]).statistic
                if math.isfinite(r14): sp_v14.append(float(r14))
            v12_ok = vc & np.isfinite(it["v12"])
            if v12_ok.sum() >= 5:
                r12 = spearmanr(scores[v12_ok], it["v12"][v12_ok]).statistic
                if math.isfinite(r12): sp_v12.append(float(r12))

        model.train()
        out = {k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in mrr_by.items()}
        out["med_rho_v14"] = round(float(np.median(sp_v14)), 4) if sp_v14 else 0.0
        out["med_rho_v12"] = round(float(np.median(sp_v12)), 4) if sp_v12 else 0.0
        out["n_eval"] = len(self.items)
        return out


def make_csr(mol_of: np.ndarray, mask: np.ndarray, n_mol: int):
    rows_k = np.flatnonzero(mask)
    m_k = mol_of[rows_k]
    o = np.argsort(m_k, kind="stable")
    r_s = rows_k[o].astype(np.int32)
    ms = m_k[o]
    st = np.searchsorted(ms, np.arange(n_mol), side="left").astype(np.int32)
    en = np.searchsorted(ms, np.arange(n_mol), side="right").astype(np.int32)
    return r_s, st, (en - st).astype(np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0, help="0 = Fold-0 holdout, -1 = full refit")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--steps", type=int, default=18000)
    ap.add_argument("--batch-mols", type=int, default=12)
    ap.add_argument("--slate-k", type=int, default=12)
    ap.add_argument("--max-specs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--pk-bce-w", type=float, default=0.06, help="<= 0.1 per cdx 2e")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("[1/4] Loading verified zero-NIST frozen DreaMS SSL backbone (L=61)...", flush=True)
    assert sha256_file(SSL_CKPT_PATH) == EXPECTED_SSL_SHA256
    bb, _ = load_dreams_ssl_backbone(SSL_CKPT_PATH, device=dev)
    bb.eval()
    for p in bb.parameters():
        p.requires_grad = False

    print("[2/4] Loading s19 spectra into RAM + s20/s36 Depth-3 cleavage memmaps...", flush=True)
    mol_df = pd.read_parquet(S38_CACHE / "molecules.parquet")
    n_mol = len(mol_df)
    store = GraphFragStore()

    idx19 = np.load(S19_CACHE / "spec_idx.npz")
    n_spec = len(idx19["mol_idx"])
    mol_of = idx19["mol_idx"].astype(np.int32)
    len_ram = idx19["lengths"].astype(np.int16)
    aid_ram = idx19["adduct_id"].astype(np.int16)
    is_tims_s = idx19["is_tims"].astype(bool)
    is_neg_s = np.isin(aid_ram, list(NEG_S19_AIDS))

    mz_ram = np.array(np.memmap(S19_CACHE / "peaks_mz.bin", mode="r", dtype="<f8", shape=(n_spec, 96)), copy=True)
    it_ram = np.array(np.memmap(S19_CACHE / "peaks_it.bin", mode="r", dtype="<f4", shape=(n_spec, 96)), copy=True)
    pr_ram = np.array(np.memmap(S19_CACHE / "prec_mz.bin", mode="r", dtype="<f8", shape=(n_spec,)), copy=True)
    mt_ram = np.array(np.memmap(S19_CACHE / "meta.bin", mode="r", dtype="<f4", shape=(n_spec, 18)), copy=True)

    all_r, all_st, all_cnt = make_csr(mol_of, np.ones(n_spec, dtype=bool), n_mol)
    neg_r, neg_st, neg_cnt = make_csr(mol_of, is_neg_s, n_mol)
    pos_r, pos_st, pos_cnt = make_csr(mol_of, ~is_neg_s, n_mol)
    tims_r, tims_st, tims_cnt = make_csr(mol_of, is_tims_s, n_mol)

    fold_arr = mol_df["fold_identity"].values
    is_np = mol_df["is_np"].values.astype(bool)
    trn_mask = (all_cnt > 0) if args.fold < 0 else ((fold_arr != args.fold) & (all_cnt > 0))
    trn_ids = np.flatnonzero(trn_mask).astype(np.int32)
    g2loc = np.full(n_mol, -1, dtype=np.int32)
    g2loc[trn_ids] = np.arange(len(trn_ids), dtype=np.int32)

    pool_tag = f"hard_pools_f{args.fold}_tims0_p128.npy"
    hard_pools = build_hard_pools(mol_df, trn_ids, pool_size=128, cache_path=S38_CACHE / pool_tag)

    w = np.where(is_np[trn_ids], 4.0, 1.0) * np.where(tims_cnt[trn_ids] > 0, 2.5, 1.0) * np.where(neg_cnt[trn_ids] > 0, 1.4, 1.0)
    p_trn = w / w.sum()

    p0_eval = P0ZeroLeakEvaluator(bb, dev, max_mols=600) if args.fold == 0 else None

    model = S56DreaMSFragCrossModel({"d_model": 256, "gnn_layers": 6, "cross_layers": 3, "n_heads": 8, "dropout": 0.12}).to(dev)
    ema = ModelEMA(model, decay=args.ema_decay)
    print(f"[3/4] Built S56-DreaMS-FragCross: params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, fused=True)
    warmup = max(200, int(0.08 * args.steps))

    def lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    rng = np.random.default_rng(args.seed + 19)
    na_ids_t = torch.tensor(list(NA_S19_AIDS), device=dev, dtype=torch.long)

    B = args.batch_mols
    K = args.slate_k
    M = args.max_specs
    best_mrr = -1.0
    history = []
    l_list_acc = l_bce_acc = 0.0
    n_log = 0
    t_tr = time.time()

    print(f"[4/4] Training S56-DreaMS-FragCross ({args.steps} steps, B={B}, K={K}, M={M})...", flush=True)
    model.train()
    for step in range(1, args.steps + 1):
        q_mols = rng.choice(trn_ids, size=B, replace=False, p=p_trn)
        # Build K-candidate hard same-formula/exact-mass slate per query (mix hardest[:24] + pool[:96])
        slates = np.empty((B, K), dtype=np.int32)
        slates[:, 0] = q_mols
        for bi, m in enumerate(q_mols):
            loc = g2loc[m]
            n_hard = min(7, K - 1)
            p1 = rng.choice(24, size=n_hard, replace=False)
            p2 = rng.choice(np.arange(24, 96), size=(K - 1 - n_hard), replace=False)
            slates[bi, 1:] = hard_pools[loc, np.concatenate([p1, p2])]

        # Sample up to M=2 diverse spectra per query (prefer +/- dual or timsTOF when available!)
        spec_rows = np.zeros((B, M), dtype=np.int32)
        spec_val_np = np.zeros((B, M), dtype=bool)
        for bi, m in enumerate(q_mols):
            has_p = pos_cnt[m] > 0
            has_n = neg_cnt[m] > 0
            if M >= 2 and has_p and has_n and rng.random() < 0.70:
                r0 = pos_r[pos_st[m] + int(rng.integers(0, pos_cnt[m]))]
                r1 = neg_r[neg_st[m] + int(rng.integers(0, neg_cnt[m]))]
                spec_rows[bi, 0], spec_rows[bi, 1] = r0, r1
                spec_val_np[bi, :2] = True
            else:
                # Prefer timsTOF spectrum when available
                use_tims = (tims_cnt[m] > 0) and (rng.random() < 0.75)
                arr_r, st_m, cnt_m = (tims_r, tims_st[m], tims_cnt[m]) if use_tims else (all_r, all_st[m], all_cnt[m])
                n_pick = min(M, int(cnt_m))
                if n_pick == 1:
                    spec_rows[bi, 0] = arr_r[st_m]
                    spec_val_np[bi, 0] = True
                else:
                    picks = rng.choice(cnt_m, size=n_pick, replace=False)
                    for mi in range(n_pick):
                        spec_rows[bi, mi] = arr_r[st_m + int(picks[mi])]
                        spec_val_np[bi, mi] = True
                # Fill padded slot with valid index 0 (masked by spec_val_np!)
                for mi in range(n_pick, M):
                    spec_rows[bi, mi] = spec_rows[bi, 0]

        # Encode unique query spectra with frozen DreaMS (only B*M = 24 spectra -> ~8ms!)
        sr_flat = spec_rows.reshape(-1)
        mz_b = torch.from_numpy(mz_ram[sr_flat]).to(dev, non_blocking=True)
        it_b = torch.from_numpy(it_ram[sr_flat]).to(dev, non_blocking=True)
        pr_b = torch.from_numpy(pr_ram[sr_flat]).to(dev, non_blocking=True)
        ln_b = torch.from_numpy(len_ram[sr_flat]).to(dev, non_blocking=True)
        mt_b = extract_s55_meta15(torch.from_numpy(mt_ram[sr_flat]).to(dev, non_blocking=True))
        ai_b = torch.from_numpy(aid_ram[sr_flat]).to(dev, dtype=torch.long, non_blocking=True)

        spec_l61, _ = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=True)
        dreams_e = run_frozen_dreams_l61(bb, spec_l61)  # (B*M, 61, 1024) fp32

        # Collate all B*K candidates (deduped!)
        u_c, inv_c = np.unique(slates.reshape(-1), return_inverse=True)
        cb = store.collate(u_c, dev)
        inv_c_t = torch.from_numpy(inv_c.reshape(B, K)).to(dev, dtype=torch.long)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mol_g_u, hf_u = model.encode_candidates(**cb)
            pk_mz_s = spec_l61[:, 1:, 0]
            pk_it_s = spec_l61[:, 1:, 1]
            pk_val_s = pk_mz_s > 0.0
            hp_s, hprec_s, scond_s = model.encode_query_peaks(dreams_e, pk_mz_s, pk_it_s, pk_val_s, pr_b.float(), mt_b, ai_b)

            # Reshape spectrum stream to (B, M, ...) and expand across K candidates -> N = B*K*M
            hp_bm = hp_s.view(B, M, 60, -1).unsqueeze(1).expand(B, K, M, 60, -1).reshape(B * K * M, 60, -1)
            hpr_bm = hprec_s.view(B, M, -1).unsqueeze(1).expand(B, K, M, -1).reshape(B * K * M, -1)
            sc_bm = scond_s.view(B, M, -1).unsqueeze(1).expand(B, K, M, -1).reshape(B * K * M, -1)
            pmz_bm = pk_mz_s.view(B, M, 60).unsqueeze(1).expand(B, K, M, 60).reshape(B * K * M, 60)
            pit_bm = pk_it_s.view(B, M, 60).unsqueeze(1).expand(B, K, M, 60).reshape(B * K * M, 60)
            pval_bm = pk_val_s.view(B, M, 60).unsqueeze(1).expand(B, K, M, 60).reshape(B * K * M, 60)
            pr_bm = pr_b.float().view(B, M).unsqueeze(1).expand(B, K, M).reshape(B * K * M)
            is_neg_s = (mt_b[:, 7] > 0.5).view(B, M)
            is_pos_s = (mt_b[:, 6] > 0.5).view(B, M)
            is_na_s = torch.isin(ai_b, na_ids_t).view(B, M)
            ineg_bm = is_neg_s.unsqueeze(1).expand(B, K, M).reshape(B * K * M)
            ina_bm = is_na_s.unsqueeze(1).expand(B, K, M).reshape(B * K * M)

            # Gather candidate stream to (B, K, ...) and expand across M spectra
            flat_ci = inv_c_t.reshape(-1)  # (B*K,)
            mg_bk = mol_g_u[flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            hf_bk = hf_u[flat_ci].view(B, K, hf_u.shape[1], -1).unsqueeze(2).expand(B, K, M, hf_u.shape[1], -1).reshape(B * K * M, hf_u.shape[1], -1)
            fmz_bk = cb["frag_mz"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            fdep_bk = cb["frag_dep"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            fcst_bk = cb["frag_cost"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            fval_bk = cb["frag_val"][flat_ci].view(B, K, -1).unsqueeze(2).expand(B, K, M, -1).reshape(B * K * M, -1)
            mm_bk = cb["mol_mass"][flat_ci].view(B, K).unsqueeze(2).expand(B, K, M).reshape(B * K * M)

            pe, gp, pk_lg, pk_tgt = model.score_pairs(
                hp_bm, hpr_bm, sc_bm, pmz_bm, pit_bm, pval_bm, pr_bm, ineg_bm, ina_bm,
                mg_bk, hf_bk, fmz_bk, fdep_bk, fcst_bk, fval_bk, mm_bk,
            )

            sv_t = torch.from_numpy(spec_val_np).to(dev)  # (B, M)
            sv_bk = sv_t.unsqueeze(1).expand(B, K, M).reshape(B * K, M)
            has_pos_bk = (is_pos_s & sv_t).any(dim=1).float().unsqueeze(1).expand(B, K).reshape(B * K)
            has_neg_bk = (is_neg_s & sv_t).any(dim=1).float().unsqueeze(1).expand(B, K).reshape(B * K)
            log_f_bk = torch.log1p(cb["frag_val"][flat_ci].float().sum(dim=1).clamp_min(1.0))

            scores_bk = model.aggregate_multi_spec_and_score(
                pe.view(B * K, M, -1), sc_bm.view(B * K, M, -1), gp.view(B * K, M, 14),
                sv_bk, cb["mol_mass"][flat_ci], has_pos_bk, has_neg_bk, log_f_bk,
            ).view(B, K)

        # Strictly order-invariant ListNet / Cross-Entropy over K hard same-formula candidates!
        loss_list = F.cross_entropy(scores_bk.float(), torch.zeros(B, device=dev, dtype=torch.long))

        # Auxiliary peak-explanation BCE on POSITIVE pairs only (w <= 0.1 per cdx 2e!)
        pk_lg_pos = pk_lg.view(B, K, M, 60)[:, 0, :, :].float()
        pk_tgt_pos = pk_tgt.view(B, K, M, 60)[:, 0, :, :].float()
        pk_val_pos = pk_val_s.view(B, M, 60) & sv_t.unsqueeze(-1)
        if pk_val_pos.any():
            loss_bce = F.binary_cross_entropy_with_logits(pk_lg_pos[pk_val_pos], pk_tgt_pos[pk_val_pos])
        else:
            loss_bce = torch.tensor(0.0, device=dev)

        loss = loss_list + args.pk_bce_w * loss_bce
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(model)

        l_list_acc += float(loss_list.item())
        l_bce_acc += float(loss_bce.item())
        n_log += 1

        if step % 500 == 0 or step == args.steps:
            dt = time.time() - t_tr
            print(
                f"  [S56] step {step:5d}/{args.steps} | list={l_list_acc/n_log:.4f}, pk_bce={l_bce_acc/n_log:.4f} "
                f"| {step/dt:.1f} step/s | {dt/60:.1f}m",
                flush=True,
            )
            l_list_acc = l_bce_acc = 0.0
            n_log = 0

        if p0_eval is not None and (step % args.val_every == 0 or step == args.steps):
            ema.apply_to(model)
            ev = p0_eval.evaluate(model, dev)
            ema.restore(model)
            # Composite prioritizing e180 timsTOF + neg_only + MW300-450 dual stability!
            comp = 0.35 * ev["e180"] + 0.30 * ev["class2"] + 0.20 * ev["neg_unl"] + 0.15 * ev["mw300_450_dual"]
            history.append({"step": step, "comp": round(comp, 4), "metrics": ev})
            print(
                f"  >>> [P0-VAL @{step}] comp={comp:.4f} | e180={ev['e180']:.4f} class2={ev['class2']:.4f} "
                f"neg_unl={ev['neg_unl']:.4f} mw300_450_dual={ev['mw300_450_dual']:.4f} | "
                f"rho(V14)={ev['med_rho_v14']:.3f} rho(V12)={ev['med_rho_v12']:.3f}",
                flush=True,
            )
            if comp > best_mrr:
                best_mrr = comp
                ema.apply_to(model)
                torch.save({"cfg": model.cfg, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "step": step, "metrics": ev}, out_dir / "best_s56_ema.pt")
                ema.restore(model)
                print(f"      *** NEW BEST S56 @{step}: comp={comp:.4f} -> saved best_s56_ema.pt ***", flush=True)

    if args.fold < 0:
        ema.apply_to(model)
        torch.save({"cfg": model.cfg, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "step": args.steps}, out_dir / "final_s56_ema.pt")
        ema.restore(model)

    (out_dir / "train_history.json").write_text(json.dumps({
        "cfg": model.cfg, "best_comp": best_mrr,
        "elapsed_min": round((time.time() - t0) / 60.0, 2), "history": history,
    }, indent=2))
    print(f"\n[S56-DreaMS-FragCross] COMPLETE in {(time.time()-t0)/60:.1f} min! best={best_mrr:.4f}", flush=True)


if __name__ == "__main__":
    main()
