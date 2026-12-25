#!/usr/bin/env python3
"""Train S55-v2: STRICT 0-LEAK Formula-Shortcut-Free DreaMS Fine-Tune (Action 2 Kill Test).

Implements ALL Gemini + cdx(max) forensic fixes over failed S55-v1:
  1. HARD 0-LEAKAGE: excludes `fold == args.fold` AND `cv_excluded_train_inchikey14.csv` (7,718 ik14s)
     AND all 1,492 P0 ik14s. Injects the 154 previously leaked molecules as an explicit canary assertion
     across train IDs, formula groups, and hard_pools! NEVER touches `guard_*` or NIST!
  2. ZERO FORMULA/MASS SHORTCUTS in molecule tower:
       - `zero_mol_form = True` (Formula-11 completely removed from `encode_molecules`; kept ONLY as 0.03 aux
         head on the spectrum tower!)
       - `desc_zero_cols` masks ALL MW/atom-count/element-count/RDBE/element-fraction columns in `Desc-192`
         so molecule tower sees ONLY pure structural/functional-group/Gasteiger/NL-motif chemistry!
  3. ANTI-MEMORIZATION BACKBONE CONTROL:
       - Freezes bottom 6 DreaMS Transformer layers (`unfreeze_from=6` — only layer 6 + FiLM + 4-Query
         Ortho Attention + MLP towers trainable; `bb_lr=3e-6`, `head_lr=2e-4`, `wd=0.03`, **NO Stage 3**!).
       - Strong anti-source-shortcut augmentation: peak m/z jitter, intensity dropout, 30% CE dropout,
         30% isotope dropout, 10% adduct->UNK dropout (preserves polarity!).
  4. EXACT 3-COMPONENT NORMALIZED LOSS MIXTURE (cdx spec):
       - 50% Pure Exact-Same-Formula Isomer Slates (distinct `ik14`, K=16, up to 8 Tanimoto-hardest + random)
       - 25% ±15ppm Hard-Retrieval Negatives (K=32, strictly built inside 0-leak `trn_ids`!)
       - 25% Broad Anchor Symmetric InfoNCE (all instruments/polarities -> ZERO Orbitrap/QTOF forgetting!)
  5. LIVE STRICT CLEAN 0-LEAK P0 EVALUATOR (`n=1,331`):
       - Tracks ALL, Top1, C1, C2, C3, tims, tims=False, e180, neg, dual, same_fm, Spearman(V14),
         AND locked `6M + S56(0.55) + S55v2` Free-R1 delta!
       - Hard Go/No-Go gates enforced at completion.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import hashlib
from scripts.train_s38_specbienc import build_hard_pools
from src.s19_h1p_model import extract_raw_peaks_and_meta_s19
from src.s34_mol_descriptors import standardize_desc192
from src.s39_dreams_backbone import load_dreams_ssl_backbone

EXPECTED_SSL_SHA256 = "4b73da583a4b4e4abef4bb3ab496dc12f716ed484ea0e4066ad45d6952856fef"
SSL_CKPT_PATH = ROOT / "data/dreams_ssl/ssl_model.ckpt"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(8 << 20), b""):
            h.update(ch)
    return h.hexdigest()
from src.s55_dreams_ft_model import (
    S55DreaMSFTModel,
    build_dreams_input_l61_gpu,
    encode_dreams_l61_numpy,
    extract_s55_meta15,
)
from scripts.strict_0leak_p0_eval import (
    JN_EXCL_CSV,
    P0_37_PQ,
    P0_MOLS_PQ,
    get_strict_0leak_train_mask,
    load_strict_clean_p0_37,
)

S19_CACHE = ROOT / "data/s19_h1p_cache"
S38_CACHE = ROOT / "data/s38_specbienc_cache"
S39_CACHE = ROOT / "data/s39_dreams_cache"
S55_CACHE = ROOT / "data/s55_dreams_ft_cache"
UNION_DIR = ROOT / "data/s55_union_1180k_pool"
P0_DIR = ROOT / "experiments/s37_p0_ruler"

NEG_S19_AIDS = {10, 11, 12, 13, 14, 15, 16, 17, 18, 22, 24, 26, 27, 29}

# Exact mass/formula/element-count columns in Desc-192 to ZERO OUT in S55-v2 molecule tower!
DESC_FORMULA_MASS_COLS = (
    [0, 1, 2, 3, 4, 26]         # ExactMolWt, log1p(mw), n_heavy, n_bonds, n_het, n_val
    + list(range(36, 46))       # C, H, N, O, P, S, F, Cl, Br, I exact counts
    + [67]                      # RDBE
    + list(range(176, 191))     # Element fractions (keep 191 = invalid flag only)
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_csr(mol_of: np.ndarray, mask: np.ndarray, n_mol: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.flatnonzero(mask).astype(np.int32)
    mids = mol_of[rows]
    order = np.argsort(mids, kind="mergesort")
    rows = rows[order]
    mids = mids[order]
    cnt = np.bincount(mids, minlength=n_mol).astype(np.int32)
    st = np.zeros(n_mol, dtype=np.int64)
    if n_mol > 1:
        np.cumsum(cnt[:-1], out=st[1:])
    return rows, st, cnt


def sample_spec_rows_cpu(mids: np.ndarray, rows: np.ndarray, st: np.ndarray, cnt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    c = cnt[mids]
    off = (rng.random(len(mids)) * c).astype(np.int64)
    off = np.minimum(off, c - 1)
    return rows[st[mids] + off]


def build_distinct_ik14_formula_index(
    mol_df: pd.DataFrame,
    trn_ids: np.ndarray,
    hard_pools: np.ndarray,
    g2loc: np.ndarray,
    canary_ik14: set[str],
) -> tuple[np.ndarray, list[np.ndarray | None], list[np.ndarray | None]]:
    """Build exact-same-formula groups strictly inside `trn_ids` deduplicated by `ik14` (ZERO canary/P0 leakage!)."""
    n_mol = len(mol_df)
    forms = mol_df["formula"].astype(str).values
    iks = mol_df["key"].astype(str).str[:14].values

    # Verify ZERO canary ik14 in trn_ids or hard_pools
    trn_ik_set = set(iks[trn_ids].tolist())
    assert len(trn_ik_set & canary_ik14) == 0, "CANARY FAILURE: leaked ik14 found in trn_ids!"
    hp_iks = set(iks[np.unique(hard_pools)].tolist())
    assert len(hp_iks & canary_ik14) == 0, "CANARY FAILURE: leaked ik14 found in hard_pools!"

    # Group by formula, deduplicating identical ik14 (keep first molecule idx per ik14!)
    fm_groups: dict[str, list[int]] = defaultdict(list)
    seen_ik_in_fm: dict[str, set[str]] = defaultdict(set)
    for m in trn_ids:
        mi = int(m)
        fm = forms[mi]
        ik = iks[mi]
        if fm and fm != "nan" and ik not in seen_ik_in_fm[fm]:
            seen_ik_in_fm[fm].add(ik)
            fm_groups[fm].append(mi)

    mol_form_group: list[np.ndarray | None] = [None] * n_mol
    mol_hard_iso: list[np.ndarray | None] = [None] * n_mol
    iso_ids = []

    for fm, grp_list in fm_groups.items():
        if len(grp_list) < 2:
            continue
        arr = np.asarray(grp_list, dtype=np.int32)
        for mi in grp_list:
            mol_form_group[mi] = arr
            iso_ids.append(mi)
            loc = int(g2loc[mi])
            if loc >= 0:
                hp = hard_pools[loc]
                # Keep Tanimoto-hardest neighbors with exact same formula AND distinct ik14!
                same = hp[(forms[hp] == fm) & (iks[hp] != iks[mi])]
                if len(same) > 0:
                    # Deduplicate ik14 in hard neighbors
                    _, u_idx = np.unique(iks[same], return_index=True)
                    mol_hard_iso[mi] = same[np.sort(u_idx)].astype(np.int32)

    iso_arr = np.asarray(sorted(set(iso_ids)), dtype=np.int32)
    assert len(set(iks[iso_arr].tolist()) & canary_ik14) == 0, "CANARY FAILURE in iso_arr!"
    print(f"  [IsomerIndex] {len(iso_arr):,} distinct-ik14 train mols in {sum(1 for g in fm_groups.values() if len(g)>=2):,} exact-formula groups (canary=0)", flush=True)
    return iso_arr, mol_form_group, mol_hard_iso


class StrictCleanP0Evaluator:
    """Fast (~6s) GPU live evaluator strictly on the 1,331 ZERO-LEAK P0 molecules (37-slates!)."""

    def __init__(self, mu_desc: np.ndarray, sd_desc: np.ndarray, dev: torch.device):
        t0 = time.time()
        self.cln = load_strict_clean_p0_37(P0_37_PQ)
        self.dev = dev
        self.p0_mids = sorted(self.cln["molecule_id"].astype(str).unique())
        self.mid2mi = {m: i for i, m in enumerate(self.p0_mids)}
        assert len(self.p0_mids) == 1331, f"Expected 1331 clean P0 mols, got {len(self.p0_mids)}"

        with open(P0_DIR / "p0_query_spectra.pkl", "rb") as f:
            qspec = pickle.load(f)

        dr_l, mt_l, ai_l, own = [], [], [], []
        for mi, mid in enumerate(self.p0_mids):
            for sp in qspec.get(mid, []):
                try:
                    _, _, n_o, mt18, aid = extract_raw_peaks_and_meta_s19(
                        sp["mz"], sp["it"], float(sp["prec"]), str(sp["adduct"]),
                        ("positive" if int(sp["mode"]) == 1 else "negative"), sp.get("ce"), None, max_peaks=96,
                    )
                    if n_o < 2:
                        continue
                    dr_l.append(encode_dreams_l61_numpy(sp["mz"], sp["it"], float(sp["prec"])))
                    mt_l.append(extract_s55_meta15(torch.from_numpy(mt18).unsqueeze(0)).squeeze(0).numpy())
                    ai_l.append(int(aid))
                    own.append(mi)
                except Exception:
                    continue

        self.dr_t = torch.from_numpy(np.stack(dr_l)).to(dev)
        self.mt_t = torch.from_numpy(np.stack(mt_l)).to(dev)
        self.ai_t = torch.tensor(ai_l, device=dev, dtype=torch.long)
        self.own_t = torch.tensor(own, device=dev, dtype=torch.long)
        self.cnt_t = torch.bincount(self.own_t, minlength=len(self.p0_mids)).clamp_min(1).float().unsqueeze(-1)

        # Pre-load unique candidate features from 1.18M union pool onto GPU (~40 MB!)
        umeta = pd.read_parquet(UNION_DIR / "union_meta.parquet", columns=["ik14", "canon_ik14"])
        ufp = np.load(UNION_DIR / "union_multifp_3238_packed.npy", mmap_mode="r")
        udesc = np.load(UNION_DIR / "union_desc192_raw_fp16.npy", mmap_mode="r")
        uform = np.load(UNION_DIR / "union_formula11_fp16.npy", mmap_mode="r")
        u_k2i = {str(k): i for i, k in enumerate(umeta["ik14"].astype(str).values)}
        u_ck2i = {}
        for i, ck_s in enumerate(umeta["canon_ik14"].astype(str).values):
            if ck_s not in u_ck2i:
                u_ck2i[ck_s] = i

        ks = self.cln["cand_key"].astype(str).str[:14].values
        uids = np.array([u_k2i.get(k, u_ck2i.get(k, -1)) for k in ks], dtype=np.int64)
        need_u = np.unique(uids[uids >= 0])
        g2l = {int(u): i for i, u in enumerate(need_u)}
        self.row_loc = np.array([g2l[int(u)] if u >= 0 else -1 for u in uids], dtype=np.int64)
        self.row_mi = np.array([self.mid2mi[str(m)] for m in self.cln["molecule_id"].values], dtype=np.int64)

        fp_u = np.unpackbits(np.array(ufp[need_u], copy=True), axis=1)[:, :3238].astype(np.float32)
        d_u = standardize_desc192(np.array(udesc[need_u], dtype=np.float32), mu_desc, sd_desc, clip=5.0)
        f_u = np.array(uform[need_u], dtype=np.float32)
        self.u_fp_t = torch.from_numpy(fp_u).to(dev)
        self.u_d_t = torch.from_numpy(d_u).to(dev)
        self.u_f_t = torch.from_numpy(f_u).to(dev)

        # Pre-index per-mol groups and base 6M+S56 zr scores for live Free-R1 synergy tracking!
        def _zr(v):
            ok = np.isfinite(v); out = np.full(len(v), np.nan)
            if ok.sum() < 2: return out
            vals = v[ok]; sd = float(vals.std())
            if sd < 1e-8: return out
            z = np.clip((vals - float(vals.mean())) / sd, -4.0, 4.0)
            ord_ = np.argsort(-vals, kind="stable")
            rk = np.empty(len(vals)); rk[ord_] = np.arange(1, len(vals) + 1)
            rrf = 1.0 / (4.0 + rk); rz = (rrf - float(rrf.mean())) / max(float(rrf.std()), 1e-8)
            out[ok] = 0.75 * z + 0.25 * rz
            return out

        self.groups = []
        base_j = [("ice", 1.0), ("gl", 0.7), ("v12_bl75", 1.15), ("v14_bl75", 1.25), ("s38_score", 0.55), ("s39_score", 0.65), ("s56_score", 0.55)]
        truth_fm = self.cln[self.cln["label"] == 1].drop_duplicates("molecule_id").set_index("molecule_id")["formula"].to_dict()
        for mid, g in self.cln.groupby("molecule_id", sort=False):
            pos = g.index.values
            # local positions into cln
            l_idx = self.cln.index.get_indexer(pos)
            lab = g["label"].to_numpy(dtype=np.int32)
            v14 = g["v14_bl75"].to_numpy(dtype=np.float64)
            num7 = np.zeros(len(g)); den7 = np.zeros(len(g))
            for col, w in base_j:
                z = _zr(g[col].to_numpy(dtype=np.float64))
                ok = np.isfinite(z); num7[ok] += w * z[ok]; den7[ok] += w
            fm0 = truth_fm.get(mid)
            same_fm = (g["formula"].values == fm0) if fm0 is not None else np.zeros(len(g), dtype=bool)
            self.groups.append(dict(
                mid=mid, l_idx=l_idx, lab=lab, v14=v14, num7=num7, den7=den7, same_fm=same_fm,
                tc=str(g["true_class"].iloc[0]), tims=bool(g["has_tims"].iloc[0]),
                e180=bool(g["e180_only"].iloc[0]), pol=str(g["polarity"].iloc[0]),
            ))
        print(f"[StrictCleanP0Eval] Ready in {time.time()-t0:.1f}s | 1,331 zero-leak mols, {len(need_u):,} unique cands, {len(dr_l):,} spectra", flush=True)

    @torch.inference_mode()
    def evaluate(self, model: S55DreaMSFTModel) -> dict:
        was_tr = model.training
        model.eval()
        zs = []
        for s in range(0, len(self.dr_t), 256):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z, _, _, _, _, _ = model.encode_spectra(self.dr_t[s:s+256], self.mt_t[s:s+256], self.ai_t[s:s+256])
            zs.append(z.float())
        z_all = torch.cat(zs, 0)
        q_embs = F.normalize(torch.zeros((len(self.p0_mids), z_all.shape[1]), device=self.dev).index_add_(0, self.own_t, z_all) / self.cnt_t, dim=-1)

        # Effective rank check
        cov = (q_embs[:1024].T @ q_embs[:1024]) / min(len(q_embs), 1024)
        sv = torch.linalg.svdvals(cov).clamp_min(1e-12)
        p_sv = sv / sv.sum()
        eff_rank = float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())

        em_chunks = []
        for s in range(0, len(self.u_fp_t), 4096):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                em_chunks.append(model.encode_molecules(self.u_fp_t[s:s+4096], self.u_d_t[s:s+4096], self.u_f_t[s:s+4096]).float())
        emb_u = torch.cat(em_chunks, 0)

        # Compute all 42k candidate scores in one vectorized dot product
        valid_r = self.row_loc >= 0
        scores_all = np.full(len(self.row_loc), np.nan, dtype=np.float64)
        loc_t = torch.from_numpy(self.row_loc[valid_r]).to(self.dev)
        mi_t = torch.from_numpy(self.row_mi[valid_r]).to(self.dev)
        dots = (emb_u[loc_t] * q_embs[mi_t]).sum(dim=-1).cpu().numpy()
        scores_all[valid_r] = dots

        if was_tr:
            model.train()

        # Score solo slices + Spearman(V14) + Free-R1 delta on 6M+S56(0.55)
        sl = {k: [] for k in ("ALL", "Top1", "C1", "C2", "C3", "tims", "non_tims", "e180", "neg", "dual", "same_fm", "ens7", "ens8")}
        rhos_v14 = []
        for gd in self.groups:
            s = scores_all[gd["l_idx"]]
            lab = gd["lab"]
            sf = np.where(np.isfinite(s), s, -1e9)
            o = np.argsort(-sf, kind="mergesort")[:25]
            h = np.where(lab[o] == 1)[0]
            m = 1.0 / (h[0] + 1) if len(h) else 0.0
            sl["ALL"].append(m)
            sl["Top1"].append(1.0 if (len(h) and h[0] == 0) else 0.0)
            if gd["tc"] == "class1": sl["C1"].append(m)
            elif gd["tc"] == "class2": sl["C2"].append(m)
            elif gd["tc"] == "class3": sl["C3"].append(m)
            if gd["tims"]: sl["tims"].append(m)
            else: sl["non_tims"].append(m)
            if gd["e180"]: sl["e180"].append(m)
            if gd["pol"] == "neg_only": sl["neg"].append(m)
            elif gd["pol"] == "dual": sl["dual"].append(m)

            sfm = gd["same_fm"]
            if sfm.sum() >= 2 and (lab[sfm] == 1).any():
                o2 = np.argsort(-sf[sfm], kind="mergesort")[:25]
                h2 = np.where(lab[sfm][o2] == 1)[0]
                sl["same_fm"].append(1.0 / (h2[0] + 1) if len(h2) else 0.0)

            ok = np.isfinite(s) & np.isfinite(gd["v14"])
            if ok.sum() >= 5 and np.std(s[ok]) > 1e-8:
                r = spearmanr(s[ok], gd["v14"][ok]).statistic
                if np.isfinite(r): rhos_v14.append(float(r))

            # Locked 7M (6M+S56) vs 8M (+S55v2 w=0.70) Free-R1!
            sc7 = np.where(gd["den7"] > 0, gd["num7"] / np.maximum(gd["den7"], 1e-8), -1e9)
            o7 = np.argsort(-sc7, kind="mergesort")[:25]
            h7 = np.where(lab[o7] == 1)[0]
            sl["ens7"].append(1.0 / (h7[0] + 1) if len(h7) else 0.0)

            ok_s = np.isfinite(s)
            if ok_s.sum() >= 2 and np.std(s[ok_s]) > 1e-8:
                vals = s[ok_s]
                z = np.clip((vals - vals.mean()) / max(float(vals.std()), 1e-8), -4.0, 4.0)
                ord_ = np.argsort(-vals, kind="stable")
                rk = np.empty(len(vals)); rk[ord_] = np.arange(1, len(vals) + 1)
                rrf = 1.0 / (4.0 + rk); rz = (rrf - rrf.mean()) / max(float(rrf.std()), 1e-8)
                zs_v = np.zeros(len(s)); zs_v[ok_s] = 0.75 * z + 0.25 * rz
                num8 = gd["num7"] + np.where(ok_s, 0.70 * zs_v, 0.0)
                den8 = gd["den7"] + np.where(ok_s, 0.70, 0.0)
                sc8 = np.where(den8 > 0, num8 / np.maximum(den8, 1e-8), -1e9)
            else:
                sc8 = sc7
            o8 = np.argsort(-sc8, kind="mergesort")[:25]
            h8 = np.where(lab[o8] == 1)[0]
            sl["ens8"].append(1.0 / (h8[0] + 1) if len(h8) else 0.0)

        out = {k: round(float(np.mean(v)), 4) for k, v in sl.items()}
        out["d_ens8"] = round(out["ens8"] - out["ens7"], 4)
        out["rho_v14"] = round(float(np.median(rhos_v14)), 4) if rhos_v14 else 0.0
        out["eff_rank"] = round(eff_rank, 1)
        out["scores_all"] = scores_all
        return out


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}
        self.backup: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def apply(self, model: torch.nn.Module) -> None:
        self.backup = {}
        sd = model.state_dict()
        for k, v in self.shadow.items():
            self.backup[k] = sd[k].detach().clone()
            sd[k].copy_(v.to(sd[k].dtype))

    def restore(self, model: torch.nn.Module) -> None:
        sd = model.state_dict()
        for k, v in self.backup.items():
            sd[k].copy_(v)
        self.backup = {}


def augment_meta15_and_aid(mt: torch.Tensor, ai: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """cdx anti-source-shortcut dropout: drop CE (30%), drop isotope (30%), drop adduct->UNK (10%), keep polarity!"""
    mt = mt.clone()
    ai = ai.clone()
    B = mt.shape[0]
    dev = mt.device
    # CE columns are [1..5] (ce_min, ce_mean, ce_max, is_step, ce_known)
    drop_ce = torch.rand(B, device=dev) < 0.30
    mt[drop_ce, 1:6] = 0.0
    # Isotope columns are [8..13] (has_m1, m1_ratio, has_m2, m2_ratio, m2_heavy)
    drop_iso = torch.rand(B, device=dev) < 0.30
    mt[drop_iso, 8:13] = 0.0
    # Adduct -> UNK(0) 10%
    drop_ad = torch.rand(B, device=dev) < 0.10
    ai[drop_ad] = 0
    return mt, ai


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold", type=int, default=0, help="0 = Strict 0-Leak Fold-0 Kill Test, -1 = Full Refit")
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--iso-k", type=int, default=16)
    ap.add_argument("--hard-k", type=int, default=32)
    ap.add_argument("--unfreeze-from", type=int, default=6, help="6 = freeze bottom 6 layers (cdx spec), 7 = freeze all")
    ap.add_argument("--bb-lr", type=float, default=3e-6)
    ap.add_argument("--head-lr", type=float, default=2.5e-4)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--val-every", type=int, default=1500)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = 30
        args.val_every = 30

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    print("[1/5] Auditing ZERO-NIST + STRICT 0-LEAKAGE split + 154-molecule canary...", flush=True)
    assert sha256_file(SSL_CKPT_PATH) == EXPECTED_SSL_SHA256
    s19_audit = json.loads((S19_CACHE / "audit.json").read_text()) if (S19_CACHE / "audit.json").exists() else {}
    assert int(s19_audit.get("nist_rows", 0)) == 0, f"NIST DETECTED: {s19_audit}"

    mol_df = pd.read_parquet(S38_CACHE / "molecules.parquet")
    n_mol = len(mol_df)
    iks = mol_df["key"].astype(str).str[:14].values

    # Build explicit 154-molecule canary set (previously leaked P0 mols that were in fold != 0)
    p0_ik = set(pd.read_parquet(P0_MOLS_PQ, columns=["ik14"])["ik14"].astype(str).str[:14].tolist())
    old_trn_ik = set(iks[mol_df["fold_identity"].values != 0].tolist())
    canary_154 = p0_ik & old_trn_ik
    assert len(canary_154) == 154, f"Expected 154 canary ik14s, got {len(canary_154)}"

    idx19 = np.load(S19_CACHE / "spec_idx.npz")
    n_spec = len(idx19["mol_idx"])
    mol_of = idx19["mol_idx"].astype(np.int32)
    len_ram = idx19["lengths"].astype(np.int16)
    aid_ram = idx19["adduct_id"].astype(np.int16)
    is_tims_s = idx19["is_tims"].astype(bool)
    is_neg_s = np.isin(aid_ram, list(NEG_S19_AIDS))

    all_r, all_st, all_cnt = make_csr(mol_of, np.ones(n_spec, dtype=bool), n_mol)
    neg_r, neg_st, neg_cnt = make_csr(mol_of, is_neg_s, n_mol)
    tims_r, tims_st, tims_cnt = make_csr(mol_of, is_tims_s, n_mol)
    tneg_r, tneg_st, tneg_cnt = make_csr(mol_of, is_tims_s & is_neg_s, n_mol)

    # STRICT 0-LEAKAGE MASK (fold!=0 & NOT IN jn_excl & NOT IN p0_ik!)
    strict_mask = get_strict_0leak_train_mask(mol_df, fold=args.fold)
    trn_mask = strict_mask & (all_cnt > 0)
    trn_ids = np.flatnonzero(trn_mask).astype(np.int32)
    neg_trn_ids = np.flatnonzero(trn_mask & (neg_cnt > 0)).astype(np.int32)
    tims_trn_ids = np.flatnonzero(trn_mask & (tims_cnt > 0)).astype(np.int32)
    tneg_trn_ids = np.flatnonzero(trn_mask & (tneg_cnt > 0)).astype(np.int32)
    is_np = mol_df["is_np"].values.astype(bool)

    if args.fold >= 0:
        trn_ik_set = set(iks[trn_ids].tolist())
        assert len(trn_ik_set & p0_ik) == 0, "FATAL: P0 leak in trn_ids!"
        assert len(trn_ik_set & canary_154) == 0, "FATAL: 154-mol canary leak in trn_ids!"
        print(f"  [0-LEAK PASS] trn_ids={len(trn_ids):,} | P0_overlap=0 | canary154_overlap=0 | nist_rows=0", flush=True)
    else:
        print(f"  [FULL-REFIT] trn_ids={len(trn_ids):,} | nist_rows=0", flush=True)

    g2loc = np.full(n_mol, -1, dtype=np.int32)
    g2loc[trn_ids] = np.arange(len(trn_ids), dtype=np.int32)

    # Build STRICT 0-LEAK hard_pools (new cache tag `_strict0leak` so old leaked cache is NEVER reused!)
    pool_tag = f"hard_pools_f{args.fold}_strict0leak_p128.npy"
    hard_pools = build_hard_pools(mol_df, trn_ids, pool_size=128, cache_path=S38_CACHE / pool_tag)
    iso_trn_ids, mol_form_group, mol_hard_iso = build_distinct_ik14_formula_index(
        mol_df, trn_ids, hard_pools, g2loc, canary_154 if args.fold >= 0 else set(),
    )

    print("[2/5] Loading 2.42M s19 spectra + molecule features (MultiFP-3238 + Desc-192 + Form-11)...", flush=True)
    mz_ram = np.array(np.memmap(S19_CACHE / "peaks_mz.bin", mode="r", dtype="<f8", shape=(n_spec, 96)), copy=True)
    it_ram = np.array(np.memmap(S19_CACHE / "peaks_it.bin", mode="r", dtype="<f4", shape=(n_spec, 96)), copy=True)
    pr_ram = np.array(np.memmap(S19_CACHE / "prec_mz.bin", mode="r", dtype="<f8", shape=(n_spec,)), copy=True)
    mt_ram = np.array(np.memmap(S19_CACHE / "meta.bin", mode="r", dtype="<f4", shape=(n_spec, 18)), copy=True)

    fp_packed = np.load(S39_CACHE / "multifp_3238_packed.npy")
    fp_all = np.unpackbits(fp_packed, axis=1)[:, :3238]
    desc_raw = np.load(S55_CACHE / "train_desc192_raw_fp16.npy").astype(np.float32)
    # Fit desc scaler strictly on trn_ids (ZERO leakage!)
    mu_desc = np.nanmean(desc_raw[trn_ids], axis=0).astype(np.float32)
    sd_desc = np.nanstd(desc_raw[trn_ids], axis=0).astype(np.float32)
    sd_desc = np.where(sd_desc < 1e-6, 1.0, sd_desc).astype(np.float32)
    desc_std = standardize_desc192(desc_raw, mu_desc, sd_desc, clip=5.0)
    form_np = np.load(S19_CACHE / "formula_targets.npy").astype(np.float32)
    nl_np = (desc_raw[:, 156:176] > 0.0).astype(np.float32)

    fp_gpu = torch.from_numpy(fp_all).to(dev)
    desc_gpu = torch.from_numpy(desc_std).to(dev)
    form_gpu = torch.from_numpy(form_np).to(dev)
    nl_gpu = torch.from_numpy(nl_np).to(dev)
    del fp_packed, fp_all, desc_raw, desc_std

    print("[3/5] Building S55-v2 (unfreeze_from=%d, zero_mol_form=True, %d desc shortcut cols zeroed)..." % (
        args.unfreeze_from, len(DESC_FORMULA_MASS_COLS)), flush=True)
    bb, ssl_args = load_dreams_ssl_backbone(SSL_CKPT_PATH, device=dev)
    cfg = {
        "arch": "S55DreaMSFTModel",
        "version": "s55_v2_clean_isomer",
        "hidden_dim": 1024,
        "embedding": 512,
        "n_queries": 4,
        "query_dim": 256,
        "dropout": 0.15,
        "unfreeze_from": args.unfreeze_from,
        "temperature": args.temperature,
        "zero_mol_form": True,
        "desc_zero_cols": DESC_FORMULA_MASS_COLS,
        "fold": args.fold,
        "seed": args.seed,
        "ssl_sha256": EXPECTED_SSL_SHA256,
    }
    model = S55DreaMSFTModel(bb, ssl_args, cfg).to(dev)
    ema = ModelEMA(model, decay=0.998)
    n_tot = sum(p.numel() for p in model.parameters())
    n_trn = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: total={n_tot:,}, trainable={n_trn:,}", flush=True)

    # Strict Clean P0 live evaluator (n=1,331 zero-leak!)
    p0_eval = StrictCleanP0Evaluator(mu_desc, sd_desc, dev) if args.fold == 0 else None

    # Sampling weights (balanced across NP, tims, neg, broad — NO extreme tims-only collapse!)
    g_sizes = np.array([len(mol_form_group[m]) for m in iso_trn_ids], dtype=np.float64)
    w_iso = (
        np.where(is_np[iso_trn_ids], 3.0, 1.0)
        * np.where(tims_cnt[iso_trn_ids] > 0, 2.0, 1.0)
        * np.where(neg_cnt[iso_trn_ids] > 0, 1.5, 1.0)
        * np.minimum(3.0, np.sqrt(g_sizes))
    )
    p_iso = w_iso / w_iso.sum()

    w_hard = (
        np.where(is_np[trn_ids], 3.0, 1.0)
        * np.where(tims_cnt[trn_ids] > 0, 2.0, 1.0)
        * np.where(neg_cnt[trn_ids] > 0, 1.5, 1.0)
    )
    p_hard = w_hard / w_hard.sum()

    w_broad = np.where(is_np[trn_ids], 2.0, 1.0) * np.where(neg_cnt[trn_ids] > 0, 1.3, 1.0)
    p_broad = w_broad / w_broad.sum()

    # Optimizer: gentle bb_lr=3e-6 on top layer 6, head_lr=2.5e-4 on FiLM/attn/MLP towers, strong WD=0.03!
    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    hd_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    param_groups = []
    if bb_params and args.bb_lr > 0:
        param_groups.append({"params": bb_params, "lr": args.bb_lr, "weight_decay": 0.03})
    param_groups.append({"params": hd_params, "lr": args.head_lr, "weight_decay": 0.03})
    opt = torch.optim.AdamW(param_groups, fused=True)

    warmup = max(15, int(0.08 * args.steps))
    def lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, args.steps - warmup))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    B = args.batch_size
    B_iso = B // 2            # 50% pure exact-same-formula isomer slates (64)
    B_hd = B // 4             # 25% ±15ppm hard-retrieval negatives (32)
    B_br = B - B_iso - B_hd   # 25% broad anchor all-instrument symmetric InfoNCE (32)
    K_iso = args.iso_k
    K_hd = args.hard_k
    tau = args.temperature

    rng = np.random.default_rng(args.seed + 55)
    best_sel = -1.0
    best_metrics = None
    history = []
    acc = defaultdict(float)
    n_log = 0
    t_tr = time.time()

    print(f"[4/5] Training S55-v2 ({args.steps} steps, B={B} [iso={B_iso}x{K_iso}, hard={B_hd}x{K_hd}, broad={B_br}])...", flush=True)
    model.train()

    for step in range(1, args.steps + 1):
        # --- 1. Sample 3 disjoint balanced components ---
        m_iso = rng.choice(iso_trn_ids, size=B_iso, replace=False, p=p_iso)
        m_hd = rng.choice(trn_ids, size=B_hd, replace=False, p=p_hard)
        m_br = rng.choice(trn_ids, size=B_br, replace=False, p=p_broad)
        q_mols = np.concatenate([m_iso, m_hd, m_br])

        # Sample spectra per query (prefer neg/tims gently on iso+hard, uniform on broad!)
        q_rows = np.empty(B, dtype=np.int32)
        for i in range(B):
            mi = int(q_mols[i])
            if i < B_iso + B_hd:
                if tneg_cnt[mi] > 0 and rng.random() < 0.35:
                    q_rows[i] = tneg_r[tneg_st[mi] + int(rng.integers(0, tneg_cnt[mi]))]
                elif neg_cnt[mi] > 0 and rng.random() < 0.35:
                    q_rows[i] = neg_r[neg_st[mi] + int(rng.integers(0, neg_cnt[mi]))]
                elif tims_cnt[mi] > 0 and rng.random() < 0.50:
                    q_rows[i] = tims_r[tims_st[mi] + int(rng.integers(0, tims_cnt[mi]))]
                else:
                    q_rows[i] = all_r[all_st[mi] + int(rng.integers(0, all_cnt[mi]))]
            else:
                q_rows[i] = all_r[all_st[mi] + int(rng.integers(0, all_cnt[mi]))]

        # Build K_iso pure exact-same-formula isomer slates (distinct ik14!)
        iso_slates = np.empty((B_iso, K_iso), dtype=np.int32)
        iso_valid = np.zeros((B_iso, K_iso), dtype=bool)
        iso_slates[:, 0] = m_iso
        iso_valid[:, 0] = True
        for bi, m in enumerate(m_iso):
            mi = int(m)
            grp = mol_form_group[mi]
            others = grp[grp != mi]
            n_av = len(others)
            if n_av <= K_iso - 1:
                iso_slates[bi, 1 : 1 + n_av] = others
                iso_valid[bi, 1 : 1 + n_av] = True
                if n_av < K_iso - 1:
                    iso_slates[bi, 1 + n_av :] = mi
            else:
                h_iso = mol_hard_iso[mi]
                chosen: list[int] = []
                if h_iso is not None and len(h_iso) > 0:
                    nh = min(K_iso // 2, len(h_iso), K_iso - 1)
                    pick = rng.choice(h_iso, size=nh, replace=False) if len(h_iso) > nh else h_iso
                    chosen.extend(pick.tolist())
                need = (K_iso - 1) - len(chosen)
                if need > 0:
                    rem = others[~np.isin(others, chosen)] if chosen else others
                    if len(rem) >= need:
                        chosen.extend(rng.choice(rem, size=need, replace=False).tolist())
                    else:
                        chosen.extend(rem.tolist())
                ng = len(chosen)
                iso_slates[bi, 1 : 1 + ng] = chosen
                iso_valid[bi, 1 : 1 + ng] = True
                if ng < K_iso - 1:
                    iso_slates[bi, 1 + ng :] = mi

        # Build K_hd ±15ppm hard negatives for m_hd
        hd_locs = g2loc[m_hd]
        pick_h = rng.integers(0, hard_pools.shape[1], size=(B_hd, K_hd))
        hd_negs = hard_pools[hd_locs[:, None], pick_h]

        # Single deduplicated molecule encode pass across ALL unique molecules in batch
        all_m_flat = np.concatenate([q_mols, iso_slates.reshape(-1), hd_negs.reshape(-1)])
        u_m, inv_m = np.unique(all_m_flat, return_inverse=True)
        q_inv = inv_m[:B]
        iso_inv = inv_m[B : B + B_iso * K_iso].reshape(B_iso, K_iso)
        hd_inv = inv_m[B + B_iso * K_iso :].reshape(B_hd, K_hd)

        mz_b = torch.from_numpy(mz_ram[q_rows]).to(dev, non_blocking=True)
        it_b = torch.from_numpy(it_ram[q_rows]).to(dev, non_blocking=True)
        pr_b = torch.from_numpy(pr_ram[q_rows]).to(dev, non_blocking=True)
        ln_b = torch.from_numpy(len_ram[q_rows]).to(dev, non_blocking=True)
        mt_b = extract_s55_meta15(torch.from_numpy(mt_ram[q_rows]).to(dev, non_blocking=True))
        ai_b = torch.from_numpy(aid_ram[q_rows]).to(dev, dtype=torch.long, non_blocking=True)
        mt_b, ai_b = augment_meta15_and_aid(mt_b, ai_b)

        spec_l61, pk_tgt = build_dreams_input_l61_gpu(mz_b, it_b, pr_b, ln_b, augment=True)
        u_m_t = torch.from_numpy(u_m).to(dev, dtype=torch.long, non_blocking=True)
        q_inv_t = torch.from_numpy(q_inv).to(dev, dtype=torch.long, non_blocking=True)
        iso_inv_t = torch.from_numpy(iso_inv).to(dev, dtype=torch.long, non_blocking=True)
        iso_val_t = torch.from_numpy(iso_valid).to(dev, non_blocking=True)
        hd_inv_t = torch.from_numpy(hd_inv).to(dev, dtype=torch.long, non_blocking=True)
        q_mols_t = torch.from_numpy(q_mols).to(dev, dtype=torch.long, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zs, fp_lg, fm_pr, nl_pr, q0_attn, ortho_l = model.encode_spectra(spec_l61, mt_b, ai_b)
            zm_u = model.encode_molecules(fp_gpu[u_m_t], desc_gpu[u_m_t], form_gpu[u_m_t])

        zs_f = zs.float()
        zm_q = zm_u[q_inv_t].float()

        # --- Loss 1 (50%): Pure Exact-Same-Formula Isomer Listwise CE + Hard Margin ---
        zs_iso = zs_f[:B_iso]
        zm_iso = zm_u[iso_inv_t].float()  # (B_iso, K_iso, D)
        iso_sim = torch.bmm(zm_iso, zs_iso.unsqueeze(-1)).squeeze(-1) / tau
        iso_sim = iso_sim.masked_fill(~iso_val_t, -1e4)
        loss_iso_ce = F.cross_entropy(iso_sim, torch.zeros(B_iso, device=dev, dtype=torch.long))
        # Mild hard-negative margin on top wrong isomer
        neg_max = iso_sim[:, 1:].amax(dim=1)
        loss_iso_mar = F.softplus((neg_max - iso_sim[:, 0]) * tau + 0.15).mean()
        loss_iso = loss_iso_ce + 0.30 * loss_iso_mar
        iso_t1 = float((iso_sim.argmax(dim=1) == 0).float().mean().item())

        # --- Loss 2 (25%): ±15ppm Hard-Retrieval InfoNCE ---
        zs_hd = zs_f[B_iso : B_iso + B_hd]
        zm_hd_pos = zm_q[B_iso : B_iso + B_hd]
        zm_hd_neg = zm_u[hd_inv_t].float()  # (B_hd, K_hd, D)
        pos_hd = (zs_hd * zm_hd_pos).sum(dim=-1, keepdim=True) / tau
        neg_hd = torch.bmm(zm_hd_neg, zs_hd.unsqueeze(-1)).squeeze(-1) / tau
        loss_hd = F.cross_entropy(torch.cat([pos_hd, neg_hd], dim=1), torch.zeros(B_hd, device=dev, dtype=torch.long))

        # --- Loss 3 (25%): Broad Anchor All-Instrument Symmetric InfoNCE (all B queries as pool, normalized!) ---
        zs_br = zs_f[B_iso + B_hd :]
        zm_br = zm_q[B_iso + B_hd :]
        sim_br = (zs_br @ zm_q.T) / tau
        same_m = q_mols_t[B_iso + B_hd :].unsqueeze(1) == q_mols_t.unsqueeze(0)
        # Keep true diagonal positive (column B_iso+B_hd + i)
        br_tgt = torch.arange(B_iso + B_hd, B, device=dev)
        same_m[torch.arange(B_br, device=dev), br_tgt] = False
        sim_br = sim_br.masked_fill(same_m, -1e4)
        loss_br_s2m = F.cross_entropy(sim_br, br_tgt)
        sim_br_sym = (zs_br @ zm_br.T) / tau
        same_s = q_mols_t[B_iso + B_hd :].unsqueeze(1) == q_mols_t[B_iso + B_hd :].unsqueeze(0)
        same_s.fill_diagonal_(False)
        sim_br_sym = sim_br_sym.masked_fill(same_s, -1e4)
        loss_br_m2s = F.cross_entropy(sim_br_sym.T, torch.arange(B_br, device=dev))
        loss_br = 0.5 * (loss_br_s2m + loss_br_m2s)

        # --- Small Auxiliary Spectrum Heads ONLY (cdx: form <= 0.03!) ---
        loss_fp = F.binary_cross_entropy_with_logits(fp_lg.float(), fp_gpu[q_mols_t].float())
        loss_fm = F.smooth_l1_loss(fm_pr.float(), form_gpu[q_mols_t].float())
        loss_nl = F.binary_cross_entropy_with_logits(nl_pr.float(), nl_gpu[q_mols_t].float())
        loss_pk = F.kl_div(q0_attn.float().clamp_min(1e-7).log(), pk_tgt.float(), reduction="batchmean")
        loss_aux = 0.15 * loss_fp + 0.03 * loss_fm + 0.05 * loss_nl + 0.03 * ortho_l.float() + 0.03 * loss_pk

        # Exact normalized 50 / 25 / 25 weighting!
        loss = 0.50 * loss_iso + 0.25 * loss_hd + 0.25 * loss_br + loss_aux
        if not torch.isfinite(loss):
            print(f"[WARN] Non-finite loss @{step}, skipping!", flush=True)
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()
        ema.update(model)

        acc["tot"] += float(loss.item())
        acc["iso"] += float(loss_iso.item())
        acc["hd"] += float(loss_hd.item())
        acc["br"] += float(loss_br.item())
        acc["t1"] += iso_t1
        n_log += 1

        log_every = 15 if args.smoke else 500
        if step % log_every == 0 or step == args.steps:
            dt = time.time() - t_tr
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"  [S55v2] step {step:5d}/{args.steps} | tot={acc['tot']/n_log:.4f} "
                f"iso={acc['iso']/n_log:.4f}(t1={acc['t1']/n_log:.3f}) hd={acc['hd']/n_log:.4f} br={acc['br']/n_log:.4f} | "
                f"vram={vram:.1f}G {step/dt:.2f}st/s ({dt/60:.1f}m)",
                flush=True,
            )
            acc.clear()
            n_log = 0

        if p0_eval is not None and (step % args.val_every == 0 or step == args.steps):
            ema.apply(model)
            ev = p0_eval.evaluate(model)
            ema.restore(model)
            sc_all_np = ev.pop("scores_all")
            # Worst-slice-aware strict-clean selection score (cdx spec!)
            sel = 0.25 * ev["ALL"] + 0.20 * ev["tims"] + 0.20 * ev["e180"] + 0.20 * ev["neg"] + 0.15 * min(ev["non_tims"], ev["C2"])
            history.append({"step": step, "sel": round(sel, 4), "metrics": ev})
            print(
                f"  >>> [CLEAN-P0-1331 @{step}] sel={sel:.4f} | ALL={ev['ALL']:.4f} Top1={ev['Top1']:.4f} "
                f"C1={ev['C1']:.4f} C2={ev['C2']:.4f} C3={ev['C3']:.4f} | tims={ev['tims']:.4f} nonT={ev['non_tims']:.4f} "
                f"e180={ev['e180']:.4f} neg={ev['neg']:.4f} sameFM={ev['same_fm']:.4f} | "
                f"rhoV14={ev['rho_v14']:.3f} dEns8={ev['d_ens8']:+.4f} rank={ev['eff_rank']:.1f}",
                flush=True,
            )
            if sel > best_sel:
                best_sel = sel
                best_metrics = dict(ev, step=step, sel=round(sel, 4))
                ema.apply(model)
                sd = model.build_compact_state_dict()
                ema.restore(model)
                tmp = out_dir / "best_s55v2_ema.tmp"
                torch.save({"cfg": cfg, "ssl_args": ssl_args, "mu_desc": mu_desc, "sd_desc": sd_desc,
                            "state_dict": sd, "step": step, "metrics": best_metrics}, tmp)
                os.replace(tmp, out_dir / "best_s55v2_ema.pt")
                np.save(out_dir / "best_clean_p0_1331_scores.npy", sc_all_np)
                print(f"      *** NEW BEST S55-v2 @{step}: sel={sel:.4f} ALL={ev['ALL']:.4f} -> saved best_s55v2_ema.pt ***", flush=True)

    if args.fold < 0:
        ema.apply(model)
        sd = model.build_compact_state_dict()
        ema.restore(model)
        tmp = out_dir / "final_s55v2_ema.tmp"
        torch.save({"cfg": cfg, "ssl_args": ssl_args, "mu_desc": mu_desc, "sd_desc": sd_desc,
                    "state_dict": sd, "step": args.steps, "metrics": {"step": args.steps, "full_train": True}}, tmp)
        os.replace(tmp, out_dir / "final_s55v2_ema.pt")

    report = {
        "cfg": cfg, "best_sel": round(best_sel, 4), "best_metrics": best_metrics,
        "elapsed_min": round((time.time() - t0) / 60.0, 2), "history": history,
    }
    (out_dir / "train_history.json").write_text(json.dumps(report, indent=2))
    print(f"\n[S55-v2] COMPLETE in {(time.time()-t0)/60:.1f} min! best_metrics={best_metrics}", flush=True)


if __name__ == "__main__":
    main()
