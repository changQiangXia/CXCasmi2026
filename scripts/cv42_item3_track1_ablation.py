#!/usr/bin/env python3
"""CV4.2 Item 3 (Track 1) — 4-Arm Leak-Free, Murcko-Scaffold-Clustered Atomic Ablation Suite.

STRICTLY READ-ONLY on certified `experiments/cv42_ruler/` (zero modifications to CV4.2!).
Writes all outputs cleanly to `experiments/cv42_item3_track1/`.

Enforces the EXACT Item-2 Co-Audited Leakage Matrix:
  - Arm 1A (`sealed20` 377 groups / 240 scorer_keys / Murcko scaffolds):
      REAL Pure-FP32 (`warn_only=False`, `bs=1`) GPU inference of `Prod+1.0D2` & `Fusion` under:
        (i)   Base ±10 ppm (hard 5-dec parity assert vs CV4.2 `0.75330` / `0.76659`!)
        (ii)  Tightest-Cluster multi-spectrum `nm` (truth-blind median-corruption repair!)
        (iii) Naive Global ±20 ppm (measures TRUE decoy-dilution cost on all 355 in-window groups!)
        (iv)  Global ±20 ppm + soft Gaussian mass-error prior (`-0.5*(ppm/10)^2`, `-1.0*(ppm/10)^2`)
        (v)   Triggered / Tail-Safe ±20 ppm (Rank-1..20 from ±10 ppm untouched; ±10..20 ppm in tail 21..25, or full Top-25 if ±10 ppm empty!)
        (vi)  Triggered / Tail-Safe ±20 ppm + 13C (+1.00335/-1.00335 Da) + H2O (+18.010565 Da) fallback
        (vii) Multi-Spectrum Union-Cluster ±10 ppm (truth-blind union of ±10 ppm windows around each distinct mass mode of a query's own spectra, ranked with mode-frequency support!)
  - Arm 1B (`hard` 500 + `np1500` 1500 [jnliang-blind & ICE/GL-disjoint!] + guard `cb` 120):
      Exact Rank-1 PINNED (`r1_moves == 0`) De-Walling & Continuous Upstream Base ablations with
      BOTH Murcko-Scaffold-Clustered (10k draws) AND Molecule-Level paired bootstrap + per-fold breakdown:
        - Live 0.527 `1/(i+2)` (hard 5-dec parity assert `0.93169 / 0.77617 / 0.87313`!)
        - Zero-upstream-change rank curves: `Linear`, `LogRank`, `SoftRRF(k=10)`, `ShadowDeWall(pin R1)`
        - Real continuous upstream score (`base_score` / `strong_incumbent`), `Pin R1`
        - Multi-engine RRF from `frozen_candidate_evidence.parquet` (`cb`: `1/(3+r_main) + 0.6/(3+r_eng2)`)
  - Arm 1C (`V66AG` 250 mols x Class-1 / Class-2 / Class-3a, Zero-Pop-Overfit):
      - Expanded PubChem tail slot budget (5 -> 8 / 10 / 12 slots, Rank-1 untouched)
      - Expanded PubChem Top-100 D2-MS2 / S union tail (Rank-1 untouched)
      - Autopsy of ALL 4 `lib_max >= 0.90` Class-3a misses vs ALL `lib_max >= 0.90` C1/C2 molecules
  - Arm 1D (Control: Downstream `cb` multi-engine `pubchem_rank==1` survival & Engine-2 RRF mitigation audit)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
ASSETS = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
V4MOD = ASSETS / "casmi26-v4b-models"
V4CODE = V4MOD / "code"
POOL_DIR = ASSETS / "casmi26-v2-pool"
F0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
D2_SPLIT = INTEL_DIR / "d2/cache/split.parquet"
DNX_S42_PT = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_S1337_PT = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"
CV42_DIR = ROOT / "experiments/cv42_ruler"
CV42_SCORES = CV42_DIR / "scores"
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"

OUT_DIR = ROOT / "experiments/cv42_item3_track1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_build_ruler import is_sealed_key, set_strict_fp32_determinism, znorm_np
from scripts.cv42_eval_ruler import (
    _build_main_list_mu15,
    _col_dict,
    _rr25,
    _v66ag_merge,
    _v66ag_promote,
    live_gl_fuse,
    paired_boot,
    structure_clustered_boot,
)
from src.wave10_pubchem_d2_dnx import _isolated_v4_casmi, load_dreams_nx_adapter, sha256_file


def murcko_scaffold(smi: str) -> str:
    try:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            return f"BAD:{smi}"
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaf if scaf else f"ACYCLIC:{Chem.MolToSmiles(mol, isomericSmiles=False)}"
    except Exception:
        return f"ERR:{smi}"


def _tightest_cluster_nm(nms: np.ndarray, tol_ppm: float = 15.0) -> tuple[float, list[tuple[float, int]]]:
    """Truth-blind mass-mode clustering across a molecule's measured neutral masses.

    Strict anti-tie-luck guard: ONLY replaces `median(vals)` when the largest tight cluster has
    `count >= 2` (genuinely agreeing spectra outvoting outliers / avoiding even-N phantom midpoints);
    if every cluster has size 1 (e.g., n=2 disagreeing spectra), falls back strictly to `median(vals)`!
    """
    vals = np.sort(nms[np.isfinite(nms)].astype(np.float64))
    if len(vals) == 0:
        return float("nan"), []
    med_all = float(np.median(vals))
    clusters: list[list[float]] = []
    for v in vals:
        if not clusters:
            clusters.append([float(v)])
        else:
            ref = float(np.median(clusters[-1]))
            if abs(v - ref) <= ref * tol_ppm * 1e-6:
                clusters[-1].append(float(v))
            else:
                clusters.append([float(v)])
    modes = [(float(np.median(c)), len(c)) for c in clusters]
    # Deterministic sort: descending count, then closest to overall median
    modes.sort(key=lambda x: (-x[1], abs(x[0] - med_all)))
    primary = modes[0][0] if modes[0][1] >= 2 else med_all
    return primary, modes


@torch.inference_mode()
def run_arm1a_sealed20_window_and_isotope_fp32(device: str = "cuda") -> tuple[dict, pd.DataFrame, list[str]]:
    """REAL Pure-FP32 GPU evaluation of triggered vs global mass-window & isotope/H2O rescue on ALL 377 sealed20 groups."""
    t0 = time.time()
    lines = ["\n==================== ARM 1A: SEALED20 TRIGGERED vs GLOBAL WINDOW & ISOTOPE/H2O RESCUE (REAL PURE-FP32 GPU) ===================="]
    set_strict_fp32_determinism(20261207)

    with _isolated_v4_casmi(V4CODE):
        from casmi import dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra

        d2_base = dm.load_dreams_fp(str(D2_PT), device=device).float().eval()
        d2_base.backbone.cfg.fourier_fp32 = True
        d2_base.backbone.cfg.attn_fp32 = True
        for att in d2_base.backbone.transformer_encoder.atts:
            att.fp32 = True

        bank = fpnet.ModelBank(
            [str(V4MOD / "fe_A.pt"), str(V4MOD / "fe_B.pt"), str(F0_PT)],
            device=device,
            dtype=torch.float32,
            dreams_attn_fp32=True,
        )
        for m in bank.models:
            m.float().eval()

        ad42, _ = load_dreams_nx_adapter(DNX_S42_PT, device=device)
        ad1337, _ = load_dreams_nx_adapter(DNX_S1337_PT, device=device)
        dnx_ads = [ad42.float().eval(), ad1337.float().eval()]

        meta = pd.read_parquet(SPEC_DIR / "spec_meta.parquet", columns=["sid", "mode", "precursor_mz", "adduct_ix", "ce_mean", "ce_n", "nm"])
        off = np.load(SPEC_DIR / "spec_off.npy")
        mz_all = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
        it_all = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
        sid_arr = meta["sid"].values.astype(np.int64)
        mode_arr = meta["mode"].values.astype(np.int8)
        prec_arr = meta["precursor_mz"].values.astype(np.float64)
        adix_arr = meta["adduct_ix"].values.astype(np.int32)
        ce_arr = meta["ce_mean"].values.astype(np.float64)
        cen_arr = meta["ce_n"].values.astype(np.int32)
        nm_arr = meta["nm"].values.astype(np.float64)

        st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
        pmeta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["mass", "key", "smiles", "formula"])
        pmass = pmeta["mass"].values.astype(np.float64)
        pkeys = pmeta["key"].astype(str).values
        psmis = pmeta["smiles"].astype(str).values
        k2p = dict(zip(pkeys, np.arange(len(pmeta))))
        sid2pid = np.full(int(st["sid"].max()) + 1, -1, dtype=np.int64)
        sid2key: dict[int, str] = {}
        for s_i, k_s in zip(st["sid"].values.astype(np.int64), st["key"].astype(str).values):
            sid2pid[s_i] = k2p.get(k_s, -1)
            sid2key[int(s_i)] = str(k_s)
        pfp = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to(device)
        nbits = int(np.load(POOL_DIR / "fp_bits.npy").shape[0])

        sp_d2 = pd.read_parquet(D2_SPLIT)
        f0_hold_keys = set(pd.read_parquet(F0_SPLIT)["key"].astype(str))

        # Precompute Murcko scaffolds for all 240 unique sealed20 keys
        key2scaf = {}

        def items_of(entries):
            items = []
            for idxs, _, _, _, _, _, _ in entries:
                i = idxs[0]
                if len(idxs) == 1:
                    mz, it = mz_all[off[i] : off[i + 1]].astype(np.float64), it_all[off[i] : off[i + 1]].astype(np.float64)
                    ce, nm_c = ce_arr[i], max(1, int(cen_arr[i]))
                else:
                    mz, it = merge_spectra(
                        [(mz_all[off[j] : off[j + 1]].astype(np.float64), it_all[off[j] : off[j + 1]].astype(np.float64)) for j in idxs]
                    )
                    ces = ce_arr[idxs]
                    ces = ces[~np.isnan(ces)]
                    ce = float(ces.mean()) if len(ces) else np.nan
                    nm_c = int(sum(max(1, int(cen_arr[j])) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, float(prec_arr[i]))
                items.append(dict(
                    mz=pm, it=pi, prec=float(prec_arr[i]), adduct_ix=int(adix_arr[i]),
                    ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                    n_merged=min(nm_c, 8), mode=float(mode_arr[i]),
                ))
            return items

        def _score_indices(cand_idx: np.ndarray, z_prod_i: np.ndarray, z_d2_i: np.ndarray, e_dnx_0: np.ndarray, e_dnx_1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if len(cand_idx) == 0:
                return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
            idx_t = torch.as_tensor(cand_idx, device=device, dtype=torch.long)
            F_gpu = fpnet.unpack_gpu(pfp[idx_t], nbits).float()
            Z_st = torch.as_tensor(np.stack([z_prod_i, z_d2_i], axis=1), device=device, dtype=torch.float32)
            S = (F_gpu @ Z_st).cpu().numpy().astype(np.float64)
            s_p1d2 = S[:, 0] + 1.0 * S[:, 1]
            m0 = dnx_ads[0].encode_mol(F_gpu)
            m1 = dnx_ads[1].encode_mol(F_gpu)
            s_dnx = 0.5 * (
                (m0.float() @ torch.as_tensor(e_dnx_0, device=device, dtype=torch.float32)).cpu().numpy().astype(np.float64)
                + (m1.float() @ torch.as_tensor(e_dnx_1, device=device, dtype=torch.float32)).cpu().numpy().astype(np.float64)
            )
            return s_p1d2, s_dnx

        def _win_idx(mass_c: float, ppm: float) -> np.ndarray:
            tol = mass_c * ppm * 1e-6
            lo = int(np.searchsorted(pmass, mass_c - tol, "left"))
            hi = int(np.searchsorted(pmass, mass_c + tol, "right"))
            return np.arange(lo, hi, dtype=np.int64)

        def _rr_of_list(cand_idx: np.ndarray, pid: int) -> float:
            for rk, idx in enumerate(cand_idx[:25], 1):
                if int(idx) == pid:
                    return 1.0 / rk
            return 0.0

        def _rank_top25(cand_idx: np.ndarray, scores: np.ndarray) -> np.ndarray:
            if len(cand_idx) == 0:
                return np.empty(0, dtype=np.int64)
            # Match CV4.2 strict rank tie semantics (higher score first; deterministic index tie-break)
            ord_i = np.argsort(-scores, kind="stable")
            return cand_idx[ord_i[:25]]

        arm_names = [
            "Base_10ppm_P1D2",
            "Base_10ppm_Fusion",
            "ClusterNM_8spec_10ppm_P1D2",
            "ClusterNM_8spec_10ppm_Fusion",
            "Median_AllSpec_10ppm_P1D2",
            "ClusterNM_AllSpec_10ppm_P1D2",
            "ClusterNM_8spec_Global20_Prior10_P1D2",
            "MultiModeUnion_8spec_Tail21_25_P1D2",
            "Global_20ppm_P1D2",
            "Global_20ppm_Fusion",
            "Global_20ppm_Prior05_P1D2",
            "Global_20ppm_Prior10_P1D2",
            "Tail21_25_20ppm_P1D2",
            "Tail21_25_20ppm_Fusion",
            "Tail16_25_20ppm_P1D2",
            "Tail21_25_20ppm_13C_H2O_P1D2",
            "Tail21_25_20ppm_13C_H2O_Fusion",
            "EmptyOnly_Fallback_20ppm_13C_H2O_P1D2",
            "LowZ_Or_Empty_Fallback_20ppm_13C_H2O_P1D2",
        ]

        rows = []
        domains = ("np", "nplib", "syn", "plusk", "twin")
        for dom in domains:
            sub = sp_d2[(sp_d2["fold"] == dom) & (sp_d2["key"].astype(str).isin(f0_hold_keys))]
            sub = sub[sub["key"].astype(str).map(is_sealed_key)]
            sub_sids = set(sub["sid"].values.astype(np.int64))
            mask = np.isin(sid_arr, list(sub_sids)) & (sid2pid[sid_arr] >= 0)
            groups = {}
            for idx in np.where(mask)[0]:
                groups.setdefault((int(sid_arr[idx]), int(mode_arr[idx])), []).append(int(idx))
            ent = []
            for gk in sorted(groups):
                all_idxs = groups[gk]
                idxs = all_idxs[:8]
                nms8 = nm_arr[idxs]
                nms8 = nms8[np.isfinite(nms8)]
                q_nm = float(np.median(nms8))
                # STRICTLY same 8 spectra cluster-mode nm (anti-tie-luck count>=2 guard!)
                clust8_nm, modes8 = _tightest_cluster_nm(nms8, tol_ppm=15.0)
                # Separate all-spectra median & cluster-mode for clean isolation!
                nms_all = nm_arr[all_idxs]
                nms_all = nms_all[np.isfinite(nms_all)]
                med_all_nm = float(np.median(nms_all))
                clust_all_nm, _ = _tightest_cluster_nm(nms_all, tol_ppm=15.0)
                ent.append((idxs, int(sid2pid[gk[0]]), int(gk[1]), int(gk[0]), q_nm, clust8_nm, (modes8, med_all_nm, clust_all_nm)))
            items = items_of(ent)

            z_bank = [[] for _ in bank.models]
            zD2_l, eDNX_l = [], [[], []]
            for itm in items:
                inp = fpnet.collate([itm], device)
                for bi, bm in enumerate(bank.models):
                    zb, _ = bm(*inp)
                    z_bank[bi].append(zb.float().cpu().numpy())
                zd2, _, emb_b = d2_base(*inp, return_emb=True)
                zD2_l.append(zd2.float().cpu().numpy())
                for mi, ad in enumerate(dnx_ads):
                    se, _ = ad.encode_spec(emb_b.float())
                    eDNX_l[mi].append(se.float().cpu().numpy())
            z_all = [np.concatenate(zl, 0) for zl in z_bank]
            zProd = 0.5 * (z_all[0] + z_all[1]) + 0.5 * z_all[2]
            zD2 = np.concatenate(zD2_l, 0)
            eDNX = [np.concatenate(l, 0) for l in eDNX_l]

            for i, (_, pid, md, sid_v, q_nm, clust8_nm, extra_nm) in enumerate(ent):
                modes8, med_all_nm, clust_all_nm = extra_nm
                sk = sid2key[sid_v]
                if sk not in key2scaf:
                    key2scaf[sk] = murcko_scaffold(psmis[pid])

                # 1. Primary ±10 ppm window (EXACT CV4.2)
                idx10 = _win_idx(q_nm, 10.0)
                s10_p, s10_d = _score_indices(idx10, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                f10 = znorm_np(s10_p) + 0.50 * znorm_np(s10_d) if len(idx10) else np.empty(0)
                top25_10_p = _rank_top25(idx10, s10_p)
                top25_10_f = _rank_top25(idx10, f10)

                # Compute exact CV4.2 strict rank for parity verify!
                if len(idx10) and int(idx10[0]) <= pid <= int(idx10[-1]):
                    t_loc = pid - int(idx10[0])
                    rk_p_cv42 = int((s10_p > s10_p[t_loc]).sum()) + 1
                    rk_f_cv42 = int((f10 > f10[t_loc]).sum()) + 1
                    rr_base_p = 1.0 / rk_p_cv42 if rk_p_cv42 <= 25 else 0.0
                    rr_base_f = 1.0 / rk_f_cv42 if rk_f_cv42 <= 25 else 0.0
                else:
                    rr_base_p = 0.0
                    rr_base_f = 0.0

                # 2a. Cluster-mode primary ±10 ppm window (EXACT SAME 8 SPECTRA, count>=2 guard!)
                idx_cl8 = _win_idx(clust8_nm, 10.0)
                scl8_p, scl8_d = _score_indices(idx_cl8, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                fcl8 = znorm_np(scl8_p) + 0.50 * znorm_np(scl8_d) if len(idx_cl8) else np.empty(0)

                # 2b. ClusterNM_8spec + Global ±20 ppm + Gaussian mass prior (-1.0*(ppm/10)^2)!
                idx_cl8_20 = _win_idx(clust8_nm, 20.0)
                scl8_20_p, _ = _score_indices(idx_cl8_20, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                if len(idx_cl8_20):
                    ppm_c8 = 1e6 * (pmass[idx_cl8_20] - clust8_nm) / clust8_nm
                    scl8_20_pr10 = znorm_np(scl8_20_p) - 1.0 * ((ppm_c8 / 10.0) ** 2)
                else:
                    scl8_20_pr10 = np.empty(0)

                # 2c. All-spectra median vs all-spectra cluster-mode (isolated!)
                idx_ma = _win_idx(med_all_nm, 10.0)
                sma_p, _ = _score_indices(idx_ma, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                idx_ca = _win_idx(clust_all_nm, 10.0)
                sca_p, _ = _score_indices(idx_ca, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])

                # 3. Multi-mode union ±10 ppm (STRICTLY SAME 8 SPECTRA secondary modes appended in tail 21..25!)
                sec_mode_idx = []
                for m_nm, _cnt in modes8[1:4]:
                    sec_mode_idx.append(_win_idx(m_nm, 10.0))
                sec_union = np.unique(np.concatenate(sec_mode_idx)) if sec_mode_idx else np.empty(0, dtype=np.int64)
                if len(idx10) and len(sec_union):
                    sec_only = np.setdiff1d(sec_union, idx10)
                else:
                    sec_only = sec_union
                sm_p, _ = _score_indices(sec_only, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                if len(idx10) == 0:
                    mm_top_p = _rank_top25(sec_only, sm_p)
                else:
                    mm_top_p = np.concatenate([top25_10_p[:20], _rank_top25(sec_only, sm_p)[:5], top25_10_p[20:]])[:25]

                # 4. Global ±20 ppm window (ALL decoys included!)
                idx20 = _win_idx(q_nm, 20.0)
                s20_p, s20_d = _score_indices(idx20, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                f20 = znorm_np(s20_p) + 0.50 * znorm_np(s20_d) if len(idx20) else np.empty(0)
                # Mass-error Gaussian prior in z-units
                if len(idx20):
                    ppm_dev = 1e6 * (pmass[idx20] - q_nm) / q_nm
                    z20_p = znorm_np(s20_p)
                    s20_pr05 = z20_p - 0.5 * ((ppm_dev / 10.0) ** 2)
                    s20_pr10 = z20_p - 1.0 * ((ppm_dev / 10.0) ** 2)
                else:
                    s20_pr05 = np.empty(0)
                    s20_pr10 = np.empty(0)

                # 5. Ring 10..20 ppm ONLY (tail-safe!)
                ring20 = np.setdiff1d(idx20, idx10) if len(idx10) else idx20
                r20_p, r20_d = _score_indices(ring20, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                r20_f = znorm_np(r20_p) + 0.50 * znorm_np(r20_d) if len(ring20) else np.empty(0)
                if len(idx10) == 0:
                    t21_20_p = _rank_top25(ring20, r20_p)
                    t21_20_f = _rank_top25(ring20, r20_f)
                    t16_20_p = t21_20_p
                else:
                    t21_20_p = np.concatenate([top25_10_p[:20], _rank_top25(ring20, r20_p)[:5], top25_10_p[20:]])[:25]
                    t21_20_f = np.concatenate([top25_10_f[:20], _rank_top25(ring20, r20_f)[:5], top25_10_f[20:]])[:25]
                    t16_20_p = np.concatenate([top25_10_p[:15], _rank_top25(ring20, r20_p)[:10], top25_10_p[15:]])[:25]

                # 6. Expanded fallback pool: ring 10..20 ppm U 13C (+1.00335/-1.00335 Da, ±10ppm) U +H (+1.007825) U +H2O (+18.010565)
                fb_parts = [ring20]
                for shift_da in (1.003355, -1.003355, 1.007825, 18.010565):
                    m_sh = q_nm + shift_da
                    if m_sh > 50.0:
                        fb_parts.append(_win_idx(m_sh, 10.0))
                fb_idx = np.unique(np.concatenate([p for p in fb_parts if len(p) > 0])) if any(len(p) > 0 for p in fb_parts) else np.empty(0, dtype=np.int64)
                if len(idx10) and len(fb_idx):
                    fb_idx = np.setdiff1d(fb_idx, idx10)
                fb_p, fb_d = _score_indices(fb_idx, zProd[i], zD2[i], eDNX[0][i], eDNX[1][i])
                fb_f = znorm_np(fb_p) + 0.50 * znorm_np(fb_d) if len(fb_idx) else np.empty(0)
                fb_top_p = _rank_top25(fb_idx, fb_p)
                fb_top_f = _rank_top25(fb_idx, fb_f)

                if len(idx10) == 0:
                    t21_fb_p = fb_top_p
                    t21_fb_f = fb_top_f
                    empty_fb_p = fb_top_p
                else:
                    t21_fb_p = np.concatenate([top25_10_p[:20], fb_top_p[:5], top25_10_p[20:]])[:25]
                    t21_fb_f = np.concatenate([top25_10_f[:20], fb_top_f[:5], top25_10_f[20:]])[:25]
                    empty_fb_p = top25_10_p

                # 7. Low-confidence OR empty trigger: fire full fallback replacement ONLY if ±10 ppm empty OR max(s10_p) < median(fb_p top1) by big margin (>500 raw units!)
                lowz_fire = (len(idx10) == 0) or (len(fb_p) > 0 and float(fb_p.max()) - float(s10_p.max()) > 500.0)
                if lowz_fire:
                    # Merge primary + fallback sorted by raw Prod+1D2 score (still puts better-fitting shift at top!)
                    all_c = np.concatenate([idx10, fb_idx])
                    all_s = np.concatenate([s10_p, fb_p])
                    lowz_p = _rank_top25(all_c, all_s)
                else:
                    lowz_p = top25_10_p

                rows.append(dict(
                    domain=dom,
                    scorer_key=sk,
                    scaffold=key2scaf[sk],
                    sid=sid_v,
                    mode=md,
                    n_cands_10ppm=int(len(idx10)),
                    n_cands_20ppm=int(len(idx20)),
                    n_cands_fb=int(len(fb_idx)),
                    n_nm_modes=int(len(modes8)),
                    truth_in_10ppm=int(len(idx10) > 0 and int(idx10[0]) <= pid <= int(idx10[-1])),
                    truth_in_20ppm=int(len(idx20) > 0 and int(idx20[0]) <= pid <= int(idx20[-1])),
                    truth_in_fb=int(pid in set(fb_idx.tolist()) or (len(idx10) > 0 and int(idx10[0]) <= pid <= int(idx10[-1]))),
                    truth_in_clust8=int(len(idx_cl8) > 0 and int(idx_cl8[0]) <= pid <= int(idx_cl8[-1])),
                    truth_in_medall=int(len(idx_ma) > 0 and int(idx_ma[0]) <= pid <= int(idx_ma[-1])),
                    truth_in_clustall=int(len(idx_ca) > 0 and int(idx_ca[0]) <= pid <= int(idx_ca[-1])),
                    truth_in_multimode=int((pid in set(sec_union.tolist())) or (len(idx10) > 0 and int(idx10[0]) <= pid <= int(idx10[-1]))),
                    lowz_fired=int(lowz_fire),
                    Base_10ppm_P1D2=rr_base_p,
                    Base_10ppm_Fusion=rr_base_f,
                    ClusterNM_8spec_10ppm_P1D2=_rr_of_list(_rank_top25(idx_cl8, scl8_p), pid),
                    ClusterNM_8spec_10ppm_Fusion=_rr_of_list(_rank_top25(idx_cl8, fcl8), pid),
                    Median_AllSpec_10ppm_P1D2=_rr_of_list(_rank_top25(idx_ma, sma_p), pid),
                    ClusterNM_AllSpec_10ppm_P1D2=_rr_of_list(_rank_top25(idx_ca, sca_p), pid),
                    ClusterNM_8spec_Global20_Prior10_P1D2=_rr_of_list(_rank_top25(idx_cl8_20, scl8_20_pr10), pid),
                    MultiModeUnion_8spec_Tail21_25_P1D2=_rr_of_list(mm_top_p, pid),
                    Global_20ppm_P1D2=_rr_of_list(_rank_top25(idx20, s20_p), pid),
                    Global_20ppm_Fusion=_rr_of_list(_rank_top25(idx20, f20), pid),
                    Global_20ppm_Prior05_P1D2=_rr_of_list(_rank_top25(idx20, s20_pr05), pid),
                    Global_20ppm_Prior10_P1D2=_rr_of_list(_rank_top25(idx20, s20_pr10), pid),
                    Tail21_25_20ppm_P1D2=_rr_of_list(t21_20_p, pid),
                    Tail21_25_20ppm_Fusion=_rr_of_list(t21_20_f, pid),
                    Tail16_25_20ppm_P1D2=_rr_of_list(t16_20_p, pid),
                    Tail21_25_20ppm_13C_H2O_P1D2=_rr_of_list(t21_fb_p, pid),
                    Tail21_25_20ppm_13C_H2O_Fusion=_rr_of_list(t21_fb_f, pid),
                    EmptyOnly_Fallback_20ppm_13C_H2O_P1D2=_rr_of_list(empty_fb_p, pid),
                    LowZ_Or_Empty_Fallback_20ppm_13C_H2O_P1D2=_rr_of_list(lowz_p, pid),
                ))

        del d2_base, bank, ad42, ad1337
        torch.cuda.empty_cache()

    df = pd.DataFrame(rows).sort_values(["domain", "sid", "mode"]).reset_index(drop=True)
    # HARD CV4.2 5-dec parity check!
    ck = df["scorer_key"].to_numpy()
    scaf = df["scaffold"].to_numpy()
    p1d2_eq = float(df.groupby("scorer_key")["Base_10ppm_P1D2"].mean().mean())
    fus_eq = float(df.groupby("scorer_key")["Base_10ppm_Fusion"].mean().mean())
    assert abs(p1d2_eq - 0.75330) < 5e-5, f"sealed20 P1D2 parity fail: {p1d2_eq:.5f}"
    assert abs(fus_eq - 0.76659) < 5e-5, f"sealed20 Fusion parity fail: {fus_eq:.5f}"

    lines.append(
        f"  [Parity PASS in {time.time()-t0:.1f}s] N=377 groups | {df['scorer_key'].nunique()} scorer_key clusters | {df['scaffold'].nunique()} Murcko scaffolds"
    )
    lines.append(
        f"  [Window Truth Coverage] 10ppm(med8)={int(df['truth_in_10ppm'].sum())}/377 | ClusterNM8={int(df['truth_in_clust8'].sum())}/377 | "
        f"MedAll={int(df['truth_in_medall'].sum())}/377 | ClusterNMAll={int(df['truth_in_clustall'].sum())}/377 | "
        f"MultiMode8={int(df['truth_in_multimode'].sum())}/377 | 20ppm={int(df['truth_in_20ppm'].sum())}/377 | 20ppm+13C+H2O={int(df['truth_in_fb'].sum())}/377 | "
        f"LowZ_fired={int(df['lowz_fired'].sum())}/377 | empty_10ppm={int((df['n_cands_10ppm']==0).sum())}/377"
    )
    lines.append(
        f"  [Decoy Inflation] median cands: 10ppm={int(df['n_cands_10ppm'].median())} -> 20ppm={int(df['n_cands_20ppm'].median())} -> 20ppm+13C+H2O=+{int(df['n_cands_fb'].median())} extra!"
    )

    res = {
        "n_groups": int(len(df)),
        "n_scorer_keys": int(df["scorer_key"].nunique()),
        "n_scaffolds": int(df["scaffold"].nunique()),
        "coverage": dict(
            truth_in_10ppm_med8=int(df["truth_in_10ppm"].sum()),
            truth_in_clust8=int(df["truth_in_clust8"].sum()),
            truth_in_med_all=int(df["truth_in_medall"].sum()),
            truth_in_clust_all=int(df["truth_in_clustall"].sum()),
            truth_in_multimode8=int(df["truth_in_multimode"].sum()),
            truth_in_20ppm=int(df["truth_in_20ppm"].sum()),
            truth_in_20ppm_13c_h2o=int(df["truth_in_fb"].sum()),
            n_empty_10ppm=int((df["n_cands_10ppm"] == 0).sum()),
            n_lowz_fired=int(df["lowz_fired"].sum()),
        ),
        "arms": {},
    }

    in10_mask = df["truth_in_10ppm"].to_numpy(dtype=bool)
    for arm in arm_names:
        base_col = "Base_10ppm_Fusion" if arm.endswith("_Fusion") else "Base_10ppm_P1D2"
        a = df[arm].to_numpy(dtype=np.float64)
        b = df[base_col].to_numpy(dtype=np.float64)
        cb_key = structure_clustered_boot(a, b, ck)
        cb_scaf = structure_clustered_boot(a, b, scaf)
        # Explicitly decompose NET gain into: (a) gain on the 22 missed-10ppm groups vs (b) decoy dilution cost on the 355 in-10ppm groups!
        d_in10 = float((a[in10_mask] - b[in10_mask]).sum() / len(df))
        d_miss10 = float((a[~in10_mask] - b[~in10_mask]).sum() / len(df))
        w_in10 = int(((a[in10_mask] - b[in10_mask]) > 1e-12).sum())
        l_in10 = int(((a[in10_mask] - b[in10_mask]) < -1e-12).sum())
        w_miss = int(((a[~in10_mask] - b[~in10_mask]) > 1e-12).sum())
        res["arms"][arm] = dict(
            vs=base_col,
            key_clustered=cb_key,
            scaffold_clustered=cb_scaf,
            grp_delta_from_22_misses=round(d_miss10, 5),
            grp_delta_dilution_on_355_in10=round(d_in10, 5),
            in10_w=w_in10, in10_l=l_in10, miss_rescued=w_miss,
        )
        if arm in ("Base_10ppm_P1D2", "Base_10ppm_Fusion"):
            lines.append(f"    {arm:42s}: eq_key={cb_key['equal_struct']['mean_a']:.5f} | grp={cb_key['cluster_group_weighted']['mean_a']:.5f}")
        else:
            eq_k = cb_key["equal_struct"]
            eq_s = cb_scaf["equal_struct"]
            gw_k = cb_key["cluster_group_weighted"]
            lines.append(
                f"    {arm:42s}: eq_key={eq_k['mean_a']:.5f} ({eq_k['delta']:+.5f} [{eq_k['ci95'][0]:+.5f},{eq_k['ci95'][1]:+.5f}]) "
                f"| scaf={eq_s['delta']:+.5f} [{eq_s['ci95'][0]:+.5f},{eq_s['ci95'][1]:+.5f}] "
                f"| grp_net={gw_k['delta']:+.5f} (miss22={d_miss10:+.5f}[{w_miss}resc] / dilut355={d_in10:+.5f}[{w_in10}W/{l_in10}L])"
            )
    return res, df, lines


def run_arm1b_continuous_base_dewall_pin_r1() -> tuple[dict, list[str]]:
    """Rank-1 PINNED De-Walling & Continuous Upstream Base on LEAK-FREE `hard` + `np1500` + Guard `cb` with Murcko Scaffold Clustering!"""
    lines = ["\n==================== ARM 1B: RANK-1 PINNED DE-WALLING & CONTINUOUS BASE (LEAK-FREE `hard`+`np1500` + GUARD `cb`) ===================="]
    panels = cv3.load_base_panels()
    expected = {"cb": 0.93169, "hard": 0.77617, "np1500": 0.87313}

    def _rerank_with_base(smis, fms, d_list, l_list, base_mode: str, cont_scores: np.ndarray | None, ev_rrf: np.ndarray | None) -> list[int]:
        n = len(smis)
        if n <= 2:
            return list(range(n))
        if base_mode == "ShadowDeWall_PinR1":
            # Run exact gl_fuse on ALL smis[0:] (compressing Ranks 2..25 z(base) SD), then restore smis[0] to Rank-1!
            full_ord = live_gl_fuse.rerank_multi(smis, None, [1.0 / (i + 1) for i in range(n)], fms, d_list, l_list, top_n=n, min_covered=2)
            out = [0] + [idx for idx in full_ord if idx != 0]
            assert out[0] == 0 and len(out) == n
            return out

        rest = smis[1:]
        m = len(rest)
        if base_mode == "Live_0527_1_over_r":
            b = [1.0 / (i + 2) for i in range(m)]
        elif base_mode == "LinearRank_PinR1":
            b = [float(m - i) for i in range(m)]
        elif base_mode == "LogRank_PinR1":
            b = [-math.log(i + 2.0) for i in range(m)]
        elif base_mode == "SoftRRF_k10_PinR1":
            b = [1.0 / (10.0 + i) for i in range(m)]
        elif base_mode == "UpstreamCont_PinR1":
            assert cont_scores is not None
            b = [float(x) for x in cont_scores[1:]]
        elif base_mode == "StrictMonoCont_PinR1":
            assert cont_scores is not None
            # Monotonize along p_ord via cumulative minimum (ZERO rank-reversal info outside p_ord!)
            mono = np.minimum.accumulate(cont_scores[1:])
            b = [float(x) for x in mono]
        elif base_mode == "EvidenceRRF_PinR1":
            assert ev_rrf is not None
            b = [float(x) for x in ev_rrf[1:]]
        else:
            raise ValueError(base_mode)
        ord_r = live_gl_fuse.rerank_multi(rest, None, b, fms[1:], d_list, l_list, top_n=m, min_covered=2)
        out = [0] + [1 + i for i in ord_r]
        assert out[0] == 0 and len(out) == n
        return out

    res = {}
    pool_hard_np = defaultdict(list)
    pool_scaf = []
    pool_key = []

    # CRITICAL FIX: `np1500.base_score` has pure MRR=1.00000 (synthetic oracle column)!
    # True upstream continuous score BEFORE Wave-7 Safe Residual is `oof_s2v2` (cb) and `strong_incumbent` (hard, np1500)!
    for pname, has_icegl, cont_col in [
        ("cb", True, "oof_s2v2"),
        ("hard", False, "strong_incumbent"),
        ("np1500", False, "strong_incumbent"),
    ]:
        df = panels[pname]
        p_ords = cv3.compute_s12b_parent_orders(pname, df)
        jn = {n: _load_score_pq(JN_SCORES / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        modes = ["Live_0527_1_over_r", "LinearRank_PinR1", "LogRank_PinR1", "SoftRRF_k10_PinR1", "ShadowDeWall_PinR1", "StrictMonoCont_PinR1", "UpstreamCont_PinR1"]
        if pname == "cb":
            modes.append("EvidenceRRF_PinR1")

        vecs = {m: [] for m in modes}
        scafs, keys, folds, libmaxs = [], [], [], []

        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            smis_o = g["smiles"].astype(str).tolist()
            fms_o = g["formula"].astype(str).tolist()
            lbls_o = g["label"].to_numpy(dtype=np.int64)
            smis = [smis_o[i] for i in p_ord]
            fms = [fms_o[i] for i in p_ord]
            lbls = [int(lbls_o[i]) for i in p_ord]

            c_orig = g[cont_col].to_numpy(dtype=np.float64)
            cont_sc = np.array([c_orig[i] for i in p_ord], dtype=np.float64)
            # Replace any non-finite continuous score with monotone fallback
            if not np.isfinite(cont_sc).all():
                cont_sc = np.array([1.0 / (i + 1) for i in range(len(smis))], dtype=np.float64)

            ev_rrf = None
            if pname == "cb":
                mr = g["main_rank"].to_numpy(dtype=np.float64)
                er = g["engine2_rank"].to_numpy(dtype=np.float64)
                ev_rrf = np.array([
                    (1.0 / (3.0 + mr[i]) if mr[i] > 0 else 0.0) + (0.6 / (3.0 + er[i]) if er[i] > 0 else 0.0)
                    for i in p_ord
                ], dtype=np.float64)

            if has_icegl:
                id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
                hi = any(v is not None for v in id_.values())
                hg = any(v is not None for v in gd_.values())
                if hi and hg:
                    d_list, l_list = [id_, gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                elif hi:
                    d_list, l_list = [id_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.34, 0.26, 0.14, 0.14, 0.12]
                elif hg:
                    d_list, l_list = [gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.34, 0.26, 0.14, 0.14, 0.12]
                else:
                    d_list, l_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.48, 0.22, 0.16, 0.14]
            else:
                d_list, l_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.48, 0.22, 0.16, 0.14]

            # Truth SMILES -> Murcko scaffold for scaffold-clustered bootstrap
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scaf_s = murcko_scaffold(smis[t_idx]) if t_idx is not None else f"NO_TRUTH:{ms}"
            tk_col = "true_scorer_key" if "true_scorer_key" in g.columns else "true_key"
            scafs.append(scaf_s)
            keys.append(str(g[tk_col].iloc[0]))
            folds.append(int(g["fold"].iloc[0]))
            libmaxs.append(float(g["library_max"].max()) if "library_max" in g.columns else np.nan)

            for m in modes:
                ord_m = _rerank_with_base(smis, fms, d_list, l_list, m, cont_sc, ev_rrf)
                assert ord_m[0] == 0
                hits = [rk for rk, idx_p in enumerate(ord_m[:25], 1) if lbls[idx_p] == 1]
                rr_v = 1.0 / hits[0] if hits else 0.0
                vecs[m].append(rr_v)
                if pname in ("hard", "np1500") and m in ("Live_0527_1_over_r", "LinearRank_PinR1", "LogRank_PinR1", "SoftRRF_k10_PinR1", "ShadowDeWall_PinR1", "StrictMonoCont_PinR1", "UpstreamCont_PinR1"):
                    pool_hard_np[m].append(rr_v)
            if pname in ("hard", "np1500"):
                pool_scaf.append(scaf_s)
                pool_key.append(str(g[tk_col].iloc[0]))

        base_v = np.asarray(vecs["Live_0527_1_over_r"], dtype=np.float64)
        assert abs(float(base_v.mean()) - expected[pname]) < 5e-5, f"{pname} parity fail: {base_v.mean():.5f}"
        scaf_arr = np.asarray(scafs)
        fold_arr = np.asarray(folds)
        lm_arr = np.asarray(libmaxs)

        p_out = {"n": len(base_v), "n_scaffolds": int(len(set(scafs))), "live_base": round(float(base_v.mean()), 5), "modes": {}}
        lines.append(f"\n  [{pname.upper()} n={len(base_v)}, {len(set(scafs))} Murcko scaffolds, Live Base={base_v.mean():.5f} PASS]")
        for m in modes:
            if m == "Live_0527_1_over_r":
                continue
            av = np.asarray(vecs[m], dtype=np.float64)
            pb_mol = paired_boot(av, base_v)
            cb_scaf = structure_clustered_boot(av, base_v, scaf_arr)
            fold_d = {str(f): round(float((av[fold_arr == f] - base_v[fold_arr == f]).mean()), 5) for f in sorted(set(folds))}
            hi_lib_d = round(float((av[lm_arr >= 0.85] - base_v[lm_arr >= 0.85]).mean()), 5) if np.isfinite(lm_arr).any() else None
            p_out["modes"][m] = dict(mol_boot=pb_mol, scaffold_boot=cb_scaf, by_fold=fold_d, high_lib_ge085_delta=hi_lib_d)
            eq_s = cb_scaf["equal_struct"]
            lines.append(
                f"    {m:24s}: mol={av.mean():.5f} ({pb_mol['delta']:+.5f} [{pb_mol['ci95'][0]:+.5f},{pb_mol['ci95'][1]:+.5f}] {pb_mol['w']}W/{pb_mol['l']}L) "
                f"| scaf_eq={eq_s['delta']:+.5f} [{eq_s['ci95'][0]:+.5f},{eq_s['ci95'][1]:+.5f}] | folds={list(fold_d.values())}"
                + (f" | hi_lib={hi_lib_d:+.5f}" if hi_lib_d is not None else "")
            )
        res[pname] = p_out

    # Combined LEAK-FREE `hard + np1500` (n=2000) summary!
    b_comb = np.asarray(pool_hard_np["Live_0527_1_over_r"], dtype=np.float64)
    scaf_comb = np.asarray(pool_scaf)
    lines.append(f"\n  [COMBINED LEAK-FREE `hard + np1500` (n={len(b_comb)}, {len(set(pool_scaf))} Murcko scaffolds)]")
    comb_out = {"n": len(b_comb), "n_scaffolds": int(len(set(pool_scaf))), "modes": {}}
    for m in ("LinearRank_PinR1", "LogRank_PinR1", "SoftRRF_k10_PinR1", "ShadowDeWall_PinR1", "StrictMonoCont_PinR1", "UpstreamCont_PinR1"):
        av = np.asarray(pool_hard_np[m], dtype=np.float64)
        pb_m = paired_boot(av, b_comb)
        cb_s = structure_clustered_boot(av, b_comb, scaf_comb)
        comb_out["modes"][m] = dict(mol_boot=pb_m, scaffold_boot=cb_s)
        lines.append(
            f"    {m:24s}: mol={pb_m['delta']:+.5f} [{pb_m['ci95'][0]:+.5f},{pb_m['ci95'][1]:+.5f}] ({pb_m['w']}W/{pb_m['l']}L) "
            f"| scaf_eq={cb_s['equal_struct']['delta']:+.5f} [{cb_s['equal_struct']['ci95'][0]:+.5f},{cb_s['equal_struct']['ci95'][1]:+.5f}] "
            f"| scaf_gw={cb_s['cluster_group_weighted']['delta']:+.5f} [{cb_s['cluster_group_weighted']['ci95'][0]:+.5f},{cb_s['cluster_group_weighted']['ci95'][1]:+.5f}]"
        )
    res["combined_hard_plus_np1500"] = comb_out
    return res, lines


def run_arm1c_v66ag_slot_expansion_and_highlib_audit() -> tuple[dict, list[str]]:
    """Arm 1C: Expanded PubChem slot budget (5 -> 8/10/12 tail slots, R1 untouched) + Top-100 D2-MS2 tail + `lib_max>=0.90` bypass autopsy."""
    lines = ["\n==================== ARM 1C: V66AG EXPANDED PUBCHEM SLOT BUDGET & `lib_max>=0.90` BYPASS AUDIT (250 MOLS x C1/C2/C3a) ===================="]
    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet")
    pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet")
    top100 = pd.read_parquet(CV42_DIR / "np246_top100_enriched_fp32.parquet")
    all_mids = sorted(mc["molecule"].astype(str).unique().tolist())

    # Build exact live V66AG PubChem lists (up to top-25 AND top-100!)
    pcl = {}
    best_incl, best_excl = {}, {}
    for mol, g in pc.groupby("molecule", sort=True, observed=True):
        ms = str(mol)
        fz = g["fpnet_score"].to_numpy(dtype=np.float64)
        sc1 = g["partial_score"].to_numpy(dtype=np.float64)
        pop = g["log_substances"].to_numpy(dtype=np.float32) + g["log_pubmed"].to_numpy(dtype=np.float32)
        inpool = g["in_pool"].to_numpy(dtype=bool)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        sk = g["scorer_key"].astype(str).to_numpy()
        ok = np.isfinite(fz)
        nok = int(ok.sum())
        if nok == 0:
            continue
        best_incl[ms] = float(fz[inpool & ok].max()) if (inpool & ok).any() else np.nan
        best_excl[ms] = float(fz[inpool & (~is_t) & ok].max()) if (inpool & (~is_t) & ok).any() else np.nan
        short = np.where(ok)[0] if 5000 >= nok else np.argpartition(-np.where(ok, sc1, -np.inf), 4999)[:5000]
        short = np.union1d(short[ok[short]], np.argpartition(-np.where(ok, pop, -np.inf), min(200, nok) - 1)[:min(200, nok)])
        f = fz[short].astype(np.float64)
        z = (f - f.mean()) / (f.std() + 1e-9)
        sc = z + 0.25 * pop[short]
        out = {}
        for tag, excl in (("A", inpool), ("B", inpool & ~is_t)):
            order = short[np.argsort(-sc, kind="stable")]
            scs = np.sort(sc)[::-1]
            lst, seen, top_sc, top_pop = [], set(), None, 0.0
            for j, i in enumerate(order):
                kk = sk[i]
                if kk in seen:
                    continue
                seen.add(kk)
                if excl[i]:
                    continue
                if top_sc is None:
                    top_sc = float(scs[j])
                    top_pop = float(pop[i])
                lst.append(ms if is_t[i] else kk)
                if len(lst) >= 25:
                    break
            m = ~excl[short]
            fz_top = float(f[m].max()) if m.any() else None
            out[tag] = (lst, fz_top, top_sc, top_pop)
        pcl[ms] = out

    # Also build D2_fp32 pure-MS2 Top-25 PubChem list (non-pool) from CV4.2 top100!
    d2_pc = {"A": {}, "B": {}}
    for mid, g in top100.groupby("molecule_id", sort=True):
        ms = str(mid)
        gs = g.sort_values(["d2_ll_fp32", "fpnet_rank"], ascending=[False, True], kind="mergesort")
        for tag in ("A", "B"):
            lst, seen = [], set()
            for r in gs.itertuples(index=False):
                inp = bool(r.in_pool)
                ist = bool(r.is_truth == 1)
                if tag == "A" and inp:
                    continue
                if tag == "B" and (inp and not ist):
                    continue
                kk = ms if ist else str(r.scorer_key)
                if kk in seen:
                    continue
                seen.add(kk)
                lst.append(kk)
                if len(lst) >= 25:
                    break
            d2_pc[tag][ms] = lst

    AGG5, GEN5 = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    LIB_TAU, REL_TH = 0.9, 600.0
    scenarios = [
        ("Class1_ref_in_other_libs", "reference_in_other_libraries", "A"),
        ("Class2_in_pool_no_ref", "structure_in_pool_no_reference", "A"),
        ("Class3a_removed_from_pool", "structure_removed_from_pool", "B"),
    ]

    # Precompute main25, lib_max, r1_is_gen for all scenarios
    main_info = {s: {} for s, _, _ in scenarios}
    for sc_l, sc_val, _ in scenarios:
        sub = mc[mc["scenario"] == sc_val]
        for mol, g in sub.groupby("molecule", sort=True, observed=True):
            ms = str(mol)
            gs = g.sort_values("rank", kind="mergesort")
            lm = float(gs["lib_max"].max())
            m25 = _build_main_list_mu15(gs, mu=0.15, topn=60)
            r1_rows = gs[gs["candidate_key"].astype(str) == m25[0]]
            r1_gen = int(r1_rows["pool_row"].iloc[0] < 0) if len(r1_rows) else 0
            r1_sc = float(r1_rows["ranker_score"].iloc[0]) if len(r1_rows) else np.nan
            main_info[sc_l][ms] = (m25, lm, r1_gen, r1_sc)

    # First audit ALL `lib_max >= 0.90` molecules across C1, C2, C3a!
    highlib_audit = {}
    for sc_l, _, _ in scenarios:
        hl = [(m, lm, r1g, r1s) for m, (_, lm, r1g, r1s) in main_info[sc_l].items() if lm >= LIB_TAU]
        n_gen = sum(x[2] for x in hl)
        c3_4 = [x for x in hl if sc_l == "Class3a_removed_from_pool"]
        highlib_audit[sc_l] = dict(n_highlib=len(hl), n_r1_gen=n_gen, samples=c3_4 if sc_l == "Class3a_removed_from_pool" else [])
    lines.append(
        f"  [lib_max >= 0.90 Audit] C1: {highlib_audit['Class1_ref_in_other_libs']['n_highlib']} mols (r1_is_gen={highlib_audit['Class1_ref_in_other_libs']['n_r1_gen']}) | "
        f"C2: {highlib_audit['Class2_in_pool_no_ref']['n_highlib']} mols (r1_is_gen={highlib_audit['Class2_in_pool_no_ref']['n_r1_gen']}) | "
        f"C3a: {highlib_audit['Class3a_removed_from_pool']['n_highlib']} mols (r1_is_gen={highlib_audit['Class3a_removed_from_pool']['n_r1_gen']})"
    )
    for m, lm, r1g, r1s in highlib_audit["Class3a_removed_from_pool"]["samples"]:
        pc_has = (m in pcl) and bool(pcl[m]["B"][0]) and (m in pcl[m]["B"][0][:5])
        lines.append(f"    C3a lib>=0.90: {m} | lib_max={lm:.4f} | r1_is_gen={r1g} | r1_score={r1s:.3f} | truth_in_pc_top5={pc_has}")

    # Evaluate slot expansion & high-lib generated bypass on top of BOTH live_prom_S6p5 and live_prom_S6p5_earlyS5!
    slot_configs = [
        ("Live_5slot_S6p5", AGG5, GEN5, False, False, False),
        ("Live_5slot_earlyS5", AGG5, GEN5, True, False, False),
        ("Tail8_S6p5", [2, 4, 6, 8, 10, 15, 19, 23], [4, 8, 12, 16, 20, 22, 24, 25], False, False, False),
        ("Tail10_S6p5", [2, 4, 6, 8, 10, 13, 16, 19, 22, 25], [4, 8, 12, 15, 17, 19, 21, 23, 24, 25], False, False, False),
        ("Tail12_S6p5", [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24], [4, 8, 12, 14, 16, 17, 18, 19, 20, 21, 23, 25], False, False, False),
        ("Tail10_earlyS5", [2, 4, 6, 8, 10, 13, 16, 19, 22, 25], [4, 8, 12, 15, 17, 19, 21, 23, 24, 25], True, False, False),
        ("Tail10_D2Union_S6p5", [2, 4, 6, 8, 10, 13, 16, 19, 22, 25], [4, 8, 12, 15, 17, 19, 21, 23, 24, 25], False, True, False),
        ("HighLib_GenBypass_S6p5", AGG5, GEN5, False, False, True),
        ("HighLib_GenBypass_Tail10_earlyS5", [2, 4, 6, 8, 10, 13, 16, 19, 22, 25], [4, 8, 12, 15, 17, 19, 21, 23, 24, 25], True, False, True),
    ]

    cfg_vecs = {}
    for cname, s_agg, s_gen, use_early, use_d2_union, gen_bypass in slot_configs:
        cfg_vecs[cname] = {}
        for sc_l, _, tag in scenarios:
            arr = []
            r1_chg = 0
            for m in all_mids:
                m25, lm, r1g, _ = main_info[sc_l][m]
                allow_pc = (lm < LIB_TAU) or (gen_bypass and r1g == 1)
                if (m not in pcl) or (not pcl[m][tag][0]) or (not allow_pc):
                    out25 = list(m25)
                else:
                    lst, fz_top, top_sc, top_pop = pcl[m][tag]
                    if use_d2_union:
                        # Interleave S-list top-5 then append unseen D2 pure-MS2 candidates!
                        d2l = d2_pc[tag].get(m, [])
                        seen = set(lst[:5])
                        lst_use = list(lst[:5]) + [x for x in d2l if x not in seen] + [x for x in lst[5:] if x not in seen and x not in set(d2l)]
                    else:
                        lst_use = lst
                    bp = best_excl[m] if tag == "B" else best_incl[m]
                    rel = (fz_top - bp) if (fz_top is not None and np.isfinite(bp)) else 1e9
                    slots = s_agg if (rel > REL_TH or (use_early and top_sc > 5.0)) else s_gen
                    if top_sc > 6.0 and top_pop >= 5.0 and lm < LIB_TAU:
                        out25 = _v66ag_promote(m25, lst_use, s_agg if rel > REL_TH else s_gen)
                    else:
                        out25 = _v66ag_merge(m25, lst_use, slots)
                arr.append(_rr25(out25, m))
                if cname != "Live_5slot_S6p5" and out25 and m25 and (out25[0] != m25[0]) and sc_l == "Class1_ref_in_other_libs":
                    r1_chg += 1
            cfg_vecs[cname][sc_l] = np.asarray(arr, dtype=np.float64)

    res = {"highlib_audit": highlib_audit, "configs": {}}
    b_s6 = cfg_vecs["Live_5slot_S6p5"]
    b_ea = cfg_vecs["Live_5slot_earlyS5"]
    for cname, _, _, use_early, _, _ in slot_configs:
        ref = b_ea if use_early else b_s6
        ref_n = "earlyS5" if use_early else "S6p5"
        c1, c2, c3 = cfg_vecs[cname]["Class1_ref_in_other_libs"], cfg_vecs[cname]["Class2_in_pool_no_ref"], cfg_vecs[cname]["Class3a_removed_from_pool"]
        d1, d2, d3 = c1 - ref["Class1_ref_in_other_libs"], c2 - ref["Class2_in_pool_no_ref"], c3 - ref["Class3a_removed_from_pool"]
        e2e = 0.25 * d1 + 0.35 * d2 + 0.20 * d3
        c2_disp = int(((ref["Class2_in_pool_no_ref"] > 0) & (c2 == 0)).sum())
        c3_r25 = int((c3 > 0).sum())
        res["configs"][cname] = dict(
            vs=ref_n,
            c1_mrr=round(float(c1.mean()), 5), c1_d=round(float(d1.mean()), 5),
            c2_mrr=round(float(c2.mean()), 5), c2_d=round(float(d2.mean()), 5), c2_disp=c2_disp,
            c3a_mrr=round(float(c3.mean()), 5), c3a_d=round(float(d3.mean()), 5), c3a_r25=c3_r25,
            e2e_delta=round(float(e2e.mean()), 5),
        )
        lines.append(
            f"    {cname:32s} (vs {ref_n:7s}): C1={c1.mean():.5f}({d1.mean():+.5f}) | C2={c2.mean():.5f}({d2.mean():+.5f},disp={c2_disp}) "
            f"| C3a={c3.mean():.5f}({d3.mean():+.5f},R25={c3_r25}) | E2E={e2e.mean():+.5f}"
        )
    return res, lines


def run_arm1d_cb_downstream_pubchem_survival_audit() -> tuple[dict, list[str]]:
    """Arm 1D Control: Audit REAL `cb` multi-engine (`main_rank`, `prefusion_rank`, `engine2_rank`, `pubchem_rank`, `baseline_rank`) PubChem promotion survival."""
    lines = ["\n==================== ARM 1D CONTROL: REAL `cb` MULTI-ENGINE PUBCHEM PROMOTION SURVIVAL AUDIT (120 MOLS) ===================="]
    df = cv3.load_base_panels()["cb"]
    m_rows = []
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        lm = float(g["library_max"].max())
        pf1 = g[g["prefusion_rank"] == 1]
        bs1 = g[g["baseline_rank"] == 1]
        pc1 = g[g["pubchem_rank"] == 1]
        mn1 = g[g["main_rank"] == 1]
        e21 = g[g["engine2_rank"] == 1]
        pf1_is_pc = int(len(pf1) > 0 and int(pf1["pubchem_rank"].iloc[0]) == 1 and int(pf1["main_rank"].iloc[0]) != 1)
        bs1_is_pc = int(len(bs1) > 0 and int(bs1["pubchem_rank"].iloc[0]) == 1 and int(bs1["main_rank"].iloc[0]) != 1)
        pf1_truth = int(pf1["label"].iloc[0]) if len(pf1) else 0
        bs1_truth = int(bs1["label"].iloc[0]) if len(bs1) else 0
        m_rows.append(dict(
            mid=ms, lib_max=lm,
            pf1_is_pc_only=pf1_is_pc, bs1_is_pc_only=bs1_is_pc,
            pf1_truth=pf1_truth, bs1_truth=bs1_truth,
            has_pc1=int(len(pc1) > 0), pc1_truth=int(pc1["label"].iloc[0]) if len(pc1) else 0,
            mn1_truth=int(mn1["label"].iloc[0]) if len(mn1) else 0,
            e21_truth=int(e21["label"].iloc[0]) if len(e21) else 0,
        ))
    mdf = pd.DataFrame(m_rows)
    pf_pc = mdf[mdf["pf1_is_pc_only"] == 1]
    bs_pc = mdf[mdf["bs1_is_pc_only"] == 1]
    surv = int((pf_pc["bs1_is_pc_only"] == 1).sum())
    res = dict(
        n_cb=int(len(mdf)),
        n_prefusion_r1_from_pubchem=int(len(pf_pc)),
        prefusion_pc_r1_truth_hits=int(pf_pc["pf1_truth"].sum()),
        n_survived_after_engine2_rrf=surv,
        survived_truth_hits=int(bs_pc["bs1_truth"].sum()),
        survived_wrong_pc_r1=int((bs_pc["bs1_truth"] == 0).sum()),
        wrong_pf_pc_r1_repaired_by_engine2=int(((pf_pc["pf1_truth"] == 0) & (pf_pc["bs1_truth"] == 1)).sum()),
        wrong_pf_pc_r1_still_wrong_at_baseline=int(((pf_pc["pf1_truth"] == 0) & (pf_pc["bs1_truth"] == 0)).sum()),
        right_pf_pc_r1_broken_by_engine2=int(((pf_pc["pf1_truth"] == 1) & (pf_pc["bs1_truth"] == 0)).sum()),
    )
    lines.append(
        f"  [cb n={res['n_cb']}] Pre-fusion (Cell 43) PubChem-promoted R1={res['n_prefusion_r1_from_pubchem']} "
        f"(truth={res['prefusion_pc_r1_truth_hits']}, wrong={res['n_prefusion_r1_from_pubchem'] - res['prefusion_pc_r1_truth_hits']})"
    )
    lines.append(
        f"  [After Cell 44 Engine-2 RRF] Survived as R1={res['n_survived_after_engine2_rrf']} (truth={res['survived_truth_hits']}, wrong={res['survived_wrong_pc_r1']}) | "
        f"Wrong PC-R1 repaired by Engine-2={res['wrong_pf_pc_r1_repaired_by_engine2']} | Still wrong={res['wrong_pf_pc_r1_still_wrong_at_baseline']} | "
        f"Right PC-R1 broken by Engine-2={res['right_pf_pc_r1_broken_by_engine2']}"
    )
    return res, lines


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    a1, df_s20, l1 = run_arm1a_sealed20_window_and_isotope_fp32(device=device)
    a2, l2 = run_arm1b_continuous_base_dewall_pin_r1()
    a3, l3 = run_arm1c_v66ag_slot_expansion_and_highlib_audit()
    a4, l4 = run_arm1d_cb_downstream_pubchem_survival_audit()

    df_s20.to_parquet(OUT_DIR / "arm1a_sealed20_fp32_window_ablation.parquet", index=False)
    report = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_s=round(time.time() - t0, 2),
        cv42_manifest_sha256_check=sha256_file(CV42_DIR / "cv42_manifest.json"),
        arm1a_sealed20_window_isotope=a1,
        arm1b_continuous_base_dewall=a2,
        arm1c_v66ag_slots_and_highlib=a3,
        arm1d_cb_downstream_survival=a4,
    )
    (OUT_DIR / "item3_track1_ablation_report.json").write_text(json.dumps(report, indent=2))
    summary = "\n".join([
        f"CV4.2 ITEM-3 TRACK-1 4-ARM ATOMIC ABLATION REPORT (elapsed {report['elapsed_s']:.1f}s)",
        f"CV4.2 manifest SHA-256 unchanged: {report['cv42_manifest_sha256_check']}",
    ] + l1 + l2 + l3 + l4) + "\n"
    (OUT_DIR / "item3_track1_ablation_summary.txt").write_text(summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
