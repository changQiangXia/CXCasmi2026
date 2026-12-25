#!/usr/bin/env python3
"""Production offline-safe runtime for Wave-4 Strong Candidates (S5-v4 & S6-v4).

Supports TWO clean production hooks:
  1. `pre_icegl_exact_mass_expand(...)` (Cell 35.5, BEFORE ICEBERG+GLACIER N1):
     - Runs DreaMS backbone ONCE (caches `/kaggle/working/dreams_test_embs.npy`).
     - Queries the 759,011-structure `dreams_v4_pool_bank_fp16.npz` via `np.searchsorted`
       (±12 ppm primary, ±28 ppm sparse-window fallback when < 8 hits) + upstream dropped candidates.
     - Validates novel exact-mass candidates with Dual-Orthogonal `DreaMS-v4-OmniRep + FRNet`
       consensus (`z_dreams_v4 >= 1.65 and z_fr >= 0.90`, non-Class-1, NEVER displaces Rank-1!)
       and injects up to 2 high-confidence rescued structures into Ranks 4..12 so ICEBERG+GLACIER
       directly forward-simulates and scores them!
  2. `apply_strong_candidate_v4(...)` (Cell 37, AFTER ICEBERG+GLACIER N1):
     - Reuses cached `dreams_test_embs.npy` (zero duplicate DreaMS backbone compute!).
     - Scores Top-25 with 5-fold `DreaMS-v4-OmniRep` + 5-fold `DreaMS-v3` + 5-fold `DreaMS-v2`
       + Unlocked `FRNet` + 12 physical `frag_*` + `Adduct/BPI-SMARTS` + live `N1` ICE+GL.
     - Runs Level-1 `NP1500` Core v4 + Level-2 3-Family Fréchet + Top-10 Tail-Lock(11-25)
       + Strict RDKit `metric_key` Dedup Backfill!
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

try:
    from adduct_physics import build_adduct_physics_features
    from exact_mass_retrieval import ExactMassPoolBank
    from metric_key_dedup import metric_key as strict_metric_key
    from upstream_recall_rescue import collect_upstream_extra_candidates, dedup_and_rescue_molecule
    from wave3_runtime import (
        ADDUCT_TO_ID_V3,
        _CrossCandidateSetMLP,
        _SetPoolDreaMSNetV3,
        _apply_top_k_tail_lock_rt,
        _build_spec_dict,
        _estimate_nm_v3,
        _extract_dreams_backbone_embeddings,
        _find_asset,
        _frechet_blend,
        _load_dreams_v2_v3_pack,
        _load_json_dict,
        _load_query_spectra,
        _lookup_bioprior_v3,
        _mk_mass_formula,
        _score_fr_smiles_batch,
        _score_smiles_with_dreams_pack,
        audit_strong_submission_v3,
    )
    from wave4_features import build_level1_np_features_v4, build_level2_rerank_features_v4
except ImportError:
    from src.adduct_physics import build_adduct_physics_features
    from src.exact_mass_retrieval import ExactMassPoolBank
    from src.metric_key_dedup import metric_key as strict_metric_key
    from src.upstream_recall_rescue import collect_upstream_extra_candidates, dedup_and_rescue_molecule
    from src.wave3_runtime import (
        ADDUCT_TO_ID_V3,
        _CrossCandidateSetMLP,
        _SetPoolDreaMSNetV3,
        _apply_top_k_tail_lock_rt,
        _build_spec_dict,
        _estimate_nm_v3,
        _extract_dreams_backbone_embeddings,
        _find_asset,
        _frechet_blend,
        _load_dreams_v2_v3_pack,
        _load_json_dict,
        _load_query_spectra,
        _lookup_bioprior_v3,
        _mk_mass_formula,
        _score_fr_smiles_batch,
        _score_smiles_with_dreams_pack,
        audit_strong_submission_v3,
    )
    from src.wave4_features import build_level1_np_features_v4, build_level2_rerank_features_v4

MORGAN1_BITS, MORGAN2_BITS, ATOMPAIR_BITS, TORSION_BITS, MACCS_BITS, PHYS_V4_DIMS = 512, 2048, 2048, 2048, 167, 24
STRUCT_DIM_V4 = MORGAN1_BITS + MORGAN2_BITS + ATOMPAIR_BITS + TORSION_BITS + MACCS_BITS + PHYS_V4_DIMS  # 6847
AUX_FP_DIM_V4 = MORGAN1_BITS + MORGAN2_BITS + MACCS_BITS  # 2727


class _SetPoolOmniRepV4(_SetPoolDreaMSNetV3):
    def __init__(self, spec_dim: int = 1024, struct_dim: int = STRUCT_DIM_V4, hidden: int = 768, proj: int = 512, dropout: float = 0.20):
        super().__init__(spec_dim=spec_dim, struct_dim=struct_dim, hidden=hidden, proj=proj, dropout=dropout)
        self.fp_aux_head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, AUX_FP_DIM_V4)
        )


def _featurize_smiles_v4_rt(smiles_list: list[str]) -> np.ndarray:
    mgen1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=MORGAN1_BITS, includeChirality=False)
    mgen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=MORGAN2_BITS, includeChirality=False)
    apgen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=ATOMPAIR_BITS, includeChirality=False)
    ttgen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=TORSION_BITS, includeChirality=False)
    p_carboxyl = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
    p_phenol = Chem.MolFromSmarts("[OX2H]c")
    p_amine = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N-C=O);!$([n])]")
    p_hydroxyl = Chem.MolFromSmarts("[OX2H]")
    p_ester = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]")
    p_amide = Chem.MolFromSmarts("[NX3][CX3](=O)")

    off1 = MORGAN1_BITS
    off2 = off1 + MORGAN2_BITS
    off3 = off2 + ATOMPAIR_BITS
    off4 = off3 + TORSION_BITS
    off5 = off4 + MACCS_BITS
    out = np.zeros((len(smiles_list), STRUCT_DIM_V4), dtype=np.float32)
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        out[i, :off1] = np.log1p(mgen1.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        out[i, off1:off2] = np.log1p(mgen2.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        out[i, off2:off3] = np.log1p(apgen.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        out[i, off3:off4] = np.log1p(ttgen.GetCountFingerprintAsNumPy(mol).astype(np.float32))
        on_bits = list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())
        if on_bits:
            out[i, off4 + np.asarray(on_bits, dtype=np.int64)] = 1.0
        mw = float(Descriptors.ExactMolWt(mol))
        nh = max(mol.GetNumHeavyAtoms(), 1)
        syms = [a.GetSymbol() for a in mol.GetAtoms()]
        n_c, n_n, n_o = syms.count("C"), syms.count("N"), syms.count("O")
        n_s, n_p = syms.count("S"), syms.count("P")
        n_hal = sum(1 for s in syms if s in ("F", "Cl", "Br", "I"))
        n_h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
        dbe = max(0.0, n_c - 0.5 * (n_h + n_hal) + 0.5 * n_n + 1.0)
        phys = np.array([
            math.log1p(mw) / 8.0, nh / 60.0, Descriptors.FractionCSP3(mol),
            Descriptors.RingCount(mol) / 10.0, Descriptors.NumAromaticRings(mol) / 6.0,
            Descriptors.NumAliphaticRings(mol) / 6.0, Descriptors.NumHDonors(mol) / 10.0,
            Descriptors.NumHAcceptors(mol) / 15.0, Descriptors.TPSA(mol) / 200.0,
            Descriptors.MolLogP(mol) / 8.0, Descriptors.NumRotatableBonds(mol) / 15.0,
            sum(1 for s in syms if s not in ("C", "H")) / nh,
            n_c / nh, n_n / nh, n_o / nh, (n_s + n_p) / nh, n_hal / nh, dbe / 20.0,
            len(mol.GetSubstructMatches(p_carboxyl)) / 4.0, len(mol.GetSubstructMatches(p_phenol)) / 6.0,
            len(mol.GetSubstructMatches(p_amine)) / 4.0, len(mol.GetSubstructMatches(p_hydroxyl)) / 8.0,
            len(mol.GetSubstructMatches(p_ester)) / 4.0, len(mol.GetSubstructMatches(p_amide)) / 4.0,
        ], dtype=np.float32)
        out[i, off5:] = np.clip(phys, -5.0, 5.0)
    return out


def _get_or_compute_dreams_embs(qs_df: pd.DataFrame, work_dir: Path, roots: list[Path], device: torch.device) -> np.ndarray:
    cache_p = work_dir / "dreams_test_embs_cache.npy"
    if cache_p.is_file():
        arr = np.load(cache_p)
        if len(arr) == len(qs_df) and arr.shape[1] == 1024 and np.isfinite(arr).all():
            return arr.astype(np.float32)
    embs = _extract_dreams_backbone_embeddings(qs_df, roots, device)
    np.save(cache_p, embs.astype(np.float32))
    return embs


def _load_dreams_v4_pack(spec_df: pd.DataFrame, spec_embs: np.ndarray, dreams_dir: Path, device: torch.device) -> dict[str, Any]:
    mids = spec_df["molecule_id"].astype(str).to_numpy()
    adducts = spec_df["adduct"].astype(str).to_numpy()
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in spec_df["ionization_mode"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(spec_df["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)
    ad_v4 = np.array([ADDUCT_TO_ID_V3.get(a, ADDUCT_TO_ID_V3["OTHER"]) for a in adducts], dtype=np.int64)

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
        p_emb[i, :L], p_ad[i, :L], p_md[i, :L], p_mz[i, :L], p_mask[i, :L] = spec_embs[rows], ad_v4[rows], modes[rows], lmz[rows], True

    v4_models, v4_mq, v4_mqfp = [], [], []
    q_ens = np.zeros((N, 512), dtype=np.float32)
    for ckpt_p in sorted(dreams_dir.glob("dreams_msalign_v4_omnirep_fold*.pt")):
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        net = _SetPoolOmniRepV4().to(device).eval()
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
        q_ens += Q
        v4_models.append(net)
        v4_mq.append({u: Q[i] for i, u in enumerate(uniq_ids)})
        v4_mqfp.append({u: QFP[i] for i, u in enumerate(uniq_ids)})

    if v4_models:
        q_ens /= float(len(v4_models))
        q_ens /= np.maximum(np.linalg.norm(q_ens, axis=1, keepdims=True), 1e-8)
    ens_q_map = {u: q_ens[i] for i, u in enumerate(uniq_ids)}
    return {"v4_models": v4_models, "v4_mq": v4_mq, "v4_mqfp": v4_mqfp, "v4_ens_q": ens_q_map}


def _score_smiles_with_v4_pack(mids_col: list[str], smiles_col: list[str], v4_pack: dict[str, Any], device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    u_smi = list(dict.fromkeys(smiles_col))
    u_fp = _featurize_smiles_v4_rt(u_smi)
    u_fp_t = torch.as_tensor(u_fp, dtype=torch.float32, device=device)
    off2 = MORGAN1_BITS + MORGAN2_BITS
    off4 = off2 + ATOMPAIR_BITS + TORSION_BITS
    u_bin = np.concatenate([(u_fp[:, :off2] > 0).astype(np.float32), (u_fp[:, off4 : off4 + MACCS_BITS] > 0).astype(np.float32)], axis=1)
    smi_to_i = {s: i for i, s in enumerate(u_smi)}
    row_si = np.array([smi_to_i[s] for s in smiles_col], dtype=np.int64)
    n = len(smiles_col)
    cos_a = np.zeros(n, dtype=np.float64)
    fp_a = np.zeros(n, dtype=np.float64)
    models = v4_pack["v4_models"]
    if not models:
        return cos_a.astype(np.float32), fp_a.astype(np.float32)
    for net, mq, mqfp in zip(models, v4_pack["v4_mq"], v4_pack["v4_mqfp"]):
        with torch.inference_mode():
            CZ = np.concatenate([net.encode_molecule(u_fp_t[i : i + 1024]).cpu().numpy() for i in range(0, len(u_fp_t), 1024)], axis=0)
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


def pre_icegl_exact_mass_expand(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    bundle_root: Path,
    *,
    live_rescue: bool = False,
    search_roots: list[Path] | None = None,
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Wave-4 P0-1 + P0-2 Pre-ICE/GL Exact-Mass 759k Retrieval Expansion!

    Runs BEFORE Cell 36 (ICEBERG+GLACIER N1) so newly rescued exact-mass candidates
    are directly forward-simulated and scored by ICEBERG + GLACIER!
    """
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    roots = search_roots or [
        Path("/kaggle/input"),
        work_dir,
        bundle_root,
        Path("/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"),
    ]
    bank_p = bundle_root / "pool_bank" / "dreams_v4_pool_bank_fp16.npz"
    if not bank_p.is_file():
        return dict(base_submission), {"status": "skipped_no_pool_bank"}

    qs_df = _load_query_spectra(work_dir, roots)
    spec_embs = _get_or_compute_dreams_embs(qs_df, work_dir, roots, device)
    v4_pack = _load_dreams_v4_pack(qs_df, spec_embs, bundle_root / "dreams_shared", device)
    bank = ExactMassPoolBank(bank_p)

    # Identify library_max per molecule to strictly skip Class-1 exact matches
    lib_max_by_mid: dict[str, float] = {}
    ev_p = work_dir / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        ev_df = pd.read_parquet(ev_p, columns=[c for c in ["molecule_id", "library_max"] if c in pd.read_parquet(ev_p, columns=["molecule_id"]).columns or c == "library_max"])
        if "library_max" in ev_df.columns:
            lib_max_by_mid = ev_df.groupby(ev_df["molecule_id"].astype(str))["library_max"].max().to_dict()
    an_json = _load_json_dict(work_dir / "analog_cands.json")
    for mid, rec in an_json.items():
        if isinstance(rec, dict) and str(mid) not in lib_max_by_mid:
            lib_max_by_mid[str(mid)] = float(rec.get("direct", 0.0))

    nm_map = _estimate_nm_v3(qs_df)
    spec_by_mid = _build_spec_dict(qs_df)
    fr_ckpt = _find_asset("fr_model.pt", roots, prefer="fr3to25")
    fr_model, fragfeat = None, None
    if fr_ckpt is not None:
        if str(fr_ckpt.parent) not in sys.path:
            sys.path.insert(0, str(fr_ckpt.parent))
        import fragfeat as _ff  # type: ignore
        from model import FRNet  # type: ignore
        _ff.warmup()
        ck_fr = torch.load(fr_ckpt, map_location=device, weights_only=False)
        fr_model = FRNet(d=128, layers=5, peak_layers=2, no_frag=False).to(device).eval()
        fr_model.load_state_dict(ck_fr["state"] if isinstance(ck_fr, dict) and "state" in ck_fr else ck_fr)
        fragfeat = _ff

    # Retrieve novel exact-mass hits from 759k bank for non-Class-1 molecules
    shadow_hits: dict[str, list[dict]] = {}
    mols_queried = 0
    total_hits = 0
    for mid, cur_smis in base_submission.items():
        mid_s = str(mid)
        if float(lib_max_by_mid.get(mid_s, 0.0)) >= 0.80:
            continue
        q_vec = v4_pack["v4_ens_q"].get(mid_s)
        nm = nm_map.get(mid_s, (float("nan"),))[0]
        if q_vec is None or not (math.isfinite(nm) and nm > 50.0):
            continue
        mols_queried += 1
        cur_keys = {strict_metric_key(s) for s in cur_smis[:25] if s} - {None}
        hits = bank.retrieve_exact_mass(q_vec, nm, ppm_tol=12.0, top_k=12, exclude_keys=cur_keys)
        # Sparse-window mass-drift fallback (±28 ppm, e.g. catches -24.1 ppm drift like GACDQMDRPRGCTN!)
        if len(hits) < 6:
            hits = bank.retrieve_exact_mass(q_vec, nm, ppm_tol=28.0, top_k=12, exclude_keys=cur_keys)
        if hits:
            shadow_hits[mid_s] = hits
            total_hits += len(hits)

    # Save shadow pool hits for Cell 37 visibility too
    (work_dir / "exact_mass_shadow_hits.json").write_text(
        json.dumps({m: [{"smiles": h["smiles"], "metric_key": h["metric_key"], "ppm": round(float(h["ppm"]), 2), "cos": round(float(h["dreams_v3_cos"]), 4)} for h in hs[:8]] for m, hs in shadow_hits.items()}),
        encoding="utf8",
    )

    revised = {str(m): list(v) for m, v in base_submission.items()}
    inserted_total = 0
    backfilled_total = 0

    if shadow_hits and fr_model is not None and fragfeat is not None:
        # Score top-25 + shadow hits with exact v4_cos and FRNet for molecules with shadow hits
        for mid_s, hits in shadow_hits.items():
            cur_smis = revised[mid_s][:25]
            if not cur_smis:
                continue
            # Compute baseline Top-25 reference distribution on v4_cos and FRNet
            all_smis = cur_smis + [h["smiles"] for h in hits[:8]]
            v4_c, _ = _score_smiles_with_v4_pack([mid_s] * len(all_smis), all_smis, v4_pack, device)
            fr_c, _ = _score_fr_smiles_batch(fragfeat, fr_model, spec_by_mid.get(mid_s, []), all_smis, device)
            n_cur = len(cur_smis)
            d_base, f_base = v4_c[:n_cur], fr_c[:n_cur]
            d_fin = d_base[np.isfinite(d_base)]
            f_fin = f_base[np.isfinite(f_base)]
            d_mu = float(d_fin.mean()) if len(d_fin) >= 2 else 0.0
            d_sd = float(max(d_fin.std(ddof=0), 0.05)) if len(d_fin) >= 2 else 1.0
            f_mu = float(f_fin.mean()) if len(f_fin) >= 2 else 0.0
            f_sd = float(max(f_fin.std(ddof=0), 0.10)) if len(f_fin) >= 2 else 1.0

            cur_keys = {strict_metric_key(s) or f"RAW:{s}" for s in cur_smis}
            scored_new = []
            for j, h in enumerate(hits[:8]):
                ds, fs = float(v4_c[n_cur + j]), float(fr_c[n_cur + j])
                zd = (ds - d_mu) / d_sd if math.isfinite(ds) else float("nan")
                zf = (fs - f_mu) / f_sd if math.isfinite(fs) else float("nan")
                scored_new.append((zd, zf, h))
            scored_new.sort(key=lambda t: (0.6 * (t[0] if math.isfinite(t[0]) else -9.0) + 0.4 * (t[1] if math.isfinite(t[1]) else -9.0)), reverse=True)

            # 1. Zero-risk backfill if shortlist < 25
            for zd, zf, h in scored_new:
                if len(cur_smis) >= 25:
                    break
                if h["metric_key"] not in cur_keys:
                    cur_smis.append(h["smiles"])
                    cur_keys.add(h["metric_key"])
                    backfilled_total += 1

            # 2. High-confidence dual-orthogonal injection BEFORE ICE+GL (only on live hidden-test rerun, NEVER replaces Rank-1!)
            if live_rescue and len(cur_smis) >= 4:
                n_ins = 0
                for zd, zf, h in scored_new:
                    if n_ins >= 2:
                        break
                    if h["metric_key"] in cur_keys:
                        continue
                    ok = (
                        (math.isfinite(zd) and math.isfinite(zf) and zd >= 1.65 and zf >= 0.90)
                        or (math.isfinite(zd) and not math.isfinite(zf) and zd >= 2.25)
                    )
                    if ok:
                        pos = min(3 + n_ins * 3, len(cur_smis))  # Rank 4 or 7 -> ICE+GL will judge it!
                        cur_smis.insert(pos, h["smiles"])
                        cur_keys.add(h["metric_key"])
                        cur_smis = cur_smis[:25]
                        n_ins += 1
                        inserted_total += 1
            revised[mid_s] = cur_smis

    return revised, {
        "status": "ok",
        "live_rescue": bool(live_rescue),
        "bank_structures": len(bank.masses),
        "mols_queried": mols_queried,
        "mols_with_shadow_hits": len(shadow_hits),
        "total_shadow_hits": total_hits,
        "backfilled": backfilled_total,
        "pre_icegl_inserted": inserted_total,
        "elapsed_s": round(time.time() - t0, 2),
    }


def apply_strong_candidate_v4(
    base_submission: dict[str, list[str]],
    work_dir: Path,
    bundle_root: Path,
    *,
    subdir: str = "s5_v4",
    mode: str = "s5_v4_super0521_omnirep",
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
    l1_dir = bundle_root / "l1_np_core_v4"
    dreams_dir = bundle_root / "dreams_shared"
    manifest = json.loads((cand_dir / "manifest.json").read_text(encoding="utf8"))
    l1_manifest = json.loads((l1_dir / "l1_manifest.json").read_text(encoding="utf8"))
    inc_bio = bool(manifest["include_gated_bio"])
    tl_cfg = manifest["tail_lock_cfg"]
    guard_tau = float(tl_cfg["guard_tau"])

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
    cand_df["ice"] = cand_df["live_ice"].combine_first(cand_df["ice"]).astype(np.float32)
    cand_df["gl"] = cand_df["live_gl"].combine_first(cand_df["gl"]).astype(np.float32)
    cand_df["library_max"] = cand_df["library_max"].combine_first(cand_df["an_direct"]).fillna(0.0).astype(np.float32)
    cand_df["proxy_gl"] = cand_df["proxy_gl"].fillna(0.0).astype(np.float32)

    nm_map = _estimate_nm_v3(qs_df)
    cand_df["query_neutral_mass"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (np.nan, np.nan, 0, 0))[0]).astype(np.float32)
    cand_df["query_mass_iqr_ppm"] = cand_df["molecule_id"].map(lambda m: nm_map.get(str(m), (np.nan, np.nan, 0, 0))[1]).astype(np.float32)
    cand_df["cand_mass_ppm"] = ((cand_df["exact_mass"] - cand_df["query_neutral_mass"]) / cand_df["query_neutral_mass"].clip(lower=1.0) * 1e6).astype(np.float32)
    cand_df["cand_abs_ppm_cal"] = (cand_df["cand_mass_ppm"] + 1.5).abs().astype(np.float32)
    ap_df = build_adduct_physics_features(cand_df, qs_df)
    cand_df = pd.concat([cand_df, ap_df], axis=1)

    # Unlocked FRNet + 12 physical frag_*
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
        fr_scores[idxs], glob_mat[idxs] = fs, gm
    cand_df["fr_score"] = fr_scores
    for gi, gn in enumerate(fragfeat.GLOB_NAMES):
        cand_df[f"frag_{gn}"] = glob_mat[:, gi]

    # DreaMS backbone (reuses cached embeddings from Pre-ICE/GL stage!) -> 5-fold v2 + 5-fold v3 + 5-fold v4-OmniRep!
    spec_embs = _get_or_compute_dreams_embs(qs_df, work_dir, roots, device)
    pack_v23 = _load_dreams_v2_v3_pack(qs_df, spec_embs, dreams_dir, device)
    pack_v4 = _load_dreams_v4_pack(qs_df, spec_embs, dreams_dir, device)

    mids_list = cand_df["molecule_id"].astype(str).tolist()
    smis_list = cand_df["smiles"].astype(str).tolist()
    dr_v23 = _score_smiles_with_dreams_pack(mids_list, smis_list, pack_v23, device)
    v4_cos, v4_fp = _score_smiles_with_v4_pack(mids_list, smis_list, pack_v4, device)
    for k, v in dr_v23.items():
        cand_df[k] = v
    cand_df["dreams_v4_cos"] = v4_cos
    cand_df["dreams_v4_fp"] = v4_fp

    if inc_bio:
        cand_df = _lookup_bioprior_v3(cand_df, roots)

    # Level-1 NP1500 Core v4
    X_l1_df, l1_feats, _ = build_level1_np_features_v4(cand_df)
    assert l1_feats == l1_manifest["feature_names"], "Wave-4 L1 feature mismatch!"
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
    cand_df["np_ms2_lgb_v4"] = l1_lgb_p.astype(np.float32)
    cand_df["np_ms2_lin_v4"] = l1_lin_p.astype(np.float32)
    cand_df["np_ms2_core_v4"] = (0.70 * z1 + 0.30 * z2).to_numpy(dtype=np.float32)

    # Level-2 3-Family Fréchet + Top-10 Tail-Lock(11-25)
    X_l2_df, l2_feats, _ = build_level2_rerank_features_v4(cand_df, include_gated_bio=inc_bio, class1_tau=guard_tau)
    assert l2_feats == manifest["feature_names"], "Wave-4 L2 feature mismatch!"
    X_l2, X_l2_lin = X_l2_df.to_numpy(dtype=np.float32), X_l2_df[manifest["lin_cols"]].to_numpy(dtype=np.float32)

    l2_lgb = np.mean([lgb.Booster(model_file=str(p)).predict(X_l2) for p in sorted(cand_dir.glob("lgb_fold*_seed*.txt"))], axis=0)
    l2_lin = np.zeros(len(cand_df), dtype=np.float64)
    for lc in manifest["lin_models"].values():
        mu, sd, wt = np.asarray(lc["mu"], np.float32), np.asarray(lc["sd"], np.float32), np.asarray(lc["weight"], np.float32)
        sd = np.where(sd < 1e-6, 1.0, sd)
        l2_lin += ((np.nan_to_num(X_l2_lin, nan=0.0) - mu) / sd) @ wt / len(manifest["lin_models"])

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
    raw_3fam = _frechet_blend({"lgb": l2_lgb, "setmlp": l2_mlp, "lin": l2_lin}, mids_arr, br_arr, [fw["lgb"], fw["setmlp"], fw["lin"]])
    final_scores = _apply_top_k_tail_lock_rt(cand_df, raw_3fam, base_weight=float(tl_cfg["base_weight"]), top_k=int(tl_cfg["top_k"]), guard_tau=guard_tau)
    cand_df["final_score"] = final_scores

    revised: dict[str, list[str]] = {}
    lib_max_by_mid: dict[str, float] = {}
    top25_dreams_by_mid: dict[str, np.ndarray] = {}
    top25_fr_by_mid: dict[str, np.ndarray] = {}
    changed_mols = r1_changed = c1_guarded = 0

    for mid, g in cand_df.groupby("molecule_id", sort=False):
        mid_s = str(mid)
        lm = float(g["library_max"].iloc[0])
        lib_max_by_mid[mid_s] = lm
        orig = g["smiles"].astype(str).tolist()
        d34 = 0.55 * g["dreams_v4_cos"].to_numpy() + 0.45 * g["dreams_v3_cos"].to_numpy()
        if lm >= guard_tau or len(orig) < 2:
            if lm >= guard_tau and len(orig) >= 2:
                c1_guarded += 1
            revised[mid_s] = orig
            top25_dreams_by_mid[mid_s], top25_fr_by_mid[mid_s] = d34, g["fr_score"].to_numpy()
            continue
        order = np.lexsort((g["baseline_rank"].to_numpy(dtype=np.float64), -g["final_score"].to_numpy(dtype=np.float64)))
        new_list = [orig[i] for i in order]
        revised[mid_s] = new_list
        top25_dreams_by_mid[mid_s], top25_fr_by_mid[mid_s] = d34[order], g["fr_score"].to_numpy()[order]
        if new_list != orig:
            changed_mols += 1
            if new_list[0] != orig[0]:
                r1_changed += 1

    # Post-rerank strict RDKit metric_key Dedup + Backfill + Upstream Recall Rescue
    rescue_audit = {"dups_removed": 0, "backfilled": 0, "rescued": 0, "mols_with_extras": 0, "extra_scored": 0}
    extras_by_mid = collect_upstream_extra_candidates(work_dir, revised, strict_metric_key, max_extra_per_mol=20)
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
        ex_v23 = _score_smiles_with_dreams_pack(ex_mids, ex_smis, pack_v23, device)
        ex_v4c, _ = _score_smiles_with_v4_pack(ex_mids, ex_smis, pack_v4, device)
        ex_d34 = 0.55 * ex_v4c + 0.45 * ex_v23["dreams_v3_cos"]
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
            r["dreams_score"] = float(ex_d34[idx])
            r["fr_score"] = float(ex_fr[idx])
            r["abs_ppm"] = abs(mw - nm) / nm * 1e6 if (math.isfinite(nm) and nm > 0 and math.isfinite(mw)) else float("nan")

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
        "version": "v4",
        "mode": mode,
        "subdir": subdir,
        "include_gated_bio": inc_bio,
        "molecules": len(revised),
        "changed_molecules": changed_mols,
        "rank1_changed": r1_changed,
        "class1_guarded": c1_guarded,
        "fr_valid_fraction": round(float(np.isfinite(cand_df["fr_score"]).mean()), 4),
        "dreams_v2_folds": len(pack_v23["v2_models"]),
        "dreams_v3_folds": len(pack_v23["v3_models"]),
        "dreams_v4_folds": len(pack_v4["v4_models"]),
        "live_ice_mols": len(ice_live),
        "live_gl_mols": len(gl_live),
        "tail_lock_cfg": tl_cfg,
        "upstream_rescue": rescue_audit,
        "elapsed_s": round(time.time() - t0, 2),
    }
    return revised, report
