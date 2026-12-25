#!/usr/bin/env python3
"""S37 Campaign C3 Phase-0 Pilot: RegioSlate-XL Head on Frozen V12-XL + V14-Depth3 Physics.

Strict 0%-Leakage Protocol:
  1. Training/Val slates (N=4,000: 3,500 train + 500 internal val for early stopping):
     Built from `input/train.parquet` EXCLUDING ALL ik14 in (jn_excl U P0-1485 U np246 U CV5.0).
     Restricted to TEST_ADDUCTS. Hard same-formula + isobaric (<=10 ppm) slates from the 373k pool.
     25% dynamic truth-dropped slates train the explicit `absent_head`.
  2. Test Rulers (ZERO peeking during training/selection):
     - P0-1485 (1,196 hits + 239 strict Class-3 absent)
     - np246 STRICT_0LEAK_202 (completely independent external ruler)
  3. Hard Phase-0 Kill Gates (agreed with cdx(max)):
     - Solo MRR lift over V12/V14 on P0-1485 >= +0.008 (or clear incremental C1+R2-25 lift >= +0.003)
     - Shuffle-collapse >= 60% of lift over random
     - Absent-head AUROC (Class 3 vs Class 1+2) >= 0.65
     - End-to-end gain on top of Unified C1 across P0 STD, WEAK_ABSENT, ULTRA_STRONG, & np246 STRICT202!
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.s20_xphys_physics import adduct_to_id, smiles_to_graph_and_cleavage, unpack_frag_masks
from src.s35_v12_model import S35V12FwdFragXL
from src.s36_v14_model import S36V14Depth3FwdXL
from src.s36_v14_physics import smiles_to_graph_and_cleavage_v14
from src.s37_c3_features import build_regioslate_tensors, extract_model_alignments
from src.s37_regioslate_head import S37RegioSlateHead

OUT_DIR = ROOT / "experiments/s37_c3_pilot"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RULER_DIR = ROOT / "experiments/s37_p0_ruler"
JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"
V12_PT = ROOT / "experiments/s35_v12_xl_clean_s42/final_v12_ema.pt"
V14_PT = ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/final_v14_ema.pt"

TEST_ADDUCTS = {"[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-"}
ADDUCT_DELTA = {
    "[M+H]+": -1.007276466621,
    "[M-H]-": +1.007276466621,
    "[M+Na]+": -22.989218,
    "[M+K]+": -38.963158,
    "[M+NH4]+": -18.033823,
    "[M+CH2O2-H]-": -44.998201,
    "[M+Cl]-": -34.969402,
}


def _parse_v12_one(smi: str):
    r = smiles_to_graph_and_cleavage(smi, max_atoms=96, max_frags=256)
    if r is None:
        return smi, None
    r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
    return smi, r


def _parse_v14_one(smi: str):
    r = smiles_to_graph_and_cleavage_v14(smi, max_atoms=96, max_frags=256)
    if r is None:
        return smi, None
    r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
    return smi, r


def _spec_tuple_from_dict(sp: dict) -> tuple:
    mz = np.asarray(sp["mz"], dtype=np.float64)
    it = np.asarray(sp["it"], dtype=np.float64)
    prec = float(sp["prec"])
    ad = str(sp["adduct"])
    aid = adduct_to_id(ad)
    pol_i = 1 if int(sp["mode"]) == 1 else -1
    ce = sp.get("ce", np.nan)
    ce_ok = ce is not None and np.isfinite(ce)
    ce_m = float(ce) if ce_ok else 0.0
    ce_kn = 1.0 if ce_ok else 0.0
    return (mz, it, prec, aid, ad, pol_i, ce_m, ce_kn, 0.0, 0.0, 1.0)


def _spec_tuple_from_row(mz, it, prec, ad, mode_str, ce_list, inst_str) -> tuple:
    mz_a = np.asarray(mz, dtype=np.float64)
    it_a = np.asarray(it, dtype=np.float64)
    ad_s = str(ad)
    aid = adduct_to_id(ad_s)
    pol_i = 1 if ("pos" in str(mode_str).lower() or ad_s.endswith("+")) else -1
    ces = [float(x) for x in (ce_list if ce_list is not None else []) if x is not None and np.isfinite(x)]
    if ces:
        ce_m = float(np.mean(ces))
        ce_kn = 1.0
        ce_s = float(max(ces) - min(ces)) if len(ces) > 1 else 0.0
        is_st = 1.0 if len(ces) > 1 else 0.0
    else:
        ce_m, ce_kn, ce_s, is_st = 0.0, 0.0, 0.0, 0.0
    is_t = 1.0 if "tims" in str(inst_str).lower() else 0.0
    return (mz_a, it_a, float(prec), aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t)


def build_train_items(n_train_target: int = 4000, seed: int = 42) -> list[dict]:
    """Build N=4,000 strictly 0%-leak training slates from train.parquet + unified pool."""
    cache_p = OUT_DIR / f"train_items_{n_train_target}_s{seed}.pkl"
    if cache_p.exists():
        print(f"[TrainItems] Loading cached {cache_p}", flush=True)
        return pickle.load(open(cache_p, "rb"))

    t0 = time.time()
    rng = np.random.default_rng(seed)

    # Strict exclusion set: jn_excl U P0 U np246 U CV5.0
    excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    p0_m = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    excl.update(p0_m["ik14"].astype(str).str[:14].tolist())
    cv_m = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    excl.update(cv_m["molecule_id"].astype(str).str[:14].tolist())
    np_df = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet", columns=["molecule_id"])
    excl.update(np_df["molecule_id"].astype(str).str[:14].tolist())
    print(f"[TrainItems] Strict exclusion set size = {len(excl):,} ik14s", flush=True)

    # Load unified pool indexed by formula and sorted by mass for fast same-formula + isobar lookup
    pool = pd.read_parquet(ROOT / "data/unified_pool_structures_v1.parquet")
    by_form = defaultdict(list)
    for row in pool.itertuples(index=False):
        by_form[str(row.formula)].append((str(row.smiles), float(row.mass), str(row.formula), str(row.metric_key)))
    pool_masses = pool["mass"].to_numpy(dtype=np.float64)
    p_ord = np.argsort(pool_masses)
    pm_sorted = pool_masses[p_ord]
    ps_sorted = pool["smiles"].astype(str).to_numpy()[p_ord]
    pf_sorted = pool["formula"].astype(str).to_numpy()[p_ord]
    pk_sorted = pool["metric_key"].astype(str).to_numpy()[p_ord]

    # Load train.parquet
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "inchikey14", "normalized_smiles", "molecular_formula", "adduct",
            "ionization_mode", "instrument_type", "precursor_mz",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )
    tr = tr[tr["adduct"].isin(TEST_ADDUCTS)].copy()
    tr["ik14"] = tr["inchikey14"].astype(str).str[:14]
    tr = tr[~tr["ik14"].isin(excl)].copy()
    print(f"[TrainItems] Eligible 0%-leak train spectra: {len(tr):,}, mols: {tr['ik14'].nunique():,}", flush=True)

    # Group by ik14 and filter to molecules with >= 3 pool same-formula isomers
    mol_groups = {}
    for ik14, g in tr.groupby("ik14", sort=False):
        fm = str(g["molecular_formula"].iloc[0])
        if len(by_form.get(fm, [])) < 4:
            continue
        mol_groups[str(ik14)] = g

    elig_iks = sorted(mol_groups.keys())
    rng.shuffle(elig_iks)
    print(f"[TrainItems] Molecules with >=4 same-formula pool isomers: {len(elig_iks):,}", flush=True)

    items = []
    for ik14 in elig_iks:
        if len(items) >= n_train_target:
            break
        g = mol_groups[ik14]
        tsmi = str(g["normalized_smiles"].iloc[0])
        tfm = str(g["molecular_formula"].iloc[0])
        mol = Chem.MolFromSmiles(tsmi)
        if mol is None or mol.GetNumHeavyAtoms() > 90 or mol.GetNumHeavyAtoms() < 5:
            continue
        tmass = float(Descriptors.ExactMolWt(mol))
        tcan = Chem.MolToSmiles(mol, isomericSmiles=False, canonical=True)

        # Gather spectra
        specs = []
        for r in g.itertuples(index=False):
            mz = r.ms2_mzs
            if mz is None or len(mz) < 3:
                continue
            specs.append(_spec_tuple_from_row(
                r.ms2_mzs, r.ms2_normalized_intensities, r.precursor_mz,
                r.adduct, r.ionization_mode, r.collision_energy_ev, r.instrument_type,
            ))
        if not specs:
            continue

        # Same-formula decoys (exclude exact ik14 / flat canonical SMILES)
        sf_pool = by_form.get(tfm, [])
        sf_cands = []
        seen_keys = set()
        # Try to get truth ik14/flat key to avoid duplicate truths in decoys
        seen_smis = {tsmi, tcan}
        idxs = rng.permutation(len(sf_pool))
        for idx in idxs:
            cs, cm, cf, ck = sf_pool[idx]
            if cs in seen_smis or ck in seen_keys or ck.startswith(ik14):
                continue
            # Also quick RDKit ik14 check? Avoid slow InChI; check flat smiles match only when cheap
            seen_keys.add(ck)
            seen_smis.add(cs)
            sf_cands.append((cs, cm, cf))
            if len(sf_cands) >= 21:
                break

        # Add up to 3 cross-formula isobaric decoys within 10 ppm (so model learns CF too!)
        tol_da = max(0.005, tmass * 10e-6)
        lo = int(np.searchsorted(pm_sorted, tmass - tol_da, side="left"))
        hi = int(np.searchsorted(pm_sorted, tmass + tol_da, side="right"))
        cf_cands = []
        if hi > lo:
            c_idxs = rng.permutation(np.arange(lo, hi))
            for ci in c_idxs:
                cf = str(pf_sorted[ci])
                if cf == tfm:
                    continue
                cs = str(ps_sorted[ci])
                ck = str(pk_sorted[ci])
                if cs in seen_smis or ck in seen_keys:
                    continue
                seen_keys.add(ck)
                seen_smis.add(cs)
                cf_cands.append((cs, float(pm_sorted[ci]), cf))
                if len(cf_cands) >= 3:
                    break

        decoys = sf_cands + cf_cands
        if len(decoys) < 3:
            continue

        # Combine truth + decoys and randomly permute!
        all_c = [(tsmi, tmass, tfm, 1)] + [(cs, cm, cf, 0) for cs, cm, cf in decoys[:24]]
        perm = rng.permutation(len(all_c))
        all_c = [all_c[i] for i in perm]

        items.append(dict(
            mid=ik14,
            smis=[x[0] for x in all_c],
            masses=[x[1] for x in all_c],
            fms=[x[2] for x in all_c],
            labels=[x[3] for x in all_c],
            q_nm=tmass,
            specs=specs[:8],
        ))

    print(f"[TrainItems] Built {len(items):,} 0%-leak slates in {time.time()-t0:.1f}s (mean K={np.mean([len(x['smis']) for x in items]):.1f})", flush=True)
    pickle.dump(items, open(cache_p, "wb"))
    return items


def build_p0_items() -> list[dict]:
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    q_nm_map = dict(zip(mols_df["ik14"].astype(str), mols_df["q_nm"].astype(float)))
    specs_by_mid = pickle.load(open(RULER_DIR / "p0_query_spectra.pkl", "rb"))

    items = []
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mid_s = str(mid)
        slist = [_spec_tuple_from_dict(sp) for sp in specs_by_mid.get(mid_s, [])]
        items.append(dict(
            mid=mid_s,
            smis=g["smiles"].astype(str).tolist(),
            masses=g["exact_mass"].astype(float).tolist(),
            fms=g["formula"].astype(str).tolist(),
            labels=g["label"].astype(int).tolist(),
            q_nm=float(q_nm_map.get(mid_s, np.nan)),
            specs=slist,
        ))
    return items


def build_np246_items() -> list[dict]:
    import scripts.run_s32_cdx_prelock_audit as pa
    from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
    from scripts.eval_s35_v12_3rulers import parse_raw_specs

    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    _, _, np_specs_map, _ = load_np246_and_cv50_spectra()

    items = []
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        g = g.reset_index(drop=True)
        raw_sp = parse_raw_specs(np_specs_map.get(ms, []))
        # Convert parse_raw_specs tuples to V12/V14 11-tuple format
        slist = []
        for sp in raw_sp:
            # sp = (mz, it, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t) or 10-tuple
            if len(sp) == 11:
                slist.append(sp)
            else:
                slist.append(sp + (1.0,))
        q_nm = float(g["exact_mass"].median())
        items.append(dict(
            mid=ms,
            smis=g["smiles"].astype(str).tolist(),
            masses=g["exact_mass"].astype(float).tolist(),
            fms=g["formula"].astype(str).tolist(),
            labels=g["is_truth"].astype(int).tolist(),
            q_nm=q_nm,
            specs=slist,
        ))
    return items


def extract_and_cache(name: str, items: list[dict], device: torch.device) -> list[dict]:
    cache_p = OUT_DIR / f"{name}_tensors.pt"
    if cache_p.exists():
        print(f"[Extract:{name}] Loading cached {cache_p}", flush=True)
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.time()
    uniq_smis = sorted({s for it in items for s in it["smis"]})
    print(f"[Extract:{name}] {len(items):,} slates, {len(uniq_smis):,} unique SMILES...", flush=True)

    # 1. V12-XL
    t1 = time.time()
    rc12 = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, r in ex.map(_parse_v12_one, uniq_smis, chunksize=64):
            rc12[s] = r
    ck12 = torch.load(V12_PT, map_location="cpu", weights_only=False)
    m12 = S35V12FwdFragXL(ck12["cfg"]).to(device)
    sd12 = ck12.get("ema_state_dict") or ck12.get("state_dict")
    m12.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd12.items()}, strict=True)
    a12 = extract_model_alignments(m12, items, rc12, device, is_v14=False, max_specs=4, max_peaks=64)
    del m12, ck12, rc12
    torch.cuda.empty_cache()
    print(f"[Extract:{name}] V12 done in {time.time()-t1:.1f}s", flush=True)

    # 2. V14-Depth3
    t2 = time.time()
    rc14 = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, r in ex.map(_parse_v14_one, uniq_smis, chunksize=64):
            rc14[s] = r
    ck14 = torch.load(V14_PT, map_location="cpu", weights_only=False)
    m14 = S36V14Depth3FwdXL(ck14["cfg"]).to(device)
    sd14 = ck14.get("ema_state_dict") or ck14.get("state_dict")
    m14.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd14.items()}, strict=True)
    a14 = extract_model_alignments(m14, items, rc14, device, is_v14=True, max_specs=4, max_peaks=64)
    del m14, ck14, rc14
    torch.cuda.empty_cache()
    print(f"[Extract:{name}] V14 done in {time.time()-t2:.1f}s", flush=True)

    # 3. Assemble RegioSlate tensors
    out = [build_regioslate_tensors(it, a12[str(it["mid"])], a14[str(it["mid"])]) for it in items]
    torch.save(out, cache_p)
    print(f"[Extract:{name}] Saved {len(out):,} slate tensors to {cache_p} in {time.time()-t0:.1f}s total", flush=True)
    return out


def collate_slates(
    batch: list[dict],
    device: torch.device,
    train_aug: bool = False,
    rng: np.random.Generator | None = None,
    absent_prob: float = 0.25,
    shuffle_align: bool = False,
) -> dict[str, torch.Tensor]:
    """Collate variable-(K, P) slates into padded GPU batch with optional dynamic absent/perm/noise aug."""
    B = len(batch)
    proc = []
    for rec in batch:
        al = rec["align_feat"].astype(np.float32)  # (K, P, 22)
        cf = rec["cand_feat"].astype(np.float32)   # (K, 18)
        az = rec["anchor_z"].astype(np.float32)    # (K, 2)
        lbl = rec["labels"].astype(np.int64)       # (K,)
        pk_mz = rec["pk_mz"].astype(np.float32)
        pk_it = rec["pk_int"].astype(np.float32)
        pk_v = rec["pk_valid"].astype(bool)
        pk_be = rec["pk_best_expl"].astype(np.float32)
        K = al.shape[0]
        is_abs = 0.0

        if shuffle_align and rng is not None and K >= 2:
            # Null control: break candidate<->physics alignment completely!
            p_sh = rng.permutation(K)
            al = al[p_sh]
            cf = cf[p_sh]
            az = az[p_sh]

        if train_aug and rng is not None:
            # 1) Dynamic 25% absent-slate drop (drop truth when K >= 4 and truth exists)
            t_idx = np.flatnonzero(lbl == 1)
            if len(t_idx) == 1 and K >= 4 and rng.random() < absent_prob:
                keep = np.ones(K, dtype=bool)
                keep[t_idx[0]] = False
                al, cf, az, lbl = al[keep], cf[keep], az[keep], lbl[keep]
                is_abs = 1.0
                # Recompute pk_best_expl without the dropped truth!
                # Use al channels 8 (v12_hit) and 14 (v14_hit), 6 (sq12) and 12 (sq14)
                b12 = np.clip(np.maximum(al[:, :, 8].max(axis=0) * 0.5, al[:, :, 6].max(axis=0) * 2.0), 0.0, 1.0)
                b14 = np.clip(np.maximum(al[:, :, 14].max(axis=0) * 0.5, al[:, :, 12].max(axis=0) * 2.0), 0.0, 1.0)
                pk_be = np.stack([b12, b14], axis=-1).astype(np.float32)
                K = al.shape[0]
            # 2) Random decoy dropout (up to 25% of decoys) to generalize across slate sizes
            if K >= 6 and rng.random() < 0.5:
                keep = np.ones(K, dtype=bool)
                for i in range(K):
                    if lbl[i] == 0 and rng.random() < 0.25:
                        keep[i] = False
                if keep.sum() >= 4:
                    al, cf, az, lbl = al[keep], cf[keep], az[keep], lbl[keep]
                    K = al.shape[0]
            # 3) Random candidate permutation
            perm = rng.permutation(K)
            al, cf, az, lbl = al[perm], cf[perm], az[perm], lbl[perm]
            # 4) Feature noise + anti-memorization jitter on scalar scores (forces peak-slate learning!)
            al = al + rng.normal(0.0, 0.03, size=al.shape).astype(np.float32)
            cf = cf + rng.normal(0.0, 0.05, size=cf.shape).astype(np.float32)
            # Jitter anchor_z so head cannot lazily memorize in-sample V12/V14 scalar scores!
            az = az + rng.normal(0.0, 0.25, size=az.shape).astype(np.float32)
            if rng.random() < 0.30:
                az = az * 0.0

        t_pos = int(np.flatnonzero(lbl == 1)[0]) if (lbl == 1).any() else -1
        if t_pos < 0:
            is_abs = 1.0
        proc.append((al, cf, az, pk_mz, pk_it, pk_v, pk_be, t_pos, is_abs, K, al.shape[1]))

    K_max = max(x[9] for x in proc)
    P_max = max(x[10] for x in proc)
    al_b = np.zeros((B, K_max, P_max, 22), dtype=np.float32)
    cf_b = np.zeros((B, K_max, 18), dtype=np.float32)
    az_b = np.zeros((B, K_max, 2), dtype=np.float32)
    mz_b = np.zeros((B, P_max), dtype=np.float32)
    it_b = np.zeros((B, P_max), dtype=np.float32)
    pv_b = np.zeros((B, P_max), dtype=bool)
    cv_b = np.zeros((B, K_max), dtype=bool)
    be_b = np.zeros((B, P_max, 2), dtype=np.float32)
    tp_b = np.full(B, -1, dtype=np.int64)
    ab_b = np.zeros(B, dtype=np.float32)

    for bi, (al, cf, az, pk_mz, pk_it, pk_v, pk_be, t_pos, is_abs, K, P) in enumerate(proc):
        al_b[bi, :K, :P] = al
        cf_b[bi, :K] = cf
        az_b[bi, :K] = az
        mz_b[bi, :P] = pk_mz
        it_b[bi, :P] = pk_it
        pv_b[bi, :P] = pk_v
        cv_b[bi, :K] = True
        be_b[bi, :P] = pk_be
        tp_b[bi] = t_pos
        ab_b[bi] = is_abs

    return dict(
        align_feat=torch.from_numpy(al_b).to(device),
        cand_feat=torch.from_numpy(cf_b).to(device),
        anchor_z=torch.from_numpy(az_b).to(device),
        pk_mz=torch.from_numpy(mz_b).to(device),
        pk_int=torch.from_numpy(it_b).to(device),
        pk_valid=torch.from_numpy(pv_b).to(device),
        cand_valid=torch.from_numpy(cv_b).to(device),
        pk_best_expl=torch.from_numpy(be_b).to(device),
        t_pos=torch.from_numpy(tp_b).to(device),
        is_abs=torch.from_numpy(ab_b).to(device),
    )


@torch.inference_mode()
def score_slates(
    model: S37RegioSlateHead,
    slates: list[dict],
    device: torch.device,
    bs: int = 32,
    shuffle_align: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    model.eval()
    rng = np.random.default_rng(123)
    sc_map, abs_map = {}, {}
    for i in range(0, len(slates), bs):
        sub = slates[i : i + bs]
        b = collate_slates(sub, device, train_aug=False, rng=rng, shuffle_align=shuffle_align)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sc, ab = model(
                b["align_feat"], b["cand_feat"], b["anchor_z"],
                b["pk_mz"], b["pk_int"], b["pk_valid"], b["cand_valid"], b["pk_best_expl"],
            )
        sc_np = sc.float().cpu().numpy()
        ab_np = ab.float().cpu().numpy()
        for bi, rec in enumerate(sub):
            K = rec["align_feat"].shape[0]
            sc_map[rec["mid"]] = sc_np[bi, :K]
            abs_map[rec["mid"]] = float(ab_np[bi])
    return sc_map, abs_map


def solo_mrr(slates: list[dict], sc_map: dict[str, np.ndarray]) -> tuple[float, float, int]:
    rrs, t1s = [], []
    for rec in slates:
        lbl = rec["labels"]
        if not (lbl == 1).any():
            continue
        sc = sc_map[rec["mid"]]
        ord_i = np.argsort(-sc, kind="mergesort")
        for r, idx in enumerate(ord_i):
            if lbl[idx] == 1:
                rrs.append(1.0 / (r + 1))
                t1s.append(1.0 if r == 0 else 0.0)
                break
    return float(np.mean(rrs)), float(np.mean(t1s)), len(rrs)


def main() -> None:
    device = torch.device("cuda")
    t_start = time.time()

    # 1. Build & Extract
    train_items = build_train_items(n_train_target=4000, seed=42)
    p0_items = build_p0_items()
    np_items = build_np246_items()

    tr_slates = extract_and_cache("train4k", train_items, device)
    p0_slates = extract_and_cache("p0_1485", p0_items, device)
    np_slates = extract_and_cache("np246", np_items, device)

    # Split tr_slates into 3,500 train / 500 internal val (ZERO peeking at P0 or np246!)
    val_slates = tr_slates[:500]
    fit_slates = tr_slates[500:]
    print(f"\n[Pilot] Train={len(fit_slates)} slates | Internal Val={len(val_slates)} | Test P0={len(p0_slates)} | Test np246={len(np_slates)}", flush=True)

    # Check baseline anchor solo MRR on Internal Val & P0
    def _anchor_solo(slates, mode):
        m = {}
        for rec in slates:
            if mode == "v12": m[rec["mid"]] = rec["v12_c75"]
            elif mode == "v14": m[rec["mid"]] = rec["v14_bl75"]
            elif mode == "avg": m[rec["mid"]] = 0.5 * rec["anchor_z"][:, 0] + 0.5 * rec["anchor_z"][:, 1]
        return solo_mrr(slates, m)

    for nm, sl in [("InternalVal", val_slates), ("P0-1485", p0_slates)]:
        r12, t12, n = _anchor_solo(sl, "v12")
        r14, t14, _ = _anchor_solo(sl, "v14")
        rav, tav, _ = _anchor_solo(sl, "avg")
        print(f"  [{nm} n={n}] V12={r12:.5f}(T1={t12:.4f}) | V14={r14:.5f}(T1={t14:.4f}) | Avg(V12+V14)={rav:.5f}(T1={tav:.4f})", flush=True)

    # 2. Train S37RegioSlateHead
    torch.manual_seed(42)
    np.random.seed(42)
    model = S37RegioSlateHead(
        d_align=22, d_cand=18, d=192, n_heads=6,
        peak_slate_layers=2, peak_nl_layers=2, cand_set_layers=3, dropout=0.15,
    ).to(device)
    # Initialize final score_head layer near zero so training starts smoothly from V12+V14 anchor
    nn.init.zeros_(model.score_head[-1].weight)
    nn.init.zeros_(model.score_head[-1].bias)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Train] S37RegioSlateHead params={n_params:,} (25 epochs, B=16, lr=3e-4)", flush=True)

    epochs = 25
    bs = 16
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    rng = np.random.default_rng(42)

    best_val_mrr = -1.0
    best_sd = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(fit_slates))
        tr_rank_l, tr_abs_l, n_b = 0.0, 0.0, 0
        t_ep = time.time()
        for i in range(0, len(fit_slates), bs):
            sub = [fit_slates[j] for j in perm[i : i + bs]]
            b = collate_slates(sub, device, train_aug=True, rng=rng, absent_prob=0.25)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sc, ab = model(
                    b["align_feat"], b["cand_feat"], b["anchor_z"],
                    b["pk_mz"], b["pk_int"], b["pk_valid"], b["cand_valid"], b["pk_best_expl"],
                )
                # Listwise CE + soft pairwise margin on present slates
                pres = b["t_pos"] >= 0
                if pres.any():
                    sc_p = sc[pres]
                    tp_p = b["t_pos"][pres]
                    loss_ce = F.cross_entropy(sc_p, tp_p, label_smoothing=0.02)
                    # Pairwise margin vs hardest negative
                    pos_s = sc_p.gather(1, tp_p.unsqueeze(1)).squeeze(1)
                    sc_neg = sc_p.clone()
                    sc_neg.scatter_(1, tp_p.unsqueeze(1), -1e4)
                    hard_neg = sc_neg.max(dim=1).values
                    loss_pair = F.softplus(1.0 - (pos_s - hard_neg)).mean()
                    loss_rank = loss_ce + 0.25 * loss_pair
                else:
                    loss_rank = sc.sum() * 0.0
                # Absent head BCE (pos_weight=2.0 since absent is ~25%)
                loss_abs = F.binary_cross_entropy_with_logits(ab, b["is_abs"], pos_weight=torch.tensor(2.0, device=device))
                loss = loss_rank + 0.35 * loss_abs
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_rank_l += float(loss_rank.item())
            tr_abs_l += float(loss_abs.item())
            n_b += 1
        sched.step()

        # Internal Val evaluation (present + synthetic absent for AUROC)
        sc_v, ab_v = score_slates(model, val_slates, device)
        v_mrr, v_t1, _ = solo_mrr(val_slates, sc_v)
        # Also evaluate synthetic absent AUROC on internal val (drop truth on val_slates)
        val_abs_list = []
        for rec in val_slates[:250]:
            lbl = rec["labels"]
            keep = lbl == 0
            if keep.sum() >= 3:
                r2 = dict(rec)
                r2["align_feat"] = rec["align_feat"][keep]
                r2["cand_feat"] = rec["cand_feat"][keep]
                r2["anchor_z"] = rec["anchor_z"][keep]
                r2["labels"] = lbl[keep]
                al_f = r2["align_feat"].astype(np.float32)
                b12 = np.clip(np.maximum(al_f[:, :, 8].max(axis=0) * 0.5, al_f[:, :, 6].max(axis=0) * 2.0), 0.0, 1.0)
                b14 = np.clip(np.maximum(al_f[:, :, 14].max(axis=0) * 0.5, al_f[:, :, 12].max(axis=0) * 2.0), 0.0, 1.0)
                r2["pk_best_expl"] = np.stack([b12, b14], axis=-1).astype(np.float16)
                val_abs_list.append(r2)
        _, ab_v_drop = score_slates(model, val_abs_list, device)
        y_ab = [0] * len(val_slates[:250]) + [1] * len(val_abs_list)
        s_ab = [ab_v[r["mid"]] for r in val_slates[:250]] + [ab_v_drop[r["mid"]] for r in val_abs_list]
        v_auc = float(roc_auc_score(y_ab, s_ab))

        history.append(dict(ep=ep, rank_l=tr_rank_l / n_b, abs_l=tr_abs_l / n_b, val_mrr=v_mrr, val_t1=v_t1, val_auc=v_auc))
        if ep in (1, 5, 10, 15, 20, 25) or v_mrr > best_val_mrr:
            mark = "*" if v_mrr > best_val_mrr else " "
            print(f"  Ep {ep:02d}{mark} | rankL={tr_rank_l/n_b:.4f} absL={tr_abs_l/n_b:.4f} | val_MRR={v_mrr:.5f} T1={v_t1:.4f} absAUC={v_auc:.4f} ({time.time()-t_ep:.1f}s)", flush=True)
        if v_mrr > best_val_mrr:
            best_val_mrr = v_mrr
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ckpt_p = OUT_DIR / "best_c3_regioslate_pilot.pt"
    torch.save(dict(cfg=model.cfg, state_dict=best_sd, best_val_mrr=best_val_mrr, history=history), ckpt_p)
    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})

    # =========================================================================
    # 3. HARD PHASE-0 KILL GATE EVALUATION ON P0-1485 & np246 STRICT_0LEAK_202!
    # =========================================================================
    print("\n" + "=" * 84)
    print("PHASE-0 KILL GATE EVALUATION (ZERO-PEEK P0-1485 + np246 STRICT_0LEAK_202)")
    print("=" * 84)

    sc_p0, ab_p0 = score_slates(model, p0_slates, device, shuffle_align=False)
    sc_p0_shuf, _ = score_slates(model, p0_slates, device, shuffle_align=True)
    sc_np, ab_np = score_slates(model, np_slates, device, shuffle_align=False)
    sc_np_shuf, _ = score_slates(model, np_slates, device, shuffle_align=True)

    # Gate 1: Solo MRR on P0-1485
    p0_v12, p0_v12_t1, n_p0_h = _anchor_solo(p0_slates, "v12")
    p0_v14, p0_v14_t1, _ = _anchor_solo(p0_slates, "v14")
    p0_avg, p0_avg_t1, _ = _anchor_solo(p0_slates, "avg")
    p0_c3, p0_c3_t1, _ = solo_mrr(p0_slates, sc_p0)
    p0_sh, p0_sh_t1, _ = solo_mrr(p0_slates, sc_p0_shuf)
    print(f"[Gate 1: P0-1485 Solo MRR (n={n_p0_h} hits)]")
    print(f"  V12-XL (4-spec):       MRR={p0_v12:.5f} T1={p0_v12_t1:.4f}")
    print(f"  V14-D3 (4-spec):       MRR={p0_v14:.5f} T1={p0_v14_t1:.4f}")
    print(f"  Avg(V12+V14):          MRR={p0_avg:.5f} T1={p0_avg_t1:.4f}")
    print(f"  C3 RegioSlate-Head:    MRR={p0_c3:.5f} T1={p0_c3_t1:.4f} (vs Avg: {p0_c3-p0_avg:+.5f}, vs V14: {p0_c3-p0_v14:+.5f})")
    print(f"  C3 SHUFFLE_NULL:       MRR={p0_sh:.5f} T1={p0_sh_t1:.4f} (collapse={(p0_c3-p0_sh)/max(p0_c3-0.18,1e-6)*100:.1f}%)")

    # Gate 3: Absent-Head AUROC on P0 Class 3 (true absent!) vs Class 1+2 (present!)
    df_p0 = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    cls_map = df_p0.groupby("molecule_id")["true_class"].first().to_dict()
    y_c3, s_c3 = [], []
    y_c3_c2, s_c3_c2 = [], []
    for rec in p0_slates:
        mid = rec["mid"]
        cls = str(cls_map[mid])
        has_t = int((rec["labels"] == 1).any())
        y_c3.append(1 if cls == "class3" else 0)
        s_c3.append(ab_p0[mid])
        if cls in ("class2", "class3"):
            y_c3_c2.append(1 if cls == "class3" else 0)
            s_c3_c2.append(ab_p0[mid])
    auc_all = float(roc_auc_score(y_c3, s_c3))
    auc_c23 = float(roc_auc_score(y_c3_c2, s_c3_c2))
    print(f"\n[Gate 3: P0 Absent-Head AUROC]")
    print(f"  Class3 (239 absent) vs Class1+2 (1,246): AUROC = {auc_all:.4f}")
    print(f"  Class3 (239 absent) vs Class2   (571):   AUROC = {auc_c23:.4f}")

    # Save P0 & np246 C3 scores for downstream C1 integration check!
    p0_rows = []
    for rec, it in zip(p0_slates, p0_items):
        sc = sc_p0[rec["mid"]]
        sh = sc_p0_shuf[rec["mid"]]
        ab = ab_p0[rec["mid"]]
        for smi, s_v, sh_v in zip(it["smis"], sc, sh):
            p0_rows.append((rec["mid"], smi, float(s_v), float(sh_v), float(ab)))
    pd.DataFrame(p0_rows, columns=["molecule_id", "smiles", "c3_score", "c3_shuf", "c3_absent"]).to_parquet(
        OUT_DIR / "p0_c3_scores.parquet", index=False
    )

    np_rows = []
    for rec, it in zip(np_slates, np_items):
        sc = sc_np[rec["mid"]]
        sh = sc_np_shuf[rec["mid"]]
        ab = ab_np[rec["mid"]]
        for smi, s_v, sh_v in zip(it["smis"], sc, sh):
            np_rows.append((rec["mid"], smi, float(s_v), float(sh_v), float(ab)))
    pd.DataFrame(np_rows, columns=["molecule_id", "smiles", "c3_score", "c3_shuf", "c3_absent"]).to_parquet(
        OUT_DIR / "np246_c3_scores.parquet", index=False
    )

    # Gate 4: End-to-End Integration ON TOP OF Unified C1 on P0 (STD, WEAK_ABSENT, ULTRA_STRONG) & np246 STRICT202!
    from scripts.eval_s37_c1_adjudicator import cluster_boot_delta, eval_weighted
    from scripts.eval_s37_c1_stress_test import make_weak_absent_mols
    from scripts.eval_s37_c1_unified import apply_unified_c1, make_ultra_strong_orders, replay_e160_8p
    from scripts.eval_s37_p0_fidelity_and_censuses import _mrr_from_order, _z, apply_c2_arm, replay_e160_keep1

    c3_p0_df = pd.read_parquet(OUT_DIR / "p0_c3_scores.parquet")
    df_p0 = df_p0.merge(c3_p0_df, on=["molecule_id", "smiles"], how="left")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    scaf_map = dict(zip(mols_df["ik14"].astype(str), mols_df["murcko_scaf"].astype(str)))

    mols_std = {}
    for mid, g in df_p0.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mols_std[str(mid)] = dict(
            df=g, labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]), polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]), ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
        )
    cls_counts = pd.Series([v["true_class"] for v in mols_std.values()]).value_counts().to_dict()
    w30 = {m: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_std.items()}

    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_std.items()}
    ord_e160_6p = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_std.items()}
    ord_strat_6p = {m: (ord_base[m] if md["weak"] else ord_e160_6p[m]) for m, md in mols_std.items()}
    ord_0531, _ = apply_c2_arm(mols_std, ord_strat_6p, arm="a", include_v12=False)
    ord_e160_8p = {m: replay_e160_8p(md["df"]) for m, md in mols_std.items()}
    ord_strat_8p = {m: (ord_base[m] if md["weak"] else ord_e160_8p[m]) for m, md in mols_std.items()}

    # Also build 9P R2-25 adding C3 RegioSlate!
    def replay_e160_9p(g: pd.DataFrame, col_c3: str = "c3_score", w_c3: float = 0.45) -> list[int]:
        n = len(g)
        base_ord = list(range(n))
        if n < 3 or float(g["lib_max"].iloc[0]) >= 0.825:
            return base_ord
        f0 = str(g["formula"].iloc[0])
        forms = g["formula"].astype(str).tolist()
        ice, gl = g["ice"].to_numpy(float), g["gl"].to_numpy(float)
        v10, v9, cp, v11 = g["v10_cv"].to_numpy(float), g["v9_cv"].to_numpy(float), g["v7cp_cv"].to_numpy(float), g["v11_cv"].to_numpy(float)
        v12, v14, c3 = g["v12_c75"].to_numpy(float), g["v14_bl75"].to_numpy(float), g[col_c3].to_numpy(float)
        has_i, has_g = int(np.isfinite(ice).sum()) >= 2, int(np.isfinite(gl).sum()) >= 2
        if has_i and has_g:
            sig = 0.25 * _z(ice) + 0.25 * _z(gl) + 0.22 * _z(v10) + 0.10 * _z(v9) + 0.10 * _z(cp) + 0.08 * _z(v11)
        elif has_i:
            sig = 0.34 * _z(ice) + 0.26 * _z(v10) + 0.14 * _z(v9) + 0.14 * _z(cp) + 0.12 * _z(v11)
        elif has_g:
            sig = 0.34 * _z(gl) + 0.26 * _z(v10) + 0.14 * _z(v9) + 0.14 * _z(cp) + 0.12 * _z(v11)
        else:
            sig = 0.48 * _z(v10) + 0.22 * _z(v9) + 0.16 * _z(cp) + 0.14 * _z(v11)
        sig = sig + 0.35 * _z(v12) + 0.35 * _z(v14) + w_c3 * _z(c3)
        sf_idx = [i for i in range(1, n) if forms[i] == f0]
        if len(sf_idx) < 2:
            return base_ord
        keys = {i: -math.log(1.0 + (i + 1)) + 0.50 * float(sig[i]) for i in sf_idx}
        sf_sorted = sorted(sf_idx, key=lambda i: (-keys[i], i))
        new_ord = list(base_ord)
        for sp, ci in zip(sf_idx, sf_sorted):
            new_ord[sp] = ci
        return new_ord

    ord_strat_9p = {m: (ord_base[m] if md["weak"] else replay_e160_9p(md["df"])) for m, md in mols_std.items()}
    mols_wa = make_weak_absent_mols(mols_std, ord_0531)
    ord_str_0531, _ = apply_c2_arm(mols_std, make_ultra_strong_orders(mols_std, ord_strat_6p), arm="a", include_v12=False)

    n6 = ["v10_cv", "v9_cv", "v7cp_cv", "v11_cv", "v12_c75", "v14_bl75"]
    n7 = n6 + ["c3_score"]
    n7_sh = n6 + ["c3_shuf"]

    print(f"\n[Gate 4: End-to-End Integration on P0-1485 vs sanpier 0.531]")
    for tag_n, base_o, n_cols in [
        ("C1_V2 (6P, no C3)", ord_strat_8p, n6),
        ("C1_V2 + C3 (7P+IG + 9P R2-25)", ord_strat_9p, n7),
        ("C1_V2 + C3_SHUF (control)", ord_strat_8p, n7_sh),
    ]:
        cfg = dict(
            neural_cols=n_cols, arma_on=True, arma_cap=15,
            armb_on=True, armb_nw_only=False, armb_min_fu=1.5, armb_min_ag=0.2, armb_cap=25,
            cf_on=True, cf_nw_only=False, cf_min_fu=1.2, cf_min_ag=0.15, cf_cap=20,
            flg_on=False,
        )
        o_new, aud = apply_unified_c1(mols_std, base_o, cfg, shuffle_scores=False)
        o_str, _ = apply_unified_c1(mols_std, make_ultra_strong_orders(mols_std, base_o), cfg, shuffle_scores=False)
        b_std = cluster_boot_delta(mols_std, ord_0531, o_new, w30, scaf_map)
        b_wa = cluster_boot_delta(mols_wa, ord_0531, o_new, w30, scaf_map)
        b_str = cluster_boot_delta(mols_std, ord_str_0531, o_str, w30, scaf_map)
        print(f"  {tag_n:32s} | STD={b_std['delta']:+.5f} [{b_std['ci_lo']:+.5f},{b_std['ci_hi']:+.5f}] | WA={b_wa['delta']:+.5f} | STR={b_str['delta']:+.5f}")

    # Also solo MRR on np246 STRICT_0LEAK_202!
    jn_excl_iks = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    np_strict = [r for r in np_slates if r["mid"][:14] in jn_excl_iks]
    n12, nt12, n_np_h = _anchor_solo(np_strict, "v12")
    n14, nt14, _ = _anchor_solo(np_strict, "v14")
    nav, ntav, _ = _anchor_solo(np_strict, "avg")
    nc3, ntc3, _ = solo_mrr(np_strict, sc_np)
    nsh, ntsh, _ = solo_mrr(np_strict, sc_np_shuf)
    print(f"\n[Gate 1b: np246 STRICT_0LEAK_202 Solo MRR (n={n_np_h} hits)]")
    print(f"  V12-XL: {n12:.5f} | V14-D3: {n14:.5f} | Avg: {nav:.5f} | C3: {nc3:.5f} (vs Avg: {nc3-nav:+.5f}) | SHUF: {nsh:.5f}")

    summary = dict(
        elapsed_s=round(time.time() - t_start, 1),
        best_val_mrr=best_val_mrr,
        p0_solo=dict(v12=p0_v12, v14=p0_v14, avg=p0_avg, c3=p0_c3, shuf=p0_sh),
        p0_absent_auc=dict(all=auc_all, c2_vs_c3=auc_c23),
        np246_strict_solo=dict(v12=n12, v14=n14, avg=nav, c3=nc3, shuf=nsh),
    )
    (OUT_DIR / "c3_pilot_report.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {OUT_DIR / 'c3_pilot_report.json'} (total {time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
