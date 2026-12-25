#!/usr/bin/env python3
"""Track 1 Local Proof on Zero-Leakage Fold-0 P0 Ruler (`n=1,492` mols):
  Upstream 25 -> 37 Whole-DB Injection (Top-12 novel from 902k BioNP+PCL via Fold-0 S38+S39)
  scored APPLE-TO-APPLE by ALL 8 Zero-Leakage Physics Judges:
    ICEBERG 2.1 + GLACIER + V10_CV + V9_CV + V7CP_CV + V11_CV + S35 V12-XL + S36 V14-D3
  plus Fold-0 S38 + S39 retrieval scores (10 models total on all 37 candidates!).

Every intermediate score table is cached under `experiments/s54_breakthrough/p0_track1_novel12_scores/`
so the proof is 100% resumable and zero-leakage.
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
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
QROOT = ROOT / "data/quarantine_dec7"
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
ICE_PKG = DS_ROOT / "ahmedberatozer-casmi26-iceberg"
GL_PKG = DS_ROOT / "ahmedberatozer-casmi26-glacier"
JN_CODE = ROOT / "experiments/public_intel_1209/datasets/jnliang_train"

for p in (str(ROOT), str(ROOT / "scripts"), str(JN_CODE), str(ICE_PKG), str(GL_PKG)):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.score_s37_p0_all8 import (
    V10_PT, V9_PT, V7G_PT, V7CP_PT, V11_PT, V12_PT, V14_PT,
    _parse_jn_one, _parse_s20_one, _parse_v14_one,
)
from src.s38_specbienc_features import encode_metadata, encode_peaks
from src.s38_specbienc_model import SpectrumCandidateModel
from src.s39_dreams_backbone import (
    DreaMS, S39DreaMSAdapterModel, deserialize_ssl_args,
    encode_dreams_spectrum, extract_dreams_h_prec_h_frag,
)

RULER_DIR = ROOT / "experiments/s37_p0_ruler"
OUT_DIR = ROOT / "experiments/s54_breakthrough"
SC_DIR = OUT_DIR / "p0_track1_novel12_scores"
SC_DIR.mkdir(parents=True, exist_ok=True)


def znorm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x)
    if m.sum() < 2:
        return np.zeros_like(x)
    s = np.std(x[m])
    if s < 1e-8:
        return np.zeros_like(x)
    out = np.zeros_like(x)
    out[m] = (x[m] - np.mean(x[m])) / s
    return out


def zrrf(x: np.ndarray, k: float = 4.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    m = np.isfinite(x)
    if m.sum() < 2 or np.std(x[m]) < 1e-8:
        return np.zeros_like(x)
    z = znorm(x)
    ranks = np.full(len(x), len(x), dtype=np.float64)
    ord_m = np.argsort(-x[m], kind="stable")
    idx_m = np.flatnonzero(m)
    ranks[idx_m[ord_m]] = np.arange(1, len(idx_m) + 1, dtype=np.float64)
    rrf = np.zeros_like(x)
    rrf[m] = 1.0 / (k + ranks[m])
    return 0.75 * z + 0.25 * znorm(rrf)


def build_novel12_and_retrieval_scores(device: torch.device) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 1: Retrieve Top-12 novel whole-DB candidates from 902k BioNP+PCL using Fold-0 S38+S39."""
    nov_pq = SC_DIR / "novel12_slates.parquet"
    ret_pq = SC_DIR / "all37_s38_s39_scores.parquet"
    if nov_pq.exists() and ret_pq.exists():
        print("[1/5] Loading cached novel12_slates & s38/s39 scores...", flush=True)
        return pd.read_parquet(nov_pq), pd.read_parquet(ret_pq)

    t0 = time.time()
    print("[1/5] Retrieving Top-12 novel whole-DB candidates (Fold-0 2-seed S38+S39, 100% 0-leak)...", flush=True)
    base_df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    pm = pd.read_parquet(RULER_DIR / "p0_molecules.parquet").drop_duplicates("ik14").set_index("ik14")
    with open(RULER_DIR / "p0_query_spectra.pkl", "rb") as f:
        qspec = pickle.load(f)

    tmeta = pd.read_parquet(ROOT / "input/train.parquet", columns=["inchikey14", "ingest_lib"])
    np_tbl = pd.read_parquet(
        DS_ROOT / "dmitriigluzdov-casmi26-natural-product-knowledge-table/natural_products.parquet",
        columns=["ik14"],
    )
    nat_ik14 = set(np_tbl["ik14"].astype(str).str[:14].dropna())
    e180_ik14 = set(tmeta.loc[tmeta["ingest_lib"] == "enveda-180", "inchikey14"].dropna())
    tier_a = e180_ik14 - nat_ik14

    # Load 902k BioNP+PCL pool (same clean pool as S39 bundle, excluding tier_a)
    co2 = pd.read_parquet(ROOT / "data/whole_db_pools/coconut2_structures.parquet", columns=["inchikey14", "smiles", "exact_mass"])
    ch = pd.read_parquet(ROOT / "data/whole_db_pools/chebi_lmsd_structures.parquet", columns=["inchikey14", "smiles", "monoisotopic_mass"])
    pcl_meta = pickle.load(open(ROOT / "data/whole_db_pools/pubchemlite_meta.pkl", "rb"))
    pcl_mass = np.load(ROOT / "data/whole_db_pools/pubchemlite_mass.npy")

    pool = {}
    for df_s, mcol in [(co2, "exact_mass"), (ch, "monoisotopic_mass")]:
        for k, smi, m in zip(df_s["inchikey14"].astype(str), df_s["smiles"].astype(str), df_s[mcol].astype(np.float64)):
            k14 = k[:14]
            if k14 not in tier_a and k14 not in pool and math.isfinite(m) and m > 0:
                pool[k14] = (m, smi, 1)
    for k, smi, m in zip(pcl_meta["keys"], pcl_meta["smiles"], pcl_mass):
        k14 = str(k)[:14]
        mf = float(m)
        if k14 not in tier_a and k14 not in pool and math.isfinite(mf) and mf > 0:
            pool[k14] = (mf, str(smi), 2)

    all_keys = np.array(list(pool.keys()), dtype=object)
    all_masses = np.array([pool[k][0] for k in all_keys], dtype=np.float64)
    all_smis = [pool[k][1] for k in all_keys]
    all_src = np.array([pool[k][2] for k in all_keys], dtype=np.int8)
    ord_m = np.argsort(all_masses, kind="stable")
    all_keys, all_masses, all_src = all_keys[ord_m], all_masses[ord_m], all_src[ord_m]
    all_smis = [all_smis[i] for i in ord_m]

    p0_mids = sorted(base_df["molecule_id"].astype(str).unique())
    base_keys_by_mid = {}
    base_smis_by_mid = {}
    meta = {}
    for mid, grp in base_df.groupby("molecule_id", sort=False):
        mid = str(mid)
        g = grp.sort_values("base_rank")
        base_keys_by_mid[mid] = [str(k)[:14] for k in g["cand_key"].tolist()]
        base_smis_by_mid[mid] = [str(s) for s in g["smiles"].tolist()]
        row = pm.loc[mid]
        meta[mid] = dict(
            q_nm=float(row["q_nm"]),
            metric_key=str(row["metric_key"])[:14],
            lib_max=float(g["lib_max"].iloc[0]),
            polarity=str(g["polarity"].iloc[0]),
            true_class=str(g["true_class"].iloc[0]),
            weak=bool(g["weak"].iloc[0]),
            ice_covered=bool(g["ice_covered"].iloc[0]),
        )

    # Strictly unsupervised polarity ppm offset from lib_max >= 0.85
    ppm_res = {"pos_only": [], "neg_only": [], "dual": []}
    for mid in p0_mids:
        if meta[mid]["lib_max"] >= 0.85 and base_keys_by_mid[mid]:
            r1k = base_keys_by_mid[mid][0]
            if r1k in pool:
                q_nm, rm = meta[mid]["q_nm"], pool[r1k][0]
                if q_nm > 0 and rm > 0:
                    ppm = (rm - q_nm) / q_nm * 1e6
                    if abs(ppm) <= 25.0:
                        ppm_res[meta[mid]["polarity"]].append(ppm)
    med_off = {k: float(np.median(v)) if len(v) >= 5 else 0.0 for k, v in ppm_res.items()}
    print(f"  Unsupervised ppm offsets: {med_off}", flush=True)

    # Load precomputed P0 candidate FPs
    fp_cache = ROOT / "data/s39_dreams_cache/p0_cand_fps_cache.npz"
    z = np.load(fp_cache, allow_pickle=True)
    uniq_ik = z["uniq_ik"].tolist()
    fp2_np = np.unpackbits(z["fp2_packed"], axis=1)[:, :2048]
    mfp_np = np.unpackbits(z["mfp_packed"], axis=1)[:, :3238]
    ik_to_di = {str(k): i for i, k in enumerate(uniq_ik)}
    fp2_t = torch.from_numpy(fp2_np).to(device=device, dtype=torch.float32)
    mfp_t = torch.from_numpy(mfp_np).to(device=device, dtype=torch.float32)

    # Load Fold-0 S38 (2-seed) + DreaMS FP16 + Fold-0 S39 (2-seed best_validation_model.pt)
    s38_members = []
    for cp in [
        ROOT / "experiments/s38_specbienc/w384l6_f0_np4/best_validation_model.pt",
        ROOT / "experiments/s38_specbienc/w512l8_f0_np4/best_validation_model.pt",
    ]:
        ck = torch.load(cp, map_location=device, weights_only=True)
        m = SpectrumCandidateModel(ck["cfg"]).to(device)
        m.load_state_dict(ck["state_dict"]); m.eval()
        s38_members.append(m)

    bb_ck = torch.load(ROOT / "data/dreams_ssl/dreams_backbone_fp16.pt", map_location="cpu", weights_only=False)
    bb = DreaMS(deserialize_ssl_args(bb_ck["ssl_args"])).to(device)
    bb.load_state_dict({k: v.float() for k, v in bb_ck["state_dict"].items()}, strict=True)
    bb.eval()

    s39_members = []
    for cp in [
        ROOT / "experiments/s39_dreams/s39_f0_v2_h1024_s42/best_validation_model.pt",
        ROOT / "experiments/s39_dreams/s39_f0_v2_h1280_s137/best_validation_model.pt",
    ]:
        ck = torch.load(cp, map_location=device, weights_only=True)
        m = S39DreaMSAdapterModel(ck["cfg"]).to(device)
        m.load_state_dict(ck["state_dict"]); m.eval()
        s39_members.append(m)

    # Encode all candidate molecule embeddings once
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        s38_mol_embs = []
        for m in s38_members:
            chunks = [m.encode_molecules(fp2_t[s:s+8192]).float() for s in range(0, len(fp2_t), 8192)]
            s38_mol_embs.append(torch.cat(chunks, dim=0))
        s39_mol_embs = []
        for m in s39_members:
            chunks = [m.encode_molecules(mfp_t[s:s+8192]).float() for s in range(0, len(mfp_t), 8192)]
            s39_mol_embs.append(torch.cat(chunks, dim=0))

    # Encode all P0 query spectra
    pk_list, ln_list, mt_list, aid_list, dr_list, owner = [], [], [], [], [], []
    for mi, mid in enumerate(p0_mids):
        for sp in qspec.get(mid, []):
            try:
                pk, ln = encode_peaks(sp["mz"], sp["it"], float(sp["prec"]), max_peaks=96)
                mt, aid = encode_metadata(float(sp["prec"]), str(sp["adduct"]), str(sp.get("mode", "")), sp.get("ce"))
                dr = encode_dreams_spectrum(sp["mz"], sp["it"], float(sp["prec"]), max_peaks=128)
            except Exception:
                continue
            pk_list.append(pk); ln_list.append(ln); mt_list.append(mt); aid_list.append(aid); dr_list.append(dr); owner.append(mi)

    pk_t = torch.from_numpy(np.stack(pk_list)).to(device)
    ln_t = torch.tensor(ln_list, device=device, dtype=torch.long)
    mt_t = torch.from_numpy(np.stack(mt_list)).to(device)
    aid_t = torch.tensor(aid_list, device=device, dtype=torch.long)
    dr_t = torch.from_numpy(np.stack(dr_list)).to(device)
    own_np = np.asarray(owner, dtype=np.int64)
    n_q = len(p0_mids)

    with torch.inference_mode():
        hp_l, hf_l = [], []
        for s in range(0, len(dr_t), 128):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hp, hf = extract_dreams_h_prec_h_frag(bb, dr_t[s:s+128])
            hp_l.append(hp.float()); hf_l.append(hf.float())
        hp_all = torch.cat(hp_l, dim=0)
        hf_all = torch.cat(hf_l, dim=0)

        own_t = torch.tensor(own_np, device=device, dtype=torch.long)
        cnt_t = torch.bincount(own_t, minlength=n_q).clamp_min(1).float().unsqueeze(-1)

        s38_q_embs = []
        for m in s38_members:
            zs = []
            for s in range(0, len(pk_t), 512):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z, _ = m.encode_spectra(pk_t[s:s+512], ln_t[s:s+512], mt_t[s:s+512], aid_t[s:s+512])
                zs.append(z.float())
            za = torch.cat(zs, dim=0)
            qm = torch.zeros((n_q, za.shape[1]), device=device).index_add_(0, own_t, za) / cnt_t
            s38_q_embs.append(torch.nn.functional.normalize(qm, dim=-1))

        s39_q_embs = []
        for m in s39_members:
            zs = []
            for s in range(0, len(hp_all), 512):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    z, _ = m.encode_spectra_from_dreams(hp_all[s:s+512], hf_all[s:s+512], mt_t[s:s+512], aid_t[s:s+512])
                zs.append(z.float())
            za = torch.cat(zs, dim=0)
            qm = torch.zeros((n_q, za.shape[1]), device=device).index_add_(0, own_t, za) / cnt_t
            s39_q_embs.append(torch.nn.functional.normalize(qm, dim=-1))

    # For every P0 molecule, score all ±15ppm 902k candidates + base Top-25, select Top-12 novel
    taut = rdMolStandardize.TautomerEnumerator()
    taut.SetMaxTautomers(64); taut.SetMaxTransforms(64)
    cik_cache = {}
    def canon_ik14(smi: str, fb: str) -> str:
        if smi in cik_cache: return cik_cache[smi]
        try:
            mol = Chem.MolFromSmiles(smi)
            if mol is not None:
                Chem.RemoveStereochemistry(mol)
                mol = taut.Canonicalize(mol)
                ik = Chem.MolToInchiKey(mol)
                if ik and len(ik) >= 14:
                    cik_cache[smi] = ik[:14]
                    return ik[:14]
        except Exception:
            pass
        cik_cache[smi] = fb[:14]
        return fb[:14]

    novel_rows = []
    ret_rows = []
    for mi, mid in enumerate(p0_mids):
        m_info = meta[mid]
        nm = m_info["q_nm"]
        off = med_off.get(m_info["polarity"], 0.0)
        lo15 = int(np.searchsorted(all_masses, nm * (1.0 + (off - 15.0) * 1e-6), "left"))
        hi15 = int(np.searchsorted(all_masses, nm * (1.0 + (off + 15.0) * 1e-6), "right"))
        b_keys = base_keys_by_mid[mid]
        b_smis = base_smis_by_mid[mid]
        b_set = set(b_keys)
        b_cset = {canon_ik14(s, k) for s, k in zip(b_smis, b_keys)}

        # Gather all candidates (base + pool window) that have cached FPs
        win_ks = [str(all_keys[pi]) for pi in range(lo15, hi15)]
        win_smis = [all_smis[pi] for pi in range(lo15, hi15)]
        win_ms = [float(all_masses[pi]) for pi in range(lo15, hi15)]
        win_srcs = [int(all_src[pi]) for pi in range(lo15, hi15)]

        all_c_ks = list(b_keys) + win_ks
        di_list = [ik_to_di.get(k, -1) for k in all_c_ks]
        valid_pos = [j for j, d in enumerate(di_list) if d >= 0]
        s38_sc = np.full(len(all_c_ks), np.nan, dtype=np.float64)
        s39_sc = np.full(len(all_c_ks), np.nan, dtype=np.float64)
        if valid_pos:
            d_idx = torch.tensor([di_list[j] for j in valid_pos], device=device, dtype=torch.long)
            sc38 = 0.5 * ((s38_mol_embs[0][d_idx] @ s38_q_embs[0][mi]) + (s38_mol_embs[1][d_idx] @ s38_q_embs[1][mi])).cpu().numpy()
            sc39 = 0.5 * ((s39_mol_embs[0][d_idx] @ s39_q_embs[0][mi]) + (s39_mol_embs[1][d_idx] @ s39_q_embs[1][mi])).cpu().numpy()
            s38_sc[valid_pos] = sc38
            s39_sc[valid_pos] = sc39

        nb = len(b_keys)
        # Record base s38/s39 scores
        for j in range(nb):
            ret_rows.append(dict(molecule_id=mid, smiles=b_smis[j], s38_score=float(s38_sc[j]), s39_score=float(s39_sc[j]), is_novel=False, pool_src=0))

        # Rank novel pool candidates by z-average of S38 + S39
        if len(win_ks) > 0:
            w38 = s38_sc[nb:]
            w39 = s39_sc[nb:]
            comb = 0.5 * znorm(w38) + 0.5 * znorm(w39)
            ord_w = np.argsort(-np.nan_to_num(comb, nan=-1e9), kind="stable")
            picked = 0
            seen_c = set(b_cset)
            seen_k = set(b_set)
            for idx_w in ord_w:
                if picked >= 12:
                    break
                if not (np.isfinite(w38[idx_w]) or np.isfinite(w39[idx_w])):
                    continue
                k14 = win_ks[idx_w]
                if k14 in seen_k:
                    continue
                smi = win_smis[idx_w]
                cik = canon_ik14(smi, k14)
                if cik in seen_c:
                    continue
                seen_k.add(k14); seen_c.add(cik)
                picked += 1
                lbl = 1 if (k14 == m_info["metric_key"] or cik == m_info["metric_key"]) else 0
                mol_obj = Chem.MolFromSmiles(smi)
                fm = rdMolDescriptors.CalcMolFormula(mol_obj) if mol_obj is not None else ""
                novel_rows.append(dict(
                    molecule_id=mid,
                    true_class=m_info["true_class"],
                    polarity=m_info["polarity"],
                    weak=m_info["weak"],
                    ice_covered=m_info["ice_covered"],
                    lib_max=m_info["lib_max"],
                    base_rank=25 + picked,
                    cand_key=k14,
                    smiles=smi,
                    formula=fm,
                    exact_mass=win_ms[idx_w],
                    label=lbl,
                    is_novel=True,
                    pool_src=win_srcs[idx_w],
                ))
                ret_rows.append(dict(molecule_id=mid, smiles=smi, s38_score=float(w38[idx_w]), s39_score=float(w39[idx_w]), is_novel=True, pool_src=win_srcs[idx_w]))

    nov_df = pd.DataFrame(novel_rows)
    ret_df = pd.DataFrame(ret_rows)
    nov_df.to_parquet(nov_pq, index=False)
    ret_df.to_parquet(ret_pq, index=False)
    del bb, s38_members, s39_members, s38_mol_embs, s39_mol_embs
    torch.cuda.empty_cache()
    print(f"  Retrieved {len(nov_df):,} novel candidates ({int(nov_df['label'].sum())} TRUE hits rescued!) in {time.time()-t0:.1f}s", flush=True)
    return nov_df, ret_df


def score_novel_v12_v14(nov_df: pd.DataFrame, specs_by_mid: dict, device: torch.device) -> None:
    p12 = SC_DIR / "novel_v12_xl.parquet"
    p14 = SC_DIR / "novel_v14_d3.parquet"
    if p12.exists() and p14.exists():
        print("[2/5] Novel V12/V14 cached, skipping.", flush=True)
        return
    from scripts.eval_s35_v12_3rulers import parse_raw_specs, score_mol_list_v12
    from scripts.eval_s36_v14_full_gates import score_items_v14
    from src.s35_v12_model import S35V12FwdFragXL
    from src.s36_v14_model import S36V14Depth3FwdXL

    uniq_smis = sorted(nov_df["smiles"].astype(str).unique().tolist())
    items = []
    for mid, g in nov_df.groupby("molecule_id", sort=True):
        ps = parse_raw_specs(specs_by_mid.get(str(mid), []))
        items.append(dict(mid=str(mid), smis=g["smiles"].astype(str).tolist(), specs=ps))

    if not p12.exists():
        t0 = time.time()
        print(f"[2/5-V12] Parsing {len(uniq_smis):,} novel SMILES...", flush=True)
        rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for s, r in ex.map(_parse_s20_one, uniq_smis, chunksize=64):
                rec_cache[s] = r
        ck = torch.load(V12_PT, map_location="cpu", weights_only=False)
        net = S35V12FwdFragXL(ck.get("cfg", {})).to(device)
        net.load_state_dict(ck.get("ema_state_dict") or ck.get("state_dict"), strict=True); net.eval()
        res = score_mol_list_v12(net, items, rec_cache, device)
        rows = []
        for it in items:
            arrs = res[it["mid"]]
            for i, smi in enumerate(it["smis"]):
                rows.append(dict(molecule_id=it["mid"], smiles=smi, v12_c75=float(arrs["c75"][i]), v12_bl75=float(arrs["bl75"][i]), v12_ent=float(arrs["ent"][i])))
        pd.DataFrame(rows).to_parquet(p12, index=False)
        del net, ck, rec_cache; torch.cuda.empty_cache()
        print(f"  [V12-XL] Done {len(rows):,} novel pairs in {time.time()-t0:.1f}s", flush=True)

    if not p14.exists():
        t0 = time.time()
        print(f"[2/5-V14] Parsing {len(uniq_smis):,} novel SMILES (Depth3 28ch)...", flush=True)
        rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for s, r in ex.map(_parse_v14_one, uniq_smis, chunksize=64):
                rec_cache[s] = r
        ck = torch.load(V14_PT, map_location="cpu", weights_only=False)
        net = S36V14Depth3FwdXL(ck.get("cfg", {})).to(device)
        net.load_state_dict(ck.get("ema_state_dict") or ck.get("state_dict"), strict=True); net.eval()
        res = score_items_v14(net, items, rec_cache, device)
        rows = []
        for it in items:
            arrs = res[it["mid"]]
            for i, smi in enumerate(it["smis"]):
                rows.append(dict(molecule_id=it["mid"], smiles=smi, v14_c75=float(arrs["c75"][i]), v14_bl75=float(arrs["bl75"][i]), v14_ent=float(arrs["ent"][i])))
        pd.DataFrame(rows).to_parquet(p14, index=False)
        del net, ck, rec_cache; torch.cuda.empty_cache()
        print(f"  [V14-D3] Done {len(rows):,} novel pairs in {time.time()-t0:.1f}s", flush=True)


@torch.inference_mode()
def score_novel_jn4p_and_full37_v11(base_df: pd.DataFrame, nov_df: pd.DataFrame, specs_by_mid: dict, device: torch.device) -> None:
    p_v10 = SC_DIR / "novel_v10_cv.parquet"
    p_v9 = SC_DIR / "novel_v9_cv.parquet"
    p_cp = SC_DIR / "novel_v7cp_cv.parquet"
    p_v11 = SC_DIR / "full37_v11_cv.parquet"
    if all(p.exists() for p in (p_v10, p_v9, p_cp, p_v11)):
        print("[3/5] Novel JN-3P & Full-37 V11 cached, skipping.", flush=True)
        return

    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    import v7_crossphys_kit as v7c
    import v7_xinst_kit as v7k
    import v9_fwdfrag_kit as v9k
    import v10_fwdfrag_kit as v10k
    import v11_isomer_crossphys_kit as v11k

    t0 = time.time()
    nov_cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in nov_df.groupby("molecule_id", sort=True)}
    # Full-37 slates (needed for V11 cross-candidate isomer transformer!)
    full_cands = {}
    for mid, g in base_df.groupby("molecule_id", sort=True):
        m = str(mid)
        cs = g.sort_values("base_rank")["smiles"].astype(str).tolist() + nov_cands.get(m, [])
        full_cands[m] = list(dict.fromkeys(cs))

    need_parse = set()
    if not (p_v10.exists() and p_v9.exists() and p_cp.exists()):
        for cs in nov_cands.values(): need_parse.update(cs)
    if not p_v11.exists():
        for cs in full_cands.values(): need_parse.update(cs)
    uniq_smis = sorted(need_parse)
    print(f"[3/5-JN] Parsing {len(uniq_smis):,} unique SMILES...", flush=True)
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, fcache255, fcache191, elcache, ftcache = {}, {}, {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=10) as ex:
        for smi, (g, fi, fi255, fi191, el, ft) in ex.map(_parse_jn_one, uniq_smis, chunksize=64):
            gcache[smi] = g; fcache[smi] = fi; fcache255[smi] = fi255; fcache191[smi] = fi191
            elcache[smi] = el; ftcache[smi] = ft
    print(f"  [JN] Parse done in {time.time()-t0:.1f}s", flush=True)

    spec_rows = {}
    for mid, slist in specs_by_mid.items():
        spec_rows[mid] = [
            SimpleNamespace(
                precursor_mz=float(sp["prec"]),
                ms2_mzs=np.asarray(sp["mz"], dtype=np.float64),
                ms2_normalized_intensities=np.asarray(sp["it"], dtype=np.float64),
                adduct=str(sp["adduct"]),
                ionization_mode=("positive" if int(sp["mode"]) == 1 else "negative"),
                collision_energy_ev=([float(sp["ce"])] if np.isfinite(sp.get("ce", np.nan)) else []),
            )
            for sp in slist
        ]
    nov_mids = sorted(nov_cands.keys())

    if not p_v10.exists():
        t1 = time.time()
        ck = torch.load(V10_PT, map_location=device, weights_only=False)
        net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(device).float()
        net.load_state_dict(ck["state_dict"], strict=True); net.eval()
        rows_out = []
        for mid in nov_mids:
            cs = nov_cands[mid]; rows = spec_rows.get(mid, [])[:16]
            if not rows or not cs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 1: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, device)
            H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
            Ag10 = H10.shape[1]
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(fcache255.get(s), max_atoms=Ag10, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=device)
            fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=device)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(device)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 2: continue
                ad = r.adduct; aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(r.ionization_mode, ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                c10 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(cer), dtype=torch.float32, device=device),
                    torch.full((K,), float(cki), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.ones((K,), dtype=torch.float32, device=device),
                    torch.full((K,), float(prr), dtype=torch.float32, device=device),
                )
                p10 = net.predict_from_graph_tokens(
                    H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                    torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                ).float().cpu().numpy()
                fg_l = [v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10[ci, : fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                for i, s in enumerate(cs):
                    rows_out.append(dict(molecule_id=mid, smiles=s, v10_cv=(float(sc_tot[i] / nsp) if vg[i] else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_v10, index=False)
        del net, ck; torch.cuda.empty_cache()
        print(f"  [V10_CV] Done {len(rows_out):,} novel pairs in {time.time()-t1:.1f}s", flush=True)

    if not p_v9.exists():
        t1 = time.time()
        ck = torch.load(V9_PT, map_location=device, weights_only=False)
        net = v9k.V9TimsFwdFrag(ck["cfg"]).to(device).float()
        net.load_state_dict(ck["state_dict"], strict=True); net.eval()
        rows_out = []
        for mid in nov_mids:
            cs = nov_cands[mid]; rows = spec_rows.get(mid, [])[:16]
            if not rows or not cs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 1: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, device)
            H9, av9, gm9, adj9 = net.encode_graphs(gb, edge_drop=0.0)
            Ag9 = H9.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fcache255.get(s), max_atoms=Ag9, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag9), dtype=torch.float32, device=device)
            fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=device)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=device)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag9] = torch.from_numpy(mr_l[ci][:, :Ag9]).to(device)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(device)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 2: continue
                ad = r.adduct; aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(r.ionization_mode, ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                c9 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(cer), dtype=torch.float32, device=device),
                    torch.full((K,), float(cki), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.ones((K,), dtype=torch.float32, device=device),
                    torch.full((K,), float(prr), dtype=torch.float32, device=device),
                )
                p9 = net.predict_from_graph_tokens(
                    H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                    torch.from_numpy(ch_act).to(device).unsqueeze(0).expand(K, -1),
                ).float().cpu().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        c75, _, _ = v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9[ci, : fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                for i, s in enumerate(cs):
                    rows_out.append(dict(molecule_id=mid, smiles=s, v9_cv=(float(sc_tot[i] / nsp) if vg[i] else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_v9, index=False)
        del net, ck; torch.cuda.empty_cache()
        print(f"  [V9_CV] Done {len(rows_out):,} novel pairs in {time.time()-t1:.1f}s", flush=True)

    if not p_cp.exists():
        t1 = time.time()
        gck = torch.load(V7G_PT, map_location=device, weights_only=False)
        gnet = v7k.V7GraphXInst(gck["cfg"]).to(device).float(); gnet.load_state_dict(gck["state_dict"], strict=True); gnet.eval()
        cpck = torch.load(V7CP_PT, map_location=device, weights_only=False)
        cphead = v7c.V7CrossPhysHead(**cpck["cfg"]).to(device).float(); cphead.load_state_dict(cpck["state_dict"], strict=True); cphead.eval()
        P_CP = 48
        rows_out = []
        for mid in nov_mids:
            cs = nov_cands[mid]; rows = spec_rows.get(mid, [])[:12]
            if not rows or not cs: continue
            vrecs = []
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 3: continue
                add = r.adduct; pol_f = v6k.parse_pol(r.ionization_mode, add); pol_i = 1 if pol_f >= 0.0 else -1
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                meta4 = v6k.build_meta_v4(prec, cev, cek, pol_f); aid = v6k.adduct_to_index(add)
                m48, i48 = mz, it
                if len(m48) > P_CP:
                    top = np.argsort(-i48)[:P_CP]; top.sort()
                    m48, i48 = m48[top], i48[top]
                L48 = len(m48); pk48 = np.zeros((P_CP, 4), dtype=np.float32)
                pk48[:L48, 0] = (m48 / 1000.0).astype(np.float32)
                pk48[:L48, 1] = np.sqrt(np.clip(i48, 0.0, 1.0)).astype(np.float32)
                pk48[:L48, 2] = (np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                pk48[:L48, 3] = (np.maximum(0.0, prec - m48) / 1000.0).astype(np.float32)
                vrecs.append((pk48, L48, meta4, aid, m48, i48, prec, pol_i, add))
            if not vrecs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 1: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, device)
            ha, av, _, _, _ = v7c.extract_v7g_graph_tokens(gnet, gb)
            ha_f = ha.float(); Ag = ha_f.shape[1]
            ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(device, dtype=torch.float32)
            x4 = torch.from_numpy(np.stack([v[0] for v in vrecs])).to(device)
            l4 = torch.tensor([v[1] for v in vrecs], device=device, dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in vrecs])).to(device)
            a4 = torch.tensor([v[3] for v in vrecs], device=device, dtype=torch.long)
            hp_b, pv_b, _, _, _, fp_b, ql_b = v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            sccp = np.zeros(K, dtype=np.float64)
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(vrecs):
                fl1 = (fp_b[bi : bi + 1].float() - ft_c).abs().mean(dim=-1)
                pf_np = np.zeros((K, P_CP, Ag, 6), dtype=np.float32)
                pp_np = np.zeros((K, P_CP, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32)
                cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cs):
                    fi = fcache.get(s)
                    na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi["mass"])) if fi is not None else 0.0
                    nr = float(fi["n_rings"]) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L48 > 0 and na > 0:
                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                        pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
                ms_t = torch.from_numpy(ms_np).to(device); cm_t = torch.from_numpy(cm_np).to(device)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                hp_r = hp_b[bi : bi + 1].float().expand(K, P_CP, -1); pv_r = pv_b[bi : bi + 1].expand(K, P_CP)
                scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(device), torch.from_numpy(pp_np).to(device), cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            for i, s in enumerate(cs):
                rows_out.append(dict(molecule_id=mid, smiles=s, v7cp_cv=(float(sccp[i]) if vg[i] else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_cp, index=False)
        del gnet, gck, cphead, cpck; torch.cuda.empty_cache()
        print(f"  [V7CP_CV] Done {len(rows_out):,} novel pairs in {time.time()-t1:.1f}s", flush=True)

    if not p_v11.exists():
        t1 = time.time()
        v11ck = torch.load(V11_PT, map_location=device, weights_only=False)
        v11net = v11k.V11MultiSpecIsomerCrossPhys(v11ck["cfg"]).to(device).float()
        v11net.load_state_dict(v11ck["state_dict"], strict=True); v11net.eval()
        rows_out = []
        for mid in sorted(full_cands.keys()):
            cs = full_cands[mid]; rows = spec_rows.get(mid, [])[:16]
            if not rows or len(cs) < 2: continue
            aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
            for r in rows:
                prec = float(r.precursor_mz); mz = r.ms2_mzs; it = r.ms2_normalized_intensities
                if len(mz) < 2: continue
                ad = r.adduct
                aids.append(v6k.adduct_to_index(ad))
                pols.append(1 if v6k.parse_pol(r.ionization_mode, ad) >= 0.0 else -1)
                cev, cek = v6k.parse_ce(r.collision_energy_ev)
                ces.append(cev); ceks.append(cek); precs.append(prec); mzs.append(mz); its.append(it)
            if not aids: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            sel = v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
            sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
            pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            mpl = max(int(pk["pk_valid"].sum()), 1)
            sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(device) for k, v in pk.items()}
            gb = v6k.collate_graphs(gs, device)
            frags = [v11k.build_v11_frag_arrays(fcache191.get(s), max_atoms=96, max_frags=192) for s in cs]
            mf = max(max(f[4] for f in frags), 1)
            mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=device)
            fm = torch.zeros((K, mf), dtype=torch.float32, device=device)
            fc = torch.zeros((K, mf), dtype=torch.float32, device=device)
            fd = torch.zeros((K, mf), dtype=torch.uint8, device=device)
            fv = torch.zeros((K, mf), dtype=torch.bool, device=device)
            for ci, (a, b, c, d, fn) in enumerate(frags):
                if fn > 0:
                    mr[ci, :fn] = torch.from_numpy(a).to(device)
                    fm[ci, :fn] = torch.from_numpy(b).to(device)
                    fc[ci, :fn] = torch.from_numpy(c).to(device)
                    fd[ci, :fn] = torch.from_numpy(d).to(device)
                    fv[ci, :fn] = True
            lg11, _, _ = v11net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            sc11 = lg11[0].float().cpu().numpy()
            for i, s in enumerate(cs):
                v = float(sc11[i])
                rows_out.append(dict(molecule_id=mid, smiles=s, v11_cv_37=(v if (vg[i] and math.isfinite(v)) else np.nan)))
        pd.DataFrame(rows_out).to_parquet(p_v11, index=False)
        del v11net, v11ck; torch.cuda.empty_cache()
        print(f"  [V11_CV full-37] Done {len(rows_out):,} pairs in {time.time()-t1:.1f}s", flush=True)


def score_novel_ice_gl(nov_df: pd.DataFrame, specs_by_mid: dict) -> None:
    p_ice = SC_DIR / "novel_iceberg.parquet"
    p_gl = SC_DIR / "novel_glacier.parquet"
    if p_ice.exists() and p_gl.exists():
        print("[4/5] Novel ICEBERG/GLACIER cached, skipping.", flush=True)
        return
    import fuse as ice_fuse
    import gl_fuse

    items = []
    for mid, g in nov_df.groupby("molecule_id", sort=True):
        mid_s = str(mid)
        slist = []
        for sp in specs_by_mid.get(mid_s, []):
            if not (int(sp["mode"]) == 1 and str(sp["adduct"]) in ("[M+H]+", "[M+Na]+")):
                continue
            ce_v = sp.get("ce")
            ce_ok = ce_v is not None and np.isfinite(ce_v)
            slist.append(dict(
                mz=np.asarray(sp["mz"], dtype=np.float64).tolist(),
                it=np.asarray(sp["it"], dtype=np.float64).tolist(),
                prec=float(sp["prec"]), adduct=str(sp["adduct"]), mode="positive",
                instrument=str(sp.get("instrument", "")),
                ce_ev=([float(ce_v)] if ce_ok else None),
                ce_orig=(str(float(ce_v)) if ce_ok else None),
                ce_units="eV",
            ))
        if not slist: continue
        cands = list(dict.fromkeys(g["smiles"].astype(str).tolist()))
        items.append(dict(mid=mid_s, spectra=slist, cands=cands))

    print(f"[4/5-ICE/GL] Scoring {len(items)} covered mols ({sum(len(x['cands']) for x in items):,} novel pairs)...", flush=True)
    work = SC_DIR / "icegl_work"
    site = ROOT / "experiments/pretrained-wheels-bench/icegl_site"

    if not p_ice.exists():
        t1 = time.time()
        ice_out = ice_fuse.run_ice(
            str(ICE_PKG), items, workdir=str(work / "ice"), device="cuda",
            budget_s=2400.0, site=str(site), python=sys.executable, grace_s=180.0,
        )
        rows = [dict(molecule_id=str(m), smiles=str(s), ice=(float(v) if v is not None else np.nan))
                for m, d in (ice_out or {}).items() for s, v in (d or {}).items()]
        pd.DataFrame(rows).to_parquet(p_ice, index=False)
        print(f"  [ICEBERG] Done {len(rows):,} novel pairs in {time.time()-t1:.1f}s", flush=True)

    if not p_gl.exists():
        t2 = time.time()
        gl_out = gl_fuse.run_gl(
            str(GL_PKG), items, workdir=str(work / "gl"), device="cuda",
            budget_s=2400.0, site=str(site), wheels=str(ICE_PKG / "wheels"), python=sys.executable, grace_s=180.0,
        )
        rows = [dict(molecule_id=str(m), smiles=str(s), gl=(float(v) if v is not None else np.nan))
                for m, d in (gl_out or {}).items() for s, v in (d or {}).items()]
        pd.DataFrame(rows).to_parquet(p_gl, index=False)
        print(f"  [GLACIER] Done {len(rows):,} novel pairs in {time.time()-t2:.1f}s", flush=True)


def evaluate_expanded37(base_df: pd.DataFrame, nov_df: pd.DataFrame, ret_df: pd.DataFrame) -> dict:
    print("[5/5] Merging ALL 10 models on expanded 37-candidate slate & running Track 1 Proof...", flush=True)
    nov = nov_df.copy()
    for fn in ("novel_iceberg", "novel_glacier", "novel_v10_cv", "novel_v9_cv", "novel_v7cp_cv", "novel_v12_xl", "novel_v14_d3"):
        sc = pd.read_parquet(SC_DIR / f"{fn}.parquet").drop_duplicates(["molecule_id", "smiles"])
        nov = nov.merge(sc, on=["molecule_id", "smiles"], how="left")

    base = base_df.copy()
    base["is_novel"] = False
    base["pool_src"] = 0
    keep_cols = [
        "molecule_id", "true_class", "polarity", "weak", "ice_covered", "lib_max",
        "base_rank", "cand_key", "smiles", "formula", "exact_mass", "label",
        "is_novel", "pool_src", "ice", "gl", "v10_cv", "v9_cv", "v7cp_cv", "v11_cv",
        "v12_c75", "v12_bl75", "v12_ent", "v14_c75", "v14_bl75", "v14_ent",
    ]
    for c in keep_cols:
        if c not in nov.columns:
            nov[c] = np.nan
    df37 = pd.concat([base[keep_cols], nov[keep_cols]], ignore_index=True)

    # Attach full-37 V11 and S38/S39 scores
    v11_37 = pd.read_parquet(SC_DIR / "full37_v11_cv.parquet").drop_duplicates(["molecule_id", "smiles"])
    df37 = df37.merge(v11_37, on=["molecule_id", "smiles"], how="left")
    df37 = df37.merge(ret_df[["molecule_id", "smiles", "s38_score", "s39_score"]].drop_duplicates(["molecule_id", "smiles"]),
                      on=["molecule_id", "smiles"], how="left")

    mols = pd.read_parquet(RULER_DIR / "p0_molecules.parquet").drop_duplicates("ik14")
    df37 = df37.merge(mols[["ik14", "has_tims", "e180_only"]].rename(columns={"ik14": "molecule_id"}), on="molecule_id", how="left")
    df37.to_parquet(OUT_DIR / "p0_expanded37_all10.parquet", index=False)

    # Judge definitions
    JUDGES_8P = [
        ("ice", 1.20), ("gl", 0.80), ("v10_cv", 0.85), ("v9_cv", 0.45),
        ("v7cp_cv", 0.35), ("v11_cv_37", 0.35), ("v12_bl75", 0.85), ("v14_bl75", 0.85),
    ]
    JUDGES_10M = JUDGES_8P + [("s38_score", 0.45), ("s39_score", 0.55)]

    def fused_zrrf(g: pd.DataFrame, jlist: list[tuple[str, float]]):
        parts = []
        avail = 0
        indiv_z = {}
        for col, w in jlist:
            v = g[col].values.astype(np.float64)
            if np.isfinite(v).sum() >= 2 and np.nanstd(v) > 1e-8:
                s = zrrf(v)
                parts.append((w, s))
                indiv_z[col] = s
                avail += 1
        if not parts:
            return np.zeros(len(g), dtype=np.float64), indiv_z, 0
        ws = sum(w for w, _ in parts)
        return sum(w * s for w, s in parts) / ws, indiv_z, avail

    # Evaluate policies molecule-by-molecule
    recs = []
    for mid, g in df37.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank").reset_index(drop=True)
        lbl = g["label"].values.astype(int)
        is_nov = g["is_novel"].values.astype(bool)
        lm = float(g["lib_max"].iloc[0])
        cls = str(g["true_class"].iloc[0])
        pol = str(g["polarity"].iloc[0])
        tims = bool(g["has_tims"].iloc[0])
        e180 = bool(g["e180_only"].iloc[0])

        g25 = g[~is_nov]
        has25 = int((g25["label"].values == 1).any())
        has37 = int((lbl == 1).any())
        rescued = int((not has25) and has37)

        # Base Top-25 order
        rr_base25 = (1.0 / (int(np.flatnonzero(g25["label"].values == 1)[0]) + 1)) if has25 else 0.0
        r1_base25 = float(g25["label"].values[0] == 1) if len(g25) else 0.0

        # Score all 37 candidates with 8P and 10M (apple-to-apple!)
        s8, iz8, n8 = fused_zrrf(g, JUDGES_8P)
        s10, iz10, n10 = fused_zrrf(g, JUDGES_10M)
        s8_25, _, _ = fused_zrrf(g25, JUDGES_8P)

        # Prior: base_rank 1..25 gets -log(1+r-1); novel 26..37 gets -log(1+15) = -2.77 (or neutral tail prior)
        br = g["base_rank"].values.astype(np.float64)
        prior_25 = -np.log1p(np.arange(len(g25), dtype=np.float64))
        prior_37_keep1 = np.where(is_nov, -math.log1p(12.0), -np.log1p(br - 1.0))

        def eval_order(scores, max_k=25):
            o = np.argsort(-scores, kind="stable")[:max_k]
            hits = np.flatnonzero(lbl[o] == 1)
            rr = (1.0 / (int(hits[0]) + 1)) if len(hits) else 0.0
            r1 = float(lbl[o[0]] == 1) if len(o) else 0.0
            nov_r1 = bool(is_nov[o[0]]) if len(o) else False
            nov_r1_true = bool(nov_r1 and lbl[o[0]] == 1)
            return rr, r1, int(o[0]), nov_r1, nov_r1_true

        # Policy 1: Top-25 KEEP1 + 8P R2-25 (0.532-like baseline)
        sc_k1_25 = prior_25 + 0.55 * s8_25
        sc_k1_25[0] = 1e9
        o25 = np.argsort(-sc_k1_25, kind="stable")
        hits25 = np.flatnonzero(g25["label"].values[o25] == 1)
        rr_k1_25 = (1.0 / (int(hits25[0]) + 1)) if len(hits25) else 0.0

        # Policy 2: Track 1 KEEP1 on 37-cand (lib<0.80 -> 8P+10M R2-25, R1 locked!)
        if lm < 0.80:
            sc_k1_37 = prior_37_keep1 + 1.2 * s10
            sc_k1_37[0] = 1e9
            rr_k1_37, r1_k1_37, _, _, _ = eval_order(sc_k1_37)
        else:
            rr_k1_37, r1_k1_37 = rr_base25, r1_base25

        # Policy 3: Pure 8P apple-to-apple on 37-cand (measures pure physics ceiling!)
        rr_pure8_37, r1_pure8_37, top_p8, nov_r1_p8, nov_r1_true_p8 = eval_order(s8)
        rr_pure10_37, r1_pure10_37, top_p10, nov_r1_p10, nov_r1_true_p10 = eval_order(s10)

        # Policy 4: Consensus-Gated R1 Rescue (lib<0.80, candidate beats R1 on >= frac of available 8P judges AND fused margin >= tau)
        # Compute candidate with max s10 among indices 1..len-1
        cand_best = int(1 + np.argmax(s10[1:])) if len(g) > 1 else 0
        n_agree_8p = 0
        n_avail_8p = len(iz8)
        for col, zs in iz8.items():
            if zs[cand_best] > zs[0]:
                n_agree_8p += 1
        agree_frac = n_agree_8p / max(n_avail_8p, 1)
        margin_8p = float(s8[cand_best] - s8[0]) if len(g) > 1 else -99.0
        margin_10m = float(s10[cand_best] - s10[0]) if len(g) > 1 else -99.0

        recs.append(dict(
            mid=mid, cls=cls, pol=pol, tims=tims, e180=e180, lm=lm,
            has25=has25, has37=has37, rescued=rescued,
            rr_base25=rr_base25, r1_base25=r1_base25,
            rr_k1_25=rr_k1_25, rr_k1_37=rr_k1_37,
            rr_pure8_37=rr_pure8_37, r1_pure8_37=r1_pure8_37,
            rr_pure10_37=rr_pure10_37, r1_pure10_37=r1_pure10_37,
            nov_r1_p8=nov_r1_p8, nov_r1_true_p8=nov_r1_true_p8,
            nov_r1_p10=nov_r1_p10, nov_r1_true_p10=nov_r1_true_p10,
            cand_best=cand_best, cand_best_is_nov=bool(is_nov[cand_best]),
            cand_best_true=int(lbl[cand_best]), r0_true=int(lbl[0]),
            n_agree_8p=n_agree_8p, n_avail_8p=n_avail_8p, agree_frac=agree_frac,
            margin_8p=margin_8p, margin_10m=margin_10m,
            # Also store rr if cand_best is promoted to R1 (with R2-25 = sc_k1_37)
            rr_if_swap=(1.0 if lbl[cand_best] == 1 else (0.5 if lbl[0] == 1 else rr_k1_37 * 0.85)),
        ))

    rdf = pd.DataFrame(recs)

    def summarize_slice(name, sub):
        n = len(sub)
        out = dict(
            n=int(n),
            recall25=round(float(sub["has25"].mean()), 4),
            recall37=round(float(sub["has37"].mean()), 4),
            rescued_n=int(sub["rescued"].sum()),
            mrr_base25=round(float(sub["rr_base25"].mean()), 4),
            mrr_k1_25=round(float(sub["rr_k1_25"].mean()), 4),
            mrr_k1_37=round(float(sub["rr_k1_37"].mean()), 4),
            mrr_pure8_37=round(float(sub["rr_pure8_37"].mean()), 4),
            mrr_pure10_37=round(float(sub["rr_pure10_37"].mean()), 4),
            nov_r1_p10=int(sub["nov_r1_p10"].sum()),
            nov_r1_true_p10=int(sub["nov_r1_true_p10"].sum()),
        )
        print(
            f"  {name:22s} n={n:4d} | R@25={out['recall25']*100:5.1f}% -> R@37={out['recall37']*100:5.1f}% (+{out['rescued_n']:3d}) | "
            f"K1_25={out['mrr_k1_25']:.4f} -> K1_37={out['mrr_k1_37']:.4f} | Pure10_37={out['mrr_pure10_37']:.4f} | "
            f"NovR1={out['nov_r1_true_p10']}/{out['nov_r1_p10']}",
            flush=True,
        )
        return out

    print("\n=== TRACK 1 (25 -> 37 APPLE-TO-APPLE 10-MODEL) PROOF RESULTS ===", flush=True)
    summary = {}
    for sname, mask in [
        ("ALL P0", np.ones(len(rdf), dtype=bool)),
        ("non-E180", ~rdf["e180"].values),
        ("class1", (rdf["cls"] == "class1").values),
        ("class2", (rdf["cls"] == "class2").values),
        ("class3 (absent v2)", (rdf["cls"] == "class3").values),
        ("has_tims", rdf["tims"].values),
        ("e180_only", rdf["e180"].values),
        ("neg_only", (rdf["pol"] == "neg_only").values),
        ("unlocked (lib<0.80)", (rdf["lm"] < 0.80).values),
        ("tims & unlocked", rdf["tims"].values & (rdf["lm"] < 0.80).values),
    ]:
        summary[sname] = summarize_slice(sname, rdf[mask])

    # Sweep consensus-gated R1 promotion thresholds (zero LightGBM! Pure multi-paradigm consensus!)
    print("\n=== CONSENSUS-GATED R1 PROMOTION SWEEP (lib_max < 0.80, ZERO LightGBM) ===", flush=True)
    sweep = []
    for min_frac, min_mg in [(0.75, 0.50), (0.75, 0.80), (0.85, 0.50), (0.85, 0.80), (0.99, 0.40), (0.99, 0.70)]:
        fire = (rdf["lm"] < 0.80) & (rdf["agree_frac"] >= min_frac) & (rdf["margin_8p"] >= min_mg) & (rdf["margin_10m"] >= min_mg)
        n_fire = int(fire.sum())
        n_nov_fire = int((fire & rdf["cand_best_is_nov"]).sum())
        tp = int((fire & (rdf["cand_best_true"] == 1) & (rdf["r0_true"] == 0)).sum())
        fp = int((fire & (rdf["cand_best_true"] == 0) & (rdf["r0_true"] == 1)).sum())
        nov_tp = int((fire & rdf["cand_best_is_nov"] & (rdf["cand_best_true"] == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rr_after = np.where(fire, rdf["rr_if_swap"], rdf["rr_k1_37"])
        d_all = float(rr_after.mean() - rdf["rr_k1_25"].mean())
        d_tims = float(rr_after[rdf["tims"]].mean() - rdf.loc[rdf["tims"], "rr_k1_25"].mean())
        d_neg = float(rr_after[rdf["pol"] == "neg_only"].mean() - rdf.loc[rdf["pol"] == "neg_only", "rr_k1_25"].mean())
        d_c3 = float(rr_after[rdf["cls"] == "class3"].mean() - rdf.loc[rdf["cls"] == "class3", "rr_k1_25"].mean())
        rec = dict(
            min_frac=min_frac, min_mg=min_mg, fired=n_fire, pct=round(100 * n_fire / len(rdf), 1),
            nov_fired=n_nov_fire, nov_tp=nov_tp, tp=tp, fp=fp, r1_prec=round(prec, 3),
            delta_all=round(d_all, 4), delta_tims=round(d_tims, 4), delta_neg=round(d_neg, 4), delta_c3=round(d_c3, 4),
        )
        sweep.append(rec)
        print(
            f"  agree>={min_frac:.2f} mg>={min_mg:.2f} | fired={n_fire:3d} ({rec['pct']:4.1f}%, nov={n_nov_fire:2d}/tp={nov_tp:2d}) | "
            f"R1 TP/FP={tp:3d}/{fp:2d} (prec={prec*100:5.1f}%) | ΔALL={d_all:+.4f} Δtims={d_tims:+.4f} Δneg={d_neg:+.4f} Δc3={d_c3:+.4f}",
            flush=True,
        )

    rep = {"summary": summary, "consensus_r1_sweep": sweep}
    (OUT_DIR / "track1_p0_25to37_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    with open(RULER_DIR / "p0_query_spectra.pkl", "rb") as f:
        specs_by_mid = pickle.load(f)

    nov_df, ret_df = build_novel12_and_retrieval_scores(device)
    score_novel_v12_v14(nov_df, specs_by_mid, device)
    score_novel_jn4p_and_full37_v11(base_df, nov_df, specs_by_mid, device)
    score_novel_ice_gl(nov_df, specs_by_mid)
    evaluate_expanded37(base_df, nov_df, ret_df)
    print(f"\n[Track-1 Proof] ALL COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
