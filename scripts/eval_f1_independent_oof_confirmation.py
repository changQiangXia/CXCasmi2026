#!/usr/bin/env python3
"""Independent Fold-1 OOF Confirmation Benchmark (ZERO Fold-0 overlap!).

Tests strictly unseen Fold-1 BioNP molecules (fold_identity == 1) against the full
911k BioNP+PubChemLite ±15 ppm pool using Fold-1 S38 + Fold-1 S39 + MetFrag-lite:
  1. Whole-DB Conditional Recall (ALL, NP, NEG_ONLY, timsTOF) & S39-vs-S38 Orthogonality
  2. Lethal G6 R1-Safety Stress Test (1,200 true R1 hits -> exact false R1-break rate!)
  3. G6 Miss-Rescue Precision & Recall (hard same-mass decoy orig[:5] -> TP vs FP)
  4. MetFrag-lite incremental lift on R2..25 rescoring
"""
from __future__ import annotations

import json
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/kaggle-c1-complete-20261203/analog_src"))

import frag_rescore
from src.s38_specbienc_features import TEST_ADDUCTS, array_value, encode_metadata, encode_peaks
from src.s38_specbienc_model import SpectrumCandidateModel
from src.s39_dreams_backbone import (
    DreaMS,
    S39DreaMSAdapterModel,
    deserialize_ssl_args,
    encode_dreams_spectrum,
    extract_dreams_h_prec_h_frag,
)
from scripts.eval_s38_s39_dual_retriever_gate import _fp_multi_worker, boot_ci


def to_frag_specs(specs: list[dict]) -> list[dict]:
    out = []
    for sp in specs:
        ad = str(sp.get("adduct", ""))
        mode_s = str(sp.get("mode", "")).lower()
        mode = -1 if ("neg" in mode_s or ad.endswith("-")) else 1
        mz = np.asarray(sp["mz"], dtype=np.float64)
        it = np.asarray(sp["it"], dtype=np.float64)
        if len(mz) == 0 or float(it.max()) <= 0:
            continue
        out.append({"mz": mz, "it": it / float(it.max()), "adduct": ad, "prec": float(sp["prec"]), "mode": mode})
    return out


def main():
    t0 = time.time()
    device = torch.device("cuda")
    rng = np.random.default_rng(20261211)

    print("[1/5] Loading 911k BioNP+PCL pool & selecting 1,200 strict unseen Fold-1 BioNP molecules...", flush=True)
    mol_df = pd.read_parquet("data/s38_specbienc_cache/molecules.parquet")
    tmeta = pd.read_parquet("input/train.parquet", columns=["inchikey14", "ingest_lib"])
    np_tbl = pd.read_parquet(
        "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-knowledge-table/natural_products.parquet",
        columns=["ik14"],
    )
    nat_ik14 = set(np_tbl["ik14"].astype(str).str[:14].dropna())
    tier_a = set(tmeta.loc[tmeta["ingest_lib"] == "enveda-180", "inchikey14"].dropna()) - nat_ik14

    co2 = pd.read_parquet("data/whole_db_pools/coconut2_structures.parquet", columns=["inchikey14", "smiles", "exact_mass"])
    ch = pd.read_parquet("data/whole_db_pools/chebi_lmsd_structures.parquet", columns=["inchikey14", "smiles", "monoisotopic_mass"])
    pcl_meta = pickle.load(open("data/whole_db_pools/pubchemlite_meta.pkl", "rb"))
    pcl_mass = np.load("data/whole_db_pools/pubchemlite_mass.npy")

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
    all_src = np.array([pool[k][2] for k in all_keys], dtype=np.int8)
    ord_m = np.argsort(all_masses, kind="stable")
    all_keys, all_masses, all_src = all_keys[ord_m], all_masses[ord_m], all_src[ord_m]

    # Select Fold-1 molecules present in BioNP+PCL pool (400 NP + 800 general, including NEG & timsTOF)
    f1_df = mol_df[mol_df["fold_identity"].values == 1].copy()
    f1_df["k14"] = f1_df["key"].astype(str).str[:14]
    f1_df = f1_df[f1_df["k14"].isin(pool) & (~f1_df["k14"].isin(tier_a))].copy()
    f1_np = f1_df[f1_df["is_np"].values]
    f1_oth = f1_df[~f1_df["is_np"].values]
    pick_np = f1_np.sample(n=min(500, len(f1_np)), random_state=42)
    pick_oth = f1_oth.sample(n=min(700, len(f1_oth)), random_state=42)
    sel_df = pd.concat([pick_np, pick_oth], ignore_index=True)
    sel_keys = set(sel_df["k14"].tolist())
    sel_is_np = dict(zip(sel_df["k14"], sel_df["is_np"].astype(bool)))
    sel_mass = dict(zip(sel_df["k14"], sel_df["mass"].astype(float)))
    print(f"  Selected {len(sel_keys)} unseen Fold-1 molecules (NP={len(pick_np)}, non-NP={len(pick_oth)})", flush=True)

    # Stream raw FP32 test-adduct spectra for these 1,200 Fold-1 molecules from input/train.parquet
    print("[2/5] Streaming exact raw FP32 MS/MS spectra for Fold-1 queries from input/train.parquet...", flush=True)
    qspec = {k: [] for k in sel_keys}
    pf = pq.ParquetFile("input/train.parquet")
    cols = ["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "adduct", "ionization_mode", "collision_energy_ev", "instrument_type"]
    for batch in pf.iter_batches(batch_size=65536, columns=cols):
        pdf = batch.to_pandas()
        sub = pdf[pdf["inchikey14"].isin(sel_keys) & pdf["adduct"].isin(TEST_ADDUCTS)]
        if len(sub) == 0:
            continue
        for k14, pmz, mzs, its, add, mode, ce, inst in zip(
            sub["inchikey14"], sub["precursor_mz"], sub["ms2_mzs"], sub["ms2_normalized_intensities"],
            sub["adduct"], sub["ionization_mode"], sub["collision_energy_ev"], sub["instrument_type"]
        ):
            if len(qspec[k14]) >= 4:
                continue
            try:
                p_f = float(pmz)
                mz_v = array_value(mzs); it_v = array_value(its)
                keep = np.isfinite(mz_v) & np.isfinite(it_v) & (mz_v > 0) & (it_v > 0)
                mz_v, it_v = mz_v[keep], it_v[keep]
                if len(mz_v) < 3 or not math.isfinite(p_f) or p_f <= 0:
                    continue
                qspec[k14].append(dict(mz=mz_v, it=it_v, prec=p_f, adduct=str(add), mode=str(mode), ce=ce, inst=str(inst)))
            except Exception:
                continue

    valid_keys = sorted([k for k in sel_keys if len(qspec[k]) > 0])
    pol_of = {}
    for k in valid_keys:
        ads = [sp["adduct"] for sp in qspec[k]]
        has_p = any(a.endswith("+") for a in ads)
        has_n = any(a.endswith("-") for a in ads)
        pol_of[k] = "dual" if (has_p and has_n) else ("neg_only" if has_n else "pos_only")
    print(f"  Loaded raw spectra for {len(valid_keys)} Fold-1 queries (neg_only={sum(v=='neg_only' for v in pol_of.values())}, dual={sum(v=='dual' for v in pol_of.values())})", flush=True)

    # Collect ±15 ppm BioNP+PCL candidate windows
    win15 = {}
    need_smis = {}
    for k in valid_keys:
        nm = sel_mass[k]
        lo = np.searchsorted(all_masses, nm * (1.0 - 15.0 * 1e-6), "left")
        hi = np.searchsorted(all_masses, nm * (1.0 + 15.0 * 1e-6), "right")
        ix = np.arange(lo, hi, dtype=np.int64)
        win15[k] = ix
        for pi in ix:
            ck = str(all_keys[pi])
            if ck not in need_smis:
                need_smis[ck] = pool[ck][1]

    print(f"[3/5] Computing Morgan-2048 & MultiFP-3238 for {len(need_smis):,} Fold-1 window candidates...", flush=True)
    t_fp = time.time()
    todo_k = list(need_smis.keys())
    todo_s = [need_smis[k] for k in todo_k]
    chunks = [todo_s[i : i + 256] for i in range(0, len(todo_s), 256)]
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = [x for sub in ex.map(_fp_multi_worker, chunks) for x in sub]
    ik_fp2, ik_mfp = {}, {}
    for k, (_, fp2, mfp) in zip(todo_k, res):
        if fp2 is not None and mfp is not None:
            ik_fp2[k] = fp2
            ik_mfp[k] = mfp
    uniq_ik = sorted(ik_fp2.keys())
    ik_to_di = {k: i for i, k in enumerate(uniq_ik)}
    fp2_t = torch.from_numpy(np.stack([ik_fp2[k] for k in uniq_ik], axis=0)).to(device=device, dtype=torch.float32)
    mfp_t = torch.from_numpy(np.stack([ik_mfp[k] for k in uniq_ik], axis=0)).to(device=device, dtype=torch.float32)
    print(f"  Fingerprinted {len(uniq_ik):,} candidates in {time.time()-t_fp:.1f}s", flush=True)

    print("[4/5] Loading Fold-1 S38 + DreaMS FP16 + Fold-1 S39 (LAST ep50) and scoring...", flush=True)
    ck38 = torch.load("experiments/s38_specbienc/w384l6_f1_np4/best_validation_model.pt", map_location=device, weights_only=True)
    m38_net = SpectrumCandidateModel(ck38["cfg"]).to(device)
    m38_net.load_state_dict(ck38["state_dict"]); m38_net.eval()

    dck = torch.load("data/dreams_ssl/dreams_backbone_fp16.pt", map_location="cpu", weights_only=True)
    dreams_bb = DreaMS(deserialize_ssl_args(dck["ssl_args"]), include_ssl_heads=False)
    dreams_bb.load_state_dict({k: v.float() for k, v in dck["state_dict"].items()}, strict=True)
    dreams_bb = dreams_bb.to(device).eval()

    ck39 = torch.load("experiments/s39_dreams/s39_f1_v2_h1024_s42/last_model.pt", map_location=device, weights_only=True)
    m39_net = S39DreaMSAdapterModel(ck39["cfg"]).to(device)
    m39_net.load_state_dict(ck39["state_dict"]); m39_net.eval()

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        emb38 = torch.cat([m38_net.encode_molecules(fp2_t[s:s+8192]).float() for s in range(0, len(fp2_t), 8192)], dim=0)
        emb39 = torch.cat([m39_net.encode_molecules(mfp_t[s:s+8192]).float() for s in range(0, len(mfp_t), 8192)], dim=0)

    s38_all, s39_all, dual_all, src_all = {}, {}, {}, {}
    rhos, jacc25 = [], []
    with torch.inference_mode():
        for k in valid_keys:
            specs = qspec[k]
            pks38, lens38, mts, aids, specs_dr = [], [], [], [], []
            for sp in specs:
                try:
                    pmz = float(sp["prec"]); pk, ln = encode_peaks(sp["mz"], sp["it"], pmz, 96)
                    if ln < 3: continue
                    mt, ai = encode_metadata(pmz, sp["adduct"], sp["mode"], sp["ce"])
                    pks38.append(pk); lens38.append(ln); mts.append(mt); aids.append(ai)
                    specs_dr.append(encode_dreams_spectrum(sp["mz"], sp["it"], pmz, 128))
                except Exception:
                    continue
            ix = win15[k]
            ks = [str(all_keys[i]) for i in ix if str(all_keys[i]) in ik_to_di]
            src_map = {str(all_keys[i]): int(all_src[i]) for i in ix}
            src_all[k] = src_map
            if not pks38 or k not in ks:
                continue
            xt = torch.tensor(np.stack(pks38), device=device)
            lt = torch.tensor(lens38, device=device)
            mtt = torch.tensor(np.stack(mts), device=device)
            ait = torch.tensor(aids, device=device)
            xdr = torch.tensor(np.stack(specs_dr), device=device)
            di = torch.tensor([ik_to_di[c] for c in ks], device=device, dtype=torch.long)
            fpc2 = fp2_t[di]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hp, hf = extract_dreams_h_prec_h_frag(dreams_bb, xdr)
                z38, p38 = m38_net.encode_spectra(xt, lt, mtt, ait)
                z39, _ = m39_net.encode_spectra_from_dreams(hp, hf, mtt, ait)
            sc38 = ((emb38[di] @ z38.float().mean(0)) / ck38["cfg"]["temperature"] + ck38["cfg"]["fp_score_weight"] * (fpc2 @ p38.float().mean(0)) / ck38["cfg"]["fp_bits"]).cpu().numpy()
            sc39 = ((emb39[di] @ z39.float().mean(0)) / ck39["cfg"]["temperature"]).cpu().numpy()
            sd38, sd39 = float(np.std(sc38)), float(np.std(sc39))
            z_38 = (sc38 - float(np.mean(sc38))) / sd38 if sd38 > 1e-8 else np.zeros_like(sc38)
            z_39 = (sc39 - float(np.mean(sc39))) / sd39 if sd39 > 1e-8 else np.zeros_like(sc39)
            s38_all[k] = {c: float(v) for c, v in zip(ks, z_38)}
            s39_all[k] = {c: float(v) for c, v in zip(ks, z_39)}
            dual_all[k] = {c: 0.5 * s38_all[k][c] + 0.5 * s39_all[k][c] for c in ks}
            if len(ks) >= 25:
                top_ix = np.argsort(-(0.5 * z_38 + 0.5 * z_39))[:500]
                rho = spearmanr(z_38[top_ix], z_39[top_ix]).statistic
                if np.isfinite(rho): rhos.append(float(rho))
                t38 = set(np.array(ks)[np.argsort(-z_38)[:25]])
                t39 = set(np.array(ks)[np.argsort(-z_39)[:25]])
                jacc25.append(len(t38 & t39) / max(len(t38 | t39), 1))

    scored_keys = sorted(s38_all.keys())
    print(f"[5/5] Independent Fold-1 OOF Confirmation Report (n={len(scored_keys)} unseen BioNP+PCL molecules):", flush=True)
    print(f"  Orthogonality (S39_f1 vs S38_f1): median_Spearman={np.median(rhos):.4f} | median_Top25_Jaccard={np.median(jacc25):.4f}", flush=True)

    # 1. Whole-DB Conditional Recall
    for mname, smap in [("S38_f1", s38_all), ("S39_f1", s39_all), ("DUAL_f1", dual_all)]:
        for lbl, sub in [
            ("ALL", scored_keys),
            ("NP ", [k for k in scored_keys if sel_is_np[k]]),
            ("NEG", [k for k in scored_keys if pol_of[k] == "neg_only"]),
        ]:
            r1 = r5 = r25 = 0
            for k in sub:
                ks = sorted(smap[k].keys(), key=lambda c: -smap[k][c])
                pos = ks.index(k) + 1
                if pos <= 1: r1 += 1
                if pos <= 5: r5 += 1
                if pos <= 25: r25 += 1
            n = max(len(sub), 1)
            print(f"  [{mname:7s} | {lbl} n={len(sub):4d}] cond R@1={r1/n*100:5.1f}%  R@5={r5/n*100:5.1f}%  R@25={r25/n*100:5.1f}%", flush=True)

    # 2. LETHAL G6 R1-SAFETY STRESS TEST: orig[0] == TRUE MOLECULE (100% R1 hits!)
    print("\n  --- LETHAL G6 R1-SAFETY STRESS TEST (orig[0] = TRUE MOLECULE on ALL Fold-1 queries!) ---", flush=True)
    frag_cache = {}
    for mg in [1.2, 1.0, 0.8]:
        raw_breaks = 0
        veto_breaks = 0
        for k in scored_keys:
            m38, m39, mdu = s38_all[k], s39_all[k], dual_all[k]
            nov = [(v, c) for c, v in mdu.items() if c != k]
            if not nov: continue
            nov.sort(key=lambda x: -x[0])
            top_c = nov[0][1]
            d38 = m38[top_c] - m38[k]
            d39 = m39[top_c] - m39[k]
            if d38 > mg and d39 > mg:
                raw_breaks += 1
                fsp = to_frag_specs(qspec[k])
                mf = frag_rescore.score_molecule(fsp, [pool[k][1], pool[top_c][1]], cache=frag_cache) if fsp else [None, None]
                if not (mf[0] is not None and mf[1] is not None and float(mf[1]) < float(mf[0]) - 0.05):
                    veto_breaks += 1
        print(f"    mg={mg:.1f} | raw R1_breaks = {raw_breaks:2d}/{len(scored_keys)} ({raw_breaks/len(scored_keys)*100:.2f}%) | +MetFrag veto = {veto_breaks:2d}/{len(scored_keys)} ({veto_breaks/len(scored_keys)*100:.2f}%)", flush=True)

    # 3. G6 MISS-RESCUE PRECISION & RECALL (orig[:5] = 5 closest-mass non-truth decoys!)
    print("\n  --- FOLD-1 MISS-RESCUE PRECISION TEST (orig[:5] = 5 closest-mass decoys, truth missing!) ---", flush=True)
    for mg in [1.2, 1.0, 0.8]:
        tp = fp = fired = 0
        for k in scored_keys:
            m38, m39, mdu = s38_all[k], s39_all[k], dual_all[k]
            others = [c for c in mdu.keys() if c != k]
            if len(others) < 5: continue
            # Pick 5 closest-mass non-truth competitors as simulated wrong V66AG orig[:5]
            others_m = sorted(others, key=lambda c: abs(pool[c][0] - sel_mass[k]))[:5]
            orig5 = others_m
            orig5_set = set(orig5)
            nov = [(v, c) for c, v in mdu.items() if c not in orig5_set]
            if not nov: continue
            nov.sort(key=lambda x: -x[0])
            top_c = nov[0][1]
            d38_r1 = m38[top_c] - m38[orig5[0]]
            d39_r1 = m39[top_c] - m39[orig5[0]]
            max38_5 = max(m38[x] for x in orig5)
            max39_5 = max(m39[x] for x in orig5)
            if d38_r1 > mg and d39_r1 > mg and (m38[top_c] - max38_5 > 0.2) and (m39[top_c] - max39_5 > 0.2):
                fsp = to_frag_specs(qspec[k])
                mf = frag_rescore.score_molecule(fsp, [pool[orig5[0]][1], pool[top_c][1]], cache=frag_cache) if fsp else [None, None]
                if mf[0] is not None and mf[1] is not None and float(mf[1]) < float(mf[0]) - 0.05:
                    continue
                fired += 1
                if top_c == k: tp += 1
                else: fp += 1
        prec = tp / max(fired, 1) * 100.0
        print(f"    mg={mg:.1f} guard=orig[:5]+0.2 + MFveto | fired={fired:3d}/{len(scored_keys)} | TP_EXACT_R1={tp:3d} ({prec:5.1f}% of fired) | wrong_R1={fp:3d}", flush=True)

    # 4. METFRAG-LITE INCREMENTAL LIFT ON TOP-25 WHOLE-DB RERANKING (Fold-1 unseen!)
    print("\n  --- FOLD-1 METFRAG-LITE INCREMENTAL LIFT ON TOP-25 CANDIDATES (n=400 NP subset) ---", flush=True)
    np_sub = [k for k in scored_keys if sel_is_np[k]][:400]
    for mf_w in [0.0, 0.2, 0.3, 0.5]:
        mrrs = []
        for k in np_sub:
            mdu = dual_all[k]
            top25 = sorted(mdu.keys(), key=lambda c: -mdu[c])[:25]
            if mf_w > 0.0:
                fsp = to_frag_specs(qspec[k])
                raw_mf = frag_rescore.score_molecule(fsp, [pool[c][1] for c in top25], cache=frag_cache) if fsp else [None]*len(top25)
                vals = [float(v) for v in raw_mf if v is not None]
                mu, sd = (float(np.mean(vals)), float(np.std(vals))) if len(vals) > 1 else (0.0, 1.0)
                sc = [mdu[c] + mf_w * (((float(v)-mu)/sd) if (v is not None and sd > 1e-6) else 0.0) for c, v in zip(top25, raw_mf)]
                order = [c for _, c in sorted(zip(sc, top25), key=lambda x: -x[0])]
            else:
                order = top25
            mrrs.append(1.0 / (order.index(k) + 1) if k in order else 0.0)
        print(f"    MFw={mf_w:.1f} | Fold-1 NP Top-25 MRR@25 = {float(np.mean(mrrs)):.5f}", flush=True)

    print(f"\n[DONE] Independent Fold-1 OOF confirmation completed in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
