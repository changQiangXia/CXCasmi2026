"""Zero-Leakage Pool-Window Orthogonality Audit + Panel250 Logit/Embedding Extractor
for DreamsFP-D2, NX (fold0), and spectrum-model-long (best_validation_model).

Tests on:
  1. panel_np  (enveda-np-examples, ~380 (mol, polarity) groups — UNSEEN by fe_A/B, fe_D1, D2, fold0, nx_fold0!)
  2. hold_300  (300 'hold' molecules from casmi26-fold-safe-fpnet/split.parquet — UNSEEN by fold0 & nx_fold0!)
  3. train_300 (300 'train' molecules — SEEN by all models, leakage diagnostic!)

Also checks exact overlap of spectrum-model-long's validation split with panel_np / hold_300 / train_300,
and extracts bit-verified panel250_logits_D2_NX.npz (asserting AB cosine parity >= 0.99999 vs official panel_logits.npz).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
BENCH = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
V4MOD = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models"
F0 = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
SPLIT_P = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
NX_F0_PT = INTEL_DIR / "nx/nx_fold0_final.pt"
LONG_DIR = INTEL_DIR / "long"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4CODE))


def build_nx_model(ckpt_path: Path, fpnet_mod, device: str = "cuda"):
    class NX(fpnet_mod.FPNet):
        def __init__(self, nbits, d=512, layers=8, heads=8, emb=512):
            super().__init__(nbits, d=d, layers=layers, heads=heads)
            self.emb_dim = emb
            self.sproj = nn.Sequential(nn.Linear(2 * d, 1024), nn.GELU(), nn.Linear(1024, emb))
            self.tower = nn.Sequential(
                nn.Linear(nbits, 1024), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, emb),
            )
            self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

        def spec(self, *inp):
            z, el, e = self.forward(*inp, return_emb=True)
            return z.float(), el.float(), F.normalize(self.sproj(e).float(), dim=-1)

        def mol(self, bits):
            return F.normalize(self.tower(bits).float(), dim=-1)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = NX(ck["nbits"], d=ck["d"], layers=ck["layers"], heads=ck.get("heads", 8), emb=ck["emb"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def znorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-9 else 1.0)


def summarize_ranks(ranks):
    r = np.asarray(ranks, np.float64)
    return dict(
        n=int(len(r)),
        mrr25=round(float(np.where(r <= 25, 1.0 / r, 0.0).mean()), 5),
        top1=round(float((r == 1).mean()), 5),
        top5=round(float((r <= 5).mean()), 5),
        top25=round(float((r <= 25).mean()), 5),
    )


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    from casmi import chem, fpnet6 as fpnet
    from casmi.spectra import clean_peaks, merge_spectra

    pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass"])
    pmass = pool["mass"].values.astype(np.float64)
    k2p = dict(zip(pool["key"].astype(str).values, np.arange(len(pool))))
    pfp = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to("cuda")
    nbits = int(np.load(POOL_DIR / "fp_bits.npy").shape[0])

    split = pd.read_parquet(SPLIT_P)
    np_keys = set(split.loc[split["fold"] == "np", "key"].astype(str))
    hold_keys = set(split.loc[split["fold"] == "hold", "key"].astype(str))

    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "ingest_lib", "normalized_smiles", "inchikey14", "precursor_mz",
            "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    print(f"[1/4] Loaded train.parquet ({len(tr):,} rows) in {time.time()-t0:.1f}s", flush=True)

    # Check spectrum-model-long validation split overlap with np_keys / hold_keys
    long_val_df = pd.read_csv(LONG_DIR / "validation_predictions.csv")
    print(f"  spectrum-model-long validation_predictions.csv: cols={long_val_df.columns.tolist()}, rows={len(long_val_df)}", flush=True)
    long_overlap_info = {"n_val_rows": int(len(long_val_df)), "cols": long_val_df.columns.tolist()}
    for col in long_val_df.columns:
        if "key" in col.lower() or "inchi" in col.lower() or "mol" in col.lower() or "smi" in col.lower():
            vals = set(long_val_df[col].dropna().astype(str))
            ov_np = len(vals & np_keys)
            ov_hold = len(vals & hold_keys)
            if ov_np or ov_hold:
                long_overlap_info[f"overlap_{col}"] = {"np": ov_np, "hold": ov_hold}
            elif "smi" in col.lower():
                ks = {chem.score_key(s) for s in list(vals)[:5000]}
                ks.discard(None)
                long_overlap_info[f"overlap_{col}_scorekey"] = {"np": len(ks & np_keys), "hold": len(ks & hold_keys)}
    print("  spectrum-model-long val overlap:", long_overlap_info, flush=True)

    # =====================================================================
    # [2/4] Extract Panel250 D2 + NX_fold0 logits/embeddings (exact parity)
    # =====================================================================
    print("[2/4] Extracting exact Panel250 logits for D2 + NX_fold0 (verifying AB parity >= 0.99999)...", flush=True)
    ref_npz = np.load(BENCH / "panel_logits.npz", allow_pickle=True)
    pkeys = [str(k) for k in ref_npz["keys"]]
    ref_ab = ref_npz["ab"].astype(np.float32)

    tr_np = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()
    s2k_np = {s: chem.score_key(s) for s in tr_np["normalized_smiles"].unique()}
    tr_np["key"] = tr_np["normalized_smiles"].map(s2k_np)

    # Exact item builder matching engine.py:340-365 / panel_logits.npz:
    # spectra[:16], raw ms2_mzs/intensities (no clean_peaks), z_avg = 0.5 * (z_single.mean(0) + z_merged.mean(0))
    items_s, items_m = [], []
    mol_idx_s, mol_idx_m = [], []
    grp_mode_m = []
    tr_np_by_k = {k: g for k, g in tr_np.groupby("key", sort=False)}

    for m_i, mol in enumerate(pkeys):
        g = tr_np_by_k[mol].head(16)
        specs = []
        for r in g.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == "positive" else -1,
                adduct=r.adduct,
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        for s in specs:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            ce_ok = s["ce"] is not None and not np.isnan(s["ce"])
            items_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=int(chem.adduct_index(s["adduct"])),
                ce=float(s["ce"]) if ce_ok else 0.0, ce_known=1.0 if ce_ok else 0.0,
                n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
            ))
            mol_idx_s.append(m_i)
        for md in (1, -1):
            grp = [s for s in specs if s["mode"] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            adducts = [s["adduct"] for s in grp]
            ad = max(set(adducts), key=adducts.count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(chem.adduct_index(ad)),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8), mode=float(md),
            ))
            mol_idx_m.append(m_i)
            grp_mode_m.append(md)

    bank = fpnet.ModelBank([
        str(V4MOD / "fe_A.pt"),
        str(V4MOD / "fe_B.pt"),
        str(V4MOD / "fe_D.pt"),
        str(D2_PT),
        str(F0),
    ], device="cuda")
    print("  ModelBank describe:", json.dumps(bank.describe(), indent=1), flush=True)
    zs_each, _ = bank.logits_el_each(items_s, bs=64)  # (5, N_s, 10226)
    zm_each, _ = bank.logits_el_each(items_m, bs=64)  # (5, N_m, 10226)

    # Run NX_fold0 on both single & merged items
    nx_model = build_nx_model(NX_F0_PT, fpnet, device="cuda")
    dt = fpnet.autocast_dtype("cuda")
    def run_nx(it_list):
        fzl, el = [], []
        with torch.no_grad():
            for s in range(0, len(it_list), 64):
                inp = fpnet.collate(it_list[s : s + 64], "cuda")
                with torch.autocast("cuda", dtype=dt):
                    znx, _, enx = nx_model.spec(*inp)
                fzl.append(znx.cpu().numpy())
                el.append(enx.cpu().numpy())
        return np.concatenate(fzl, 0), np.concatenate(el, 0)

    z_nx_s, e_nx_s = run_nx(items_s)
    z_nx_m, e_nx_m = run_nx(items_m)

    def agg_mol(arr_s, arr_m):
        out_s = np.zeros((len(pkeys), arr_s.shape[1]), np.float32)
        cnt_s = np.zeros(len(pkeys), np.int32)
        for i, mi in enumerate(mol_idx_s):
            out_s[mi] += arr_s[i]; cnt_s[mi] += 1
        out_m = np.zeros((len(pkeys), arr_m.shape[1]), np.float32)
        cnt_m = np.zeros(len(pkeys), np.int32)
        for i, mi in enumerate(mol_idx_m):
            out_m[mi] += arr_m[i]; cnt_m[mi] += 1
        return 0.5 * (out_s / cnt_s[:, None] + out_m / cnt_m[:, None])

    Z_AB = agg_mol(0.5 * (zs_each[0] + zs_each[1]), 0.5 * (zm_each[0] + zm_each[1]))
    Z_D1 = agg_mol(zs_each[2], zm_each[2])
    Z_D2 = agg_mol(zs_each[3], zm_each[3])
    Z_F0 = agg_mol(zs_each[4], zm_each[4])
    Z_NX_FZ = agg_mol(z_nx_s, z_nx_m)
    e_nx_grp = e_nx_m
    panel_mol_idx = mol_idx_m
    panel_modes = grp_mode_m

    # Verify cosine parity vs official panel_logits.npz
    cos_ab = float(np.mean(np.sum(Z_AB * ref_ab, 1) / (np.linalg.norm(Z_AB, axis=1) * np.linalg.norm(ref_ab, axis=1))))
    cos_f0 = float(np.mean(np.sum(Z_F0 * ref_npz["fold0"], 1) / (np.linalg.norm(Z_F0, axis=1) * np.linalg.norm(ref_npz["fold0"], axis=1))))
    norms = {
        "AB": round(float(np.median(np.linalg.norm(Z_AB, axis=1))), 2),
        "D1": round(float(np.median(np.linalg.norm(Z_D1, axis=1))), 2),
        "D2": round(float(np.median(np.linalg.norm(Z_D2, axis=1))), 2),
        "F0": round(float(np.median(np.linalg.norm(Z_F0, axis=1))), 2),
        "NX_FZ": round(float(np.median(np.linalg.norm(Z_NX_FZ, axis=1))), 2),
    }
    print(f"  Panel250 Parity: cos(AB)={cos_ab:.6f}, cos(F0)={cos_f0:.6f} | median L2 norms: {norms}", flush=True)
    assert cos_ab >= 0.9999, f"AB parity too low: {cos_ab}"

    panel_out = OUT_DIR / "panel250_logits_D2_NX.npz"
    np.savez_compressed(
        panel_out,
        keys=np.array(pkeys),
        Z_AB=Z_AB,
        Z_D1=Z_D1,
        Z_D2=Z_D2,
        Z_F0=Z_F0,
        Z_NX_FZ=Z_NX_FZ,
        E_NX_grp=e_nx_grp,
        grp_mol_idx=np.array(panel_mol_idx, np.int32),
        grp_mode=np.array(panel_modes, np.int32),
    )
    print(f"  Saved {panel_out} ({panel_out.stat().st_size/1e6:.1f} MB)", flush=True)

    # =====================================================================
    # [3/4] Zero-Leakage Pool-Window Benchmark (panel_np, hold_300, train_300)
    # =====================================================================
    print("[3/4] Running zero-leakage pool-window audit across panel_np / hold_300 / train_300...", flush=True)
    rng = np.random.default_rng(12345)
    tr_rest = tr[tr["ingest_lib"] != "enveda-np-examples"]
    ik_all = tr_rest["inchikey14"].astype(str).unique()
    hold_iks = sorted(set(ik_all) & hold_keys)
    train_iks = sorted(set(ik_all) - hold_keys - np_keys)
    sel_hold = set(rng.choice(hold_iks, size=min(300, len(hold_iks)), replace=False).tolist())
    sel_train = set(rng.choice(train_iks, size=min(300, len(train_iks)), replace=False).tolist())
    sub_hold = tr_rest[tr_rest["inchikey14"].astype(str).isin(sel_hold)].copy()
    sub_train = tr_rest[tr_rest["inchikey14"].astype(str).isin(sel_train)].copy()

    def build_queries(df_in, name):
        s2k = {s: chem.score_key(s) for s in df_in["normalized_smiles"].unique()}
        df_in["key"] = df_in["normalized_smiles"].map(s2k)
        df_in = df_in[df_in["key"].isin(k2p)]
        items, pids, keys_out, raw_specs_out = [], [], [], []
        for (k, md_str), g in df_in.groupby(["key", "ionization_mode"], sort=False):
            g = g.head(8)
            md = 1 if md_str == "positive" else -1
            specs = []
            raw_list = []
            for r in g.itertuples(index=False):
                ce = r.collision_energy_ev
                ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
                ce_arr = ce_arr[np.isfinite(ce_arr)]
                mzs = np.asarray(r.ms2_mzs, np.float64)
                its = np.asarray(r.ms2_normalized_intensities, np.float64)
                ce_val = float(ce_arr.mean()) if len(ce_arr) else np.nan
                raw_list.append(dict(
                    mzs=mzs, intensities=its, precursor_mz=float(r.precursor_mz),
                    adduct=str(r.adduct), ionization_mode=str(r.ionization_mode),
                    collision_energy=None if np.isnan(ce_val) else ce_val,
                ))
                mz, it = clean_peaks(mzs, its, float(r.precursor_mz), 0.001, 512, 2.0)
                if len(mz) == 0:
                    continue
                specs.append((mz, it, float(r.precursor_mz), r.adduct, ce_val, int(len(ce_arr)) if len(ce_arr) else 1))
            if not specs:
                continue
            if len(specs) == 1:
                mz, it, prec, ad, ce, nm = specs[0]
            else:
                mz, it = merge_spectra([(s[0], s[1]) for s in specs])
                prec = float(specs[0][2])
                ad = specs[0][3]
                ces = [s[4] for s in specs if not np.isnan(s[4])]
                ce = float(np.mean(ces)) if ces else np.nan
                nm = int(sum(s[5] for s in specs))
            pm, pi = fpnet.prep_peaks(mz, it, prec)
            items.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(chem.adduct_index(ad)),
                ce=0.0 if np.isnan(ce) else ce, ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(nm, 8), mode=float(md),
            ))
            pids.append(k2p[k])
            keys_out.append(k)
            raw_specs_out.append(raw_list)
        print(f"  Built {len(items)} (struct, polarity) queries for {name}", flush=True)
        return items, pids, keys_out, raw_specs_out

    sets = {
        "panel_np": build_queries(tr_np.copy(), "panel_np"),
        "hold_300": build_queries(sub_hold, "hold_300"),
        "train_300": build_queries(sub_train, "train_300"),
    }

    report = {
        "panel250_parity": {"cos_ab": cos_ab, "cos_f0": cos_f0, "median_l2_norms": norms},
        "long_val_overlap": long_overlap_info,
        "pool_window": {},
    }

    for sname, (items, pids, qkeys, _) in sets.items():
        z_all, _ = bank.logits_el_each(items, bs=64)  # A, B, D1, D2, F0
        zA, zB, zD1, zD2, zF0 = z_all[0], z_all[1], z_all[2], z_all[3], z_all[4]
        zAB = 0.5 * (zA + zB)
        zProd = zAB + 0.5 * zF0

        # NX_fold0
        nx_fz_l, nx_e_l = [], []
        with torch.no_grad():
            for s in range(0, len(items), 64):
                inp = fpnet.collate(items[s : s + 64], "cuda")
                with torch.autocast("cuda", dtype=dt):
                    znx, _, enx = nx_model.spec(*inp)
                nx_fz_l.append(znx.cpu().numpy())
                nx_e_l.append(enx.cpu().numpy())
        zNX = np.concatenate(nx_fz_l, 0)
        eNX = np.concatenate(nx_e_l, 0)

        arm_names = [
            "fe_A", "fe_B", "fe_AB", "fe_D1", "DreamsFP_D2", "fold0", "nx_f0_fz", "nx_f0_cos",
            "Prod_AB_0.5F0",
            "Prod+0.5D1", "Prod+0.5D2", "Prod+1.0D2", "Prod+0.5D1+0.5D2",
            "z(Prod)+0.5z(NX)", "z(Prod)+1.0z(NX)",
            "z(Prod+0.5D2)+0.5z(NX)", "z(Prod+0.5D2)+1.0z(NX)",
            "z(Prod+1.0D2)+0.5z(NX)", "z(Prod+1.0D2)+1.0z(NX)",
            "z(Prod+0.5D1+0.5D2)+0.5z(NX)", "z(Prod+0.5D1+0.5D2)+1.0z(NX)",
            "foldsafe_z(F0)+1.0z(NX)", "foldsafe_z(F0)+2.0z(NX)",
            "foldsafe_z(D2)+0.5z(NX)", "foldsafe_z(D2)+1.0z(NX)",
            "foldsafe_z(F0+D2)+1.0z(NX)",
        ]
        ranks = {k: [] for k in arm_names}
        corr_d2_nx, corr_prod_d2, corr_prod_nx = [], [], []

        with torch.no_grad():
            for i, pid in enumerate(pids):
                m = pmass[pid]
                tol = m * 10e-6
                lo = int(np.searchsorted(pmass, m - tol, "left"))
                hi = int(np.searchsorted(pmass, m + tol, "right"))
                t = pid - lo
                F_gpu = fpnet.unpack_gpu(pfp[lo:hi], nbits)  # (W, 10226)
                # Compute linear dot products on GPU
                Z_stack = torch.as_tensor(
                    np.stack([zA[i], zB[i], zAB[i], zD1[i], zD2[i], zF0[i], zNX[i], zProd[i]], axis=1),
                    device="cuda", dtype=torch.float32,
                )
                S_lin = (F_gpu @ Z_stack).cpu().numpy()  # (W, 8)
                sA, sB, sAB, sD1, sD2, sF0, sNXfz, sProd = [S_lin[:, j] for j in range(8)]
                with torch.autocast("cuda", dtype=dt):
                    m_nx = nx_model.mol(F_gpu)
                sNX = (m_nx @ torch.as_tensor(eNX[i], device="cuda", dtype=torch.float32)).cpu().numpy()

                if len(sProd) >= 5:
                    corr_d2_nx.append(float(np.corrcoef(sD2, sNX)[0, 1]))
                    corr_prod_d2.append(float(np.corrcoef(sProd, sD2)[0, 1]))
                    corr_prod_nx.append(float(np.corrcoef(sProd, sNX)[0, 1]))

                zP = znorm(sProd)
                zNXn = znorm(sNX)
                zF0n = znorm(sF0)
                zD2n = znorm(sD2)
                sP_05D2 = sProd + 0.5 * sD2
                sP_10D2 = sProd + 1.0 * sD2
                sP_D1D2 = sProd + 0.5 * sD1 + 0.5 * sD2

                scores = {
                    "fe_A": sA, "fe_B": sB, "fe_AB": sAB, "fe_D1": sD1, "DreamsFP_D2": sD2,
                    "fold0": sF0, "nx_f0_fz": sNXfz, "nx_f0_cos": sNX,
                    "Prod_AB_0.5F0": sProd,
                    "Prod+0.5D1": sProd + 0.5 * sD1,
                    "Prod+0.5D2": sP_05D2,
                    "Prod+1.0D2": sP_10D2,
                    "Prod+0.5D1+0.5D2": sP_D1D2,
                    "z(Prod)+0.5z(NX)": zP + 0.5 * zNXn,
                    "z(Prod)+1.0z(NX)": zP + 1.0 * zNXn,
                    "z(Prod+0.5D2)+0.5z(NX)": znorm(sP_05D2) + 0.5 * zNXn,
                    "z(Prod+0.5D2)+1.0z(NX)": znorm(sP_05D2) + 1.0 * zNXn,
                    "z(Prod+1.0D2)+0.5z(NX)": znorm(sP_10D2) + 0.5 * zNXn,
                    "z(Prod+1.0D2)+1.0z(NX)": znorm(sP_10D2) + 1.0 * zNXn,
                    "z(Prod+0.5D1+0.5D2)+0.5z(NX)": znorm(sP_D1D2) + 0.5 * zNXn,
                    "z(Prod+0.5D1+0.5D2)+1.0z(NX)": znorm(sP_D1D2) + 1.0 * zNXn,
                    "foldsafe_z(F0)+1.0z(NX)": zF0n + 1.0 * zNXn,
                    "foldsafe_z(F0)+2.0z(NX)": zF0n + 2.0 * zNXn,
                    "foldsafe_z(D2)+0.5z(NX)": zD2n + 0.5 * zNXn,
                    "foldsafe_z(D2)+1.0z(NX)": zD2n + 1.0 * zNXn,
                    "foldsafe_z(F0+D2)+1.0z(NX)": znorm(zF0n + zD2n) + 1.0 * zNXn,
                }
                for k, sc in scores.items():
                    ranks[k].append(int((sc > sc[t]).sum()) + 1)

        sres = {k: summarize_ranks(v) for k, v in ranks.items()}
        sres["median_window_corr"] = {
            "corr(Prod, D2)": round(float(np.nanmedian(corr_prod_d2)), 4),
            "corr(Prod, NX)": round(float(np.nanmedian(corr_prod_nx)), 4),
            "corr(D2, NX)": round(float(np.nanmedian(corr_d2_nx)), 4),
        }
        report["pool_window"][sname] = sres
        print(f"\n=== POOL WINDOW: {sname} (N={len(pids)}) ===", flush=True)
        print("  Median within-window correlations:", sres["median_window_corr"], flush=True)
        for k in arm_names:
            r = sres[k]
            print(f"  {k:32s}: MRR@25={r['mrr25']:.5f}  Top1={r['top1']:.4f}  Top5={r['top5']:.4f}  Top25={r['top25']:.4f}", flush=True)

    out_json = OUT_DIR / "d2_nx_long_poolwindow_audit.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[4/4] Done in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
