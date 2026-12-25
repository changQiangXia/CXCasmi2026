"""Exact reproduction of results_fingerprint_seen_unseen.json pool-window protocol for fe_D.pt (DreamsFP):
Compares fe_A, fe_B, fe_A+fe_B, fe_D (DreamsFP), fold0, and fpnet_full1 (KNOWN LEAKED!)
on:
  1. panel (enveda-np-examples, N=250 mols / ~499 (mol, polarity) merged queries)
  2. train (500 random training-fold structures from train.parquet NOT in hold/np)
  3. hold  (500 random 'hold' structures from casmi26-fold-safe-fpnet/split.parquet)
Proves mathematically whether fe_D.pt trained on 'np' (panel), 'hold', or 'train'.
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch

ROOT = "/root/autodl-tmp/enveda-casmi-2026"
DS_ROOT = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets"
V4CODE = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
V4MOD = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models"
F0 = f"{DS_ROOT}/dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
FULL1 = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-fpnet-full1/fpnet_full1.pt"
SPLIT_P = f"{DS_ROOT}/dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
POOL_DIR = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
OUT_DIR = f"{ROOT}/experiments/verify-dreamsfp"

sys.path.insert(0, V4CODE)


def main():
    t0 = time.time()
    from casmi import chem, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    pool = pd.read_parquet(f"{POOL_DIR}/pool_meta.parquet", columns=["key", "mass"])
    pmass = pool["mass"].values.astype(np.float64)
    k2p = dict(zip(pool["key"].astype(str).values, np.arange(len(pool))))
    pfp = torch.from_numpy(np.load(f"{POOL_DIR}/pool_fp.npy")).to("cuda")
    nbits = int(np.load(f"{POOL_DIR}/fp_bits.npy").shape[0])

    split = pd.read_parquet(SPLIT_P)
    np_keys = set(split.loc[split["fold"] == "np", "key"].astype(str))
    hold_keys = set(split.loc[split["fold"] == "hold", "key"].astype(str))

    tr_path = f"{ROOT}/input/train.parquet"
    tr = pd.read_parquet(
        tr_path,
        columns=["ingest_lib", "normalized_smiles", "inchikey14", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    print(f"Loaded train.parquet ({len(tr):,} rows) in {time.time()-t0:.1f}s", flush=True)

    # Sample 300 'hold' keys and 300 'train' keys (disjoint from np & hold), plus ALL enveda-np-examples!
    rng = np.random.default_rng(12345)
    tr_np = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()
    tr_rest = tr[tr["ingest_lib"] != "enveda-np-examples"]

    # Map inchikey14 quickly for sampling, then exact chem.score_key for selected groups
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
        items, pids = [], []
        for (k, md_str), g in df_in.groupby(["key", "ionization_mode"], sort=False):
            g = g.head(8)
            md = 1 if md_str == "positive" else -1
            specs = []
            for r in g.itertuples():
                ce = r.collision_energy_ev
                ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
                ce_arr = ce_arr[np.isfinite(ce_arr)]
                specs.append((
                    np.asarray(r.ms2_mzs, np.float64),
                    np.asarray(r.ms2_normalized_intensities, np.float64),
                    float(r.precursor_mz),
                    r.adduct,
                    float(ce_arr.mean()) if len(ce_arr) else np.nan,
                    int(len(ce_arr)) if len(ce_arr) else 1,
                ))
            if len(specs) == 1:
                mz, it, prec, ad, ce, nm = specs[0]
            else:
                mz, it = merge_spectra([(s[0], s[1]) for s in specs])
                prec = float(np.median([s[2] for s in specs]))
                ads = [s[3] for s in specs]
                ad = max(ads, key=ads.count)
                ces = [s[4] for s in specs if not np.isnan(s[4])]
                ce = float(np.mean(ces)) if ces else np.nan
                nm = int(sum(s[5] for s in specs))
            pm, pi = fpnet.prep_peaks(mz, it, prec)
            items.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                ce=0.0 if np.isnan(ce) else ce, ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(nm, 8), mode=float(md),
            ))
            pids.append(k2p[k])
        print(f"  Built {len(items)} (struct, polarity) queries for {name}", flush=True)
        return items, pids

    sets = {
        "panel_np": build_queries(tr_np, "panel_np"),
        "hold_300": build_queries(sub_hold, "hold_300"),
        "train_300": build_queries(sub_train, "train_300"),
    }

    ckpts = [
        ("fe_A", f"{V4MOD}/fe_A.pt"),
        ("fe_B", f"{V4MOD}/fe_B.pt"),
        ("fe_D_DreamsFP", f"{V4MOD}/fe_D.pt"),
        ("fold0", F0),
        ("fpnet_full1_LEAKED", FULL1),
    ]
    bank = fpnet.ModelBank([p for _, p in ckpts], device="cuda")

    rep = {}
    for sname, (items, pids) in sets.items():
        z_each, _ = bank.logits_el_each(items, bs=64)  # (M, N, nbits)
        # Also evaluate ensembles!
        combos = {
            "fe_A": z_each[0],
            "fe_B": z_each[1],
            "fe_AB": 0.5 * (z_each[0] + z_each[1]),
            "fe_D_DreamsFP": z_each[2],
            "fold0": z_each[3],
            "fpnet_full1_LEAKED": z_each[4],
            "Prod_AB_0.5f0": 0.5 * (z_each[0] + z_each[1]) + 0.5 * z_each[3],
            "Prod_plus_0.50D": 0.5 * (z_each[0] + z_each[1]) + 0.5 * z_each[3] + 0.5 * z_each[2],
            "Prod_plus_1.00D": 0.5 * (z_each[0] + z_each[1]) + 0.5 * z_each[3] + 1.0 * z_each[2],
        }
        rep[sname] = {}
        print(f"\n=== POOL-WINDOW SEEN/UNSEEN AUDIT: {sname} (N={len(items)}) ===")
        for cname, Z in combos.items():
            zt = torch.from_numpy(Z).to("cuda")
            ranks = []
            for r, pid in enumerate(pids):
                m = pmass[pid]
                tol = m * 10e-6
                lo = int(np.searchsorted(pmass, m - tol, "left"))
                hi = int(np.searchsorted(pmass, m + tol, "right"))
                sc = fpnet.unpack_gpu(pfp[lo:hi], nbits) @ zt[r]
                ranks.append(int((sc > sc[pid - lo]).sum().item()) + 1)
            ra = np.array(ranks)
            mrr = float(np.where(ra <= 25, 1.0 / ra, 0.0).mean())
            r1 = float((ra == 1).mean())
            r5 = float((ra <= 5).mean())
            r25 = float((ra <= 25).mean())
            rep[sname][cname] = dict(n=len(ra), mrr25=mrr, top1=r1, top5=r5, top25=r25)
            print(f"  {cname:<20s}: MRR@25={mrr:.4f} | Top1={r1:.4f} | Top5={r5:.4f} | Top25={r25:.4f}")

    out_path = f"{OUT_DIR}/dreamsfp_poolwindow_leakage_audit.json"
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nSaved -> {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
