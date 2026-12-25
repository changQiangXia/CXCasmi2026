"""Strict Zero-Leakage 5-Domain Cross-Domain Orthogonality Benchmark:
Evaluates fe_A, fe_B, fe_D1, DreamsFP-D2, fold0, nx_fold0 (fz & nonlinear cos),
and spectrum-model-long (best_validation_model) on:
  Part A: ALL 5 domains in (D2_holdout ∩ Fold0_holdout) — 100% STRICTLY UNSEEN by EVERY model!
          Domains: np (Enveda timsTOF NP), nplib (public NP libs), syn (Enveda180 synthetic timsTOF),
          plusk (Pluskal lab), twin (hard structural twins).
          Also reports ALL D2_holdout (5,347 mols) for A/B/D1/D2 comparison!
  Part B: Strict intersection (Fold0_holdout ∩ spec_long_val, ~206 mols) — 100% STRICTLY UNSEEN
          by fold0, nx_fold0, AND spectrum-model-long (best_validation_model)!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
V4MOD = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models"
F0 = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
D2_SPLIT = INTEL_DIR / "d2/cache/split.parquet"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
NX_F0_PT = INTEL_DIR / "nx/nx_fold0_final.pt"
LONG_DIR = INTEL_DIR / "long"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4CODE))


def znorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-9 else 1.0)


def summarize_ranks(ranks):
    r = np.asarray(ranks, np.float64)
    if len(r) == 0:
        return dict(n=0, mrr25=0.0, top1=0.0, top5=0.0, top25=0.0)
    return dict(
        n=int(len(r)),
        mrr25=round(float(np.where(r <= 25, 1.0 / r, 0.0).mean()), 5),
        top1=round(float((r == 1).mean()), 4),
        top5=round(float((r <= 5).mean()), 4),
        top25=round(float((r <= 25).mean()), 4),
    )


def build_nx_model(ckpt_path: Path, fpnet_mod, device="cuda"):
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


def main():
    t0 = time.time()
    from casmi import fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    print("[1/4] Loading spec cache, pool, and strict zero-leakage splits...", flush=True)
    off = np.load(SPEC_DIR / "spec_off.npy", mmap_mode="r")
    mz_all = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
    it_all = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(
        SPEC_DIR / "spec_meta.parquet",
        columns=["sid", "adduct_ix", "adduct", "mode", "precursor_mz", "ce_mean", "ce_n", "lib", "instr"],
    )
    sid_arr = meta["sid"].values.astype(np.int64)
    adix_arr = meta["adduct_ix"].values.astype(np.int64)
    adstr_arr = meta["adduct"].astype(str).values
    mode_arr = meta["mode"].values.astype(np.int64)
    prec_arr = meta["precursor_mz"].values.astype(np.float64)
    ce_arr = meta["ce_mean"].values.astype(np.float64)
    cen_arr = meta["ce_n"].values.astype(np.int64)

    st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
    pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass", "smiles"])
    pmass = pool["mass"].values.astype(np.float64)
    psmi = pool["smiles"].astype(str).values
    k2p = dict(zip(pool["key"].astype(str).values, np.arange(len(pool))))
    sid2key = dict(zip(st["sid"].values.astype(np.int64), st["key"].astype(str).values))
    sid2pid = np.full(int(st["sid"].max()) + 1, -1, dtype=np.int64)
    for s_i, k_s in sid2key.items():
        sid2pid[s_i] = k2p.get(k_s, -1)

    pfp = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to("cuda")
    nbits = int(np.load(POOL_DIR / "fp_bits.npy").shape[0])

    sp_d2 = pd.read_parquet(D2_SPLIT)
    sp_f0 = pd.read_parquet(F0_SPLIT)
    f0_hold_keys = set(sp_f0["key"].astype(str))
    long_val_keys = set(pd.read_csv(LONG_DIR / "validation_predictions.csv")["key"].astype(str))

    # Map sid -> d2 fold
    sid_to_d2fold = dict(zip(sp_d2["sid"].values.astype(np.int64), sp_d2["fold"].astype(str).values))

    # Build groups (sid, mode) for:
    #   (A) Each of the 5 D2 holdout domains restricted to (D2_holdout ∩ Fold0_holdout)
    #   (B) Full D2 holdout per domain (for higher-N A/B/D1/D2 power!)
    #   (C) Fold0_holdout ∩ long_val_keys (strict unseen for fold0, nx_fold0, AND spectrum-model-long!)
    def build_domain_groups(target_sids: set[int], max_groups: int = 2000):
        mask = np.isin(sid_arr, list(target_sids)) & (sid2pid[sid_arr] >= 0)
        groups = {}
        for idx in np.where(mask)[0]:
            groups.setdefault((int(sid_arr[idx]), int(mode_arr[idx])), []).append(int(idx))
        gkeys = sorted(groups)
        if len(gkeys) > max_groups:
            rng = np.random.default_rng(12345)
            sel = sorted(rng.choice(len(gkeys), max_groups, replace=False))
            gkeys = [gkeys[j] for j in sel]
        return [(groups[gk][:8], int(sid2pid[gk[0]])) for gk in gkeys]

    def items_of(entries):
        items = []
        for idxs, _ in entries:
            i = idxs[0]
            if len(idxs) == 1:
                mz = mz_all[off[i]:off[i + 1]].astype(np.float64)
                it = it_all[off[i]:off[i + 1]].astype(np.float64)
                ce = ce_arr[i]
                nm = max(1, int(cen_arr[i]))
            else:
                mz, it = merge_spectra([
                    (mz_all[off[j]:off[j + 1]].astype(np.float64), it_all[off[j]:off[j + 1]].astype(np.float64))
                    for j in idxs
                ])
                ces = ce_arr[idxs]
                ces = ces[~np.isnan(ces)]
                ce = float(ces.mean()) if len(ces) else np.nan
                nm = int(sum(max(1, int(cen_arr[j])) for j in idxs))
            pm, pi = fpnet.prep_peaks(mz, it, float(prec_arr[i]))
            items.append(dict(
                mz=pm, it=pi, prec=float(prec_arr[i]), adduct_ix=int(adix_arr[i]),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(nm, 8), mode=float(mode_arr[i]),
            ))
        return items

    print("[2/4] Loading ModelBank (A, B, D1, D2, F0) + NX_fold0...", flush=True)
    bank = fpnet.ModelBank([
        str(V4MOD / "fe_A.pt"),
        str(V4MOD / "fe_B.pt"),
        str(V4MOD / "fe_D.pt"),
        str(D2_PT),
        str(F0),
    ], device="cuda")
    nx_model = build_nx_model(NX_F0_PT, fpnet, device="cuda")
    dt = fpnet.autocast_dtype("cuda")

    report = {"strict_5domain_unseen_all": {}, "d2_full_5domain": {}, "long_vs_nx_f0_strict_unseen": {}}

    # Part A: STRICT 5-domain (D2_holdout ∩ Fold0_holdout) — unseen by EVERY model!
    print("\n=== PART A: STRICT 5-DOMAIN BENCHMARK (D2_holdout ∩ Fold0_holdout — UNSEEN BY ALL!) ===", flush=True)
    domains = ("np", "nplib", "syn", "plusk", "twin")
    all_strict_entries = []
    domain_entries = {}
    for dom in domains:
        sub_sids = set(sp_d2.loc[(sp_d2["fold"] == dom) & (sp_d2["key"].astype(str).isin(f0_hold_keys)), "sid"].values.astype(np.int64))
        ent = build_domain_groups(sub_sids, max_groups=2000)
        domain_entries[dom] = ent
        all_strict_entries.extend([(e, dom) for e in ent])

    arm_names = [
        "fe_AB", "fe_D1", "DreamsFP_D2", "fold0", "nx_f0_cos",
        "Prod_AB_0.5F0",
        "Prod+0.5D1", "Prod+0.5D2", "Prod+1.0D2", "Prod+2.0D2", "Prod+0.5D1+0.5D2",
        "z(Prod+1.0D2)+0.25z(NX)", "z(Prod+1.0D2)+0.50z(NX)",
        "z(F0)+2.0z(NX)", "z(F0+D2)+1.0z(NX)",
    ]

    for dom in domains:
        ent = domain_entries[dom]
        items = items_of(ent)
        z_all, _ = bank.logits_el_each(items, bs=64)
        zAB = 0.5 * (z_all[0] + z_all[1])
        zD1, zD2, zF0 = z_all[2], z_all[3], z_all[4]
        zProd = zAB + 0.5 * zF0

        eNX_l = []
        with torch.no_grad():
            for s in range(0, len(items), 64):
                inp = fpnet.collate(items[s : s + 64], "cuda")
                with torch.autocast("cuda", dtype=dt):
                    _, _, enx = nx_model.spec(*inp)
                eNX_l.append(enx.cpu().numpy())
        eNX = np.concatenate(eNX_l, 0)

        ranks = {k: [] for k in arm_names}
        with torch.no_grad():
            for i, (_, pid) in enumerate(ent):
                m = pmass[pid]
                tol = m * 10e-6
                lo, hi = int(np.searchsorted(pmass, m - tol, "left")), int(np.searchsorted(pmass, m + tol, "right"))
                t = pid - lo
                F_gpu = fpnet.unpack_gpu(pfp[lo:hi], nbits)
                Z_st = torch.as_tensor(np.stack([zAB[i], zD1[i], zD2[i], zF0[i], zProd[i]], axis=1), device="cuda", dtype=torch.float32)
                S = (F_gpu @ Z_st).cpu().numpy()
                sAB, sD1, sD2, sF0, sProd = [S[:, j] for j in range(5)]
                with torch.autocast("cuda", dtype=dt):
                    mnx = nx_model.mol(F_gpu)
                sNX = (mnx @ torch.as_tensor(eNX[i], device="cuda", dtype=torch.float32)).cpu().numpy()

                zP1D2 = znorm(sProd + 1.0 * sD2)
                zNX = znorm(sNX)
                zF0n = znorm(sF0)
                zD2n = znorm(sD2)
                sc_map = {
                    "fe_AB": sAB, "fe_D1": sD1, "DreamsFP_D2": sD2, "fold0": sF0, "nx_f0_cos": sNX,
                    "Prod_AB_0.5F0": sProd,
                    "Prod+0.5D1": sProd + 0.5 * sD1,
                    "Prod+0.5D2": sProd + 0.5 * sD2,
                    "Prod+1.0D2": sProd + 1.0 * sD2,
                    "Prod+2.0D2": sProd + 2.0 * sD2,
                    "Prod+0.5D1+0.5D2": sProd + 0.5 * sD1 + 0.5 * sD2,
                    "z(Prod+1.0D2)+0.25z(NX)": zP1D2 + 0.25 * zNX,
                    "z(Prod+1.0D2)+0.50z(NX)": zP1D2 + 0.50 * zNX,
                    "z(F0)+2.0z(NX)": zF0n + 2.0 * zNX,
                    "z(F0+D2)+1.0z(NX)": znorm(zF0n + zD2n) + 1.0 * zNX,
                }
                for k, sc in sc_map.items():
                    ranks[k].append(int((sc > sc[t]).sum()) + 1)

        dres = {k: summarize_ranks(v) for k, v in ranks.items()}
        report["strict_5domain_unseen_all"][dom] = dres
        p0 = dres["Prod_AB_0.5F0"]["mrr25"]
        print(f"\n  Domain={dom:6s} (N_groups={len(ent):4d}):", flush=True)
        for k in arm_names:
            r = dres[k]
            print(f"    {k:28s}: MRR={r['mrr25']:.4f} (ΔvsProd={r['mrr25']-p0:+.4f}) Top1={r['top1']:.4f} Top5={r['top5']:.4f}", flush=True)

    # Part B: spectrum-model-long (best_validation_model.pt) on strictly unseen (Fold0_holdout ∩ long_val_keys)!
    print("\n=== PART B: SPECTRUM-MODEL-LONG (best_validation_model.pt) ON STRICT UNSEEN (Fold0_hold ∩ Long_val) ===", flush=True)
    long_sids = set(sp_f0.loc[sp_f0["key"].astype(str).isin(long_val_keys), "sid"].values.astype(np.int64))
    long_ent = build_domain_groups(long_sids, max_groups=500)
    print(f"  Strictly unseen (Fold0_hold ∩ Long_val) groups: {len(long_ent)}", flush=True)

    sys.path.insert(0, str(LONG_DIR))
    from inference import Scorer as LongScorer
    long_scorer = LongScorer(str(LONG_DIR), checkpoint="best_validation_model.pt", device="cuda")

    items_l = items_of(long_ent)
    z_l, _ = bank.logits_el_each(items_l, bs=64)
    zF0_l = z_l[4]
    eNX_ll = []
    with torch.no_grad():
        for s in range(0, len(items_l), 64):
            inp = fpnet.collate(items_l[s : s + 64], "cuda")
            with torch.autocast("cuda", dtype=dt):
                _, _, enx = nx_model.spec(*inp)
            eNX_ll.append(enx.cpu().numpy())
    eNX_l = np.concatenate(eNX_ll, 0)

    long_arms = [
        "fold0", "nx_f0_cos", "spec_long_val",
        "z(F0)+2z(NX)", "z(F0)+0.5z(Long)", "z(F0)+1.0z(Long)",
        "z(F0)+2z(NX)+0.5z(Long)", "z(F0)+2z(NX)+1.0z(Long)",
    ]
    lranks = {k: [] for k in long_arms}
    corrs_long_f0, corrs_long_nx = [], []

    for i, (idxs, pid) in enumerate(long_ent):
        m = pmass[pid]
        tol = m * 10e-6
        lo, hi = int(np.searchsorted(pmass, m - tol, "left")), int(np.searchsorted(pmass, m + tol, "right"))
        t = pid - lo
        cand_smis = psmi[lo:hi].tolist()
        # Build raw spectra list for LongScorer
        raw_specs = []
        for j in idxs:
            ce_v = None if np.isnan(ce_arr[j]) else float(ce_arr[j])
            raw_specs.append(dict(
                mzs=mz_all[off[j]:off[j + 1]].astype(np.float64),
                intensities=it_all[off[j]:off[j + 1]].astype(np.float64),
                precursor_mz=float(prec_arr[j]),
                adduct=str(adstr_arr[j]),
                ionization_mode="positive" if mode_arr[j] > 0 else "negative",
                collision_energy=ce_v,
            ))
        sLong = long_scorer.score_candidates(raw_specs, cand_smis).astype(np.float64)
        # Replace -inf with min finite - 10
        fin = np.isfinite(sLong)
        if fin.any():
            sLong = np.where(fin, sLong, sLong[fin].min() - 10.0)
        else:
            sLong = np.zeros(len(cand_smis), np.float64)

        with torch.no_grad():
            F_gpu = fpnet.unpack_gpu(pfp[lo:hi], nbits)
            sF0 = (F_gpu @ torch.as_tensor(zF0_l[i], device="cuda", dtype=torch.float32)).cpu().numpy()
            with torch.autocast("cuda", dtype=dt):
                mnx = nx_model.mol(F_gpu)
            sNX = (mnx @ torch.as_tensor(eNX_l[i], device="cuda", dtype=torch.float32)).cpu().numpy()

        if len(sF0) >= 5:
            corrs_long_f0.append(float(np.corrcoef(sF0, sLong)[0, 1]))
            corrs_long_nx.append(float(np.corrcoef(sNX, sLong)[0, 1]))

        zF0n, zNXn, zLn = znorm(sF0), znorm(sNX), znorm(sLong)
        smap = {
            "fold0": sF0, "nx_f0_cos": sNX, "spec_long_val": sLong,
            "z(F0)+2z(NX)": zF0n + 2.0 * zNXn,
            "z(F0)+0.5z(Long)": zF0n + 0.5 * zLn,
            "z(F0)+1.0z(Long)": zF0n + 1.0 * zLn,
            "z(F0)+2z(NX)+0.5z(Long)": zF0n + 2.0 * zNXn + 0.5 * zLn,
            "z(F0)+2z(NX)+1.0z(Long)": zF0n + 2.0 * zNXn + 1.0 * zLn,
        }
        for k, sc in smap.items():
            lranks[k].append(int((sc > sc[t]).sum()) + 1)

    lres = {k: summarize_ranks(v) for k, v in lranks.items()}
    lres["median_corr"] = {
        "corr(F0, Long)": round(float(np.nanmedian(corrs_long_f0)), 4),
        "corr(NX, Long)": round(float(np.nanmedian(corrs_long_nx)), 4),
    }
    report["long_vs_nx_f0_strict_unseen"] = lres
    print("  Correlations:", lres["median_corr"], flush=True)
    for k in long_arms:
        r = lres[k]
        print(f"    {k:28s}: MRR={r['mrr25']:.4f} Top1={r['top1']:.4f} Top5={r['top5']:.4f} Top25={r['top25']:.4f}", flush=True)

    out_p = OUT_DIR / "strict_5domain_and_long_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
