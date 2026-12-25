"""Strict Zero-Leakage Evaluator for DreamsNX against Codex Round-6 Hard Kill Gates!

Supports:
  --split dev80    : Evaluates ONLY on DEV_80 (~80% hash-split of D2_holdout ∩ Fold0_holdout) — SEALED_20 untouched!
  --split sealed20 : ONE-SHOT sealed lockbox check (run ONLY after architecture & weights are frozen!).
  --split all      : Full 1,878-group 5-domain strict unseen set (for apples-to-apples comparison to Codex Round-6 table).

Also evaluates NP250 Top-100 with S16b Dual-FIORA (PureMS2, TruthPop0, RealPop, and Low-Pop Gated DreamsNX)
and checks within-window corr(D2, DreamsNX) & corr(NX_f0, DreamsNX) + polarity strata + paired bootstrap P(Δ>0)!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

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
F0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
D2_SPLIT = INTEL_DIR / "d2/cache/split.parquet"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
NX_F0_PT = INTEL_DIR / "nx/nx_fold0_final.pt"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4CODE))
sys.path.insert(0, str(ROOT / "scripts"))
from train_dreams_nx import DreamsNXAdapter


def is_sealed_key(key: str) -> bool:
    h = hashlib.sha256(f"{key}_seal_v1".encode("utf-8")).digest()
    return (int.from_bytes(h[:4], "big") % 5) == 0


def znorm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float64)
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-9 else 1.0)


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    bd = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1)
    return dict(
        mean_a=round(float(a.mean()), 5),
        mean_b=round(float(b.mean()), 5),
        delta=round(float(d.mean()), 5),
        ci95=[round(float(np.quantile(bd, 0.025)), 5), round(float(np.quantile(bd, 0.975)), 5)],
        p_gt0=round(float((bd > 0).mean()), 4),
        w=int((d > 1e-12).sum()),
        l=int((d < -1e-12).sum()),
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


def load_dnx_bundle(ckpt_paths: list[Path], dm, device="cuda"):
    """Load one or more DreamsNX checkpoints (supports multi-seed averaging!)."""
    d2_base = dm.load_dreams_fp(str(D2_PT), device=device)
    d2_base.backbone.cfg.fourier_fp32 = True
    d2_base.backbone.cfg.attn_fp32 = False
    for att in d2_base.backbone.transformer_encoder.atts:
        att.fp32 = False
    d2_base.eval()

    models = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        ad = DreamsNXAdapter(**ck["adapter_cfg"])
        ad.load_state_dict(ck["adapter"])
        ad = ad.to(device).eval()
        if ck.get("stage", 1) == 2 and "bb_delta" in ck:
            # Build separate D2 copy with unfrozen L5/L6 weights applied (base D2 stays immutable!)
            d2_m = dm.load_dreams_fp(str(D2_PT), device=device)
            d2_m.backbone.cfg.fourier_fp32 = True
            d2_m.backbone.cfg.attn_fp32 = False
            for att in d2_m.backbone.transformer_encoder.atts:
                att.fp32 = False
            sd = d2_m.state_dict()
            for k, v in ck["bb_delta"].items():
                sd[k] = v.to(device)
            d2_m.load_state_dict(sd)
            d2_m.eval()
            models.append((d2_m, ad, ck))
        else:
            models.append((d2_base, ad, ck))
    return d2_base, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True, help="One or more DreamsNX best.pt checkpoints")
    ap.add_argument("--split", default="dev80", choices=["dev80", "sealed20", "all"])
    ap.add_argument("--tag", default="dnx_eval")
    ap.add_argument("--skip_np100", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    from casmi import chem, dreams_model as dm, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    ckpt_paths = [Path(p) for p in args.ckpt]
    print(f"=== EVALUATING DreamsNX ({args.tag}, split={args.split}) ===", flush=True)
    for p in ckpt_paths:
        print(f"  ckpt: {p}", flush=True)

    d2_base, dnx_models = load_dnx_bundle(ckpt_paths, dm, device="cuda")
    bank = fpnet.ModelBank([
        str(V4MOD / "fe_A.pt"), str(V4MOD / "fe_B.pt"), str(V4MOD / "fe_D.pt"), str(F0_PT),
    ], device="cuda")
    nx_model = build_nx_model(NX_F0_PT, fpnet, device="cuda")

    off = np.load(SPEC_DIR / "spec_off.npy", mmap_mode="r")
    mz_all = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
    it_all = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
    meta = pd.read_parquet(SPEC_DIR / "spec_meta.parquet", columns=["sid", "adduct_ix", "mode", "precursor_mz", "ce_mean", "ce_n"])
    sid_arr = meta["sid"].values.astype(np.int64)
    adix_arr = meta["adduct_ix"].values.astype(np.int64)
    mode_arr = meta["mode"].values.astype(np.int64)
    prec_arr = meta["precursor_mz"].values.astype(np.float64)
    ce_arr = meta["ce_mean"].values.astype(np.float64)
    cen_arr = meta["ce_n"].values.astype(np.int64)

    st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
    pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass"])
    pmass = pool["mass"].values.astype(np.float64)
    k2p = dict(zip(pool["key"].astype(str).values, np.arange(len(pool))))
    sid2pid = np.full(int(st["sid"].max()) + 1, -1, dtype=np.int64)
    for s_i, k_s in zip(st["sid"].values.astype(np.int64), st["key"].astype(str).values):
        sid2pid[s_i] = k2p.get(k_s, -1)
    pfp = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to("cuda")
    bits = np.load(POOL_DIR / "fp_bits.npy")
    nbits = len(bits)

    sp_d2 = pd.read_parquet(D2_SPLIT)
    sp_f0 = pd.read_parquet(F0_SPLIT)
    f0_hold_keys = set(sp_f0["key"].astype(str))

    def items_of(entries):
        items = []
        for idxs, _, _ in entries:
            i = idxs[0]
            if len(idxs) == 1:
                mz, it = mz_all[off[i]:off[i+1]].astype(np.float64), it_all[off[i]:off[i+1]].astype(np.float64)
                ce, nm = ce_arr[i], max(1, int(cen_arr[i]))
            else:
                mz, it = merge_spectra([(mz_all[off[j]:off[j+1]].astype(np.float64), it_all[off[j]:off[j+1]].astype(np.float64)) for j in idxs])
                ces = ce_arr[idxs]; ces = ces[~np.isnan(ces)]
                ce = float(ces.mean()) if len(ces) else np.nan
                nm = int(sum(max(1, int(cen_arr[j])) for j in idxs))
            pm, pi = fpnet.prep_peaks(mz, it, float(prec_arr[i]))
            items.append(dict(
                mz=pm, it=pi, prec=float(prec_arr[i]), adduct_ix=int(adix_arr[i]),
                ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                n_merged=min(nm, 8), mode=float(mode_arr[i]),
            ))
        return items

    # =========================================================================
    # PART 1: STRICT 5-DOMAIN BENCHMARK (D2_holdout ∩ Fold0_holdout)
    # =========================================================================
    domains = ("np", "nplib", "syn", "plusk", "twin")
    arms = [
        "Prod_AB_0.5F0", "D2_alone", "NX_f0_alone", "DreamsNX_alone",
        "Prod+1.0D2",
        "C0: z(Prod+1D2)+0.5z(NX_f0)",
        "z(Prod+1D2)+0.25z(DNX)",
        "z(Prod+1D2)+0.50z(DNX)",
        "z(Prod+1D2)+0.75z(DNX)",
        "z(Prod+1D2)+1.00z(DNX)",
        "z(Prod+1D2)+0.25z(NX)+0.50z(DNX)",
        "z(Prod+1D2)+0.35z(NX)+0.50z(DNX)",
        "z(Prod+1D2)+0.50z(NX)+0.50z(DNX)",
        "z(Prod+0.5D1+0.5D2)+0.50z(DNX)",
        "z(Prod+0.5D1+0.5D2)+0.35z(NX)+0.50z(DNX)",
    ]

    dom_rrs = {dom: {a: [] for a in arms} for dom in domains}
    all_rrs = {a: [] for a in arms}
    all_modes = []
    all_corrs_d2, all_corrs_nx = [], []

    for dom in domains:
        sub = sp_d2[(sp_d2["fold"] == dom) & (sp_d2["key"].astype(str).isin(f0_hold_keys))]
        if args.split == "dev80":
            sub = sub[~sub["key"].astype(str).map(is_sealed_key)]
        elif args.split == "sealed20":
            sub = sub[sub["key"].astype(str).map(is_sealed_key)]
        sub_sids = set(sub["sid"].values.astype(np.int64))
        mask = np.isin(sid_arr, list(sub_sids)) & (sid2pid[sid_arr] >= 0)
        groups = {}
        for idx in np.where(mask)[0]:
            groups.setdefault((int(sid_arr[idx]), int(mode_arr[idx])), []).append(int(idx))
        ent = [(groups[gk][:8], int(sid2pid[gk[0]]), int(gk[1])) for gk in sorted(groups)]
        items = items_of(ent)

        z_all, _ = bank.logits_el_each(items, bs=64)
        zAB = 0.5 * (z_all[0] + z_all[1])
        zD1, zF0 = z_all[2], z_all[3]
        zProd = zAB + 0.5 * zF0

        # Compute immutable D2 logits + DreamsNX spec embeddings (for each ckpt) + NX_f0 emb
        zD2_l, eNX_l = [], []
        eDNX_per_m = [[] for _ in dnx_models]
        with torch.no_grad():
            for s in range(0, len(items), 64):
                inp = fpnet.collate(items[s : s + 64], "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zd2, _, emb_base = d2_base(*inp, return_emb=True)
                    _, _, enx = nx_model.spec(*inp)
                zD2_l.append(zd2.float().cpu().numpy())
                eNX_l.append(enx.cpu().numpy())
                for mi, (d2_m, ad, _) in enumerate(dnx_models):
                    if d2_m is d2_base:
                        eb = emb_base
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            _, _, eb = d2_m(*inp, return_emb=True)
                    se, _ = ad.encode_spec(eb)
                    eDNX_per_m[mi].append(se.cpu().numpy())
        zD2 = np.concatenate(zD2_l, 0)
        eNX = np.concatenate(eNX_l, 0)
        eDNX_list = [np.concatenate(l, 0) for l in eDNX_per_m]

        with torch.no_grad():
            for i, (_, pid, md) in enumerate(ent):
                m = pmass[pid]
                tol = m * 10e-6
                lo, hi = int(np.searchsorted(pmass, m - tol, "left")), int(np.searchsorted(pmass, m + tol, "right"))
                t = pid - lo
                F_gpu = fpnet.unpack_gpu(pfp[lo:hi], nbits)
                Z_st = torch.as_tensor(np.stack([zProd[i], zD1[i], zD2[i]], axis=1), device="cuda", dtype=torch.float32)
                S = (F_gpu @ Z_st).cpu().numpy()
                sProd, sD1, sD2 = S[:, 0], S[:, 1], S[:, 2]

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mnx = nx_model.mol(F_gpu)
                sNX = (mnx.float() @ torch.as_tensor(eNX[i], device="cuda", dtype=torch.float32)).cpu().numpy()

                # Average cosine across ckpts (multi-seed ensemble if >1 ckpt!)
                sDNX_acc = np.zeros(hi - lo, dtype=np.float64)
                for mi, (_, ad, _) in enumerate(dnx_models):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        mdnx = ad.encode_mol(F_gpu)
                    sDNX_acc += (mdnx.float() @ torch.as_tensor(eDNX_list[mi][i], device="cuda", dtype=torch.float32)).cpu().numpy()
                sDNX = sDNX_acc / len(dnx_models)

                if len(sD2) >= 5:
                    all_corrs_d2.append(float(np.corrcoef(sD2, sDNX)[0, 1]))
                    all_corrs_nx.append(float(np.corrcoef(sNX, sDNX)[0, 1]))

                zP1D2 = znorm(sProd + 1.0 * sD2)
                zPD1D2 = znorm(sProd + 0.5 * sD1 + 0.5 * sD2)
                zNX = znorm(sNX)
                zDNX = znorm(sDNX)

                smap = {
                    "Prod_AB_0.5F0": sProd,
                    "D2_alone": sD2,
                    "NX_f0_alone": sNX,
                    "DreamsNX_alone": sDNX,
                    "Prod+1.0D2": sProd + 1.0 * sD2,
                    "C0: z(Prod+1D2)+0.5z(NX_f0)": zP1D2 + 0.50 * zNX,
                    "z(Prod+1D2)+0.25z(DNX)": zP1D2 + 0.25 * zDNX,
                    "z(Prod+1D2)+0.50z(DNX)": zP1D2 + 0.50 * zDNX,
                    "z(Prod+1D2)+0.75z(DNX)": zP1D2 + 0.75 * zDNX,
                    "z(Prod+1D2)+1.00z(DNX)": zP1D2 + 1.00 * zDNX,
                    "z(Prod+1D2)+0.25z(NX)+0.50z(DNX)": zP1D2 + 0.25 * zNX + 0.50 * zDNX,
                    "z(Prod+1D2)+0.35z(NX)+0.50z(DNX)": zP1D2 + 0.35 * zNX + 0.50 * zDNX,
                    "z(Prod+1D2)+0.50z(NX)+0.50z(DNX)": zP1D2 + 0.50 * zNX + 0.50 * zDNX,
                    "z(Prod+0.5D1+0.5D2)+0.50z(DNX)": zPD1D2 + 0.50 * zDNX,
                    "z(Prod+0.5D1+0.5D2)+0.35z(NX)+0.50z(DNX)": zPD1D2 + 0.35 * zNX + 0.50 * zDNX,
                }
                all_modes.append(md)
                for a, sc in smap.items():
                    rk = int((sc > sc[t]).sum()) + 1
                    rr = 1.0 / rk if rk <= 25 else 0.0
                    dom_rrs[dom][a].append(rr)
                    all_rrs[a].append(rr)

    all_modes_arr = np.asarray(all_modes)
    c0_all = np.asarray(all_rrs["C0: z(Prod+1D2)+0.5z(NX_f0)"])
    d2p_all = np.asarray(all_rrs["Prod+1.0D2"])

    print(f"\n=== 5-DOMAIN STRICT UNSEEN ({args.split}, N_total={len(all_modes_arr)}) ===", flush=True)
    print(f"  Median within-window corr(D2, DreamsNX)={np.nanmedian(all_corrs_d2):.4f}  corr(NX_f0, DreamsNX)={np.nanmedian(all_corrs_nx):.4f}", flush=True)
    hdr = f"  {'Arm':42s} | {'np':>6s} {'nplib':>6s} {'syn':>6s} {'plusk':>6s} {'twin':>6s} | {'W_ALL':>6s} {'MACRO':>6s} | {'ΔvsC0':>7s} {'P>0':>5s} | {'posΔ':>6s} {'negΔ':>6s}"
    print(hdr, flush=True)
    print("  " + "-" * (len(hdr) - 2), flush=True)

    rep5 = {
        "split": args.split,
        "n_total": int(len(all_modes_arr)),
        "n_by_dom": {d: len(dom_rrs[d][arms[0]]) for d in domains},
        "corr_d2_dnx": round(float(np.nanmedian(all_corrs_d2)), 4),
        "corr_nx_dnx": round(float(np.nanmedian(all_corrs_nx)), 4),
        "arms": {},
    }
    for a in arms:
        arr = np.asarray(all_rrs[a])
        pb = paired_boot(arr, c0_all)
        pb_d2 = paired_boot(arr, d2p_all)
        dm_means = {d: float(np.mean(dom_rrs[d][a])) for d in domains}
        macro = float(np.mean(list(dm_means.values())))
        pos_d = float((arr - c0_all)[all_modes_arr > 0].mean())
        neg_d = float((arr - c0_all)[all_modes_arr < 0].mean())
        rep5["arms"][a] = dict(
            domains={d: round(v, 5) for d, v in dm_means.items()},
            weighted_all=round(float(arr.mean()), 5),
            macro=round(macro, 5),
            vs_C0=pb,
            vs_Prod1D2=pb_d2,
            pos_delta_vs_C0=round(pos_d, 5),
            neg_delta_vs_C0=round(neg_d, 5),
        )
        print(
            f"  {a:42s} | {dm_means['np']:.4f} {dm_means['nplib']:.4f} {dm_means['syn']:.4f} {dm_means['plusk']:.4f} {dm_means['twin']:.4f} "
            f"| {arr.mean():.4f} {macro:.4f} | {pb['delta']:+.4f} {pb['p_gt0']:.3f} | {pos_d:+.4f} {neg_d:+.4f}",
            flush=True,
        )

    # =========================================================================
    # PART 2: NP250 TOP-100 WITH S16b DUAL-FIORA (PureMS2, TruthPop0, RealPop, Low-Pop Gated!)
    # =========================================================================
    rep_np100 = {}
    if not args.skip_np100:
        print("\n=== NP250 TOP-100 WITH S16b DUAL-FIORA + DreamsNX (Continuous & Low-Pop Gated) ===", flush=True)
        np100 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
        l_ref = np.load(BENCH / "panel_logits.npz", allow_pickle=True)
        pkeys = [str(k) for k in l_ref["keys"]]
        mol_to_idx = {k: i for i, k in enumerate(pkeys)}

        # Extract DreamsNX embeddings on Panel250 merged polarity views (same as panel250_logits_D2_NX.npz)
        tr = pd.read_parquet(
            ROOT / "input/train.parquet",
            columns=["ingest_lib", "normalized_smiles", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        )
        tr_np = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()
        s2k_np = {s: chem.score_key(s) for s in tr_np["normalized_smiles"].unique()}
        tr_np["key"] = tr_np["normalized_smiles"].map(s2k_np)
        tr_by_k = {k: g for k, g in tr_np.groupby("key", sort=False)}

        items_m, mol_idx_m = [], []
        for m_i, mol in enumerate(pkeys):
            g = tr_by_k[mol].head(16)
            specs = []
            for r in g.itertuples(index=False):
                ce = r.collision_energy_ev
                ce_arr_r = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
                ce_arr_r = ce_arr_r[np.isfinite(ce_arr_r)]
                specs.append(dict(
                    mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                    mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                    ce=float(ce_arr_r.mean()) if len(ce_arr_r) else np.nan, ce_n=int(len(ce_arr_r)) if len(ce_arr_r) else 1,
                ))
            for md in (1, -1):
                grp = [s for s in specs if s["mode"] == md]
                if not grp:
                    continue
                mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
                prec = float(np.median([s["prec"] for s in grp]))
                pm, pi = fpnet.prep_peaks(mm, ii, prec)
                ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
                ads = [s["adduct"] for s in grp]
                ad_top = max(set(ads), key=ads.count)
                items_m.append(dict(
                    mz=pm, it=pi, prec=prec, adduct_ix=int(chem.adduct_index(ad_top)),
                    ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                    n_merged=min(sum(max(1, int(s["ce_n"])) for s in grp), 8), mode=float(md),
                ))
                mol_idx_m.append(m_i)

        # Compute D2 logits & DreamsNX spec embeddings
        l_d2 = np.load(OUT_DIR / "panel250_logits_D2_NX.npz", allow_pickle=True)
        Z_D2 = l_d2["Z_D2"].astype(np.float32)

        eDNX_m = [[] for _ in dnx_models]
        with torch.no_grad():
            for s in range(0, len(items_m), 64):
                inp = fpnet.collate(items_m[s : s + 64], "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, emb_base = d2_base(*inp, return_emb=True)
                for mi, (d2_m, ad, _) in enumerate(dnx_models):
                    if d2_m is d2_base:
                        eb = emb_base
                    else:
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            _, _, eb = d2_m(*inp, return_emb=True)
                    se, _ = ad.encode_spec(eb)
                    eDNX_m[mi].append(se.cpu().numpy())
        eDNX_m = [np.concatenate(l, 0) for l in eDNX_m]

        # Unique smiles FPs
        uniq_smis = np100["smiles"].astype(str).unique().tolist()
        smi2u = {s: i for i, s in enumerate(uniq_smis)}
        fps_u = np.zeros((len(uniq_smis), nbits), np.float32)
        for i, s in enumerate(uniq_smis):
            fp = chem.raw_fingerprint(s)
            if fp is not None:
                fps_u[i] = fp[bits].astype(np.float32)

        mol_embs_u = []
        with torch.no_grad():
            for mi, (_, ad, _) in enumerate(dnx_models):
                me = np.zeros((len(uniq_smis), 512), np.float32)
                for s in range(0, len(uniq_smis), 1024):
                    b = torch.as_tensor(fps_u[s : s + 1024], device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        me[s : s + 1024] = ad.encode_mol(b).cpu().numpy()
                mol_embs_u.append(me)

        e_by_mol = [{} for _ in dnx_models]
        for mi in range(len(dnx_models)):
            for gi, m_i in enumerate(mol_idx_m):
                e_by_mol[mi].setdefault(pkeys[int(m_i)], []).append(eDNX_m[mi][gi])
            e_by_mol[mi] = {k: np.stack(v, 0) for k, v in e_by_mol[mi].items()}

        d2_100 = np.zeros(len(np100), np.float32)
        dnx_100 = np.zeros(len(np100), np.float32)
        for m, g in np100.groupby("molecule_id", sort=False):
            idx = g.index.values
            ui = np.array([smi2u[s] for s in g["smiles"].astype(str).values])
            d2_100[idx] = fps_u[ui] @ Z_D2[mol_to_idx[str(m)]]
            sc_acc = np.zeros(len(ui), np.float64)
            for mi in range(len(dnx_models)):
                sc_acc += (mol_embs_u[mi][ui] @ e_by_mol[mi][str(m)].T).mean(1)
            dnx_100[idx] = (sc_acc / len(dnx_models)).astype(np.float32)

        np100["d2"] = d2_100
        np100["dnx"] = dnx_100
        if args.split == "dev80":
            np100 = np100[~np100["molecule_id"].astype(str).map(is_sealed_key)].copy()
        elif args.split == "sealed20":
            np100 = np100[np100["molecule_id"].astype(str).map(is_sealed_key)].copy()
        mols100 = sorted(np100["molecule_id"].unique())

        for reg in ("PureMS2", "TruthPop0_logsub", "RealPop_logsub"):
            print(f"\n  -- NP250 Top-100 Regime: {reg} (N={len(mols100)}, split={args.split}) --", flush=True)
            res_m = {}
            cfgs = [
                ("AB+1.0D2+FIORA (parent)",                 0.0,  1.0, 0.08, 0.0,  False),
                ("AB+0.5D1+0.5D2+FIORA (parent_d1d2)",      0.5,  0.5, 0.08, 0.0,  False),
                ("AB+1.0D2+FIORA + 0.15*z(DNX)",            0.0,  1.0, 0.08, 0.15, False),
                ("AB+1.0D2+FIORA + 0.25*z(DNX)",            0.0,  1.0, 0.08, 0.25, False),
                ("AB+1.0D2+FIORA + 0.40*z(DNX)",            0.0,  1.0, 0.08, 0.40, False),
                ("AB+1.0D2+FIORA + 0.25*z(DNX) [lowpop]",   0.0,  1.0, 0.08, 0.25, True),
                ("AB+0.5D1+0.5D2+FIORA + 0.25*z(DNX)",      0.5,  0.5, 0.08, 0.25, False),
                ("AB+0.5D1+0.5D2+FIORA + 0.25*z(DNX)[lp]",  0.5,  0.5, 0.08, 0.25, True),
            ]
            for cname, wD1, wD2, wF, wDNX, lowpop in cfgs:
                rrs = []
                for m, g in np100.groupby("molecule_id", sort=False):
                    raw = g["fpnet_AB"].values.astype(np.float64) + wD1 * g["dreams_fp_D"].values.astype(np.float64) + wD2 * g["d2"].values.astype(np.float64)
                    zf = znorm(raw)
                    pop = g["log_substances"].values.astype(np.float64) + g["np_flags"].values.astype(np.float64)
                    if reg == "PureMS2":
                        p_use = np.zeros_like(pop)
                    elif reg == "TruthPop0_logsub":
                        p_use = pop.copy()
                        p_use[g["is_truth"].values == 1] = 0.0
                    else:
                        p_use = pop
                    s = zf + 0.15 * p_use
                    fr = np.nan_to_num(g["fiora_fr_step"].values.astype(np.float64), nan=0.0)
                    cd = np.nan_to_num(g["fiora_cd_step"].values.astype(np.float64), nan=0.0)
                    s = s + (wF / 0.15) * (fr + cd)
                    if wDNX > 0:
                        zdnx = znorm(g["dnx"].values.astype(np.float64))
                        if lowpop:
                            top_idx = int(np.argmax(s))
                            top_pop = float(p_use[top_idx])
                            # Codex low-pop gate: 0.25 when top_pop < 5, 0.05 when high-pop
                            w_eff = wDNX if top_pop < 5.0 else 0.05
                        else:
                            w_eff = wDNX
                        s = s + w_eff * zdnx
                    o = np.argsort(-s, kind="stable")
                    pos = np.flatnonzero(g["is_truth"].values[o] == 1)
                    rrs.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0)
                res_m[cname] = np.array(rrs)

            parent_arr = res_m["AB+1.0D2+FIORA (parent)"]
            rdict = {}
            for cname, arr in res_m.items():
                pb = paired_boot(arr, parent_arr)
                rdict[cname] = pb
                print(
                    f"    {cname:<44s}: MRR={pb['mean_a']:.4f} (ΔvsParent={pb['delta']:+.4f} [{pb['ci95'][0]:+.4f},{pb['ci95'][1]:+.4f}] P={pb['p_gt0']:.3f} W/L={pb['w']}/{pb['l']})",
                    flush=True,
                )
            rep_np100[reg] = rdict

    out_path = OUT_DIR / f"{args.tag}_{args.split}_report.json"
    out_path.write_text(json.dumps({"strict_5domain": rep5, "np250_top100": rep_np100}, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
