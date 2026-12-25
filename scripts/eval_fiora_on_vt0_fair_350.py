"""Score 100% FAIR identical-precursor VT0 Top-50 (N=350) with S16a Dual-FIORA (Frozen + Cold-Decoy Seed-42)
and test BOTH:
  1. S16a Dual-FIORA (0.35/0.35) vs fair VT0 baseline (vt_s with REAL peaks!)
  2. fe_D (DreamsFP) + fpnet_f0 ON TOP OF S16a Dual-FIORA on fair VT0 Top-50 (K=40)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import MODES, _clean_spectrum, _decode_sim_spectrum, entropy_sim
from fiora_timstof_core import load_fiora_strict_for_training, set_pure_fp32_determinism
from scripts.eval_fiora_timstof_gates import (
    FIORA_ROOT,
    SITE_DIR,
    build_met_cache,
    predict_probs_map,
)

OUT_DIR = ROOT / "experiments/verify-dreamsfp"
CKPT_COLD = ROOT / "experiments/fiora-timstof/cold_decoy_seed42/best_fold1_state.pt"


def zscore(x: np.ndarray, bad: float = -5.0) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(x)
    out = np.full(len(x), bad, dtype=np.float64)
    if ok.sum() > 1:
        sd = float(x[ok].std())
        out[ok] = (x[ok] - float(x[ok].mean())) / (sd if sd > 1e-12 else 1.0)
    elif ok.sum() == 1:
        out[ok] = 0.0
    return out


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261206) -> dict:
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(1)
    return dict(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        delta=float(d.mean()),
        ci95=[float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))],
        p_gt0=float((bd > 0).mean()),
        wins=int((d > 1e-12).sum()),
        losses=int((d < -1e-12).sum()),
    )


def main():
    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_parquet(OUT_DIR / "vt0_fair_350_top50.parquet")
    sp = pd.read_parquet(OUT_DIR / "vt0_fair_350_specs.parquet")
    print(f"[VT0-FAIR-FIORA] Loaded {len(df):,} rows across {df['molecule_id'].nunique()} mols, {len(sp):,} specs", flush=True)

    b_fr = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=None)
    b_cd = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=str(device), state_pt=CKPT_COLD)

    specs_by_mid = {}
    for r in sp.itertuples(index=False):
        ad = str(r.adduct)
        if ad not in MODES:
            continue
        prec = float(r.precursor_mz)
        assert prec > 20.0, prec
        qmz, qit = _clean_spectrum(r.ms2_mzs, r.ms2_intensities, prec)
        if len(qmz) == 0:
            continue
        if int(r.has_ce) == 1 and np.isfinite(float(r.ce_ev)):
            steps = (round(float(r.ce_ev), 3),)
        else:
            steps = (20.0, 40.0, 60.0)
        specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, steps, qmz, qit))

    u_smis = df["smiles"].astype(str).unique().tolist()
    mcache = build_met_cache(u_smis, b_fr["params"], num_workers=8)
    jobs = set()
    for mid, g in df.groupby("molecule_id", sort=False):
        slist = specs_by_mid.get(str(mid), [])
        if not slist:
            continue
        conds = {(ad, c) for ad, steps, _, _ in slist for c in steps}
        for s in g["smiles"].astype(str).unique():
            if mcache.get(s) is not None:
                for ad, ce in conds:
                    jobs.add((s, ad, ce))
    jobs_list = sorted(jobs)
    print(f"[VT0-FAIR-FIORA] Running Frozen + Cold-Decoy FIORA on {len(jobs_list):,} jobs...", flush=True)
    p_fr = predict_probs_map(b_fr["model"], mcache, jobs_list, b_fr["Data"], b_fr["Batch"], str(device), batch_size=128)
    p_cd = predict_probs_map(b_cd["model"], mcache, jobs_list, b_cd["Data"], b_cd["Batch"], str(device), batch_size=128)

    def score_df(pmap):
        sim_c = {}
        out = np.full(len(df), np.nan, dtype=np.float64)
        for i, (mid, smi) in enumerate(zip(df["molecule_id"], df["smiles"])):
            slist = specs_by_mid.get(str(mid), [])
            ent = mcache.get(str(smi))
            if (not slist) or (ent is None):
                continue
            vs = []
            for ad, steps, qmz, qit in slist:
                ck = (str(smi), ad, steps)
                if ck not in sim_c:
                    pr = pmap[(str(smi), ad, steps[0])] if len(steps) == 1 else sum(pmap[(str(smi), ad, c)] for c in steps) / float(len(steps))
                    sim_c[ck] = _decode_sim_spectrum(ent, pr, ad)
                vs.append(entropy_sim(qmz, qit, *sim_c[ck]))
            out[i] = float(np.mean(vs))
        return out

    df["fiora_fr"] = score_df(p_fr)
    df["fiora_cd"] = score_df(p_cd)
    df.to_parquet(OUT_DIR / "vt0_fair_350_top50_fiora.parquet", index=False)

    # Evaluate EXACT production K=40 neural_rerank on fair VT0!
    mids = []
    mol_data = {}
    pc_list = []
    hc_list = []
    for mid, g in df.groupby("molecule_id", sort=False):
        g = g.sort_values("vt_rank", kind="stable").reset_index(drop=True)
        mids.append(str(mid))
        pc_list.append(int(g["truth_pc"].iloc[0]))
        hc_list.append(int(g["has_ce"].iloc[0]))
        mol_data[str(mid)] = dict(
            n=len(g),
            vt_s=g["vt_s"].values.astype(np.float64),
            fz_d=g["fz_d"].values.astype(np.float64),
            fz_f0=g["fz_f0"].values.astype(np.float64),
            f_fr=g["fiora_fr"].values.astype(np.float64),
            f_cd=g["fiora_cd"].values.astype(np.float64),
            is_truth=(g["is_truth"].values == 1),
        )
    pc_arr = np.array(pc_list)
    hc_arr = np.array(hc_list)

    def eval_cfg(w_fr, w_cd, w_d, w_f0, kn=40):
        rr25 = np.zeros(len(mids))
        rr8 = np.zeros(len(mids))
        rr4 = np.zeros(len(mids))
        r1 = np.zeros(len(mids))
        for i, m in enumerate(mids):
            d = mol_data[m]
            n = d["n"]
            k = min(kn, n)
            sc = np.arange(n, 0, -1, dtype=np.float64) - 1e6
            if k < 2:
                sc = d["vt_s"]
            else:
                comb = d["vt_s"][:k].copy()
                if w_fr: comb += w_fr * zscore(d["f_fr"][:k])
                if w_cd: comb += w_cd * zscore(d["f_cd"][:k])
                if w_d:  comb += w_d * zscore(d["fz_d"][:k])
                if w_f0: comb += w_f0 * zscore(d["fz_f0"][:k])
                sc[:k] = comb - comb.min() + 1.0
            o = np.argsort(-sc, kind="stable")
            pos = np.flatnonzero(d["is_truth"][o])
            if len(pos):
                rk = int(pos[0]) + 1
                if rk <= 25: rr25[i] = 1.0 / rk
                if rk <= 8:  rr8[i] = 1.0 / rk
                if rk <= 4:  rr4[i] = 1.0 / rk
                if rk == 1:  r1[i] = 1.0
        return dict(rr25=rr25, rr8=rr8, rr4=rr4, r1=r1)

    base = eval_cfg(0.0, 0.0, 0.0, 0.0)
    s16a = eval_cfg(0.35, 0.35, 0.0, 0.0)

    cfgs = [
        ("Fair_VT0_Base (Prod A+B+f0 + lp)", 0.0, 0.0, 0.0, 0.0, "base"),
        ("S16a Dual-FIORA (0.35/0.35)", 0.35, 0.35, 0.0, 0.0, "base"),
        ("Fair_VT0 + fe_D(0.35) only", 0.0, 0.0, 0.35, 0.0, "base"),
        ("Fair_VT0 + fe_D(0.50) only", 0.0, 0.0, 0.50, 0.0, "base"),
        ("S16a + fe_D(0.35)", 0.35, 0.35, 0.35, 0.0, "s16a"),
        ("S16a + fe_D(0.50)", 0.35, 0.35, 0.50, 0.0, "s16a"),
        ("S16a + fe_D(0.35) + f0(0.35)", 0.35, 0.35, 0.35, 0.35, "s16a"),
        ("S16a + fe_D(0.50) + f0(0.35)", 0.35, 0.35, 0.50, 0.35, "s16a"),
    ]
    print(f"\n=== 100% FAIR VT0 TOP-50 (K=40) DUAL-FIORA & DREAMSFP AUDIT (N={len(mids)}: pc0={(pc_arr==0).sum()}, pc1={(pc_arr==1).sum()}) ===")
    rep = []
    for nm, wfr, wcd, wd, wf0, ref_tag in cfgs:
        r = eval_cfg(wfr, wcd, wd, wf0)
        ref = base if ref_tag == "base" else s16a
        b_all = paired_boot(r["rr25"], ref["rr25"])
        b_pc0 = paired_boot(r["rr25"][pc_arr == 0], ref["rr25"][pc_arr == 0])
        b_pc1 = paired_boot(r["rr25"][pc_arr == 1], ref["rr25"][pc_arr == 1])
        b_rr8 = paired_boot(r["rr8"], ref["rr8"])
        rep.append(dict(name=nm, vs=ref_tag, all=b_all, pc0=b_pc0, pc1=b_pc1, rr8=b_rr8, r1=float(r["r1"].mean())))
        print(
            f"  {nm:<34s} (vs {ref_tag:<4s}) | MRR@25={b_all['mean_a']:.4f} ({b_all['delta']:+.4f} [{b_all['ci95'][0]:+.4f},{b_all['ci95'][1]:+.4f}] P>0={b_all['p_gt0']:.3f} W/L={b_all['wins']}/{b_all['losses']}) "
            f"| ΔMRR@8={b_rr8['delta']:+.4f} R@1={r['r1'].mean():.3f} | pc0={b_pc0['delta']:+.4f}(P={b_pc0['p_gt0']:.2f}) pc1={b_pc1['delta']:+.4f}(P={b_pc1['p_gt0']:.2f})"
        )

    with open(OUT_DIR / "vt0_fair_350_fiora_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
