#!/usr/bin/env python3
"""Blind out-of-panel benchmark of batched FIORA-OS v1.0.0 on P_2K (timsTOF-2000, N=2000 Enveda molecules).

Saves per-(molecule_id, smiles) scores to `experiments/pretrained-wheels-bench/p2k_fiora_preds.parquet`
and evaluates:
  1. Standalone FIORA-OS MRR (overall, pos_only, dual, neg_only) + Spearman correlations.
  2. Incremental full-rank ensemble lift over {FRNet, DreaMS-v3/v4, phys_mass, FLARE-v1, FLARE-v2}.
  3. Blind Shadow-LB v2 3-State validation of S12b KEEP1 vs S15 (FLARE+FIORA KEEP1) vs
     pre-registered Scale-Invariant 3-Way Consensus R1 Gate (`fl>=0.30, fi>=0.30, rk<=3, argmax=1`).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
from scripts.eval_shadow_lb_calibration import _load_oof_into
from src.fiora_batched import MODES, _clean_spectrum, load_fiora_bundle, score_fiora_batched
from src.wave7_safe_residual import reorder_molecule_safe_residual

TOF_DIR = ROOT / "experiments/clean-eval-v3"
FL1_DIR = ROOT / "experiments/rawpeak-flare"
FL2_DIR = ROOT / "experiments/rawpeak-flare-v2-large"
W5_DIR = ROOT / "data/wave5_165m"
OUT_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def z_arr(v) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    m = np.isfinite(a)
    out = np.zeros(len(a), dtype=np.float64)
    if m.sum() < 2:
        return out
    s = float(np.std(a[m]))
    if s < 1e-6:
        return out
    out[m] = np.clip((a[m] - float(np.mean(a[m]))) / s, -3.0, 3.0)
    return out


def main() -> None:
    t0 = time.time()
    t2 = pd.read_parquet(TOF_DIR / "cohort_timstof2000.parquet")
    t2_fr = pd.read_parquet(TOF_DIR / "cohort_timstof2000_frnet_phys.parquet")
    t2["fr_score"] = t2_fr["fr_score"].to_numpy(dtype=np.float32)
    t2["phys"] = t2_fr["phys_mass_prior_mean"].to_numpy(dtype=np.float32)
    t2 = _load_oof_into(t2, FL1_DIR, "rawpeak_flare", "tof_scores")
    t2 = _load_oof_into(t2, FL2_DIR, "rawpeak_flare_v2", "tof_scores")

    sp = pd.read_parquet(TOF_DIR / "cohort_timstof2000_spec_idx.parquet")
    peaks_mz = np.load(W5_DIR / "peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(W5_DIR / "peaks_int.npy", mmap_mode="r")
    peaks_len = np.load(W5_DIR / "peaks_len.npy", mmap_mode="r")

    specs_by_mid: dict[str, list] = {}
    for r in sp.itertuples(index=False):
        ad = str(r.adduct)
        if ad not in MODES:
            continue
        ev = float(r.ce_mean) if np.isfinite(r.ce_mean) else float("nan")
        if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
            continue
        si = int(r.spec_idx)
        pl = int(peaks_len[si])
        qmz, qit = _clean_spectrum(peaks_mz[si, :pl], peaks_int[si, :pl], float(r.precursor_mz))
        if len(qmz):
            specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, qmz, qit))

    cands_by_mid = {
        str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist()))
        for m, g in t2.groupby("molecule_id", sort=False)
    }
    print(f"[P_2K] Eligible mols with FIORA spectra: {len(specs_by_mid)}/{len(cands_by_mid)} | total pairs={len(t2)}", flush=True)

    bundle = load_fiora_bundle(
        ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1",
        OUT_DIR / "fiora_site",
        device="cuda",
    )
    scores, by_mode, stats = score_fiora_batched(
        bundle, specs_by_mid, cands_by_mid, batch_size=128, num_workers=8, log_prefix="[FIORA P_2K]"
    )

    fiora_all = np.full(len(t2), np.nan, dtype=np.float32)
    fiora_pos = np.full(len(t2), np.nan, dtype=np.float32)
    fiora_neg = np.full(len(t2), np.nan, dtype=np.float32)
    for i, (mid, smi) in enumerate(zip(t2["molecule_id"].astype(str), t2["smiles"].astype(str))):
        v = (scores.get(mid) or {}).get(smi)
        if v is not None and np.isfinite(float(v)):
            fiora_all[i] = float(v)
        bm = (by_mode.get(mid) or {}).get(smi) or {}
        if "[M+H]+" in bm and np.isfinite(bm["[M+H]+"]):
            fiora_pos[i] = float(bm["[M+H]+"])
        if "[M-H]-" in bm and np.isfinite(bm["[M-H]-"]):
            fiora_neg[i] = float(bm["[M-H]-"])

    out_df = t2[["molecule_id", "smiles", "label", "formula", "polarity_stratum"]].copy()
    out_df["fiora"] = fiora_all
    out_df["fiora_pos"] = fiora_pos
    out_df["fiora_neg"] = fiora_neg
    out_p = OUT_DIR / "p2k_fiora_preds.parquet"
    out_df.to_parquet(out_p, index=False)
    print(f"Saved -> {out_p} | finite all={np.isfinite(fiora_all).mean():.3f}, pos={np.isfinite(fiora_pos).mean():.3f}, neg={np.isfinite(fiora_neg).mean():.3f}", flush=True)

    t2["fiora"] = fiora_all

    # 1. Standalone MRR by polarity_stratum
    def eval_col(df_s, col):
        rrs = []
        for _, g in df_s.groupby("molecule_id", sort=False):
            g2 = g.sort_values(col, ascending=False, na_position="last", kind="mergesort")
            pos = np.where(g2["label"].to_numpy() == 1)[0]
            rrs.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
        return float(np.mean(rrs)), float(np.mean([r == 1.0 for r in rrs]))

    cov_mids = set(t2.loc[np.isfinite(t2["fiora"]), "molecule_id"])
    print(f"\n=== P_2K Standalone MRR (FIORA Covered N={len(cov_mids)}/2000) ===")
    for sname, mask in [
        ("ALL_COV", t2["molecule_id"].isin(cov_mids)),
        ("pos_only", t2["molecule_id"].isin(cov_mids) & (t2["polarity_stratum"] == "pos_only")),
        ("dual", t2["molecule_id"].isin(cov_mids) & (t2["polarity_stratum"].isin(["dual", "dual_mode"]))),
        ("neg_only", t2["molecule_id"].isin(cov_mids) & (t2["polarity_stratum"] == "neg_only")),
    ]:
        sub = t2[mask]
        nm = sub["molecule_id"].nunique()
        if nm == 0:
            continue
        mf, rf = eval_col(sub, "fiora")
        mfl2, rfl2 = eval_col(sub, "rawpeak_flare_v2")
        mfr, rfr = eval_col(sub, "fr_score")
        print(f"  {sname:10s} (N={nm:4d}): FIORA={mf:.5f}(R1={rf:.3f}) | FLAREv2={mfl2:.5f}(R1={rfl2:.3f}) | FRNet={mfr:.5f}(R1={rfr:.3f})")

    fin = t2[np.isfinite(t2["fiora"])]
    print("\n=== P_2K Spearman Correlations ===")
    for col in ["fr_score", "dreams_v34_cos", "rawpeak_flare", "rawpeak_flare_v2"]:
        print(f"  fiora vs {col:18s}: rho={spearmanr(fin['fiora'], fin[col], nan_policy='omit').statistic:+.4f}")

    # 2. Full-rank incremental ensemble lift on ALL 2000 mols
    print("\n=== P_2K Full-Rank Ensemble Lift (N=2000) ===")
    def eval_ens(name, fn, ref_rr=None):
        rrs, r1s = [], []
        by_pol: dict[str, list[float]] = {}
        for _, g in t2.groupby("molecule_id", sort=False):
            sc = fn(g)
            ord_i = np.argsort(-sc, kind="mergesort")
            pos = np.where(g["label"].to_numpy()[ord_i] == 1)[0]
            rr = 1.0 / (pos[0] + 1) if len(pos) else 0.0
            rrs.append(rr)
            r1s.append(int(rr == 1.0))
            by_pol.setdefault(str(g["polarity_stratum"].iloc[0]), []).append(rr)
        arr = np.asarray(rrs)
        if ref_rr is None:
            ref_rr = arr
        rng = np.random.default_rng(2026)
        bs = rng.choice(arr - ref_rr, size=(2000, len(arr)), replace=True).mean(axis=1)
        lo, hi_c = np.percentile(bs, [2.5, 97.5])
        ps = " | ".join(f"{k}:{np.mean(v):.4f}" for k, v in sorted(by_pol.items()))
        print(f"  {name:30s} | MRR={arr.mean():.5f} (d={arr.mean()-ref_rr.mean():+.5f}, CI=[{lo:+.5f},{hi_c:+.5f}], p>0={(bs>0).mean():.3f}) | R1={np.mean(r1s):.4f} | {ps}")
        return arr

    rr_inc = eval_ens("Incumbent (FR+Dr34+Phys)", lambda g: 0.45*z_arr(g["fr_score"]) + 0.35*z_arr(g["dreams_v34_cos"]) + 0.20*z_arr(g["phys"]))
    rr_s12f = eval_ens("+ FLARE v1/v2", lambda g: 0.30*z_arr(g["fr_score"]) + 0.20*z_arr(g["dreams_v34_cos"]) + 0.15*z_arr(g["phys"]) + 0.175*z_arr(g["rawpeak_flare"]) + 0.175*z_arr(g["rawpeak_flare_v2"]), rr_inc)
    eval_ens("+ FLARE + FIORA (w=0.18) vs Inc", lambda g: 0.24*z_arr(g["fr_score"]) + 0.16*z_arr(g["dreams_v34_cos"]) + 0.12*z_arr(g["phys"]) + 0.15*z_arr(g["rawpeak_flare"]) + 0.15*z_arr(g["rawpeak_flare_v2"]) + 0.18*z_arr(g["fiora"]), rr_inc)
    eval_ens("+ FLARE + FIORA (w=0.18) vs FL", lambda g: 0.24*z_arr(g["fr_score"]) + 0.16*z_arr(g["dreams_v34_cos"]) + 0.12*z_arr(g["phys"]) + 0.15*z_arr(g["rawpeak_flare"]) + 0.15*z_arr(g["rawpeak_flare_v2"]) + 0.18*z_arr(g["fiora"]), rr_s12f)

    # 3. Blind Shadow-LB v2 3-State Evaluation (S12b KEEP1 vs S15 KEEP1 vs Scale-Invariant 3-Way R1 Gate!)
    print("\n=== P_2K Blind 3-State Evaluation (44% R1 / 21% in-pool / 35% miss) ===")
    recs = []
    for mid, g in t2.groupby("molecule_id", sort=False):
        inc = 0.45*z_arr(g["fr_score"]) + 0.35*z_arr(g["dreams_v34_cos"]) + 0.20*z_arr(g["phys"])
        g = g.copy()
        g["inc"] = inc
        g = g.sort_values("inc", ascending=False, kind="mergesort").reset_index(drop=True)
        recs.append((mid, g))
    n_r1 = sum(int(g["label"].iloc[0] == 1) for _, g in recs)
    w_r1 = 0.44 / n_r1
    w_nr1 = 0.21 / (len(recs) - n_r1)

    def eval_pol(name, fn, ref_w=None):
        ws = []
        ng = nh = nf = 0
        hw = 0.0
        for mid, g in recs:
            smis = g["smiles"].tolist()
            lbl = dict(zip(smis, g["label"].astype(int).tolist()))
            b_r1 = lbl[smis[0]]
            w = w_r1 if b_r1 == 1 else w_nr1
            ord_s, fired = fn(g)
            nf += int(fired)
            ws.append(next((w / rk for rk, s in enumerate(ord_s[:25], 1) if lbl[s] == 1), 0.0))
            if lbl[ord_s[0]] > b_r1:
                ng += 1
            if lbl[ord_s[0]] < b_r1:
                nh += 1
                hw += w
        ws = np.asarray(ws)
        if ref_w is None:
            ref_w = ws
        rng = np.random.default_rng(2026)
        p_gt = float((rng.choice(ws - ref_w, size=(2000, len(ws)), replace=True).sum(axis=1) > 0).mean())
        print(f"  {name:34s} | 3St MRR={ws.sum():.5f} (d={(ws-ref_w).sum():+.5f}, p>0={p_gt:.3f}) | f={nf:3d} (+{ng:2d}/-{nh:2d}, harmW={hw:.4f})")
        return ws

    w_b = eval_pol("Base Incumbent", lambda g: (g["smiles"].tolist(), False))
    w_12 = eval_pol("S12b (FLARE-v1/v2 KEEP1)", lambda g: (reorder_molecule_safe_residual(g["smiles"].tolist(), g["rawpeak_flare"].to_numpy(), g["rawpeak_flare_v2"].to_numpy(), base_scores=g["inc"].to_numpy(), library_max=0.5, processed=True, mode="s12_s2base_flare", guard_tau=0.825, max_disp=2)[0], False), w_b)
    w_15 = eval_pol("S15-KEEP1 (FLARE+FIORA KEEP1)", lambda g: (reorder_molecule_safe_residual(g["smiles"].tolist(), g["rawpeak_flare"].to_numpy(), g["rawpeak_flare_v2"].to_numpy(), fr_scores=g["fiora"].to_numpy(), base_scores=g["inc"].to_numpy(), library_max=0.5, processed=True, mode="s13_pub0522_fr_flare", guard_tau=0.825, max_disp=2)[0], False), w_b)
    eval_pol("  [vs S12b] S15-KEEP1", lambda g: (reorder_molecule_safe_residual(g["smiles"].tolist(), g["rawpeak_flare"].to_numpy(), g["rawpeak_flare_v2"].to_numpy(), fr_scores=g["fiora"].to_numpy(), base_scores=g["inc"].to_numpy(), library_max=0.5, processed=True, mode="s13_pub0522_fr_flare", guard_tau=0.825, max_disp=2)[0], False), w_12)

    def make_y2(t_fl, t_fi, mrk):
        def _f(g):
            smis = g["smiles"].tolist()
            out, _ = reorder_molecule_safe_residual(smis, g["rawpeak_flare"].to_numpy(), g["rawpeak_flare_v2"].to_numpy(), fr_scores=g["fiora"].to_numpy(), base_scores=g["inc"].to_numpy(), library_max=0.5, processed=True, mode="s13_pub0522_fr_flare", guard_tau=0.825, max_disp=2)
            fio = g["fiora"].to_numpy()
            if not np.isfinite(fio[0]):
                return out, False
            zf1, zf2, zfi = z_arr(g["rawpeak_flare"]), z_arr(g["rawpeak_flare_v2"]), z_arr(fio)
            zf = 0.5 * zf1 + 0.5 * zf2
            k = min(mrk, len(smis))
            cands = []
            for idx in range(1, k):
                if str(g["formula"].iloc[idx]) != str(g["formula"].iloc[0]) or not np.isfinite(fio[idx]):
                    continue
                if (zf1[idx] - zf1[0] >= t_fl) and (zf2[idx] - zf2[0] >= t_fl) and (zfi[idx] - zfi[0] >= t_fi):
                    cands.append((zf[idx] + zfi[idx], idx))
            if not cands:
                return out, False
            bi = max(cands)[1]
            tfl = int(np.argmax(zf[1:k])) + 1
            tfi = int(np.argmax(np.where(np.isfinite(fio[1:k]), zfi[1:k], -99))) + 1
            if bi == tfl == tfi:
                c = smis[bi]
                return [c] + [x for x in out if x != c], True
            return out, False
        return _f

    for tfl, tfi, mrk in [(0.30, 0.30, 3), (0.40, 0.40, 3), (0.50, 0.50, 3), (0.50, 0.75, 4)]:
        eval_pol(f"Y2-Blind (fl>={tfl},fi>={tfi},rk<={mrk})", make_y2(tfl, tfi, mrk), w_b)

    print(f"Total P_2K elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
