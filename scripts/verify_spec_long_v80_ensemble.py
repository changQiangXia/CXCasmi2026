#!/usr/bin/env python3
"""Traceable, Strict Zero-Leakage Candidate-Level Benchmark of `sanpier/v1` vs `popwenman/v80` vs `ahmedberatozer/long`.

Uses ONLY `best_validation_model.pt` for all three checkpoints (never `final_model.pt` refits!) on their
EXACT shared unseen 1,000-molecule validation split (`validation_predictions.csv`, 944 same-formula groups
in pool, and 202 groups in the double-holdout `Val1000 ∩ Fold0_hold`). Uses 10-worker parallel RDKit
standardization (~25s total) and writes a permanent JSON report for audit traceability.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
F0_DIR = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
V1_DIR = ROOT / "experiments/public-intel/spec_models/v1/casmi_spectrum_model_v1"
V80_DIR = ROOT / "experiments/public-intel/spec_models/v80/casmi_spectrum_model_ours_v80"
LONG_DIR = ROOT / "experiments/public-intel/long"
OUT_JSON = ROOT / "experiments/verify-dreamsfp/spec_long_v80_v1_val1000_report.json"


def _fp_worker(args):
    smis, fp_bits, v1_dir = args
    if str(v1_dir) not in sys.path:
        sys.path.insert(0, str(v1_dir))
    import features as sfeat
    out = np.zeros((len(smis), fp_bits), np.float32)
    valid = np.ones(len(smis), bool)
    for i, s in enumerate(smis):
        try:
            out[i] = sfeat.structure(s, fp_bits)[-1]
        except Exception:
            valid[i] = False
    return out, valid


def znorm(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-9 else 1.0)


def main():
    t0 = time.time()
    sys.path.insert(0, str(V1_DIR))
    sys.path.insert(0, str(V4CODE))
    import features as sfeat
    import model as smod
    from casmi import chem

    p1 = pd.read_csv(V1_DIR / "validation_predictions.csv")
    p80 = pd.read_csv(V80_DIR / "validation_predictions.csv")
    pl = pd.read_csv(LONG_DIR / "validation_predictions.csv")
    assert set(p1["key"]) == set(p80["key"]) == set(pl["key"]), "Validation splits differ!"
    val_keys = set(p1["key"].astype(str))

    f0_sp = pd.read_parquet(F0_DIR / "split.parquet")
    f0_hold = set(f0_sp[f0_sp["fold"].isin(["hold", "np"])]["key"].astype(str))

    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=["normalized_smiles", "inchikey", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    # Fast exact pre-filter via inchikey14 + molecules.parquet, then exact chem.score_key on <2k SMILES (<1s!)
    mol_df = pd.read_parquet(V1_DIR / "molecules.parquet", columns=["key", "smiles"])
    val_smis_hint = set(mol_df[mol_df["key"].astype(str).isin(val_keys)]["smiles"].astype(str))
    ik14 = tr["inchikey"].fillna("").astype(str).str[:14]
    cand_mask = ik14.isin(val_keys) | tr["normalized_smiles"].astype(str).isin(val_smis_hint)
    sub = tr[cand_mask].copy()
    s2k = {s: chem.score_key(s) for s in sub["normalized_smiles"].unique()}
    sub["key"] = sub["normalized_smiles"].map(s2k)
    sub = sub[sub["key"].isin(val_keys)].copy()

    pm = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "formula"])
    by_form = {str(f): (g["key"].astype(str).values, g["smiles"].astype(str).values) for f, g in pm.groupby("formula", sort=False) if len(g) >= 2}
    k2form = dict(zip(pm["key"].astype(str), pm["formula"].astype(str)))

    cfg = json.loads((V1_DIR / "config.json").read_text())
    models = {}
    for nm, d in [("v1", V1_DIR), ("v80", V80_DIR), ("long", LONG_DIR)]:
        m = smod.SpectrumCandidateModel(cfg).to("cuda").eval()
        obj = torch.load(d / "best_validation_model.pt", map_location="cuda", weights_only=True)
        m.load_state_dict(obj["state_dict"])
        models[nm] = m

    rng = np.random.default_rng(20261206)
    groups = []
    for k, g in sub.groupby("key", sort=False):
        k = str(k)
        form = k2form.get(k)
        if form not in by_form:
            continue
        ckeys, csmis = by_form[form]
        tpos = np.where(ckeys == k)[0]
        if len(tpos) == 0:
            continue
        ti = int(tpos[0])
        if len(ckeys) > 64:
            others = np.delete(np.arange(len(ckeys)), ti)
            pick = np.concatenate([[ti], rng.choice(others, 63, replace=False)])
            ckeys, csmis = ckeys[pick], csmis[pick]
            t_idx = 0
        else:
            t_idx = ti
        recs = []
        for r in g.head(8).itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            ce_v = float(ce_arr.mean()) if len(ce_arr) else None
            p, n = sfeat.peaks(np.asarray(r.ms2_mzs, np.float32), np.asarray(r.ms2_normalized_intensities, np.float32), float(r.precursor_mz), cfg["max_peaks"])
            m_v, a_v = sfeat.metadata(float(r.precursor_mz), str(r.adduct), str(r.ionization_mode), ce_v)
            recs.append((p, n, m_v, a_v))
        groups.append(dict(key=k, in_f0=(k in f0_hold), ckeys=ckeys, csmis=csmis, t_idx=t_idx, recs=recs))

    all_smis = sorted({s for g in groups for s in g["csmis"]})
    s2i = {s: i for i, s in enumerate(all_smis)}
    print(f"Prepared {len(groups)} groups (in_f0={sum(g['in_f0'] for g in groups)}), encoding {len(all_smis):,} unique SMILES on 10 workers...", flush=True)

    # Parallel Morgan/structure FP extraction (~25s on 10 cores!)
    n_workers = 10
    chunks = [all_smis[i::n_workers] for i in range(n_workers)]
    chunk_idx = [list(range(i, len(all_smis), n_workers)) for i in range(n_workers)]
    fps = np.zeros((len(all_smis), cfg["fp_bits"]), np.float32)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idxs, (fp_c, _) in zip(chunk_idx, ex.map(_fp_worker, [(c, cfg["fp_bits"], str(V1_DIR)) for c in chunks])):
            fps[idxs] = fp_c

    scores = {nm: [] for nm in models}
    with torch.inference_mode():
        mol_emb = {}
        for nm, mdl in models.items():
            me = np.zeros((len(all_smis), cfg["embedding"]), np.float32)
            for s in range(0, len(all_smis), 1024):
                b = torch.as_tensor(fps[s : s + 1024], device="cuda", dtype=torch.float32)
                me[s : s + 1024] = mdl.encode_molecules(b).cpu().numpy()
            mol_emb[nm] = me

        all_recs = [r for g in groups for r in g["recs"]]
        gslices, pos = [], 0
        for g in groups:
            gslices.append((pos, pos + len(g["recs"])))
            pos += len(g["recs"])

        spec_z, spec_p = {nm: [] for nm in models}, {nm: [] for nm in models}
        for s in range(0, len(all_recs), 256):
            b = all_recs[s : s + 256]
            t0_p = torch.as_tensor(np.array([r[0] for r in b]), device="cuda", dtype=torch.float32)
            t1_n = torch.as_tensor(np.array([r[1] for r in b]), device="cuda", dtype=torch.long)
            t2_m = torch.as_tensor(np.array([r[2] for r in b]), device="cuda", dtype=torch.float32)
            t3_a = torch.as_tensor(np.array([r[3] for r in b]), device="cuda", dtype=torch.long)
            for nm, mdl in models.items():
                z, p = mdl.encode_spectra(t0_p, t1_n, t2_m, t3_a)
                spec_z[nm].append(z.cpu().numpy())
                spec_p[nm].append(p.cpu().numpy())
        for nm in models:
            spec_z[nm] = np.concatenate(spec_z[nm], 0)
            spec_p[nm] = np.concatenate(spec_p[nm], 0)

        temp = float(cfg["temperature"])
        fp_w = float(cfg["fp_score_weight"])
        fp_b = float(cfg["fp_bits"])
        for gi, g in enumerate(groups):
            a, b = gslices[gi]
            ci = np.array([s2i[s] for s in g["csmis"]])
            cfp = fps[ci]
            for nm in models:
                z = spec_z[nm][a:b].mean(0)
                p = spec_p[nm][a:b].mean(0)
                me = mol_emb[nm][ci]
                scores[nm].append((me @ z) / temp + fp_w * (cfp @ p) / fp_b)

    report = {
        "protocol": "best_validation_model.pt ONLY (zero refit leakage); exact shared 1,000-key split; same-formula pool up to 64 cands",
        "subsets": {},
    }

    def eval_subset(mask, label):
        idxs = [i for i, m in enumerate(mask) if m]
        c12 = [np.corrcoef(scores["v1"][i], scores["v80"][i])[0, 1] for i in idxs if np.std(scores["v1"][i]) > 1e-9 and np.std(scores["v80"][i]) > 1e-9]
        c23 = [np.corrcoef(scores["v80"][i], scores["long"][i])[0, 1] for i in idxs if np.std(scores["v80"][i]) > 1e-9 and np.std(scores["long"][i]) > 1e-9]
        c13 = [np.corrcoef(scores["v1"][i], scores["long"][i])[0, 1] for i in idxs if np.std(scores["v1"][i]) > 1e-9 and np.std(scores["long"][i]) > 1e-9]
        arms = [
            ("v1_alone",                     lambda i: znorm(scores["v1"][i])),
            ("v80_alone",                    lambda i: znorm(scores["v80"][i])),
            ("long_alone",                   lambda i: znorm(scores["long"][i])),
            ("s12b_current_050v1_050v80",    lambda i: 0.50 * znorm(scores["v1"][i]) + 0.50 * znorm(scores["v80"][i])),
            ("w10_050v80_050long",           lambda i: 0.50 * znorm(scores["v80"][i]) + 0.50 * znorm(scores["long"][i])),
            ("w10_035v80_065long",           lambda i: 0.35 * znorm(scores["v80"][i]) + 0.65 * znorm(scores["long"][i])),
            ("w10_020v1_040v80_040long",     lambda i: 0.20 * znorm(scores["v1"][i]) + 0.40 * znorm(scores["v80"][i]) + 0.40 * znorm(scores["long"][i])),
            ("w10_015v1_035v80_050long",     lambda i: 0.15 * znorm(scores["v1"][i]) + 0.35 * znorm(scores["v80"][i]) + 0.50 * znorm(scores["long"][i])),
        ]
        res_arms = {}
        rr_by_arm = {}
        t1_by_arm = {}
        for nm, fn in arms:
            rr, t1 = np.zeros(len(idxs)), np.zeros(len(idxs))
            for j, i in enumerate(idxs):
                ord_i = np.argsort(-fn(i), kind="stable")
                rk = int(np.where(ord_i == groups[i]["t_idx"])[0][0]) + 1
                rr[j] = (1.0 / rk) if rk <= 25 else 0.0
                t1[j] = 1.0 if rk == 1 else 0.0
            rr_by_arm[nm] = rr
            t1_by_arm[nm] = t1

        ref_rr = rr_by_arm["s12b_current_050v1_050v80"]
        rng_b = np.random.default_rng(42)
        print(f"\n=== {label} (N={len(idxs)}) | corr: (v1,v80)={np.nanmedian(c12):.4f}, (v80,long)={np.nanmedian(c23):.4f}, (v1,long)={np.nanmedian(c13):.4f} ===")
        for nm, _ in arms:
            rr, t1 = rr_by_arm[nm], t1_by_arm[nm]
            d = rr - ref_rr
            bd = d[rng_b.integers(0, len(d), (10000, len(d)))].mean(1)
            entry = dict(
                mrr=round(float(rr.mean()), 5),
                top1=round(float(t1.mean()), 5),
                delta_vs_s12b=round(float(d.mean()), 5),
                ci95=[round(float(np.quantile(bd, 0.025)), 5), round(float(np.quantile(bd, 0.975)), 5)],
                p_gt0=round(float((bd > 0).mean()), 4),
                w=int((d > 1e-12).sum()),
                l=int((d < -1e-12).sum()),
            )
            res_arms[nm] = entry
            print(f"  {nm:<28s}: MRR={entry['mrr']:.5f} Top1={entry['top1']:.4f} | vs S12b={entry['delta_vs_s12b']:+.5f} {entry['ci95']} P={entry['p_gt0']:.4f} W/L={entry['w']}/{entry['l']}")
        report["subsets"][label] = dict(
            n=len(idxs),
            med_corr=dict(v1_v80=round(float(np.nanmedian(c12)), 4), v80_long=round(float(np.nanmedian(c23)), 4), v1_long=round(float(np.nanmedian(c13)), 4)),
            arms=res_arms,
        )

    eval_subset([True] * len(groups), "Val1000_SameFormula")
    eval_subset([g["in_f0"] for g in groups], "Val1000_intersect_Fold0_hold")
    report["secs"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved traceable report -> {OUT_JSON} ({report['secs']}s)", flush=True)


if __name__ == "__main__":
    main()
