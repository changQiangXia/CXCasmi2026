#!/usr/bin/env python3
"""Strict Zero-Leakage `S18a` (`0.65*long + 0.35*v80` vs `S12b`'s `0.50*v1 + 0.50*v80`) Audit
on the EXACT Shared Unseen `Val1000` Split (`n=933` same-formula groups, `n=202` in `Val1000 ∩ Fold0_hold`)
under BOTH `PureMS2` AND `RealPop` (`z(score) + 0.15 * (pool_lsid + pool_lpmid)`), PLUS `KEEP1` Ranks 2..10 & R1-harm!

Uses ONLY `best_validation_model.pt` (ZERO refit leakage!), true Bemis-Murcko scaffold-clustered
10,000 paired bootstrap (seed=20261206), and reports standalone + `RealPop` + `KEEP1` + `S18a` vs `S12b`!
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
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
F0_DIR = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
POP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-pubchem-popularity-prior"
V1_DIR = ROOT / "experiments/public-intel/spec_models/v1/casmi_spectrum_model_v1"
V80_DIR = ROOT / "experiments/public-intel/spec_models/v80/casmi_spectrum_model_ours_v80"
LONG_DIR = ROOT / "experiments/public-intel/long"
OUT_JSON = ROOT / "experiments/cv-v3/runs/s18a_val1000_realpop_audit.json"


def _fp_worker(args):
    smis, fp_bits, v1_dir = args
    if str(v1_dir) not in sys.path:
        sys.path.insert(0, str(v1_dir))
    import features as sfeat
    out = np.zeros((len(smis), fp_bits), np.float32)
    for i, s in enumerate(smis):
        try:
            out[i] = sfeat.structure(s, fp_bits)[-1]
        except Exception:
            pass
    return out


def znorm(x: np.ndarray) -> np.ndarray:
    s = float(np.std(x))
    return (x - float(np.mean(x))) / (s if s > 1e-9 else 1.0)


def scaf_of(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(str(smi))
        if m is None:
            return f"RAW:{smi}"
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        return sc if sc else f"ACYC:{Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)}"
    except Exception:
        return f"RAW:{smi}"


def scaffold_boot(deltas: np.ndarray, scafs: list[str], n_boot: int = 10000, seed: int = 20261206) -> dict:
    rng = np.random.default_rng(seed)
    cl_map: dict[str, list[int]] = {}
    for i, s in enumerate(scafs):
        cl_map.setdefault(s, []).append(i)
    cl_sums = np.array([deltas[idx].sum() for idx in cl_map.values()], dtype=np.float64)
    cl_cnts = np.array([len(idx) for idx in cl_map.values()], dtype=np.float64)
    n_cl = len(cl_sums)
    draw = rng.integers(0, n_cl, size=(n_boot, n_cl))
    bm = cl_sums[draw].sum(axis=1) / np.maximum(cl_cnts[draw].sum(axis=1), 1.0)
    return dict(
        mean=round(float(deltas.mean()), 5),
        ci95=[round(float(np.quantile(bm, 0.025)), 5), round(float(np.quantile(bm, 0.975)), 5)],
        p_gt0=round(float((bm > 0).mean()), 4),
        wins=int((deltas > 1e-12).sum()),
        losses=int((deltas < -1e-12).sum()),
        n_scaffolds=n_cl,
    )


def main() -> None:
    t0 = time.time()
    sys.path.insert(0, str(V1_DIR))
    sys.path.insert(0, str(V4CODE))
    import features as sfeat
    import model as smod
    from casmi import chem

    p1 = pd.read_csv(V1_DIR / "validation_predictions.csv")
    p80 = pd.read_csv(V80_DIR / "validation_predictions.csv")
    pl = pd.read_csv(LONG_DIR / "validation_predictions.csv")
    assert set(p1["key"]) == set(p80["key"]) == set(pl["key"])
    val_keys = set(p1["key"].astype(str))

    f0_sp = pd.read_parquet(F0_DIR / "split.parquet")
    f0_hold = set(f0_sp[f0_sp["fold"].isin(["hold", "np"])]["key"].astype(str))

    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=["normalized_smiles", "inchikey", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    mol_df = pd.read_parquet(V1_DIR / "molecules.parquet", columns=["key", "smiles"])
    val_smis_hint = set(mol_df[mol_df["key"].astype(str).isin(val_keys)]["smiles"].astype(str))
    ik14 = tr["inchikey"].fillna("").astype(str).str[:14]
    sub = tr[ik14.isin(val_keys) | tr["normalized_smiles"].astype(str).isin(val_smis_hint)].copy()
    s2k = {s: chem.score_key(s) for s in sub["normalized_smiles"].unique()}
    sub["key"] = sub["normalized_smiles"].map(s2k)
    sub = sub[sub["key"].isin(val_keys)].copy()

    # Load pool + EXACT production pool popularity prior (pool_lsid + pool_lpmid, mu=0.15)
    pm = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "formula"])
    pool_pop = np.load(POP_DIR / "pool_lsid.npy").astype(np.float64) + np.load(POP_DIR / "pool_lpmid.npy").astype(np.float64)
    assert len(pool_pop) == len(pm)
    pm["pop"] = pool_pop
    by_form = {
        str(f): (g["key"].astype(str).values, g["smiles"].astype(str).values, g["pop"].to_numpy(dtype=np.float64))
        for f, g in pm.groupby("formula", sort=False) if len(g) >= 2
    }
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
        ckeys, csmis, cpops = by_form[form]
        tpos = np.where(ckeys == k)[0]
        if len(tpos) == 0:
            continue
        ti = int(tpos[0])
        if len(ckeys) > 64:
            others = np.delete(np.arange(len(ckeys)), ti)
            pick = np.concatenate([[ti], rng.choice(others, 63, replace=False)])
            ckeys, csmis, cpops = ckeys[pick], csmis[pick], cpops[pick]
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
        groups.append(dict(
            key=k, in_f0=(k in f0_hold), ckeys=ckeys, csmis=csmis, cpops=cpops,
            t_idx=t_idx, scaf=scaf_of(csmis[t_idx]), recs=recs,
        ))

    all_smis = sorted({s for g in groups for s in g["csmis"]})
    s2i = {s: i for i, s in enumerate(all_smis)}
    n_workers = 10
    chunks = [all_smis[i::n_workers] for i in range(n_workers)]
    chunk_idx = [list(range(i, len(all_smis), n_workers)) for i in range(n_workers)]
    fps = np.zeros((len(all_smis), cfg["fp_bits"]), np.float32)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idxs, fp_c in zip(chunk_idx, ex.map(_fp_worker, [(c, cfg["fp_bits"], str(V1_DIR)) for c in chunks])):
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

        temp, fp_w, fp_b = float(cfg["temperature"]), float(cfg["fp_score_weight"]), float(cfg["fp_bits"])
        for gi, g in enumerate(groups):
            a, b = gslices[gi]
            ci = np.array([s2i[s] for s in g["csmis"]])
            cfp = fps[ci]
            for nm in models:
                z = spec_z[nm][a:b].mean(0)
                p = spec_p[nm][a:b].mean(0)
                me = mol_emb[nm][ci]
                scores[nm].append((me @ z) / temp + fp_w * (cfp @ p) / fp_b)

    # Save reusable Val1000 cache so S19-H1P can compare head-to-head on exact same groups!
    cache_dir = ROOT / "experiments/cv-v3/val1000_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows_cache = []
    for gi, g in enumerate(groups):
        for j in range(len(g["ckeys"])):
            rows_cache.append(dict(
                group_id=gi, key=g["key"], in_f0=g["in_f0"], cand_key=str(g["ckeys"][j]),
                smiles=str(g["csmis"][j]), pop=float(g["cpops"][j]), label=int(j == g["t_idx"]),
                scaf=g["scaf"], v1=float(scores["v1"][gi][j]), v80=float(scores["v80"][gi][j]), long=float(scores["long"][gi][j]),
            ))
    pd.DataFrame(rows_cache).to_parquet(cache_dir / "val1000_sameformula_base.parquet", index=False)

    # Evaluate S18a (0.65*long + 0.35*v80) vs S12b (0.50*v1 + 0.50*v80) under:
    #   1. PureMS2 (Full + KEEP1 R2..10)
    #   2. RealPop (z(neural) + 0.15*pop, Full + KEEP1 R2..10)
    out_rep = {"protocol": "Zero-leakage best_validation_model.pt on Val1000 (scaffold-clustered 10k bootstrap)", "regimes": {}}

    for subset_name, mask in [("Val1000_All", [True] * len(groups)), ("Val1000_Fold0Hold", [g["in_f0"] for g in groups])]:
        idxs = [i for i, m in enumerate(mask) if m]
        scafs = [groups[i]["scaf"] for i in idxs]
        out_rep["regimes"][subset_name] = {}
        print(f"\n================ {subset_name} (N={len(idxs)}, scaffolds={len(set(scafs))}) ================", flush=True)
        for pop_w, pop_lbl in [(0.0, "PureMS2"), (0.15, "RealPop_mu015")]:
            rr_p = np.zeros(len(idxs))
            rr_c_full = np.zeros(len(idxs))
            rr_c_keep1 = np.zeros(len(idxs))
            r210_p = np.zeros(len(idxs))
            r210_c_keep1 = np.zeros(len(idxs))
            r1_harm_full = np.zeros(len(idxs))
            r1_gain_full = np.zeros(len(idxs))

            for j, i in enumerate(idxs):
                s_s12b = 0.50 * znorm(scores["v1"][i]) + 0.50 * znorm(scores["v80"][i])
                s_s18a = 0.65 * znorm(scores["long"][i]) + 0.35 * znorm(scores["v80"][i])
                if pop_w > 0:
                    s_s12b = znorm(s_s12b) + pop_w * groups[i]["cpops"]
                    s_s18a = znorm(s_s18a) + pop_w * groups[i]["cpops"]
                ti = groups[i]["t_idx"]
                ord_p = list(np.argsort(-s_s12b, kind="stable"))
                ord_c = list(np.argsort(-s_s18a, kind="stable"))
                # KEEP1 version: lock ord_p[0], reorder rest by s_s18a
                rest = [x for x in ord_p[1:]]
                rest_sorted = sorted(rest, key=lambda idx_: -float(s_s18a[idx_]))
                ord_k1 = [ord_p[0]] + rest_sorted

                rp = ord_p.index(ti) + 1
                rc = ord_c.index(ti) + 1
                rk1 = ord_k1.index(ti) + 1
                rr_p[j] = (1.0 / rp) if rp <= 25 else 0.0
                rr_c_full[j] = (1.0 / rc) if rc <= 25 else 0.0
                rr_c_keep1[j] = (1.0 / rk1) if rk1 <= 25 else 0.0
                r210_p[j] = (1.0 / rp) if (2 <= rp <= 10) else 0.0
                r210_c_keep1[j] = (1.0 / rk1) if (2 <= rk1 <= 10) else 0.0
                if rp == 1 and rc > 1:
                    r1_harm_full[j] = 1.0
                if rp > 1 and rc == 1:
                    r1_gain_full[j] = 1.0

            b_full = scaffold_boot(rr_c_full - rr_p, scafs)
            b_k1 = scaffold_boot(rr_c_keep1 - rr_p, scafs)
            b_r210 = scaffold_boot(r210_c_keep1 - r210_p, scafs)
            rec = dict(
                s12b_mrr=round(float(rr_p.mean()), 5),
                s18a_full_mrr=round(float(rr_c_full.mean()), 5),
                s18a_full_delta=b_full,
                s18a_full_r1_gain_cnt=int(r1_gain_full.sum()),
                s18a_full_r1_harm_cnt=int(r1_harm_full.sum()),
                s18a_keep1_mrr=round(float(rr_c_keep1.mean()), 5),
                s18a_keep1_delta=b_k1,
                s18a_keep1_r2_10_lift=b_r210,
            )
            out_rep["regimes"][subset_name][pop_lbl] = rec
            print(
                f"  [{pop_lbl:13s}] S12b={rec['s12b_mrr']:.5f} -> S18a_Full={rec['s18a_full_mrr']:.5f} "
                f"(Δ={b_full['mean']:+.5f} {b_full['ci95']} P={b_full['p_gt0']:.4f} W/L={b_full['wins']}/{b_full['losses']} R1_g/h={rec['s18a_full_r1_gain_cnt']}/{rec['s18a_full_r1_harm_cnt']}) | "
                f"KEEP1 Δ={b_k1['mean']:+.5f} {b_k1['ci95']} P={b_k1['p_gt0']:.4f} R2-10={b_r210['mean']:+.5f}",
                flush=True,
            )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_rep, indent=2), encoding="utf-8")
    print(f"\nSaved S18a Val1000 RealPop+PureMS2 audit -> {OUT_JSON} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
