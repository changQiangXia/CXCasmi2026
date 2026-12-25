#!/usr/bin/env python3
"""Strict Pure-timsTOF Domain & Low-Spectrum Stress Test on Zero-Leakage `Val1000` (`best_validation_model.pt` ONLY!).

Directly closes the domain/spectrum-count gap between local `Val1000` (mixed libraries, up to 8 spectra)
and Kaggle `test.parquet` (100% Enveda `timsTOF`, mean 3.03 spectra/mol, 30% single-spectrum):
  1. `timsTOF_All`:         ONLY `timsTOF` spectra from `train.parquet` fed identically to `v1`, `v80`, `long`, `S19-H1P`!
  2. `timsTOF_LowSpec3`:    At most 3 `timsTOF` spectra/molecule (exact match to `test.parquet` mean 3.03!).
  3. `timsTOF_SingleSpec1`: Exactly 1 `timsTOF` spectrum/molecule (simulates the 30% single-spectrum test subset,
                            where quality gating collapses to identity and ONLY the physics backbone works!).
  4. `timsTOF_NovelScaf`:   Pure `timsTOF` spectra + ZERO Bemis-Murcko scaffold overlap with `S19-H1P` training set!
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
from scipy.stats import spearmanr
from torch.nn import functional as F

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_s18a_val1000_realpop import scaffold_boot, znorm  # noqa: E402
from scripts.eval_s19_h1p_full import compute_fp_map, encode_fp_map, eval_group_metrics  # noqa: E402
from src.s19_h1p_model import (  # noqa: E402
    MULTI_FP_BITS,
    S19H1PModel,
    featurize_spectrum_s19,
    pool_molecule_spectra_quality,
)

V1_DIR = ROOT / "experiments/public-intel/spec_models/v1/casmi_spectrum_model_v1"
V80_DIR = ROOT / "experiments/public-intel/spec_models/v80/casmi_spectrum_model_ours_v80"
LONG_DIR = ROOT / "experiments/public-intel/long"
VAL1000_BASE = ROOT / "experiments/cv-v3/val1000_cache/val1000_sameformula_base.parquet"
CACHE_DIR = ROOT / "data/s19_h1p_cache"
CKPT_PATH = ROOT / "experiments/s19-h1p-v1/best_validation_model.pt"
OUT_JSON = ROOT / "experiments/s19-h1p-v1/eval_80k_timstof_stress.json"


def _scaf_chunk(smis: list[str]) -> set[str]:
    RDLogger.DisableLog("rdApp.*")
    out: set[str] = set()
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
        if sc:
            out.add(sc)
    return out


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda")
    sys.path.insert(0, str(V1_DIR))
    sys.path.insert(0, str(ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"))
    import features as sfeat
    import model as smod
    from casmi import chem

    base = pd.read_parquet(VAL1000_BASE)
    val_keys = set(base["key"].astype(str).unique())

    # 1. Load train.parquet rows matching Val1000 keys AND strictly filter to timsTOF ONLY!
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "normalized_smiles",
            "inchikey",
            "instrument_type",
            "ingest_lib",
            "precursor_mz",
            "adduct",
            "ionization_mode",
            "collision_energy_ev",
            "base_peak_intensity",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ],
    )
    is_tims = tr["instrument_type"].fillna("").astype(str).str.lower().str.contains("tims")
    tr_tims = tr[is_tims].copy()
    mol_v1 = pd.read_parquet(V1_DIR / "molecules.parquet", columns=["key", "smiles"])
    val_smis_hint = set(mol_v1[mol_v1["key"].astype(str).isin(val_keys)]["smiles"].astype(str))
    ik14 = tr_tims["inchikey"].fillna("").astype(str).str[:14]
    sub = tr_tims[ik14.isin(val_keys) | tr_tims["normalized_smiles"].astype(str).isin(val_smis_hint)].copy()
    s2k = {s: chem.score_key(s) for s in sub["normalized_smiles"].unique()}
    sub["key"] = sub["normalized_smiles"].map(s2k)
    sub = sub[sub["key"].isin(val_keys)].copy()

    # Group timsTOF spectra by molecule key
    tims_by_key = {str(k): g.reset_index(drop=True) for k, g in sub.groupby("key", sort=False)}
    kept_keys = sorted(set(base["key"].astype(str)) & set(tims_by_key.keys()))
    df = base[base["key"].astype(str).isin(kept_keys)].copy().reset_index(drop=True)
    spec_counts = [len(tims_by_key[k]) for k in kept_keys]
    print(
        f"[timsTOF Stress] Matched {len(kept_keys)}/{len(val_keys)} Val1000 mols with pure timsTOF spectra "
        f"(total={sum(spec_counts)} specs, mean={np.mean(spec_counts):.2f}, p50={np.median(spec_counts):.1f})",
        flush=True,
    )

    # 2. Identify Novel Scaffolds vs S19-H1P training set (zero scaffold overlap!)
    mol_s19 = pd.read_parquet(CACHE_DIR / "molecules.parquet")
    tr_smis = mol_s19.loc[mol_s19["split"] == "train", "smiles"].astype(str).tolist()
    train_scafs: set[str] = set()
    chunks = [tr_smis[i : i + 5000] for i in range(0, len(tr_smis), 5000)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        for scs in ex.map(_scaf_chunk, chunks):
            train_scafs.update(scs)

    grp_novel = {}
    for gid, g in df.groupby("group_id", sort=False):
        sc = str(g[g["label"] == 1]["scaf"].iloc[0])
        grp_novel[gid] = sc not in train_scafs
    df["is_novel_scaf"] = df["group_id"].map(grp_novel)
    n_nov = int(df.groupby("group_id")["is_novel_scaf"].first().sum())
    print(f"[timsTOF Stress] Novel scaffolds (zero train overlap): {n_nov}/{df['group_id'].nunique()} ({100*n_nov/df['group_id'].nunique():.1f}%)", flush=True)

    # 3. Load ALL 4 models strictly using best_validation_model.pt (ZERO refit leakage!)
    cfg_pub = json.loads((V1_DIR / "config.json").read_text(encoding="utf-8"))
    pub_models = {}
    for nm, d_dir in (("v1", V1_DIR), ("v80", V80_DIR), ("long", LONG_DIR)):
        m = smod.SpectrumCandidateModel(cfg_pub).to(device).eval()
        ck = torch.load(d_dir / "best_validation_model.pt", map_location=device, weights_only=True)
        m.load_state_dict(ck["state_dict"])
        pub_models[nm] = m

    ck19 = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    assert ck19.get("stage", "holdout") != "full_refit"
    cfg19 = ck19["cfg"]
    model19 = S19H1PModel(cfg19).to(device).eval()
    model19.load_state_dict(ck19["state_dict"])

    # Pre-encode all unique candidate SMILES from cached 4,263-bit Multi-FP (bits [:2048] == exact Morgan-2 2048-bit!)
    uniq_smis = sorted(df["smiles"].astype(str).unique().tolist())
    fp_cache = ROOT / "experiments/cv-v3/val1000_cache/val1000_multi_fp_4263.npz"
    z_c = np.load(fp_cache, allow_pickle=False)
    smis_c, pk_c = z_c["smiles"].tolist(), z_c["packed"]
    uniq_set = set(uniq_smis)
    h1p_fp_map = {str(s): pk_c[i] for i, s in enumerate(smis_c) if str(s) in uniq_set}
    miss = [s for s in uniq_smis if s not in h1p_fp_map]
    if miss:
        h1p_fp_map.update(compute_fp_map(miss))
    smi2ix, z_mol19_all, fp19_pk_all = encode_fp_map(model19, h1p_fp_map, device)

    # Reuse exact first 2048 bits (tautomer-canonical Morgan-2) for v1, v80, long -> 0.05s!
    pub_smis = uniq_smis
    pub_s2i = {s: i for i, s in enumerate(pub_smis)}
    pub_fp_mat = np.zeros((len(pub_smis), cfg_pub["fp_bits"]), dtype=np.float32)
    for i, s in enumerate(pub_smis):
        if s in h1p_fp_map:
            pub_fp_mat[i] = np.unpackbits(h1p_fp_map[s])[: cfg_pub["fp_bits"]].astype(np.float32)
    pub_zmol = {}
    with torch.inference_mode():
        for nm, m in pub_models.items():
            zs = []
            for st in range(0, len(pub_smis), 1024):
                ft = torch.from_numpy(pub_fp_mat[st : st + 1024]).to(device)
                zs.append(m.encode_molecules(ft).float().cpu().numpy())
            pub_zmol[nm] = np.concatenate(zs, axis=0)

    tau19 = float(cfg19.get("temperature", 0.07))
    fpw19 = float(cfg19.get("fp_score_weight", 2.0))
    tau_p = float(cfg_pub["temperature"])
    fpw_p = float(cfg_pub["fp_score_weight"])

    # 4. Evaluate across 3 exact spectrum budgets: All timsTOF (cap 8), LowSpec (<=3), SingleSpec (==1)
    report = {
        "n_timstof_mols": len(kept_keys),
        "n_novel_scaf_mols": n_nov,
        "regimes": {},
    }

    rng = np.random.default_rng(20261206)
    # Pre-shuffle deterministic spectrum order per molecule so <=3 and ==1 pick unbiased random timsTOF spectra!
    perm_by_key = {k: rng.permutation(len(tims_by_key[k])) for k in kept_keys}

    for regime_name, max_k in (("timsTOF_All_cap8", 8), ("timsTOF_LowSpec3", 3), ("timsTOF_SingleSpec1", 1)):
        sc_cols = {nm: np.full(len(df), -1e9, dtype=np.float64) for nm in ("v1", "v80", "long", "h1p_q", "h1p_u")}
        actual_specs = []
        with torch.inference_mode():
            for _, g in df.groupby("group_id", sort=False):
                k = str(g["key"].iloc[0])
                sg = tims_by_key[k].iloc[perm_by_key[k][:max_k]]
                actual_specs.append(len(sg))
                row_ix = g.index.to_numpy()
                c_smis = g["smiles"].astype(str).tolist()

                # Pub features (exact features.py)
                pub_recs = []
                s19_recs = []
                for r in sg.itertuples(index=False):
                    ce = r.collision_energy_ev
                    ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
                    ce_arr = ce_arr[np.isfinite(ce_arr)]
                    ce_v = float(ce_arr.mean()) if len(ce_arr) else None
                    try:
                        p_pk, p_n = sfeat.peaks(np.asarray(r.ms2_mzs, np.float32), np.asarray(r.ms2_normalized_intensities, np.float32), float(r.precursor_mz), cfg_pub["max_peaks"])
                        if p_n >= cfg_pub["min_peaks"]:
                            p_mt, p_ad = sfeat.metadata(float(r.precursor_mz), str(r.adduct or ""), str(r.ionization_mode or ""), ce_v)
                            pub_recs.append((p_pk, p_n, p_mt, p_ad))
                    except Exception:
                        pass
                    try:
                        x19, n19, m19_v, a19 = featurize_spectrum_s19(
                            r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz),
                            r.adduct, r.ionization_mode, r.collision_energy_ev, r.base_peak_intensity, max_peaks=96,
                        )
                        if n19 >= 3:
                            s19_recs.append((x19, n19, m19_v, a19))
                    except Exception:
                        pass

                p_ix = np.array([pub_s2i[s] for s in c_smis], dtype=np.int64)
                p_fp = pub_fp_mat[p_ix]
                if pub_recs:
                    px = torch.from_numpy(np.stack([v[0] for v in pub_recs])).to(device)
                    pl = torch.tensor([v[1] for v in pub_recs], device=device, dtype=torch.long)
                    pm = torch.from_numpy(np.stack([v[2] for v in pub_recs])).to(device)
                    pa = torch.tensor([v[3] for v in pub_recs], device=device, dtype=torch.long)
                    for nm, m in pub_models.items():
                        zs, ps = m.encode_spectra(px, pl, pm, pa)
                        zm = pub_zmol[nm][p_ix]
                        sc = (zm @ zs.mean(0).cpu().numpy()) / tau_p + fpw_p * (p_fp @ ps.mean(0).cpu().numpy()) / float(cfg_pub["fp_bits"])
                        sc_cols[nm][row_ix] = sc

                if s19_recs:
                    x_t = torch.from_numpy(np.stack([v[0] for v in s19_recs])).to(device, dtype=torch.float32)
                    ln_t = torch.tensor([v[1] for v in s19_recs], device=device, dtype=torch.long)
                    mt_t = torch.from_numpy(np.stack([v[2] for v in s19_recs])).to(device, dtype=torch.float32)
                    ad_t = torch.tensor([v[3] for v in s19_recs], device=device, dtype=torch.long)
                    z_s, fp_l, _, q_l = model19.encode_spectra_full(x_t, ln_t, mt_t, ad_t)
                    z_q, p_q, _ = pool_molecule_spectra_quality(z_s.float(), fp_l.float(), q_l.float())
                    z_u = F.normalize(z_s.float().mean(0), dim=-1)
                    p_u = fp_l.float().mean(0)
                    c_ix = [smi2ix.get(s, -1) for s in c_smis]
                    vpos = [j for j, ix in enumerate(c_ix) if ix >= 0]
                    if vpos:
                        v_ix = np.array([c_ix[j] for j in vpos], dtype=np.int64)
                        zm19 = z_mol19_all[v_ix]
                        fp19 = np.unpackbits(fp19_pk_all[v_ix], axis=1)[:, :MULTI_FP_BITS].astype(np.float32)
                        scq = (zm19 @ z_q.cpu().numpy()) / tau19 + fpw19 * (fp19 @ p_q.cpu().numpy()) / float(MULTI_FP_BITS)
                        scu = (zm19 @ z_u.cpu().numpy()) / tau19 + fpw19 * (fp19 @ p_u.cpu().numpy()) / float(MULTI_FP_BITS)
                        for j_v, sq, su in zip(vpos, scq, scu):
                            sc_cols["h1p_q"][row_ix[j_v]] = float(sq)
                            sc_cols["h1p_u"][row_ix[j_v]] = float(su)

        tmp = df[["group_id", "label", "pop", "scaf", "is_novel_scaf"]].copy()
        for nm, arr in sc_cols.items():
            tmp[nm] = arr
            zv = np.zeros(len(tmp), dtype=np.float64)
            for _, g in tmp.groupby("group_id", sort=False):
                zv[g.index.to_numpy()] = znorm(g[nm].to_numpy(dtype=np.float64))
            tmp[f"z_{nm}"] = zv
        tmp["s12b"] = 0.50 * tmp["z_v1"] + 0.50 * tmp["z_v80"]
        tmp["s18a"] = 0.65 * tmp["z_long"] + 0.35 * tmp["z_v80"]
        tmp["s19_35_50_15"] = 0.35 * tmp["z_long"] + 0.50 * tmp["z_h1p_q"] + 0.15 * tmp["z_v80"]

        sp_l = [spearmanr(g["h1p_q"], g["long"]).statistic for _, g in tmp.groupby("group_id", sort=False) if len(g) >= 4]
        sp_l = [float(x) for x in sp_l if np.isfinite(x)]

        reg_out = {"mean_specs": round(float(np.mean(actual_specs)), 2), "spearman_h1p_vs_long": round(float(np.median(sp_l)), 4), "slices": {}}
        print(f"\n=== REGIME: {regime_name} (mean_specs={reg_out['mean_specs']}, Spearman={reg_out['spearman_h1p_vs_long']}) ===", flush=True)
        for sl_name, sl_df in (("All_timsTOF", tmp), ("NovelScaf_timsTOF", tmp[tmp["is_novel_scaf"]].copy())):
            reg_out["slices"][sl_name] = {}
            for m_nm, mu in (("PureMS2", 0.0), ("RealPop_mu015", 0.15)):
                m12, _, scafs, _ = eval_group_metrics(sl_df, "s12b", pop_mu=mu)
                m18, _, _, _ = eval_group_metrics(sl_df, "s18a", pop_mu=mu)
                mlo, _, _, _ = eval_group_metrics(sl_df, "long", pop_mu=mu)
                mhq, _, _, _ = eval_group_metrics(sl_df, "h1p_q", pop_mu=mu)
                mhu, _, _, _ = eval_group_metrics(sl_df, "h1p_u", pop_mu=mu)
                m19, _, _, _ = eval_group_metrics(sl_df, "s19_35_50_15", pop_mu=mu)
                b_19_18 = scaffold_boot(m19 - m18, scafs)
                b_hq_lo = scaffold_boot(mhq - mlo, scafs)
                reg_out["slices"][sl_name][m_nm] = {
                    "n_mols": int(sl_df["group_id"].nunique()),
                    "s12b": round(float(m12.mean()), 5),
                    "long": round(float(mlo.mean()), 5),
                    "s18a": round(float(m18.mean()), 5),
                    "h1p_u": round(float(mhu.mean()), 5),
                    "h1p_q": round(float(mhq.mean()), 5),
                    "s19_35_50_15": round(float(m19.mean()), 5),
                    "h1p_vs_long": b_hq_lo,
                    "s19_vs_s18a": b_19_18,
                }
                print(
                    f"  [{sl_name:17s} | {m_nm:13s} N={sl_df['group_id'].nunique():3d}] "
                    f"S12b={m12.mean():.5f} long={mlo.mean():.5f} S18a={m18.mean():.5f} H1P_q={mhq.mean():.5f} S19={m19.mean():.5f} | "
                    f"S19-S18a={b_19_18['mean']:+.5f} {b_19_18['ci95']} P={b_19_18['p_gt0']:.4f} W/L={b_19_18['wins']}/{b_19_18['losses']}",
                    flush=True,
                )
        report["regimes"][regime_name] = reg_out

    report["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved pure-timsTOF stress test -> {OUT_JSON} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
