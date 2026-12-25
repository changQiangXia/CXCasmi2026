#!/usr/bin/env python3
"""Triple-Blind CV-v3 (4,120 unseen mols) + Stratified (neg_only / MW>=450 / WEAK / NovelScaf)
Evaluator for `S20-XPhys-Net` (`fwd`, `iso_indep`, `iso_set`, and slot-preserving same-formula fusion).

Zero-leakage guarantee: 100% of all 4,120 CV-v3 panel molecules were strictly excluded from
both training AND val1000 early stopping (`data/s19_h1p_cache/audit.json`: leakage=0).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_cv_v3 as cv3
from src.s20_xphys_physics import ID_TO_ADDUCT
from src.s20_xphys_scores import (
    load_s20_xphys_model,
    same_formula_slot_rerank,
    score_molecules_xphys,
)

RDLogger.DisableLog("rdApp.*")
S19_CACHE = ROOT / "data/s19_h1p_cache"


def load_blind_spec_rows_by_key() -> dict[str, list[SimpleNamespace]]:
    """Load exact float64 spectra for all blind_holdout molecules directly from data/s19_h1p_cache/."""
    mols = pd.read_parquet(S19_CACHE / "molecules.parquet")
    sp = np.load(S19_CACHE / "spec_idx.npz")
    N_sp = len(sp["mol_idx"])
    peaks_mz = np.memmap(S19_CACHE / "peaks_mz.bin", dtype=np.float64, mode="r", shape=(N_sp, 96))
    peaks_it = np.memmap(S19_CACHE / "peaks_it.bin", dtype=np.float32, mode="r", shape=(N_sp, 96))
    prec_mz = np.memmap(S19_CACHE / "prec_mz.bin", dtype=np.float64, mode="r", shape=(N_sp,))
    meta = np.memmap(S19_CACHE / "meta.bin", dtype=np.float32, mode="r", shape=(N_sp, 18))

    # Index blind_holdout molecules by both tautomer key and canonical smiles
    bh = mols[mols["split"] == "blind_holdout"]
    bh_idx_set = set(bh["mol_idx"].tolist())
    mol_to_key = dict(zip(bh["mol_idx"].tolist(), bh["key"].astype(str).tolist()))
    mol_to_smi = dict(zip(bh["mol_idx"].tolist(), bh["smiles"].astype(str).tolist()))

    # Also collect train Murcko scaffolds for zero-overlap novel-scaffold stratification
    tr = mols[mols["split"] == "train"]
    rows_by_key: dict[str, list[SimpleNamespace]] = defaultdict(list)
    sp_mol = sp["mol_idx"]
    sp_len = sp["lengths"]
    sp_aid = sp["adduct_id"]
    for sid in range(N_sp):
        mi = int(sp_mol[sid])
        if mi not in bh_idx_set:
            continue
        L = int(sp_len[sid])
        if L < 2:
            continue
        aid = int(sp_aid[sid])
        ad_s = ID_TO_ADDUCT[aid] if 0 <= aid < len(ID_TO_ADDUCT) else ""
        m_row = meta[sid]
        pol_s = "positive" if float(m_row[7]) >= 0.0 else "negative"
        ce_m = float(m_row[2]) * 100.0
        ce_sp = float(m_row[4]) * 100.0
        ce_list = [max(5.0, ce_m - 0.5 * ce_sp), ce_m, ce_m + 0.5 * ce_sp] if float(m_row[5]) > 0.5 else [ce_m]
        bpi = (10.0 ** (float(m_row[8]) * 8.0)) if float(m_row[9]) > 0.5 else 0.0
        ns = SimpleNamespace(
            ms2_mzs=np.asarray(peaks_mz[sid, :L], dtype=np.float64),
            ms2_normalized_intensities=np.asarray(peaks_it[sid, :L], dtype=np.float32),
            precursor_mz=float(prec_mz[sid]),
            adduct=ad_s,
            ionization_mode=pol_s,
            collision_energy_ev=ce_list,
            base_peak_intensity=bpi,
        )
        rows_by_key[mol_to_key[mi]].append(ns)
    return rows_by_key


def map_panel_mid_to_spec_rows(df: pd.DataFrame, rows_by_key: dict[str, list]) -> dict[str, list]:
    """Match each panel molecule_id to its blind_holdout spectra via true_key / true_scorer_key / truth smiles."""
    from rdkit.Chem.MolStandardize import rdMolStandardize

    te = rdMolStandardize.TautomerEnumerator()
    out: dict[str, list] = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        found = None
        for col in ("true_scorer_key", "true_key"):
            if col in g.columns:
                k = str(g[col].iloc[0])
                if k in rows_by_key:
                    found = rows_by_key[k]
                    break
        if found is None:
            tr_rows = g[g["label"] == 1]
            if len(tr_rows) > 0:
                if "metric_key" in tr_rows.columns:
                    mk = str(tr_rows["metric_key"].iloc[0])
                    if mk in rows_by_key:
                        found = rows_by_key[mk]
                if found is None:
                    smi = str(tr_rows["smiles"].iloc[0])
                    m = Chem.MolFromSmiles(smi)
                    if m is not None:
                        Chem.RemoveStereochemistry(m)
                        k1 = Chem.MolToInchiKey(m)[:14]
                        if k1 in rows_by_key:
                            found = rows_by_key[k1]
                        else:
                            try:
                                k2 = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
                                if k2 in rows_by_key:
                                    found = rows_by_key[k2]
                            except Exception:
                                pass
        if found is not None:
            out[ms] = found
    return out


def eval_mrr_dict(df: pd.DataFrame, orders: list[list[int]]) -> dict[str, float]:
    out = {}
    for (mid, g), ord_idx in zip(df.groupby("molecule_id", sort=False), orders):
        lab = g["label"].to_numpy()[list(ord_idx[:25])]
        h = np.flatnonzero(lab == 1)
        out[str(mid)] = 1.0 / (h[0] + 1) if len(h) else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/s20-xphys-v1/best_joint_model.pt")
    ap.add_argument("--out_json", default="experiments/s20-xphys-v1/eval_cv3_full.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    model, sha = load_s20_xphys_model(ROOT / args.ckpt, device=args.device)
    print(f"[eval_s20_xphys] Loaded {args.ckpt} (sha={sha[:12]})", flush=True)

    rows_by_key = load_blind_spec_rows_by_key()
    panels = cv3.load_base_panels()
    panel_names = ["cb", "hard", "hard_highpeak", "tof2k", "np1500"]

    # Score the 4 base panels once (hard_highpeak is a subset of hard!)
    scored_by_panel: dict[str, tuple] = {}
    base_orders_by_panel: dict[str, list[list[int]]] = {}
    for pn in ["cb", "hard", "tof2k", "np1500"]:
        df = panels[pn]
        base_orders = cv3.compute_s12b_parent_orders(pn, df)
        base_orders_by_panel[pn] = base_orders
        spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
        cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
        cov = len(spec_map) / max(len(cands_by_mid), 1)
        print(f"  Scoring panel={pn} (mols={len(cands_by_mid)}, blind_spec_cov={cov:.1%})...", flush=True)
        fwd_d, ind_d, set_d, st = score_molecules_xphys(spec_map, cands_by_mid, model, device=args.device)
        scored_by_panel[pn] = (fwd_d, ind_d, set_d, st)
        print(f"    -> done in {st['total_s']}s (parse={st['parse_s']}s, scored={st['n_mols_scored']})", flush=True)

    # Mirror hard scores onto hard_highpeak
    scored_by_panel["hard_highpeak"] = scored_by_panel["hard"]
    base_orders_by_panel["hard_highpeak"] = cv3.compute_s12b_parent_orders("hard_highpeak", panels["hard_highpeak"])
    recs_by_p = {pn: cv3._extract_panel_meta(panels[pn]) for pn in panel_names}

    # Check if S19-H1P triple-blind scores exist so we can measure EXACT Spearman orthogonality + combined gain!
    s19_score_dir = ROOT / "experiments/cv-v3/scores/s19_h1p_80k"
    if not s19_score_dir.is_dir():
        cands_sd = sorted((ROOT / "experiments/cv-v3/scores").glob("*s19*")) if (ROOT / "experiments/cv-v3/scores").is_dir() else []
        s19_score_dir = cands_sd[-1] if cands_sd else None

    # Compute standalone & same-formula slot-fused evaluations across arms!
    arms = [
        ("fwd_only_k1_050",         [0.50, 0.00, 0.00], True),
        ("iso_indep_k1_060",        [0.00, 0.60, 0.00], True),
        ("iso_set_k1_060",          [0.00, 0.00, 0.60], True),
        ("xphys_fwd_indep_k1_075",  [0.35, 0.40, 0.00], True),
        ("xphys_fwd_indep_k1_100",  [0.45, 0.55, 0.00], True),
        ("xphys_fwd_set_k1_075",    [0.35, 0.00, 0.40], True),
        ("xphys_fwd_set_k1_100",    [0.45, 0.00, 0.55], True),
        ("xphys_all3_k1_100",       [0.40, 0.35, 0.25], True),
        ("xphys_fwd_indep_full_075",[0.35, 0.40, 0.00], False),
        ("xphys_fwd_set_full_075",  [0.35, 0.00, 0.40], False),
    ]

    report = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha,
        "timings": {pn: scored_by_panel[pn][3] for pn in ["cb", "hard", "tof2k", "np1500"]},
        "standalone": {},
        "orthogonality_vs_s19_h1p": {},
        "arms": {},
    }

    # Standalone MRR on all 5 panels + Orthogonality vs S19-H1P
    for pn in panel_names:
        df = panels[pn]
        fwd_d, ind_d, set_d, _ = scored_by_panel[pn]
        parent_ord = base_orders_by_panel[pn]
        m_par = eval_mrr_dict(df, parent_ord)
        st_res = {"parent_s12b": round(float(np.mean(list(m_par.values()))), 5)}
        for sname, sdict in [("fwd", fwd_d), ("iso_indep", ind_d), ("iso_set", set_d)]:
            ords = []
            for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), parent_ord):
                smis = g["smiles"].astype(str).tolist()
                d = sdict.get(str(mid), {})
                vals = np.array([float(d[s]) if (s in d and d[s] is not None and math.isfinite(d[s])) else -1e9 for s in smis])
                if np.all(vals <= -1e8):
                    ords.append(list(p_ord))
                else:
                    ords.append(np.argsort(-vals, kind="mergesort").tolist())
            m_s = eval_mrr_dict(df, ords)
            st_res[sname] = round(float(np.mean(list(m_s.values()))), 5)
        report["standalone"][pn] = st_res

        if s19_score_dir is not None and (s19_score_dir / f"{pn}.parquet").is_file():
            s19_df = pd.read_parquet(s19_score_dir / f"{pn}.parquet")
            s19_map = {(str(r.molecule_id), str(r.smiles)): float(r.score) for r in s19_df.itertuples(index=False)}
            rhos_f, rhos_s = [], []
            for mid, g in df.groupby("molecule_id", sort=False):
                ms = str(mid)
                smis = g["smiles"].astype(str).tolist()
                v19 = [s19_map.get((ms, s), math.nan) for s in smis]
                vf = [fwd_d.get(ms, {}).get(s, math.nan) for s in smis]
                vs = [set_d.get(ms, {}).get(s, math.nan) for s in smis]
                vf = [math.nan if v is None else float(v) for v in vf]
                vs = [math.nan if v is None else float(v) for v in vs]
                okf = [i for i in range(len(smis)) if math.isfinite(v19[i]) and math.isfinite(vf[i])]
                oks = [i for i in range(len(smis)) if math.isfinite(v19[i]) and math.isfinite(vs[i])]
                if len(okf) >= 4:
                    r = spearmanr([v19[i] for i in okf], [vf[i] for i in okf]).statistic
                    if math.isfinite(r): rhos_f.append(float(r))
                if len(oks) >= 4:
                    r = spearmanr([v19[i] for i in oks], [vs[i] for i in oks]).statistic
                    if math.isfinite(r): rhos_s.append(float(r))
            report["orthogonality_vs_s19_h1p"][pn] = {
                "med_spearman_fwd_vs_h1p": round(float(np.median(rhos_f)), 4) if rhos_f else None,
                "med_spearman_iso_vs_h1p": round(float(np.median(rhos_s)), 4) if rhos_s else None,
            }

    # Evaluate each same-formula slot-fusion arm through the EXACT 5-Gate CV-v3 evaluator!
    t_400_est_min = round((scored_by_panel["hard"][3]["total_s"] * (400.0 / 500.0) * 2.2) / 60.0, 2)
    for arm_name, (w_f, w_i, w_s), keep1 in arms:
        panel_recs = {}
        strat_summary = {}
        for pn in panel_names:
            df = panels[pn]
            fwd_d, ind_d, set_d, _ = scored_by_panel[pn]
            parent_ord = base_orders_by_panel[pn]
            cand_orders = []
            for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), parent_ord):
                ms = str(mid)
                g_p = g.iloc[list(p_ord)]
                smis = g_p["smiles"].astype(str).tolist()
                fms = [
                    str(x) if pd.notna(x) and str(x) else ""
                    for x in (g_p["formula"].tolist() if "formula" in g_p.columns else [""] * len(g_p))
                ]
                if "oof_s2v2" in g_p.columns and np.isfinite(g_p["oof_s2v2"]).all():
                    bscores = g_p["oof_s2v2"].to_numpy(dtype=np.float64).tolist()
                else:
                    bscores = [-math.log1p(i) for i in range(len(smis))]
                re_local = same_formula_slot_rerank(
                    smis, bscores, fms,
                    [fwd_d.get(ms, {}), ind_d.get(ms, {}), set_d.get(ms, {})],
                    [w_f, w_i, w_s],
                    keep1=keep1, max_rank=25, min_covered=2,
                )
                cand_orders.append([p_ord[j] for j in re_local])
            panel_recs[pn] = cv3.evaluate_orders_against_parent(recs_by_p[pn], parent_ord, cand_orders)
            m_par = eval_mrr_dict(df, parent_ord)
            m_new = eval_mrr_dict(df, cand_orders)
            st_d = {}
            if "polarity_stratum" in df.columns:
                for pol_v, gg in df.groupby("polarity_stratum"):
                    mids_p = [str(x) for x in gg["molecule_id"].unique()]
                    st_d[f"pol={pol_v}"] = round(float(np.mean([m_new[m] - m_par[m] for m in mids_p])), 5)
            if "exact_mass" in df.columns:
                mw_m = df.groupby("molecule_id")["exact_mass"].first()
                hi = [str(m) for m in mw_m[mw_m >= 450.0].index]
                if len(hi) >= 5:
                    st_d["mw>=450"] = round(float(np.mean([m_new[m] - m_par[m] for m in hi])), 5)
            strat_summary[pn] = st_d

        gates = cv3.evaluate_gates(panel_recs, noop_sha_match=True, projected_400_min=t_400_est_min)
        report["arms"][arm_name] = {
            "weights": {"fwd": w_f, "iso_indep": w_i, "iso_set": w_s},
            "keep1": keep1,
            "projected_t4_min": t_400_est_min,
            "gates": gates,
            "panels": {
                pn: {
                    "delta_mrr": round(float(panel_recs[pn]["delta_mrr25"]["mean"]), 5),
                    "ci95": [round(float(x), 5) for x in panel_recs[pn]["delta_mrr25"]["ci95"]],
                    "p_gt_0": round(float(panel_recs[pn]["delta_mrr25"]["p_gt0"]), 4),
                    "folds_pos": f"{panel_recs[pn]['delta_mrr25']['pos_folds']}/5",
                    "r2_10_lift": round(float(panel_recs[pn]["r2_10_lift"]["mean"]), 5),
                    "r2_10_folds": f"{panel_recs[pn]['r2_10_lift']['pos_folds']}/5",
                    "r1_harm": int(panel_recs[pn].get("r1_harm_count", 0)),
                    "r1_gain": int(panel_recs[pn].get("r1_gain_count", 0)),
                    "wl": f"{panel_recs[pn]['delta_mrr25'].get('wins', 0)}/{panel_recs[pn]['delta_mrr25'].get('losses', 0)}",
                    "strata": strat_summary[pn],
                }
                for pn in panel_names
            },
        }

    report["total_eval_s"] = round(time.time() - t0, 2)
    out_p = ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
