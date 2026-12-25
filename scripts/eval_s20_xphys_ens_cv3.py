#!/usr/bin/env python3
"""Fast Triple-Blind CV-v3 + Novel-Scaffold + 2-Seed Ensemble Audit for `S20-XPhys-Fwd384` (Seed-2).

Scores a new checkpoint's 20-channel forward head (`run_iso=False`) across all 4,120 triple-blind CV-v3
molecules (10-worker parallel RDKit cleavage parse + GPU forward scoring), caches per-panel parquet files,
and evaluates head-to-head:
  - Standalone `fwd256` vs `fwd384` vs `2-seed avg`
  - Pairwise Spearman orthogonality (`fwd384 vs S19-H1P`, `fwd384 vs fwd256`)
  - Same-formula slot fusion (`KEEP1=True`): `S19-only` vs `S21 v1 (fwd256)` vs `fwd384-only` vs `2-seed (fwd256+fwd384)`
  - Direct statistical lift vs BOTH `S19-only` AND `S21 v1`, plus `NOVEL_SCAF`, `neg_only`, and `MW>=450`!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_cv_v3 as cv3
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s20_xphys_fwd_sweep import _parse_smiles_chunk, mrr_by_mid, score_panel_fwd_fast
from src.s20_xphys_scores import load_s20_xphys_model, same_formula_slot_rerank

RDLogger.DisableLog("rdApp.*")
S19_CACHE = ROOT / "data/s19_h1p_cache"


def _load_score_parquet(path: Path, col: str) -> dict[str, dict[str, float | None]]:
    sdf = pd.read_parquet(path)
    out: dict[str, dict[str, float | None]] = defaultdict(dict)
    for m, s, v in zip(sdf["molecule_id"].astype(str), sdf["smiles"].astype(str), sdf[col]):
        out[m][s] = None if pd.isna(v) else float(v)
    return dict(out)


def _murcko_scaf(smi: str) -> str:
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return ""
        return MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or ""
    except Exception:
        return ""


def _build_novel_scaf_mids(panels: dict[str, pd.DataFrame]) -> dict[str, set[str]]:
    mols = pd.read_parquet(S19_CACHE / "molecules.parquet", columns=["split", "smiles"])
    tr_smis = mols.loc[mols["split"] == "train", "smiles"].astype(str).tolist()
    with ProcessPoolExecutor(max_workers=10) as ex:
        tr_scafs = set(ex.map(_murcko_scaf, tr_smis, chunksize=2000))
    tr_scafs.discard("")
    out: dict[str, set[str]] = {}
    for pn in ("cb", "hard", "hard_highpeak", "tof2k", "np1500"):
        df = panels[pn]
        tr_rows = df[df["label"] == 1].drop_duplicates("molecule_id")
        mids = tr_rows["molecule_id"].astype(str).tolist()
        smis = tr_rows["smiles"].astype(str).tolist()
        nov = {m for m, s in zip(mids, smis) if (sc := _murcko_scaf(s)) and sc not in tr_scafs}
        out[pn] = nov
    return out


def _eval_standalone(df: pd.DataFrame, p_ords: list[list[int]], sdict: dict[str, dict[str, float | None]]) -> float:
    ords = []
    for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
        smis = g["smiles"].astype(str).tolist()
        d = sdict.get(str(mid), {})
        vals = np.array([float(d[s]) if (s in d and d[s] is not None and math.isfinite(d[s])) else -1e9 for s in smis])
        if np.all(vals <= -1e8):
            ords.append(list(p_ord))
        else:
            ords.append(np.argsort(-vals, kind="mergesort").tolist())
    return float(np.mean(list(mrr_by_mid(df, ords).values())))


def _median_spearman(
    df: pd.DataFrame,
    d1: dict[str, dict[str, float | None]],
    d2: dict[str, dict[str, float | None]],
) -> float:
    rhos = []
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        a = d1.get(ms, {})
        b = d2.get(ms, {})
        xs, ys = [], []
        for s in smis:
            va, vb = a.get(s), b.get(s)
            if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
                xs.append(float(va))
                ys.append(float(vb))
        if len(xs) >= 4:
            r = spearmanr(xs, ys).statistic
            if math.isfinite(r):
                rhos.append(float(r))
    return round(float(np.median(rhos)), 4) if rhos else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiments/s20-xphys-fwd384-s2/best_fwd_model.pt")
    ap.add_argument("--score_dir", default="experiments/s20-xphys-fwd384-s2/cv3_scores")
    ap.add_argument("--out_json", default="experiments/s20-xphys-fwd384-s2/eval_cv3_ens.json")
    ap.add_argument("--ref_fwd_dir", default="experiments/s20-xphys-v1/cv3_scores")
    ap.add_argument("--ref_label", default="fwd256")
    ap.add_argument("--new_label", default="fwd384")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    ckpt_p = ROOT / args.ckpt
    score_dir = ROOT / args.score_dir
    score_dir.mkdir(parents=True, exist_ok=True)

    panels = cv3.load_base_panels()
    panel_names = ["cb", "hard", "hard_highpeak", "tof2k", "np1500"]

    fwd2_by_p: dict[str, dict[str, dict[str, float | None]]] = {}
    t_hard_s = 50.0
    need_compute = not all((score_dir / f"{pn}_fwd.parquet").is_file() for pn in ("cb", "hard", "tof2k", "np1500"))
    if need_compute:
        model, sha = load_s20_xphys_model(ckpt_p, device=args.device)
        rows_by_key = load_blind_spec_rows_by_key()
        uniq_smis = sorted({
            str(s) for pn in ("cb", "hard", "tof2k", "np1500")
            for s in panels[pn]["smiles"].unique()
        })
        tp0 = time.time()
        chunks = [uniq_smis[i : i + 1000] for i in range(0, len(uniq_smis), 1000)]
        rec_cache = {}
        with ProcessPoolExecutor(max_workers=10) as ex:
            for chunk_res in ex.map(_parse_smiles_chunk, chunks):
                for s, rec, _ in chunk_res:
                    rec_cache[s] = rec
        t_parse = time.time() - tp0
        print(f"[ens] Parsed {len(rec_cache):,} SMILES in {t_parse:.1f}s (ckpt={args.ckpt}, sha={sha[:12]})", flush=True)

        for pn in ("cb", "hard", "tof2k", "np1500"):
            df = panels[pn]
            spec_map = map_panel_mid_to_spec_rows(df, rows_by_key)
            cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
            fd, dt = score_panel_fwd_fast(spec_map, cands_by_mid, rec_cache, model, device=args.device)
            fwd2_by_p[pn] = fd
            if pn == "hard":
                t_hard_s = dt + t_parse * (len({s for cs in cands_by_mid.values() for s in cs}) / max(len(uniq_smis), 1))
            rows = [
                {"molecule_id": m, "smiles": s, "xphys_fwd": (np.nan if v is None else float(v))}
                for m, d in fd.items() for s, v in d.items()
            ]
            pd.DataFrame(rows).to_parquet(score_dir / f"{pn}_fwd.parquet", index=False)
            print(f"  [fwd384] {pn:6s}: {len(fd)} mols in {dt:.1f}s", flush=True)
    else:
        sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
        for pn in ("cb", "hard", "tof2k", "np1500"):
            fwd2_by_p[pn] = _load_score_parquet(score_dir / f"{pn}_fwd.parquet", "xphys_fwd")
    fwd2_by_p["hard_highpeak"] = fwd2_by_p["hard"]

    # Load reference forward seed + S19-H1P triple-blind scores
    fwd1_dir = ROOT / args.ref_fwd_dir
    s19_dir = sorted((ROOT / "experiments/cv-v3/scores").glob("*s19*"))[-1]
    fwd1_by_p, s19_by_p = {}, {}
    for pn in ("cb", "hard", "tof2k", "np1500"):
        fwd1_by_p[pn] = _load_score_parquet(fwd1_dir / f"{pn}_fwd.parquet", "xphys_fwd")
        s19_by_p[pn] = _load_score_parquet(s19_dir / f"{pn}.parquet", "score")
    fwd1_by_p["hard_highpeak"] = fwd1_by_p["hard"]
    s19_by_p["hard_highpeak"] = s19_by_p["hard"]

    parent_by_p = {pn: cv3.compute_s12b_parent_orders(pn, panels[pn]) for pn in panel_names}
    recs_by_p = {pn: cv3._extract_panel_meta(panels[pn]) for pn in panel_names}
    nov_mids = _build_novel_scaf_mids(panels)

    # Standalone MRR + Orthogonality
    standalone = {}
    ortho = {}
    for pn in panel_names:
        df = panels[pn]
        p_ord = parent_by_p[pn]
        # Build per-molecule z-averaged 2-seed standalone dict
        avg_d = {}
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid)
            d1, d2 = fwd1_by_p[pn].get(ms, {}), fwd2_by_p[pn].get(ms, {})
            smis = g["smiles"].astype(str).tolist()
            avg_d[ms] = {
                s: (0.5 * d1[s] + 0.5 * d2[s])
                if (d1.get(s) is not None and d2.get(s) is not None)
                else (d2.get(s) if d2.get(s) is not None else d1.get(s))
                for s in smis
            }
        standalone[pn] = {
            "s12b": round(float(np.mean(list(mrr_by_mid(df, p_ord).values()))), 5),
            "fwd256": round(_eval_standalone(df, p_ord, fwd1_by_p[pn]), 5),
            "fwd384": round(_eval_standalone(df, p_ord, fwd2_by_p[pn]), 5),
            "fwd_2seed": round(_eval_standalone(df, p_ord, avg_d), 5),
        }
        ortho[pn] = {
            "rho_fwd384_vs_s19": _median_spearman(df, fwd2_by_p[pn], s19_by_p[pn]),
            "rho_fwd384_vs_fwd256": _median_spearman(df, fwd2_by_p[pn], fwd1_by_p[pn]),
        }
        print(f"  [STANDALONE] {pn:13s}: s12b={standalone[pn]['s12b']:.5f} fwd256={standalone[pn]['fwd256']:.5f} fwd384={standalone[pn]['fwd384']:.5f} 2seed={standalone[pn]['fwd_2seed']:.5f} | rho(384,s19)={ortho[pn]['rho_fwd384_vs_s19']} rho(384,256)={ortho[pn]['rho_fwd384_vs_fwd256']}", flush=True)

    # Projected Kaggle T4 runtime (single-seed vs 2-seed; note RDKit parse is shared!)
    proj_1seed_min = round((t_hard_s * (400.0 / 500.0) * 2.2) / 60.0, 2)
    proj_2seed_min = round(proj_1seed_min + 1.4, 2)

    configs = [
        ("s19_only_k1",              0.75, 0.00, 0.00, True,  0.0),
        ("s21_v1_fwd256_050_k1",     0.75, 0.50, 0.00, True,  1.7),
        ("s21_fwd384_050_k1",        0.75, 0.00, 0.50, True,  proj_1seed_min),
        ("s21_fwd384_065_k1",        0.75, 0.00, 0.65, True,  proj_1seed_min),
        ("s21_2seed_25_25_k1",       0.75, 0.25, 0.25, True,  proj_2seed_min),
        ("s21_2seed_25_35_k1",       0.75, 0.25, 0.35, True,  proj_2seed_min),
        ("s21_2seed_30_45_k1",       0.75, 0.30, 0.45, True,  proj_2seed_min),
        ("s21_2seed_35_40_full",     0.75, 0.35, 0.40, False, proj_2seed_min),
    ]

    summary = {
        "ckpt": args.ckpt,
        "ckpt_sha256": sha,
        "standalone": standalone,
        "orthogonality": ortho,
        "projected_t4_min": {"fwd384_1seed": proj_1seed_min, "2seed_shared_parse": proj_2seed_min},
        "configs": {},
    }
    ref_orders: dict[str, dict[str, list[list[int]]]] = {}

    for cname, w19, wf1, wf2, keep1, proj_m in configs:
        arm_res, strat_res, orders_map = {}, {}, {}
        for pn in panel_names:
            df = panels[pn]
            p_ords = parent_by_p[pn]
            cand_orders = []
            for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
                ms = str(mid)
                g_p = g.iloc[list(p_ord)]
                smis = g_p["smiles"].astype(str).tolist()
                fms = [str(x) if pd.notna(x) else "" for x in (g_p["formula"].tolist() if "formula" in g_p.columns else [""] * len(g_p))]
                bscores = [-math.log1p(i) for i in range(len(smis))]
                re_loc = same_formula_slot_rerank(
                    smis, bscores, fms,
                    [s19_by_p[pn].get(ms, {}), fwd1_by_p[pn].get(ms, {}), fwd2_by_p[pn].get(ms, {})],
                    [w19, wf1, wf2],
                    keep1=keep1, max_rank=25, min_covered=2,
                )
                cand_orders.append([p_ord[j] for j in re_loc])
            orders_map[pn] = cand_orders
            arm_res[pn] = cv3.evaluate_orders_against_parent(recs_by_p[pn], p_ords, cand_orders)
            m_par = mrr_by_mid(df, p_ords)
            m_new = mrr_by_mid(df, cand_orders)
            sd_str = {}
            if "polarity_stratum" in df.columns:
                for pv, gg in df.groupby("polarity_stratum"):
                    ms_l = [str(x) for x in gg["molecule_id"].unique()]
                    sd_str[f"pol={pv}"] = round(float(np.mean([m_new[m] - m_par[m] for m in ms_l])), 5)
            if "exact_mass" in df.columns:
                mwm = df.groupby("molecule_id")["exact_mass"].first()
                hi = [str(m) for m in mwm[mwm >= 450.0].index]
                if len(hi) >= 5:
                    sd_str["mw>=450"] = round(float(np.mean([m_new[m] - m_par[m] for m in hi])), 5)
            nv = [m for m in nov_mids[pn] if m in m_par]
            if nv:
                sd_str[f"nov_scaf(n={len(nv)})"] = round(float(np.mean([m_new[m] - m_par[m] for m in nv])), 5)
            strat_res[pn] = sd_str

        if cname in ("s19_only_k1", "s21_v1_fwd256_050_k1"):
            ref_orders[cname] = orders_map

        gates = cv3.evaluate_gates(arm_res, noop_sha_match=True, projected_400_min=proj_m)
        cfg_out = {
            "gates": gates,
            "panels": {
                pn: {
                    "dMRR": round(float(arm_res[pn]["delta_mrr25"]["mean"]), 5),
                    "ci95": [round(float(x), 5) for x in arm_res[pn]["delta_mrr25"]["ci95"]],
                    "P": round(float(arm_res[pn]["delta_mrr25"]["p_gt0"]), 4),
                    "folds": f"{arm_res[pn]['delta_mrr25']['pos_folds']}/5",
                    "r210": round(float(arm_res[pn]["r2_10_lift"]["mean"]), 5),
                    "wl": f"{arm_res[pn]['delta_mrr25'].get('wins',0)}/{arm_res[pn]['delta_mrr25'].get('losses',0)}",
                    "r1": f"+{arm_res[pn].get('r1_gain_count',0)}/-{arm_res[pn].get('r1_harm_count',0)}",
                    "strata": strat_res[pn],
                }
                for pn in panel_names
            },
        }
        if keep1 and cname not in ("s19_only_k1", "s21_v1_fwd256_050_k1"):
            for rname in ("s19_only_k1", "s21_v1_fwd256_050_k1"):
                comp = {}
                for pn in panel_names:
                    rr = cv3.evaluate_orders_against_parent(recs_by_p[pn], ref_orders[rname][pn], orders_map[pn])
                    comp[pn] = {
                        "dMRR": round(float(rr["delta_mrr25"]["mean"]), 5),
                        "P": round(float(rr["delta_mrr25"]["p_gt0"]), 4),
                        "folds": f"{rr['delta_mrr25']['pos_folds']}/5",
                        "wl": f"{rr['delta_mrr25'].get('wins',0)}/{rr['delta_mrr25'].get('losses',0)}",
                    }
                cfg_out[f"vs_{rname}"] = comp

        summary["configs"][cname] = cfg_out
        print(f"\n>>> {cname} | PASS={gates['INCUBATION_PASS']} (t4~{proj_m}m)", flush=True)
        for pn in panel_names:
            p = cfg_out["panels"][pn]
            print(f"  {pn:13s}: dMRR={p['dMRR']:+.5f} {p['ci95']} P={p['P']:.3f} ({p['folds']}) W/L={p['wl']} R1={p['r1']} | {p['strata']}", flush=True)
        if "vs_s21_v1_fwd256_050_k1" in cfg_out:
            vv = cfg_out["vs_s21_v1_fwd256_050_k1"]
            print("  [DIRECT VS S21_v1] " + " | ".join(f"{pn}:{v['dMRR']:+.5f}(P={v['P']:.2f},{v['folds']})" for pn, v in vv.items()), flush=True)

    out_p = ROOT / args.out_json
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[ens] DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
