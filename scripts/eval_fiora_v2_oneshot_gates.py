#!/usr/bin/env python3
"""ONE-SHOT Final Gate Evaluator for Bet A `FIORA-timsTOF-v2`.

STRICT DISCIPLINE: Run ONLY ONCE on the single Fold-1-selected checkpoint!
Evaluates apples-to-apples against `Frozen FIORA-OS` and `v1 (Cold-Decoy Seed-42)` on:
  1. Untouched `Fold-0` (`P_HARD_f0 N=100`, `P_2K_f0 N=400`, Combined `N=500`: standalone + 5-family)
  2. External `P_CB` (`N=120` all, `N=80` timsTOF-only)
  3. Zero-overlap `NP250 Top-100` (`N=219`: `RealPop`, `PureMS2`, `TruthPop0` — exact S16b `RawFI/0.15 w=0.08/0.08`)
  4. Zero-overlap `Class-3 VT0 Top-100` (`N=350`: `ALL_350`, `pc==0`, `pc==1`, `VALID_CE_21` — exact S16a `w=0.35/0.35`)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import load_fiora_bundle, score_dual_fiora_stepped
from fiora_timstof_core import set_pure_fp32_determinism
from scripts.eval_fiora_timstof_gates import (
    build_met_cache,
    eval_per_mol_mrr,
    load_panel_with_base_families,
    predict_probs_map,
    score_panel_with_policy,
    z_arr,
)
from scripts.eval_seed1337_marginal_diversity import eval_np250_mode, eval_vt0_subset, paired_boot
from wave9_vt_dual_fiora import _build_stepped_specs_by_mid, _find_fiora_root

FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
SITE_DIR = ROOT / "experiments/fiora-timstof/_fiora_site_eval"
V1_CKPT = ROOT / "experiments/fiora-timstof/cold_decoy_seed42/best_fold1_state.pt"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def paired_boot_dict(a_map: dict[str, float], b_map: dict[str, float], n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    keys = sorted(set(a_map) & set(b_map))
    a = np.array([a_map[k] for k in keys], dtype=np.float64)
    b = np.array([b_map[k] for k in keys], dtype=np.float64)
    res = paired_boot(a, b, n_boot=n_boot, seed=seed)
    res["n"] = len(keys)
    res["r1_b"] = round(float((b == 1.0).mean()), 4)
    res["r1_a"] = round(float((a == 1.0).mean()), 4)
    return res


def eval_5fam_mrr(df: pd.DataFrame, fiora_col: np.ndarray) -> dict[str, float]:
    """Equal-weight 5-family within-mol z-score ensemble (FPNet + FL1 + FL2 + DreaMS + FIORA) or 4-family if DreaMS absent."""
    rr_map: dict[str, float] = {}
    has_dr = "dreams_v3_cos" in df.columns
    for mid, grp in df.groupby("molecule_id", sort=False):
        idx = grp.index.to_numpy()
        parts = [
            z_arr(grp["fr_score"].to_numpy()),
            z_arr(grp["rawpeak_flare"].to_numpy()),
            z_arr(grp["rawpeak_flare_v2"].to_numpy()),
            z_arr(fiora_col[idx]),
        ]
        if has_dr:
            parts.append(z_arr(grp["dreams_v3_cos"].to_numpy()))
        sc = np.mean(parts, axis=0)
        lb = grp["label"].to_numpy(dtype=np.int8)
        o = np.argsort(-sc, kind="mergesort")
        pos = np.where(lb[o] == 1)[0]
        rr_map[str(mid)] = 1.0 / float(pos[0] + 1) if (len(pos) > 0 and pos[0] < 25) else 0.0
    return rr_map


def collect_panel_jobs(df: pd.DataFrame, specs_by_mid: dict, met_cache: dict) -> list[tuple[str, str, float]]:
    jobs: set[tuple[str, str, float]] = set()
    for mid, grp in df.groupby("molecule_id", sort=False):
        slist = specs_by_mid.get(str(mid), [])
        if not slist:
            continue
        smis = [s for s in grp["smiles"].astype(str).unique() if met_cache.get(s) is not None]
        for ad, ev, steps, _, _ in slist:
            ces = steps if steps == (20.0, 40.0, 60.0) else (round(ev, 3),)
            for s in smis:
                for ce in ces:
                    jobs.add((s, ad, float(ce)))
    return sorted(jobs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to Fold-1-selected FIORA-timsTOF-v2 checkpoint")
    ap.add_argument("--tag", required=True, help="Tag for output report")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    set_pure_fp32_determinism(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    v2_ckpt = Path(args.ckpt)
    assert v2_ckpt.is_file(), f"Missing ckpt: {v2_ckpt}"
    v2_sha = sha256_file(v2_ckpt)
    v1_sha = sha256_file(V1_CKPT)
    print(f"=== ONE-SHOT GATE EVAL: {args.tag} ===", flush=True)
    print(f"  v2 ckpt: {v2_ckpt} (sha256={v2_sha[:16]}...)", flush=True)
    print(f"  v1 ckpt: {V1_CKPT} (sha256={v1_sha[:16]}...)", flush=True)

    fiora_root = _find_fiora_root([ROOT / "datasets", ROOT / "models", Path("/root/autodl-tmp")])
    assert fiora_root is not None
    b_fr = load_fiora_bundle(fiora_root, SITE_DIR, device=device, state_pt=None)
    b_v1 = load_fiora_bundle(fiora_root, SITE_DIR, device=device, state_pt=V1_CKPT)
    b_v2 = load_fiora_bundle(fiora_root, SITE_DIR, device=device, state_pt=v2_ckpt)

    out: dict[str, Any] = {
        "tag": args.tag,
        "v2_ckpt": str(v2_ckpt),
        "v2_sha256": v2_sha,
        "v1_sha256": v1_sha,
        "fold0_and_pcb": {},
        "np250": {},
        "vt0": {},
    }

    # ── 1 & 2. Untouched Fold-0 (P_HARD_f0, P_2K_f0) + External P_CB ───────────
    print("\n--- [1/3] Untouched Fold-0 (P_HARD_f0 N=100, P_2K_f0 N=400) + External P_CB (N=120) ---", flush=True)
    df_ph, sp_ph = load_panel_with_base_families("P_HARD", fold=0)
    df_p2, sp_p2 = load_panel_with_base_families("P_2K", fold=0)
    df_cb, sp_cb = load_panel_with_base_families("P_CB", fold=None)

    all_smis = sorted(set(df_ph["smiles"].astype(str)) | set(df_p2["smiles"].astype(str)) | set(df_cb["smiles"].astype(str)))
    met_cache = build_met_cache(all_smis, b_fr["params"], num_workers=args.workers)
    jobs = sorted(
        set(collect_panel_jobs(df_ph, sp_ph, met_cache))
        | set(collect_panel_jobs(df_p2, sp_p2, met_cache))
        | set(collect_panel_jobs(df_cb, sp_cb, met_cache))
    )
    print(f"  Cached {len(all_smis)} SMILES, {len(jobs)} (smi,ad,ce) jobs", flush=True)

    DataCls, BatchCls = b_fr["Data"], b_fr["Batch"]
    p_fr = predict_probs_map(b_fr["model"], met_cache, jobs, DataCls, BatchCls, device, batch_size=256)
    p_v1 = predict_probs_map(b_v1["model"], met_cache, jobs, DataCls, BatchCls, device, batch_size=256)
    p_v2 = predict_probs_map(b_v2["model"], met_cache, jobs, DataCls, BatchCls, device, batch_size=256)

    w_uni = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    panel_rrs: dict[str, dict[str, dict[str, float]]] = {}
    for pname, dfp, spp in [("P_HARD_f0", df_ph, sp_ph), ("P_2K_f0", df_p2, sp_p2), ("P_CB_all", df_cb, sp_cb)]:
        sc_fr = score_panel_with_policy(dfp, spp, met_cache, p_fr, None, stepped_mode="prob_space", w_pos=w_uni, w_neg=w_uni, backbone_mode="tims")
        sc_v1 = score_panel_with_policy(dfp, spp, met_cache, p_v1, None, stepped_mode="prob_space", w_pos=w_uni, w_neg=w_uni, backbone_mode="tims")
        sc_v2 = score_panel_with_policy(dfp, spp, met_cache, p_v2, None, stepped_mode="prob_space", w_pos=w_uni, w_neg=w_uni, backbone_mode="tims")
        sc_b_fr_v1 = 0.5 * (sc_fr + sc_v1)
        sc_b_fr_v2 = 0.5 * (sc_fr + sc_v2)
        sc_b_v1_v2 = 0.5 * (sc_v1 + sc_v2)

        rr_fr, _, _ = eval_per_mol_mrr(dfp, sc_fr)
        rr_v1, _, _ = eval_per_mol_mrr(dfp, sc_v1)
        rr_v2, _, _ = eval_per_mol_mrr(dfp, sc_v2)
        rr_frv1, _, _ = eval_per_mol_mrr(dfp, sc_b_fr_v1)
        rr_frv2, _, _ = eval_per_mol_mrr(dfp, sc_b_fr_v2)
        rr_v1v2, _, _ = eval_per_mol_mrr(dfp, sc_b_v1_v2)
        panel_rrs[pname] = dict(fr=rr_fr, v1=rr_v1, v2=rr_v2, frv1=rr_frv1, frv2=rr_frv2, v1v2=rr_v1v2)

        rec: dict[str, Any] = {
            "standalone_v2_vs_fr": paired_boot_dict(rr_v2, rr_fr),
            "standalone_v2_vs_v1": paired_boot_dict(rr_v2, rr_v1),
            "dual_frv2_vs_frv1": paired_boot_dict(rr_frv2, rr_frv1),
            "dual_v1v2_vs_v1": paired_boot_dict(rr_v1v2, rr_v1),
        }
        if pname != "P_CB_all":
            e_fr = eval_5fam_mrr(dfp, sc_fr)
            e_v1 = eval_5fam_mrr(dfp, sc_v1)
            e_v2 = eval_5fam_mrr(dfp, sc_v2)
            e_frv1 = eval_5fam_mrr(dfp, sc_b_fr_v1)
            e_frv2 = eval_5fam_mrr(dfp, sc_b_fr_v2)
            rec["ens5_v2_vs_fr"] = paired_boot_dict(e_v2, e_fr)
            rec["ens5_v2_vs_v1"] = paired_boot_dict(e_v2, e_v1)
            rec["ens5_frv2_vs_frv1"] = paired_boot_dict(e_frv2, e_frv1)
            panel_rrs[pname].update(e_fr=e_fr, e_v1=e_v1, e_v2=e_v2, e_frv1=e_frv1, e_frv2=e_frv2)
        else:
            # Also P_CB timsTOF-only (N=80)
            tims_mids = set(dfp.loc[dfp["has_timstof"], "molecule_id"].astype(str))
            sub_fr = {k: v for k, v in rr_fr.items() if k in tims_mids}
            sub_v1 = {k: v for k, v in rr_v1.items() if k in tims_mids}
            sub_v2 = {k: v for k, v in rr_v2.items() if k in tims_mids}
            sub_frv1 = {k: v for k, v in rr_frv1.items() if k in tims_mids}
            sub_frv2 = {k: v for k, v in rr_frv2.items() if k in tims_mids}
            rec["tims80_v2_vs_fr"] = paired_boot_dict(sub_v2, sub_fr)
            rec["tims80_v2_vs_v1"] = paired_boot_dict(sub_v2, sub_v1)
            rec["tims80_frv2_vs_frv1"] = paired_boot_dict(sub_frv2, sub_frv1)
        out["fold0_and_pcb"][pname] = rec
        b1 = rec["standalone_v2_vs_v1"]
        b0 = rec["standalone_v2_vs_fr"]
        print(
            f"  [{pname:10s}] Standalone: Fr={b0['mean_b']:.4f} | v1={b1['mean_b']:.4f} | v2={b1['mean_a']:.4f} "
            f"(v2-Fr={b0['delta']:+.4f} p={b0['p_gt0']:.3f} | v2-v1={b1['delta']:+.4f} CI [{b1['ci_lo']:+.4f},{b1['ci_hi']:+.4f}] p={b1['p_gt0']:.3f})",
            flush=True,
        )
        if pname == "P_CB_all":
            bt = rec["tims80_v2_vs_v1"]
            bt0 = rec["tims80_v2_vs_fr"]
            print(
                f"  [P_CB_tims80] Standalone: Fr={bt0['mean_b']:.4f} | v1={bt['mean_b']:.4f} | v2={bt['mean_a']:.4f} "
                f"(v2-Fr={bt0['delta']:+.4f} | v2-v1={bt['delta']:+.4f} CI [{bt['ci_lo']:+.4f},{bt['ci_hi']:+.4f}] p={bt['p_gt0']:.3f})",
                flush=True,
            )

    # Combined Fold-0 (N=500)
    comb_fr = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["fr"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["fr"].items()}
    comb_v1 = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["v1"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["v1"].items()}
    comb_v2 = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["v2"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["v2"].items()}
    comb_frv1 = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["frv1"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["frv1"].items()}
    comb_frv2 = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["frv2"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["frv2"].items()}
    comb_e_fr = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["e_fr"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["e_fr"].items()}
    comb_e_v1 = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["e_v1"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["e_v1"].items()}
    comb_e_v2 = {f"h_{k}": v for k, v in panel_rrs["P_HARD_f0"]["e_v2"].items()} | {f"p_{k}": v for k, v in panel_rrs["P_2K_f0"]["e_v2"].items()}
    out["fold0_and_pcb"]["COMBINED_F0_500"] = {
        "standalone_v2_vs_fr": paired_boot_dict(comb_v2, comb_fr),
        "standalone_v2_vs_v1": paired_boot_dict(comb_v2, comb_v1),
        "dual_frv2_vs_frv1": paired_boot_dict(comb_frv2, comb_frv1),
        "ens5_v2_vs_fr": paired_boot_dict(comb_e_v2, comb_e_fr),
        "ens5_v2_vs_v1": paired_boot_dict(comb_e_v2, comb_e_v1),
    }
    cf = out["fold0_and_pcb"]["COMBINED_F0_500"]
    print(
        f"  [COMB_F0_500] Standalone: v2-Fr={cf['standalone_v2_vs_fr']['delta']:+.4f} (p={cf['standalone_v2_vs_fr']['p_gt0']:.4f}) | "
        f"v2-v1={cf['standalone_v2_vs_v1']['delta']:+.4f} CI [{cf['standalone_v2_vs_v1']['ci_lo']:+.4f},{cf['standalone_v2_vs_v1']['ci_hi']:+.4f}] (p={cf['standalone_v2_vs_v1']['p_gt0']:.4f})",
        flush=True,
    )
    print(
        f"  [COMB_F0_500] Dual(Fr+X): Fr+v2 vs Fr+v1={cf['dual_frv2_vs_frv1']['delta']:+.4f} (p={cf['dual_frv2_vs_frv1']['p_gt0']:.4f}) | "
        f"5-Fam v2-v1={cf['ens5_v2_vs_v1']['delta']:+.4f} (p={cf['ens5_v2_vs_v1']['p_gt0']:.4f})",
        flush=True,
    )

    # ── 3. Zero-Overlap NP250 Top-100 ──────────────────────────────────────────
    print("\n--- [2/3] Zero-Overlap NP250 Top-100 (N=219 Real Enveda NPs, Exact S16b Formula) ---", flush=True)
    np_path = ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet"
    np_df = pd.read_parquet(np_path)
    np_mids = set(np_df["molecule_id"].astype(str).unique())
    tr = pd.read_parquet(ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/train.parquet")
    enp = tr[(tr["inchikey14"].astype(str).isin(np_mids)) & (tr["ingest_lib"] == "enveda-np-examples")].copy()
    enp["molecule_id"] = enp["inchikey14"].astype(str)
    np_specs = _build_stepped_specs_by_mid(enp, np_mids)
    np_cands = {str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist())) for m, g in np_df.groupby("molecule_id", sort=False) if str(m) in np_specs}
    _, s_v2_np, _ = score_dual_fiora_stepped(b_fr, b_v2, np_specs, np_cands, batch_size=256, num_workers=args.workers, log_prefix="[NP250-V2]")
    col_v2 = f"fiora_v2_{args.tag}"
    np_df[col_v2] = [s_v2_np.get(str(m), {}).get(str(s), np.nan) for m, s in zip(np_df["molecule_id"], np_df["smiles"])]
    np_df.to_parquet(np_path, index=False)

    m_np = np.isfinite(np_df["fiora_fr_step"]) & np.isfinite(np_df["fiora_cd_step"]) & np.isfinite(np_df[col_v2])
    r_fr_v2 = float(np.corrcoef(np_df.loc[m_np, "fiora_fr_step"], np_df.loc[m_np, col_v2])[0, 1])
    r_v1_v2 = float(np.corrcoef(np_df.loc[m_np, "fiora_cd_step"], np_df.loc[m_np, col_v2])[0, 1])
    out["np250"]["corr_fr_vs_v2"] = round(r_fr_v2, 4)
    out["np250"]["corr_v1_vs_v2"] = round(r_v1_v2, 4)
    print(f"  NP250 Correlations (n={int(m_np.sum())}): Frozen vs v2 = {r_fr_v2:.4f} | v1 vs v2 = {r_v1_v2:.4f}", flush=True)

    # Also standalone MRR on NP250 Top-100!
    rr_s_fr, rr_s_v1, rr_s_v2 = [], [], []
    for _, g in np_df.groupby("molecule_id", sort=True):
        is_t = g["is_truth"].to_numpy(dtype=bool)
        for arr, col in [(rr_s_fr, "fiora_fr_step"), (rr_s_v1, "fiora_cd_step"), (rr_s_v2, col_v2)]:
            sc = np.nan_to_num(g[col].to_numpy(dtype=np.float64), nan=-1e9)
            o = np.argsort(-sc, kind="stable")[:25]
            h = np.where(is_t[o])[0]
            arr.append(1.0 / (int(h[0]) + 1) if len(h) else 0.0)
    out["np250"]["standalone_v2_vs_fr"] = paired_boot(np.array(rr_s_v2), np.array(rr_s_fr))
    out["np250"]["standalone_v2_vs_v1"] = paired_boot(np.array(rr_s_v2), np.array(rr_s_v1))
    print(
        f"  NP250 Standalone Top-100 MRR: Fr={np.mean(rr_s_fr):.4f} | v1={np.mean(rr_s_v1):.4f} | v2={np.mean(rr_s_v2):.4f} "
        f"(v2-v1={out['np250']['standalone_v2_vs_v1']['delta']:+.4f}, CI [{out['np250']['standalone_v2_vs_v1']['ci_lo']:+.4f},{out['np250']['standalone_v2_vs_v1']['ci_hi']:+.4f}], p={out['np250']['standalone_v2_vs_v1']['p_gt0']:.4f})",
        flush=True,
    )

    pc_full = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-natural-product-panel-benchmark/pubchem_candidates.parquet",
        columns=["molecule", "scorer_key", "fpnet_score"],
    )
    pc_full = pc_full[pc_full["molecule"].astype(str).isin(np_mids)]
    parent_stats = {}
    for m, g in pc_full.groupby("molecule", sort=False):
        v = g.sort_values("fpnet_score", ascending=False).drop_duplicates("scorer_key")["fpnet_score"].to_numpy(dtype=np.float64)
        parent_stats[str(m)] = (float(v.mean()), float(v.std()))

    for pmode in ("real", "all_zero", "truth_zero"):
        rr_base, r25_b = eval_np250_mode(np_df, parent_stats, pmode, "BASE")
        rr_v1, r25_v1 = eval_np250_mode(np_df, parent_stats, pmode, "fiora_cd_step")
        rr_v2, r25_v2 = eval_np250_mode(np_df, parent_stats, pmode, col_v2)
        rr_ens, r25_ens = eval_np250_mode(np_df, parent_stats, pmode, "fiora_cd_step", col_v2)
        b_v2_v1 = paired_boot(rr_v2, rr_v1)
        b_en_v1 = paired_boot(rr_ens, rr_v1)
        out["np250"][pmode] = {
            "base": round(float(rr_base.mean()), 5),
            "v1": round(float(rr_v1.mean()), 5),
            "v2": round(float(rr_v2.mean()), 5),
            "ens_v1_v2": round(float(rr_ens.mean()), 5),
            "v2_vs_base": paired_boot(rr_v2, rr_base),
            "v2_vs_v1": b_v2_v1,
            "ens_vs_v1": b_en_v1,
            "r25": {"base": round(float(r25_b.mean()), 4), "v1": round(float(r25_v1.mean()), 4), "v2": round(float(r25_v2.mean()), 4), "ens": round(float(r25_ens.mean()), 4)},
        }
        print(
            f"  [NP250 {pmode:10s}] base={rr_base.mean():.4f} | Fr+v1={rr_v1.mean():.4f} | Fr+v2={rr_v2.mean():.4f} "
            f"(v2-v1={b_v2_v1['delta']:+.5f} CI [{b_v2_v1['ci_lo']:+.5f},{b_v2_v1['ci_hi']:+.5f}] p={b_v2_v1['p_gt0']:.3f}) | "
            f"Fr+v1+v2={rr_ens.mean():.4f} (ens-v1={b_en_v1['delta']:+.5f} p={b_en_v1['p_gt0']:.3f})",
            flush=True,
        )

    # ── 4. Zero-Overlap Class-3 VT0 Top-100 ────────────────────────────────────
    print("\n--- [3/3] Zero-Overlap Class-3 VT0 Top-100 (N=350, Exact S16a Formula) ---", flush=True)
    vt_path = ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100_fiora_scores.parquet"
    vt_df = pd.read_parquet(vt_path)
    vt_sp_df = pd.read_parquet(ROOT / "experiments/bet1-class3-vt0/class3_vt0_top100_specs.parquet")
    H_MASS = 1.007276466621
    mol_mw = {}
    for m, s in vt_df[vt_df["is_truth"] == 1][["molecule_id", "smiles"]].drop_duplicates().itertuples(index=False):
        mol = Chem.MolFromSmiles(str(s))
        if mol is not None:
            mol_mw[str(m)] = Descriptors.ExactMolWt(mol)
    prec_fixed = []
    for r in vt_sp_df.itertuples(index=False):
        pmz = float(r.precursor_mz)
        if not np.isfinite(pmz) or pmz <= 10.0:
            mw = mol_mw.get(str(r.molecule_id), np.nan)
            ad = str(r.adduct)
            pmz = mw + H_MASS if ad == "[M+H]+" else (mw - H_MASS if ad == "[M-H]-" else pmz)
        prec_fixed.append(pmz)
    vt_sp_df["precursor_mz"] = prec_fixed
    ce_fixed = []
    for ce in vt_sp_df["ce_ev"]:
        try:
            cv = float(ce)
            ce_fixed.append([cv] if (np.isfinite(cv) and 1.0 < cv <= 100.0) else [20.0, 40.0, 60.0])
        except (TypeError, ValueError):
            ce_fixed.append([20.0, 40.0, 60.0])
    vt_sp_df["collision_energy_ev"] = ce_fixed
    vt_sp_df["ms2_normalized_intensities"] = vt_sp_df["ms2_intensities"]

    vt_mids = set(vt_df["molecule_id"].astype(str).unique())
    vt_specs = _build_stepped_specs_by_mid(vt_sp_df, vt_mids)
    vt_cands = {str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist())) for m, g in vt_df.groupby("molecule_id", sort=False) if str(m) in vt_specs}
    _, vs_v2, _ = score_dual_fiora_stepped(b_fr, b_v2, vt_specs, vt_cands, batch_size=256, num_workers=args.workers, log_prefix="[VT0-V2]")
    vt_df[col_v2] = [vs_v2.get(str(m), {}).get(str(s), np.nan) for m, s in zip(vt_df["molecule_id"], vt_df["smiles"])]
    vt_df.to_parquet(vt_path, index=False)

    for label, sub in [
        ("ALL_350", vt_df),
        ("TRUE_CLASS3_pc0", vt_df[vt_df["truth_pc"] == 0]),
        ("CLASS2_pc1", vt_df[vt_df["truth_pc"] == 1]),
        ("VALID_CE_21", vt_df[vt_df["has_ce"] == 1]),
    ]:
        rr_b, _, _ = eval_vt0_subset(sub, "BASE")
        rr_v1, _, _ = eval_vt0_subset(sub, "fiora_cd")
        rr_v2, _, _ = eval_vt0_subset(sub, col_v2)
        rr_en, _, _ = eval_vt0_subset(sub, "fiora_cd", col_v2)
        b_v2_v1 = paired_boot(rr_v2, rr_v1)
        b_en_v1 = paired_boot(rr_en, rr_v1)
        out["vt0"][label] = {
            "n": int(len(rr_b)),
            "base": round(float(rr_b.mean()), 5),
            "v1": round(float(rr_v1.mean()), 5),
            "v2": round(float(rr_v2.mean()), 5),
            "ens_v1_v2": round(float(rr_en.mean()), 5),
            "v2_vs_base": paired_boot(rr_v2, rr_b),
            "v2_vs_v1": b_v2_v1,
            "ens_vs_v1": b_en_v1,
        }
        print(
            f"  [VT0 {label:15s} N={len(rr_b):3d}] base={rr_b.mean():.4f} | Fr+v1={rr_v1.mean():.4f} | Fr+v2={rr_v2.mean():.4f} "
            f"(v2-v1={b_v2_v1['delta']:+.5f} CI [{b_v2_v1['ci_lo']:+.5f},{b_v2_v1['ci_hi']:+.5f}] p={b_v2_v1['p_gt0']:.3f}) | "
            f"Fr+v1+v2={rr_en.mean():.4f} (ens-v1={b_en_v1['delta']:+.5f} p={b_en_v1['p_gt0']:.3f})",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t0, 1)
    out_path = ROOT / f"experiments/fiora-timstof-v2/oneshot_gate_report_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"\nSaved ONE-SHOT gate report -> {out_path} in {out['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
