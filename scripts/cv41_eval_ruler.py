#!/usr/bin/env python3
"""CV4.1 — Zero-Known-Bug, Pre-Registered, Control-Armed Evaluation Ruler.

Strictly evaluates ALL 4 panels using ONLY deterministic Pure-FP32 caches from
`scripts/cv41_build_and_score_ruler.py` + canonical V66AG/CV3 panels, with 10,000-replicate
paired bootstrap (seed=20261207) and matched normalized base-score + shuffled negative controls:
  - Panel 1: `sealed20` Lockbox (N=377, 5 domains, D2_holdout ∩ Fold0_holdout, Pure FP32)
  - Panel 2: Identity-Corrected Full `np246` Top-100 (246 mols / 230 truths, Pure FP32, arm-isolated v11)
  - Panel 3: REAL `V66AG` End-to-End Replay (`main_candidates.parquet`, ALL 250 mols x Class-1/2/3a)
  - Panel 4: `F1 (2xS20-XPhys-Fwd384)` Blind Audit on Real `V66AG + 6P` (`cb 120`, `hard 500`, `np1500 1,500`)
  - Panel 5: Pre-Registered Codex Section-4 Gate Scorecard (`G1`..`G6`)
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
CV41_DIR = ROOT / "experiments/cv41_ruler"
CV41_SCORES = CV41_DIR / "scores"
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq, rerank_multi_exact

BOOT_SEED = 20261207
N_BOOT = 10_000


def paired_boot(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    bd = d[idx].mean(axis=1)
    lo, hi = np.quantile(bd, [0.025, 0.975])
    return dict(
        n=int(len(d)),
        mean_a=round(float(a.mean()), 5),
        mean_b=round(float(b.mean()), 5),
        delta=round(float(d.mean()), 5),
        ci95=[round(float(lo), 5), round(float(hi), 5)],
        p_gt0=round(float((bd > 0).mean()), 4),
        w=int((d > 1e-12).sum()),
        l=int((d < -1e-12).sum()),
    )


def _col_dict(df: pd.DataFrame, col: str) -> dict[str, dict[str, float | None]]:
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        out[str(mid)] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(g["smiles"].astype(str), g[col])}
    return out


def eval_panel1_sealed20() -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 1: SEALED20 LOCKBOX (N=377, Pure FP32) ===================="]
    df = pd.read_parquet(CV41_SCORES / "sealed20_fp32_per_group_rr.parquet")
    arm_cols = [c for c in df.columns if c not in ("domain", "sid", "mode", "n_cands")]
    base_d2p = df["Prod+1.0D2"].to_numpy(dtype=np.float64)
    base_d2 = df["D2_alone"].to_numpy(dtype=np.float64)
    ctrl_base = df["Ctrl_Base: z(Prod+1D2)+0.50z(Prod)"].to_numpy(dtype=np.float64)
    ctrl_d2 = df["Ctrl_D2: z(Prod+1D2)+0.50z(D2)"].to_numpy(dtype=np.float64)
    fusion = df["Fusion: z(Prod+1D2)+0.50z(DNX)"].to_numpy(dtype=np.float64)
    d2_fus = df["D2only_Fusion: z(D2)+0.50z(DNX)"].to_numpy(dtype=np.float64)
    d2_ctrl = df["D2only_CtrlBase: z(D2)+0.50z(Prod)"].to_numpy(dtype=np.float64)

    res = {"n_groups": int(len(df)), "n_by_dom": df["domain"].value_counts().to_dict(), "arms": {}, "contrasts": {}}
    doms = ("np", "nplib", "syn", "plusk", "twin")
    lines.append(f"  {'Arm':42s} | {'W_ALL':>7s} | {'MACRO':>7s} | {'np':>6s} {'nplib':>6s} {'syn':>6s} {'plusk':>6s} {'twin':>6s}")
    lines.append("  " + "-" * 102)
    for a in arm_cols:
        arr = df[a].to_numpy(dtype=np.float64)
        dm = {d: float(df.loc[df["domain"] == d, a].mean()) for d in doms}
        macro = float(np.mean(list(dm.values())))
        res["arms"][a] = dict(weighted_all=round(float(arr.mean()), 5), macro=round(macro, 5), domains={d: round(v, 5) for d, v in dm.items()})
        lines.append(
            f"  {a:42s} | {arr.mean():7.5f} | {macro:7.5f} | "
            + " ".join(f"{dm[d]:6.4f}" for d in doms)
        )

    contrasts = [
        ("Fusion - Prod+1.0D2", fusion, base_d2p),
        ("Fusion - Ctrl_Base(Prod)", fusion, ctrl_base),
        ("Fusion - Ctrl_D2(D2)", fusion, ctrl_d2),
        ("Fusion - Ctrl_NXf0", fusion, df["Ctrl_NXf0: z(Prod+1D2)+0.50z(NX_f0)"].to_numpy(dtype=np.float64)),
        ("Fusion - Ctrl_ShufDNX", fusion, df["Ctrl_ShufDNX: z(Prod+1D2)+0.50z(ShufDNX)"].to_numpy(dtype=np.float64)),
        ("Ctrl_Base(Prod) - Prod+1.0D2", ctrl_base, base_d2p),
        ("Ctrl_D2(D2) - Prod+1.0D2", ctrl_d2, base_d2p),
        ("Ctrl_ShufDNX - Prod+1.0D2", df["Ctrl_ShufDNX: z(Prod+1D2)+0.50z(ShufDNX)"].to_numpy(dtype=np.float64), base_d2p),
        ("D2only_Fusion - D2_alone", d2_fus, base_d2),
        ("D2only_Fusion - D2only_CtrlBase", d2_fus, d2_ctrl),
        ("D2only_CtrlBase - D2_alone", d2_ctrl, base_d2),
    ]
    lines.append("  --- Paired Bootstrap Contrasts (10k, seed=20261207) ---")
    for name, a, b in contrasts:
        pb = paired_boot(a, b)
        res["contrasts"][name] = pb
        lines.append(
            f"    {name:34s}: {pb['delta']:+.5f} [{pb['ci95'][0]:+.5f}, {pb['ci95'][1]:+.5f}] P>0={pb['p_gt0']:.4f} ({pb['w']}W/{pb['l']}L)"
        )
    return res, lines


def _rank_list_mrr_vec(df_arm: pd.DataFrame, ords_by_mid: dict[str, list[int]], mids: list[str]) -> tuple[np.ndarray, int, int]:
    mrrs = []
    r25 = 0
    top1 = 0
    by_mid = {str(m): g for m, g in df_arm.groupby("molecule_id", sort=True)}
    for m in mids:
        g = by_mid[m]
        lbls = g["is_truth"].to_numpy(dtype=np.int64)
        ord_idx = ords_by_mid[m][:25]
        ordered_lbls = [int(lbls[i]) for i in ord_idx]
        hits = [rk for rk, lv in enumerate(ordered_lbls, 1) if lv == 1]
        if hits:
            b = hits[0]
            mrrs.append(1.0 / b)
            r25 += 1
            if b == 1:
                top1 += 1
        else:
            mrrs.append(0.0)
    return np.asarray(mrrs, dtype=np.float64), r25, top1


def _build_arm_25_df(top100: pd.DataFrame, col: str | None) -> pd.DataFrame:
    chunks = []
    for mid, g in top100.groupby("molecule_id", sort=True):
        g_base = g.sort_values(["fpnet_rank", "tier_row"], ascending=[True, True], kind="mergesort")
        if col is None:
            sel = g_base.head(25).copy()
        else:
            top12 = g_base.head(12)
            used = set(top12["scorer_key"].astype(str).tolist())
            g_alt = g.sort_values([col, "fpnet_rank"], ascending=[False, True], kind="mergesort")
            extra = []
            for idx_r in g_alt.index:
                sk = str(g_alt.at[idx_r, "scorer_key"])
                if sk not in used:
                    used.add(sk)
                    extra.append(idx_r)
                    if len(extra) >= 13:
                        break
            sel = pd.concat([top12, g_alt.loc[extra]], axis=0).copy()
            if len(sel) < 25:
                for idx_r in g_base.iloc[12:].index:
                    sk = str(g_base.at[idx_r, "scorer_key"])
                    if sk not in used:
                        used.add(sk)
                        sel = pd.concat([sel, g_base.loc[[idx_r]]], axis=0)
                        if len(sel) >= 25:
                            break
        sel["arm_slot"] = np.arange(1, len(sel) + 1, dtype=np.int64)
        chunks.append(sel)
    return pd.concat(chunks, axis=0, ignore_index=True)


def _eval_6p_same_formula_arm(
    arm_df: pd.DataFrame,
    v10: dict,
    v9: dict,
    v7cp: dict,
    v11: dict,
    extra_col: str | None,
    w_extra: float,
    keep1: bool,
    mids: list[str],
) -> tuple[np.ndarray, int, int, int, int, int]:
    """Exact 0.527-style 6P same-formula slot fusion (`sum_lam=1.00`, bz=1/r) on an exact 25-cand arm!"""
    extra_d = _col_dict(arm_df, extra_col) if (extra_col is not None and w_extra > 0.0) else None
    ords_by_mid: dict[str, list[int]] = {}
    r1_moves = r1_w = r1_l = 0
    for mid, g in arm_df.groupby("molecule_id", sort=True):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(dtype=np.int64)
        p_ord = list(range(len(smis)))
        # Build exact 6P dicts + optional extra factor (strict sum_lam = 1.00)
        d_list = [v10.get(ms, {}), v9.get(ms, {}), v7cp.get(ms, {}), v11.get(ms, {})]
        l_list = [0.48, 0.22, 0.16, 0.14]
        if extra_d is not None and w_extra > 0.0:
            scale_6p = 1.0 - w_extra
            l_list = [x * scale_6p for x in l_list] + [w_extra]
            d_list = d_list + [extra_d.get(ms, {})]
        # Same-formula group rerank (matching bench_jnliang6p_plus_xphys2x384.py rerank_multi_exact!)
        # Base slot score = 1/(slot_rank)
        pos_by_fm: dict[str, list[int]] = defaultdict(list)
        for pos, fm in enumerate(fms):
            if fm:
                pos_by_fm[fm].append(pos)
        new_ord = list(p_ord)
        for fm, idxs in pos_by_fm.items():
            if len(idxs) < 2:
                continue
            # Compute z-scores on the EXACT SAME FULL FORMULA GROUP `idxs` regardless of keep1,
            # so toggling keep1 ONLY locks slot 0 and NEVER alters slot 2..K normalization!
            base_vals = np.array([1.0 / (i + 1) for i in idxs], dtype=np.float64)
            b_sd = float(base_vals.std())
            bz = (base_vals - float(base_vals.mean())) / (b_sd if b_sd > 1e-12 else 1.0)
            comb = np.zeros(len(idxs), dtype=np.float64)
            w_used = 0.0
            for sd_map, lam in zip(d_list, l_list):
                vals = np.array(
                    [np.nan if (sd_map.get(smis[i]) is None or not math.isfinite(sd_map.get(smis[i]))) else float(sd_map[smis[i]]) for i in idxs],
                    dtype=np.float64,
                )
                ok = np.isfinite(vals)
                if ok.sum() >= 2:
                    sd_v = float(vals[ok].std())
                    if sd_v > 1e-12:
                        zv = np.zeros(len(idxs), dtype=np.float64)
                        zv[ok] = (vals[ok] - float(vals[ok].mean())) / sd_v
                        comb += lam * zv
                        w_used += lam
            if w_used <= 0.0:
                continue
            tot = bz + comb
            if keep1 and idxs[0] == 0:
                # Lock rank-0 strictly in place; reorder ONLY positions 1..len(idxs)-1 using IDENTICAL tot scores!
                sub_order = sorted(range(1, len(idxs)), key=lambda j: (-tot[j], idxs[j]))
                reordered = [idxs[0]] + [idxs[j] for j in sub_order]
            else:
                sub_order = sorted(range(len(idxs)), key=lambda j: (-tot[j], idxs[j]))
                reordered = [idxs[j] for j in sub_order]
            for slot_pos, chosen in zip(idxs, reordered):
                new_ord[slot_pos] = chosen
        if new_ord[0] != 0:
            r1_moves += 1
            if lbls[new_ord[0]] == 1 and lbls[0] == 0:
                r1_w += 1
            elif lbls[new_ord[0]] == 0 and lbls[0] == 1:
                r1_l += 1
        ords_by_mid[ms] = new_ord
    mrrs, r25, top1 = _rank_list_mrr_vec(arm_df, ords_by_mid, mids)
    return mrrs, r25, top1, r1_moves, r1_w, r1_l


def eval_panel2_np246() -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 2: CORRECTED NP246 TOP-100 (246 mols / 230 truths, Pure FP32) ===================="]
    top100 = pd.read_parquet(CV41_DIR / "np246_top100_enriched_fp32.parquet")
    mids = sorted(top100["molecule_id"].astype(str).unique().tolist())
    assert len(mids) == 246

    # 2A. Standalone Top-100 ranking (no 6P)
    res = {"n_mols": 246, "n_reachable_truths": 230, "standalone_top100": {}, "standalone_contrasts": {}, "f7a_6p_arms": {}, "f7a_6p_contrasts": {}, "keep1_ablation": {}}
    solo_cols = {
        "FPNet_base": "fpnet_score",
        "D2_fp32": "d2_ll_fp32",
        "DNX_2seed_fp32": "dnx_2seed_fp32",
        "Blend_D2_05DNX": "blend_d2_05dnx",
        "Ctrl_D2_05FPNet": "ctrl_d2_05base",
        "Ctrl_D2_05ShufDNX": "ctrl_d2_05shuf",
    }
    solo_vecs = {}
    lines.append("  --- 2A. Standalone Top-100 Ranking (246 mols, 230 truths reachable) ---")
    for name, col in solo_cols.items():
        mrrs, r25, top1 = [], 0, 0
        for mid, g in top100.groupby("molecule_id", sort=True):
            gs = g.sort_values([col, "fpnet_rank"], ascending=[False, True], kind="mergesort").head(25)
            hits = np.where(gs["is_truth"].to_numpy(dtype=bool))[0]
            if len(hits):
                b = int(hits[0]) + 1
                mrrs.append(1.0 / b); r25 += 1; top1 += int(b == 1)
            else:
                mrrs.append(0.0)
        arr = np.asarray(mrrs, dtype=np.float64)
        solo_vecs[name] = arr
        res["standalone_top100"][name] = dict(mrr25=round(float(arr.mean()), 5), r25=r25, top1=top1)
        lines.append(f"    {name:22s}: MRR@25={arr.mean():.5f} | R@25={r25}/246 ({r25/246:.2%}) | Top1={top1}/246")

    for cname, a_k, b_k in [
        ("D2_fp32 - DNX_2seed", "D2_fp32", "DNX_2seed_fp32"),
        ("Blend_D2_05DNX - D2_fp32", "Blend_D2_05DNX", "D2_fp32"),
        ("Blend_D2_05DNX - Ctrl_D2_05FPNet", "Blend_D2_05DNX", "Ctrl_D2_05FPNet"),
        ("Ctrl_D2_05FPNet - D2_fp32", "Ctrl_D2_05FPNet", "D2_fp32"),
        ("Ctrl_D2_05ShufDNX - D2_fp32", "Ctrl_D2_05ShufDNX", "D2_fp32"),
    ]:
        pb = paired_boot(solo_vecs[a_k], solo_vecs[b_k])
        res["standalone_contrasts"][cname] = pb
        lines.append(f"    Δ({cname:34s}): {pb['delta']:+.5f} [{pb['ci95'][0]:+.5f}, {pb['ci95'][1]:+.5f}] P>0={pb['p_gt0']:.4f} ({pb['w']}W/{pb['l']}L)")

    # 2B. Arm-isolated 6P (v10, v9, v7cp, arm-specific v11) + F7a Tail Rescue (KEEP1=True)
    v10 = _load_score_pq(CV41_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    v9 = _load_score_pq(CV41_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    v7cp = _load_score_pq(CV41_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")

    arm_specs = [
        ("base_fp25", None, None, 0.00),
        ("base_fp25_w0_check", None, "d2_ll_fp32", 0.00),
        ("f7a_d2_pure6p", "d2_ll_fp32", None, 0.00),
        ("f7a_d2_w20", "d2_ll_fp32", "d2_ll_fp32", 0.20),
        ("f7a_dnx_pure6p", "dnx_2seed_fp32", None, 0.00),
        ("f7a_dnx_w20", "dnx_2seed_fp32", "dnx_2seed_fp32", 0.20),
        ("f7a_d2_05dnx_pure6p", "blend_d2_05dnx", None, 0.00),
        ("f7a_d2_05dnx_w20", "blend_d2_05dnx", "blend_d2_05dnx", 0.20),
        ("f7a_d2_05ctrl_pure6p", "ctrl_d2_05base", None, 0.00),
        ("f7a_d2_05ctrl_w20", "ctrl_d2_05base", "ctrl_d2_05base", 0.20),
        ("f7a_d2_05shuf_pure6p", "ctrl_d2_05shuf", None, 0.00),
        ("f7a_d2_05shuf_w20", "ctrl_d2_05shuf", "ctrl_d2_05shuf", 0.20),
    ]
    v11_cache = {}
    arm_df_cache = {}

    def _arm_key_for(col: str | None) -> str:
        return {
            None: "base_fp25",
            "d2_ll_fp32": "f7a_d2",
            "dnx_2seed_fp32": "f7a_dnx",
            "blend_d2_05dnx": "f7a_d2_05dnx",
            "ctrl_d2_05base": "f7a_d2_05ctrl",
            "ctrl_d2_05shuf": "f7a_d2_05shuf",
        }[col]

    arm_vecs = {}
    lines.append("\n  --- 2B. Exact 0.527-style 6P (KEEP1=True, arm-isolated v11) + F7a Tail Rescue ---")
    for label, sel_col, extra_col, w_ex in arm_specs:
        ak = _arm_key_for(sel_col)
        if ak not in arm_df_cache:
            arm_df_cache[ak] = _build_arm_25_df(top100, sel_col)
            v11_cache[ak] = _load_score_pq(CV41_SCORES / f"np246_{ak}_v11_fp32.parquet", "v11_cv")
        mrrs, r25, top1, r1m, r1w, r1l = _eval_6p_same_formula_arm(
            arm_df_cache[ak], v10, v9, v7cp, v11_cache[ak], extra_col, w_ex, keep1=True, mids=mids
        )
        assert r1m == 0, f"KEEP1 violated in {label}: r1_moves={r1m}"
        arm_vecs[label] = mrrs
        pb_base = paired_boot(mrrs, arm_vecs["base_fp25"]) if label != "base_fp25" else None
        res["f7a_6p_arms"][label] = dict(
            mrr25=round(float(mrrs.mean()), 5), r25=r25, top1=top1, r1_moves=r1m,
            vs_base=pb_base,
        )
        if pb_base is None:
            lines.append(f"    {label:24s}: MRR@25={mrrs.mean():.5f} | R@25={r25}/246 | Top1={top1}/246 | R1_moves=0")
        else:
            lines.append(
                f"    {label:24s}: MRR@25={mrrs.mean():.5f} ({pb_base['delta']:+.5f} [{pb_base['ci95'][0]:+.5f},{pb_base['ci95'][1]:+.5f}]) "
                f"| R@25={r25}/246 | {pb_base['w']}W/{pb_base['l']}L"
            )

    # Bit-exact w=0 check
    w0_diff = float(np.abs(arm_vecs["base_fp25"] - arm_vecs["base_fp25_w0_check"]).max())
    res["w0_bit_identity_max_diff"] = w0_diff
    assert w0_diff == 0.0, f"w=0 bit-identity failed: {w0_diff}"
    lines.append(f"    [Sanity] w=0 bit-identity max_abs_diff = {w0_diff:.1e} (PASS)")

    # Direct contrasts on 2B
    for cname, a_k, b_k in [
        ("f7a_d2_05dnx_w20 - f7a_d2_w20", "f7a_d2_05dnx_w20", "f7a_d2_w20"),
        ("f7a_d2_05dnx_w20 - f7a_d2_05ctrl_w20", "f7a_d2_05dnx_w20", "f7a_d2_05ctrl_w20"),
        ("f7a_d2_05dnx_w20 - f7a_d2_05shuf_w20", "f7a_d2_05dnx_w20", "f7a_d2_05shuf_w20"),
        ("f7a_d2_05ctrl_w20 - f7a_d2_w20", "f7a_d2_05ctrl_w20", "f7a_d2_w20"),
    ]:
        pb = paired_boot(arm_vecs[a_k], arm_vecs[b_k])
        res["f7a_6p_contrasts"][cname] = pb
        lines.append(f"    Δ({cname:38s}): {pb['delta']:+.5f} [{pb['ci95'][0]:+.5f}, {pb['ci95'][1]:+.5f}] ({pb['w']}W/{pb['l']}L)")

    # 2C. Separate 1-variable KEEP1=True vs KEEP1=False comparison (NO unimplemented KEEP12!)
    lines.append("\n  --- 2C. 1-Variable Ablation: KEEP1=True vs KEEP1=False (Same-Formula Unrestricted) ---")
    for label, sel_col, extra_col, w_ex in [
        ("base_fp25", None, None, 0.00),
        ("f7a_d2_w20", "d2_ll_fp32", "d2_ll_fp32", 0.20),
        ("f7a_dnx_w20", "dnx_2seed_fp32", "dnx_2seed_fp32", 0.20),
        ("f7a_d2_05dnx_w20", "blend_d2_05dnx", "blend_d2_05dnx", 0.20),
    ]:
        ak = _arm_key_for(sel_col)
        mrr_u, r25_u, top1_u, r1m_u, r1w_u, r1l_u = _eval_6p_same_formula_arm(
            arm_df_cache[ak], v10, v9, v7cp, v11_cache[ak], extra_col, w_ex, keep1=False, mids=mids
        )
        pb_k = paired_boot(mrr_u, arm_vecs[label])
        res["keep1_ablation"][label] = dict(
            keep1_true=round(float(arm_vecs[label].mean()), 5),
            keep1_false=round(float(mrr_u.mean()), 5),
            delta_unlock=pb_k,
            r1_moves=r1m_u, r1_w=r1w_u, r1_l=r1l_u,
        )
        lines.append(
            f"    {label:20s}: KEEP1=True {arm_vecs[label].mean():.5f} -> False {mrr_u.mean():.5f} "
            f"({pb_k['delta']:+.5f} [{pb_k['ci95'][0]:+.5f},{pb_k['ci95'][1]:+.5f}]) | R1={r1w_u}W/{r1l_u}L (moves={r1m_u})"
        )
    return res, lines


def eval_panel3_real_v66ag_250() -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 3: REAL V66AG REPLAY (ALL 250 MOLS x Class-1 / Class-2 / Class-3a) ===================="]
    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet")
    top100 = pd.read_parquet(CV41_DIR / "np246_top100_enriched_fp32.parquet")
    all_mids = sorted(mc["molecule"].astype(str).unique().tolist())
    assert len(all_mids) == 250

    # Pre-sort top100 scorer_keys per molecule per arm (official scorer_key!)
    # CRITICAL: include `FPNet_Top25_only` (ZERO D2, ZERO DNX!) to separate pipeline tail-injection from D2/DNX lift!
    arm_rank_cols = {
        "Base_V66AG": None,
        "FPNet_Top25_only": "fpnet_score",
        "D2_fp32": "d2_ll_fp32",
        "DNX_2seed_fp32": "dnx_2seed_fp32",
        "D2_05DNX": "blend_d2_05dnx",
        "Ctrl_D2_05FPNet": "ctrl_d2_05base",
        "Ctrl_D2_05ShufDNX": "ctrl_d2_05shuf",
    }
    pc_top25_keys: dict[str, dict[str, list[tuple[str, int]]]] = {a: {} for a in arm_rank_cols if arm_rank_cols[a] is not None}
    for mid, g in top100.groupby("molecule_id", sort=True):
        ms = str(mid)
        for a, col in arm_rank_cols.items():
            if col is None:
                continue
            gs = g.sort_values([col, "fpnet_rank"], ascending=[False, True], kind="mergesort").head(25)
            pc_top25_keys[a][ms] = list(zip(gs["scorer_key"].astype(str).tolist(), gs["is_truth"].astype(int).tolist()))

    scenarios = [
        ("Class1_ref_in_other_libs", "reference_in_other_libraries"),
        ("Class2_in_pool_no_ref", "structure_in_pool_no_reference"),
        ("Class3a_removed_from_pool", "structure_removed_from_pool"),
    ]
    modes = [
        ("unconditional_F7a", False),
        ("prereg_libmax_lt_070", True),
    ]

    res = {"n_mols": 250, "modes": {}}
    for mode_name, use_lib_guard in modes:
        lines.append(f"\n  --- Mode: {mode_name} (preserve V66AG Top-12 exact order, fill slots 13-25 from PubChem arm Top-25) ---")
        mode_res = {"scenarios": {}, "weighted_e2e": {}}
        sc_mrr_vecs: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

        for sc_label, sc_val in scenarios:
            sub = mc[mc["scenario"] == sc_val]
            by_mol = {str(m): g.sort_values("rank", kind="mergesort") for m, g in sub.groupby("molecule", sort=True, observed=True)}
            sc_out = {}
            base_vec = None
            base_r25 = 0
            lines.append(f"    [{sc_label}]")
            for a in arm_rank_cols:
                mrrs = []
                r25 = 0
                top1 = 0
                r1_changed = 0
                displaced = []
                rescued = []
                for m in all_mids:
                    g = by_mol[m]
                    g25 = g.head(25)
                    base_keys = g25["candidate_key"].astype(str).tolist()
                    base_truths = g25["is_truth"].astype(int).tolist()
                    base_hit = next((i + 1 for i, t in enumerate(base_truths) if t == 1), None)
                    lib_m = float(g["lib_max"].max())

                    if a == "Base_V66AG" or (use_lib_guard and lib_m >= 0.70) or (m not in pc_top25_keys[a]):
                        final_keys = base_keys[:25]
                        final_truths = base_truths[:25]
                    else:
                        # Preserve V66AG Top-12 exact order & membership; fill slots 13-25 from PubChem arm Top-25
                        keep_k = min(12, len(base_keys))
                        final_keys = list(base_keys[:keep_k])
                        final_truths = list(base_truths[:keep_k])
                        used = set(final_keys)
                        for sk, is_t in pc_top25_keys[a][m]:
                            if len(final_keys) >= 25:
                                break
                            if sk not in used:
                                used.add(sk)
                                final_keys.append(sk)
                                final_truths.append(is_t)
                        # Top up from remaining base slots 13..25 if <25
                        for sk, is_t in zip(base_keys[keep_k:], base_truths[keep_k:]):
                            if len(final_keys) >= 25:
                                break
                            if sk not in used:
                                used.add(sk)
                                final_keys.append(sk)
                                final_truths.append(is_t)
                        if final_keys and base_keys and final_keys[0] != base_keys[0]:
                            r1_changed += 1

                    hit = next((i + 1 for i, t in enumerate(final_truths) if t == 1), None)
                    if hit is not None:
                        mrrs.append(1.0 / hit); r25 += 1; top1 += int(hit == 1)
                    else:
                        mrrs.append(0.0)
                    if base_hit is not None and hit is None:
                        displaced.append(dict(mol=m, base_rank=base_hit, lib_max=round(lib_m, 4)))
                    elif base_hit is None and hit is not None:
                        rescued.append(dict(mol=m, new_rank=hit, lib_max=round(lib_m, 4)))

                arr = np.asarray(mrrs, dtype=np.float64)
                sc_mrr_vecs[sc_label][a] = arr
                if a == "Base_V66AG":
                    base_vec = arr
                    base_r25 = r25
                    sc_out[a] = dict(mrr25=round(float(arr.mean()), 5), r25=r25, top1=top1, r1_changed=r1_changed)
                    lines.append(f"      {a:18s}: MRR@25={arr.mean():.5f} | R@25={r25}/250 | Top1={top1}/250")
                else:
                    pb = paired_boot(arr, base_vec)
                    sc_out[a] = dict(
                        mrr25=round(float(arr.mean()), 5), r25=r25, net_r25=int(r25 - base_r25),
                        top1=top1, r1_changed=r1_changed, vs_base=pb,
                        n_displaced=len(displaced), displaced=displaced[:5],
                        n_rescued=len(rescued),
                    )
                    lines.append(
                        f"      {a:18s}: MRR@25={arr.mean():.5f} ({pb['delta']:+.5f} [{pb['ci95'][0]:+.5f},{pb['ci95'][1]:+.5f}]) "
                        f"| R@25={r25}/250 ({r25 - base_r25:+d}) | disp={len(displaced)} | R1_chg={r1_changed}"
                    )
            mode_res["scenarios"][sc_label] = sc_out

        # Direct Class-3a model-lift contrasts over FPNet_Top25_only (isolating D2/DNX from pure pipeline plumbing!)
        lines.append("    --- Class-3a Incremental Contrasts (Separating Plumbing vs D2 vs DNX) ---")
        c3_vecs = sc_mrr_vecs["Class3a_removed_from_pool"]
        mode_res["class3a_contrasts"] = {}
        for cname, ak, bk in [
            ("D2_fp32 - FPNet_Top25_only", "D2_fp32", "FPNet_Top25_only"),
            ("DNX_2seed - FPNet_Top25_only", "DNX_2seed_fp32", "FPNet_Top25_only"),
            ("D2_05DNX - FPNet_Top25_only", "D2_05DNX", "FPNet_Top25_only"),
            ("D2_05DNX - D2_fp32", "D2_05DNX", "D2_fp32"),
            ("D2_05DNX - Ctrl_D2_05FPNet", "D2_05DNX", "Ctrl_D2_05FPNet"),
            ("Ctrl_D2_05ShufDNX - FPNet_Top25_only", "Ctrl_D2_05ShufDNX", "FPNet_Top25_only"),
        ]:
            pb_c = paired_boot(c3_vecs[ak], c3_vecs[bk])
            mode_res["class3a_contrasts"][cname] = pb_c
            lines.append(
                f"      Δ({cname:36s}): {pb_c['delta']:+.5f} [{pb_c['ci95'][0]:+.5f},{pb_c['ci95'][1]:+.5f}] ({pb_c['w']}W/{pb_c['l']}L)"
            )

        # Compute realistic weighted end-to-end MRR delta (25% C1, 35% C2, 20% C3a, 20% C3b=0)
        lines.append("    --- Weighted End-to-End MRR Delta (25% C1 / 35% C2 / 20% C3a / 20% C3b=0) ---")
        for a in arm_rank_cols:
            if a == "Base_V66AG":
                continue
            d1 = sc_mrr_vecs["Class1_ref_in_other_libs"][a] - sc_mrr_vecs["Class1_ref_in_other_libs"]["Base_V66AG"]
            d2 = sc_mrr_vecs["Class2_in_pool_no_ref"][a] - sc_mrr_vecs["Class2_in_pool_no_ref"]["Base_V66AG"]
            d3 = sc_mrr_vecs["Class3a_removed_from_pool"][a] - sc_mrr_vecs["Class3a_removed_from_pool"]["Base_V66AG"]
            raw_mix = 0.25 * d1 + 0.35 * d2 + 0.20 * d3
            cons_mix = 0.25 * d1 + 0.35 * d2 + (0.20 * 0.30) * d3  # Codex 30% conservative C3a transfer
            pb_raw = paired_boot(raw_mix, np.zeros_like(raw_mix))
            pb_cons = paired_boot(cons_mix, np.zeros_like(cons_mix))
            mode_res["weighted_e2e"][a] = dict(raw_mix=pb_raw, conservative_30pct_c3a=pb_cons)
            lines.append(
                f"      {a:18s}: raw_e2e={pb_raw['delta']:+.5f} [{pb_raw['ci95'][0]:+.5f},{pb_raw['ci95'][1]:+.5f}] "
                f"| conservative(30% C3a)={pb_cons['delta']:+.5f} [{pb_cons['ci95'][0]:+.5f},{pb_cons['ci95'][1]:+.5f}]"
            )
        res["modes"][mode_name] = mode_res
    return res, lines


def eval_panel4_s20_on_real_6p() -> tuple[dict, list[str]]:
    """Blind Audit of F1 (2xS20-XPhys-Fwd384) strictly on top of kozykappa 0.527 6P (`cb`, `hard`, `np1500`)."""
    lines = ["\n==================== PANEL 4: BLIND F1 (2xS20-XPhys-Fwd384) AUDIT ON REAL 6P (`cb`, `hard`, `np1500`) ===================="]
    panels = cv3.load_base_panels()
    res = {}

    for pname, has_icegl in [("cb", True), ("hard", False), ("np1500", False)]:
        df = panels[pname]
        p_ords = cv3.compute_s12b_parent_orders(pname, df)
        jn = {n: _load_score_pq(JN_SCORES / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        x2 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s2/cv3_scores/{pname}_fwd.parquet", "xphys_fwd")
        x3 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s3/cv3_scores/{pname}_fwd.parquet", "xphys_fwd")
        ice_d = _col_dict(df, "ice") if has_icegl else None
        gl_d = _col_dict(df, "gl") if has_icegl else None

        # Average s2+s3 into F1 dict + build shuffled F1 negative control
        rng = np.random.default_rng(20261207)
        f1_d, shuf_d = {}, {}
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid)
            smis = g["smiles"].astype(str).tolist()
            d2_, d3_ = x2.get(ms, {}), x3.get(ms, {})
            vals = {}
            for s in smis:
                a_, b_ = d2_.get(s), d3_.get(s)
                if a_ is not None and b_ is not None:
                    vals[s] = 0.5 * (a_ + b_)
                elif b_ is not None:
                    vals[s] = b_
                elif a_ is not None:
                    vals[s] = a_
                else:
                    vals[s] = None
            f1_d[ms] = vals
            vs_list = [vals[s] for s in smis]
            perm = rng.permutation(len(smis))
            shuf_d[ms] = {smis[i]: vs_list[perm[i]] for i in range(len(smis))}

        mids = [str(m) for m, _ in df.groupby("molecule_id", sort=False)]
        lm_col = "library_max" if "library_max" in df.columns else ("lib_max" if "lib_max" in df.columns else None)
        lm_by_mid = df.groupby("molecule_id", sort=False)[lm_col].max().to_dict() if lm_col else {}

        def run_6p_plus(extra_dict, w_ex: float, keep1: bool, shrink_only_scale: float | None = None) -> tuple[np.ndarray, int, int, int]:
            mrrs = []
            r1m = r1w = r1l = 0
            for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
                ms = str(mid)
                smis_orig = g["smiles"].astype(str).tolist()
                fms_orig = g["formula"].astype(str).tolist()
                lbls_orig = g["label"].to_numpy(dtype=np.int64)
                smis = [smis_orig[i] for i in p_ord]
                fms = [fms_orig[i] for i in p_ord]
                lbls = [int(lbls_orig[i]) for i in p_ord]

                if has_icegl:
                    id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
                    hi = any(v is not None for v in id_.values())
                    hg = any(v is not None for v in gd_.values())
                    if hi and hg:
                        d_list, l_list = [id_, gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.25, 0.25, 0.22, 0.10, 0.10, 0.08]
                    elif hi:
                        d_list, l_list = [id_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.34, 0.26, 0.14, 0.14, 0.12]
                    elif hg:
                        d_list, l_list = [gd_, jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.34, 0.26, 0.14, 0.14, 0.12]
                    else:
                        d_list, l_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.48, 0.22, 0.16, 0.14]
                else:
                    d_list, l_list = [jn["v10_cv"].get(ms, {}), jn["v9_cv"].get(ms, {}), jn["v7cp_cv"].get(ms, {}), jn["v11_cv"].get(ms, {})], [0.48, 0.22, 0.16, 0.14]

                if shrink_only_scale is not None:
                    l_list = [x * shrink_only_scale for x in l_list]
                elif extra_dict is not None and w_ex > 0.0:
                    sc6 = 1.0 - w_ex
                    l_list = [x * sc6 for x in l_list] + [w_ex]
                    d_list = d_list + [extra_dict.get(ms, {})]

                pos_by_fm: dict[str, list[int]] = defaultdict(list)
                for pos, fm in enumerate(fms):
                    if fm:
                        pos_by_fm[fm].append(pos)
                new_ord = list(range(len(smis)))
                for fm, idxs in pos_by_fm.items():
                    if len(idxs) < 2:
                        continue
                    # Identical full-group z-normalization regardless of keep1!
                    base_vals = np.array([1.0 / (i + 1) for i in idxs], dtype=np.float64)
                    b_sd = float(base_vals.std())
                    bz = (base_vals - float(base_vals.mean())) / (b_sd if b_sd > 1e-12 else 1.0)
                    comb = np.zeros(len(idxs), dtype=np.float64)
                    w_used = 0.0
                    for sd_map, lam in zip(d_list, l_list):
                        vals = np.array(
                            [np.nan if (sd_map.get(smis[i]) is None or not math.isfinite(sd_map.get(smis[i]))) else float(sd_map[smis[i]]) for i in idxs],
                            dtype=np.float64,
                        )
                        ok = np.isfinite(vals)
                        if ok.sum() >= 2:
                            sd_v = float(vals[ok].std())
                            if sd_v > 1e-12:
                                zv = np.zeros(len(idxs), dtype=np.float64)
                                zv[ok] = (vals[ok] - float(vals[ok].mean())) / sd_v
                                comb += lam * zv
                                w_used += lam
                    if w_used <= 0.0:
                        continue
                    tot = bz + comb
                    if keep1 and idxs[0] == 0:
                        sub_order = sorted(range(1, len(idxs)), key=lambda j: (-tot[j], idxs[j]))
                        reordered = [idxs[0]] + [idxs[j] for j in sub_order]
                    else:
                        sub_order = sorted(range(len(idxs)), key=lambda j: (-tot[j], idxs[j]))
                        reordered = [idxs[j] for j in sub_order]
                    for slot_pos, chosen in zip(idxs, reordered):
                        new_ord[slot_pos] = chosen
                if new_ord[0] != 0:
                    r1m += 1
                    if lbls[new_ord[0]] == 1 and lbls[0] == 0:
                        r1w += 1
                    elif lbls[new_ord[0]] == 0 and lbls[0] == 1:
                        r1l += 1
                hits = [rk for rk, idx_p in enumerate(new_ord[:25], 1) if lbls[idx_p] == 1]
                mrrs.append(1.0 / hits[0] if hits else 0.0)
            return np.asarray(mrrs, dtype=np.float64), r1m, r1w, r1l

        v_base, _, _, _ = run_6p_plus(None, 0.0, keep1=True)
        v_f1_25, r1m_25, _, _ = run_6p_plus(f1_d, 0.25, keep1=True)
        v_f1_15, _, _, _ = run_6p_plus(f1_d, 0.15, keep1=True)
        v_shrink75, _, _, _ = run_6p_plus(None, 0.0, keep1=True, shrink_only_scale=0.75)
        v_shuf, _, _, _ = run_6p_plus(shuf_d, 0.25, keep1=True)
        v_base_u, r1m_bu, r1w_bu, r1l_bu = run_6p_plus(None, 0.0, keep1=False)
        v_f1_u, r1m_fu, r1w_fu, r1l_fu = run_6p_plus(f1_d, 0.25, keep1=False)

        assert r1m_25 == 0
        pb_25 = paired_boot(v_f1_25, v_base)
        pb_15 = paired_boot(v_f1_15, v_base)
        pb_shr = paired_boot(v_shrink75, v_base)
        pb_f1_vs_shr = paired_boot(v_f1_25, v_shrink75)
        pb_sh = paired_boot(v_shuf, v_base)
        pb_f1_vs_sh = paired_boot(v_f1_25, v_shuf)
        pb_u = paired_boot(v_f1_u, v_base_u)
        pb_keep1 = paired_boot(v_base_u, v_base)

        hi_audit = None
        if pname == "cb":
            hi_mask = np.array([float(lm_by_mid.get(m, 0.0)) >= 0.85 for m in mids], dtype=bool)
            hi_audit = paired_boot(v_f1_25[hi_mask], v_base[hi_mask])

        res[pname] = dict(
            n=len(mids),
            base_6p_keep1=round(float(v_base.mean()), 5),
            f1_w15_vs_6p=pb_15,
            f1_w25_vs_6p=pb_25,
            ctrl_shrink6p_075_vs_6p=pb_shr,
            f1_w25_vs_ctrl_shrink75=pb_f1_vs_shr,
            ctrl_shuf_w25_vs_6p=pb_sh,
            f1_w25_vs_ctrl_shuf=pb_f1_vs_sh,
            keep1_false_vs_true_on_6p=dict(pb=pb_keep1, r1_moves=r1m_bu, r1_w=r1w_bu, r1_l=r1l_bu),
            f1_w25_unrestricted_vs_6p_unrestricted=dict(pb=pb_u, r1_moves=r1m_fu, r1_w=r1w_fu, r1_l=r1l_fu),
            cb_high_lib_ge085_audit=hi_audit,
        )
        lines.append(f"  [{pname} (n={len(mids)}, Base 6P KEEP1={v_base.mean():.5f})]")
        lines.append(f"    +F1(w=0.15) KEEP1    : {v_f1_15.mean():.5f} ({pb_15['delta']:+.5f} [{pb_15['ci95'][0]:+.5f},{pb_15['ci95'][1]:+.5f}]) {pb_15['w']}W/{pb_15['l']}L")
        lines.append(f"    +F1(w=0.25) KEEP1    : {v_f1_25.mean():.5f} ({pb_25['delta']:+.5f} [{pb_25['ci95'][0]:+.5f},{pb_25['ci95'][1]:+.5f}]) {pb_25['w']}W/{pb_25['l']}L")
        lines.append(f"    Ctrl_Shrink6P(0.75)  : {v_shrink75.mean():.5f} ({pb_shr['delta']:+.5f} [{pb_shr['ci95'][0]:+.5f},{pb_shr['ci95'][1]:+.5f}]) {pb_shr['w']}W/{pb_shr['l']}L")
        lines.append(f"    Δ(F1 - Shrink6P_075) : {pb_f1_vs_shr['delta']:+.5f} [{pb_f1_vs_shr['ci95'][0]:+.5f},{pb_f1_vs_shr['ci95'][1]:+.5f}] ({pb_f1_vs_shr['w']}W/{pb_f1_vs_shr['l']}L)")
        lines.append(f"    +ShufF1(0.25) K1     : {v_shuf.mean():.5f} ({pb_sh['delta']:+.5f} [{pb_sh['ci95'][0]:+.5f},{pb_sh['ci95'][1]:+.5f}]) {pb_sh['w']}W/{pb_sh['l']}L")
        lines.append(f"    Δ(F1 - ShufF1) K1    : {pb_f1_vs_sh['delta']:+.5f} [{pb_f1_vs_sh['ci95'][0]:+.5f},{pb_f1_vs_sh['ci95'][1]:+.5f}] ({pb_f1_vs_sh['w']}W/{pb_f1_vs_sh['l']}L)")
        lines.append(f"    1-Var KEEP1=F vs T   : 6P {pb_keep1['delta']:+.5f} (moves={r1m_bu}, R1={r1w_bu}W/{r1l_bu}L) | +F1(0.25) vs 6P(F) {pb_u['delta']:+.5f} (moves={r1m_fu}, R1={r1w_fu}W/{r1l_fu}L)")
        if hi_audit is not None:
            lines.append(f"    cb high-lib>=0.85    : {hi_audit['delta']:+.5f} [{hi_audit['ci95'][0]:+.5f},{hi_audit['ci95'][1]:+.5f}] (n={hi_audit['n']})")
    return res, lines


def evaluate_gates(build_receipt: dict, p1: dict, p2: dict, p3: dict, p4: dict) -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 5: PRE-REGISTERED CODEX SECTION-4 GATE SCORECARD ===================="]
    c_fus_d2 = p1["contrasts"]["Fusion - Prod+1.0D2"]
    c_fus_cb = p1["contrasts"]["Fusion - Ctrl_Base(Prod)"]
    c_fus_cd = p1["contrasts"]["Fusion - Ctrl_D2(D2)"]

    m_lib = p3["modes"]["prereg_libmax_lt_070"]
    gates = {}
    for arm_label, p3_key in [("FPNet_Top25_only", "FPNet_Top25_only"), ("D2_only", "D2_fp32"), ("DNX_only", "DNX_2seed_fp32"), ("D2_05DNX", "D2_05DNX"), ("Ctrl_D2_05FPNet", "Ctrl_D2_05FPNet")]:
        c1 = m_lib["scenarios"]["Class1_ref_in_other_libs"][p3_key]
        c2 = m_lib["scenarios"]["Class2_in_pool_no_ref"][p3_key]
        c3 = m_lib["scenarios"]["Class3a_removed_from_pool"][p3_key]
        e2e = m_lib["weighted_e2e"][p3_key]
        g1 = (
            (c_fus_d2["ci95"][0] > 0.0 and c_fus_cb["delta"] > 0.0 and c_fus_cd["delta"] > 0.0)
            if arm_label == "D2_05DNX" else None
        )
        g2_raw = e2e["raw_mix"]["delta"] >= 0.002
        g2_cons = e2e["conservative_30pct_c3a"]["delta"] >= 0.002
        g3 = (c1["r1_changed"] == 0) and (c1["vs_base"]["delta"] >= -0.001)
        g4 = (c2["n_displaced"] <= 1) and (c2["vs_base"]["delta"] >= -0.0005)
        g5 = (c3["net_r25"] >= 10) and (c3["vs_base"]["ci95"][0] > 0.0)
        g6 = (
            p2["w0_bit_identity_max_diff"] == 0.0
            and build_receipt["step2_d2_dnx_fp32"]["d2_pass2_max_abs_diff_z"] == 0.0
            and build_receipt["step2_d2_dnx_fp32"]["dnx_pass2_max_abs_diff"] == 0.0
            and c1["r1_changed"] == 0 and c2["r1_changed"] == 0 and c3["r1_changed"] == 0
        )
        gates[arm_label] = dict(
            G1_sealed20_fusion_gt_d2_and_ctrls=g1,
            G2_e2e_raw_ge_0002=g2_raw,
            G2_e2e_cons30_ge_0002=g2_cons,
            G3_class1_safe=g3,
            G4_class2_safe=g4,
            G5_class3a_rescue=g5,
            G6_integrity_determinism=g6,
        )
        lines.append(
            f"  {arm_label:16s} | G1(s20)={str(g1):5s} | G2_raw={str(g2_raw):5s}({e2e['raw_mix']['delta']:+.5f}) "
            f"| G2_cons30={str(g2_cons):5s}({e2e['conservative_30pct_c3a']['delta']:+.5f}) "
            f"| G3(C1)={str(g3):5s} | G4(C2)={str(g4):5s}(disp={c2['n_displaced']}) "
            f"| G5(C3a)={str(g5):5s}(+{c3['net_r25']}) | G6(det)={str(g6):5s}"
        )
    return gates, lines


def main() -> None:
    t0 = time.time()
    build_receipt = json.loads((CV41_DIR / "cv41_build_receipt.json").read_text())
    p1, l1 = eval_panel1_sealed20()
    p2, l2 = eval_panel2_np246()
    p3, l3 = eval_panel3_real_v66ag_250()
    p4, l4 = eval_panel4_s20_on_real_6p()
    gates, l5 = evaluate_gates(build_receipt, p1, p2, p3, p4)

    all_lines = [
        f"CV4.1 ZERO-KNOWN-BUG RULER REPORT (elapsed {time.time()-t0:.1f}s)",
        f"Identity Map: {build_receipt['step1_identity_top100']['n_panel_mols']}/250 mols "
        f"({build_receipt['step1_identity_top100']['n_changed_keys']} changed scorer_keys) | "
        f"Top-100: {build_receipt['step1_identity_top100']['n_top100_mols']} mols / {build_receipt['step1_identity_top100']['n_top100_truths']} truths",
        f"Determinism: D2 Pass2(rev) max_diff={build_receipt['step2_d2_dnx_fp32']['d2_pass2_max_abs_diff_z']:.1e}, "
        f"DNX Pass2 max_diff={build_receipt['step2_d2_dnx_fp32']['dnx_pass2_max_abs_diff']:.1e}",
    ] + l1 + l2 + l3 + l4 + l5

    summary_txt = "\n".join(all_lines) + "\n"
    (CV41_DIR / "cv41_ruler_summary.txt").write_text(summary_txt)
    report = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        build_receipt=build_receipt,
        panel1_sealed20=p1,
        panel2_np246=p2,
        panel3_real_v66ag_250=p3,
        panel4_f1_s20_on_6p=p4,
        preregistered_gates=gates,
    )
    (CV41_DIR / "cv41_ruler_report.json").write_text(json.dumps(report, indent=2))
    print(summary_txt, flush=True)


if __name__ == "__main__":
    main()
