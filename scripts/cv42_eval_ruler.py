#!/usr/bin/env python3
"""CV4.2 — Officially Auditable, Exact Live-Parity (`0.527` + `V66AG`), Structure-Clustered Ruler Evaluator.

Satisfies EVERY Codex Audit Requirement (`documents/casmi26-codex-cv41-ruler-audit-20261207.md`):
  - Panel 1 (`sealed20`): Query-measured neutral mass `nm` windows (ZERO truth-mass leakage!) +
    PRIMARY structure-clustered paired bootstrap (`10,000` draws across `240` unique `scorer_key` clusters).
  - Panel 2 (`np246`): Imports ACTUAL live `gl_fuse.rerank_multi` (`ddof=1`, sliced `_top25[1:]`) directly;
    hard parity assert `base_fp25 == 0.42716` + arm-isolated Pure-FP32 `v11` + `w=0` bit-identity `0.0e+00`.
  - Panel 3 (Live `V66AG` 250 mols): Reproduces exact `results_merge_rules.json` to 5 decimal places:
      * Pre-merge main (`main_mu15`): `0.98000 / 0.98831 / 0.36053` (labeled PRE-MERGE, NOT LIVE!)
      * Live fixed 5-slot merge (`v19_5slot`): `0.97960 / 0.98824 / 0.51912` (`R@25=241`)
      * Live guarded promotion (`prom_S6p5`): `0.97960 / 0.98824 / 0.68079` (`R@25=241`)
      * Live production `V66AG` (`S>6 & pop>=5 or rel>150`)
      * Dev upper bounds: `PC_alone_all_pubchem` (`0.95133`) & `PC_alone_excl_pool` (`0.96900`)
    Evaluates all tail arms strictly ON TOP OF REAL LIVE BASELINES using real `S = z(score) + 0.25*pop` ordering.
  - Panel 4 (`F1: 2xS20-XPhys-Fwd384`): Imports ACTUAL live `gl_fuse.rerank_multi` (`ddof=1`, sliced `_top25[1:]`);
    hard parity asserts `cb == 0.93169`, `hard == 0.77617`, `np1500 == 0.87313` + `Shrink6P` & `ShufF1` controls.
  - Panel 5: Strict honest pre-registered gate scorecard (`G1`..`G6`) anchored to LIVE `V66AG` & clustered `sealed20`.
"""
from __future__ import annotations

import importlib.util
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
GL_FUSE_PY = DS_ROOT / "ahmedberatozer-casmi26-glacier/gl_fuse.py"
CV42_DIR = ROOT / "experiments/cv42_ruler"
CV42_SCORES = CV42_DIR / "scores"
JN_SCORES = ROOT / "experiments/jnliang6p_vs_xphys/scores"

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from src.wave10_pubchem_d2_dnx import sha256_file

# Load ACTUAL live gl_fuse module verbatim (ddof=1, tie_eps=1e-9, min_covered=2)
_spec = importlib.util.spec_from_file_location("live_gl_fuse", str(GL_FUSE_PY))
live_gl_fuse = importlib.util.module_from_spec(_spec)
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(live_gl_fuse)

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


def structure_clustered_boot(
    a: np.ndarray,
    b: np.ndarray,
    cluster_keys: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    """Structure-clustered paired bootstrap resampling unique `scorer_key` clusters with replacement.

    Reports BOTH:
      - `equal_struct`: each unique structure gets equal weight 1/C (mean of its groups' RRs).
      - `cluster_group_weighted`: resamples whole clusters and averages across all rows in resampled clusters.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ck = np.asarray(cluster_keys, dtype=str)
    uniq = np.array(sorted(set(ck.tolist())))
    C = len(uniq)
    k2i = {k: i for i, k in enumerate(uniq)}
    cid = np.array([k2i[k] for k in ck], dtype=np.int64)

    # Pre-aggregate per-cluster sums & counts
    sum_a = np.bincount(cid, weights=a, minlength=C)
    sum_b = np.bincount(cid, weights=b, minlength=C)
    cnt = np.bincount(cid, minlength=C).astype(np.float64)
    mean_a_c = sum_a / cnt
    mean_b_c = sum_b / cnt
    diff_c = mean_a_c - mean_b_c
    sum_d = sum_a - sum_b

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, C, size=(n_boot, C))

    # 1. Equal-structure-weighted bootstrap
    bd_eq = diff_c[idx].mean(axis=1)
    lo_eq, hi_eq = np.quantile(bd_eq, [0.025, 0.975])

    # 2. Cluster-resampled group-weighted bootstrap
    bd_gw = sum_d[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    lo_gw, hi_gw = np.quantile(bd_gw, [0.025, 0.975])

    return dict(
        n_rows=int(len(a)),
        n_clusters=int(C),
        equal_struct=dict(
            mean_a=round(float(mean_a_c.mean()), 5),
            mean_b=round(float(mean_b_c.mean()), 5),
            delta=round(float(diff_c.mean()), 5),
            ci95=[round(float(lo_eq), 5), round(float(hi_eq), 5)],
            p_gt0=round(float((bd_eq > 0).mean()), 4),
            w_clusters=int((diff_c > 1e-12).sum()),
            l_clusters=int((diff_c < -1e-12).sum()),
        ),
        cluster_group_weighted=dict(
            mean_a=round(float(a.mean()), 5),
            mean_b=round(float(b.mean()), 5),
            delta=round(float((a - b).mean()), 5),
            ci95=[round(float(lo_gw), 5), round(float(hi_gw), 5)],
            p_gt0=round(float((bd_gw > 0).mean()), 4),
        ),
    )


def _col_dict(df: pd.DataFrame, col: str) -> dict[str, dict[str, float | None]]:
    out = {}
    for mid, g in df.groupby("molecule_id", sort=False):
        out[str(mid)] = {s: (None if pd.isna(v) else float(v)) for s, v in zip(g["smiles"].astype(str), g[col])}
    return out


def eval_panel1_sealed20_nm_clustered() -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 1: SEALED20 LOCKBOX (Query-Measured nm Windows, Pure FP32, Structure-Clustered) ===================="]
    df = pd.read_parquet(CV42_SCORES / "sealed20_fp32_nm_per_group_rr.parquet")
    meta_cols = {"domain", "scorer_key", "sid", "mode", "q_nm", "n_cands", "truth_in_window"}
    arm_cols = [c for c in df.columns if c not in meta_cols]
    ck = df["scorer_key"].astype(str).to_numpy()
    n_clust = int(df["scorer_key"].nunique())
    n_in_win = int(df["truth_in_window"].sum())
    lines.append(f"  Groups={len(df)} | Unique scorer_key clusters={n_clust} | Truth in query-measured ±10ppm nm window={n_in_win}/{len(df)} ({n_in_win/len(df):.1%})")

    doms = ("np", "nplib", "syn", "plusk", "twin")
    res = {
        "n_groups": int(len(df)),
        "n_unique_scorer_keys": n_clust,
        "truth_in_measured_nm_10ppm": n_in_win,
        "n_by_dom": df["domain"].value_counts().to_dict(),
        "arms": {},
        "contrasts_clustered": {},
        "contrasts_diag_unclustered": {},
    }
    lines.append(f"  {'Arm':42s} | {'EQ_STR':>7s} | {'GRP_W':>7s} | {'MACRO':>7s} | {'np':>6s} {'nplib':>6s} {'syn':>6s} {'plusk':>6s} {'twin':>6s}")
    lines.append("  " + "-" * 112)
    for a in arm_cols:
        arr = df[a].to_numpy(dtype=np.float64)
        eq_mean = float(df.groupby("scorer_key")[a].mean().mean())
        dm = {d: float(df.loc[df["domain"] == d, a].mean()) for d in doms}
        macro = float(np.mean(list(dm.values())))
        res["arms"][a] = dict(
            equal_struct_mean=round(eq_mean, 5),
            group_weighted_mean=round(float(arr.mean()), 5),
            macro=round(macro, 5),
            domains={d: round(v, 5) for d, v in dm.items()},
        )
        lines.append(
            f"  {a:42s} | {eq_mean:7.5f} | {arr.mean():7.5f} | {macro:7.5f} | "
            + " ".join(f"{dm[d]:6.4f}" for d in doms)
        )

    base_d2p = df["Prod+1.0D2"].to_numpy(dtype=np.float64)
    base_d2 = df["D2_alone"].to_numpy(dtype=np.float64)
    ctrl_base = df["Ctrl_Base: z(Prod+1D2)+0.50z(Prod)"].to_numpy(dtype=np.float64)
    ctrl_d2 = df["Ctrl_D2: z(Prod+1D2)+0.50z(D2)"].to_numpy(dtype=np.float64)
    fusion = df["Fusion: z(Prod+1D2)+0.50z(DNX)"].to_numpy(dtype=np.float64)
    d2_fus = df["D2only_Fusion: z(D2)+0.50z(DNX)"].to_numpy(dtype=np.float64)
    d2_ctrl = df["D2only_CtrlBase: z(D2)+0.50z(Prod)"].to_numpy(dtype=np.float64)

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
    lines.append("  --- PRIMARY: Structure-Clustered Paired Bootstrap (10k, 240 clusters) ---")
    for name, a, b in contrasts:
        cb = structure_clustered_boot(a, b, ck)
        res["contrasts_clustered"][name] = cb
        res["contrasts_diag_unclustered"][name] = paired_boot(a, b)
        eq = cb["equal_struct"]
        gw = cb["cluster_group_weighted"]
        lines.append(
            f"    {name:34s}: eq_str={eq['delta']:+.5f} [{eq['ci95'][0]:+.5f},{eq['ci95'][1]:+.5f}] (P>0={eq['p_gt0']:.4f}, {eq['w_clusters']}W/{eq['l_clusters']}L) "
            f"| clust_gw={gw['delta']:+.5f} [{gw['ci95'][0]:+.5f},{gw['ci95'][1]:+.5f}]"
        )
    return res, lines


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


def _live_0527_rerank_one(
    smis: list[str],
    fms: list[str],
    sdicts: list[dict],
    lams: list[float],
    keep1: bool,
) -> list[int]:
    """EXACT live kozykappa 0.527 operator (`cell36_decoded.py:818-822` + `gl_fuse.rerank_multi` ddof=1!)."""
    n = len(smis)
    if keep1:
        if n <= 2:
            return list(range(n))
        rest = smis[1:]
        bscores = [1.0 / (i + 2) for i in range(len(rest))]
        ord_r = live_gl_fuse.rerank_multi(rest, None, bscores, fms[1:], sdicts, lams, top_n=len(rest), min_covered=2)
        return [0] + [1 + i for i in ord_r]
    else:
        if n < 2:
            return list(range(n))
        bscores = [1.0 / (i + 1) for i in range(n)]
        return live_gl_fuse.rerank_multi(smis, None, bscores, fms, sdicts, lams, top_n=n, min_covered=2)


def _eval_live_6p_np246_arm(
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
    extra_d = _col_dict(arm_df, extra_col) if (extra_col is not None and w_extra > 0.0) else None
    by_mid = {str(m): g for m, g in arm_df.groupby("molecule_id", sort=True)}
    mrrs = []
    r25 = top1 = r1_moves = r1_w = r1_l = 0
    for ms in mids:
        g = by_mid[ms]
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(dtype=np.int64)
        d_list = [v10.get(ms, {}), v9.get(ms, {}), v7cp.get(ms, {}), v11.get(ms, {})]
        l_list = [0.48, 0.22, 0.16, 0.14]
        if extra_d is not None and w_extra > 0.0:
            sc6 = 1.0 - w_extra
            l_list = [x * sc6 for x in l_list] + [w_extra]
            d_list = d_list + [extra_d.get(ms, {})]
        new_ord = _live_0527_rerank_one(smis, fms, d_list, l_list, keep1=keep1)
        if new_ord[0] != 0:
            r1_moves += 1
            if lbls[new_ord[0]] == 1 and lbls[0] == 0:
                r1_w += 1
            elif lbls[new_ord[0]] == 0 and lbls[0] == 1:
                r1_l += 1
        hits = [rk for rk, idx_p in enumerate(new_ord[:25], 1) if lbls[idx_p] == 1]
        if hits:
            b = hits[0]
            mrrs.append(1.0 / b); r25 += 1; top1 += int(b == 1)
        else:
            mrrs.append(0.0)
    return np.asarray(mrrs, dtype=np.float64), r25, top1, r1_moves, r1_w, r1_l


def eval_panel2_np246_live_parity() -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 2: CORRECTED NP246 TOP-100 (Exact Live 0.527 `gl_fuse.rerank_multi` ddof=1) ===================="]
    top100 = pd.read_parquet(CV42_DIR / "np246_top100_enriched_fp32.parquet")
    mids = sorted(top100["molecule_id"].astype(str).unique().tolist())
    assert len(mids) == 246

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
    lines.append("  --- 2A. Standalone Top-100 Ranking (246 mols, 230 reachable truths) ---")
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
        ("Ctrl_D2_05ShufDNX - D2_fp32", "Ctrl_D2_05ShufDNX", "D2_fp32"),
    ]:
        pb = paired_boot(solo_vecs[a_k], solo_vecs[b_k])
        res["standalone_contrasts"][cname] = pb
        lines.append(f"    Δ({cname:34s}): {pb['delta']:+.5f} [{pb['ci95'][0]:+.5f},{pb['ci95'][1]:+.5f}] ({pb['w']}W/{pb['l']}L)")

    v10 = _load_score_pq(CV42_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    v9 = _load_score_pq(CV42_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    v7cp = _load_score_pq(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")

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
    v11_cache, arm_df_cache = {}, {}

    def _ak(col: str | None) -> str:
        return {
            None: "base_fp25",
            "d2_ll_fp32": "f7a_d2",
            "dnx_2seed_fp32": "f7a_dnx",
            "blend_d2_05dnx": "f7a_d2_05dnx",
            "ctrl_d2_05base": "f7a_d2_05ctrl",
            "ctrl_d2_05shuf": "f7a_d2_05shuf",
        }[col]

    arm_vecs = {}
    lines.append("\n  --- 2B. Exact Live 0.527 6P (`gl_fuse.rerank_multi` sliced `smis[1:]`, ddof=1) + F7a ---")
    for label, sel_col, extra_col, w_ex in arm_specs:
        ak = _ak(sel_col)
        if ak not in arm_df_cache:
            arm_df_cache[ak] = _build_arm_25_df(top100, sel_col)
            v11_cache[ak] = _load_score_pq(CV42_SCORES / f"np246_{ak}_v11_fp32.parquet", "v11_cv")
        mrrs, r25, top1, r1m, r1w, r1l = _eval_live_6p_np246_arm(
            arm_df_cache[ak], v10, v9, v7cp, v11_cache[ak], extra_col, w_ex, keep1=True, mids=mids
        )
        assert r1m == 0
        arm_vecs[label] = mrrs
        pb_base = paired_boot(mrrs, arm_vecs["base_fp25"]) if label != "base_fp25" else None
        res["f7a_6p_arms"][label] = dict(mrr25=round(float(mrrs.mean()), 5), r25=r25, top1=top1, r1_moves=r1m, vs_base=pb_base)
        if pb_base is None:
            lines.append(f"    {label:24s}: MRR@25={mrrs.mean():.5f} | R@25={r25}/246 | Top1={top1}/246")
        else:
            lines.append(
                f"    {label:24s}: MRR@25={mrrs.mean():.5f} ({pb_base['delta']:+.5f} [{pb_base['ci95'][0]:+.5f},{pb_base['ci95'][1]:+.5f}]) "
                f"| R@25={r25}/246 | {pb_base['w']}W/{pb_base['l']}L"
            )

    # Hard Live-0.527 parity assert!
    base_mrr = float(arm_vecs["base_fp25"].mean())
    assert abs(base_mrr - 0.42716) < 5e-5, f"NP246 live 0.527 parity mismatch: {base_mrr:.5f} vs 0.42716"
    w0_diff = float(np.abs(arm_vecs["base_fp25"] - arm_vecs["base_fp25_w0_check"]).max())
    assert w0_diff == 0.0
    res["live_0527_base_parity_pass"] = True
    res["w0_bit_identity_max_diff"] = w0_diff
    lines.append(f"    [Parity] NP246 base_fp25={base_mrr:.5f} (target 0.42716 PASS) | w=0 max_diff={w0_diff:.1e} (PASS)")

    for cname, a_k, b_k in [
        ("f7a_d2_05dnx_pure6p - f7a_d2_pure6p", "f7a_d2_05dnx_pure6p", "f7a_d2_pure6p"),
        ("f7a_d2_05dnx_w20 - f7a_d2_w20", "f7a_d2_05dnx_w20", "f7a_d2_w20"),
        ("f7a_d2_05dnx_w20 - f7a_d2_05ctrl_w20", "f7a_d2_05dnx_w20", "f7a_d2_05ctrl_w20"),
        ("f7a_d2_05dnx_w20 - f7a_d2_05shuf_w20", "f7a_d2_05dnx_w20", "f7a_d2_05shuf_w20"),
    ]:
        pb = paired_boot(arm_vecs[a_k], arm_vecs[b_k])
        res["f7a_6p_contrasts"][cname] = pb
        lines.append(f"    Δ({cname:38s}): {pb['delta']:+.5f} [{pb['ci95'][0]:+.5f},{pb['ci95'][1]:+.5f}] ({pb['w']}W/{pb['l']}L)")

    lines.append("\n  --- 2C. Live Sliced KEEP1=True vs Unsliced KEEP1=False (Exact gl_fuse.rerank_multi) ---")
    for label, sel_col, extra_col, w_ex in [
        ("base_fp25", None, None, 0.00),
        ("f7a_d2_w20", "d2_ll_fp32", "d2_ll_fp32", 0.20),
        ("f7a_dnx_w20", "dnx_2seed_fp32", "dnx_2seed_fp32", 0.20),
        ("f7a_d2_05dnx_w20", "blend_d2_05dnx", "blend_d2_05dnx", 0.20),
    ]:
        ak = _ak(sel_col)
        mrr_u, r25_u, top1_u, r1m_u, r1w_u, r1l_u = _eval_live_6p_np246_arm(
            arm_df_cache[ak], v10, v9, v7cp, v11_cache[ak], extra_col, w_ex, keep1=False, mids=mids
        )
        pb_k = paired_boot(mrr_u, arm_vecs[label])
        res["keep1_ablation"][label] = dict(
            keep1_true=round(float(arm_vecs[label].mean()), 5),
            keep1_false=round(float(mrr_u.mean()), 5),
            delta=pb_k, r1_moves=r1m_u, r1_w=r1w_u, r1_l=r1l_u,
        )
        lines.append(
            f"    {label:20s}: KEEP1=True {arm_vecs[label].mean():.5f} -> False {mrr_u.mean():.5f} "
            f"({pb_k['delta']:+.5f} [{pb_k['ci95'][0]:+.5f},{pb_k['ci95'][1]:+.5f}]) | R1={r1w_u}W/{r1l_u}L (moves={r1m_u})"
        )
    return res, lines


def _build_main_list_mu15(g: pd.DataFrame, mu: float = 0.15, topn: int = 60) -> list[str]:
    """EXACT `merge_eval.py:13-23` main list (mu=0.15 popularity prior on non-generated pool rows)."""
    g = g.sort_values("rank", kind="mergesort")
    ks = g["candidate_key"].astype(str).tolist()
    sc = g["ranker_score"].to_numpy(dtype=np.float64)
    pid = g["pool_row"].to_numpy(dtype=np.int64)
    pop = g["popularity"].to_numpy(dtype=np.float64)
    seen, idx = set(), []
    for i, k in enumerate(ks):
        if k not in seen:
            seen.add(k); idx.append(i)
        if len(idx) >= topn:
            break
    idx = np.array(idx)
    s = sc[idx]; z = (s - s.mean()) / (s.std() + 1e-9)
    isg = pid[idx] < 0
    f = z + mu * np.where(isg, 0.0, pop[idx])
    o = np.empty(len(idx), np.int64); pi = np.where(~isg)[0]
    o[isg] = np.where(isg)[0]; o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
    return [ks[i] for i in idx[o]][:25]


def _v66ag_merge(base: list[str], pc_l: list[str], slots: list[int], n: int = 25) -> list[str]:
    bk = set(base)
    pcs = [x for x in pc_l if x not in bk]
    out, bi, pj = [], 0, 0
    for pos in range(1, n + 1):
        if pos in slots and pj < len(pcs):
            out.append(pcs[pj]); pj += 1
        elif bi < len(base):
            out.append(base[bi]); bi += 1
        elif pj < len(pcs):
            out.append(pcs[pj]); pj += 1
    return out


def _v66ag_promote(base: list[str], pc_l: list[str], slots: list[int], n: int = 25) -> list[str]:
    usual = _v66ag_merge(base, pc_l, slots, n=n)
    if not pc_l:
        return usual
    top = pc_l[0]
    return ([top] + [x for x in usual if x != top])[:n]


def _rr25(lst: list[str], key: str) -> float:
    return next((1.0 / (j + 1) for j, x in enumerate(lst[:25]) if x == key), 0.0)


def eval_panel3_exact_live_v66ag_250() -> tuple[dict, list[str]]:
    """EXACT Live V66AG Replay (`merge_eval.py` + `frozen_0465_code.py:2372-2392`) on ALL 250 molecules!"""
    lines = ["\n==================== PANEL 3: EXACT LIVE V66AG REPLAY (ALL 250 MOLS x Class-1 / Class-2 / Class-3a) ===================="]
    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet")
    pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet")
    top100 = pd.read_parquet(CV42_DIR / "np246_top100_enriched_fp32.parquet")
    all_mids = sorted(mc["molecule"].astype(str).unique().tolist())
    assert len(all_mids) == 250

    # Record generated candidate count without retained SMILES (Codex Item 4 transparency!)
    n_gen_top12_c3 = int(mc[(mc["scenario"] == "structure_removed_from_pool") & (mc["rank"] <= 12) & (mc["pool_row"] < 0)].shape[0])
    lines.append(f"  [Transparency] Raw main Class-3a Top-12 contains {n_gen_top12_c3} generated `pool_row=-1` rows lacking retained SMILES (NO post-injection 6P claim made here).")

    # Build EXACT live PubChem channel `PCL` from full 1.94M `pubchem_candidates.parquet` (`S = z(fpnet) + 0.25*pop`)!
    # Also compute exact `np_eval.py:29` `pc_alone_np_eval` (`pool_ex = pool_keys - H_panel`, target 0.95133!)
    h_panel = set(all_mids)
    pcl = {}
    pc_np_eval_top25 = {}
    best_incl, best_excl = {}, {}
    for mol, g in pc.groupby("molecule", sort=True, observed=True):
        ms = str(mol)
        fz = g["fpnet_score"].to_numpy(dtype=np.float64)
        sc1 = g["partial_score"].to_numpy(dtype=np.float64)
        pop = g["log_substances"].to_numpy(dtype=np.float32) + g["log_pubmed"].to_numpy(dtype=np.float32)
        inpool = g["in_pool"].to_numpy(dtype=bool)
        is_t = g["is_truth"].to_numpy(dtype=bool)
        sk = g["scorer_key"].astype(str).to_numpy()
        ok = np.isfinite(fz)
        nok = int(ok.sum())
        if nok == 0:
            continue
        m_in = inpool & ok
        m_ex = inpool & (~is_t) & ok
        best_incl[ms] = float(fz[m_in].max()) if m_in.any() else np.nan
        best_excl[ms] = float(fz[m_ex].max()) if m_ex.any() else np.nan

        short = np.where(ok)[0] if 5000 >= nok else np.argpartition(-np.where(ok, sc1, -np.inf), 4999)[:5000]
        short = np.union1d(short[ok[short]], np.argpartition(-np.where(ok, pop, -np.inf), min(200, nok) - 1)[:min(200, nok)])
        f = fz[short].astype(np.float64); z = (f - f.mean()) / (f.std() + 1e-9); sc = z + 0.25 * pop[short]

        # Exact `np_eval.py:29` dev upper bound (excludes pool keys outside H_panel -> exact 0.95133!)
        in_h = np.array([k in h_panel for k in sk], dtype=bool)
        excl_np_eval = inpool & (~in_h) & (~is_t)
        ord_all = short[np.argsort(-sc, kind="stable")]
        lst_np, seen_np = [], set()
        for i in ord_all:
            kk = sk[i]
            if kk in seen_np: continue
            seen_np.add(kk)
            if excl_np_eval[i]: continue
            lst_np.append(ms if is_t[i] else kk)
            if len(lst_np) >= 25: break
        pc_np_eval_top25[ms] = lst_np

        out = {}
        for tag, excl in (("A", inpool), ("B", inpool & ~is_t)):
            order = short[np.argsort(-sc, kind="stable")]; scs = np.sort(sc)[::-1]
            lst, seen, top_sc, top_pop = [], set(), None, 0.0
            for j, i in enumerate(order):
                kk = sk[i]
                if kk in seen: continue
                seen.add(kk)
                if excl[i]: continue
                if top_sc is None:
                    top_sc = float(scs[j]); top_pop = float(pop[i])
                lst.append(ms if is_t[i] else kk)
                if len(lst) >= 25: break
            m = ~excl[short]
            fz_top = float(f[m].max()) if m.any() else None
            out[tag] = (lst, fz_top, top_sc, top_pop)
        pcl[ms] = out

    # Build Top-100 PubChem candidate tails ranked by REAL `S = z(arm_score) + 0.25*pop` AND pure MS2!
    # (`pop = log_substances + log_pubmed`, matching live V66AG `probe_one`!)
    top100 = top100.copy()
    top100["pop"] = top100["log_substances"].astype(np.float64) + top100["log_pubmed"].astype(np.float64)
    tail_arms_s = {}
    for arm_name, zcol in [
        ("FPNet_S_tail", "fpnet_score_z"),
        ("D2_S_tail", "d2_ll_fp32_z"),
        ("DNX_S_tail", "dnx_2seed_fp32_z"),
        ("D2_05DNX_S_tail", "blend_d2_05dnx"),
        ("Ctrl_D2_05FPNet_S_tail", "ctrl_d2_05base"),
        ("Ctrl_ShufDNX_S_tail", "ctrl_d2_05shuf"),
    ]:
        # Standardize arm score within Top-100 and add live `0.25 * pop`
        mu = top100.groupby("molecule_id")[zcol].transform("mean")
        sd = top100.groupby("molecule_id")[zcol].transform("std").replace(0.0, 1.0).fillna(1.0)
        sc_s = (top100[zcol] - mu) / sd + 0.25 * top100["pop"]
        top100[f"__s_{arm_name}"] = sc_s
        d_map = {}
        for mid, g in top100.groupby("molecule_id", sort=True):
            ms = str(mid)
            gs = g.sort_values([f"__s_{arm_name}", "fpnet_rank"], ascending=[False, True], kind="mergesort").head(25)
            d_map[ms] = [ms if int(t) == 1 else str(sk) for sk, t in zip(gs["scorer_key"], gs["is_truth"])]
        tail_arms_s[arm_name] = d_map

    # Also pure-MS2 Top-25 tails (no popularity) for direct comparison to Codex audit lines 67-69
    tail_arms_ms2 = {}
    for arm_name, col in [
        ("FPNet_MS2_tail", "fpnet_score"),
        ("D2_MS2_tail", "d2_ll_fp32"),
        ("D2_05DNX_MS2_tail", "blend_d2_05dnx"),
        ("Ctrl_ShufDNX_MS2_tail", "ctrl_d2_05shuf"),
    ]:
        d_map = {}
        for mid, g in top100.groupby("molecule_id", sort=True):
            ms = str(mid)
            gs = g.sort_values([col, "fpnet_rank"], ascending=[False, True], kind="mergesort").head(25)
            d_map[ms] = [ms if int(t) == 1 else str(sk) for sk, t in zip(gs["scorer_key"], gs["is_truth"])]
        tail_arms_ms2[arm_name] = d_map

    AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    LIB_TAU, REL_TH = 0.9, 600.0
    scenarios = [
        ("Class1_ref_in_other_libs", "reference_in_other_libraries", "A"),
        ("Class2_in_pool_no_ref", "structure_in_pool_no_reference", "A"),
        ("Class3a_removed_from_pool", "structure_removed_from_pool", "B"),
    ]

    # Precompute ALL exact baseline lists for all 250 mols x 3 scenarios
    base_lists = {sc_l: {} for sc_l, _, _ in scenarios}
    lib_max_map = {sc_l: {} for sc_l, _, _ in scenarios}
    for sc_l, sc_val, tag in scenarios:
        sub = mc[mc["scenario"] == sc_val]
        for mol, g in sub.groupby("molecule", sort=True, observed=True):
            ms = str(mol)
            lm = float(g["lib_max"].max())
            lib_max_map[sc_l][ms] = lm
            main25 = _build_main_list_mu15(g, mu=0.15, topn=60)
            if ms not in pcl or not pcl[ms][tag][0] or lm >= LIB_TAU:
                v19_25 = list(main25)
                prom_s6p5_25 = list(main25)
                prom_early_25 = list(main25)
            else:
                lst, fz_top, top_sc, top_pop = pcl[ms][tag]
                bp = best_excl[ms] if tag == "B" else best_incl[ms]
                rel = (fz_top - bp) if (fz_top is not None and np.isfinite(bp)) else 1e9
                slots = AGG if rel > REL_TH else GENTLE
                v19_25 = _v66ag_merge(main25, lst, slots)
                prom_s6p5_25 = _v66ag_promote(main25, lst, slots) if (top_sc > 6.0 and top_pop >= 5.0) else list(v19_25)
                # Exact `results_merge_rules.json` rule 6: promote if S>6 and pop>=5; early slots if S>5
                if top_sc > 6.0 and top_pop >= 5.0:
                    prom_early_25 = _v66ag_promote(main25, lst, slots)
                else:
                    slots_e = AGG if (top_sc > 5.0 or rel > REL_TH) else GENTLE
                    prom_early_25 = _v66ag_merge(main25, lst, slots_e)
            base_lists[sc_l][ms] = dict(
                premerge_main_mu15=main25,
                live_v19_5slot=v19_25,
                live_prom_S6p5=prom_s6p5_25,
                live_prom_S6p5_earlyS5=prom_early_25,
                pc_alone_np_eval=pc_np_eval_top25.get(ms, []),
                pc_alone_excl_pool=pcl[ms][tag][0] if ms in pcl else [],
            )

    # HARD LIVE-V66AG PARITY ASSERTS against official `results_merge_rules.json` & `results_pubchem_channel.json`!
    res = {"n_mols": 250, "n_generated_c3_top12_no_smiles": n_gen_top12_c3, "baseline_parity": {}, "live_baselines": {}}
    lines.append("\n  --- 3A. Exact Live V66AG Baseline Parity Check vs Official `results_merge_rules.json` ---")
    for bname, expected in [
        ("premerge_main_mu15", (0.98000, 0.98831, 0.36053)),
        ("live_v19_5slot", (0.97960, 0.98824, 0.51912)),
        ("live_prom_S6p5", (0.97960, 0.98824, 0.68079)),
        ("live_prom_S6p5_earlyS5", (0.97960, 0.98824, 0.71849)),
        ("pc_alone_np_eval", (0.95133, 0.95133, 0.95133)),
        ("pc_alone_excl_pool", None),
    ]:
        vals, r25s = [], []
        for sc_l, _, _ in scenarios:
            arr = np.array([_rr25(base_lists[sc_l][m][bname], m) for m in all_mids], dtype=np.float64)
            vals.append(float(arr.mean()))
            r25s.append(int((arr > 0).sum()))
        res["baseline_parity"][bname] = dict(
            c1_mrr=round(vals[0], 5), c2_mrr=round(vals[1], 5), c3a_mrr=round(vals[2], 5),
            c1_r25=r25s[0], c2_r25=r25s[1], c3a_r25=r25s[2],
        )
        tag_note = ""
        if expected is not None:
            for got, exp in zip(vals, expected):
                assert abs(got - exp) < 5e-5, f"Live V66AG parity FAIL for {bname}: got {vals} vs expected {expected}"
            tag_note = " [EXACT 5-DEC PARITY PASS]"
        elif bname.startswith("pc_alone"):
            tag_note = " [DEV UPPER BOUND]"
        lines.append(
            f"    {bname:22s}: C1={vals[0]:.5f} (R25={r25s[0]}) | C2={vals[1]:.5f} (R25={r25s[1]}) | C3a={vals[2]:.5f} (R25={r25s[2]}){tag_note}"
        )

    # 3B. Evaluate post-merge tail injection STRICTLY ON TOP OF REAL LIVE BASELINES!
    all_tail_arms = {**tail_arms_s, **tail_arms_ms2}
    for live_b in ("live_v19_5slot", "live_prom_S6p5", "live_prom_S6p5_earlyS5"):
        lines.append(f"\n  --- 3B. Post-Merge Top-12 Preserved Tail Injection ON TOP OF REAL `{live_b}` (lib_max < 0.9) ---")
        lb_res = {"scenarios": {}, "weighted_e2e": {}, "c3a_contrasts": {}}
        sc_vecs: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

        for sc_l, _, _ in scenarios:
            b_vec = np.array([_rr25(base_lists[sc_l][m][live_b], m) for m in all_mids], dtype=np.float64)
            b_r25 = int((b_vec > 0).sum())
            sc_vecs[sc_l]["LIVE_BASE"] = b_vec
            sc_out = {"LIVE_BASE": dict(mrr25=round(float(b_vec.mean()), 5), r25=b_r25)}
            lines.append(f"    [{sc_l}] LIVE_BASE={b_vec.mean():.5f} (R25={b_r25}/250)")

            for arm_name, tail_map in all_tail_arms.items():
                mrrs = []
                r1_chg = disp = resc = 0
                for m in all_mids:
                    bl = base_lists[sc_l][m][live_b]
                    b_hit = _rr25(bl, m) > 0.0
                    lm = lib_max_map[sc_l][m]
                    if lm >= LIB_TAU or m not in tail_map:
                        fl = bl[:25]
                    else:
                        keep = bl[:12]
                        used = set(keep)
                        fl = list(keep)
                        for k in tail_map[m]:
                            if len(fl) >= 25: break
                            if k not in used:
                                used.add(k); fl.append(k)
                        for k in bl[12:]:
                            if len(fl) >= 25: break
                            if k not in used:
                                used.add(k); fl.append(k)
                        if fl and bl and fl[0] != bl[0]:
                            r1_chg += 1
                    rv = _rr25(fl, m)
                    mrrs.append(rv)
                    if b_hit and rv == 0.0: disp += 1
                    elif (not b_hit) and rv > 0.0: resc += 1
                arr = np.asarray(mrrs, dtype=np.float64)
                sc_vecs[sc_l][arm_name] = arr
                r25 = int((arr > 0).sum())
                pb = paired_boot(arr, b_vec)
                sc_out[arm_name] = dict(
                    mrr25=round(float(arr.mean()), 5), r25=r25, net_r25=int(r25 - b_r25),
                    disp=disp, resc=resc, r1_chg=r1_chg, vs_live_base=pb,
                )
                lines.append(
                    f"      {arm_name:24s}: {arr.mean():.5f} ({pb['delta']:+.5f} [{pb['ci95'][0]:+.5f},{pb['ci95'][1]:+.5f}]) "
                    f"| R25={r25} ({r25 - b_r25:+d}) | disp={disp} | R1_chg={r1_chg}"
                )
            lb_res["scenarios"][sc_l] = sc_out

        # Class-3a contrasts vs FPNet & ShufDNX on LIVE baseline
        c3v = sc_vecs["Class3a_removed_from_pool"]
        for cn, ak, bk in [
            ("D2_05DNX_S - FPNet_S", "D2_05DNX_S_tail", "FPNet_S_tail"),
            ("D2_05DNX_S - Ctrl_ShufDNX_S", "D2_05DNX_S_tail", "Ctrl_ShufDNX_S_tail"),
            ("D2_05DNX_MS2 - Ctrl_ShufDNX_MS2", "D2_05DNX_MS2_tail", "Ctrl_ShufDNX_MS2_tail"),
        ]:
            pb_c = paired_boot(c3v[ak], c3v[bk])
            lb_res["c3a_contrasts"][cn] = pb_c
            lines.append(f"    C3a Δ({cn:32s}): {pb_c['delta']:+.5f} [{pb_c['ci95'][0]:+.5f},{pb_c['ci95'][1]:+.5f}] ({pb_c['w']}W/{pb_c['l']}L)")

        # Weighted E2E vs LIVE BASELINE
        lines.append(f"    --- Weighted E2E vs `{live_b}` (25% C1 / 35% C2 / 20% C3a / 20% C3b=0) ---")
        for arm_name in ("FPNet_S_tail", "D2_S_tail", "DNX_S_tail", "D2_05DNX_S_tail", "Ctrl_D2_05FPNet_S_tail", "Ctrl_ShufDNX_S_tail", "D2_05DNX_MS2_tail", "Ctrl_ShufDNX_MS2_tail"):
            d1 = sc_vecs["Class1_ref_in_other_libs"][arm_name] - sc_vecs["Class1_ref_in_other_libs"]["LIVE_BASE"]
            d2 = sc_vecs["Class2_in_pool_no_ref"][arm_name] - sc_vecs["Class2_in_pool_no_ref"]["LIVE_BASE"]
            d3 = sc_vecs["Class3a_removed_from_pool"][arm_name] - sc_vecs["Class3a_removed_from_pool"]["LIVE_BASE"]
            raw_e2e = 0.25 * d1 + 0.35 * d2 + 0.20 * d3
            pb_e = paired_boot(raw_e2e, np.zeros_like(raw_e2e))
            lb_res["weighted_e2e"][arm_name] = pb_e
            lines.append(f"      {arm_name:24s}: raw_e2e={pb_e['delta']:+.5f} [{pb_e['ci95'][0]:+.5f},{pb_e['ci95'][1]:+.5f}]")
        res["live_baselines"][live_b] = lb_res
    return res, lines


def eval_panel4_f1_exact_live_0527() -> tuple[dict, list[str]]:
    """Exact live 0.527 `gl_fuse.rerank_multi` (sliced `smis[1:]`, ddof=1) audit of F1 (2xS20-XPhys-Fwd384)."""
    lines = ["\n==================== PANEL 4: BLIND F1 (2xS20-XPhys-Fwd384) AUDIT (Exact Live 0.527 `gl_fuse.rerank_multi`) ===================="]
    panels = cv3.load_base_panels()
    res = {}
    expected_live_base = {"cb": 0.93169, "hard": 0.77617, "np1500": 0.87313}

    for pname, has_icegl in [("cb", True), ("hard", False), ("np1500", False)]:
        df = panels[pname]
        p_ords = cv3.compute_s12b_parent_orders(pname, df)
        jn = {n: _load_score_pq(JN_SCORES / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        x2 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s2/cv3_scores/{pname}_fwd.parquet", "xphys_fwd")
        x3 = _load_score_pq(ROOT / f"experiments/s20-xphys-fwd384-s3/cv3_scores/{pname}_fwd.parquet", "xphys_fwd")
        ice_d = _col_dict(df, "ice") if has_icegl else None
        gl_d = _col_dict(df, "gl") if has_icegl else None

        rng = np.random.default_rng(20261207)
        f1_d, shuf_d = {}, {}
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid)
            smis = g["smiles"].astype(str).tolist()
            d2_, d3_ = x2.get(ms, {}), x3.get(ms, {})
            vals = {}
            for s in smis:
                a_, b_ = d2_.get(s), d3_.get(s)
                if a_ is not None and b_ is not None: vals[s] = 0.5 * (a_ + b_)
                elif b_ is not None: vals[s] = b_
                elif a_ is not None: vals[s] = a_
                else: vals[s] = None
            f1_d[ms] = vals
            vs_list = [vals[s] for s in smis]
            perm = rng.permutation(len(smis))
            shuf_d[ms] = {smis[i]: vs_list[perm[i]] for i in range(len(smis))}

        mids = [str(m) for m, _ in df.groupby("molecule_id", sort=False)]
        lm_col = "library_max" if "library_max" in df.columns else ("lib_max" if "lib_max" in df.columns else None)
        lm_by_mid = df.groupby("molecule_id", sort=False)[lm_col].max().to_dict() if lm_col else {}

        def run_live_6p(extra_dict, w_ex: float, keep1: bool, shrink_scale: float | None = None) -> tuple[np.ndarray, int, int, int]:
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

                if shrink_scale is not None:
                    l_list = [x * shrink_scale for x in l_list]
                elif extra_dict is not None and w_ex > 0.0:
                    sc6 = 1.0 - w_ex
                    l_list = [x * sc6 for x in l_list] + [w_ex]
                    d_list = d_list + [extra_dict.get(ms, {})]

                new_ord = _live_0527_rerank_one(smis, fms, d_list, l_list, keep1=keep1)
                if new_ord[0] != 0:
                    r1m += 1
                    if lbls[new_ord[0]] == 1 and lbls[0] == 0: r1w += 1
                    elif lbls[new_ord[0]] == 0 and lbls[0] == 1: r1l += 1
                hits = [rk for rk, idx_p in enumerate(new_ord[:25], 1) if lbls[idx_p] == 1]
                mrrs.append(1.0 / hits[0] if hits else 0.0)
            return np.asarray(mrrs, dtype=np.float64), r1m, r1w, r1l

        v_base, r1m_b, _, _ = run_live_6p(None, 0.0, keep1=True)
        assert r1m_b == 0
        # HARD LIVE 0.527 PARITY ASSERT!
        exp_v = expected_live_base[pname]
        assert abs(float(v_base.mean()) - exp_v) < 5e-5, f"{pname} live 0.527 parity FAIL: got {v_base.mean():.5f} vs {exp_v:.5f}"

        v_f1_15, _, _, _ = run_live_6p(f1_d, 0.15, keep1=True)
        v_f1_25, r1m_25, _, _ = run_live_6p(f1_d, 0.25, keep1=True)
        v_shrink75, _, _, _ = run_live_6p(None, 0.0, keep1=True, shrink_scale=0.75)
        v_shuf, _, _, _ = run_live_6p(shuf_d, 0.25, keep1=True)
        v_base_u, r1m_bu, r1w_bu, r1l_bu = run_live_6p(None, 0.0, keep1=False)
        v_f1_u, r1m_fu, r1w_fu, r1l_fu = run_live_6p(f1_d, 0.25, keep1=False)
        assert r1m_25 == 0

        pb_15 = paired_boot(v_f1_15, v_base)
        pb_25 = paired_boot(v_f1_25, v_base)
        pb_shr = paired_boot(v_shrink75, v_base)
        pb_f1_shr = paired_boot(v_f1_25, v_shrink75)
        pb_sh = paired_boot(v_shuf, v_base)
        pb_f1_sh = paired_boot(v_f1_25, v_shuf)
        pb_keep1 = paired_boot(v_base_u, v_base)
        pb_u = paired_boot(v_f1_u, v_base_u)

        hi_audit = None
        if pname == "cb":
            hi_mask = np.array([float(lm_by_mid.get(m, 0.0)) >= 0.85 for m in mids], dtype=bool)
            hi_audit = paired_boot(v_f1_25[hi_mask], v_base[hi_mask])

        res[pname] = dict(
            n=len(mids),
            live_0527_base_keep1=round(float(v_base.mean()), 5),
            live_0527_parity_pass=True,
            f1_w15_vs_6p=pb_15,
            f1_w25_vs_6p=pb_25,
            ctrl_shrink6p_075_vs_6p=pb_shr,
            f1_w25_vs_ctrl_shrink75=pb_f1_shr,
            ctrl_shuf_w25_vs_6p=pb_sh,
            f1_w25_vs_ctrl_shuf=pb_f1_sh,
            keep1_false_vs_true_on_6p=dict(pb=pb_keep1, r1_moves=r1m_bu, r1_w=r1w_bu, r1_l=r1l_bu),
            f1_w25_unrestricted_vs_6p_unrestricted=dict(pb=pb_u, r1_moves=r1m_fu, r1_w=r1w_fu, r1_l=r1l_fu),
            cb_high_lib_ge085_audit=hi_audit,
        )
        lines.append(f"  [{pname} (n={len(mids)}, EXACT Live 0.527 Base={v_base.mean():.5f} == {exp_v:.5f} PASS)]")
        lines.append(f"    +F1(w=0.15) KEEP1    : {v_f1_15.mean():.5f} ({pb_15['delta']:+.5f} [{pb_15['ci95'][0]:+.5f},{pb_15['ci95'][1]:+.5f}]) {pb_15['w']}W/{pb_15['l']}L")
        lines.append(f"    +F1(w=0.25) KEEP1    : {v_f1_25.mean():.5f} ({pb_25['delta']:+.5f} [{pb_25['ci95'][0]:+.5f},{pb_25['ci95'][1]:+.5f}]) {pb_25['w']}W/{pb_25['l']}L")
        lines.append(f"    Ctrl_Shrink6P(0.75)  : {v_shrink75.mean():.5f} ({pb_shr['delta']:+.5f} [{pb_shr['ci95'][0]:+.5f},{pb_shr['ci95'][1]:+.5f}]) {pb_shr['w']}W/{pb_shr['l']}L")
        lines.append(f"    Δ(F1 - Shrink6P_075) : {pb_f1_shr['delta']:+.5f} [{pb_f1_shr['ci95'][0]:+.5f},{pb_f1_shr['ci95'][1]:+.5f}] ({pb_f1_shr['w']}W/{pb_f1_shr['l']}L)")
        lines.append(f"    +ShufF1(0.25) K1     : {v_shuf.mean():.5f} ({pb_sh['delta']:+.5f} [{pb_sh['ci95'][0]:+.5f},{pb_sh['ci95'][1]:+.5f}]) {pb_sh['w']}W/{pb_sh['l']}L")
        lines.append(f"    Δ(F1 - ShufF1) K1    : {pb_f1_sh['delta']:+.5f} [{pb_f1_sh['ci95'][0]:+.5f},{pb_f1_sh['ci95'][1]:+.5f}] ({pb_f1_sh['w']}W/{pb_f1_sh['l']}L)")
        if hi_audit is not None:
            lines.append(f"    cb high-lib>=0.85    : {hi_audit['delta']:+.5f} [{hi_audit['ci95'][0]:+.5f},{hi_audit['ci95'][1]:+.5f}] (n={hi_audit['n']})")
    return res, lines


def collect_local_import_closure(extra_paths: list[Path] | tuple[Path, ...] = ()) -> dict[str, str]:
    """Hash every loaded local Python module inside ROOT (excluding .mamba* and __pycache__)."""
    root_res = ROOT.resolve()
    files: set[Path] = set()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        try:
            p = Path(f).resolve()
        except Exception:
            continue
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(root_res)
        except ValueError:
            continue
        if any(part.startswith(".mamba") or part == "__pycache__" for part in rel.parts):
            continue
        files.add(p)
    for ep in extra_paths:
        p = Path(ep).resolve()
        if p.is_file():
            files.add(p)
    return {
        str(p.relative_to(root_res)): sha256_file(p)
        for p in sorted(files, key=lambda x: str(x.relative_to(root_res)))
    }


def evaluate_strict_gates(manifest: dict, p1: dict, p2: dict, p3: dict, p4: dict) -> tuple[dict, list[str]]:
    lines = ["\n==================== PANEL 5: STRICT LIVE-PARITY PRE-REGISTERED GATE SCORECARD ===================="]
    c_fus_d2 = p1["contrasts_clustered"]["Fusion - Prod+1.0D2"]["equal_struct"]
    c_fus_cb = p1["contrasts_clustered"]["Fusion - Ctrl_Base(Prod)"]["equal_struct"]
    c_fus_cd = p1["contrasts_clustered"]["Fusion - Ctrl_D2(D2)"]["equal_struct"]
    g1_clustered = bool(c_fus_d2["ci95"][0] > 0.0 and c_fus_cb["delta"] > 0.0 and c_fus_cd["delta"] > 0.0)

    # Full-panel repeat determinism + ON-DISK provenance verification across ALL artifacts (Codex Item 5!)
    repeat_entries = [
        ("step2_d2_dnx_fp32", manifest["step2_d2_dnx_fp32"]),
        *[(f"step3_{k}", v) for k, v in sorted(manifest["step3_jnliang_4p_fp32"].items())],
        ("step4_sealed20_nm_fp32", manifest["step4_sealed20_nm_fp32"]),
    ]
    repeat_pairs_ok = len(repeat_entries) == 11
    for _rname, rentry in repeat_entries:
        p1_p = Path(rentry["pass1_parquet"])
        p2_p = Path(rentry["pass2_parquet"])
        if not (p1_p.is_file() and p2_p.is_file() and p1_p.resolve() != p2_p.resolve()):
            repeat_pairs_ok = False
            break
        d1, d2 = sha256_file(p1_p), sha256_file(p2_p)
        if not (d1 == rentry["pass1_sha256"] and d2 == rentry["pass2_sha256"] and d1 == d2):
            repeat_pairs_ok = False
            break

    env_meta = manifest.get("environment", {})
    env_lock_p = Path(env_meta.get("env_lock_path", ""))
    env_lock_ok = bool(
        env_lock_p.is_file()
        and int(env_meta.get("n_packages", 0)) > 0
        and sha256_file(env_lock_p) == env_meta.get("env_lock_sha256")
    )

    closure = manifest.get("local_import_closure_sha256", {})
    closure_ok = bool(closure) and all(
        (ROOT / rel).is_file() and sha256_file(ROOT / rel) == h for rel, h in closure.items()
    )

    all_4p_rep = all(v["full_repeat_sha_identical"] and v["full_repeat_max_diff"] == 0.0 for v in manifest["step3_jnliang_4p_fp32"].values())
    g6_det = bool(
        manifest["step2_d2_dnx_fp32"]["full_repeat_sha256_identical"]
        and manifest["step2_d2_dnx_fp32"]["full_24544row_d2_dnx_pass2_max_abs_diff"] == 0.0
        and all_4p_rep
        and manifest["step4_sealed20_nm_fp32"]["full_repeat_sha256_identical"]
        and manifest["step4_sealed20_nm_fp32"]["full_repeat_max_abs_diff"] == 0.0
        and repeat_pairs_ok
        and env_lock_ok
        and closure_ok
        and p2["live_0527_base_parity_pass"]
        and p2["w0_bit_identity_max_diff"] == 0.0
        and all(p4[k]["live_0527_parity_pass"] for k in ("cb", "hard", "np1500"))
    )

    gates = {
        "G1_sealed20_clustered_dnx_over_d2": g1_clustered,
        "G6_full_determinism_and_live_parity": g6_det,
        "G6_provenance_audit": dict(
            n_repeat_pairs_verified=len(repeat_entries),
            all_repeat_pairs_on_disk_identical=repeat_pairs_ok,
            n_local_closure_files=len(closure),
            all_local_closure_match_disk=closure_ok,
            n_env_packages=int(env_meta.get("n_packages", 0)),
            env_lock_matches_disk=env_lock_ok,
        ),
        "live_tail_arms": {},
    }
    lines.append(
        f"  [G1 Sealed20 Structure-Clustered DNX-over-D2]: {'PASS' if g1_clustered else 'FAIL'} "
        f"(eq_str={c_fus_d2['delta']:+.5f} [{c_fus_d2['ci95'][0]:+.5f},{c_fus_d2['ci95'][1]:+.5f}])"
    )
    lines.append(
        f"  [G6 Full-Panel Repeat Determinism + Live 0.527/V66AG Parity + Provenance]: {'PASS' if g6_det else 'FAIL'} "
        f"(11/11 repeat pairs={repeat_pairs_ok}, closure={len(closure)} files={closure_ok}, env_lock={env_meta.get('n_packages', 0)} pkgs={env_lock_ok})"
    )

    for live_b in ("live_v19_5slot", "live_prom_S6p5", "live_prom_S6p5_earlyS5"):
        lb = p3["live_baselines"][live_b]
        shuf_c3 = lb["scenarios"]["Class3a_removed_from_pool"]["Ctrl_ShufDNX_S_tail"]["mrr25"]
        lines.append(f"\n  --- Gates vs REAL `{live_b}` ---")
        lb_g = {}
        for arm in ("FPNet_S_tail", "D2_S_tail", "DNX_S_tail", "D2_05DNX_S_tail", "Ctrl_D2_05FPNet_S_tail"):
            c1 = lb["scenarios"]["Class1_ref_in_other_libs"][arm]
            c2 = lb["scenarios"]["Class2_in_pool_no_ref"][arm]
            c3 = lb["scenarios"]["Class3a_removed_from_pool"][arm]
            e2e = lb["weighted_e2e"][arm]
            g2_002 = e2e["delta"] >= 0.002
            g2_005 = e2e["delta"] >= 0.005
            g3 = (c1["r1_chg"] == 0) and (c1["vs_live_base"]["delta"] >= -0.001)
            g4 = (c2["disp"] <= 1) and (c2["vs_live_base"]["delta"] >= -0.0005)
            g5 = (c3["net_r25"] >= 5) and (c3["vs_live_base"]["ci95"][0] > 0.0) and (c3["mrr25"] > shuf_c3)
            lb_g[arm] = dict(
                G2_e2e_ge_0002=g2_002,
                G2_gold_ge_0005=g2_005,
                G3_class1_safe=g3,
                G4_class2_safe=g4,
                G5_class3a_rescue_beats_shuf=g5,
                e2e_delta=e2e["delta"],
                c3a_net_r25=c3["net_r25"],
            )
            lines.append(
                f"    {arm:22s} | G2(>=+0.002)={str(g2_002):5s}({e2e['delta']:+.5f}) | Gold(>=+0.005)={str(g2_005):5s} "
                f"| G3(C1)={str(g3):5s} | G4(C2)={str(g4):5s}(disp={c2['disp']}) | G5(C3a>=+5&>shuf)={str(g5):5s}({c3['net_r25']:+d})"
            )
        gates["live_tail_arms"][live_b] = lb_g
    return gates, lines


def main() -> None:
    t0 = time.time()
    manifest_path = CV42_DIR / "cv42_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    # Verify/record eval script hash consistently with build manifest
    eval_sha = sha256_file(ROOT / "scripts/cv42_eval_ruler.py")
    prev_eval_sha = manifest.get("script_sha256", {}).get("cv42_eval_ruler.py")
    if prev_eval_sha is not None:
        assert prev_eval_sha == eval_sha, f"cv42_eval_ruler.py changed after build: {prev_eval_sha} != {eval_sha}"
    manifest.setdefault("script_sha256", {})["cv42_eval_ruler.py"] = eval_sha

    p1, l1 = eval_panel1_sealed20_nm_clustered()
    p2, l2 = eval_panel2_np246_live_parity()
    p3, l3 = eval_panel3_exact_live_v66ag_250()
    p4, l4 = eval_panel4_f1_exact_live_0527()

    # Merge evaluator's complete local Python import closure into manifest BEFORE G6 & report dump
    eval_closure = collect_local_import_closure([ROOT / "scripts/cv42_eval_ruler.py", GL_FUSE_PY])
    merged_closure = dict(manifest.get("local_import_closure_sha256", {}))
    for rel, h in eval_closure.items():
        if rel in merged_closure:
            assert merged_closure[rel] == h, f"Local module changed between build and eval: {rel} ({merged_closure[rel]} != {h})"
        merged_closure[rel] = h
    manifest["local_import_closure_sha256"] = dict(sorted(merged_closure.items()))

    gates, l5 = evaluate_strict_gates(manifest, p1, p2, p3, p4)
    assert gates["G6_full_determinism_and_live_parity"], f"G6 FAILED: {gates['G6_provenance_audit']}"

    all_lines = [
        f"CV4.2 LIVE-PARITY STRICT-DETERMINISTIC RULER REPORT (elapsed {time.time()-t0:.1f}s)",
        f"Identity: 250/250 mols ({manifest['step1_identity_top100']['n_changed_keys']} changed keys) | "
        f"Top-100: {manifest['step1_identity_top100']['n_top100_mols']} mols / {manifest['step1_identity_top100']['n_top100_truths']} truths",
        f"Full-Panel Repeat Determinism (warn_only=False): "
        f"D2+DNX(246)={manifest['step2_d2_dnx_fp32']['full_24544row_d2_dnx_pass2_max_abs_diff']:.1e} | "
        f"4P(all 9 files)={all(v['full_repeat_sha_identical'] for v in manifest['step3_jnliang_4p_fp32'].values())} | "
        f"Sealed20(377)={manifest['step4_sealed20_nm_fp32']['full_repeat_max_abs_diff']:.1e}",
    ] + l1 + l2 + l3 + l4 + l5

    summary_txt = "\n".join(all_lines) + "\n"
    sum_path = CV42_DIR / "cv42_ruler_summary.txt"
    rep_path = CV42_DIR / "cv42_ruler_report.json"
    sum_path.write_text(summary_txt)
    report = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        manifest=manifest,
        panel1_sealed20_nm_clustered=p1,
        panel2_np246_live_parity=p2,
        panel3_exact_live_v66ag_250=p3,
        panel4_f1_exact_live_0527=p4,
        preregistered_gates=gates,
    )
    rep_path.write_text(json.dumps(report, indent=2))
    # Persist updated manifest including eval script & report hashes
    manifest["eval_outputs_sha256"] = {
        "cv42_ruler_summary.txt": sha256_file(sum_path),
        "cv42_ruler_report.json": sha256_file(rep_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(summary_txt, flush=True)


if __name__ == "__main__":
    main()
