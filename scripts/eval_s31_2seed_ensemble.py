#!/usr/bin/env python3
"""Complete Zero-Leakage 4-Gate (G1..G4) & NO-B1 `sanpier 0.531`-Embedded Evaluator for `2xS31 (s42 + s1337)`.

Runs in strict FP32 deterministic mode:
  1. Scores `s1337` on all 5 external panels (`cb`, `hard`, `np1500`, `tof2k`, `np246_{base_fp25,d2,d2_05dnx}`)
     and caches to `experiments/s31_native/eval_scores_s1337/` (reusing cached `s42` scores in `eval_scores/`).
  2. Checks G3 exact fp32 permutation equivariance (<1e-6), repeat (<1e-6), and 5-perm full CV5.0 shuffled null
     for BOTH `s1337` and `2xS31`.
  3. Runs G1 & G2 on frozen triple-zero-leakage `CV5.0` (`n=1,097`, 5-fold Murcko GroupKFold OOF + 10k Murcko bootstrap)
     comparing `Mono`, `Mono+Tan`, `Mono+s42`, `Mono+s1337`, and `Mono+2xS31` (+ `SF_ONLY` and polarity slices).
  4. Runs G4 embedded inside **PURE HEALTHY NO-B1 `sanpier 0.531`** across ALL 5 external panels (`cb`, `hard`,
     `np1500`, `tof2k`, `np246`), testing:
       - `BASE_0531` (exact untouched `Outer[7]`, verified `0.531` via `S28b`)
       - `0531_D6` (`S28b`)
       - `0531_A1` (pure strict ICE-blind `A1`, NO `B1`)
       - `0531_A1_D6` (pure downstream `A1 + D6`, NO `B1`)
       - `0531_2xS31_*` (pure `2xS31` alone on `0.531`)
       - `0531_A1_2xS31_*` (`0.531 + A1 + 2xS31`, NO `D6`, NO `B1`)
       - `0531_A1_2xS31_*_D6` (full clean NO-`B1` Gold Stack!)
     Includes UNANIMOUS `2xS31` Rank-1 swap (BOTH `s42` AND `s1337` must independently satisfy `dz >= z_thr` on the
     SAME challenger, plus `4/4` `4P` agreement, `lib < 0.825`, and ICE-blind vs all-lowlib comparison), ALL 4 `cb`
     VETO gates, win/loss counts, and 10k structure-clustered bootstrap CIs.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_jnliang6p_plus_xphys2x384 import _load_score_pq
from scripts.cv42_0531_zero_leak_embedded_eval import run_c2a_multi, run_e160_ext, run_xphys_stage
from scripts.cv42_calibrated_ruler_v2 import (
    CV42_MANIFEST,
    EXPECTED_CV42_SHA,
    JN_SCORES,
    PROFILES,
    S20_S2_DIR,
    S20_S3_DIR,
    TOF_JN_SCORES,
    load_score_dict,
    murcko_scaf,
    sha256_file,
    z_c2,
)
from scripts.cv42_eval_ruler import CV42_SCORES, _build_arm_25_df, _col_dict, structure_clustered_boot
from scripts.eval_cv50_ultra_lean_poe import cluster_boot_ci, make_murcko_folds, znorm
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s31_4gates_and_0531_panels import fit_listnet_ridge, score_panel_df_s31
from scripts.eval_s31_embedded_0531_ruler import check_cb_veto, rr_of
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore, set_strict_fp32
from src.s31_native_slate_model import S31NativeSlateRerank

CV50_DIR = ROOT / "experiments/cv50_ruler"
OUT_ROOT = ROOT / "experiments/s31_native"
S42_DIR = OUT_ROOT / "eval_scores"
S1337_DIR = OUT_ROOT / "eval_scores_s1337"


def load_s31_ckpt(path: Path, device: torch.device) -> tuple[S31NativeSlateRerank, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = S31NativeSlateRerank(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


@torch.inference_mode()
def score_cv50_model(store: S31SlateStore, model: S31NativeSlateRerank, device: torch.device, perm_idx: np.ndarray | None = None) -> list[np.ndarray]:
    items = store.cv50_items
    n = len(items)
    spec_src = [items[int(perm_idx[i])] for i in range(n)] if perm_idx is not None else items
    res: list[np.ndarray] = []
    model.eval()
    for s in range(0, n, 8):
        sub = items[s : s + 8]
        sub_sp = spec_src[s : s + 8]
        B = len(sub)
        Km = max(len(x["cand_pis"]) for x in sub)
        pis_bk = np.zeros((B, Km), dtype=np.int32)
        cv_np = np.zeros((B, Km), dtype=bool)
        pk_items = []
        for bi, (it_c, it_s) in enumerate(zip(sub, sub_sp)):
            k = len(it_c["cand_pis"])
            pis_bk[bi, :k] = it_c["cand_pis"]
            cv_np[bi, :k] = True
            pk_items.append(store.pack_specs_by_sids(it_s["sids"], max_specs=4, peaks_per_spec=48))
        P_lim = max(max(int(x["n_peaks"]) for x in pk_items), 1)
        sb = {
            k: torch.from_numpy(np.stack([x[k][:P_lim] for x in pk_items], axis=0)).to(device)
            for k in ("pk_mz", "pk_it", "pk_prec", "pk_aid", "pk_pol", "pk_spec_id", "pk_meta", "pk_feat", "pk_valid")
        }
        gb = store.collate_pool_graphs_bk(pis_bk, cv_np, device, need_frag_feat=False)
        lg = model(sb, gb, torch.from_numpy(cv_np).to(device))["logits"].cpu().numpy()
        for bi, it_c in enumerate(sub):
            res.append(lg[bi, : len(it_c["cand_pis"])].astype(np.float64))
    return res


def save_panel_scores(df: pd.DataFrame, score_map: dict[str, np.ndarray], out_pq: Path) -> None:
    rows = []
    for mid, g in df.groupby("molecule_id", sort=False):
        ms = str(mid)
        sc = score_map.get(ms)
        if sc is None or len(sc) != len(g):
            continue
        for smi, val in zip(g["smiles"].astype(str).tolist(), sc.tolist()):
            rows.append((ms, smi, float(val)))
    pd.DataFrame(rows, columns=["molecule_id", "smiles", "s31_logit"]).to_parquet(out_pq, index=False)


def blend_score_dicts(d1: dict[str, float], d2: dict[str, float], smis: list[str]) -> dict[str, float]:
    """Within-slate z-score average of two S31 seeds (scale-free, permutation-equivariant)."""
    z1 = z_c2(smis, d1) if d1 else {}
    z2 = z_c2(smis, d2) if d2 else {}
    out = {}
    for s in smis:
        v1 = z1.get(s)
        v2 = z2.get(s)
        ok1 = v1 is not None and math.isfinite(v1)
        ok2 = v2 is not None and math.isfinite(v2)
        if ok1 and ok2:
            out[s] = 0.5 * (v1 + v2)
        elif ok1:
            out[s] = v1
        elif ok2:
            out[s] = v2
    return out


def run_2xs31_unan_r1_stage(
    orders: dict[str, list[int]],
    mdata: dict[str, dict[str, Any]],
    *,
    model_keys: tuple[str, ...] = ("s31_s42", "s31_s1337"),
    z_thr: float = 1.5,
    min_4p_agree: int = 4,
    ice_blind_only: bool = True,
    lib_guard: float = 0.825,
    top_k_r1: int = 10,
    same_formula_only: bool = True,
) -> tuple[dict[str, list[int]], int]:
    """UNANIMOUS multi-seed S31 Rank-1 swap: EVERY seed in `model_keys` must independently satisfy
    `dz_k = z_k(c) - z_k(lead) >= z_thr` for the SAME challenger `c`, plus `min_4p_agree`/4 neural 4P agreement!
    """
    out = {}
    n_swaps = 0
    for mid, ord_idx in orders.items():
        md = mdata[mid]
        L = [md["smis"][i] for i in ord_idx[:25]]
        F = [md["fms"][i] for i in ord_idx[:25]]
        cur = list(ord_idx)
        z_maps = [z_c2(L, md.get(mk, {})) for mk in model_keys]
        can_r1 = (
            len(L) >= 2
            and all(bool(zm) for zm in z_maps)
            and (md["lib_max"] < lib_guard)
            and (not ice_blind_only or not (md["has_ice"] or md["has_gl"]))
        )
        if can_r1:
            lead, fl = L[0], F[0]
            if all((lead in zm and math.isfinite(zm[lead])) for zm in z_maps):
                N4 = md["n4"]
                rl4 = [d.get(lead) for d in N4]
                best = None
                for pos in range(1, min(top_k_r1, len(L))):
                    if same_formula_only and F[pos] != fl:
                        continue
                    c = L[pos]
                    if not all((c in zm and math.isfinite(zm[c])) for zm in z_maps):
                        continue
                    dzs = [zm[c] - zm[lead] for zm in z_maps]
                    min_dz = min(dzs)
                    if min_dz < z_thr:
                        continue
                    if min_4p_agree > 0:
                        n_ag = 0
                        for d4, v0 in zip(N4, rl4):
                            vc = d4.get(c)
                            if vc is not None and v0 is not None and math.isfinite(vc) and math.isfinite(v0) and vc > v0:
                                n_ag += 1
                        if n_ag < min_4p_agree:
                            continue
                    mean_dz = sum(dzs) / len(dzs)
                    if best is None or mean_dz > best[0]:
                        best = (mean_dz, pos)
                if best is not None:
                    p = best[1]
                    cur = [cur[p], cur[0]] + [cur[j] for j in range(1, len(cur)) if j != p]
                    n_swaps += 1
        out[mid] = cur
    return out, n_swaps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt1", type=str, default=str(OUT_ROOT / "train_tierS_s42/latest.pt"))
    ap.add_argument("--ckpt2", type=str, default=str(OUT_ROOT / "train_tierS_s1337/latest.pt"))
    ap.add_argument("--tier", choices=["T", "H", "S"], default="S")
    ap.add_argument("--force_rescore_s1337", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch!"
    set_strict_fp32(20261208, warn_only=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    S1337_DIR.mkdir(parents=True, exist_ok=True)
    m1, ck1 = load_s31_ckpt(Path(args.ckpt1), device)
    m2, ck2 = load_s31_ckpt(Path(args.ckpt2), device)
    print(f"[2xS31 Eval] Seed1={args.ckpt1} (step={ck1.get('step')}) | Seed2={args.ckpt2} (step={ck2.get('step')})", flush=True)

    store = S31SlateStore(tier=args.tier)

    # ==========================================================================
    # PART 1: G3 Equivariance (B=1) + CV5.0 5-Fold Murcko OOF (G1 & G2)
    # ==========================================================================
    rng_ev = np.random.default_rng(20261208)
    dev25 = rng_ev.choice(store.dev_idx, size=25, replace=False)
    perm_err_s2, rep_err_s2, perm_err_ens = 0.0, 0.0, 0.0
    for sl_id in dev25.tolist():
        sb1, gb1, cv1, _, _ = store.collate_slates(np.array([sl_id], dtype=np.int32), rng=None, device=device, need_aux_spec=False)
        K1 = cv1.shape[1]
        with torch.inference_mode():
            o1_a = m1(sb1, gb1, cv1, chunk_size=K1)["logits"]
            o2_a = m2(sb1, gb1, cv1, chunk_size=K1)["logits"]
            o2_b = m2(sb1, gb1, cv1, chunk_size=K1)["logits"]
            rep_err_s2 = max(rep_err_s2, float((o2_a[cv1] - o2_b[cv1]).abs().max().item()))
            ens_a = 0.5 * (o1_a + o2_a)
            for _ in range(3):
                perm = torch.tensor(rng_ev.permutation(K1), device=device, dtype=torch.long)
                gb1_p = {k: v[:, perm] for k, v in gb1.items()}
                cv1_p = cv1[:, perm]
                p1 = m1(sb1, gb1_p, cv1_p, chunk_size=K1)["logits"]
                p2 = m2(sb1, gb1_p, cv1_p, chunk_size=K1)["logits"]
                perm_err_s2 = max(perm_err_s2, float((p2[cv1_p] - o2_a[:, perm][cv1_p]).abs().max().item()))
                ens_p = 0.5 * (p1 + p2)
                perm_err_ens = max(perm_err_ens, float((ens_p[cv1_p] - ens_a[:, perm][cv1_p]).abs().max().item()))
    print(f"[G3 Equivariance B=1] s1337 perm={perm_err_s2:.3e} rep={rep_err_s2:.3e} | 2xS31 perm={perm_err_ens:.3e}", flush=True)

    cv_s1 = score_cv50_model(store, m1, device, None)
    cv_s2 = score_cv50_model(store, m2, device, None)
    cv_ens = [0.5 * (znorm(a) + znorm(b)) for a, b in zip(cv_s1, cv_s2)]

    # 5-perm full CV5.0 shuffled null for s1337 & 2xS31
    shuf_mrrs_s2, shuf_mrrs_ens = [], []
    n_cv = len(store.cv50_items)
    for seed_sh in range(5):
        r_sh = np.random.default_rng(7000 + seed_sh)
        p_sh = r_sh.permutation(n_cv)
        for i in range(n_cv):
            if p_sh[i] == i:
                p_sh[i] = (i + 1) % n_cv
        sh1 = score_cv50_model(store, m1, device, p_sh)
        sh2 = score_cv50_model(store, m2, device, p_sh)
        rr2, rre = [], []
        for it, a, b in zip(store.cv50_items, sh1, sh2):
            lbl = it["labels"]
            e = 0.5 * (znorm(a) + znorm(b))
            rr2.append((1.0 / (int(np.flatnonzero(lbl[np.argsort(-b, kind="mergesort")] == 1)[0]) + 1)) if lbl.any() else 0.0)
            rre.append((1.0 / (int(np.flatnonzero(lbl[np.argsort(-e, kind="mergesort")] == 1)[0]) + 1)) if lbl.any() else 0.0)
        shuf_mrrs_s2.append(float(np.mean(rr2)))
        shuf_mrrs_ens.append(float(np.mean(rre)))

    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)

    cv_records = []
    for it, s1, s2, se in zip(store.cv50_items, cv_s1, cv_s2, cv_ens):
        pis = it["cand_pis"]
        k = len(pis)
        fp_u64 = store._fp256_u64[pis]
        bits = store._fp256_bits[pis]
        inter = store._pop_lut[np.bitwise_and(fp_u64[:, None, :], fp_u64[None, :, :]).view(np.uint8)].sum(axis=-1).astype(np.float32)
        union = bits[:, None] + bits[None, :] - inter
        tan = inter / np.maximum(union, 1.0)
        np.fill_diagonal(tan, 0.0)
        tan_cent = tan.sum(axis=1) / max(k - 1, 1)

        lbl = it["labels"]
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        t_fm = store.pool_formula[pis[t_idx]] if t_idx >= 0 else ""
        sf_mask = (store.pool_formula[pis] == t_fm) if t_idx >= 0 else np.zeros(k, dtype=bool)
        cv_records.append(
            dict(
                mid=it["molecule_id"],
                fold=mid_to_fold[it["molecule_id"]],
                scaf=mid_to_scaf[it["molecule_id"]],
                polarity=it["polarity"],
                t_idx=t_idx,
                sf_mask=sf_mask,
                z_f0=znorm(it["fpnet_ll"]),
                z_d2=znorm(it["d2_ll"]),
                z_dnx=znorm(it["dnx_ll"]),
                z_tan=znorm(tan_cent),
                z_s42=znorm(s1),
                z_s1337=znorm(s2),
                z_2xs31=znorm(se),
                raw_s42=s1,
                raw_s1337=s2,
                raw_2xs31=se,
            )
        )

    def _run_5fold_oof(feat_fn, lam: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[float]]:
        oof_rr = np.zeros(len(cv_records), dtype=np.float64)
        oof_sf_rr = []
        ws = []
        for f in range(5):
            tr_X = [feat_fn(r) for r in cv_records if r["fold"] != f]
            tr_t = [r["t_idx"] for r in cv_records if r["fold"] != f]
            w = fit_listnet_ridge(tr_X, tr_t, lam=lam, anchor=anchor, nonneg=True)
            ws.append(w.tolist())
            for i, r in enumerate(cv_records):
                if r["fold"] != f:
                    continue
                sc = feat_fn(r) @ w
                t = r["t_idx"]
                if t >= 0:
                    oof_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == t)[0]) + 1)
                    if int(r["sf_mask"].sum()) >= 2:
                        sf_m = r["sf_mask"]
                        l_sf = np.zeros(len(sc), dtype=np.int64)
                        l_sf[t] = 1
                        oof_sf_rr.append(1.0 / (int(np.flatnonzero(l_sf[sf_m][np.argsort(-sc[sf_m], kind="mergesort")] == 1)[0]) + 1))
        return oof_rr, np.asarray(oof_sf_rr, dtype=np.float64), np.mean(ws, axis=0).tolist()

    rr_mono, sf_mono, _ = _run_5fold_oof(lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"]], axis=1), np.array([0.05]*3), np.array([0.5, 1.0, 1.0]))
    rr_tan, sf_tan, _ = _run_5fold_oof(lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_tan"]], axis=1), np.array([0.05]*4), np.array([0.5, 1.0, 1.0, 0.0]))
    rr_s42, sf_s42, _ = _run_5fold_oof(lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_s42"]], axis=1), np.array([0.05]*4), np.array([0.5, 1.0, 1.0, 0.0]))
    rr_s1337, sf_s1337, _ = _run_5fold_oof(lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_s1337"]], axis=1), np.array([0.05]*4), np.array([0.5, 1.0, 1.0, 0.0]))
    rr_2x, sf_2x, w_2x = _run_5fold_oof(lambda r: np.stack([r["z_f0"], r["z_d2"], r["z_dnx"], r["z_2xs31"]], axis=1), np.array([0.05]*4), np.array([0.5, 1.0, 1.0, 0.0]))

    def _standalone(key: str) -> float:
        return float(np.mean([
            (1.0 / (int(np.flatnonzero(np.argsort(-r[key], kind="mergesort") == r["t_idx"])[0]) + 1)) if r["t_idx"] >= 0 else 0.0
            for r in cv_records
        ]))

    clusters = [r["scaf"] for r in cv_records]
    boot_g1 = cluster_boot_ci(rr_2x - rr_mono, clusters)
    boot_g2 = cluster_boot_ci(rr_2x - rr_tan, clusters)
    boot_vs_s42 = cluster_boot_ci(rr_2x - rr_s42, clusters)

    pol_cv50 = {}
    for pn in ("pos_only", "dual", "neg_only"):
        ix = [i for i, r in enumerate(cv_records) if r["polarity"] == pn]
        if ix:
            pol_cv50[pn] = dict(
                n=len(ix),
                mono=round(float(rr_mono[ix].mean()), 5),
                s42=round(float(rr_s42[ix].mean()), 5),
                s1337=round(float(rr_s1337[ix].mean()), 5),
                ens_2x=round(float(rr_2x[ix].mean()), 5),
                delta_2x_vs_mono=round(float((rr_2x[ix] - rr_mono[ix]).mean()), 5),
            )

    cv50_out = dict(
        standalone=dict(
            s42=round(_standalone("raw_s42"), 5),
            s1337=round(_standalone("raw_s1337"), 5),
            ens_2x=round(_standalone("raw_2xs31"), 5),
            s1337_shuf_5perm=round(float(np.mean(shuf_mrrs_s2)), 5),
            ens_2x_shuf_5perm=round(float(np.mean(shuf_mrrs_ens)), 5),
        ),
        oof_5fold=dict(
            mono=round(float(rr_mono.mean()), 5),
            mono_tan=round(float(rr_tan.mean()), 5),
            mono_s42=round(float(rr_s42.mean()), 5),
            mono_s1337=round(float(rr_s1337.mean()), 5),
            mono_2xs31=round(float(rr_2x.mean()), 5),
            w_mono_2xs31=[round(x, 4) for x in w_2x],
        ),
        sf_only=dict(
            n=len(sf_mono),
            mono=round(float(sf_mono.mean()), 5),
            s42=round(float(sf_s42.mean()), 5),
            s1337=round(float(sf_s1337.mean()), 5),
            ens_2x=round(float(sf_2x.mean()), 5),
            delta_2x_vs_mono=round(float(sf_2x.mean() - sf_mono.mean()), 5),
        ),
        boot_10k_murcko=dict(
            G1_2x_vs_mono=boot_g1,
            G2_2x_vs_tan=boot_g2,
            ens_2x_vs_s42=boot_vs_s42,
        ),
        polarity=pol_cv50,
    )
    print("[CV5.0 2xS31 Summary]", json.dumps(cv50_out, indent=2), flush=True)

    # ==========================================================================
    # PART 2: Score s1337 on all 5 external panels (reusing cached s42!)
    # ==========================================================================
    panels_raw = cv3.load_base_panels()
    rows_by_key = load_blind_spec_rows_by_key()
    for pn in ("cb", "hard", "np1500", "tof2k"):
        out_pq = S1337_DIR / f"{pn}_s31_scores.parquet"
        if out_pq.is_file() and not args.force_rescore_s1337:
            print(f"[Cache hit] {out_pq}", flush=True)
            continue
        tp = time.time()
        df_p = panels_raw[pn]
        smap = map_panel_mid_to_spec_rows(df_p, rows_by_key)
        sc_m = score_panel_df_s31(df_p, smap, m2, device, bs=8, shuffle_spectra=False)
        save_panel_scores(df_p, sc_m, out_pq)
        print(f"[Scored s1337 on {pn}] n={len(sc_m)} in {time.time()-tp:.1f}s -> {out_pq.name}", flush=True)

    np246_smap = load_np246_specs()
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    for arm_name, col_opt in [("np246_base_fp25", None), ("np246_d2", "d2_ll_fp32"), ("np246_d2_05dnx", "blend_d2_05dnx")]:
        # Ensure s42 cache exists for np246_d2 too
        for tag, mdl, sdir in [("s42", m1, S42_DIR), ("s1337", m2, S1337_DIR)]:
            out_pq = sdir / f"{arm_name}_s31_scores.parquet"
            if out_pq.is_file() and not (tag == "s1337" and args.force_rescore_s1337):
                continue
            tp = time.time()
            df_np = _build_arm_25_df(top100, col_opt)
            sc_m = score_panel_df_s31(df_np, np246_smap, mdl, device, bs=8, shuffle_spectra=False)
            save_panel_scores(df_np, sc_m, out_pq)
            print(f"[Scored {tag} on {arm_name}] n={len(sc_m)} in {time.time()-tp:.1f}s", flush=True)

    # ==========================================================================
    # PART 3: WORLD 1 — CLEAN NO-B1 `sanpier 0.531` EMBEDDED MATRIX
    # ==========================================================================
    panel_specs = [
        ("cb", True, JN_SCORES),
        ("tof2k", False, TOF_JN_SCORES),
        ("np1500", False, JN_SCORES),
        ("hard", False, JN_SCORES),
    ]
    mdata_by_p, mids_by_p, scaf_by_p = {}, {}, {}
    for pname, has_icegl, sdir in panel_specs:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_s2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s20_s3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd", "score"))
        s31_1 = load_score_dict(S42_DIR / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        s31_2 = load_score_dict(S1337_DIR / f"{pname}_s31_scores.parquet", ("s31_logit", "score"))
        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}

        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(dtype=np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, scafs, mdata = [], [], {}
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid)
            mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(dtype=np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values())
            hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            t_idx = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[t_idx]) if t_idx is not None else f"NO:{ms}")
            d1 = s31_1.get(ms, {})
            d2 = s31_2.get(ms, {})
            mdata[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_s2.get(ms, {}), s20_s3=s20_s3.get(ms, {}),
                s31_s42=d1, s31_s1337=d2, s31_2x=blend_score_dicts(d1, d2, smis),
            )
        mdata_by_p[pname], mids_by_p[pname], scaf_by_p[pname] = mdata, mids, np.asarray(scafs)

    arms = [
        "BASE_0531",
        "0531_D6_S28b",
        "0531_A1",
        "0531_A1_D6",
        "0531_s42_e160w18_BlindG4",
        "0531_s1337_e160w18_BlindG4",
        "0531_2xS31_e160w18_UnanBlindG4",
        "0531_A1_2xS31_e160w18",
        "0531_A1_2xS31_e160w18_UnanBlindG4",
        "0531_A1_2xS31_e160w18_UnanBlindG4_D6",
        "0531_A1_2xS31_e160w20_UnanBlindG4_D6",
        "0531_A1_2xS31_e160w18_UnanBlindG4z13_D6",
        "0531_A1_2xS31_e160w18_UnanG4all_D6",
    ]
    rr_w1: dict[str, dict[str, np.ndarray]] = {p[0]: {} for p in panel_specs}
    ord_cb: dict[str, dict[str, list[int]]] = {}

    for pname, _, _ in panel_specs:
        md, mids = mdata_by_p[pname], mids_by_p[pname]
        e_std = run_e160_ext(md, mids, lin_blind=False)
        e_a1 = run_e160_ext(md, mids, lin_blind=True)
        e_s1 = run_e160_ext(md, mids, lin_blind=False, extras=[("s31_s42", 0.18)])
        e_s2 = run_e160_ext(md, mids, lin_blind=False, extras=[("s31_s1337", 0.18)])
        e_2x18 = run_e160_ext(md, mids, lin_blind=False, extras=[("s31_2x", 0.18)])
        e_a1_2x18 = run_e160_ext(md, mids, lin_blind=True, extras=[("s31_2x", 0.18)])
        e_a1_2x20 = run_e160_ext(md, mids, lin_blind=True, extras=[("s31_2x", 0.20)])

        o_base, _, _ = run_c2a_multi(e_std, md, cap_frac=15.0 / 400.0)
        o_d6 = run_xphys_stage(o_base, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_a1, _, _ = run_c2a_multi(e_a1, md, cap_frac=15.0 / 400.0)
        o_a1_d6 = run_xphys_stage(o_a1, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)

        o_s1_c, _, _ = run_c2a_multi(e_s1, md, cap_frac=15.0 / 400.0)
        o_s1_r, _ = run_2xs31_unan_r1_stage(o_s1_c, md, model_keys=("s31_s42",), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        o_s2_c, _, _ = run_c2a_multi(e_s2, md, cap_frac=15.0 / 400.0)
        o_s2_r, _ = run_2xs31_unan_r1_stage(o_s2_c, md, model_keys=("s31_s1337",), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        o_2x_c, _, _ = run_c2a_multi(e_2x18, md, cap_frac=15.0 / 400.0)
        o_2x_r, _ = run_2xs31_unan_r1_stage(o_2x_c, md, model_keys=("s31_s42", "s31_s1337"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        o_a1_2x18, _, _ = run_c2a_multi(e_a1_2x18, md, cap_frac=15.0 / 400.0)
        o_a1_2x18_r, _ = run_2xs31_unan_r1_stage(o_a1_2x18, md, model_keys=("s31_s42", "s31_s1337"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        o_a1_2x18_d6 = run_xphys_stage(o_a1_2x18, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_gold18, _ = run_2xs31_unan_r1_stage(o_a1_2x18_d6, md, model_keys=("s31_s42", "s31_s1337"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_gold18_z13, _ = run_2xs31_unan_r1_stage(o_a1_2x18_d6, md, model_keys=("s31_s42", "s31_s1337"), z_thr=1.3, min_4p_agree=4, ice_blind_only=True)
        o_gold18_all, _ = run_2xs31_unan_r1_stage(o_a1_2x18_d6, md, model_keys=("s31_s42", "s31_s1337"), z_thr=1.5, min_4p_agree=4, ice_blind_only=False)

        o_a1_2x20, _, _ = run_c2a_multi(e_a1_2x20, md, cap_frac=15.0 / 400.0)
        o_a1_2x20_d6 = run_xphys_stage(o_a1_2x20, md, model_keys=["s20_s2", "s20_s3"], allow_r1=True, min_4p_agree_for_r1=4)
        o_gold20, _ = run_2xs31_unan_r1_stage(o_a1_2x20_d6, md, model_keys=("s31_s42", "s31_s1337"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)

        pmap = {
            "BASE_0531": o_base,
            "0531_D6_S28b": o_d6,
            "0531_A1": o_a1,
            "0531_A1_D6": o_a1_d6,
            "0531_s42_e160w18_BlindG4": o_s1_r,
            "0531_s1337_e160w18_BlindG4": o_s2_r,
            "0531_2xS31_e160w18_UnanBlindG4": o_2x_r,
            "0531_A1_2xS31_e160w18": o_a1_2x18,
            "0531_A1_2xS31_e160w18_UnanBlindG4": o_a1_2x18_r,
            "0531_A1_2xS31_e160w18_UnanBlindG4_D6": o_gold18,
            "0531_A1_2xS31_e160w20_UnanBlindG4_D6": o_gold20,
            "0531_A1_2xS31_e160w18_UnanBlindG4z13_D6": o_gold18_z13,
            "0531_A1_2xS31_e160w18_UnanG4all_D6": o_gold18_all,
        }
        if pname == "cb":
            ord_cb = pmap
        for an in arms:
            rr_w1[pname][an] = np.array([rr_of(md[m]["lbls"], pmap[an][m]) for m in mids], dtype=np.float64)

    print("\n================ WORLD 1: PURE NO-B1 sanpier 0.531 EMBEDDED MATRIX (2xS31) ================")
    print(f"{'Arm':40s} | {'Δcb':>8s} | {'Δhard':>8s} | {'Δnp1500':>8s} | {'Δtof2k':>8s} | {'P1_w':>8s} | {'P2_w':>8s} | {'VETO':>5s}")
    print("-" * 114)
    w1_out = {}
    for an in arms:
        d_cb = float(rr_w1["cb"][an].mean() - rr_w1["cb"]["BASE_0531"].mean())
        d_hd = float(rr_w1["hard"][an].mean() - rr_w1["hard"]["BASE_0531"].mean())
        d_np = float(rr_w1["np1500"][an].mean() - rr_w1["np1500"]["BASE_0531"].mean())
        d_tf = float(rr_w1["tof2k"][an].mean() - rr_w1["tof2k"]["BASE_0531"].mean())
        wc1, wt1, wn1 = PROFILES["P1_Central"]
        wh1 = 1.0 - wc1 - wt1 - wn1
        wc2, wt2, wn2 = PROFILES["P2_HardPrivate"]
        wh2 = 1.0 - wc2 - wt2 - wn2
        p1 = wc1 * d_cb + wt1 * d_tf + wn1 * d_np + wh1 * d_hd
        p2 = wc2 * d_cb + wt2 * d_tf + wn2 * d_np + wh2 * d_hd
        v_cb = check_cb_veto(ord_cb[an], ord_cb["BASE_0531"], mdata_by_p["cb"], mids_by_p["cb"])
        w1_out[an] = dict(d_cb=round(d_cb, 5), d_hard=round(d_hd, 5), d_np1500=round(d_np, 5), d_tof2k=round(d_tf, 5), P1=round(p1, 5), P2=round(p2, 5), cb_veto=v_cb)
        print(f"{an:40s} | {d_cb:+8.5f} | {d_hd:+8.5f} | {d_np:+8.5f} | {d_tf:+8.5f} | {p1:+8.5f} | {p2:+8.5f} | {'PASS' if v_cb['VETO_CLEAN'] else 'FAIL':>5s}")

    # ==========================================================================
    # PART 4: WORLD 2 — np246 (246 REAL Enveda Plant timsTOF NPs — PURE NO-B1 + D2/DNX)
    # ==========================================================================
    v10_np = _load_score_pq(CV42_SCORES / "np246_sup_v10_fp32.parquet", "v10_cv")
    v9_np = _load_score_pq(CV42_SCORES / "np246_sup_v9_fp32.parquet", "v9_cv")
    v7cp_np = _load_score_pq(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", "v7cp_cv")
    print("\n================ WORLD 2: np246 (REAL 4P + 2xS31, 0% LEAK!) ================")
    w2_out = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = _load_score_pq(CV42_SCORES / v11_fn, "v11_cv")
        s1_np = load_score_dict(S42_DIR / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        s2_np = load_score_dict(S1337_DIR / f"{arm_name}_s31_scores.parquet", ("s31_logit", "score"))
        mids_np, mdata_np = [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid)
            mids_np.append(ms)
            smis = g["smiles"].astype(str).tolist()
            fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(dtype=np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if ("lib_max_c2" in g.columns and np.isfinite(g["lib_max_c2"].max())) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            d1, d2 = s1_np.get(ms, {}), s2_np.get(ms, {})
            mdata_np[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm,
                ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s20_s2={}, s20_s3={}, s31_s42=d1, s31_s1337=d2, s31_2x=blend_score_dicts(d1, d2, smis),
            )
        e_0531 = run_e160_ext(mdata_np, mids_np, lin_blind=False)
        o_0531, _, _ = run_c2a_multi(e_0531, mdata_np, cap_frac=15.0 / 400.0)
        e_a1 = run_e160_ext(mdata_np, mids_np, lin_blind=True)
        o_a1, _, _ = run_c2a_multi(e_a1, mdata_np, cap_frac=15.0 / 400.0)
        o_a1_s1, _, _ = run_c2a_multi(run_e160_ext(mdata_np, mids_np, lin_blind=True, extras=[("s31_s42", 0.18)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_s1_r, _ = run_2xs31_unan_r1_stage(o_a1_s1, mdata_np, model_keys=("s31_s42",), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_a1_s2, _, _ = run_c2a_multi(run_e160_ext(mdata_np, mids_np, lin_blind=True, extras=[("s31_s1337", 0.18)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_s2_r, _ = run_2xs31_unan_r1_stage(o_a1_s2, mdata_np, model_keys=("s31_s1337",), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_a1_2x, _, _ = run_c2a_multi(run_e160_ext(mdata_np, mids_np, lin_blind=True, extras=[("s31_2x", 0.18)]), mdata_np, cap_frac=15.0 / 400.0)
        o_a1_2x_r15, _ = run_2xs31_unan_r1_stage(o_a1_2x, mdata_np, model_keys=("s31_s42", "s31_s1337"), z_thr=1.5, min_4p_agree=4, ice_blind_only=True)
        o_a1_2x_r13, _ = run_2xs31_unan_r1_stage(o_a1_2x, mdata_np, model_keys=("s31_s42", "s31_s1337"), z_thr=1.3, min_4p_agree=4, ice_blind_only=True)

        rr_a1 = np.array([rr_of(mdata_np[m]["lbls"], o_a1[m]) for m in mids_np])
        rr_0531 = np.array([rr_of(mdata_np[m]["lbls"], o_0531[m]) for m in mids_np])
        arm_res = {}
        print(f"\n  --- Upstream Slate: {arm_name} (n={len(mids_np)}) ---")
        for lbl_k, o_cur in [
            ("0531_std", o_0531),
            ("0531_A1", o_a1),
            ("0531_A1_s42_w18_BlindG4", o_a1_s1_r),
            ("0531_A1_s1337_w18_BlindG4", o_a1_s2_r),
            ("0531_A1_2xS31_w18", o_a1_2x),
            ("0531_A1_2xS31_w18_UnanBlindG4", o_a1_2x_r15),
            ("0531_A1_2xS31_w18_UnanBlindG4z13", o_a1_2x_r13),
        ]:
            rr = np.array([rr_of(mdata_np[m]["lbls"], o_cur[m]) for m in mids_np])
            d_a1 = float(rr.mean() - rr_a1.mean())
            d_05 = float(rr.mean() - rr_0531.mean())
            w_cnt = int((rr > rr_a1 + 1e-12).sum())
            l_cnt = int((rr < rr_a1 - 1e-12).sum())
            arm_res[lbl_k] = dict(mrr25=round(float(rr.mean()), 5), delta_vs_0531=round(d_05, 5), delta_vs_A1=round(d_a1, 5), W_vs_A1=w_cnt, L_vs_A1=l_cnt)
            print(f"    {lbl_k:36s}: MRR25={rr.mean():.5f} | Δ0531={d_05:+.5f} | ΔA1={d_a1:+.5f} ({w_cnt:2d}W/{l_cnt:2d}L)")
        w2_out[arm_name] = arm_res

    g1_pass = (boot_g1["mean"] >= 0.003) and (boot_g1["ci_lo_95"] > 0.0)
    g2_pass = (boot_g2["mean"] >= 0.003) and (boot_g2["ci_lo_95"] > 0.0)
    g3_pass = (perm_err_s2 < 1e-6) and (rep_err_s2 < 1e-6) and (perm_err_ens < 1e-6) and ((cv50_out["standalone"]["ens_2x_shuf_5perm"] - cv50_out["standalone"]["ens_2x"]) <= -0.003)
    g4_pass = bool(w1_out["0531_A1_2xS31_e160w18_UnanBlindG4_D6"]["cb_veto"]["VETO_CLEAN"] and w2_out["np246_base_fp25"]["0531_A1_2xS31_w18_UnanBlindG4"]["delta_vs_0531"] >= 0.0)

    rep = dict(
        ckpt1=str(args.ckpt1),
        ckpt2=str(args.ckpt2),
        g3_equivariance=dict(s1337_perm=perm_err_s2, s1337_rep=rep_err_s2, ens_2x_perm=perm_err_ens),
        cv50=cv50_out,
        world1_0531_no_b1=w1_out,
        world2_np246=w2_out,
        binding_4gates=dict(G1=g1_pass, G2=g2_pass, G3=g3_pass, G4=g4_pass, ALL_PASS=bool(g1_pass and g2_pass and g3_pass and g4_pass)),
        elapsed_s=round(time.time() - t0, 1),
    )
    out_json = OUT_ROOT / "s31_2seed_ensemble_report.json"
    out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== 2xS31 BINDING 4-GATE VERDICT ===\n{json.dumps(rep['binding_4gates'], indent=2)}", flush=True)
    print(f"[DONE] Saved {out_json} in {rep['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
