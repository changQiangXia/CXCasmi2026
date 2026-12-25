#!/usr/bin/env python3
"""Dual-Ruler Zero-Leakage Gate Evaluator for S36-V14-Depth3-28ch-XL (cdx(max) Pre-Registered Gates).

Evaluates ANY S36-V14 checkpoint (default: final_v14_ema.pt, zero selection bias!) strictly on:
  1) CV5.0 (n=1,097 Murcko-scaffold-disjoint, 5 folds)
  2) np246 STRICT_0LEAK_202 (n=202, 159 hits) — BOTH Weak FPNet R1 AND STRONG V66AG-Sim R1
  3) Exact Shuffle-Null controls on BOTH rulers

Pre-registered cdx(max) GO/NO-GO Gates (`cdx_s36_pivot_reply.md`):
  - Gate 1 (CV5.0 solo non-inferiority): V14 >= V12 - 0.003
  - Gate 2 (np246 solo floor, branched on corr_V12): >=0.435 if corr>=0.80 else >=0.36 if corr<=0.75
  - Gate 3 (Ensemble GO using CV5.0-only bagged w_hat in {0.15, 0.25, 0.33, 0.50}, NEVER fit on np246):
      * dENS(np246) >= +0.004
      * dENS(CV5.0 val OOF) >= +0.003 with >= 4/5 folds positive
      * dENS(STRONG_V66AG_Sim_R1 e160/c2a) >= +0.001
      * MW>=450 bucket dMRR >= 0
      * shuffle-adjusted dENS - dENS_shuf >= +0.006
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.run_s32_cdx_prelock_audit as pa
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
from scripts.eval_s35_e1_factorial_0leak import cluster_boot, mrr_of_order, same_formula_keep1_rerank
from scripts.eval_s35_v12_3rulers import parse_raw_specs
from scripts.train_s31_native_slate import S31SlateStore
from src.s20_xphys_physics import unpack_frag_masks
from src.s20_xphys_scores import _collate_parsed_recs
from src.s36_v14_model import S36V14Depth3FwdXL
from src.s36_v14_physics import (
    get_ion_channel_offsets_28,
    score_forward_v14_28ch,
    smiles_to_graph_and_cleavage_v14,
)

JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def _z(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    if m.sum() < 2 or a[m].std() < 1e-8:
        return np.zeros_like(a)
    o = np.zeros_like(a)
    o[m] = (a[m] - a[m].mean()) / a[m].std()
    return o


def _rr(a: np.ndarray, lb: np.ndarray) -> tuple[float, int]:
    p = np.flatnonzero(lb == 1)
    if not len(p):
        return 0.0, 999
    ti = int(p[0])
    sv = float(a[ti]) if np.isfinite(a[ti]) else -1e9
    rk = 1 + int(np.sum(np.isfinite(a) & (a > sv)))
    return (1.0 / rk if rk <= 25 else 0.0), rk


@torch.inference_mode()
def score_items_v14(
    model: S36V14Depth3FwdXL,
    items: list[dict],
    rec_cache: dict,
    device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    model.eval()
    out = {}
    for it in items:
        ms = it["mid"]; smis = it["smis"]; specs = it["specs"]
        K_all = len(smis)
        arrs = {k: np.full(K_all, np.nan, dtype=np.float64) for k in ("c05", "c75", "c10", "ent", "bl75")}
        recs = [rec_cache.get(s) for s in smis]
        v_ix = [i for i, r in enumerate(recs) if r is not None]
        if not v_ix or not specs:
            out[ms] = arrs
            continue
        sub = [recs[i] for i in v_ix]
        K = len(sub)
        mb = _collate_parsed_recs(sub, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, g_mol, adj = model.encode_graphs(
                mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
            )
        atom_elem = mb["atom_cat"][:, :, 0]
        cgroups = defaultdict(list)
        for sp in specs:
            _, _, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t = sp
            cgroups[(aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, int(ce_kn > 0.5), round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1), round(is_t, 1))].append(sp)

        acc = {k: np.zeros(K, dtype=np.float64) for k in ("c05", "c75", "c10", "ent", "bl75")}
        n_sp = 0
        for (aid, ad_s, pol_i, ce_r, ckn_i, cs_r, st_i, pr_r, t_val), g_sps in cgroups.items():
            _, ch_act_np = get_ion_channel_offsets_28(ad_s, pol_i)
            ch_act_t = torch.from_numpy(ch_act_np).to(device).unsqueeze(0).expand(K, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cond = model.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=device),
                    torch.full((K,), float(ce_r), dtype=torch.float32, device=device),
                    torch.full((K,), float(ckn_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(cs_r), dtype=torch.float32, device=device),
                    torch.full((K,), float(st_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=device),
                    torch.full((K,), float(t_val), dtype=torch.float32, device=device),
                    torch.full((K,), float(pr_r), dtype=torch.float32, device=device),
                )
                pred_sq, fg_t = model.predict_from_graph_tokens(
                    H, mb["a_valid"], g_mol, adj, atom_elem,
                    mb["m_ret"], mb["frag_feat"], mb["f_valid"], cond, ch_act_t,
                )
            pred_np = pred_sq.float().cpu().numpy()
            fg_np = fg_t.cpu().numpy()
            for sp in g_sps:
                mz, it_sp, prec = sp[0], sp[1], sp[2]
                for ci, r in enumerate(sub):
                    fn = r["n_frags"]
                    if fn == 0: continue
                    c05, c75, c10, es = score_forward_v14_28ch(
                        mz, it_sp, prec, pol_i, ad_s,
                        r["frag_mass"], fg_np[ci, :fn, :], pred_np[ci, :fn, :],
                    )
                    acc["c05"][ci] += c05
                    acc["c75"][ci] += c75
                    acc["c10"][ci] += c10
                    acc["ent"][ci] += es
                    acc["bl75"][ci] += 0.65 * c75 + 0.35 * es
                n_sp += 1
        if n_sp > 0:
            for k in acc:
                acc[k] /= float(n_sp)
                for ci, oi in enumerate(v_ix):
                    arrs[k][oi] = float(acc[k][ci])
        out[ms] = arrs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", default="final36k")
    ap.add_argument("--out_dir", default="experiments/s36_v14_depth3_28ch_clean_s42/eval_gates")
    args = ap.parse_args()

    device = torch.device("cuda")
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    model = S36V14Depth3FwdXL(ck["cfg"]).to(device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()})
    model.eval()
    print(f"[Loaded {args.ckpt}] step={ck.get('step')} cfg={ck['cfg']}", flush=True)

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    _, _, np_specs_map, cv_specs_map = load_np246_and_cv50_spectra()

    # ==========================================================================
    # RULER 1: CV5.0 (n=1,097 Murcko-scaffold-disjoint, 5 folds) -> FIT BAGGED w_hat!
    # ==========================================================================
    print("\n" + "=" * 88)
    print(f"RULER 1: CV5.0 (n=1,097, 5 folds, 0%-leak) [{args.tag}]")
    print("=" * 88)
    st = S31SlateStore(tier="S")
    sl = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet")
    sl["molecule_id"] = sl["molecule_id"].astype(str)
    sl_by_mid = {str(m): g.sort_values("fpnet_rank", kind="mergesort") for m, g in sl.groupby("molecule_id", sort=False)}
    xp = np.load(ROOT / "experiments/s31_research_1208/cv50_xphys_scores.npz", allow_pickle=True)
    v12_cv = np.load(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/cv50_final36k_scores.npz", allow_pickle=True)["v12_c75"]
    cv50_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    cv50_mols["molecule_id"] = cv50_mols["molecule_id"].astype(str)
    scaf_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["murcko_scaf"].fillna("").astype(str)))
    fold_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["fold"].astype(str)))
    mw_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["q_nm"].astype(float)))
    pol_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["polarity"].astype(str)))

    cv_items, u_cv = [], set()
    for i, it in enumerate(st.cv50_items):
        mid = str(it["molecule_id"])
        g = sl_by_mid[mid]
        smis = g["smiles"].astype(str).tolist()
        u_cv.update(smis)
        cv_items.append(dict(
            mid=mid, smis=smis, fms=g["formula"].astype(str).tolist(), lbls=g["label"].to_numpy(np.int64),
            specs=parse_raw_specs(cv_specs_map.get(mid, [])),
            base_fp=g["fpnet_f0_ll"].to_numpy(np.float64),
            s20_2=np.asarray(xp["s20_s2"][i], dtype=np.float64),
            s20_3=np.asarray(xp["s20_s3"][i], dtype=np.float64),
            s22_1=np.asarray(xp["s22_np"][i], dtype=np.float64),
            v12=np.asarray(v12_cv[i], dtype=np.float64),
            scaf=scaf_map.get(mid, f"NO:{mid}"), fold=fold_map.get(mid, "unk"),
            mw=mw_map.get(mid, 0.0), pol=pol_map.get(mid, "unk"),
        ))

    rec_cv = {}
    u_list = sorted(u_cv)
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, r in zip(u_list, ex.map(smiles_to_graph_and_cleavage_v14, u_list, chunksize=128)):
            if r is not None:
                r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
                rec_cv[s] = r
    t0 = time.time()
    v14_cv_raw = score_items_v14(model, cv_items, rec_cv, device)
    print(f"[CV5.0] Scored {len(cv_items)} mols in {time.time()-t0:.1f}s", flush=True)

    rng = np.random.default_rng(20261210)
    v14_cv_c75 = [v14_cv_raw[it["mid"]]["c75"] for it in cv_items]
    v14_cv_shuf = [a[rng.permutation(len(a))] for a in v14_cv_c75]
    np.savez_compressed(
        out_dir / f"cv50_{args.tag}_scores.npz",
        v14_c75=np.array([a.astype(np.float32) for a in v14_cv_c75], dtype=object),
        v14_bl75=np.array([v14_cv_raw[it["mid"]]["bl75"].astype(np.float32) for it in cv_items], dtype=object),
        v14_shuf=np.array([a.astype(np.float32) for a in v14_cv_shuf], dtype=object),
    )

    solo_v14_cv = float(np.mean([_rr(v14_cv_c75[i], it["lbls"])[0] for i, it in enumerate(cv_items)]))
    solo_v12_cv = float(np.mean([_rr(it["v12"], it["lbls"])[0] for it in cv_items]))
    solo_sh_cv = float(np.mean([_rr(v14_cv_shuf[i], it["lbls"])[0] for i, it in enumerate(cv_items)]))
    corr_cv_v12 = float(np.mean([
        spearmanr(v14_cv_c75[i][np.isfinite(v14_cv_c75[i]) & np.isfinite(it["v12"])],
                  it["v12"][np.isfinite(v14_cv_c75[i]) & np.isfinite(it["v12"])]).statistic
        for i, it in enumerate(cv_items) if (np.isfinite(v14_cv_c75[i]) & np.isfinite(it["v12"])).sum() >= 5
    ]))
    print(f"  CV5.0 Solo: V14={solo_v14_cv:.5f} vs V12={solo_v12_cv:.5f} (d={solo_v14_cv-solo_v12_cv:+.5f}) | SHUF={solo_sh_cv:.5f} | corr_V12={corr_cv_v12:.4f}")

    # Pure ensemble on CV5.0: base_ens = 2xS20 + S22 + V12; bagged OOF selection of w in {0.15, 0.25, 0.33, 0.50}!
    folds = np.array([it["fold"] for it in cv_items])
    scafs_cv = [it["scaf"] for it in cv_items]
    mws_cv = np.array([it["mw"] for it in cv_items])
    uniq_folds = sorted(set(folds))
    W_GRID = [0.15, 0.25, 0.33, 0.50]

    base_ens_mrr = np.zeros(len(cv_items))
    grid_mrr = {w: np.zeros(len(cv_items)) for w in W_GRID}
    shuf_mrr = {w: np.zeros(len(cv_items)) for w in W_GRID}
    for i, it in enumerate(cv_items):
        b4 = 0.25 * _z(it["s20_2"]) + 0.25 * _z(it["s20_3"]) + 0.20 * _z(it["s22_1"]) + 0.30 * _z(it["v12"])
        base_ens_mrr[i] = _rr(b4, it["lbls"])[0]
        zb = _z(b4)
        z14 = _z(v14_cv_c75[i])
        zsh = _z(v14_cv_shuf[i])
        for w in W_GRID:
            grid_mrr[w][i] = _rr((1.0 - w) * zb + w * z14, it["lbls"])[0]
            shuf_mrr[w][i] = _rr((1.0 - w) * zb + w * zsh, it["lbls"])[0]

    oof_mrr = np.zeros(len(cv_items))
    oof_sh_mrr = np.zeros(len(cv_items))
    chosen_ws = []
    for f in uniq_folds:
        tr_m = folds != f
        va_m = folds == f
        best_w = max(W_GRID, key=lambda w: float(grid_mrr[w][tr_m].mean()))
        chosen_ws.append(best_w)
        oof_mrr[va_m] = grid_mrr[best_w][va_m]
        oof_sh_mrr[va_m] = shuf_mrr[best_w][va_m]
    w_hat = float(np.median(chosen_ws))
    # Snap w_hat to nearest grid point (bagged)
    w_hat_snap = min(W_GRID, key=lambda w: abs(w - w_hat))
    d_cv_oof = oof_mrr - base_ens_mrr
    d_cv_sh = oof_sh_mrr - base_ens_mrr
    b_cv_oof = cluster_boot(d_cv_oof, scafs_cv)
    cv_by_f = {f: round(float(d_cv_oof[folds == f].mean()), 5) for f in uniq_folds}
    pf_cv = sum(v > 0 for v in cv_by_f.values())
    print(f"  CV5.0 Bagged OOF w_chosen={chosen_ws} -> w_hat={w_hat_snap:.2f} | BaseENS={base_ens_mrr.mean():.5f} -> +V14={oof_mrr.mean():.5f} (d={b_cv_oof['delta']:+.5f} CI={b_cv_oof['ci95']} p={b_cv_oof['p_gt_0']:.4f} folds={pf_cv}/5) | SHUF={d_cv_sh.mean():+.5f}")

    # End-to-End KEEP1 R2..25 on CV5.0
    e2e_base_cv = np.array([
        mrr_of_order(
            same_formula_keep1_rerank(list(range(len(it["smis"]))), it["fms"],
                                      [it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"], it["v12"]],
                                      [1.0, 0.5, 0.5, 0.35, 0.65]),
            it["lbls"].tolist(),
        ) for it in cv_items
    ])
    e2e_v14_cv = np.array([
        mrr_of_order(
            same_formula_keep1_rerank(list(range(len(it["smis"]))), it["fms"],
                                      [it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"], it["v12"], v14_cv_c75[i]],
                                      [1.0, 0.5, 0.5, 0.35, 0.65 * (1.0 - w_hat_snap), 0.65 * w_hat_snap + 0.35]),
            it["lbls"].tolist(),
        ) for i, it in enumerate(cv_items)
    ])
    d_e2e_cv = e2e_v14_cv - e2e_base_cv
    b_e2e_cv = cluster_boot(d_e2e_cv, scafs_cv)
    pf_e2e_cv = sum(float(d_e2e_cv[folds == f].mean()) > 0 for f in uniq_folds)
    print(f"  CV5.0 E2E KEEP1: Base={e2e_base_cv.mean():.5f} -> +V14={e2e_v14_cv.mean():.5f} (d={b_e2e_cv['delta']:+.5f} CI={b_e2e_cv['ci95']} p={b_e2e_cv['p_gt_0']:.4f} folds={pf_e2e_cv}/5)")

    # ==========================================================================
    # RULER 2: np246 STRICT_0LEAK_202 (n=202, 159 hits) USING FROZEN w_hat_snap!
    # ==========================================================================
    print("\n" + "=" * 88)
    print(f"RULER 2: np246 STRICT_0LEAK_202 (n=202, 159 hits) — FROZEN w_hat={w_hat_snap:.2f} [{args.tag}]")
    print("=" * 88)
    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df25 = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
    v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}

    np_items, u_np = [], set()
    for mid, g in df25.groupby("molecule_id", sort=False):
        ms = str(mid)
        if ms[:14] not in jn_excl: continue
        smis = g["smiles"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64)
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        u_np.update(smis)
        np_items.append(dict(
            mid=ms, smis=smis, fms=g["formula"].astype(str).tolist(), lbls=lbls,
            lib_max=float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0,
            specs=parse_raw_specs(np_specs_map.get(ms, [])),
            scaf=pa.murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}",
            pol=str(g["polarity"].iloc[0]), mw=float(g["exact_mass"].median()),
            v10=np.array([float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            v9=np.array([float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            v12=np.array([float(v12_np.get(ms, {}).get(s, np.nan)) for s in smis]),
            fpnet=g["fpnet_score"].to_numpy(np.float64),
            d2=g["d2_ll_fp32"].to_numpy(np.float64),
            dnx=g["dnx_2seed_fp32"].to_numpy(np.float64),
            log_sub=g["log_substances"].fillna(0.0).to_numpy(np.float64),
            np_flags=g["np_flags"].fillna(0.0).to_numpy(np.float64),
        ))

    rec_np = {}
    u_list = sorted(u_np)
    with ProcessPoolExecutor(max_workers=12) as ex:
        for s, r in zip(u_list, ex.map(smiles_to_graph_and_cleavage_v14, u_list, chunksize=64)):
            if r is not None:
                r["m_ret_np"] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], r["n_atoms"])
                rec_np[s] = r
    v14_np_raw = score_items_v14(model, np_items, rec_np, device)

    rows = []
    for it in np_items:
        a = v14_np_raw[it["mid"]]
        for i, s in enumerate(it["smis"]):
            if np.isfinite(a["c75"][i]):
                rows.append({"molecule_id": it["mid"], "smiles": s, "v14_c75": float(a["c75"][i]), "v14_bl75": float(a["bl75"][i]), "v14_ent": float(a["ent"][i])})
    pd.DataFrame(rows).to_parquet(out_dir / f"np246_{args.tag}_scores.parquet", index=False)

    # Shuffle spectrum permutation
    v14_np_sh = {}
    for it in np_items:
        c = v14_np_raw[it["mid"]]["c75"].copy()
        v14_np_sh[it["mid"]] = c[rng.permutation(len(c))]

    m_v14, m_v12, m_sh, m_e3, m_e4, m_e4sh = [], [], [], [], [], []
    mw450_e3, mw450_e4, mw650_v14, mw650_v12 = [], [], [], []
    c12_np, c10_np, hit_scafs = [], [], []
    np_md, strong_md = {}, {}
    mids_np = [it["mid"] for it in np_items]
    scafs_np = [it["scaf"] for it in np_items]

    for it in np_items:
        ms = it["mid"]; smis = it["smis"]
        s14 = v14_np_raw[ms]["c75"]
        s14_sh = v14_np_sh[ms]
        for ref_a, cl in ((it["v12"], c12_np), (it["v10"], c10_np)):
            ok = np.isfinite(s14) & np.isfinite(ref_a)
            if ok.sum() >= 5:
                r = spearmanr(s14[ok], ref_a[ok]).statistic
                if np.isfinite(r): cl.append(float(r))
        v14_d = {s: float(v) for s, v in zip(smis, s14) if np.isfinite(v)}
        v14_sh_d = {s: float(v) for s, v in zip(smis, s14_sh) if np.isfinite(v)}
        base_r = dict(smis=smis, fms=it["fms"], lbls=it["lbls"].tolist(), lib_max=it["lib_max"],
                      ice={}, gl={}, has_ice=False, has_gl=False,
                      n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7_np.get(ms, {}), v11_np.get(ms, {})],
                      v12=v12_np.get(ms, {}), v14=v14_d, v14_sh=v14_sh_d)
        np_md[ms] = base_r
        up = _z(it["fpnet"]) + _z(it["d2"]) + _z(it["dnx"]) + 0.25 * _z(it["log_sub"]) + 0.20 * _z(it["np_flags"])
        ou = np.argsort(-up, kind="mergesort").tolist()
        strong_md[ms] = dict(smis=[smis[i] for i in ou], fms=[it["fms"][i] for i in ou], lbls=[int(it["lbls"][i]) for i in ou],
                             lib_max=it["lib_max"], ice={}, gl={}, has_ice=False, has_gl=False,
                             n4=base_r["n4"], v12=base_r["v12"], v14=v14_d, v14_sh=v14_sh_d)
        if it["lbls"].sum() == 0: continue
        hit_scafs.append(it["scaf"])
        r14, _ = _rr(s14, it["lbls"]); r12, _ = _rr(it["v12"], it["lbls"]); rsh, _ = _rr(s14_sh, it["lbls"])
        e3 = (_z(it["v9"]) + _z(it["v10"]) + _z(it["v12"])) / 3.0
        e4 = (1.0 - w_hat_snap) * _z(e3) + w_hat_snap * _z(s14)
        e4s = (1.0 - w_hat_snap) * _z(e3) + w_hat_snap * _z(s14_sh)
        re3, _ = _rr(e3, it["lbls"]); re4, _ = _rr(e4, it["lbls"]); re4s, _ = _rr(e4s, it["lbls"])
        m_v14.append(r14); m_v12.append(r12); m_sh.append(rsh)
        m_e3.append(re3); m_e4.append(re4); m_e4sh.append(re4s)
        if it["mw"] >= 450.0: mw450_e3.append(re3); mw450_e4.append(re4)
        if it["mw"] >= 650.0: mw650_v14.append(r14); mw650_v12.append(r12)

    solo_v14_np = float(np.mean(m_v14))
    solo_v12_np = float(np.mean(m_v12))
    corr_np_v12 = float(np.mean(c12_np))
    d_ens_np = np.array(m_e4) - np.array(m_e3)
    d_ens_np_sh = np.array(m_e4sh) - np.array(m_e3)
    b_ens_np = cluster_boot(d_ens_np, hit_scafs)
    d_mw450_np = float(np.mean(mw450_e4) - np.mean(mw450_e3))
    print(f"  np246 Solo: V14={solo_v14_np:.5f} vs V12={solo_v12_np:.5f} (d={solo_v14_np-solo_v12_np:+.5f}) | MW>=650: V14={np.mean(mw650_v14):.4f} vs V12={np.mean(mw650_v12):.4f} | corr_V12={corr_np_v12:.4f}")
    print(f"  np246 ENS (w_hat={w_hat_snap:.2f}): ENS3={np.mean(m_e3):.5f} -> +V14={np.mean(m_e4):.5f} (d={b_ens_np['delta']:+.5f} CI={b_ens_np['ci95']} p={b_ens_np['p_gt_0']:.4f}) | SHUF={d_ens_np_sh.mean():+.5f} | shuf_adj={b_ens_np['delta']-d_ens_np_sh.mean():+.5f} | MW>=450 d={d_mw450_np:+.5f}")

    # End-to-end on BOTH Weak FPNet R1 & STRONG V66AG-Sim R1!
    e2e_np = {}
    for bname, md_use in [("WEAK_FPNet_R1", np_md), ("STRONG_V66AG_Sim_R1", strong_md)]:
        e35 = pa.run_e160_ext(md_use, mids_np, extras=[("v12", 0.50)])
        c35, _, _ = pa.run_c2a_multi(e35, md_use, cap_frac=15.0 / 400.0, extra_keys=["v12"])
        me35 = np.array([mrr_of_order(e35[m], md_use[m]["lbls"]) for m in mids_np])
        mc35 = np.array([mrr_of_order(c35[m], md_use[m]["lbls"]) for m in mids_np])
        e36 = pa.run_e160_ext(md_use, mids_np, extras=[("v12", 0.50 * (1.0 - w_hat_snap)), ("v14", 0.50 * w_hat_snap + 0.15)])
        c36, _, _ = pa.run_c2a_multi(e36, md_use, cap_frac=15.0 / 400.0, extra_keys=["v12", "v14"])
        me36 = np.array([mrr_of_order(e36[m], md_use[m]["lbls"]) for m in mids_np])
        mc36 = np.array([mrr_of_order(c36[m], md_use[m]["lbls"]) for m in mids_np])
        be = cluster_boot(me36 - me35, scafs_np); bc = cluster_boot(mc36 - mc35, scafs_np)
        e2e_np[bname] = dict(s35_e160=round(float(me35.mean()), 5), s35_c2a=round(float(mc35.mean()), 5),
                             v14_e160=round(float(me36.mean()), 5), e160_d=be,
                             v14_c2a=round(float(mc36.mean()), 5), c2a_d=bc)
        print(f"  [{bname}] e160: {me35.mean():.5f}->{me36.mean():.5f} (d={be['delta']:+.5f} p={be['p_gt_0']:.3f}) | +c2a6: {mc35.mean():.5f}->{mc36.mean():.5f} (d={bc['delta']:+.5f} p={bc['p_gt_0']:.3f})")

    # Exact cdx(max) Pre-Registered Verdict
    g_cv_noninf = solo_v14_cv >= solo_v12_cv - 0.003
    np_floor = 0.435 if corr_np_v12 >= 0.80 else (0.360 if corr_np_v12 <= 0.75 else 0.400)
    g_np_floor = solo_v14_np >= np_floor
    g_dens_np = b_ens_np["delta"] >= 0.004
    g_dens_cv = (b_cv_oof["delta"] >= 0.003 and pf_cv >= 4)
    g_strong = max(e2e_np["STRONG_V66AG_Sim_R1"]["e160_d"]["delta"], e2e_np["STRONG_V66AG_Sim_R1"]["c2a_d"]["delta"]) >= 0.001
    g_mw450 = d_mw450_np >= 0.0
    g_shuf = (b_ens_np["delta"] - float(d_ens_np_sh.mean())) >= 0.006

    verdict = {
        "w_hat_cv50_bagged": w_hat_snap,
        "G1_cv50_noninf": {"pass": bool(g_cv_noninf), "v14": round(solo_v14_cv, 5), "v12": round(solo_v12_cv, 5)},
        "G2_np246_floor": {"pass": bool(g_np_floor), "v14": round(solo_v14_np, 5), "floor": np_floor, "corr_v12": round(corr_np_v12, 4)},
        "G3a_dENS_np246_ge_0.004": {"pass": bool(g_dens_np), **b_ens_np},
        "G3b_dENS_cv50_ge_0.003_4of5": {"pass": bool(g_dens_cv), **b_cv_oof, "pos_folds": f"{pf_cv}/5"},
        "G3c_strong_v66ag_ge_0.001": {"pass": bool(g_strong), "e160_d": e2e_np["STRONG_V66AG_Sim_R1"]["e160_d"]["delta"], "c2a_d": e2e_np["STRONG_V66AG_Sim_R1"]["c2a_d"]["delta"]},
        "G3d_mw450_ge_0": {"pass": bool(g_mw450), "mw450_d": round(d_mw450_np, 5)},
        "G3e_shuf_adj_ge_0.006": {"pass": bool(g_shuf), "shuf_adj": round(b_ens_np["delta"] - float(d_ens_np_sh.mean()), 5)},
        "ALL_CDX_GATES_PASS": bool(g_cv_noninf and g_np_floor and g_dens_np and g_dens_cv and g_strong and g_mw450 and g_shuf),
    }
    print("\n" + "=" * 88)
    print("CDX(MAX) PRE-REGISTERED V14 GATE VERDICT:")
    print(json.dumps(verdict, indent=2))
    print("=" * 88)

    (out_dir / f"report_{args.tag}.json").write_text(json.dumps({"ckpt": args.ckpt, "step": ck.get("step"), "verdict": verdict, "e2e_np": e2e_np}, indent=2))


if __name__ == "__main__":
    main()
