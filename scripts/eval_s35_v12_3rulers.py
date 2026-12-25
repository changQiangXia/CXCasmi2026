#!/usr/bin/env python3
"""Zero-Leakage Multi-Ruler Evaluator for S35-V12-FwdFrag-XL checkpoints.

Evaluates ANY S35-V12 checkpoint strictly on TRUE 0%-leakage slices:
  1) np246 STRICTLY UNSEEN (n=202 mols, 159 R@25 hits in jnliang cv_excluded — 0% leak for
     V9_CV, V10_CV, V11_CV, V7CP_CV, S22_s1, S22_s2, AND S35-V12-XL!) + all 246 mols:
       - Solo MRR (c75, bl75, c05, c10, ent), Top-1, neg, MW>=450, MW<300
       - Pure ensemble V10_CV + V9_CV + V12 vs V10_CV + V9_CV (with Spearman corr)
       - End-to-end PURE S28b (e160 + c2a) + V12 in R2-25 (KEEP1) & C2 Rank-1 voting
       - Murcko cluster bootstrap 95% CI + shuffle null control
  2) CV5.0 (n=1,097 Murcko-scaffold-disjoint, 5 folds — 0% leak for S20, S22, V12):
       - Solo V12 (c75, bl75) vs S20_s2/s3 and S22_s1/s2
       - Ensemble S20 + S22 + V12 vs S20 + S22
       - End-to-end KEEP1 R2-25 across all 5 folds, polarity slices, MW>=450, + shuffle null!

Saves raw candidate scores for downstream S35 design & cdx(max) audit.
"""
from __future__ import annotations

import argparse
import json
import math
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
from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s34_perce_elhead_pilot import load_np246_and_cv50_spectra
from scripts.eval_s35_e1_factorial_0leak import cluster_boot, mrr_of_order, same_formula_keep1_rerank
from scripts.train_s31_native_slate import S31SlateStore
from src.s20_xphys_physics import (
    adduct_to_id,
    compute_frag_channel_gate_np_20,
    get_ion_channel_offsets_20,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)
from src.s20_xphys_scores import _collate_parsed_recs
from src.s35_v12_model import S35V12FwdFragXL, score_forward_v12_20ch

JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def _z(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    m = np.isfinite(a)
    if m.sum() < 2 or a[m].std() < 1e-8:
        return np.zeros_like(a)
    out = np.zeros_like(a)
    out[m] = (a[m] - a[m].mean()) / a[m].std()
    return out


def _rr(scores: np.ndarray, lbls: np.ndarray) -> tuple[float, int]:
    pos = np.flatnonzero(lbls == 1)
    if len(pos) == 0:
        return 0.0, 999
    ti = int(pos[0])
    sv = float(scores[ti]) if np.isfinite(scores[ti]) else -1e9
    valid = np.isfinite(scores)
    rk = 1 + int(np.sum(valid & (scores > sv)))
    return (1.0 / rk if rk <= 25 else 0.0), rk


def parse_raw_specs(raw_sp: list[dict]) -> list[tuple]:
    parsed = []
    for sp in raw_sp:
        mz = np.asarray(sp["mz"], dtype=np.float64)
        it = np.asarray(sp["it"], dtype=np.float32)
        prec = float(sp["prec"])
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
        mz, it = mz[ok], it[ok]
        if len(mz) < 2 or not math.isfinite(prec) or prec <= 20.0:
            continue
        ad_s = str(sp.get("adduct", "[M+H]+") or "[M+H]+").strip()
        aid = adduct_to_id(ad_s)
        pol_i = int(sp.get("mode", 1))
        ce_raw = sp.get("ce", 30.0)
        ce_arr = np.atleast_1d(np.asarray(ce_raw, dtype=np.float64)).reshape(-1)
        ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0.0) & (ce_arr <= 500.0)]
        if len(ce_arr) > 0:
            ce_m = float(ce_arr.mean())
            ce_s = float(ce_arr.max() - ce_arr.min())
            is_st = 1.0 if len(ce_arr) > 1 else 0.0
            ce_kn = 1.0
        else:
            ce_m, ce_s, is_st, ce_kn = 30.0, 0.0, 0.0, 0.0
        is_t = float(sp.get("is_tims", 1.0))
        parsed.append((mz, it, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t))
    return parsed


@torch.inference_mode()
def score_mol_list_v12(
    model: S35V12FwdFragXL,
    mol_items: list[dict],
    rec_cache: dict,
    device: torch.device,
    force_is_tims: float | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Score all (mol, top-K candidates) with V12 -> returns dict[mid] of {c05, c75, c10, ent, bl75}."""
    model.eval()
    out = {}
    for item in mol_items:
        ms = item["mid"]
        smis = item["smis"]
        specs = item["specs"]
        K_all = len(smis)
        arrs = {k: np.full(K_all, np.nan, dtype=np.float64) for k in ("c05", "c75", "c10", "ent", "bl75")}
        recs = [rec_cache.get(s) for s in smis]
        valid_ix = [i for i, r in enumerate(recs) if r is not None]
        if not valid_ix or not specs:
            out[ms] = arrs
            continue

        sub_recs = [recs[i] for i in valid_ix]
        K = len(sub_recs)
        mb = _collate_parsed_recs(sub_recs, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            H, g_mol, adj = model.encode_graphs(
                mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
            )
        atom_elem = mb["atom_cat"][:, :, 0]

        cgroups = defaultdict(list)
        for sp in specs:
            mz, it, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st, is_t = sp
            t_val = force_is_tims if force_is_tims is not None else is_t
            cgroups[(aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, int(ce_kn > 0.5), round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1), round(t_val, 1))].append(sp)

        acc = {k: np.zeros(K, dtype=np.float64) for k in ("c05", "c75", "c10", "ent", "bl75")}
        n_sp = 0
        for (aid, ad_s, pol_i, ce_r, ckn_i, cs_r, st_i, pr_r, t_val), g_sps in cgroups.items():
            _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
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
                mz, it, prec = sp[0], sp[1], sp[2]
                for ci, r in enumerate(sub_recs):
                    fn = r["n_frags"]
                    if fn == 0:
                        continue
                    c05, c75, c10, es = score_forward_v12_20ch(
                        mz, it, prec, pol_i, ad_s,
                        r["frag_mass"], fg_np[ci, :fn, :], pred_np[ci, :fn, :],
                    )
                    acc["c05"][ci] += c05
                    acc["c75"][ci] += c75
                    acc["c10"][ci] += c10
                    acc["ent"][ci] += es
                    acc["bl75"][ci] += 0.75 * c75 + 0.25 * es
                n_sp += 1

        if n_sp > 0:
            for k in acc:
                acc[k] /= n_sp
                for ci, orig_i in enumerate(valid_ix):
                    arrs[k][orig_i] = acc[k][ci]
        out[ms] = arrs
    return out


def eval_np246_strict(model: S35V12FwdFragXL, device: torch.device, np_specs_map: dict, out_dir: Path, tag: str) -> dict:
    print("\n" + "=" * 84)
    print(f"RULER 1: np246 (STRICT 0%-LEAK SUBSET n=202/159 hits + ALL n=246/197 hits) [{tag}]")
    print("=" * 84)
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    jn_df = pd.read_csv(JN_EXCL)
    jn_excl_iks = set(jn_df[jn_df.columns[0]].astype(str).str[:14].tolist())

    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s20_2_np = pa.load_score_dict(ROOT / "experiments/s20-xphys-fwd384-s2/cv3_scores/np246_fwd.parquet", ("xphys_fwd",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))

    mol_items = []
    np_mids, np_md, np_scafs, np_pols, np_mws, np_strict = [], {}, [], [], [], []
    uniq_smis = set()
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        fms = g["formula"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64)
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        tr = top100.loc[(top100["molecule_id"].astype(str) == ms) & (top100["is_truth"] == 1), "smiles"]
        sc = pa.murcko_scaf(str(tr.iloc[0])) if len(tr) else ""
        ik14 = ms[:14]
        is_strict = ik14 in jn_excl_iks
        specs = parse_raw_specs(np_specs_map.get(ms, []))
        uniq_smis.update(smis)
        mol_items.append(dict(mid=ms, smis=smis, lbls=lbls, specs=specs, is_strict=is_strict,
                              pol=str(g["polarity"].iloc[0]), mw=float(g["exact_mass"].median())))
        np_mids.append(ms)
        np_scafs.append(sc if sc else f"NO:{ms}")
        np_pols.append(str(g["polarity"].iloc[0]))
        np_mws.append(float(g["exact_mass"].median()))
        np_strict.append(is_strict)
        np_md[ms] = dict(
            smis=smis, fms=fms, lbls=lbls.tolist(), lib_max=lm,
            ice={}, gl={}, has_ice=False, has_gl=False,
            n4=[v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})],
            s20_s2=s20_2_np.get(ms, {}), s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}),
        )

    t0 = time.time()
    rec_cache = {}
    uniq_list = sorted(uniq_smis)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, rec in zip(uniq_list, ex.map(smiles_to_graph_and_cleavage, uniq_list, chunksize=64)):
            if rec is not None:
                rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
                rec_cache[s] = rec
    print(f"[np246] Parsed {len(rec_cache)} unique candidate graphs in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    v12_raw = score_mol_list_v12(model, mol_items, rec_cache, device, force_is_tims=1.0)
    print(f"[np246] Scored 246 mols with V12 in {time.time()-t1:.1f}s", flush=True)

    # Save parquet for downstream use
    rows = []
    for item in mol_items:
        ms = item["mid"]
        arrs = v12_raw[ms]
        np_md[ms]["v12_c75"] = dict(zip(item["smis"], arrs["c75"].tolist()))
        np_md[ms]["v12_bl75"] = dict(zip(item["smis"], arrs["bl75"].tolist()))
        for si, s in enumerate(item["smis"]):
            rows.append((ms, s, float(arrs["c75"][si]), float(arrs["bl75"][si]), float(arrs["c05"][si]), float(arrs["c10"][si]), float(arrs["ent"][si])))
    pd.DataFrame(rows, columns=["molecule_id", "smiles", "v12_c75", "v12_bl75", "v12_c05", "v12_c10", "v12_ent"]).to_parquet(
        out_dir / f"np246_{tag}_scores.parquet", index=False
    )

    def summarize_slice(slice_name: str, filt_fn):
        sub_items = [it for it in mol_items if filt_fn(it)]
        hits = [it for it in sub_items if np.any(it["lbls"] == 1)]
        out_s = {"n_mols": len(sub_items), "n_hits": len(hits)}
        model_vecs = defaultdict(list)
        for it in hits:
            ms = it["mid"]
            smis = it["smis"]
            lbls = it["lbls"]
            a = v12_raw[ms]
            v10 = np.array([float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis])
            v9 = np.array([float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis])
            s22_1 = np.array([float(s22_1_np.get(ms, {}).get(s, np.nan)) for s in smis])
            s22_2 = np.array([float(s22_2_np.get(ms, {}).get(s, np.nan)) for s in smis])
            s20_2 = np.array([float(s20_2_np.get(ms, {}).get(s, np.nan)) for s in smis])
            named = {
                "V10_CV": v10, "V9_CV": v9, "S22_s1": s22_1, "S22_s2": s22_2, "S20_s2_ref": s20_2,
                "V12_c75": a["c75"], "V12_bl75": a["bl75"], "V12_c05": a["c05"], "V12_c10": a["c10"], "V12_ent": a["ent"],
                "ENS_V9_V10": 0.5 * _z(v9) + 0.5 * _z(v10),
                "ENS_V9_V10_V12(w33)": (_z(v9) + _z(v10) + _z(a["c75"])) / 3.0,
                "ENS_V9_V10_V12(w40)": 0.30 * _z(v9) + 0.30 * _z(v10) + 0.40 * _z(a["c75"]),
                "ENS_V9_V10_V12bl(w33)": (_z(v9) + _z(v10) + _z(a["bl75"])) / 3.0,
                "ENS_V9_V10_2S22": 0.35 * _z(v9) + 0.35 * _z(v10) + 0.15 * _z(s22_1) + 0.15 * _z(s22_2),
                "ENS_V9_V10_2S22_V12": 0.25 * _z(v9) + 0.25 * _z(v10) + 0.125 * _z(s22_1) + 0.125 * _z(s22_2) + 0.25 * _z(a["c75"]),
            }
            for k, vec in named.items():
                rr, rk = _rr(vec, lbls)
                model_vecs[k].append((rr, 1.0 if rk == 1 else 0.0, it["pol"], it["mw"]))
            ok = np.isfinite(v10) & np.isfinite(a["c75"])
            if ok.sum() >= 5:
                c = spearmanr(v10[ok], a["c75"][ok]).statistic
                if np.isfinite(c):
                    model_vecs["_corr_v10"].append(float(c))
            ok9 = np.isfinite(v9) & np.isfinite(a["c75"])
            if ok9.sum() >= 5:
                c = spearmanr(v9[ok9], a["c75"][ok9]).statistic
                if np.isfinite(c):
                    model_vecs["_corr_v9"].append(float(c))

        print(f"\n--- [{slice_name}] n_mols={len(sub_items)}, n_hits={len(hits)} ---")
        for k, vals in model_vecs.items():
            if k.startswith("_"):
                out_s[k[1:]] = round(float(np.mean(vals)), 4)
                continue
            mrrs = np.array([v[0] for v in vals])
            t1s = np.array([v[1] for v in vals])
            negs = np.array([v[0] for v in vals if v[2] == "negative"])
            mw450 = np.array([v[0] for v in vals if v[3] >= 450.0])
            out_s[k] = {
                "mrr": round(float(mrrs.mean()), 5),
                "t1": round(float(t1s.mean()), 4),
                "neg": round(float(negs.mean()), 5) if len(negs) else 0.0,
                "mw450": round(float(mw450.mean()), 5) if len(mw450) else 0.0,
            }
            print(f"  {k:24s} | MRR={out_s[k]['mrr']:.5f} T1={out_s[k]['t1']:.4f} neg={out_s[k]['neg']:.5f} mw>=450={out_s[k]['mw450']:.5f}")
        print(f"  Spearman corr: vs V10_CV={out_s.get('corr_v10')}, vs V9_CV={out_s.get('corr_v9')}")
        return out_s

    res = {
        "strict_unseen_202": summarize_slice("STRICT_0LEAK_202 (in jnliang cv_excluded)", lambda it: it["is_strict"]),
        "leaked_into_v10_44": summarize_slice("V10_SEEN_44 (memorization check)", lambda it: not it["is_strict"]),
        "all_246": summarize_slice("ALL_246", lambda it: True),
        "e2e_s28b": {},
    }

    # End-to-end PURE S28b (e160 + c2a) + V12 in R2-25 (KEEP1) on BOTH strict_unseen_202 and all_246!
    print("\n--- End-to-End PURE S28b (e160 + c2a) + V12 Integration ---")
    e_base = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=[])
    c_base = pa.run_c2a_multi(e_base, np_md)[0]
    base_mrr = np.array([mrr_of_order(c_base[m], np_md[m]["lbls"]) for m in np_mids])
    strict_mask = np.array(np_strict, dtype=bool)
    pols = np.array(np_pols)
    mws = np.array(np_mws)
    print(f"  PURE S28b base | ALL246={base_mrr.mean():.5f} | STRICT202={base_mrr[strict_mask].mean():.5f}")

    # Create shuffle null for V12
    rng = np.random.default_rng(42)
    for m in np_mids:
        smis = np_md[m]["smis"]
        vals = [np_md[m]["v12_c75"][s] for s in smis]
        perm = rng.permutation(len(vals))
        np_md[m]["v12_c75_shuf"] = {smis[i]: vals[perm[i]] for i in range(len(smis))}

    configs = [
        ("e160_plus_V12c75_w0.30", [("v12_c75", 0.30)]),
        ("e160_plus_V12c75_w0.50", [("v12_c75", 0.50)]),
        ("e160_plus_V12c75_w0.75", [("v12_c75", 0.75)]),
        ("e160_plus_V12c75_w1.00", [("v12_c75", 1.00)]),
        ("e160_plus_V12bl75_w0.50", [("v12_bl75", 0.50)]),
        ("e160_plus_V12_0.50_2xS22_0.25", [("v12_c75", 0.50), ("s22_s1", 0.25), ("s22_s2", 0.25)]),
        ("SHUF_e160_plus_V12c75_w0.50", [("v12_c75_shuf", 0.50)]),
    ]
    for cname, extras in configs:
        e_o = pa.run_e160_ext(np_md, np_mids, lin_blind=False, extras=extras)
        c_o = pa.run_c2a_multi(e_o, np_md)[0]
        mrrs = np.array([mrr_of_order(c_o[m], np_md[m]["lbls"]) for m in np_mids])
        d_all = mrrs - base_mrr
        d_str = d_all[strict_mask]
        st_all = cluster_boot(d_all, np_scafs)
        st_str = cluster_boot(d_str, [np_scafs[i] for i in range(len(np_mids)) if strict_mask[i]])
        rec = {
            "all246_mrr": round(float(mrrs.mean()), 5), "all246": st_all,
            "strict202_mrr": round(float(mrrs[strict_mask].mean()), 5), "strict202": st_str,
            "strict_W": int((d_str > 1e-9).sum()), "strict_L": int((d_str < -1e-9).sum()),
            "strict_neg": round(float(d_all[strict_mask & (pols == "negative")].mean()), 5),
            "strict_pos": round(float(d_all[strict_mask & (pols == "positive")].mean()), 5),
            "strict_mw450": round(float(d_all[strict_mask & (mws >= 450)].mean()), 5),
        }
        res["e2e_s28b"][cname] = rec
        print(
            f"  {cname:32s} | STRICT202={rec['strict202_mrr']:.5f} d={st_str['delta']:+.5f} CI={st_str['ci95']} p={st_str['p_gt_0']:.4f} "
            f"({rec['strict_W']}W/{rec['strict_L']}L) | ALL246 d={st_all['delta']:+.5f}"
        )
    return res


def eval_cv50_full(model: S35V12FwdFragXL, device: torch.device, cv_specs_map: dict, out_dir: Path, tag: str) -> dict:
    print("\n" + "=" * 84)
    print(f"RULER 2: CV5.0 (n=1,097 Murcko-scaffold-disjoint, 5 folds, 0%-leak) [{tag}]")
    print("=" * 84)
    st = S31SlateStore(tier="S")
    items = st.cv50_items
    sl = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_top25_slates.parquet")
    sl["molecule_id"] = sl["molecule_id"].astype(str)
    sl_by_mid = {str(m): g.sort_values("fpnet_rank", kind="mergesort") for m, g in sl.groupby("molecule_id", sort=False)}
    xp = np.load(ROOT / "experiments/s31_research_1208/cv50_xphys_scores.npz", allow_pickle=True)
    s22_s2_p = ROOT / "experiments/s22-xphys-np384-s2/scores/cv50_s22s2_fwd.npz"
    s22_s2_arr = np.load(s22_s2_p, allow_pickle=True)["real"] if s22_s2_p.exists() else None
    cv50_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    cv50_mols["molecule_id"] = cv50_mols["molecule_id"].astype(str)
    scaf_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["murcko_scaf"].fillna("").astype(str)))
    pol_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["polarity"].astype(str)))
    fold_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["fold"].astype(str)))
    mw_map = dict(zip(cv50_mols["molecule_id"], cv50_mols["q_nm"].astype(float)))

    mol_items = []
    uniq_smis = set()
    for i, it in enumerate(items):
        mid = str(it["molecule_id"])
        g = sl_by_mid[mid]
        smis = g["smiles"].astype(str).tolist()
        lbls = g["label"].to_numpy(np.int64)
        specs = parse_raw_specs(cv_specs_map.get(mid, []))
        uniq_smis.update(smis)
        mol_items.append(dict(
            idx=i, mid=mid, smis=smis, fms=g["formula"].astype(str).tolist(), lbls=lbls, specs=specs,
            base_fp=g["fpnet_f0_ll"].to_numpy(np.float64),
            s20_2=np.asarray(xp["s20_s2"][i], dtype=np.float64),
            s20_3=np.asarray(xp["s20_s3"][i], dtype=np.float64),
            s22_1=np.asarray(xp["s22_np"][i], dtype=np.float64),
            s22_2=np.asarray(s22_s2_arr[i], dtype=np.float64) if s22_s2_arr is not None else None,
            scaf=scaf_map.get(mid, f"NO:{mid}"),
            pol=pol_map.get(mid, "unk"),
            fold=fold_map.get(mid, "unk"),
            mw=mw_map.get(mid, 0.0),
        ))

    t0 = time.time()
    rec_cache = {}
    uniq_list = sorted(uniq_smis)
    with ProcessPoolExecutor(max_workers=8) as ex:
        for s, rec in zip(uniq_list, ex.map(smiles_to_graph_and_cleavage, uniq_list, chunksize=128)):
            if rec is not None:
                rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
                rec_cache[s] = rec
    print(f"[CV5.0] Parsed {len(rec_cache):,} unique graphs in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    v12_raw = score_mol_list_v12(model, mol_items, rec_cache, device, force_is_tims=None)
    print(f"[CV5.0] Scored {len(mol_items)} mols with V12 in {time.time()-t1:.1f}s", flush=True)

    # Save npz
    c75_list = [v12_raw[it["mid"]]["c75"].astype(np.float32) for it in mol_items]
    bl75_list = [v12_raw[it["mid"]]["bl75"].astype(np.float32) for it in mol_items]
    rng = np.random.default_rng(42)
    c75_shuf_list = [arr[rng.permutation(len(arr))] for arr in c75_list]
    np.savez_compressed(
        out_dir / f"cv50_{tag}_scores.npz",
        v12_c75=np.array(c75_list, dtype=object),
        v12_bl75=np.array(bl75_list, dtype=object),
        v12_c75_shuf=np.array(c75_shuf_list, dtype=object),
    )

    # Solo & Ensemble MRR on CV5.0
    print("\n--- [CV5.0 Solo & Pure Ensemble MRR (n=1,097)] ---")
    solo_names = [
        ("S20_s2", lambda it, a: it["s20_2"]),
        ("S20_s3", lambda it, a: it["s20_3"]),
        ("S22_s1", lambda it, a: it["s22_1"]),
        ("V12_c75", lambda it, a: a["c75"]),
        ("V12_bl75", lambda it, a: a["bl75"]),
        ("ENS_2S20", lambda it, a: 0.5 * _z(it["s20_2"]) + 0.5 * _z(it["s20_3"])),
        ("ENS_2S20_S22", lambda it, a: (_z(it["s20_2"]) + _z(it["s20_3"]) + _z(it["s22_1"])) / 3.0),
        ("ENS_2S20_V12", lambda it, a: (_z(it["s20_2"]) + _z(it["s20_3"]) + _z(a["c75"])) / 3.0),
        ("ENS_2S20_S22_V12", lambda it, a: 0.25 * _z(it["s20_2"]) + 0.25 * _z(it["s20_3"]) + 0.20 * _z(it["s22_1"]) + 0.30 * _z(a["c75"])),
    ]
    solo_res = {}
    for name, fn in solo_names:
        mrrs, t1s, negs, mw450 = [], [], [], []
        for it in mol_items:
            rr, rk = _rr(fn(it, v12_raw[it["mid"]]), it["lbls"])
            mrrs.append(rr); t1s.append(1.0 if rk == 1 else 0.0)
            if it["pol"] == "negative": negs.append(rr)
            if it["mw"] >= 450.0: mw450.append(rr)
        solo_res[name] = {
            "mrr": round(float(np.mean(mrrs)), 5), "t1": round(float(np.mean(t1s)), 4),
            "neg": round(float(np.mean(negs)), 5), "mw450": round(float(np.mean(mw450)), 5),
        }
        print(f"  {name:20s} | MRR={solo_res[name]['mrr']:.5f} T1={solo_res[name]['t1']:.4f} neg={solo_res[name]['neg']:.5f} mw>=450={solo_res[name]['mw450']:.5f}")

    # End-to-End KEEP1 R2-25 on CV5.0 vs A1 (fpnet + 2xS20)
    print("\n--- [CV5.0 End-to-End KEEP1 R2-25 Integration] ---")
    scafs = [it["scaf"] for it in mol_items]
    folds = np.array([it["fold"] for it in mol_items])
    pols = np.array([it["pol"] for it in mol_items])
    mws = np.array([it["mw"] for it in mol_items])
    a1_mrr = np.array([
        mrr_of_order(
            same_formula_keep1_rerank(list(range(len(it["smis"]))), it["fms"], [it["base_fp"], it["s20_2"], it["s20_3"]], [1.0, 0.5, 0.5]),
            it["lbls"].tolist(),
        )
        for it in mol_items
    ])
    print(f"  CV5.0 A1 base (fp+2xS20): MRR={a1_mrr.mean():.5f}")

    e2e_res = {"A1_base": round(float(a1_mrr.mean()), 5), "arms": {}}
    arms = [
        ("plus_S22_w0.5", lambda i, it, a: ([it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"]], [1.0, 0.5, 0.5, 0.5])),
        ("plus_V12c75_w0.5", lambda i, it, a: ([it["base_fp"], it["s20_2"], it["s20_3"], a["c75"]], [1.0, 0.5, 0.5, 0.5])),
        ("plus_V12c75_w0.75", lambda i, it, a: ([it["base_fp"], it["s20_2"], it["s20_3"], a["c75"]], [1.0, 0.5, 0.5, 0.75])),
        ("plus_V12bl75_w0.5", lambda i, it, a: ([it["base_fp"], it["s20_2"], it["s20_3"], a["bl75"]], [1.0, 0.5, 0.5, 0.5])),
        ("plus_S22_V12c75", lambda i, it, a: ([it["base_fp"], it["s20_2"], it["s20_3"], it["s22_1"], a["c75"]], [1.0, 0.5, 0.5, 0.35, 0.65])),
        ("SHUF_V12c75_w0.5", lambda i, it, a: ([it["base_fp"], it["s20_2"], it["s20_3"], c75_shuf_list[i].astype(np.float64)], [1.0, 0.5, 0.5, 0.5])),
    ]
    for aname, fn in arms:
        mrrs = np.empty(len(mol_items))
        for i, it in enumerate(mol_items):
            vecs, ws = fn(i, it, v12_raw[it["mid"]])
            o = same_formula_keep1_rerank(list(range(len(it["smis"]))), it["fms"], vecs, ws)
            mrrs[i] = mrr_of_order(o, it["lbls"].tolist())
        diffs = mrrs - a1_mrr
        bst = cluster_boot(diffs, scafs)
        by_f = {f: round(float(diffs[folds == f].mean()), 5) for f in sorted(set(folds))}
        pf = sum(v > 0 for v in by_f.values())
        by_p = {p: round(float(diffs[pols == p].mean()), 5) for p in sorted(set(pols))}
        e2e_res["arms"][aname] = dict(
            mrr=round(float(mrrs.mean()), 5), **bst,
            pos_folds=f"{pf}/{len(by_f)}", by_fold=by_f, by_pol=by_p,
            mw450=round(float(diffs[mws >= 450].mean()), 5),
        )
        print(
            f"  {aname:20s} | MRR={mrrs.mean():.5f} d={bst['delta']:+.5f} CI={bst['ci95']} p={bst['p_gt_0']:.4f} "
            f"| folds={pf}/{len(by_f)} | pol={by_p} | mw450={diffs[mws>=450].mean():+.5f}"
        )
    return {"solo": solo_res, "e2e": e2e_res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="v12_ema")
    ap.add_argument("--skip_cv50", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = S35V12FwdFragXL(ck["cfg"]).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    print(f"[eval_s35_v12_3rulers] Loaded {args.ckpt} (step={ck.get('step')}, params={sum(p.numel() for p in model.parameters())/1e6:.2f}M)")

    _, _, np_specs_map, cv_specs_map = load_np246_and_cv50_spectra()
    report = {"ckpt": str(args.ckpt), "step": ck.get("step"), "tag": args.tag}
    report["np246"] = eval_np246_strict(model, device, np_specs_map, args.out_dir, args.tag)
    if not args.skip_cv50:
        report["cv50"] = eval_cv50_full(model, device, cv_specs_map, args.out_dir, args.tag)

    out_p = args.out_dir / f"report_{args.tag}.json"
    out_p.write_text(json.dumps(report, indent=2, default=lambda x: int(x) if isinstance(x, np.integer) else float(x)))
    print(f"\n[DONE] Saved full report -> {out_p}")


if __name__ == "__main__":
    main()
