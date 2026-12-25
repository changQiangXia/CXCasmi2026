#!/usr/bin/env python3
"""
PILLAR 1 END-TO-END ZERO-LEAKAGE PRODUCTION PROOF (cb n=120 + np246_base_fp25 n=246):
Pure-Downstream `v2_pool (710k) + LOTUS extra (4.5k)` Unanimous 4-of-4 Family Tail Rescue
with ZERO touch to `Outer[7]` and ZERO peeking at `np246_top100`!

Exact Production Algorithm Tested:
  1. Start from exact `post_S33b` Top-25 list (`cb = 0.94876`, `np246 = 0.53277`).
  2. Skip any query with `lib_max >= lib_max_cap` (e.g. `0.85`).
  3. Compute query-measured neutral mass `q_nm` strictly from the query's raw spectra `(precursor_mz, adduct)`.
  4. Binary-search `v2_pool (710,701)` + `LOTUS extra (4,472)` within `±10 ppm` (floor `2 mDa`) ->
     deduplicate against `post_S33b` Top-25 by canonical `IK14`!
  5. Score ALL mass-window candidates in ONE GPU pass with Per-CE `D2 (CE-LCB) + DNX (CE-LCB)` ->
     select Top `K_fish = 12` NEW candidates outside `post_S33b` Top-25!
  6. Score ONLY those `<= 12` NEW fish candidates with:
       - Real GPU `V10 + V9` (`4P`)
       - Real GPU `2xS22-NP384` (`XPhys`)
       - Real Per-CE `D2 + DNX` (`DD`)
       - Real `BT-4 MolNet v2` (`BT4`, InfParity index!)
  7. Apply Unanimous 4-of-4 Family Admission & Insertion Gate (`B4_4of4`):
       - At most `m <= 3` bottom slots (`23..25`) replaced!
       - Rank-1 (`cur25[0]`) 100% IMMUTABLE (`0` Rank-1 flips)!
       - Existing relative order of kept incumbents 100% PRESERVED!
       - Each rescued candidate inserted at highest slot `r >= 2` where ALL 4 families
         `{4P, XPhys, DD, BT4}` unanimously beat incumbent AND combined evidence margin >= `min_margin`!
  8. Verify:
       - `cb (n=120)` collateral harm / VETO PASS!
       - `np246_base_fp25 (n=246)` full MRR + CI + rescued vs displaced + exist vs miss slices!
       - True null shuffle control (`TRUE_SHUF`)!
       - Exact 400-molecule runtime projection!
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
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s33_card1_pc_tail import _score_missing_v10_v9_cp
from scripts.eval_s34_perce_elhead_pilot import ce_to_bin, run_d2_dnx_per_spectrum, znorm
import scripts.run_s32_cdx_prelock_audit as pa
from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi
from src.s32_blacktech_molnet import _parse_spec_row_standalone, build_molnet_ref_index, compute_molnet_features
from src.s32_listwise_mrr import (
    NonnegListwiseR2Model,
    _strict_vec,
    _strict_z,
    build_r2only_slate_features,
)
from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1
from src.wave10_pubchem_d2_dnx import _isolated_v4_casmi

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
S22_S1_PT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2_PT = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"
TRAIN_STRUCTS = POOL_DIR / "train_structs.parquet"
SPEC_WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
OUT_JSON = ROOT / "experiments/s34_research/pillar1_production_tail_rescue_3world.json"


def _ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return ""
    try:
        return Chem.MolToInchiKey(m)[:14]
    except Exception:
        return ""


def _mrr(lbls) -> float:
    for i, y in enumerate(lbls):
        if y == 1:
            return 1.0 / (i + 1)
    return 0.0


def _exact_d2_ll(Z_mat: np.ndarray, FP_cand: np.ndarray) -> np.ndarray:
    sp = np.logaddexp(0.0, Z_mat).sum(axis=1, keepdims=True)
    return (Z_mat @ FP_cand.T) - sp


def _raw_specs_to_d2_list(raw_specs: list) -> list[dict]:
    out = []
    for r in raw_specs:
        p = _parse_spec_row_standalone(r)
        if p is None:
            continue
        mz_a, it_a, prec, add_str, pol_i, ce_v = p
        if len(mz_a) == 0 or not np.isfinite(prec) or prec <= 10.0:
            continue
        ce_f = float(ce_v) if (ce_v is not None and np.isfinite(float(ce_v)) and float(ce_v) > 0) else None
        out.append(dict(
            mz=np.asarray(mz_a, dtype=np.float64),
            it=np.asarray(it_a, dtype=np.float64),
            prec=float(prec), adduct=str(add_str),
            mode=1 if pol_i > 0 else -1, ce=ce_f, ce_n=1,
        ))
    out.sort(key=lambda x: (-x["mode"], x["adduct"], x["ce"] if x["ce"] is not None else -1.0, -len(x["mz"])))
    return out[:16]


def _query_neutral_mass(specs: list[dict], chem_mod) -> float | None:
    if not specs:
        return None
    pmzs = np.array([s["prec"] for s in specs], dtype=np.float64)
    ads = np.array([s["adduct"] for s in specs], dtype=object)
    nms = chem_mod.neutral_mass(pmzs, ads)
    good = [float(x) for x in nms if x is not None and np.isfinite(x) and x > 20.0]
    if good:
        return float(np.median(good))
    # Fallback
    fb = [s["prec"] - 1.007276 if s["mode"] == 1 else s["prec"] + 1.007276 for s in specs]
    return float(np.median(fb)) if fb else None


@torch.inference_mode()
def fish_from_v2pool_and_lotus(
    mids: list[str],
    post_s33: dict[str, list[str]],
    specs_d2_by_mid: dict[str, list[dict]],
    res_gpu: dict,
    pool_mass_s: np.ndarray,
    pool_order: np.ndarray,
    pool_keys: np.ndarray,
    pool_smis: np.ndarray,
    pool_fp: np.ndarray,
    lot_mass_s: np.ndarray,
    lot_order: np.ndarray,
    lot_keys: np.ndarray,
    lot_smis: np.ndarray,
    lot_fp: np.ndarray,
    chem_mod,
    k_fish: int = 12,
    ppm: float = 10.0,
) -> tuple[dict[str, list[str]], dict[str, dict[str, float]], dict[str, dict[str, float]], dict]:
    """Pure-downstream fishing from v2_pool + LOTUS extra using ONLY query neutral mass + Per-CE D2/DNX!"""
    t0 = time.time()
    a42, a1337 = res_gpu["a42"], res_gpu["a1337"]
    fish_by_mid: dict[str, list[str]] = {}
    d2_fish_scores: dict[str, dict[str, float]] = {}
    dnx_fish_scores: dict[str, dict[str, float]] = {}
    win_lens = []

    for ms in mids:
        specs = specs_d2_by_mid.get(ms, [])
        if not specs or ms not in res_gpu["by_mid"]:
            fish_by_mid[ms] = []
            continue
        qnm = _query_neutral_mass(specs, chem_mod)
        if qnm is None:
            fish_by_mid[ms] = []
            continue

        cur25 = post_s33[ms]
        cur_iks = {_ik14(s) for s in cur25}
        cur_iks.discard("")

        tol = max(qnm * ppm * 1e-6, 0.002)
        p_lo = int(np.searchsorted(pool_mass_s, qnm - tol, side="left"))
        p_hi = int(np.searchsorted(pool_mass_s, qnm + tol, side="right"))
        l_lo = int(np.searchsorted(lot_mass_s, qnm - tol, side="left"))
        l_hi = int(np.searchsorted(lot_mass_s, qnm + tol, side="right"))

        new_smis, fp_rows = [], []
        seen_ik = set(cur_iks)
        for r_idx in pool_order[p_lo:p_hi]:
            k = pool_keys[r_idx]
            if k not in seen_ik:
                seen_ik.add(k)
                new_smis.append(pool_smis[r_idx])
                fp_rows.append(pool_fp[r_idx])
        for r_idx in lot_order[l_lo:l_hi]:
            k = lot_keys[r_idx]
            if k not in seen_ik:
                seen_ik.add(k)
                new_smis.append(lot_smis[r_idx])
                fp_rows.append(lot_fp[r_idx])

        win_lens.append(len(new_smis))
        if not new_smis:
            fish_by_mid[ms] = []
            continue

        # Score ALL window candidates on GPU with Per-CE D2 + DNX!
        FP_all = np.unpackbits(np.stack(fp_rows, axis=0), axis=1)[:, :10226].astype(np.float32)
        t_fp = torch.from_numpy(FP_all).to("cuda", dtype=torch.float32)
        M42 = a42.encode_mol(t_fp).cpu().numpy()
        M13 = a1337.encode_mol(t_fp).cpu().numpy()

        info = res_gpu["by_mid"][ms]
        s_idx, s_meta, m_idx = info["s_idx"], info["s_meta"], info["m_idx"]
        d2_s = _exact_d2_ll(res_gpu["Zs"][s_idx], FP_all)
        d2_m = _exact_d2_ll(res_gpu["Zm"][m_idx], FP_all)
        d2_prod = 0.5 * (d2_s.mean(axis=0) + d2_m.mean(axis=0))

        dnx_s = 0.5 * (res_gpu["Ns42_s"][s_idx] @ M42.T + res_gpu["Ns13_s"][s_idx] @ M13.T)
        dnx_m = 0.5 * (res_gpu["Ns42_m"][m_idx] @ M42.T + res_gpu["Ns13_m"][m_idx] @ M13.T)
        dnx_prod = dnx_m.mean(axis=0)
        dnx_hyb = 0.5 * (dnx_prod + dnx_s.mean(axis=0))

        # Per-CE CE-LCB ranking for selecting Top-K_fish!
        grp = defaultdict(list)
        for li, (md, ceb, _) in enumerate(s_meta):
            grp[(md, ceb)].append(li)
        if len(new_smis) >= 2:
            d2_ce = np.stack([znorm(d2_s[idxs].mean(axis=0)) for idxs in grp.values()], axis=0)
            dnx_ce = np.stack([znorm(dnx_s[idxs].mean(axis=0)) for idxs in grp.values()], axis=0)
            d2_sc = 0.5 * znorm(d2_m.mean(axis=0)) + 0.5 * (d2_ce.mean(axis=0) - 0.25 * d2_ce.std(axis=0))
            dnx_sc = 0.5 * znorm(dnx_prod) + 0.5 * (dnx_ce.mean(axis=0) - 0.25 * dnx_ce.std(axis=0))
            rank_sc = znorm(d2_sc) + 0.5 * znorm(dnx_sc)
        else:
            rank_sc = d2_prod + dnx_hyb

        top_j = np.argsort(-rank_sc, kind="stable")[:k_fish]
        fish_smis = [new_smis[int(j)] for j in top_j]
        fish_by_mid[ms] = fish_smis
        # Store raw d2_prod & dnx_hyb on exact same scale as base candidates!
        d2_fish_scores[ms] = {new_smis[int(j)]: float(d2_prod[int(j)]) for j in top_j}
        dnx_fish_scores[ms] = {new_smis[int(j)]: float(dnx_hyb[int(j)]) for j in top_j}

    dt = time.time() - t0
    stats = dict(n_mols=len(mids), secs=round(dt, 2), med_win=int(np.median(win_lens)) if win_lens else 0, total_fish=sum(len(v) for v in fish_by_mid.values()))
    return fish_by_mid, d2_fish_scores, dnx_fish_scores, stats


def main():
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA

    mdl_s32 = NonnegListwiseR2Model.from_dict(json.loads((ROOT / "experiments/s32_research/s32_l0_r2only_model.json").read_text()), verify_sha=True)

    # 1. Load precomputed v2_pool & LOTUS extra!
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "smiles", "mass"])
    pool_fp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
    pool_mass = pool_meta["mass"].to_numpy(np.float64)
    pool_keys = pool_meta["key"].astype(str).to_numpy()
    pool_smis = pool_meta["smiles"].astype(str).to_numpy()
    pool_order = np.argsort(pool_mass, kind="mergesort")
    pool_mass_s = pool_mass[pool_order]

    lot_meta = pd.read_parquet(ROOT / "experiments/s34_research/lotus_extra_meta.parquet", columns=["ik14", "smiles", "mono_mass"])
    lot_fp = np.load(ROOT / "experiments/s34_research/lotus_extra_fp10226.npy", mmap_mode="r")
    lot_mass = lot_meta["mono_mass"].to_numpy(np.float64)
    lot_keys = lot_meta["ik14"].astype(str).str[:14].to_numpy()
    lot_smis = lot_meta["smiles"].astype(str).to_numpy()
    lot_order = np.argsort(lot_mass, kind="mergesort")
    lot_mass_s = lot_mass[lot_order]

    # 2. Build EXACT post_S33b baselines for `cb` (n=120) and `np246_base_fp25` (n=246)!
    panels_raw = pa.cv3.load_base_panels()
    spec_by_key = pa.load_blind_spec_rows_by_key()

    # --- CB ---
    df_cb = panels_raw["cb"]
    cb_raw_sm = pa.map_panel_mid_to_spec_rows(df_cb, spec_by_key)
    jn_cb = {n: pa._load_score_pq(pa.JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2_cb = pa.load_score_dict(pa.S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3_cb = pa.load_score_dict(pa.S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1_cb = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2_cb = pa.load_score_dict(pa.SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    mn_cb = pa.load_mn_parquet(pa.FEAT_DIR / "w1_cb_bt4_v2_mixed_ip.parquet")
    ice_cb = pa._col_dict(df_cb, "ice"); gl_cb = pa._col_dict(df_cb, "gl")
    p_ords_cb = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df_cb.groupby("molecule_id", sort=False)]
    cb_mids, cb_md, cb_truth_ik = [], {}, {}
    for (mid, g), p_ord in zip(df_cb.groupby("molecule_id", sort=False), p_ords_cb):
        ms = str(mid); cb_mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        cb_truth_ik[ms] = _ik14(smis[ti]) if ti is not None else ""
        lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
        n4 = [jn_cb[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
        d2m, dnxm = d2_cb.get(ms, {}), dnx_cb.get(ms, {})
        cb_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=ice_cb.get(ms,{}), gl=gl_cb.get(ms,{}), has_ice=any(v is not None for v in ice_cb.get(ms,{}).values()), has_gl=any(v is not None for v in gl_cb.get(ms,{}).values()), n4=n4, s20_s2=s20_2_cb.get(ms,{}), s20_s3=s20_3_cb.get(ms,{}), s22_s1=s22_1_cb.get(ms,{}), s22_s2=s22_2_cb.get(ms,{}), d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"), mn_ip=mn_cb.get(ms,{}))
    e_cb = pa.run_e160_ext(cb_md, cb_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_cb = pa.run_c2a_multi(e_cb, cb_md)[0]
    d6_cb = pa.run_d6_general(c2_cb, cb_md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_cb = pa.run_post_d6_4px_overflow(d6_cb, e_cb, cb_md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    cb_post_s33, cb_base_mrr = {}, {}
    for ms in cb_mids:
        e = cb_md[ms]; so = ord_cb[ms]; xds = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], e["mn_ip"], require_all_4p=False, require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], xds, e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        cb_post_s33[ms] = [e["smis"][i] for i in o33]
        cb_base_mrr[ms] = _mrr([e["lbls"][i] for i in o33])

    # --- NP246 ---
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np25 = pa._build_arm_25_df(top100, None)
    smap_np = pa.load_np246_specs()
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    np_mids, np_md, np_scafs, np_truth_ik = [], {}, [], {}
    # Note: in np246, `molecule_id` IS the exact official truth IK14 (`scorer_key`)!
    for mid, g in df_np25.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        ti = next((i for i, y in enumerate(lbls) if y == 1), None)
        sc = pa.murcko_scaf(smis[ti]) if ti is not None else ""
        np_scafs.append(sc if sc else f"NO:{ms}")
        np_truth_ik[ms] = ms[:14]
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
    e_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_np = pa.run_post_d6_4px_overflow(d6_np, e_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]
    np_post_s33, np_base_mrr = {}, {}
    for ms in np_mids:
        e = np_md[ms]; so = ord_np[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_np.get(ms, {}), require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        np_post_s33[ms] = [e["smis"][i] for i in o33]
        np_base_mrr[ms] = _mrr([e["lbls"][i] for i in o33])

    print(f"[BASELINES] cb S33b={np.mean(list(cb_base_mrr.values())):.5f} | np246 S33b={np.mean(list(np_base_mrr.values())):.5f}", flush=True)

    # 3. Run ONE GPU pass of DreamsFP-D2 + DreamsNX on cb + np246 raw spectra, then PURE-DOWNSTREAM FISH from v2_pool + LOTUS!
    cb_d2_specs = {ms: _raw_specs_to_d2_list(cb_raw_sm.get(ms, [])) for ms in cb_mids}
    np_d2_specs = {ms: _raw_specs_to_d2_list(smap_np.get(ms, [])) for ms in np_mids}
    all_specs = {f"CB::{k}": v for k, v in cb_d2_specs.items() if v}
    all_specs.update({f"NP::{k}": v for k, v in np_d2_specs.items() if v})
    res_gpu = run_d2_dnx_per_spectrum(all_specs, device="cuda")

    def strip(res, pref):
        bm = {k[len(pref):]: v for k, v in res["by_mid"].items() if k.startswith(pref)}
        out = dict(res); out["by_mid"] = bm; out["mids"] = sorted(bm.keys())
        return out

    with _isolated_v4_casmi(V4CODE):
        from casmi import chem as v4_chem
        cb_fish, cb_d2_f, cb_dnx_f, cb_fstats = fish_from_v2pool_and_lotus(cb_mids, cb_post_s33, cb_d2_specs, strip(res_gpu, "CB::"), pool_mass_s, pool_order, pool_keys, pool_smis, pool_fp, lot_mass_s, lot_order, lot_keys, lot_smis, lot_fp, v4_chem, k_fish=12, ppm=10.0)
        np_fish, np_d2_f, np_dnx_f, np_fstats = fish_from_v2pool_and_lotus(np_mids, np_post_s33, np_d2_specs, strip(res_gpu, "NP::"), pool_mass_s, pool_order, pool_keys, pool_smis, pool_fp, lot_mass_s, lot_order, lot_keys, lot_smis, lot_fp, v4_chem, k_fish=12, ppm=10.0)

    # Check pure fish recall on np246 missing truths!
    np_miss_mids = [m for m in np_mids if np_base_mrr[m] == 0.0]
    np_fish_hits = sum(1 for m in np_miss_mids if np_truth_ik[m] in {_ik14(s) for s in np_fish.get(m, [])})
    print(f"[PURE FISH] cb: {cb_fstats} | np246: {np_fstats} | np246 missing truths fished into Top-12: {np_fish_hits}/{len(np_miss_mids)}!", flush=True)

    # 4. Score ONLY the fished candidates (<=12 per mol) with REAL GPU V10, V9, 2xS22, and REAL BT-4!
    t_score = time.time()
    comb_fish = {f"CB::{m}": cs for m, cs in cb_fish.items() if cs}
    comb_fish.update({f"NP::{m}": cs for m, cs in np_fish.items() if cs})
    comb_raw_sm = {f"CB::{m}": cb_raw_sm.get(m, []) for m in cb_mids}
    comb_raw_sm.update({f"NP::{m}": smap_np.get(m, []) for m in np_mids})

    # 4a) V10 + V9 on fish candidates
    v10_f, v9_f, _ = _score_missing_v10_v9_cp(comb_fish, comb_raw_sm, device="cuda")

    # 4b) 2xS22 on fish candidates (ONE combined call!)
    s22_m1, _ = load_s20_xphys_model(S22_S1_PT, device="cuda")
    s22_m2, _ = load_s20_xphys_model(S22_S2_PT, device="cuda")
    s22_list, _ = score_molecules_xphys_fwd_multi(comb_raw_sm, comb_fish, [s22_m1, s22_m2], device="cuda")
    s22_1_f, s22_2_f = s22_list[0], s22_list[1]
    del s22_m1, s22_m2
    torch.cuda.empty_cache()

    # 4c) Real BT-4 MolNet (InfParity index!) on fish candidates
    ref_idx = build_molnet_ref_index(SPEC_WORK_DIR, TRAIN_STRUCTS)
    mn_f, _ = compute_molnet_features(comb_raw_sm, comb_fish, ref_idx)
    import pickle
    with open(ROOT / "experiments/s34_research/pillar1_fish_scores_cache.pkl", "wb") as fh:
        pickle.dump(dict(cb_fish=cb_fish, np_fish=np_fish, cb_d2_f=cb_d2_f, cb_dnx_f=cb_dnx_f, np_d2_f=np_d2_f, np_dnx_f=np_dnx_f, v10_f=v10_f, v9_f=v9_f, s22_1_f=s22_1_f, s22_2_f=s22_2_f, mn_f=mn_f), fh)
    score_s = time.time() - t_score
    print(f"[REAL GPU+BT4 SCORING OF FISH] {sum(len(v) for v in comb_fish.values())} pairs scored in {score_s:.1f}s ({score_s / (len(cb_mids)+len(np_mids)) * 400:.1f}s per 400 mols!)", flush=True)

    # 5. Evaluate exact Unanimous 4-of-4 Admission & Insertion Gate on BOTH `cb` (VETO!) AND `np246`!
    def eval_panel_rescue(pname, pref, mids, post_s33, base_mrr, md, fish_map, d2_f, dnx_f, truth_ik_map, scafs=None):
        base_avg = float(np.mean([base_mrr[m] for m in mids]))
        out_p = {"base_s33b": round(base_avg, 5), "configs": {}}
        for cname, mf, mg, lm_cap, mode, shuf in [
            ("A_lock22_4of4_m03_lm085",   4, 0.3, 0.85, "lock_1_22",     False),
            ("B1_ins_4of4_m03_lm085",     4, 0.3, 0.85, "insert_by_4fam", False),
            ("B2_ins_4of4_m05_lm085",     4, 0.5, 0.85, "insert_by_4fam", False),
            ("B3_ins_4of4_m08_lm085",     4, 0.8, 0.85, "insert_by_4fam", False),
            ("B4_ins_3of4_m05_lm085",     3, 0.5, 0.85, "insert_by_4fam", False),
            ("B5_ins_3of4_m08_lm085",     3, 0.8, 0.85, "insert_by_4fam", False),
            ("90_TRUE_SHUF_4of4_m05",     4, 0.5, 0.85, "insert_by_4fam", True),
        ]:
            rng = np.random.default_rng(888)
            diffs, d_ex, d_mi = [], [], []
            resc, disp, chg, nW, nL = 0, 0, 0, 0, 0
            rks = []
            for ms in mids:
                cur25 = list(post_s33[ms])
                tik = truth_ik_map[ms]
                had_t = (base_mrr[ms] > 0.0)
                key_p = f"{pref}::{ms}"
                f_cands = fish_map.get(ms, [])
                if md[ms]["lib_max"] >= lm_cap or not f_cands or len(cur25) < 25:
                    d = 0.0
                else:
                    # Merge base + fish scores
                    e = md[ms]
                    v10_u = {**e["n4"][0], **v10_f.get(key_p, {})}
                    v9_u = {**e["n4"][1], **v9_f.get(key_p, {})}
                    s22_1_u = {**e["s22_s1"], **s22_1_f.get(key_p, {})}
                    s22_2_u = {**e["s22_s2"], **s22_2_f.get(key_p, {})}
                    d2_u = {**e["d2"], **d2_f.get(ms, {})}
                    dnx_u = {**e["dnx"], **dnx_f.get(ms, {})}
                    mn_base = e.get("mn_ip", mn_np.get(ms, {}) if pname == "np246" else {})
                    mn_u = {**mn_base, **mn_f.get(key_p, {})}
                    valid_f = [s for s in f_cands if (s in v10_u and s in v9_u and s in s22_1_u and s in s22_2_u and s in d2_u and s in dnx_u and s in mn_u)]
                    if not valid_f:
                        d = 0.0
                    else:
                        union = cur25 + valid_f
                        def fz(ds):
                            zs = []
                            for dd in ds:
                                v, ok = _strict_vec(dd, union)
                                if ok:
                                    zv, okz = _strict_z(v)
                                    if okz: zs.append(zv)
                            return np.mean(zs, axis=0) if zs else np.zeros(len(union))
                        z4 = fz([v10_u, v9_u])
                        zx = fz([s22_1_u, s22_2_u])
                        zd = fz([d2_u, dnx_u])
                        zb_arr = np.array([float(mn_u[s][0]) if s in mn_u else np.nan for s in union])
                        zb = _strict_z(zb_arr)[0] if np.all(np.isfinite(zb_arr)) else np.zeros(len(union))
                        if shuf:
                            nt = len(valid_f)
                            z4[25:] = rng.normal(0, 1, nt); zx[25:] = rng.normal(0, 1, nt); zd[25:] = rng.normal(0, 1, nt); zb[25:] = rng.normal(0, 1, nt)
                        ev = 0.30 * z4 + 0.30 * zx + 0.25 * zd + 0.15 * zb
                        cut = 22
                        picked = []
                        for j in np.argsort(-ev[25:], kind="stable"):
                            u = 25 + int(j)
                            nf = int(z4[u] > z4[cut:25].min()) + int(zx[u] > zx[cut:25].min()) + int(zd[u] > zd[cut:25].min()) + int(zb[u] > zb[cut:25].min())
                            if nf >= mf and ev[u] >= ev[cut:25].min() + mg:
                                picked.append((union[u], u))
                            if len(picked) == 3:
                                break
                        if not picked:
                            d = 0.0
                        else:
                            chg += 1
                            if mode == "lock_1_22":
                                fin = cur25[: 25 - len(picked)] + [s for s, _ in picked]
                            else:
                                fin = list(cur25[: 25 - len(picked)])
                                for s_new, u in picked:
                                    ins = len(fin)
                                    for pos in range(1, len(fin)):
                                        ii = union.index(fin[pos])
                                        nf = int(z4[u] > z4[ii]) + int(zx[u] > zx[ii]) + int(zd[u] > zd[ii]) + int(zb[u] > zb[ii])
                                        if nf >= mf and ev[u] > ev[ii] + mg:
                                            ins = pos; break
                                    fin.insert(ins, s_new)
                                fin = fin[:25]
                            assert len(fin) == 25 and fin[0] == cur25[0]
                            fin_lbls = [1 if (tik and _ik14(s) == tik) else 0 for s in fin]
                            m_new = _mrr(fin_lbls)
                            has_t_new = (m_new > 0.0)
                            if (not had_t) and has_t_new:
                                resc += 1; rks.append(fin_lbls.index(1) + 1)
                            if had_t and (not has_t_new):
                                disp += 1
                            d = m_new - base_mrr[ms]
                diffs.append(d)
                if had_t: d_ex.append(d)
                else: d_mi.append(d)
                if d > 1e-9: nW += 1
                elif d < -1e-9: nL += 1
            da = np.asarray(diffs, float)
            ci = pa.cluster_boot_ci(da, np.asarray(scafs), n_boot=4000, seed=42) if scafs else {"ci_lo_95": 0.0, "ci_hi_95": 0.0, "p_gt_0": 0.0}
            rec = dict(
                mrr=round(base_avg + float(da.mean()), 5), dmrr=round(float(da.mean()), 5),
                exist_d=round(float(np.mean(d_ex)), 5) if d_ex else 0.0,
                miss_d=round(float(np.mean(d_mi)), 5) if d_mi else 0.0,
                ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
                W=nW, L=nL, resc=resc, disp=disp, rks=sorted(rks), chg=chg,
            )
            out_p["configs"][cname] = rec
            print(f"  [{pname:5s}] {cname:26s} | MRR={rec['mrr']:.5f} ({rec['dmrr']:+.5f}) | ex={rec['exist_d']:+.5f} mi={rec['miss_d']:+.5f} | {nW}W/{nL}L resc=+{resc} disp=-{disp} rks={rec['rks']}", flush=True)
        return out_p

    print("\n================ [PILLAR 1: PURE-DOWNSTREAM v2_pool+LOTUS RESCUE — ZERO Top-100 PEEK!] ================")
    res_cb = eval_panel_rescue("cb", "CB", cb_mids, cb_post_s33, cb_base_mrr, cb_md, cb_fish, cb_d2_f, cb_dnx_f, cb_truth_ik, scafs=None)
    res_np = eval_panel_rescue("np246", "NP", np_mids, np_post_s33, np_base_mrr, np_md, np_fish, np_d2_f, np_dnx_f, np_truth_ik, scafs=np_scafs)

    out = dict(
        elapsed_s=round(time.time() - t0, 1),
        fish_stats=dict(cb=cb_fstats, np246=np_fstats, np246_miss_fished_top12=f"{np_fish_hits}/{len(np_miss_mids)}"),
        score_secs_per_400_mols=round(score_s / (len(cb_mids) + len(np_mids)) * 400, 1),
        cb=res_cb,
        np246=res_np,
    )
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[DONE] Saved {OUT_JSON} ({out['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
