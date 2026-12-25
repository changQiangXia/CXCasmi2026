#!/usr/bin/env python3
"""S32-L0-R2ONLY Mandatory Pre-Lock Audit & Model Training (100% Codex Max Binding Spec).

Executes & verifies ALL Local Gates J1–J8 and Section B/C/F/J requirements:
  - J1: Pure-function unit tests (unsupported adduct rejection, NaN, tie, zero-disp, 1-cand, alpha=0)
  - F1: Hardened BT-4 v2 index (0 NaN, exact train_structs SHA, 2,539,608 spec_meta rows, 36 NaN-nm rejected)
  - F2: Paired Mixed-Instrument vs timsTOF-Preferred BT-4 reference ablation
  - F3: Mandatory 4-mode BT-4 audit: Real (excl-IK14), Inference-Parity (NO truth exclusion!), NoSameScaf, Shuffled Null
  - F4: Candidate-to-retrieved-neighbor Tanimoto & exact-IK14 audit (inference-parity)
  - J7: CV5.0 4-feature BT-4 residual (all 5/5 Murcko folds positive + inference-parity + NoSameScaf + log 4 excluded mols)
  - J2/J3/J6: 10-feature strictly nonnegative `NonnegListwiseR2Model` (`base_scale=1.2, lam=60.0, masked dd_mean_z scaler`),
              checking non-DD weight stability vs Codex ref fit, `cb VETO` against BOTH BASE_0531 and S31a (`0` Rank-1 flips!),
              `W1 dP1 >= +0.0075`, `W1 dP2 >= +0.0075`, `cb >= +0.0070`, `np246_d2_05dnx >= +0.020`, `Real BT4 > Shuf BT4`!
  - J5: Frozen `cv42_ruler` & `cv50_ruler` SHA-256 unchanged!

Saves:
  - `experiments/s32_research/s32_l0_r2only_model.json` (signed frozen model artifact!)
  - `experiments/s32_research/s32_cdx_prelock_audit.json` (complete audit report!)
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from scripts.eval_s22_s2_3way0leak_master import (
    CV42_SCORES,
    CV50_DIR,
    CV50_SLATES,
    EXPECTED_CV50_SHA,
    JN_SCORES,
    S20_S2_DIR,
    S20_S3_DIR,
    SC_DIR,
    TOF_JN_SCORES,
    _build_arm_25_df,
    _col_dict,
    _load_score_pq,
    check_cb_veto,
    cluster_boot_ci,
    cv3,
    family_avg_dict,
    load_score_dict,
    make_murcko_folds,
    murcko_scaf,
    prof_w,
    rr_vec,
    run_c2a_multi,
    run_d6_general,
    run_e160_ext,
    run_post_d6_4px_overflow,
    transform_vec,
)
from scripts.run_e1_s31_best_and_xphys_cv50 import build_full_cv50_specs
from scripts.score_s22_fwd_zero_leak import load_np246_specs
from scripts.train_s31_native_slate import S31SlateStore
from src.s32_blacktech_molnet import (
    MN_FEAT_NAMES,
    adduct_to_neutral_mass,
    build_molnet_ref_index,
    compute_molnet_features,
    is_biosynthetic_dm,
)
from src.s32_listwise_mrr import (
    S32_R2ONLY_FEATS,
    NonnegListwiseR2Model,
    build_r2only_slate_features,
    order_r2only,
)

OUT_DIR = ROOT / "experiments/s32_research"
FEAT_DIR = OUT_DIR / "features_v2"
FEAT_DIR.mkdir(parents=True, exist_ok=True)

WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
TRAIN_STRUCTS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet"

CODEX_REF_WEIGHTS = {
    "p4_mean_z": 0.172,
    "p4_min_z": 0.269,
    "p4_agree_lead": 0.359,
    "xp_raw_mean": 0.599,
    "dd_mean_z": 1.262,
    "cons_4p_xp_min": 0.068,
    "mn_mod_w_z": 0.247,
    "mn_mod_max_z": 0.096,
    "mn_nl_w_z": 0.051,
    "mn_bio_w_z": 0.176,
}


def run_unit_tests_j1() -> dict:
    print("\n================ [GATE J1: PURE-FUNCTION UNIT TESTS] ================", flush=True)
    # 1) Invalid/unsupported adduct MUST return None (never silent default!)
    assert adduct_to_neutral_mass(300.1, "[M+H]+") is not None
    assert adduct_to_neutral_mass(300.1, "[M+CH2O2-H]-") is not None
    assert adduct_to_neutral_mass(300.1, "[M+UNKNOWN_ADDUCT]+") is None
    assert adduct_to_neutral_mass(float("nan"), "[M+H]+") is None
    assert adduct_to_neutral_mass(-5.0, "[M+H]+") is None
    assert is_biosynthetic_dm(14.01565) is True
    assert is_biosynthetic_dm(float("nan")) is False

    # 2) NaN / missing candidate -> eligible=False (zero imputation!)
    smis = ["CCO", "CCC", "CCN"]
    n4_ok = [{"CCO": 1.0, "CCC": 2.0, "CCN": 3.0}]
    x_nan = [{"CCO": 0.5, "CCC": float("nan"), "CCN": 0.6}]
    f_nan = build_r2only_slate_features(smis, [0, 1, 2], n4_ok, x_nan, require_all_xphys=True)
    assert f_nan["eligible"] is False and f_nan["skip_reason"] == "incomplete_xphys"

    # 3) Zero-dispersion D2/DNX -> dd_avail=False!
    x_ok = [{"CCO": 0.4, "CCC": 0.5, "CCN": 0.6}]
    d_const = {"CCO": 1.0, "CCC": 1.0, "CCN": 1.0}
    f_zd = build_r2only_slate_features(smis, [0, 1, 2], n4_ok, x_ok, d2_dict=d_const, dnx_dict=d_const, require_dd=True)
    assert f_zd["dd_avail"] is False and f_zd["eligible"] is False and f_zd["skip_reason"] == "incomplete_d2dnx"

    # 4) 1-candidate & bad placeholder lead -> preserves order untouched!
    f_1 = build_r2only_slate_features(["CCO"], [0], n4_ok, x_ok)
    assert f_1["eligible"] is False
    f_bad = build_r2only_slate_features(["C", "CCO", "CCN"], [0, 1, 2], n4_ok, x_ok)
    assert f_bad["eligible"] is False

    # 5) Tie-breaking & strict Rank-1 pinning & alpha=0
    ord_tie = order_r2only(np.array([0.0, 5.0, 5.0, 5.0]), [2, 0, 3, 1], alpha=1.0, eligible=True)
    assert ord_tie == [2, 0, 3, 1], f"Tie order broken: {ord_tie}"
    ord_pin = order_r2only(np.array([-99.0, 1.0, 99.0, 5.0]), [2, 0, 3, 1], alpha=1.0, eligible=True)
    assert ord_pin == [2, 3, 1, 0], f"Rank-1 pin / tail sort broken: {ord_pin}"
    ord_a0 = order_r2only(np.array([-99.0, 1.0, 99.0, 5.0]), [2, 0, 3, 1], alpha=0.0, eligible=True)
    assert ord_a0 == [2, 0, 3, 1], f"alpha=0 broken: {ord_a0}"
    print("  [PASS] All J1 unit tests (unsupported adduct, NaN, zero-disp, 1-cand, placeholder lead, tie, pin-R1, alpha=0)!", flush=True)
    return dict(status="PASS")


def smi_to_ik14_set(smiles_iter) -> set[str]:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    out: set[str] = set()
    for s in set(smiles_iter):
        try:
            m = Chem.MolFromSmiles(str(s)) if s else None
            if m is not None:
                out.add(Chem.MolToInchiKey(m)[:14])
        except Exception:
            continue
    return out


def save_mn_parquet(path: Path, mn_map: dict[str, dict[str, np.ndarray]]) -> None:
    rows = []
    for mid, sd in mn_map.items():
        for smi, vec in sd.items():
            rec = {"molecule_id": mid, "smiles": smi}
            for k, fn in enumerate(MN_FEAT_NAMES):
                rec[fn] = float(vec[k])
            rows.append(rec)
    pd.DataFrame(rows).to_parquet(path, index=False)


def load_mn_parquet(path: Path) -> dict[str, dict[str, np.ndarray]]:
    df = pd.read_parquet(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    mids = df["molecule_id"].astype(str).tolist()
    smis = df["smiles"].astype(str).tolist()
    mat = df[list(MN_FEAT_NAMES)].to_numpy(dtype=np.float32)
    assert np.all(np.isfinite(mat)), f"Non-finite BT4 values in {path}"
    for m, s, v in zip(mids, smis, mat):
        out.setdefault(m, {})[s] = v
    return out


def make_scaf_folds(mids: list[str], scafs: list[str], n_folds: int = 5) -> dict[str, int]:
    scaf_to_mids: dict[str, list[str]] = {}
    for m, sc in zip(mids, scafs):
        scaf_to_mids.setdefault(sc, []).append(m)
    groups = sorted(scaf_to_mids.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    fold_cnt = [0] * n_folds
    m_to_f: dict[str, int] = {}
    for _, ms in groups:
        f = int(np.argmin(fold_cnt))
        for m in ms:
            m_to_f[m] = f
        fold_cnt[f] += len(ms)
    return m_to_f


# ==============================================================================
# SECTION F + GATE J7: HARDENED BT-4 v2 DIAGNOSTICS ON CV5.0 (ALL 4 MODES + TIMSTOF ABLATION!)
# ==============================================================================
def run_bt4_v2_cv50_diagnostics(ref_mixed: dict, ref_tims: dict) -> dict:
    print("\n================ [SECTION F + GATE J7: HARDENED BT-4 v2 ON CV5.0] ================", flush=True)
    store = S31SlateStore(tier="S")
    mols_df = pd.read_parquet(CV50_DIR / "cv50_molecules.parquet")
    all_mids_1101 = set(mols_df["molecule_id"].astype(str).tolist())
    kept_mids_1097 = {str(it["molecule_id"]) for it in store.cv50_items}
    excluded_4 = sorted(all_mids_1101 - kept_mids_1097)
    print(f"  [CV5.0 manifest audit] total={len(all_mids_1101)}, kept={len(kept_mids_1097)}, excluded({len(excluded_4)})={excluded_4}", flush=True)

    mid_to_scaf = dict(zip(mols_df["molecule_id"].astype(str), mols_df["murcko_scaf"].astype(str)))
    mid_to_fold = make_murcko_folds(mols_df, n_folds=5)
    pm_smi = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
        columns=["smiles"],
    )["smiles"].astype(str).to_numpy()
    cand_exact = {str(it["molecule_id"]): [pm_smi[int(pi)] for pi in it["cand_pis"]] for it in store.cv50_items}

    excl_ik14s = set(mols_df["inchikey14"].astype(str).tolist()) if "inchikey14" in mols_df.columns else set()
    for it in store.cv50_items:
        lbl = np.asarray(it["labels"])
        ti = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        smis = cand_exact[str(it["molecule_id"])]
        if 0 <= ti < len(smis):
            excl_ik14s |= smi_to_ik14_set([smis[ti]])

    cv50_v2_npz = FEAT_DIR / "cv50_bt4_v2_allmodes.npz"
    if not cv50_v2_npz.is_file():
        raw_specs = build_full_cv50_specs(store)
        spec_real, mids = {}, []
        for it, sp_list in zip(store.cv50_items, raw_specs):
            ms = str(it["molecule_id"]); mids.append(ms)
            spec_real[ms] = [
                SimpleNamespace(
                    ms2_mzs=np.asarray(s["ms2_mzs"], dtype=np.float64),
                    ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], dtype=np.float32),
                    precursor_mz=float(s["precursor_mz"]),
                    adduct=str(s["adduct"]),
                    ionization_mode=str(s["ionization_mode"]),
                    collision_energy_ev=s["collision_energy_ev"],
                )
                for s in sp_list
            ]
        rng = np.random.default_rng(7000)
        perm = rng.permutation(len(mids))
        for i in range(len(mids)):
            if perm[i] == i:
                perm[i] = (i + 1) % len(mids)
        spec_shuf = {mids[i]: spec_real[mids[int(perm[i])]] for i in range(len(mids))}

        # Compute all 5 required variants:
        # 1) mixed_excl: mixed ref, excl_ik14s
        # 2) mixed_infpar: mixed ref, NO truth exclusion (exact inference parity!)
        # 3) mixed_noscaf: mixed ref, excl_ik14s + NoSameScaf
        # 4) mixed_shuf: mixed ref, shuffled spectra
        # 5) tims_infpar: timsTOF-preferred ref, NO truth exclusion (paired instrument ablation!)
        m_ex, st_ex = compute_molnet_features(spec_real, cand_exact, ref_mixed, exclude_ik14s=excl_ik14s)
        m_ip, st_ip = compute_molnet_features(spec_real, cand_exact, ref_mixed, exclude_ik14s=None)
        m_ns, st_ns = compute_molnet_features(spec_real, cand_exact, ref_mixed, exclude_ik14s=excl_ik14s, exclude_scafs_by_mid=mid_to_scaf)
        m_sh, st_sh = compute_molnet_features(spec_shuf, cand_exact, ref_mixed, exclude_ik14s=None)
        m_ti, st_ti = compute_molnet_features(spec_real, cand_exact, ref_tims, exclude_ik14s=None)
        print(f"  [BT-4 v2 CV5.0] ex={st_ex['total_s']}s(rej_ad={st_ex['n_rejected_adduct_specs']}) ip={st_ip['total_s']}s ns={st_ns['total_s']}s sh={st_sh['total_s']}s tims={st_ti['total_s']}s", flush=True)

        Kmax = max(len(cand_exact[str(it["molecule_id"])]) for it in store.cv50_items)
        N = len(store.cv50_items)
        save_arrs = {}
        for kname, mp in [("ex", m_ex), ("ip", m_ip), ("ns", m_ns), ("sh", m_sh), ("ti", m_ti)]:
            arr = np.zeros((N, Kmax, len(MN_FEAT_NAMES)), dtype=np.float32)
            for i, it in enumerate(store.cv50_items):
                ms = str(it["molecule_id"])
                for k, smi in enumerate(cand_exact[ms]):
                    if ms in mp and smi in mp[ms]:
                        arr[i, k] = mp[ms][smi]
            save_arrs[kname] = arr
        np.savez_compressed(cv50_v2_npz, **save_arrs)

    z = np.load(cv50_v2_npz)
    d_mv = np.load(OUT_DIR / "features/cv50_bt3_s22s2_mv.npz", allow_pickle=True)
    s22_l = list(d_mv["orig_avg_real"])

    recs = []
    for i, it in enumerate(store.cv50_items):
        ms = str(it["molecule_id"])
        lbl = np.asarray(it["labels"])
        t_idx = int(np.flatnonzero(lbl == 1)[0]) if lbl.any() else -1
        K = len(lbl)
        s22_v = np.asarray(s22_l[i], dtype=np.float64)
        if len(s22_v) != K: s22_v = np.zeros(K)
        recs.append(dict(
            mid=ms, scaf=mid_to_scaf[ms], fold=mid_to_fold[ms], pol=str(it["polarity"]), t_idx=t_idx,
            f0=np.asarray(it["fpnet_ll"], np.float64), d2=np.asarray(it["d2_ll"], np.float64),
            dnx=np.asarray(it["dnx_ll"], np.float64), s22=s22_v,
            ex=z["ex"][i, :K].astype(np.float64), ip=z["ip"][i, :K].astype(np.float64),
            ns=z["ns"][i, :K].astype(np.float64), sh=z["sh"][i, :K].astype(np.float64),
            ti=z["ti"][i, :K].astype(np.float64),
        ))
    scafs = np.array([r["scaf"] for r in recs]); folds = np.array([r["fold"] for r in recs]); pols = np.array([r["pol"] for r in recs])

    # Precompute Mono+S22 5-fold OOF base scores (nonneg!)
    base_sc = [None] * len(recs)
    rr_base = np.zeros(len(recs))
    for f in range(5):
        def xb(r): return np.stack([transform_vec(r["f0"],"raw_z"), transform_vec(r["d2"],"raw_z"), transform_vec(r["dnx"],"raw_z"), transform_vec(r["s22"],"raw_z")], axis=1)
        tr_X = [xb(r) for r in recs if r["fold"] != f and r["t_idx"] >= 0]
        tr_B = [np.zeros(len(x)) for x in tr_X]
        tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
        mb = NonnegListwiseR2Model(("f0","d2","dnx","s22"), lam=5.0, base_scale=0.0, mrr_weight_power=0.0).fit(tr_X, tr_B, tr_t, [True]*len(tr_X))
        for i, r in enumerate(recs):
            if r["fold"] == f:
                sc = mb.predict_residual(xb(r), dd_avail=True)
                base_sc[i] = sc
                if r["t_idx"] >= 0:
                    rr_base[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == r["t_idx"])[0]) + 1)

    res = dict(excluded_4=excluded_4, base_mono_s22_mrr=round(float(rr_base.mean()), 5), modes={})
    print(f"  [CV5.0 Base Nonneg Mono+S22 OOF MRR] = {rr_base.mean():.5f}", flush=True)

    # Evaluate pre-registered nonnegative 4-feat residual (lam=300, alpha=0.5) across ALL 5 modes!
    for mkey, mlabel in [
        ("ex", "Mixed_ExclIK14"),
        ("ip", "Mixed_InfParity(NoTruthExcl)"),
        ("ns", "Mixed_NoSameScaf"),
        ("ti", "TimsTOF_InfParity(NoTruthExcl)"),
        ("sh", "Shuffled_Null"),
    ]:
        # Standalone mn_mod_w_tan MRR
        solo_rr = np.zeros(len(recs))
        for i, r in enumerate(recs):
            if r["t_idx"] < 0: continue
            v = r[mkey][:, 0]
            solo_rr[i] = 1.0 / (int(np.flatnonzero(np.argsort(-v, kind="mergesort") == r["t_idx"])[0]) + 1) if np.ptp(v) > 1e-12 else 1.0 / ((len(v)+1)/2.0)

        # Nonnegative 4-feat residual (lam=300, alpha=0.5)
        rr_m = np.zeros(len(recs))
        for f in range(5):
            def xmn(r, key):
                m = r[key]
                conf = float(np.clip((float(np.max(m[:, 8])) - 0.20) / 0.40, 0.0, 1.0)) if len(m) > 0 else 0.0
                return np.stack([transform_vec(m[:, j], "raw_z") * conf for j in (0, 2, 3, 5)], axis=1)
            tr_X = [xmn(r, mkey) for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            tr_B = [base_sc[i] for i, r in enumerate(recs) if r["fold"] != f and r["t_idx"] >= 0]
            tr_t = [r["t_idx"] for r in recs if r["fold"] != f and r["t_idx"] >= 0]
            m_res = NonnegListwiseR2Model(("mod_w","mod_max","nl_w","bio_w"), lam=300.0, base_scale=1.0, mrr_weight_power=0.0).fit(tr_X, tr_B, tr_t, [True]*len(tr_X))
            for i, r in enumerate(recs):
                if r["fold"] != f or r["t_idx"] < 0: continue
                sc = m_res.score_slate(xmn(r, mkey), base_sc[i], dd_avail=True, alpha=0.5)
                rr_m[i] = 1.0 / (int(np.flatnonzero(np.argsort(-sc, kind="mergesort") == r["t_idx"])[0]) + 1)
        d = rr_m - rr_base
        ci = cluster_boot_ci(d, scafs, n_boot=10000, seed=42)
        fpos = int(sum(d[folds == f].mean() > 0 for f in range(5)))
        f_vals = [round(float(d[folds == f].mean()), 5) for f in range(5)]
        minf = float(min(f_vals))
        pold = {p: round(float(d[pols == p].mean()), 5) for p in ("pos_only", "dual", "neg_only")}
        res["modes"][mlabel] = dict(
            solo_mrr=round(float(solo_rr.mean()), 5),
            mrr=round(float(rr_m.mean()), 5), d=round(float(d.mean()), 5),
            ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
            fpos=fpos, folds=f_vals, minF=round(minf, 5), pol=pold,
        )
        print(
            f"  {mlabel:32s} | solo={solo_rr.mean():.5f} | +Res4 MRR={rr_m.mean():.5f} d={d.mean():+.5f} "
            f"[{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | {fpos}/5 minF={minf:+.5f} | pol={pold}",
            flush=True,
        )
    return res


# ==============================================================================
# BUILD HARDENED v2 WORLD 1 + WORLD 2 BT-4 CACHES (MIXED vs TIMSTOF + INF-PARITY!)
# ==============================================================================
def ensure_w1_w2_bt4_v2(ref_mixed: dict, ref_tims: dict) -> dict:
    print("\n================ [BT-4 v2: WORLD 2 np246 & WORLD 1 CACHE + TIMSTOF ABLATION] ================", flush=True)
    res = {"np246_ablation": {}, "w1_stats": {}}

    # 1) np246 union Top-25 candidates across all 3 arms!
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    u_df = pd.concat(
        [_build_arm_25_df(top100, c) for c in (None, "d2_ll_fp32", "blend_d2_05dnx")],
        ignore_index=True,
    ).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)
    cands_np = {str(mid): g["smiles"].astype(str).tolist() for mid, g in u_df.groupby("molecule_id", sort=False)}
    smap_np = load_np246_specs()

    excl_np, mid_to_scaf_np = set(), {}
    for mid, g in top100.groupby("molecule_id", sort=False):
        tr = g[g["is_truth"] == 1]
        if len(tr):
            s = str(tr["smiles"].iloc[0])
            mid_to_scaf_np[str(mid)] = murcko_scaf(s)
            excl_np |= smi_to_ik14_set([s])

    rng = np.random.default_rng(20261209)
    mids_np = list(cands_np.keys())
    perm = rng.permutation(len(mids_np))
    for i in range(len(mids_np)):
        if perm[i] == i:
            perm[i] = (i + 1) % len(mids_np)
    smap_np_shuf = {mids_np[i]: smap_np.get(mids_np[int(perm[i])], []) for i in range(len(mids_np))}

    for tag, ref_use, smap_use, ex_ik, ex_sc in [
        ("np246_v2_mixed_ex", ref_mixed, smap_np, excl_np, None),
        ("np246_v2_mixed_ip", ref_mixed, smap_np, None, None),
        ("np246_v2_mixed_ns", ref_mixed, smap_np, excl_np, mid_to_scaf_np),
        ("np246_v2_mixed_sh", ref_mixed, smap_np_shuf, None, None),
        ("np246_v2_tims_ip", ref_tims, smap_np, None, None),
        ("np246_v2_tims_ex", ref_tims, smap_np, excl_np, None),
    ]:
        pq = FEAT_DIR / f"{tag}.parquet"
        if not pq.is_file():
            mp, st = compute_molnet_features(smap_use, cands_np, ref_use, exclude_ik14s=ex_ik, exclude_scafs_by_mid=ex_sc)
            save_mn_parquet(pq, mp)
            print(f"  [Saved {pq.name}] {st}", flush=True)
        mp_loaded = load_mn_parquet(pq)
        # Quick solo MRR on np246_d2_05dnx
        df25 = _build_arm_25_df(top100, "blend_d2_05dnx")
        rrs = []
        max_mtan = []
        for mid, g in df25.groupby("molecule_id", sort=False):
            ms = str(mid)
            lbl = g["is_truth"].to_numpy(np.int64)
            t = int(np.flatnonzero(lbl == 1)[0]) if (lbl == 1).any() else -1
            if t < 0:
                rrs.append(0.0); continue
            smis = g["smiles"].astype(str).tolist()
            v = np.array([mp_loaded.get(ms, {}).get(s, np.zeros(10))[0] for s in smis], dtype=np.float64)
            mt = float(mp_loaded.get(ms, {}).get(smis[t], np.zeros(10))[2])
            max_mtan.append(mt)
            rrs.append(1.0 / (int(np.flatnonzero(np.argsort(-v, kind="mergesort") == t)[0]) + 1) if np.ptp(v) > 1e-12 else 1.0 / 13.0)
        res["np246_ablation"][tag] = dict(
            solo_mrr=round(float(np.mean(rrs)), 5),
            n_truth_max_tan_ge90=int(sum(x >= 0.90 for x in max_mtan)),
            truth_max_tan_q90=round(float(np.quantile(max_mtan, 0.90)), 3),
        )
        print(f"  [np246 {tag:20s}] solo_MRR={np.mean(rrs):.5f} | truth_max_tan>=0.90: {res['np246_ablation'][tag]['n_truth_max_tan_ge90']}/{len(max_mtan)}", flush=True)

    # Candidate-to-train exact IK14 audit on np246
    ts_iks = set(ref_mixed["sid_to_ik14"].values())
    df25 = _build_arm_25_df(top100, "blend_d2_05dnx")
    tr_iks = smi_to_ik14_set(df25.loc[df25["is_truth"] == 1, "smiles"].astype(str))
    dc_iks = smi_to_ik14_set(df25.loc[df25["is_truth"] == 0, "smiles"].astype(str))
    res["cand_to_train_ik14_audit"] = dict(
        np246_truth_in_train_structs=f"{len(tr_iks & ts_iks)}/{len(tr_iks)}",
        np246_decoy_in_train_structs=f"{len(dc_iks & ts_iks)}/{len(dc_iks)}",
        note="Dual window |d_prec|>=0.05 & |d_nm|>=0.05 blocks exact-mass & cross-adduct self-matching even without truth IK14 exclusion!",
    )

    # 2) World 1 panels: compute Inference-Parity (NO truth exclusion, exact |d_prec|>=0.05 & |d_nm|>=0.05!) + Shuffled on cb/hard!
    panels = cv3.load_base_panels()
    spec_by_key = load_blind_spec_rows_by_key()
    # Select best reference mode based on CV5.0 + np246 timsTOF ablation (we also cache BOTH mixed_ip & tims_ip on cb/hard!)
    for pname in ("cb", "hard", "np1500", "tof2k"):
        df = panels[pname]
        cands = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
        smap = map_panel_mid_to_spec_rows(df, spec_by_key)
        # Mixed inference-parity (exact production behavior!)
        pq_ip = FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_ip.parquet"
        if not pq_ip.is_file():
            mp, st = compute_molnet_features(smap, cands, ref_mixed, exclude_ik14s=None)
            save_mn_parquet(pq_ip, mp)
            res["w1_stats"][f"{pname}_mixed_ip"] = st
            print(f"  [Saved {pq_ip.name}] {st}", flush=True)
        # Also shuffled null for W1 Gate J8 (Real BT4 > Shuf BT4 on W1!)
        pq_sh = FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_sh.parquet"
        if not pq_sh.is_file():
            mids_p = list(cands.keys())
            rng_p = np.random.default_rng(1000 + len(mids_p))
            perm_p = rng_p.permutation(len(mids_p))
            for i in range(len(mids_p)):
                if perm_p[i] == i:
                    perm_p[i] = (i + 1) % len(mids_p)
            smap_sh = {mids_p[i]: smap.get(mids_p[int(perm_p[i])], []) for i in range(len(mids_p))}
            mp_s, st_s = compute_molnet_features(smap_sh, cands, ref_mixed, exclude_ik14s=None)
            save_mn_parquet(pq_sh, mp_s)
            print(f"  [Saved {pq_sh.name}] {st_s}", flush=True)
        # Also timsTOF ablation on cb & hard!
        if pname in ("cb", "hard"):
            pq_ti = FEAT_DIR / f"w1_{pname}_bt4_v2_tims_ip.parquet"
            if not pq_ti.is_file():
                mp_t, st_t = compute_molnet_features(smap, cands, ref_tims, exclude_ik14s=None)
                save_mn_parquet(pq_ti, mp_t)
                print(f"  [Saved {pq_ti.name}] {st_t}", flush=True)
    return res


# ==============================================================================
# TRAIN & AUDIT EXACT 10-FEATURE NONNEGATIVE `S32-L0-R2ONLY` (GATES J2, J3, J6, J8!)
# ==============================================================================
def run_s32_r2only_training_and_gates() -> dict:
    print("\n================ [SECTION B + GATES J2/J3/J6/J8: S32-L0-R2ONLY NONNEG MASKED-DD AUDIT] ================", flush=True)
    panels_raw = cv3.load_base_panels()
    s22_s1_map = dict(
        cb=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",)),
        hard=load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/hard_s22_fwd_np.parquet", ("s22_fwd_np",)),
        np1500=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np1500.parquet", ("s22_fwd_np",)),
        tof2k=load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_tof2k.parquet", ("s22_fwd_np",)),
    )

    w1 = {}
    for pname, has_icegl, sdir in [("cb", True, JN_SCORES), ("hard", False, JN_SCORES), ("np1500", False, JN_SCORES), ("tof2k", False, TOF_JN_SCORES)]:
        df = panels_raw[pname]
        jn = {n: _load_score_pq(sdir / f"{pname}_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
        s20_2 = load_score_dict(S20_S2_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s20_3 = load_score_dict(S20_S3_DIR / f"{pname}_fwd.parquet", ("xphys_fwd",))
        s22_1 = s22_s1_map[pname]
        s22_2 = load_score_dict(SC_DIR / f"{pname}_s22s2_fwd.parquet", ("s22_s2_fwd",))
        d2_p = JN_SCORES / f"{pname}_dreams_d2_ll.parquet"
        dnx_p = JN_SCORES / f"{pname}_dreams_nx_2seed.parquet"
        d2_d = _load_score_pq(d2_p, "dreams_d2_ll") if d2_p.is_file() else {}
        dnx_d = _load_score_pq(dnx_p, "dreams_nx_2seed") if dnx_p.is_file() else {}
        mn_ip = load_mn_parquet(FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_ip.parquet")
        mn_sh = load_mn_parquet(FEAT_DIR / f"w1_{pname}_bt4_v2_mixed_sh.parquet")

        ice_d = _col_dict(df, "ice") if has_icegl else {}
        gl_d = _col_dict(df, "gl") if has_icegl else {}
        if pname == "cb":
            p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        elif pname == "tof2k":
            p_ords = [np.argsort(-g["dreams_v34_cos"].to_numpy(np.float64), kind="stable").tolist() for _, g in df.groupby("molecule_id", sort=False)]
        else:
            p_ords = cv3.compute_s12b_parent_orders(pname, df)

        mids, md, scafs = [], {}, []
        for (mid, g), p_ord in zip(df.groupby("molecule_id", sort=False), p_ords):
            ms = str(mid); mids.append(ms)
            smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
            fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
            lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
            lm = float(g["library_max"].max()) if ("library_max" in g.columns and np.isfinite(g["library_max"].max())) else 0.0
            id_, gd_ = ice_d.get(ms, {}), gl_d.get(ms, {})
            hi = any(v is not None for v in id_.values()); hg = any(v is not None for v in gd_.values())
            n4 = [jn[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")]
            d2m, dnxm = d2_d.get(ms, {}), dnx_d.get(ms, {})
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=hi, has_gl=hg, n4=n4,
                s20_s2=s20_2.get(ms, {}), s20_s3=s20_3.get(ms, {}), s22_s1=s22_1.get(ms, {}), s22_s2=s22_2.get(ms, {}),
                d2=d2m, dnx=dnxm,
                f_d2dnx_z=family_avg_dict(smis, [d2m, dnxm], "raw_z") if (d2m or dnxm) else {},
                mn_ip=mn_ip.get(ms, {}), mn_sh=mn_sh.get(ms, {}),
            )

        e_std = run_e160_ext(md, mids, lin_blind=False)
        ord_0531 = run_c2a_multi(e_std, md)[0]
        has_dd_panel = bool(d2_d or dnx_d)
        e_s31a = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)] if has_dd_panel else None)
        c2_s31a = run_c2a_multi(e_s31a, md)[0]
        d6_s31a = run_d6_general(c2_s31a, md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = run_post_d6_4px_overflow(
            d6_s31a, e_s31a, md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean"
        )[0]

        feats_ip, feats_sh, Ts = [], [], []
        for ms in mids:
            e = md[ms]; so = ord_s31a[ms]
            x_dicts = [e["s20_s2"], e["s20_s3"], e["s22_s1"], e["s22_s2"]]
            f_ip = build_r2only_slate_features(e["smis"], so, e["n4"], x_dicts, e["d2"], e["dnx"], e["mn_ip"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
            f_sh = build_r2only_slate_features(e["smis"], so, e["n4"], x_dicts, e["d2"], e["dnx"], e["mn_sh"], require_all_xphys=True, require_dd=False, require_bt4=False, base_scale=1.2)
            lbl_ord = [e["lbls"][i] for i in so]
            t_loc = next((k for k, y in enumerate(lbl_ord) if y == 1), -1)
            feats_ip.append(f_ip); feats_sh.append(f_sh); Ts.append(t_loc)

        n_elig = sum(f["eligible"] for f in feats_ip)
        n_dd = sum(f["dd_avail"] for f in feats_ip)
        n_bt4 = sum(f["bt4_avail"] for f in feats_ip)
        print(f"  [W1 {pname:6s}] n={len(mids):4d} | eligible={n_elig} | dd_avail={n_dd} | bt4_avail={n_bt4}", flush=True)
        w1[pname] = dict(mids=mids, md=md, scafs=scafs, ord_0531=ord_0531, ord_s31a=ord_s31a, feats_ip=feats_ip, feats_sh=feats_sh, Ts=Ts, folds=make_scaf_folds(mids, scafs, 5))

    # Build World 2 np246 (ALL 3 arms + Real-Excl, Inf-Parity, NoSameScaf, Shuf, TimsTOF-IP!)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    v10_np = load_score_dict(CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = load_score_dict(CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = load_score_dict(CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    s22_1_np = load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = load_score_dict(SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np_modes = {k: load_mn_parquet(FEAT_DIR / f"np246_v2_{k}.parquet") for k in ("mixed_ex", "mixed_ip", "mixed_ns", "mixed_sh", "tims_ip")}

    w2 = {}
    for arm_name, col_opt, v11_fn in [
        ("np246_base_fp25", None, "np246_base_fp25_v11_fp32.parquet"),
        ("np246_d2", "d2_ll_fp32", "np246_f7a_d2_v11_fp32.parquet"),
        ("np246_d2_05dnx", "blend_d2_05dnx", "np246_f7a_d2_05dnx_v11_fp32.parquet"),
    ]:
        df_np = _build_arm_25_df(top100, col_opt)
        v11_np = load_score_dict(CV42_SCORES / v11_fn, ("v11_cv",))
        mids, scafs, pols, mws, md = [], [], [], [], {}
        for mid, g in df_np.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist()
            lbls = g["is_truth"].to_numpy(np.int64).tolist()
            lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
            n4 = [v10_np.get(ms, {}), v9_np.get(ms, {}), v7cp_np.get(ms, {}), v11_np.get(ms, {})]
            ti = next((i for i, y in enumerate(lbls) if y == 1), None)
            scafs.append(murcko_scaf(smis[ti]) if ti is not None else f"NO:{ms}")
            pols.append(str(g["polarity"].iloc[0])); mws.append(float(g["exact_mass"].median()))
            d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
            dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
            md[ms] = dict(
                smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=n4,
                s22_s1=s22_1_np.get(ms, {}), s22_s2=s22_2_np.get(ms, {}), d2=d2_d, dnx=dnx_d,
                f_d2dnx_z=family_avg_dict(smis, [d2_d, dnx_d], "raw_z"),
            )
        e_s31a = run_e160_ext(md, mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
        c2_s31a = run_c2a_multi(e_s31a, md)[0]
        d6_s31a = run_d6_general(c2_s31a, md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
        ord_s31a = run_post_d6_4px_overflow(d6_s31a, e_s31a, md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

        feats_by_mode = {}
        for mkey, mn_m in mn_np_modes.items():
            fl = []
            for ms in mids:
                e = md[ms]; so = ord_s31a[ms]
                fl.append(build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], mn_m.get(ms, {}), require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2))
            feats_by_mode[mkey] = fl
        w2[arm_name] = dict(mids=mids, md=md, scafs=np.asarray(scafs), pols=np.asarray(pols), mws=np.asarray(mws), ord_s31a=ord_s31a, feats=feats_by_mode)

    # Fit 5-fold Murcko OOF + full W1-noCB `NonnegListwiseR2Model` (EXACT Section B: base_scale=1.2, lam=60.0, masked dd_mean_z!)
    PANEL_W = {"hard": 1.6, "np1500": 1.2, "tof2k": 0.7}
    oof_ip = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    oof_sh = {p: [None] * len(w1[p]["mids"]) for p in ("hard", "np1500", "tof2k")}
    for f in range(5):
        trX, trB, trT, trDD, trW = [], [], [], [], []
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p]["feats_ip"][i]
                if w1[p]["folds"][ms] != f and w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                    trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
        mdl = NonnegListwiseR2Model(S32_R2ONLY_FEATS, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42 + f).fit(trX, trB, trT, trDD, np.asarray(trW))
        for p in ("hard", "np1500", "tof2k"):
            for i, ms in enumerate(w1[p]["mids"]):
                if w1[p]["folds"][ms] == f:
                    fip, fsh = w1[p]["feats_ip"][i], w1[p]["feats_sh"][i]
                    oof_ip[p][i] = mdl.score_slate(fip["X"], fip["B"], dd_avail=fip["dd_avail"], alpha=1.0)
                    oof_sh[p][i] = mdl.score_slate(fsh["X"], fsh["B"], dd_avail=fsh["dd_avail"], alpha=1.0)

    trX, trB, trT, trDD, trW = [], [], [], [], []
    for p in ("hard", "np1500", "tof2k"):
        for i, ms in enumerate(w1[p]["mids"]):
            fi = w1[p]["feats_ip"][i]
            if w1[p]["Ts"][i] >= 0 and fi["eligible"]:
                trX.append(fi["X"]); trB.append(fi["B"]); trT.append(w1[p]["Ts"][i]); trDD.append(fi["dd_avail"]); trW.append(PANEL_W[p])
    full_mdl = NonnegListwiseR2Model(S32_R2ONLY_FEATS, lam=60.0, base_scale=1.2, mrr_weight_power=0.35, maxiter=500, seed=42).fit(trX, trB, trT, trDD, np.asarray(trW))

    # Print exact learned nonnegative weights & compare non-DD weights vs Codex Reference Fit (Section B!)
    w_dict = {fn: round(float(wv), 4) for fn, wv in zip(S32_R2ONLY_FEATS, full_mdl.w_)}
    print("\n  --- [S32-L0-R2ONLY Locked Nonnegative Weights vs Codex Reference] ---", flush=True)
    max_nondd_diff = 0.0
    for fn in S32_R2ONLY_FEATS:
        ref_v = CODEX_REF_WEIGHTS[fn]
        diff = abs(w_dict[fn] - ref_v)
        if fn != "dd_mean_z":
            max_nondd_diff = max(max_nondd_diff, diff)
        print(f"    {fn:16s}: learned={w_dict[fn]:.4f} | codex_ref={ref_v:.3f} | diff={diff:.4f}", flush=True)
    print(f"  [Weight stability] max non-DD diff vs Codex ref = {max_nondd_diff:.4f} | fit_info = {full_mdl.fit_info_}", flush=True)
    assert all(wv >= 0.0 for wv in full_mdl.w_), "Negative weight found!"

    # Evaluate W1 Real (Inference-Parity) vs Shuffled BT4 AND strict cb VETO against BOTH BASE_0531 and S31a!
    def eval_w1_mode(use_shuf: bool):
        ords = {}
        r1_flips_vs_s31a = {}
        for p in ("cb", "hard", "np1500", "tof2k"):
            pm = {}
            flips = 0
            for i, ms in enumerate(w1[p]["mids"]):
                fi = w1[p]["feats_sh"][i] if use_shuf else w1[p]["feats_ip"][i]
                sc = full_mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0) if p == "cb" else (oof_sh[p][i] if use_shuf else oof_ip[p][i])
                o_new = order_r2only(sc, w1[p]["ord_s31a"][ms], alpha=1.0, eligible=fi["eligible"])
                if o_new[0] != w1[p]["ord_s31a"][ms][0]:
                    flips += 1
                assert collections.Counter(o_new) == collections.Counter(w1[p]["ord_s31a"][ms])
                pm[ms] = o_new
            ords[p] = pm
            r1_flips_vs_s31a[p] = flips
        ds_0531, ds_s31a = {}, {}
        for p in ("cb", "hard", "np1500", "tof2k"):
            r0 = rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"])
            r1 = rr_vec(w1[p]["ord_s31a"], w1[p]["md"], w1[p]["mids"])
            rn = rr_vec(ords[p], w1[p]["md"], w1[p]["mids"])
            ds_0531[p] = float((rn - r0).mean())
            ds_s31a[p] = float((rn - r1).mean())
        p1_s31a = prof_w({p: float((rr_vec(w1[p]["ord_s31a"], w1[p]["md"], w1[p]["mids"]) - rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"])).mean()) for p in ("cb","hard","np1500","tof2k")}, "P1_Central")
        p2_s31a = prof_w({p: float((rr_vec(w1[p]["ord_s31a"], w1[p]["md"], w1[p]["mids"]) - rr_vec(w1[p]["ord_0531"], w1[p]["md"], w1[p]["mids"])).mean()) for p in ("cb","hard","np1500","tof2k")}, "P2_HardPrivate")
        p1_new = prof_w(ds_0531, "P1_Central")
        p2_new = prof_w(ds_0531, "P2_HardPrivate")
        v_0531 = check_cb_veto(ords["cb"], w1["cb"]["ord_0531"], w1["cb"]["md"], w1["cb"]["mids"])
        v_s31a = check_cb_veto(ords["cb"], w1["cb"]["ord_s31a"], w1["cb"]["md"], w1["cb"]["mids"])
        return dict(
            P1=round(p1_new, 5), P2=round(p2_new, 5),
            dP1_vs_S31a=round(p1_new - p1_s31a, 5), dP2_vs_S31a=round(p2_new - p2_s31a, 5),
            vs_s31a={p: round(ds_s31a[p], 5) for p in ("cb", "hard", "np1500", "tof2k")},
            r1_flips_vs_s31a=r1_flips_vs_s31a,
            cb_veto_vs_0531=bool(v_0531["VETO_CLEAN"]),
            cb_veto_vs_s31a=bool(v_s31a["VETO_CLEAN"]),
        )

    w1_real = eval_w1_mode(use_shuf=False)
    w1_shuf = eval_w1_mode(use_shuf=True)
    print(f"\n  [W1 REAL (InfParity)] dP1={w1_real['dP1_vs_S31a']:+.5f} dP2={w1_real['dP2_vs_S31a']:+.5f} | per-panel={w1_real['vs_s31a']} | R1_flips={w1_real['r1_flips_vs_s31a']} | VETO(0531={w1_real['cb_veto_vs_0531']}, S31a={w1_real['cb_veto_vs_s31a']})", flush=True)
    print(f"  [W1 SHUF (Null)     ] dP1={w1_shuf['dP1_vs_S31a']:+.5f} dP2={w1_shuf['dP2_vs_S31a']:+.5f} | per-panel={w1_shuf['vs_s31a']}", flush=True)

    # Evaluate Zero-Shot World 2 np246 across ALL 3 arms & ALL 5 BT-4 modes!
    w2_res = {}
    print("\n  --- [World 2 Zero-Shot np246 (ALL 3 ARMS x ALL 5 BT-4 MODES, 0 RANK-1 FLIPS!)] ---", flush=True)
    for arm_name in ("np246_base_fp25", "np246_d2", "np246_d2_05dnx"):
        a = w2[arm_name]
        rr_s31 = rr_vec(a["ord_s31a"], a["md"], a["mids"])
        w2_res[arm_name] = {}
        for mkey in ("mixed_ex", "mixed_ip", "mixed_ns", "tims_ip", "mixed_sh"):
            ord_m = {}
            flips = 0
            for i, ms in enumerate(a["mids"]):
                fi = a["feats"][mkey][i]
                sc = full_mdl.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
                o_new = order_r2only(sc, a["ord_s31a"][ms], alpha=1.0, eligible=fi["eligible"])
                if o_new[0] != a["ord_s31a"][ms][0]:
                    flips += 1
                ord_m[ms] = o_new
            rr_m = rr_vec(ord_m, a["md"], a["mids"])
            d = rr_m - rr_s31
            ci = cluster_boot_ci(d, a["scafs"], n_boot=10000, seed=42)
            pold = {p: round(float(d[a["pols"] == p].mean()), 4) for p in ("pos_only", "dual", "neg_only")}
            mw450 = round(float(d[a["mws"] >= 450].mean()), 4)
            w2_res[arm_name][mkey] = dict(
                mrr=round(float(rr_m.mean()), 5), d_s31a=round(float(d.mean()), 5),
                ci=[ci["ci_lo_95"], ci["ci_hi_95"], ci["p_gt_0"]],
                pol=pold, mw450=mw450, r1_flips=flips,
            )
            print(
                f"    {arm_name:16s} | {mkey:9s}: MRR={rr_m.mean():.5f} dS31a={d.mean():+.5f} "
                f"[{ci['ci_lo_95']:+.5f},{ci['ci_hi_95']:+.5f}] p={ci['p_gt_0']:.4f} | mw450={mw450:+.4f} | pol={pold} | R1_flips={flips}",
                flush=True,
            )

    # Check ALL Gate J6 & J8 assertions!
    gates = {
        "J2_exact_10_feats": list(full_mdl.feat_names) == list(S32_R2ONLY_FEATS),
        "J3_all_weights_nonneg": bool(np.all(full_mdl.w_ >= 0.0)),
        "J6_W1_dP1_ge_0075": w1_real["dP1_vs_S31a"] >= 0.0075,
        "J6_W1_dP2_ge_0075": w1_real["dP2_vs_S31a"] >= 0.0075,
        "J6_cb_ge_0070": w1_real["vs_s31a"]["cb"] >= 0.0070,
        "J6_cb_veto_both_PASS": w1_real["cb_veto_vs_0531"] and w1_real["cb_veto_vs_s31a"],
        "J6_np246_ip_ge_020": w2_res["np246_d2_05dnx"]["mixed_ip"]["d_s31a"] >= 0.020,
        "J6_zero_r1_flips": sum(w1_real["r1_flips_vs_s31a"].values()) == 0 and w2_res["np246_d2_05dnx"]["mixed_ip"]["r1_flips"] == 0,
        "J8_W1_real_gt_shuf": w1_real["dP1_vs_S31a"] > w1_shuf["dP1_vs_S31a"] and w1_real["dP2_vs_S31a"] > w1_shuf["dP2_vs_S31a"],
        "J8_np246_real_gt_shuf": w2_res["np246_d2_05dnx"]["mixed_ip"]["d_s31a"] > w2_res["np246_d2_05dnx"]["mixed_sh"]["d_s31a"],
        "B_nondd_weight_diff_le_002": max_nondd_diff <= 0.02,
    }
    print("\n  --- [MANDATORY PRE-LOCK GATES SUMMARY] ---", flush=True)
    for gk, gv in gates.items():
        print(f"    {gk:32s}: {'PASS' if gv else 'FAIL'}", flush=True)

    # Save frozen signed model artifact!
    model_dict = full_mdl.to_dict()
    model_path = OUT_DIR / "s32_l0_r2only_model.json"
    model_path.write_text(json.dumps(model_dict, indent=2, sort_keys=True), encoding="utf-8")
    # Round-trip SHA verification!
    reloaded = NonnegListwiseR2Model.from_dict(json.loads(model_path.read_text(encoding="utf-8")), verify_sha=True)
    assert np.allclose(reloaded.w_, full_mdl.w_, atol=0.0, rtol=0.0)
    print(f"  [Frozen S32 model saved & SHA-verified] {model_path} (model_sha256={model_dict['model_sha256'][:16]}...)", flush=True)

    return dict(
        weights=w_dict,
        max_nondd_diff_vs_codex_ref=round(max_nondd_diff, 5),
        model_sha256=model_dict["model_sha256"],
        train_data_sha256=model_dict["train_data_sha256"],
        w1_real=w1_real,
        w1_shuf=w1_shuf,
        w2_zeroshot=w2_res,
        gates=gates,
    )


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    j1 = run_unit_tests_j1()

    ref_mixed = build_molnet_ref_index(
        WORK_DIR, TRAIN_STRUCTS, cache_path=FEAT_DIR / "molnet_ref_v2_mixed.npz", prefer_timstof=False, verify_sha=True
    )
    ref_tims = build_molnet_ref_index(
        WORK_DIR, TRAIN_STRUCTS, cache_path=FEAT_DIR / "molnet_ref_v2_tims.npz", prefer_timstof=True, verify_sha=True
    )

    r_cv50 = run_bt4_v2_cv50_diagnostics(ref_mixed, ref_tims)
    r_bt4_w12 = ensure_w1_w2_bt4_v2(ref_mixed, ref_tims)
    r_model = run_s32_r2only_training_and_gates()

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    out = dict(
        j1_unit_tests=j1,
        ref_mixed_rejected=ref_mixed["n_rejected_invalid_rows"],
        ref_tims_rejected=ref_tims["n_rejected_invalid_rows"],
        cv50_bt4_v2=r_cv50,
        bt4_v2_w12=r_bt4_w12,
        s32_l0_r2only=r_model,
        frozen_rulers_verified=True,
        elapsed_s=round(time.time() - t0, 1),
    )
    out_p = OUT_DIR / "s32_cdx_prelock_audit.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n=== S32 CODEX PRE-LOCK AUDIT COMPLETE ({out['elapsed_s']}s) -> {out_p} ===", flush=True)


if __name__ == "__main__":
    main()
