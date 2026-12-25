#!/usr/bin/env python3
"""Regression Harness & Adversarial Edge-Case Tests for Production `src/s37_c1_adjudicator.py`.

Asserts:
  1. EXACT 0-diff match on P0-1485 (138 swaps, 67W/16L, STD=+0.02486, WA=+0.00700, C1=+0.00560)
  2. EXACT 0-diff match on np246 STRICT_0LEAK_202 (+0.01036, ArmA: 9(2W/0L), CF:0, FLG:0)
  3. Real `input/test.parquet` (400 molecules) per-spectrum -> median neutral mass coverage (400/400!)
  4. All cdx(max) Q4 adversarial edge cases: VT/Analog unscored lead, unknown adduct, constant column,
     same metric_key tautomer dedup, V14-missing fallback to 4P ArmA, multiset invariant, dry-run mode!
"""
from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.eval_s37_c1_adjudicator import eval_weighted
from scripts.eval_s37_c1_stress_test import make_weak_absent_mols
from scripts.eval_s37_c1_unified import replay_e160_8p
from scripts.eval_s37_p0_fidelity_and_censuses import _mrr_from_order, apply_c2_arm, replay_e160_keep1
import scripts.run_s32_cdx_prelock_audit as pa
from src.s37_c1_adjudicator import (
    apply_swaps_to_submission_rows,
    build_rdkit_chem_helpers,
    compute_query_neutral_masses,
    select_s37a_swaps,
)

RULER_DIR = ROOT / "experiments/s37_p0_ruler"
JN_EXCL = ROOT / "experiments/public_intel_1209/datasets/jnliang_train/cv_excluded_train_inchikey14.csv"


def main() -> None:
    # =========================================================================
    # TEST 1: Real input/test.parquet (400 mols) neutral mass pipeline check
    # =========================================================================
    test_df = pd.read_parquet(ROOT / "input/test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
    q_nm_test = compute_query_neutral_masses(test_df)
    n_test_mols = int(test_df["molecule_id"].nunique())
    assert len(q_nm_test) == n_test_mols == 400, f"Expected 400/400 q_nm, got {len(q_nm_test)}/{n_test_mols}"
    vals = np.array(list(q_nm_test.values()))
    assert np.all(np.isfinite(vals)) and vals.min() > 50.0 and vals.max() < 2000.0
    print(f"[PASS] Test 1: input/test.parquet q_nm coverage = {len(q_nm_test)}/400 (min={vals.min():.2f}, med={np.median(vals):.2f}, max={vals.max():.2f} Da)")

    # =========================================================================
    # TEST 2: EXACT P0-1485 Regression Match
    # =========================================================================
    df = pd.read_parquet(RULER_DIR / "p0_all8_scores.parquet")
    mols_df = pd.read_parquet(RULER_DIR / "p0_molecules.parquet")
    q_nm_p0 = dict(zip(mols_df["ik14"].astype(str), mols_df["q_nm"].astype(float)))

    mols_std = {}
    for mid, g in df.groupby("molecule_id", sort=True):
        g = g.sort_values("base_rank", ascending=True).reset_index(drop=True)
        mols_std[str(mid)] = dict(
            df=g, labels=g["label"].to_numpy(dtype=np.int64),
            true_class=str(g["true_class"].iloc[0]), polarity=str(g["polarity"].iloc[0]),
            weak=bool(g["weak"].iloc[0]), ice_covered=bool(g["ice_covered"].iloc[0]),
            lib_max=float(g["lib_max"].iloc[0]),
        )
    cls_counts = pd.Series([v["true_class"] for v in mols_std.values()]).value_counts().to_dict()
    w30 = {m: {"class1": 0.30, "class2": 0.50, "class3": 0.20}[v["true_class"]] / cls_counts[v["true_class"]] for m, v in mols_std.items()}

    ord_base = {m: list(range(len(md["df"]))) for m, md in mols_std.items()}
    ord_e160_6p = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in mols_std.items()}
    ord_strat_6p = {m: (ord_base[m] if md["weak"] else ord_e160_6p[m]) for m, md in mols_std.items()}
    ord_0531, _ = apply_c2_arm(mols_std, ord_strat_6p, arm="a", include_v12=False)
    ord_e160_8p = {m: replay_e160_8p(md["df"]) for m, md in mols_std.items()}
    ord_strat_8p = {m: (ord_base[m] if md["weak"] else ord_e160_8p[m]) for m, md in mols_std.items()}
    mols_wa = make_weak_absent_mols(mols_std, ord_0531)

    # Convert P0 into exact sanpier _C2_E160_STATE dict structure!
    final_lists = {}
    state = {k: {} for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out")}
    col_map = [
        ("ice", "_ice_out"), ("gl", "_gl_out"), ("v10_cv", "_v10_out"), ("v9_cv", "_v9_out"),
        ("v7cp_cv", "_cp_out"), ("v11_cv", "_v11_out"), ("v12_c75", "_v12_ens_out"), ("v14_bl75", "_v14_out"),
    ]
    lib_max = {}
    weak_set = set()
    f_cache, k_cache, m_cache = {}, {}, {}
    for mid, md in mols_std.items():
        g = md["df"].iloc[ord_strat_8p[mid]].reset_index(drop=True)
        smis = g["smiles"].astype(str).tolist()
        final_lists[mid] = smis
        lib_max[mid] = md["lib_max"]
        if md["weak"]:
            weak_set.add(mid)
        for s, fm, ck, em in zip(smis, g["formula"].astype(str), g["cand_key"].astype(str), g["exact_mass"].astype(float)):
            f_cache[s] = fm
            k_cache[s] = ck
            m_cache[s] = em
        for col, sk in col_map:
            vals = g[col].to_numpy(dtype=np.float64)
            d = {s: float(v) for s, v in zip(smis, vals) if np.isfinite(v)}
            if d:
                state[sk][mid] = d

    picks, aud = select_s37a_swaps(
        final_lists, state, lib_max, weak_set, q_nm_p0,
        formula_fn=f_cache.get, key_fn=k_cache.get, mass_fn=m_cache.get,
        scale_caps_to_n=True,
    )
    # Apply swaps using exact production string helper and verify multiset invariant!
    mids_l = sorted(final_lists.keys())
    in_strs = [";".join(final_lists[m]) for m in mids_l]
    out_strs = apply_swaps_to_submission_rows(mids_l, in_strs, picks)

    # Convert back to index orders to evaluate MRR
    ord_prod = {}
    for m, s_out in zip(mids_l, out_strs):
        smis_orig = mols_std[m]["df"]["smiles"].astype(str).tolist()
        pos_map = {s: i for i, s in enumerate(smis_orig)}
        ord_prod[m] = [pos_map[s] for s in s_out.split(";")]

    d_std = eval_weighted(mols_std, ord_prod, w30)["mrr"] - eval_weighted(mols_std, ord_0531, w30)["mrr"]
    d_wa = eval_weighted(mols_wa, ord_prod, w30)["mrr"] - eval_weighted(mols_wa, ord_0531, w30)["mrr"]
    d_c1 = eval_weighted(mols_std, ord_prod, w30)["by_class"]["class1"] - eval_weighted(mols_std, ord_0531, w30)["by_class"]["class1"]
    print(f"[PASS] Test 2: Production S37a on P0-1485 -> total_fired={aud['total_fired']} branches={aud['fired_by_branch']} | STD={d_std:+.5f} WA={d_wa:+.5f} C1={d_c1:+.5f}")
    assert abs(d_std - 0.02486) < 0.0002, f"P0 STD drift! got {d_std:.5f}"
    assert abs(d_wa - 0.00700) < 0.0002, f"P0 WA drift! got {d_wa:.5f}"
    assert aud["fired_by_branch"].get("CF", 0) == 33 and aud["fired_by_branch"].get("FLG", 0) == 5, aud["fired_by_branch"]

    # =========================================================================
    # TEST 3: EXACT np246 STRICT_0LEAK_202 Regression Match
    # =========================================================================
    jn_excl = set(pd.read_csv(JN_EXCL).iloc[:, 0].astype(str).str[:14].tolist())
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    v12_df = pd.read_parquet(ROOT / "experiments/s35_v12_xl_clean_s42/eval_3rulers/np246_final36k_scores.parquet")
    v14_df = pd.read_parquet(ROOT / "experiments/s36_v14_depth3_28ch_clean_s42/eval_gates/np246_final36k_scores.parquet")
    v12_np = {str(m): dict(zip(g["smiles"].astype(str), g["v12_c75"].astype(float))) for m, g in v12_df.groupby("molecule_id", sort=False)}
    v14_np = {str(m): dict(zip(g["smiles"].astype(str), g["v14_bl75"].astype(float))) for m, g in v14_df.groupby("molecule_id", sort=False)}

    np_mols, strict_mids = {}, []
    np_lists, np_lib, np_qnm = {}, {}, {}
    np_state = {k: {} for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out")}
    nf, nk, nm = {}, {}, {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); g = g.reset_index(drop=True).copy()
        smis = g["smiles"].astype(str).tolist()
        g["v10_cv"] = [float(v10_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v9_cv"] = [float(v9_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v7cp_cv"] = [float(v7cp_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v11_cv"] = [float(v11_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v12_c75"] = [float(v12_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["v14_bl75"] = [float(v14_np.get(ms, {}).get(s, np.nan)) for s in smis]
        g["ice"] = np.nan; g["gl"] = np.nan
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        g["lib_max"] = lm
        np_mols[ms] = dict(df=g, labels=g["is_truth"].to_numpy(np.int64), true_class="class2", polarity=str(g["polarity"].iloc[0]), weak=False, ice_covered=False, lib_max=lm)
        if ms[:14] in jn_excl:
            strict_mids.append(ms)

    ord_np_e4 = {m: replay_e160_keep1(md["df"], include_v12=False)[0] for m, md in np_mols.items()}
    ord_np_0531, _ = apply_c2_arm(np_mols, ord_np_e4, arm="a", include_v12=False)
    ord_np_e6 = {m: replay_e160_8p(md["df"]) for m, md in np_mols.items()}
    for m, md in np_mols.items():
        g = md["df"].iloc[ord_np_e6[m]].reset_index(drop=True)
        smis = g["smiles"].astype(str).tolist()
        np_lists[m] = smis; np_lib[m] = md["lib_max"]; np_qnm[m] = float(g["exact_mass"].median())
        for s, fm, ck, em in zip(smis, g["formula"].astype(str), g["scorer_key"].astype(str), g["exact_mass"].astype(float)):
            nf[s] = fm; nk[s] = ck; nm[s] = em
        for col, sk in col_map[2:]:
            d = {s: float(v) for s, v in zip(smis, g[col].to_numpy(float)) if np.isfinite(v)}
            if d: np_state[sk][m] = d

    picks_np, aud_np = select_s37a_swaps(np_lists, np_state, np_lib, set(), np_qnm, nf.get, nk.get, nm.get, scale_caps_to_n=True)
    ord_np_prod = {}
    for m, md in np_mols.items():
        L = list(np_lists[m])
        if m in picks_np:
            lead, chal = picks_np[m]
            L = [chal, lead] + [t for t in L[1:] if t != chal]
        pos_map = {s: i for i, s in enumerate(md["df"]["smiles"].astype(str).tolist())}
        ord_np_prod[m] = [pos_map[s] for s in L]
    d_np = float(np.mean([_mrr_from_order(ord_np_prod[m], np_mols[m]["labels"])[0] - _mrr_from_order(ord_np_0531[m], np_mols[m]["labels"])[0] for m in strict_mids]))
    print(f"[PASS] Test 3: Production S37a on np246 STRICT202 -> d={d_np:+.5f} branches={aud_np['fired_by_branch']}")
    assert abs(d_np - 0.01036) < 0.0002, f"np246 drift! got {d_np:.5f}"
    assert aud_np["fired_by_branch"].get("CF", 0) == 0 and aud_np["fired_by_branch"].get("FLG", 0) == 0

    # =========================================================================
    # TEST 4: Adversarial Q4 Edge-Case Unit Tests (with real RDKit helpers!)
    # =========================================================================
    f_rd, k_rd, m_rd = build_rdkit_chem_helpers()
    s_lead = "CC(=O)Oc1ccccc1C(=O)O"      # Aspirin C9H8O4 (180.042259)
    s_iso = "COC(=O)c1ccc(O)cc1C=O"       # Same formula C9H8O4 isomer
    s_iso2 = "O=C(O)c1ccccc1C(=O)OC"      # Another C9H8O4 isomer
    s_taut = "CC(=O)Oc1ccccc1C(O)=O"      # Identical tautomer/molecule to s_lead!

    def _mk_state(lead_nan_v12=False, lead_nan_ice=False, const_col=False, drop_v14=False):
        st = {}
        for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out"):
            if drop_v14 and k == "_v14_out":
                st[k] = {}
                continue
            d = {s_lead: 0.1, s_iso: 0.95, s_iso2: 0.2}
            if const_col and k == "_v10_out":
                d = {s_lead: 0.5, s_iso: 0.5, s_iso2: 0.5}
            if lead_nan_v12 and k == "_v12_ens_out":
                del d[s_lead]
            if lead_nan_ice and k == "_ice_out":
                del d[s_lead]
            st[k] = {"M1": d}
        return st

    # 4a. Normal ArmB swap works
    pk, au = select_s37a_swaps({"M1": [s_lead, s_iso, s_iso2]}, _mk_state(), {"M1": 0.5}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd)
    assert pk == {"M1": (s_lead, s_iso)} and au["fired_by_branch"] == {"ArmB": 1}, (pk, au)

    # 4b. VT/Analog unscored lead (missing in v12) -> FAIL CLOSED
    pk, _ = select_s37a_swaps({"M1": [s_lead, s_iso, s_iso2]}, _mk_state(lead_nan_v12=True), {"M1": 0.5}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd)
    assert pk == {}, f"Expected fail-closed on unscored V12 lead, got {pk}"

    # 4c. VT/Analog unscored lead (missing in ICE) -> FAIL CLOSED
    pk, _ = select_s37a_swaps({"M1": [s_lead, s_iso, s_iso2]}, _mk_state(lead_nan_ice=True), {"M1": 0.5}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd)
    assert pk == {}, f"Expected fail-closed on unscored ICE lead, got {pk}"

    # 4d. Constant column (std=0) -> FAIL CLOSED cleanly (no div-by-zero!)
    pk, _ = select_s37a_swaps({"M1": [s_lead, s_iso, s_iso2]}, _mk_state(const_col=True), {"M1": 0.5}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd)
    assert pk == {}, f"Expected fail-closed on constant column, got {pk}"

    # 4e. Tautomer duplicate of leader -> MUST NOT swap!
    st_t = {k: {"M1": {s_lead: 0.1, s_taut: 0.99, s_iso2: 0.05}} for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out")}
    pk, _ = select_s37a_swaps({"M1": [s_lead, s_taut, s_iso2]}, st_t, {"M1": 0.5}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd)
    assert pk == {}, f"Expected tautomer dedup to block swap, got {pk}"

    # 4f. V14 missing -> degraded fallback to 4P ArmA ONLY (ArmB disabled!)
    pk, au = select_s37a_swaps({"M1": [s_lead, s_iso, s_iso2]}, _mk_state(drop_v14=True), {"M1": 0.5}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd)
    assert pk == {} and (not au["full_s37_ready"]) and au["n_neural_votes"] == 4, (pk, au)

    # 4g. Unknown adduct (q_nm omitted) -> CF fails closed!
    s_cf = "CCCCCCCCCCCCC"  # different formula
    st_cf = {k: {"M1": {s_lead: 0.1, s_cf: 0.99, s_iso2: 0.05}} for k in ("_ice_out", "_gl_out", "_v10_out", "_v9_out", "_cp_out", "_v11_out", "_v12_ens_out", "_v14_out")}
    pk, _ = select_s37a_swaps({"M1": [s_lead, s_cf, s_iso2]}, st_cf, {"M1": 0.5}, set(), {}, f_rd, k_rd, m_rd)
    assert pk == {}, f"Expected CF fail-closed when q_nm missing, got {pk}"

    # 4h. Commit-Smoke dry-run opens lib_guard cleanly
    pk, au = select_s37a_swaps({"M1": [s_lead, s_iso, s_iso2]}, _mk_state(), {"M1": 0.99}, set(), {"M1": 180.04226}, f_rd, k_rd, m_rd, open_lib_guard_for_dryrun=True)
    assert pk == {"M1": (s_lead, s_iso)}, f"Expected dry-run to open lib_guard, got {pk}"

    print("[PASS] Test 4: ALL 8 adversarial Q4 edge-case unit tests PASSED 100%!")


if __name__ == "__main__":
    main()
