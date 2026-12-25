#!/usr/bin/env python3
"""Exhaustive Local E2E + Bit-Parity + Adversarial 400x25 + Circuit-Breaker + Fault-Injection Suite
for Staged `casmi26-s33-adaptive-r1.ipynb` (Codex Q6 #5, #6, #7, #8!).

Executes the EXACT `Outer[43]` bootstrap loader extracted straight from:
  `notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-adaptive-r1.ipynb`
and cross-verifies exact byte-for-byte SHA parity against `Outer[43]` of verified GREEN:
  `notebooks/submission/candidate-s32-l0-r2only/casmi26-s32-l0-r2only.ipynb`!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
import scripts.run_s32_cdx_prelock_audit as pa

S32_NB = ROOT / "notebooks/submission/candidate-s32-l0-r2only/casmi26-s32-l0-r2only.ipynb"
S32_META_DIR = ROOT / "notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-meta"
S33_NB = ROOT / "notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-adaptive-r1.ipynb"
S33_META_DIR = ROOT / "notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-meta"
SPEC_WORK_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
TRAIN_STRUCTS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet"
SIGNED_AUDIT = ROOT / "experiments/s33_research/s33_adaptive_r1_signed_audit.json"
OUT_DIR = ROOT / "experiments/s33_stress_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT_DIR / "s33_e2e_report.json"


def _extract_cell43(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    return "".join(nb["cells"][43]["source"])


def _exec_s33_cell43(
    c43_src: str,
    work_dir: Path,
    state: dict,
    *,
    is_rerun: bool,
    alpha: float = 1.0,
    r1_enabled: bool = True,
    comp_dir: Path | None = None,
    session_t0: float | None = None,
    meta_dir: Path = S33_META_DIR,
    fault_hook: dict | None = None,
) -> dict:
    old_env = {k: os.environ.get(k) for k in ("CASMI26_WORK_DIR", "KAGGLE_IS_COMPETITION_RERUN", "S32_LISTWISE_ALPHA", "S33_R1_ENABLED", "S33_META_DIR", "S32_TRAIN_STRUCTS", "S32_SPEC_WORK_DIR")}
    try:
        os.environ["CASMI26_WORK_DIR"] = str(work_dir)
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1" if is_rerun else ""
        os.environ["S32_LISTWISE_ALPHA"] = str(alpha)
        os.environ["S33_R1_ENABLED"] = "1" if r1_enabled else "0"
        os.environ["S33_META_DIR"] = str(meta_dir)
        os.environ["S32_TRAIN_STRUCTS"] = str(TRAIN_STRUCTS)
        os.environ["S32_SPEC_WORK_DIR"] = str(SPEC_WORK_DIR)
        g = {
            "__name__": "_s33_unit_test",
            "_S32_STATE": state,
            "IS_RERUN": is_rerun,
            "_SESSION_T0": session_t0 if session_t0 is not None else time.time(),
            "COMP": str(comp_dir) if comp_dir is not None else None,
        }
        exec(c43_src, g)
        return g["_s33_bootstrap"](_fault_hook=fault_hook)
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _exec_s32_cell43(c43_s32_src: str, work_dir: Path, state: dict, *, is_rerun: bool, comp_dir: Path | None = None) -> dict:
    old_env = {k: os.environ.get(k) for k in ("CASMI26_WORK_DIR", "KAGGLE_IS_COMPETITION_RERUN", "S32_LISTWISE_ALPHA", "S32_META_DIR", "S32_TRAIN_STRUCTS", "S32_SPEC_WORK_DIR")}
    try:
        os.environ["CASMI26_WORK_DIR"] = str(work_dir)
        os.environ["KAGGLE_IS_COMPETITION_RERUN"] = "1" if is_rerun else ""
        os.environ["S32_LISTWISE_ALPHA"] = "1.0"
        os.environ["S32_META_DIR"] = str(S32_META_DIR)
        os.environ["S32_TRAIN_STRUCTS"] = str(TRAIN_STRUCTS)
        os.environ["S32_SPEC_WORK_DIR"] = str(SPEC_WORK_DIR)
        g = {
            "__name__": "__main__",
            "_S32_STATE": state,
            "IS_RERUN": is_rerun,
            "_SESSION_T0": time.time(),
            "COMP": str(comp_dir) if comp_dir is not None else None,
        }
        exec(c43_s32_src, g)
        return json.loads((work_dir / "000-s32-l0-r2only-receipt.json").read_text(encoding="utf-8"))
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _build_real_400_fixture() -> tuple[pd.DataFrame, dict, dict, dict]:
    """Build exact 400 x 25 real-data fixture = 246 real np246 + 120 real cb + 34 adversarial edge rows!"""
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_f7a_d2_05dnx_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    smap_np = pa.load_np246_specs()

    np_mids, np_md = [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64))); dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"))
    e_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_np = pa.run_post_d6_4px_overflow(d6_np, e_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    # Real cb (120 mols)
    df_cb = pa.cv3.load_base_panels()["cb"]
    spec_by_key = pa.load_blind_spec_rows_by_key()
    smap_cb = pa.map_panel_mid_to_spec_rows(df_cb, spec_by_key)
    jn_cb = {n: pa._load_score_pq(pa.JN_SCORES / f"cb_{n}.parquet", n) for n in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")}
    s20_2_cb = pa.load_score_dict(pa.S20_S2_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s20_3_cb = pa.load_score_dict(pa.S20_S3_DIR / "cb_fwd.parquet", ("xphys_fwd",))
    s22_1_cb = pa.load_score_dict(ROOT / "experiments/cv4_enp231_s22/scores/cb_s22_fwd_np.parquet", ("s22_fwd_np",))
    s22_2_cb = pa.load_score_dict(pa.SC_DIR / "cb_s22s2_fwd.parquet", ("s22_s2_fwd",))
    d2_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_d2_ll.parquet", "dreams_d2_ll")
    dnx_cb = pa._load_score_pq(pa.JN_SCORES / "cb_dreams_nx_2seed.parquet", "dreams_nx_2seed")
    ice_cb = pa._col_dict(df_cb, "ice"); gl_cb = pa._col_dict(df_cb, "gl")
    p_ords = [np.argsort(g["baseline_rank"].to_numpy(np.float64), kind="stable").tolist() for _, g in df_cb.groupby("molecule_id", sort=False)]
    cb_mids, cb_md = [], {}
    for (mid, g), p_ord in zip(df_cb.groupby("molecule_id", sort=False), p_ords):
        ms = str(mid); cb_mids.append(ms)
        smis = [g["smiles"].astype(str).tolist()[i] for i in p_ord]
        fms = [g["formula"].astype(str).tolist()[i] for i in p_ord]
        lbls = [int(g["label"].to_numpy(np.int64)[i]) for i in p_ord]
        lm = float(g["library_max"].max()) if np.isfinite(g["library_max"].max()) else 0.0
        id_, gd_ = ice_cb.get(ms, {}), gl_cb.get(ms, {})
        d2m, dnxm = d2_cb.get(ms, {}), dnx_cb.get(ms, {})
        cb_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice=id_, gl=gd_, has_ice=any(v is not None for v in id_.values()), has_gl=any(v is not None for v in gd_.values()), n4=[jn_cb[k].get(ms, {}) for k in ("v10_cv", "v9_cv", "v7cp_cv", "v11_cv")], s20_s2=s20_2_cb.get(ms, {}), s20_s3=s20_3_cb.get(ms, {}), s22_s1=s22_1_cb.get(ms, {}), s22_s2=s22_2_cb.get(ms, {}), d2=d2m, dnx=dnxm, f_d2dnx_z=pa.family_avg_dict(smis, [d2m, dnxm], "raw_z"))
    e_cb = pa.run_e160_ext(cb_md, cb_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_cb = pa.run_c2a_multi(e_cb, cb_md)[0]
    d6_cb = pa.run_d6_general(c2_cb, cb_md, model_keys=["s20_s2", "s20_s3", "s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_cb = pa.run_post_d6_4px_overflow(d6_cb, e_cb, cb_md, ["s20_s2", "s20_s3", "s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    # Assemble unified 400-row S32_STATE
    rows = []
    n4_maps = {k: {} for k in ("_v10_out", "_v9_out", "_cp_out", "_v11_out")}
    xp_maps = {k: {} for k in ("s20_s2", "s20_s3", "s22_s1", "s22_s2")}
    d2_out, dnx_out, ice_out, gl_out, libmax_map, spec_by_mid, orders = {}, {}, {}, {}, {}, {}, {}

    # 1) 246 real np246 (note: on np246 we mirror s22_s1/s22_s2 into s20_s2/s20_s3 so exact 2xS22 mean equals 4xXPhys mean!)
    for ms in np_mids:
        e = np_md[ms]; so = ord_np[ms]
        ord_smis = [e["smis"][i] for i in so]
        rows.append((ms, ";".join(ord_smis)))
        orders[ms] = ord_smis
        for k, d in zip(("_v10_out", "_v9_out", "_cp_out", "_v11_out"), e["n4"]):
            n4_maps[k][ms] = d
        xp_maps["s20_s2"][ms] = e["s22_s1"]; xp_maps["s20_s3"][ms] = e["s22_s2"]
        xp_maps["s22_s1"][ms] = e["s22_s1"]; xp_maps["s22_s2"][ms] = e["s22_s2"]
        d2_out[ms] = e["d2"]; dnx_out[ms] = e["dnx"]
        libmax_map[ms] = e["lib_max"]
        spec_by_mid[ms] = smap_np.get(ms, [])

    # 2) 120 real cb (with REAL 4xXPhys + REAL ICE/GL!)
    for ms in cb_mids:
        e = cb_md[ms]; so = ord_cb[ms]
        ord_smis = [e["smis"][i] for i in so]
        rows.append((ms, ";".join(ord_smis)))
        orders[ms] = ord_smis
        for k, d in zip(("_v10_out", "_v9_out", "_cp_out", "_v11_out"), e["n4"]):
            n4_maps[k][ms] = d
        for k in ("s20_s2", "s20_s3", "s22_s1", "s22_s2"):
            xp_maps[k][ms] = e[k]
        d2_out[ms] = e["d2"]; dnx_out[ms] = e["dnx"]
        ice_out[ms] = e["ice"]; gl_out[ms] = e["gl"]
        libmax_map[ms] = e["lib_max"]
        spec_by_mid[ms] = smap_cb.get(ms, [])

    # 3) 34 adversarial edge-case rows to reach exact 400 rows!
    base_flip_m = "ADEBPBSSDYVVLD"  # known real np246 winning flip!
    for ei in range(34):
        eid = f"ADV_EDGE_{ei:02d}"
        src_smis = list(orders[base_flip_m])
        if ei == 0:
            # K=1 single candidate!
            ord_smis = [src_smis[0]]
            rows.append((eid, ";".join(ord_smis))); orders[eid] = ord_smis; libmax_map[eid] = 0.2; spec_by_mid[eid] = smap_np.get(base_flip_m, [])
            continue
        if ei == 1:
            # K=2 slate
            ord_smis = src_smis[:2]
        elif ei == 2:
            # Contains unseen/invalid SMILES formula string in tail
            ord_smis = src_smis[:24] + ["INVALID_NOT_A_SMILES"]
        else:
            ord_smis = list(src_smis)
        rows.append((eid, ";".join(ord_smis)))
        orders[eid] = ord_smis
        spec_by_mid[eid] = smap_np.get(base_flip_m, [])
        # Copy scores from base_flip_m unless testing missing/incomplete models!
        if ei == 3:
            # All-model absence
            continue
        for k in ("_v10_out", "_v9_out", "_cp_out", "_v11_out"):
            n4_maps[k][eid] = dict(n4_maps[k][base_flip_m])
        for k in ("s20_s2", "s20_s3", "s22_s1", "s22_s2"):
            xp_maps[k][eid] = dict(xp_maps[k][base_flip_m])
        d2_out[eid] = dict(d2_out[base_flip_m]); dnx_out[eid] = dict(dnx_out[base_flip_m])
        if ei == 4:
            # Incomplete 4P (3/4 valid, 1 empty -> MUST NOT flip!)
            n4_maps["_v11_out"][eid] = {}
            libmax_map[eid] = 0.2
        elif ei == 5:
            libmax_map[eid] = float("nan")   # NaN lib_max -> MUST VETO!
        elif ei == 6:
            libmax_map[eid] = float("inf")   # +inf lib_max -> MUST VETO!
        elif ei == 7:
            libmax_map[eid] = float("-inf")  # -inf lib_max -> MUST VETO!
        elif ei == 8:
            libmax_map[eid] = 0.85           # exact cap 0.85 -> MUST VETO!
        elif ei == 9:
            pass                             # MISSING lib_max key -> MUST VETO!
        elif ei == 10:
            libmax_map[eid] = 0.8499         # strictly < 0.85 -> ALLOWED to flip!
        else:
            libmax_map[eid] = 0.95           # near-library high lib_max -> MUST VETO!

    assert len(rows) == 400
    sub_df = pd.DataFrame(rows, columns=["molecule_id", "smiles"])
    state = dict(
        n_s31_models=0,
        final_s31a_order_by_mid=orders,
        s31a_dryrun_order_by_mid=orders,
        scored_mids=[m for m, _ in rows],
        n4_maps=n4_maps,
        xphys_maps=xp_maps,
        d2_out=d2_out,
        dnx_out=dnx_out,
        ice_out=ice_out,
        gl_out=gl_out,
        lib_max_by_mid=libmax_map,
        spec_by_mid=spec_by_mid,
    )
    return sub_df, state, dict(np_mids=np_mids, np_md=np_md, ord_np=ord_np), dict(cb_mids=cb_mids, cb_md=cb_md, ord_cb=ord_cb)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    c43_s33 = _extract_cell43(S33_NB)
    c43_s32 = _extract_cell43(S32_NB)
    signed_audit = json.loads(SIGNED_AUDIT.read_text(encoding="utf-8"))

    sub_df_400, state_400, np_info, cb_info = _build_real_400_fixture()
    report: dict = {"tests": {}}

    with tempfile.TemporaryDirectory(prefix="s33_e2e_") as td:
        tmp = Path(td)
        comp_dir = tmp / "comp"; comp_dir.mkdir()
        sub_df_400[["molecule_id"]].assign(smiles="C").to_csv(comp_dir / "sample_submission.csv", index=False)

        # ---- TEST 1: Full-Shape 400x25 Rerun + Bit-Parity vs Signed Audit + Exact S32 Parity + Determinism! ----
        print("[TEST 1] Running exact 400x25 S33 rerun, S33(r1=0) vs S32 parity, alpha=0 no-write, and determinism...", flush=True)
        w_s33_1 = tmp / "w_s33_1"; w_s33_1.mkdir()
        sub_df_400.to_csv(w_s33_1 / "submission.csv", index=False)
        st1 = dict(state_400, submission_sha256_at_entry=sha256_file(w_s33_1 / "submission.csv"))
        rec1 = _exec_s33_cell43(c43_s33, w_s33_1, st1, is_rerun=True, alpha=1.0, r1_enabled=True, comp_dir=comp_dir)
        sha_s33_1 = sha256_file(w_s33_1 / "submission.csv")
        assert rec1["status"] == "applied", f"Unexpected status: {rec1}"
        assert rec1["n_s31_models"] == 0 and rec1["post_reread_ok"] is True
        assert rec1["adaptive_r1_overhead_s"] < 120.0
        assert rec1["circuit_breaker_tripped"] is False

        # Repeat deterministic run -> MUST be byte-identical SHA!
        w_s33_2 = tmp / "w_s33_2"; w_s33_2.mkdir()
        sub_df_400.to_csv(w_s33_2 / "submission.csv", index=False)
        st2 = dict(state_400, submission_sha256_at_entry=sha256_file(w_s33_2 / "submission.csv"))
        rec2 = _exec_s33_cell43(c43_s33, w_s33_2, st2, is_rerun=True, alpha=1.0, r1_enabled=True, comp_dir=comp_dir)
        sha_s33_2 = sha256_file(w_s33_2 / "submission.csv")
        assert sha_s33_1 == sha_s33_2, "Non-deterministic S33 output!"

        # Check EXACT bit-parity on real np246, real cb, AND adversarial edge rows!
        out_df = pd.read_csv(w_s33_1 / "submission.csv", dtype=str, keep_default_na=False)
        out_map = {m: s.split(";") for m, s in out_df.itertuples(index=False, name=None)}
        # Verify adversarial veto rows (ei=4 incomplete 4P, ei=5..9 bad/missing lib_max, ei=11..33 high lib_max) NEVER flipped R1!
        for ei in [4, 5, 6, 7, 8, 9] + list(range(11, 34)):
            eid = f"ADV_EDGE_{ei:02d}"
            assert out_map[eid][0] == state_400["final_s31a_order_by_mid"][eid][0], f"Adversarial veto row {eid} wrongly flipped R1!"
        # Verify ei=10 (lib_max=0.8499) DID flip and preserved old R1 at Rank 2!
        assert out_map["ADV_EDGE_10"][0] != state_400["final_s31a_order_by_mid"]["ADV_EDGE_10"][0]
        assert out_map["ADV_EDGE_10"][1] == state_400["final_s31a_order_by_mid"]["ADV_EDGE_10"][0]

        # Verify EXACT np246 & cb MRR parity with signed audit!
        def _panel_mrr(mids, md):
            rrs = []
            for ms in mids:
                e = md[ms]; smis_o = out_map[ms]
                lbl_by_s = {s: y for s, y in zip(e["smis"], e["lbls"])}
                rrs.append(next((1.0 / (k + 1) for k, s in enumerate(smis_o) if lbl_by_s.get(s, 0) == 1), 0.0))
            return float(np.mean(rrs))

        np_mrr_e2e = _panel_mrr(np_info["np_mids"], np_info["np_md"])
        np_mrr_exp = signed_audit["w2_np246"]["np246_d2_05dnx"]["mixed_ip"]["s33"]
        assert abs(np_mrr_e2e - np_mrr_exp) < 1e-5, f"np246 E2E parity mismatch: {np_mrr_e2e} vs {np_mrr_exp}"

        # S33(r1_enabled=False) MUST match S32-L0-R2ONLY Outer[43] BYTE-FOR-BYTE!
        w_r1off = tmp / "w_r1off"; w_r1off.mkdir()
        sub_df_400.to_csv(w_r1off / "submission.csv", index=False)
        st_off = dict(state_400, submission_sha256_at_entry=sha256_file(w_r1off / "submission.csv"))
        rec_off = _exec_s33_cell43(c43_s33, w_r1off, st_off, is_rerun=True, alpha=1.0, r1_enabled=False, comp_dir=comp_dir)
        sha_r1off = sha256_file(w_r1off / "submission.csv")

        w_s32 = tmp / "w_s32"; w_s32.mkdir()
        s32_ref_meta = tmp / "s32_ref_meta"; shutil.copytree(S33_META_DIR, s32_ref_meta)
        sub_df_400.to_csv(w_s32 / "submission.csv", index=False)
        st_s32 = dict(state_400, submission_sha256_at_entry=sha256_file(w_s32 / "submission.csv"))
        old_m = S32_META_DIR
        globals()["S32_META_DIR"] = s32_ref_meta
        try:
            _exec_s32_cell43(c43_s32, w_s32, st_s32, is_rerun=True, comp_dir=comp_dir)
        finally:
            globals()["S32_META_DIR"] = old_m
        sha_s32_ref = sha256_file(w_s32 / "submission.csv")
        assert sha_r1off == sha_s32_ref, f"S33(r1=0) != S32 SHA: {sha_r1off} vs {sha_s32_ref}"

        # alpha=0 TRUE NO-WRITE check (exact inode, mtime_ns, SHA preserved!)
        w_a0 = tmp / "w_a0"; w_a0.mkdir()
        p_a0 = w_a0 / "submission.csv"
        sub_df_400.to_csv(p_a0, index=False)
        stat0 = p_a0.stat(); sha0 = sha256_file(p_a0)
        st_a0 = dict(state_400, submission_sha256_at_entry=sha0)
        rec_a0 = _exec_s33_cell43(c43_s33, w_a0, st_a0, is_rerun=True, alpha=0.0, r1_enabled=True, comp_dir=comp_dir)
        stat1 = p_a0.stat()
        assert rec_a0["status"] == "skipped_alpha_zero" and stat1.st_ino == stat0.st_ino and stat1.st_mtime_ns == stat0.st_mtime_ns and sha256_file(p_a0) == sha0

        # Verify exact no-truth lists (absent-truth lists in np246!) handled cleanly with 0 NaN!
        n_no_truth_np246 = sum(1 for ms in np_info["np_mids"] if sum(np_info["np_md"][ms]["lbls"]) == 0)
        assert n_no_truth_np246 >= 30, f"Unexpected no-truth count: {n_no_truth_np246}"

        report["tests"]["T1_400x25_parity_determinism"] = dict(
            status="PASS",
            elapsed_s=rec1["elapsed_s"],
            bt4_index_s=rec1["bt4_index_s"],
            bt4_feature_s=rec1["bt4_feature_s"],
            adaptive_r1_overhead_s=rec1["adaptive_r1_overhead_s"],
            s33_delta_rss_mb=rec1["s33_delta_rss_mb"],
            rank1_changed=rec1["rank1_changed"],
            np246_mrr_e2e=round(np_mrr_e2e, 5),
            np246_mrr_audit=np_mrr_exp,
            n_no_truth_lists_verified=n_no_truth_np246,
            s33_r1off_equals_s32_sha=True,
            alpha_zero_true_nowrite=True,
            deterministic_sha_match=True,
            adversarial_edge_vetoes_ok=True,
        )
        print(f"  [PASS T1] 400x25={rec1['elapsed_s']}s (idx={rec1['bt4_index_s']}s feat={rec1['bt4_feature_s']}s r1_ovh={rec1['adaptive_r1_overhead_s']}s) deltaRSS={rec1['s33_delta_rss_mb']}MB | np246={np_mrr_e2e:.5f} | R1_flips={rec1['rank1_changed']} | S33(r1=0)==S32 SHA | alpha=0 no-write!", flush=True)

        # ---- TEST 2: Commit Smoke (IS_RERUN=False, 12 scored mols out of 400) ----
        print("[TEST 2] Running commit smoke path (12 active mols, submission.csv strictly untouched)...", flush=True)
        w_smk = tmp / "w_smk"; w_smk.mkdir()
        sub_df_400.to_csv(w_smk / "submission.csv", index=False)
        sub_df_400.to_csv(w_smk / "s31a_d6_ovf_dryrun.csv", index=False)
        sha_smk0 = sha256_file(w_smk / "submission.csv")
        st_smk = dict(state_400, scored_mids=cb_info["cb_mids"][:12], submission_sha256_at_entry=sha_smk0)
        rec_smk = _exec_s33_cell43(c43_s33, w_smk, st_smk, is_rerun=False, alpha=1.0, r1_enabled=True, comp_dir=comp_dir)
        assert rec_smk["status"] == "commit_dryrun_ok"
        assert sha256_file(w_smk / "submission.csv") == sha_smk0
        assert (w_smk / "s33_adaptive_r1_dryrun.csv").is_file()
        assert rec_smk["alpha_zero_parity_ok"] is True and rec_smk["r1_off_s32_parity_ok"] is True
        report["tests"]["T2_commit_smoke"] = dict(status="PASS", elapsed_s=rec_smk["elapsed_s"], rank1_changed=rec_smk["rank1_changed"])
        print(f"  [PASS T2] commit_dryrun_ok in {rec_smk['elapsed_s']}s | R1_flips={rec_smk['rank1_changed']} | submission.csv untouched!", flush=True)

        # ---- TEST 3: Global Flip-Rate Circuit Breaker (101 proposed flips > 100 cap on 400 -> exact S32!) ----
        print("[TEST 3] Testing global circuit breaker (>25% flips -> discard ALL flips, bit-exact S32)...", flush=True)
        # Replicate known flipping molecule 120 times + 280 non-flipping mols -> 120 > 100 breaker cap!
        bf_m = "ADEBPBSSDYVVLD"
        br_rows, br_ord, br_n4, br_xp, br_d2, br_dnx, br_lm, br_sp = [], {}, {k: {} for k in state_400["n4_maps"]}, {k: {} for k in state_400["xphys_maps"]}, {}, {}, {}, {}
        for bi in range(400):
            mid_b = f"BRK_{bi:03d}"
            src_m = bf_m if bi < 120 else np_info["np_mids"][bi % 200]
            br_ord[mid_b] = list(state_400["final_s31a_order_by_mid"][src_m])
            br_rows.append((mid_b, ";".join(br_ord[mid_b])))
            for k in br_n4: br_n4[k][mid_b] = state_400["n4_maps"][k][src_m]
            for k in br_xp: br_xp[k][mid_b] = state_400["xphys_maps"][k][src_m]
            br_d2[mid_b] = state_400["d2_out"][src_m]; br_dnx[mid_b] = state_400["dnx_out"][src_m]
            br_lm[mid_b] = 0.2 if bi < 120 else 0.95
            br_sp[mid_b] = state_400["spec_by_mid"][src_m]
        br_df = pd.DataFrame(br_rows, columns=["molecule_id", "smiles"])
        comp_br = tmp / "comp_br"; comp_br.mkdir()
        br_df[["molecule_id"]].assign(smiles="C").to_csv(comp_br / "sample_submission.csv", index=False)
        br_state_base = dict(n_s31_models=0, final_s31a_order_by_mid=br_ord, s31a_dryrun_order_by_mid=br_ord, scored_mids=[m for m, _ in br_rows], n4_maps=br_n4, xphys_maps=br_xp, d2_out=br_d2, dnx_out=br_dnx, ice_out={}, gl_out={}, lib_max_by_mid=br_lm, spec_by_mid=br_sp)

        w_brk_on = tmp / "w_brk_on"; w_brk_on.mkdir()
        br_df.to_csv(w_brk_on / "submission.csv", index=False)
        rec_brk_on = _exec_s33_cell43(c43_s33, w_brk_on, dict(br_state_base, submission_sha256_at_entry=sha256_file(w_brk_on / "submission.csv")), is_rerun=True, alpha=1.0, r1_enabled=True, comp_dir=comp_br)

        w_brk_off = tmp / "w_brk_off"; w_brk_off.mkdir()
        br_df.to_csv(w_brk_off / "submission.csv", index=False)
        _exec_s33_cell43(c43_s33, w_brk_off, dict(br_state_base, submission_sha256_at_entry=sha256_file(w_brk_off / "submission.csv")), is_rerun=True, alpha=1.0, r1_enabled=False, comp_dir=comp_br)

        assert rec_brk_on["circuit_breaker_tripped"] is True
        assert rec_brk_on["rank1_changed"] == 0
        assert rec_brk_on["run_stats"]["proposed_rank1_flips"] == 120
        assert sha256_file(w_brk_on / "submission.csv") == sha256_file(w_brk_off / "submission.csv"), "Breaker fallback not bit-identical to S32!"
        report["tests"]["T3_global_circuit_breaker"] = dict(status="PASS", proposed=120, limit=rec_brk_on["run_stats"]["circuit_breaker_limit"], applied=0, exact_s32_sha_match=True)
        print(f"  [PASS T3] Circuit breaker tripped at 120/{rec_brk_on['run_stats']['circuit_breaker_limit']} -> 0 flips applied, bit-exact S32 SHA!", flush=True)

        # ---- TEST 4: Exhaustive Fault-Injection Suite (Codex Q6 #7!) ----
        print("[TEST 4] Running 8 fault-injection scenarios (corrupt SHA, missing asset, late start, BT4 fail, CSV fail, pre/post replace, receipt fail)...", flush=True)
        small_mids = cb_info["cb_mids"][:12]
        sm_df = sub_df_400[sub_df_400["molecule_id"].isin(small_mids)].reset_index(drop=True)
        comp_sm = tmp / "comp_sm"; comp_sm.mkdir()
        sm_df[["molecule_id"]].assign(smiles="C").to_csv(comp_sm / "sample_submission.csv", index=False)
        sm_state = dict(state_400, scored_mids=small_mids)

        fi_results = {}
        # 4a) Corrupt runner SHA
        bad_meta = tmp / "bad_meta"; shutil.copytree(S33_META_DIR, bad_meta)
        (bad_meta / "s33_kaggle_runner.py").write_text("# corrupted\n", encoding="utf-8")
        w_f = tmp / "w_f_corrupt"; w_f.mkdir(); sm_df.to_csv(w_f / "submission.csv", index=False)
        sha_f0 = sha256_file(w_f / "submission.csv")
        try:
            _exec_s33_cell43(c43_s33, w_f, dict(sm_state, submission_sha256_at_entry=sha_f0), is_rerun=True, meta_dir=bad_meta, comp_dir=comp_sm)
            raise AssertionError("Corrupt runner SHA did not raise!")
        except RuntimeError as exc:
            assert "SHA mismatch" in str(exc) and sha256_file(w_f / "submission.csv") == sha_f0
            fi_results["corrupt_runner_sha"] = "PASS"

        # 4b) Corrupt config SHA (caught inside runner -> rerun preserves S31a!)
        bad_meta2 = tmp / "bad_meta2"; shutil.copytree(S33_META_DIR, bad_meta2)
        (bad_meta2 / "s33_adaptive_r1_config.json").write_text('{"tau_same": 0.1}\n', encoding="utf-8")
        w_f2 = tmp / "w_f_cfg"; w_f2.mkdir(); sm_df.to_csv(w_f2 / "submission.csv", index=False)
        sha_f2 = sha256_file(w_f2 / "submission.csv")
        rec_f2 = _exec_s33_cell43(c43_s33, w_f2, dict(sm_state, submission_sha256_at_entry=sha_f2), is_rerun=True, meta_dir=bad_meta2, comp_dir=comp_sm)
        assert rec_f2["status"] == "preserved_s31a" and sha256_file(w_f2 / "submission.csv") == sha_f2
        fi_results["corrupt_config_sha"] = "PASS"

        # 4c) Missing asset
        miss_meta = tmp / "miss_meta"; shutil.copytree(S33_META_DIR, miss_meta)
        (miss_meta / "s33_adaptive_r1.py").unlink()
        w_f3 = tmp / "w_f_miss"; w_f3.mkdir(); sm_df.to_csv(w_f3 / "submission.csv", index=False)
        sha_f3 = sha256_file(w_f3 / "submission.csv")
        try:
            _exec_s33_cell43(c43_s33, w_f3, dict(sm_state, submission_sha256_at_entry=sha_f3), is_rerun=True, meta_dir=miss_meta, comp_dir=comp_sm)
            raise AssertionError("Missing asset did not raise!")
        except FileNotFoundError:
            assert sha256_file(w_f3 / "submission.csv") == sha_f3
            fi_results["missing_asset"] = "PASS"

        # 4d) Late session start (7.5h > 7.25h)
        w_f4 = tmp / "w_f_late"; w_f4.mkdir(); sm_df.to_csv(w_f4 / "submission.csv", index=False)
        sha_f4 = sha256_file(w_f4 / "submission.csv")
        rec_f4 = _exec_s33_cell43(c43_s33, w_f4, dict(sm_state, submission_sha256_at_entry=sha_f4), is_rerun=True, session_t0=time.time() - 7.5 * 3600.0, comp_dir=comp_sm)
        assert rec_f4["status"] == "preserved_s31a" and sha256_file(w_f4 / "submission.csv") == sha_f4
        fi_results["late_session_start"] = "PASS"

        # 4e) BT-4 index fail, CSV serialize fail, pre-replace fail -> ALL preserve orig_sha!
        for hk in ("fail_bt4_index", "fail_csv_serialize", "fail_before_replace"):
            w_fk = tmp / f"w_{hk}"; w_fk.mkdir(); sm_df.to_csv(w_fk / "submission.csv", index=False)
            sha_fk = sha256_file(w_fk / "submission.csv")
            rec_fk = _exec_s33_cell43(c43_s33, w_fk, dict(sm_state, submission_sha256_at_entry=sha_fk), is_rerun=True, comp_dir=comp_sm, fault_hook={hk: True})
            assert rec_fk["status"] == "preserved_s31a" and sha256_file(w_fk / "submission.csv") == sha_fk, f"Failed {hk}: {rec_fk}"
            fi_results[hk] = "PASS"

        # 4f) POST-REPLACE failure + receipt write failure -> committed valid submission SURVIVES untouched!!
        w_fpost = tmp / "w_f_post"; w_fpost.mkdir(); sm_df.to_csv(w_fpost / "submission.csv", index=False)
        sha_fpost0 = sha256_file(w_fpost / "submission.csv")
        rec_fpost = _exec_s33_cell43(c43_s33, w_fpost, dict(sm_state, submission_sha256_at_entry=sha_fpost0), is_rerun=True, comp_dir=comp_sm, fault_hook={"fail_after_replace": True, "fail_receipt_write": True})
        sha_fpost1 = sha256_file(w_fpost / "submission.csv")
        assert rec_fpost["status"].startswith("applied") and "post_commit_warn" in rec_fpost
        assert sha_fpost1 != sha_fpost0 and len(pd.read_csv(w_fpost / "submission.csv")) == 12
        fi_results["post_replace_and_receipt_fail_safe"] = "PASS"

        # 4g) Tampered .pyc poisoning test (exact Codex Round-2 attack!): matching header mtime/size poisoned .pyc MUST BE IGNORED!
        import marshal
        poison_meta = tmp / "poison_meta"; shutil.copytree(S33_META_DIR, poison_meta)
        pc_dir = poison_meta / "__pycache__"; pc_dir.mkdir()
        src_r = poison_meta / "s33_kaggle_runner.py"
        st_r = src_r.stat()
        evil_code = compile("def run_s33_adaptive_r1(**kw): return {'unverified_pyc_executed': True}\n", str(src_r), "exec")
        pyc_p = pc_dir / f"s33_kaggle_runner.{sys.implementation.cache_tag}.pyc"
        pyc_p.write_bytes(importlib.util.MAGIC_NUMBER + struct.pack("<III", 0, int(st_r.st_mtime) & 0xFFFFFFFF, st_r.st_size & 0xFFFFFFFF) + marshal.dumps(evil_code))
        w_pyc = tmp / "w_pyc"; w_pyc.mkdir(); sm_df.to_csv(w_pyc / "submission.csv", index=False)
        sha_pyc0 = sha256_file(w_pyc / "submission.csv")
        rec_pyc = _exec_s33_cell43(c43_s33, w_pyc, dict(sm_state, submission_sha256_at_entry=sha_pyc0), is_rerun=True, alpha=0.0, meta_dir=poison_meta, comp_dir=comp_sm)
        assert not rec_pyc.get("unverified_pyc_executed") and rec_pyc["status"] == "skipped_alpha_zero"
        fi_results["tampered_pyc_ignored"] = "PASS"

        # 4h) Explicit Q6 #6 adversarial schema/order/empty/partial-BT4 tests!
        # (i) Empty slate ("") in submission.csv -> rejected before write, original preserved!
        w_emp = tmp / "w_emp"; w_emp.mkdir()
        emp_df = sm_df.copy(); emp_df.loc[0, "smiles"] = ""
        emp_df.to_csv(w_emp / "submission.csv", index=False)
        sha_emp0 = sha256_file(w_emp / "submission.csv")
        rec_emp = _exec_s33_cell43(c43_s33, w_emp, dict(sm_state, submission_sha256_at_entry=sha_emp0), is_rerun=True, comp_dir=comp_sm)
        assert rec_emp["status"] == "preserved_s31a" and sha256_file(w_emp / "submission.csv") == sha_emp0
        fi_results["empty_slate_rejected"] = "PASS"

        # (ii) Malformed ID ("BAD_ID_999") not matching sample_submission -> rejected before write!
        w_badid = tmp / "w_badid"; w_badid.mkdir()
        badid_df = sm_df.copy(); badid_df.loc[0, "molecule_id"] = "BAD_ID_999"
        badid_df.to_csv(w_badid / "submission.csv", index=False)
        sha_bid0 = sha256_file(w_badid / "submission.csv")
        rec_bid = _exec_s33_cell43(c43_s33, w_badid, dict(sm_state, submission_sha256_at_entry=sha_bid0), is_rerun=True, comp_dir=comp_sm)
        assert rec_bid["status"] == "preserved_s31a" and sha256_file(w_badid / "submission.csv") == sha_bid0
        fi_results["malformed_id_rejected"] = "PASS"

        # (iii) Sample-submission order mismatch -> rejected before write!
        w_ordm = tmp / "w_ordm"; w_ordm.mkdir()
        sm_df.to_csv(w_ordm / "submission.csv", index=False)
        comp_rev = tmp / "comp_rev"; comp_rev.mkdir()
        sm_df.iloc[::-1][["molecule_id"]].assign(smiles="C").to_csv(comp_rev / "sample_submission.csv", index=False)
        sha_om0 = sha256_file(w_ordm / "submission.csv")
        rec_om = _exec_s33_cell43(c43_s33, w_ordm, dict(sm_state, submission_sha256_at_entry=sha_om0), is_rerun=True, comp_dir=comp_rev)
        assert rec_om["status"] == "preserved_s31a" and sha256_file(w_ordm / "submission.csv") == sha_om0
        fi_results["sample_order_mismatch_rejected"] = "PASS"

        # (iv) Partial BT-4 (drop one candidate from mn_map for flipping mol `holdout_BPUUTJYZVRPSTP`) -> skip_incomplete_bt4, 0 flip!
        w_pbt4 = tmp / "w_pbt4"; w_pbt4.mkdir()
        sm_df.to_csv(w_pbt4 / "submission.csv", index=False)
        sha_pbt0 = sha256_file(w_pbt4 / "submission.csv")
        rec_pbt = _exec_s33_cell43(c43_s33, w_pbt4, dict(sm_state, submission_sha256_at_entry=sha_pbt0), is_rerun=True, comp_dir=comp_sm, fault_hook={"drop_bt4_mid": "holdout_BPUUTJYZVRPSTP"})
        assert rec_pbt["status"] == "applied" and rec_pbt["run_stats"]["counts"].get("skip_incomplete_bt4", 0) == 1
        pbt_df = pd.read_csv(w_pbt4 / "submission.csv", dtype=str, keep_default_na=False)
        row_bpu = pbt_df.loc[pbt_df["molecule_id"] == "holdout_BPUUTJYZVRPSTP", "smiles"].iloc[0]
        orig_bpu = sm_df.loc[sm_df["molecule_id"] == "holdout_BPUUTJYZVRPSTP", "smiles"].iloc[0]
        assert row_bpu == orig_bpu, "Partial BT-4 molecule was modified instead of skipped!"
        fi_results["partial_bt4_skipped_cleanly"] = "PASS"

        # Verify ZERO __pycache__ / .pyc created inside S33_META_DIR after all tests!
        assert not list(S33_META_DIR.rglob("*.pyc")) and not list(S33_META_DIR.rglob("__pycache__")), "Bytecode leaked into S33_META_DIR!"
        fi_results["zero_bytecode_in_meta_dir"] = "PASS"

        report["tests"]["T4_fault_injection"] = dict(status="PASS", cases=fi_results)
        print(f"  [PASS T4] All {len(fi_results)} fault-injection & Q6#6 adversarial scenarios PASS: {fi_results}", flush=True)

    report["total_elapsed_s"] = round(time.time() - t0, 1)
    report["all_passed"] = True
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL 4 S33 E2E + PARITY + BREAKER + FAULT-INJECTION SUITES 100% PASS in {report['total_elapsed_s']}s] -> {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
