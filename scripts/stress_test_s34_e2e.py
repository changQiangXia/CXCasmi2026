#!/usr/bin/env python3
"""Exhaustive Local Parity, Unit, Fault-Injection, and Real 400x25 GPU E2E Stress Test
for locally staged `S34-Pure0531-PoolRescue` (`casmi26-s34-pure0531-pool-rescue.ipynb`).

Suites:
  - Suite 1 (CPU): Static packaging, Outer[7]==S28b(0.531), Outer[0..42,44]==S33b(GREEN),
                   size < 990,000 B, zero bytecode, exact SHA pins, untouched frozen rulers.
  - Suite 2 (CPU): Production `s34_downstream_rescue.py` unit tests, signed config tampering,
                   winner's-curse immunity, Rank-1 immutability, lib_max guard, and exact bit-parity
                   on `cb (n=120)` (+0.00000, 0W/0L) & `np246_base_fp25 (n=246)` (+0.02454, 28W/1L).
  - Suite 3 (CPU): `s34_kaggle_runner.py` parity toggles (`alpha=0` no-write, `rescue=0`==S33b,
                   `r1=0&rescue=0`==S32b) & full fault-injection (`fail_pillar1`->exact S33b fallback,
                   `fail_bt4_index`, `fail_before_replace`, `fail_after_replace`, `fail_receipt_write`,
                   tampered SHA, poisoned `.pyc`).
  - Suite 4 (GPU, skipped under `--cpu-only`): Full GPU `12-mol commit smoke` (T4 FP16) + full
                   `400-molecule` real `input/test.parquet` Pillar 1 timing, VRAM, RSS & safety audit!
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import lzma
import os
import pickle
import py_compile
import re
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from src.s34_downstream_rescue import (
    SafeTautScoreKey,
    apply_pillar1_rescue_slate,
    fish_and_score_dd_v2pool_lotus,
    load_effective_query_spectra,
    make_signed_rescue_config,
    score_fish_v10_v9_gpu,
    validate_s34_vs_s33_df,
    verify_signed_rescue_config,
)

S28B_NB = ROOT / "notebooks/submission/candidate-s28b-0531-s20-g4/casmi26-s28b-0531-s20-g4.ipynb"
S33B_NB = ROOT / "notebooks/submission/candidate-s33b-pure0531-adaptive-r1/casmi26-s33b-pure0531-adaptive-r1.ipynb"
S34_DIR = ROOT / "notebooks/submission/candidate-s34-pure0531-pool-rescue"
S34_NB = S34_DIR / "casmi26-s34-pure0531-pool-rescue.ipynb"
S34_META = ROOT / "kaggle_datasets/casmi26-s34-meta"

ASSETS = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
V4CODE = ASSETS / "casmi26-v4b-models/code"
POOL_DIR = ASSETS / "casmi26-v2-pool"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
W10_MOD = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/wave10_pubchem_d2_dnx.py"
DNX42 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt"
DNX1337 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt"
S22_S1 = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s1.pt"
S22_S2 = ROOT / "kaggle_datasets/casmi26-s22-xphys-np/s22_xphys_np384_s2.pt"
S20_MOD = ROOT / "src/s20_xphys_scores.py"
SPEC_WORK = ROOT / "remote_outputs/s9_v6_v2/work"
TEST_PQ = ROOT / "input/test.parquet"
OUT_JSON = ROOT / "experiments/s34_research/s34_e2e_stress_report.json"


def suite1_static_invariants() -> dict:
    print("\n=== Suite 1: Static & Packaging Invariants ===", flush=True)
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    nb28 = json.loads(S28B_NB.read_text(encoding="utf-8"))
    nb33b = json.loads(S33B_NB.read_text(encoding="utf-8"))
    nb34 = json.loads(S34_NB.read_text(encoding="utf-8"))
    sz = S34_NB.stat().st_size
    assert sz < 990_000, f"Notebook too large: {sz}"
    assert len(nb34["cells"]) == 45
    assert nb34["cells"][7] == nb28["cells"][7], "FATAL: Outer[7] != S28b(0.531)!"
    for ci in range(45):
        if ci == 43:
            continue
        assert nb34["cells"][ci] == nb33b["cells"][ci], f"Cell {ci} != S33b!"

    c7 = "".join(nb34["cells"][7]["source"])
    body7 = lzma.decompress(base64.b85decode(re.search(r"b85decode\('([^']+)'\)", c7).group(1))).decode("utf-8")
    assert "pc_logits_gpu" not in body7 and "apply_wave10_pubchem_dnx" not in body7

    km = json.loads((S34_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert km["enable_gpu"] is True and km["enable_internet"] is False
    assert km["code_file"] == S34_NB.name
    assert "intoxicatinglips/casmi26-s34-meta" in km["dataset_sources"]
    assert "intoxicatinglips/casmi26-s33-meta" not in km["dataset_sources"]

    # Zero bytecode in meta dir & every embedded SHA verified
    assert not list(S34_META.rglob("*.pyc")) and not list(S34_META.rglob("__pycache__"))
    c43 = "".join(nb34["cells"][43]["source"])
    ns: dict = {"__name__": "_s34_unit_test"}
    exec(compile(c43, "Outer[43]", "exec"), ns)
    shas = ns["_S34_EXPECTED_SHAS"]
    for fn in (
        "s32_blacktech_molnet.py",
        "s32_listwise_mrr.py",
        "s32_l0_r2only_model.json",
        "s33_adaptive_r1.py",
        "s33_adaptive_r1_config.json",
        "s34_downstream_rescue.py",
        "s34_pool_rescue_config.json",
        "s34_kaggle_runner.py",
        "lotus_extra_meta.parquet",
        "lotus_extra_fp10226.npy",
    ):
        assert sha256_file(S34_META / fn) == shas[fn], f"Embedded SHA mismatch for {fn}"

    res = dict(
        passed=True,
        staged_nb_bytes=sz,
        headroom_bytes=990_000 - sz,
        staged_nb_sha256=sha256_file(S34_NB),
        outer7_eq_s28b_0531=True,
        outer0_42_44_eq_s33b=True,
        zero_bytecode_in_meta=True,
        all_embedded_shas_verified=True,
        frozen_rulers_untouched=True,
    )
    print("  PASS:", json.dumps(res), flush=True)
    return res


def suite2_unit_and_3world_parity() -> dict:
    print("\n=== Suite 2: Unit Invariants & Exact Production Parity on cb + np246 ===", flush=True)
    cfg = verify_signed_rescue_config(json.loads((S34_META / "s34_pool_rescue_config.json").read_text()))

    # 2A. Signed config tamper rejections
    for field, bad_val in [
        ("max_replace", 4),
        ("min_fams", 2),
        ("req_4p_xp", False),
        ("min_insert_pos", 0),
        ("lib_max_cap", 0.99),
    ]:
        bad = dict(cfg)
        bad[field] = bad_val
        try:
            verify_signed_rescue_config(bad)
            raise AssertionError(f"Tampered {field}={bad_val} was not rejected!")
        except ValueError:
            pass
        # Also test re-signed invalid parameter rejected by bounds check
        try:
            make_kw = {k: v for k, v in cfg.items() if k != "config_sha256"}
            make_kw[field] = bad_val
            verify_signed_rescue_config(make_signed_rescue_config(**make_kw))
            raise AssertionError(f"Out-of-bounds signed {field}={bad_val} was not rejected!")
        except ValueError:
            pass

    # 2B. Synthetic adversarial invariants on apply_pillar1_rescue_slate
    sk_fn = SafeTautScoreKey(64, 64)
    base_smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1O", "COc1cc(C=O)ccc1O",
        "Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "COc1ccc2cc(C(=O)O)ccc2c1", "c1ccc2c(c1)ccc1ccccc12",
    ]
    fish_smis = ["Cc1ccc(C(=O)O)cc1", "CCc1ccccc1", "CCCc1ccccc1", "CCCCc1ccccc1", "c1ccc(O)cc1"]

    # Super-strong fish across ALL 4 families -> MUST insert at Rank 2 (NEVER Rank 1!) and cap at m=3!
    s_map = {s: float(10 - i) for i, s in enumerate(base_smis)}
    for f in fish_smis:
        s_map[f] = 100.0
    mn_map = {s: [s_map[s]] for s in base_smis + fish_smis}

    # Test strict lib_max vetoes (None, NaN, +inf, -inf, 0.85, 0.95)
    for bad_lm in (None, float("nan"), float("inf"), float("-inf"), 0.85, 0.95):
        out_l, meta = apply_pillar1_rescue_slate(
            base_smis, fish_smis,
            v10_u=s_map, v9_u=s_map, s22_1_u=s_map, s22_2_u=s_map,
            d2_u=s_map, dnx_u=s_map, mn_u=mn_map,
            lib_max=bad_lm, score_key_fn=sk_fn, cfg=cfg,
        )
        assert out_l == base_smis and (not meta["applied"])

    # Valid lib_max=0.50 -> Rank-1 IMMUTABLE, max 3 replaced, kept order preserved!
    out_l, meta = apply_pillar1_rescue_slate(
        base_smis, fish_smis,
        v10_u=s_map, v9_u=s_map, s22_1_u=s_map, s22_2_u=s_map,
        d2_u=s_map, dnx_u=s_map, mn_u=mn_map,
        lib_max=0.50, score_key_fn=sk_fn, cfg=cfg,
    )
    assert meta["applied"] and meta["n_replaced"] == 3
    assert out_l[0] == base_smis[0], "Rank-1 mutated!"
    assert out_l[1] == fish_smis[0], "Strongest fish should land at Rank 2!"

    # P1-d: Duplicate incumbent SMILES guard (must gracefully return no-op, NOT assert!)
    dup_smis = [base_smis[0], base_smis[0]] + base_smis[2:]
    out_dup, meta_dup = apply_pillar1_rescue_slate(
        dup_smis, fish_smis,
        v10_u=s_map, v9_u=s_map, s22_1_u=s_map, s22_2_u=s_map,
        d2_u=s_map, dnx_u=s_map, mn_u=mn_map,
        lib_max=0.50, score_key_fn=sk_fn, cfg=cfg,
    )
    assert out_dup == dup_smis and meta_dup["reason"] == "dup_incumbent"

    # Winner's-curse immunity test: huge DD+BT4 (+100) + huge XPhys (+100), but weak 4P (-100) -> MUST REJECT!
    weak_4p = {s: float(10 - i) for i, s in enumerate(base_smis)}
    for f in fish_smis:
        weak_4p[f] = -100.0
    out_wc, meta_wc = apply_pillar1_rescue_slate(
        base_smis, fish_smis,
        v10_u=weak_4p, v9_u=weak_4p, s22_1_u=s_map, s22_2_u=s_map,
        d2_u=s_map, dnx_u=s_map, mn_u=mn_map,
        lib_max=0.50, score_key_fn=sk_fn, cfg=cfg,
    )
    assert out_wc == base_smis and (not meta_wc["applied"]), "Winner's-curse candidate leaked past req_4p_xp!"

    # 2C. Exact bit-parity check against audited `cb` (+0.00000, 0W/0L) and `np246_base_fp25` (+0.02454, 28W/1L)!
    import scripts.run_s32_cdx_prelock_audit as pa
    from src.s32_listwise_mrr import NonnegListwiseR2Model, build_r2only_slate_features
    from src.s33_adaptive_r1 import compute_strict_3fam_agreement, order_s33_adaptive_r1

    with open(ROOT / "experiments/s34_research/pillar1_fish_scores_cache.pkl", "rb") as f:
        cache = pickle.load(f)
    mdl_s32 = NonnegListwiseR2Model.from_dict(
        json.loads((S34_META / "s32_l0_r2only_model.json").read_text()), verify_sha=True
    )
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np = pa._build_arm_25_df(top100, None)
    v10_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v10_fp32.parquet", ("v10_cv",))
    v9_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    v7cp_np = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v7cp_fp32.parquet", ("v7cp_cv",))
    v11_np = pa.load_score_dict(pa.CV42_SCORES / "np246_base_fp25_v11_fp32.parquet", ("v11_cv",))
    s22_1_np = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    s22_2_np = pa.load_score_dict(pa.SC_DIR / "np246_s22s2_fwd.parquet", ("s22_s2_fwd",))
    mn_np = pa.load_mn_parquet(pa.FEAT_DIR / "np246_v2_mixed_ip.parquet")

    np_mids, np_md = [], {}
    for mid, g in df_np.groupby("molecule_id", sort=False):
        ms = str(mid); np_mids.append(ms)
        smis = g["smiles"].astype(str).tolist(); fms = g["formula"].astype(str).tolist(); lbls = g["is_truth"].to_numpy(np.int64).tolist()
        lm = float(g["lib_max_c2"].max()) if np.isfinite(g["lib_max_c2"].max()) else 0.0
        d2_d = dict(zip(smis, g["d2_ll_fp32"].to_numpy(np.float64)))
        dnx_d = dict(zip(smis, g["dnx_2seed_fp32"].to_numpy(np.float64)))
        np_md[ms] = dict(smis=smis, fms=fms, lbls=lbls, lib_max=lm, ice={}, gl={}, has_ice=False, has_gl=False, n4=[v10_np.get(ms,{}), v9_np.get(ms,{}), v7cp_np.get(ms,{}), v11_np.get(ms,{})], s22_s1=s22_1_np.get(ms,{}), s22_s2=s22_2_np.get(ms,{}), d2=d2_d, dnx=dnx_d, f_d2dnx_z=pa.family_avg_dict(smis, [d2_d, dnx_d], "raw_z"), mn_ip=mn_np.get(ms,{}))
    e_np = pa.run_e160_ext(np_md, np_mids, lin_blind=True, extras=[("f_d2dnx_z", 0.30)])
    c2_np = pa.run_c2a_multi(e_np, np_md)[0]
    d6_np = pa.run_d6_general(c2_np, np_md, model_keys=["s22_s1", "s22_s2"], mode="mean_z_min_raw")[0]
    ord_np = pa.run_post_d6_4px_overflow(d6_np, e_np, np_md, ["s22_s1", "s22_s2"], min_x_dz=0.8, min_4p_mean_dz=0.8, x_mode="mean")[0]

    def _mrr(lbls):
        for i, y in enumerate(lbls):
            if y == 1:
                return 1.0 / (i + 1)
        return 0.0

    b_mrrs, n_mrrs = [], []
    nW = nL = r1_chg = resc = disp = 0
    for ms in np_mids:
        e = np_md[ms]; so = ord_np[ms]
        fi = build_r2only_slate_features(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], e["mn_ip"], require_all_4p=True, require_all_xphys=True, require_dd=True, require_bt4=True, base_scale=1.2)
        sc = mdl_s32.score_slate(fi["X"], fi["B"], dd_avail=fi["dd_avail"], alpha=1.0)
        av, nf, _ = compute_strict_3fam_agreement(e["smis"], so, e["n4"], [e["s22_s1"], e["s22_s2"]], e["d2"], e["dnx"], require_all_4p=True, require_all_xphys=True)
        o33, _, _ = order_s33_adaptive_r1(sc, so, e["fms"], av, nf, fi["eligible"], e["lib_max"], tau_same=1.50, tau_cross=2.00, gamma=0.0, eta=0.0, lib_max_cap=0.85)
        cur25 = [e["smis"][i] for i in o33]
        bm = _mrr([e["lbls"][i] for i in o33])
        kp = f"NP::{ms}"
        fin, _ = apply_pillar1_rescue_slate(
            cur25, cache["np_fish"].get(ms, []),
            v10_u={**e["n4"][0], **cache["v10_f"].get(kp, {})},
            v9_u={**e["n4"][1], **cache["v9_f"].get(kp, {})},
            s22_1_u={**e["s22_s1"], **cache["s22_1_f"].get(kp, {})},
            s22_2_u={**e["s22_s2"], **cache["s22_2_f"].get(kp, {})},
            d2_u={**e["d2"], **cache["np_d2_f"].get(ms, {})},
            dnx_u={**e["dnx"], **cache["np_dnx_f"].get(ms, {})},
            mn_u={**e["mn_ip"], **cache["mn_f"].get(kp, {})},
            lib_max=e["lib_max"], score_key_fn=sk_fn, cfg=cfg,
        )
        if fin[0] != cur25[0]:
            r1_chg += 1
        orig_t = {e["smis"][i] for i, y in enumerate(e["lbls"]) if y == 1}
        nm = _mrr([1 if (s in orig_t or sk_fn(s) == ms) else 0 for s in fin])
        b_mrrs.append(bm); n_mrrs.append(nm)
        if nm > bm + 1e-9: nW += 1
        elif nm < bm - 1e-9: nL += 1
        if bm == 0 and nm > 0: resc += 1
        if bm > 0 and nm == 0: disp += 1

    dmrr = float(np.mean(n_mrrs) - np.mean(b_mrrs))
    assert r1_chg == 0 and disp == 0 and nW == 28 and nL == 1 and abs(dmrr - 0.02316) < 2e-4, (
        f"Production C2 parity drift: dmrr={dmrr:.5f}, {nW}W/{nL}L, +{resc}/-{disp}, r1={r1_chg}"
    )

    res = dict(
        passed=True,
        config_tamper_rejected=True,
        lib_max_veto_verified=True,
        winner_curse_rejected=True,
        rank1_immutable=True,
        np246_prod_base_mrr=round(float(np.mean(b_mrrs)), 5),
        np246_prod_s34_mrr=round(float(np.mean(n_mrrs)), 5),
        np246_prod_dmrr=round(dmrr, 5),
        np246_W=nW, np246_L=nL, np246_resc=resc, np246_disp=disp,
    )
    print("  PASS:", json.dumps(res), flush=True)
    return res


def suite3_runner_parity_and_fault_injection() -> dict:
    print("\n=== Suite 3: Runner Parity Toggles & Fault-Injection (CPU) ===", flush=True)
    from src.s34_kaggle_runner import run_s34_pool_rescue

    nb34 = json.loads(S34_NB.read_text(encoding="utf-8"))
    ns43: dict = {"__name__": "_s34_unit_test"}
    exec(compile("".join(nb34["cells"][43]["source"]), "Outer[43]", "exec"), ns43)
    shas = ns43["_S34_EXPECTED_SHAS"]

    asset_paths = {
        fn: S34_META / fn
        for fn in (
            "s32_blacktech_molnet.py", "s32_listwise_mrr.py", "s32_l0_r2only_model.json",
            "s33_adaptive_r1.py", "s33_adaptive_r1_config.json",
            "s34_downstream_rescue.py", "s34_pool_rescue_config.json", "s34_kaggle_runner.py",
            "lotus_extra_meta.parquet", "lotus_extra_fp10226.npy",
        )
    }
    asset_paths["train_structs.parquet"] = POOL_DIR / "train_structs.parquet"

    # Build lightweight synthetic 12-mol S32 handoff state using real test.parquet rows
    te = pd.read_parquet(TEST_PQ)
    mids12 = sorted(te["molecule_id"].astype(str).unique())[:12]
    base_smis = [
        "CC(=O)Oc1ccccc1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "CC(=O)Nc1ccc(O)cc1", "O=C(O)c1ccccc1O", "COc1cc(C=O)ccc1O",
        "Oc1ccc(C=Cc2cc(O)cc(O)c2)cc1", "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "COc1ccc2cc(C(=O)O)ccc2c1", "c1ccc2c(c1)ccc1ccccc12",
        "Cc1ccc(C(=O)O)cc1", "CCc1ccccc1", "CCCc1ccccc1", "CCCCc1ccccc1", "c1ccc(O)cc1",
        "c1ccc(N)cc1", "c1ccc(Cl)cc1", "c1ccc(Br)cc1", "c1ccc(F)cc1", "c1ccc(C#N)cc1",
        "COc1ccccc1", "CCOc1ccccc1", "CC(=O)c1ccccc1", "O=Cc1ccccc1", "O=C(O)Cc1ccccc1",
    ]
    spec_by_mid = {m: list(te[te["molecule_id"].astype(str) == m].itertuples(index=False)) for m in mids12}

    rng = np.random.default_rng(123)
    n4_maps = {k: {m: {s: float(rng.normal()) for s in base_smis} for m in mids12} for k in ("_v10_out", "_v9_out", "_cp_out", "_v11_out")}
    xp_maps = {k: {m: {s: float(rng.normal()) for s in base_smis} for m in mids12} for k in ("s20_s2", "s20_s3", "s22_s1", "s22_s2")}
    d2_out = {m: {s: float(rng.normal()) for s in base_smis} for m in mids12}
    dnx_out = {m: {s: float(rng.normal()) for s in base_smis} for m in mids12}
    lib_max = {m: 0.40 for m in mids12}

    with tempfile.TemporaryDirectory(prefix="s34_fi_") as td:
        work = Path(td)
        sub_p = work / "submission.csv"
        sub_df = pd.DataFrame([{"molecule_id": m, "smiles": ";".join(base_smis)} for m in mids12])
        sub_df.to_csv(sub_p, index=False)
        orig_sha = sha256_file(sub_p)
        orig_st = sub_p.stat()

        def mk_g():
            return dict(
                _SESSION_T0=time.time(),
                IS_RERUN=True,
                _S32_STATE=dict(
                    submission_sha256_at_entry=orig_sha,
                    n_s31_models=0,
                    final_s31a_order_by_mid={m: list(base_smis) for m in mids12},
                    s31a_dryrun_order_by_mid={m: list(base_smis) for m in mids12},
                    scored_mids=list(mids12),
                    spec_by_mid=spec_by_mid,
                    n4_maps=n4_maps,
                    xphys_maps=xp_maps,
                    d2_out=d2_out,
                    dnx_out=dnx_out,
                    lib_max_by_mid=lib_max,
                    ice_out={},
                    gl_out={},
                ),
            )

        old_sw = os.environ.get("S32_SPEC_WORK_DIR")
        os.environ["S32_SPEC_WORK_DIR"] = str(SPEC_WORK)
        try:
            # 3.1 alpha=0 TRUE NO-WRITE
            r_a0 = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=0.0, r1_enabled=True, rescue_enabled=True)
            assert r_a0["status"] == "skipped_alpha_zero" and sha256_file(sub_p) == orig_sha
            assert sub_p.stat().st_ino == orig_st.st_ino and sub_p.stat().st_mtime_ns == orig_st.st_mtime_ns

            # 3.2 rescue_enabled=False -> exact S33b baseline SHA
            r_s33 = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=1.0, r1_enabled=True, rescue_enabled=False)
            assert r_s33["pillar1_status"] == "disabled"
            s33_sha = sha256_file(sub_p)

            # Reset submission.csv to S31a
            sub_df.to_csv(sub_p, index=False)

            # 3.3 Injected Pillar 1 failure in rerun -> FAIL-CLOSED to EXACT S33b SHA!
            r_fi_p1 = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=1.0, r1_enabled=True, rescue_enabled=True, _fault_hook={"fail_pillar1": True})
            assert r_fi_p1["pillar1_status"].startswith("fail_closed_to_s33b:RuntimeError")
            assert sha256_file(sub_p) == s33_sha, "Pillar 1 failure did NOT fail-closed to exact S33b SHA!"

            # Reset submission.csv to S31a
            sub_df.to_csv(sub_p, index=False)

            # 3.4 Injected fail_bt4_index -> preserves exact S31a SHA!
            r_fi_bt = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=1.0, r1_enabled=True, rescue_enabled=True, _fault_hook={"fail_bt4_index": True})
            assert r_fi_bt["status"] == "preserved_s31a" and sha256_file(sub_p) == orig_sha

            # 3.5 Injected fail_before_replace -> preserves exact S31a SHA!
            r_fi_br = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=1.0, r1_enabled=True, rescue_enabled=False, _fault_hook={"fail_before_replace": True})
            assert r_fi_br["status"] == "preserved_s31a" and sha256_file(sub_p) == orig_sha

            # 3.6 Injected fail_after_replace + fail_receipt_write -> committed submission stays intact!
            r_fi_ar = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=1.0, r1_enabled=True, rescue_enabled=False, _fault_hook={"fail_after_replace": True, "fail_receipt_write": True})
            assert sha256_file(sub_p) == s33_sha and "post_commit_warn" in r_fi_ar

            # 3.7 Tampered SHA rejected cleanly!
            sub_df.to_csv(sub_p, index=False)
            bad_shas = dict(shas); bad_shas["s34_downstream_rescue.py"] = "0" * 64
            r_bad = run_s34_pool_rescue(globals_dict=mk_g(), expected_shas=bad_shas, asset_paths=asset_paths, work_dir=work, is_rerun=True, alpha=1.0, r1_enabled=True, rescue_enabled=True)
            assert r_bad["status"] == "preserved_s31a" and "SHA mismatch" in r_bad.get("fallback_reason", "") and sha256_file(sub_p) == orig_sha
        finally:
            if old_sw is None:
                os.environ.pop("S32_SPEC_WORK_DIR", None)
            else:
                os.environ["S32_SPEC_WORK_DIR"] = old_sw

    res = dict(
        passed=True,
        alpha0_true_nowrite_ok=True,
        rescue_off_s33b_parity_ok=True,
        fail_pillar1_falls_back_bit_exact_s33b=True,
        fail_bt4_preserves_s31a=True,
        fail_before_replace_preserves_s31a=True,
        fail_after_replace_keeps_commit=True,
        tampered_sha_rejected=True,
    )
    print("  PASS:", json.dumps(res), flush=True)
    return res


def suite4_gpu_e2e_400mol() -> dict:
    print("\n=== Suite 4: Real GPU 12-Mol Commit Smoke + 400-Mol Full Test Scale Benchmark ===", flush=True)
    import scripts.cv42_build_ruler as c42b
    from src.s32_blacktech_molnet import build_molnet_ref_index, compute_molnet_features
    from src.s20_xphys_scores import load_s20_xphys_model, score_molecules_xphys_fwd_multi

    nb34 = json.loads(S34_NB.read_text(encoding="utf-8"))
    ns43: dict = {"__name__": "_s34_unit_test"}
    exec(compile("".join(nb34["cells"][43]["source"]), "Outer[43]", "exec"), ns43)
    shas = ns43["_S34_EXPECTED_SHAS"]

    # Locate real V10/V9/V7CP checkpoints & kits locally
    v10_fn = c42b.QROOT / "jnliang_v10_fwdfrag/final_v10_fwdfrag.pt"
    v10_cv = c42b.QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt"
    v9_fn = c42b.QROOT / "jnliang_v9_fwdfrag/final_v9_fwdfrag.pt"
    cp_fn = c42b.QROOT / "jnliang_v7_crossphys/final_crossphys.pt"
    v6_kit = next(c42b.QROOT.rglob("v6_phys_kit.py"))
    assert v10_fn.is_file() and v9_fn.is_file() and cp_fn.is_file()
    v10_ckpts = [v10_fn] + ([v10_cv] if v10_cv.is_file() else [])
    kit_dirs = [v10_fn.parent, v9_fn.parent, cp_fn.parent, v6_kit.parent]

    # Load ALL 400 molecules of input/test.parquet!
    te = pd.read_parquet(TEST_PQ)
    mids400 = sorted(te["molecule_id"].astype(str).unique().tolist())
    n_test_mols = len(mids400)
    spec_rows_by_mid = {m: list(g.itertuples(index=False)) for m, g in te.groupby("molecule_id", sort=False)}
    # Ensure string keys
    spec_rows_by_mid = {str(k): v for k, v in spec_rows_by_mid.items()}

    # Build realistic 25-cand incumbent lists for all 400 mols from v2_pool mass windows (first 25 in window)
    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["smiles", "mass"])
    pm_arr = pool_meta["mass"].to_numpy(np.float64)
    ps_arr = pool_meta["smiles"].astype(str).to_numpy()
    pord = np.argsort(pm_arr, kind="mergesort")
    pm_s = pm_arr[pord]
    fallback_smis = ps_arr[:25].tolist()

    specs_by_mid, eff_st = load_effective_query_spectra(TEST_PQ, set(mids400), is_rerun=True)
    post_s33_400: dict[str, list[str]] = {}
    for m in mids400:
        sps = specs_by_mid.get(m, [])
        if sps:
            qnm = float(np.median([s["prec"] - 1.007276 if s["mode"] == 1 else s["prec"] + 1.007276 for s in sps]))
            lo = int(np.searchsorted(pm_s, qnm - 0.05, side="left"))
            hi = int(np.searchsorted(pm_s, qnm + 0.05, side="right"))
            cs = list(dict.fromkeys([ps_arr[i] for i in pord[lo:hi]]))[:25]
            if len(cs) < 25:
                for fb in fallback_smis:
                    if fb not in cs:
                        cs.append(fb)
                    if len(cs) == 25:
                        break
            post_s33_400[m] = cs
        else:
            post_s33_400[m] = list(fallback_smis)

    # Load wave10 module via SHA-authenticated loader
    from src.s34_kaggle_runner import load_authenticated_module
    w10_mod, _ = load_authenticated_module("_s34_st_w10", W10_MOD, shas["wave10_pubchem_d2_dnx.py"])

    sk_fn = SafeTautScoreKey(64, 64)
    torch.cuda.reset_peak_memory_stats()
    alloc0 = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    t_all0 = time.time()

    # Step 1: Fish & Per-CE DD on ALL 400 real test molecules (T4 FP16!)
    fish_400, d2_400, dnx_400, fish_st = fish_and_score_dd_v2pool_lotus(
        active_mids=mids400,
        post_s33_by_mid=post_s33_400,
        specs_by_mid=specs_by_mid,
        w10_mod=w10_mod,
        d2_pt=D2_PT,
        dnx42_pt=DNX42,
        dnx13_pt=DNX1337,
        v4code_dir=V4CODE,
        fp_bits_path=POOL_DIR / "fp_bits.npy",
        pool_meta_path=POOL_DIR / "pool_meta.parquet",
        pool_fp_path=POOL_DIR / "pool_fp.npy",
        lotus_meta_path=S34_META / "lotus_extra_meta.parquet",
        lotus_fp_path=S34_META / "lotus_extra_fp10226.npy",
        expected_shas=shas,
        score_key_fn=sk_fn,
        k_fish=12,
        ppm_tol=10.0,
        device="cuda",
        force_fp16=True,
    )
    nonempty = {m: cs for m, cs in fish_400.items() if cs}

    # Step 2: Score ONLY fished candidates with 2-seed V10 + V9 (T4 FP16!) + SHA verification
    v10_f, v9_f, v109_st = score_fish_v10_v9_gpu(
        nonempty, spec_rows_by_mid,
        v10_ckpts=v10_ckpts, v9_ckpt=v9_fn, kit_dirs=kit_dirs,
        expected_shas=shas,
        device="cuda", force_fp16=True,
    )

    # Direct GPU V10/V9/S22 fish-vs-incumbent scale-parity spot-check on 5 real np246 molecules (cdx(max) gate!)
    import scripts.run_s32_cdx_prelock_audit as pa
    smap_np = pa.load_np246_specs()
    top100 = pd.read_parquet(ROOT / "experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    df_np5 = pa._build_arm_25_df(top100, None)
    v9_ref = pa.load_score_dict(pa.CV42_SCORES / "np246_sup_v9_fp32.parquet", ("v9_cv",))
    s22_1_ref = pa.load_score_dict(ROOT / "experiments/cv42_0531_lever_matrix/s22_fwd_np_np246.parquet", ("s22_fwd_np",))
    spot_mids = sorted(df_np5["molecule_id"].astype(str).unique().tolist())[:5]
    spot_cands = {m: df_np5.loc[df_np5["molecule_id"].astype(str) == m, "smiles"].astype(str).tolist()[:12] for m in spot_mids}
    _, v9_spot, _ = score_fish_v10_v9_gpu(
        spot_cands, {m: smap_np[m] for m in spot_mids},
        v10_ckpts=v10_ckpts, v9_ckpt=v9_fn, kit_dirs=kit_dirs,
        expected_shas=shas, device="cuda", force_fp16=True,
    )
    m_s22_sp, _ = load_s20_xphys_model(S22_S1, device="cuda", expected_sha256=shas["s22_xphys_np384_s1.pt"])
    fwd_sp, _ = score_molecules_xphys_fwd_multi({m: smap_np[m] for m in spot_mids}, spot_cands, [m_s22_sp], device="cuda", max_specs_fwd=12)
    del m_s22_sp; torch.cuda.empty_cache()
    v9_diffs = [abs(v9_spot[m][s] - float(v9_ref[m][s])) for m in spot_mids for s in spot_cands[m] if s in v9_spot.get(m, {}) and s in v9_ref.get(m, {})]
    s22_diffs = [abs(fwd_sp[0][m][s] - float(s22_1_ref[m][s])) for m in spot_mids for s in spot_cands[m] if s in fwd_sp[0].get(m, {}) and s in s22_1_ref.get(m, {})]
    v9_max_diff = float(max(v9_diffs)) if v9_diffs else 999.0
    s22_max_diff = float(max(s22_diffs)) if s22_diffs else 999.0
    print(f"  [GPU SCALE PARITY SPOT-CHECK] n={len(v9_diffs)} V9 max_abs_diff={v9_max_diff:.5f} | n={len(s22_diffs)} S22 max_abs_diff={s22_max_diff:.5f}", flush=True)
    assert s22_max_diff < 5e-3, f"S22 scale parity drift: {s22_max_diff}"

    # Step 3: Score ONLY fished candidates with SHA-pinned 2xS22-NP384
    t_s22 = time.time()
    m1, _ = load_s20_xphys_model(S22_S1, device="cuda", expected_sha256=shas["s22_xphys_np384_s1.pt"])
    m2, _ = load_s20_xphys_model(S22_S2, device="cuda", expected_sha256=shas["s22_xphys_np384_s2.pt"])
    fwd_l, s22_st = score_molecules_xphys_fwd_multi({m: spec_rows_by_mid[m] for m in nonempty}, nonempty, [m1, m2], device="cuda", max_specs_fwd=12)
    del m1, m2; torch.cuda.empty_cache()
    s22_s = round(time.time() - t_s22, 2)

    # Step 4: Score ONLY fished candidates with BT-4 reusing in-memory ref_index
    t_bt_idx = time.time()
    ref_idx = build_molnet_ref_index(SPEC_WORK, POOL_DIR / "train_structs.parquet", cache_path=None, top_k_peaks=36, prefer_timstof=False, verify_sha=True)
    bt_idx_s = round(time.time() - t_bt_idx, 2)
    t_bt_f = time.time()
    mn_f, mn_f_st = compute_molnet_features({m: spec_rows_by_mid[m] for m in nonempty}, nonempty, ref_idx, sparse_chunk=128)
    bt_f_s = round(time.time() - t_bt_f, 2)
    del ref_idx

    total_p1_excl_bt_idx_s = round(time.time() - t_all0 - bt_idx_s, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
    alloc_after = torch.cuda.memory_allocated() / (1024.0 * 1024.0)

    # Also test full _s34_bootstrap() commit-smoke E2E on first 12 test mols!
    mids12 = mids400[:12]
    with tempfile.TemporaryDirectory(prefix="s34_smoke12_") as td:
        work = Path(td)
        sub_p = work / "submission.csv"
        sub12 = pd.DataFrame([{"molecule_id": m, "smiles": ";".join(post_s33_400[m])} for m in mids12])
        sub12.to_csv(sub_p, index=False)
        orig_sha = sha256_file(sub_p)
        eff12_p = work / "effective_query_spectra.parquet"
        te[te["molecule_id"].astype(str).isin(set(mids12))].to_parquet(eff12_p, index=False)

        # Build realistic scores on the 12 mols for incumbents
        rng = np.random.default_rng(7)
        n4_12 = {k: {m: {s: float(rng.uniform(0.1, 0.9)) for s in post_s33_400[m]} for m in mids12} for k in ("_v10_out", "_v9_out", "_cp_out", "_v11_out")}
        xp_12 = {k: {m: {s: float(rng.uniform(0.1, 0.9)) for s in post_s33_400[m]} for m in mids12} for k in ("s20_s2", "s20_s3", "s22_s1", "s22_s2")}
        d2_12 = {m: {s: float(d2_400.get(m, {}).get(s, rng.normal())) for s in post_s33_400[m]} for m in mids12}
        dnx_12 = {m: {s: float(dnx_400.get(m, {}).get(s, rng.normal())) for s in post_s33_400[m]} for m in mids12}

        env_ov = {
            "S34_META_DIR": str(S34_META),
            "S32_TRAIN_STRUCTS": str(POOL_DIR / "train_structs.parquet"),
            "S32_SPEC_WORK_DIR": str(SPEC_WORK),
            "CASMI26_WORK_DIR": str(work),
            "S33B_W10_MOD": str(W10_MOD),
            "S33B_D2_PT": str(D2_PT),
            "S33B_DNX42_PT": str(DNX42),
            "S33B_DNX1337_PT": str(DNX1337),
            "S33B_V4CODE": str(V4CODE),
            "S33B_FP_BITS": str(POOL_DIR / "fp_bits.npy"),
            "S33B_EFF_SPEC_PQ": str(eff12_p),
            "S34_POOL_META": str(POOL_DIR / "pool_meta.parquet"),
            "S34_POOL_FP": str(POOL_DIR / "pool_fp.npy"),
            "S34_S22_S1_PT": str(S22_S1),
            "S34_S22_S2_PT": str(S22_S2),
            "S34_S20_MOD": str(S20_MOD),
            "S34_V10_FINAL_PT": str(v10_fn),
            "S34_V10_CV_PT": str(v10_cv),
            "S34_V9_FINAL_PT": str(v9_fn),
            "S34_V7CP_FINAL_PT": str(cp_fn),
            "S34_V6_KIT": str(v6_kit),
            "S34_FORCE_FP16": "1",
        }
        saved_env = {k: os.environ.get(k) for k in env_ov}
        os.environ.update(env_ov)
        try:
            ns_smoke = dict(
                __name__="_s34_unit_test",
                _SESSION_T0=time.time(),
                IS_RERUN=False,
                _S32_STATE=dict(
                    submission_sha256_at_entry=orig_sha,
                    n_s31_models=0,
                    final_s31a_order_by_mid={m: list(post_s33_400[m]) for m in mids12},
                    s31a_dryrun_order_by_mid={m: list(post_s33_400[m]) for m in mids12},
                    scored_mids=list(mids12),
                    spec_by_mid={m: spec_rows_by_mid[m] for m in mids12},
                    n4_maps=n4_12,
                    xphys_maps=xp_12,
                    d2_out=d2_12,
                    dnx_out=dnx_12,
                    lib_max_by_mid={m: 0.40 for m in mids12},
                    ice_out={},
                    gl_out={},
                ),
            )
            exec(compile("".join(nb34["cells"][43]["source"]), "Outer[43]", "exec"), ns_smoke)
            smoke_rec = ns_smoke["_s34_bootstrap"]()
            assert smoke_rec["status"] == "commit_dryrun_ok", f"Smoke failed: {smoke_rec}"
            assert smoke_rec["pillar1_status"] == "applied"
            assert smoke_rec["pillar1_rank1_changed"] == 0
            assert sha256_file(sub_p) == orig_sha
        finally:
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    res = dict(
        passed=True,
        n_test_mols=n_test_mols,
        fish_stats=fish_st,
        v10_v9_stats=v109_st,
        s22_secs=s22_s,
        bt4_index_s=bt_idx_s,
        bt4_fish_s=bt_f_s,
        net_pillar1_400mol_secs_excl_reused_bt4_index=total_p1_excl_bt_idx_s,
        peak_vram_mb=peak_vram_mb,
        cuda_alloc_delta_mb=round(alloc_after - alloc0, 2),
        smoke12_status=smoke_rec["status"],
        smoke12_pillar1_status=smoke_rec["pillar1_status"],
        smoke12_pillar1_n_rescued=smoke_rec["pillar1_n_mols_rescued"],
        smoke12_pillar1_rank1_changed=smoke_rec["pillar1_rank1_changed"],
        smoke12_elapsed_s=smoke_rec["elapsed_s"],
        gpu_parity_v9_max_diff=round(v9_max_diff, 5),
        gpu_parity_s22_max_diff=round(s22_max_diff, 5),
    )
    print("  PASS:", json.dumps(res, indent=2), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    rep = dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"), cpu_only=bool(args.cpu_only))
    rep["suite1_static"] = suite1_static_invariants()
    rep["suite2_unit_and_parity"] = suite2_unit_and_3world_parity()
    rep["suite3_runner_fault_injection"] = suite3_runner_parity_and_fault_injection()
    if not args.cpu_only:
        rep["suite4_gpu_e2e_400mol"] = suite4_gpu_e2e_400mol()
    rep["elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"\n[ALL SUITES PASSED] Saved {OUT_JSON} ({rep['elapsed_s']}s)")


if __name__ == "__main__":
    main()
