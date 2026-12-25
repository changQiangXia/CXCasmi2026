#!/usr/bin/env python3
"""Comprehensive local end-to-end smoke & invariant tests for Wave-10 (`wave10_pubchem_d2_dnx.py`).

Tests with REAL frozen checkpoints (`dreamsfp_d2.pt`, `s1_15k_seed42/best.pt`, `s1_15k_seed1337/best.pt`)
and REAL `train.parquet` MS2 spectra:
  1. Variance-matched zero-prior-dilution mathematical invariants (`alpha=0`, collinear control, exact mean/std).
  2. Real `DreamsFP-D2` single-pass logits + 2048-d embedding extraction & NPZ round-trip.
  3. Norm-matched `blend_pc_runner_logits` (forced-zero identity + scale check).
  4. Real 2-seed `DreamsNX Stage-1` `apply_wave10_pubchem_dnx`:
     - Forced-zero (`alpha=0.0`) -> 100.000% bit-exact `pre_sha256 == post_sha256`
     - Class-1 `lib_max >= 0.90` -> 100.000% untouched
     - `keep_rel150_r1=True` -> protects `(raw_fz - best_pool_fz) > 150 & pop < 5` at Rank 1
     - `promotion_evidence` leader integrity + zero NaNs + zero errors!
"""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "src"))

from wave10_pubchem_d2_dnx import (
    EXPECTED_D2_SHA256,
    EXPECTED_DNX_SEED42_SHA256,
    EXPECTED_DNX_SEED1337_SHA256,
    apply_wave10_pubchem_dnx,
    blend_pc_runner_logits,
    compute_d2_logits_and_embeddings,
    load_emb_npz,
    save_emb_npz,
    variance_matched_blend,
)

DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
V3CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v3-models/code"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_BITS = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/fp_bits.npy"
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
DNX_42 = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_1337 = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"


def test_variance_matched_invariants():
    rng = np.random.default_rng(42)
    zf = rng.normal(2.0, 0.7, 100)
    pri = rng.uniform(0.0, 1.5, 100)
    sc = zf + pri
    dnx = rng.normal(0.3, 0.2, 100)

    # 1. alpha=0 -> bit-exact identity
    assert np.array_equal(variance_matched_blend(sc, pri, dnx, 0.0), sc)

    # 2. Collinear control -> bit-exact to float precision!
    ctrl = variance_matched_blend(sc, pri, 3.7 * zf - 1.2, 0.35)
    assert np.max(np.abs(ctrl - sc)) < 1e-12, f"Collinear control drift: {np.max(np.abs(ctrl - sc))}"

    # 3. Exact mean & std preservation of MS2 component
    out = variance_matched_blend(sc, pri, dnx, 0.35)
    zf_out = out - pri
    assert abs(float(zf_out.mean()) - float(zf.mean())) < 1e-12
    assert abs(float(zf_out.std()) - float(zf.std())) < 1e-12
    assert not np.allclose(out, sc)
    print("[PASS] test_variance_matched_invariants")


def test_end_to_end_real_models():
    sys.path.insert(0, str(V4CODE))
    from casmi import chem

    # Grab 6 real molecules from train.parquet
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=["ingest_lib", "normalized_smiles", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    tr_np = tr[tr["ingest_lib"] == "enveda-np-examples"].head(120).copy()
    smis_u = tr_np["normalized_smiles"].unique().tolist()[:6]
    cand_pool = tr_np["normalized_smiles"].unique().tolist()[:35]

    spectra_by_mid = {}
    for i, smi in enumerate(smis_u):
        mid = f"MOL_{i}"
        sub = tr_np[tr_np["normalized_smiles"] == smi].head(6)
        specs = []
        for r in sub.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == "positive" else -1,
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        spectra_by_mid[mid] = specs

    # 1. Compute real DreamsFP-D2 logits & 2048-d embeddings with PRE-LOADED V3 `casmi` collision test
    #    (reproduces exact Kaggle `pc_runner.py` runtime where `casmi` comes from `V3CODE` lacking `dreams_model`!)
    import torch
    for k in [k for k in list(sys.modules.keys()) if k == "casmi" or k.startswith("casmi.")]:
        sys.modules.pop(k, None)
    sys.path.insert(0, str(V3CODE))
    import casmi as casmi_v3_before
    v3_file_before = str(Path(casmi_v3_before.__file__).resolve())
    assert "casmi26-v3-models" in v3_file_before, f"Expected V3 casmi, got {v3_file_before}"

    z_d2_fp32, emb_d2_fp32, d2_meta_fp32 = compute_d2_logits_and_embeddings(
        spectra_by_mid, D2_PT, V4CODE, expected_sha=EXPECTED_D2_SHA256, dtype_override=torch.float32,
    )
    assert str(Path(sys.modules["casmi"].__file__).resolve()) == v3_file_before, (
        f"compute_d2_logits_and_embeddings polluted caller sys.modules['casmi']: {sys.modules['casmi'].__file__}"
    )
    z_d2, emb_d2, d2_meta = compute_d2_logits_and_embeddings(
        spectra_by_mid, D2_PT, V4CODE, expected_sha=EXPECTED_D2_SHA256, dtype_override=torch.float16,
    )
    assert str(Path(sys.modules["casmi"].__file__).resolve()) == v3_file_before, (
        "FP16 compute_d2_logits_and_embeddings polluted caller sys.modules['casmi']"
    )
    assert d2_meta["autocast"] == "torch.float16"
    assert d2_meta["recipe"]["attn_fp32"] is True, f"T4 FP16 recipe MUST force attn_fp32=True: {d2_meta}"
    assert d2_meta["recipe"]["fourier_fp32"] is True
    assert len(z_d2) == 6 and len(emb_d2) == 6
    max_z_diff = 0.0
    min_z_cos = 1.0
    min_e_cos = 1.0
    for mid in spectra_by_mid:
        assert z_d2[mid].shape == (10226,) and np.all(np.isfinite(z_d2[mid]))
        assert emb_d2[mid].ndim == 2 and emb_d2[mid].shape[1] == 2048 and np.all(np.isfinite(emb_d2[mid]))
        z_a, z_b = z_d2[mid].astype(np.float64), z_d2_fp32[mid].astype(np.float64)
        max_z_diff = max(max_z_diff, float(np.max(np.abs(z_a - z_b))))
        min_z_cos = min(min_z_cos, float(np.dot(z_a, z_b) / (np.linalg.norm(z_a) * np.linalg.norm(z_b))))
        e_a, e_b = emb_d2[mid].astype(np.float64).ravel(), emb_d2_fp32[mid].astype(np.float64).ravel()
        min_e_cos = min(min_e_cos, float(np.dot(e_a, e_b) / (np.linalg.norm(e_a) * np.linalg.norm(e_b))))
    assert min_z_cos >= 0.99999 and min_e_cos >= 0.99999, f"T4 FP16 drift: z_cos={min_z_cos}, e_cos={min_e_cos}"
    print(f"[PASS] forced-T4-FP16 recipe parity vs FP32: attn_fp32={d2_meta['recipe']['attn_fp32']}, min_z_cos={min_z_cos:.7f}, min_e_cos={min_e_cos:.7f}, max_z_diff={max_z_diff:.5f}")

    # 2. Blend logits: forced-zero identity + norm-matched w_d2=0.50
    rng = np.random.default_rng(123)
    z_prod = {m: rng.normal(0.0, 2.0, 10226).astype(np.float32) for m in spectra_by_mid}
    z_zero, m_zero = blend_pc_runner_logits(z_prod, z_d2, w_d2=0.0)
    assert m_zero["scale"] == 1.0
    for m in z_prod:
        assert np.array_equal(z_zero[m], z_prod[m])
    z_blend, m_blend = blend_pc_runner_logits(z_prod, z_d2, w_d2=0.50)
    assert 0.55 <= m_blend["scale"] <= 1.05 and m_blend["n_blended"] == 6
    print(f"[PASS] real DreamsFP-D2 compute + blend: {d2_meta} | {m_blend}")

    # 3. Round-trip NPZ save/load + real 2-seed DreamsNX Stage-1 Frozen Cell 40 hook
    with tempfile.TemporaryDirectory() as td:
        emb_npz = Path(td) / "pc_d2_emb.npz"
        smeta = save_emb_npz(emb_d2, emb_npz)
        loaded = load_emb_npz(emb_npz)
        assert set(loaded.keys()) == set(emb_d2.keys())
        for m in emb_d2:
            assert np.allclose(loaded[m], emb_d2[m].astype(np.float32), atol=1e-3)

        # Build synthetic PC & BASE mimicking Frozen Cell 34 + Cell 39
        cand_keys = [chem.score_key(s) or f"K_{j}" for j, s in enumerate(cand_pool)]
        pc_map = {}
        base_map = {}
        for i, mid in enumerate(sorted(spectra_by_mid.keys())):
            # Unique keys
            u_s, u_k = [], []
            seen = set()
            for s, k in zip(cand_pool, cand_keys):
                if k not in seen:
                    seen.add(k)
                    u_s.append(s)
                    u_k.append(k)
            n_u = len(u_s)
            zf_vals = np.linspace(3.0, -1.0, n_u)
            pop_vals = np.linspace(6.0, 0.0, n_u) if i != 2 else np.zeros(n_u)  # MOL_2 tests keep_rel150_r1!
            sc_vals = zf_vals + 0.15 * pop_vals
            raw_vals = np.linspace(1500.0, 900.0, n_u)
            pe = {
                k: dict(smiles=s, raw_fz=float(rv), S=float(sv), pop=float(pv), zf=float(zv))
                for s, k, rv, sv, pv, zv in zip(u_s, u_k, raw_vals, sc_vals, pop_vals, zf_vals)
            }
            pc_map[mid] = dict(
                pc=u_s[:25],
                pc_keys=u_k[:25],
                pc_fz=[float(x) for x in sc_vals[:25]],
                ext_pc=u_s[25:],
                ext_pc_keys=u_k[25:],
                ext_pc_fz=[float(x) for x in sc_vals[25:]],
                fz_top=float(raw_vals[0]),
                best_pool_fz=1200.0,  # MOL_2 has orig_rel=300 > 150 & pop=0 < 5 -> R1 MUST BE PROTECTED!
                S=float(sc_vals[0]),
                top_pop=float(pop_vals[0]),
                promotion_evidence=pe,
            )
            # MOL_0 is Class-1 lib_max=0.95 -> MUST STAY 100% UNTOUCHED!
            base_map[mid] = ([u_s[0]], [u_k[0]], 0.95 if i == 0 else 0.40)

        # (a1) Forced-zero full-dict no-op (`alpha=0.0`, `strip_ext_fields=False`) -> full pc_map identical!
        pc_zero_keep = copy.deepcopy(pc_map)
        rec_zk = apply_wave10_pubchem_dnx(
            pc_zero_keep, base_map, emb_npz, [DNX_42, DNX_1337], POOL_BITS, V4CODE,
            alpha=0.0, strip_ext_fields=False,
            expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256],
        )
        assert rec_zk["status"] == "zero_noop" and rec_zk["bit_exact_ranking_noop"] is True
        assert pc_zero_keep == pc_map, "alpha=0 with strip_ext_fields=False mutated pc_map!"

        # (a2) Forced-zero ranking no-op (`alpha=0.0`, `strip_ext_fields=True`) -> exact ranking state + ext stripped!
        pc_zero = copy.deepcopy(pc_map)
        rec_z = apply_wave10_pubchem_dnx(
            pc_zero, base_map, emb_npz, [DNX_42, DNX_1337], POOL_BITS, V4CODE,
            alpha=0.0, strip_ext_fields=True,
            expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256],
        )
        assert rec_z["status"] == "zero_noop" and rec_z["bit_exact_ranking_noop"] is True
        assert "ext_pc" not in pc_zero["MOL_1"]

        # (b) Real apply (`alpha=0.35`, `keep_rel150_r1=True`)
        pc_live = copy.deepcopy(pc_map)
        mol0_before = copy.deepcopy(pc_live["MOL_0"]["pc_keys"])
        mol2_r1_before = pc_live["MOL_2"]["pc_keys"][0]
        rec_l = apply_wave10_pubchem_dnx(
            pc_live, base_map, emb_npz, [DNX_42, DNX_1337], POOL_BITS, V4CODE,
            alpha=0.35, keep_rel150_r1=True,
            expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256],
        )
        assert rec_l["status"] == "applied"
        assert rec_l["n_errors"] == 0
        assert rec_l["n_lib_skipped"] == 1
        assert rec_l["n_applied"] == 5
        assert rec_l["n_changed_top25"] >= 1
        assert pc_live["MOL_0"]["pc_keys"] == mol0_before, "Class-1 lib_max>=0.90 mutated!"
        assert pc_live["MOL_2"]["pc_keys"][0] == mol2_r1_before, "keep_rel150_r1 failed to protect MOL_2 R1!"
        for mid, p in pc_live.items():
            assert len(p["pc"]) == len(p["pc_keys"]) == len(p["pc_fz"]) <= 25
            assert all(np.isfinite(p["pc_fz"]))
            assert p["pc_keys"][0] in p["promotion_evidence"]
            assert p["promotion_evidence"][p["pc_keys"][0]]["smiles"] == p["pc"][0]
            assert "ext_pc" not in p
        print(f"[PASS] real 2-seed DreamsNX Stage-1 apply: {rec_l}")


if __name__ == "__main__":
    test_variance_matched_invariants()
    test_end_to_end_real_models()
    print("ALL WAVE-10 SMOKE TESTS PASSED!")
