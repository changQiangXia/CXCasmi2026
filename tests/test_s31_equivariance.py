#!/usr/bin/env python3
"""Mandatory Hard Unit Test for S31-NativeSlateRerank-256:
  1. Strict fp32 permutation equivariance: max |f(pi(X)) - pi(f(X))| < 1e-6 (expect ~0.0)
  2. Strict fp64 permutation equivariance: max |f(pi(X)) - pi(f(X))| < 1e-10
  3. Deterministic repeat consistency: max |run1 - run2| < 1e-6
  4. Anti-S26 zero-match/zero-spectrum structural leak check:
     when no observed peaks match any candidate (all peak m/z shifted far outside window),
     every valid candidate receives IDENTICAL constant output (0.0 structural shortcut!).
  5. Forbidden tensor key audit check.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s20_xphys_model import compute_peak_physics_features_f64
from src.s20_xphys_physics import MAX_ATOMS, MAX_FRAGS, smiles_to_graph_and_cleavage, unpack_frag_masks
from src.s31_native_slate_model import S31NativeSlateRerank


def set_strict_fp32(seed: int = 20261208) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)


def make_synthetic_slate_batch(B: int = 4, K: int = 16, P: int = 48, device: str = "cuda"):
    rng = np.random.default_rng(12345)
    test_smis = [
        "COc1ccc2c(c1)oc(=O)c1ccccc21",
        "O=c1oc2cc(O)ccc2c2ccccc12",
        "CC1=CC(=O)Oc2cc(O)ccc21",
        "O=C(O)c1ccc(O)c(O)c1",
        "COc1cc(C=O)ccc1O",
        "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12",
        "CC(=O)Oc1ccccc1C(=O)O",
        "CN1CCC[C@H]1c1cccnc1",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "COc1ccc(CC(=O)O)cc1",
        "O=C(Nc1ccc(O)cc1)C",
        "CC(C)NCC(O)COc1cccc2ccccc12",
        "Cc1ccc(C(=O)O)cc1",
        "O=C1c2ccccc2C(=O)c2c(O)ccc(O)c21",
        "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    ]
    recs = [smiles_to_graph_and_cleavage(s, MAX_ATOMS, MAX_FRAGS) for s in test_smis]
    A_max = max(r["n_atoms"] for r in recs)
    E_max = max(r["n_edges"] for r in recs)
    F_max = max(r["n_frags"] for r in recs)

    atom_cat = np.zeros((B, K, A_max, 8), dtype=np.int64)
    atom_num = np.zeros((B, K, A_max, 2), dtype=np.float32)
    a_valid = np.zeros((B, K, A_max), dtype=bool)
    edge_src = np.zeros((B, K, E_max), dtype=np.int64)
    edge_dst = np.zeros((B, K, E_max), dtype=np.int64)
    edge_cat = np.zeros((B, K, E_max, 3), dtype=np.int64)
    edge_cost = np.zeros((B, K, E_max), dtype=np.float32)
    edge_valid = np.zeros((B, K, E_max), dtype=bool)
    m_ret = np.zeros((B, K, F_max, A_max), dtype=np.float32)
    f_mass = np.zeros((B, K, F_max), dtype=np.float64)
    f_cost = np.zeros((B, K, F_max), dtype=np.float32)
    f_depth = np.zeros((B, K, F_max), dtype=np.int64)
    f_valid = np.zeros((B, K, F_max), dtype=bool)
    cand_valid = np.zeros((B, K), dtype=bool)

    pk_mz = np.zeros((B, P), dtype=np.float64)
    pk_it = np.zeros((B, P), dtype=np.float32)
    pk_prec = np.zeros((B, P), dtype=np.float64)
    pk_aid = np.ones((B, P), dtype=np.int64)
    pk_pol = np.ones((B, P), dtype=np.int64)
    pk_spec_id = np.zeros((B, P), dtype=np.int64)
    pk_meta = np.zeros((B, P, 6), dtype=np.float32)
    pk_feat = np.zeros((B, P, 57), dtype=np.float32)
    pk_valid = np.zeros((B, P), dtype=bool)

    for b in range(B):
        k_use = K - (b % 3)
        cand_valid[b, :k_use] = True
        for c in range(k_use):
            r = recs[(b * 3 + c) % len(recs)]
            na, ne, nf = r["n_atoms"], r["n_edges"], r["n_frags"]
            atom_cat[b, c, :na] = r["atom_cat"]
            atom_num[b, c, :na] = r["atom_num"]
            a_valid[b, c, :na] = True
            edge_src[b, c, :ne] = r["edge_src"]
            edge_dst[b, c, :ne] = r["edge_dst"]
            edge_cat[b, c, :ne] = r["edge_cat"]
            edge_cost[b, c, :ne] = r["edge_cost"]
            edge_valid[b, c, :ne] = True
            m_ret[b, c, :nf, :na] = unpack_frag_masks(r["frag_lo"], r["frag_hi"], na)
            f_mass[b, c, :nf] = r["frag_mass"]
            f_cost[b, c, :nf] = r["frag_cost"]
            f_depth[b, c, :nf] = r["frag_depth"]
            f_valid[b, c, :nf] = True

        # Generate realistic peaks from candidate 0's fragments
        r0 = recs[(b * 3) % len(recs)]
        mzs = np.clip(r0["frag_mass"][1 : min(r0["n_frags"], P // 2 + 1)] + 1.00727645, 45.0, 900.0)
        Lp = len(mzs)
        pk_mz[b, :Lp] = mzs
        pk_it[b, :Lp] = rng.uniform(0.05, 1.0, size=Lp).astype(np.float32)
        pk_prec[b, :Lp] = r0["tot_mass"] + 1.00727645
        pk_valid[b, :Lp] = True
        pk_meta[b, :Lp, 0] = 0.35
        pk_meta[b, :Lp, 3] = 1.0
        pk_feat[b, :Lp] = compute_peak_physics_features_f64(pk_mz[b, :Lp], pk_it[b, :Lp], pk_prec[b, :Lp])

    sbatch = {
        "pk_mz": torch.tensor(pk_mz, device=device),
        "pk_it": torch.tensor(pk_it, device=device),
        "pk_prec": torch.tensor(pk_prec, device=device),
        "pk_aid": torch.tensor(pk_aid, device=device),
        "pk_pol": torch.tensor(pk_pol, device=device),
        "pk_spec_id": torch.tensor(pk_spec_id, device=device),
        "pk_meta": torch.tensor(pk_meta, device=device),
        "pk_feat": torch.tensor(pk_feat, device=device),
        "pk_valid": torch.tensor(pk_valid, device=device),
    }
    gbatch_bk = {
        "atom_cat": torch.tensor(atom_cat, device=device),
        "atom_num": torch.tensor(atom_num, device=device),
        "a_valid": torch.tensor(a_valid, device=device),
        "edge_src": torch.tensor(edge_src, device=device),
        "edge_dst": torch.tensor(edge_dst, device=device),
        "edge_cat": torch.tensor(edge_cat, device=device),
        "edge_cost": torch.tensor(edge_cost, device=device),
        "edge_valid": torch.tensor(edge_valid, device=device),
        "m_ret": torch.tensor(m_ret, device=device),
        "f_mass": torch.tensor(f_mass, device=device),
        "f_cost": torch.tensor(f_cost, device=device),
        "f_depth": torch.tensor(f_depth, device=device),
        "f_valid": torch.tensor(f_valid, device=device),
    }
    return sbatch, gbatch_bk, torch.tensor(cand_valid, device=device)


def permute_batch(gbatch_bk: dict[str, torch.Tensor], cand_valid: torch.Tensor, perm: torch.Tensor):
    g_p = {k: v[:, perm] for k, v in gbatch_bk.items()}
    cv_p = cand_valid[:, perm]
    return g_p, cv_p


@torch.inference_mode()
def main() -> None:
    set_strict_fp32(20261208)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = S31NativeSlateRerank(d=256, n_heads=8, dropout=0.10).to(device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[S31 UnitTest] device={device} | n_params={n_params:,}")

    sbatch, gbatch, cv = make_synthetic_slate_batch(B=4, K=16, P=48, device=device)

    # 1. Deterministic repeat check
    out1 = model(sbatch, gbatch, cv)["logits"]
    out2 = model(sbatch, gbatch, cv)["logits"]
    rep_err = float((out1 - out2).abs().max().item())
    print(f"  [1] repeat_err_fp32 = {rep_err:.3e}")
    assert rep_err < 1e-6, f"Repeat determinism failed: {rep_err}"

    # 2. Strict fp32 permutation equivariance over 10 random permutations
    rng = np.random.default_rng(777)
    max_fp32_err = 0.0
    for _ in range(10):
        perm = torch.tensor(rng.permutation(cv.shape[1]), device=device, dtype=torch.long)
        g_p, cv_p = permute_batch(gbatch, cv, perm)
        out_p = model(sbatch, g_p, cv_p)["logits"]
        expected = out1[:, perm]
        err = float((out_p[cv_p] - expected[cv_p]).abs().max().item())
        max_fp32_err = max(max_fp32_err, err)
    print(f"  [2] perm_equiv_fp32 (10 perms) = {max_fp32_err:.3e}")
    assert max_fp32_err < 1e-6, f"fp32 equivariance FAILED: {max_fp32_err}"

    # 3. Strict fp64 permutation equivariance on DiagnosticContrastSlateHead (cross-candidate head in full fp64!)
    head64 = S31NativeSlateRerank(d=256, n_heads=8, dropout=0.10).slate_head.to(device=device, dtype=torch.float64)
    head64.eval()
    B_t, K_t = cv.shape
    A_t = gbatch["atom_cat"].shape[2]
    P_t = sbatch["pk_mz"].shape[1]
    h_pk_64 = torch.randn((B_t, P_t, 256), device=device, dtype=torch.float64)
    h_atom_64 = torch.randn((B_t, K_t, A_t, 256), device=device, dtype=torch.float64)
    out64, _ = head64(
        h_pk_64, sbatch["pk_mz"], sbatch["pk_it"].double(), sbatch["pk_prec"],
        sbatch["pk_aid"], sbatch["pk_pol"], sbatch["pk_valid"],
        h_atom_64, gbatch["atom_cat"][:, :, :, 0].long(), gbatch["a_valid"],
        gbatch["m_ret"], gbatch["f_mass"], gbatch["f_cost"], gbatch["f_depth"], gbatch["f_valid"],
        cv,
    )
    max_fp64_err = 0.0
    for _ in range(5):
        perm = torch.tensor(rng.permutation(cv.shape[1]), device=device, dtype=torch.long)
        g_p, cv_p = permute_batch(gbatch, cv, perm)
        out_p, _ = head64(
            h_pk_64, sbatch["pk_mz"], sbatch["pk_it"].double(), sbatch["pk_prec"],
            sbatch["pk_aid"], sbatch["pk_pol"], sbatch["pk_valid"],
            h_atom_64[:, perm], g_p["atom_cat"][:, :, :, 0].long(), g_p["a_valid"],
            g_p["m_ret"], g_p["f_mass"], g_p["f_cost"], g_p["f_depth"], g_p["f_valid"],
            cv_p,
        )
        expected = out64[:, perm]
        err = float((out_p[cv_p] - expected[cv_p]).abs().max().item())
        max_fp64_err = max(max_fp64_err, err)
    print(f"  [3] perm_equiv_fp64 (5 perms) = {max_fp64_err:.3e}")
    assert max_fp64_err < 1e-10, f"fp64 equivariance FAILED: {max_fp64_err}"

    # 4. Zero-match Anti-S26 structural leak check:
    # Shift all peak m/z & precursor to 5000+ Da so ZERO fragments physically match any candidate!
    sb_nomatch = dict(sbatch)
    sb_nomatch["pk_mz"] = sbatch["pk_mz"] + 5000.0
    sb_nomatch["pk_prec"] = sbatch["pk_prec"] + 5500.0
    out_nm = model(sb_nomatch, gbatch, cv)["logits"]
    max_spread = 0.0
    for b in range(cv.shape[0]):
        vals = out_nm[b, cv[b]]
        max_spread = max(max_spread, float((vals.max() - vals.min()).item()))
    print(f"  [4] zero_match_structural_leak_spread = {max_spread:.3e}")
    assert max_spread < 1e-6, f"STRUCTURE-ONLY LEAK DETECTED on unmatched spectrum: spread={max_spread}"

    # 5. Forbidden tensor key check
    try:
        model(sbatch, {**gbatch, "tanimoto": torch.zeros(1, device=device)}, cv)
        raise AssertionError("Forbidden key check did not raise!")
    except AssertionError as e:
        assert "ANTI-S26 VIOLATION" in str(e)
        print("  [5] forbidden_key_audit = PASS")

    print("[S31 UnitTest] ALL 5 HARD GATES PASSED!")


if __name__ == "__main__":
    main()
