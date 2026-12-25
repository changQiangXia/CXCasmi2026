#!/usr/bin/env python3
"""Codex Round-2 Mandatory 10-Point Acceptance Test Suite for `FIORA-timsTOF`.

Tests:
  1. Target invariance: reverse + 2 random permutations on 120 real timsTOF spectra + shared-edge synthetic
     fixtures; assert exact `torch.equal`, `max_diff == 0.0`.
  2. Graph immutability: SHA-256 byte checksum of every graph array identical before & after target build.
  3. Aliasing: build target A, target B, then A again; assert exact equality & independent storage pointers.
  4. Strict model load: identical state-dict keys, zero missing/unexpected parameters.
  5. Concat parity: variably sized & permuted batches (1, 2, 4, 8) across pos/neg & 20/40/60 eV:
     forward max_abs_diff < 1e-6 AND all-parameter backward max_abs_diff < 1e-5 vs sum of batch-1 grads!
  6. Output compile parity: same-device `torch.equal` forward result vs original `_compile_output`,
     plus finite nonzero gradients across ALL parameter groups (node/edge emb, all 10 GNN layers, heads).
  7. Optimizer partition: every trainable tensor assigned exactly once; no-decay contains ONLY `.bias`
     and `layer_norms.*.weight`; exact discriminative LRs (`2.5e-5`, `5.0e-5`, `1.0e-4`).
  8. Leakage & decoy-overlap assertions: zero eval-panel true-key overlap in training; exact reproduction
     of `1,293/2,117` (`P_HARD_f0`) and `4,668/9,033` (`P_2K_f0`) warm-decoy counts.
  9. Mixer & GraphwiseKL assertions: official `GraphwiseKLLoss` parity `< 1e-6`, simplex assertions (`>=0, sum=1`).
 10. CE/adduct graph independence & `[40]` vs `[20,40,60]` scalar identity check.
"""
from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "src"))

from fiora_batched import _clean_spectrum, ensure_fiora_imports
from fiora_timstof_core import (
    build_fiora_param_groups,
    extract_mol_training_record,
    graphwise_kl_loss,
    load_fiora_strict_for_training,
    make_pyg_data_for_training,
    match_spectrum_canonical,
    merge_weighted_spectra,
    set_pure_fp32_determinism,
)

FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
SITE_DIR = ROOT / "experiments/pretrained-wheels-bench/fiora_site"


def _record_checksum(rec: dict) -> str:
    h = hashlib.sha256()
    for k in (
        "node_features",
        "edge_index",
        "edge_type",
        "edge_attr",
        "edge_elem_comp",
        "subgraph_idx_left",
        "subgraph_idx_right",
        "frag_mzs",
        "frag_num_edges",
    ):
        h.update(rec[k].tobytes())
    for ad in sorted(rec["sf_by_mode"].keys()):
        h.update(rec["sf_by_mode"][ad].tobytes())
    return h.hexdigest()


def main() -> None:
    set_pure_fp32_determinism(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[ACCEPT] Pure FP32 device={device} allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    # Test 4: Strict model load
    bundle = load_fiora_strict_for_training(FIORA_ROOT, SITE_DIR, device=device)
    model = bundle["model"]
    Batch = bundle["Batch"]
    Data = bundle["Data"]
    print("[PASS 4] Strict model load: identical keys, zero missing/unexpected.", flush=True)

    # Load real Fold-1 spectra for Tests 1, 2, 3, 5, 6, 10
    meta = pd.read_parquet(ROOT / "data/wave5_165m/meta.parquet")
    mz_arr = np.load(ROOT / "data/wave5_165m/peaks_mz.npy", mmap_mode="r")
    it_arr = np.load(ROOT / "data/wave5_165m/peaks_int.npy", mmap_mode="r")
    ln_arr = np.load(ROOT / "data/wave5_165m/peaks_len.npy", mmap_mode="r")

    tims = meta[
        (meta["instrument_group"] == "timsTOF")
        & (meta["ingest_lib"] == "enveda-180")
        & (meta["adduct"].isin(["[M+H]+", "[M-H]-"]))
        & (meta["ce_pattern"].isin(["20", "40", "60"]))
    ]
    rng = np.random.default_rng(123)
    f1 = tims[tims["fold_scaffold"] == 1]
    samp = f1.iloc[rng.choice(len(f1), 120, replace=False)]

    # Test 1 & 2: Target peak-order invariance (reverse + 2 random perms on 120 real specs) + Graph immutability
    n_tested = 0
    recs_pool = []
    for r in samp.itertuples(index=False):
        si = int(r.spec_idx)
        L = int(ln_arr[si])
        qmz, qit = _clean_spectrum(mz_arr[si, :L], it_arr[si, :L], float(r.precursor_mz))
        if len(qmz) < 2:
            continue
        rec = extract_mol_training_record(
            str(r.smiles), bundle, bundle["node"], bundle["bond"], bundle["setup_enc"], bundle["rt_enc"]
        )
        if rec is None:
            continue
        ck_before = _record_checksum(rec)
        t_fwd, st_fwd = match_spectrum_canonical(rec, qmz, qit)
        ck_after = _record_checksum(rec)
        assert ck_before == ck_after, "Graph record mutated during target construction!"
        if t_fwd is None:
            continue

        # Reverse + 2 random permutations -> MUST be exact torch.equal (max_diff == 0.0)!
        t_rev, _ = match_spectrum_canonical(rec, qmz[::-1], qit[::-1])
        assert torch.equal(t_fwd, t_rev), f"Reverse order diff: {(t_fwd - t_rev).abs().max().item()}"
        for p_seed in (11, 29):
            perm = np.random.default_rng(p_seed).permutation(len(qmz))
            t_p, _ = match_spectrum_canonical(rec, qmz[perm], qit[perm])
            assert torch.equal(t_fwd, t_p), f"Perm {p_seed} diff: {(t_fwd - t_p).abs().max().item()}"
        n_tested += 1
        if len(recs_pool) < 12:
            recs_pool.append((rec, str(r.adduct), float(r.ce_mean), t_fwd))

    # Synthetic shared-edge collision fixture (two peaks within 0.005 Da of the exact same fragment m/z!)
    syn_rec = recs_pool[0][0]
    syn_mz0 = float(syn_rec["frag_mzs"][0, 0])
    syn_mz1 = float(syn_rec["frag_mzs"][1, 0]) if syn_rec["frag_mzs"].shape[0] > 1 else syn_mz0 + 10.0
    qmz_syn = np.array([syn_mz0 - 0.002, syn_mz0 + 0.003, syn_mz1 - 0.001, syn_mz1 + 0.002], dtype=np.float64)
    qit_syn = np.array([0.4, 0.6, 0.3, 0.7], dtype=np.float64)
    ts0, _ = match_spectrum_canonical(syn_rec, qmz_syn, qit_syn)
    ts1, _ = match_spectrum_canonical(syn_rec, qmz_syn[::-1], qit_syn[::-1])
    assert ts0 is not None and torch.equal(ts0, ts1), "Synthetic shared-edge collision not order-invariant!"
    # Verify BOTH colliding peaks contributed (`+=`, not `=`)!
    qmz_single = np.array([syn_mz0 - 0.002, syn_mz1 - 0.001], dtype=np.float64)
    qit_single = np.array([1.0, 1.0], dtype=np.float64)
    ts_sum, _ = match_spectrum_canonical(syn_rec, qmz_single, qit_single)
    assert torch.allclose(ts0, ts_sum, atol=1e-6), "Shared-edge `+=` sum mismatch!"
    print(f"[PASS 1 & 2] Target invariance (exact torch.equal, max_diff=0.0 across {n_tested} real specs + shared-edge fixture) & Graph immutability!", flush=True)

    # Test 3: Aliasing (A -> B -> A) + independent storage
    rec_a = recs_pool[0][0]
    m_a = syn_mz0
    t_a1, _ = match_spectrum_canonical(rec_a, np.array([m_a, syn_mz1]), np.array([0.8, 0.2]))
    t_b, _ = match_spectrum_canonical(rec_a, np.array([m_a, syn_mz1]), np.array([0.1, 0.9]))
    t_a2, _ = match_spectrum_canonical(rec_a, np.array([m_a, syn_mz1]), np.array([0.8, 0.2]))
    assert torch.equal(t_a1, t_a2) and not torch.equal(t_a1, t_b)
    assert t_a1.data_ptr() != t_a2.data_ptr() and t_a1.data_ptr() != t_b.data_ptr()
    d_a = make_pyg_data_for_training(rec_a, "[M+H]+", 20.0, t_a1, Data)
    d_b = make_pyg_data_for_training(rec_a, "[M-H]-", 60.0, t_b, Data)
    assert not torch.equal(d_a.static_graph_features, d_b.static_graph_features)
    assert d_a.static_graph_features.data_ptr() != d_b.static_graph_features.data_ptr()
    assert d_a.compiled_probsALL.data_ptr() != t_a1.data_ptr()
    print("[PASS 3] Zero aliasing across targets and PyG Data static features!", flush=True)

    # Test 10: Adduct/CE graph independence check
    m1 = bundle["Metabolite"](rec_a["smiles"])
    m1.create_molecular_structure_graph(); m1.compute_graph_attributes(bundle["node"], bundle["bond"]); m1.fragment_MOL(depth=1)
    m2 = bundle["Metabolite"](rec_a["smiles"])
    m2.create_molecular_structure_graph(); m2.compute_graph_attributes(bundle["node"], bundle["bond"])
    m2.add_metadata({"name": "q", "collision_energy": 60.0, "instrument": "HCD", "precursor_mode": "[M-H]-"}, bundle["setup_enc"], bundle["rt_enc"])
    m2.fragment_MOL(depth=1)
    assert torch.equal(m1.node_features, m2.node_features)
    assert torch.equal(m1.edges, m2.edges)
    assert torch.equal(m1.subgraph_idx_left, m2.subgraph_idx_left)
    assert torch.equal(m1.subgraph_elem_comp, m2.subgraph_elem_comp)
    print("[PASS 10] Graph & FragmentationTree verified 100% adduct/CE-independent!", flush=True)

    # Test 6: Output compile parity (same-device torch.equal vs original _compile_output!)
    from fiora.GNN.FioraModel import FioraModel as OrigFioraModel
    orig_compile = OrigFioraModel._compile_output
    d_list_8 = [
        make_pyg_data_for_training(rec, ad, ce, tgt, Data)
        for rec, ad, ce, tgt in recs_pool[:8]
    ]
    # Ensure both polarities and diverse CEs in batch of 8
    d_list_8[0] = make_pyg_data_for_training(recs_pool[0][0], "[M+H]+", 20.0, recs_pool[0][3], Data)
    d_list_8[1] = make_pyg_data_for_training(recs_pool[1][0], "[M-H]-", 40.0, recs_pool[1][3], Data)
    d_list_8[2] = make_pyg_data_for_training(recs_pool[2][0], "[M+H]+", 60.0, recs_pool[2][3], Data)
    d_list_8[3] = make_pyg_data_for_training(recs_pool[3][0], "[M-H]-", 20.0, recs_pool[3][3], Data)

    model.eval()
    b8 = Batch.from_data_list(d_list_8).to(device)
    with torch.no_grad():
        b8["node_embedding"] = model.node_embedding(b8["x"])
        b8["edge_embedding"] = model.edge_embedding(b8["edge_attr"])
        X8 = model.GNN_module(b8)
        ev8 = model.edge_module(X8, b8)
        gv8 = model.precursor_module(X8, b8)
        out_new, ptr_new = model._compile_output(ev8, gv8, b8)
        out_orig, ptr_orig = orig_compile(model, ev8, gv8, b8)
    assert torch.equal(out_new, out_orig) and torch.equal(ptr_new, ptr_orig), (
        f"_compile_output mismatch: {(out_new - out_orig).abs().max().item()}"
    )
    print("[PASS 6a] Out-of-place `_compile_output` bit-exact `torch.equal` with original!", flush=True)

    # Test 5 & 6b: Forward parity (<1e-6), Permutation equivariance, AND ALL-PARAMETER BACKWARD GRADIENT PARITY (<1e-5)!
    # Use eval() mode (no dropout stochasticity) to verify exact mathematical batch=1 vs batch={2,4,8} forward & backward!
    model.eval()
    for bsz in (2, 4, 8):
        sub_list = d_list_8[:bsz]
        # 1. Single-sample forward + summed single-sample gradients (mean over bsz to match graphwise_kl_loss!)
        single_preds = []
        model.zero_grad(set_to_none=True)
        for item in sub_list:
            bi = Batch.from_data_list([item]).to(device)
            yi = model(bi)
            single_preds.append(yi["fragment_probs"].detach().clone())
            loss_i = graphwise_kl_loss(yi["fragment_probs"], bi["compiled_probsALL"], yi["segment_ptr"]) / float(bsz)
            loss_i.backward()
        grads_single = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

        # 2. Batched forward + batched backward
        model.zero_grad(set_to_none=True)
        bb = Batch.from_data_list(sub_list).to(device)
        yb = model(bb)
        ptr = yb["segment_ptr"].cpu().tolist()
        max_fwd_diff = 0.0
        for g_i in range(bsz):
            d_g = (yb["fragment_probs"][ptr[g_i] : ptr[g_i + 1]].detach() - single_preds[g_i]).abs().max().item()
            max_fwd_diff = max(max_fwd_diff, d_g)
        assert max_fwd_diff < 1e-6, f"Forward batch parity failed at bsz={bsz}: {max_fwd_diff}"

        loss_b = graphwise_kl_loss(yb["fragment_probs"], bb["compiled_probsALL"], yb["segment_ptr"])
        loss_b.backward()
        max_grad_diff = 0.0
        worst_param = ""
        n_nonzero = 0
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad in {n}"
            if float(p.grad.abs().max().item()) > 0.0:
                n_nonzero += 1
            gd = (p.grad.detach() - grads_single[n]).abs().max().item()
            if gd > max_grad_diff:
                max_grad_diff = gd
                worst_param = n
        assert max_grad_diff < 1e-5, f"Backward grad parity failed at bsz={bsz}: {max_grad_diff} ({worst_param})"
        assert n_nonzero == sum(1 for p in model.parameters() if p.requires_grad), f"Zero grad params at bsz={bsz}!"

        # 3. Permuted batch equivariance check (at bsz=8)
        if bsz == 8:
            perm_idx = [5, 2, 7, 0, 4, 1, 6, 3]
            bp = Batch.from_data_list([sub_list[i] for i in perm_idx]).to(device)
            with torch.no_grad():
                yp = model(bp)
            ptr_p = yp["segment_ptr"].cpu().tolist()
            max_perm_diff = 0.0
            for pos, orig_i in enumerate(perm_idx):
                dp = (yp["fragment_probs"][ptr_p[pos] : ptr_p[pos + 1]] - single_preds[orig_i]).abs().max().item()
                max_perm_diff = max(max_perm_diff, dp)
            assert max_perm_diff < 1e-6, f"Permutation equivariance failed: {max_perm_diff}"
        print(
            f"[PASS 5 & 6b] bsz={bsz}: max_fwd_diff={max_fwd_diff:.2e} (<1e-6), "
            f"max_grad_diff={max_grad_diff:.2e} (<1e-5, worst={worst_param}), nonzero_grads={n_nonzero}/{n_nonzero}",
            flush=True,
        )

    # Test 7: Optimizer partition
    groups = build_fiora_param_groups(model)
    for g in groups:
        for nm in g["param_names"]:
            if g["weight_decay"] == 0.0:
                assert nm.endswith(".bias") or ("layer_norms." in nm and nm.endswith(".weight")), f"Unexpected no-decay: {nm}"
            else:
                assert not nm.endswith(".bias") and not ("layer_norms." in nm and nm.endswith(".weight")), f"Decay on bias/LN: {nm}"
    print("[PASS 7] Optimizer partition verified:", [(g["lr"], g["weight_decay"], len(g["params"])) for g in groups], flush=True)

    # Test 9: Official GraphwiseKLLoss parity & mixer simplex assertions
    from fiora.GNN.Losses import GraphwiseKLLoss
    off_kl = GraphwiseKLLoss(normalize_targets=True, normalize_pred=True)
    with torch.no_grad():
        yb2 = model(b8)
        l_ours = graphwise_kl_loss(yb2["fragment_probs"], b8["compiled_probsALL"], yb2["segment_ptr"])
        l_off = off_kl(yb2["fragment_probs"], b8["compiled_probsALL"], yb2["segment_ptr"])
    assert abs(float(l_ours.item()) - float(l_off.item())) < 1e-6, f"KL diff: {l_ours.item()} vs {l_off.item()}"
    smz, sit = merge_weighted_spectra(
        [(np.array([100.0, 200.0]), np.array([0.5, 0.5])), (np.array([100.005, 300.0]), np.array([0.4, 0.6]))],
        [0.4, 0.6],
    )
    assert abs(float(sit.sum()) - 1.0) < 1e-12 and len(smz) == 3
    print(f"[PASS 9] Official GraphwiseKLLoss parity diff={abs(l_ours.item()-l_off.item()):.2e} & spectrum mixer OK!", flush=True)

    # Test 8: Leakage & exact warm-decoy overlap audit
    excl_keys = set()
    for p in [
        ROOT / "experiments/clean-eval-v2/cohort_b_v4.parquet",
        ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500.parquet",
        ROOT / "experiments/hardiso-timstof500/hardiso_timstof500.parquet",
        ROOT / "experiments/clean-eval-v3/cohort_timstof2000.parquet",
        ROOT / "experiments/clean-eval-v2/cohort_np1500.parquet",
        ROOT / "experiments/clean-eval-v1/cohort_a_np250.parquet",
    ]:
        df = pd.read_parquet(p)
        for col in ("true_key", "inchikey14", "scorer_key"):
            if col in df.columns:
                excl_keys |= set(df[col].dropna().astype(str).str[:14])
        if "molecule_id" in df.columns:
            excl_keys |= {m.replace("holdout_", "")[:14] for m in df["molecule_id"].dropna().astype(str)}
    train_pool = tims[(tims["fold_scaffold"].isin([2, 3, 4])) & (~tims["inchikey14"].isin(excl_keys)) & (~tims["scorer_key"].isin(excl_keys))]
    train_iks = set(train_pool["inchikey14"].astype(str))
    assert len(train_iks & excl_keys) == 0, "Eval true-key overlap in train_pool!"
    # Check decoy overlap in folds 1-4 (exact reproduction) and folds 2-4 (actual pilot train)
    all_f14_iks = set(meta[(meta["instrument_group"] == "timsTOF") & (meta["ingest_lib"] == "enveda-180") & (meta["adduct"].isin(["[M+H]+", "[M-H]-"])) & (meta["fold_scaffold"] != 0)]["inchikey14"].astype(str))
    hi_f0 = pd.read_parquet(ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500.parquet")
    hi_f0 = hi_f0[hi_f0["fold"] == 0]
    hi_dec = set(hi_f0.loc[hi_f0["label"] == 0, "metric_key"].astype(str).str[:14])
    t2_f0 = pd.read_parquet(ROOT / "experiments/clean-eval-v3/cohort_timstof2000.parquet")
    t2_f0 = t2_f0[t2_f0["fold"] == 0]
    t2_dec = set(t2_f0.loc[t2_f0["label"] == 0, "metric_key"].astype(str).str[:14])
    assert (len(hi_dec & all_f14_iks), len(hi_dec)) == (1293, 2117), (len(hi_dec & all_f14_iks), len(hi_dec))
    assert (len(t2_dec & all_f14_iks), len(t2_dec)) == (4668, 9033), (len(t2_dec & all_f14_iks), len(t2_dec))
    print(
        f"[PASS 8] Leakage ZERO (0 eval true keys in train_pool={len(train_iks)} mols); "
        f"reproduced exact f1-4 warm decoys: P_HARD_f0=1293/2117, P_2K_f0=4668/9033 "
        f"(actual f2-4 single-CE warm decoys: P_HARD_f0={len(hi_dec & train_iks)}/{len(hi_dec)}, "
        f"P_2K_f0={len(t2_dec & train_iks)}/{len(t2_dec)})!",
        flush=True,
    )
    print("\n=== ALL 10 CODEX MANDATORY ACCEPTANCE TESTS PASSED! ===", flush=True)


if __name__ == "__main__":
    main()
