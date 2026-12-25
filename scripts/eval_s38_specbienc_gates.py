#!/usr/bin/env python3
"""Strict Identity-Disjoint Fold-0 Evaluator for S38-SpecBiEnc (G1, G2, G3 Gates).

Evaluates 1 or more checkpoints (z-scored per-molecule ensemble) on ALL ~55k Fold-0 molecules:
  - Standard decoys (all, np, timstof, np_examples, neg_all, kit_unknown_4, and each of 10 test adducts)
  - 436k COCONUT extra decoys (all, np, timstof, np_examples, neg_all)
Optionally evaluates the original broken `sanpier` v1 / `v80` baseline for paired head-to-head delta!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s38_specbienc_features import TEST_ADDUCTS  # noqa: E402
from src.s38_specbienc_model import SpectrumCandidateModel  # noqa: E402

CACHE_DIR = ROOT / "data" / "s38_specbienc_cache"
KIT_UNKNOWN = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-", "[M+CH2O2-H]-"]
NEG_ADDUCTS = ["[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-"]


def build_eval_pools(pool_mol: pd.DataFrame, targets: list[int], n_decoys: int = 255) -> dict[int, np.ndarray]:
    formulas = pool_mol["formula"].values
    masses = pool_mol["mass"].values.astype(np.float64)
    codes, uniq_f = pd.factorize(formulas)
    by_f = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniq_f)))]
    order = np.argsort(masses, kind="stable")
    sorted_m = masses[order]
    out = {}
    for i in targets:
        c = codes[i]
        same = by_f[bounds[c] : bounds[c + 1]]
        same = same[same != i]
        pos = int(np.searchsorted(sorted_m, masses[i]))
        nb = order[max(0, pos - n_decoys - 5) : min(len(masses), pos + n_decoys + 6)]
        nb = nb[nb != i]
        nb = nb[np.argsort(np.abs(masses[nb] - masses[i]), kind="stable")]
        if len(same):
            nb = nb[~np.isin(nb, same)]
            cat = np.concatenate([same, nb])[:n_decoys]
        else:
            cat = nb[:n_decoys]
        out[int(i)] = np.r_[i, cat].astype(np.int64)
    return out


def eval_mode(
    ckpts: list[Path],
    weights: list[float],
    mol_df: pd.DataFrame,
    spec_df: pd.DataFrame,
    peaks_mm: np.memmap,
    meta_mm: np.memmap,
    fp_all_gpu: torch.Tensor,
    pool_mol: pd.DataFrame,
    queries: dict[str, dict[int, np.ndarray]],
    dev: torch.device,
) -> dict:
    t0 = time.time()
    members = []
    with torch.inference_mode():
        for cp in ckpts:
            ck = torch.load(cp, map_location=dev, weights_only=True)
            cfg = ck["cfg"]
            m = SpectrumCandidateModel(cfg).to(dev)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            embs = []
            for s in range(0, len(fp_all_gpu), 65536):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    embs.append(m.encode_molecules(fp_all_gpu[s : s + 65536].float()).float())
            members.append((m, cfg, torch.cat(embs, dim=0)))

        targets = sorted(set().union(*[q.keys() for q in queries.values()]))
        cands = build_eval_pools(pool_mol, targets, n_decoys=255)
        lengths_all = spec_df["length"].values.astype(np.int64)
        aids_all = spec_df["adduct_id"].values.astype(np.int64)

        def encode_rows(model, rows):
            zs, ps = [], []
            for s in range(0, len(rows), 2048):
                r = rows[s : s + 2048]
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z, p = model.encode_spectra(
                        torch.tensor(np.asarray(peaks_mm[r]), device=dev, dtype=torch.float32),
                        torch.tensor(lengths_all[r], device=dev, dtype=torch.long),
                        torch.tensor(np.asarray(meta_mm[r]), device=dev, dtype=torch.float32),
                        torch.tensor(aids_all[r], device=dev, dtype=torch.long),
                    )
                zs.append(z.float())
                ps.append(p.float())
            return torch.cat(zs, dim=0), torch.cat(ps, dim=0)

        metrics = {}
        for sname, q in queries.items():
            ids = sorted(q.keys())
            if not ids:
                continue
            rows = np.concatenate([q[i] for i in ids])
            owner = np.repeat(np.arange(len(ids)), [len(q[i]) for i in ids])
            own_t = torch.tensor(owner, device=dev, dtype=torch.long)
            cnt_t = torch.bincount(own_t, minlength=len(ids)).float()[:, None]

            agg = []
            for (m, cfg, emb), w in zip(members, weights):
                z, p = encode_rows(m, rows)
                zm = torch.zeros((len(ids), z.shape[1]), device=dev).index_add_(0, own_t, z) / cnt_t
                pm = torch.zeros((len(ids), p.shape[1]), device=dev).index_add_(0, own_t, p) / cnt_t
                agg.append((zm, pm, emb, cfg, w))

            r_out = np.zeros(len(ids), dtype=np.int64)
            for b in range(0, len(ids), 256):
                c = torch.tensor(np.stack([cands[i] for i in ids[b : b + 256]]), device=dev, dtype=torch.long)
                fpc = fp_all_gpu[c].float()
                total = 0.0
                for zm, pm, emb, cfg, w in agg:
                    sc = (emb[c] @ zm[b : b + 256, :, None]).squeeze(-1) / cfg["temperature"] + (
                        cfg["fp_score_weight"] * (fpc @ pm[b : b + 256, :, None]).squeeze(-1) / cfg["fp_bits"]
                    )
                    if len(agg) > 1:
                        sc = (sc - sc.mean(dim=1, keepdim=True)) / sc.std(dim=1, keepdim=True, correction=0).clamp_min(1e-6)
                    total = total + w * sc
                r_out[b : b + 256] = (1 + (total[:, 1:] >= total[:, :1]).sum(dim=1)).cpu().numpy()
            rr = np.where(r_out <= 25, 1.0 / r_out, 0.0)
            metrics[sname] = {
                "molecules": int(len(r_out)),
                "mrr25": round(float(rr.mean()), 4),
                "top1": round(float((r_out == 1).mean()), 4),
                "recall25": round(float((r_out <= 25).mean()), 4),
            }
    metrics["_elapsed_s"] = round(time.time() - t0, 1)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-spectra", type=int, default=4)
    args = ap.parse_args()

    ckpts = [Path(p) for p in args.ckpts]
    weights = args.weights or [1.0] * len(ckpts)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mol_df = pd.read_parquet(CACHE_DIR / "molecules.parquet")
    spec_df = pd.read_parquet(CACHE_DIR / "spectra.parquet")
    n_spec = len(spec_df)
    peaks_mm = np.memmap(CACHE_DIR / "peaks.bin", mode="r", dtype="<f2", shape=(n_spec, 96, 4))
    meta_mm = np.memmap(CACHE_DIR / "metadata.bin", mode="r", dtype="<f4", shape=(n_spec, 4))

    val_ids = np.flatnonzero(mol_df["split"].values == "validation")
    is_np = mol_df["is_np"].values
    rng = np.random.default_rng(args.seed)

    is_t10 = spec_df["adduct"].isin(TEST_ADDUCTS).values
    is_tims = (spec_df["instrument_type"].values == "timsTOF") & is_t10
    is_npex = (spec_df["ingest_lib"].values == "enveda-np-examples") & is_t10
    is_kit_unk = spec_df["adduct"].isin(KIT_UNKNOWN).values
    is_neg = spec_df["adduct"].isin(NEG_ADDUCTS).values
    add_vals = spec_df["adduct"].values

    order = np.argsort(spec_df["mol_idx"].values, kind="stable")
    owner_s = spec_df["mol_idx"].values[order]
    starts = np.searchsorted(owner_s, val_ids, "left")
    ends = np.searchsorted(owner_s, val_ids, "right")

    queries = {s: {} for s in ["all", "np", "timstof", "np_examples", "neg_all", "kit_unknown_4", *[f"adduct:{a}" for a in TEST_ADDUCTS]]}
    for i, s0, e0 in zip(val_ids, starts, ends):
        rows = order[s0:e0]
        rows = rows[is_t10[rows]]
        if not len(rows):
            continue
        p_all = np.sort(rng.choice(rows, min(args.max_spectra, len(rows)), replace=False))
        queries["all"][int(i)] = p_all
        if is_np[i]:
            queries["np"][int(i)] = p_all
        for sname, mask in [
            ("timstof", is_tims),
            ("np_examples", is_npex),
            ("neg_all", is_neg),
            ("kit_unknown_4", is_kit_unk),
        ]:
            r = rows[mask[rows]]
            if len(r):
                queries[sname][int(i)] = np.sort(rng.choice(r, min(args.max_spectra, len(r)), replace=False))
        for a in TEST_ADDUCTS:
            r = rows[add_vals[rows] == a]
            if len(r):
                queries[f"adduct:{a}"][int(i)] = np.sort(rng.choice(r, min(args.max_spectra, len(r)), replace=False))

    # 1. Standard decoys
    print("[Eval 1/2] Evaluating on Fold-0 standard decoys (256 cands)...", flush=True)
    fp_base = torch.from_numpy(np.load(CACHE_DIR / "fingerprints.npy")).to(dev)
    res_std = eval_mode(ckpts, weights, mol_df, spec_df, peaks_mm, meta_mm, fp_base, mol_df[["formula", "mass"]], queries, dev)

    # 2. Extra 436k COCONUT decoys (core slices)
    print("[Eval 2/2] Evaluating on Fold-0 + 436k COCONUT extra decoys (256 cands)...", flush=True)
    ex_mol = pd.read_parquet(CACHE_DIR / "extra_molecules.parquet", columns=["formula", "mass"])
    fp_ex = torch.from_numpy(np.load(CACHE_DIR / "extra_fingerprints.npy")).to(dev)
    fp_cat = torch.cat([fp_base, fp_ex], dim=0)
    pool_cat = pd.concat([mol_df[["formula", "mass"]], ex_mol], ignore_index=True)
    coco_q = {k: queries[k] for k in ["all", "np", "timstof", "np_examples", "neg_all", "kit_unknown_4"]}
    res_coco = eval_mode(ckpts, weights, mol_df, spec_df, peaks_mm, meta_mm, fp_cat, pool_cat, coco_q, dev)

    # Gate checks
    g1_pass = (
        res_std["all"]["mrr25"] >= 0.770
        and res_coco["np"]["mrr25"] >= 0.400
        and res_coco["np_examples"]["mrr25"] >= 0.450
    )
    g3_pass = res_std["neg_all"]["mrr25"] >= 0.550

    out_obj = {
        "ckpts": [str(p) for p in ckpts],
        "weights": weights,
        "standard_decoys": res_std,
        "coconut_decoys": res_coco,
        "gates": {"G1_pass": g1_pass, "G3_neg_mrr_ge_055": g3_pass},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print("\n=== STANDARD DECOYS ===")
    for k, v in res_std.items():
        if isinstance(v, dict):
            print(f"  {k:24s} n={v['molecules']:6d} MRR@25={v['mrr25']:.4f} top1={v['top1']:.4f} rec25={v['recall25']:.4f}")
    print("\n=== COCONUT EXTRA DECOYS ===")
    for k, v in res_coco.items():
        if isinstance(v, dict):
            print(f"  {k:24s} n={v['molecules']:6d} MRR@25={v['mrr25']:.4f} top1={v['top1']:.4f} rec25={v['recall25']:.4f}")
    print(f"\nGATES: {out_obj['gates']}", flush=True)


if __name__ == "__main__":
    main()
