#!/usr/bin/env python3
"""Strict Fold-0 OOF Evaluation on P0 1,328-mol Ruler + G4 Deep-Pool (Rank 26-100) Rescue Audit.

Strictly filters `p0_molecules.parquet` to `fold_identity == 0` (1,328 molecules) so Fold-0
S38-SpecBiEnc checkpoints are 100.0% out-of-fold (zero overlap with train connectivity keys).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.s38_specbienc_features import encode_metadata, encode_peaks, encode_structure  # noqa: E402
from src.s38_specbienc_model import SpectrumCandidateModel  # noqa: E402

P0_DIR = ROOT / "experiments" / "s37_p0_ruler"
DS_ROOT = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets"
STRUCT_FOLDS_PATH = (
    DS_ROOT
    / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
    / "casmi26-identity-disjoint-validation-folds"
    / "structures.parquet"
)


def compute_mrr25_top1(df: pd.DataFrame, score_col: str) -> dict:
    rrs = []
    t1s = []
    for _, grp in df.groupby("molecule_id", sort=False):
        y = grp["label"].values
        if y.sum() == 0:
            rrs.append(0.0)
            t1s.append(0.0)
            continue
        sc = grp[score_col].values.astype(np.float64)
        sc = np.where(np.isfinite(sc), sc, -1e18)
        ord_i = np.argsort(-sc, kind="stable")
        y_ord = y[ord_i]
        hits = np.flatnonzero(y_ord > 0)
        rk = int(hits[0]) + 1
        rrs.append(1.0 / rk if rk <= 25 else 0.0)
        t1s.append(1.0 if rk == 1 else 0.0)
    return {"n": len(rrs), "mrr25": round(float(np.mean(rrs)), 4), "top1": round(float(np.mean(t1s)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", nargs="*", type=float, default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = [Path(p) for p in args.ckpts]
    weights = args.weights or [1.0] * len(ckpts)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Identify strictly Fold-0 OOF molecules in P0 ruler
    st = pd.read_parquet(STRUCT_FOLDS_PATH, columns=["inchikey14", "scorer_key", "fold_identity"])
    fm = dict(zip(st["inchikey14"].astype(str), st["fold_identity"].astype(int)))
    fm2 = dict(zip(st["scorer_key"].astype(str), st["fold_identity"].astype(int)))
    p0_mols = pd.read_parquet(P0_DIR / "p0_molecules.parquet")
    p0_mols["fold_id"] = [fm.get(k, fm2.get(k, -1)) for k in p0_mols["ik14"].astype(str)]
    f0_mids = set(p0_mols.loc[p0_mols["fold_id"] == 0, "ik14"].astype(str))
    print(f"[P0-OOF] Strictly Fold-0 molecules: {len(f0_mids)} / {len(p0_mols)}", flush=True)

    s100 = pd.read_parquet(P0_DIR / "p0_top100_slates.parquet")
    s100 = s100[s100["molecule_id"].astype(str).isin(f0_mids)].reset_index(drop=True)
    sc8 = pd.read_parquet(P0_DIR / "p0_all8_scores.parquet")
    sc8 = sc8[sc8["molecule_id"].astype(str).isin(f0_mids)].reset_index(drop=True)
    q_specs = pickle.load(open(P0_DIR / "p0_query_spectra.pkl", "rb"))

    # 2. Precompute unique candidate 2048-bit FPs (stereo-stripped tautomer-canonical)
    uniq_smis = sorted(set(s100["smiles"].astype(str)) | set(sc8["smiles"].astype(str)))
    print(f"[P0-OOF] Fingerprinting {len(uniq_smis):,} unique P0 candidates...", flush=True)
    smi_to_fp = {}
    for smi in uniq_smis:
        try:
            smi_to_fp[smi] = encode_structure(smi, 2048)[-1]
        except Exception:
            smi_to_fp[smi] = None
    valid_smis = [s for s in uniq_smis if smi_to_fp[s] is not None]
    smi_to_idx = {s: i for i, s in enumerate(valid_smis)}
    fp_mat = torch.tensor(np.stack([smi_to_fp[s] for s in valid_smis], axis=0), device=dev, dtype=torch.float32)

    # 3. Load models and encode all valid candidate molecules once
    models = []
    with torch.inference_mode():
        for cp in ckpts:
            ck = torch.load(cp, map_location=dev, weights_only=True)
            cfg = ck["cfg"]
            m = SpectrumCandidateModel(cfg).to(dev)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            embs = []
            for s in range(0, len(fp_mat), 16384):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    embs.append(m.encode_molecules(fp_mat[s : s + 16384]).float())
            models.append((m, cfg, torch.cat(embs, dim=0)))

        # Score every molecule's spectra and store raw + z-scored ensemble score on s100
        s38_raw = np.full(len(s100), np.nan, dtype=np.float64)
        s38_z = np.full(len(s100), np.nan, dtype=np.float64)
        for mid, idxs in s100.groupby("molecule_id", sort=False).groups.items():
            idx_np = np.asarray(list(idxs), dtype=np.int64)
            specs = q_specs.get(str(mid), [])
            if not specs:
                continue
            pks, lens, mts, aids = [], [], [], []
            for sp in specs:
                try:
                    pk, ln = encode_peaks(sp["mz"], sp["it"], float(sp["prec"]), 96)
                    mt, ai = encode_metadata(float(sp["prec"]), sp["adduct"], "positive" if int(sp["mode"]) > 0 else "negative", sp.get("ce"))
                    pks.append(pk)
                    lens.append(ln)
                    mts.append(mt)
                    aids.append(ai)
                except Exception:
                    continue
            if not pks:
                continue
            xt = torch.tensor(np.stack(pks), device=dev, dtype=torch.float32)
            lt = torch.tensor(lens, device=dev, dtype=torch.long)
            mt_t = torch.tensor(np.stack(mts), device=dev, dtype=torch.float32)
            at_t = torch.tensor(aids, device=dev, dtype=torch.long)

            c_smis = s100["smiles"].values[idx_np]
            c_loc = [smi_to_idx.get(str(s), -1) for s in c_smis]
            v_pos = [j for j, ci in enumerate(c_loc) if ci >= 0]
            if not v_pos:
                continue
            c_idx_t = torch.tensor([c_loc[j] for j in v_pos], device=dev, dtype=torch.long)
            fpc = fp_mat[c_idx_t]

            tot_z = np.zeros(len(v_pos), dtype=np.float64)
            tot_raw = np.zeros(len(v_pos), dtype=np.float64)
            w_sum = 0.0
            for (m, cfg, emb), w in zip(models, weights):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    z, p = m.encode_spectra(xt, lt, mt_t, at_t)
                zm = z.float().mean(0)
                pm = p.float().mean(0)
                sc = ((emb[c_idx_t] @ zm) / cfg["temperature"] + cfg["fp_score_weight"] * (fpc @ pm) / cfg["fp_bits"]).cpu().numpy().astype(np.float64)
                tot_raw += w * sc
                sd = float(sc.std())
                if sd > 1e-8:
                    tot_z += w * ((sc - float(sc.mean())) / sd)
                w_sum += w
            tot_raw /= max(1e-9, w_sum)
            tot_z /= max(1e-9, w_sum)
            for j, vp in enumerate(v_pos):
                s38_raw[idx_np[vp]] = tot_raw[j]
                s38_z[idx_np[vp]] = tot_z[j]

    s100["s38_raw"] = s38_raw
    s100["s38_z"] = s38_z
    s100.to_parquet(out_dir / "p0_f0_top100_with_s38.parquet", index=False)

    # Merge onto sc8 (Top-25 with all 8 models)
    key_map = s100[["molecule_id", "cand_key", "s38_raw", "s38_z"]].drop_duplicates(subset=["molecule_id", "cand_key"])
    sc9 = sc8.merge(key_map, on=["molecule_id", "cand_key"], how="left")
    sc9.to_parquet(out_dir / "p0_f0_all9_scores.parquet", index=False)

    # 4. Head-to-head Top-25 MRR@25 across strata
    slices = {
        "ALL_F0": sc9,
        "pos_only": sc9[sc9["polarity"] == "pos_only"],
        "dual": sc9[sc9["polarity"] == "dual"],
        "neg_only": sc9[sc9["polarity"] == "neg_only"],
        "weak": sc9[sc9["weak"] == True],  # noqa: E712
        "class1": sc9[sc9["true_class"] == "class1"],
        "class2": sc9[sc9["true_class"] == "class2"],
    }
    cols_eval = ["v66_score", "v10_cv", "v12_c75", "v14_c75", "ice", "gl", "s38_raw"]
    h2h = {}
    print("\n=== STRICT FOLD-0 OOF TOP-25 HEAD-TO-HEAD (MRR@25 / Top-1) ===")
    for sname, sdf in slices.items():
        h2h[sname] = {}
        parts = []
        for col in cols_eval:
            r = compute_mrr25_top1(sdf, col)
            h2h[sname][col] = r
            parts.append(f"{col}={r['mrr25']:.4f}({r['top1']:.3f})")
        print(f"  {sname:10s} (n={h2h[sname]['v66_score']['n']:4d}): " + " | ".join(parts))

    # 5. Orthogonality check (within-molecule Spearman correlation of s38_raw vs Paradigm-1 models)
    corrs = {}
    for col in ["v66_score", "v10_cv", "v12_c75", "v14_c75", "ice", "gl"]:
        rs = []
        for _, grp in sc9.groupby("molecule_id", sort=False):
            a = grp["s38_raw"].values
            b = grp[col].values
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.sum() >= 5 and np.std(a[ok]) > 1e-8 and np.std(b[ok]) > 1e-8:
                rv = spearmanr(a[ok], b[ok]).statistic
                if np.isfinite(rv):
                    rs.append(float(rv))
        corrs[col] = round(float(np.mean(rs)), 4) if rs else None
    print(f"\n=== PARADIGM-2 ORTHOGONALITY (Mean Within-Mol Spearman vs s38_raw) ===\n  {corrs}")

    # 6. G4 Deep-Pool Recall@25 Rescue Audit on p0_top100_slates (Ranks 1..100)
    g4 = {}
    for cls in ["class1", "class2", "all"]:
        sub = s100 if cls == "all" else s100[s100["true_class"] == cls]
        n_m = 0
        rec25_v66 = rec100_v66 = rec25_s38 = rec25_union_k3 = rec25_union_k5 = 0
        for _, grp in sub.groupby("molecule_id", sort=False):
            n_m += 1
            y = grp["label"].values
            if y.sum() == 0:
                continue
            rec100_v66 += 1
            rk_v66 = grp["base_rank"].values
            hit_rk_v66 = int(rk_v66[y > 0].min())
            if hit_rk_v66 <= 25:
                rec25_v66 += 1
            sc = np.where(np.isfinite(grp["s38_raw"].values), grp["s38_raw"].values, -1e18)
            ord_s = np.argsort(-sc, kind="stable")
            hit_rk_s38 = int(np.flatnonzero(y[ord_s] > 0)[0]) + 1
            if hit_rk_s38 <= 25:
                rec25_s38 += 1
            # Rescue protocol: keep V66AG Top-(25-K) + add top-K S38 candidates from Rank>25
            for k_res, acc_name in [(3, "k3"), (5, "k5")]:
                keep_v66 = set(grp.loc[grp["base_rank"] <= (25 - k_res), "cand_key"])
                tail = grp[grp["base_rank"] > (25 - k_res)].copy()
                tail = tail.sort_values("s38_raw", ascending=False).head(k_res)
                pool25 = keep_v66 | set(tail["cand_key"])
                truth_keys = set(grp.loc[grp["label"] > 0, "cand_key"])
                if truth_keys & pool25:
                    if acc_name == "k3":
                        rec25_union_k3 += 1
                    else:
                        rec25_union_k5 += 1
        g4[cls] = {
            "n_mols": n_m,
            "v66_rec25": round(rec25_v66 / max(1, n_m), 4),
            "v66_rec100": round(rec100_v66 / max(1, n_m), 4),
            "tail_26_100_frac": round((rec100_v66 - rec25_v66) / max(1, n_m), 4),
            "s38_alone_rec25": round(rec25_s38 / max(1, n_m), 4),
            "rescue_k3_rec25": round(rec25_union_k3 / max(1, n_m), 4),
            "rescue_k5_rec25": round(rec25_union_k5 / max(1, n_m), 4),
        }
    print("\n=== G4 DEEP-POOL RECALL@25 vs RECALL@100 AUDIT ===")
    for k, v in g4.items():
        print(f"  {k:8s}: {v}")

    report = {
        "ckpts": [str(p) for p in ckpts],
        "n_f0_mols": len(f0_mids),
        "head_to_head_top25": h2h,
        "within_mol_spearman_vs_s38": corrs,
        "g4_deep_pool": g4,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "p0_oof_and_g4_report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_dir / 'p0_oof_and_g4_report.json'} ({report['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
