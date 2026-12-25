#!/usr/bin/env python3
"""Benchmark local pretrained FIORA OS v1.0.0 on P_CB (Cohort B, N=120 real V66AG/S2-v2 molecules)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_fiora_phard import setup_fiora  # reuse exact isolated setup

CAT_PANEL = (
    ROOT
    / "notebooks/repro/strongest-0.517/input/datasets/sanpier-catalogue-experiment-saner/catalogue_replay_checkpoint/panel/test.parquet"
)
OUT_DIR = ROOT / "experiments/pretrained-wheels-bench"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    ctx = setup_fiora("cuda")
    fs = ctx["fs"]

    cb = pd.read_parquet(ROOT / "experiments/clean-eval-v2/cohort_b_v4.parquet")
    q_df = pd.read_parquet(CAT_PANEL)
    q_df["molecule_id"] = q_df["molecule_id"].astype(str)
    cb_mids = set(cb["molecule_id"].astype(str))
    q_df = q_df[q_df["molecule_id"].isin(cb_mids)].copy()
    print(f"[FIORA P_CB] Loaded {len(q_df)} spectra across {q_df['molecule_id'].nunique()}/120 mols", flush=True)

    cands = {str(mid): list(dict.fromkeys(g["smiles"].astype(str).tolist())) for mid, g in cb.groupby("molecule_id", sort=False)}
    ckpt = str(OUT_DIR / "pcb_fiora_out.json")
    t1 = time.time()
    out = fs.score_candidates(q_df, cands, max_cands=25, log_every=30, deadline=t1 + 900.0, checkpoint_path=ckpt)
    details = fs.score_candidates.last_details
    print(f"[FIORA P_CB] Done in {time.time()-t1:.1f}s | stats={fs.score_candidates.last_stats}", flush=True)

    fiora_all = np.full(len(cb), np.nan, dtype=np.float32)
    fiora_pos = np.full(len(cb), np.nan, dtype=np.float32)
    fiora_neg = np.full(len(cb), np.nan, dtype=np.float32)
    for i, (mid, smi) in enumerate(zip(cb["molecule_id"].astype(str), cb["smiles"].astype(str))):
        v = (out.get(mid) or {}).get(smi)
        if v is not None and np.isfinite(float(v)):
            fiora_all[i] = float(v)
        bm = ((details.get(mid) or {}).get(smi) or {}).get("by_mode") or {}
        if "[M+H]+" in bm and np.isfinite(bm["[M+H]+"]):
            fiora_pos[i] = float(bm["[M+H]+"])
        if "[M-H]-" in bm and np.isfinite(bm["[M-H]-"]):
            fiora_neg[i] = float(bm["[M-H]-"])

    out_df = cb[["molecule_id", "smiles", "label", "formula", "baseline_rank", "library_max", "in_massspecgym"]].copy()
    out_df["fiora"] = fiora_all
    out_df["fiora_pos"] = fiora_pos
    out_df["fiora_neg"] = fiora_neg
    out_path = OUT_DIR / "pcb_fiora_preds.parquet"
    out_df.to_parquet(out_path, index=False)
    print(f"Saved -> {out_path} | finite all={np.isfinite(fiora_all).mean():.3f}, pos={np.isfinite(fiora_pos).mean():.3f}, neg={np.isfinite(fiora_neg).mean():.3f}", flush=True)

    cb["fiora"] = fiora_all
    cb = cb.merge(pd.read_parquet(ROOT / "experiments/rawpeak-flare/cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_score"]].drop_duplicates(["molecule_id", "smiles"]), on=["molecule_id", "smiles"], how="left")
    cb = cb.merge(pd.read_parquet(ROOT / "experiments/rawpeak-flare-v2-large/cohort_b_preds.parquet")[["molecule_id", "smiles", "flare_v2_score"]].drop_duplicates(["molecule_id", "smiles"]), on=["molecule_id", "smiles"], how="left")

    cov_mids = set(cb.loc[np.isfinite(cb["fiora"]), "molecule_id"])
    sub = cb[cb["molecule_id"].isin(cov_mids)]
    def eval_col(df_s, col):
        rrs = []
        for _, g in df_s.groupby("molecule_id", sort=False):
            g2 = g.sort_values(col, ascending=False, na_position="last", kind="mergesort")
            pos = np.where(g2["label"].to_numpy() == 1)[0]
            rrs.append(1.0 / (pos[0] + 1) if len(pos) else 0.0)
        return float(np.mean(rrs)), float(np.mean([r == 1.0 for r in rrs]))

    print(f"\n=== P_CB FIORA-OS Covered (N={len(cov_mids)}/120) ===")
    for col in ["fiora", "gl", "ice", "flare_v2_score", "flare_score", "fr_score"]:
        m, r = eval_col(sub, col)
        print(f"  {col:18s}: MRR={m:.5f} | R1={r:.4f}")
    # Also check MassSpecGym-disjoint subset!
    sub_disj = sub[~sub["in_massspecgym"].astype(bool)]
    print(f"\n=== P_CB MassSpecGym-Disjoint (N={sub_disj['molecule_id'].nunique()}) ===")
    for col in ["fiora", "gl", "ice", "flare_v2_score", "fr_score"]:
        m, r = eval_col(sub_disj, col)
        print(f"  {col:18s}: MRR={m:.5f} | R1={r:.4f}")

    fin = sub[np.isfinite(sub["fiora"])]
    for col in ["fr_score", "ice", "gl", "flare_score", "flare_v2_score"]:
        print(f"  fiora vs {col:16s}: rho={spearmanr(fin['fiora'], fin[col], nan_policy='omit').statistic:+.4f}")
    print(f"Total elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
