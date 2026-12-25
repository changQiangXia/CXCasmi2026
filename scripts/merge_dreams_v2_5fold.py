#!/usr/bin/env python3
"""Merge all 5 trained DreaMS-MSAlign v2 folds (0..4) and evaluate exact 5-fold Cohort B ensemble."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.clean_eval import evaluate_rankings
from src.train_dreams_msalign_v2 import (
    COHORT_B_DREAMS,
    COHORT_B_ENRICHED,
    DreaMSAlignNetV2,
    evaluate_cohort_b_v2,
    featurize_smiles_v2,
)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = ROOT / "models" / "dreams_msalign_v2"
    ckpts = [model_dir / f"dreams_msalign_v2_fold{f}.pt" for f in range(5)]
    missing = [str(p) for p in ckpts if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing fold checkpoints: {missing}")

    cb = pd.read_parquet(COHORT_B_ENRICHED)
    cb_fp, _ = featurize_smiles_v2(cb["smiles"].astype(str).tolist())
    cb_dreams = dict(np.load(COHORT_B_DREAMS, allow_pickle=True))

    cos_list, fp_list, fold_stats = [], [], []
    for f, p in enumerate(ckpts):
        ck = torch.load(p, map_location=device, weights_only=False)
        net = DreaMSAlignNetV2(hidden=int(ck.get("hidden", 768)), proj=int(ck.get("proj", 512))).to(device)
        net.load_state_dict(ck["state_dict"])
        ev, c_s, f_s = evaluate_cohort_b_v2(net, cb, cb_fp, cb_dreams, device)
        cos_list.append(c_s)
        fp_list.append(f_s)
        fold_stats.append({"fold": f, **ev, "best_val": ck.get("best_metrics", {})})
        print(f"[Fold {f}] CB_disj cos_AUC={ev['auc_disj']:.4f}, fp_AUC={ev['fp_auc_disj']:.4f}, cos_MRR={ev['mrr_disj']:.5f}, Top1={ev['top1_disj']:.4f}", flush=True)

    mean_cos = np.mean(cos_list, axis=0).astype(np.float32)
    mean_fp = np.mean(fp_list, axis=0).astype(np.float32)
    work = cb[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym"]].copy()
    work["dreams_v2_cos"] = mean_cos
    work["dreams_v2_fp"] = mean_fp
    work["dreams_v2_comb"] = (
        work.groupby("molecule_id")["dreams_v2_cos"].transform(lambda s: (s - s.mean()) / max(float(s.std(ddof=0)), 1e-6))
        + 0.35 * work.groupby("molecule_id")["dreams_v2_fp"].transform(lambda s: (s - s.mean()) / max(float(s.std(ddof=0)), 1e-6))
    ).astype(np.float32)

    out_oof = ROOT / "oof" / "dreams_msalign_v2_cohort_b_folds_0_1_2_3_4.parquet"
    work.to_parquet(out_oof, index=False)

    e_cos = evaluate_rankings(work, "dreams_v2_cos", formula_col="formula")
    e_fp = evaluate_rankings(work, "dreams_v2_fp", formula_col="formula")
    e_comb = evaluate_rankings(work, "dreams_v2_comb", formula_col="formula")
    disj = ~work["in_massspecgym"].to_numpy()
    summary = {
        "folds": [0, 1, 2, 3, 4],
        "cohort_b_cos_auc_all": round(float(roc_auc_score(work["label"], mean_cos)), 5),
        "cohort_b_cos_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], mean_cos[disj])), 5),
        "cohort_b_fp_auc_disj": round(float(roc_auc_score(work.loc[disj, "label"], mean_fp[disj])), 5),
        "cohort_b_cos_mrr_all": e_cos["all"]["mrr25"],
        "cohort_b_cos_mrr_disj": e_cos["msg_disjoint"]["mrr25"],
        "cohort_b_cos_top1_disj": e_cos["msg_disjoint"]["top1"],
        "cohort_b_fp_mrr_disj": e_fp["msg_disjoint"]["mrr25"],
        "cohort_b_comb_mrr_disj": e_comb["msg_disjoint"]["mrr25"],
        "cohort_b_comb_top1_disj": e_comb["msg_disjoint"]["top1"],
        "fold_stats": fold_stats,
    }
    (model_dir / "summary_5fold_ensemble.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(
        f"\n[H3v2 5-FOLD ENSEMBLE]\n"
        f"  CB_disj (107): cos_AUC={summary['cohort_b_cos_auc_disj']:.4f}, fp_AUC={summary['cohort_b_fp_auc_disj']:.4f}\n"
        f"  cos_MRR={summary['cohort_b_cos_mrr_disj']:.5f} (Top1={summary['cohort_b_cos_top1_disj']:.4f}) | "
        f"comb_MRR={summary['cohort_b_comb_mrr_disj']:.5f} (Top1={summary['cohort_b_comb_top1_disj']:.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
