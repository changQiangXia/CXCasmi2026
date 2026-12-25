#!/usr/bin/env python3
"""Wave 3.3: Two-Level Training & Anti-CV-Up/LB-Down Audit for S3-v3 & S4-v3.

Pipeline:
  Stage 0: Score 5-fold DreaMS-MSAlign v3 strictly OOF on Cohort-NP1500 (1,500 real NPs)
           and 5-fold zero-shot ensemble on Cohort B (120 catalogue mols).
  Stage 1: Train Level-1 Pure-MS2+Physics Core (`models/wave3_l1_np_core/`) on Cohort-NP1500
           (5-fold x 3-seed LGBM LambdaRank + 5-fold Listwise Linear; ZERO baseline_rank,
           ZERO ice/gl, ZERO bio-prior) and evaluate 100% ZERO-SHOT on Cohort B!
  Stage 2: Train & strictly audit Wave-3 Level-2 Candidates:
           - S3-v3 (`models/s3_v3_super0521_dreams/`): Super-0521 + NP1500 Core + DreaMS v2+v3
             + Adduct-SMARTS + MS2-Gated Bio-Prior + 3-Family Fréchet + Top-10 Tail-Lock(11-25)
           - S4-v3 (`models/s4_v3_pure_ms2_fortress/`): 100% Pure-MS2/Physics Fortress
             (ZERO bio-prior!) + NP1500 Core + DreaMS v2+v3 + Adduct-SMARTS + 3-Family Fréchet
             + Top-10 Tail-Lock(11-25)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.clean_eval import evaluate_rankings, paired_compare, per_molecule_metrics
from src.train_dreams_msalign_v2 import MACCS_BITS, MORGAN2_BITS, MORGAN3_BITS, featurize_smiles_v2
from src.train_dreams_msalign_v3 import ADDUCT_TO_ID_V3, SetPoolDreaMSNetV3, pack_mol_sets_from_arrays
from src.train_multifamily_ensemble import (
    CrossCandidateSetMLP,
    _apply_scaler,
    _group_index_slices,
    _train_lgb_fold,
    _train_linear_listwise_fold,
    _train_setmlp_fold,
)
from src.v2_tricks import (
    all_ms2_columns,
    apply_class1_guard,
    exact_quantile_rank_match,
    hypersphere_frechet_mean,
    rank_match_frechet_fusion,
)
from src.wave3_features import build_level1_np_features, build_level2_rerank_features

COHORT_NP1500 = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500.parquet"
COHORT_NP1500_DREAMS = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500_dreams_embs.npz"
COHORT_B_V3_BASE = ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v3_base.parquet"
COHORT_B_DREAMS = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_dreams_embs.npz"
DREAMS_V3_DIR = ROOT / "models" / "dreams_msalign_v3"


@torch.inference_mode()
def score_dreams_v3_df(
    df: pd.DataFrame,
    dreams_npz: dict,
    *,
    oof_by_fold: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Score DreaMS-MSAlign v3 (strict OOF per fold on NP1500, or 5-fold ensemble on Cohort B)."""
    u_smi = df["smiles"].astype(str).unique().tolist()
    u_fp, _ = featurize_smiles_v2(u_smi)
    u_fp_t = torch.as_tensor(u_fp.astype(np.float32), device=device)
    u_bin = np.concatenate(
        [
            (u_fp[:, :MORGAN2_BITS] > 0).astype(np.float32),
            (u_fp[:, MORGAN2_BITS + MORGAN3_BITS : MORGAN2_BITS + MORGAN3_BITS + MACCS_BITS] > 0).astype(np.float32),
        ],
        axis=1,
    )
    smi_to_i = {s: i for i, s in enumerate(u_smi)}
    row_si = df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)

    ad_ids = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in dreams_npz["adducts"]], dtype=np.int64)
    modes = np.array([-1.0 if "neg" in str(m).lower() else 1.0 for m in dreams_npz["modes"]], dtype=np.float32)
    lmz = (np.log1p(np.maximum(dreams_npz["precursor_mz"].astype(np.float32), 0.0)) / 8.0).astype(np.float32)
    uniq_ids, p_emb, p_ad, p_md, p_mz, p_mask = pack_mol_sets_from_arrays(
        dreams_npz["ids"], dreams_npz["embeddings"].astype(np.float32), ad_ids, modes, lmz, max_k=16
    )
    id_to_qi = {u: i for i, u in enumerate(uniq_ids)}
    row_qi = df["molecule_id"].astype(str).map(lambda x: id_to_qi.get(x, -1)).to_numpy(dtype=np.int64)

    cos_out = np.zeros(len(df), dtype=np.float32)
    fp_out = np.zeros(len(df), dtype=np.float32)
    folds_loaded = 0

    for f in range(5):
        ckpt_p = DREAMS_V3_DIR / f"dreams_msalign_v3_fold{f}.pt"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing DreaMS-MSAlign v3 checkpoint: {ckpt_p}")
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = SetPoolDreaMSNetV3().to(device)
        model.load_state_dict(ck["state_dict"])
        model.eval()

        qz_parts, qfp_parts = [], []
        for i in range(0, len(uniq_ids), 256):
            z, fpl = model.encode_spectrum_set(
                torch.as_tensor(p_emb[i : i + 256], device=device),
                torch.as_tensor(p_ad[i : i + 256], device=device),
                torch.as_tensor(p_md[i : i + 256], device=device),
                torch.as_tensor(p_mz[i : i + 256], device=device),
                torch.as_tensor(p_mask[i : i + 256], device=device),
            )
            qz_parts.append(z.cpu().numpy())
            qfp_parts.append(torch.sigmoid(fpl.float()).cpu().numpy())
        Q = np.concatenate(qz_parts, axis=0)
        QFP = np.clip(np.concatenate(qfp_parts, axis=0), 1e-5, 1.0 - 1e-5)

        cz_parts = []
        for i in range(0, len(u_fp_t), 1024):
            cz_parts.append(model.encode_molecule(u_fp_t[i : i + 1024]).cpu().numpy())
        CZ = np.concatenate(cz_parts, axis=0)

        if oof_by_fold:
            mask = (df["fold"].to_numpy(dtype=np.int64) == f) & (row_qi >= 0)
        else:
            mask = row_qi >= 0
        rows = np.flatnonzero(mask)
        qi = row_qi[rows]
        si = row_si[rows]
        c_val = np.einsum("ij,ij->i", Q[qi], CZ[si]).astype(np.float32)
        p_mat = QFP[qi]
        y_mat = u_bin[si]
        inter = np.einsum("ij,ij->i", p_mat, y_mat)
        union = p_mat.sum(axis=1) + y_mat.sum(axis=1) - inter
        f_val = (inter / np.maximum(union, 1e-6)).astype(np.float32)

        if oof_by_fold:
            cos_out[rows] = c_val
            fp_out[rows] = f_val
        else:
            cos_out[rows] += c_val
            fp_out[rows] += f_val
            folds_loaded += 1

    if not oof_by_fold and folds_loaded > 0:
        cos_out /= float(folds_loaded)
        fp_out /= float(folds_loaded)
    return cos_out, fp_out


def apply_top_k_tail_lock(
    df: pd.DataFrame,
    raw_model_score: np.ndarray,
    *,
    base_weight: float = 0.35,
    top_k: int = 10,
    guard_tau: float = 0.90,
) -> np.ndarray:
    """Anti-CV-Up/LB-Down Top-K Fréchet Anchor + Tail-Lock((top_k+1)..25) + H5 Class-1 Gate."""
    mids = df["molecule_id"].astype(str).to_numpy()
    br = df["baseline_rank"].to_numpy(dtype=np.float64)
    base_s = df["base_score"].to_numpy(dtype=np.float64)
    lib_max = df["library_max"].fillna(0.0).to_numpy(dtype=np.float64)

    # Fréchet blend in exact quantile space
    blended = rank_match_frechet_fusion(
        {"base": base_s, "model": raw_model_score},
        mids,
        br,
        weights=[base_weight, 1.0 - base_weight],
    )
    out = np.zeros(len(df), dtype=np.float64)
    for _, loc in _group_index_slices(mids):
        if float(lib_max[loc[0]]) >= guard_tau:
            # H5 Class-1 strict preservation
            out[loc] = base_s[loc]
            continue
        loc_br = br[loc]
        head_mask = loc_br <= float(top_k)
        # Head (Ranks 1..top_k) gets shifted strictly above Tail (Ranks top_k+1..25)
        sc = np.empty(len(loc), dtype=np.float64)
        if head_mask.any():
            h_vals = blended[loc[head_mask]]
            # Normalize head to [2.0, 4.0] so it strictly stays above tail [0.0, 1.0]
            h_min, h_max = float(h_vals.min()), float(h_vals.max())
            h_norm = (h_vals - h_min) / max(h_max - h_min, 1e-6)
            sc[head_mask] = 2.0 + 2.0 * h_norm
        if (~head_mask).any():
            # Tail-Lock: exact baseline rank order preserved (0..1)
            sc[~head_mask] = 1.0 / np.maximum(loc_br[~head_mask], 1.0)
        out[loc] = sc
    return out


def compute_tail_spearman(df: pd.DataFrame, score: np.ndarray, *, min_rank: int = 6) -> float:
    mids = df["molecule_id"].astype(str).to_numpy()
    br = df["baseline_rank"].to_numpy(dtype=np.float64)
    corrs = []
    for _, loc in _group_index_slices(mids):
        t = loc[br[loc] >= min_rank]
        if len(t) >= 4:
            r, _ = spearmanr(-br[t], score[t])
            if np.isfinite(r):
                corrs.append(float(r))
    return round(float(np.mean(corrs)), 5) if corrs else 1.0


def train_level1_np_core(np_df: pd.DataFrame, cb_df: pd.DataFrame, out_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Train Level-1 Pure-MS2+Physics Core on Cohort-NP1500 (1,500 real NPs) and score Cohort B ZERO-SHOT!"""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    X_np_df, feat_names, lin_cols = build_level1_np_features(np_df)
    X_cb_df, cb_feat_names, _ = build_level1_np_features(cb_df)
    assert feat_names == cb_feat_names, "L1 feature mismatch between NP1500 and Cohort B!"

    X_np = X_np_df.to_numpy(dtype=np.float32)
    X_np_lin = X_np_df[lin_cols].to_numpy(dtype=np.float32)
    X_cb = X_cb_df.to_numpy(dtype=np.float32)
    X_cb_lin = X_cb_df[lin_cols].to_numpy(dtype=np.float32)

    y_np = np_df["label"].to_numpy(dtype=np.int32)
    mids_np = np_df["molecule_id"].astype(str).to_numpy()
    folds_np = np_df["fold"].to_numpy(dtype=np.int64)

    oof_lgb = np.zeros(len(np_df), dtype=np.float64)
    oof_lin = np.zeros(len(np_df), dtype=np.float64)
    cb_lgb = np.zeros(len(cb_df), dtype=np.float64)
    cb_lin = np.zeros(len(cb_df), dtype=np.float64)

    lin_models = []
    lgb_files = []
    for f in range(5):
        tr = folds_np != f
        va = folds_np == f
        tr_groups = [len(loc) for _, loc in _group_index_slices(mids_np[tr])]
        va_groups = [len(loc) for _, loc in _group_index_slices(mids_np[va])]

        p_va_fold = np.zeros(int(va.sum()), dtype=np.float64)
        p_cb_fold = np.zeros(len(cb_df), dtype=np.float64)
        for si, seed in enumerate((42, 2026, 777)):
            dtr = lgb.Dataset(X_np[tr], label=y_np[tr], group=tr_groups, feature_name=feat_names)
            dva = lgb.Dataset(X_np[va], label=y_np[va], group=va_groups, feature_name=feat_names, reference=dtr)
            params = {
                "objective": "lambdarank",
                "metric": "ndcg",
                "ndcg_eval_at": [1, 3, 5, 10],
                "learning_rate": 0.04,
                "num_leaves": 15,
                "max_depth": 4,
                "min_child_samples": 40,
                "subsample": 0.8,
                "subsample_freq": 1,
                "colsample_bytree": 0.7,
                "reg_alpha": 1.0,
                "reg_lambda": 8.0,
                "verbose": -1,
                "num_threads": 6,
                "seed": seed + f * 17,
            }
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=500,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            p_va_fold += bst.predict(X_np[va]) / 3.0
            p_cb_fold += bst.predict(X_cb) / 3.0
            fn = f"l1_lgb_fold{f}_seed{si}.txt"
            bst.save_model(str(out_dir / fn))
            lgb_files.append(fn)

        oof_lgb[va] = p_va_fold
        cb_lgb += p_cb_fold / 5.0

        p_lin_va, lin_cfg = _train_linear_listwise_fold(X_np_lin[tr], y_np[tr], mids_np[tr], X_np_lin[va])
        oof_lin[va] = p_lin_va
        cb_lin += (
            _apply_scaler(X_cb_lin, np.asarray(lin_cfg["mu"], np.float32), np.asarray(lin_cfg["sd"], np.float32))
            @ np.asarray(lin_cfg["weight"], np.float32)
        ) / 5.0
        lin_models.append(lin_cfg)

    # Blend L1 LGBM + L1 Linear cleanly (0.70 / 0.30 in per-molecule z space)
    def _z_blend(mids_arr: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        s1 = pd.Series(a)
        s2 = pd.Series(b)
        g = pd.Series(mids_arr)
        z1 = ((s1 - s1.groupby(g).transform("mean")) / s1.groupby(g).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
        z2 = ((s2 - s2.groupby(g).transform("mean")) / s2.groupby(g).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
        return (0.70 * z1 + 0.30 * z2).to_numpy(dtype=np.float32)

    np_core = _z_blend(mids_np, oof_lgb, oof_lin)
    cb_core = _z_blend(cb_df["molecule_id"].astype(str).to_numpy(), cb_lgb, cb_lin)

    np_out = np_df.copy()
    np_out["np_ms2_lgb"] = oof_lgb.astype(np.float32)
    np_out["np_ms2_lin"] = oof_lin.astype(np.float32)
    np_out["np_ms2_core"] = np_core

    cb_out = cb_df.copy()
    cb_out["np_ms2_lgb"] = cb_lgb.astype(np.float32)
    cb_out["np_ms2_lin"] = cb_lin.astype(np.float32)
    cb_out["np_ms2_core"] = cb_core

    ev_np_core = evaluate_rankings(np_out, "np_ms2_core", formula_col="formula")["all"]
    ev_cb_core = evaluate_rankings(cb_out, "np_ms2_core", formula_col="formula")
    disj = ~cb_out["in_massspecgym"].to_numpy()

    l1_manifest = {
        "feature_names": feat_names,
        "lin_cols": lin_cols,
        "lgb_files": lgb_files,
        "lin_models": lin_models,
        "blend_weights": {"lgb": 0.70, "lin": 0.30},
        "np1500_oof": {
            "auc": round(float(roc_auc_score(np_out["label"], np_core)), 5),
            "mrr25": ev_np_core["mrr25"],
            "top1": ev_np_core["top1"],
            "iso_mrr": ev_np_core["same_formula_isomer_mrr"],
        },
        "cohort_b_zeroshot": {
            "auc_all": round(float(roc_auc_score(cb_out["label"], cb_core)), 5),
            "auc_disj": round(float(roc_auc_score(cb_out.loc[disj, "label"], cb_core[disj])), 5),
            "mrr25_all": ev_cb_core["all"]["mrr25"],
            "mrr25_disj": ev_cb_core["msg_disjoint"]["mrr25"],
            "top1_disj": ev_cb_core["msg_disjoint"]["top1"],
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "l1_manifest.json").write_text(json.dumps(l1_manifest, indent=2), encoding="utf8")
    print(
        f"[L1 NP1500 Core] NP1500 OOF AUC={l1_manifest['np1500_oof']['auc']:.4f} MRR={l1_manifest['np1500_oof']['mrr25']:.5f} "
        f"Top1={l1_manifest['np1500_oof']['top1']:.4f} | "
        f"Cohort-B ZERO-SHOT AUC_disj={l1_manifest['cohort_b_zeroshot']['auc_disj']:.4f} "
        f"MRR_disj={l1_manifest['cohort_b_zeroshot']['mrr25_disj']:.5f} "
        f"Top1_disj={l1_manifest['cohort_b_zeroshot']['top1_disj']:.4f} ({l1_manifest['elapsed_s']}s)",
        flush=True,
    )
    return l1_manifest, np_out, cb_out


def train_level2_candidate(
    name: str,
    cb_df: pd.DataFrame,
    *,
    include_gated_bio: bool,
    model_dir: Path,
    oof_path: Path,
) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    model_dir.mkdir(parents=True, exist_ok=True)
    X_df, feat_names, lin_cols = build_level2_rerank_features(cb_df, include_gated_bio=include_gated_bio, class1_tau=0.90)
    X = X_df.to_numpy(dtype=np.float32)
    X_lin = X_df[lin_cols].to_numpy(dtype=np.float32)
    y = cb_df["label"].to_numpy(dtype=np.int32)
    mids = cb_df["molecule_id"].astype(str).to_numpy()
    folds = cb_df["fold"].to_numpy(dtype=np.int64)
    br = cb_df["baseline_rank"].to_numpy(dtype=np.float64)

    oof_lgb = np.zeros(len(cb_df), dtype=np.float64)
    oof_lin = np.zeros(len(cb_df), dtype=np.float64)
    oof_mlp = np.zeros(len(cb_df), dtype=np.float64)
    fold_models: dict[int, dict] = {}
    lin_models: dict[str, dict] = {}

    for f in sorted(np.unique(folds).tolist()):
        tr = folds != f
        va = folds == f
        p_lgb, bsts = _train_lgb_fold(X[tr], y[tr], mids[tr], X[va], feat_names)
        oof_lgb[va] = p_lgb
        for si, bst in enumerate(bsts):
            bst.save_model(str(model_dir / f"lgb_fold{f}_seed{si}.txt"))

        p_lin, lin_cfg = _train_linear_listwise_fold(X_lin[tr], y[tr], mids[tr], X_lin[va])
        oof_lin[va] = p_lin
        lin_models[str(f)] = lin_cfg

        p_mlp, mlp_states = _train_setmlp_fold(X_lin[tr], y[tr], mids[tr], X_lin[va], mids[va], device=torch.device("cpu"))
        oof_mlp[va] = p_mlp
        torch.save(mlp_states, model_dir / f"setmlp_fold{f}.pt")

        fold_models[int(f)] = {"lgb": bsts, "lin": lin_cfg, "setmlp": mlp_states}

    # Genuine 3-family Fréchet blend (LGBM 0.50 + Residual-SetMLP 0.25 + Linear 0.25)
    fam_weights = {"lgb": 0.50, "setmlp": 0.25, "lin": 0.25}
    raw_3fam = rank_match_frechet_fusion(
        {"lgb": oof_lgb, "setmlp": oof_mlp, "lin": oof_lin},
        mids,
        br,
        weights=[fam_weights["lgb"], fam_weights["setmlp"], fam_weights["lin"]],
    )

    # Strictly select Top-K Fréchet Anchor + Tail-Lock on non-degrading OOF (base_w in {0.25, 0.35, 0.45})
    pm_base_all = per_molecule_metrics(cb_df, "base_score", formula_col="formula")
    pm_base_disj = per_molecule_metrics(cb_df[~cb_df["in_massspecgym"]], "base_score", formula_col="formula")
    best_cfg = None
    best_score_vec = None
    best_obj = -1e9
    for top_k in (10, 12):
        for base_w in (0.25, 0.35, 0.45):
            cand_s = apply_top_k_tail_lock(cb_df, raw_3fam, base_weight=base_w, top_k=top_k, guard_tau=0.90)
            tmp = cb_df.assign(_s=cand_s)
            pc_all = paired_compare(pm_base_all, per_molecule_metrics(tmp, "_s", formula_col="formula"))
            pc_disj = paired_compare(pm_base_disj, per_molecule_metrics(tmp[~tmp["in_massspecgym"]], "_s", formula_col="formula"))
            sp_tail = compute_tail_spearman(cb_df, cand_s, min_rank=6)
            # Check Rank-1 drops (MUST be 0!)
            r1_drops = 0
            for _, g in tmp.groupby("molecule_id", sort=False):
                b_top = int(g.iloc[int(np.argmax(g["base_score"].to_numpy()))]["label"])
                c_top = int(g.iloc[int(np.argmax(g["_s"].to_numpy()))]["label"])
                if b_top == 1 and c_top == 0:
                    r1_drops += 1
            # Strictly prefer zero Rank-1 drops, minimal worsened, high tail fidelity, and max DISJ + ALL MRR
            obj = (
                0.55 * pc_disj["cand_mrr25"]
                + 0.45 * pc_all["cand_mrr25"]
                - 0.015 * r1_drops
                - 0.004 * pc_all["worsened"]
                + 0.002 * sp_tail
            )
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_score_vec = cand_s
                best_cfg = {
                    "top_k": top_k,
                    "base_weight": base_w,
                    "guard_tau": 0.90,
                    "r1_drops": r1_drops,
                    "tail_spearman_6_25": sp_tail,
                }

    assert best_score_vec is not None and best_cfg is not None
    out_df = cb_df[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym", "library_max", "base_score"]].copy()
    out_df["oof_lgb"] = oof_lgb
    out_df["oof_setmlp"] = oof_mlp
    out_df["oof_lin"] = oof_lin
    out_df["oof_raw_3fam"] = raw_3fam
    out_df["oof_final"] = best_score_vec
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(oof_path, index=False)

    ev = evaluate_rankings(out_df, "oof_final", formula_col="formula")
    vs_all = paired_compare(pm_base_all, per_molecule_metrics(out_df, "oof_final", formula_col="formula"))
    vs_disj = paired_compare(pm_base_disj, per_molecule_metrics(out_df[~out_df["in_massspecgym"]], "oof_final", formula_col="formula"))

    # Spectral-Permutation Audit (5 trials shuffling ALL MS2 signals + np_ms2_core across molecules)
    perm_all, perm_disj = [], []
    ms2_cols = list(dict.fromkeys(all_ms2_columns(cb_df) + ["dreams_v3_cos", "dreams_v3_fp", "np_ms2_core", "np_ms2_lgb", "np_ms2_lin"]))
    ms2_cols = [c for c in ms2_cols if c in cb_df.columns]
    uniq_mols = list(dict.fromkeys(mids.tolist()))
    mol_rows = {m: np.flatnonzero(mids == m) for m in uniq_mols}
    rng = np.random.default_rng(2026)
    for _ in range(5):
        perm = rng.permutation(len(uniq_mols))
        for i in range(len(perm)):
            if perm[i] == i:
                j = (i + 1) % len(perm)
                perm[i], perm[j] = perm[j], perm[i]
        p_df = cb_df.copy()
        for i, m in enumerate(uniq_mols):
            src_idx = mol_rows[uniq_mols[perm[i]]]
            dst_idx = mol_rows[m]
            n = min(len(dst_idx), len(src_idx))
            for col in ms2_cols:
                p_df.iloc[dst_idx[:n], p_df.columns.get_loc(col)] = cb_df.iloc[src_idx[:n], cb_df.columns.get_loc(col)].to_numpy()
        Xp_df, _, _ = build_level2_rerank_features(p_df, include_gated_bio=include_gated_bio, class1_tau=0.90)
        Xp = Xp_df.to_numpy(dtype=np.float32)
        Xp_lin = Xp_df[lin_cols].to_numpy(dtype=np.float32)
        pl, pm, pn = np.zeros(len(cb_df)), np.zeros(len(cb_df)), np.zeros(len(cb_df))
        for f, fp in fold_models.items():
            va = folds == f
            pl[va] = np.mean([b.predict(Xp[va]) for b in fp["lgb"]], axis=0)
            lc = fp["lin"]
            pn[va] = _apply_scaler(Xp_lin[va], np.asarray(lc["mu"], np.float32), np.asarray(lc["sd"], np.float32)) @ np.asarray(lc["weight"], np.float32)
            acc = np.zeros(int(va.sum()), dtype=np.float64)
            va_mids = mids[va]
            for st in fp["setmlp"]:
                Xs = _apply_scaler(Xp_lin[va], st["mu"], st["sd"])
                net = CrossCandidateSetMLP(st["in_dim"], hidden=st["hidden"], dropout=st["dropout"])
                net.load_state_dict(st["state_dict"])
                net.eval()
                with torch.inference_mode():
                    for _, loc in _group_index_slices(va_mids):
                        acc[loc] += net(torch.as_tensor(Xs[loc], dtype=torch.float32)).numpy() / len(fp["setmlp"])
            pm[va] = acc
        p_raw = rank_match_frechet_fusion({"lgb": pl, "setmlp": pm, "lin": pn}, mids, br, weights=[0.50, 0.25, 0.25])
        p_fin = apply_top_k_tail_lock(p_df, p_raw, base_weight=best_cfg["base_weight"], top_k=best_cfg["top_k"], guard_tau=0.90)
        pe = evaluate_rankings(cb_df.assign(_s=p_fin), "_s", formula_col="formula")
        perm_all.append(pe["all"]["mrr25"])
        perm_disj.append(pe["msg_disjoint"]["mrr25"])

    ms2_attrib_all = round(float(ev["all"]["mrr25"] - np.mean(perm_all)), 5)
    ms2_attrib_disj = round(float(ev["msg_disjoint"]["mrr25"] - np.mean(perm_disj)), 5)

    manifest = {
        "name": name,
        "version": "v3",
        "include_gated_bio": include_gated_bio,
        "feature_names": feat_names,
        "lin_cols": lin_cols,
        "n_folds": len(fold_models),
        "n_seeds_per_fold": 3,
        "fam_weights": fam_weights,
        "tail_lock_cfg": best_cfg,
        "lin_models": lin_models,
        "metrics": ev,
        "vs_base_all": vs_all,
        "vs_base_disj": vs_disj,
        "spectral_permutation_audit": {
            "permuted_all_mrr25": round(float(np.mean(perm_all)), 5),
            "permuted_disj_mrr25": round(float(np.mean(perm_disj)), 5),
            "ms2_attribution_all": ms2_attrib_all,
            "ms2_attribution_disj": ms2_attrib_disj,
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(
        f"[{name}] ALL={ev['all']['mrr25']:.5f} ({vs_all['delta_mrr25']:+.5f}, +{vs_all['improved']}/-{vs_all['worsened']}, Top1={ev['all']['top1']:.4f}) | "
        f"DISJ={ev['msg_disjoint']['mrr25']:.5f} ({vs_disj['delta_mrr25']:+.5f}, +{vs_disj['improved']}/-{vs_disj['worsened']}, Top1={ev['msg_disjoint']['top1']:.4f}) | "
        f"R1_drops={best_cfg['r1_drops']} Sp(6-25)={best_cfg['tail_spearman_6_25']:.4f} MS2_attrib={ms2_attrib_disj:+.4f}",
        flush=True,
    )
    return manifest, out_df


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Wave-3.3] Device={device} | Loading Cohort-NP1500 & Cohort-B v3_base...", flush=True)
    np_v3_path = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500_v3.parquet"
    cb_v3_path = ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v3.parquet"
    if np_v3_path.is_file() and cb_v3_path.is_file():
        np_df = pd.read_parquet(np_v3_path)
        cb_df = pd.read_parquet(cb_v3_path)
        np_v3_cos, np_v3_fp = np_df["dreams_v3_cos"].to_numpy(), np_df["dreams_v3_fp"].to_numpy()
        cb_v3_cos, cb_v3_fp = cb_df["dreams_v3_cos"].to_numpy(), cb_df["dreams_v3_fp"].to_numpy()
    else:
        np_df = pd.read_parquet(COHORT_NP1500)
        cb_df = pd.read_parquet(COHORT_B_V3_BASE)
        np_z = dict(np.load(COHORT_NP1500_DREAMS, allow_pickle=True))
        cb_z = dict(np.load(COHORT_B_DREAMS, allow_pickle=True))
        np_v3_cos, np_v3_fp = score_dreams_v3_df(np_df, np_z, oof_by_fold=True, device=device)
        cb_v3_cos, cb_v3_fp = score_dreams_v3_df(cb_df, cb_z, oof_by_fold=False, device=device)
        np_df["dreams_v3_cos"] = np_v3_cos
        np_df["dreams_v3_fp"] = np_v3_fp
        cb_df["dreams_v3_cos"] = cb_v3_cos
        cb_df["dreams_v3_fp"] = cb_v3_fp
        np_df.to_parquet(np_v3_path, index=False)
        cb_df.to_parquet(cb_v3_path, index=False)

    disj = ~cb_df["in_massspecgym"].to_numpy()
    ev_np_v3 = evaluate_rankings(np_df, "dreams_v3_cos", formula_col="formula")["all"]
    ev_cb_v3 = evaluate_rankings(cb_df, "dreams_v3_cos", formula_col="formula")["msg_disjoint"]
    print(
        f"[5-Fold DreaMS v3] NP1500 OOF AUC={roc_auc_score(np_df['label'], np_v3_cos):.5f} MRR={ev_np_v3['mrr25']:.5f} Top1={ev_np_v3['top1']:.4f} | "
        f"CB_disj 5-fold ZERO-SHOT AUC={roc_auc_score(cb_df.loc[disj, 'label'], cb_v3_cos[disj]):.5f} "
        f"FP_AUC={roc_auc_score(cb_df.loc[disj, 'label'], cb_v3_fp[disj]):.5f} "
        f"MRR={ev_cb_v3['mrr25']:.5f} Top1={ev_cb_v3['top1']:.4f}",
        flush=True,
    )

    # Stage 1: Train or reuse Level-1 NP1500 Pure-MS2+Physics Core (1,500 real NPs!)
    l1_dir = ROOT / "models" / "wave3_l1_np_core"
    l1_manifest_p = l1_dir / "l1_manifest.json"
    if l1_manifest_p.is_file() and len(list(l1_dir.glob("l1_lgb_fold*_seed*.txt"))) == 15:
        l1_manifest = json.loads(l1_manifest_p.read_text(encoding="utf8"))
        X_cb_df, _, _ = build_level1_np_features(cb_df)
        X_cb = X_cb_df.to_numpy(dtype=np.float32)
        X_cb_lin = X_cb_df[l1_manifest["lin_cols"]].to_numpy(dtype=np.float32)
        cb_lgb = np.mean([lgb.Booster(model_file=str(l1_dir / fn)).predict(X_cb) for fn in l1_manifest["lgb_files"]], axis=0)
        cb_lin = np.zeros(len(cb_df), dtype=np.float64)
        for lc in l1_manifest["lin_models"]:
            cb_lin += (
                _apply_scaler(X_cb_lin, np.asarray(lc["mu"], np.float32), np.asarray(lc["sd"], np.float32))
                @ np.asarray(lc["weight"], np.float32)
            ) / len(l1_manifest["lin_models"])
        g_s = cb_df["molecule_id"].astype(str)
        s1, s2 = pd.Series(cb_lgb), pd.Series(cb_lin)
        z1 = ((s1 - s1.groupby(g_s).transform("mean")) / s1.groupby(g_s).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
        z2 = ((s2 - s2.groupby(g_s).transform("mean")) / s2.groupby(g_s).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
        cb_df = cb_df.copy()
        cb_df["np_ms2_lgb"] = cb_lgb.astype(np.float32)
        cb_df["np_ms2_lin"] = cb_lin.astype(np.float32)
        cb_df["np_ms2_core"] = (0.70 * z1 + 0.30 * z2).to_numpy(dtype=np.float32)
        print(f"[L1 NP1500 Core] Reused cached 15-booster L1 Core | CB ZERO-SHOT AUC_disj={l1_manifest['cohort_b_zeroshot']['auc_disj']:.4f}", flush=True)
    else:
        l1_manifest, np_df, cb_df = train_level1_np_core(np_df, cb_df, l1_dir)

    # Stage 2: Train & Audit S3-v3 (Super-0521 + Gated Bio) & S4-v3 (100% Pure-MS2 Fortress)
    s3_rep, s3_oof = train_level2_candidate(
        "S3_v3_super0521_dreams",
        cb_df,
        include_gated_bio=True,
        model_dir=ROOT / "models" / "s3_v3_super0521_dreams",
        oof_path=ROOT / "oof" / "s3_v3_super0521_dreams_oof.parquet",
    )
    s4_rep, s4_oof = train_level2_candidate(
        "S4_v3_pure_ms2_fortress",
        cb_df,
        include_gated_bio=False,
        model_dir=ROOT / "models" / "s4_v3_pure_ms2_fortress",
        oof_path=ROOT / "oof" / "s4_v3_pure_ms2_fortress_oof.parquet",
    )

    cand_sp = float(spearmanr(s3_oof["oof_final"], s4_oof["oof_final"]).statistic)
    summary = {
        "dreams_v3_5fold": {
            "np1500_oof_auc": round(float(roc_auc_score(np_df["label"], np_v3_cos)), 5),
            "np1500_oof_fp_auc": round(float(roc_auc_score(np_df["label"], np_v3_fp)), 5),
            "np1500_oof_mrr25": ev_np_v3["mrr25"],
            "np1500_oof_top1": ev_np_v3["top1"],
            "cb_disj_cos_auc": round(float(roc_auc_score(cb_df.loc[disj, "label"], cb_v3_cos[disj])), 5),
            "cb_disj_fp_auc": round(float(roc_auc_score(cb_df.loc[disj, "label"], cb_v3_fp[disj])), 5),
            "cb_disj_cos_mrr25": ev_cb_v3["mrr25"],
            "cb_disj_cos_top1": ev_cb_v3["top1"],
        },
        "level1_np_core": {
            "np1500_oof": l1_manifest["np1500_oof"],
            "cohort_b_zeroshot": l1_manifest["cohort_b_zeroshot"],
        },
        "S3_v3": s3_rep,
        "S4_v3": s4_rep,
        "diversity_s3_vs_s4_spearman": round(cand_sp, 5),
    }
    rep_dir = ROOT / "experiments" / "wave3-final"
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[Wave-3.3 DONE] Report written -> {rep_dir / 'report.json'} | S3 vs S4 score Spearman={cand_sp:.4f}", flush=True)


if __name__ == "__main__":
    main()
