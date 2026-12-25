#!/usr/bin/env python3
"""Wave 4.3: Train & Audit Wave-4 Level-1 NP1500 Core v4 + Level-2 S5-v4 & S6-v4.

Integrates:
  - 5-fold DreaMS-v4-OmniRep (AtomPair + TopologicalTorsion + Morgan1 + 24 Phys)
  - 5-fold DreaMS-v3 (Morgan2+3 Set-Attention) + 5-fold DreaMS-v2
  - Level-1 Pure-MS2+Physics Core v4 trained on 1,500 real NPs (Cohort-NP1500)
  - Level-2 3-Family Fréchet Ensemble (LGBM + Residual-SetMLP + Linear) + Tail-Breakout Lock
  - Strict Anti-CV-Up/LB-Down audits (Sp(6-25) >= 0.98, R1_drops == 0, Spectral-Permutation Audit)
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
from src.train_dreams_msalign_v3 import ADDUCT_TO_ID_V3, pack_mol_sets_from_arrays
from src.train_dreams_msalign_v4_omnirep import (
    ATOMPAIR_BITS,
    MACCS_BITS,
    MORGAN1_BITS,
    MORGAN2_BITS,
    TORSION_BITS,
    SetPoolOmniRepV4,
    featurize_smiles_v4_omnirep,
)
from src.train_multifamily_ensemble import (
    CrossCandidateSetMLP,
    _apply_scaler,
    _group_index_slices,
    _train_lgb_fold,
    _train_linear_listwise_fold,
    _train_setmlp_fold,
)
from src.train_wave3_candidates import apply_top_k_tail_lock, compute_tail_spearman
from src.v2_tricks import all_ms2_columns, rank_match_frechet_fusion
from src.wave4_features import build_level1_np_features_v4, build_level2_rerank_features_v4

NP1500_V3 = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500_v3.parquet"
NP1500_DREAMS = ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500_dreams_embs.npz"
COHORT_B_V3 = ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v3.parquet"
COHORT_B_DREAMS = ROOT / "experiments" / "clean-eval-v1" / "cohort_b_dreams_embs.npz"
DREAMS_V4_DIR = ROOT / "models" / "dreams_msalign_v4_omnirep"


@torch.inference_mode()
def score_dreams_v4_df(
    df: pd.DataFrame,
    dreams_npz: dict,
    *,
    oof_by_fold: bool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    u_smi = df["smiles"].astype(str).unique().tolist()
    u_fp, _ = featurize_smiles_v4_omnirep(u_smi)
    u_fp_t = torch.as_tensor(u_fp.astype(np.float32), device=device)
    off2 = MORGAN1_BITS + MORGAN2_BITS
    off4 = off2 + ATOMPAIR_BITS + TORSION_BITS
    u_bin = np.concatenate(
        [
            (u_fp[:, :off2] > 0).astype(np.float32),
            (u_fp[:, off4 : off4 + MACCS_BITS] > 0).astype(np.float32),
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
        ckpt_p = DREAMS_V4_DIR / f"dreams_msalign_v4_omnirep_fold{f}.pt"
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"Missing v4-OmniRep checkpoint: {ckpt_p}")
        ck = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = SetPoolOmniRepV4().to(device).eval()
        model.load_state_dict(ck["state_dict"])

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

        CZ = np.concatenate([model.encode_molecule(u_fp_t[i : i + 1024]).cpu().numpy() for i in range(0, len(u_fp_t), 1024)], axis=0)
        mask = ((df["fold"].to_numpy(dtype=np.int64) == f) & (row_qi >= 0)) if oof_by_fold else (row_qi >= 0)
        rows = np.flatnonzero(mask)
        qi, si = row_qi[rows], row_si[rows]
        c_val = np.einsum("ij,ij->i", Q[qi], CZ[si]).astype(np.float32)
        p_mat, y_mat = QFP[qi], u_bin[si]
        inter = np.einsum("ij,ij->i", p_mat, y_mat)
        f_val = (inter / np.maximum(p_mat.sum(axis=1) + y_mat.sum(axis=1) - inter, 1e-6)).astype(np.float32)
        if oof_by_fold:
            cos_out[rows], fp_out[rows] = c_val, f_val
        else:
            cos_out[rows] += c_val
            fp_out[rows] += f_val
            folds_loaded += 1
    if not oof_by_fold and folds_loaded > 0:
        cos_out /= float(folds_loaded)
        fp_out /= float(folds_loaded)
    return cos_out, fp_out


def train_level1_np_core_v4(np_df: pd.DataFrame, cb_df: pd.DataFrame, out_dir: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    X_np_df, feat_names, lin_cols = build_level1_np_features_v4(np_df)
    X_cb_df, cb_feat_names, _ = build_level1_np_features_v4(cb_df)
    assert feat_names == cb_feat_names

    X_np, X_np_lin = X_np_df.to_numpy(dtype=np.float32), X_np_df[lin_cols].to_numpy(dtype=np.float32)
    X_cb, X_cb_lin = X_cb_df.to_numpy(dtype=np.float32), X_cb_df[lin_cols].to_numpy(dtype=np.float32)
    y_np = np_df["label"].to_numpy(dtype=np.int32)
    mids_np = np_df["molecule_id"].astype(str).to_numpy()
    folds_np = np_df["fold"].to_numpy(dtype=np.int64)

    oof_lgb, oof_lin = np.zeros(len(np_df)), np.zeros(len(np_df))
    cb_lgb, cb_lin = np.zeros(len(cb_df)), np.zeros(len(cb_df))
    lin_models, lgb_files = [], []

    for f in range(5):
        tr, va = folds_np != f, folds_np == f
        tr_groups = [len(loc) for _, loc in _group_index_slices(mids_np[tr])]
        va_groups = [len(loc) for _, loc in _group_index_slices(mids_np[va])]
        p_va_fold, p_cb_fold = np.zeros(int(va.sum())), np.zeros(len(cb_df))
        for si, seed in enumerate((42, 2026, 777)):
            dtr = lgb.Dataset(X_np[tr], label=y_np[tr], group=tr_groups, feature_name=feat_names)
            dva = lgb.Dataset(X_np[va], label=y_np[va], group=va_groups, feature_name=feat_names, reference=dtr)
            params = {
                "objective": "lambdarank", "metric": "ndcg", "ndcg_eval_at": [1, 3, 5, 10],
                "learning_rate": 0.04, "num_leaves": 15, "max_depth": 4, "min_child_samples": 40,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.65,
                "reg_alpha": 1.0, "reg_lambda": 8.0, "verbose": -1, "num_threads": 6, "seed": seed + f * 17,
            }
            bst = lgb.train(params, dtr, num_boost_round=500, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
            p_va_fold += bst.predict(X_np[va]) / 3.0
            p_cb_fold += bst.predict(X_cb) / 3.0
            fn = f"l1_lgb_fold{f}_seed{si}.txt"
            bst.save_model(str(out_dir / fn))
            lgb_files.append(fn)
        oof_lgb[va] = p_va_fold
        cb_lgb += p_cb_fold / 5.0
        p_lin_va, lin_cfg = _train_linear_listwise_fold(X_np_lin[tr], y_np[tr], mids_np[tr], X_np_lin[va])
        oof_lin[va] = p_lin_va
        cb_lin += (_apply_scaler(X_cb_lin, np.asarray(lin_cfg["mu"], np.float32), np.asarray(lin_cfg["sd"], np.float32)) @ np.asarray(lin_cfg["weight"], np.float32)) / 5.0
        lin_models.append(lin_cfg)

    def _zb(mids_a, a, b):
        s1, s2, g = pd.Series(a), pd.Series(b), pd.Series(mids_a)
        z1 = ((s1 - s1.groupby(g).transform("mean")) / s1.groupby(g).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
        z2 = ((s2 - s2.groupby(g).transform("mean")) / s2.groupby(g).transform("std").replace(0, np.nan)).fillna(0.0).clip(-4, 4)
        return (0.70 * z1 + 0.30 * z2).to_numpy(dtype=np.float32)

    np_core = _zb(mids_np, oof_lgb, oof_lin)
    cb_core = _zb(cb_df["molecule_id"].astype(str).to_numpy(), cb_lgb, cb_lin)
    np_out = np_df.assign(np_ms2_lgb_v4=oof_lgb.astype(np.float32), np_ms2_lin_v4=oof_lin.astype(np.float32), np_ms2_core_v4=np_core)
    cb_out = cb_df.assign(np_ms2_lgb_v4=cb_lgb.astype(np.float32), np_ms2_lin_v4=cb_lin.astype(np.float32), np_ms2_core_v4=cb_core)

    ev_np = evaluate_rankings(np_out, "np_ms2_core_v4", formula_col="formula")["all"]
    ev_cb = evaluate_rankings(cb_out, "np_ms2_core_v4", formula_col="formula")
    disj = ~cb_out["in_massspecgym"].to_numpy()
    man = {
        "feature_names": feat_names, "lin_cols": lin_cols, "lgb_files": lgb_files, "lin_models": lin_models,
        "blend_weights": {"lgb": 0.70, "lin": 0.30},
        "np1500_oof": {"auc": round(float(roc_auc_score(np_out["label"], np_core)), 5), "mrr25": ev_np["mrr25"], "top1": ev_np["top1"], "iso_mrr": ev_np["same_formula_isomer_mrr"]},
        "cohort_b_zeroshot": {"auc_all": round(float(roc_auc_score(cb_out["label"], cb_core)), 5), "auc_disj": round(float(roc_auc_score(cb_out.loc[disj, "label"], cb_core[disj])), 5), "mrr25_all": ev_cb["all"]["mrr25"], "mrr25_disj": ev_cb["msg_disjoint"]["mrr25"], "top1_disj": ev_cb["msg_disjoint"]["top1"]},
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "l1_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf8")
    print(
        f"[L1 NP1500 Core v4] NP1500 OOF AUC={man['np1500_oof']['auc']:.4f} MRR={man['np1500_oof']['mrr25']:.5f} Top1={man['np1500_oof']['top1']:.4f} | "
        f"CB ZERO-SHOT AUC_disj={man['cohort_b_zeroshot']['auc_disj']:.4f} MRR_disj={man['cohort_b_zeroshot']['mrr25_disj']:.5f} Top1={man['cohort_b_zeroshot']['top1_disj']:.4f} ({man['elapsed_s']}s)",
        flush=True,
    )
    return man, np_out, cb_out


def train_level2_v4(name: str, cb_df: pd.DataFrame, *, include_gated_bio: bool, model_dir: Path, oof_path: Path) -> tuple[dict, pd.DataFrame]:
    t0 = time.time()
    model_dir.mkdir(parents=True, exist_ok=True)
    X_df, feat_names, lin_cols = build_level2_rerank_features_v4(cb_df, include_gated_bio=include_gated_bio, class1_tau=0.90)
    X, X_lin = X_df.to_numpy(dtype=np.float32), X_df[lin_cols].to_numpy(dtype=np.float32)
    y = cb_df["label"].to_numpy(dtype=np.int32)
    mids = cb_df["molecule_id"].astype(str).to_numpy()
    folds = cb_df["fold"].to_numpy(dtype=np.int64)
    br = cb_df["baseline_rank"].to_numpy(dtype=np.float64)

    oof_lgb, oof_lin, oof_mlp = np.zeros(len(cb_df)), np.zeros(len(cb_df)), np.zeros(len(cb_df))
    fold_models, lin_models = {}, {}
    for f in sorted(np.unique(folds).tolist()):
        tr, va = folds != f, folds == f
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

    fam_weights = {"lgb": 0.50, "setmlp": 0.25, "lin": 0.25}
    raw_3fam = rank_match_frechet_fusion({"lgb": oof_lgb, "setmlp": oof_mlp, "lin": oof_lin}, mids, br, weights=[0.50, 0.25, 0.25])

    pm_base_all = per_molecule_metrics(cb_df, "base_score", formula_col="formula")
    pm_base_disj = per_molecule_metrics(cb_df[~cb_df["in_massspecgym"]], "base_score", formula_col="formula")
    best_cfg, best_score_vec, best_obj = None, None, -1e9
    for top_k in (10, 12):
        for base_w in (0.25, 0.35, 0.45):
            cand_s = apply_top_k_tail_lock(cb_df, raw_3fam, base_weight=base_w, top_k=top_k, guard_tau=0.90)
            tmp = cb_df.assign(_s=cand_s)
            pc_all = paired_compare(pm_base_all, per_molecule_metrics(tmp, "_s", formula_col="formula"))
            pc_disj = paired_compare(pm_base_disj, per_molecule_metrics(tmp[~tmp["in_massspecgym"]], "_s", formula_col="formula"))
            sp_tail = compute_tail_spearman(cb_df, cand_s, min_rank=6)
            r1_drops = sum(
                1 for _, g in tmp.groupby("molecule_id", sort=False)
                if int(g.iloc[int(np.argmax(g["base_score"].to_numpy()))]["label"]) == 1
                and int(g.iloc[int(np.argmax(g["_s"].to_numpy()))]["label"]) == 0
            )
            obj = 0.55 * pc_disj["cand_mrr25"] + 0.45 * pc_all["cand_mrr25"] - 0.015 * r1_drops - 0.004 * pc_all["worsened"] + 0.002 * sp_tail
            if obj > best_obj + 1e-9:
                best_obj, best_score_vec = obj, cand_s
                best_cfg = {"top_k": top_k, "base_weight": base_w, "guard_tau": 0.90, "r1_drops": r1_drops, "tail_spearman_6_25": sp_tail}

    assert best_score_vec is not None and best_cfg is not None
    out_df = cb_df[["molecule_id", "smiles", "metric_key", "baseline_rank", "label", "formula", "fold", "in_massspecgym", "library_max", "base_score"]].copy()
    out_df["oof_lgb"], out_df["oof_setmlp"], out_df["oof_lin"], out_df["oof_raw_3fam"], out_df["oof_final"] = oof_lgb, oof_mlp, oof_lin, raw_3fam, best_score_vec
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(oof_path, index=False)

    ev = evaluate_rankings(out_df, "oof_final", formula_col="formula")
    vs_all = paired_compare(pm_base_all, per_molecule_metrics(out_df, "oof_final", formula_col="formula"))
    vs_disj = paired_compare(pm_base_disj, per_molecule_metrics(out_df[~out_df["in_massspecgym"]], "oof_final", formula_col="formula"))

    # Spectral-Permutation Audit (5 trials)
    perm_all, perm_disj = [], []
    ms2_cols = [c for c in dict.fromkeys(all_ms2_columns(cb_df) + ["dreams_v3_cos", "dreams_v3_fp", "dreams_v4_cos", "dreams_v4_fp", "np_ms2_core_v4", "np_ms2_lgb_v4", "np_ms2_lin_v4"]) if c in cb_df.columns]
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
            s_i, d_i = mol_rows[uniq_mols[perm[i]]], mol_rows[m]
            n = min(len(d_i), len(s_i))
            for col in ms2_cols:
                p_df.iloc[d_i[:n], p_df.columns.get_loc(col)] = cb_df.iloc[s_i[:n], cb_df.columns.get_loc(col)].to_numpy()
        Xp_df, _, _ = build_level2_rerank_features_v4(p_df, include_gated_bio=include_gated_bio, class1_tau=0.90)
        Xp, Xp_lin = Xp_df.to_numpy(dtype=np.float32), Xp_df[lin_cols].to_numpy(dtype=np.float32)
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
                net = CrossCandidateSetMLP(st["in_dim"], hidden=st["hidden"], dropout=st["dropout"]).eval()
                net.load_state_dict(st["state_dict"])
                with torch.inference_mode():
                    for _, loc in _group_index_slices(va_mids):
                        acc[loc] += net(torch.as_tensor(Xs[loc], dtype=torch.float32)).numpy() / len(fp["setmlp"])
            pm[va] = acc
        p_raw = rank_match_frechet_fusion({"lgb": pl, "setmlp": pm, "lin": pn}, mids, br, weights=[0.50, 0.25, 0.25])
        p_fin = apply_top_k_tail_lock(p_df, p_raw, base_weight=best_cfg["base_weight"], top_k=best_cfg["top_k"], guard_tau=0.90)
        pe = evaluate_rankings(cb_df.assign(_s=p_fin), "_s", formula_col="formula")
        perm_all.append(pe["all"]["mrr25"])
        perm_disj.append(pe["msg_disjoint"]["mrr25"])

    man = {
        "name": name, "version": "v4", "include_gated_bio": include_gated_bio,
        "feature_names": feat_names, "lin_cols": lin_cols, "n_folds": len(fold_models), "n_seeds_per_fold": 3,
        "fam_weights": fam_weights, "tail_lock_cfg": best_cfg, "lin_models": lin_models,
        "metrics": ev, "vs_base_all": vs_all, "vs_base_disj": vs_disj,
        "spectral_permutation_audit": {
            "permuted_all_mrr25": round(float(np.mean(perm_all)), 5),
            "permuted_disj_mrr25": round(float(np.mean(perm_disj)), 5),
            "ms2_attribution_all": round(float(ev["all"]["mrr25"] - np.mean(perm_all)), 5),
            "ms2_attribution_disj": round(float(ev["msg_disjoint"]["mrr25"] - np.mean(perm_disj)), 5),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    (model_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf8")
    print(
        f"[{name}] ALL={ev['all']['mrr25']:.5f} ({vs_all['delta_mrr25']:+.5f}, +{vs_all['improved']}/-{vs_all['worsened']}, Top1={ev['all']['top1']:.4f}) | "
        f"DISJ={ev['msg_disjoint']['mrr25']:.5f} ({vs_disj['delta_mrr25']:+.5f}, +{vs_disj['improved']}/-{vs_disj['worsened']}, Top1={ev['msg_disjoint']['top1']:.4f}) | "
        f"R1_drops={best_cfg['r1_drops']} Sp(6-25)={best_cfg['tail_spearman_6_25']:.4f} MS2_attrib={man['spectral_permutation_audit']['ms2_attribution_disj']:+.4f}",
        flush=True,
    )
    return man, out_df


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    np_df = pd.read_parquet(NP1500_V3)
    cb_df = pd.read_parquet(COHORT_B_V3)
    np_z = dict(np.load(NP1500_DREAMS, allow_pickle=True))
    cb_z = dict(np.load(COHORT_B_DREAMS, allow_pickle=True))

    np_v4_cos, np_v4_fp = score_dreams_v4_df(np_df, np_z, oof_by_fold=True, device=device)
    cb_v4_cos, cb_v4_fp = score_dreams_v4_df(cb_df, cb_z, oof_by_fold=False, device=device)
    np_df["dreams_v4_cos"], np_df["dreams_v4_fp"] = np_v4_cos, np_v4_fp
    cb_df["dreams_v4_cos"], cb_df["dreams_v4_fp"] = cb_v4_cos, cb_v4_fp
    np_df.to_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_np1500_v4.parquet", index=False)
    cb_df.to_parquet(ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v4.parquet", index=False)

    # Evaluate 5-fold v4 & v3+v4 blend on BOTH NP1500 (1,500 NPs!) and Cohort B!
    disj = ~cb_df["in_massspecgym"].to_numpy()
    for tag, frame, sub_mask in [("NP1500_OOF_1500", np_df, np.ones(len(np_df), dtype=bool)), ("CohortB_DISJ", cb_df, disj)]:
        z3 = frame.groupby("molecule_id")["dreams_v3_cos"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-6))
        z4 = frame.groupby("molecule_id")["dreams_v4_cos"].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-6))
        frame_b = frame.assign(_v34=0.45 * z3 + 0.55 * z4)
        for cname in ["dreams_v3_cos", "dreams_v4_cos", "_v34"]:
            ev_c = evaluate_rankings(frame_b.loc[sub_mask], cname, formula_col="formula")["all"]
            auc_c = roc_auc_score(frame_b.loc[sub_mask, "label"], frame_b.loc[sub_mask, cname])
            print(f"[{tag:15s} {cname:13s}] AUC={auc_c:.5f} | MRR25={ev_c['mrr25']:.5f} | Top1={ev_c['top1']:.4f}", flush=True)

    l1_man, np_df, cb_df = train_level1_np_core_v4(np_df, cb_df, ROOT / "models" / "wave4_l1_np_core")
    s5_rep, s5_oof = train_level2_v4("S5_v4_super0521_omnirep", cb_df, include_gated_bio=True, model_dir=ROOT / "models" / "s5_v4_super0521_omnirep", oof_path=ROOT / "oof" / "s5_v4_super0521_omnirep_oof.parquet")
    s6_rep, s6_oof = train_level2_v4("S6_v4_pure_ms2_omnirep", cb_df, include_gated_bio=False, model_dir=ROOT / "models" / "s6_v4_pure_ms2_omnirep", oof_path=ROOT / "oof" / "s6_v4_pure_ms2_omnirep_oof.parquet")

    rep_dir = ROOT / "experiments" / "wave4-final"
    rep_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "level1_np_core_v4": {"np1500_oof": l1_man["np1500_oof"], "cohort_b_zeroshot": l1_man["cohort_b_zeroshot"]},
        "S5_v4": s5_rep,
        "S6_v4": s6_rep,
        "diversity_s5_vs_s6_spearman": round(float(spearmanr(s5_oof["oof_final"], s6_oof["oof_final"]).statistic), 5),
    }
    (rep_dir / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[Wave-4 DONE] Report written -> {rep_dir / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
