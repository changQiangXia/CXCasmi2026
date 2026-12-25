#!/usr/bin/env python3
"""Evaluate trained 5-fold `DreaMS-v6-254M` (B1 Warm-Start) on untouched Cohort B DISJ (Pure FP32 + ce_strat k=16)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.clean_eval import evaluate_rankings
from src.dreams_v5_arch import DreaMSV5TunedNet
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.train_dreams_v6_warmstart import _sel_ce_strat
from src.wave3_runtime import _extract_dreams_backbone_embeddings
from src.wave5_runtime import _featurize_skip_fp_2751_rt, _prepare_wave5_spec_tensors

NP_DIR = ROOT / "experiments" / "clean-eval-v2"
PANEL_TEST = ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets" / "sanpier-catalogue-experiment-saner" / "catalogue_replay_checkpoint" / "panel" / "test.parquet"
MODEL_DIR = ROOT / "models" / "dreams_v6_254m"
OUT_EXP = ROOT / "experiments" / "dreams-v6-254m"


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cb = pd.read_parquet(NP_DIR / "cohort_b_v4.parquet")
    qs = pd.read_parquet(PANEL_TEST)
    qs = qs[qs["molecule_id"].astype(str).isin(set(cb["molecule_id"].astype(str)))].reset_index(drop=True)

    roots = [ROOT / "notebooks" / "repro" / "strongest-0.517" / "input" / "datasets", ROOT / "models"]
    spec_embs = _extract_dreams_backbone_embeddings(qs, roots, device)
    sp = _prepare_wave5_spec_tensors(qs)

    u_smis = cb["smiles"].astype(str).unique().tolist()
    smi2i = {s: i for i, s in enumerate(u_smis)}
    row_si = cb["smiles"].astype(str).map(smi2i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)
    skip_fp = _featurize_skip_fp_2751_rt(u_smis)

    mids = cb["molecule_id"].astype(str).unique().tolist()
    mid2i = {m: i for i, m in enumerate(mids)}
    row_qi = cb["molecule_id"].astype(str).map(mid2i).to_numpy(dtype=np.int64)
    N_m = len(mids)
    max_k = 16
    se = np.zeros((N_m, max_k, 1024), dtype=np.float32)
    ce_ev = np.zeros((N_m, max_k), dtype=np.float32)
    ce_val = np.zeros((N_m, max_k), dtype=np.float32)
    pol = np.zeros((N_m, max_k), dtype=np.int64)
    ad = np.zeros((N_m, max_k), dtype=np.int64)
    inst = np.zeros((N_m, max_k), dtype=np.int64)
    sc = np.zeros((N_m, max_k, 6), dtype=np.float32)
    hmz = np.zeros((N_m, max_k, 16), dtype=np.float32)
    vmask = np.zeros((N_m, max_k), dtype=bool)
    m_pos = np.zeros((N_m, 1024), dtype=np.float32)
    m_neg = np.zeros((N_m, 1024), dtype=np.float32)
    has_pos = np.zeros(N_m, dtype=bool)
    has_neg = np.zeros(N_m, dtype=bool)
    has_any = np.zeros(N_m, dtype=bool)

    for bi, m in enumerate(mids):
        s_all = sp["mid_to_specs"].get(m, np.zeros(0, dtype=np.int64))
        if len(s_all) == 0:
            vmask[bi, 0] = True
            continue
        has_any[bi] = True
        if len(s_all) > max_k:
            ps = s_all[sp["pol"][s_all] == 0]
            ns = s_all[sp["pol"][s_all] == 1]
            if len(ps) > 0 and len(ns) > 0:
                kn = min(len(ns), max(1, max_k // 2))
                kp = min(len(ps), max_k - kn)
                sel = np.concatenate([_sel_ce_strat(ps, sp["ce_ev"], kp), _sel_ce_strat(ns, sp["ce_ev"], kn)])
            else:
                sel = _sel_ce_strat(s_all, sp["ce_ev"], max_k)
        else:
            sel = s_all
        L = len(sel)
        embs = spec_embs[sel].astype(np.float32)
        p_arr = sp["pol"][sel]
        se[bi, :L] = embs
        ce_ev[bi, :L] = sp["ce_ev"][sel]
        ce_val[bi, :L] = sp["ce_valid"][sel]
        pol[bi, :L] = p_arr
        ad[bi, :L] = sp["ad"][sel]
        inst[bi, :L] = sp["inst"][sel]
        sc[bi, :L] = sp["scalars"][sel]
        hmz[bi, :L] = sp["high_mz"][sel]
        vmask[bi, :L] = True
        if np.any(p_arr == 0):
            has_pos[bi] = True; m_pos[bi] = embs[p_arr == 0].mean(axis=0)
        if np.any(p_arr == 1):
            has_neg[bi] = True; m_neg[bi] = embs[p_arr == 1].mean(axis=0)

    ckpts = sorted(MODEL_DIR.glob("dreams_v6_254m_fold*.pt"))
    assert len(ckpts) == 5, f"Expected 5 checkpoints in {MODEL_DIR}, found {len(ckpts)}"
    cos_ens = np.zeros(len(cb), dtype=np.float64)
    for cp in ckpts:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        model = DreaMSV5TunedNet(base_dreams_model=None, embed_dim=512, set_dim=768, gine_dim=256, gine_layers=5, dropout=0.15).to(device).eval()
        model.load_state_dict(ck["state_dict"])
        qz_p = []
        for i in range(0, N_m, 256):
            qz, _ = model.encode_spectrum_set(
                torch.as_tensor(se[i : i + 256], device=device),
                torch.as_tensor(ce_ev[i : i + 256], device=device),
                torch.as_tensor(ce_val[i : i + 256], device=device),
                torch.as_tensor(pol[i : i + 256], device=device),
                torch.as_tensor(ad[i : i + 256], device=device),
                torch.as_tensor(inst[i : i + 256], device=device),
                torch.as_tensor(sc[i : i + 256], device=device),
                torch.as_tensor(hmz[i : i + 256], device=device),
                torch.as_tensor(vmask[i : i + 256], device=device),
                merged_pos_emb=torch.as_tensor(m_pos[i : i + 256], device=device),
                merged_neg_emb=torch.as_tensor(m_neg[i : i + 256], device=device),
                has_pos=torch.as_tensor(has_pos[i : i + 256], device=device),
                has_neg=torch.as_tensor(has_neg[i : i + 256], device=device),
            )
            qz_p.append(qz.cpu().numpy())
        Q = np.concatenate(qz_p, axis=0)
        Q[~has_any] = 0.0
        cz_p = []
        for i in range(0, len(u_smis), 512):
            idx = np.arange(i, min(i + 512, len(u_smis)), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
            sf = torch.as_tensor(skip_fp[idx], dtype=torch.float32, device=device)
            cz_p.append(model.encode_molecules(gb, sf).cpu().numpy())
        CZ = np.concatenate(cz_p, axis=0)
        cos_ens += np.einsum("ij,ij->i", Q[row_qi], CZ[row_si]) / 5.0

    OUT_EXP.mkdir(parents=True, exist_ok=True)
    out_df = cb[["molecule_id", "smiles", "label", "in_massspecgym"]].copy()
    out_df["dreams_v6_cos"] = cos_ens.astype(np.float32)
    out_df.to_parquet(OUT_EXP / "cohort_b_preds.parquet", index=False)

    ev = evaluate_rankings(cb.assign(_s=cos_ens), "_s")
    disj = ~cb["in_massspecgym"].to_numpy(dtype=bool)
    auc_d = float(roc_auc_score(cb.loc[disj, "label"], cos_ens[disj]))
    v5_cb = pd.read_parquet(ROOT / "experiments" / "dreams-v5-fast-gine" / "cohort_b_preds.parquet")["dreams_v5_cos"].to_numpy()
    ev5 = evaluate_rankings(cb.assign(_s=v5_cb), "_s")
    print(
        f"[DreaMS-v6-254M 5-Fold Pure-FP32 CB Audit ({time.time()-t0:.1f}s)]\n"
        f"  [DreaMS-v5 Base] ALL={ev5['all']['mrr25']:.5f} | DISJ={ev5['msg_disjoint']['mrr25']:.5f} Top1={ev5['msg_disjoint']['top1']:.4f}\n"
        f"  [DreaMS-v6 B1  ] ALL={ev['all']['mrr25']:.5f} | DISJ={ev['msg_disjoint']['mrr25']:.5f} Top1={ev['msg_disjoint']['top1']:.4f} AUC={auc_d:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
