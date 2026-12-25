#!/usr/bin/env python3
"""Wave-7 Track C Pilot B: `DreaMS-v4` Hard-Negative Listwise + In-Batch InfoNCE Fine-Tuning.

Reuses the zero-leak hard-isomer training cache (`hard_train_fold{f}_n12000_k15_nw2.5_mt0.45.parquet`),
warm-starts `SetPoolOmniRepV4` from `dreams_msalign_v4_omnirep_fold{f}.pt`, checks strict Epoch-0 parity
against `HardIso-timsTOF-500-v2`, and trains with Listwise CE + Margin + In-Batch InfoNCE + L2-SP
so global cosine geometry stays calibrated while sharpening near-isomer separation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from src.train_dreams_msalign_v3 import ADDUCT_TO_ID_V3, pack_mol_sets_from_arrays
from src.train_dreams_msalign_v4_omnirep import SetPoolOmniRepV4, featurize_smiles_v4_omnirep
from src.wave5_debiased_fusion import compute_weighted_mrr, safe_group_z
from scripts.build_hardiso_timstof500 import _prepare_spec_pack_from_store
from src.mol_graph_cache import build_packed_graph_store
from src.wave6_runtime import _choose_mol_specs
from src.finetune_flare_v2_hardiso import evaluate_hardiso_fold

W5_DIR = ROOT / "data" / "wave5_165m"
HARDISO_DIR = ROOT / "experiments" / "hardiso-timstof500-v2"


def _featurize_parallel_v4(smiles_list: list[str], workers: int = 6) -> np.ndarray:
    chunks = [smiles_list[i : i + 2500] for i in range(0, len(smiles_list), 2500)]
    fps = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for fp_p, _ in ex.map(featurize_smiles_v4_omnirep, chunks):
            fps.append(fp_p)
    return np.concatenate(fps, axis=0)


@torch.inference_mode()
def _eval_v4_hardiso(
    model: SetPoolOmniRepV4,
    val_cand: pd.DataFrame,
    val_fp_t: torch.Tensor,
    val_row_si: np.ndarray,
    val_rq: np.ndarray,
    p_emb: np.ndarray,
    p_ad: np.ndarray,
    p_md: np.ndarray,
    p_mz: np.ndarray,
    p_mask: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    Q = np.concatenate(
        [
            model.encode_spectrum_set(
                torch.as_tensor(p_emb[i : i + 256], device=device),
                torch.as_tensor(p_ad[i : i + 256], device=device),
                torch.as_tensor(p_md[i : i + 256], device=device),
                torch.as_tensor(p_mz[i : i + 256], device=device),
                torch.as_tensor(p_mask[i : i + 256], device=device),
            )[0].cpu().numpy()
            for i in range(0, len(p_emb), 256)
        ],
        axis=0,
    )
    CZ = np.concatenate(
        [model.encode_molecule(val_fp_t[i : i + 1024]).cpu().numpy() for i in range(0, len(val_fp_t), 1024)],
        axis=0,
    )
    scores = np.einsum("ij,ij->i", Q[val_rq], CZ[val_row_si]).astype(np.float32)

    mids_arr = val_cand["molecule_id"].astype(str).to_numpy()
    labels_arr = val_cand["label"].to_numpy(dtype=np.int64)
    hi_mask = (val_cand["max_peaks"] >= 150).to_numpy()
    neg_mask = (val_cand["polarity_stratum"] == "neg_only").to_numpy()
    mrr_all, rr_all = compute_weighted_mrr(mids_arr, labels_arr, scores.astype(np.float64))
    mrr_hi, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], scores[hi_mask].astype(np.float64))
    mrr_neg = 0.0
    if np.any(neg_mask):
        mrr_neg, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], scores[neg_mask].astype(np.float64))
    return {
        "mrr25": round(float(mrr_all), 5),
        "top1": round(float((rr_all == 1.0).mean()), 4),
        "high_peak_mrr25": round(float(mrr_hi), 5),
        "neg_only_mrr25": round(float(mrr_neg), 5),
    }, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-mols", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--l2sp-lambda", type=float, default=1.0e-3)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument(
        "--train-cache",
        type=str,
        default="",
    )
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "models" / "dreams_v4_hardiso"))
    args = parser.parse_args()

    t0 = time.time()
    f = int(args.fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cache_p = Path(args.train_cache) if args.train_cache else (HARDISO_DIR / f"hard_train_fold{f}_n12000_k15_nw2.5_mt0.45.parquet")
    assert cache_p.is_file(), f"Missing hard-isomer training cache: {cache_p}"
    train_df = pd.read_parquet(cache_p)
    assert not (train_df["fold_scaffold"] == f).any(), "Fold leakage!"

    w5_meta = pd.read_parquet(W5_DIR / "meta.parquet")
    dreams_mm = np.load(W5_DIR / "dreams_embs_fp16.npy", mmap_mode="r")
    hard_cand_all = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500.parquet")
    hard_spec_all = pd.read_parquet(HARDISO_DIR / "hardiso_timstof500_spec_idx.parquet")
    assert len(set(train_df["scorer_key"].astype(str)) & set(hard_cand_all["true_key"].astype(str))) == 0

    # 1. Pack Fold-f HardIso-v2 validation data (exact parity with build_hardiso_timstof500.py)
    val_cand = hard_cand_all[hard_cand_all["fold"] == f].reset_index(drop=True)
    val_mids_set = set(val_cand["molecule_id"].astype(str))
    val_spec_df = hard_spec_all[hard_spec_all["molecule_id"].astype(str).isin(val_mids_set)].reset_index(drop=True)
    v_sidx = val_spec_df["spec_idx"].to_numpy(dtype=np.int64)
    v_rows = w5_meta.iloc[v_sidx]
    v_embs = np.asarray(dreams_mm[v_sidx], dtype=np.float32)
    v_ad = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in v_rows["adduct"]], dtype=np.int64)
    v_md = np.where(v_rows["ionization_mode"].astype(str).str.lower().str.contains("neg"), -1.0, 1.0).astype(np.float32)
    v_lmz = (np.log1p(np.maximum(v_rows["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)
    u_vids, vp_emb, vp_ad, vp_md, vp_mz, vp_mask = pack_mol_sets_from_arrays(
        val_spec_df["molecule_id"].astype(str).to_numpy(), v_embs, v_ad, v_md, v_lmz, max_k=16
    )
    vid2q = {u: i for i, u in enumerate(u_vids)}
    val_rq = val_cand["molecule_id"].astype(str).map(vid2q).to_numpy(dtype=np.int64)
    u_val_smis = val_cand["smiles"].astype(str).unique().tolist()
    vsmi2i = {s: i for i, s in enumerate(u_val_smis)}
    val_row_si = val_cand["smiles"].astype(str).map(vsmi2i).to_numpy(dtype=np.int64)
    val_fp, _ = featurize_smiles_v4_omnirep(u_val_smis)
    val_fp_t = torch.as_tensor(val_fp.astype(np.float32), device=device)

    # 2. Pack training spectrum sets & compute OmniRep FPs for train SMILES
    tr_keys = train_df["scorer_key"].astype(str).tolist()
    tr_key_set = set(tr_keys)
    tof_sub = w5_meta[(w5_meta["instrument_group"] == "timsTOF") & (w5_meta["scorer_key"].astype(str).isin(tr_key_set))]
    t_sidx = tof_sub["spec_idx"].to_numpy(dtype=np.int64)
    t_embs = np.asarray(dreams_mm[t_sidx], dtype=np.float32)
    t_ad = np.array([ADDUCT_TO_ID_V3.get(str(a), ADDUCT_TO_ID_V3["OTHER"]) for a in tof_sub["adduct"]], dtype=np.int64)
    t_md = np.where(tof_sub["ionization_mode"].astype(str).str.lower().str.contains("neg"), -1.0, 1.0).astype(np.float32)
    t_lmz = (np.log1p(np.maximum(tof_sub["precursor_mz"].to_numpy(dtype=np.float32), 0.0)) / 8.0).astype(np.float32)
    u_tkeys, tp_emb, tp_ad, tp_md, tp_mz, tp_mask = pack_mol_sets_from_arrays(
        tof_sub["scorer_key"].astype(str).to_numpy(), t_embs, t_ad, t_md, t_lmz, max_k=16
    )
    tk2i = {k: i for i, k in enumerate(u_tkeys)}
    tr_qi = np.array([tk2i[k] for k in tr_keys], dtype=np.int64)

    decoy_lists = [json.loads(s) for s in train_df["decoy_smiles_json"].tolist()]
    true_smis = train_df["smiles"].astype(str).tolist()
    u_tr_smis = list(dict.fromkeys(true_smis + [sm for d in decoy_lists for sm in d]))
    tsmi2i = {s: i for i, s in enumerate(u_tr_smis)}
    k_neg = len(decoy_lists[0])
    cand_fi_mat = np.zeros((len(train_df), 1 + k_neg), dtype=np.int64)
    for ri, (ts, ds) in enumerate(zip(true_smis, decoy_lists)):
        cand_fi_mat[ri, 0] = tsmi2i[ts]
        for j, dsm in enumerate(ds):
            cand_fi_mat[ri, 1 + j] = tsmi2i[dsm]

    print(f"[DreaMS-v4-HN F{f}] Featurizing {len(u_tr_smis):,} unique OmniRep FPs...", flush=True)
    tr_fp_cpu = _featurize_parallel_v4(u_tr_smis, workers=6)
    print(f"[DreaMS-v4-HN F{f}] OmniRep FPs ready ({tr_fp_cpu.shape}) in {time.time()-t0:.1f}s", flush=True)

    # 3. Warm-start SetPoolOmniRepV4 and verify Epoch-0 parity
    ckpt_in = ROOT / "models" / "dreams_msalign_v4_omnirep" / f"dreams_msalign_v4_omnirep_fold{f}.pt"
    ck = torch.load(ckpt_in, map_location="cpu", weights_only=False)
    model = SetPoolOmniRepV4().to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    init_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    n_param_tensors = max(len(init_params), 1)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    ep0_rep, v4_old_scores = _eval_v4_hardiso(
        model, val_cand, val_fp_t, val_row_si, val_rq, vp_emb, vp_ad, vp_md, vp_mz, vp_mask, device
    )
    mids_arr = val_cand["molecule_id"].astype(str).to_numpy()
    labels_arr = val_cand["label"].to_numpy(dtype=np.int64)
    rec_v4_mrr, _ = compute_weighted_mrr(mids_arr, labels_arr, val_cand["dreams_v4_cos"].to_numpy(dtype=np.float64))
    print(f"[DreaMS-v4-HN F{f}] Ep 0 BASELINE: {ep0_rep} (parquet dreams_v4_cos MRR={rec_v4_mrr:.5f})", flush=True)
    assert abs(ep0_rep["mrr25"] - rec_v4_mrr) <= 0.005, f"Parity mismatch: {ep0_rep['mrr25']} vs {rec_v4_mrr}"

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_ep = len(train_df) // args.batch_mols
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(10, int(0.08 * total_steps))

    def _lr_fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)
    rng = np.random.default_rng(202612054 + f)

    best_mrr = ep0_rep["mrr25"]
    best_tag = "ep0_baseline"
    best_rec = ep0_rep
    best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    best_scores = v4_old_scores.copy()
    history = [{"epoch": 0, "tag": "baseline", "metrics": ep0_rep}]

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(len(train_df))
        loss_sum = list_sum = marg_sum = nce_sum = 0.0
        for st in range(steps_per_ep):
            bm = perm[st * args.batch_mols : (st + 1) * args.batch_mols]
            B = len(bm)
            qi = tr_qi[bm]

            # Spectrum-subset dropout on molecules with >1 spectra
            b_mask = tp_mask[qi].copy()
            for bi in range(B):
                n_v = int(b_mask[bi].sum())
                if n_v > 1 and rng.random() < 0.35:
                    keep_n = int(rng.integers(1, n_v + 1))
                    on = np.flatnonzero(b_mask[bi])
                    drop = rng.choice(on, size=n_v - keep_n, replace=False)
                    b_mask[bi, drop] = False

            cmat = cand_fi_mat[bm]
            K = cmat.shape[1]
            uniq_c, inv_idx = np.unique(cmat.reshape(-1), return_inverse=True)
            inv_mat = torch.as_tensor(inv_idx.reshape(B, K), dtype=torch.long, device=device)
            cfp_t = torch.as_tensor(tr_fp_cpu[uniq_c].astype(np.float32), device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                qz, _ = model.encode_spectrum_set(
                    torch.as_tensor(tp_emb[qi], device=device),
                    torch.as_tensor(tp_ad[qi], device=device),
                    torch.as_tensor(tp_md[qi], device=device),
                    torch.as_tensor(tp_mz[qi], device=device),
                    torch.as_tensor(b_mask, device=device),
                )
                cz_u = model.encode_molecule(cfp_t)
                cz_bk = cz_u[inv_mat]  # [B, K, D]
                cos_cand = torch.einsum("bd,bkd->bk", qz.float(), cz_bk.float())
                l_list = F.cross_entropy(cos_cand * 16.0, torch.zeros(B, dtype=torch.long, device=device), label_smoothing=0.02)
                top3_hard = cos_cand[:, 1:].topk(min(3, K - 1), dim=1).values.mean(dim=1)
                l_marg = F.softplus(0.15 - (cos_cand[:, 0] - top3_hard)).mean()
                gl = (qz.float() @ cz_bk[:, 0, :].float().T) * 16.0
                lbl = torch.arange(B, device=device)
                l_nce = 0.5 * (F.cross_entropy(gl, lbl) + F.cross_entropy(gl.T, lbl))
                l_sp = sum(((p - init_params[n]) ** 2).mean() for n, p in model.named_parameters() if p.requires_grad) / float(n_param_tensors)
                loss = l_list + 0.25 * l_marg + 0.25 * l_nce + float(args.l2sp_lambda) * l_sp

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            with torch.no_grad():
                for p_e, p_c in zip(ema_model.parameters(), model.parameters()):
                    p_e.data.mul_(float(args.ema_decay)).add_(p_c.data, alpha=1.0 - float(args.ema_decay))

            loss_sum += float(loss.item())
            list_sum += float(l_list.item())
            marg_sum += float(l_marg.item())
            nce_sum += float(l_nce.item())

        raw_rep, raw_s = _eval_v4_hardiso(
            model, val_cand, val_fp_t, val_row_si, val_rq, vp_emb, vp_ad, vp_md, vp_mz, vp_mask, device
        )
        ema_rep, ema_s = _eval_v4_hardiso(
            ema_model, val_cand, val_fp_t, val_row_si, val_rq, vp_emb, vp_ad, vp_md, vp_mz, vp_mask, device
        )
        print(
            f"  >>> [DreaMS-v4-HN F{f} Ep {ep}/{args.epochs} ({time.time()-t_ep:.1f}s)] "
            f"loss={loss_sum/steps_per_ep:.4f} (list={list_sum/steps_per_ep:.3f}, nce={nce_sum/steps_per_ep:.3f}) | "
            f"RAW={raw_rep} | EMA={ema_rep}",
            flush=True,
        )
        history.append({"epoch": ep, "raw": raw_rep, "ema": ema_rep, "epoch_s": round(time.time() - t_ep, 1)})
        for tag, rep, net, sc_arr in [
            (f"ep{ep}_raw", raw_rep, model, raw_s),
            (f"ep{ep}_ema", ema_rep, ema_model, ema_s),
        ]:
            if rep["mrr25"] > best_mrr:
                best_mrr = rep["mrr25"]
                best_tag = tag
                best_rec = rep
                best_sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
                best_scores = sc_arr.copy()

    # 4. Compute Fold-f 3-model orthogonal blend: FLARE-v1 + FLARE-v2(120p) + DreaMS-v4 (old vs new)
    val_pack, _ = _prepare_spec_pack_from_store(val_spec_df, w5_meta)
    val_gstore = build_packed_graph_store(u_val_smis, num_workers=4, chunk_size=512)
    val_mids = val_cand["molecule_id"].astype(str).unique().tolist()
    vmid2qi = {m: i for i, m in enumerate(val_mids)}
    val_row_qi = val_cand["molecule_id"].astype(str).map(vmid2qi).to_numpy(dtype=np.int64)
    val_sel, val_slices = [], []
    for m in val_mids:
        st = len(val_sel)
        ch = _choose_mol_specs(val_pack["mid_to_specs"][m], val_pack, 8)
        val_sel.extend(ch.tolist())
        val_slices.append((st, len(val_sel)))
    ck_v2 = torch.load(ROOT / "models" / "rawpeak_flare_v2_large" / f"rawpeak_flare_v2_large_fold{f}.pt", map_location="cpu", weights_only=False)
    m_v2 = RawPeakFLAREV2Net(d_model=int(ck_v2.get("d_model", 256)), n_heads=8, peak_layers=3, cross_layers=3, gine_layers=5, max_peaks_enc=120, dropout=0.12).to(device).eval()
    m_v2.load_state_dict(ck_v2["state_dict"])
    _, fl2_120_scores = evaluate_hardiso_fold(
        m_v2, val_cand, val_pack, val_gstore, val_row_si, np.asarray(val_sel, dtype=np.int64), val_slices, val_row_qi, device
    )

    z_fl1 = safe_group_z(val_cand["rawpeak_flare"].to_numpy(dtype=np.float64), mids_arr)
    z_fl2 = safe_group_z(fl2_120_scores.astype(np.float64), mids_arr)
    z_v4_old = safe_group_z(v4_old_scores.astype(np.float64), mids_arr)
    z_v4_new = safe_group_z(best_scores.astype(np.float64), mids_arr)
    blend_old_mrr, _ = compute_weighted_mrr(mids_arr, labels_arr, 0.35 * z_fl1 + 0.35 * z_fl2 + 0.30 * z_v4_old)
    blend_new_mrr, _ = compute_weighted_mrr(mids_arr, labels_arr, 0.35 * z_fl1 + 0.35 * z_fl2 + 0.30 * z_v4_new)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = out_dir / f"dreams_v4_hardiso_fold{f}.pt"
    torch.save({"fold": f, "best_tag": best_tag, "val_hardiso_metrics": best_rec, "state_dict": best_sd}, ckpt_out)

    summary = {
        "fold": f,
        "train_cache": str(cache_p),
        "n_train_mols": int(len(train_df)),
        "ep0_baseline": ep0_rep,
        "best_tag": best_tag,
        "best_val_hardiso": best_rec,
        "delta_mrr25": round(float(best_rec["mrr25"] - ep0_rep["mrr25"]), 5),
        "blend_3ch_old_v4_mrr25": round(float(blend_old_mrr), 5),
        "blend_3ch_new_v4_mrr25": round(float(blend_new_mrr), 5),
        "blend_delta_mrr25": round(float(blend_new_mrr - blend_old_mrr), 5),
        "history": history,
        "elapsed_s": round(time.time() - t0, 1),
    }
    met_p = HARDISO_DIR / f"finetune_dreams_v4_fold{f}_metrics.json"
    met_p.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"[DreaMS-v4-HN F{f}] COMPLETE -> {ckpt_out}\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
