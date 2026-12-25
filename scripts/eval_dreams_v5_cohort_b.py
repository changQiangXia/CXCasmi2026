#!/usr/bin/env python3
"""Evaluate DreaMS-v5-Tuned Fold(s) 100% ZERO-SHOT on Cohort B (ALL & DISJ) + 3-Way Blend with RawPeak-FLARE & DreaMS-v34!"""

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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from scripts.build_clean_165m_store import extract_top_peaks, map_instrument_group, parse_ce
from scripts.build_wave5_mol_graph_cache import _fp_chunk
from src.clean_eval import evaluate_rankings
from src.dreams_v5_arch import ADDUCT_TO_ID_V5, INSTRUMENT_TO_ID, DreaMSV5TunedNet
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.train_dreams_v5_fast import collate_cached_emb_batch
from src.train_dreams_v5_tuned import DREAMS_DIR, build_dreams_input_101

CATALOGUE_PANEL_TEST = (
    ROOT
    / "notebooks"
    / "repro"
    / "strongest-0.517"
    / "input"
    / "datasets"
    / "sanpier-catalogue-experiment-saner"
    / "catalogue_replay_checkpoint"
    / "panel"
    / "test.parquet"
)
COHORT_B_V4 = ROOT / "experiments" / "clean-eval-v2" / "cohort_b_v4.parquet"
V5_DIR = ROOT / "models" / "dreams_v5_fast_gine"
OUT_EXP_DIR = ROOT / "experiments" / "dreams-v5-fast-gine"


@torch.inference_mode()
def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cb = pd.read_parquet(COHORT_B_V4)
    spec_df = pd.read_parquet(CATALOGUE_PANEL_TEST)
    wanted = set(cb["molecule_id"].astype(str))
    spec_df = spec_df[spec_df["molecule_id"].astype(str).isin(wanted)].reset_index(drop=True)

    N = len(spec_df)
    peaks_mz = np.zeros((N, 150), dtype=np.float32)
    peaks_int = np.zeros((N, 150), dtype=np.float16)
    peaks_len = np.zeros(N, dtype=np.uint8)
    high_mz = np.zeros((N, 16), dtype=np.float16)
    ce_ev = np.zeros(N, dtype=np.float32)
    ce_valid = np.zeros(N, dtype=np.float32)
    pol = np.zeros(N, dtype=np.int64)
    ad = np.zeros(N, dtype=np.int64)
    inst = np.zeros(N, dtype=np.int64)
    prec = np.zeros(N, dtype=np.float32)
    scalars = np.zeros((N, 6), dtype=np.float32)

    for i, r in enumerate(spec_df.itertuples(index=False)):
        omz, oit, ok, ohi, omax, osnr = extract_top_peaks(r.ms2_mzs, r.ms2_normalized_intensities, 150)
        peaks_mz[i], peaks_int[i], peaks_len[i], high_mz[i] = omz, oit, ok, ohi
        pr = float(r.precursor_mz)
        prec[i] = pr
        cm, _, _, _, _ = parse_ce(getattr(r, "collision_energy_ev", None), getattr(r, "collision_energy_orig", None))
        if np.isfinite(cm):
            ce_ev[i], ce_valid[i] = float(cm), 1.0
        pol[i] = 1 if "neg" in str(getattr(r, "ionization_mode", "positive")).lower() else 0
        ad[i] = ADDUCT_TO_ID_V5.get(str(getattr(r, "adduct", "")), ADDUCT_TO_ID_V5["OTHER"])
        inst[i] = INSTRUMENT_TO_ID.get(map_instrument_group(getattr(r, "instrument_type", None)), INSTRUMENT_TO_ID["Other"])
        bpi = getattr(r, "base_peak_intensity", float("nan"))
        bpi_ok = 1.0 if (bpi is not None and np.isfinite(float(bpi)) and float(bpi) > 0) else 0.0
        scalars[i] = [
            np.log1p(max(pr, 0.0)) / 8.0,
            0.0,
            bpi_ok,
            np.log1p(len(r.ms2_mzs)) / 8.0,
            osnr / 10.0,
            1.0 if omax > 1000.0 else 0.0,
        ]
    spec_arrays = {"ce_ev": ce_ev, "ce_valid": ce_valid, "pol": pol, "ad": ad, "inst": inst, "prec": prec, "scalars": scalars}

    mids = cb["molecule_id"].astype(str).unique().tolist()
    mid_to_i = {m: i for i, m in enumerate(mids)}
    mid_to_sp_map: dict[str, list[int]] = {}
    for i, m in enumerate(spec_df["molecule_id"].astype(str).tolist()):
        mid_to_sp_map.setdefault(m, []).append(i)
    mid_to_specs = [np.asarray(mid_to_sp_map.get(m, []), dtype=np.int64) for m in mids]

    u_smis = cb["smiles"].astype(str).unique().tolist()
    s_to_i = {s: i for i, s in enumerate(u_smis)}
    row_qi = cb["molecule_id"].astype(str).map(mid_to_i).to_numpy(dtype=np.int64)
    row_si = cb["smiles"].astype(str).map(s_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=8, chunk_size=512)
    fp_2751, _ = _fp_chunk(u_smis)
    bin_2727 = (fp_2751[:, :2727] > 0).astype(np.float32)

    if str(DREAMS_DIR) not in sys.path:
        sys.path.insert(0, str(DREAMS_DIR))
    import dreams_minimal_model as dmm

    # Precompute FP32-Fourier-stem DreaMS embeddings once for all Cohort B spectra
    base_d = dmm.load_model(str(DREAMS_DIR / "embedding_model_state_dict.pt"), device=str(device)).eval()
    bb = base_d.backbone
    enc = bb.transformer_encoder
    dreams_embs = np.zeros((N, 1024), dtype=np.float16)
    for i in range(0, N, 256):
        end = min(i + 256, N)
        xs = np.stack(
            [build_dreams_input_101(peaks_mz[si], peaks_int[si], int(peaks_len[si]), float(prec[si])) for si in range(i, end)],
            axis=0,
        )
        x_t = torch.as_tensor(xs, dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", enabled=False):
            pm = x_t[:, :, 0] == 0
            pe = bb.ff_peak(x_t / x_t.new_tensor([1000.0, 1.0]))
            ff = bb.ff_fourier(bb.fourier_enc(x_t[..., [0]]))
            h = torch.cat([pe, ff], dim=-1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            ff_lo = ff.to(torch.bfloat16) if device.type == "cuda" else ff
            gd = ff_lo.unsqueeze(2) - ff_lo.unsqueeze(1)
            h = enc(h.to(ff_lo.dtype), pm, gd)
            e = base_d.head(h[:, 0, :]).float()
        dreams_embs[i:end] = e.cpu().numpy().astype(np.float16)
    del base_d, bb, enc
    torch.cuda.empty_cache()

    ckpts = sorted(V5_DIR.glob("dreams_v5_fast_gine_fold*.pt"))
    assert ckpts, f"No DreaMS-v5-FastGINE checkpoints found in {V5_DIR}!"
    cos_ens = np.zeros(len(cb), dtype=np.float64)
    fp_ens = np.zeros(len(cb), dtype=np.float64)

    for cp in ckpts:
        ck = torch.load(cp, map_location=device, weights_only=False)
        model = DreaMSV5TunedNet(
            base_dreams_model=None,
            embed_dim=512,
            set_dim=768,
            gine_dim=256,
            gine_layers=5,
            dropout=0.15,
        ).to(device).eval()
        model.load_state_dict(ck["state_dict"])

        qz_p, qfp_p = [], []
        for i in range(0, len(mids), 256):
            idx = np.arange(i, min(i + 256, len(mids)), dtype=np.int64)
            pk = collate_cached_emb_batch(idx, mid_to_specs, spec_arrays, dreams_embs, high_mz, max_k=16, rng=None, training=False)
            qz, qfpl = model.encode_spectrum_set(
                torch.as_tensor(pk["spec_embs"], device=device),
                torch.as_tensor(pk["ce_ev"], device=device),
                torch.as_tensor(pk["ce_valid"], device=device),
                torch.as_tensor(pk["pol"], device=device),
                torch.as_tensor(pk["ad"], device=device),
                torch.as_tensor(pk["inst"], device=device),
                torch.as_tensor(pk["scalars"], device=device),
                torch.as_tensor(pk["high_mz"], device=device),
                torch.as_tensor(pk["valid_mask"], device=device),
                merged_pos_emb=torch.as_tensor(pk["merged_pos"], device=device),
                merged_neg_emb=torch.as_tensor(pk["merged_neg"], device=device),
                has_pos=torch.as_tensor(pk["has_pos"], device=device),
                has_neg=torch.as_tensor(pk["has_neg"], device=device),
            )
            qz_p.append(qz.float().cpu().numpy())
            qfp_p.append(torch.sigmoid(qfpl.float()).cpu().numpy())
        Q = np.concatenate(qz_p, axis=0)
        QFP = np.clip(np.concatenate(qfp_p, axis=0), 1e-5, 1.0 - 1e-5)

        cz_p = []
        for i in range(0, len(u_smis), 512):
            idx = np.arange(i, min(i + 512, len(u_smis)), dtype=np.int64)
            gb = collate_packed_graphs(gstore, idx, device, include_substructs=False)
            sf = torch.as_tensor(fp_2751[idx].astype(np.float32), device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                cz = model.encode_molecules(gb, sf)
            cz_p.append(cz.float().cpu().numpy())
        CZ = np.concatenate(cz_p, axis=0)

        cos_ens += np.einsum("ij,ij->i", Q[row_qi], CZ[row_si]) / len(ckpts)
        p_m, y_m = QFP[row_qi], bin_2727[row_si]
        inter = np.einsum("ij,ij->i", p_m, y_m)
        fp_ens += (inter / np.maximum(p_m.sum(axis=1) + y_m.sum(axis=1) - inter, 1e-6)) / len(ckpts)

    cb["dreams_v5_cos"] = cos_ens.astype(np.float32)
    cb["dreams_v5_fp"] = fp_ens.astype(np.float32)
    OUT_EXP_DIR.mkdir(parents=True, exist_ok=True)
    cb[["molecule_id", "smiles", "dreams_v5_cos", "dreams_v5_fp"]].to_parquet(OUT_EXP_DIR / "cohort_b_preds.parquet", index=False)

    # Compute 3-way check if RawPeak-FLARE Cohort B preds exist
    flare_p = ROOT / "experiments" / "rawpeak-flare" / "cohort_b_preds.parquet"
    disj = cb[~cb["in_massspecgym"]].copy()
    ev_v5 = evaluate_rankings(cb, "dreams_v5_cos")
    v34 = 0.5 * cb["dreams_v3_cos"].to_numpy() + 0.5 * cb["dreams_v4_cos"].to_numpy()
    cb["blend_v34_v5"] = 0.5 * v34 + 0.5 * cb["dreams_v5_cos"].to_numpy()
    ev_v345 = evaluate_rankings(cb, "blend_v34_v5")

    report = {
        "n_folds": len(ckpts),
        "cb_disj_v5_auc": round(float(roc_auc_score(disj["label"], disj["dreams_v5_cos"])), 5),
        "cb_disj_v5_mrr25": ev_v5["msg_disjoint"]["mrr25"],
        "cb_disj_v5_top1": ev_v5["msg_disjoint"]["top1"],
        "cb_disj_v5_fp_auc": round(float(roc_auc_score(disj["label"], disj["dreams_v5_fp"])), 5),
        "cb_disj_v34_plus_v5_mrr25": ev_v345["msg_disjoint"]["mrr25"],
        "spearman_vs_v3": round(float(spearmanr(disj["dreams_v5_cos"], disj["dreams_v3_cos"]).statistic), 4),
        "spearman_vs_v4": round(float(spearmanr(disj["dreams_v5_cos"], disj["dreams_v4_cos"]).statistic), 4),
    }
    if flare_p.exists():
        fl = pd.read_parquet(flare_p)
        cb["flare_score"] = fl["flare_score"].to_numpy()
        disj["flare_score"] = cb.loc[disj.index, "flare_score"]
        cb["blend_3way"] = (
            0.40 * cb["flare_score"].to_numpy()
            + 0.30 * cb["dreams_v5_cos"].to_numpy()
            + 0.30 * v34
        )
        ev_3 = evaluate_rankings(cb, "blend_3way")
        report["spearman_vs_flare"] = round(float(spearmanr(disj["dreams_v5_cos"], disj["flare_score"]).statistic), 4)
        report["cb_disj_3way_mrr25"] = ev_3["msg_disjoint"]["mrr25"]
        report["cb_disj_3way_top1"] = ev_3["msg_disjoint"]["top1"]
        report["cb_disj_3way_auc"] = round(float(roc_auc_score(disj["label"], cb.loc[disj.index, "blend_3way"])), 5)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
