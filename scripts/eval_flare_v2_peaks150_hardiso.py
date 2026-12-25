#!/usr/bin/env python3
"""Diagnostic: Zero-shot `max_peaks_enc` ablation (`80` vs `120` vs `150`) of `FLARE-v2-Large` on `HardIso-timsTOF-500-v2`."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from scripts.build_hardiso_timstof500 import _prepare_spec_pack_from_store
from src.mol_graph_cache import build_packed_graph_store, collate_packed_graphs
from src.rawpeak_flare_v2_arch import RawPeakFLAREV2Net
from src.wave5_debiased_fusion import compute_weighted_mrr
from src.wave6_runtime import _choose_mol_specs


@torch.inference_mode()
def main() -> None:
    t0 = time.time()
    exp_dir = ROOT / "experiments" / "hardiso-timstof500-v2"
    cand_df = pd.read_parquet(exp_dir / "hardiso_timstof500.parquet")
    spec_df = pd.read_parquet(exp_dir / "hardiso_timstof500_spec_idx.parquet")
    meta = pd.read_parquet(ROOT / "data" / "wave5_165m" / "meta.parquet")
    spec_pack, _ = _prepare_spec_pack_from_store(spec_df, meta)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    u_smis = cand_df["smiles"].astype(str).unique().tolist()
    smi_to_i = {s: i for i, s in enumerate(u_smis)}
    row_si = cand_df["smiles"].astype(str).map(smi_to_i).to_numpy(dtype=np.int64)
    gstore = build_packed_graph_store(u_smis, num_workers=4, chunk_size=512)

    mids_u = cand_df["molecule_id"].astype(str).unique().tolist()
    mid2qi = {m: i for i, m in enumerate(mids_u)}
    row_qi = cand_df["molecule_id"].astype(str).map(mid2qi).to_numpy(dtype=np.int64)
    row_folds = cand_df["fold"].to_numpy(dtype=np.int64)

    sel_specs, mol_slices = [], []
    for m in mids_u:
        st = len(sel_specs)
        ch = _choose_mol_specs(spec_pack["mid_to_specs"][m], spec_pack, 8)
        sel_specs.extend(ch.tolist())
        mol_slices.append((st, len(sel_specs)))
    sel_idx = np.asarray(sel_specs, dtype=np.int64)

    mids_arr = cand_df["molecule_id"].astype(str).to_numpy()
    labels_arr = cand_df["label"].to_numpy(dtype=np.int64)
    hi_mask = (cand_df["max_peaks"] >= 150).to_numpy()
    neg_mask = (cand_df["polarity_stratum"] == "neg_only").to_numpy()

    results = {}
    ck_dir = ROOT / "models" / "rawpeak_flare_v2_large"
    for max_p in (80, 120, 150):
        oof = np.zeros(len(cand_df), dtype=np.float32)
        for f in range(5):
            ck = torch.load(ck_dir / f"rawpeak_flare_v2_large_fold{f}.pt", map_location="cpu", weights_only=False)
            model = RawPeakFLAREV2Net(
                d_model=int(ck.get("d_model", 256)),
                n_heads=8,
                peak_layers=3,
                cross_layers=3,
                gine_layers=5,
                max_peaks_enc=max_p,
                dropout=0.12,
            ).to(device).eval()
            model.load_state_dict(ck["state_dict"])

            pt_l, pp_l = [], []
            for i in range(0, len(sel_idx), 128):
                si = sel_idx[i : i + 128]
                pt, pp, _ = model.encode_peaks(
                    torch.as_tensor(spec_pack["peaks_mz"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["peaks_int"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["prec"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["ce_ev"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["ce_valid"][si], dtype=torch.float32, device=device),
                    torch.as_tensor(spec_pack["pol"][si], dtype=torch.long, device=device),
                    torch.as_tensor(spec_pack["ad"][si], dtype=torch.long, device=device),
                    torch.as_tensor(spec_pack["inst"][si], dtype=torch.long, device=device),
                    source_id=torch.zeros(len(si), dtype=torch.long, device=device),
                )
                pt_l.append(pt.cpu())
                pp_l.append(pp.cpu())
            P_TOK, P_PAD = torch.cat(pt_l, dim=0), torch.cat(pp_l, dim=0)
            P_HMZ = torch.as_tensor(spec_pack["high_mz"][sel_idx], dtype=torch.float32)

            ct_l, cp_l = [], []
            for i in range(0, len(u_smis), 512):
                idx = np.arange(i, min(i + 512, len(u_smis)), dtype=np.int64)
                gb = collate_packed_graphs(gstore, idx, device, include_substructs=True)
                ct, cpad, _ = model.encode_candidates(gb)
                ct_l.append(ct.cpu())
                cp_l.append(cpad.cpu())
            C_TOK, C_PAD = torch.cat(ct_l, dim=0), torch.cat(cp_l, dim=0)

            rows = np.flatnonzero(row_folds == f)
            pr_l, psp_l, pc_l = [], [], []
            for r_i in rows.tolist():
                s0, s1 = mol_slices[row_qi[r_i]]
                for sp_p in range(s0, s1):
                    pr_l.append(r_i); psp_l.append(sp_p); pc_l.append(row_si[r_i])
            p_row = np.asarray(pr_l, dtype=np.int64)
            p_sp = np.asarray(psp_l, dtype=np.int64)
            p_c = np.asarray(pc_l, dtype=np.int64)
            sc_sum = np.zeros(len(cand_df), dtype=np.float64)
            sc_cnt = np.zeros(len(cand_df), dtype=np.float64)
            for i in range(0, len(p_row), 512):
                sc = model.score_pairs(
                    P_TOK[p_sp[i : i + 512]].to(device),
                    P_PAD[p_sp[i : i + 512]].to(device),
                    P_HMZ[p_sp[i : i + 512]].to(device),
                    C_TOK[p_c[i : i + 512]].to(device),
                    C_PAD[p_c[i : i + 512]].to(device),
                )
                np.add.at(sc_sum, p_row[i : i + 512], sc.cpu().numpy().astype(np.float64))
                np.add.at(sc_cnt, p_row[i : i + 512], 1.0)
            oof[rows] = (sc_sum[rows] / np.maximum(sc_cnt[rows], 1.0)).astype(np.float32)
            del model, P_TOK, P_PAD, C_TOK, C_PAD
            torch.cuda.empty_cache()

        mrr_all, rr_all = compute_weighted_mrr(mids_arr, labels_arr, oof.astype(np.float64))
        mrr_hi, _ = compute_weighted_mrr(mids_arr[hi_mask], labels_arr[hi_mask], oof[hi_mask].astype(np.float64))
        mrr_neg, _ = compute_weighted_mrr(mids_arr[neg_mask], labels_arr[neg_mask], oof[neg_mask].astype(np.float64))
        results[f"max_peaks_enc_{max_p}"] = {
            "mrr25": round(float(mrr_all), 5),
            "top1": round(float((rr_all == 1.0).mean()), 4),
            "high_peak_mrr25": round(float(mrr_hi), 5),
            "neg_only_mrr25": round(float(mrr_neg), 5),
        }
        print(f"max_peaks_enc={max_p}: {results[f'max_peaks_enc_{max_p}']}", flush=True)

    results["elapsed_s"] = round(time.time() - t0, 1)
    out_p = exp_dir / "flare_v2_peaks_ablation.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf8")
    print("Saved ->", out_p)


if __name__ == "__main__":
    main()
