#!/usr/bin/env python3
"""Standalone Kaggle T4 & Local Inference Runner for S36-V14-Depth3-28ch-XL (Zero-NIST).

Exact production twin of `src/s35_v12_infer.py`, upgraded for Depth-3/4 cleavage (`F<=256`) and
28 atom-gated ion channels (`S36V14Depth3FwdXL`), scoring `v14_bl75 = 0.65 * c75 + 0.35 * ent`.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.s20_xphys_physics import unpack_frag_masks
from src.s20_xphys_scores import _collate_parsed_recs
from src.s35_v12_infer import _parse_qrows, find_s35_checkpoints
from src.s36_v14_model import S36V14Depth3FwdXL
from src.s36_v14_physics import (
    get_ion_channel_offsets_28,
    score_forward_v14_28ch,
    smiles_to_graph_and_cleavage_v14,
)


@torch.inference_mode()
def score_v14_depth3_kaggle(
    cands_by_mid: dict[str, list[str]],
    qrows_by_mid: dict[str, list[Any]],
    expected_shas: list[tuple[str, str]],
    *,
    device: str = "cuda",
    search_roots: list[Path] | None = None,
    receipt_path: Path | None = None,
    budget_s: float = 1200.0,
    amp_dtype_str: str = "fp32",
) -> tuple[dict[str, dict[str, float]], dict]:
    """Score all (molecule, Top-25 candidates) with 1+ S36-V14-Depth3-28ch-XL checkpoint(s).

    Returns:
      (v14_out, receipt) where v14_out maps mid -> {smiles: float_bl75_score}.
    """
    t0 = time.time()
    deadline = t0 + float(budget_s)
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    use_amp = dev.type == "cuda"
    if amp_dtype_str == "fp16":
        amp_dtype = torch.float16
    elif amp_dtype_str == "bf16":
        amp_dtype = torch.bfloat16
    elif amp_dtype_str == "fp32":
        use_amp = False
        amp_dtype = torch.float32
    else:
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    receipt: dict[str, Any] = {
        "version": "s37_v14_depth3_28ch",
        "device": str(dev),
        "amp": bool(use_amp),
        "amp_dtype": str(amp_dtype),
        "n_mols_in": len(cands_by_mid),
        "status": "init",
        "checkpoints": [],
        "n_unique_smiles": 0,
        "n_parsed_smiles": 0,
        "n_failed_smiles": 0,
        "n_nan_tensors": 0,
        "n_nan_scores": 0,
        "n_mols_scored": 0,
        "budget_hit": False,
    }

    ckpts = find_s35_checkpoints(expected_shas, search_roots=search_roots)
    assert len(ckpts) >= 1, f"Expected >=1 V14 checkpoint, got {len(ckpts)}"
    for fn, p, sha in ckpts:
        receipt["checkpoints"].append({"file": fn, "path": str(p), "sha256": sha, "bytes": p.stat().st_size})

    # Pre-parse all unique candidate SMILES once with Depth-3/4 cleavage (max_atoms=128, max_frags=256)
    t_parse = time.time()
    uniq_smis = sorted({str(s) for cs in cands_by_mid.values() for s in cs[:25] if s})
    receipt["n_unique_smiles"] = len(uniq_smis)
    rec_cache: dict[str, dict] = {}
    for s in uniq_smis:
        rec = smiles_to_graph_and_cleavage_v14(s, max_atoms=128, max_frags=256)
        if rec is not None:
            rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
            rec_cache[s] = rec
    receipt["n_parsed_smiles"] = len(rec_cache)
    receipt["n_failed_smiles"] = len(uniq_smis) - len(rec_cache)
    receipt["parse_s"] = round(time.time() - t_parse, 2)

    specs_by_mid = {str(m): _parse_qrows(qrows_by_mid.get(str(m), []), max_specs=32) for m in cands_by_mid}
    mids_sorted = sorted(str(m) for m in cands_by_mid)

    seed_outs: list[dict[str, dict[str, float]]] = [{} for _ in ckpts]
    for si, (fn, ck_path, _) in enumerate(ckpts):
        t_s = time.time()
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = S36V14Depth3FwdXL(ck["cfg"]).to(dev)
        sd = ck.get("ema_state_dict") or ck.get("state_dict")
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=True)
        model.eval()
        out_d = seed_outs[si]

        for mid in mids_sorted:
            if time.time() > deadline:
                receipt["budget_hit"] = True
                break
            cs = list(dict.fromkeys(str(s) for s in cands_by_mid[mid][:25] if s))
            specs = specs_by_mid.get(mid) or []
            if len(cs) < 2 or not specs:
                continue
            recs = [rec_cache.get(s) for s in cs]
            valid_ix = [i for i, r in enumerate(recs) if r is not None]
            if len(valid_ix) < 2:
                continue

            sub_recs = [recs[i] for i in valid_ix]
            K = len(sub_recs)
            mb = _collate_parsed_recs(sub_recs, dev)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                H, g_mol, adj = model.encode_graphs(
                    mb["atom_cat"], mb["atom_num"], mb["a_valid"],
                    mb["edge_src"], mb["edge_dst"], mb["edge_cat"], mb["edge_cost"], mb["edge_valid"],
                )
            if not (torch.isfinite(H).all() and torch.isfinite(g_mol).all()):
                receipt["n_nan_tensors"] += 1
                continue
            atom_elem = mb["atom_cat"][:, :, 0]

            cgroups = defaultdict(list)
            for sp in specs:
                mz, it, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st = sp
                key = (aid, ad_s, pol_i, round(ce_m / 5.0) * 5.0, int(ce_kn > 0.5), round(ce_s / 5.0) * 5.0, int(is_st > 0.5), round(prec, 1))
                cgroups[key].append((mz, it, prec))

            sc_tot = np.zeros(K, dtype=np.float64)
            n_sp = 0
            for (aid, ad_s, pol_i, ce_r, ckn_i, cs_r, st_i, pr_r), g_sps in cgroups.items():
                _, ch_act_np = get_ion_channel_offsets_28(ad_s, pol_i)
                ch_act_t = torch.from_numpy(ch_act_np).to(dev).unsqueeze(0).expand(K, -1)
                with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    cond = model.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=dev),
                        torch.full((K,), float(ce_r), dtype=torch.float32, device=dev),
                        torch.full((K,), float(ckn_i), dtype=torch.float32, device=dev),
                        torch.full((K,), float(cs_r), dtype=torch.float32, device=dev),
                        torch.full((K,), float(st_i), dtype=torch.float32, device=dev),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                        torch.ones((K,), dtype=torch.float32, device=dev),  # real Enveda timsTOF!
                        torch.full((K,), float(pr_r), dtype=torch.float32, device=dev),
                    )
                    pred_sq, fg_t = model.predict_from_graph_tokens(
                        H, mb["a_valid"], g_mol, adj, atom_elem,
                        mb["m_ret"], mb["frag_feat"], mb["f_valid"], cond, ch_act_t,
                    )
                if not torch.isfinite(pred_sq).all():
                    receipt["n_nan_tensors"] += 1
                    continue
                pred_np = pred_sq.float().cpu().numpy()
                fg_np = fg_t.cpu().numpy()
                for mz, it, prec in g_sps:
                    for ci, r in enumerate(sub_recs):
                        fn_r = r["n_frags"]
                        if fn_r == 0:
                            continue
                        _, c75, _, es = score_forward_v14_28ch(
                            mz, it, prec, pol_i, ad_s,
                            r["frag_mass"], fg_np[ci, :fn_r, :], pred_np[ci, :fn_r, :],
                        )
                        bl75 = 0.65 * c75 + 0.35 * es
                        if math.isfinite(bl75):
                            sc_tot[ci] += bl75
                        else:
                            receipt["n_nan_scores"] += 1
                    n_sp += 1

            if n_sp > 0:
                sc_mean = sc_tot / float(n_sp)
                md_out = {}
                for ci, orig_i in enumerate(valid_ix):
                    v = float(sc_mean[ci])
                    if math.isfinite(v):
                        md_out[cs[orig_i]] = v
                if len(md_out) >= 2:
                    out_d[mid] = md_out

        receipt[f"seed{si+1}_s"] = round(time.time() - t_s, 2)
        del model, ck
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if len(seed_outs) == 1:
        v14_out = seed_outs[0]
    else:
        v14_out = {}
        for mid in mids_sorted:
            dicts = [d.get(mid) or {} for d in seed_outs]
            if not all(dicts):
                continue
            common = {}
            for s in dicts[0]:
                vals = [d.get(s) for d in dicts]
                if all(v is not None and math.isfinite(v) for v in vals):
                    common[s] = float(sum(vals) / len(vals))
            if len(common) >= 2:
                v14_out[mid] = common

    receipt["n_mols_scored"] = len(v14_out)
    receipt["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1) if dev.type == "cuda" else 0.0
    receipt["elapsed_s"] = round(time.time() - t0, 2)
    receipt["status"] = "budget_partial" if receipt["budget_hit"] else "ok"

    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = receipt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2))
        os.replace(tmp, receipt_path)

    return v14_out, receipt
