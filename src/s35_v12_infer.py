#!/usr/bin/env python3
"""Standalone Kaggle T4 & Local Inference Runner for S35-V12-XL (2-Seed Full-Train Ensemble).

Zero-NIST, 100% reproducible PyTorch inference for `S35V12FwdFragXL` (`d=512, 8 GINE + 4 GlobalAttn + 5 Comp`).
Designed to plug cleanly into `sanpier 0.531` / `S28b` / `S34b` Cell 37 (`e160`) and export `_v12_ens_out`
to Cell 41 (`c2a` 5/5 unanimous Rank-1 voting).

Safety guarantees:
  - Strict SHA-256 pinning of both checkpoints before loading.
  - Sequential model loading (`<2.5 GB` peak VRAM on T4).
  - Exact `max_atoms=128, max_frags=192` preprocessing parity with training.
  - Explicit NaN/Inf tensor and score guards + atomic receipt JSON.
  - Hard wall-clock deadline guard so Kaggle 9h rerun can NEVER time out.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.s20_xphys_physics import (
    adduct_to_id,
    get_ion_channel_offsets_20,
    smiles_to_graph_and_cleavage,
    unpack_frag_masks,
)
from src.s20_xphys_scores import _collate_parsed_recs
from src.s35_v12_model import S35V12FwdFragXL, score_forward_v12_20ch


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_float_array(val: Any) -> np.ndarray:
    if val is None:
        return np.empty(0, dtype=np.float64)
    if isinstance(val, np.ndarray):
        return val.astype(np.float64, copy=False).reshape(-1)
    if isinstance(val, (list, tuple)):
        return np.asarray(val, dtype=np.float64).reshape(-1)
    if isinstance(val, str):
        s = val.strip().strip("[]")
        if not s:
            return np.empty(0, dtype=np.float64)
        toks = s.replace(",", " ").split()
        out = []
        for t in toks:
            try:
                out.append(float(t))
            except Exception:
                pass
        return np.asarray(out, dtype=np.float64)
    try:
        return np.asarray(val, dtype=np.float64).reshape(-1)
    except Exception:
        return np.empty(0, dtype=np.float64)


def _parse_pol(mode_val: Any, adduct_str: str) -> int:
    s = str(mode_val or "").strip().lower()
    if s in ("negative", "neg", "-1", "-"):
        return -1
    if s in ("positive", "pos", "1", "+1", "+"):
        return 1
    ad = str(adduct_str or "").strip()
    if ad.endswith("-") or "-H]" in ad or "+FA-H]" in ad or "+Cl]" in ad:
        return -1
    return 1


def _parse_ce_stats(ce_val: Any) -> tuple[float, float, float, float]:
    """Return (ce_mean, ce_known, ce_span, is_stepped) matching FourWayZeroLeakV12Store."""
    if ce_val is None:
        return 30.0, 0.0, 0.0, 0.0
    if isinstance(ce_val, (int, float, np.floating, np.integer)):
        v = float(ce_val)
        if math.isfinite(v) and 0.0 < v <= 500.0:
            return v, 1.0, 0.0, 0.0
        return 30.0, 0.0, 0.0, 0.0
    if isinstance(ce_val, str):
        s = ce_val.strip().lower().replace("ev", "").replace(";", ",").replace("/", ",")
        arr = _to_float_array(s)
    else:
        arr = _to_float_array(ce_val)
    arr = arr[np.isfinite(arr) & (arr > 0.0) & (arr <= 500.0)]
    if len(arr) == 0:
        return 30.0, 0.0, 0.0, 0.0
    return (
        float(arr.mean()),
        1.0,
        float(arr.max() - arr.min()),
        1.0 if len(arr) > 1 else 0.0,
    )


def _parse_qrows(rows: list[Any], max_specs: int = 32) -> list[tuple]:
    """Parse test.parquet row objects (namedtuples or dicts) into compact spectrum tuples."""
    parsed = []
    for r in rows[:max_specs]:
        try:
            if isinstance(r, dict):
                prec = float(r.get("precursor_mz", -1.0))
                mz = _to_float_array(r.get("ms2_mzs"))
                it = _to_float_array(r.get("ms2_normalized_intensities"))
                ad_s = str(r.get("adduct", "[M+H]+") or "[M+H]+").strip()
                mode_v = r.get("ionization_mode", "")
                ce_v = r.get("collision_energy_ev", None)
            else:
                prec = float(getattr(r, "precursor_mz", -1.0))
                mz = _to_float_array(getattr(r, "ms2_mzs", None))
                it = _to_float_array(getattr(r, "ms2_normalized_intensities", None))
                ad_s = str(getattr(r, "adduct", "[M+H]+") or "[M+H]+").strip()
                mode_v = getattr(r, "ionization_mode", "")
                ce_v = getattr(r, "collision_energy_ev", None)
            if not math.isfinite(prec) or prec <= 20.0 or len(mz) != len(it) or len(mz) < 2:
                continue
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0)
            mz, it = mz[ok], it[ok]
            if len(mz) < 2:
                continue
            pol_i = _parse_pol(mode_v, ad_s)
            if not ad_s:
                ad_s = "[M+H]+" if pol_i > 0 else "[M-H]-"
            aid = adduct_to_id(ad_s)
            ce_m, ce_kn, ce_s, is_st = _parse_ce_stats(ce_v)
            parsed.append((mz, it, prec, aid, ad_s, pol_i, ce_m, ce_kn, ce_s, is_st))
        except Exception:
            continue
    return parsed


def find_s35_checkpoints(
    expected_shas: list[tuple[str, str]],
    search_roots: list[Path] | None = None,
) -> list[tuple[str, Path, str]]:
    """Locate and strictly SHA-256 verify all S35-V12-XL checkpoints."""
    roots = list(search_roots or [])
    env_dir = os.environ.get("S35_V12_DIR", "").strip()
    if env_dir:
        roots.insert(0, Path(env_dir))
    for default_root in (Path("/kaggle/input"), Path("/kaggle/working")):
        if default_root.exists():
            roots.append(default_root)

    found: list[tuple[str, Path, str]] = []
    for fname, exp_sha in expected_shas:
        hit = None
        for r in roots:
            if not r.exists():
                continue
            direct = r / fname
            if direct.is_file():
                hit = direct
                break
            matches = sorted(r.rglob(fname))
            if matches:
                hit = matches[0]
                break
        if hit is None:
            raise FileNotFoundError(f"S35-V12-XL checkpoint not found: {fname} under {[str(x) for x in roots]}")
        got_sha = _sha256_file(hit)
        if exp_sha and got_sha != exp_sha:
            raise ValueError(f"SHA-256 mismatch for {hit}: expected {exp_sha}, got {got_sha}")
        found.append((fname, hit, got_sha))
    return found


@torch.inference_mode()
def score_v12_2seed_kaggle(
    cands_by_mid: dict[str, list[str]],
    qrows_by_mid: dict[str, list[Any]],
    expected_shas: list[tuple[str, str]],
    *,
    device: str = "cuda",
    search_roots: list[Path] | None = None,
    receipt_path: Path | None = None,
    budget_s: float = 1800.0,
    amp_dtype_str: str = "auto",
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, dict[str, float]], dict]:
    """Score all (molecule, Top-25 candidates) with 2x S35-V12-XL-Full checkpoints.

    Returns:
      (v12a_out, v12b_out, v12_ens_out, receipt)
    where each dict maps mid -> {smiles: float_c75_score}.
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
        "version": "s35_v12xl_2seed_full",
        "device": str(dev),
        "amp": bool(use_amp),
        "amp_dtype": str(amp_dtype),
        "n_mols_in": len(cands_by_mid),
        "status": "init",
        "checkpoints": [],
        "n_unique_smiles": 0,
        "n_parsed_smiles": 0,
        "n_failed_smiles": 0,
        "n_gt128_atoms": 0,
        "n_nan_tensors": 0,
        "n_nan_scores": 0,
        "n_mols_scored_s1": 0,
        "n_mols_scored_s2": 0,
        "n_mols_scored_ens": 0,
        "budget_hit": False,
    }

    # 1. Locate & verify pinned SHA-256 of both checkpoints
    ckpts = find_s35_checkpoints(expected_shas, search_roots=search_roots)
    assert len(ckpts) == 2, f"Expected 2 checkpoints, got {len(ckpts)}"
    for fn, p, sha in ckpts:
        receipt["checkpoints"].append({"file": fn, "path": str(p), "sha256": sha, "bytes": p.stat().st_size})

    # 2. Pre-parse all unique candidate SMILES ONCE (exact training parity: max_atoms=128, max_frags=192)
    t_parse = time.time()
    uniq_smis = sorted({str(s) for cs in cands_by_mid.values() for s in cs[:25] if s})
    receipt["n_unique_smiles"] = len(uniq_smis)
    rec_cache: dict[str, dict] = {}
    n_gt128 = 0
    for s in uniq_smis:
        rec = smiles_to_graph_and_cleavage(s, max_atoms=128, max_frags=192)
        if rec is not None:
            if rec.get("n_atoms", 0) >= 128:
                # Check if original heavy atom count exceeded 128
                from rdkit import Chem
                m = Chem.MolFromSmiles(s)
                if m is not None and m.GetNumHeavyAtoms() > 128:
                    n_gt128 += 1
            rec["m_ret_np"] = unpack_frag_masks(rec["frag_lo"], rec["frag_hi"], rec["n_atoms"])
            rec_cache[s] = rec
    receipt["n_parsed_smiles"] = len(rec_cache)
    receipt["n_failed_smiles"] = len(uniq_smis) - len(rec_cache)
    receipt["n_gt128_atoms"] = n_gt128
    receipt["parse_s"] = round(time.time() - t_parse, 2)

    # 3. Pre-parse spectra per molecule
    specs_by_mid = {str(m): _parse_qrows(qrows_by_mid.get(str(m), []), max_specs=32) for m in cands_by_mid}
    mids_sorted = sorted(str(m) for m in cands_by_mid)

    # 4. Score sequentially with Seed 1 then Seed 2 (minimal VRAM footprint on T4!)
    seed_outs: list[dict[str, dict[str, float]]] = [{}, {}]
    for si, (fn, ck_path, _) in enumerate(ckpts):
        t_s = time.time()
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        model = S35V12FwdFragXL(ck["cfg"]).to(dev)
        model.load_state_dict(ck["state_dict"], strict=True)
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
                _, ch_act_np = get_ion_channel_offsets_20(ad_s, pol_i)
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
                        _, c75, _, _ = score_forward_v12_20ch(
                            mz, it, prec, pol_i, ad_s,
                            r["frag_mass"], fg_np[ci, :fn_r, :], pred_np[ci, :fn_r, :],
                        )
                        if math.isfinite(c75):
                            sc_tot[ci] += c75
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

    v12a_out, v12b_out = seed_outs[0], seed_outs[1]
    v12_ens_out: dict[str, dict[str, float]] = {}
    for mid in mids_sorted:
        da = v12a_out.get(mid) or {}
        db = v12b_out.get(mid) or {}
        common = {}
        for s, va in da.items():
            vb = db.get(s)
            if vb is not None and math.isfinite(va) and math.isfinite(vb):
                common[s] = 0.5 * (va + vb)
        if len(common) >= 2:
            v12_ens_out[mid] = common

    receipt["n_mols_scored_s1"] = len(v12a_out)
    receipt["n_mols_scored_s2"] = len(v12b_out)
    receipt["n_mols_scored_ens"] = len(v12_ens_out)
    receipt["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 1) if dev.type == "cuda" else 0.0
    receipt["elapsed_s"] = round(time.time() - t0, 2)
    receipt["status"] = "budget_partial" if receipt["budget_hit"] else "ok"

    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = receipt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(receipt, indent=2))
        os.replace(tmp, receipt_path)

    return v12a_out, v12b_out, v12_ens_out, receipt
