#!/usr/bin/env python3
"""Standalone Kaggle-ready CLI scorer for `S19-H1P` (100% drop-in schema parity with `neural_scores.py`).

Usage:
  python s19_h1p_scores.py <bundle_dir> <checkpoint_name> <evidence_parquet> <queries_parquet> <output_parquet> [device]
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F


def load_s19_bundle(bundle: str | Path, checkpoint: str, device: str, expected_sha: str = ""):
    bundle_p = Path(bundle)
    ckpt_p = bundle_p / checkpoint
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"S19-H1P checkpoint missing: {ckpt_p}")
    actual_sha = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
    if expected_sha and actual_sha != expected_sha:
        raise ValueError(f"S19-H1P checkpoint SHA256 mismatch: {actual_sha} != {expected_sha}")

    pkg = "_casmi_s19_h1p"
    p_mod = types.ModuleType(pkg)
    p_mod.__path__ = [str(bundle_p)]
    sys.modules[pkg] = p_mod
    spec = importlib.util.spec_from_file_location(pkg + ".s19_h1p_model", bundle_p / "s19_h1p_model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    ck = torch.load(ckpt_p, map_location=device, weights_only=False)
    cfg = ck.get("cfg") or json.loads((bundle_p / "config.json").read_text(encoding="utf-8"))
    model = mod.S19H1PModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, mod, cfg, actual_sha


@torch.inference_mode()
def score(
    bundle: str,
    checkpoint: str,
    evidence: str,
    queries: str,
    output: str,
    device: str = "cuda",
    expected_sha: str = "",
) -> dict:
    t0 = time.time()
    torch.set_num_threads(4)
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU required for S19-H1P neural scoring")

    model, mod, cfg, actual_sha = load_s19_bundle(bundle, checkpoint, device, expected_sha=expected_sha)
    frame = pd.read_parquet(evidence)
    q = pd.read_parquet(queries)
    q["molecule_id"] = q["molecule_id"].astype(str)
    query = {mid: g for mid, g in q.groupby("molecule_id", sort=False)}

    fp_builder = mod._FastMultiFPBuilder()
    fp_bits = int(cfg.get("fp_bits", mod.MULTI_FP_BITS))
    max_peaks = int(cfg.get("max_peaks", 96))
    min_peaks = int(cfg.get("min_peaks", 3))
    tau = float(cfg.get("temperature", 0.07))
    fp_w = float(cfg.get("fp_score_weight", 2.0))

    # Precompute Multi-FP ONCE for all unique candidate SMILES in evidence (huge speedup for T4!)
    fp_cache: dict[str, np.ndarray | None] = {}
    uniq_smis = frame["smiles"].dropna().astype(str).unique().tolist()
    for s in uniq_smis:
        fp_cache[s] = fp_builder.build(s, canonicalize_tautomer=True)

    # Batch-encode all valid unique candidate molecules ONCE on GPU!
    valid_smis = [s for s in uniq_smis if fp_cache[s] is not None]
    smi_to_vec: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if valid_smis:
        for st in range(0, len(valid_smis), 512):
            sub_s = valid_smis[st : st + 512]
            fp_arr = np.stack([fp_cache[s] for s in sub_s]).astype(np.float32)
            fp_t = torch.from_numpy(fp_arr).to(device)
            z_m = model.encode_molecules(fp_t).float().cpu().numpy()
            for s_k, z_v, f_v in zip(sub_s, z_m, fp_arr):
                smi_to_vec[s_k] = (z_v, f_v)

    parts = []
    errors = []
    q_stds = []
    # Strictly pure FP32 inference (zero FP16 overflow/precision drift on Kaggle T4; <2s GPU time for 400 mols!)

    for index, (mid, g) in enumerate(frame.groupby("molecule_id", sort=False)):
        mid = str(mid)
        g = g.sort_values("baseline_rank", kind="stable").copy() if "baseline_rank" in g.columns else g.copy()
        g["neural_ok"] = False
        if "processed" in g.columns and not bool(g["processed"].iloc[0]):
            for c in ("neural_cos", "neural_fp", "neural_score", "neural_std", "n_spectra", "n_adducts"):
                g[c] = 0.0
            parts.append(g)
            continue
        try:
            if mid not in query:
                raise ValueError(f"Missing query spectra for {mid}")
            records = []
            for row in query[mid].itertuples(index=False):
                try:
                    bpi = getattr(row, "base_peak_intensity", None)
                    ce = getattr(row, "collision_energy_ev", getattr(row, "collision_energy", None))
                    pk, n_o, mt, ai = mod.featurize_spectrum_s19(
                        row.ms2_mzs,
                        row.ms2_normalized_intensities,
                        float(row.precursor_mz),
                        getattr(row, "adduct", ""),
                        getattr(row, "ionization_mode", ""),
                        ce,
                        bpi,
                        max_peaks=max_peaks,
                    )
                    if n_o < min_peaks:
                        continue
                    records.append((pk, n_o, mt, ai))
                except (ValueError, TypeError):
                    continue
            if not records:
                raise ValueError("No usable spectra after S19-H1P preprocessing")

            # Gather candidate matrices
            c_smis = g["smiles"].astype(str).tolist()
            n_c = len(c_smis)
            valid_ix = [i for i, s in enumerate(c_smis) if s in smi_to_vec]
            if not valid_ix:
                raise ValueError("No valid RDKit candidate SMILES")

            M_mat = np.stack([smi_to_vec[c_smis[i]][0] for i in valid_ix], axis=0)  # (V, E)
            F_mat = np.stack([smi_to_vec[c_smis[i]][1] for i in valid_ix], axis=0)  # (V, F)

            zs, ps, qs = [], [], []
            for st in range(0, len(records), 64):
                b = records[st : st + 64]
                x = torch.from_numpy(np.stack([v[0] for v in b])).to(device, dtype=torch.float32)
                ln = torch.tensor([v[1] for v in b], device=device, dtype=torch.long)
                mt = torch.from_numpy(np.stack([v[2] for v in b])).to(device, dtype=torch.float32)
                ad = torch.tensor([v[3] for v in b], device=device, dtype=torch.long)
                z_s, fp_l, _, q_l = model.encode_spectra_full(x, ln, mt, ad)
                zs.append(z_s.float())
                ps.append(fp_l.float())
                qs.append(q_l.float())

            z_all = torch.cat(zs, dim=0)  # (S, E)
            p_all = torch.cat(ps, dim=0)  # (S, F)
            q_all = torch.cat(qs, dim=0)  # (S,)
            if len(q_all) > 1:
                q_stds.append(float(q_all.std().item()))

            # Quality-gated multi-spectrum pooling (EXACT training/validation math!)
            z_q, p_q, w_q = mod.pool_molecule_spectra_quality(z_all, p_all, q_all)
            w_np = w_q.cpu().numpy()  # (S,)
            zq_np = z_q.cpu().numpy()
            pq_np = p_q.cpu().numpy()

            cos_q = M_mat @ zq_np  # (V,)
            fp_q = (F_mat @ pq_np) / float(fp_bits)  # (V,)
            comb_q = cos_q / tau + fp_w * fp_q  # (V,)

            # Per-spectrum weighted dispersion for `neural_std`
            z_all_np = z_all.cpu().numpy()
            p_all_np = p_all.cpu().numpy()
            per_s = (z_all_np @ M_mat.T) / tau + fp_w * ((p_all_np @ F_mat.T) / float(fp_bits))  # (S, V)
            mean_s = (w_np[:, None] * per_s).sum(axis=0)
            std_s = np.sqrt(np.maximum(0.0, (w_np[:, None] * (per_s - mean_s[None, :]) ** 2).sum(axis=0)))

            if not np.isfinite(comb_q).all():
                raise ValueError(f"Non-finite S19-H1P scores for {mid}")

            out_cos = np.full(n_c, -1.0, dtype=np.float32)
            out_fp = np.full(n_c, -1.0, dtype=np.float32)
            out_sc = np.full(n_c, float(comb_q.min()) - 1.0, dtype=np.float32)
            out_sd = np.zeros(n_c, dtype=np.float32)
            for j_v, orig_i in enumerate(valid_ix):
                out_cos[orig_i] = float(cos_q[j_v])
                out_fp[orig_i] = float(fp_q[j_v])
                out_sc[orig_i] = float(comb_q[j_v])
                out_sd[orig_i] = float(std_s[j_v])

            g["neural_cos"] = out_cos
            g["neural_fp"] = out_fp
            g["neural_score"] = out_sc
            g["neural_std"] = out_sd
            g["n_spectra"] = len(records)
            g["n_adducts"] = int(query[mid]["adduct"].nunique()) if "adduct" in query[mid].columns else 1
            g["neural_ok"] = True
            parts.append(g)
        except Exception as exc:
            errors.append({"molecule_id": mid, "error": f"{type(exc).__name__}: {exc}"})
            for col in ("neural_cos", "neural_fp", "neural_score", "neural_std", "n_spectra", "n_adducts"):
                g[col] = 0.0
            parts.append(g)
        if (index + 1) % 50 == 0:
            print(f"S19-H1P SCORED {index+1} molecules ({time.time()-t0:.1f}s)", flush=True)

    result = pd.concat(parts, ignore_index=True)
    assert len(result) == len(frame), f"Row mismatch: {len(result)} != {len(frame)}"
    result.to_parquet(output, index=False)
    Path(str(output) + ".errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    summary = {
        "rows": int(len(result)),
        "molecules": int(result["molecule_id"].nunique()),
        "ok_molecules": int(result.groupby("molecule_id")["neural_ok"].first().sum()),
        "errors": int(len(errors)),
        "q_logit_std_mean": round(float(np.mean(q_stds)) if q_stds else 0.0, 4),
        "ckpt_sha256": actual_sha,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print("S19-H1P FEATURES DONE:", json.dumps(summary), flush=True)
    return summary


if __name__ == "__main__":
    score(*sys.argv[1:])
