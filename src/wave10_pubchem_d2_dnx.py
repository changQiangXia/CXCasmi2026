#!/usr/bin/env python3
"""Wave-10 Socket 1 (`S17-v10`): Norm-Matched `DreamsFP-D2` in `pc_runner` + Zero-Extra-Backbone
Pre-Merge `DreamsNX Stage-1 (2-seed)` Variance-Matched Rerank (`alpha=0.35`, `keepRel150`).

Strictly rebased on SCORED `S12b (0.526)` — zero dependency on `S15c (0.521)`.

Hard Production Invariants:
  1. Exact SHA-256 verification of `dreamsfp_d2.pt`, `s1_15k_seed42/best.pt`, `s1_15k_seed1337/best.pt`.
  2. In `pc_runner.py` (Frozen Cell 34):
       - Single batched GPU pass through `DreamsFP-D2` (`return_emb=True`) produces BOTH:
           * `z_d2`: 10,226-dim FP logits (`0.5*(z_single + z_merged)`, exact `engine.py` parity >= 0.9999)
           * `emb_d2`: merged-polarity 2048-dim embeddings cached to `/kaggle/working/pc_d2_emb.npz` (< 2 MB).
       - Norm-matched PubChem query logits:
           `z_pc = scale * (z_prod + w_d2 * z_d2)`
           `scale = clip(median(||z_prod||) / median(||z_prod + w_d2*z_d2||), 0.55, 1.05)`
         keeping `REL_TH = 600.0` and `cand_rel > 150.0` exact scale calibration!
       - Forced-zero no-op (`w_d2 = 0.0`): returns exact `z_prod` bit-for-bit (`scale = 1.0`).
  3. In Frozen Cell 40 (right AFTER `BASE`, skipping `lib_max >= LIB_TAU`, right BEFORE `ICE+GL`):
       - Loads cached `pc_d2_emb.npz` + 2-seed `DreamsNX Stage-1` adapters (`< 3s` total on T4, ZERO extra DreaMS pass!).
       - Scores Top-100 union `U = pc ∪ ext_pc` (`promotion_evidence[k]` populated for all `k in U` including exact `zf`).
       - Exact variance-matched zero-prior-dilution replacement:
           `zf_loc = u_zf` (exact `zf` from `V17_PATCH`, fallback `u_sc - 0.15 * u_pop`)
           `pri_term = u_sc - zf_loc`
           `dnx_m = znorm(dnx) * std(zf_loc) + mean(zf_loc)`
           `zf_b  = znorm((1 - alpha) * zf_loc + alpha * dnx_m) * std(zf_loc) + mean(zf_loc)`
           `sc_new = zf_b + pri_term`
         Mathematically guarantees `Var(MS2) / Var(pri_term)` is 100.000% preserved!
       - `keep_rel150_r1`: when original `pc[0]` already satisfies `(orig_raw_fz - best_pool_fz) > 150.0`
         AND `orig_pop < 5.0`, preserves original `pc[0]` at Rank 1 and reorders Ranks `2..25` from `U`,
         preventing any loss of ultra-high-confidence novel-NP MS2 promotions.
       - Forced-zero no-op (`alpha = 0.0`): preserves exact ranking state (`pc`, `pc_keys`, `pc_fz`, `fz_top`,
         `best_pool_fz`, `S`, `top_pop`) bit-for-bit (and preserves full `pc_map` identically when `strip_ext_fields=False`).
       - Per-molecule fail-closed + full JSON receipt (`000-wave10-pubchem-receipt.json`).

Attribution:
  - DreamsFP-D2 (`dreamsfp_d2.pt`) by Dmitrii Gluzdov (MIT) built on DreaMS (CC-BY-4.0).
  - DreamsNX Stage-1 adapters trained exclusively on competition `train.parquet` (Zero-NIST).
"""
from __future__ import annotations

import contextlib
import glob
import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXPECTED_D2_SHA256 = "262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6"
EXPECTED_DNX_SEED42_SHA256 = "d0bdadc96e89abdf83f3d9ef5e61e550ac76ba9193fdc495c5d83eead444289f"
EXPECTED_DNX_SEED1337_SHA256 = "5e76330ad738f8069899c439ba6d026feab7ebaa117de26961b82a52c4361f8a"
EXPECTED_LONG_FINAL_SHA256 = "38019478009a6b6f78a31a1d32e776efdb6ec88b436a295ac15afd8ef11ffe80"

ELEMS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class PreLNResBlock(nn.Module):
    def __init__(self, d: int = 1024, drop: float = 0.1):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.fc1(self.ln(x))))
        h = self.drop(self.fc2(h))
        return x + h


class DreamsNXAdapter(nn.Module):
    """Nonlinear isomer adapter sitting on top of DreamsFP-D2's frozen 2048-d spectrum embedding."""

    def __init__(self, nbits: int = 10226, spec_dim: int = 2048, hidden: int = 1024, emb: int = 512, drop: float = 0.1):
        super().__init__()
        self.nbits = nbits
        self.spec_dim = spec_dim
        self.hidden = hidden
        self.emb_dim = emb
        self.drop_p = drop

        self.sproj = nn.Sequential(
            nn.LayerNorm(spec_dim),
            nn.Linear(spec_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, emb),
        )
        self.el_head = nn.Linear(emb, len(ELEMS))
        self.mol_in = nn.Sequential(
            nn.Linear(nbits, hidden),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.mol_b1 = PreLNResBlock(hidden, drop)
        self.mol_b2 = PreLNResBlock(hidden, drop)
        self.mol_out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, emb),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def encode_spec(self, emb2048: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.sproj(emb2048.float())
        el = self.el_head(h)
        s = F.normalize(h, dim=-1)
        return s, el

    def encode_mol(self, bits: torch.Tensor) -> torch.Tensor:
        h = self.mol_in(bits.float())
        h = self.mol_b1(h)
        h = self.mol_b2(h)
        h = self.mol_out(h)
        return F.normalize(h.float(), dim=-1)


def load_dreams_nx_adapter(ckpt_path: Path, device: str = "cuda", expected_sha: str | None = None) -> tuple[DreamsNXAdapter, str]:
    sha = sha256_file(ckpt_path)
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"DreamsNX SHA256 mismatch for {ckpt_path}: got {sha}, expected {expected_sha}")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["adapter_cfg"]
    model = DreamsNXAdapter(**cfg)
    model.load_state_dict(ck["adapter"], strict=True)
    return model.to(device).eval(), sha


def find_asset_file(filename: str, search_roots: list[Path] | None = None) -> Path | None:
    roots = search_roots or [
        Path("/kaggle/input"),
        Path("/kaggle/working"),
        Path("/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel"),
        Path("/root/autodl-tmp/enveda-casmi-2026/experiments/dreams-nx"),
        Path("/root/autodl-tmp/enveda-casmi-2026/kaggle_datasets"),
    ]
    for r in roots:
        if not r.exists():
            continue
        direct = r / filename
        if direct.is_file():
            return direct
        hits = sorted(r.rglob(filename))
        if hits:
            return hits[0]
    return None


def variance_matched_blend(sc: np.ndarray, pri_term: np.ndarray, add_raw: np.ndarray, alpha: float) -> np.ndarray:
    """Replace fraction `alpha` of `zf_loc = sc - pri_term` with `add_raw`, preserving EXACT mean & std of `zf_loc`.

    Mathematically guarantees `Var(MS2) / Var(pri_term)` is 100.000% unchanged and forced-zero (`alpha=0`)
    or collinear control (`add_raw = a * zf_loc + b`) returns exact `sc` to float precision.
    """
    if alpha <= 0.0 or len(sc) < 2:
        return sc.copy()
    zf_loc = sc - pri_term
    sd_z = float(zf_loc.std())
    if not math.isfinite(sd_z) or sd_z < 1e-9:
        return sc.copy()
    sd_a = float(add_raw.std())
    if not math.isfinite(sd_a) or sd_a < 1e-9:
        return sc.copy()
    mu_z = float(zf_loc.mean())
    add_m = (add_raw - float(add_raw.mean())) / sd_a * sd_z + mu_z
    blend = (1.0 - float(alpha)) * zf_loc + float(alpha) * add_m
    sd_b = float(blend.std())
    if not math.isfinite(sd_b) or sd_b < 1e-9:
        return sc.copy()
    blend = (blend - float(blend.mean())) / sd_b * sd_z + mu_z
    return blend + pri_term


def _pc_state_sha256(pc_map: dict[str, dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for mid in sorted(pc_map.keys()):
        p = pc_map[mid] or {}
        rec = {
            "pc": list(p.get("pc") or []),
            "pc_keys": list(p.get("pc_keys") or []),
            "pc_fz": [round(float(x), 8) for x in (p.get("pc_fz") or [])],
            "fz_top": p.get("fz_top"),
            "best_pool_fz": p.get("best_pool_fz"),
            "S": p.get("S"),
            "top_pop": p.get("top_pop"),
        }
        h.update(f"{mid}:{json.dumps(rec, sort_keys=True)}\n".encode("utf-8"))
    return h.hexdigest()


@contextlib.contextmanager
def _isolated_v4_casmi(v4code_dir: Path):
    """Temporarily bind `casmi` in `sys.modules` to `v4code_dir/casmi` and restore caller state on exit.

    Critical inside `pc_runner.py`, which pre-imports `casmi` from `V3CODE` (lacking `dreams_model`/`fpnet6`)
    and later forks `probe_core2` workers expecting the original `casmi` modules.
    """
    saved_mods = {k: v for k, v in sys.modules.items() if k == "casmi" or k.startswith("casmi.")}
    saved_path = list(sys.path)
    try:
        for k in list(saved_mods.keys()):
            sys.modules.pop(k, None)
        v4_s = str(v4code_dir)
        if v4_s in sys.path:
            sys.path.remove(v4_s)
        sys.path.insert(0, v4_s)
        yield
    finally:
        for k in [k for k in list(sys.modules.keys()) if k == "casmi" or k.startswith("casmi.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


@torch.inference_mode()
def compute_d2_logits_and_embeddings(
    spectra_by_mid: dict[str, list[dict[str, Any]]],
    d2_ckpt_path: Path,
    v4code_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 64,
    expected_sha: str | None = EXPECTED_D2_SHA256,
    dtype_override: torch.dtype | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Run ONE batched GPU pass through `DreamsFP-D2` for all molecules (`spectra[:16]`).

    Returns:
      - `z_d2_by_mid`: `{mid: (nbits,) float32}` exact `0.5*(z_single + z_merged)` logits (parity >= 0.9999)
      - `emb_d2_by_mid`: `{mid: (n_pols, 2048) float16}` merged-polarity embeddings for zero-cost `DreamsNX`
      - `meta`: audit dict with SHA-256, timings, and counts
    """
    t0 = time.time()
    sha = sha256_file(d2_ckpt_path)
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"DreamsFP-D2 SHA256 mismatch: got {sha}, expected {expected_sha}")

    with _isolated_v4_casmi(v4code_dir):
        from casmi import chem, dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra

        model = dm.load_dreams_fp(str(d2_ckpt_path), device=device)
        model.eval()
        n_peaks = int(getattr(model, "n_peaks", 100))
        nbits_m = int(getattr(model, "nbits", 10226))
        # Apply official fpnet6 precision recipe (CRITICAL on Kaggle T4 FP16: forces Attention & Fourier to FP32!)
        is_cuda = device.startswith("cuda") and torch.cuda.is_available()
        eff_dtype = dtype_override if dtype_override is not None else (
            fpnet.autocast_dtype(device) if hasattr(fpnet, "autocast_dtype") else (
                torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else (torch.float16 if is_cuda else torch.float32)
            )
        )
        recipe = fpnet.apply_dreams_recipe(model, eff_dtype) if hasattr(fpnet, "apply_dreams_recipe") else {}
        use_autocast = is_cuda and (eff_dtype != torch.float32)

        mids = list(spectra_by_mid.keys())
        items_s, mid_idx_s = [], []
        items_m, mid_idx_m = [], []

        for mi, mid in enumerate(mids):
            specs = (spectra_by_mid[mid] or [])[:16]
            if not specs:
                continue
            # Single-spectrum items (exact engine.py:340-365)
            for s in specs:
                pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"], n_peaks)
                ce_v = s.get("ce")
                ce_ok = (ce_v is not None) and np.isfinite(ce_v)
                items_s.append(dict(
                    mz=pm, it=pi, prec=float(s["prec"]),
                    adduct_ix=int(chem.adduct_index(s["adduct"])),
                    ce=float(ce_v) if ce_ok else 0.0,
                    ce_known=1.0 if ce_ok else 0.0,
                    n_merged=min(max(1, int(s.get("ce_n", 1))), 8),
                    mode=float(s["mode"]),
                ))
                mid_idx_s.append(mi)
            # Merged-per-polarity items
            for md in (1, -1):
                grp = [s for s in specs if int(s["mode"]) == md]
                if not grp:
                    continue
                mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
                prec = float(np.median([s["prec"] for s in grp]))
                pm, pi = fpnet.prep_peaks(mm, ii, prec, n_peaks)
                ces = [float(s["ce"]) for s in grp if s.get("ce") is not None and np.isfinite(s["ce"])]
                ads = [s["adduct"] for s in grp]
                ad_top = max(set(ads), key=ads.count)
                items_m.append(dict(
                    mz=pm, it=pi, prec=prec,
                    adduct_ix=int(chem.adduct_index(ad_top)),
                    ce=float(np.mean(ces)) if ces else 0.0,
                    ce_known=1.0 if ces else 0.0,
                    n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8),
                    mode=float(md),
                ))
                mid_idx_m.append(mi)

        def run_items(items: list[dict[str, Any]], want_emb: bool):
            zs_list, emb_list = [], []
            for s in range(0, len(items), batch_size):
                inp = fpnet.collate(items[s : s + batch_size], device)
                if use_autocast:
                    with torch.autocast("cuda", dtype=eff_dtype):
                        if want_emb:
                            z_b, _, e_b = model(*inp, return_emb=True)
                        else:
                            z_b, _ = model(*inp)
                            e_b = None
                else:
                    if want_emb:
                        z_b, _, e_b = model(*inp, return_emb=True)
                    else:
                        z_b, _ = model(*inp)
                        e_b = None
                zs_list.append(z_b.float().cpu().numpy())
                if want_emb and e_b is not None:
                    emb_list.append(e_b.float().cpu().numpy())
            Z = np.concatenate(zs_list, 0) if zs_list else np.zeros((0, nbits_m), np.float32)
            E = np.concatenate(emb_list, 0) if emb_list else np.zeros((0, 2048), np.float32)
            return Z, E

        Z_s, _ = run_items(items_s, want_emb=False)
        Z_m, E_m = run_items(items_m, want_emb=True)

        zs_acc: dict[int, list[np.ndarray]] = {}
        for gi, mi in enumerate(mid_idx_s):
            zs_acc.setdefault(mi, []).append(Z_s[gi])
        zm_acc: dict[int, list[np.ndarray]] = {}
        em_acc: dict[int, list[np.ndarray]] = {}
        for gi, mi in enumerate(mid_idx_m):
            zm_acc.setdefault(mi, []).append(Z_m[gi])
            em_acc.setdefault(mi, []).append(E_m[gi])

        z_d2_by_mid: dict[str, np.ndarray] = {}
        emb_d2_by_mid: dict[str, np.ndarray] = {}
        for mi, mid in enumerate(mids):
            if mi in zs_acc and mi in zm_acc:
                zs_mean = np.mean(zs_acc[mi], axis=0, dtype=np.float64)
                zm_mean = np.mean(zm_acc[mi], axis=0, dtype=np.float64)
                z_d2_by_mid[mid] = (0.5 * (zs_mean + zm_mean)).astype(np.float32)
                emb_d2_by_mid[mid] = np.stack(em_acc[mi], axis=0).astype(np.float16)
            elif mi in zm_acc:
                z_d2_by_mid[mid] = np.mean(zm_acc[mi], axis=0, dtype=np.float64).astype(np.float32)
                emb_d2_by_mid[mid] = np.stack(em_acc[mi], axis=0).astype(np.float16)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    meta = dict(
        d2_sha256=sha,
        n_mols=len(z_d2_by_mid),
        n_single_items=len(items_s),
        n_merged_items=len(items_m),
        max_peaks=n_peaks,
        autocast=str(eff_dtype) if use_autocast else "none",
        recipe=recipe,
        secs=round(time.time() - t0, 2),
    )
    return z_d2_by_mid, emb_d2_by_mid, meta


def blend_pc_runner_logits(
    z_prod_by_mid: dict[str, np.ndarray],
    z_d2_by_mid: dict[str, np.ndarray],
    *,
    w_d2: float = 0.50,
    scale_clip: tuple[float, float] = (0.55, 1.05),
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute norm-matched `scale * (z_prod + w_d2 * z_d2)`.

    Forced-zero (`w_d2 == 0.0`) returns exact copy of `z_prod_by_mid` with `scale = 1.0`.
    """
    if abs(float(w_d2)) < 1e-12:
        return {m: z.copy() for m, z in z_prod_by_mid.items()}, dict(w_d2=0.0, scale=1.0, n_blended=0)

    norms_prod, norms_raw = [], []
    for mid, zp in z_prod_by_mid.items():
        zd = z_d2_by_mid.get(mid)
        if zd is None or zd.shape != zp.shape or not np.all(np.isfinite(zd)):
            continue
        np_v = float(np.linalg.norm(zp.astype(np.float64)))
        nr_v = float(np.linalg.norm((zp + float(w_d2) * zd).astype(np.float64)))
        if np_v > 1e-6 and nr_v > 1e-6:
            norms_prod.append(np_v)
            norms_raw.append(nr_v)

    if not norms_prod:
        return {m: z.copy() for m, z in z_prod_by_mid.items()}, dict(w_d2=float(w_d2), scale=1.0, n_blended=0)

    raw_scale = float(np.median(norms_prod)) / float(np.median(norms_raw))
    scale = float(np.clip(raw_scale, scale_clip[0], scale_clip[1]))

    out: dict[str, np.ndarray] = {}
    n_blended = 0
    for mid, zp in z_prod_by_mid.items():
        zd = z_d2_by_mid.get(mid)
        if zd is not None and zd.shape == zp.shape and np.all(np.isfinite(zd)):
            out[mid] = (scale * (zp.astype(np.float64) + float(w_d2) * zd.astype(np.float64))).astype(np.float32)
            n_blended += 1
        else:
            out[mid] = zp.copy()

    return out, dict(
        w_d2=float(w_d2),
        raw_scale=round(raw_scale, 6),
        scale=round(scale, 6),
        med_norm_prod=round(float(np.median(norms_prod)), 3),
        med_norm_raw=round(float(np.median(norms_raw)), 3),
        n_blended=n_blended,
    )


def save_emb_npz(emb_by_mid: dict[str, np.ndarray], out_path: Path) -> dict[str, Any]:
    mids = sorted(emb_by_mid.keys())
    offsets = [0]
    arrs = []
    for m in mids:
        e = np.asarray(emb_by_mid[m], dtype=np.float16)
        if e.ndim == 1:
            e = e[None, :]
        arrs.append(e)
        offsets.append(offsets[-1] + len(e))
    flat = np.concatenate(arrs, axis=0) if arrs else np.zeros((0, 2048), dtype=np.float16)
    np.savez_compressed(
        out_path,
        mids=np.array(mids, dtype=object),
        offsets=np.asarray(offsets, dtype=np.int64),
        embs=flat,
    )
    return dict(path=str(out_path), n_mols=len(mids), n_rows=int(len(flat)), bytes=int(out_path.stat().st_size))


def load_emb_npz(npz_path: Path) -> dict[str, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    mids = [str(m) for m in d["mids"].tolist()]
    offsets = d["offsets"].astype(np.int64)
    embs = d["embs"].astype(np.float32)
    return {m: embs[int(offsets[i]) : int(offsets[i + 1])] for i, m in enumerate(mids)}


@torch.inference_mode()
def apply_wave10_pubchem_dnx(
    pc_map: dict[str, dict[str, Any]],
    base_map: dict[str, Any],
    emb_npz_path: Path,
    dnx_ckpt_paths: list[Path],
    pool_bits_path: Path,
    v4code_dir: Path,
    *,
    lib_tau: float = 0.90,
    alpha: float = 0.35,
    keep_rel150_r1: bool = True,
    rel150_tau: float = 150.0,
    pop_tau: float = 5.0,
    top_k: int = 25,
    min_valid_cands: int = 5,
    expected_shas: list[str] | None = None,
    nb_t0: float | None = None,
    min_remaining_s: float = 600.0,
    device: str | None = None,
    strip_ext_fields: bool = True,
) -> dict[str, Any]:
    """In-place Pre-Merge PubChem Top-100 `DreamsNX Stage-1` Variance-Matched Rerank (BEFORE `ICE+GL`).

    Zero extra DreaMS backbone forward passes: consumes cached `emb_npz_path` written by `pc_runner.py`.
    """
    t0 = time.time()
    pre_sha = _pc_state_sha256(pc_map)

    if isinstance(nb_t0, (int, float)):
        rem_s = 8.75 * 3600.0 - (time.time() - float(nb_t0))
        if rem_s < min_remaining_s:
            if strip_ext_fields:
                for p in pc_map.values():
                    if isinstance(p, dict):
                        for k in ("ext_pc", "ext_pc_fz", "ext_pc_keys"):
                            p.pop(k, None)
            return dict(
                status="skipped_time_budget",
                mode="wave10_pubchem_dnx_vm",
                remaining_s=round(rem_s, 1),
                pre_sha256=pre_sha,
                post_sha256=_pc_state_sha256(pc_map),
            )

    is_zero_noop = abs(float(alpha)) < 1e-12

    # Step 1: Collect eligible non-library molecules (`lib_max < lib_tau` and non-empty `pc`)
    eligible_mids: list[str] = []
    n_lib_skipped = 0
    n_empty_pc = 0
    union_by_mid: dict[str, dict[str, Any]] = {}

    for mid, p in pc_map.items():
        mid_s = str(mid)
        if not isinstance(p, dict) or not p.get("pc"):
            n_empty_pc += 1
            continue
        b_entry = base_map.get(mid) if mid in base_map else base_map.get(mid_s)
        lib_max = float(b_entry[2]) if (b_entry is not None and len(b_entry) >= 3) else 0.0
        if lib_max >= float(lib_tau):
            n_lib_skipped += 1
            continue

        pc_smis = list(p.get("pc") or [])
        pc_keys = list(p.get("pc_keys") or [])
        pc_fzs = [float(x) for x in (p.get("pc_fz") or [])]
        if not (len(pc_smis) == len(pc_keys) == len(pc_fzs) and len(pc_smis) > 0):
            continue

        ext_smis = list(p.get("ext_pc") or [])
        ext_keys = list(p.get("ext_pc_keys") or [])
        ext_fzs = [float(x) for x in (p.get("ext_pc_fz") or [])]
        if not (len(ext_smis) == len(ext_keys) == len(ext_fzs)):
            ext_smis, ext_keys, ext_fzs = [], [], []

        pe = p.get("promotion_evidence") or {}
        seen_k = set(pc_keys)
        u_smis = list(pc_smis)
        u_keys = list(pc_keys)
        u_sc = list(pc_fzs)
        for s, k, sc_v in zip(ext_smis, ext_keys, ext_fzs):
            if k not in seen_k:
                seen_k.add(k)
                u_smis.append(s)
                u_keys.append(k)
                u_sc.append(sc_v)

        # Extract exact zf & pri_term from promotion_evidence (with safe fallback)
        u_zf = np.zeros(len(u_keys), dtype=np.float64)
        u_pop = np.zeros(len(u_keys), dtype=np.float64)
        u_raw = np.full(len(u_keys), np.nan, dtype=np.float64)
        for idx_k, k in enumerate(u_keys):
            ev = pe.get(k) or {}
            pop_v = float(ev.get("pop", 0.0))
            u_pop[idx_k] = pop_v
            if "raw_fz" in ev and np.isfinite(ev["raw_fz"]):
                u_raw[idx_k] = float(ev["raw_fz"])
            if "zf" in ev and np.isfinite(ev["zf"]):
                u_zf[idx_k] = float(ev["zf"])
            else:
                u_zf[idx_k] = float(u_sc[idx_k]) - 0.15 * pop_v

        eligible_mids.append(mid_s)
        union_by_mid[mid_s] = dict(
            raw_mid=mid,
            u_smis=u_smis,
            u_keys=u_keys,
            u_sc=np.asarray(u_sc, dtype=np.float64),
            u_zf=u_zf,
            u_pri_term=np.asarray(u_sc, dtype=np.float64) - u_zf,
            u_pop=u_pop,
            u_raw=u_raw,
            n_base_pc=len(pc_smis),
        )

    if is_zero_noop or not eligible_mids:
        if strip_ext_fields:
            for p in pc_map.values():
                if isinstance(p, dict):
                    for k in ("ext_pc", "ext_pc_fz", "ext_pc_keys"):
                        p.pop(k, None)
        post_sha = _pc_state_sha256(pc_map)
        return dict(
            status="zero_noop" if is_zero_noop else "no_eligible_mols",
            mode="wave10_pubchem_dnx_vm",
            alpha=float(alpha),
            n_eligible_nonlib=len(eligible_mids),
            n_lib_skipped=n_lib_skipped,
            n_empty_pc=n_empty_pc,
            n_changed_top25=0,
            n_changed_r1=0,
            n_r1_protected_rel150=0,
            n_errors=0,
            pre_sha256=pre_sha,
            post_sha256=post_sha,
            bit_exact_ranking_noop=(pre_sha == post_sha),
            ext_fields_stripped=bool(strip_ext_fields),
            secs=round(time.time() - t0, 2),
        )

    # Step 2: Load cached D2 embeddings + 2-seed DreamsNX adapters (ZERO backbone forward pass!)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    emb_by_mid = load_emb_npz(emb_npz_path)

    bits = np.load(pool_bits_path)
    nbits = len(bits)

    adapters: list[DreamsNXAdapter] = []
    verified_shas: list[str] = []
    for i, ck_p in enumerate(dnx_ckpt_paths):
        exp = expected_shas[i] if (expected_shas is not None and i < len(expected_shas)) else None
        ad, sha = load_dreams_nx_adapter(Path(ck_p), device=dev, expected_sha=exp)
        adapters.append(ad)
        verified_shas.append(sha)

    # Compute unique candidate 10,226-bit fingerprints once (isolated from caller's `casmi` package)
    unique_smis = sorted({s for mid_s in eligible_mids for s in union_by_mid[mid_s]["u_smis"]})
    smi2i = {s: i for i, s in enumerate(unique_smis)}
    fps = np.zeros((len(unique_smis), nbits), dtype=np.float32)
    valid_smi = np.zeros(len(unique_smis), dtype=bool)
    with _isolated_v4_casmi(v4code_dir):
        from casmi import chem
        for i, s in enumerate(unique_smis):
            try:
                fp = chem.raw_fingerprint(s)
                if fp is not None:
                    fps[i] = fp[bits].astype(np.float32)
                    valid_smi[i] = True
            except Exception:
                valid_smi[i] = False

    # Encode all unique candidate molecules once per adapter (pure linear/MLP -> < 0.5s on GPU!)
    mol_embs_all: list[np.ndarray] = []
    for ad in adapters:
        me = np.zeros((len(unique_smis), ad.emb_dim), dtype=np.float32)
        for s in range(0, len(unique_smis), 1024):
            b = torch.as_tensor(fps[s : s + 1024], device=dev, dtype=torch.float32)
            me[s : s + 1024] = ad.encode_mol(b).cpu().numpy()
        mol_embs_all.append(me)

    # Encode all eligible spectrum embeddings once per adapter (< 0.1s!)
    spec_embs_by_mid: list[dict[str, np.ndarray]] = [{} for _ in adapters]
    mids_with_emb = [m for m in eligible_mids if m in emb_by_mid and len(emb_by_mid[m]) > 0]
    if mids_with_emb:
        cat_e = np.concatenate([emb_by_mid[m] for m in mids_with_emb], axis=0)
        cat_t = torch.as_tensor(cat_e, device=dev, dtype=torch.float32)
        offsets = [0]
        for m in mids_with_emb:
            offsets.append(offsets[-1] + len(emb_by_mid[m]))
        for ai, ad in enumerate(adapters):
            se_cat, _ = ad.encode_spec(cat_t)
            se_np = se_cat.cpu().numpy()
            for idx_m, m in enumerate(mids_with_emb):
                spec_embs_by_mid[ai][m] = se_np[offsets[idx_m] : offsets[idx_m + 1]]

    # Step 3: Per-molecule exact variance-matched blend + keepRel150 R1 guard (fail-closed per molecule!)
    n_applied = 0
    n_changed_top25 = 0
    n_changed_r1 = 0
    n_rescued_from_ext = 0
    n_r1_protected_rel150 = 0
    n_skipped_missing_emb = 0
    n_skipped_few_valid = 0
    n_errors = 0

    for mid_s in eligible_mids:
        u = union_by_mid[mid_s]
        p = pc_map[u["raw_mid"]]
        try:
            if mid_s not in spec_embs_by_mid[0]:
                n_skipped_missing_emb += 1
                continue
            u_smis = u["u_smis"]
            u_keys = u["u_keys"]
            u_sc = u["u_sc"]
            u_pri_term = u["u_pri_term"]
            ci = np.array([smi2i[s] for s in u_smis], dtype=np.int64)
            v_mask = valid_smi[ci]
            if int(v_mask.sum()) < int(min_valid_cands):
                n_skipped_few_valid += 1
                continue

            dnx_sc = np.zeros(len(ci), dtype=np.float64)
            for ai in range(len(adapters)):
                se = spec_embs_by_mid[ai][mid_s]  # (n_pols, 512)
                me = mol_embs_all[ai][ci]         # (U, 512)
                dnx_sc += (me @ se.T).mean(axis=1)
            dnx_sc /= float(len(adapters))

            # For any invalid SMILES in U, impute median valid score so variance_matched_blend never gets NaNs
            if not np.all(v_mask):
                dnx_sc = np.where(v_mask, dnx_sc, float(np.median(dnx_sc[v_mask])))
            if not np.all(np.isfinite(dnx_sc)):
                n_skipped_few_valid += 1
                continue

            sc_new = variance_matched_blend(u_sc, u_pri_term, dnx_sc, float(alpha))
            order = np.argsort(-sc_new, kind="stable")

            # Optional R1 protection: never cancel a high-confidence MS2-only novel-NP promotion (cand_rel > 150 & pop < 5)!
            if keep_rel150_r1 and len(u_raw := u["u_raw"]) > 0 and np.isfinite(u_raw[0]):
                bp = float(p.get("best_pool_fz", float("nan")))
                orig_rel = (float(u_raw[0]) - bp) if np.isfinite(bp) else 1e9
                orig_pop = float(u["u_pop"][0])
                if orig_rel > float(rel150_tau) and orig_pop < float(pop_tau):
                    if int(order[0]) != 0:
                        n_r1_protected_rel150 += 1
                    order = np.concatenate([np.array([0], dtype=np.int64), order[order != 0]])

            sel = order[: int(top_k)]
            new_pc = [u_smis[int(j)] for j in sel]
            new_keys = [u_keys[int(j)] for j in sel]
            new_fz = [float(sc_new[int(j)]) for j in sel]

            # Verify promotion_evidence integrity for the new leader before mutating `p`!
            pe = p.get("promotion_evidence") or {}
            if new_keys[0] not in pe or pe[new_keys[0]].get("smiles") != new_pc[0]:
                raise KeyError(f"Missing/mismatched promotion_evidence for leader {new_keys[0]}")

            old_keys = list(p.get("pc_keys") or [])
            if new_keys != old_keys:
                n_changed_top25 += 1
            if old_keys and new_keys[0] != old_keys[0]:
                n_changed_r1 += 1
            old_set = set(old_keys)
            n_rescued_from_ext += sum(1 for k in new_keys if k not in old_set)

            p["pc"] = new_pc
            p["pc_keys"] = new_keys
            p["pc_fz"] = new_fz
            n_applied += 1
        except Exception:
            n_errors += 1

    if strip_ext_fields:
        for p in pc_map.values():
            if isinstance(p, dict):
                for k in ("ext_pc", "ext_pc_fz", "ext_pc_keys"):
                    p.pop(k, None)

    del adapters
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    post_sha = _pc_state_sha256(pc_map)
    return dict(
        status="applied",
        mode="wave10_pubchem_dnx_vm",
        alpha=float(alpha),
        keep_rel150_r1=bool(keep_rel150_r1),
        dnx_ckpts=[str(Path(p).name) for p in dnx_ckpt_paths],
        dnx_sha256s=verified_shas,
        n_eligible_nonlib=len(eligible_mids),
        n_lib_skipped=n_lib_skipped,
        n_empty_pc=n_empty_pc,
        n_applied=n_applied,
        n_changed_top25=n_changed_top25,
        n_changed_r1=n_changed_r1,
        n_rescued_from_ext=n_rescued_from_ext,
        n_r1_protected_rel150=n_r1_protected_rel150,
        n_skipped_missing_emb=n_skipped_missing_emb,
        n_skipped_few_valid=n_skipped_few_valid,
        n_errors=n_errors,
        n_unique_smiles_scored=len(unique_smis),
        pre_sha256=pre_sha,
        post_sha256=post_sha,
        secs=round(time.time() - t0, 2),
    )
