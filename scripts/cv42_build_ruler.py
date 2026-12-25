#!/usr/bin/env python3
"""CV4.2 — Officially Auditable, Live-Parity, Strict Pure-FP32 Deterministic Ruler Builder.

Satisfies ALL 5 Codex Required Repair Items (`documents/casmi26-codex-cv41-ruler-audit-20261207.md`):
  1. Official identity join (`250/250`, `246/230`, zero stale `dreams_fp_D`, zero exact-key D2 train overlap).
  2. Strict `torch.use_deterministic_algorithms(True, warn_only=False)`, `allow_tf32=False`, Pure FP32 everywhere.
  3. FULL-PANEL Pass-1 vs Pass-2 bit-exact repeat verification (identical SHA-256 & `max_abs_diff == 0.0`!) across:
       - ALL 246 molecules for `D2_fp32` and `DNX_2seed_fp32` (reversed molecule order in Pass 2, `bs=1`)
       - ALL 246 molecules for `v10_cv`, `v9_cv`, `v7cp_cv`, and ALL 6 arm-isolated `v11_cv` arms
       - ALL 377 `sealed20` groups (query-measured neutral mass `nm` windows, ZERO truth-mass leakage!)
  4. Panel 1 (`sealed20`) builds candidate windows STRICTLY from query-measured neutral mass `nm` from `spec_meta.parquet`
     and stores exact `scorer_key` (`240` unique clusters) for structure-clustered bootstrap!
  5. Complete provenance manifest (`experiments/cv42_ruler/cv42_manifest.json`) hashing EVERY checkpoint,
     EVERY script (including live `gl_fuse.py`), environment versions, and EVERY output parquet (including enriched tables).
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import rdkit
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
ASSETS = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets"
V4MOD = ASSETS / "casmi26-v4b-models"
V4CODE = V4MOD / "code"
POOL_DIR = ASSETS / "casmi26-v2-pool"
GL_FUSE_PY = DS_ROOT / "ahmedberatozer-casmi26-glacier/gl_fuse.py"
F0_PT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
SPEC_DIR = ROOT / "remote_outputs/s9_v6_v2/work"
INTEL_DIR = ROOT / "experiments/public-intel"
D2_PT = INTEL_DIR / "d2/dreamsfp_d2.pt"
D2_SPLIT = INTEL_DIR / "d2/cache/split.parquet"
NX_F0_PT = INTEL_DIR / "nx/nx_fold0_final.pt"
DNX_S42_PT = ROOT / "experiments/dreams-nx/s1_15k_seed42/best.pt"
DNX_S1337_PT = ROOT / "experiments/dreams-nx/s1_15k_seed1337/best.pt"
QROOT = ROOT / "data/quarantine_dec7"

V10_PT = QROOT / "jnliang_v10_fwdfrag/best_validation_v10_fwdfrag.pt"
V9_PT = QROOT / "jnliang_v9_fwdfrag/best_validation_v9_fwdfrag.pt"
V7G_PT = QROOT / "jnliang_v7_xinst/v7_g_xinst_best/final_model.pt"
V7CP_PT = QROOT / "jnliang_v7_crossphys/best_validation_crossphys.pt"
V11_PT = QROOT / "jnliang_v11_isomercross/best_validation_v11_isomercross.pt"

OUT_DIR = ROOT / "experiments/cv42_ruler"
SCORE_DIR = OUT_DIR / "scores"
REPEAT_DIR = OUT_DIR / "scores_repeat_pass2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCORE_DIR.mkdir(parents=True, exist_ok=True)
REPEAT_DIR.mkdir(parents=True, exist_ok=True)

_RECORDED_LOCAL_FILES: set[Path] = set()


def record_loaded_local_modules(extra_paths: list[Path] | tuple[Path, ...] = ()) -> None:
    """Capture every loaded Python file inside the workspace (excluding .mamba* site-packages)."""
    root_res = ROOT.resolve()
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        try:
            p = Path(f).resolve()
        except Exception:
            continue
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(root_res)
        except ValueError:
            continue
        if any(part.startswith(".mamba") or part == "__pycache__" for part in rel.parts):
            continue
        _RECORDED_LOCAL_FILES.add(p)
    for ep in extra_paths:
        p = Path(ep).resolve()
        if p.is_file():
            _RECORDED_LOCAL_FILES.add(p)


def export_env_lock(out_path: Path) -> dict:
    """Export deterministic sorted environment package lockfile and return its SHA-256 digest."""
    pkgs = sorted(
        {
            f"{(d.metadata.get('Name') or d.name)}=={d.version}"
            for d in importlib.metadata.distributions()
        },
        key=lambda s: s.lower(),
    )
    header = [
        f"# python={platform.python_version()}",
        f"# platform={platform.platform()}",
        f"# torch={torch.__version__}",
        f"# cuda={torch.version.cuda}",
        f"# cudnn={torch.backends.cudnn.version()}",
        f"# rdkit={rdkit.__version__}",
        f"# numpy={np.__version__}",
        f"# pandas={pd.__version__}",
        f"# gpu={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        f"# n_packages={len(pkgs)}",
    ]
    out_path.write_text("\n".join(header + pkgs) + "\n")
    return dict(
        env_lock_path=str(out_path),
        env_lock_sha256=sha256_file(out_path),
        n_packages=len(pkgs),
    )

for p in [
    str(ROOT),
    str(ROOT / "scripts"),
    str(QROOT / "jnliang_v11_isomercross"),
    str(QROOT / "jnliang_v10_fwdfrag"),
    str(QROOT / "jnliang_v9_fwdfrag"),
    str(QROOT / "jnliang_v7_crossphys"),
    str(QROOT / "jnliang_v7_xinst"),
]:
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.bench_dreams_np_and_dnx_vs_8p import build_fp10226_cache, spec_rows_to_d2_format
from src.wave10_pubchem_d2_dnx import (
    EXPECTED_D2_SHA256,
    EXPECTED_DNX_SEED42_SHA256,
    EXPECTED_DNX_SEED1337_SHA256,
    _isolated_v4_casmi,
    load_dreams_nx_adapter,
    sha256_file,
)


def set_strict_fp32_determinism(seed: int = 20261207) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Strict warn_only=False per Codex Item 5!
    torch.use_deterministic_algorithms(True, warn_only=False)


def znorm_np(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    s = float(v.std())
    return (v - float(v.mean())) / (s if s > 1e-9 else 1.0)


def is_sealed_key(key: str) -> bool:
    h = hashlib.sha256(f"{key}_seal_v1".encode("utf-8")).digest()
    return (int.from_bytes(h[:4], "big") % 5) == 0


def build_identity_and_top100() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list], dict]:
    """Step 1: Official scorer_key identity map (250/250) and full rebuilt PubChem Top-100 (246/230)."""
    t0 = time.time()
    panel = pd.read_parquet(NP_DIR / "panel.parquet")
    pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet")
    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet")

    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=[
            "ingest_lib",
            "inchikey14",
            "normalized_smiles",
            "ms2_mzs",
            "ms2_normalized_intensities",
            "precursor_mz",
            "adduct",
            "ionization_mode",
            "collision_energy_ev",
            "base_peak_intensity",
        ],
    )
    enp = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()

    with _isolated_v4_casmi(V4CODE):
        from casmi import chem
        uniq_smis = sorted(enp["normalized_smiles"].dropna().astype(str).unique().tolist())
        smi2sk = {s: str(chem.score_key(s)) for s in uniq_smis}
        record_loaded_local_modules()

    enp["scorer_key"] = enp["normalized_smiles"].astype(str).map(smi2sk)
    p_mols = sorted(panel["molecule"].astype(str).unique().tolist())
    p_set = set(p_mols)
    enp = enp[enp["scorer_key"].isin(p_set)].copy()

    missing = sorted(p_set - set(enp["scorer_key"].unique()))
    assert len(missing) == 0, f"Missing panel molecules after scorer_key join: {missing}"

    spec_map: dict[str, list] = {}
    pol_by_mid: dict[str, str] = {}
    stored_by_sk: dict[str, str] = {}
    for sk in p_mols:
        g = enp[enp["scorer_key"] == sk]
        stored_by_sk[sk] = "|".join(sorted(g["inchikey14"].astype(str).unique().tolist()))
        modes = set(g["ionization_mode"].astype(str))
        if "positive" in modes and "negative" in modes:
            pol_by_mid[sk] = "dual"
        elif "negative" in modes:
            pol_by_mid[sk] = "neg_only"
        else:
            pol_by_mid[sk] = "pos_only"
        rows_list = []
        for r in g.itertuples(index=False):
            ce_v = r.collision_energy_ev
            if isinstance(ce_v, (list, tuple, np.ndarray)):
                ce_arr = [float(x) for x in ce_v if x is not None and np.isfinite(x)]
                ce_key = round(float(np.mean(ce_arr)), 2) if ce_arr else -1.0
            else:
                ce_key = round(float(ce_v), 2) if (ce_v is not None and np.isfinite(ce_v)) else -1.0
            mzs = np.asarray(r.ms2_mzs, dtype=np.float64)
            its = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            sort_k = (
                str(r.ionization_mode or ""),
                str(r.adduct or ""),
                round(float(r.precursor_mz), 5),
                ce_key,
                len(mzs),
                round(float(mzs[0]), 5) if len(mzs) else 0.0,
            )
            rows_list.append((
                sort_k,
                SimpleNamespace(
                    ms2_mzs=mzs,
                    ms2_normalized_intensities=its,
                    precursor_mz=float(r.precursor_mz),
                    adduct=str(r.adduct or ""),
                    ionization_mode=str(r.ionization_mode or ""),
                    collision_energy_ev=ce_v,
                    base_peak_intensity=float(r.base_peak_intensity) if (r.base_peak_intensity is not None and np.isfinite(r.base_peak_intensity)) else 0.0,
                ),
            ))
        rows_list.sort(key=lambda x: x[0])
        spec_map[sk] = [x[1] for x in rows_list]

    sp_d2 = pd.read_parquet(D2_SPLIT)
    d2_train_keys = set(sp_d2.loc[sp_d2["fold"] == "train", "key"].astype(str))
    d2_train_overlap = len(p_set & d2_train_keys)
    assert d2_train_overlap == 0, f"D2 train exact-key overlap: {d2_train_overlap}"

    pc_mols = set(pc["molecule"].astype(str).unique())
    id_rows = []
    for r in panel.sort_values("molecule").itertuples(index=False):
        sk = str(r.molecule)
        st_s = stored_by_sk[sk]
        id_rows.append(
            dict(
                molecule_id=sk,
                stored_inchikey14=st_s,
                key_changed=int(sk not in st_s.split("|")),
                true_mass=float(r.true_mass),
                n_spectra_panel=int(r.n_spectra),
                n_spectra_train_enp=len(spec_map[sk]),
                polarity=pol_by_mid[sk],
                in_pubchem_candidates=int(sk in pc_mols),
                n_pubchem_window=int(r.n_pubchem_window),
                n_truth_rows_pubchem=int(r.n_truth_rows_pubchem),
                in_d2_train=int(sk in d2_train_keys),
            )
        )
    id_df = pd.DataFrame(id_rows)
    id_path = OUT_DIR / "np250_identity_map.parquet"
    id_df.to_parquet(id_path, index=False)

    pc_off = np.load(ASSETS / "pubchem_tier__pc_off.npy", mmap_mode="r")
    pc_smi = np.load(ASSETS / "pubchem_tier__pc_smiles.npy", mmap_mode="r")

    mc_lib = {}
    for sc in ("reference_in_other_libraries", "structure_in_pool_no_reference", "structure_removed_from_pool"):
        sub = mc[mc["scenario"] == sc]
        mc_lib[sc] = sub.groupby("molecule", observed=True)["lib_max"].max().to_dict()

    rows = []
    pc_sub = pc[pc["molecule"].astype(str).isin(p_set)]
    for mid, g in pc_sub.groupby("molecule", sort=True, observed=True):
        g2 = (
            g.sort_values(["fpnet_score", "tier_row"], ascending=[False, True], kind="mergesort")
            .drop_duplicates("scorer_key", keep="first")
            .head(100)
        )
        mid_s = str(mid)
        for rk, r in enumerate(g2.itertuples(index=False), 1):
            tr_i = int(r.tier_row)
            smi = bytes(pc_smi[int(pc_off[tr_i]) : int(pc_off[tr_i + 1])]).decode("ascii")
            rows.append(
                dict(
                    molecule_id=mid_s,
                    fpnet_rank=rk,
                    scorer_key=str(r.scorer_key),
                    smiles=smi,
                    tier_row=tr_i,
                    fpnet_score=float(r.fpnet_score),
                    is_truth=int(bool(r.is_truth)),
                    in_pool=int(bool(r.in_pool)),
                    log_substances=float(r.log_substances),
                    log_pubmed=float(r.log_pubmed),
                    np_flags=int(r.np_flags),
                    polarity=pol_by_mid[mid_s],
                    lib_max_c1=float(mc_lib["reference_in_other_libraries"].get(mid_s, 0.0)),
                    lib_max_c2=float(mc_lib["structure_in_pool_no_reference"].get(mid_s, 0.0)),
                    lib_max_c3=float(mc_lib["structure_removed_from_pool"].get(mid_s, 0.0)),
                )
            )
    cand_df = pd.DataFrame(rows)

    uniq_s = sorted(cand_df["smiles"].astype(str).unique().tolist())
    s2fm, s2mw = {}, {}
    for s in uniq_s:
        m = Chem.MolFromSmiles(s)
        s2fm[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        s2mw[s] = float(rdMolDescriptors.CalcExactMolWt(m)) if m is not None else 0.0
    cand_df["formula"] = cand_df["smiles"].astype(str).map(s2fm)
    cand_df["exact_mass"] = cand_df["smiles"].astype(str).map(s2mw)
    cand_df = cand_df.sort_values(["molecule_id", "fpnet_rank"]).reset_index(drop=True)

    n_mols = int(cand_df["molecule_id"].nunique())
    n_truths = int(cand_df.groupby("molecule_id")["is_truth"].max().sum())
    assert n_mols == 246 and n_truths == 230
    assert cand_df.duplicated(["molecule_id", "scorer_key"]).sum() == 0
    assert (cand_df["smiles"].astype(str).str.len() > 0).all()

    top100_path = OUT_DIR / "np246_pubchem_top100_cv42.parquet"
    cand_df.to_parquet(top100_path, index=False)
    print(
        f"[CV4.2-Step1] Built identity map (250/250, {int(id_df['key_changed'].sum())} changed keys) & "
        f"Top-100 ({len(cand_df):,} rows, {n_mols} mols, {n_truths} truths) in {time.time()-t0:.1f}s",
        flush=True,
    )
    meta = dict(
        identity_parquet=str(id_path),
        identity_sha256=sha256_file(id_path),
        top100_parquet=str(top100_path),
        top100_sha256=sha256_file(top100_path),
        n_panel_mols=250,
        n_changed_keys=int(id_df["key_changed"].sum()),
        n_top100_mols=n_mols,
        n_top100_rows=len(cand_df),
        n_top100_truths=n_truths,
        d2_train_exact_overlap=d2_train_overlap,
    )
    return id_df, cand_df, spec_map, meta


@torch.inference_mode()
def compute_d2_pure_fp32(
    spectra_by_mid: dict[str, list[dict]],
    d2_ckpt_path: Path,
    v4code_dir: Path,
    *,
    device: str = "cuda",
    batch_size: int = 1,
    mids_order: list[str] | None = None,
    expected_sha: str = EXPECTED_D2_SHA256,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str]:
    sha = sha256_file(d2_ckpt_path)
    assert sha == expected_sha, f"D2 SHA256 mismatch: {sha} != {expected_sha}"
    with _isolated_v4_casmi(v4code_dir):
        from casmi import chem, dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra

        model = dm.load_dreams_fp(str(d2_ckpt_path), device=device)
        model.float().eval()
        if hasattr(model, "backbone") and hasattr(model.backbone, "cfg"):
            model.backbone.cfg.fourier_fp32 = True
            model.backbone.cfg.attn_fp32 = True
            for att in model.backbone.transformer_encoder.atts:
                att.fp32 = True
        n_peaks = int(getattr(model, "n_peaks", 100))
        nbits_m = int(getattr(model, "nbits", 10226))

        mids = list(mids_order) if mids_order is not None else sorted(spectra_by_mid.keys())
        items_s, mid_idx_s = [], []
        items_m, mid_idx_m = [], []
        for mi, mid in enumerate(mids):
            specs = (spectra_by_mid[mid] or [])[:16]
            if not specs:
                continue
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
            for md in (1, -1):
                grp = [s for s in specs if int(s["mode"]) == md]
                if not grp:
                    continue
                mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
                prec = float(np.median([s["prec"] for s in grp]))
                pm, pi = fpnet.prep_peaks(mm, ii, prec, n_peaks)
                ces = [float(s["ce"]) for s in grp if s.get("ce") is not None and np.isfinite(s["ce"])]
                ads = sorted(s["adduct"] for s in grp)
                ad_top = max(sorted(set(ads)), key=ads.count)
                items_m.append(dict(
                    mz=pm, it=pi, prec=prec,
                    adduct_ix=int(chem.adduct_index(ad_top)),
                    ce=float(np.mean(ces)) if ces else 0.0,
                    ce_known=1.0 if ces else 0.0,
                    n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8),
                    mode=float(md),
                ))
                mid_idx_m.append(mi)

        def run_items(items: list[dict], want_emb: bool):
            zs_list, emb_list = [], []
            for s in range(0, len(items), batch_size):
                inp = fpnet.collate(items[s : s + batch_size], device)
                if want_emb:
                    z_b, _, e_b = model(*inp, return_emb=True)
                    emb_list.append(e_b.float().cpu().numpy())
                else:
                    z_b, _ = model(*inp)
                zs_list.append(z_b.float().cpu().numpy())
            Z = np.concatenate(zs_list, 0) if zs_list else np.zeros((0, nbits_m), np.float32)
            E = np.concatenate(emb_list, 0) if emb_list else np.zeros((0, 2048), np.float32)
            return Z, E

        Z_s, _ = run_items(items_s, want_emb=False)
        Z_m, E_m = run_items(items_m, want_emb=True)

        zs_acc: dict[int, list[np.ndarray]] = defaultdict(list)
        for gi, mi in enumerate(mid_idx_s):
            zs_acc[mi].append(Z_s[gi])
        zm_acc: dict[int, list[np.ndarray]] = defaultdict(list)
        em_acc: dict[int, list[np.ndarray]] = defaultdict(list)
        for gi, mi in enumerate(mid_idx_m):
            zm_acc[mi].append(Z_m[gi])
            em_acc[mi].append(E_m[gi])

        z_by_mid, emb_by_mid = {}, {}
        for mi, mid in enumerate(mids):
            if mi in zs_acc and mi in zm_acc:
                zs_mean = np.mean(zs_acc[mi], axis=0, dtype=np.float64)
                zm_mean = np.mean(zm_acc[mi], axis=0, dtype=np.float64)
                z_by_mid[mid] = (0.5 * (zs_mean + zm_mean)).astype(np.float32)
                emb_by_mid[mid] = np.stack(em_acc[mi], axis=0).astype(np.float32)
            elif mi in zm_acc:
                z_by_mid[mid] = np.mean(zm_acc[mi], axis=0, dtype=np.float64).astype(np.float32)
                emb_by_mid[mid] = np.stack(em_acc[mi], axis=0).astype(np.float32)

        record_loaded_local_modules()
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return z_by_mid, emb_by_mid, sha


@torch.inference_mode()
def score_d2_and_dnx_fp32_with_full_repeat(
    cand_df: pd.DataFrame,
    spec_map: dict[str, list],
    device: str = "cuda",
) -> tuple[pd.DataFrame, dict]:
    """Score ALL 246 mols in Pure FP32 (`bs=1`) + FULL 246-mol reversed-order Pass-2 repeat assertion!"""
    t0 = time.time()
    mids_246 = sorted(cand_df["molecule_id"].astype(str).unique().tolist())
    sub_specs = {m: spec_map[m] for m in mids_246}
    d2_specs = spec_rows_to_d2_format(sub_specs)

    # Pass 1 (forward order, ALL 246 mols)
    z_p1, emb_p1, d2_sha = compute_d2_pure_fp32(d2_specs, D2_PT, V4CODE, device=device, batch_size=1, mids_order=mids_246)
    # Pass 2 (REVERSED order, ALL 246 mols!)
    z_p2, emb_p2, _ = compute_d2_pure_fp32(d2_specs, D2_PT, V4CODE, device=device, batch_size=1, mids_order=list(reversed(mids_246)))
    max_diff_z_full = float(max(np.abs(z_p1[m] - z_p2[m]).max() for m in mids_246))
    max_diff_e_full = float(max(np.abs(emb_p1[m] - emb_p2[m]).max() for m in mids_246))
    print(f"[CV4.2-Determinism] FULL 246-mol D2 FP32 Pass1 vs Pass2(rev): max_diff(z)={max_diff_z_full:.3e}, max_diff(emb)={max_diff_e_full:.3e}", flush=True)
    assert max_diff_z_full == 0.0 and max_diff_e_full == 0.0, f"D2 FULL repeat drift: {max_diff_z_full}, {max_diff_e_full}"

    uniq_smis = sorted(cand_df["smiles"].astype(str).unique().tolist())
    fp_packed = build_fp10226_cache(uniq_smis)

    ad42, sha42 = load_dreams_nx_adapter(DNX_S42_PT, device=device, expected_sha=EXPECTED_DNX_SEED42_SHA256)
    ad1337, sha1337 = load_dreams_nx_adapter(DNX_S1337_PT, device=device, expected_sha=EXPECTED_DNX_SEED1337_SHA256)
    ad42.float().eval(); ad1337.float().eval()

    nbits = 10226

    def _score_pass(z_map, emb_map) -> pd.DataFrame:
        rows = []
        for mid, g in cand_df.groupby("molecule_id", sort=True):
            mid_s = str(mid)
            z64 = z_map[mid_s].astype(np.float64)
            p_prob = 1.0 / (1.0 + np.exp(-np.clip(z64, -30.0, 30.0)))
            p_norm = float(np.linalg.norm(p_prob)) + 1e-12
            smis = g["smiles"].astype(str).tolist()
            sks = g["scorer_key"].astype(str).tolist()
            fps = np.stack([np.unpackbits(fp_packed[s])[:nbits] for s in smis], axis=0)
            fps64 = fps.astype(np.float64)
            d2_ll = fps64 @ z64
            d2_cos = (fps64 @ p_prob) / ((np.sqrt(fps64.sum(axis=1)) + 1e-12) * p_norm)

            e_t = torch.from_numpy(emb_map[mid_s].astype(np.float32)).to(device)
            b_t = torch.from_numpy(fps.astype(np.float32)).to(device)
            s42, _ = ad42.encode_spec(e_t); m42 = ad42.encode_mol(b_t)
            sc42 = (s42 @ m42.T).mean(dim=0).float().cpu().numpy().astype(np.float64)
            s13, _ = ad1337.encode_spec(e_t); m13 = ad1337.encode_mol(b_t)
            sc13 = (s13 @ m13.T).mean(dim=0).float().cpu().numpy().astype(np.float64)
            sc_dnx = 0.5 * (sc42 + sc13)
            for s, sk, ll, cs, v42, v13, vavg in zip(smis, sks, d2_ll, d2_cos, sc42, sc13, sc_dnx):
                rows.append(dict(
                    molecule_id=mid_s, scorer_key=sk, smiles=s,
                    d2_ll_fp32=float(ll), d2_cos_fp32=float(cs),
                    dnx_s42_fp32=float(v42), dnx_s1337_fp32=float(v13), dnx_2seed_fp32=float(vavg),
                ))
        return pd.DataFrame(rows)

    sc_p1 = _score_pass(z_p1, emb_p1)
    sc_p2 = _score_pass(z_p2, emb_p2)
    del ad42, ad1337; torch.cuda.empty_cache()

    max_diff_table = float(max(
        np.abs(sc_p1[c].to_numpy() - sc_p2[c].to_numpy()).max()
        for c in ("d2_ll_fp32", "d2_cos_fp32", "dnx_s42_fp32", "dnx_s1337_fp32", "dnx_2seed_fp32")
    ))
    print(f"[CV4.2-Determinism] FULL 24,544-row D2+DNX table Pass1 vs Pass2 max_diff={max_diff_table:.3e}", flush=True)
    assert max_diff_table == 0.0, f"Full D2+DNX score table drift: {max_diff_table}"

    out_path = SCORE_DIR / "np246_top100_d2_dnx_fp32.parquet"
    rep_p2 = REPEAT_DIR / "np246_top100_d2_dnx_fp32_pass2.parquet"
    sc_p1.to_parquet(out_path, index=False)
    sc_p2.to_parquet(rep_p2, index=False)
    sha_p1, sha_p2 = sha256_file(out_path), sha256_file(rep_p2)
    assert sha_p1 == sha_p2, f"D2+DNX parquet SHA mismatch: {sha_p1} != {sha_p2}"

    print(f"[CV4.2-Step2] Saved {out_path} & {rep_p2} (SHA={sha_p1[:16]}..., bit-exact repeat PASS) in {time.time()-t0:.1f}s", flush=True)
    meta = dict(
        pass1_parquet=str(out_path),
        pass1_sha256=sha_p1,
        pass2_parquet=str(rep_p2),
        pass2_sha256=sha_p2,
        scores_parquet=str(out_path),
        scores_sha256=sha_p1,
        full_246mol_d2_pass2_max_abs_diff_z=max_diff_z_full,
        full_246mol_d2_pass2_max_abs_diff_emb=max_diff_e_full,
        full_24544row_d2_dnx_pass2_max_abs_diff=max_diff_table,
        full_repeat_sha256_identical=(sha_p1 == sha_p2),
    )
    return sc_p1, meta


def build_enriched_and_arm_25_lists(cand_df: pd.DataFrame, sc_df: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict]:
    m = cand_df.copy()
    m["d2_ll_fp32"] = sc_df["d2_ll_fp32"].values
    m["dnx_2seed_fp32"] = sc_df["dnx_2seed_fp32"].values

    for col in ("fpnet_score", "d2_ll_fp32", "dnx_2seed_fp32"):
        mu = m.groupby("molecule_id")[col].transform("mean")
        sd = m.groupby("molecule_id")[col].transform("std").replace(0.0, 1.0).fillna(1.0)
        m[col + "_z"] = (m[col] - mu) / sd

    rng = np.random.default_rng(20261207)
    shuf_z = np.zeros(len(m), dtype=np.float64)
    for _, idx in m.groupby("molecule_id", sort=True).groups.items():
        arr = m.loc[idx, "dnx_2seed_fp32_z"].to_numpy(copy=True)
        rng.shuffle(arr)
        shuf_z[idx] = arr
    m["shuf_dnx_z"] = shuf_z

    m["blend_d2_05dnx"] = m["d2_ll_fp32_z"] + 0.50 * m["dnx_2seed_fp32_z"]
    m["ctrl_d2_05base"] = m["d2_ll_fp32_z"] + 0.50 * m["fpnet_score_z"]
    m["ctrl_d2_05shuf"] = m["d2_ll_fp32_z"] + 0.50 * m["shuf_dnx_z"]

    enr_path = OUT_DIR / "np246_top100_enriched_fp32.parquet"
    m.to_parquet(enr_path, index=False)

    arm_cols = {
        "base_fp25": None,
        "f7a_d2": "d2_ll_fp32",
        "f7a_dnx": "dnx_2seed_fp32",
        "f7a_d2_05dnx": "blend_d2_05dnx",
        "f7a_d2_05ctrl": "ctrl_d2_05base",
        "f7a_d2_05shuf": "ctrl_d2_05shuf",
    }
    arms_df: dict[str, pd.DataFrame] = {}
    for arm_name, col in arm_cols.items():
        chunks = []
        for mid, g in m.groupby("molecule_id", sort=True):
            g_base = g.sort_values(["fpnet_rank", "tier_row"], ascending=[True, True], kind="mergesort")
            if col is None:
                sel = g_base.head(25).copy()
            else:
                top12 = g_base.head(12)
                used = set(top12["scorer_key"].astype(str).tolist())
                g_alt = g.sort_values([col, "fpnet_rank"], ascending=[False, True], kind="mergesort")
                extra = []
                for idx_r in g_alt.index:
                    sk = str(g_alt.at[idx_r, "scorer_key"])
                    if sk not in used:
                        used.add(sk)
                        extra.append(idx_r)
                        if len(extra) >= 13:
                            break
                sel = pd.concat([top12, g_alt.loc[extra]], axis=0).copy()
                if len(sel) < 25:
                    for idx_r in g_base.iloc[12:].index:
                        sk = str(g_base.at[idx_r, "scorer_key"])
                        if sk not in used:
                            used.add(sk)
                            sel = pd.concat([sel, g_base.loc[[idx_r]]], axis=0)
                            if len(sel) >= 25:
                                break
            sel["arm_slot"] = np.arange(1, len(sel) + 1, dtype=np.int64)
            chunks.append(sel)
        arms_df[arm_name] = pd.concat(chunks, axis=0, ignore_index=True)
    return arms_df, dict(enriched_parquet=str(enr_path), enriched_sha256=sha256_file(enr_path))


@torch.inference_mode()
def score_jnliang_4p_with_full_repeat(
    arms_df: dict[str, pd.DataFrame],
    spec_map: dict[str, list],
    device: str = "cuda",
) -> dict:
    """Score jnliang 4P (`v10`, `v9`, `v7cp`, 6 arm-isolated `v11`) in Pure FP32 + FULL Pass-2 repeat digest!"""
    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    import v7_crossphys_kit as v7c
    import v7_xinst_kit as v7k
    import v9_fwdfrag_kit as v9k
    import v10_fwdfrag_kit as v10k
    import v11_isomer_crossphys_kit as v11k

    t0 = time.time()
    sup = pd.concat(list(arms_df.values()), axis=0, ignore_index=True).drop_duplicates(["molecule_id", "smiles"])
    sup = sup.sort_values(["molecule_id", "smiles"]).reset_index(drop=True)
    cands_sup = {str(mid): g["smiles"].astype(str).tolist() for mid, g in sup.groupby("molecule_id", sort=True)}
    uniq_smis = sorted({s for cs in cands_sup.values() for s in cs})
    print(f"[CV4.2-4P] Parsing {len(uniq_smis):,} unique SMILES across superset ({len(sup):,} pairs)...", flush=True)

    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, fcache255, fcache256, fcache191, elcache, ftcache = {}, {}, {}, {}, {}, {}, {}
    for s in uniq_smis:
        fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
        fcache[s] = fi
        mol = Chem.MolFromSmiles(str(s))
        if fi is not None and mol is not None:
            elcache[s] = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][:int(fi["n_atoms"])], dtype=np.uint8)
            fm = rdMolDescriptors.CalcMolFormula(mol)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)
            fm = ""
        gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)
        ft_arr, _ = v6k.parse_formula_targets([fm])
        ftcache[s] = ft_arr[0]
    print(f"[CV4.2-4P] Parse done in {time.time()-t0:.1f}s", flush=True)

    dev = torch.device(device)
    out_meta: dict[str, dict] = {}

    def _to_df(d: dict[str, dict[str, float | None]], col: str) -> pd.DataFrame:
        rows = [
            {"molecule_id": m, "smiles": s, col: (np.nan if v is None else float(v))}
            for m in sorted(d.keys())
            for s, v in d[m].items()
        ]
        return pd.DataFrame(rows)

    def _verify_and_save(name: str, d1: dict, d2: dict, col: str) -> None:
        df1, df2 = _to_df(d1, col), _to_df(d2, col)
        assert (df1["molecule_id"].values == df2["molecule_id"].values).all()
        assert (df1["smiles"].values == df2["smiles"].values).all()
        v1, v2 = df1[col].to_numpy(dtype=np.float64), df2[col].to_numpy(dtype=np.float64)
        na_eq = bool((np.isnan(v1) == np.isnan(v2)).all())
        assert na_eq, f"NaN mask mismatch in {name}"
        ok = ~np.isnan(v1)
        max_d = float(np.abs(v1[ok] - v2[ok]).max()) if ok.any() else 0.0
        p1 = SCORE_DIR / f"{name}.parquet"
        p2 = REPEAT_DIR / f"{name}_pass2.parquet"
        df1.to_parquet(p1, index=False)
        df2.to_parquet(p2, index=False)
        s1, s2 = sha256_file(p1), sha256_file(p2)
        print(f"[CV4.2-4P-Repeat] {name:30s}: max_diff={max_d:.3e}, sha_eq={s1==s2} ({s1[:12]}...)", flush=True)
        assert max_d == 0.0 and s1 == s2, f"Repeat drift in {name}: max_d={max_d}"
        out_meta[name] = dict(
            pass1_parquet=str(p1),
            pass1_sha256=s1,
            pass2_parquet=str(p2),
            pass2_sha256=s2,
            parquet=str(p1),
            sha256=s1,
            full_repeat_max_diff=max_d,
            full_repeat_sha_identical=(s1 == s2),
        )

    # 1. V10 (Pass 1 forward + Pass 2 reversed!)
    t1 = time.time()
    ck = torch.load(V10_PT, map_location=dev, weights_only=False)
    net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev).float()
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()

    def _run_v10(mids_seq):
        out = {}
        for mid in mids_seq:
            cs = cands_sup[mid]
            rows = spec_map.get(mid, [])[:32]
            if not rows: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, dev)
            H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
            Ag10 = H10.shape[1]
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for s in cs:
                fi10 = fcache.get(s)
                if fi10 is not None and len(fi10["mass"]) > 255:
                    if s not in fcache255:
                        fcache255[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
                    fi10 = fcache255[s]
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(fi10, max_atoms=Ag10, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2: continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            if not cgroups: continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                c10 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                    torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                    torch.ones((K,), dtype=torch.float32, device=dev),
                    torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                )
                p10 = net.predict_from_graph_tokens(
                    H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                    torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                )
                p10_np = p10.float().cpu().numpy()
                fg_l = [v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                            mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
        return out

    mids_sup = sorted(cands_sup.keys())
    v10_p1 = _run_v10(mids_sup)
    v10_p2 = _run_v10(list(reversed(mids_sup)))
    del net, ck; torch.cuda.empty_cache()
    _verify_and_save("np246_sup_v10_fp32", v10_p1, v10_p2, "v10_cv")
    print(f"[CV4.2-4P] v10_cv 2-pass done in {time.time()-t1:.1f}s", flush=True)

    # 2. V9 (Pass 1 forward + Pass 2 reversed!)
    t1 = time.time()
    ck = torch.load(V9_PT, map_location=dev, weights_only=False)
    net = v9k.V9TimsFwdFrag(ck["cfg"]).to(dev).float()
    net.load_state_dict(ck["state_dict"], strict=True); net.eval()

    def _run_v9(mids_seq):
        out = {}
        for mid in mids_seq:
            cs = cands_sup[mid]
            rows = spec_map.get(mid, [])[:32]
            if not rows: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, dev)
            H9, av9, gm9, adj9 = net.encode_graphs(gb, edge_drop=0.0)
            Ag9 = H9.shape[1]
            mr_l, ff_l, fm_l, fn_l = [], [], [], []
            for s in cs:
                fi9 = fcache.get(s)
                if fi9 is not None and len(fi9["mass"]) > 256:
                    if s not in fcache256:
                        fcache256[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=256, return_masks=True)
                    fi9 = fcache256[s]
                mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fi9, max_atoms=Ag9, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); fn_l.append(fn)
            max_k = max(max(fn_l), 1)
            mret_t = torch.zeros((K, max_k, Ag9), dtype=torch.float32, device=dev)
            fft_t = torch.zeros((K, max_k, 10), dtype=torch.float32, device=dev)
            fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret_t[ci, :fn, :Ag9] = torch.from_numpy(mr_l[ci][:, :Ag9]).to(dev)
                    fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt_t[ci, :fn] = True
            cgroups = defaultdict(list)
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2: continue
                ad = str(getattr(r, "adduct", "") or "")
                aid = v6k.adduct_to_index(ad)
                pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
            if not cgroups: continue
            sc_tot = np.zeros(K, dtype=np.float64); nsp = 0
            for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                c9 = net.encode_condition(
                    torch.full((K,), aid, dtype=torch.long, device=dev),
                    torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                    torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                    torch.ones((K,), dtype=torch.float32, device=dev),
                    torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                )
                p9 = net.predict_from_graph_tokens(
                    H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                    torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                )
                p9_np = p9.float().cpu().numpy()
                for mz, it, prec in spl:
                    for ci in range(K):
                        if fn_l[ci] == 0: continue
                        c75, _, _ = v9k.score_forward_merged_stein_scott(
                            mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, :fn_l[ci], :],
                            ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                        )
                        sc_tot[ci] += c75
                    nsp += 1
            if nsp > 0:
                out[mid] = {s: (float(sc_tot[i] / nsp) if vg[i] else None) for i, s in enumerate(cs)}
        return out

    v9_p1 = _run_v9(mids_sup)
    v9_p2 = _run_v9(list(reversed(mids_sup)))
    del net, ck; torch.cuda.empty_cache()
    _verify_and_save("np246_sup_v9_fp32", v9_p1, v9_p2, "v9_cv")
    print(f"[CV4.2-4P] v9_cv 2-pass done in {time.time()-t1:.1f}s", flush=True)

    # 3. V7-CrossPhys (Pass 1 forward + Pass 2 reversed!)
    t1 = time.time()
    gck = torch.load(V7G_PT, map_location=dev, weights_only=False)
    gnet = v7k.V7GraphXInst(gck["cfg"]).to(dev).float(); gnet.load_state_dict(gck["state_dict"], strict=True); gnet.eval()
    cpck = torch.load(V7CP_PT, map_location=dev, weights_only=False)
    cphead = v7c.V7CrossPhysHead(**cpck["cfg"]).to(dev).float(); cphead.load_state_dict(cpck["state_dict"], strict=True); cphead.eval()
    P_CP = 48

    def _run_v7cp(mids_seq):
        out = {}
        for mid in mids_seq:
            cs = cands_sup[mid]
            rows = spec_map.get(mid, [])[:32]
            if not rows: continue
            vrecs = []
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 3: continue
                add = str(getattr(r, "adduct", "") or "")
                pol_f = v6k.parse_pol(getattr(r, "ionization_mode", ""), add)
                pol_i = 1 if pol_f >= 0.0 else -1
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                meta4 = v6k.build_meta_v4(prec, cev, cek, pol_f)
                aid = v6k.adduct_to_index(add)
                m48, i48 = mz, it
                if len(m48) > P_CP:
                    top = np.argsort(-i48)[:P_CP]; top.sort()
                    m48, i48 = m48[top], i48[top]
                L48 = len(m48); pk48 = np.zeros((P_CP, 4), dtype=np.float32)
                pk48[:L48, 0] = (m48 / 1000.0).astype(np.float32)
                pk48[:L48, 1] = np.sqrt(np.clip(i48, 0.0, 1.0)).astype(np.float32)
                pk48[:L48, 2] = (np.log1p(100.0 * np.clip(i48, 0.0, 1.0)) / math.log1p(100.0)).astype(np.float32)
                pk48[:L48, 3] = (np.maximum(0.0, prec - m48) / 1000.0).astype(np.float32)
                vrecs.append((pk48, L48, meta4, aid, m48, i48, prec, pol_i, add))
                if len(vrecs) >= 16: break
            if not vrecs: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            gb = v6k.collate_graphs(gs, dev)
            ha, av, _, _, _ = v7c.extract_v7g_graph_tokens(gnet, gb)
            ha_f = ha.float(); Ag = ha_f.shape[1]
            ft_c = torch.from_numpy(np.stack([ftcache[s] for s in cs], axis=0)).to(dev, dtype=torch.float32)
            x4 = torch.from_numpy(np.stack([v[0] for v in vrecs])).to(dev)
            l4 = torch.tensor([v[1] for v in vrecs], device=dev, dtype=torch.long)
            m4 = torch.from_numpy(np.stack([v[2] for v in vrecs])).to(dev)
            a4 = torch.tensor([v[3] for v in vrecs], device=dev, dtype=torch.long)
            hp_b, pv_b, _, _, _, fp_b, ql_b = v7c.extract_v7g_tokens(gnet, x4, l4, m4, a4)
            wq4 = torch.softmax(ql_b.float(), dim=0).cpu().numpy()
            sccp = np.zeros(K, dtype=np.float64)
            for bi, (pk48, L48, meta4, aid, m48, i48, prec, pol_i, add) in enumerate(vrecs):
                fl1 = (fp_b[bi : bi + 1].float() - ft_c).abs().mean(dim=-1)
                pf_np = np.zeros((K, P_CP, Ag, 6), dtype=np.float32)
                pp_np = np.zeros((K, P_CP, 4), dtype=np.float32)
                ms_np = np.zeros((K, 4), dtype=np.float32)
                cm_np = np.zeros((K, 3), dtype=np.float32)
                for ci, s in enumerate(cs):
                    fi = fcache.get(s)
                    na = min(Ag, int(fi["n_atoms"])) if fi is not None else 0
                    cal, raw_m, cov1, fexp = mk.score_spectrum_magma_v2(m48, i48, prec, pol_i, add, fi, ppm_sigma=7.0)
                    ms_np[ci] = [cal, raw_m, cov1, fexp]
                    nf = float(len(fi["mass"])) if fi is not None else 0.0
                    nr = float(fi["n_rings"]) if fi is not None else 0.0
                    cm_np[ci] = [math.log1p(max(na, 1)) / 4.5, math.log1p(nr) / 2.5, math.log1p(nf / max(prec - 55.0, 100.0))]
                    if L48 > 0 and na > 0:
                        pf, pp = mk.build_peak_atom_cleavage_features(m48, prec, pol_i, add, fi, int(fi["n_atoms"]), ppm_sigma=7.0)
                        pf_np[ci, :L48, :na, :] = pf[:, :na, :]; pp_np[ci, :L48, :] = pp
                ms_t = torch.from_numpy(ms_np).to(dev); cm_t = torch.from_numpy(cm_np).to(dev)
                cphys = torch.cat([ms_t, (fl1.clamp_max(5.0) / 5.0).unsqueeze(-1), cm_t], dim=-1)
                hp_r = hp_b[bi : bi + 1].float().expand(K, P_CP, -1); pv_r = pv_b[bi : bi + 1].expand(K, P_CP)
                scc, _ = cphead(hp_r, pv_r, ha_f, av, torch.from_numpy(pf_np).to(dev), torch.from_numpy(pp_np).to(dev), cphys, ms_t[:, 0])
                sccp += float(wq4[bi]) * scc.float().cpu().numpy()
            out[mid] = {s: (float(sccp[i]) if vg[i] else None) for i, s in enumerate(cs)}
        return out

    cp_p1 = _run_v7cp(mids_sup)
    cp_p2 = _run_v7cp(list(reversed(mids_sup)))
    del gnet, gck, cphead, cpck; torch.cuda.empty_cache()
    _verify_and_save("np246_sup_v7cp_fp32", cp_p1, cp_p2, "v7cp_cv")
    print(f"[CV4.2-4P] v7cp_cv 2-pass done in {time.time()-t1:.1f}s", flush=True)

    # 4. V11-IsomerCross (STRICTLY ARM-ISOLATED, Pass 1 forward + Pass 2 reversed for EVERY arm!)
    t1 = time.time()
    v11ck = torch.load(V11_PT, map_location=dev, weights_only=False)
    v11net = v11k.V11MultiSpecIsomerCrossPhys(v11ck["cfg"]).to(dev).float()
    v11net.load_state_dict(v11ck["state_dict"], strict=True); v11net.eval()

    def _run_v11(adf: pd.DataFrame, rev: bool) -> dict:
        out = {}
        grps = list(adf.groupby("molecule_id", sort=True))
        if rev:
            grps = list(reversed(grps))
        for mid, g in grps:
            mid_s = str(mid)
            cs = g["smiles"].astype(str).tolist()
            rows = spec_map.get(mid_s, [])[:32]
            if not rows or len(cs) < 2: continue
            aids, pols, ces, ceks, precs, mzs, its = [], [], [], [], [], [], []
            for r in rows:
                prec = float(r.precursor_mz)
                mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                if not np.isfinite(prec) or prec <= 0 or len(mz) != len(it) or len(mz) < 2: continue
                ad = str(getattr(r, "adduct", "") or "")
                aids.append(v6k.adduct_to_index(ad))
                pols.append(1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1)
                cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                ces.append(cev); ceks.append(cek); precs.append(prec); mzs.append(mz); its.append(it)
            if not aids: continue
            gs = [dummy_g if gcache.get(s) is None else gcache[s] for s in cs]
            vg = [gcache.get(s) is not None for s in cs]
            if sum(vg) < 2: continue
            K = len(cs)
            sel = v11k.select_diverse_spectra_indices(aids, pols, ces, [1] * len(aids), max_specs=4, rng=None)
            sps = [(mzs[i], its[i], precs[i], aids[i], pols[i], ces[i], ceks[i], 1.0) for i in sel]
            pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
            mpl = max(int(pk["pk_valid"].sum()), 1)
            sb = {k: torch.from_numpy(v[:mpl]).unsqueeze(0).to(dev) for k, v in pk.items()}
            gb = v6k.collate_graphs(gs, dev)
            frags = []
            for s in cs:
                fi11 = fcache.get(s)
                if fi11 is not None and len(fi11["mass"]) > 191:
                    if s not in fcache191:
                        fcache191[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=191, return_masks=True)
                    fi11 = fcache191[s]
                frags.append(v11k.build_v11_frag_arrays(fi11, max_atoms=96, max_frags=192))
            mf = max(max(f[4] for f in frags), 1)
            mr = torch.zeros((K, mf, 96), dtype=torch.float32, device=dev)
            fm = torch.zeros((K, mf), dtype=torch.float32, device=dev)
            fc = torch.zeros((K, mf), dtype=torch.float32, device=dev)
            fd = torch.zeros((K, mf), dtype=torch.uint8, device=dev)
            fv = torch.zeros((K, mf), dtype=torch.bool, device=dev)
            for ci, (a, b, c, d, fn) in enumerate(frags):
                if fn > 0:
                    mr[ci, :fn] = torch.from_numpy(a).to(dev)
                    fm[ci, :fn] = torch.from_numpy(b).to(dev)
                    fc[ci, :fn] = torch.from_numpy(c).to(dev)
                    fd[ci, :fn] = torch.from_numpy(d).to(dev)
                    fv[ci, :fn] = True
            lg11, _, _ = v11net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
            sc11 = lg11[0].float().cpu().numpy()
            out[mid_s] = {s: (float(sc11[i]) if (vg[i] and math.isfinite(float(sc11[i]))) else None) for i, s in enumerate(cs)}
        return out

    for arm_name, adf in arms_df.items():
        v11_p1 = _run_v11(adf, rev=False)
        v11_p2 = _run_v11(adf, rev=True)
        _verify_and_save(f"np246_{arm_name}_v11_fp32", v11_p1, v11_p2, "v11_cv")
    del v11net, v11ck; torch.cuda.empty_cache()
    print(f"[CV4.2-4P] All 6 arm-isolated v11 2-pass checks done in {time.time()-t1:.1f}s", flush=True)
    return out_meta


@torch.inference_mode()
def run_sealed20_query_nm_fp32_with_full_repeat(device: str = "cuda") -> dict:
    """Pure FP32 `sealed20` (N=377 groups, 240 unique scorer_keys) using QUERY-DERIVED measured `nm` windows + FULL Pass-2 repeat!"""
    t0 = time.time()
    with _isolated_v4_casmi(V4CODE):
        from casmi import dreams_model as dm, fpnet6 as fpnet
        from casmi.spectra import merge_spectra

        d2_base = dm.load_dreams_fp(str(D2_PT), device=device).float().eval()
        d2_base.backbone.cfg.fourier_fp32 = True
        d2_base.backbone.cfg.attn_fp32 = True
        for att in d2_base.backbone.transformer_encoder.atts:
            att.fp32 = True

        bank = fpnet.ModelBank(
            [str(V4MOD / "fe_A.pt"), str(V4MOD / "fe_B.pt"), str(F0_PT)],
            device=device,
            dtype=torch.float32,
            dreams_attn_fp32=True,
        )
        for m in bank.models:
            m.float().eval()

        class NX(fpnet.FPNet):
            def __init__(self, nbits, d=512, layers=8, heads=8, emb=512):
                super().__init__(nbits, d=d, layers=layers, heads=heads)
                self.emb_dim = emb
                self.sproj = nn.Sequential(nn.Linear(2 * d, 1024), nn.GELU(), nn.Linear(1024, emb))
                self.tower = nn.Sequential(
                    nn.Linear(nbits, 1024), nn.GELU(), nn.Dropout(0.1),
                    nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, emb),
                )
                self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

            def spec(self, *inp):
                z, el, e = self.forward(*inp, return_emb=True)
                return z.float(), el.float(), F.normalize(self.sproj(e).float(), dim=-1)

            def mol(self, bits):
                return F.normalize(self.tower(bits).float(), dim=-1)

        ck_nx = torch.load(NX_F0_PT, map_location="cpu", weights_only=False)
        nx_model = NX(ck_nx["nbits"], d=ck_nx["d"], layers=ck_nx["layers"], heads=ck_nx.get("heads", 8), emb=ck_nx["emb"])
        nx_model.load_state_dict(ck_nx["model"])
        nx_model = nx_model.to(device).float().eval()

        ad42, _ = load_dreams_nx_adapter(DNX_S42_PT, device=device, expected_sha=EXPECTED_DNX_SEED42_SHA256)
        ad1337, _ = load_dreams_nx_adapter(DNX_S1337_PT, device=device, expected_sha=EXPECTED_DNX_SEED1337_SHA256)
        ad42.float().eval(); ad1337.float().eval()
        dnx_ads = [ad42, ad1337]

        off = np.load(SPEC_DIR / "spec_off.npy", mmap_mode="r")
        mz_all = np.load(SPEC_DIR / "spec_mz.npy", mmap_mode="r")
        it_all = np.load(SPEC_DIR / "spec_it.npy", mmap_mode="r")
        # CRITICAL Codex Item 3: load query-derived measured neutral mass `nm`!
        meta = pd.read_parquet(SPEC_DIR / "spec_meta.parquet", columns=["sid", "adduct_ix", "mode", "precursor_mz", "ce_mean", "ce_n", "nm"])
        sid_arr = meta["sid"].values.astype(np.int64)
        adix_arr = meta["adduct_ix"].values.astype(np.int64)
        mode_arr = meta["mode"].values.astype(np.int64)
        prec_arr = meta["precursor_mz"].values.astype(np.float64)
        ce_arr = meta["ce_mean"].values.astype(np.float64)
        cen_arr = meta["ce_n"].values.astype(np.int64)
        nm_arr = meta["nm"].values.astype(np.float64)

        st = pd.read_parquet(POOL_DIR / "train_structs.parquet", columns=["sid", "key"])
        pool = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass"])
        pmass = pool["mass"].values.astype(np.float64)
        k2p = dict(zip(pool["key"].astype(str).values, np.arange(len(pool))))
        sid2pid = np.full(int(st["sid"].max()) + 1, -1, dtype=np.int64)
        sid2key: dict[int, str] = {}
        for s_i, k_s in zip(st["sid"].values.astype(np.int64), st["key"].astype(str).values):
            sid2pid[s_i] = k2p.get(k_s, -1)
            sid2key[int(s_i)] = str(k_s)
        pfp = torch.from_numpy(np.load(POOL_DIR / "pool_fp.npy")).to(device)
        nbits = len(np.load(POOL_DIR / "fp_bits.npy"))

        sp_d2 = pd.read_parquet(D2_SPLIT)
        f0_hold_keys = set(pd.read_parquet(F0_SPLIT)["key"].astype(str))

        def items_of(entries):
            items = []
            for idxs, _, _, _, _ in entries:
                i = idxs[0]
                if len(idxs) == 1:
                    mz, it = mz_all[off[i] : off[i + 1]].astype(np.float64), it_all[off[i] : off[i + 1]].astype(np.float64)
                    ce, nm_c = ce_arr[i], max(1, int(cen_arr[i]))
                else:
                    mz, it = merge_spectra(
                        [(mz_all[off[j] : off[j + 1]].astype(np.float64), it_all[off[j] : off[j + 1]].astype(np.float64)) for j in idxs]
                    )
                    ces = ce_arr[idxs]; ces = ces[~np.isnan(ces)]
                    ce = float(ces.mean()) if len(ces) else np.nan
                    nm_c = int(sum(max(1, int(cen_arr[j])) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, float(prec_arr[i]))
                items.append(dict(
                    mz=pm, it=pi, prec=float(prec_arr[i]), adduct_ix=int(adix_arr[i]),
                    ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                    n_merged=min(nm_c, 8), mode=float(mode_arr[i]),
                ))
            return items

        domains = ("np", "nplib", "syn", "plusk", "twin")
        arm_names = [
            "Base_Prod_AB_0.5F0",
            "D2_alone",
            "DNX_2seed_alone",
            "NX_f0_alone",
            "Prod+1.0D2",
            "Fusion: z(Prod+1D2)+0.50z(DNX)",
            "Ctrl_Base: z(Prod+1D2)+0.50z(Prod)",
            "Ctrl_D2: z(Prod+1D2)+0.50z(D2)",
            "Ctrl_NXf0: z(Prod+1D2)+0.50z(NX_f0)",
            "Ctrl_ShufDNX: z(Prod+1D2)+0.50z(ShufDNX)",
            "D2only_Fusion: z(D2)+0.50z(DNX)",
            "D2only_CtrlBase: z(D2)+0.50z(Prod)",
            "D2only_CtrlShuf: z(D2)+0.50z(ShufDNX)",
        ]

        def _eval_sealed20_pass(rev_dom: bool) -> pd.DataFrame:
            per_group_rows = []
            dom_seq = list(reversed(domains)) if rev_dom else list(domains)
            for dom in dom_seq:
                sub = sp_d2[(sp_d2["fold"] == dom) & (sp_d2["key"].astype(str).isin(f0_hold_keys))]
                sub = sub[sub["key"].astype(str).map(is_sealed_key)]
                sub_sids = set(sub["sid"].values.astype(np.int64))
                mask = np.isin(sid_arr, list(sub_sids)) & (sid2pid[sid_arr] >= 0)
                groups = {}
                for idx in np.where(mask)[0]:
                    groups.setdefault((int(sid_arr[idx]), int(mode_arr[idx])), []).append(int(idx))
                ent = []
                for gk in sorted(groups):
                    idxs = groups[gk][:8]
                    nms = nm_arr[idxs]
                    nms = nms[np.isfinite(nms)]
                    assert len(nms) > 0, f"No finite measured nm for group {gk}"
                    q_nm = float(np.median(nms))
                    ent.append((idxs, int(sid2pid[gk[0]]), int(gk[1]), int(gk[0]), q_nm))
                if rev_dom:
                    ent = list(reversed(ent))
                items = items_of(ent)

                # bs=1 Pure FP32 guarantees 100% order-invariance across Pass1 vs Pass2(rev)!
                z_bank = [[] for _ in bank.models]
                zD2_l, eNX_l = [], []
                eDNX_l = [[], []]
                for itm in items:
                    inp = fpnet.collate([itm], device)
                    for bi, bm in enumerate(bank.models):
                        zb, _ = bm(*inp)
                        z_bank[bi].append(zb.float().cpu().numpy())
                    zd2, _, emb_b = d2_base(*inp, return_emb=True)
                    _, _, enx = nx_model.spec(*inp)
                    zD2_l.append(zd2.float().cpu().numpy())
                    eNX_l.append(enx.float().cpu().numpy())
                    for mi, ad in enumerate(dnx_ads):
                        se, _ = ad.encode_spec(emb_b.float())
                        eDNX_l[mi].append(se.float().cpu().numpy())
                z_all = [np.concatenate(zl, 0) for zl in z_bank]
                zProd = 0.5 * (z_all[0] + z_all[1]) + 0.5 * z_all[2]
                zD2 = np.concatenate(zD2_l, 0)
                eNX = np.concatenate(eNX_l, 0)
                eDNX = [np.concatenate(l, 0) for l in eDNX_l]

                for i, (_, pid, md, sid_v, q_nm) in enumerate(ent):
                    # STRICTLY query-derived measured neutral mass window (±10 ppm around q_nm, ZERO truth mass!)
                    tol = q_nm * 10e-6
                    lo = int(np.searchsorted(pmass, q_nm - tol, "left"))
                    hi = int(np.searchsorted(pmass, q_nm + tol, "right"))
                    sk = sid2key[sid_v]
                    in_win = bool(lo <= pid < hi)
                    rec = {
                        "domain": dom,
                        "scorer_key": sk,
                        "sid": sid_v,
                        "mode": md,
                        "q_nm": q_nm,
                        "n_cands": int(hi - lo),
                        "truth_in_window": int(in_win),
                    }
                    if (not in_win) or (hi <= lo):
                        for a in arm_names:
                            rec[a] = 0.0
                        per_group_rows.append(rec)
                        continue

                    t = pid - lo
                    F_gpu = fpnet.unpack_gpu(pfp[lo:hi], nbits).float()
                    Z_st = torch.as_tensor(np.stack([zProd[i], zD2[i]], axis=1), device=device, dtype=torch.float32)
                    S = (F_gpu @ Z_st).cpu().numpy().astype(np.float64)
                    sProd, sD2 = S[:, 0], S[:, 1]
                    mnx = nx_model.mol(F_gpu)
                    sNX = (mnx.float() @ torch.as_tensor(eNX[i], device=device, dtype=torch.float32)).cpu().numpy().astype(np.float64)
                    sDNX_acc = np.zeros(hi - lo, dtype=np.float64)
                    for mi, ad in enumerate(dnx_ads):
                        mdnx = ad.encode_mol(F_gpu)
                        sDNX_acc += (mdnx.float() @ torch.as_tensor(eDNX[mi][i], device=device, dtype=torch.float32)).cpu().numpy().astype(np.float64)
                    sDNX = sDNX_acc / len(dnx_ads)

                    zP = znorm_np(sProd)
                    zD = znorm_np(sD2)
                    zP1D2 = znorm_np(sProd + 1.0 * sD2)
                    zNX = znorm_np(sNX)
                    zDNX = znorm_np(sDNX)
                    # Deterministic per-group shuffle seed derived from (dom, sid, mode) so Pass1 == Pass2(rev)!
                    g_seed = int.from_bytes(hashlib.sha256(f"{dom}:{sid_v}:{md}:20261207".encode()).digest()[:4], "big")
                    zShuf = zDNX.copy()
                    np.random.default_rng(g_seed).shuffle(zShuf)

                    smap = {
                        "Base_Prod_AB_0.5F0": sProd,
                        "D2_alone": sD2,
                        "DNX_2seed_alone": sDNX,
                        "NX_f0_alone": sNX,
                        "Prod+1.0D2": sProd + 1.0 * sD2,
                        "Fusion: z(Prod+1D2)+0.50z(DNX)": zP1D2 + 0.50 * zDNX,
                        "Ctrl_Base: z(Prod+1D2)+0.50z(Prod)": zP1D2 + 0.50 * zP,
                        "Ctrl_D2: z(Prod+1D2)+0.50z(D2)": zP1D2 + 0.50 * zD,
                        "Ctrl_NXf0: z(Prod+1D2)+0.50z(NX_f0)": zP1D2 + 0.50 * zNX,
                        "Ctrl_ShufDNX: z(Prod+1D2)+0.50z(ShufDNX)": zP1D2 + 0.50 * zShuf,
                        "D2only_Fusion: z(D2)+0.50z(DNX)": zD + 0.50 * zDNX,
                        "D2only_CtrlBase: z(D2)+0.50z(Prod)": zD + 0.50 * zP,
                        "D2only_CtrlShuf: z(D2)+0.50z(ShufDNX)": zD + 0.50 * zShuf,
                    }
                    for a in arm_names:
                        sc = smap[a]
                        rk = int((sc > sc[t]).sum()) + 1
                        rec[a] = 1.0 / rk if rk <= 25 else 0.0
                    per_group_rows.append(rec)
            df_out = pd.DataFrame(per_group_rows).sort_values(["domain", "sid", "mode"]).reset_index(drop=True)
            return df_out

        df_p1 = _eval_sealed20_pass(rev_dom=False)
        df_p2 = _eval_sealed20_pass(rev_dom=True)
        record_loaded_local_modules()
        del d2_base, bank, nx_model, ad42, ad1337
        torch.cuda.empty_cache()

    max_diff_s20 = float(max(np.abs(df_p1[a].to_numpy() - df_p2[a].to_numpy()).max() for a in arm_names))
    p1_path = SCORE_DIR / "sealed20_fp32_nm_per_group_rr.parquet"
    p2_path = REPEAT_DIR / "sealed20_fp32_nm_per_group_rr_pass2.parquet"
    df_p1.to_parquet(p1_path, index=False)
    df_p2.to_parquet(p2_path, index=False)
    s1, s2 = sha256_file(p1_path), sha256_file(p2_path)
    print(
        f"[CV4.2-Sealed20] Saved {p1_path} & {p2_path} ({len(df_p1)} groups, {df_p1['scorer_key'].nunique()} unique scorer_keys, "
        f"truth_in_nm_10ppm={int(df_p1['truth_in_window'].sum())}/{len(df_p1)}) | "
        f"FULL Pass2(rev) max_diff={max_diff_s20:.3e}, sha_eq={s1==s2} in {time.time()-t0:.1f}s",
        flush=True,
    )
    assert max_diff_s20 == 0.0 and s1 == s2, f"Sealed20 repeat drift: {max_diff_s20}"
    return dict(
        pass1_parquet=str(p1_path),
        pass1_sha256=s1,
        pass2_parquet=str(p2_path),
        pass2_sha256=s2,
        sealed20_parquet=str(p1_path),
        sealed20_sha256=s1,
        n_groups=int(len(df_p1)),
        n_unique_scorer_keys=int(df_p1["scorer_key"].nunique()),
        truth_in_measured_nm_10ppm=int(df_p1["truth_in_window"].sum()),
        n_by_dom=df_p1["domain"].value_counts().to_dict(),
        full_repeat_max_abs_diff=max_diff_s20,
        full_repeat_sha256_identical=(s1 == s2),
    )


def main() -> None:
    t_all = time.time()
    set_strict_fp32_determinism(20261207)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    _, cand_df, spec_map, m_step1 = build_identity_and_top100()
    sc_df, m_step2 = score_d2_and_dnx_fp32_with_full_repeat(cand_df, spec_map, device=device)
    arms_df, m_enr = build_enriched_and_arm_25_lists(cand_df, sc_df)
    m_4p = score_jnliang_4p_with_full_repeat(arms_df, spec_map, device=device)
    m_s20 = run_sealed20_query_nm_fp32_with_full_repeat(device=device)

    # Hash ALL input checkpoints & scripts for full provenance manifest (Codex Item 5!)
    ckpt_files = {
        "dreamsfp_d2": D2_PT,
        "dnx_s1_15k_seed42": DNX_S42_PT,
        "dnx_s1_15k_seed1337": DNX_S1337_PT,
        "fe_A": V4MOD / "fe_A.pt",
        "fe_B": V4MOD / "fe_B.pt",
        "fpnet_fold0": F0_PT,
        "nx_fold0_final": NX_F0_PT,
        "jnliang_v10_fwdfrag": V10_PT,
        "jnliang_v9_fwdfrag": V9_PT,
        "jnliang_v7_g_xinst": V7G_PT,
        "jnliang_v7_crossphys": V7CP_PT,
        "jnliang_v11_isomercross": V11_PT,
    }
    script_files = {
        "cv42_build_ruler.py": ROOT / "scripts/cv42_build_ruler.py",
        "gl_fuse.py": GL_FUSE_PY,
    }
    eval_py = ROOT / "scripts/cv42_eval_ruler.py"
    if eval_py.is_file():
        script_files["cv42_eval_ruler.py"] = eval_py

    # Capture COMPLETE local Python import closure + reproducible environment package lock!
    extra_code = [ROOT / "scripts/cv42_build_ruler.py", GL_FUSE_PY]
    eval_py = ROOT / "scripts/cv42_eval_ruler.py"
    if eval_py.is_file():
        extra_code.append(eval_py)
    record_loaded_local_modules(extra_code)
    root_res = ROOT.resolve()
    local_closure = {
        str(p.relative_to(root_res)): sha256_file(p)
        for p in sorted(_RECORDED_LOCAL_FILES, key=lambda x: str(x.relative_to(root_res)))
    }
    env_lock_meta = export_env_lock(OUT_DIR / "env_lock.txt")
    print(f"[CV4.2-Provenance] Hashed {len(local_closure)} local import-closure files + {env_lock_meta['n_packages']} env packages", flush=True)

    manifest = dict(
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        elapsed_s=round(time.time() - t_all, 2),
        precision="pure_fp32_deterministic_allow_tf32_false_warn_only_false",
        environment=dict(
            python=platform.python_version(),
            platform=platform.platform(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            rdkit=rdkit.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            gpu_name=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            **env_lock_meta,
        ),
        checkpoint_sha256={k: sha256_file(v) for k, v in ckpt_files.items()},
        script_sha256={k: sha256_file(v) for k, v in script_files.items()},
        local_import_closure_sha256=local_closure,
        step1_identity_top100=m_step1,
        step2_d2_dnx_fp32=m_step2,
        step2b_enriched_table=m_enr,
        step3_jnliang_4p_fp32=m_4p,
        step4_sealed20_nm_fp32=m_s20,
    )
    mpath = OUT_DIR / "cv42_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2))
    print(f"[CV4.2-BUILD] COMPLETE in {manifest['elapsed_s']}s -> {mpath}", flush=True)


if __name__ == "__main__":
    main()
