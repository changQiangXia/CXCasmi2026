"""S34 Pillar 1 Production Module: Pure-Downstream `v2_pool + LOTUS` Winner's-Curse-Immune 3-of-4 Family Rescue.

Strictly downstream of `S33b` (ZERO touch to `Outer[7]` 0.531 `S28b`, ZERO writeback to upstream caches):
  1. Anchors strictly to `post_S33b` Top-25.
  2. Skips ANY query with missing/non-finite `lib_max` or `lib_max >= 0.85`.
  3. Computes query-measured neutral mass `q_nm` strictly from `effective_query_spectra.parquet`.
  4. Runs ONE standalone GPU pass of SHA-pinned `DreamsFP-D2` + 2-seed `DreamsNX` returning BOTH
     single-spectrum (Per-CE) and merged-polarity logits + embeddings (with strict `casmi`/`sys.path`
     isolation and unconditional `finally:` GPU cleanup).
  5. Binary-searches `v2_pool (710,701)` + `LOTUS extra (4,472)` within `q_nm ± 10 ppm` (floor `2 mDa`),
     deduplicates against `post_S33b` Top-25 via bounded tautomer-canonical `SafeTautScoreKey`
     (`max_tautomers=64, max_transforms=64` — zero hang risk on complex NPs!), ranks mass-window
     candidates with Per-CE `CE-LCB (D2 + 0.5*DNX)`, and picks Top `K_fish = 12` NEW candidates.
  6. Scores ONLY those `<= 12` NEW fish candidates per active query with scale-matched GPU families:
       - 2-Seed `V10-TIMS-FwdFrag-GPS` + `V9-TIMS-FwdFrag` (`4P`)
       - `2xS22-NP384` (`XPhys`)
       - Per-CE `D2 + DNX Hybrid` (`DD` — exact same scale on both incumbents and fish!)
       - `BT-4 MolNet v2` (`BT4` — reusing the ALREADY-BUILT in-memory `ref_index` from `S33b`!)
  7. Applies locked `C1_3of4_m08_req_4p_xp` admission & insertion gate:
       - Rank-1 (`cur25[0]`) is **100% IMMUTABLE** (`0` Rank-1 flips!).
       - At most `m <= 3` bottom slots (`23..25`) replaced!
       - Existing relative order of all kept incumbents is 100% preserved!
       - Winner's-curse-immune confirmation: requires `>= 3` of 4 independent families `{4P, XPhys, DD, BT4}`
         to beat the incumbent, **STRICTLY REQUIRING BOTH `4P` (`z4`) AND `XPhys` (`zx`)** (`req_4p_xp=True`),
         plus combined evidence margin `ev[u] > ev[inc] + 0.80` (`ev = 0.30*z4 + 0.30*zx + 0.25*zd + 0.15*zb`)!
"""
from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
import os
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Locked canonical weights & parameter guardrails
DEFAULT_WEIGHTS = {"z4": 0.30, "zx": 0.30, "zd": 0.25, "zb": 0.15}
REQ_EFF_COLS = (
    "molecule_id",
    "ms2_mzs",
    "ms2_normalized_intensities",
    "adduct",
    "ionization_mode",
    "precursor_mz",
    "collision_energy_ev",
)


def compute_config_sha256(cfg: dict[str, Any]) -> str:
    payload = {k: v for k, v in cfg.items() if k != "config_sha256"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def make_signed_rescue_config(
    *,
    version: str = "s34_pillar1_c2_3of4_m10_req4pxp_v1",
    k_fish: int = 12,
    ppm_tol: float = 10.0,
    min_mass_tol_da: float = 0.002,
    lib_max_cap: float = 0.85,
    max_replace: int = 3,
    min_fams: int = 3,
    min_margin: float = 1.00,
    req_4p_xp: bool = True,
    min_insert_pos: int = 1,
    weights: dict[str, float] | None = None,
    breaker_min_mols: int = 25,
    breaker_max_frac: float = 0.85,
    max_tautomers: int = 64,
    max_transforms: int = 64,
) -> dict[str, Any]:
    w = dict(DEFAULT_WEIGHTS if weights is None else weights)
    cfg: dict[str, Any] = dict(
        version=str(version),
        k_fish=int(k_fish),
        ppm_tol=float(ppm_tol),
        min_mass_tol_da=float(min_mass_tol_da),
        lib_max_cap=float(lib_max_cap),
        max_replace=int(max_replace),
        min_fams=int(min_fams),
        min_margin=float(min_margin),
        req_4p_xp=bool(req_4p_xp),
        min_insert_pos=int(min_insert_pos),
        weights=w,
        breaker_min_mols=int(breaker_min_mols),
        breaker_max_frac=float(breaker_max_frac),
        max_tautomers=int(max_tautomers),
        max_transforms=int(max_transforms),
    )
    cfg["config_sha256"] = compute_config_sha256(cfg)
    return cfg


def verify_signed_rescue_config(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cfg_dict, dict):
        raise ValueError("S34 rescue config must be a dict")
    got = str(cfg_dict.get("config_sha256", ""))
    exp = compute_config_sha256(cfg_dict)
    if not got or got != exp:
        raise ValueError(f"S34 rescue config inner SHA mismatch: got={got}, expected={exp}")
    if not (1 <= int(cfg_dict["k_fish"]) <= 24):
        raise ValueError(f"Invalid k_fish: {cfg_dict['k_fish']}")
    if not (1.0 <= float(cfg_dict["ppm_tol"]) <= 25.0):
        raise ValueError(f"Invalid ppm_tol: {cfg_dict['ppm_tol']}")
    if not (0.50 <= float(cfg_dict["lib_max_cap"]) <= 0.90):
        raise ValueError(f"Invalid lib_max_cap: {cfg_dict['lib_max_cap']}")
    if not (1 <= int(cfg_dict["max_replace"]) <= 3):
        raise ValueError(f"Invalid max_replace (must be <=3): {cfg_dict['max_replace']}")
    if not (3 <= int(cfg_dict["min_fams"]) <= 4):
        raise ValueError(f"Invalid min_fams (must be 3 or 4): {cfg_dict['min_fams']}")
    if not (0.40 <= float(cfg_dict["min_margin"]) <= 2.50):
        raise ValueError(f"Invalid min_margin: {cfg_dict['min_margin']}")
    if not bool(cfg_dict["req_4p_xp"]):
        raise ValueError("S34 rescue config must enforce req_4p_xp=True (winner-curse immunity)!")
    if int(cfg_dict["min_insert_pos"]) < 1:
        raise ValueError(f"S34 rescue config must keep Rank-1 immutable (min_insert_pos >= 1), got {cfg_dict['min_insert_pos']}")
    w = cfg_dict["weights"]
    if set(w.keys()) != {"z4", "zx", "zd", "zb"} or any(float(v) < 0.0 for v in w.values()):
        raise ValueError(f"Invalid S34 evidence weights: {w}")
    if abs(sum(float(v) for v in w.values()) - 1.0) > 1e-6:
        raise ValueError(f"S34 evidence weights must sum to 1.0: {w}")
    return dict(cfg_dict)


class SafeTautScoreKey:
    """Bounded tautomer-canonical InChIKey14 cache (zero hang risk on poly-tautomeric NPs)."""

    def __init__(self, max_tautomers: int = 64, max_transforms: int = 64):
        self._te = rdMolStandardize.TautomerEnumerator()
        self._te.SetMaxTautomers(int(max_tautomers))
        self._te.SetMaxTransforms(int(max_transforms))
        self._cache: dict[str, str] = {}

    def __call__(self, smiles: str) -> str:
        s = str(smiles or "").strip()
        if not s:
            return ""
        hit = self._cache.get(s)
        if hit is not None:
            return hit
        try:
            m = Chem.MolFromSmiles(s)
            if m is None:
                res = ""
            else:
                try:
                    cm = self._te.Canonicalize(m)
                    ik = Chem.MolToInchiKey(cm)
                    res = ik[:14] if ik else ""
                except Exception:
                    ik = Chem.MolToInchiKey(m)
                    res = ik[:14] if ik else ""
        except Exception:
            res = ""
        self._cache[s] = res
        return res


def _ce_to_bin(ce_val: float | None) -> str:
    if ce_val is None or not math.isfinite(float(ce_val)) or float(ce_val) <= 0.0:
        return "unk"
    cv = float(ce_val)
    if cv <= 25.0:
        return "low"
    if cv <= 48.0:
        return "mid"
    return "high"


def _znorm(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if len(a) == 0:
        return a
    s = float(a.std())
    return (a - float(a.mean())) / (s if s > 1e-9 else 1.0)


def _strict_vec(d: dict[str, Any], smis: list[str]) -> tuple[np.ndarray, bool]:
    arr = np.empty(len(smis), dtype=np.float64)
    for i, s in enumerate(smis):
        v = d.get(s)
        if v is None:
            return np.zeros(len(smis), dtype=np.float64), False
        fv = float(v)
        if not math.isfinite(fv):
            return np.zeros(len(smis), dtype=np.float64), False
        arr[i] = fv
    return arr, True


def _strict_z(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    if len(arr) < 2 or not bool(np.all(np.isfinite(arr))):
        return np.zeros(len(arr), dtype=np.float64), False
    sd = float(arr.std())
    if sd <= 1e-9:
        return np.zeros(len(arr), dtype=np.float64), False
    return (arr - float(arr.mean())) / sd, True


def _exact_d2_ll(Z_mat: np.ndarray, FP_cand: np.ndarray) -> np.ndarray:
    sp = np.logaddexp(0.0, Z_mat).sum(axis=1, keepdims=True)
    return (Z_mat @ FP_cand.T) - sp


def _snap_casmi() -> tuple[dict[str, int], list[str]]:
    return (
        {k: id(v) for k, v in sys.modules.items() if k == "casmi" or k.startswith("casmi.")},
        list(sys.path),
    )


def load_effective_query_spectra(
    eff_pq: Path,
    target_mids: set[str],
    *,
    is_rerun: bool = False,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Read and validate `effective_query_spectra.parquet` preserving exact row order (`spectra[:16]`)."""
    if not Path(eff_pq).is_file():
        raise FileNotFoundError(f"Missing effective_query_spectra.parquet: {eff_pq}")
    edf = pd.read_parquet(str(eff_pq))
    missing_cols = [c for c in REQ_EFF_COLS if c not in edf.columns]
    if missing_cols:
        raise ValueError(f"effective_query_spectra.parquet missing columns: {missing_cols}")
    if edf["molecule_id"].isna().any():
        raise ValueError("effective_query_spectra.parquet contains null molecule_id!")

    raw_by_str: dict[str, tuple[Any, type]] = {}
    for rv in edf["molecule_id"].tolist():
        sv = str(rv).strip()
        if not sv:
            raise ValueError("Empty molecule_id in effective_query_spectra.parquet!")
        prev = raw_by_str.get(sv)
        if prev is None:
            raw_by_str[sv] = (rv, type(rv))
        elif prev != (rv, type(rv)):
            raise ValueError(f"molecule_id collision for {sv!r}: {prev} vs {(rv, type(rv))}")

    edf = edf.copy()
    edf["_mid_str"] = edf["molecule_id"].astype(str).str.strip()
    specs_by_mid: dict[str, list[dict[str, Any]]] = {}
    n_bad = 0
    for mid_s, sub in edf.groupby("_mid_str", sort=False):
        if mid_s not in target_mids:
            continue
        specs: list[dict[str, Any]] = []
        bad_mol = False
        for r in sub.itertuples(index=False):
            if len(specs) >= 16:
                break
            try:
                mz = np.asarray(r.ms2_mzs, dtype=np.float64)
                it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
                prec = float(r.precursor_mz)
                ad = r.adduct
                im = r.ionization_mode
                if (
                    mz.ndim != 1
                    or it.ndim != 1
                    or len(mz) == 0
                    or len(mz) != len(it)
                    or not bool(np.all(np.isfinite(mz)))
                    or not bool(np.all(np.isfinite(it)))
                    or not math.isfinite(prec)
                    or prec <= 10.0
                    or not isinstance(ad, str)
                    or not ad.strip()
                    or im not in ("positive", "negative")
                ):
                    bad_mol = True
                    break
                ce_raw = r.collision_energy_ev
                ce_arr = np.atleast_1d(np.asarray(ce_raw, dtype=float)) if ce_raw is not None else np.zeros(0, dtype=float)
                ce_arr = ce_arr[np.isfinite(ce_arr)]
                ce_val = float(ce_arr.mean()) if len(ce_arr) else None
                specs.append(
                    dict(
                        mz=mz,
                        it=it,
                        mode=(1 if im == "positive" else -1),
                        adduct=str(ad),
                        prec=prec,
                        ce=ce_val,
                        ce_n=(int(len(ce_arr)) if len(ce_arr) else 1),
                    )
                )
            except Exception:
                bad_mol = True
                break
        if bad_mol or not specs:
            n_bad += 1
            if not is_rerun:
                raise ValueError(f"Malformed/empty spectra for molecule {mid_s}")
            continue
        specs_by_mid[mid_s] = specs

    return specs_by_mid, dict(n_eff_mols=len(raw_by_str), n_spectra_mols=len(specs_by_mid), n_bad_spectra=n_bad)


def _query_neutral_mass(specs: list[dict[str, Any]], chem_mod) -> float | None:
    if not specs:
        return None
    pmzs = np.array([s["prec"] for s in specs], dtype=np.float64)
    ads = np.array([s["adduct"] for s in specs], dtype=object)
    nms = chem_mod.neutral_mass(pmzs, ads)
    good = [float(x) for x in nms if x is not None and math.isfinite(float(x)) and float(x) > 20.0]
    if good:
        return float(np.median(good))
    fb = [s["prec"] - 1.007276 if int(s["mode"]) == 1 else s["prec"] + 1.007276 for s in specs]
    good_fb = [x for x in fb if math.isfinite(x) and x > 20.0]
    return float(np.median(good_fb)) if good_fb else None


def fish_and_score_dd_v2pool_lotus(
    *,
    active_mids: list[str],
    post_s33_by_mid: dict[str, list[str]],
    specs_by_mid: dict[str, list[dict[str, Any]]],
    w10_mod,
    d2_pt: Path,
    dnx42_pt: Path,
    dnx13_pt: Path,
    v4code_dir: Path,
    fp_bits_path: Path,
    pool_meta_path: Path,
    pool_fp_path: Path,
    lotus_meta_path: Path,
    lotus_fp_path: Path,
    expected_shas: dict[str, str],
    score_key_fn: SafeTautScoreKey,
    k_fish: int = 12,
    ppm_tol: float = 10.0,
    min_mass_tol_da: float = 0.002,
    device: str = "cuda",
    force_fp16: bool = False,
) -> tuple[dict[str, list[str]], dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, Any]]:
    """Run ONE Per-CE `DreamsFP-D2 + 2xDreamsNX` GPU pass, binary-search `v2_pool + LOTUS extra`,
    select Top `k_fish` NEW candidates per active query via Per-CE `CE-LCB`, and score BOTH incumbents
    and fish candidates on the exact same `d2_prod` + `dnx_hyb` scale!
    """
    t0 = time.time()
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = "cuda" if is_cuda else "cpu"

    bits = np.load(str(fp_bits_path))
    if len(bits) != 10226:
        raise ValueError(f"Expected 10226 fp_bits, got {len(bits)}")

    # Load precomputed v2_pool (710,701) & LOTUS extra (4,472) with mmap_mode='r' (zero RAM bloat!)
    pool_meta = pd.read_parquet(str(pool_meta_path), columns=["key", "smiles", "mass"])
    pool_fp = np.load(str(pool_fp_path), mmap_mode="r")
    pool_mass = pool_meta["mass"].to_numpy(np.float64)
    pool_keys = pool_meta["key"].astype(str).to_numpy()
    pool_smis = pool_meta["smiles"].astype(str).to_numpy()
    pool_order = np.argsort(pool_mass, kind="mergesort")
    pool_mass_s = pool_mass[pool_order]

    lot_meta = pd.read_parquet(str(lotus_meta_path), columns=["ik14", "smiles", "mono_mass"])
    lot_fp = np.load(str(lotus_fp_path), mmap_mode="r")
    lot_mass = lot_meta["mono_mass"].to_numpy(np.float64)
    lot_keys = lot_meta["ik14"].astype(str).str[:14].to_numpy()
    lot_smis = lot_meta["smiles"].astype(str).to_numpy()
    lot_order = np.argsort(lot_mass, kind="mergesort")
    lot_mass_s = lot_mass[lot_order]

    mids_use = [m for m in active_mids if specs_by_mid.get(m)]
    if not mids_use:
        return {}, {}, {}, dict(n_active=0, secs=round(time.time() - t0, 2), total_fish=0)

    # 1) Single GPU pass of DreamsFP-D2 returning BOTH single-spec and merged-pol logits + 2048d embs
    model = a42 = a13 = None
    Zs = Es = Zm = Em = None
    Ns42_s = Ns13_s = Ns42_m = Ns13_m = None
    qnm_by_mid: dict[str, float | None] = {}
    cur_fp_by_smi: dict[str, np.ndarray] = {}
    by_mid_idx: dict[str, dict[str, Any]] = {}

    fish_by_mid: dict[str, list[str]] = {}
    d2_union_scores: dict[str, dict[str, float]] = {}
    dnx_union_scores: dict[str, dict[str, float]] = {}
    win_lens: list[int] = []
    n_lotus_fished = 0

    try:
        # Verify D2 checkpoint SHA (1 MB chunked streaming — zero 486 MB RAM spike!)
        _h_d2 = hashlib.sha256()
        with open(d2_pt, "rb") as _fd2:
            for _blk in iter(lambda: _fd2.read(1 << 20), b""):
                _h_d2.update(_blk)
        d2_sha = _h_d2.hexdigest()
        if expected_shas.get("dreamsfp_d2.pt") and d2_sha != expected_shas["dreamsfp_d2.pt"]:
            raise ValueError(f"dreamsfp_d2.pt SHA mismatch: {d2_sha}")

        cs0, ps0 = _snap_casmi()
        try:
            with w10_mod._isolated_v4_casmi(v4code_dir):
                from casmi import chem as v4_chem, dreams_model as dm, fpnet6 as fpnet
                from casmi.spectra import merge_spectra

                # Compute query neutral masses and incumbent 10,226-bit FPs while inside isolated v4_casmi!
                for m in mids_use:
                    qnm_by_mid[m] = _query_neutral_mass(specs_by_mid[m], v4_chem)

                uniq_cur_smis = sorted({s for m in mids_use for s in post_s33_by_mid.get(m, []) if s})
                for s in uniq_cur_smis:
                    try:
                        rfp = v4_chem.raw_fingerprint(s)
                        if rfp is not None:
                            cur_fp_by_smi[s] = rfp[bits].astype(np.float32)
                    except Exception:
                        pass

                model = dm.load_dreams_fp(str(d2_pt), device=dev)
                model.eval()
                n_peaks = int(getattr(model, "n_peaks", 100))

                items_s, meta_s = [], []
                items_m, meta_m = [], []
                n_bad_adduct_mols = 0
                for mi, m in enumerate(mids_use):
                    specs = specs_by_mid[m]
                    mol_items_s, mol_meta_s = [], []
                    mol_items_m, mol_meta_m = [], []
                    try:
                        for s in specs:
                            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"], n_peaks)
                            ce_v = s.get("ce")
                            ce_ok = ce_v is not None and math.isfinite(float(ce_v))
                            mol_items_s.append(
                                dict(
                                    mz=pm,
                                    it=pi,
                                    prec=float(s["prec"]),
                                    adduct_ix=int(v4_chem.adduct_index(s["adduct"])),
                                    ce=float(ce_v) if ce_ok else 0.0,
                                    ce_known=1.0 if ce_ok else 0.0,
                                    n_merged=min(max(1, int(s.get("ce_n", 1))), 8),
                                    mode=float(s["mode"]),
                                )
                            )
                            mol_meta_s.append((mi, int(s["mode"]), _ce_to_bin(ce_v), str(s["adduct"])))

                        for md in (1, -1):
                            grp = [s for s in specs if int(s["mode"]) == md]
                            if not grp:
                                continue
                            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
                            prec = float(np.median([s["prec"] for s in grp]))
                            pm, pi = fpnet.prep_peaks(mm, ii, prec, n_peaks)
                            ces = [float(s["ce"]) for s in grp if s.get("ce") is not None and math.isfinite(float(s["ce"]))]
                            ads = [s["adduct"] for s in grp]
                            ad_top = max(set(ads), key=ads.count)
                            mol_items_m.append(
                                dict(
                                    mz=pm,
                                    it=pi,
                                    prec=prec,
                                    adduct_ix=int(v4_chem.adduct_index(ad_top)),
                                    ce=float(np.mean(ces)) if ces else 0.0,
                                    ce_known=1.0 if ces else 0.0,
                                    n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in grp), 8),
                                    mode=float(md),
                                )
                            )
                            mol_meta_m.append((mi, md))
                    except Exception:
                        n_bad_adduct_mols += 1
                        continue
                    if mol_items_s and mol_items_m:
                        items_s.extend(mol_items_s)
                        meta_s.extend(mol_meta_s)
                        items_m.extend(mol_items_m)
                        meta_m.extend(mol_meta_m)

                use_amp = is_cuda
                amp_dt = torch.float16 if (force_fp16 or (is_cuda and not torch.cuda.is_bf16_supported())) else torch.bfloat16

                def _run_d2_batch(items: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
                    Z_l, E_l = [], []
                    bs = 32
                    with torch.inference_mode():
                        for i in range(0, len(items), bs):
                            inp = fpnet.collate(items[i : i + bs], dev)
                            if use_amp:
                                with torch.autocast(device_type="cuda", dtype=amp_dt):
                                    z, _, e = model(*inp, return_emb=True)
                            else:
                                z, _, e = model(*inp, return_emb=True)
                            Z_l.append(z.float().cpu().numpy())
                            E_l.append(e.float().cpu().numpy())
                            inp = z = e = None
                    return np.concatenate(Z_l, axis=0), np.concatenate(E_l, axis=0)

                Zs, Es = _run_d2_batch(items_s)
                Zm, Em = _run_d2_batch(items_m)
                del model
                model = None
                if is_cuda:
                    torch.cuda.empty_cache()

                for mi, m in enumerate(mids_use):
                    s_idx = [i for i, x in enumerate(meta_s) if x[0] == mi]
                    m_idx = [i for i, x in enumerate(meta_m) if x[0] == mi]
                    by_mid_idx[m] = dict(
                        s_idx=s_idx,
                        s_meta=[meta_s[i][1:] for i in s_idx],
                        m_idx=m_idx,
                    )
        finally:
            cs1, ps1 = _snap_casmi()
            if cs1 != cs0 or ps1 != ps0:
                raise RuntimeError(f"S34 D2 casmi/sys.path leaked: casmi_eq={cs1 == cs0}, path_eq={ps1 == ps0}")

        # 2) Encode single + merged 2048d embeddings with SHA-pinned 2-seed DreamsNX
        a42, _ = w10_mod.load_dreams_nx_adapter(dnx42_pt, device=dev, expected_sha=expected_shas.get("dreamsnx_s1_15k_seed42.pt"))
        a13, _ = w10_mod.load_dreams_nx_adapter(dnx13_pt, device=dev, expected_sha=expected_shas.get("dreamsnx_s1_15k_seed1337.pt"))

        def _enc_spec_nx(E_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            o42_l, o13_l = [], []
            with torch.inference_mode():
                for i in range(0, len(E_np), 512):
                    et = torch.from_numpy(E_np[i : i + 512]).to(dev, dtype=torch.float32)
                    s42, _ = a42.encode_spec(et)
                    s13, _ = a13.encode_spec(et)
                    o42_l.append(s42.float().cpu().numpy())
                    o13_l.append(s13.float().cpu().numpy())
                    et = s42 = s13 = None
            return np.concatenate(o42_l, axis=0), np.concatenate(o13_l, axis=0)

        Ns42_s, Ns13_s = _enc_spec_nx(Es)
        Ns42_m, Ns13_m = _enc_spec_nx(Em)
        Es = Em = None

        # 3) Per-query binary search + Per-CE CE-LCB fishing + scale-matched DD scoring of incumbents AND fish!
        with torch.inference_mode():
            for m in mids_use:
                cur25 = list(post_s33_by_mid.get(m, []))
                info = by_mid_idx.get(m)
                qnm = qnm_by_mid.get(m)
                if not cur25 or info is None or qnm is None or not math.isfinite(qnm):
                    fish_by_mid[m] = []
                    continue

                s_idx, s_meta, m_idx = info["s_idx"], info["s_meta"], info["m_idx"]

                # Dedup sets: both raw IK14 and bounded tautomer-canonical score_key!
                cur_sks = set()
                for s in cur25:
                    sk = score_key_fn(s)
                    if sk:
                        cur_sks.add(sk)
                    try:
                        cm = Chem.MolFromSmiles(s)
                        if cm is not None:
                            cur_sks.add(Chem.MolToInchiKey(cm)[:14])
                    except Exception:
                        pass

                tol = max(qnm * ppm_tol * 1e-6, min_mass_tol_da)
                p_lo = int(np.searchsorted(pool_mass_s, qnm - tol, side="left"))
                p_hi = int(np.searchsorted(pool_mass_s, qnm + tol, side="right"))
                l_lo = int(np.searchsorted(lot_mass_s, qnm - tol, side="left"))
                l_hi = int(np.searchsorted(lot_mass_s, qnm + tol, side="right"))

                new_smis: list[str] = []
                new_is_lotus: list[bool] = []
                fp_rows: list[np.ndarray] = []
                seen_k = set(cur_sks)
                for r_idx in pool_order[p_lo:p_hi]:
                    k = str(pool_keys[r_idx])[:14]
                    if k not in seen_k:
                        seen_k.add(k)
                        new_smis.append(str(pool_smis[r_idx]))
                        new_is_lotus.append(False)
                        fp_rows.append(pool_fp[r_idx])
                for r_idx in lot_order[l_lo:l_hi]:
                    k = str(lot_keys[r_idx])[:14]
                    if k not in seen_k:
                        seen_k.add(k)
                        new_smis.append(str(lot_smis[r_idx]))
                        new_is_lotus.append(True)
                        fp_rows.append(lot_fp[r_idx])

                win_lens.append(len(new_smis))

                # Score incumbents on EXACT same Per-CE d2_prod + dnx_hyb scale!
                inc_valid_smis = [s for s in cur25 if s in cur_fp_by_smi]
                d2_map: dict[str, float] = {}
                dnx_map: dict[str, float] = {}
                if inc_valid_smis:
                    FP_inc = np.stack([cur_fp_by_smi[s] for s in inc_valid_smis], axis=0)
                    t_inc = torch.from_numpy(FP_inc).to(dev, dtype=torch.float32)
                    M42_i = a42.encode_mol(t_inc).float().cpu().numpy()
                    M13_i = a13.encode_mol(t_inc).float().cpu().numpy()
                    t_inc = None
                    d2_is = _exact_d2_ll(Zs[s_idx], FP_inc)
                    d2_im = _exact_d2_ll(Zm[m_idx], FP_inc)
                    d2_ip = 0.5 * (d2_is.mean(axis=0) + d2_im.mean(axis=0))
                    dnx_is = 0.5 * (Ns42_s[s_idx] @ M42_i.T + Ns13_s[s_idx] @ M13_i.T)
                    dnx_im = 0.5 * (Ns42_m[m_idx] @ M42_i.T + Ns13_m[m_idx] @ M13_i.T)
                    dnx_ih = 0.5 * (dnx_im.mean(axis=0) + dnx_is.mean(axis=0))
                    for si, smi in enumerate(inc_valid_smis):
                        v_d2, v_dnx = float(d2_ip[si]), float(dnx_ih[si])
                        if math.isfinite(v_d2):
                            d2_map[smi] = v_d2
                        if math.isfinite(v_dnx):
                            dnx_map[smi] = v_dnx

                if not new_smis:
                    fish_by_mid[m] = []
                    d2_union_scores[m] = d2_map
                    dnx_union_scores[m] = dnx_map
                    continue

                # Score ALL window candidates in microbatches (memory-safe even for huge 10k windows!)
                FP_all = np.unpackbits(np.stack(fp_rows, axis=0), axis=1)[:, :10226].astype(np.float32)
                M42_l, M13_l = [], []
                for st in range(0, len(FP_all), 2048):
                    t_fp = torch.from_numpy(FP_all[st : st + 2048]).to(dev, dtype=torch.float32)
                    M42_l.append(a42.encode_mol(t_fp).float().cpu().numpy())
                    M13_l.append(a13.encode_mol(t_fp).float().cpu().numpy())
                    t_fp = None
                M42 = np.concatenate(M42_l, axis=0)
                M13 = np.concatenate(M13_l, axis=0)

                d2_s = _exact_d2_ll(Zs[s_idx], FP_all)
                d2_m = _exact_d2_ll(Zm[m_idx], FP_all)
                d2_prod = 0.5 * (d2_s.mean(axis=0) + d2_m.mean(axis=0))

                dnx_s = 0.5 * (Ns42_s[s_idx] @ M42.T + Ns13_s[s_idx] @ M13.T)
                dnx_m = 0.5 * (Ns42_m[m_idx] @ M42.T + Ns13_m[m_idx] @ M13.T)
                dnx_prod = dnx_m.mean(axis=0)
                dnx_hyb = 0.5 * (dnx_prod + dnx_s.mean(axis=0))

                grp = defaultdict(list)
                for li, (md, ceb, _) in enumerate(s_meta):
                    grp[(md, ceb)].append(li)
                if len(new_smis) >= 2:
                    d2_ce = np.stack([_znorm(d2_s[idxs].mean(axis=0)) for idxs in grp.values()], axis=0)
                    dnx_ce = np.stack([_znorm(dnx_s[idxs].mean(axis=0)) for idxs in grp.values()], axis=0)
                    d2_sc = 0.5 * _znorm(d2_m.mean(axis=0)) + 0.5 * (d2_ce.mean(axis=0) - 0.25 * d2_ce.std(axis=0))
                    dnx_sc = 0.5 * _znorm(dnx_prod) + 0.5 * (dnx_ce.mean(axis=0) - 0.25 * dnx_ce.std(axis=0))
                    rank_sc = _znorm(d2_sc) + 0.5 * _znorm(dnx_sc)
                else:
                    rank_sc = d2_prod + dnx_hyb

                # Pick Top k_fish NEW candidates with final tautomer-canonical dedup against cur25 AND each other!
                order_j = np.argsort(-rank_sc, kind="stable")
                picked_smis: list[str] = []
                seen_final_sk = set(cur_sks)
                for j in order_j:
                    ji = int(j)
                    smi = new_smis[ji]
                    sk = score_key_fn(smi)
                    if not sk or sk in seen_final_sk:
                        continue
                    v_d2, v_dnx = float(d2_prod[ji]), float(dnx_hyb[ji])
                    if not (math.isfinite(v_d2) and math.isfinite(v_dnx)):
                        continue
                    seen_final_sk.add(sk)
                    picked_smis.append(smi)
                    d2_map[smi] = v_d2
                    dnx_map[smi] = v_dnx
                    if new_is_lotus[ji]:
                        n_lotus_fished += 1
                    if len(picked_smis) >= k_fish:
                        break

                fish_by_mid[m] = picked_smis
                d2_union_scores[m] = d2_map
                dnx_union_scores[m] = dnx_map
    finally:
        model = a42 = a13 = Zs = Es = Zm = Em = Ns42_s = Ns13_s = Ns42_m = Ns13_m = None
        gc.collect()
        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    stats = dict(
        n_active=len(mids_use),
        secs=round(time.time() - t0, 2),
        med_win=int(np.median(win_lens)) if win_lens else 0,
        max_win=int(max(win_lens)) if win_lens else 0,
        total_fish=sum(len(v) for v in fish_by_mid.values()),
        n_lotus_fished=n_lotus_fished,
    )
    return fish_by_mid, d2_union_scores, dnx_union_scores, stats


def score_fish_v10_v9_gpu(
    fish_by_mid: dict[str, list[str]],
    spec_rows_by_mid: dict[str, list[Any]],
    *,
    v10_ckpts: list[Path],
    v9_ckpt: Path,
    kit_dirs: list[Path],
    expected_shas: dict[str, str] | None = None,
    deadline_ts: float | None = None,
    device: str = "cuda",
    force_fp16: bool = False,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, Any]]:
    """Score ONLY the `<= 12` fish candidates per active query with exact 2-seed V10 + V9 (parity with Outer[37])."""
    t0 = time.time()
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dev = torch.device("cuda" if is_cuda else "cpu")
    use_amp = is_cuda
    amp_dt = torch.float16 if (force_fp16 or (is_cuda and not torch.cuda.is_bf16_supported())) else torch.bfloat16

    active = {m: cs for m, cs in fish_by_mid.items() if cs and spec_rows_by_mid.get(m)}
    if not active:
        return {}, {}, dict(n_mols=0, n_uniq_smis=0, secs=0.0, n_bad_spec_rows=0)

    # P0-3: Verify checkpoint SHA-256 BEFORE torch.load (zero unauthenticated pickle surface!)
    shas = expected_shas or {}
    for ck_p in list(v10_ckpts) + [v9_ckpt]:
        exp = shas.get(Path(ck_p).name)
        if exp:
            h = hashlib.sha256()
            with open(ck_p, "rb") as _f:
                for _b in iter(lambda: _f.read(1 << 20), b""):
                    h.update(_b)
            got = h.hexdigest()
            if got != exp:
                raise RuntimeError(f"Checkpoint SHA mismatch for {Path(ck_p).name}: got={got}, expected={exp}")

    saved_path = list(sys.path)
    for kd in kit_dirs:
        s = str(kd)
        if Path(s).is_dir() and s not in sys.path:
            sys.path.insert(0, s)

    v10_out: dict[str, dict[str, float]] = {}
    v9_out: dict[str, dict[str, float]] = {}
    v10net = v10ck = v9net = v9ck = None
    n_bad_spec_rows = 0
    timed_out = False
    try:
        import magma_v2_kit as mk
        import v6_phys_kit as v6k
        import v9_fwdfrag_kit as v9k
        import v10_fwdfrag_kit as v10k

        def _row_get(row, key, default=None):
            if isinstance(row, dict):
                return row.get(key, default)
            return getattr(row, key, default)

        uniq_smis = sorted({s for cs in active.values() for s in cs})
        dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
        gcache: dict[str, Any] = {}
        fcache: dict[str, Any] = {}
        fcache255: dict[str, Any] = {}
        fcache256: dict[str, Any] = {}
        elcache: dict[str, np.ndarray] = {}

        for s in uniq_smis:
            try:
                fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
            except Exception:
                fi = None
            fcache[s] = fi
            mol = Chem.MolFromSmiles(str(s))
            if fi is not None and mol is not None:
                elcache[s] = np.array(
                    [v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])],
                    dtype=np.uint8,
                )
            else:
                elcache[s] = np.zeros(1, dtype=np.uint8)
            try:
                gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)
            except Exception:
                gcache[s] = None

        # Pre-parse query spectrum cgroups once across V10 & V9 (supports both namedtuple & dict rows!)
        cgroups_by_mid: dict[str, dict] = {}
        for mid in active:
            rows = spec_rows_by_mid.get(mid, [])[:32]
            cg = defaultdict(list)
            for r in rows:
                try:
                    prec = float(_row_get(r, "precursor_mz", float("nan")))
                    if not math.isfinite(prec) or prec <= 0.0:
                        n_bad_spec_rows += 1
                        continue
                    mz = v6k.array_value(_row_get(r, "ms2_mzs")).astype(np.float64)
                    it = v6k.array_value(_row_get(r, "ms2_normalized_intensities")).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 2:
                        n_bad_spec_rows += 1
                        continue
                    ad = str(_row_get(r, "adduct", "") or "")
                    aid = v6k.adduct_to_index(ad)
                    pol_i = 1 if v6k.parse_pol(_row_get(r, "ionization_mode", ""), ad) >= 0.0 else -1
                    cev, cek = v6k.parse_ce(_row_get(r, "collision_energy_ev", None))
                    cg[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))
                except Exception:
                    n_bad_spec_rows += 1
                    continue
            if cg:
                cgroups_by_mid[mid] = cg

        # 1) 2-Seed V10 (exact Outer[37] average over v10_ckpts; require ALL seeds finite — zero half-scale!)
        v10_accum: dict[str, dict[str, float]] = {}
        v10_cnt: dict[str, dict[str, int]] = {}
        n_v10_seeds = len(v10_ckpts)
        for v10_p in v10_ckpts:
            if deadline_ts is not None and time.time() > deadline_ts:
                timed_out = True
                break
            v10ck = torch.load(str(v10_p), map_location=dev, weights_only=False)
            v10net = v10k.V10TimsFwdFragGPS(v10ck["cfg"]).to(dev)
            v10net.load_state_dict(v10ck["state_dict"], strict=True)
            v10net.eval()
            with torch.inference_mode():
                for mid, cs in active.items():
                    if deadline_ts is not None and time.time() > deadline_ts:
                        timed_out = True
                        break
                    cg = cgroups_by_mid.get(mid)
                    if not cg:
                        continue
                    gs, vg = [], []
                    for s in cs:
                        g = gcache.get(s)
                        if g is None:
                            gs.append(dummy_g)
                            vg.append(False)
                        else:
                            gs.append(g)
                            vg.append(True)
                    if sum(vg) < 1:
                        continue
                    K = len(cs)
                    gb = v6k.collate_graphs(gs, dev)
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dt):
                            H10, av10, gm10, adj10, ae10 = v10net.encode_graphs(gb, edge_drop=0.0)
                    else:
                        H10, av10, gm10, adj10, ae10 = v10net.encode_graphs(gb, edge_drop=0.0)
                    Ag10 = H10.shape[1]
                    mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
                    for s in cs:
                        fi10 = fcache.get(s)
                        if fi10 is not None and len(fi10["mass"]) > 255:
                            if s not in fcache255:
                                fcache255[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
                            fi10 = fcache255[s]
                        mr, ff, fm, fn = v10k.build_frag_tensors_v10(fi10, max_atoms=Ag10, max_frags=256)
                        mr_l.append(mr)
                        ff_l.append(ff)
                        fm_l.append(fm)
                        el_l.append(elcache[s])
                        fn_l.append(fn)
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

                    sc_tot = np.zeros(K, dtype=np.float64)
                    nsp = 0
                    for (ad, aid, cer, cki, pol_i, prr), spl in cg.items():
                        _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                        if use_amp:
                            with torch.autocast(device_type="cuda", dtype=amp_dt):
                                c10 = v10net.encode_condition(
                                    torch.full((K,), aid, dtype=torch.long, device=dev),
                                    torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                                    torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                                    torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                                    torch.ones((K,), dtype=torch.float32, device=dev),
                                    torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                                )
                                p10 = v10net.predict_from_graph_tokens(
                                    H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                                    torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                                )
                        else:
                            c10 = v10net.encode_condition(
                                torch.full((K,), aid, dtype=torch.long, device=dev),
                                torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                                torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                                torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                                torch.ones((K,), dtype=torch.float32, device=dev),
                                torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                            )
                            p10 = v10net.predict_from_graph_tokens(
                                H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                                torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                            )
                        p10_np = p10.float().cpu().numpy()
                        fg_l = [
                            v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None
                            for ci in range(K)
                        ]
                        for mz, it, prec in spl:
                            for ci in range(K):
                                if fn_l[ci] == 0:
                                    continue
                                _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                                    mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, : fn_l[ci], :],
                                    ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                                )
                                sc_tot[ci] += c75
                            nsp += 1
                    if nsp > 0:
                        acc = v10_accum.setdefault(mid, {})
                        cnt = v10_cnt.setdefault(mid, {})
                        for i, s in enumerate(cs):
                            if vg[i]:
                                val = float(sc_tot[i] / nsp)
                                if math.isfinite(val):
                                    acc[s] = acc.get(s, 0.0) + val / n_v10_seeds
                                    cnt[s] = cnt.get(s, 0) + 1
            del v10net, v10ck
            v10net = v10ck = None
            if is_cuda:
                torch.cuda.empty_cache()
        v10_out = {
            mid: {s: v for s, v in d.items() if v10_cnt.get(mid, {}).get(s, 0) == n_v10_seeds}
            for mid, d in v10_accum.items()
        }

        # 2) V9 (exact Outer[37] final_v9_fwdfrag.pt!)
        v9ck = torch.load(str(v9_ckpt), map_location=dev, weights_only=False) if not timed_out else None
        v9net = v9k.V9TimsFwdFrag(v9ck["cfg"]).to(dev) if v9ck is not None else None
        if v9net is not None:
            v9net.load_state_dict(v9ck["state_dict"], strict=True)
            v9net.eval()
        with torch.inference_mode():
            for mid, cs in (active.items() if v9net is not None else ()):
                if deadline_ts is not None and time.time() > deadline_ts:
                    timed_out = True
                    break
                cg = cgroups_by_mid.get(mid)
                if not cg:
                    continue
                gs, vg = [], []
                for s in cs:
                    g = gcache.get(s)
                    if g is None:
                        gs.append(dummy_g)
                        vg.append(False)
                    else:
                        gs.append(g)
                        vg.append(True)
                if sum(vg) < 1:
                    continue
                K = len(cs)
                gb = v6k.collate_graphs(gs, dev)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=amp_dt):
                        H9, av9, gm9, adj9 = v9net.encode_graphs(gb, edge_drop=0.0)
                else:
                    H9, av9, gm9, adj9 = v9net.encode_graphs(gb, edge_drop=0.0)
                Ag9 = H9.shape[1]
                mr_l, ff_l, fm_l, fn_l = [], [], [], []
                for s in cs:
                    fi9 = fcache.get(s)
                    if fi9 is not None and len(fi9["mass"]) > 256:
                        if s not in fcache256:
                            fcache256[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=256, return_masks=True)
                        fi9 = fcache256[s]
                    mr, ff, fm, fn = v9k.build_frag_tensors_from_finfo(fi9, max_atoms=Ag9, max_frags=256)
                    mr_l.append(mr)
                    ff_l.append(ff)
                    fm_l.append(fm)
                    fn_l.append(fn)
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

                sc_tot = np.zeros(K, dtype=np.float64)
                nsp = 0
                for (ad, aid, cer, cki, pol_i, prr), spl in cg.items():
                    _, ch_act = v9k.get_ion_channel_offsets(ad, pol_i)
                    if use_amp:
                        with torch.autocast(device_type="cuda", dtype=amp_dt):
                            c9 = v9net.encode_condition(
                                torch.full((K,), aid, dtype=torch.long, device=dev),
                                torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                                torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                                torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                                torch.ones((K,), dtype=torch.float32, device=dev),
                                torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                            )
                            p9 = v9net.predict_from_graph_tokens(
                                H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                                torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                            )
                    else:
                        c9 = v9net.encode_condition(
                            torch.full((K,), aid, dtype=torch.long, device=dev),
                            torch.full((K,), float(cer), dtype=torch.float32, device=dev),
                            torch.full((K,), float(cki), dtype=torch.float32, device=dev),
                            torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                            torch.ones((K,), dtype=torch.float32, device=dev),
                            torch.full((K,), float(prr), dtype=torch.float32, device=dev),
                        )
                        p9 = v9net.predict_from_graph_tokens(
                            H9, av9, gm9, adj9, mret_t, fft_t, fvt_t, c9,
                            torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
                        )
                    p9_np = p9.float().cpu().numpy()
                    for mz, it, prec in spl:
                        for ci in range(K):
                            if fn_l[ci] == 0:
                                continue
                            c75, _, _ = v9k.score_forward_merged_stein_scott(
                                mz, it, prec, pol_i, ad, fm_l[ci], p9_np[ci, : fn_l[ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002, mz_pow=0.75,
                            )
                            sc_tot[ci] += c75
                        nsp += 1
                if nsp > 0:
                    v9_out[mid] = {
                        s: float(sc_tot[i] / nsp)
                        for i, s in enumerate(cs)
                        if vg[i] and math.isfinite(float(sc_tot[i] / nsp))
                    }
        del v9net, v9ck
        v9net = v9ck = None
    finally:
        v10net = v10ck = v9net = v9ck = None
        sys.path[:] = saved_path
        gc.collect()
        if is_cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return v10_out, v9_out, dict(
        n_mols=len(active),
        n_v10_scored=len(v10_out),
        n_v9_scored=len(v9_out),
        n_v10_seeds=len(v10_ckpts),
        n_bad_spec_rows=n_bad_spec_rows,
        timed_out=timed_out,
        secs=round(time.time() - t0, 2),
    )


def apply_pillar1_rescue_slate(
    cur25: list[str],
    fish_smis: list[str],
    *,
    v10_u: dict[str, Any],
    v9_u: dict[str, Any],
    s22_1_u: dict[str, Any],
    s22_2_u: dict[str, Any],
    d2_u: dict[str, Any],
    dnx_u: dict[str, Any],
    mn_u: dict[str, Any],
    lib_max: float | None,
    score_key_fn: SafeTautScoreKey,
    cfg: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Apply locked winner's-curse-immune `C1_3of4_m08_req_4p_xp` rescue gate to ONE molecule's Top-25.

    Hard guarantees:
      - Missing / non-finite / `>= lib_max_cap` `lib_max` -> returns exact copy of `cur25`.
      - Rank-1 (`cur25[0]`) is 100% IMMUTABLE (`fin[0] == cur25[0]`).
      - At most `max_replace` (<= 3) bottom slots replaced; `len(fin) == len(cur25)`.
      - Zero duplicate SMILES and zero duplicate `score_key`s among inserted candidates.
      - Existing relative order of ALL kept incumbents is 100% preserved.
    """
    K = len(cur25)
    if lib_max is None or (not math.isfinite(float(lib_max))) or float(lib_max) >= float(cfg["lib_max_cap"]):
        return list(cur25), dict(applied=False, reason="lib_max_guard", n_replaced=0, inserted_ranks=[])
    if (not fish_smis) or K < 6:
        return list(cur25), dict(applied=False, reason="no_fish_or_short", n_replaced=0, inserted_ranks=[])
    # P1-d: Explicit guard against duplicate incumbent SMILES (no assertion crash!)
    if len(set(cur25)) != K:
        return list(cur25), dict(applied=False, reason="dup_incumbent", n_replaced=0, inserted_ranks=[])

    # Require incumbents to have finite scores across all 4 families
    cur_sks = {score_key_fn(s) for s in cur25 if score_key_fn(s)}
    seen_vf_sk = set(cur_sks)
    vf: list[str] = []
    for s in fish_smis:
        if s in cur25:
            continue
        sk = score_key_fn(s)
        if not sk or sk in seen_vf_sk:
            continue
        if not (
            s in v10_u
            and s in v9_u
            and s in s22_1_u
            and s in s22_2_u
            and s in d2_u
            and s in dnx_u
            and s in mn_u
        ):
            continue
        if any(
            (d.get(s) is None or not math.isfinite(float(d[s])))
            for d in (v10_u, v9_u, s22_1_u, s22_2_u, d2_u, dnx_u)
        ):
            continue
        m_v = mn_u.get(s)
        if m_v is None or len(m_v) == 0 or not math.isfinite(float(m_v[0])):
            continue
        seen_vf_sk.add(sk)
        vf.append(s)

    if not vf:
        return list(cur25), dict(applied=False, reason="no_valid_fish", n_replaced=0, inserted_ranks=[])

    union = list(cur25) + vf

    def _fam_z(ds: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
        zs = []
        for dd in ds:
            vec, ok_v = _strict_vec(dd, union)
            if not ok_v:
                return np.zeros(len(union), dtype=np.float64), False
            zv, ok_z = _strict_z(vec)
            if not ok_z:
                return np.zeros(len(union), dtype=np.float64), False
            zs.append(zv)
        return np.mean(zs, axis=0), True

    z4, ok4 = _fam_z([v10_u, v9_u])
    zx, okx = _fam_z([s22_1_u, s22_2_u])
    zd, okd = _fam_z([d2_u, dnx_u])
    if not (ok4 and okx and okd):
        return list(cur25), dict(applied=False, reason="incomplete_incumbent_family", n_replaced=0, inserted_ranks=[])

    zb_vals = []
    for s in union:
        mv = mn_u.get(s)
        if mv is None or len(mv) == 0 or not math.isfinite(float(mv[0])):
            return list(cur25), dict(applied=False, reason="incomplete_bt4", n_replaced=0, inserted_ranks=[])
        zb_vals.append(float(mv[0]))
    zb, okb = _strict_z(np.asarray(zb_vals, dtype=np.float64))
    if not okb:
        zb = np.zeros(len(union), dtype=np.float64)

    w = cfg["weights"]
    ev = float(w["z4"]) * z4 + float(w["zx"]) * zx + float(w["zd"]) * zd + float(w["zb"]) * zb
    if not bool(np.all(np.isfinite(ev))):
        return list(cur25), dict(applied=False, reason="nonfinite_ev", n_replaced=0, inserted_ranks=[])

    max_rep = min(int(cfg["max_replace"]), K - 1)
    min_fams = int(cfg["min_fams"])
    min_margin = float(cfg["min_margin"])
    req_4p_xp = bool(cfg["req_4p_xp"])
    min_ins_pos = max(1, int(cfg["min_insert_pos"]))

    cut = max(1, K - max_rep)
    min_z4 = float(z4[cut:K].min())
    min_zx = float(zx[cut:K].min())
    min_zd = float(zd[cut:K].min())
    min_zb = float(zb[cut:K].min())
    min_ev = float(ev[cut:K].min())

    picked: list[tuple[str, int]] = []
    for j in np.argsort(-ev[K:], kind="stable"):
        u = K + int(j)
        c4 = bool(z4[u] > min_z4)
        cx = bool(zx[u] > min_zx)
        cd = bool(zd[u] > min_zd)
        cb = bool(zb[u] > min_zb)
        nf = int(c4) + int(cx) + int(cd) + int(cb)
        if req_4p_xp and not (c4 and cx):
            continue
        if nf >= min_fams and float(ev[u]) >= min_ev + min_margin:
            picked.append((union[u], u))
        if len(picked) == max_rep:
            break

    if not picked:
        return list(cur25), dict(applied=False, reason="no_candidate_passed_gate", n_replaced=0, inserted_ranks=[])

    kept = list(cur25[: K - len(picked)])
    fin = list(kept)
    idx_by_smi = {s: i for i, s in enumerate(union)}
    inserted_ranks: list[int] = []
    for s_new, u in picked:
        ins = len(fin)
        for pos in range(min_ins_pos, len(fin)):
            ii = idx_by_smi[fin[pos]]
            c4 = bool(z4[u] > z4[ii])
            cx = bool(zx[u] > zx[ii])
            cd = bool(zd[u] > zd[ii])
            cb = bool(zb[u] > zb[ii])
            nf = int(c4) + int(cx) + int(cd) + int(cb)
            if req_4p_xp and not (c4 and cx):
                continue
            if nf >= min_fams and float(ev[u]) > float(ev[ii]) + min_margin:
                ins = pos
                break
        fin.insert(ins, s_new)
        inserted_ranks.append(ins + 1)
    fin = fin[:K]

    # Strict hard post-conditions
    assert len(fin) == K, f"Length changed: {len(fin)} != {K}"
    assert fin[0] == cur25[0], "FATAL: Pillar 1 mutated Rank-1!"
    assert len(set(fin)) == K, "FATAL: Pillar 1 produced duplicate SMILES!"
    kept_positions = [fin.index(s) for s in kept]
    assert kept_positions == sorted(kept_positions), "FATAL: Pillar 1 broke kept incumbent relative order!"
    n_new = sum(1 for s in fin if s not in cur25)
    assert 1 <= n_new <= max_rep, f"FATAL: Unexpected replacement count {n_new}"

    return fin, dict(
        applied=True,
        reason="rescued",
        n_replaced=int(n_new),
        inserted_ranks=sorted(inserted_ranks),
        ev_top_new=round(float(ev[picked[0][1]]), 4),
    )


def validate_s34_vs_s33_df(
    df_s34: pd.DataFrame,
    df_s33: pd.DataFrame,
    *,
    expected_ids: list[str] | None = None,
    max_replace: int = 3,
) -> dict[str, Any]:
    """Validate Pillar 1 output dataframe strictly against `post_S33b` dataframe."""
    if list(df_s34.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"Bad columns: {list(df_s34.columns)}")
    if len(df_s34) != len(df_s33):
        raise ValueError(f"Row count mismatch: {len(df_s34)} vs {len(df_s33)}")
    ids_new = df_s34["molecule_id"].astype(str).tolist()
    ids_ref = df_s33["molecule_id"].astype(str).tolist()
    if ids_new != ids_ref:
        raise ValueError("molecule_id exact order mismatch vs S33b!")
    if expected_ids is not None and ids_new != expected_ids:
        raise ValueError("molecule_id exact order mismatch vs sample_submission.csv!")

    r1_changed = 0
    n_mols_rescued = 0
    total_slots_replaced = 0
    for s_new, s_ref in zip(df_s34["smiles"].astype(str).tolist(), df_s33["smiles"].astype(str).tolist()):
        if not s_new or s_new.lower() in ("nan", "none"):
            raise ValueError("Empty/NaN smiles in S34 output!")
        l_new = [t.strip() for t in s_new.split(";") if t.strip()]
        l_ref = [t.strip() for t in s_ref.split(";") if t.strip()]
        if len(l_new) != len(l_ref) or len(l_new) == 0:
            raise ValueError(f"Bad candidate list len: {len(l_new)} vs {len(l_ref)}")
        # P1-e: Validate top-25 slice cleanly and preserve any tail_ext verbatim
        if l_new[25:] != l_ref[25:]:
            raise ValueError("S34 unexpectedly modified tail_ext beyond Top-25!")
        t_new = l_new[:25]
        t_ref = l_ref[:25]
        if len(t_new) != len(t_ref):
            raise ValueError(f"Top-25 len mismatch: {len(t_new)} vs {len(t_ref)}")
        if len(set(t_new)) != len(t_new) and len(set(t_ref)) == len(t_ref):
            raise ValueError("Duplicate SMILES introduced in S34 Top-25 output row!")
        if t_new[0] != t_ref[0]:
            r1_changed += 1
        ref_set = set(t_ref)
        n_rep = sum(1 for x in t_new if x not in ref_set)
        if n_rep > max_replace:
            raise ValueError(f"S34 replaced {n_rep} > {max_replace} candidates!")
        if n_rep > 0:
            kept = [x for x in t_ref if x in set(t_new)]
            pos = [t_new.index(x) for x in kept]
            if pos != sorted(pos):
                raise ValueError("S34 broke relative order of kept incumbents!")
            n_mols_rescued += 1
            total_slots_replaced += n_rep

    if r1_changed != 0:
        raise ValueError(f"FATAL: S34 Pillar 1 mutated Rank-1 on {r1_changed} rows!")

    return dict(
        n_rows=len(df_s34),
        pillar1_rank1_changed=r1_changed,
        n_mols_rescued=n_mols_rescued,
        total_slots_replaced=total_slots_replaced,
    )
