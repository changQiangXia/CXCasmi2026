"""S34b Pillar 1 Production Module: Pure-Downstream `v2_pool + LOTUS` Rescue directly on Live `0.531` `S28b`
with REAL `ICEBERG + GLACIER` Veto (ZERO `S31a`, ZERO `S32`, ZERO `S33`, ZERO `BT-4`, ZERO `W1`!).

Architecture & Invariants (`cdx(max)` Design A Binding Spec):
  1. Anchored 100.000% to live-verified `0.531` `S28b` (`Outer[0..42]` byte-identical!).
  2. Strict finite `lib_max < 0.85` guard (missing/NaN/inf/`>= 0.85` -> 100% untouched `S28b`).
  3. Fishes `<= 12` NEW candidates from `v2_pool (710k) U LOTUS extra (4.5k)` within query-measured
     `q_nm ± 10 ppm` (floor `2 mDa`) using ONE GPU pass of SHA-pinned Per-CE `DreamsFP-D2 + 2xDreamsNX`.
  4. Scores ONLY fished candidates with exact scale-matched `2-Seed V10 + V9` (`4P`) and scores both
     incumbents & fish on identical `2xS22-NP384` (`XPhys`) + Per-CE `D2+DNX` (`DD`) scales.
  5. Entry Gate: requires 3-of-3 unanimous win over bottom-3 (`4P` AND `XPhys` AND `DD`) + `ev_margin >= 1.00`.
  6. REAL `ICEBERG 2.1 + GLACIER` Veto (reusing `/kaggle/working/ice_site` built by `S28b` `Cell[37]`!):
       - Only scores the tiny surviving set of Step-5 passing fish candidates (< 35 s on GPU!).
       - Entry veto: every admitted fish MUST pass `ICE` & `GL` against ALL displaced bottom slots!
       - Tier 2 Lock: ANY `ICE/GL`-uncovered fish (whether the molecule lacks `ICE/GL` or the fish lacks
         an active `ICE/GL` channel) is STRICTLY restricted to tail slots (`23..25`) — ZERO uncovered
         insertions above slot 23!
       - Placement (`Ranks 2..25`): hard bottom-up `ICE/GL` ceiling guarantees fish NEVER jumps over
         ANY `ICE/GL`-stronger kept incumbent!
  7. `0` Rank-1 flips (`fin[0] == s28b[0]`), kept incumbents preserve 100% exact `S28b` order,
     fail-closed on ANY error/timeout -> 100.000% BIT-EXACT `S28b (0.531)`!
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

DEFAULT_WEIGHTS = {"z4": 0.35, "zx": 0.35, "zd": 0.30}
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


def make_signed_s34b_config(
    *,
    version: str = "s34b_pure_s28b_designA_3of3_max1_tk1_m120_icegl_v1",
    k_fish: int = 12,
    ppm_tol: float = 10.0,
    min_mass_tol_da: float = 0.002,
    lib_max_cap: float = 0.85,
    max_replace: int = 1,
    entry_tail_k: int = 1,
    min_margin: float = 1.20,
    min_insert_pos: int = 1,
    require_icegl_veto: bool = True,
    uncovered_tail_only: bool = True,
    weights: dict[str, float] | None = None,
    breaker_min_mols: int = 25,
    breaker_max_frac: float = 0.45,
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
        entry_tail_k=int(entry_tail_k),
        min_margin=float(min_margin),
        min_insert_pos=int(min_insert_pos),
        require_icegl_veto=bool(require_icegl_veto),
        uncovered_tail_only=bool(uncovered_tail_only),
        weights=w,
        breaker_min_mols=int(breaker_min_mols),
        breaker_max_frac=float(breaker_max_frac),
        max_tautomers=int(max_tautomers),
        max_transforms=int(max_transforms),
    )
    cfg["config_sha256"] = compute_config_sha256(cfg)
    return cfg


def verify_signed_s34b_config(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(cfg_dict, dict):
        raise ValueError("S34b config must be a dict")
    got = str(cfg_dict.get("config_sha256", ""))
    exp = compute_config_sha256(cfg_dict)
    if not got or got != exp:
        raise ValueError(f"S34b config inner SHA mismatch: got={got}, expected={exp}")
    if not (1 <= int(cfg_dict["k_fish"]) <= 24):
        raise ValueError(f"Invalid k_fish: {cfg_dict['k_fish']}")
    if not (1.0 <= float(cfg_dict["ppm_tol"]) <= 25.0):
        raise ValueError(f"Invalid ppm_tol: {cfg_dict['ppm_tol']}")
    if not (0.50 <= float(cfg_dict["lib_max_cap"]) <= 0.90):
        raise ValueError(f"Invalid lib_max_cap: {cfg_dict['lib_max_cap']}")
    if not (1 <= int(cfg_dict["max_replace"]) <= 3):
        raise ValueError(f"Invalid max_replace (must be 1..3): {cfg_dict['max_replace']}")
    if not (1 <= int(cfg_dict["entry_tail_k"]) <= int(cfg_dict["max_replace"])):
        raise ValueError(
            f"Invalid entry_tail_k={cfg_dict['entry_tail_k']} for max_replace={cfg_dict['max_replace']} (must be 1..max_replace)!"
        )
    if not (0.50 <= float(cfg_dict["min_margin"]) <= 2.50):
        raise ValueError(f"Invalid min_margin: {cfg_dict['min_margin']}")
    if not (1 <= int(cfg_dict["breaker_min_mols"]) <= 200):
        raise ValueError(f"Invalid breaker_min_mols: {cfg_dict['breaker_min_mols']}")
    if not (0.10 <= float(cfg_dict["breaker_max_frac"]) <= 0.70):
        raise ValueError(f"Invalid breaker_max_frac: {cfg_dict['breaker_max_frac']}")
    if int(cfg_dict["min_insert_pos"]) < 1:
        raise ValueError("Rank-1 must be immutable (min_insert_pos >= 1)!")
    if not bool(cfg_dict["require_icegl_veto"]):
        raise ValueError("S34b Design A MUST enforce require_icegl_veto=True!")
    if not bool(cfg_dict["uncovered_tail_only"]):
        raise ValueError("S34b Design A MUST enforce uncovered_tail_only=True!")
    w = cfg_dict["weights"]
    if set(w.keys()) != {"z4", "zx", "zd"} or any(float(v) < 0.0 for v in w.values()):
        raise ValueError(f"Invalid weights: {w}")
    if abs(sum(float(v) for v in w.values()) - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1.0: {w}")
    return dict(cfg_dict)


def _finite_opt(v: Any) -> float | None:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except Exception:
        return None


def _strict_vec(d: dict[str, Any], smis: list[str]) -> tuple[np.ndarray, bool]:
    arr = np.empty(len(smis), dtype=np.float64)
    for i, s in enumerate(smis):
        fv = _finite_opt(d.get(s))
        if fv is None:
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


def select_step4_passing_fish(
    cur25: list[str],
    fish_smis: list[str],
    *,
    v10_u: dict[str, Any],
    v9_u: dict[str, Any],
    s22_1_u: dict[str, Any],
    s22_2_u: dict[str, Any],
    d2_u: dict[str, Any],
    dnx_u: dict[str, Any],
    lib_max: float | None,
    score_key_fn,
    cfg: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Step 4 pre-filter: find fish candidates passing 3-of-3 unanimous `{4P, XPhys, DD}` entry gate
    so we ONLY run real `ICEBERG + GLACIER` on the tiny surviving set (~1–3 candidates/query)!
    """
    K = len(cur25)
    lm = _finite_opt(lib_max)
    if lm is None or lm >= float(cfg["lib_max_cap"]):
        return [], dict(ok=False, reason="lib_max_guard")
    if (not fish_smis) or K < 6:
        return [], dict(ok=False, reason="no_fish_or_short")
    if len(set(cur25)) != K:
        return [], dict(ok=False, reason="dup_incumbent")

    cur_sks = {score_key_fn(s) for s in cur25 if score_key_fn(s)}
    seen = set(cur_sks)
    vf: list[str] = []
    for s in fish_smis:
        if s in cur25:
            continue
        sk = score_key_fn(s)
        if not sk or sk in seen:
            continue
        if all(_finite_opt(dd.get(s)) is not None for dd in (v10_u, v9_u, s22_1_u, s22_2_u, d2_u, dnx_u)):
            seen.add(sk)
            vf.append(s)
    if not vf:
        return [], dict(ok=False, reason="no_valid_fish")

    union = list(cur25) + vf

    def _fz(ds: list[dict[str, Any]]) -> tuple[np.ndarray, bool]:
        zs = []
        for dd in ds:
            v, ok_v = _strict_vec(dd, union)
            if not ok_v:
                return np.zeros(len(union)), False
            z, ok_z = _strict_z(v)
            if not ok_z:
                return np.zeros(len(union)), False
            zs.append(z)
        return np.mean(zs, axis=0), True

    z4, ok4 = _fz([v10_u, v9_u])
    zx, okx = _fz([s22_1_u, s22_2_u])
    zd, okd = _fz([d2_u, dnx_u])
    if not (ok4 and okx and okd):
        return [], dict(ok=False, reason="incomplete_incumbent_family")

    w = cfg["weights"]
    ev = float(w["z4"]) * z4 + float(w["zx"]) * zx + float(w["zd"]) * zd
    if not bool(np.all(np.isfinite(ev))):
        return [], dict(ok=False, reason="nonfinite_ev")

    tail_k = max(1, min(int(cfg["entry_tail_k"]), K - 1))
    cut = max(1, K - tail_k)
    min_z4 = float(z4[cut:K].min())
    min_zx = float(zx[cut:K].min())
    min_zd = float(zd[cut:K].min())
    min_ev = float(ev[cut:K].min())
    mg = float(cfg["min_margin"])

    passing: list[str] = []
    for j in np.argsort(-ev[K:], kind="stable"):
        u = K + int(j)
        if z4[u] > min_z4 and zx[u] > min_zx and zd[u] > min_zd and float(ev[u]) >= min_ev + mg:
            passing.append(union[u])
        if len(passing) >= max(3, int(cfg["max_replace"]) * 2):
            break

    return passing, dict(ok=bool(passing), reason=("passed_3of3" if passing else "failed_3of3_entry"), union=union, z4=z4, zx=zx, zd=zd, ev=ev)


_FW_PROTON = 1.007276
_FW_NH4 = 18.033823
_FW_H2O = 18.010565
_FW_CUT = 1.5


def _fw_keep_below(sp: dict[str, Any], cut: float):
    keep = [(float(m), float(i)) for m, i in zip(sp.get("mz") or [], sp.get("it") or []) if float(m) < cut]
    if not keep or not any(i > 0 for _, i in keep):
        return None
    return [m for m, _ in keep], [i for _, i in keep]


def _fw_proxy(sp: dict[str, Any]):
    if not isinstance(sp, dict) or sp.get("mode") != "positive":
        return None
    try:
        prec = float(sp["prec"])
    except Exception:
        return None
    if not math.isfinite(prec):
        return None
    ad = sp.get("adduct")
    if ad == "[M+NH4]+":
        M = prec - _FW_NH4
        cut = M + _FW_PROTON - _FW_CUT
    elif ad == "[M-H2O+H]+":
        M = prec + _FW_H2O - _FW_PROTON
        cut = prec - _FW_CUT
    else:
        return None
    k = _fw_keep_below(sp, cut)
    if k is None:
        return None
    out = dict(sp)
    out.update(mz=k[0], it=k[1], prec=M + _FW_PROTON, adduct="[M+H]+", mode="positive")
    return out


def _fw_gl_items_h1n1(items_cov: list[dict[str, Any]], items_all: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Exact H1N1 GLACIER proxy policy from S28b Cell[37] with keyed per-molecule alignment
    (never aborts globally if covered_only=True drops an uncovered molecule!)."""
    cov_by_mid = {str(ic["mid"]): ic for ic in items_cov}
    out, st = [], dict(h_only=0, na_dropped=0, proxy_mols=0, proxy_spectra=0)
    for ia in items_all:
        mid = str(ia["mid"])
        ic = cov_by_mid.get(mid)
        sp = list(ic["spectra"]) if ic is not None else []
        real_h = [s for s in ia["spectra"] if s.get("mode") == "positive" and s.get("adduct") == "[M+H]+"]
        prox = [p for p in (_fw_proxy(s) for s in ia["spectra"]) if p is not None]
        if real_h:
            st["na_dropped"] += max(0, len(sp) - len(real_h))
            st["h_only"] += int(len(sp) != len(real_h))
            sp = real_h
        else:
            sp = prox
            if prox:
                st["proxy_mols"] += 1
                st["proxy_spectra"] += len(prox)
        base_item = ic if ic is not None else ia
        out.append(dict(base_item, spectra=sp))
    return out, st


def score_passing_fish_ice_gl(
    *,
    passing_by_mid: dict[str, list[str]],
    test_df: pd.DataFrame,
    work_dir: Path,
    input_root: Path,
    expected_shas: dict[str, str] | None = None,
    device: str = "cuda",
    budget_s: float = 180.0,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, Any]]:
    """Run REAL `ICEBERG 2.1` + `GLACIER` (exact S28b H1N1 policy) on ONLY the tiny set of Step-4 passing fish,
    reusing `/kaggle/working/ice_site` already built by `S28b` `Cell[37]` (< 35s on GPU!).
    Verifies `fuse.py` and `gl_fuse.py` SHA-256 before importing when `expected_shas` is supplied.
    Fail-safe: if `ice_site` or `ice_fuse`/`gl_fuse` is unavailable, returns empty dicts so all
    molecules automatically fall back to Tier 2 (tail-only slots 23..25)!
    """
    t0 = time.time()
    active = {m: list(dict.fromkeys(cs)) for m, cs in passing_by_mid.items() if cs}
    if not active:
        return {}, {}, dict(status="no_passing_fish", n_mols=0, secs=0.0)

    site_dir = work_dir / "ice_site"
    if not (site_dir / ".ice_site_ok").is_file():
        return {}, {}, dict(status="ice_site_unavailable_tier2_fallback", n_mols=len(active), secs=0.0)

    gl_hits = sorted([p for p in input_root.rglob("gl_runner.py") if "glacier" in str(p).lower()], key=lambda p: len(str(p)))
    ice_hits = sorted([p for p in input_root.rglob("fuse.py") if "iceberg" in str(p).lower()], key=lambda p: len(str(p)))
    if not (gl_hits and ice_hits):
        return {}, {}, dict(status="ice_gl_pkg_not_found_tier2_fallback", n_mols=len(active), secs=0.0)

    gl_pkg_p = gl_hits[0].parent
    ice_pkg_p = ice_hits[0].parent
    if expected_shas is not None:
        for mod_fn, mod_p in (("fuse.py", ice_pkg_p / "fuse.py"), ("gl_fuse.py", gl_pkg_p / "gl_fuse.py")):
            exp_h = expected_shas.get(mod_fn, "")
            if not exp_h:
                return {}, {}, dict(
                    status=f"ice_gl_sha_missing_tier2_fallback:{mod_fn}",
                    n_target_mols=len(active),
                    secs=round(time.time() - t0, 2),
                )
            got_h = hashlib.sha256(mod_p.read_bytes()).hexdigest()
            if got_h != exp_h:
                return {}, {}, dict(
                    status=f"ice_gl_sha_mismatch_tier2_fallback:{mod_fn}",
                    n_target_mols=len(active),
                    secs=round(time.time() - t0, 2),
                )

    gl_pkg = str(gl_pkg_p)
    ice_pkg = str(ice_pkg_p)
    saved_path = list(sys.path)
    for p in (gl_pkg, ice_pkg):
        if p not in sys.path:
            sys.path.insert(0, p)

    ice_out: dict[str, dict[str, float]] = {}
    gl_out: dict[str, dict[str, float]] = {}
    gl_h1n1_st: dict[str, int] = {}
    try:
        import fuse as ice_fuse
        import gl_fuse

        items = ice_fuse.build_ice_input(test_df, active, covered_only=True)
        items_all = ice_fuse.build_ice_input(test_df, active, covered_only=False)
        gl_items, gl_h1n1_st = _fw_gl_items_h1n1(items, items_all)
        total_bgt = max(40.0, float(budget_s))
        bgt_ice = max(20.0, total_bgt * 0.50)
        if items:
            ice_out = ice_fuse.run_ice(
                ice_pkg, items, workdir=str(work_dir / "ice_work_s34b"),
                device=device, budget_s=bgt_ice, site=str(site_dir),
            )
            rem_gl = total_bgt - (time.time() - t0)
            if rem_gl >= 15.0:
                gl_out = gl_fuse.run_gl(
                    gl_pkg, gl_items, workdir=str(work_dir / "gl_work_s34b"),
                    device=device, budget_s=rem_gl, site=str(site_dir),
                    wheels=os.path.join(ice_pkg, "wheels"),
                )
        n_ice = sum(1 for v in ice_out.values() if isinstance(v, dict) and any(_finite_opt(x) is not None for x in v.values()))
        n_gl = sum(1 for v in gl_out.values() if isinstance(v, dict) and any(_finite_opt(x) is not None for x in v.values()))
        return ice_out, gl_out, dict(
            status="applied",
            n_target_mols=len(active),
            n_items=len(items),
            n_ice_scored=n_ice,
            n_gl_scored=n_gl,
            gl_h1n1=gl_h1n1_st,
            secs=round(time.time() - t0, 2),
        )
    except Exception as exc:
        return {}, {}, dict(
            status=f"ice_gl_err_tier2_fallback:{type(exc).__name__}:{exc}",
            n_target_mols=len(active),
            secs=round(time.time() - t0, 2),
        )
    finally:
        sys.path[:] = saved_path
        gc.collect()
        if str(device).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()


def apply_s34b_icegl_gated_rescue_slate(
    cur25: list[str],
    fish_smis: list[str],
    *,
    v10_u: dict[str, Any],
    v9_u: dict[str, Any],
    s22_1_u: dict[str, Any],
    s22_2_u: dict[str, Any],
    d2_u: dict[str, Any],
    dnx_u: dict[str, Any],
    ice_u: dict[str, Any],
    gl_u: dict[str, Any],
    lib_max: float | None,
    score_key_fn,
    cfg: dict[str, Any],
) -> tuple[list[str], dict[str, Any]]:
    """Apply `cdx(max)` Design A: 3-of-3 unanimous `{4P, XPhys, DD}` + REAL `ICEBERG + GLACIER` Veto.

    Hard guarantees:
      - Missing / non-finite / `>= lib_max_cap` `lib_max` -> returns exact untouched `cur25`.
      - Rank-1 (`cur25[0]`) is **100% IMMUTABLE** (`fin[0] == cur25[0]`).
      - Entry veto: if `ICE` or `GL` covers `(fish, displaced_slot)` and prefers incumbent -> REJECTED!
      - Tier 2 Lock: on any `ICE/GL`-covered molecule, an `ICE/GL`-uncovered fish is STRICTLY restricted
        to tail slots (`>= K - 3`, i.e. slots `23..25` only — ZERO uncovered insertions above slot 23!).
      - Placement veto (`Ranks 2..25`): NEVER jumps over an incumbent preferred by `ICE` or `GL`!
      - Kept incumbents preserve 100% exact `S28b` relative order; max `max_replace` insertions!
    """
    passing, info = select_step4_passing_fish(
        cur25,
        fish_smis,
        v10_u=v10_u, v9_u=v9_u,
        s22_1_u=s22_1_u, s22_2_u=s22_2_u,
        d2_u=d2_u, dnx_u=dnx_u,
        lib_max=lib_max,
        score_key_fn=score_key_fn,
        cfg=cfg,
    )
    if not passing:
        return list(cur25), dict(applied=False, reason=info["reason"], n_replaced=0, inserted_ranks=[], tier="none")

    K = len(cur25)
    union = info["union"]
    z4, zx, zd, ev = info["z4"], info["zx"], info["zd"], info["ev"]
    idx_m = {s: i for i, s in enumerate(union)}

    max_rep = min(int(cfg["max_replace"]), K - 1)
    mg = float(cfg["min_margin"])
    min_ins_pos = max(1, int(cfg["min_insert_pos"]))
    req_icegl = bool(cfg["require_icegl_veto"])
    uncov_tail_only = bool(cfg["uncovered_tail_only"])

    # Check if molecule has ANY ICE/GL coverage among incumbents
    has_mol_ice = any(_finite_opt(ice_u.get(s)) is not None for s in cur25)
    has_mol_gl = any(_finite_opt(gl_u.get(s)) is not None for s in cur25)
    has_mol_icegl = has_mol_ice or has_mol_gl

    def _icegl_allows(s_new: str, s_inc: str) -> bool:
        if not req_icegl:
            return True
        i_new, i_inc = _finite_opt(ice_u.get(s_new)), _finite_opt(ice_u.get(s_inc))
        if i_new is not None and i_inc is not None and i_new <= i_inc:
            return False
        g_new, g_inc = _finite_opt(gl_u.get(s_new)), _finite_opt(gl_u.get(s_inc))
        if g_new is not None and g_inc is not None and g_new <= g_inc:
            return False
        return True

    # P0-fixed multi-fish entry veto: EVERY admitted fish MUST pass ICE/GL against ALL displaced slots!
    # Adding a k-th fish displaces cur25[K-k], so ALL previously admitted fish must ALSO clear cur25[K-k]!
    admitted: list[tuple[str, int, bool]] = []
    for s_new in passing:
        new_n = len(admitted) + 1
        disp_start = K - new_n
        if disp_start < min_ins_pos:
            break
        displaced_slots = cur25[disp_start:K]
        if not all(_icegl_allows(s_new, s_d) for s_d in displaced_slots):
            continue
        # Ensure all already-admitted fish ALSO pass ICE/GL against the newly displaced slot cur25[disp_start]
        if admitted and not all(_icegl_allows(prev_s, cur25[disp_start]) for prev_s, _, _ in admitted):
            break
        f_has_ice = _finite_opt(ice_u.get(s_new)) is not None
        f_has_gl = _finite_opt(gl_u.get(s_new)) is not None
        # Strict Tier-1 requirement: molecule must have ICE/GL AND fish must cover every active ICE/GL channel!
        fish_icegl_covered = bool(
            has_mol_icegl
            and ((not has_mol_ice) or f_has_ice)
            and ((not has_mol_gl) or f_has_gl)
        )
        tier2_restricted = bool(uncov_tail_only and (not fish_icegl_covered))
        admitted.append((s_new, idx_m[s_new], tier2_restricted))
        if len(admitted) == max_rep:
            break

    if not admitted:
        return list(cur25), dict(
            applied=False,
            reason="vetoed_by_icegl_entry",
            n_replaced=0,
            inserted_ranks=[],
            inserted_tiers=[],
            tier="vetoed",
        )

    kept = list(cur25[: K - len(admitted)])
    displaced = list(cur25[K - len(admitted) : K])
    kept_set = set(kept)
    fin = list(kept)
    tail_floor = max(min_ins_pos, K - 3)  # index 22 => Rank 23!

    for s_new, u, tier2_restricted in admitted:
        # Hard ICE/GL ceiling: scan bottom-up so s_new NEVER jumps ANY ICE/GL-stronger kept incumbent!
        icegl_floor = min_ins_pos
        for j in range(len(fin) - 1, min_ins_pos - 1, -1):
            s_j = fin[j]
            if (s_j in kept_set) and (not _icegl_allows(s_new, s_j)):
                icegl_floor = j + 1
                break
        start_pos = max(tail_floor, icegl_floor) if tier2_restricted else icegl_floor
        ins = len(fin)
        for pos in range(start_pos, len(fin)):
            s_inc = fin[pos]
            ii = idx_m[s_inc]
            if not (z4[u] > z4[ii] and zx[u] > zx[ii] and zd[u] > zd[ii] and float(ev[u]) > float(ev[ii]) + mg):
                continue
            if not _icegl_allows(s_new, s_inc):
                continue
            ins = pos
            break
        fin.insert(ins, s_new)

    fin = fin[:K]
    # Hard runtime post-conditions (explicit RuntimeError — immune to `python -O`!)
    if len(fin) != K:
        raise RuntimeError(f"FATAL: S34b output length mismatch {len(fin)} != {K}")
    if fin[0] != cur25[0]:
        raise RuntimeError("FATAL: S34b mutated Rank-1!")
    if len(set(fin)) != K:
        raise RuntimeError("FATAL: S34b produced duplicate SMILES!")
    kept_pos = [fin.index(s) for s in kept]
    if kept_pos != sorted(kept_pos):
        raise RuntimeError("FATAL: S34b broke kept incumbent order!")
    n_new = sum(1 for s in fin if s not in cur25)
    if not (1 <= n_new <= max_rep):
        raise RuntimeError(f"FATAL: S34b replaced {n_new} slots outside 1..{max_rep}")

    inserted_tiers: list[tuple[int, str]] = []
    for s_new, u_new, t2 in admitted:
        p_new = fin.index(s_new)
        rk = p_new + 1
        t_lbl = "tier2_tail_23_25" if t2 else "tier1_icegl_gated_2_25"
        inserted_tiers.append((rk, t_lbl))
        if t2 and rk < max(2, K - 2):
            raise RuntimeError(f"FATAL: Uncovered fish inserted at rank {rk} (< slot 23)!")
        # Statistical displaced-slot invariant: every admitted fish MUST beat EVERY displaced slot in 3-of-3 + margin!
        if int(cfg["entry_tail_k"]) == 1 and len(displaced) == 1:
            di = idx_m[displaced[0]]
            if not (z4[u_new] > z4[di] and zx[u_new] > zx[di] and zd[u_new] > zd[di] and float(ev[u_new]) >= float(ev[di]) + mg - 1e-12):
                raise RuntimeError("FATAL: Admitted fish failed 3-of-3 statistical dominance over displaced slot 25!")
        if req_icegl:
            for s_disp in displaced:
                if not _icegl_allows(s_new, s_disp):
                    raise RuntimeError("FATAL: Admitted fish failed ICE/GL check against displaced tail slot!")
            for s_below in fin[p_new + 1 :]:
                if s_below in kept_set and not _icegl_allows(s_new, s_below):
                    raise RuntimeError("FATAL: Fish jumped an ICE/GL-stronger kept incumbent!")

    inserted_tiers.sort(key=lambda x: x[0])
    inserted_ranks = [rk for rk, _ in inserted_tiers]

    return fin, dict(
        applied=True,
        reason="rescued",
        n_replaced=int(n_new),
        inserted_ranks=inserted_ranks,
        inserted_tiers=inserted_tiers,
        tier=inserted_tiers[0][1],
        ev_top_new=round(float(ev[admitted[0][1]]), 4),
    )
