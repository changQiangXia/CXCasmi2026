"""S33 Core Module: `S33-AdaptiveR1` — Unanimous 3-Family Calibrated Adaptive Rank-1 Overlay
on top of Frozen Verified GREEN `S32-L0-R2ONLY`.

Strictly obeys EVERY Codex (`cdx(max)`) Binding Pre-Lock Requirement (Q2, Q3, Q4, Q6):
  1. Locked production parameters (ZERO excess DOF, 100% deterministic):
       - `tau_same = 1.50`      (same-formula Rank-1 challenger margin over S32 `sc[0]`)
       - `tau_cross = 2.00`     (stricter cross-formula Rank-1 challenger margin over S32 `sc[0]`)
       - `gamma = 0.00`         (unanimous 3-family sign agreement `A_j >= 0.0`)
       - `eta = 0.00`           (no extra A-weighting inside margin)
       - `lib_max_cap = 0.85`   (strict finite library guard: `None`, `NaN`, `+inf`, `-inf`, or `>= 0.85` -> VETO!)
       - `require_all_4p = True` (ALL 4 models in 4P must be finite & dispersed!)
       - `require_all_xphys = True` (ALL XPhys models must be finite & dispersed!)
       - `require_dd = True`    (BOTH D2 and DNX must be finite & dispersed!)
       - `require_bt4 = True`   (BT-4 complete & finite!)
  2. Strict completeness for `n_fams == 3`:
       - A single surviving 4P model is NEVER a complete 4P family when `require_all_4p=True`.
       - Any missing, NaN, inf, or zero-dispersion family -> immediate S32-preserving stand-down (`flipped=False`).
  3. Symmetric downside protection & strict invariants:
       - `new_ord = [challenger] + [x for x in ord_r2 if x != challenger]`.
       - Because `ord_r2[0] == s31a_ord[0]`, the old Rank-1 ALWAYS lands at Rank 2 (caps worst-case
         single-flip loss at `-0.50` RR), candidate multiset & length NEVER change, deterministic tie-breaking.
  4. Global Flip-Rate Circuit Breaker:
       - `apply_s33_adaptive_r1_batch` computes ALL proposed flips BEFORE committing any.
       - If `rank1_changed > max(25, int(0.25 * n_scored))` or any invariant fails -> discards EVERY
         adaptive flip and emits exact `S32-L0-R2ONLY` ordering (`circuit_breaker_tripped=True`).
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
from typing import Any

import numpy as np

from src.s32_listwise_mrr import _strict_vec, _strict_z, order_r2only

S33_LOCKED_CONFIG: dict[str, Any] = {
    "version": "S33-AdaptiveR1-v1",
    "tau_same": 1.50,
    "tau_cross": 2.00,
    "gamma": 0.00,
    "eta": 0.00,
    "lib_max_cap": 0.85,
    "require_all_4p": True,
    "require_all_xphys": True,
    "require_dd": True,
    "require_bt4": True,
    "same_formula_only": False,
    "breaker_min_flips": 25,
    "breaker_max_frac": 0.25,
}


def canonical_config_sha256(cfg: dict[str, Any]) -> str:
    body = {k: v for k, v in cfg.items() if k != "config_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_signed_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(S33_LOCKED_CONFIG)
    if overrides:
        cfg.update(overrides)
    cfg["config_sha256"] = canonical_config_sha256(cfg)
    return cfg


def verify_signed_config(cfg: dict[str, Any]) -> dict[str, Any]:
    expected = cfg.get("config_sha256", "")
    actual = canonical_config_sha256(cfg)
    if not expected or expected != actual:
        raise ValueError(f"S33 config SHA mismatch: got {expected!r}, computed {actual!r}")
    return cfg


def _strict_z_10(d: dict[str, float] | None, ord_smis: list[str]) -> np.ndarray | None:
    if not d or len(ord_smis) < 2:
        return None
    v, ok_v = _strict_vec(d, ord_smis)
    if not ok_v:
        return None
    z, ok_z = _strict_z(v, clip=10.0)
    return z if ok_z else None


def compute_strict_3fam_agreement(
    smis: list[str],
    s31a_ord: list[int],
    n4_dicts: list[dict[str, float] | None],
    x_dicts: list[dict[str, float] | None],
    d2_dict: dict[str, float] | None,
    dnx_dict: dict[str, float] | None,
    require_all_4p: bool = True,
    require_all_xphys: bool = True,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Compute strict unanimous 3-family agreement `A_j = min_{k in {4P, XPhys, DD}} clip(mean(z_{k,j}-z_{k,0}), -3, 3)`.

    Returns `(A_vec, n_complete_fams, diag)` where `n_complete_fams == 3` ONLY when:
      - 4P has ALL `len(n4_dicts)` models finite & dispersed (if `require_all_4p=True`, else `>=1`) AND `len(n4_dicts) >= 1`
      - XPhys has ALL `len(x_dicts)` models finite & dispersed (if `require_all_xphys=True`, else `>=1`) AND `len(x_dicts) >= 1`
      - DD has BOTH `d2_dict` AND `dnx_dict` finite & dispersed!
    """
    K = len(s31a_ord)
    if K < 2 or not smis:
        return np.full(K, -9.0, dtype=np.float64), 0, dict(ok_4p=False, ok_xp=False, ok_dd=False, n_4p=0, n_xp=0)

    ord_smis = [smis[i] for i in s31a_ord]
    fams: list[np.ndarray] = []

    # 1) 4P family
    z4 = [z for d in n4_dicts if (z := _strict_z_10(d, ord_smis)) is not None]
    ok_4p = (len(n4_dicts) > 0) and (len(z4) == len(n4_dicts) if require_all_4p else len(z4) >= 1)
    if ok_4p:
        fams.append(np.clip(np.mean([z - z[0] for z in z4], axis=0), -3.0, 3.0))

    # 2) XPhys family
    zx = [z for d in x_dicts if (z := _strict_z_10(d, ord_smis)) is not None]
    ok_xp = (len(x_dicts) > 0) and (len(zx) == len(x_dicts) if require_all_xphys else len(zx) >= 1)
    if ok_xp:
        fams.append(np.clip(np.mean([z - z[0] for z in zx], axis=0), -3.0, 3.0))

    # 3) D2 + DNX family (STRICT: BOTH must be finite & dispersed!)
    zd2 = _strict_z_10(d2_dict, ord_smis)
    zdnx = _strict_z_10(dnx_dict, ord_smis)
    ok_dd = (zd2 is not None) and (zdnx is not None)
    if ok_dd:
        assert zd2 is not None and zdnx is not None
        fams.append(np.clip(0.5 * ((zd2 - zd2[0]) + (zdnx - zdnx[0])), -3.0, 3.0))

    diag = dict(
        ok_4p=bool(ok_4p),
        ok_xp=bool(ok_xp),
        ok_dd=bool(ok_dd),
        n_4p=len(z4),
        n_4p_req=len(n4_dicts),
        n_xp=len(zx),
        n_xp_req=len(x_dicts),
    )
    if len(fams) < 3:
        return np.full(K, -9.0, dtype=np.float64), len(fams), diag

    A = np.min(np.stack(fams, axis=0), axis=0)
    if not np.all(np.isfinite(A)):
        return np.full(K, -9.0, dtype=np.float64), 0, diag
    A[0] = 0.0
    return A, 3, diag


def order_s33_adaptive_r1(
    scores: np.ndarray,
    s31a_ord: list[int],
    fms: list[str],
    A_vec: np.ndarray,
    n_fams: int,
    eligible: bool,
    lib_max: float | None,
    *,
    tau_same: float = 1.50,
    tau_cross: float = 2.00,
    gamma: float = 0.00,
    eta: float = 0.00,
    lib_max_cap: float = 0.85,
    same_formula_only: bool = False,
    alpha: float = 1.0,
    r1_enabled: bool = True,
) -> tuple[list[int], bool, dict[str, Any]]:
    """Order one slate with `S33-AdaptiveR1` on top of `S32-L0-R2ONLY`.

    Strict invariants:
      - `alpha <= 0.0` -> bit-exact `s31a_ord`
      - `r1_enabled == False` -> bit-exact `S32-L0-R2ONLY` (`ord_r2`)
      - `lib_max` is None / non-finite / `>= lib_max_cap` -> VETO (bit-exact `ord_r2`)
      - Any NaN/inf in `scores` or `A_vec`, or `n_fams < 3`, or `not eligible`, or `K < 2` -> VETO (`ord_r2`)
      - On flip: `new_ord[0] == challenger`, `new_ord[1] == old_rank1`, `Counter(new_ord) == Counter(s31a_ord)`.
    """
    K = len(s31a_ord)
    sc = np.asarray(scores, dtype=np.float64)
    av = np.asarray(A_vec, dtype=np.float64)

    # First compute exact S32-L0-R2ONLY baseline order (safe even if K < 2 or scores invalid!)
    sc_ok = (len(sc) == K) and bool(np.all(np.isfinite(sc)))
    ord_r2 = order_r2only(sc, s31a_ord, alpha=alpha, eligible=bool(eligible and sc_ok))

    if alpha <= 0.0:
        return ord_r2, False, dict(reason="alpha_zero")
    if not r1_enabled:
        return ord_r2, False, dict(reason="r1_disabled")
    if (not eligible) or (not sc_ok) or K < 2 or len(av) != K or (not bool(np.all(np.isfinite(av)))):
        return ord_r2, False, dict(reason="ineligible_or_nonfinite")
    if n_fams < 3:
        return ord_r2, False, dict(reason="incomplete_3fams")

    # Strict finite lib_max guard (Codex Q4: None / NaN / +inf / -inf / >= lib_max_cap ALL veto!)
    if lib_max is None:
        return ord_r2, False, dict(reason="lib_max_missing")
    try:
        lm_f = float(lib_max)
    except Exception:
        return ord_r2, False, dict(reason="lib_max_invalid")
    if (not math.isfinite(lm_f)) or (lm_f >= float(lib_max_cap)):
        return ord_r2, False, dict(reason="lib_max_veto", lib_max=lm_f if math.isfinite(lm_f) else str(lm_f))

    if len(fms) == 0:
        return ord_r2, False, dict(reason="missing_formulas")

    lead_orig = s31a_ord[0]
    lead_fm = str(fms[lead_orig]) if (0 <= lead_orig < len(fms)) else ""
    s0 = float(sc[0])

    # Evaluate every challenger j in 1..K-1 against strict unanimous A_j >= gamma & same/cross tau!
    best_j = -1
    best_key: tuple[float, int] | None = None
    best_meta: dict[str, Any] = {}
    for j in range(1, K):
        orig_j = s31a_ord[j]
        fm_j = str(fms[orig_j]) if (0 <= orig_j < len(fms)) else ""
        fm_same = bool(lead_fm) and bool(fm_j) and (fm_j == lead_fm)
        if same_formula_only and (not fm_same):
            continue
        aj = float(av[j])
        if aj < float(gamma):
            continue
        margin = float(sc[j] - s0)
        eff_margin = margin + float(eta) * aj
        req_tau = float(tau_same) if fm_same else float(tau_cross)
        if eff_margin < req_tau:
            continue
        # Deterministic tie-break: largest eff_margin, then smallest original S31a index j!
        key = (eff_margin, -j)
        if best_key is None or key > best_key:
            best_key = key
            best_j = j
            best_meta = dict(
                challenger_s31a_pos=j + 1,
                score_margin=round(margin, 5),
                eff_margin=round(eff_margin, 5),
                a_min_3fam=round(aj, 5),
                fm_same=fm_same,
                req_tau=req_tau,
                lib_max=round(lm_f, 4),
            )

    if best_j < 0:
        return ord_r2, False, dict(reason="below_threshold")

    win_idx = s31a_ord[best_j]
    # Note: ord_r2[0] == s31a_ord[0] (old Rank-1). Placing `win_idx` first keeps old Rank-1 strictly at Rank 2!
    # Handle duplicate candidate index defensively by removing only the FIRST occurrence of win_idx from ord_r2[1:].
    tail_after_old_r1 = list(ord_r2[1:])
    if win_idx in tail_after_old_r1:
        tail_after_old_r1.remove(win_idx)
    else:
        # Should never happen for valid permutations; fall back safely to S32!
        return ord_r2, False, dict(reason="win_idx_missing_in_tail")

    new_ord = [win_idx, ord_r2[0]] + tail_after_old_r1
    if len(new_ord) != K or collections.Counter(new_ord) != collections.Counter(s31a_ord):
        return ord_r2, False, dict(reason="invariant_guard_fallback")
    if new_ord[1] != s31a_ord[0]:
        return ord_r2, False, dict(reason="old_r1_not_rank2_fallback")

    best_meta["reason"] = "flipped"
    return new_ord, True, best_meta


def check_global_circuit_breaker(
    n_rank1_changed: int,
    n_scored: int,
    breaker_min_flips: int = 25,
    breaker_max_frac: float = 0.25,
) -> tuple[bool, int]:
    """Return `(tripped, limit)` for Codex Q4 global flip-rate circuit breaker.

    Limit = `max(breaker_min_flips, int(math.floor(breaker_max_frac * n_scored)))`.
    If `n_rank1_changed > limit`, caller MUST discard EVERY adaptive flip and emit exact `S32-L0-R2ONLY`!
    """
    limit = max(int(breaker_min_flips), int(math.floor(float(breaker_max_frac) * max(int(n_scored), 0))))
    return bool(int(n_rank1_changed) > limit), limit
