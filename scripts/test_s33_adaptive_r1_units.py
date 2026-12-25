#!/usr/bin/env python3
"""Exhaustive Pure Unit Test Suite for `src/s33_adaptive_r1.py` (Codex Q6 #1 & #2)."""
from __future__ import annotations

import collections
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s32_listwise_mrr import order_r2only
from src.s33_adaptive_r1 import (
    build_signed_config,
    check_global_circuit_breaker,
    compute_strict_3fam_agreement,
    order_s33_adaptive_r1,
    verify_signed_config,
)


def _mk_dicts(vals_list: list[list[float]], smis: list[str]) -> list[dict[str, float]]:
    return [{s: float(v) for s, v in zip(smis, vs)} for vs in vals_list]


def main() -> None:
    smis = [f"C{'C'*i}" for i in range(1, 6)]  # 5 distinct SMILES
    so = [0, 1, 2, 3, 4]
    fms_same = ["C10H20O2"] * 5
    fms_diff = ["C10H20O2", "C11H22O", "C10H20O2", "C9H18O3", "C10H20O2"]

    # 1) Signed config SHA verification + tamper rejection
    cfg = build_signed_config()
    verify_signed_config(cfg)
    assert cfg["tau_same"] == 1.50 and cfg["tau_cross"] == 2.00 and cfg["gamma"] == 0.0 and cfg["eta"] == 0.0
    assert cfg["lib_max_cap"] == 0.85 and cfg["require_all_4p"] is True
    bad_cfg = dict(cfg, tau_same=1.00)
    try:
        verify_signed_config(bad_cfg)
        raise AssertionError("Tampered config was not rejected!")
    except ValueError:
        pass

    # 2) Complete 4P (4/4) vs Incomplete 4P (1/4 and 3/4) vs One-family-only vs Zero dispersion
    n4_full = _mk_dicts([[0.0, 2.0, 0.5, -1.0, -1.5]] * 4, smis)
    xp_full = _mk_dicts([[0.0, 2.5, 0.5, -1.0, -1.5]] * 4, smis)
    d2_ok = {s: v for s, v in zip(smis, [0.0, 3.0, 0.2, -1.0, -2.0])}
    dnx_ok = {s: v for s, v in zip(smis, [0.0, 2.8, 0.1, -1.1, -1.8])}

    A, nf, dg = compute_strict_3fam_agreement(smis, so, n4_full, xp_full, d2_ok, dnx_ok, require_all_4p=True, require_all_xphys=True)
    assert nf == 3 and dg["ok_4p"] and dg["ok_xp"] and dg["ok_dd"] and A[1] > 0.5

    # Only 1 surviving 4P model -> MUST NOT count as complete 4P!
    n4_one = [n4_full[0], {}, {}, {}]
    A1, nf1, dg1 = compute_strict_3fam_agreement(smis, so, n4_one, xp_full, d2_ok, dnx_ok, require_all_4p=True)
    assert nf1 == 2 and (not dg1["ok_4p"]), f"1/4 4P wrongly accepted: {nf1} {dg1}"

    # 3/4 4P (one NaN candidate) -> MUST NOT count as complete 4P!
    n4_3of4 = [n4_full[0], n4_full[1], n4_full[2], {**n4_full[3], smis[2]: float("nan")}]
    _, nf3, dg3 = compute_strict_3fam_agreement(smis, so, n4_3of4, xp_full, d2_ok, dnx_ok, require_all_4p=True)
    assert nf3 == 2 and (not dg3["ok_4p"])

    # Zero dispersion in DNX -> DD incomplete!
    dnx_flat = {s: 1.0 for s in smis}
    _, nff, dgf = compute_strict_3fam_agreement(smis, so, n4_full, xp_full, d2_ok, dnx_flat, require_all_4p=True)
    assert nff == 2 and (not dgf["ok_dd"])

    # One-family-only
    _, nfo, _ = compute_strict_3fam_agreement(smis, so, n4_full, [{}, {}, {}, {}], {}, {}, require_all_4p=True)
    assert nfo == 1

    # 3) lib_max edge cases: None, NaN, +inf, -inf, exact 0.85, > 0.85 ALL veto; 0.8499 passes!
    sc_win = np.array([1.0, 2.60, 0.5, 0.2, 0.1])  # margin[1] = 1.60 >= 1.50
    for bad_lm in (None, float("nan"), float("inf"), float("-inf"), 0.85, 0.90, 1.0, "bad"):
        o, fl, meta = order_s33_adaptive_r1(sc_win, so, fms_same, A, 3, True, bad_lm)
        assert not fl and o == order_r2only(sc_win, so, 1.0, True), f"bad lib_max={bad_lm!r} leaked flip: {fl} {meta}"

    o_ok, fl_ok, _ = order_s33_adaptive_r1(sc_win, so, fms_same, A, 3, True, 0.8499)
    assert fl_ok and o_ok[0] == 1 and o_ok[1] == 0 and collections.Counter(o_ok) == collections.Counter(so)

    # 4) Same-formula vs cross-formula exact boundary tests (1.499 vs 1.500; 1.999 vs 2.000) & A_j threshold!
    sc_1499 = np.array([1.0, 2.4999, 0.5, 0.2, 0.1])
    sc_1500 = np.array([1.0, 2.5000, 0.5, 0.2, 0.1])
    sc_1999 = np.array([1.0, 2.9999, 0.5, 0.2, 0.1])
    sc_2000 = np.array([1.0, 3.0000, 0.5, 0.2, 0.1])
    assert not order_s33_adaptive_r1(sc_1499, so, fms_same, A, 3, True, 0.5)[1]
    assert order_s33_adaptive_r1(sc_1500, so, fms_same, A, 3, True, 0.5)[1]
    # Index 1 has DIFFERENT formula in fms_diff!
    assert not order_s33_adaptive_r1(sc_1999, so, fms_diff, A, 3, True, 0.5)[1]
    o_cf, fl_cf, m_cf = order_s33_adaptive_r1(sc_2000, so, fms_diff, A, 3, True, 0.5)
    assert fl_cf and (not m_cf["fm_same"]) and o_cf[0] == 1 and o_cf[1] == 0
    # Same-formula-only mode blocks cross-formula even at +5.0!
    assert not order_s33_adaptive_r1(np.array([1.0, 6.0, 0.5, 0.2, 0.1]), so, fms_diff, A, 3, True, 0.5, same_formula_only=True)[1]

    # A_j = -1e-6 blocks flip; A_j = 0.0 allows flip!
    A_neg = A.copy(); A_neg[1] = -1e-6
    A_zero = A.copy(); A_zero[1] = 0.0
    assert not order_s33_adaptive_r1(sc_win, so, fms_same, A_neg, 3, True, 0.5)[1]
    assert order_s33_adaptive_r1(sc_win, so, fms_same, A_zero, 3, True, 0.5)[1]

    # 5) K=1, K=2, K=25, duplicate candidates, invalid arrays, deterministic ties!
    # K=1
    o_k1, fl_k1, _ = order_s33_adaptive_r1(np.array([1.0]), [0], ["CH4"], np.array([0.0]), 3, True, 0.1)
    assert not fl_k1 and o_k1 == [0]
    # K=2
    o_k2, fl_k2, _ = order_s33_adaptive_r1(np.array([1.0, 3.0]), [1, 0], ["CH4", "CH4"], np.array([0.0, 0.5]), 3, True, 0.1)
    assert fl_k2 and o_k2 == [0, 1]
    # K=25
    so25 = list(range(25))
    sc25 = np.linspace(0.0, -5.0, 25); sc25[7] = 3.0
    A25 = np.full(25, -1.0); A25[0] = 0.0; A25[7] = 0.4
    o25, fl25, _ = order_s33_adaptive_r1(sc25, so25, ["C10H20"] * 25, A25, 3, True, 0.2)
    assert fl25 and o25[0] == 7 and o25[1] == 0 and len(o25) == 25 and collections.Counter(o25) == collections.Counter(so25)
    # Duplicate candidates inside slate (multiset must be preserved!)
    so_dup = [0, 2, 2, 3, 4]
    o_dup, fl_dup, _ = order_s33_adaptive_r1(np.array([1.0, 3.0, 2.0, 0.5, 0.1]), so_dup, fms_same, A, 3, True, 0.2)
    assert fl_dup and o_dup[0] == 2 and o_dup[1] == 0 and collections.Counter(o_dup) == collections.Counter(so_dup)
    # Deterministic tie-breaking: j=1 and j=2 have exact same score -> earliest j=1 MUST win!
    sc_tie = np.array([1.0, 3.0, 3.0, 0.5, 0.1])
    A_tie = np.array([0.0, 0.5, 0.9, -1.0, -1.0])  # eta=0.0 -> score margin equal, j=1 wins deterministically!
    o_t, fl_t, _ = order_s33_adaptive_r1(sc_tie, so, fms_same, A_tie, 3, True, 0.2, eta=0.0)
    assert fl_t and o_t[0] == 1 and o_t[1] == 0
    # Invalid arrays (NaN/inf scores or NaN A or mismatched len)
    for bad_sc in (np.array([1.0, np.nan, 0.5, 0.2, 0.1]), np.array([1.0, np.inf, 0.5, 0.2, 0.1]), np.array([1.0, 2.0])):
        o_b, fl_b, _ = order_s33_adaptive_r1(bad_sc, so, fms_same, A, 3, True, 0.2)
        assert not fl_b and o_b == so
    A_nan = A.copy(); A_nan[3] = float("nan")
    o_an, fl_an, _ = order_s33_adaptive_r1(sc_win, so, fms_same, A_nan, 3, True, 0.2)
    assert not fl_an and o_an == order_r2only(sc_win, so, 1.0, True)

    # 6) Parity toggles: r1_enabled=False == S32; alpha=0.0 == exact s31a_ord!
    o_off, fl_off, _ = order_s33_adaptive_r1(sc_win, so, fms_same, A, 3, True, 0.2, r1_enabled=False)
    assert not fl_off and o_off == order_r2only(sc_win, so, 1.0, True)
    o_a0, fl_a0, _ = order_s33_adaptive_r1(sc_win, so, fms_same, A, 3, True, 0.2, alpha=0.0)
    assert not fl_a0 and o_a0 == so

    # 7) Global Circuit Breaker boundary checks!
    assert check_global_circuit_breaker(25, 12) == (False, 25)
    assert check_global_circuit_breaker(26, 12) == (True, 25)
    assert check_global_circuit_breaker(100, 400) == (False, 100)
    assert check_global_circuit_breaker(101, 400) == (True, 100)

    print("[ALL S33-AdaptiveR1 UNIT TESTS PASS (100% of Codex Q6 #1 & #2)]", flush=True)


if __name__ == "__main__":
    main()
