#!/usr/bin/env python3
"""Production S37a (S5_LOCKED) Unified Pure-Physics Multi-Paradigm Rank-1 Adjudicator.

Approved by cdx(max) CONDITIONAL-GO (`experiments/s37_c1_adjudicator/cdx_s37_signoff_reply.md`):
  - ZERO ML parameters, ZERO in_train / popularity / v66 shortcuts.
  - 6 separate neural votes (`V10, V9, V7CP, V11, V12_ens, V14`) + `ICEBERG` + `GLACIER`.
  - Strict fail-closed on NaN/unscored leads (e.g. VT/Analog-only leads) and unknown adducts.
  - Empirically verified monoisotopic neutral-mass deltas across all 7 test.parquet adducts
    (per-spectrum `precursor_mz + delta` THEN median across molecule spectra; <= 5.0 ppm strict).
  - Exact 4 branches in fixed priority order (max 1 Rank-1 swap per molecule):
      1. CF   (lib < 0.825, is_cov [ICE/GL+6P], diff-formula, ppm <= 5.0, fu >= 1.5, ag >= 0.15, cap=20)
      2. FLG  (0.83 <= lib < 0.88, non-weak, has_i AND has_g [all 8M], same-f or ppm <= 5.0, fu >= 1.4, ag >= 0.25, cap=10)
      3. ArmA (lib < 0.825, ICE-blind [6P], same-formula, sorted by (ag, fu), cap=15)
      4. ArmB (lib < 0.825, is_cov [ICE/GL+6P], same-formula, fu >= 1.5, ag >= 0.20, cap=25)
  - Strict `metric_key(c) != metric_key(lead)` tautomer-canonical dedup (matching sanpier 0.531).
  - Strict multiset permutation invariant `Counter(old) == Counter(new)` on every row.
"""
from __future__ import annotations

import collections
import math
import time
from typing import Any, Callable

import numpy as np

# Empirically verified on train.parquet (n=500/adduct, median error 0.08 - 2.14 ppm, p90 <= 4.43 ppm):
# neutral_mass = precursor_mz + ADDUCT_TO_NEUTRAL[adduct]
ADDUCT_TO_NEUTRAL: dict[str, float] = {
    "[M+H]+": -1.007276466621,
    "[M-H]-": +1.007276466621,
    "[M+Na]+": -22.989220702,
    "[M+K]+": -38.963157906,
    "[M+NH4]+": -18.033825553,
    "[M+CH2O2-H]-": -44.998202851,
    "[M+Cl]-": -34.969401292,
}

BAD_SMILES = frozenset(("", "C", "CC", "CCC"))

# Production S37a = S5_LOCKED defaults (all thresholds scaled to N=400 test molecules; caps scale linearly if N != 400)
S37A_DEFAULT_CFG: dict[str, Any] = {
    "lib_guard": 0.825,
    "flg_on": True,
    "flg_lo": 0.83,
    "flg_hi": 0.88,
    "cf_ppm_max": 5.0,
    "cf_min_fu": 1.5,
    "cf_min_ag": 0.15,
    "cf_cap_400": 20,
    "flg_min_fu": 1.4,
    "flg_min_ag": 0.25,
    "flg_cap_400": 10,
    "arma_cap_400": 15,
    "armb_min_fu": 1.5,
    "armb_min_ag": 0.20,
    "armb_cap_400": 25,
}


def _safe_f(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def compute_query_neutral_masses(test_df) -> dict[str, float]:
    """Compute per-molecule neutral monoisotopic mass strictly via per-spectrum conversion -> median.

    Unknown adducts are skipped; if a molecule has no known-adduct spectra, it is omitted
    (so CF/FLG mass checks fail closed!).
    """
    by_mid: dict[str, list[float]] = collections.defaultdict(list)
    for r in test_df[["molecule_id", "adduct", "precursor_mz"]].itertuples(index=False):
        mid = str(r.molecule_id)
        ad = str(r.adduct or "").strip()
        delta = ADDUCT_TO_NEUTRAL.get(ad)
        if delta is None:
            continue
        pmz = _safe_f(r.precursor_mz)
        if not math.isfinite(pmz) or pmz <= 20.0:
            continue
        nm = pmz + delta
        if nm > 10.0:
            by_mid[mid].append(nm)
    return {m: float(np.median(vs)) for m, vs in by_mid.items() if vs}


def build_rdkit_chem_helpers() -> tuple[Callable[[str], str | None], Callable[[str], str | None], Callable[[str], float | None]]:
    """Exact sanpier-faithful (formula, metric_key, exact_mass) cached RDKit helpers."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    te = rdMolStandardize.TautomerEnumerator()
    fc: dict[str, str | None] = {}
    kc: dict[str, str | None] = {}
    mc: dict[str, float | None] = {}

    def formula(s: str) -> str | None:
        if s not in fc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                fc[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else None
            except Exception:
                fc[s] = None
        return fc[s]

    def key(s: str) -> str | None:
        if s not in kc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                k = Chem.MolToInchiKey(te.Canonicalize(m))[:14] if m is not None else None
            except Exception:
                k = None
            kc[s] = k or None
        return kc[s]

    def exact_mass(s: str) -> float | None:
        if s not in mc:
            try:
                m = Chem.MolFromSmiles(s) if s else None
                v = float(Descriptors.ExactMolWt(m)) if m is not None else None
                mc[s] = v if (v is not None and math.isfinite(v) and v > 10.0) else None
            except Exception:
                mc[s] = None
        return mc[s]

    return formula, key, exact_mass


def zscore_list(L: list[str], d: dict[str, float] | None) -> dict[str, float]:
    """Exact sanpier `_c2_z` parity: ddof=0 over finite values; std < 1e-9 -> 0.0; unscored -> NaN."""
    a = np.array([_safe_f(d.get(s)) if d else math.nan for s in L], dtype=np.float64)
    ok = np.isfinite(a)
    if int(ok.sum()) < 2:
        return {s: math.nan for s in L}
    sd = float(np.std(a[ok], ddof=0))
    if sd < 1e-9:
        return {s: (0.0 if o else math.nan) for s, o in zip(L, ok)}
    mu = float(np.mean(a[ok]))
    return {s: ((float(v) - mu) / sd if o else math.nan) for s, v, o in zip(L, a, ok)}


def select_s37a_swaps(
    final_lists: dict[str, list[str]],
    state: dict[str, Any],
    lib_max: dict[str, float],
    weak_set: set[str],
    q_nm_by_mid: dict[str, float],
    formula_fn: Callable[[str], str | None],
    key_fn: Callable[[str], str | None],
    mass_fn: Callable[[str], float | None],
    *,
    cfg: dict[str, Any] | None = None,
    open_lib_guard_for_dryrun: bool = False,
    deadline: float = float("inf"),
    scale_caps_to_n: bool = False,
) -> tuple[dict[str, tuple[str, str]], dict[str, Any]]:
    """Run S37a (S5_LOCKED) Pure-Physics Multi-Paradigm Rank-1 Adjudicator.

    Returns:
      picks: {mid: (lead_smiles, chal_smiles)}
      audit: full per-branch diagnostics & band occupancy telemetry
    """
    C = dict(S37A_DEFAULT_CFG)
    if cfg:
        C.update(cfg)

    ice_map = state.get("_ice_out") or {}
    gl_map = state.get("_gl_out") or {}
    base_neural_keys = ("_v10_out", "_v9_out", "_cp_out", "_v11_out")
    has_v12_global = bool(state.get("_v12_ens_out"))
    has_v14_global = bool(state.get("_v14_out"))

    # Require BOTH V12 and V14 for full 6-neural S37a; otherwise fail closed to exact sanpier 4P ArmA!
    full_s37_ready = has_v12_global and has_v14_global
    neural_keys = base_neural_keys + (("_v12_ens_out", "_v14_out") if full_s37_ready else ())
    N_maps = [state.get(k) or {} for k in neural_keys]

    n_tot = max(1, len(final_lists))
    scale = (float(n_tot) / 400.0) if scale_caps_to_n else 1.0
    cap_cf = max(1, int(round(C["cf_cap_400"] * scale)))
    cap_flg = max(1, int(round(C["flg_cap_400"] * scale)))
    cap_a = max(1, int(round(C["arma_cap_400"] * scale)))
    cap_b = max(1, int(round(C["armb_cap_400"] * scale)))

    lib_guard = float(C["lib_guard"])
    flg_lo = float(C["flg_lo"])
    flg_hi = float(C["flg_hi"])
    cf_ppm_max = float(C["cf_ppm_max"])

    props_cf: list[tuple[float, float, str, str, str, int, dict]] = []
    props_flg: list[tuple[float, float, str, str, str, int, dict]] = []
    props_a: list[tuple[float, float, str, str, str, int, dict]] = []
    props_b: list[tuple[float, float, str, str, str, int, dict]] = []

    stats = collections.Counter()
    stats["n_mols"] = len(final_lists)
    stats["full_s37_ready"] = int(full_s37_ready)

    for mid, L0 in final_lists.items():
        if time.time() > deadline:
            raise TimeoutError("S37a C1 deadline reached")
        L = list(dict.fromkeys([t for t in L0[:25] if t]))
        if len(L) < 2 or L[0] in BAD_SMILES:
            continue

        lead = L[0]
        lm = float(lib_max.get(mid, 0.0))
        is_weak = mid in weak_set
        if is_weak:
            stats["weak_mols"] += 1
        if flg_lo <= lm < flg_hi:
            stats["flg_band_total"] += 1
            if not is_weak:
                stats["flg_band_nw"] += 1

        di = ice_map.get(mid) or {}
        dg = gl_map.get(mid) or {}
        # Strict finite coverage check (>= 2 finite scores on L)
        has_i = sum(math.isfinite(_safe_f(di.get(s))) for s in L) >= 2
        has_g = sum(math.isfinite(_safe_f(dg.get(s))) for s in L) >= 2
        is_cov = has_i or has_g
        if is_cov:
            stats["ice_covered"] += 1
        else:
            stats["ice_blind"] += 1

        # All required neural maps must exist for this molecule
        Nm = [m.get(mid) or {} for m in N_maps]
        if not all(Nm):
            stats["neural_missing"] += 1
            continue

        # Lead MUST have finite scores in all required neural models (fail-closed on VT/Analog-only unscored leads!)
        r_lead_n = [_safe_f(d.get(lead)) for d in Nm]
        if not all(math.isfinite(x) for x in r_lead_n):
            stats["lead_neural_unscored"] += 1
            continue

        z_n = [zscore_list(L, d) for d in Nm]
        if not all(math.isfinite(z[lead]) for z in z_n):
            stats["lead_z_nan"] += 1
            continue

        ig_dicts = [d for d, ok in ((di, has_i), (dg, has_g)) if ok]
        z_ig = [zscore_list(L, d) for d in ig_dicts]

        fl = formula_fn(lead)
        kl = key_fn(lead)
        if kl is None:
            stats["lead_key_none"] += 1
            continue

        q_nm = q_nm_by_mid.get(mid)
        has_q_nm = (q_nm is not None) and math.isfinite(q_nm) and (q_nm > 10.0)

        def _cand_ppm(s: str) -> float:
            if not has_q_nm:
                return math.inf
            em = mass_fn(s)
            if em is None or not math.isfinite(em):
                return math.inf
            return abs(em - q_nm) / q_nm * 1e6

        def _scan_best(
            cand_smiles: list[str],
            req_ig: bool,
            req_both_ig: bool,
            min_fu: float,
            min_ag: float,
            primary_ag: bool = False,
        ):
            if req_both_ig and not (has_i and has_g):
                return None
            if req_ig and not is_cov:
                return None
            # For IG-requiring branches, lead MUST also be finite in every active IG model (fail-closed!)
            if req_ig or req_both_ig:
                if not all(math.isfinite(z[lead]) for z in z_ig):
                    return None
                r_lead_ig = [_safe_f(d.get(lead)) for d in ig_dicts]
                if not all(math.isfinite(x) for x in r_lead_ig):
                    return None
            best = None
            for c in cand_smiles:
                if c in BAD_SMILES or c == lead:
                    continue
                rc_n = [_safe_f(d.get(c)) for d in Nm]
                if not all(math.isfinite(x) for x in rc_n):
                    continue
                if not all(x > y for x, y in zip(rc_n, r_lead_n)):
                    continue
                nd = [z[c] - z[lead] for z in z_n]
                if not all(math.isfinite(x) and x > 0.0 for x in nd):
                    continue
                if req_ig or req_both_ig:
                    rc_ig = [_safe_f(d.get(c)) for d in ig_dicts]
                    if not all(math.isfinite(x) for x in rc_ig):
                        continue
                    if not all(x > y for x, y in zip(rc_ig, r_lead_ig)):
                        continue
                    igd = [z[c] - z[lead] for z in z_ig]
                    if not all(math.isfinite(x) and x > 0.0 for x in igd):
                        continue
                    fu = float(np.mean(igd + nd))
                else:
                    fu = float(np.mean(nd))
                ag = float(min(nd))
                if not (math.isfinite(ag) and math.isfinite(fu)):
                    continue
                if fu < min_fu or ag < min_ag:
                    continue
                kc = key_fn(c)
                if kc is None or kc == kl:
                    continue
                sort_k = (ag, fu, -L.index(c)) if primary_ag else (fu, ag, -L.index(c))
                if best is None or sort_k > best[0]:
                    best = (sort_k, c, fu, ag)
            return best

        sf_cands = [s for s in L[1:] if s not in BAD_SMILES and fl and formula_fn(s) == fl]
        cf_cands = [
            s for s in L[1:]
            if s not in BAD_SMILES and fl and formula_fn(s) is not None and formula_fn(s) != fl and _cand_ppm(s) <= cf_ppm_max
        ]

        # During Commit Smoke dry-run (visible molecules are library-matched), open lib_guard so all branches run!
        in_open_zone = open_lib_guard_for_dryrun or (lm < lib_guard)
        in_flg_zone = (not open_lib_guard_for_dryrun) and C["flg_on"] and (flg_lo <= lm < flg_hi) and (not is_weak)

        if in_open_zone:
            # 1. Cross-Formula <= 5 ppm (requires full 6P + ICE/GL coverage!)
            if full_s37_ready and is_cov and cf_cands:
                b = _scan_best(cf_cands, req_ig=True, req_both_ig=False, min_fu=C["cf_min_fu"], min_ag=C["cf_min_ag"])
                if b is not None:
                    _, c, fu, ag = b
                    props_cf.append((fu, ag, mid, lead, c, L.index(c) + 1, dict(
                        branch="CF", weak=is_weak, lib=round(lm, 4), ppm_new=round(_cand_ppm(c), 2), ppm_old=round(_cand_ppm(lead), 2),
                    )))

            # 2. Same-Formula Arm A (ICE-blind) — exact sanpier Arm-A upgraded to 6P (or 4P fallback)
            if (not is_cov) and sf_cands:
                b = _scan_best(sf_cands, req_ig=False, req_both_ig=False, min_fu=0.0, min_ag=0.0, primary_ag=True)
                if b is not None:
                    _, c, fu, ag = b
                    props_a.append((ag, fu, mid, lead, c, L.index(c) + 1, dict(
                        branch="ArmA", weak=is_weak, lib=round(lm, 4),
                    )))

            # 3. Same-Formula Arm B (ICE-covered, requires full 6P + ICE/GL)
            if full_s37_ready and is_cov and sf_cands:
                b = _scan_best(sf_cands, req_ig=True, req_both_ig=False, min_fu=C["armb_min_fu"], min_ag=C["armb_min_ag"])
                if b is not None:
                    _, c, fu, ag = b
                    props_b.append((fu, ag, mid, lead, c, L.index(c) + 1, dict(
                        branch="ArmB", weak=is_weak, lib=round(lm, 4),
                    )))

        elif in_flg_zone and full_s37_ready:
            # 4. Strict 8-model FLG [0.83, 0.88): non-weak only, BOTH ICE & GL finite & unanimous + <=5ppm on CF!
            cands_flg = sf_cands + cf_cands
            if cands_flg:
                b = _scan_best(cands_flg, req_ig=True, req_both_ig=True, min_fu=C["flg_min_fu"], min_ag=C["flg_min_ag"])
                if b is not None:
                    _, c, fu, ag = b
                    props_flg.append((fu, ag, mid, lead, c, L.index(c) + 1, dict(
                        branch="FLG", weak=is_weak, lib=round(lm, 4), same_f=(formula_fn(c) == fl), ppm_new=round(_cand_ppm(c), 2),
                    )))

    for L_prop in (props_cf, props_flg, props_a, props_b):
        L_prop.sort(key=lambda t: (-t[0], -t[1], t[2]))

    # Fixed priority order: CF -> FLG -> ArmA -> ArmB (each molecule swapped at most once!)
    picks: dict[str, tuple[str, str]] = {}
    fired_records: list[dict[str, Any]] = []
    branch_counts = collections.Counter()
    for tag, L_prop, cap in (("CF", props_cf, cap_cf), ("FLG", props_flg, cap_flg), ("ArmA", props_a, cap_a), ("ArmB", props_b, cap_b)):
        stats[f"elig_{tag}"] = len(L_prop)
        for m1, m2, mid, lead, chal, rk, meta in L_prop[:cap]:
            if mid in picks:
                continue
            assert lead != chal and key_fn(lead) != key_fn(chal)
            picks[mid] = (lead, chal)
            branch_counts[tag] += 1
            fired_records.append(dict(mid=mid, lead=lead, chal=chal, rank=rk, m1=round(m1, 5), m2=round(m2, 5), **meta))

    audit = dict(
        version="s37a_s5_locked",
        full_s37_ready=full_s37_ready,
        n_neural_votes=len(neural_keys),
        caps=dict(CF=cap_cf, FLG=cap_flg, ArmA=cap_a, ArmB=cap_b),
        stats=dict(stats),
        fired_by_branch=dict(branch_counts),
        total_fired=len(picks),
        fired_weak=sum(1 for r in fired_records if r.get("weak")),
        fired_records=fired_records,
    )
    return picks, audit


def apply_swaps_to_submission_rows(
    mids: list[str],
    smiles_strs: list[str],
    picks: dict[str, tuple[str, str]],
) -> list[str]:
    """Apply Rank-1 swaps with strict multiset permutation invariant on every single row."""
    out = []
    for m, x in zip(mids, smiles_strs):
        if m not in picks:
            out.append(x)
            continue
        L = [t for t in x.split(";") if t]
        lead, chal = picks[m]
        assert L and L[0] == lead and chal in L[1:], (m, lead, chal)
        new_L = [chal, lead] + [t for t in L[1:] if t != chal]
        assert collections.Counter(L) == collections.Counter(new_L), (m, len(L), len(new_L))
        assert len(set(new_L)) == len(new_L) and all(new_L), (m, new_L[:3])
        out.append(";".join(new_L))
    return out
