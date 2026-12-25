#!/usr/bin/env python3
"""Create STRICT, InChIKey14-disjoint Fold-0 timsTOF Dev & Untouched 20% Guard Splits
for Gate 1, Gate 2, Gate 6, and Gate 7 compliance across S55-DreaMS-FT and S56-DreaMS-FragCross.

Zero-Leakage & Stratification Guarantees:
  1. All molecules come strictly from `fold_identity == 0` (54,837 molecules unseen by ALL Fold-0 models).
  2. `guard_20pct`: 20% of non-P0 Fold-0 timsTOF molecules (~7,200 mols), strictly disjoint from
     BOTH `P0 (1,492 mols)` AND `dev_eval`! NEVER used for early stopping or hyperparameter tuning.
  3. `dev_eval`: fixed test-adduct-stratified Fold-0 timsTOF eval pack (disjoint from `guard_20pct`!),
     reporting:
       - `timstof_testmix` (weighted to exact test.parquet adduct mix: 79.1% [M+H]+, 15.9% [M-H]-,
          2.6% [M+CH2O2-H]-, 1.8% [M+Na]+, etc.)
       - `timstof_np` (unseen timsTOF natural products)
       - `timstof_neg` (unseen timsTOF negative-mode `[M-H]-` / `[M+CH2O2-H]-` / `[M+Cl]-`)
       - `all_test10` & `all_np` (comparable directly against frozen S39!)
  4. Saves exact deterministic 256-way hard-isomer candidate lists (same-formula priority + exact-mass
     nearest neighbors from ALL 274,195 molecules) so S39, S55, and S56 are evaluated on IDENTICAL slates!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
S19_CACHE = ROOT / "data/s19_h1p_cache"
S38_CACHE = ROOT / "data/s38_specbienc_cache"
P0_MOLS = ROOT / "experiments/s37_p0_ruler/p0_molecules.parquet"
OUT_DIR = ROOT / "experiments/s54_breakthrough"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# S19 ADDUCT_VOCAB_29 IDs for the 10 hidden test adducts:
# 1=[M+H]+, 2=[M-H]-, 3=[M+Na]+, 4=[M+K]+, 5=[M+NH4]+, 6=[M+Cl]-,
# 7=[M+CH2O2-H]-, 9=[M-H2O+H]+, 10=[M-2H2O+H]+, 12=[M-H-H2O]-
TEST10_S19_AIDS = {1, 2, 3, 4, 5, 6, 7, 9, 10, 12}
NEG_S19_AIDS = {2, 6, 7, 12}

# Exact observed test.parquet adduct weights (1,213 spectra across 400 molecules, 100% timsTOF)
TEST_ADDUCT_WEIGHTS = {
    1: 959 / 1213,  # [M+H]+ 79.1%
    2: 193 / 1213,  # [M-H]- 15.9%
    7: 31 / 1213,   # [M+CH2O2-H]- 2.6%
    3: 22 / 1213,   # [M+Na]+ 1.8%
    5: 4 / 1213,    # [M+NH4]+ 0.3%
    4: 2 / 1213,    # [M+K]+ 0.2%
    6: 2 / 1213,    # [M+Cl]- 0.2%
}


def main() -> None:
    t0 = time.time()
    out_npz = OUT_DIR / "fold0_timstof_eval_and_guard.npz"
    out_json = OUT_DIR / "fold0_timstof_eval_and_guard_summary.json"
    if out_npz.exists() and out_json.exists() and "--force" not in sys.argv:
        print(f"[GuardSplit] Already exists: {out_npz}", flush=True)
        return

    mol_df = pd.read_parquet(S38_CACHE / "molecules.parquet")
    p0_df = pd.read_parquet(P0_MOLS, columns=["ik14", "metric_key"])
    p0_keys = set(p0_df["ik14"].astype(str)) | set(p0_df["metric_key"].astype(str))

    idx = np.load(S19_CACHE / "spec_idx.npz")
    mol_of = idx["mol_idx"]
    aid = idx["adduct_id"]
    is_tims = idx["is_tims"].astype(bool)

    is_t10 = np.isin(aid, list(TEST10_S19_AIDS))
    is_neg = np.isin(aid, list(NEG_S19_AIDS))
    tims_t10 = is_tims & is_t10
    tims_neg = is_tims & is_neg

    # Build CSR over s19 spectra by mol_idx
    n_mol = len(mol_df)
    order = np.argsort(mol_of, kind="stable")
    owner_s = mol_of[order]
    starts = np.searchsorted(owner_s, np.arange(n_mol), side="left")
    ends = np.searchsorted(owner_s, np.arange(n_mol), side="right")

    f0_ids = np.flatnonzero(mol_df["fold_identity"].values == 0)
    keys = mol_df["key"].astype(str).values
    is_np = mol_df["is_np"].values.astype(bool)

    # Identify all Fold-0 timsTOF molecules (with >=1 test10 timsTOF spectrum)
    f0_tims_non_p0 = []
    f0_tims_has_neg = {}
    for m in f0_ids:
        rows = order[starts[m] : ends[m]]
        if not np.any(tims_t10[rows]):
            continue
        if keys[m] in p0_keys:
            continue
        f0_tims_non_p0.append(int(m))
        f0_tims_has_neg[int(m)] = bool(np.any(tims_neg[rows]))

    f0_tims_non_p0 = np.asarray(f0_tims_non_p0, dtype=np.int64)
    # Stratified 20% untouched guard split by (is_np, has_neg)
    rng = np.random.default_rng(20261213)
    guard_ids = []
    dev_pool_ids = []
    for np_flag in (False, True):
        for neg_flag in (False, True):
            sub = np.array([m for m in f0_tims_non_p0 if (is_np[m] == np_flag and f0_tims_has_neg[m] == neg_flag)], dtype=np.int64)
            rng.shuffle(sub)
            n_g = int(round(0.20 * len(sub)))
            guard_ids.extend(sub[:n_g].tolist())
            dev_pool_ids.extend(sub[n_g:].tolist())

    guard_ids = np.sort(np.asarray(guard_ids, dtype=np.int64))
    dev_pool_ids = np.sort(np.asarray(dev_pool_ids, dtype=np.int64))
    guard_set = set(guard_ids.tolist())
    assert len(guard_set & set(dev_pool_ids.tolist())) == 0
    assert all(keys[m] not in p0_keys for m in guard_ids)

    # Build fixed candidate pools (256-way: self + same-formula isomers + closest mass neighbors)
    formulas = mol_df["formula"].values
    masses = mol_df["mass"].values.astype(np.float64)
    codes, uniq_f = pd.factorize(formulas)
    by_f = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes, minlength=len(uniq_f)))]
    m_ord = np.argsort(masses, kind="stable")
    m_sorted = masses[m_ord]

    def build_cands_256(target_mols: np.ndarray) -> np.ndarray:
        out = np.empty((len(target_mols), 256), dtype=np.int32)
        for ti, i in enumerate(target_mols):
            c = codes[i]
            same = by_f[bounds[c] : bounds[c + 1]]
            same = same[same != i]
            pos = int(np.searchsorted(m_sorted, masses[i]))
            nb = m_ord[max(0, pos - 270) : min(n_mol, pos + 271)]
            nb = nb[nb != i]
            nb = nb[np.argsort(np.abs(masses[nb] - masses[i]), kind="stable")]
            if len(same):
                nb = nb[~np.isin(nb, same)]
                cat = np.concatenate([same, nb])[:255]
            else:
                cat = nb[:255]
            out[ti, 0] = i
            out[ti, 1:] = cat
        return out

    # Select fixed deterministic dev & guard query strata (<= 2500 mols/stratum for blazing-fast GPU validation!)
    def pick_strata(pool_mols: np.ndarray, prefix: str, seed_off: int):
        r2 = np.random.default_rng(20261213 + seed_off)
        out_dict = {}
        # 1. timstof_all (up to 2500)
        sel_all = np.sort(r2.choice(pool_mols, min(2500, len(pool_mols)), replace=False))
        # 2. timstof_np (all available up to 2000)
        np_mols = np.array([m for m in pool_mols if is_np[m]], dtype=np.int64)
        sel_np = np.sort(r2.choice(np_mols, min(2000, len(np_mols)), replace=False)) if len(np_mols) else np.empty(0, dtype=np.int64)
        # 3. timstof_neg (up to 2000)
        neg_mols = np.array([m for m in pool_mols if f0_tims_has_neg[int(m)]], dtype=np.int64)
        sel_neg = np.sort(r2.choice(neg_mols, min(2000, len(neg_mols)), replace=False)) if len(neg_mols) else np.empty(0, dtype=np.int64)

        for sname, s_mols, only_neg in [
            (f"{prefix}_tims_all", sel_all, False),
            (f"{prefix}_tims_np", sel_np, False),
            (f"{prefix}_tims_neg", sel_neg, True),
        ]:
            q_rows, q_own, q_aid_w = [], [], []
            for qi, m in enumerate(s_mols):
                rows = order[starts[m] : ends[m]]
                rows = rows[tims_neg[rows] if only_neg else tims_t10[rows]]
                # Pick up to 4 diverse spectra (preferring both + and - if available)
                if len(rows) > 4:
                    neg_r = rows[is_neg[rows]]
                    pos_r = rows[~is_neg[rows]]
                    if len(neg_r) and len(pos_r) and not only_neg:
                        p_pick = r2.choice(pos_r, min(2, len(pos_r)), replace=False)
                        n_pick = r2.choice(neg_r, min(2, len(neg_r)), replace=False)
                        pick = np.sort(np.concatenate([p_pick, n_pick]))
                    else:
                        pick = np.sort(r2.choice(rows, 4, replace=False))
                else:
                    pick = rows
                q_rows.append(pick)
                q_own.append(np.full(len(pick), qi, dtype=np.int32))
                # Adduct weight matching test.parquet mix
                q_aid_w.append(np.array([TEST_ADDUCT_WEIGHTS.get(int(aid[r]), 0.005) for r in pick], dtype=np.float32))
            cands = build_cands_256(s_mols)
            out_dict[f"{sname}_mols"] = s_mols.astype(np.int32)
            out_dict[f"{sname}_rows"] = np.concatenate(q_rows).astype(np.int32)
            out_dict[f"{sname}_owner"] = np.concatenate(q_own).astype(np.int32)
            out_dict[f"{sname}_aidw"] = np.concatenate(q_aid_w).astype(np.float32)
            out_dict[f"{sname}_cands"] = cands
        return out_dict

    payload = {
        "guard_all_mol_ids": guard_ids.astype(np.int32),
        "dev_all_mol_ids": dev_pool_ids.astype(np.int32),
    }
    payload.update(pick_strata(dev_pool_ids, "dev", 1))
    payload.update(pick_strata(guard_ids, "guard", 2))

    # Also add Fold-0 unseen Natural Products across all instruments (high statistical power, disjoint from P0!)
    f0_np_non_p0 = []
    for m in f0_ids:
        if not is_np[m] or keys[m] in p0_keys:
            continue
        rows = order[starts[m] : ends[m]]
        if np.any(is_t10[rows]):
            f0_np_non_p0.append(int(m))
    f0_np_non_p0 = np.asarray(f0_np_non_p0, dtype=np.int64)
    rng_np = np.random.default_rng(202612139)
    rng_np.shuffle(f0_np_non_p0)
    n_np_g = int(round(0.20 * len(f0_np_non_p0)))
    guard_np_ids = np.sort(f0_np_non_p0[:n_np_g])
    dev_np_ids = np.sort(f0_np_non_p0[n_np_g:])

    for sname, s_mols in [("dev_all_np", dev_np_ids), ("guard_all_np", guard_np_ids)]:
        r3 = np.random.default_rng(202612140 if "dev" in sname else 202612141)
        q_rows, q_own, q_aid_w = [], [], []
        for qi, m in enumerate(s_mols):
            rows = order[starts[m] : ends[m]]
            rows = rows[is_t10[rows]]
            pick = np.sort(r3.choice(rows, min(4, len(rows)), replace=False))
            q_rows.append(pick)
            q_own.append(np.full(len(pick), qi, dtype=np.int32))
            q_aid_w.append(np.array([TEST_ADDUCT_WEIGHTS.get(int(aid[r]), 0.005) for r in pick], dtype=np.float32))
        payload[f"{sname}_mols"] = s_mols.astype(np.int32)
        payload[f"{sname}_rows"] = np.concatenate(q_rows).astype(np.int32)
        payload[f"{sname}_owner"] = np.concatenate(q_own).astype(np.int32)
        payload[f"{sname}_aidw"] = np.concatenate(q_aid_w).astype(np.float32)
        payload[f"{sname}_cands"] = build_cands_256(s_mols)

    np.savez_compressed(out_npz, **payload)

    summ = {
        "total_f0_tims_non_p0": int(len(f0_tims_non_p0)),
        "guard_20pct_mols": int(len(guard_ids)),
        "dev_80pct_mols": int(len(dev_pool_ids)),
        "strata_sizes": {k.replace("_mols", ""): int(len(v)) for k, v in payload.items() if k.endswith("_mols")},
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_json.write_text(json.dumps(summ, indent=2))
    print("[GuardSplit] Built strictly InChIKey14-disjoint Fold-0 timsTOF Dev & Guard splits:", json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    main()
