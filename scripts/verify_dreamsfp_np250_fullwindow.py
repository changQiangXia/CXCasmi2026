"""Ruthless full-window (1,939,476 rows, all 250 molecules) verification of fe_D.pt (DreamsFP)
on the official NP250 PubChem benchmark (PANEL_REPLAY_PUBLIC protocol + TruthPop0 + polarity + gate/merge replay).

Zero approximation:
  1. Pass 1: computes exact ECFP4 partial score (d_partial) on ALL 1,939,476 candidate rows using
     exact tier_row -> pc_smiles.npy lookup + casmi.chem Morgan(r=2, 4096) + fp_bits.npy.
  2. Pass 2: computes exact 10,226-bit full f.z (d_full) on the union of every arm's top-5000 pass-1
     shortlist + top-200 prior_v10 + all truth rows; verifies parity of ab_full and fold0_full against
     cached panel_fpnet_scores.parquet.
  3. Evaluates exact raw ModelBank logit mixtures (NO post-hoc variance matching) on:
     - fp_only (pure MS2)
     - v10_prior (S16c2 production z + 0.15 * prior_v10, union 200)
     - TruthPop0 (stress test: truth prior_v10 forced to 0, decoys keep real prior_v10)
     - Polarity strata (pos_only / neg_only / dual)
     - Gate calibration (S>6 & pop>=5, S>5, rel=fz_top-best_pool_fz vs 600/150) & end-to-end merge replay
       against main_candidates.parquet (lib / nospec / dbdrop).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = "/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets"
BENCH = f"{ROOT}/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
V4CODE = f"{ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = f"{ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
PC_DIR = f"{ROOT}/dmitriigluzdov-casmi26-pubchem-popularity-prior"
OUT_DIR = "/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp"

sys.path.insert(0, V4CODE)

# Shared globals populated before fork
_G = {}


def _worker_init():
    from casmi import chem
    r = chem._rdkit()
    _G["chem"] = chem
    _G["Chem"] = r["Chem"]
    _G["ecfp4"] = r["gen"].GetMorganGenerator(radius=2, fpSize=4096)
    _G["off"] = np.load(f"{PC_DIR}/pc_off.npy", mmap_mode="r")
    _G["buf"] = np.load(f"{PC_DIR}/pc_smiles.npy", mmap_mode="r")


def _get_smi(tier_row: int) -> str:
    off = _G["off"]
    buf = _G["buf"]
    a = int(off[tier_row])
    b = int(off[tier_row + 1])
    return bytes(buf[a:b]).decode("ascii")


def _score_molecule(task):
    """Compute exact d_partial for all rows of one molecule and exact d_full for the union shortlist."""
    mol_idx, mol, tier_rows, cand_rows, ab_part, f0_part, ab_full_ref, f0_full_ref, prior_v10, is_truth = task
    Chem = _G["Chem"]
    gen = _G["ecfp4"]
    chem = _G["chem"]
    bits = _G["bits"]
    sel_e = _G["sel_e"]
    raw_e = _G["raw_e"]

    z_ab = _G["Z_AB"][mol_idx]
    z_f0 = _G["Z_F0"][mol_idx]
    z_d = _G["Z_D"][mol_idx]
    z_d_e = z_d[sel_e].astype(np.float32)
    z_ab_e = z_ab[sel_e].astype(np.float32)

    n = len(tier_rows)
    d_part = np.full(n, np.nan, dtype=np.float32)
    ab_part_chk = np.full(n, np.nan, dtype=np.float32)
    smis = [None] * n
    for i in range(n):
        s = _get_smi(int(tier_rows[i]))
        smis[i] = s
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ev = gen.GetFingerprintAsNumPy(m)[raw_e].astype(np.float32)
        d_part[i] = float(ev @ z_d_e)
        if i < 32:
            ab_part_chk[i] = float(ev @ z_ab_e)

    # Sanity check partial parity on first 32 valid rows
    chk_m = np.isfinite(ab_part_chk) & np.isfinite(ab_part)
    part_mad = float(np.abs(ab_part_chk[chk_m] - ab_part[chk_m]).max()) if chk_m.any() else 0.0

    # Union of shortlists across all predeclared arms (N1=5000 + top200 prior_v10 + all truths)
    ok = np.isfinite(d_part) & np.isfinite(ab_part) & np.isfinite(f0_part)
    nok = int(ok.sum())
    if nok == 0:
        return mol_idx, d_part, np.zeros(0, np.int64), np.zeros(0, np.float32), part_mad, 0.0, 0.0

    def topk_idx(arr, k):
        a = np.where(ok, arr, -np.inf)
        if k >= nok:
            return np.where(ok)[0]
        return np.argpartition(-a, k - 1)[:k]

    # Exact raw-logit sums for pass-1 candidate arms:
    # S16c2 prod: (2*AB + f0) / 3  [equiv to AB + 0.5*f0]
    prod_p = ab_part + 0.5 * f0_part
    arms_p = [
        ab_part,
        f0_part,
        prod_p,
        prod_p + 0.25 * d_part,
        prod_p + 0.50 * d_part,   # 4-model equal average: (A + B + f0 + D) / 4 ~ AB + 0.5*f0 + 0.5*D
        prod_p + 0.75 * d_part,
        prod_p + 1.00 * d_part,
        prod_p + 1.50 * d_part,
        d_part,
    ]
    union_sets = [topk_idx(a, 5000) for a in arms_p]
    union_sets.append(topk_idx(prior_v10, 200))
    truth_idx = np.where(is_truth & ok)[0]
    if len(truth_idx):
        union_sets.append(truth_idx)
    short_local = np.unique(np.concatenate(union_sets))

    d_full_short = np.full(len(short_local), np.nan, dtype=np.float32)
    ab_full_chk = []
    f0_full_chk = []
    for k_i, loc in enumerate(short_local):
        fp = chem.raw_fingerprint(smis[int(loc)])
        if fp is None:
            continue
        fb = fp[bits].astype(np.float32)
        d_full_short[k_i] = float(fb @ z_d)
        if k_i < 20 and np.isfinite(ab_full_ref[loc]):
            ab_full_chk.append(abs(float(fb @ z_ab) - float(ab_full_ref[loc])))
            f0_full_chk.append(abs(float(fb @ z_f0) - float(f0_full_ref[loc])))

    ab_mad = float(max(ab_full_chk)) if ab_full_chk else 0.0
    f0_mad = float(max(f0_full_chk)) if f0_full_chk else 0.0
    return mol_idx, d_part, short_local.astype(np.int64), d_full_short, part_mad, ab_mad, f0_mad


def _compute_missing_identities(task):
    """Exact chem.score_key for newly visited candidate rows not in the 49,327-row cached identity table."""
    tier_rows = task
    chem = _G["chem"]
    out = []
    for tr in tier_rows:
        s = _get_smi(int(tr))
        sk = chem.score_key(s)
        out.append("" if sk is None else sk)
    return out


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    print("[1/5] Loading panel250 logits and benchmark tables...", flush=True)
    l_npz = np.load(f"{OUT_DIR}/panel250_logits_AB_F0_D.npz", allow_pickle=True)
    pkeys = [str(k) for k in l_npz["keys"]]
    pols = [str(p) for p in l_npz["pols"]]
    Z_A = l_npz["Z_A"].astype(np.float32)
    Z_B = l_npz["Z_B"].astype(np.float32)
    Z_AB = 0.5 * (Z_A + Z_B)
    Z_F0 = l_npz["Z_F0"].astype(np.float32)
    Z_D = l_npz["Z_D"].astype(np.float32)
    # Also load reference panel_logits.npz to double-check alignment
    ref_npz = np.load(f"{BENCH}/panel_logits.npz", allow_pickle=True)
    assert list(ref_npz["keys"]) == pkeys

    panel = pd.read_parquet(f"{BENCH}/panel.parquet")
    assert set(panel["molecule"]) == set(pkeys)
    panel = panel.set_index("molecule").loc[pkeys].reset_index()

    cand = pd.read_parquet(
        f"{BENCH}/pubchem_candidates.parquet",
        columns=["molecule", "tier_row", "connectivity", "scorer_key", "is_truth", "in_pool"],
    )
    pfs = pd.read_parquet(
        f"{BENCH}/panel_fpnet_scores.parquet",
        columns=["molecule", "tier_row", "candidate_row", "ab_full", "fold0_full", "ab_partial", "fold0_partial"],
    )
    sig = pd.read_parquet(
        f"{BENCH}/pubchem_signals.parquet",
        columns=["molecule", "tier_row", "candidate_row", "prior_v10", "pop", "same_formula"],
    )
    assert len(cand) == len(pfs) == len(sig)
    assert np.array_equal(cand["tier_row"].values, pfs["tier_row"].values)
    assert np.array_equal(cand["tier_row"].values, sig["tier_row"].values)
    print(f"  Loaded {len(cand):,} candidate rows across {panel.shape[0]} molecules in {time.time()-t0:.1f}s", flush=True)

    # Cached exact identities (49,319 + 8 = 49,327 rows)
    mi = pd.concat([
        pd.read_parquet(f"{BENCH}/panel_metric_identities.parquet"),
        pd.read_parquet(f"{BENCH}/lotus_replay_identity_additions.parquet"),
    ], ignore_index=True)
    id_map = dict(zip(mi["candidate_row"].values.tolist(), zip(mi["scorer_key"].values.tolist(), mi["in_replay_pool"].values.tolist())))

    pool_meta = pd.read_parquet(f"{POOL_DIR}/pool_meta.parquet", columns=["key", "mass"])
    pool_keys_all = set(pool_meta["key"].values.tolist())
    panel_key_set = set(pkeys)
    pool_keys_replay = pool_keys_all - panel_key_set

    bits = np.load(f"{POOL_DIR}/fp_bits.npy")
    sel_e = np.where(bits < 4096)[0]
    raw_e = bits[sel_e]

    score_cache_path = f"{OUT_DIR}/np250_fullwindow_dreamsfp_scores.npz"
    if os.path.exists(score_cache_path):
        print(f"[2/5] Loading cached full-window DreamsFP scores from {score_cache_path}...", flush=True)
        sc_npz = np.load(score_cache_path)
        d_partial_all = sc_npz["d_partial"]
        d_full_all = sc_npz["d_full"]
    else:
        print("[2/5] Computing exact full-window DreamsFP d_partial (1.94M rows) + d_full (union shortlist) on 12 cores...", flush=True)
        _G["bits"] = bits
        _G["sel_e"] = sel_e
        _G["raw_e"] = raw_e
        _G["Z_AB"] = Z_AB
        _G["Z_F0"] = Z_F0
        _G["Z_D"] = Z_D

        # Group slices by molecule
        mols_arr = cand["molecule"].astype(str).values
        mol_to_idx = {m: i for i, m in enumerate(pkeys)}
        # Find contiguous spans per molecule
        tasks = []
        slices = {}
        grp_starts = {}
        for m, g in cand.groupby("molecule", sort=False, observed=True):
            idx = g.index.values
            s0, s1 = int(idx[0]), int(idx[-1]) + 1
            assert len(idx) == (s1 - s0), f"Non-contiguous group for {m}"
            mi_idx = mol_to_idx[str(m)]
            slices[mi_idx] = (s0, s1)
            tasks.append((
                mi_idx,
                str(m),
                cand["tier_row"].values[s0:s1],
                pfs["candidate_row"].values[s0:s1],
                pfs["ab_partial"].values[s0:s1],
                pfs["fold0_partial"].values[s0:s1],
                pfs["ab_full"].values[s0:s1],
                pfs["fold0_full"].values[s0:s1],
                sig["prior_v10"].values[s0:s1],
                cand["is_truth"].values[s0:s1],
            ))

        d_partial_all = np.full(len(cand), np.nan, dtype=np.float32)
        d_full_all = np.full(len(cand), np.nan, dtype=np.float32)
        max_part_mad, max_ab_mad, max_f0_mad = 0.0, 0.0, 0.0
        n_short_total = 0

        ctx = mp.get_context("fork")
        t1 = time.time()
        with ctx.Pool(12, initializer=_worker_init) as pool:
            for k_done, res in enumerate(pool.imap_unordered(_score_molecule, tasks, chunksize=2)):
                mi_idx, dp, sloc, df_s, pmad, amad, fmad = res
                s0, s1 = slices[mi_idx]
                d_partial_all[s0:s1] = dp
                if len(sloc):
                    d_full_all[s0 + sloc] = df_s
                    n_short_total += len(sloc)
                max_part_mad = max(max_part_mad, pmad)
                max_ab_mad = max(max_ab_mad, amad)
                max_f0_mad = max(max_f0_mad, fmad)
                if (k_done + 1) % 50 == 0 or (k_done + 1) == len(tasks):
                    print(f"  Scored {k_done+1}/{len(tasks)} mols ({n_short_total:,} full-FP rows) in {time.time()-t1:.1f}s | max_mad part={max_part_mad:.4f} ab={max_ab_mad:.4f} f0={max_f0_mad:.4f}", flush=True)

        np.savez_compressed(score_cache_path, d_partial=d_partial_all, d_full=d_full_all)
        print(f"  Saved {score_cache_path} ({os.path.getsize(score_cache_path)/1e6:.1f} MB)", flush=True)

    # [3/5] Compute exact best_pool_fz (pool_fp.npy +-10ppm / fallback 30ppm) for every arm!
    print("[3/5] Computing exact best_pool_fz (excl truth & incl truth) for gate calibration...", flush=True)
    pmass = pool_meta["mass"].values.astype(np.float64)
    pkeys_pool = pool_meta["key"].values.astype(str)
    pfp = np.load(f"{POOL_DIR}/pool_fp.npy", mmap_mode="r")
    nbits = len(bits)

    # Pre-unpack pool windows per panel molecule once
    pool_win_F = []
    pool_win_is_truth = []
    for i, row in enumerate(panel.itertuples()):
        target = float(row.measured_neutral_mass)
        tol = target * 10e-6
        a = int(np.searchsorted(pmass, target - tol, "left"))
        b = int(np.searchsorted(pmass, target + tol, "right"))
        if b <= a:
            tol = target * 30e-6
            a = int(np.searchsorted(pmass, target - tol, "left"))
            b = int(np.searchsorted(pmass, target + tol, "right"))
        if b > a:
            F = np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float32)
            is_t = (pkeys_pool[a:b] == pkeys[i])
        else:
            F = np.zeros((0, nbits), np.float32)
            is_t = np.zeros(0, bool)
        pool_win_F.append(F)
        pool_win_is_truth.append(is_t)

    # Group candidate table by molecule once
    mol_groups = {}
    for m, g in cand.groupby("molecule", sort=False, observed=True):
        idx = g.index.values
        s0, s1 = int(idx[0]), int(idx[-1]) + 1
        mol_groups[str(m)] = dict(
            s0=s0, s1=s1,
            tier_row=cand["tier_row"].values[s0:s1],
            cand_row=pfs["candidate_row"].values[s0:s1],
            is_truth=cand["is_truth"].values[s0:s1].astype(bool),
            in_pool_raw=cand["in_pool"].values[s0:s1].astype(bool),
            conn=cand["connectivity"].astype(str).values[s0:s1],
            sk_raw=cand["scorer_key"].fillna("").astype(str).values[s0:s1],
            ab_p=pfs["ab_partial"].values[s0:s1].astype(np.float64),
            f0_p=pfs["fold0_partial"].values[s0:s1].astype(np.float64),
            d_p=d_partial_all[s0:s1].astype(np.float64),
            ab_f=pfs["ab_full"].values[s0:s1].astype(np.float64),
            f0_f=pfs["fold0_full"].values[s0:s1].astype(np.float64),
            d_f=d_full_all[s0:s1].astype(np.float64),
            prior_v10=sig["prior_v10"].values[s0:s1].astype(np.float64),
            pop=sig["pop"].values[s0:s1].astype(np.float64),
        )

    # Define predeclared arms (raw logit combinations matching exact ModelBank linear combinations!)
    # Note:
    # - PANEL_REPLAY_PUBLIC weight=w means (1-w)*AB + w*F0; prod S16c2 is 1.5 * mean(A, B, F0) = AB + 0.5*F0 (w=1/3, scaled 1.5x).
    # - Adding fe_D in ModelBank([A, B, F0, D]):
    #     raw 4-model mean = (A + B + F0 + D)/4 = 0.5*AB + 0.25*F0 + 0.25*D.
    #     Multiplying by 2.0 keeps AB coefficient = 1.0: AB + 0.5*F0 + 0.5*D (w_D_rel_AB = 0.50).
    #     Scale-matched multiplier keeps median ||z|| identical to Prod_S16c2 (AB + 0.5*F0)!
    prod_z = Z_AB + 0.5 * Z_F0
    prod_norm = float(np.median(np.linalg.norm(prod_z, axis=1)))

    def make_arm(name, c_ab, c_f0, c_d, match_prod_scale=False):
        z_arm = c_ab * Z_AB + c_f0 * Z_F0 + c_d * Z_D
        scale = 1.0
        if match_prod_scale:
            arm_norm = float(np.median(np.linalg.norm(z_arm, axis=1)))
            scale = prod_norm / arm_norm
        return dict(name=name, c_ab=c_ab * scale, c_f0=c_f0 * scale, c_d=c_d * scale, scale=scale)

    arms = [
        make_arm("AB_only (PANEL w=0.0)", 1.0, 0.0, 0.0, False),
        make_arm("PANEL_w0.333 (2/3 AB + 1/3 F0)", 2.0 / 3.0, 1.0 / 3.0, 0.0, False),
        make_arm("Prod_S16c2 (AB + 0.5*F0)", 1.0, 0.5, 0.0, False),
        make_arm("Prod + 0.25*D (norm-matched)", 1.0, 0.5, 0.25, True),
        make_arm("Prod + 0.50*D [4m eq MB] (norm-matched)", 1.0, 0.5, 0.50, True),
        make_arm("Prod + 0.75*D (norm-matched)", 1.0, 0.5, 0.75, True),
        make_arm("Prod + 1.00*D [1:1 FPNet:D] (norm-matched)", 1.0, 0.5, 1.00, True),
        make_arm("Prod + 1.50*D (norm-matched)", 1.0, 0.5, 1.50, True),
        make_arm("Prod + 0.50*D [4m eq MB RAW 1.5x]", 0.75, 0.375, 0.375, False),
        make_arm("DreamsFP_D_only", 0.0, 0.0, 1.0, False),
        make_arm("F0_only (PANEL w=1.0)", 0.0, 1.0, 0.0, False),
    ]

    # Pre-scan to collect any candidate_rows that will be visited in top-100 across all arms/modes
    # so we can compute exact chem.score_key() for any row not in id_map!
    print("[4/5] Evaluating all arms across fp_only, v10_prior, and TruthPop0 (with exact metric identities)...", flush=True)

    # First pass: collect candidate_rows whose exact identity is needed
    missing_crows = {}  # cand_row -> tier_row
    for arm in arms:
        ca, cf, cd = arm["c_ab"], arm["c_f0"], arm["c_d"]
        for mode in ("fp_only", "v10_prior", "truth_pop0"):
            for m_i, mol in enumerate(pkeys):
                g = mol_groups.get(mol)
                if g is None:
                    continue
                p_sc = ca * g["ab_p"] + cf * g["f0_p"] + cd * g["d_p"]
                ok = np.isfinite(p_sc) & np.isfinite(g["ab_f"]) & np.isfinite(g["f0_f"])
                if not ok.any():
                    continue
                nok = int(ok.sum())
                sc1 = np.where(ok, p_sc, -np.inf)
                short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-sc1, 4999)[:5000]
                pri = g["prior_v10"].copy()
                if mode == "truth_pop0":
                    pri[g["is_truth"]] = 0.0
                if mode != "fp_only":
                    ku = min(200, nok)
                    u = np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku]
                    short = np.union1d(short, u)
                f_sc = ca * g["ab_f"][short] + cf * g["f0_f"][short] + cd * g["d_f"][short]
                f_ok = np.isfinite(f_sc)
                short = short[f_ok]
                f_sc = f_sc[f_ok]
                if not len(short):
                    continue
                zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
                sc = zf if mode == "fp_only" else (zf + 0.15 * pri[short])
                # Visit top 150 by sc and top 20 by f_sc (for fz_top)
                for order_arr, lim in ((np.argsort(-sc, kind="stable"), 150), (np.argsort(-f_sc, kind="stable"), 20)):
                    for j in order_arr[:lim]:
                        loc = int(short[j])
                        cr = int(g["cand_row"][loc])
                        if cr not in id_map:
                            missing_crows[cr] = int(g["tier_row"][loc])

    print(f"  Computing exact chem.score_key for {len(missing_crows):,} newly visited candidate rows...", flush=True)
    if missing_crows:
        mc_items = list(missing_crows.items())
        tr_list = [tr for _, tr in mc_items]
        chunks = [tr_list[i:i + 500] for i in range(0, len(tr_list), 500)]
        ctx = mp.get_context("fork")
        with ctx.Pool(12, initializer=_worker_init) as pool:
            res_chunks = pool.map(_compute_missing_identities, chunks)
        flat_sks = [sk for ch in res_chunks for sk in ch]
        for (cr, _), sk in zip(mc_items, flat_sks):
            in_rp = (sk in pool_keys_replay) if sk else False
            id_map[cr] = (sk, in_rp)

    # Helper to evaluate one arm & mode across all 250 molecules
    def eval_arm_mode(arm, mode):
        ca, cf, cd = arm["c_ab"], arm["c_f0"], arm["c_d"]
        rr25 = np.zeros(len(pkeys), dtype=np.float64)
        top1 = np.zeros(len(pkeys), dtype=np.float64)
        top5 = np.zeros(len(pkeys), dtype=np.float64)
        rec25 = np.zeros(len(pkeys), dtype=np.float64)
        rec100 = np.zeros(len(pkeys), dtype=np.float64)
        shortlisted = np.zeros(len(pkeys), dtype=np.float64)
        lists_A = {}   # truth excluded from PubChem (truth stays in pool)
        lists_B = {}   # truth allowed in PubChem (dbdrop)
        gate_rows = []

        for m_i, mol in enumerate(pkeys):
            g = mol_groups.get(mol)
            if g is None:
                lists_A[mol] = None
                lists_B[mol] = None
                continue
            p_sc = ca * g["ab_p"] + cf * g["f0_p"] + cd * g["d_p"]
            ok = np.isfinite(p_sc) & np.isfinite(g["ab_f"]) & np.isfinite(g["f0_f"])
            if not ok.any():
                lists_A[mol] = None
                lists_B[mol] = None
                continue
            nok = int(ok.sum())
            sc1 = np.where(ok, p_sc, -np.inf)
            short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-sc1, 4999)[:5000]
            pri = g["prior_v10"].copy()
            if mode == "truth_pop0":
                pri[g["is_truth"]] = 0.0
            if mode != "fp_only":
                ku = min(200, nok)
                u = np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku]
                short = np.union1d(short, u)
            f_sc = ca * g["ab_f"][short] + cf * g["f0_f"][short] + cd * g["d_f"][short]
            f_ok = np.isfinite(f_sc)
            short = short[f_ok]
            f_sc = f_sc[f_ok]
            if not len(short):
                lists_A[mol] = None
                lists_B[mol] = None
                continue

            if g["is_truth"][short].any():
                shortlisted[m_i] = 1.0

            zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
            sc = zf if mode == "fp_only" else (zf + 0.15 * pri[short])
            order = np.argsort(-sc, kind="stable")
            f_order = np.argsort(-f_sc, kind="stable")

            # Compute exact pool best_fz (incl truth and excl truth)
            F = pool_win_F[m_i]
            z_arm = (ca * Z_AB[m_i] + cf * Z_F0[m_i] + cd * Z_D[m_i]).astype(np.float32)
            if len(F):
                pfz = F @ z_arm
                bp_incl = float(pfz.max())
                ex_m = ~pool_win_is_truth[m_i]
                bp_excl = float(pfz[ex_m].max()) if ex_m.any() else float("nan")
            else:
                bp_incl = float("nan")
                bp_excl = float("nan")

            # Helper to extract ranked list & fz_top for tag B (replay: truth NOT excluded) and tag A (truth excluded as in-pool)
            def extract(exclude_truth: bool, max_k: int = 100):
                seen = set()
                lst, top_sc, top_pop = [], None, 0.0
                truth_rank = 0
                for j in order:
                    loc = int(short[j])
                    cr = int(g["cand_row"][loc])
                    info = id_map.get(cr)
                    if info is not None:
                        sk, in_rp = info
                    else:
                        sk = g["sk_raw"][loc] or g["conn"][loc]
                        in_rp = bool(g["in_pool_raw"][loc] and not g["is_truth"][loc])
                    if not sk or sk in seen:
                        continue
                    seen.add(sk)
                    is_t = bool(g["is_truth"][loc] or sk == mol)
                    if in_rp:
                        continue
                    if exclude_truth and (sk in pool_keys_all):
                        continue
                    if top_sc is None:
                        top_sc = float(sc[j])
                        top_pop = float(pri[loc])
                    lst.append(mol if is_t else sk)
                    if is_t and truth_rank == 0:
                        truth_rank = len(lst)
                    if len(lst) >= max_k:
                        break
                fz_top = None
                for j in f_order:
                    loc = int(short[j])
                    cr = int(g["cand_row"][loc])
                    info = id_map.get(cr)
                    if info is not None:
                        sk, in_rp = info
                    else:
                        sk = g["sk_raw"][loc] or g["conn"][loc]
                        in_rp = bool(g["in_pool_raw"][loc] and not g["is_truth"][loc])
                    if not sk or in_rp:
                        continue
                    if exclude_truth and (sk in pool_keys_all):
                        continue
                    fz_top = float(f_sc[j])
                    break
                return lst, fz_top, top_sc, top_pop, truth_rank

            lstB, fztB, tscB, tpopB, trB = extract(exclude_truth=False, max_k=100)
            lists_B[mol] = (lstB[:25], fztB, tscB, tpopB, bp_excl)
            if mode == "v10_prior":
                lstA, fztA, tscA, tpopA, _ = extract(exclude_truth=True, max_k=25)
                lists_A[mol] = (lstA[:25], fztA, tscA, tpopA, bp_incl)
                relB = (fztB - bp_excl) if (fztB is not None and np.isfinite(bp_excl)) else np.nan
                relA = (fztA - bp_incl) if (fztA is not None and np.isfinite(bp_incl)) else np.nan
                gate_rows.append(dict(
                    mol=mol, relA=relA, relB=relB, SA=tscA, SB=tscB, popA=tpopA, popB=tpopB,
                    B_top1_truth=int(trB == 1),
                ))

            if 1 <= trB <= 25:
                rr25[m_i] = 1.0 / trB
                rec25[m_i] = 1.0
            if trB == 1:
                top1[m_i] = 1.0
            if 1 <= trB <= 5:
                top5[m_i] = 1.0
            if 1 <= trB <= 100:
                rec100[m_i] = 1.0

        return dict(
            rr25=rr25, top1=top1, top5=top5, rec25=rec25, rec100=rec100, shortlisted=shortlisted,
            lists_A=lists_A, lists_B=lists_B, gate_rows=gate_rows,
        )

    rng = np.random.default_rng(20261019)
    boot = rng.integers(0, len(pkeys), size=(20000, len(pkeys)))
    pol_arr = np.array(pols)

    results = {}
    for mode in ("fp_only", "v10_prior", "truth_pop0"):
        results[mode] = {}
        for arm in arms:
            results[mode][arm["name"]] = eval_arm_mode(arm, mode)

    # First verify bit-exactness vs PANEL_REPLAY_PUBLIC.json!
    print("\n=== PARITY VERIFICATION VS OFFICIAL PANEL_REPLAY_PUBLIC.json (N=250) ===")
    for nm, ref_fp, ref_v10 in [
        ("AB_only (PANEL w=0.0)", 0.5119767, 0.9615714),
        ("PANEL_w0.333 (2/3 AB + 1/3 F0)", 0.5145327, 0.9648000),
        ("F0_only (PANEL w=1.0)", 0.2881598, 0.9114684),
    ]:
        got_fp = results["fp_only"][nm]["rr25"].mean()
        got_v10 = results["v10_prior"][nm]["rr25"].mean()
        print(f"  {nm:<34s} | fp_only: got={got_fp:.6f} ref={ref_fp:.6f} (diff={got_fp-ref_fp:+.6f}) | v10: got={got_v10:.6f} ref={ref_v10:.6f} (diff={got_v10-ref_v10:+.6f})")

    report = {"n": len(pkeys), "polarity_counts": pd.Series(pols).value_counts().to_dict(), "modes": {}}
    base_name = "Prod_S16c2 (AB + 0.5*F0)"

    for mode in ("fp_only", "v10_prior", "truth_pop0"):
        print(f"\n=== FULL-WINDOW (1.94M rows, N=250) RESULTS: mode={mode} (vs {base_name}) ===")
        b_rr = results[mode][base_name]["rr25"]
        mode_rep = []
        for arm in arms:
            nm = arm["name"]
            r = results[mode][nm]
            rr = r["rr25"]
            d = rr - b_rr
            bd = d[boot].mean(1)
            ci = [float(np.quantile(bd, 0.025)), float(np.quantile(bd, 0.975))]
            p_gt0 = float((bd > 0).mean())
            w = int((d > 1e-12).sum())
            l = int((d < -1e-12).sum())

            # Polarity breakdown
            pol_d = {}
            for p_str in ("pos_only", "neg_only", "dual"):
                pm = (pol_arr == p_str)
                pol_d[p_str] = dict(
                    n=int(pm.sum()),
                    mrr25=float(rr[pm].mean()),
                    delta=float(d[pm].mean()),
                    w=int((d[pm] > 1e-12).sum()),
                    l=int((d[pm] < -1e-12).sum()),
                )

            rec = dict(
                name=nm,
                mrr25=float(rr.mean()),
                top1=float(r["top1"].mean()),
                top5=float(r["top5"].mean()),
                rec25=float(r["rec25"].mean()),
                rec100=float(r["rec100"].mean()),
                shortlisted=float(r["shortlisted"].mean()),
                delta_mrr=float(d.mean()),
                ci95=ci,
                p_gt0=p_gt0,
                wins=w,
                losses=l,
                polarity=pol_d,
            )
            mode_rep.append(rec)
            print(
                f"  {nm:<44s} MRR={rec['mrr25']:.4f} ({rec['delta_mrr']:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] P>0={p_gt0:.3f} W/L={w}/{l}) "
                f"| R@1={rec['top1']:.3f} R@25={rec['rec25']:.3f} R@100={rec['rec100']:.3f} short={rec['shortlisted']:.3f}"
            )
            if "Prod +" in nm or nm == "DreamsFP_D_only":
                print(
                    f"      polarity Δ: pos_only(102)={pol_d['pos_only']['delta']:+.4f} ({pol_d['pos_only']['w']}/{pol_d['pos_only']['l']}) | "
                    f"neg_only(18)={pol_d['neg_only']['delta']:+.4f} ({pol_d['neg_only']['w']}/{pol_d['neg_only']['l']}) | "
                    f"dual(130)={pol_d['dual']['delta']:+.4f} ({pol_d['dual']['w']}/{pol_d['dual']['l']})"
                )
        report["modes"][mode] = mode_rep

    # [5/5] Exact Gate & End-to-End Merge Replay (main_candidates.parquet: lib / nospec / dbdrop)
    print("\n[5/5] Exact End-to-End Merge & Gate Calibration Replay (main_candidates.parquet)...", flush=True)
    mc = pd.read_parquet(f"{BENCH}/main_candidates.parquet")
    scen_map = {
        "lib": "reference_in_other_libraries",
        "nospec": "structure_in_pool_no_reference",
        "dbdrop": "structure_removed_from_pool",
    }

    # Build main top-25 lists per scenario exactly as merge_eval.py (mu=0.15, top60, generated fixed)
    main_lists = {s: {} for s in scen_map}
    main_libmax = {s: {} for s in scen_map}
    for stag, sname in scen_map.items():
        sub_s = mc[mc["scenario"] == sname]
        for mol, g in sub_s.groupby("molecule", sort=False, observed=True):
            g = g.sort_values("rank", kind="stable")
            # unique candidate_key top 60
            g = g.drop_duplicates("candidate_key", keep="first").head(60)
            s = g["ranker_score"].values.astype(np.float64)
            z = (s - s.mean()) / (s.std() + 1e-9)
            isg = (g["pool_row"].values < 0)
            pop = g["popularity"].values.astype(np.float64)
            f = z + 0.15 * np.where(isg, 0.0, pop)
            o = np.empty(len(g), np.int64)
            pi = np.where(~isg)[0]
            o[isg] = np.where(isg)[0]
            o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
            ks = g["candidate_key"].astype(str).values
            main_lists[stag][str(mol)] = [ks[i] for i in o][:25]
            main_libmax[stag][str(mol)] = float(g["lib_max"].iloc[0])

    def merge_lists(base, pc, slots, n=25):
        bk = set(base)
        pcs = [x for x in pc if x not in bk]
        out, bi, pj = [], 0, 0
        for pos in range(1, n + 1):
            if pos in slots and pj < len(pcs):
                out.append(pcs[pj]); pj += 1
            elif bi < len(base):
                out.append(base[bi]); bi += 1
            elif pj < len(pcs):
                out.append(pcs[pj]); pj += 1
        return out

    def rr_of(lst, key):
        for j, x in enumerate(lst[:25]):
            if x == key:
                return 1.0 / (j + 1)
        return 0.0

    # Production gate rule: promote if S>6 and pop>=5; else AGG([2,4,6,8,10]) if (S>5 or rel>600) else GENTLE([4,8,12,16,20])
    AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    LIB_TAU, REL_TH = 0.9, 600.0

    merge_rep = []
    for arm in arms:
        nm = arm["name"]
        if nm not in (
            "Prod_S16c2 (AB + 0.5*F0)",
            "Prod + 0.25*D (norm-matched)",
            "Prod + 0.50*D [4m eq MB] (norm-matched)",
            "Prod + 0.75*D (norm-matched)",
            "Prod + 1.00*D [1:1 FPNet:D] (norm-matched)",
            "Prod + 0.50*D [4m eq MB RAW 1.5x]",
        ):
            continue
        r = results["v10_prior"][nm]
        gd = pd.DataFrame(r["gate_rows"])
        scen_res = {}
        for stag in ("lib", "nospec", "dbdrop"):
            rrs = []
            n_prom, n_agg = 0, 0
            for mol in pkeys:
                base = main_lists[stag].get(mol, [])
                libm = main_libmax[stag].get(mol, 0.0)
                rec = r["lists_B"][mol] if stag == "dbdrop" else r["lists_A"][mol]
                if rec is None or not rec[0] or libm >= LIB_TAU:
                    fin = base
                else:
                    lst, fzt, tsc, tpop, bp = rec
                    rel = (fzt - bp) if (fzt is not None and np.isfinite(bp)) else 1e9
                    if tsc is not None and tsc > 6.0 and tpop >= 5.0:
                        n_prom += 1
                        usual = merge_lists(base, lst, AGG if rel > REL_TH else GENTLE)
                        fin = ([lst[0]] + [x for x in usual if x != lst[0]])[:25]
                    else:
                        slots = AGG if ((tsc is not None and tsc > 5.0) or rel > REL_TH) else GENTLE
                        if slots is AGG:
                            n_agg += 1
                        fin = merge_lists(base, lst, slots)
                rrs.append(rr_of(fin, mol))
            scen_res[stag] = dict(mrr25=float(np.mean(rrs)), n_prom=n_prom, n_agg=n_agg)

        relB_q = np.nanquantile(gd["relB"], [0.5, 0.9]).tolist()
        SB_q = np.nanquantile(gd["SB"], [0.5, 0.9]).tolist()
        SA_gt6 = int(((gd["SA"] > 6.0) & (gd["popA"] >= 5.0)).sum())
        SB_gt6 = int(((gd["SB"] > 6.0) & (gd["popB"] >= 5.0)).sum())
        SB_gt6_ok = int(((gd["SB"] > 6.0) & (gd["popB"] >= 5.0) & (gd["B_top1_truth"] == 1)).sum())
        rec_m = dict(
            name=nm, scale=arm["scale"], scen=scen_res,
            relB_q50_90=relB_q, SB_q50_90=SB_q,
            SA_prom_false=SA_gt6, SB_prom=SB_gt6, SB_prom_correct=SB_gt6_ok,
        )
        merge_rep.append(rec_m)
        print(
            f"  {nm:<44s} | lib={scen_res['lib']['mrr25']:.4f}(p={scen_res['lib']['n_prom']}) "
            f"| nospec={scen_res['nospec']['mrr25']:.4f}(p={scen_res['nospec']['n_prom']}) "
            f"| dbdrop={scen_res['dbdrop']['mrr25']:.4f}(p={scen_res['dbdrop']['n_prom']},ok={SB_gt6_ok}) "
            f"| relB_q50/90={relB_q[0]:.0f}/{relB_q[1]:.0f} SA_false={SA_gt6}"
        )

    report["merge_gate_replay"] = merge_rep
    out_json = f"{OUT_DIR}/np250_fullwindow_report.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nDONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
