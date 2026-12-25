"""Full-Window (1,939,476 rows, all 250 molecules) Verification of DreamsFP-D2 (dreamsfp_d2.pt)
+ D1+D2 Diversity + Exact S16c2 Production Gate + S16b Dual-FIORA + NX_fold0 (Global & Same-Formula) on NP250!

Zero approximation:
  - Pass 1: exact ECFP4 partial score (d2_partial) on ALL 1,939,476 rows.
  - Pass 2: exact 10,226-bit full f.z (d2_full) on the union of top-5000 pass-1 shortlists across ALL arms
            + top-200 prior_v10 + all truth rows; verifies exact parity of ab_partial, ab_full, f0_full.
  - Evaluates raw & norm-matched arms on:
      (1) fp_only (pure MS2)
      (2) v10_prior (S16c2 production z + 0.15 * prior_v10)
      (3) truth_pop0 (novel undocumented NP stress test)
      (4) Polarity strata (pos_only / neg_only / dual)
      (5) Exact S16c2 production gate ((S>6 & pop>=5) OR cand_rel>150.0) on lib / nospec / dbdrop (v10 & truth_pop0)
      (6) Top-100 Complementarity with S16b Dual-FIORA AND NX_fold0 (global + same-formula)!
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
BENCH = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
PC_DIR = DS_ROOT / "dmitriigluzdov-casmi26-pubchem-popularity-prior"
NX_F0_PT = ROOT / "experiments/public-intel/nx/nx_fold0_final.pt"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4CODE))

_G = {}


def _worker_init():
    from casmi import chem
    r = chem._rdkit()
    _G["chem"] = chem
    _G["Chem"] = r["Chem"]
    _G["ecfp4"] = r["gen"].GetMorganGenerator(radius=2, fpSize=4096)
    _G["off"] = np.load(PC_DIR / "pc_off.npy", mmap_mode="r")
    _G["buf"] = np.load(PC_DIR / "pc_smiles.npy", mmap_mode="r")


def _get_smi(tier_row: int) -> str:
    off, buf = _G["off"], _G["buf"]
    return bytes(buf[int(off[tier_row]) : int(off[tier_row + 1])]).decode("ascii")


def _score_molecule(task):
    mol_idx, mol, tier_rows, ab_part, f0_part, d1_part, ab_full_ref, f0_full_ref, prior_v10, is_truth = task
    Chem = _G["Chem"]
    gen = _G["ecfp4"]
    chem = _G["chem"]
    bits = _G["bits"]
    sel_e = _G["sel_e"]
    raw_e = _G["raw_e"]

    z_ab = _G["Z_AB"][mol_idx]
    z_f0 = _G["Z_F0"][mol_idx]
    z_d2 = _G["Z_D2"][mol_idx]
    z_d2_e = z_d2[sel_e].astype(np.float32)
    z_ab_e = z_ab[sel_e].astype(np.float32)

    n = len(tier_rows)
    d2_part = np.full(n, np.nan, dtype=np.float32)
    ab_chk = np.full(n, np.nan, dtype=np.float32)
    smis = [None] * n
    for i in range(n):
        s = _get_smi(int(tier_rows[i]))
        smis[i] = s
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        ev = gen.GetFingerprintAsNumPy(m)[raw_e].astype(np.float32)
        d2_part[i] = float(ev @ z_d2_e)
        if i < 24:
            ab_chk[i] = float(ev @ z_ab_e)

    chk_m = np.isfinite(ab_chk) & np.isfinite(ab_part)
    part_mad = float(np.abs(ab_chk[chk_m] - ab_part[chk_m]).max()) if chk_m.any() else 0.0

    ok = np.isfinite(d2_part) & np.isfinite(ab_part) & np.isfinite(f0_part) & np.isfinite(d1_part)
    nok = int(ok.sum())
    if nok == 0:
        return mol_idx, d2_part, np.zeros(0, np.int64), np.zeros(0, np.float32), part_mad, 0.0, 0.0

    def topk_idx(arr, k):
        a = np.where(ok, arr, -np.inf)
        if k >= nok:
            return np.where(ok)[0]
        return np.argpartition(-a, k - 1)[:k]

    prod_p = ab_part + 0.5 * f0_part
    arms_p = [
        prod_p,
        prod_p + 0.25 * d2_part,
        prod_p + 0.50 * d2_part,
        prod_p + 0.75 * d2_part,
        prod_p + 1.00 * d2_part,
        prod_p + 1.50 * d2_part,
        prod_p + 2.00 * d2_part,
        d2_part,
        prod_p + 0.25 * d1_part + 0.25 * d2_part,
        prod_p + 0.50 * d1_part + 0.50 * d2_part,
        prod_p + 0.25 * d1_part + 0.75 * d2_part,
    ]
    union_sets = [topk_idx(a, 5000) for a in arms_p]
    union_sets.append(topk_idx(prior_v10, 200))
    truth_idx = np.where(is_truth & ok)[0]
    if len(truth_idx):
        union_sets.append(truth_idx)
    short_local = np.unique(np.concatenate(union_sets))

    d2_full_short = np.full(len(short_local), np.nan, dtype=np.float32)
    ab_chk_f, f0_chk_f = [], []
    for k_i, loc in enumerate(short_local):
        fp = chem.raw_fingerprint(smis[int(loc)])
        if fp is None:
            continue
        fb = fp[bits].astype(np.float32)
        d2_full_short[k_i] = float(fb @ z_d2)
        if k_i < 16 and np.isfinite(ab_full_ref[loc]):
            ab_chk_f.append(abs(float(fb @ z_ab) - float(ab_full_ref[loc])))
            f0_chk_f.append(abs(float(fb @ z_f0) - float(f0_full_ref[loc])))

    return (
        mol_idx, d2_part, short_local.astype(np.int64), d2_full_short,
        part_mad, float(max(ab_chk_f)) if ab_chk_f else 0.0, float(max(f0_chk_f)) if f0_chk_f else 0.0,
    )


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    from casmi import chem, fpnet6 as fpnet

    print("[1/5] Loading panel250 D2/NX logits, D1 scores, and benchmark tables...", flush=True)
    l_ref = np.load(BENCH / "panel_logits.npz", allow_pickle=True)
    pkeys = [str(k) for k in l_ref["keys"]]
    Z_AB = l_ref["ab"].astype(np.float32)
    Z_F0 = l_ref["fold0"].astype(np.float32)

    l_d1 = np.load(OUT_DIR / "panel250_logits_AB_F0_D.npz", allow_pickle=True)
    assert list(l_d1["keys"]) == pkeys
    pols = [str(p) for p in l_d1["pols"]]
    Z_D1 = l_d1["Z_D"].astype(np.float32)

    l_d2 = np.load(OUT_DIR / "panel250_logits_D2_NX.npz", allow_pickle=True)
    assert list(l_d2["keys"]) == pkeys
    Z_D2 = l_d2["Z_D2"].astype(np.float32)
    E_NX_grp = l_d2["E_NX_grp"].astype(np.float32)
    grp_mol_idx = l_d2["grp_mol_idx"].astype(np.int32)

    panel = pd.read_parquet(BENCH / "panel.parquet").set_index("molecule").loc[pkeys].reset_index()
    cand = pd.read_parquet(BENCH / "pubchem_candidates.parquet", columns=["molecule", "tier_row", "connectivity", "scorer_key", "is_truth", "in_pool"])
    pfs = pd.read_parquet(BENCH / "panel_fpnet_scores.parquet", columns=["molecule", "tier_row", "candidate_row", "ab_full", "fold0_full", "ab_partial", "fold0_partial"])
    sig = pd.read_parquet(BENCH / "pubchem_signals.parquet", columns=["molecule", "tier_row", "candidate_row", "prior_v10", "pop", "same_formula"])
    assert len(cand) == len(pfs) == len(sig)
    assert np.array_equal(cand["tier_row"].values, pfs["tier_row"].values)

    d1_npz = np.load(OUT_DIR / "np250_fullwindow_dreamsfp_scores.npz")
    d1_part_all = d1_npz["d_partial"]
    d1_full_all = d1_npz["d_full"]

    mi = pd.concat([
        pd.read_parquet(BENCH / "panel_metric_identities.parquet"),
        pd.read_parquet(BENCH / "lotus_replay_identity_additions.parquet"),
    ], ignore_index=True)
    id_map = dict(zip(mi["candidate_row"].values.tolist(), zip(mi["scorer_key"].values.tolist(), mi["in_replay_pool"].values.tolist())))

    pool_meta = pd.read_parquet(POOL_DIR / "pool_meta.parquet", columns=["key", "mass"])
    pool_keys_all = set(pool_meta["key"].values.tolist())
    pmass = pool_meta["mass"].values.astype(np.float64)
    pkeys_pool = pool_meta["key"].values.astype(str)
    pfp = np.load(POOL_DIR / "pool_fp.npy", mmap_mode="r")
    bits = np.load(POOL_DIR / "fp_bits.npy")
    nbits = len(bits)
    sel_e = np.where(bits < 4096)[0]
    raw_e = bits[sel_e]

    # Group contiguous slices
    mol_to_idx = {m: i for i, m in enumerate(pkeys)}
    slices = {}
    for m, g in cand.groupby("molecule", sort=False, observed=True):
        idx = g.index.values
        s0, s1 = int(idx[0]), int(idx[-1]) + 1
        assert len(idx) == (s1 - s0)
        slices[str(m)] = (s0, s1)

    d2_cache = OUT_DIR / "np250_fullwindow_d2_scores.npz"
    if d2_cache.exists():
        print(f"[2/5] Loading cached D2 scores from {d2_cache}...", flush=True)
        d2_npz = np.load(d2_cache)
        d2_part_all, d2_full_all = d2_npz["d2_partial"], d2_npz["d2_full"]
    else:
        print("[2/5] Computing exact full-window D2 partial (1.94M rows) + full (union shortlist) on 12 cores...", flush=True)
        _G["bits"], _G["sel_e"], _G["raw_e"] = bits, sel_e, raw_e
        _G["Z_AB"], _G["Z_F0"], _G["Z_D2"] = Z_AB, Z_F0, Z_D2
        tasks = []
        for m, (s0, s1) in slices.items():
            tasks.append((
                mol_to_idx[m], m,
                cand["tier_row"].values[s0:s1],
                pfs["ab_partial"].values[s0:s1],
                pfs["fold0_partial"].values[s0:s1],
                d1_part_all[s0:s1],
                pfs["ab_full"].values[s0:s1],
                pfs["fold0_full"].values[s0:s1],
                sig["prior_v10"].values[s0:s1],
                cand["is_truth"].values[s0:s1],
            ))
        d2_part_all = np.full(len(cand), np.nan, dtype=np.float32)
        d2_full_all = np.full(len(cand), np.nan, dtype=np.float32)
        max_pm, max_am, max_fm, n_sh = 0.0, 0.0, 0.0, 0
        t1 = time.time()
        with mp.get_context("fork").Pool(12, initializer=_worker_init) as pool:
            for k_done, res in enumerate(pool.imap_unordered(_score_molecule, tasks, chunksize=2)):
                mi_i, dp, sloc, df_s, pm, am, fm = res
                s0, s1 = slices[pkeys[mi_i]]
                d2_part_all[s0:s1] = dp
                if len(sloc):
                    d2_full_all[s0 + sloc] = df_s
                    n_sh += len(sloc)
                max_pm, max_am, max_fm = max(max_pm, pm), max(max_am, am), max(max_fm, fm)
                if (k_done + 1) % 50 == 0 or (k_done + 1) == len(tasks):
                    print(f"  Scored {k_done+1}/{len(tasks)} mols ({n_sh:,} full rows) in {time.time()-t1:.1f}s | max_mad part={max_pm:.4f} ab={max_am:.4f} f0={max_fm:.4f}", flush=True)
        np.savez_compressed(d2_cache, d2_partial=d2_part_all, d2_full=d2_full_all)
        print(f"  Saved {d2_cache} ({d2_cache.stat().st_size/1e6:.1f} MB)", flush=True)

    # [3/5] Evaluate Full-Window PubChem Ranking (fp_only, v10_prior, truth_pop0 + polarity strata)
    print("\n[3/5] Full-Window 1.94M-Row Evaluation (fp_only, v10_prior, truth_pop0, polarity)...", flush=True)
    prod_norm = float(np.median(np.linalg.norm(Z_AB + 0.5 * Z_F0, axis=1)))

    # Define arms: (name, c_ab, c_f0, c_d1, c_d2, norm_match)
    arm_specs = [
        ("Prod_S16c2 (AB+0.5F0)",        1.0, 0.5, 0.0,  0.0,  False),
        ("Prod + 0.50*D1",               1.0, 0.5, 0.50, 0.0,  True),
        ("Prod + 0.25*D2",               1.0, 0.5, 0.0,  0.25, True),
        ("Prod + 0.50*D2 [4m eq]",       1.0, 0.5, 0.0,  0.50, True),
        ("Prod + 0.75*D2",               1.0, 0.5, 0.0,  0.75, True),
        ("Prod + 1.00*D2",               1.0, 0.5, 0.0,  1.00, True),
        ("Prod + 1.50*D2",               1.0, 0.5, 0.0,  1.50, True),
        ("Prod + 2.00*D2",               1.0, 0.5, 0.0,  2.00, True),
        ("D2_only",                      0.0, 0.0, 0.0,  1.00, True),
        ("Prod + 0.25*D1 + 0.25*D2",     1.0, 0.5, 0.25, 0.25, True),
        ("Prod + 0.50*D1 + 0.50*D2",     1.0, 0.5, 0.50, 0.50, True),
        ("Prod + 0.25*D1 + 0.75*D2",     1.0, 0.5, 0.25, 0.75, True),
    ]
    arms = []
    for nm, ca, cf, cd1, cd2, mn in arm_specs:
        za = ca * Z_AB + cf * Z_F0 + cd1 * Z_D1 + cd2 * Z_D2
        sc = (prod_norm / float(np.median(np.linalg.norm(za, axis=1)))) if mn else 1.0
        arms.append((nm, ca * sc, cf * sc, cd1 * sc, cd2 * sc))

    rng = np.random.default_rng(20261206)
    boot = rng.integers(0, len(pkeys), size=(10000, len(pkeys)))
    pol_arr = np.array(pols)
    ab_p_all, f0_p_all = pfs["ab_partial"].values, pfs["fold0_partial"].values
    ab_f_all, f0_f_all = pfs["ab_full"].values, pfs["fold0_full"].values
    pri_all = sig["prior_v10"].values.astype(np.float64)
    crows_all = pfs["candidate_row"].values
    is_t_all = cand["is_truth"].values.astype(bool)
    in_p_all = cand["in_pool"].values.astype(bool)
    conn_all = cand["connectivity"].astype(str).values
    sk_all = cand["scorer_key"].fillna("").astype(str).values

    # Also build exact pool_win_F for gate eval
    pool_win_F, pool_win_is_t = [], []
    for i, row in enumerate(panel.itertuples()):
        target = float(row.measured_neutral_mass)
        tol = target * 10e-6
        a, b = int(np.searchsorted(pmass, target - tol, "left")), int(np.searchsorted(pmass, target + tol, "right"))
        if b <= a:
            tol = target * 30e-6
            a, b = int(np.searchsorted(pmass, target - tol, "left")), int(np.searchsorted(pmass, target + tol, "right"))
        if b > a:
            pool_win_F.append(np.unpackbits(np.asarray(pfp[a:b]), axis=1)[:, :nbits].astype(np.float32))
            pool_win_is_t.append(pkeys_pool[a:b] == pkeys[i])
        else:
            pool_win_F.append(np.zeros((0, nbits), np.float32))
            pool_win_is_t.append(np.zeros(0, bool))

    # Load main_candidates for exact S16c2 production gate replay
    mc = pd.read_parquet(BENCH / "main_candidates.parquet")
    scen_map = {"lib": "reference_in_other_libraries", "nospec": "structure_in_pool_no_reference", "dbdrop": "structure_removed_from_pool"}
    main_lists, main_libmax = {s: {} for s in scen_map}, {s: {} for s in scen_map}
    for stag, sname in scen_map.items():
        for mol, g in mc[mc["scenario"] == sname].groupby("molecule", sort=False, observed=True):
            g = g.sort_values("rank", kind="stable").drop_duplicates("candidate_key", keep="first").head(60)
            s = g["ranker_score"].values.astype(np.float64)
            z = (s - s.mean()) / (s.std() + 1e-9)
            isg = g["pool_row"].values < 0
            f = z + 0.15 * np.where(isg, 0.0, g["popularity"].values.astype(np.float64))
            o = np.empty(len(g), np.int64)
            pi = np.where(~isg)[0]
            o[isg] = np.where(isg)[0]
            o[~isg] = pi[np.argsort(-f[pi], kind="stable")]
            main_lists[stag][str(mol)] = [g["candidate_key"].astype(str).values[i] for i in o][:25]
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

    AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    report = {"fullwindow": {}, "prod_gate": {}, "top100_fiora_nx": {}}

    for mode in ("fp_only", "v10_prior", "truth_pop0"):
        print(f"\n=== FULL-WINDOW PUBCHEM CHANNEL: {mode} (N=250) ===", flush=True)
        mode_res = {}
        base_rr = None
        for nm, ca, cf, cd1, cd2 in arms:
            rr = np.zeros(len(pkeys), np.float64)
            r1 = np.zeros(len(pkeys), bool)
            r25 = np.zeros(len(pkeys), bool)
            for m_i, mol in enumerate(pkeys):
                if mol not in slices:
                    continue
                s0, s1 = slices[mol]
                is_t = is_t_all[s0:s1]
                pri = pri_all[s0:s1].copy()
                if mode == "truth_pop0":
                    pri[is_t] = 0.0
                p_sc = ca * ab_p_all[s0:s1] + cf * f0_p_all[s0:s1] + cd1 * d1_part_all[s0:s1] + cd2 * d2_part_all[s0:s1]
                ok = np.isfinite(p_sc) & np.isfinite(ab_f_all[s0:s1]) & np.isfinite(f0_f_all[s0:s1])
                nok = int(ok.sum())
                if nok == 0:
                    continue
                short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-np.where(ok, p_sc, -np.inf), 4999)[:5000]
                if mode != "fp_only":
                    ku = min(200, nok)
                    short = np.union1d(short, np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku])
                f_sc = ca * ab_f_all[s0:s1][short] + cf * f0_f_all[s0:s1][short] + cd1 * d1_full_all[s0:s1][short] + cd2 * d2_full_all[s0:s1][short]
                f_ok = np.isfinite(f_sc)
                short, f_sc = short[f_ok], f_sc[f_ok]
                zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
                sc = zf if mode == "fp_only" else (zf + 0.15 * pri[short])
                order = np.argsort(-sc, kind="stable")

                crows = crows_all[s0:s1]
                conn = conn_all[s0:s1]
                sk_r = sk_all[s0:s1]
                in_p = in_p_all[s0:s1]
                seen, lst = set(), []
                for j in order:
                    loc = int(short[j])
                    info = id_map.get(int(crows[loc]))
                    sk, in_rp = info if info is not None else (sk_r[loc] or conn[loc], bool(in_p[loc] and not is_t[loc]))
                    if not sk or sk in seen or in_rp:
                        continue
                    seen.add(sk)
                    lst.append(mol if (is_t[loc] or sk == mol) else sk)
                    if len(lst) >= 25:
                        break
                v = rr_of(lst, mol)
                rr[m_i] = v
                r1[m_i] = (v == 1.0)
                r25[m_i] = (v > 0.0)
            if base_rr is None:
                base_rr = rr.copy()
            d = rr - base_rr
            bd = d[boot].mean(1)
            wl = (int((d > 1e-12).sum()), int((d < -1e-12).sum()))
            pol_d = {p: round(float(d[pol_arr == p].mean()), 4) for p in sorted(set(pols))}
            mode_res[nm] = dict(
                mrr25=round(float(rr.mean()), 5), delta=round(float(d.mean()), 5),
                ci95=[round(float(np.quantile(bd, 0.025)), 5), round(float(np.quantile(bd, 0.975)), 5)],
                p_gt0=round(float((bd > 0).mean()), 4), w_l=list(wl),
                r1=round(float(r1.mean()), 4), r25=round(float(r25.mean()), 4),
                pol_delta=pol_d,
            )
            print(
                f"  {nm:<28s} MRR={rr.mean():.4f} (Δ={d.mean():+.4f} [{np.quantile(bd,0.025):+.4f},{np.quantile(bd,0.975):+.4f}] P={float((bd>0).mean()):.3f} W/L={wl[0]}/{wl[1]}) R1={r1.mean():.3f} R25={r25.mean():.3f} pol={pol_d}",
                flush=True,
            )
        report["fullwindow"][mode] = mode_res

    # [4/5] Exact S16c2 Production Gate Replay on Key Arms
    print("\n[4/5] Exact S16c2 Production Gate ((S>6 & pop>=5) OR cand_rel>150.0) Replay...", flush=True)
    gate_arms = [a for a in arms if a[0] in (
        "Prod_S16c2 (AB+0.5F0)", "Prod + 0.50*D1", "Prod + 0.25*D2", "Prod + 0.50*D2 [4m eq]",
        "Prod + 1.00*D2", "Prod + 1.50*D2", "Prod + 0.50*D1 + 0.50*D2", "Prod + 0.25*D1 + 0.75*D2",
    )]
    for pri_mode in ("v10_prior", "truth_pop0"):
        print(f"\n  -- Gate Regime: {pri_mode} --", flush=True)
        gres = {}
        base_g = None
        for nm, ca, cf, cd1, cd2 in gate_arms:
            rr_scen = {s: np.zeros(len(pkeys)) for s in ("lib", "nospec", "dbdrop")}
            prom_cnt = {s: 0 for s in ("lib", "nospec", "dbdrop")}
            prom_ok_db = 0
            for m_i, mol in enumerate(pkeys):
                if mol not in slices:
                    for s in rr_scen:
                        rr_scen[s][m_i] = rr_of(main_lists[s].get(mol, []), mol)
                    continue
                s0, s1 = slices[mol]
                is_t = is_t_all[s0:s1]
                pri = pri_all[s0:s1].copy()
                if pri_mode == "truth_pop0":
                    pri[is_t] = 0.0
                p_sc = ca * ab_p_all[s0:s1] + cf * f0_p_all[s0:s1] + cd1 * d1_part_all[s0:s1] + cd2 * d2_part_all[s0:s1]
                ok = np.isfinite(p_sc) & np.isfinite(ab_f_all[s0:s1]) & np.isfinite(f0_f_all[s0:s1])
                nok = int(ok.sum())
                short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-np.where(ok, p_sc, -np.inf), 4999)[:5000]
                ku = min(200, nok)
                short = np.union1d(short, np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku])
                f_sc = ca * ab_f_all[s0:s1][short] + cf * f0_f_all[s0:s1][short] + cd1 * d1_full_all[s0:s1][short] + cd2 * d2_full_all[s0:s1][short]
                f_ok = np.isfinite(f_sc)
                short, f_sc = short[f_ok], f_sc[f_ok]
                zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
                sc = zf + 0.15 * pri[short]
                order = np.argsort(-sc, kind="stable")
                f_order = np.argsort(-f_sc, kind="stable")

                F = pool_win_F[m_i]
                z_arm = (ca * Z_AB[m_i] + cf * Z_F0[m_i] + cd1 * Z_D1[m_i] + cd2 * Z_D2[m_i]).astype(np.float32)
                if len(F):
                    pfz = F @ z_arm
                    bp_incl = float(pfz.max())
                    ex_m = ~pool_win_is_t[m_i]
                    bp_excl = float(pfz[ex_m].max()) if ex_m.any() else float("nan")
                else:
                    bp_incl, bp_excl = float("nan"), float("nan")

                crows, conn, sk_r, in_p = crows_all[s0:s1], conn_all[s0:s1], sk_all[s0:s1], in_p_all[s0:s1]

                def build_pc(excl_t):
                    seen, lst = set(), []
                    lead_S, lead_pop, lead_raw = None, 0.0, None
                    for j in order:
                        loc = int(short[j])
                        info = id_map.get(int(crows[loc]))
                        sk, in_rp = info if info is not None else (sk_r[loc] or conn[loc], bool(in_p[loc] and not is_t[loc]))
                        if not sk or sk in seen or in_rp or (excl_t and sk in pool_keys_all):
                            continue
                        seen.add(sk)
                        if lead_S is None:
                            lead_S, lead_pop, lead_raw = float(sc[j]), float(pri[loc]), float(f_sc[j])
                        lst.append(mol if (is_t[loc] or sk == mol) else sk)
                        if len(lst) >= 25:
                            break
                    fz_top = None
                    for j in f_order:
                        loc = int(short[j])
                        info = id_map.get(int(crows[loc]))
                        sk, in_rp = info if info is not None else (sk_r[loc] or conn[loc], bool(in_p[loc] and not is_t[loc]))
                        if not sk or in_rp or (excl_t and sk in pool_keys_all):
                            continue
                        fz_top = float(f_sc[j]); break
                    return lst, fz_top, lead_S, lead_pop, lead_raw

                pcA, pcB = build_pc(True), build_pc(False)
                for stag in ("lib", "nospec", "dbdrop"):
                    base = main_lists[stag].get(mol, [])
                    libm = main_libmax[stag].get(mol, 0.0)
                    lst, fzt, lS, lpop, lraw = pcB if stag == "dbdrop" else pcA
                    bp = bp_excl if stag == "dbdrop" else bp_incl
                    if not lst or libm >= 0.9:
                        fin = base
                    else:
                        rel_ch = (fzt - bp) if (fzt is not None and np.isfinite(bp)) else 1e9
                        rel_cand = (lraw - bp) if (lraw is not None and np.isfinite(bp)) else 1e9
                        slots = AGG if rel_ch > 600.0 else GENTLE
                        do_prom = bool((lS is not None and lS > 6.0 and lpop >= 5.0) or rel_cand > 150.0)
                        if do_prom:
                            prom_cnt[stag] += 1
                            if stag == "dbdrop" and lst[0] == mol:
                                prom_ok_db += 1
                            usual = merge_lists(base, lst, slots)
                            fin = ([lst[0]] + [x for x in usual if x != lst[0]])[:25]
                        else:
                            fin = merge_lists(base, lst, slots)
                    rr_scen[stag][m_i] = rr_of(fin, mol)

            if base_g is None:
                base_g = {s: v.copy() for s, v in rr_scen.items()}
            d_db = rr_scen["dbdrop"] - base_g["dbdrop"]
            bd = d_db[boot].mean(1)
            d_ns = rr_scen["nospec"] - base_g["nospec"]
            gres[nm] = dict(
                lib=round(float(rr_scen["lib"].mean()), 5),
                nospec=round(float(rr_scen["nospec"].mean()), 5),
                nospec_delta=round(float(d_ns.mean()), 5),
                dbdrop=round(float(rr_scen["dbdrop"].mean()), 5),
                dbdrop_delta=round(float(d_db.mean()), 5),
                dbdrop_ci95=[round(float(np.quantile(bd, 0.025)), 5), round(float(np.quantile(bd, 0.975)), 5)],
                dbdrop_p_gt0=round(float((bd > 0).mean()), 4),
                prom_cnt=dict(prom_cnt), prom_ok_db=int(prom_ok_db),
            )
            print(
                f"  {nm:<28s} | lib={rr_scen['lib'].mean():.4f}(p={prom_cnt['lib']}) | nospec={rr_scen['nospec'].mean():.4f}(Δ={d_ns.mean():+.4f},p={prom_cnt['nospec']}) | dbdrop={rr_scen['dbdrop'].mean():.4f}(Δ={d_db.mean():+.4f} [{np.quantile(bd,0.025):+.4f},{np.quantile(bd,0.975):+.4f}] P={float((bd>0).mean()):.3f} p={prom_cnt['dbdrop']},ok={prom_ok_db})",
                flush=True,
            )
        report["prod_gate"][pri_mode] = gres

    # [5/5] Complementarity on NP250 Top-100: D2 + S16b Dual-FIORA + NX_fold0 (Global & Same-Formula)!
    print("\n[5/5] Complementarity on NP250 Top-100: D2 + S16b Dual-FIORA + NX_fold0 (Global & Same-Formula)...", flush=True)
    np100 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")

    # Compute exact D2 f.z AND NX_fold0 cosine for every candidate in np100!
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

        def mol(self, b):
            return torch.nn.functional.normalize(self.tower(b).float(), dim=-1)

    ck = torch.load(NX_F0_PT, map_location="cpu", weights_only=False)
    nx_m = NX(ck["nbits"], d=ck["d"], layers=ck["layers"], heads=ck.get("heads", 8), emb=ck["emb"])
    nx_m.load_state_dict(ck["model"])
    nx_m = nx_m.to("cuda").eval()
    dt = fpnet.autocast_dtype("cuda")

    # Build unique smiles FP + formula cache
    uniq_smis = np100["smiles"].astype(str).unique().tolist()
    smi_to_idx = {s: i for i, s in enumerate(uniq_smis)}
    fps_u = np.zeros((len(uniq_smis), nbits), np.float32)
    forms_u = [""] * len(uniq_smis)
    for i, s in enumerate(uniq_smis):
        fp = chem.raw_fingerprint(s)
        if fp is not None:
            fps_u[i] = fp[bits].astype(np.float32)
        p = chem.mol_props(s)
        forms_u[i] = p[0] if p else ""

    # Compute NX mol embeddings in batches on GPU
    mol_emb_u = np.zeros((len(uniq_smis), 512), np.float32)
    with torch.no_grad():
        for s in range(0, len(uniq_smis), 1024):
            b = torch.as_tensor(fps_u[s : s + 1024], device="cuda")
            with torch.autocast("cuda", dtype=dt):
                mol_emb_u[s : s + 1024] = nx_m.mol(b).cpu().numpy()

    # Pre-group E_NX_grp per molecule
    e_by_mol = {}
    for g_i, m_i in enumerate(grp_mol_idx):
        e_by_mol.setdefault(pkeys[int(m_i)], []).append(E_NX_grp[g_i])
    e_by_mol = {k: np.stack(v, 0) for k, v in e_by_mol.items()}

    # Score np100 rows
    d2_sc_100 = np.zeros(len(np100), np.float32)
    nx_sc_100 = np.zeros(len(np100), np.float32)
    forms_100 = np.empty(len(np100), dtype=object)
    for m, g in np100.groupby("molecule_id", sort=False):
        idx = g.index.values
        ui = np.array([smi_to_idx[s] for s in g["smiles"].astype(str).values])
        m_i = mol_to_idx[str(m)]
        d2_sc_100[idx] = fps_u[ui] @ Z_D2[m_i]
        em = e_by_mol[str(m)]  # (G, 512)
        nx_sc_100[idx] = (mol_emb_u[ui] @ em.T).mean(1)
        forms_100[idx] = [forms_u[u] for u in ui]

    np100["dreams_fp_D2"] = d2_sc_100
    np100["nx_f0_cos"] = nx_sc_100
    np100["formula"] = forms_100

    mols100 = sorted(np100["molecule_id"].unique())
    rng2 = np.random.default_rng(20261206)
    bi = rng2.integers(0, len(mols100), size=(10000, len(mols100)))

    for reg in ("PureMS2", "TruthPop0_logsub", "RealPop_logsub"):
        print(f"\n  -- Top-100 Regime: {reg} (N={len(mols100)}) --", flush=True)
        res_m = {}
        configs = [
            ("AB_only",                                     0.0,  0.0,  0.0,  0.0,  "none"),
            ("AB + S16b Dual-FIORA(0.08/0.08)",             0.0,  0.0,  0.08, 0.0,  "none"),
            ("AB + 0.50*D1 + Dual-FIORA",                   0.50, 0.0,  0.08, 0.0,  "none"),
            ("AB + 0.50*D2 (no FIORA)",                     0.0,  0.50, 0.0,  0.0,  "none"),
            ("AB + 0.50*D2 + Dual-FIORA",                   0.0,  0.50, 0.08, 0.0,  "none"),
            ("AB + 1.00*D2 (no FIORA)",                     0.0,  1.00, 0.0,  0.0,  "none"),
            ("AB + 1.00*D2 + Dual-FIORA",                   0.0,  1.00, 0.08, 0.0,  "none"),
            ("AB + 0.50*D1 + 0.50*D2 + Dual-FIORA",         0.50, 0.50, 0.08, 0.0,  "none"),
            ("AB + 1.00*D2 + Dual-FIORA + NX_global(0.25)", 0.0,  1.00, 0.08, 0.25, "global"),
            ("AB + 1.00*D2 + Dual-FIORA + NX_SF_top25(0.25)", 0.0, 1.00, 0.08, 0.25, "sf_top25"),
            ("AB + 1.00*D2 + Dual-FIORA + NX_SF_top25(0.50)", 0.0, 1.00, 0.08, 0.50, "sf_top25"),
            ("AB + Dual-FIORA + NX_SF_top25(0.25)",         0.0,  0.0,  0.08, 0.25, "sf_top25"),
        ]
        for cname, wD1, wD2, wF, wNX, nx_mode in configs:
            rrs = []
            for m, g in np100.groupby("molecule_id", sort=False):
                f_ab = g["fpnet_AB"].values.astype(np.float64)
                f_d1 = g["dreams_fp_D"].values.astype(np.float64)
                f_d2 = g["dreams_fp_D2"].values.astype(np.float64)
                raw = f_ab + wD1 * f_d1 + wD2 * f_d2
                zf = (raw - raw.mean()) / (raw.std() + 1e-9)
                pop = g["log_substances"].values.astype(np.float64) + g["np_flags"].values.astype(np.float64)
                if reg == "PureMS2":
                    s = zf.copy()
                elif reg == "TruthPop0_logsub":
                    p0 = pop.copy()
                    p0[g["is_truth"].values == 1] = 0.0
                    s = zf + 0.15 * p0
                else:
                    s = zf + 0.15 * pop
                if wF > 0:
                    fr = np.nan_to_num(g["fiora_fr_step"].values.astype(np.float64), nan=0.0)
                    cd = np.nan_to_num(g["fiora_cd_step"].values.astype(np.float64), nan=0.0)
                    s = s + (wF / 0.15) * (fr + cd)
                nxv = g["nx_f0_cos"].values.astype(np.float64)
                if nx_mode == "global":
                    znx = (nxv - nxv.mean()) / (nxv.std() + 1e-9)
                    s = s + wNX * znx
                    o = np.argsort(-s, kind="stable")
                elif nx_mode == "sf_top25":
                    o = np.argsort(-s, kind="stable")
                    top25 = o[:25].copy()
                    forms = g["formula"].values[top25]
                    by = {}
                    for pos_i, fo in enumerate(forms):
                        if fo:
                            by.setdefault(fo, []).append(pos_i)
                    new_top25 = top25.copy()
                    for idx_list in by.values():
                        if len(idx_list) < 2:
                            continue
                        idx_arr = np.asarray(idx_list)
                        a = -idx_arr.astype(np.float64)
                        b = nxv[top25[idx_arr]]
                        za = (a - a.mean()) / (a.std() if a.std() > 1e-9 else 1.0)
                        zb = (b - b.mean()) / (b.std() if b.std() > 1e-9 else 1.0)
                        new_top25[idx_arr] = top25[idx_arr[np.argsort(-(za + wNX * zb), kind="stable")]]
                    o[:25] = new_top25
                else:
                    o = np.argsort(-s, kind="stable")
                pos = np.flatnonzero(g["is_truth"].values[o] == 1)
                rrs.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0)
            res_m[cname] = np.array(rrs)

        b0 = res_m["AB + S16b Dual-FIORA(0.08/0.08)"]
        rdict = {}
        for cname, arr in res_m.items():
            d = arr - b0
            bd = d[bi].mean(1)
            rdict[cname] = dict(
                mrr25=round(float(arr.mean()), 5),
                delta_vs_ab_fiora=round(float(d.mean()), 5),
                ci95=[round(float(np.quantile(bd, 0.025)), 5), round(float(np.quantile(bd, 0.975)), 5)],
                p_gt0=round(float((bd > 0).mean()), 4),
            )
            print(f"    {cname:<48s}: MRR={arr.mean():.4f} (vs AB+FIORA: {d.mean():+.4f} [{np.quantile(bd,0.025):+.4f},{np.quantile(bd,0.975):+.4f}] P={float((bd>0).mean()):.3f})", flush=True)
        report["top100_fiora_nx"][reg] = rdict

    out_json = OUT_DIR / "np250_d2_nx_fullwindow_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
