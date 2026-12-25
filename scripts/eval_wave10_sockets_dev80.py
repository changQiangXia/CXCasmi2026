"""Wave-10 Comprehensive Zero-Leakage Socket 1 + Socket 3 Verification (DEV_80 / ONE-SHOT SEALED_20).

Evaluates TWO completely independent, zero-extra-backbone-cost upgrades strictly rebased on S12b (0.526):
  1. Socket 1 (PubChem Channel Full-Window 1.94M + Exact S16c2 Promotion Gate):
     - Norm-matched `Prod + w_d1*D1 + w_d2*D2` in `pc_runner.py`
     - Exact VARIANCE-MATCHED, ZERO-PRIOR-DILUTION `DreamsNX` replacement on Top-100 BEFORE `ICE+GL`:
         zf_loc = sc - pri_term
         dnx_m  = znorm(dnx) * std(zf_loc) + mean(zf_loc)
         zf_b   = znorm((1 - alpha) * zf_loc + alpha * dnx_m) * std(zf_loc) + mean(zf_loc)
         sc_new = zf_b + pri_term
       Guarantees: plugging `dnx = raw_fz` (`vm_ctrl_base`) gives EXACT 0.00000 delta on ALL regimes!
  2. Socket 3 (Post-Merge Class-2 Pool + Merged List Safe Residual on REAL V66AG `main_candidates.parquet`):
     - Tests `D2` + `DreamsNX` using the EXACT SAME cached D2 embeddings (0 ms extra backbone pass!)
     - Evaluates on `lib` (Class 1), `nospec` (Class 2, RealPop & TruthPop0), and `dbdrop` (Class 3, RealPop & TruthPop0)
     - Compares `KEEP1` Ranks 2..10 (`max_disp<=2` exact S12b Wave-7 guard), Ranks 2..15 (`max_disp<=3`),
       Ranks 2..25, AND tests `Allow R1` (strictly empirically, never assumed!).

Supports `--split dev80 | sealed20 | all`. NEVER run `sealed20` until architecture & weights are 100% frozen!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
BENCH = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
V4CODE = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
POOL_DIR = DS_ROOT / "dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
PC_DIR = DS_ROOT / "dmitriigluzdov-casmi26-pubchem-popularity-prior"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4CODE))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_dreams_nx_gates import is_sealed_key, load_dnx_bundle, paired_boot, znorm


def variance_matched_blend(sc: np.ndarray, pri_term: np.ndarray, add_raw: np.ndarray, alpha: float) -> np.ndarray:
    """Replace fraction `alpha` of the MS2 component `zf_loc = sc - pri_term` with `add_raw`,
    preserving EXACT mean and std of `zf_loc` so Var(MS2) / Var(pri_term) is 100.000% unchanged.
    If `add_raw` is an affine transform of `zf_loc`, returns `sc` IDENTICALLY to float precision.
    """
    if alpha <= 0.0 or len(sc) < 2:
        return sc.copy()
    zf_loc = sc - pri_term
    sd_z = float(zf_loc.std())
    if sd_z < 1e-9:
        return sc.copy()
    sd_a = float(add_raw.std())
    if sd_a < 1e-9:
        return sc.copy()
    mu_z = float(zf_loc.mean())
    add_m = (add_raw - float(add_raw.mean())) / sd_a * sd_z + mu_z
    blend = (1.0 - alpha) * zf_loc + alpha * add_m
    sd_b = float(blend.std())
    if sd_b < 1e-9:
        return sc.copy()
    blend = (blend - float(blend.mean())) / sd_b * sd_z + mu_z
    return blend + pri_term


def robust_z(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(vals, dtype=np.float64)
    av = np.isfinite(v)
    z = np.zeros(len(v), dtype=np.float64)
    if int(av.sum()) < 2:
        return z, av
    vf = v[av]
    med = float(np.median(vf))
    mad = float(np.median(np.abs(vf - med)))
    iqr = float(np.percentile(vf, 75) - np.percentile(vf, 25))
    sc = max(1.4826 * mad, 1.349 * iqr, 1e-6)
    z[av] = np.clip((v[av] - med) / sc, -3.0, 3.0)
    return z, av


def bounded_base(base_scores: np.ndarray, ranks_a: np.ndarray) -> np.ndarray:
    if len(base_scores) == len(ranks_a) and np.all(np.isfinite(base_scores)):
        b = np.asarray(base_scores, dtype=np.float64)
        med = float(np.median(b))
        mad = float(np.median(np.abs(b - med)))
        iqr = float(np.percentile(b, 75) - np.percentile(b, 25))
        sc = max(1.4826 * mad, 1.349 * iqr, 0.0)
        if sc > 1e-8:
            return np.clip((b - med) / (3.0 * sc), -1.0, 1.0)
    u = -np.log1p(ranks_a.astype(np.float64))
    sp = float(u.max() - u.min())
    return np.zeros(len(ranks_a)) if sp <= 1e-12 else (2.0 * (u - float(u.min())) / sp - 1.0)


def safe_residual_reorder(
    keys: list[str],
    base_scores: np.ndarray,
    sig1: np.ndarray,
    sig2: np.ndarray | None,
    lib_max: float,
    *,
    keep1: bool = True,
    max_rank: int = 10,
    max_disp: int = 2,
    alpha_grid: tuple[float, ...] = (0.15, 0.075, 0.0375, 0.0),
    guard_tau: float = 0.825,
    require_agree: bool = False,
) -> list[str]:
    n = len(keys)
    start = 1 if keep1 else 0
    end = min(max_rank, n)
    if (not np.isfinite(lib_max)) or lib_max >= guard_tau or (end - start) < 2:
        return list(keys)
    idx_a = np.arange(start, end, dtype=np.int64)
    p0_a = idx_a + 1
    z1, av1 = robust_z(sig1[idx_a])
    if sig2 is not None:
        z2, av2 = robust_z(sig2[idx_a])
        av = av1 & av2
        if int(av.sum()) < 2:
            return list(keys)
        if require_agree:
            ag = av & ((z1 * z2) > 0.0)
            wt = np.where(ag, np.maximum(0.0, 1.0 - np.abs(z1 - z2) / 3.0), 0.0)
        else:
            wt = np.where(av, 1.0, 0.0)
        c_vec = 0.5 * z1 + 0.5 * z2
    else:
        av = av1
        if int(av.sum()) < 2:
            return list(keys)
        wt = np.where(av, 1.0, 0.0)
        c_vec = z1

    sum_w = float(wt.sum())
    if sum_w <= 1e-9:
        return list(keys)
    mu = float(np.sum(wt * c_vec) / sum_w)
    d_vec = np.where(wt > 0.0, wt * (c_vec - mu), 0.0)
    h_vec = d_vec / max(1.0, float(np.max(np.abs(d_vec))))
    b_vec = bounded_base(base_scores[idx_a], p0_a)

    chosen = list(range(len(idx_a)))
    for alpha in alpha_grid:
        if alpha <= 0.0:
            chosen = list(range(len(idx_a)))
            break
        t_vec = (1.0 - alpha) * b_vec + alpha * h_vec
        ord_a = sorted(range(len(idx_a)), key=lambda i: (-float(t_vec[i]), int(p0_a[i])))
        disp = max(abs((new_pos + start + 1) - int(p0_a[old_i])) for new_pos, old_i in enumerate(ord_a))
        if disp <= max_disp:
            chosen = ord_a
            break
    cand_a = [keys[i] for i in idx_a.tolist()]
    return list(keys[:start]) + [cand_a[i] for i in chosen] + list(keys[end:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--split", default="dev80", choices=["dev80", "sealed20", "all"])
    ap.add_argument("--tag", default="w10_s1_ens2")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    t0 = time.time()
    from casmi import chem, dreams_model as dm, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    ckpt_paths = [Path(p) for p in args.ckpt]
    print(f"=== WAVE-10 SOCKET 1 + SOCKET 3 EVAL ({args.tag}, split={args.split}, dev={args.device}) ===", flush=True)

    l_ref = np.load(BENCH / "panel_logits.npz", allow_pickle=True)
    pkeys = [str(k) for k in l_ref["keys"]]
    Z_AB = l_ref["ab"].astype(np.float32)
    Z_F0 = l_ref["fold0"].astype(np.float32)
    l_d1 = np.load(OUT_DIR / "panel250_logits_AB_F0_D.npz", allow_pickle=True)
    Z_D1 = l_d1["Z_D"].astype(np.float32)
    l_d2 = np.load(OUT_DIR / "panel250_logits_D2_NX.npz", allow_pickle=True)
    Z_D2 = l_d2["Z_D2"].astype(np.float32)

    sel_mol_indices = [
        i for i, mol in enumerate(pkeys)
        if not (args.split == "dev80" and is_sealed_key(mol))
        and not (args.split == "sealed20" and not is_sealed_key(mol))
    ]
    print(f"  Evaluating {len(sel_mol_indices)}/{len(pkeys)} molecules (split={args.split})", flush=True)

    # Extract DreamsNX merged-polarity embeddings for all 250 panel molecules
    d2_base, dnx_models = load_dnx_bundle(ckpt_paths, dm, device=args.device)
    tr = pd.read_parquet(
        ROOT / "input/train.parquet",
        columns=["ingest_lib", "normalized_smiles", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    tr_np = tr[tr["ingest_lib"] == "enveda-np-examples"].copy()
    s2k_np = {s: chem.score_key(s) for s in tr_np["normalized_smiles"].unique()}
    tr_np["key"] = tr_np["normalized_smiles"].map(s2k_np)
    tr_by_k = {k: g for k, g in tr_np.groupby("key", sort=False)}

    items_m, mol_idx_m = [], []
    for m_i, mol in enumerate(pkeys):
        g = tr_by_k[mol].head(16)
        specs = []
        for r in g.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64), it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if r.ionization_mode == "positive" else -1, adduct=r.adduct, prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan, ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        for md in (1, -1):
            grp = [s for s in specs if s["mode"] == md]
            if not grp:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in grp])
            prec = float(np.median([s["prec"] for s in grp]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in grp if s["ce"] is not None and not np.isnan(s["ce"])]
            ads = [s["adduct"] for s in grp]
            ad_top = max(set(ads), key=ads.count)
            items_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(chem.adduct_index(ad_top)),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s["ce_n"])) for s in grp), 8), mode=float(md),
            ))
            mol_idx_m.append(m_i)

    eDNX_m = [[] for _ in dnx_models]
    with torch.no_grad():
        for s in range(0, len(items_m), 64):
            inp = fpnet.collate(items_m[s : s + 64], args.device)
            if args.device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, _, emb_base = d2_base(*inp, return_emb=True)
            else:
                _, _, emb_base = d2_base(*inp, return_emb=True)
            for mi, (d2_m, ad, _) in enumerate(dnx_models):
                if d2_m is d2_base:
                    eb = emb_base
                else:
                    if args.device == "cuda":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            _, _, eb = d2_m(*inp, return_emb=True)
                    else:
                        _, _, eb = d2_m(*inp, return_emb=True)
                se, _ = ad.encode_spec(eb)
                eDNX_m[mi].append(se.cpu().numpy())
    eDNX_m = [np.concatenate(l, 0) for l in eDNX_m]
    e_by_mol = [{} for _ in dnx_models]
    for mi in range(len(dnx_models)):
        for gi, m_i in enumerate(mol_idx_m):
            e_by_mol[mi].setdefault(pkeys[int(m_i)], []).append(eDNX_m[mi][gi])
        e_by_mol[mi] = {k: np.stack(v, 0) for k, v in e_by_mol[mi].items()}

    # Load benchmark tables + cached D1/D2 full-window scores
    panel = pd.read_parquet(BENCH / "panel.parquet").set_index("molecule").loc[pkeys].reset_index()
    cand = pd.read_parquet(BENCH / "pubchem_candidates.parquet", columns=["molecule", "tier_row", "connectivity", "scorer_key", "is_truth", "in_pool"])
    pfs = pd.read_parquet(BENCH / "panel_fpnet_scores.parquet", columns=["molecule", "tier_row", "candidate_row", "ab_full", "fold0_full", "ab_partial", "fold0_partial"])
    sig = pd.read_parquet(BENCH / "pubchem_signals.parquet", columns=["molecule", "tier_row", "candidate_row", "prior_v10"])
    d1_npz = np.load(OUT_DIR / "np250_fullwindow_dreamsfp_scores.npz")
    d2_npz = np.load(OUT_DIR / "np250_fullwindow_d2_scores.npz")
    d1_p_all, d1_f_all = d1_npz["d_partial"], d1_npz["d_full"]
    d2_p_all, d2_f_all = d2_npz["d2_partial"], d2_npz["d2_full"]
    ab_p_all, f0_p_all = pfs["ab_partial"].values, pfs["fold0_partial"].values
    ab_f_all, f0_f_all = pfs["ab_full"].values, pfs["fold0_full"].values
    pri_all = sig["prior_v10"].values.astype(np.float64)
    crows_all = pfs["candidate_row"].values
    trows_all = cand["tier_row"].values
    is_t_all = cand["is_truth"].values.astype(bool)
    in_p_all = cand["in_pool"].values.astype(bool)
    conn_all = cand["connectivity"].astype(str).values
    sk_all = cand["scorer_key"].fillna("").astype(str).values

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

    pc_off = np.load(PC_DIR / "pc_off.npy", mmap_mode="r")
    pc_buf = np.load(PC_DIR / "pc_smiles.npy", mmap_mode="r")

    def get_pc_smi(tr_i: int) -> str:
        return bytes(pc_buf[int(pc_off[tr_i]) : int(pc_off[tr_i + 1])]).decode("ascii")

    slices = {}
    for m, g in cand.groupby("molecule", sort=False, observed=True):
        idx = g.index.values
        slices[str(m)] = (int(idx[0]), int(idx[-1]) + 1)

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

    # Load V66AG main_candidates (including base_scores and pool_rows for Socket 3!)
    mc = pd.read_parquet(BENCH / "main_candidates.parquet")
    scen_map = {"lib": "reference_in_other_libraries", "nospec": "structure_in_pool_no_reference", "dbdrop": "structure_removed_from_pool"}
    main_data = {s: {} for s in scen_map}
    needed_pool_rows = set()
    for stag, sname in scen_map.items():
        for mol, g in mc[mc["scenario"] == sname].groupby("molecule", sort=False, observed=True):
            mol_s = str(mol)
            if (args.split == "dev80" and is_sealed_key(mol_s)) or (args.split == "sealed20" and not is_sealed_key(mol_s)):
                continue
            g = g.sort_values("rank", kind="stable").drop_duplicates("candidate_key", keep="first").head(60)
            s = g["ranker_score"].values.astype(np.float64)
            z = (s - s.mean()) / (s.std() + 1e-9)
            isg = g["pool_row"].values < 0
            pop = g["popularity"].values.astype(np.float64)
            f_real = z + 0.15 * np.where(isg, 0.0, pop)
            pop_tp0 = np.where(g["is_truth"].values.astype(bool), 0.0, pop)
            f_tp0 = z + 0.15 * np.where(isg, 0.0, pop_tp0)
            pr_arr = g["pool_row"].values.astype(np.int64)
            ck_arr = g["candidate_key"].astype(str).values
            lm = float(g["lib_max"].iloc[0])

            def order_pack(f_arr):
                o = np.empty(len(g), np.int64)
                pi = np.where(~isg)[0]
                o[isg] = np.where(isg)[0]
                o[~isg] = pi[np.argsort(-f_arr[pi], kind="stable")]
                o = o[:25]
                for pr in pr_arr[o]:
                    if pr >= 0:
                        needed_pool_rows.add(int(pr))
                return dict(keys=[ck_arr[j] for j in o], score=f_arr[o].copy(), prows=pr_arr[o].copy(), lib_max=lm)

            main_data[stag][mol_s] = dict(v10_prior=order_pack(f_real), truth_pop0=order_pack(f_tp0))

    # Build Socket-1 Top-100 shortlists
    prod_norm = float(np.median(np.linalg.norm(Z_AB + 0.5 * Z_F0, axis=1)))
    bank_specs = {
        "Prod": (1.0, 0.5, 0.0, 0.0, False),
        "Prod+0.50D2": (1.0, 0.5, 0.0, 0.50, True),
        "Prod+1.00D2": (1.0, 0.5, 0.0, 1.00, True),
        "Prod+0.25D1+0.75D2": (1.0, 0.5, 0.25, 0.75, True),
        "Prod+0.50D1+0.50D2": (1.0, 0.5, 0.50, 0.50, True),
    }
    banks = {}
    for bn, (ca, cf, cd1, cd2, mn) in bank_specs.items():
        za = ca * Z_AB + cf * Z_F0 + cd1 * Z_D1 + cd2 * Z_D2
        sc = (prod_norm / float(np.median(np.linalg.norm(za, axis=1)))) if mn else 1.0
        banks[bn] = (ca * sc, cf * sc, cd1 * sc, cd2 * sc)

    needed_trows = set()
    shortlists = {}
    for bn, (ca, cf, cd1, cd2) in banks.items():
        for mode in ("fp_only", "v10_prior", "truth_pop0"):
            for m_i in sel_mol_indices:
                mol = pkeys[m_i]
                if mol not in slices:
                    continue
                s0, s1 = slices[mol]
                is_t = is_t_all[s0:s1]
                pri = pri_all[s0:s1].copy()
                if mode == "fp_only":
                    pri = np.zeros_like(pri)
                elif mode == "truth_pop0":
                    pri[is_t] = 0.0
                p_sc = ca * ab_p_all[s0:s1] + cf * f0_p_all[s0:s1] + cd1 * d1_p_all[s0:s1] + cd2 * d2_p_all[s0:s1]
                ok = np.isfinite(p_sc) & np.isfinite(ab_f_all[s0:s1]) & np.isfinite(f0_f_all[s0:s1])
                nok = int(ok.sum())
                if nok == 0:
                    continue
                short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-np.where(ok, p_sc, -np.inf), 4999)[:5000]
                if mode != "fp_only":
                    ku = min(200, nok)
                    short = np.union1d(short, np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku])
                f_sc = ca * ab_f_all[s0:s1][short] + cf * f0_f_all[s0:s1][short] + cd1 * d1_f_all[s0:s1][short] + cd2 * d2_f_all[s0:s1][short]
                f_ok = np.isfinite(f_sc)
                short, f_sc = short[f_ok], f_sc[f_ok]
                zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
                pri_s = np.zeros_like(zf) if mode == "fp_only" else (0.15 * pri[short])
                sc = zf + pri_s
                order = np.argsort(-sc, kind="stable")
                f_order = np.argsort(-f_sc, kind="stable")

                crows, trows, conn, sk_r, in_p = crows_all[s0:s1], trows_all[s0:s1], conn_all[s0:s1], sk_all[s0:s1], in_p_all[s0:s1]

                def grab(excl_t, max_k=100):
                    seen, locs, ks, scs, raws, pris, pri_ts, tflags = set(), [], [], [], [], [], [], []
                    for j in order:
                        loc = int(short[j])
                        info = id_map.get(int(crows[loc]))
                        sk, in_rp = info if info is not None else (sk_r[loc] or conn[loc], bool(in_p[loc] and not is_t[loc]))
                        if not sk or sk in seen or in_rp or (excl_t and sk in pool_keys_all):
                            continue
                        seen.add(sk)
                        tr_id = int(trows[loc])
                        needed_trows.add(tr_id)
                        locs.append(tr_id)
                        ks.append(mol if (is_t[loc] or sk == mol) else sk)
                        scs.append(float(sc[j]))
                        raws.append(float(f_sc[j]))
                        pris.append(float(pri[loc]))
                        pri_ts.append(float(pri_s[j]))
                        tflags.append(bool(is_t[loc] or sk == mol))
                        if len(locs) >= max_k:
                            break
                    fz_top = None
                    for j in f_order:
                        loc = int(short[j])
                        info = id_map.get(int(crows[loc]))
                        sk, in_rp = info if info is not None else (sk_r[loc] or conn[loc], bool(in_p[loc] and not is_t[loc]))
                        if not sk or in_rp or (excl_t and sk in pool_keys_all):
                            continue
                        fz_top = float(f_sc[j]); break
                    return dict(
                        trows=locs, keys=ks, sc=np.array(scs), raw=np.array(raws),
                        pri=np.array(pris), pri_term=np.array(pri_ts), is_t=np.array(tflags), fz_top=fz_top,
                    )

                shortlists[(bn, mode, m_i)] = (grab(False, 100), grab(True, 100))

    # Encode PubChem Top-100 molecules + Pool Socket-3 molecules in ONE batch
    print(f"  Encoding {len(needed_trows):,} PubChem + {len(needed_pool_rows):,} Pool structures with DreamsNX...", flush=True)
    trow_list = sorted(needed_trows)
    trow2u = {t: i for i, t in enumerate(trow_list)}
    fps_u = np.zeros((len(trow_list), nbits), np.float32)
    for i, tr_id in enumerate(trow_list):
        fp = chem.raw_fingerprint(get_pc_smi(tr_id))
        if fp is not None:
            fps_u[i] = fp[bits].astype(np.float32)

    prow_list = sorted(needed_pool_rows)
    prow2u = {p: i for i, p in enumerate(prow_list)}
    fps_p = np.unpackbits(np.asarray(pfp[prow_list]), axis=1)[:, :nbits].astype(np.float32) if prow_list else np.zeros((0, nbits), np.float32)

    def encode_mol_mat(fps_mat):
        outs = []
        with torch.no_grad():
            for mi, (_, ad, _) in enumerate(dnx_models):
                me = np.zeros((len(fps_mat), 512), np.float32)
                for s in range(0, len(fps_mat), 1024):
                    b = torch.as_tensor(fps_mat[s : s + 1024], device=args.device)
                    if args.device == "cuda":
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            me[s : s + 1024] = ad.encode_mol(b).cpu().numpy()
                    else:
                        me[s : s + 1024] = ad.encode_mol(b).cpu().numpy()
                outs.append(me)
        return outs

    mol_embs_pc = encode_mol_mat(fps_u)
    mol_embs_pool = encode_mol_mat(fps_p)

    def dnx_score_pc(mol: str, trows_l: list[int]) -> np.ndarray:
        if not trows_l:
            return np.zeros(0, np.float64)
        ui = np.array([trow2u[t] for t in trows_l])
        acc = np.zeros(len(ui), np.float64)
        for mi in range(len(dnx_models)):
            acc += (mol_embs_pc[mi][ui] @ e_by_mol[mi][mol].T).mean(1)
        return acc / len(dnx_models)

    def dnx_d2_score_pool(m_i: int, mol: str, prows_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(prows_arr)
        sd2 = np.full(n, np.nan, np.float64)
        sdnx = np.full(n, np.nan, np.float64)
        ok = prows_arr >= 0
        if not np.any(ok):
            return sd2, sdnx
        ui = np.array([prow2u[int(p)] for p in prows_arr[ok]])
        sd2[ok] = (fps_p[ui] @ Z_D2[m_i]).astype(np.float64)
        acc = np.zeros(len(ui), np.float64)
        for mi in range(len(dnx_models)):
            acc += (mol_embs_pool[mi][ui] @ e_by_mol[mi][mol].T).mean(1)
        sdnx[ok] = acc / len(dnx_models)
        return sd2, sdnx

    def rr_of(lst, key):
        for j, x in enumerate(lst[:25]):
            if x == key:
                return 1.0 / (j + 1)
        return 0.0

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

    AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    report = {"socket1_channel_vm": {}, "socket1_gate_vm": {}, "socket3_pool_main": {}}

    # =========================================================================
    # PART 1: SOCKET 1 — EXACT VARIANCE-MATCHED ZERO-PRIOR-DILUTION CHANNEL EVAL
    # =========================================================================
    for mode in ("fp_only", "truth_pop0", "v10_prior"):
        print(f"\n=== SOCKET 1 (EXACT VARIANCE-MATCHED ZERO-PRIOR-DILUTION): {mode} (N={len(sel_mol_indices)}, {args.split}) ===", flush=True)
        cfgs = [
            ("Prod (S12b/S16c2 baseline)",              "Prod",               0.00, "none"),
            ("Prod+0.50D2 (no DNX)",                    "Prod+0.50D2",        0.00, "none"),
            ("Prod+0.50D2 + VM(0.25) BASE_CTRL",        "Prod+0.50D2",        0.25, "vm_ctrl"),
            ("Prod+0.50D2 + VM(0.15) DNX [global]",     "Prod+0.50D2",        0.15, "vm_global"),
            ("Prod+0.50D2 + VM(0.25) DNX [global]",     "Prod+0.50D2",        0.25, "vm_global"),
            ("Prod+0.50D2 + VM(0.35) DNX [global]",     "Prod+0.50D2",        0.35, "vm_global"),
            ("Prod+0.50D2 + VM(0.25) DNX [lowpop]",     "Prod+0.50D2",        0.25, "vm_lowpop"),
            ("Prod+0.50D2 + VM(0.35) DNX [lowpop]",     "Prod+0.50D2",        0.35, "vm_lowpop"),
            ("Prod+0.50D1+0.50D2 (no DNX)",             "Prod+0.50D1+0.50D2", 0.00, "none"),
            ("Prod+0.50D1+0.50D2 + VM(0.25) DNX [glob]","Prod+0.50D1+0.50D2", 0.25, "vm_global"),
            ("Prod+0.50D1+0.50D2 + VM(0.35) DNX [glob]","Prod+0.50D1+0.50D2", 0.35, "vm_global"),
            ("Prod+0.50D1+0.50D2 + VM(0.25) DNX [lp]",  "Prod+0.50D1+0.50D2", 0.25, "vm_lowpop"),
            ("Prod+0.25D1+0.75D2 (no DNX)",             "Prod+0.25D1+0.75D2", 0.00, "none"),
            ("Prod+0.25D1+0.75D2 + VM(0.25) DNX [glob]","Prod+0.25D1+0.75D2", 0.25, "vm_global"),
            ("Prod+0.25D1+0.75D2 + VM(0.35) DNX [glob]","Prod+0.25D1+0.75D2", 0.35, "vm_global"),
        ]
        mres = {}
        ref_prod = None
        ref_d2 = None
        for cname, bn, alpha, dmode in cfgs:
            rr = np.zeros(len(sel_mol_indices))
            for k_i, m_i in enumerate(sel_mol_indices):
                mol = pkeys[m_i]
                sl = shortlists.get((bn, mode, m_i))
                if sl is None:
                    continue
                d = sl[0]
                if len(d["keys"]) == 0:
                    continue
                sc = d["sc"].copy()
                if alpha > 0.0:
                    use = True
                    if dmode == "vm_lowpop" and float(d["pri"][0]) >= 5.0:
                        use = False
                    if use:
                        add_raw = d["raw"] if dmode == "vm_ctrl" else dnx_score_pc(mol, d["trows"])
                        sc = variance_matched_blend(sc, d["pri_term"], add_raw, alpha)
                o = np.argsort(-sc, kind="stable")
                rr[k_i] = rr_of([d["keys"][j] for j in o[:25]], mol)
            if ref_prod is None:
                ref_prod = rr.copy()
            if cname == "Prod+0.50D2 (no DNX)":
                ref_d2 = rr.copy()
            pb_p = paired_boot(rr, ref_prod)
            pb_d = paired_boot(rr, ref_d2) if ref_d2 is not None else pb_p
            mres[cname] = dict(mrr=round(float(rr.mean()), 5), vs_prod=pb_p, vs_05D2=pb_d)
            print(
                f"  {cname:<44s} MRR={rr.mean():.4f} (vsProd={pb_p['delta']:+.4f} P={pb_p['p_gt0']:.3f} | vs05D2={pb_d['delta']:+.4f} P={pb_d['p_gt0']:.3f})",
                flush=True,
            )
        report["socket1_channel_vm"][mode] = mres

    # =========================================================================
    # PART 2: SOCKET 1 — EXACT S16c2 PRODUCTION GATE (VARIANCE-MATCHED!)
    # =========================================================================
    print(f"\n=== SOCKET 1 EXACT PRODUCTION GATE (VARIANCE-MATCHED, {args.split}) ===", flush=True)
    g_cfgs = [
        ("Prod (S12b baseline)",                    "Prod",               0.00, "none"),
        ("Prod+0.50D2 (no DNX)",                    "Prod+0.50D2",        0.00, "none"),
        ("Prod+0.50D2 + VM(0.25) BASE_CTRL",        "Prod+0.50D2",        0.25, "vm_ctrl"),
        ("Prod+0.50D2 + VM(0.35) DNX [global]",     "Prod+0.50D2",        0.35, "vm_global"),
        ("Prod+0.50D2 + VM(0.35) DNX [r2..25]",     "Prod+0.50D2",        0.35, "vm_r2"),
        ("Prod+0.50D2 + VM(0.35) DNX [keepRel150]", "Prod+0.50D2",        0.35, "vm_keeprel"),
        ("Prod+0.50D1+0.50D2 (no DNX)",             "Prod+0.50D1+0.50D2", 0.00, "none"),
        ("Prod+0.50D1+0.50D2 + VM(0.35) DNX [glob]","Prod+0.50D1+0.50D2", 0.35, "vm_global"),
        ("Prod+0.50D1+0.50D2 + VM(0.35) DNX [r2]",  "Prod+0.50D1+0.50D2", 0.35, "vm_r2"),
        ("Prod+0.50D1+0.50D2 + VM(0.35) DNX [kRel]","Prod+0.50D1+0.50D2", 0.35, "vm_keeprel"),
        ("Prod+0.25D1+0.75D2 + VM(0.35) DNX [kRel]","Prod+0.25D1+0.75D2", 0.35, "vm_keeprel"),
    ]
    for pri_mode in ("v10_prior", "truth_pop0"):
        print(f"\n  -- Gate Regime: {pri_mode} --", flush=True)
        gres = {}
        ref_db_prod = None
        ref_db_d2 = None
        for cname, bn, alpha, dmode in g_cfgs:
            ca, cf, cd1, cd2 = banks[bn]
            rr_scen = {s: np.zeros(len(sel_mol_indices)) for s in ("lib", "nospec", "dbdrop")}
            prom_cnt = {s: 0 for s in ("lib", "nospec", "dbdrop")}
            prom_ok_db = 0
            for k_i, m_i in enumerate(sel_mol_indices):
                mol = pkeys[m_i]
                sl = shortlists.get((bn, pri_mode, m_i))
                if sl is None:
                    for s in rr_scen:
                        rr_scen[s][k_i] = rr_of(main_data[s][mol]["v10_prior"]["keys"], mol)
                    continue
                F = pool_win_F[m_i]
                z_arm = (ca * Z_AB[m_i] + cf * Z_F0[m_i] + cd1 * Z_D1[m_i] + cd2 * Z_D2[m_i]).astype(np.float32)
                if len(F):
                    pfz = F @ z_arm
                    bp_incl = float(pfz.max())
                    ex_m = ~pool_win_is_t[m_i]
                    bp_excl = float(pfz[ex_m].max()) if ex_m.any() else float("nan")
                else:
                    bp_incl, bp_excl = float("nan"), float("nan")

                def build_list(d, bp_val):
                    if len(d["keys"]) == 0:
                        return [], 0.0, 0.0, float("nan")
                    sc = d["sc"].copy()
                    if alpha > 0.0:
                        use = not (dmode == "vm_lowpop" and float(d["pri"][0]) >= 5.0)
                        if use:
                            add_raw = d["raw"] if dmode == "vm_ctrl" else dnx_score_pc(mol, d["trows"])
                            sc = variance_matched_blend(sc, d["pri_term"], add_raw, alpha)
                    o = np.argsort(-sc, kind="stable")
                    # Optional R1 protection: keep original pc[0] if vm_r2, or if original pc[0] already satisfied cand_rel > 150.0 (and pop < 5.0)!
                    orig_rel = (float(d["raw"][0]) - bp_val) if np.isfinite(bp_val) else 1e9
                    if dmode == "vm_r2" or (dmode == "vm_keeprel" and orig_rel > 150.0 and float(d["pri"][0]) < 5.0):
                        o = np.concatenate([[0], o[o != 0]])
                    top0 = int(o[0])
                    return [d["keys"][j] for j in o[:25]], float(sc[top0]), float(d["pri"][top0]), float(d["raw"][top0])

                for s in ("lib", "nospec", "dbdrop"):
                    base = main_data[s][mol]["v10_prior"]["keys"]
                    lmax = main_data[s][mol]["v10_prior"]["lib_max"]
                    d = sl[0] if s == "dbdrop" else sl[1]
                    bp = bp_excl if s == "dbdrop" else bp_incl
                    pc_l, S_val, top_pop, top_raw = build_list(d, bp)
                    if not pc_l or lmax >= 0.90:
                        rr_scen[s][k_i] = rr_of(base, mol)
                        continue
                    fz_top_v = float(d["fz_top"]) if d["fz_top"] is not None else top_raw
                    ch_rel = (fz_top_v - bp) if np.isfinite(bp) else 1e9
                    slots = AGG if ch_rel > 600.0 else GENTLE
                    cand_rel = (top_raw - bp) if (np.isfinite(top_raw) and np.isfinite(bp)) else 1e9
                    prom = (S_val > 6.0 and top_pop >= 5.0) or (cand_rel > 150.0)
                    usual = merge_lists(base, pc_l, slots)
                    if prom:
                        prom_cnt[s] += 1
                        if s == "dbdrop" and pc_l[0] == mol:
                            prom_ok_db += 1
                        out = ([pc_l[0]] + [x for x in usual if x != pc_l[0]])[:25]
                    else:
                        out = usual
                    rr_scen[s][k_i] = rr_of(out, mol)
            if ref_db_prod is None:
                ref_db_prod = {s: rr_scen[s].copy() for s in rr_scen}
            if cname == "Prod+0.50D2 (no DNX)":
                ref_db_d2 = {s: rr_scen[s].copy() for s in rr_scen}
            pb_db_p = paired_boot(rr_scen["dbdrop"], ref_db_prod["dbdrop"])
            pb_db_d = paired_boot(rr_scen["dbdrop"], ref_db_d2["dbdrop"]) if ref_db_d2 is not None else pb_db_p
            pb_ns = paired_boot(rr_scen["nospec"], ref_db_prod["nospec"])
            gres[cname] = dict(
                lib=round(float(rr_scen["lib"].mean()), 5),
                nospec=round(float(rr_scen["nospec"].mean()), 5),
                dbdrop=round(float(rr_scen["dbdrop"].mean()), 5),
                vs_prod_db=pb_db_p, vs_05D2_db=pb_db_d, vs_prod_ns=pb_ns,
                prom=prom_cnt, prom_ok_db=prom_ok_db,
            )
            print(
                f"  {cname:<44s} | lib={rr_scen['lib'].mean():.4f}(p={prom_cnt['lib']:2d}) "
                f"| ns={rr_scen['nospec'].mean():.4f}({pb_ns['delta']:+.4f},p={prom_cnt['nospec']:2d}) "
                f"| db={rr_scen['dbdrop'].mean():.4f}(vsP={pb_db_p['delta']:+.4f} P={pb_db_p['p_gt0']:.3f} "
                f"| vs05D2={pb_db_d['delta']:+.4f} P={pb_db_d['p_gt0']:.3f}, ok={prom_ok_db})",
                flush=True,
            )
        report["socket1_gate_vm"][pri_mode] = gres

    # =========================================================================
    # PART 3: SOCKET 3 — POST-MERGE CLASS-2 POOL SAFE RESIDUAL ON REAL V66AG LISTS
    # =========================================================================
    print(f"\n=== SOCKET 3: POST-MERGE V66AG MAIN_CANDIDATES WITH D2 + DreamsNX ({args.split}, N={len(sel_mol_indices)}) ===", flush=True)
    s3_cfgs = [
        ("V66AG Base (no Socket 3)",                          "base",  True,  10, 2, (0.0,),              False),
        ("S3a: KEEP1 R2..10 disp<=2 [DNX only, a<=0.15]",     "dnx",   True,  10, 2, (0.15, 0.075, 0.0375, 0.0), False),
        ("S3b: KEEP1 R2..10 disp<=2 [D2+DNX agree, a<=0.15]", "both",  True,  10, 2, (0.15, 0.075, 0.0375, 0.0), True),
        ("S3c: KEEP1 R2..10 disp<=2 [D2+DNX, a<=0.25]",       "both",  True,  10, 2, (0.25, 0.15, 0.075, 0.0),   False),
        ("S3d: KEEP1 R2..15 disp<=3 [DNX only, a<=0.25]",     "dnx",   True,  15, 3, (0.25, 0.15, 0.075, 0.0),   False),
        ("S3e: KEEP1 R2..25 disp<=5 [DNX only, a<=0.30]",     "dnx",   True,  25, 5, (0.30, 0.20, 0.10, 0.0),    False),
        ("S3f: KEEP1 R2..25 disp<=5 [D2+DNX, a<=0.30]",       "both",  True,  25, 5, (0.30, 0.20, 0.10, 0.0),    False),
        ("S3g: ALLOW-R1 R1..10 disp<=2 [DNX only, a<=0.15]",  "dnx",   False, 10, 2, (0.15, 0.075, 0.0375, 0.0), False),
        ("S3h: ALLOW-R1 R1..10 disp<=2 [D2+DNX agree,a<=.15]","both",  False, 10, 2, (0.15, 0.075, 0.0375, 0.0), True),
        ("S3i: ALLOW-R1 R1..25 disp<=5 [D2+DNX, a<=0.25]",    "both",  False, 25, 5, (0.25, 0.15, 0.075, 0.0),   False),
    ]
    for scen in ("nospec", "lib"):
        for pmode in ("v10_prior", "truth_pop0"):
            if scen == "lib" and pmode == "truth_pop0":
                continue
            print(f"\n  -- Main Scenario: {scen} ({pmode}) --", flush=True)
            sres = {}
            ref_arr = None
            for cname, sig_mode, keep1, max_r, max_d, agrid, req_ag in s3_cfgs:
                rr = np.zeros(len(sel_mol_indices))
                r1_chg, any_chg = 0, 0
                for k_i, m_i in enumerate(sel_mol_indices):
                    mol = pkeys[m_i]
                    pk = main_data[scen][mol][pmode]
                    keys = pk["keys"]
                    if sig_mode == "base":
                        out = keys
                    else:
                        sd2, sdnx = dnx_d2_score_pool(m_i, mol, pk["prows"])
                        if sig_mode == "dnx":
                            out = safe_residual_reorder(
                                keys, pk["score"], sdnx, None, pk["lib_max"],
                                keep1=keep1, max_rank=max_r, max_disp=max_d, alpha_grid=agrid, require_agree=False,
                            )
                        else:
                            out = safe_residual_reorder(
                                keys, pk["score"], sd2, sdnx, pk["lib_max"],
                                keep1=keep1, max_rank=max_r, max_disp=max_d, alpha_grid=agrid, require_agree=req_ag,
                            )
                    if out != keys:
                        any_chg += 1
                    if out and keys and out[0] != keys[0]:
                        r1_chg += 1
                    rr[k_i] = rr_of(out, mol)
                if ref_arr is None:
                    ref_arr = rr.copy()
                pb = paired_boot(rr, ref_arr)
                sres[cname] = dict(mrr=round(float(rr.mean()), 5), vs_base=pb, any_chg=any_chg, r1_chg=r1_chg)
                print(
                    f"  {cname:<52s} MRR={rr.mean():.4f} (Δ={pb['delta']:+.4f} [{pb['ci95'][0]:+.4f},{pb['ci95'][1]:+.4f}] "
                    f"P={pb['p_gt0']:.3f} W/L={pb['w']}/{pb['l']} chg={any_chg} r1={r1_chg})",
                    flush=True,
                )
            report["socket3_pool_main"][f"{scen}_{pmode}"] = sres

    out_json = OUT_DIR / f"{args.tag}_{args.split}_wave10_sockets_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
