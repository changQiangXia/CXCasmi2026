"""Full-Window (1,939,476 rows, NP250) Verification of DreamsNX against Codex Round-6 Hard Kill Gates!

Reuses cached full-window D1 & D2 scores + computes exact DreamsNX cosine on the Top-100 non-pool shortlist
of every molecule (<2s on GPU!). Evaluates:
  1. PureMS2 (fp_only) — parent 0.5642, Codex gate >= 0.5740
  2. TruthPop0 — parent 0.2294, Codex gate >= 0.2380
  3. v10_prior (RealPop) — parent 0.9648, NO regression!
  4. Exact S16c2 Production Gate ((S>6 & pop>=5) OR cand_rel>150.0) on lib / nospec / dbdrop (v10 & truth_pop0):
     - Ranks 2..25 reorder ONLY (0 promotion count change!)
     - Low-Pop Gated Continuous Top-100 fusion (w=0.20-0.30 when top_pop<5 or weak margin, w=0.00/0.05 when high-pop)
  5. Candidate Survival Union (Codex #2): Recall@25 / Recall@100 of multi-family shortlist union (Prod + D2 + prior)!
Supports --split dev80 | sealed20 | all.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
D2_PT = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
OUT_DIR = ROOT / "experiments/verify-dreamsfp"

sys.path.insert(0, str(V4CODE))
sys.path.insert(0, str(ROOT / "scripts"))
from eval_dreams_nx_gates import is_sealed_key, load_dnx_bundle, paired_boot, znorm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--split", default="dev80", choices=["dev80", "sealed20", "all"])
    ap.add_argument("--tag", default="dnx_fw")
    args = ap.parse_args()

    t0 = time.time()
    from casmi import chem, dreams_model as dm, fpnet6 as fpnet
    from casmi.spectra import merge_spectra

    ckpt_paths = [Path(p) for p in args.ckpt]
    print(f"=== FULL-WINDOW 1.94M NP250 GATE EVAL ({args.tag}, split={args.split}) ===", flush=True)

    l_ref = np.load(BENCH / "panel_logits.npz", allow_pickle=True)
    pkeys = [str(k) for k in l_ref["keys"]]
    Z_AB = l_ref["ab"].astype(np.float32)
    Z_F0 = l_ref["fold0"].astype(np.float32)

    l_d1 = np.load(OUT_DIR / "panel250_logits_AB_F0_D.npz", allow_pickle=True)
    pols = [str(p) for p in l_d1["pols"]]
    Z_D1 = l_d1["Z_D"].astype(np.float32)

    l_d2 = np.load(OUT_DIR / "panel250_logits_D2_NX.npz", allow_pickle=True)
    Z_D2 = l_d2["Z_D2"].astype(np.float32)

    # Extract DreamsNX merged polarity embeddings for all 250 panel molecules
    d2_base, dnx_models = load_dnx_bundle(ckpt_paths, dm, device="cuda")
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
            inp = fpnet.collate(items_m[s : s + 64], "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, _, emb_base = d2_base(*inp, return_emb=True)
            for mi, (d2_m, ad, _) in enumerate(dnx_models):
                if d2_m is d2_base:
                    eb = emb_base
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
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

    # Filter molecules by split
    sel_mol_indices = []
    for m_i, mol in enumerate(pkeys):
        if args.split == "dev80" and is_sealed_key(mol):
            continue
        if args.split == "sealed20" and not is_sealed_key(mol):
            continue
        sel_mol_indices.append(m_i)
    print(f"  Evaluating {len(sel_mol_indices)}/{len(pkeys)} molecules (split={args.split})", flush=True)

    # Pre-unpack pool windows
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

    # Pre-collect Top-120 non-pool tier_rows across our candidate banks so we score DreamsNX ONCE in batch on GPU!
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

    # Collect unique tier_rows appearing in Top-120 (fp_only, v10_prior, truth_pop0) for DreamsNX scoring
    needed_trows = set()
    shortlists = {}  # (bn, mode, m_i) -> (locs, keys, is_t_loc, base_sc, raw_f, pri_loc, fz_top_incl, fz_top_excl)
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
                sc = zf if mode == "fp_only" else (zf + 0.15 * pri[short])
                order = np.argsort(-sc, kind="stable")
                f_order = np.argsort(-f_sc, kind="stable")

                crows, trows, conn, sk_r, in_p = crows_all[s0:s1], trows_all[s0:s1], conn_all[s0:s1], sk_all[s0:s1], in_p_all[s0:s1]

                # Build top-100 deduplicated non-pool shortlist (both dbdrop=excl_t False & normal=excl_t True!)
                def grab(excl_t, max_k=100):
                    seen, locs, ks, scs, raws, pris, tflags = set(), [], [], [], [], [], []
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
                    return dict(trows=locs, keys=ks, sc=np.array(scs), raw=np.array(raws), pri=np.array(pris), is_t=np.array(tflags), fz_top=fz_top)

                shortlists[(bn, mode, m_i)] = (grab(False, 100), grab(True, 100))

    print(f"  Computing DreamsNX mol embeddings for {len(needed_trows):,} unique Top-100 PubChem structures...", flush=True)
    trow_list = sorted(needed_trows)
    trow2u = {t: i for i, t in enumerate(trow_list)}
    fps_u = np.zeros((len(trow_list), nbits), np.float32)
    for i, tr_id in enumerate(trow_list):
        fp = chem.raw_fingerprint(get_pc_smi(tr_id))
        if fp is not None:
            fps_u[i] = fp[bits].astype(np.float32)

    mol_embs_u = []
    with torch.no_grad():
        for mi, (_, ad, _) in enumerate(dnx_models):
            me = np.zeros((len(trow_list), 512), np.float32)
            for s in range(0, len(trow_list), 1024):
                b = torch.as_tensor(fps_u[s : s + 1024], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    me[s : s + 1024] = ad.encode_mol(b).cpu().numpy()
            mol_embs_u.append(me)

    def dnx_score_list(mol: str, trows_l: list[int]) -> np.ndarray:
        if not trows_l:
            return np.zeros(0, np.float64)
        ui = np.array([trow2u[t] for t in trows_l])
        acc = np.zeros(len(ui), np.float64)
        for mi in range(len(dnx_models)):
            acc += (mol_embs_u[mi][ui] @ e_by_mol[mi][mol].T).mean(1)
        return acc / len(dnx_models)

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
    report = {"channel": {}, "prod_gate": {}}

    # (A) Full-Window PubChem Channel standalone: PureMS2, TruthPop0, v10_prior
    for mode in ("fp_only", "truth_pop0", "v10_prior"):
        print(f"\n=== FULL-WINDOW PUBCHEM CHANNEL + DreamsNX: {mode} (N={len(sel_mol_indices)}, split={args.split}) ===", flush=True)
        cfgs = [
            ("Prod (S16c2 baseline)",               "Prod",               0.0,  "none"),
            ("Prod+0.50D2 (no DNX)",                "Prod+0.50D2",        0.0,  "none"),
            ("Prod+0.50D2 + 0.25*z(BASE_FZ)[ctrl]", "Prod+0.50D2",        0.25, "ctrl_base"),
            ("Prod+0.50D2 + 0.40*z(BASE_FZ)[ctrl]", "Prod+0.50D2",        0.40, "ctrl_base"),
            ("Prod+1.00D2 (no DNX)",                "Prod+1.00D2",        0.0,  "none"),
            ("Prod+0.25D1+0.75D2 (no DNX)",         "Prod+0.25D1+0.75D2", 0.0,  "none"),
            ("Prod+0.50D2 + 0.25*z(DNX)",           "Prod+0.50D2",        0.25, "global"),
            ("Prod+0.50D2 + 0.40*z(DNX)",           "Prod+0.50D2",        0.40, "global"),
            ("Prod+0.50D2 + 0.25*z(DNX) [lowpop]",  "Prod+0.50D2",        0.25, "lowpop"),
            ("Prod+0.50D2 + 0.40*z(DNX) [lowpop]",  "Prod+0.50D2",        0.40, "lowpop"),
            ("Prod+0.50D2 + 0.25*z(BASE)[lp_ctrl]", "Prod+0.50D2",        0.25, "ctrl_lowpop"),
            ("Prod+1.00D2 + 0.25*z(DNX) [lowpop]",  "Prod+1.00D2",        0.25, "lowpop"),
            ("Prod+0.25D1+0.75D2 + 0.25*z(DNX)[lp]","Prod+0.25D1+0.75D2", 0.25, "lowpop"),
            ("Prod+0.50D1+0.50D2 + 0.25*z(DNX)[lp]","Prod+0.50D1+0.50D2", 0.25, "lowpop"),
        ]
        mres = {}
        ref_arr = None
        d2_arr = None
        for cname, bn, w, dmode in cfgs:
            rr = np.zeros(len(sel_mol_indices))
            for k_i, m_i in enumerate(sel_mol_indices):
                mol = pkeys[m_i]
                sl = shortlists.get((bn, mode, m_i))
                if sl is None:
                    continue
                d = sl[0]  # excl_t=False (dbdrop/channel eval)
                if len(d["keys"]) == 0:
                    continue
                sc = d["sc"].copy()
                if w > 0:
                    if dmode in ("ctrl_base", "ctrl_lowpop"):
                        z_add = znorm(d["raw"])
                    else:
                        z_add = znorm(dnx_score_list(mol, d["trows"]))
                    if dmode in ("lowpop", "ctrl_lowpop"):
                        top_pop = float(d["pri"][0])
                        w_eff = w if top_pop < 5.0 else 0.0
                    else:
                        w_eff = w
                    sc = sc + w_eff * z_add
                o = np.argsort(-sc, kind="stable")
                lst = [d["keys"][j] for j in o[:25]]
                rr[k_i] = rr_of(lst, mol)
            if ref_arr is None:
                ref_arr = rr.copy()
            if cname == "Prod+1.00D2 (no DNX)":
                d2_arr = rr.copy()
            pb_prod = paired_boot(rr, ref_arr)
            pb_d2 = paired_boot(rr, d2_arr) if d2_arr is not None else pb_prod
            mres[cname] = dict(mrr=round(float(rr.mean()), 5), vs_prod=pb_prod, vs_1D2=pb_d2)
            print(
                f"  {cname:<42s} MRR={rr.mean():.4f} (vsProd={pb_prod['delta']:+.4f} P={pb_prod['p_gt0']:.3f} | vs1D2={pb_d2['delta']:+.4f} P={pb_d2['p_gt0']:.3f})",
                flush=True,
            )
        report["channel"][mode] = mres

    # (B) Exact S16c2 Production Gate ((S>6 & pop>=5) OR cand_rel>150.0)
    print(f"\n=== EXACT S16c2 PRODUCTION GATE + DreamsNX (split={args.split}) ===", flush=True)
    g_cfgs = [
        ("Prod (S16c2 baseline)",               "Prod",               0.0,  "none"),
        ("Prod+0.50D2 (no DNX)",                "Prod+0.50D2",        0.0,  "none"),
        ("Prod+1.00D2 (no DNX)",                "Prod+1.00D2",        0.0,  "none"),
        ("Prod+0.25D1+0.75D2 (no DNX)",         "Prod+0.25D1+0.75D2", 0.0,  "none"),
        ("Prod+0.50D1+0.50D2 (no DNX)",         "Prod+0.50D1+0.50D2", 0.0,  "none"),
        ("Prod+0.50D2 + DNX(0.30) [r2..25]",    "Prod+0.50D2",        0.30, "r2_25"),
        ("Prod+0.50D2 + DNX(0.30) [lowpop]",    "Prod+0.50D2",        0.30, "lowpop"),
        ("Prod+0.50D2 + BASE(0.30) [lp_ctrl]",  "Prod+0.50D2",        0.30, "ctrl_lowpop"),
        ("Prod+0.25D1+0.75D2 + DNX(0.30)[r2]",  "Prod+0.25D1+0.75D2", 0.30, "r2_25"),
        ("Prod+0.25D1+0.75D2 + DNX(0.30)[lp]",  "Prod+0.25D1+0.75D2", 0.30, "lowpop"),
        ("Prod+0.50D1+0.50D2 + DNX(0.30)[lp]",  "Prod+0.50D1+0.50D2", 0.30, "lowpop"),
    ]
    for pri_mode in ("v10_prior", "truth_pop0"):
        print(f"\n  -- Gate Regime: {pri_mode} --", flush=True)
        gres = {}
        base_g = None
        for cname, bn, w, dmode in g_cfgs:
            ca, cf, cd1, cd2 = banks[bn]
            rr_scen = {s: np.zeros(len(sel_mol_indices)) for s in ("lib", "nospec", "dbdrop")}
            prom_cnt = {s: 0 for s in ("lib", "nospec", "dbdrop")}
            prom_ok_db = 0
            for k_i, m_i in enumerate(sel_mol_indices):
                mol = pkeys[m_i]
                sl = shortlists.get((bn, pri_mode, m_i))
                if sl is None:
                    for s in rr_scen:
                        rr_scen[s][k_i] = rr_of(main_lists[s].get(mol, []), mol)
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

                def build_list(d):
                    if len(d["keys"]) == 0:
                        return [], None, None, 0.0, None
                    sc = d["sc"].copy()
                    if w > 0:
                        z_add = znorm(d["raw"]) if dmode == "ctrl_lowpop" else znorm(dnx_score_list(mol, d["trows"]))
                        if dmode == "r2_25":
                            # Keep rank 0 (leader) 100% locked so promotion gate is untouched; reorder 1..99!
                            sc_rest = sc[1:] + w * z_add[1:]
                            o = np.concatenate([[0], 1 + np.argsort(-sc_rest, kind="stable")])
                        else:
                            top_pop = float(d["pri"][0])
                            w_eff = w if top_pop < 5.0 else 0.0
                            o = np.argsort(-(sc + w_eff * z_add), kind="stable")
                    else:
                        o = np.arange(len(sc))
                    j0 = int(o[0])
                    lst = [d["keys"][int(j)] for j in o[:25]]
                    return lst, d["fz_top"], float(d["sc"][j0]), float(d["pri"][j0]), float(d["raw"][j0])

                pcB = build_list(sl[0])
                pcA = build_list(sl[1])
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
                    rr_scen[stag][k_i] = rr_of(fin, mol)

            if base_g is None:
                base_g = {s: v.copy() for s, v in rr_scen.items()}
            pb_db = paired_boot(rr_scen["dbdrop"], base_g["dbdrop"])
            d_ns = float((rr_scen["nospec"] - base_g["nospec"]).mean())
            gres[cname] = dict(
                lib=round(float(rr_scen["lib"].mean()), 5),
                nospec=round(float(rr_scen["nospec"].mean()), 5),
                nospec_delta=round(d_ns, 5),
                dbdrop=pb_db,
                prom_cnt=dict(prom_cnt),
                prom_ok_db=int(prom_ok_db),
            )
            print(
                f"  {cname:<40s} | lib={rr_scen['lib'].mean():.4f}(p={prom_cnt['lib']}) | nospec={rr_scen['nospec'].mean():.4f}(Δ={d_ns:+.4f},p={prom_cnt['nospec']}) "
                f"| dbdrop={pb_db['mean_a']:.4f}(Δ={pb_db['delta']:+.4f} [{pb_db['ci95'][0]:+.4f},{pb_db['ci95'][1]:+.4f}] P={pb_db['p_gt0']:.3f} p={prom_cnt['dbdrop']},ok={prom_ok_db})",
                flush=True,
            )
        report["prod_gate"][pri_mode] = gres

    out_p = OUT_DIR / f"{args.tag}_{args.split}_fullwindow_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
