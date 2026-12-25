"""Exact S16c2 Production Gate ((S>6 & pop>=5) OR candidate_rel>150.0) + dbdrop_truth_pop0
+ Combined Prod+fe_D + S16b Dual-FIORA verification on NP250 (reusing cached full-window scores!)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

ROOT = "/root/autodl-tmp/enveda-casmi-2026"
DS_ROOT = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets"
BENCH = f"{DS_ROOT}/dmitriigluzdov-casmi26-natural-product-panel-benchmark"
POOL_DIR = f"{DS_ROOT}/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"
OUT_DIR = f"{ROOT}/experiments/verify-dreamsfp"


def main():
    l_npz = np.load(f"{OUT_DIR}/panel250_logits_AB_F0_D.npz", allow_pickle=True)
    pkeys = [str(k) for k in l_npz["keys"]]
    Z_AB = 0.5 * (l_npz["Z_A"] + l_npz["Z_B"]).astype(np.float32)
    Z_F0 = l_npz["Z_F0"].astype(np.float32)
    Z_D = l_npz["Z_D"].astype(np.float32)

    panel = pd.read_parquet(f"{BENCH}/panel.parquet").set_index("molecule").loc[pkeys].reset_index()
    cand = pd.read_parquet(f"{BENCH}/pubchem_candidates.parquet", columns=["molecule", "tier_row", "connectivity", "scorer_key", "is_truth", "in_pool"])
    pfs = pd.read_parquet(f"{BENCH}/panel_fpnet_scores.parquet", columns=["molecule", "candidate_row", "ab_full", "fold0_full", "ab_partial", "fold0_partial"])
    sig = pd.read_parquet(f"{BENCH}/pubchem_signals.parquet", columns=["molecule", "candidate_row", "prior_v10"])
    sc_npz = np.load(f"{OUT_DIR}/np250_fullwindow_dreamsfp_scores.npz")
    d_part_all = sc_npz["d_partial"]
    d_full_all = sc_npz["d_full"]

    mi = pd.concat([
        pd.read_parquet(f"{BENCH}/panel_metric_identities.parquet"),
        pd.read_parquet(f"{BENCH}/lotus_replay_identity_additions.parquet"),
    ], ignore_index=True)
    id_map = dict(zip(mi["candidate_row"].values.tolist(), zip(mi["scorer_key"].values.tolist(), mi["in_replay_pool"].values.tolist())))

    pool_meta = pd.read_parquet(f"{POOL_DIR}/pool_meta.parquet", columns=["key", "mass"])
    pool_keys_all = set(pool_meta["key"].values.tolist())
    pmass = pool_meta["mass"].values.astype(np.float64)
    pkeys_pool = pool_meta["key"].values.astype(str)
    pfp = np.load(f"{POOL_DIR}/pool_fp.npy", mmap_mode="r")
    nbits = int(np.load(f"{POOL_DIR}/fp_bits.npy").shape[0])

    # Load main lists (exact merge_eval.py)
    mc = pd.read_parquet(f"{BENCH}/main_candidates.parquet")
    scen_map = {"lib": "reference_in_other_libraries", "nospec": "structure_in_pool_no_reference", "dbdrop": "structure_removed_from_pool"}
    main_lists = {s: {} for s in scen_map}
    main_libmax = {s: {} for s in scen_map}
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

    pool_win_F, pool_win_is_t = [], []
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
        pool_win_is_t.append(is_t)

    mol_groups = {}
    for m, g in cand.groupby("molecule", sort=False, observed=True):
        idx = g.index.values
        s0, s1 = int(idx[0]), int(idx[-1]) + 1
        mol_groups[str(m)] = (s0, s1)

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

    prod_norm = float(np.median(np.linalg.norm(Z_AB + 0.5 * Z_F0, axis=1)))
    arms = []
    for nm, ca, cf, cd, match_n in [
        ("Prod_S16c2 (AB + 0.5*F0)", 1.0, 0.5, 0.0, False),
        ("Prod + 0.25*D (norm-matched)", 1.0, 0.5, 0.25, True),
        ("Prod + 0.50*D [4m eq] (norm-matched)", 1.0, 0.5, 0.50, True),
        ("Prod + 0.75*D (norm-matched)", 1.0, 0.5, 0.75, True),
    ]:
        z_a = ca * Z_AB + cf * Z_F0 + cd * Z_D
        sc = (prod_norm / float(np.median(np.linalg.norm(z_a, axis=1)))) if match_n else 1.0
        arms.append((nm, ca * sc, cf * sc, cd * sc))

    # Also inspect the exact molecules that changed in v10_prior!
    AGG, GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]
    rng = np.random.default_rng(20261019)
    boot = rng.integers(0, len(pkeys), size=(10000, len(pkeys)))

    print("=== EXACT S16c2 PRODUCTION GATE ((S>6 & pop>=5) OR cand_rel>150.0) ON NP250 ===")
    base_rrs = {}
    for pri_mode in ("v10_prior", "truth_pop0"):
        print(f"\n--- Prior Regime: {pri_mode} ---")
        for nm, ca, cf, cd in arms:
            rr_scen = {s: np.zeros(len(pkeys)) for s in ("lib", "nospec", "dbdrop")}
            prom_cnt = {s: 0 for s in ("lib", "nospec", "dbdrop")}
            prom_ok_db = 0
            for m_i, mol in enumerate(pkeys):
                if mol not in mol_groups:
                    for s in rr_scen:
                        rr_scen[s][m_i] = rr_of(main_lists[s].get(mol, []), mol)
                    continue
                s0, s1 = mol_groups[mol]
                is_t = cand["is_truth"].values[s0:s1].astype(bool)
                ab_p, f0_p, d_p = pfs["ab_partial"].values[s0:s1], pfs["fold0_partial"].values[s0:s1], d_part_all[s0:s1]
                ab_f, f0_f, d_f = pfs["ab_full"].values[s0:s1], pfs["fold0_full"].values[s0:s1], d_full_all[s0:s1]
                pri = sig["prior_v10"].values[s0:s1].astype(np.float64).copy()
                if pri_mode == "truth_pop0":
                    pri[is_t] = 0.0
                crows = pfs["candidate_row"].values[s0:s1]
                conn = cand["connectivity"].astype(str).values[s0:s1]
                sk_raw = cand["scorer_key"].fillna("").astype(str).values[s0:s1]
                in_pool_raw = cand["in_pool"].values[s0:s1].astype(bool)

                p_sc = ca * ab_p + cf * f0_p + cd * d_p
                ok = np.isfinite(p_sc) & np.isfinite(ab_f) & np.isfinite(f0_f)
                nok = int(ok.sum())
                short = np.where(ok)[0] if nok <= 5000 else np.argpartition(-np.where(ok, p_sc, -np.inf), 4999)[:5000]
                ku = min(200, nok)
                short = np.union1d(short, np.argpartition(-np.where(ok, pri, -np.inf), ku - 1)[:ku])
                f_sc = ca * ab_f[short] + cf * f0_f[short] + cd * d_f[short]
                f_ok = np.isfinite(f_sc)
                short, f_sc = short[f_ok], f_sc[f_ok]
                zf = (f_sc - f_sc.mean()) / (f_sc.std() + 1e-9)
                sc = zf + 0.15 * pri[short]
                order = np.argsort(-sc, kind="stable")
                f_order = np.argsort(-f_sc, kind="stable")

                F = pool_win_F[m_i]
                z_arm = (ca * Z_AB[m_i] + cf * Z_F0[m_i] + cd * Z_D[m_i]).astype(np.float32)
                if len(F):
                    pfz = F @ z_arm
                    bp_incl = float(pfz.max())
                    ex_m = ~pool_win_is_t[m_i]
                    bp_excl = float(pfz[ex_m].max()) if ex_m.any() else float("nan")
                else:
                    bp_incl, bp_excl = float("nan"), float("nan")

                def build_pc(excl_t):
                    seen, lst = set(), []
                    lead_S, lead_pop, lead_raw = None, 0.0, None
                    for j in order:
                        loc = int(short[j])
                        cr = int(crows[loc])
                        info = id_map.get(cr)
                        sk, in_rp = info if info is not None else (sk_raw[loc] or conn[loc], bool(in_pool_raw[loc] and not is_t[loc]))
                        if not sk or sk in seen or in_rp:
                            continue
                        if excl_t and sk in pool_keys_all:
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
                        cr = int(crows[loc])
                        info = id_map.get(cr)
                        sk, in_rp = info if info is not None else (sk_raw[loc] or conn[loc], bool(in_pool_raw[loc] and not is_t[loc]))
                        if not sk or in_rp or (excl_t and sk in pool_keys_all):
                            continue
                        fz_top = float(f_sc[j]); break
                    return lst, fz_top, lead_S, lead_pop, lead_raw

                pcA = build_pc(True)
                pcB = build_pc(False)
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

            if nm.startswith("Prod_S16c2"):
                base_rrs[pri_mode] = {s: v.copy() for s, v in rr_scen.items()}
            d_db = rr_scen["dbdrop"] - base_rrs[pri_mode]["dbdrop"]
            bd = d_db[boot].mean(1)
            d_ns = rr_scen["nospec"] - base_rrs[pri_mode]["nospec"]
            print(
                f"  {nm:<38s} | lib={rr_scen['lib'].mean():.4f}(p={prom_cnt['lib']}) "
                f"| nospec={rr_scen['nospec'].mean():.4f}(Δ={d_ns.mean():+.4f},p={prom_cnt['nospec']}) "
                f"| dbdrop={rr_scen['dbdrop'].mean():.4f}(Δ={d_db.mean():+.4f} [{np.quantile(bd,0.025):+.4f},{np.quantile(bd,0.975):+.4f}] P>0={(bd>0).mean():.3f} p={prom_cnt['dbdrop']},ok={prom_ok_db})"
            )

    # Also check: On np250_pubchem_top100_scores.parquet (with S16b Dual-FIORA), how does Prod_AB+f0+D + S16b Dual-FIORA look?
    print("\n=== CHECKING COMPLEMENTARITY: fe_D (DreamsFP) + S16b Dual-FIORA ON NP250 TOP-100 ===")
    np100 = pd.read_parquet(f"{ROOT}/experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    # Compute exact Prod_S16c2 (AB+0.5*F0) vs +0.5*D vs +Dual-FIORA(0.08/0.08) on PureMS2 & TruthPop0!
    # Note: np100 has fpnet_AB, dreams_fp_D, fiora_fr_step, fiora_cd_step, log_substances, np_flags
    mols100 = sorted(np100["molecule_id"].unique())
    for reg in ("PureMS2", "TruthPop0_logsub", "RealPop_logsub"):
        print(f"  -- Regime: {reg} (N={len(mols100)}) --")
        res_m = {}
        for cname, wD, wF in [
            ("AB_only", 0.0, 0.0),
            ("AB + S16b Dual-FIORA(0.08/0.08)", 0.0, 0.08),
            ("AB + 0.50*D (no FIORA)", 0.50, 0.0),
            ("AB + 0.50*D + S16b Dual-FIORA(0.08/0.08)", 0.50, 0.08),
        ]:
            rrs = []
            for m, g in np100.groupby("molecule_id", sort=False):
                f_ab = g["fpnet_AB"].values.astype(np.float64)
                f_d = g["dreams_fp_D"].values.astype(np.float64)
                raw = f_ab + wD * f_d
                zf = (raw - raw.mean()) / (raw.std() + 1e-9)
                pop = g["log_substances"].values.astype(np.float64) + g["np_flags"].values.astype(np.float64)
                if reg == "PureMS2":
                    s = zf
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
                o = np.argsort(-s, kind="stable")
                pos = np.flatnonzero(g["is_truth"].values[o] == 1)
                rrs.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0)
            res_m[cname] = np.array(rrs)
        b0 = res_m["AB + S16b Dual-FIORA(0.08/0.08)"]
        rng2 = np.random.default_rng(20261206)
        bi = rng2.integers(0, len(mols100), size=(10000, len(mols100)))
        for cname, arr in res_m.items():
            d = arr - b0
            bd = d[bi].mean(1)
            print(f"    {cname:<42s}: MRR@25={arr.mean():.4f} (vs AB+FIORA: {d.mean():+.4f} [{np.quantile(bd,0.025):+.4f},{np.quantile(bd,0.975):+.4f}] P>0={(bd>0).mean():.3f})")


if __name__ == "__main__":
    main()
