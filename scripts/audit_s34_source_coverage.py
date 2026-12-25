#!/usr/bin/env python3
"""
Track 1A (#16): Source-Coverage Differential Audit on CV5.0 misses & np246_base_fp25 misses.
Checks exact IK14 / scorer_key coverage across all local [CLEAN-INTERNAL] catalogs:
  1. casmi26-v2-pool (pool_meta.parquet)
  2. train_structs.parquet
  3. natural_products.parquet (LOTUS + NPAtlas)
  4. pubchemlite_meta.pkl + pubchemlite_annotations.parquet
  5. PubChem 105M (pc_mass / pc_off / pc_smiles + delta_pc + growth_pc) within +/- 15 ppm mass window
Also breaks down np246_base_fp25 misses into Top-26..100 vs Outside-Top-100!
"""
import json, os, pickle, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.inchi import MolToInchiKey
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = "/root/autodl-tmp/enveda-casmi-2026"
OUT_JSON = f"{ROOT}/experiments/s34_research/track1a_source_coverage_matrix.json"


def smi_to_ik14(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        return MolToInchiKey(m)[:14]
    except Exception:
        return None


def smi_to_formula_mass(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None, None
        return rdMolDescriptors.CalcMolFormula(m), Descriptors.ExactMolWt(m)
    except Exception:
        return None, None


def load_catalog_ik14_sets():
    t0 = time.time()
    cats = {}

    # 1. v2 pool
    p_pool = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet"
    df_pool = pd.read_parquet(p_pool)
    col_ik = "key" if "key" in df_pool.columns else [c for c in df_pool.columns if "ik14" in c.lower() or "scorer_key" in c.lower() or "inchikey" in c.lower()][0]
    cats["v2_pool"] = set(df_pool[col_ik].dropna().astype(str).str[:14])
    print(f"[load] v2_pool ({col_ik}): {len(cats['v2_pool']):,} keys ({time.time()-t0:.1f}s)")

    # 2. train_structs
    p_tr = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/train_structs.parquet"
    df_tr = pd.read_parquet(p_tr)
    col_ik_tr = "inchikey14" if "inchikey14" in df_tr.columns else ("key" if "key" in df_tr.columns else [c for c in df_tr.columns if "ik14" in c.lower() or "scorer_key" in c.lower() or "inchikey" in c.lower()][0])
    cats["train_structs"] = set(df_tr[col_ik_tr].dropna().astype(str).str[:14])
    print(f"[load] train_structs ({col_ik_tr}): {len(cats['train_structs']):,} keys")

    # 3. natural_products.parquet (LOTUS + NPAtlas)
    p_np = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-natural-product-knowledge-table/natural_products.parquet"
    df_np = pd.read_parquet(p_np)
    cats["natural_products_all"] = set(df_np["ik14"].dropna().astype(str).str[:14])
    cats["natural_products_lotus"] = set(df_np.loc[df_np["in_lotus"] == True, "ik14"].dropna().astype(str).str[:14])
    cats["natural_products_npatlas"] = set(df_np.loc[df_np["in_npatlas"] == True, "ik14"].dropna().astype(str).str[:14])
    cats["natural_products_not_in_pool"] = cats["natural_products_all"] - cats["v2_pool"]
    print(
        f"[load] natural_products: all={len(cats['natural_products_all']):,}, "
        f"lotus={len(cats['natural_products_lotus']):,}, npatlas={len(cats['natural_products_npatlas']):,}, "
        f"not_in_pool={len(cats['natural_products_not_in_pool']):,}"
    )

    # 4. PubChemLite
    p_pcl = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-attributed-v4g-reproduction-assets/casmi26-pubchemlite-cc0-candidate-fingerprints/pubchemlite_meta.pkl"
    with open(p_pcl, "rb") as fh:
        pcl = pickle.load(fh)
    cats["pubchemlite"] = set(str(k)[:14] for k in pcl["keys"])
    cats["pubchemlite_not_in_pool"] = cats["pubchemlite"] - cats["v2_pool"]
    print(f"[load] pubchemlite: {len(cats['pubchemlite']):,} (not_in_pool={len(cats['pubchemlite_not_in_pool']):,})")

    # 5. delta_pc & growth_pc
    d_pc = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-pubchem-popularity-prior"
    delta_ik = np.load(f"{d_pc}/delta_pc_ik14.npy", allow_pickle=True)
    growth_ik = np.load(f"{d_pc}/growth_pc_ik14.npy", allow_pickle=True)
    cats["delta_pc"] = set(str(x.decode() if isinstance(x, bytes) else x)[:14] for x in delta_ik)
    cats["growth_pc"] = set(str(x.decode() if isinstance(x, bytes) else x)[:14] for x in growth_ik)
    print(f"[load] delta_pc={len(cats['delta_pc']):,}, growth_pc={len(cats['growth_pc']):,}")

    # Also return df_np for formula-indexed stats
    return cats, df_np


def check_pubchem105m_mass_window(miss_rows, ppm=15.0):
    """
    Search 105M PubChem mmap (pc_mass, pc_off, pc_smiles) within +/- ppm (floor 5 mDa)
    for each missing molecule's exact mass; convert matched SMILES in mass window to IK14
    ONLY up to a safe cap, or better: filter by exact formula first (much faster!) then IK14.
    """
    d_pc = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-pubchem-popularity-prior"
    pc_mass = np.load(f"{d_pc}/pc_mass.npy", mmap_mode="r")
    pc_off = np.load(f"{d_pc}/pc_off.npy", mmap_mode="r")
    pc_smiles = np.load(f"{d_pc}/pc_smiles.npy", mmap_mode="r")
    pc_np = np.load(f"{d_pc}/pc_np.npy", mmap_mode="r")
    pc_lotus = np.load(f"{d_pc}/pc_lotus_refs.npy", mmap_mode="r")
    pc_lsid = np.load(f"{d_pc}/pc_lsid.npy", mmap_mode="r")
    N = len(pc_mass)
    print(f"[pc105m] loaded mmap N={N:,}, sorted={bool(pc_mass[0] <= pc_mass[N//2] <= pc_mass[-1])}")

    found_exact = 0
    found_np_flag = 0
    found_lotus_ref = 0
    found_lsid_ge1 = 0
    cand_counts = []
    formula_cand_counts = []
    hit_details = []

    t0 = time.time()
    for i, r in enumerate(miss_rows):
        m_val = float(r["exact_mass"])
        ik14 = r["ik14"]
        form = r["formula"]
        tol = max(m_val * ppm * 1e-6, 0.003)
        lo = int(np.searchsorted(pc_mass, m_val - tol, side="left"))
        hi = int(np.searchsorted(pc_mass, m_val + tol, side="right"))
        n_win = hi - lo
        cand_counts.append(n_win)
        # If mass window is huge (>25000), narrow to 5 ppm or 2 mDa for exact check
        if n_win > 25000:
            tol2 = max(m_val * 5.0 * 1e-6, 0.0015)
            lo2 = int(np.searchsorted(pc_mass, m_val - tol2, side="left"))
            hi2 = int(np.searchsorted(pc_mass, m_val + tol2, side="right"))
        else:
            lo2, hi2 = lo, hi

        hit = False
        hit_meta = {}
        n_form_match = 0
        # Read smiles bytes slice
        if hi2 > lo2 and (hi2 - lo2) <= 30000:
            offs = pc_off[lo2:hi2 + 1] if hi2 < N else np.append(pc_off[lo2:hi2], len(pc_smiles))
            base = int(offs[0])
            blob = bytes(pc_smiles[base:int(offs[-1])])
            for j in range(hi2 - lo2):
                s = blob[int(offs[j]) - base:int(offs[j + 1]) - base].decode("ascii", errors="ignore")
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                if form is not None:
                    f_cand = rdMolDescriptors.CalcMolFormula(mol)
                    if f_cand != form:
                        continue
                    n_form_match += 1
                k = MolToInchiKey(mol)[:14]
                if k == ik14:
                    hit = True
                    idx = lo2 + j
                    hit_meta = {
                        "pc_np": int(pc_np[idx]),
                        "pc_lotus_refs": int(pc_lotus[idx]),
                        "pc_lsid": float(pc_lsid[idx]),
                    }
                    # keep counting formula matches? skip remaining for speed if >2000
                    if hi2 - lo2 > 2000:
                        break
        formula_cand_counts.append(n_form_match)
        if hit:
            found_exact += 1
            if hit_meta.get("pc_np", 0) > 0:
                found_np_flag += 1
            if hit_meta.get("pc_lotus_refs", 0) > 0:
                found_lotus_ref += 1
            if hit_meta.get("pc_lsid", 0.0) >= 0.69:  # >= 2 substances
                found_lsid_ge1 += 1
        hit_details.append({"molecule_id": r["molecule_id"], "ik14": ik14, "n_win": n_win, "hit": hit, **hit_meta})
        if (i + 1) % 50 == 0 or (i + 1) == len(miss_rows):
            print(f"[pc105m] {i+1}/{len(miss_rows)} checked, hits={found_exact}, elapsed={time.time()-t0:.1f}s")

    return {
        "n_checked": len(miss_rows),
        "found_in_pc105m": found_exact,
        "hit_rate": round(found_exact / max(1, len(miss_rows)), 4),
        "found_with_pc_np_gt0": found_np_flag,
        "found_with_pc_lotus_refs_gt0": found_lotus_ref,
        "found_with_lsid_ge069": found_lsid_ge1,
        "median_mass_window_cands": int(np.median(cand_counts)) if cand_counts else 0,
        "p90_mass_window_cands": int(np.percentile(cand_counts, 90)) if cand_counts else 0,
        "median_formula_cands": int(np.median(formula_cand_counts)) if formula_cand_counts else 0,
    }


def main():
    cats, df_np = load_catalog_ik14_sets()

    # ---------- 1. CV5.0 misses ----------
    m50 = pd.read_parquet(f"{ROOT}/experiments/cv50_ruler/cv50_molecules.parquet")
    s50 = pd.read_parquet(f"{ROOT}/experiments/cv50_ruler/cv50_top25_slates.parquet")
    active_mids = set(s50["molecule_id"].unique())
    hit_mids = set(s50.loc[s50["label"] == 1, "molecule_id"].unique())
    miss_mids_active = active_mids - hit_mids
    dropped_mids = set(m50["molecule_id"].unique()) - active_mids

    print(
        f"\n[CV5.0] total_mols={len(m50)}, active_in_slates={len(active_mids)}, "
        f"R@25_hits={len(hit_mids)}, active_misses={len(miss_mids_active)}, dropped_no_slate={len(dropped_mids)}"
    )

    m50_miss = m50[m50["molecule_id"].isin(miss_mids_active)].copy()
    m50_rows = []
    for _, row in m50_miss.iterrows():
        form, em = smi_to_formula_mass(row["truth_smiles"])
        ik = str(row["molecule_id"])[:14]
        ik_smi = smi_to_ik14(row["truth_smiles"])
        m50_rows.append({
            "molecule_id": row["molecule_id"],
            "ik14": ik_smi or ik,
            "mid_eq_ik14": (ik == ik_smi),
            "fold": row["fold"],
            "polarity": row["polarity"],
            "e180_only": bool(row["e180_only"]),
            "exact_mass": em if em is not None else float(row["q_nm"]),
            "formula": form,
        })

    cv50_cov = {}
    for cname, cset in cats.items():
        n_hit = sum(1 for r in m50_rows if r["ik14"] in cset)
        cv50_cov[cname] = {"hits": n_hit, "of": len(m50_rows), "rate": round(n_hit / max(1, len(m50_rows)), 4)}
    # Union of natural_products + pubchemlite + delta_pc + growth_pc outside v2_pool
    non_pool_union = cats["natural_products_all"] | cats["pubchemlite"] | cats["delta_pc"] | cats["growth_pc"]
    n_non_pool = sum(1 for r in m50_rows if (r["ik14"] not in cats["v2_pool"]) and (r["ik14"] in non_pool_union))
    cv50_cov["non_pool_small_catalogs_union_new_hits"] = {"hits": n_non_pool, "of": len(m50_rows)}

    # Breakdown by fold
    by_fold = {}
    for fld in sorted(set(r["fold"] for r in m50_rows)):
        sub = [r for r in m50_rows if r["fold"] == fld]
        by_fold[fld] = {
            "n_miss": len(sub),
            "in_v2_pool": sum(1 for r in sub if r["ik14"] in cats["v2_pool"]),
            "in_natural_products": sum(1 for r in sub if r["ik14"] in cats["natural_products_all"]),
            "in_np_not_pool": sum(1 for r in sub if r["ik14"] in cats["natural_products_not_in_pool"]),
            "in_pubchemlite": sum(1 for r in sub if r["ik14"] in cats["pubchemlite"]),
            "in_pcl_not_pool": sum(1 for r in sub if r["ik14"] in cats["pubchemlite_not_in_pool"]),
            "in_train_structs": sum(1 for r in sub if r["ik14"] in cats["train_structs"]),
        }

    # ---------- 2. np246_base_fp25 misses ----------
    np100 = pd.read_parquet(f"{ROOT}/experiments/cv41_ruler/np246_top100_enriched_fp32.parquet")
    # Also load np246 truth table to know the 16 truths outside Top-100!
    p_np_bench = f"{ROOT}/notebooks/repro/strongest-0.517/input/datasets/casmi26-natural-product-panel-benchmark"
    np_bench_files = os.listdir(p_np_bench) if os.path.exists(p_np_bench) else []
    print(f"\n[np246] top100 mols={np100['molecule_id'].nunique()}, bench_files={np_bench_files}")

    # Check Top-25 vs Top-26..100 vs Outside-Top-100
    top25 = np100[np100["fpnet_rank"] <= 25]
    top25_hits = set(top25.loc[top25["is_truth"] == 1, "molecule_id"].unique())
    top100_hits = set(np100.loc[np100["is_truth"] == 1, "molecule_id"].unique())
    top26_100_hits = top100_hits - top25_hits
    outside_100_mids = set(np100["molecule_id"].unique()) - top100_hits
    print(f"[np246] R@25={len(top25_hits)}, R@26..100={len(top26_100_hits)}, outside_100={len(outside_100_mids)}")

    # Extract truth metadata for np246 misses (from np_panel benchmark or card1 cache)
    np246_miss_rows = []
    # Check bench files for truth smiles
    truth_map = {}
    for fn in np_bench_files:
        if fn.endswith(".parquet") or fn.endswith(".csv"):
            fp = os.path.join(p_np_bench, fn)
            try:
                dfb = pd.read_parquet(fp) if fn.endswith(".parquet") else pd.read_csv(fp)
                cols = set(dfb.columns)
                if "molecule_id" in cols and ("smiles" in cols or "truth_smiles" in cols or "scorer_key" in cols):
                    scol = "truth_smiles" if "truth_smiles" in cols else ("smiles" if "smiles" in cols else None)
                    kcol = "scorer_key" if "scorer_key" in cols else ("ik14" if "ik14" in cols else None)
                    if scol or kcol:
                        print(f"[np246] found truth table {fn}: {dfb.shape} cols={list(dfb.columns)[:12]}")
                        for _, rr in dfb.iterrows():
                            mid = str(rr["molecule_id"])
                            if mid not in truth_map:
                                truth_map[mid] = {
                                    "smiles": rr[scol] if scol else None,
                                    "ik14": str(rr[kcol])[:14] if kcol else None,
                                }
            except Exception as e:
                print(f"[np246] skip {fn}: {e}")

    # Also check card1_np246_top100_cache.pkl
    with open(f"{ROOT}/experiments/s33_research/card1_np246_top100_cache.pkl", "rb") as fh:
        c1 = pickle.load(fh)
    print(f"[card1_cache] type={type(c1)}, keys={list(c1.keys())[:10] if isinstance(c1, dict) else len(c1)}")

    # Gather exact rows for top26..100 truths from np100 directly
    t26_df = np100[(np100["molecule_id"].isin(top26_100_hits)) & (np100["is_truth"] == 1)]
    t26_info = {
        "n_mols": len(t26_df),
        "in_pool": int(t26_df["in_pool"].sum()),
        "fpnet_rank_median": float(t26_df["fpnet_rank"].median()),
        "fpnet_rank_p90": float(t26_df["fpnet_rank"].quantile(0.9)),
        "in_natural_products": int(t26_df["scorer_key"].str[:14].isin(cats["natural_products_all"]).sum()),
        "in_pubchemlite": int(t26_df["scorer_key"].str[:14].isin(cats["pubchemlite"]).sum()),
        "d2_rank_le25_count": 0,
        "dnx_rank_le25_count": 0,
        "blend_d2_dnx_rank_le25_count": 0,
    }
    # Quick oracle check: among those 33 top-26..100 truths, how many jump into Top-25 if ranked by d2, dnx, or blend?!
    for mid in top26_100_hits:
        sub = np100[np100["molecule_id"] == mid]
        for col, key in [
            ("d2_ll_fp32", "d2_rank_le25_count"),
            ("dnx_2seed_fp32", "dnx_rank_le25_count"),
            ("blend_d2_05dnx", "blend_d2_dnx_rank_le25_count"),
        ]:
            rk = sub[col].rank(ascending=False, method="min")
            tr_rk = rk[sub["is_truth"] == 1].min()
            if tr_rk <= 25:
                t26_info[key] += 1

    # For outside_100_mids, get truth IK14 / smiles from truth_map or exact_mass from np100
    for mid in sorted(outside_100_mids):
        sub = np100[np100["molecule_id"] == mid]
        em_approx = float(sub["exact_mass"].median())
        tm = truth_map.get(mid, {})
        smi = tm.get("smiles")
        ik = tm.get("ik14") or (smi_to_ik14(smi) if smi else None)
        form, em = smi_to_formula_mass(smi) if smi else (None, em_approx)
        np246_miss_rows.append({
            "molecule_id": mid,
            "ik14": ik,
            "formula": form,
            "exact_mass": em if em is not None else em_approx,
        })

    np246_out100_cov = {}
    valid_out = [r for r in np246_miss_rows if r["ik14"] is not None]
    for cname, cset in cats.items():
        n_hit = sum(1 for r in valid_out if r["ik14"] in cset)
        np246_out100_cov[cname] = {"hits": n_hit, "of": len(valid_out)}

    # ---------- 3. PubChem 105M mass-window check on CV5.0 misses (all 240!) and np246 outside-100 ----------
    print("\n[pc105m] Checking CV5.0 misses against 105M PubChem mmap...")
    pc_cv50 = check_pubchem105m_mass_window(m50_rows, ppm=15.0)
    pc_np246_out100 = check_pubchem105m_mass_window(valid_out, ppm=15.0) if valid_out else {}

    # ---------- 4. Check natural_products.parquet formula-bucket stats ----------
    np_not_pool_df = df_np[~df_np["ik14"].isin(cats["v2_pool"])]
    np_not_pool_size = len(np_not_pool_df)
    lotus_only_not_pool = len(np_not_pool_df[np_not_pool_df["in_lotus"] == True])

    res = {
        "cv50_summary": {
            "total_mols": len(m50),
            "active_in_slates": len(active_mids),
            "r25_hits": len(hit_mids),
            "active_misses": len(m50_rows),
            "dropped_no_slate": len(dropped_mids),
            "coverage_by_catalog": cv50_cov,
            "coverage_by_fold": by_fold,
            "pubchem_105m_coverage": pc_cv50,
        },
        "np246_summary": {
            "total_mols": int(np100["molecule_id"].nunique()),
            "r25_hits": len(top25_hits),
            "r26_100_hits": len(top26_100_hits),
            "outside_100_misses": len(outside_100_mids),
            "top26_100_rescue_potential": t26_info,
            "outside_100_valid_truths": len(valid_out),
            "outside_100_coverage_by_catalog": np246_out100_cov,
            "outside_100_pubchem_105m": pc_np246_out100,
        },
        "catalog_sizes": {
            "v2_pool": len(cats["v2_pool"]),
            "natural_products_all": len(cats["natural_products_all"]),
            "natural_products_not_in_pool": np_not_pool_size,
            "lotus_not_in_pool": lotus_only_not_pool,
            "pubchemlite_not_in_pool": len(cats["pubchemlite_not_in_pool"]),
        },
    }

    with open(OUT_JSON, "w") as fh:
        json.dump(res, fh, indent=2)
    print(f"\n[DONE] Saved {OUT_JSON}")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
