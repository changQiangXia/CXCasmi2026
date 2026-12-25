#!/usr/bin/env python3
"""Step 1 of S26-FwdResid-SlateDiff Pilot:
Materialize exact Six-Panel Union Blacklist, scaffold-disjoint clean group splits
(12,000 train / 3,000 5-fold dev / 4,873 reserved), hard-isomer training & dev slates,
and pre-registered panel S20-candidate-overlap tertiles for Criterion #11.

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and ALL existing caches.
Writes exclusively to `experiments/s26_fwdresid_slatediff/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.cv42_build_ruler import is_sealed_key
from src.s20_xphys_model import select_diverse_spec_indices

S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"
DS_ROOT = ROOT / "notebooks/repro/strongest-0.517/input/datasets"
NP_DIR = DS_ROOT / "dmitriigluzdov-casmi26-natural-product-panel-benchmark"
F0_SPLIT = DS_ROOT / "dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet"
D2_SPLIT = ROOT / "experiments/public-intel/d2/cache/split.parquet"

OUT_DIR = ROOT / "experiments/s26_fwdresid_slatediff"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _murcko_worker(smis: list[str]) -> list[str]:
    RDLogger.DisableLog("rdApp.*")
    out = []
    for s in smis:
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                out.append(f"BAD:{s}")
                continue
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
            out.append(sc if sc else f"ACYCLIC")
        except Exception:
            out.append(f"ERR:{s}")
    return out


def compute_scaffolds_parallel(smis: list[str], n_workers: int = 10) -> list[str]:
    if not smis:
        return []
    chunk = max(1, (len(smis) + n_workers - 1) // n_workers)
    chunks = [smis[i : i + chunk] for i in range(0, len(smis), chunk)]
    out: list[str] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_murcko_worker, chunks):
            out.extend(res)
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(20261207)

    # 1. Exact six-panel union blacklist (truth + ALL candidates across cb, hard, np1500, tof2k, NP250, sealed20)
    panels = cv3.load_base_panels()
    panel_keys: dict[str, set[str]] = {}
    for pn in ("cb", "hard", "np1500", "tof2k"):
        df = panels[pn]
        ks = set(df["metric_key"].astype(str))
        for c in ("true_scorer_key", "true_key"):
            if c in df.columns:
                ks |= set(df[c].dropna().astype(str))
        panel_keys[pn] = ks

    mc = pd.read_parquet(NP_DIR / "main_candidates.parquet", columns=["molecule", "candidate_key"])
    pc = pd.read_parquet(NP_DIR / "pubchem_candidates.parquet", columns=["molecule", "scorer_key"])
    panel_keys["NP250"] = (
        set(mc["molecule"].astype(str))
        | set(mc["candidate_key"].astype(str))
        | set(pc["molecule"].astype(str))
        | set(pc["scorer_key"].astype(str))
    )

    sp_d2 = pd.read_parquet(D2_SPLIT)
    f0_k = set(pd.read_parquet(F0_SPLIT)["key"].astype(str))
    s20_sub = sp_d2[(sp_d2["fold"].isin(["np", "nplib", "syn", "plusk", "twin"])) & (sp_d2["key"].astype(str).isin(f0_k))]
    s20_sub = s20_sub[s20_sub["key"].astype(str).map(is_sealed_key)]
    panel_keys["sealed20"] = set(s20_sub["key"].astype(str))

    union_keys = sorted(set().union(*panel_keys.values()))
    union_set = set(union_keys)
    bl_sha = hashlib.sha256("\n".join(union_keys).encode("utf-8")).hexdigest()
    (OUT_DIR / "six_panel_blacklist_meta.json").write_text(
        json.dumps(
            {
                "n_union_keys": len(union_keys),
                "union_keys_sha256": bl_sha,
                "per_panel_counts": {k: len(v) for k, v in panel_keys.items()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Step 1] Six-panel union blacklist: {len(union_keys):,} keys (sha={bl_sha[:12]})", flush=True)

    # 2. Load local cache index & filter s20 train_iso_groups strictly
    mols = pd.read_parquet(S19_CACHE / "molecules.parquet")
    mol_keys = mols["key"].astype(str).to_numpy()
    mol_smis = mols["smiles"].astype(str).to_numpy()
    mol_fms = mols["formula"].astype(str).to_numpy()
    mol_mass = mols["mass"].to_numpy(dtype=np.float64)

    s20_idx = np.load(S20_CACHE / "index.npz")
    s20_tr_set = set(int(x) for x in s20_idx["train_mols"].tolist())
    s20_tr_keys = set(mol_keys[int(x)] for x in s20_tr_set)
    iso_off = s20_idx["train_iso_off"]
    iso_mols = s20_idx["train_iso_mols"]
    mol_spec_off = s20_idx["mol_spec_off"]
    mol_spec_ids = s20_idx["mol_spec_ids"]

    sp = np.load(S19_CACHE / "spec_idx.npz")
    sp_aid = sp["adduct_id"]
    sp_len = sp["lengths"]
    sp_tims = sp["is_tims"]
    N_sp = len(sp_aid)
    meta = np.memmap(S19_CACHE / "meta.bin", dtype=np.float32, mode="r", shape=(N_sp, 18))

    # Packed Morgan-2 2048-bit FP for fast hard-regioisomer slate construction
    fp_all = np.load(S19_CACHE / "fp_packed.npy", mmap_mode="r")
    fp_m2_u64 = np.ascontiguousarray(fp_all[:, :256]).view(np.uint64)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    fp_m2_bits = pop_lut[np.ascontiguousarray(fp_all[:, :256])].sum(axis=1).astype(np.float32)

    def tanimoto_batch(q_mol: int, cand_arr: np.ndarray) -> np.ndarray:
        inter = pop_lut[np.bitwise_and(fp_m2_u64[cand_arr], fp_m2_u64[q_mol]).view(np.uint8)].sum(axis=1).astype(np.float32)
        union = fp_m2_bits[cand_arr] + fp_m2_bits[q_mol] - inter
        return inter / np.maximum(union, 1.0)

    bl_mol_idxs = set(int(i) for i in np.flatnonzero(mols["key"].astype(str).isin(union_set).to_numpy()))
    n_orig_groups = len(iso_off) - 1
    clean_groups: list[tuple[int, np.ndarray]] = []
    for g in range(n_orig_groups):
        arr = iso_mols[int(iso_off[g]) : int(iso_off[g + 1])]
        if not any(int(x) in bl_mol_idxs for x in arr):
            clean_groups.append((g, arr.astype(np.int64)))

    clean_mol_ids = sorted({int(x) for _, arr in clean_groups for x in arr})
    print(
        f"[Step 1] Clean formula groups: {len(clean_groups):,} / {n_orig_groups:,} "
        f"({len(clean_mol_ids):,} unique clean mols; >=8: {sum(len(a)>=8 for _,a in clean_groups):,}, "
        f">=16: {sum(len(a)>=16 for _,a in clean_groups):,})",
        flush=True,
    )

    # 3. Compute Bemis-Murcko scaffolds for ALL clean molecules and split scaffold-disjointly
    t_sc = time.time()
    scaf_list = compute_scaffolds_parallel([mol_smis[m] for m in clean_mol_ids], n_workers=10)
    mol_to_scaf = dict(zip(clean_mol_ids, scaf_list))
    print(f"[Step 1] Computed {len(mol_to_scaf):,} Murcko scaffolds in {time.time()-t_sc:.1f}s", flush=True)

    # Assign each clean group a primary scaffold cluster key:
    # Use Union-Find over non-trivial ring scaffolds (exclude generic 'ACYCLIC' and plain benzene 'c1ccccc1'
    # from merging unrelated formula groups, while still tracking exact overlap!).
    # Wait: let's check ring scaffolds; better yet, cluster each group by its modal non-acyclic scaffold
    # (or exact formula if purely acyclic) so train/dev never share a modal ring scaffold!
    scaf_to_groups: dict[str, list[int]] = defaultdict(list)
    grp_primary_scaf: list[str] = []
    for local_gi, (orig_g, arr) in enumerate(clean_groups):
        counts: dict[str, int] = defaultdict(int)
        for m in arr:
            sc = mol_to_scaf[int(m)]
            if sc != "ACYCLIC":
                counts[sc] += 1
        if counts:
            # Dominant ring scaffold of the formula group (deterministic tie-break)
            prim = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        else:
            prim = f"ACYCLIC_F:{mol_fms[int(arr[0])]}"
        grp_primary_scaf.append(prim)
        scaf_to_groups[prim].append(local_gi)

    # Shuffle scaffold clusters deterministically and assign into:
    # train (12,000 groups), dev (3,000 groups, 5 nested folds), reserved (remaining ~4,873)
    clusters = list(scaf_to_groups.items())
    # Sort descending by size for largest clusters, then deterministic shuffle of remaining so sizes are exact & balanced across K>=16
    order_c = rng.permutation(len(clusters))
    train_g: list[int] = []
    dev_g: list[int] = []
    res_g: list[int] = []
    for ci in order_c:
        _, gidxs = clusters[int(ci)]
        # Assign entire scaffold cluster to one split!
        if len(dev_g) < 3000 and (len(dev_g) + len(gidxs) <= 3050):
            dev_g.extend(gidxs)
        elif len(train_g) < 12000 and (len(train_g) + len(gidxs) <= 12050):
            train_g.extend(gidxs)
        else:
            res_g.extend(gidxs)

    # Trim / balance if slight overshoot while preserving strict cluster integrity
    train_set_scaf = {grp_primary_scaf[g] for g in train_g}
    dev_set_scaf = {grp_primary_scaf[g] for g in dev_g}
    res_set_scaf = {grp_primary_scaf[g] for g in res_g}
    assert len(train_set_scaf & dev_set_scaf) == 0, "Primary scaffold leakage between train and dev!"
    assert len(train_set_scaf & res_set_scaf) == 0, "Primary scaffold leakage between train and reserved!"
    assert len(dev_set_scaf & res_set_scaf) == 0, "Primary scaffold leakage between dev and reserved!"

    # Partition dev scaffold clusters into 5 nested dev folds (0..4)
    dev_clusters: dict[str, list[int]] = defaultdict(list)
    for g in dev_g:
        dev_clusters[grp_primary_scaf[g]].append(g)
    dev_fold_by_g: dict[int, int] = {}
    fold_counts = [0] * 5
    for sc, gidxs in sorted(dev_clusters.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(fold_counts))
        for g in gidxs:
            dev_fold_by_g[g] = f
        fold_counts[f] += len(gidxs)

    # Verify ZERO molecule overlap across splits AND ZERO blacklisted molecules
    tr_mols = {int(x) for g in train_g for x in clean_groups[g][1]}
    dv_mols = {int(x) for g in dev_g for x in clean_groups[g][1]}
    rs_mols = {int(x) for g in res_g for x in clean_groups[g][1]}
    assert len(tr_mols & dv_mols) == 0
    assert len(tr_mols & rs_mols) == 0
    assert len(dv_mols & rs_mols) == 0
    assert len((tr_mols | dv_mols | rs_mols) & bl_mol_idxs) == 0

    def _select_query_specs(mi: int, max_specs: int = 4) -> list[int]:
        s0, s1 = int(mol_spec_off[mi]), int(mol_spec_off[mi + 1])
        sids = [int(x) for x in mol_spec_ids[s0:s1] if int(sp_len[int(x)]) >= 2]
        if not sids:
            return []
        # Prefer timsTOF spectra when molecule has >=4 timsTOF spectra, otherwise keep full diversity
        tims_sids = [s for s in sids if int(sp_tims[s]) > 0]
        use = tims_sids if len(tims_sids) >= 2 else sids
        aids = [int(sp_aid[s]) for s in use]
        pols = [1 if float(meta[s, 7]) >= 0.0 else -1 for s in use]
        ces = [float(meta[s, 2]) * 100.0 for s in use]
        bpis = [(float(meta[s, 8]) * 8.0) if float(meta[s, 9]) > 0.5 else 0.0 for s in use]
        sel = select_diverse_spec_indices(aids, pols, ces, bpis, max_specs=max_specs, rng=None)
        return [use[j] for j in sel]

    def _build_slates_for_groups(g_indices: list[int], split_name: str, is_dev: bool) -> pd.DataFrame:
        # Categorize by group size
        ge16 = [g for g in g_indices if len(clean_groups[g][1]) >= 16]
        m8_15 = [g for g in g_indices if 8 <= len(clean_groups[g][1]) < 16]
        m4_7 = [g for g in g_indices if 4 <= len(clean_groups[g][1]) < 8]

        # Prioritize timsTOF / MW>=450 in the K=4..7 bucket
        def _grp_prio(g: int) -> tuple[float, int]:
            arr = clean_groups[g][1]
            rep = int(arr[0])
            s0, s1 = int(mol_spec_off[rep]), int(mol_spec_off[rep + 1])
            has_t = int(np.any(sp_tims[mol_spec_ids[s0:s1]] > 0))
            return (-(has_t * 2.0 + (1.0 if mol_mass[rep] >= 450.0 else 0.0) + len(arr) * 0.05), g)

        m4_7_sorted = sorted(m4_7, key=_grp_prio)
        m4_7_use = m4_7_sorted[: (400 if is_dev else 1800)]

        rows = []
        slate_counter = 0
        specs_cfg = [
            (ge16, 2 if is_dev else 4, 25),
            (m8_15, 2 if is_dev else 2, 16),
            (m4_7_use, 1, 8),
        ]
        for g_list, q_per_grp, k_cap in specs_cfg:
            for g in g_list:
                orig_g, arr = clean_groups[g]
                sz = len(arr)
                # Filter valid queries (have >=1 spectrum with >=2 peaks)
                valid_qs = []
                for m in arr:
                    sids = _select_query_specs(int(m), max_specs=4)
                    if sids:
                        valid_qs.append((int(m), sids))
                if not valid_qs:
                    continue
                # Prefer queries with timsTOF spectra & multiple spectra
                valid_qs.sort(
                    key=lambda t: (
                        -sum(int(sp_tims[s]) > 0 for s in t[1]),
                        -len(t[1]),
                        int(rng.integers(0, 1_000_000)),
                    )
                )
                chosen_qs = valid_qs[: min(q_per_grp, len(valid_qs))]
                for q_mol, q_sids in chosen_qs:
                    others = arr[arr != q_mol]
                    K = min(k_cap, sz)
                    n_dec = K - 1
                    if len(others) <= n_dec:
                        decs = others.copy()
                    else:
                        # 70% hardest Morgan-2 Tanimoto regioisomers + 30% random same-formula isomers
                        tans = tanimoto_batch(q_mol, others)
                        n_hard = int(round(0.70 * n_dec))
                        n_rand = n_dec - n_hard
                        ord_t = np.argsort(-tans, kind="mergesort")
                        hard_dec = others[ord_t[:n_hard]]
                        rem = others[ord_t[n_hard:]]
                        rand_dec = rng.choice(rem, size=n_rand, replace=False) if n_rand > 0 else np.empty(0, dtype=np.int64)
                        decs = np.concatenate([hard_dec, rand_dec])
                    cands = np.concatenate([np.array([q_mol], dtype=np.int64), decs])
                    perm = rng.permutation(len(cands))
                    cands_p = cands[perm]
                    true_pos = int(np.flatnonzero(cands_p == q_mol)[0])
                    # Strict zero-blacklist assert on every single candidate!
                    for c_mi in cands_p:
                        assert int(c_mi) not in bl_mol_idxs, f"BLACKLIST LEAK: {c_mi}"
                        assert mol_keys[int(c_mi)] not in union_set, f"BLACKLIST KEY LEAK: {mol_keys[int(c_mi)]}"
                    rows.append(
                        dict(
                            slate_id=f"{split_name}_{slate_counter:05d}",
                            split=split_name,
                            orig_group_id=int(orig_g),
                            local_group_id=int(g),
                            dev_fold=int(dev_fold_by_g[g]) if is_dev else -1,
                            query_mol_idx=int(q_mol),
                            query_key=str(mol_keys[q_mol]),
                            query_scaffold=str(mol_to_scaf[q_mol]),
                            group_primary_scaffold=str(grp_primary_scaf[g]),
                            formula=str(mol_fms[q_mol]),
                            mass=float(mol_mass[q_mol]),
                            K=int(len(cands_p)),
                            true_pos=int(true_pos),
                            n_specs=int(len(q_sids)),
                            n_tims_specs=int(sum(int(sp_tims[s]) > 0 for s in q_sids)),
                            cand_mol_idxs=[int(x) for x in cands_p.tolist()],
                            spec_ids=[int(s) for s in q_sids],
                        )
                    )
                    slate_counter += 1
        return pd.DataFrame(rows)

    train_slates = _build_slates_for_groups(train_g, "train", is_dev=False)
    dev_slates = _build_slates_for_groups(dev_g, "dev", is_dev=True)

    # Extra sanity check: exact zero molecule key overlap between train_slates, dev_slates, and 6-panel blacklist
    tr_slate_keys = {mol_keys[m] for lst in train_slates["cand_mol_idxs"] for m in lst}
    dv_slate_keys = {mol_keys[m] for lst in dev_slates["cand_mol_idxs"] for m in lst}
    assert len(tr_slate_keys & union_set) == 0
    assert len(dv_slate_keys & union_set) == 0
    assert len(tr_slate_keys & dv_slate_keys) == 0

    train_slates.to_parquet(OUT_DIR / "train_slates.parquet", index=False)
    dev_slates.to_parquet(OUT_DIR / "dev_slates.parquet", index=False)

    # 4. Pre-register panel S20-candidate-overlap tertiles for Criterion #11
    ov_rows = []
    for pn in ("cb", "hard", "np1500", "tof2k"):
        df = panels[pn]
        p_rows = []
        for mid, g in df.groupby("molecule_id", sort=False):
            mkeys = g["metric_key"].astype(str).tolist()
            n_in = sum(1 for k in mkeys if k in s20_tr_keys)
            tk_col = "true_scorer_key" if "true_scorer_key" in g.columns else "true_key"
            tk = str(g[tk_col].iloc[0])
            p_rows.append(
                dict(
                    panel=pn,
                    molecule_id=str(mid),
                    fold=int(g["fold"].iloc[0]),
                    true_key=tk,
                    truth_in_s20_train=int(tk in s20_tr_keys),
                    K=len(mkeys),
                    n_cands_in_s20_train=n_in,
                    frac_cands_in_s20_train=float(n_in / max(len(mkeys), 1)),
                )
            )
        pdf = pd.DataFrame(p_rows)
        # Rank-based exact equal-size tertiles (0=lowest overlap, 1=mid, 2=highest overlap)
        ranks = pdf["frac_cands_in_s20_train"].rank(method="first").to_numpy()
        pdf["overlap_tertile"] = np.minimum(2, ((ranks - 1) * 3 // len(pdf)).astype(int))
        ov_rows.append(pdf)
    ov_df = pd.concat(ov_rows, ignore_index=True)
    ov_df.to_parquet(OUT_DIR / "panel_overlap_metadata.parquet", index=False)

    # 5. Write clean_manifest.json with full audit stats
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 2),
        "six_panel_blacklist_keys": len(union_keys),
        "six_panel_blacklist_sha256": bl_sha,
        "local_cache_blacklisted_mols": len(bl_mol_idxs),
        "orig_train_iso_groups": n_orig_groups,
        "fully_clean_groups": len(clean_groups),
        "fully_clean_groups_ge8": int(sum(len(a) >= 8 for _, a in clean_groups)),
        "fully_clean_groups_ge16": int(sum(len(a) >= 16 for _, a in clean_groups)),
        "split_group_counts": {
            "train": len(train_g),
            "dev": len(dev_g),
            "reserved": len(res_g),
            "dev_fold_group_counts": fold_counts,
        },
        "zero_leakage_assertions": {
            "train_vs_blacklist_keys": 0,
            "dev_vs_blacklist_keys": 0,
            "train_vs_dev_mol_keys": 0,
            "train_vs_dev_primary_scaffolds": 0,
            "train_vs_reserved_primary_scaffolds": 0,
        },
        "train_slates": {
            "n_slates": int(len(train_slates)),
            "n_unique_mols": len(tr_slate_keys),
            "k_ge16": int((train_slates["K"] >= 16).sum()),
            "k_8_to_15": int(((train_slates["K"] >= 8) & (train_slates["K"] < 16)).sum()),
            "k_4_to_7": int((train_slates["K"] < 8).sum()),
            "mean_K": round(float(train_slates["K"].mean()), 2),
            "mean_specs": round(float(train_slates["n_specs"].mean()), 2),
            "frac_with_tims": round(float((train_slates["n_tims_specs"] > 0).mean()), 4),
        },
        "dev_slates": {
            "n_slates": int(len(dev_slates)),
            "n_unique_mols": len(dv_slate_keys),
            "k_ge16": int((dev_slates["K"] >= 16).sum()),
            "k_8_to_15": int(((dev_slates["K"] >= 8) & (dev_slates["K"] < 16)).sum()),
            "k_4_to_7": int((dev_slates["K"] < 8).sum()),
            "mean_K": round(float(dev_slates["K"].mean()), 2),
            "by_dev_fold": {int(k): int(v) for k, v in dev_slates["dev_fold"].value_counts().sort_index().items()},
        },
        "panel_overlap_tertiles": {
            pn: {
                int(t): {
                    "n": int((g["overlap_tertile"] == t).sum()),
                    "mean_frac_in_s20_train": round(float(g.loc[g["overlap_tertile"] == t, "frac_cands_in_s20_train"].mean()), 4),
                }
                for t in (0, 1, 2)
            }
            for pn, g in ov_df.groupby("panel")
        },
    }
    (OUT_DIR / "clean_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
