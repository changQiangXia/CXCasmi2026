#!/usr/bin/env python3
"""Build Zero-Leakage CSR Graph + 128-Atom Cleavage + Real-Isomer Index Cache for `S20-XPhys-Net`.

Reuses `data/s19_h1p_cache/` (exact float64 spectra, 29 adducts, 100% Zero-NIST, triple-blind splits:
train=269,090, val1000=1,000, blind_holdout=4,105).

Stores compact flat mmap-friendly binary arrays in `data/s20_xphys_cache/` (~1.5 GB) so RTX 4080
training has ZERO CPU/RDKit bottleneck.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s20_xphys_physics import MAX_ATOMS, MAX_FRAGS, smiles_to_graph_and_cleavage

S19_CACHE = ROOT / "data/s19_h1p_cache"
OUT_DIR = ROOT / "data/s20_xphys_cache"
N_WORKERS = 10
CHUNK_SIZE = 2000


def _worker_chunk(smiles_chunk: list[str]) -> dict:
    a_cat_l, a_num_l = [], []
    e_src_l, e_dst_l, e_cat_l, e_cost_l = [], [], [], []
    f_lo_l, f_hi_l, f_mass_l, f_cost_l, f_depth_l = [], [], [], [], []
    na_arr = np.zeros(len(smiles_chunk), dtype=np.int32)
    ne_arr = np.zeros(len(smiles_chunk), dtype=np.int32)
    nf_arr = np.zeros(len(smiles_chunk), dtype=np.int32)
    nr_arr = np.zeros(len(smiles_chunk), dtype=np.int16)
    tm_arr = np.zeros(len(smiles_chunk), dtype=np.float64)
    n_fail = 0

    for i, smi in enumerate(smiles_chunk):
        rec = smiles_to_graph_and_cleavage(smi, max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        if rec is None:
            n_fail += 1
            rec = smiles_to_graph_and_cleavage("C", max_atoms=MAX_ATOMS, max_frags=MAX_FRAGS)
        na_arr[i] = rec["n_atoms"]
        ne_arr[i] = rec["n_edges"]
        nf_arr[i] = rec["n_frags"]
        nr_arr[i] = rec["n_rings"]
        tm_arr[i] = rec["tot_mass"]
        a_cat_l.append(rec["atom_cat"])
        a_num_l.append(rec["atom_num"])
        if rec["n_edges"] > 0:
            e_src_l.append(rec["edge_src"])
            e_dst_l.append(rec["edge_dst"])
            e_cat_l.append(rec["edge_cat"])
            e_cost_l.append(rec["edge_cost"])
        f_lo_l.append(rec["frag_lo"])
        f_hi_l.append(rec["frag_hi"])
        f_mass_l.append(rec["frag_mass"])
        f_cost_l.append(rec["frag_cost"])
        f_depth_l.append(rec["frag_depth"])

    return {
        "na": na_arr,
        "ne": ne_arr,
        "nf": nf_arr,
        "nr": nr_arr,
        "tm": tm_arr,
        "n_fail": n_fail,
        "a_cat": np.concatenate(a_cat_l, axis=0),
        "a_num": np.concatenate(a_num_l, axis=0),
        "e_src": np.concatenate(e_src_l, axis=0) if e_src_l else np.zeros(0, dtype=np.uint8),
        "e_dst": np.concatenate(e_dst_l, axis=0) if e_dst_l else np.zeros(0, dtype=np.uint8),
        "e_cat": np.concatenate(e_cat_l, axis=0) if e_cat_l else np.zeros((0, 3), dtype=np.uint8),
        "e_cost": np.concatenate(e_cost_l, axis=0) if e_cost_l else np.zeros(0, dtype=np.float32),
        "f_lo": np.concatenate(f_lo_l, axis=0),
        "f_hi": np.concatenate(f_hi_l, axis=0),
        "f_mass": np.concatenate(f_mass_l, axis=0),
        "f_cost": np.concatenate(f_cost_l, axis=0),
        "f_depth": np.concatenate(f_depth_l, axis=0),
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mols = pd.read_parquet(S19_CACHE / "molecules.parquet")
    assert (mols["mol_idx"].to_numpy() == np.arange(len(mols))).all(), "mol_idx not contiguous 0..M-1"
    M = len(mols)
    smis = mols["smiles"].astype(str).tolist()
    print(f"[s20_cache] Building 128-atom graph + cleavage cache for M={M:,} molecules ({N_WORKERS} workers)...", flush=True)

    chunks = [smis[i : i + CHUNK_SIZE] for i in range(0, M, CHUNK_SIZE)]

    na_all = np.zeros(M, dtype=np.int32)
    ne_all = np.zeros(M, dtype=np.int32)
    nf_all = np.zeros(M, dtype=np.int32)
    nr_all = np.zeros(M, dtype=np.int16)
    tm_all = np.zeros(M, dtype=np.float64)

    f_acat = open(OUT_DIR / "atom_cat.bin", "wb")
    f_anum = open(OUT_DIR / "atom_num.bin", "wb")
    f_esrc = open(OUT_DIR / "edge_src.bin", "wb")
    f_edst = open(OUT_DIR / "edge_dst.bin", "wb")
    f_ecat = open(OUT_DIR / "edge_cat.bin", "wb")
    f_ecost = open(OUT_DIR / "edge_cost.bin", "wb")
    f_flo = open(OUT_DIR / "frag_lo.bin", "wb")
    f_fhi = open(OUT_DIR / "frag_hi.bin", "wb")
    f_fmass = open(OUT_DIR / "frag_mass.bin", "wb")
    f_fcost = open(OUT_DIR / "frag_cost.bin", "wb")
    f_fdepth = open(OUT_DIR / "frag_depth.bin", "wb")

    n_fail_tot = 0
    pos = 0
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        for ci, res in enumerate(ex.map(_worker_chunk, chunks)):
            k = len(res["na"])
            na_all[pos : pos + k] = res["na"]
            ne_all[pos : pos + k] = res["ne"]
            nf_all[pos : pos + k] = res["nf"]
            nr_all[pos : pos + k] = res["nr"]
            tm_all[pos : pos + k] = res["tm"]
            n_fail_tot += int(res["n_fail"])
            pos += k

            f_acat.write(res["a_cat"].tobytes())
            f_anum.write(res["a_num"].tobytes())
            f_esrc.write(res["e_src"].tobytes())
            f_edst.write(res["e_dst"].tobytes())
            f_ecat.write(res["e_cat"].tobytes())
            f_ecost.write(res["e_cost"].tobytes())
            f_flo.write(res["f_lo"].tobytes())
            f_fhi.write(res["f_hi"].tobytes())
            f_fmass.write(res["f_mass"].tobytes())
            f_fcost.write(res["f_cost"].tobytes())
            f_fdepth.write(res["f_depth"].tobytes())

            if (ci + 1) % 25 == 0 or (ci + 1) == len(chunks):
                dt = time.time() - t0
                print(f"  chunk {ci+1}/{len(chunks)} ({pos:,}/{M:,} mols) elapsed={dt:.1f}s ({pos/max(dt,1e-6):.0f} mol/s)", flush=True)

    for fh in (f_acat, f_anum, f_esrc, f_edst, f_ecat, f_ecost, f_flo, f_fhi, f_fmass, f_fcost, f_fdepth):
        fh.close()

    atom_off = np.zeros(M + 1, dtype=np.int64)
    edge_off = np.zeros(M + 1, dtype=np.int64)
    frag_off = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(na_all, out=atom_off[1:])
    np.cumsum(ne_all, out=edge_off[1:])
    np.cumsum(nf_all, out=frag_off[1:])

    # Build fast mol -> spectrum CSR index from S19 cache
    sp = np.load(S19_CACHE / "spec_idx.npz")
    mol_idx_sp = sp["mol_idx"].astype(np.int32)
    order_sp = np.argsort(mol_idx_sp, kind="mergesort").astype(np.int32)
    sorted_m = mol_idx_sp[order_sp]
    counts_sp = np.bincount(sorted_m, minlength=M)
    mol_spec_off = np.zeros(M + 1, dtype=np.int64)
    np.cumsum(counts_sp, out=mol_spec_off[1:])

    # Build STRICT ZERO-LEAKAGE train-only same-formula real-isomer groups (K >= 2)
    splits = mols["split"].astype(str).to_numpy()
    formulas = mols["formula"].astype(str).to_numpy()
    has_spec = counts_sp > 0
    is_train = (splits == "train") & has_spec
    is_val = (splits == "val1000") & has_spec

    fm_to_train: dict[str, list[int]] = {}
    for mi in np.flatnonzero(is_train):
        fm = formulas[mi]
        if fm:
            fm_to_train.setdefault(fm, []).append(int(mi))

    iso_groups = [g for g in fm_to_train.values() if len(g) >= 2]
    iso_groups.sort(key=lambda g: -len(g))
    iso_off = np.zeros(len(iso_groups) + 1, dtype=np.int32)
    iso_mols = []
    for gi, g in enumerate(iso_groups):
        iso_off[gi + 1] = iso_off[gi] + len(g)
        iso_mols.extend(g)
    iso_mols_arr = np.asarray(iso_mols, dtype=np.int32)

    # Zero-leakage assertion: NO val1000 or blind_holdout mol in train_iso_mols!
    assert np.all(splits[iso_mols_arr] == "train"), "LEAKAGE DETECTED in train_iso_mols!"

    # Also build val1000 same-formula diagnostic pairs (using train+val1000 same-formula decoys ONLY; ZERO blind_holdout!)
    fm_to_tv: dict[str, list[int]] = {}
    for mi in np.flatnonzero(is_train | is_val):
        fm = formulas[mi]
        if fm:
            fm_to_tv.setdefault(fm, []).append(int(mi))
    val_mids_iso = []
    val_decoy_off = [0]
    val_decoys = []
    rng = np.random.default_rng(20261207)
    for mi in np.flatnonzero(is_val):
        fm = formulas[mi]
        cands = [x for x in fm_to_tv.get(fm, []) if x != int(mi)]
        if len(cands) >= 1:
            if len(cands) > 15:
                cands = rng.choice(cands, size=15, replace=False).tolist()
            val_mids_iso.append(int(mi))
            val_decoys.extend(cands)
            val_decoy_off.append(len(val_decoys))

    np.savez(
        OUT_DIR / "index.npz",
        atom_off=atom_off,
        edge_off=edge_off,
        frag_off=frag_off,
        n_rings=nr_all,
        tot_mass=tm_all,
        mol_spec_off=mol_spec_off,
        mol_spec_ids=order_sp,
        train_mols=np.flatnonzero(is_train).astype(np.int32),
        val_mols=np.flatnonzero(is_val).astype(np.int32),
        train_iso_off=iso_off,
        train_iso_mols=iso_mols_arr,
        val_iso_queries=np.asarray(val_mids_iso, dtype=np.int32),
        val_iso_decoy_off=np.asarray(val_decoy_off, dtype=np.int32),
        val_iso_decoys=np.asarray(val_decoys, dtype=np.int32),
    )

    audit = {
        "n_molecules": M,
        "n_fail": n_fail_tot,
        "max_atoms": MAX_ATOMS,
        "max_frags": MAX_FRAGS,
        "total_atoms": int(atom_off[-1]),
        "total_edges": int(edge_off[-1]),
        "total_frags": int(frag_off[-1]),
        "mean_frags_per_mol": round(float(nf_all.mean()), 2),
        "mols_gt_96_atoms_rescued": int((na_all > 96).sum()),
        "n_train_mols": int(is_train.sum()),
        "n_val_mols": int(is_val.sum()),
        "n_train_iso_groups_ge2": int(len(iso_groups)),
        "n_train_iso_mols": int(len(iso_mols_arr)),
        "n_val_iso_queries": int(len(val_mids_iso)),
        "leakage_train_iso_vs_val_or_blind": 0,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2))
    print("[s20_cache] DONE:", json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
