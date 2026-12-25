#!/usr/bin/env python3
"""Phase 0C: Precompute compact 2D Molecular Graph (CSR) + 32-Substructure + Compact Skip-FP Cache
for ALL 244,908 strictly leak-free unique molecules in `data/wave5_165m/meta.parquet`!

Outputs under `data/wave5_165m/`:
  - mol_table.parquet         (244,908 rows: mol_idx, scorer_key, smiles, formula, exact_mass, fold_scaffold)
  - mol_graphs_245k.npz       (CSR atom_x, edge_index, edge_attr, node_ptr, edge_ptr, sub_counts, sub_pair_*)
  - mol_skip_fp_245k.npz      (fp_2751 [244908, 2751] fp16 = Morgan1(512)+Morgan2(2048)+MACCS(167)+24 physchem)
  - mol_exact_mass_neg_pool   (fast same-formula + ±10ppm hard-negative index for candidate-set InfoNCE!)
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

from src.mol_graph_cache import build_packed_graph_store

RDLogger.DisableLog("rdApp.*")

STORE_DIR = ROOT / "data" / "wave5_165m"
M1_BITS = 512
M2_BITS = 2048
MACCS_BITS = 167
PHYS_DIMS = 24
SKIP_DIM = M1_BITS + M2_BITS + MACCS_BITS + PHYS_DIMS  # 2751


def _fp_chunk(smis: list[str]) -> tuple[np.ndarray, np.ndarray]:
    mgen1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=M1_BITS, includeChirality=False)
    mgen2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=M2_BITS, includeChirality=False)
    p_carboxyl = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
    p_phenol = Chem.MolFromSmarts("[OX2H]c")
    p_amine = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N-C=O);!$([n])]")
    p_hydroxyl = Chem.MolFromSmarts("[OX2H]")
    p_ester = Chem.MolFromSmarts("[CX3](=O)[OX2][#6]")
    p_amide = Chem.MolFromSmarts("[NX3][CX3](=O)")

    out = np.zeros((len(smis), SKIP_DIM), dtype=np.float16)
    masses = np.zeros(len(smis), dtype=np.float32)
    off1 = M1_BITS
    off2 = off1 + M2_BITS
    off3 = off2 + MACCS_BITS

    for i, smi in enumerate(smis):
        if not isinstance(smi, str) or not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        Chem.RemoveStereochemistry(mol)
        out[i, :off1] = np.log1p(mgen1.GetCountFingerprintAsNumPy(mol).astype(np.float32)).astype(np.float16)
        out[i, off1:off2] = np.log1p(mgen2.GetCountFingerprintAsNumPy(mol).astype(np.float32)).astype(np.float16)
        on = list(MACCSkeys.GenMACCSKeys(mol).GetOnBits())
        if on:
            out[i, off2 + np.asarray(on, dtype=np.int64)] = 1.0

        mw = float(Descriptors.ExactMolWt(mol))
        masses[i] = mw
        nh = max(mol.GetNumHeavyAtoms(), 1)
        syms = [a.GetSymbol() for a in mol.GetAtoms()]
        n_c = syms.count("C")
        n_n = syms.count("N")
        n_o = syms.count("O")
        n_s = syms.count("S")
        n_p = syms.count("P")
        n_hal = sum(1 for s in syms if s in ("F", "Cl", "Br", "I"))
        n_h = sum(a.GetTotalNumHs() for a in mol.GetAtoms())
        dbe = max(0.0, n_c - 0.5 * (n_h + n_hal) + 0.5 * n_n + 1.0)
        phys = np.array(
            [
                mw / 1000.0,
                nh / 60.0,
                n_c / nh,
                n_n / nh,
                n_o / nh,
                n_s / nh,
                n_p / nh,
                n_hal / nh,
                dbe / 25.0,
                Descriptors.NumAromaticRings(mol) / 6.0,
                Descriptors.NumAliphaticRings(mol) / 6.0,
                Descriptors.FractionCSP3(mol),
                Descriptors.TPSA(mol) / 250.0,
                np.clip(Descriptors.MolLogP(mol), -5.0, 10.0) / 10.0,
                Descriptors.NumHDonors(mol) / 10.0,
                Descriptors.NumHAcceptors(mol) / 15.0,
                Descriptors.NumRotatableBonds(mol) / 15.0,
                1.0 if mol.HasSubstructMatch(p_carboxyl) else 0.0,
                1.0 if mol.HasSubstructMatch(p_phenol) else 0.0,
                1.0 if mol.HasSubstructMatch(p_amine) else 0.0,
                1.0 if mol.HasSubstructMatch(p_hydroxyl) else 0.0,
                1.0 if mol.HasSubstructMatch(p_ester) else 0.0,
                1.0 if mol.HasSubstructMatch(p_amide) else 0.0,
                np.log1p(mw) / 8.0,
            ],
            dtype=np.float16,
        )
        out[i, off3 : off3 + PHYS_DIMS] = phys
    return out, masses


def main() -> None:
    t0 = time.time()
    meta = pd.read_parquet(STORE_DIR / "meta.parquet", columns=["scorer_key", "smiles", "molecular_formula", "fold_scaffold"])
    mol_df = (
        meta.groupby("scorer_key", sort=True)
        .agg(smiles=("smiles", "first"), formula=("molecular_formula", "first"), fold_scaffold=("fold_scaffold", "first"))
        .reset_index()
    )
    mol_df["mol_idx"] = np.arange(len(mol_df), dtype=np.int64)
    smis = mol_df["smiles"].astype(str).tolist()
    print(f"[Phase 0C] Building 2D GINE graph + 32-substructure store for {len(smis):,} unique clean molecules...", flush=True)

    gstore = build_packed_graph_store(smis, num_workers=10, chunk_size=2048)
    np.savez(STORE_DIR / "mol_graphs_245k.npz", **gstore)
    print(
        f"[Phase 0C] Saved mol_graphs_245k.npz (atoms={len(gstore['atom_x']):,}, edges={gstore['edge_index'].shape[1]:,}) "
        f"in {time.time()-t0:.1f}s",
        flush=True,
    )

    t1 = time.time()
    print(f"[Phase 0C] Computing compact 2751-d skip-FP + exact masses for {len(smis):,} molecules...", flush=True)
    chunks = [smis[i : i + 2048] for i in range(0, len(smis), 2048)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        parts = list(ex.map(_fp_chunk, chunks))
    fp_all = np.concatenate([p[0] for p in parts], axis=0)
    masses = np.concatenate([p[1] for p in parts], axis=0)
    np.savez(STORE_DIR / "mol_skip_fp_245k.npz", fp=fp_all, masses=masses)

    mol_df["exact_mass"] = masses
    mol_df.to_parquet(STORE_DIR / "mol_table.parquet", index=False)
    print(
        f"[Phase 0C] COMPLETE! Saved mol_skip_fp_245k.npz ({fp_all.shape}) & mol_table.parquet "
        f"in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s).",
        flush=True,
    )


if __name__ == "__main__":
    main()
