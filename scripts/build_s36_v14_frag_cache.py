#!/usr/bin/env python3
"""Build 1-to-1 aligned Depth-3/4 (F<=256) fragment cache for all 274,195 molecules in s20_xphys_cache!

Outputs to `data/s36_v14_frag_cache/`:
  - frag_off.npy   (274196,) int64
  - frag_lo.bin    (F_tot,)  uint64
  - frag_hi.bin    (F_tot,)  uint64
  - frag_mass.bin  (F_tot,)  float64
  - frag_cost.bin  (F_tot,)  float32
  - frag_depth.bin (F_tot,)  uint8
  - audit.json

Verifies exact 1-to-1 atom count & tot_mass alignment against `data/s20_xphys_cache/index.npz`!
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.s36_v14_physics import MAX_FRAGS_V14, smiles_to_graph_and_cleavage_v14

S19_CACHE = ROOT / "data/s19_h1p_cache"
S20_CACHE = ROOT / "data/s20_xphys_cache"
OUT_DIR = ROOT / "data/s36_v14_frag_cache"


def _worker_chunk(smis: list[str]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]]:
    out = []
    for s in smis:
        rec = smiles_to_graph_and_cleavage_v14(s, max_frags=MAX_FRAGS_V14)
        if rec is None:
            out.append((
                np.zeros(1, dtype=np.uint64),
                np.zeros(1, dtype=np.uint64),
                np.array([100.0], dtype=np.float64),
                np.zeros(1, dtype=np.float32),
                np.zeros(1, dtype=np.uint8),
                0,
                0.0,
            ))
        else:
            out.append((
                rec["frag_lo"],
                rec["frag_hi"],
                rec["frag_mass"],
                rec["frag_cost"],
                rec["frag_depth"],
                int(rec["n_atoms"]),
                float(rec["tot_mass"]),
            ))
    return out


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mols_df = pd.read_parquet(S19_CACHE / "molecules.parquet", columns=["mol_idx", "smiles"])
    mols_df = mols_df.sort_values("mol_idx", kind="mergesort").reset_index(drop=True)
    smis = mols_df["smiles"].astype(str).tolist()
    N = len(smis)

    z20 = np.load(S20_CACHE / "index.npz")
    atom_off_20 = z20["atom_off"]
    tot_mass_20 = z20["tot_mass"]
    assert len(tot_mass_20) == N, f"Length mismatch: {len(tot_mass_20)} vs {N}"

    chunk_sz = 1024
    chunks = [smis[i : i + chunk_sz] for i in range(0, N, chunk_sz)]
    frag_off = np.zeros(N + 1, dtype=np.int64)

    f_lo_p = OUT_DIR / "frag_lo.bin"
    f_hi_p = OUT_DIR / "frag_hi.bin"
    f_ma_p = OUT_DIR / "frag_mass.bin"
    f_co_p = OUT_DIR / "frag_cost.bin"
    f_de_p = OUT_DIR / "frag_depth.bin"

    cursor = 0
    mol_i = 0
    n_fail = 0
    max_mass_diff = 0.0
    depth_hist = np.zeros(4, dtype=np.int64)

    with (
        open(f_lo_p, "wb") as f_lo,
        open(f_hi_p, "wb") as f_hi,
        open(f_ma_p, "wb") as f_ma,
        open(f_co_p, "wb") as f_co,
        open(f_de_p, "wb") as f_de,
        ProcessPoolExecutor(max_workers=12) as ex,
    ):
        for ci, res_chunk in enumerate(ex.map(_worker_chunk, chunks)):
            for lo, hi, ma, co, de, na, tm in res_chunk:
                if na == 0:
                    n_fail += 1
                else:
                    na_20 = int(atom_off_20[mol_i + 1] - atom_off_20[mol_i])
                    assert na == na_20, f"Atom count mismatch at mol {mol_i}: {na} vs {na_20}"
                    max_mass_diff = max(max_mass_diff, abs(tm - float(tot_mass_20[mol_i])))
                nf = len(lo)
                f_lo.write(lo.tobytes())
                f_hi.write(hi.tobytes())
                f_ma.write(ma.tobytes())
                f_co.write(co.tobytes())
                f_de.write(de.tobytes())
                for d_v in range(4):
                    depth_hist[d_v] += int(np.sum(de == d_v))
                cursor += nf
                mol_i += 1
                frag_off[mol_i] = cursor
            if (ci + 1) % 30 == 0 or mol_i == N:
                el = time.time() - t0
                print(
                    f"  [V14 FragCache] {mol_i:7d}/{N} ({100.0*mol_i/N:5.1f}%) | "
                    f"total_frags={cursor:,} (mean={cursor/mol_i:.1f}) | el={el:.1f}s",
                    flush=True,
                )

    np.save(OUT_DIR / "frag_off.npy", frag_off)
    audit = {
        "n_molecules": N,
        "n_fail": n_fail,
        "max_frags": MAX_FRAGS_V14,
        "total_frags": int(cursor),
        "mean_frags_per_mol": round(cursor / N, 2),
        "max_mass_diff_vs_s20": max_mass_diff,
        "depth_hist": {str(i): int(depth_hist[i]) for i in range(4)},
        "elapsed_s": round(time.time() - t0, 2),
    }
    (OUT_DIR / "audit.json").write_text(json.dumps(audit, indent=2))
    print(f"[DONE] {json.dumps(audit)}", flush=True)


if __name__ == "__main__":
    main()
