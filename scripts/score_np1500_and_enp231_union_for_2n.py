#!/usr/bin/env python3
"""Score missing benchmark caches on RTX 4080 for complete 7-factor 2^n full-factorial audit:
  1. `np1500` (1,500 NPs, 100% blind): jnliang 4P (`v10_cv`, `v9_cv`, `v7cp_cv`, `v11_cv`) + `DreamsFP-D2` + `DreamsNX (2-seed)`.
  2. `enp231_union` (FPNet_top25 U D2_top25 = 7,572 rows, 231 real Enveda plant timsTOF NPs):
     jnliang 4P + `DreamsFP-D2` + `DreamsNX (2-seed)` so `F7a` (weak-tail D2 recall rescue) can be evaluated
     end-to-end inside the exact 2^7 = 128 full-factorial!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
JN_SCORE_DIR = ROOT / "experiments/jnliang6p_vs_xphys/scores"
CV4_SCORE_DIR = ROOT / "experiments/cv4_enp231_s22/scores"
JN_SCORE_DIR.mkdir(parents=True, exist_ok=True)
CV4_SCORE_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3
from scripts.bench_dreams_np_and_dnx_vs_8p import (
    DNX_S42_PT,
    DNX_S1337_PT,
    DREAMS_D2_PT,
    V4CODE,
    build_fp10226_cache,
    score_dreams_nx,
    score_logits_against_fp,
    spec_rows_to_d2_format,
)
from scripts.bench_jnliang6p_plus_xphys2x384 import _save_score_pq, score_jnliang_4models
from scripts.eval_cv4_enp250_and_all_panels import load_enp231_panel_and_specs
from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
from src.wave10_pubchem_d2_dnx import compute_d2_logits_and_embeddings


def score_d2_and_dnx(
    panel_name: str,
    df: pd.DataFrame,
    spec_map: dict[str, list],
    out_dir: Path,
    d2_fname: str,
    d2_col: str,
    dnx_fname: str,
    dnx_col: str,
    device: str = "cuda",
) -> None:
    p_d2 = out_dir / d2_fname
    p_dnx = out_dir / dnx_fname
    if p_d2.is_file() and p_dnx.is_file():
        print(f"[{panel_name}] D2 & DNX already cached at {out_dir}", flush=True)
        return
    t0 = time.time()
    cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in df.groupby("molecule_id", sort=False)}
    uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})
    fp_packed = build_fp10226_cache(uniq_smis)
    d2_specs = spec_rows_to_d2_format(spec_map)
    z_d2, emb_d2, _ = compute_d2_logits_and_embeddings(
        d2_specs, DREAMS_D2_PT, V4CODE, device=device, expected_sha=None
    )
    if not p_d2.is_file():
        d2_ll, _ = score_logits_against_fp(cands_by_mid, z_d2, fp_packed)
        _save_score_pq(p_d2, d2_ll, d2_col)
        print(f"[{panel_name}] Saved {p_d2} ({len(d2_ll)} mols) in {time.time()-t0:.1f}s", flush=True)
    if not p_dnx.is_file():
        dnx_sc = score_dreams_nx(cands_by_mid, emb_d2, fp_packed, [DNX_S42_PT, DNX_S1337_PT], device=device)
        _save_score_pq(p_dnx, dnx_sc, dnx_col)
        print(f"[{panel_name}] Saved {p_dnx} ({len(dnx_sc)} mols) in {time.time()-t0:.1f}s", flush=True)


def main():
    t_all = time.time()

    # 1. enp231_union = FPNet_top25 U D2_top25 (fast: ~45s total!)
    print("=== [1/2] Scoring enp231_union (FPNet_top25 U D2_top25) ===", flush=True)
    _, enp_specs = load_enp231_panel_and_specs()
    np250 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    np250["molecule_id"] = np250["molecule_id"].astype(str)
    t25 = np250[np250["fpnet_rank"] <= 25]
    d2_top25 = np250.sort_values(["molecule_id", "dreams_fp_D"], ascending=[True, False]).groupby("molecule_id").head(25)
    union_df = pd.concat([t25, d2_top25], ignore_index=True).drop_duplicates(["molecule_id", "smiles"]).reset_index(drop=True)
    print(f"enp231_union: {union_df['molecule_id'].nunique()} mols, {len(union_df)} rows, {union_df['smiles'].nunique()} unique SMILES", flush=True)
    score_jnliang_4models("enp231_union", union_df, enp_specs, device="cuda")
    score_d2_and_dnx(
        "enp231_union", union_df, enp_specs, CV4_SCORE_DIR,
        "enp231_union_d2.parquet", "d2",
        "enp231_union_dnx.parquet", "dnx",
        device="cuda",
    )

    # 2. np1500 (1,500 NPs, 100% blind!)
    print("\n=== [2/2] Scoring np1500 (1,500 NPs, 100% blind) ===", flush=True)
    panels = cv3.load_base_panels()
    np15_df = panels["np1500"]
    specs_by_key = load_blind_spec_rows_by_key()
    smap_np15 = map_panel_mid_to_spec_rows(np15_df, specs_by_key)
    print(f"np1500: {np15_df['molecule_id'].nunique()} mols, {len(smap_np15)} with spectra, {np15_df['smiles'].nunique()} unique SMILES", flush=True)
    score_jnliang_4models("np1500", np15_df, smap_np15, device="cuda")
    score_d2_and_dnx(
        "np1500", np15_df, smap_np15, JN_SCORE_DIR,
        "np1500_dreams_d2_ll.parquet", "dreams_d2_ll",
        "np1500_dreams_nx_2seed.parquet", "dreams_nx_2seed",
        device="cuda",
    )

    print(f"\nALL MISSING CACHES COMPLETE in {time.time()-t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
