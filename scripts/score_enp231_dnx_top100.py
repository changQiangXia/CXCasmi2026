#!/usr/bin/env python3
"""Score strictly blind DreamsNX (2-seed) on ALL Top-100 rows of np250_pubchem_top100_scores.parquet
(23,064 rows, 231 mols) so Arm B (DNX) has a 100% pure truth-blind `FPNet_top25 U DNX_top25` union
(zero D2 involvement in candidate selection, obeying Codex Protocol Hole #4!).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
CV4_SCORES = ROOT / "experiments/cv4_enp231_s22/scores"
CV4_SCORES.mkdir(parents=True, exist_ok=True)

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.bench_dreams_np_and_dnx_vs_8p import (
    DNX_S42_PT,
    DNX_S1337_PT,
    DREAMS_D2_PT,
    V4CODE,
    build_fp10226_cache,
    score_dreams_nx,
    spec_rows_to_d2_format,
)
from scripts.bench_jnliang6p_plus_xphys2x384 import _save_score_pq, score_jnliang_4models
from scripts.eval_cv4_enp250_and_all_panels import load_enp231_panel_and_specs
from src.wave10_pubchem_d2_dnx import compute_d2_logits_and_embeddings


def main():
    t0 = time.time()
    _, enp_specs = load_enp231_panel_and_specs()
    np250 = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    np250["molecule_id"] = np250["molecule_id"].astype(str)

    p_dnx100 = CV4_SCORES / "enp231_top100_dnx.parquet"
    if not p_dnx100.is_file():
        cands_by_mid = {str(mid): g["smiles"].astype(str).tolist() for mid, g in np250.groupby("molecule_id", sort=False)}
        uniq_smis = sorted({s for cs in cands_by_mid.values() for s in cs})
        fp_packed = build_fp10226_cache(uniq_smis)
        d2_specs = spec_rows_to_d2_format(enp_specs)
        _, emb_d2, _ = compute_d2_logits_and_embeddings(d2_specs, DREAMS_D2_PT, V4CODE, device="cuda", expected_sha=None)
        dnx_sc = score_dreams_nx(cands_by_mid, emb_d2, fp_packed, [DNX_S42_PT, DNX_S1337_PT], device="cuda")
        _save_score_pq(p_dnx100, dnx_sc, "dnx")
        print(f"Saved {p_dnx100} ({len(dnx_sc)} mols) in {time.time()-t0:.1f}s", flush=True)

    # Check exact union recall of DNX_top25 vs D2_top25 (Codex D2/DNX union recall gate!)
    dnx_df = pd.read_parquet(p_dnx100)
    m = np250.merge(dnx_df, on=["molecule_id", "smiles"], how="left")
    t25 = m[m["fpnet_rank"] <= 25]
    d2_top25 = m.sort_values(["molecule_id", "dreams_fp_D"], ascending=[True, False]).groupby("molecule_id").head(25)
    dnx_top25 = m.sort_values(["molecule_id", "dnx"], ascending=[True, False]).groupby("molecule_id").head(25)
    u_d2 = pd.concat([t25, d2_top25]).drop_duplicates(["molecule_id", "smiles"])
    u_dnx = pd.concat([t25, dnx_top25]).drop_duplicates(["molecule_id", "smiles"])
    r_fp = int(t25.groupby("molecule_id")["is_truth"].max().sum())
    r_d2 = int(u_d2.groupby("molecule_id")["is_truth"].max().sum())
    r_dnx = int(u_dnx.groupby("molecule_id")["is_truth"].max().sum())
    print(f"UNION RECALL GATE (231 mols): FPNet25={r_fp} ({100*r_fp/231:.2f}%) | FPNet25 U D2_25={r_d2} ({100*r_d2/231:.2f}%) | FPNet25 U DNX_25={r_dnx} ({100*r_dnx/231:.2f}%)", flush=True)

    # Also score jnliang 4P on pure DNX union so Arm B has 100% cached scores on its own pure union!
    score_jnliang_4models("enp231_union_dnx", u_dnx.reset_index(drop=True), enp_specs, device="cuda")


if __name__ == "__main__":
    main()
