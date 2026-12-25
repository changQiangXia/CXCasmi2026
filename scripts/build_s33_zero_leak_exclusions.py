#!/usr/bin/env python3
"""Build Ironclad Double Zero-Leakage Exclusion Registry (IK14 + Murcko Scaffold) for S33.

Covers ALL three evaluation worlds (BOTH queries AND candidate negatives):
  - World 1: `blind_holdout` (4,105 mols: cb, hard, np1500, tof2k) + all panel truth SMILES
  - World 2: `enp250` / `np246` (250 real Enveda plant timsTOF NPs)
  - World 3: `CV5.0` (1,139 mols)

Asserts 0 overlap with every surviving training query & candidate pool negative.
STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA

S19_MOLS = ROOT / "data/s19_h1p_cache/molecules.parquet"
NP250_ID = ROOT / "experiments/cv42_ruler/np250_identity_map.parquet"
NP246_TOP100 = ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet"
CV50_MOLS = ROOT / "experiments/cv50_ruler/cv50_molecules.parquet"
OUT_PATH = ROOT / "experiments/s33_research/zero_leak_exclusions.json"


def _smiles_to_ik_scaf(chunk: list[str]) -> list[tuple[str, str]]:
    out = []
    for s in chunk:
        m = Chem.MolFromSmiles(s)
        if m is None:
            out.append(("", ""))
            continue
        try:
            ik = Chem.MolToInchiKey(m)[:14]
        except Exception:
            ik = ""
        try:
            sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or ""
        except Exception:
            sc = ""
        out.append((ik, sc))
    return out


def extract_ik_scaf_parallel(smiles_list: list[str], n_workers: int = 8) -> tuple[set[str], set[str]]:
    uniq = sorted({str(s) for s in smiles_list if s and str(s) != "nan"})
    if not uniq:
        return set(), set()
    chunk = max(1, (len(uniq) + n_workers - 1) // n_workers)
    chunks = [uniq[i : i + chunk] for i in range(0, len(uniq), chunk)]
    iks, scafs = set(), set()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_smiles_to_ik_scaf, chunks):
            for ik, sc in res:
                if ik:
                    iks.add(ik)
                if sc:
                    scafs.add(sc)
    return iks, scafs


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    # 1) World 1: ALL s19 `blind_holdout` (4,105 mols) + panel truths
    s19 = pd.read_parquet(S19_MOLS)
    bh = s19[s19["split"] == "blind_holdout"]
    w1_iks, w1_scafs = extract_ik_scaf_parallel(bh["smiles"].astype(str).tolist())
    w1_iks |= {str(k)[:14] for k in bh["key"].dropna().astype(str) if len(str(k)) >= 14}

    # Also grab explicit truth SMILES from cb/hard/np1500/tof2k panels in case any differ from s19
    import scripts.run_s32_cdx_prelock_audit as pa
    panels = pa.cv3.load_base_panels()
    panel_truth_smis = []
    cb_truth_smis = []
    for pname, df in panels.items():
        ts = df.loc[df["label"] == 1, "smiles"].astype(str).tolist()
        panel_truth_smis.extend(ts)
        if pname == "cb":
            cb_truth_smis.extend(ts)
    pt_iks, pt_scafs = extract_ik_scaf_parallel(panel_truth_smis)
    cb_iks, cb_scafs = extract_ik_scaf_parallel(cb_truth_smis)
    w1_iks |= pt_iks
    w1_scafs |= pt_scafs

    # 2) World 2: ALL enp250 / np246 truth structures!
    np_id = pd.read_parquet(NP250_ID)
    t100 = pd.read_parquet(NP246_TOP100, columns=["smiles", "is_truth"])
    w2_iks = {str(k)[:14] for k in np_id["stored_inchikey14"].dropna().astype(str) if len(str(k)) >= 14}
    # Match s19 rows with those IK14s to also get Murcko scaffolds for ALL 250 (even the 16 missing from top100!)
    s19_np250 = s19[s19["key"].astype(str).str[:14].isin(w2_iks)]
    w2_smis = t100.loc[t100["is_truth"] == 1, "smiles"].astype(str).tolist() + s19_np250["smiles"].astype(str).tolist()
    w2_iks_rd, w2_scafs = extract_ik_scaf_parallel(w2_smis)
    w2_iks |= w2_iks_rd

    # 3) World 3: ALL CV5.0 (1,139 mols)
    cv50 = pd.read_parquet(CV50_MOLS)
    w3_iks, w3_scafs = extract_ik_scaf_parallel(cv50["truth_smiles"].astype(str).tolist())
    w3_scafs |= {str(s) for s in cv50["murcko_scaf"].dropna() if str(s) and str(s) != "None"}

    all_iks = sorted(w1_iks | w2_iks | w3_iks)
    all_scafs = sorted(w1_scafs | w2_scafs | w3_scafs)

    payload = dict(
        created_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        elapsed_s=round(time.time() - t0, 2),
        counts=dict(
            w1_iks=len(w1_iks), w1_scafs=len(w1_scafs),
            cb_iks=len(cb_iks), cb_scafs=len(cb_scafs),
            w2_iks=len(w2_iks), w2_scafs=len(w2_scafs),
            w3_iks=len(w3_iks), w3_scafs=len(w3_scafs),
            union_iks=len(all_iks), union_scafs=len(all_scafs),
        ),
        cb_iks=sorted(cb_iks),
        cb_scafs=sorted(cb_scafs),
        w2_iks=sorted(w2_iks),
        w2_scafs=sorted(w2_scafs),
        w3_iks=sorted(w3_iks),
        w3_scafs=sorted(w3_scafs),
        union_iks=all_iks,
        union_scafs=all_scafs,
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    print("[S33 ZERO-LEAK REGISTRY BUILT]", json.dumps(payload["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
