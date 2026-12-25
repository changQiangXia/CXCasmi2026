#!/usr/bin/env python3
"""Precompute Card 4 (4-Lock 21-Rule Biosynthetic Editor) novel proposals across ALL 3 worlds:
  - W1 `cb` (120) & `hard` (500)
  - W2 `np246` (246)
  - W3 `CV5.0` (1,097)
Strictly deduplicated by IK14 against each query's existing Top-25 slate,
strictly ZERO truth exclusion in parent retrieval EXCEPT |d_prec|>=0.05 & |d_nm|>=0.05 (exact inference parity!).
Reports exact firing rate, exact absent-truth recovery, and pure tail-slot displacement on all 3 worlds!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from scripts.eval_s33_card4_real_bt4_c3b import (
    SPEC_WORK_DIR,
    TRAIN_STRUCTS,
    propose_21rule_4lock,
    retrieve_bt4_bio_parents_batch,
)
import scripts.run_s32_cdx_prelock_audit as pa
from src.s32_blacktech_molnet import build_molnet_ref_index

OUT_PATH = ROOT / "experiments/s33_research/card4_proposals_all3worlds.json"


def _ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else ""


def run_panel(name: str, q_rows: list[tuple[str, list, set[str], str, int]], ref: dict, sid_to_smi: dict, sid_to_ik14: dict) -> dict:
    # Exact inference parity: exclude_ik14="" (dual window |d_prec|>=0.05 & |d_nm|>=0.05 blocks self-match!)
    batch_q = [(mid, specs, "") for mid, specs, _, _, _ in q_rows]
    parents_map = retrieve_bt4_bio_parents_batch(batch_q, ref, sid_to_smi, sid_to_ik14, top_k_parents=16)

    props_by_mid = {}
    stats = {th: dict(n_fired=0, n_absent_hit3=0, n_present_r24_25_disp=0, n_present_hit_dup=0) for th in (0.40, 0.50, 0.60)}
    for mid, specs, exist_iks, truth_ik, truth_rank1based in q_rows:
        # Filter parents to bt4_cos >= 0.40 right away for speed & precision
        plist = [p for p in parents_map.get(mid, []) if p[0] >= 0.40]
        if not plist:
            continue
        raw_props = propose_21rule_4lock(plist, specs, max_sa=6.0, ppm_tol=5.0)
        # Keep ONLY truly NOVEL structures (IK14 NOT already in existing Top-25!)
        novel = [x for x in raw_props if x["ik14"] not in exist_iks][:4]
        if not novel:
            continue
        props_by_mid[mid] = novel
        for th in (0.40, 0.50, 0.60):
            filt = [x for x in novel if x["bt4_cos"] >= th][:3]
            if not filt:
                continue
            stats[th]["n_fired"] += 1
            if truth_rank1based <= 0:
                if truth_ik and truth_ik in [x["ik14"] for x in filt]:
                    stats[th]["n_absent_hit3"] += 1
            else:
                # If inserted into tail slots (26 - len(filt) .. 25), would it displace truth?
                if truth_rank1based > (25 - len(filt)):
                    stats[th]["n_present_r24_25_disp"] += 1
                if truth_ik and truth_ik in [x["ik14"] for x in filt]:
                    stats[th]["n_present_hit_dup"] += 1

    print(f"  [Card 4 All-Query {name:10s} n={len(q_rows):4d}] stats={stats}", flush=True)
    return dict(n_total=len(q_rows), stats={str(k): v for k, v in stats.items()}, props=props_by_mid)


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    ref = build_molnet_ref_index(
        SPEC_WORK_DIR, TRAIN_STRUCTS,
        cache_path=ROOT / "experiments/s32_research/features_v2/molnet_ref_v2_mixed.npz",
        prefer_timstof=False, verify_sha=True,
    )
    ts = pd.read_parquet(TRAIN_STRUCTS, columns=["sid", "smiles", "inchikey14"])
    sid_to_smi = dict(zip(ts["sid"].astype(int), ts["smiles"].astype(str)))
    sid_to_ik14 = dict(zip(ts["sid"].astype(int), ts["inchikey14"].astype(str).str[:14]))

    panels_raw = pa.cv3.load_base_panels()
    spec_by_key = pa.load_blind_spec_rows_by_key()

    out = {}
    # 1) W1 cb (120) & hard (500)
    for pname in ("cb", "hard"):
        df = panels_raw[pname]
        raw_sm = pa.map_panel_mid_to_spec_rows(df, spec_by_key)
        rows = []
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid)
            smis = g["smiles"].astype(str).tolist()
            lbls = g["label"].to_numpy(np.int64).tolist()
            ex_iks = {_ik14(s) for s in smis}
            ti = next((i for i, y in enumerate(lbls) if y == 1), -1)
            t_ik = _ik14(smis[ti]) if ti >= 0 else ""
            rows.append((ms, raw_sm.get(ms, []), ex_iks, t_ik, ti + 1 if ti >= 0 else 0))
        out[f"w1_{pname}"] = run_panel(f"w1_{pname}", rows, ref, sid_to_smi, sid_to_ik14)

    # 2) W2 np246 (246)
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    np_id = pd.read_parquet(ROOT / "experiments/cv42_ruler/np250_identity_map.parquet")
    ik_map_np = dict(zip(np_id["molecule_id"].astype(str), np_id["stored_inchikey14"].astype(str).str[:14]))
    df25 = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    smap_np = pa.load_np246_specs()
    np_rows = []
    for mid, g in df25.groupby("molecule_id", sort=False):
        ms = str(mid)
        smis = g["smiles"].astype(str).tolist()
        lbls = g["is_truth"].to_numpy(np.int64).tolist()
        ex_iks = {_ik14(s) for s in smis}
        ti = next((i for i, y in enumerate(lbls) if y == 1), -1)
        np_rows.append((ms, smap_np.get(ms, []), ex_iks, ik_map_np.get(ms, ""), ti + 1 if ti >= 0 else 0))
    out["np246"] = run_panel("np246", np_rows, ref, sid_to_smi, sid_to_ik14)

    # 3) W3 CV5.0 (1,097)
    store = pa.S31SlateStore(tier="S")
    raw_cv_specs = pa.build_full_cv50_specs(store)
    pm_smi = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
        columns=["smiles"],
    )["smiles"].astype(str).to_numpy()
    cv_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    mid_to_tsmi = dict(zip(cv_mols["molecule_id"].astype(str), cv_mols["truth_smiles"].astype(str)))
    cv_rows = []
    for it, sp_list in zip(store.cv50_items, raw_cv_specs):
        ms = str(it["molecule_id"])
        smis = [pm_smi[int(pi)] for pi in it["cand_pis"]]
        lbls = np.asarray(it["labels"]).tolist()
        ex_iks = {_ik14(s) for s in smis}
        ti = next((i for i, y in enumerate(lbls) if y == 1), -1)
        t_ik = _ik14(mid_to_tsmi.get(ms, ""))
        ns_specs = [
            SimpleNamespace(
                ms2_mzs=np.asarray(s["ms2_mzs"], np.float64),
                ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], np.float32),
                precursor_mz=float(s["precursor_mz"]), adduct=str(s["adduct"]),
                ionization_mode=str(s["ionization_mode"]), collision_energy_ev=s["collision_energy_ev"],
            )
            for s in sp_list
        ]
        cv_rows.append((ms, ns_specs, ex_iks, t_ik, ti + 1 if ti >= 0 else 0))
    out["cv50"] = run_panel("cv50", cv_rows, ref, sid_to_smi, sid_to_ik14)

    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE in {out['elapsed_s']}s] Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
