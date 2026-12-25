#!/usr/bin/env python3
"""Card 4 + Card 3 Synergy Audit: Score ALL novel Card 4 Biosynthetic Proposals across ALL 3 Worlds
with strictly candidate-set-invariant `S33-CrossIso-v2` and measure EXACT net MRR & collateral!

Compares against exact `S32-L0-R2ONLY` / `S33-CrossIso` base slates on:
  - W1 `cb` (120) — hard VETO (`0` regressions!)
  - W1 `hard` (500) — collateral check!
  - W2 `np246` (246) — zero-shot net MRR (rescued missing truths vs any collateral)!
  - W3 `CV5.0` (1,097) — zero-leakage timsTOF net MRR (12+ rescued absent truths vs any collateral)!

STRICTLY READ-ONLY on `experiments/cv42_ruler/` and `experiments/cv50_ruler/`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA
from scripts.eval_s33_card3_3world import (
    CKPT_PATH,
    SCORE_DIR,
    _pack_raw_specs_for_crossiso,
    load_sc_pq,
)
import scripts.run_s32_cdx_prelock_audit as pa
from src.s33_crossiso_model import S33CrossIsoNet, score_molecules_crossiso

PROPS_PATH = ROOT / "experiments/s33_research/card4_proposals_all3worlds.json"
OUT_PATH = ROOT / "experiments/s33_research/card4_neural_mrr_report.json"


def _ik14(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi)) if smi else None
    return Chem.MolToInchiKey(m)[:14] if m is not None else ""


def eval_card4_panel(
    name: str,
    mids: list[str],
    base_smis: dict[str, list[str]],      # existing ordered Top-25 SMILES (after S32/S33!)
    truth_ik: dict[str, str],
    base_ci: dict[str, dict[str, float]], # existing Top-25 CrossIso scores
    props_map: dict[str, list[dict]],     # novel Card 4 proposals
    prop_ci: dict[str, dict[str, float]], # CrossIso scores for novel Card 4 proposals
) -> dict:
    # Compute base MRR
    base_rr = np.zeros(len(mids), dtype=np.float64)
    base_pos = {}
    for i, ms in enumerate(mids):
        tik = truth_ik[ms]
        smis = base_smis[ms]
        iks = [_ik14(s) for s in smis]
        pos = next((k for k, ik in enumerate(iks) if tik and ik == tik), -1)
        base_pos[ms] = pos
        base_rr[i] = (1.0 / (pos + 1)) if pos >= 0 else 0.0

    # Sweep clean, low-DOF insertion policies:
    # Mode 1: Pure tail-slot (Rank 24-25) only when max existing CrossIso < q_thresh OR bt4_cos >= th_bt4
    # Mode 2: Neural promotion to Rank 2 (NEVER touch Rank 1!) when prop CrossIso > top1_ci + delta AND bt4_cos >= th_bt4!
    # Mode 3: Neural promotion to Rank 1 or 2 when prop CrossIso > top1_ci + delta AND bt4_cos >= th_bt4!
    results = {}
    for mode_name, target_rank, bt4_th, d_ci_th in [
        ("tail25_bt4_050", 25, 0.50, -99.0),
        ("tail25_bt4_060", 25, 0.60, -99.0),
        ("tail25_ci_gt_top3_bt4_045", 25, 0.45, -0.5),
        ("rank2_ci_gt_top1+0.0_bt4_045", 2, 0.45, 0.0),
        ("rank2_ci_gt_top1+0.5_bt4_045", 2, 0.45, 0.5),
        ("rank2_ci_gt_top1+1.0_bt4_045", 2, 0.45, 1.0),
        ("rank2_ci_gt_top1+0.5_bt4_055", 2, 0.55, 0.5),
        ("rank1_ci_gt_top1+1.0_bt4_055", 1, 0.55, 1.0),
    ]:
        new_rr = base_rr.copy()
        n_ins, n_resc, n_harm = 0, 0, 0
        for i, ms in enumerate(mids):
            ps = [x for x in props_map.get(ms, []) if x["bt4_cos"] >= bt4_th]
            if not ps:
                continue
            smis = base_smis[ms]
            ci_ex = [base_ci.get(ms, {}).get(s, -99.0) for s in smis]
            top1_ci = max(ci_ex) if ci_ex else 0.0
            top3_ci = sorted(ci_ex, reverse=True)[min(2, len(ci_ex) - 1)] if ci_ex else 0.0
            ref_ci = top3_ci if target_rank == 25 and d_ci_th > -50.0 else top1_ci
            scored_p = [(prop_ci.get(ms, {}).get(x["smiles"], -99.0), x) for x in ps]
            scored_p.sort(key=lambda t: -t[0])
            best_sc, best_x = scored_p[0]
            if d_ci_th > -50.0 and (best_sc - ref_ci) < d_ci_th:
                continue
            # Insert `best_x` at 1-based `target_rank`, dropping slot 25!
            n_ins += 1
            pos0 = base_pos[ms]
            tik = truth_ik[ms]
            is_hit = bool(tik and best_x["ik14"] == tik)
            if is_hit and pos0 < 0:
                new_rr[i] = 1.0 / target_rank
                n_resc += 1
            elif pos0 >= 0:
                r0 = pos0 + 1
                if r0 >= target_rank:
                    if r0 == len(smis):
                        new_rr[i] = 0.0  # displaced off bottom!
                    else:
                        new_rr[i] = 1.0 / (r0 + 1)
                    if new_rr[i] < base_rr[i] - 1e-9:
                        n_harm += 1
        d = new_rr - base_rr
        results[mode_name] = dict(
            n_ins=n_ins, n_resc=n_resc, n_harm=n_harm,
            d_mrr=round(float(d.mean()), 5),
            base_mrr=round(float(base_rr.mean()), 5),
            new_mrr=round(float(new_rr.mean()), 5),
        )
        print(f"  [{name:8s} | {mode_name:30s}] ins={n_ins:3d} resc={n_resc:2d} harm={n_harm:2d} | dMRR={d.mean():+.5f}", flush=True)
    return results


def main() -> None:
    t0 = time.time()
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = S33CrossIsoNet(**ckpt["cfg"]).to(device)
    model.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()}, strict=True)
    model.eval()
    tag = sha256_file(CKPT_PATH)[:10]

    all_props = json.loads(PROPS_PATH.read_text(encoding="utf-8"))
    panels_raw = pa.cv3.load_base_panels()
    spec_by_key = pa.load_blind_spec_rows_by_key()

    rep = {}
    # 1) W1 cb & hard
    for pname in ("cb", "hard"):
        df = panels_raw[pname]
        raw_sm = pa.map_panel_mid_to_spec_rows(df, spec_by_key)
        props = all_props[f"w1_{pname}"]["props"]
        sp_p = {ms: _pack_raw_specs_for_crossiso(raw_sm.get(ms, [])) for ms in props}
        cm_p = {ms: [x["smiles"] for x in lst] for ms, lst in props.items()}
        prop_ci = score_molecules_crossiso(model, sp_p, cm_p, device, use_fp16=True)
        base_ci = load_sc_pq(SCORE_DIR / f"w1_{pname}_real_{tag}.parquet")

        mids, base_smis, truth_ik = [], {}, {}
        for mid, g in df.groupby("molecule_id", sort=False):
            ms = str(mid); mids.append(ms)
            smis = g["smiles"].astype(str).tolist()
            lbls = g["label"].to_numpy(np.int64).tolist()
            # Sort by CrossIso + existing order proxy (or raw panel order)
            base_smis[ms] = smis
            ti = next((i for i, y in enumerate(lbls) if y == 1), -1)
            truth_ik[ms] = _ik14(smis[ti]) if ti >= 0 else ""
        rep[f"w1_{pname}"] = eval_card4_panel(f"w1_{pname}", mids, base_smis, truth_ik, base_ci, props, prop_ci)

    # 2) W2 np246
    top100 = pd.read_parquet(ROOT / "experiments/cv42_ruler/np246_top100_enriched_fp32.parquet")
    np_id = pd.read_parquet(ROOT / "experiments/cv42_ruler/np250_identity_map.parquet")
    ik_map_np = dict(zip(np_id["molecule_id"].astype(str), np_id["stored_inchikey14"].astype(str).str[:14]))
    df25 = pa._build_arm_25_df(top100, "blend_d2_05dnx")
    smap_np = pa.load_np246_specs()
    props_np = all_props["np246"]["props"]
    sp_np = {ms: _pack_raw_specs_for_crossiso(smap_np.get(ms, [])) for ms in props_np}
    cm_np = {ms: [x["smiles"] for x in lst] for ms, lst in props_np.items()}
    prop_ci_np = score_molecules_crossiso(model, sp_np, cm_np, device, use_fp16=True)
    base_ci_np = load_sc_pq(SCORE_DIR / f"np246_real_{tag}.parquet")

    mids_np, base_smis_np, truth_ik_np = [], {}, {}
    for mid, g in df25.groupby("molecule_id", sort=False):
        ms = str(mid); mids_np.append(ms)
        g_s = g.sort_values("blend_d2_05dnx", ascending=False)
        base_smis_np[ms] = g_s["smiles"].astype(str).tolist()
        truth_ik_np[ms] = ik_map_np.get(ms, "")
    rep["np246"] = eval_card4_panel("np246", mids_np, base_smis_np, truth_ik_np, base_ci_np, props_np, prop_ci_np)

    # 3) W3 CV5.0
    store = pa.S31SlateStore(tier="S")
    raw_cv_specs = pa.build_full_cv50_specs(store)
    pm_smi = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
        columns=["smiles"],
    )["smiles"].astype(str).to_numpy()
    cv_mols = pd.read_parquet(ROOT / "experiments/cv50_ruler/cv50_molecules.parquet")
    mid_to_tsmi = dict(zip(cv_mols["molecule_id"].astype(str), cv_mols["truth_smiles"].astype(str)))
    props_cv = all_props["cv50"]["props"]
    sp_cv, base_smis_cv, truth_ik_cv, mids_cv = {}, {}, {}, []
    for it, sp_list in zip(store.cv50_items, raw_cv_specs):
        ms = str(it["molecule_id"]); mids_cv.append(ms)
        smis = [pm_smi[int(pi)] for pi in it["cand_pis"]]
        # Sort by Mono+D2+DNX proxy so rank order is realistic!
        sc_p = np.asarray(it["fpnet_ll"], np.float64) + np.asarray(it["d2_ll"], np.float64) + np.asarray(it["dnx_ll"], np.float64)
        ord_p = np.argsort(-sc_p, kind="stable")
        base_smis_cv[ms] = [smis[k] for k in ord_p]
        truth_ik_cv[ms] = _ik14(mid_to_tsmi.get(ms, ""))
        if ms in props_cv:
            ns = [SimpleNamespace(ms2_mzs=np.asarray(s["ms2_mzs"], np.float64), ms2_normalized_intensities=np.asarray(s["ms2_normalized_intensities"], np.float32), precursor_mz=float(s["precursor_mz"]), adduct=str(s["adduct"]), ionization_mode=str(s["ionization_mode"]), collision_energy_ev=s["collision_energy_ev"]) for s in sp_list]
            sp_cv[ms] = _pack_raw_specs_for_crossiso(ns)
    cm_cv = {ms: [x["smiles"] for x in lst] for ms, lst in props_cv.items() if ms in sp_cv}
    prop_ci_cv = score_molecules_crossiso(model, sp_cv, cm_cv, device, use_fp16=True)
    base_ci_cv = load_sc_pq(SCORE_DIR / f"cv50_real_{tag}.parquet")
    rep["cv50"] = eval_card4_panel("cv50", mids_cv, base_smis_cv, truth_ik_cv, base_ci_cv, props_cv, prop_ci_cv)

    rep["elapsed_s"] = round(time.time() - t0, 1)
    OUT_PATH.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE in {rep['elapsed_s']}s] Saved -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
