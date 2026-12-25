#!/usr/bin/env python3
"""Unit tests, Cohort B replay, and isolated smoke test for `src/wave7_safe_residual.py`."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
CODE_SRC = ROOT / "src"
if str(CODE_SRC) not in sys.path:
    sys.path.insert(0, str(CODE_SRC))

from wave5_debiased_fusion import compute_weighted_mrr
from wave7_safe_residual import apply_wave7_safe_residual, reorder_molecule_safe_residual


def test_synthetic_edge_cases() -> None:
    cands = [f"C{i}" for i in range(1, 26)]
    fl1 = np.linspace(1.0, -1.0, 25)
    fl2 = np.linspace(1.0, -1.0, 25)

    # 1. library_max == 0.825 MUST NOT touch
    out, meta = reorder_molecule_safe_residual(cands, fl1, fl2, library_max=0.825, processed=True)
    assert out == cands and meta["guarded_lib"] is True and meta["reranked"] is False

    # 2. library_max == 0.824 IS active when engines agree
    fl1_boost = np.zeros(25)
    fl2_boost = np.zeros(25)
    fl1_boost[3] = 5.0
    fl2_boost[3] = 5.0
    fl1_boost[2] = -2.0
    fl2_boost[2] = -2.0
    out_act, meta_act = reorder_molecule_safe_residual(cands, fl1_boost, fl2_boost, library_max=0.824, processed=True)
    assert out_act[0] == cands[0] and out_act[10:] == cands[10:]
    assert sorted(out_act) == sorted(cands)
    assert meta_act["max_disp"] <= 2

    # 3. Extreme outlier inside ranks 2..10 forcing displacement cap halving (base_scores = monotone)
    # Candidate at rank 9 (idx 8) gets huge positive agreement while rank 2..8 stay flat/negative
    fl1_ext = np.full(25, -1.0)
    fl2_ext = np.full(25, -1.0)
    fl1_ext[8] = 10.0
    fl2_ext[8] = 10.0
    # Provide nearly-tied base scores inside A so alpha=0.15 would jump rank 9 -> rank 2 (disp 7 > 2)
    tight_base = np.linspace(1.0, 0.99, 25)
    out_ext, meta_ext = reorder_molecule_safe_residual(
        cands, fl1_ext, fl2_ext, base_scores=tight_base, library_max=0.5, processed=True, max_disp=2
    )
    assert out_ext[0] == cands[0] and out_ext[10:] == cands[10:]
    assert meta_ext["max_disp"] <= 2
    assert meta_ext["alpha"] in (0.15, 0.075, 0.0375, 0.0)

    # 4. Opposite signs across ALL candidates in A -> a_c == 0 -> exact base order
    fl1_opp = np.linspace(-2.0, 2.0, 25)
    fl2_opp = -fl1_opp
    out_opp, meta_opp = reorder_molecule_safe_residual(cands, fl1_opp, fl2_opp, library_max=0.5, processed=True)
    assert out_opp == cands and meta_opp["reranked"] is False

    # 5. Missing/NaN fr_score & some NaN flare scores in S13 mode
    fl1_nan = np.array([np.nan, 0.1, 0.5, 2.0, -1.0, 0.3, -0.4, 0.2, 1.2, -0.3] + [0.0] * 15)
    fl2_nan = np.array([np.nan, 0.2, 0.6, 1.8, -1.2, 0.4, -0.3, 0.1, 1.0, -0.2] + [0.0] * 15)
    fr_nan = np.full(25, np.nan)
    fr_nan[3] = 5.0  # partial finite FR still shouldn't break
    out_nan, meta_nan = reorder_molecule_safe_residual(
        cands, fl1_nan, fl2_nan, fr_scores=fr_nan, library_max=0.5, processed=True, mode="s13_pub0522_fr_flare"
    )
    assert out_nan[0] == cands[0] and out_nan[10:] == cands[10:] and sorted(out_nan) == sorted(cands)
    assert meta_nan["max_disp"] <= 2
    print("[PASS] synthetic edge cases")


def test_cohort_b_replay() -> None:
    cb = pd.read_parquet(ROOT / "experiments/clean-eval-v2/cohort_b_v4.parquet")
    fl1 = pd.read_parquet(ROOT / "experiments/rawpeak-flare/cohort_b_preds.parquet")
    fl2 = pd.read_parquet(ROOT / "experiments/rawpeak-flare-v2-large/cohort_b_preds.parquet")
    cb = cb.merge(fl1[["molecule_id", "smiles", "flare_score"]].drop_duplicates(["molecule_id", "smiles"]), on=["molecule_id", "smiles"], how="left")
    cb = cb.merge(fl2[["molecule_id", "smiles", "flare_v2_score"]].drop_duplicates(["molecule_id", "smiles"]), on=["molecule_id", "smiles"], how="left")

    r1_chg = tail_chg = max_d = reranked = 0
    base_rrs, new12_rrs, new13_rrs = [], [], []
    for mid, g in cb.groupby("molecule_id", sort=False):
        gs = g.sort_values("baseline_rank", kind="mergesort")
        cands = gs["smiles"].astype(str).tolist()
        y_map = dict(zip(gs["smiles"].astype(str), gs["label"].to_numpy(dtype=np.int64)))
        b_rk = next((i + 1 for i, s in enumerate(cands) if y_map[s] == 1), 999)
        base_rrs.append(1.0 / b_rk if b_rk <= 25 else 0.0)
        lm = float(gs["library_max"].max())

        p12, m12 = reorder_molecule_safe_residual(
            cands, gs["flare_score"].to_numpy(), gs["flare_v2_score"].to_numpy(), library_max=lm, mode="s12_s2base_flare"
        )
        p13, m13 = reorder_molecule_safe_residual(
            cands, gs["flare_score"].to_numpy(), gs["flare_v2_score"].to_numpy(), fr_scores=gs["fr_score"].to_numpy(), library_max=lm, mode="s13_pub0522_fr_flare"
        )
        for p, m in [(p12, m12), (p13, m13)]:
            if p[0] != cands[0]:
                r1_chg += 1
            if p[10:] != cands[10:]:
                tail_chg += 1
            assert sorted(p) == sorted(cands)
            max_d = max(max_d, int(m["max_disp"]))
            if m["reranked"]:
                reranked += 1
        rk12 = next((i + 1 for i, s in enumerate(p12) if y_map[s] == 1), 999)
        rk13 = next((i + 1 for i, s in enumerate(p13) if y_map[s] == 1), 999)
        new12_rrs.append(1.0 / rk12 if rk12 <= 25 else 0.0)
        new13_rrs.append(1.0 / rk13 if rk13 <= 25 else 0.0)

    assert r1_chg == 0 and tail_chg == 0 and max_d <= 2
    b_mrr = float(np.mean(base_rrs))
    m12 = float(np.mean(new12_rrs))
    m13 = float(np.mean(new13_rrs))
    print(f"[PASS] Cohort B replay (N={len(base_rrs)}): base={b_mrr:.5f}, S12_safe={m12:.5f} ({m12-b_mrr:+.5f}), S13_safe={m13:.5f} ({m13-b_mrr:+.5f}), r1_chg={r1_chg}, tail_chg={tail_chg}, max_disp={max_d}, reranked={reranked}")
    assert m12 >= b_mrr - 1e-6 and m13 >= b_mrr - 1e-6


def test_fixture_end_to_end_with_none_poison() -> None:
    fix = ROOT / "experiments/candidate-fixtures-20261203"
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        for fn in ["frozen_candidate_evidence.parquet", "baseline_submission.csv"]:
            shutil.copy2(fix / fn, w / fn)
        # Copy & None-poison metadata columns in effective_query_spectra.parquet
        qs = pd.read_parquet(fix / "effective_query_spectra.parquet")
        qs = qs.copy()
        qs.loc[qs.index[0], "instrument_type"] = None
        qs.loc[qs.index[0], "collision_energy_ev"] = None
        qs.loc[qs.index[0], "collision_energy_orig"] = None
        qs.loc[qs.index[0], "base_peak_intensity"] = np.nan
        qs.to_parquet(w / "effective_query_spectra.parquet", index=False)

        sub_df = pd.read_csv(w / "baseline_submission.csv", dtype=str, keep_default_na=False)
        base_sub = {str(m): [s for s in str(ans).split(";") if s] for m, ans in sub_df.itertuples(index=False, name=None)}

        roots = [
            w,
            ROOT / "datasets",
            ROOT / "models",
            ROOT / "notebooks/repro/strongest-0.517/input/datasets",
        ]
        for mode in ("s12_s2base_flare", "s13_pub0522_fr_flare"):
            out_sub, rec = apply_wave7_safe_residual(base_sub, w, mode=mode, search_roots=roots)
            print(f"[PASS] Fixture {mode}:", json.dumps(rec))
            assert rec["status"] == "applied"
            assert rec["rank1_changed"] == 0
            assert rec["tail_changed"] == 0
            assert rec["exact_candidate_set_preserved"] is True
            assert rec["class1_guarded_0825"] == 12
            assert rec["max_displacement"] <= 2
            for k, v in rec["channel_finite_frac"].items():
                assert v == 1.0, f"Non-finite {k}: {v}"
            assert out_sub == base_sub


if __name__ == "__main__":
    test_synthetic_edge_cases()
    test_cohort_b_replay()
    test_fixture_end_to_end_with_none_poison()
    print("ALL WAVE7 SAFE RESIDUAL TESTS PASSED!")
