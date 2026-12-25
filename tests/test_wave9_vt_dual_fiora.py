#!/usr/bin/env python3
"""Codex Mandatory Pre-Commit Gate Suite for Wave-9 Socket 2 (`S16a`: VT Dual-FIORA)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "src"))

from metric_key_dedup import metric_key as official_metric_key
from wave9_vt_dual_fiora import (
    EXPECTED_COLD_SEED42_SHA256,
    _reconstruct_agree_d,
    apply_wave9_vt_dual_fiora,
)

VT_RULE = {"mode": "score", "c": 1.0, "c1": 1.5, "pmin": 1, "kmax": 1, "strat": "notrestpos", "fill": [3, 8], "cmp1": True}
FIXTURE = ROOT / "remote_outputs/s9_v6_v2"
TEST_PQ = ROOT / "experiments/local-c1-smoke.vY5FOZ/smoke_comp/test.parquet"
FIORA_ROOT = ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1"
COLD_CKPT = ROOT / "datasets/casmi26-wave6-models/fiora_timstof_cold_seed42.pt"


def _exact_vt_tail_restore(cur_map: dict[str, list[str]], before_map: dict[str, list[str]], cutoff: int = 4) -> dict[str, list[str]]:
    out = {}
    for mid, cands in cur_map.items():
        seq = list(cands)[:cutoff] + list(before_map.get(mid, [])) + list(cands)[cutoff:]
        seen, res = set(), []
        for s in seq:
            k = official_metric_key(s)
            if k and k not in seen:
                seen.add(k)
                res.append(s)
                if len(res) == 25:
                    break
        out[mid] = res
    return out


def _setup_work(tmp: Path) -> Path:
    for fn in ("submission_before_vt.csv", "submission_before_agree.csv", "vt_lists.json", "analog_cands.json"):
        shutil.copy2(FIXTURE / fn, tmp / fn)
    shutil.copytree(FIXTURE / "vt_channel", tmp / "vt_channel")
    # Build exact post-_vt_agree `submission.csv` from `submission_before_agree.csv`!
    sys.path.insert(0, str(tmp / "vt_channel"))
    import vt_core
    sub_ag = pd.read_csv(tmp / "submission_before_agree.csv", dtype=str, keep_default_na=False)
    bvt = dict(pd.read_csv(tmp / "submission_before_vt.csv", dtype=str, keep_default_na=False).values)
    R = json.loads((tmp / "vt_lists.json").read_text())
    A = json.loads((tmp / "analog_cands.json").read_text())
    new_col = []
    for mid, cur in zip(sub_ag.molecule_id, sub_ag.smiles):
        m = str(mid)
        d, a, b = R.get(m), A.get(m), bvt.get(m)
        if d and a and b:
            L = [t for t in str(b).split(";") if t][:25]
            if ";".join(vt_core.merge(L, d, VT_RULE)) == str(cur):
                d2, chg = _reconstruct_agree_d(d, a)
                if chg:
                    new_col.append(";".join(vt_core.merge(L, d2, VT_RULE)))
                    continue
        new_col.append(str(cur))
    sub_ag["smiles"] = new_col
    sub_ag.to_csv(tmp / "submission.csv", index=False)
    return tmp


def main() -> None:
    qs_df = pd.read_parquet(TEST_PQ)

    # 1. MANDATORY FORCED-ZERO NO-OP GATE
    with tempfile.TemporaryDirectory() as td:
        w = _setup_work(Path(td))
        pre_bytes = (w / "submission.csv").read_bytes()
        pre_sha = hashlib.sha256(pre_bytes).hexdigest()
        _, rec0 = apply_wave9_vt_dual_fiora(
            w, VT_RULE, w_fr=0.0, w_tm=0.0, qs_df_override=qs_df, write_submission=True
        )
        post_bytes = (w / "submission.csv").read_bytes()
        post_sha = hashlib.sha256(post_bytes).hexdigest()
        print("[TEST 1: FORCED-ZERO NO-OP]", json.dumps(rec0, indent=2), flush=True)
        assert rec0["status"] == "applied"
        assert rec0["n_vt_active"] == 12, f"Expected 12 active smoke mols, got {rec0['n_vt_active']}"
        assert rec0["n_sub_changed"] == 0, f"Zero-weight no-op changed {rec0['n_sub_changed']} rows!"
        assert pre_sha == post_sha and pre_bytes == post_bytes, "Zero-weight no-op SHA-256 mismatch!"
        print("  -> PASS: Forced-zero no-op is 100.000% BIT-EXACT SHA-256 IDENTICAL!\n", flush=True)

    # 2. LIVE w_fr=0.35, w_tm=0.35 WITH REAL FROZEN FIORA-OS + COLD-DECOY SEED-42
    with tempfile.TemporaryDirectory() as td:
        w = _setup_work(Path(td))
        pre_df = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False)
        bvt_df = pd.read_csv(w / "submission_before_vt.csv", dtype=str, keep_default_na=False)
        pre_map = {str(m): [x for x in str(s).split(";") if x] for m, s in pre_df.itertuples(index=False)}
        bvt_map = {str(m): [x for x in str(s).split(";") if x] for m, s in bvt_df.itertuples(index=False)}

        # Reuse pre-installed fiora_site to test offline pure-Python flow fast
        out_df, rec = apply_wave9_vt_dual_fiora(
            w,
            VT_RULE,
            w_fr=0.35,
            w_tm=0.35,
            fiora_num_workers=1,
            search_roots=[FIORA_ROOT.parent, COLD_CKPT.parent],
            cold_ckpt_path=COLD_CKPT,
            qs_df_override=qs_df,
            write_submission=True,
        )
        print("[TEST 2: LIVE 0.35/0.35 DUAL-FIORA]", json.dumps(rec, indent=2), flush=True)
        assert rec["status"] == "applied"
        assert rec["fiora_status"] == "ok"
        assert rec["cold_ckpt_sha256"] == EXPECTED_COLD_SEED42_SHA256
        assert rec["n_errors"] == 0
        assert rec["n_vt_active"] == 12
        assert rec["n_reranked_vt"] == 12
        assert rec["n_sub_changed"] > 0, "Expected nonzero sensible rank changes!"

        post_map = {str(m): [x for x in str(s).split(";") if x] for m, s in out_df.itertuples(index=False)}
        R = json.loads((w / "vt_lists.json").read_text())
        vt_mids = set(R.keys())

        # Check ALL Codex invariants on every row!
        for mid, lst in post_map.items():
            assert 1 <= len(lst) <= 25
            if mid not in vt_mids:
                assert lst == pre_map[mid], f"Non-VT row {mid} mutated!"
            else:
                assert len(lst) == len(pre_map[mid])
                # Check zero new duplicate official tautomer-IK14 keys!
                ks_pre = [official_metric_key(x) for x in pre_map[mid]]
                ks_post = [official_metric_key(x) for x in lst]
                dup_pre = len(ks_pre) - len(set(ks_pre))
                dup_post = len(ks_post) - len(set(ks_post))
                assert dup_post <= dup_pre, f"New duplicate IK14 key introduced on {mid}: {dup_pre} -> {dup_post}"

        # 3. CODEX SNEAKY FAILURE MODE #1: Verify changes SURVIVE exact_vt_tail_restore(cutoff=4)!
        rest_pre = _exact_vt_tail_restore(pre_map, bvt_map, cutoff=4)
        rest_post = _exact_vt_tail_restore(post_map, bvt_map, cutoff=4)
        n_survived_tail_restore = sum(rest_pre[m] != rest_post[m] for m in vt_mids)
        n_survived_top4 = sum(rest_pre[m][:4] != rest_post[m][:4] for m in vt_mids)
        print(f"  -> [TEST 3: vt_tail_restore(cutoff=4) SURVIVAL] changed_before={rec['n_sub_changed']}, "
              f"top4_changed_before={rec['n_top4_changed']}, survived_after_tail_restore={n_survived_tail_restore} "
              f"(top4_survived={n_survived_top4})", flush=True)
        assert n_survived_tail_restore == rec["n_top4_changed"], "Unexpected vt_tail_restore overwrite mismatch!"
        if rec["n_top4_changed"] > 0:
            assert n_survived_top4 > 0, "vt_tail_restore erased all top-4 Dual-FIORA improvements!"
        print("  -> ALL CODEX PRE-COMMIT GATES PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
