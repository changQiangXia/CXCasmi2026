#!/usr/bin/env python3
"""Exact F7b (N3) Diagnostic Audit: keithtyser 94.3M Open PubChem+LOTUS+COCONUT (`pc_ik14.npy`)
vs V66AG Existing PubChem Universe on missed / uncovered true molecules across ALL panels.

Strictly outside the 2^n ranking factorial (per Codex Protocol Hole #2: membership counts only,
ZERO MRR or Shapley attribution!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
KM_DIR = ROOT / "data/quarantine_dec7/keithtyser_meta"
OUT_JSON = ROOT / "experiments/cv4_enp231_s22/n3_keithtyser_recall_audit.json"

for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_cv_v3 as cv3


def _decode_ik14_array(arr: np.ndarray) -> np.ndarray:
    """Return 1D array of ASCII bytes (S14) regardless of storage layout (e.g. (N,14) uint8 or (N,) S14)."""
    if arr.dtype.kind == "S":
        return arr
    if arr.ndim == 2 and arr.shape[1] == 14 and arr.dtype == np.uint8:
        return np.ascontiguousarray(arr).view("S14").ravel()
    if arr.dtype.kind == "U":
        return np.char.encode(arr, "ascii")
    raise ValueError(f"Unsupported ik14 dtype/shape: {arr.dtype} {arr.shape}")


def main():
    t0 = time.time()
    ik_p = KM_DIR / "pc_ik14.npy"
    np_p = KM_DIR / "pc_np.npy"
    lt_p = KM_DIR / "pc_lotus_refs.npy"
    assert ik_p.is_file(), f"Missing {ik_p}"

    print(f"Loading keithtyser pc_ik14.npy (mmap)...", flush=True)
    ik_raw = np.load(ik_p, mmap_mode="r")
    print(f"  pc_ik14 shape={ik_raw.shape} dtype={ik_raw.dtype}", flush=True)
    np_arr = np.load(np_p, mmap_mode="r") if np_p.is_file() else None
    lt_arr = np.load(lt_p, mmap_mode="r") if lt_p.is_file() else None

    # Gather all target InChIKey-14 sets to test
    tdf = pd.read_parquet(ROOT / "input/train.parquet", columns=["ingest_lib", "inchikey14"])
    enp250_all = sorted(tdf.loc[tdf["ingest_lib"] == "enveda-np-examples", "inchikey14"].astype(str).unique())

    np250_pq = pd.read_parquet(ROOT / "experiments/bet1-np250-top100/np250_pubchem_top100_scores.parquet")
    np250_pq["molecule_id"] = np250_pq["molecule_id"].astype(str)
    enp231_in_pq = set(np250_pq["molecule_id"].unique())
    enp_missed_pool19 = sorted(set(enp250_all) - enp231_in_pq)

    r100_hit = set(np250_pq.groupby("molecule_id")["is_truth"].max().pipe(lambda s: s[s > 0].index))
    r25_hit = set(np250_pq[np250_pq["fpnet_rank"] <= 25].groupby("molecule_id")["is_truth"].max().pipe(lambda s: s[s > 0].index))
    enp_missed_r100 = sorted(set(enp250_all) - r100_hit)   # 34 total missed @100 (19 pool-missed + 15 rank>100)
    enp_missed_r100_in_pq = sorted(enp231_in_pq - r100_hit) # 15 in pq but truth not in FPNet top-100
    enp_missed_r25 = sorted(set(enp250_all) - r25_hit)      # 65 missed @25

    # Also check V66AG pool_meta.parquet & cohort_a_np250
    pool_meta = pd.read_parquet(
        ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/pool_meta.parquet",
        columns=["key"],
    )
    v66_pool_keys = set(pool_meta["key"].astype(str))

    panels = cv3.load_base_panels()
    target_sets = {
        "enp250_all (250)": enp250_all,
        "enp250_missed_pool (19)": enp_missed_pool19,
        "enp250_missed_R100_in_pq (15)": enp_missed_r100_in_pq,
        "enp250_missed_R100_total (34)": enp_missed_r100,
        "enp250_missed_R25_total (65)": enp_missed_r25,
        "cb_120": sorted(panels["cb"].groupby("molecule_id")["true_scorer_key"].first().astype(str).unique()),
        "hard_500": sorted(panels["hard"].groupby("molecule_id")["true_key"].first().astype(str).unique()),
        "np1500": sorted(panels["np1500"].groupby("molecule_id")["true_key"].first().astype(str).unique()),
    }

    # Build lookup set of ONLY the ~2,370 target keys (O(N) chunked scan of 94.3M mmap takes ~2 seconds!)
    all_targets = sorted({k[:14] for ks in target_sets.values() for k in ks})
    target_bytes = set(k.encode("ascii", "ignore") for k in all_targets)
    found_info: dict[str, dict] = {}

    N = ik_raw.shape[0]
    chunk = 2_000_000
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        sl = _decode_ik14_array(np.asarray(ik_raw[s:e]))
        # Vectorized membership test via np.isin on bytes S14 (super fast!)
        t_arr = np.fromiter(target_bytes, dtype="S14", count=len(target_bytes))
        mask = np.isin(sl, t_arr)
        idxs = np.flatnonzero(mask)
        for loc in idxs:
            gidx = s + int(loc)
            k_str = sl[loc].decode("ascii", "ignore")
            is_np = int(np_arr[gidx]) if np_arr is not None else -1
            lref = int(lt_arr[gidx]) if lt_arr is not None else -1
            prev = found_info.get(k_str)
            if prev is None:
                found_info[k_str] = {"row": gidx, "np": is_np, "lotus_refs": lref, "count": 1}
            else:
                prev["count"] += 1
                prev["np"] = max(prev["np"], is_np)
                prev["lotus_refs"] = max(prev["lotus_refs"], lref)

    print(f"Scanned {N:,} keithtyser rows in {time.time()-t0:.1f}s | matched {len(found_info)} / {len(all_targets)} unique target ik14s\n", flush=True)

    # Also check V66AG delta + growth ik14
    pp_dir = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-pubchem-popularity-prior"
    dg_keys = set()
    for fn in ("delta_pc_ik14.npy", "growth_pc_ik14.npy"):
        p = pp_dir / fn
        if p.is_file():
            arr = _decode_ik14_array(np.load(p))
            dg_keys.update(x.decode("ascii", "ignore") for x in arr)

    report = {
        "keithtyser_n_rows": int(N),
        "elapsed_s": round(time.time() - t0, 2),
        "sets": {},
    }
    print(f"{'Target Set':34s} | {'N':4s} | {'In_KT94M':10s} | {'KT_NP':7s} | {'KT_LOTUS':8s} | {'In_V66Pool':10s} | {'NEW_over_V66Pool':16s}")
    print("-" * 106)
    for name, ks in target_sets.items():
        n = len(ks)
        in_kt = [k for k in ks if k[:14] in found_info]
        kt_np = [k for k in in_kt if found_info[k[:14]]["np"] > 0]
        kt_lt = [k for k in in_kt if found_info[k[:14]]["lotus_refs"] > 0]
        in_v66p = [k for k in ks if (k in v66_pool_keys or k[:14] in dg_keys)]
        new_over_pool = [k for k in in_kt if k not in v66_pool_keys and k[:14] not in dg_keys]
        report["sets"][name] = {
            "n": n,
            "in_keithtyser_94m": len(in_kt),
            "pct_keithtyser_94m": round(len(in_kt) / max(n, 1), 4),
            "in_keithtyser_np_flag": len(kt_np),
            "in_keithtyser_lotus": len(kt_lt),
            "in_v66ag_v2_pool_or_dg": len(in_v66p),
            "in_kt94m_but_not_v2_pool": len(new_over_pool),
        }
        print(
            f"{name:34s} | {n:4d} | {len(in_kt):4d} ({100*len(in_kt)/max(n,1):4.1f}%) | "
            f"{len(kt_np):7d} | {len(kt_lt):8d} | {len(in_v66p):4d} ({100*len(in_v66p)/max(n,1):4.1f}%) | "
            f"{len(new_over_pool):4d} ({100*len(new_over_pool)/max(n,1):4.1f}%)"
        )

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(f"\nSAVED -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
