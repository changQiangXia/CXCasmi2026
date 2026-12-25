#!/usr/bin/env python3
"""Exact parity + speedup test for `src/fiora_batched.py` vs official `fiora_score.py` on 30 P_HARD molecules."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT))
from src.fiora_batched import MODES, _clean_spectrum, load_fiora_bundle, score_fiora_batched


def main() -> None:
    bundle = load_fiora_bundle(
        ROOT / "datasets/pretrained_wheels/casmi26-fiora-os-v1",
        ROOT / "experiments/pretrained-wheels-bench/fiora_site",
        device="cuda",
    )
    hi = pd.read_parquet(ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500.parquet")
    ref = pd.read_parquet(ROOT / "experiments/pretrained-wheels-bench/phard_fiora_preds.parquet")
    hi["ref_fiora"] = ref["fiora"].to_numpy(dtype=np.float32)
    sp = pd.read_parquet(ROOT / "experiments/hardiso-timstof500-v2/hardiso_timstof500_spec_idx.parquet")
    peaks_mz = np.load(ROOT / "data/wave5_165m/peaks_mz.npy", mmap_mode="r")
    peaks_int = np.load(ROOT / "data/wave5_165m/peaks_int.npy", mmap_mode="r")

    test_mids = hi["molecule_id"].unique()[:30].tolist()
    hi_sub = hi[hi["molecule_id"].isin(test_mids)]
    sp_sub = sp[sp["molecule_id"].isin(test_mids)]

    specs_by_mid: dict[str, list] = {}
    for r in sp_sub.itertuples(index=False):
        ad = str(r.adduct)
        if ad not in MODES:
            continue
        ev = float(r.ce_mean) if np.isfinite(r.ce_mean) else float("nan")
        if not (np.isfinite(ev) and 1.0 < ev <= 100.0):
            continue
        si, pl = int(r.spec_idx), int(r.peaks_len)
        qmz, qit = _clean_spectrum(peaks_mz[si, :pl], peaks_int[si, :pl], float(r.precursor_mz))
        if len(qmz):
            specs_by_mid.setdefault(str(r.molecule_id), []).append((ad, ev, qmz, qit))

    cands_by_mid = {str(m): list(dict.fromkeys(g["smiles"].astype(str).tolist())) for m, g in hi_sub.groupby("molecule_id", sort=False)}
    for nw in (1, 8):
        scores, _, stats = score_fiora_batched(bundle, specs_by_mid, cands_by_mid, batch_size=128, num_workers=nw, log_prefix=f"[FIORA nw={nw}]")
        diffs = []
        for mid, smi, rval in zip(hi_sub["molecule_id"].astype(str), hi_sub["smiles"].astype(str), hi_sub["ref_fiora"]):
            nv = (scores.get(mid) or {}).get(smi)
            if np.isfinite(rval):
                assert nv is not None and np.isfinite(nv), f"Missing {mid} {smi}"
                diffs.append(abs(float(nv) - float(rval)))
            else:
                assert nv is None, f"Unexpected score {mid} {smi}: {nv}"
        diffs_a = np.asarray(diffs)
        print(
            f"PARITY (nw={nw}, 30 mols, {len(diffs_a)} pairs): "
            f"max_abs_diff={diffs_a.max():.2e} p99={np.percentile(diffs_a, 99):.2e} mean={diffs_a.mean():.2e} | total_s={stats['total_s']}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
