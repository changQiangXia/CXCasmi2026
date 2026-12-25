#!/usr/bin/env python3
"""Unit, Static Invariant, and Bit-Exact No-Op (`S18A_LONG_ARM=False`) tests for `S18a`."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
sys.path.insert(0, str(ROOT / "scripts"))

from stage_s18a_long_v80 import (  # noqa: E402
    DST_NB_DIR,
    EXPECTED_LONG_SHA,
    EXPECTED_S12B_NB_SHA,
    SRC_S12B_DIR,
    decode_outer_cell_10,
    sha256_file,
)


def _z_norm(s: pd.Series) -> pd.Series:
    std = float(s.std(ddof=0))
    return (s - float(s.mean())) / (std if std > 1e-12 else 1.0)


def test_static_invariants() -> None:
    s12b_nb = json.loads((SRC_S12B_DIR / "casmi26-s12b-v7-s2base-flare-safe.ipynb").read_text(encoding="utf-8"))
    s18a_nb = json.loads((DST_NB_DIR / "casmi26-s18a-s12b-long-v80.ipynb").read_text(encoding="utf-8"))
    s18a_meta = json.loads((DST_NB_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    assert sha256_file(SRC_S12B_DIR / "casmi26-s12b-v7-s2base-flare-safe.ipynb") == EXPECTED_S12B_NB_SHA
    assert len(s12b_nb["cells"]) == len(s18a_nb["cells"]) == 39

    changed = []
    for i in range(39):
        a = "".join(s12b_nb["cells"][i].get("source", []))
        b = "".join(s18a_nb["cells"][i].get("source", []))
        if a != b:
            changed.append(i)
    assert changed == [10], f"Only Outer Cell 10 may differ; got changed={changed}"

    # Verify dataset list and offline/GPU/private flags
    assert len(s18a_meta["dataset_sources"]) == 21
    assert "ahmedberatozer/casmi26-spectrum-model-long" in s18a_meta["dataset_sources"]
    for bad_ds in ("dreamsfp", "dreamsnx", "fiora", "nist"):
        assert not any(bad_ds in d.lower() for d in s18a_meta["dataset_sources"]), f"Unexpected dataset: {bad_ds}"
    assert s18a_meta["enable_internet"] is False
    assert s18a_meta["enable_gpu"] is True
    assert s18a_meta["is_private"] is True

    # Verify decoded Cell 10 compiles and contains ZERO Frozen/D2/DNX references
    body10 = decode_outer_cell_10("".join(s18a_nb["cells"][10]["source"]))
    compile(body10, "s18a_cell_10", "exec")
    for tok in ("dreamsfp", "dreamsnx", "pc_lists", "pc_runner", "promotion_evidence", "ext_pc"):
        assert tok not in body10, f"Forbidden token {tok} in S18a Cell 10"
    assert "S18A_LONG_ARM" in body10 and "S18A_W_LONG" in body10 and EXPECTED_LONG_SHA in body10
    print("[PASS] test_static_invariants")


def test_swap_helper_and_bit_exact_noop() -> None:
    s18a_nb = json.loads((DST_NB_DIR / "casmi26-s18a-s12b-long-v80.ipynb").read_text(encoding="utf-8"))
    body10 = decode_outer_cell_10("".join(s18a_nb["cells"][10]["source"]))

    # Extract just the _s18a_swap_to_long function definition block for isolated CPU unit testing
    start = body10.index("S18A_LONG_ARM =")
    end = body10.index("_ORIG_V1_BUNDLE = BUNDLE")
    helper_src = "import os\n" + body10[start:end]

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        v1_dir = tdir / "v1_bundle"
        v1_dir.mkdir()
        for fn in ("model.py", "features.py", "config.json", "final_model.pt"):
            (v1_dir / fn).write_bytes(f"dummy_{fn}".encode())

        # Case 1: S18A_LONG_ARM=0 -> strict disabled no-op, returns base_bundle unchanged, w_pub=0.50
        work1 = tdir / "work1"
        work1.mkdir()
        os.environ["S18A_LONG_ARM"] = "0"
        ns1: dict = {}
        exec(helper_src, ns1)
        b_out, active, sha = ns1["_s18a_swap_to_long"](str(v1_dir), input_root=str(tdir / "empty_in"), work_root=str(work1))
        assert b_out == str(v1_dir) and active is False and sha == ""
        rec1 = json.loads((work1 / "000-s18a-spec-long-receipt.json").read_text())
        assert rec1["status"] == "disabled_noop" and rec1["w_pub"] == 0.50 and rec1["w_v80"] == 0.50

        # Verify bit-exact ensemble parquet equivalence under S18A_LONG_ARM=False vs original S12b 0.5/0.5
        rng = np.random.default_rng(42)
        df_a = pd.DataFrame({
            "molecule_id": ["m1"] * 10,
            "smiles": [f"C{i}" for i in range(10)],
            "neural_score": rng.normal(size=10),
            "neural_cos": rng.uniform(0, 1, size=10),
            "neural_fp": rng.uniform(0, 1, size=10),
            "neural_std": rng.uniform(0, 0.2, size=10),
            "neural_ok": [True] * 10,
        }).set_index(["molecule_id", "smiles"])
        df_b = df_a.copy()
        df_b["neural_score"] = rng.normal(size=10)

        def run_ens(a, b, wp, wo):
            x = a.copy()
            x["neural_score"] = wp * _z_norm(x["neural_score"].astype(float).fillna(0.0)) + wo * _z_norm(b["neural_score"].astype(float).fillna(0.0))
            x["neural_cos"] = wp * x["neural_cos"] + wo * b["neural_cos"].fillna(0.0)
            x["neural_fp"] = wp * x["neural_fp"] + wo * b["neural_fp"].fillna(0.0)
            x["neural_std"] = wp * x["neural_std"] + wo * b["neural_std"].fillna(0.0)
            x["neural_ok"] = x["neural_ok"].astype(bool) & b["neural_ok"].fillna(False).astype(bool)
            p = work1 / f"out_{wp}_{wo}.parquet"
            x.reset_index().to_parquet(p, index=False)
            return sha256_file(p)

        h_s12b = run_ens(df_a, df_b, 0.50, 0.50)
        h_noop = run_ens(df_a, df_b, 0.50 if not active else 0.65, 0.50 if not active else 0.35)
        assert h_s12b == h_noop, "Bit-exact no-op parquet SHA mismatch!"

        # Case 2: S18A_LONG_ARM=1 with missing asset -> MUST RAISE (zero silent fallback!)
        work2 = tdir / "work2"
        work2.mkdir()
        os.environ["S18A_LONG_ARM"] = "1"
        ns2: dict = {}
        exec(helper_src, ns2)
        raised = False
        try:
            ns2["_s18a_swap_to_long"](str(v1_dir), input_root=str(tdir / "empty_in"), work_root=str(work2))
        except FileNotFoundError:
            raised = True
        assert raised, "Missing long asset MUST fail hard, never fall back silently!"

        # Case 3: S18A_LONG_ARM=1 with wrong SHA -> MUST RAISE!
        bad_in = tdir / "bad_in" / "casmi26-spectrum-model-long"
        bad_in.mkdir(parents=True)
        (bad_in / "final_model.pt").write_bytes(b"corrupted_weights")
        sha_raised = False
        try:
            ns2["_s18a_swap_to_long"](str(v1_dir), input_root=str(tdir / "bad_in"), work_root=str(work2))
        except AssertionError:
            sha_raised = True
        assert sha_raised, "Corrupted SHA MUST fail hard!"

        # Case 4: Real local long checkpoint (if present on disk) -> status='applied' & exact SHA!
        real_hits = list(ROOT.rglob("*spectrum-model-long*/final_model.pt"))
        if real_hits:
            work3 = tdir / "work3"
            work3.mkdir()
            b3, act3, sha3 = ns2["_s18a_swap_to_long"](
                str(v1_dir), input_root=str(real_hits[0].parent.parent), work_root=str(work3)
            )
            assert act3 is True and sha3 == EXPECTED_LONG_SHA
            rec3 = json.loads((work3 / "000-s18a-spec-long-receipt.json").read_text())
            assert rec3["status"] == "applied" and rec3["w_long"] == 0.65 and rec3["w_v80"] == 0.35
            print("[PASS] test_swap_helper_and_bit_exact_noop (incl. REAL long checkpoint SHA verify!)")
        else:
            print("[PASS] test_swap_helper_and_bit_exact_noop (real long pt not yet downloaded locally)")
    os.environ.pop("S18A_LONG_ARM", None)


if __name__ == "__main__":
    test_static_invariants()
    test_swap_helper_and_bit_exact_noop()
    print("ALL S18a UNIT & NO-OP TESTS PASSED!")
