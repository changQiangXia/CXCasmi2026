#!/usr/bin/env python3
"""Stage `S32b-Pure0531-L0-R2ONLY` Production Notebook (`casmi26-s32b-pure0531-l0-r2only.ipynb`).

Exact orthogonal partner of `cdx(max)`-GO `S33b-Pure0531-AdaptiveR1`:
  - Cells `0..42` AND Cell `44`: **100.000% BYTE-IDENTICAL** to verified `S33b-Pure0531-AdaptiveR1`
    (so `Outer[7]` is 100% byte-identical to live-verified `0.531` `S28b`, `Outer[37]` is pure
    standalone downstream `R2 D2+DNX`, `Outer[42]` is `4xXPhys + 4PX OVF`, `Outer[44]` is V66AG Proof).
  - Cell `43`: Exact same trusted-bootstrap loader and exact same 9 SHA-256 hashes pointing to
    `intoxicatinglips/casmi26-s33-meta`, with `r1_enabled=False` pinned directly into the runner call
    so Rank-1 is NEVER modified by Outer[43] (bit-exact `S32-L0-R2ONLY` Ranks 2..25!).
  - Total serialized `.ipynb` strictly asserted `< 990,000` bytes!
"""
from __future__ import annotations

import ast
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.eval_s22_s2_3way0leak_master import CV50_SLATES, EXPECTED_CV50_SHA

S33B_DIR = ROOT / "notebooks/submission/candidate-s33b-pure0531-adaptive-r1"
S33B_NB = S33B_DIR / "casmi26-s33b-pure0531-adaptive-r1.ipynb"
EXPECTED_S33B_SHA = "4187bb9d61e3d3dc2c3be98a57877d53043b1e1187d78aad834420f0cab497a5"

META_DIR = ROOT / "notebooks/submission/candidate-s33-adaptive-r1/casmi26-s33-meta"
POOL_DIR = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool"

DST_DIR = ROOT / "notebooks/submission/candidate-s32b-pure0531-l0-r2only"
DST_NB_NAME = "casmi26-s32b-pure0531-l0-r2only.ipynb"
MAX_IPYNB_BYTES = 990_000


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA
    assert sha256_file(CV50_SLATES) == EXPECTED_CV50_SHA
    assert sha256_file(S33B_NB) == EXPECTED_S33B_SHA, f"S33b SHA mismatch: {sha256_file(S33B_NB)}"

    nb_s33b = json.loads(S33B_NB.read_text(encoding="utf-8"))
    nb_s32b = json.loads(S33B_NB.read_text(encoding="utf-8"))
    assert len(nb_s33b["cells"]) == 45

    c43_orig = "".join(nb_s33b["cells"][43]["source"])
    target_snip = "        input_root=in_root,\n        _fault_hook=_fault_hook,\n    )"
    repl_snip = "        r1_enabled=False,\n        input_root=in_root,\n        _fault_hook=_fault_hook,\n    )"
    assert c43_orig.count(target_snip) == 1, "Expected exact single runner call in Outer[43]!"
    c43_new = c43_orig.replace(target_snip, repl_snip, 1)
    c43_new = c43_new.replace(
        "# ===== S33-AdaptiveR1 (Outer[43]): Trusted-Bootstrap Loader over Verified GREEN S32-L0-R2ONLY =====",
        "# ===== S32b-Pure0531-L0-R2ONLY (Outer[43]): Trusted-Bootstrap Loader (r1_enabled=False pinned) =====",
        1,
    )
    ast.parse(c43_new)
    nb_s32b["cells"][43]["source"] = c43_new

    # Assert 44/45 cells 100% byte-identical to verified S33b!
    for ci in list(range(43)) + [44]:
        assert nb_s32b["cells"][ci] == nb_s33b["cells"][ci], f"Cell {ci} unexpectedly differs from S33b!"

    DST_DIR.mkdir(parents=True, exist_ok=True)
    dst_nb_path = DST_DIR / DST_NB_NAME
    nb_bytes = (json.dumps(nb_s32b, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
    assert len(nb_bytes) < MAX_IPYNB_BYTES, f"S32b too large: {len(nb_bytes)}"
    dst_nb_path.write_bytes(nb_bytes)
    dst_nb_sha = sha256_file(dst_nb_path)

    # Write kernel-metadata.json (exact same 28 datasets as S33b!)
    km_s33b = json.loads((S33B_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    km_s32b = dict(km_s33b)
    km_s32b["id"] = "intoxicatinglips/casmi26-s32b-pure0531-l0-r2only"
    km_s32b["title"] = "CASMI26 S32b Pure0531 L0 R2ONLY"
    km_s32b["code_file"] = DST_NB_NAME
    km_s32b["enable_gpu"] = True
    km_s32b["enable_internet"] = False
    assert len(km_s32b["dataset_sources"]) == 28
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(km_s32b, indent=2) + "\n", encoding="utf-8")

    # Quick live execution check of Outer[43] proving r1_enabled=False is honored!
    import os
    import pandas as pd

    with tempfile.TemporaryDirectory(prefix="s32b_chk_") as td:
        tdp = Path(td)
        sub_p = tdp / "submission.csv"
        pd.DataFrame([{"molecule_id": f"m_{i:02d}", "smiles": "CCO;CCN;CCC"} for i in range(12)]).to_csv(sub_p, index=False)
        pre_sha = sha256_file(sub_p)
        gdict = {
            "__name__": "_s33_unit_test",
            "ROOT": str(tdp),
            "IS_RERUN": False,
            "_C2_E160_STATE": {"_is_rerun": False, "_v10_out": {}, "_v9_out": {}, "_cp_out": {}, "_v11_out": {}, "_ice_out": {}, "_gl_out": {}, "_d2_out": {}, "_dnx_out": {}},
            "_S32_STATE": {"s20_s2": {}, "s20_s3": {}, "s22_s1": {}, "s22_s2": {}, "lib_max": {}, "is_rerun": False},
        }
        exec(compile(c43_new, "s32b_outer43", "exec"), gdict)
        saved = {k: os.environ.get(k) for k in ("S33_META_DIR", "S32_TRAIN_STRUCTS", "S32_LISTWISE_ALPHA", "S33_R1_ENABLED")}
        try:
            os.environ["S33_META_DIR"] = str(META_DIR)
            os.environ["S32_TRAIN_STRUCTS"] = str(POOL_DIR / "train_structs.parquet")
            os.environ["S32_LISTWISE_ALPHA"] = "0.0"
            os.environ["S33_R1_ENABLED"] = "1"  # Must be overridden by pinned r1_enabled=False!
            rec = gdict["_s33_bootstrap"]()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        assert rec["r1_enabled"] is False, f"r1_enabled was not pinned False: {rec}"
        assert rec["status"] == "skipped_alpha_zero" and sha256_file(sub_p) == pre_sha

    # Verify zero bytecode in shared casmi26-s33-meta dir
    assert not list(META_DIR.rglob("*.pyc")) and not list(META_DIR.rglob("__pycache__"))

    manifest = dict(
        parent_s33b_sha256=EXPECTED_S33B_SHA,
        staged_nb_path=str(dst_nb_path),
        staged_nb_bytes=len(nb_bytes),
        headroom_under_990k_bytes=MAX_IPYNB_BYTES - len(nb_bytes),
        staged_nb_sha256=dst_nb_sha,
        n_cells=len(nb_s32b["cells"]),
        byte_identical_cells="0..42 and 44 identical to cdx(max)-GO S33b (Outer[7] == live 0.531 S28b!)",
        outer43_r1_enabled_pinned=False,
        shared_meta_dataset="intoxicatinglips/casmi26-s33-meta",
        n_datasets=len(km_s32b["dataset_sources"]),
    )
    (DST_DIR / "s32b_staging_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
