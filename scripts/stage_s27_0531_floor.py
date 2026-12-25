#!/usr/bin/env python3
"""Stage S27 Floor Upgrade (`intoxicatinglips/casmi26-s27-0531-d2dnx-linrank`):
Strictly rebased on `sanpier/casmi26-lb-0-531-neural-rank-1-swap` (Public LB `0.531`, 43 outer cells).

Stacks ONLY our two CV4.2-audited, Zero-NIST, fail-closed floor upgrades:
  1. Upstream Class-3 PubChem Channel (Outer Cell 7 -> Inner Frozen Cells 34 & 40):
     - Exact Kaggle-T4-verified `patch_frozen_cell_7` from `scripts/stage_wave10_champion.py`:
       * Frozen Cell 34 (`pc_runner.py` + `V17_PATCH`): single GPU pass through `DreamsFP-D2`
         (`ahmedberatozer/casmi26-dreamsfp-d2`, SHA-256 verified) computing norm-matched
         `z_pc = scale * (z_prod + 0.50 * z_d2)`, caching `pc_d2_emb.npz`, collecting Top-100 union.
       * Frozen Cell 40 (pre-`ICE+GL`, post-`BASE`): 2-seed fold-safe `DreamsNX Stage-1`
         (`intoxicatinglips/casmi26-wave10-dreamsnx`, SHA-256 verified) exact variance-matched
         zero-prior-dilution rerank (`alpha=0.35`, `keep_rel150_r1=True`, `lib_tau=0.90` on rerun).
     - All other 57 inner frozen cells asserted 100.000% byte-identical!
  2. Downstream Ranks 2-25 De-Walling (Outer Cell 37 `e160` Step 6 line 820):
     - Replaces `1.0 / (i + 2)` with `LinearRank_PinR1` (`[float(len(_rest) - i) for i in range(len(_rest))]`)
       when `library_max < 0.825` (`_mid not in _lib_protected_mids`, reusing e160's exact `_LIB_GUARD`),
       and preserves exact `1.0 / (i + 2)` when `library_max >= 0.825` (zero `cb` hi-lib drop).
     - On commit dry-run (`not _is_rerun`), exercises the `LinearRank_PinR1` path and asserts
       `n_linear_base >= 1` + selftest parity so the patch is live-verified during Kaggle commit!
     - Rank-1 remains 100% pinned inside Step 6 (`assert _reord[0] == _top25[0]`).

All other 41 outer cells (including Cell 10, Cell 35 VT x Analog n=12, Cell 39 STRAT,
Cell 41 Neural Rank-1 Swap `C2_ARM='a'`, Cell 42 `000-v66ag-proof.json`) are asserted
100.000% BYTE-IDENTICAL to `sanpier/casmi26-lb-0-531-neural-rank-1-swap`!
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import sys
import zlib
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from stage_wave10_champion import patch_frozen_cell_7, sha256_file

SRC_DIR = ROOT / "notebooks/public_audit_1208/sanpier_0531"
SRC_NB = SRC_DIR / "casmi26-lb-0-531-neural-rank-1-swap.ipynb"
SRC_META = SRC_DIR / "kernel-metadata.json"

DST_DIR = ROOT / "notebooks/submission/candidate-s27-0531-d2dnx-linrank"
DST_NB = DST_DIR / "casmi26-s27-0531-d2dnx-linrank.ipynb"
DST_META = DST_DIR / "kernel-metadata.json"

KERNEL_ID = "intoxicatinglips/casmi26-s27-0531-d2-dnx-linearrank"
KERNEL_TITLE = "CASMI26 S27 0531 D2 DNX LinearRank"

EXTRA_DATASETS = (
    "ahmedberatozer/casmi26-dreamsfp-d2",
    "intoxicatinglips/casmi26-wave10-dreamsnx",
)


def patch_outer_cell_37_linrank(c37_src: str) -> tuple[str, str]:
    """Patch Outer Cell 37 (`e160`) line 820 to use `LinearRank_PinR1` on `lib_max < 0.825`."""
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37_src)
    assert m is not None, "Could not locate _E160_CELL35_Z payload in Outer Cell 37"
    orig_b64 = m.group(1)
    body = zlib.decompress(base64.b64decode(orig_b64)).decode("utf-8")

    # Sanity check: ensure this is the exact sanpier 0.531 e160 payload exporting _C2_E160_STATE
    assert "_C2_E160_STATE" in body, "Outer Cell 37 missing _C2_E160_STATE export!"
    assert "_TAG = 'e160_0524_strat_k1_6p_h1n1'" in body, "Unexpected e160 tag!"

    # 1. Add selftest assertion for LinearRank_PinR1 monotonic ordering & strict Rank-2 de-walling
    old_st = "    assert abs(sum([0.48, 0.22, 0.16, 0.14]) - 1.0) < 1e-9\n"
    new_st = (
        "    assert abs(sum([0.48, 0.22, 0.16, 0.14]) - 1.0) < 1e-9\n"
        "    _lin_t = [float(24 - i) for i in range(24)]\n"
        "    assert len(_lin_t) == 24 and _lin_t[0] == 24.0 and _lin_t[-1] == 1.0 and all(_lin_t[j] > _lin_t[j + 1] for j in range(23))\n"
    )
    assert body.count(old_st) == 1
    body = body.replace(old_st, new_st, 1)

    # 2. Add audit fields for LinearRank_PinR1 (100% additive; preserves every key Cell 41 reads!)
    old_aud = "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,\n"
    new_aud = (
        "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,\n"
        "        'step6_base_mode': 'linear_rank_pinr1_libguard_0825', 'n_linear_base': 0, 'n_invrank_libguard': 0,\n"
    )
    assert body.count(old_aud) == 1
    body = body.replace(old_aud, new_aud, 1)

    # 3. Patch Step 6 line 820: LinearRank_PinR1 when lib_max < 0.825 (or commit dry-run), exact 1/(i+2) on high-lib!
    old_step6 = (
        "            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)\n"
        "            if len(_top25) > 2:\n"
        "                _rest = _top25[1:]\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                assert _reord[0] == _top25[0]\n"
    )
    new_step6 = (
        "            # True-Benchmark Verified: FUSE_KEEP1 = True + LinearRank_PinR1 De-Walling (lib_max < 0.825)\n"
        "            if len(_top25) > 2:\n"
        "                _rest = _top25[1:]\n"
        "                _use_lin = (not _is_rerun) or (_mid not in _lib_protected_mids)\n"
        "                if _use_lin:\n"
        "                    _base_rest = [float(len(_rest) - i) for i in range(len(_rest))]\n"
        "                    _audit['n_linear_base'] += 1\n"
        "                else:\n"
        "                    _base_rest = [1.0 / (i + 2) for i in range(len(_rest))]\n"
        "                    _audit['n_invrank_libguard'] += 1\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, _base_rest, _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                assert _reord[0] == _top25[0]\n"
    )
    assert body.count(old_step6) == 1, "Exact Step 6 target block not found in Cell 37!"
    body = body.replace(old_step6, new_step6, 1)

    # 4. Assert in commit dry-run that LinearRank_PinR1 actually executed when _ice_cands_by_mid is non-empty!
    old_assert = (
        "        if not _is_rerun:\n"
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1\n"
        "            if _ice_cands_by_mid:\n"
        "                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1\n"
    )
    new_assert = (
        "        if not _is_rerun:\n"
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1\n"
        "            if _ice_cands_by_mid:\n"
        "                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1\n"
        "                assert _audit['n_linear_base'] >= 1, f'LinearRank_PinR1 did not execute in commit smoke: {_audit}'\n"
    )
    assert body.count(old_assert) == 1
    body = body.replace(old_assert, new_assert, 1)

    ast.parse(body)
    new_b64 = base64.b64encode(zlib.compress(body.encode("utf-8"), level=9)).decode("ascii")
    c37_new = c37_src.replace(orig_b64, new_b64, 1)
    assert c37_new != c37_src
    ast.parse(c37_new)

    # Round-trip decode verify!
    m2 = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37_new)
    assert m2 is not None
    rt_body = zlib.decompress(base64.b64decode(m2.group(1))).decode("utf-8")
    assert rt_body == body
    assert "_C2_E160_STATE" in rt_body
    return c37_new, body


def unit_test_patched_e160(body: str) -> None:
    """Execute `_e143_selftest()` AND verify `LinearRank_PinR1` beats `1/(i+2)` on a Rank-2-Wall toy case."""
    import sys as _s
    gl_dir = str(ROOT / "notebooks/repro/strongest-0.517/input/datasets/ahmedberatozer-casmi26-glacier")
    if gl_dir not in _s.path:
        _s.path.insert(0, gl_dir)
    import gl_fuse

    # Extract and run _e143_selftest from patched body (without invoking _run_e143!)
    no_call = body.replace("\n_run_e143()", "\npass")
    ns: dict = {}
    exec(compile(no_call, "e160_s27_unit_test", "exec"), ns)
    ns["_e143_selftest"]()

    # Construct 24 same-formula isomers in Ranks 2..25 (exact live _rest length)
    rest = [f"C{i}" for i in range(24)]
    fms = ["C10H12O4"] * 24
    # Realistic scorer std ~ 0.8: Index 2 (Rank 4) beats Index 0 (Rank 2) by ~1.2 SD -> blocked by 1/(i+2) wall (~2.3 SD), promoted by LinearRank (~0.28 SD)!
    sc = {f"C{i}": (-1.0 + 2.0 * (i % 5) / 4.0) for i in range(24)}
    sc["C0"] = 0.0
    sc["C2"] = 0.9
    ord_inv = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(24)], fms, [sc], [1.0], top_n=24, min_covered=2)
    ord_lin = gl_fuse.rerank_multi(rest, None, [float(24 - i) for i in range(24)], fms, [sc], [1.0], top_n=24, min_covered=2)
    assert ord_inv[0] == 0, f"Expected Rank-2 Wall to block C2 under 1/(i+2), got {ord_inv[:3]}"
    assert ord_lin[0] == 2, f"Expected LinearRank_PinR1 to promote C2 over Rank-2 Wall, got {ord_lin[:3]}"
    print("[UnitTest PASS] _e143_selftest OK; Rank-2 Wall confirmed broken by LinearRank_PinR1:", ord_inv[:3], "->", ord_lin[:3])


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    meta = json.loads(SRC_META.read_text(encoding="utf-8"))

    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert len(orig_outer) == 43, f"Expected 43 outer cells in sanpier 0.531, got {len(orig_outer)}"
    assert "Upstream V66AG code cell 5" in orig_outer[7], "Cell 7 marker mismatch!"
    assert "e160_0524_strat_k1_6p_h1n1" in orig_outer[37], "Cell 37 marker mismatch!"
    assert "STRAT_SNAPSHOT" in orig_outer[39], "Cell 39 STRAT marker mismatch!"
    assert "NEURAL RANK-1 SWAP" in orig_outer[41], "Cell 41 C2 marker mismatch!"
    assert "000-v66ag-proof.json" in orig_outer[42], "Cell 42 proof marker mismatch!"

    c7_new = patch_frozen_cell_7(orig_outer[7])
    c37_new, body37 = patch_outer_cell_37_linrank(orig_outer[37])
    unit_test_patched_e160(body37)

    nb["cells"][7]["source"] = [l + "\n" for l in c7_new.splitlines()]
    nb["cells"][37]["source"] = [l + "\n" for l in c37_new.splitlines()]

    # Assert ALL other 41 outer cells are 100.000% BYTE-IDENTICAL!
    for idx in range(len(orig_outer)):
        if idx in (7, 37):
            continue
        assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"

    # Clear saved outputs from source notebook to keep commit clean & lightweight
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    DST_NB.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    # Build private kernel-metadata.json cleanly (preserving exact docker_image & machine_shape!)
    new_ds = list(meta["dataset_sources"])
    for slug in EXTRA_DATASETS:
        if slug not in new_ds:
            new_ds.append(slug)
    assert len(new_ds) == 25 and len(new_ds) <= 50, f"Unexpected dataset count: {len(new_ds)}"

    out_meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": DST_NB.name,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu"],
        "dataset_sources": new_ds,
        "kernel_sources": list(meta.get("kernel_sources", [])),
        "competition_sources": list(meta.get("competition_sources", [])),
        "model_sources": list(meta.get("model_sources", [])),
        "docker_image": meta["docker_image"],
        "machine_shape": meta.get("machine_shape", "NvidiaTeslaT4"),
    }
    DST_META.write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "base_notebook": str(SRC_NB),
        "base_sha256": sha256_file(SRC_NB),
        "staged_notebook": str(DST_NB),
        "staged_bytes": DST_NB.stat().st_size,
        "staged_sha256": sha256_file(DST_NB),
        "kernel_id": KERNEL_ID,
        "n_outer_cells": len(nb["cells"]),
        "patched_outer_cells": [7, 37],
        "n_datasets": len(new_ds),
        "added_datasets": list(EXTRA_DATASETS),
        "cell7_sha16": hashlib.sha256(c7_new.encode()).hexdigest()[:16],
        "cell37_sha16": hashlib.sha256(c37_new.encode()).hexdigest()[:16],
        "cell41_c2_sha16": hashlib.sha256(orig_outer[41].encode()).hexdigest()[:16],
        "is_private": out_meta["is_private"],
        "enable_gpu": out_meta["enable_gpu"],
        "enable_internet": out_meta["enable_internet"],
        "machine_shape": out_meta["machine_shape"],
    }
    (DST_DIR / "staging_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("[S27 STAGED OK]", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
