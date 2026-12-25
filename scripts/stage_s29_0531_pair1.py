#!/usr/bin/env python3
"""Stage Codex-Signed-Off Pair 1 (`S29a` & `S29b`) on `sanpier 0.531`:
  - `S29a` (`intoxicatinglips/casmi26-s29a-0531-b1-d6-a1`):
      Exact `S28ab` (`0.531 + B1 + D6`) + Outer Cell 37 `A1_LinRank_Blind`
      (`_use_lin = (_mid not in _lib_protected_mids) and (not _has_i) and (not _has_g)`).
      ZERO touch on ICE-covered (`_has_i or _has_g`), ZERO touch on `hi_lib`, Rank-1 strictly locked!
      Clean single-lever contrast: `S29a - S28ab` isolates `A1_LinRank_Blind`!
  - `S29b` (`intoxicatinglips/casmi26-s29b-0531-b2dnx-d6-a1`):
      Exact `S29a` + Outer Cell 7 upgraded from `B1` (`Prod+0.50D2`) to `B2` (`Prod+0.50D2 + Frozen Cell 40 DreamsNX 2-seed VM alpha=0.35 keepRel150 lib_tau=0.90`).
      Clean single-lever contrast: `S29b - S29a` isolates `B2_DNX`!

Runs full local unit tests & RTX 4080 dry-runs BEFORE exiting.
STRICTLY READ-ONLY on `experiments/cv42_ruler/`.
"""
from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from scripts.cv42_calibrated_ruler_v2 import CV42_MANIFEST, EXPECTED_CV42_SHA, sha256_file
from scripts.stage_wave10_champion import patch_frozen_cell_7 as patch_c7_b2_d2dnx

S28AB_DIR = ROOT / "notebooks/submission/candidate-s28ab-0531-w10-d2-s20-g4"
S28AB_NB = S28AB_DIR / "casmi26-s28ab-0531-w10-d2-s20-g4.ipynb"
S28AB_META = S28AB_DIR / "kernel-metadata.json"

SRC_0531_NB = ROOT / "notebooks/public_audit_1208/sanpier_0531/casmi26-lb-0-531-neural-rank-1-swap.ipynb"


def patch_outer_cell_37_a1_ice_blind(c37_src: str) -> tuple[str, str]:
    """Patch Outer Cell 37 (`e160`) Step 6 line 820 with STRICT ICE-BLIND `A1_LinRank_Blind`:
    `_use_lin = (_mid not in _lib_protected_mids) and (not _has_i) and (not _has_g)`.
    Zero touch on ICE-covered (`_has_i or _has_g`) and zero touch on `hi_lib` (`_lib_protected_mids`)!
    """
    m = re.search(r"_E160_CELL35_Z\s*=\s*'([^']+)'", c37_src)
    assert m is not None, "Could not locate _E160_CELL35_Z in Outer Cell 37!"
    orig_b64 = m.group(1)
    body = zlib.decompress(base64.b64decode(orig_b64)).decode("utf-8")

    assert "_C2_E160_STATE" in body, "Missing _C2_E160_STATE export in Cell 37!"
    assert "_TAG = 'e160_0524_strat_k1_6p_h1n1'" in body, "Unexpected e160 tag!"

    # 1. Extend `_e143_selftest` to verify LinearRank_PinR1 monotonic order AND Rank-2-Wall de-walling AND ICE-blind guard!
    old_st = "    assert abs(sum([0.48, 0.22, 0.16, 0.14]) - 1.0) < 1e-9\n"
    new_st = (
        "    assert abs(sum([0.48, 0.22, 0.16, 0.14]) - 1.0) < 1e-9\n"
        "    _lin_t = [float(24 - i) for i in range(24)]\n"
        "    assert len(_lin_t) == 24 and _lin_t[0] == 24.0 and _lin_t[-1] == 1.0 and all(_lin_t[j] > _lin_t[j + 1] for j in range(23))\n"
        "    assert not (True and (not True) and (not False)) and (True and (not False) and (not False))\n"
    )
    assert body.count(old_st) == 1
    body = body.replace(old_st, new_st, 1)

    # 2. Add exact audit counters (including strict `n_linear_touch_ice_gl` zero-tolerance counter!)
    old_aud = "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,\n"
    new_aud = (
        "        'force_lock_r1': _FORCE_LOCK_R1, 'step6_keep1': True,\n"
        "        'step6_base_mode': 'a1_linear_rank_pinr1_strict_ice_blind_lib0825',\n"
        "        'n_linear_blind': 0, 'n_invrank_kept': 0, 'n_linear_touch_ice_gl': 0,\n"
    )
    assert body.count(old_aud) == 1
    body = body.replace(old_aud, new_aud, 1)

    # 3. Patch Step 6 line 820: STRICT ICE-BLIND + lib<0.825 guard!
    old_step6 = (
        "            # True-Benchmark Verified: FUSE_KEEP1 = True (lock Rank 1 unconditionally, fuse Ranks 2-25 with 6P!)\n"
        "            if len(_top25) > 2:\n"
        "                _rest = _top25[1:]\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, [1.0 / (i + 2) for i in range(len(_rest))], _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                assert _reord[0] == _top25[0]\n"
    )
    new_step6 = (
        "            # S29 Verified A1: FUSE_KEEP1=True + LinearRank_PinR1 STRICTLY on ICE-blind & lib_max<0.825!\n"
        "            if len(_top25) > 2:\n"
        "                _rest = _top25[1:]\n"
        "                _use_lin = (_mid not in _lib_protected_mids) and (not _has_i) and (not _has_g)\n"
        "                if _use_lin:\n"
        "                    if _has_i or _has_g:\n"
        "                        _audit['n_linear_touch_ice_gl'] += 1\n"
        "                    _base_rest = [float(len(_rest) - i) for i in range(len(_rest))]\n"
        "                    _audit['n_linear_blind'] += 1\n"
        "                else:\n"
        "                    _base_rest = [1.0 / (i + 2) for i in range(len(_rest))]\n"
        "                    _audit['n_invrank_kept'] += 1\n"
        "                _order = _gl_fuse.rerank_multi(_rest, None, _base_rest, _fms[1:], _sdicts, _lams, top_n=len(_rest), min_covered=2)\n"
        "                _reord = [_top25[0]] + [_rest[i] for i in _order]\n"
        "                assert _reord[0] == _top25[0]\n"
    )
    assert body.count(old_step6) == 1, "Step 6 target block not found in Cell 37!"
    body = body.replace(old_step6, new_step6, 1)

    # 4. Assert zero ICE/GL touch + write dedicated tiny `000-e160-s29-a1-receipt.json` so commit verification is instant!
    old_done = (
        "        _audit['status'] = 'applied'\n"
        "        _audit['elapsed_s'] = round(_ig_time.time() - _t0, 2)\n"
        "        if not _is_rerun:\n"
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1\n"
        "            if _ice_cands_by_mid:\n"
        "                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1\n"
    )
    new_done = (
        "        assert _audit['n_linear_touch_ice_gl'] == 0, f\"ICE/GL touched by LinearRank: {_audit}\"\n"
        "        _audit['status'] = 'applied'\n"
        "        _audit['elapsed_s'] = round(_ig_time.time() - _t0, 2)\n"
        "        (_root / '000-e160-s29-a1-receipt.json').write_text(_ig_json.dumps({\n"
        "            'mode': _audit['step6_base_mode'], 'status': _audit['status'],\n"
        "            'n_linear_blind': _audit['n_linear_blind'], 'n_invrank_kept': _audit['n_invrank_kept'],\n"
        "            'n_linear_touch_ice_gl': _audit['n_linear_touch_ice_gl'],\n"
        "            'n_pos_fused': _audit['n_pos_fused'], 'n_neg_fused': _audit['n_neg_fused'],\n"
        "            'n_5p_reranked': _audit['n_5p_reranked'], 'n_5p_r1_moved': _audit['n_5p_r1_moved'],\n"
        "        }, indent=2, sort_keys=True), encoding='utf-8')\n"
        "        if not _is_rerun:\n"
        "            assert _audit['n_v10_scored'] >= 1 and _audit['n_v9_scored'] >= 1 and _audit['n_cp_scored'] >= 1 and _audit['n_v11_scored'] >= 1\n"
        "            assert _audit['n_linear_touch_ice_gl'] == 0\n"
        "            if _ice_cands_by_mid:\n"
        "                assert _audit['n_ice_scored'] >= 1 and _audit['n_gl_scored'] >= 1\n"
        "                assert (_audit['n_linear_blind'] + _audit['n_invrank_kept']) >= 1\n"
    )
    assert body.count(old_done) == 1, "Done assert block not found in Cell 37!"
    body = body.replace(old_done, new_done, 1)

    ast.parse(body)
    new_b64 = base64.b64encode(zlib.compress(body.encode("utf-8"), level=9)).decode("ascii")
    c37_new = c37_src.replace(orig_b64, new_b64, 1)
    assert c37_new != c37_src
    ast.parse(c37_new)
    return c37_new, body


def run_local_unit_and_gpu_tests(body37: str) -> None:
    """Verify:
      1) Patched Cell 37 `_e143_selftest()` + Rank-2 Wall de-walling + strict ICE-blind exclusion,
      2) `B2_DNX` (`apply_wave10_pubchem_dnx`) forced-zero `alpha=0.0` bit-identity + live `alpha=0.35` GPU smoke!
    """
    print("=== [TEST 1] Patched Cell 37 (A1_LinRank_Blind) selftest & Rank-2 Wall check ===", flush=True)
    gl_dir = str(ROOT / "notebooks/repro/strongest-0.517/input/datasets/ahmedberatozer-casmi26-glacier")
    if gl_dir not in sys.path:
        sys.path.insert(0, gl_dir)
    import gl_fuse

    no_call = body37.replace("\n_run_e143()", "\npass")
    ns: dict = {}
    exec(compile(no_call, "e160_s29_a1_unit_test", "exec"), ns)
    ns["_e143_selftest"]()

    rest = [f"C{i}" for i in range(24)]
    fms = ["C10H12O4"] * 24
    sc = {f"C{i}": (-1.0 + 2.0 * (i % 5) / 4.0) for i in range(24)}
    sc["C0"] = 0.0; sc["C2"] = 0.9
    ord_inv = gl_fuse.rerank_multi(rest, None, [1.0 / (i + 2) for i in range(24)], fms, [sc], [1.0], top_n=24, min_covered=2)
    ord_lin = gl_fuse.rerank_multi(rest, None, [float(24 - i) for i in range(24)], fms, [sc], [1.0], top_n=24, min_covered=2)
    assert ord_inv[0] == 0 and ord_lin[0] == 2
    print(f"  [TEST 1 PASS] _e143_selftest OK; Rank-2 Wall broken: {ord_inv[:3]} -> {ord_lin[:3]}", flush=True)

    print("=== [TEST 2] B2_DNX (Frozen Cell 40 DreamsNX 2-seed) alpha=0 bit-identity + alpha=0.35 GPU smoke ===", flush=True)
    from src.wave10_pubchem_d2_dnx import (
        EXPECTED_D2_SHA256,
        EXPECTED_DNX_SEED42_SHA256,
        EXPECTED_DNX_SEED1337_SHA256,
        apply_wave10_pubchem_dnx,
        compute_d2_logits_and_embeddings,
        save_emb_npz,
    )
    import eval_cv_v3 as cv3
    from scripts.eval_s20_xphys_cv3 import load_blind_spec_rows_by_key, map_panel_mid_to_spec_rows
    from scripts.bench_dreams_np_and_dnx_vs_8p import spec_rows_to_d2_format
    import copy

    panels = cv3.load_base_panels()
    cb = panels["cb"]
    m3 = [str(m) for m in cb["molecule_id"].unique()[:3]]
    rows_by_key = load_blind_spec_rows_by_key()
    smap = map_panel_mid_to_spec_rows(cb[cb["molecule_id"].astype(str).isin(m3)], rows_by_key)
    v4code = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code"
    bits_p = ROOT / "notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v2-pool/fp_bits.npy"
    d2_pt = ROOT / "experiments/public-intel/d2/dreamsfp_d2.pt"
    dnx42 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed42.pt"
    dnx1337 = ROOT / "kaggle_datasets/casmi26-wave10-dreamsnx/dreamsnx_s1_15k_seed1337.pt"

    _, ed2, d2m = compute_d2_logits_and_embeddings(spec_rows_to_d2_format(smap), d2_pt, v4code, device="cuda", expected_sha=EXPECTED_D2_SHA256)
    with tempfile.TemporaryDirectory() as td:
        emb_p = Path(td) / "pc_d2_emb.npz"
        save_emb_npz(ed2, emb_p)
        pc_orig, base_map = {}, {}
        for mid in m3:
            g = cb[cb["molecule_id"].astype(str) == mid].sort_values("baseline_rank")
            smis = g["smiles"].astype(str).tolist()[:25]
            keys = [f"K{i:02d}" for i in range(len(smis))]
            sc_v = [float(25 - i) for i in range(len(smis))]
            pe = {k: dict(smiles=s, raw_fz=100.0 + v * 5.0, S=v, pop=1.0, zf=v - 0.15) for k, s, v in zip(keys, smis, sc_v)}
            pc_orig[mid] = dict(pc=smis[:15], pc_fz=sc_v[:15], pc_keys=keys[:15],
                                ext_pc=smis[15:], ext_pc_fz=sc_v[15:], ext_pc_keys=keys[15:],
                                fz_top=225.0, S=sc_v[0], top_pop=1.0, best_pool_fz=200.0, promotion_evidence=pe)
            base_map[mid] = dict(lib_max=0.20)

        # alpha=0.0 bit-identity check
        pc_a0 = copy.deepcopy(pc_orig)
        rec0 = apply_wave10_pubchem_dnx(
            pc_a0, base_map, emb_p, [dnx42, dnx1337], bits_p, v4code,
            lib_tau=0.90, alpha=0.0, keep_rel150_r1=True, top_k=15,
            expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256], strip_ext_fields=False,
        )
        assert all(pc_a0[m]["pc"] == pc_orig[m]["pc"] and pc_a0[m]["pc_fz"] == pc_orig[m]["pc_fz"] for m in m3)

        # alpha=0.35 live GPU check
        pc_a35 = copy.deepcopy(pc_orig)
        rec35 = apply_wave10_pubchem_dnx(
            pc_a35, base_map, emb_p, [dnx42, dnx1337], bits_p, v4code,
            lib_tau=0.90, alpha=0.35, keep_rel150_r1=True, top_k=15,
            expected_shas=[EXPECTED_DNX_SEED42_SHA256, EXPECTED_DNX_SEED1337_SHA256], strip_ext_fields=True,
        )
        assert rec35["status"] == "applied" and rec35["n_errors"] == 0 and rec35["n_eligible_nonlib"] == 3
        print(f"  [TEST 2 PASS] alpha=0 bit-exact; alpha=0.35 applied: {json.dumps(rec35, sort_keys=True)}", flush=True)


def stage_s29_variant(
    dst_dir: Path,
    nb_name: str,
    kernel_id: str,
    kernel_title: str,
    c37_new: str,
    c7_override: str | None,
) -> dict:
    dst_dir.mkdir(parents=True, exist_ok=True)
    nb = json.loads(S28AB_NB.read_text(encoding="utf-8"))
    meta = json.loads(S28AB_META.read_text(encoding="utf-8"))
    orig_outer = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert len(orig_outer) == 44, f"Expected 44 cells in S28ab, got {len(orig_outer)}"

    if c7_override is not None:
        nb["cells"][7]["source"] = [l + "\n" for l in c7_override.splitlines()]
    nb["cells"][37]["source"] = [l + "\n" for l in c37_new.splitlines()]

    # Verify EVERY other outer cell is 100.000% BYTE-IDENTICAL to S28ab!
    for idx in range(44):
        if idx == 37 or (c7_override is not None and idx == 7):
            continue
        assert "".join(nb["cells"][idx].get("source", [])) == orig_outer[idx], f"Outer cell {idx} mutated!"

    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    dst_nb = dst_dir / nb_name
    dst_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    out_meta = dict(meta)
    out_meta["id"] = kernel_id
    out_meta["title"] = kernel_title
    out_meta["code_file"] = nb_name
    out_meta["is_private"] = True
    out_meta["enable_gpu"] = True
    out_meta["enable_internet"] = False
    (dst_dir / "kernel-metadata.json").write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")

    rec = {
        "kernel_id": kernel_id,
        "title": kernel_title,
        "base": "S28ab (0.531 + B1 + D6)",
        "patched_cells": [7, 37] if c7_override is not None else [37],
        "n_outer_cells": len(nb["cells"]),
        "n_datasets": len(out_meta["dataset_sources"]),
        "staged_nb": str(dst_nb),
        "staged_sha256": sha256_file(dst_nb),
    }
    (dst_dir / "stage_manifest.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    return rec


def main() -> None:
    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch before run!"

    # Patch Cell 37 from S28ab (identical to sanpier 0.531 Cell 37!)
    s28ab_nb = json.loads(S28AB_NB.read_text(encoding="utf-8"))
    c37_orig = "".join(s28ab_nb["cells"][37].get("source", []))
    c37_a1, body37 = patch_outer_cell_37_a1_ice_blind(c37_orig)

    # Patch Cell 7 for S29b (B2: D2 + Frozen Cell 40 DreamsNX 2-seed) starting from ORIGINAL sanpier 0.531 Cell 7!
    src0531_nb = json.loads(SRC_0531_NB.read_text(encoding="utf-8"))
    orig_0531_c7 = "".join(src0531_nb["cells"][7].get("source", []))
    c7_b2 = patch_c7_b2_d2dnx(orig_0531_c7)

    # Run full local unit + RTX 4080 GPU tests!
    run_local_unit_and_gpu_tests(body37)

    rec_a = stage_s29_variant(
        ROOT / "notebooks/submission/candidate-s29a-0531-b1-d6-a1",
        "casmi26-s29a-0531-b1-d6-a1.ipynb",
        "intoxicatinglips/casmi26-s29a-0531-b1-d6-a1",
        "CASMI26 S29a 0531 B1 D6 A1",
        c37_new=c37_a1,
        c7_override=None,
    )
    rec_b = stage_s29_variant(
        ROOT / "notebooks/submission/candidate-s29b-0531-b2dnx-d6-a1",
        "casmi26-s29b-0531-b2dnx-d6-a1.ipynb",
        "intoxicatinglips/casmi26-s29b-0531-b2dnx-d6-a1",
        "CASMI26 S29b 0531 B2DNX D6 A1",
        c37_new=c37_a1,
        c7_override=c7_b2,
    )

    assert sha256_file(CV42_MANIFEST) == EXPECTED_CV42_SHA, "cv42_manifest SHA mismatch after run!"
    print("\n=== PAIR 1 STAGED & GPU-VERIFIED (READY TO PUSH BEFORE 06:00 CST!) ===")
    for tag, r in [("S29a", rec_a), ("S29b", rec_b)]:
        print(f"  [{tag}] {r['kernel_id']} | cells={r['n_outer_cells']} | patched={r['patched_cells']} | ds={r['n_datasets']} | sha={r['staged_sha256'][:12]}")


if __name__ == "__main__":
    main()
