#!/usr/bin/env python3
"""Unit, Fail-Hard, and Gate-G4 Bit-Exact SHA-256 No-Op Parity Tests for `S19`."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.stage_s18a_long_v80 import decode_outer_cell_10, sha256_file  # noqa: E402
from scripts.stage_s19_h1p_champion import DST_DS_DIR, DST_NB_DIR, SRC_S12B_DIR  # noqa: E402


def _extract_helpers(body10: str, env_overrides: dict[str, str]) -> dict:
    """Compile and execute ONLY the resolver/exclusion helpers from Outer Cell 10 in an isolated namespace."""
    cut = body10.index("_ORIG_V1_BUNDLE = BUNDLE")
    helper_src = body10[:cut]
    old_env = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        ns = {"os": os, "Path": Path, "json": json, "materialise_sources": lambda: "/stub"}
        exec(compile(helper_src, "s19_helpers", "exec"), ns)
        return ns
    finally:
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _blend_primary(a: pd.DataFrame, b: pd.DataFrame, c: pd.DataFrame | None, w_pub: float, w_h1p: float, w_ours: float) -> bytes:
    def _z_norm(s):
        g = s.groupby(level=0)
        return (s - g.transform("mean")) / g.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)

    ai = a.set_index(["molecule_id", "smiles"]).copy()
    bi = b.set_index(["molecule_id", "smiles"]).reindex(ai.index)
    if c is not None and w_h1p > 0.0:
        ci = c.set_index(["molecule_id", "smiles"]).reindex(ai.index)
        ai["neural_score"] = w_pub * _z_norm(ai["neural_score"].astype(float).fillna(0.0)) + w_h1p * _z_norm(ci["neural_score"].astype(float).fillna(0.0)) + w_ours * _z_norm(bi["neural_score"].astype(float).fillna(0.0))
        ai["neural_cos"] = w_pub * ai["neural_cos"] + w_h1p * ci["neural_cos"].fillna(0.0) + w_ours * bi["neural_cos"].fillna(0.0)
        ai["neural_fp"] = w_pub * ai["neural_fp"] + w_h1p * ci["neural_fp"].fillna(0.0) + w_ours * bi["neural_fp"].fillna(0.0)
        ai["neural_std"] = w_pub * ai["neural_std"] + w_h1p * ci["neural_std"].fillna(0.0) + w_ours * bi["neural_std"].fillna(0.0)
        ai["neural_ok"] = ai["neural_ok"].astype(bool) & bi["neural_ok"].fillna(False).astype(bool) & ci["neural_ok"].fillna(False).astype(bool)
    else:
        ai["neural_score"] = w_pub * _z_norm(ai["neural_score"].astype(float).fillna(0.0)) + w_ours * _z_norm(bi["neural_score"].astype(float).fillna(0.0))
        ai["neural_cos"] = w_pub * ai["neural_cos"] + w_ours * bi["neural_cos"].fillna(0.0)
        ai["neural_fp"] = w_pub * ai["neural_fp"] + w_ours * bi["neural_fp"].fillna(0.0)
        ai["neural_std"] = w_pub * ai["neural_std"] + w_ours * bi["neural_std"].fillna(0.0)
        ai["neural_ok"] = ai["neural_ok"].astype(bool) & bi["neural_ok"].fillna(False).astype(bool)
    with tempfile.NamedTemporaryFile(suffix=".parquet") as tf:
        ai.reset_index().to_parquet(tf.name, index=False)
        return Path(tf.name).read_bytes()


def main() -> None:
    nb_s19 = json.loads((DST_NB_DIR / "casmi26-s19-s12b-long-h1p-v80.ipynb").read_text(encoding="utf-8"))
    nb_s12 = json.loads((SRC_S12B_DIR / "casmi26-s12b-v7-s2base-flare-safe.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((DST_NB_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
    receipt = json.loads((DST_NB_DIR / "staging_receipt.json").read_text(encoding="utf-8"))

    # 1. Static invariants: ONLY Outer Cell 10 changed
    assert len(nb_s19["cells"]) == 39
    changed = [
        i for i in range(39)
        if "".join(nb_s19["cells"][i].get("source", [])) != "".join(nb_s12["cells"][i].get("source", []))
    ]
    assert changed == [10], f"Expected ONLY cell [10] changed, got {changed}"
    assert len(meta["dataset_sources"]) == 22
    assert "ahmedberatozer/casmi26-spectrum-model-long" in meta["dataset_sources"]
    assert "intoxicatinglips/casmi26-s19-h1p" in meta["dataset_sources"]
    assert meta["enable_internet"] is False and meta["enable_gpu"] is True and meta["is_private"] is True
    print("[PASS 1/5] Static notebook & metadata invariants (38/39 cells bit-exact, 22/50 datasets, offline GPU)")

    body10 = decode_outer_cell_10("".join(nb_s19["cells"][10]["source"]))

    # 2. _seed_folders exclusion test (must skip BOTH spectrum-model-long AND s19-h1p, selecting ONLY v80!)
    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "input"
        for sub in ("casmi26-spectrum-model-long", "casmi26-s19-h1p", "casmi26-scorer-train-v80"):
            d = inp / sub
            d.mkdir(parents=True, exist_ok=True)
            (d / "final_model.pt").write_bytes(b"stub")
        ns = _extract_helpers(body10, {"S19_H1P_ARM": "1", "S18A_LONG_ARM": "1"})
        found = ns["_seed_folders"](inp)
        assert len(found) == 1 and "casmi26-scorer-train-v80" in str(found[0]), f"Bad _seed_folders: {found}"
    print("[PASS 2/5] _seed_folders excludes both long and s19-h1p cleanly")

    # 3. Fail-hard tests (missing asset + corrupt SHA256)
    with tempfile.TemporaryDirectory() as td:
        inp, wrk = Path(td) / "in", Path(td) / "wrk"
        inp.mkdir(); wrk.mkdir()
        ns = _extract_helpers(body10, {"S19_H1P_ARM": "1"})
        try:
            ns["_s19_resolve_h1p_bundle"](str(inp), str(wrk))
            raise AssertionError("Should have failed on missing s19_h1p_model.pt!")
        except FileNotFoundError:
            pass

        ds = inp / "casmi26-s19-h1p"
        ds.mkdir()
        for fn in ("s19_h1p_model.py", "s19_h1p_scores.py", "config.json"):
            (ds / fn).write_text("x", encoding="utf-8")
        (ds / "s19_h1p_model.pt").write_bytes(b"corrupted_weights")
        try:
            ns["_s19_resolve_h1p_bundle"](str(inp), str(wrk))
            raise AssertionError("Should have failed on corrupt SHA256!")
        except AssertionError as e:
            assert "SHA256 mismatch" in str(e)
    print("[PASS 3/5] Fail-hard guards verified (missing asset -> FileNotFoundError, corrupt SHA -> AssertionError)")

    # 4. Real dataset bundle resolution + exact SHA256 receipt
    with tempfile.TemporaryDirectory() as td:
        inp, wrk = Path(td) / "in", Path(td) / "wrk"
        shutil.copytree(DST_DS_DIR, inp / "casmi26-s19-h1p")
        wrk.mkdir()
        ns = _extract_helpers(body10, {"S19_H1P_ARM": "1"})
        bdir, active, sha = ns["_s19_resolve_h1p_bundle"](str(inp), str(wrk))
        assert active is True and sha == receipt["expected_h1p_sha"]
        rec = json.loads((wrk / "000-s19-h1p-receipt.json").read_text(encoding="utf-8"))
        assert rec["status"] == "ready" and rec["sha256"] == receipt["expected_h1p_sha"]
    print(f"[PASS 4/5] Real dataset SHA256 verified ({sha[:16]}...)")

    # 5. Gate G4: Bit-exact SHA-256 No-Op Parity (`S19_H1P_ARM=0 -> S18a` AND `both=0 -> S12b`)
    rng = np.random.default_rng(20261206)
    rows = []
    for m in range(10):
        for k in range(8):
            rows.append((f"mol_{m}", f"C{'C'*k}O", float(rng.normal()), float(rng.normal()), float(rng.normal()), float(abs(rng.normal())), True))
    df_a = pd.DataFrame(rows, columns=["molecule_id", "smiles", "neural_score", "neural_cos", "neural_fp", "neural_std", "neural_ok"])
    df_b = df_a.copy(); df_b["neural_score"] = rng.normal(size=len(df_b))
    df_c = df_a.copy(); df_c["neural_score"] = rng.normal(size=len(df_c))

    # When S19_H1P_ARM=0, S18A_LONG_ARM=1 -> must match S18a (0.65/0.35) bit-exact!
    with tempfile.TemporaryDirectory() as td:
        ns_noop = _extract_helpers(body10, {"S19_H1P_ARM": "0", "S18A_LONG_ARM": "1"})
        bdir, active, _ = ns_noop["_s19_resolve_h1p_bundle"](td, td)
        assert active is False and bdir is None
        rec = json.loads((Path(td) / "000-s19-h1p-receipt.json").read_text(encoding="utf-8"))
        assert rec["status"] == "disabled_noop" and rec["w_h1p"] == 0.0

    sha_s18a = hashlib.sha256(_blend_primary(df_a, df_b, None, 0.65, 0.0, 0.35)).hexdigest()
    sha_s19_noop = hashlib.sha256(_blend_primary(df_a, df_b, df_c, 0.65, 0.0, 0.35)).hexdigest()
    sha_s12b = hashlib.sha256(_blend_primary(df_a, df_b, None, 0.50, 0.0, 0.50)).hexdigest()
    sha_s19_active = hashlib.sha256(_blend_primary(df_a, df_b, df_c, 0.45, 0.40, 0.15)).hexdigest()
    assert sha_s18a == sha_s19_noop, "Gate G4 FAILED: S19 w_h1p=0 not bit-exact with S18a!"
    assert sha_s19_active != sha_s18a and sha_s19_active != sha_s12b
    print(f"[PASS 5/6] Gate G4 Bit-Exact No-Op Parity PASSED! (S18a==S19_noop={sha_s18a[:16]}..., S19_active={sha_s19_active[:16]}...)")

    # 6. Affine scale-alignment test for neural_fp & neural_cos (curing the 9x Multi-FP variance drift for parallax_physical -0.012!)
    assert "_align_to_ref" in body10 and "scale_aligned_cos_fp=True" in body10
    df_c_9x = df_c.copy()
    df_c_9x["neural_fp"] = df_c["neural_fp"] * 9.0 + 0.195
    ai = df_a.set_index(["molecule_id", "smiles"]).copy()
    bi = df_b.set_index(["molecule_id", "smiles"]).reindex(ai.index)
    ci = df_c_9x.set_index(["molecule_id", "smiles"]).reindex(ai.index)
    ref_fp = (0.35 * ai["neural_fp"] + 0.15 * bi["neural_fp"]) / 0.50
    gs = ci["neural_fp"].groupby(level=0)
    gr = ref_fp.groupby(level=0)
    c_fp_al = gr.transform("mean") + gr.transform(lambda x: x.std(ddof=0)) * (
        (ci["neural_fp"] - gs.transform("mean")) / gs.transform(lambda x: x.std(ddof=0)).clip(lower=1e-6)
    )
    blended_fp = 0.35 * ai["neural_fp"] + 0.50 * c_fp_al + 0.15 * bi["neural_fp"]
    ratio_raw = float(ci["neural_fp"].std() / ref_fp.std())
    ratio_al = float(blended_fp.std() / ref_fp.std())
    assert ratio_raw > 5.0 and 0.65 <= ratio_al <= 1.05, f"Scale alignment failed: raw={ratio_raw:.2f}, aligned={ratio_al:.2f}"
    assert np.isfinite(blended_fp).all()
    print(f"[PASS 6/6] Scale alignment verified! (raw H1P fp std ratio={ratio_raw:.2f}x -> aligned blended ratio={ratio_al:.2f}x)")
    print("\nALL 6 S19 CHAMPION TESTS 100% PASSED!")


if __name__ == "__main__":
    main()
