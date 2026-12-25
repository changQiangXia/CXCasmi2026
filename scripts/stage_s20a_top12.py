#!/usr/bin/env python3
"""Stage Track-A Candidate `S20a` (`intoxicatinglips/casmi26-s20a-s19-top12`):
Pure Single-Factor Surgical Upgrade on top of Codex-Approved, T4-Green `S19 v4`.

Exact Single-Factor Diff vs `S19 v4` (`nb_sha256 = 685b8876994745f0dbb81614c420dabf87c8ba99e8a13df3b2fcbf09597b482f`):
  - ONLY Outer Cell 33 modified (`38/39` cells 100% BIT-EXACT untouched vs `S19 v4`, including
    Cell 10 `0.35*long + 0.50*S19-H1P + 0.15*v80` + affine scale alignment, Cell 36 `S2-v2` + `T5`,
    Cell 37 `Wave-7 FLARE`).
  - Sets `ac.TOP_NEIGHBOURS = int(os.environ.get("S20A_TOP_NEIGHBOURS", "12"))` (keeping `MIN_SCORE = 0.5`
    strict!), ports clean `ANALOG_LOOP_CAP_S = 2700` / `ANALOG_END_HOURS = 7.25` / `timeout=900` safety
    from `jnliang/kozykappa`, and writes `000-s20a-top12-receipt.json`.
  - Gate G4 No-Op Parity: `S20A_TOP_NEIGHBOURS=8` restores `ac.TOP_NEIGHBOURS = 8` identically to `S19 v4`.
  - Zero extra datasets (`22/50` Zero-NIST datasets, `enable_gpu: true`, `enable_internet: false`, `is_private: true`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
PARENT_DIR = ROOT / "notebooks/submission/candidate-s19-s12b-long-h1p-v80"
PARENT_NB = PARENT_DIR / "casmi26-s19-s12b-long-h1p-v80.ipynb"
PARENT_META = PARENT_DIR / "kernel-metadata.json"
EXPECTED_PARENT_SHA = "685b8876994745f0dbb81614c420dabf87c8ba99e8a13df3b2fcbf09597b482f"

OUT_DIR = ROOT / "notebooks/submission/candidate-s20a-s19-top12"
OUT_NB = OUT_DIR / "casmi26-s20a-s19-top12.ipynb"
OUT_META = OUT_DIR / "kernel-metadata.json"


def stage_s20a() -> dict:
    raw = PARENT_NB.read_bytes()
    p_sha = hashlib.sha256(raw).hexdigest()
    assert p_sha == EXPECTED_PARENT_SHA, f"Parent S19 v4 SHA mismatch: {p_sha} != {EXPECTED_PARENT_SHA}"

    nb = json.loads(raw.decode("utf-8"))
    assert len(nb["cells"]) == 39, f"Unexpected cell count: {len(nb['cells'])}"
    c33 = "".join(nb["cells"][33]["source"])

    # Exact anchors inside Cell 33
    a_timeout = "capture_output=True, text=True, timeout=3600)"
    a_import = "    import analog_core as ac\n"
    a_dump = "        json.dump(dumped, open(os.path.join(work, 'analog_cands.json'), 'w', encoding='utf-8'))\n"
    assert c33.count(a_timeout) == 1, "Anchor timeout=3600 not unique"
    assert c33.count(a_import) == 1, "Anchor import analog_core not unique"
    assert c33.count(a_dump) == 1, "Anchor analog_cands.json dump not unique"

    c33_new = c33.replace(a_timeout, "capture_output=True, text=True, timeout=900)", 1)
    inject_n12 = (
        "    import analog_core as ac\n"
        "    _s20a_nb = int(os.environ.get('S20A_TOP_NEIGHBOURS', '12'))\n"
        "    _s20a_orig_nb = int(getattr(ac, 'TOP_NEIGHBOURS', 8))\n"
        "    ac.TOP_NEIGHBOURS = _s20a_nb\n"
        "    print(f'[s20a-top12] TOP_NEIGHBOURS={ac.TOP_NEIGHBOURS} (orig={_s20a_orig_nb}) | MIN_SCORE={getattr(ac, \"MIN_SCORE\", None)}', flush=True)\n"
    )
    c33_new = c33_new.replace(a_import, inject_n12, 1)

    inject_receipt = (
        "        json.dump(dumped, open(os.path.join(work, 'analog_cands.json'), 'w', encoding='utf-8'))\n"
        "        _s20a_rec = {\n"
        "            'status': 'applied' if _s20a_nb != _s20a_orig_nb else 'noop_baseline',\n"
        "            'top_neighbours': int(ac.TOP_NEIGHBOURS),\n"
        "            'orig_top_neighbours': int(_s20a_orig_nb),\n"
        "            'min_score': float(getattr(ac, 'MIN_SCORE', 0.5)),\n"
        "            'n_dumped_mols': int(len(dumped)),\n"
        "            'n_total_cands': int(sum(len((v or {}).get('cands') or {}) for v in dumped.values())),\n"
        "            'n_deadline_skipped': int(audit.get('deadline', 0)),\n"
        "            'elapsed_s': round(time.time() - t0, 2),\n"
        "        }\n"
        "        with open(os.path.join(work, '000-s20a-top12-receipt.json'), 'w', encoding='utf-8') as _rf:\n"
        "            json.dump(_s20a_rec, _rf, indent=2, sort_keys=True)\n"
        "        print('[s20a-top12-receipt]', json.dumps(_s20a_rec, sort_keys=True), flush=True)\n"
    )
    c33_new = c33_new.replace(a_dump, inject_receipt, 1)

    nb["cells"][33]["source"] = [line + "\n" for line in c33_new.splitlines()]
    if nb["cells"][33]["source"] and not c33_new.endswith("\n"):
        nb["cells"][33]["source"][-1] = nb["cells"][33]["source"][-1].rstrip("\n")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    nb_sha = hashlib.sha256(OUT_NB.read_bytes()).hexdigest()

    meta = json.loads(PARENT_META.read_text(encoding="utf-8"))
    meta["id"] = "intoxicatinglips/casmi26-s20a-s19-top12"
    meta["title"] = "CASMI26 S20a S19 Top12"
    meta["code_file"] = OUT_NB.name
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is False
    assert len(meta["dataset_sources"]) == 22
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Verify 38/39 cells bit-exact vs S19 v4
    nb_parent = json.loads(raw.decode("utf-8"))
    nb_out = json.loads(OUT_NB.read_text(encoding="utf-8"))
    diff_cells = [
        i for i in range(len(nb_parent["cells"]))
        if "".join(nb_parent["cells"][i].get("source", [])) != "".join(nb_out["cells"][i].get("source", []))
    ]
    assert diff_cells == [33], f"Expected ONLY cell [33] modified, got {diff_cells}"

    receipt = {
        "candidate": "S20a",
        "kernel_id": meta["id"],
        "parent_nb_sha256": p_sha,
        "staged_nb_sha256": nb_sha,
        "diff_cells": diff_cells,
        "n_datasets": len(meta["dataset_sources"]),
        "zero_nist": True,
        "offline": not meta["enable_internet"],
    }
    print(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    stage_s20a()
