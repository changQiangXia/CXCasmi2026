#!/usr/bin/env python3
"""Stage `S16c` (`intoxicatinglips/casmi26-s16c-v9-pc-vt-dual-fiora`):
Exact union `S16a ∪ S16b` (Socket 1 Pre-Merge PubChem Top-100 Dual-FIORA + Socket 2 VT0 Dual-FIORA)
on top of bit-exact `S15c` (`20 datasets`, same GPU/offline settings).

Only to be pushed & submitted AFTER both `S16a` and `S16b` pass their Kaggle receipt audits
and satisfy Codex Round-3's low-overlap / non-regression criteria!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
S16A_DIR = ROOT / "notebooks/submission/candidate-s16a-v9-vt-dual-fiora"
S16B_DIR = ROOT / "notebooks/submission/candidate-s16b-v9-pubchem-dual-fiora"
DST_DIR = ROOT / "notebooks/submission/candidate-s16c-v9-pc-vt-dual-fiora"


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    nb_a = json.loads((S16A_DIR / "casmi26-s16a-v9-vt-dual-fiora.ipynb").read_text(encoding="utf-8"))
    nb_b = json.loads((S16B_DIR / "casmi26-s16b-v9-pubchem-dual-fiora.ipynb").read_text(encoding="utf-8"))
    meta = json.loads((S16A_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))

    # Take S16a (40 cells, includes Socket 2 Cell 36 right after Cell 35 _vt_agree)
    # and splice in S16b's verified Cell 7 (FROZEN_NB with Socket 1 PubChem Top-100 Dual-FIORA)!
    assert len(nb_a["cells"]) == 40
    assert len(nb_b["cells"]) == 39
    assert "wave9_vt_dual_fiora" in "".join(nb_a["cells"][36]["source"])
    assert "".join(nb_a["cells"][38]["source"]) == "".join(nb_b["cells"][37]["source"]), "S15c Wave-8 cells differ!"

    nb_c = json.loads(json.dumps(nb_a))
    nb_c["cells"][7] = nb_b["cells"][7]

    out_nb = DST_DIR / "casmi26-s16c-v9-pc-vt-dual-fiora.ipynb"
    out_nb.write_text(json.dumps(nb_c, indent=1), encoding="utf-8")

    meta["id"] = "intoxicatinglips/casmi26-s16c-v9-pc-vt-dual-fiora"
    meta["title"] = "CASMI26 S16c v9 PC VT Dual FIORA"
    meta["code_file"] = "casmi26-s16c-v9-pc-vt-dual-fiora.ipynb"
    assert len(meta["dataset_sources"]) == 20
    assert meta["enable_gpu"] is True and meta["enable_internet"] is False
    (DST_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(f"STAGED S16c OK: {out_nb} ({out_nb.stat().st_size} bytes, {len(nb_c['cells'])} cells, 20 datasets)")
    print("  Cell 7 (S16b FROZEN_NB) sha256:", hashlib.sha256("".join(nb_c["cells"][7]["source"]).encode()).hexdigest()[:16])
    print("  Cell 36 (S16a VT0 Socket 2) sha256:", hashlib.sha256("".join(nb_c["cells"][36]["source"]).encode()).hexdigest()[:16])
    print("  Cell 38 (S15c Wave-8) sha256:", hashlib.sha256("".join(nb_c["cells"][38]["source"]).encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
