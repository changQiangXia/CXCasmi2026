#!/usr/bin/env python3
"""Stage compact, zero-collision Kaggle dataset `intoxicatinglips/casmi26-s55s56-breakthrough-bundle`
containing standalone `s55s56_pkg` runtime + SHA-256 pinned S55-DreaMS-FT & S56-v2 checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
BUNDLE_DIR = ROOT / "datasets/casmi26-s55s56-breakthrough-bundle"
PKG_DIR = BUNDLE_DIR / "s55s56_pkg"

MODULES_FROM_SRC = [
    "s19_h1p_model.py",
    "s20_xphys_model.py",
    "s20_xphys_physics.py",
    "s34_mol_descriptors.py",
    "s36_v14_physics.py",
    "s39_dreams_backbone.py",
    "s55_dreams_ft_model.py",
    "s56_dreams_fragcross_model.py",
    "s56_v2_model.py",
]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(8 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s55-ckpts", nargs="+", required=True, help="Pairs of dst_name=src_path")
    ap.add_argument("--s56-ckpts", nargs="+", required=True, help="Pairs of dst_name=src_path")
    args = ap.parse_args()

    PKG_DIR.mkdir(parents=True, exist_ok=True)
    (PKG_DIR / "__init__.py").write_text("# Standalone S55-DreaMS-FT + S56-v2 Kaggle runtime\n", encoding="utf-8")

    # Copy ref_dreams_backbone_mit.py from s39 bundle
    ref_bb = ROOT / "datasets/casmi26-s39-dual-whole-db-bundle/src/ref_dreams_backbone_mit.py"
    assert ref_bb.is_file(), f"Missing {ref_bb}"
    shutil.copyfile(ref_bb, PKG_DIR / "ref_dreams_backbone_mit.py")

    for fn in MODULES_FROM_SRC:
        src_p = ROOT / "src" / fn
        assert src_p.is_file(), f"Missing {src_p}"
        txt = src_p.read_text(encoding="utf-8")
        # Rewrite `from src.` -> `from s55s56_pkg.` and `from ref_dreams_backbone_mit` -> `from s55s56_pkg.ref_dreams_backbone_mit`
        txt = txt.replace("from src.", "from s55s56_pkg.")
        txt = txt.replace("import src.", "import s55s56_pkg.")
        txt = txt.replace("from ref_dreams_backbone_mit import", "from s55s56_pkg.ref_dreams_backbone_mit import")
        (PKG_DIR / fn).write_text(txt, encoding="utf-8")

    # Copy model checkpoints
    models_dir = BUNDLE_DIR / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    # Remove any old stale .pt files
    for old in models_dir.glob("*.pt"):
        old.unlink()

    manifest: dict = {"dataset_slug": "intoxicatinglips/casmi26-s55s56-breakthrough-bundle", "s55": [], "s56": [], "files": {}}
    for group_key, pairs in [("s55", args.s55_ckpts), ("s56", args.s56_ckpts)]:
        for item in pairs:
            dst_name, src_str = item.split("=", 1)
            src_p = Path(src_str)
            assert src_p.is_file(), f"Missing checkpoint {src_p}"
            dst_p = models_dir / dst_name
            shutil.copyfile(src_p, dst_p)
            rec = {"file": f"models/{dst_name}", "name": dst_name, "sha256": sha256_file(dst_p), "bytes": dst_p.stat().st_size, "source": str(src_p)}
            manifest[group_key].append(rec)
            manifest["files"][rec["file"]] = {"sha256": rec["sha256"], "bytes": rec["bytes"]}

    for f in sorted(PKG_DIR.glob("*.py")):
        rel = f"s55s56_pkg/{f.name}"
        manifest["files"][rel] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}

    (BUNDLE_DIR / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    meta = {
        "title": "CASMI26 S55 S56v2 Breakthrough Bundle",
        "id": "intoxicatinglips/casmi26-s55s56-breakthrough-bundle",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    tot_mb = sum(p.stat().st_size for p in BUNDLE_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    print(f"[STAGE] Staged {BUNDLE_DIR} ({tot_mb:.1f} MB total)")
    print(json.dumps({"s55": manifest["s55"], "s56": manifest["s56"]}, indent=2))


if __name__ == "__main__":
    main()
