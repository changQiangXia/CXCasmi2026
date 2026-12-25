#!/usr/bin/env python3
"""Upload/update private `intoxicatinglips/casmi26-s55s56-breakthrough-bundle` via storage.googleapis.com."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["KAGGLE_API_TOKEN"] = Path("/root/.kaggle/access_token").read_text(encoding="utf-8").strip()

from scripts.upload_s39_dataset_chunked import CHUNK_SIZE, StorageChunkedKaggleApi

FOLDER = ROOT / "datasets/casmi26-s55s56-breakthrough-bundle"
DATASET_REF = "intoxicatinglips/casmi26-s55s56-breakthrough-bundle"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version-notes", default="", help="If non-empty, upload as new version instead of create_new")
    args = ap.parse_args()

    for pc in list(FOLDER.rglob("__pycache__")):
        shutil.rmtree(pc, ignore_errors=True)

    api = StorageChunkedKaggleApi()
    api.authenticate()
    started = datetime.now(timezone.utc).isoformat()
    if args.version_notes:
        print(f"=== Versioning {DATASET_REF} ({args.version_notes}) via storage.googleapis.com ===", flush=True)
        resp = api.dataset_create_version(str(FOLDER), version_notes=args.version_notes, quiet=False, dir_mode="zip")
    else:
        print(f"=== Creating private dataset {DATASET_REF} via storage.googleapis.com ===", flush=True)
        resp = api.dataset_create_new(str(FOLDER), public=False, quiet=False, dir_mode="zip")
    err = getattr(resp, "error", None)
    print(f"=== RESULT === {resp}", flush=True)
    receipt_p = ROOT / "experiments/s56_v2/upload_receipt.json"
    receipt_p.parent.mkdir(parents=True, exist_ok=True)
    receipt_p.write_text(json.dumps({
        "dataset": DATASET_REF, "started": started, "finished": datetime.now(timezone.utc).isoformat(),
        "chunk_bytes": CHUNK_SIZE, "response": str(resp), "error": str(err) if err else None,
    }, indent=2))
    if err:
        sys.exit(1)


if __name__ == "__main__":
    main()
