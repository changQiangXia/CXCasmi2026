#!/usr/bin/env python3
"""Create a small private guard dataset through the direct storage uploader."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import upload_s52e_dataset_chunked as uploader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--dataset-ref", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--host", default="storage.googleapis.com")
    args = parser.parse_args()

    folder = (ROOT / args.folder).resolve()
    receipt = (ROOT / args.receipt).resolve()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    if sorted(folder.rglob("__pycache__")):
        raise RuntimeError(f"bytecode cache present under {folder}")

    uploader.UPLOAD_HOST = args.host
    api = uploader.StorageUploadKaggleApi()
    api.authenticate()
    started = datetime.now(timezone.utc).isoformat()
    print(
        f"=== Creating {args.dataset_ref} from {folder} via {args.host} ===",
        flush=True,
    )
    response = api.dataset_create_new(
        str(folder),
        public=False,
        quiet=False,
        dir_mode="zip",
    )
    error = getattr(response, "error", None)
    payload = {
        "dataset": args.dataset_ref,
        "folder": str(folder.relative_to(ROOT)),
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "dir_mode": "zip",
        "upload_host": args.host,
        "response": str(response),
        "error": str(error) if error else None,
        "status": "create_request_failed" if error else "create_request_sent",
        "external_actions": ["dataset_create"],
    }
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
