#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    failures = []
    total = 0
    for logical_name, record in manifest["files"].items():
        total += 1
        path = args.root / record["path"]
        if not path.is_file():
            failures.append(f"missing {logical_name}: {path}")
            continue
        size = path.stat().st_size
        if size != int(record["bytes"]):
            failures.append(
                f"size {logical_name}: {size} != {record['bytes']}"
            )
            continue
        actual = sha256(path)
        if actual != record["sha256"]:
            failures.append(
                f"sha256 {logical_name}: {actual} != {record['sha256']}"
            )
    if failures:
        print("\n".join(failures))
        raise SystemExit(1)
    print(f"manifest_ok files={total}")


if __name__ == "__main__":
    main()

