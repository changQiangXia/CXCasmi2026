#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import shutil
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--strip-components", type=int, default=1)
    args = parser.parse_args()

    args.destination.mkdir(parents=True, exist_ok=True)
    root = args.destination.resolve()
    written = 0
    with zipfile.ZipFile(args.archive) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        for index, item in enumerate(files, start=1):
            parts = PurePosixPath(item.filename).parts
            if len(parts) <= args.strip_components:
                continue
            relative = Path(*parts[args.strip_components :])
            target = (args.destination / relative).resolve()
            if root not in target.parents and target != root:
                raise RuntimeError(f"Unsafe archive member: {item.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 << 20)
            written += 1
            if index % 10 == 0 or index == len(files):
                print(f"extracted={written}/{len(files)}", flush=True)
    print(f"destination={args.destination} files={written}")


if __name__ == "__main__":
    main()

