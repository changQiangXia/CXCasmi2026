#!/usr/bin/env python3
"""Download selected files from one Kaggle dataset without fetching the whole dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--files-from", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    files = [
        line.strip()
        for line in args.files_from.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not files:
        raise SystemExit("No file names found")

    args.destination.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    expected_sizes: dict[str, int] = {}
    token = None
    while True:
        response = api.dataset_list_files(
            args.dataset, page_token=token, page_size=200
        )
        for item in response.files:
            expected_sizes[item.name] = int(item.total_bytes or 0)
        token = getattr(response, "next_page_token", None)
        if not token:
            break

    for file_name in files:
        expected = args.destination / file_name
        expected_size = expected_sizes.get(file_name)
        if expected_size is None:
            raise SystemExit(f"File is not present in dataset listing: {file_name}")
        if expected.exists() and expected.stat().st_size == expected_size and not args.force:
            print(f"skip {file_name}")
            continue
        if expected.exists():
            expected.unlink()
        print(f"download {file_name}", flush=True)
        api.dataset_download_file(
            args.dataset,
            file_name,
            path=str(args.destination),
            force=args.force,
            quiet=True,
        )
        if not expected.exists():
            basename = args.destination / Path(file_name).name
            if basename.exists() and basename != expected:
                expected.parent.mkdir(parents=True, exist_ok=True)
                basename.replace(expected)
        if not expected.exists() or expected.stat().st_size == 0:
            raise SystemExit(f"Downloaded file missing or empty: {expected}")
        if expected.stat().st_size != expected_size:
            raise SystemExit(
                f"Size mismatch for {expected}: {expected.stat().st_size} != {expected_size}"
            )


if __name__ == "__main__":
    main()
