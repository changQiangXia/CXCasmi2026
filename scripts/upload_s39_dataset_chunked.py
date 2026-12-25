#!/usr/bin/env python3
"""Create the private S39 whole-database bundle through storage.googleapis.com.

Uses Kaggle's official `dataset_create_new(..., dir_mode="zip")` path and
overrides only the final object PUT.  Resumable 8 MiB chunks avoid the large
single-request failures seen with the default uploader.  All Kaggle-signed
uploads are normalized to the `storage.googleapis.com` object-store host.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from kaggle.api.kaggle_api_extended import KaggleApi, ResumableUploadResult


ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "datasets/casmi26-s39-dual-whole-db-bundle"
DATASET_REF = "intoxicatinglips/casmi26-s39-dual-whole-db-bundle"
RECEIPT = ROOT / "experiments/s39_dreams/upload_receipt.json"
CHUNK_SIZE = 8 * 1024 * 1024


def storage_url(url: str) -> str:
    """Normalize Google API upload URLs to the working storage host."""
    parts = urlsplit(url)
    if parts.hostname in {"www.googleapis.com", "storage.googleapis.com"}:
        netloc = "storage.googleapis.com"
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    return url


class StorageChunkedKaggleApi(KaggleApi):
    def upload_complete(self, path, url, quiet, resume=False):
        url = storage_url(url)
        path_obj = Path(path)
        file_size = os.path.getsize(path)
        t0 = time.time()
        offset = 0

        if file_size <= CHUNK_SIZE:
            for attempt in range(1, 6):
                result = subprocess.run(
                    [
                        "curl",
                        "-sS",
                        "--max-time",
                        "90",
                        "-w",
                        "\n%{http_code}",
                        "-X",
                        "PUT",
                        "-H",
                        f"Content-Length: {file_size}",
                        "--data-binary",
                        f"@{path}",
                        url,
                    ],
                    capture_output=True,
                    text=True,
                )
                code = int(result.stdout.strip().splitlines()[-1]) if result.stdout.strip() else 0
                if result.returncode == 0 and code in (200, 201):
                    print(
                        f"  [STORAGE OK] {Path(path).name} ({file_size} B) "
                        f"in {time.time() - t0:.1f}s (HTTP {code})",
                        flush=True,
                    )
                    return ResumableUploadResult.COMPLETE
                print(
                    f"  [STORAGE RETRY {attempt}/5] {Path(path).name}: "
                    f"rc={result.returncode} HTTP={code} err={result.stderr.strip()[:120]}",
                    flush=True,
                )
                time.sleep(2 * attempt)
            return ResumableUploadResult.FAILED

        with tempfile.TemporaryDirectory(prefix="s39_storage_chunk_") as td, path_obj.open("rb") as handle:
            tmp = Path(td)
            chunk_file = tmp / "chunk.bin"
            header_file = tmp / "headers.txt"
            while offset < file_size:
                end = min(offset + CHUNK_SIZE, file_size) - 1
                chunk_len = end - offset + 1
                handle.seek(offset)
                chunk_file.write_bytes(handle.read(chunk_len))
                advanced = False
                for attempt in range(1, 8):
                    header_file.unlink(missing_ok=True)
                    result = subprocess.run(
                        [
                            "curl",
                            "-sS",
                            "--max-time",
                            "120",
                            "-D",
                            str(header_file),
                            "-o",
                            "/dev/null",
                            "-w",
                            "%{http_code} %{speed_upload}",
                            "-X",
                            "PUT",
                            "-H",
                            f"Content-Length: {chunk_len}",
                            "-H",
                            f"Content-Range: bytes {offset}-{end}/{file_size}",
                            "--data-binary",
                            f"@{chunk_file}",
                            url,
                        ],
                        capture_output=True,
                        text=True,
                    )
                    fields = result.stdout.strip().split()
                    code = int(fields[0]) if fields and fields[0].isdigit() else 0
                    speed_mib = float(fields[1]) / (1024 * 1024) if len(fields) > 1 else 0.0
                    if result.returncode == 0 and code in (200, 201):
                        print(
                            f"  [STORAGE DONE] {Path(path).name}: "
                            f"{file_size / (1024 * 1024):.1f} MiB in {time.time() - t0:.1f}s "
                            f"(HTTP {code}, last={speed_mib:.2f} MiB/s)",
                            flush=True,
                        )
                        return ResumableUploadResult.COMPLETE
                    if result.returncode == 0 and code == 308:
                        next_offset = end + 1
                        if header_file.is_file():
                            for line in header_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                                if line.lower().startswith("range:") and "-" in line:
                                    next_offset = int(line.split("-")[-1].strip()) + 1
                        offset = next_offset
                        print(
                            f"  [STORAGE CHUNK] {Path(path).name}: "
                            f"{offset / (1024 * 1024):.1f}/{file_size / (1024 * 1024):.1f} MiB "
                            f"({100.0 * offset / file_size:.1f}%) "
                            f"speed={speed_mib:.2f} MiB/s [{time.time() - t0:.1f}s]",
                            flush=True,
                        )
                        advanced = True
                        break
                    if code == 404:
                        return ResumableUploadResult.EXPIRED
                    print(
                        f"  [STORAGE RETRY {attempt}/7] {Path(path).name} @{offset}: "
                        f"rc={result.returncode} HTTP={code} err={result.stderr.strip()[:120]}",
                        flush=True,
                    )
                    time.sleep(min(2 * attempt, 10))
                if not advanced:
                    return ResumableUploadResult.INCOMPLETE
        return ResumableUploadResult.COMPLETE


def main() -> None:
    if not FOLDER.is_dir():
        raise FileNotFoundError(FOLDER)
    pycache = sorted(FOLDER.rglob("__pycache__"))
    if pycache:
        raise RuntimeError(f"Refusing upload with bytecode cache directories: {pycache}")

    started = datetime.now(timezone.utc).isoformat()
    api = StorageChunkedKaggleApi()
    api.authenticate()
    print(
        f"=== Creating private dataset {DATASET_REF} from {FOLDER} "
        f"(dir_mode=zip, storage.googleapis.com, {CHUNK_SIZE // (1024 * 1024)} MiB chunks) ===",
        flush=True,
    )
    response = api.dataset_create_new(str(FOLDER), public=False, quiet=False, dir_mode="zip")
    error = getattr(response, "error", None)
    receipt = {
        "dataset": DATASET_REF,
        "folder": str(FOLDER.relative_to(ROOT)),
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "dir_mode": "zip",
        "upload_host": "storage.googleapis.com",
        "chunk_size_bytes": CHUNK_SIZE,
        "response": str(response),
        "error": str(error) if error else None,
        "status": "create_request_failed" if error else "create_request_sent",
    }
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"=== RESULT === {response}", flush=True)
    print(f"=== RECEIPT === {RECEIPT}", flush=True)
    if error:
        sys.exit(1)


if __name__ == "__main__":
    main()
