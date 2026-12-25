#!/usr/bin/env python3
"""Create the private S52e guard dataset through the working storage host."""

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
FOLDER = ROOT / "datasets/casmi26-s52e-fold-ensemble-guard"
DATASET_REF = "intoxicatinglips/casmi26-s52e-fold-ensemble-guard"
RECEIPT = ROOT / "experiments/s53_candidates/upload/s52e_guard_upload_receipt.json"
UPLOAD_HOST = "storage.googleapis.com"
CHUNK_SIZE = 8 * 1024 * 1024


def storage_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.hostname in {
        "www.googleapis.com",
        "storage.googleapis.com",
        "storage-upload.googleapis.com",
    }:
        netloc = UPLOAD_HOST
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit(
            (parts.scheme, netloc, parts.path, parts.query, parts.fragment)
        )
    return url


class StorageUploadKaggleApi(KaggleApi):
    def upload_complete(self, path, url, quiet, resume=False):
        url = storage_url(url)
        file_size = os.path.getsize(path)
        started = time.time()
        offset = 0

        if file_size <= CHUNK_SIZE:
            for attempt in range(1, 7):
                result = subprocess.run(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "-sS",
                        "--connect-timeout",
                        "10",
                        "--max-time",
                        "120",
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
                code = (
                    int(result.stdout.strip().splitlines()[-1])
                    if result.stdout.strip()
                    else 0
                )
                if result.returncode == 0 and code in (200, 201):
                    print(
                        f"[STORAGE OK] {Path(path).name} ({file_size} B) "
                        f"in {time.time() - started:.1f}s HTTP={code}",
                        flush=True,
                    )
                    return ResumableUploadResult.COMPLETE
                print(
                    f"[STORAGE RETRY {attempt}/6] rc={result.returncode} "
                    f"HTTP={code} err={result.stderr.strip()[:180]}",
                    flush=True,
                )
                time.sleep(2 * attempt)
            return ResumableUploadResult.FAILED

        with tempfile.TemporaryDirectory(
            prefix="s52e_storage_chunk_"
        ) as td, Path(path).open("rb") as handle:
            temp = Path(td)
            chunk_file = temp / "chunk.bin"
            headers = temp / "headers.txt"
            while offset < file_size:
                end = min(offset + CHUNK_SIZE, file_size) - 1
                chunk_size = end - offset + 1
                handle.seek(offset)
                chunk_file.write_bytes(handle.read(chunk_size))
                advanced = False
                for attempt in range(1, 8):
                    headers.unlink(missing_ok=True)
                    result = subprocess.run(
                        [
                            "curl",
                            "--noproxy",
                            "*",
                            "-sS",
                            "--connect-timeout",
                            "10",
                            "--max-time",
                            "150",
                            "-D",
                            str(headers),
                            "-o",
                            "/dev/null",
                            "-w",
                            "%{http_code} %{speed_upload}",
                            "-X",
                            "PUT",
                            "-H",
                            f"Content-Length: {chunk_size}",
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
                    code = (
                        int(fields[0])
                        if fields and fields[0].isdigit()
                        else 0
                    )
                    speed = (
                        float(fields[1]) / (1024 * 1024)
                        if len(fields) > 1
                        else 0.0
                    )
                    if result.returncode == 0 and code in (200, 201):
                        print(
                            f"[STORAGE DONE] {Path(path).name}: "
                            f"{file_size / (1024 * 1024):.2f} MiB in "
                            f"{time.time() - started:.1f}s HTTP={code}",
                            flush=True,
                        )
                        return ResumableUploadResult.COMPLETE
                    if result.returncode == 0 and code == 308:
                        next_offset = end + 1
                        if headers.is_file():
                            for line in headers.read_text(
                                encoding="utf-8",
                                errors="ignore",
                            ).splitlines():
                                if (
                                    line.lower().startswith("range:")
                                    and "-" in line
                                ):
                                    next_offset = (
                                        int(line.split("-")[-1].strip()) + 1
                                    )
                        offset = next_offset
                        advanced = True
                        print(
                            f"[STORAGE CHUNK] {offset / (1024 * 1024):.2f}/"
                            f"{file_size / (1024 * 1024):.2f} MiB "
                            f"speed={speed:.2f} MiB/s",
                            flush=True,
                        )
                        break
                    if code == 404:
                        return ResumableUploadResult.EXPIRED
                    print(
                        f"[STORAGE RETRY {attempt}/7] @{offset}: "
                        f"rc={result.returncode} HTTP={code} "
                        f"err={result.stderr.strip()[:180]}",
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
        raise RuntimeError(f"Refusing upload with bytecode cache: {pycache}")

    started = datetime.now(timezone.utc).isoformat()
    api = StorageUploadKaggleApi()
    api.authenticate()
    print(
        f"=== Creating {DATASET_REF} from {FOLDER} via {UPLOAD_HOST} ===",
        flush=True,
    )
    response = api.dataset_create_new(
        str(FOLDER),
        public=False,
        quiet=False,
        dir_mode="zip",
    )
    error = getattr(response, "error", None)
    receipt = {
        "dataset": DATASET_REF,
        "folder": str(FOLDER.relative_to(ROOT)),
        "started_at_utc": started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "dir_mode": "zip",
        "upload_host": UPLOAD_HOST,
        "response": str(response),
        "error": str(error) if error else None,
        "status": "create_request_failed" if error else "create_request_sent",
        "external_actions": ["dataset_create"],
    }
    RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"=== RESULT === {response}", flush=True)
    print(f"=== RECEIPT === {RECEIPT}", flush=True)
    if error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
