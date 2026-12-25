#!/usr/bin/env python3
"""Upload private dataset `intoxicatinglips/casmi26-s22-xphys-np` using official `KaggleApi.dataset_create_new`
with `curl` (HTTP/2 over standard proxy env) + official GCS Resumable Upload 8 MiB chunks & retry.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi, ResumableUploadResult

FOLDER = "/root/autodl-tmp/enveda-casmi-2026/kaggle_datasets/casmi26-s22-xphys-np"
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB (exact multiple of 256 KiB per GCS Resumable Upload API)


class CurlChunkedKaggleApi(KaggleApi):
    def upload_complete(self, path, url, quiet, resume=False):
        file_size = os.path.getsize(path)
        t0 = time.time()
        offset = 0

        # Small files (<= CHUNK_SIZE): single curl PUT
        if file_size <= CHUNK_SIZE:
            for attempt in range(1, 6):
                r = subprocess.run(
                    [
                        "curl", "-sS", "--max-time", "90",
                        "-w", "\n%{http_code}",
                        "-X", "PUT",
                        "-H", f"Content-Length: {file_size}",
                        "--data-binary", f"@{path}",
                        url,
                    ],
                    capture_output=True, text=True,
                )
                code = int(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else 0
                if r.returncode == 0 and code in (200, 201):
                    print(f"  [CURL OK] {Path(path).name} ({file_size} B) in {time.time()-t0:.1f}s (HTTP {code})", flush=True)
                    return ResumableUploadResult.COMPLETE
                print(f"  [CURL RETRY {attempt}/5] {Path(path).name}: rc={r.returncode} HTTP={code} err={r.stderr.strip()[:120]}", flush=True)
                time.sleep(2 * attempt)
            return ResumableUploadResult.FAILED

        # Large files: 8 MiB GCS resumable chunks via curl HTTP/2
        with tempfile.TemporaryDirectory(prefix="gcs_chunk_") as td, open(path, "rb") as fp:
            chunk_file = Path(td) / "chunk.bin"
            hdr_file = Path(td) / "headers.txt"
            while offset < file_size:
                end = min(offset + CHUNK_SIZE, file_size) - 1
                chunk_len = end - offset + 1
                fp.seek(offset)
                chunk_file.write_bytes(fp.read(chunk_len))
                ok = False
                for attempt in range(1, 8):
                    hdr_file.unlink(missing_ok=True)
                    r = subprocess.run(
                        [
                            "curl", "-sS", "--max-time", "120",
                            "-D", str(hdr_file),
                            "-o", "/dev/null",
                            "-w", "%{http_code} %{speed_upload}",
                            "-X", "PUT",
                            "-H", f"Content-Length: {chunk_len}",
                            "-H", f"Content-Range: bytes {offset}-{end}/{file_size}",
                            "--data-binary", f"@{chunk_file}",
                            url,
                        ],
                        capture_output=True, text=True,
                    )
                    parts = r.stdout.strip().split()
                    code = int(parts[0]) if parts and parts[0].isdigit() else 0
                    spd_mb = float(parts[1]) / (1024 * 1024) if len(parts) > 1 else 0.0
                    if r.returncode == 0 and code in (200, 201):
                        print(
                            f"  [CURL DONE] {Path(path).name}: {file_size/(1024*1024):.1f} MiB in {time.time()-t0:.1f}s "
                            f"(HTTP {code}, last_spd={spd_mb:.2f} MiB/s)",
                            flush=True,
                        )
                        return ResumableUploadResult.COMPLETE
                    if r.returncode == 0 and code == 308:
                        new_off = end + 1
                        if hdr_file.is_file():
                            for ln in hdr_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                                if ln.lower().startswith("range:"):
                                    rv = ln.split(":", 1)[1].strip()
                                    if "-" in rv:
                                        new_off = int(rv.split("-")[-1]) + 1
                        offset = new_off
                        pct = 100.0 * offset / file_size
                        print(
                            f"  [CURL CHUNK] {Path(path).name}: {offset/(1024*1024):.1f}/{file_size/(1024*1024):.1f} MiB "
                            f"({pct:.1f}%) spd={spd_mb:.2f} MiB/s [{time.time()-t0:.1f}s]",
                            flush=True,
                        )
                        ok = True
                        break
                    if code == 404:
                        print(f"  [CURL EXPIRED 404] {Path(path).name}", flush=True)
                        return ResumableUploadResult.EXPIRED
                    print(
                        f"  [CURL RETRY {attempt}/7] {Path(path).name} @{offset}: rc={r.returncode} HTTP={code} err={r.stderr.strip()[:120]}",
                        flush=True,
                    )
                    time.sleep(min(2 * attempt, 10))
                    # Query exact GCS committed byte offset via curl
                    qh = Path(td) / "qhdr.txt"
                    qh.unlink(missing_ok=True)
                    rq = subprocess.run(
                        [
                            "curl", "-sS", "--max-time", "30",
                            "-D", str(qh), "-o", "/dev/null", "-w", "%{http_code}",
                            "-X", "PUT",
                            "-H", "Content-Length: 0",
                            "-H", f"Content-Range: bytes */{file_size}",
                            url,
                        ],
                        capture_output=True, text=True,
                    )
                    qcode = int(rq.stdout.strip()) if rq.stdout.strip().isdigit() else 0
                    if qcode in (200, 201):
                        return ResumableUploadResult.COMPLETE
                    if qcode == 308 and qh.is_file():
                        for ln in qh.read_text(encoding="utf-8", errors="ignore").splitlines():
                            if ln.lower().startswith("range:") and "-" in ln:
                                offset = int(ln.split("-")[-1].strip()) + 1
                                end = min(offset + CHUNK_SIZE, file_size) - 1
                                chunk_len = end - offset + 1
                                fp.seek(offset)
                                chunk_file.write_bytes(fp.read(chunk_len))
                    elif qcode == 404:
                        return ResumableUploadResult.EXPIRED
                if not ok:
                    return ResumableUploadResult.INCOMPLETE
        return ResumableUploadResult.COMPLETE


def main() -> None:
    # Clear any stale cached upload session file so we start cleanly
    for p in Path("/root/.kaggle").glob("*upload*"):
        p.unlink(missing_ok=True)
    api = CurlChunkedKaggleApi()
    api.authenticate()
    print(f"=== Creating private Kaggle dataset from {FOLDER} (curl HTTP/2 + 8 MiB GCS chunks) ===", flush=True)
    resp = api.dataset_create_new(FOLDER, public=False, quiet=False, dir_mode="skip")
    print("=== RESULT ===", resp, flush=True)
    if getattr(resp, "error", None):
        sys.exit(1)


if __name__ == "__main__":
    main()
