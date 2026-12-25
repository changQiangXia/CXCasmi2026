#!/usr/bin/env python3
"""Upload a Kaggle dataset directory via official KaggleApi using GCS 2 MB resumable chunks.

Avoids proxy single-PUT timeouts on >10 MB checkpoints without modifying any files or SHA-256 hashes.
Uses standard Google Cloud Storage resumable upload protocol (`Content-Range: bytes a-b/total`, 256 KB aligned).
"""
from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import requests
from kaggle.api.kaggle_api_extended import KaggleApi, ResumableUploadResult
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB (exact multiple of 256 KiB required by GCS resumable uploads)


class ChunkedKaggleApi(KaggleApi):
    def upload_complete(self, path, url, quiet, resume=False):
        url = url.replace("https://www.googleapis.com/", "https://storage.googleapis.com/")
        file_size = os.path.getsize(path)
        if file_size == 0:
            return super().upload_complete(path, url, quiet, resume=resume)

        start_at = 0
        if resume:
            res = self._resume_upload(path, url, file_size, quiet)
            if res.result == ResumableUploadResult.COMPLETE:
                return ResumableUploadResult.COMPLETE
            if res.result == ResumableUploadResult.INCOMPLETE:
                start_at = res.start_at
            else:
                # Any 502/404/failed stale cached resume session -> force fresh upload URL!
                print(f"  [resume->fresh] {os.path.basename(path)} restarting fresh session", flush=True)
                return ResumableUploadResult.EXPIRED

        session = requests.Session()
        retries = Retry(total=5, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retries)
        session.mount("http://", adapter)
        session.mount("https://", adapter)

        fname = os.path.basename(path)
        t0 = time.time()
        with io.open(path, "rb") as fp:
            pos = start_at
            while pos < file_size:
                end = min(pos + CHUNK_SIZE, file_size) - 1
                nbytes = end - pos + 1
                fp.seek(pos)
                data = fp.read(nbytes)
                headers = {
                    "Content-Length": str(nbytes),
                    "Content-Range": f"bytes {pos}-{end}/{file_size}",
                }
                ok = False
                for attempt in range(1, 6):
                    try:
                        resp = session.put(url, data=data, headers=headers, timeout=(15, 60))
                        if resp.status_code in (200, 201):
                            print(
                                f"  [OK] {fname}: {file_size/1e6:.2f} MB in {time.time()-t0:.1f}s",
                                flush=True,
                            )
                            return ResumableUploadResult.COMPLETE
                        if resp.status_code == 308:
                            rng = resp.headers.get("Range")
                            if rng and "-" in rng:
                                pos = int(rng.split("-")[-1]) + 1
                            else:
                                pos = end + 1
                            if (pos % (16 * 1024 * 1024) < CHUNK_SIZE) or pos >= file_size:
                                pct = 100.0 * pos / file_size
                                print(
                                    f"  [chunk] {fname}: {pos/1e6:.1f}/{file_size/1e6:.1f} MB ({pct:.0f}%, {time.time()-t0:.0f}s)",
                                    flush=True,
                                )
                            ok = True
                            break
                        if resp.status_code in (404, 410):
                            print(f"  [expired] {fname} HTTP {resp.status_code}", flush=True)
                            return ResumableUploadResult.EXPIRED
                        print(f"  [retry {attempt}/5] {fname} HTTP {resp.status_code}: {resp.text[:160]}", flush=True)
                    except Exception as exc:
                        print(f"  [retry {attempt}/5] {fname} {type(exc).__name__}: {exc}", flush=True)
                    time.sleep(2 * attempt)
                if not ok:
                    return ResumableUploadResult.INCOMPLETE
        return ResumableUploadResult.INCOMPLETE


def main():
    if len(sys.argv) < 2:
        print("Usage: upload_kaggle_dataset_chunked.py <dataset_dir> [version_notes]")
        sys.exit(2)
    ds_dir = str(Path(sys.argv[1]).resolve())
    notes = sys.argv[2] if len(sys.argv) > 2 else "Wave-10 DreamsNX Stage-1 2-seed + T4 FP16 fix"

    api = ChunkedKaggleApi()
    api.authenticate()

    meta_p = Path(ds_dir) / "dataset-metadata.json"
    import json
    slug = json.loads(meta_p.read_text())["id"]

    exists = False
    try:
        st = api.dataset_status(slug)
        if st:
            exists = True
            print(f"Dataset {slug} exists (status={st}) -> creating new version...", flush=True)
    except Exception:
        print(f"Dataset {slug} not found -> creating new private dataset...", flush=True)

    if exists:
        res = api.dataset_create_version(ds_dir, version_notes=notes, dir_mode="zip", quiet=False)
    else:
        res = api.dataset_create_new(ds_dir, public=False, dir_mode="zip", quiet=False)
    print("Upload API response:", res, flush=True)


if __name__ == "__main__":
    main()
