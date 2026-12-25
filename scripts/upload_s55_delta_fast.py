#!/usr/bin/env python3
"""Stage & upload the 85.4 MiB S55 delta bundle via 4-stream parallel StorageChunkedKaggleApi.

Why 85.4 MiB instead of 936 MiB?
- 820+ MiB (`dreams_backbone_fp16.pt`, `s38_*`, `s39_*`, `pool_911k` -> `bionp_547k`, `s56_v2_full_s42.pt`)
  are ALREADY on Kaggle in `intoxicatinglips/casmi26-s39-dual-whole-db-bundle` and
  `intoxicatinglips/casmi26-s55s56-breakthrough-bundle` (100% SHA-256 verified!).
- Only `v14_d3_clean_s137.pt` (60.3 MiB, split into 3x20.1 MiB parts for 4-stream parallelism),
  `s56_v2_full_s137.pt` (25.0 MiB), and `s55s56_pkg.zip` (0.06 MiB) are uploaded here.
- A 45-second CPU Kaggle Producer Kernel (`casmi26-s55-residual-repack`) then assembles the
  exact clean bundle inside Kaggle's datacenter with full SHA-256 assertions and ZERO `pool_meta.parquet`.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from kaggle.api.kaggle_api_extended import (
    DEFAULT_IGNORE_PATTERNS,
    ApiStartBlobUploadRequest,
    KaggleApi,
    ResumableUploadResult,
    UploadFile,
    should_ignore,
)

ROOT = Path("/root/autodl-tmp/enveda-casmi-2026")
SRC_BUNDLE = ROOT / "datasets/casmi26-s55-residual-bundle"
DELTA_DIR = ROOT / "datasets/casmi26-s55-delta-86mb"
DATASET_SLUG = "intoxicatinglips/casmi26-s55-delta-86mb"
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB chunks minimize proxy EOF retry overhead
MAX_WORKERS = 4


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def storage_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.hostname in {"www.googleapis.com", "storage.googleapis.com"}:
        netloc = "storage.googleapis.com"
        if parts.port:
            netloc = f"{netloc}:{parts.port}"
        return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    return url


def stage_delta_folder() -> dict:
    if DELTA_DIR.exists():
        shutil.rmtree(DELTA_DIR)
    DELTA_DIR.mkdir(parents=True, exist_ok=True)

    src_manifest = json.loads((SRC_BUNDLE / "manifest_sha256.json").read_text(encoding="utf-8"))

    # 1) Copy s56_v2_full_s137.pt
    s56_src = SRC_BUNDLE / "models/s56_v2_full_s137.pt"
    s56_dst = DELTA_DIR / "s56_v2_full_s137.pt"
    shutil.copy2(s56_src, s56_dst)
    assert sha256_file(s56_dst) == src_manifest["models/s56_v2_full_s137.pt"]["sha256"]

    # 2) Split v14_d3_clean_s137.pt into 3 equal ~20.1 MiB parts for 4-stream parallel upload
    v14_src = SRC_BUNDLE / "models/v14_d3_clean_s137.pt"
    v14_bytes = v14_src.read_bytes()
    v14_sha = hashlib.sha256(v14_bytes).hexdigest()
    assert v14_sha == src_manifest["models/v14_d3_clean_s137.pt"]["sha256"]
    n_parts = 3
    part_sz = (len(v14_bytes) + n_parts - 1) // n_parts
    part_shas = {}
    rebuilt = bytearray()
    for i in range(n_parts):
        chunk = v14_bytes[i * part_sz : (i + 1) * part_sz]
        p = DELTA_DIR / f"v14_d3_clean_s137.pt.part{i}"
        p.write_bytes(chunk)
        part_shas[p.name] = {"bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()}
        rebuilt.extend(chunk)
    assert hashlib.sha256(rebuilt).hexdigest() == v14_sha

    # 3) Zip clean s55s56_pkg/*.py (0 __pycache__)
    pkg_dir = SRC_BUNDLE / "s55s56_pkg"
    pkg_zip = DELTA_DIR / "s55s56_pkg.zip"
    pkg_files = sorted(p for p in pkg_dir.iterdir() if p.is_file() and p.suffix == ".py")
    assert len(pkg_files) >= 12
    with zipfile.ZipFile(pkg_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for pf in pkg_files:
            zf.write(pf, arcname=f"s55s56_pkg/{pf.name}")

    # 4) Write target manifest for Producer Kernel verification
    manifest = {
        "target_manifest": src_manifest,
        "v14_parts": part_shas,
        "v14_target_name": "v14_d3_clean_s137.pt",
        "v14_target_sha256": v14_sha,
        "pkg_zip_sha256": sha256_file(pkg_zip),
    }
    (DELTA_DIR / "manifest_target.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 5) Write dataset-metadata.json
    meta = {
        "title": "CASMI26 S55 Delta 86MB",
        "id": DATASET_SLUG,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (DELTA_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Safety assertions
    assert not list(DELTA_DIR.rglob("__pycache__"))
    assert not list(DELTA_DIR.rglob("pool_meta.parquet"))
    total_b = sum(p.stat().st_size for p in DELTA_DIR.iterdir() if p.is_file() and p.name != "dataset-metadata.json")
    print(f"[STAGE] {DELTA_DIR}: {total_b / (1024 * 1024):.2f} MiB across {len(list(DELTA_DIR.iterdir())) - 1} files", flush=True)
    for p in sorted(DELTA_DIR.iterdir()):
        if p.name != "dataset-metadata.json":
            print(f"  - {p.name}: {p.stat().st_size / (1024 * 1024):.2f} MiB", flush=True)
    return manifest


class ParallelStorageChunkedKaggleApi(KaggleApi):
    def upload_complete(self, path, url, quiet, resume=False):
        url = storage_url(url)
        path_obj = Path(path)
        file_size = os.path.getsize(path)
        t0 = time.time()
        offset = 0

        if file_size <= CHUNK_SIZE:
            for attempt in range(1, 8):
                result = subprocess.run(
                    [
                        "curl",
                        "--http1.1",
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
                        f"  [OK] {path_obj.name} ({file_size / (1024 * 1024):.2f} MiB) in {time.time() - t0:.1f}s (HTTP {code})",
                        flush=True,
                    )
                    return ResumableUploadResult.COMPLETE
                print(
                    f"  [RETRY {attempt}/7] {path_obj.name}: rc={result.returncode} HTTP={code} err={result.stderr.strip()[:120]}",
                    flush=True,
                )
                time.sleep(min(2 * attempt, 8))
            return ResumableUploadResult.FAILED

        with tempfile.TemporaryDirectory(prefix="s55_chunk_") as td, path_obj.open("rb") as handle:
            tmp = Path(td)
            chunk_file = tmp / "chunk.bin"
            header_file = tmp / "headers.txt"
            while offset < file_size:
                end = min(offset + CHUNK_SIZE, file_size) - 1
                chunk_len = end - offset + 1
                handle.seek(offset)
                chunk_file.write_bytes(handle.read(chunk_len))
                advanced = False
                for attempt in range(1, 10):
                    header_file.unlink(missing_ok=True)
                    result = subprocess.run(
                        [
                            "curl",
                            "--http1.1",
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
                            f"  [DONE] {path_obj.name}: {file_size / (1024 * 1024):.2f} MiB in {time.time() - t0:.1f}s "
                            f"(avg={(file_size / (1024 * 1024)) / max(time.time() - t0, 0.1):.2f} MiB/s)",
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
                            f"  [CHUNK] {path_obj.name}: {offset / (1024 * 1024):.1f}/{file_size / (1024 * 1024):.1f} MiB "
                            f"({100.0 * offset / file_size:.0f}%) speed={speed_mib:.2f} MiB/s [{time.time() - t0:.0f}s]",
                            flush=True,
                        )
                        advanced = True
                        break
                    if code == 404:
                        return ResumableUploadResult.EXPIRED
                    print(
                        f"  [RETRY {attempt}/9] {path_obj.name} @{offset}: rc={result.returncode} HTTP={code} err={result.stderr.strip()[:120]}",
                        flush=True,
                    )
                    time.sleep(min(2 * attempt, 8))
                if not advanced:
                    return ResumableUploadResult.INCOMPLETE
        return ResumableUploadResult.COMPLETE

    def upload_files(
        self,
        request,
        resources,
        folder,
        blob_type,
        upload_context,
        quiet=False,
        dir_mode="skip",
        ignore_patterns=None,
    ):
        patterns = DEFAULT_IGNORE_PATTERNS + (ignore_patterns or [])
        skip_names = {
            self.DATASET_METADATA_FILE,
            self.OLD_DATASET_METADATA_FILE,
            *self.DATASET_COVER_IMAGE_FILES,
            self.KERNEL_METADATA_FILE,
            self.MODEL_METADATA_FILE,
            self.MODEL_INSTANCE_METADATA_FILE,
        }
        names = []
        for file_name in sorted(os.listdir(folder)):
            if file_name in skip_names:
                continue
            full_path = os.path.join(folder, file_name)
            if should_ignore(file_name, os.path.isdir(full_path), patterns):
                continue
            names.append(file_name)

        # Sort largest first so big files start immediately in parallel
        names.sort(key=lambda fn: -os.path.getsize(os.path.join(folder, fn)))
        print(f"[PARALLEL UPLOAD] Initiating {len(names)} signed upload sessions sequentially...", flush=True)

        import threading
        api_lock = threading.Lock()

        def _start_session(full_path: str):
            req = ApiStartBlobUploadRequest()
            req.type = blob_type
            req.name = os.path.basename(full_path)
            req.content_length = os.path.getsize(full_path)
            req.last_modified_epoch_seconds = int(os.path.getmtime(full_path))
            for att in range(1, 6):
                try:
                    with api_lock, self.build_kaggle_client() as kaggle:
                        resp = kaggle.blobs.blob_api_client.start_blob_upload(req)
                    if resp is not None and getattr(resp, "create_url", None) and getattr(resp, "token", None):
                        return resp
                except Exception as exc:
                    print(f"  [INIT RETRY {att}/5] {req.name}: {exc}", flush=True)
                time.sleep(2 * att)
            raise RuntimeError(f"Failed to start blob upload for {req.name}")

        sessions = {}
        for fn in names:
            fp = os.path.join(folder, fn)
            resp = _start_session(fp)
            sessions[fn] = (fp, resp)
            print(f"  [INIT OK] {fn} ({os.path.getsize(fp) / (1024 * 1024):.2f} MiB)", flush=True)

        print(f"[PARALLEL UPLOAD] Uploading {len(names)} files with {MAX_WORKERS} concurrent streams...", flush=True)

        def _upload_one(fn: str):
            fp, resp = sessions[fn]
            for attempt in range(1, 4):
                res = self.upload_complete(fp, resp.create_url, quiet, resume=False)
                if res == ResumableUploadResult.COMPLETE:
                    uf = UploadFile()
                    uf.token = resp.token
                    return fn, uf
                print(f"  [RE-INIT {attempt}/3] {fn}: result={res}", flush=True)
                resp = _start_session(fp)
            raise ValueError(f"Upload unsuccessful: {fn}")

        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(_upload_one, fn) for fn in names]
            for fut in concurrent.futures.as_completed(futs):
                fn, uf = fut.result()
                results[fn] = uf

        for fn in sorted(results.keys()):
            uf = results[fn]
            if uf is not None and request.files is not None:
                request.files.append(self._new_file(uf))


def main() -> None:
    os.environ["KAGGLE_API_TOKEN"] = Path("/root/.kaggle/access_token").read_text(encoding="utf-8").strip()
    stage_delta_folder()
    t0 = time.time()
    api = ParallelStorageChunkedKaggleApi()
    api.authenticate()

    # Check if dataset already exists -> version or create
    exists = False
    try:
        api.dataset_status(DATASET_SLUG)
        exists = True
    except Exception:
        exists = False

    if exists:
        print(f"=== Creating new version of {DATASET_SLUG} ===", flush=True)
        resp = api.dataset_create_version(str(DELTA_DIR), version_notes="S55 delta 86MB fast parallel upload", quiet=False, dir_mode="skip")
    else:
        print(f"=== Creating new private dataset {DATASET_SLUG} ===", flush=True)
        resp = api.dataset_create_new(str(DELTA_DIR), public=False, quiet=False, dir_mode="skip")

    print(f"=== FINISHED in {time.time() - t0:.1f}s === {resp}", flush=True)
    err = getattr(resp, "error", None)
    if err:
        sys.exit(1)


if __name__ == "__main__":
    main()
