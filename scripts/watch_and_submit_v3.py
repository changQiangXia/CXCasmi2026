#!/usr/bin/env python3
"""Fast, fail-closed watcher for Wave-3 S3-v3 & S4-v3 Kaggle commits:
polls status, fetches ONLY `000-candidate-receipt.json` (early-stop once valid JSON lands!),
verifies status=='applied' & rows==400 & dreams_v3_folds==5, saves receipts, and submits both.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = str(ROOT / ".mamba-kaggle" / "bin" / "kaggle")
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
OUT_DIR = ROOT / "remote_outputs"

TARGETS = [
    (
        "intoxicatinglips/casmi26-s3-v3-super0521-dreams",
        "2",
        "s3-v3-receipt.json",
        "S3-v3 Super0521(N1) + 5fold-DreaMS-v3(0.912AUC)+v2 + NP1500-L1 + GatedBio + Top100-Rescue + Dedup",
    ),
    (
        "intoxicatinglips/casmi26-s4-v3-pure-ms2-fortress",
        "3",
        "s4-v3-receipt.json",
        "S4-v3 Pure-MS2-Fortress(N1,ZeroBio) + 5fold-DreaMS-v3(0.912AUC)+v2 + NP1500-L1 + Top100-Rescue + Dedup",
    ),
]


def _env() -> dict[str, str]:
    env = dict(os.environ)
    tok = Path.home() / ".kaggle" / "access_token"
    if tok.is_file():
        env["KAGGLE_API_TOKEN"] = tok.read_text().strip()
    return env


def run_cmd(cmd: list[str], retries: int = 5) -> subprocess.CompletedProcess:
    env = _env()
    p = None
    for _ in range(retries):
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode == 0:
            return p
        time.sleep(6)
    assert p is not None
    return p


def fetch_receipt_fast(slug: str, timeout_s: int = 120) -> dict | None:
    """Download only until `000-candidate-receipt.json` (alphabetically first!) is valid JSON."""
    env = _env()
    with tempfile.TemporaryDirectory() as tmp:
        rec_path = Path(tmp) / "000-candidate-receipt.json"
        proc = subprocess.Popen(
            [KAGGLE, "kernels", "output", slug, "-p", tmp],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        t0 = time.time()
        rec = None
        while time.time() - t0 < timeout_s:
            if rec_path.is_file() and rec_path.stat().st_size > 20:
                try:
                    rec = json.loads(rec_path.read_text(encoding="utf8"))
                    break
                except Exception:
                    pass
            if proc.poll() is not None:
                if rec_path.is_file():
                    try:
                        rec = json.loads(rec_path.read_text(encoding="utf8"))
                    except Exception:
                        pass
                break
            time.sleep(2)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        return rec


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pending = {slug: (ver, rec_name, msg) for slug, ver, rec_name, msg in TARGETS}
    results: dict[str, dict] = {}
    t0 = time.time()

    while pending and (time.time() - t0) < 7200:
        for slug in list(pending.keys()):
            ver, rec_name, msg = pending[slug]
            p = run_cmd([KAGGLE, "kernels", "status", slug], retries=3)
            out = (p.stdout + " " + p.stderr).strip()
            print(f"[{int(time.time() - t0):4d}s] {slug}: {out}", flush=True)
            if "COMPLETE" in out.upper():
                rec = None
                for _ in range(3):
                    rec = fetch_receipt_fast(slug, timeout_s=120)
                    if rec is not None:
                        break
                    time.sleep(6)
                if rec is None:
                    print(f"[BLOCK] {slug}: missing 000-candidate-receipt.json — NOT submitting!", flush=True)
                    results[slug] = {"status": "blocked_missing_receipt"}
                    pending.pop(slug)
                    continue
                (OUT_DIR / rec_name).write_text(json.dumps(rec, indent=2), encoding="utf8")
                rep = rec.get("report") or {}
                ok = (
                    rec.get("status") == "applied"
                    and int(rec.get("rows", 0)) == 400
                    and int(rep.get("dreams_v3_folds", 0)) == 5
                    and int(rep.get("dreams_v2_folds", 0)) == 5
                )
                if not ok:
                    print(f"[BLOCK] {slug}: failed receipt audit {rec} — NOT submitting!", flush=True)
                    results[slug] = {"status": "blocked_bad_receipt", "receipt": rec}
                    pending.pop(slug)
                    continue
                print(
                    f"[VERIFIED] {slug}: status=applied, rows=400, v3_folds={rep.get('dreams_v3_folds')}, "
                    f"v2_folds={rep.get('dreams_v2_folds')}, elapsed={rep.get('elapsed_s')}s",
                    flush=True,
                )
                sub_p = run_cmd(
                    [KAGGLE, "competitions", "submit", "-c", COMP, "-k", slug, "-v", ver, "-f", "submission.csv", "-m", msg],
                    retries=5,
                )
                print(f"[SUBMITTED] {slug}: rc={sub_p.returncode} | {sub_p.stdout.strip()} {sub_p.stderr.strip()}", flush=True)
                results[slug] = {
                    "status": "submitted" if sub_p.returncode == 0 else "submit_failed",
                    "submit_stdout": sub_p.stdout.strip(),
                    "submit_stderr": sub_p.stderr.strip(),
                    "receipt_file": str(OUT_DIR / rec_name),
                    "elapsed_s": rep.get("elapsed_s"),
                }
                pending.pop(slug)
            elif "ERROR" in out.upper() or "CANCEL" in out.upper():
                print(f"[FAILED] {slug}: {out}", flush=True)
                results[slug] = {"status": "kernel_failed", "detail": out}
                pending.pop(slug)
        if pending:
            time.sleep(90)

    (OUT_DIR / "wave3-submit-results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print("[WAVE3 WATCHER DONE]", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
