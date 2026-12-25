#!/usr/bin/env python3
"""Safe watcher: poll S1-v2 & S2-v2 Kaggle commits, verify receipt=='applied', then submit."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

KAGGLE = "/root/autodl-tmp/enveda-casmi-2026/.mamba-kaggle/bin/kaggle"
COMP = "enveda-CASMI26-molecule-id-mass-spectra"
TARGETS = [
    ("intoxicatinglips/casmi26-s1-v2-pure-ms2", "S1-v2 Pure-MS2 Unlocked-FRNet + Top10-Frechet + TailLock(11-25) + T5-Analog"),
    ("intoxicatinglips/casmi26-s2-v2-dreams-apex", "S2-v2 5fold-DreaMS-v2 + Gated-BioPrior + 3Fam-Frechet + TailLock(11-25) + T5-Analog"),
]


def run_cmd(cmd: list[str], retries: int = 4) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    tok_p = Path.home() / ".kaggle" / "access_token"
    if tok_p.is_file():
        env["KAGGLE_API_TOKEN"] = tok_p.read_text().strip()
    for i in range(retries):
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode == 0:
            return p
        time.sleep(6)
    return p


def main() -> None:
    pending = {slug: msg for slug, msg in TARGETS}
    t0 = time.time()
    while pending and (time.time() - t0) < 7200:
        for slug in list(pending.keys()):
            p = run_cmd([KAGGLE, "kernels", "status", slug], retries=3)
            out = (p.stdout + " " + p.stderr).strip()
            print(f"[{int(time.time()-t0):4d}s] {slug}: {out}", flush=True)
            if "COMPLETE" in out.upper():
                with tempfile.TemporaryDirectory() as tmp:
                    run_cmd([KAGGLE, "kernels", "output", slug, "-p", tmp], retries=3)
                    rec_p = Path(tmp) / "000-candidate-receipt.json"
                    if not rec_p.is_file():
                        print(f"[BLOCK] {slug}: missing 000-candidate-receipt.json — NOT submitting!", flush=True)
                        pending.pop(slug)
                        continue
                    rec = json.loads(rec_p.read_text(encoding="utf8"))
                    if rec.get("status") != "applied" or int(rec.get("rows", 0)) != 400:
                        print(f"[BLOCK] {slug}: bad receipt {rec} — NOT submitting!", flush=True)
                        pending.pop(slug)
                        continue
                    print(f"[VERIFIED] {slug}: status=applied, rows=400, elapsed={rec.get('report',{}).get('elapsed_s')}s", flush=True)
                    sub_p = run_cmd(
                        [KAGGLE, "competitions", "submit", "-c", COMP, "-k", slug, "-v", "1", "-f", "submission.csv", "-m", pending[slug]],
                        retries=5,
                    )
                    print(f"[SUBMITTED] {slug}: rc={sub_p.returncode} | {sub_p.stdout.strip()} {sub_p.stderr.strip()}", flush=True)
                    pending.pop(slug)
            elif "ERROR" in out.upper() or "CANCEL" in out.upper():
                print(f"[FAILED] {slug}: {out}", flush=True)
                pending.pop(slug)
        if pending:
            time.sleep(90)
    print("[WATCHER DONE]", flush=True)


if __name__ == "__main__":
    main()
