#!/usr/bin/env bash
set -u

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <owner/kernel> <candidate-kernel-dir>" >&2
  exit 2
fi

kernel_ref=$1
kernel_dir=$2
project_dir=$(cd "$(dirname "$0")/.." && pwd)
deadline=$((SECONDS + 43200))

cd "$project_dir"
source scripts/activate-repro.sh

echo "[watcher] $(date -Is) waiting for $kernel_ref"
while (( SECONDS < deadline )); do
  status=$(kaggle kernels status "$kernel_ref" 2>&1 || true)
  echo "[watcher] $(date -Is) $status"
  if [[ "$status" != *"QUEUED"* && "$status" != *"RUNNING"* ]]; then
    break
  fi
  sleep 300
done

if (( SECONDS >= deadline )); then
  echo "[watcher] timeout before current run became terminal"
  exit 1
fi

for attempt in 1 2 3 4 5 6; do
  echo "[watcher] $(date -Is) pushing final version, attempt $attempt"
  if kaggle kernels push -p "$kernel_dir"; then
    echo "[watcher] $(date -Is) final version pushed"
    exit 0
  fi
  sleep 300
done

echo "[watcher] failed to push final version after six attempts"
exit 1
