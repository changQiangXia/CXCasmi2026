#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <notebook.ipynb> <working-dir>" >&2
  exit 2
fi

project_dir=$(cd "$(dirname "$0")/.." && pwd)
notebook=$1
working_dir=$2
input_root="$project_dir/notebooks/repro/strongest-0.517/input"

# Python reports the host CPU count here while the container quota is enforced
# by cgroups. Pin numerical runtimes to nproc so a local replay does not launch
# 128 runnable threads on a 16-core allocation.
local_cpus=${CASMI_LOCAL_THREADS:-$(nproc)}
if ! [[ $local_cpus =~ ^[1-9][0-9]*$ ]]; then
  echo "CASMI_LOCAL_THREADS must be a positive integer" >&2
  exit 2
fi
export OMP_NUM_THREADS=$local_cpus
export OPENBLAS_NUM_THREADS=$local_cpus
export MKL_NUM_THREADS=$local_cpus
export NUMEXPR_NUM_THREADS=$local_cpus
export NUMBA_NUM_THREADS=$local_cpus

cd "$project_dir"
source scripts/activate-repro.sh
mkdir -p "$working_dir"
python scripts/run_notebook_cells.py \
  "$notebook" \
  --input-root "$input_root" \
  --working-dir "$working_dir"
