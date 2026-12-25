#!/usr/bin/env bash
set -a

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOKEN_FILE="${HOME}/.kaggle/access_token"

if [[ -f /etc/network_turbo ]]; then
  source /etc/network_turbo >/dev/null 2>&1
fi

if [[ -f "${TOKEN_FILE}" ]]; then
  KAGGLE_API_TOKEN="$(< "${TOKEN_FILE}")"
  export KAGGLE_API_TOKEN
fi

export PROJECT_ROOT="${ROOT_DIR}"
export PATH="${ROOT_DIR}/.venv/bin:${ROOT_DIR}/.mamba-kaggle/bin:${ROOT_DIR}/.local/bin:${PATH}"

set +a
