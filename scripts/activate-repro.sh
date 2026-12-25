#!/usr/bin/env bash

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/activate.sh"
export PATH="${ROOT_DIR}/.mamba-repro312/bin:${PATH}"

