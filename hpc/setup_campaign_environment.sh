#!/usr/bin/env bash

set -euo pipefail

HAR_HPC_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HAR_HPC_HOME_ROOT="${HAR_HPC_HOME_ROOT:-$(dirname -- "${HAR_HPC_PROJECT}")}"
HAR_HPC_VENV="${HAR_HPC_PROJECT}/.venv"

if [[ -n "${HAR_HPC_BASE_PYTHON:-}" ]]; then
    base_python="${HAR_HPC_BASE_PYTHON}"
else
    for candidate in python3.12 python3.11 python3.10 python3; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            base_python="${candidate}"
            break
        fi
    done
    : "${base_python:?no supported Python interpreter was found}"
fi

mkdir -p "${HAR_HPC_PROJECT}/cache/pip"
export PIP_CACHE_DIR="${HAR_HPC_PROJECT}/cache/pip"

if [[ ! -x "${HAR_HPC_VENV}/bin/python" ]]; then
    "${base_python}" -m venv "${HAR_HPC_VENV}"
fi

"${HAR_HPC_VENV}/bin/python" -m pip install --upgrade pip
"${HAR_HPC_VENV}/bin/python" -m pip install \
    torch==2.12.1 \
    --index-url https://download.pytorch.org/whl/cu130
"${HAR_HPC_VENV}/bin/python" -m pip install \
    -r "${HAR_HPC_PROJECT}/repo/requirements.txt"
"${HAR_HPC_VENV}/bin/python" - <<'PY'
import torch

if torch.__version__ != "2.12.1+cu130":
    raise SystemExit(f"expected torch 2.12.1+cu130, got {torch.__version__}")
if torch.version.cuda != "13.0":
    raise SystemExit(f"expected CUDA runtime 13.0, got {torch.version.cuda}")
PY
"${HAR_HPC_VENV}/bin/python" \
    "${HAR_HPC_PROJECT}/repo/scripts/check_cuda_environment.py"

echo "environment ready: ${HAR_HPC_VENV}"
