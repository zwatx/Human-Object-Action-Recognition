#!/usr/bin/env bash

set -euo pipefail

HAR_HPC_HOME_ROOT="${HAR_HPC_HOME_ROOT:-/lustre/nvwulf/home/fangao/zach}"
HAR_HPC_PROJECT="${HAR_HPC_HOME_ROOT}/har_hpc"
HAR_HPC_BASE_PYTHON="${HAR_HPC_BASE_PYTHON:-python3.12}"
HAR_HPC_VENV="${HAR_HPC_PROJECT}/.venv"

mkdir -p "${HAR_HPC_PROJECT}/cache/pip"
export PIP_CACHE_DIR="${HAR_HPC_PROJECT}/cache/pip"

if [[ ! -x "${HAR_HPC_VENV}/bin/python" ]]; then
    "${HAR_HPC_BASE_PYTHON}" -m venv "${HAR_HPC_VENV}"
fi

"${HAR_HPC_VENV}/bin/python" -m pip install --upgrade pip
"${HAR_HPC_VENV}/bin/python" -m pip install \
    torch==2.7.1 \
    --index-url https://download.pytorch.org/whl/cu128
"${HAR_HPC_VENV}/bin/python" -m pip install \
    -r "${HAR_HPC_PROJECT}/requirements-hpc.txt"
"${HAR_HPC_VENV}/bin/python" \
    "${HAR_HPC_PROJECT}/repo/scripts/check_cuda_environment.py"

echo "environment ready: ${HAR_HPC_VENV}"
