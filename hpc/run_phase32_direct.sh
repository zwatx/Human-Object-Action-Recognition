#!/usr/bin/env bash

set -euo pipefail

HAR_HPC_HOME_ROOT="${HAR_HPC_HOME_ROOT:-/lustre/nvwulf/home/fangao/zach}"
HAR_HPC_SCRATCH_ROOT="${HAR_HPC_SCRATCH_ROOT:-/lustre/nvwulf/scratch/fangao}"
HAR_HPC_PROJECT="${HAR_HPC_HOME_ROOT}/har_hpc"
HAR_HPC_PYTHON="${HAR_HPC_PYTHON:-${HAR_HPC_PROJECT}/.venv/bin/python}"

mkdir -p "${HAR_HPC_PROJECT}/logs" "${HAR_HPC_PROJECT}/cache/matplotlib"
export MPLCONFIGDIR="${HAR_HPC_PROJECT}/cache/matplotlib"
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "${HAR_HPC_PROJECT}/repo"
if [[ ! -d "${HAR_HPC_SCRATCH_ROOT}/har/phase32_stride15" ]]; then
    "${HAR_HPC_PYTHON}" scripts/hpc_phase32.py extract-data \
        --home-root "${HAR_HPC_HOME_ROOT}" --scratch-root "${HAR_HPC_SCRATCH_ROOT}"
fi
"${HAR_HPC_PYTHON}" scripts/hpc_phase32.py preflight \
    --home-root "${HAR_HPC_HOME_ROOT}" --scratch-root "${HAR_HPC_SCRATCH_ROOT}" \
    2>&1 | tee -a "${HAR_HPC_PROJECT}/logs/preflight.log"
for HAR_HPC_SEED in 0 1 2; do
    "${HAR_HPC_PYTHON}" scripts/hpc_phase32.py run-seed --seed "${HAR_HPC_SEED}" \
        --home-root "${HAR_HPC_HOME_ROOT}" --scratch-root "${HAR_HPC_SCRATCH_ROOT}" \
        2>&1 | tee -a "${HAR_HPC_PROJECT}/logs/phase32_s${HAR_HPC_SEED}.log"
done
"${HAR_HPC_PYTHON}" scripts/hpc_phase32.py run-gate \
    --home-root "${HAR_HPC_HOME_ROOT}" --scratch-root "${HAR_HPC_SCRATCH_ROOT}" \
    2>&1 | tee -a "${HAR_HPC_PROJECT}/logs/phase32_gate.log"
