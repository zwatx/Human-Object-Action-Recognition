#!/usr/bin/env bash

set -euo pipefail

HAR_HPC_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HAR_HPC_HOME_ROOT="${HAR_HPC_HOME_ROOT:-$(dirname -- "${HAR_HPC_PROJECT}")}"
HAR_HPC_SCRATCH_ROOT="${HAR_HPC_SCRATCH_ROOT:-/lustre/nvwulf/scratch/fangao}"
HAR_HPC_PYTHON="${HAR_HPC_PROJECT}/.venv/bin/python"
HAR_HPC_RUNNER="${HAR_HPC_PROJECT}/repo/scripts/campaign_runner.py"

"${HAR_HPC_PYTHON}" "${HAR_HPC_PROJECT}/extract_data.py" \
    --archive "${HAR_HPC_PROJECT}/data_payload.tar.gz" \
    --scratch-root "${HAR_HPC_SCRATCH_ROOT}"

run_campaign() {
    "${HAR_HPC_PYTHON}" "${HAR_HPC_RUNNER}" "$1" \
        --home-root "${HAR_HPC_HOME_ROOT}" \
        --scratch-root "${HAR_HPC_SCRATCH_ROOT}"
}

run_campaign preflight
run_campaign screen
run_campaign status
