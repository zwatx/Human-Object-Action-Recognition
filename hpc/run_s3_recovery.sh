#!/usr/bin/env bash
set -euo pipefail

: "${HAR_HPC_PROJECT_ROOT:?set HAR_HPC_PROJECT_ROOT to the existing har_hpc directory}"
: "${HAR_S3_WORK_ROOT:?set HAR_S3_WORK_ROOT to a durable scratch directory}"
: "${HAR_CUDA_DEVICE:?set HAR_CUDA_DEVICE, for example cuda:0}"
: "${HAR_HPC_PYTHON:?set HAR_HPC_PYTHON to the notebook Python executable}"

project_root="$(cd -- "$HAR_HPC_PROJECT_ROOT" && pwd)"
recovery_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$project_root/repo"
python_bin="$HAR_HPC_PYTHON"
source_root="$HAR_S3_WORK_ROOT/source"
output_root="$HAR_S3_WORK_ROOT/output"
results_archive="$project_root/s3_results.zip"

if [[ ! -x "$python_bin" ]]; then
  echo "Python environment is missing or not executable: $python_bin" >&2
  exit 2
fi

for required in \
  "$project_root/extract_s3_data.py" \
  "$project_root/s3_data_payload.tar.gz" \
  "$repo_root/scripts/s3_campaign.py" \
  "$repo_root/scripts/run_appearance_skeleton_screen.mjs" \
  "$repo_root/src/har/evaluate.py" \
  "$recovery_root/collect_s3_results.py"; do
  if [[ ! -f "$required" ]]; then
    echo "Required S3 file is missing: $required" >&2
    exit 2
  fi
done

if ! command -v node >/dev/null 2>&1; then
  echo "Node.js is required for the fusion screen." >&2
  exit 2
fi

export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HAR_S3_WORK_ROOT" "$output_root"

"$python_bin" - "$HAR_CUDA_DEVICE" <<'PY'
import sys

import torch
from har.evaluate import batched_forward, load_model

device = sys.argv[1]
if not device.startswith("cuda:"):
    raise SystemExit(f"expected an explicit CUDA device, got {device!r}")
index = int(device.split(":", 1)[1])
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
if index >= torch.cuda.device_count():
    raise SystemExit(f"CUDA device index {index} is unavailable")
capability = torch.cuda.get_device_capability(index)
native_arch = f"sm_{capability[0]}{capability[1]}"
if capability < (10, 0):
    raise SystemExit(f"expected a Blackwell-class device, got capability {capability}")
if native_arch not in set(torch.cuda.get_arch_list()):
    raise SystemExit(f"PyTorch has no native kernel for {native_arch}")
print("Python:", sys.executable)
print("PyTorch:", torch.__version__)
print("CUDA device:", torch.cuda.get_device_name(index))
print("CUDA capability:", capability)
print("HAR imports: passed")
PY

if [[ ! -e "$source_root/manifest.json" ]]; then
  "$python_bin" "$project_root/extract_s3_data.py" \
    "$project_root/s3_data_payload.tar.gz" \
    "$source_root"
fi

if [[ ! -e "$output_root/prepared/contract.json" ]]; then
  "$python_bin" "$repo_root/scripts/s3_campaign.py" prepare \
    --source-root "$source_root" \
    --source-manifest "$source_root/manifest.json" \
    --output "$output_root/prepared"
fi
"$python_bin" "$repo_root/scripts/s3_campaign.py" validate-prepared \
  --prepared "$output_root/prepared"

for seed in 0 1 2; do
  "$python_bin" "$repo_root/scripts/s3_campaign.py" train \
    --prepared "$output_root/prepared" \
    --runs "$output_root/runs" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
  "$python_bin" "$repo_root/scripts/s3_campaign.py" cache \
    --prepared "$output_root/prepared" \
    --run "$output_root/runs/seed_$seed" \
    --output "$output_root/cache/s3_seed_$seed.npz" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
done

if [[ ! -e "$output_root/fusion_input/manifest.json" ]]; then
  "$python_bin" "$repo_root/scripts/s3_campaign.py" fusion-input \
    --prepared "$output_root/prepared" \
    --caches "$output_root/cache" \
    --output "$output_root/fusion_input"
fi

if [[ ! -e "$output_root/fusion_report.json" ]]; then
  node "$repo_root/scripts/run_appearance_skeleton_screen.mjs" \
    --input "$output_root/fusion_input" \
    --output "$output_root/fusion_report.json"
fi
"$python_bin" "$repo_root/scripts/s3_campaign.py" validate-fusion-result \
  --input "$output_root/fusion_input" \
  --report "$output_root/fusion_report.json"
"$python_bin" "$recovery_root/collect_s3_results.py" \
  --output-root "$output_root" \
  --destination "$results_archive"

echo "Recovery runner: $recovery_root/run_s3_recovery.sh"
echo "S3 output: $output_root"
echo "Download: $results_archive"
