#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HAR_S3_WORK_ROOT="${HAR_S3_WORK_ROOT:-/lustre/nvwulf/scratch/fangao/har/true_s3}"
HAR_CUDA_DEVICE="${HAR_CUDA_DEVICE:-cuda:0}"

source_root="$HAR_S3_WORK_ROOT/source"
output_root="$HAR_S3_WORK_ROOT/output"
repo_root="$project_root/repo"
results_archive="$project_root/s3_results.zip"
python_bin="${HAR_HPC_PYTHON:-$project_root/.venv/bin/python}"
event_log="$output_root/events.log"
if [[ ! -x "$python_bin" ]]; then
  echo "Python environment is missing: $python_bin" >&2
  exit 2
fi
if ! command -v node >/dev/null 2>&1; then
  echo "Node.js is required for the localized-appearance controls" >&2
  exit 2
fi
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HAR_S3_WORK_ROOT" "$output_root"

record_event() {
  printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >>"$event_log"
}

record_failure() {
  status=$?
  record_event "failed exit=$status"
  failure_dir="$output_root/failures"
  mkdir -p "$failure_dir"
  failure_path="$failure_dir/failure_$(date -u +%Y%m%dT%H%M%SZ).json"
  if [[ ! -e "$failure_path" ]]; then
    "$python_bin" - "$failure_path" "$status" "$event_log" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
temporary = path.with_suffix(".json.partial")
temporary.write_text(json.dumps({
    "artifact_version": 1,
    "status": "failed",
    "exit_code": int(sys.argv[2]),
    "event_log": sys.argv[3],
    "failed_at_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
os.replace(temporary, path)
PY
  fi
  exit "$status"
}
trap record_failure ERR
record_event "started"

"$python_bin" - "$HAR_CUDA_DEVICE" "$HAR_S3_WORK_ROOT" "$project_root" \
  "$output_root/launch_receipt.json" "$(node --version)" <<'PY'
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from har.evaluate import batched_forward, load_model

device, work_root, project_root, receipt_path, node_version = sys.argv[1:]
if not device.startswith("cuda:"):
    raise SystemExit(f"expected an explicit CUDA device, got {device!r}")
index = int(device.split(":", 1)[1])
if torch.__version__ != "2.12.1+cu130" or torch.version.cuda != "13.0":
    raise SystemExit(
        f"expected torch 2.12.1+cu130 / CUDA 13.0, got "
        f"{torch.__version__} / {torch.version.cuda}"
    )
if not torch.cuda.is_available() or index >= torch.cuda.device_count():
    raise SystemExit(f"CUDA device index {index} is unavailable")
capability = torch.cuda.get_device_capability(index)
native_arch = f"sm_{capability[0]}{capability[1]}"
if capability < (10, 0):
    raise SystemExit(f"expected a Blackwell-class device, got capability {capability}")
if native_arch not in set(torch.cuda.get_arch_list()):
    raise SystemExit(f"PyTorch has no native kernel for {native_arch}")
free_gpu, total_gpu = torch.cuda.mem_get_info(index)
cpu_count = os.cpu_count() or 0
page_size = os.sysconf("SC_PAGE_SIZE")
physical_pages = os.sysconf("SC_PHYS_PAGES")
ram_bytes = page_size * physical_pages
disk = {
    "work_root": shutil.disk_usage(Path(work_root)).free,
    "project_root": shutil.disk_usage(Path(project_root)).free,
}
gib = 1024 ** 3
failures = []
if free_gpu < 24 * gib:
    failures.append(f"available GPU memory {free_gpu / gib:.1f} GiB is below 24 GiB")
if cpu_count < 16:
    failures.append(f"CPU count {cpu_count} is below 16")
if ram_bytes < 64 * gib:
    failures.append(f"RAM {ram_bytes / gib:.1f} GiB is below 64 GiB")
for name, value in disk.items():
    if value < 50 * gib:
        failures.append(f"{name} free disk {value / gib:.1f} GiB is below 50 GiB")
if failures:
    raise SystemExit("; ".join(failures))
receipt = {
    "artifact_version": 1,
    "status": "passed",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "python": sys.executable,
    "torch": torch.__version__,
    "torch_cuda_runtime": torch.version.cuda,
    "node": node_version,
    "device": device,
    "device_name": torch.cuda.get_device_name(index),
    "capability": list(capability),
    "native_arch": native_arch,
    "gpu_free_bytes": free_gpu,
    "gpu_total_bytes": total_gpu,
    "cpu_count": cpu_count,
    "ram_bytes": ram_bytes,
    "disk_free_bytes": disk,
    "planned_endpoint_runs": 3,
    "planned_temporal_runs": 3,
    "planned_fusion_seeds": 3,
    "planned_conditions_per_seed": 6,
    "protected_final_evaluations": 0,
}
path = Path(receipt_path)
if path.exists():
    existing = json.loads(path.read_text())
    volatile = {
        "created_at_utc", "gpu_free_bytes", "ram_bytes", "disk_free_bytes"
    }
    stable = {k: v for k, v in receipt.items() if k not in volatile}
    old_stable = {k: v for k, v in existing.items() if k not in volatile}
    if old_stable != stable:
        raise SystemExit("existing launch receipt does not match this environment")
else:
    temporary = path.with_suffix(".json.partial")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    os.replace(temporary, path)
print(json.dumps(receipt, indent=2))
PY
record_event "preflight passed"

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
record_event "inputs prepared"

mkdir -p "$output_root/calibration" "$output_root/freezes"
for seed in 0 1 2; do
  "$python_bin" "$repo_root/scripts/s3_campaign.py" train \
    --prepared "$output_root/prepared" \
    --runs "$output_root/endpoint" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
  "$python_bin" "$repo_root/scripts/s3_campaign.py" cache \
    --prepared "$output_root/prepared" \
    --run "$output_root/endpoint/seed_$seed" \
    --output "$output_root/cache/endpoint_seed_$seed.npz" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
  if [[ ! -e "$output_root/temporal_input/seed_$seed/embedding_config.json" ]]; then
    "$python_bin" "$repo_root/scripts/s3_campaign.py" temporal-input \
      --prepared "$output_root/prepared" \
      --cache "$output_root/cache/endpoint_seed_$seed.npz" \
      --endpoint-run "$output_root/endpoint/seed_$seed" \
      --output "$output_root/temporal_input/seed_$seed" \
      --seed "$seed"
  fi
  "$python_bin" "$repo_root/scripts/s3_campaign.py" train-temporal \
    --data "$output_root/temporal_input/seed_$seed" \
    --runs "$output_root/temporal" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
  "$python_bin" "$repo_root/scripts/s3_campaign.py" cache-temporal \
    --prepared "$output_root/prepared" \
    --data "$output_root/temporal_input/seed_$seed" \
    --run "$output_root/temporal/seed_$seed" \
    --endpoint-cache "$output_root/cache/endpoint_seed_$seed.npz" \
    --output "$output_root/cache/temporal_seed_$seed.npz" \
    --seed "$seed" \
    --device "$HAR_CUDA_DEVICE"
  "$python_bin" "$repo_root/scripts/s3_campaign.py" freeze-seed \
    --prepared "$output_root/prepared" \
    --endpoint-run "$output_root/endpoint/seed_$seed" \
    --endpoint-cache "$output_root/cache/endpoint_seed_$seed.npz" \
    --temporal-run "$output_root/temporal/seed_$seed" \
    --temporal-cache "$output_root/cache/temporal_seed_$seed.npz" \
    --output "$output_root/freezes/seed_$seed.json" \
    --seed "$seed"
  if [[ ! -e "$output_root/calibration/seed_$seed.json" ]]; then
    "$python_bin" "$repo_root/scripts/evaluate_temporal.py" \
      --data "$output_root/temporal_input/seed_$seed" \
      --run "$output_root/temporal/seed_$seed" \
      --out "$output_root/calibration/detail_seed_$seed" \
      --split calibration \
      --seed "$seed" \
      --campaign-metrics-out "$output_root/calibration/seed_$seed.json" \
      --s3-contract "$output_root/prepared/contract.json" \
      --s3-freeze "$output_root/freezes/seed_$seed.json" \
      --device "$HAR_CUDA_DEVICE"
  fi
  record_event "seed $seed frozen and calibrated"
done

"$python_bin" "$repo_root/scripts/s3_campaign.py" baseline-gate \
  --reports "$output_root/calibration" \
  --reference "$project_root/reference" \
  --freezes "$output_root/freezes" \
  --output "$output_root/baseline_gate.json"

eligible="$("$python_bin" - "$output_root/baseline_gate.json" <<'PY'
import json
import sys
print("yes" if json.load(open(sys.argv[1]))["eligible_all_seeds"] else "no")
PY
)"
if [[ "$eligible" == "yes" ]]; then
  mkdir -p "$output_root/fusion_input" "$output_root/fusion_reports"
  for seed in 0 1 2; do
    if [[ ! -e "$output_root/fusion_input/seed_$seed/manifest.json" ]]; then
      "$python_bin" "$repo_root/scripts/s3_campaign.py" fusion-input \
        --prepared "$output_root/prepared" \
        --cache "$output_root/cache/temporal_seed_$seed.npz" \
        --freeze "$output_root/freezes/seed_$seed.json" \
        --output "$output_root/fusion_input/seed_$seed" \
        --seed "$seed"
    fi
    if [[ ! -e "$output_root/fusion_reports/seed_$seed.json" ]]; then
      node "$repo_root/scripts/run_appearance_skeleton_screen.mjs" \
        --input "$output_root/fusion_input/seed_$seed" \
        --output "$output_root/fusion_reports/seed_$seed.json" \
        --seed "$seed"
    fi
  done
  "$python_bin" "$repo_root/scripts/s3_campaign.py" aggregate-fusion \
    --inputs "$output_root/fusion_input" \
    --reports "$output_root/fusion_reports" \
    --output "$output_root/fusion_summary.json"
  "$python_bin" "$repo_root/scripts/s3_campaign.py" finalize \
    --baseline "$output_root/baseline_gate.json" \
    --fusion "$output_root/fusion_summary.json" \
    --output "$output_root/campaign_summary.json"
else
  "$python_bin" "$repo_root/scripts/s3_campaign.py" finalize \
    --baseline "$output_root/baseline_gate.json" \
    --output "$output_root/campaign_summary.json"
fi

"$python_bin" "$project_root/collect_s3_results.py" \
  --output-root "$output_root" \
  --destination "$results_archive"
record_event "complete"
trap - ERR
