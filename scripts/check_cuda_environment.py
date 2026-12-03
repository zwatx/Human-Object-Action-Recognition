#!/usr/bin/env python3
"""Fail closed unless the active PyTorch environment can execute on CUDA."""

import json
import platform
import subprocess
import sys

import numpy as np
import torch


def nvidia_driver_version() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    return ",".join(versions) or None


def environment_report() -> dict:
    available = torch.cuda.is_available()
    device_count = torch.cuda.device_count() if available else 0
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "nvidia_driver_version": nvidia_driver_version(),
        "cuda_available": available,
        "cuda_arch_list": torch.cuda.get_arch_list() if available else [],
        "devices": [
            {
                "index": index,
                "name": torch.cuda.get_device_name(index),
                "capability": list(torch.cuda.get_device_capability(index)),
            }
            for index in range(device_count)
        ],
    }


def main() -> None:
    report = environment_report()
    print(json.dumps(report, indent=2))
    if not report["cuda_available"] or not report["devices"]:
        raise SystemExit("CUDA verification failed: PyTorch cannot see a GPU")
    missing_architectures = [
        device
        for device in report["devices"]
        if f"sm_{device['capability'][0]}{device['capability'][1]}"
        not in report["cuda_arch_list"]
    ]
    if missing_architectures:
        raise SystemExit(
            "CUDA verification failed: PyTorch wheel lacks native kernels for "
            f"{missing_architectures}"
        )
    probe = torch.randn(256, 256, device="cuda")
    result = probe @ probe
    torch.cuda.synchronize()
    if not torch.isfinite(result).all():
        raise SystemExit("CUDA verification failed: matrix probe is non-finite")
    print("PASS: CUDA tensor execution")


if __name__ == "__main__":
    main()
