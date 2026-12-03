#!/usr/bin/env python3
"""Operator-safe Phase 32 execution on the Fangao Lustre allocation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from har.evidence import (
    atomic_write_json,
    capture_run_environment,
    sha256_file,
    write_once_json,
    write_receipt_once,
)
from har.protocol import FINAL_SUBJECTS, clean_protocol_contract
from har.stream_audit import audit_stream_predictions


DEFAULT_HOME_ROOT = Path("/lustre/nvwulf/home/fangao/zach")
DEFAULT_SCRATCH_ROOT = Path("/lustre/nvwulf/scratch/fangao")
SEEDS = (0, 1, 2)
EPOCHS = 60


def default_paths(home_root: Path, scratch_root: Path) -> dict[str, Path]:
    project = home_root / "har_hpc"
    return {
        "project": project,
        "repo": project / "repo",
        "payload": project / "data_payload.tar.gz",
        "data": scratch_root / "har" / "phase32_stride15",
        "generated": scratch_root / "har" / "generated",
        "results": project / "results",
    }


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _atomic_claim(path: Path, value: dict) -> None:
    write_once_json(path, value)


def _run(command: list[str], repo: Path) -> None:
    environment = os.environ.copy()
    pythonpath = [str(repo / "src"), str(repo / "scripts")]
    if environment.get("PYTHONPATH"):
        pythonpath.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(pythonpath)
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=repo, env=environment, check=True)


def _nvidia_driver_version() -> str | None:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    versions = sorted({line.strip() for line in result.stdout.splitlines() if line.strip()})
    return ",".join(versions) or None


def _required_payload_files(data: Path) -> tuple[Path, ...]:
    return (
        data / "train.npz",
        data / "classes.json",
        data / "parents.json",
        data / "verb_groups.json",
        data / "sequence_index.json",
        data / "phase16_config.json",
        data / "payload_manifest.json",
    )


def validate_payload(data: Path, *, verify_hashes: bool = True) -> dict:
    for path in _required_payload_files(data):
        if not path.is_file():
            raise FileNotFoundError(f"required Phase 32 payload file is missing: {path}")
    forbidden = (data / "val.npz", data / "val_meta.json")
    if any(path.exists() for path in forbidden):
        raise ValueError("Phase 32 payload must not contain protected-final arrays")
    for subject in FINAL_SUBJECTS:
        if any((data / "streams").glob(f"{subject}_*.npz")):
            raise ValueError(f"Phase 32 payload contains protected-final stream {subject}")

    index = _load_json(data / "sequence_index.json")
    protocol = clean_protocol_contract(index)
    if protocol["checkpoint_role"] != "calibration":
        raise ValueError("Phase 32 protocol must checkpoint on calibration subjects")
    config = _load_json(data / "phase16_config.json")
    if config.get("window") != 45 or config.get("stride") != 15:
        raise ValueError("Phase 32 payload must use the registered 45/15 causal grid")

    manifest = _load_json(data / "payload_manifest.json")
    if manifest.get("artifact_version") != 1:
        raise ValueError("unsupported Phase 32 payload manifest")
    if manifest.get("protected_final_arrays_included") is not False:
        raise ValueError("payload manifest does not seal protected-final arrays")
    if verify_hashes:
        for record in manifest.get("files", []):
            path = (data / record["path"]).resolve()
            if data.resolve() not in path.parents or not path.is_file():
                raise ValueError(f"invalid payload manifest path: {record['path']}")
            if path.stat().st_size != int(record["bytes"]):
                raise ValueError(f"payload size drifted: {record['path']}")
            if sha256_file(path) != record["sha256"]:
                raise ValueError(f"payload hash drifted: {record['path']}")
    return protocol


def _safe_extract(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as handle:
        members = handle.getmembers()
        for member in members:
            member_path = (destination / member.name).resolve()
            if destination != member_path and destination not in member_path.parents:
                raise ValueError(f"payload member escapes scratch root: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"payload must not contain links: {member.name}")
        handle.extractall(destination, members=members)


def extract_payload(paths: dict[str, Path]) -> None:
    data = paths["data"]
    if data.exists():
        raise FileExistsError(f"refusing to overwrite existing data directory: {data}")
    if not paths["payload"].is_file():
        raise FileNotFoundError(paths["payload"])
    scratch_root = data.parents[1]
    scratch_root.mkdir(parents=True, exist_ok=True)
    _safe_extract(paths["payload"], scratch_root)
    validate_payload(data)
    print(f"extracted and verified {data}")


def preflight(paths: dict[str, Path], *, allow_no_cuda: bool = False) -> dict:
    validate_payload(paths["data"])
    if not paths["repo"].is_dir():
        raise FileNotFoundError(f"repository directory is missing: {paths['repo']}")
    if not torch.cuda.is_available() and not allow_no_cuda:
        raise RuntimeError("CUDA is unavailable; do not start the registered HPC run")
    environment = capture_run_environment()
    environment.update(
        {
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_devices": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
            "cuda_device_capabilities": [
                list(torch.cuda.get_device_capability(index))
                for index in range(torch.cuda.device_count())
            ],
            "cuda_arch_list": torch.cuda.get_arch_list()
            if torch.cuda.is_available()
            else [],
            "torch_cuda_runtime": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "nvidia_driver_version": _nvidia_driver_version(),
            "phase32_data": str(paths["data"]),
            "phase32_results": str(paths["results"]),
            "protected_final_arrays_present": False,
        }
    )
    paths["project"].mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths["project"] / "environment_preflight.json", environment)
    print(json.dumps(environment, indent=2))
    return environment


def _endpoint_complete(run: Path, epochs: int = EPOCHS) -> bool:
    required = (run / "config.json", run / "history.json", run / "best.pt", run / "last.pt")
    if not all(path.is_file() for path in required):
        return False
    config = _load_json(run / "config.json")
    history = _load_json(run / "history.json")
    return config.get("epochs") == epochs and len(history) == epochs


def _temporal_complete(run: Path, epochs: int = EPOCHS) -> bool:
    required = (run / "config.json", run / "history.json", run / "best.pt", run / "last.pt")
    if not all(path.is_file() for path in required):
        return False
    config = _load_json(run / "config.json")
    history = _load_json(run / "history.json")
    return config.get("epochs") == epochs and len(history) == epochs


def _run_pipeline(
    paths: dict[str, Path],
    seed: int,
) -> None:
    if seed not in SEEDS:
        raise ValueError(f"Phase 32 seed must be one of {SEEDS}")
    preflight(paths)
    python = sys.executable
    epochs = EPOCHS
    result_group = "phase32"
    root = paths["results"] / result_group / f"s{seed}"
    endpoint = root / "endpoint"
    embeddings = paths["generated"] / f"{result_group}_embeddings_s{seed}"
    temporal = root / "temporal"
    selection = root / "selection"
    root.mkdir(parents=True, exist_ok=True)
    paths["generated"].mkdir(parents=True, exist_ok=True)

    endpoint_args = [
        python,
        "-m",
        "har.train",
        "--data",
        str(paths["data"]),
        "--out",
        str(endpoint),
        "--epochs",
        str(epochs),
        "--seed",
        str(seed),
        "--save-state",
        "--clean-development-protocol",
    ]
    if not _endpoint_complete(endpoint, epochs):
        state = endpoint / "train_state.pt"
        if state.is_file():
            endpoint_args.extend(("--resume-state", str(state)))
        _run(endpoint_args, paths["repo"])
    else:
        print(f"endpoint seed {seed} already complete")

    embedding_required = (
        embeddings / "train.npz",
        embeddings / "embedding_config.json",
        embeddings / "sequence_index.json",
    )
    if not all(path.is_file() for path in embedding_required):
        if embeddings.exists() and any(embeddings.iterdir()):
            raise RuntimeError(f"incomplete embedding directory requires inspection: {embeddings}")
        _run(
            [
                python,
                "scripts/phase16_embed_updates.py",
                "--data",
                str(paths["data"]),
                "--run",
                str(endpoint),
                "--out",
                str(embeddings),
                "--update-stride",
                "15",
                "--clean-development-protocol",
            ],
            paths["repo"],
        )
    else:
        print(f"embeddings seed {seed} already complete")

    if not _temporal_complete(temporal, epochs):
        if temporal.exists() and any(temporal.iterdir()):
            raise RuntimeError(f"incomplete temporal run requires inspection: {temporal}")
        _run(
            [
                python,
                "scripts/phase16_train_tcn.py",
                "--data",
                str(embeddings),
                "--out",
                str(temporal),
                "--seed",
                str(seed),
                "--epochs",
                str(epochs),
                "--clean-development-protocol",
            ],
            paths["repo"],
        )
    else:
        print(f"temporal seed {seed} already complete")

    report = selection / "stream_report.json"
    prediction = selection / "stream_predictions.npz"
    audit_path = selection / "stream_audit.json"
    receipt_path = selection / "selection_evaluation_receipt.json"
    claim_path = root / "selection_evaluation_claim.json"
    if receipt_path.is_file():
        if not all(path.is_file() for path in (report, prediction, audit_path)):
            raise RuntimeError(f"selection receipt exists but artifacts are incomplete: {selection}")
        print(f"selection seed {seed} already complete")
        return
    if claim_path.exists():
        raise RuntimeError(
            f"selection claim already exists without a receipt; inspect before retrying: {claim_path}"
        )
    selection.mkdir(parents=True, exist_ok=True)
    _atomic_claim(
        claim_path,
        {
            "artifact_version": 1,
            "experiment": "phase32_clean_streaming_baseline",
            "seed": seed,
            "status": "claimed",
            "endpoint_config_sha256": sha256_file(endpoint / "config.json"),
            "temporal_config_sha256": sha256_file(temporal / "config.json"),
        },
    )
    _run(
        [
            python,
            "scripts/phase16_eval_tcn.py",
            "--data",
            str(embeddings),
            "--run",
            str(temporal),
            "--out",
            str(selection),
            "--split",
            "selection",
        ],
        paths["repo"],
    )
    audit = audit_stream_predictions(
        prediction,
        report,
        embeddings / "sequence_index.json",
        paths["data"],
        bootstrap_samples=2000,
        seed=seed,
        bootstrap_unit="subject",
    )
    atomic_write_json(audit_path, audit)
    write_receipt_once(
        receipt_path,
        paths["project"],
        (claim_path, report, prediction, audit_path),
        details={
            "experiment": "phase32_clean_streaming_baseline",
            "seed": seed,
            "selection_inference_count": 1,
            "protected_final_opened": False,
        },
    )
    print(f"completed Phase 32 seed {seed}")


def run_seed(paths: dict[str, Path], seed: int) -> None:
    _run_pipeline(paths, seed)


def run_gate(paths: dict[str, Path]) -> dict:
    roots = [paths["results"] / "phase32" / f"s{seed}" for seed in SEEDS]
    for root in roots:
        receipt = root / "selection" / "selection_evaluation_receipt.json"
        if not receipt.is_file():
            raise FileNotFoundError(f"Phase 32 seed is incomplete: {receipt}")
    gate = paths["results"] / "phase32" / "gate.json"
    _run(
        [
            sys.executable,
            "scripts/check_phase32_gate.py",
            "--seed-roots",
            *(str(root) for root in roots),
            "--out",
            str(gate),
        ],
        paths["repo"],
    )
    result = _load_json(gate)
    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("extract-data", "preflight", "run-seed", "run-gate"),
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--home-root", type=Path, default=DEFAULT_HOME_ROOT)
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
    parser.add_argument("--allow-no-cuda", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = default_paths(args.home_root.resolve(), args.scratch_root.resolve())
    if args.command == "extract-data":
        extract_payload(paths)
    elif args.command == "preflight":
        preflight(paths, allow_no_cuda=args.allow_no_cuda)
    elif args.command == "run-seed":
        if args.seed is None:
            raise SystemExit(f"{args.command} requires --seed 0, 1, or 2")
        run_seed(paths, args.seed)
    else:
        run_gate(paths)


if __name__ == "__main__":
    main()
