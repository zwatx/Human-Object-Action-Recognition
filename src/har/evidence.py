"""Small, phase-agnostic helpers for reproducible experiment evidence."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


ARTIFACT_VERSION = 1
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class EvidenceError(ValueError):
    """An evidence path, digest, claim, or receipt violated its contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: Any) -> None:
    """Write JSON beside its destination and replace it atomically."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def confined_path(
    root: Path,
    value: str | Path,
    *,
    must_exist: bool = True,
    kind: str | None = None,
) -> Path:
    """Resolve a repository-relative path without allowing root escape."""

    root = Path(root).resolve()
    relative = Path(value)
    if not str(relative) or relative.is_absolute():
        raise EvidenceError(f"evidence path must be repository-relative: {value!r}")
    resolved = (root / relative).resolve()
    if resolved == root or root not in resolved.parents:
        raise EvidenceError(f"evidence path escapes repository root: {value!r}")
    if must_exist and not resolved.exists():
        raise EvidenceError(f"required evidence path is missing: {value}")
    if kind == "file" and must_exist and not resolved.is_file():
        raise EvidenceError(f"required evidence path is not a file: {value}")
    if kind == "directory" and must_exist and not resolved.is_dir():
        raise EvidenceError(f"required evidence path is not a directory: {value}")
    return resolved


def artifact_record(root: Path, path: Path) -> dict[str, str]:
    """Return a confined, portable path and its SHA-256 digest."""

    root = Path(root).resolve()
    path = Path(path).resolve()
    try:
        relative = path.relative_to(root)
    except ValueError as exc:
        raise EvidenceError(f"artifact is outside repository root: {path}") from exc
    confined_path(root, relative, kind="file")
    return {"path": relative.as_posix(), "sha256": sha256_file(path)}


def validate_artifact_records(
    root: Path, records: Sequence[Mapping[str, Any]]
) -> list[Path]:
    """Validate confined artifact paths and fail specifically on byte drift."""

    validated = []
    seen = set()
    for record in records:
        if set(record) != {"path", "sha256"}:
            raise EvidenceError("artifact record fields must be path and sha256")
        path_value = record["path"]
        digest = record["sha256"]
        if not isinstance(path_value, str) or not isinstance(digest, str):
            raise EvidenceError("artifact path and sha256 must be strings")
        if not SHA256_PATTERN.fullmatch(digest):
            raise EvidenceError(f"invalid SHA-256 for {path_value}")
        path = confined_path(root, path_value, kind="file")
        if path in seen:
            raise EvidenceError(f"duplicate artifact record: {path_value}")
        seen.add(path)
        actual = sha256_file(path)
        if actual != digest:
            raise EvidenceError(
                f"artifact drift for {path_value}: expected {digest}, got {actual}"
            )
        validated.append(path)
    return validated


def write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    """Atomically create one immutable claim or receipt without overwriting."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.claim.tmp"
    )
    try:
        with temporary.open("x") as handle:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise EvidenceError(f"one-shot evidence already exists: {path}") from exc
    finally:
        temporary.unlink(missing_ok=True)


def write_receipt_once(
    path: Path,
    root: Path,
    artifacts: Sequence[Path],
    *,
    details: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind a one-shot receipt to the exact bytes of its output artifacts."""

    receipt = {
        "artifact_version": ARTIFACT_VERSION,
        "artifacts": [artifact_record(root, artifact) for artifact in artifacts],
        "details": dict(details or {}),
    }
    write_once_json(path, receipt)
    return receipt


def validate_receipt(root: Path, receipt: Mapping[str, Any]) -> list[Path]:
    if receipt.get("artifact_version") != ARTIFACT_VERSION:
        raise EvidenceError("receipt artifact version drifted")
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise EvidenceError("receipt must contain at least one artifact")
    if not isinstance(receipt.get("details"), dict):
        raise EvidenceError("receipt details must be an object")
    return validate_artifact_records(root, artifacts)


def capture_run_environment() -> dict[str, Any]:
    """Capture stable runtime facts without recording secrets or local paths."""

    selected_environment = {
        key: os.environ[key]
        for key in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG")
        if key in os.environ
    }
    return {
        "artifact_version": ARTIFACT_VERSION,
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.system(),
        "platform_release": platform.release(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_mps_available": bool(torch.backends.mps.is_available()),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "byteorder": sys.byteorder,
        "selected_environment": selected_environment,
    }
