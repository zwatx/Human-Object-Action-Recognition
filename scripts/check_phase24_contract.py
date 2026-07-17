#!/usr/bin/env python3
"""Portable checker for the frozen Phase 24 structured-label contract."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from har.structured_contract import CONTRACT_ID, validate_contract


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_manifest(root: Path, manifest: object, contract_path: Path) -> dict:
    expected_keys = {
        "artifact_version",
        "phase",
        "status",
        "decision",
        "contract",
        "counts",
        "protocol",
    }
    if not isinstance(manifest, dict) or set(manifest) != expected_keys:
        raise ValueError("Phase 24 manifest schema drifted")
    if manifest["artifact_version"] != 1 or manifest["phase"] != 24:
        raise ValueError("Phase 24 manifest version drifted")
    if (
        manifest["status"] != "complete_contract_frozen"
        or manifest["decision"] != "open_r6_progress_baselines"
    ):
        raise ValueError("Phase 24 decision drifted")
    record = manifest["contract"]
    if not isinstance(record, dict) or set(record) != {"path", "sha256"}:
        raise ValueError("Phase 24 contract record drifted")
    expected_path = contract_path.resolve().relative_to(root.resolve()).as_posix()
    if record["path"] != expected_path or record["sha256"] != sha256_file(contract_path):
        raise ValueError("Phase 24 contract bytes drifted")

    contract = json.loads(contract_path.read_text())
    validate_contract(contract)
    if contract["contract_id"] != CONTRACT_ID:
        raise ValueError("Phase 24 contract id drifted")
    if manifest["counts"] != contract["source_facts"]:
        raise ValueError("Phase 24 source counts drifted")
    if manifest["protocol"] != contract["scope"]:
        raise ValueError("Phase 24 protocol scope drifted")
    return {
        "fine_labels": len(contract["fine_labels"]),
        "ambiguous_meta_mappings": sum(
            row["meta_mapping"] == "ambiguous" for row in contract["fine_labels"]
        ),
        "learned_tuple_classes": len(
            contract["evaluation"]["learned_tuple_class_ids"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path(__file__).resolve().parents[1])
    parser.add_argument("--contract", default="docs/inhard_structured_contract_v1.json")
    parser.add_argument("--manifest", default="docs/phase24_results_manifest.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    contract_path = root / args.contract
    manifest = json.loads((root / args.manifest).read_text())
    result = validate_manifest(root, manifest, contract_path)
    print(json.dumps(result, indent=2))
    print("PASS: Phase 24 structured-label contract is portable and frozen")


if __name__ == "__main__":
    main()
