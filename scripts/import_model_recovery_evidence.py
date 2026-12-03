#!/usr/bin/env python3
"""Bind the completed true-S3 and Dellbox negatives into one local ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

ARTIFACT_VERSION = 1
ARCHIVE_ROOT = "s3_output"
CALIBRATION_SUBJECTS = ("P13", "P14")
FORBIDDEN_SUBJECTS = {"P02", "P05", "P06", "P07", "P15", "P16"}
ALLOWED_DEVELOPMENT_SUBJECTS = {
    "P01",
    "P03",
    "P04",
    "P08",
    "P09",
    "P10",
    "P11",
    "P12",
    "P13",
    "P14",
}
EXPECTED_DENSE_MATRIX = {
    "endpoint": 2,
    "embedding": 2,
    "temporal": 12,
    "calibration": 12,
}
EXPECTED_DENSE_RECIPES = {
    (stride, target_weight, consistency_weight)
    for stride in (5, 10)
    for target_weight in (1.0, 1.5, 2.0)
    for consistency_weight in (0.0, 0.1)
}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ALLOWED_TOP_LEVEL = {
    "baseline_gate.json",
    "campaign_summary.json",
    "events.log",
    "launch_receipt.json",
    "recovery_receipt.json",
}
ALLOWED_MEMBER_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"cache/(?:endpoint|temporal)_seed_[012]\.npz",
        r"calibration/seed_[012]\.json",
        r"calibration/detail_seed_[012]/stream_(?:predictions\.npz|report\.json)",
        r"endpoint/seed_[012]/(?:best\.pt|config\.json|endpoint_complete\.json|history\.json|last\.pt|train\.log|train_state\.pt)",
        r"freezes/seed_[012]\.json",
        r"prepared/(?:calibration|screen)\.npz",
        r"prepared/contract\.json",
        r"prepared/source_data/(?:classes|parents|sequence_index|verb_groups)\.json",
        r"prepared/source_data/streams/P\d{2}_R\d{2}\.npz",
        r"prepared/training/(?:classes|parents)\.json",
        r"prepared/training/(?:train|val)\.npz",
        r"temporal/seed_[012]/(?:best\.pt|complete\.json|config\.json|history\.json|last\.pt|s3_temporal_complete\.json|train\.log|train_state\.pt)",
        r"temporal_input/seed_[012]/(?:calibration\.npz|classes\.json|embedding_config\.json|screen\.npz|sequence_index\.json|train\.npz|val\.npz)",
    )
)
REQUIRED_ARCHIVE_MEMBERS = {
    "baseline_gate.json",
    "campaign_summary.json",
    "launch_receipt.json",
    "recovery_receipt.json",
    "prepared/contract.json",
    "prepared/source_data/classes.json",
    "prepared/source_data/sequence_index.json",
    *{f"calibration/seed_{seed}.json" for seed in range(3)},
    *{f"freezes/seed_{seed}.json" for seed in range(3)},
}


class RecoveryImportError(ValueError):
    """A recovery artifact violated the registered evidence contract."""


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_json_bytes(value: bytes, label: str) -> dict:
    try:
        result = json.loads(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryImportError(f"invalid JSON artifact: {label}") from exc
    if not isinstance(result, dict):
        raise RecoveryImportError(f"JSON artifact must contain an object: {label}")
    return result


def _load_json_file(path: Path) -> dict:
    try:
        return _load_json_bytes(path.read_bytes(), str(path))
    except OSError as exc:
        raise RecoveryImportError(f"cannot read evidence artifact: {path}") from exc


def _safe_archive_member(info: zipfile.ZipInfo) -> str:
    path = PurePosixPath(info.filename)
    if (
        path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or path.parts[0] != ARCHIVE_ROOT
    ):
        raise RecoveryImportError(f"archive member is unsafe: {info.filename}")
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise RecoveryImportError(f"archive link is not allowed: {info.filename}")
    if info.is_dir():
        raise RecoveryImportError(f"directory entries are not expected: {info.filename}")
    relative = PurePosixPath(*path.parts[1:]).as_posix()
    if relative not in ALLOWED_TOP_LEVEL and not any(
        pattern.fullmatch(relative) for pattern in ALLOWED_MEMBER_PATTERNS
    ):
        raise RecoveryImportError(f"unexpected archive member: {info.filename}")
    return relative


def _archive_inventory(
    archive: zipfile.ZipFile,
    *,
    max_members: int,
    max_uncompressed_bytes: int,
) -> dict[str, dict[str, int | str]]:
    infos = archive.infolist()
    if len(infos) > max_members:
        raise RecoveryImportError("archive member count exceeds the configured limit")
    total = sum(int(info.file_size) for info in infos)
    if total > max_uncompressed_bytes:
        raise RecoveryImportError("archive exceeds the configured size limit")

    inventory: dict[str, dict[str, int | str]] = {}
    for info in infos:
        relative = _safe_archive_member(info)
        if relative in inventory:
            raise RecoveryImportError(f"archive member is duplicated: {info.filename}")
        digest = hashlib.sha256()
        observed = 0
        try:
            with archive.open(info) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    observed += len(chunk)
                    digest.update(chunk)
        except (OSError, RuntimeError, zipfile.BadZipFile) as exc:
            raise RecoveryImportError(
                f"archive member failed integrity validation: {info.filename}"
            ) from exc
        if observed != info.file_size:
            raise RecoveryImportError(f"archive member size drifted: {info.filename}")
        inventory[relative] = {
            "bytes": observed,
            "sha256": digest.hexdigest(),
        }

    missing = sorted(REQUIRED_ARCHIVE_MEMBERS - set(inventory))
    if missing:
        raise RecoveryImportError(f"archive is missing required members: {missing}")
    return inventory


def _read_archive_json(archive: zipfile.ZipFile, relative: str) -> tuple[dict, bytes]:
    name = f"{ARCHIVE_ROOT}/{relative}"
    try:
        value = archive.read(name)
    except KeyError as exc:
        raise RecoveryImportError(f"archive is missing required JSON: {name}") from exc
    if len(value) > 16 * 1024 * 1024:
        raise RecoveryImportError(f"JSON artifact exceeds the size limit: {name}")
    return _load_json_bytes(value, name), value


def _validate_prepared_contract(
    archive: zipfile.ZipFile,
    contract: dict,
    inventory: dict[str, dict[str, int | str]],
) -> None:
    if (
        contract.get("artifact_version") != ARTIFACT_VERSION
        or contract.get("protocol_id") != "inhard_true_s3_fit_internal_v1"
        or contract.get("lane") != "true_s3_joint_bone_velocity"
        or contract.get("seeds") != [0, 1, 2]
        or contract.get("stride_frames") != 15
        or contract.get("checkpoint_is_fit_internal") is not True
        or contract.get("calibration_used_for_training_or_selection") is not False
        or set(contract.get("forbidden_subjects", [])) != FORBIDDEN_SUBJECTS
    ):
        raise RecoveryImportError("true-S3 prepared contract drifted")

    role_recordings = [
        *contract.get("fit_recordings", []),
        *contract.get("checkpoint_recordings", []),
        *contract.get("calibration_recordings", []),
    ]
    role_subjects = {str(recording)[:3] for recording in role_recordings}
    if (
        not role_recordings
        or not role_subjects <= ALLOWED_DEVELOPMENT_SUBJECTS
        or role_subjects & FORBIDDEN_SUBJECTS
        or contract.get("calibration_recordings")
        != ["P13_R02", "P14_R01", "P14_R02"]
    ):
        raise RecoveryImportError("true-S3 subject isolation drifted")

    receipts = contract.get("receipts")
    if not isinstance(receipts, dict) or not receipts:
        raise RecoveryImportError("true-S3 prepared receipts are missing")
    for relative, record in receipts.items():
        if (
            not isinstance(relative, str)
            or not isinstance(record, dict)
            or set(record) != {"sha256", "size"}
            or not SHA256_RE.fullmatch(str(record.get("sha256", "")))
        ):
            raise RecoveryImportError("true-S3 prepared receipt is invalid")
        archive_relative = f"prepared/{relative}"
        observed = inventory.get(archive_relative)
        if (
            observed is None
            or observed["bytes"] != record["size"]
            or observed["sha256"] != record["sha256"]
        ):
            raise RecoveryImportError(
                f"true-S3 prepared artifact drifted: {archive_relative}"
            )

    index, _ = _read_archive_json(
        archive, "prepared/source_data/sequence_index.json"
    )
    if index.get("protected_final_redacted") is not True:
        raise RecoveryImportError("true-S3 source index is not protected-final redacted")
    subjects = {
        str(sequence["recording"])[:3]
        for sequences in index.get("splits", {}).values()
        for sequence in sequences
    }
    if not subjects or not subjects <= ALLOWED_DEVELOPMENT_SUBJECTS:
        raise RecoveryImportError("true-S3 source index contains forbidden subjects")


def _validate_dellbox(
    leaderboard_path: Path,
    preflight_path: Path,
) -> dict:
    leaderboard = _load_json_file(leaderboard_path)
    preflight = _load_json_file(preflight_path)
    if (
        preflight.get("artifact_version") != ARTIFACT_VERSION
        or preflight.get("kind") != "har_seed0_calibration_preflight"
        or preflight.get("seed") != 0
        or preflight.get("non_promotable") is not True
        or preflight.get("subject_isolation_scan") is not True
        or preflight.get("matrix_counts") != EXPECTED_DENSE_MATRIX
        or set(preflight.get("allowed_subjects", []))
        != ALLOWED_DEVELOPMENT_SUBJECTS
    ):
        raise RecoveryImportError("Dellbox preflight contract drifted")

    arms = leaderboard.get("arms")
    if (
        leaderboard.get("artifact_version") != ARTIFACT_VERSION
        or leaderboard.get("kind") != "har_seed0_diagnostic_leaderboard"
        or leaderboard.get("seed") != 0
        or leaderboard.get("non_promotable") is not True
        or leaderboard.get("decision")
        != "diagnostic_only_no_promotion_authority"
        or leaderboard.get("later_seed_candidates") != []
        or not isinstance(arms, list)
        or len(arms) != 12
    ):
        raise RecoveryImportError("Dellbox leaderboard contract drifted")

    recipes = {
        (
            int(arm["recipe"]["stride"]),
            float(arm["recipe"]["target_weight"]),
            float(arm["recipe"]["consistency_weight"]),
        )
        for arm in arms
    }
    if recipes != EXPECTED_DENSE_RECIPES:
        raise RecoveryImportError("Dellbox diagnostic matrix is incomplete")
    if any(arm.get("guardrails", {}).get("passed") is not False for arm in arms):
        raise RecoveryImportError("Dellbox leaderboard does not represent 12 failures")

    best = max(arms, key=lambda arm: float(arm["metrics"]["target_macro_f1"]))
    return {
        "leaderboard": {
            "path": leaderboard_path.as_posix(),
            "bytes": leaderboard_path.stat().st_size,
            "sha256": sha256_file(leaderboard_path),
        },
        "preflight": {
            "path": preflight_path.as_posix(),
            "bytes": preflight_path.stat().st_size,
            "sha256": sha256_file(preflight_path),
        },
        "decision": leaderboard["decision"],
        "non_promotable": True,
        "seed": 0,
        "arm_count": len(arms),
        "all_arms_failed": True,
        "best_arm": best,
        "protected_final_opened": False,
    }


def _copy_archive_member(
    archive: zipfile.ZipFile,
    relative: str,
    destination: Path,
) -> None:
    target = destination / "source_artifacts" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(f"{ARCHIVE_ROOT}/{relative}") as source, target.open("xb") as out:
        shutil.copyfileobj(source, out, length=1024 * 1024)


def import_evidence(
    archive_path: Path,
    reference_root: Path,
    dellbox_leaderboard: Path,
    dellbox_preflight: Path,
    output_root: Path,
    *,
    max_members: int = 200,
    max_uncompressed_gb: float = 2.0,
) -> dict:
    archive_path = Path(archive_path)
    reference_root = Path(reference_root)
    output_root = Path(output_root)
    true_s3_output = output_root / "true_s3"
    ledger_path = output_root / "evidence_ledger.json"
    if not archive_path.is_file():
        raise RecoveryImportError(f"true-S3 archive is missing: {archive_path}")
    if true_s3_output.exists() or ledger_path.exists():
        raise RecoveryImportError("model-recovery evidence has already been imported")
    if not output_root.is_dir():
        raise RecoveryImportError(f"output root is missing: {output_root}")

    dellbox = _validate_dellbox(
        Path(dellbox_leaderboard), Path(dellbox_preflight)
    )
    staging = Path(
        tempfile.mkdtemp(prefix=".true-s3-import-", dir=output_root)
    )
    try:
        with zipfile.ZipFile(archive_path) as archive:
            inventory = _archive_inventory(
                archive,
                max_members=max_members,
                max_uncompressed_bytes=int(max_uncompressed_gb * 1024**3),
            )
            summary, summary_bytes = _read_archive_json(
                archive, "campaign_summary.json"
            )
            receipt, _ = _read_archive_json(archive, "recovery_receipt.json")
            recorded_gate, gate_bytes = _read_archive_json(
                archive, "baseline_gate.json"
            )
            launch, _ = _read_archive_json(archive, "launch_receipt.json")
            contract, _ = _read_archive_json(archive, "prepared/contract.json")

            if (
                summary.get("artifact_version") != ARTIFACT_VERSION
                or summary.get("kind") != "true_s3_campaign_summary"
                or summary.get("complete") is not True
                or summary.get("status") != "s3_baseline_not_eligible"
                or summary.get("protected_final_opened") is not False
                or summary.get("fusion_summary_sha256") is not None
                or summary.get("baseline_gate_sha256") != sha256_bytes(gate_bytes)
            ):
                raise RecoveryImportError("true-S3 campaign summary drifted")
            if (
                receipt.get("artifact_version") != ARTIFACT_VERSION
                or receipt.get("status") != "complete"
                or receipt.get("campaign_summary_sha256")
                != sha256_bytes(summary_bytes)
            ):
                raise RecoveryImportError("true-S3 recovery receipt drifted")
            if (
                launch.get("artifact_version") != ARTIFACT_VERSION
                or launch.get("status") != "passed"
                or launch.get("protected_final_evaluations") != 0
            ):
                raise RecoveryImportError("true-S3 launch receipt drifted")
            if (
                recorded_gate.get("artifact_version") != ARTIFACT_VERSION
                or recorded_gate.get("kind") != "true_s3_dense_reference_gate"
                or recorded_gate.get("eligible_all_seeds") is not False
                or recorded_gate.get("protected_final_opened") is not False
                or [row.get("seed") for row in recorded_gate.get("seeds", [])]
                != [0, 1, 2]
                or any(
                    row.get("eligible") is not False
                    for row in recorded_gate.get("seeds", [])
                )
            ):
                raise RecoveryImportError("true-S3 baseline gate drifted")

            _validate_prepared_contract(archive, contract, inventory)

            selected = {
                "baseline_gate.json",
                "campaign_summary.json",
                "launch_receipt.json",
                "recovery_receipt.json",
                "prepared/contract.json",
                "prepared/source_data/classes.json",
                "prepared/source_data/sequence_index.json",
                *{
                    relative
                    for relative in inventory
                    if re.fullmatch(
                        r"prepared/source_data/streams/P\d{2}_R\d{2}\.npz",
                        relative,
                    )
                },
                *{f"calibration/seed_{seed}.json" for seed in range(3)},
                *{
                    f"calibration/detail_seed_{seed}/stream_report.json"
                    for seed in range(3)
                },
                *{f"freezes/seed_{seed}.json" for seed in range(3)},
            }
            for relative in sorted(selected):
                _copy_archive_member(archive, relative, staging)

        reference_output = staging / "reference"
        reference_output.mkdir()
        for row in recorded_gate["seeds"]:
            seed = int(row["seed"])
            source = reference_root / f"seed{seed}.json"
            if (
                not source.is_file()
                or sha256_file(source) != row["reference_sha256"]
            ):
                raise RecoveryImportError(
                    f"dense reference report does not match seed {seed}"
                )
            shutil.copy2(source, reference_output / source.name)

        recomputed_path = staging / "recomputed_baseline_gate.json"
        from s3_campaign import baseline_gate

        recomputed = baseline_gate(
            staging / "source_artifacts" / "calibration",
            reference_output,
            staging / "source_artifacts" / "freezes",
            recomputed_path,
        )
        if recomputed != recorded_gate:
            raise RecoveryImportError("recomputed true-S3 gate does not match archive")

        archive_record = {
            "name": archive_path.name,
            "bytes": archive_path.stat().st_size,
            "sha256": sha256_file(archive_path),
            "members": [
                {"path": f"{ARCHIVE_ROOT}/{relative}", **inventory[relative]}
                for relative in sorted(inventory)
            ],
            "member_count": len(inventory),
            "uncompressed_bytes": sum(
                int(record["bytes"]) for record in inventory.values()
            ),
        }
        import_receipt = {
            "artifact_version": ARTIFACT_VERSION,
            "kind": "har_true_s3_recovery_import",
            "source_archive": archive_record,
            "campaign_status": summary["status"],
            "baseline_gate_recomputed": True,
            "eligible_seed_count": 0,
            "protected_final_opened": False,
            "protected_final_redacted": True,
            "selected_artifacts": [
                {
                    "path": f"source_artifacts/{relative}",
                    **inventory[relative],
                }
                for relative in sorted(selected)
            ],
            "reference_reports": [
                {
                    "path": f"reference/seed{seed}.json",
                    "sha256": sha256_file(reference_output / f"seed{seed}.json"),
                }
                for seed in range(3)
            ],
            "recomputed_gate_sha256": sha256_file(recomputed_path),
        }
        _atomic_write_json(staging / "import_receipt.json", import_receipt)
        staging.rename(true_s3_output)

        checks = {
            "true_s3_archive_inventory_bound": True,
            "true_s3_baseline_gate_recomputed": True,
            "true_s3_all_three_seeds_ineligible": True,
            "dellbox_preflight_bound": True,
            "dellbox_all_twelve_arms_failed": True,
            "protected_final_remained_closed": True,
        }
        ledger = {
            "artifact_version": ARTIFACT_VERSION,
            "kind": "har_model_recovery_evidence_ledger",
            "g0": {
                "checks": checks,
                "passed": all(checks.values()),
                "next_gate": "g1_window_purity",
            },
            "true_s3": {
                "import_receipt": "docs/model_recovery/true_s3/import_receipt.json",
                "campaign_status": summary["status"],
                "eligible_seed_count": 0,
                "seed_results": recorded_gate["seeds"],
                "protected_final_opened": False,
            },
            "dellbox_dense_diagnostic": dellbox,
            "scientific_decision": (
                "Current 45-frame skeleton development is closed. "
                "Only the registered label-only G1 window check may authorize "
                "one window-30, stride-5 seed."
            ),
            "protected_final_opened": False,
        }
        _atomic_write_json(ledger_path, ledger)
        return ledger
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-archive", type=Path, required=True)
    parser.add_argument("--s3-reference-root", type=Path, required=True)
    parser.add_argument("--dellbox-leaderboard", type=Path, required=True)
    parser.add_argument("--dellbox-preflight", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-members", type=int, default=200)
    parser.add_argument("--max-uncompressed-gb", type=float, default=2.0)
    args = parser.parse_args()
    result = import_evidence(
        args.s3_archive,
        args.s3_reference_root,
        args.dellbox_leaderboard,
        args.dellbox_preflight,
        args.out,
        max_members=args.max_members,
        max_uncompressed_gb=args.max_uncompressed_gb,
    )
    print(json.dumps(result["g0"], indent=2, sort_keys=True))
    if not result["g0"]["passed"]:
        raise SystemExit("G0 evidence gate failed")


if __name__ == "__main__":
    main()
