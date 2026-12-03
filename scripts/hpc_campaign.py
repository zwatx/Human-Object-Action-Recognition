#!/usr/bin/env python3
"""Run the resumable HAR Blackwell campaign without reopening closed subjects."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch


ARTIFACT_VERSION = 1
STRIDES = (10, 5)
TARGET_WEIGHTS = (1.0, 1.5, 2.0)
CONSISTENCY_WEIGHTS = (0.0, 0.1)
SEEDS = (0, 1, 2)
TARGET_CLASS_IDS = (2, 3, 8, 9)
CALIBRATION_SUBJECTS = ("P13", "P14")
WINNER_ONLY_SUBJECTS = ("P15", "P16")
CLOSED_SUBJECTS = ("P02", "P05", "P06", "P07")
EXPECTED_ENDPOINT_RUNS = 6
EXPECTED_TEMPORAL_RUNS = 36
DEFAULT_HOME_ROOT = Path("/lustre/nvwulf/home/fangao/zach")
DEFAULT_SCRATCH_ROOT = Path("/lustre/nvwulf/scratch/fangao")
METRIC_KEYS = (
    "frame_accuracy",
    "frame_macro_f1",
    "f1_50",
    "edit_score",
    "background_false_positive_rate",
    "short_action_recall",
    "target_macro_f1",
)


class CampaignError(ValueError):
    """The campaign state or evidence violated its registered contract."""


@dataclass(frozen=True, order=True)
class Recipe:
    stride: int
    target_weight: float
    consistency_weight: float

    @property
    def key(self) -> str:
        return (
            f"stride{self.stride}_target{self.target_weight:g}_"
            f"consistency{self.consistency_weight:g}"
        )


@dataclass(frozen=True, order=True)
class TemporalRun:
    recipe: Recipe
    seed: int

    @property
    def key(self) -> str:
        return f"{self.recipe.key}_seed{self.seed}"


@dataclass(frozen=True, order=True)
class EndpointRun:
    stride: int
    seed: int

    @property
    def key(self) -> str:
        return f"stride{self.stride}_seed{self.seed}"


def recipes() -> tuple[Recipe, ...]:
    return tuple(
        Recipe(stride, target_weight, consistency_weight)
        for stride in STRIDES
        for target_weight in TARGET_WEIGHTS
        for consistency_weight in CONSISTENCY_WEIGHTS
    )


def temporal_runs() -> tuple[TemporalRun, ...]:
    return tuple(TemporalRun(recipe, seed) for recipe in recipes() for seed in SEEDS)


def endpoint_runs() -> tuple[EndpointRun, ...]:
    return tuple(EndpointRun(stride, seed) for stride in STRIDES for seed in SEEDS)


def memory_updates(stride: int) -> int:
    if stride not in STRIDES:
        raise CampaignError(f"unsupported campaign stride: {stride}")
    return 180 // stride


def unsupported_cuda_capabilities(
    capabilities: Sequence[Sequence[int]], arch_list: Sequence[str]
) -> list[list[int]]:
    """Return device capabilities for which this PyTorch build has no native kernel."""
    supported = set(arch_list)
    return [
        [int(major), int(minor)]
        for major, minor in capabilities
        if f"sm_{int(major)}{int(minor)}" not in supported
    ]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise CampaignError(f"cannot read JSON evidence: {path}") from exc
    if not isinstance(value, dict):
        raise CampaignError(f"JSON evidence must be an object: {path}")
    return value


def write_once_json(path: Path, value: Mapping[str, Any]) -> None:
    """Create immutable evidence without replacing an existing file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o644)
    except FileExistsError as exc:
        raise CampaignError(f"immutable evidence already exists: {path}") from exc
    with os.fdopen(descriptor, "w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _confined(root: Path, relative: str) -> Path:
    root = Path(root).resolve()
    value = Path(relative)
    if value.is_absolute():
        raise CampaignError(f"payload path must be relative: {relative}")
    resolved = (root / value).resolve()
    if resolved == root or root not in resolved.parents:
        raise CampaignError(f"payload path escapes its root: {relative}")
    return resolved


def _subject(recording: Any) -> str:
    return str(recording)[:3]


def validate_payload(data: Path, stride: int) -> dict[str, Any]:
    data = Path(data).resolve()
    if not data.is_dir():
        raise CampaignError(f"stride-{stride} payload is missing: {data}")
    manifest_path = data / "payload_manifest.json"
    index_path = data / "sequence_index.json"
    if not manifest_path.is_file() or not index_path.is_file():
        raise CampaignError(f"stride-{stride} payload lacks its manifest or sequence index")
    manifest = load_json(manifest_path)
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise CampaignError(f"stride-{stride} payload manifest version drifted")
    records = manifest.get("files")
    if not isinstance(records, list) or not records:
        raise CampaignError(f"stride-{stride} payload manifest has no files")
    seen: set[Path] = set()
    for record in records:
        if not isinstance(record, dict) or not {"path", "sha256"} <= set(record):
            raise CampaignError(f"stride-{stride} payload has an invalid file record")
        path = _confined(data, str(record["path"]))
        if path in seen or not path.is_file():
            raise CampaignError(f"stride-{stride} payload file is missing or duplicated: {path}")
        seen.add(path)
        if "bytes" in record and path.stat().st_size != int(record["bytes"]):
            raise CampaignError(f"stride-{stride} payload size drifted: {path.name}")
        if sha256_file(path) != record["sha256"]:
            raise CampaignError(f"stride-{stride} payload hash drifted: {path.name}")
    actual_files = {path.resolve() for path in data.rglob("*") if path.is_file()}
    allowed_files = seen | {manifest_path.resolve()}
    if actual_files != allowed_files:
        extras = sorted(str(path.relative_to(data)) for path in actual_files - allowed_files)
        missing = sorted(str(path.relative_to(data)) for path in allowed_files - actual_files)
        raise CampaignError(
            f"stride-{stride} payload manifest coverage drifted; extras={extras}, missing={missing}"
        )
    index = load_json(index_path)
    if index.get("protected_final_redacted") is True and index.get("splits", {}).get("val") != []:
        raise CampaignError("redacted protected-final split must be empty")
    sequences = [
        row
        for rows in (index.get("splits") or {}).values()
        if isinstance(rows, list)
        for row in rows
        if isinstance(row, dict)
    ]
    present_closed = sorted(
        {_subject(row.get("recording")) for row in sequences} & set(CLOSED_SUBJECTS)
    )
    if present_closed:
        raise CampaignError(
            "payload contains completely closed subjects: " + ", ".join(present_closed)
        )
    config_path = next(
        (path for path in (data / "data_config.json", data / "phase16_config.json") if path.is_file()),
        None,
    )
    if config_path is None:
        raise CampaignError(f"stride-{stride} payload lacks its data configuration")
    config = load_json(config_path)
    if int(config.get("window", -1)) != 45 or int(config.get("stride", -1)) != stride:
        raise CampaignError(f"stride-{stride} payload is not the registered 45/{stride} grid")
    return {
        "root": str(data),
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "sequence_index_sha256": sha256_file(index_path),
        "subjects": sorted({_subject(row.get("recording")) for row in sequences}),
    }


def validate_dependency_lock(path: Path) -> dict[str, str]:
    """Require every exact package pin in the environment lock."""

    if not Path(path).is_file():
        raise CampaignError(f"dependency lock is missing: {path}")
    resolved: dict[str, str] = {}
    for line_number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line or line.count("==") != 1:
            raise CampaignError(f"dependency lock line {line_number} is not an exact pin")
        name, expected = (value.strip() for value in line.split("==", 1))
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise CampaignError(f"locked dependency is not installed: {name}") from exc
        if actual != expected:
            raise CampaignError(
                f"dependency version drift for {name}: expected {expected}, got {actual}"
            )
        resolved[name] = actual
    if not resolved:
        raise CampaignError("dependency lock contains no exact package pins")
    return resolved


def validate_metric_report(
    report: Mapping[str, Any], *, split: str, seed: int | None = None
) -> dict[str, Any]:
    if report.get("artifact_version") != ARTIFACT_VERSION:
        raise CampaignError("metric report version drifted")
    if report.get("split") != split:
        raise CampaignError(f"expected {split} metrics, got {report.get('split')!r}")
    if seed is not None and report.get("seed") != seed:
        raise CampaignError(f"metric report seed drifted: expected {seed}")
    opened = report.get("protected_final_opened")
    expected_opened = split in ("winner_only", "imported_selection")
    if opened is not expected_opened:
        raise CampaignError(f"{split} protected-final access claim is inconsistent")
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise CampaignError("metric report lacks metrics")
    for key in METRIC_KEYS:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CampaignError(f"metric report lacks numeric {key}")
        if not np.isfinite(value):
            raise CampaignError(f"metric report has non-finite {key}")
    per_class = metrics.get("per_class_f1")
    if not isinstance(per_class, dict) or set(per_class) != {str(v) for v in TARGET_CLASS_IDS}:
        raise CampaignError("metric report target per-class F1 contract drifted")
    by_subject = metrics.get("by_subject")
    if split == "calibration":
        if not isinstance(by_subject, dict) or set(by_subject) != set(CALIBRATION_SUBJECTS):
            raise CampaignError("calibration report must contain only P13 and P14")
        for subject in CALIBRATION_SUBJECTS:
            if set(by_subject[subject]) != {"target_macro_f1"}:
                raise CampaignError(f"{subject} calibration metric contract drifted")
    elif not isinstance(by_subject, dict) or set(by_subject) != set(WINNER_ONLY_SUBJECTS):
        raise CampaignError("winner-only report must contain only P15 and P16")
    return dict(report)


def mean_metrics(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if len(reports) != len(SEEDS):
        raise CampaignError("each recipe requires exactly three seed reports")
    metrics = [report["metrics"] for report in reports]
    subjects = (
        CALIBRATION_SUBJECTS
        if all(report.get("split") == "calibration" for report in reports)
        else WINNER_ONLY_SUBJECTS
    )
    return {
        **{key: fmean(float(row[key]) for row in metrics) for key in METRIC_KEYS},
        "per_class_f1": {
            str(class_id): fmean(float(row["per_class_f1"][str(class_id)]) for row in metrics)
            for class_id in TARGET_CLASS_IDS
        },
        "by_subject": {
            subject: {
                "target_macro_f1": fmean(
                    float(row["by_subject"][subject]["target_macro_f1"]) for row in metrics
                )
            }
            for subject in subjects
        },
    }


def promotion(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the registered winner-only promotion gate."""

    checks = {
        "global_macro_f1_plus_0_05": candidate["frame_macro_f1"]
        >= baseline["frame_macro_f1"] + 0.05 - 1e-12,
        "f1_50_plus_0_04": candidate["f1_50"] >= baseline["f1_50"] + 0.04 - 1e-12,
        "accuracy_plus_0_03": candidate["frame_accuracy"]
        >= baseline["frame_accuracy"] + 0.03 - 1e-12,
        "edit_within_minus_2": candidate["edit_score"] >= baseline["edit_score"] - 2.0 - 1e-12,
        "target_macro_f1_plus_0_03": candidate["target_macro_f1"]
        >= baseline["target_macro_f1"] + 0.03 - 1e-12,
        **{
            f"target_class_{class_id}_f1_nonnegative_delta": candidate["per_class_f1"][
                str(class_id)
            ]
            >= baseline["per_class_f1"][str(class_id)] - 1e-12
            for class_id in TARGET_CLASS_IDS
        },
        **{
            f"{subject}_target_macro_f1_nonnegative_delta": candidate["by_subject"][subject][
                "target_macro_f1"
            ]
            >= baseline["by_subject"][subject]["target_macro_f1"] - 1e-12
            for subject in WINNER_ONLY_SUBJECTS
        },
    }
    return {"passed": all(checks.values()), "checks": checks}


def eligibility(candidate: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    checks = {
        "global_macro_f1_within_minus_0_01": candidate["frame_macro_f1"]
        >= baseline["frame_macro_f1"] - 0.01 - 1e-12,
        "f1_50_nonnegative_delta": candidate["f1_50"] >= baseline["f1_50"] - 1e-12,
        "edit_within_minus_1": candidate["edit_score"] >= baseline["edit_score"] - 1.0 - 1e-12,
        "background_false_positive_rate_within_plus_0_02": candidate[
            "background_false_positive_rate"
        ]
        <= baseline["background_false_positive_rate"] + 0.02 + 1e-12,
        **{
            f"{subject}_target_macro_f1_nonnegative_delta": candidate["by_subject"][subject][
                "target_macro_f1"
            ]
            >= baseline["by_subject"][subject]["target_macro_f1"] - 1e-12
            for subject in CALIBRATION_SUBJECTS
        },
    }
    return {"passed": all(checks.values()), "checks": checks}


def rank_key(recipe: Recipe, metrics: Mapping[str, Any]) -> tuple[Any, ...]:
    """Sort best-first using the registered deterministic tie breakers."""

    return (
        -float(metrics["target_macro_f1"]),
        -float(metrics["f1_50"]),
        -float(metrics["edit_score"]),
        -recipe.stride,
        recipe.target_weight,
        recipe.consistency_weight,
        recipe.key,
    )


def screen_reports(
    baseline_reports: Sequence[Mapping[str, Any]],
    candidate_reports: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    if len(baseline_reports) != len(SEEDS):
        raise CampaignError("baseline requires exactly three seed reports")
    validated_baseline = [
        validate_metric_report(report, split="calibration", seed=seed)
        for seed, report in zip(SEEDS, baseline_reports, strict=True)
    ]
    baseline = mean_metrics(validated_baseline)
    rows = []
    for recipe in recipes():
        reports = candidate_reports.get(recipe.key)
        if reports is None:
            raise CampaignError(f"missing calibration reports for {recipe.key}")
        if len(reports) != len(SEEDS):
            raise CampaignError(f"{recipe.key} requires exactly three seed reports")
        validated = [
            validate_metric_report(report, split="calibration", seed=seed)
            for seed, report in zip(SEEDS, reports, strict=True)
        ]
        aggregate = mean_metrics(validated)
        gate = eligibility(aggregate, baseline)
        rows.append(
            {
                "recipe": asdict(recipe),
                "recipe_key": recipe.key,
                "metrics": aggregate,
                "eligibility": gate,
                "report_sha256": [canonical_sha256(report) for report in validated],
            }
        )
    eligible = [row for row in rows if row["eligibility"]["passed"]]
    eligible.sort(
        key=lambda row: rank_key(Recipe(**row["recipe"]), row["metrics"])
    )
    return {
        "artifact_version": ARTIFACT_VERSION,
        "split": "calibration",
        "protected_final_opened": False,
        "baseline": baseline,
        "arms": rows,
        "eligible_recipe_keys": [row["recipe_key"] for row in eligible],
        "winner": eligible[0] if eligible else None,
        "decision": "freeze_winner" if eligible else "stop_no_eligible_arm",
    }


def _validate_aggregate_metrics(metrics: Any, subjects: Sequence[str]) -> None:
    if not isinstance(metrics, dict):
        raise CampaignError("screen aggregate metrics are missing")
    for key in METRIC_KEYS:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise CampaignError(f"screen aggregate metric is invalid: {key}")
    per_class = metrics.get("per_class_f1")
    if not isinstance(per_class, dict) or set(per_class) != {
        str(value) for value in TARGET_CLASS_IDS
    }:
        raise CampaignError("screen target per-class metrics drifted")
    by_subject = metrics.get("by_subject")
    if not isinstance(by_subject, dict) or set(by_subject) != set(subjects):
        raise CampaignError("screen subject metrics drifted")


def validate_screen_result(value: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the calibration decision before it can authorize P15/P16."""

    if (
        value.get("artifact_version") != ARTIFACT_VERSION
        or value.get("split") != "calibration"
        or value.get("protected_final_opened") is not False
    ):
        raise CampaignError("screen identity or calibration isolation drifted")
    baseline = value.get("baseline")
    _validate_aggregate_metrics(baseline, CALIBRATION_SUBJECTS)
    arms = value.get("arms")
    if not isinstance(arms, list) or len(arms) != len(recipes()):
        raise CampaignError("screen must contain the complete 12-recipe matrix")
    expected_recipes = {recipe.key: recipe for recipe in recipes()}
    rows: dict[str, dict[str, Any]] = {}
    for arm in arms:
        if not isinstance(arm, dict):
            raise CampaignError("screen arm is not an object")
        key = arm.get("recipe_key")
        if key not in expected_recipes or key in rows:
            raise CampaignError("screen recipe set drifted")
        recipe = expected_recipes[key]
        if arm.get("recipe") != asdict(recipe):
            raise CampaignError(f"screen recipe fields drifted for {key}")
        _validate_aggregate_metrics(arm.get("metrics"), CALIBRATION_SUBJECTS)
        expected_gate = eligibility(arm["metrics"], baseline)
        if arm.get("eligibility") != expected_gate:
            raise CampaignError(f"screen eligibility drifted for {key}")
        hashes = arm.get("report_sha256")
        if (
            not isinstance(hashes, list)
            or len(hashes) != len(SEEDS)
            or any(not isinstance(item, str) or len(item) != 64 for item in hashes)
        ):
            raise CampaignError(f"screen report provenance drifted for {key}")
        rows[key] = arm
    if set(rows) != set(expected_recipes):
        raise CampaignError("screen recipe coverage drifted")
    eligible = [row for row in rows.values() if row["eligibility"]["passed"]]
    eligible.sort(
        key=lambda row: rank_key(Recipe(**row["recipe"]), row["metrics"])
    )
    expected_keys = [row["recipe_key"] for row in eligible]
    expected_winner = eligible[0] if eligible else None
    expected_decision = "freeze_winner" if eligible else "stop_no_eligible_arm"
    if (
        value.get("eligible_recipe_keys") != expected_keys
        or value.get("winner") != expected_winner
        or value.get("decision") != expected_decision
    ):
        raise CampaignError("screen winner or decision drifted")
    return dict(value)


def _artifact_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    return [
        {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in paths
    ]


def validate_job_receipt(path: Path, command: Sequence[str], outputs: Sequence[Path]) -> bool:
    if not path.is_file():
        return False
    receipt = load_json(path)
    if receipt.get("artifact_version") != ARTIFACT_VERSION:
        raise CampaignError(f"job receipt version drifted: {path}")
    if receipt.get("command_sha256") != canonical_sha256(list(command)):
        raise CampaignError(f"job command drifted after completion: {path}")
    try:
        expected = _artifact_records(outputs)
    except FileNotFoundError as exc:
        raise CampaignError(f"completed job artifact is missing: {exc.filename}") from exc
    if receipt.get("artifacts") != expected:
        raise CampaignError(f"completed job artifacts drifted: {path}")
    return True


def validate_receipt_artifacts(path: Path) -> list[Path]:
    receipt = load_json(path)
    if receipt.get("artifact_version") != ARTIFACT_VERSION:
        raise CampaignError(f"job receipt version drifted: {path}")
    records = receipt.get("artifacts")
    if not isinstance(records, list) or not records:
        raise CampaignError(f"job receipt has no artifacts: {path}")
    validated = []
    for record in records:
        artifact = Path(record.get("path", ""))
        if (
            not artifact.is_absolute()
            or not artifact.is_file()
            or artifact.stat().st_size != record.get("bytes")
            or sha256_file(artifact) != record.get("sha256")
        ):
            raise CampaignError(f"job receipt artifact drifted: {artifact}")
        validated.append(artifact)
    return validated


def run_job(
    command: Sequence[str],
    outputs: Sequence[Path],
    receipt: Path,
    repo: Path,
    *,
    resume_state: Path | None = None,
) -> None:
    if validate_job_receipt(receipt, command, outputs):
        return
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        value
        for value in (str(repo / "src"), str(repo / "scripts"), environment.get("PYTHONPATH"))
        if value
    )
    execution_command = list(command)
    if resume_state is not None and resume_state.is_file():
        execution_command.extend(("--resume-state", str(resume_state)))
    print("+", " ".join(execution_command), flush=True)
    subprocess.run(execution_command, cwd=repo, env=environment, check=True)
    missing = [str(path) for path in outputs if not path.is_file()]
    if missing:
        raise CampaignError("job completed without required artifacts: " + ", ".join(missing))
    write_once_json(
        receipt,
        {
            "artifact_version": ARTIFACT_VERSION,
            "command_sha256": canonical_sha256(list(command)),
            "artifacts": _artifact_records(outputs),
        },
    )


def default_paths(root: Path, data: Mapping[int, Path]) -> dict[str, Path]:
    root = Path(root).resolve()
    return {
        "root": root,
        "results": root / "results",
        "generated": root / "generated",
        "receipts": root / "receipts",
        "data10": Path(data[10]).resolve(),
        "data5": Path(data[5]).resolve(),
    }


def default_hpc_paths(home_root: Path, scratch_root: Path) -> dict[str, Any]:
    project = Path(home_root) / "har_hpc"
    scratch = Path(scratch_root) / "har"
    return {
        "project": project,
        "root": project / "campaign",
        "repo": project / "repo",
        "baseline_dir": project / "reference",
        "data": {
            10: scratch / "campaign_stride10",
            5: scratch / "campaign_stride5",
        },
    }


def endpoint_command(repo: Path, data: Path, out: Path, run: EndpointRun) -> list[str]:
    return [
        sys.executable,
        "-m",
        "har.train",
        "--data",
        str(data),
        "--out",
        str(out),
        "--epochs",
        "60",
        "--seed",
        str(run.seed),
        "--device",
        "cuda",
        "--save-state",
        "--clean-development-protocol",
        "--min-epochs",
        "15",
        "--early-stopping-patience",
        "10",
    ]


def embedding_command(data: Path, endpoint: Path, out: Path, run: EndpointRun) -> list[str]:
    return [
        sys.executable,
        "scripts/phase16_embed_updates.py",
        "--data",
        str(data),
        "--run",
        str(endpoint),
        "--out",
        str(out),
        "--update-stride",
        str(run.stride),
        "--device",
        "cuda",
        "--clean-development-protocol",
    ]


def temporal_command(embeddings: Path, out: Path, run: TemporalRun) -> list[str]:
    return [
        sys.executable,
        "scripts/phase16_train_tcn.py",
        "--data",
        str(embeddings),
        "--out",
        str(out),
        "--seed",
        str(run.seed),
        "--epochs",
        "60",
        "--device",
        "cuda",
        "--target-class-ids",
        *(str(value) for value in TARGET_CLASS_IDS),
        "--target-weight",
        f"{run.recipe.target_weight:g}",
        "--consistency-weight",
        f"{run.recipe.consistency_weight:g}",
        "--save-state",
        "--clean-development-protocol",
        "--min-epochs",
        "15",
        "--early-stopping-patience",
        "10",
    ]


def evaluation_command(
    embeddings: Path,
    temporal: Path,
    out: Path,
    *,
    split: str,
    seed: int,
    freeze: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "scripts/phase16_eval_tcn.py",
        "--data",
        str(embeddings),
        "--run",
        str(temporal),
        "--out",
        str(out),
        "--split",
        split,
        "--seed",
        str(seed),
        "--campaign-metrics-out",
        str(Path(out) / "campaign_metrics.json"),
        "--device",
        "cuda",
    ]
    if freeze is not None:
        command.extend(("--winner-freeze", str(freeze)))
    return command


def _run_locations(paths: Mapping[str, Path], run: TemporalRun) -> dict[str, Path]:
    endpoint = paths["results"] / "endpoints" / EndpointRun(run.recipe.stride, run.seed).key
    embeddings = paths["generated"] / "embeddings" / EndpointRun(run.recipe.stride, run.seed).key
    temporal = paths["results"] / "temporal" / run.key
    calibration = paths["results"] / "calibration" / run.key
    return {"endpoint": endpoint, "embeddings": embeddings, "temporal": temporal, "calibration": calibration}


def preflight(
    root: Path,
    repo: Path,
    data: Mapping[int, Path],
    baseline_dir: Path,
    *,
    min_free_gb: float = 100.0,
    allow_cpu: bool = False,
) -> dict[str, Any]:
    root = Path(root).resolve()
    repo = Path(repo).resolve()
    if not repo.is_dir():
        raise CampaignError(f"repository is missing: {repo}")
    payloads = {str(stride): validate_payload(data[stride], stride) for stride in STRIDES}
    dependency_lock = Path(repo) / "requirements.txt"
    dependencies = validate_dependency_lock(dependency_lock)
    baseline_paths = [Path(baseline_dir) / f"seed{seed}.json" for seed in SEEDS]
    baseline_selection_paths = [
        Path(baseline_dir) / f"selection_seed{seed}.json" for seed in SEEDS
    ]
    baseline = [
        validate_metric_report(load_json(path), split="calibration", seed=seed)
        for seed, path in zip(SEEDS, baseline_paths, strict=True)
    ]
    baseline_selection = [
        validate_metric_report(
            load_json(path), split="imported_selection", seed=seed
        )
        for seed, path in zip(SEEDS, baseline_selection_paths, strict=True)
    ]
    root.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(root).free / (1024**3)
    if free_gb + 1e-12 < min_free_gb:
        raise CampaignError(f"only {free_gb:.1f} GiB free; {min_free_gb:.1f} GiB required")
    cuda = torch.cuda.is_available()
    if not cuda and not allow_cpu:
        raise CampaignError("CUDA is unavailable")
    devices = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    capabilities = [list(torch.cuda.get_device_capability(index)) for index in range(torch.cuda.device_count())]
    if cuda and not any(tuple(capability) >= (10, 0) for capability in capabilities):
        raise CampaignError("no Blackwell-class CUDA device (compute capability 10.0+) is available")
    cuda_arch_list = list(torch.cuda.get_arch_list()) if cuda else []
    unsupported_capabilities = unsupported_cuda_capabilities(
        capabilities, cuda_arch_list
    )
    if unsupported_capabilities:
        missing = ", ".join(
            f"sm_{major}{minor}" for major, minor in unsupported_capabilities
        )
        raise CampaignError(
            f"PyTorch {torch.__version__} has no native kernel for {missing}; "
            f"installed architectures: {', '.join(cuda_arch_list) or 'none'}"
        )
    receipt = {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "har_b40_campaign_preflight",
        "payloads": payloads,
        "baseline_reports": _artifact_records(baseline_paths),
        "baseline_selection_reports": _artifact_records(baseline_selection_paths),
        "baseline_mean_sha256": canonical_sha256(mean_metrics(baseline)),
        "baseline_selection_mean_sha256": canonical_sha256(
            mean_metrics(baseline_selection)
        ),
        "dependency_lock": {
            "path": str(dependency_lock),
            "bytes": dependency_lock.stat().st_size,
            "sha256": sha256_file(dependency_lock),
            "resolved": dependencies,
        },
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": cuda,
            "cuda_devices": devices,
            "cuda_capabilities": capabilities,
            "cuda_arch_list": cuda_arch_list,
            "free_gb": free_gb,
        },
        "matrix": {
            "strides": list(STRIDES),
            "target_weights": list(TARGET_WEIGHTS),
            "consistency_weights": list(CONSISTENCY_WEIGHTS),
            "seeds": list(SEEDS),
            "memory_updates": {str(stride): memory_updates(stride) for stride in STRIDES},
            "endpoint_runs": len(endpoint_runs()),
            "temporal_runs": len(temporal_runs()),
        },
        "protected_final": {
            "closed_subjects_present": False,
            "winner_only_claimed": False,
            "winner_only_subjects": list(WINNER_ONLY_SUBJECTS),
        },
    }
    if receipt["matrix"]["endpoint_runs"] != EXPECTED_ENDPOINT_RUNS or receipt["matrix"]["temporal_runs"] != EXPECTED_TEMPORAL_RUNS:
        raise CampaignError("campaign run count drifted")
    path = root / "preflight_receipt.json"
    if path.exists():
        existing = load_json(path)
        stable_keys = (
            "kind",
            "payloads",
            "baseline_reports",
            "baseline_selection_reports",
            "baseline_mean_sha256",
            "baseline_selection_mean_sha256",
            "dependency_lock",
            "matrix",
            "protected_final",
        )
        if any(existing.get(key) != receipt.get(key) for key in stable_keys):
            raise CampaignError("preflight inputs drifted after the immutable receipt")
        return existing
    write_once_json(path, receipt)
    return receipt


def _require_preflight(root: Path) -> dict[str, Any]:
    path = Path(root) / "preflight_receipt.json"
    if not path.is_file():
        raise CampaignError("preflight must pass before the campaign can run")
    receipt = load_json(path)
    if receipt.get("matrix", {}).get("temporal_runs") != EXPECTED_TEMPORAL_RUNS:
        raise CampaignError("preflight run matrix drifted")
    if receipt.get("protected_final", {}).get("winner_only_claimed") is not False:
        raise CampaignError("preflight incorrectly claims winner-only access")
    return receipt


def _validate_bound_file(record: Mapping[str, Any], label: str) -> Path:
    path = Path(record.get("path", ""))
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.stat().st_size != record.get("bytes")
        or sha256_file(path) != record.get("sha256")
    ):
        raise CampaignError(f"preflight-bound {label} drifted: {path}")
    return path


def _require_job_receipt(
    path: Path, command: Sequence[str], outputs: Sequence[Path]
) -> None:
    if not validate_job_receipt(path, command, outputs):
        raise CampaignError(f"required campaign receipt is missing: {path}")


def validate_bound_payloads(
    preflight_receipt: Mapping[str, Any],
    supplied: Mapping[int, Path] | None = None,
) -> dict[int, Path]:
    payloads = preflight_receipt.get("payloads")
    if not isinstance(payloads, dict) or set(payloads) != {
        str(stride) for stride in STRIDES
    }:
        raise CampaignError("preflight payload evidence is incomplete")
    roots: dict[int, Path] = {}
    for stride in STRIDES:
        recorded = payloads[str(stride)]
        if not isinstance(recorded, dict):
            raise CampaignError(f"preflight stride-{stride} payload evidence drifted")
        root = Path(recorded.get("root", "")).resolve()
        current = validate_payload(root, stride)
        if current != recorded:
            raise CampaignError(f"stride-{stride} payload drifted after preflight")
        if supplied is not None and Path(supplied[stride]).resolve() != root:
            raise CampaignError(f"stride-{stride} evaluation data differs from preflight")
        roots[stride] = root
    return roots


def recompute_screen_from_evidence(
    root: Path, preflight_receipt: Mapping[str, Any]
) -> dict[str, Any]:
    """Bind the screen to all commands, receipts, metrics, and baseline files."""

    root = Path(root).resolve()
    dependency = preflight_receipt.get("dependency_lock")
    baseline_records = preflight_receipt.get("baseline_reports")
    if (
        not isinstance(dependency, dict)
        or not isinstance(baseline_records, list)
        or len(baseline_records) != len(SEEDS)
    ):
        raise CampaignError("preflight evidence chain is incomplete")
    lock_path = _validate_bound_file(dependency, "dependency lock")
    repo = lock_path.parent.resolve()
    data = validate_bound_payloads(preflight_receipt)
    paths = default_paths(root, data)
    baseline = []
    for seed, record in zip(SEEDS, baseline_records, strict=True):
        path = _validate_bound_file(record, f"calibration baseline seed {seed}")
        baseline.append(
            validate_metric_report(load_json(path), split="calibration", seed=seed)
        )
    if canonical_sha256(mean_metrics(baseline)) != preflight_receipt.get(
        "baseline_mean_sha256"
    ):
        raise CampaignError("preflight calibration baseline aggregate drifted")

    for endpoint_run in endpoint_runs():
        data_path = paths[f"data{endpoint_run.stride}"]
        endpoint = paths["results"] / "endpoints" / endpoint_run.key
        embeddings = paths["generated"] / "embeddings" / endpoint_run.key
        _require_job_receipt(
            paths["receipts"] / "endpoint" / f"{endpoint_run.key}.json",
            endpoint_command(repo, data_path, endpoint, endpoint_run),
            [
                endpoint / name
                for name in (
                    "config.json",
                    "history.json",
                    "best.pt",
                    "last.pt",
                    "train_state.pt",
                )
            ],
        )
        _require_job_receipt(
            paths["receipts"] / "embedding" / f"{endpoint_run.key}.json",
            embedding_command(data_path, endpoint, embeddings, endpoint_run),
            [
                embeddings / name
                for name in ("train.npz", "embedding_config.json", "sequence_index.json")
            ],
        )

    reports: dict[str, list[dict[str, Any]]] = {
        recipe.key: [] for recipe in recipes()
    }
    for run in temporal_runs():
        locations = _run_locations(paths, run)
        _require_job_receipt(
            paths["receipts"] / "temporal" / f"{run.key}.json",
            temporal_command(locations["embeddings"], locations["temporal"], run),
            [
                locations["temporal"] / name
                for name in (
                    "config.json",
                    "history.json",
                    "best.pt",
                    "last.pt",
                    "train_state.pt",
                )
            ],
        )
        metric_path = locations["calibration"] / "campaign_metrics.json"
        _require_job_receipt(
            paths["receipts"] / "calibration" / f"{run.key}.json",
            evaluation_command(
                locations["embeddings"],
                locations["temporal"],
                locations["calibration"],
                split="calibration",
                seed=run.seed,
            ),
            [metric_path],
        )
        reports[run.recipe.key].append(
            validate_metric_report(
                load_json(metric_path), split="calibration", seed=run.seed
            )
        )
    return screen_reports(baseline, reports)


def screen(root: Path, repo: Path, data: Mapping[int, Path], baseline_dir: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    repo = Path(repo).resolve()
    _require_preflight(root)
    paths = default_paths(root, data)
    for endpoint_run in endpoint_runs():
        data_path = paths[f"data{endpoint_run.stride}"]
        endpoint = paths["results"] / "endpoints" / endpoint_run.key
        embeddings = paths["generated"] / "embeddings" / endpoint_run.key
        run_job(
            endpoint_command(repo, data_path, endpoint, endpoint_run),
            [endpoint / name for name in ("config.json", "history.json", "best.pt", "last.pt", "train_state.pt")],
            paths["receipts"] / "endpoint" / f"{endpoint_run.key}.json",
            repo,
            resume_state=endpoint / "train_state.pt",
        )
        run_job(
            embedding_command(data_path, endpoint, embeddings, endpoint_run),
            [embeddings / name for name in ("train.npz", "embedding_config.json", "sequence_index.json")],
            paths["receipts"] / "embedding" / f"{endpoint_run.key}.json",
            repo,
        )
    reports: dict[str, list[dict[str, Any]]] = {recipe.key: [] for recipe in recipes()}
    for run in temporal_runs():
        locations = _run_locations(paths, run)
        run_job(
            temporal_command(locations["embeddings"], locations["temporal"], run),
            [locations["temporal"] / name for name in ("config.json", "history.json", "best.pt", "last.pt", "train_state.pt")],
            paths["receipts"] / "temporal" / f"{run.key}.json",
            repo,
            resume_state=locations["temporal"] / "train_state.pt",
        )
        metric_path = locations["calibration"] / "campaign_metrics.json"
        run_job(
            evaluation_command(locations["embeddings"], locations["temporal"], locations["calibration"], split="calibration", seed=run.seed),
            [metric_path],
            paths["receipts"] / "calibration" / f"{run.key}.json",
            repo,
        )
        reports[run.recipe.key].append(load_json(metric_path))
    baseline = [load_json(Path(baseline_dir) / f"seed{seed}.json") for seed in SEEDS]
    result = screen_reports(baseline, reports)
    validate_screen_result(result)
    output = root / "screen_results.json"
    if output.exists():
        if load_json(output) != result:
            raise CampaignError("calibration results drifted after screening")
        return result
    write_once_json(output, result)
    return result


def freeze(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    preflight_receipt = _require_preflight(root)
    screen_path = root / "screen_results.json"
    if not screen_path.is_file():
        raise CampaignError("screen must finish before freeze")
    screen_result = validate_screen_result(load_json(screen_path))
    recomputed = validate_screen_result(
        recompute_screen_from_evidence(root, preflight_receipt)
    )
    if screen_result != recomputed:
        raise CampaignError("screen results are not bound to completed campaign evidence")
    winner = screen_result.get("winner")
    result = {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "har_b40_campaign_freeze",
        "screen_sha256": sha256_file(screen_path),
        "decision": "evaluate_winner_once" if winner else "stop_no_eligible_arm",
        "protected_final_authorized": bool(winner),
        "allowed_evaluations_per_seed": 1 if winner else 0,
        "evaluation_count": 0,
        "protected_final_opened": False,
        "recipe": None if winner is None else winner["recipe"],
        "recipe_key": None if winner is None else winner["recipe_key"],
    }
    output = root / "winner_freeze.json"
    if output.exists():
        existing = load_json(output)
        if existing != result:
            raise CampaignError("winner freeze already exists with different evidence")
        return existing
    write_once_json(output, result)
    return result


def evaluate(root: Path, repo: Path, data: Mapping[int, Path]) -> list[dict[str, Any]]:
    root = Path(root).resolve()
    repo = Path(repo).resolve()
    freeze_path = root / "winner_freeze.json"
    if not freeze_path.is_file():
        raise CampaignError("freeze must finish before winner-only evaluation")
    # Recompute the freeze from the immutable preflight and screen evidence before
    # creating any P15/P16 access claim. This rejects hand-authored authorization.
    frozen = freeze(root)
    if frozen.get("protected_final_authorized") is not True or frozen.get("recipe") is None:
        raise CampaignError("the calibration screen did not authorize winner-only evaluation")
    validate_bound_payloads(_require_preflight(root), data)
    recipe = Recipe(**frozen["recipe"])
    claim_path = root / "winner_only_access_claim.json"
    expected_claim = {
        "artifact_version": ARTIFACT_VERSION,
        "freeze_sha256": sha256_file(freeze_path),
        "recipe_key": recipe.key,
        "subjects": list(WINNER_ONLY_SUBJECTS),
        "seeds": list(SEEDS),
        "allowed_evaluations_per_seed": 1,
    }
    if claim_path.exists():
        if load_json(claim_path) != expected_claim:
            raise CampaignError("winner-only access claim drifted")
    else:
        write_once_json(claim_path, expected_claim)
    paths = default_paths(root, data)
    reports = []
    for seed in SEEDS:
        run = TemporalRun(recipe, seed)
        locations = _run_locations(paths, run)
        output = paths["results"] / "winner_only" / f"seed{seed}"
        metric_path = output / "campaign_metrics.json"
        receipt_path = paths["receipts"] / "winner_only" / f"seed{seed}.json"
        seed_claim = root / "winner_only_claims" / f"seed{seed}.json"
        command = evaluation_command(
            locations["embeddings"],
            locations["temporal"],
            output,
            split="winner_only",
            seed=seed,
            freeze=freeze_path,
        )
        if receipt_path.is_file():
            validate_job_receipt(receipt_path, command, [metric_path])
        else:
            if seed_claim.exists():
                raise CampaignError(
                    f"winner-only seed {seed} was claimed without a receipt; do not rerun it"
                )
            write_once_json(
                seed_claim,
                {
                    "artifact_version": ARTIFACT_VERSION,
                    "seed": seed,
                    "freeze_sha256": sha256_file(freeze_path),
                    "command_sha256": canonical_sha256(command),
                },
            )
            run_job(command, [metric_path], receipt_path, repo)
        reports.append(validate_metric_report(load_json(metric_path), split="winner_only", seed=seed))
    return reports


def collect(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    preflight_receipt = _require_preflight(root)
    screen_path = root / "screen_results.json"
    freeze_path = root / "winner_freeze.json"
    if not screen_path.is_file() or not freeze_path.is_file():
        raise CampaignError("screen and freeze evidence are required before collection")
    frozen = freeze(root)
    final_records = []
    promotion_result = None
    if frozen.get("protected_final_authorized") is True:
        access_claim = root / "winner_only_access_claim.json"
        if not access_claim.is_file() or load_json(access_claim).get("freeze_sha256") != sha256_file(freeze_path):
            raise CampaignError("winner-only access claim is missing or drifted")
        for seed in SEEDS:
            path = root / "results" / "winner_only" / f"seed{seed}" / "campaign_metrics.json"
            receipt = root / "receipts" / "winner_only" / f"seed{seed}.json"
            claim = root / "winner_only_claims" / f"seed{seed}.json"
            if not claim.is_file() or load_json(claim).get("freeze_sha256") != sha256_file(freeze_path):
                raise CampaignError(f"winner-only seed {seed} claim is missing or drifted")
            if path not in validate_receipt_artifacts(receipt):
                raise CampaignError(f"winner-only seed {seed} receipt does not bind its report")
            report = validate_metric_report(load_json(path), split="winner_only", seed=seed)
            final_records.append({"seed": seed, "path": str(path), "sha256": sha256_file(path), "metrics": report["metrics"]})
        baseline_reports = []
        for seed, record in zip(
            SEEDS, preflight_receipt.get("baseline_selection_reports", []), strict=True
        ):
            path = Path(record["path"])
            if (
                not path.is_file()
                or path.stat().st_size != record["bytes"]
                or sha256_file(path) != record["sha256"]
            ):
                raise CampaignError(f"imported selection baseline drifted: {path}")
            baseline_reports.append(
                validate_metric_report(
                    load_json(path), split="imported_selection", seed=seed
                )
            )
        winner_reports = [
            validate_metric_report(
                load_json(Path(record["path"])), split="winner_only", seed=record["seed"]
            )
            for record in final_records
        ]
        baseline_mean = mean_metrics(baseline_reports)
        winner_mean = mean_metrics(winner_reports)
        promotion_result = {
            "baseline": baseline_mean,
            "winner": winner_mean,
            **promotion(winner_mean, baseline_mean),
        }
    result = {
        "artifact_version": ARTIFACT_VERSION,
        "kind": "har_b40_campaign_collection",
        "matrix": preflight_receipt["matrix"],
        "screen": {"path": str(screen_path), "sha256": sha256_file(screen_path)},
        "freeze": {"path": str(freeze_path), "sha256": sha256_file(freeze_path), "decision": frozen["decision"]},
        "winner_only": final_records,
        "promotion": promotion_result,
        "complete": frozen.get("protected_final_authorized") is not True or len(final_records) == len(SEEDS),
    }
    output = root / "campaign_collection.json"
    if output.exists():
        if load_json(output) != result:
            raise CampaignError("collection evidence drifted")
        return result
    write_once_json(output, result)
    return result


def status(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    receipt_root = root / "receipts"
    counts = {
        name: len(list((receipt_root / name).glob("*.json")))
        for name in ("endpoint", "embedding", "temporal", "calibration", "winner_only")
    }
    freeze_path = root / "winner_freeze.json"
    return {
        "preflight_complete": (root / "preflight_receipt.json").is_file(),
        "screen_complete": (root / "screen_results.json").is_file(),
        "freeze_complete": freeze_path.is_file(),
        "freeze_decision": load_json(freeze_path).get("decision") if freeze_path.is_file() else None,
        "collection_complete": (root / "campaign_collection.json").is_file(),
        "receipts": counts,
        "expected": {
            "endpoint": EXPECTED_ENDPOINT_RUNS,
            "embedding": EXPECTED_ENDPOINT_RUNS,
            "temporal": EXPECTED_TEMPORAL_RUNS,
            "calibration": EXPECTED_TEMPORAL_RUNS,
            "winner_only": len(SEEDS),
        },
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "screen", "freeze", "evaluate", "collect", "status"))
    parser.add_argument("--home-root", type=Path, default=DEFAULT_HOME_ROOT)
    parser.add_argument("--scratch-root", type=Path, default=DEFAULT_SCRATCH_ROOT)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--data-stride10", type=Path)
    parser.add_argument("--data-stride5", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--min-free-gb", type=float, default=100.0)
    parser.add_argument("--allow-cpu", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    defaults = default_hpc_paths(args.home_root, args.scratch_root)
    root = args.root or defaults["root"]
    repo = args.repo or defaults["repo"]
    baseline_dir = args.baseline_dir or defaults["baseline_dir"]
    data = {
        10: args.data_stride10 or defaults["data"][10],
        5: args.data_stride5 or defaults["data"][5],
    }
    if args.command == "preflight":
        result = preflight(root, repo, data, baseline_dir, min_free_gb=args.min_free_gb, allow_cpu=args.allow_cpu)
    elif args.command == "screen":
        result = screen(root, repo, data, baseline_dir)
    elif args.command == "freeze":
        result = freeze(root)
    elif args.command == "evaluate":
        result = evaluate(root, repo, data)
    elif args.command == "collect":
        result = collect(root)
    else:
        result = status(root)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
