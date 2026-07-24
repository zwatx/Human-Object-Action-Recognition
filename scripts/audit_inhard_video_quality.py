#!/usr/bin/env python3
"""Audit visual quality of the allowed InHARD development recordings."""

from __future__ import annotations

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
import csv
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


FIT_SUBJECTS = ("P01", "P03", "P04", "P08", "P09", "P10", "P11", "P12")
CALIBRATION_SUBJECTS = ("P13", "P14")
ALLOWED_SUBJECTS = FIT_SUBJECTS + CALIBRATION_SUBJECTS
FORBIDDEN_SUBJECTS = ("P02", "P05", "P06", "P07", "P15", "P16")
TARGETS = {
    4: "Take screwdriver",
    5: "Put down screwdriver",
    10: "Take component",
    11: "Put down component",
}
EXPECTED_RECORDINGS = 25
RGB_FPS = 30_000 / 1_001
WIDTH = 64
HEIGHT = 36
FRAME_BYTES = WIDTH * HEIGHT
MAX_WORKERS = 4
THRESHOLDS = {
    "dark_luma_mean_at_most": 20.0,
    "bright_luma_mean_at_least": 235.0,
    "low_contrast_stddev_at_most": 5.0,
    "near_duplicate_mean_absolute_difference_at_most": 1.0,
}
DEFAULT_DATA_ROOT = Path("/home/zwatx/datasets/inhard/development")
DEFAULT_READINESS = Path(
    "/home/zwatx/datasets/inhard/analysis/development_readiness_d8a8d35.json"
)
DEFAULT_OUTPUT = Path(
    "/home/zwatx/datasets/inhard/analysis/development_video_quality.json"
)
PARTIAL_SUFFIX = ".resume"


class AuditError(RuntimeError):
    """A safe, fail-closed video audit error."""


def regular_file(path: Path, description: str) -> os.stat_result:
    try:
        details = path.lstat()
    except OSError as exc:
        raise AuditError(f"cannot inspect {description}") from exc
    if not stat.S_ISREG(details.st_mode):
        raise AuditError(f"{description} is not a regular file")
    return details


def read_json(path: Path, description: str) -> dict:
    regular_file(path, description)
    try:
        raw = path.read_bytes()
        value = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AuditError(f"{description} is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise AuditError(f"{description} is not a JSON object")
    return value


def validate_readiness(path: Path) -> tuple[dict, list[str]]:
    readiness = read_json(path, "readiness artifact")
    if readiness.get("status") != "ready":
        raise AuditError("readiness artifact status is not ready")
    recordings = readiness.get("recordings")
    if (
        not isinstance(recordings, list)
        or len(recordings) != EXPECTED_RECORDINGS
        or len(set(recordings)) != EXPECTED_RECORDINGS
        or recordings != sorted(recordings)
        or readiness.get("recording_count") != EXPECTED_RECORDINGS
    ):
        raise AuditError("readiness artifact does not contain exactly 25 recordings")
    cadence = readiness.get("tolerances", {}).get("rgb_fps")
    if cadence != RGB_FPS:
        raise AuditError("readiness artifact does not use exact RGB cadence 30000/1001")
    subjects = readiness.get("subjects")
    if subjects != {
        "fit": list(FIT_SUBJECTS),
        "calibration": list(CALIBRATION_SUBJECTS),
    }:
        raise AuditError("readiness artifact subject lists are not exact")
    for recording in recordings:
        if (
            not isinstance(recording, str)
            or len(recording) < 5
            or recording[:3] not in ALLOWED_SUBJECTS
            or recording[:3] in FORBIDDEN_SUBJECTS
            or not recording.startswith(recording[:3] + "_R")
        ):
            raise AuditError("readiness artifact contains a forbidden or unknown recording")
    return readiness, recordings


def inventory_mp4s(data_root: Path, expected: list[str]) -> dict[str, tuple[Path, int]]:
    directory = data_root / "Online" / "RGB"
    try:
        entries = list(directory.iterdir())
    except OSError as exc:
        raise AuditError("cannot inventory development RGB directory") from exc
    found: dict[str, tuple[Path, int]] = {}
    for path in entries:
        if path.suffix.lower() != ".mp4":
            continue
        details = regular_file(path, "development MP4")
        if path.stem not in expected:
            raise AuditError("development RGB directory contains an unexpected MP4 stem")
        if path.stem in found:
            raise AuditError("development RGB directory contains duplicate MP4 stems")
        found[path.stem] = (path, details.st_size)
    if set(found) != set(expected):
        raise AuditError("development RGB recordings are missing or extra")
    return found


def finite_number(value: str, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AuditError(f"{context} is not numeric") from exc
    if not math.isfinite(number):
        raise AuditError(f"{context} is not finite")
    return number


def read_target_intervals(
    data_root: Path, recordings: list[str]
) -> dict[str, list[dict]]:
    path = data_root / "Online" / "InHARD.csv"
    regular_file(path, "filtered development CSV")
    required = {
        "Action_start_rgb_sec",
        "Action_end_rgb_sec",
        "File",
        "Meta_action_class_number",
        "Meta_action_label",
        "Subject",
    }
    grouped = {recording: [] for recording in recordings}
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not required <= set(reader.fieldnames):
                raise AuditError("filtered development CSV is missing required fields")
            for row_number, row in enumerate(reader, 2):
                if None in row or any(value is None for value in row.values()):
                    raise AuditError(
                        f"filtered development CSV row {row_number} has malformed fields"
                    )
                recording = row["File"]
                subject = row["Subject"]
                if (
                    recording not in grouped
                    or subject not in ALLOWED_SUBJECTS
                    or subject in FORBIDDEN_SUBJECTS
                    or recording[:3] != subject
                ):
                    raise AuditError(
                        f"filtered development CSV row {row_number} has "
                        "forbidden or misaligned recording/subject"
                    )
                try:
                    class_id = int(row["Meta_action_class_number"])
                except ValueError as exc:
                    raise AuditError(
                        f"filtered development CSV row {row_number} has invalid class ID"
                    ) from exc
                if class_id not in TARGETS:
                    continue
                if row["Meta_action_label"] != TARGETS[class_id]:
                    raise AuditError(
                        f"filtered development CSV row {row_number} has an "
                        "incorrect target label"
                    )
                start = finite_number(
                    row["Action_start_rgb_sec"], f"CSV row {row_number} start"
                )
                end = finite_number(
                    row["Action_end_rgb_sec"], f"CSV row {row_number} end"
                )
                if start < 0 or end < start:
                    raise AuditError(
                        f"filtered development CSV row {row_number} has invalid interval"
                    )
                grouped[recording].append(
                    {"class_id": class_id, "start_seconds": start, "end_seconds": end}
                )
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise AuditError("cannot parse filtered development CSV") from exc
    return grouped


def gst_command(executable: str, video: Path, sample_fps: Fraction) -> list[str]:
    return [
        executable,
        "-q",
        "filesrc",
        f"location={video}",
        "!",
        "decodebin",
        "!",
        "videoconvert",
        "!",
        "videoscale",
        "!",
        "videorate",
        "!",
        (
            "video/x-raw,format=GRAY8,"
            f"width={WIDTH},height={HEIGHT},"
            f"framerate={sample_fps.numerator}/{sample_fps.denominator}"
        ),
        "!",
        "fdsink",
        "fd=1",
    ]


def frame_metrics(frame: bytes, previous: bytes | None) -> tuple[dict, bytes]:
    if len(frame) != FRAME_BYTES:
        raise AuditError("internal raw frame size mismatch")
    total = sum(frame)
    mean = total / FRAME_BYTES
    variance = sum((value - mean) ** 2 for value in frame) / FRAME_BYTES
    contrast = math.sqrt(variance)
    metrics = {
        "luma_mean": mean,
        "luma_min": min(frame),
        "luma_max": max(frame),
        "contrast": contrast,
        "dark": int(mean <= THRESHOLDS["dark_luma_mean_at_most"]),
        "bright": int(mean >= THRESHOLDS["bright_luma_mean_at_least"]),
        "low_contrast": int(
            contrast <= THRESHOLDS["low_contrast_stddev_at_most"]
        ),
        "near_duplicate": 0,
    }
    if previous is not None:
        difference = sum(abs(a - b) for a, b in zip(frame, previous)) / FRAME_BYTES
        metrics["near_duplicate"] = int(
            difference
            <= THRESHOLDS["near_duplicate_mean_absolute_difference_at_most"]
        )
    return metrics, frame


def empty_accumulator() -> dict:
    return {
        "sampled_frame_count": 0,
        "luma_sum": 0.0,
        "luma_min": 255,
        "luma_max": 0,
        "contrast_sum": 0.0,
        "dark_frame_count": 0,
        "bright_frame_count": 0,
        "low_contrast_frame_count": 0,
        "consecutive_near_duplicate_count": 0,
    }


def add_metrics(accumulator: dict, metrics: dict) -> None:
    accumulator["sampled_frame_count"] += 1
    accumulator["luma_sum"] += metrics["luma_mean"]
    accumulator["luma_min"] = min(accumulator["luma_min"], metrics["luma_min"])
    accumulator["luma_max"] = max(accumulator["luma_max"], metrics["luma_max"])
    accumulator["contrast_sum"] += metrics["contrast"]
    for source, destination in (
        ("dark", "dark_frame_count"),
        ("bright", "bright_frame_count"),
        ("low_contrast", "low_contrast_frame_count"),
        ("near_duplicate", "consecutive_near_duplicate_count"),
    ):
        accumulator[destination] += metrics[source]


def finish_metrics(accumulator: dict) -> dict:
    count = accumulator["sampled_frame_count"]
    result = {
        "sampled_frame_count": count,
        "luma_mean": accumulator["luma_sum"] / count if count else None,
        "luma_min": accumulator["luma_min"] if count else None,
        "luma_max": accumulator["luma_max"] if count else None,
        "mean_contrast": accumulator["contrast_sum"] / count if count else None,
        "dark_frame_count": accumulator["dark_frame_count"],
        "bright_frame_count": accumulator["bright_frame_count"],
        "low_contrast_frame_count": accumulator["low_contrast_frame_count"],
        "consecutive_near_duplicate_count": accumulator[
            "consecutive_near_duplicate_count"
        ],
    }
    return result


def audit_recording(
    recording: str,
    path: Path,
    file_bytes: int,
    intervals: list[dict],
    sample_fps: Fraction,
    gst_executable: str,
) -> dict:
    command = gst_command(gst_executable, path, sample_fps)
    overall = empty_accumulator()
    target_accumulators = {class_id: empty_accumulator() for class_id in TARGETS}
    covered_segments: dict[int, set[int]] = {class_id: set() for class_id in TARGETS}
    previous: bytes | None = None
    target_previous: dict[int, bytes | None] = {class_id: None for class_id in TARGETS}
    pending = b""
    with tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=stderr)
        except OSError as exc:
            raise AuditError(f"{recording}: cannot start GStreamer") from exc
        assert process.stdout is not None
        try:
            while True:
                chunk = process.stdout.read(64 * 1024)
                if not chunk:
                    break
                pending += chunk
                while len(pending) >= FRAME_BYTES:
                    frame, pending = pending[:FRAME_BYTES], pending[FRAME_BYTES:]
                    metrics, previous = frame_metrics(frame, previous)
                    frame_index = overall["sampled_frame_count"]
                    timestamp = frame_index / float(sample_fps)
                    add_metrics(overall, metrics)
                    matched: dict[int, list[int]] = {}
                    for segment_index, interval in enumerate(intervals):
                        if interval["start_seconds"] <= timestamp <= interval["end_seconds"]:
                            class_id = interval["class_id"]
                            matched.setdefault(class_id, []).append(segment_index)
                    for class_id in set(TARGETS) - set(matched):
                        target_previous[class_id] = None
                    for class_id, segment_indices in matched.items():
                        target_metrics, target_previous[class_id] = frame_metrics(
                            frame, target_previous[class_id]
                        )
                        add_metrics(target_accumulators[class_id], target_metrics)
                        covered_segments[class_id].update(segment_indices)
            return_code = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
        finally:
            process.stdout.close()
        stderr.seek(0)
        error_text = stderr.read().decode("utf-8", errors="replace").strip()
    if return_code != 0:
        detail = error_text[-500:] if error_text else "no diagnostic"
        raise AuditError(f"{recording}: GStreamer failed with code {return_code}: {detail}")
    if pending:
        raise AuditError(f"{recording}: GStreamer returned a trailing partial raw frame")
    if overall["sampled_frame_count"] == 0:
        raise AuditError(f"{recording}: GStreamer returned no complete raw frames")
    subject = recording[:3]
    result = {
        "recording": recording,
        "subject": subject,
        "role": "fit" if subject in FIT_SUBJECTS else "calibration",
        "file_bytes": file_bytes,
        "duration_proxy_seconds": overall["sampled_frame_count"] / float(sample_fps),
        **finish_metrics(overall),
        "targets": {},
    }
    for class_id, label in TARGETS.items():
        target = finish_metrics(target_accumulators[class_id])
        target.update(
            {
                "label": label,
                "segment_count": sum(
                    interval["class_id"] == class_id for interval in intervals
                ),
                "segments_with_sampled_frame": len(covered_segments[class_id]),
            }
        )
        result["targets"][str(class_id)] = target
    return result


def atomic_write(path: Path, value: dict, replace: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        if replace:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError as exc:
                raise AuditError("completed output already exists") from exc
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def config_record(
    recordings: list[str],
    files: dict[str, tuple[Path, int]],
    sample_fps: Fraction,
    gst_executable: str,
) -> dict:
    return {
        "schema": 1,
        "recordings": recordings,
        "file_bytes": {name: files[name][1] for name in recordings},
        "sample_fps": f"{sample_fps.numerator}/{sample_fps.denominator}",
        "gst_executable": gst_executable,
        "frame": {"format": "GRAY8", "width": WIDTH, "height": HEIGHT},
        "thresholds": THRESHOLDS,
    }


def validate_metrics(metrics: dict, *, target: bool = False) -> None:
    count_keys = (
        "sampled_frame_count",
        "dark_frame_count",
        "bright_frame_count",
        "low_contrast_frame_count",
        "consecutive_near_duplicate_count",
    )
    for key in count_keys:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise AuditError("video audit partial state has invalid metrics")
    count = metrics["sampled_frame_count"]
    for key in count_keys[1:4]:
        if metrics[key] > count:
            raise AuditError("video audit partial state has impossible metrics")
    if metrics["consecutive_near_duplicate_count"] > max(0, count - 1):
        raise AuditError("video audit partial state has impossible metrics")

    values = [metrics.get(key) for key in ("luma_mean", "luma_min", "luma_max")]
    contrast = metrics.get("mean_contrast")
    if count == 0:
        if any(value is not None for value in (*values, contrast)):
            raise AuditError("video audit partial state has impossible metrics")
    else:
        for value in (*values, contrast):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise AuditError("video audit partial state has invalid metrics")
        mean, minimum, maximum = values
        if not (0 <= minimum <= mean <= maximum <= 255) or not 0 <= contrast <= 127.5:
            raise AuditError("video audit partial state has impossible metrics")

    if target:
        segment_count = metrics.get("segment_count")
        covered = metrics.get("segments_with_sampled_frame")
        if (
            isinstance(segment_count, bool)
            or not isinstance(segment_count, int)
            or segment_count < 0
            or isinstance(covered, bool)
            or not isinstance(covered, int)
            or covered < 0
            or covered > segment_count
        ):
            raise AuditError("video audit partial state has invalid target coverage")


def load_resume(path: Path, config: dict) -> dict[str, dict]:
    if not path.exists():
        return {}
    state = read_json(path, "video audit partial state")
    if state.get("config") != config or not isinstance(state.get("results"), dict):
        raise AuditError("video audit partial state does not match this run")
    if not set(state["results"]) <= set(config["recordings"]):
        raise AuditError("video audit partial state contains an unexpected recording")
    for recording, result in state["results"].items():
        subject = recording[:3]
        duration = result.get("duration_proxy_seconds") if isinstance(result, dict) else None
        if (
            not isinstance(result, dict)
            or result.get("recording") != recording
            or result.get("subject") != subject
            or result.get("role")
            != ("fit" if subject in FIT_SUBJECTS else "calibration")
            or result.get("file_bytes") != config["file_bytes"][recording]
            or isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or duration <= 0
            or not isinstance(result.get("targets"), dict)
            or set(result["targets"]) != {str(value) for value in TARGETS}
        ):
            raise AuditError("video audit partial state has an invalid recording result")
        validate_metrics(result)
        expected_duration = result["sampled_frame_count"] / float(
            Fraction(config["sample_fps"])
        )
        if result["sampled_frame_count"] == 0 or duration != expected_duration:
            raise AuditError("video audit partial state has an invalid recording result")
        for class_id, label in TARGETS.items():
            target = result["targets"][str(class_id)]
            if (
                not isinstance(target, dict)
                or target.get("label") != label
            ):
                raise AuditError("video audit partial state has an invalid target result")
            validate_metrics(target, target=True)
    return state["results"]


def aggregate_results(results: dict[str, dict], recordings: list[str]) -> dict:
    def group(names: list[str]) -> dict:
        return {
            "recording_count": len(names),
            "sampled_frame_count": sum(results[name]["sampled_frame_count"] for name in names),
            "file_bytes": sum(results[name]["file_bytes"] for name in names),
        }

    roles = {
        role: group([name for name in recordings if results[name]["role"] == role])
        for role in ("fit", "calibration")
    }
    subjects = {
        subject: group([name for name in recordings if results[name]["subject"] == subject])
        for subject in ALLOWED_SUBJECTS
        if any(results[name]["subject"] == subject for name in recordings)
    }
    targets = {}
    for class_id, label in TARGETS.items():
        rows = [results[name]["targets"][str(class_id)] for name in recordings]
        accumulator = empty_accumulator()
        for row in rows:
            count = row["sampled_frame_count"]
            accumulator["sampled_frame_count"] += count
            if count:
                accumulator["luma_sum"] += row["luma_mean"] * count
                accumulator["luma_min"] = min(accumulator["luma_min"], row["luma_min"])
                accumulator["luma_max"] = max(accumulator["luma_max"], row["luma_max"])
                accumulator["contrast_sum"] += row["mean_contrast"] * count
            for key in (
                "dark_frame_count",
                "bright_frame_count",
                "low_contrast_frame_count",
                "consecutive_near_duplicate_count",
            ):
                accumulator[key] += row[key]
        targets[str(class_id)] = {
            "label": label,
            "segment_count": sum(row["segment_count"] for row in rows),
            "segments_with_sampled_frame": sum(
                row["segments_with_sampled_frame"] for row in rows
            ),
            **finish_metrics(accumulator),
        }
    return {"by_role": roles, "by_subject": subjects, "targets": targets}


def run_audit(
    data_root: Path,
    readiness_path: Path,
    output: Path,
    sample_fps: Fraction,
    workers: int,
    gst_executable: str,
) -> dict:
    if output.exists() or output.is_symlink():
        raise AuditError("completed output already exists")
    _, recordings = validate_readiness(readiness_path)
    files = inventory_mp4s(data_root, recordings)
    intervals = read_target_intervals(data_root, recordings)
    config = config_record(recordings, files, sample_fps, gst_executable)
    partial = output.with_name(output.name + PARTIAL_SUFFIX)
    results = load_resume(partial, config)
    pending = [name for name in recordings if name not in results]
    for index, recording in enumerate(recordings, 1):
        if recording in results:
            print(f"[{index}/{len(recordings)}] {recording} resumed", flush=True)

    def run_one(recording: str) -> dict:
        path, file_bytes = files[recording]
        return audit_recording(
            recording,
            path,
            file_bytes,
            intervals[recording],
            sample_fps,
            gst_executable,
        )

    if workers == 1:
        completed = ((recording, run_one(recording)) for recording in pending)
        for recording, result in completed:
            results[recording] = result
            atomic_write(partial, {"config": config, "results": results})
            index = recordings.index(recording) + 1
            print(f"[{index}/{len(recordings)}] {recording} complete", flush=True)
    else:
        first_exception = None
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(run_one, name): name for name in pending}
            for future in as_completed(futures):
                recording = futures[future]
                try:
                    result = future.result()
                except BaseException as exc:
                    if first_exception is None:
                        first_exception = exc
                    continue
                results[recording] = result
                atomic_write(partial, {"config": config, "results": results})
                index = recordings.index(recording) + 1
                print(f"[{index}/{len(recordings)}] {recording} complete", flush=True)
        if first_exception is not None:
            raise first_exception
    report = {
        "status": "complete",
        "scope": "development_visual_quality_data_audit",
        "config": config,
        "recordings": [results[name] for name in recordings],
        "aggregates": aggregate_results(results, recordings),
    }
    encoded = json.dumps(report, sort_keys=True)
    if any(subject in encoded for subject in FORBIDDEN_SUBJECTS):
        raise AuditError("successful artifact would disclose a forbidden subject")
    atomic_write(output, report, replace=False)
    try:
        partial.unlink()
    except FileNotFoundError:
        pass
    return report


def positive_fps(value: str) -> Fraction:
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("sample FPS must be a positive number") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("sample FPS must be positive")
    return result.limit_denominator(1_000_000)


def bounded_workers(value: str) -> int:
    try:
        workers = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("workers must be an integer") from exc
    if not 1 <= workers <= MAX_WORKERS:
        raise argparse.ArgumentTypeError(f"workers must be between 1 and {MAX_WORKERS}")
    return workers


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--readiness-artifact", type=Path, default=DEFAULT_READINESS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-fps", type=positive_fps, default=Fraction(4))
    parser.add_argument("--workers", type=bounded_workers, default=1)
    parser.add_argument("--gst-executable", default="gst-launch-1.0")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_audit(
            args.data_root,
            args.readiness_artifact,
            args.output,
            args.sample_fps,
            args.workers,
            args.gst_executable,
        )
    except (AuditError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"complete: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
