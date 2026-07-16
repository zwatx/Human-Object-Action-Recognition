"""Development-only InHARD annotation support and temporal-exposure audit."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .causal_seg import (
    UPDATE_STRIDE,
    WINDOW_FRAMES,
    endpoint_targets,
    transition_events,
    window_context_buckets,
)
from .protocol import FINAL_SUBJECTS, PROTOCOL_ID, protocol_partitions


ARTIFACT_VERSION = 1
AUDIT_ID = "inhard_dev_support_exposure_v1"
EXPECTED = {
    "recordings": 29,
    "updates": 23603,
    "segments": 3589,
    "role_recordings": {"fit": 22, "calibration": 3, "selection": 4},
    "role_updates": {"fit": 18156, "calibration": 2090, "selection": 3357},
    "role_segments": {"fit": 2751, "calibration": 365, "selection": 473},
    "stride_unobservable_segments": 71,
    "minority_fine_label_mappings": 30,
    "anvil_timing_differences": 16,
    "raw_overlaps": 1,
    "review_rows": 117,
}
REVIEW_FIELDS = (
    "csv_row",
    "recording",
    "subject",
    "protocol_role",
    "prepared_class_id",
    "raw_meta_class_number",
    "meta_action_label",
    "action_label",
    "operation",
    "bvh_start",
    "bvh_end",
    "rgb_start_seconds",
    "rgb_end_seconds",
    "reason_codes",
    "evidence",
    "disposition",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(paths, root: Path) -> dict:
    rows = []
    for path in sorted((Path(value) for value in paths), key=lambda p: str(p)):
        rows.append(
            {
                "path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {
        "files": len(rows),
        "bytes": sum(row["bytes"] for row in rows),
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


def parse_anvil(path: Path) -> dict[str, list[dict]]:
    """Parse the two annotation tracks used by InHARD."""

    root = ElementTree.parse(path).getroot()
    output = {}
    for track in root.findall(".//track"):
        name = track.attrib.get("name")
        if name not in ("Action Label", "Meta-Action Label"):
            continue
        rows = []
        for element in track.findall("el"):
            values = {
                attribute.attrib.get("name"): (attribute.text or "")
                for attribute in element.findall("attribute")
            }
            rows.append(
                {
                    "index": int(element.attrib["index"]),
                    "start": float(element.attrib["start"]),
                    "end": float(element.attrib["end"]),
                    "label": values.get("type", ""),
                }
            )
        output[name] = rows
    missing = {"Action Label", "Meta-Action Label"} - set(output)
    if missing:
        raise ValueError(f"{path}: missing ANVIL tracks {sorted(missing)}")
    return output


def exactly_one(root: Path, pattern: str, *, directories=False) -> Path:
    matches = sorted(
        path
        for path in Path(root).glob(pattern)
        if path.is_dir() == directories
    )
    if len(matches) != 1:
        raise ValueError(
            f"expected exactly one {pattern!r} under {root}, found {len(matches)}"
        )
    return matches[0]


def timeline_from_sequence(sequence: dict) -> np.ndarray:
    frames = int(sequence["frames"])
    if frames <= 0:
        raise ValueError(f"{sequence['recording']}: frames must be positive")
    timeline = np.full(frames, -1, dtype=np.int64)
    for segment in sequence["segments"]:
        start, end = int(segment["start"]), int(segment["end"])
        if not 0 <= start <= end < frames:
            raise ValueError(f"{sequence['recording']}: invalid prepared segment")
        timeline[start : end + 1] = int(segment["class_id"])
    return timeline


def validate_segment_source_linkage(
    recording: str,
    sequence: dict,
    source_rows: pd.DataFrame,
    meta_to_class: dict[int, int],
    decimation_step: int,
) -> list[int]:
    """Require every prepared segment to reproduce its exact source CSV row."""

    if decimation_step <= 0:
        raise ValueError(f"{recording}: invalid decimation step")
    linked = []
    frames = int(sequence["frames"])
    for segment in sequence["segments"]:
        csv_row = int(segment["csv_row"])
        if csv_row in linked:
            raise ValueError(f"{recording}: duplicate prepared csv_row {csv_row}")
        if csv_row not in source_rows.index:
            raise ValueError(f"{recording}: prepared csv_row {csv_row} is absent")
        source = source_rows.loc[csv_row]
        if str(source["File"]) != recording:
            raise ValueError(f"{recording}: csv_row {csv_row} belongs to another recording")
        expected_class = meta_to_class.get(int(source["Meta_action_class_number"]))
        if expected_class != int(segment["class_id"]):
            raise ValueError(f"{recording}: csv_row {csv_row} class linkage drifted")
        if str(source["Meta_action_label"]) != str(segment["label"]):
            raise ValueError(f"{recording}: csv_row {csv_row} label linkage drifted")
        raw_start = int(source["Action_start_bvh_frame"])
        raw_end = int(source["Action_end_bvh_frame"])
        if raw_start != int(segment["bvh_start"]) or raw_end != int(segment["bvh_end"]):
            raise ValueError(f"{recording}: csv_row {csv_row} BVH linkage drifted")
        expected_start = int(np.floor(raw_start / decimation_step))
        expected_end = int(np.ceil(raw_end / decimation_step)) - 1
        expected_start = min(max(expected_start, 0), frames - 1)
        expected_end = min(max(expected_end, expected_start), frames - 1)
        if (
            int(segment["start"]) != expected_start
            or int(segment["end"]) != expected_end
            or int(segment["duration_frames"]) != expected_end - expected_start + 1
        ):
            raise ValueError(f"{recording}: csv_row {csv_row} prepared bounds drifted")
        linked.append(csv_row)
    return linked


def _empty_class(class_id, label):
    return {
        "class_id": int(class_id),
        "label": label,
        "segments": 0,
        "segment_frames": 0,
        "endpoints": 0,
        "subjects": set(),
        "recordings": set(),
        "durations_frames": [],
        "near_start_endpoints": 0,
        "near_end_endpoints": 0,
        "stable_interior_endpoints": 0,
    }


def _finalize_class(row):
    values = np.asarray(row.pop("durations_frames"), dtype=np.float64)
    row["subjects"] = sorted(row["subjects"])
    row["recordings"] = sorted(row["recordings"])
    row["duration_frames"] = (
        {
            "min": int(values.min()),
            "p25": float(np.quantile(values, 0.25)),
            "median": float(np.median(values)),
            "p75": float(np.quantile(values, 0.75)),
            "max": int(values.max()),
        }
        if len(values)
        else None
    )
    return row


def _endpoint_exposure(timeline, ends, segments, background_id):
    labels, boundaries = endpoint_targets(timeline, ends, background_id)
    buckets = Counter(window_context_buckets(timeline, ends, WINDOW_FRAMES).tolist())
    occupancy = []
    for end in ends:
        start = max(0, int(end) - WINDOW_FRAMES + 1)
        state = int(timeline[end])
        occupancy.append(float(np.mean(timeline[start : end + 1] == state)))
    segment_by_class = defaultdict(list)
    for segment in segments:
        segment_by_class[int(segment["class_id"])].append(segment)
    exposure = defaultdict(lambda: Counter())
    for end, label in zip(ends, labels):
        if int(label) == background_id:
            continue
        matches = [
            segment
            for segment in segment_by_class[int(label)]
            if int(segment["start"]) <= int(end) <= int(segment["end"])
        ]
        if not matches:
            raise ValueError("endpoint class has no containing prepared segment")
        segment = matches[-1]
        from_start = int(end) - int(segment["start"])
        to_end = int(segment["end"]) - int(end)
        if from_start < UPDATE_STRIDE:
            exposure[int(label)]["near_start_endpoints"] += 1
        if to_end < UPDATE_STRIDE:
            exposure[int(label)]["near_end_endpoints"] += 1
        if from_start >= UPDATE_STRIDE and to_end >= UPDATE_STRIDE:
            exposure[int(label)]["stable_interior_endpoints"] += 1
    events = transition_events(timeline, ends)
    transition_kinds = Counter(event["kind"] for event in events)
    transition_pairs = Counter(
        f"{event['before']}->{event['after']}" for event in events
    )
    return {
        "labels": labels,
        "boundaries": boundaries,
        "bucket_counts": dict(sorted(buckets.items())),
        "endpoint_label_occupancy": {
            "mean": float(np.mean(occupancy)),
            "p10": float(np.quantile(occupancy, 0.10)),
            "median": float(np.median(occupancy)),
        },
        "class_exposure": exposure,
        "transition_kinds": dict(sorted(transition_kinds.items())),
        "transition_pairs": dict(sorted(transition_pairs.items())),
    }


def _review_base(csv_row, role, prepared_class):
    return {
        "csv_row": int(csv_row.name),
        "recording": str(csv_row["File"]),
        "subject": str(csv_row["Subject"]),
        "protocol_role": role,
        "prepared_class_id": int(prepared_class),
        "raw_meta_class_number": int(csv_row["Meta_action_class_number"]),
        "meta_action_label": str(csv_row["Meta_action_label"]),
        "action_label": str(csv_row["Action_label"]),
        "operation": str(csv_row["Operation"]),
        "bvh_start": int(csv_row["Action_start_bvh_frame"]),
        "bvh_end": int(csv_row["Action_end_bvh_frame"]),
        "rgb_start_seconds": float(csv_row["Action_start_rgb_sec"]),
        "rgb_end_seconds": float(csv_row["Action_end_rgb_sec"]),
        "reason_codes": set(),
        "evidence": {},
        "disposition": "manual_review",
    }


def _add_reason(queue, row, role, prepared_class, reason, evidence):
    key = int(row.name)
    item = queue.setdefault(key, _review_base(row, role, prepared_class))
    item["reason_codes"].add(reason)
    item["evidence"][reason] = evidence


def _role_sequence_map(partitions):
    output = {}
    for role in ("fit", "calibration", "selection"):
        for sequence in partitions[role]["sequences"]:
            recording = sequence["recording"]
            if recording in output:
                raise ValueError(f"duplicate development recording {recording}")
            output[recording] = (role, sequence)
    return output


def build_audit(data: Path, data_root: Path):
    """Build the audit without opening protected-final arrays or media."""

    data, data_root = Path(data), Path(data_root)
    index_path = data / "sequence_index.json"
    classes_path = data / "classes.json"
    config_path = data / "phase16_config.json"
    index = json.loads(index_path.read_text())
    classes = json.loads(classes_path.read_text())
    config = json.loads(config_path.read_text())
    if config.get("window") != WINDOW_FRAMES or config.get("stride") != UPDATE_STRIDE:
        raise ValueError("prepared window/stride contract drifted")
    partitions = protocol_partitions(index)
    role_sequences = _role_sequence_map(partitions)
    allowed_recordings = set(role_sequences)
    if any(recording[:3] in FINAL_SUBJECTS for recording in allowed_recordings):
        raise ValueError("development recording set contains a final subject")

    csv_path = exactly_one(data_root, "**/InHARD.csv")
    labels_dir = exactly_one(data_root, "**/Labels", directories=True)
    skeleton_dir = exactly_one(data_root, "**/Skeleton", directories=True)
    dataframe = pd.read_csv(csv_path)
    development = dataframe[dataframe["File"].isin(allowed_recordings)].copy()
    if set(development["File"]) != allowed_recordings:
        raise ValueError("source CSV is missing development recordings")

    class_labels = {int(row["id"]): row["label"] for row in classes}
    background_id = int(config["background_id"])
    meta_to_class = {
        int(row["meta_num"]): int(row["id"])
        for row in classes
        if int(row.get("meta_num", -1)) >= 0
    }
    role_stats = {}
    subject_stats = defaultdict(lambda: {"recordings": set(), "updates": 0, "segments": 0})
    recording_stats = {}
    classes_by_role = {}
    train_sequences = index["splits"]["train"]
    train_rows = int(train_sequences[-1]["stop"]) if train_sequences else 0
    all_labels = np.full(train_rows, -1, dtype=np.int64)
    all_boundaries = np.full(train_rows, np.nan, dtype=np.float32)
    queue = {}
    aggregate_buckets = Counter()
    aggregate_transitions = Counter()
    aggregate_pairs = Counter()
    downsample_collisions = 0
    downsample_different_class_collisions = 0
    unobservable = 0
    prepared_csv_rows = []

    for role in ("fit", "calibration", "selection"):
        role_classes = {
            class_id: _empty_class(class_id, class_labels[class_id])
            for class_id in sorted(class_labels)
        }
        role_updates = role_segments = role_boundaries = 0
        for sequence in partitions[role]["sequences"]:
            recording = sequence["recording"]
            subject = recording[:3]
            timeline = timeline_from_sequence(sequence)
            ends = np.arange(UPDATE_STRIDE, len(timeline), UPDATE_STRIDE, dtype=np.int64)
            if len(ends) != int(sequence["stop"]) - int(sequence["start"]):
                raise ValueError(f"{recording}: update count disagrees with index")
            stream_path = data / sequence["stream"]
            if stream_path.parent != data / "streams" or stream_path.stem != recording:
                raise ValueError(f"{recording}: unsafe stream path")
            with np.load(stream_path, allow_pickle=False) as values:
                stored_gt = np.asarray(values["gt"])
                stored_ends = np.asarray(values["ends"])
                stored_split = str(np.asarray(values["split"]).item())
                decimation_step = int(
                    np.asarray(values["bvh_decimation_step"]).item()
                )
            if stored_split != "train" or not np.array_equal(stored_gt, timeline):
                raise ValueError(f"{recording}: prepared timeline drifted")
            if not np.array_equal(stored_ends, ends):
                raise ValueError(f"{recording}: update grid drifted")
            linked_rows = validate_segment_source_linkage(
                recording,
                sequence,
                development,
                meta_to_class,
                decimation_step,
            )
            prepared_csv_rows.extend(linked_rows)
            exposure = _endpoint_exposure(
                timeline, ends, sequence["segments"], background_id
            )
            labels = exposure.pop("labels")
            boundaries = exposure.pop("boundaries")
            start, stop = int(sequence["start"]), int(sequence["stop"])
            all_labels[start:stop] = labels
            all_boundaries[start:stop] = boundaries
            role_updates += len(ends)
            role_boundaries += int(boundaries.sum())
            role_segments += len(sequence["segments"])
            aggregate_buckets.update(exposure["bucket_counts"])
            aggregate_transitions.update(exposure["transition_kinds"])
            aggregate_pairs.update(exposure["transition_pairs"])

            for label in labels:
                row = role_classes[int(label)]
                row["endpoints"] += 1
                row["subjects"].add(subject)
                row["recordings"].add(recording)
            for class_id, values in exposure["class_exposure"].items():
                for key, value in values.items():
                    role_classes[int(class_id)][key] += int(value)
            previous = None
            for segment in sequence["segments"]:
                class_id = int(segment["class_id"])
                row = role_classes[class_id]
                duration = int(segment["duration_frames"])
                row["segments"] += 1
                row["segment_frames"] += duration
                row["durations_frames"].append(duration)
                row["subjects"].add(subject)
                row["recordings"].add(recording)
                if previous is not None and int(segment["start"]) <= int(previous["end"]):
                    downsample_collisions += 1
                    if class_id != int(previous["class_id"]):
                        downsample_different_class_collisions += 1
                previous = segment
                if not np.any((ends >= int(segment["start"])) & (ends <= int(segment["end"]))):
                    unobservable += 1
                    csv_row = development.loc[int(segment["csv_row"])]
                    _add_reason(
                        queue,
                        csv_row,
                        role,
                        class_id,
                        "stride_unobservable",
                        {
                            "prepared_start": int(segment["start"]),
                            "prepared_end": int(segment["end"]),
                            "stride": UPDATE_STRIDE,
                        },
                    )
            subject_stats[subject]["recordings"].add(recording)
            subject_stats[subject]["updates"] += len(ends)
            subject_stats[subject]["segments"] += len(sequence["segments"])
            recording_stats[recording] = {
                "subject": subject,
                "role": role,
                "updates": len(ends),
                "segments": len(sequence["segments"]),
                "frames": len(timeline),
                "boundary_updates": int(boundaries.sum()),
                **exposure,
            }
        classes_by_role[role] = {
            str(class_id): _finalize_class(row)
            for class_id, row in role_classes.items()
        }
        role_stats[role] = {
            "subjects": sorted(partitions[role]["subjects"]),
            "recordings": len(partitions[role]["sequences"]),
            "updates": role_updates,
            "segments": role_segments,
            "boundary_updates": role_boundaries,
            "per_class": classes_by_role[role],
        }

    labels = all_labels
    boundaries = all_boundaries
    if np.any(labels < 0) or not np.isfinite(boundaries).all():
        raise ValueError("development roles do not cover every train row exactly once")
    with np.load(data / "train.npz", allow_pickle=False) as values:
        registered_labels = np.asarray(values["y"])
        registered_boundaries = np.asarray(values["boundary"])
    endpoint_labels_match = bool(np.array_equal(labels, registered_labels))
    boundary_targets_match = bool(np.array_equal(boundaries, registered_boundaries))
    if not endpoint_labels_match or not boundary_targets_match:
        raise ValueError("reconstructed train targets do not match train.npz")
    prepared_source_rows_unique = len(prepared_csv_rows) == len(set(prepared_csv_rows))
    prepared_source_rows_complete = set(prepared_csv_rows) == set(development.index)
    prepared_source_count_matches = len(prepared_csv_rows) == len(development)
    if not (
        prepared_source_rows_unique
        and prepared_source_rows_complete
        and prepared_source_count_matches
    ):
        raise ValueError("prepared segments do not cover source CSV rows exactly once")

    action_meta_counts = pd.crosstab(
        development["Action_label"], development["Meta_action_class_number"]
    )
    minority_rows = []
    for action_label, counts in action_meta_counts.iterrows():
        nonzero = counts[counts > 0]
        if len(nonzero) <= 1:
            continue
        majority = int(sorted(nonzero.items(), key=lambda item: (-item[1], item[0]))[0][0])
        rows = development[
            (development["Action_label"] == action_label)
            & (development["Meta_action_class_number"] != majority)
        ]
        for csv_index, csv_row in rows.iterrows():
            role, _ = role_sequences[str(csv_row["File"])]
            prepared_class = meta_to_class[int(csv_row["Meta_action_class_number"])]
            minority_rows.append(int(csv_index))
            _add_reason(
                queue,
                csv_row,
                role,
                prepared_class,
                "minority_fine_label_meta_mapping",
                {"dominant_meta_class_number": majority},
            )

    timing_differences = 0
    action_text_mismatches = 0
    meta_text_mismatches = 0
    anvil_action_count = anvil_meta_count = 0
    anvil_paths = []
    for recording, (role, sequence) in role_sequences.items():
        path = labels_dir / f"{recording}.anvil"
        anvil_paths.append(path)
        tracks = parse_anvil(path)
        action_track = tracks["Action Label"]
        meta_track = tracks["Meta-Action Label"]
        source_rows = development[development["File"] == recording]
        if len(action_track) != len(source_rows) or len(meta_track) != len(source_rows):
            raise ValueError(f"{recording}: CSV/ANVIL segment count mismatch")
        anvil_action_count += len(action_track)
        anvil_meta_count += len(meta_track)
        for offset, ((csv_index, csv_row), action, meta) in enumerate(
            zip(source_rows.iterrows(), action_track, meta_track)
        ):
            if action["index"] != offset or meta["index"] != offset:
                raise ValueError(f"{recording}: ANVIL indices are not contiguous")
            action_text_mismatches += int(action["label"] != str(csv_row["Action_label"]))
            expected_meta = (
                f"[{int(csv_row['Meta_action_class_number'])}] "
                f"{csv_row['Meta_action_label']}"
            )
            meta_text_mismatches += int(meta["label"] != expected_meta)
            if not (
                np.isclose(action["start"], meta["start"], rtol=0.0, atol=1e-9)
                and np.isclose(action["end"], meta["end"], rtol=0.0, atol=1e-9)
            ):
                timing_differences += 1
                prepared_class = meta_to_class[int(csv_row["Meta_action_class_number"])]
                _add_reason(
                    queue,
                    csv_row,
                    role,
                    prepared_class,
                    "anvil_action_meta_timing_difference",
                    {
                        "action_start": action["start"],
                        "action_end": action["end"],
                        "meta_start": meta["start"],
                        "meta_end": meta["end"],
                    },
                )

    raw_overlap_pairs = []
    for recording, rows in development.groupby("File", sort=True):
        ordered = rows.sort_index()
        previous = None
        for csv_index, csv_row in ordered.iterrows():
            if (
                previous is not None
                and int(csv_row["Action_start_bvh_frame"])
                < int(previous[1]["Action_end_bvh_frame"])
            ):
                first_index, first_row = previous
                raw_overlap_pairs.append([int(first_index), int(csv_index)])
                for overlap_index, overlap_row in ((first_index, first_row), (csv_index, csv_row)):
                    role, _ = role_sequences[recording]
                    prepared_class = meta_to_class[int(overlap_row["Meta_action_class_number"])]
                    _add_reason(
                        queue,
                        overlap_row,
                        role,
                        prepared_class,
                        "raw_bvh_overlap",
                        {"paired_csv_rows": [int(first_index), int(csv_index)]},
                    )
            previous = (csv_index, csv_row)

    review_rows = []
    for csv_index in sorted(queue):
        item = queue[csv_index]
        item["reason_codes"] = ";".join(sorted(item["reason_codes"]))
        item["evidence"] = json.dumps(
            item["evidence"], sort_keys=True, separators=(",", ":")
        )
        review_rows.append(item)

    eligible_classes = []
    for class_id in sorted(class_labels):
        if class_id == background_id:
            continue
        fit = classes_by_role["fit"][str(class_id)]
        selection = classes_by_role["selection"][str(class_id)]
        if (
            fit["segments"] >= 40
            and len(fit["subjects"]) >= 4
            and selection["segments"] >= 20
        ):
            eligible_classes.append(class_id)
    frozen_target_families = [[2, 3], [4, 5], [8, 9]]
    if any(class_id not in eligible_classes for pair in frozen_target_families for class_id in pair):
        raise ValueError("a frozen target class no longer satisfies the support rule")

    counts = {
        "recordings": len(role_sequences),
        "updates": len(labels),
        "segments": len(development),
        "role_recordings": {role: role_stats[role]["recordings"] for role in role_stats},
        "role_updates": {role: role_stats[role]["updates"] for role in role_stats},
        "role_segments": {role: role_stats[role]["segments"] for role in role_stats},
        "stride_unobservable_segments": unobservable,
        "minority_fine_label_mappings": len(minority_rows),
        "anvil_timing_differences": timing_differences,
        "raw_overlaps": len(raw_overlap_pairs),
        "review_rows": len(review_rows),
    }
    mismatches = {
        key: {"expected": value, "actual": counts[key]}
        for key, value in EXPECTED.items()
        if counts[key] != value
    }
    source_paths = [classes_path, index_path, config_path, csv_path, data / "train.npz"]
    stream_paths = [data / sequence["stream"] for _, sequence in role_sequences.values()]
    bvh_paths = [skeleton_dir / f"{recording}.bvh" for recording in role_sequences]
    report = {
        "artifact_version": ARTIFACT_VERSION,
        "audit_id": AUDIT_ID,
        "scope": {
            "protocol_id": PROTOCOL_ID,
            "source_split": "train",
            "allowed_subjects": sorted({recording[:3] for recording in role_sequences}),
            "excluded_final_subjects": sorted(FINAL_SUBJECTS),
            "allowed_recordings": sorted(role_sequences),
            "protected_final_arrays_opened": False,
            "protected_final_media_opened": False,
            "opened_arrays": ["train.npz", *[f"streams/{name}.npz" for name in sorted(role_sequences)]],
        },
        "provenance": {
            "sources": [
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in source_paths
            ],
            "development_stream_manifest": manifest(stream_paths, data),
            "development_anvil_manifest": manifest(anvil_paths, data_root),
            "development_bvh_manifest": manifest(bvh_paths, data_root),
        },
        "class_map": classes,
        "roles": role_stats,
        "subjects": {
            subject: {
                "recordings": sorted(values["recordings"]),
                "updates": values["updates"],
                "segments": values["segments"],
            }
            for subject, values in sorted(subject_stats.items())
        },
        "recordings": dict(sorted(recording_stats.items())),
        "temporal_exposure": {
            "window_frames": WINDOW_FRAMES,
            "update_stride": UPDATE_STRIDE,
            "window_bucket_counts": dict(sorted(aggregate_buckets.items())),
            "transition_kind_counts": dict(sorted(aggregate_transitions.items())),
            "transition_pair_counts": dict(sorted(aggregate_pairs.items())),
        },
        "quality": {
            "prepared_endpoint_labels_match_train": endpoint_labels_match,
            "prepared_boundary_targets_match_train": boundary_targets_match,
            "csv_segments": len(development),
            "prepared_segments": sum(len(sequence["segments"]) for _, sequence in role_sequences.values()),
            "prepared_source_rows_unique": prepared_source_rows_unique,
            "prepared_source_rows_complete": prepared_source_rows_complete,
            "prepared_source_count_matches": prepared_source_count_matches,
            "prepared_recording_class_label_bounds_match_source": True,
            "anvil_action_segments": anvil_action_count,
            "anvil_meta_segments": anvil_meta_count,
            "action_text_mismatches": action_text_mismatches,
            "meta_text_mismatches": meta_text_mismatches,
            "anvil_action_meta_timing_differences": timing_differences,
            "fine_labels_with_multiple_meta_classes": int((action_meta_counts > 0).sum(axis=1).gt(1).sum()),
            "minority_fine_label_meta_mappings": len(minority_rows),
            "raw_bvh_overlap_pairs": raw_overlap_pairs,
            "downsample_adjacent_collisions": downsample_collisions,
            "downsample_different_class_collisions": downsample_different_class_collisions,
            "stride_unobservable_segments": unobservable,
            "review_queue_rows": len(review_rows),
        },
        "review_queue_summary": {
            "rows": len(review_rows),
            "reason_counts": dict(
                sorted(
                    Counter(
                        reason
                        for row in review_rows
                        for reason in row["reason_codes"].split(";")
                    ).items()
                )
            ),
            "disposition": "manual_review_only_no_automatic_relabeling",
        },
        "support_decision": {
            "rule": {
                "min_fit_segments": 40,
                "min_fit_subjects": 4,
                "min_selection_segments": 20,
            },
            "eligible_class_ids": eligible_classes,
            "frozen_target_families": [
                {
                    "class_ids": pair,
                    "labels": [class_labels[class_id] for class_id in pair],
                }
                for pair in frozen_target_families
            ],
            "selection_statistics_used_for_training": False,
        },
        "gate": {
            "registered_expected": EXPECTED,
            "actual": counts,
            "mismatches": mismatches,
            "passed": not mismatches
            and endpoint_labels_match
            and boundary_targets_match
            and prepared_source_rows_unique
            and prepared_source_rows_complete
            and prepared_source_count_matches
            and action_text_mismatches == 0
            and meta_text_mismatches == 0,
            "meaning": "audit is complete and reproducible; annotations are not declared clean",
        },
    }
    return report, review_rows


def canonical_json(report) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def canonical_csv(rows) -> str:
    from io import StringIO

    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=REVIEW_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def write_audit(report, review_rows, out: Path, review_queue: Path):
    out, review_queue = Path(out), Path(review_queue)
    out.parent.mkdir(parents=True, exist_ok=True)
    review_queue.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(canonical_json(report))
    review_queue.write_text(canonical_csv(review_rows))
