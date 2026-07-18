#!/usr/bin/env python3
"""Run the Phase 27 calibration-only existing-evidence object-memory screen."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from har.evidence import atomic_write_json, sha256_file
from har.local_rgb_expert import CONTEXT_UPDATES, causal_context_indices
from har.structured_contract import load_contract
from har.structured_reporting import structured_component_metrics
from phase18_train_temporal_rgb import ContextRGB


ARTIFACT_VERSION = 1
EXPERIMENT = "phase27_object_memory_existing_evidence_screen"
CALIBRATION_SUBJECTS = ("P13", "P14")
CALIBRATION_RECORDINGS = ("P13_R02", "P14_R01", "P14_R02")
PROTECTED_FINAL_SUBJECTS = ("P02", "P05", "P06", "P07")
SELECTION_SUBJECTS = ("P15", "P16")
VERB_FAMILIES = {
    "take": (2, 6, 8, 11),
    "put_down": (3, 7, 9, 12),
}
CLASS_TO_FAMILY = {
    class_id: family
    for family, class_ids in VERB_FAMILIES.items()
    for class_id in class_ids
}
CONTROL_SEED = 270027
CALIBRATION_KEYS = {
    "artifact_version",
    "features",
    "class_probabilities",
    "boundary_probabilities",
    "decoded_class_ids",
    "decoded_age_seconds",
    "target_progress",
    "target_remaining_seconds",
    "active_mask",
    "completion_targets",
    "target_class_ids",
    "boundary_targets",
    "update_frames",
    "sequence_starts",
    "sequence_stops",
    "sequence_recordings",
    "background_id",
}


def _array_sha256(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii") + b"\0")
    digest.update(np.asarray(value.shape, dtype="<i8").tobytes())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _recording_rows(starts, stops, recordings, length):
    starts = np.asarray(starts, dtype=np.int64)
    stops = np.asarray(stops, dtype=np.int64)
    recordings = np.asarray(recordings)
    if (
        starts.shape != (3,)
        or stops.shape != (3,)
        or recordings.tolist() != list(CALIBRATION_RECORDINGS)
        or starts.tolist() != [0, 912, 1561]
        or stops.tolist() != [912, 1561, 2090]
        or int(stops[-1]) != length
    ):
        raise ValueError("Phase 27 requires the exact P13/P14 calibration rows")
    return [
        {
            "recording": str(recording),
            "start": int(start),
            "stop": int(stop),
        }
        for recording, start, stop in zip(recordings, starts, stops)
    ]


def load_phase25_calibration(path: Path, config_path: Path, index_path: Path) -> dict:
    """Load only the Phase 25 calibration artifact and validate its role boundary."""

    config = json.loads(config_path.read_text())
    index = json.loads(index_path.read_text())
    if (
        config.get("artifact_version") != 1
        or config.get("experiment") != "phase25_causal_action_progress"
        or config.get("cached_roles") != ["fit", "calibration"]
        or config.get("excluded_roles") != ["selection", "final"]
        or config.get("calibration_subjects") != list(CALIBRATION_SUBJECTS)
        or set(config.get("excluded_subjects", []))
        != set(SELECTION_SUBJECTS + PROTECTED_FINAL_SUBJECTS)
    ):
        raise ValueError("Phase 25 calibration role contract drifted")
    calibration_index = index.get("roles", {}).get("calibration")
    if not isinstance(calibration_index, list) or [
        row.get("recording") for row in calibration_index
    ] != list(CALIBRATION_RECORDINGS):
        raise ValueError("Phase 25 calibration sequence index drifted")
    if any(
        row.get("role") != "calibration"
        or row.get("subject") not in CALIBRATION_SUBJECTS
        for row in calibration_index
    ):
        raise ValueError("Phase 25 sequence index includes a non-calibration role")

    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != CALIBRATION_KEYS:
            raise ValueError("Phase 25 calibration array schema drifted")
        arrays = {name: np.asarray(values[name]).copy() for name in values.files}
    if int(arrays["artifact_version"].item()) != 1:
        raise ValueError("Phase 25 calibration artifact version drifted")
    length = 2090
    expected_shapes = {
        "class_probabilities": (length, 14),
        "boundary_probabilities": (length,),
        "decoded_class_ids": (length,),
        "target_class_ids": (length,),
        "boundary_targets": (length,),
        "update_frames": (length,),
    }
    if any(arrays[name].shape != shape for name, shape in expected_shapes.items()):
        raise ValueError("Phase 25 calibration arrays do not align")
    if int(arrays["background_id"].item()) != 13:
        raise ValueError("Phase 25 background class drifted")
    if not np.isfinite(arrays["boundary_probabilities"]).all():
        raise ValueError("Phase 25 boundary probabilities are not finite")
    sequences = _recording_rows(
        arrays["sequence_starts"],
        arrays["sequence_stops"],
        arrays["sequence_recordings"],
        length,
    )
    for expected, observed in zip(calibration_index, sequences):
        if (
            int(expected.get("start", -1)) != observed["start"]
            or int(expected.get("stop", -1)) != observed["stop"]
        ):
            raise ValueError("Phase 25 calibration slices drifted")
    arrays["sequences"] = sequences
    arrays["protocol"] = config["protocol"]
    arrays["source_sequence_index_sha256"] = config[
        "source_sequence_index_sha256"
    ]
    return arrays


def load_calibration_rgb(
    root: Path,
    sequences: list[dict],
    update_frames: np.ndarray,
    source_sequence_index_sha256: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Open exactly the three registered calibration RGB feature artifacts."""

    features, availability = [], []
    provenance = {}
    for sequence in sequences:
        recording = sequence["recording"]
        if recording not in CALIBRATION_RECORDINGS:
            raise ValueError("Phase 27 refuses non-calibration RGB artifacts")
        path = root / f"{recording}.npz"
        sidecar_path = root / f"{recording}.json"
        sidecar = json.loads(sidecar_path.read_text())
        start, stop = sequence["start"], sequence["stop"]
        if (
            sidecar.get("artifact_version") != 1
            or sidecar.get("recording") != recording
            or sidecar.get("role") != "calibration"
            or sidecar.get("causal") is not True
            or sidecar.get("updates") != stop - start
            or sidecar.get("prefix_check", {}).get("passed") is not True
            or sidecar.get("source", {}).get("sequence_index_sha256")
            != source_sequence_index_sha256
        ):
            raise ValueError(f"{recording}: localized RGB provenance drifted")
        with np.load(path, allow_pickle=False) as values:
            frame_cls = np.asarray(values["frame_cls"])
            available = np.asarray(values["available"])
            ends = np.asarray(values["ends"])
            update_times = np.asarray(values["update_rgb_times"])
            upper_bounds = np.asarray(values["frame_time_upper_bounds"])
        rows = stop - start
        if (
            frame_cls.shape != (rows, 2, 768)
            or available.shape != (rows, 2)
            or ends.shape != (rows,)
            or update_times.shape != (rows,)
            or upper_bounds.shape != (rows, 2)
            or not np.isfinite(frame_cls).all()
            or not np.array_equal(ends, update_frames[start:stop])
            or np.any(upper_bounds > update_times[:, None] + 1e-9)
        ):
            raise ValueError(f"{recording}: localized RGB arrays drifted")
        features.append(frame_cls.reshape(rows, 1536).astype(np.float32))
        availability.append(available.all(axis=1))
        provenance[recording] = {
            "artifact_sha256": sha256_file(path),
            "sidecar_sha256": sha256_file(sidecar_path),
            "updates": rows,
        }
    return np.concatenate(features), np.concatenate(availability), provenance


def infer_ordered_posteriors(
    features: np.ndarray,
    sequences: list[dict],
    run: Path,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, dict]:
    """Apply the frozen Phase 21 ordered-CLS expert without scoring selection."""

    config_path = run / "config.json"
    config = json.loads(config_path.read_text())
    checkpoint_path = run / "best.pt"
    normalization_path = run / "normalization.npz"
    role = config.get("n3_role_contract", {})
    if (
        config.get("artifact_version") != 1
        or config.get("experiment") != "phase21_isolated_local_rgb"
        or config.get("arm") != "ordered_cls"
        or config.get("seed") != 0
        or config.get("feature_dim") != 1536
        or config.get("context_updates") != CONTEXT_UPDATES
        or config.get("hidden_dim") != 128
        or config.get("dropout") != 0.2
        or config.get("transform_contract")
        != "two_full_cls_tokens_oldest_to_newest_v1"
        or role.get("checkpoint_role") != "calibration"
        or role.get("checkpoint_subjects") != list(CALIBRATION_SUBJECTS)
        or role.get("protected_final_arrays_opened") is not False
        or config.get("best_checkpoint_sha256") != sha256_file(checkpoint_path)
        or config.get("normalization_sha256") != sha256_file(normalization_path)
    ):
        raise ValueError("Phase 21 ordered-CLS run contract drifted")
    with np.load(normalization_path, allow_pickle=False) as values:
        if set(values.files) != {"mean", "std"}:
            raise ValueError("Phase 21 normalization schema drifted")
        mean = np.asarray(values["mean"], dtype=np.float32)
        std = np.asarray(values["std"], dtype=np.float32)
    if (
        features.ndim != 2
        or features.shape[1] != 1536
        or mean.shape != (1536,)
        or std.shape != (1536,)
        or np.any(std <= 0)
    ):
        raise ValueError("Phase 21 ordered-CLS normalization is incompatible")
    normalized = ((features - mean) / std).astype(np.float32, copy=False)
    contexts = causal_context_indices(sequences, len(normalized))
    model = ContextRGB(1536, 14, hidden_dim=128, dropout=0.2).to(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(normalized), batch_size):
            source = contexts[start : start + batch_size]
            batch = np.zeros((len(source), CONTEXT_UPDATES, 1536), dtype=np.float32)
            valid = source >= 0
            batch[valid] = normalized[source[valid]]
            logits, _ = model(torch.from_numpy(batch).to(device))
            outputs.append(torch.softmax(logits, dim=1).cpu().numpy())
    probabilities = np.concatenate(outputs).astype(np.float32, copy=False)
    if probabilities.shape != (2090, 14) or not np.isfinite(probabilities).all():
        raise ValueError("Phase 27 RGB posteriors do not align")
    return probabilities, {
        "source_run": run.as_posix(),
        "config_sha256": sha256_file(config_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "normalization_sha256": sha256_file(normalization_path),
        "arm": "ordered_cls",
        "seed": 0,
        "feature_contract": "two_full_cls_tokens_oldest_to_newest_v1",
    }


def _segment_slices(decoded: np.ndarray, sequences: list[dict]):
    decoded = np.asarray(decoded, dtype=np.int64)
    for sequence in sequences:
        start, stop = sequence["start"], sequence["stop"]
        cursor = start
        while cursor < stop:
            end = cursor + 1
            while end < stop and decoded[end] == decoded[cursor]:
                end += 1
            yield sequence["recording"], cursor, end
            cursor = end


def shuffled_within_predicted_segments(
    probabilities: np.ndarray,
    decoded: np.ndarray,
    sequences: list[dict],
    seed: int = CONTROL_SEED,
) -> np.ndarray:
    """Deterministically permute the same posterior rows inside frozen segments."""

    probabilities = np.asarray(probabilities, dtype=np.float32)
    shuffled = probabilities.copy()
    for recording, start, stop in _segment_slices(decoded, sequences):
        if stop - start < 2:
            continue
        token = f"{seed}\0{recording}\0{start}\0{stop}".encode("ascii")
        local_seed = int.from_bytes(hashlib.sha256(token).digest()[:8], "little")
        order = np.random.default_rng(local_seed).permutation(stop - start)
        shuffled[start:stop] = probabilities[start:stop][order]
    return shuffled


def posterior_rows_preserved_within_segments(
    original: np.ndarray,
    shuffled: np.ndarray,
    decoded: np.ndarray,
    sequences: list[dict],
) -> bool:
    """Verify that the control moved no posterior row across a frozen segment."""

    original = np.asarray(original, dtype=np.float32)
    shuffled = np.asarray(shuffled, dtype=np.float32)
    if original.shape != shuffled.shape:
        return False
    for _, start, stop in _segment_slices(decoded, sequences):
        source_rows = sorted(row.tobytes() for row in original[start:stop])
        control_rows = sorted(row.tobytes() for row in shuffled[start:stop])
        if source_rows != control_rows:
            return False
    return True


def object_memory_predictions(
    skeleton: np.ndarray,
    rgb_probabilities: np.ndarray,
    availability: np.ndarray,
    sequences: list[dict],
) -> np.ndarray:
    """Refine only the object inside each frozen Take/Put-down prediction run."""

    skeleton = np.asarray(skeleton, dtype=np.int64)
    probabilities = np.asarray(rgb_probabilities, dtype=np.float32)
    availability = np.asarray(availability, dtype=bool)
    if (
        skeleton.ndim != 1
        or probabilities.shape != (len(skeleton), 14)
        or availability.shape != skeleton.shape
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("object-memory inputs do not align")
    output = skeleton.copy()
    for _, start, stop in _segment_slices(skeleton, sequences):
        family = CLASS_TO_FAMILY.get(int(skeleton[start]))
        if family is None:
            continue
        class_ids = np.asarray(VERB_FAMILIES[family], dtype=np.int64)
        memory = np.zeros(len(class_ids), dtype=np.float64)
        observed = False
        for row in range(start, stop):
            if availability[row]:
                memory += probabilities[row, class_ids]
                observed = True
            if observed:
                output[row] = int(class_ids[int(np.argmax(memory))])
    return output


def _recording_vector(sequences: list[dict], length: int) -> np.ndarray:
    recordings = np.empty(length, dtype="U7")
    for sequence in sequences:
        recordings[sequence["start"] : sequence["stop"]] = sequence["recording"]
    return recordings


def _metric_row(labels, predictions, recordings, contract):
    result = structured_component_metrics(labels, predictions, recordings, contract)
    diagnostic = result["object_diagnostic"]
    tuple_row = result["decomposed_meta_action_tuple"]["pooled"]
    accuracy = diagnostic["object_accuracy_given_correct_verb"]
    if accuracy is None or tuple_row["macro_f1"] is None:
        raise ValueError("Phase 27 metric slice has no supported object updates")
    return {
        "eligible_updates": diagnostic["eligible_updates"],
        "correct_verb_updates": diagnostic["correct_verb_updates"],
        "object_accuracy_given_correct_verb": accuracy,
        "same_verb_object_confusion": 1.0 - accuracy,
        "exact_tuple_accuracy": tuple_row["accuracy"],
        "exact_tuple_macro_f1": tuple_row["macro_f1"],
    }


def score_predictions(labels, predictions, recordings, contract):
    output = {
        "pooled": _metric_row(labels, predictions, recordings, contract),
        "by_subject": {},
    }
    for subject in CALIBRATION_SUBJECTS:
        selected = np.char.startswith(recordings, subject)
        output["by_subject"][subject] = _metric_row(
            labels[selected], predictions[selected], recordings[selected], contract
        )
    return output


def gate_rows(metrics: dict, controls: dict) -> tuple[dict, dict]:
    baseline, ordered, shuffled = (
        metrics["skeleton"], metrics["ordered_memory"], metrics["segment_shuffle"]
    )
    by_subject = {}
    for subject in CALIBRATION_SUBJECTS:
        base = baseline["by_subject"][subject]
        candidate = ordered["by_subject"][subject]
        control = shuffled["by_subject"][subject]
        by_subject[subject] = {
            "object_accuracy_vs_skeleton": (
                candidate["object_accuracy_given_correct_verb"]
                - base["object_accuracy_given_correct_verb"]
            ),
            "same_verb_confusion_reduction_vs_skeleton": (
                base["same_verb_object_confusion"]
                - candidate["same_verb_object_confusion"]
            ),
            "object_accuracy_vs_segment_shuffle": (
                candidate["object_accuracy_given_correct_verb"]
                - control["object_accuracy_given_correct_verb"]
            ),
        }
    deltas = {
        "by_subject": by_subject,
        "pooled_exact_tuple_f1_vs_skeleton": (
            ordered["pooled"]["exact_tuple_macro_f1"]
            - baseline["pooled"]["exact_tuple_macro_f1"]
        ),
    }
    gates = {
        "object_accuracy_both_subjects_at_least_plus_0_05": all(
            row["object_accuracy_vs_skeleton"] >= 0.05
            for row in by_subject.values()
        ),
        "same_verb_confusion_both_subjects_at_least_minus_0_03": all(
            row["same_verb_confusion_reduction_vs_skeleton"] >= 0.03
            for row in by_subject.values()
        ),
        "pooled_exact_tuple_f1_at_least_plus_0_02": (
            deltas["pooled_exact_tuple_f1_vs_skeleton"] >= 0.02
        ),
        "ordered_beats_shuffle_both_subjects_at_least_plus_0_03": all(
            row["object_accuracy_vs_segment_shuffle"] >= 0.03
            for row in by_subject.values()
        ),
        "temporal_and_boundary_bytes_identical": all(
            controls[name]
            for name in (
                "temporal_decoded_bytes_identical",
                "boundary_probability_bytes_identical",
                "boundary_target_bytes_identical",
            )
        ),
        "missing_rgb_equals_skeleton": controls["missing_rgb_equals_skeleton"],
        "verb_family_immutable": controls["verb_family_immutable"],
    }
    return deltas, gates


def run_screen(args) -> dict:
    progress_path = Path(args.progress)
    progress_root = progress_path.parent
    phase25 = load_phase25_calibration(
        progress_path, progress_root / "config.json", progress_root / "sequence_index.json"
    )
    sequences = phase25["sequences"]
    features, availability, rgb_provenance = load_calibration_rgb(
        Path(args.local_rgb),
        sequences,
        phase25["update_frames"],
        phase25["source_sequence_index_sha256"],
    )
    device = torch.device(args.device)
    rgb_probabilities, model_provenance = infer_ordered_posteriors(
        features, sequences, Path(args.rgb_run), device, args.batch_size
    )
    skeleton = phase25["decoded_class_ids"]
    temporal_snapshot = skeleton.copy()
    boundary_probability_snapshot = phase25["boundary_probabilities"].copy()
    boundary_target_snapshot = phase25["boundary_targets"].copy()
    ordered = object_memory_predictions(skeleton, rgb_probabilities, availability, sequences)
    shuffled_probabilities = shuffled_within_predicted_segments(
        rgb_probabilities, skeleton, sequences
    )
    shuffle_rows_preserved = posterior_rows_preserved_within_segments(
        rgb_probabilities, shuffled_probabilities, skeleton, sequences
    )
    if not shuffle_rows_preserved:
        raise ValueError("Phase 27 segment shuffle moved posterior rows across segments")
    shuffled = object_memory_predictions(
        skeleton, shuffled_probabilities, availability, sequences
    )
    missing = object_memory_predictions(
        skeleton, rgb_probabilities, np.zeros_like(availability), sequences
    )

    family_immutable = True
    for candidate in (ordered, shuffled):
        for base, refined in zip(skeleton, candidate):
            if int(base) not in CLASS_TO_FAMILY:
                family_immutable &= int(base) == int(refined)
            else:
                family_immutable &= (
                    CLASS_TO_FAMILY[int(base)] == CLASS_TO_FAMILY.get(int(refined))
                )
    controls = {
        "temporal_decoded_bytes_identical": (
            _array_sha256(skeleton) == _array_sha256(temporal_snapshot)
        ),
        "boundary_probability_bytes_identical": (
            _array_sha256(phase25["boundary_probabilities"])
            == _array_sha256(boundary_probability_snapshot)
        ),
        "boundary_target_bytes_identical": (
            _array_sha256(phase25["boundary_targets"])
            == _array_sha256(boundary_target_snapshot)
        ),
        "missing_rgb_equals_skeleton": np.array_equal(missing, skeleton),
        "verb_family_immutable": bool(family_immutable),
    }
    recordings = _recording_vector(sequences, len(skeleton))
    contract = load_contract(Path(args.contract))
    metrics = {
        "skeleton": score_predictions(
            phase25["target_class_ids"], skeleton, recordings, contract
        ),
        "ordered_memory": score_predictions(
            phase25["target_class_ids"], ordered, recordings, contract
        ),
        "segment_shuffle": score_predictions(
            phase25["target_class_ids"], shuffled, recordings, contract
        ),
    }
    deltas, gates = gate_rows(metrics, controls)
    passed = sum(gates.values())
    failed = len(gates) - passed
    decision = (
        "continue_object_memory_bounded_screen"
        if failed == 0
        else "stop_object_memory_at_existing_evidence_screen"
    )
    manifest = {
        "artifact_version": ARTIFACT_VERSION,
        "experiment": EXPERIMENT,
        "status": "screen_passed" if failed == 0 else "complete_negative_result",
        "decision": decision,
        "protocol": {
            "source_role": "calibration",
            "subjects": list(CALIBRATION_SUBJECTS),
            "recordings": list(CALIBRATION_RECORDINGS),
            "updates": len(skeleton),
            "selection_arrays_opened": False,
            "protected_final_arrays_opened": False,
            "protected_final_media_opened": False,
            "new_extraction_performed": False,
        },
        "candidate": {
            **model_provenance,
            "memory": "causal_cumulative_posterior_within_frozen_predicted_segment",
            "allowed_verb_families": {
                name: list(values) for name, values in VERB_FAMILIES.items()
            },
            "temporal_source": "phase25_frozen_decoded_class_ids",
        },
        "controls": {
            "segment_shuffle": {
                "kind": "deterministic_within_frozen_predicted_segment",
                "seed": CONTROL_SEED,
                "same_posterior_rows": bool(shuffle_rows_preserved),
            },
            "identity": controls,
        },
        "metrics": metrics,
        "deltas": deltas,
        "gate_checks": {**gates, "passed": passed, "failed": failed, "total": len(gates)},
        "input_sha256": {
            "phase24_contract": sha256_file(Path(args.contract)),
            "phase25_calibration": sha256_file(progress_path),
            "phase25_config": sha256_file(progress_root / "config.json"),
            "phase25_sequence_index": sha256_file(progress_root / "sequence_index.json"),
            "rgb_config": model_provenance["config_sha256"],
            "rgb_checkpoint": model_provenance["checkpoint_sha256"],
            "rgb_normalization": model_provenance["normalization_sha256"],
            "calibration_rgb": rgb_provenance,
            "temporal_decoded_array": _array_sha256(skeleton),
            "boundary_probability_array": _array_sha256(
                phase25["boundary_probabilities"]
            ),
            "boundary_target_array": _array_sha256(phase25["boundary_targets"]),
        },
    }
    atomic_write_json(Path(args.out), manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--progress", default="data/phase25_progress_dev_s0/calibration.npz"
    )
    parser.add_argument("--local-rgb", default="data/phase21_local_rgb")
    parser.add_argument("--rgb-run", default="outputs/phase21/n3_ordered_cls_s0")
    parser.add_argument("--contract", default="docs/inhard_structured_contract_v1.json")
    parser.add_argument("--out", default="docs/phase27_results_manifest.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    manifest = run_screen(args)
    print(json.dumps({
        "decision": manifest["decision"],
        "metrics": manifest["metrics"],
        "deltas": manifest["deltas"],
        "gate_checks": manifest["gate_checks"],
    }, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
