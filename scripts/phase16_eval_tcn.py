"""Evaluate the registered Phase 16 temporal model on continuous streams."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from har.causal_seg import (
    MEMORY_UPDATES,
    UPDATE_STRIDE,
    WINDOW_FRAMES,
    CausalTCN,
    boundary_aware_decode,
    endpoint_targets,
)
from har.stream_eval import load_family_map, prediction_timeline
from har.stream_reporting import aggregate_stream_predictions
from har.protocol import (
    CALIBRATION_SUBJECTS,
    CLEAN_PROTOCOL_ID,
    SELECTION_SUBJECTS,
    clean_protocol_contract,
    protocol_contract,
)
from har.train import get_device


BOUNDARY_THRESHOLD = 0.5
DECODER_SUSTAIN = 2
DECODER_REFRACTORY = 1
EVAL_CHUNK_UPDATES = 24
DEFAULT_TARGET_CLASS_IDS = (2, 3, 8, 9)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_selection_protocol(config, embedding_config, sequence_index):
    protocol_id = (config.get("protocol") or {}).get("protocol_id")
    expected = (
        clean_protocol_contract(sequence_index)
        if protocol_id == CLEAN_PROTOCOL_ID
        else protocol_contract(sequence_index)
    )
    if config.get("protocol") != expected or embedding_config.get("protocol") != expected:
        raise ValueError("selection evaluation requires a clean development run")
    return expected


def validate_calibration_protocol(config, embedding_config, sequence_index):
    """Require the clean P13/P14 checkpoint contract before scoring calibration."""

    if (config.get("protocol") or {}).get("protocol_id") != CLEAN_PROTOCOL_ID:
        raise ValueError("calibration evaluation requires a clean calibration run")
    expected = clean_protocol_contract(sequence_index)
    if config.get("protocol") != expected or embedding_config.get("protocol") != expected:
        raise ValueError("calibration evaluation requires clean matching provenance")
    return expected


def validate_s3_calibration_contract(
    path, freeze_path, run, config, embedding_config, sequence_index
):
    """Bind calibration scoring to a fit-internal true-S3 frozen encoder."""

    contract_path = Path(path)
    freeze_path = Path(freeze_path)
    contract = json.loads(contract_path.read_text())
    freeze = json.loads(freeze_path.read_text())
    if (
        contract.get("artifact_version") != 1
        or contract.get("lane") != "true_s3_joint_bone_velocity"
        or contract.get("checkpoint_is_fit_internal") is not True
        or contract.get("calibration_used_for_training_or_selection") is not False
        or contract.get("calibration_recordings")
        != [row["recording"] for row in sequence_index["splits"]["calibration"]]
        or embedding_config.get("s3_contract_sha256") != sha256(contract_path)
        or config.get("seed") != embedding_config.get("s3_seed")
        or freeze.get("kind") != "true_s3_seed_freeze"
        or freeze.get("seed") != config.get("seed")
        or freeze.get("prepared_contract_sha256") != sha256(contract_path)
        or freeze.get("temporal_best_sha256") != sha256(Path(run) / "best.pt")
    ):
        raise ValueError("true-S3 calibration contract drifted")
    return {
        "protocol_id": contract["protocol_id"],
        "checkpoint_role": "fit_internal",
        "fit_recordings": contract["fit_recordings"],
        "checkpoint_recordings": contract["checkpoint_recordings"],
        "calibration_recordings": contract["calibration_recordings"],
        "calibration_used_for_training_or_selection": False,
    }


def validate_winner_freeze(path, config):
    """Bind protected P15/P16 evaluation to the frozen calibration winner."""

    try:
        frozen = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("winner freeze is unavailable") from exc
    recipe = frozen.get("recipe")
    expected = {
        "stride": int(config["update_stride"]),
        "target_weight": float(config.get("target_weight", 1.0)),
        "consistency_weight": float(config.get("consistency_weight", 0.0)),
    }
    expected_key = (
        f"stride{expected['stride']}_target{expected['target_weight']:g}_"
        f"consistency{expected['consistency_weight']:g}"
    )
    if (
        frozen.get("artifact_version") != 1
        or frozen.get("kind") != "har_b40_campaign_freeze"
        or frozen.get("decision") != "evaluate_winner_once"
        or frozen.get("protected_final_authorized") is not True
        or frozen.get("allowed_evaluations_per_seed") != 1
        or frozen.get("recipe_key") != expected_key
        or not isinstance(recipe, dict)
        or any(recipe.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("winner freeze does not authorize this temporal recipe")
    return frozen


def resolve_device(name):
    if name == "auto":
        return get_device()
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    return torch.device(name)


def target_class_metrics(labels, predictions, target_class_ids):
    """Return deterministic per-class and macro F1 for the registered targets."""

    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    if labels.shape != predictions.shape:
        raise ValueError("target metric labels and predictions must align")
    rows = {}
    scores = []
    for class_id in target_class_ids:
        support = int(np.count_nonzero(labels == class_id))
        predicted = int(np.count_nonzero(predictions == class_id))
        true_positive = int(
            np.count_nonzero((labels == class_id) & (predictions == class_id))
        )
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        denominator = 2 * true_positive + false_positive + false_negative
        score = 2 * true_positive / denominator if denominator else 0.0
        rows[str(class_id)] = {
            "f1": score,
            "precision": true_positive / predicted if predicted else 0.0,
            "recall": true_positive / support if support else 0.0,
            "support": support,
            "predicted": predicted,
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
        }
        scores.append(score)
    return {"macro_f1": float(np.mean(scores)), "per_class": rows}


def campaign_metric_summary(metrics, target_metrics, by_subject):
    """Map the full stream report to the stable campaign-runner schema."""

    short = metrics["recall_by_duration_bucket"]
    detected = short["lt_1s"]["detected"] + short["1_to_2s"]["detected"]
    segments = short["lt_1s"]["segments"] + short["1_to_2s"]["segments"]
    return {
        "frame_accuracy": metrics["frame_accuracy"],
        "frame_macro_f1": metrics["frame_macro_f1"],
        "f1_50": metrics["f1_50"],
        "edit_score": metrics["edit_score"],
        "background_false_positive_rate": metrics["bg_fp_rate"],
        "short_action_recall": detected / segments if segments else 0.0,
        "target_macro_f1": target_metrics["macro_f1"],
        "per_class_f1": {
            class_id: row["f1"]
            for class_id, row in target_metrics["per_class"].items()
        },
        "by_subject": by_subject,
    }


def evaluation_subjects(split):
    """Map an evaluation role to its only permitted development subjects."""

    if split == "calibration":
        return CALIBRATION_SUBJECTS
    if split in ("selection", "winner_only"):
        return SELECTION_SUBJECTS
    if split == "final":
        return None
    raise ValueError(f"unknown evaluation split: {split}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--split",
        choices=("calibration", "selection", "winner_only", "final"),
        default="final",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--campaign-metrics-out", default=None)
    parser.add_argument("--winner-freeze", default=None)
    parser.add_argument("--s3-contract", default=None)
    parser.add_argument("--s3-freeze", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    data = Path(args.data)
    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((run / "config.json").read_text())
    if args.seed is not None and args.seed != config.get("seed"):
        raise ValueError("evaluation seed does not match the temporal run")
    if args.split == "winner_only":
        if args.seed is None:
            raise ValueError("winner-only evaluation requires the frozen run seed")
        if args.winner_freeze is None or not Path(args.winner_freeze).is_file():
            raise ValueError("winner-only evaluation requires a frozen winner recipe")
        validate_winner_freeze(args.winner_freeze, config)
    elif args.winner_freeze is not None:
        raise ValueError("--winner-freeze is only valid with --split winner_only")
    embedding_config = json.loads((data / "embedding_config.json").read_text())
    update_stride = int(config.get("update_stride", UPDATE_STRIDE))
    memory_updates = int(config.get("memory_updates", MEMORY_UPDATES))
    window_frames = int(embedding_config.get("window", WINDOW_FRAMES))
    if int(embedding_config.get("stride", UPDATE_STRIDE)) != update_stride:
        raise ValueError("temporal run and embeddings use different update grids")
    boundary_tolerance_updates = max(1, round(15 / update_stride))
    decoder_sustain = int(config.get("decoder_sustain_updates", DECODER_SUSTAIN))
    decoder_refractory = int(
        config.get("decoder_refractory_updates", DECODER_REFRACTORY)
    )
    index_path = data / "sequence_index.json"
    if config.get("sequence_index_sha256") and sha256(index_path) != config["sequence_index_sha256"]:
        raise ValueError("temporal run sequence index hash changed")
    index = json.loads(index_path.read_text())
    development_protocol = None
    if args.s3_contract is not None:
        if (
            args.split != "calibration"
            or args.winner_freeze is not None
            or args.s3_freeze is None
        ):
            raise ValueError("true-S3 contract is only valid for calibration")
        development_protocol = validate_s3_calibration_contract(
            args.s3_contract,
            args.s3_freeze,
            run,
            config,
            embedding_config,
            index,
        )
    elif args.s3_freeze is not None:
        raise ValueError("--s3-freeze requires --s3-contract")
    elif args.split == "calibration":
        development_protocol = validate_calibration_protocol(
            config, embedding_config, index
        )
    elif args.split == "winner_only":
        development_protocol = validate_calibration_protocol(
            config, embedding_config, index
        )
    elif args.split == "selection":
        development_protocol = validate_selection_protocol(
            config, embedding_config, index
        )
    source_data = Path(embedding_config["source_data"])
    classes = json.loads((data / "classes.json").read_text())
    if len(classes) != 14 or classes[-1]["label"] != "background":
        raise ValueError("Phase 16 class contract drifted")
    action_classes = classes[:-1]
    background_id = len(classes) - 1
    family_of = load_family_map(source_data, action_classes)
    source_split = (
        "calibration"
        if args.s3_contract is not None
        else (
            "train"
            if args.split in ("calibration", "selection", "winner_only")
            else "val"
        )
    )
    all_sequences = index["splits"][source_split]
    subjects = evaluation_subjects(args.split)
    sequences = (
        [row for row in all_sequences if row["recording"][:3] in subjects]
        if subjects is not None
        else all_sequences
    )
    if subjects is not None and {
        row["recording"][:3] for row in sequences
    } != set(subjects):
        raise ValueError(f"{args.split} split is missing required subjects")
    split_path = data / f"{source_split}.npz"
    if source_split == "train" and config.get("embedding_artifact_sha256"):
        if sha256(split_path) != config["embedding_artifact_sha256"]:
            raise ValueError("temporal run train embedding hash changed")
    checkpoint = run / "best.pt"
    completion = run / "complete.json"
    if completion.is_file():
        receipt = json.loads(completion.read_text())
        if sha256(checkpoint) != receipt.get("best_checkpoint_sha256"):
            raise ValueError("temporal checkpoint hash changed")
    with np.load(split_path, allow_pickle=False) as values:
        embeddings = np.asarray(values["embeddings"])
        labels = np.asarray(values["y"])
        boundary_targets = np.asarray(values["boundary"])

    device = resolve_device(args.device)
    model = CausalTCN(
        num_classes=config["num_classes"],
        input_dim=config["input_dim"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        dilations=config["dilations"],
        kernel_size=config["kernel_size"],
        expected_memory_updates=memory_updates,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()

    class_probability_sequences = []
    boundary_probability_sequences = []

    with torch.no_grad():
        for sequence in sequences:
            start, stop = sequence["start"], sequence["stop"]
            recording_embeddings = torch.from_numpy(
                embeddings[start:stop]
            ).unsqueeze(0).to(device)
            class_parts = []
            boundary_parts = []
            state = None
            for chunk_start in range(0, recording_embeddings.shape[1], EVAL_CHUNK_UPDATES):
                chunk = recording_embeddings[
                    :, chunk_start : chunk_start + EVAL_CHUNK_UPDATES
                ]
                class_logits, boundary_logits, state = model.forward_stream(chunk, state)
                class_parts.append(class_logits)
                boundary_parts.append(boundary_logits)
            class_probabilities = torch.cat(class_parts, dim=1).softmax(-1)[0].cpu().numpy()
            boundary_probabilities = torch.cat(boundary_parts, dim=1).sigmoid()[0].cpu().numpy()

            class_probability_sequences.append(class_probabilities)
            boundary_probability_sequences.append(boundary_probabilities)

    metrics, per_recording = aggregate_stream_predictions(
        source_data,
        sequences,
        class_probability_sequences,
        boundary_probability_sequences,
        boundary_targets,
        len(action_classes),
        family_of,
        background_id,
        update_stride=update_stride,
        sustain=decoder_sustain,
        boundary_threshold=BOUNDARY_THRESHOLD,
        boundary_tolerance_updates=boundary_tolerance_updates,
        decoder_refractory_updates=decoder_refractory,
        window_frames=window_frames,
    )

    flat_class_probabilities = np.concatenate(class_probability_sequences)
    flat_boundary_probabilities = np.concatenate(boundary_probability_sequences)
    decoded_sequences = [
        boundary_aware_decode(
            class_probabilities,
            boundary_probabilities,
            sustain=decoder_sustain,
            boundary_threshold=BOUNDARY_THRESHOLD,
            refractory_updates=decoder_refractory,
        )
        for class_probabilities, boundary_probabilities in zip(
            class_probability_sequences, boundary_probability_sequences
        )
    ]
    decoded = np.concatenate(decoded_sequences)
    selected_labels = np.concatenate(
        [labels[int(row["start"]):int(row["stop"])] for row in sequences]
    )
    selected_boundaries = np.concatenate(
        [
            boundary_targets[int(row["start"]):int(row["stop"])]
            for row in sequences
        ]
    )
    if not (
        len(flat_class_probabilities)
        == len(flat_boundary_probabilities)
        == len(decoded)
        == len(selected_labels)
        == len(selected_boundaries)
    ):
        raise ValueError("prediction artifact arrays are not aligned")
    expected_labels = []
    expected_boundaries = []
    frame_labels = []
    frame_predictions = []
    frame_rows_by_subject = {}
    for sequence, sequence_decoded in zip(sequences, decoded_sequences):
        with np.load(source_data / sequence["stream"], allow_pickle=False) as stream:
            gt = np.asarray(stream["gt"])
            ends = np.asarray(stream["ends"])
            stream_labels, stream_boundaries = endpoint_targets(gt, ends, background_id)
        expected_labels.append(stream_labels)
        expected_boundaries.append(stream_boundaries)
        deployed = prediction_timeline(
            len(gt),
            ends,
            np.where(sequence_decoded == background_id, -1, sequence_decoded),
        )
        comparable_labels = np.where(gt < 0, background_id, gt)
        comparable_predictions = np.where(deployed < 0, background_id, deployed)
        frame_labels.append(comparable_labels)
        frame_predictions.append(comparable_predictions)
        subject = sequence["recording"][:3]
        subject_rows = frame_rows_by_subject.setdefault(
            subject, {"labels": [], "predictions": []}
        )
        subject_rows["labels"].append(comparable_labels)
        subject_rows["predictions"].append(comparable_predictions)
    if not np.array_equal(selected_labels, np.concatenate(expected_labels)):
        raise ValueError("cached endpoint labels disagree with source stream targets")
    if not np.array_equal(selected_boundaries, np.concatenate(expected_boundaries)):
        raise ValueError("cached boundary targets disagree with source stream targets")
    lengths = [int(row["stop"]) - int(row["start"]) for row in sequences]
    prediction_path = out / "stream_predictions.npz"
    np.savez_compressed(
        prediction_path,
        artifact_version=np.int64(1),
        class_probabilities=flat_class_probabilities.astype(np.float32, copy=False),
        boundary_probabilities=flat_boundary_probabilities.astype(np.float32, copy=False),
        decoded_class_ids=decoded.astype(np.int64, copy=False),
        target_class_ids=selected_labels.astype(np.int64, copy=False),
        boundary_targets=selected_boundaries.astype(np.float32, copy=False),
        sequence_starts=np.cumsum([0] + lengths[:-1], dtype=np.int64),
        sequence_stops=np.cumsum(lengths, dtype=np.int64),
        source_sequence_starts=np.asarray(
            [row["start"] for row in sequences], dtype=np.int64
        ),
        source_sequence_stops=np.asarray(
            [row["stop"] for row in sequences], dtype=np.int64
        ),
        sequence_recordings=np.asarray([row["recording"] for row in sequences], dtype="U"),
        background_id=np.int64(background_id),
    )
    report = {
        "run": args.run,
        "dataset": "inhard",
        "data": embedding_config["source_data"],
        "embedding_data": args.data,
        "split": (
            f"train_subject_{args.split}"
            if args.split in ("calibration", "selection", "winner_only")
            else "xsubject"
        ),
        "window": window_frames,
        "stride": update_stride,
        "causal_memory_updates": memory_updates,
        "causal_memory_frames": memory_updates * update_stride,
        "sustain": decoder_sustain,
        "thresholds": [0.0],
        "boundary_tol_sec": 0.5,
        "boundary_tolerance_updates": boundary_tolerance_updates,
        "boundary_threshold": BOUNDARY_THRESHOLD,
        "decoder_sustain": decoder_sustain,
        "decoder_refractory_updates": decoder_refractory,
        "recordings": len(sequences),
        "source_artifact_version": int(embedding_config["artifact_version"]),
        "source_checkpoint_sha256": embedding_config["source_checkpoint_sha256"],
        "temporal_checkpoint_sha256": sha256(run / "best.pt"),
        "protocol": development_protocol,
        "prediction_artifact": {
            "artifact_version": 1,
            "path": prediction_path.name,
            "sha256": sha256(prediction_path),
            "updates": int(len(selected_labels)),
            "experts": ["temporal"],
            "class_ids": "0..13_background_last",
            "alignment": (
                f"flattened sequence_index {source_split} slices in listed order"
            ),
        },
        "metrics": [metrics],
        "per_recording": per_recording,
    }
    target_class_ids = tuple(config.get("target_class_ids", DEFAULT_TARGET_CLASS_IDS))
    target_metrics = target_class_metrics(
        np.concatenate(frame_labels), np.concatenate(frame_predictions), target_class_ids
    )
    by_subject = {}
    for subject, rows in sorted(frame_rows_by_subject.items()):
        subject_metrics = target_class_metrics(
            np.concatenate(rows["labels"]),
            np.concatenate(rows["predictions"]),
            target_class_ids,
        )
        by_subject[subject] = {
            "target_macro_f1": subject_metrics["macro_f1"],
        }
    campaign_metrics = campaign_metric_summary(metrics, target_metrics, by_subject)
    report["target_class_metrics"] = target_metrics
    report["campaign_metrics"] = campaign_metrics
    (out / "stream_report.json").write_text(json.dumps(report, indent=2))
    campaign_metrics_path = (
        Path(args.campaign_metrics_out)
        if args.campaign_metrics_out is not None
        else out / "campaign_metrics.json"
    )
    campaign_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    campaign_metrics_path.write_text(
        json.dumps(
            {
                "artifact_version": 1,
                "evaluation_role": args.split,
                "split": args.split,
                "seed": config.get("seed"),
                "protected_final_opened": args.split in ("winner_only", "final"),
                "winner_freeze_sha256": (
                    sha256(Path(args.winner_freeze))
                    if args.winner_freeze is not None
                    else None
                ),
                "subjects": sorted(frame_rows_by_subject),
                "target_class_ids": list(target_class_ids),
                "s3_freeze_sha256": (
                    sha256(Path(args.s3_freeze))
                    if args.s3_freeze is not None
                    else None
                ),
                "metrics": campaign_metrics,
            },
            indent=2,
        )
    )
    print(json.dumps(metrics, indent=2))
    print("wrote", out / "stream_report.json")


if __name__ == "__main__":
    main()
