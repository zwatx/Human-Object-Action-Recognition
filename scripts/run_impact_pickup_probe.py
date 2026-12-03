"""Probe screwdriver versus part recognition on external labeled pickup updates."""

import argparse
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from cache_impact_front_features import archive_annotation, HANDS, JOINT_KEYS, STRIDE
from har.evidence import sha256_file, write_once_json
from train_impact_front import load_role, normalize, registered_roles, verified


DRIVERS = {"flat_head_screwdriver", "phillips_screwdriver", "torx_screwdriver"}
PARTS = {"M6_nut", "adapter_plate", "anti_vibration_handle", "bearing_plate", "bevel_gear",
         "drive_shaft", "gearbox_housing", "gearbox_housing_drive_shaft", "lever", "M4_nut",
         "screw", "spin_drive_shaft", "spring", "washer"}
ARMS = ("rgb", "hand", "rgb_and_hand")
PENALTIES = (.01, .1, 1.)
SOURCE = Path(__file__).resolve()


def samples(root, cache, manifest, selection, bindings, role):
    rgb, pose, _, _, records = load_role(cache, manifest, selection, bindings, role)
    pose = pose.reshape(len(pose), 2, len(JOINT_KEYS), 3)
    observations, labels, recordings = [], [], []
    with ZipFile(root / "annotations.zip") as archive:
        for row in records:
            name, start, stop = (row[key] for key in ("recording", "start", "stop"))
            annotation, frame_count, _ = archive_annotation(archive, name)
            if (frame_count + STRIDE - 1) // STRIDE != stop - start:
                raise ValueError("pickup labels and cache coverage disagree")
            nouns = {item["id"]: item["name"] for item in annotation["nouns"]}
            pickup = next(item["id"] for item in annotation["verbs"] if item["name"] == "pick_up")
            for segment in annotation["segments"]:
                noun = nouns.get(segment["noun"])
                if segment["verb"] != pickup or noun not in DRIVERS | PARTS:
                    continue
                side = HANDS.index(segment["entity"])
                lower = (segment["start_frame"] + STRIDE - 1) // STRIDE
                upper = segment["end_frame"] // STRIDE + 1
                if not 0 <= lower <= upper <= stop - start:
                    raise ValueError("invalid sampled pickup interval")
                for index in range(start + lower, start + upper):
                    current = pose[index, side]
                    prior = pose[max(start, index - 1), side]
                    both = (current[:, 2:3] > 0) & (prior[:, 2:3] > 0)
                    delta = (current[:, :2] - prior[:, :2]) * both
                    observations.append(np.concatenate((rgb[index], current.ravel(), delta.ravel())))
                    labels.append(int(noun in DRIVERS))
                    recordings.append(name)
    targets = np.array(labels, dtype=np.int64)
    if np.unique(targets).tolist() != [0, 1]:
        raise ValueError(f"missing pickup class in {role}")
    return np.stack(observations), targets, np.array(recordings), rgb.shape[1]


def inputs(data, arm):
    values = data[0].copy()
    rgb_width = data[3]
    if arm == "rgb":
        values[:, rgb_width:] = 0
    elif arm == "hand":
        values[:, :rgb_width] = 0
    return values


def metrics(labels, predicted, recordings):
    matrix = np.bincount(labels * 2 + predicted, minlength=4).reshape(2, 2)
    recalls = matrix.diagonal() / matrix.sum(axis=1)
    workers = np.array([name.split("_")[0] for name in recordings])
    return {"accuracy": float(np.mean(labels == predicted)), "balanced_accuracy": float(recalls.mean()),
            "recall_part": float(recalls[0]), "recall_screwdriver": float(recalls[1]),
            "confusion_part_then_screwdriver": matrix.tolist(),
            "worker_counts": {p: [int(np.sum((labels == predicted) & (workers == p))), int(np.sum(workers == p))]
                              for p in sorted(set(workers))}}


def choose(gradient, checkpoint, arm):
    training = inputs(gradient, arm)
    norm = normalize(training)
    x = (training - norm["mean"]) / norm["scale"]
    valid = (inputs(checkpoint, arm) - norm["mean"]) / norm["scale"]
    records, best = [], None
    for penalty in PENALTIES:
        model = LogisticRegression(C=penalty, class_weight="balanced", max_iter=1200, tol=1e-6)
        model.fit(x, gradient[1])
        if model.n_iter_[0] >= model.max_iter:
            raise ValueError(f"pickup model did not converge in {arm}")
        predicted = model.predict(valid)
        result = metrics(checkpoint[1], predicted, checkpoint[2])
        records.append({"C": penalty, "checkpoint_balanced_accuracy": result["balanced_accuracy"]})
        if best is None or records[-1]["checkpoint_balanced_accuracy"] > best[0]:
            coefficient = model.coef_[0]
            intercept = model.intercept_.item()
            np.testing.assert_array_equal(predicted, (valid @ coefficient + intercept > 0).astype(np.int64))
            best = records[-1]["checkpoint_balanced_accuracy"], {
                **norm, "coefficient": coefficient, "intercept": np.array(intercept),
                "C": np.array(penalty),
            }
    return best[1], records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "verify"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    cache = root / "cache"
    manifest, manifest_path, selection, bindings = registered_roles(root, cache)
    design = {"source_sha256": sha256_file(SOURCE),
              "base_trainer_sha256": sha256_file(SOURCE.with_name("train_impact_front.py")),
              "feature_manifest_sha256": sha256_file(manifest_path), "C": list(PENALTIES),
              "arms": list(ARMS), "selection": selection, "positive_nouns": sorted(DRIVERS),
              "part_nouns": sorted(PARTS), "scope": "external hand-frame performance conditional on annotated pickup and active hand"}
    registration = output / "registration.json"
    if args.command == "train" and not registration.exists():
        write_once_json(registration, design)
    if json.loads(registration.read_text()) != design:
        raise ValueError("pickup design drift")
    bind = sha256_file(registration)
    fits = output / "fits"
    if args.command == "train" and not fits.exists():
        gradient = samples(root, cache, manifest, selection, bindings, "gradient")
        checkpoint = samples(root, cache, manifest, selection, bindings, "checkpoint")
        with tempfile.TemporaryDirectory(dir=output) as temp, threadpool_limits(limits=2):
            ready = Path(temp) / "fits"
            ready.mkdir()
            receipts = {}
            for arm in ARMS:
                state, trace = choose(gradient, checkpoint, arm)
                path = ready / f"{arm}.npz"
                np.savez_compressed(path, **state)
                receipts[arm] = {"sha256": sha256_file(path), "trace": trace}
            write_once_json(ready / "receipt.json", {"registration_sha256": bind, "fits": receipts})
            ready.rename(fits)

    fit_receipt = fits / "receipt.json"
    receipts = json.loads(fit_receipt.read_text())
    if receipts["registration_sha256"] != bind or set(receipts["fits"]) != set(ARMS):
        raise ValueError("pickup fit provenance drift")
    paths = {arm: verified(fits / f"{arm}.npz", receipts["fits"][arm]["sha256"]) for arm in ARMS}
    states = {}
    for arm in ARMS:
        trace = receipts["fits"][arm]["trace"]
        if ([item["C"] for item in trace] != list(PENALTIES)
                or any(not 0 <= item["checkpoint_balanced_accuracy"] <= 1 for item in trace)):
            raise ValueError("pickup checkpoint grid drift")
        chosen = max(trace, key=lambda item: item["checkpoint_balanced_accuracy"])
        with np.load(paths[arm], allow_pickle=False) as saved:
            if set(saved.files) != {"mean", "scale", "coefficient", "intercept", "C"}:
                raise ValueError("unexpected pickup fit arrays")
            state = states[arm] = {key: saved[key] for key in saved.files}
        if (state["C"].item() != chosen["C"] or any(not np.isfinite(value).all() for value in state.values())
                or not (state["scale"] > 0).all()):
            raise ValueError("pickup checkpoint selection or normalization drift")
    if args.command == "verify":
        gradient = samples(root, cache, manifest, selection, bindings, "gradient")
        checkpoint = samples(root, cache, manifest, selection, bindings, "checkpoint")
        with threadpool_limits(limits=2):
            for arm in ARMS:
                repeated, trace = choose(gradient, checkpoint, arm)
                if trace != receipts["fits"][arm]["trace"]:
                    raise ValueError("repeated checkpoint grid drift")
                for key, value in repeated.items():
                    np.testing.assert_allclose(value, states[arm][key], atol=1e-10, rtol=1e-10)

    held = samples(root, cache, manifest, selection, bindings, "held")
    predictions = {}
    for arm, state in states.items():
        normalized = (inputs(held, arm) - state["mean"]) / state["scale"]
        logits = normalized @ state["coefficient"] + state["intercept"]
        if not np.isfinite(logits).all():
            raise ValueError("invalid pickup logit")
        predictions[arm] = (logits > 0).astype(np.int64)
    report = {
        "registration_sha256": bind, "fit_receipt_sha256": sha256_file(fit_receipt),
        "updates": len(held[1]), "recordings": len(set(held[2])),
        "models": {arm: metrics(held[1], v, held[2]) for arm, v in predictions.items()},
    }
    result = output / "evidence"
    if not result.exists() and args.command == "train":
        with tempfile.TemporaryDirectory(dir=output) as temp:
            ready = Path(temp) / "evidence"
            ready.mkdir()
            path = ready / "predictions.npz"
            np.savez_compressed(path, labels=held[1], recordings=held[2], **predictions)
            write_once_json(ready / "report.json", {**report, "predictions_sha256": sha256_file(path)})
            ready.rename(result)
    path = result / "predictions.npz"
    report_path = result / "report.json"
    if json.loads(report_path.read_text()) != {**report, "predictions_sha256": sha256_file(path)}:
        raise ValueError("recomputed pickup report drift")
    with np.load(path, allow_pickle=False) as saved:
        for key, value in {"labels": held[1], "recordings": held[2], **predictions}.items():
            np.testing.assert_array_equal(saved[key], value)
    if args.command == "verify":
        verification = result / "verification.json"
        marker = {"report_sha256": sha256_file(report_path), "replayed_exactly": True}
        if not verification.exists():
            write_once_json(verification, marker)
        if json.loads(verification.read_text()) != marker:
            raise ValueError("pickup verification drift")
    print(json.dumps(report["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
