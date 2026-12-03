"""Run a matched fit-only probe of wrist orientation absent from the 21-joint input."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

import audit_fit_kinematics as audit
from evaluate_causal_benchmark import BACKGROUND, CLASS_COUNT, checked_hash, score, source_recordings
from har.bvh import BVH
from har.causal_seg import endpoint_targets
from har.evidence import sha256_file, write_once_json
from summarize_causal_benchmark import verify_pooled, verify_recording
from train_causal_benchmark_heads import fit_head, make_model, select_rows


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "outputs/causal_benchmark_20261125/embeddings"
PAYLOAD = audit.MANIFEST.parents[1]
BASE_PLAN = ROOT / "configs/causal_temporal_benchmark_20261125.json"
AUDIT_SHA = "0b663e2f4c784da54fbf95c275849064ffe1ef1d8534b70400ab0fb313670976"
SOURCES = (
    "scripts/run_causal_palm_probe.py", "scripts/audit_fit_kinematics.py",
    "scripts/train_causal_benchmark_heads.py", "scripts/evaluate_causal_benchmark.py",
    "scripts/summarize_causal_benchmark.py", "src/har/bvh.py", "src/har/causal_seg.py",
    "src/har/stream_eval.py", "src/har/protocol.py", "src/har/evidence.py",
)
WORKERS = ("P03", "P04", "P08", "P09", "P10", "P12")
ARMS = ("embedding", "kinematics", "palm_orientation")
RECIPE = {"features": "current", "history": "long", "prior_strength": 0.0}
SEED = 16403
EPOCHS = 60


def checked_path(path, digest):
    if path.resolve() != path:
        raise ValueError(f"unexpected symlink at {path}")
    checked_hash(path, digest)
    return path


def features(raw_path, source, ends, names, archived_windows):
    joints, _, values, dt = audit.read_motion(raw_path)
    step = source["bvh_decimation_step"]
    end_raw = ends * step
    if (dt != source["bvh_frame_time_seconds"]
            or not np.array_equal(end_raw, np.arange(15 * step, len(values), 15 * step))):
        raise ValueError("raw trajectory and registered clock disagree")
    oldest = np.maximum(0, end_raw - (archived_windows.shape[2] - 1) * step)
    keep = np.unique(np.concatenate([end_raw, end_raw - step, oldest, [0]]))
    selected = values[keep].reshape(len(keep), -1)
    positions, _ = audit.fk(joints, values[keep])
    production = BVH(joints, selected.astype("f4"), dt).world_positions()
    row = np.searchsorted(keep, end_raw)
    origin = np.searchsorted(keep, oldest)
    ix = {joint.name: i for i, joint in enumerate(joints)}
    body = [ix[name] for name in names]
    expected = production[row][:, body] - production[origin, ix["Hips"]][:, None]
    actual = archived_windows[:, :, -1].transpose(0, 2, 1)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4)
    max_error = float(np.abs(actual - expected).max())

    endpoint = positions[row]
    lateral = endpoint[:, ix["LeftShoulder"]] - endpoint[:, ix["RightShoulder"]]
    lateral[:, 1] = 0
    lateral = audit.unit(lateral)
    up = np.broadcast_to([0, 1, 0], lateral.shape)
    torso = np.stack((lateral, up, np.cross(lateral, up)), axis=1)
    start = positions[0, ix["Hips"]]
    motion = [lateral[:, [0, 2]], (endpoint[:, ix["Hips"]] - start)[:, [0, 2]]]
    palm = []
    for side in ("Left", "Right"):
        wrist = ix[f"{side}Hand"]
        previous = positions[np.searchsorted(keep, end_raw - step), wrist]
        velocity = (endpoint[:, wrist] - previous) / (step * dt)
        motion.append(audit.apply(torso, velocity))
        rays = [endpoint[:, ix[f"{side}Hand{digit}1"]] - endpoint[:, wrist]
                for digit in ("Middle", "Index", "Pinky")]
        basis, quality = audit.palm_basis(*rays, side)
        if np.any(quality < .3):
            raise ValueError("degenerate palm basis")
        palm.extend(audit.apply(torso, basis[:, :, axis]) for axis in (0, 2))
    result = np.concatenate([*motion, *palm], axis=1).astype(np.float32)
    if result.shape != (len(ends), 22) or not np.isfinite(result).all():
        raise ValueError("invalid palm feature matrix")
    return result, max_error


def make_inputs(output):
    output.mkdir(parents=True, exist_ok=True)
    original = json.loads(checked_path(audit.MANIFEST, audit.PIN).read_text())
    previous = json.loads(checked_path(audit.OUT, AUDIT_SHA).read_text())
    plan = json.loads(BASE_PLAN.read_text())
    payload = json.loads(checked_path(PAYLOAD / "payload_receipt.json", plan["payload_receipt_sha256"]).read_text())
    known = payload["files"]
    names = json.loads(checked_path(PAYLOAD / "parents.json", known["parents.json"]).read_text())["names"]
    embed_receipt = json.loads(checked_path(BENCHMARK / "receipt.json",
        "30e21addb68ae0cadf1f41f9ddea1b598f3d8903bf6354b74ea123e80c8fd7e1").read_text())
    if embed_receipt["plan_sha256"] != sha256_file(BASE_PLAN):
        raise ValueError("unexpected source benchmark plan")
    paths = {
        ROOT / "work/har-research-20261125/payload/windows.npy": known["windows.npy"],
        BENCHMARK / "embeddings_s0.npy": embed_receipt["embedding_sha256"]["embeddings_s0.npy"],
    }
    windows, embeddings = (np.load(checked_path(path, digest), allow_pickle=False, mmap_mode="r")
                           for path, digest in paths.items())
    old_rows = [row for row in audit.fit_rows(original) if previous["recordings"][row["recording"]]["raw"]]
    if len(old_rows) != 12 or {row["subject"] for row in old_rows} != set(WORKERS):
        raise ValueError("unexpected audited fit subset")
    receipts = original["provenance"]["source_receipts"]
    inputs = {"recordings": [], "reference_sha256": audit.PIN, "audit_sha256": AUDIT_SHA,
              "parent_plan_sha256": sha256_file(BASE_PLAN),
              "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCES},
              "array_sha256": {str(path.relative_to(ROOT)): digest for path, digest in paths.items()}}
    values, cursor = [], 0
    rows = []
    for row in old_rows:
        name = row["recording"]
        source = receipts[name]
        raw = previous["recordings"][name]["raw"]
        raw_path = checked_path(audit.recording_path(audit.SKELETON, name, ".bvh"), raw["sha256"])
        stream = audit.recording_path(audit.STREAMS, name, ".npz")
        ends = audit.stream_grid(stream, row, source)
        old_slice = slice(row["start"], row["stop"])
        cues, parity_error = features(raw_path, source, ends, names, windows[old_slice])
        values.append(np.concatenate([embeddings[old_slice], cues], axis=1))
        rows.append({**row, "start": cursor, "stop": cursor + len(ends)})
        cursor += len(ends)
        inputs["recordings"].append({"name": name, "raw_sha256": raw["sha256"], "stream_sha256":
                                     source["stream_sha256"], "rows": len(ends), "pose_parity_max": parity_error})
        print(f"{name}: {len(ends)} causal endpoints, pose parity {parity_error:.4g}", flush=True)
    if cursor != 8240:
        raise ValueError("incomplete audited update grid")
    records = source_recordings({"recordings": rows, "provenance": {
        "source_receipts": {row["recording"]: receipts[row["recording"]] for row in rows}}}, audit.STREAMS)
    splits = []
    for i, held in enumerate(WORKERS):
        checkpoint = WORKERS[(i + 1) % len(WORKERS)]
        splits.append((
            [r for r in records if r["subject"] not in (held, checkpoint)],
            [r for r in records if r["subject"] == checkpoint],
            [r for r in records if r["subject"] == held],
        ))
    return np.concatenate(values), records, splits, {**plan, "epochs": EPOCHS}, {
        **inputs, "seed": SEED, "epochs": EPOCHS, "arms": list(ARMS),
        "folds": [{role: [r["recording"] for r in subset] for role, subset in
                   zip(("gradient", "checkpoint", "held"), fold, strict=True)} for fold in splits],
        "features": "256 b0 embeddings, 10 endpoint heading/displacement/velocity, 12 endpoint palm axes",
        "scope": "twelve FIT recordings and six workers exposed to the frozen encoder",
        "authorizes_promotion": False,
    }


def publish_fit(folder, plan, inputs, records, split, labels, boundaries, identity):
    folder.parent.mkdir(parents=True, exist_ok=True)
    report, state, evidence = fit_head(plan, RECIPE, SEED, (inputs, None, labels, boundaries), records, split)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        ready = Path(temp) / "fit"
        ready.mkdir()
        torch.save(state, ready / "head.pt")
        np.savez_compressed(ready / "held.npz", **evidence)
        write_once_json(ready / "receipt.json", {
            **identity, **report, "weights_sha256": sha256_file(ready / "head.pt"),
            "held_sha256": sha256_file(ready / "held.npz"),
        })
        ready.rename(folder)


def replay_fit(folder, plan, inputs, split, labels, identity):
    gradient, checkpoint, held = split
    receipt_path = folder / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if ({key: receipt[key] for key in identity} != identity
            or receipt["gradient_recordings"] != [r["recording"] for r in gradient]
            or receipt["checkpoint_recordings"] != [r["recording"] for r in checkpoint]
            or receipt["calibration_recordings"] != [r["recording"] for r in held]
            or len(receipt["history"]) != EPOCHS or not np.isfinite(
                [[row["train_loss"], row["checkpoint_loss"]] for row in receipt["history"]]).all()
            or receipt["best_epoch"] != int(np.argmin([row["checkpoint_loss"] for row in receipt["history"]]))):
        raise ValueError("invalid palm fit receipt")
    model = make_model(RECIPE, plan, inputs.shape[1], CLASS_COUNT).eval()
    weights = checked_path(folder / "head.pt", receipt["weights_sha256"])
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    evidence = checked_path(folder / "held.npz", receipt["held_sha256"])
    with np.load(evidence, allow_pickle=False) as saved, torch.inference_mode():
        fit_rows = select_rows(inputs, gradient)
        mean = fit_rows.mean(0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(fit_rows.std(0, dtype=np.float64), 1e-4).astype(np.float32)
        np.testing.assert_array_equal(saved["feature_mean"], mean)
        np.testing.assert_array_equal(saved["feature_scale"], scale)
        np.testing.assert_array_equal(saved["labels"], select_rows(labels, held))
        streamed = []
        for row in held:
            state = None
            features = inputs[row["start"]:row["stop"]]
            for sample in torch.from_numpy((features - mean) / scale):
                logits, _, state = model.forward_stream(sample[None, None], state)
                streamed.append(logits[0, 0].numpy())
        streamed = np.stack(streamed)
        np.testing.assert_allclose(streamed, saved["logits"], rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(streamed.argmax(1), saved["logits"].argmax(1))
    return streamed.argmax(1), sha256_file(receipt_path)


def run(output, verify):
    values, records, splits, plan, registration = make_inputs(output)
    path = output / "registration.json"
    if not path.exists() and not verify:
        write_once_json(path, registration)
    if json.loads(path.read_text()) != registration:
        raise ValueError("palm registration changed")
    digest = sha256_file(path)
    labels = np.concatenate([r["labels"] for r in records])
    boundaries = np.concatenate([endpoint_targets(r["truth"], r["ends"], BACKGROUND)[1] for r in records])
    result = {}
    for arm, stop in zip(ARMS, (256, 266, 278), strict=True):
        inputs = values.copy()
        inputs[:, stop:] = 0
        predictions = np.full(len(labels), -1, dtype=np.int64)
        receipts = {}
        for split in splits:
            held = split[2]
            worker = held[0]["subject"]
            folder = output / arm / worker
            identity = {"arm": arm, "held_subject": worker, "registration_sha256": digest}
            if not folder.exists() and not verify:
                publish_fit(folder, plan, inputs, records, split, labels, boundaries, identity)
            held_predictions, receipts[worker] = replay_fit(folder, plan, inputs, split, labels, identity)
            cursor = 0
            for row in held:
                start, stop = row["start"], row["stop"]
                predictions[start:stop] = held_predictions[cursor:cursor + stop - start]
                cursor += stop - start
            print(f"{arm} {worker}: replay verified", flush=True)

        if (predictions < 0).any():
            raise ValueError("incomplete held predictions")
        targets = plan["target_classes"]
        by_recording = [predictions[row["start"]:row["stop"]] for row in records]
        metrics = score(records, by_recording, targets)
        for row, decisions, row_metrics in zip(records, by_recording, metrics["per_recording"], strict=True):
            verify_recording(row, decisions, row_metrics, targets)
        verify_pooled(metrics["metrics"], metrics["per_recording"], labels, predictions, targets)
        result[arm] = {"fit_receipts_sha256": receipts, **metrics}
    report = {
        "registration_sha256": digest, "all_recordings_streamed": True, "arms": result, "promotion": "none",
    }
    path = output / "report.json"
    if not path.exists() and not verify:
        write_once_json(path, report)
    if json.loads(path.read_text()) != json.loads(json.dumps(report, allow_nan=False)):
        raise ValueError("palm report differs from replay")
    if verify:
        receipt = {"report_sha256": sha256_file(path), "fits": len(ARMS) * len(WORKERS),
                   "exact_streamed_predictions": True}
        target = output / "verification.json"
        if not target.exists():
            write_once_json(target, receipt)
        if json.loads(target.read_text()) != receipt:
            raise ValueError("palm verification receipt changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.output.resolve(), args.verify)
