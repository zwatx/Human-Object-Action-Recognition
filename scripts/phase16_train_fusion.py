"""Train a small reliability-gated RGB adapter without final-val selection."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from har.protocol import CALIBRATION_SUBJECTS, FUSION_FIT_SUBJECTS, SELECTION_SUBJECTS, sequence_indices
from har.reliability_fusion import RGBExpert, ReliabilityFusionGate, fusion_cross_entropy
from har.stream_eval import load_family_map
from har.train import get_device


def fusion_families(source_data, classes):
    family_of = load_family_map(source_data, classes[:-1])
    grouped = {}
    for class_id, family in family_of.items():
        grouped.setdefault(family, []).append(class_id)
    families = tuple(tuple(sorted(values)) for _, values in sorted(grouped.items()))
    if not families or any(len(family) < 2 for family in families):
        raise ValueError("fusion requires nontrivial class families")
    return families


def delay_rgb(features, availability, fresh, sequences, delay):
    if delay < 0:
        raise ValueError("RGB delay must be nonnegative")
    features = np.asarray(features).copy()
    availability = np.asarray(availability).copy()
    fresh = np.asarray(fresh).copy()
    if delay == 0:
        return features, availability, fresh
    source_features = features.copy()
    source_availability = availability.copy()
    source_fresh = fresh.copy()
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        length = stop - start
        prefix = min(delay, length)
        features[start : start + prefix] = 0
        availability[start : start + prefix] = False
        fresh[start : start + prefix] = False
        if delay < length:
            features[start + delay : stop] = source_features[start : stop - delay]
            availability[start + delay : stop] = source_availability[start : stop - delay]
            fresh[start + delay : stop] = source_fresh[start : stop - delay]
    return features, availability, fresh


def fit_temperature(logits, labels):
    logits = logits.detach()
    labels = labels.detach()
    log_temperature = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature], lr=0.2, max_iter=50, line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_temperature.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().clamp(-4.0, 4.0).exp().item())


def probabilities(rgb_model, arrays, device, batch_size=1024):
    rgb_model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(arrays), batch_size):
            batch = torch.from_numpy(arrays[start : start + batch_size]).to(device)
            outputs.append(rgb_model(batch).cpu())
    return torch.cat(outputs)


def gate_loss_and_accuracy(
    gate,
    skeleton_raw,
    skeleton_reliability,
    rgb_probabilities,
    boundaries,
    availability,
    fresh,
    labels,
    indices,
    device,
    batch_size,
    optimizer=None,
    dropout=0.0,
    generator=None,
):
    training = optimizer is not None
    gate.train(training)
    order = indices[torch.randperm(len(indices), generator=generator)] if training else indices
    total_loss = correct = count = 0
    for start in range(0, len(order), batch_size):
        current = order[start : start + batch_size]
        batch_availability = availability[current].clone()
        if training and dropout:
            dropped = torch.rand(len(current), generator=generator) < dropout
            batch_availability &= ~dropped
        current = current.to(device)
        batch_availability = batch_availability.to(device)
        if training:
            optimizer.zero_grad()
        fused, _ = gate(
            skeleton_raw[current],
            rgb_probabilities[current],
            boundaries[current],
            batch_availability,
            fresh[current],
            reliability_skeleton_probabilities=skeleton_reliability[current],
            reliability_rgb_probabilities=rgb_probabilities[current],
        )
        loss = fusion_cross_entropy(fused, labels[current])
        if training:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * len(current)
        correct += int((fused.argmax(1) == labels[current]).sum())
        count += len(current)
    return {"loss": total_loss / count, "accuracy": correct / count, "rows": count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rgb-epochs", type=int, default=30)
    parser.add_argument("--gate-epochs", type=int, default=60)
    parser.add_argument("--rgb-delay-updates", type=int, default=0)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    if min(args.rgb_epochs, args.gate_epochs) < 1:
        raise ValueError("training epochs must be positive")
    if not 0.0 <= args.modality_dropout < 1.0:
        raise ValueError("modality dropout must be in [0,1)")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_config = json.loads((data / "fusion_config.json").read_text())
    source_data = Path(cache_config["source_data"])
    classes = json.loads((data / "classes.json").read_text())
    sequences = json.loads((data / "sequence_index.json").read_text())["splits"]["train"]
    families = fusion_families(source_data, classes)
    with np.load(data / "train.npz", allow_pickle=False) as values:
        skeleton_logits = np.asarray(values["skeleton_logits"])
        boundary_logits = np.asarray(values["boundary_logits"])
        rgb_features = np.asarray(values["rgb_features"])
        availability = np.asarray(values["availability"])
        fresh = np.asarray(values["fresh_detection"])
        labels = np.asarray(values["y"])
    rgb_features, availability, fresh = delay_rgb(
        rgb_features, availability, fresh, sequences, args.rgb_delay_updates
    )
    fit_indices = sequence_indices(sequences, FUSION_FIT_SUBJECTS)
    calibration_indices = sequence_indices(sequences, CALIBRATION_SUBJECTS)
    selection_indices = sequence_indices(sequences, SELECTION_SUBJECTS)
    if set(fit_indices) & set(calibration_indices) or set(fit_indices) & set(selection_indices):
        raise ValueError("fusion subject folds overlap")
    device = get_device() if args.device == "auto" else torch.device(args.device)

    rgb_model = RGBExpert(cache_config["rgb_dim"], len(classes)).to(device)
    fit_labels = labels[fit_indices]
    counts = np.bincount(fit_labels, minlength=len(classes)).clip(min=1)
    class_weights = torch.from_numpy(np.sqrt(counts.sum() / counts)).float().to(device)
    class_weights /= class_weights.mean()
    rgb_dataset = TensorDataset(
        torch.from_numpy(rgb_features[fit_indices]), torch.from_numpy(fit_labels)
    )
    rgb_loader = DataLoader(
        rgb_dataset, batch_size=256, shuffle=True, generator=generator
    )
    rgb_optimizer = torch.optim.AdamW(rgb_model.parameters(), lr=1e-3, weight_decay=1e-4)
    rgb_history = []
    for epoch in range(args.rgb_epochs):
        rgb_model.train()
        total = correct = rows = 0
        started = time.time()
        for features, current_labels in rgb_loader:
            features, current_labels = features.to(device), current_labels.to(device)
            rgb_optimizer.zero_grad()
            logits = rgb_model(features)
            loss = F.cross_entropy(logits, current_labels, weight=class_weights)
            loss.backward()
            rgb_optimizer.step()
            total += float(loss.item()) * len(features)
            correct += int((logits.argmax(1) == current_labels).sum())
            rows += len(features)
        row = {"epoch": epoch, "loss": total / rows, "accuracy": correct / rows, "seconds": time.time() - started}
        rgb_history.append(row)
        print(f"rgb {epoch:02d} loss {row['loss']:.4f} acc {row['accuracy']:.4f}")
    torch.save(rgb_model.state_dict(), out / "rgb.pt")

    rgb_logits_cpu = probabilities(rgb_model, rgb_features, device)
    skeleton_logits_cpu = torch.from_numpy(skeleton_logits)
    labels_cpu = torch.from_numpy(labels).long()
    calibration = torch.from_numpy(calibration_indices)
    rgb_temperature = fit_temperature(
        rgb_logits_cpu[calibration].to(device), labels_cpu[calibration].to(device)
    )
    skeleton_temperature = fit_temperature(
        skeleton_logits_cpu[calibration].to(device), labels_cpu[calibration].to(device)
    )
    skeleton_raw = skeleton_logits_cpu.softmax(1).to(device)
    skeleton_reliability = (skeleton_logits_cpu / skeleton_temperature).softmax(1).to(device)
    rgb_probabilities = (rgb_logits_cpu / rgb_temperature).softmax(1).to(device)
    boundary_probabilities = torch.from_numpy(boundary_logits).sigmoid().to(device)
    availability_tensor = torch.from_numpy(availability).bool()
    fresh_tensor = torch.from_numpy(fresh).bool().to(device)
    labels_tensor = labels_cpu.to(device)
    family_classes = set(value for family in families for value in family)
    fit_family = torch.as_tensor(
        [index for index in fit_indices if labels[index] in family_classes], dtype=torch.long
    )
    selection_family = torch.as_tensor(
        [index for index in selection_indices if labels[index] in family_classes], dtype=torch.long
    )
    gate = ReliabilityFusionGate(families).to(device)
    gate_optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-4)
    best_selection = float("inf")
    gate_history = []
    for epoch in range(args.gate_epochs):
        fit_row = gate_loss_and_accuracy(
            gate, skeleton_raw, skeleton_reliability, rgb_probabilities,
            boundary_probabilities, availability_tensor, fresh_tensor, labels_tensor,
            fit_family, device, 512, gate_optimizer, args.modality_dropout, generator,
        )
        selection_row = gate_loss_and_accuracy(
            gate, skeleton_raw, skeleton_reliability, rgb_probabilities,
            boundary_probabilities, availability_tensor, fresh_tensor, labels_tensor,
            selection_family, device, 1024,
        )
        gate_history.append({"epoch": epoch, "fit": fit_row, "selection": selection_row})
        if selection_row["loss"] < best_selection:
            best_selection = selection_row["loss"]
            torch.save(gate.state_dict(), out / "gate_best.pt")
        print(
            f"gate {epoch:02d} fit {fit_row['loss']:.4f} "
            f"select {selection_row['loss']:.4f} acc {selection_row['accuracy']:.4f}"
        )
    torch.save(gate.state_dict(), out / "gate_last.pt")
    config = {
        "model": "reliability_factorized_fusion",
        "data": args.data,
        "seed": args.seed,
        "families": [list(family) for family in families],
        "rgb_dim": cache_config["rgb_dim"],
        "num_classes": len(classes),
        "rgb_hidden_dim": 256,
        "gate_hidden_dim": 16,
        "rgb_epochs": args.rgb_epochs,
        "gate_epochs": args.gate_epochs,
        "rgb_delay_updates": args.rgb_delay_updates,
        "modality_dropout": args.modality_dropout,
        "rgb_temperature": rgb_temperature,
        "skeleton_temperature_for_reliability": skeleton_temperature,
        "fit_subjects": sorted(FUSION_FIT_SUBJECTS),
        "calibration_subjects": sorted(CALIBRATION_SUBJECTS),
        "selection_subjects": sorted(SELECTION_SUBJECTS),
        "checkpoint_metric": "P15/P16 family-row cross-entropy",
        "final_xsubject_validation_used_for_training_or_selection": False,
        "source_temporal_checkpoint_sha256": cache_config["source_temporal_checkpoint_sha256"],
        "fusion_cache_config": cache_config,
        "modality_dropout_behavior": (
            "hard fallback rows have zero gate gradient; dropout is stochastic "
            "gate-sample removal, not learned missing-modality imputation"
        ),
        "device": str(device),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    (out / "history.json").write_text(
        json.dumps({"rgb": rgb_history, "gate": gate_history}, indent=2)
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
