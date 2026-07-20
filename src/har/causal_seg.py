"""Causal temporal segmentation primitives for the registered Phase 16 branch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


WINDOW_FRAMES = 45
UPDATE_STRIDE = 15
MEMORY_UPDATES = 12
CHUNK_BODY_UPDATES = 24
TCN_DILATIONS = (1, 2, 3)
TCN_KERNEL_SIZE = 3
TRANSITION_KINDS = (
    "background_to_action",
    "action_to_background",
    "action_to_action",
)


def _validate_timeline_grid(gt, ends):
    gt = np.asarray(gt, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if gt.ndim != 1 or ends.ndim != 1:
        raise ValueError("gt and ends must be one-dimensional")
    if len(ends) and (ends[0] < 0 or ends[-1] >= len(gt)):
        raise ValueError("update timestamps are outside the ground-truth timeline")
    if len(ends) > 1 and np.any(np.diff(ends) <= 0):
        raise ValueError("update timestamps must be strictly increasing")
    return gt, ends


def endpoint_targets(gt, ends, background_id):
    """Return endpoint class ids and transition-interval targets.

    ``ends`` are causal update timestamps on the frame timeline. The first
    transition interval starts at frame zero; each later interval starts at the
    preceding update. Action/background and action/action changes both count.
    """

    gt, ends = _validate_timeline_grid(gt, ends)

    labels = np.where(gt[ends] < 0, background_id, gt[ends]).astype(np.int64)
    boundaries = np.zeros(len(ends), dtype=np.float32)
    previous = 0
    for index, end in enumerate(ends):
        interval = gt[previous : end + 1]
        boundaries[index] = float(
            len(interval) > 1 and np.any(interval[1:] != interval[:-1])
        )
        previous = int(end)
    return labels, boundaries


def typed_transition_targets(gt, ends):
    """Return multi-hot transition types observed since each causal update.

    An update interval may contain multiple transitions, so onset, offset, and
    action-to-action changes are independent targets rather than one categorical
    label. Background is represented by any negative timeline value.
    """

    gt, ends = _validate_timeline_grid(gt, ends)
    targets = np.zeros((len(ends), len(TRANSITION_KINDS)), dtype=np.float32)
    previous = 0
    for index, end in enumerate(ends):
        interval = gt[previous : end + 1]
        for before, after in zip(interval[:-1], interval[1:]):
            if before < 0 <= after:
                targets[index, 0] = 1.0
            elif before >= 0 > after:
                targets[index, 1] = 1.0
            elif before >= 0 and after >= 0 and before != after:
                targets[index, 2] = 1.0
        previous = int(end)
    return targets


def transition_events(gt, ends):
    """Return exact frame-level state changes assigned to causal updates."""

    gt, ends = _validate_timeline_grid(gt, ends)
    events = []
    for frame in np.flatnonzero(gt[1:] != gt[:-1]) + 1:
        update = int(np.searchsorted(ends, frame, side="left"))
        if update >= len(ends):
            continue
        before, after = int(gt[frame - 1]), int(gt[frame])
        if before < 0 <= after:
            kind = TRANSITION_KINDS[0]
        elif before >= 0 > after:
            kind = TRANSITION_KINDS[1]
        else:
            kind = TRANSITION_KINDS[2]
        events.append(
            {
                "frame": int(frame),
                "update": update,
                "before": before,
                "after": after,
                "kind": kind,
            }
        )
    return events


def window_context_buckets(gt, ends, window=WINDOW_FRAMES):
    """Classify trailing windows without conflating background and actions."""

    gt, ends = _validate_timeline_grid(gt, ends)
    if window < 1:
        raise ValueError("window must be positive")
    buckets = np.empty(len(ends), dtype="U24")
    for index, end in enumerate(ends):
        start = max(0, int(end) - window + 1)
        states = np.unique(gt[start : end + 1])
        action_count = np.count_nonzero(states >= 0)
        has_background = np.any(states < 0)
        if action_count == 0:
            bucket = "background_only"
        elif action_count >= 2:
            bucket = "multiple_action"
        elif has_background:
            bucket = "background_plus_action"
        else:
            bucket = "single_action_only"
        buckets[index] = bucket
    return buckets


def mixed_action_window_mask(gt, ends, window=WINDOW_FRAMES):
    """Mark trailing windows containing at least two distinct action labels."""

    return window_context_buckets(gt, ends, window) == "multiple_action"


class CausalResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        self.left_context = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        x = F.pad(x, (self.left_context, 0))
        x = self.conv(x)
        x = self.dropout(F.relu(x))
        return F.relu(x + residual)


class CausalTCN(nn.Module):
    """Three-layer causal TCN with exactly 12 prior updates of context."""

    def __init__(
        self,
        num_classes,
        input_dim=256,
        hidden_dim=128,
        dropout=0.2,
        dilations=TCN_DILATIONS,
        kernel_size=TCN_KERNEL_SIZE,
        typed_transitions=False,
        expected_memory_updates=MEMORY_UPDATES,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.dilations = tuple(dilations)
        self.kernel_size = kernel_size
        self.memory_updates = (kernel_size - 1) * sum(self.dilations)
        if self.memory_updates != expected_memory_updates:
            raise ValueError(
                f"TCN must use {expected_memory_updates} updates of context, "
                f"got {self.memory_updates}"
            )
        self.input_projection = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            CausalResidualBlock(hidden_dim, kernel_size, dilation, dropout)
            for dilation in self.dilations
        )
        self.class_head = nn.Conv1d(hidden_dim, num_classes, kernel_size=1)
        self.boundary_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.typed_transition_head = (
            nn.Conv1d(hidden_dim, len(TRANSITION_KINDS), kernel_size=1)
            if typed_transitions
            else None
        )

    def _encode(self, embeddings):
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.input_dim:
            raise ValueError(
                f"embeddings must have shape (B,L,{self.input_dim}), "
                f"got {tuple(embeddings.shape)}"
            )
        x = self.input_projection(embeddings.transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, embeddings):
        """Return class logits ``(B,L,C)`` and boundary logits ``(B,L)``."""

        x = self._encode(embeddings)
        class_logits = self.class_head(x).transpose(1, 2)
        boundary_logits = self.boundary_head(x).squeeze(1)
        return class_logits, boundary_logits

    def forward_with_features(self, embeddings):
        """Return registered logits plus the frozen causal hidden sequence."""

        x = self._encode(embeddings)
        return (
            self.class_head(x).transpose(1, 2),
            self.boundary_head(x).squeeze(1),
            x.transpose(1, 2),
        )

    def forward_with_typed(self, embeddings):
        """Return registered outputs plus three independent transition logits."""

        if self.typed_transition_head is None:
            raise ValueError("typed transition head is disabled")
        x = self._encode(embeddings)
        return (
            self.class_head(x).transpose(1, 2),
            self.boundary_head(x).squeeze(1),
            self.typed_transition_head(x).transpose(1, 2),
        )

    def forward_stream(self, embeddings, state=None):
        """Run a causal chunk and carry the exact raw-embedding state forward."""

        if state is not None:
            if state.ndim != 3 or state.shape[0] != embeddings.shape[0]:
                raise ValueError("state must have shape (B,S,D) with the same batch")
            if state.shape[-1] != self.input_dim or state.shape[1] > self.memory_updates:
                raise ValueError("state has an incompatible feature or history dimension")
            combined = torch.cat([state, embeddings], dim=1)
        else:
            combined = embeddings
        class_logits, boundary_logits = self(combined)
        length = embeddings.shape[1]
        next_state = combined[:, -self.memory_updates :].detach()
        return class_logits[:, -length:], boundary_logits[:, -length:], next_state

    def forward_stream_with_features(self, embeddings, state=None):
        """Stream registered logits and hidden features with the same raw state."""

        if state is not None:
            if state.ndim != 3 or state.shape[0] != embeddings.shape[0]:
                raise ValueError("state must have shape (B,S,D) with the same batch")
            if state.shape[-1] != self.input_dim or state.shape[1] > self.memory_updates:
                raise ValueError("state has an incompatible feature or history dimension")
            combined = torch.cat([state, embeddings], dim=1)
        else:
            combined = embeddings
        class_logits, boundary_logits, features = self.forward_with_features(combined)
        length = embeddings.shape[1]
        next_state = combined[:, -self.memory_updates :].detach()
        return (
            class_logits[:, -length:],
            boundary_logits[:, -length:],
            features[:, -length:],
            next_state,
        )

    def forward_stream_with_typed(self, embeddings, state=None):
        if state is not None:
            if state.ndim != 3 or state.shape[0] != embeddings.shape[0]:
                raise ValueError("state must have shape (B,S,D) with the same batch")
            if state.shape[-1] != self.input_dim or state.shape[1] > self.memory_updates:
                raise ValueError("state has an incompatible feature or history dimension")
            combined = torch.cat([state, embeddings], dim=1)
        else:
            combined = embeddings
        class_logits, boundary_logits, typed_logits = self.forward_with_typed(combined)
        length = embeddings.shape[1]
        next_state = combined[:, -self.memory_updates :].detach()
        return (
            class_logits[:, -length:],
            boundary_logits[:, -length:],
            typed_logits[:, -length:],
            next_state,
        )


def masked_temporal_loss(
    class_logits,
    boundary_logits,
    labels,
    boundaries,
    mask,
    boundary_pos_weight,
    position_weights=None,
):
    """Registered CE + weighted BCE loss over supervised chunk positions."""

    mask = mask.bool()
    if not mask.any():
        raise ValueError("temporal loss needs at least one supervised position")
    class_loss = F.cross_entropy(
        class_logits.reshape(-1, class_logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    pos_weight = torch.as_tensor(
        boundary_pos_weight,
        dtype=boundary_logits.dtype,
        device=boundary_logits.device,
    )
    boundary_loss = F.binary_cross_entropy_with_logits(
        boundary_logits,
        boundaries.to(boundary_logits.dtype),
        reduction="none",
        pos_weight=pos_weight,
    )
    if position_weights is None:
        class_mean = class_loss[mask].mean()
    else:
        if position_weights.shape != labels.shape:
            raise ValueError("position weights must align with temporal labels")
        weights = position_weights.to(class_loss.dtype)[mask]
        if torch.any(weights <= 0):
            raise ValueError("position weights must be positive")
        class_mean = (class_loss[mask] * weights).sum() / weights.sum()
    boundary_mean = boundary_loss[mask].mean()
    return class_mean + boundary_mean, class_mean, boundary_mean


def stable_segment_consistency_loss(class_logits, labels, boundaries, mask):
    """Penalize probability jitter only between stable adjacent targets."""

    if class_logits.shape[:-1] != labels.shape:
        raise ValueError("class logits and labels must align")
    if labels.shape != boundaries.shape or labels.shape != mask.shape:
        raise ValueError("consistency targets and mask must align")
    eligible = (
        mask[:, 1:].bool()
        & mask[:, :-1].bool()
        & labels[:, 1:].eq(labels[:, :-1])
        & boundaries[:, 1:].eq(0)
    )
    if not eligible.any():
        return class_logits.sum() * 0.0
    probabilities = class_logits.softmax(-1)
    delta = probabilities[:, 1:] - probabilities[:, :-1]
    return delta.square().sum(-1)[eligible].mean()


def typed_transition_loss(logits, targets, mask, pos_weights):
    """Masked multi-label BCE for onset, offset, and action-to-action events."""

    if logits.shape != targets.shape or logits.shape[-1] != len(TRANSITION_KINDS):
        raise ValueError("typed transition logits and targets must have shape (B,L,3)")
    if mask.shape != logits.shape[:-1] or not mask.bool().any():
        raise ValueError("typed transition mask must align and supervise positions")
    pos_weights = torch.as_tensor(
        pos_weights, dtype=logits.dtype, device=logits.device
    )
    if pos_weights.shape != (len(TRANSITION_KINDS),) or torch.any(pos_weights <= 0):
        raise ValueError("typed transition positive weights must have shape (3,)")
    losses = F.binary_cross_entropy_with_logits(
        logits,
        targets.to(logits.dtype),
        reduction="none",
        pos_weight=pos_weights,
    )
    return losses[mask.bool()].mean()


def segment_cdf_loss(class_logits, labels, mask, margin_updates=1):
    """Penalize nonuniform confidence within contiguous supervised segments."""

    if class_logits.shape[:-1] != labels.shape or labels.shape != mask.shape:
        raise ValueError("segment loss inputs must share batch and update dimensions")
    if margin_updates < 0:
        raise ValueError("segment margin must be nonnegative")
    probabilities = class_logits.softmax(-1)
    # Segment topology is a target-only operation. Keeping its scalar control
    # flow on CPU avoids a device synchronization for every label comparison.
    labels_cpu = labels.detach().cpu().numpy()
    mask_cpu = mask.detach().cpu().numpy().astype(bool, copy=False)
    losses = []
    for batch_index in range(labels.shape[0]):
        index = 0
        while index < labels.shape[1]:
            if not mask_cpu[batch_index, index]:
                index += 1
                continue
            label = int(labels_cpu[batch_index, index])
            stop = index + 1
            while (
                stop < labels.shape[1]
                and mask_cpu[batch_index, stop]
                and labels_cpu[batch_index, stop] == label
            ):
                stop += 1
            interior_start = index + margin_updates
            interior_stop = stop - margin_updates
            if interior_stop > interior_start:
                values = probabilities[
                    batch_index, interior_start:interior_stop, label
                ]
                distribution = values / values.sum().clamp_min(1e-12)
                observed = distribution.cumsum(0)
                expected = torch.arange(
                    1, len(values) + 1, dtype=values.dtype, device=values.device
                ) / len(values)
                losses.append(F.mse_loss(observed, expected))
            index = stop
    return torch.stack(losses).mean() if losses else class_logits.sum() * 0.0


@dataclass(frozen=True)
class ChunkSpec:
    sequence_start: int
    sequence_stop: int
    body_start: int
    body_stop: int
    has_transition: bool


class RecordingChunkDataset(Dataset):
    """Fixed 12-update warm-up plus 24-update bodies within recordings."""

    def __init__(
        self,
        embeddings,
        labels,
        boundaries,
        sequences,
        warmup=MEMORY_UPDATES,
        body=CHUNK_BODY_UPDATES,
    ):
        self.embeddings = torch.as_tensor(embeddings, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.boundaries = torch.as_tensor(boundaries, dtype=torch.float32)
        self.warmup = warmup
        self.body = body
        if not (
            len(self.embeddings) == len(self.labels) == len(self.boundaries)
        ):
            raise ValueError("embedding and target arrays must have equal length")
        self.specs = []
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            if start < 0 or stop > len(self.labels) or stop <= start:
                raise ValueError(f"invalid recording slice: {sequence}")
            for body_start in range(start, stop, body):
                body_stop = min(body_start + body, stop)
                has_transition = bool(self.boundaries[body_start:body_stop].any())
                self.specs.append(
                    ChunkSpec(start, stop, body_start, body_stop, has_transition)
                )
        if not self.specs:
            raise ValueError("no recording chunks were produced")

    @property
    def sample_weights(self):
        return torch.tensor(
            [2.0 if spec.has_transition else 1.0 for spec in self.specs],
            dtype=torch.double,
        )

    def __len__(self):
        return len(self.specs)

    def __getitem__(self, index):
        spec = self.specs[index]
        length = self.warmup + self.body
        features = torch.zeros(
            length,
            self.embeddings.shape[1],
            dtype=self.embeddings.dtype,
        )
        # Recording heads have no real prior updates. Their zero warm-up is
        # masked from loss; every interior chunk receives real preceding state.
        labels = torch.zeros(length, dtype=torch.long)
        boundaries = torch.zeros(length, dtype=torch.float32)
        mask = torch.zeros(length, dtype=torch.bool)

        requested_start = spec.body_start - self.warmup
        source_start = max(spec.sequence_start, requested_start)
        source_stop = spec.body_stop
        destination_start = source_start - requested_start
        destination_stop = destination_start + source_stop - source_start
        features[destination_start:destination_stop] = self.embeddings[
            source_start:source_stop
        ]
        labels[destination_start:destination_stop] = self.labels[source_start:source_stop]
        boundaries[destination_start:destination_stop] = self.boundaries[
            source_start:source_stop
        ]
        supervised = spec.body_stop - spec.body_start
        mask[self.warmup : self.warmup + supervised] = True
        return features, labels, boundaries, mask

    def chunk_copy_range(self, index):
        spec = self.specs[index]
        requested_start = spec.body_start - self.warmup
        source_start = max(spec.sequence_start, requested_start)
        source_stop = spec.body_stop
        destination_start = source_start - requested_start
        destination_stop = destination_start + source_stop - source_start
        return source_start, source_stop, destination_start, destination_stop


class RecordingChunkCandidateDataset(RecordingChunkDataset):
    """Registered chunks with typed-transition and position-weight targets."""

    def __init__(
        self,
        embeddings,
        labels,
        boundaries,
        typed_transitions,
        position_weights,
        sequences,
        warmup=MEMORY_UPDATES,
        body=CHUNK_BODY_UPDATES,
    ):
        super().__init__(embeddings, labels, boundaries, sequences, warmup, body)
        self.typed_transitions = torch.as_tensor(typed_transitions, dtype=torch.float32)
        self.position_weights = torch.as_tensor(position_weights, dtype=torch.float32)
        if self.typed_transitions.shape != (len(self.labels), len(TRANSITION_KINDS)):
            raise ValueError("typed transitions must have shape (N,3)")
        if self.position_weights.shape != self.labels.shape:
            raise ValueError("position weights must have shape (N,)")

    def __getitem__(self, index):
        features, labels, boundaries, mask = super().__getitem__(index)
        length = self.warmup + self.body
        typed = torch.zeros(length, len(TRANSITION_KINDS), dtype=torch.float32)
        weights = torch.ones(length, dtype=torch.float32)
        source_start, source_stop, destination_start, destination_stop = (
            self.chunk_copy_range(index)
        )
        typed[destination_start:destination_stop] = self.typed_transitions[
            source_start:source_stop
        ]
        weights[destination_start:destination_stop] = self.position_weights[
            source_start:source_stop
        ]
        return features, labels, boundaries, typed, weights, mask


def boundary_aware_decode(
    class_probabilities,
    boundary_probabilities,
    sustain=2,
    boundary_threshold=0.5,
    refractory_updates=1,
):
    """Decode class probabilities with persistence and causal boundary release."""

    probabilities = np.asarray(class_probabilities)
    boundary_probabilities = np.asarray(boundary_probabilities)
    if probabilities.ndim != 2 or boundary_probabilities.shape != (len(probabilities),):
        raise ValueError("class and boundary probability shapes are incompatible")
    if sustain < 1 or refractory_updates < 0:
        raise ValueError("sustain must be positive and refractory must be nonnegative")
    if not len(probabilities):
        return np.empty(0, dtype=np.int64)

    raw = probabilities.argmax(axis=1).astype(np.int64)
    decoded = np.empty_like(raw)
    current = int(raw[0])
    pending = None
    pending_count = 0
    refractory = 0
    decoded[0] = current
    for index in range(1, len(raw)):
        refractory_active = refractory > 0
        candidate = int(raw[index])
        if candidate == current:
            pending = None
            pending_count = 0
        elif (
            boundary_probabilities[index] >= boundary_threshold
            and not refractory_active
        ):
            current = candidate
            pending = None
            pending_count = 0
            refractory = refractory_updates
        else:
            if pending == candidate:
                pending_count += 1
            else:
                pending = candidate
                pending_count = 1
            if pending_count >= sustain:
                current = candidate
                pending = None
                pending_count = 0
        decoded[index] = current
        if refractory_active:
            refractory -= 1
    return decoded


def boundary_event_counts(targets, probabilities, threshold=0.5, tolerance=1):
    """One-to-one boundary event matching within an update tolerance."""

    targets = np.asarray(targets).astype(bool)
    probabilities = np.asarray(probabilities)
    if targets.shape != probabilities.shape or targets.ndim != 1:
        raise ValueError("boundary targets and probabilities must be aligned vectors")
    truth = np.flatnonzero(targets).tolist()
    predictions = np.flatnonzero(probabilities >= threshold).tolist()
    unmatched = set(truth)
    true_positive = 0
    for prediction in predictions:
        candidates = [
            event for event in unmatched if abs(event - prediction) <= tolerance
        ]
        if candidates:
            event = min(candidates, key=lambda value: (abs(value - prediction), value))
            unmatched.remove(event)
            true_positive += 1
    false_positive = len(predictions) - true_positive
    false_negative = len(truth) - true_positive
    return true_positive, false_positive, false_negative


def duration_bucket_recall(segments, ends, predictions, sustain=2, fps=30.0):
    """Sustain-confirmed recall in the four registered duration buckets."""

    buckets = {
        "lt_1s": [0, 0],
        "1_to_2s": [0, 0],
        "2_to_4s": [0, 0],
        "ge_4s": [0, 0],
    }
    ends = np.asarray(ends)
    predictions = np.asarray(predictions)
    for segment in segments:
        duration = segment["duration_frames"] / fps
        if duration < 1.0:
            key = "lt_1s"
        elif duration < 2.0:
            key = "1_to_2s"
        elif duration < 4.0:
            key = "2_to_4s"
        else:
            key = "ge_4s"
        buckets[key][1] += 1
        detected = False
        for index, end in enumerate(ends):
            if end < segment["start"]:
                continue
            final = index + sustain - 1
            if final >= len(ends) or ends[final] > segment["end"]:
                break
            if np.all(predictions[index : final + 1] == segment["class_id"]):
                detected = True
                break
        buckets[key][0] += int(detected)
    return {
        key: {
            "detected": detected,
            "segments": total,
            "recall": detected / total if total else None,
        }
        for key, (detected, total) in buckets.items()
    }
