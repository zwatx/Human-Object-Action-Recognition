"""SSNet-inspired adaptive causal context over frozen skeleton embeddings."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CONTEXT_SCALES = (15, 30, 45)
PREVIOUS_IGNORE_INDEX = -100


def action_age_targets(gt, ends, max_age=None):
    """Return the inclusive age of the endpoint state at every causal update."""

    gt = np.asarray(gt, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if gt.ndim != 1 or ends.ndim != 1:
        raise ValueError("gt and ends must be one-dimensional")
    if len(ends) and (ends[0] < 0 or ends[-1] >= len(gt)):
        raise ValueError("update timestamps are outside the ground-truth timeline")
    if len(ends) > 1 and np.any(np.diff(ends) <= 0):
        raise ValueError("update timestamps must be strictly increasing")
    if max_age is not None and max_age < 1:
        raise ValueError("max_age must be positive")

    run_starts = np.zeros(len(gt), dtype=np.int64)
    current_start = 0
    for frame in range(1, len(gt)):
        if gt[frame] != gt[frame - 1]:
            current_start = frame
        run_starts[frame] = current_start
    ages = ends - run_starts[ends] + 1
    if max_age is not None:
        ages = np.minimum(ages, max_age)
    return ages.astype(np.float32)


def scale_indices_for_age(ages, scales=CONTEXT_SCALES):
    """Choose the shortest context whose length covers each predicted age."""

    scales = np.asarray(scales, dtype=np.float32)
    if scales.ndim != 1 or not len(scales) or np.any(scales <= 0):
        raise ValueError("scales must be a non-empty vector of positive lengths")
    if len(scales) > 1 and np.any(np.diff(scales) <= 0):
        raise ValueError("scales must be strictly increasing")
    ages = np.asarray(ages, dtype=np.float32)
    return np.searchsorted(scales, ages, side="left").clip(0, len(scales) - 1)


def teacher_scale_targets(ages, boundaries, sequences, scales=CONTEXT_SCALES):
    """Build causal teacher targets from prior age, resetting at boundaries."""

    ages = np.asarray(ages, dtype=np.float32)
    boundaries = np.asarray(boundaries).astype(bool)
    if ages.ndim != 1 or boundaries.shape != ages.shape:
        raise ValueError("ages and boundaries must be aligned vectors")
    targets = np.zeros(len(ages), dtype=np.int64)
    covered = np.zeros(len(ages), dtype=bool)
    for sequence in sequences:
        start, stop = int(sequence["start"]), int(sequence["stop"])
        if start < 0 or stop > len(ages) or stop <= start or covered[start:stop].any():
            raise ValueError(f"invalid or overlapping sequence slice: {sequence}")
        previous_age = 1.0
        for index in range(start, stop):
            if boundaries[index]:
                targets[index] = 0
            else:
                targets[index] = int(scale_indices_for_age(previous_age, scales))
            previous_age = float(ages[index])
        covered[start:stop] = True
    if not covered.all():
        raise ValueError("sequence slices do not cover every target")
    return targets


def crop_context(windows, length):
    """Take and re-root a trailing context from prepared ST-GCN windows."""

    windows = np.asarray(windows)
    if windows.ndim != 4 or length < 1 or length > windows.shape[2]:
        raise ValueError("windows must be (N,C,T,V) and contain the requested context")
    cropped = windows[:, :, -length:, :].copy()
    cropped -= cropped[:, :, :1, :1]
    return cropped


def window_history_targets(
    gt,
    ends,
    background_id,
    num_classes,
    window=max(CONTEXT_SCALES),
    ignore_index=PREVIOUS_IGNORE_INDEX,
):
    """Derive the state before the latest trailing-window transition.

    The target is ignored when the window contains no state change. The recent
    set records action classes only; background is a valid previous state but is
    not treated as a second action.
    """

    gt = np.asarray(gt, dtype=np.int64)
    ends = np.asarray(ends, dtype=np.int64)
    if gt.ndim != 1 or ends.ndim != 1:
        raise ValueError("gt and ends must be one-dimensional")
    if len(ends) and (ends[0] < 0 or ends[-1] >= len(gt)):
        raise ValueError("update timestamps are outside the ground-truth timeline")
    if len(ends) > 1 and np.any(np.diff(ends) <= 0):
        raise ValueError("update timestamps must be strictly increasing")
    if window < 1 or not 0 <= background_id < num_classes:
        raise ValueError("window and class contract are invalid")
    previous = np.full(len(ends), ignore_index, dtype=np.int64)
    transitioned = np.zeros(len(ends), dtype=bool)
    mixed_action = np.zeros(len(ends), dtype=bool)
    recent_set = np.zeros((len(ends), num_classes), dtype=np.float32)
    for index, end in enumerate(ends):
        start = max(0, int(end) - window + 1)
        states = gt[start : end + 1].copy()
        states[states < 0] = background_id
        if np.any((states < 0) | (states >= num_classes)):
            raise ValueError("timeline contains a class outside the configured contract")
        changes = np.flatnonzero(states[1:] != states[:-1]) + 1
        if len(changes):
            transitioned[index] = True
            previous[index] = int(states[changes[-1] - 1])
        actions = np.unique(states[states != background_id])
        mixed_action[index] = len(actions) >= 2
        recent_set[index, actions] = 1.0
    return previous, transitioned, mixed_action, recent_set


def cumulative_scale_embeddings(embeddings):
    """Average all cached causal scale embeddings up to each scale."""

    if embeddings.ndim not in (3, 4):
        raise ValueError("embeddings must have shape (B,S,D) or (B,L,S,D)")
    divisors = torch.arange(
        1,
        embeddings.shape[-2] + 1,
        dtype=embeddings.dtype,
        device=embeddings.device,
    )
    shape = [1] * embeddings.ndim
    shape[-2] = len(divisors)
    return embeddings.cumsum(dim=-2) / divisors.reshape(shape)


def fuse_class_probabilities(adaptive, temporal, temporal_weight=0.5):
    """Convexly combine aligned causal class probabilities."""

    if adaptive.shape != temporal.shape:
        raise ValueError("adaptive and temporal probabilities must have equal shape")
    weight = torch.as_tensor(
        temporal_weight, dtype=adaptive.dtype, device=adaptive.device
    )
    expected = adaptive.shape[:-1]
    if weight.ndim and tuple(weight.shape) != tuple(expected):
        raise ValueError(f"temporal_weight must be scalar or have shape {expected}")
    if torch.any(~torch.isfinite(weight)) or torch.any(weight < 0) or torch.any(weight > 1):
        raise ValueError("temporal_weight must be between zero and one")
    if weight.ndim:
        weight = weight.unsqueeze(-1)
    return (1.0 - weight) * adaptive + weight * temporal


def adaptive_fusion_weight(ages, max_age, boundary_probabilities=None):
    """Weight adaptive classes at young causal updates, optionally near boundaries."""

    if max_age <= 1:
        raise ValueError("max_age must exceed one frame")
    youngness = 1.0 - ((ages - 1.0) / (max_age - 1.0)).clamp(0.0, 1.0)
    if boundary_probabilities is None:
        return youngness
    if boundary_probabilities.shape != ages.shape:
        raise ValueError("boundary probabilities must align with predicted ages")
    return youngness * boundary_probabilities.clamp(0.0, 1.0)


class AdaptiveContextHead(nn.Module):
    """Predict action age and classify with a causally selected context scale.

    Training supplies teacher scale indices. During streaming inference, the
    previous predicted age chooses the current scale; a current boundary event
    resets the choice to the shortest scale so stale history does not dominate
    the first observable update of a new action.
    """

    def __init__(
        self,
        num_classes,
        input_dim=256,
        hidden_dim=128,
        dropout=0.2,
        scales=CONTEXT_SCALES,
    ):
        super().__init__()
        if tuple(scales) != tuple(sorted(set(scales))) or min(scales) < 1:
            raise ValueError("scales must be positive and strictly increasing")
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.scales = tuple(int(value) for value in scales)
        self.class_head = nn.Linear(input_dim, num_classes)
        self.auxiliary = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.age_head = nn.Linear(hidden_dim, 1)
        self.boundary_head = nn.Linear(hidden_dim, 1)

    def _validate(self, embeddings):
        if embeddings.ndim not in (3, 4):
            raise ValueError("embeddings must have shape (B,S,D) or (B,L,S,D)")
        if embeddings.shape[-2:] != (len(self.scales), self.input_dim):
            raise ValueError(
                f"expected {len(self.scales)} scales and {self.input_dim} features, "
                f"got {tuple(embeddings.shape[-2:])}"
            )

    def all_outputs(self, embeddings):
        self._validate(embeddings)
        class_logits = self.class_head(embeddings)
        auxiliary = self.auxiliary(embeddings[..., -1, :])
        ages = 1.0 + F.softplus(self.age_head(auxiliary).squeeze(-1))
        boundary_logits = self.boundary_head(auxiliary).squeeze(-1)
        return class_logits, boundary_logits, ages

    def forward(self, embeddings, scale_indices):
        """Return teacher-selected logits plus boundary and age predictions."""

        class_logits, boundary_logits, ages = self.all_outputs(embeddings)
        expected = embeddings.shape[:-2]
        if tuple(scale_indices.shape) != tuple(expected):
            raise ValueError(f"scale_indices must have shape {tuple(expected)}")
        if torch.any(scale_indices < 0) or torch.any(scale_indices >= len(self.scales)):
            raise ValueError("scale index is outside the configured context scales")
        gather_shape = (*scale_indices.shape, 1, self.num_classes)
        selected = torch.gather(
            class_logits,
            dim=-2,
            index=scale_indices[..., None, None].expand(gather_shape),
        ).squeeze(-2)
        return selected, boundary_logits, ages

    def predict_sequence(
        self,
        embeddings,
        boundary_threshold=0.5,
        initial_age=1.0,
        reset_probabilities=None,
        reset_enabled=True,
    ):
        """Run predicted-scale selection over complete recording sequences.

        ``reset_probabilities`` may come from a stronger causal boundary model.
        Selection and optional reset use only the current and earlier updates.
        """

        if embeddings.ndim != 4:
            raise ValueError("stream embeddings must have shape (B,L,S,D)")
        all_logits, boundary_logits, ages = self.all_outputs(embeddings)
        batch, length = embeddings.shape[:2]
        if reset_probabilities is None:
            reset_probabilities = torch.sigmoid(boundary_logits)
        elif reset_probabilities.shape != (batch, length):
            raise ValueError("reset_probabilities must have shape (B,L)")
        previous_age = torch.full(
            (batch,), float(initial_age), dtype=ages.dtype, device=ages.device
        )
        selected_logits = []
        selected_scales = []
        scale_tensor = torch.as_tensor(self.scales, dtype=ages.dtype, device=ages.device)
        for index in range(length):
            scale_index = torch.searchsorted(scale_tensor, previous_age).clamp_max(
                len(self.scales) - 1
            )
            reset = reset_probabilities[:, index] >= boundary_threshold
            if not reset_enabled:
                reset = torch.zeros_like(reset)
            scale_index = torch.where(reset, torch.zeros_like(scale_index), scale_index)
            batch_index = torch.arange(batch, device=embeddings.device)
            current_logits = all_logits[batch_index, index, scale_index]
            selected_logits.append(current_logits)
            selected_scales.append(scale_index)
            previous_age = ages[:, index]
        return (
            torch.stack(selected_logits, dim=1),
            boundary_logits,
            ages,
            torch.stack(selected_scales, dim=1),
        )


class DiscreteScaleContextHead(nn.Module):
    """Directly select a cumulative causal scale for endpoint recognition."""

    def __init__(
        self,
        num_classes,
        input_dim=256,
        hidden_dim=128,
        dropout=0.2,
        scales=CONTEXT_SCALES,
    ):
        super().__init__()
        if tuple(scales) != tuple(sorted(set(scales))) or min(scales) < 1:
            raise ValueError("scales must be positive and strictly increasing")
        self.num_classes = num_classes
        self.input_dim = input_dim
        self.scales = tuple(int(value) for value in scales)
        self.class_head = nn.Linear(input_dim, num_classes)
        self.auxiliary = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.scale_head = nn.Linear(hidden_dim, len(self.scales))
        self.boundary_head = nn.Linear(hidden_dim, 1)
        self.previous_head = nn.Linear(hidden_dim, num_classes)

    def _validate(self, embeddings):
        if embeddings.ndim not in (3, 4):
            raise ValueError("embeddings must have shape (B,S,D) or (B,L,S,D)")
        if embeddings.shape[-2:] != (len(self.scales), self.input_dim):
            raise ValueError(
                f"expected {len(self.scales)} scales and {self.input_dim} features, "
                f"got {tuple(embeddings.shape[-2:])}"
            )

    def all_outputs(self, embeddings):
        self._validate(embeddings)
        cumulative = cumulative_scale_embeddings(embeddings)
        class_logits = self.class_head(cumulative)
        auxiliary = self.auxiliary(cumulative[..., -1, :])
        return (
            class_logits,
            self.boundary_head(auxiliary).squeeze(-1),
            self.scale_head(auxiliary),
            self.previous_head(auxiliary),
        )

    def forward(
        self,
        embeddings,
        selection_mode="soft",
        temperature=1.0,
        scale_indices=None,
        boundary_prior=None,
        boundary_prior_strength=0.0,
    ):
        if temperature <= 0 or boundary_prior_strength < 0:
            raise ValueError("temperature must be positive and boundary prior nonnegative")
        class_logits, boundary_logits, scale_logits, previous_logits = self.all_outputs(
            embeddings
        )
        expected = embeddings.shape[:-2]
        adjusted_scale_logits = scale_logits
        if boundary_prior is not None:
            if tuple(boundary_prior.shape) != tuple(expected):
                raise ValueError(f"boundary_prior must have shape {tuple(expected)}")
            adjusted_scale_logits = scale_logits.clone()
            adjusted_scale_logits[..., 0] += (
                boundary_prior.to(scale_logits.dtype).clamp(0.0, 1.0)
                * boundary_prior_strength
            )
        soft_weights = F.softmax(adjusted_scale_logits / temperature, dim=-1)
        if selection_mode == "soft":
            weights = soft_weights
        elif selection_mode == "hard":
            selected = adjusted_scale_logits.argmax(dim=-1)
            weights = F.one_hot(selected, len(self.scales)).to(class_logits.dtype)
        elif selection_mode in ("teacher", "fixed"):
            if scale_indices is None or tuple(scale_indices.shape) != tuple(expected):
                raise ValueError(f"scale_indices must have shape {tuple(expected)}")
            if torch.any(scale_indices < 0) or torch.any(scale_indices >= len(self.scales)):
                raise ValueError("scale index is outside the configured context scales")
            weights = F.one_hot(scale_indices, len(self.scales)).to(class_logits.dtype)
        else:
            raise ValueError(f"unknown selection mode: {selection_mode}")
        selected_logits = (class_logits * weights.unsqueeze(-1)).sum(dim=-2)
        return (
            selected_logits,
            boundary_logits,
            scale_logits,
            previous_logits,
            weights,
        )


def discrete_scale_context_loss(
    class_logits,
    boundary_logits,
    scale_logits,
    previous_logits,
    labels,
    boundaries,
    scale_targets,
    previous_targets,
    boundary_pos_weight,
    scale_weight=0.1,
    previous_weight=0.1,
    previous_ignore_index=PREVIOUS_IGNORE_INDEX,
):
    """Endpoint CE plus boundary, scale, and masked previous-state auxiliaries."""

    if scale_weight < 0 or previous_weight < 0:
        raise ValueError("auxiliary weights must be nonnegative")
    class_loss = F.cross_entropy(class_logits, labels)
    pos_weight = torch.as_tensor(
        boundary_pos_weight,
        dtype=boundary_logits.dtype,
        device=boundary_logits.device,
    )
    boundary_loss = F.binary_cross_entropy_with_logits(
        boundary_logits,
        boundaries.to(boundary_logits.dtype),
        pos_weight=pos_weight,
    )
    scale_loss = F.cross_entropy(scale_logits, scale_targets)
    previous_mask = previous_targets != previous_ignore_index
    if previous_mask.any():
        previous_loss = F.cross_entropy(
            previous_logits[previous_mask], previous_targets[previous_mask]
        )
    else:
        previous_loss = previous_logits.sum() * 0.0
    total = (
        class_loss
        + boundary_loss
        + scale_weight * scale_loss
        + previous_weight * previous_loss
    )
    return total, class_loss, boundary_loss, scale_loss, previous_loss


def adaptive_context_loss(
    class_logits,
    boundary_logits,
    predicted_ages,
    labels,
    boundaries,
    target_ages,
    boundary_pos_weight,
    max_age,
    age_weight=0.1,
):
    """Cross-entropy plus boundary BCE and normalized action-age regression."""

    class_loss = F.cross_entropy(class_logits, labels)
    pos_weight = torch.as_tensor(
        boundary_pos_weight,
        dtype=boundary_logits.dtype,
        device=boundary_logits.device,
    )
    boundary_loss = F.binary_cross_entropy_with_logits(
        boundary_logits,
        boundaries.to(boundary_logits.dtype),
        pos_weight=pos_weight,
    )
    age_loss = F.smooth_l1_loss(
        predicted_ages / float(max_age),
        target_ages.to(predicted_ages.dtype) / float(max_age),
    )
    total = class_loss + boundary_loss + age_weight * age_loss
    return total, class_loss, boundary_loss, age_loss
