"""Fit-only transition-aware logit adjustment for causal HAR training."""

from __future__ import annotations

import math

import numpy as np
import torch


def _validate_class_contract(num_classes, background_id):
    if num_classes < 2 or not 0 <= background_id < num_classes:
        raise ValueError("class count and background id are invalid")


def _states(values, num_classes, background_id, name):
    values = np.asarray(values)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer sequence")
    states = values.astype(np.int64, copy=True)
    states[states < 0] = background_id
    if np.any(states >= num_classes):
        raise ValueError(f"{name} contains a class outside the configured contract")
    return states


def count_fit_segments(fit_timelines, num_classes, background_id):
    """Count contiguous class segments in the explicitly supplied fit timelines.

    Negative frame labels are the source representation for background and are
    mapped to ``background_id``. Each input timeline is a complete recording,
    so equal states at the end and beginning of different recordings remain two
    segments.
    """

    _validate_class_contract(num_classes, background_id)
    counts = np.zeros(num_classes, dtype=np.int64)
    seen = False
    for index, timeline in enumerate(fit_timelines):
        states = _states(timeline, num_classes, background_id, f"fit timeline {index}")
        if not len(states):
            raise ValueError("fit timelines must be non-empty recordings")
        starts = np.r_[True, states[1:] != states[:-1]]
        counts += np.bincount(states[starts], minlength=num_classes)
        seen = True
    if not seen:
        raise ValueError("at least one fit timeline is required")
    return counts


def build_transition_eligibility(
    fit_timelines,
    fit_endpoint_sequences,
    num_classes,
    background_id,
):
    """Union exact segment adjacency, sampled endpoint changes, and diagonals.

    The endpoint sequences must correspond one-for-one with the complete fit
    recordings. Their first state is preceded by background, matching causal
    deployment state at a recording head. This endpoint union preserves a
    transition that skips over short intervening frame-level segments.
    """

    _validate_class_contract(num_classes, background_id)
    timelines = list(fit_timelines)
    endpoints = list(fit_endpoint_sequences)
    if not timelines or len(timelines) != len(endpoints):
        raise ValueError(
            "fit timelines and endpoint sequences must align by recording"
        )

    eligible = np.eye(num_classes, dtype=bool)
    for index, (timeline, endpoint_sequence) in enumerate(zip(timelines, endpoints)):
        states = _states(timeline, num_classes, background_id, f"fit timeline {index}")
        endpoint_states = _states(
            endpoint_sequence,
            num_classes,
            background_id,
            f"fit endpoint sequence {index}",
        )
        if not len(states) or not len(endpoint_states):
            raise ValueError("fit recordings and endpoint sequences must be non-empty")

        changes = np.flatnonzero(states[1:] != states[:-1])
        eligible[states[changes], states[changes + 1]] = True

        previous = background_id
        for current in endpoint_states:
            if current != previous:
                eligible[previous, current] = True
            previous = int(current)
    return eligible


def build_transition_matrix(segment_counts, eligibility, minimum_prior=1e-12):
    """Build G-TLA transition priors from fit segment counts.

    An eligible ``i -> j`` cell contains destination segment prior ``pi_j``.
    Unsupported pairs contain ``pi_max`` and consequently receive no stronger
    rare-class compensation than the most common destination. A small floor
    keeps the training logarithm finite when a fit class has no segment.
    """

    counts = np.asarray(segment_counts)
    eligible = np.asarray(eligibility)
    if counts.ndim != 1 or not len(counts):
        raise ValueError("segment counts must be a non-empty vector")
    if not np.issubdtype(counts.dtype, np.number):
        raise ValueError("segment counts must be numeric")
    if eligible.shape != (len(counts), len(counts)) or eligible.dtype != np.bool_:
        raise ValueError("eligibility must be a square boolean class matrix")
    if np.any(~np.isfinite(counts)) or np.any(counts < 0) or counts.sum() <= 0:
        raise ValueError("segment counts must be finite, non-negative, and non-empty")
    if not math.isfinite(minimum_prior) or minimum_prior <= 0:
        raise ValueError("minimum prior must be finite and positive")

    priors = counts.astype(np.float64) / float(counts.sum())
    priors = np.maximum(priors, minimum_prior)
    matrix = np.full(eligible.shape, priors.max(), dtype=np.float64)
    destinations = np.broadcast_to(priors, eligible.shape)
    matrix[eligible] = destinations[eligible]
    return matrix


def previous_endpoint_states(endpoint_states, recordings, background_id, num_classes):
    """Return the prior deployed state, resetting each complete recording."""

    _validate_class_contract(num_classes, background_id)
    states = _states(endpoint_states, num_classes, background_id, "endpoint states")
    previous = np.empty(len(states), dtype=np.int64)
    covered = np.zeros(len(states), dtype=bool)
    for recording in recordings:
        try:
            start, stop = int(recording["start"]), int(recording["stop"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid recording slice: {recording}") from exc
        if start < 0 or stop > len(states) or stop <= start or covered[start:stop].any():
            raise ValueError(f"invalid or overlapping recording slice: {recording}")
        previous[start] = background_id
        previous[start + 1 : stop] = states[start : stop - 1]
        covered[start:stop] = True
    if not covered.all():
        raise ValueError("recording slices must cover every endpoint state")
    return previous


def adjust_training_logits(logits, previous_states, transition_matrix, tau):
    """Add ``tau * log(M[previous])`` for loss computation only.

    Callers retain ``logits`` for raw inference. At ``tau == 0`` this function
    returns that exact tensor object, avoiding even a nominal arithmetic change
    to the existing cross-entropy path.
    """

    if not isinstance(logits, torch.Tensor) or logits.ndim < 2:
        raise ValueError("logits must be a tensor with a final class dimension")
    if not math.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and non-negative")
    num_classes = logits.shape[-1]
    matrix = torch.as_tensor(
        transition_matrix, device=logits.device, dtype=logits.dtype
    )
    previous = torch.as_tensor(previous_states, device=logits.device)
    if matrix.shape != (num_classes, num_classes):
        raise ValueError("transition matrix must be square and match logits")
    if tuple(previous.shape) != tuple(logits.shape[:-1]):
        raise ValueError("previous states must align with every logit row")
    if previous.dtype == torch.bool or torch.is_floating_point(previous):
        raise ValueError("previous states must be integer class ids")
    previous = previous.to(dtype=torch.long)
    if torch.any(previous < 0) or torch.any(previous >= num_classes):
        raise ValueError("previous states contain an invalid class id")
    if tau == 0:
        return logits
    if torch.any(~torch.isfinite(matrix)) or torch.any(matrix <= 0):
        raise ValueError("transition matrix must be finite and positive")
    return logits + tau * matrix[previous].log()
