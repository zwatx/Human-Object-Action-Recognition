"""Causal decision policies for one recording of class and boundary scores."""

from __future__ import annotations

import numpy as np

from .causal_seg import boundary_aware_decode


def fit_transition_prior(label_sequences, class_count):
    """Apply add-one smoothing to within-recording one-step transition counts."""
    counts = np.ones((class_count, class_count), dtype=np.float64)
    for labels in label_sequences:
        np.add.at(counts, (labels[:-1], labels[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def _margin_decisions(probabilities, boundary, log_margin, sustain=None, boundary_bonus=0):
    """Switch immediately on sufficient evidence or after repeated proposals."""
    raw = probabilities.argmax(axis=1)
    log_probs = np.log(np.maximum(probabilities, 1e-12))
    output = raw.copy()
    current = raw[0]
    pending = current
    count = 0
    for index in range(1, len(raw)):
        proposal = raw[index]
        if proposal == current:
            count = 0
        else:
            count = count + 1 if proposal == pending else 1
            odds = log_probs[index, proposal] - log_probs[index, current]
            if odds + boundary_bonus * boundary[index] >= log_margin or (
                sustain is not None and count >= sustain
            ):
                current = proposal
                count = 0
        pending = proposal
        output[index] = current
    return output


def decode_recording(probabilities, boundary, method, settings, *, prior=None, transitions=None):
    """Emit immutable labels using only observations through each update."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    boundary = np.asarray(boundary, dtype=np.float64)
    if probabilities.ndim != 2 or not probabilities.shape[1] or boundary.shape != probabilities.shape[:1]:
        raise ValueError("class and boundary arrays must align in a single recording")
    if not len(probabilities):
        return np.empty(0, dtype=np.int64)
    if method == "argmax":
        return probabilities.argmax(axis=1)
    if method == "historical":
        return boundary_aware_decode(probabilities, boundary)
    if method == "persistence":
        return boundary_aware_decode(probabilities, np.zeros_like(boundary), sustain=settings["sustain"])
    if method in ("margin", "margin_or_persistence"):
        return _margin_decisions(probabilities, boundary, **settings)
    if method == "prior_adjusted":
        # Dividing by class frequency on the probability scale is equivalent
        # to subtracting log prior from logits.
        return (probabilities / np.power(prior, settings["strength"])).argmax(axis=1)
    if method not in ("ema", "transition_filter"):
        raise ValueError(f"unknown causal decoder: {method}")

    output = np.empty(len(probabilities), dtype=np.int64)
    state = probabilities[0].copy()
    output[0] = state.argmax()
    for index, current in enumerate(probabilities[1:], start=1):
        if method == "ema":
            memory = settings["memory"]
            state = (1 - memory) * current + memory * state
        else:
            # A tempered transition correction keeps the current classifier
            # dominant. This is a discriminative filter, not an emission HMM.
            strength = settings["strength"]
            state = current * ((1 - strength) + strength * len(state) * (state @ transitions))
            state /= state.sum()
        output[index] = state.argmax()
    return output
