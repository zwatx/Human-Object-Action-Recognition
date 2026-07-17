#!/usr/bin/env python3
"""Cache frozen causal features and development-only action-progress targets."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from har.action_progress import (
    ARTIFACT_VERSION,
    action_run_durations,
    build_progress_features,
    causal_action_age,
    duration_priors,
    fit_isotonic_clock,
    progress_targets,
)
from har.causal_seg import CausalTCN, boundary_aware_decode, endpoint_targets
from har.evidence import atomic_write_json, sha256_file
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
    protocol_contract,
    protocol_partitions,
    validate_split_array_lengths,
)
from har.train import get_device


EVAL_CHUNK_UPDATES = 24
UPDATE_SECONDS = 0.5
FPS = 30.0


def validate_clean_sources(embedding_config, temporal_config, sequence_index):
    """Require the frozen clean protocol and reject cached final features."""

    expected = protocol_contract(sequence_index)
    if embedding_config.get("protocol") != expected:
        raise ValueError("progress cache requires clean-protocol embeddings")
    if temporal_config.get("protocol") != expected:
        raise ValueError("progress cache requires a clean-protocol temporal model")
    if embedding_config.get("final_split_cached") is not False:
        raise ValueError("progress cache refuses embeddings with a cached final split")
    if temporal_config.get("embedding_config") != embedding_config:
        raise ValueError("temporal checkpoint and embedding provenance differ")
    return expected


def _merge_duration_values(destination, source):
    for class_id, values in source.items():
        destination[int(class_id)].extend(float(value) for value in values)


def cache_role(
    role,
    sequences,
    embeddings,
    labels,
    boundaries,
    source_data,
    model,
    device,
    background_id,
    num_action_classes,
):
    arrays = defaultdict(list)
    local_sequences = []
    durations = defaultdict(list)
    cursor = 0
    with torch.no_grad():
        for sequence in sequences:
            start, stop = int(sequence["start"]), int(sequence["stop"])
            recording_embeddings = torch.from_numpy(
                embeddings[start:stop]
            ).unsqueeze(0).to(device)
            class_parts, boundary_parts, hidden_parts = [], [], []
            state = None
            for chunk_start in range(0, len(recording_embeddings[0]), EVAL_CHUNK_UPDATES):
                chunk = recording_embeddings[
                    :, chunk_start : chunk_start + EVAL_CHUNK_UPDATES
                ]
                class_logits, boundary_logits, hidden, state = (
                    model.forward_stream_with_features(chunk, state)
                )
                class_parts.append(class_logits)
                boundary_parts.append(boundary_logits)
                hidden_parts.append(hidden)
            class_probabilities = torch.cat(class_parts, dim=1).softmax(-1)[0].cpu().numpy()
            boundary_probabilities = torch.cat(boundary_parts, dim=1).sigmoid()[0].cpu().numpy()
            hidden = torch.cat(hidden_parts, dim=1)[0].cpu().numpy()
            decoded = boundary_aware_decode(
                class_probabilities,
