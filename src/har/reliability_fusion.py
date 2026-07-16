"""Small reliability-aware late fusion for causal skeleton and RGB experts."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class RGBExpert(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != self.input_dim:
            raise ValueError(f"RGB features must have shape (N,{self.input_dim})")
        return self.network(features)


def temperature_scale(logits, temperature):
    temperature = torch.as_tensor(
        temperature, dtype=logits.dtype, device=logits.device
    )
    if temperature.numel() != 1 or torch.any(temperature <= 0):
        raise ValueError("temperature must be one positive scalar")
    return logits / temperature


def _conditional(probabilities, family):
    values = probabilities[:, family]
    return values / values.sum(dim=1, keepdim=True).clamp_min(1e-12)


def _entropy(probabilities):
    return -(probabilities.clamp_min(1e-12) * probabilities.clamp_min(1e-12).log()).sum(1)


def reliability_features(
    skeleton_probabilities,
    rgb_probabilities,
    family,
    boundary_probabilities,
    availability,
    fresh_detection,
    family_index,
):
    skeleton = _conditional(skeleton_probabilities, family)
    rgb = _conditional(rgb_probabilities, family)
    if len(family) < 2:
        raise ValueError("reliability family must contain at least two classes")
    skeleton_top = skeleton.topk(2, dim=1).values
    rgb_top = rgb.topk(2, dim=1).values
    midpoint = 0.5 * (skeleton + rgb)
    js = 0.5 * (
        (skeleton * (skeleton.clamp_min(1e-12).log() - midpoint.clamp_min(1e-12).log())).sum(1)
        + (rgb * (rgb.clamp_min(1e-12).log() - midpoint.clamp_min(1e-12).log())).sum(1)
    )
    normalizer = math.log(len(family))
    return torch.stack(
        [
            _entropy(skeleton) / normalizer,
            _entropy(rgb) / normalizer,
            skeleton_top[:, 0] - skeleton_top[:, 1],
            rgb_top[:, 0] - rgb_top[:, 1],
            js,
            boundary_probabilities,
            availability.to(skeleton.dtype),
            fresh_detection.to(skeleton.dtype),
            torch.full_like(boundary_probabilities, float(family_index)),
        ],
        dim=1,
    )


def factorized_fusion(skeleton_probabilities, rgb_probabilities, families, weights):
    """Mix within-family conditionals while preserving skeleton family mass."""

    if skeleton_probabilities.shape != rgb_probabilities.shape:
        raise ValueError("skeleton and RGB class probabilities must align")
    if skeleton_probabilities.ndim != 2:
        raise ValueError("expert probabilities must have shape (N,C)")
    weights = torch.as_tensor(
        weights,
        dtype=skeleton_probabilities.dtype,
        device=skeleton_probabilities.device,
    )
    expected = (len(skeleton_probabilities), len(families))
    if weights.ndim == 0:
        weights = weights.expand(expected)
    if tuple(weights.shape) != expected or torch.any((weights < 0) | (weights > 1)):
        raise ValueError(f"fusion weights must be scalar or have shape {expected}")
    fused = skeleton_probabilities.clone()
    used = set()
    for family_index, family in enumerate(families):
        if len(family) < 2 or used.intersection(family):
            raise ValueError("fusion families must be disjoint and nontrivial")
        used.update(family)
        skeleton_mass = skeleton_probabilities[:, family].sum(1, keepdim=True)
        skeleton_conditional = _conditional(skeleton_probabilities, family)
        rgb_conditional = _conditional(rgb_probabilities, family)
        weight = weights[:, family_index : family_index + 1]
        fused[:, family] = skeleton_mass * (
            (1.0 - weight) * skeleton_conditional + weight * rgb_conditional
        )
    return fused


def full_class_fusion(skeleton_probabilities, rgb_probabilities, weight):
    if skeleton_probabilities.shape != rgb_probabilities.shape:
        raise ValueError("skeleton and RGB class probabilities must align")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("fusion weight must be between zero and one")
    return (1.0 - weight) * skeleton_probabilities + weight * rgb_probabilities


class ReliabilityFusionGate(nn.Module):
    def __init__(self, families, hidden_dim=16):
        super().__init__()
        self.families = tuple(tuple(int(value) for value in family) for family in families)
        if not self.families:
            raise ValueError("at least one fusion family is required")
        self.gate = nn.Sequential(
            nn.Linear(9, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        skeleton_probabilities,
        rgb_probabilities,
        boundary_probabilities,
        availability,
        fresh_detection,
        reliability_skeleton_probabilities=None,
        reliability_rgb_probabilities=None,
    ):
        length = len(skeleton_probabilities)
        for values, name in (
            (boundary_probabilities, "boundary"),
            (availability, "availability"),
            (fresh_detection, "fresh detection"),
        ):
            if values.shape != (length,):
                raise ValueError(f"{name} values must have shape (N,)")
        weights = []
        reliability_skeleton = (
            skeleton_probabilities
            if reliability_skeleton_probabilities is None
            else reliability_skeleton_probabilities
        )
        reliability_rgb = (
            rgb_probabilities
            if reliability_rgb_probabilities is None
            else reliability_rgb_probabilities
        )
        if reliability_skeleton.shape != skeleton_probabilities.shape:
            raise ValueError("reliability skeleton probabilities must align")
        if reliability_rgb.shape != rgb_probabilities.shape:
            raise ValueError("reliability RGB probabilities must align")
        for family_index, family in enumerate(self.families):
            features = reliability_features(
                reliability_skeleton,
                reliability_rgb,
                family,
                boundary_probabilities,
                availability,
                fresh_detection,
                family_index,
            )
            weight = torch.sigmoid(self.gate(features).squeeze(1))
            weight = torch.where(availability.bool(), weight, torch.zeros_like(weight))
            weights.append(weight)
        weights = torch.stack(weights, dim=1)
        fused = factorized_fusion(
            skeleton_probabilities, rgb_probabilities, self.families, weights
        )
        fused = torch.where(
            availability.bool().unsqueeze(1), fused, skeleton_probabilities
        )
        return fused, weights


def fusion_cross_entropy(probabilities, labels):
    if probabilities.ndim != 2 or labels.shape != (len(probabilities),):
        raise ValueError("fused probabilities and labels must align")
    return F.nll_loss(probabilities.clamp_min(1e-12).log(), labels)
