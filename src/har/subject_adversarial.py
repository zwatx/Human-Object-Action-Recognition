"""Bounded subject-adversarial components for the InHARD endpoint probe."""

from __future__ import annotations

import math
from numbers import Real

import torch
import torch.nn as nn


FEATURE_DIM = 256
NUM_ACTION_CLASSES = 14
NUM_FIT_SUBJECTS = 8


def _coefficient(value: Real, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return value


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features: torch.Tensor, coefficient: float) -> torch.Tensor:
        ctx.coefficient = coefficient
        return features.view_as(features)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor):
        return gradient.neg().mul(ctx.coefficient), None


def gradient_reverse(features: torch.Tensor, coefficient: Real) -> torch.Tensor:
    """Return features unchanged and multiply their gradient by ``-coefficient``."""

    if not isinstance(features, torch.Tensor):
        raise TypeError("features must be a torch.Tensor")
    if not features.dtype.is_floating_point:
        raise ValueError("features must use a floating-point dtype")
    return _GradientReversal.apply(features, _coefficient(coefficient, "coefficient"))


def grl_schedule(
    progress: Real,
    gamma: Real = 10.0,
    maximum: Real = 1.0,
) -> float:
    """Return the predeclared DANN gradient-reversal coefficient."""

    progress = _coefficient(progress, "progress")
    maximum = _coefficient(maximum, "maximum")
    if isinstance(gamma, bool) or not isinstance(gamma, Real):
        raise TypeError("gamma must be a real number")
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError("gamma must be finite and positive")
    return maximum * (2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)


class ClassConditionedSubjectHead(nn.Module):
    """Predict a fit-subject ID from the slice for the true action class."""

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        num_classes: int = NUM_ACTION_CLASSES,
        num_subjects: int = NUM_FIT_SUBJECTS,
    ) -> None:
        super().__init__()
        dimensions = (feature_dim, num_classes, num_subjects)
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in dimensions
        ):
            raise TypeError("subject head dimensions must be integers")
        expected = (FEATURE_DIM, NUM_ACTION_CLASSES, NUM_FIT_SUBJECTS)
        if dimensions != expected:
            raise ValueError(
                "subject head requires feature_dim=256, num_classes=14, "
                "and num_subjects=8"
            )
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.num_subjects = num_subjects
        self.classifier = nn.Linear(feature_dim, num_classes * num_subjects)

    def forward(
        self,
        features: torch.Tensor,
        action_targets: torch.Tensor,
        coefficient: Real,
    ) -> torch.Tensor:
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            shape = (
                None
                if not isinstance(features, torch.Tensor)
                else tuple(features.shape)
            )
            raise ValueError(f"features must have shape (N, 256), got {shape}")
        if features.shape[0] < 1 or features.shape[1] != self.feature_dim:
            raise ValueError(
                f"features must have shape (N, {self.feature_dim}) with N at least 1"
            )
        if not features.dtype.is_floating_point:
            raise ValueError("features must use a floating-point dtype")
        if features.dtype != self.classifier.weight.dtype:
            raise ValueError("features dtype must match the subject head dtype")
        if features.device != self.classifier.weight.device:
            raise ValueError("features device must match the subject head device")
        if not torch.isfinite(features).all().item():
            raise ValueError("features must contain only finite values")
        if not isinstance(action_targets, torch.Tensor) or action_targets.ndim != 1:
            shape = (
                None
                if not isinstance(action_targets, torch.Tensor)
                else tuple(action_targets.shape)
            )
            raise ValueError(f"action_targets must have shape (N,), got {shape}")
        if action_targets.shape[0] != features.shape[0]:
            raise ValueError("action_targets must align with the feature batch")
        if action_targets.dtype != torch.long:
            raise ValueError("action_targets must use torch.long dtype")
        if action_targets.device != features.device:
            raise ValueError("action_targets device must match features")
        if torch.any(action_targets < 0).item() or torch.any(
            action_targets >= self.num_classes
        ).item():
            raise ValueError("action_targets must be between 0 and 13")

        reversed_features = gradient_reverse(features, coefficient)
        all_logits = self.classifier(reversed_features).view(
            features.shape[0], self.num_classes, self.num_subjects
        )
        rows = torch.arange(features.shape[0], device=features.device)
        return all_logits[rows, action_targets]
