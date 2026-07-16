"""Small classifier heads for frozen ST-GCN temporal features."""

import torch
import torch.nn as nn


POOLING_VARIANTS = ("global", "endpoint", "endpoint_global", "recency_attention")
MAX_HEAD_PARAMETERS = 100_000


class TemporalPoolingHead(nn.Module):
    """Pool oldest-to-newest temporal tokens and classify the result."""

    def __init__(
        self,
        variant,
        num_classes,
        token_dim=256,
        token_count=12,
        attention_dim=32,
    ):
        super().__init__()
        if variant not in POOLING_VARIANTS:
            raise ValueError(
                f"unknown temporal pooling variant {variant!r}; expected one of {POOLING_VARIANTS}"
            )
        if num_classes <= 0 or token_dim <= 0 or token_count <= 0:
            raise ValueError("num_classes, token_dim, and token_count must be positive")
        if attention_dim <= 0:
            raise ValueError("attention_dim must be positive")

        self.variant = variant
        self.token_dim = token_dim
        self.token_count = token_count
        classifier_dim = token_dim * 2 if variant == "endpoint_global" else token_dim
        self.classifier = nn.Linear(classifier_dim, num_classes)

        if variant == "recency_attention":
            self.content_score = nn.Sequential(
                nn.Linear(token_dim, attention_dim),
                nn.Tanh(),
                nn.Linear(attention_dim, 1),
            )
            self.recency_bias = nn.Parameter(torch.zeros(token_count))

        parameter_count = sum(parameter.numel() for parameter in self.parameters())
        if parameter_count >= MAX_HEAD_PARAMETERS:
            raise ValueError(
                f"temporal pooling head has {parameter_count:,} parameters; "
                f"limit is <{MAX_HEAD_PARAMETERS:,}"
            )

    def _validate_tokens(self, tokens):
        if tokens.ndim != 3:
            raise ValueError(
                f"tokens must have shape (N, T, {self.token_dim}), got {tuple(tokens.shape)}"
            )
        if tokens.shape[1] == 0:
            raise ValueError("tokens must contain at least one temporal position")
        if tokens.shape[1] > self.token_count:
            raise ValueError(
                f"received {tokens.shape[1]} tokens, but token_count is {self.token_count}"
            )
        if tokens.shape[2] != self.token_dim:
            raise ValueError(
                f"expected token dimension {self.token_dim}, got {tokens.shape[2]}"
            )

    def forward(self, tokens):
        self._validate_tokens(tokens)
        global_feature = tokens.mean(dim=1)
        if self.variant == "global":
            pooled = global_feature
        elif self.variant == "endpoint":
            pooled = tokens[:, -1]
        elif self.variant == "endpoint_global":
            pooled = torch.cat((global_feature, tokens[:, -1]), dim=1)
        else:
            content = self.content_score(tokens).squeeze(-1)
            position = self.recency_bias[-tokens.shape[1]:]
            weights = torch.softmax(content + position, dim=1)
            pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)
        return self.classifier(pooled)

    def initialize_from_classifier(self, weight, bias=None):
        """Initialize from an ST-GCN classifier, preserving global logits when possible."""
        source_weight = torch.as_tensor(weight).detach()
        if source_weight.ndim == 4 and source_weight.shape[2:] == (1, 1):
            source_weight = source_weight[:, :, 0, 0]
        expected = (self.classifier.out_features, self.token_dim)
        if tuple(source_weight.shape) != expected:
            raise ValueError(
                f"classifier weight must have shape {expected} or {expected + (1, 1)}, "
                f"got {tuple(source_weight.shape)}"
            )
        if bias is None:
            source_bias = torch.zeros(
                self.classifier.out_features,
                dtype=source_weight.dtype,
                device=source_weight.device,
            )
        else:
            source_bias = torch.as_tensor(bias).detach()
            if tuple(source_bias.shape) != (self.classifier.out_features,):
                raise ValueError(
                    f"classifier bias must have shape {(self.classifier.out_features,)}, "
                    f"got {tuple(source_bias.shape)}"
                )

        with torch.no_grad():
            self.classifier.weight.zero_()
            self.classifier.weight[:, :self.token_dim].copy_(source_weight)
            self.classifier.bias.copy_(source_bias)
            if self.variant == "recency_attention":
                self.content_score[-1].weight.zero_()
                self.content_score[-1].bias.zero_()
                self.recency_bias.zero_()
        return self


def build_temporal_pooling_head(
    variant,
    num_classes,
    token_dim=256,
    token_count=12,
    attention_dim=32,
    classifier_weight=None,
    classifier_bias=None,
):
    """Build a bounded temporal pooling head, optionally from a source classifier."""
    head = TemporalPoolingHead(
        variant,
        num_classes,
        token_dim=token_dim,
        token_count=token_count,
        attention_dim=attention_dim,
    )
    if classifier_weight is not None:
        head.initialize_from_classifier(classifier_weight, classifier_bias)
    elif classifier_bias is not None:
        raise ValueError("classifier_bias requires classifier_weight")
    return head


class OfflineDenseTokenUpperBound(nn.Module):
    """Bidirectional recording-level diagnostic; never valid for deployment."""

    def __init__(
        self,
        num_classes,
        token_dim=256,
        token_count=12,
        projected_dim=32,
        hidden_dim=128,
    ):
        super().__init__()
        self.token_dim = token_dim
        self.token_count = token_count
        self.token_proj = nn.Linear(token_dim, projected_dim)
        self.update_proj = nn.Linear(token_count * projected_dim, hidden_dim)
        self.temporal = nn.ModuleList(
            [nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1) for _ in range(2)]
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, tokens):
        if tokens.ndim != 3 or tokens.shape[1:] != (
            self.token_count,
            self.token_dim,
        ):
            raise ValueError(
                "recording tokens must have shape "
                f"(updates, {self.token_count}, {self.token_dim})"
            )
        features = torch.relu(self.token_proj(tokens)).flatten(1)
        features = torch.relu(self.update_proj(features)).transpose(0, 1).unsqueeze(0)
        for convolution in self.temporal:
            features = features + torch.relu(convolution(features))
        return self.classifier(features.squeeze(0).transpose(0, 1))
