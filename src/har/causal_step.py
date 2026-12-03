"""Single-update inference that caches causal TCN layer inputs."""

from __future__ import annotations

import torch
from torch.nn import functional as F


def _pointwise(values, convolution):
    return F.linear(values, convolution.weight.squeeze(-1), convolution.bias)


@torch.inference_mode()
def cached_tcn_update(model, embeddings, state=None):
    """Return class logits, boundary logits, and next state for one update.

    Pass an eval-mode CausalTCN and one embedding per batch item, shaped (B,D).
    Its layer histories reproduce the zero padding of a new recording. Reset
    state to None for each new recording and keep the same model for its life.
    """
    if model.training:
        raise ValueError("cached TCN updates require evaluation mode")
    if embeddings.ndim != 2 or embeddings.shape[-1] != model.input_dim:
        raise ValueError(f"embeddings must have shape (B,{model.input_dim})")

    hidden = _pointwise(embeddings, model.input_projection)
    if state is None:
        state = tuple(hidden.new_zeros((len(hidden), block.left_context, model.hidden_dim))
                      for block in model.blocks)
    elif len(state) != len(model.blocks):
        raise ValueError("cached TCN state must cover every residual block")

    next_state = []
    for block, previous in zip(model.blocks, state, strict=True):
        if previous.shape != (len(hidden), block.left_context, model.hidden_dim):
            raise ValueError("cached TCN state does not match the input batch or layer history")
        current = hidden[:, None]
        if block.left_context:
            dilation = block.conv.dilation[0]
            window = torch.cat((previous[:, ::dilation], current), dim=1)
            next_state.append(torch.cat((previous[:, 1:], current), dim=1))
        else:
            window = current
            next_state.append(previous)
        # Conv1d stores weights as (output channels, input channels, taps).
        taps = window.transpose(1, 2).flatten(1)
        transformed = F.linear(taps, block.conv.weight.flatten(1), block.conv.bias)
        hidden = F.relu(hidden + F.relu(transformed))

    return (
        _pointwise(hidden, model.class_head),
        _pointwise(hidden, model.boundary_head).squeeze(-1),
        tuple(next_state),
    )
