"""Channel-wise topology refinement for skeleton graph convolution.

This is an independent implementation of the CTR-GC equations described by
Chen et al., *Channel-wise Topology Refinement Graph Convolution for
Skeleton-Based Action Recognition* (ICCV 2021).  For each physical graph
subset, a shared base topology is refined by sample- and channel-specific
joint relations before aggregating projected joint features.

The authors' reference repository is distributed under CC BY-NC 4.0.  This
module was written from the paper's equations and does not copy its source.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CTRSpatialGraphConv(nn.Module):
    """Spatial graph convolution with optional channel-wise refinement.

    Args:
        in_ch: Input feature channels.
        out_ch: Output feature channels.
        k: Number of physical adjacency subsets.
        num_joints: Joint count shared by inputs and adjacency matrices.
        relation_channels: Width used to estimate pairwise joint relations.
        dynamic: Whether the sample-specific refinement contributes to the
            topology.  Static instances retain the same parameters so they
            are exact capacity-matched controls.

    The explicit joint count makes ``base_offset`` countable and serializable
    before the first forward pass, which keeps checkpoints and run budgets
    deterministic.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int,
        num_joints: int,
        relation_channels: int | None = None,
        dynamic: bool = True,
    ) -> None:
        super().__init__()
        if in_ch <= 0 or out_ch <= 0 or k <= 0 or num_joints <= 0:
            raise ValueError("in_ch, out_ch, k, and num_joints must be positive")
        if relation_channels is None:
            relation_channels = 8 if in_ch <= 9 else max(1, in_ch // 8)
        if relation_channels <= 0:
            raise ValueError("relation_channels must be positive")

        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = int(k)
        self.num_joints = int(num_joints)
        self.relation_channels = int(relation_channels)
        self.dynamic = bool(dynamic)

        self.value = nn.ModuleList(
            [nn.Conv2d(in_ch, out_ch, kernel_size=1) for _ in range(k)]
        )
        self.query = nn.ModuleList(
            [nn.Conv2d(in_ch, relation_channels, kernel_size=1) for _ in range(k)]
        )
        self.key = nn.ModuleList(
            [nn.Conv2d(in_ch, relation_channels, kernel_size=1) for _ in range(k)]
        )
        self.relation = nn.ModuleList(
            [nn.Conv2d(relation_channels, out_ch, kernel_size=1) for _ in range(k)]
        )

        # The physical topology is always present.  Both learned additions are
        # zero at initialization, so the first forward uses that topology
        # exactly while still giving alpha an immediate learning signal.
        self.alpha = nn.Parameter(torch.zeros(1))
        self.base_offset = nn.Parameter(
            torch.zeros(self.k, self.num_joints, self.num_joints)
        )

    def _validate(self, x: torch.Tensor, A: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            shape = None if not isinstance(x, torch.Tensor) else tuple(x.shape)
            raise ValueError(f"x must have shape (N, C, T, V), got {shape}")
        if x.shape[1] != self.in_ch:
            raise ValueError(f"expected {self.in_ch} input channels, got {x.shape[1]}")
        if x.shape[2] < 1 or x.shape[3] < 1:
            raise ValueError("x must contain at least one time step and one joint")
        if not isinstance(A, torch.Tensor) or A.ndim != 3:
            shape = None if not isinstance(A, torch.Tensor) else tuple(A.shape)
            raise ValueError(f"A must have shape (K, V, V), got {shape}")
        if A.shape[0] != self.k:
            raise ValueError(f"expected {self.k} adjacency subsets, got {A.shape[0]}")
        if A.shape[1] != A.shape[2]:
            raise ValueError("adjacency matrices must be square")
        if A.shape[1] != self.num_joints or x.shape[3] != self.num_joints:
            raise ValueError(
                f"expected {self.num_joints} joints, got A={A.shape[1]} x={x.shape[3]}"
            )
        if not (x.dtype.is_floating_point and A.dtype.is_floating_point):
            raise ValueError("x and A must use floating-point dtypes")

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """Aggregate ``x`` over ``A`` and return ``(N, out_ch, T, V)``."""

        self._validate(x, A)
        A = A.to(device=x.device, dtype=x.dtype)

        output = None
        for subset in range(self.k):
            topology = A[subset] + self.base_offset[subset]
            if self.dynamic:
                # Temporal pooling makes the joint relation specific to each
                # sample but shared across the frames of this graph block.
                query = self.query[subset](x).mean(dim=2)
                key = self.key[subset](x).mean(dim=2)
                # This repository stores A[input_joint, output_joint].  CTR-GC
                # defines relation[output, input] = q_output - k_input, so the
                # expanded tensor is transposed into the local convention here.
                pairwise = torch.tanh(query.unsqueeze(-2) - key.unsqueeze(-1))
                refinement = self.relation[subset](pairwise)
                topology = topology.unsqueeze(0).unsqueeze(0) + (
                    self.alpha * refinement
                )
            projected = self.value[subset](x)
            if topology.ndim == 2:
                current = torch.einsum("nctv,vw->nctw", projected, topology)
            else:
                current = torch.einsum("nctv,ncvw->nctw", projected, topology)
            output = current if output is None else output + current
        return output
