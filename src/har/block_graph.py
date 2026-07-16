"""Block-wise spatial graph convolution with graph-distance encoding.

This is a small, independent implementation of the static spatial operator
described by Zhou et al., *BlockGCN: Redefine Topology Awareness for
Skeleton-Based Action Recognition* (CVPR 2024).  It keeps only the two parts
needed for the repository's bounded comparison: feature blocks aggregate over
learned static topologies, and an optional shortest-path-distance lookup adds
physical-topology information.  Temporal processing, persistent homology,
normalization, activation, and residual connections remain the caller's job.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BlockSpatialGraphConv(nn.Module):
    """Apply capacity-matched block-wise graph convolution to skeleton data.

    Args:
        in_ch: Input feature channels.
        out_ch: Output feature channels.
        adjacency: Frozen physical adjacency with shape ``(K, V, V)``.  The
            undirected union of its subsets must connect every joint.
        use_spd: Whether shortest-path-distance encodings contribute to the
            topology.  The lookup remains present when disabled so plain and
            SPD variants have identical parameters and state-dict layouts.

    The number of feature blocks follows the bounded BlockGCN rule used by the
    experiment: one for inputs of at most eight channels, otherwise eight.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        adjacency: torch.Tensor,
        use_spd: bool = True,
    ) -> None:
        super().__init__()
        if in_ch <= 0 or out_ch <= 0:
            raise ValueError("in_ch and out_ch must be positive")

        heads = 1 if in_ch <= 8 else 8
        if in_ch % heads != 0 or out_ch % heads != 0:
            raise ValueError(
                f"in_ch and out_ch must be divisible by {heads} feature blocks"
            )

        distances = self.shortest_path_distances(adjacency).to(adjacency.device)
        frozen_adjacency = adjacency.detach().clone()
        subsets, joints, _ = frozen_adjacency.shape

        self.in_ch = int(in_ch)
        self.out_ch = int(out_ch)
        self.k = int(subsets)
        self.num_joints = int(joints)
        self.num_heads = int(heads)
        self.use_spd = bool(use_spd)
        self.max_distance = int(distances.max().item())

        self.register_buffer("physical_adjacency", frozen_adjacency)
        self.register_buffer("shortest_path", distances)

        identity = torch.eye(
            joints,
            dtype=frozen_adjacency.dtype,
            device=frozen_adjacency.device,
        )
        self.block_topology = nn.Parameter(
            identity.expand(subsets, heads, joints, joints).clone()
        )
        self.distance_lookup = nn.Parameter(
            torch.zeros(
                subsets,
                heads,
                self.max_distance + 1,
                dtype=frozen_adjacency.dtype,
                device=frozen_adjacency.device,
            )
        )
        self.value = nn.ModuleList(
            [
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=1,
                    groups=heads,
                )
                for _ in range(subsets)
            ]
        ).to(device=frozen_adjacency.device, dtype=frozen_adjacency.dtype)

    @staticmethod
    def shortest_path_distances(adjacency: torch.Tensor) -> torch.Tensor:
        """Return all-pairs distances from the undirected subset union.

        Distances are computed once on CPU because the physical topology is a
        small construction-time constant.  Rejecting disconnected graphs here
        avoids silently assigning a distance embedding to unreachable joints.
        """

        if not isinstance(adjacency, torch.Tensor) or adjacency.ndim != 3:
            shape = (
                None
                if not isinstance(adjacency, torch.Tensor)
                else tuple(adjacency.shape)
            )
            raise ValueError(f"adjacency must have shape (K, V, V), got {shape}")
        if adjacency.shape[0] < 1 or adjacency.shape[1] < 1:
            raise ValueError("adjacency must contain at least one subset and joint")
        if adjacency.shape[1] != adjacency.shape[2]:
            raise ValueError("adjacency matrices must be square")
        if not adjacency.dtype.is_floating_point:
            raise ValueError("adjacency must use a floating-point dtype")
        if not torch.isfinite(adjacency).all().item():
            raise ValueError("adjacency must contain only finite values")

        joints = int(adjacency.shape[-1])
        union = adjacency.detach().to(device="cpu").abs().sum(dim=0).ne(0)
        union = union | union.transpose(0, 1)

        unreachable = joints + 1
        distances = torch.full((joints, joints), unreachable, dtype=torch.long)
        distances[union] = 1
        distances.fill_diagonal_(0)
        for intermediate in range(joints):
            through = (
                distances[:, intermediate].unsqueeze(1)
                + distances[intermediate, :].unsqueeze(0)
            )
            distances = torch.minimum(distances, through)

        if torch.any(distances > joints):
            raise ValueError("the undirected adjacency union must be connected")
        return distances

    @staticmethod
    def _column_normalize(weight: torch.Tensor) -> torch.Tensor:
        return weight / weight.norm(p=2, dim=-2, keepdim=True).clamp_min(1e-4)

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor) or x.ndim != 4:
            shape = None if not isinstance(x, torch.Tensor) else tuple(x.shape)
            raise ValueError(f"x must have shape (N, C, T, V), got {shape}")
        if x.shape[1] != self.in_ch:
            raise ValueError(f"expected {self.in_ch} input channels, got {x.shape[1]}")
        if x.shape[2] < 1 or x.shape[3] != self.num_joints:
            raise ValueError(
                f"expected at least one frame and {self.num_joints} joints, "
                f"got T={x.shape[2]} V={x.shape[3]}"
            )
        if not x.dtype.is_floating_point:
            raise ValueError("x must use a floating-point dtype")
        if x.dtype != self.block_topology.dtype:
            raise ValueError(
                f"x dtype {x.dtype} does not match module dtype "
                f"{self.block_topology.dtype}"
            )
        if x.device != self.block_topology.device:
            raise ValueError(
                f"x device {x.device} does not match module device "
                f"{self.block_topology.device}"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return block-wise spatial features with shape ``(N, out_ch, T, V)``."""

        self._validate_input(x)
        topology = self._column_normalize(self.block_topology)
        if self.use_spd:
            distance_topology = self.distance_lookup[:, :, self.shortest_path]
            topology = topology + self._column_normalize(distance_topology)

        batch, _, frames, joints = x.shape
        blocked = x.reshape(
            batch,
            self.num_heads,
            self.in_ch // self.num_heads,
            frames,
            joints,
        )
        output = None
        for subset in range(self.k):
            aggregated = torch.einsum(
                "nhctv,hvw->nhctw", blocked, topology[subset]
            ).reshape(batch, self.in_ch, frames, joints)
            current = self.value[subset](aggregated)
            output = current if output is None else output + current
        return output
