"""Skeleton graph with the spatial partitioning strategy from ST-GCN (Yan et al. 2018)."""

import numpy as np


class Graph:
    """Builds the (K, V, V) adjacency stack for ST-GCN.

    Spatial partition: for each 1-hop neighborhood, split edges into
    root / centripetal (closer to center) / centrifugal (farther from center).
    """

    def __init__(self, parents, center=0):
        V = len(parents)
        self.num_nodes = V
        edges = [(j, p) for j, p in enumerate(parents) if p >= 0]

        adj = np.eye(V)
        for j, p in edges:
            adj[j, p] = adj[p, j] = 1

        # hop distance to the center joint via BFS over the skeleton tree
        hop = np.full(V, np.inf)
        hop[center] = 0
        frontier = [center]
        neighbors = {v: [] for v in range(V)}
        for j, p in edges:
            neighbors[j].append(p)
            neighbors[p].append(j)
        while frontier:
            nxt = []
            for u in frontier:
                for v in neighbors[u]:
                    if hop[v] == np.inf:
                        hop[v] = hop[u] + 1
                        nxt.append(v)
            frontier = nxt

        norm_adj = adj / adj.sum(axis=1, keepdims=True)

        A = np.zeros((3, V, V))
        for v in range(V):
            for u in range(V):
                if adj[u, v] == 0:
                    continue
                if hop[u] == hop[v]:
                    A[0, u, v] = norm_adj[u, v]  # root (self + same-distance)
                elif hop[u] < hop[v]:
                    A[1, u, v] = norm_adj[u, v]  # centripetal
                else:
                    A[2, u, v] = norm_adj[u, v]  # centrifugal
        self.A = A.astype(np.float32)
