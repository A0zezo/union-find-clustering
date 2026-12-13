"""Union-find with union by size and path compression, used for single-linkage clustering.

Union-find makes "are these two in the same group" and "merge these groups" almost free,
which turns agglomerative single-linkage clustering from repeated relabelling into one
pass over the pairs that are close enough.
"""
from __future__ import annotations

import numpy as np


class DisjointSet:
    def __init__(self, size: int):
        if size < 0:
            raise ValueError("size must be non-negative")
        self.parent = list(range(size))
        self.size = [1] * size
        self.components = size

    def find(self, x: int) -> int:
        if not 0 <= x < len(self.parent):
            raise IndexError("index out of range")
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:          # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        """Merge the two sets. Returns False when they were already joined."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def groups(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for i in range(len(self.parent)):
            out.setdefault(self.find(i), []).append(i)
        return out

    def labels(self) -> list[int]:
        """Cluster label per element, numbered from 0 in order of first appearance."""
        mapping: dict[int, int] = {}
        out = []
        for i in range(len(self.parent)):
            root = self.find(i)
            if root not in mapping:
                mapping[root] = len(mapping)
            out.append(mapping[root])
        return out


def single_linkage(points, threshold: float):
    """Cluster points by joining every pair closer than threshold. Returns (labels, pairs_joined)."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError("points must be a 2-D array")
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    n = len(points)
    dsu = DisjointSet(n)
    joined = 0
    for i in range(n):
        deltas = points[i + 1:] - points[i]
        distances = np.sqrt((deltas ** 2).sum(axis=1))
        for offset in np.nonzero(distances <= threshold)[0]:
            if dsu.union(i, i + 1 + int(offset)):
                joined += 1
    return dsu.labels(), joined
