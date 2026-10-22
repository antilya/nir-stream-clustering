from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

from .vectors import unit_center


@dataclass
class Cluster:
    born_t: int
    vector_sum: np.ndarray
    members: set[int] = field(default_factory=set)
    memory: set[int] = field(default_factory=set)
    center: np.ndarray | None = field(init=False, default=None)

    def remember(self, row_id: int, embedding: np.ndarray) -> None:
        self.memory.add(row_id)
        self.vector_sum += embedding
        self.center = unit_center(self.vector_sum)

    def forget(self, row_id: int, embedding: np.ndarray) -> bool:
        if row_id not in self.memory:
            return False
        self.memory.remove(row_id)
        if self.memory:
            self.vector_sum -= embedding
            self.center = unit_center(self.vector_sum)
        else:
            self.vector_sum.fill(0)
            self.center = None
        return True


class CenterTable:
    def __init__(self, dimensions: int) -> None:
        self._ids: list[int] = []
        self._vectors = np.empty((0, dimensions), dtype=np.float64)

    def view(self) -> tuple[list[int], np.ndarray]:
        return self._ids, self._vectors[:len(self._ids)]

    def update(self, cluster_id: int, center: np.ndarray | None) -> None:
        size = len(self._ids)
        row = bisect_left(self._ids, cluster_id)
        present = row < size and self._ids[row] == cluster_id

        if center is None:
            if present:
                self._ids.pop(row)
                self._vectors[row:size - 1] = self._vectors[row + 1:size]
            return

        if not present:
            if size == len(self._vectors):
                capacity = max(8, size * 2)
                vectors = np.empty((capacity, self._vectors.shape[1]), dtype=np.float64)
                vectors[:size] = self._vectors
                self._vectors = vectors
            self._vectors[row + 1:size + 1] = self._vectors[row:size]
            self._ids.insert(row, cluster_id)
        self._vectors[row] = center


@dataclass
class Pending:
    target: int
    remaining: int
    transfer_t: int
    initial_delay: int
