from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from numpy.typing import ArrayLike

from .memory import CenterTable, Cluster
from .vectors import NormalizedEmbeddings, normalize_embeddings, unit_center


@dataclass(frozen=True)
class EngineConfig:
    assignment_threshold: float = 0.45
    review_threshold: float = 0.85
    review_days: int = 7
    review_rounds: int = 4
    budget_window: int = 100
    memory_days: int | None = None

    def __post_init__(self) -> None:
        if not -1 <= self.assignment_threshold <= 1:
            raise ValueError("assignment_threshold must be in [-1, 1]")
        if not -1 <= self.review_threshold <= 1:
            raise ValueError("review_threshold must be in [-1, 1]")
        for name in ("review_days", "review_rounds", "budget_window"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.memory_days is not None and (
            type(self.memory_days) is not int or self.memory_days < 1
        ):
            raise ValueError("memory_days must be a positive integer or None")


class StreamEngine:
    def __init__(
        self,
        embeddings: ArrayLike | NormalizedEmbeddings,
        config: EngineConfig | None = None,
        budget: int | None = None,
        delay: int = 0,
        observer: Callable[[dict, "StreamEngine"], None] | None = None,
    ) -> None:
        if budget is not None and (type(budget) is not int or budget < 1):
            raise ValueError("budget must be a positive integer or None")
        if type(delay) is not int or delay < 0:
            raise ValueError("delay must be a nonnegative integer")
        self.embeddings = (
            embeddings.values if isinstance(embeddings, NormalizedEmbeddings)
            else normalize_embeddings(embeddings)
        )
        self.config = config or EngineConfig()
        self.budget = budget
        self.delay = delay
        self.observer = observer
        self.assignments: dict[int, int] = {}
        self.clusters: dict[int, Cluster] = {}
        self._center_table = CenterTable(self.embeddings.shape[1])
        self.pending: dict[int, dict[int, int]] = {}
        self.dates: dict[int, date] = {}
        self.confidence: dict[int, float] = {}
        self.request_log: list[dict] = []
        self.accepted_changes: list[dict] = []
        self.t = 0
        self.day: date | None = None
        self._day_label: str | None = None
        self.finished = False
        self._budget_times: deque[int] = deque()
        self._active: deque[int] = deque()
        self._memory_expiry: deque[int] = deque()
        self._next_cluster = 0
        self._event_seq = 0

    def _emit(self, kind: str, **values) -> None:
        seq = self._event_seq
        self._event_seq += 1
        if self.observer is None:
            return
        event = {
            "type": kind,
            "t": self.t,
            "seq": seq,
            "day": self._day_label,
            "row_id": None,
            **values,
        }
        self.observer(event, self)

    def _new_cluster(self) -> int:
        cluster_id = self._next_cluster
        self._next_cluster += 1
        self.clusters[cluster_id] = Cluster(
            born_t=self.t,
            vector_sum=np.zeros(self.embeddings.shape[1], dtype=np.float64),
        )
        return cluster_id

    def _is_pending(self, row_id: int) -> bool:
        return row_id in self.pending.get(self.assignments[row_id], ())

    def _clear_pending(self, row_id: int) -> bool:
        target = self.assignments[row_id]
        waiting = self.pending.get(target)
        if waiting is None:
            return False
        was_pending = waiting.pop(row_id, None) is not None
        if not waiting:
            del self.pending[target]
        return was_pending

    def _admit(self, row_id: int, reason: str) -> None:
        if not self._memory_eligible(row_id):
            self._clear_pending(row_id)
            return
        target = self.assignments[row_id]
        cluster = self.clusters[target]
        if row_id in cluster.memory:
            return
        cluster.remember(row_id, self.embeddings[row_id])
        self._center_table.update(target, cluster.center)
        self._clear_pending(row_id)
        self._emit(
            "inclusion", row_id=row_id, target=target,
            target_born_t=cluster.born_t, reason=reason,
        )

    def _memory_eligible(self, row_id: int) -> bool:
        memory_days = self.config.memory_days
        return memory_days is None or self.dates[row_id] + timedelta(days=memory_days) > self.day

    def _forget(self, row_id: int, cluster_id: int) -> bool:
        cluster = self.clusters[cluster_id]
        if not cluster.forget(row_id, self.embeddings[row_id]):
            return False
        self._center_table.update(cluster_id, cluster.center)
        return True

    def _expire_memory(self) -> None:
        if self.config.memory_days is None:
            return
        while self._memory_expiry and not self._memory_eligible(self._memory_expiry[0]):
            row_id = self._memory_expiry.popleft()
            target = self.assignments[row_id]
            was_in_memory = self._forget(row_id, target)
            was_pending = self._clear_pending(row_id)
            self._emit(
                "memory_expired", row_id=row_id, target=target,
                was_in_memory=was_in_memory, was_pending=was_pending,
                original_day=self.dates[row_id].isoformat(),
                expiry_day=(self.dates[row_id] +
                            timedelta(days=self.config.memory_days)).isoformat(),
            )

    def _centers(self, excluded: set[int] | None = None) -> tuple[list[int], np.ndarray]:
        ids, centers = [], []
        for cluster_id, cluster in self.clusters.items():
            center = cluster.center
            removed = cluster.memory & excluded if excluded else ()
            if removed:
                if len(removed) == len(cluster.memory):
                    continue
                removed_sum = self.embeddings[sorted(removed)].sum(axis=0, dtype=np.float64)
                center = unit_center(cluster.vector_sum - removed_sum)
            if center is not None:
                ids.append(cluster_id)
                centers.append(center)
        if not centers:
            return ids, np.empty((0, self.embeddings.shape[1]), dtype=np.float64)
        return ids, np.array(centers)

    def _best_target(
        self, row_id: int, ids: list[int], centers: np.ndarray
    ) -> tuple[int | None, float]:
        if not ids:
            return None, 1.0
        similarities = centers @ self.embeddings[row_id]
        best = int(similarities.argmax())
        similarity = min(max(float(similarities[best]), -1.0), 1.0)
        if similarity > self.config.assignment_threshold:
            return ids[best], similarity
        return None, 1.0

    def arrive(self, row_id: int, day: date | str) -> None:
        if self.finished:
            raise RuntimeError("stream already finished")
        if type(row_id) is not int or not 0 <= row_id < len(self.embeddings):
            raise ValueError("row_id must index an embedding")
        if row_id in self.assignments:
            raise ValueError("each row_id may arrive only once")
        if isinstance(day, str):
            day = date.fromisoformat(day)
        if type(day) is not date:
            raise ValueError("day must be an ISO date or datetime.date")
        if self.day is not None and day < self.day:
            raise ValueError("arrival dates must be nondecreasing")
        if day != self.day:
            previous_day = self._day_label
            if previous_day is not None:
                self._review_day()
            self.day = day
            self._day_label = day.isoformat()
            if previous_day is not None:
                self._emit("day_transition", previous_day=previous_day, new_day=self._day_label)
                self._expire_memory()
        self.t += 1
        self.dates[row_id] = day
        self._active.append(row_id)
        if self.config.memory_days is not None:
            self._memory_expiry.append(row_id)
        ids, centers = self._center_table.view()
        target, confidence = self._best_target(row_id, ids, centers)
        existing = target is not None
        if target is None:
            target = self._new_cluster()
        self.assignments[row_id] = target
        self.clusters[target].members.add(row_id)
        self.confidence[row_id] = confidence
        self._admit(row_id, "arrival")
        self._emit(
            "arrival", row_id=row_id, target=target,
            existing_target=existing, target_born_t=self.clusters[target].born_t,
        )
        waiting = self.pending.get(target)
        if waiting:
            for pending_row in list(waiting):
                remaining = waiting[pending_row] - 1
                waiting[pending_row] = remaining
                if remaining == 0:
                    self._admit(pending_row, "delay_elapsed")
        self._emit("arrival_complete", row_id=row_id, target=target)

    def _budget_available(self) -> bool:
        while self._budget_times and self._budget_times[0] <= self.t - self.config.budget_window:
            self._budget_times.popleft()
        return self.budget is None or len(self._budget_times) < self.budget

    def _move_delay(self, existing_target: bool) -> int:
        return self.delay

    def _request_move(
        self, row_id: int, target: int | None, confidence: float, round_index: int
    ) -> int | None:
        source = self.assignments[row_id]
        if target == source:
            self.confidence[row_id] = confidence
            return source
        if target is not None and target not in self.clusters:
            raise ValueError("target does not exist")
        accepted = self._budget_available()
        existing = target is not None
        request = {
            "t": self.t,
            "day": self._day_label,
            "row_id": row_id,
            "source": source,
            "target": target,
            "existing_target": existing,
            "accepted": accepted,
            "round": round_index,
            "confidence": confidence,
        }
        self.request_log.append(request)
        self._emit("review_request", **request)
        if not accepted:
            self._emit("blocked", **request)
            return None
        accepted_target = target if existing else self._next_cluster
        delay = self._move_delay(existing)
        details = {
            "row_id": row_id,
            "source": source,
            "target": accepted_target,
            "existing_target": existing,
            "target_born_t": self.clusters[target].born_t if existing else self.t,
            "source_born_t": self.clusters[source].born_t,
            "round": round_index,
            "confidence": confidence,
            "was_pending": self._is_pending(row_id),
            "move_index": len(self.accepted_changes),
            "effective_delay": delay,
        }
        self._emit("before_move", **details)
        if not existing:
            target = self._new_cluster()
        self._forget(row_id, source)
        self._clear_pending(row_id)
        self.clusters[source].members.remove(row_id)
        self.assignments[row_id] = target
        self.clusters[target].members.add(row_id)
        self.confidence[row_id] = confidence
        self._budget_times.append(self.t)
        change = {"t": self.t, **details}
        self.accepted_changes.append(change)
        self._emit("move", **details)
        if existing and delay > 0 and self._memory_eligible(row_id):
            self.pending.setdefault(target, {})[row_id] = delay
        else:
            self._admit(row_id, "move" if existing else "new_cluster")
        self._emit("move_complete", **details)
        return target

    def _refresh_confidence(self, rows: list[int]) -> None:
        for row_id in rows:
            center = self.clusters[self.assignments[row_id]].center
            self.confidence[row_id] = (
                min(max(float(center @ self.embeddings[row_id]), -1.0), 1.0)
                if center is not None else -1.0
            )

    def _review_round(self, candidates: list[int], round_index: int) -> None:
        if not candidates:
            return
        ids, centers = self._centers(set(candidates))
        for row_id in candidates:
            target, confidence = self._best_target(row_id, ids, centers)
            accepted_target = self._request_move(row_id, target, confidence, round_index)
            if (target is None and accepted_target is not None and
                    row_id in self.clusters[accepted_target].memory):
                ids.append(accepted_target)
                centers = np.vstack((centers, self.embeddings[row_id]))

    def _review_day(self) -> None:
        cutoff = self.day - timedelta(days=self.config.review_days - 1)
        while self._active and self.dates[self._active[0]] < cutoff:
            self._active.popleft()
        rows = list(self._active)
        self._refresh_confidence(rows)
        for round_index in range(1, self.config.review_rounds + 1):
            candidates = [
                row_id for row_id in rows
                if self.confidence[row_id] < self.config.review_threshold
            ]
            self._review_round(candidates, round_index)
            if candidates:
                self._refresh_confidence(rows)
            self._emit("review_round_end", round=round_index)

    def finish(self) -> None:
        if self.finished:
            raise RuntimeError("stream already finished")
        if self.day is not None:
            self._review_day()
        self.finished = True
        self._emit("finish")
