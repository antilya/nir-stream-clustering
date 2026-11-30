from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike

from ..core.engine import EngineConfig, StreamEngine
from ..core.evaluation import Evaluator, transfer_category
from ..core.vectors import NormalizedEmbeddings


class PrecisionEngine(StreamEngine):
    def __init__(
        self,
        embeddings: ArrayLike | NormalizedEmbeddings,
        *,
        config: EngineConfig | None,
        budget: int | None,
        delay: int,
        evaluator: Evaluator,
        precision: Fraction,
        phase: int,
    ) -> None:
        if not isinstance(precision, Fraction) or not 0 <= precision <= 1:
            raise ValueError("precision must be a fraction in [0, 1]")
        if type(phase) is not int or not 0 <= phase < precision.denominator:
            raise ValueError("phase must be in [0, precision denominator)")
        super().__init__(embeddings, config, budget, delay, observer=evaluator)
        self.evaluator = evaluator
        self.precision = precision
        self.phase = phase
        self.admissions: list[dict] = []
        self.rejections: list[dict] = []

    def _move_delay(self, existing_target: bool) -> int:
        return self.delay if existing_target else 0

    def _select_target(
        self, row_id: int, source: int, label: str, wanted: str,
    ) -> tuple[int | None, float, dict[str, int]]:
        ids, _ = self._center_table.view()
        counts = {"correct": 0, "error": 0}
        selected, score = None, -float("inf")
        vector = self.embeddings[row_id]
        for target in ids:
            if target == source:
                continue
            category = transfer_category(self.evaluator.cluster_counts[target], label)
            if category == "ambiguous":
                continue
            counts[category] += 1
            if category != wanted:
                continue
            vector_sum = self.clusters[target].vector_sum
            similarity = float(vector_sum @ vector / float(np.linalg.norm(vector_sum)))
            similarity = min(max(similarity, -1.0), 1.0)
            if similarity > score:
                selected, score = target, similarity
        return selected, score, counts

    def _request_move(
        self, row_id: int, target: int | None, confidence: float, round_index: int,
    ) -> int | None:
        source = self.assignments[row_id]
        label = self.evaluator.labels[row_id]
        if (
            target is None
            or target == source
            or target not in self.clusters
            or label in self.evaluator.detected
            or (
                self.budget is not None
                and len(self._budget_times) >= self.budget
                and self._budget_times[-self.budget] > self.t - self.config.budget_window
            )
        ):
            return super()._request_move(row_id, target, confidence, round_index)

        n = len(self.admissions)
        numerator, denominator = self.precision.as_integer_ratio()
        current_correct = (n * numerator + self.phase) // denominator
        next_correct = ((n + 1) * numerator + self.phase) // denominator
        wanted = "correct" if next_correct > current_correct else "error"
        selected, score, counts = self._select_target(row_id, source, label, wanted)
        record = {
            "n": n,
            "row_id": row_id,
            "class_id": label,
            "source": source,
            "t": self.t,
            "day": self._day_label,
            "round": round_index,
            "native_target": target,
            "native_confidence": confidence,
            "support_correct_count": counts["correct"],
            "support_error_count": counts["error"],
        }
        if selected is None:
            record.update(desired_category=wanted, reason="missing_desired_support")
            self.rejections.append(record)
            self._emit("admission_rejected", **record)
            return None

        before = len(self.evaluator.transfers)
        accepted = super()._request_move(row_id, selected, score, round_index)
        if accepted != selected or len(self.evaluator.transfers) != before + 1:
            raise RuntimeError("precision admission did not produce one transfer")
        transfer = self.evaluator.transfers[-1]
        if not transfer["eligible"] or not transfer[wanted]:
            raise RuntimeError("precision admission changed the requested category")
        self.admissions.append({
            **record,
            "category": wanted,
            "target": selected,
            "confidence": score,
            "actual_delay": self.delay,
            "memory_eligible": self._memory_eligible(row_id),
            "move_index": transfer["move_index"],
            "pending": self._is_pending(row_id),
        })
        return accepted
