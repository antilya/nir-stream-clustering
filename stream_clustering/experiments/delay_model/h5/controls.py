from collections.abc import Callable
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike

from ....core.engine import EngineConfig, StreamEngine


def admission_fraction(result: dict, *, memory_days: int | None) -> dict:
    admitted = episodes = 0
    for transfer in result["transfers"]:
        age = transfer["age_days_at_transfer"]
        if memory_days is None or age < memory_days:
            episodes += 1
            admitted += transfer["include_time"] is not None
    return {
        "admitted": admitted,
        "live_existing_episodes": episodes,
        "fraction": [admitted, episodes] if episodes else None,
        "undefined_reason": None if episodes else "No accepted live existing transfer episodes",
    }


def _quota_summary(episodes: int, admitted: int, fraction: Fraction) -> dict:
    realised = Fraction(admitted, episodes) if episodes else None
    deviation = abs(realised - fraction) if realised is not None else None
    return {
        "own_live_existing_transfers": episodes,
        "immediate_admissions": admitted,
        "target_fraction": list(fraction.as_integer_ratio()),
        "realised_fraction": list(realised.as_integer_ratio()) if realised is not None else None,
        "absolute_fraction_deviation": list(deviation.as_integer_ratio()) if deviation is not None else None,
        "quota_floor_residual": list((fraction * episodes - admitted).as_integer_ratio()),
        "less_than_one_transfer_fraction": deviation < Fraction(1, episodes) if episodes else None,
        "undefined_reason": None if episodes else "No own accepted live existing transfer",
    }


def quota_accounting(result: dict, fraction: Fraction, *, memory_days: int | None) -> dict:
    own = admission_fraction(result, memory_days=memory_days)
    return _quota_summary(own["live_existing_episodes"], own["admitted"], fraction)


class ConfidenceQuotaEngine(StreamEngine):
    def __init__(
        self,
        embeddings: ArrayLike,
        config: EngineConfig | None = None,
        budget: int | None = None,
        observer: Callable[[dict, StreamEngine], None] | None = None,
        *,
        fraction: Fraction,
    ) -> None:
        if not isinstance(fraction, Fraction) or not 0 <= fraction <= 1:
            raise ValueError("fraction must be a Fraction in [0, 1]")
        super().__init__(embeddings, config, budget, observer=observer)
        self.delay = 0 if fraction == 1 else len(self.embeddings) + 1
        self.fraction = fraction
        self._eligible_moves = 0
        self._immediate_indices: set[int] = set()
        self.round_diagnostics: list[dict] = []

    def _move_delay(self, existing_target: bool) -> int:
        if len(self.accepted_changes) in self._immediate_indices:
            return 0
        return self.delay

    def _preview(
        self, candidates: list[int]
    ) -> tuple[list[tuple[int, int | None, float, int | None]], list[tuple[float, int]]]:
        ids, centers = self._centers(set(candidates))
        next_cluster = self._next_cluster
        move_index = len(self.accepted_changes)
        remaining = None
        if self.budget is not None:
            cutoff = self.t - self.config.budget_window
            remaining = self.budget - sum(t > cutoff for t in self._budget_times)
        steps, qualifying = [], []
        for row in candidates:
            target, confidence = self._best_target(row, ids, centers)
            if self.assignments[row] == target:
                result = target
            elif remaining == 0:
                result = None
            else:
                live = self._memory_eligible(row)
                result = target
                if target is None:
                    result = next_cluster
                    next_cluster += 1
                    if live:
                        ids.append(result)
                        centers = np.vstack((centers, self.embeddings[row]))
                elif live:
                    qualifying.append((-confidence, move_index))
                move_index += 1
                if remaining is not None:
                    remaining -= 1
            steps.append((row, target, confidence, result))
        return steps, qualifying

    def _review_round(self, candidates: list[int], round_index: int) -> None:
        # Existing centers stay fixed within a round. Only newborn admissions
        # affect later targets, and the confidence policy never delays them.
        steps, ranked = self._preview(candidates) if candidates else ([], [])
        before = self._eligible_moves
        after = before + len(ranked)
        numerator, denominator = self.fraction.as_integer_ratio()
        quota = numerator * after // denominator
        needed = quota - numerator * before // denominator
        ranked.sort()
        self._immediate_indices = {index for _, index in ranked[:needed]}
        try:
            for row, target, confidence, expected in steps:
                if self._request_move(row, target, confidence, round_index) != expected:
                    raise RuntimeError("H5 review preview diverged")
            self.round_diagnostics.append({
                "t": self.t,
                "day": self._day_label,
                "round": round_index,
                "own_before": before,
                "own_after": after,
                "quota_after": quota,
                "selected_move_indices": sorted(self._immediate_indices),
                "ranked_move_indices": [index for _, index in ranked],
                "ranked_confidences": [-score for score, _ in ranked],
                "native_candidate_steps": len(steps),
                "preview_matched_exactly": True,
            })
        finally:
            self._immediate_indices.clear()
        self._eligible_moves = after

    def quota_summary(self) -> dict:
        episodes = self._eligible_moves
        return {
            **_quota_summary(episodes, int(self.fraction * episodes), self.fraction),
            "selection_scope": "Top confidence within each causal native round; ties by global move_index",
        }
