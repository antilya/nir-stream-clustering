from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import asdict
from datetime import date
from hashlib import blake2b
from itertools import groupby
from pickle import dumps

from ...core.engine import EngineConfig, StreamEngine
from ...core.evaluation import Evaluator
from ...datasets.data import WCEPDataset, order_rows
from .exposure import exposure_window


PAIRED_DELAYS = (1, 3, 10)
_IDENTITY = ("move_index", "row_id", "source", "target", "day")
_ENDPOINTS = ("cancel_time", "discovery_time", "include_time", "memory_expiry_time")


class _ReplayEngine(StreamEngine):
    intervention: dict | None = None
    intervention_delay: int = 0

    def _move_delay(self, existing_target: bool) -> int:
        if (
            self.intervention is not None
            and len(self.accepted_changes) == self.intervention["move_index"]
        ):
            return self.intervention_delay
        return 0


class _ReplayEvaluator(Evaluator):
    intervention: dict | None = None
    transfer: dict | None = None

    def _record_transfer(self, event, engine) -> None:
        if self.intervention is None:
            return
        if event["move_index"] == self.intervention["move_index"]:
            if (
                not event["existing_target"]
                or event["t"] != self.intervention["start"]
                or any(event[name] != self.intervention[name] for name in _IDENTITY)
            ):
                raise RuntimeError("paired replay reached a different transfer")
            super()._record_transfer(event, engine)
            self.transfer = self.transfers[-1]
            category = "error" if self.intervention["error"] else "correct"
            if not self.transfer["eligible"] or not self.transfer[category]:
                raise RuntimeError("paired replay changed eligibility or category before intervention")
        elif event["row_id"] in self.active:
            previous = self.active.pop(event["row_id"])
            previous["cancel_time"] = event["t"]
            previous["cancel_event_index"] = self.event_index


def _future_digest(engine: StreamEngine, evaluator: Evaluator) -> bytes:
    # This is used at a common day end before review refreshes confidence.
    # Given identical assignments, the common input prefix determines class
    # counts, arrival times and the review and expiry queues.
    centers = engine._center_table.view()[1]
    digest = blake2b(centers)
    clusters = (
        (cluster.born_t, tuple(sorted(cluster.memory)))
        for cluster in engine.clusters.values()
    )
    digest.update(dumps((
        tuple(engine.assignments.values()),
        tuple(clusters),
        tuple(engine._budget_times) if engine.budget is not None else (),
        sorted(evaluator.detected.items()),
        sorted(evaluator.delays.items()),
    ), protocol=5))
    for cluster in engine.clusters.values():
        if cluster.memory:
            digest.update(cluster.vector_sum)
    return digest.digest()


def _gate(engine: StreamEngine, evaluator: Evaluator) -> tuple[int, int, int]:
    return len(engine.clusters), len(evaluator.detected), len(engine._center_table.view()[0])


def _outcome(
    case: dict, delay: int, transfer: dict, baseline_classes: dict, evaluator: Evaluator,
    end_time: int, replayed: int, coalesced: bool,
) -> dict:
    gains = {}
    detection_changed = []
    if not coalesced:
        for label, row in baseline_classes.items():
            gain = row["delay"] - evaluator.delays.get(label, row["total_count"])
            if gain:
                gains[label] = gain
            if row["discovery_time"] != evaluator.detected.get(label):
                detection_changed.append(label)
    own, total = gains.get(case["class_id"], 0), sum(gains.values())
    points = {key: transfer[key] for key in _ENDPOINTS if transfer[key] is not None}
    stop = min(points.values(), default=end_time)
    return {
        **{key: case[key] for key in (*_IDENTITY, "start", "class_id")},
        "category": "error" if case["error"] else "correct",
        "m": delay,
        "baseline_window": exposure_window(case, delay=delay, end_time=end_time),
        "actual_window": stop - case["start"],
        "actual_window_censored": not points,
        "actual_window_stop": stop,
        "actual_window_reasons": [key for key, value in points.items() if value == stop],
        "own_gain": own,
        "other_gain": total - own,
        "total_gain": total,
        "changed_class_gains": gains,
        "detection_changed_class_ids": detection_changed,
        "coalesced": coalesced,
        "replayed_articles": replayed,
    }


def _run_branch(
    prefix: _ReplayEngine, case: dict, delay: int,
    days: list[tuple[date, tuple[int, ...]]], index: int,
    checkpoints: list[tuple[tuple[int, int, int], bytes]], baseline_classes: dict,
    end_time: int,
) -> dict:
    observer = prefix.observer
    day = prefix.day.isoformat()
    engine = deepcopy(prefix, {
        id(prefix.embeddings): prefix.embeddings,
        id(prefix.request_log): [],
        id(prefix.accepted_changes): prefix.accepted_changes.copy(),
        id(observer.dataset): observer.dataset,
        id(observer.labels): observer.labels,
        id(observer.total): observer.total,
        id(observer.days): {day: observer.days[day].copy()},
    })
    evaluator = engine.observer
    evaluator.intervention = case
    engine.intervention = case
    engine.intervention_delay = delay
    coalesced = False
    for position in range(index + 1, len(days)):
        day, rows = days[position]
        for row in rows:
            engine.arrive(row, day)
        transfer = evaluator.transfer
        if transfer is None:
            raise RuntimeError("paired replay missed the transfer")
        # A later event at the same arrival time can add a tied stop reason.
        gate, digest = checkpoints[position]
        if (
            not engine.pending
            and any(transfer[key] is not None and transfer[key] < engine.t for key in _ENDPOINTS)
            and _gate(engine, evaluator) == gate
            and _future_digest(engine, evaluator) == digest
        ):
            coalesced = True
            break
    if not coalesced:
        engine.finish()
    if evaluator.transfer is None:
        raise RuntimeError("paired replay missed the transfer")
    return _outcome(case, delay, evaluator.transfer, baseline_classes, evaluator, end_time,
                    engine.t - prefix.t, coalesced)


def _coefficients(rows: list[dict]) -> dict:
    result = {}
    for category, coefficient, duration, sign in (
        ("error", "c", "S", 1),
        ("correct", "b", "W", -1),
    ):
        selected = [row for row in rows if row["category"] == category]
        window_sum = sum(row["baseline_window"] for row in selected)
        own = sum(row["own_gain"] for row in selected)
        other = sum(row["other_gain"] for row in selected)
        result[coefficient] = sign * own / window_sum if window_sum else None
        result[duration] = window_sum / len(selected) if selected else None
        result[category] = {
            "episodes": len(selected),
            "window_sum": window_sum,
            "own_gain_sum": own,
            "other_gain_sum": other,
            "total_gain_sum": own + other,
            "total_coefficient": sign * (own + other) / window_sum if window_sum else None,
            "zero_windows": sum(row["baseline_window"] == 0 for row in selected),
            "zero_window_own_effects": sum(
                row["baseline_window"] == 0 and row["own_gain"] != 0 for row in selected
            ),
        }
    return result


def run_paired_effects(
    dataset: WCEPDataset, *, budget: int | None, config: EngineConfig,
    delays: Iterable[int] = PAIRED_DELAYS, seed: int | None = None,
    move_indices: Iterable[int] | None = None,
) -> dict:
    delays = tuple(delays)
    if not delays or any(type(delay) is not int or delay < 1 for delay in delays):
        raise ValueError("delays must be positive integers")
    delays = tuple(sorted(set(delays)))
    selected = None
    if move_indices is not None:
        indices = tuple(move_indices)
        if any(type(index) is not int or index < 0 for index in indices):
            raise ValueError("move indices must be nonnegative integers")
        selected = set(indices)

    order = order_rows(dataset, seed)
    days = [
        (day, tuple(rows))
        for day, rows in groupby(order, key=lambda row: dataset.articles[row].day)
    ]
    evaluator = Evaluator(dataset, virtual_delays=delays)
    baseline = _ReplayEngine(dataset.embeddings, config=config, budget=budget, observer=evaluator)
    prefix = deepcopy(baseline, {
        id(baseline.embeddings): baseline.embeddings,
        id(evaluator): _ReplayEvaluator(dataset),
    })

    checkpoints = []
    for day, rows in days:
        for row in rows:
            baseline.arrive(row, day)
        checkpoints.append((_gate(baseline, evaluator), _future_digest(baseline, evaluator)))
    baseline.finish()
    baseline_classes = {row["class_id"]: row for row in evaluator.result(baseline)["classes"]}
    census = {
        case["move_index"]: case for case in evaluator.transfers
        if case["eligible"] and (case["error"] or case["correct"])
        and case["class_id"] in baseline_classes
    }
    if selected is not None and (missing := selected - census.keys()):
        raise ValueError(f"move indices outside the eligible transfer census: {sorted(missing)}")

    by_day = defaultdict(list)
    for index, case in census.items():
        if selected is None or index in selected:
            by_day[case["day"]].append(case)
    outcomes = {delay: [] for delay in delays}
    if by_day:
        for position, (day, rows) in enumerate(days):
            for row in rows:
                prefix.arrive(row, day)
            for case in by_day.pop(day.isoformat(), ()):
                for delay in delays:
                    outcomes[delay].append(_run_branch(
                        prefix, case, delay, days, position, checkpoints, baseline_classes, baseline.t,
                    ))
            if not by_day:
                break

    branches = sorted(
        (row for rows in outcomes.values() for row in rows),
        key=lambda row: (row["move_index"], row["m"]),
    )
    return {
        "B": budget,
        "order": "original" if seed is None else f"seed{seed}",
        "config": asdict(baseline.config),
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "start_day": days[0][0].isoformat() if days else None,
        "end_day": days[-1][0].isoformat() if days else None,
        "delays": list(delays),
        "case_count": len(branches) // len(delays),
        "branch_count": len(branches),
        "complete": len(branches) == len(census) * len(delays),
        "cases": branches,
        "coefficients": {str(delay): _coefficients(rows) for delay, rows in outcomes.items()},
    }
