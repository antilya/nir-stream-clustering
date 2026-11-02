from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import timedelta
from heapq import heappop, heappush


def transfer_category(counts: Mapping[str, int], label: str) -> str:
    largest = max(counts.values(), default=0)
    if counts.get(label, 0) < largest:
        return "error"
    if largest and sum(count == largest for count in counts.values()) == 1:
        return "correct"
    return "ambiguous"


class Evaluator:
    def __init__(self, dataset, virtual_delays=()):
        virtual_delays = tuple(virtual_delays)
        if any(type(m) is not int or m < 1 for m in virtual_delays):
            raise ValueError("virtual delays must be positive integers")
        self.dataset = dataset
        self.virtual_delays = tuple(sorted(set(virtual_delays)))
        self.labels = dataset.labels
        self.total = Counter(self.labels.values())
        self.seen = Counter()
        self.first_t = {}
        self.first_day = {}
        self.detected = {}
        self.delays = {}
        self.cluster_counts = defaultdict(Counter)
        self.days = {}
        self.transfers = []
        self.active = {}
        self.awaiting_discovery = defaultdict(list)
        self.by_row = defaultdict(list)
        self.target_arrivals = Counter()
        self.virtual_pending = defaultdict(list)
        self.review_exits = []
        self.event_index = 0

    def _advance_virtual(self, target, t):
        self.target_arrivals[target] += 1
        pending = self.virtual_pending.get(target)
        while pending and pending[0][0] <= self.target_arrivals[target]:
            _, _, delay, transfer = heappop(pending)
            stop_times = ("cancel_time", "discovery_time", "memory_expiry_time")
            if all(transfer[name] is None for name in stop_times):
                transfer["virtual_delay_times"][str(delay)] = t

    def _advance_day(self, day, t):
        while self.review_exits and self.review_exits[0][0] <= day:
            _, _, transfer = heappop(self.review_exits)
            transfer["review_window_exit_time"] = t
            transfer["review_window_exit_event_index"] = self.event_index

    def _detect(self, engine, cluster_ids):
        for cluster_id in cluster_ids:
            cluster = engine.clusters[cluster_id]
            counts = self.cluster_counts[cluster_id]
            size = len(cluster.members)
            for label, count in counts.items():
                if (
                    label not in self.detected
                    and count >= 3
                    and 2 * count > size
                    and cluster.born_t >= self.first_t[label]
                ):
                    self.detected[label] = engine.t
                    self.delays[label] = self.seen[label]
                    for transfer in self.awaiting_discovery.pop(label, []):
                        transfer["discovery_time"] = engine.t

    def _record_arrival(self, row_id, day, engine):
        label = self.labels[row_id]
        daily = self.days.setdefault(
            day, {"day": day, "articles": 0, "errors": 0, "flagged_errors": 0}
        )
        daily["articles"] += 1
        self.seen[label] += 1
        self.first_t.setdefault(label, engine.t)
        self.first_day.setdefault(label, day)
        target = engine.assignments[row_id]
        self.cluster_counts[target][label] += 1
        if self.virtual_delays:
            self._advance_virtual(target, engine.t)
        self._detect(engine, [target])

    def _record_transfer(self, event, engine):
        row_id = event["row_id"]
        t = event["t"]
        previous = self.active.pop(row_id, None)
        if previous is not None:
            previous["cancel_time"] = t
            previous["cancel_event_index"] = self.event_index

        if not event["existing_target"]:
            return

        label = self.labels[row_id]
        target = event["target"]
        # Compare against the pre-move plurality.
        category = transfer_category(self.cluster_counts.get(target, {}), label)
        correct, error = category == "correct", category == "error"

        original_day = engine.dates[row_id]
        review_exit = (original_day + timedelta(days=engine.config.review_days)).isoformat()
        memory_days = engine.config.memory_days
        transfer = {
            "row_id": row_id,
            "class_id": label,
            "day": event["day"],
            "start": t,
            "cancel_time": None,
            "include_time": None,
            "discovery_time": None,
            "memory_expiry_time": None,
            "review_window_exit_time": None,
            "review_window_exit_event_index": None,
            "cancel_event_index": None,
            "move_index": event.get("move_index"),
            "original_day": original_day.isoformat(),
            "age_days_at_transfer": (engine.day - original_day).days,
            "correct": correct,
            "error": error,
            "eligible": label not in self.detected,
            "flagged_duplicates": row_id in self.dataset.flagged_duplicates,
            "source": event["source"],
            "target": target,
            "ambiguous_target": not (correct or error),
            "virtual_delay_times": {str(delay): None for delay in self.virtual_delays},
            "review_window_exit_day": review_exit,
            "memory_expiry_day": (
                (original_day + timedelta(days=memory_days)).isoformat()
                if memory_days is not None else None
            ),
        }
        self.transfers.append(transfer)
        self.active[row_id] = transfer
        self.by_row[row_id].append(transfer)
        index = len(self.transfers)
        heappush(self.review_exits, (review_exit, index, transfer))

        if not transfer["eligible"]:
            return
        self.awaiting_discovery[label].append(transfer)
        if correct or error:
            for delay in self.virtual_delays:
                due = self.target_arrivals[target] + delay
                heappush(self.virtual_pending[target], (due, index, delay, transfer))
        if error:
            daily = self.days[transfer["day"]]
            daily["errors"] += 1
            daily["flagged_errors"] += int(transfer["flagged_duplicates"])

    def _record_assignment_change(self, event, engine):
        label = self.labels[event["row_id"]]
        source = event["source"]
        target = event["target"]
        source_counts = self.cluster_counts[source]
        source_counts[label] -= 1
        if source_counts[label] == 0:
            del source_counts[label]
        self.cluster_counts[target][label] += 1
        self._detect(engine, [source, target])

    def __call__(self, event, engine) -> None:
        self.event_index += 1
        kind = event["type"]
        t = event["t"]
        if kind == "arrival":
            self._record_arrival(event["row_id"], event["day"], engine)
        elif kind == "day_transition":
            self._advance_day(event["new_day"], t)
        elif kind == "memory_expired":
            for transfer in self.by_row[event["row_id"]]:
                transfer["memory_expiry_time"] = t
        elif kind == "before_move":
            self._record_transfer(event, engine)
        elif kind == "move":
            self._record_assignment_change(event, engine)
        elif kind == "inclusion":
            transfer = self.active.get(event["row_id"])
            if transfer is not None:
                transfer["include_time"] = t

    def result(self, engine) -> dict:
        if len(engine.assignments) != len(self.dataset.articles):
            raise ValueError("evaluation requires the full stream")
        # B-cubed includes articles outside memory.
        article_count = len(engine.assignments)
        precision_sum = recall_sum = 0.0
        for counts in self.cluster_counts.values():
            size = sum(counts.values())
            if size:
                precision_sum += sum(count * count / size for count in counts.values())
                recall_sum += sum(
                    count * count / self.total[label] for label, count in counts.items()
                )
        precision = precision_sum / article_count if article_count else 0.0
        recall = recall_sum / article_count if article_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "days": list(self.days.values()),
            "classes": [
                {
                    "class_id": label,
                    "first_day": self.first_day[label],
                    "total_count": self.total[label],
                    "delay": self.delays.get(label, self.total[label]),
                    "detected": label in self.detected,
                    "discovery_time": self.detected.get(label),
                }
                for label in sorted(self.total)
                if self.total[label] >= 3
            ],
            "transfers": self.transfers,
            "end_time": engine.t,
            "end_day": engine.day.isoformat() if engine.day is not None else None,
            "virtual_delays": list(self.virtual_delays),
            "quality": {
                "bcubed_precision": precision,
                "bcubed_recall": recall,
                "bcubed_f1": f1,
                "articles": article_count,
                "scope": "all current ID assignments",
            },
        }
