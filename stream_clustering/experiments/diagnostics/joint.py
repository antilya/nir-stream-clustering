from collections.abc import Iterable
from copy import deepcopy

from ...core.engine import EngineConfig, StreamEngine
from ...core.evaluation import Evaluator, transfer_category
from ...datasets.data import WCEPDataset, order_rows
from ..delay_model.exposure import exposure_window
from ..experiment import _finish_stream


_BINDINGS = ("B", "order", "config", "data_sha256", "embeddings_sha256")
_CASE_IDENTITY = ("row_id", "source", "target", "day", "start", "class_id")
_SINGLE_FIELDS = (*_CASE_IDENTITY, "move_index", "category", "baseline_window", "changed_class_gains")


class _JointEngine(StreamEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.origins = {}
        self.plan = {}
        self.statuses = {}
        self.joint_delay = 0
        self.active_delay = 0

    def _emit(self, kind: str, **values) -> None:
        if kind in ("arrival", "move") and not values["existing_target"]:
            # Numeric cluster IDs can shift after the first intervention.
            self.origins[values["target"]] = (self.t, values["row_id"], values.get("round", 0))
        super()._emit(kind, **values)

    def _move_delay(self, existing_target: bool) -> int:
        return self.active_delay

    def _request_move(self, row_id: int, target: int | None, confidence: float, round_index: int) -> int | None:
        case = self.plan.get((self._day_label, self.t, round_index, row_id))
        if case is None:
            return super()._request_move(row_id, target, confidence, round_index)

        source = self.assignments[row_id]
        evaluator = self.observer
        source_origin, target_origin = self.origins[source], self.origins.get(target)
        memory_eligible = self._memory_eligible(row_id)
        if source == target:
            status = "no_id_change"
        elif (source_origin, target_origin) != (case["source_origin"], case["target_origin"]):
            status = "different_clusters"
        elif case["class_id"] in evaluator.detected:
            status = "class_already_detected"
        elif transfer_category(evaluator.cluster_counts[target], case["class_id"]) != case["category"]:
            status = "different_category"
        else:
            status = "matched"

        self.active_delay = self.joint_delay if status == "matched" else 0
        try:
            accepted = super()._request_move(row_id, target, confidence, round_index)
        finally:
            self.active_delay = 0
        if status == "matched":
            if accepted is None:
                status = "budget_blocked"
            else:
                status = "applied" if memory_eligible else "outside_memory"
        self.statuses[case["move_index"]] = {
            "status": status,
            "source_origin": source_origin,
            "target_origin": target_origin,
            "accepted_target": accepted if source != target else None,
            "memory_eligible": memory_eligible,
        }
        return accepted


def _clone(engine: _JointEngine) -> _JointEngine:
    observer = engine.observer
    return deepcopy(engine, {
        id(engine.embeddings): engine.embeddings,
        id(engine.request_log): [],
        id(engine.accepted_changes): engine.accepted_changes.copy(),
        id(observer.dataset): observer.dataset,
        id(observer.labels): observer.labels,
        id(observer.total): observer.total,
    })


def _contrasts(baseline: list[dict], delays: dict[str, int], first: dict, second: dict) -> dict:
    first_gains, second_gains = first["changed_class_gains"], second["changed_class_gains"]
    rows = []
    for row in baseline:
        label = row["class_id"]
        gain_a, gain_b = first_gains.get(label, 0), second_gains.get(label, 0)
        joint = row["delay"] - delays.get(label, row["total_count"])
        if gain_a or gain_b or joint:
            rows.append({
                "class_id": label,
                "single_a_gain": gain_a,
                "single_b_gain": gain_b,
                "joint_gain": joint,
                "residual": joint - gain_a - gain_b,
            })

    size = len(baseline)
    additive = sum(row["single_a_gain"] + row["single_b_gain"] for row in rows)
    joint = sum(row["joint_gain"] for row in rows)
    return {
        "classes": size,
        "joint_mean_gain": joint / size,
        "additive_mean_gain": additive / size,
        "mean_residual": (joint - additive) / size,
        "mean_absolute_class_residual": sum(abs(row["residual"]) for row in rows) / size,
        "classes_with_nonzero_residual": sum(row["residual"] != 0 for row in rows),
        "classes_with_joint_only_effect": sum(
            row["joint_gain"] != 0 and row["single_a_gain"] == row["single_b_gain"] == 0 for row in rows
        ),
        "changed_class_gains": rows,
    }


def _summarize_pairs(pairs: list[dict]) -> dict:
    count = len(pairs)
    return {
        "pairs": count,
        "mean_residual": sum(pair["mean_residual"] for pair in pairs) / count if count else None,
        "mean_absolute_residual": sum(abs(pair["mean_residual"]) for pair in pairs) / count if count else None,
        "mean_absolute_class_residual": (
            sum(pair["mean_absolute_class_residual"] for pair in pairs) / count if count else None
        ),
    }


def run_joint_effects(
    dataset: WCEPDataset, *, single_effects: dict, pairs: Iterable[tuple[int, int]], delay: int = 1,
) -> dict:
    """Replay selected pairs of natural transfers and subtract their saved single effects."""
    pairs = tuple(tuple(pair) for pair in pairs)
    if not pairs or any(
        len(pair) != 2 or any(type(index) is not int or index < 0 for index in pair) or pair[0] == pair[1]
        for pair in pairs
    ):
        raise ValueError("provide pairs of two distinct nonnegative move indices")
    pairs = sorted(tuple(sorted(pair)) for pair in pairs)
    if len(pairs) != len(set(pairs)):
        raise ValueError("joint pairs must be unique")
    if type(delay) is not int or delay < 1:
        raise ValueError("m must be positive")
    selected = {index for pair in pairs for index in pair}
    try:
        bindings = {key: single_effects[key] for key in _BINDINGS}
        config = EngineConfig(**bindings["config"])
        name = bindings["order"]
        if name == "original":
            seed = None
        elif isinstance(name, str) and name.startswith("seed") and name[4:].isdigit():
            seed = int(name[4:])
        else:
            raise ValueError("unsupported article order in the paired-effects report")
        singles = {}
        for case in single_effects["cases"]:
            index = case["move_index"]
            if index in selected and case["m"] == delay:
                if index in singles:
                    raise ValueError(f"duplicate paired-effects case {index} at m={delay}")
                singles[index] = {key: case[key] for key in _SINGLE_FIELDS}
                if not isinstance(case["changed_class_gains"], dict):
                    raise ValueError("invalid changed_class_gains in paired-effects report")
    except (KeyError, TypeError) as error:
        raise ValueError("invalid paired-effects report") from error
    if bindings["data_sha256"] != dataset.data_sha256 or bindings["embeddings_sha256"] != dataset.embeddings_sha256:
        raise ValueError("paired-effects report uses different WCEP data or embeddings")
    if missing := selected - singles.keys():
        raise ValueError(f"missing singleton effects at m={delay} for move indices {sorted(missing)}")

    order = order_rows(dataset, seed)
    evaluator = Evaluator(dataset, virtual_delays=(delay,))
    baseline = _JointEngine(dataset.embeddings, config=config, budget=bindings["B"], observer=evaluator)
    prefix = _clone(baseline)
    prefix.observer = Evaluator(dataset)
    classes = _finish_stream(baseline, evaluator, dataset.articles, order)["classes"]
    labels = {row["class_id"] for row in classes}
    planned = {}
    for transfer in evaluator.transfers:
        index = transfer["move_index"]
        if index not in selected:
            continue
        single = singles[index]
        category = "error" if transfer["error"] else "correct" if transfer["correct"] else "ambiguous"
        if (
            not transfer["eligible"] or category == "ambiguous" or category != single["category"]
            or transfer["class_id"] not in labels or not labels.issuperset(single["changed_class_gains"])
            or any(single[key] != transfer[key] for key in _CASE_IDENTITY)
            or exposure_window(transfer, delay=delay, end_time=baseline.t) != single["baseline_window"]
        ):
            raise ValueError(f"paired-effects case {index} does not match the natural baseline")
        planned[index] = {
            **{key: single[key] for key in (*_CASE_IDENTITY, "move_index", "category")},
            "round": baseline.accepted_changes[index]["round"],
            "source_origin": baseline.origins[transfer["source"]],
            "target_origin": baseline.origins[transfer["target"]],
        }
    if not classes or planned.keys() != selected:
        raise ValueError("selected transfers do not match the evaluated baseline")
    del baseline, evaluator

    results = []
    cursor = 0
    for first, second in pairs:
        cases = (planned[first], planned[second])
        start = cases[0]["start"]
        for row_id in order[cursor:start]:
            prefix.arrive(row_id, dataset.articles[row_id].day)
        cursor = start
        branch = _clone(prefix)
        branch.plan = {(case["day"], case["start"], case["round"], case["row_id"]): case for case in cases}
        branch.joint_delay = delay
        for row_id in order[start:]:
            branch.arrive(row_id, dataset.articles[row_id].day)
        branch.finish()
        statuses = [branch.statuses.get(case["move_index"], {"status": "not_requested"}) for case in cases]
        if statuses[0]["status"] not in ("applied", "outside_memory"):
            raise RuntimeError("first joint intervention did not match its baseline transfer")
        results.append({
            "transfers": [{**case, "joint": status} for case, status in zip(cases, statuses, strict=True)],
            "both_applied": all(status["status"] == "applied" for status in statuses),
            **_contrasts(classes, branch.observer.delays, singles[first], singles[second]),
        })
    return {
        **bindings,
        "m": delay,
        "pairs": results,
        "summary": {
            "all_planned_pairs": _summarize_pairs(results),
            "both_applied": _summarize_pairs([pair for pair in results if pair["both_applied"]]),
        },
    }
