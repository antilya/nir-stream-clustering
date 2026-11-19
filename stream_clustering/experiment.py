from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from fractions import Fraction
from itertools import chain

from numpy.typing import ArrayLike

from .analysis import (
    compare_h2_order,
    summarize_h1,
    summarize_h2,
    summarize_h3,
    summarize_transfer_precision,
)
from .data import WCEPArticle, WCEPDataset, order_rows
from .engine import EngineConfig, StreamEngine
from .evaluation import Evaluator
from .precision import PrecisionEngine


WCEP_CONFIG = EngineConfig(assignment_threshold=0.65, memory_days=7)
H2_REPEATS = 29
H2_LOW_BUDGET = 11
PRECISION_POINTS = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1))


@dataclass(frozen=True)
class Article:
    day: date | str
    embedding: tuple[float, ...]
    label: str


@dataclass(frozen=True)
class _EvaluationDataset:
    articles: Sequence[Article]
    labels: dict[int, str]
    flagged_duplicates: frozenset[int] = frozenset()


def _execute(
    dataset: _EvaluationDataset | WCEPDataset,
    embeddings: ArrayLike,
    order: Iterable[int],
    *,
    budget: int | None,
    delay: int,
    config: EngineConfig | None,
    virtual_delays: tuple[int, ...] = (),
    precision: Fraction | None = None,
    phase: int = 0,
) -> tuple[StreamEngine, dict]:
    evaluator = Evaluator(dataset, virtual_delays=virtual_delays)
    if precision is None:
        engine = StreamEngine(
            embeddings, config=config, budget=budget, delay=delay, observer=evaluator,
        )
    else:
        engine = PrecisionEngine(
            embeddings, config=config, budget=budget, delay=delay,
            evaluator=evaluator, precision=precision, phase=phase,
        )
    return engine, _finish_stream(engine, evaluator, dataset.articles, order)


def _finish_stream(
    engine: StreamEngine, evaluator: Evaluator, articles: Sequence[Article | WCEPArticle],
    order: Iterable[int],
) -> dict:
    for row_id in order:
        engine.arrive(row_id, articles[row_id].day)
    engine.finish()
    return evaluator.result(engine)


def run_stream(
    articles: Sequence[Article],
    *,
    budget: int | None,
    delay: int,
    config: EngineConfig | None = None,
) -> dict:
    if not articles:
        raise ValueError("stream is empty")

    embeddings = [article.embedding for article in articles]
    labels = {row_id: article.label for row_id, article in enumerate(articles)}
    _, result = _execute(
        _EvaluationDataset(articles, labels), embeddings, range(len(articles)),
        config=config, budget=budget, delay=delay,
    )
    return result


def _run_wcep(
    dataset: WCEPDataset,
    order: list[int],
    *,
    budget: int | None,
    delay: int,
    config: EngineConfig,
    seed: int | None,
    precision: Fraction | None = None,
    phase: int = 0,
) -> dict:
    engine, result = _execute(
        dataset, dataset.embeddings, order,
        config=config, budget=budget, delay=delay,
        virtual_delays=(1, 3, 10) if precision is None and delay == 0 else (),
        precision=precision, phase=phase,
    )
    return _wcep_report(dataset, engine, result, seed=seed)


def _wcep_report(
    dataset: WCEPDataset, engine: StreamEngine, result: dict, *, seed: int | None = None,
) -> dict:
    requests, accepted = engine.request_log, engine.accepted_changes
    blocked = len(requests) - len(accepted)
    report = {
        "order": "original" if seed is None else f"seed{seed}",
        "B": engine.budget,
        "m": engine.delay,
        "config": asdict(engine.config),
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "result": result,
        "budget_use": {
            "requests": len(requests),
            "accepted": len(accepted),
            "blocked": blocked,
            "binding": blocked > 0,
        },
        "requests": requests,
        "accepted_changes": accepted,
    }
    if isinstance(engine, PrecisionEngine):
        report.update(admissions=engine.admissions, rejections=engine.rejections)
    return report


def run_wcep(
    dataset: WCEPDataset,
    *,
    budget: int | None,
    delay: int,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    return _run_wcep(dataset, dataset.order, budget=budget, delay=delay, config=config, seed=None)


def _class_gains(m0: dict, m1: dict) -> list[dict]:
    delays_m1 = {row["class_id"]: row["delay"] for row in m1["result"]["classes"]}
    class_gains = []
    for row in m0["result"]["classes"]:
        class_id = row["class_id"]
        delay_m0, delay_m1 = row["delay"], delays_m1[class_id]
        class_gains.append({
            "class_id": class_id,
            "delay_m0": delay_m0,
            "delay_m1": delay_m1,
            "gain": delay_m0 - delay_m1,
        })
    return class_gains


def run_wcep_pair(
    dataset: WCEPDataset,
    *,
    budget: int | None,
    config: EngineConfig = WCEP_CONFIG,
    seed: int | None = None,
) -> dict:
    order = order_rows(dataset, seed)
    m0 = _run_wcep(dataset, order, budget=budget, delay=0, config=config, seed=seed)
    m1 = _run_wcep(dataset, order, budget=budget, delay=1, config=config, seed=seed)
    class_gains = _class_gains(m0, m1)
    h1 = summarize_h1(dataset.labels, order, m0["result"]["transfers"], class_gains)
    return {"m0": m0, "m1": m1, "class_gains": class_gains, "h1": h1}


def run_h2(
    dataset: WCEPDataset,
    *,
    repeats: int = H2_REPEATS,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    orders, precision_orders = [], []
    for comparison, precision in _natural_orders(dataset, repeats=repeats, config=config):
        low, high = precision["low"], precision["high"]
        gain_low, gain_high = low["mean_gain"], high["mean_gain"]
        comparison["all_classes"] = {
            "classes": low["classes"],
            "mean_gain_low": gain_low,
            "mean_gain_high": gain_high,
            "difference_low_minus_high": (
                gain_low - gain_high if gain_low is not None and gain_high is not None else None
            ),
        }
        orders.append(comparison)
        precision_orders.append(precision)

    all_classes = {}
    for metric in ("mean_gain_low", "mean_gain_high", "difference_low_minus_high"):
        values = [order["all_classes"][metric] for order in orders]
        defined = [value for value in values if value is not None]
        all_classes[metric] = sum(defined) / len(defined) if defined and len(defined) == len(values) else None

    return {
        "budgets": {"low": H2_LOW_BUDGET, "high": None},
        "delays": [0, 1],
        "config": asdict(config),
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "orders": orders,
        "summary": {**summarize_h2(orders), "all_classes": all_classes},
        "h3": {"orders": precision_orders, "summary": summarize_h3(precision_orders)},
    }


def _transfer_precision(pair: dict, classes: set[str] | None = None) -> dict:
    gains = [row["gain"] for row in pair["class_gains"] if classes is None or row["class_id"] in classes]
    return {
        "classes": len(gains),
        "mean_gain": sum(gains) / len(gains) if gains else None,
        "m0": summarize_transfer_precision(pair["m0"]["result"]["transfers"], classes=classes),
        "m1": summarize_transfer_precision(pair["m1"]["result"]["transfers"], classes=classes),
    }


def _natural_orders(
    dataset: WCEPDataset,
    *,
    repeats: int,
    config: EngineConfig,
) -> Iterator[tuple[dict, dict]]:
    if type(repeats) is not int or repeats < 0:
        raise ValueError("repeats must be a nonnegative integer")

    for seed in chain((None,), range(repeats)):
        low = run_wcep_pair(dataset, budget=H2_LOW_BUDGET, config=config, seed=seed)
        high = run_wcep_pair(dataset, budget=None, config=config, seed=seed)
        comparison = compare_h2_order(low["h1"], high["h1"], seed=seed)
        common = comparison["common"]
        common_classes = {row["class_id"] for row in common["class_gains"]}
        precision = {
            "order": comparison["order"],
            "seed": seed,
            "low": _transfer_precision(low),
            "high": _transfer_precision(high),
            "common": {
                "class_ids": sorted(common_classes),
                "difference_low_minus_high": common["difference_low_minus_high"],
                "low": _transfer_precision(low, common_classes),
                "high": _transfer_precision(high, common_classes),
            },
        }
        del low, high  # Release full run logs before starting the next order.
        yield comparison, precision


def run_natural_precision(
    dataset: WCEPDataset,
    *,
    repeats: int = 0,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    orders = [precision for _, precision in _natural_orders(dataset, repeats=repeats, config=config)]
    return {
        "budgets": {"low": H2_LOW_BUDGET, "high": None},
        "delays": [0, 1],
        "config": asdict(config),
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "orders": orders,
    }


def _controlled_summary(run: dict) -> dict:
    result = run["result"]
    return {
        "precision": summarize_transfer_precision(result["transfers"]),
        "budget_use": run["budget_use"],
        "detected": sum(row["detected"] for row in result["classes"]),
        "quality": result["quality"],
        "admissions": run["admissions"],
        "rejections": run["rejections"],
    }


CONTROLLED_DAILY_FIELDS = ("classes", "gain_sum", "m0_correct", "m0_error", "m1_correct", "m1_error")


def _add_controlled_days(daily: dict, m0: dict, m1: dict, gains: list[dict]) -> None:
    first_days = {row["class_id"]: row["first_day"] for row in m0["result"]["classes"]}
    for gain in gains:
        day = daily.setdefault(first_days[gain["class_id"]], dict.fromkeys(CONTROLLED_DAILY_FIELDS, 0))
        day["classes"] += 1
        day["gain_sum"] += gain["gain"]

    for arm, run in (("m0", m0), ("m1", m1)):
        for row in run["result"]["transfers"]:
            if row["eligible"] and row["class_id"] in first_days and (row["correct"] or row["error"]):
                category = "correct" if row["correct"] else "error"
                day = daily.setdefault(row["day"], dict.fromkeys(CONTROLLED_DAILY_FIELDS, 0))
                day[f"{arm}_{category}"] += 1


def run_controlled_precision(
    dataset: WCEPDataset,
    *,
    budget: int | None,
    config: EngineConfig = WCEP_CONFIG,
    precisions: Iterable[Fraction] = PRECISION_POINTS[::2],
) -> dict:
    precisions = tuple(precisions)
    if not precisions or any(not isinstance(p, Fraction) or p not in PRECISION_POINTS for p in precisions):
        raise ValueError("precision points must be 0, 1/4, 1/2, 3/4, or 1")

    points = []
    for precision in sorted(set(precisions)):
        phases, daily = [], {}
        total_gain = 0
        for phase in range(precision.denominator):
            m0, m1 = (
                _run_wcep(dataset, dataset.order, budget=budget, delay=delay,
                          config=config, seed=None, precision=precision, phase=phase)
                for delay in (0, 1)
            )
            gains = _class_gains(m0, m1)
            _add_controlled_days(daily, m0, m1, gains)
            phase_gain = sum(row["gain"] for row in gains)
            total_gain += phase_gain
            phases.append({
                "phase": phase,
                "m0": _controlled_summary(m0),
                "m1": _controlled_summary(m1),
                "class_gains": gains,
                "mean_gain": phase_gain / len(gains) if gains else None,
            })
        class_count = len(phases[0]["class_gains"])
        points.append({
            "nominal_precision": list(precision.as_integer_ratio()),
            "mean_gain": total_gain / (len(phases) * class_count) if class_count else None,
            "phases": phases,
            "temporal": daily,
        })
    return {
        "B": budget,
        "delays": [0, 1],
        "order": "original",
        "config": asdict(config),
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "start_day": dataset.articles[dataset.order[0]].day.isoformat() if dataset.order else None,
        "end_day": dataset.articles[dataset.order[-1]].day.isoformat() if dataset.order else None,
        "points": points,
    }
