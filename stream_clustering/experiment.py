from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from itertools import chain

from numpy.typing import ArrayLike

from .analysis import compare_h2_order, summarize_h1, summarize_h2
from .data import WCEPDataset, order_rows
from .engine import EngineConfig, StreamEngine
from .evaluation import Evaluator


WCEP_CONFIG = EngineConfig(assignment_threshold=0.65, memory_days=7)
H2_REPEATS = 29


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
) -> tuple[StreamEngine, dict]:
    evaluator = Evaluator(dataset, virtual_delays=virtual_delays)
    engine = StreamEngine(
        embeddings, config=config, budget=budget, delay=delay, observer=evaluator,
    )
    for row_id in order:
        engine.arrive(row_id, dataset.articles[row_id].day)
    engine.finish()
    return engine, evaluator.result(engine)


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
) -> dict:
    engine, result = _execute(
        dataset, dataset.embeddings, order,
        config=config, budget=budget, delay=delay,
        virtual_delays=(1, 3, 10) if delay == 0 else (),
    )
    requests, accepted = engine.request_log, engine.accepted_changes
    blocked = len(requests) - len(accepted)
    return {
        "order": "original" if seed is None else f"seed{seed}",
        "B": budget,
        "m": delay,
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


def run_wcep(
    dataset: WCEPDataset,
    *,
    budget: int | None,
    delay: int,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    return _run_wcep(dataset, dataset.order, budget=budget, delay=delay, config=config, seed=None)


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
    h1 = summarize_h1(dataset.labels, order, m0["result"]["transfers"], class_gains)
    return {"m0": m0, "m1": m1, "class_gains": class_gains, "h1": h1}


def run_h2(
    dataset: WCEPDataset,
    *,
    repeats: int = H2_REPEATS,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    if type(repeats) is not int or repeats < 0:
        raise ValueError("repeats must be a nonnegative integer")

    low_budget = 11
    orders = []
    for seed in chain((None,), range(repeats)):
        low = run_wcep_pair(dataset, budget=low_budget, config=config, seed=seed)["h1"]
        high = run_wcep_pair(dataset, budget=None, config=config, seed=seed)["h1"]
        orders.append(compare_h2_order(low, high, seed=seed))
    return {
        "budgets": {"low": low_budget, "high": None},
        "delays": [0, 1],
        "config": asdict(config),
        "data_sha256": dataset.data_sha256,
        "embeddings_sha256": dataset.embeddings_sha256,
        "orders": orders,
        "summary": summarize_h2(orders),
    }
