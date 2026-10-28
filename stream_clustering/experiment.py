from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import date

from numpy.typing import ArrayLike

from .analysis import summarize_h1
from .data import WCEPDataset
from .engine import EngineConfig, StreamEngine
from .evaluation import Evaluator


WCEP_CONFIG = EngineConfig(assignment_threshold=0.65, memory_days=7)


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


def run_wcep(
    dataset: WCEPDataset,
    *,
    budget: int | None,
    delay: int,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    engine, result = _execute(
        dataset, dataset.embeddings, dataset.order,
        config=config, budget=budget, delay=delay,
        virtual_delays=(1, 3, 10) if delay == 0 else (),
    )
    requests, accepted = engine.request_log, engine.accepted_changes
    blocked = len(requests) - len(accepted)
    return {
        "order": "original",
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


def run_wcep_pair(
    dataset: WCEPDataset,
    *,
    budget: int | None,
    config: EngineConfig = WCEP_CONFIG,
) -> dict:
    m0 = run_wcep(dataset, budget=budget, delay=0, config=config)
    m1 = run_wcep(dataset, budget=budget, delay=1, config=config)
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
    h1 = summarize_h1(dataset.labels, dataset.order, m0["result"]["transfers"], class_gains)
    return {"m0": m0, "m1": m1, "class_gains": class_gains, "h1": h1}
