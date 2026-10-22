from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from .engine import EngineConfig, StreamEngine
from .evaluation import Evaluator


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
    evaluator = Evaluator(_EvaluationDataset(articles, labels))
    engine = StreamEngine(
        embeddings, config=config, budget=budget, delay=delay, observer=evaluator,
    )

    for row_id, article in enumerate(articles):
        engine.arrive(row_id, article.day)
    engine.finish()
    return evaluator.result(engine)
