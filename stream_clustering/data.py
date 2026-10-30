import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from itertools import groupby
from pathlib import Path

import numpy as np


_WCEP_EMBEDDING_HASHES = {
    "3d1665b8d50585075ab0ed45b0a823b1672f40158eb64bf40d40b5f4d2f0b48e":
        "b55b0e22d7cd97ab8aad3fb835c0bbad071bfcc1ada8281c3140eb37b85ca337",
    "8bf3e7fddf3b3b4117ba97324c2e0bdccc56b95bffe56caa0e83ebd59d4cbfd3":
        "ce1197f54bfc680f4ecdbb638360e4297b5538537afd89dab70c783b9d4e369f",
}


@dataclass(frozen=True, slots=True)
class WCEPArticle:
    row_id: int
    original_id: str
    day: date


@dataclass(frozen=True)
class WCEPDataset:
    articles: list[WCEPArticle]
    labels: dict[int, str]
    flagged_duplicates: frozenset[int]
    order: list[int]
    embeddings: np.ndarray
    data_sha256: str | None = None
    embeddings_sha256: str | None = None


def order_rows(dataset: WCEPDataset, seed: int | None = None) -> list[int]:
    if seed is None:
        return dataset.order

    rng = np.random.default_rng(seed)
    order = []
    for _, group in groupby(dataset.order, key=lambda row_id: dataset.articles[row_id].day):
        rows = list(group)
        rng.shuffle(rows)
        order.extend(rows)
    return order


def _day(value: int | float | str) -> date:
    if type(value) in (int, float):
        return datetime.fromtimestamp(value / 1000, timezone.utc).date()
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date()
    raise ValueError("invalid date")


def _read_articles(raw: dict) -> tuple[list[WCEPArticle], dict[int, str], frozenset[int]]:
    columns = {"id", "date", "title", "text", "story"}
    if (
        not isinstance(raw, dict)
        or raw.keys() != columns
        or any(not isinstance(column, dict) for column in raw.values())
    ):
        raise ValueError("invalid WCEP columns")
    keys = [str(row) for row in range(len(raw["id"]))]
    key_set = set(keys)
    if not keys or any(column.keys() != key_set for column in raw.values()):
        raise ValueError("invalid WCEP row indices")

    articles, labels = [], {}
    text_rows = defaultdict(list)
    for row, key in enumerate(keys):
        original_id, label = raw["id"][key], raw["story"][key]
        title, text = raw["title"][key], raw["text"][key]
        if type(original_id) not in (int, str) or type(label) not in (int, str):
            raise ValueError(f"invalid ID or label at row {row}")
        if not all(isinstance(value, str) and value.strip() for value in (title, text)):
            raise ValueError(f"empty title or text at row {row}")
        try:
            day = _day(raw["date"][key])
        except (OSError, OverflowError, ValueError) as error:
            raise ValueError(f"invalid date at row {row}") from error
        articles.append(WCEPArticle(row, str(original_id), day))
        labels[row] = str(label)
        text_rows[text].append(row)

    if len({article.original_id for article in articles}) != len(articles):
        raise ValueError("duplicate article IDs")
    flagged = frozenset(
        row
        for rows in text_rows.values()
        if len(rows) > 1 and len({labels[row] for row in rows}) > 1
        for row in rows
    )
    return articles, labels, flagged


def _check_embedding_pair(
    data_hash: str, embeddings_path: Path, metadata_path: Path | None,
) -> str:
    pinned_hash = _WCEP_EMBEDDING_HASHES.get(data_hash)
    if metadata_path is None:
        sidecar = embeddings_path.with_suffix(".json")
        if sidecar.is_file():
            metadata_path = sidecar

    if metadata_path is None:
        if pinned_hash is None:
            raise ValueError("embedding metadata is required")
        expected = pinned_hash
    else:
        metadata = json.loads(metadata_path.read_bytes())
        if not isinstance(metadata, dict) or metadata.get("data_sha256") != data_hash:
            raise ValueError("data checksum mismatch")
        expected = metadata.get("sha256")

    digest = hashlib.sha256()
    with embeddings_path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if expected != actual:
        raise ValueError("embedding checksum mismatch")
    return actual


def load_wcep(
    data_path: str | Path, embeddings_path: str | Path, *, metadata_path: str | Path | None = None,
) -> WCEPDataset:
    data = Path(data_path).read_bytes()
    embeddings_path = Path(embeddings_path)
    data_hash = hashlib.sha256(data).hexdigest()
    embeddings_hash = _check_embedding_pair(
        data_hash, embeddings_path, Path(metadata_path) if metadata_path is not None else None,
    )
    articles, labels, flagged = _read_articles(json.loads(data))
    del data
    embeddings = np.lib.format.open_memmap(embeddings_path, mode="r")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(articles) or embeddings.shape[1] == 0:
        raise ValueError("invalid embedding shape")
    if embeddings.dtype.kind != "f":
        raise ValueError("embeddings must have a float dtype")
    if _WCEP_EMBEDDING_HASHES.get(data_hash) != embeddings_hash and (
        not np.isfinite(embeddings).all() or not embeddings.any(axis=1).all()
    ):
        raise ValueError("embeddings must be finite and nonzero")
    order = [article.row_id for article in sorted(articles, key=lambda article: article.day)]
    return WCEPDataset(articles, labels, flagged, order, embeddings, data_hash, embeddings_hash)
