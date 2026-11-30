import hashlib
import json
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from itertools import groupby
from pathlib import Path

import numpy as np


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
WCEP_DATA_DIR = _PROJECT_ROOT / "data"


@dataclass(frozen=True)
class _DatasetFiles:
    data_file: str
    data_sha256: str
    embeddings: str
    embeddings_sha256: str


with (_PROJECT_ROOT / "datasets.toml").open("rb") as source:
    _manifest = tomllib.load(source)

WCEP_PRIMARY_ENCODER = _manifest["primary_encoder"]
_WCEP_RELEASE = _manifest["release"]
_WCEP_DATASET_FILES = {name: _DatasetFiles(**entry) for name, entry in _manifest["datasets"].items()}
WCEP_DATASETS = tuple(_WCEP_DATASET_FILES)
_WCEP_EMBEDDING_HASHES = {
    files.data_sha256: files.embeddings_sha256 for files in _WCEP_DATASET_FILES.values()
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
    encoder: str | None = None


def order_rows(
    dataset: WCEPDataset, seed: int | None = None, *, fixed_rows: frozenset[int] = frozenset(),
) -> list[int]:
    if seed is None:
        return dataset.order

    rng = np.random.default_rng(seed)
    order = []
    for _, group in groupby(dataset.order, key=lambda row_id: dataset.articles[row_id].day):
        rows = list(group)
        if fixed_rows:
            movable = [row for row in rows if row not in fixed_rows]
            if movable:
                rng.shuffle(movable)
            shuffled = iter(movable)
            order.extend(row if row in fixed_rows else next(shuffled) for row in rows)
        else:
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


def _embedding_metadata(
    data_hash: str, embeddings_path: Path, metadata_path: Path | None,
) -> tuple[str, str | dict | None]:
    if metadata_path is None:
        sidecar = embeddings_path.with_suffix(".json")
        if sidecar.is_file():
            metadata_path = sidecar

    if metadata_path is None:
        pinned_hash = _WCEP_EMBEDDING_HASHES.get(data_hash)
        if pinned_hash is None:
            raise ValueError("embedding metadata is required")
        return pinned_hash, WCEP_PRIMARY_ENCODER

    metadata = json.loads(metadata_path.read_bytes())
    if not isinstance(metadata, dict) or metadata.get("data_sha256") != data_hash:
        raise ValueError("data checksum mismatch")
    expected = metadata.get("sha256")
    if not isinstance(expected, str):
        raise ValueError("embedding checksum mismatch")
    encoder = metadata.get("encoder")
    return expected, encoder if isinstance(encoder, (str, dict)) else None


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_embeddings(
    embeddings_path: Path,
    data_hash: str,
    row_count: int,
    *,
    metadata_path: Path | None = None,
    pinned_embeddings_hash: str | None = None,
    encoder: str | None = None,
) -> tuple[np.ndarray, str, str | None, dict | None]:
    if pinned_embeddings_hash is None:
        expected_embeddings_hash, encoder_metadata = _embedding_metadata(data_hash, embeddings_path, metadata_path)
    else:
        expected_embeddings_hash, encoder_metadata = pinned_embeddings_hash, WCEP_PRIMARY_ENCODER
    embeddings_hash = _file_sha256(embeddings_path)
    if embeddings_hash != expected_embeddings_hash:
        raise ValueError(f"embedding checksum mismatch: {embeddings_path}")

    provenance = encoder_metadata if isinstance(encoder_metadata, dict) else None
    name = encoder_metadata if provenance is None else provenance.get("key") or provenance.get("name")
    loaded_encoder = name.rsplit("/", 1)[-1] if isinstance(name, str) and name else None
    pinned = pinned_embeddings_hash is not None or _WCEP_EMBEDDING_HASHES.get(data_hash) == embeddings_hash
    if pinned:
        loaded_encoder = WCEP_PRIMARY_ENCODER
    if encoder is not None and encoder != loaded_encoder:
        raise ValueError(f"embeddings do not match encoder {encoder}: {embeddings_path}")

    embeddings = np.lib.format.open_memmap(embeddings_path, mode="r")
    if embeddings.ndim != 2 or embeddings.shape[0] != row_count or embeddings.shape[1] == 0:
        raise ValueError("invalid embedding shape")
    if embeddings.dtype.kind != "f":
        raise ValueError("embeddings must have a float dtype")
    if not pinned and (
        not np.isfinite(embeddings).all() or not embeddings.any(axis=1).all()
    ):
        raise ValueError("embeddings must be finite and nonzero")
    return embeddings, embeddings_hash, loaded_encoder, provenance


def _read_wcep_source(data_path: Path, expected_data_hash: str | None = None) -> tuple[dict, str]:
    data = data_path.read_bytes()
    data_hash = hashlib.sha256(data).hexdigest()
    if expected_data_hash is not None and data_hash != expected_data_hash:
        raise ValueError(f"data checksum mismatch: {data_path}")
    return json.loads(data), data_hash


def _load_wcep(
    data_path: Path,
    embeddings_path: Path,
    *,
    metadata_path: Path | None = None,
    expected_data_hash: str | None = None,
    pinned_embeddings_hash: str | None = None,
    encoder: str | None = None,
) -> WCEPDataset:
    raw, data_hash = _read_wcep_source(data_path, expected_data_hash)
    articles, labels, flagged = _read_articles(raw)
    del raw
    embeddings, embeddings_hash, loaded_encoder, _ = _load_embeddings(
        embeddings_path, data_hash, len(articles), metadata_path=metadata_path,
        pinned_embeddings_hash=pinned_embeddings_hash, encoder=encoder,
    )
    order = [article.row_id for article in sorted(articles, key=lambda article: article.day)]
    return WCEPDataset(articles, labels, flagged, order, embeddings, data_hash, embeddings_hash, loaded_encoder)


def load_wcep(
    data_path: str | Path, embeddings_path: str | Path, *, metadata_path: str | Path | None = None,
    encoder: str | None = None,
) -> WCEPDataset:
    return _load_wcep(
        Path(data_path), Path(embeddings_path),
        metadata_path=Path(metadata_path) if metadata_path is not None else None,
        encoder=encoder,
    )


def local_wcep_paths(name: str, *, encoder: str | None = None) -> tuple[Path, Path]:
    name = name.upper()
    try:
        files = _WCEP_DATASET_FILES[name]
    except KeyError as error:
        raise ValueError(f"unknown dataset: {name}") from error
    if encoder is None or encoder == WCEP_PRIMARY_ENCODER:
        embeddings_file = files.embeddings
    else:
        if not all(part.isalnum() for part in encoder.split("-")):
            raise ValueError(f"invalid encoder name: {encoder}")
        embeddings_file = f"{name}_{encoder}_embeddings.npy"
    return WCEP_DATA_DIR / files.data_file, WCEP_DATA_DIR / embeddings_file


def load_local_wcep(name: str, *, encoder: str | None = None) -> WCEPDataset:
    data_path, embeddings_path = local_wcep_paths(name, encoder=encoder)
    files = _WCEP_DATASET_FILES[name.upper()]
    return _load_wcep(
        data_path, embeddings_path,
        expected_data_hash=files.data_sha256,
        pinned_embeddings_hash=files.embeddings_sha256 if encoder in (None, WCEP_PRIMARY_ENCODER) else None,
        encoder=encoder,
    )
