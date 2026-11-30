"""Build controlled arrival schedules from complete WCEP background streams."""

import hashlib
import json
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import date, timedelta
from itertools import accumulate
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np

from ...datasets.data import (
    WCEP_PRIMARY_ENCODER,
    _WCEP_EMBEDDING_HASHES,
    _WCEP_DATASET_FILES,
    _file_sha256,
    _read_articles,
    load_local_wcep,
    load_wcep,
    local_wcep_paths,
)
from ...datasets.embeddings import WCEP_ENCODERS


INJECTION_SCHEDULES = ("burst", "steady", "accelerating", "flash")
INJECTION_SEED = 42
INJECTION_CLASSES = 4
INJECTION_ARTICLES = 5
INJECTION_SCHEMA = "wcep-injection-v1"
_SCHEDULE_REFERENCE = "https://doi.org/10.3390/bdcc10090314"
_FLASH_MAX_ARTICLES = 5
_PINNED_ENCODER = {
    "name": "sentence-transformers/all-roberta-large-v1",
    "revision": "cf74d8acd4f198de950bf004b262e6accfed5d2c",
    "splitter": "spacy_blank_en_sentencizer",
    "pooling": "mean_sentences_then_l2",
    "max_sentences": 50,
    "max_tokens": 256,
}


def _read_source(path, local_dataset):
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if local_dataset is not None and digest != _WCEP_DATASET_FILES[local_dataset.upper()].data_sha256:
        raise ValueError(f"data checksum mismatch: {path}")
    columns = json.loads(payload)
    return columns, digest, _read_articles(columns)


def _donor_classes(background, donor, labels, *, class_count, articles_per_class, seed):
    background_text = {" ".join(value.split()) for value in background["text"].values()}
    rows_by_text = defaultdict(list)
    for key, value in donor["text"].items():
        text = " ".join(value.split())
        if text not in background_text:
            rows_by_text[text].append(int(key))

    available = defaultdict(list)
    for rows in rows_by_text.values():
        row = min(rows)
        label = labels[row]
        if all(labels[other] == label for other in rows):
            available[label].append(row)

    eligible = sorted(label for label, rows in available.items() if len(rows) >= articles_per_class)
    if len(eligible) < class_count:
        raise ValueError(f"only {len(eligible)} donor classes have {articles_per_class} non-overlapping articles")
    rng = Random(seed)
    return {
        label: sorted(rng.sample(sorted(available[label]), articles_per_class))
        for label in rng.sample(eligible, class_count)
    }


def _arrival_days(schedule, count, *, start: date, end: date, position, class_count, rng) -> list[date]:
    span = (end - start).days
    progress = [index / (count - 1) for index in range(count)]
    if schedule in ("burst", "flash"):
        duration = 4 if schedule == "burst" else 7
        if span < 20 + duration:
            raise ValueError(f"{schedule} requires a {duration}-day window with ten days of background on either side")
        first = rng.randint(10, span - 10 - duration)
        if schedule == "flash":
            progress = [fraction**2 for fraction in progress]
    else:
        margin = round(0.10 * span)
        middle = span - 2 * margin
        stagger = min(class_count - 1, middle // 10)
        first = margin + round(stagger * position / max(1, class_count - 1))
        duration = middle - stagger
        if duration < 1:
            raise ValueError("the background calendar is too short for a gradual schedule")
        if schedule == "accelerating":
            steps = [6 ** (-index / (count - 2)) for index in range(count - 1)]
            total = sum(steps)
            progress = [offset / total for offset in accumulate(steps, initial=0.0)]
    return [start + timedelta(days=first + round(duration * fraction)) for fraction in progress]


def _merge_rows(background, background_articles, background_labels, donor, donor_hash, selected, schedule, seed):
    by_day = defaultdict(list)
    for article in background_articles:
        by_day[article.day].append((article.row_id, None))

    arrivals_by_day = defaultdict(list)
    classes = {}
    occupied_labels = set(background_labels.values())
    occupied_ids = {article.original_id for article in background_articles}
    prefix = f"injected:{donor_hash[:12]}:"
    start, end = min(by_day), max(by_day)
    for index, (label, selected_rows) in enumerate(selected.items()):
        class_id = prefix + label
        if class_id in occupied_labels:
            raise ValueError(f"injected class ID already present: {class_id}")
        rows = selected_rows[:_FLASH_MAX_ARTICLES] if schedule == "flash" else selected_rows
        days = _arrival_days(
            schedule, len(rows), start=start, end=end, position=index, class_count=len(selected),
            rng=Random(f"{seed}:window:{label}"),
        )
        classes[class_id] = {
            "class_id": class_id, "donor_class_id": label, "articles": len(rows), "arrivals": [],
        }
        for row, day in zip(rows, days):
            article_id = prefix + str(donor["id"][str(row)])
            if article_id in occupied_ids:
                raise ValueError(f"injected article ID already present: {article_id}")
            arrivals_by_day[day].append((row, class_id))

    prepared = {column: {} for column in background}
    row_sources = []
    for day in sorted(by_day.keys() | arrivals_by_day.keys()):
        background_rows, injected_rows = by_day[day], arrivals_by_day[day]
        count = len(background_rows) + len(injected_rows)
        slots = set(Random(f"{seed}:order:{day}").sample(range(count), len(injected_rows)))
        background_iter, injected_iter = iter(background_rows), iter(injected_rows)
        for index in range(count):
            injected = index in slots
            row, class_id = next(injected_iter if injected else background_iter)
            source = donor if injected else background
            key = str(len(row_sources))
            for column in prepared:
                prepared[column][key] = source[column][str(row)]
            if injected:
                prepared["id"][key] = prefix + str(prepared["id"][key])
                prepared["date"][key] = day.isoformat()
                prepared["story"][key] = class_id
                classes[class_id]["arrivals"].append({
                    "row_id": len(row_sources), "donor_row_id": row, "day": day.isoformat(),
                })
            row_sources.append((injected, row))
    return prepared, row_sources, list(classes.values())


@contextmanager
def _staged_outputs(paths):
    with ExitStack() as stack:
        temporary = {}
        for path in paths:
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"output already exists: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            directory = stack.enter_context(TemporaryDirectory(prefix=".wcep-injection-", dir=path.parent))
            temporary[path] = Path(directory) / path.name
        yield temporary
        published = []
        try:
            for path, staged in temporary.items():
                path.hardlink_to(staged)
                published.append(path)
        except BaseException:
            for path in reversed(published):
                path.unlink(missing_ok=True)
            raise


def _write_json(path, payload):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def _source_vectors(data_path, embeddings_path, expected_data_hash, *, local_dataset, local_encoder):
    dataset = (
        load_wcep(data_path, embeddings_path) if local_dataset is None
        else load_local_wcep(local_dataset, encoder=local_encoder)
    )
    if dataset.data_sha256 != expected_data_hash:
        raise ValueError(f"source data changed while preparing the stream: {data_path}")
    metadata_path = embeddings_path.with_suffix(".json")
    if _WCEP_EMBEDDING_HASHES.get(dataset.data_sha256) == dataset.embeddings_sha256:
        encoder = _PINNED_ENCODER
    elif metadata_path.is_file():
        metadata = json.loads(metadata_path.read_bytes())
        if (metadata.get("data_sha256"), metadata.get("sha256")) != (
            dataset.data_sha256, dataset.embeddings_sha256,
        ):
            raise ValueError(f"source embedding metadata changed: {metadata_path}")
        encoder = metadata.get("encoder")
        if not isinstance(encoder, dict) or any(encoder.get(key) is None for key in _PINNED_ENCODER):
            raise ValueError(f"full encoder provenance is required: {metadata_path}")
    else:
        raise ValueError(f"encoder provenance is required: {embeddings_path}")
    if local_dataset is not None:
        expected_encoder = WCEP_ENCODERS[local_encoder or WCEP_PRIMARY_ENCODER]
        if (encoder["name"], encoder["revision"]) != expected_encoder:
            raise ValueError(f"embedding model revision does not match the local encoder: {embeddings_path}")
    return dataset, encoder


def _copy_vectors(path, background_vectors, donor_vectors, sources):
    matrices = (background_vectors, donor_vectors)
    if background_vectors.shape[1] != donor_vectors.shape[1]:
        raise ValueError("background and donor embeddings must have the same dimension")
    dtype = np.result_type(background_vectors.dtype, donor_vectors.dtype)
    output = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(len(sources), background_vectors.shape[1]))
    for index, (injected, row) in enumerate(sources):
        output[index] = matrices[injected][row]
    output.flush()


def prepare_injected_wcep(
    background_path: str | Path,
    donor_path: str | Path,
    *,
    schedule: str,
    output: str | Path,
    seed: int = INJECTION_SEED,
    class_count: int = INJECTION_CLASSES,
    articles_per_class: int = INJECTION_ARTICLES,
    background_embeddings: str | Path | None = None,
    donor_embeddings: str | Path | None = None,
    output_embeddings: str | Path | None = None,
    local_datasets: tuple[str, str] | None = None,
    encoder: str | None = None,
) -> dict:
    """Prepare WCEP with held-out stories from another corpus and save scenario provenance."""
    if schedule not in INJECTION_SCHEDULES:
        raise ValueError(f"unknown arrival schedule: {schedule}")
    if type(class_count) is not int or class_count < 1 or type(articles_per_class) is not int or articles_per_class < 3:
        raise ValueError("injection requires at least one class and three articles per class")
    embedding_paths = (background_embeddings, donor_embeddings, output_embeddings)
    if any(path is not None for path in embedding_paths) and any(path is None for path in embedding_paths):
        raise ValueError("provide both source embedding files and the new embedding output together")

    background_path, donor_path, output = map(Path, (background_path, donor_path, output))
    if output.suffix != ".json":
        raise ValueError("the prepared WCEP output must have a .json extension")
    scenario = output.with_suffix(".scenario.json")
    outputs = [output, scenario]
    if output_embeddings is not None:
        background_embeddings, donor_embeddings, output_embeddings = map(Path, embedding_paths)
        if output_embeddings.suffix != ".npy":
            raise ValueError("the prepared embeddings output must have a .npy extension")
        outputs.extend((output_embeddings, output_embeddings.with_suffix(".json")))
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("use different filename stems for the prepared dataset and the embeddings")
    if local_datasets is None and encoder is not None:
        raise ValueError("a local encoder requires named WCEP datasets")
    if encoder is not None and encoder not in WCEP_ENCODERS:
        raise ValueError(f"unknown encoder: {encoder}")
    local_background, local_donor = local_datasets or (None, None)
    if local_datasets is not None:
        for name, raw, vectors in (
            (local_background, background_path, background_embeddings),
            (local_donor, donor_path, donor_embeddings),
        ):
            expected_raw, expected_vectors = local_wcep_paths(name, encoder=encoder)
            if raw.resolve() != expected_raw.resolve() or (
                vectors is not None and vectors.resolve() != expected_vectors.resolve()
            ):
                raise ValueError(f"input paths do not match local dataset {name}")

    with _staged_outputs(outputs) as temporary:
        background, background_hash, (background_rows, background_labels, _) = _read_source(
            background_path, local_background,
        )
        donor, donor_hash, (_, donor_labels, _) = _read_source(donor_path, local_donor)
        if background_hash == donor_hash:
            raise ValueError("background and donor must be different WCEP datasets")
        selected = _donor_classes(
            background, donor, donor_labels, class_count=class_count, articles_per_class=articles_per_class, seed=seed,
        )
        prepared, row_sources, classes = _merge_rows(
            background, background_rows, background_labels, donor, donor_hash, selected, schedule, seed,
        )
        _write_json(temporary[output], prepared)
        result = {
            "schema": INJECTION_SCHEMA, "schedule": schedule, "schedule_reference": _SCHEDULE_REFERENCE,
            "seed": seed, "calendar_granularity": "day", "data_sha256": _file_sha256(temporary[output]),
            "background_data_sha256": background_hash, "donor_data_sha256": donor_hash,
            "background_articles": len(background_rows), "requested_articles_per_class": articles_per_class,
            "flash_max_articles_per_class": _FLASH_MAX_ARTICLES if schedule == "flash" else None,
            "injected_articles": len(row_sources) - len(background_rows), "classes": classes,
        }
        if output_embeddings is not None:
            base, base_encoder = _source_vectors(
                background_path, background_embeddings, background_hash,
                local_dataset=local_background, local_encoder=encoder,
            )
            donor_input, donor_encoder = _source_vectors(
                donor_path, donor_embeddings, donor_hash, local_dataset=local_donor, local_encoder=encoder,
            )
            encoder_identity = {key: base_encoder[key] for key in _PINNED_ENCODER}
            if any(value != donor_encoder[key] for key, value in encoder_identity.items()):
                raise ValueError("background and donor embeddings must use the same encoder and preprocessing")
            _copy_vectors(temporary[output_embeddings], base.embeddings, donor_input.embeddings, row_sources)
            digest = _file_sha256(temporary[output_embeddings])
            _write_json(temporary[output_embeddings.with_suffix(".json")], {
                "data_sha256": result["data_sha256"], "sha256": digest,
                "encoder": {"key": base.encoder, **encoder_identity},
                "rows": len(row_sources), "dimension": base.embeddings.shape[1],
                "background_embeddings_sha256": base.embeddings_sha256,
                "donor_embeddings_sha256": donor_input.embeddings_sha256,
            })
            result["embeddings_sha256"] = digest
        _write_json(temporary[scenario], result)
    return result
