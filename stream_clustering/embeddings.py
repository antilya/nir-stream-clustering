import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import _file_sha256, _read_articles


WCEP_ENCODERS = {
    "all-roberta-large-v1": (
        "sentence-transformers/all-roberta-large-v1", "cf74d8acd4f198de950bf004b262e6accfed5d2c",
    ),
    "all-mpnet-base-v2": (
        "sentence-transformers/all-mpnet-base-v2", "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    ),
}
_MAX_SENTENCES = 50
_MAX_TOKENS = 256
_BATCH_SIZE = 16
_ARTICLE_CHUNK_SIZE = 16
_SEED = 40


def _sentence_texts(title, text, nlp):
    sentences = [title]
    for sentence in nlp(text).sents:
        if len(sentence) > 1:
            sentences.append(sentence.text)
        if len(sentences) == _MAX_SENTENCES:
            break
    return sentences


def _iter_article_vectors(titles, bodies, rows, nlp, model, dimension):
    for start in range(0, rows, _ARTICLE_CHUNK_SIZE):
        stop = min(start + _ARTICLE_CHUNK_SIZE, rows)
        texts, sentence_counts = [], []
        for row in range(start, stop):
            key = str(row)
            sentences = _sentence_texts(titles[key], bodies[key], nlp)
            texts.extend(sentences)
            sentence_counts.append(len(sentences))
        encoded = np.asarray(model.encode(
            texts, batch_size=_BATCH_SIZE, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=False,
        ))
        if encoded.shape != (len(texts), dimension):
            raise ValueError("invalid sentence embedding shape")

        offset = 0
        for row, count in enumerate(sentence_counts, start=start):
            vector = encoded[offset:offset + count].mean(axis=0, dtype=np.float64)
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"invalid embedding at row {row}")
            yield row, (vector / norm).astype(np.float32)
            offset += count


def encode_wcep(
    data_path: str | Path, output: str | Path, *, encoder: str,
    device: str = "cpu", cache_dir: str | Path | None = None,
) -> dict:
    """Encode each article by its source row index and save a checked NPY/JSON pair."""
    if encoder not in WCEP_ENCODERS:
        raise ValueError(f"unknown encoder: {encoder}")
    name, revision = WCEP_ENCODERS[encoder]
    output = Path(output)
    if output.suffix != ".npy":
        raise ValueError("embedding output must have an .npy extension")
    metadata_path = output.with_suffix(".json")
    for path in (output, metadata_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"output already exists: {path}")

    source = Path(data_path).read_bytes()
    data_hash = hashlib.sha256(source).hexdigest()
    raw = json.loads(source)
    del source
    rows = len(_read_articles(raw)[0])
    titles, bodies = raw["title"], raw["text"]
    del raw

    if device.partition(":")[0] == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import spacy
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ValueError("encoding requires the packages in requirements-encoding.txt") from error

    try:
        backend = torch.device(device).type
    except RuntimeError as error:
        raise ValueError(f"invalid device: {device}") from error
    if backend == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if backend == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    cache = Path(cache_dir) if cache_dir is not None else output.parent / "models"

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        staged_vectors = Path(directory) / output.name
        staged_metadata = Path(directory) / metadata_path.name
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            torch.manual_seed(_SEED)
            model = SentenceTransformer(
                name, revision=revision, device=device, cache_folder=str(cache),
                trust_remote_code=False, model_kwargs={"use_safetensors": True},
            )
            model.max_seq_length = _MAX_TOKENS
            model.float().eval()
            dimension = model.get_sentence_embedding_dimension()
            if not isinstance(dimension, int) or dimension <= 0:
                raise ValueError("encoder does not declare a positive embedding dimension")
            vectors = np.lib.format.open_memmap(
                staged_vectors, mode="w+", dtype=np.float32, shape=(rows, dimension),
            )
            try:
                with torch.inference_mode():
                    for row, vector in _iter_article_vectors(titles, bodies, rows, nlp, model, dimension):
                        vectors[row] = vector
                        if (row + 1) % 500 == 0:
                            print(f"Encoded articles: {row + 1}/{rows}", flush=True)
                vectors.flush()
            finally:
                del vectors
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

        metadata = {
            "data_sha256": data_hash,
            "sha256": _file_sha256(staged_vectors),
            "rows": rows,
            "dimension": dimension,
            "model_dtype": str(next(model.parameters()).dtype),
            "encoder": {
                "key": encoder, "name": name, "revision": revision, "device": device, "seed": _SEED,
                "max_tokens": _MAX_TOKENS, "max_sentences": _MAX_SENTENCES,
                "batch_size": _BATCH_SIZE, "article_chunk_size": _ARTICLE_CHUNK_SIZE,
                "splitter": "spacy_blank_en_sentencizer", "pooling": "mean_sentences_then_l2",
            },
            "versions": {package: version(package) for package in (
                "numpy", "torch", "spacy", "sentence-transformers", "transformers",
            )},
        }
        staged_metadata.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        output.hardlink_to(staged_vectors)
        try:
            metadata_path.hardlink_to(staged_metadata)
        except OSError:
            output.unlink()
            raise
    return metadata
