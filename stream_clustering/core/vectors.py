import numpy as np
from numpy.typing import ArrayLike


def normalize_embeddings(embeddings: ArrayLike) -> np.ndarray:
    with np.errstate(over="ignore"):
        vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError("embeddings must be 2D with at least one column")
    if not np.isfinite(vectors).all():
        raise ValueError("embeddings must be finite and nonzero")

    with np.errstate(over="ignore", under="ignore"):
        norms = np.linalg.norm(vectors, axis=1)
    unstable = ~np.isfinite(norms) | (norms < np.sqrt(np.finfo(np.float32).tiny))
    if not unstable.any():
        return vectors / norms[:, None]

    wide_vectors = vectors[unstable].astype(np.float64)
    wide_norms = np.linalg.norm(wide_vectors, axis=1)
    if np.any(wide_norms == 0):
        raise ValueError("embeddings must be finite and nonzero")
    normalized = np.empty_like(vectors)
    np.divide(vectors, norms[:, None], out=normalized, where=~unstable[:, None])
    normalized[unstable] = wide_vectors / wide_norms[:, None]
    return normalized


class NormalizedEmbeddings:
    def __init__(self, embeddings: ArrayLike) -> None:
        self.values = normalize_embeddings(embeddings)


def unit_center(vector_sum: np.ndarray) -> np.ndarray | None:
    norm = np.linalg.norm(vector_sum)
    return vector_sum / norm if norm > 1e-12 else None
