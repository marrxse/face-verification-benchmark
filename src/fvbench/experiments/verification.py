"""Run a face engine over a pair protocol and collect similarity scores.

The pipeline has two stages so the expensive one runs once:

1. :func:`embed_images` passes every distinct image through the engine
   (results can be saved with :func:`save_embeddings`).
2. :func:`score_pairs` compares embeddings pair by pair.

Images where the engine finds no face are *failures to acquire*. Their pairs
are excluded from the scores and reported separately, as ISO/IEC 19795-1
requires, instead of being silently scored as zero.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from fvbench.datasets.images import load_rgb
from fvbench.datasets.lfw import Pair
from fvbench.engines.base import Embedding, FaceEngine, RgbImage, cosine_similarity
from fvbench.metrics import ScoreSet

__all__ = [
    "PairScores",
    "VerificationResult",
    "embed_images",
    "load_embeddings",
    "save_embeddings",
    "score_pairs",
]

Embeddings = Mapping[Path, Embedding | None]
Progress = Callable[[int, int], None]


def _read_only(values: npt.ArrayLike, dtype: type) -> npt.NDArray[np.generic]:
    array: npt.NDArray[np.generic] = np.array(values, dtype=dtype, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PairScores:
    """Per-pair scores with ground truth and protocol fold, aligned by index."""

    scores: npt.NDArray[np.float64]
    genuine: npt.NDArray[np.bool_]
    folds: npt.NDArray[np.int64]

    def __init__(self, scores: npt.ArrayLike, genuine: npt.ArrayLike, folds: npt.ArrayLike) -> None:
        arrays = (
            _read_only(scores, np.float64),
            _read_only(genuine, np.bool_),
            _read_only(folds, np.int64),
        )
        if len({array.shape for array in arrays}) != 1 or arrays[0].ndim != 1:
            raise ValueError("scores, genuine and folds must be 1-D arrays of the same length")
        for name, array in zip(("scores", "genuine", "folds"), arrays, strict=True):
            object.__setattr__(self, name, array)

    def score_set(self) -> ScoreSet:
        """Split the pairs into genuine and impostor scores."""
        return ScoreSet(genuine=self.scores[self.genuine], impostor=self.scores[~self.genuine])


@dataclass(frozen=True)
class VerificationResult:
    """Scores of the pairs that could be compared, plus the ones that could not."""

    pairs: PairScores
    failed_pairs: tuple[Pair, ...]
    scored_index: tuple[int, ...]
    """Position in the input sequence of each scored pair, aligned with ``pairs``."""

    @property
    def failure_rate(self) -> float:
        """Share of protocol pairs excluded because an image had no detectable face."""
        total = self.pairs.scores.size + len(self.failed_pairs)
        return len(self.failed_pairs) / total


def embed_images(
    paths: Iterable[Path],
    engine: FaceEngine,
    *,
    load: Callable[[Path], RgbImage] = load_rgb,
    progress: Progress | None = None,
) -> dict[Path, Embedding | None]:
    """Embed every distinct image once, preserving first-seen order."""
    unique = list(dict.fromkeys(paths))
    embeddings: dict[Path, Embedding | None] = {}
    for index, path in enumerate(unique, start=1):
        embeddings[path] = engine.embed(load(path))
        if progress is not None:
            progress(index, len(unique))
    return embeddings


def score_pairs(
    pairs: Sequence[Pair],
    embeddings: Embeddings,
    *,
    probe_embeddings: Embeddings | None = None,
) -> VerificationResult:
    """Cosine similarity for every pair whose two images both have an embedding.

    Args:
        pairs: Pairs to score, in protocol order.
        embeddings: Embeddings looked up for ``image_a`` (and for ``image_b`` too,
            unless ``probe_embeddings`` is given).
        probe_embeddings: Separate embeddings for ``image_b``, e.g. of degraded
            copies, so that a clean reference is compared with a modified probe
            even when the same file appears on both sides of different pairs.

    Raises:
        KeyError: If a pair refers to an image missing from ``embeddings``.
        ValueError: If no genuine or no impostor pair is left to score.
    """
    probes = embeddings if probe_embeddings is None else probe_embeddings
    scores, genuine, folds, failed, scored_index = [], [], [], [], []
    for position, pair in enumerate(pairs):
        first, second = embeddings[pair.image_a], probes[pair.image_b]
        if first is None or second is None:
            failed.append(pair)
            continue
        scores.append(cosine_similarity(first, second))
        genuine.append(pair.genuine)
        folds.append(pair.fold)
        scored_index.append(position)

    for label, wanted in (("genuine", True), ("impostor", False)):
        if wanted not in genuine:
            raise ValueError(f"no {label} pairs could be scored")
    return VerificationResult(
        PairScores(scores, genuine, folds), tuple(failed), tuple(scored_index)
    )


def save_embeddings(file: Path, embeddings: Embeddings, *, engine_name: str) -> None:
    """Store embeddings (and which images failed) in a compressed ``.npz`` file."""
    paths = list(embeddings)
    found = [embeddings[path] is not None for path in paths]
    dimension = next((vector.size for vector in embeddings.values() if vector is not None), 0)
    matrix = np.zeros((len(paths), dimension), dtype=np.float32)
    for row, path in enumerate(paths):
        vector = embeddings[path]
        if vector is not None:
            matrix[row] = vector
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        file,
        paths=np.array([str(path) for path in paths]),
        found=np.array(found),
        vectors=matrix,
        engine=np.array(engine_name),
    )


def load_embeddings(file: Path) -> tuple[dict[Path, Embedding | None], str]:
    """Read embeddings written by :func:`save_embeddings`; returns them and the engine name."""
    with np.load(file, allow_pickle=False) as data:
        embeddings: dict[Path, Embedding | None] = {
            Path(str(path)): vector.astype(np.float64) if found else None
            for path, found, vector in zip(
                data["paths"], data["found"], data["vectors"], strict=True
            )
        }
        return embeddings, str(data["engine"])
