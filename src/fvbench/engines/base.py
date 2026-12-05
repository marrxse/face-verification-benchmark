"""The interface every face recognition engine implements."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

__all__ = [
    "Embedding",
    "FaceEngine",
    "RgbImage",
    "cosine_similarity",
    "select_central_face",
    "validate_rgb",
]

RGB_CHANNELS = 3

RgbImage = npt.NDArray[np.uint8]
"""An ``(height, width, 3)`` array of 8-bit RGB pixels."""

Embedding = npt.NDArray[np.float64]
"""A one-dimensional face descriptor."""


@runtime_checkable
class FaceEngine(Protocol):
    """Turns a photo into a face embedding.

    Engines return ``None`` when they find no usable face. That outcome is a
    failure to acquire and has to be counted and reported, never hidden as a
    low score.
    """

    @property
    def name(self) -> str:
        """Short identifier used in result files, e.g. ``"insightface-buffalo_l"``."""
        ...

    def embed(self, image: RgbImage) -> Embedding | None:
        """Return the embedding of the main face in ``image``, or ``None``."""
        ...


def cosine_similarity(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Cosine of the angle between two embeddings, in [-1, 1].

    Raises:
        ValueError: If the vectors are not one-dimensional, differ in shape or
            either has zero length.
    """
    first = np.asarray(a, dtype=np.float64)
    second = np.asarray(b, dtype=np.float64)
    if first.ndim != 1 or second.ndim != 1:
        raise ValueError("embeddings must be one-dimensional")
    if first.shape != second.shape:
        raise ValueError(
            f"embeddings must have the same shape, got {first.shape} and {second.shape}"
        )
    norms = float(np.linalg.norm(first) * np.linalg.norm(second))
    if norms == 0.0:
        raise ValueError("cannot compare a zero-length embedding")
    return float(np.dot(first, second) / norms)


def validate_rgb(image: RgbImage) -> None:
    """Check that ``image`` is an ``(h, w, 3)`` uint8 RGB array.

    Raises:
        ValueError: If it is not.
    """
    if image.ndim != 3 or image.shape[2] != RGB_CHANNELS or image.dtype != np.uint8:
        raise ValueError(f"expected an (h, w, 3) uint8 RGB image, got {image.shape} {image.dtype}")


def select_central_face(boxes: npt.NDArray[np.float64], image_shape: tuple[int, ...]) -> int:
    """Index of the detected face whose box centre is nearest the image centre.

    Benchmark photos such as LFW are cropped around the subject but often
    contain other people, so "largest face" can pick a bystander; "most central"
    follows the dataset's own convention.

    Args:
        boxes: ``(n, 4)`` array of ``x1, y1, x2, y2`` boxes.
        image_shape: Shape of the image the boxes refer to.

    Raises:
        ValueError: If ``boxes`` is empty.
    """
    if len(boxes) == 0:
        raise ValueError("no faces to choose from")
    height, width = image_shape[:2]
    centres = (boxes[:, :2] + boxes[:, 2:4]) / 2
    distances = np.hypot(centres[:, 0] - width / 2, centres[:, 1] - height / 2)
    return int(np.argmin(distances))
