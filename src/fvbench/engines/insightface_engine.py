"""ArcFace embeddings through the InsightFace model zoo.

Requires the optional ``insightface`` extra. The InsightFace *code* is MIT
licensed, but its pretrained model packs (``buffalo_l`` and others) are
released for non-commercial research only. They are downloaded on first use
to ``~/.insightface`` and never stored in this repository.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from fvbench.engines.base import Embedding, RgbImage, select_central_face, validate_rgb

__all__ = ["ArcFaceEngine", "select_central_face"]

DEFAULT_MODEL_PACK = "buffalo_l"
DETECTION_SIZE = (640, 640)


class _DetectedFace(Protocol):
    bbox: npt.NDArray[Any]
    normed_embedding: npt.NDArray[Any]


class _FaceAnalysis(Protocol):
    def get(self, image: npt.NDArray[np.uint8]) -> Sequence[_DetectedFace]: ...


Loader = Callable[[str], _FaceAnalysis]


def _load_insightface(model_pack: str) -> _FaceAnalysis:  # pragma: no cover - needs the model
    try:
        from insightface.app import FaceAnalysis
    except ImportError as error:
        raise ImportError(
            'ArcFaceEngine needs InsightFace: pip install "fvbench[insightface]"'
        ) from error

    analysis = FaceAnalysis(
        name=model_pack,
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"],
    )
    analysis.prepare(ctx_id=-1, det_size=DETECTION_SIZE)
    face_analysis: _FaceAnalysis = analysis
    return face_analysis


class ArcFaceEngine:
    """Face detection, alignment and ArcFace embedding from an InsightFace model pack.

    The model loads lazily on the first call to :meth:`embed`, so constructing
    the engine is cheap. ``analysis`` or ``loader`` can be injected for testing.
    """

    def __init__(
        self,
        model_pack: str = DEFAULT_MODEL_PACK,
        *,
        analysis: _FaceAnalysis | None = None,
        loader: Loader = _load_insightface,
    ) -> None:
        self._model_pack = model_pack
        self._analysis = analysis
        self._loader = loader

    @property
    def name(self) -> str:
        """Engine identifier, e.g. ``"insightface-buffalo_l"``."""
        return f"insightface-{self._model_pack}"

    def embed(self, image: RgbImage) -> Embedding | None:
        """Embedding of the most central face, or ``None`` when no face is detected.

        Raises:
            ValueError: If ``image`` is not an ``(h, w, 3)`` uint8 RGB array.
        """
        validate_rgb(image)
        if self._analysis is None:
            self._analysis = self._loader(self._model_pack)

        bgr = np.ascontiguousarray(image[..., ::-1])  # InsightFace follows OpenCV's BGR order
        faces = self._analysis.get(bgr)
        if not faces:
            return None
        boxes = np.array([face.bbox for face in faces], dtype=np.float64)
        chosen = faces[select_central_face(boxes, image.shape)]
        return np.asarray(chosen.normed_embedding, dtype=np.float64)
