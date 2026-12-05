"""SFace embeddings with the YuNet detector, both from the OpenCV model zoo.

A second, independent engine for comparison with ArcFace: a different
detector (YuNet), a different recogniser (SFace, MobileFaceNet-sized, 128-D
embeddings) and different training data. It runs on OpenCV alone, without
PyTorch or onnxruntime. The weights are MIT (YuNet) and Apache 2.0 (SFace)
licensed; they are downloaded on first use, verified by SHA-256 and stored
outside the repository.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from fvbench.datasets.download import RemoteFile, download
from fvbench.engines.base import Embedding, RgbImage, select_central_face, validate_rgb

__all__ = ["DEFAULT_MODEL_DIR", "SFACE", "YUNET", "SFaceEngine"]

_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
YUNET = RemoteFile(
    filename="face_detection_yunet_2023mar.onnx",
    url=f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
)
SFACE = RemoteFile(
    filename="face_recognition_sface_2021dec.onnx",
    url=f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
)
DEFAULT_MODEL_DIR = Path.home() / ".cache" / "fvbench" / "models"
DETECTION_THRESHOLD = 0.5  # the same detection threshold InsightFace uses for SCRFD
_BOX_COLUMNS = 4  # YuNet rows start with x, y, width, height


class _Detector(Protocol):
    def setInputSize(self, size: tuple[int, int]) -> None: ...  # noqa: N802 - OpenCV's API

    def detect(self, image: npt.NDArray[np.uint8]) -> tuple[Any, npt.NDArray[Any] | None]: ...


class _Recognizer(Protocol):
    def alignCrop(  # noqa: N802 - OpenCV's API
        self, image: npt.NDArray[np.uint8], face: npt.NDArray[Any]
    ) -> npt.NDArray[np.uint8]: ...

    def feature(self, aligned: npt.NDArray[np.uint8]) -> npt.NDArray[Any]: ...


Models = tuple[_Detector, _Recognizer]
Loader = Callable[[Path], Models]


def _load_opencv(model_dir: Path) -> Models:  # pragma: no cover - needs OpenCV and the weights
    try:
        import cv2
    except ImportError as error:
        raise ImportError('SFaceEngine needs OpenCV: pip install "fvbench[insightface]"') from error

    detector = cv2.FaceDetectorYN.create(
        str(download(YUNET, model_dir)), "", (320, 320), DETECTION_THRESHOLD
    )
    recognizer = cv2.FaceRecognizerSF.create(str(download(SFACE, model_dir)), "")
    # OpenCV's own stubs are stricter than the two methods used here.
    return cast("Models", (detector, recognizer))


class SFaceEngine:
    """YuNet detection, landmark alignment and SFace embedding.

    The models load lazily on the first call to :meth:`embed`. ``models`` or
    ``loader`` can be injected for testing.
    """

    def __init__(
        self,
        *,
        model_dir: Path = DEFAULT_MODEL_DIR,
        models: Models | None = None,
        loader: Loader = _load_opencv,
    ) -> None:
        self._model_dir = model_dir
        self._models = models
        self._loader = loader

    @property
    def name(self) -> str:
        """Engine identifier used in result files."""
        return "opencv-sface"

    def embed(self, image: RgbImage) -> Embedding | None:
        """Unit-length embedding of the most central face, or ``None`` when no face is found.

        Raises:
            ValueError: If ``image`` is not an ``(h, w, 3)`` uint8 RGB array.
        """
        validate_rgb(image)
        if self._models is None:
            self._models = self._loader(self._model_dir)
        detector, recognizer = self._models

        bgr = np.ascontiguousarray(image[..., ::-1])  # OpenCV expects BGR
        height, width = image.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)
        if faces is None or len(faces) == 0:
            return None
        xywh = np.asarray(faces[:, :_BOX_COLUMNS], dtype=np.float64)
        boxes = np.hstack([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]])
        chosen = faces[select_central_face(boxes, image.shape)]
        vector = np.asarray(recognizer.feature(recognizer.alignCrop(bgr, chosen)), dtype=np.float64)
        flat = vector.ravel()
        embedding: Embedding = flat / np.linalg.norm(flat)
        return embedding
