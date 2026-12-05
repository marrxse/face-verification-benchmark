from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

from fvbench.engines import FaceEngine
from fvbench.engines.opencv_engine import SFACE, YUNET, SFaceEngine
from fvbench.engines.registry import ENGINE_NAMES, create_engine, engine_label


@dataclass
class FakeDetector:
    """Stands in for cv2.FaceDetectorYN: rows are x, y, w, h, 10 landmark values, score."""

    faces: npt.NDArray[np.float32] | None
    sizes: list[tuple[int, int]] = field(default_factory=list)

    def setInputSize(self, size: tuple[int, int]) -> None:  # noqa: N802 - OpenCV's API
        self.sizes.append(size)

    def detect(self, image: npt.NDArray[np.uint8]) -> tuple[int, npt.NDArray[np.float32] | None]:
        return 1, self.faces


@dataclass
class FakeRecognizer:
    """Stands in for cv2.FaceRecognizerSF; the 'feature' encodes which face was aligned."""

    aligned: list[npt.NDArray[np.float32]] = field(default_factory=list)
    images: list[npt.NDArray[np.uint8]] = field(default_factory=list)

    def alignCrop(  # noqa: N802 - OpenCV's API
        self, image: npt.NDArray[np.uint8], face: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.uint8]:
        self.images.append(image)
        self.aligned.append(face)
        return np.full((112, 112, 3), int(face[0]), dtype=np.uint8)

    def feature(self, aligned: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        return np.array([[3.0, 4.0, float(aligned[0, 0, 0])]], dtype=np.float32)


def _face(x: float, y: float, size: float = 50) -> list[float]:
    return [x, y, size, size, *([0.0] * 10), 0.9]


def _image() -> npt.NDArray[np.uint8]:
    image = np.zeros((250, 200, 3), dtype=np.uint8)
    image[..., 0] = 255  # pure red in RGB
    return image


def _engine(faces: list[list[float]] | None) -> tuple[SFaceEngine, FakeDetector, FakeRecognizer]:
    detector = FakeDetector(None if faces is None else np.array(faces, dtype=np.float32))
    recognizer = FakeRecognizer()
    return SFaceEngine(models=(detector, recognizer)), detector, recognizer


class TestSFaceEngine:
    def test_satisfies_the_engine_interface(self) -> None:
        engine, _, _ = _engine(None)

        assert isinstance(engine, FaceEngine)
        assert engine.name == "opencv-sface"

    def test_returns_none_when_no_face_is_found(self) -> None:
        engine, _, _ = _engine(None)

        assert engine.embed(_image()) is None

    def test_returns_none_for_an_empty_detection(self) -> None:
        engine, _, _ = _engine([])

        assert engine.embed(_image()) is None

    def test_tells_the_detector_the_image_size_as_width_height(self) -> None:
        engine, detector, _ = _engine(None)

        engine.embed(_image())

        assert detector.sizes == [(200, 250)]

    def test_aligns_the_most_central_face_and_returns_a_unit_vector(self) -> None:
        corner, centre = _face(0, 0, size=80), _face(75, 100)
        engine, _, recognizer = _engine([corner, centre])

        embedding = engine.embed(_image())

        assert recognizer.aligned[0][0] == 75  # the central face was aligned
        assert embedding is not None
        assert np.linalg.norm(embedding) == pytest.approx(1.0)
        assert embedding.dtype == np.float64

    def test_passes_bgr_pixels_to_opencv(self) -> None:
        engine, _, recognizer = _engine([_face(75, 100)])

        engine.embed(_image())

        assert recognizer.images[0][0, 0].tolist() == [0, 0, 255]

    @pytest.mark.parametrize(
        "image",
        [np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10, 3), dtype=np.float32)],
    )
    def test_rejects_images_that_are_not_rgb_uint8(self, image: npt.NDArray[np.generic]) -> None:
        engine, _, _ = _engine(None)

        with pytest.raises(ValueError, match="RGB"):
            engine.embed(image)  # type: ignore[arg-type]

    def test_loads_models_lazily_from_the_model_directory(self, tmp_path: Path) -> None:
        loads: list[Path] = []

        def loader(directory: Path) -> tuple[FakeDetector, FakeRecognizer]:
            loads.append(directory)
            return FakeDetector(None), FakeRecognizer()

        engine = SFaceEngine(model_dir=tmp_path, loader=loader)
        assert loads == []

        engine.embed(_image())
        engine.embed(_image())

        assert loads == [tmp_path]

    def test_model_files_are_pinned_by_checksum_and_fetched_over_https(self) -> None:
        for remote in (YUNET, SFACE):
            assert remote.url.startswith("https://github.com/opencv/opencv_zoo/")
            assert len(remote.sha256) == 64


class TestRegistry:
    def test_creates_every_registered_engine_without_loading_models(self) -> None:
        for name in ENGINE_NAMES:
            engine = create_engine(name)

            assert engine.name == name

    def test_labels_engines_for_plots(self) -> None:
        assert engine_label("insightface-buffalo_l") == "ArcFace (buffalo_l)"
        assert engine_label("opencv-sface") == "SFace (OpenCV)"

    def test_rejects_unknown_engines(self) -> None:
        with pytest.raises(ValueError, match="unknown engine"):
            create_engine("magic")
