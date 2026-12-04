from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import pytest

from fvbench.engines import FaceEngine, cosine_similarity
from fvbench.engines.insightface_engine import ArcFaceEngine, select_central_face

# ------------------------------------------------------------------ cosine


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self) -> None:
        assert cosine_similarity(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(1.0)

    def test_orthogonal_vectors_score_zero(self) -> None:
        assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 3.0])) == pytest.approx(0.0)

    def test_opposite_vectors_score_minus_one(self) -> None:
        assert cosine_similarity(np.array([1.0, 1.0]), np.array([-1.0, -1.0])) == pytest.approx(-1)

    @pytest.mark.parametrize(
        ("a", "b", "message"),
        [
            ([1.0, 0.0], [1.0, 0.0, 0.0], "same shape"),
            ([0.0, 0.0], [1.0, 0.0], "zero"),
            ([[1.0]], [[1.0]], "one-dimensional"),
        ],
    )
    def test_rejects_invalid_vectors(self, a: list[float], b: list[float], message: str) -> None:
        with pytest.raises(ValueError, match=message):
            cosine_similarity(np.array(a), np.array(b))


# ------------------------------------------------------- face selection


class TestSelectCentralFace:
    def test_picks_face_closest_to_image_centre(self) -> None:
        boxes = np.array(
            [
                [0, 0, 60, 60],  # big face in the corner
                [100, 100, 150, 150],  # smaller face in the middle
            ],
            dtype=float,
        )

        assert select_central_face(boxes, image_shape=(250, 250, 3)) == 1

    def test_rejects_empty_detection(self) -> None:
        with pytest.raises(ValueError, match="no faces"):
            select_central_face(np.empty((0, 4)), image_shape=(250, 250, 3))


# ------------------------------------------------------- ArcFace adapter


@dataclass
class FakeFace:
    bbox: npt.NDArray[np.float64]
    normed_embedding: npt.NDArray[np.float32]


@dataclass
class FakeAnalysis:
    """Stands in for insightface.app.FaceAnalysis; records the images it receives."""

    faces: list[FakeFace]
    received: list[npt.NDArray[np.uint8]] = field(default_factory=list)

    def get(self, image: npt.NDArray[np.uint8]) -> list[FakeFace]:
        self.received.append(image)
        return self.faces


def _image() -> npt.NDArray[np.uint8]:
    image = np.zeros((250, 250, 3), dtype=np.uint8)
    image[..., 0] = 255  # pure red in RGB
    return image


class TestArcFaceEngine:
    def test_satisfies_engine_protocol(self) -> None:
        engine = ArcFaceEngine(analysis=FakeAnalysis(faces=[]))

        assert isinstance(engine, FaceEngine)
        assert engine.name == "insightface-buffalo_l"

    def test_returns_none_when_no_face_is_found(self) -> None:
        engine = ArcFaceEngine(analysis=FakeAnalysis(faces=[]))

        assert engine.embed(_image()) is None

    def test_returns_embedding_of_central_face_as_float64(self) -> None:
        corner = FakeFace(np.array([0, 0, 40, 40.0]), np.array([1, 0], dtype=np.float32))
        centre = FakeFace(np.array([100, 100, 150, 150.0]), np.array([0, 1], dtype=np.float32))
        engine = ArcFaceEngine(analysis=FakeAnalysis(faces=[corner, centre]))

        embedding = engine.embed(_image())

        assert embedding is not None
        assert embedding.dtype == np.float64
        assert embedding.tolist() == [0.0, 1.0]

    def test_converts_rgb_input_to_bgr_for_insightface(self) -> None:
        analysis = FakeAnalysis(faces=[])
        engine = ArcFaceEngine(analysis=analysis)

        engine.embed(_image())

        assert analysis.received[0][0, 0].tolist() == [0, 0, 255]

    @pytest.mark.parametrize(
        "image",
        [
            np.zeros((10, 10), dtype=np.uint8),
            np.zeros((10, 10, 4), dtype=np.uint8),
            np.zeros((10, 10, 3), dtype=np.float32),
        ],
    )
    def test_rejects_images_that_are_not_rgb_uint8(self, image: npt.NDArray[np.generic]) -> None:
        engine = ArcFaceEngine(analysis=FakeAnalysis(faces=[]))

        with pytest.raises(ValueError, match="RGB"):
            engine.embed(image)  # type: ignore[arg-type]

    def test_loads_model_lazily_on_first_use(self) -> None:
        loads: list[str] = []
        analysis = FakeAnalysis(faces=[])

        def loader(model_pack: str) -> FakeAnalysis:
            loads.append(model_pack)
            return analysis

        engine = ArcFaceEngine(loader=loader)
        assert loads == []

        engine.embed(_image())
        engine.embed(_image())

        assert loads == ["buffalo_l"]
