"""Create engines by name, so experiments can run on any of them from the command line."""

from __future__ import annotations

from fvbench.engines.base import FaceEngine
from fvbench.engines.insightface_engine import ArcFaceEngine
from fvbench.engines.opencv_engine import SFaceEngine

__all__ = ["ENGINE_NAMES", "create_engine", "engine_label"]

_LABELS = {
    "insightface-buffalo_l": "ArcFace (buffalo_l)",
    "opencv-sface": "SFace (OpenCV)",
}
ENGINE_NAMES = tuple(_LABELS)


def create_engine(name: str) -> FaceEngine:
    """A ready-to-use engine; its models load on first use.

    Raises:
        ValueError: If ``name`` is not one of :data:`ENGINE_NAMES`.
    """
    if name == "insightface-buffalo_l":
        return ArcFaceEngine("buffalo_l")
    if name == "opencv-sface":
        return SFaceEngine()
    raise ValueError(f"unknown engine {name!r}; choose from {', '.join(ENGINE_NAMES)}")


def engine_label(name: str) -> str:
    """Human-readable engine name for plot titles and tables."""
    return _LABELS.get(name, name)
