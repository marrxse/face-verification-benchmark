"""Create engines by name, so experiments can run on any of them from the command line."""

from __future__ import annotations

from collections.abc import Callable

from fvbench.engines.base import FaceEngine
from fvbench.engines.insightface_engine import ArcFaceEngine
from fvbench.engines.opencv_engine import SFaceEngine

__all__ = ["DEFAULT_ENGINE", "ENGINE_NAMES", "create_engine", "engine_label"]

# name -> (factory, label); adding an engine means adding one line here.
_ENGINES: dict[str, tuple[Callable[[], FaceEngine], str]] = {
    "insightface-buffalo_l": (lambda: ArcFaceEngine("buffalo_l"), "ArcFace (buffalo_l)"),
    "opencv-sface": (SFaceEngine, "SFace (OpenCV)"),
}
ENGINE_NAMES = tuple(_ENGINES)
DEFAULT_ENGINE = "insightface-buffalo_l"


def create_engine(name: str) -> FaceEngine:
    """A ready-to-use engine; its models load on first use.

    Raises:
        ValueError: If ``name`` is not one of :data:`ENGINE_NAMES`.
    """
    if name not in _ENGINES:
        raise ValueError(f"unknown engine {name!r}; choose from {', '.join(ENGINE_NAMES)}")
    factory, _ = _ENGINES[name]
    return factory()


def engine_label(name: str) -> str:
    """Human-readable engine name for plot titles and tables."""
    return _ENGINES[name][1] if name in _ENGINES else name
