"""Image loading shared by all datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fvbench.engines.base import RgbImage

__all__ = ["load_rgb"]


def load_rgb(path: Path) -> RgbImage:
    """Read an image file as an ``(h, w, 3)`` uint8 RGB array, whatever its mode."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
