"""Controlled image defects for robustness experiments.

Each function takes an ``(h, w, 3)`` uint8 RGB image and returns a new image
of the same shape; inputs are never modified. The defects model what cameras
in the field actually produce:

* **rotation** - a tilted camera or head, in the image plane only. Turning the
  head away from the camera (yaw, pitch) cannot be synthesised from a single
  photo and is tested with profile-face datasets instead.
* **resolution** - a distant or low-resolution camera: the image is shrunk and
  enlarged back, so detail is lost while the detector sees the usual size.
* **overexposure** - backlight, sun or a bright window: brightness is scaled and clipped.
* **noise** - a cheap sensor in low light: additive Gaussian noise.
* **jpeg** - a narrow video channel: lossy compression at low quality.
* **motion blur** - a subject walking past: horizontal box blur.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np
from PIL import Image

from fvbench.engines.base import RgbImage

__all__ = [
    "Degradation",
    "downscale",
    "gaussian_noise",
    "jpeg",
    "motion_blur",
    "overexpose",
    "rotate",
    "standard_conditions",
]

Transform = Callable[[RgbImage, int], RgbImage]

_MAX_PIXEL = 255
_MAX_JPEG_QUALITY = 95
_MIN_BLUR = 3  # a blur needs a centred, odd-length kernel


def _copy(image: RgbImage) -> RgbImage:
    duplicate: RgbImage = image.copy()
    return duplicate


def _from_pil(picture: Image.Image) -> RgbImage:
    array: RgbImage = np.asarray(picture, dtype=np.uint8)
    return array


def _to_uint8(values: np.typing.NDArray[np.floating]) -> RgbImage:
    return np.clip(np.rint(values), 0, _MAX_PIXEL).astype(np.uint8)


def rotate(image: RgbImage, degrees: float) -> RgbImage:
    """Rotate counter-clockwise about the centre; corners are filled with black."""
    if degrees == 0:
        return _copy(image)
    rotated = Image.fromarray(image).rotate(degrees, resample=Image.Resampling.BILINEAR)
    return _from_pil(rotated)


def downscale(image: RgbImage, factor: float) -> RgbImage:
    """Shrink to ``factor`` of the size and enlarge back with bicubic interpolation.

    Raises:
        ValueError: If ``factor`` is not in (0, 1].
    """
    if not 0 < factor <= 1:
        raise ValueError(f"factor must be in (0, 1], got {factor}")
    if factor == 1:
        return _copy(image)
    height, width = image.shape[:2]
    small = (max(1, round(width * factor)), max(1, round(height * factor)))
    picture = Image.fromarray(image)
    restored = picture.resize(small, Image.Resampling.BICUBIC).resize(
        (width, height), Image.Resampling.BICUBIC
    )
    return _from_pil(restored)


def overexpose(image: RgbImage, gain: float) -> RgbImage:
    """Multiply brightness by ``gain`` and clip highlights at white.

    Raises:
        ValueError: If ``gain`` is not positive.
    """
    if gain <= 0:
        raise ValueError(f"gain must be positive, got {gain}")
    return _to_uint8(image.astype(np.float64) * gain)


def gaussian_noise(image: RgbImage, sigma: float, *, seed: int) -> RgbImage:
    """Add zero-mean Gaussian noise with standard deviation ``sigma`` (in pixel levels).

    Raises:
        ValueError: If ``sigma`` is negative.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    noise = np.random.default_rng(seed).normal(0.0, sigma, size=image.shape)
    return _to_uint8(image.astype(np.float64) + noise)


def jpeg(image: RgbImage, quality: int) -> RgbImage:
    """Round-trip through JPEG at the given quality (1 = worst, 95 = best).

    Raises:
        ValueError: If ``quality`` is outside [1, 95].
    """
    if not 1 <= quality <= _MAX_JPEG_QUALITY:
        raise ValueError(f"quality must be within [1, {_MAX_JPEG_QUALITY}], got {quality}")
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        return _from_pil(decoded.convert("RGB"))


def motion_blur(image: RgbImage, length: int) -> RgbImage:
    """Horizontal box blur over ``length`` pixels, edges padded by replication.

    Raises:
        ValueError: If ``length`` is not an odd number of at least 3.
    """
    if length < _MIN_BLUR or length % 2 == 0:
        raise ValueError(f"length must be an odd number >= 3, got {length}")
    half = length // 2
    padded = np.pad(image.astype(np.float64), ((0, 0), (half, half), (0, 0)), mode="edge")
    cumulative = np.cumsum(np.pad(padded, ((0, 0), (1, 0), (0, 0))), axis=1)
    window_sums = cumulative[:, length:] - cumulative[:, :-length]
    return _to_uint8(window_sums / length)


@dataclass(frozen=True)
class Degradation:
    """One experimental condition: a defect family at a given strength."""

    family: str
    level: float
    label: str
    transform: Transform

    def apply(self, image: RgbImage, *, seed: int) -> RgbImage:
        """Apply the defect; ``seed`` drives any randomness, so results are reproducible."""
        return self.transform(image, seed)


def _ignoring_seed(defect: Callable[[RgbImage], RgbImage]) -> Transform:
    def transform(image: RgbImage, seed: int) -> RgbImage:
        del seed  # deterministic defect
        return defect(image)

    return transform


def _noise(sigma: float) -> Transform:
    def transform(image: RgbImage, seed: int) -> RgbImage:
        return gaussian_noise(image, sigma, seed=seed)

    return transform


def standard_conditions() -> tuple[Degradation, ...]:
    """The clean baseline and 16 defect conditions used in Experiment 3."""
    conditions = [Degradation("baseline", 0, "baseline", _ignoring_seed(_copy))]
    conditions += [
        Degradation(
            "rotation", d, f"rotation {d:g} deg", _ignoring_seed(partial(rotate, degrees=d))
        )
        for d in (10.0, 20.0, 30.0)
    ]
    conditions += [
        Degradation(
            "resolution", f, f"resolution {f:.0%}", _ignoring_seed(partial(downscale, factor=f))
        )
        for f in (0.75, 0.5, 0.25)
    ]
    conditions += [
        Degradation(
            "overexposure", g, f"overexposure x{g:g}", _ignoring_seed(partial(overexpose, gain=g))
        )
        for g in (1.3, 1.6, 2.0)
    ]
    conditions += [
        Degradation("noise", sigma, f"noise sigma {sigma:g}", _noise(sigma))
        for sigma in (10.0, 25.0)
    ]
    conditions += [
        Degradation("jpeg", q, f"jpeg q{q}", _ignoring_seed(partial(jpeg, quality=q)))
        for q in (30, 10)
    ]
    conditions += [
        Degradation(
            "motion blur", n, f"motion blur {n}px", _ignoring_seed(partial(motion_blur, length=n))
        )
        for n in (5, 9, 15)
    ]
    return tuple(conditions)
