"""Why does SFace break on tilted faces? Detector landmarks versus the recogniser.

Experiment 3 found that a 30 degree in-plane tilt raises SFace's EER from
0.80 % to 8.27 %, while ArcFace is unaffected. Both pipelines align the face by
five landmarks before embedding, so the tilt should cancel out. This script
separates the two possible causes on a random sample of LFW photos:

* **detector**: embed the tilted photo aligned by YuNet's own landmarks;
* **oracle**: embed the same tilted photo aligned by the clean photo's
  landmarks rotated with the exact same transform.

If the oracle embedding stays close to the clean one, the recogniser copes
with the tilt and the loss comes from the landmarks. Writes
``results/engine_comparison/sface_rotation_diagnostic.json``. Run from the
repository root:

    python experiments/sface_rotation_diagnostic.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from fvbench.datasets.download import download
from fvbench.datasets.images import load_rgb
from fvbench.degradations import rotate
from fvbench.engines.base import select_central_face
from fvbench.engines.opencv_engine import DEFAULT_MODEL_DIR, DETECTION_THRESHOLD, SFACE, YUNET

ANGLES = (10.0, 20.0, 30.0)
SAMPLE = 300
LANDMARKS = slice(4, 14)  # five (x, y) points after the x, y, w, h box


def _central(faces: npt.NDArray[Any] | None, shape: tuple[int, ...]) -> npt.NDArray[Any] | None:
    if faces is None or len(faces) == 0:
        return None
    boxes = np.hstack([faces[:, :2], faces[:, :2] + faces[:, 2:4]]).astype(np.float64)
    chosen: npt.NDArray[Any] = faces[select_central_face(boxes, shape)]
    return chosen


def rotate_landmarks(face: npt.NDArray[Any], degrees: float, shape: tuple[int, ...]) -> Any:
    """The face row with its landmarks turned as ``fvbench.degradations.rotate`` turns pixels.

    PIL rotates counter-clockwise about the image centre; with the y axis
    pointing down that maps (x, y) to (x cos + y sin, -x sin + y cos).
    """
    height, width = shape[:2]
    centre = np.array([width / 2, height / 2])
    theta = np.deg2rad(degrees)
    turn = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    points = face[LANDMARKS].reshape(5, 2) - centre
    moved = face.copy()
    moved[LANDMARKS] = (points @ turn.T + centre).ravel()
    return moved


def main() -> None:
    """Compare detector-aligned and oracle-aligned SFace embeddings of tilted photos."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data/lfw"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    detector = cv2.FaceDetectorYN.create(
        str(download(YUNET, DEFAULT_MODEL_DIR)), "", (320, 320), DETECTION_THRESHOLD
    )
    recognizer = cv2.FaceRecognizerSF.create(str(download(SFACE, DEFAULT_MODEL_DIR)), "")

    def detect(bgr: npt.NDArray[np.uint8]) -> npt.NDArray[Any] | None:
        detector.setInputSize((bgr.shape[1], bgr.shape[0]))
        return _central(detector.detect(bgr)[1], bgr.shape)

    def embed(bgr: npt.NDArray[np.uint8], face: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
        vector = np.asarray(recognizer.feature(recognizer.alignCrop(bgr, face)), dtype=np.float64)
        unit: npt.NDArray[np.float64] = vector.ravel() / np.linalg.norm(vector)
        return unit

    images = sorted((args.data_dir / "lfw").glob("*/*.jpg"))
    rng = np.random.default_rng(args.seed)
    sample = [images[i] for i in rng.choice(len(images), size=SAMPLE, replace=False)]
    rows: dict[float, dict[str, list[float]]] = {
        a: {"detector": [], "oracle": [], "error": []} for a in ANGLES
    }
    lost = dict.fromkeys(ANGLES, 0)
    for path in sample:
        rgb = load_rgb(path)
        clean = np.ascontiguousarray(rgb[..., ::-1])
        face = detect(clean)
        if face is None:
            continue
        reference = embed(clean, face)
        for angle in ANGLES:
            tilted = np.ascontiguousarray(rotate(rgb, angle)[..., ::-1])
            found = detect(tilted)
            if found is None:
                lost[angle] += 1
                continue
            oracle = rotate_landmarks(face, angle, rgb.shape)
            rows[angle]["detector"].append(float(reference @ embed(tilted, found)))
            rows[angle]["oracle"].append(float(reference @ embed(tilted, oracle)))
            gap = np.hypot(*(found[LANDMARKS] - oracle[LANDMARKS]).reshape(5, 2).T)
            rows[angle]["error"].append(float(gap.mean()))

    summary = {
        "engine": "opencv-sface",
        "sample": SAMPLE,
        "seed": args.seed,
        "angles": [
            {
                "degrees": angle,
                "photos": len(rows[angle]["detector"]),
                "tilted_photos_without_face": lost[angle],
                "mean_cosine_to_clean_detector_landmarks": float(np.mean(rows[angle]["detector"])),
                "mean_cosine_to_clean_oracle_landmarks": float(np.mean(rows[angle]["oracle"])),
                "mean_landmark_error_px": float(np.mean(rows[angle]["error"])),
            }
            for angle in ANGLES
        ],
    }
    out = Path("results/engine_comparison/sface_rotation_diagnostic.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["angles"], indent=2))


if __name__ == "__main__":
    main()
