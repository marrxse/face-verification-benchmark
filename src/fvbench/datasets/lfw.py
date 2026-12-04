"""Labeled Faces in the Wild (LFW): the standard 6000-pair verification protocol.

LFW (Huang et al., 2007) has 13,233 photos of 5,749 people collected from the
web. The "View 2" protocol in ``pairs.txt`` defines 10 folds of 300 genuine and
300 impostor pairs. Images are downloaded from the scikit-learn mirror with
published SHA-256 checksums and are never stored in this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from fvbench.datasets.download import RemoteFile, download, extract_tar

__all__ = ["ARCHIVE", "PAIRS", "Pair", "parse_pairs", "prepare_lfw"]

ARCHIVE = RemoteFile(
    filename="lfw.tgz",
    url="https://ndownloader.figshare.com/files/5976018",
    sha256="055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0",
)
PAIRS = RemoteFile(
    filename="pairs.txt",
    url="https://ndownloader.figshare.com/files/5976006",
    sha256="ea42330c62c92989f9d7c03237ed5d591365e89b3e649747777b70e692dc1592",
)

_GENUINE_FIELDS = 3
_IMPOSTOR_FIELDS = 4
_HEADER_FIELDS = 2


@dataclass(frozen=True)
class Pair:
    """Two photos to compare, the ground truth and the protocol fold."""

    image_a: Path
    image_b: Path
    genuine: bool
    fold: int


def _image_path(root: Path, person: str, number: str) -> Path:
    return root / person / f"{person}_{int(number):04d}.jpg"


def _parse_line(fields: list[str], root: Path, fold: int, genuine: bool) -> Pair:
    if genuine:
        person, first, second = fields
        return Pair(_image_path(root, person, first), _image_path(root, person, second), True, fold)
    person_a, number_a, person_b, number_b = fields
    return Pair(
        _image_path(root, person_a, number_a), _image_path(root, person_b, number_b), False, fold
    )


def parse_pairs(text: str, image_root: Path) -> list[Pair]:
    """Parse an LFW ``pairs.txt`` into pairs, in file order.

    The header gives ``folds`` and ``n``; each fold then lists ``n`` genuine
    lines (``name i j``) followed by ``n`` impostor lines (``name1 i name2 j``).

    Raises:
        ValueError: If the header or any line does not follow this format.
    """
    lines = text.strip().splitlines()
    header = lines[0].split() if lines else []
    if len(header) != _HEADER_FIELDS or not all(field.isdigit() for field in header):
        raise ValueError(f"pairs file header must be '<folds> <pairs per class>', got {header}")
    folds, per_class = (int(field) for field in header)
    body = lines[1:]
    expected = folds * per_class * 2
    if len(body) != expected:
        raise ValueError(f"expected {expected} pair lines, got {len(body)}")

    pairs = []
    for index, line in enumerate(body):
        fold, position = divmod(index, 2 * per_class)
        genuine = position < per_class
        fields = line.split()
        if len(fields) != (_GENUINE_FIELDS if genuine else _IMPOSTOR_FIELDS):
            kind = "genuine" if genuine else "impostor"
            raise ValueError(f"line {index + 2}: malformed {kind} pair: {line!r}")
        pairs.append(_parse_line(fields, image_root, fold, genuine))
    return pairs


def prepare_lfw(data_dir: Path) -> list[Pair]:  # pragma: no cover - network and 180 MB download
    """Download, verify and extract LFW into ``data_dir``; return the 6000 View 2 pairs."""
    archive = download(ARCHIVE, data_dir)
    pairs_file = download(PAIRS, data_dir)
    image_root = data_dir / "lfw"
    marker = data_dir / ".lfw-extracted"  # written last, so a partial extraction is redone
    if not marker.exists():
        extract_tar(archive, data_dir)
        marker.touch()
    return parse_pairs(pairs_file.read_text(encoding="utf-8"), image_root)
