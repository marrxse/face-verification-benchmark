"""Cross-Pose LFW (CPLFW): LFW's people photographed with large head-pose differences.

CPLFW (Zheng and Deng, BUPT, 2018) keeps LFW's identities, its 10-fold
protocol and its 3000 genuine + 3000 impostor pairs, but chooses genuine pairs
with a large pose difference and impostor pairs of the same gender and race.
That makes it the head-pose counterpart of Experiment 1: the same code, the
same people, harder pairs.

The archive is shared by the authors through Google Drive and Baidu Pan from
http://www.whdeng.cn/CPLFW/index.html. It cannot be fetched reliably without a
browser, so it is downloaded by hand, then verified here by SHA-256 and
extracted. Only the photos and the pair list are extracted; the archive's
alignment script is never run.

``pairs_CPLFW.txt`` lists one photo and its label (1 genuine, 0 impostor) per
line; consecutive lines form a pair. All genuine pairs come first, then all
impostor pairs, each class in fold order, which was checked against LFW's own
fold identities.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from fvbench.datasets.download import ChecksumError, _sha256
from fvbench.datasets.lfw import Pair

__all__ = [
    "ARCHIVE_NAME",
    "ARCHIVE_SHA256",
    "DOWNLOAD_PAGE",
    "extract_cplfw",
    "parse_cplfw_pairs",
    "prepare_cplfw",
]

DOWNLOAD_PAGE = "http://www.whdeng.cn/CPLFW/index.html"
ARCHIVE_NAME = "cplfw.zip"
ARCHIVE_SHA256 = "89999ca0afefbf1802c9be676900331f9c2f855015c95f444101090af09f0429"
PAIRS_NAME = "pairs_CPLFW.txt"
FOLDS = 10
_FIELDS = 2
_UTF8_FLAG = 0x800
_GENUINE, _IMPOSTOR = "1", "0"


def parse_cplfw_pairs(text: str, image_root: Path) -> list[Pair]:
    """Parse ``pairs_CPLFW.txt`` into pairs with their LFW-style folds, in file order.

    Raises:
        ValueError: If lines are malformed, a pair's two lines disagree, or the
            classes are not two equal blocks that split into 10 folds.
    """
    entries = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != _FIELDS or fields[1] not in (_GENUINE, _IMPOSTOR):
            raise ValueError(f"line {number}: expected '<photo> <0 or 1>', got {line!r}")
        entries.append((fields[0], fields[1]))
    if len(entries) % 2:
        raise ValueError(f"need an even number of photo lines, got {len(entries)}")

    labels = []
    for index in range(0, len(entries), 2):
        (_, first), (_, second) = entries[index], entries[index + 1]
        if first != second:
            raise ValueError(f"lines {index + 1} and {index + 2} disagree on the label")
        labels.append(first)
    half = len(labels) // 2
    if labels != [_GENUINE] * half + [_IMPOSTOR] * (len(labels) - half):
        raise ValueError("expected all genuine pairs followed by as many impostor pairs")
    if half % FOLDS:
        raise ValueError(f"{half} pairs per class do not split into {FOLDS} folds")

    per_fold = half // FOLDS
    return [
        Pair(
            image_root / entries[2 * index][0],
            image_root / entries[2 * index + 1][0],
            genuine=label == _GENUINE,
            fold=(index % half) // per_fold,
        )
        for index, label in enumerate(labels)
    ]


def _member_name(info: zipfile.ZipInfo) -> str:
    """The entry's name, repairing UTF-8 names stored without the UTF-8 flag."""
    if info.flag_bits & _UTF8_FLAG:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("utf-8")
    except UnicodeError:
        return info.filename


def extract_cplfw(archive: Path, destination: Path) -> Path:
    """Extract the photos and the pair list; return the directory of photos.

    Raises:
        ValueError: If an entry would land outside ``destination``.
    """
    base = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            name = _member_name(info)
            wanted = name == f"cplfw/{PAIRS_NAME}" or (
                name.startswith("cplfw/images/") and name.endswith(".jpg")
            )
            if not wanted:
                continue
            target = (base / name).resolve()
            if not target.is_relative_to(base):
                raise ValueError(f"archive entry {name!r} points outside {destination}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zipped.read(info))
    return destination / "cplfw" / "images"


def prepare_cplfw(data_dir: Path) -> list[Pair]:  # pragma: no cover - needs the 264 MB archive
    """Verify and extract a hand-downloaded ``cplfw.zip`` once; return the 6000 pairs.

    Raises:
        FileNotFoundError: If neither the extracted data nor the archive is there.
        ChecksumError: If the archive is not the published one.
    """
    pairs_file = data_dir / "cplfw" / PAIRS_NAME
    marker = data_dir / ".cplfw-extracted"  # written last, so a partial extraction is redone
    if not marker.exists():
        archive = data_dir / ARCHIVE_NAME
        if not archive.exists():
            raise FileNotFoundError(
                f"download {ARCHIVE_NAME} from {DOWNLOAD_PAGE} into {data_dir} first"
            )
        actual = _sha256(archive)
        if actual != ARCHIVE_SHA256:
            raise ChecksumError(f"{ARCHIVE_NAME}: expected sha256 {ARCHIVE_SHA256}, got {actual}")
        extract_cplfw(archive, data_dir)
        marker.touch()
    return parse_cplfw_pairs(pairs_file.read_text(encoding="utf-8"), data_dir / "cplfw" / "images")
