from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fvbench.datasets.download import ChecksumError, RemoteFile, download, extract_tar
from fvbench.datasets.images import load_rgb
from fvbench.datasets.lfw import Pair, parse_pairs

ROOT = Path("/data/lfw")

# Two folds with one genuine and one impostor pair each, tab-separated like pairs.txt.
PAIRS_TEXT = (
    "2\t1\n"
    "Abel_Pacheco\t1\t4\n"
    "Abdel_Madi_Shabneh\t1\tDean_Barker\t1\n"
    "Zico\t2\t3\n"
    "Ann_Veneman\t10\tBill_Gates\t2\n"
)


# ------------------------------------------------------------------ pairs


class TestParsePairs:
    def test_reads_genuine_and_impostor_pairs_with_folds(self) -> None:
        pairs = parse_pairs(PAIRS_TEXT, ROOT)

        assert pairs == [
            Pair(
                ROOT / "Abel_Pacheco/Abel_Pacheco_0001.jpg",
                ROOT / "Abel_Pacheco/Abel_Pacheco_0004.jpg",
                genuine=True,
                fold=0,
            ),
            Pair(
                ROOT / "Abdel_Madi_Shabneh/Abdel_Madi_Shabneh_0001.jpg",
                ROOT / "Dean_Barker/Dean_Barker_0001.jpg",
                genuine=False,
                fold=0,
            ),
            Pair(ROOT / "Zico/Zico_0002.jpg", ROOT / "Zico/Zico_0003.jpg", genuine=True, fold=1),
            Pair(
                ROOT / "Ann_Veneman/Ann_Veneman_0010.jpg",
                ROOT / "Bill_Gates/Bill_Gates_0002.jpg",
                genuine=False,
                fold=1,
            ),
        ]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("", "header"),
            ("two\t1\n", "header"),
            ("1\t2\nA\t1\t2\nB\t1\tC\t1\n", "expected 4 pair lines"),
            ("1\t1\nA\t1\nB\t1\tC\t1\n", "line 2"),
            ("1\t1\nA\t1\t2\nB\t1\tC\n", "line 3"),
        ],
    )
    def test_rejects_malformed_files(self, text: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_pairs(text, ROOT)


# --------------------------------------------------------------- download


def _remote_for(path: Path) -> RemoteFile:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return RemoteFile(filename="payload.bin", url=path.as_uri(), sha256=digest)


class TestDownload:
    def test_downloads_and_verifies_file(self, tmp_path: Path) -> None:
        source = tmp_path / "source.bin"
        source.write_bytes(b"face data")

        target = download(_remote_for(source), tmp_path / "cache")

        assert target.read_bytes() == b"face data"

    def test_skips_download_when_valid_copy_exists(self, tmp_path: Path) -> None:
        source = tmp_path / "source.bin"
        source.write_bytes(b"face data")
        remote = _remote_for(source)
        download(remote, tmp_path / "cache")
        source.unlink()  # a second network fetch would now fail

        assert download(remote, tmp_path / "cache").read_bytes() == b"face data"

    def test_rejects_checksum_mismatch_and_leaves_no_file(self, tmp_path: Path) -> None:
        source = tmp_path / "source.bin"
        source.write_bytes(b"tampered")
        remote = RemoteFile(filename="payload.bin", url=source.as_uri(), sha256="0" * 64)

        with pytest.raises(ChecksumError, match="payload.bin"):
            download(remote, tmp_path / "cache")

        assert not (tmp_path / "cache" / "payload.bin").exists()

    def test_refuses_non_https_remote_urls(self, tmp_path: Path) -> None:
        remote = RemoteFile(filename="x", url="http://example.com/x", sha256="0" * 64)

        with pytest.raises(ValueError, match="only https"):
            download(remote, tmp_path)


def _tar_with(tmp_path: Path, member_name: str) -> Path:
    archive = tmp_path / "archive.tgz"
    payload = b"jpeg bytes"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return archive


class TestExtractTar:
    def test_extracts_members(self, tmp_path: Path) -> None:
        archive = _tar_with(tmp_path, "lfw/Zico/Zico_0001.jpg")

        extract_tar(archive, tmp_path / "out")

        assert (tmp_path / "out/lfw/Zico/Zico_0001.jpg").read_bytes() == b"jpeg bytes"

    def test_blocks_path_traversal(self, tmp_path: Path) -> None:
        archive = _tar_with(tmp_path, "../escape.txt")

        with pytest.raises(tarfile.TarError):
            extract_tar(archive, tmp_path / "out")

        assert not (tmp_path / "escape.txt").exists()


# ----------------------------------------------------------------- images


class TestLoadRgb:
    def test_returns_rgb_uint8_even_for_greyscale_files(self, tmp_path: Path) -> None:
        path = tmp_path / "grey.png"
        Image.new("L", (4, 3), color=128).save(path)

        image = load_rgb(path)

        assert image.shape == (3, 4, 3)
        assert image.dtype == np.uint8
        assert image[0, 0].tolist() == [128, 128, 128]
