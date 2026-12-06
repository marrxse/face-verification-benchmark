from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from fvbench.datasets.cplfw import extract_cplfw, parse_cplfw_pairs

ROOT = Path("/data/cplfw/images")


def _pairs_text(genuine: list[tuple[str, str]], impostor: list[tuple[str, str]]) -> str:
    lines = []
    for label, block in (("1", genuine), ("0", impostor)):
        for first, second in block:
            lines += [f"{first} {label}", f"{second} {label}"]
    return "\r\n".join(lines) + "\r\n"  # the published file uses Windows line endings


def _people(prefix: str, count: int) -> list[tuple[str, str]]:
    return [(f"{prefix}{i}_1.jpg", f"{prefix}{i}_2.jpg") for i in range(count)]


class TestParseCplfwPairs:
    def test_genuine_then_impostor_blocks_map_to_ten_folds(self) -> None:
        text = _pairs_text(_people("G", 20), _people("I", 20))

        pairs = parse_cplfw_pairs(text, ROOT)

        assert len(pairs) == 40
        assert [p.genuine for p in pairs] == [True] * 20 + [False] * 20
        # block k of each class belongs to fold k: 2 pairs per class per fold here
        assert [p.fold for p in pairs[:4]] == [0, 0, 1, 1]
        assert [p.fold for p in pairs[20:24]] == [0, 0, 1, 1]
        assert pairs[0].image_a == ROOT / "G0_1.jpg"

    def test_rejects_a_pair_whose_two_lines_disagree(self) -> None:
        text = "a_1.jpg 1\nb_1.jpg 0\n" * 10

        with pytest.raises(ValueError, match="disagree"):
            parse_cplfw_pairs(text, ROOT)

    def test_rejects_an_odd_number_of_lines(self) -> None:
        with pytest.raises(ValueError, match="even"):
            parse_cplfw_pairs("a_1.jpg 1\n", ROOT)

    def test_rejects_malformed_lines(self) -> None:
        with pytest.raises(ValueError, match="line 2"):
            parse_cplfw_pairs("a_1.jpg 1\nb_1.jpg\n", ROOT)

    def test_rejects_classes_out_of_order_or_unbalanced(self) -> None:
        text = _pairs_text(_people("G", 10), _people("I", 20))

        with pytest.raises(ValueError, match="genuine pairs followed by"):
            parse_cplfw_pairs(text, ROOT)

    def test_rejects_class_sizes_not_divisible_into_folds(self) -> None:
        text = _pairs_text(_people("G", 15), _people("I", 15))

        with pytest.raises(ValueError, match="folds"):
            parse_cplfw_pairs(text, ROOT)


class TestExtractCplfw:
    def _archive(self, tmp_path: Path, names: list[str]) -> Path:
        archive = tmp_path / "cplfw.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            for name in names:
                zipped.writestr(name, b"data")
        return archive

    def test_extracts_only_images_and_the_pair_list(self, tmp_path: Path) -> None:
        archive = self._archive(
            tmp_path,
            [
                "cplfw/images/A_1.jpg",
                "cplfw/pairs_CPLFW.txt",
                "cplfw/align_arc.py",
                "cplfw/CP_landmarks/A_1_5loc_attri.txt",
            ],
        )
        out = tmp_path / "out"

        image_root = extract_cplfw(archive, out)

        assert image_root == out / "cplfw" / "images"
        assert (image_root / "A_1.jpg").read_bytes() == b"data"
        assert (out / "cplfw" / "pairs_CPLFW.txt").exists()
        assert not (out / "cplfw" / "align_arc.py").exists()
        assert not (out / "cplfw" / "CP_landmarks").exists()

    def test_repairs_utf8_names_stored_without_the_utf8_flag(self, tmp_path: Path) -> None:
        # Old zip tools wrote UTF-8 bytes without setting the UTF-8 flag. Python always
        # sets the flag for non-ASCII names, so write an ASCII placeholder of the same
        # byte length and patch the real bytes in afterwards.
        real = "cplfw/images/Barbora_Strycová_2.jpg".encode()
        placeholder = b"cplfw/images/Barbora_StrycovXX_2.jpg"
        archive = self._archive(tmp_path, [placeholder.decode()])
        archive.write_bytes(archive.read_bytes().replace(placeholder, real))

        image_root = extract_cplfw(archive, tmp_path / "out")

        assert (image_root / "Barbora_Strycová_2.jpg").exists()

    def test_refuses_entries_that_escape_the_destination(self, tmp_path: Path) -> None:
        archive = self._archive(tmp_path, ["cplfw/images/../../../evil.jpg"])

        with pytest.raises(ValueError, match="outside"):
            extract_cplfw(archive, tmp_path / "out")

    def test_keeps_names_that_carry_the_utf8_flag(self, tmp_path: Path) -> None:
        archive = self._archive(tmp_path, ["cplfw/images/José_1.jpg"])  # Python sets the flag

        image_root = extract_cplfw(archive, tmp_path / "out")

        assert (image_root / "José_1.jpg").exists()

    def test_keeps_legacy_names_that_are_not_utf8(self, tmp_path: Path) -> None:
        placeholder = b"cplfw/images/JosX_1.jpg"
        archive = self._archive(tmp_path, [placeholder.decode()])
        archive.write_bytes(
            archive.read_bytes().replace(placeholder, b"cplfw/images/Jos\x82_1.jpg")
        )

        image_root = extract_cplfw(archive, tmp_path / "out")

        assert (image_root / "José_1.jpg").exists()  # read as the cp437 it claims to be


def test_blank_lines_in_the_pair_list_are_ignored() -> None:
    text = _pairs_text(_people("G", 10), _people("I", 10)) + "\n\n"

    assert len(parse_cplfw_pairs(text, ROOT)) == 20
