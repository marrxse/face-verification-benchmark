"""Checksum-verified downloads and safe archive extraction."""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = ["ChecksumError", "RemoteFile", "download", "extract_tar"]

_CHUNK_BYTES = 1 << 20
_ALLOWED_SCHEMES = ("https://", "file://")
_TIMEOUT_SECONDS = 60


class ChecksumError(ValueError):
    """A downloaded file does not match its published SHA-256 digest."""


@dataclass(frozen=True)
class RemoteFile:
    """A file published at ``url`` with a known SHA-256 digest."""

    filename: str
    url: str
    sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(remote: RemoteFile, directory: Path) -> Path:
    """Fetch ``remote`` into ``directory`` unless a verified copy is already there.

    The file is written to a temporary name and only moved into place after its
    checksum matches, so an interrupted or tampered download never looks valid.

    Returns:
        Path of the verified local file.

    Raises:
        ValueError: If the URL is not HTTPS (``file://`` is allowed for local mirrors).
        ChecksumError: If the downloaded bytes do not match ``remote.sha256``.
    """
    if not remote.url.startswith(_ALLOWED_SCHEMES):
        raise ValueError(f"only https (or file:// for local mirrors) is allowed: {remote.url}")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / remote.filename
    if target.exists() and _sha256(target) == remote.sha256:
        return target

    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        # The URL scheme was checked above, so S310 (arbitrary scheme) does not apply.
        response = urllib.request.urlopen(remote.url, timeout=_TIMEOUT_SECONDS)  # noqa: S310
        with response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, _CHUNK_BYTES)
        actual = _sha256(partial)
        if actual != remote.sha256:
            raise ChecksumError(f"{remote.filename}: expected sha256 {remote.sha256}, got {actual}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target


def extract_tar(archive: Path, destination: Path) -> None:
    """Extract ``archive`` with the stdlib ``data`` filter.

    The filter rejects absolute paths, ``..`` components, links that escape the
    destination and device files, so a malicious archive cannot write outside
    ``destination``.

    Raises:
        tarfile.TarError: If the archive contains an unsafe member.
        RuntimeError: If this Python lacks extraction filters (before 3.10.12 / 3.11.4).
    """
    if not hasattr(tarfile, "data_filter"):  # pragma: no cover - depends on the interpreter
        raise RuntimeError("safe tar extraction needs Python 3.10.12+, 3.11.4+ or 3.12+")
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter="data")
