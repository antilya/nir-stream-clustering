from http.client import HTTPException
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from .data import _WCEP_DATASET_FILES, _WCEP_RELEASE, _file_sha256


def _check_checksum(path: Path, expected: str) -> None:
    actual = _file_sha256(path)
    if actual != expected:
        raise ValueError(f"checksum mismatch for {path}: expected {expected}, got {actual}")


def _download(url: str, archive: Path) -> None:
    try:
        with urlopen(url, timeout=60) as source, archive.open("wb") as destination:
            copyfileobj(source, destination, length=1024 * 1024)
    except (HTTPException, OSError) as error:
        raise OSError(f"could not download {url}: {error}") from error


def _extract(archive: Path, staging_dir: Path, missing: dict[Path, str]) -> None:
    try:
        with ZipFile(archive) as bundle:
            for output, expected in missing.items():
                staged = staging_dir / output.name
                with bundle.open(output.name) as source, staged.open("wb") as destination:
                    copyfileobj(source, destination, length=1024 * 1024)
                _check_checksum(staged, expected)
    except (BadZipFile, KeyError) as error:
        raise ValueError(f"invalid WCEP archive: {archive.name}") from error

    for output, expected in missing.items():
        try:
            output.hardlink_to(staging_dir / output.name)
        except FileExistsError:
            _check_checksum(output, expected)


def prepare_datasets(data_dir: str | Path) -> dict[str, Path]:
    """Prepare the verified WCEP inputs from one release archive."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    outputs = {name: data_dir / files.data_file for name, files in _WCEP_DATASET_FILES.items()}
    missing = {}
    for files in _WCEP_DATASET_FILES.values():
        for name, checksum in (
            (files.data_file, files.data_sha256),
            (files.embeddings, files.embeddings_sha256),
        ):
            path = data_dir / name
            if path.exists() or path.is_symlink():
                _check_checksum(path, checksum)
            else:
                missing[path] = checksum

    if missing:
        url = _WCEP_RELEASE["url"]
        archive = data_dir / Path(urlsplit(url).path).name
        with TemporaryDirectory(dir=data_dir) as temporary:
            staging_dir = Path(temporary)
            if not archive.exists() and not archive.is_symlink():
                archive = staging_dir / archive.name
                _download(url, archive)
            _check_checksum(archive, _WCEP_RELEASE["sha256"])
            _extract(archive, staging_dir, missing)

    return outputs
