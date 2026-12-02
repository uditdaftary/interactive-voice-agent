"""The pinned manifest of built-in downloads, plus where each file lives on disk.

Every path here is relative to the repository root. No setting names a root yet, so the root is the
current working directory: run the app and `python -m voice_agent.builtin` from the repository root.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

Backend = Literal["cuda", "cpu"]
BACKENDS: tuple[Backend, ...] = ("cuda", "cpu")
DEFAULT_MODEL = "qwen3.5-4b"

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class ManifestError(ValueError):
    """The packaged manifest is malformed. This is a packaging bug, not a user error."""


@dataclass(frozen=True)
class FileEntry:
    name: str
    urls: tuple[str, ...]  # tried in order; a mirror is prepended here later
    size: int
    sha256: str


@dataclass(frozen=True)
class LlamaCpp:
    build: str
    backends: Mapping[Backend, tuple[FileEntry, ...]]


@dataclass(frozen=True)
class Model:
    id: str
    file: FileEntry
    license: str
    credit: str
    server_args: Mapping[str, tuple[str, ...]]  # "gpu" and "cpu" variants


@dataclass(frozen=True)
class Manifest:
    llama_cpp: LlamaCpp
    models: Mapping[str, Model]


def _file_entry(raw: Mapping[str, Any]) -> FileEntry:
    name, urls, size, sha256 = raw["name"], raw["urls"], raw["size"], raw["sha256"]
    # The name becomes a path under the download folders, so it must be a bare file name.
    if not isinstance(name, str) or not name or name != Path(name).name or "\\" in name or "/" in name:
        raise ManifestError(f"bad file name {name!r}")
    if not isinstance(urls, list) or not urls:
        raise ManifestError(f"{name}: needs at least one url")
    for url in urls:
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.netloc:
            raise ManifestError(f"{name}: url must be https: {url!r}")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ManifestError(f"{name}: size must be a positive integer")
    if not isinstance(sha256, str) or not _SHA256_PATTERN.fullmatch(sha256):
        raise ManifestError(f"{name}: sha256 must be 64 lowercase hex digits")
    return FileEntry(name=name, urls=tuple(urls), size=size, sha256=sha256)


def _model(model_id: str, raw: Mapping[str, Any]) -> Model:
    args = raw["server_args"]
    if set(args) != {"gpu", "cpu"} or not all(isinstance(a, str) for v in args.values() for a in v):
        raise ManifestError(f"{model_id}: server_args needs string lists for gpu and cpu")
    return Model(
        id=model_id,
        file=_file_entry(raw["file"]),
        license=str(raw["license"]),
        credit=str(raw["credit"]),
        server_args={key: tuple(value) for key, value in args.items()},
    )


@functools.cache
def load_manifest() -> Manifest:
    text = resources.files("voice_agent.builtin").joinpath("manifest.json").read_text(encoding="utf-8")
    raw = json.loads(text)
    try:
        backends = {name: tuple(_file_entry(f) for f in raw["llama_cpp"]["backends"][name]) for name in BACKENDS}
        models = {model_id: _model(model_id, entry) for model_id, entry in raw["models"].items()}
        return Manifest(llama_cpp=LlamaCpp(build=raw["llama_cpp"]["build"], backends=backends), models=models)
    except (KeyError, TypeError) as exc:
        raise ManifestError(f"manifest.json is missing or has a wrong field: {exc!r}") from exc


def repo_root() -> Path:
    return Path.cwd()


def downloads_dir(root: Path | None = None) -> Path:
    """Where the llama.cpp zips are kept, so an unpacked server can be rebuilt without downloading again."""
    return (root or repo_root()) / "models" / "llm" / "_downloads"


def model_path(model_id: str, root: Path | None = None, manifest: Manifest | None = None) -> Path:
    return (root or repo_root()) / "models" / "llm" / (manifest or load_manifest()).models[model_id].file.name


def server_dir(backend: Backend, root: Path | None = None, manifest: Manifest | None = None) -> Path:
    build = (manifest or load_manifest()).llama_cpp.build
    return (root or repo_root()) / "vendor" / "llama.cpp" / (build if backend == "cuda" else f"{build}-cpu")


def server_exe(backend: Backend, root: Path | None = None, manifest: Manifest | None = None) -> Path:
    return server_dir(backend, root, manifest) / ("llama-server.exe" if os.name == "nt" else "llama-server")


def unpacked_marker(directory: Path, archive: FileEntry) -> Path:
    """Written after one zip is fully unpacked into `directory`; it holds that zip's sha256."""
    return directory / f"{archive.name}.unpacked"


def server_ready(backend: Backend, root: Path | None = None, manifest: Manifest | None = None) -> bool:
    """True only when every zip of the backend finished unpacking and the executable is there.

    The executable alone proves nothing: a crash part way through unpacking can leave it behind.
    """
    manifest = manifest or load_manifest()
    directory = server_dir(backend, root, manifest)
    markers_ok = all(
        _read_text(unpacked_marker(directory, archive)) == archive.sha256
        for archive in manifest.llama_cpp.backends[backend]
    )
    return markers_ok and server_exe(backend, root, manifest).is_file()


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None


def verify_file(path: Path, size: int, sha256: str) -> bool:
    """Stream-check a file. The size is compared first so a wrong file is rejected without hashing it."""
    try:
        if path.stat().st_size != size:
            return False
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest() == sha256.lower()
    except FileNotFoundError:
        return False  # not downloaded yet: the normal first-run case
    except OSError as exc:
        log.warning("could not read %s to verify it: %s", path.name, exc)
        return False
