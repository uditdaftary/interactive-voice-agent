"""Download and unpack the pinned llama.cpp server and model, checking every file against the manifest.

Only files named in the manifest are fetched. A file is used (or unpacked) only after its size and
SHA-256 match; a download lands in `<name>.part` and is renamed into place once it verifies.
Standard library only, no network access except to the manifest's own URLs.
"""

from __future__ import annotations

import http.client
import logging
import os
import platform
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Literal
from urllib.parse import urlsplit

from voice_agent.builtin.manifest import (
    Backend,
    FileEntry,
    Manifest,
    downloads_dir,
    load_manifest,
    model_path,
    repo_root,
    server_dir,
    server_exe,
    unpacked_marker,
    verify_file,
)

log = logging.getLogger(__name__)

ATTEMPTS = 5
BACKOFF_S = 1.0
TIMEOUT_S = 30.0
CHUNK_BYTES = 1 << 20
MIN_CUDA = (13, 5)  # the pinned CUDA build needs a driver that reports at least this
_USER_AGENT = "voice-agent-fetch"
_sleep = time.sleep  # a seam: tests set it to a no-op so retries cost nothing


class FetchError(RuntimeError):
    """A download, check or unpack failed. The message is safe to show to the user."""


class _Retry(Exception):
    """A transient failure of one attempt: the next attempt resumes from the `.part` file."""


def _say(message: str) -> None:
    print(message, flush=True)


# ------------------------------------------------------------------ backend


def _supported_platform() -> bool:
    return platform.system() == "Windows" and platform.machine().lower() in ("amd64", "x86_64")


def resolve_backend(requested: Literal["auto", "cuda", "cpu"]) -> Backend:
    """`auto` picks cuda when nvidia-smi reports CUDA 13.5 or newer, and cpu otherwise."""
    if requested != "auto":
        return requested
    smi = shutil.which("nvidia-smi")
    if smi is None:
        log.info("auto backend: no nvidia-smi on PATH, using cpu")
        return "cpu"
    try:
        report = subprocess.run([smi], capture_output=True, text=True, timeout=15, check=False).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        log.warning("auto backend: nvidia-smi did not run (%s), using cpu", exc)
        return "cpu"
    # Older drivers print "CUDA Version: 13.5", newer ones "CUDA UMD Version: 13.5".
    found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", report)
    if found is None:
        log.info("auto backend: nvidia-smi reports no CUDA version, using cpu")
        return "cpu"
    version = (int(found.group(1)), int(found.group(2)))
    if version < MIN_CUDA:
        log.info("auto backend: CUDA %d.%d is older than %d.%d, using cpu", *version, *MIN_CUDA)
        return "cpu"
    return "cuda"


# ----------------------------------------------------------------- download


class _Progress:
    """Prints one line every 5% of the file."""

    def __init__(self, name: str, total: int, done: int) -> None:
        self._name, self._total, self._last = name, total, done * 20 // total

    def update(self, done: int) -> None:
        step = done * 20 // self._total
        if step > self._last:
            self._last = step
            _say(f"  {self._name}: {step * 5}%")


def _require_fetchable(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")):
        return
    raise FetchError(f"refusing a non-https url: {url!r}")  # plain http only for a local test server


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """GitHub and Hugging Face redirect to a CDN; a redirect must stay on https, whatever the first url was."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if urlsplit(newurl).scheme != "https":
            raise FetchError(f"refusing a redirect to a non-https url: {newurl.split('?')[0]!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _range_start(header: str | None) -> int | None:
    found = re.match(r"bytes (\d+)-", header or "")
    return int(found.group(1)) if found else None


def _stream_once(url: str, part: Path, size: int, name: str) -> None:
    """One request, appending to `part` when the server honours Range and starting over when it does not."""
    offset = part.stat().st_size if part.exists() else 0
    if offset > size:
        part.unlink()
        offset = 0
    if offset == size:
        return  # a complete download whose rename never happened: the caller verifies it
    headers = {"User-Agent": _USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    opener = urllib.request.build_opener(_HttpsOnlyRedirects)
    with opener.open(urllib.request.Request(url, headers=headers), timeout=TIMEOUT_S) as response:
        if offset and response.status == 206:
            if _range_start(response.headers.get("Content-Range")) != offset:
                part.unlink()
                raise _Retry("the server resumed at the wrong offset")
            mode = "ab"
        else:
            offset, mode = 0, "wb"  # a 200 means the server ignored Range (or this is a fresh start)
        progress = _Progress(name, size, offset)
        with part.open(mode) as out:
            while chunk := response.read(CHUNK_BYTES):
                offset += len(chunk)
                if offset > size:
                    raise FetchError("the server sent more bytes than the manifest allows")
                out.write(chunk)
                progress.update(offset)
    if offset != size:
        raise _Retry(f"the connection ended at {offset} of {size} bytes")


def _stream(url: str, part: Path, size: int, name: str) -> None:
    """Fetch `url` into `part`, retrying transient failures with backoff and resuming each time."""
    reason = ""
    for attempt in range(ATTEMPTS):
        try:
            _stream_once(url, part, size, name)
            return
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code not in (408, 429):
                raise FetchError(f"HTTP {exc.code}") from exc  # a 404 will not fix itself: try the next url
            reason = f"HTTP {exc.code}"
        except (urllib.error.URLError, OSError, http.client.HTTPException, _Retry) as exc:
            reason = str(exc)
        if attempt + 1 < ATTEMPTS:
            wait = BACKOFF_S * 2**attempt
            _say(f"  {name}: {reason}; retrying in {wait:g}s ({attempt + 2}/{ATTEMPTS})")
            _sleep(wait)
    raise FetchError(f"gave up after {ATTEMPTS} attempts: {reason}")


def download(entry: FileEntry, dest: Path) -> None:
    """Download `entry` to `dest`: the first url that yields a verified file wins, `dest` appears atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    failures: list[str] = []
    for url in entry.urls:
        _say(f"downloading {entry.name} from {urlsplit(url).netloc}")
        try:
            _require_fetchable(url)
            _stream(url, part, entry.size, entry.name)
            if not verify_file(part, entry.size, entry.sha256):
                part.unlink(missing_ok=True)  # never resume from bytes that were wrong
                raise FetchError("the downloaded file does not match its checksum")
        except FetchError as exc:
            _say(f"  failed: {exc}")
            failures.append(f"{urlsplit(url).netloc}: {exc}")
            continue
        os.replace(part, dest)
        return
    raise FetchError(f"could not download {entry.name} ({'; '.join(failures)})")


def _ensure_file(entry: FileEntry, dest: Path) -> None:
    if verify_file(dest, entry.size, entry.sha256):
        _say(f"verified {entry.name}: already present, nothing to download")
    else:
        download(entry, dest)


# ------------------------------------------------------------------- unpack


def _reject_unsafe(archive: zipfile.ZipFile, dest: Path) -> None:
    """Zip-slip guard: raise on any absolute, drive-lettered or parent-escaping entry (never sanitize)."""
    root = dest.resolve()
    for info in archive.infolist():
        posix = PurePosixPath(info.filename.replace("\\", "/"))
        escapes = (
            posix.is_absolute()
            or bool(PureWindowsPath(info.filename).drive)
            or ".." in posix.parts
            or not (root / posix).resolve().is_relative_to(root)
        )
        if escapes:
            raise FetchError(f"unsafe path in {Path(str(archive.filename)).name}: {info.filename!r}")


def _crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_BYTES):
            crc = zlib.crc32(chunk, crc)
    return crc


def _already_unpacked(archive: zipfile.ZipFile, dest: Path) -> bool:
    """True when every file of the zip is on disk with the zip's own size and CRC-32.

    This adopts a folder unpacked by hand (it has no marker) without rewriting hundreds of megabytes.
    """
    for info in archive.infolist():
        if info.is_dir():
            continue
        target = dest / info.filename
        try:
            if target.stat().st_size != info.file_size or _crc32(target) != info.CRC:
                return False
        except OSError as exc:
            log.debug("%s is not in place yet: %s", info.filename, exc)
            return False
    return True


def unpack(archives: tuple[FileEntry, ...], downloads: Path, dest: Path) -> None:
    """Unpack verified zips into `dest`. Each zip's marker is written only after it is fully in place."""
    pending = [a for a in archives if not _marked(dest, a)]
    if not pending:
        _say(f"verified {dest}: already unpacked")
        return
    dest.mkdir(parents=True, exist_ok=True)
    for archive in pending:
        unpacked_marker(dest, archive).unlink(missing_ok=True)  # a stale marker must not outlive a rewrite
    opened = [(a, zipfile.ZipFile(downloads / a.name)) for a in pending]
    try:
        for _, zf in opened:
            _reject_unsafe(zf, dest)  # check every zip before any file is written
        for archive, zf in opened:
            if _already_unpacked(zf, dest):
                _say(f"verified {dest}: {archive.name} is already unpacked there, nothing rewritten")
            else:
                _say(f"unpacking {archive.name} into {dest}")
                zf.extractall(dest)
            unpacked_marker(dest, archive).write_text(archive.sha256, encoding="ascii")
    finally:
        for _, zf in opened:
            zf.close()


def _marked(dest: Path, archive: FileEntry) -> bool:
    try:
        return unpacked_marker(dest, archive).read_text(encoding="ascii").strip() == archive.sha256
    except FileNotFoundError:
        return False


# -------------------------------------------------------------------- entry


def fetch(
    model_id: str,
    backend: Literal["auto", "cuda", "cpu"] = "auto",
    *,
    root: Path | None = None,
    manifest: Manifest | None = None,
) -> None:
    """Make the pinned server for `backend` and the model `model_id` ready under `root` (default: the cwd)."""
    manifest = manifest or load_manifest()
    if model_id not in manifest.models:
        raise FetchError(f"unknown model {model_id!r}; choose one of {', '.join(sorted(manifest.models))}")
    if not _supported_platform():
        raise FetchError(
            "The built-in model supports Windows x64 only. Use an external server (llama-server, "
            "LM Studio, Ollama or a cloud API) instead."
        )
    root = root or repo_root()
    resolved = resolve_backend(backend)
    _say(f"backend: {resolved}")
    archives = manifest.llama_cpp.backends[resolved]
    for archive in archives:
        _ensure_file(archive, downloads_dir(root) / archive.name)
    _ensure_file(manifest.models[model_id].file, model_path(model_id, root, manifest))
    unpack(archives, downloads_dir(root), server_dir(resolved, root, manifest))
    if not server_exe(resolved, root, manifest).is_file():
        raise FetchError("the server executable is missing after unpacking")
    _say("ready")
