"""Download and unpack the pinned llama.cpp server and model, checking every file against the manifest.

Only files named in the manifest are fetched. A file is used (or unpacked) only after its size and
SHA-256 match; a download lands in `<name>.part` and is renamed into place once it verifies.
Standard library only, no network access except to the manifest's own URLs.
"""

from __future__ import annotations

import contextlib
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
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import IO, Literal
from urllib.parse import urlsplit

from voice_agent.builtin.manifest import (
    Backend,
    FileEntry,
    Manifest,
    downloads_dir,
    files_in,
    load_manifest,
    marker_text,
    model_path,
    repo_root,
    server_dir,
    server_exe,
    unpacked_complete,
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
        # The regex needs only ASCII; undecodable bytes elsewhere in the report must not abort the fetch.
        report = subprocess.run(
            [smi], capture_output=True, encoding="utf-8", errors="replace", timeout=15, check=False
        ).stdout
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
    # ponytail: a `.part` left by a failed url is resumed by the next url. The checksum still catches junk, and
    # every manifest entry has one url, so it costs a rerun at worst. Once a mirror is prepended, delete the
    # `.part` between urls and retry a failed resumed download once from byte 0.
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
            or any(char in info.filename for char in "\r\n\x00")  # the marker lists names one per line
            or not (root / posix).resolve().is_relative_to(root)
        )
        if escapes:
            raise FetchError(f"unsafe path in {Path(str(archive.filename)).name}: {info.filename!r}")


def _members(archive: zipfile.ZipFile) -> list[str]:
    return [info.filename for info in archive.infolist() if not info.is_dir()]


def _already_unpacked(archive: zipfile.ZipFile, dest: Path) -> bool:
    """True when every file of the zip is on disk with exactly the zip's bytes.

    A compare, not a checksum: a CRC-32 can be matched by editing four bytes, so a modified file could pass it.
    """
    for info in archive.infolist():
        if info.is_dir():
            continue
        target = dest / info.filename
        try:
            if target.stat().st_size != info.file_size:
                return False
            with archive.open(info) as member, target.open("rb") as on_disk:
                while chunk := member.read(CHUNK_BYTES):
                    if on_disk.read(len(chunk)) != chunk:
                        return False
        except OSError as exc:
            log.debug("%s is not in place yet: %s", info.filename, exc)
            return False
    return True


def _write_marker(directory: Path, archive: FileEntry, members: list[str]) -> None:
    marker = unpacked_marker(directory, archive)
    temporary = marker.with_name(marker.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as out:
        out.write(marker_text(archive, members))
        out.flush()
        os.fsync(out.fileno())
    os.replace(temporary, marker)


def _extract(archive: zipfile.ZipFile, into: Path) -> None:
    """Write every member under `into`. Names were checked by `_reject_unsafe` before this is called."""
    for info in archive.infolist():
        target = into / info.filename
        if info.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as source, target.open("wb") as out:
            shutil.copyfileobj(source, out, CHUNK_BYTES)
            out.flush()
            os.fsync(out.fileno())  # the marker must never outlive the bytes it vouches for, even across a power cut


def _swap_into_place(stage: Path, dest: Path) -> None:
    """Rename the finished `stage` folder to `dest`. An existing `dest` is set aside first and put back on failure."""
    old = dest.with_name(dest.name + ".replaced")
    if dest.exists():
        os.replace(dest, old)
        try:
            os.replace(stage, dest)
        except OSError:
            os.replace(old, dest)
            raise
        try:
            shutil.rmtree(old)
        except OSError as exc:
            log.warning("could not remove the replaced folder %s: %s", old, exc)
    else:
        os.replace(stage, dest)


def _adopt(zips: list[tuple[FileEntry, zipfile.ZipFile]], dest: Path) -> bool:
    """Accept a folder unpacked by hand, with no marker, if it holds exactly the zips' files, unchanged.

    This avoids rewriting hundreds of megabytes that are already right. Nothing in `dest` is written
    except the markers.
    """
    if not dest.is_dir():
        return False
    listed = {name for _, zf in zips for name in _members(zf)}
    try:
        if files_in(dest, [a for a, _ in zips]) != listed:
            return False
    except OSError as exc:
        log.warning("could not list %s: %s", dest, exc)
        return False
    if not all(_already_unpacked(zf, dest) for _, zf in zips):
        return False
    for archive, zf in zips:
        _write_marker(dest, archive, _members(zf))
    return True


def unpack(archives: tuple[FileEntry, ...], downloads: Path, dest: Path) -> None:
    """Unpack the verified zips of one backend into `dest`, all or nothing.

    The zips go into a sibling staging folder together with their markers, and that folder replaces `dest`
    only once everything is in it. A crash leaves `dest` as it was (or absent), never half written, and
    anything in an old `dest` that the zips do not list is gone afterwards.
    """
    if unpacked_complete(dest, archives):
        _say(f"verified {dest}: already unpacked")
        return
    with contextlib.ExitStack() as stack:
        zips = [(a, stack.enter_context(zipfile.ZipFile(downloads / a.name))) for a in archives]
        for _, zf in zips:
            _reject_unsafe(zf, dest)  # check every zip before any file is written
        if _adopt(zips, dest):
            _say(f"verified {dest}: already unpacked there, nothing rewritten")
            return
        stage = dest.with_name(dest.name + ".unpacking")
        for leftover in (stage, dest.with_name(dest.name + ".replaced")):
            if leftover.exists():
                shutil.rmtree(leftover)  # from an earlier run that was cut off
        stage.mkdir(parents=True)
        try:
            for archive, zf in zips:
                _say(f"unpacking {archive.name} into {dest}")
                _extract(zf, stage)
                _write_marker(stage, archive, _members(zf))
            _swap_into_place(stage, dest)
        except BaseException:
            try:
                shutil.rmtree(stage)
            except OSError as exc:
                log.warning("could not remove the unfinished folder %s: %s", stage, exc)
            raise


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
