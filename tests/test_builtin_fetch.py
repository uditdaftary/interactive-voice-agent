"""Pinned downloads for the built-in model: manifest schema, verification, download, unpack.

Everything runs offline. Download tests talk to a stdlib HTTP server on 127.0.0.1 in a thread.
"""

import dataclasses
import functools
import hashlib
import http.client
import io
import os
import random
import re
import subprocess
import sys
import threading
import types
import urllib.request
import zipfile
import zlib
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from voice_agent.builtin import __main__ as cli
from voice_agent.builtin import fetch as fetch_module
from voice_agent.builtin import manifest as manifest_module
from voice_agent.builtin.fetch import FetchError, download, fetch, resolve_backend, unpack
from voice_agent.builtin.manifest import (
    FileEntry,
    LlamaCpp,
    Manifest,
    Model,
    load_manifest,
    marker_text,
    model_path,
    server_dir,
    server_exe,
    server_ready,
    unpacked_complete,
    unpacked_marker,
    verify_file,
)

EXE_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
DATA = bytes(range(256)) * 40  # 10 240 bytes

# ---------------------------------------------------------------- manifest


def test_shipped_manifest_schema() -> None:
    manifest = load_manifest()
    assert set(manifest.models) == {"qwen3.5-4b", "gpt-oss-20b"}
    assert set(manifest.llama_cpp.backends) == {"cuda", "cpu"}
    entries = [m.file for m in manifest.models.values()]
    entries += [e for files in manifest.llama_cpp.backends.values() for e in files]
    for entry in entries:
        assert entry.urls, entry.name
        assert all(urlsplit(url).scheme == "https" and urlsplit(url).netloc for url in entry.urls), entry.name
        assert re.fullmatch(r"[0-9a-f]{64}", entry.sha256), entry.name
        assert entry.size > 0, entry.name
        assert entry.name == Path(entry.name).name
    for model in manifest.models.values():
        assert model.license
        assert model.credit
        assert set(model.server_args) == {"gpu", "cpu"}
        # the CPU build has no GPU to offload to
        assert "-ngl" not in model.server_args["cpu"]
        assert "--n-cpu-moe" not in model.server_args["cpu"]
    assert re.fullmatch(r"b\d+", manifest.llama_cpp.build)


def test_manifest_json_is_reachable_through_package_resources() -> None:
    # The way an installed wheel reads it, not by a source-tree path.
    assert resources.files("voice_agent.builtin").joinpath("manifest.json").is_file()


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "x.bin", "urls": ["http://example.com/x"], "size": 1, "sha256": "a" * 64},  # not https
        {"name": "x.bin", "urls": [], "size": 1, "sha256": "a" * 64},
        {"name": "x.bin", "urls": ["https://example.com/x"], "size": 0, "sha256": "a" * 64},
        {"name": "x.bin", "urls": ["https://example.com/x"], "size": 1, "sha256": "A" * 64},
        {"name": "x.bin", "urls": ["https://example.com/x"], "size": 1, "sha256": "a" * 63},
        {"name": "../x.bin", "urls": ["https://example.com/x"], "size": 1, "sha256": "a" * 64},
    ],
)
def test_manifest_entry_validation_rejects_bad_entries(bad: dict[str, object]) -> None:
    with pytest.raises(manifest_module.ManifestError):
        manifest_module._file_entry(bad)


def test_file_entry_is_frozen() -> None:
    entry = FileEntry(name="a", urls=("https://x/a",), size=1, sha256="0" * 64)
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.size = 2  # type: ignore[misc]


# ------------------------------------------------------------------ verify


def test_verify_file_accepts_the_match_and_rejects_wrong_size_hash_or_missing(tmp_path: Path) -> None:
    data = b"hello built-in model"
    path = tmp_path / "f.bin"
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    assert verify_file(path, len(data), digest)
    assert not verify_file(path, len(data) + 1, digest)
    assert not verify_file(path, len(data), hashlib.sha256(b"other").hexdigest())
    assert not verify_file(tmp_path / "missing.bin", len(data), digest)


def test_verify_file_checks_the_size_before_hashing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")

    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("hashed a file whose size was already wrong")

    monkeypatch.setattr(manifest_module.hashlib, "file_digest", boom)
    assert not verify_file(path, 4, "0" * 64)


# ------------------------------------------------------------------- paths


def test_paths_are_relative_to_the_given_root(tmp_path: Path) -> None:
    build = load_manifest().llama_cpp.build
    assert model_path("qwen3.5-4b", tmp_path) == tmp_path / "models" / "llm" / "Qwen3.5-4B-Q4_K_M.gguf"
    assert server_dir("cuda", tmp_path) == tmp_path / "vendor" / "llama.cpp" / build
    assert server_dir("cpu", tmp_path) == tmp_path / "vendor" / "llama.cpp" / f"{build}-cpu"
    assert server_exe("cuda", tmp_path).name == EXE_NAME


def test_default_root_is_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert model_path("gpt-oss-20b") == Path.cwd() / "models" / "llm" / "gpt-oss-20b-MXFP4.gguf"


def test_server_ready_needs_every_marker_the_executable_and_no_other_file(tmp_path: Path) -> None:
    archives = load_manifest().llama_cpp.backends["cuda"]
    directory = server_dir("cuda", tmp_path)
    directory.mkdir(parents=True)
    listed = {archives[0]: [EXE_NAME, "ggml-cpu.dll"], archives[1]: ["cudart.dll"]}
    server_exe("cuda", tmp_path).write_bytes(b"")
    assert not server_ready("cuda", tmp_path)  # a lone executable is what a crash during unpacking leaves
    (directory / "ggml-cpu.dll").write_bytes(b"")
    (directory / "cudart.dll").write_bytes(b"")
    unpacked_marker(directory, archives[0]).write_text(marker_text(archives[0], listed[archives[0]]))
    assert not server_ready("cuda", tmp_path)
    unpacked_marker(directory, archives[1]).write_text(marker_text(FileEntry("x", ("https://x",), 1, "0" * 64), []))
    assert not server_ready("cuda", tmp_path)  # a marker from some other zip
    unpacked_marker(directory, archives[1]).write_text(marker_text(archives[1], listed[archives[1]]))
    assert server_ready("cuda", tmp_path)

    (directory / "ggml-planted.dll").write_bytes(b"")  # llama-server would load this one
    assert not server_ready("cuda", tmp_path)
    (directory / "ggml-planted.dll").unlink()
    assert server_ready("cuda", tmp_path)
    (directory / "cudart.dll").unlink()  # a listed file that is gone
    assert not server_ready("cuda", tmp_path)


# ---------------------------------------------------------------- download


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def do_GET(self) -> None:
        range_header = self.headers.get("Range")
        self.server.requests.append((self.path, range_header))
        if self.path in self.server.redirects:
            self.send_response(302)
            self.send_header("Location", self.server.redirects[self.path])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = self.server.files.get(self.path)
        if body is None:
            self.send_error(404)
            return
        if self.server.failures:
            self.send_error(self.server.failures.pop(0))
            return
        start = 0
        match = re.fullmatch(r"bytes=(\d+)-", range_header or "")
        if match and self.server.honour_range:
            start = int(match.group(1))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:])

    def log_message(self, format: str, *args: object) -> None:
        pass


class _Server(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.files: dict[str, bytes] = {}
        self.requests: list[tuple[str, str | None]] = []
        self.failures: list[int] = []  # statuses to answer with before serving the body
        self.honour_range = True
        self.redirects: dict[str, str] = {}  # path -> Location

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}{path}"


@pytest.fixture
def http_server() -> Iterator[_Server]:
    server = _Server()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_module, "_sleep", lambda _seconds: None)


def _entry(name: str, data: bytes, *urls: str) -> FileEntry:
    return FileEntry(name=name, urls=tuple(urls), size=len(data), sha256=hashlib.sha256(data).hexdigest())


def test_fresh_download_verifies_and_leaves_no_part_file(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA
    entry = _entry("m.bin", DATA, http_server.url("/m.bin"))
    download(entry, tmp_path / "out" / "m.bin")
    assert verify_file(tmp_path / "out" / "m.bin", entry.size, entry.sha256)
    assert not (tmp_path / "out" / "m.bin.part").exists()


def test_download_resumes_a_part_file_with_a_range_request(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA
    entry = _entry("m.bin", DATA, http_server.url("/m.bin"))
    (tmp_path / "m.bin.part").write_bytes(DATA[:4000])
    download(entry, tmp_path / "m.bin")
    assert http_server.requests == [("/m.bin", "bytes=4000-")]
    assert (tmp_path / "m.bin").read_bytes() == DATA


def test_download_restarts_when_the_server_ignores_range(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA
    http_server.honour_range = False
    entry = _entry("m.bin", DATA, http_server.url("/m.bin"))
    (tmp_path / "m.bin.part").write_bytes(DATA[:4000])
    download(entry, tmp_path / "m.bin")
    assert (tmp_path / "m.bin").read_bytes() == DATA  # not 4000 stale bytes followed by a whole new copy


def test_bad_checksum_leaves_no_file_and_raises(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA
    wrong = FileEntry(name="m.bin", urls=(http_server.url("/m.bin"),), size=len(DATA), sha256="0" * 64)
    with pytest.raises(FetchError, match="checksum"):
        download(wrong, tmp_path / "m.bin")
    assert not (tmp_path / "m.bin").exists()
    assert not (tmp_path / "m.bin.part").exists()


def test_a_404_moves_on_to_the_next_url_without_retrying(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/mirror.bin"] = DATA
    entry = _entry("m.bin", DATA, http_server.url("/gone.bin"), http_server.url("/mirror.bin"))
    download(entry, tmp_path / "m.bin")
    assert [path for path, _ in http_server.requests] == ["/gone.bin", "/mirror.bin"]
    assert (tmp_path / "m.bin").read_bytes() == DATA


def test_a_transient_server_error_is_retried(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA
    http_server.failures = [503, 503]
    download(_entry("m.bin", DATA, http_server.url("/m.bin")), tmp_path / "m.bin")
    assert len(http_server.requests) == 3
    assert (tmp_path / "m.bin").read_bytes() == DATA


def test_download_gives_up_after_five_attempts(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA
    http_server.failures = [503] * 10
    with pytest.raises(FetchError, match="gave up after 5 attempts"):
        download(_entry("m.bin", DATA, http_server.url("/m.bin")), tmp_path / "m.bin")
    assert len(http_server.requests) == 5
    assert not (tmp_path / "m.bin").exists()


def test_a_server_that_sends_too_much_is_cut_off(http_server: _Server, tmp_path: Path) -> None:
    http_server.files["/m.bin"] = DATA + b"extra"
    with pytest.raises(FetchError, match="more bytes"):
        download(_entry("m.bin", DATA, http_server.url("/m.bin")), tmp_path / "m.bin")
    assert not (tmp_path / "m.bin").exists()


def test_plain_http_to_a_remote_host_is_refused_without_connecting(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="non-https"):
        download(_entry("m.bin", DATA, "http://example.com/m.bin"), tmp_path / "m.bin")


@pytest.mark.parametrize("target", ["http://example.com/m.bin", "ftp://example.com/m.bin", "http://127.0.0.1:9/m.bin"])
def test_a_redirect_that_leaves_https_is_refused_without_connecting(
    http_server: _Server, tmp_path: Path, target: str
) -> None:
    # The first url may be loopback http (test manifests only); a redirect never gets that exception.
    http_server.redirects["/m.bin"] = target
    with pytest.raises(FetchError, match="non-https"):
        download(_entry("m.bin", DATA, http_server.url("/m.bin")), tmp_path / "m.bin")
    assert [path for path, _ in http_server.requests] == ["/m.bin"]  # no retry, no second hop
    assert not (tmp_path / "m.bin.part").exists()


def test_a_redirect_error_does_not_print_the_signed_query_string(http_server: _Server, tmp_path: Path) -> None:
    http_server.redirects["/m.bin"] = "http://example.com/m.bin?sig=SECRET"
    with pytest.raises(FetchError) as caught:
        download(_entry("m.bin", DATA, http_server.url("/m.bin")), tmp_path / "m.bin")
    assert "SECRET" not in str(caught.value)


def test_an_https_redirect_is_followed_and_keeps_the_range_header() -> None:
    handler = fetch_module._HttpsOnlyRedirects()
    original = urllib.request.Request("https://github.com/x/m.bin", headers={"Range": "bytes=4000-"})
    followed = handler.redirect_request(
        original, io.BytesIO(), 302, "Found", http.client.HTTPMessage(), "https://cdn.example.net/m.bin"
    )
    assert followed is not None
    assert followed.full_url == "https://cdn.example.net/m.bin"
    assert followed.get_header("Range") == "bytes=4000-"


def test_progress_is_printed_every_five_percent(
    http_server: _Server, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    http_server.files["/m.bin"] = DATA
    monkeypatch.setattr(fetch_module, "CHUNK_BYTES", 512)  # 20 chunks of the 10 240 bytes
    download(_entry("m.bin", DATA, http_server.url("/m.bin")), tmp_path / "m.bin")
    lines = [line.strip() for line in capsys.readouterr().out.splitlines() if line.strip().startswith("m.bin:")]
    assert lines == [f"m.bin: {percent}%" for percent in range(5, 101, 5)]


# ------------------------------------------------------------------ unpack


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


@pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", "C:/evil.txt", "C:\\evil.txt", "a\\..\\..\\evil.txt", "two\nlines.txt"])
def test_zip_slip_entries_are_rejected_before_anything_is_written(tmp_path: Path, name: str) -> None:
    blob = _zip_bytes({"fine.txt": b"ok", name: b"bad"})
    archive = _entry("s.zip", blob)
    (tmp_path / "dl").mkdir()
    (tmp_path / "dl" / "s.zip").write_bytes(blob)
    dest = tmp_path / "vendor" / "server"
    with pytest.raises(FetchError, match="unsafe path"):
        unpack((archive,), tmp_path / "dl", dest)
    assert not (dest / "fine.txt").exists()  # the safe entry ahead of the bad one was not extracted either
    assert not list(tmp_path.rglob("evil.txt"))
    assert not unpacked_marker(dest, archive).exists()


def test_unpack_writes_a_marker_and_a_marked_folder_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blob = _zip_bytes({EXE_NAME: b"exe", "sub/lib.dll": b"dll"})
    archive = _entry("s.zip", blob)
    (tmp_path / "s.zip").write_bytes(blob)
    dest = tmp_path / "server"
    unpack((archive,), tmp_path, dest)
    assert (dest / "sub" / "lib.dll").read_bytes() == b"dll"
    assert unpacked_marker(dest, archive).read_text() == marker_text(archive, [EXE_NAME, "sub/lib.dll"])

    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("opened the zip of an already unpacked folder")

    monkeypatch.setattr(zipfile.ZipFile, "__init__", boom)
    unpack((archive,), tmp_path, dest)


def test_a_folder_unpacked_by_hand_is_adopted_without_rewriting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blob = _zip_bytes({EXE_NAME: b"exe"})
    archive = _entry("s.zip", blob)
    (tmp_path / "s.zip").write_bytes(blob)
    dest = tmp_path / "server"
    dest.mkdir()
    (dest / EXE_NAME).write_bytes(b"exe")  # same bytes, no marker: how a hand-unpacked folder looks

    def boom(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("rewrote a folder that already matches the zip")

    monkeypatch.setattr(fetch_module, "_extract", boom)
    unpack((archive,), tmp_path, dest)
    assert unpacked_marker(dest, archive).exists()
    assert unpacked_complete(dest, (archive,))


@functools.cache
def _crc32_collision() -> tuple[bytes, bytes]:
    """Two different 8-byte strings with the same CRC-32, found by a seeded birthday search (about 80 000 tries)."""
    rng = random.Random(1234)
    seen: dict[int, bytes] = {}
    while True:
        data = rng.randbytes(8)
        crc = zlib.crc32(data)
        if crc in seen and seen[crc] != data:
            return seen[crc], data
        seen[crc] = data


def test_a_file_with_the_zip_size_and_crc_but_other_bytes_is_not_adopted(tmp_path: Path) -> None:
    genuine, forged = _crc32_collision()
    assert genuine != forged
    assert zlib.crc32(genuine) == zlib.crc32(forged)
    archive = _zip_entry(tmp_path, {EXE_NAME: genuine})
    dest = tmp_path / "server"
    dest.mkdir()
    (dest / EXE_NAME).write_bytes(forged)  # a size and CRC-32 check would accept this
    unpack((archive,), tmp_path, dest)
    assert (dest / EXE_NAME).read_bytes() == genuine
    assert unpacked_complete(dest, (archive,))


def test_extracted_files_and_markers_are_synced_to_disk_before_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _zip_entry(tmp_path, {EXE_NAME: b"exe", "lib.dll": b"dll"})
    synced: list[int] = []
    synced_at_swap: list[int] = []
    real_fsync = os.fsync
    real_swap = fetch_module._swap_into_place

    def counting_fsync(descriptor: int) -> None:
        synced.append(descriptor)
        real_fsync(descriptor)

    def recording_swap(stage: Path, dest: Path) -> None:
        synced_at_swap.append(len(synced))
        real_swap(stage, dest)

    monkeypatch.setattr(fetch_module.os, "fsync", counting_fsync)
    monkeypatch.setattr(fetch_module, "_swap_into_place", recording_swap)
    unpack((archive,), tmp_path, tmp_path / "server")
    assert synced_at_swap == [3]  # two extracted files and one marker, all synced before the folder is renamed


def test_a_half_unpacked_folder_is_rewritten_not_trusted(tmp_path: Path) -> None:
    blob = _zip_bytes({EXE_NAME: b"complete exe", "lib.dll": b"dll"})
    archive = _entry("s.zip", blob)
    (tmp_path / "s.zip").write_bytes(blob)
    dest = tmp_path / "server"
    dest.mkdir()
    (dest / EXE_NAME).write_bytes(b"complete")  # cut short, as after a crash; lib.dll never written
    unpack((archive,), tmp_path, dest)
    assert (dest / EXE_NAME).read_bytes() == b"complete exe"
    assert (dest / "lib.dll").read_bytes() == b"dll"


def _zip_entry(directory: Path, members: dict[str, bytes]) -> FileEntry:
    """Write a zip named s.zip into `directory` and return the manifest entry that describes it."""
    blob = _zip_bytes(members)
    (directory / "s.zip").write_bytes(blob)
    return _entry("s.zip", blob)


def test_a_planted_file_beside_matching_files_is_not_adopted_and_is_removed(tmp_path: Path) -> None:
    archive = _zip_entry(tmp_path, {EXE_NAME: b"exe"})
    dest = tmp_path / "server"
    dest.mkdir()
    (dest / EXE_NAME).write_bytes(b"exe")  # unchanged, so only the extra file argues against adopting
    (dest / "ggml-planted.dll").write_bytes(b"evil")
    unpack((archive,), tmp_path, dest)
    assert not (dest / "ggml-planted.dll").exists()
    assert unpacked_complete(dest, (archive,))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.zip", "server"]  # no staging or replaced folder left


def test_a_crash_before_the_swap_leaves_the_previous_ready_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "server"
    old_archive = _zip_entry(tmp_path, {EXE_NAME: b"v1"})
    unpack((old_archive,), tmp_path, dest)
    new_archive = _zip_entry(tmp_path, {EXE_NAME: b"v2", "new.dll": b"n"})
    real_swap = fetch_module._swap_into_place

    def power_cut(*_args: object, **_kwargs: object) -> None:
        raise OSError("power cut between the extract and the rename")

    monkeypatch.setattr(fetch_module, "_swap_into_place", power_cut)
    with pytest.raises(OSError, match="power cut"):
        unpack((new_archive,), tmp_path, dest)
    assert unpacked_complete(dest, (old_archive,))  # the previous folder is untouched and still ready
    assert (dest / EXE_NAME).read_bytes() == b"v1"
    assert not unpacked_complete(dest, (new_archive,))

    monkeypatch.setattr(fetch_module, "_swap_into_place", real_swap)
    unpack((new_archive,), tmp_path, dest)
    assert unpacked_complete(dest, (new_archive,))
    assert (dest / EXE_NAME).read_bytes() == b"v2"


def test_a_crash_before_the_swap_with_no_previous_folder_leaves_no_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _zip_entry(tmp_path, {EXE_NAME: b"exe"})
    dest = tmp_path / "server"

    def power_cut(*_args: object, **_kwargs: object) -> None:
        raise OSError("power cut")

    monkeypatch.setattr(fetch_module, "_swap_into_place", power_cut)
    with pytest.raises(OSError, match="power cut"):
        unpack((archive,), tmp_path, dest)
    assert not dest.exists()  # nothing that looks like a server folder, complete or not
    assert not unpacked_complete(dest, (archive,))


def test_a_failed_rename_puts_the_old_folder_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "server"
    old_archive = _zip_entry(tmp_path, {EXE_NAME: b"v1"})
    unpack((old_archive,), tmp_path, dest)
    new_archive = _zip_entry(tmp_path, {EXE_NAME: b"v2"})
    real_replace = os.replace

    def refuse_the_staging_folder(source: str | Path, target: str | Path) -> None:
        if Path(source).name.endswith(".unpacking"):
            raise OSError("rename refused")
        real_replace(source, target)

    monkeypatch.setattr(fetch_module.os, "replace", refuse_the_staging_folder)
    with pytest.raises(OSError, match="rename refused"):
        unpack((new_archive,), tmp_path, dest)
    assert unpacked_complete(dest, (old_archive,))
    assert (dest / EXE_NAME).read_bytes() == b"v1"


def test_leftovers_of_a_cut_off_run_are_cleared(tmp_path: Path) -> None:
    archive = _zip_entry(tmp_path, {EXE_NAME: b"exe"})
    for leftover in ("server.unpacking", "server.replaced"):
        (tmp_path / leftover).mkdir()
        (tmp_path / leftover / "junk.dll").write_bytes(b"junk")
    unpack((archive,), tmp_path, tmp_path / "server")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["s.zip", "server"]
    assert not (tmp_path / "server" / "junk.dll").exists()


# ------------------------------------------------------------------- fetch


def _tiny_manifest(server: _Server) -> Manifest:
    blob = _zip_bytes({EXE_NAME: b"exe"})
    server.files["/server.zip"] = blob
    server.files["/model.gguf"] = DATA
    archives = (_entry("server.zip", blob, server.url("/server.zip")),)
    model = Model(
        id="tiny",
        file=_entry("tiny.gguf", DATA, server.url("/model.gguf")),
        license="Apache-2.0",
        credit="test",
        server_args={"gpu": ("-ngl", "99"), "cpu": ()},
    )
    backends = {"cuda": archives, "cpu": archives}
    return Manifest(llama_cpp=LlamaCpp(build="b1", backends=backends), models={"tiny": model})


@pytest.fixture
def supported_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_module, "_supported_platform", lambda: True)


def test_fetch_downloads_then_reuses_verified_files(
    http_server: _Server, tmp_path: Path, supported_platform: None, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _tiny_manifest(http_server)
    fetch("tiny", "cpu", root=tmp_path, manifest=manifest)
    assert model_path("tiny", tmp_path, manifest).read_bytes() == DATA
    assert server_ready("cpu", tmp_path, manifest)
    assert len(http_server.requests) == 2
    capsys.readouterr()

    fetch("tiny", "cpu", root=tmp_path, manifest=manifest)
    assert len(http_server.requests) == 2  # nothing was requested the second time
    out = capsys.readouterr().out
    assert "already present" in out
    assert "downloading" not in out
    assert "already unpacked" in out


def test_fetch_rejects_an_unknown_model(supported_platform: None, tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="unknown model"):
        fetch("nope", "cpu", root=tmp_path)


def test_fetch_on_an_unsupported_system_points_at_external_servers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(fetch_module, "_supported_platform", lambda: False)
    with pytest.raises(FetchError, match="external server"):
        fetch("qwen3.5-4b", "cpu", root=tmp_path)


# ----------------------------------------------------------- auto backend


def test_auto_picks_cpu_when_nvidia_smi_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_module.shutil, "which", lambda _name: None)
    assert resolve_backend("auto") == "cpu"


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ("Driver Version: 621.40  CUDA Version: 13.5", "cuda"),
        ("NVIDIA-SMI 621.47  KMD Version: 621.47  CUDA UMD Version: 13.5", "cuda"),  # newer nvidia-smi wording
        ("Driver Version: 700.00  CUDA Version: 13.10", "cuda"),  # 13.10 is newer than 13.5
        ("Driver Version: 570.00  CUDA Version: 12.8", "cpu"),
        ("Driver Version: 621.40  CUDA Version: 13.4", "cpu"),
        ("no cuda line at all", "cpu"),
    ],
)
def test_auto_reads_the_cuda_version_from_nvidia_smi(
    monkeypatch: pytest.MonkeyPatch, report: str, expected: str
) -> None:
    monkeypatch.setattr(fetch_module.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(fetch_module.subprocess, "run", lambda *_a, **_k: types.SimpleNamespace(stdout=report))
    assert resolve_backend("auto") == expected


def test_auto_falls_back_to_cpu_when_nvidia_smi_fails_to_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise OSError("driver gone")

    monkeypatch.setattr(fetch_module.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(fetch_module.subprocess, "run", broken)
    assert resolve_backend("auto") == "cpu"


def test_auto_survives_nvidia_smi_output_that_does_not_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = subprocess.run
    # 0x81 and 0xFF are invalid in UTF-8 and 0x81 is undefined in cp1252, so a strict decode would raise.
    program = "import sys; sys.stdout.buffer.write(b'CUDA UMD Version: 13.5 ' + bytes([0x81, 0xFF]))"

    def run_fake_smi(_command: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return real_run([sys.executable, "-c", program], **kwargs)  # type: ignore[call-overload,no-any-return]

    monkeypatch.setattr(fetch_module.shutil, "which", lambda _name: "nvidia-smi")
    monkeypatch.setattr(fetch_module.subprocess, "run", run_fake_smi)
    assert resolve_backend("auto") == "cuda"


def test_an_explicit_backend_is_never_second_guessed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fetch_module.shutil, "which", lambda _name: None)
    assert resolve_backend("cuda") == "cuda"


# --------------------------------------------------------------------- CLI


def test_cli_reports_a_fetch_error_on_stderr_with_exit_code_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(model: str, backend: str) -> None:
        raise FetchError("disk full")

    monkeypatch.setattr(cli, "fetch", failing)
    assert cli.main(["fetch", "--backend", "cpu"]) == 1
    assert "error: disk full" in capsys.readouterr().err


@pytest.mark.parametrize(
    "failure",
    [OSError(28, "No space left on device"), zipfile.BadZipFile("File is not a zip file")],
    ids=["disk-full", "damaged-zip"],
)
def test_cli_turns_system_and_zip_errors_into_one_error_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: Exception
) -> None:
    def failing(model: str, backend: str) -> None:
        raise failure

    monkeypatch.setattr(cli, "fetch", failing)
    assert cli.main(["fetch", "--backend", "cpu"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert len(err.strip().splitlines()) == 1


def test_cli_passes_the_default_model_and_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(cli, "fetch", lambda model, backend: calls.append((model, backend)))
    assert cli.main(["fetch"]) == 0
    assert calls == [("qwen3.5-4b", "auto")]
