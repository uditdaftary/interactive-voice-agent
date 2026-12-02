"""Pinned downloads for the built-in model: manifest schema, verification and path helpers.

Everything runs offline. Download tests (below) talk to a stdlib HTTP server on 127.0.0.1.
"""

import dataclasses
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from voice_agent.builtin import manifest as manifest_module
from voice_agent.builtin.manifest import (
    FileEntry,
    load_manifest,
    model_path,
    server_dir,
    server_exe,
    server_ready,
    unpacked_marker,
    verify_file,
)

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
        assert model.license and model.credit
        assert set(model.server_args) == {"gpu", "cpu"}
        # the CPU build has no GPU to offload to
        assert "-ngl" not in model.server_args["cpu"]
        assert "--n-cpu-moe" not in model.server_args["cpu"]
    assert re.fullmatch(r"b\d+", manifest.llama_cpp.build)


def test_manifest_json_is_loaded_through_package_resources() -> None:
    # The file must be reachable the way an installed wheel would read it, not by a source-tree path.
    from importlib import resources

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


# ------------------------------------------------------------------ verify


def test_verify_file_accepts_the_matching_file_and_rejects_wrong_size_hash_or_missing(tmp_path: Path) -> None:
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
    manifest = load_manifest()
    build = manifest.llama_cpp.build
    assert model_path("qwen3.5-4b", tmp_path) == tmp_path / "models" / "llm" / "Qwen3.5-4B-Q4_K_M.gguf"
    assert server_dir("cuda", tmp_path) == tmp_path / "vendor" / "llama.cpp" / build
    assert server_dir("cpu", tmp_path) == tmp_path / "vendor" / "llama.cpp" / f"{build}-cpu"
    assert server_exe("cuda", tmp_path).name == ("llama-server.exe" if os.name == "nt" else "llama-server")


def test_default_root_is_the_current_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert model_path("gpt-oss-20b") == Path.cwd() / "models" / "llm" / "gpt-oss-20b-MXFP4.gguf"


def test_server_ready_needs_every_marker_and_the_executable(tmp_path: Path) -> None:
    manifest = load_manifest()
    archives = manifest.llama_cpp.backends["cuda"]
    directory = server_dir("cuda", tmp_path)
    directory.mkdir(parents=True)
    server_exe("cuda", tmp_path).write_bytes(b"")
    assert not server_ready("cuda", tmp_path)  # a lone executable is what a crash during unpacking leaves
    unpacked_marker(directory, archives[0]).write_text(archives[0].sha256)
    assert not server_ready("cuda", tmp_path)
    unpacked_marker(directory, archives[1]).write_text("0" * 64)  # marker from some other zip
    assert not server_ready("cuda", tmp_path)
    unpacked_marker(directory, archives[1]).write_text(archives[1].sha256)
    assert server_ready("cuda", tmp_path)


def test_file_entry_is_frozen() -> None:
    entry = FileEntry(name="a", urls=("https://x/a",), size=1, sha256="0" * 64)
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.size = 2  # type: ignore[misc]
