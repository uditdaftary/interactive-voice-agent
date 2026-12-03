"""Shared pieces for the built-in model tests: a repository root with a complete (fake) server folder and weights,
the command that runs `fake_llama_server.py`, and a process-liveness check that does not depend on the Popen object."""

import hashlib
import io
import os
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from voice_agent.builtin.fetch import unpack
from voice_agent.builtin.manifest import (
    FileEntry,
    LlamaCpp,
    Manifest,
    Model,
    downloads_dir,
    model_path,
    server_dir,
    server_exe,
)

EXE_NAME = "llama-server.exe" if os.name == "nt" else "llama-server"
FAKE_SERVER = Path(__file__).with_name("fake_llama_server.py")
WEIGHTS = {"tiny": b"fake weights of the tiny model", "other": b"fake weights of the other model"}


def fake_launcher() -> list[str]:
    """Runs the fake server with the real interpreter. A venv's `python.exe` on Windows is a launcher that starts the real
    one as a child, and killing the launcher would leave that child behind, which is what these tests look for."""
    return [getattr(sys, "_base_executable", sys.executable), "-S", str(FAKE_SERVER)]


def _entry(name: str, data: bytes) -> FileEntry:
    return FileEntry(name=name, urls=("https://example.invalid/" + name,), size=len(data), sha256=hashlib.sha256(data).hexdigest())


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def make_manifest() -> Manifest:
    blob = _zip({EXE_NAME: b"not a real server", "ggml-cpu.dll": b""})
    archives = (_entry("server.zip", blob),)
    models = {
        model_id: Model(
            id=model_id,
            file=_entry(f"{model_id}.gguf", data),
            license="Apache-2.0",
            credit="test",
            server_args={"gpu": ("-ngl", "99", "--reasoning", "off"), "cpu": ("-c", "8192")},
        )
        for model_id, data in WEIGHTS.items()
    }
    return Manifest(llama_cpp=LlamaCpp(build="b1", backends={"cuda": archives, "cpu": archives}), models=models)


def make_ready_root(root: Path, manifest: Manifest, *, models: Sequence[str] = ("tiny", "other")) -> Path:
    """Put the weights and a complete server folder for both backends under `root`, as `fetch` would leave them."""
    archives = manifest.llama_cpp.backends["cpu"]
    downloads_dir(root).mkdir(parents=True)
    (downloads_dir(root) / "server.zip").write_bytes(_zip({EXE_NAME: b"not a real server", "ggml-cpu.dll": b""}))
    for backend in ("cuda", "cpu"):
        unpack(archives, downloads_dir(root), server_dir(backend, root, manifest))
        assert server_exe(backend, root, manifest).is_file()
    for model_id in models:
        path = model_path(model_id, root, manifest)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(WEIGHTS[model_id])
    return root


def pid_alive(pid: int) -> bool:
    """Whether a process with this id still runs, asked of the operating system."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined,unused-ignore]
        handle = kernel32.OpenProcess(0x100000 | 0x1000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            return bool(kernel32.WaitForSingleObject(handle, 0) == 0x102)  # WAIT_TIMEOUT: it has not exited
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True
