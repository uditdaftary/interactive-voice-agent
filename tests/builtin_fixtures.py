"""Shared pieces for the built-in model tests: a repository root with a complete (fake) server folder and weights,
the command that runs `fake_llama_server.py`, and a process-liveness check that does not depend on the Popen object."""

import asyncio
import hashlib
import io
import os
import sys
import time
import zipfile
from collections.abc import Callable, Sequence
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


async def until(condition: Callable[[], bool], seconds: float = 15.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for a condition"
        await asyncio.sleep(0.02)


class StubServer:
    """Stands in for `BuiltinServer` where a test is about the app around it and no process is needed.

    `start()` reports `outcome` (`ok`, `missing` or `error`) once `gate` is set (at once when there is no gate), and
    a cancel or `stop()` while it runs leaves it not `running`.
    """

    def __init__(self, model_id: str, *, outcome: str = "ok", gate: asyncio.Event | None = None, tally: "StubTally") -> None:
        self.model_id = model_id
        self.status = "loading"
        self.detail = ""
        self.base_url: str | None = None
        self.api_key: str | None = None
        self.on_change: Callable[["StubServer"], None] | None = None
        self.running = False
        self.started = False
        self.stops = 0
        self._outcome = outcome
        self._gate = gate
        self._tally = tally

    def _set(self, status: str, detail: str = "") -> None:
        changed = (status, detail) != (self.status, self.detail)
        self.status, self.detail = status, detail
        if status != "ok":
            self.base_url = self.api_key = None
        if changed and self.on_change is not None:
            self.on_change(self)

    async def start(self) -> None:
        self.started = True
        self._tally.begin(self)
        try:
            if self._gate is not None:
                await self._gate.wait()
        except asyncio.CancelledError:
            self._tally.end(self)
            raise
        if self._outcome == "ok":
            self.base_url = f"http://127.0.0.1:9/{self.model_id}"
            self.api_key = "stub-key"
            self._set("ok")
        else:
            self._tally.end(self)
            self._set(self._outcome, "stub detail")

    async def stop(self) -> None:
        self.stops += 1
        self._tally.end(self)
        self._set("stopped")


class StubTally:
    """Every `StubServer` a factory made, and how many ran at the same time at most."""

    def __init__(self, **options: object) -> None:
        self.options = options
        self.servers: list[StubServer] = []
        self.most_running = 0

    def __call__(self, model_id: str) -> StubServer:
        server = StubServer(model_id, tally=self, **self.options)  # type: ignore[arg-type]
        self.servers.append(server)
        return server

    def begin(self, server: StubServer) -> None:
        server.running = True
        self.most_running = max(self.most_running, sum(s.running for s in self.servers))

    def end(self, server: StubServer) -> None:
        server.running = False

    @property
    def running(self) -> list[StubServer]:
        return [server for server in self.servers if server.running]
