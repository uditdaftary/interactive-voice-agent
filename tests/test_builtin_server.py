"""The supervisor of the built-in model's llama-server, driven through `fake_llama_server.py`.

Two tests here spawn the fake server in the default suite (three more spawns are in test_builtin_wiring.py, which makes the
default suite's five). The restart test starts four and the timeout test one; both are marked `slow`
(run them with `-m slow -k builtin_server`). Everything else here, and the logic of the restart policy, runs without
starting a process.
"""

import asyncio
import os
import re
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from builtin_fixtures import (
    WEIGHTS,
    fake_launcher,
    make_manifest,
    make_ready_root,
    pid_alive,
    until,
)

from voice_agent.builtin import server as server_module
from voice_agent.builtin.manifest import Manifest, model_path, server_dir, server_exe
from voice_agent.builtin.server import MISSING_DETAIL, RESTART_BACKOFF_S, BuiltinServer


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "HEALTH_POLL_S", 0.02)
    monkeypatch.setattr(server_module, "WATCH_POLL_S", 0.02)


@pytest.fixture
def manifest() -> Manifest:
    return make_manifest()


@pytest.fixture
def root(tmp_path: Path, manifest: Manifest) -> Path:
    return make_ready_root(tmp_path / "repo", manifest)


def make_server(root: Path, manifest: Manifest, model_id: str = "tiny", **overrides: Any) -> BuiltinServer:
    options: dict[str, Any] = {
        "backend": "cpu",
        "start_timeout_s": 20.0,
        "root": root,
        "manifest": manifest,
        "launcher": fake_launcher(),
        "log_dir": root,  # an existing folder, so no temp file is made
    }
    options.update(overrides)
    return BuiltinServer(model_id, **options)


def port_accepts(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", port)) == 0


class ExitedProcess:
    """What `subprocess.Popen` returns for a child that has already exited: nothing is spawned."""

    def __init__(self, returncode: int = 9) -> None:
        self.returncode = returncode
        self.pid = 0

    def poll(self) -> int:
        return self.returncode

    def kill(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode


class PopenSpy:
    """Stands in for `subprocess.Popen`: records each call and returns an exited process."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, command: list[str], **kwargs: Any) -> ExitedProcess:
        self.calls.append((command, kwargs))
        return ExitedProcess()


# ------------------------------------------------------ nothing is spawned without the files


@pytest.mark.parametrize("damage", ["no weights", "wrong weights", "no server folder", "planted file in the folder"])
async def test_missing_or_unverified_files_give_missing_and_spawn_nothing(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    spy = PopenSpy()
    monkeypatch.setattr(server_module.subprocess, "Popen", spy)
    weights = model_path("tiny", root, manifest)
    folder = server_dir("cpu", root, manifest)
    if damage == "no weights":
        weights.unlink()
    elif damage == "wrong weights":
        weights.write_bytes(b"x" * len(WEIGHTS["tiny"]))  # the right size, the wrong bytes
    elif damage == "no server folder":
        server_exe("cpu", root, manifest).unlink()
    else:
        (folder / "ggml-planted.dll").write_bytes(b"evil")  # llama-server would load it
    seen: list[tuple[str, str]] = []
    server = make_server(root, manifest, on_change=lambda s: seen.append((s.status, s.detail)))

    await server.start()

    assert (server.status, server.detail) == ("missing", MISSING_DETAIL)
    assert "python -m voice_agent.builtin fetch" in server.detail
    assert spy.calls == []
    assert server.pid is None
    assert seen == [("missing", MISSING_DETAIL)]  # `loading` was the starting value, so it is not a change


# ------------------------------------------------------------------------ the command line


async def test_the_command_binds_loopback_keeps_the_key_out_of_argv_and_uses_the_models_arguments(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = PopenSpy()
    monkeypatch.setattr(server_module.subprocess, "Popen", spy)
    await make_server(root, manifest, launcher=None, backend="cpu").start()
    await make_server(root, manifest, launcher=None, backend="cuda").start()
    await make_server(root, manifest, launcher=None, backend="cpu").start()

    (cpu, cpu_kwargs), (cuda, cuda_kwargs), (_, third_kwargs) = spy.calls
    assert cpu[0] == str(server_exe("cpu", root, manifest))
    assert cuda[0] == str(server_exe("cuda", root, manifest))
    assert cpu[1:3] == ["-c", "8192"]  # the CPU build gets no GPU flags
    assert cuda[1:5] == ["-ngl", "99", "--reasoning", "off"]
    for command in (cpu, cuda):
        assert command[command.index("--host") + 1] == "127.0.0.1"
        assert command[command.index("-m") + 1] == str(model_path("tiny", root, manifest))
        assert "--no-webui" in command
        assert command[command.index("-lv") + 1] == "3"  # no prompt text is logged at this level
        assert "--api-key" not in command  # a command line is visible to every process of the user
    key = cpu_kwargs["env"]["LLAMA_API_KEY"]
    assert len(key) >= 32
    assert all(key not in part for part in cpu)
    assert len({key, cuda_kwargs["env"]["LLAMA_API_KEY"], third_kwargs["env"]["LLAMA_API_KEY"]}) == 3
    for command in (cpu, cuda):
        # The system picks the port when the server binds, and the server logs it: no port is chosen and then left
        # free for another program to take before the server does.
        assert command[command.index("--port") + 1] == "0"


# --------------------------------------------------------------------- with a fake server


async def test_a_process_that_exits_before_health_gives_error_with_its_code_and_last_log_line(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_LLAMA_EXIT_CODE", "3")
    server = make_server(root, manifest)

    await server.start()

    assert server.status == "error"
    assert "code 3" in server.detail
    assert "refusing to start" in server.detail  # the last line the process wrote
    assert server.pid is None
    assert server.base_url is None
    assert server.api_key is None


async def test_cancelling_start_while_the_model_loads_leaves_no_process(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_LLAMA_HEALTH_DELAY_S", "60")  # /health says 503: still loading
    server = make_server(root, manifest)
    starting = asyncio.create_task(server.start())
    await until(lambda: server.pid is not None)
    pid = server.pid
    assert pid is not None
    assert pid_alive(pid)
    assert server.status == "loading"

    starting.cancel()
    await asyncio.wait({starting})

    assert starting.cancelled()
    assert server.pid is None
    assert not pid_alive(pid)
    await server.stop()  # idempotent, and fine after a cancel
    await server.stop()
    assert server.status == "stopped"


@pytest.mark.slow
async def test_start_timeout_kills_the_child_and_reports_it(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_LLAMA_HEALTH_DELAY_S", "60")
    server = make_server(root, manifest, start_timeout_s=0.6)
    started = time.monotonic()

    await server.start()

    assert server.status == "error"
    assert "did not become ready within 0.6 s" in server.detail
    assert server.pid is None
    assert time.monotonic() - started < 10


# ------------------------------------------------- the key goes only to the child, never to whoever is on the port


class Listener(ThreadingHTTPServer):
    """A server in this process that answers `/health` and chat requests, and records who sent a key."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), ListenerHandler)
        self.requests: list[tuple[str, str | None]] = []  # (path, Authorization header)
        self.after_health: Callable[[], None] = lambda: None
        self.after_chat: Callable[[], None] = lambda: None

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class ListenerHandler(BaseHTTPRequestHandler):
    server: Listener

    def _reply(self, body: bytes = b"{}") -> None:
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self.server.requests.append((self.path, self.headers.get("Authorization")))
        self._reply(b'{"status":"ok"}')
        self.server.after_health()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.requests.append((self.path, self.headers.get("Authorization")))
        self._reply(b'{"choices":[{"message":{"content":"x"}}]}')
        self.server.after_chat()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def listener() -> Iterator[Listener]:
    server = Listener()
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)


class ScriptedProcess(ExitedProcess):
    """A child that is alive until the test says it is not. Its pid is what the port check compares with."""

    def __init__(self, pid: int) -> None:
        super().__init__()
        self.pid = pid
        self.alive = True
        self.killed = False

    def poll(self) -> int | None:
        return None if self.alive else self.returncode

    def die(self, code: int = 5) -> None:
        self.alive = False
        self.returncode = code

    def terminate(self) -> None:
        self.die(-15)

    def kill(self) -> None:
        self.killed = True
        self.die(-9)


def serve_on(
    monkeypatch: pytest.MonkeyPatch, listener: Listener, process: ScriptedProcess, announce: str | None = None
) -> None:
    """`Popen` returns `process`, whose log gets the line llama-server prints once it listens (by default, on the
    listener's port)."""
    line = announce if announce is not None else f"srv  server_on_li: listening on http://127.0.0.1:{listener.port}\n"

    def popen(command: list[str], **kwargs: Any) -> ScriptedProcess:
        kwargs["stdout"].write(line.encode())
        kwargs["stdout"].flush()
        return process

    monkeypatch.setattr(server_module.subprocess, "Popen", popen)


async def test_the_key_goes_to_the_port_the_child_announced_and_only_after_a_keyless_health_check(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, listener: Listener
) -> None:
    child = ScriptedProcess(pid=1234)
    serve_on(monkeypatch, listener, child)
    server = make_server(root, manifest, launcher=None)
    try:
        await server.start()
        assert server.status == "ok"
        assert [path for path, _ in listener.requests] == ["/health", "/v1/chat/completions"]
        assert listener.requests[0][1] is None  # /health needs no key, so it is sent none
        assert listener.requests[1][1] == f"Bearer {server.api_key}"
        assert server.base_url == f"http://127.0.0.1:{listener.port}/v1"
    finally:
        await server.stop()


async def test_the_health_check_and_the_key_ignore_a_proxy_in_the_environment(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, listener: Listener
) -> None:
    """A proxy (set in the environment, or in the Windows registry, which the same switch ignores) would see the key and
    could answer for a port the child never opened."""
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # nothing listens there
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    child = ScriptedProcess(pid=1234)
    serve_on(monkeypatch, listener, child)
    server = make_server(root, manifest, launcher=None, start_timeout_s=3.0)
    try:
        await server.start()
        assert server.status == "ok"
        assert [path for path, _ in listener.requests] == ["/health", "/v1/chat/completions"]
    finally:
        await server.stop()


@pytest.mark.parametrize(
    "announce",
    [
        None,  # the child never says where it listens
        "srv  server_on_li: listening on http://0.0.0.0:{port}\n",
        "srv  server_on_li: listening on http://192.0.2.1:{port}\n",
        "srv  server_on_li: listening on http://127.0.0.1.evil.test:{port}\n",
    ],
    ids=["no line", "wildcard address", "another host", "lookalike host"],
)
async def test_nothing_is_sent_to_a_port_the_child_did_not_announce_on_loopback(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, listener: Listener, announce: str | None
) -> None:
    child = ScriptedProcess(pid=1234)
    line = "" if announce is None else announce.format(port=listener.port)
    serve_on(monkeypatch, listener, child, announce=line)
    server = make_server(root, manifest, launcher=None, start_timeout_s=0.3)

    await server.start()

    assert server.status == "error"
    assert "did not become ready" in server.detail
    assert listener.requests == []  # not even a health check: the port is never guessed, so the key cannot reach it
    assert child.killed
    assert server.api_key is None


async def test_a_child_that_exits_between_health_and_the_warm_up_never_reaches_ok(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, listener: Listener
) -> None:
    child = ScriptedProcess(pid=1234)
    listener.after_health = lambda: child.die(5)
    serve_on(monkeypatch, listener, child)
    seen: list[str] = []
    server = make_server(root, manifest, launcher=None, on_change=lambda s: seen.append(s.status))

    await server.start()

    assert server.status == "error"
    assert "code 5" in server.detail
    assert listener.requests == [("/health", None)]  # it was gone before the key could be sent
    assert "ok" not in seen
    assert server.api_key is None


async def test_a_child_that_dies_right_after_answering_the_warm_up_never_reaches_ok(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, listener: Listener
) -> None:
    child = ScriptedProcess(pid=1234)
    listener.after_chat = lambda: child.die(6)
    serve_on(monkeypatch, listener, child)
    seen: list[str] = []
    server = make_server(root, manifest, launcher=None, on_change=lambda s: seen.append(s.status))

    await server.start()

    assert server.status == "error"
    assert "code 6" in server.detail
    assert "ok" not in seen
    assert server.api_key is None
    assert server.base_url is None


# ----------------------------------------------------------------------- one log file per spawn


def open_log(server: BuiltinServer, text: str = "") -> Path:
    handle = server._open_log()
    handle.write(text.encode())
    handle.close()
    assert server._log_path is not None
    return server._log_path


def test_every_spawn_gets_its_own_log_and_only_the_newest_three_are_kept(root: Path, manifest: Manifest) -> None:
    (root / "notes.log").write_text("not ours")
    server = make_server(root, manifest)
    paths: list[Path] = []
    for age in range(5):
        paths.append(open_log(server, f"spawn {age}"))
        os.utime(paths[-1], (1_000_000 + age, 1_000_000 + age))  # older than the next, whatever the clock says

    assert len(set(paths)) == 5
    assert all(re.fullmatch(r"llama-server-\d{8}-\d{6}-\w+\.log", path.name) for path in paths)
    assert sorted(path.name for path in root.glob("llama-server-*.log")) == sorted(path.name for path in paths[2:])
    assert (root / "notes.log").read_text() == "not ours"  # only its own kind of file is removed


def test_a_restart_does_not_erase_the_log_of_the_crash_before_it(root: Path, manifest: Manifest) -> None:
    server = make_server(root, manifest)
    crashed = open_log(server, "the reason it crashed")

    restarted = open_log(server, "starting again")

    assert restarted != crashed
    assert crashed.read_text() == "the reason it crashed"


def test_two_copies_in_one_folder_never_read_each_others_port(root: Path, manifest: Manifest) -> None:
    first, second = make_server(root, manifest), make_server(root, manifest)
    open_log(first, "srv  server_on_li: listening on http://127.0.0.1:1111\n")
    open_log(second)  # started later, and its child has not said anything yet

    assert first._announced_port() == 1111
    assert second._announced_port() is None


async def test_without_a_logs_folder_the_temp_log_goes_when_the_server_is_started_again_or_stopped(
    root: Path, manifest: Manifest
) -> None:
    server = make_server(root, manifest, log_dir=root / "no-such-folder")
    first = open_log(server, "first")
    assert server._log_is_temp and first.is_file()

    second = open_log(server, "second")  # a restart
    assert not first.exists() and second.is_file()

    await server.stop()
    assert not second.exists()


# ------------------------------------------------------------ restart policy, no processes


class CrashingProcess(ExitedProcess):
    def __init__(self) -> None:
        super().__init__(returncode=7)
        self.pid = 4242


def policy_server(clock: Callable[[], float], launches: list[str], *, window_s: float = 600.0) -> BuiltinServer:
    """A server whose every launch 'succeeds' with a process that is already dead, so only the policy runs."""
    server = BuiltinServer(
        "tiny", backoff_s=(0.0, 0.0, 0.0), restart_window_s=window_s, clock=clock, manifest=make_manifest()
    )

    async def launch() -> bool:
        launches.append("launch")
        server._process = CrashingProcess()  # type: ignore[assignment]
        server._set("ok")
        server._stopped = len(launches) >= 50  # the test's own limit, for a policy that would go on for ever
        return True

    server._launch = launch  # type: ignore[method-assign]
    return server


def test_the_restart_schedule_is_one_two_then_four_seconds() -> None:
    assert RESTART_BACKOFF_S == (1.0, 2.0, 4.0)


async def test_a_fourth_crash_within_the_window_stays_error() -> None:
    launches: list[str] = []
    seen: list[str] = []
    server = policy_server(lambda: 0.0, launches)
    server.on_change = lambda s: seen.append(s.status)

    await server._supervise(CrashingProcess())  # type: ignore[arg-type]

    assert len(launches) == 3  # four crashes, three restarts
    assert server.status == "error"
    assert "code 7" in server.detail
    assert seen == ["error", "ok", "error", "ok", "error", "ok", "error"]


async def test_crashes_spread_beyond_the_window_are_not_counted_together() -> None:
    launches: list[str] = []
    now = [0.0]

    def clock() -> float:
        now[0] += 700.0  # every look at the clock is more than ten minutes after the last
        return now[0]

    server = policy_server(clock, launches)
    await server._supervise(CrashingProcess())  # type: ignore[arg-type]
    assert len(launches) == 50  # it keeps restarting until the test's own limit stops it


class LiveProcess(ExitedProcess):
    """A child that is running and stays so."""

    def __init__(self) -> None:
        super().__init__(returncode=0)
        self.pid = 4343

    def poll(self) -> int | None:
        return None


BACKOFF = (0.011, 0.012, 0.013)  # distinct values, so the sleeps of the policy can be told from the polling


def restart_server(results: list[str], delays: list[float], monkeypatch: pytest.MonkeyPatch) -> BuiltinServer:
    """A server whose restarts end as `results` say (`ok`, `error` or `missing`), and which records the backoff it sleeps."""
    real_sleep = asyncio.sleep

    async def recording_sleep(seconds: float, *rest: Any) -> None:
        if seconds in BACKOFF:
            delays.append(seconds)
        await real_sleep(seconds, *rest)

    monkeypatch.setattr(server_module.asyncio, "sleep", recording_sleep)
    server = BuiltinServer("tiny", backoff_s=BACKOFF, manifest=make_manifest())
    outcomes = iter(results)

    async def launch() -> bool:
        outcome = next(outcomes)
        if outcome == "ok":
            server._process = LiveProcess()  # type: ignore[assignment]
            server._set("ok")
        else:
            server._set(outcome, f"restart ended {outcome}")
        return outcome == "ok"

    server._launch = launch  # type: ignore[method-assign]
    return server


async def test_a_restart_that_fails_is_an_attempt_and_the_next_one_can_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    server = restart_server(["error", "ok"], delays, monkeypatch)
    watcher = asyncio.create_task(server._supervise(CrashingProcess()))  # type: ignore[arg-type]
    try:
        await until(lambda: server.status == "ok")
    finally:
        watcher.cancel()
        await asyncio.wait({watcher})

    assert delays == [0.011, 0.012]  # the failed restart took the first backoff, and the next attempt the second


async def test_restarts_that_all_fail_use_the_attempts_up_and_leave_the_last_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    server = restart_server(["error", "error", "error", "ok"], delays, monkeypatch)

    await server._supervise(CrashingProcess())  # type: ignore[arg-type]

    assert delays == [0.011, 0.012, 0.013]
    assert (server.status, server.detail) == ("error", "restart ended error")  # the fourth result was never asked for


async def test_a_restart_that_finds_the_files_gone_stops_trying(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []
    server = restart_server(["missing", "ok"], delays, monkeypatch)

    await server._supervise(CrashingProcess())  # type: ignore[arg-type]

    assert delays == [0.011]
    assert server.status == "missing"


# ------------------------------------------------------------- restart, real fake processes


@pytest.mark.slow
async def test_builtin_server_restarts_after_a_crash_and_gives_up_after_the_fourth(
    root: Path, manifest: Manifest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spawn_log = tmp_path / "spawns.log"
    monkeypatch.setenv("FAKE_LLAMA_SPAWN_LOG", str(spawn_log))
    monkeypatch.setenv("FAKE_LLAMA_CRASH_AFTER", "1")  # dies right after answering the warm-up
    server = make_server(root, manifest, backoff_s=(0.0, 0.0, 0.0))

    await server.start()
    assert server.status == "ok"
    await until(lambda: server.status == "error" and server._watch is not None and server._watch.done(), seconds=30)

    assert spawn_log.read_text().count("started") == 4  # the first start and three restarts
    assert "code 7" in server.detail
    assert server.pid is None
    await server.stop()
