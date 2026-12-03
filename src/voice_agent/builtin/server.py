"""Runs the pinned llama.cpp server for the built-in model and keeps it running.

`BuiltinServer` starts `llama-server` on 127.0.0.1 with a free port and a random key, waits until it has loaded the
model and answered a first request, and then watches it: a crash is reported and followed by a limited number of
restarts. It never downloads anything: files that are not there give the status `missing`.

Cancel-safe by construction. Every await between spawning the child and reporting `ok` sits inside a handler that kills
the child, so cancelling `start()` (a provider switch, the app shutting down) cannot leave a `llama-server` running.
"""

from __future__ import annotations

import asyncio
import atexit
import logging
import os
import re
import secrets
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO, Literal

import httpx

from voice_agent.builtin.fetch import resolve_backend
from voice_agent.builtin.manifest import (
    Manifest,
    load_manifest,
    model_path,
    repo_root,
    server_exe,
    server_ready,
    verify_file,
)

logger = logging.getLogger(__name__)

# loading: starting or restarting. ok: answering. missing: files not downloaded. error: see `detail`.
# stopped: `stop()` ran (the owner discards the object; the HUD never sees this one).
ServerStatus = Literal["loading", "ok", "missing", "error", "stopped"]

HOST = "127.0.0.1"
MISSING_DETAIL = "Built-in model not downloaded: run python -m voice_agent.builtin fetch"
# llama-server prints this once it has bound its socket, with the port the operating system gave it for `--port 0`.
_LISTENING = re.compile(r"listening on http://127\.0\.0\.1:(\d+)")
HEALTH_POLL_S = 0.25
WATCH_POLL_S = 0.5
STOP_GRACE_S = 5.0
KILL_WAIT_S = 5.0
RESTART_BACKOFF_S = (1.0, 2.0, 4.0)  # one restart per entry: at most three per window
RESTART_WINDOW_S = 600.0
LOGS_KEPT = 3  # per-spawn log files kept in logs/, the newest
WARM_UP_PROMPT = "Hello"  # fixed text: the warm-up never carries anything the user said
# subprocess.CREATE_NO_WINDOW exists on Windows only. Getting it by name keeps mypy happy on every platform.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Children still running, so that a normal interpreter exit kills them even when the event loop is gone.
# ponytail: a hard kill of the app (not an exit) still leaves the child behind. A Windows Job object would end it with
# the app; add one if that happens in practice.
_LIVE: set[subprocess.Popen[bytes]] = set()


def _kill_leftovers() -> None:
    for process in list(_LIVE):
        if process.poll() is None:
            process.kill()


atexit.register(_kill_leftovers)


class BuiltinServer:
    """One supervised `llama-server` for one model. Single use: after `stop()` make a new one.

    `launcher` replaces the executable in the command line (tests run a fake server through it); the model and server
    folder are still checked before anything is spawned. `on_change` is called, on the event loop, whenever the status
    or its detail changes. Not thread safe: call everything from the event loop.
    """

    def __init__(
        self,
        model_id: str,
        *,
        backend: Literal["auto", "cuda", "cpu"] = "auto",
        start_timeout_s: float = 180.0,
        root: Path | None = None,
        manifest: Manifest | None = None,
        launcher: Sequence[str] | None = None,
        log_dir: Path | None = None,
        on_change: Callable[[BuiltinServer], None] | None = None,
        backoff_s: Sequence[float] = RESTART_BACKOFF_S,
        restart_window_s: float = RESTART_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model_id = model_id
        self.status: ServerStatus = "loading"
        self.detail = ""
        self.base_url: str | None = None  # http://127.0.0.1:<port>/v1, set while `ok`
        self.api_key: str | None = None  # random per start, set while `ok`, never logged or sent to the HUD
        self._backend = backend
        self._start_timeout_s = start_timeout_s
        self._root = root
        self._manifest = manifest
        self._launcher = list(launcher) if launcher else None
        self._log_dir = log_dir
        self.on_change = on_change
        self._backoff_s = tuple(backoff_s)
        self._restart_window_s = restart_window_s
        self._clock = clock
        self._process: subprocess.Popen[bytes] | None = None
        self._log_path: Path | None = None
        self._log_is_temp = False  # a temp file is deleted when its server stops or is restarted; one in logs/ is pruned
        self._watch: asyncio.Task[None] | None = None
        self._started = False
        self._stopped = False

    @property
    def pid(self) -> int | None:
        return self._process.pid if self._process is not None else None

    # ------------------------------------------------------------------ status

    def _set(self, status: ServerStatus, detail: str = "") -> None:
        changed = (status, detail) != (self.status, self.detail)
        self.status, self.detail = status, detail
        if status != "ok":
            self.base_url = self.api_key = None
        if changed and self.on_change is not None:
            try:
                self.on_change(self)
            except Exception:  # noqa: BLE001  # a broken listener must not stop the supervisor; logged with its traceback
                logger.exception("built-in server: the status listener failed")

    # ------------------------------------------------------------------- start

    async def start(self) -> None:
        """Launch once and return when the status is `ok`, `missing` or `error`; then keep watching the process.

        Takes as long as the model needs to load (up to the start timeout), so run it as a background task. Cancelling
        it kills the child. Does nothing when called again.
        """
        if self._started or self._stopped:
            return
        self._started = True
        if await self._launch() and self._process is not None:
            self._watch = asyncio.create_task(self._supervise(self._process), name="builtin-server-watch")

    async def _launch(self) -> bool:
        self._set("loading")
        try:
            return await self._launch_once()
        except Exception as exc:  # noqa: BLE001  # any failure becomes the `error` status; the traceback is logged, never lost
            logger.exception("built-in server: unexpected failure while starting")
            self._set("error", f"Unexpected {type(exc).__name__} while starting the built-in server")
            return False

    async def _launch_once(self) -> bool:
        manifest = self._manifest or load_manifest()
        model = manifest.models[self.model_id]
        weights = model_path(self.model_id, self._root, manifest)
        backend = await asyncio.to_thread(resolve_backend, self._backend)
        # Nothing is spawned from a folder that is not complete and exactly the pinned zips, or on weights that do not
        # match their pinned digest. The hash of a multi-gigabyte file runs in a thread: the event loop stays free.
        usable = server_ready(backend, self._root, manifest) and await asyncio.to_thread(
            verify_file, weights, model.file.size, model.file.sha256
        )
        if not usable:
            self._set("missing", MISSING_DETAIL)
            return False

        key = secrets.token_urlsafe(24)
        executable = self._launcher or [str(server_exe(backend, self._root, manifest))]
        command = [
            *executable,
            *model.server_args["gpu" if backend == "cuda" else "cpu"],
            "-m",
            str(weights),
            "--host",
            HOST,
            "--port",
            "0",  # the operating system picks it when the server binds: no port is ever free for anyone to take first
            "--no-webui",
            "-lv",  # info level: the server logs no prompt text at this level, and no environment value can raise it
            "3",
        ]
        # The key goes in the environment, which llama-server reads as it does `--api-key`: a command line is readable by
        # every process of the user, an environment block is not as easy to list.
        environment = {**os.environ, "LLAMA_API_KEY": key}
        try:
            process = self._spawn(command, environment)
        except OSError as exc:
            self._set("error", f"The built-in server could not be started: {exc.strerror or type(exc).__name__}")
            return False
        self._process = process
        _LIVE.add(process)

        try:
            failure, port = await self._wait_until_answering(process, key)
        except BaseException:
            self._reap(process)  # a cancel (provider switch, shutdown) or any failure: the child dies with it
            raise
        if failure is not None:
            self._reap(process)
            if not self._stopped:
                logger.warning("built-in server did not start: %s", failure)
                self._set("error", failure)
            return False
        self.base_url = f"http://{HOST}:{port}/v1"
        self.api_key = key
        self._set("ok")
        return True

    async def _wait_until_answering(self, process: subprocess.Popen[bytes], key: str) -> tuple[str | None, int]:
        """(None, port) once the child has said which port it listens on, `/health` is 200 and a one-token request has
        been answered; else (why not, 0).

        The port comes from the child's own log line, written after it bound a socket it asked the system to choose, so
        there was never a moment when the port was free for another program to take. The key goes in the one-token
        request and nowhere before it, and only while the child is still running. Polls with sleeps and checks the clock
        itself, never `asyncio.wait_for`: on Python 3.11 that can swallow the cancel that a provider switch or shutdown
        sends.
        """
        deadline = self._clock() + self._start_timeout_s
        port: int | None = None
        # A short connect timeout: on Windows a refused connection to a port nothing listens on yet can take two seconds
        # to fail, which would hide both the moment the server starts listening and the moment the process exits.
        # `trust_env=False`: no proxy from the environment or, on Windows, the registry. A proxy would see the health check
        # and the key, and would answer for a port the child never opened.
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0, connect=0.3), trust_env=False) as client:
            while True:
                if self._stopped:
                    return "stopped", 0
                if process.poll() is not None:
                    return self._exit_detail(process.returncode), 0
                if self._clock() >= deadline:
                    return f"The built-in server did not become ready within {self._start_timeout_s:g} s", 0
                port = port or self._announced_port()
                if port is not None:
                    try:
                        if (await client.get(f"http://{HOST}:{port}/health")).status_code == 200:
                            break
                    except httpx.HTTPError as exc:
                        logger.debug("built-in server not answering yet: %s", type(exc).__name__)
                await asyncio.sleep(HEALTH_POLL_S)
            if process.poll() is not None:
                return self._exit_detail(process.returncode), 0
            # The first request after loading pays for what the load left undone (gpt-oss took 18 s), so it is sent now,
            # before the status says `ok`, and not by the first question.
            remaining = max(deadline - self._clock(), 1.0)
            try:
                reply = await client.post(
                    f"http://{HOST}:{port}/v1/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": self.model_id,
                        "messages": [{"role": "user", "content": WARM_UP_PROMPT}],
                        "max_tokens": 1,
                        "stream": False,
                    },
                    timeout=httpx.Timeout(remaining, connect=2.0),
                )
            except httpx.HTTPError as exc:
                if process.poll() is not None:
                    return self._exit_detail(process.returncode), 0
                return f"The built-in server did not answer its warm-up request ({type(exc).__name__})", 0
            if reply.status_code != 200:
                return f"The built-in server refused its warm-up request (HTTP {reply.status_code})", 0
            if process.poll() is not None:  # it answered and then died: never report `ok` for a process that is gone
                return self._exit_detail(process.returncode), 0
        return None, port or 0

    def _announced_port(self) -> int | None:
        """The port the child's log says it listens on, once it says so."""
        if self._log_path is None:
            return None
        try:
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            logger.debug("built-in server: could not read its log: %s", exc)
            return None
        found = _LISTENING.search(text)
        return int(found.group(1)) if found else None

    # ------------------------------------------------------------------- watch

    async def _supervise(self, process: subprocess.Popen[bytes]) -> None:
        """Report a crash while `ok` and restart: after 1, 2 and 4 s, and no more than three restarts per window.

        A restart that fails (the new child exits before it answers, or does not answer in time) is an attempt like
        any other: it takes the next backoff, and the status stays `error` only once the attempts are used up.
        """
        restarts: list[float] = []
        crashed: subprocess.Popen[bytes] | None = process
        try:
            while True:
                if crashed is not None:
                    while crashed.poll() is None:  # noqa: ASYNC110  # a Popen has no awaitable exit, so it is polled
                        await asyncio.sleep(WATCH_POLL_S)
                    detail = self._exit_detail(crashed.returncode)
                    self._release(crashed)
                    logger.warning("built-in server stopped by itself: %s", detail)
                    self._set("error", detail)
                # else: the last restart failed, and `_launch` has already set the status `error` with its reason
                now = self._clock()
                restarts = [started for started in restarts if now - started < self._restart_window_s]
                if len(restarts) >= len(self._backoff_s):
                    logger.error(
                        "built-in server: %d restarts within %g s, giving up until the model is selected again",
                        len(restarts),
                        self._restart_window_s,
                    )
                    return
                delay = self._backoff_s[len(restarts)]
                restarts.append(now)
                await asyncio.sleep(delay)
                if self._stopped:
                    return
                await self._launch()
                if self._stopped or self.status == "missing":  # the files are gone: only a new choice can help
                    return
                crashed = self._process  # None when the restart failed
        except Exception:  # noqa: BLE001  # the watcher is a bare task; log its failure and say so in the status
            logger.exception("built-in server: the watcher failed")
            self._set("error", "The built-in server watcher failed")

    # -------------------------------------------------------------------- stop

    async def stop(self) -> None:
        """End the server: ask the child to exit, wait 5 s, then kill it. Safe to call again, and from any state."""
        self._stopped = True
        watch, self._watch = self._watch, None
        try:
            if watch is not None:
                watch.cancel()
                await asyncio.wait({watch})  # `wait`, not `wait_for`: this call may itself be cancelled meanwhile
            process = self._process
            if process is not None and process.poll() is None:
                process.terminate()
                deadline = self._clock() + STOP_GRACE_S
                while process.poll() is None and self._clock() < deadline:  # noqa: ASYNC110  # polled, as above
                    await asyncio.sleep(0.05)
        finally:
            # Whatever cut the steps above short, the child does not outlive this call.
            if self._process is not None:
                self._reap(self._process)
            self._discard_temp_log()
            self._set("stopped")

    # ----------------------------------------------------------------- helpers

    def _release(self, process: subprocess.Popen[bytes]) -> None:
        _LIVE.discard(process)
        if self._process is process:
            self._process = None

    def _reap(self, process: subprocess.Popen[bytes]) -> None:
        """Kill `process` if it still runs and wait for it. Synchronous on purpose: it must work inside a cancel."""
        if process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                logger.error("built-in server: process %d did not exit after being killed", process.pid)
        self._release(process)

    def _spawn(self, command: list[str], environment: dict[str, str]) -> subprocess.Popen[bytes]:
        log_file = self._open_log()
        try:
            return subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                env=environment,
                creationflags=_NO_WINDOW,
            )
        finally:
            log_file.close()  # the child holds its own handle

    def _open_log(self) -> IO[bytes]:
        """A new file for this spawn alone: `logs/llama-server-<time>-<random>.log` under the root when that folder exists
        (the newest three are kept), else a temp file that is deleted when the server stops or is started again.

        Nothing else writes it, so the port read from it is this child's own, a restart does not erase the log of the
        crash before it, and two copies of the app in one folder do not share a file."""
        self._discard_temp_log()
        directory = self._log_dir if self._log_dir is not None else (self._root or repo_root()) / "logs"
        if directory.is_dir():
            handle = tempfile.NamedTemporaryFile(
                dir=directory, prefix=time.strftime("llama-server-%Y%m%d-%H%M%S-"), suffix=".log", delete=False
            )
            self._log_path, self._log_is_temp = Path(handle.name), False
            self._prune_logs(directory)
            return handle
        handle = tempfile.NamedTemporaryFile(prefix="llama-server-", suffix=".log", delete=False)
        self._log_path, self._log_is_temp = Path(handle.name), True
        return handle

    def _prune_logs(self, directory: Path) -> None:
        try:
            others = sorted(
                (path for path in directory.glob("llama-server-*.log") if path != self._log_path),
                key=lambda path: (path.stat().st_mtime, path.name),
                reverse=True,
            )
        except OSError as exc:
            logger.debug("built-in server: could not list old logs: %s", exc)
            return
        for old in others[LOGS_KEPT - 1 :]:  # this spawn's own file is the newest of the kept ones
            try:
                old.unlink(missing_ok=True)
            except OSError as exc:  # another copy of the app may still have it open (Windows)
                logger.debug("built-in server: could not remove an old log: %s", exc)

    def _discard_temp_log(self) -> None:
        if self._log_is_temp and self._log_path is not None:
            try:
                self._log_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.debug("built-in server: could not remove its temp log: %s", exc)
            self._log_path, self._log_is_temp = None, False

    def _exit_detail(self, code: int | None) -> str:
        """The exit code and the last line the server wrote. At the server's log level that line holds no request text."""
        last = self._last_log_line()
        return f"The built-in server exited with code {code}" + (f": {last}" if last else "")

    def _last_log_line(self) -> str:
        if self._log_path is None:
            return ""
        try:
            with self._log_path.open("rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(handle.tell() - 4096, 0))
                tail = handle.read().decode("utf-8", errors="replace")
        except OSError as exc:
            logger.debug("built-in server: could not read its log: %s", exc)
            return ""
        lines = [re.sub(r"[\x00-\x1f\x7f]", " ", line).strip() for line in tail.splitlines()]
        lines = [line for line in lines if line]
        return lines[-1][:200] if lines else ""
