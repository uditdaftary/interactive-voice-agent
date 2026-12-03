"""The built-in model inside the app: it starts in the background, questions are answered from the book until it is
ready, the HUD hears each status change once, a provider or model change stops or restarts it, and no process outlives
the app. Most tests use a stand-in server with no process; the last three spawn the fake llama-server (with the two in
test_builtin_server.py, the five the default suite is allowed)."""

import asyncio
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest
from builtin_fixtures import StubTally, fake_launcher, make_manifest, make_ready_root, pid_alive, until
from fastapi.testclient import TestClient

from fakes import FakeLLM, FakeSearch, FakeTts, PlayerSocket, wait_for_state
from voice_agent.builtin import server as server_module
from voice_agent.builtin.server import BuiltinServer
from voice_agent.server.app import create_app
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.server.narration import NarrationEngine
from voice_agent.settings import Settings

EXTERNAL = {"llm_base_url": "http://127.0.0.1:11434/v1", "llm_model": "own-model", "llm_api_key": "own-key"}


@pytest.fixture(autouse=True)
def quick_polls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "HEALTH_POLL_S", 0.02)
    monkeypatch.setattr(server_module, "WATCH_POLL_S", 0.02)


def make_engine(
    factory: Any, *, provider: str = "builtin", model: str = "tiny", llm: Any = None
) -> tuple[ConnectionManager, NarrationEngine]:
    manager = ConnectionManager()
    settings = replace(Settings.fast(), llm_provider=provider, builtin_model=model, **EXTERNAL)
    engine = NarrationEngine(
        manager, llm_client=llm, settings=settings, tts=FakeTts(), search=FakeSearch(), builtin_factory=factory
    )
    return manager, engine


async def tab(manager: ConnectionManager) -> PlayerSocket:
    socket = PlayerSocket(manager, auto_ack=True)
    await manager.connect(socket)  # type: ignore[arg-type]
    return socket


async def delivered() -> None:
    pending = [task for task in asyncio.all_tasks() if task.get_name() == "broadcast"]
    if pending:
        await asyncio.wait(pending, timeout=5)


def wait_until_ok(engine: NarrationEngine, seconds: float = 20.0) -> None:
    """For a test that is not async: the app runs in the TestClient's own thread, so this only waits for it."""
    deadline = time.monotonic() + seconds
    while engine.statuses().llm_status != "ok":
        assert time.monotonic() < deadline, "the built-in model did not become ready"
        time.sleep(0.02)


# --- start-up ----------------------------------------------------------------------------------------------------------


async def test_starting_with_the_builtin_provider_returns_at_once_and_points_the_client_at_the_server_when_ready() -> None:
    gate = asyncio.Event()
    tally = StubTally(gate=gate)
    manager, engine = make_engine(tally)

    engine.start_builtin_if_selected()  # a plain call: it neither awaits nor blocks on the load
    engine.start_builtin_if_selected()  # and a second call is not a second server
    await until(lambda: tally.servers and tally.servers[0].running)

    assert len(tally.servers) == 1
    assert engine.statuses().llm_status == "loading"
    assert not engine._model_available()
    assert engine.llm.base_url == EXTERNAL["llm_base_url"]  # not pointed at a server that is not answering yet

    gate.set()
    await until(lambda: engine.statuses().llm_status == "ok")

    assert (engine.llm.base_url, engine.llm.api_key, engine.llm.model) == ("http://127.0.0.1:9/tiny", "stub-key", "tiny")
    assert engine._model_available()
    await engine.stop_builtin()
    assert tally.running == []


async def test_another_provider_starts_no_server() -> None:
    tally = StubTally()
    _, engine = make_engine(tally, provider="ollama")

    engine.start_builtin_if_selected()
    await asyncio.sleep(0.05)

    assert tally.servers == []
    assert engine.statuses().llm_status == "ok"


# --- what the HUD is told ----------------------------------------------------------------------------------------------


async def test_the_hud_hears_loading_then_ok_once_each() -> None:
    gate = asyncio.Event()
    tally = StubTally(gate=gate)
    manager, engine = make_engine(tally)
    socket = await tab(manager)
    await manager.send_state_sync(socket)  # type: ignore[arg-type]
    first = socket.messages("state_sync")[-1]
    assert (first["llm_status"], first["llm_provider"]) == ("loading", "builtin")  # a tab that opens while it loads

    engine.start_builtin_if_selected()
    await until(lambda: tally.servers and tally.servers[0].running)
    await delivered()
    assert len(socket.messages("state_sync")) == 1  # nothing changed, so nobody was told again

    gate.set()
    await until(lambda: engine.statuses().llm_status == "ok")
    await delivered()

    assert [message["llm_status"] for message in socket.messages("state_sync")] == ["loading", "ok"]
    await engine.stop_builtin()
    await manager.tasks.cancel_all()


@pytest.mark.parametrize("outcome", ["missing", "error"])
async def test_a_server_that_cannot_start_is_reported_and_questions_fall_back_to_the_book(outcome: str) -> None:
    tally = StubTally(outcome=outcome)
    llm = FakeLLM(tokens=["from the model "])
    manager, engine = make_engine(tally, llm=llm)
    socket = await tab(manager)

    engine.configure_llm(provider="builtin")
    await until(lambda: engine.statuses().llm_status == outcome)
    await delivered()
    assert socket.messages("state_sync")[-1]["llm_status"] == outcome
    assert engine.llm.get_config().get("base_url") is None  # the client was never pointed at it

    engine.ask("who is lucy")
    await wait_for_state(manager.session, "PAUSED")

    assert llm.calls == []  # the model was not asked: the answer came from the passages of the book
    await engine.stop_builtin()
    await manager.tasks.cancel_all()


async def test_a_ready_server_is_asked() -> None:
    tally = StubTally()
    llm = FakeLLM(tokens=["from the model "])
    manager, engine = make_engine(tally, llm=llm)

    engine.configure_llm(provider="builtin")
    await until(lambda: engine.statuses().llm_status == "ok")
    engine.ask("who is lucy")
    await wait_for_state(manager.session, "PAUSED")

    assert len(llm.calls) == 1
    await engine.stop_builtin()
    await manager.tasks.cancel_all()


# --- switching ---------------------------------------------------------------------------------------------------------


async def test_switching_away_stops_the_server_and_restores_the_endpoint_that_was_in_use() -> None:
    tally = StubTally()
    manager, engine = make_engine(tally, provider="ollama")

    engine.configure_llm(provider="builtin", base_url="in-process", api_key="typed-by-mistake", model="whatever")
    await until(lambda: engine.statuses().llm_status == "ok")
    assert (engine.llm.base_url, engine.llm.api_key) == ("http://127.0.0.1:9/tiny", "stub-key")
    assert engine.llm_config()["has_api_key"] is False  # the server's random key is not one the user entered
    # The form is shown the endpoint that comes back with another provider, not the server's own address.
    assert (engine.llm_config()["base_url"], engine.llm_config()["model"]) == (EXTERNAL["llm_base_url"], EXTERNAL["llm_model"])

    engine.configure_llm(provider="ollama")
    await until(lambda: tally.servers[0].stops == 1)

    assert tally.running == []
    assert (engine.llm.provider, engine.llm.base_url, engine.llm.api_key, engine.llm.model) == (
        "ollama",
        EXTERNAL["llm_base_url"],
        EXTERNAL["llm_api_key"],
        EXTERNAL["llm_model"],
    )
    assert engine.statuses().llm_status == "ok"


async def test_applying_the_same_change_twice_does_nothing_the_second_time() -> None:
    """The HUD sends a save over REST and over the WebSocket."""
    tally = StubTally()
    _, engine = make_engine(tally, provider="ollama")

    for _ in range(2):
        engine.configure_llm(provider="builtin", builtin_model="other")
    await until(lambda: engine.statuses().llm_status == "ok")
    engine.configure_llm(provider="builtin", builtin_model="other")
    await asyncio.sleep(0.05)

    assert [server.model_id for server in tally.servers] == ["other"]
    await engine.stop_builtin()


async def test_choosing_another_builtin_model_restarts_the_server() -> None:
    tally = StubTally()
    _, engine = make_engine(tally)
    engine.start_builtin_if_selected()
    await until(lambda: engine.statuses().llm_status == "ok")

    engine.configure_llm(builtin_model="other")
    await until(lambda: len(tally.servers) == 2 and tally.servers[1].status == "ok")

    assert tally.servers[0].stops == 1
    assert [server.model_id for server in tally.servers] == ["tiny", "other"]
    assert engine.llm.model == "other"
    assert engine.llm_config()["builtin_model"] == "other"
    assert tally.most_running == 1
    await engine.stop_builtin()


@pytest.mark.parametrize("outcome", ["missing", "error"])
async def test_choosing_the_builtin_model_again_restarts_a_server_that_is_missing_or_failed(outcome: str) -> None:
    tally = StubTally(outcome=outcome)
    _, engine = make_engine(tally, provider="ollama")
    engine.configure_llm(provider="builtin", builtin_model="tiny")
    await until(lambda: engine.statuses().llm_status == outcome)

    tally.options["outcome"] = "ok"  # the files are there now: `fetch` has run
    engine.configure_llm(provider="builtin", builtin_model="tiny")
    engine.configure_llm(provider="builtin", builtin_model="tiny")  # the same save again, over the WebSocket
    await until(lambda: engine.statuses().llm_status == "ok")
    await asyncio.sleep(0.05)

    assert [server.model_id for server in tally.servers] == ["tiny", "tiny"]  # restarted once, not twice
    assert tally.servers[0].stops == 1
    assert tally.running == [tally.servers[1]]
    await engine.stop_builtin()


async def test_a_save_that_does_not_name_the_builtin_model_leaves_a_failed_server_alone() -> None:
    """A change to web search sends neither the provider nor the model."""
    tally = StubTally(outcome="error")
    _, engine = make_engine(tally)
    engine.start_builtin_if_selected()
    await until(lambda: engine.statuses().llm_status == "error")

    engine.configure_llm(web_search_enabled=False)
    await asyncio.sleep(0.05)

    assert len(tally.servers) == 1
    await engine.stop_builtin()


async def test_changing_the_model_while_another_provider_is_chosen_starts_nothing() -> None:
    tally = StubTally()
    _, engine = make_engine(tally, provider="ollama")

    engine.configure_llm(builtin_model="other")
    await asyncio.sleep(0.05)

    assert tally.servers == []
    assert engine.llm_config()["builtin_model"] == "other"  # remembered for when the built-in provider is chosen


async def test_quick_changes_never_leave_two_servers_or_one_behind() -> None:
    gate = asyncio.Event()
    tally = StubTally(gate=gate)
    _, engine = make_engine(tally, provider="ollama")

    engine.configure_llm(provider="builtin")  # loading, held at its gate
    engine.configure_llm(builtin_model="other")  # replaces it before it ever answered
    engine.configure_llm(builtin_model="tiny")
    engine.configure_llm(provider="ollama")  # and away again
    engine.configure_llm(provider="builtin", builtin_model="other")
    await asyncio.sleep(0.1)
    gate.set()
    await until(lambda: engine.statuses().llm_status == "ok")

    assert tally.most_running == 1
    assert [server.model_id for server in tally.running] == ["other"]
    await engine.stop_builtin()
    assert tally.running == []


def ready(server: Any, name: str) -> None:
    """The server reports `ok` right now, as one does in the moment before the task that stops it gets to run."""
    server.base_url = f"http://127.0.0.1:9/{name}"
    server.api_key = f"{name}-key"
    server._set("ok")


def endpoint(engine: NarrationEngine) -> tuple[str, str, str, str]:
    return (engine.llm.provider, engine.llm.base_url, engine.llm.api_key, engine.llm.model)


async def test_a_server_that_gets_ready_after_the_provider_was_switched_away_never_repoints_the_client() -> None:
    tally = StubTally(gate=asyncio.Event())
    _, engine = make_engine(tally, provider="ollama")
    engine.configure_llm(provider="builtin")
    await until(lambda: tally.servers and tally.servers[0].running)

    engine.configure_llm(provider="openai", base_url="https://api.example.com/v1", api_key="user-key", model="user-model")
    ready(tally.servers[0], "old")  # it got there first: its start has not been cancelled yet
    mine = ("openai", "https://api.example.com/v1", "user-key", "user-model")

    assert endpoint(engine) == mine
    await asyncio.sleep(0.1)
    assert endpoint(engine) == mine
    assert tally.running == []


async def test_a_ready_server_does_not_repoint_a_client_that_is_on_another_provider() -> None:
    """The check on the provider holds even where the server is still the current one."""
    tally = StubTally(gate=asyncio.Event())
    _, engine = make_engine(tally)
    engine.start_builtin_if_selected()
    await until(lambda: tally.servers and tally.servers[0].running)
    engine.llm.update_config(provider="openai", base_url="https://api.example.com/v1", api_key="user-key", model="user-model")

    ready(tally.servers[0], "builtin")

    assert endpoint(engine) == ("openai", "https://api.example.com/v1", "user-key", "user-model")
    await engine.stop_builtin()


async def test_changing_the_model_while_loading_applies_only_the_new_servers_endpoint() -> None:
    gate = asyncio.Event()
    tally = StubTally(gate=gate)
    _, engine = make_engine(tally)
    applied: list[str] = []
    update = engine.llm.update_config

    def record(**fields: Any) -> None:
        if fields.get("base_url"):
            applied.append(fields["base_url"])
        update(**fields)

    engine.llm.update_config = record  # type: ignore[method-assign]
    engine.start_builtin_if_selected()
    await until(lambda: tally.servers and tally.servers[0].running)

    engine.configure_llm(builtin_model="other")
    ready(tally.servers[0], "tiny")  # the first one gets ready after the second was asked for
    gate.set()
    await until(lambda: engine.statuses().llm_status == "ok")

    assert applied == ["http://127.0.0.1:9/other"]
    assert (engine.llm.base_url, engine.llm.api_key, engine.llm.model) == ("http://127.0.0.1:9/other", "stub-key", "other")
    await engine.stop_builtin()


async def test_two_changes_before_either_runs_leave_exactly_the_last_server() -> None:
    tally = StubTally()
    _, engine = make_engine(tally)
    engine.start_builtin_if_selected()
    await until(lambda: engine.statuses().llm_status == "ok")
    first = tally.servers[0]

    engine.configure_llm(builtin_model="other")
    engine.configure_llm(builtin_model="tiny")  # the first change has not run yet
    await until(lambda: len(tally.servers) == 3 and tally.servers[2].status == "ok")

    assert first.stops == 1  # the one that was running is stopped even though the task that replaced it was replaced
    assert not tally.servers[1].started  # the middle one was never started
    assert tally.running == [tally.servers[2]]
    assert tally.most_running == 1
    await engine.stop_builtin()


# --- no process outlives the app ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("held", [True, False], ids=["while loading", "once ready"])
async def test_stopping_the_app_stops_the_server_at_whatever_point_it_is(held: bool) -> None:
    gate = asyncio.Event()
    if not held:
        gate.set()
    tally = StubTally(gate=gate)
    _, engine = make_engine(tally)
    engine.start_builtin_if_selected()
    await until(lambda: tally.servers and (tally.servers[0].running or tally.servers[0].status == "ok"))

    await engine.stop_builtin()

    assert tally.running == []
    await engine.stop_builtin()  # and again: stopping is idempotent


def test_the_app_stops_the_server_when_it_shuts_down_and_never_starts_one_for_another_provider() -> None:
    tally = StubTally()
    settings = replace(Settings.fast(), llm_provider="builtin", builtin_model="tiny")
    app = create_app(settings=settings, tts=FakeTts(), search=FakeSearch(), builtin_factory=tally)

    with TestClient(app):
        engine: NarrationEngine = app.state.narration_engine
        wait_until_ok(engine)
        assert len(tally.running) == 1

    assert tally.running == []

    other = create_app(settings=replace(Settings.fast(), llm_provider="ollama"), tts=FakeTts(), search=FakeSearch(), builtin_factory=tally)
    with TestClient(other):
        pass
    assert len(tally.servers) == 1


# --- /api/config -------------------------------------------------------------------------------------------------------


def test_the_config_route_reports_and_accepts_only_models_the_manifest_lists() -> None:
    tally = StubTally(gate=asyncio.Event())  # never released: no server needs to come up here
    app = create_app(
        settings=replace(Settings.fast(), llm_provider="ollama", builtin_model="tiny"),
        llm_client=FakeLLM(),
        tts=FakeTts(),
        search=FakeSearch(),
        builtin_factory=tally,
    )
    with TestClient(app) as client:
        assert client.get("/api/config").json()["llm"]["builtin_model"] == "tiny"

        assert client.post("/api/config", json={"builtin_model": "gpt-oss-20b"}).status_code == 200
        assert client.get("/api/config").json()["llm"]["builtin_model"] == "gpt-oss-20b"

        assert client.post("/api/config", json={"builtin_model": "not-listed"}).status_code == 422
        assert client.get("/api/config").json()["llm"]["builtin_model"] == "gpt-oss-20b"  # a rejected body applies nothing


def test_choosing_the_builtin_provider_in_the_form_ignores_the_endpoint_it_sends() -> None:
    llm = FakeLLM()
    tally = StubTally(gate=asyncio.Event())
    app = create_app(
        settings=replace(Settings.fast(), llm_provider="ollama"), llm_client=llm, tts=FakeTts(), search=FakeSearch(), builtin_factory=tally
    )
    with TestClient(app) as client:
        reply = client.post(
            "/api/config",
            json={"provider": "builtin", "base_url": "http://example.com/v1", "model": "typed", "api_key": "typed-key", "builtin_model": "qwen3.5-4b"},
        )

        assert reply.status_code == 200
        deadline = time.monotonic() + 5
        while not tally.servers and time.monotonic() < deadline:
            time.sleep(0.02)  # the server is started by a background task
        assert llm.get_config().get("base_url") is None
        assert llm.api_key != "typed-key"
        assert (llm.get_config()["provider"], len(tally.servers)) == ("builtin", 1)

    assert tally.running == []


# --- with the fake llama-server (three spawns) -------------------------------------------------------------------------


@pytest.fixture
def real_factory(tmp_path: Path) -> Any:
    manifest = make_manifest()
    root = make_ready_root(tmp_path / "repo", manifest)

    def build(model_id: str) -> BuiltinServer:
        return BuiltinServer(
            model_id,
            backend="cpu",
            start_timeout_s=20.0,
            root=root,
            manifest=manifest,
            launcher=fake_launcher(),
            log_dir=root,
        )

    return build


def test_the_app_runs_the_server_answers_through_it_and_leaves_no_process_behind(real_factory: Any) -> None:
    settings = replace(Settings.fast(), llm_provider="builtin", builtin_model="tiny")
    app = create_app(settings=settings, tts=FakeTts(), search=FakeSearch(), builtin_factory=real_factory)

    with TestClient(app) as client:
        engine: NarrationEngine = app.state.narration_engine
        wait_until_ok(engine)
        server = engine._builtin
        assert server is not None and server.pid is not None
        pid, base_url, key = server.pid, str(engine.llm.base_url), str(engine.llm.api_key)

        assert client.post("/api/ask", json={"query": "who is lucy"}).status_code == 200
        body = {"model": "tiny", "messages": [{"role": "user", "content": "hi"}]}
        right = httpx.post(f"{base_url}/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
        wrong = httpx.post(f"{base_url}/chat/completions", json=body, headers={"Authorization": "Bearer not-the-key"})
        none = httpx.post(f"{base_url}/chat/completions", json=body)
        assert (right.status_code, wrong.status_code, none.status_code) == (200, 401, 401)
        assert right.json()["choices"][0]["message"]["content"] == "Fake answer."
        assert pid_alive(pid)

    assert not pid_alive(pid)  # the app's shutdown stopped it


async def test_a_model_change_replaces_the_process_and_a_provider_switch_ends_it(real_factory: Any) -> None:
    manager, engine = make_engine(real_factory)
    engine.start_builtin_if_selected()
    try:
        await until(lambda: engine.statuses().llm_status == "ok", seconds=30)
        first = engine._builtin
        assert first is not None and first.pid is not None
        first_pid = first.pid

        answer = [token async for token in engine.llm.stream_generate([{"role": "user", "content": "hi"}])]
        assert "".join(answer) == "Fake answer."  # the engine's own client, through the key the supervisor made

        engine.configure_llm(builtin_model="other")
        await until(lambda: engine._builtin is not first and engine._builtin is not None and engine._builtin.status == "ok", seconds=30)
        second = engine._builtin
        assert second is not None and second.pid is not None and second.pid != first_pid
        second_pid = second.pid  # the server forgets its pid once it has stopped
        assert not pid_alive(first_pid)

        engine.configure_llm(provider="ollama")
        await until(lambda: engine._builtin is None and not pid_alive(second_pid), seconds=30)  # it is let go, then stopped
        assert engine.llm.base_url == EXTERNAL["llm_base_url"]
    finally:
        await engine.stop_builtin()
        await manager.tasks.cancel_all()
