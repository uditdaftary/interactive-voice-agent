"""The audio output and host output settings: read at start, changed at run time through `/api/config` and the WebSocket,
shown in every `state_sync`, and a host output that cannot be opened is reported and leaves the browser in place."""

import dataclasses
import logging
from collections.abc import Iterator
from typing import NamedTuple

import pytest
from fastapi.testclient import TestClient

from fakes import FakeDriver, FakeOutputDriver, FakeSearch, FakeTts, RecordingSocket, receive_event
from voice_agent.server.app import create_app
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.settings import Settings


class Rig(NamedTuple):
    client: TestClient
    manager: ConnectionManager
    output: FakeOutputDriver


def build(settings: Settings | None = None, output: FakeOutputDriver | None = None) -> tuple[ConnectionManager, FakeOutputDriver, object]:
    manager = ConnectionManager()
    output = output or FakeOutputDriver()
    app = create_app(
        connection_manager=manager,
        settings=settings or Settings.fast(),
        tts=FakeTts(),
        search=FakeSearch(),
        host_stream_factory=FakeDriver(),
        host_output_stream_factory=output,
    )
    return manager, output, app


@pytest.fixture
def rig() -> Iterator[Rig]:
    manager, output, app = build()
    with TestClient(app) as client:  # type: ignore[arg-type]
        yield Rig(client, manager, output)


def test_the_defaults_are_the_browser_and_speakers_and_every_state_sync_carries_them(rig: Rig) -> None:
    with rig.client.websocket_connect("/ws") as ws:
        first = ws.receive_json()

    assert (first["audio_output"], first["host_output"]) == ("browser", "speakers")
    config = rig.client.get("/api/config").json()["voice"]
    assert (config["audio_output"], config["host_output"]) == ("browser", "speakers")


def test_the_environment_settings_are_where_the_session_starts() -> None:
    settings = dataclasses.replace(Settings.fast(), host_output="headset")
    manager, _, app = build(settings)

    with TestClient(app):  # type: ignore[arg-type]
        assert (manager.audio_output, manager.host_output) == ("browser", "headset")


def test_a_start_on_the_host_opens_the_stream_with_the_app_and_closes_it_with_the_app() -> None:
    manager, output, app = build(dataclasses.replace(Settings.fast(), audio_output="host"))

    with TestClient(app):  # type: ignore[arg-type]
        assert manager.audio_output == "host"
        assert len(output.streams) == 1 and output.stream.started and not output.stream.closed

    assert output.stream.stopped and output.stream.closed


def test_a_start_on_a_host_that_cannot_be_opened_is_on_the_browser_and_says_so(caplog: pytest.LogCaptureFixture) -> None:
    manager, output, app = build(
        dataclasses.replace(Settings.fast(), audio_output="host"), FakeOutputDriver(fail=OSError("no output device"))
    )

    with caplog.at_level(logging.WARNING, logger="voice_agent.server.connection_manager"):
        with TestClient(app):  # type: ignore[arg-type]
            assert manager.audio_output == "browser"

    assert any("no output device" in record.getMessage() and record.levelno == logging.WARNING for record in caplog.records)


def test_the_config_endpoint_switches_the_output_and_closes_the_stream_on_the_way_back(rig: Rig) -> None:
    posted = rig.client.post("/api/config", json={"audio_output": "host"})

    assert posted.status_code == 200 and posted.json()["voice"]["audio_output"] == "host"
    assert rig.manager.audio_output == "host"
    assert len(rig.output.streams) == 1 and rig.output.stream.started and not rig.output.stream.closed

    rig.client.post("/api/config", json={"audio_output": "browser"})

    assert rig.manager.audio_output == "browser"
    assert rig.output.stream.stopped and rig.output.stream.closed


def test_switching_to_the_output_already_in_use_opens_nothing_more(rig: Rig) -> None:
    rig.client.post("/api/config", json={"audio_output": "host"})
    rig.client.post("/api/config", json={"audio_output": "host"})

    assert len(rig.output.streams) == 1


def test_the_config_endpoint_sets_the_host_output_without_touching_the_device(rig: Rig) -> None:
    posted = rig.client.post("/api/config", json={"host_output": "headset"})

    assert posted.status_code == 200 and posted.json()["voice"]["host_output"] == "headset"
    assert rig.manager.host_output == "headset" and rig.output.streams == []


@pytest.mark.parametrize(
    "bad_field",
    [{"audio_output": "mock"}, {"audio_output": ""}, {"audio_output": "speakers"}, {"host_output": "host"}, {"host_output": "earbuds"}],
)
def test_a_bad_output_value_is_rejected_and_applies_nothing(rig: Rig, bad_field: dict[str, str]) -> None:
    resp = rig.client.post("/api/config", json={"cadence": 1.5, **bad_field})

    assert resp.status_code == 422
    assert rig.manager.cadence == 1.0
    assert (rig.manager.audio_output, rig.manager.host_output) == ("browser", "speakers")


def test_the_websocket_sets_both_outputs_and_every_tab_is_told(rig: Rig) -> None:
    with rig.client.websocket_connect("/ws") as ws, rig.client.websocket_connect("/ws") as other:
        ws.receive_json()
        other.receive_json()

        ws.send_json({"type": "set_host_output", "output": "headset"})
        assert receive_event(ws)["host_output"] == "headset"
        assert receive_event(other)["host_output"] == "headset"

        ws.send_json({"type": "set_audio_output", "output": "host"})
        told = receive_event(other)
        while told["type"] != "state_sync" or told["audio_output"] != "host":
            told = receive_event(other)
        assert told["host_output"] == "headset"
    assert rig.manager.audio_output == "host"


@pytest.mark.parametrize(
    "message",
    [{"type": "set_audio_output", "output": "mock"}, {"type": "set_audio_output"}, {"type": "set_host_output", "output": "host"}],
)
def test_a_bad_output_message_gets_an_error_and_changes_nothing(rig: Rig, message: dict[str, str]) -> None:
    with rig.client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json(message)
        reply = receive_event(ws)

    assert reply["type"] == "error"
    assert (rig.manager.audio_output, rig.manager.host_output) == ("browser", "speakers")


def test_a_host_output_that_cannot_be_opened_is_reported_to_every_tab_and_the_browser_stays() -> None:
    manager, output, app = build(output=FakeOutputDriver(fail=OSError("no output device")))
    with TestClient(app) as client, client.websocket_connect("/ws") as ws, client.websocket_connect("/ws") as other:  # type: ignore[arg-type]
        ws.receive_json()
        other.receive_json()

        posted = client.post("/api/config", json={"audio_output": "host"})

        assert posted.status_code == 200 and posted.json()["voice"]["audio_output"] == "browser"
        for tab in (ws, other):
            error = receive_event(tab)
            while error["type"] != "output_error":
                error = receive_event(tab)
            assert "no output device" in error["detail"]
    assert manager.audio_output == "browser" and output.streams == []


async def test_a_manager_with_no_host_output_attached_refuses_the_host_and_says_so() -> None:
    manager = ConnectionManager()
    tab = RecordingSocket()
    await manager.connect(tab)  # type: ignore[arg-type]

    assert await manager.switch_audio_output("host") == "browser"
    await tab.wait_until(lambda: bool(tab.messages("output_error")))

    assert "no host audio output" in tab.messages("output_error")[0]["detail"]


async def test_an_unknown_output_is_a_programming_error_not_a_setting() -> None:
    with pytest.raises(ValueError, match="unknown audio output"):
        await ConnectionManager().switch_audio_output("mock")
    with pytest.raises(ValueError, match="unknown host output"):
        ConnectionManager().set_host_output("earbuds")
