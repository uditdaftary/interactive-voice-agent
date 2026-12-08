"""Switching the audio output while the session runs: what was playing stops as a pause stops it, narration goes on from the
cursor through the new output with no clip played twice, and a device that disappears pauses the session with a message."""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from fakes import FakeLLM, FakeOutputDriver, FakeSearch, PlayerSocket, WavTts, spoken_samples, wav_bytes
from voice_agent.audio.host_output import HostAudioOutput
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.server.narration import RESUME_PRE_ROLL_WORDS, NarrationEngine
from voice_agent.settings import Settings

LONG = " ".join(f"w{index}" for index in range(12))  # twelve words
BOOK = [LONG, "last one here"]


async def until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Yield to the loop until `condition()` holds: what is awaited is a decode thread and the stream's callbacks, which
    set no event of their own. No time is slept."""
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110  # nothing to wait on but the loop itself
            await asyncio.sleep(0)


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@dataclass
class Rig:
    manager: ConnectionManager
    engine: NarrationEngine
    output: HostAudioOutput
    driver: FakeOutputDriver
    tab: PlayerSocket
    drains: list[Any]

    def pull(self, frames: int) -> np.ndarray:
        return self.driver.stream.pull(frames)


async def build(driver: FakeOutputDriver | None = None, *, queue_seconds: float | None = None) -> Rig:
    manager = ConnectionManager()
    driver = driver or FakeOutputDriver()
    output = HostAudioOutput(stream_factory=driver, **({} if queue_seconds is None else {"queue_seconds": queue_seconds}))
    manager.attach_host_output(output)
    engine = NarrationEngine(
        manager, llm_client=FakeLLM(), settings=Settings.fast(), tts=WavTts(), search=FakeSearch(), initial_sentences=BOOK
    )
    tab = PlayerSocket(manager)
    await manager.connect(tab)  # type: ignore[arg-type]
    drains: list[Any] = []
    real_drain = output.drain

    def counting_drain() -> Any:
        drains.append(None)
        return real_drain()

    output.drain = counting_drain  # type: ignore[method-assign]  # the count is the test's evidence of "once"
    return Rig(manager, engine, output, driver, tab, drains)


@pytest.fixture
async def rig() -> AsyncIterator[Rig]:
    made = await build()
    yield made
    made.manager.session.transition("PAUSED", "test over")
    await made.manager.tasks.cancel_all()
    await made.output.close()


async def test_browser_to_host_mid_narration_restarts_from_the_cursor_and_plays_nothing_twice(rig: Rig) -> None:
    rig.engine.start_narration()
    await rig.tab.wait_for_clips(2)  # the browser has the sentence that plays and the one queued behind it
    clips_before = len(rig.tab.clips)

    assert await rig.manager.switch_audio_output("host") == "host"

    await rig.tab.wait_until(lambda: bool(rig.tab.messages("audio_stop")))
    stop = rig.tab.messages("audio_stop")[-1]
    assert stop["generation"] == rig.manager.generation  # the browser's clips were stopped as a pause stops them
    await until(lambda: rig.output.is_playing())
    assert len(rig.tab.clips) == clips_before  # and nothing more went to the browser
    assert rig.manager.state == "NARRATING"
    heard = rig.pull(len(spoken_samples(LONG)))
    assert np.array_equal(heard, spoken_samples(LONG))  # the sentence, once, from the speakers


async def test_host_to_browser_mid_sentence_restarts_a_few_words_back_and_stops_the_speakers_once(rig: Rig) -> None:
    await rig.manager.switch_audio_output("host")
    rig.engine.start_narration()
    await until(lambda: rig.manager.host_clip(2) is not None)
    positions_per_word = len(spoken_samples(LONG)) // 12
    rig.pull(8 * positions_per_word + 1)
    await until(lambda: rig.engine.current_word_idx >= 8)
    cursor = rig.engine.current_word_idx
    rig.drains.clear()

    assert await rig.manager.switch_audio_output("browser") == "browser"

    assert len(rig.drains) == 1
    await rig.tab.wait_for_clips(1)
    segment = rig.tab.messages("audio_segment")[-1]
    assert segment["sentence_idx"] == 0 and segment["first_word"] == cursor - RESUME_PRE_ROLL_WORDS
    assert np.count_nonzero(rig.pull(4800)) <= 48  # the speakers are cut, and the stream is closed
    assert rig.driver.stream.stopped and rig.driver.stream.closed
    assert rig.manager.audio_output == "browser"


async def test_a_switch_while_paused_starts_nothing(rig: Rig) -> None:
    assert await rig.manager.switch_audio_output("host") == "host"
    await settle()

    assert rig.manager.state == "PAUSED" and rig.tab.clips == [] and not rig.output.is_playing()


async def test_a_switch_during_a_reply_ends_the_wait_for_the_clip_that_was_stopped(rig: Rig) -> None:
    await rig.manager.switch_audio_output("host")
    speaking = asyncio.create_task(rig.engine._speak("one two three"))
    await until(lambda: rig.manager.host_clip(1) is not None)

    await rig.manager.switch_audio_output("browser")

    async with asyncio.timeout(5):
        await speaking  # the reply goes on without the clip; it does not wait for a stream that is closed
    assert rig.tab.clips == []  # and the clip was not sent again to the browser


async def test_a_switch_to_a_host_that_cannot_be_opened_leaves_the_narration_alone() -> None:
    rig = await build(FakeOutputDriver(fail=OSError("no output device")))
    try:
        rig.engine.start_narration()
        await rig.tab.wait_for_clips(2)
        generation = rig.manager.generation

        assert await rig.manager.switch_audio_output("host") == "browser"
        await rig.tab.wait_until(lambda: bool(rig.tab.messages("output_error")))

        assert rig.manager.generation == generation and rig.tab.messages("audio_stop") == []
        assert rig.manager.state == "NARRATING" and len(rig.tab.clips) == 2
    finally:
        rig.manager.session.transition("PAUSED", "test over")
        await rig.manager.tasks.cancel_all()


async def test_a_device_that_disappears_pauses_the_session_with_a_message_and_returns_to_the_browser(rig: Rig) -> None:
    await rig.manager.switch_audio_output("host")
    rig.engine.start_narration()
    await until(lambda: rig.manager.host_clip(2) is not None)
    rig.pull(2400)

    rig.driver.stream.lose()  # the headset was pulled out

    await until(lambda: rig.driver.stream.closed)
    assert rig.manager.audio_output == "browser" and rig.manager.state == "PAUSED"
    await rig.tab.wait_until(lambda: bool(rig.tab.messages("output_error")))
    assert "stopped" in rig.tab.messages("output_error")[0]["detail"]
    assert rig.manager.tasks.get("narration") is None


async def test_a_device_that_disappears_tells_every_tab_the_output_is_the_browser_again(rig: Rig) -> None:
    """The HUD shows the output from the state it is sent: with no state_sync after the fall back, its choice would
    still read "host" while the page is the one that plays."""
    await rig.manager.switch_audio_output("host")
    await rig.manager.broadcast_state()
    assert rig.tab.messages("state_sync")[-1]["audio_output"] == "host"

    rig.driver.stream.lose()

    await rig.tab.wait_until(lambda: rig.tab.messages("state_sync")[-1]["audio_output"] == "browser", timeout_s=2)


async def test_a_clip_waiting_for_room_when_the_device_disappears_is_released() -> None:
    rig = await build(queue_seconds=0.1)
    try:
        await rig.manager.switch_audio_output("host")
        sending = asyncio.create_task(rig.manager.send_audio(wav_bytes(spoken_samples("a b c d e f g h"))))
        await until(lambda: rig.output.is_playing())
        rig.pull(480)
        await settle()
        assert not sending.done()

        rig.driver.stream.lose()

        async with asyncio.timeout(5):
            assert await sending is None
        await until(lambda: rig.manager.audio_output == "browser")
    finally:
        rig.manager.session.transition("PAUSED", "test over")
        await rig.manager.tasks.cancel_all()
        await rig.output.close()


async def test_a_second_switch_to_the_same_output_changes_nothing(rig: Rig) -> None:
    await rig.manager.switch_audio_output("host")
    generation = rig.manager.generation

    assert await rig.manager.switch_audio_output("host") == "host"

    assert rig.manager.generation == generation and len(rig.driver.streams) == 1
