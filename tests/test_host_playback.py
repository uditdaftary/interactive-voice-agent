"""Narration and replies through the host's speakers: the cursor follows the stream's playhead, a segment is done when
the speakers have played it, and a barge-in or a pause drains the buffer once and reports what it dropped."""

import asyncio
import dataclasses
import logging
import threading
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from fakes import SAMPLES_PER_WORD, FakeLLM, FakeOutputDriver, FakeSearch, RecordingSocket, WavTts, spoken_samples, wav_bytes
from voice_agent.audio.host_output import OUTPUT_SAMPLE_RATE, HostAudioOutput
from voice_agent.server import connection_manager as manager_module
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.server.narration import NarrationEngine
from voice_agent.settings import Settings
from voice_agent.tts.word_times import word_start_times

FIRST = "alpha beta gamma delta"  # four words, so 0.8 s of audio
SECOND = "epsilon zeta"
BOOK = [FIRST, SECOND]


clip_samples = spoken_samples


def word_positions(text: str) -> list[int]:
    """Where each word of `text` starts in the buffer, measured from its clip's first sample."""
    seconds = len(text.split()) * SAMPLES_PER_WORD / OUTPUT_SAMPLE_RATE
    return [round(start * OUTPUT_SAMPLE_RATE) for start in word_start_times(text.split(), seconds)]


async def until(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    """Yield to the loop until `condition()` holds: what is awaited is the decode thread and the stream's callbacks, which
    set no event of their own. No time is slept; each turn only lets the loop run what it has been handed."""
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110  # nothing to wait on but the loop itself
            await asyncio.sleep(0)


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.fixture(autouse=True)
def host_clips_are_never_paced_by_the_clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The clip's words and its end come from the speakers' playhead. The loop's own timer is what a browser clip uses, and a
    host clip that reaches it would pass these tests by waiting long enough instead of by following the stream."""
    uses: list[float] = []

    async def clock_wait(moment: float, done: object) -> bool:
        uses.append(moment)
        raise AssertionError("a host clip was paced by the loop's clock")

    monkeypatch.setattr(NarrationEngine, "_wait_until", staticmethod(clock_wait))
    yield
    assert uses == [], "a host clip was paced by the loop's clock, not by the speakers' playhead"


@dataclass
class Rig:
    manager: ConnectionManager
    engine: NarrationEngine
    output: HostAudioOutput
    driver: FakeOutputDriver
    tab: RecordingSocket
    drains: list[Any]

    @property
    def stream(self) -> Any:
        return self.driver.stream

    def pull(self, frames: int) -> np.ndarray:
        return self.stream.pull(frames)


async def open_rig(book: list[str] = BOOK, *, queue_seconds: float | None = None, connected: bool = True) -> Rig:
    manager = ConnectionManager()
    driver = FakeOutputDriver()
    output = HostAudioOutput(stream_factory=driver, **({} if queue_seconds is None else {"queue_seconds": queue_seconds}))
    manager.attach_host_output(output)
    engine = NarrationEngine(
        manager, llm_client=FakeLLM(), settings=Settings.fast(), tts=WavTts(), search=FakeSearch(), initial_sentences=book
    )
    tab = RecordingSocket()
    if connected:
        await manager.connect(tab)  # type: ignore[arg-type]
    assert await manager.switch_audio_output("host") == "host"
    drains: list[Any] = []
    real_drain = output.drain

    def counting_drain() -> Any:
        report = real_drain()
        drains.append(report)
        return report

    output.drain = counting_drain  # type: ignore[method-assign]  # the count is the test's evidence of "once"
    return Rig(manager, engine, output, driver, tab, drains)


@pytest.fixture
async def rig() -> AsyncIterator[Rig]:
    made = await open_rig()
    yield made
    made.manager.session.transition("PAUSED", "test over")
    await made.manager.tasks.cancel_all()
    await made.output.close()


async def start_and_queue(rig: Rig) -> None:
    """Narrate, and wait until both sentences are in the buffer: the one that plays and the one queued behind it."""
    rig.engine.start_narration()
    await until(lambda: rig.manager.host_clip(2) is not None)


# --- following the playhead ---------------------------------------------------------------------------------------


async def test_the_cursor_goes_to_a_word_when_the_stream_has_played_up_to_it(rig: Rig) -> None:
    await start_and_queue(rig)
    starts = word_positions(FIRST)
    await until(lambda: rig.engine.current_word_idx == 0 and len(rig.tab.messages("cursor_update")) >= 2)

    rig.pull(starts[1] - 1)
    await settle()
    assert rig.engine.current_word_idx == 0  # one sample short of the second word

    rig.pull(1)
    await until(lambda: rig.engine.current_word_idx == 1)

    rig.pull(starts[3] - starts[1])
    await until(lambda: rig.engine.current_word_idx == 3)
    assert rig.engine.current_sentence_idx == 0


async def test_the_cursor_waits_for_a_stream_that_is_not_pulling(rig: Rig) -> None:
    """Nothing here is paced by a clock: a stalled stream holds the cursor where it is."""
    await start_and_queue(rig)
    await settle()
    before = len(rig.tab.messages("cursor_update"))

    for _ in range(20):
        await settle()

    assert len(rig.tab.messages("cursor_update")) == before
    assert rig.engine.current_word_idx == 0


async def test_a_segment_is_done_when_the_stream_has_played_its_last_sample(rig: Rig) -> None:
    await start_and_queue(rig)
    first_length = len(clip_samples(FIRST))

    rig.pull(first_length - 1)
    await settle()
    assert rig.engine.current_sentence_idx == 0 and len(rig.manager.playback) == 2

    rig.pull(1)
    await until(lambda: rig.engine.current_sentence_idx == 1)
    assert len(rig.manager.playback) == 1  # the first segment was resolved and consumed; the second is playing


async def test_every_segment_is_resolved_once_when_played_and_never_when_dropped(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved: list[tuple[int, bool]] = []
    real = rig.manager.playback.acknowledge

    def counting(connection: object, segment_id: int, generation: int) -> bool:
        resolved.append((segment_id, real(connection, segment_id, generation)))
        return resolved[-1][1]

    monkeypatch.setattr(rig.manager.playback, "acknowledge", counting)
    await start_and_queue(rig)

    rig.pull(len(clip_samples(FIRST)) + 100)
    await until(lambda: rig.engine.current_sentence_idx == 1)
    assert resolved == [(1, True)]

    rig.manager.stop_audio()  # the second clip is dropped: its segment is released with False, never acknowledged
    await settle()
    assert resolved == [(1, True)]


async def test_a_whole_book_plays_out_in_order_and_once() -> None:
    rig = await open_rig(["one two", "three four", "five six"])
    try:
        rig.engine.start_narration()
        heard: list[np.ndarray] = []
        async with asyncio.timeout(10):
            while rig.engine.current_sentence_idx < 2 or rig.engine.current_word_idx < 1:
                heard.append(rig.pull(2400))
                await settle()
        played = np.concatenate(heard)
        expected = np.concatenate([clip_samples(text) for text in ["one two", "three four", "five six"]])
        # Every sample is non-zero, so what is not silence is what was played: a prefix of the book, in order, once.
        assert np.array_equal(played[played != 0], expected[: np.count_nonzero(played)])
        assert np.count_nonzero(played) > len(clip_samples("one two")) * 2
    finally:
        rig.manager.session.transition("PAUSED", "test over")
        await rig.manager.tasks.cancel_all()
        await rig.output.close()


async def test_nothing_waits_for_a_browser_in_host_mode() -> None:
    rig = await open_rig(connected=False)  # nobody is connected, and the speakers still take the clip
    try:
        segment = await rig.manager.send_audio(wav_bytes(clip_samples("one two")))
        assert segment is not None and rig.manager.host_clip(segment) is not None
        assert np.array_equal(rig.pull(len(clip_samples("one two"))), clip_samples("one two"))
    finally:
        await rig.output.close()


# --- replies ----------------------------------------------------------------------------------------------------


async def test_a_spoken_reply_ends_when_the_speakers_have_played_it(rig: Rig) -> None:
    speaking = asyncio.create_task(rig.engine._speak("one two three"))
    await until(lambda: rig.manager.host_clip(1) is not None)
    length = len(clip_samples("one two three"))

    rig.pull(length - 1)
    await settle()
    assert not speaking.done()

    rig.pull(1)
    async with asyncio.timeout(5):
        await speaking


# --- stopping ---------------------------------------------------------------------------------------------------


async def test_a_barge_in_drains_once_and_reports_what_it_dropped_and_how_long_it_took(rig: Rig) -> None:
    await start_and_queue(rig)
    queued = len(clip_samples(FIRST)) + len(clip_samples(SECOND))
    rig.pull(SAMPLES_PER_WORD)  # one word has been played

    rig.manager.trigger_barge_in()

    assert len(rig.drains) == 1
    state = rig.manager.get_state_sync_message()
    assert state.flushed_ms == pytest.approx((queued - SAMPLES_PER_WORD) * 1000 / OUTPUT_SAMPLE_RATE, abs=0.01)
    assert state.stop_latency_ms is not None and 0.0 <= state.stop_latency_ms < 50.0
    assert rig.manager.state == "LISTENING"
    tail = rig.pull(SAMPLES_PER_WORD)
    assert np.count_nonzero(tail) <= 48  # the fade-out and silence: nothing of the cut clips is played


async def test_a_pause_drains_once_and_reports_the_same_numbers(rig: Rig) -> None:
    await start_and_queue(rig)
    rig.pull(2 * SAMPLES_PER_WORD)

    rig.engine.pause_narration()

    assert len(rig.drains) == 1
    state = rig.manager.get_state_sync_message()
    assert state.flushed_ms is not None and state.flushed_ms > 0.0
    assert state.stop_latency_ms is not None
    assert rig.manager.state == "PAUSED"


async def test_a_pause_tells_every_tab_the_numbers_its_drain_measured(rig: Rig) -> None:
    """A barge-in measures before the session moves, so the move's state_sync carries the numbers. A pause moves first and
    drains after, and the host has no browser to report back, so the server sends the numbers itself."""
    await start_and_queue(rig)
    rig.pull(2 * SAMPLES_PER_WORD)

    rig.engine.pause_narration()

    def last_sync() -> dict[str, Any]:
        return rig.tab.messages("state_sync")[-1]

    await rig.tab.wait_until(lambda: last_sync()["state"] == "PAUSED" and last_sync()["flushed_ms"] is not None, timeout_s=2)
    assert last_sync()["flushed_ms"] == rig.manager.get_state_sync_message().flushed_ms
    assert last_sync()["stop_latency_ms"] is not None


async def test_a_stop_with_nothing_playing_reports_no_numbers(rig: Rig) -> None:
    rig.manager.trigger_barge_in()

    state = rig.manager.get_state_sync_message()
    assert (state.flushed_ms, state.stop_latency_ms) == (None, None)


async def test_a_later_stop_replaces_the_numbers_of_an_earlier_one(rig: Rig) -> None:
    await start_and_queue(rig)
    rig.manager.trigger_barge_in()
    first = rig.manager.get_state_sync_message().flushed_ms
    assert first is not None and first > 0

    await rig.engine.handle_user_interruption("pause")  # a typed pause: the session pauses, with nothing left to drop

    assert rig.manager.get_state_sync_message().flushed_ms == first  # an empty drain is not a measurement


async def test_the_clip_of_an_old_generation_never_reaches_the_buffer(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    entered, gate = threading.Event(), threading.Event()
    real = manager_module.decode_clip

    def held_decode(data: bytes, sample_rate: int) -> np.ndarray:
        entered.set()
        assert gate.wait(5), "the test never released the decode"
        return real(data, sample_rate)

    monkeypatch.setattr(manager_module, "decode_clip", held_decode)
    sending = asyncio.create_task(rig.manager.send_audio(wav_bytes(clip_samples("one two three four"))))
    await asyncio.to_thread(entered.wait, 5)

    rig.manager.stop_audio()  # a pause while the clip is still being decoded
    gate.set()

    async with asyncio.timeout(5):
        assert await sending is None
    assert np.all(rig.pull(SAMPLES_PER_WORD) == 0)
    assert len(rig.manager.playback) == 0


async def test_a_barge_in_while_a_long_clip_waits_for_room_drops_the_rest_of_it() -> None:
    rig = await open_rig(queue_seconds=0.1)  # room for 2400 samples
    try:
        long_clip = wav_bytes(clip_samples("a b c d e f g h i j"))
        sending = asyncio.create_task(rig.manager.send_audio(long_clip))
        await until(lambda: rig.output.is_playing())
        rig.pull(480)
        await settle()
        assert not sending.done()  # waiting for room

        rig.manager.trigger_barge_in()

        async with asyncio.timeout(5):
            assert await sending is None
        assert np.count_nonzero(np.concatenate([rig.pull(480) for _ in range(20)])) <= 48
        assert len(rig.manager.playback) == 0
    finally:
        await rig.output.close()


async def test_a_clip_that_cannot_be_decoded_is_skipped_with_a_warning(rig: Rig, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="voice_agent.server.connection_manager"):
        segment = await rig.manager.send_audio(b"this is not audio" * 20)

    assert segment is None
    assert any("could not be decoded" in record.getMessage() for record in caplog.records)
    assert np.all(rig.pull(480) == 0)


async def test_a_new_owner_does_not_restart_audio_that_is_not_theirs(rig: Rig) -> None:
    await start_and_queue(rig)
    other = RecordingSocket()
    await rig.manager.connect(other)  # type: ignore[arg-type]

    rig.manager.claim_ownership(other, explicit=True)  # type: ignore[arg-type]
    await settle()

    assert rig.drains == [] and rig.manager.state == "NARRATING"
    assert np.all(rig.pull(480) != 0)  # still playing the same clip


async def test_a_stream_that_stops_pulling_without_a_word_pauses_narration_instead_of_waiting_for_ever() -> None:
    """Some drivers stop calling back when a device goes, and never say so. The clip is waited for like the browser's: past
    its length and `playback_ack_timeout_s`, and then the session pauses and says why."""
    rig = await open_rig(["one"])  # one word, 0.2 s
    rig.engine.settings = dataclasses.replace(rig.engine.settings, playback_ack_timeout_s=0.05)
    try:
        rig.engine.start_narration()
        await until(lambda: rig.manager.host_clip(1) is not None)

        await until(lambda: rig.manager.state == "PAUSED", timeout_s=3.0)  # nothing is ever pulled from the stream

        await rig.tab.wait_until(lambda: any(message.get("detail") == "playback stalled" for message in rig.tab.messages("error")))
        await until(lambda: rig.manager.tasks.get("narration") is None)
    finally:
        rig.manager.session.transition("PAUSED", "test over")
        await rig.manager.tasks.cancel_all()
        await rig.output.close()
