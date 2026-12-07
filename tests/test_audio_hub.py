"""AudioHub: one queue and one consumer decide, from the audio alone, when you started and stopped speaking."""

import asyncio
import logging
import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from fakes import FakeDriver, FakeInputStream, RecordingSocket
from voice_agent.audio import hub as hub_module
from voice_agent.audio import hybrid
from voice_agent.audio.hub import QUEUE_BOUND, AudioHub, normalize_audio, to_pcm16
from voice_agent.orchestrator.state_machine import SessionState
from voice_agent.server import connection_manager as manager_module
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.settings import Settings
from voice_agent.stt.accumulator import SpeechTurnAccumulator
from voice_agent.vad.energy_vad import VAD_FRAME_SAMPLES as FRAME_SAMPLES

FRAME_BYTES = FRAME_SAMPLES * 2


def pcm(rms: float, frames: int = 1, hz: float = 300.0, start_frame: int = 0) -> bytes:
    """`frames` 30 ms frames of 16 kHz speech-band tone at `rms`, as 16-bit PCM. 0.0 is silence."""
    n = np.arange(start_frame * FRAME_SAMPLES, (start_frame + frames) * FRAME_SAMPLES)
    return to_pcm16((np.sin(2 * np.pi * hz * n / 16000) * rms * np.sqrt(2)).astype(np.float32))


QUIET_VOICE = 0.010  # the quietest voice the pipeline has always taken
SPEECH = 0.05


class Rig:
    def __init__(self, hub: AudioHub, manager: ConnectionManager, utterances: list[bytes]) -> None:
        self.hub, self.manager, self.utterances = hub, manager, utterances

    async def send(self, audio: bytes) -> None:
        self.hub.feed_browser(audio)
        await self.hub.idle()

    @property
    def state(self) -> str:
        return self.manager.state


@pytest.fixture
async def rig() -> Rig:
    manager = ConnectionManager(session=SessionState(listen_deadline_s=30.0, followup_window_s=30.0))
    utterances: list[bytes] = []
    hub = AudioHub(manager, settings=Settings(), on_utterance=utterances.append)
    hub.start()
    yield Rig(hub, manager, utterances)
    await hub.close()
    manager.session.transition("PAUSED", "test over")  # stops the deadline timer
    await manager.tasks.cancel_all()


# --- a start of speech ---------------------------------------------------------------------------------------------


async def test_speech_over_the_narration_barges_in_after_two_frames(rig: Rig) -> None:
    rig.manager.session.transition("NARRATING", "test")

    await rig.send(pcm(QUIET_VOICE, 1))
    assert rig.state == "NARRATING"  # one loud frame is a click, not a voice
    assert rig.manager.generation == 0

    await rig.send(pcm(QUIET_VOICE, 1, start_frame=1))
    assert rig.state == "LISTENING"
    assert rig.manager.generation == 1  # exactly one barge-in

    await rig.send(pcm(QUIET_VOICE, 10, start_frame=2))
    assert rig.manager.generation == 1  # the same stretch of speech does not barge in again


class PerfClock:
    """`time.perf_counter` that moves only when the test says so, for the hub (which stamps a chunk when it is put)
    and the manager (which measures to the event)."""

    def __init__(self, now: float) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


async def test_a_barge_in_from_an_onset_is_measured_from_the_chunk_that_completed_it(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = PerfClock(100.0)
    monkeypatch.setattr(hub_module, "time", SimpleNamespace(perf_counter=clock))
    monkeypatch.setattr(manager_module, "time", SimpleNamespace(perf_counter=clock))
    tab = RecordingSocket()
    await rig.manager.connect(tab)  # type: ignore[arg-type]
    rig.manager.session.transition("NARRATING", "test")

    rig.hub.feed_browser(pcm(QUIET_VOICE, 1))  # the first loud frame, queued at 100.000
    clock.now = 100.040
    rig.hub.feed_browser(pcm(QUIET_VOICE, 1, start_frame=1))  # the second completes the onset, queued at 100.040
    clock.now = 100.0425  # the consumer reaches it 2.5 ms later
    await rig.hub.idle()
    await tab.wait_until(lambda: bool(tab.messages("barge_in")))

    assert tab.messages("barge_in")[0]["detect_to_send_ms"] == pytest.approx(2.5, abs=0.01)
    assert rig.manager.get_state_sync_message().detect_to_send_ms == pytest.approx(2.5, abs=0.01)


async def test_a_push_to_talk_barge_in_has_no_onset_to_measure_from(rig: Rig) -> None:
    tab = RecordingSocket()
    await rig.manager.connect(tab)  # type: ignore[arg-type]
    rig.manager.session.transition("NARRATING", "test")

    rig.manager.trigger_barge_in()  # what a Speak press does

    await tab.wait_until(lambda: bool(tab.messages("barge_in")))
    assert tab.messages("barge_in")[0]["detect_to_send_ms"] is None


async def test_speech_over_a_reply_barges_in(rig: Rig) -> None:
    rig.manager.session.transition("REPLYING", "test")
    await rig.send(pcm(SPEECH, 3))
    assert rig.state == "LISTENING"
    assert rig.manager.generation == 1


async def test_speech_while_paused_does_nothing(rig: Rig) -> None:
    await rig.send(pcm(SPEECH, 10))
    assert rig.state == "PAUSED"
    assert rig.manager.generation == 0


async def test_speech_while_listening_starts_the_turn_without_a_barge_in(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    generation = rig.manager.generation

    await rig.send(pcm(SPEECH, 4))

    assert rig.manager.accumulator.is_speaking
    assert rig.manager.generation == generation
    assert rig.utterances == []


async def test_a_tone_below_the_speech_level_never_barges_in(rig: Rig) -> None:
    rig.manager.session.transition("NARRATING", "test")
    await rig.send(pcm(0.003, 60))
    assert rig.state == "NARRATING"


# --- the end of a turn ---------------------------------------------------------------------------------------------


async def test_the_turn_ends_after_exactly_47_silent_frames(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    await rig.send(pcm(0.0, 5))  # the lead-in, kept as pre-roll
    await rig.send(pcm(SPEECH, 10, start_frame=5))

    await rig.send(pcm(0.0, 46))
    assert rig.utterances == []  # 1,380 ms of silence is a pause

    await rig.send(pcm(0.0, 1))
    assert len(rig.utterances) == 1  # 1,410 ms is the end
    assert len(rig.utterances[0]) == (5 + 10 + 47) * FRAME_BYTES  # lead-in, speech and the silence that ended it


async def test_a_pause_shorter_than_the_turn_end_does_not_split_the_turn(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    await rig.send(pcm(SPEECH, 10))
    await rig.send(pcm(0.0, 30))
    await rig.send(pcm(SPEECH, 10, start_frame=40))
    await rig.send(pcm(0.0, 47))

    assert len(rig.utterances) == 1
    assert len(rig.utterances[0]) == (10 + 30 + 10 + 47) * FRAME_BYTES


async def test_a_barge_in_turn_keeps_the_frames_before_the_onset(rig: Rig) -> None:
    """The first word lives in the pre-roll: the barge-in keeps it, so the turn starts with the audio before the detector
    was sure."""
    rig.manager.session.transition("NARRATING", "test")
    await rig.send(pcm(0.0, 4))
    await rig.send(pcm(SPEECH, 8, start_frame=4))
    await rig.send(pcm(0.0, 47))

    assert len(rig.utterances) == 1
    assert len(rig.utterances[0]) == (4 + 8 + 47) * FRAME_BYTES


async def test_the_deadline_is_extended_while_the_user_speaks(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    extended: list[int] = []
    rig.manager.session.extend_deadline = lambda: extended.append(1)  # type: ignore[method-assign]  # watching the call
    await rig.send(pcm(0.0, 5))
    assert extended == []

    await rig.send(pcm(SPEECH, 5, start_frame=5))
    assert extended  # the wait must not end on someone who is talking


async def test_a_held_turn_does_not_end_on_silence(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    rig.manager.session.hold_deadline(30.0)  # push-to-talk
    await rig.send(pcm(SPEECH, 10))
    await rig.send(pcm(0.0, 120))  # nearly four seconds of pause

    assert rig.utterances == []
    assert rig.manager.accumulator.is_speaking


async def test_the_hub_uses_the_managers_accumulator(rig: Rig) -> None:
    """A barge-in, the follow-up window and an owner change all act on the manager's accumulator."""
    mine = SpeechTurnAccumulator()
    rig.manager.accumulator = mine
    rig.manager.session.enter_listening("test")

    await rig.send(pcm(SPEECH, 3))

    assert mine.is_speaking


# --- the frames themselves -----------------------------------------------------------------------------------------


async def test_chunks_of_any_size_are_cut_into_whole_30_ms_frames(rig: Rig) -> None:
    seen: list[int] = []
    real = rig.hub.vad.process_frame

    def spy(frame: np.ndarray) -> bool:
        seen.append(len(frame))
        return real(frame)

    rig.hub.vad.process_frame = spy  # type: ignore[method-assign]  # watching the call
    chunk = pcm(0.0, 2)[: 683 * 2]  # what a 48 kHz browser tab sends: 2048 samples down to 683
    for _ in range(4):
        await rig.send(chunk)

    assert seen == [FRAME_SAMPLES] * 5  # 2732 samples are five frames and a remainder


async def test_a_stray_byte_and_another_sample_rate_are_taken(rig: Rig) -> None:
    seen: list[int] = []
    real = rig.hub.vad.process_frame

    def spy(frame: np.ndarray) -> bool:
        seen.append(len(frame))
        return real(frame)

    rig.hub.vad.process_frame = spy  # type: ignore[method-assign]  # watching the call
    rig.hub.feed_browser(pcm(0.0, 2) + b"")  # an odd byte count: the half sample is dropped
    rig.hub.feed_browser(np.zeros(720, dtype="<i2").tobytes(), sample_rate=24000)  # 30 ms at 24 kHz is one frame at 16 kHz
    await rig.hub.idle()

    assert seen == [FRAME_SAMPLES] * 3


# --- the queue -----------------------------------------------------------------------------------------------------


def test_the_queue_holds_two_hundred_chunks_by_default() -> None:
    assert QUEUE_BOUND == 200


async def test_a_full_queue_drops_the_oldest_and_warns_once_a_minute(caplog: pytest.LogCaptureFixture) -> None:
    now = [100.0]
    manager = ConnectionManager()
    hub = AudioHub(manager, settings=Settings(), on_utterance=lambda _: None, queue_bound=5, clock=lambda: now[0])
    # The consumer is not started: the queue only fills.
    with caplog.at_level(logging.WARNING, logger="voice_agent.audio.hub"):
        for index in range(8):
            hub.feed_browser(bytes([index, 0]) * 4)
        assert hub.pending == 5
        assert hub.dropped == 3
        kept = [hub._queue.get_nowait().data[0] for _ in range(5)]
        assert kept == [3, 4, 5, 6, 7]  # the oldest three went

        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1

        now[0] += 61.0
        for index in range(6):
            hub.feed_browser(bytes([index, 0]) * 4)
        assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 2  # a minute later it says so again


# --- when things go wrong ------------------------------------------------------------------------------------------


async def test_a_bad_chunk_does_not_stop_the_consumer(rig: Rig, caplog: pytest.LogCaptureFixture) -> None:
    real = rig.hub.vad.process_frame
    calls = [0]

    def sometimes_broken(frame: np.ndarray) -> bool:
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("detector exploded")
        return real(frame)

    rig.hub.vad.process_frame = sometimes_broken  # type: ignore[method-assign]  # the failure is the test
    rig.manager.session.transition("NARRATING", "test")

    with caplog.at_level(logging.ERROR, logger="voice_agent.audio.hub"):
        await rig.send(pcm(SPEECH, 1))  # this frame fails
        await rig.send(pcm(SPEECH, 4, start_frame=1))  # and the next ones are still heard

    assert rig.state == "LISTENING"
    failures = [r for r in caplog.records if r.exc_info and r.exc_info[0] is RuntimeError]
    assert len(failures) == 1  # logged with its traceback


async def test_a_failing_turn_handler_does_not_stop_the_consumer(caplog: pytest.LogCaptureFixture) -> None:
    manager = ConnectionManager(session=SessionState(listen_deadline_s=30.0, followup_window_s=30.0))

    def broken(utterance: bytes) -> None:
        raise RuntimeError("handler exploded")

    hub = AudioHub(manager, settings=Settings(), on_utterance=broken)
    hub.start()
    manager.session.enter_listening("test")
    with caplog.at_level(logging.ERROR, logger="voice_agent.audio.hub"):
        hub.feed_browser(pcm(SPEECH, 10) + pcm(0.0, 47))
        await hub.idle()
        hub.feed_browser(pcm(0.0, 3))
        await hub.idle()

    assert any(r.exc_info and r.exc_info[0] is RuntimeError for r in caplog.records)
    await hub.close()
    manager.session.transition("PAUSED", "test over")


async def test_close_cancels_the_consumer_and_a_second_close_is_harmless() -> None:
    manager = ConnectionManager()
    hub = AudioHub(manager, settings=Settings(), on_utterance=lambda _: None)
    hub.start()
    task = hub._task
    assert task is not None and not task.done()

    await hub.close()
    await hub.close()

    assert task.cancelled()


async def test_start_twice_runs_one_consumer() -> None:
    hub = AudioHub(ConnectionManager(), settings=Settings(), on_utterance=lambda _: None)
    hub.start()
    first = hub._task
    hub.start()
    assert hub._task is first
    await hub.close()


# --- order ---------------------------------------------------------------------------------------------------------


async def test_a_marker_runs_after_the_audio_put_before_it(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    seen: list[bool] = []
    rig.hub.feed_browser(pcm(SPEECH, 6))
    rig.hub.run_in_order(lambda: seen.append(rig.manager.accumulator.is_speaking))
    await rig.hub.idle()

    assert seen == [True]  # the end of a turn never overtakes the audio before it


async def test_a_marker_flushes_the_frame_in_progress_of_a_held_turn(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    rig.manager.session.hold_deadline(30.0)
    flushed: list[bytes | None] = []
    rig.hub.feed_browser(pcm(SPEECH, 2) + pcm(SPEECH, 1)[:200])  # two frames and 100 samples
    rig.hub.run_in_order(lambda: flushed.append(rig.manager.accumulator.flush()))
    await rig.hub.idle()

    assert flushed[0] is not None
    assert len(flushed[0]) == 2 * FRAME_BYTES + 200  # the tail of the last word is not lost


async def test_a_new_epoch_drops_what_was_queued_before_it(rig: Rig) -> None:
    rig.manager.session.transition("NARRATING", "test")
    rig.hub.feed_browser(pcm(SPEECH, 6))  # from the old source: not processed yet
    rig.hub.new_epoch()
    await rig.hub.idle()

    assert rig.state == "NARRATING"  # none of it was heard
    rig.hub.feed_browser(pcm(SPEECH, 6))
    await rig.hub.idle()
    assert rig.state == "LISTENING"


async def test_a_change_of_owner_ends_the_old_owners_audio(rig: Rig) -> None:
    rig.manager.attach_hub(rig.hub)
    first, second = RecordingSocket(), RecordingSocket()
    await rig.manager.connect(first)  # type: ignore[arg-type]
    await rig.manager.connect(second)  # type: ignore[arg-type]
    rig.manager.session.transition("NARRATING", "test")

    rig.hub.feed_browser(pcm(SPEECH, 6))  # the first tab's speech, not yet processed
    rig.manager.claim_ownership(second, explicit=True)  # type: ignore[arg-type]
    await rig.hub.idle()

    assert rig.state == "NARRATING"  # the new owner did not hear it


# --- sample scaling ------------------------------------------------------------------------------------------------


def rms_of(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


@pytest.mark.parametrize("peak", [1, 20, 200, 256, 257, 1000, 20000])
def test_a_host_block_keeps_its_level_whatever_its_size(peak: int) -> None:
    """The host stream delivers int16 shaped (480, 1). The scale comes from the type, so a quiet room (peak under 256)
    is not read as full-scale speech."""
    rng = np.random.default_rng(1)
    block = rng.integers(-peak, peak + 1, size=(480, 1)).astype(np.int16)

    normalized = normalize_audio(block)

    assert normalized.shape == (480,)
    assert rms_of(normalized) == pytest.approx(rms_of(block) / 32768.0, rel=1e-4)


def test_a_quiet_int16_block_reads_about_minus_49_dbfs() -> None:
    rng = np.random.default_rng(2)
    block = rng.integers(-200, 201, size=(480, 1)).astype(np.int16)

    assert 0.003 < rms_of(normalize_audio(block)) < 0.0045  # 200 / sqrt(3) / 32768 = 0.0035


@pytest.mark.parametrize(
    ("block", "full_scale"),
    [
        (np.full((480, 2), 16384, dtype=np.int16), 32768.0),  # two channels are mixed down
        (np.full((2, 480), 16384, dtype=np.int16), 32768.0),  # channels first
        (np.full(480, 2**30, dtype=np.int32), 2.0**31),
        (np.full(480, 192, dtype=np.uint8), 128.0),  # 8-bit audio is centred on 128
    ],
)
def test_every_integer_type_is_scaled_by_its_own_full_scale(block: np.ndarray, full_scale: float) -> None:
    normalized = normalize_audio(block)

    assert normalized.shape == (480,)
    assert normalized == pytest.approx(0.5, abs=1e-6)


def test_float_audio_is_not_rescaled_by_its_size() -> None:
    """A float block is already in [-1, 1]; numbers that look int16-sized are clipped, not divided down."""
    assert normalize_audio(np.full(480, 0.25, dtype=np.float32)) == pytest.approx(0.25)
    assert normalize_audio(np.full(480, 300.0, dtype=np.float32)) == pytest.approx(1.0)


async def test_a_quiet_host_stream_never_starts_a_barge_in() -> None:
    """The review's scenario: host source, quiet room, blocks of int16 (480, 1) with a peak of 200."""
    driver = FakeDriver()
    rig = host_rig(driver)
    await rig.hub.set_source("host")
    rig.manager.session.transition("NARRATING", "test")
    rng = np.random.default_rng(3)
    stream = driver.streams[0]

    for _ in range(100):  # three seconds of room noise
        await deliver(rig, stream, rng.integers(-200, 201, size=(480, 1)).astype(np.int16))

    assert rig.state == "NARRATING"
    assert rig.manager.generation == 0
    await finish(rig)


# --- the meter -----------------------------------------------------------------------------------------------------


async def test_vad_events_go_out_at_most_ten_times_a_second_to_every_tab() -> None:
    now = [0.0]
    manager = ConnectionManager()
    tab_a, tab_b = RecordingSocket(), RecordingSocket()
    await manager.connect(tab_a)  # type: ignore[arg-type]
    await manager.connect(tab_b)  # type: ignore[arg-type]
    hub = AudioHub(manager, settings=Settings(), on_utterance=lambda _: None, clock=lambda: now[0])
    hub.start()

    for index in range(100):  # three seconds of frames
        now[0] = index * 0.03
        hub.feed_browser(pcm(SPEECH if index % 2 else 0.0, 1, start_frame=index))
        await hub.idle()  # the consumer reads the clock as each frame is handled, so one at a time
    await tab_a.wait_until(lambda: len(tab_a.messages("vad_event")) >= 25)
    await tab_b.wait_until(lambda: len(tab_b.messages("vad_event")) >= 25)

    events = tab_a.messages("vad_event")
    assert len(events) == 25  # a frame comes every 30 ms, so one in four passes the 100 ms spacing: 8 a second, never more
    assert set(events[0]) >= {"speech_active", "dbfs", "noise_floor_dbfs", "threshold_dbfs"}
    assert len(tab_b.messages("vad_event")) == len(events)
    await hub.close()
    manager.session.transition("PAUSED", "test over")
    await manager.tasks.cancel_all()


async def test_no_vad_events_are_built_with_nobody_connected(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[object] = []
    monkeypatch.setattr(rig.manager, "broadcast_json_sync", lambda message, loop=None: sent.append(message))
    await rig.send(pcm(SPEECH, 10))
    assert sent == []


# --- the host microphone -------------------------------------------------------------------------------------------


def block(rms: float, index: int = 0) -> np.ndarray:
    """One 30 ms block as the driver delivers it: int16, shape (480, 1)."""
    return np.frombuffer(pcm(rms, 1, start_frame=index), dtype="<i2").reshape(-1, 1).copy()


def host_rig(driver: FakeDriver, errors: list[str] | None = None) -> Rig:
    manager = ConnectionManager(session=SessionState(listen_deadline_s=30.0, followup_window_s=30.0))
    utterances: list[bytes] = []
    hub = AudioHub(
        manager,
        settings=Settings(),
        on_utterance=utterances.append,
        on_mic_error=(errors if errors is not None else []).append,
        host_stream_factory=driver,
    )
    manager.attach_hub(hub)
    hub.start()
    return Rig(hub, manager, utterances)


async def finish(rig: Rig) -> None:
    await rig.hub.close()
    rig.manager.session.transition("PAUSED", "test over")
    await rig.manager.tasks.cancel_all()


async def deliver(rig: Rig, stream: FakeInputStream, data: np.ndarray) -> None:
    """What the driver's thread does, from this thread, and then the loop gets to run what it was handed."""
    stream.callback(data, len(data), None, None)
    await asyncio.sleep(0)
    await rig.hub.idle()


async def test_the_host_stream_is_opened_at_16k_mono_in_30_ms_blocks() -> None:
    driver = FakeDriver()
    rig = host_rig(driver)

    assert await rig.hub.set_source("host") == "host"

    (stream,) = driver.streams
    assert stream.started
    assert (stream.kwargs["samplerate"], stream.kwargs["channels"], stream.kwargs["blocksize"]) == (16000, 1, 480)
    assert rig.hub.source == "host"
    await finish(rig)


async def test_a_failed_host_open_reports_mic_error_and_stays_on_the_browser(caplog: pytest.LogCaptureFixture) -> None:
    errors: list[str] = []
    rig = host_rig(FakeDriver(fail=OSError("no input device")), errors)
    rig.manager.session.transition("NARRATING", "test")

    with caplog.at_level(logging.WARNING, logger="voice_agent.audio.hub"):
        effective = await rig.hub.set_source("host")

    assert effective == "browser"
    assert rig.hub.source == "browser"
    assert len(errors) == 1 and "no input device" in errors[0]
    assert any(r.levelno == logging.WARNING and "host microphone" in r.getMessage() for r in caplog.records)
    # Nothing was made up in its place: the browser microphone is still the one heard, and silence stays silence.
    await rig.send(pcm(0.0, 20))
    assert rig.state == "NARRATING"
    await rig.send(pcm(SPEECH, 3))
    assert rig.state == "LISTENING"
    await finish(rig)


async def test_the_manager_tells_every_tab_and_keeps_the_setting_on_browser() -> None:
    rig = host_rig(FakeDriver(fail=OSError("no input device")))
    tab = RecordingSocket()
    await rig.manager.connect(tab)  # type: ignore[arg-type]
    rig.hub._on_mic_error = rig.manager.announce_mic_error

    assert await rig.manager.switch_mic_source("host") == "browser"
    await tab.wait_until(lambda: bool(tab.messages("mic_error")))

    assert rig.manager.mic_source == "browser"
    assert "no input device" in tab.messages("mic_error")[0]["detail"]
    await finish(rig)


async def test_a_host_stream_that_opens_is_recorded_as_the_source() -> None:
    rig = host_rig(FakeDriver())
    assert await rig.manager.switch_mic_source("host") == "host"
    assert rig.manager.mic_source == "host"
    await finish(rig)


async def test_host_speech_over_the_narration_barges_in_and_browser_audio_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()
    rig = host_rig(driver)
    rig.manager.session.transition("NARRATING", "test")
    await rig.hub.set_source("host")

    await rig.send(pcm(SPEECH, 6))  # the page's microphone while the host one is the source: not heard
    assert rig.state == "NARRATING"

    await deliver(rig, driver.streams[0], block(SPEECH, 0))
    await deliver(rig, driver.streams[0], block(SPEECH, 1))
    assert rig.state == "LISTENING"
    assert rig.manager.generation == 1
    await finish(rig)


async def test_the_callback_only_hands_the_block_to_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = FakeDriver()
    rig = host_rig(driver)
    await rig.hub.set_source("host")
    loop = asyncio.get_running_loop()
    calls: list[tuple[int, Any]] = []
    real = loop.call_soon_threadsafe

    def spy(callback: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append((threading.get_ident(), callback))
        return real(callback, *args, **kwargs)

    monkeypatch.setattr(loop, "call_soon_threadsafe", spy)
    data = block(SPEECH)
    thread = threading.Thread(target=driver.streams[0].callback, args=(data, 480, None, None))
    thread.start()
    thread.join()

    assert [ident for ident, _ in calls] == [thread.ident]  # one call, made on the driver's thread
    assert rig.hub.pending == 0  # and nothing was queued, framed or judged on that thread
    assert rig.hub.vad.is_speech is False
    await asyncio.sleep(0)
    await rig.hub.idle()
    await finish(rig)


async def test_a_copy_of_the_block_is_queued_not_the_drivers_buffer() -> None:
    """The driver reuses its buffer for the next block as soon as the callback returns."""
    driver = FakeDriver()
    rig = host_rig(driver)
    await rig.hub.set_source("host")
    data = block(SPEECH)
    driver.streams[0].callback(data, 480, None, None)
    data[:] = 0  # the driver's next block overwrites it
    await asyncio.sleep(0)

    queued = rig.hub._queue.get_nowait()
    assert np.any(queued.data != 0)
    rig.hub._queue.task_done()
    await finish(rig)


async def test_switching_while_the_host_feeds_takes_under_a_second_and_leaves_no_old_audio() -> None:
    """M17: a switch finishes within 1 s, and no block of the source that was left is processed after it."""
    driver = FakeDriver()
    rig = host_rig(driver)
    loop = asyncio.get_running_loop()
    seen: list[int] = []
    real = rig.hub.vad.process_frame
    enough = asyncio.Event()

    def spy(frame: np.ndarray) -> bool:
        seen.append(1)
        if len(seen) >= 5:
            enough.set()
        return real(frame)

    rig.hub.vad.process_frame = spy  # type: ignore[method-assign]  # counting the calls
    await rig.hub.set_source("host")

    stop = threading.Event()
    drained = asyncio.Event()
    delivered = [0]
    after_switch = threading.Event()
    target = [0]

    def feeder() -> None:
        """The driver's thread: keeps calling every stream's callback, including those already closed."""
        data = block(SPEECH)
        while not stop.is_set():
            for stream in list(driver.streams):
                stream.callback(data, 480, None, None)
            delivered[0] += 1
            if target[0] and delivered[0] >= target[0]:
                after_switch.set()
                loop.call_soon_threadsafe(drained.set)  # runs after every callback handed over before it
                target[0] = 0
            stop.wait(0.0005)

    thread = threading.Thread(target=feeder)
    thread.start()
    try:
        async with asyncio.timeout(5):
            await enough.wait()  # the host is really feeding

        started = time.perf_counter()
        assert await rig.hub.set_source("browser") == "browser"
        assert await rig.hub.set_source("host") == "host"
        assert await rig.hub.set_source("browser") == "browser"
        elapsed = time.perf_counter() - started
        await rig.hub.idle()
        heard_at_switch = len(seen)

        target[0] = delivered[0] + 50  # let the old streams' callbacks go on for fifty more rounds
        async with asyncio.timeout(5):
            await drained.wait()
        await rig.hub.idle()
    finally:
        stop.set()
        thread.join()

    assert elapsed < 1.0
    assert len(seen) == heard_at_switch  # not one frame of the old source after the switch
    assert all(stream.closed for stream in driver.streams[:-1]) and driver.streams[-1].closed
    await finish(rig)


async def test_switching_to_the_source_already_heard_changes_nothing_and_an_unknown_one_is_refused() -> None:
    driver = FakeDriver()
    rig = host_rig(driver)
    epoch = rig.hub.epoch
    assert await rig.hub.set_source("browser") == "browser"
    assert rig.hub.epoch == epoch and driver.streams == []

    with pytest.raises(ValueError, match="telepathy"):
        await rig.hub.set_source("telepathy")
    await finish(rig)


async def test_closing_the_hub_closes_the_host_stream_and_cancels_the_consumer() -> None:
    driver = FakeDriver()
    rig = host_rig(driver)
    await rig.hub.set_source("host")
    task = rig.hub._task
    assert task is not None

    await rig.hub.close()

    stream = driver.streams[0]
    assert stream.stopped and stream.closed  # no PortAudio stream left open
    assert task.cancelled()
    rig.manager.session.transition("PAUSED", "test over")


async def test_a_stream_that_will_not_stop_is_still_closed_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    driver = FakeDriver()
    rig = host_rig(driver)
    await rig.hub.set_source("host")

    def refuses() -> None:
        raise RuntimeError("device busy")

    driver.streams[0].stop = refuses  # type: ignore[method-assign]  # the failure is the test
    with caplog.at_level(logging.WARNING, logger="voice_agent.audio.hybrid"):
        await rig.hub.close()

    assert driver.streams[0].closed
    assert any(r.exc_info and r.exc_info[0] is RuntimeError for r in caplog.records)
    rig.manager.session.transition("PAUSED", "test over")


async def test_a_stream_that_fails_to_start_is_released_and_reported() -> None:
    class Failing(FakeInputStream):
        def start(self) -> None:
            raise OSError("exclusive mode")

    streams: list[Failing] = []

    def factory(**kwargs: Any) -> Failing:
        streams.append(Failing(**kwargs))
        return streams[-1]

    errors: list[str] = []
    manager = ConnectionManager()
    hub = AudioHub(manager, settings=Settings(), on_utterance=lambda _: None, on_mic_error=errors.append, host_stream_factory=factory)

    assert await hub.set_source("host") == "browser"
    assert streams[0].closed  # not left open
    assert "exclusive mode" in errors[0]


async def test_a_60_ms_click_in_the_followup_window_is_not_a_turn(rig: Rig) -> None:
    """The review's scenario: LISTENING, a knock on the desk that passes the onset, then quiet. Nothing is sent to the
    recognizer."""
    rig.manager.session.enter_listening("test")
    await rig.send(pcm(0.0, 40))
    await rig.send(pcm(SPEECH, 2, start_frame=40))  # 60 ms
    await rig.send(pcm(0.0, 50))

    assert rig.utterances == []
    assert not rig.manager.accumulator.is_speaking


async def test_a_short_word_is_still_a_turn(rig: Rig) -> None:
    rig.manager.session.enter_listening("test")
    await rig.send(pcm(0.0, 10))
    await rig.send(pcm(SPEECH, 6, start_frame=10))  # 180 ms
    await rig.send(pcm(0.0, 50))

    assert len(rig.utterances) == 1


async def test_a_host_status_warning_does_not_hide_a_processing_failure_that_follows(caplog: pytest.LogCaptureFixture) -> None:
    """On the host microphone an input overflow is logged once a minute. A turn that then fails inside the consumer must
    still be logged: the two lines have their own allowance."""
    driver = FakeDriver()
    manager = ConnectionManager(session=SessionState(listen_deadline_s=30.0, followup_window_s=30.0))

    def broken(utterance: bytes) -> None:
        raise RuntimeError("handler exploded")

    hub = AudioHub(manager, settings=Settings(), on_utterance=broken, host_stream_factory=driver)
    manager.attach_hub(hub)
    hub.start()
    rig = Rig(hub, manager, [])
    await hub.set_source("host")
    manager.session.enter_listening("test")
    stream = driver.streams[0]

    with caplog.at_level(logging.WARNING, logger="voice_agent.audio.hub"):
        stream.callback(block(0.0), 480, None, "input overflow")  # the driver reports a status
        await asyncio.sleep(0)
        for index in range(10):
            await deliver(rig, stream, block(SPEECH, index))
        for index in range(10, 60):
            await deliver(rig, stream, block(0.0, index))  # the turn ends, and the handler fails

    assert any("input overflow" in record.getMessage() for record in caplog.records)
    assert any(record.exc_info and record.exc_info[0] is RuntimeError for record in caplog.records)
    await finish(rig)


def test_the_default_stream_is_looked_up_when_the_stream_is_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    """A bridge built before a test patched `sounddevice` (the module-level app is one) still opens what is patched."""
    bridge = hybrid.HybridMicrophoneBridge()  # no factory given: the default
    driver = FakeDriver()
    monkeypatch.setattr(hybrid, "_sounddevice_input_stream", driver)

    bridge.open(object(), lambda block, status: None)  # type: ignore[arg-type]

    assert len(driver.streams) == 1 and driver.streams[0].started
    bridge.close()
    assert driver.streams[0].closed


async def test_a_host_open_that_finishes_after_close_began_is_closed_too() -> None:
    """Shutdown while a switch to the host is still inside the driver's open: the stream it opens must not outlive
    the hub."""
    gate, entered = threading.Event(), threading.Event()
    streams: list[FakeInputStream] = []

    def slow_open(**kwargs: Any) -> FakeInputStream:
        entered.set()
        assert gate.wait(5), "the test never let the open finish"
        streams.append(FakeInputStream(**kwargs))
        return streams[-1]

    rig = host_rig(slow_open)  # type: ignore[arg-type]
    switching = asyncio.create_task(rig.hub.set_source("host"))
    await asyncio.to_thread(entered.wait, 5)

    closing = asyncio.create_task(rig.hub.close())
    await asyncio.sleep(0.05)
    assert not closing.done()  # it waits for the open

    gate.set()
    await asyncio.wait([switching, closing], timeout=5)

    assert switching.done() and closing.done()
    assert streams[0].stopped and streams[0].closed
    rig.manager.session.transition("PAUSED", "test over")


async def test_a_closed_hub_refuses_a_switch_and_opens_nothing() -> None:
    driver = FakeDriver()
    rig = host_rig(driver)
    await rig.hub.close()

    with pytest.raises(RuntimeError, match="closed"):
        await rig.hub.set_source("host")

    assert driver.streams == []
    rig.manager.session.transition("PAUSED", "test over")


async def test_a_switch_in_the_middle_of_a_turn_drops_the_half_turn_of_the_old_source() -> None:
    """LISTENING, the user is mid-question on the browser microphone, and the source becomes the host: the half
    question is not kept to be glued in front of the next one."""
    rig = host_rig(FakeDriver())
    rig.manager.session.enter_listening("test")
    await rig.send(pcm(0.0, 5))
    await rig.send(pcm(SPEECH, 6, start_frame=5))
    assert rig.manager.accumulator.is_speaking

    await rig.hub.set_source("host")

    assert not rig.manager.accumulator.is_speaking
    assert rig.manager.accumulator.flush() is None
    assert rig.manager.accumulator._pre_roll_buffer == []  # the old source's lead-in goes with it
    await finish(rig)


def test_each_shared_constant_has_one_definition() -> None:
    """The frame size, the microphone sources and the listening states are defined once and imported where used."""
    from typing import get_args

    from voice_agent.audio import hub as hub_module
    from voice_agent.orchestrator import state_machine
    from voice_agent.server import connection_manager, schemas

    assert FRAME_SAMPLES == 480 and not hasattr(hub_module, "FRAME_SAMPLES") and not hasattr(hybrid, "BLOCK_SAMPLES")
    assert schemas.MicSource is hub_module.MicSource and hub_module.MIC_SOURCES == get_args(schemas.MicSource)
    assert connection_manager.LISTENING_STATES is state_machine.LISTENING_STATES
