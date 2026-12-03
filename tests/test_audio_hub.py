"""AudioHub: one queue and one consumer decide, from the audio alone, when you started and stopped speaking."""

import logging

import numpy as np
import pytest

from fakes import RecordingSocket
from voice_agent.audio.hub import FRAME_SAMPLES, QUEUE_BOUND, AudioHub, to_pcm16
from voice_agent.orchestrator.state_machine import SessionState
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.settings import Settings
from voice_agent.stt.accumulator import SpeechTurnAccumulator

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
