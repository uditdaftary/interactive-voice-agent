"""The speech accumulator never holds more than one bounded turn, and only captures while listening (H3)."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakes import FakeLLM, FakeSearch, FakeTts, receive_event, wait_until
from voice_agent.server.app import create_app
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.stt.accumulator import MAX_UTTERANCE_S, PRE_ROLL_S, SpeechTurnAccumulator

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
CAP_BYTES = int(MAX_UTTERANCE_S * BYTES_PER_SECOND)
PRE_ROLL_BYTES = int(PRE_ROLL_S * BYTES_PER_SECOND)


def tone(duration_s: float, amplitude: int) -> bytes:
    samples = int(duration_s * SAMPLE_RATE)
    wave = np.sin(2 * np.pi * 440 * np.arange(samples) / SAMPLE_RATE) * amplitude
    return wave.astype(np.int16).tobytes()


FRAME_30MS = tone(0.03, 16000)
LOUD_20MS = tone(0.02, 16000)
QUIET_20MS = tone(0.02, 20)  # far below what the detector calls speech


def buffered_bytes(acc: SpeechTurnAccumulator) -> dict[str, int]:
    return {
        "speech": sum(len(chunk) for chunk in acc._speech_buffer),
        "pre_roll": sum(len(chunk) for chunk in acc._pre_roll_buffer),
    }


def test_constants_match_the_documented_budgets() -> None:
    assert MAX_UTTERANCE_S == 30.0
    assert PRE_ROLL_S == 1.0


def test_buffers_bounded_over_an_hour_while_disarmed() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    acc.disarm()

    for _ in range(int(3600 / 0.02)):
        assert acc.feed(LOUD_20MS, True) is None

    sizes = buffered_bytes(acc)
    assert sizes["speech"] == 0
    assert sizes["pre_roll"] <= PRE_ROLL_BYTES
    assert not acc.is_speaking


def test_buffers_bounded_over_an_hour_of_unbroken_speech() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    utterances: list[bytes] = []
    largest = 0
    # Half-second chunks carry the same hour of audio in a fifth of the feed calls; the 30 s cap is still exactly 60
    # whole chunks, so every cut lands on the cap.
    half_second_chunk = tone(0.5, 16000)

    for _ in range(int(3600 / 0.5)):
        utterance = acc.feed(half_second_chunk, True)
        if utterance is not None:
            utterances.append(utterance)
        largest = max(largest, buffered_bytes(acc)["speech"])

    assert largest <= CAP_BYTES
    assert len(utterances) == 120  # one hour of unbroken speech is 120 cut turns
    assert {len(utterance) for utterance in utterances} == {CAP_BYTES}


def test_speech_cut_at_30s() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)

    utterances = [u for u in (acc.feed(LOUD_20MS, True) for _ in range(int(31 / 0.02))) if u is not None]

    assert len(utterances) == 1
    assert len(utterances[0]) == CAP_BYTES
    assert acc.is_speaking  # the last second started the next turn
    assert buffered_bytes(acc)["speech"] == BYTES_PER_SECOND


def test_speech_cut_during_a_pause_inside_the_turn() -> None:
    """The cap also holds when the 30 s mark falls on a pause the detector has not yet called the end of the turn."""
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    acc.feed(tone(0.1, 16000), True)

    cut = None
    for _ in range(int(31 / 0.1)):
        cut = acc.feed(tone(0.1, 20), False) or cut

    assert cut is not None
    assert len(cut) == CAP_BYTES


def test_a_held_turn_is_cut_at_30s_and_the_next_chunk_starts_another() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)

    cuts = [u for u in (acc.feed(QUIET_20MS, False, end_on_silence=False) for _ in range(int(31 / 0.02))) if u is not None]

    assert [len(cut) for cut in cuts] == [CAP_BYTES]
    assert buffered_bytes(acc)["speech"] == BYTES_PER_SECOND


def test_disarmed_feed_only_keeps_the_pre_roll() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    acc.disarm()

    for _ in range(3):
        assert acc.feed(LOUD_20MS, True) is None

    assert not acc.is_speaking
    assert buffered_bytes(acc) == {"speech": 0, "pre_roll": 3 * len(LOUD_20MS)}

    acc.arm()
    acc.feed(LOUD_20MS, True)
    assert acc.is_speaking
    assert len(acc._speech_buffer) == 4  # the three remembered chunks plus the one that started speech


def test_disarm_drops_the_turn_but_keeps_the_pre_roll() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    for _ in range(5):
        acc.feed(QUIET_20MS, False)  # not speech: it waits in the pre-roll
    acc.feed(LOUD_20MS, True)
    assert acc.is_speaking

    acc.disarm()

    assert not acc.is_speaking
    assert buffered_bytes(acc)["speech"] == 0
    assert acc.flush() is None


def test_disarm_keeps_what_was_heard_before_the_turn() -> None:
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    for _ in range(5):
        acc.feed(QUIET_20MS, False)

    acc.disarm()

    assert buffered_bytes(acc) == {"speech": 0, "pre_roll": 5 * len(QUIET_20MS)}


def test_a_new_accumulator_is_armed() -> None:
    """Standalone use (nothing driving arm/disarm) keeps capturing turns."""
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)

    acc.feed(LOUD_20MS, True)

    assert acc.is_speaking


def test_hands_free_audio_is_kept_only_while_listening() -> None:
    """Over the real endpoint: audio heard outside LISTENING only refreshes the pre-roll, and a push-to-talk turn
    records from the press."""
    manager = ConnectionManager()
    app = create_app(connection_manager=manager, llm_client=FakeLLM(), tts=FakeTts(), search=FakeSearch())
    acc: SpeechTurnAccumulator = manager.accumulator

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        # Not listening: audio only refreshes the pre-roll.
        for _ in range(20):
            ws.send_bytes(FRAME_30MS)
        assert wait_until(lambda: buffered_bytes(acc)["pre_roll"] == 20 * len(FRAME_30MS))
        assert buffered_bytes(acc)["speech"] == 0
        assert not acc.is_speaking

        # Push-to-talk: the same audio is captured, from the press.
        ws.send_json({"type": "voice_start"})
        assert receive_event(ws)["type"] == "barge_in"
        assert receive_event(ws)["state"] == "LISTENING"
        for _ in range(10):
            ws.send_bytes(FRAME_30MS)
        assert wait_until(lambda: buffered_bytes(acc)["speech"] == 10 * len(FRAME_30MS))
        assert acc.is_speaking

        # Back to the resting state: the half-built turn is dropped at once, with no further audio frame needed.
        ws.send_json({"type": "playback_control", "action": "pause"})
        assert receive_event(ws)["state"] == "PAUSED"
        assert buffered_bytes(acc)["speech"] == 0
        assert not acc.is_speaking

        # And the next frame is not captured as a turn either.
        ws.send_bytes(FRAME_30MS)
        assert wait_until(lambda: buffered_bytes(acc)["pre_roll"] > 0)
        assert buffered_bytes(acc)["speech"] == 0
        assert not acc.is_speaking


@pytest.mark.parametrize("silent_state", ["NARRATING", "PAUSED"])
def test_non_listening_states_never_capture(silent_state: str) -> None:
    manager = ConnectionManager()
    assert manager.session.transition(silent_state, "test")
    app = create_app(connection_manager=manager, llm_client=FakeLLM(), tts=FakeTts(), search=FakeSearch())
    acc: SpeechTurnAccumulator = manager.accumulator

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        # Quiet audio: nothing here may start a barge-in, which would make the session LISTENING on purpose.
        for _ in range(8):
            ws.send_bytes(tone(0.03, 20))
        assert wait_until(lambda: buffered_bytes(acc)["pre_roll"] == 8 * len(tone(0.03, 20)))

    assert buffered_bytes(acc)["speech"] == 0
    assert not acc.is_speaking


def listening_manager() -> tuple[ConnectionManager, SpeechTurnAccumulator]:
    """A manager in LISTENING whose accumulator holds a half-recorded turn."""
    manager = ConnectionManager()
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    manager.accumulator = acc
    manager.session.transition("NARRATING", "test")  # so every way out of LISTENING below is a legal edge
    manager.session.transition("LISTENING", "test")
    acc.arm()
    for _ in range(5):
        acc.feed(QUIET_20MS, False)
    for _ in range(5):
        acc.feed(LOUD_20MS, True)
    assert buffered_bytes(acc)["speech"] == 10 * len(LOUD_20MS)
    assert acc.is_speaking
    return manager, acc


@pytest.mark.parametrize("next_state", ["NARRATING", "REPLYING", "PAUSED"])
def test_leaving_listening_clears_the_turn_before_any_further_frame(next_state: str) -> None:
    """Stale audio must not be transcribed together with the next question (spec section 8)."""
    manager, acc = listening_manager()

    assert manager.session.transition(next_state, "test")  # no audio frame arrives after this line

    assert buffered_bytes(acc)["speech"] == 0
    assert not acc.is_speaking


async def test_leaving_listening_from_a_barge_in_clears_the_turn_too() -> None:
    manager = ConnectionManager()
    acc = SpeechTurnAccumulator(sample_rate=SAMPLE_RATE)
    manager.accumulator = acc
    manager.trigger_barge_in()  # enters LISTENING through the barge-in path, not a bare transition
    for _ in range(6):
        acc.feed(LOUD_20MS, True)
    assert buffered_bytes(acc)["speech"] > 0

    manager.session.transition("REPLYING", "test")

    assert buffered_bytes(acc)["speech"] == 0
    assert not acc.is_speaking


def test_the_next_turn_starts_from_nothing() -> None:
    """After the clear, a new turn holds only the audio heard since."""
    manager, acc = listening_manager()
    manager.session.transition("REPLYING", "test")
    manager.session.transition("LISTENING", "test")
    acc.arm()
    fresh = tone(0.02, 16000)

    acc.feed(fresh, True)

    assert b"".join(acc._speech_buffer) == fresh


def test_staying_within_listening_keeps_the_turn() -> None:
    manager, acc = listening_manager()

    manager.session.transition("LISTENING", "again")  # already there: not an exit, so nothing is dropped

    assert buffered_bytes(acc)["speech"] == 10 * len(LOUD_20MS)
    assert acc.is_speaking


def test_changing_state_does_not_create_an_accumulator() -> None:
    """The accumulator is built lazily on first audio; changing state must not allocate one."""
    manager = ConnectionManager()

    manager.session.transition("LISTENING", "test")
    manager.session.transition("PAUSED", "test")

    assert manager._accumulator is None
