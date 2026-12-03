"""SpeechTurnAccumulator: it keeps what the speech detector says is a turn, and judges nothing itself."""

import numpy as np

from voice_agent.stt import SpeechTurnAccumulator as ExportedAccumulator
from voice_agent.stt.accumulator import SpeechTurnAccumulator

RATE = 16000
FRAME = 480  # 30 ms


def pcm(frames: int, amplitude: int = 8000) -> bytes:
    n = np.arange(frames * FRAME)
    return (np.sin(2 * np.pi * 440 * n / RATE) * amplitude).astype(np.int16).tobytes()


SPEECH = pcm(1)
QUIET = pcm(1, 5)
SILENCE = bytes(FRAME * 2)


def feed_speech(acc: SpeechTurnAccumulator, frames: int, **kwargs) -> bytes | None:
    turn = None
    for _ in range(frames):
        turn = acc.feed(SPEECH, True, **kwargs) or turn
    return turn


def test_silence_keeps_only_the_pre_roll_and_is_not_a_turn() -> None:
    acc = SpeechTurnAccumulator()
    assert acc.feed(SILENCE, False) is None
    assert not acc.is_speaking
    assert len(acc._pre_roll_buffer) == 1


def test_a_speech_decision_starts_the_turn_with_the_pre_roll_in_front() -> None:
    acc = SpeechTurnAccumulator()
    for _ in range(10):
        acc.feed(SILENCE, False)

    acc.feed(SPEECH, True)

    assert acc.is_speaking
    assert len(acc._speech_buffer) == 11  # the ten remembered frames and the one that started the turn
    assert acc._pre_roll_buffer == []


def test_the_pre_roll_is_one_second_and_no_more() -> None:
    acc = SpeechTurnAccumulator()
    for _ in range(100):
        acc.feed(SILENCE, False)

    kept = sum(len(chunk) for chunk in acc._pre_roll_buffer)
    assert 32000 - len(SILENCE) < kept <= 32000  # 1,000 ms at 16 kHz, 16-bit, in whole frames


def test_the_turn_ends_when_the_detector_says_so_and_holds_every_chunk() -> None:
    acc = SpeechTurnAccumulator()
    acc.feed(SILENCE, False)
    feed_speech(acc, 10)
    for _ in range(46):
        assert acc.feed(SILENCE, False) is None
    assert acc.is_speaking

    turn = acc.feed(SILENCE, False, turn_complete=True)

    assert turn is not None and len(turn) == (1 + 10 + 47) * len(SILENCE)
    assert not acc.is_speaking


def test_the_end_of_a_turn_does_not_depend_on_the_clock() -> None:
    """Fed as fast as a loop can, a recording still ends where the detector says: nothing here reads a clock."""
    acc = SpeechTurnAccumulator()
    feed_speech(acc, 10)
    assert acc.feed(SILENCE, False) is None  # no time has passed, and none is needed
    assert acc.feed(SILENCE, False, turn_complete=True) is not None


def test_a_pause_inside_a_turn_is_kept_in_it() -> None:
    acc = SpeechTurnAccumulator()
    feed_speech(acc, 8)
    for _ in range(20):
        acc.feed(SILENCE, False)
    feed_speech(acc, 8)

    turn = acc.feed(SILENCE, False, turn_complete=True)

    assert turn is not None and len(turn) == (8 + 20 + 8 + 1) * len(SPEECH)


def test_a_click_shorter_than_the_minimum_is_dropped() -> None:
    acc = SpeechTurnAccumulator()
    feed_speech(acc, 3)  # 90 ms of speech, under the 150 ms minimum

    assert acc.feed(SILENCE, False, turn_complete=True) is None
    assert not acc.is_speaking


def test_the_minimum_counts_speech_not_silence() -> None:
    acc = SpeechTurnAccumulator()
    feed_speech(acc, 3)
    for _ in range(40):
        acc.feed(SILENCE, False)

    assert acc.feed(SILENCE, False, turn_complete=True) is None  # a long tail of silence does not make a click a turn


def test_a_held_turn_records_everything_since_the_press_and_survives_a_long_pause() -> None:
    acc = SpeechTurnAccumulator()
    acc.feed(SILENCE, False)  # before the press: not part of it
    for chunk in (SPEECH, SILENCE * 60, SPEECH):
        assert acc.feed(chunk, chunk is SPEECH, end_on_silence=False, turn_complete=True) is None  # not even a complete turn ends it

    assert acc.flush() == SPEECH + SILENCE * 60 + SPEECH
    assert not acc.is_speaking


def test_a_held_turn_from_a_quiet_microphone_is_still_returned_whole() -> None:
    acc = SpeechTurnAccumulator()
    for _ in range(100):
        assert acc.feed(QUIET, False, end_on_silence=False) is None  # the detector never called any of it speech

    flushed = acc.flush()
    assert flushed is not None and len(flushed) == 100 * len(QUIET)


def test_a_held_turn_is_still_cut_at_the_utterance_cap() -> None:
    acc = SpeechTurnAccumulator()
    cut = None
    for _ in range(int(31 / 0.03)):
        cut = acc.feed(QUIET, False, end_on_silence=False) or cut

    assert cut is not None
    assert 30 * RATE * 2 <= len(cut) < 30 * RATE * 2 + len(QUIET)  # cut on the first chunk that reaches the cap


def test_flush_returns_the_turn_so_far_and_then_nothing() -> None:
    acc = SpeechTurnAccumulator()
    feed_speech(acc, 5)

    flushed = acc.flush()

    assert flushed == SPEECH * 5
    assert not acc.is_speaking
    assert acc.flush() is None


def test_flush_with_no_turn_returns_nothing_and_never_the_pre_roll() -> None:
    acc = SpeechTurnAccumulator()
    for _ in range(5):
        acc.feed(SILENCE, False)

    assert acc.flush() is None  # the pre-roll is the lead-in to a turn, not a turn


def test_reset_drops_the_turn_and_optionally_the_pre_roll() -> None:
    acc = SpeechTurnAccumulator()
    for _ in range(4):
        acc.feed(SILENCE, False)
    feed_speech(acc, 2)

    acc.reset(preserve_pre_roll=True)
    assert not acc.is_speaking and acc.flush() is None

    for _ in range(4):
        acc.feed(SILENCE, False)
    acc.reset(preserve_pre_roll=True)
    assert len(acc._pre_roll_buffer) == 4
    acc.reset()
    assert acc._pre_roll_buffer == []


def test_invalid_and_empty_chunks_are_ignored_and_a_half_sample_is_dropped() -> None:
    acc = SpeechTurnAccumulator()
    assert acc.feed(b"", True) is None
    assert acc.feed(b"\x00", True) is None
    assert not acc.is_speaking

    acc.feed(SPEECH + b"\x07", True)
    assert acc.flush() == SPEECH


def test_the_accumulator_is_exported_from_the_package() -> None:
    assert ExportedAccumulator is SpeechTurnAccumulator


def test_the_minimum_counts_only_frames_that_were_loud_not_the_hangover() -> None:
    """The detector keeps `is_speech` true for 6 frames after the last loud one; those are not speech."""
    acc = SpeechTurnAccumulator()
    acc.feed(SPEECH, True)  # the frame that started the turn
    for _ in range(6):
        acc.feed(SILENCE, True, loud=False)  # the hangover

    assert acc.feed(SILENCE, False, turn_complete=True) is None  # 30 ms of loudness is a click


def test_the_frames_that_made_the_onset_count_towards_the_minimum() -> None:
    """The turn starts on the frame that completes the onset, but the loud frames before it were loud too."""
    acc = SpeechTurnAccumulator()
    acc.feed(SILENCE, False)
    for _ in range(3):
        acc.feed(SPEECH, False, loud=True)  # loud, but not yet an onset
    acc.feed(SPEECH, True)  # the onset: the turn starts here
    acc.feed(SPEECH, True)  # five loud frames in all: 150 ms

    turn = acc.feed(SILENCE, False, turn_complete=True)

    assert turn is not None and len(turn) == (1 + 3 + 1 + 1 + 1) * len(SILENCE)


def test_loud_frames_that_were_not_next_to_the_onset_do_not_count() -> None:
    acc = SpeechTurnAccumulator()
    for _ in range(4):
        acc.feed(SPEECH, False, loud=True)  # a knock: loud, never an onset
    for _ in range(10):
        acc.feed(SILENCE, False)
    acc.feed(SPEECH, True)  # a click starts a turn

    assert acc.feed(SILENCE, False, turn_complete=True) is None
