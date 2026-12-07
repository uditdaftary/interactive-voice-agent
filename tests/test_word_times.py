"""When each word of a clip starts: the estimate, the WAV length, and the choice between the engine's boundaries and the estimate."""

import io
import logging
import wave

import pytest

from voice_agent.tts.word_times import clip_word_times, wav_duration_s, word_start_times

WORDS = ["a", "longer", "word", "is", "slower", "still"]


def wav_bytes(frames: int, rate: int = 22050) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def test_the_estimate_starts_at_zero_goes_forward_and_ends_before_the_clip_does() -> None:
    starts = word_start_times(WORDS, 3.0)

    assert len(starts) == len(WORDS)
    assert starts[0] == 0.0
    assert all(a < b for a, b in zip(starts, starts[1:], strict=False))
    assert starts[-1] < 3.0


def test_a_longer_word_takes_longer() -> None:
    starts = word_start_times(["ab", "abcdefgh", "ab", "x"], 1.2)

    widths = [b - a for a, b in zip(starts, starts[1:], strict=False)]
    assert widths[1] > widths[0] and widths[1] > widths[2]
    assert widths[1] == pytest.approx(4 * widths[0])


def test_a_clip_of_no_words_has_no_starts_and_a_clip_of_no_length_still_has_one_per_word() -> None:
    assert word_start_times([], 2.0) == []
    assert word_start_times(["one", "two"], 0.0) == [0.0, 0.0]


def test_a_wav_clip_is_as_long_as_its_header_says() -> None:
    assert wav_duration_s(wav_bytes(frames=44100, rate=22050)) == pytest.approx(2.0)


@pytest.mark.parametrize("data", [b"", b"ID3" + b"\x00" * 300, b"RIFF" + b"\x00" * 40, wav_bytes(frames=0)])
def test_anything_else_has_no_length_and_the_estimate_stands_in(data: bytes) -> None:
    assert wav_duration_s(data) is None


def test_boundaries_with_one_per_word_are_used_unchanged() -> None:
    reported = [0.05, 0.4, 0.9, 1.1, 1.5, 2.0]

    assert clip_word_times(WORDS, reported, duration_s=3.0) == reported


@pytest.mark.parametrize(
    "reported",
    [
        pytest.param([0.0, 0.3, 0.6], id="fewer than the words"),
        pytest.param([0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8], id="more than the words"),
        pytest.param([0.0, 0.3, 0.2, 0.9, 1.2, 1.5], id="going backwards"),
        pytest.param([-0.1, 0.3, 0.6, 0.9, 1.2, 1.5], id="before the clip starts"),
        pytest.param([], id="none at all"),
        pytest.param(None, id="not reported"),
    ],
)
def test_boundaries_that_do_not_fit_the_words_are_replaced_by_the_estimate(
    reported: list[float] | None, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="voice_agent.tts.word_times"):
        times = clip_word_times(WORDS, reported, duration_s=3.0)

    assert times == word_start_times(WORDS, 3.0)
    assert len(times) == len(WORDS)
    assert any("estimate" in record.message for record in caplog.records) == (reported is not None)


def test_one_boundary_for_one_word_is_checked_too() -> None:
    assert clip_word_times(["only"], [-1.0], duration_s=1.0) == [0.0]
    assert clip_word_times(["only"], [0.2], duration_s=1.0) == [0.2]
