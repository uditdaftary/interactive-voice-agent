"""When each word of a clip starts, so the word cursor can follow the audio instead of a uniform step."""

import io
import logging
import wave
from collections.abc import Sequence
from itertools import pairwise

logger = logging.getLogger(__name__)


def word_start_times(words: Sequence[str], duration_s: float) -> list[float]:
    """Start time in seconds of each word in a clip that lasts `duration_s`, in proportion to the characters spoken
    before it. The first word starts at 0 and the last starts before the end. It is an estimate: a word's length is
    the nearest thing to its duration that every backend can offer."""
    weights = [max(1, len(word)) for word in words]
    total = sum(weights)
    starts: list[float] = []
    spoken = 0
    for weight in weights:
        starts.append(max(0.0, duration_s) * spoken / total)
        spoken += weight
    return starts


def wav_duration_s(data: bytes) -> float | None:
    """The length of a WAV clip from its header; None when the header cannot be read or says there is no audio."""
    try:
        with wave.open(io.BytesIO(data)) as clip:
            rate = clip.getframerate()
            frames = clip.getnframes()
    except (wave.Error, EOFError) as error:
        logger.debug("No duration from the WAV header (%s); the estimate is used", error)
        return None
    return frames / rate if rate > 0 and frames > 0 else None


def clip_word_times(words: Sequence[str], reported: Sequence[float] | None, duration_s: float) -> list[float]:
    """The start of each of `words` in the clip. The engine's own word boundaries are used when there is exactly one per
    word and they never go backwards; otherwise the estimate over `duration_s` stands in, so the list always has one
    entry per word and the cursor can index it."""
    if reported is not None:
        in_order = (not reported or reported[0] >= 0) and all(a <= b for a, b in pairwise(reported))
        if len(reported) == len(words) and in_order:
            return list(reported)
        logger.debug(
            "The engine reported %d word boundaries for %d words; the proportional estimate is used", len(reported), len(words)
        )
    return word_start_times(words, duration_s)
