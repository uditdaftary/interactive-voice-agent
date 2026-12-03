from typing import List, Optional

# A single turn is cut here even if the user is still talking, so a stuck-open microphone cannot grow memory
# without bound.
MAX_UTTERANCE_S = 30.0
# Audio kept ahead of the detector's decision that speech began, so initial plosives are not clipped.
PRE_ROLL_S = 1.0
# A turn with less speech than this is a click or a cough, not something to transcribe.
MIN_SPEECH_S = 0.15


class SpeechTurnAccumulator:
    """Collects the audio of one spoken turn, from decisions the speech detector already made.

    It judges nothing itself. Each chunk arrives with the detector's `is_speech` and, once the silence that ends a
    turn has passed, its `turn_complete` (counted in frames by the detector, so the end of a turn does not depend on
    how fast audio arrives). While not listening (`disarm`) it keeps only a rolling pre-roll, so nothing else
    accumulates; `arm()` starts a listening turn. A new instance is armed, so standalone use needs no setup.

    A held turn (`end_on_silence=False`, push-to-talk) is everything since the press, loud or not, and ends only on
    `flush()` or at the cap. That is what lets a quiet microphone work.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        pre_roll_s: float = PRE_ROLL_S,
        min_speech_s: float = MIN_SPEECH_S,
        max_utterance_s: float = MAX_UTTERANCE_S,
    ):
        self.sample_rate = sample_rate
        self.is_speaking: bool = False  # a turn is being recorded: speech began, or the turn is held
        self._armed: bool = True
        self._max_utterance_bytes = int(max_utterance_s * sample_rate) * 2
        self._pre_roll_limit_bytes = int(pre_roll_s * sample_rate) * 2
        self._min_speech_samples = int(min_speech_s * sample_rate)
        self._speech_buffer: List[bytes] = []
        self._speech_bytes: int = 0
        self._speech_samples: int = 0  # samples the detector called speech in the current turn
        self._pre_roll_buffer: List[bytes] = []

    def arm(self) -> None:
        """Start capturing a listening turn. Anything already buffered is kept."""
        self._armed = True

    def disarm(self) -> None:
        """Stop capturing: drop the half-built turn, keep the pre-roll."""
        if self._armed:
            self._armed = False
            self.reset(preserve_pre_roll=True)

    def _keep_pre_roll(self, chunk: bytes) -> None:
        self._pre_roll_buffer.append(chunk)
        total = sum(len(c) for c in self._pre_roll_buffer)
        while total > self._pre_roll_limit_bytes and len(self._pre_roll_buffer) > 1:
            total -= len(self._pre_roll_buffer.pop(0))

    def _append_to_speech(self, chunk: bytes) -> None:
        self._speech_buffer.append(chunk)
        self._speech_bytes += len(chunk)

    def _take_utterance(self) -> bytes:
        utterance = b"".join(self._speech_buffer)
        self.reset()
        return utterance

    def feed(
        self,
        pcm_chunk: bytes,
        is_speech: bool,
        *,
        end_on_silence: bool = True,
        turn_complete: bool = False,
    ) -> Optional[bytes]:
        """Feed a 16-bit PCM chunk with the detector's decision. Returns the utterance when the turn ends.

        With `end_on_silence=False` a pause never ends the turn: a client that records until it says it is done
        (push-to-talk) owns the end, so a breath in the middle of a question must not cut it in half. The utterance
        cap still applies.
        """
        if not pcm_chunk or len(pcm_chunk) < 2:
            return None
        chunk = pcm_chunk[: len(pcm_chunk) - (len(pcm_chunk) % 2)]  # a stray half sample is dropped

        if not self._armed:
            self._keep_pre_roll(chunk)
            return None

        if not end_on_silence:
            if not self.is_speaking:
                self.is_speaking = True
                self._speech_buffer = []
                self._speech_bytes = 0
                self._pre_roll_buffer = []  # what came before the press is not the question
            self._append_to_speech(chunk)
            return self._take_utterance() if self._speech_bytes >= self._max_utterance_bytes else None

        if not self.is_speaking:
            if not is_speech:
                self._keep_pre_roll(chunk)
                return None
            self.is_speaking = True
            self._speech_buffer = list(self._pre_roll_buffer)
            self._speech_bytes = sum(len(c) for c in self._speech_buffer)
            self._pre_roll_buffer = []
            self._speech_samples = 0

        self._append_to_speech(chunk)
        if is_speech:
            self._speech_samples += len(chunk) // 2
        if self._speech_bytes >= self._max_utterance_bytes:
            return self._take_utterance()
        if turn_complete:
            enough = self._speech_samples >= self._min_speech_samples
            utterance = self._take_utterance()
            return utterance if enough else None
        return None

    def flush(self) -> Optional[bytes]:
        """End the turn now (the client said it is done) and return what was recorded, or None if nothing was."""
        if not self._speech_buffer:
            return None
        return self._take_utterance()

    def reset(self, preserve_pre_roll: bool = False) -> None:
        """Reset internal accumulator state."""
        self.is_speaking = False
        self._speech_buffer = []
        self._speech_bytes = 0
        self._speech_samples = 0
        if not preserve_pre_roll:
            self._pre_roll_buffer = []
