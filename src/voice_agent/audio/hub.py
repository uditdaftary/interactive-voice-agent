"""AudioHub: the one place microphone audio is judged.

Every source puts its audio on one queue. One consumer task on the event loop takes it from there: it cuts the
audio into 30 ms frames, asks the voice activity detector about each, feeds the turn accumulator, and acts on
the result (a barge-in when you start speaking over the agent, a finished turn when you stop). All of that state
lives in the consumer, so no lock guards it.

Browser frames are put on the queue by the WebSocket handler, on the loop. Host frames are put there from the
PortAudio callback thread by `loop.call_soon_threadsafe`, and nothing else happens on that thread.

Exactly one source is heard at a time, `browser` or `host`. A switch ends the old source's epoch first, so none of
its audio, queued or still arriving, is processed after the switch. A host microphone that cannot be opened is
reported with `mic_error` and the source stays `browser`.
"""

import asyncio
import functools
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Optional, Union, get_args

import numpy as np

from voice_agent.audio.hybrid import HybridMicrophoneBridge
from voice_agent.orchestrator.state_machine import LISTENING_STATES
from voice_agent.vad.energy_vad import VAD_FRAME_SAMPLES, VAD_SAMPLE_RATE, VoiceActivityDetector

if TYPE_CHECKING:
    from voice_agent.server.connection_manager import ConnectionManager
    from voice_agent.settings import Settings

logger = logging.getLogger(__name__)

# Chunks, not frames: a browser chunk is about 43 ms and a host block 30 ms, so this is 6 to 9 seconds of audio.
QUEUE_BOUND = 200
# The HUD meter needs no more than this: at most 10 `vad_event` messages a second.
VAD_EVENT_INTERVAL_S = 0.1
# A problem that repeats on every chunk is logged this often, at most.
REPEAT_LOG_INTERVAL_S = 60.0
# The microphones the hub can listen to. The client protocol's `set_mic_source` takes its values from this type.
MicSource = Literal["browser", "host"]
MIC_SOURCES: tuple[str, ...] = get_args(MicSource)
MAX_ERROR_DETAIL_CHARS = 200


def normalize_audio(data: Any) -> np.ndarray:
    """Normalize arbitrary audio input to 1D float32 array in [-1.0, 1.0].

    - Handles bytes, bytearray, memoryview, and numpy arrays.
    - Truncates odd byte lengths.
    - Scales by the sample type, before anything is averaged: signed integers by their full scale (int16 by 32768),
      unsigned integers around their midpoint, floats not at all (they are already in [-1, 1]). The size of the
      numbers is never used to guess the type: a quiet int16 block must stay quiet.
    - Downmixes multi-channel stereo / 2D arrays to 1D mono.
    - Replaces NaNs and Infs with 0.0.
    """
    if data is None:
        return np.empty(0, dtype=np.float32)

    if isinstance(data, (bytes, bytearray)):
        data = data[: len(data) - (len(data) % 2)]
        if len(data) == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    elif isinstance(data, memoryview):
        if data.format in ("B", "b", "c") or data.itemsize == 1:
            return normalize_audio(bytes(data))
        arr = np.asarray(data)
    elif isinstance(data, np.ndarray):
        arr = data
    else:
        try:
            arr = np.asarray(data)
        except (TypeError, ValueError):
            # A function, not an instance: no first-failure flag to keep, so the DEBUG line is per call.
            logger.debug("Dropping audio input of type %s that cannot be converted to an array", type(data).__name__)
            return np.empty(0, dtype=np.float32)

    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if arr.dtype.kind == "i":
        arr = arr.astype(np.float32) / float(2 ** (arr.dtype.itemsize * 8 - 1))
    elif arr.dtype.kind == "u":
        half = float(2 ** (arr.dtype.itemsize * 8 - 1))
        arr = (arr.astype(np.float32) - half) / half
    else:
        arr = arr.astype(np.float32)

    if arr.ndim > 1:
        arr = np.mean(arr, axis=0) if arr.shape[0] < arr.shape[1] else np.mean(arr, axis=-1)
    arr = arr.flatten()
    arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio from orig_sr to target_sr by linear interpolation.

    ponytail: no anti-alias filter, so a host stream opened at a much higher rate than 16 kHz aliases a little. The
    browser sends 16 kHz and the host stream is opened at 16 kHz, so this path is a safety net; upgrade to
    `scipy.signal.resample_poly` with carried state if a real source ever needs it.
    """
    if len(audio) == 0 or orig_sr <= 0 or target_sr <= 0:
        return np.empty(0, dtype=np.float32)
    if orig_sr == target_sr:
        return audio.astype(np.float32)

    n_in = len(audio)
    n_out = int(round(n_in * (float(target_sr) / float(orig_sr))))
    if n_out == 0:
        return np.empty(0, dtype=np.float32)

    orig_indices = np.arange(n_in, dtype=np.float64)
    target_indices = np.linspace(0, n_in - 1, n_out, endpoint=True, dtype=np.float64)
    return np.interp(target_indices, orig_indices, audio).astype(np.float32)


def to_pcm16(frame: np.ndarray) -> bytes:
    """Float samples in [-1, 1] as little-endian 16-bit PCM, the form the turn accumulator and the recognizer take."""
    return np.clip(np.rint(frame * 32768.0), -32768, 32767).astype("<i2").tobytes()


@dataclass(frozen=True)
class _Chunk:
    """Audio from one source, valid only while the hub is still in the `epoch` it was put in."""

    epoch: int
    data: Union[bytes, np.ndarray]
    sample_rate: int
    stamp: float  # `time.perf_counter()` when it was put on the queue: where a barge-in's `detect_to_send_ms` starts


@dataclass(frozen=True)
class _Marker:
    """Something to do at this point in the stream, so that it happens after the audio that came before it."""

    action: Callable[[], None]


class _Throttle:
    """True at most once per `interval_s` (by the hub's clock): for a log line that would otherwise repeat per chunk."""

    def __init__(self, interval_s: float) -> None:
        self._interval_s = interval_s
        self._last: Optional[float] = None

    def ready(self, now: float) -> bool:
        if self._last is not None and now - self._last < self._interval_s:
            return False
        self._last = now
        return True


class AudioHub:
    """One queue, one consumer. See the module docstring."""

    def __init__(
        self,
        manager: "ConnectionManager",
        *,
        settings: "Settings",
        on_utterance: Callable[[bytes], None],
        on_mic_error: Callable[[str], None] = lambda detail: None,
        vad: Optional[VoiceActivityDetector] = None,
        host_stream_factory: Optional[Callable[..., Any]] = None,
        queue_bound: int = QUEUE_BOUND,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._manager = manager
        self._on_utterance = on_utterance
        self._on_mic_error = on_mic_error
        self._host = HybridMicrophoneBridge(stream_factory=host_stream_factory)
        # The source in effect, and the one whose audio is accepted right now: None while a switch is in progress.
        self._source = "browser"
        self._accepting: Optional[str] = "browser"
        self._host_serial = 0  # names each host stream, so a late block from a closed one is told apart
        self._switch_lock = asyncio.Lock()
        self._closed = False
        self.vad = vad if vad is not None else VoiceActivityDetector.from_settings(settings)
        self._clock = clock
        self._queue: asyncio.Queue[Union[_Chunk, _Marker]] = asyncio.Queue(maxsize=queue_bound)
        self._task: Optional["asyncio.Task[None]"] = None

        # Chunks put before this epoch started are dropped by the consumer: a source switch or a new owner ends them.
        self._epoch = 0
        self._fifo = np.empty(0, dtype=np.float32)  # audio not yet a whole frame
        self._stamp = 0.0  # of the chunk being taken: every frame it completes starts from it
        self._speaking = False  # the detector's last decision, to see a start of speech as an edge
        self._last_vad_event = float("-inf")
        self.dropped = 0  # chunks the bound pushed out, in total

        # One throttle for each line: a line that repeats must not use up the allowance of one that is unrelated.
        self._drop_log = _Throttle(REPEAT_LOG_INTERVAL_S)
        self._failure_log = _Throttle(REPEAT_LOG_INTERVAL_S)
        self._host_status_log = _Throttle(REPEAT_LOG_INTERVAL_S)

    # ------------------------------------------------------------------------------------------------------------
    # Putting audio in. Event loop only: the host callback arrives through `call_soon_threadsafe`.
    # ------------------------------------------------------------------------------------------------------------

    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def source(self) -> str:
        """The microphone being heard: `browser` or `host`."""
        return self._source

    @property
    def is_running(self) -> bool:
        """Whether the consumer is running: audio and markers put on the queue are handled only while it is."""
        return self._task is not None and not self._task.done()

    @property
    def pending(self) -> int:
        """Chunks and markers waiting for the consumer."""
        return self._queue.qsize()

    def feed_browser(self, data: Union[bytes, np.ndarray], sample_rate: int = VAD_SAMPLE_RATE) -> None:
        """A chunk of the owner's microphone, as the browser sent it: 16-bit little-endian PCM. Dropped unless the
        browser is the source being heard."""
        if self._accepting == "browser":
            self._put(_Chunk(self._epoch, data, sample_rate, time.perf_counter()))

    def _put_host(self, serial: int, block: np.ndarray, status: Any) -> None:
        """A block from the host stream numbered `serial`, arriving on the loop by `call_soon_threadsafe`."""
        if serial != self._host_serial or self._accepting != "host":
            return  # from a stream that has been closed, or from before the switch finished
        if status and self._host_status_log.ready(self._clock()):
            logger.warning("The host microphone reported %s; logged once a minute.", status)
        self._put(_Chunk(self._epoch, block, VAD_SAMPLE_RATE, time.perf_counter()))

    def run_in_order(self, action: Callable[[], None]) -> None:
        """Run `action` on the consumer after every chunk put before this call. A turn's start and end go through
        here, so the end of a turn never overtakes the audio that was sent just before it."""
        self._put(_Marker(action))

    async def idle(self) -> None:
        """Return once everything put so far has been handled. For tests and for a script that sends a recording."""
        await self._queue.join()

    def _put(self, item: Union[_Chunk, _Marker]) -> None:
        """Queue `item`; when the queue is full the oldest goes. A marker pushed out is run at once, never lost."""
        if self._queue.full():
            oldest = self._queue.get_nowait()
            self._queue.task_done()
            if isinstance(oldest, _Marker):
                self._run_marker(oldest)
            else:
                self.dropped += 1
                now = self._clock()
                if self._drop_log.ready(now):
                    logger.warning(
                        "The audio queue is full (%d chunks): the consumer is behind, so the oldest audio is dropped. "
                        "%d dropped so far; this is logged once a minute.",
                        self._queue.maxsize,
                        self.dropped,
                    )
        self._queue.put_nowait(item)

    # ------------------------------------------------------------------------------------------------------------
    # The consumer
    # ------------------------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the consumer on the running loop. Does nothing if it is already running."""
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.get_running_loop().create_task(self._consume(), name="audio-hub")
        self._task.add_done_callback(self._consumer_done)

    async def set_source(self, source: str) -> str:
        """Listen to `source` from now on, and return the source in effect afterwards.

        Nothing is accepted from either source while the stream changes, and the old source's epoch ends first, so
        no audio of the old source is processed after this returns. A host microphone that cannot be opened is
        logged at WARNING, reported through `on_mic_error`, and leaves the browser as the source (returned as such).
        Opening a stream blocks, so it runs in a thread.
        """
        if source not in MIC_SOURCES:
            raise ValueError(f"unknown microphone source {source!r}; use one of {', '.join(MIC_SOURCES)}")
        async with self._switch_lock:
            if self._closed:
                raise RuntimeError("the audio hub is closed")
            if source == self._source:
                return source
            self._accepting = None
            self.new_epoch()
            self._manager.clear_audio_turn()  # what was heard from the old source is not the start of the next turn
            try:
                if self._source == "host":
                    await asyncio.to_thread(self._host.close)
                if source == "host":
                    self._host_serial += 1
                    deliver = functools.partial(self._put_host, self._host_serial)
                    await asyncio.to_thread(self._host.open, asyncio.get_running_loop(), deliver)
            except Exception as exc:  # noqa: BLE001  # PortAudio raises its own error types; logged and reported below, never faked
                detail = f"{type(exc).__name__}: {exc}"[:MAX_ERROR_DETAIL_CHARS]
                logger.warning("Could not open the host microphone, staying on the browser microphone: %s", detail)
                self._source = self._accepting = "browser"
                self._on_mic_error(detail)
                return "browser"
            self._source = self._accepting = source
            return source

    async def close(self) -> None:
        """Stop the consumer and close the host stream. The wait is `asyncio.wait`, which a cancel of this call
        itself still reaches. A switch to the host that is still opening the stream finishes first (this takes the
        same lock), so the stream it opens is the one closed here and none outlives the hub."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            await asyncio.wait([task])
        async with self._switch_lock:
            self._closed = True
            self._accepting = None
            await asyncio.to_thread(self._host.close)

    @staticmethod
    def _consumer_done(task: "asyncio.Task[None]") -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error("The audio consumer stopped: %r", task.exception(), exc_info=task.exception())

    async def _consume(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                if isinstance(item, _Marker):
                    self._run_marker(item)
                elif item.epoch == self._epoch:
                    self._take_chunk(item)
            except Exception:  # noqa: BLE001  # one bad chunk or one failing action must not end listening; logged here, at most once a minute
                if self._failure_log.ready(self._clock()):
                    logger.exception("Audio processing failed; the next chunk is tried. Logged once a minute.")
            finally:
                self._queue.task_done()

    def _run_marker(self, marker: _Marker) -> None:
        self._flush_partial_frame()
        marker.action()

    def new_epoch(self) -> None:
        """Everything queued so far belongs to something that has ended (the old source, the old owner): it is dropped
        when the consumer reaches it, and the half-built frame and the detector's stream state go with it. Loop only."""
        self._epoch += 1
        self._fifo = np.empty(0, dtype=np.float32)
        self._speaking = False
        self.vad.reset(preserve_noise_floor=True)

    on_owner_change = new_epoch

    def _take_chunk(self, chunk: _Chunk) -> None:
        self._stamp = chunk.stamp
        samples = normalize_audio(chunk.data)
        if chunk.sample_rate != VAD_SAMPLE_RATE:
            samples = resample_audio(samples, chunk.sample_rate, VAD_SAMPLE_RATE)
        if samples.size == 0:
            return
        self._fifo = np.concatenate([self._fifo, samples]) if self._fifo.size else samples
        while self._fifo.size >= VAD_FRAME_SAMPLES:
            frame, self._fifo = self._fifo[:VAD_FRAME_SAMPLES], self._fifo[VAD_FRAME_SAMPLES:]
            self._take_frame(frame)

    def _flush_partial_frame(self) -> None:
        """The audio short of a whole frame, when a turn is being held: it is the last of what the user said."""
        rest, self._fifo = self._fifo, np.empty(0, dtype=np.float32)
        session = self._manager.session
        if rest.size and session.state in LISTENING_STATES and not session.turn_claimed and session.deadline_held:
            accumulator = self._manager.accumulator
            accumulator.arm()
            accumulator.feed(to_pcm16(rest), False, end_on_silence=False)

    def _take_frame(self, frame: np.ndarray) -> None:
        """One 30 ms frame, in this order: the detector, the barge-in, the accumulator, the end of the turn.

        With hands-free off the detector still runs (the meter moves) but decides nothing: no barge-in, and no turn
        except one held by Speak, which `voice_start` and `voice_end` segment. This holds for every source. It is also
        so while the host's speakers are playing and `host_output` is `speakers`: what the microphone hears then is the
        agent's own voice.
        """
        vad = self.vad
        is_speech = vad.process_frame(frame)
        self._publish_level(is_speech)

        manager = self._manager
        session = manager.session
        hands_free = manager.hands_free and not manager.speakers_are_playing()
        started_speaking = is_speech and not self._speaking
        self._speaking = is_speech
        if started_speaking and hands_free and session.state in ("NARRATING", "REPLYING"):
            # The user started speaking over the agent. Runs here, on the loop, so it cannot race the replies. The frame
            # that completed the onset came in with the chunk stamped `_stamp`: the barge-in measures from there.
            manager.trigger_barge_in(onset_stamp=self._stamp)

        pcm = to_pcm16(frame)
        accumulator = manager.accumulator
        if session.state in LISTENING_STATES and not session.turn_claimed and (hands_free or session.deadline_held):
            accumulator.arm()
            utterance = accumulator.feed(
                pcm,
                is_speech,
                end_on_silence=not session.deadline_held,
                turn_complete=vad.is_turn_complete,
                loud=vad.frame_is_loud,
            )
            if is_speech:
                session.extend_deadline()  # the user is talking: the wait must not end on them
            if utterance:
                self._on_utterance(utterance)
        else:
            # Not listening, or listening for Speak only, or the turn is already with the recognizer: only the pre-roll
            # is kept, so initial consonants are never lost and an hour of narration does not buffer an hour of microphone.
            accumulator.disarm()
            accumulator.feed(pcm, is_speech, loud=vad.frame_is_loud)

    def _publish_level(self, is_speech: bool) -> None:
        """The HUD meter: the detector's own numbers, at most every `VAD_EVENT_INTERVAL_S`, to every tab."""
        now = self._clock()
        if now - self._last_vad_event < VAD_EVENT_INTERVAL_S or not self._manager.connection_count:
            return
        self._last_vad_event = now
        self._manager.announce_vad(
            speech_active=is_speech,
            dbfs=self.vad.frame_dbfs,
            noise_floor_dbfs=self.vad.noise_floor_dbfs,
            threshold_dbfs=self.vad.threshold_dbfs,
        )
