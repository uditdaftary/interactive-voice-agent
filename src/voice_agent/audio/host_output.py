"""The host's speakers: one ring buffer, one PortAudio output stream that reads it, and the writer that feeds it.

Decoded speech is written into the ring buffer; the stream's callback only reads from it and, when the loop is waiting for
something the callback just made true, wakes the loop. Everything else (decoding, writing, deciding what a position
means) happens on the event loop. A barge-in or a pause drains the buffer once, and the drain reports what it dropped
and how long it took: the numbers the HUD shows for a stop.

Positions are counted in samples on the buffer's read scale: a clip's `start` and `end`, and what `watch` waits for.
The output device holds audio the buffer has already handed over, so a position counts as played only once the stream's
own report of that latency has passed after the buffer gave it up.

There is no fallback device. If the stream cannot be opened, `open` raises, and the caller reports it and stays on the
browser. A stream that stops by itself is reported through `on_lost`.
"""

import asyncio
import heapq
import itertools
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from voice_agent.audio.ring_buffer import AudioRingBuffer

logger = logging.getLogger(__name__)

OUTPUT_SAMPLE_RATE = 24000
# A sentence is a few seconds; this holds a long reply and the clip queued behind it. A clip that does not fit is
# written as the stream makes room, so this is not a limit on clip length.
QUEUE_SECONDS = 30
# How long after the last audio the speakers are still counted as playing: the room's echo of it outlasts the audio.
ECHO_HANGOVER_S = 0.3
_NO_WATCH = sys.maxsize


def _sounddevice_output_stream(**kwargs: Any) -> Any:
    import sounddevice  # imported here: the browser output needs no audio driver, and CI has none

    return sounddevice.OutputStream(**kwargs)


@dataclass(frozen=True)
class QueuedClip:
    """A clip in the buffer: where its first and last samples sit, and a future for the moment it has been heard."""

    start: int
    end: int
    done: "asyncio.Future[bool]"  # True once the clip has played out; False if a drain or a close dropped it first


@dataclass(frozen=True)
class DrainReport:
    flushed_ms: float  # the queued audio the drain dropped (the fade-out is not counted)
    stop_latency_ms: float  # how long the drain took, measured here


class HostAudioOutput:
    """See the module docstring. `open`, `close`, `drain`, `play` and `watch` run on the event loop."""

    def __init__(
        self,
        *,
        stream_factory: Optional[Callable[..., Any]] = None,
        clock: Callable[[], float] = time.monotonic,
        echo_hangover_s: float = ECHO_HANGOVER_S,
        queue_seconds: float = QUEUE_SECONDS,
    ) -> None:
        # Not resolved here: the default is looked up when the stream is opened, so an output built long before (the
        # module-level app) still goes through whatever `_sounddevice_output_stream` is then, which the tests rely on.
        self._stream_factory = stream_factory
        self._clock = clock
        self._echo_hangover_s = echo_hangover_s
        self._ring = AudioRingBuffer(capacity_samples=round(OUTPUT_SAMPLE_RATE * queue_seconds), sample_rate=OUTPUT_SAMPLE_RATE)
        self._stream: Any = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._on_lost: Callable[[str], None] = lambda detail: None
        self._closing = False
        self._lost = False  # the stream stopped by itself: nothing more can be played through it
        self._opens = 0  # which opening a stream's "finished" report belongs to: a late one from a closed stream is ignored
        self._latency_s = 0.0

        # What the stream's thread reads to decide whether to wake the loop. Plain values, written on the loop only.
        self._wake_pending = False
        self._want_space = False
        self._next_threshold = _NO_WATCH

        self._space = asyncio.Event()
        self._watchers: list[tuple[int, int, "asyncio.Future[bool]"]] = []  # (position, tie-break, future)
        self._in_flight: dict["asyncio.Future[bool]", asyncio.TimerHandle] = {}  # taken by the stream, in the device still
        self._serial = itertools.count()
        self._writing = 0
        self._quiet_until = float("-inf")

    # ------------------------------------------------------------------------------------------------------------
    # Opening and closing
    # ------------------------------------------------------------------------------------------------------------

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    @property
    def generation(self) -> int:
        """Changes with every drain: audio queued under an older one is gone."""
        return self._ring.generation

    async def open(self, on_lost: Callable[[str], None]) -> None:
        """Start the stream (24 kHz, mono, 16-bit). Raises whatever the driver raises, and leaves nothing open then.
        `on_lost(detail)` is called on the loop if the stream stops by itself later."""
        if self._stream is not None:
            return
        self._loop = asyncio.get_running_loop()
        self._on_lost = on_lost
        self._closing = False
        self._lost = False
        self._opens += 1
        self._stream = await asyncio.to_thread(self._start_stream, self._opens)
        try:
            self._latency_s = max(0.0, float(getattr(self._stream, "latency", 0.0)))
        except (TypeError, ValueError):
            logger.warning("The output stream reported a latency that is not a number; none is allowed for")
            self._latency_s = 0.0
        logger.info("Host audio output open: %d Hz, device latency %.0f ms", OUTPUT_SAMPLE_RATE, self._latency_s * 1000.0)

    def _start_stream(self, opening: int) -> Any:
        factory = self._stream_factory or _sounddevice_output_stream
        stream = factory(
            samplerate=OUTPUT_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            callback=self._callback,
            finished_callback=lambda: self._finished(opening),
        )
        try:
            stream.start()
        except BaseException:
            self._release(stream)
            raise
        return stream

    async def close(self) -> None:
        """Stop and close the stream, if open, and let go of everything that waits for it. Never raises: a device that
        will not stop is logged and forgotten. Whatever was queued is discarded, so none of it plays after a reopen."""
        stream, self._stream = self._stream, None
        self._closing = True
        if stream is not None:
            await asyncio.to_thread(self._release, stream)
        self._ring.clear()
        self._cancel_watchers()
        self._space.set()
        self._quiet_until = float("-inf")

    @staticmethod
    def _release(stream: Any) -> None:
        try:
            stream.stop()
        except Exception:  # noqa: BLE001  # a driver error here must not keep the stream from being closed below; logged
            logger.warning("The host audio output stream did not stop cleanly", exc_info=True)
        try:
            stream.close()
        except Exception:  # noqa: BLE001  # nothing more can be done for a stream that will not close; logged
            logger.warning("The host audio output stream did not close cleanly", exc_info=True)

    # ------------------------------------------------------------------------------------------------------------
    # The stream's thread. Nothing here may block, allocate sample storage or log.
    # ------------------------------------------------------------------------------------------------------------

    def _callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        self._ring.read_into(outdata)
        loop = self._loop
        if loop is not None and not self._wake_pending and (
            self._want_space or self._ring.total_samples_read >= self._next_threshold
        ):
            self._wake_pending = True
            loop.call_soon_threadsafe(self._on_progress)

    def _finished(self, opening: int) -> None:
        loop = self._loop
        if loop is not None and not self._closing and opening == self._opens:
            loop.call_soon_threadsafe(self._on_stream_stopped, opening)

    # ------------------------------------------------------------------------------------------------------------
    # The event loop
    # ------------------------------------------------------------------------------------------------------------

    def _on_progress(self) -> None:
        """The stream took audio that someone is waiting on, or made room for the writer."""
        self._wake_pending = False
        self._space.set()
        self._release_watchers()

    def _on_stream_stopped(self, opening: int) -> None:
        if self._closing or self._stream is None or opening != self._opens:
            return
        logger.warning("The host audio output stream stopped by itself")
        self._lost = True
        self._cancel_watchers()
        self._space.set()
        self._on_lost("the output stream stopped")

    def watch(self, position: int) -> "asyncio.Future[bool]":
        """A future that is True once `position` has been played (the device's latency included), and False if a drain
        or a close comes first."""
        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        if self._ring.read_position >= position:
            self._deliver(future)
            return future
        heapq.heappush(self._watchers, (position, next(self._serial), future))
        self._next_threshold = self._watchers[0][0]
        # The stream may have passed it between the check above and the line that told its thread to look.
        if self._ring.read_position >= position:
            self._release_watchers()
        return future

    def _release_watchers(self) -> None:
        read = self._ring.read_position
        while self._watchers and self._watchers[0][0] <= read:
            self._deliver(heapq.heappop(self._watchers)[2])
        self._next_threshold = self._watchers[0][0] if self._watchers else _NO_WATCH

    def _deliver(self, future: "asyncio.Future[bool]") -> None:
        """The stream has taken the position `future` waits for; the device plays it `latency` later."""
        if self._latency_s > 0:
            self._in_flight[future] = asyncio.get_running_loop().call_later(self._latency_s, self._arrive, future)
        else:
            self._arrive(future)

    def _arrive(self, future: "asyncio.Future[bool]") -> None:
        self._in_flight.pop(future, None)
        if not future.done():
            future.set_result(True)
        self._quiet_until = self._clock() + self._echo_hangover_s

    def _cancel_watchers(self) -> None:
        watchers, self._watchers = self._watchers, []
        in_flight, self._in_flight = self._in_flight, {}
        self._next_threshold = _NO_WATCH
        for _, _, future in watchers:
            if not future.done():
                future.set_result(False)
        for future, handle in in_flight.items():
            handle.cancel()
            if not future.done():
                future.set_result(False)

    def is_playing(self) -> bool:
        """Whether the speakers are making sound, or just did: audio is queued or in the fade-out, a clip is being
        written, a clip has not played out (the device still holds it), or the last of it ended within the echo
        hangover. What the speech detector asks before it takes what it hears for the user."""
        return (
            self._writing > 0
            or self._ring.is_actively_playing()
            or any(not future.done() for _, _, future in self._watchers)
            or any(not future.done() for future in self._in_flight)
            or self._clock() < self._quiet_until
        )

    async def play(self, pcm: np.ndarray, *, gap_s: float = 0.0) -> Optional[QueuedClip]:
        """Queue one clip of 24 kHz int16 samples, after `gap_s` of silence when audio is still queued (the pause
        between sentences). Waits for room rather than cutting the clip short. None when the output is drained or
        closed before the whole clip is queued: what was queued goes with the drain, and nothing more is written."""
        if self._stream is None or self._lost:
            return None
        ring = self._ring
        generation = ring.generation
        gap = round(gap_s * OUTPUT_SAMPLE_RATE) if ring.available_read() > 0 else 0
        self._writing += 1
        try:
            if gap and not await self._write_all(np.zeros(gap, dtype=np.int16), generation):
                return None
            start = ring.write_position
            if not await self._write_all(pcm, generation):
                return None
            end = ring.write_position
        finally:
            self._writing -= 1
        return QueuedClip(start, end, self.watch(end))

    async def _write_all(self, samples: np.ndarray, generation: int) -> bool:
        """Write every sample, waiting for the stream to make room. False when the generation ended first."""
        ring = self._ring
        view = samples
        while len(view):
            self._space.clear()
            written = ring.write(view, generation=generation)
            if written:
                view = view[written:]
                continue
            if ring.generation != generation or self._stream is None or self._lost:
                return False
            self._want_space = True
            try:
                await self._space.wait()
            finally:
                self._want_space = False
            if ring.generation != generation or self._lost:
                return False
        return True

    def drain(self) -> DrainReport:
        """Stop what is queued, once: drop it, release every writer and watcher, and report what it was and how long
        this took. The fade-out the buffer plays keeps the cut from clicking; the audio the device already holds plays
        on for its latency, which is not part of the time reported."""
        started = time.perf_counter()
        dropped = self._ring.drain()
        self._cancel_watchers()
        self._space.set()
        self._quiet_until = self._clock() + self._echo_hangover_s + self._latency_s
        stop_latency_ms = (time.perf_counter() - started) * 1000.0
        return DrainReport(flushed_ms=dropped * 1000.0 / OUTPUT_SAMPLE_RATE, stop_latency_ms=stop_latency_ms)
