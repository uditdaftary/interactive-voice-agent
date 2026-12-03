"""The host microphone: a PortAudio input stream whose callback only hands each block to the event loop.

Everything else about microphone audio (framing, detection, turns) happens in `AudioHub`, on the loop. This module
opens and closes the stream and nothing more. There is no fallback source: if the device cannot be opened, `open`
raises, and the hub reports it and stays on the browser microphone. A made-up signal would be heard as speech.
"""

import logging
from collections.abc import Callable
from typing import Any, Optional

import numpy as np

from voice_agent.vad.energy_vad import VAD_FRAME_MS, VAD_SAMPLE_RATE

logger = logging.getLogger(__name__)

BLOCK_SAMPLES = VAD_SAMPLE_RATE * VAD_FRAME_MS // 1000


def _sounddevice_input_stream(**kwargs: Any) -> Any:
    import sounddevice  # imported here: the browser microphone needs no audio driver, and CI has none

    return sounddevice.InputStream(**kwargs)


class HybridMicrophoneBridge:
    """Opens and closes the host input stream. `open` and `close` block, so the hub runs them in a thread.

    The stream is opened at 16 kHz, mono, 16-bit, in 30 ms blocks: what the hub's frames are made of, so no
    resampling sits between the device and the detector.
    """

    def __init__(self, *, stream_factory: Optional[Callable[..., Any]] = None) -> None:
        # Not resolved here: the default is looked up when the stream is opened, so a bridge built long before (the
        # module-level app) still goes through whatever `_sounddevice_input_stream` is then, which the tests rely on.
        self._stream_factory = stream_factory
        self._stream: Any = None

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    def open(self, loop: Any, deliver: Callable[[np.ndarray, Any], None]) -> None:
        """Start the stream. Each block is copied and handed to `deliver(block, status)` on `loop`'s thread; the
        PortAudio thread does nothing else. Raises whatever the driver raises; nothing is left open then."""
        if self._stream is not None:
            return

        def callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            loop.call_soon_threadsafe(deliver, indata.copy(), status)

        factory = self._stream_factory or _sounddevice_input_stream
        stream = factory(
            samplerate=VAD_SAMPLE_RATE, channels=1, dtype="int16", blocksize=BLOCK_SAMPLES, callback=callback
        )
        try:
            stream.start()
        except BaseException:
            self._release(stream)
            raise
        self._stream = stream

    def close(self) -> None:
        """Stop and close the stream, if open. Never raises: a device that will not stop is logged, and forgotten."""
        stream, self._stream = self._stream, None
        if stream is not None:
            self._release(stream)

    @staticmethod
    def _release(stream: Any) -> None:
        try:
            stream.stop()
        except Exception:  # noqa: BLE001  # a driver error here must not keep the stream from being closed below; logged
            logger.warning("The host microphone stream did not stop cleanly", exc_info=True)
        try:
            stream.close()
        except Exception:  # noqa: BLE001  # nothing more can be done for a stream that will not close; logged
            logger.warning("The host microphone stream did not close cleanly", exc_info=True)
