"""Decode a synthesized clip to the PCM the host's speakers take: mono, 16-bit, at the output's sample rate.

The browser decodes MP3 and WAV itself; this is for the host output only. One decoder, PyAV (already installed with
the recognizer), reads both containers and resamples, so the clip is whatever the backend made: MP3 from the edge
backend, 16-bit WAV from pyttsx3, 16-bit or float WAV from Pocket.
"""

import io

import numpy as np


class ClipDecodeError(Exception):
    """The bytes are not audio PyAV can read, or hold none."""


def decode_clip(data: bytes, sample_rate: int) -> np.ndarray:
    """The clip as 1D int16 samples at `sample_rate`. CPU-bound: call it through `asyncio.to_thread`.

    Raises ClipDecodeError for anything that is not a decodable clip with at least one sample.
    """
    import av  # imported here: the browser output decodes nothing, and a server that never plays on the host needs no PyAV

    parts: list[np.ndarray] = []
    try:
        with av.open(io.BytesIO(data), mode="r") as container:
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
            for frame in container.decode(stream):
                parts.extend(block.to_ndarray().reshape(-1) for block in resampler.resample(frame))
            parts.extend(block.to_ndarray().reshape(-1) for block in resampler.resample(None))
    except (av.error.FFmpegError, IndexError, ValueError) as error:
        # IndexError: a container with no audio stream. ValueError: PyAV's own complaint about a frame it cannot convert.
        raise ClipDecodeError(f"{type(error).__name__}: {error}") from error
    samples = np.concatenate(parts) if parts else np.empty(0, dtype=np.int16)
    if samples.size == 0:
        raise ClipDecodeError("the clip holds no audio")
    return samples
