"""Decoding a synthesized clip to the host output's PCM: MP3 and WAV in, mono int16 at the output's rate out."""

import io
import wave

import av
import numpy as np
import pytest

from voice_agent.tts.decode import ClipDecodeError, decode_clip

RATE = 24000
TONE_HZ = 440.0


def tone(seconds: float, rate: int, amplitude: float = 0.5) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * 32767 * np.sin(2 * np.pi * TONE_HZ * t)).astype(np.int16)


def wav_bytes(samples: np.ndarray, rate: int, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(channels)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(samples.tobytes())
    return buffer.getvalue()


def encoded(samples: np.ndarray, rate: int, *, container: str, codec: str, sample_format: str) -> bytes:
    """What PyAV's own encoder makes of `samples`: an MP3, or a WAV the stdlib cannot write (float samples)."""
    buffer = io.BytesIO()
    with av.open(buffer, "w", format=container) as output:
        stream = output.add_stream(codec, rate=rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format=sample_format, layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    return buffer.getvalue()


def dominant_hz(samples: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64)))
    return float(np.argmax(spectrum) * rate / len(samples))


def test_an_mp3_decodes_to_mono_int16_at_the_output_rate() -> None:
    mp3 = encoded(tone(1.0, 24000), 24000, container="mp3", codec="mp3", sample_format="s16")

    samples = decode_clip(mp3, RATE)

    assert samples.dtype == np.int16 and samples.ndim == 1
    assert len(samples) == pytest.approx(RATE, rel=0.1)
    assert dominant_hz(samples, RATE) == pytest.approx(TONE_HZ, abs=5)
    assert np.abs(samples).max() == pytest.approx(0.5 * 32767, rel=0.15)


def test_an_mp3_at_another_rate_is_resampled_with_its_pitch_and_length_kept() -> None:
    mp3 = encoded(tone(1.0, 44100), 44100, container="mp3", codec="mp3", sample_format="s16")

    samples = decode_clip(mp3, RATE)

    assert len(samples) == pytest.approx(RATE, rel=0.1)
    assert dominant_hz(samples, RATE) == pytest.approx(TONE_HZ, abs=5)


def test_a_16_bit_wav_at_another_rate_is_resampled() -> None:
    samples = decode_clip(wav_bytes(tone(1.0, 22050), 22050), RATE)

    assert samples.dtype == np.int16
    assert len(samples) == pytest.approx(RATE, abs=64)
    assert dominant_hz(samples, RATE) == pytest.approx(TONE_HZ, abs=5)


def test_a_wav_already_at_the_output_rate_keeps_its_samples() -> None:
    original = tone(0.5, RATE)

    samples = decode_clip(wav_bytes(original, RATE), RATE)

    assert len(samples) == len(original)
    assert np.abs(samples.astype(np.int32) - original).max() <= 1


def test_a_float_wav_decodes_to_int16() -> None:
    float_samples = (tone(0.5, 22050) / 32768.0).astype(np.float32)
    clip = encoded(float_samples, 22050, container="wav", codec="pcm_f32le", sample_format="flt")

    samples = decode_clip(clip, RATE)

    assert samples.dtype == np.int16
    assert np.abs(samples).max() == pytest.approx(0.5 * 32767, rel=0.1)


def test_a_stereo_wav_is_mixed_down_to_mono() -> None:
    both = np.repeat(tone(0.5, RATE), 2)

    samples = decode_clip(wav_bytes(both, RATE, channels=2), RATE)

    assert samples.ndim == 1
    assert len(samples) == pytest.approx(RATE // 2, abs=64)
    assert dominant_hz(samples, RATE) == pytest.approx(TONE_HZ, abs=5)


@pytest.mark.parametrize(
    "data",
    [b"", b"not audio at all" * 50, wav_bytes(np.empty(0, dtype=np.int16), RATE)],
    ids=["empty", "garbage", "wav with no frames"],
)
def test_bytes_that_are_not_a_clip_raise_clip_decode_error(data: bytes) -> None:
    with pytest.raises(ClipDecodeError):
        decode_clip(data, RATE)
