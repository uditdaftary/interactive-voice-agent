import threading
from typing import Optional, Union
import numpy as np

# The longest fade a drain can apply. The fade-tail storage is sized for it up front.
MAX_FADE_MS = 20.0


class AudioRingBuffer:
    """Thread-safe circular ring buffer for real-time PCM audio streaming.

    A drain drops everything queued and plays a short half-cosine fade-out from the
    read position, so an interruption does not end on a step that clicks. A write
    can carry a generation, and the buffer refuses writes from a generation that a
    drain has since retired. The playhead counts samples played.

    Allocation: the fade-tail storage and the window scratch are allocated once in the
    constructor. `drain()` and the int16 `read_into()` allocate no sample storage (they
    create only small array views); `tests/test_audio_buffer.py` pins this. `write()`
    allocates when it has to convert its input, and `read()` returns a new array.
    """

    def __init__(self, capacity_samples: int = 48000 * 5, sample_rate: int = 24000):
        if capacity_samples <= 0:
            raise ValueError(f"capacity_samples must be positive, got {capacity_samples}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        self.capacity = capacity_samples
        self.sample_rate = sample_rate
        self.buffer = np.zeros(capacity_samples, dtype=np.int16)
        self.read_pos = 0
        self.write_pos = 0
        self.size = 0
        self.generation = 0
        self.total_samples_played = 0
        self.total_samples_read = 0
        self.lock = threading.Lock()

        # The fade tail lives in fixed storage; [_tail_pos, _tail_len) is what is still unplayed.
        self._max_fade_samples = max(2, int(round(sample_rate * MAX_FADE_MS / 1000.0)))
        self._tail_store = np.zeros(self._max_fade_samples, dtype=np.int16)
        self._tail_pos = 0
        self._tail_len = 0
        self._fade_ramp = np.arange(self._max_fade_samples, dtype=np.float64)
        self._fade_window = np.zeros(self._max_fade_samples, dtype=np.float64)
        self._fade_raw = np.zeros(self._max_fade_samples, dtype=np.float64)

    @property
    def fadeout_tail(self) -> Optional[np.ndarray]:
        """The unplayed part of the fade-out tail, or None. A view of the buffer's own storage."""
        with self.lock:
            if self._tail_pos < self._tail_len:
                return self._tail_store[self._tail_pos : self._tail_len]
            return None

    @property
    def available_write(self) -> int:
        """Remaining capacity available for writing."""
        with self.lock:
            return self.capacity - self.size

    def available_read(self) -> int:
        """Number of narrative audio samples currently queued in the ring buffer."""
        with self.lock:
            return self.size

    @property
    def read_position(self) -> int:
        """Queued samples consumed so far, in samples. Padding and the fade tail are not counted."""
        with self.lock:
            return self.total_samples_read

    @property
    def write_position(self) -> int:
        """Where the next queued sample will sit on the read_position scale.

        A drain drops what was queued without reading it, so afterwards write_position equals
        read_position: positions taken after a drain are not shifted by the dropped audio.
        """
        with self.lock:
            return self.total_samples_read + self.size

    @property
    def playhead_seconds(self) -> float:
        """Monotonic playhead progress in seconds."""
        with self.lock:
            return self.total_samples_played / self.sample_rate

    def get_playhead_seconds(self) -> float:
        """Compatibility accessor for playhead progress in seconds."""
        return self.playhead_seconds

    def reset_playhead(self):
        """Explicitly reset the monotonic playhead counter (e.g. on new session)."""
        with self.lock:
            self.total_samples_played = 0

    def is_actively_playing(self) -> bool:
        """Returns True if any audio or fadeout tail is queued for output."""
        with self.lock:
            return self.size > 0 or self._tail_pos < self._tail_len

    def write(self, data: Union[np.ndarray, bytes, bytearray, memoryview], generation: Optional[int] = None) -> int:
        """Write audio into circular buffer with generation fencing and format normalization.

        - Converts bytes, bytearray, memoryview, and numpy arrays to 1D int16.
        - Downmixes 2D (N, 1) and (N, 2) arrays to 1D mono.
        - Scales normalized floats in [-1.0, 1.0] by 32767.0 and clips.
        - Clips integer inputs to [-32768, 32767].
        - Rejects stale writes where generation != self.generation.

        Returns the number of samples queued. That is fewer than the input when the buffer fills
        (the leading samples are queued, the rest are not) and 0 when the generation is stale or
        the buffer is full. The caller owns the remainder: wait for space and write it, or drop it.
        """
        if data is None:
            return 0

        # 1. Type normalization to numpy array
        arr: np.ndarray
        if isinstance(data, (bytes, bytearray)):
            nbytes = len(data)
            if nbytes % 2 != 0:
                data = data[:nbytes - (nbytes % 2)]
            if len(data) == 0:
                return 0
            arr = np.frombuffer(data, dtype=np.int16)
        elif isinstance(data, memoryview):
            if data.format in ('B', 'b', 'c') or data.itemsize == 1:
                nbytes = len(data)
                if nbytes % 2 != 0:
                    data = data[:nbytes - (nbytes % 2)]
                if len(data) == 0:
                    return 0
                arr = np.frombuffer(data, dtype=np.int16)
            else:
                arr = np.asarray(data)
        elif isinstance(data, np.ndarray):
            arr = data
        else:
            arr = np.asarray(data)

        if arr.size == 0:
            return 0

        # 2. Downmix 2D inputs to 1D mono
        if arr.ndim == 2:
            if arr.shape[1] == 1:
                arr = arr[:, 0]
            elif arr.shape[0] == 1 and arr.shape[1] > 2:
                arr = arr[0, :]
            elif arr.shape[1] == 2:
                if np.issubdtype(arr.dtype, np.floating):
                    arr = 0.5 * (arr[:, 0] + arr[:, 1])
                else:
                    arr = (arr[:, 0].astype(np.int64) + arr[:, 1].astype(np.int64)) // 2
            else:
                if np.issubdtype(arr.dtype, np.floating):
                    arr = np.mean(arr, axis=1)
                else:
                    arr = np.mean(arr.astype(np.float64), axis=1)
        elif arr.ndim > 2:
            arr = arr.reshape(-1)

        # 3. Clean NaNs/Infs, scale float to int16, clip integer ranges
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=1.0, neginf=-1.0)
            arr = np.clip(np.round(arr * 32767.0), -32768.0, 32767.0).astype(np.int16)
        elif arr.dtype != np.int16:
            arr = np.clip(arr, -32768, 32767).astype(np.int16)
        elif not arr.flags.contiguous:
            arr = np.ascontiguousarray(arr)

        length = len(arr)
        if length == 0:
            return 0

        # 4. Ring buffer write under lock
        with self.lock:
            if generation is not None and generation != self.generation:
                return 0

            available_space = self.capacity - self.size
            if length > available_space:
                length = available_space
                arr = arr[:length]
            if length == 0:
                return 0

            end1 = min(length, self.capacity - self.write_pos)
            self.buffer[self.write_pos : self.write_pos + end1] = arr[:end1]
            end2 = length - end1
            if end2 > 0:
                self.buffer[0:end2] = arr[end1:length]

            self.write_pos = (self.write_pos + length) % self.capacity
            self.size += length
            return length

    def drain(self, fade_ms: float = 2.0) -> int:
        """Drop all queued audio at once, with a short half-cosine fade-out, and return the samples dropped.

        Increments the generation fence, so writes from before the drain are refused. The fade
        is taken from the audio at the read position and attenuated to zero, so the output does
        not end on a step. It is capped at MAX_FADE_MS.

        A drain while an earlier fade tail is still unplayed keeps that tail: the output is
        already fading to silence, so the audio queued behind it has not been heard and is
        dropped without a second fade.
        """
        with self.lock:
            self.generation += 1
            dropped = self.size
            if self._tail_pos >= self._tail_len:
                self._tail_pos = 0
                self._tail_len = 0
                fade_samples = min(
                    int(round(self.sample_rate * (fade_ms / 1000.0))), self.size, self._max_fade_samples
                )
                if fade_samples > 0:
                    self._start_fade(fade_samples)
            self.read_pos = 0
            self.write_pos = 0
            self.size = 0
            return dropped

    def clear(self) -> None:
        """Empty the queue and the fade tail at once, with no fade: for a stream that was closed, where nothing queued
        before the close may play after a reopen. Increments the generation, like a drain."""
        with self.lock:
            self.generation += 1
            self._tail_pos = 0
            self._tail_len = 0
            self.read_pos = 0
            self.write_pos = 0
            self.size = 0

    def _start_fade(self, fade_samples: int) -> None:
        """Fill the fade-tail storage from the read position. Caller holds the lock; allocates no storage."""
        tail = self._tail_store[:fade_samples]
        if fade_samples > 1:
            # Everything is computed in preallocated float64 scratch: mixing int16 into a float
            # ufunc would make numpy allocate a cast buffer.
            raw = self._fade_raw[:fade_samples]
            end1 = min(fade_samples, self.capacity - self.read_pos)
            raw[:end1] = self.buffer[self.read_pos : self.read_pos + end1]
            if fade_samples > end1:
                raw[end1:] = self.buffer[0 : fade_samples - end1]
            window = self._fade_window[:fade_samples]
            np.multiply(self._fade_ramp[:fade_samples], np.pi / (fade_samples - 1), out=window)
            np.cos(window, out=window)
            window += 1.0
            window *= 0.5
            np.multiply(raw, window, out=raw)
            np.rint(raw, out=raw)
            tail[:] = raw
        else:
            tail[0] = 0
        self._tail_len = fade_samples

    def read_into(self, outdata: np.ndarray) -> int:
        """Fill a PortAudio output buffer (int16, mono or (frames, channels)) from the queue.

        Plays the fade tail first, then the queued audio, and zero-pads any shortfall. Allocates no
        sample storage. Advances the playhead, and returns the number of audio samples written
        (the padding is not counted).
        """
        if outdata is None or not isinstance(outdata, np.ndarray):
            return 0
        if outdata.dtype != np.int16 or outdata.ndim not in (1, 2):
            raise TypeError(f"read_into fills int16 buffers of 1 or 2 dimensions, got {outdata.dtype} with {outdata.ndim}")
        samples_requested = outdata.shape[0]
        if samples_requested <= 0:
            return 0

        with self.lock:
            filled = 0
            had_active_tail = self._tail_pos < self._tail_len

            # 1. Consume the fade tail if present
            if had_active_tail:
                take = min(self._tail_len - self._tail_pos, samples_requested)
                self._copy_to_outdata(outdata, 0, self._tail_store[self._tail_pos : self._tail_pos + take])
                filled += take
                self._tail_pos += take
                if self._tail_pos >= self._tail_len:
                    self._tail_pos = 0
                    self._tail_len = 0

            # 2. Read from circular buffer
            rem = samples_requested - filled
            if rem > 0 and self.size > 0:
                count = min(rem, self.size)
                end1 = min(count, self.capacity - self.read_pos)
                self._copy_to_outdata(outdata, filled, self.buffer[self.read_pos : self.read_pos + end1])
                end2 = count - end1
                if end2 > 0:
                    self._copy_to_outdata(outdata, filled + end1, self.buffer[0:end2])

                self.read_pos = (self.read_pos + count) % self.capacity
                self.size -= count
                self.total_samples_read += count
                filled += count

            # 3. Silence-pad any buffer underrun deficit
            if filled < samples_requested:
                self._zero_pad_outdata(outdata, filled)

            # Advance playhead by full requested samples only when active audio was emitted (prevents idle runaway)
            if filled > 0 or had_active_tail:
                self.total_samples_played += samples_requested
            return filled

    def read(self, samples_requested: int) -> np.ndarray:
        """Reads up to samples_requested samples into a newly allocated array.

        Guarded against negative or zero requests.
        Consumes the fade tail first if available.
        Updates monotonic playhead tracking.
        """
        if samples_requested <= 0:
            return np.zeros(0, dtype=np.int16)

        with self.lock:
            tail_len = self._tail_len - self._tail_pos
            total_avail = tail_len + self.size
            count = min(samples_requested, total_avail)
            if count == 0:
                return np.zeros(0, dtype=np.int16)

            out = np.empty(count, dtype=np.int16)
            filled = 0

            if tail_len > 0:
                take_tail = min(tail_len, count)
                out[:take_tail] = self._tail_store[self._tail_pos : self._tail_pos + take_tail]
                filled += take_tail
                self._tail_pos += take_tail
                if self._tail_pos >= self._tail_len:
                    self._tail_pos = 0
                    self._tail_len = 0

            rem = count - filled
            if rem > 0:
                end1 = min(rem, self.capacity - self.read_pos)
                out[filled : filled + end1] = self.buffer[self.read_pos : self.read_pos + end1]
                end2 = rem - end1
                if end2 > 0:
                    out[filled + end1 : count] = self.buffer[0:end2]

                self.read_pos = (self.read_pos + rem) % self.capacity
                self.size -= rem
                self.total_samples_read += rem
                filled += rem

            self.total_samples_played += filled
            return out

    @staticmethod
    def _copy_to_outdata(outdata: np.ndarray, offset: int, chunk: np.ndarray) -> None:
        """In-place copy of an int16 chunk into a 1D or 2D output buffer; a 2D buffer gets it on every channel."""
        chunk_len = len(chunk)
        if chunk_len == 0:
            return
        if outdata.ndim == 1:
            outdata[offset : offset + chunk_len] = chunk
        elif outdata.shape[1] == 1:
            outdata[offset : offset + chunk_len, 0] = chunk
        else:
            outdata[offset : offset + chunk_len, :] = chunk[:, np.newaxis]

    @staticmethod
    def _zero_pad_outdata(outdata: np.ndarray, start_idx: int) -> None:
        """In-place silence-pad of the part of an output buffer the queue could not fill."""
        outdata[start_idx:] = 0
