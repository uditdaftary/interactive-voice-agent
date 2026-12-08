"""The host output: a ring buffer read by an output stream, the writer that feeds it, and the drain that stops it."""

import asyncio
import threading
import time

import numpy as np
import pytest

from fakes import FakeOutputDriver
from voice_agent.audio.host_output import ECHO_HANGOVER_S, OUTPUT_SAMPLE_RATE, HostAudioOutput

BLOCK = 480  # what a stream asks for at a time: 20 ms


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def ramp(count: int, start: int = 1) -> np.ndarray:
    """Samples that are all different and never 0 or -1, so a missing, repeated or reordered one shows."""
    return ((np.arange(count) + start) % 30000 + 1).astype(np.int16)


async def opened(driver: FakeOutputDriver | None = None, **kwargs: object) -> tuple[HostAudioOutput, FakeOutputDriver, list[str]]:
    driver = driver or FakeOutputDriver()
    lost: list[str] = []
    output = HostAudioOutput(stream_factory=driver, **kwargs)  # type: ignore[arg-type]
    await output.open(lost.append)
    return output, driver, lost


async def settle() -> None:
    """Let the loop run what the stream's thread posted with call_soon_threadsafe."""
    for _ in range(3):
        await asyncio.sleep(0)


def pull_all(driver: FakeOutputDriver, frames: int = BLOCK, limit: int = 5000) -> np.ndarray:
    """Pull blocks until the stream has taken everything, and return all it played, padding included."""
    stream = driver.stream
    for _ in range(limit):
        stream.pull(frames)
    return stream.heard_all()


async def test_open_starts_a_mono_16_bit_stream_at_the_output_rate() -> None:
    output, driver, _ = await opened()

    assert output.is_open and len(driver.streams) == 1
    stream = driver.stream
    assert stream.started
    assert (stream.kwargs["samplerate"], stream.kwargs["channels"], stream.kwargs["dtype"]) == (OUTPUT_SAMPLE_RATE, 1, "int16")


async def test_close_stops_and_closes_the_stream_and_is_safe_to_repeat() -> None:
    output, driver, _ = await opened()

    await output.close()
    await output.close()

    assert not output.is_open
    assert driver.stream.stopped and driver.stream.closed


async def test_a_stream_that_cannot_be_opened_raises_and_leaves_nothing_open() -> None:
    output = HostAudioOutput(stream_factory=FakeOutputDriver(fail=OSError("no output device")))

    with pytest.raises(OSError, match="no output device"):
        await output.open(lambda detail: None)

    assert not output.is_open


async def test_a_stream_that_will_not_start_is_released_and_the_error_raised() -> None:
    driver = FakeOutputDriver(start_fails=RuntimeError("device busy"))
    output = HostAudioOutput(stream_factory=driver)

    with pytest.raises(RuntimeError, match="device busy"):
        await output.open(lambda detail: None)

    assert not output.is_open
    assert driver.stream.stopped and driver.stream.closed


async def test_a_clip_is_played_whole_and_in_order_then_silence() -> None:
    output, driver, _ = await opened()
    clip = ramp(2000)

    queued = await output.play(clip)

    assert queued is not None and (queued.start, queued.end) == (0, 2000)
    heard = driver.stream.pull(2500)
    assert np.array_equal(heard[:2000], clip)
    assert np.all(heard[2000:] == 0)


async def test_a_second_clip_starts_where_the_first_ended() -> None:
    output, driver, _ = await opened()

    first = await output.play(ramp(1000))
    second = await output.play(ramp(500, start=7000))

    assert first is not None and second is not None
    assert (second.start, second.end) == (first.end, first.end + 500)


async def test_a_pause_is_added_only_behind_audio_that_is_still_queued() -> None:
    output, driver, _ = await opened()

    first = await output.play(ramp(1000), gap_s=0.1)  # nothing queued: no pause
    second = await output.play(ramp(500), gap_s=0.1)  # behind the first: 0.1 s of silence first

    assert first is not None and second is not None
    assert first.start == 0
    assert second.start == first.end + 2400
    heard = driver.stream.pull(4000)
    assert np.all(heard[1000:3400] == 0) and np.all(heard[3400:3900] != 0)


async def test_a_clip_is_done_when_the_stream_has_played_its_last_sample() -> None:
    output, driver, _ = await opened()
    queued = await output.play(ramp(1000))
    assert queued is not None

    driver.stream.pull(BLOCK)
    await settle()
    assert not queued.done.done()

    driver.stream.pull(BLOCK)
    driver.stream.pull(BLOCK)  # 1440 samples asked for, 1000 queued
    await settle()
    assert queued.done.result() is True


async def test_a_clip_is_done_only_after_the_device_has_played_what_the_stream_took() -> None:
    output, driver, _ = await opened(FakeOutputDriver(latency=0.03))
    queued = await output.play(ramp(1000))
    assert queued is not None

    driver.stream.pull(1000)  # the buffer is empty, but the device still holds the last 30 ms
    await settle()
    assert not queued.done.done()
    assert output.is_playing()

    async with asyncio.timeout(2):
        assert await queued.done is True


async def test_a_drain_stops_a_clip_the_device_still_holds_from_being_done() -> None:
    output, driver, _ = await opened(FakeOutputDriver(latency=0.03))
    queued = await output.play(ramp(1000))
    assert queued is not None
    driver.stream.pull(1000)
    await settle()

    output.drain()

    assert queued.done.result() is False
    await asyncio.sleep(0.06)  # the timer for the device's latency was cancelled with it
    assert queued.done.result() is False


async def test_a_watched_position_is_reached_as_the_stream_passes_it() -> None:
    output, driver, _ = await opened()
    await output.play(ramp(3000))
    reached = output.watch(1500)

    driver.stream.pull(1440)
    await settle()
    assert not reached.done()

    driver.stream.pull(BLOCK)
    await settle()
    assert reached.result() is True


async def test_a_position_already_passed_is_reached_at_once() -> None:
    output, driver, _ = await opened()
    await output.play(ramp(1000))
    driver.stream.pull(1000)

    assert output.watch(500).result() is True


async def test_the_stream_thread_wakes_the_loop_only_when_something_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    output, driver, _ = await opened()
    loop = asyncio.get_running_loop()
    wakes: list[object] = []
    real = loop.call_soon_threadsafe
    monkeypatch.setattr(loop, "call_soon_threadsafe", lambda callback, *args: (wakes.append(callback), real(callback, *args))[1])
    await output.play(ramp(2000))

    for _ in range(4):
        driver.stream.pull(BLOCK)
    assert wakes == []  # no writer is waiting and nothing is watched: the callback only reads

    reached = output.watch(1900)
    for _ in range(4):
        driver.stream.pull(BLOCK)
    await settle()
    assert reached.result() is True
    assert len(wakes) == 1  # one wake-up for the position, not one per block


async def test_a_clip_larger_than_the_buffer_is_written_as_the_stream_makes_room() -> None:
    output, driver, _ = await opened(queue_seconds=0.1)  # room for 2400 samples
    clip = ramp(7000)

    writing = asyncio.create_task(output.play(clip))
    await settle()
    assert not writing.done()  # waiting for room, and not truncated

    heard = []
    while not writing.done():
        heard.append(driver.stream.pull(BLOCK))
        await settle()
    queued = writing.result()
    assert queued is not None and (queued.start, queued.end) == (0, 7000)
    for _ in range(8):
        heard.append(driver.stream.pull(BLOCK))

    played = np.concatenate(heard)
    assert np.array_equal(played[:7000], clip)
    assert np.all(played[7000:] == 0)


async def test_a_stream_pulling_from_its_own_thread_plays_a_clip_through_the_waiting_writer() -> None:
    output, driver, _ = await opened(queue_seconds=0.1)
    stopped = threading.Event()

    def device() -> None:
        while not stopped.is_set():
            driver.stream.pull(BLOCK)
            time.sleep(0.001)

    thread = threading.Thread(target=device, daemon=True)
    thread.start()
    clip = ramp(9000)
    try:
        async with asyncio.timeout(10):
            queued = await output.play(clip)
            assert queued is not None
            assert await queued.done is True
    finally:
        stopped.set()
        thread.join()

    played = driver.stream.heard_all()
    assert np.array_equal(played[played != 0], clip)  # whole, in order, once


async def test_a_drain_while_a_clip_waits_for_room_drops_the_rest_of_it() -> None:
    output, driver, _ = await opened(queue_seconds=0.1)
    clip = ramp(7000)
    writing = asyncio.create_task(output.play(clip))
    await settle()
    driver.stream.pull(BLOCK)
    await settle()

    output.drain()
    await settle()

    assert await writing is None
    heard = np.concatenate([driver.stream.pull(BLOCK) for _ in range(20)])
    # What follows the drain is its 2 ms fade-out and silence: none of the clip after the cut reaches the speakers.
    assert np.count_nonzero(heard) <= 48
    assert output.generation == 1


async def test_a_drain_reports_what_it_dropped_and_how_long_it_took() -> None:
    output, driver, _ = await opened()
    await output.play(ramp(12000))  # 0.5 s
    driver.stream.pull(2400)  # 0.1 s played

    report = output.drain()

    assert report.flushed_ms == pytest.approx(400.0)
    assert 0.0 <= report.stop_latency_ms < 100.0
    assert driver.stream.pull(BLOCK)[0] != 0  # the fade-out starts where the audio stopped
    assert np.all(driver.stream.pull(BLOCK) == 0)


async def test_a_drain_releases_every_watcher_with_false() -> None:
    output, driver, _ = await opened()
    queued = await output.play(ramp(12000))
    assert queued is not None
    word = output.watch(6000)

    output.drain()

    assert queued.done.result() is False and word.result() is False


async def test_a_second_drain_before_the_fade_out_played_keeps_the_fade_out() -> None:
    output, driver, _ = await opened()
    await output.play(ramp(12000, start=5000))
    output.drain()
    output.drain()

    heard = driver.stream.pull(BLOCK)

    assert np.count_nonzero(heard) >= 40  # the 48-sample fade-out was played once, whole


async def test_the_speakers_count_as_playing_from_the_first_write_until_the_hangover_after_the_last_sound() -> None:
    clock = Clock()
    output, driver, _ = await opened(clock=clock)
    assert not output.is_playing()

    queued = await output.play(ramp(2000))
    assert queued is not None
    assert output.is_playing()  # queued, not yet played

    driver.stream.pull(2400)
    await settle()
    assert queued.done.result() is True
    assert output.is_playing()  # just ended: the room still carries it
    clock.now += ECHO_HANGOVER_S - 0.01
    assert output.is_playing()
    clock.now += 0.02
    assert not output.is_playing()


async def test_the_gap_between_two_clips_is_still_playing() -> None:
    clock = Clock()
    output, driver, _ = await opened(clock=clock)
    first = await output.play(ramp(1000))
    assert first is not None
    driver.stream.pull(BLOCK * 3)
    await settle()
    assert first.done.result() is True  # the first has played out; the second is not written yet

    clock.now += 0.1

    assert output.is_playing()


async def test_a_clip_being_written_counts_as_playing_even_before_any_sample_is_queued() -> None:
    output, driver, _ = await opened(queue_seconds=0.05)
    writing = asyncio.create_task(output.play(ramp(5000)))
    await settle()

    assert output.is_playing()
    output.drain()
    await writing


async def test_after_a_drain_the_speakers_count_as_playing_for_the_hangover_and_the_devices_latency() -> None:
    clock = Clock()
    output, driver, _ = await opened(FakeOutputDriver(latency=0.1), clock=clock)
    await output.play(ramp(12000))
    output.drain()
    driver.stream.pull(BLOCK)  # the fade-out leaves the buffer
    assert output.is_playing()

    clock.now += ECHO_HANGOVER_S + 0.1 - 0.01
    assert output.is_playing()
    clock.now += 0.02
    assert not output.is_playing()


async def test_a_stream_that_stops_by_itself_reports_it_and_frees_whoever_waits() -> None:
    output, driver, lost = await opened(queue_seconds=0.05)
    queued = await output.play(ramp(1000))
    assert queued is not None
    writing = asyncio.create_task(output.play(ramp(9000)))
    await settle()

    driver.stream.lose()
    await settle()

    assert lost == ["the output stream stopped"]
    assert queued.done.result() is False
    await asyncio.wait_for(writing, 1)  # released, not stuck


async def test_closing_the_stream_ourselves_is_not_a_loss() -> None:
    output, driver, lost = await opened()
    stream = driver.stream

    await output.close()  # the fake, like PortAudio, reports the stream finished as it stops
    await settle()

    assert stream.finished_reports == 1 and lost == []


async def test_a_stream_reopened_after_a_loss_plays_and_a_second_loss_is_reported() -> None:
    driver = FakeOutputDriver()
    output, _, first = await opened(driver)
    driver.stream.lose()
    await settle()
    assert first == ["the output stream stopped"]
    await output.close()
    assert await output.play(ramp(100)) is None  # closed: nothing is queued for a stream that is gone

    second: list[str] = []
    await output.open(second.append)
    clip = ramp(3 * BLOCK)
    queued = await output.play(clip)
    assert queued is not None and len(driver.streams) == 2
    played = driver.stream.pull(3 * BLOCK)
    assert np.array_equal(played, clip)
    await settle()
    assert queued.done.result() is True

    driver.stream.lose()  # a second pull-out
    await settle()

    assert second == ["the output stream stopped"] and first == ["the output stream stopped"]


async def test_a_finished_report_from_a_stream_closed_earlier_does_not_make_the_reopened_one_lost() -> None:
    driver = FakeOutputDriver()
    output, _, _ = await opened(driver)
    old = driver.stream
    await output.close()
    second: list[str] = []
    await output.open(second.append)

    old.finished_callback()  # PortAudio's thread, late with the old stream's report
    await settle()

    assert second == []
    queued = await output.play(ramp(BLOCK))
    assert queued is not None and np.array_equal(driver.stream.pull(BLOCK), ramp(BLOCK))


async def test_what_was_queued_before_a_close_does_not_play_after_a_reopen() -> None:
    driver = FakeOutputDriver()
    output, _, _ = await opened(driver)
    await output.play(ramp(5000))
    output.drain()  # leaves a fade-out unplayed
    await output.close()

    await output.open(lambda detail: None)

    assert np.all(driver.stream.pull(BLOCK) == 0) and len(driver.streams) == 2


async def test_a_clip_played_to_a_closed_output_is_refused() -> None:
    output = HostAudioOutput(stream_factory=FakeOutputDriver())

    assert await output.play(ramp(100)) is None


async def test_a_drain_on_an_idle_output_reports_nothing_flushed() -> None:
    output, driver, _ = await opened()

    report = output.drain()

    assert report.flushed_ms == 0.0


def test_a_test_that_reaches_the_real_output_stream_fails() -> None:
    output = HostAudioOutput()

    with pytest.raises(pytest.fail.Exception, match="real speakers"):
        asyncio.run(output.open(lambda detail: None))
