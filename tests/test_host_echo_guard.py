"""`host_output`: with `speakers`, speech heard while the host's speakers play is the agent's own voice, so it neither
interrupts nor starts a turn (Speak still does); with `headset` it is the user's, and the browser output is not guarded."""

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from fakes import FakeDriver, FakeOutputDriver, RecordingSocket
from voice_agent.audio.host_output import ECHO_HANGOVER_S, HostAudioOutput
from voice_agent.audio.hub import AudioHub, to_pcm16
from voice_agent.orchestrator.state_machine import SessionState
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.settings import Settings
from voice_agent.vad.energy_vad import VAD_FRAME_SAMPLES as FRAME_SAMPLES

SPEECH = 0.05


def pcm(rms: float, frames: int = 1, start_frame: int = 0) -> bytes:
    n = np.arange(start_frame * FRAME_SAMPLES, (start_frame + frames) * FRAME_SAMPLES)
    return to_pcm16((np.sin(2 * np.pi * 300.0 * n / 16000) * rms * np.sqrt(2)).astype(np.float32))


class Clock:
    def __init__(self) -> None:
        self.now = 500.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Rig:
    hub: AudioHub
    manager: ConnectionManager
    output: HostAudioOutput
    driver: FakeOutputDriver
    clock: Clock
    utterances: list[bytes]
    base: int  # the audio generation once the output was chosen: switching stops audio, which counts as one

    async def send(self, audio: bytes) -> None:
        self.hub.feed_browser(audio)
        await self.hub.idle()

    async def queue_audio(self, samples: int = 24000) -> None:
        assert await self.output.play(np.full(samples, 1000, dtype=np.int16)) is not None


async def build(audio_output: str = "host", host_output: str = "speakers") -> Rig:
    manager = ConnectionManager(session=SessionState(listen_deadline_s=30.0, followup_window_s=30.0))
    clock = Clock()
    driver = FakeOutputDriver()
    output = HostAudioOutput(stream_factory=driver, clock=clock)
    manager.attach_host_output(output)
    manager.set_host_output(host_output)
    utterances: list[bytes] = []
    hub = AudioHub(manager, settings=Settings(), on_utterance=utterances.append, host_stream_factory=FakeDriver())
    manager.attach_hub(hub)
    hub.start()
    await manager.switch_audio_output(audio_output)
    return Rig(hub, manager, output, driver, clock, utterances, manager.generation)


async def teardown(rig: Rig) -> None:
    await rig.hub.close()
    rig.manager.session.transition("PAUSED", "test over")
    await rig.manager.tasks.cancel_all()
    await rig.output.close()


@pytest.fixture
async def speakers() -> AsyncIterator[Rig]:
    rig = await build()
    yield rig
    await teardown(rig)


async def test_speech_over_playing_speakers_does_not_barge_in(speakers: Rig) -> None:
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio()

    await speakers.send(pcm(SPEECH, 12))

    assert speakers.manager.state == "NARRATING"
    assert speakers.manager.generation == speakers.base


async def test_the_meter_still_moves_while_the_speakers_play(speakers: Rig) -> None:
    tab = RecordingSocket()
    await speakers.manager.connect(tab)  # type: ignore[arg-type]
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio()

    await speakers.send(pcm(SPEECH, 6))
    await tab.wait_until(lambda: bool(tab.messages("vad_event")))

    assert tab.messages("vad_event")[0]["dbfs"] > -40.0  # a speech-level frame (0.05 RMS is -26 dBFS), reported as it is


async def test_the_fade_out_after_a_drain_and_the_echo_after_it_still_count_as_playing(speakers: Rig) -> None:
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio()
    speakers.output.drain()  # a barge-in or a pause happened a moment ago

    await speakers.send(pcm(SPEECH, 12))

    assert speakers.manager.generation == speakers.base  # no second barge-in on the room's echo of the first

    speakers.driver.stream.pull(480)  # the stream plays the fade-out
    speakers.clock.now += ECHO_HANGOVER_S + 0.01
    await speakers.send(pcm(0.0, 40, start_frame=12))  # quiet, so the next speech is a new onset
    await speakers.send(pcm(SPEECH, 12, start_frame=52))
    assert speakers.manager.generation == speakers.base + 1 and speakers.manager.state == "LISTENING"


async def test_the_gap_between_two_clips_is_guarded_too(speakers: Rig) -> None:
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio(2400)
    speakers.driver.stream.pull(4800)  # the first clip has played out; the next is still being made
    await asyncio.sleep(0)
    speakers.clock.now += ECHO_HANGOVER_S / 2

    await speakers.send(pcm(SPEECH, 12))

    assert speakers.manager.state == "NARRATING"


async def test_speech_does_not_start_a_hands_free_turn_while_the_speakers_play(speakers: Rig) -> None:
    speakers.manager.session.enter_listening("test")
    await speakers.queue_audio()

    await speakers.send(pcm(SPEECH, 12))
    await speakers.send(pcm(0.0, 60, start_frame=12))  # and then the silence that would end a turn

    assert not speakers.manager.accumulator.is_speaking
    assert speakers.utterances == []


async def test_speech_starts_a_turn_once_the_speakers_have_gone_quiet(speakers: Rig) -> None:
    speakers.manager.session.enter_listening("test")
    await speakers.queue_audio()
    speakers.driver.stream.pull(48000)  # played out
    await asyncio.sleep(0)
    speakers.clock.now += ECHO_HANGOVER_S + 0.01

    await speakers.send(pcm(SPEECH, 6))

    assert speakers.manager.accumulator.is_speaking


async def test_speak_still_stops_the_speakers_and_records_a_turn_while_they_play(speakers: Rig) -> None:
    """Push-to-talk is not the detector's decision, so the guard does not touch it."""
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio()
    assert speakers.manager.speakers_are_playing()

    speakers.manager.trigger_barge_in()  # what Speak does ...
    speakers.manager.clear_audio_turn()
    speakers.manager.session.hold_deadline(30.0)  # ... and holds the turn open
    assert speakers.manager.speakers_are_playing()  # the hangover has not passed
    await speakers.send(pcm(SPEECH, 6))

    assert speakers.manager.state == "LISTENING" and speakers.manager.generation == speakers.base + 1
    assert speakers.manager.accumulator.is_speaking


async def test_headset_lets_speech_interrupt_the_playing_speakers() -> None:
    rig = await build(host_output="headset")
    try:
        rig.manager.session.transition("NARRATING", "test")
        await rig.queue_audio()
        assert not rig.manager.speakers_are_playing()

        await rig.send(pcm(SPEECH, 6))

        assert rig.manager.state == "LISTENING" and rig.manager.generation == rig.base + 1
        assert rig.manager.get_state_sync_message().flushed_ms is not None  # and the audio was cut
    finally:
        await teardown(rig)


async def test_changing_the_setting_to_headset_takes_effect_at_once(speakers: Rig) -> None:
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio()
    await speakers.send(pcm(SPEECH, 6))
    assert speakers.manager.state == "NARRATING"
    await speakers.send(pcm(0.0, 40, start_frame=6))

    speakers.manager.set_host_output("headset")
    await speakers.send(pcm(SPEECH, 6, start_frame=46))

    assert speakers.manager.state == "LISTENING"


async def test_the_browser_output_is_never_guarded() -> None:
    rig = await build(audio_output="browser", host_output="speakers")
    try:
        rig.manager.session.transition("NARRATING", "test")

        await rig.send(pcm(SPEECH, 6))

        assert not rig.manager.speakers_are_playing()
        assert rig.manager.state == "LISTENING"
    finally:
        await teardown(rig)


async def test_the_host_microphone_is_guarded_the_same_way(speakers: Rig) -> None:
    driver = FakeDriver()
    speakers.hub._host._stream_factory = driver  # the rig's hub opens this fake when the host microphone is chosen
    assert await speakers.hub.set_source("host") == "host"
    speakers.manager.session.transition("NARRATING", "test")
    await speakers.queue_audio()
    stream: Any = driver.streams[0]

    for index in range(8):
        block = np.frombuffer(pcm(SPEECH, 1, start_frame=index), dtype="<i2").reshape(-1, 1).copy()
        stream.callback(block, len(block), None, None)
        await asyncio.sleep(0)
    await speakers.hub.idle()

    assert speakers.manager.state == "NARRATING" and speakers.manager.generation == speakers.base
