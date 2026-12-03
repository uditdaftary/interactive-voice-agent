"""Tests for Server-Side Neural STT WebSocket Streaming Protocol & Pipeline."""

import asyncio
import threading
import time
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from voice_agent.orchestrator.state_machine import SessionState
from voice_agent.server.app import create_app
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.server.schemas import (
    UserSpeechTranscriptMessage,
    VoiceEndMessage,
    parse_client_message,
)
from voice_agent.server.websocket import _decode_if_current, submit_turn
from voice_agent.stt.backends import Transcript
from fakes import FakeStt, receive_event, wait_until


# ============================================================================
# Schema Tests
# ============================================================================


def test_user_speech_transcript_schema() -> None:
    """Test UserSpeechTranscriptMessage serialization, defaults, and deserialization."""
    msg = UserSpeechTranscriptMessage(
        transcript="what is arasaka",
        is_final=True,
        latency_ms=45.2,
    )
    assert msg.type == "user_speech_transcript"
    assert msg.transcript == "what is arasaka"
    assert msg.is_final is True
    assert msg.latency_ms == 45.2

    # Serialization check
    data = msg.model_dump()
    assert data["type"] == "user_speech_transcript"
    assert data["transcript"] == "what is arasaka"
    assert data["is_final"] is True
    assert data["latency_ms"] == 45.2

    # Defaults check
    msg_default = UserSpeechTranscriptMessage(transcript="hello night city")
    assert msg_default.is_final is True
    assert msg_default.latency_ms is None

    # Deserialization check
    parsed = UserSpeechTranscriptMessage.model_validate(data)
    assert parsed.transcript == "what is arasaka"
    assert parsed.is_final is True
    assert parsed.latency_ms == 45.2


def test_voice_end_message_parsing() -> None:
    """Test parse_client_message supports voice_end and its aliases."""
    msg = parse_client_message({"type": "voice_end"})
    assert isinstance(msg, VoiceEndMessage)
    assert msg.type == "voice_end"

    # JSON string payload
    msg_str = parse_client_message('{"type": "voice_end"}')
    assert isinstance(msg_str, VoiceEndMessage)

    # Alias speech_end
    msg_alias = parse_client_message({"type": "speech_end"})
    assert isinstance(msg_alias, VoiceEndMessage)


# ============================================================================
# WebSocket Bi-Directional STT Streaming Integration Tests
# ============================================================================


def test_websocket_voice_end_triggers_stt_transcription_and_interruption() -> None:
    """Test streaming PCM chunks during LISTENING and sending voice_end broadcasts transcript."""
    manager = ConnectionManager()
    mock_stt = FakeStt("what is arasaka")
    manager.stt_engine = mock_stt

    mock_engine = MagicMock()

    app = create_app(connection_manager=manager, narration_engine=mock_engine)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            # 1. Receive initial state_sync
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state_sync"

            # 2. Trigger barge-in -> state switches to LISTENING
            ws.send_json({"type": "voice_start"})
            _ = ws.receive_json()  # barge_in event
            state_msg = ws.receive_json()  # state_sync
            assert state_msg["state"] == "LISTENING"

            # 3. Stream 16kHz speech PCM chunk
            t = np.linspace(0, 0.5, 8000, endpoint=False)
            speech_chunk = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16).tobytes()
            ws.send_bytes(speech_chunk)

            # 4. Client signals end of voice turn
            ws.send_json({"type": "voice_end"})

            # 5. Expect UserSpeechTranscriptMessage broadcast
            transcript_event = receive_event(ws)
            assert transcript_event["type"] == "user_speech_transcript"
            assert transcript_event["transcript"] == "what is arasaka"
            assert transcript_event["is_final"] is True
            assert "latency_ms" in transcript_event

            # 6. Verify the narration engine was asked the question
            mock_engine.ask.assert_called_once_with("what is arasaka")


def test_websocket_turn_accumulator_automatic_speech_segmentation() -> None:
    """The server's speech detector ends the turn after the silence that follows speech, and starts the transcription."""
    manager = ConnectionManager()
    manager.stt_engine = FakeStt("query via auto pause")

    mock_engine = MagicMock()

    app = create_app(connection_manager=manager, narration_engine=mock_engine)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()  # Handshake

            # Server-detected speech starts the turn. (A push-to-talk click holds the turn open until voice_end,
            # so silence would not end it.)
            client.portal.call(manager.trigger_barge_in)
            _ = ws.receive_json()  # barge_in
            _ = ws.receive_json()  # state_sync

            # Send 300ms speech audio (4800 samples @ 16kHz)
            t = np.linspace(0, 0.3, 4800, endpoint=False)
            speech_chunk = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16).tobytes()
            ws.send_bytes(speech_chunk)

            # Send 1.5 s of silence (24000 samples @ 16kHz): past the detector's 1.4 s turn end
            silence_chunk = np.zeros(24000, dtype=np.int16).tobytes()
            ws.send_bytes(silence_chunk)

            # Receive automatically broadcasted transcript
            transcript_event = receive_event(ws)
            assert transcript_event["type"] == "user_speech_transcript"
            assert transcript_event["transcript"] == "query via auto pause"
            assert transcript_event["is_final"] is True

            mock_engine.ask.assert_called_once_with("query via auto pause")


def test_websocket_binary_pcm_ignored_when_not_listening() -> None:
    """Test audio frames received when the session is not LISTENING do not trigger transcription."""
    manager = ConnectionManager()
    manager.stt_engine = FakeStt("should not transcribe")

    mock_engine = MagicMock()

    app = create_app(connection_manager=manager, narration_engine=mock_engine)

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()  # Handshake

            assert manager.state == "PAUSED"

            # Send speech audio while not listening
            speech_chunk = (np.ones(3200, dtype=np.int16) * 10000).tobytes()
            ws.send_bytes(speech_chunk)

            # Send voice_end
            ws.send_json({"type": "voice_end"})

            # Send harmless action to verify connection is alive
            ws.send_json({"type": "set_cadence", "cadence": 1.2})
            # The voice_end is answered with where the session is, after the audio before it has been handled; the
            # cadence change is answered at once. Either may come first, and both are state_sync.
            answers = [receive_event(ws), receive_event(ws)]
            assert [(m["type"], m["state"]) for m in answers] == [("state_sync", "PAUSED")] * 2
            # Were the voice_end answer lost, the second receive would block for ever instead of failing.
            assert sorted(m["cadence"] == 1.2 for m in answers) == [False, True]

            # The engine should NOT have been asked anything
            mock_engine.ask.assert_not_called()


# ============================================================================
# One transcription thread (#102)
# ============================================================================


class OneAtATimeStt:
    """A recognizer that notes how many decodes ran at once and on which thread. The first decode is held until
    `release_first` is set; every later one takes a few milliseconds, so two at once would overlap."""

    def __init__(self, *, held_first: bool = True) -> None:
        self._lock = threading.Lock()
        self.running = 0
        self.most_running = 0
        self.inputs: list[bytes] = []
        self.threads: list[str] = []
        self.first_started = threading.Event()
        self.release_first = threading.Event()
        if not held_first:
            self.release_first.set()

    def transcribe(self, pcm16: bytes, sample_rate: int = 16000) -> Transcript:
        with self._lock:
            self.running += 1
            self.most_running = max(self.most_running, self.running)
            self.inputs.append(bytes(pcm16))
            self.threads.append(threading.current_thread().name)
            first = len(self.inputs) == 1
        try:
            if first:
                self.first_started.set()
                assert self.release_first.wait(5), "the test never released the first decode"
            else:
                time.sleep(0.01)
            return Transcript(f"utterance {pcm16[0]}")
        finally:
            with self._lock:
                self.running -= 1


async def test_six_turns_behind_a_slow_decode_run_one_decode_at_a_time_and_the_newest_is_answered() -> None:
    manager = ConnectionManager(session=SessionState(listen_deadline_s=30.0, followup_window_s=30.0))
    stt = OneAtATimeStt()
    engine = MagicMock()
    manager.session.enter_listening("barge_in")
    submit_turn(object(), manager, engine, stt, bytes([1]) * 3200, None)
    async with asyncio.timeout(5):
        await asyncio.to_thread(stt.first_started.wait, 5)

    for round_number in range(2, 7):
        manager.trigger_barge_in()  # the user speaks again: a newer turn, and the older one is abandoned
        submit_turn(object(), manager, engine, stt, bytes([round_number]) * 3200, None)
        await asyncio.sleep(0.02)  # the new turn reaches the decoder's queue, behind the slow decode
    stt.release_first.set()
    task = manager.tasks.get("stt")
    assert task is not None
    await asyncio.wait([task], timeout=5)

    assert stt.most_running == 1
    assert [utterance[0] for utterance in stt.inputs] == [1, 6]  # the decode in flight, then the newest: 2 to 5 never ran
    engine.ask.assert_called_once_with("utterance 6")  # the abandoned turn 1's result was dropped
    manager.session.transition("PAUSED", "test over")  # stops the deadline timer
    manager.shutdown_stt_executor()
    await manager.tasks.cancel_all()


async def test_a_decode_that_reaches_the_front_after_its_turn_ended_is_skipped() -> None:
    session = SessionState(listen_deadline_s=30.0, followup_window_s=30.0)
    stt = FakeStt("words")
    session.enter_listening("barge_in")
    turn = session.turn_id
    pcm = b"\x01\x00" * 1600

    assert _decode_if_current(session, turn, stt, pcm) is not None  # its turn is the current one

    session.enter_listening("barge_in")  # the user spoke again: a newer turn
    assert _decode_if_current(session, turn, stt, pcm) is None
    session.transition("PAUSED", "test over")  # the session moved on: even the current turn number is not listened to
    assert _decode_if_current(session, session.turn_id, stt, pcm) is None
    assert stt.calls == [len(pcm)]  # only the first was decoded


def test_microphone_turns_are_decoded_on_the_stt_thread_and_the_thread_is_stopped_with_the_app() -> None:
    manager = ConnectionManager()
    stt = OneAtATimeStt(held_first=False)
    manager.stt_engine = stt
    engine = MagicMock()
    app = create_app(connection_manager=manager, narration_engine=engine)

    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"type": "voice_start"})
        ws.send_bytes((np.ones(3200, dtype=np.int16) * 3000).tobytes())
        ws.send_json({"type": "voice_end"})
        assert wait_until(lambda: engine.ask.called)

    assert stt.threads == ["stt_0"]  # not the default executor's "asyncio_0"
    assert manager._stt_executor is None  # stopped at shutdown
