"""Tests for Server-Side Neural STT WebSocket Streaming Protocol & Pipeline."""

from unittest.mock import MagicMock
import numpy as np
from fastapi.testclient import TestClient

from voice_agent.server.app import create_app
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.server.schemas import (
    UserSpeechTranscriptMessage,
    VoiceEndMessage,
    parse_client_message,
)
from fakes import FakeStt, receive_event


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
