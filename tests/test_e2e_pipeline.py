"""Tier 3: End-to-end integration over the WebSocket.

Validates the integration of `create_app()`, `ConnectionManager`, `AudioRingBuffer` and `CursorTracker`: the word
cursor follows the playhead and is broadcast with its pre-roll resumption text. The microphone path (frames,
detector, barge-in, turn end) is tested through the real endpoint in `test_turn_taking.py` and `test_audio_hub.py`.
"""

import asyncio

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakes import FakeLLM, FakeSearch, FakeTts
from voice_agent.audio.ring_buffer import AudioRingBuffer
from voice_agent.cursor.tracker import CursorTracker
from voice_agent.server.app import create_app
from voice_agent.server.connection_manager import ConnectionManager
from voice_agent.server.schemas import CursorUpdateMessage
from voice_agent.settings import Settings


def safe_broadcast_json(manager: ConnectionManager, message) -> None:
    """Thread-safe and loop-safe broadcast helper for sync callbacks and tests."""
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(manager.broadcast_json(message))
    except RuntimeError:
        asyncio.run(manager.broadcast_json(message))



@pytest.fixture
def e2e_system():
    """The app, its connection manager, a playback ring buffer and a cursor over three sentences."""
    manager = ConnectionManager()
    app = create_app(
        connection_manager=manager,
        settings=Settings.fast(),
        llm_client=FakeLLM(tokens=["Arasaka ", "is ", "a ", "megacorporation."], web_search_enabled=False),
        tts=FakeTts(),
        search=FakeSearch(),
    )
    ring_buffer = AudioRingBuffer(capacity_samples=24000 * 5, sample_rate=24000)
    story_sentences = [
        "In the neon-soaked alleys of Night City, rain drummed against the pavement.",
        "David Martinez adjusted his cyberware jacket as sirens echoed in the distance.",
        "Lucy stood quietly on the rooftop watching the orbital shuttles rise into the sky.",
    ]
    return {"app": app, "manager": manager, "ring_buffer": ring_buffer, "cursor": CursorTracker(story_sentences)}


def test_e2e_word_cursor_tracking_and_resumption(e2e_system) -> None:
    """Test playhead progress drives cursor advance, WebSocket updates, and pre-roll cues."""
    app = e2e_system["app"]
    manager = e2e_system["manager"]
    cursor: CursorTracker = e2e_system["cursor"]
    ring_buffer: AudioRingBuffer = e2e_system["ring_buffer"]

    assert cursor.current_sentence().startswith("In the neon-soaked")

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as ws:
            _ = ws.receive_json()  # Handshake

            # Simulate writing 24,000 samples (1.0 second @ 24kHz) to ring buffer
            audio_samples = np.zeros(24000, dtype=np.int16)
            ring_buffer.write(audio_samples)

            # Simulate playback consumption of 1.0 second (24,000 samples)
            _ = ring_buffer.read(24000)

            assert ring_buffer.playhead_seconds >= 1.0

            # At 150 WPM (2.5 words/sec), 1.0s elapsed is word offset 2
            word_offset = int(ring_buffer.playhead_seconds * 2.5)
            cursor.record_progress(word_offset=word_offset)
            manager.update_cursor(
                sentence_idx=cursor.pos.sentence_idx,
                word_offset=cursor.pos.word_offset,
            )

            # Broadcast cursor update to WebSocket
            cursor_msg = CursorUpdateMessage(
                sentence_idx=cursor.pos.sentence_idx,
                word_offset=cursor.pos.word_offset,
                char_offset=0,
                total_sentences=len(cursor.sentences),
                sentence_text=cursor.current_sentence(),
            )
            safe_broadcast_json(manager, cursor_msg)

            ws_msg = ws.receive_json()
            assert ws_msg["type"] == "cursor_update"
            assert ws_msg["sentence_idx"] == 0
            assert ws_msg["word_offset"] == word_offset
            assert "neon-soaked" in ws_msg["sentence_text"]

            # Verify pre-roll resumption text
            resumption = cursor.get_resumption_text(pre_roll_words=2)
            assert len(resumption) > 0
            assert "neon-soaked" in resumption or "alleys" in resumption
