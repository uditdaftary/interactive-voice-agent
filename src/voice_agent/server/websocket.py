"""WebSocket Router and Protocol Handler for Interactive Voice Agent HUD.

Exposes bi-directional streaming endpoint at `/ws` multiplexing JSON control / telemetry
and raw binary audio frames.
"""

import asyncio
import functools
import time
from typing import Any, Callable, Mapping, Optional
import logging
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from voice_agent.server.connection_manager import ConnectionManager, default_connection_manager
from voice_agent.orchestrator.state_machine import LISTENING_STATES, SessionState
from voice_agent.server.security import origin_allowed
from voice_agent.stt.accumulator import MAX_UTTERANCE_S
from voice_agent.stt.backends import STT_UNAVAILABLE, Transcript, stt_status
from voice_agent.stt.speech_judge import SAMPLE_RATE
from voice_agent.server.schemas import (
    MAX_QUERY_CHARS,
    PlaybackControlMessage,
    PlaybackDoneMessage,
    PlaybackStoppedMessage,
    QueryInterruptionMessage,
    SelectVoiceMessage,
    SetAudioOutputMessage,
    SetCadenceMessage,
    SetHandsFreeMessage,
    SetHostOutputMessage,
    SetMicSourceMessage,
    UpdateLLMConfigMessage,
    InvalidClientMessage,
    UserSpeechTranscriptMessage,
    VoiceEndMessage,
    VoiceStartMessage,
    parse_client_message,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["WebSocket"])


async def _ensure_stt_engine(app: Any) -> Any:
    # Imported here because app.py imports this module's router at load time.
    from voice_agent.server.app import ensure_stt_engine

    return await ensure_stt_engine(app)


def _preview_text(engine: Optional[Any], raw: Optional[str]) -> str:
    """The browser's Web Speech preview of a turn, if the user opted into it: else "". It is the only source of a
    fallback, and it is cut to the length of a question. It reaches the server only because the browser sent the
    microphone to its vendor, so it is dropped unless the setting is on."""
    text = (raw or "").strip()
    if not text:
        return ""
    # `is True`: an engine stand-in without settings must not switch it on.
    if getattr(getattr(engine, "settings", None), "web_speech_preview", False) is not True:
        logger.debug("Ignoring a Web Speech preview transcript (%d chars): the preview is not enabled", len(text))
        return ""
    return text[:MAX_QUERY_CHARS]


def submit_turn(
    app: Any,
    manager: ConnectionManager,
    engine: Optional[Any],
    stt_engine: Optional[Any],
    utterance: Optional[bytes],
    fallback_query: Optional[str],
) -> None:
    """A turn has ended: answer it, once, without holding up the receive loop.

    Only the first end of the current turn is taken (a silence-detected utterance and the client's own
    `voice_end` can both arrive for one LISTENING entry); every later one is dropped. The recording goes to
    the single `stt` task. A turn with no recording is answered from its fallback text, or, with neither,
    given back to the session at once rather than at the deadline. `fallback_query` is the Web Speech preview, already
    checked by `_preview_text`.
    """
    session = manager.session
    turn = session.turn_id
    if not session.claim_turn(turn):
        logger.debug("Dropping a turn end: turn %d is already answered or the session is %s", turn, session.state)
        return
    fallback = (fallback_query or "").strip()
    if not utterance:
        if fallback:
            logger.info("No audio for this turn; answering its fallback text (%d chars)", len(fallback))
            _deliver(manager, engine, turn, fallback, 0.0)
        else:
            session.resume("empty_turn")
        return
    # Suspended here, in the same step as the claim, so the clock cannot run out before the task starts.
    session.suspend_deadline(turn)
    manager.tasks.spawn(
        _transcribe(app, manager, engine, stt_engine, turn, utterance, fallback), "stt", replace=True
    )


def _decode_if_current(session: SessionState, turn: int, active: Any, utterance: bytes) -> Optional[Transcript]:
    """Runs on the STT thread, once the decoder is free: None, without decoding, when `turn` is no longer the turn
    being listened to (a newer barge-in, a pause, a typed question). A decode that has started is not interrupted."""
    if session.turn_id != turn or session.state not in LISTENING_STATES:
        return None
    transcript: Transcript = active.transcribe(utterance, SAMPLE_RATE)
    return transcript


async def _transcribe(
    app: Any,
    manager: ConnectionManager,
    engine: Optional[Any],
    stt_engine: Optional[Any],
    turn: int,
    utterance: bytes,
    fallback: str,
) -> None:
    """The `stt` task: transcribe one claimed turn, then hand the transcript on. Building the recognizer on the first
    utterance can take seconds, and the LISTENING deadline stays suspended for all of it."""
    started = time.perf_counter()
    try:
        try:
            active = stt_engine if stt_engine else await _ensure_stt_engine(app)
            decode = functools.partial(_decode_if_current, manager.session, turn, active, utterance)
            transcript = await asyncio.get_running_loop().run_in_executor(manager.stt_executor, decode)
            if transcript is None:
                return  # abandoned while it waited its turn on the decoder; whoever moved on has the session
        except Exception:  # noqa: BLE001  # logged with its traceback; the user hears "I didn't catch that"
            logger.exception("STT transcription failed; treating the utterance as unrecognized")
            transcript = Transcript("", STT_UNAVAILABLE)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if engine is not None:
            engine.set_stt_status(stt_status(transcript))
        text = transcript.text.strip()
        if not text and fallback:
            logger.info("Using the fallback query after an empty STT transcript (%d chars)", len(fallback))
            text = fallback
        _deliver(manager, engine, turn, text, latency_ms)
    finally:
        # Scoped to this turn: if the task was cancelled because a newer turn began, that turn's own clock stays as it is.
        manager.session.resume_deadline(turn)


def utterance_sink(app: Any) -> Callable[[bytes], None]:
    """What the audio hub calls when the server's own detector ends a turn: the same path as a turn that ends on
    the client's `voice_end`. The engine and the recognizer are read when the turn ends, not when this is built."""

    def end_of_turn(utterance: bytes) -> None:
        submit_turn(
            app,
            app.state.connection_manager,
            getattr(app.state, "narration_engine", None),
            getattr(app.state, "stt_engine", None),
            utterance,
            None,
        )

    return end_of_turn


def _deliver(manager: ConnectionManager, engine: Optional[Any], turn: int, text: str, latency_ms: float) -> None:
    """Show and answer a transcript ("" means nothing was understood), if its turn is still the one being listened to.

    There is no await between the check and the state change, so nothing can slip in between, and the transcript
    is queued before the answer's own messages so the HUD shows the question first. Whoever moved the session while
    the recognizer worked (a pause, a typed question, a newer barge-in) owns it now: the late transcript is dropped.
    """
    session = manager.session
    if session.state not in LISTENING_STATES or session.turn_id != turn:
        logger.debug("Dropping a transcript: turn %d is over (session is %s, turn %d)", turn, session.state, session.turn_id)
        return
    manager.broadcast_json_sync(UserSpeechTranscriptMessage(transcript=text, is_final=True, latency_ms=latency_ms))
    if engine is None:
        if not text:
            session.resume("stt_rejected")
    elif text:
        engine.ask(text)
    else:
        engine.report_unrecognized()


def _owns_microphone(manager: ConnectionManager, websocket: WebSocket, what: str) -> bool:
    """False, after one INFO line per connection, when another connection owns the microphone and the audio.

    Only the owner's recording, push-to-talk and playback reports mean anything: a second tab's microphone would
    otherwise feed the first one's turn. Everything else (typed questions, pause, resume, next, prev, voice, cadence)
    works from any tab. With nobody connected there is no owner and nothing to protect.
    """
    owner = manager.owner
    if owner is None or owner is websocket:
        return True
    manager.ignore_from_non_owner(websocket, what)
    return False


async def handle_client_text_message(
    text: str,
    websocket: WebSocket,
    manager: ConnectionManager,
    engine: Optional[Any] = None,
    stt_engine: Optional[Any] = None,
) -> None:
    """Parse and dispatch an incoming client JSON action message."""
    try:
        msg = parse_client_message(text)
    except InvalidClientMessage as exc:
        # The reason names the field, never the value, so neither the log nor the reply echoes the payload.
        logger.debug("Rejected client message: %s", exc)
        await manager.send_error(websocket, str(exc))
        return

    if isinstance(msg, SelectVoiceMessage):
        manager.set_voice(msg.voice_id)
        await manager.broadcast_state()

    elif isinstance(msg, SetMicSourceMessage):
        # The tab the user points at the microphone takes the audio with it, from whichever tab had it.
        manager.claim_ownership(websocket, explicit=True)
        await manager.switch_mic_source(msg.source)
        await manager.broadcast_state()

    elif isinstance(msg, SetAudioOutputMessage):
        await manager.switch_audio_output(msg.output)
        await manager.broadcast_state()

    elif isinstance(msg, SetHostOutputMessage):
        manager.set_host_output(msg.output)
        await manager.broadcast_state()

    elif isinstance(msg, VoiceStartMessage):
        if not _owns_microphone(manager, websocket, "voice_start"):
            return
        # In order with the audio sent before it, so the recording starts at the press and not before.
        await _in_audio_order(websocket, manager, lambda: _start_held_turn(websocket, manager))

    elif isinstance(msg, SetHandsFreeMessage):
        if not _owns_microphone(manager, websocket, "set_hands_free"):
            return
        manager.set_hands_free(msg.enabled)
        await manager.broadcast_state()

    elif isinstance(msg, SetCadenceMessage):
        manager.set_cadence(msg.cadence)
        await manager.broadcast_state()

    elif isinstance(msg, PlaybackControlMessage):
        state_before = manager.state
        if msg.action in ("pause", "stop"):
            if engine is not None:
                engine.pause_narration()
            else:
                manager.session.transition("PAUSED", "pause")
        elif msg.action in ("resume", "start"):
            if engine is not None:
                engine.start_narration()
            else:
                manager.session.transition("NARRATING", "resume")
        elif msg.action == "next":
            if engine is not None:
                engine.next_sentence()
        elif msg.action == "prev":
            if engine is not None:
                engine.previous_sentence()

        if manager.state == state_before:
            # No transition happened, so the state listener announced nothing; still answer the request.
            await manager.broadcast_state()

    elif isinstance(msg, QueryInterruptionMessage):
        if engine is not None:
            engine.ask(msg.query)
        else:
            manager.trigger_barge_in()
            manager.session.transition("REPLYING", "question")

    elif isinstance(msg, UpdateLLMConfigMessage):
        if engine is not None and getattr(engine, "llm", None) is not None:
            engine.configure_llm(
                base_url=msg.base_url,
                api_key=msg.api_key,
                provider=msg.provider,
                model=msg.model,
                web_search_enabled=msg.web_search_enabled,
                builtin_model=msg.builtin_model,
            )
        await manager.broadcast_state()

    elif isinstance(msg, PlaybackDoneMessage):
        # Only the owner is sent audio, so only the owner can have finished playing it.
        if _owns_microphone(manager, websocket, "playback_done"):
            manager.playback.acknowledge(websocket, msg.segment_id, msg.generation)

    elif isinstance(msg, PlaybackStoppedMessage):
        # Only the owner was playing anything, so only the owner can say where it stopped. A report for a stop that a newer
        # one replaced is dropped whole: its numbers and its word are about audio that no longer matters.
        if _owns_microphone(manager, websocket, "playback_stopped") and manager.record_playback_stop(
            msg.generation, msg.flushed_ms, msg.stop_latency_ms
        ):
            if engine is not None:
                engine.resume_where_heard(msg.segment_id, msg.word_idx)
            await manager.broadcast_state()

    elif isinstance(msg, VoiceEndMessage):
        if not _owns_microphone(manager, websocket, "voice_end"):
            return
        preview = _preview_text(engine, msg.fallback_query)
        # In order with the audio sent before it: the tail of the last word is still on its way through the hub's queue.
        await _in_audio_order(websocket, manager, lambda: _end_held_turn(websocket, manager, engine, stt_engine, preview))


async def _in_audio_order(websocket: WebSocket, manager: ConnectionManager, action: Callable[[], None]) -> None:
    """Run `action` after every microphone chunk the hub was handed before this call; at once when there is no hub (no
    audio can be ahead of it). A hub that is not running would hold the action in its queue until audio pushed it out,
    so the client is told instead."""
    hub = manager.hub
    if hub is None:
        action()
    elif hub.is_running:
        hub.run_in_order(action)
    else:
        manager.warn_audio_pipeline_down("is not running")
        await manager.send_error(websocket, "the audio pipeline is not running")


def _start_held_turn(websocket: WebSocket, manager: ConnectionManager) -> None:
    """Push-to-talk pressed: stop whatever is speaking, record from now on, and let only the client end the turn. The
    server's silence detection is switched off for it (the hold), up to one utterance's length. Ownership is checked
    again here: the microphone may have moved to another tab while this waited behind the audio before it."""
    if not _owns_microphone(manager, websocket, "voice_start"):
        return
    manager.trigger_barge_in()
    manager.clear_audio_turn()  # the turn is everything since the press: not the pre-roll, not what came before
    manager.session.hold_deadline(MAX_UTTERANCE_S)


def _end_held_turn(
    websocket: WebSocket, manager: ConnectionManager, engine: Optional[Any], stt_engine: Optional[Any], preview: str
) -> None:
    """The client is done recording, so the hold ends and the turn ends here, on its Stop; the normal deadline only
    runs if Stop never comes and the hold's cap passes. Ownership is checked again, as in `_start_held_turn`: a Stop
    from a tab that lost the microphone must not end the new owner's turn."""
    if not _owns_microphone(manager, websocket, "voice_end"):
        return
    manager.session.release_deadline_hold()
    if manager.state not in LISTENING_STATES:
        # The turn ended before the client's Stop (silence, a typed question, a navigation). The client is waiting on a
        # state change that already happened, so tell it where the session is now.
        manager.tasks.spawn(manager.send_state_sync(websocket), "state_sync")
    elif not manager.session.turn_claimed:
        utterance = manager.accumulator.flush()
        submit_turn(websocket.app, manager, engine, stt_engine, utterance, preview)


async def _handle_frame(
    raw_msg: Mapping[str, Any],
    websocket: WebSocket,
    manager: ConnectionManager,
    engine: Optional[Any],
    stt_engine: Optional[Any],
) -> None:
    """Dispatch one received text or binary frame."""
    # Text frame (JSON protocol actions)
    if raw_msg.get("text") is not None:
        await handle_client_text_message(raw_msg["text"], websocket, manager, engine, stt_engine)

    # Binary frame (16 kHz 16-bit PCM from the browser microphone)
    elif raw_msg.get("bytes") is not None:
        # The first tab to send audio owns the microphone and keeps it; a later tab's frames are dropped.
        if not manager.claim_ownership(websocket, explicit=False):
            manager.ignore_from_non_owner(websocket, "microphone audio")
            return
        pcm_data = raw_msg["bytes"]
        manager.on_audio_frame(pcm_data)
        hub = manager.hub
        if hub is None:
            manager.warn_audio_pipeline_down("is not attached")
        elif not hub.is_running:
            manager.warn_audio_pipeline_down("is not running")
        else:
            # From here the hub's consumer decides everything: speech, barge-in, the end of the turn.
            hub.feed_browser(pcm_data)


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Bi-directional WebSocket streaming endpoint.

    On connect:
      1. Accepts connection.
      2. Sends initial state_sync handshake message.

    In loop:
      - Text frames: parsed and dispatched to update session state or trigger barge-in.
      - Binary frames: routed to audio ingestion sink (browser Web Audio PCM).

    On disconnect:
      - Traps WebSocketDisconnect cleanly.
      - Deregisters connection without dangling tasks or memory leaks.
    """
    # A WebSocket handshake is never preflighted, so any page could otherwise open this socket.
    if not origin_allowed(websocket.headers.get("origin"), websocket.headers.get("host")):
        logger.warning(
            "Rejected WebSocket handshake: Origin %.100r, Host %.100r",
            websocket.headers.get("origin"),
            websocket.headers.get("host"),
        )
        await websocket.close(code=1008)
        return

    manager: ConnectionManager = getattr(
        websocket.app.state, "connection_manager", default_connection_manager
    )
    engine = getattr(websocket.app.state, "narration_engine", None)
    stt_engine = getattr(websocket.app.state, "stt_engine", None)

    await manager.connect(websocket)

    try:
        # Handshake: transmit initial state synchronization snapshot
        await manager.send_state_sync(websocket)

        while True:
            # Receive raw frame (multiplexes text and binary frames)
            raw_msg = await websocket.receive()
            msg_type = raw_msg.get("type")

            if msg_type == "websocket.disconnect":
                break

            try:
                await _handle_frame(raw_msg, websocket, manager, engine, stt_engine)
            except WebSocketDisconnect:
                raise
            except Exception:  # noqa: BLE001  # one failing message must not end the session; logged below and answered
                logger.exception("Error while handling a WebSocket message")
                await manager.send_error(websocket, "internal error while handling the message")

    except WebSocketDisconnect:
        logger.info("Client disconnected via WebSocketDisconnect.")
    except Exception:  # noqa: BLE001  # top-level session handler: a failure ends this session only, and is logged with its traceback
        logger.exception("WebSocket session terminated with exception")
    finally:
        manager.disconnect(websocket)
