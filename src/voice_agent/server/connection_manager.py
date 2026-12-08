"""Connection and Session State Manager for Interactive Voice Agent WebSocket Server.

Manages active client connections, session state synchronization,
thread-safe broadcasting, and clean disconnection cleanup without memory leaks.
"""

from typing import TYPE_CHECKING, Any, Awaitable, Callable, Coroutine, Dict, List, Optional, Union
import asyncio
import concurrent.futures
import json
import logging
import threading
import time
from dataclasses import dataclass
from functools import partial
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from voice_agent.audio.host_output import OUTPUT_SAMPLE_RATE, HostAudioOutput, QueuedClip
from voice_agent.audio.hub import MAX_ERROR_DETAIL_CHARS
from voice_agent.orchestrator.state_machine import LISTENING_STATES, SessionState, SessionStateName
from voice_agent.server.playback import PlaybackTracker
from voice_agent.server.schemas import (
    AudioSegmentMessage,
    AudioStopMessage,
    BargeInEventMessage,
    ErrorMessage,
    MicErrorMessage,
    OutputErrorMessage,
    StateSyncMessage,
    VADEventMessage,
)
from voice_agent.server.tasks import TaskRegistry
from voice_agent.tts.decode import ClipDecodeError, decode_clip
from voice_agent.settings import AUDIO_OUTPUTS, HOST_OUTPUTS, Settings

if TYPE_CHECKING:
    from voice_agent.audio.hub import AudioHub

logger = logging.getLogger(__name__)

# A client that cannot take a frame within this long is dropped rather than holding up every broadcast.
SEND_TIMEOUT_S = 2.0


@dataclass(frozen=True)
class ClipWords:
    """Which words of the document a clip speaks and when each starts, in seconds from the clip's start."""

    sentence_idx: int
    first_word: int
    word_times: tuple[float, ...]


@dataclass(frozen=True)
class Statuses:
    """What the HUD is told about the pieces the session depends on. Compared as a whole to see whether anything changed."""

    llm_status: str = "ok"
    llm_provider: str = ""
    tts_status: str = "ok"
    stt_status: str = "ok"
    web_speech_preview: bool = False


class ConnectionManager:
    """WebSocket connections and session settings. The session state itself lives in `session`.

    State changes and task spawns happen on the event loop thread; the lock guards the plain settings
    that other threads may read.
    """

    def __init__(
        self,
        stt_engine: Optional[Any] = None,
        accumulator: Optional[Any] = None,
        *,
        session: Optional[SessionState] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.active_connections: List[WebSocket] = []
        # The connection that claimed the microphone and the audio. None means the oldest connection has them.
        self._explicit_owner: Optional[WebSocket] = None
        self._owner_listeners: List[Callable[[], None]] = []
        self._ignored_logged: set[WebSocket] = set()
        # The audio sink runs for every client PCM frame: each sink's first failure is logged, keyed by id.
        self._audio_sinks_logged: set[int] = set()
        self.tasks = TaskRegistry()
        # Audio: one clip at a time goes out, each announced just before its blob; `_generation` orders everything
        # audible (see `stop_audio`).
        self.playback = PlaybackTracker()
        self._audio_lock = asyncio.Lock()

        if session is None:
            # Defaults only: the NarrationEngine applies the configured durations when it attaches.
            defaults = Settings()
            session = SessionState(
                listen_deadline_s=defaults.barge_in_listen_s, followup_window_s=defaults.followup_window_s
            )
        self.session = session
        # Registered once, in this order: drop a half-recorded turn, then tell the clients.
        self.session.add_listener(self._disarm_accumulator)
        self.session.add_listener(self._announce_state)

        # Session defaults
        self._active_voice: str = "david-martinez"
        # The microphone consumer, once the app has built one; until then a source change is only a setting.
        self.hub: Optional["AudioHub"] = None
        self._mic_source: str = "browser"
        # Where the agent's voice comes out, and what is near the speakers when it is the host's. The host output is
        # attached by the app; until then (a bare manager) the browser is the only output there is.
        self._audio_output: str = "browser"
        self._host_output_kind: str = "speakers"
        self._host: Optional[HostAudioOutput] = None
        # The clips the host output holds, by segment id, and the "connection" that stands for it in the playback tracker.
        self._host_clips: Dict[int, QueuedClip] = {}
        self._host_sink = object()
        self._output_switch = asyncio.Lock()
        self._output_listeners: List[Callable[[], None]] = []
        self._cadence: float = 1.0
        self._sentence_idx: int = 0
        self._word_offset: int = 0
        # The last numbers measured, shown by every tab; None until one is. The hub measures the first, the owner's browser the other two.
        self._detect_to_send_ms: Optional[float] = None
        self._stop_latency_ms: Optional[float] = None
        self._flushed_ms: Optional[float] = None
        self._generation: int = 0

        # Reports the language model, speech and recognizer statuses; the narration engine registers it.
        self._status_provider: Callable[[], Statuses] = Statuses
        self._announced_statuses = Statuses()

        # STT & Speech Turn-taking
        self._stt_engine: Optional[Any] = stt_engine
        self._accumulator: Optional[Any] = accumulator
        self._stt_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._audio_pipeline_warned = False
        self._hands_free = True

        # Optional callbacks for DSP / Orchestrator integration
        self._audio_sink: Optional[Callable[[bytes], Any]] = None
        self._barge_in_callback: Optional[Callable[[Optional[float]], Any]] = None
        self._voice_change_callback: Optional[Callable[[str], Any]] = None
        self._mic_source_change_callback: Optional[Callable[[str], Any]] = None

    # ========================================================================
    # Connection Lifecycle
    # ========================================================================

    async def connect(self, websocket: WebSocket) -> None:
        """Accept a WebSocket connection and register it in active connections."""
        await websocket.accept()
        with self._lock:
            if websocket not in self.active_connections:
                self.active_connections.append(websocket)
        logger.info(f"WebSocket client connected. Active connections: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket) -> None:
        """Deregister a WebSocket client cleanly without memory leaks."""
        remaining = self._forget(websocket)
        logger.info(f"WebSocket client disconnected. Active connections: {remaining}")
        if remaining == 0:
            # Nobody is listening: stop speaking to an empty room. A client that connects later is told PAUSED.
            self.session.transition("PAUSED", "no_clients")

    async def disconnect_all(self) -> None:
        """Close and disconnect all active connections during shutdown."""
        with self._lock:
            sockets = list(self.active_connections)
            self.active_connections.clear()
            self._explicit_owner = None
            self._ignored_logged.clear()

        for ws in sockets:
            try:
                await ws.close()
            except (RuntimeError, OSError, WebSocketDisconnect) as error:
                # Starlette raises RuntimeError on a socket already closed, WebSocketDisconnect or OSError when the client has gone.
                logger.debug("Closing a WebSocket during shutdown failed (%s)", type(error).__name__)

    @property
    def connection_count(self) -> int:
        """Current number of active WebSocket connections."""
        with self._lock:
            return len(self.active_connections)

    # ========================================================================
    # Owner connection
    # ========================================================================

    @property
    def owner(self) -> Optional[WebSocket]:
        """The one connection whose microphone, push-to-talk and playback reports count, and that gets the audio:
        the connection that claimed it, else the oldest, so a tab without microphone permission still hears the
        narration. None only when nobody is connected."""
        with self._lock:
            return self._owner_locked()

    def _owner_locked(self) -> Optional[WebSocket]:
        if self._explicit_owner is not None:
            return self._explicit_owner
        return self.active_connections[0] if self.active_connections else None

    def is_owner(self, websocket: WebSocket) -> bool:
        return self.owner is websocket

    def claim_ownership(self, websocket: WebSocket, *, explicit: bool) -> bool:
        """Offer `websocket` the microphone and the audio; True if it owns them afterwards.

        An explicit claim (the user chose this tab as the microphone) always takes over. An implicit one (a tab
        sent audio) counts only while nobody has claimed it yet: the first tab to send audio keeps it.
        """
        with self._lock:
            if websocket not in self.active_connections:
                return False
            before = self._owner_locked()
            if explicit or self._explicit_owner is None:
                self._explicit_owner = websocket
            owner = self._owner_locked()
        if owner is not before:
            self._owner_changed()
        return owner is websocket

    def add_owner_listener(self, listener: Callable[[], None]) -> None:
        """Call `listener()` whenever the owner becomes a different connection."""
        self._owner_listeners.append(listener)

    def ignore_from_non_owner(self, websocket: WebSocket, what: str) -> None:
        """Note that `what` from a connection that does not own the microphone was dropped. One INFO line per
        connection: a second tab streams audio the whole time, and a line per frame would bury the log."""
        with self._lock:
            first = websocket not in self._ignored_logged
            self._ignored_logged.add(websocket)
        if first:
            logger.info("Ignoring %s from a connection that is not the microphone owner; later ones are not logged.", what)

    def _forget(self, websocket: WebSocket) -> int:
        """Remove a connection, whether it left or was dropped after a failed send, and hand its ownership on to the
        oldest one left. Returns how many connections remain."""
        with self._lock:
            before = self._owner_locked()
            if websocket in self.active_connections:
                self.active_connections.remove(websocket)
            if self._explicit_owner is websocket:
                self._explicit_owner = None
            self._ignored_logged.discard(websocket)
            after = self._owner_locked()
            remaining = len(self.active_connections)
        if after is not None and after is not before:
            self._owner_changed()
        return remaining

    def _owner_changed(self) -> None:
        """A different connection owns the microphone now. Whatever the old owner had started (a push-to-talk hold, a
        half-recorded turn) was its own and is dropped; then every tab is told and the listeners react. Event loop only."""
        if self.state in LISTENING_STATES:
            self.session.release_deadline_hold()
            self.clear_audio_turn()
        self.broadcast_state_sync()
        for listener in list(self._owner_listeners):
            try:
                listener()
            except Exception:  # noqa: BLE001  # one broken listener must not keep the others from running; logged here
                logger.exception("owner listener failed")

    # ========================================================================
    # Session State Accessors & Mutators
    # ========================================================================

    @property
    def state(self) -> SessionStateName:
        """Read-only view of `session.state`; every change goes through `session`."""
        return self.session.state

    def _disarm_accumulator(self, old: str, new: str, reason: str) -> None:
        if new not in LISTENING_STATES and self._accumulator is not None:
            # Drop the half-recorded turn on every exit from LISTENING, here and not when the next
            # audio frame happens to arrive: until then a stale tail could be transcribed together
            # with the next question. Runs on the event loop, like the accumulator's feed().
            self._accumulator.disarm()

    def _announce_state(self, old: str, new: str, reason: str) -> None:
        """The one place a state change is broadcast. With nobody connected there is nobody to tell."""
        if self.connection_count:
            self.broadcast_state_sync()

    @property
    def active_voice(self) -> str:
        with self._lock:
            return self._active_voice

    def set_voice(self, voice_id: str) -> None:
        cb = None
        with self._lock:
            self._active_voice = voice_id
            cb = self._voice_change_callback
        if cb is not None:
            try:
                cb(voice_id)
            except Exception:  # noqa: BLE001  # one failing listener must not stop the others
                logger.exception("Error executing voice_change_callback")

    @property
    def mic_source(self) -> str:
        with self._lock:
            return self._mic_source

    def set_mic_source(self, source: str) -> None:
        cb = None
        with self._lock:
            self._mic_source = source
            cb = self._mic_source_change_callback
        if cb is not None:
            try:
                cb(source)
            except Exception:  # noqa: BLE001  # one failing listener must not stop the others
                logger.exception("Error executing mic_source_change_callback")

    @property
    def stt_executor(self) -> concurrent.futures.ThreadPoolExecutor:
        """The one thread microphone turns are transcribed on. A second decode would only compete with the first for
        the same cores while the user has moved on, so turns queue behind each other and the newest is answered.
        Built on first use; uploads use the default executor."""
        if self._stt_executor is None:
            self._stt_executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="stt")
        return self._stt_executor

    def shutdown_stt_executor(self) -> None:
        """Drop the decodes still waiting and let the running one finish on its own; nothing waits for it."""
        executor, self._stt_executor = self._stt_executor, None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    def attach_hub(self, hub: "AudioHub") -> None:
        """Make `hub` the microphone consumer: it learns of every owner change, which ends the old owner's audio."""
        if self.hub is not None:
            self._owner_listeners = [listener for listener in self._owner_listeners if listener != self.hub.on_owner_change]
        self.hub = hub
        self.add_owner_listener(hub.on_owner_change)

    async def switch_mic_source(self, source: str) -> str:
        """Listen to `source` ("browser" or "host") and record the one in effect afterwards, which is the browser when
        the host microphone could not be opened (the clients are told with `mic_error`). The one entry point for a
        source change, so the WebSocket and `/api/config` behave alike. Event loop only."""
        hub = self.hub
        effective = await hub.set_source(source) if hub is not None else source
        self.set_mic_source(effective)
        return effective

    @property
    def audio_output(self) -> str:
        """Where the agent's voice comes out: `browser` or `host`."""
        with self._lock:
            return self._audio_output

    @property
    def host_output(self) -> str:
        """What is near the microphone while the host plays: `speakers` or `headset`."""
        with self._lock:
            return self._host_output_kind

    def set_host_output(self, kind: str) -> None:
        if kind not in HOST_OUTPUTS:
            raise ValueError(f"unknown host output {kind!r}; use one of {', '.join(HOST_OUTPUTS)}")
        with self._lock:
            self._host_output_kind = kind

    def attach_host_output(self, output: HostAudioOutput) -> None:
        """Make `output` the speakers `audio_output` "host" plays through. It is opened by a switch to "host", not here."""
        self._host = output

    def speakers_are_playing(self) -> bool:
        """Whether the machine's speakers are making sound that the microphone would take for the user: the output is the
        host's, `host_output` says `speakers`, and they are playing, or just did. The speech detector asks this for every
        frame, and while it holds a speech onset neither interrupts the agent nor starts a turn (Speak still does both).
        With `headset`, or the browser as the output, it is never true."""
        with self._lock:
            host = self._host
            guarded = self._audio_output == "host" and self._host_output_kind == "speakers"
        return guarded and host is not None and host.is_playing()

    def add_output_listener(self, listener: Callable[[], None]) -> None:
        """Call `listener()` after the audio output has changed (and the audio that was playing has been stopped)."""
        self._output_listeners.append(listener)

    async def switch_audio_output(self, mode: str) -> str:
        """Play the agent's voice through `mode` ("browser" or "host") from now on, and return the output in effect
        afterwards, which is the old one when the host's could not be opened (the clients are told with `output_error`).
        What was playing stops as a pause stops it, and the listeners then see the new output. The one entry point for
        a change, so the WebSocket, `/api/config` and a lost device behave alike. Event loop only."""
        if mode not in AUDIO_OUTPUTS:
            raise ValueError(f"unknown audio output {mode!r}; use one of {', '.join(AUDIO_OUTPUTS)}")
        async with self._output_switch:
            if mode == self._audio_output:
                return mode
            host = self._host
            if mode == "host":
                if host is None:
                    self._report_output_failure("no host audio output is attached to this session")
                    return self._audio_output
                try:
                    await host.open(self._host_lost)
                except Exception as exc:  # noqa: BLE001  # PortAudio raises its own error types; logged and reported, never faked
                    self._report_output_failure(f"{type(exc).__name__}: {exc}"[:MAX_ERROR_DETAIL_CHARS])
                    return self._audio_output
            self.stop_audio()
            with self._lock:
                self._audio_output = mode
            if mode == "browser" and host is not None:
                await host.close()
            for listener in list(self._output_listeners):
                try:
                    listener()
                except Exception:  # noqa: BLE001  # one broken listener must not keep the others from running; logged here
                    logger.exception("output listener failed")
            return mode

    def _report_output_failure(self, detail: str) -> None:
        logger.warning("Could not use the host audio output, staying on the browser output: %s", detail)
        self.announce_output_error(detail)

    def announce_output_error(self, detail: str) -> None:
        """Tell every tab the host audio output could not be opened, or stopped."""
        self.broadcast_json_sync(OutputErrorMessage(detail=detail))

    def _host_lost(self, detail: str) -> None:
        """The host output's stream stopped under a session (a device pulled out). The session pauses, the browser is the
        output again, and the tabs are told why. Called on the event loop by the output."""
        logger.warning("The host audio output was lost (%s): pausing, and back to the browser output", detail)
        self.announce_output_error(f"the host audio output stopped: {detail}")
        self.session.transition("PAUSED", "output_lost")
        self.tasks.spawn(self._fall_back_to_browser(), "output")

    async def _fall_back_to_browser(self) -> None:
        await self.switch_audio_output("browser")
        await self.broadcast_state()  # a request's handler announces its own switch; nothing asked for this one

    def announce_vad(self, *, speech_active: bool, dbfs: float, noise_floor_dbfs: float, threshold_dbfs: float) -> None:
        """Send every tab the detector's level, for the HUD meter. The caller limits how often."""
        self.broadcast_json_sync(
            VADEventMessage(
                speech_active=speech_active,
                dbfs=round(dbfs, 2),
                noise_floor_dbfs=round(noise_floor_dbfs, 2),
                threshold_dbfs=round(threshold_dbfs, 2),
            )
        )

    def warn_audio_pipeline_down(self, why: str) -> None:
        """Say once, at WARNING, that microphone audio and push-to-talk have nowhere to go. The app starts its audio hub
        with its lifespan, so this is a router used without one (a bare manager, or a client that skipped the lifespan)."""
        if not self._audio_pipeline_warned:
            self._audio_pipeline_warned = True
            logger.warning("Microphone audio and push-to-talk are dropped: the audio pipeline %s.", why)

    def announce_mic_error(self, detail: str) -> None:
        """Tell every tab the host microphone could not be opened."""
        self.broadcast_json_sync(MicErrorMessage(detail=detail))

    @property
    def cadence(self) -> float:
        with self._lock:
            return self._cadence

    def set_cadence(self, cadence: float) -> None:
        with self._lock:
            self._cadence = cadence

    @property
    def hands_free(self) -> bool:
        """Whether the speech detector may interrupt the agent and start a turn (on by default). Off, only Speak does;
        the audio still flows, so Speak works and the meter moves. One setting for every tab and every microphone."""
        with self._lock:
            return self._hands_free

    def set_hands_free(self, enabled: bool) -> None:
        with self._lock:
            self._hands_free = enabled

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def stt_engine(self) -> Any:
        """The stored STT engine, or None. Never constructs one: see `ensure_stt_engine`."""
        with self._lock:
            return self._stt_engine

    @stt_engine.setter
    def stt_engine(self, engine: Any) -> None:
        with self._lock:
            self._stt_engine = engine

    @property
    def accumulator(self) -> Any:
        with self._lock:
            if self._accumulator is None:
                from voice_agent.stt.accumulator import SpeechTurnAccumulator
                self._accumulator = SpeechTurnAccumulator()
            return self._accumulator

    @accumulator.setter
    def accumulator(self, acc: Any) -> None:
        with self._lock:
            self._accumulator = acc

    def update_cursor(self, sentence_idx: int, word_offset: int) -> None:
        with self._lock:
            self._sentence_idx = sentence_idx
            self._word_offset = word_offset

    @staticmethod
    def _require_event_loop(caller: str) -> None:
        """Raise, before anything is changed, when `caller` runs on a thread that has no running event loop (such as
        a PortAudio callback thread). A barge-in changes session state and starts tasks, which are loop-only; the
        old failure was a race that showed up only under load. Skipped under `python -O`, so a release run pays
        nothing for it."""
        if __debug__:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                raise RuntimeError(f"{caller} must be called on the event loop, not from another thread") from None

    def announce_barge_in(self, onset_stamp: Optional[float] = None) -> BargeInEventMessage:
        """Tell everyone the user has cut in: bump the generation, drop the half-recorded turn (the pre-roll stays,
        because the speech that triggered this has already begun), queue the `barge_in` event for the clients and
        invoke the registered pipeline callback. The state does not change here; a caller that moves the session
        makes the move after this, so clients see the event first. Call it on the event loop.

        `onset_stamp` is the `time.perf_counter()` of the chunk whose frame started the speech. The event carries the
        time from it to here, where the event is built and handed to the send, as `detect_to_send_ms`. A barge-in with
        no onset frame (push-to-talk, a typed question) has none: null, and the last measured value is kept.
        """
        self._require_event_loop("announce_barge_in")
        cb = None
        with self._lock:
            self._generation += 1
            current_gen = self._generation
            cb = self._barge_in_callback
            if self._accumulator is not None:
                self._accumulator.reset(preserve_pre_roll=True)
        self.playback.drop_all()  # whatever was being waited for was flushed with the audio
        self._drain_host(current_gen)

        detect_to_send_ms = None if onset_stamp is None else round((time.perf_counter() - onset_stamp) * 1000.0, 2)
        if detect_to_send_ms is not None:
            with self._lock:
                self._detect_to_send_ms = detect_to_send_ms
        event = BargeInEventMessage(generation=current_gen, detect_to_send_ms=detect_to_send_ms)
        if self.connection_count:
            self.broadcast_json_sync(event)

        if cb is not None:
            try:
                cb(detect_to_send_ms)
            except Exception:  # noqa: BLE001  # one failing listener must not stop the others
                logger.exception("Error executing barge_in_callback")

        return event

    def record_playback_stop(self, generation: int, flushed_ms: float, stop_latency_ms: float) -> bool:
        """Keep what the owner's browser measured when it stopped, to show in every tab. False, and nothing kept, when
        `generation` is not the one the latest stop created: a report that late is about audio a newer stop has replaced."""
        with self._lock:
            if generation != self._generation:
                logger.debug("Ignoring playback_stopped for generation %d: the stop in force is %d", generation, self._generation)
                return False
            self._flushed_ms = flushed_ms
            self._stop_latency_ms = stop_latency_ms
        return True

    def trigger_barge_in(self, onset_stamp: Optional[float] = None) -> BargeInEventMessage:
        """Trigger an instantaneous barge-in: announce it, drop a transcription that is still pending (the user is
        starting a newer turn, and the newest turn wins), and switch to LISTENING, which arms its deadline and stops
        narration and any reply. Call it on the event loop; off it, this raises (see `_require_event_loop`).
        """
        self._require_event_loop("trigger_barge_in")
        event = self.announce_barge_in(onset_stamp)
        self.tasks.cancel("stt")
        self.session.enter_listening("barge_in")
        return event

    def stop_audio(self) -> None:
        """Stop all audio now: bump the generation, drop every segment still outstanding (their waiters are released
        with False) and tell every tab with `audio_stop`, so the old owner stops too. The caller cancels whatever
        was producing the audio. A barge-in does the same through its own event. Call it on the event loop.

        The message takes its place in the same queue as the clips, so it reaches the browser before any clip sent
        after the stop, and a clip handed over before the stop but not yet sent is never sent (see `send_audio`).
        """
        with self._lock:
            self._generation += 1
            generation = self._generation
        self.playback.drop_all()
        measured = self._drain_host(generation)
        if self.connection_count:
            self._post(lambda: self._send_stop(generation), None, "stop_audio")
            if measured:
                # A browser reports its numbers back, and the report is announced. The host has no one to report, and a
                # pause makes its state_sync before the drain, so the numbers would stay unseen until the next change.
                self.broadcast_state_sync()

    def _drain_host(self, generation: int) -> bool:
        """The host output's half of a stop: one drain, and its numbers are the stop's numbers (a drain that dropped
        nothing has none, like a browser with nothing playing, which sends no report). True when numbers were kept."""
        host = self._host
        if host is None or self.audio_output != "host":
            return False
        self._host_clips.clear()
        report = host.drain()
        if report.flushed_ms <= 0:
            return False
        return self.record_playback_stop(generation, round(report.flushed_ms, 3), round(report.stop_latency_ms, 3))

    async def _send_stop(self, generation: int) -> None:
        async with self._audio_lock:
            message = AudioStopMessage(generation=generation).model_dump_json()
            await self._fan_out(lambda ws: ws.send_text(message))

    async def send_audio(
        self, data: bytes, *, gap_s: float = 0.0, generation: Optional[int] = None, words: Optional[ClipWords] = None
    ) -> Optional[int]:
        """Send one clip to the owner, announced by an `audio_segment` right before it, and return its segment id.
        None when nobody owns the audio (the caller paces by an estimate) or the send failed.

        The pair is sent to the end even if the caller is cancelled in the middle: a clip announced without its blob
        would be paired with the next blob, and a clip of the old generation that is sent anyway is dropped by the
        browser. `gap_s` is the silence the browser adds before the clip.

        The clip belongs to `generation`, by default the one current when this is called; a caller that made the clip
        over a longer time passes the one it started in. If audio is stopped before it is sent, it is dropped and None
        is returned: sending it under the newer generation would play it after the stop.

        `words` says which words of the document the clip speaks and when each starts, so the owner's page can follow
        the audio; a clip that is not part of the document (a reply) has none.
        """
        if self._plays_on_host():
            if generation is None:
                generation = self.generation
            return await asyncio.shield(self.tasks.spawn(self._send_host_audio(data, gap_s, generation), "audio"))
        if self.owner is None:
            return None
        if generation is None:
            generation = self.generation
        return await asyncio.shield(self.tasks.spawn(self._send_audio(data, gap_s, generation, words), "audio"))

    def _plays_on_host(self) -> bool:
        return self._host is not None and self.audio_output == "host"

    async def _send_host_audio(self, data: bytes, gap_s: float, generation: int) -> Optional[int]:
        """`send_audio` for the host output: decode the clip, queue it (waiting for room, never cutting it short) and
        number it; the segment is done when the speakers have played it. None when audio was stopped or the output
        changed first, or the clip could not be decoded (it is skipped, with a WARNING, and the caller paces by an
        estimate). The clip of an old generation never reaches the buffer."""
        async with self._audio_lock:
            host = self._host
            if host is None or generation != self.generation or self.audio_output != "host":
                return None
            try:
                pcm = await asyncio.to_thread(decode_clip, data, OUTPUT_SAMPLE_RATE)
            except ClipDecodeError as exc:
                logger.warning("A clip could not be decoded for the host output and is skipped: %s", exc)
                return None
            if generation != self.generation or self.audio_output != "host":
                return None  # audio was stopped, or the output changed, while the clip was being decoded
            queued = await host.play(pcm, gap_s=gap_s)
            if queued is None:
                return None
            segment_id = self.playback.register(generation, self._host_sink)
            self._host_clips[segment_id] = queued
            queued.done.add_done_callback(partial(self._host_clip_played, segment_id, generation))
            return segment_id

    def _host_clip_played(self, segment_id: int, generation: int, played: "asyncio.Future[bool]") -> None:
        """The speakers have played a clip out: that is its `playback_done`. A clip a drain dropped is not."""
        self._host_clips.pop(segment_id, None)
        if not played.cancelled() and played.result():
            self.playback.acknowledge(self._host_sink, segment_id, generation)

    def host_clip(self, segment_id: int) -> Optional[QueuedClip]:
        """Where a clip sits in the host output, for the cursor to follow it. None for a clip that went to the browser,
        and for one the speakers have already played out."""
        return self._host_clips.get(segment_id)

    async def wait_host_position(self, position: int, timeout_s: float) -> bool:
        """Wait until the speakers have played up to `position` of the host output. False when a stop came first, or when
        `timeout_s` passed: a stream that stopped calling back without saying so must not hold the caller for ever."""
        host = self._host
        if host is None:
            return False
        reached = host.watch(position)
        try:
            # Not wait_for: before Python 3.12 it returns the result and drops a cancellation that arrives once the future
            # is done, and a stop resolves this future before it cancels the task that waits (a barge-in, a pause).
            await asyncio.wait({reached}, timeout=timeout_s)
            return reached.done() and reached.result()
        finally:
            reached.cancel()  # a no-op once it is done

    async def _send_audio(self, data: bytes, gap_s: float, generation: int, words: Optional[ClipWords]) -> Optional[int]:
        async with self._audio_lock:
            owner = self.owner
            if owner is None or generation != self.generation:
                return None
            segment_id = self.playback.register(generation, owner)
            announcement = AudioSegmentMessage(
                segment_id=segment_id,
                generation=generation,
                gap_s=gap_s,
                sentence_idx=words.sentence_idx if words else None,
                first_word=words.first_word if words else 0,
                word_times=list(words.word_times) if words else [],
            )
            try:
                await asyncio.wait_for(self._send_clip(owner, announcement.model_dump_json(), data), SEND_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001  # the owner is gone or stalled: dropped and logged here
                logger.info("Dropping WebSocket client after failed audio send: %s", type(exc).__name__)
                self.playback.forget(segment_id)
                self._forget(owner)
                await self._close_dropped(owner)
                return None
            return segment_id

    @staticmethod
    async def _send_clip(owner: WebSocket, announcement: str, data: bytes) -> None:
        await owner.send_text(announcement)
        await owner.send_bytes(data)

    def clear_audio_turn(self) -> None:
        """Empty the accumulator, pre-roll included. For the start of the follow-up window: what the microphone
        heard while the answer played is the answer's own echo, not the next question."""
        with self._lock:
            if self._accumulator is not None:
                self._accumulator.reset()

    def set_status_provider(self, provider: Callable[[], Statuses]) -> None:
        """Where every snapshot gets its statuses from. What the provider reports now counts as already announced: each
        client learns it from the snapshot it receives on connecting."""
        self._status_provider = provider
        self._announced_statuses = provider()

    def refresh_statuses(self) -> None:
        """Tell every client when a status has changed since the last time they were told, and only then. Call it
        wherever a status may have changed (after a request ends, never per token). Event loop only."""
        current = self._status_provider()
        if current == self._announced_statuses:
            return
        self._announced_statuses = current
        if self.connection_count:
            self.broadcast_state_sync()

    def get_state_sync_message(self, mic_owner: bool = True) -> StateSyncMessage:
        """Generate a StateSyncMessage snapshot from current session state."""
        statuses = self._status_provider()  # outside the lock: it reads the engine, which may take this lock
        with self._lock:
            return StateSyncMessage(
                mic_owner=mic_owner,
                state=self.session.state,
                active_voice=self._active_voice,
                mic_source=self._mic_source,
                cadence=self._cadence,
                sentence_idx=self._sentence_idx,
                word_offset=self._word_offset,
                detect_to_send_ms=self._detect_to_send_ms,
                stop_latency_ms=self._stop_latency_ms,
                flushed_ms=self._flushed_ms,
                llm_status=statuses.llm_status,
                llm_provider=statuses.llm_provider,
                tts_status=statuses.tts_status,
                stt_status=statuses.stt_status,
                web_speech_preview=statuses.web_speech_preview,
                hands_free=self._hands_free,
                audio_output=self._audio_output,
                host_output=self._host_output_kind,
            )

    @staticmethod
    def _statuses_in(snapshot: StateSyncMessage) -> Statuses:
        return Statuses(
            llm_status=snapshot.llm_status,
            llm_provider=snapshot.llm_provider,
            tts_status=snapshot.tts_status,
            stt_status=snapshot.stt_status,
            web_speech_preview=snapshot.web_speech_preview,
        )

    # ========================================================================
    # Audio Ingestion & Callback Hooks
    # ========================================================================

    def register_audio_sink(self, callback: Callable[[bytes], Any]) -> None:
        """Register a callback sink to receive client Web Audio PCM frames."""
        with self._lock:
            self._audio_sink = callback
            # Only the current sink's id is kept; a replaced sink's entry goes with it.
            self._audio_sinks_logged.clear()

    def register_barge_in_callback(self, callback: Callable[[Optional[float]], Any]) -> None:
        """Register a callback invoked when barge-in is triggered, with the event's `detect_to_send_ms`."""
        with self._lock:
            self._barge_in_callback = callback

    def register_voice_change_callback(self, callback: Callable[[str], Any]) -> None:
        """Register a callback invoked when character voice is changed."""
        with self._lock:
            self._voice_change_callback = callback

    def register_mic_source_change_callback(self, callback: Callable[[str], Any]) -> None:
        """Register a callback invoked when mic ingestion source changes."""
        with self._lock:
            self._mic_source_change_callback = callback

    def on_audio_frame(self, frame_bytes: bytes) -> None:
        """Route incoming raw client PCM audio frame to the registered audio sink."""
        sink = None
        with self._lock:
            sink = self._audio_sink
        if sink is not None:
            try:
                sink(frame_bytes)
            except Exception:  # noqa: BLE001  # one failing listener must not stop the others
                if id(sink) not in self._audio_sinks_logged:
                    self._audio_sinks_logged.add(id(sink))
                    logger.exception("Error in audio sink callback; later failures of this sink are not logged")

    # ========================================================================
    # Messaging & Broadcasting
    # ========================================================================

    async def send_state_sync(self, websocket: WebSocket) -> None:
        """Send current state sync snapshot to a specific client connection."""
        msg = self.get_state_sync_message(mic_owner=self.is_owner(websocket))
        await websocket.send_text(msg.model_dump_json())

    async def broadcast_state(self) -> None:
        """Send every connection the state snapshot, each with its own `mic_owner`."""
        snapshot = self.get_state_sync_message()
        self._announced_statuses = self._statuses_in(snapshot)
        await self._send_snapshot(snapshot)

    def broadcast_state_sync(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> None:
        """`broadcast_state` from synchronous code. The snapshot is taken now and queued behind earlier messages, like
        `broadcast_json_sync`, so a later change does not leak into a message about this one."""
        snapshot = self.get_state_sync_message()
        self._announced_statuses = self._statuses_in(snapshot)
        self._post(lambda: self._send_snapshot(snapshot), loop, "broadcast_state_sync")

    async def _send_snapshot(self, snapshot: StateSyncMessage) -> None:
        await self._fan_out(
            lambda ws: ws.send_text(snapshot.model_copy(update={"mic_owner": self.is_owner(ws)}).model_dump_json())
        )

    async def send_error(self, websocket: WebSocket, detail: str) -> None:
        """Tell one client its last message was rejected. `detail` must not echo the client's payload."""
        message = ErrorMessage(detail=detail)
        await asyncio.wait_for(websocket.send_text(message.model_dump_json()), timeout=SEND_TIMEOUT_S)

    async def _fan_out(self, send_one: Callable[[WebSocket], Awaitable[None]]) -> None:
        """Run `send_one` for every client concurrently; drop any client whose send fails or stalls.

        One slow client must not hold up the others (no head-of-line blocking), nor stall the caller
        indefinitely, so each send gets SEND_TIMEOUT_S.
        """
        with self._lock:
            sockets = list(self.active_connections)

        if not sockets:
            return

        async def guarded_send(ws: WebSocket) -> Optional[WebSocket]:
            try:
                await asyncio.wait_for(send_one(ws), timeout=SEND_TIMEOUT_S)
                return None
            except Exception as exc:  # noqa: BLE001  # any failed or timed-out send drops that client; logged here
                # Type name only: the message of a send error can carry peer addresses or payload fragments.
                logger.info("Dropping WebSocket client after failed send: %s", type(exc).__name__)
                return ws

        results = await asyncio.gather(*[guarded_send(ws) for ws in sockets])
        dead_set = {ws for ws in results if ws is not None}

        if dead_set:
            for ws in dead_set:
                self._forget(ws)
            await asyncio.gather(*[self._close_dropped(ws) for ws in dead_set])

    @staticmethod
    async def _close_dropped(ws: WebSocket) -> None:
        """Close a dropped client so its page sees the loss and reconnects.

        Without this the socket is merely forgotten: its endpoint loop keeps answering that client's
        messages, but it never receives another broadcast, so its HUD would freeze silently.
        """
        try:
            await asyncio.wait_for(ws.close(code=1011), timeout=SEND_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001  # best effort on a client that is already failing; logged
            logger.debug("Closing a dropped WebSocket client failed: %s", type(exc).__name__)

    async def broadcast_text(self, text: str) -> None:
        """Broadcast a text payload to all active connections."""
        await self._fan_out(lambda ws: ws.send_text(text))

    async def broadcast_json(self, message: Union[BaseModel, Dict[str, Any], str]) -> None:
        """Serialize and broadcast a JSON message to all active clients."""
        if isinstance(message, BaseModel):
            payload_text = message.model_dump_json()
        elif isinstance(message, dict):
            payload_text = json.dumps(message)
        elif isinstance(message, str):
            payload_text = message
        else:
            payload_text = json.dumps(str(message))

        await self.broadcast_text(payload_text)

    @staticmethod
    def _log_future_exception(fut: Any) -> None:
        try:
            exc = fut.exception()
            if exc is not None:
                logger.warning(f"Background WebSocket broadcast error: {exc}")
        except (asyncio.CancelledError, concurrent.futures.CancelledError):
            pass
        except Exception as e:  # noqa: BLE001  # a done-callback must not raise into the event loop, and the future's type is not known here
            logger.debug("Error inspecting broadcast future (%s)", type(e).__name__)

    @staticmethod
    def _usable_loop(loop: Optional[asyncio.AbstractEventLoop], caller: str) -> Optional[asyncio.AbstractEventLoop]:
        """The loop to post to, or None after a WARNING: a dropped broadcast must never be silent."""
        target_loop = loop
        if target_loop is None:
            try:
                target_loop = asyncio.get_running_loop()
            except RuntimeError:
                target_loop = None
        if target_loop is None or not target_loop.is_running() or target_loop.is_closed():
            logger.warning("%s dropped a message: no running event loop to deliver it on.", caller)
            return None
        return target_loop

    def broadcast_json_sync(
        self,
        message: Union[BaseModel, Dict[str, Any], str],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> None:
        """Synchronous broadcast helper: safe from background audio threads and from the loop itself.

        On the loop thread the broadcast becomes a tracked task right away, so it is queued ahead of anything
        started after it: a state_sync reaches clients before the messages the new state causes. From another
        thread it is posted to the loop, in the order the loop receives it.
        """
        self._post(lambda: self.broadcast_json(message), loop, "broadcast_json_sync")

    def _post(
        self,
        make_coroutine: Callable[[], Coroutine[Any, Any, None]],
        loop: Optional[asyncio.AbstractEventLoop],
        caller: str,
    ) -> None:
        """Run a broadcast on the loop without waiting for it. The coroutine is made only once a loop is known to take
        it, so a dropped message never leaves an unawaited coroutine behind."""
        target_loop = self._usable_loop(loop, caller)
        if target_loop is None:
            return
        try:
            on_target_loop = asyncio.get_running_loop() is target_loop
        except RuntimeError:  # a thread with no loop of its own
            on_target_loop = False
        if on_target_loop:
            self.tasks.spawn(make_coroutine(), "broadcast")
        else:
            fut = asyncio.run_coroutine_threadsafe(make_coroutine(), target_loop)
            fut.add_done_callback(self._log_future_exception)


# Module-level default singleton instance
default_connection_manager = ConnectionManager()
