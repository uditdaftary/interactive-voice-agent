"""FastAPI Application Factory & Static HUD Dashboard Server.

Hosts the single-page HUD dashboard static assets (`ui/`) at `http://localhost:8000/`,
bi-directional streaming WebSocket endpoint at `ws://localhost:8000/ws`,
and REST endpoints for document ingestion, LLM configuration, and Q&A interruption.
"""

from collections.abc import Callable
from contextlib import asynccontextmanager
import io
import logging
from pathlib import Path
from typing import Annotated, Any, Optional, Union
import wave
import numpy as np
from scipy.signal import resample_poly
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from fastapi.staticfiles import StaticFiles

from voice_agent.audio.host_output import HostAudioOutput
from voice_agent.audio.hub import AudioHub
from voice_agent.builtin.server import BuiltinServer
from voice_agent.document.parser import DOCUMENT_EXTENSIONS, DocumentParseError, DocumentParser
from voice_agent.server.connection_manager import (
    ConnectionManager,
    default_connection_manager,
)
from voice_agent.server import security
from voice_agent.server.narration import NarrationEngine, SearchFn
from voice_agent.server.schemas import (
    AskRequest,
    ConfigUpdateRequest,
    PlaybackControlRequest,
    TextDocumentRequest,
)
from voice_agent.server.websocket import router as websocket_router, utterance_sink
from voice_agent.settings import Settings, load_settings
from voice_agent.stt.backends import build_stt_backend
from voice_agent.tts.backends import Synthesizer
import asyncio

logger = logging.getLogger(__name__)


AUDIO_EXTENSIONS = frozenset({".wav", ".pcm", ".raw"})
STT_SAMPLE_RATE = 16000
# Real audio sits well inside this. A header rate outside it is garbage, and it would otherwise
# choose the resampler's filter length (memory) for us.
MIN_UPLOAD_SAMPLE_RATE = 8000
MAX_UPLOAD_SAMPLE_RATE = 192000


class UnsupportedAudio(ValueError):
    """Valid audio in a form the transcriber does not take (maps to 415)."""


class InvalidAudio(ValueError):
    """Bytes that are not the audio they claim to be (maps to 400)."""


def extract_audio(content: bytes) -> tuple[np.ndarray, int]:
    """Decode an upload to mono int16 samples and the sample rate they were recorded at.

    A RIFF/WAVE container must hold 16-bit PCM (channels are averaged). Anything else is raw
    16-bit little-endian mono PCM at 16 kHz.
    """
    if len(content) >= 12 and content[:4] == b"RIFF" and content[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(content), "rb") as wf:
                width, channels, rate = wf.getsampwidth(), wf.getnchannels(), wf.getframerate()
                if width != 2:
                    raise UnsupportedAudio(f"{width * 8}-bit WAV is not supported; send 16-bit PCM.")
                if not MIN_UPLOAD_SAMPLE_RATE <= rate <= MAX_UPLOAD_SAMPLE_RATE:
                    raise UnsupportedAudio(
                        f"Sample rate {rate} Hz is outside {MIN_UPLOAD_SAMPLE_RATE}-{MAX_UPLOAD_SAMPLE_RATE} Hz."
                    )
                frames = wf.readframes(wf.getnframes())
        except wave.Error as exc:
            # The stdlib reader only decodes PCM; any other format tag is valid audio we cannot take.
            if "unknown format" in str(exc):
                raise UnsupportedAudio("Only 16-bit PCM WAV is supported.") from exc
            raise InvalidAudio(f"Unreadable WAV file: {exc}") from exc
        except EOFError as exc:
            raise InvalidAudio("Unreadable WAV file: truncated header.") from exc
        usable = len(frames) - len(frames) % (2 * channels)  # drop a trailing partial frame
        samples = np.frombuffer(frames[:usable], dtype="<i2")
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
    else:
        if len(content) % 2:
            raise InvalidAudio("Raw PCM must be 16-bit samples, but the byte count is odd.")
        samples, rate = np.frombuffer(content, dtype="<i2"), STT_SAMPLE_RATE

    if samples.size == 0:
        raise InvalidAudio("The audio contains no samples.")
    return samples, rate


def prepare_transcription_audio(content: bytes) -> tuple[bytes, float]:
    """Upload bytes to 16 kHz int16 PCM for the transcriber, plus the original duration in seconds.

    CPU-bound (decode and resample): call it through `asyncio.to_thread`.
    """
    samples, rate = extract_audio(content)
    duration_sec = round(len(samples) / rate, 3)
    if rate != STT_SAMPLE_RATE:
        resampled = resample_poly(samples.astype(np.float32), STT_SAMPLE_RATE, rate)
        samples = np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)
    return samples.astype("<i2").tobytes(), duration_sec


def _stored_stt_engine(app: FastAPI) -> Any:
    """The engine already on app.state or the connection manager (tests set it there), else None."""
    engine = getattr(app.state, "stt_engine", None)
    if engine is None:
        manager = getattr(app.state, "connection_manager", None)
        engine = manager.stt_engine if manager is not None else None
        if engine is not None:
            app.state.stt_engine = engine
    return engine


def _construct_stt_engine(settings: Settings) -> tuple[Any, bool]:
    """Runs in the build thread: builds the backend the settings choose and loads its model here, so no caller's thread
    pays for it. Returns the backend and whether its model is loaded."""
    backend = build_stt_backend(settings)
    load = getattr(backend, "load", None)  # Whisper loads a model; Moonshine starts its worker on the first utterance
    # A failed load is logged by the backend and retried after its cooldown; the backend is stored either way.
    return backend, True if load is None else bool(load())


async def _build_stt_engine(app: FastAPI) -> Any:
    settings: Settings | None = getattr(app.state, "settings", None)
    if settings is None:
        # An app built without create_app has no settings on its state; it takes the environment's, as create_app would.
        settings = load_settings()
    narration: Any = getattr(app.state, "narration_engine", None)
    if narration is not None:
        narration.set_stt_status("loading")
    status = "ok"  # a build that was cancelled learned nothing
    try:
        engine, loaded = await asyncio.to_thread(_construct_stt_engine, settings)
        app.state.stt_engine = engine
        if not loaded:
            status = "unavailable"
        return engine
    except Exception:
        status = "unavailable"
        raise
    finally:
        # Success is now served from app.state.stt_engine; after a failure the next caller retries.
        app.state.stt_build = None
        if narration is not None:
            narration.set_stt_status(status)


async def ensure_stt_engine(app: FastAPI) -> Any:
    """Return the app's STT engine, building the real one on first use (M2).

    Loading Whisper takes seconds and may reach the Hugging Face Hub, so it never happens at
    import. The build runs as one task in a worker thread. Callers await it through a shield, so
    concurrent first utterances share the build and a cancelled caller (a closed websocket) does
    not discard a half-loaded model that the next caller would otherwise load a second time.
    """
    engine = _stored_stt_engine(app)
    if engine is not None:
        return engine
    build = getattr(app.state, "stt_build", None)
    if build is None or build.done():
        # No await between the check and the set, so concurrent first callers share one task.
        build = app.state.stt_build = asyncio.create_task(_build_stt_engine(app))
    return await asyncio.shield(build)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for graceful startup and shutdown."""
    logger.info("Starting up Interactive Voice Agent Server.")
    engine: Optional[NarrationEngine] = getattr(app.state, "narration_engine", None)
    hub: Optional[AudioHub] = getattr(app.state, "audio_hub", None)
    host_output: Optional[HostAudioOutput] = getattr(app.state, "host_output", None)
    manager: Optional[ConnectionManager] = getattr(app.state, "connection_manager", None)
    settings: Optional[Settings] = getattr(app.state, "settings", None)
    if hub is not None:
        hub.start()
    if manager is not None and settings is not None and settings.audio_output == "host":
        # A device that cannot be opened is reported (a WARNING, and `output_error` to any tab already connected) and
        # the app starts on the browser output.
        await manager.switch_audio_output("host")
    if isinstance(engine, NarrationEngine):  # a stand-in engine has no built-in server to manage
        # Returns at once: the built-in model, when it is the provider, loads in a background task.
        engine.start_builtin_if_selected()
    yield
    logger.info("Shutting down Interactive Voice Agent Server gracefully.")
    try:
        if hub is not None:
            await hub.close()  # first: no barge-in can start while the rest shuts down, and no input stream outlives the app
    finally:
        try:
            if engine is not None:
                engine.pause_narration()
        finally:
            try:
                if isinstance(engine, NarrationEngine):
                    await engine.stop_builtin()  # whatever else fails on the way out, no llama-server outlives the app
            finally:
                if host_output is not None:
                    await host_output.close()  # nor an output stream
    if manager is not None:
        await manager.tasks.cancel_all()
        manager.shutdown_stt_executor()
        await manager.disconnect_all()


def create_app(
    ui_dir: Optional[Union[str, Path]] = None,
    connection_manager: Optional[ConnectionManager] = None,
    narration_engine: Optional[NarrationEngine] = None,
    stt_engine: Optional[Any] = None,
    *,
    settings: Optional[Settings] = None,
    llm_client: Optional[Any] = None,
    tts: Optional[Synthesizer] = None,
    search: Optional[SearchFn] = None,
    allowed_hosts: Optional[list[str]] = None,
    builtin_factory: Optional[Callable[[str], BuiltinServer]] = None,
    host_stream_factory: Optional[Callable[..., Any]] = None,
    host_output_stream_factory: Optional[Callable[..., Any]] = None,
) -> FastAPI:
    """Create and configure the unified FastAPI application.

    Args:
        ui_dir: Path to static dashboard UI directory. Defaults to project `ui/`.
        connection_manager: Custom ConnectionManager instance. Defaults to a new one, so apps never share a session.
        narration_engine: Custom NarrationEngine instance. Defaults to new instance.
        stt_engine: Custom STT backend (any `SttBackend`). Defaults to the connection manager's, else the backend the
            settings choose is built on first use.
        settings: Timing and endpoint settings for the default NarrationEngine. Defaults to `load_settings()`.
        llm_client: LLM client for the default NarrationEngine. Defaults to one built from `settings`.
        tts: Speech synthesizer for the default NarrationEngine. Defaults to the TTS chain the settings choose.
        search: Async web search for the default NarrationEngine. Defaults to `search_web`.
        builtin_factory: Builds the built-in model's server for a model id. Defaults to the supervised llama-server.
        The last five are ignored when `narration_engine` is supplied.
        allowed_hosts: Host header names the server answers to. Defaults to loopback only; tests add `testserver`.
        host_stream_factory: Opens the host microphone's input stream (the keyword arguments of
            `sounddevice.InputStream`). Defaults to `sounddevice`; tests pass a fake, so none opens a real device.
        host_output_stream_factory: The same for the host speakers' output stream (`sounddevice.OutputStream`).

    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="Interactive Voice Agent HUD Server",
        version="0.3.0",
        description="Unified local offline voice agent server and single-page HUD dashboard",
        lifespan=lifespan,
    )

    # Last added is outermost, so a bad Host is rejected before the Origin check runs.
    app.add_middleware(security.OriginCheckMiddleware)
    app.add_middleware(security.LoggingTrustedHostMiddleware, allowed_hosts=allowed_hosts or list(security.DEFAULT_ALLOWED_HOSTS))

    # Store connection manager and narration engine in app state
    # Resolved once, so the narration engine and the STT build read the same settings.
    resolved_settings = settings if settings is not None else load_settings()
    app.state.settings = resolved_settings

    # Each app owns its manager, because the manager owns the session and the engine hooks into it. Apps that
    # shared one would stack listeners, and the first engine to attach would run everyone's narration.
    manager = connection_manager if connection_manager is not None else ConnectionManager()
    app.state.connection_manager = manager

    engine = (
        narration_engine
        if narration_engine is not None
        else NarrationEngine(
            connection_manager=manager,
            llm_client=llm_client,
            settings=resolved_settings,
            tts=tts,
            search=search,
            builtin_factory=builtin_factory,
        )
    )
    app.state.narration_engine = engine

    # The one consumer of microphone audio. It is started with the app (see `lifespan`) and stopped before anything else.
    hub = AudioHub(
        manager,
        settings=resolved_settings,
        on_utterance=utterance_sink(app),
        on_mic_error=manager.announce_mic_error,
        host_stream_factory=host_stream_factory,
    )
    app.state.audio_hub = hub
    manager.attach_hub(hub)

    # The machine's speakers, opened only while the audio output is `host` (see `lifespan` and `switch_audio_output`).
    host_output = HostAudioOutput(stream_factory=host_output_stream_factory)
    app.state.host_output = host_output
    manager.attach_host_output(host_output)
    manager.set_host_output(resolved_settings.host_output)

    # STT is built on first use by ensure_stt_engine; only an injected or pre-set engine is stored here.
    app.state.stt_engine = stt_engine if stt_engine is not None else manager.stt_engine

    # Include WebSocket streaming router at /ws
    app.include_router(websocket_router)

    # =========================================================================
    # REST API Endpoints: Document Ingestion, Config, and Interruption
    # =========================================================================

    @app.post("/api/upload-document")
    async def upload_document(
        request: Request,
        file: Annotated[UploadFile | None, File()] = None,
    ):
        """Upload an ebook, PDF, EPUB, TXT, or MD document for narration."""
        eng: NarrationEngine = app.state.narration_engine

        if file is not None and file.filename:
            if Path(file.filename).suffix.lower() not in DOCUMENT_EXTENSIONS:
                raise HTTPException(
                    status_code=415, detail=f"Unsupported file type. Allowed: {', '.join(sorted(DOCUMENT_EXTENSIONS))}."
                )
            content = await file.read()
            if not content:
                raise HTTPException(status_code=400, detail="Uploaded file is empty.")
            try:
                # Parsing is CPU-bound; on the event loop it would stall every WebSocket for its duration.
                doc = await asyncio.to_thread(DocumentParser.parse_bytes, content, file.filename)
            except DocumentParseError as exc:
                logger.warning("Rejected upload %r: %s", file.filename, exc)
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        else:
            if not security.is_json_content_type(request.headers.get("content-type")):
                raise HTTPException(status_code=415, detail="Send a multipart file or a JSON body.")
            try:
                payload = TextDocumentRequest.model_validate_json(await request.body())
            except ValidationError as exc:
                raise RequestValidationError(exc.errors(include_url=False, include_context=False, include_input=False)) from None
            doc = await asyncio.to_thread(DocumentParser.parse_text, payload.text, payload.title)

        if not doc.sentences:
            # The old document stays loaded. Say what was skipped: it is usually why nothing was left.
            rejection: dict[str, Any] = {"detail": "document contains no readable text"}
            if doc.skipped_parts:
                rejection["skipped_parts"] = doc.skipped_parts
            return JSONResponse(rejection, status_code=422)

        eng.load_document(doc)
        return {
            "status": "ok",
            "title": doc.title,
            "sentence_count": len(doc.sentences),
            "word_count": doc.total_words,
            "sentences": doc.sentences[:10],
            "skipped_parts": doc.skipped_parts,
        }

    @app.get("/api/document")
    async def get_document():
        """Retrieve current document metadata and sentences."""
        eng: NarrationEngine = app.state.narration_engine
        return {
            "title": eng.document_title,
            "sentences": eng.sentences,
            "sentence_count": len(eng.sentences),
            "current_sentence_idx": eng.current_sentence_idx,
        }

    @app.get("/api/config")
    async def get_config():
        """Retrieve active LLM and voice runtime configurations."""
        eng: NarrationEngine = app.state.narration_engine
        mgr: ConnectionManager = app.state.connection_manager
        return {
            "status": "ok",
            "llm": eng.llm_config(),
            "voice": {
                "active_voice": mgr.active_voice,
                "cadence": mgr.cadence,
                "mic_source": mgr.mic_source,
                "audio_output": mgr.audio_output,
                "host_output": mgr.host_output,
                "state": mgr.state,
            },
            "document": {
                "title": eng.document_title,
                "sentence_count": len(eng.sentences),
                "current_sentence_idx": eng.current_sentence_idx,
            },
        }

    @app.post("/api/config", dependencies=[Depends(security.require_json_content_type)])
    async def update_config(body: ConfigUpdateRequest):
        """Update runtime LLM endpoint, model, search grounding, or voice cadence.

        FastAPI validates the whole body before this runs, so an invalid field applies nothing.
        """
        eng: NarrationEngine = app.state.narration_engine
        mgr: ConnectionManager = app.state.connection_manager

        eng.configure_llm(
            base_url=body.base_url,
            api_key=body.api_key,
            provider=body.provider,
            model=body.model,
            web_search_enabled=body.web_search_enabled,
            builtin_model=body.builtin_model,
        )
        if body.active_voice is not None:
            mgr.set_voice(body.active_voice)
        if body.cadence is not None:
            mgr.set_cadence(body.cadence)
        if body.mic_source is not None:
            await mgr.switch_mic_source(body.mic_source)
        if body.host_output is not None:
            mgr.set_host_output(body.host_output)
        if body.audio_output is not None:
            await mgr.switch_audio_output(body.audio_output)

        # Broadcast state synchronization to clients
        await mgr.broadcast_state()

        return {
            "status": "ok",
            "llm": eng.llm_config(),
            "voice": {
                "active_voice": mgr.active_voice,
                "cadence": mgr.cadence,
                "mic_source": mgr.mic_source,
                "audio_output": mgr.audio_output,
                "host_output": mgr.host_output,
            },
        }

    @app.post("/api/ask", dependencies=[Depends(security.require_json_content_type)])
    async def ask_question(body: AskRequest):
        """Trigger an ad-hoc voice question interruption with live web search grounding."""
        eng: NarrationEngine = app.state.narration_engine
        eng.ask(body.query)
        return {"status": "ok", "query": body.query}

    @app.post("/api/narration/control", dependencies=[Depends(security.require_json_content_type)])
    async def narration_control(body: PlaybackControlRequest):
        """Programmatic control over narration (resume, pause, next, prev)."""
        action = body.action
        eng: NarrationEngine = app.state.narration_engine
        mgr: ConnectionManager = app.state.connection_manager
        state_before = mgr.state

        if action in ("resume", "start"):
            eng.start_narration()
        elif action in ("pause", "stop"):
            eng.pause_narration()
        elif action == "next":
            eng.next_sentence()
        elif action == "prev":
            eng.previous_sentence()

        if mgr.state == state_before:
            # No transition happened, so the state listener announced nothing; still answer the request.
            await mgr.broadcast_state()
        return {"status": "ok", "state": mgr.state, "current_sentence_idx": eng.current_sentence_idx}

    @app.post("/api/transcribe")
    async def transcribe_audio(
        file: Annotated[UploadFile, File()],
    ):
        """Transcribe an uploaded audio file (WAV or raw PCM).

        Returns:
            JSON with transcript, duration_sec, and status "ok".
        """
        if Path(file.filename or "").suffix.lower() not in AUDIO_EXTENSIONS:
            raise HTTPException(
                status_code=415, detail=f"Unsupported file type. Allowed: {', '.join(sorted(AUDIO_EXTENSIONS))}."
            )
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

        try:
            pcm_data, duration_sec = await asyncio.to_thread(prepare_transcription_audio, content)
        except UnsupportedAudio as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except InvalidAudio as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        stt = await ensure_stt_engine(app)
        transcript = await asyncio.to_thread(stt.transcribe, pcm_data, STT_SAMPLE_RATE)

        return {
            "transcript": transcript.text,
            "duration_sec": duration_sec,
            "status": "ok",
        }

    # =========================================================================
    # Mount Static HUD Assets
    # =========================================================================
    if ui_dir is not None:
        resolved_ui = Path(ui_dir).resolve()
    else:
        # Default: check project root / ui
        project_root = Path(__file__).resolve().parent.parent.parent.parent
        resolved_ui = project_root / "ui"
        if not resolved_ui.exists():
            resolved_ui = Path("ui").resolve()

    if resolved_ui.exists() and resolved_ui.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_ui), html=True), name="ui")
        logger.info(f"Mounted static dashboard assets from: {resolved_ui}")
    else:
        logger.warning(f"Static UI directory not found at: {resolved_ui}")

    return app


# Module-level default application instance for uvicorn. It is the one app backed by the shared default manager.
app = create_app(connection_manager=default_connection_manager)


def run(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """CLI runner helper for local execution."""
    import uvicorn

    if host not in ("127.0.0.1", "localhost", "::1"):
        logger.warning(
            "Binding to %s exposes the server beyond this machine. It has no login, and the Host allowlist "
            "still only accepts loopback names.",
            host,
        )
    uvicorn.run("voice_agent.server.app:app", host=host, port=port, reload=reload)


if __name__ == "__main__":
    run()
