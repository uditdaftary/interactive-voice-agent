"""Central runtime settings: endpoint defaults and every narration timing knob.

Defaults equal the values that used to be hardcoded in the server modules, so
introducing Settings changes no behaviour. Tests build `Settings.fast()` to run
the narration loop without real sleeps.
"""

import dataclasses
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, cast

from voice_agent.builtin.manifest import DEFAULT_MODEL, load_manifest
from voice_agent.stt.backends import STT_BACKEND_NAMES
from voice_agent.tts.backends import DEFAULT_TTS_FALLBACKS, TTS_BACKEND_NAMES

# The shape of a provider name, for `/api/config`, the WebSocket and `VOICE_AGENT_LLM_PROVIDER` alike. `builtin` (the
# supervised llama.cpp server) and `none` (no model) are provider names like any other.
PROVIDER_NAME_PATTERN = r"^[a-z0-9_-]{1,32}$"
BuiltinBackend = Literal["auto", "cuda", "cpu"]
BUILTIN_BACKENDS: tuple[BuiltinBackend, ...] = ("auto", "cuda", "cpu")
# Where the agent's voice comes out, and what is near the machine's speakers when it comes out of them. The client
# protocol, `/api/config` and the environment take their values from these.
AudioOutput = Literal["browser", "host"]
AUDIO_OUTPUTS: tuple[AudioOutput, ...] = ("browser", "host")
HostOutput = Literal["speakers", "headset"]
HOST_OUTPUTS: tuple[HostOutput, ...] = ("speakers", "headset")

_FALSE_SPELLINGS = frozenset({"0", "false", "no"})
# The quietest speech level the setting accepts: the detector clamps its threshold at -60 dBFS (RMS 0.001), so a lower
# setting would do nothing. A test pins this to the detector's own floor.
MIN_SPEECH_RMS = 0.001
_TRUE_SPELLINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class Settings:
    # LLM endpoint
    llm_base_url: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "voice-agent"
    llm_api_key: str = field(default="local", repr=False)  # a secret: keep it out of logged settings
    web_search_enabled: bool = True

    # Narration loop
    inter_sentence_pause_s: float = 0.35  # divided by cadence at the call site
    words_per_s: float = 2.5  # reading rate at cadence 1.0; a divisor, not a duration
    min_sentence_s: float = 1.2

    # Turn-taking after a barge-in answer
    followup_window_s: float = 2.5

    @classmethod
    def fast(cls) -> "Settings":
        """Every wait collapses to zero. Rates become infinite so derived durations are exactly 0."""
        return cls(
            inter_sentence_pause_s=0.0,
            words_per_s=float("inf"),
            min_sentence_s=0.0,
            followup_window_s=0.0,
        )

    # STT: Whisper's initial prompt, which biases decoding toward names the user cares about. Empty means none.
    stt_initial_prompt: str = ""

    # TTS: the backend tried first. "edge", "pyttsx3", or the optional "pocket".
    tts_primary: str = "edge"

    # STT: "whisper" (default) or the optional "moonshine" worker, and where its model files are.
    stt_backend: str = "whisper"
    moonshine_model_dir: str = "models/stt/moonshine-tiny-en-int8"

    # Turn-taking: how long the session waits for the user after a barge-in before returning to what it was
    # doing. It is extended while the user is heard speaking. (`followup_window_s` is the wait after a reply.)
    barge_in_listen_s: float = 8.0

    # Playback: how long past a clip's estimated length the server waits for the browser to say it has played it,
    # before it logs a WARNING and goes on. Not pacing, so `fast()` leaves it alone: a missing report must show up as
    # a stalled test, not be waved through.
    playback_ack_timeout_s: float = 30.0

    # The browser's Web Speech preview sends the microphone to the browser vendor's servers, so it is off unless chosen.
    # It is the only source of a `fallback_query`, which the server otherwise ignores.
    web_speech_preview: bool = False

    # The model provider the app starts with: ollama, openai, groq, together, custom, none, builtin, or any other
    # OpenAI-compatible provider name. `/api/config` can still change it while the app runs.
    llm_provider: str = "ollama"

    # The built-in model (provider `builtin`): which pinned model to run, on which llama.cpp build, and how many seconds
    # the app waits for the server to load it and answer a first request before it reports an error.
    builtin_model: str = DEFAULT_MODEL
    builtin_backend: BuiltinBackend = "auto"
    builtin_start_timeout_s: float = 180.0
    # TTS: the backends tried, in order, after the primary. Empty means the primary alone.
    tts_fallbacks: tuple[str, ...] = DEFAULT_TTS_FALLBACKS

    # Server-side speech detection (the one place that decides when you started and stopped speaking). The silence that
    # ends a turn; how many consecutive loud 30 ms frames count as the start of speech; and the RMS (0 to 1 of full
    # scale) of the quietest frame that counts as loud. 0.008 sits under the 0.010 a quiet voice measures, so the
    # high-pass filter's loss on a low voice cannot push such a frame under it.
    vad_turn_end_ms: int = 1400
    vad_onset_frames: int = 2
    vad_speech_rms: float = 0.008

    # Where the agent's voice comes out: `browser` (the page plays it) or `host` (this machine's speakers, through the
    # server's own output stream). `host_output` says what is near the microphone while the host plays: `speakers`
    # keeps the detector from taking the agent's own voice for the user (hands-free barge-in is off while it plays, and
    # Speak still works); `headset` leaves it on. It has no effect while the output is `browser`. Both can be changed
    # while the app runs, through `/api/config` or the WebSocket.
    audio_output: AudioOutput = "browser"
    host_output: HostOutput = "speakers"


def _provider_name(raw: str | None, default: str) -> str:
    """Lower case and stripped. A name `/api/config` would reject fails here, at load, not at the first request."""
    if raw is None:
        return default
    name = raw.strip().lower()
    if not re.fullmatch(PROVIDER_NAME_PATTERN, name):
        raise ValueError(f"VOICE_AGENT_LLM_PROVIDER must be 1 to 32 letters, digits, underscores or hyphens; got {raw!r}")
    return name


def _one_of(env_name: str, raw: str | None, default: str, names: tuple[str, ...]) -> str:
    """Case-insensitive, stored lower case. Any other name fails here, at load, not at the first use."""
    if raw is None:
        return default
    name = raw.strip().lower()
    if name not in names:
        raise ValueError(f"{env_name} must be one of {', '.join(names)}; got {raw!r}")
    return name


# Windows cmd and PowerShell delete a variable rather than set it empty, so `none` is the spelling that means no fallbacks there.
_NO_FALLBACKS = "none"


def _tts_fallbacks(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """A comma list of TTS backend names, tried in order after the primary. `none` (any case), an empty value, or only commas and
    spaces mean no fallbacks. `none` mixed with names is refused, since it cannot be both."""
    if raw is None:
        return default
    names = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
    if names == (_NO_FALLBACKS,):
        return ()
    if _NO_FALLBACKS in names:
        raise ValueError(f"VOICE_AGENT_TTS_FALLBACKS cannot mix {_NO_FALLBACKS!r} with backend names; got {raw!r}")
    for name in names:
        if name not in TTS_BACKEND_NAMES:
            raise ValueError(f"VOICE_AGENT_TTS_FALLBACKS must be a comma list of {', '.join(TTS_BACKEND_NAMES)}, or none; got {raw!r}")
    return names


def _positive_seconds(raw: str | None, default: float, variable: str) -> float:
    if raw is None:
        return default
    try:
        seconds = float(raw)
    except ValueError:
        raise ValueError(f"{variable} must be a number of seconds; got {raw!r}") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{variable} must be greater than zero; got {raw!r}")
    return seconds


def _positive_int(raw: str | None, default: int, variable: str) -> int:
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{variable} must be a whole number; got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"{variable} must be greater than zero; got {raw!r}")
    return value


def _rms_level(raw: str | None, default: float, variable: str) -> float:
    if raw is None:
        return default
    try:
        level = float(raw)
    except ValueError:
        raise ValueError(f"{variable} must be a number from {MIN_SPEECH_RMS} to below 1; got {raw!r}") from None
    if not math.isfinite(level) or not MIN_SPEECH_RMS <= level < 1.0:
        raise ValueError(
            f"{variable} must be at least {MIN_SPEECH_RMS} (the detector never judges a frame quieter than -60 dBFS "
            f"to be speech, so a lower value would do nothing) and less than 1; got {raw!r}"
        )
    return level


def _env_bool(raw: str | None, default: bool) -> bool:
    if raw is None:
        return default
    return raw.strip().lower() not in _FALSE_SPELLINGS


def _env_opt_in(raw: str | None, default: bool) -> bool:
    """For a setting that sends data off this machine: only an explicit yes turns it on, so an empty value never does."""
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_SPELLINGS


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from `VOICE_AGENT_*` variables; anything unset keeps its default."""
    source = os.environ if env is None else env
    defaults = Settings()
    return dataclasses.replace(
        defaults,
        llm_base_url=source.get("VOICE_AGENT_LLM_BASE_URL", defaults.llm_base_url),
        llm_model=source.get("VOICE_AGENT_LLM_MODEL", defaults.llm_model),
        llm_api_key=source.get("VOICE_AGENT_LLM_API_KEY", defaults.llm_api_key),
        web_search_enabled=_env_bool(source.get("VOICE_AGENT_WEB_SEARCH"), defaults.web_search_enabled),
        stt_initial_prompt=source.get("VOICE_AGENT_STT_INITIAL_PROMPT", defaults.stt_initial_prompt),
        tts_primary=_one_of("VOICE_AGENT_TTS_PRIMARY", source.get("VOICE_AGENT_TTS_PRIMARY"), defaults.tts_primary, TTS_BACKEND_NAMES),
        tts_fallbacks=_tts_fallbacks(source.get("VOICE_AGENT_TTS_FALLBACKS"), defaults.tts_fallbacks),
        stt_backend=_one_of("VOICE_AGENT_STT_BACKEND", source.get("VOICE_AGENT_STT_BACKEND"), defaults.stt_backend, STT_BACKEND_NAMES),
        moonshine_model_dir=source.get("VOICE_AGENT_MOONSHINE_MODEL_DIR", defaults.moonshine_model_dir),
        barge_in_listen_s=_positive_seconds(
            source.get("VOICE_AGENT_BARGE_IN_LISTEN_S"), defaults.barge_in_listen_s, "VOICE_AGENT_BARGE_IN_LISTEN_S"
        ),
        web_speech_preview=_env_opt_in(source.get("VOICE_AGENT_WEB_SPEECH_PREVIEW"), defaults.web_speech_preview),
        llm_provider=_provider_name(source.get("VOICE_AGENT_LLM_PROVIDER"), defaults.llm_provider),
        builtin_model=_one_of(
            "VOICE_AGENT_BUILTIN_MODEL",
            source.get("VOICE_AGENT_BUILTIN_MODEL"),
            defaults.builtin_model,
            tuple(sorted(load_manifest().models)),
        ),
        builtin_backend=cast(
            BuiltinBackend,  # _one_of only returns a name from BUILTIN_BACKENDS
            _one_of("VOICE_AGENT_BUILTIN_BACKEND", source.get("VOICE_AGENT_BUILTIN_BACKEND"), defaults.builtin_backend, BUILTIN_BACKENDS),
        ),
        builtin_start_timeout_s=_positive_seconds(
            source.get("VOICE_AGENT_BUILTIN_START_TIMEOUT_S"),
            defaults.builtin_start_timeout_s,
            "VOICE_AGENT_BUILTIN_START_TIMEOUT_S",
        ),
        vad_turn_end_ms=_positive_int(source.get("VOICE_AGENT_VAD_TURN_END_MS"), defaults.vad_turn_end_ms, "VOICE_AGENT_VAD_TURN_END_MS"),
        vad_onset_frames=_positive_int(
            source.get("VOICE_AGENT_VAD_ONSET_FRAMES"), defaults.vad_onset_frames, "VOICE_AGENT_VAD_ONSET_FRAMES"
        ),
        vad_speech_rms=_rms_level(source.get("VOICE_AGENT_VAD_SPEECH_RMS"), defaults.vad_speech_rms, "VOICE_AGENT_VAD_SPEECH_RMS"),
        audio_output=cast(
            AudioOutput,  # _one_of only returns a name from AUDIO_OUTPUTS
            _one_of("VOICE_AGENT_AUDIO_OUTPUT", source.get("VOICE_AGENT_AUDIO_OUTPUT"), defaults.audio_output, AUDIO_OUTPUTS),
        ),
        host_output=cast(
            HostOutput,  # _one_of only returns a name from HOST_OUTPUTS
            _one_of("VOICE_AGENT_HOST_OUTPUT", source.get("VOICE_AGENT_HOST_OUTPUT"), defaults.host_output, HOST_OUTPUTS),
        ),
    )
