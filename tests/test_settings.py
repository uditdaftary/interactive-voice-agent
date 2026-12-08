"""Central Settings: defaults must equal the legacy hardcoded literals."""

import dataclasses

import numpy as np
import pytest

from voice_agent.settings import Settings, load_settings


def test_defaults_match_legacy_literals() -> None:
    s = Settings()
    # D2: the LLM defaults moved from the old built-in assistant to the local Ollama `voice-agent` model.
    assert s.llm_base_url == "http://127.0.0.1:11434/v1"
    assert s.llm_model == "voice-agent"
    assert s.llm_api_key == "local"
    assert s.web_search_enabled is True
    assert s.inter_sentence_pause_s == 0.35
    assert s.followup_window_s == 2.5
    assert s.words_per_s == 2.5
    assert s.min_sentence_s == 1.2


def test_env_overrides() -> None:
    s = load_settings({"VOICE_AGENT_LLM_MODEL": "x", "VOICE_AGENT_WEB_SEARCH": "false"})
    assert s.llm_model == "x"
    assert s.web_search_enabled is False
    # Untouched fields keep their defaults.
    assert s.llm_base_url == Settings().llm_base_url


@pytest.mark.parametrize("raw", ["0", "false", "no", "FALSE", " No "])
def test_web_search_off_spellings(raw: str) -> None:
    assert load_settings({"VOICE_AGENT_WEB_SEARCH": raw}).web_search_enabled is False


@pytest.mark.parametrize("raw", ["1", "true", "yes", ""])
def test_web_search_other_values_stay_on(raw: str) -> None:
    assert load_settings({"VOICE_AGENT_WEB_SEARCH": raw}).web_search_enabled is True


def test_load_settings_with_empty_env_equals_defaults() -> None:
    assert load_settings({}) == Settings()


def test_repr_does_not_leak_the_api_key() -> None:
    settings = load_settings({"VOICE_AGENT_LLM_API_KEY": "sk-x"})
    assert settings.llm_api_key == "sk-x"
    assert "sk-x" not in repr(settings)
    assert "sk-x" not in str(settings)


def test_settings_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().inter_sentence_pause_s = 1.0  # type: ignore[misc]  # frozen on purpose; the assignment is the test


def test_fast_zeroes_timings() -> None:
    s = Settings.fast()
    for name in (
        "inter_sentence_pause_s",
        "followup_window_s",
        "min_sentence_s",
    ):
        assert getattr(s, name) == 0.0, name
    # Rates are divisors, so "fast" means infinite rate: every derived duration is exactly 0.
    assert 7 / (s.words_per_s * 1.0) == 0.0
    # Non-timing fields are untouched.
    assert s.llm_model == Settings().llm_model
    assert s.web_search_enabled == Settings().web_search_enabled


def test_the_playback_ack_timeout_is_thirty_seconds_and_fast_leaves_it_alone() -> None:
    assert Settings().playback_ack_timeout_s == 30.0
    assert Settings.fast().playback_ack_timeout_s == 30.0  # a missing report must stall a test, not be waved through


def test_barge_in_listen_default_and_env_override() -> None:
    assert Settings().barge_in_listen_s == 8.0
    assert load_settings({"VOICE_AGENT_BARGE_IN_LISTEN_S": "3.5"}).barge_in_listen_s == 3.5
    assert Settings.fast().barge_in_listen_s == 8.0  # waiting for the user is not pacing; fast() leaves it alone


@pytest.mark.parametrize("raw", ["soon", "0", "-2", "nan", "inf", ""])
def test_barge_in_listen_rejects_nonsense_at_load(raw: str) -> None:
    with pytest.raises(ValueError, match="VOICE_AGENT_BARGE_IN_LISTEN_S"):
        load_settings({"VOICE_AGENT_BARGE_IN_LISTEN_S": raw})


def test_the_web_speech_preview_is_off_unless_explicitly_enabled() -> None:
    assert Settings().web_speech_preview is False
    assert Settings.fast().web_speech_preview is False
    assert load_settings({}).web_speech_preview is False
    for raw in ("1", "true", "YES", " on "):
        assert load_settings({"VOICE_AGENT_WEB_SPEECH_PREVIEW": raw}).web_speech_preview is True
    # It sends audio off the machine, so anything that is not a clear yes (an empty value, a typo) leaves it off.
    for raw in ("", "0", "false", "maybe"):
        assert load_settings({"VOICE_AGENT_WEB_SPEECH_PREVIEW": raw}).web_speech_preview is False


def test_the_provider_defaults_to_ollama_and_is_read_from_the_environment() -> None:
    assert Settings().llm_provider == "ollama"
    assert load_settings({}).llm_provider == "ollama"
    for raw, expected in (("builtin", "builtin"), (" None ", "none"), ("Groq", "groq"), ("my-host_2", "my-host_2")):
        assert load_settings({"VOICE_AGENT_LLM_PROVIDER": raw}).llm_provider == expected


@pytest.mark.parametrize("raw", ["", "Open AI!", "x" * 33, "a/b"])
def test_a_provider_name_that_the_config_endpoint_would_reject_fails_at_load(raw: str) -> None:
    with pytest.raises(ValueError, match="VOICE_AGENT_LLM_PROVIDER"):
        load_settings({"VOICE_AGENT_LLM_PROVIDER": raw})


def test_builtin_settings_defaults_and_overrides() -> None:
    settings = Settings()
    assert (settings.builtin_model, settings.builtin_backend, settings.builtin_start_timeout_s) == ("qwen3.5-4b", "auto", 180.0)
    loaded = load_settings(
        {
            "VOICE_AGENT_BUILTIN_MODEL": "GPT-OSS-20B",
            "VOICE_AGENT_BUILTIN_BACKEND": " CPU ",
            "VOICE_AGENT_BUILTIN_START_TIMEOUT_S": "45",
        }
    )
    assert (loaded.builtin_model, loaded.builtin_backend, loaded.builtin_start_timeout_s) == ("gpt-oss-20b", "cpu", 45.0)


@pytest.mark.parametrize(
    ("name", "raw"),
    [
        ("VOICE_AGENT_BUILTIN_MODEL", "llama-70b"),
        ("VOICE_AGENT_BUILTIN_BACKEND", "gpu"),
        ("VOICE_AGENT_BUILTIN_START_TIMEOUT_S", "0"),
        ("VOICE_AGENT_BUILTIN_START_TIMEOUT_S", "soon"),
    ],
)
def test_builtin_settings_reject_nonsense_at_load(name: str, raw: str) -> None:
    with pytest.raises(ValueError, match=name):
        load_settings({name: raw})


def test_the_new_settings_come_last_and_fast_leaves_them_alone() -> None:
    names = [field.name for field in dataclasses.fields(Settings)]
    first = names.index("llm_provider")
    assert names[first : first + 5] == ["llm_provider", "builtin_model", "builtin_backend", "builtin_start_timeout_s", "tts_fallbacks"]
    assert names[-5:] == ["vad_turn_end_ms", "vad_onset_frames", "vad_speech_rms", "audio_output", "host_output"]  # at the end
    assert Settings.fast().builtin_start_timeout_s == 180.0  # waiting for a model to load is not pacing


def test_the_engine_builds_its_client_with_the_configured_provider() -> None:
    from fakes import FakeSearch, FakeTts
    from voice_agent.server.connection_manager import ConnectionManager
    from voice_agent.server.narration import NarrationEngine

    engine = NarrationEngine(
        ConnectionManager(), settings=dataclasses.replace(Settings.fast(), llm_provider="none"), tts=FakeTts(), search=FakeSearch()
    )
    assert engine.llm.provider == "none"
    assert engine.statuses().llm_status == "none"


def test_vad_defaults_and_env_overrides() -> None:
    s = Settings()
    assert (s.vad_turn_end_ms, s.vad_onset_frames, s.vad_speech_rms) == (1400, 2, 0.008)

    loaded = load_settings(
        {"VOICE_AGENT_VAD_TURN_END_MS": "900", "VOICE_AGENT_VAD_ONSET_FRAMES": "3", "VOICE_AGENT_VAD_SPEECH_RMS": "0.02"}
    )
    assert (loaded.vad_turn_end_ms, loaded.vad_onset_frames, loaded.vad_speech_rms) == (900, 3, 0.02)


@pytest.mark.parametrize(
    "variable, raw",
    [
        ("VOICE_AGENT_VAD_TURN_END_MS", "0"),
        ("VOICE_AGENT_VAD_TURN_END_MS", "-5"),
        ("VOICE_AGENT_VAD_TURN_END_MS", "slow"),
        ("VOICE_AGENT_VAD_ONSET_FRAMES", "0"),
        ("VOICE_AGENT_VAD_ONSET_FRAMES", "1.5"),
        ("VOICE_AGENT_VAD_SPEECH_RMS", "0"),
        ("VOICE_AGENT_VAD_SPEECH_RMS", "0.0005"),
        ("VOICE_AGENT_VAD_SPEECH_RMS", "1"),
        ("VOICE_AGENT_VAD_SPEECH_RMS", "nan"),
        ("VOICE_AGENT_VAD_SPEECH_RMS", "loud"),
    ],
)
def test_a_bad_vad_setting_fails_at_load_and_names_the_variable(variable: str, raw: str) -> None:
    with pytest.raises(ValueError, match=variable):
        load_settings({variable: raw})


def test_the_lowest_speech_level_is_the_detectors_own_floor() -> None:
    """A level under the detector's -60 dBFS clamp would have no effect, so it is refused; the two numbers are one."""
    from voice_agent.settings import MIN_SPEECH_RMS
    from voice_agent.vad.energy_vad import VoiceActivityDetector

    vad = VoiceActivityDetector(energy_threshold=MIN_SPEECH_RMS / 10)  # asks for -80 dBFS, gets the floor
    vad._step_frame(np.zeros(480, dtype=np.float32))

    assert vad.threshold_dbfs == pytest.approx(20 * np.log10(MIN_SPEECH_RMS))
    assert load_settings({"VOICE_AGENT_VAD_SPEECH_RMS": str(MIN_SPEECH_RMS)}).vad_speech_rms == MIN_SPEECH_RMS
    with pytest.raises(ValueError, match="at least 0.001"):
        load_settings({"VOICE_AGENT_VAD_SPEECH_RMS": "0.0009"})


def test_the_voice_comes_out_of_the_browser_and_the_host_expects_speakers_by_default() -> None:
    s = Settings()
    assert (s.audio_output, s.host_output) == ("browser", "speakers")
    assert load_settings({}) == s


def test_audio_output_and_host_output_are_read_from_the_environment_in_any_case() -> None:
    loaded = load_settings({"VOICE_AGENT_AUDIO_OUTPUT": " Host ", "VOICE_AGENT_HOST_OUTPUT": "HEADSET"})
    assert (loaded.audio_output, loaded.host_output) == ("host", "headset")


@pytest.mark.parametrize(
    "variable, raw",
    [
        ("VOICE_AGENT_AUDIO_OUTPUT", "speakers"),
        ("VOICE_AGENT_AUDIO_OUTPUT", ""),
        ("VOICE_AGENT_AUDIO_OUTPUT", "mock"),
        ("VOICE_AGENT_HOST_OUTPUT", "host"),
        ("VOICE_AGENT_HOST_OUTPUT", "earbuds"),
    ],
)
def test_a_bad_output_setting_fails_at_load_and_names_the_variable(variable: str, raw: str) -> None:
    with pytest.raises(ValueError, match=variable):
        load_settings({variable: raw})
