"""Static checks on the single-page HUD (`ui/index.html`): it simulates nothing, talks to one server, and never
writes server data into the page as markup. These read the source, so they run without a browser."""

import re
from pathlib import Path

import pytest

from voice_agent.builtin.manifest import load_manifest

HUD_SOURCE = (Path(__file__).resolve().parent.parent / "ui" / "index.html").read_text(encoding="utf-8")

# What the page must not contain.
REMOVED = [
    # The offline simulation: with the server away the page shows that, and does not play the story by itself.
    "startSimulationLoop",
    "stopSimulationLoop",
    "isLiveMode",
    "advanceWordCursor",
    "narrativeTimer",
    "OFFLINE SIMULATION",
    # One server: the page is served by the app, so there is no second port and no `file:` address.
    "8080",
    "localhost:8000",
    # Numbers the page made up: a timing added in the browser, and levels drawn from a formula.
    "0.04",
    "showLatency",  # one number for latency whatever measured it: each of the three now says what it measures and where
    "header-latency",
    "diag-latency",
    "TRUNCATION LATENCY",
    # Fixed text in the strip of measured numbers, true of no one path: the microphone is 16 kHz, a WAV clip has its own
    # rate, the page decodes at the device's. Everything left in the strip is measured or reported by the server.
    "24,000 Hz",
    "30.0 ms",
    "AUDIO SAMPLE RATE",
    "VAD EVALUATION HOP",
    "generateSimulatedFFTBins",
    "-14.2 dB",
    # Claims the page made about the model and the machine, true or not: the server says which provider it uses.
    "Qwen 3.5",
    "ZERO-CLOUD",
    # The preview text went to the server whatever the server allowed.
    "fallback_query: existingVal",
    # The placeholder endpoint the old made-up built-in provider sent. The real one sends no endpoint at all.
    "in-process",
    # Em and en dashes in copy.
    chr(0x2014),  # em dash
    chr(0x2013),  # en dash
    # The audio banner was capitals, mono type and a product slogan.
    "NEURAL AUDIOBOOK",
    # The built-in story and its title: the reader shows the server's document or says there is none.
    "Arrival in the Megabuilding",
    "Night City Run",
    "stood at the edge of the catwalk",
    "scav vehicle",
    "let currentSentenceIdx = 3",
    # Tags and a cue in the question panel that the server never sent.
    "PROMPT ENVELOPE ACTIVATED",
    "env-character-tag",
    "SANTO DOMINGO",
    "Resumption Cue",
    "Returning to our story",
    # A fixed 3 s retry: the wait now grows from 1 s to 30 s.
    "reconnectInterval",
    # Assigned to when the server's document arrives: a const makes that throw, and the catch hid it.
    "const STORY_PARAGRAPHS",
    # The page's own speech detection: the server decides when a turn starts and ends, from the audio the page streams.
    "handsFreeDetectionEnabled",
    "_clientVoiceDetected",
    "_clientSilenceStart",
    "rms > 0.013",
    "rms > 0.005",
    "AUTO-VOICE VAD",
    # The old push-to-talk message: the server answers `voice_start`.
    "barge_in_trigger",
]


@pytest.mark.parametrize("text", REMOVED)
def test_hud_has_no_simulation_second_server_or_invented_number(text: str) -> None:
    assert text not in HUD_SOURCE


def microphone_handler() -> str:
    start = HUD_SOURCE.index("this.micProcessor.onaudioprocess")
    return HUD_SOURCE[start : HUD_SOURCE.index("source.connect(this.micProcessor)", start)]


def test_the_microphone_handler_sends_audio_and_decides_nothing() -> None:
    handler = microphone_handler()
    for detector in ("sqrt", "rms", "threshold", "silence", "triggerBargeIn", "startDirectVoiceBargeIn", "stopDirectVoiceBargeIn"):
        assert detector not in handler, f"the microphone handler contains {detector!r}: the server decides, not the page"
    assert "this.send(pcm16.buffer)" in handler


def test_hands_free_is_the_servers_setting_and_the_page_streams_while_the_browser_is_the_source() -> None:
    handler = microphone_handler()
    assert "micShouldStream" not in HUD_SOURCE  # the page no longer decides when audio is sent
    assert "if (!this.isConnected || this.micSource !== 'browser') return;" in handler
    assert "{ type: 'set_hands_free', enabled: !handsFreeEnabled }" in HUD_SOURCE
    assert "if (msg.hands_free !== undefined) {" in HUD_SOURCE  # every tab shows what the server says
    toggle = HUD_SOURCE[HUD_SOURCE.index("function toggleHandsFree()") : HUD_SOURCE.index("function toggleHandsFree()") + 900]
    assert "handsFreeEnabled = " not in toggle  # the toggle changes when the state_sync arrives, not when it is clicked
    assert "set_mic_source" not in toggle  # a setting does not take the microphone from the tab that holds it


def test_speak_sends_voice_start_and_the_page_shows_a_host_microphone_that_would_not_open() -> None:
    assert "{ type: 'voice_start', mode: 'ptt' }" in HUD_SOURCE
    assert "case 'mic_error':" in HUD_SOURCE


def test_hud_audio_banner_says_what_to_do_in_plain_words() -> None:
    assert "Click anywhere to turn on sound." in HUD_SOURCE


def test_hud_says_so_when_it_has_no_document() -> None:
    assert "No document loaded" in HUD_SOURCE
    assert "let STORY_PARAGRAPHS = [];" in HUD_SOURCE


def test_hud_labels_the_online_speech_preview() -> None:
    assert "Preview (uses an online service)" in HUD_SOURCE


# --- the built-in model ---------------------------------------------------------------------------------------------


def test_hud_offers_the_builtin_provider_with_its_plain_label() -> None:
    assert '<option value="builtin">Built-in (runs on this machine, no other server)</option>' in HUD_SOURCE


def test_hud_offers_exactly_the_models_the_manifest_lists_with_what_each_costs() -> None:
    options = re.findall(r'<option value="([^"]+)"[^>]*>([^<]+)</option>', HUD_SOURCE[HUD_SOURCE.index('id="cfg-builtin-model"') :])
    shown = dict(options[: len(load_manifest().models)])

    assert set(shown) == set(load_manifest().models)  # a model the page offers but the server rejects would fail on save
    assert shown["qwen3.5-4b"] == "Qwen3.5 4B: fast, fits the GPU"
    assert shown["gpt-oss-20b"] == "gpt-oss 20B: stronger, slower, needs about 13 GB RAM"


def test_hud_chips_say_when_the_builtin_model_is_starting_or_not_downloaded() -> None:
    assert "['loading', ['Starting the built-in model', 'warn']]" in HUD_SOURCE
    assert "['missing', ['Built-in model not downloaded', 'bad']]" in HUD_SOURCE


def test_hud_hides_the_endpoint_model_and_key_for_the_builtin_provider() -> None:
    for group in ("cfg-endpoint-group", "cfg-model-group", "cfg-key-group", "cfg-builtin-group"):
        assert f'id="{group}"' in HUD_SOURCE
        assert f"'{group}'" in HUD_SOURCE  # named in the script that shows and hides them
    assert 'id="cfg-builtin-group" hidden' in HUD_SOURCE  # hidden until the provider is chosen


# --- no server data in markup -------------------------------------------------------------------------------------

_MARKUP_SINK = re.compile(r"(?:innerHTML|outerHTML)\s*\+?=(?!=)")
# After a closing quote, a line that goes on with one of these continues the expression.
_CONTINUATION = "+-*/%?:.([,|&=<>!"


def _statement_ends_after_literal(source: str, i: int) -> bool:
    """True when the statement is over at `i`: a `;`, a `}`, the end of the text, or a new line that does not go on
    with an operator (a statement ended by automatic semicolon insertion)."""
    while i < len(source) and source[i] in " \t\r":
        i += 1
    if i >= len(source) or source[i] in ";}":
        return True
    if source[i] != "\n":
        return False
    while i < len(source) and source[i] in " \t\r\n":
        i += 1
    return i >= len(source) or source[i] not in _CONTINUATION


def unsafe_markup_assignments(source: str) -> list[str]:
    """The `innerHTML` / `outerHTML` assignments in `source` whose right side is not exactly one string literal.

    Only a single quoted string, or a template literal with no `${`, passes. A conditional, a `||`, a `+`, a
    variable or a call is unsafe even when it holds a literal, because data can sit in the other branch.
    """
    unsafe = []
    for sink in _MARKUP_SINK.finditer(source):
        i = sink.end()
        while i < len(source) and source[i] in " \t\r\n":
            i += 1
        fixed = i < len(source) and source[i] in "'\"`"
        if fixed:
            quote = source[i]
            i += 1
            while i < len(source) and source[i] != quote:
                if source[i] == "\\":
                    i += 1
                elif quote == "`" and source.startswith("${", i):
                    fixed = False
                    break
                i += 1
            fixed = fixed and _statement_ends_after_literal(source, i + 1)
        if not fixed:
            line = source.count("\n", 0, sink.start()) + 1
            unsafe.append(f"line {line}: {source[sink.start():sink.start() + 60]!r}")
    return unsafe


@pytest.mark.parametrize(
    "statement",
    [
        "el.innerHTML = `<b>${name}</b>`;",
        "el.innerHTML += `<i>${name}</i>`;",
        "el.innerHTML = '<b>' + name + '</b>';",
        "el.innerHTML = markup;",
        "el.outerHTML = build(name);",
        "el.innerHTML = `\n  <td>static</td>\n  <td>${name}</td>\n`;",
        "el.innerHTML = ok ? `<b>${name}</b>` : '';",
        "el.innerHTML = ok ? '<b>' : name;",
        "el.innerHTML = name || '';",
        "el.innerHTML = ok ? '<a></a>' : '<b></b>';",
        "el.innerHTML = '<b>'\n  + name;",
        "el.innerHTML = '' + name;",
    ],
)
def test_checker_flags_data_in_markup(statement: str) -> None:
    assert unsafe_markup_assignments(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "el.innerHTML = '';",
        "el.innerHTML = '<path d=\"M2 5h3\"/>';",
        "el.innerHTML = `<span>static; ok</span>`;",
        "el.innerHTML = ''\nnext();",
        "if (a === b) { el.textContent = `${name}`; }",
    ],
)
def test_checker_passes_fixed_markup(statement: str) -> None:
    assert not unsafe_markup_assignments(statement)


def test_hud_never_writes_server_data_as_markup() -> None:
    assert unsafe_markup_assignments(HUD_SOURCE) == []


@pytest.mark.parametrize("call", ["insertAdjacentHTML", "document.write", "eval(", "new Function("])
def test_hud_has_no_other_markup_or_code_sink(call: str) -> None:
    assert call not in HUD_SOURCE


def test_the_question_panel_fields_are_found_by_id_not_by_position() -> None:
    # A selector by position matched the state label once a tag before it was removed, and the reply was written there.
    assert "nth-child" not in HUD_SOURCE
    for field in ("env-query", "env-reply"):
        assert f'id="{field}"' in HUD_SOURCE
        assert f"getElementById('{field}')" in HUD_SOURCE


def test_the_question_panel_label_is_never_given_a_state_the_page_made_up() -> None:
    # The label follows a prompt_envelope, so a question shown before one arrives must not claim a state.
    calls = re.findall(r"(?<!function )showEnvelopeState\(([^)]*)\)", HUD_SOURCE)
    assert sorted(calls) == ["msg.state", "null", "null"]


MEASURED_NUMBERS = [
    ("measure-stop-latency", "Stop latency (output)"),  # the browser's report, or the host drain: whichever output played
    ("measure-flushed", "Flushed audio (output)"),
    ("measure-detect-to-send", "Detect to send (server)"),
]


@pytest.mark.parametrize(("element", "label"), MEASURED_NUMBERS)
def test_each_measured_number_says_what_it_is_and_where_it_was_measured_and_starts_as_not_measured(element: str, label: str) -> None:
    assert f'<span class="label">{label}</span>' in HUD_SOURCE
    assert f'<span class="val num" id="{element}">not measured</span>' in HUD_SOURCE
    assert f"document.getElementById('{element}').textContent = formatMeasurement(" in HUD_SOURCE  # text, never markup


def test_every_state_sync_sets_all_three_numbers_so_every_tab_shows_the_same() -> None:
    assert "showMeasurements(msg);" in HUD_SOURCE
    for field in ("stop_latency_ms", "flushed_ms", "detect_to_send_ms"):
        assert f"formatMeasurement(sync.{field})" in HUD_SOURCE


def test_the_page_follows_its_own_playhead_and_reports_where_it_stopped() -> None:
    follow = HUD_SOURCE[HUD_SOURCE.index("followPlayhead() {") : HUD_SOURCE.index("handleJsonMessage(msg) {")]
    assert "this.audioContext.currentTime" in follow and "requestAnimationFrame(follow)" in follow
    stop = HUD_SOURCE[HUD_SOURCE.index("stopAudioBefore(generation) {") : HUD_SOURCE.index("setMicOwner(isOwner) {")]
    assert "playbackStoppedMessage(" in stop
    assert "type: 'playback_stopped'" in HUD_SOURCE
    assert "cursor_report" not in HUD_SOURCE  # there is no cursor stream from the page: the report is sent once per stop


def test_the_stop_latency_is_measured_with_the_browsers_own_clock_from_the_event_to_the_sources_stopping() -> None:
    stop_clips = HUD_SOURCE[HUD_SOURCE.index("stopClips(shouldStop, receivedAt) {") : HUD_SOURCE.index("stopAllAudio(receivedAt = performance.now()) {")]
    assert stop_clips.index("clip.src.stop()") < stop_clips.index("const stoppedAt = performance.now()")
    assert "stopLatencyMs: stoppedAt - receivedAt" in stop_clips
    assert "this.receivedAt = performance.now();" in HUD_SOURCE  # taken when the message arrives, before it is parsed
    assert "this.stopAllAudio(this.receivedAt);" in HUD_SOURCE  # a pause the server announced is timed from its arrival


def test_the_diagnostics_strip_holds_only_measured_or_server_reported_values_in_sentence_case() -> None:
    strip = HUD_SOURCE[HUD_SOURCE.index('<section class="diagnostics-strip">') : HUD_SOURCE.index("</section>", HUD_SOURCE.index('<section class="diagnostics-strip">'))]
    labels = re.findall(r'<span class="label">([^<]*)</span>', strip)
    # The first two are the stop's own numbers from whichever output played: the browser's report, or the host's drain.
    assert labels == ["Stop latency (output)", "Flushed audio (output)", "Detect to send (server)", "Active LLM engine"]
    # Each value starts as "not measured" or "not reported" and is set from what the server sent.
    assert re.findall(r'<span class="val num" id="[a-z-]+">([^<]*)</span>', strip) == ["not measured"] * 3 + ["not reported"]
    assert strip.count('class="diag-cell"') == 4


def test_the_flash_tag_is_in_sentence_case_and_says_what_the_page_flushed() -> None:
    assert HUD_SOURCE.replace("FLUSHED", "").count("FLUSH") == 0  # the old tag; STATE_PILLS' FLUSHED is another label
    tag = HUD_SOURCE[HUD_SOURCE.index('id="bargein-flash-tag"') :][:200]
    assert "Stopped" in tag
    assert "flashTag.innerText = flushLabel(stop);" in HUD_SOURCE  # a barge_in event
    # A Speak press shows the stop this tab just made, and only while it is recent: an old one is not shown again.
    assert "const pending = freshPendingStop(wsClient.pendingStop, performance.now(), PENDING_STOP_MS);" in HUD_SOURCE
    assert "flashTag.innerText = flushLabel(pending === null ? null : pending.stop);" in HUD_SOURCE


def test_no_latency_figure_is_claimed_that_nothing_measures() -> None:
    lowered = HUD_SOURCE.lower()
    assert "sub-50" not in lowered and "atomic drain" not in lowered and "wave disruption" not in lowered


def test_a_stop_that_stops_nothing_drops_an_old_pending_stop_and_a_speak_press_ignores_one() -> None:
    stop_all = HUD_SOURCE[HUD_SOURCE.index("    stopAllAudio(receivedAt = performance.now()) {") :][:500]
    assert "freshPendingStop(this.pendingStop, performance.now(), PENDING_STOP_MS)" in stop_all
    take = HUD_SOURCE[HUD_SOURCE.index("    takePendingStop() {") :][:300]
    assert "freshPendingStop(this.pendingStop, performance.now(), PENDING_STOP_MS)" in take


def test_the_output_controls_sit_beside_the_microphone_source_in_sentence_case() -> None:
    header = HUD_SOURCE[HUD_SOURCE.index('<div class="header-telemetry">') : HUD_SOURCE.index('<span class="faint">STATE:</span>')]
    assert header.index('id="mic-toggle-group"') < header.index('id="output-toggle-group"') < header.index('id="host-output-toggle-group"')
    for button_id, label in (
        ("output-btn-browser", "Browser"),
        ("output-btn-host", "Host"),
        ("host-output-btn-speakers", "Speakers"),
        ("host-output-btn-headset", "Headset"),
    ):
        assert re.search(rf'id="{button_id}"[^>]*>\s*<span>{label}</span>', header), button_id
    assert "onclick=\"switchAudioOutput('browser')\"" in header and "onclick=\"switchHostOutput('headset')\"" in header


def test_the_output_choices_are_sent_to_the_server_and_shown_from_its_state_sync() -> None:
    assert "wsClient.send({ type: 'set_audio_output', output })" in HUD_SOURCE
    assert "wsClient.send({ type: 'set_host_output', output })" in HUD_SOURCE
    assert "showAudioOutput(msg.audio_output);" in HUD_SOURCE and "showHostOutput(msg.host_output);" in HUD_SOURCE
    assert "case 'output_error':" in HUD_SOURCE
    assert "window.switchAudioOutput = switchAudioOutput;" in HUD_SOURCE and "window.switchHostOutput = switchHostOutput;" in HUD_SOURCE
