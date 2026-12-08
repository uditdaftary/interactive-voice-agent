# Interactive voice agent

[![ci](https://github.com/uditdaftary/interactive-voice-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/uditdaftary/interactive-voice-agent/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

A local web app that reads a document aloud, lets you interrupt by voice or text, answers the question, and resumes from where it stopped.

## What problem it solves

Audiobook-style readers are one-way. If you want to ask "who is that character?" mid-sentence you have to stop, search, and find your place again. This project treats the interruption as a first-class event: playback stops when you speak, the question is answered using the current reading position and nearby passages as context, and narration continues from the interrupted sentence.

## Features

- **Document ingestion**: upload PDF, EPUB, TXT or Markdown, or paste text. Parsing runs off the event loop and is bounded (page, archive member and uncompressed size limits for PDF and EPUB).
- **Narration with a word cursor**: a sentence splitter that protects abbreviations, initials and decimals, a cursor (sentence and word), and cadence control from 0.1x to 3.0x.
- **One listening tab**: the audio plays in one browser tab, and only that tab's microphone, Speak button and playback reports count. It is the tab that first sends microphone audio or picks the microphone, else the oldest one, so a tab without microphone permission still hears the narration. Other tabs get state and text, say "Audio is playing in another tab", and can take over with the Speak button. Pause, resume, next, previous, voice, cadence and typed questions work from any tab.
- **Narration paced by the browser**: the browser reports each clip when it has finished playing. Narration stays one sentence ahead of what you hear (the next sentence is synthesized while the current one plays), the word cursor holds on the last word until the clip is done, and after an interruption a sentence you were partway through starts again about four words before the word you heard last. The listening tab highlights the word its own audio playhead has reached, and says where it stopped (see "Barge-in numbers"). If the browser never reports, narration pauses with an error after 30 seconds past the clip's estimated length; a reply goes on instead.
- **Speaking through the host's speakers**: the server can play the voice itself, through this machine's output device, instead of the page (`audio_output`). The cursor then follows the output stream's own playhead, and a stop is one drain of the ring buffer that reports what it dropped. See "Speakers on the host".
- **Voice interruption**: the browser streams 16 kHz PCM over WebSocket, and the server decides when you speak. One audio pipeline (`AudioHub`) runs a voice activity detector over it. Speech that starts while the agent narrates or answers is a barge-in: the generation counter goes up, the session moves to `LISTENING`, the partial turn is reset and the browser is told to stop playback. About one second of audio before the start of speech is kept, so the first consonant is not clipped; 1.4 seconds of silence ends the turn; a turn is cut at 30 seconds. The page has no speech detector of its own. See "Talking to it".
- **Speech recognition**: faster-whisper on CPU (`tiny.en`) by default, or Moonshine Tiny in a local worker process (`VOICE_AGENT_STT_BACKEND=moonshine`), behind one backend protocol. A speech judge withholds output for audio that is too quiet or does not look like speech.
- **Question answering**: BM25 passage retrieval over the loaded document with a boost for passages near the cursor, optional DuckDuckGo search grounding, and prompt sanitising. Answers come from a model behind an OpenAI-compatible endpoint, Ollama by default. If no model is reachable, the app reads the closest passage aloud instead.
- **Speech synthesis**: Edge neural voices with per-character pitch and rate profiles. If the primary backend fails, the chain tries the fallbacks in order: `edge` then `pyttsx3` by default, set by `VOICE_AGENT_TTS_FALLBACKS`. Pocket TTS is never a default fallback; it is the primary with `VOICE_AGENT_TTS_PRIMARY=pocket`, or can be named in `VOICE_AGENT_TTS_FALLBACKS`.
- **Local web UI**: a single-page dashboard served by the same FastAPI process, with live transcript, cursor, voice roster and telemetry over one WebSocket.
- **Local-server safety**: loopback Host allowlist, same-origin checks on HTTP and WebSocket, JSON content-type enforcement, and validated request bodies.
- **Audio building blocks with tests**: a thread-safe ring buffer whose drain applies a 2 ms fade and rejects stale writes by generation, a 30 ms-frame voice activity detector with DC blocking and an adaptive noise floor, a four-state barge-in state machine (`AgentStateMachine`), and a host microphone source that reads the machine's own microphone through `sounddevice`. The terminal demo uses the ring buffer and the state machine. The web server uses the voice activity detector, through `AudioHub`, the host microphone source when you choose it, and the ring buffer when you choose the host's speakers (see "Speakers on the host"); it does not use `AgentStateMachine` (see limitations).
- **Tests**: a default suite that runs without network access or model downloads, plus opt-in `network` and `slow` markers.

## Architecture

```mermaid
flowchart LR
    UI["Browser UI<br/>ui/index.html"] <-->|"JSON + audio over /ws"| WS["WebSocket router"]
    UI -->|"REST /api/*"| API["FastAPI app"]
    WS --> Hub["Audio hub<br/>(speech detector, turns)"]
    Hub --> STT["STT backend<br/>faster-whisper, or Moonshine (optional)"]
    STT --> Nar["Narration engine"]
    API --> Nar
    Nar --> Cur["Sentences + BM25 index"]
    Nar --> LLM["Answerer<br/>OpenAI-compatible endpoint, or none (reads the closest passage)"]
    Nar --> TTS["TTS chain<br/>edge-tts, pyttsx3, Pocket (optional)"]
    TTS --> WS
    WS --> Mgr["Connection manager<br/>(state, cursor, generation)"]
```

During narration the engine synthesizes one sentence at a time, sends the audio to the browser, and advances a word cursor on a timer. When you speak, the audio hub hears the start of speech, stops the narration, collects the utterance and hands it to the speech recognizer. The question is answered with passages retrieved around the cursor, the answer is spoken, and narration resumes.

The terminal demo (`run_agent.py`) uses the ring buffer, the `AgentStateMachine` and the cursor tracker. The web server uses the cursor tracker, the audio hub (one queue and one consumer on the event loop, with the voice activity detector and `SpeechTurnAccumulator` behind it) and the session state machine (`SessionState`).

## Tech stack

Python 3.11+, FastAPI, Uvicorn, WebSockets, NumPy, SciPy, pydantic, faster-whisper, edge-tts, pyttsx3, pypdf, ddgs, sounddevice, PyAV. The frontend is one HTML file with CSS and vanilla JavaScript (Web Audio API). Tooling: pytest, pytest-asyncio, ruff, mypy, GitHub Actions.

## Quickstart

```bash
git clone https://github.com/uditdaftary/interactive-voice-agent.git
cd interactive-voice-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m pytest -q                # default suite: no network, no model downloads
ruff check .
mypy

python ui/serve.py                 # http://localhost:8000/ (optional port argument)
```

Open `http://localhost:8000/`. The server starts with a built-in excerpt titled "Night City: Santo Domingo Run" (`DEFAULT_STORY_SENTENCES` in `src/voice_agent/server/narration.py`). Use the playback controls to start or pause it, and use the interrupt box or the microphone button to ask a question. The page shows "No document loaded" until the first `/api/document` reply arrives, and keeps showing it if that request fails. Once the server reports its sentences, the excerpt is what the page shows. Uploading or pasting a document replaces the excerpt. `python -m voice_agent.server.app` starts the same server. `python run_agent.py` runs a terminal demo of the barge-in and resume flow with a scripted answer (`MockLLMClient`).

## Talking to it

The page streams your microphone to the server, and the server decides when you started and stopped speaking. There are two ways to start a turn.

- **Hands-free** (the default). Speak at any time. Speech while the agent narrates or answers stops it and starts your turn. Speech while the follow-up window is open starts your turn. Speech while paused does nothing. A turn ends after 1.4 seconds of silence, and the question is transcribed.
- **Speak** (push-to-talk). Click Speak (or press V), ask, and click Stop (click again, or press V again). Speak stops the agent at once and records everything until you click Stop. A pause of any length does not end the turn, so it also suits a quiet microphone.

The Hands-free button is a setting of the server, shown the same in every tab, and only the tab that holds the microphone can change it (in another tab the button does nothing; press Speak there first to take the microphone). Turned off, the server's detector still runs and the level meter still moves, but it neither interrupts the agent nor starts a turn: only Speak does. That holds for the browser microphone and the host microphone alike. The page keeps streaming the microphone to the server either way.

Three settings tune the detector (see the configuration table): `VOICE_AGENT_VAD_TURN_END_MS`, `VOICE_AGENT_VAD_ONSET_FRAMES` and `VOICE_AGENT_VAD_SPEECH_RMS`. The page's level meter shows what the server's detector measured (`vad_event`, at most ten a second).

**Echo.** The server does not cancel echo, so with hands-free on, the agent's own voice through the speakers reaches the detector and can interrupt the agent. In the browser, the page asks for echo cancellation, noise suppression and automatic gain, and when the browser cancels the agent's voice it does not count as speech. The host microphone does not go through the browser and has no cancellation at all. Where the agent interrupts itself (some speakers and browsers, a loud room, and always on the host microphone with speakers), use headphones, or turn hands-free off and use Speak. With hands-free off nothing the microphone hears can start a barge-in or a turn, and Speak stops the agent itself.

**Host microphone.** `POST /api/config` or the UI can set the microphone source to `host`. The server then opens the machine's own input device through `sounddevice` (16 kHz, mono) and ignores the browser's audio. If the device cannot be opened, the server logs a warning, sends every tab a `mic_error` message with the reason (the page shows it), and stays on the browser microphone. Nothing stands in for a microphone that is not there.

## Speakers on the host

By default the page plays the agent's voice. The Output buttons in the page, `POST /api/config` and `VOICE_AGENT_AUDIO_OUTPUT=host` make the server play it through this machine's default output device instead (24 kHz, mono, through `sounddevice`). The server decodes each clip (WAV or MP3, through PyAV) into one ring buffer that the output stream reads. The word cursor follows the stream's playhead, and a clip counts as played once the stream has played it, so the page's playback reports are not used.

Two settings:

- **Output** (`audio_output`, `VOICE_AGENT_AUDIO_OUTPUT`): `browser` (the default) or `host`. A change stops what is playing as a pause does, and narration that was running goes on from the cursor through the new output. If the device cannot be opened, the server logs a warning, sends every tab an `output_error` message with the reason, and stays on the output it had. Nothing stands in for a device that is not there.
- **Near the speakers** (`host_output`, `VOICE_AGENT_HOST_OUTPUT`): `speakers` (the default) or `headset`. It only matters while the output is `host`. With `speakers` the microphone hears the agent, so while the host plays, and for 0.3 s after it, speech neither interrupts the agent nor starts a hands-free turn. The level meter still moves, and Speak still stops the agent at once. With `headset` nothing is guarded: speaking over the agent interrupts it, as it does with the browser output.

Both are settings of the server, shown the same in every tab. The page also accepts them as the `set_audio_output` and `set_host_output` messages.

What this does not do. There is no echo cancellation: `speakers` only keeps the agent from reacting to its own voice, so on speakers you stop it with Speak, not by talking. The word cursor can lead the sound by up to one block of the stream plus the event loop's timer resolution (15.6 ms on Windows); the worst seen in a check at 512 frames was 33 ms. The stop latency shown with the host output is how long the server's drain took; the audio the device already holds plays on after it (a 2 ms fade, up to one block the stream was filling, and the device's own latency, which the server reads from the stream and allows for when it moves the cursor). If the device goes away while the host plays (a headset pulled out), the server sends `output_error`, pauses the session and goes back to the browser output; resume there to carry on. A stream that stops asking for audio without saying so pauses narration with a "playback stalled" warning once the clip's length plus `playback_ack_timeout_s` has passed.

## Barge-in numbers

The HUD's diagnostics strip shows three numbers, each with its unit, or "not measured" until one has been measured. All tabs show the same values, and each is the last one measured. None is a constant or an estimate.

| Number | Measured by | What it covers |
| --- | --- | --- |
| Stop latency (output) | the listening tab, with `performance.now()`; with the host output, the server | In the page: from receiving the event that stops the audio (`barge_in`, `audio_stop`, or its own click on Speak or next) to its audio sources being stopped. On the host: how long the drain of the ring buffer took |
| Flushed audio (output) | the listening tab, or the server | The audio discarded: what was left of the clip that was playing, plus every clip queued behind it, in milliseconds of sound. On the host, what the drain dropped (its fade-out is not counted) |
| Detect to send (server) | the audio hub and connection manager, with `time.perf_counter()` | From the chunk that completed the onset (the detector's second speech frame, by default) being queued to the `barge_in` event being built for the tabs. A Speak press has no such chunk, so it leaves this number as it was |

The listening tab sends `playback_stopped` (the stop's generation, the clip, the word under the playhead, and the first two numbers) once for each stop that ended a clip that was playing. Nothing is sent when nothing was playing, as in the gap between two sentences. The server keeps a report only from the listening tab and only for the stop in force: a report for an older stop, or for a clip that is no longer the one narration is on, changes nothing. A report that is accepted moves the resume word to the word that was heard, and the restart goes back four words from there. With the host output no page reports: the server keeps the drain's numbers itself, only for a drain that dropped audio, and sends the tabs a new `state_sync` with them.

The numbers leave out the time the voice takes to reach the microphone, the 60 ms of speech the detector needs before it calls an onset, the network between the server and the page, and the output device's own buffering. There is still no measurement from the speaker's mouth to silence in the room.

## What needs internet

- **Edge TTS** (`edge-tts`): the default primary voice (`VOICE_AGENT_TTS_PRIMARY=edge`). It is in the default fallback chain, tried when `pyttsx3` or `pocket` fails as primary. Listing fallbacks in `VOICE_AGENT_TTS_FALLBACKS` without `edge` removes it (see the configuration table).
- **Web search** (DuckDuckGo, `ddgs`): turned off with `VOICE_AGENT_WEB_SEARCH=false`.
- **Web Speech preview**: audio goes to the browser's speech service (Chrome uses Google's). Off unless `VOICE_AGENT_WEB_SPEECH_PREVIEW=true`.
- **faster-whisper model download**: `tiny.en` is loaded by name, so it is fetched on first use unless it is already in the Hugging Face cache. The app has no setting for a local model path. Moonshine (`VOICE_AGENT_STT_BACKEND=moonshine`) runs from local files instead.
- **Pocket TTS weights**: loaded from Hugging Face when `VOICE_AGENT_TTS_PRIMARY=pocket`, and the cloning weights are gated (see Optional local voices).
- **A hosted LLM**: when `VOICE_AGENT_LLM_BASE_URL` points at a remote endpoint. The app warns when an API key would go over plain `http://`.

## What works offline

- **pyttsx3, with no network fallback**: `VOICE_AGENT_TTS_PRIMARY=pyttsx3` and `VOICE_AGENT_TTS_FALLBACKS=none`. Local SAPI5 on Windows, and eSpeak on Linux (see below). With `none`, a pyttsx3 failure gives no audio for that sentence and logs a warning, and Edge TTS, which needs the network, is never tried. The default fallbacks would try Edge TTS. `none` is the value to use on Windows, where cmd and PowerShell cannot set an empty variable.
- **Whisper from the cache**: the default STT once `tiny.en` is downloaded.
- **Moonshine Tiny with its model files**: `VOICE_AGENT_STT_BACKEND=moonshine` and the model folder in `VOICE_AGENT_MOONSHINE_MODEL_DIR`.
- **A local OpenAI-compatible server** on this machine, Ollama by default, or any server that speaks the same API: `VOICE_AGENT_LLM_BASE_URL` and `VOICE_AGENT_LLM_MODEL`.
- **No model** (`none` provider): the closest passage is read aloud. The provider is not an environment variable. The app starts with `ollama`, so set `none` at runtime with `POST /api/config` and `"provider": "none"`, or from the UI.

On Linux, `sounddevice` needs PortAudio (`libportaudio2`) and `pyttsx3` needs eSpeak.

## Language model setup

Questions that interrupt the narration go to a model served on this machine by [Ollama](https://ollama.com).

1. Install Ollama.
2. Put the GGUF file in `models/` (it is git-ignored) and register it from the repository root:

   ```bash
   ollama create voice-agent -f models/Modelfile
   ollama run voice-agent "Say hello in one sentence."
   ```

   The Modelfile sets `num_ctx 2048` and leaves the chat template to the one embedded in the GGUF. Check that the reply is a plain sentence and not a reasoning transcript.
3. Start the app. The defaults in the configuration table already point at `http://127.0.0.1:11434/v1` and the model name `voice-agent`.

Without a reachable model the app reads the closest passage of the book aloud after "From the text:" (or says "My language model is offline. Check the model settings." when nothing matches), shows the cause in the HUD, and logs it (nothing listening, rejected key, server error, or an empty reply). The `none` provider is that same no-model mode on purpose, and makes no request. Greetings and the pause, resume and repeat commands are handled locally either way. Changes made through `/api/config` last until the server restarts.

## Built-in model

The app can run its own pinned [llama.cpp](https://github.com/ggml-org/llama.cpp) server, so answers need no Ollama and no other program.

```bash
python -m voice_agent.builtin fetch     # once, from the repository root: the server and the model, checked against the manifest
VOICE_AGENT_LLM_PROVIDER=builtin python ui/serve.py     # or pick "Built-in" in the model settings of the page
```

Choose `qwen3.5-4b` (fast, fits a 4 GB GPU) or `gpt-oss-20b` (stronger, slower, needs about 13 GB of RAM) with `VOICE_AGENT_BUILTIN_MODEL` or in the page.

- **Starting.** The server starts in the background and never holds up the app or a settings save. The HUD shows "Starting the built-in model" until the server has loaded the model and answered a one-token request, then "Model ready". Until then, questions are answered from the closest passage, as with no model.
- **Nothing is downloaded at start.** If the server or the model is not on disk (or a file does not match its pinned size and SHA-256), the HUD shows "Built-in model not downloaded" and nothing is run. Run the `fetch` command above.
- **A crash** is restarted after 1, 2 and 4 seconds, at most three times in ten minutes; a restart that fails counts as one of the three. After that the status stays an error until the provider or model is chosen again.
- **Stopping.** The server stops with the app, when another provider is chosen, and for a model change (which starts the new one). On Windows `terminate()` is a hard kill, so the server is ended at once; elsewhere it is asked to exit and killed after 5 seconds if it has not. If the app itself is killed without running its shutdown (the task manager, `kill -9`), the server keeps running: end `llama-server` by hand.
- **Safety.** The server listens on `127.0.0.1` only, on a port the operating system picks when it binds (`--port 0`, read from the server's own log line), so no other program can be on that port first. A new random key is made for each start and passed in the environment (`LLAMA_API_KEY`), not on the command line, and the key is sent only after the server has said where it listens and while its process is running. Each start writes its own `logs/llama-server-<time>-<random>.log` when that folder exists (the newest three are kept), otherwise a temporary file that is deleted when the server stops. At the log level used it holds no question or answer text, and it never holds the key.

Measured on the author's machine (Windows 11, RTX 3050 Laptop 4 GB, CUDA build b12760, files already on disk and in the system's file cache), 2026-12-03. One run of the app per model, started with `VOICE_AGENT_LLM_PROVIDER=builtin` and web search off. "App listening" is the time from starting the app process (`python -m uvicorn voice_agent.server.app:app`) until its first successful `GET /api/config`. "Ready" is the time from the same start until the status turned `ok`, read from the WebSocket. "First token" is the time from the question to the first model text in the answer. By `POST /api/ask` it was taken from three questions about the default excerpt (first token seen in the `prompt_envelope` messages), one value each. In the page it was taken after those three, on the same running app: two questions for Qwen (the first typed in the question box, the second set in the box and submitted with Enter) and one for gpt-oss (submitted by calling the function Enter calls); the first change of the answer box. Each page value is one question, so they are single samples.

| Model | App listening | Ready | First token by `/api/ask` | First token in the page |
| --- | --- | --- | --- | --- |
| `qwen3.5-4b` | 2.8 s | 9.2 s | 0.97, 0.88, 1.12 s | 2.0 s, 1.7 s |
| `gpt-oss-20b` | 3.9 s | 40.5 s | 10.5, 6.1, 5.9 s | 6.0 s |

Part of "Ready" is the check of the model file against its pinned SHA-256 before every start (2.8 s for Qwen and 9.1 s for gpt-oss with the file cached; longer when the file is read from disk). Choosing gpt-oss in the page while Qwen ran took 40.9 s until the chip said "Model ready". The page numbers were taken in the desktop app's built-in browser, and include sending the question from the page. Cold disk reads and other loads will make all of these slower.

### Credits

`python -m voice_agent.builtin fetch` downloads a pinned [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` (MIT) and a model (Qwen3.5-4B or gpt-oss-20b, both Apache-2.0) from their publishers, checking each file against the size and SHA-256 in the manifest. Nothing is redistributed by this repository. Licenses, authors and sources are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Project layout

```
src/voice_agent/
  audio/          Audio hub (the one microphone pipeline), host microphone source, host speakers output, ring buffer
  vad/            Energy-based voice activity detector
  stt/            Whisper and Moonshine backends, speech judge, utterance accumulator
  tts/            Edge, pyttsx3 and Pocket backends, fallback chain, clip decoding for the host speakers
  llm/            Streaming model client, prompt builder, local intents, web search grounding
  builtin/        Manifest, checked downloads and the supervised llama.cpp server
  document/       PDF, EPUB and text parsing, BM25 index
  cursor/         Sentence splitter and reading cursor
  orchestrator/   State machine, prompt assembly and sanitising
  server/         FastAPI app, WebSocket router, security middleware, narration engine
  settings.py     Environment-driven settings
ui/               Single-page UI (index.html, app.css, fonts) and serve.py launcher
tests/            pytest suite
docs/             Design notes and archived audit reports
run_agent.py      Terminal demo
```

## Configuration

Settings are read from environment variables (see `.env.example`; the app does not load that file itself).

| Variable | Default | Purpose |
| --- | --- | --- |
| `VOICE_AGENT_LLM_BASE_URL` | `http://127.0.0.1:11434/v1` | OpenAI-compatible chat endpoint (Ollama's default shown) |
| `VOICE_AGENT_LLM_MODEL` | `voice-agent` | Model name sent to that endpoint |
| `VOICE_AGENT_LLM_API_KEY` | `local` | Bearer token for hosted providers; kept out of logged settings. Use an `https://` URL: the app warns when a key would go over plain `http://` to another machine |
| `VOICE_AGENT_LLM_PROVIDER` | `ollama` | Which model answers: `ollama`, `openai`, `groq`, `together`, `custom`, `none` (no model: the closest passage is read aloud) or `builtin` (the app runs its own llama.cpp server). Any other lowercase name of up to 32 letters, digits, `_` or `-` is kept as given |
| `VOICE_AGENT_BUILTIN_MODEL` | `qwen3.5-4b` | With `builtin`: `qwen3.5-4b` or `gpt-oss-20b` |
| `VOICE_AGENT_BUILTIN_BACKEND` | `auto` | With `builtin`: `auto`, `cuda` or `cpu`. `auto` takes `cuda` when `nvidia-smi` reports CUDA 13.5 or newer |
| `VOICE_AGENT_BUILTIN_START_TIMEOUT_S` | `180` | With `builtin`: seconds to wait for the server to load the model and answer a first request |
| `VOICE_AGENT_WEB_SEARCH` | `true` | Ground answers with DuckDuckGo results; `0`, `false` or `no` turns it off |
| `VOICE_AGENT_STT_INITIAL_PROMPT` | empty | Names or terms that bias Whisper decoding |
| `VOICE_AGENT_TTS_PRIMARY` | `edge` | `edge`, `pyttsx3` or `pocket`: the backend tried first |
| `VOICE_AGENT_TTS_FALLBACKS` | `edge,pyttsx3` | Comma list of `edge`, `pyttsx3` or `pocket`, tried in order after the primary; a name equal to the primary is skipped. `none` means no fallbacks, so a failing primary gives no audio (an empty value also means none, but Windows shells cannot set one). Refused if `none` is mixed with names. For offline use: `VOICE_AGENT_TTS_PRIMARY=pyttsx3` with `VOICE_AGENT_TTS_FALLBACKS=none` |
| `VOICE_AGENT_STT_BACKEND` | `whisper` | `whisper` or `moonshine`; the backend the server transcribes with |
| `VOICE_AGENT_MOONSHINE_MODEL_DIR` | `models/stt/moonshine-tiny-en-int8` | Folder with the Moonshine model files |
| `VOICE_AGENT_BARGE_IN_LISTEN_S` | `8.0` | Seconds the app waits for you after an interruption before it goes back to what it was doing; extended while you speak. After a click on Speak, the turn ends when you click Stop; only if Stop never comes does the wait start, after 30 seconds |
| `VOICE_AGENT_WEB_SPEECH_PREVIEW` | `false` | Show the browser's Web Speech preview and let it answer a turn the server heard nothing in. Chrome sends that audio to Google, so it needs internet; only `1`, `true`, `yes` or `on` enable it |
| `VOICE_AGENT_AUDIO_OUTPUT` | `browser` | Where the agent's voice comes out: `browser` (the page plays it) or `host` (this machine's output device). See "Speakers on the host" |
| `VOICE_AGENT_HOST_OUTPUT` | `speakers` | With `host`: `speakers` (speech is ignored while they play, and Speak still works) or `headset` (speech interrupts as usual) |
| `VOICE_AGENT_VAD_TURN_END_MS` | `1400` | Milliseconds of silence after speech that end a turn. Counted in 30 ms frames of audio (47 at the default), not by the clock. A whole number above zero |
| `VOICE_AGENT_VAD_ONSET_FRAMES` | `2` | Consecutive 30 ms frames of speech that count as the start of speech, so a click does not interrupt the agent. A whole number above zero |
| `VOICE_AGENT_VAD_SPEECH_RMS` | `0.008` | The quietest frame, as RMS on a scale where full scale is 1, that can count as speech. Lower it for a quiet microphone; a value too low makes room noise start turns. From 0.001 (the detector's floor, -60 dBFS; a lower value would do nothing, so it is refused) to below 1 |

The provider, model, voice, cadence, microphone source, audio output and `host_output` can also be changed at runtime from the UI or with `POST /api/config`.

How long the server waits for the browser to report a clip played is `Settings.playback_ack_timeout_s` (30 seconds past the clip's estimated length). It has no environment variable.

## Optional local voices

Both optional backends are installed only through extras, so the base install and CI never need them.

- **Pocket TTS** (`pip install -e ".[pocket]"`): set `VOICE_AGENT_TTS_PRIMARY=pocket`. Each voice is cloned from `models/voices/<voice_id>.wav` on the CPU. A voice without a file speaks in `v-male`, with a warning. The model loads on first use. Its voice-cloning weights on Hugging Face (`kyutai/pocket-tts`) are gated: accept the licence on that page and log in with the Hugging Face CLI before first use. Without access the backend reports an error and the chain falls back to edge-tts or pyttsx3. Voice clips are never committed to this repository.
- **Moonshine STT** (`pip install -e ".[moonshine]"`): set `VOICE_AGENT_STT_BACKEND=moonshine`. Place the Moonshine Tiny English int8 model files (`preprocess.onnx`, `encode.int8.onnx`, `uncached_decode.int8.onnx`, `cached_decode.int8.onnx`, `tokens.txt`) in `models/stt/moonshine-tiny-en-int8`, or point `VOICE_AGENT_MOONSHINE_MODEL_DIR` at them. A local worker process runs the model on the CPU. After a failure the worker is stopped, and a new one starts on a later utterance once a 30-second cooldown has passed.

## Limitations and roadmap

- **Not offline by default.** The default primary voice is Edge TTS. See "What needs internet".
- **Answers need a local model.** Without a reachable model the app handles a few local commands, reads the closest passage of the book aloud for a question, and says so in the HUD. `models/Modelfile` is marked as not checked against an Ollama install on this project's machine, so check the model's reply before relying on it.
- **`AgentStateMachine` is not used by the web server.** Only the terminal demo uses it. The server's own audio path is `AudioHub`, with `SessionState` for the turns. The ring buffer is used by the web server only for the host's speakers.
- **The barge-in numbers do not cover the whole path.** See "Barge-in numbers" for what each one measures. `test_server_barge_in_latency_benchmark` in `tests/test_benchmarks.py` also times the server's own part: from an onset frame reaching `AudioHub` to the barge-in having run, median under 50 ms over 100 runs (0.18 ms on the author's machine).
- **No echo cancellation on the server.** In the browser the browser's own echo cancellation does the work; the host microphone has none, so with speakers it needs hands-free off. With the host's speakers, `host_output=speakers` ignores speech while they play instead. See "Talking to it" and "Speakers on the host".
- **The ring-buffer drain benchmark** (`test_atomic_ring_buffer_drain_latency_benchmark` in `tests/test_benchmarks.py`) asserts a median drain under 1 ms over 1,000 runs. It covers the buffer only.
- **Word times are estimates for most voices.** Edge TTS reports where each word starts (`WordBoundary`), and those times are used when there is one per word the sentence splitter found. Otherwise, and for every other voice, each word's start is placed in proportion to its characters over the clip's length (a WAV clip's from its header, an MP3's from the reading-rate estimate), so the highlight can be a few words off in a long sentence. The listening tab follows its own audio playhead through those times; other tabs follow the server's cursor, paced by the same times.
- **No authentication.** The server is meant for loopback use and rejects non-loopback Host headers. Do not expose it on a network.
- **One session.** One narration engine and connection manager serve all connected clients, but only one tab plays audio and records (see "One listening tab").
- **Sample content is themed on a Cyberpunk fan story.** The bundled story, character personas and voice names are fan material and are not affiliated with any rights holder. Voice reference clips are no longer tracked in this repository.
Candidate next steps: measure the whole path from speech to silence, the network and the output device's buffer included, and cancel echo on the server for the host microphone.

## License

MIT. See [LICENSE](LICENSE).
