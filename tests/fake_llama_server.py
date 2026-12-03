"""A stand-in for `llama-server`, run as a script by the tests. Standard library only, no model.

It takes the flags the supervisor passes (`-m`, `--host`, `--port`, `--no-webui`, `-lv`, and whatever the manifest adds)
and reads the bearer key from `LLAMA_API_KEY`, as the real server does. It answers `GET /health` and
`POST /v1/chat/completions` (streamed or not) and refuses a request with the wrong key.

Environment switches, all optional:
    FAKE_LLAMA_EXIT_CODE       exit with this code at once, before listening
    FAKE_LLAMA_HEALTH_DELAY_S  answer /health with 503 for this many seconds after start
    FAKE_LLAMA_CRASH_AFTER     exit with code 7, a moment after sending the Nth chat reply (the warm-up is the first)
    FAKE_LLAMA_SPAWN_LOG       append one line to this file each time the script starts
    FAKE_LLAMA_REPLY           the text the chat reply carries (default "Fake answer.")
"""

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STARTED = time.monotonic()
REPLY = os.environ.get("FAKE_LLAMA_REPLY", "Fake answer.")
CRASH_AFTER = int(os.environ.get("FAKE_LLAMA_CRASH_AFTER", "0"))
HEALTH_DELAY_S = float(os.environ.get("FAKE_LLAMA_HEALTH_DELAY_S", "0"))
CRASH_DELAY_S = 0.3


def _crash() -> None:
    print("fake llama-server: crashing on purpose", flush=True)
    os._exit(7)


class Handler(BaseHTTPRequestHandler):
    server: "FakeServer"

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()

    def do_GET(self) -> None:
        if self.path != "/health":
            self._send(404, b"{}")
        elif time.monotonic() - STARTED < HEALTH_DELAY_S:
            self._send(503, b'{"error":{"message":"Loading model","code":503}}')
        else:
            self._send(200, b'{"status":"ok"}')  # like the real server, health needs no key

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send(404, b"{}")
            return
        if self.headers.get("Authorization") != f"Bearer {self.server.key}":
            self._send(401, b'{"error":{"message":"Invalid API Key","code":401}}')
            return
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        if request.get("stream"):
            events = [{"choices": [{"delta": {"content": word}}]} for word in (REPLY[:5], REPLY[5:])]
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            self._send(200, body.encode(), "text/event-stream")
        else:
            reply = {"choices": [{"message": {"role": "assistant", "content": REPLY}, "finish_reason": "stop"}]}
            self._send(200, json.dumps(reply).encode())
        self.server.replies += 1
        if CRASH_AFTER and self.server.replies >= CRASH_AFTER:
            # A moment later, not at once: the supervisor must see a server that answered its warm-up and was running.
            threading.Timer(CRASH_DELAY_S, _crash).start()

    def log_message(self, format: str, *args: object) -> None:
        pass  # like the real server at its default verbosity, nothing about the request is logged


class FakeServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], key: str) -> None:
        super().__init__(address, Handler)
        self.key = key
        self.replies = 0


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-m", dest="model", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    arguments, _ignored = parser.parse_known_args()
    spawn_log = os.environ.get("FAKE_LLAMA_SPAWN_LOG")
    if spawn_log:
        with open(spawn_log, "a", encoding="utf-8") as log:
            log.write("started\n")
    exit_code = os.environ.get("FAKE_LLAMA_EXIT_CODE")
    if exit_code:
        print("fake llama-server: refusing to start", flush=True)
        return int(exit_code)
    print(f"fake llama-server: loaded {os.path.basename(arguments.model)}", flush=True)
    server = FakeServer((arguments.host, arguments.port), os.environ.get("LLAMA_API_KEY", ""))
    print(f"fake llama-server: listening on http://{arguments.host}:{server.server_address[1]}", flush=True)
    server.serve_forever(poll_interval=0.05)
    return 0


if __name__ == "__main__":
    sys.exit(main())
