"""A server on this machine is reached directly, whatever proxy the environment names; any other host still honours it.

Unlike the other client tests these use real sockets on 127.0.0.1: the claim is about which socket the client opens.
"""

import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from voice_agent.llm.client import LLMClient, _is_loopback

BODY = b'data: {"choices": [{"delta": {"content": "hello there"}}]}\n\ndata: [DONE]\n\n'
MESSAGES = [{"role": "user", "content": "hi"}]
PROXY_VARIABLES = ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")


class Recorder(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), RecorderHandler)
        self.paths: list[str] = []

    @property
    def port(self) -> int:
        return int(self.server_address[1])


class RecorderHandler(BaseHTTPRequestHandler):
    server: Recorder

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        self.server.paths.append(self.path)  # a proxy is sent the whole URL, a server only the path
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY)

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def servers(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Recorder, Recorder]]:
    """(the server, the proxy the environment names)."""
    target, proxy = Recorder(), Recorder()
    threads = [threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True) for s in (target, proxy)]
    for thread in threads:
        thread.start()
    for name in PROXY_VARIABLES:
        monkeypatch.setenv(name, f"http://127.0.0.1:{proxy.port}")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    yield target, proxy
    for server in (target, proxy):
        server.shutdown()
        server.server_close()


async def reply(base_url: str) -> str:
    client = LLMClient(base_url=base_url, provider="custom")
    return "".join([token async for token in client.stream_generate(MESSAGES)])


async def test_a_server_on_loopback_is_reached_directly_even_when_a_proxy_is_set(servers: tuple[Recorder, Recorder]) -> None:
    target, proxy = servers

    assert await reply(f"http://127.0.0.1:{target.port}/v1") == "hello there"

    assert target.paths == ["/v1/chat/completions"]
    assert proxy.paths == []


async def test_another_host_still_goes_through_the_proxy_the_environment_names(servers: tuple[Recorder, Recorder]) -> None:
    target, proxy = servers

    assert await reply("http://llm.example.invalid:81/v1") == "hello there"

    assert proxy.paths == ["http://llm.example.invalid:81/v1/chat/completions"]
    assert target.paths == []


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8080/v1", True),
        ("http://localhost:11434/v1", True),
        ("http://LOCALHOST/v1", True),
        ("http://[::1]:8080/v1", True),
        ("https://api.openai.com/v1", False),
        ("http://127.0.0.1.evil.test/v1", False),
        ("http://notlocalhost/v1", False),
        ("http://192.168.1.5:11434/v1", False),
        ("not a url", False),
        ("http://[bad/v1", False),
    ],
)
def test_which_urls_count_as_this_machine(url: str, expected: bool) -> None:
    assert _is_loopback(url) is expected
