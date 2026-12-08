"""Check Gemini TCP keepalive through both supported HTTP backends."""

import importlib
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from google import genai

from arc_agi_benchmarking.adapters import gemini_http
from arc_agi_benchmarking.adapters.gemini import GeminiAdapter
from arc_agi_benchmarking.schemas import ModelConfig, ModelPricing


@pytest.fixture(autouse=True)
def clear_keepalive_cache():
    gemini_http._keepalive_socket_options.cache_clear()
    yield
    gemini_http._keepalive_socket_options.cache_clear()


@pytest.mark.parametrize("idle_name", ["TCP_KEEPIDLE", "TCP_KEEPALIVE", None])
def test_keepalive_options_support_platform_socket_constants(monkeypatch, idle_name):
    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def setsockopt(self, *_args):
            pass

    constants = {
        "SOL_SOCKET": 1,
        "SO_KEEPALIVE": 2,
        "IPPROTO_TCP": 3,
        "AF_INET": 4,
        "SOCK_STREAM": 5,
        "socket": lambda *_: Probe(),
    }
    expected = [(1, 2, 1)]
    if idle_name:
        constants.update({idle_name: 6, "TCP_KEEPINTVL": 7, "TCP_KEEPCNT": 8})
        expected += [(3, 6, 60), (3, 7, 15), (3, 8, 4)]
    monkeypatch.setattr(gemini_http, "socket", SimpleNamespace(**constants))

    assert gemini_http._keepalive_socket_options() == tuple(expected)


@pytest.mark.parametrize("reject_keepalive", [False, True])
def test_rejected_socket_options_do_not_break_client_setup(
    monkeypatch, reject_keepalive
):
    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def setsockopt(self, level, option, value):
            if reject_keepalive or level == socket.IPPROTO_TCP:
                raise OSError("Unsupported socket option")

    monkeypatch.setattr(socket, "socket", lambda *_: Probe())
    expected = (
        () if reject_keepalive else ((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),)
    )
    assert gemini_http._keepalive_socket_options() == expected
    if reject_keepalive:
        monkeypatch.setattr(gemini_http, "getproxies", dict)
        assert gemini_http.gemini_http_client_args() == {}


@pytest.mark.parametrize("backend", [None, "auto", "httpx2", "httpx"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("use_proxy", [False, True])
def test_sdk_requests_apply_keepalive_and_preserve_routing(
    monkeypatch, backend, stream, use_proxy
):
    if backend is None:
        monkeypatch.delenv("GOOGLE_GENAI_HTTP_CLIENT", raising=False)
    else:
        monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", backend)
    # Keep loopback tests independent of the host's proxy configuration.
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(gemini_http, "getproxies", dict)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("TEST_GEMINI_KEY", "test-key")
    selected_backend = "httpx" if backend == "httpx" else "httpx2"
    core_name = "httpcore" if selected_backend == "httpx" else "httpcore2"
    core = importlib.import_module(f"{core_name}._backends.sync")
    connect = core.SyncBackend.connect_tcp
    sockets = []
    requests = []

    def inspect_socket(self, *args, **kwargs):
        connection = connect(self, *args, **kwargs)
        sock = connection.get_extra_info("socket")
        settings = {"enabled": sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE)}
        idle = getattr(socket, "TCP_KEEPIDLE", getattr(socket, "TCP_KEEPALIVE", None))
        if idle is not None:
            settings["idle"] = sock.getsockopt(socket.IPPROTO_TCP, idle)
        for name in ("TCP_KEEPINTVL", "TCP_KEEPCNT"):
            if hasattr(socket, name):
                settings[name] = sock.getsockopt(
                    socket.IPPROTO_TCP, getattr(socket, name)
                )
        sockets.append(settings)
        return connection

    monkeypatch.setattr(core.SyncBackend, "connect_tcp", inspect_socket)
    response = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [{"text": "[[1]]"}],
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 2,
            "candidatesTokenCount": 1,
            "thoughtsTokenCount": 0,
            "totalTokenCount": 3,
        },
    }

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, dict(self.headers), json.loads(body)))
            payload = json.dumps(response)
            content_type = "application/json"
            if stream:
                payload = f"data: {payload}\n\n"
                content_type = "text/event-stream"
            data = payload.encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    if use_proxy:
        proxy = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("HTTP_PROXY", proxy)
        monkeypatch.setenv("NO_PROXY", "")
        monkeypatch.setattr(gemini_http, "getproxies", lambda: {"http": proxy})
    client_factory = genai.Client
    clients = []

    def create_client(**kwargs):
        kwargs["http_options"].base_url = (
            "http://gemini.invalid"
            if use_proxy
            else f"http://127.0.0.1:{server.server_port}"
        )
        client = client_factory(**kwargs)
        clients.append(client)
        return client

    config = ModelConfig(
        name="test-gemini",
        model_name="models/test-model",
        provider="gemini",
        api_key_env="TEST_GEMINI_KEY",
        pricing=ModelPricing(date="", input=0, output=0),
        kwargs={
            "stream": stream,
            "max_output_tokens": 100,
            "http_options": {"timeout": 10000},
        },
    )
    try:
        with (
            patch(
                "arc_agi_benchmarking.adapters.provider.read_models_config",
                return_value=config,
            ),
            patch(
                "arc_agi_benchmarking.adapters.gemini.genai.Client",
                side_effect=create_client,
            ),
        ):
            adapter = GeminiAdapter(
                "test-gemini", request_limiter=Mock(acquire=Mock(return_value=0))
            )
        attempt = adapter.make_prediction("Solve the grid", pair_index=0)
        assert attempt.answer == [[1]]
        assert sockets and all(bool(s["enabled"]) is not use_proxy for s in sockets)
        for settings in [] if use_proxy else sockets:
            if "idle" in settings:
                assert settings["idle"] == 60
            if "TCP_KEEPINTVL" in settings:
                assert settings["TCP_KEEPINTVL"] == 15
            if "TCP_KEEPCNT" in settings:
                assert settings["TCP_KEEPCNT"] == 4
        assert len(requests) == 1
        path, headers, body = requests[0]
        assert path.startswith(
            "http://gemini.invalid/v1beta/" if use_proxy else "/v1beta/"
        )
        assert ("streamGenerateContent" in path) is stream
        assert headers["X-Server-Timeout"] == "10"
        assert body["generationConfig"]["maxOutputTokens"] == 100
        assert "socket_options" not in json.dumps(body)
    finally:
        for client in clients:
            client.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
