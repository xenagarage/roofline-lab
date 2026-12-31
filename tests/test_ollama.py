"""The HTTP client, with urllib's urlopen replaced by a fake. No request leaves the process."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from typing import Any

import pytest

from roofline_lab.errors import RooflineError
from roofline_lab.ollama import PROMPT, OllamaClient


class FakeResponse(io.BytesIO):
    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class Recorder:
    """Replaces urlopen: records the request, then answers or raises."""

    def __init__(self, answer: Any = None, error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.requests: list[tuple[urllib.request.Request, float]] = []

    def __call__(self, req: urllib.request.Request, timeout: float) -> FakeResponse:
        self.requests.append((req, timeout))
        if self.error is not None:
            raise self.error
        raw = self.answer if isinstance(self.answer, bytes) else json.dumps(self.answer).encode()
        return FakeResponse(raw)


@pytest.fixture
def urlopen(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(urllib.request, "urlopen", recorder)
    return recorder


def test_installed_sends_a_get_with_the_timeout(urlopen: Recorder) -> None:
    urlopen.answer = {"models": [{"name": "a", "size": 1}, {"name": "b", "size": 2}]}
    client = OllamaClient("http://example.test:1234/", timeout=7.5)
    assert client.installed() == {"a": 1, "b": 2}
    req, timeout = urlopen.requests[0]
    assert req.full_url == "http://example.test:1234/api/tags"
    assert req.get_method() == "GET"
    assert timeout == 7.5


def test_installed_rejects_an_unexpected_answer(urlopen: Recorder) -> None:
    urlopen.answer = {"models": [{"name": "a"}]}
    with pytest.raises(RooflineError, match="did not list models"):
        OllamaClient().installed()


def test_generate_uses_a_fixed_seed_and_temperature_zero(urlopen: Recorder) -> None:
    urlopen.answer = {"eval_count": 3}
    assert OllamaClient().generate("qwen3:8b", 128) == {"eval_count": 3}
    req, _ = urlopen.requests[0]
    assert req.get_method() == "POST"
    assert req.full_url == "http://localhost:11434/api/generate"
    assert isinstance(req.data, bytes)
    assert json.loads(req.data) == {
        "model": "qwen3:8b",
        "prompt": PROMPT,
        "stream": False,
        "think": False,
        "keep_alive": "5m",
        "options": {"num_predict": 128, "temperature": 0, "seed": 1},
    }


def test_info_posts_the_model_name(urlopen: Recorder) -> None:
    urlopen.answer = {"details": {}, "model_info": {}}
    OllamaClient().info("m")
    req, _ = urlopen.requests[0]
    assert req.full_url.endswith("/api/show")
    assert isinstance(req.data, bytes)
    assert json.loads(req.data) == {"model": "m"}


def test_http_error_names_the_status_and_the_server_message(urlopen: Recorder) -> None:
    urlopen.error = urllib.error.HTTPError(
        "http://x/api/show", 404, "Not Found", {}, io.BytesIO(b'{"error":"model not found"}')
    )
    with pytest.raises(RooflineError, match=r"HTTP 404 for /api/show: .*model not found"):
        OllamaClient().info("nope")


def test_connection_refused_asks_whether_the_server_runs(urlopen: Recorder) -> None:
    urlopen.error = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    with pytest.raises(RooflineError, match=r"cannot reach Ollama at http://localhost:11434"):
        OllamaClient().installed()


@pytest.mark.parametrize(
    "error", [TimeoutError("timed out"), urllib.error.URLError(TimeoutError("timed out"))]
)
def test_timeouts_name_the_limit(urlopen: Recorder, error: Exception) -> None:
    urlopen.error = error
    with pytest.raises(RooflineError, match=r"within 3 s \(see --timeout\)"):
        OllamaClient(timeout=3).generate("m", 8)


def test_non_json_answer(urlopen: Recorder) -> None:
    urlopen.answer = b"<html>proxy error</html>"
    with pytest.raises(RooflineError, match="did not answer with JSON"):
        OllamaClient().installed()


def test_json_that_is_not_an_object(urlopen: Recorder) -> None:
    urlopen.answer = [1, 2]
    with pytest.raises(RooflineError, match="not an object"):
        OllamaClient().installed()
