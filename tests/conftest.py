"""Shared fixtures. Every test runs offline: no Ollama server, no model, no GPU."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data"
RESULTS = REPO / "results-m5pro.json"


@pytest.fixture(scope="session")
def saved_rows() -> list[dict]:
    """The rows measured on the M5 Pro, as committed in results-m5pro.json."""
    return json.loads(RESULTS.read_text())["rows"]


@pytest.fixture(scope="session")
def model_infos() -> dict[str, dict]:
    """`/api/show` metadata for the seven measured models (scalar architecture fields only),
    read from the Ollama install that produced results-m5pro.json."""
    return json.loads((DATA / "model-info-m5pro.json").read_text())


class FakeClient:
    """Stands in for OllamaClient. Answers from fixed data and records every call."""

    host = "http://fake"

    def __init__(
        self,
        infos: dict[str, dict] | None = None,
        sizes: dict[str, int] | None = None,
        responses: list[dict] | None = None,
        fail_on_call: int | None = None,
    ) -> None:
        self.infos = infos or {}
        self.sizes = sizes or {}
        self.responses = responses or [{"eval_count": 100, "eval_duration": 2_000_000_000}]
        self.fail_on_call = fail_on_call
        self.generate_calls: list[tuple[str, int]] = []
        self._lock = threading.Lock()

    def installed(self) -> dict[str, int]:
        return dict(self.sizes)

    def info(self, model: str) -> dict:
        return self.infos.get(model, {})

    def generate(self, model: str, num_predict: int) -> dict:
        with self._lock:
            self.generate_calls.append((model, num_predict))
            n = len(self.generate_calls)
        if self.fail_on_call is not None and n >= self.fail_on_call:
            raise RuntimeError("fake server failure")
        return self.responses[(n - 1) % len(self.responses)]


@pytest.fixture
def fake_client_cls() -> type[FakeClient]:
    return FakeClient
