"""A small Ollama HTTP client built on the standard library."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request

from roofline_lab.errors import RooflineError

log = logging.getLogger(__name__)

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_TIMEOUT = 600.0

PROMPT = (
    "Write a detailed, plain-English explanation of how a refrigerator moves heat from inside "
    "the box to the room. Cover the compressor, condenser, expansion valve and evaporator."
)


class OllamaClient:
    """Talks to one Ollama server. Every request carries a timeout."""

    def __init__(self, host: str = DEFAULT_HOST, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout

    def call(self, path: str, body: dict | None = None) -> dict:
        """Send one request and return the decoded JSON object.

        Raises RooflineError when the server cannot be reached, answers with an HTTP
        error, or answers with something that is not a JSON object."""
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
            method="POST" if body is not None else "GET",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace").strip()[:200]
            raise RooflineError(f"Ollama answered HTTP {e.code} for {path}: {detail}") from e
        except TimeoutError as e:
            raise RooflineError(
                f"no answer from {self.host}{path} within {self.timeout:g} s (see --timeout)"
            ) from e
        except (urllib.error.URLError, OSError) as e:
            reason = getattr(e, "reason", e)
            if isinstance(reason, TimeoutError):
                raise RooflineError(
                    f"no answer from {self.host}{path} within {self.timeout:g} s (see --timeout)"
                ) from e
            raise RooflineError(
                f"cannot reach Ollama at {self.host}: {reason}. Is `ollama serve` running?"
            ) from e
        log.debug("%s %s took %.2f s", req.get_method(), path, time.perf_counter() - t0)
        try:
            data = json.loads(raw)
        except ValueError as e:
            raise RooflineError(f"{self.host}{path} did not answer with JSON") from e
        if not isinstance(data, dict):
            raise RooflineError(f"{self.host}{path} answered with JSON that is not an object")
        return data

    def installed(self) -> dict[str, int]:
        """Installed model names mapped to their file size in bytes."""
        try:
            return {m["name"]: m["size"] for m in self.call("/api/tags")["models"]}
        except (KeyError, TypeError) as e:
            raise RooflineError(
                f"{self.host}/api/tags did not list models in the expected form"
            ) from e

    def info(self, model: str) -> dict:
        """Raw `/api/show` answer: `details` and the GGUF `model_info` metadata."""
        return self.call("/api/show", {"model": model})

    def generate(self, model: str, num_predict: int, prompt: str = PROMPT) -> dict:
        """One non-streaming completion with a fixed seed and temperature 0."""
        return self.call(
            "/api/generate",
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "keep_alive": "5m",
                "options": {"num_predict": num_predict, "temperature": 0, "seed": 1},
            },
        )
