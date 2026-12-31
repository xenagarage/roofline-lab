"""A small Ollama HTTP client built on the standard library."""

from __future__ import annotations

import json
import urllib.request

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
        req = urllib.request.Request(
            self.host + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
            method="POST" if body is not None else "GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def installed(self) -> dict[str, int]:
        """Installed model names mapped to their file size in bytes."""
        return {m["name"]: m["size"] for m in self.call("/api/tags")["models"]}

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
