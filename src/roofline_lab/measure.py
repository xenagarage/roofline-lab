"""Measurements that need a running Ollama server (or a fake client in tests)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from typing import Protocol

from roofline_lab import core

log = logging.getLogger(__name__)

WARMUP_TOKENS = 8


class Client(Protocol):
    """What the measurements need from an Ollama client. Tests pass a fake."""

    def info(self, model: str) -> dict: ...

    def generate(self, model: str, num_predict: int) -> dict: ...


def model_info(client: Client, model: str) -> tuple[dict, dict]:
    """Return (details, normalised GGUF metadata) for a model."""
    d = client.info(model)
    return d.get("details", {}), core.normalise_model_info(d.get("model_info", {}))


def measure(client: Client, model: str, size: int, runs: int, tokens: int) -> dict:
    """Time `runs` completions of `tokens` tokens and return one result row."""
    details, mi = model_info(client, model)
    _, _, frac = core.active_fraction(mi)
    warm_up(client, model)
    responses = [client.generate(model, tokens) for _ in range(runs)]
    row = core.build_row(model, size, frac, details.get("quantization_level", "?"), responses)
    if not row["decode_tps"]:
        log.warning("%s: no response reported decode timing, so its speed is recorded as 0", model)
    return row


def user_levels(max_users: int) -> Iterator[int]:
    """1, 2, 4, ... up to and including max_users."""
    n = 1
    while n <= max_users:
        yield n
        n *= 2


def parallel_point(client: Client, model: str, users: int, tokens: int) -> tuple[float, int]:
    """Send `users` requests at once. Return (wall seconds, tokens generated in total).

    If any request fails, the first failure is raised and the point is not reported."""
    results: list[dict] = []
    errors: list[Exception] = []

    def one() -> None:
        try:
            results.append(client.generate(model, tokens))
        except Exception as e:  # re-raised in the calling thread after the join
            errors.append(e)

    threads = [threading.Thread(target=one) for _ in range(users)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if errors:
        log.debug("%d of %d parallel requests failed", len(errors), users)
        raise errors[0]
    return wall, sum(r.get("eval_count", 0) for r in results)


def warm_up(client: Client, model: str) -> None:
    """Load the model into memory with one short request."""
    client.generate(model, WARMUP_TOKENS)


def parallel_sweep(client: Client, model: str, max_users: int, tokens: int) -> Iterator[dict]:
    """Yield one row per user level (1, 2, 4, ...) as soon as that level is measured."""
    for n in user_levels(max_users):
        wall, toks = parallel_point(client, model, n, tokens)
        yield {
            "users": n,
            "wall_s": wall,
            "total_tps": toks / wall,
            "per_user_tps": toks / wall / n,
        }
