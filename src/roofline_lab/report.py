"""Text tables and result files. Formatting only; the numbers come from `core`."""

from __future__ import annotations

import json

from roofline_lab import core

MODELS_HEADER = f"{'model':<24}{'file':>9}{'params':>9}{'active':>9}{'reads/token':>13}  type"
PARALLEL_HEADER = f"{'users':>6}{'wall time':>11}{'total tok/s':>13}{'per-user tok/s':>16}"
PARALLEL_FOOTER = (
    "If total tok/s climbs while wall time barely moves, the server is batching:",
    "the weights are read once per step and shared by every user in the batch.",
    "If total tok/s stays flat, requests are queued one after another"
    " (check OLLAMA_NUM_PARALLEL).",
)


def gb(x: float) -> str:
    """Bytes as decimal gigabytes with one decimal place."""
    return f"{x / 1e9:.1f} GB"


def models_row(name: str, size: int, total: float, active: float, frac: float) -> str:
    """One line of the `models` table."""
    return (
        f"{name:<24}{gb(size):>9}{total / 1e9:>8.1f}B{active / 1e9:>8.1f}B"
        f"{gb(size * frac):>13}  {core.kind_of(frac)}"
    )


def report_lines(rows: list[dict], spec_gbps: float | None) -> tuple[list[str], float]:
    """Return the prediction table as lines, and the fitted bandwidth in bytes per second."""
    bw, n_calib = core.fit_bandwidth(rows)
    lines = [
        "",
        f"{'model':<22}{'type':>6}{'reads/tok':>11}{'measured':>11}{'predicted':>11}"
        f"{'error':>8}{'implied BW':>13}",
    ]
    for r in sorted(rows, key=lambda r: -r["decode_tps"]):
        pred = core.predicted_tps(bw, r["bytes_per_tok"])
        err = core.error_pct(r["decode_tps"], pred)
        lines.append(
            f"{r['model']:<22}{r['kind']:>6}{gb(r['bytes_per_tok']):>11}"
            f"{r['decode_tps']:>9.1f}/s{pred:>9.1f}/s{err:>+7.0f}%{r['implied_gbps']:>8.0f} GB/s"
        )
    lines.append("")
    lines.append(
        f"Fitted on {n_calib} dense model(s): "
        f"about {bw / 1e9:.0f} GB/s of effective memory bandwidth."
    )
    if spec_gbps:
        lines.append(
            f"That's {bw / 1e9 / spec_gbps * 100:.0f}% of the {spec_gbps:.0f} GB/s "
            "you gave as the chip's spec."
        )
    fast = max(rows, key=lambda r: r["decode_tps"] if r["kind"] == "MoE" else 0)
    if fast["kind"] == "MoE":
        lines.append(
            f"Note {fast['model']}: a {gb(fast['file'])} file "
            f"that reads only {gb(fast['bytes_per_tok'])} per token."
        )
    return lines, bw


def parallel_row(row: dict) -> str:
    """One line of the `parallel` table."""
    return (
        f"{row['users']:>6}{row['wall_s']:>10.1f}s"
        f"{row['total_tps']:>13.1f}{row['per_user_tps']:>16.1f}"
    )


def kv_lines(model: str, per_tok: float, tokens: int, users: int, fp8: bool) -> list[str]:
    """The `kv` answer: bytes per token, then the total for a context length and user count."""
    total = per_tok * tokens * users
    return [
        f"{model}: {per_tok / 1024:.0f} KiB of KV cache per token ({'fp8' if fp8 else 'fp16'})",
        f"{tokens:,} tokens x {users} user(s) = {gb(total)}",
        "Note: models with sliding-window or linear-attention layers need less than "
        "this upper bound.",
    ]


def load_rows(path: str) -> list[dict]:
    """Read the rows of a result file written by `run --json`."""
    with open(path) as f:
        return json.load(f)["rows"]


def save_rows(path: str, bandwidth: float, rows: list[dict]) -> None:
    """Write a result file: the fitted bandwidth in GB/s and one row per model."""
    with open(path, "w") as f:
        json.dump({"bandwidth_gbps": bandwidth / 1e9, "rows": rows}, f, indent=2)
