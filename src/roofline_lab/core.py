"""The arithmetic of the roofline model. Pure functions, no I/O.

Decode (generating one token at a time) is limited by memory bandwidth: for every
new token the hardware has to read every weight that token uses. So

    tokens per second  ~=  memory bandwidth  /  bytes read per token
"""

from __future__ import annotations

import statistics

# A model whose active fraction is below this is reported as mixture-of-experts.
MOE_FRACTION_LIMIT = 0.99

# The bandwidth fit uses dense models that read more than this many bytes per token.
CALIBRATION_MIN_BYTES = 3e9


def normalise_model_info(model_info: dict) -> dict:
    """Strip the architecture prefix from GGUF metadata keys.

    `qwen3.block_count` becomes `block_count`; keys under `general.` keep their name."""
    return {
        k.split(".", 1)[-1] if not k.startswith("general.") else k: v
        for k, v in model_info.items()
    }


def active_fraction(mi: dict) -> tuple[float, float, float]:
    """Return (total_params, active_params, fraction) using GGUF metadata.

    For MoE models: expert weights = layers x experts x 3 matrices x d_model x d_expert.
    Only expert_used_count of expert_count experts are read per token; everything else
    (attention, shared experts, embeddings, router) is read every time."""
    total = float(mi.get("general.parameter_count") or 0)
    n_exp = mi.get("expert_count")
    if not total or not n_exp:
        return total, total, 1.0
    used = mi.get("expert_used_count", 1)
    layers = mi.get("block_count", 0)
    d_model = mi.get("embedding_length", 0)
    d_exp = mi.get("expert_feed_forward_length") or mi.get("feed_forward_length", 0)
    expert_params = layers * n_exp * 3 * d_model * d_exp
    if not (0 < expert_params < total):
        return total, total, 1.0
    active = total - expert_params * (1 - used / n_exp)
    return total, active, active / total


def kind_of(fraction: float) -> str:
    """Label a model by how much of its file it reads per token."""
    return "MoE" if fraction < MOE_FRACTION_LIMIT else "dense"


def kv_bytes_per_token(mi: dict, kv_bytes: float = 2.0) -> float:
    """Upper bound on KV cache bytes per context token: keys and values in every layer."""
    layers = mi.get("block_count", 0)
    kv_heads = mi.get("attention.head_count_kv") or mi.get("attention.head_count", 0)
    if isinstance(kv_heads, list):  # per-layer lists in some architectures
        kv_heads = max(kv_heads) if kv_heads else 0
    head_dim = mi.get("attention.key_length") or (
        mi.get("embedding_length", 0) / max(mi.get("attention.head_count", 1) or 1, 1)
    )
    return 2 * layers * kv_heads * head_dim * kv_bytes  # keys + values


def tokens_per_second(responses: list[dict], count_key: str, duration_key: str) -> list[float]:
    """Speed of each Ollama response that reports both a token count and a duration (ns)."""
    return [
        r[count_key] / (r[duration_key] / 1e9)
        for r in responses
        if r.get(count_key) and r.get(duration_key)
    ]


def build_row(model: str, size: int, fraction: float, quant: str, responses: list[dict]) -> dict:
    """Turn the timed responses for one model into a result row."""
    decode = tokens_per_second(responses, "eval_count", "eval_duration")
    prefill = tokens_per_second(responses, "prompt_eval_count", "prompt_eval_duration")
    bytes_per_tok = size * fraction
    tps = statistics.median(decode) if decode else 0.0
    return {
        "model": model,
        "kind": kind_of(fraction),
        "file": size,
        "active_frac": fraction,
        "bytes_per_tok": bytes_per_tok,
        "decode_tps": tps,
        "prefill_tps": statistics.median(prefill) if prefill else 0.0,
        "implied_gbps": bytes_per_tok * tps / 1e9,
        "quant": quant,
    }


def calibration_rows(rows: list[dict]) -> list[dict]:
    """Rows the bandwidth fit uses.

    Calibrate on the dense models above 3 GB: small models are dominated by fixed
    per-token overheads, and MoE models pay extra for routing and small matmuls.
    If no row qualifies, every row is used."""
    return [
        r for r in rows if r["kind"] == "dense" and r["bytes_per_tok"] > CALIBRATION_MIN_BYTES
    ] or rows


def fit_bandwidth(rows: list[dict]) -> tuple[float, int]:
    """Return (effective bandwidth in bytes per second, number of rows it was fitted on)."""
    calib = calibration_rows(rows)
    return statistics.median(r["implied_gbps"] for r in calib) * 1e9, len(calib)


def predicted_tps(bandwidth: float, bytes_per_tok: float) -> float:
    """Decode speed the roofline predicts for a model that reads bytes_per_tok per token."""
    return bandwidth / bytes_per_tok if bytes_per_tok else 0


def error_pct(measured: float, predicted: float) -> float:
    """Signed gap between measured and predicted speed, in percent of the prediction."""
    return (measured - predicted) / predicted * 100 if predicted else 0
