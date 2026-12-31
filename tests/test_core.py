"""The formulas, pinned by hand-worked cases and by the numbers measured on the M5 Pro."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from roofline_lab import core

MEASURED_MODELS = [
    "qwen3:1.7b",
    "qwen3:8b",
    "ministral-3:14b",
    "gemma4:31b",
    "gpt-oss:20b",
    "gemma4:26b",
    "qwen3.6:35b-a3b",
]


def test_normalise_strips_architecture_prefix_but_keeps_general() -> None:
    raw = {
        "general.parameter_count": 7,
        "qwen3.block_count": 28,
        "qwen3.attention.head_count": 16,
    }
    assert core.normalise_model_info(raw) == {
        "general.parameter_count": 7,
        "block_count": 28,
        "attention.head_count": 16,
    }


def test_active_fraction_dense_model_reads_everything() -> None:
    assert core.active_fraction({"general.parameter_count": 1000}) == (1000.0, 1000.0, 1.0)


def test_active_fraction_without_parameter_count() -> None:
    assert core.active_fraction({}) == (0.0, 0.0, 1.0)


def test_active_fraction_moe_by_hand() -> None:
    # expert weights = 1 layer x 4 experts x 3 matrices x 5 x 10 = 600 of 1000 parameters.
    # 1 of 4 experts is used, so 600 x 3/4 = 450 parameters are skipped per token.
    mi = {
        "general.parameter_count": 1000,
        "expert_count": 4,
        "expert_used_count": 1,
        "block_count": 1,
        "embedding_length": 5,
        "expert_feed_forward_length": 10,
    }
    assert core.active_fraction(mi) == (1000.0, 550.0, 0.55)


def test_active_fraction_prefers_expert_feed_forward_length() -> None:
    mi = {
        "general.parameter_count": 1000,
        "expert_count": 4,
        "expert_used_count": 1,
        "block_count": 1,
        "embedding_length": 5,
        "expert_feed_forward_length": 10,
        "feed_forward_length": 2,
    }
    assert core.active_fraction(mi)[2] == 0.55
    del mi["expert_feed_forward_length"]
    # falls back to feed_forward_length: 1 x 4 x 3 x 5 x 2 = 120 expert parameters
    assert core.active_fraction(mi)[1] == 1000 - 120 * 0.75


def test_active_fraction_treats_implausible_expert_size_as_dense() -> None:
    mi = {
        "general.parameter_count": 100,
        "expert_count": 4,
        "block_count": 1,
        "embedding_length": 5,
        "feed_forward_length": 10,  # 600 expert parameters in a 100-parameter model
    }
    assert core.active_fraction(mi) == (100.0, 100.0, 1.0)


@pytest.mark.parametrize("model", MEASURED_MODELS)
def test_active_fraction_reproduces_measured_rows(
    model: str, model_infos: dict[str, dict], saved_rows: list[dict]
) -> None:
    saved = next(r for r in saved_rows if r["model"] == model)
    mi = core.normalise_model_info(model_infos[model]["model_info"])
    _, _, frac = core.active_fraction(mi)
    assert frac == saved["active_frac"]
    assert core.kind_of(frac) == saved["kind"]


@given(
    layers=st.integers(1, 200),
    n_exp=st.integers(1, 512),
    used=st.integers(1, 512),
    d_model=st.integers(1, 8192),
    d_exp=st.integers(1, 8192),
    extra=st.integers(1, 10**12),
)
def test_active_fraction_stays_between_zero_and_one(
    layers: int, n_exp: int, used: int, d_model: int, d_exp: int, extra: int
) -> None:
    used = min(used, n_exp)
    expert_params = layers * n_exp * 3 * d_model * d_exp
    mi = {
        "general.parameter_count": expert_params + extra,
        "expert_count": n_exp,
        "expert_used_count": used,
        "block_count": layers,
        "embedding_length": d_model,
        "expert_feed_forward_length": d_exp,
    }
    total, active, frac = core.active_fraction(mi)
    assert 0 < frac <= 1
    assert 0 < active <= total


def test_kind_of_threshold() -> None:
    assert core.kind_of(1.0) == "dense"
    assert core.kind_of(0.99) == "dense"
    assert core.kind_of(0.989) == "MoE"


def test_kv_bytes_per_token_by_hand() -> None:
    mi = {"block_count": 36, "attention.head_count_kv": 8, "attention.key_length": 128}
    # keys + values, 36 layers, 8 heads, 128 numbers per head, 2 bytes each (fp16)
    assert core.kv_bytes_per_token(mi) == 2 * 36 * 8 * 128 * 2
    assert core.kv_bytes_per_token(mi, 1.0) == 73728


def test_kv_bytes_per_token_falls_back_to_head_count_and_embedding() -> None:
    mi = {"block_count": 2, "attention.head_count": 4, "embedding_length": 64}
    # no kv head count: use head_count; no key_length: 64 / 4 = 16 numbers per head
    assert core.kv_bytes_per_token(mi) == 2 * 2 * 4 * 16 * 2


def test_kv_bytes_per_token_takes_the_largest_of_per_layer_head_counts() -> None:
    mi = {"block_count": 2, "attention.head_count_kv": [2, 8, 4], "attention.key_length": 10}
    assert core.kv_bytes_per_token(mi) == 2 * 2 * 8 * 10 * 2
    mi["attention.head_count_kv"] = []
    assert core.kv_bytes_per_token(mi) == 0


def test_kv_bytes_per_token_on_real_metadata(model_infos: dict[str, dict]) -> None:
    mi = core.normalise_model_info(model_infos["qwen3:8b"]["model_info"])
    assert core.kv_bytes_per_token(mi, 1.0) == 73728  # 72 KiB per token in fp8


def test_tokens_per_second_skips_responses_without_timing() -> None:
    responses = [
        {"eval_count": 100, "eval_duration": 2_000_000_000},
        {"eval_count": 100},
        {"eval_count": 0, "eval_duration": 5},
        {},
    ]
    assert core.tokens_per_second(responses, "eval_count", "eval_duration") == [50.0]


def test_build_row_uses_the_median_run() -> None:
    responses = [
        {"eval_count": 100, "eval_duration": 1_000_000_000, "prompt_eval_count": 10},
        {"eval_count": 100, "eval_duration": 2_000_000_000},
        {
            "eval_count": 100,
            "eval_duration": 4_000_000_000,
            "prompt_eval_count": 30,
            "prompt_eval_duration": 10_000_000,
        },
    ]
    row = core.build_row("m", 4_000_000_000, 0.5, "Q4_K_M", responses)
    assert row == {
        "model": "m",
        "kind": "MoE",
        "file": 4_000_000_000,
        "active_frac": 0.5,
        "bytes_per_tok": 2e9,
        "decode_tps": 50.0,  # median of 100, 50 and 25 tok/s
        "prefill_tps": 3000.0,
        "implied_gbps": 100.0,  # 2 GB per token x 50 tok/s
        "quant": "Q4_K_M",
    }


def test_build_row_without_any_timing_records_zero() -> None:
    row = core.build_row("m", 10, 1.0, "?", [{}])
    assert row["decode_tps"] == 0.0
    assert row["prefill_tps"] == 0.0
    assert row["implied_gbps"] == 0.0


def test_saved_rows_obey_the_row_formulas(saved_rows: list[dict]) -> None:
    for r in saved_rows:
        assert r["bytes_per_tok"] == r["file"] * r["active_frac"]
        assert r["implied_gbps"] == r["bytes_per_tok"] * r["decode_tps"] / 1e9


def test_calibration_uses_dense_models_above_3_gb(saved_rows: list[dict]) -> None:
    names = [r["model"] for r in core.calibration_rows(saved_rows)]
    assert names == ["qwen3:8b", "ministral-3:14b", "gemma4:31b"]


def test_calibration_falls_back_to_every_row() -> None:
    rows = [
        {"kind": "MoE", "bytes_per_tok": 9e9, "implied_gbps": 100.0},
        {"kind": "dense", "bytes_per_tok": 1e9, "implied_gbps": 300.0},
    ]
    assert core.calibration_rows(rows) == rows
    assert core.fit_bandwidth(rows) == (200.0 * 1e9, 2)


def test_fit_bandwidth_on_saved_rows(saved_rows: list[dict]) -> None:
    bw, n = core.fit_bandwidth(saved_rows)
    assert n == 3
    # the median of 272.19, 283.25 and 280.10 GB/s is the gemma4:31b row
    assert bw == 280.1027927660446 * 1e9


@given(st.lists(st.floats(1.0, 5000.0), min_size=1, max_size=12))
def test_fit_bandwidth_lies_within_the_implied_values(implied: list[float]) -> None:
    rows = [{"kind": "dense", "bytes_per_tok": 5e9, "implied_gbps": v} for v in implied]
    bw, n = core.fit_bandwidth(rows)
    assert n == len(rows)
    assert min(implied) * 1e9 <= bw <= max(implied) * 1e9


def test_predicted_tps_and_error_pct() -> None:
    assert core.predicted_tps(280e9, 5.6e9) == 50.0
    assert core.predicted_tps(280e9, 0) == 0
    assert core.error_pct(45.0, 50.0) == -10.0
    assert core.error_pct(45.0, 0) == 0


@given(st.floats(1e9, 1e13), st.floats(1e6, 1e12))
def test_prediction_times_bytes_gives_back_the_bandwidth(bw: float, bytes_per_tok: float) -> None:
    assert core.predicted_tps(bw, bytes_per_tok) * bytes_per_tok == pytest.approx(bw)
