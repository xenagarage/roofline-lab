"""Measurement code paths, driven by a fake client in place of an Ollama server."""

from __future__ import annotations

import logging

import pytest

from roofline_lab import measure

from .conftest import FakeClient


def test_model_info_normalises_metadata(model_infos: dict[str, dict]) -> None:
    client = FakeClient(infos=model_infos)
    details, mi = measure.model_info(client, "qwen3.6:35b-a3b")
    assert details == {"quantization_level": "Q4_K_M"}
    assert mi["expert_count"] == 256
    assert mi["general.parameter_count"] == 35505251456


def test_model_info_of_an_unknown_model_is_empty() -> None:
    assert measure.model_info(FakeClient(), "nope") == ({}, {})


def test_measure_warms_up_then_times_each_run(model_infos: dict[str, dict]) -> None:
    client = FakeClient(
        infos=model_infos,
        responses=[{"eval_count": 128, "eval_duration": 2_000_000_000}],
    )
    row = measure.measure(client, "qwen3:8b", 5_225_388_164, runs=3, tokens=128)
    assert client.generate_calls == [("qwen3:8b", 8)] + [("qwen3:8b", 128)] * 3
    assert row["kind"] == "dense"
    assert row["quant"] == "Q4_K_M"
    assert row["decode_tps"] == 64.0
    assert row["bytes_per_tok"] == 5_225_388_164
    assert row["implied_gbps"] == 5_225_388_164 * 64.0 / 1e9


def test_measure_applies_the_active_fraction(
    model_infos: dict[str, dict], saved_rows: list[dict]
) -> None:
    saved = next(r for r in saved_rows if r["model"] == "gemma4:26b")
    row = measure.measure(FakeClient(infos=model_infos), "gemma4:26b", saved["file"], 1, 16)
    assert row["kind"] == "MoE"
    assert row["bytes_per_tok"] == saved["bytes_per_tok"]


def test_measure_warns_when_no_run_reports_timing(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient(responses=[{}])
    with caplog.at_level(logging.WARNING, logger="roofline_lab"):
        row = measure.measure(client, "m", 100, runs=2, tokens=4)
    assert row["decode_tps"] == 0.0
    assert row["quant"] == "?"
    assert "no response reported decode timing" in caplog.text


@pytest.mark.parametrize(
    ("max_users", "levels"),
    [(1, [1]), (2, [1, 2]), (5, [1, 2, 4]), (8, [1, 2, 4, 8]), (0, [])],
)
def test_user_levels_double_up_to_the_maximum(max_users: int, levels: list[int]) -> None:
    assert list(measure.user_levels(max_users)) == levels


def test_parallel_point_sends_one_request_per_user_and_sums_tokens() -> None:
    client = FakeClient(responses=[{"eval_count": 128}])
    wall, toks = measure.parallel_point(client, "m", users=4, tokens=128)
    assert client.generate_calls == [("m", 128)] * 4
    assert toks == 4 * 128
    assert wall > 0


def test_parallel_point_raises_when_a_request_fails() -> None:
    client = FakeClient(fail_on_call=2)
    with pytest.raises(RuntimeError, match="fake server failure"):
        measure.parallel_point(client, "m", users=3, tokens=8)


def test_parallel_sweep_rows_are_consistent() -> None:
    client = FakeClient(responses=[{"eval_count": 64}])
    rows = list(measure.parallel_sweep(client, "m", max_users=4, tokens=64))
    assert [r["users"] for r in rows] == [1, 2, 4]
    for r in rows:
        assert r["total_tps"] == pytest.approx(r["users"] * 64 / r["wall_s"])
        assert r["per_user_tps"] == pytest.approx(r["total_tps"] / r["users"])


def test_warm_up_sends_one_short_request() -> None:
    client = FakeClient()
    measure.warm_up(client, "m")
    assert client.generate_calls == [("m", measure.WARMUP_TOKENS)]
