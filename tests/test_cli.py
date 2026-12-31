"""Argument validation, exit codes, and each command end to end with a fake client."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from roofline_lab import cli
from roofline_lab.errors import RooflineError

from .conftest import DATA, REPO, RESULTS, FakeClient

MOE = "qwen3.6:35b-a3b"


@pytest.fixture
def fake(
    monkeypatch: pytest.MonkeyPatch, model_infos: dict[str, dict], saved_rows: list[dict]
) -> FakeClient:
    """Make the CLI build a FakeClient that knows the seven measured models."""
    client = FakeClient(infos=model_infos, sizes={r["model"]: r["file"] for r in saved_rows})
    monkeypatch.setattr(cli, "OllamaClient", lambda host, timeout: client)
    return client


@pytest.mark.parametrize(("text", "value"), [("1", 1), ("128", 128)])
def test_positive_int_accepts(text: str, value: int) -> None:
    assert cli.positive_int(text) == value


@pytest.mark.parametrize("text", ["0", "-3", "1.5", "many", ""])
def test_positive_int_rejects(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli.positive_int(text)


@pytest.mark.parametrize("text", ["0", "-1", "nan", "inf", "fast"])
def test_positive_float_rejects(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli.positive_float(text)


def test_positive_float_accepts() -> None:
    assert cli.positive_float("273.5") == 273.5


def test_http_url_strips_the_trailing_slash() -> None:
    assert cli.http_url("http://127.0.0.1:11435/") == "http://127.0.0.1:11435"
    assert cli.http_url("https://ollama.example") == "https://ollama.example"


@pytest.mark.parametrize("text", ["localhost:11434", "ftp://host", "http://", "11434"])
def test_http_url_rejects(text: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        cli.http_url(text)


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["run"],
        ["run", "a", "--all"],
        ["run", "a", "--from-json", "f.json"],
        ["run", "a", "--runs", "0"],
        ["run", "a", "--tokens", "-1"],
        ["run", "a", "--spec-gbps", "0"],
        ["kv", "m", "--users", "0"],
        ["parallel", "m", "--max", "0"],
        ["--host", "localhost:11434", "models"],
        ["--timeout", "0", "models"],
        ["frobnicate"],
    ],
)
def test_usage_errors_exit_with_code_2(argv: list[str], capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == cli.EXIT_USAGE
    assert "error" in capsys.readouterr().err or not argv


def test_defaults_match_the_original_script() -> None:
    args = cli.parse_args(["run", "m"])
    assert (args.host, args.timeout, args.runs, args.tokens) == (
        "http://localhost:11434",
        600.0,
        3,
        128,
    )
    assert cli.parse_args(["kv", "m"]).tokens == 8192
    assert cli.parse_args(["parallel", "m"]).max == 8


def test_from_json_prints_the_original_report(capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["run", "--from-json", str(RESULTS)]) == cli.EXIT_OK
    assert capsys.readouterr().out == (DATA / "report-m5pro.txt").read_text()


def test_from_json_missing_file_exits_with_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(["run", "--from-json", str(tmp_path / "nope.json")]) == cli.EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "roofline: error: cannot read" in captured.err


def test_models_lists_by_file_size(fake: FakeClient, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["models"]) == cli.EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("model")
    assert lines[1].startswith("qwen3:1.7b")
    assert lines[-1] == f"{MOE}           22.6 GB    35.5B     3.5B       2.2 GB  MoE"
    assert fake.generate_calls == []


def test_kv_prints_the_cache_size(fake: FakeClient, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["kv", "qwen3:8b", "--tokens", "32768", "--users", "8", "--fp8"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "qwen3:8b: 72 KiB of KV cache per token (fp8)"
    assert out[1] == "32,768 tokens x 8 user(s) = 19.3 GB"


def test_run_measures_and_writes_json(
    fake: FakeClient, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    out_file = tmp_path / "new" / "out.json"
    code = cli.main(["run", "qwen3:8b", MOE, "--runs", "2", "--json", str(out_file)])
    assert code == cli.EXIT_OK
    captured = capsys.readouterr()
    assert "Fitted on 1 dense model(s)" in captured.out
    assert f"wrote {out_file}" in captured.out
    saved = json.loads(out_file.read_text())
    assert [r["model"] for r in saved["rows"]] == ["qwen3:8b", MOE]
    assert saved["rows"][1]["kind"] == "MoE"
    assert fake.generate_calls.count(("qwen3:8b", 128)) == 2


def test_run_all_measures_every_installed_model(
    fake: FakeClient, capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(["run", "--all", "--runs", "1", "--tokens", "16"]) == cli.EXIT_OK
    assert len({model for model, _ in fake.generate_calls}) == 7
    assert "Fitted on 3 dense model(s)" in capsys.readouterr().out


def test_run_names_models_that_are_not_installed(
    fake: FakeClient, capsys: pytest.CaptureFixture
) -> None:
    assert cli.main(["run", "qwen3:8b", "nope:1b"]) == cli.EXIT_ERROR
    assert "not installed: nope:1b  (try: ollama pull nope:1b)" in capsys.readouterr().err
    assert fake.generate_calls == []


def test_run_all_with_nothing_installed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(cli, "OllamaClient", lambda host, timeout: FakeClient())
    assert cli.main(["run", "--all"]) == cli.EXIT_ERROR
    assert "no models are installed" in capsys.readouterr().err


def test_parallel_prints_one_row_per_level(fake: FakeClient, capsys: pytest.CaptureFixture) -> None:
    assert cli.main(["parallel", "qwen3:4b", "--max", "4", "--tokens", "32"]) == cli.EXIT_OK
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == " users  wall time  total tok/s  per-user tok/s"
    assert [line.split()[0] for line in lines[1:4]] == ["1", "2", "4"]
    assert fake.generate_calls[0] == ("qwen3:4b", 8)
    assert fake.generate_calls.count(("qwen3:4b", 32)) == 7


def test_keyboard_interrupt_exits_with_130(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def interrupt(args: argparse.Namespace, client: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setitem(cli.COMMANDS, "models", interrupt)
    assert cli.main(["models"]) == cli.EXIT_INTERRUPTED
    assert "interrupted" in capsys.readouterr().err


def test_errors_from_a_command_exit_with_code_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    def fail(args: argparse.Namespace, client: object) -> None:
        raise RooflineError("cannot reach Ollama")

    monkeypatch.setitem(cli.COMMANDS, "models", fail)
    assert cli.main(["models"]) == cli.EXIT_ERROR
    assert capsys.readouterr().err.strip() == "roofline: error: cannot reach Ollama"


def test_version_flag(capsys: pytest.CaptureFixture) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out.startswith("roofline ")


@pytest.mark.parametrize(
    "command",
    [[sys.executable, "roofline.py"], [sys.executable, "-m", "roofline_lab"]],
    ids=["checkout script", "python -m"],
)
def test_entry_points_print_the_original_report(command: list[str]) -> None:
    done = subprocess.run(
        [*command, "run", "--from-json", "results-m5pro.json", "--spec-gbps", "300"],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout == (DATA / "report-m5pro-spec300.txt").read_text()
