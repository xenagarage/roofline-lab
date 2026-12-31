"""Table text and result files. The expected report text was printed by the original
single-file roofline.py (commit 8ae7cd7) from results-m5pro.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from roofline_lab import report
from roofline_lab.errors import RooflineError

from .conftest import DATA, REPO, RESULTS


def test_report_matches_the_original_script(saved_rows: list[dict]) -> None:
    lines, bw = report.report_lines(saved_rows, None)
    assert "\n".join(lines) + "\n" == (DATA / "report-m5pro.txt").read_text()
    assert bw == 280.1027927660446 * 1e9


def test_report_with_chip_spec_matches_the_original_script(saved_rows: list[dict]) -> None:
    lines, _ = report.report_lines(saved_rows, 300.0)
    assert "\n".join(lines) + "\n" == (DATA / "report-m5pro-spec300.txt").read_text()
    assert "That's 93% of the 300 GB/s you gave as the chip's spec." in lines


def test_report_without_moe_rows_has_no_note(saved_rows: list[dict]) -> None:
    dense = [r for r in saved_rows if r["kind"] == "dense"]
    lines, _ = report.report_lines(dense, None)
    assert not any(line.startswith("Note ") for line in lines)


def test_report_handles_a_row_with_zero_bytes() -> None:
    row = {
        "model": "empty",
        "kind": "dense",
        "file": 0,
        "bytes_per_tok": 0.0,
        "decode_tps": 0.0,
        "implied_gbps": 0.0,
    }
    lines, bw = report.report_lines([row], None)
    assert bw == 0
    assert "0.0/s" in lines[2]


def test_gb() -> None:
    assert report.gb(22_621_314_381) == "22.6 GB"
    assert report.gb(0) == "0.0 GB"


def test_models_row() -> None:
    line = report.models_row("qwen3.6:35b-a3b", 22_621_314_381, 35.5e9, 3.5e9, 0.0991)
    assert line == "qwen3.6:35b-a3b           22.6 GB    35.5B     3.5B       2.2 GB  MoE"


def test_parallel_table_matches_the_saved_transcript() -> None:
    saved = (REPO / "results-m5pro-parallel.txt").read_text().splitlines()
    assert report.PARALLEL_HEADER == saved[3]
    row = {"users": 4, "wall_s": 5.6, "total_tps": 91.2, "per_user_tps": 22.8}
    assert report.parallel_row(row) == saved[6]


def test_kv_lines() -> None:
    lines = report.kv_lines("qwen3:8b", 73728.0, 32768, 8, fp8=True)
    assert lines[0] == "qwen3:8b: 72 KiB of KV cache per token (fp8)"
    assert lines[1] == "32,768 tokens x 8 user(s) = 19.3 GB"
    assert report.kv_lines("m", 2048.0, 1, 1, fp8=False)[0].endswith("(fp16)")


def test_load_rows_reads_the_committed_results(saved_rows: list[dict]) -> None:
    assert report.load_rows(str(RESULTS)) == saved_rows
    assert len(saved_rows) == 7


def test_save_then_load_round_trip(tmp_path: Path, saved_rows: list[dict]) -> None:
    path = tmp_path / "out.json"
    report.save_rows(str(path), 280e9, saved_rows)
    assert json.loads(path.read_text())["bandwidth_gbps"] == 280.0
    assert report.load_rows(str(path)) == saved_rows


def test_load_rows_missing_file(tmp_path: Path) -> None:
    with pytest.raises(RooflineError, match="cannot read"):
        report.load_rows(str(tmp_path / "nope.json"))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not json", "not valid JSON"),
        ("[]", 'expected an object with a "rows" list'),
        ('{"rows": []}', "non-empty list"),
        ('{"rows": {}}', "non-empty list"),
        ('{"rows": [1]}', "row 0 is not an object"),
        ('{"rows": [{"model": "m"}]}', 'needs a text field "kind"'),
        (
            '{"rows": [{"model": "m", "kind": "dense", "file": 1, "bytes_per_tok": "x"}]}',
            'needs a numeric field "bytes_per_tok"',
        ),
        (
            '{"rows": [{"model": "m", "kind": "dense", "file": true}]}',
            'needs a numeric field "file"',
        ),
    ],
)
def test_load_rows_rejects_malformed_files(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(text)
    with pytest.raises(RooflineError, match=message):
        report.load_rows(str(path))


def test_prepare_output_creates_the_folder(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "out.json"
    report.prepare_output(str(target))
    assert target.parent.is_dir()


def test_prepare_output_rejects_a_directory(tmp_path: Path) -> None:
    with pytest.raises(RooflineError, match="it is a directory"):
        report.prepare_output(str(tmp_path))


def test_prepare_output_reports_an_unusable_parent(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(RooflineError, match="cannot create the folder"):
        report.prepare_output(str(blocker / "sub" / "out.json"))


def test_save_rows_reports_write_failures(tmp_path: Path) -> None:
    with pytest.raises(RooflineError, match="cannot write"):
        report.save_rows(str(tmp_path / "missing" / "out.json"), 1.0, [])
