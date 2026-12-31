# AGENTS.md

Guidance for coding agents and contributors working in this repository.

## What this is

`roofline` predicts LLM decode speed as memory bandwidth divided by bytes read per token,
and measures it through an Ollama server. Standard library only at runtime.

## Commands

```bash
uv sync --locked        # set up .venv from uv.lock (Python 3.11 or newer)
make check              # format check, lint, type check, tests with coverage floor
make lint               # ruff format --check . and ruff check .
make typecheck          # ty check
make test               # pytest --cov --cov-fail-under=98
make format             # ruff format . and ruff check --fix .
uv run roofline run --from-json results-m5pro.json   # offline smoke test
```

Run one test: `uv run pytest tests/test_core.py -k active_fraction`.

## Layout

```
src/roofline_lab/core.py      formulas: active fraction, KV cache size, bandwidth fit (pure)
src/roofline_lab/ollama.py    HTTP client for Ollama, timeouts and error mapping
src/roofline_lab/measure.py   timed runs and parallel requests (takes any client object)
src/roofline_lab/report.py    table text, result file reading, validation and writing
src/roofline_lab/cli.py       argparse, argument validation, exit codes, logging setup
roofline.py                   shim that runs the CLI from a checkout without installing
tests/                        offline tests; tests/data holds fixtures taken from real runs
results-m5pro.json            measured rows (Apple M5 Pro, November 2026)
results-m5pro-parallel.txt    measured parallel transcript
training/                     demo script and other teaching material
```

## Rules

1. Measured results are never edited. `results-m5pro.json`, `results-m5pro-parallel.txt`,
   the numbers in the README results table and `tests/data/*` come from real hardware.
   New measurements go in new files named after the machine.
2. Do not change what the measurement code computes. A change to a formula in `core.py`
   needs a stated reason and must keep `tests/test_core.py` and the report text in
   `tests/data/report-m5pro.txt` passing, or explain why they change.
3. Educational material (demos, walkthroughs, exercises) lives in `training/`, listed in
   `training/README.md`.
4. Tests run offline: no Ollama server, no model, no GPU. Use `FakeClient` from
   `tests/conftest.py`, or patch `urllib.request.urlopen` as `tests/test_ollama.py` does.
5. Results go to stdout. Diagnostics go through `logging` to stderr.
6. No runtime dependencies. Dev tools belong in `[dependency-groups] dev`; run `uv lock`
   after changing them and commit `uv.lock`.
7. Do not state a result, speed or compatibility claim that was not measured or run.
   The README "Not tested" list is kept current.
8. Keep the coverage floor in `Makefile` and `.github/workflows/ci.yml` equal.
9. Add a `CHANGELOG.md` entry for every user-visible change.
