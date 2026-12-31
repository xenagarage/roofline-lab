# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-31

The single-file script became an installable package. The formulas and the text printed
on stdout are unchanged: the report for `results-m5pro.json` is byte-identical to the
output of the original `roofline.py`.

### Added

- Package `roofline_lab` under `src/`, with a `roofline` console command and
  `python -m roofline_lab`.
- `--timeout`, `--verbose` and `--version` options.
- Argument validation: `--runs`, `--tokens`, `--users`, `--max`, `--spec-gbps` and
  `--timeout` must be positive, and `--host` must be an http(s) URL. Usage errors exit
  with code 2.
- One-line error messages with exit code 1 for an unreachable server, an HTTP error, a
  request that times out, a model that is not installed, and a result file that is
  missing or malformed.
- `run --json` creates the output folder before measuring starts.
- `parallel` stops with an error when one of the simultaneous requests fails.
- Offline test suite, ruff lint and format rules, ty type checking, a Makefile, CI on
  Python 3.11 to 3.15, pre-commit hooks, Dependabot configuration, `uv.lock`.
- `AGENTS.md`, this changelog, and a `training/` folder for teaching material.

### Changed

- `roofline.py` is now a thin script that runs the package from a checkout. Its commands
  and arguments are the same as before.
- Progress messages ("measuring ...") go through `logging` to stderr.
- `run` with no model names, no `--all` and no `--from-json` is a usage error. It used to
  end in a Python traceback.
- `run` rejects model names combined with `--all`, and `--from-json` combined with either.
- `DEMO.md` moved to `training/DEMO.md`.
- Python 3.11 is the lowest supported version.
