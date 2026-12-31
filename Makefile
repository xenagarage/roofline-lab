# Every target syncs the locked environment first, so a fresh clone only needs uv.
UV ?= uv
COV_MIN ?= 98

.PHONY: check sync lint typecheck test format

check: lint typecheck test

sync:
	$(UV) sync --locked

lint: sync
	$(UV) run --no-sync ruff format --check .
	$(UV) run --no-sync ruff check .

typecheck: sync
	$(UV) run --no-sync ty check

test: sync
	$(UV) run --no-sync pytest --cov --cov-fail-under=$(COV_MIN)

format: sync
	$(UV) run --no-sync ruff format .
	$(UV) run --no-sync ruff check --fix .
