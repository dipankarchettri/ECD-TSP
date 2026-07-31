.PHONY: check test lint

check: test lint
	@echo "All checks passed."

VENV = .venv/bin/python3

test:
	$(VENV) -m pytest -q tests/

lint:
	$(VENV) -m ruff check src tests
