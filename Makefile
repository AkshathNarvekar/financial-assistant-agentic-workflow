.PHONY: help install install-dev demo run backtest test lint fmt typecheck clean api graph

PY ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

help:
	@echo "MiroFish - make targets"
	@echo ""
	@echo "  make install      Create venv and install runtime deps"
	@echo "  make install-dev  Install with llm+api+dev extras"
	@echo "  make demo         Full 18-agent run in OFFLINE mode (no API keys needed)"
	@echo "  make run          Full run using live providers (needs .env)"
	@echo "  make graph        Print the resolved agent DAG execution plan"
	@echo "  make backtest     Walk-forward backtest + confidence calibration"
	@echo "  make test         Run pytest"
	@echo "  make lint         Ruff lint"
	@echo "  make api          Serve FastAPI on :8000"

$(VENV):
	$(PY) -m venv $(VENV)

install: $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e .

install-dev: $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[all]"

demo:
	$(BIN)/mirofish run --offline --report

run:
	$(BIN)/mirofish run --report

graph:
	$(BIN)/mirofish graph

backtest:
	$(BIN)/mirofish backtest --start 2010-01-01 --end 2024-12-31

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check src tests

fmt:
	$(BIN)/ruff format src tests

typecheck:
	$(BIN)/mypy src

api:
	$(BIN)/uvicorn mirofish.api.main:app --reload --port 8000

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build
	find . -name __pycache__ -type d -exec rm -rf {} +
