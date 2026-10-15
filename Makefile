# EnergyMind — task runner (Linux/macOS/CI).
# On Windows (no `make`), use the equivalent PowerShell runner: .\tasks.ps1 <task>

PYTHON ?= python
CONFIG ?= configs

.PHONY: help install config-check data inject bench figures demo ablation test test-all lint fmt env-up env-down clean

help:  ## List available tasks
	@echo "EnergyMind tasks:"
	@echo "  install       pip install -e .[dev]"
	@echo "  config-check  validate all configs/*.yaml"
	@echo "  data          Steps 1-4: load, clean + quality mask, splits"
	@echo "  inject        Steps 5-7: anomaly dataset + labels, features + NILM"
	@echo "  bench         Step 8: 3-seed benchmark -> results/benchmark/runs.jsonl"
	@echo "  figures       benchmark figures (results/figures/benchmark/)"
	@echo "  demo          Steps 9-12: alerts -> agents -> f -> tiers -> audit log"
	@echo "  ablation      rule-based agent ablation rows (results/agents/m7_ablation.json)"
	@echo "  test          fast unit tests (no raw data needed)"
	@echo "  test-all      every test, including the slow real-data ones"
	@echo "  lint          ruff check + format check"
	@echo "  fmt           ruff autofix + format"
	@echo "  env-up        docker compose up -d (Qdrant + optional Postgres audit log)"
	@echo "  env-down      docker compose down"
	@echo "  clean         remove build/test caches"

install:  ## Install the package and dev extras
	$(PYTHON) -m pip install -e ".[dev]"

config-check:  ## Validate every config file
	$(PYTHON) -m energymind.config

env-up:  ## Start the memory + audit database
	docker compose up -d

env-down:  ## Stop the database
	docker compose down

data:  ## Steps 1-4: load, clean + quality mask, splits
	$(PYTHON) -m energymind.io
	$(PYTHON) -m energymind.clean
	$(PYTHON) -m energymind.splits

inject:  ## Steps 5-7: anomaly dataset + labels, features + NILM (5%, seed 1)
	$(PYTHON) -m energymind.inject --prevalence 0.05 --seed 1
	$(PYTHON) -m energymind.features

bench:  ## Step 8: benchmark -> results/benchmark/runs.jsonl
	$(PYTHON) -W ignore -m energymind.benchmark --prevalence 0.05 --seeds 1 2 3

figures:  ## Benchmark figures from runs.jsonl + one re-run
	$(PYTHON) -W ignore -m energymind.benchmark_plots --prevalence 0.05 --seed 1

demo:  ## Steps 9-12: decision pipeline (alerts + oracle events) -> results/decision/m8_decision*.json
	$(PYTHON) -W ignore -m energymind.pipeline --case-source alerts --output-json results/decision/m8_decision.json
	$(PYTHON) -W ignore -m energymind.pipeline --case-source events --output-json results/decision/m8_decision_events.json

ablation:  ## M7 rule-based ablation rows (add `--modes rule llm` with a reachable LLM)
	$(PYTHON) scripts/m7_ablation.py --modes rule --cases 20

test:  ## Fast unit tests (slow real-data tests are deselected)
	$(PYTHON) -m pytest

test-all:  ## Every test, including the slow real-data integration tests
	$(PYTHON) -m pytest -m "slow or not slow"

lint:  ## Static checks
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m ruff format --check src tests

fmt:  ## Autofix and format
	$(PYTHON) -m ruff check --fix src tests
	$(PYTHON) -m ruff format src tests

clean:  ## Remove caches
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['build','dist','.pytest_cache','.ruff_cache','.coverage','htmlcov']]"
