PY ?= .venv/bin/python
TSE ?= .venv/bin/tsengine

.PHONY: install data test lint format experiments taxi power machine synthetic dashboard docker clean

install:            ## create the venv and install the package with dev extras
	python3 -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -r requirements-dev.txt
	.venv/bin/pip install -e .

data:               ## download & cache all datasets into ./data
	$(TSE) download

test:               ## run the test suite with coverage
	$(PY) -m pytest --cov=tsengine --cov-report=term-missing

lint:
	.venv/bin/ruff check tsengine tests app examples scripts
	.venv/bin/ruff format --check tsengine tests app examples scripts

format:
	.venv/bin/ruff format tsengine tests app examples scripts
	.venv/bin/ruff check --fix tsengine tests app examples scripts

synthetic:          ## ~10 s smoke run, no download needed
	$(TSE) run configs/synthetic.yaml

taxi:               ## NYC taxi: 13-model backtest + anomaly detection (~10 min)
	$(TSE) run configs/nyc_taxi.yaml

power:              ## household power: imputation benchmark + day-ahead backtest
	$(TSE) run configs/household_power.yaml

machine:            ## machine temperature: out-of-sample anomaly check
	$(TSE) run configs/machine_temperature.yaml

experiments: taxi power machine
	$(PY) scripts/collect_results.py

dashboard:
	@echo "Dashboard: http://localhost:8501  (Ctrl+C to stop)"
	.venv/bin/streamlit run app/dashboard.py --server.headless true --browser.gatherUsageStats false

docker:
	docker build -t tsengine .

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov reports/synthetic
