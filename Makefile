.PHONY: help setup lint format test test-fast repro pull push train tune batch serve mlflow up down clean

PY := uv run

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup:  ## Install dependencies and git hooks
	uv sync --all-extras
	$(PY) pre-commit install

lint:  ## Lint and check formatting
	$(PY) ruff check src tests
	$(PY) ruff format --check src tests

format:  ## Auto-format
	$(PY) ruff check --fix src tests
	$(PY) ruff format src tests

test:  ## Run the full test suite
	$(PY) pytest

test-fast:  ## Run tests, skipping slow pipeline smoke tests
	$(PY) pytest -m "not slow"

pull:  ## Fetch DVC-tracked data from the remote
	$(PY) dvc pull

push:  ## Push DVC-tracked data to the remote
	$(PY) dvc push

repro:  ## Reproduce the full DVC pipeline
	$(PY) dvc repro

train:  ## Train with the default config (override: make train ARGS="model=xgboost")
	$(PY) python -m home_credit.pipelines.train $(ARGS)

tune:  ## Run an Optuna study (override: make tune ARGS="model=xgboost tune.n_trials=50")
	$(PY) python -m home_credit.pipelines.tune $(ARGS)

batch:  ## Score a batch and write a submission
	$(PY) python -m home_credit.pipelines.batch_predict $(ARGS)

serve:  ## Run the prediction API locally
	$(PY) uvicorn home_credit.serving.app:app --host 0.0.0.0 --port 8000 --reload

mlflow:  ## Run the MLflow tracking server locally
	$(PY) mlflow server --backend-store-uri sqlite:///mlflow.db \
		--default-artifact-root ./mlruns --host 0.0.0.0 --port 5000

up:  ## Start the full stack (MLflow + API) in Docker
	docker compose up -d --build

down:  ## Stop the Docker stack
	docker compose down

clean:  ## Remove caches and compiled files
	find . -type d -name __pycache__ -not -path './.venv/*' -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache outputs multirun
