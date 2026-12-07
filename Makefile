# Type2predict developer commands. `make help` lists them.
.DEFAULT_GOAL := help
SHELL := /bin/bash

help: ## List targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-16s %s\n", $$1, $$2}'

setup: ## Install Python + web dependencies
	uv sync
	pnpm -C web install

synth: ## Generate synthetic data + demo meal photos into data/synthetic
	uv run t2p synth --subjects 20 --days 28 --seed 0

train-baseline: ## Train/calibrate/evaluate Phase 1 models and activate the best
	uv run t2p train --config configs/model_baseline.yaml

evaluate: ## Print the active model's evaluation report
	uv run t2p evaluate

dev: ## Run API (:8000) and web (:5173) together; Ctrl+C stops both
	@trap 'kill 0' EXIT; uv run t2p serve --reload & pnpm -C web dev & wait

lint: ## ruff + import-layer contracts
	uv run ruff check .
	uv run ruff format --check .
	uv run lint-imports

typecheck: ## mypy
	uv run mypy

test: ## Fast Python tests
	uv run pytest

test-slow: ## Full-size training/backtest tests
	uv run pytest -m slow

openapi: ## Regenerate web/openapi.json and the TypeScript client types
	pnpm -C web gen:api

openapi-check: ## Fail if web/openapi.json is stale
	uv run t2p openapi --out - | diff -q - web/openapi.json

web-check: ## Web lint, typecheck and unit tests
	pnpm -C web lint
	pnpm -C web typecheck
	pnpm -C web test

check: lint typecheck test openapi-check web-check ## Everything CI runs (except e2e)

e2e: ## Playwright end-to-end (self-contained synthetic data + model)
	pnpm -C web e2e --trace off

build: ## Production web build (served by the API from web/dist)
	pnpm -C web build

clean: ## Remove generated data, models and build output
	rm -rf data/synthetic data/e2e data/photos data/app.sqlite models web/dist

.PHONY: help setup synth train-baseline evaluate dev lint typecheck test test-slow openapi \
	openapi-check web-check check e2e build clean
