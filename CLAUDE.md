# Type2predict
Educational 6-hour glucose forecaster for T2D (CGM + meal photos + activity). NOT a medical device:
never add dosing/treatment advice; every forecast surface keeps the disclaimer.

## Layout
src/t2p/{core,data,synth,features,ml,meals,api}, web/ (React+TS+Vite), configs/, data/ & models/ (gitignored).
Dependency rule: core ← data/synth/features ← ml/meals ← api. Training and serving share t2p.features.

## Commands
- Setup: `uv sync` · `pnpm -C web install`
- Check all: `make check` (ruff, mypy, import-linter, pytest, web lint/test)
- Python tests: `uv run pytest -q` (fast) · `uv run pytest -m slow` (training/backtest)
- Synthetic data: `uv run t2p synth --subjects 20 --days 28 --seed 0`
- Train/eval: `uv run t2p train --config configs/model_baseline.yaml` · `uv run t2p evaluate --model <name>`
- Serve: `make dev` (API :8000 + web :5173) · client regen: `pnpm -C web gen:api`
- E2E: `pnpm -C web e2e`

## Conventions
- Timestamps UTC in storage; glucose stored mg/dL; 15-min grid; horizon 24 steps.
- Features use only data ≤ t; any new feature needs a leakage test.
- Splits are per-subject chronological with embargo; never random-split time series.
- Meal estimates are immutable; user edits override, both retained.
- No real patient data in git, fixtures, or logs. Synthetic only in tests.
- Update plan.md when an architectural decision changes.
