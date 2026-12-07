# Type2predict
Educational 6-hour glucose forecaster for T2D (CGM + meal photos + activity). NOT a medical device:
never add dosing/treatment advice or alarms; every forecast surface keeps the disclaimer
(`t2p.core.constants.DISCLAIMER`, `web/src/lib/disclaimer.ts`).

## Layout
- `src/t2p/{core,data,synth,features,ml,meals,api}`, `web/` (React+TS+Vite+ECharts), `configs/`, `tests/`.
- `data/` and `models/` are gitignored (synthetic data, SQLite, photos, model registry).
- Dependency rule (enforced by import-linter): core ← data/synth/features ← ml/meals ← api.
  `ml`/`features` never import `meals`. Training and serving share `t2p.features.build_features`.
- Architecture and phases: `plan.md`.

## Commands
- Setup: `make setup` (uv sync + pnpm install)
- Everything CI runs: `make check` (ruff, import-linter, mypy, pytest, openapi-check, web lint/typecheck/vitest)
- Python tests: `uv run pytest` (fast) · `make test-slow` (full 20-subject pipeline)
- Data + model: `make synth train-baseline` · report: `make evaluate`
- Run app: `make dev` (API :8000 + web :5173)
- After changing API schemas: `make openapi` (regenerates `web/openapi.json` + `web/src/api/schema.d.ts`)
- E2E: `make e2e` (self-contained; uses `data/e2e`, ports 8001/5174)

## Conventions
- Timestamps UTC in storage; glucose stored mg/dL; 15-min grid; horizon 24 steps.
- Grid binning is causal (ceil); gaps bridged only by forward-fill ≤ 30 min, never interpolation.
- Features use only data ≤ t (except planned/logged meals in (t, t+6h] via `fut_abs_h`);
  any new feature needs a case in `tests/test_features_leakage.py`.
- Splits are per-subject chronological with embargo; never random-split time series.
- Missing targets are masked, not imputed. Insufficient recent data → `available: false` + reason.
- Meal estimates are immutable (`meal_estimates`); user edits override in `meals`, both retained.
- No real patient data in git, fixtures, or logs. Synthetic only in tests.
- TypeScript is pinned to 6.0 (typescript-eslint does not support 7 yet).
- Update plan.md when an architectural decision changes.
