# Type2predict: architecture and phased plan

> Educational and research software. It is not a medical device and gives no diagnosis or treatment/dosing advice.

## Goals and decisions
The app forecasts blood glucose 6 hours ahead for people with Type 2 diabetes, using three inputs:
- CGM history
- meal photos, which become carb estimates the user can edit
- steps and activity

It runs locally in the browser.

- **Stack:** Python 3.12+ with uv for data, ML and the FastAPI inference API; React + TypeScript + Vite for the UI.
- **Meal estimation:** a pluggable estimator interface. Phase 1 ships a stub/manual estimator, and a vision-LLM estimator comes later.
- **Real data:** a public T2D dataset with meal and medication logs (ShanghaiT2DM) comes after the synthetic data. Medications are optional features.
- **Deployment:** local and single-user, with SQLite and no auth in Phase 1.

### 1. Project layout
The repo is a single uv project (`src/t2p`) with subpackages that have hard boundaries between them. The web app is a separate pnpm project.

```
Type2predict/
  plan.md  CLAUDE.md  README.md  Makefile  pyproject.toml  uv.lock
  configs/            # YAML: synth.yaml, features.yaml, model_*.yaml
  src/t2p/
    core/             # canonical schemas (pydantic), units, 15-min time grid, constants
    data/             # source adapters -> canonical parquet (synthetic, shanghai_t2dm, dexcom_csv, libre_csv)
    synth/            # synthetic subject/day generator (+ fake meal photos)
    features/         # feature engineering, SHARED by training and serving (one code path)
    ml/               # splits, baselines, models, conformal calibration, eval, model registry
    meals/            # MealEstimator protocol + stub / manual / (later) vision-LLM estimators
    api/              # FastAPI app, SQLite (stdlib sqlite3) storage, forecast service
    cli.py            # `t2p synth|ingest|train|evaluate|serve`
  tests/              # mirrors src/t2p/*, plus tests/e2e
  web/                # React + TS + Vite; generated API client from OpenAPI
  data/   (gitignored: raw/ processed/ synthetic/ photos/)
  models/ (gitignored: versioned artifacts + metadata.json)
```
**Dependency rule:** `core ← data/synth/features ← ml/meals ← api`. Nothing imports `api`, and `ml` never imports `meals`; meal information reaches `ml` only as structured features. An import-linter contract in CI enforces this rule.

### 2. Canonical data model
All data is stored as long tables, with UTC timestamps and the user's timezone kept separately.
- `subjects(subject_id, tz, diabetes_type, meds_profile, …)`
- `cgm(subject_id, ts, glucose_mgdl, source, quality_flag)`
- `meals(meal_id, subject_id, ts, carbs_g, protein_g, fat_g, fiber_g, gi_class, source[estimate|user|dataset], estimate_id?, photo_path?, confirmed)`
- `activity(subject_id, ts, steps, active_min, wear_flag)`
- `meds(subject_id, ts, drug_class, dose, unit)`: optional, covering metformin, basal insulin, sulfonylurea, GLP-1 and so on.

Glucose is stored in mg/dL and the UI can display mmol/L.

### 3. Time-series modeling (6-hour horizon)
- **Grid:** resample to 15 minutes, which matches Libre and ShanghaiT2DM data; Dexcom's 5-minute data is downsampled to fit. The horizon is H = 24 steps (6 h). The lookback is 24 h of features, plus slower 7-day summaries.
- **Features** (computed in `t2p.features` as of time t, using data up to t only):
  - **Glucose:** lags, rolling mean/std/min/max over 1, 3, 6 and 24 h, slope and acceleration, and deviation from a personal time-of-day profile.
  - **Calendar:** time of day (sin/cos) and day of week.
  - **Meals:** carbs-on-board and a rate of appearance from gamma absorption kernels, with slower kernels for high-fat or high-fiber meals. Also time since the last meal and the carbs eaten in the last 6 h.
  - **Activity:** step sums over 30 min, 2 h and 6 h, an "activity-on-board" decay kernel, and time since the last active period.
  - **Medications:** dose-on-board per drug class. These features are optional and masked when no medication data exists.
  - **Planned future events:** meals and activity the user enters for the forecast window. These are passed as known-future covariates per horizon step, which drives scenario forecasts.
- **Missing data:**
  - Gaps of 30 minutes or less are bridged by a causal forward-fill (interpolation would read the next reading, which is leakage). Longer gaps are left unfilled, and features record `minutes_since_valid` and the coverage fraction.
  - Training windows need at least 70% CGM coverage in the last 6 h, and the reading at t must be valid.
  - Missing *targets* are masked out of the loss and the metrics; they are never imputed.
  - For activity, "0 steps" and "no wear data" are different states and get separate wear masks.
  - **At serving time:** with insufficient recent data, the API returns `forecast: null` and a reason rather than a weak forecast.
- **Splits (no leakage):**
  - Within each subject, the split is chronological: train 70%, then an embargo of lookback + horizon (30 h), then validation 15%, another embargo, then test 15%.
  - The calibration slice for conformal prediction is carved out of the end of validation.
  - A separate leave-subjects-out evaluation measures cold-start performance.
  - Scalers, personal profiles and target encodings are fit on train only.
  - A rolling-origin backtest provides the final reporting numbers.
- **Models, in order:**
  1. **Baselines:** persistence, a blend that pulls the forecast back toward the personal time-of-day mean, and a damped linear trend.
  2. **Phase 1 model:** a direct multi-horizon ridge regression (one per horizon step) on all features plus meal-absorption kinetics. It is fast and closed-form, and it lets meal edits move the forecast.
  3. **Phase 2 main model:** LightGBM with a direct multi-horizon setup (horizon index is a feature, or one model per horizon bucket) and quantile objectives at p10, p50 and p90. It runs well on a CPU.
  4. **Later comparison:** a small sequence model such as N-HiTS/TFT through a library, adopted only if it beats model 2 on the backtest.
- **Uncertainty:** quantile regression, then split-conformal calibration (CQR) per horizon step, so that the 80% band reaches about 80% empirical coverage. Coverage and band width are reported per horizon. The UI shows the calibrated p10–p90 band, which naturally widens with the horizon.
- **Metrics per horizon** (30, 60, 120, 240 and 360 min):
  - MAE, RMSE and MARD
  - pinball loss and CRPS
  - prediction-interval coverage and width
  - Parkes (Type 2) error-grid zones and CRPS (Phase 2; Phase 1 reports pinball loss)
  - time-in-range (70–180) agreement

  Every model is reported as skill relative to persistence and to the profile baseline.

### 4. Meal-photo estimation → forecast features
- **The estimator** is a Protocol, `MealEstimator.estimate(image, context) -> MealEstimate`. A `MealEstimate` contains:
  - `items[]`
  - `carbs_g`, `carbs_low`, `carbs_high`
  - `protein_g`, `fat_g`, `fiber_g`, `gi_class`
  - `confidence`, `estimator_name`, `estimator_version`

  Implementations:
  - `StubEstimator`: reads sidecar ground truth from synthetic photos and adds noise.
  - `ManualEstimator`: returns no estimate, so the user enters values.
  - Later, `VisionLLMEstimator`: a Claude vision model with a strict JSON schema output, opt-in, with a notice that photos leave the device.
- **Storage:** the raw estimate is stored immutably in `meal_estimates`. User edits go into the `meals` row, with `source=user` and `confirmed=true`. The *effective meal* is the user override if there is one, otherwise the estimate. Both are kept, so we can measure estimation error later.
- **Into the forecast:** the effective macronutrients pass through the same kernel features as dataset meals. Two extra features are added: `meal_confirmed` and `carb_uncertainty` (high minus low).
  - In synthetic training, the generator adds realistic estimation noise to logged carbs, so the model learns to discount unconfirmed estimates.
  - Optionally, the API also runs low and high carb scenarios and returns their spread.
- **Edit loop:**
  1. Upload a photo; the API returns an estimate.
  2. The user edits a form pre-filled with that estimate.
  3. `PATCH /meals/{id}` saves the edit.
  4. The forecast is recomputed and the chart refreshes.

### 5. Inference API (FastAPI, local)
- `GET /subjects` and `GET /timeline?subject&from&to`: CGM, meals, activity and meds for charting.
- `POST /import/{source}`: CSV upload through the data adapters (Phase 3).
- `POST /meals` (multipart photo or JSON) → meal with estimate; `PATCH /meals/{id}` to edit; `DELETE /meals/{id}`.
- `POST /forecast {subject_id, as_of?}`. Planned meals are logged as meals with a future time (`origin=app`) and are picked up automatically; planned activity comes in Phase 5. The response is → `{times[], p10[], p50[], p90[], model_version, coverage_target, warnings[], disclaimer}`.
- `GET /models`: the active model plus its evaluation summary.

The model registry is `models/<name>/<version>/{model.*, conformal.json, features.yaml, metrics.json}`. The API loads the active model at startup. The pydantic schemas live in `t2p.core`, and the TypeScript client is generated with `openapi-typescript`.

### 6. Browser UI (React + TS + Vite)
- **Dashboard:**
  - **Main chart:** the last 24 h of CGM, then the 6 h p50 forecast as a dashed line with the p10–p90 band. A 70–180 target band is shaded, a "now" marker separates history from forecast, and meal markers can be clicked to edit.
  - **Activity strip:** a step bar chart underneath that shares the same x-axis.
  - **Side panel:** carbs-on-board, last-reading age, data-coverage warnings and model version.
- **Log meal:** take or upload a photo, see the estimate as a carb range with a confidence level, then edit the fields and save. Planned future meals can also be added for "what-if" forecasts.
- **Data:** import CSVs and see data gaps (Phase 3). In Phase 1 the header picks the synthetic subject, and a replayed "now" (±1 h / ±6 h) with a "show what actually happened" overlay stands in for live data.
- **Disclaimers:**
  - A first-run acknowledgment modal, and a persistent banner reading "Educational estimate — not medical advice, not for treatment or dosing decisions."
  - Forecasts are labeled as estimates, and the app gives no insulin or medication recommendations and no hypoglycemia alarms.
  - The UI says that data stays local and points users to their care team.
- **Chart library and accessibility:** Apache ECharts, which handles area-range bands and synced axes. Colors are colorblind-safe, glucose units can be switched, and the forecast is hidden when the API returns `forecast: null`.

### 7. Synthetic data generator (`t2p.synth`)
- **Model:** simple, deterministic and seeded, with per-subject T2D parameters:
  - basal glucose (110–160) with a dawn-phenomenon diurnal curve
  - meal response through a gamma-kernel glucose appearance, scaled by carbs, GI and a per-subject sensitivity; T2D shapes have higher, longer peaks
  - activity lowers glucose in proportion to steps, with a decaying after-effect
  - optional medication effects
  - AR(1) physiological noise
- **Sensor layer:** 15-minute sampling, measurement noise and drift, sensor warm-up gaps, random dropouts (minutes to hours), compression lows, and periods of missing wearable data.
- **Behavior layer:** randomized meal times and sizes, snacks, missed logs, walks and workouts, and step patterns that differ between weekdays and weekends.
- **Meal photos:** Pillow renders plate images with food labels, plus a `photo.json` sidecar holding the true macronutrients. The stub estimator uses this sidecar.
- **Output:** canonical parquet in `data/synthetic/`, created with `t2p synth --subjects 20 --days 28 --seed 0`. Running it twice with the same seed gives identical output.

### 8. Phases
- **Phase 0 (scaffold):**
  - uv project, ruff, mypy, pytest, import-linter
  - Vite app with eslint, vitest and Playwright
  - Makefile, `CLAUDE.md` and GitHub Actions CI
- **Phase 1 (end-to-end walking skeleton on synthetic data):**
  - canonical schemas and the synthetic generator
  - feature module, splits and leakage tests
  - baseline models with an empirical-quantile band and conformal calibration
  - the full API: SQLite, timeline, forecast, and meals with the stub estimator and edits
  - dashboard, log-meal flow and disclaimers
  - **Done when** `make synth train-baseline dev` shows the history, the forecast band and the meal-edit loop end to end, and `make check` passes.
- **Phase 2 (real model):**
  - LightGBM quantile multi-horizon model plus CQR
  - backtest harness and an HTML/Markdown evaluation report
  - model registry and promotion only when the model beats the baselines
- **Phase 3 (real data):**
  - ShanghaiT2DM adapter, including meds features and the dataset's meal logs
  - Dexcom/Libre CSV and Apple Health/Google Fit step importers
  - evaluation on held-out real subjects
- **Phase 4 (photo estimation):**
  - `VisionLLMEstimator` behind the interface
  - estimator evaluation on a labeled food dataset (for example, Nutrition5k)
  - a consent toggle
- **Phase 5:**
  - per-user fine-tuning and personalization
  - comparison with a sequence model
  - scenario/what-if UX, accessibility audit and packaging

### 9. Key tests
- **Leakage:** perturbing any data after time t leaves the features at t unchanged (property test with Hypothesis).
- **Splits:** no window overlaps across splits, and the embargo is respected.
- **Synthetic generator:** output is deterministic, its statistics are plausible (mean, TIR and gap fraction within configured ranges), and its schema validates.
- **Conformal calibration:** coverage on synthetic test data is within ±5% of the target.
- **API contract:** tests for every endpoint, plus `forecast: null` when data is insufficient.
- **Web:** component tests, and a Playwright e2e run of upload photo → edit carbs → forecast updates.

### 10. Implementation status
**Phase 0 and Phase 1 are done.**

On synthetic data (20 subjects × 28 days, held-out test period), `make synth train-baseline` gives:

| Model | Test MAE (mg/dL) | Band coverage | Band width (mg/dL) |
|---|---|---|---|
| Ridge (selected) | 15.9 | 0.81 | 52 |
| Ridge, no future-meal info | 17.1 | | |
| Profile blend | 18.5 | | |
| Persistence | 20.8 | | |

- **By horizon (ridge):** MAE is 7.7 at 30 min, 14.0 at 2 h and 20.9 at 6 h.
- **Cold start:** on four held-out subjects, ridge MAE is 16.1 against 22.1 for persistence.

These numbers only test the pipeline; they say nothing about clinical accuracy.

**Deferred to later phases:**
- Parkes error grid and CRPS
- CSV import and the Data page
- planned activity
- LightGBM quantile model

### 11. Claude Code setup
See `CLAUDE.md`. Project skills in `.claude/skills/`:
- `e2e-synth`: regenerate the synthetic data, train the baseline, start the API and web app, and smoke-test `/forecast` with Playwright.
- `add-data-adapter`: a checklist for a new source, covering mapping to the canonical schema, units and timezone, a fixture and adapter tests.
- `eval-report`: run the backtest and summarize per-horizon metrics against the baselines and the PI coverage.
- `leakage-audit`: review a feature or split diff against the no-leakage rules.

Optionally, a SessionStart hook can run `uv sync` and `pnpm install` in cloud sessions.

### 12. Phase 1 defaults (confirmed)
- **Grid:** 15-minute canonical grid, so the 6-hour horizon is 24 steps.
- **Display unit:** mg/dL by default, with a toggle for mmol/L.
- **Charts:** Apache ECharts, for range bands and synced x-axes.
- **Phase 1 data:** synthetic subjects only, plus meal-photo upload and editing through the stub/manual estimator. CSV importers come in Phase 3.
