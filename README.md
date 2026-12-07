# Type2predict

**Educational / research software - not a medical device.** It does not provide diagnosis,
treatment, or medication/insulin dosing advice, and it does not alert on low or high glucose.

Type2predict forecasts glucose for the next 6 hours for people with Type 2 diabetes from CGM history,
meal photos (carb estimates you can edit) and step counts, and shows the forecast with a calibrated
80% uncertainty range in a local browser app. Phase 1 runs entirely on synthetic data.

![Dashboard: CGM history, 6-hour forecast with 80% range, meals and steps](docs/dashboard.png)

## Quick start

Requires Python ≥ 3.12 with [uv](https://docs.astral.sh/uv/), Node 22 and pnpm 10.

```bash
make setup            # uv sync + pnpm install
make synth            # 20 synthetic people x 28 days + demo meal photos -> data/synthetic
make train-baseline   # train, calibrate, evaluate; activates the best model in models/
make dev              # API on :8000, web app on http://localhost:5173
```

In the app, move the replayed "now" with the ±1 h / ±6 h buttons, tick **Show what actually
happened** to compare the forecast with the held-out data, and use **Log meal** to upload one of the
demo photos from `data/synthetic/photos/` (the demo estimator only recognises these). Edit the
estimate and save to see the forecast update.

## Development

```bash
make check            # lint, import contracts, mypy, pytest, OpenAPI drift, web lint/typecheck/tests
make e2e              # Playwright end-to-end run (self-contained)
make help             # all targets
```

See [`plan.md`](plan.md) for the architecture and phases and [`CLAUDE.md`](CLAUDE.md) for conventions.
