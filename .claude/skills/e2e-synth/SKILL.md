---
name: e2e-synth
description: Regenerate synthetic data, retrain the Phase 1 model and verify the full app end-to-end (API + web + Playwright). Use after changes to synth, features, ml, api or web that could break the pipeline.
---

1. `make synth train-baseline` - confirm the report selects a model that beats `persistence` and test
   coverage is within ~0.05 of 0.80.
2. `make check` - must pass.
3. `make e2e` - self-contained Playwright run (ports 8001/5174, data in `data/e2e`).
4. If UI changed, start `make dev` in the background and take a screenshot of http://localhost:5173
   with Playwright (acknowledge the disclaimer modal first) and look at it.
5. Report the MAE / coverage numbers and any failures verbatim.
