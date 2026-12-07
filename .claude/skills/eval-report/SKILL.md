---
name: eval-report
description: Run training/backtest and summarize per-horizon forecast quality versus baselines, including uncertainty-band coverage. Use when asked how good the model is or after modelling changes.
---

1. `uv run t2p train --config configs/model_baseline.yaml [--data <dir>]` (or `make evaluate` for the
   active model without retraining).
2. Summarize from the printed report / `models/<name>/<version>/metrics.json`:
   - test MAE, MARD, TIR agreement at 30/60/120/240/360 min for the selected model
   - skill vs `persistence` and `profile_blend` (percent MAE reduction)
   - band coverage vs target (0.80) and width per horizon; flag |coverage - 0.8| > 0.05
   - with vs without future-meal information
   - cold-start (held-out subjects) vs persistence
3. Never describe results as clinically validated; synthetic results only test the pipeline.
