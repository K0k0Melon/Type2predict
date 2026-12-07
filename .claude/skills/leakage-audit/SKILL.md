---
name: leakage-audit
description: Review a diff touching features, splits, kinetics, training or serving for time-series leakage and train/serve skew.
---

Check each item and cite file:line for any violation:
1. Every feature at anchor t uses only data with grid label ≤ t (`ceil` binning in `t2p.core.grid`).
   Only `fut_abs_h` may see meals in (t, t+6h]; at serving those must be user-planned (`origin='app'`).
2. No interpolation / centered windows / `bfill` / `shift(-k)` on inputs (targets only).
3. Scalers, fill values, profiles and hyper-parameters are fit on `train` (or `val` for selection);
   conformal offsets on `cal` only; nothing fit on `test`.
4. Splits stay per-subject chronological with the embargo from `t2p.ml.splits`.
5. Serving (`t2p.api.service.ForecastService.forecast`) calls the same `build_features` with data
   filtered to ≤ as_of.
6. `tests/test_features_leakage.py` covers any new feature; run `uv run pytest tests/test_features_leakage.py`.
