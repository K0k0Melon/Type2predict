---
name: add-data-adapter
description: Checklist for adding a new data source (e.g. ShanghaiT2DM, Dexcom/Libre CSV, Apple Health steps) that converts raw files into the canonical tables.
---

1. Add `src/t2p/data/<source>.py` exposing `load_<source>(path) -> CanonicalData`.
   Do not import from ml/meals/api (import-linter enforces layers).
2. Map to `t2p.core.schemas.TABLE_COLUMNS` and finish with `validate_table(df, kind)`:
   - timestamps -> tz-aware UTC; keep the subject's IANA tz in `subjects.tz`
   - glucose -> mg/dL (mmol/L x 18.016); drop/flag sensor errors in `quality_flag`
   - activity: distinguish "0 steps" from "not worn" via `wear_flag`
   - meals: `source="dataset"`, `confirmed=True` unless the dataset says otherwise;
     unknown macros = 0, `carbs_low_g = carbs_high_g = carbs_g`
   - meds: `drug_class` lowercase (metformin, basal_insulin, sulfonylurea, glp1, ...)
3. Add a tiny *fabricated* fixture under `tests/fixtures/<source>/` (never real patient rows) and
   `tests/test_data_<source>.py` covering units, tz conversion, dedup and schema validation.
4. Wire a `t2p ingest <source>` subcommand writing parquet to `data/<source>/`.
5. Run `make check`, then `uv run t2p train --data data/<source>` and compare with synthetic results.
