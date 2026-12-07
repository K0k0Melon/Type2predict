"""Canonical data model.

Tables are long-format pandas DataFrames with the column specs below (timestamps are
tz-aware UTC). API payloads are pydantic models.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel as _PydanticBase
from pydantic import ConfigDict, Field

from t2p.core.constants import DISCLAIMER

# ---------------------------------------------------------------- table specs

TABLE_COLUMNS: dict[str, dict[str, str]] = {
    "subjects": {
        "subject_id": "string",
        "tz": "string",
        "diabetes_type": "string",
        "meds_profile": "string",
    },
    "cgm": {
        "subject_id": "string",
        "ts": "datetime64[ns, UTC]",
        "glucose_mgdl": "float64",
        "source": "string",
        "quality_flag": "string",
    },
    "meals": {
        "meal_id": "string",
        "subject_id": "string",
        "ts": "datetime64[ns, UTC]",
        "carbs_g": "float64",
        "carbs_low_g": "float64",
        "carbs_high_g": "float64",
        "protein_g": "float64",
        "fat_g": "float64",
        "fiber_g": "float64",
        "gi_class": "string",
        "source": "string",
        "confirmed": "bool",
    },
    "activity": {
        "subject_id": "string",
        "ts": "datetime64[ns, UTC]",
        "steps": "float64",
        "active_min": "float64",
        "wear_flag": "bool",
    },
    "meds": {
        "subject_id": "string",
        "ts": "datetime64[ns, UTC]",
        "drug_class": "string",
        "dose": "float64",
        "unit": "string",
    },
}

GiClass = Literal["low", "medium", "high"]
MealSource = Literal["dataset", "estimate", "user"]


class SchemaError(ValueError):
    pass


def validate_table(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Check required columns, coerce dtypes, and return a copy in canonical column order."""
    spec = TABLE_COLUMNS[kind]
    missing = set(spec) - set(df.columns)
    if missing:
        raise SchemaError(f"{kind}: missing columns {sorted(missing)}")
    out = df[list(spec)].copy()
    for col, dtype in spec.items():
        if dtype.startswith("datetime64"):
            out[col] = pd.to_datetime(out[col], utc=True).astype("datetime64[ns, UTC]")
        else:
            out[col] = out[col].astype(dtype)
    if "ts" in out.columns and out["ts"].isna().any():
        raise SchemaError(f"{kind}: null timestamps")
    return out


def empty_table(kind: str) -> pd.DataFrame:
    spec = TABLE_COLUMNS[kind]
    return validate_table(pd.DataFrame({c: pd.Series(dtype="object") for c in spec}), kind)


# ---------------------------------------------------------------- API models


class BaseModel(_PydanticBase):
    # Fields with defaults are always present in responses -> required in the OpenAPI output
    # schema, so the generated TypeScript types need no undefined checks.
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)


class MealEstimate(BaseModel):
    """Output of a MealEstimator. Stored immutably."""

    items: list[str] = Field(default_factory=list)
    carbs_g: float = Field(ge=0)
    carbs_low_g: float = Field(ge=0)
    carbs_high_g: float = Field(ge=0)
    protein_g: float = Field(default=0, ge=0)
    fat_g: float = Field(default=0, ge=0)
    fiber_g: float = Field(default=0, ge=0)
    gi_class: GiClass = "medium"
    confidence: float = Field(ge=0, le=1)
    estimator_name: str
    estimator_version: str
    notes: str = ""


class MealFields(BaseModel):
    carbs_g: float = Field(ge=0, le=500)
    protein_g: float = Field(default=0, ge=0, le=300)
    fat_g: float = Field(default=0, ge=0, le=300)
    fiber_g: float = Field(default=0, ge=0, le=150)
    gi_class: GiClass = "medium"


class MealPatch(BaseModel):
    ts: datetime | None = None
    carbs_g: float | None = Field(default=None, ge=0, le=500)
    protein_g: float | None = Field(default=None, ge=0, le=300)
    fat_g: float | None = Field(default=None, ge=0, le=300)
    fiber_g: float | None = Field(default=None, ge=0, le=150)
    gi_class: GiClass | None = None


class Meal(BaseModel):
    meal_id: str
    subject_id: str
    ts: datetime
    carbs_g: float
    carbs_low_g: float
    carbs_high_g: float
    protein_g: float
    fat_g: float
    fiber_g: float
    gi_class: GiClass
    source: MealSource
    confirmed: bool
    origin: Literal["dataset", "app"] = "app"
    has_photo: bool = False
    estimate: MealEstimate | None = None


class SubjectInfo(BaseModel):
    subject_id: str
    tz: str
    diabetes_type: str
    meds_profile: str
    data_start: datetime
    data_end: datetime
    default_as_of: datetime


class Point(BaseModel):
    ts: datetime
    value: float


class Timeline(BaseModel):
    subject_id: str
    as_of: datetime
    cgm: list[Point]
    actual_future: list[Point]
    activity: list[Point]
    meals: list[Meal]


class ForecastRequest(BaseModel):
    subject_id: str
    as_of: datetime | None = None


class ForecastResponse(BaseModel):
    subject_id: str
    as_of: datetime
    available: bool
    reason: str | None = None
    times: list[datetime] = Field(default_factory=list)
    p10: list[float] = Field(default_factory=list)
    p50: list[float] = Field(default_factory=list)
    p90: list[float] = Field(default_factory=list)
    coverage_target: float = 0.8
    model_name: str = ""
    model_version: str = ""
    carbs_on_board_g: float | None = None
    last_reading_age_min: float | None = None
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER


class ModelInfo(BaseModel):
    name: str
    version: str
    kind: str
    created_at: str
    metrics: dict[str, object]
