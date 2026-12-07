"""Meal-photo estimation behind a pluggable interface. Output is a structured MealEstimate;
the forecasting layer only ever sees the resulting numbers."""

from t2p.meals.estimators import (
    ESTIMATORS,
    ManualEstimator,
    MealEstimator,
    StubEstimator,
    get_estimator,
)

__all__ = ["ESTIMATORS", "ManualEstimator", "MealEstimator", "StubEstimator", "get_estimator"]
