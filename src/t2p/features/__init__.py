"""Feature engineering shared by training and serving. Everything at anchor t uses data <= t,
except the explicit known-future meal covariates (meals logged/planned inside the horizon)."""

from t2p.features.build import FEATURE_NAMES, HORIZON_FEATURE_NAMES, FeatureSet, build_features

__all__ = ["FEATURE_NAMES", "HORIZON_FEATURE_NAMES", "FeatureSet", "build_features"]
