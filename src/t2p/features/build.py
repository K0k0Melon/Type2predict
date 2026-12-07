"""Build the model matrix for every 15-minute anchor of one subject.

Causality rules (enforced by tests/test_features_leakage.py):
* Glucose at grid label t = last reading in (t-15min, t]; gaps bridged only by forward-fill
  of <= 30 min (never interpolation, which would peek at the next reading).
* Meals/steps/meds are binned with ceil(), i.e. an event becomes visible at the first label
  at or after it happened.
* The only intentionally forward-looking inputs are ``fut_abs_h``: carbs from meals that are
  logged/planned inside (t, t+6h]. At serving time only user-planned meals are passed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from t2p.core.constants import (
    GRID_MINUTES,
    HORIZON_STEPS,
    MAX_FILL_STEPS,
    MAX_READING_AGE_MIN,
    MIN_COVERAGE_6H,
    STEPS_PER_DAY,
    STEPS_PER_HOUR,
)
from t2p.core.grid import ceil_to_grid, glucose_on_grid, grid_index, sum_on_grid
from t2p.core.kinetics import erlang_cdf, exp_decay_kernel, meal_theta

H = HORIZON_STEPS
MEAL_MEMORY_STEPS = 48  # 12 h
_CAP_MIN = 720.0
_LAGS = (1, 2, 3, 4, 6, 8, 12, 16)
_ROLL = {"1h": 4, "3h": 12, "6h": 24}

FEATURE_NAMES: list[str] = (
    ["g0"]
    + [f"d_lag{k}" for k in _LAGS]
    + [f"{s}_{w}" for w in _ROLL for s in ("mean", "std", "min", "max")]
    + [
        "mean_24h",
        "mean_7d",
        "dev_7d",
        "slope_30",
        "accel_30",
        "coverage_6h",
        "min_since_valid",
        "n_missing_lags",
    ]
    + ["tod_sin", "tod_cos", "weekend"]
    + ["cob", "unconfirmed_cob", "carbs_6h", "carb_unc_6h", "min_since_meal"]
    + ["steps_30m", "steps_2h", "steps_6h", "wear_cov_2h", "aob", "min_since_active"]
    + ["met_ob", "has_meds", "future_meals_known"]
)
HORIZON_FEATURE_NAMES: list[str] = ["past_abs_h", "fut_abs_h"]


@dataclass
class FeatureSet:
    """Feature matrix for anchors (rows). Y holds raw observed glucose at t+h (NaN if missing)."""

    meta: pd.DataFrame  # subject_id, ts, tod_bin, valid
    X: pd.DataFrame  # (n, len(FEATURE_NAMES))
    Xh: np.ndarray  # (n, H, len(HORIZON_FEATURE_NAMES))
    Y: np.ndarray  # (n, H)

    def __len__(self) -> int:
        return len(self.meta)

    def take(self, rows: np.ndarray) -> FeatureSet:
        return FeatureSet(
            meta=self.meta.iloc[rows].reset_index(drop=True),
            X=self.X.iloc[rows].reset_index(drop=True),
            Xh=self.Xh[rows],
            Y=self.Y[rows],
        )

    @staticmethod
    def concat(parts: list[FeatureSet]) -> FeatureSet:
        return FeatureSet(
            meta=pd.concat([p.meta for p in parts], ignore_index=True),
            X=pd.concat([p.X for p in parts], ignore_index=True),
            Xh=np.concatenate([p.Xh for p in parts]),
            Y=np.concatenate([p.Y for p in parts]),
        )

    def without_future_meals(self) -> FeatureSet:
        Xh = self.Xh.copy()
        Xh[:, :, HORIZON_FEATURE_NAMES.index("fut_abs_h")] = 0.0
        X = self.X.copy()
        X["future_meals_known"] = 0.0
        return FeatureSet(self.meta, X, Xh, self.Y)


def _minutes_since(event: np.ndarray) -> np.ndarray:
    """Minutes since the last True in ``event`` (inclusive), capped; causal."""
    out = np.full(len(event), _CAP_MIN)
    last = -1
    for i, e in enumerate(event):
        if e:
            last = i
        if last >= 0:
            out[i] = min(_CAP_MIN, (i - last) * GRID_MINUTES)
    return out


def _causal_conv(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return np.convolve(x, kernel)[: len(x)]


def _meal_kinetics(
    meals: pd.DataFrame, index: pd.DatetimeIndex
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cob, unconfirmed_cob (n,), past_abs (n,H) and fut_abs (n,H)."""
    n = len(index)
    cob = np.zeros(n)
    ucob = np.zeros(n)
    past = np.zeros((n, H))
    fut = np.zeros((n, H))
    if meals.empty:
        return cob, ucob, past, fut
    t0 = index[0]
    hsteps = np.arange(1, H + 1)
    for m in meals.itertuples(index=False):
        b = int(
            (pd.Timestamp(m.ts).ceil(f"{GRID_MINUTES}min") - t0)
            / pd.Timedelta(minutes=GRID_MINUTES)
        )
        off = (
            index[0] + pd.Timedelta(minutes=GRID_MINUTES * b) - pd.Timestamp(m.ts)
        ).total_seconds() / 60.0
        theta = meal_theta(str(m.gi_class), float(m.fat_g), float(m.fiber_g))
        carbs = float(m.carbs_g)
        # Past meal effects for anchors a >= b.
        j = np.arange(MEAL_MEMORY_STEPS)
        a = b + j
        ok = (a >= 0) & (a < n)
        if ok.any():
            elapsed = j[ok] * GRID_MINUTES + off
            remaining = carbs * (1 - erlang_cdf(elapsed, theta))
            cob[a[ok]] += remaining
            if not bool(m.confirmed):
                ucob[a[ok]] += remaining
            el_h = elapsed[:, None] + hsteps[None, :] * GRID_MINUTES
            past[a[ok]] += carbs * (erlang_cdf(el_h, theta) - erlang_cdf(elapsed, theta)[:, None])
        # Future meal effects for anchors a in [b-H, b-1] (meal not yet known at a).
        k = np.arange(1, H + 1)  # b - a
        a = b - k
        ok = (a >= 0) & (a < n)
        if ok.any():
            lead = k[ok] * GRID_MINUTES - off  # minutes from anchor a to meal
            el_h = hsteps[None, :] * GRID_MINUTES - lead[:, None]
            fut[a[ok]] += carbs * erlang_cdf(el_h, theta)
    return cob, ucob, past, fut


def build_features(
    cgm: pd.DataFrame,
    meals: pd.DataFrame,
    activity: pd.DataFrame,
    meds: pd.DataFrame,
    tz: str,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    subject_id: str = "",
    future_meals_known: bool = True,
) -> FeatureSet:
    """Features for every grid anchor in [start, end] for one subject."""
    if start is None:
        start = pd.Timestamp(cgm["ts"].min())
    if end is None:
        end = pd.Timestamp(cgm["ts"].max())
    idx = grid_index(start, end)
    n = len(idx)

    g = glucose_on_grid(cgm, idx)
    obs = g.notna()
    gf = g.ffill(limit=MAX_FILL_STEPS)

    f: dict[str, np.ndarray | pd.Series] = {}
    f["g0"] = gf
    lagged = {k: gf.shift(k) for k in _LAGS}
    for k, s in lagged.items():
        f[f"d_lag{k}"] = gf - s
    f["n_missing_lags"] = sum(s.isna().astype(float) for s in lagged.values())
    for w, steps in _ROLL.items():
        r = gf.rolling(steps, min_periods=max(2, steps // 2))
        f[f"mean_{w}"], f[f"std_{w}"] = r.mean(), r.std()
        f[f"min_{w}"], f[f"max_{w}"] = r.min(), r.max()
    f["mean_24h"] = gf.rolling(STEPS_PER_DAY, min_periods=STEPS_PER_DAY // 4).mean()
    f["mean_7d"] = gf.rolling(7 * STEPS_PER_DAY, min_periods=STEPS_PER_DAY // 2).mean()
    f["dev_7d"] = gf - f["mean_7d"]
    slope = (gf - gf.shift(2)) / (2 * GRID_MINUTES)
    f["slope_30"] = slope
    f["accel_30"] = slope - slope.shift(2)
    coverage = obs.astype(float).rolling(6 * STEPS_PER_HOUR, min_periods=1).mean()
    f["coverage_6h"] = coverage
    min_since_valid = _minutes_since(obs.to_numpy())
    f["min_since_valid"] = min_since_valid

    loc = idx.tz_convert(tz)
    hours = np.asarray(loc.hour + loc.minute / 60.0, dtype=float)
    f["tod_sin"] = np.sin(2 * np.pi * hours / 24)
    f["tod_cos"] = np.cos(2 * np.pi * hours / 24)
    f["weekend"] = (np.asarray(loc.day_of_week) >= 5).astype(float)

    # Meals.
    meals = meals.sort_values("ts") if len(meals) else meals
    cob, ucob, past_abs, fut_abs = _meal_kinetics(meals, idx)
    carbs = sum_on_grid(meals["ts"], meals["carbs_g"], idx) if len(meals) else pd.Series(0.0, idx)
    unc = (
        sum_on_grid(meals["ts"], meals["carbs_high_g"] - meals["carbs_low_g"], idx)
        if len(meals)
        else pd.Series(0.0, idx)
    )
    f["cob"], f["unconfirmed_cob"] = cob, ucob
    f["carbs_6h"] = carbs.rolling(24, min_periods=1).sum()
    f["carb_unc_6h"] = unc.rolling(24, min_periods=1).sum()
    f["min_since_meal"] = _minutes_since((carbs > 0).to_numpy())

    # Activity: "no wear data" is distinct from "0 steps".
    if len(activity):
        worn = activity[activity["wear_flag"]]
        steps = sum_on_grid(worn["ts"], worn["steps"], idx)
        wear = sum_on_grid(activity["ts"], activity["wear_flag"].astype(float), idx).clip(0, 1)
    else:
        steps = pd.Series(0.0, idx)
        wear = pd.Series(0.0, idx)
    f["steps_30m"] = steps.rolling(2, min_periods=1).sum()
    f["steps_2h"] = steps.rolling(8, min_periods=1).sum()
    f["steps_6h"] = steps.rolling(24, min_periods=1).sum()
    f["wear_cov_2h"] = wear.rolling(8, min_periods=1).mean()
    f["aob"] = _causal_conv(steps.to_numpy() / 1000.0, exp_decay_kernel(60.0, 24))
    f["min_since_active"] = _minutes_since((steps > 1000).to_numpy())

    # Medications (optional; metformin-equivalent mg/1000 on board).
    if len(meds):
        dose = sum_on_grid(meds["ts"], meds["dose"], idx).to_numpy() / 1000.0
        f["met_ob"] = _causal_conv(dose, exp_decay_kernel(360.0, 96))
        f["has_meds"] = np.ones(n)
    else:
        f["met_ob"] = np.zeros(n)
        f["has_meds"] = np.zeros(n)
    f["future_meals_known"] = np.full(n, 1.0 if future_meals_known else 0.0)

    X = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in f.items()}, index=range(n))
    X = X[FEATURE_NAMES]
    Xh = np.stack([past_abs, fut_abs], axis=-1)
    if not future_meals_known:
        Xh[:, :, 1] = 0.0

    graw = g.to_numpy()
    Y = np.full((n, H), np.nan)
    for h in range(1, H + 1):
        Y[: n - h, h - 1] = graw[h:]

    valid = (
        gf.notna().to_numpy()
        & (min_since_valid <= MAX_READING_AGE_MIN)
        & (coverage.to_numpy() >= MIN_COVERAGE_6H)
    )
    tod_bin = (loc.hour * STEPS_PER_HOUR + loc.minute // GRID_MINUTES).to_numpy()
    meta = pd.DataFrame({"subject_id": subject_id, "ts": idx, "tod_bin": tod_bin, "valid": valid})
    return FeatureSet(meta=meta, X=X, Xh=Xh, Y=Y)


def subject_meals_known(meals: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Meals usable at serving time: everything up to as_of (future = planned only)."""
    return meals[ceil_to_grid(meals["ts"]) <= as_of]
