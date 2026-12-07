"""Features at anchor t must not depend on data after t (except the explicit known-future
meal covariate ``fut_abs_h``, which may only see meals inside (t, t + 6 h])."""

from functools import cache

import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from t2p.core.constants import GRID_MINUTES, HORIZON_STEPS
from t2p.features import FEATURE_NAMES, build_features
from t2p.features.build import HORIZON_FEATURE_NAMES
from t2p.synth import SynthConfig, generate

FUT = HORIZON_FEATURE_NAMES.index("fut_abs_h")
PAST = HORIZON_FEATURE_NAMES.index("past_abs_h")


@cache
def _subject():
    ds = generate(SynthConfig(n_subjects=1, days=10, seed=3))
    return ds, str(ds.subjects["tz"].iloc[0])


def _build(cgm, meals, act, meds, tz, start, end):
    return build_features(cgm, meals, act, meds, tz, start=start, end=end)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(anchor_step=st.integers(min_value=96, max_value=8 * 96), seed=st.integers(0, 10_000))
def test_no_future_leakage(anchor_step: int, seed: int):
    ds, tz = _subject()
    start = pd.Timestamp(ds.cgm["ts"].min()).floor("15min")
    end = start + pd.Timedelta(days=10)
    t = start + pd.Timedelta(minutes=GRID_MINUTES * anchor_step)
    horizon_end = t + pd.Timedelta(minutes=GRID_MINUTES * HORIZON_STEPS)
    rng = np.random.default_rng(seed)

    base = _build(ds.cgm, ds.meals, ds.activity, ds.meds, tz, start, end)

    cgm = ds.cgm.copy()
    after = cgm["ts"] > t
    cgm.loc[after, "glucose_mgdl"] = rng.uniform(40, 400, after.sum())
    cgm = cgm[~(after & (rng.random(len(cgm)) < 0.3))]  # also drop some future readings
    act = ds.activity.copy()
    a_after = act["ts"] > t
    act.loc[a_after, "steps"] = rng.uniform(0, 5000, a_after.sum())
    act.loc[a_after, "wear_flag"] = rng.random(a_after.sum()) < 0.5
    meds = ds.meds.copy()
    meds.loc[meds["ts"] > t, "dose"] *= 3
    meals = ds.meals.copy()
    beyond = meals["ts"] > horizon_end
    meals.loc[beyond, "carbs_g"] = rng.uniform(0, 200, beyond.sum())
    extra = meals.iloc[:1].assign(ts=horizon_end + pd.Timedelta(minutes=20), meal_id="x")
    meals = pd.concat([meals, extra])

    pert = _build(cgm, meals, act, meds, tz, start, end)
    i = int(np.flatnonzero(base.meta["ts"] == t)[0])
    pd.testing.assert_series_equal(base.X.iloc[i][FEATURE_NAMES], pert.X.iloc[i][FEATURE_NAMES])
    np.testing.assert_allclose(base.Xh[i], pert.Xh[i])
    assert base.meta["valid"].iloc[i] == pert.meta["valid"].iloc[i]


def test_meal_inside_horizon_only_moves_future_covariate():
    ds, tz = _subject()
    start = pd.Timestamp(ds.cgm["ts"].min()).floor("15min")
    end = start + pd.Timedelta(days=10)
    t = start + pd.Timedelta(days=5)
    planned = ds.meals.iloc[:1].assign(ts=t + pd.Timedelta(minutes=50), meal_id="p", carbs_g=80.0)
    meals = ds.meals[(ds.meals["ts"] <= t) | (ds.meals["ts"] > t + pd.Timedelta(hours=7))]
    a = _build(ds.cgm, meals, ds.activity, ds.meds, tz, start, end)
    b = _build(ds.cgm, pd.concat([meals, planned]), ds.activity, ds.meds, tz, start, end)
    i = int(np.flatnonzero(a.meta["ts"] == t)[0])
    pd.testing.assert_series_equal(a.X.iloc[i], b.X.iloc[i])
    np.testing.assert_allclose(a.Xh[i, :, PAST], b.Xh[i, :, PAST])
    fut = b.Xh[i, :, FUT] - a.Xh[i, :, FUT]
    assert fut[:3].max() == 0  # meal at +50 min not absorbed before it is eaten
    assert fut[-1] > 70  # mostly absorbed 6 h later
    assert np.all(np.diff(fut) >= -1e-9)


def test_targets_are_raw_future_readings():
    ds, tz = _subject()
    fs = build_features(ds.cgm, ds.meals, ds.activity, ds.meds, tz)
    g = fs.X["g0"].to_numpy()
    # Y[t, h] equals the (unfilled) reading at t+h; spot check horizon 1 where observed.
    ok = ~np.isnan(fs.Y[:-1, 0]) & ~np.isnan(g[1:])
    np.testing.assert_allclose(fs.Y[:-1, 0][ok], g[1:][ok])
