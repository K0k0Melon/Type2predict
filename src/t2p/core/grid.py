"""15-minute grid helpers. All binning is causal: a grid label t covers (t - 15 min, t]."""

from __future__ import annotations

import pandas as pd

from t2p.core.constants import GRID_MINUTES

FREQ = f"{GRID_MINUTES}min"


def ceil_to_grid(ts: pd.Series | pd.DatetimeIndex) -> pd.Series | pd.DatetimeIndex:
    """Map event times to the first grid label at which they are known (ceil)."""
    return ts.dt.ceil(FREQ) if isinstance(ts, pd.Series) else ts.ceil(FREQ)


def floor_ts(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.floor(FREQ)


def grid_index(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Inclusive grid between floor(start) and floor(end), UTC."""
    return pd.date_range(floor_ts(start), floor_ts(end), freq=FREQ, tz="UTC")


def glucose_on_grid(cgm: pd.DataFrame, index: pd.DatetimeIndex) -> pd.Series:
    """Most recent reading in (t - 15 min, t] for each grid label t; NaN if none."""
    if cgm.empty:
        return pd.Series(float("nan"), index=index, name="glucose")
    df = cgm[["ts", "glucose_mgdl"]].sort_values("ts")
    bins = ceil_to_grid(df["ts"])
    s = df.groupby(bins)["glucose_mgdl"].last()
    return s.reindex(index).rename("glucose")


def sum_on_grid(ts: pd.Series, values: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Sum event values into causal grid bins (ceil); 0 where no events."""
    if len(ts) == 0:
        return pd.Series(0.0, index=index)
    s = pd.Series(values.to_numpy(dtype=float)).groupby(ceil_to_grid(ts).to_numpy()).sum()
    s.index = pd.DatetimeIndex(s.index)
    return s.reindex(index, fill_value=0.0)
