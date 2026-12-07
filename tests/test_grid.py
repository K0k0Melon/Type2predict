import pandas as pd

from t2p.core.grid import glucose_on_grid, grid_index, sum_on_grid


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def test_events_are_visible_from_the_next_grid_label():
    idx = grid_index(ts("2026-01-01 12:00"), ts("2026-01-01 13:00"))
    s = sum_on_grid(
        pd.Series([ts("2026-01-01 12:07"), ts("2026-01-01 12:15")]), pd.Series([10.0, 5.0]), idx
    )
    assert s[ts("2026-01-01 12:00")] == 0
    assert s[ts("2026-01-01 12:15")] == 15


def test_glucose_uses_latest_reading_in_bin_and_leaves_gaps():
    idx = grid_index(ts("2026-01-01 12:00"), ts("2026-01-01 12:45"))
    cgm = pd.DataFrame(
        {
            "ts": [ts("2026-01-01 11:58"), ts("2026-01-01 12:03"), ts("2026-01-01 12:14")],
            "glucose_mgdl": [100.0, 110.0, 120.0],
        }
    )
    g = glucose_on_grid(cgm, idx)
    assert g[ts("2026-01-01 12:00")] == 100
    assert g[ts("2026-01-01 12:15")] == 120
    assert g[ts("2026-01-01 12:30")] != g[ts("2026-01-01 12:30")]  # NaN
