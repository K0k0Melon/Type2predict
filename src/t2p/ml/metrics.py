"""Per-horizon forecast metrics. NaN targets (missing CGM) are excluded, never imputed."""

from __future__ import annotations

from typing import Any

import numpy as np

from t2p.core.constants import GRID_MINUTES, TARGET_HIGH_MGDL, TARGET_LOW_MGDL

REPORT_STEPS = (2, 4, 8, 16, 24)  # 30, 60, 120, 240, 360 min


def _pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    d = y - q
    return np.maximum(tau * d, (tau - 1) * d)


def evaluate(
    y: np.ndarray,
    p50: np.ndarray,
    lo: np.ndarray | None = None,
    hi: np.ndarray | None = None,
    lo_q: float = 0.1,
    hi_q: float = 0.9,
) -> dict[str, Any]:
    """Return {'per_horizon': {minutes: {...}}, 'mean': {...}}."""
    per: dict[str, dict[str, float]] = {}
    for h in range(y.shape[1]):
        ok = ~np.isnan(y[:, h])
        yt, pt = y[ok, h], p50[ok, h]
        if not len(yt):
            continue
        err = pt - yt
        m = {
            "n": float(len(yt)),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mard": float(np.mean(np.abs(err) / yt) * 100),
            "tir_agreement": float(
                np.mean(
                    ((yt >= TARGET_LOW_MGDL) & (yt <= TARGET_HIGH_MGDL))
                    == ((pt >= TARGET_LOW_MGDL) & (pt <= TARGET_HIGH_MGDL))
                )
            ),
            "pinball_p50": float(np.mean(_pinball(yt, pt, 0.5))),
        }
        if lo is not None and hi is not None:
            lt, ht = lo[ok, h], hi[ok, h]
            m["coverage"] = float(np.mean((yt >= lt) & (yt <= ht)))
            m["width"] = float(np.mean(ht - lt))
            m["pinball_mean"] = float(
                np.mean(_pinball(yt, lt, lo_q) + _pinball(yt, pt, 0.5) + _pinball(yt, ht, hi_q)) / 3
            )
        per[str((h + 1) * GRID_MINUTES)] = m
    keys = list(next(iter(per.values())).keys()) if per else []
    mean = {k: float(np.mean([v[k] for v in per.values()])) for k in keys if k != "n"}
    return {"per_horizon": per, "mean": mean}


def report_rows(metrics: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Subset of per-horizon metrics at the standard reporting horizons."""
    per = metrics["per_horizon"]
    return {k: per[k] for k in (str(s * GRID_MINUTES) for s in REPORT_STEPS) if k in per}
