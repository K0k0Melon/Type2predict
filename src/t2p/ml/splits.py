"""Per-subject chronological splits with embargo (no random splits of time series)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from t2p.core.constants import HORIZON_STEPS, LOOKBACK_STEPS

EMBARGO_STEPS = LOOKBACK_STEPS + HORIZON_STEPS  # 30 h


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.70
    val: float = 0.15
    cal_fraction_of_val: float = 1 / 3  # carved from the END of validation
    embargo_steps: int = EMBARGO_STEPS


def chronological_split(meta: pd.DataFrame, cfg: SplitConfig | None = None) -> np.ndarray:
    """Label each anchor row 'train' | 'val' | 'cal' | 'test' | 'gap'.

    For each subject the anchor timeline is cut at fractions of its length. Anchors whose
    horizon would cross a boundary, plus an embargo of lookback + horizon after it, are 'gap'.
    """
    cfg = cfg or SplitConfig()
    labels = np.full(len(meta), "gap", dtype=object)
    for _, rows in meta.groupby("subject_id").indices.items():
        rows = np.asarray(rows)
        order = rows[np.argsort(meta["ts"].to_numpy()[rows])]
        n = len(order)
        t1 = int(n * cfg.train)
        t2 = int(n * (cfg.train + cfg.val))
        e, h = cfg.embargo_steps, HORIZON_STEPS
        segments = [
            ("train", 0, t1 - h),
            ("val", t1 + e, t2 - h),
            ("test", t2 + e, n - h),
        ]
        for name, a, b in segments:
            if b > a:
                labels[order[a:b]] = name
        # Calibration: the tail of validation (targets stay inside validation).
        val_rows = order[t1 + e : max(t1 + e, t2 - h)]
        n_cal = int(len(val_rows) * cfg.cal_fraction_of_val)
        if n_cal:
            labels[val_rows[-n_cal:]] = "cal"
            # Keep val-fit anchors' horizons out of the calibration window.
            labels[val_rows[max(0, len(val_rows) - n_cal - h) : len(val_rows) - n_cal]] = "gap"
    return labels
