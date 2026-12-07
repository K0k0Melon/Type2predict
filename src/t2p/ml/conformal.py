"""Split-conformal prediction bands per horizon step.

Given calibration residuals r = y - p50 for horizon h, the band is
    [p50 + q_lo(h), p50 + q_hi(h)]
with q_lo / q_hi the finite-sample-adjusted alpha/2 and 1-alpha/2 residual quantiles.
Each one-sided bound is valid at level 1 - alpha/2, so the band covers >= 1 - alpha
(on exchangeable data).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from t2p.core.constants import GLUCOSE_MAX_MGDL, GLUCOSE_MIN_MGDL


@dataclass
class ConformalBands:
    coverage: float
    q_lo: np.ndarray  # (H,)
    q_hi: np.ndarray  # (H,)
    n_cal: list[int]

    @classmethod
    def fit(cls, y: np.ndarray, p50: np.ndarray, coverage: float = 0.8) -> ConformalBands:
        alpha = 1 - coverage
        H = y.shape[1]
        q_lo, q_hi, n_cal = np.zeros(H), np.zeros(H), []
        for h in range(H):
            r = (y[:, h] - p50[:, h])[~np.isnan(y[:, h])]
            n = len(r)
            n_cal.append(n)
            if n == 0:
                raise ValueError(f"No calibration residuals for horizon {h + 1}")
            level = min(1.0, np.ceil((n + 1) * (1 - alpha / 2)) / n)
            q_hi[h] = np.quantile(r, level, method="higher")
            q_lo[h] = np.quantile(r, 1 - level, method="lower")
        return cls(coverage=coverage, q_lo=q_lo, q_hi=q_hi, n_cal=n_cal)

    def apply(self, p50: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lo = np.clip(p50 + self.q_lo[None, :], GLUCOSE_MIN_MGDL, GLUCOSE_MAX_MGDL)
        hi = np.clip(p50 + self.q_hi[None, :], GLUCOSE_MIN_MGDL, GLUCOSE_MAX_MGDL)
        return lo, hi

    def to_dict(self) -> dict[str, Any]:
        return {
            "coverage": self.coverage,
            "q_lo": self.q_lo.tolist(),
            "q_hi": self.q_hi.tolist(),
            "n_cal": self.n_cal,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ConformalBands:
        return cls(
            float(d["coverage"]), np.asarray(d["q_lo"]), np.asarray(d["q_hi"]), list(d["n_cal"])
        )
