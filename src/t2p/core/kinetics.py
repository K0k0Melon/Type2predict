"""Simple absorption kernels shared by the synthetic simulator and feature engineering.

Carb absorption follows an Erlang(k=2) curve with time constant theta (minutes):
    CDF(t) = 1 - exp(-t/theta) * (1 + t/theta)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from t2p.core.constants import GRID_MINUTES

GI_THETA_MIN: dict[str, float] = {"high": 30.0, "medium": 45.0, "low": 65.0}


def meal_theta(gi_class: str, fat_g: float = 0.0, fiber_g: float = 0.0) -> float:
    """Absorption time constant in minutes; fat and fiber slow absorption."""
    base = GI_THETA_MIN.get(gi_class, GI_THETA_MIN["medium"])
    return base * (1.0 + min(0.6, 0.008 * fat_g + 0.015 * fiber_g))


def erlang_cdf(t_min: ArrayLike, theta: float) -> NDArray[np.float64]:
    t = np.maximum(np.asarray(t_min, dtype=float), 0.0)
    x = t / theta
    return 1.0 - np.exp(-x) * (1.0 + x)


def absorbed_between(t0_min: ArrayLike, t1_min: ArrayLike, theta: float) -> NDArray[np.float64]:
    """Fraction of a meal absorbed between t0 and t1 minutes after eating."""
    return erlang_cdf(t1_min, theta) - erlang_cdf(t0_min, theta)


def step_kernel(theta: float, n_steps: int) -> NDArray[np.float64]:
    """Fraction absorbed in each grid step k (covering (k-1, k] steps after the meal bin)."""
    edges = np.arange(n_steps + 1) * GRID_MINUTES
    return np.diff(erlang_cdf(edges, theta))


def exp_decay_kernel(tau_min: float, n_steps: int) -> NDArray[np.float64]:
    return np.exp(-np.arange(n_steps) * GRID_MINUTES / tau_min)
