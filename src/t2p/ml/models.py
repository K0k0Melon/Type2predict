"""Phase 1 forecasters. All predict p50 glucose (mg/dL) for horizons 1..H; bands come from
conformal calibration (t2p.ml.conformal).

* persistence    - last value carried forward
* profile_blend  - decays from g0 toward the subject's time-of-day profile (fit on train)
* damped_trend   - damped extrapolation of the 30-min slope
* ridge_direct   - one ridge regression per horizon on all features (+ meal kinetics)
"""

from __future__ import annotations

from typing import Any, ClassVar, Protocol

import numpy as np
import pandas as pd

from t2p.core.constants import (
    GLUCOSE_MAX_MGDL,
    GLUCOSE_MIN_MGDL,
    GRID_MINUTES,
    HORIZON_STEPS,
    STEPS_PER_DAY,
)
from t2p.features import FEATURE_NAMES, HORIZON_FEATURE_NAMES, FeatureSet

H = HORIZON_STEPS
_HSTEPS = np.arange(1, H + 1)


def _clip(a: np.ndarray) -> np.ndarray:
    return np.clip(a, GLUCOSE_MIN_MGDL, GLUCOSE_MAX_MGDL)


class Forecaster(Protocol):
    kind: str

    def fit(self, fs: FeatureSet) -> None: ...
    def predict(self, fs: FeatureSet) -> np.ndarray: ...
    def to_dict(self) -> dict[str, Any]: ...


class Persistence:
    kind: ClassVar[str] = "persistence"

    def fit(self, fs: FeatureSet) -> None:
        return None

    def predict(self, fs: FeatureSet) -> np.ndarray:
        g0 = fs.X["g0"].to_numpy()
        return _clip(np.repeat(g0[:, None], H, axis=1))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Persistence:
        return cls()


class ProfileBlend:
    """g(t+h) = w_h * g0 + (1 - w_h) * profile(tod(t+h)),  w_h = exp(-h*15/tau)."""

    kind: ClassVar[str] = "profile_blend"
    TAUS = (60.0, 120.0, 180.0, 240.0, 360.0, 480.0)

    def __init__(self) -> None:
        self.tau = 180.0
        self.global_profile = np.full(STEPS_PER_DAY, 150.0)
        self.profiles: dict[str, list[float]] = {}

    @staticmethod
    def _profile(tod: np.ndarray, g: np.ndarray) -> np.ndarray:
        s = pd.Series(g).groupby(tod).mean().reindex(range(STEPS_PER_DAY))
        s = s.interpolate(limit_direction="both")
        # Circular smoothing over +-1 h.
        k = np.ones(9) / 9
        arr = s.to_numpy()
        return np.convolve(np.concatenate([arr[-4:], arr, arr[:4]]), k, mode="valid")

    def fit(self, fs: FeatureSet) -> None:
        g0 = fs.X["g0"].to_numpy()
        tod = fs.meta["tod_bin"].to_numpy()
        ok = ~np.isnan(g0)
        self.global_profile = self._profile(tod[ok], g0[ok])
        self.profiles = {}
        for sid, rows in fs.meta.groupby("subject_id").indices.items():
            r = np.asarray(rows)
            r = r[ok[r]]
            if len(r) >= STEPS_PER_DAY * 2:
                self.profiles[str(sid)] = self._profile(tod[r], g0[r]).tolist()
        best = (np.inf, self.tau)
        for tau in self.TAUS:
            self.tau = tau
            err = np.nanmean(np.abs(self.predict(fs) - fs.Y))
            best = min(best, (float(err), tau))
        self.tau = best[1]

    def predict(self, fs: FeatureSet) -> np.ndarray:
        g0 = fs.X["g0"].to_numpy()
        tod = fs.meta["tod_bin"].to_numpy()
        prof = np.empty((len(fs), H))
        target_bins = (tod[:, None] + _HSTEPS[None, :]) % STEPS_PER_DAY
        sids = fs.meta["subject_id"].to_numpy()
        for sid in np.unique(sids):
            rows = sids == sid
            p = np.asarray(self.profiles.get(str(sid), self.global_profile))
            prof[rows] = p[target_bins[rows]]
        w = np.exp(-_HSTEPS * GRID_MINUTES / self.tau)
        return _clip(w[None, :] * g0[:, None] + (1 - w[None, :]) * prof)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tau": self.tau,
            "global_profile": list(map(float, self.global_profile)),
            "profiles": self.profiles,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProfileBlend:
        m = cls()
        m.tau = float(d["tau"])
        m.global_profile = np.asarray(d["global_profile"])
        m.profiles = {k: list(v) for k, v in d["profiles"].items()}
        return m


class DampedTrend:
    kind: ClassVar[str] = "damped_trend"
    PHIS = (0.5, 0.7, 0.8, 0.9, 0.95)

    def __init__(self) -> None:
        self.phi = 0.8

    def fit(self, fs: FeatureSet) -> None:
        best = (np.inf, self.phi)
        for phi in self.PHIS:
            self.phi = phi
            best = min(best, (float(np.nanmean(np.abs(self.predict(fs) - fs.Y))), phi))
        self.phi = best[1]

    def predict(self, fs: FeatureSet) -> np.ndarray:
        g0 = fs.X["g0"].to_numpy()
        slope = np.nan_to_num(fs.X["slope_30"].to_numpy()) * GRID_MINUTES  # mg/dL per step
        cum = np.cumsum(self.phi**_HSTEPS)
        return _clip(g0[:, None] + slope[:, None] * cum[None, :])

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "phi": self.phi}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DampedTrend:
        m = cls()
        m.phi = float(d["phi"])
        return m


class RidgeDirect:
    """Direct multi-horizon ridge on standardized features, predicting y(t+h) - g0.

    Training rows have the future-meal covariates dropped at ``future_drop`` rate so the
    model works both with and without planned meals.
    """

    kind: ClassVar[str] = "ridge_direct"
    ALPHAS = (0.3, 3.0, 30.0, 300.0)

    def __init__(self, alpha: float = 3.0, future_drop: float = 0.5, seed: int = 0) -> None:
        self.alpha = alpha
        self.future_drop = future_drop
        self.seed = seed
        self.fill: np.ndarray | None = None
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None
        self.coef: np.ndarray | None = None  # (H, d+1)

    def _design(self, fs: FeatureSet, h: int) -> np.ndarray:
        assert self.fill is not None and self.mu is not None and self.sd is not None
        base = fs.X[FEATURE_NAMES].to_numpy(dtype=float)
        x = np.concatenate([base, fs.Xh[:, h, :]], axis=1)
        x = np.where(np.isnan(x), self.fill, x)
        x = (x - self.mu) / self.sd
        return np.concatenate([np.ones((len(x), 1)), x], axis=1)

    def _augment(self, fs: FeatureSet) -> FeatureSet:
        rng = np.random.default_rng(self.seed)
        drop = rng.random(len(fs)) < self.future_drop
        no_fut = fs.without_future_meals()
        X = fs.X.copy()
        X.loc[drop, "future_meals_known"] = 0.0
        Xh = np.where(drop[:, None, None], no_fut.Xh, fs.Xh)
        return FeatureSet(fs.meta, X, Xh, fs.Y)

    def fit(self, fs: FeatureSet, val: FeatureSet | None = None) -> None:
        fs = self._augment(fs)
        allx = np.concatenate([fs.X[FEATURE_NAMES].to_numpy(float), fs.Xh.mean(axis=1)], axis=1)
        self.fill = np.nan_to_num(np.nanmedian(allx, axis=0))
        filled = np.where(np.isnan(allx), self.fill, allx)
        self.mu = filled.mean(axis=0)
        # Per-horizon kinetics differ in scale; standardize them over all horizons.
        xh = fs.Xh.reshape(-1, fs.Xh.shape[-1])
        nb = len(FEATURE_NAMES)
        self.mu[nb:] = xh.mean(axis=0)
        sd = filled.std(axis=0)
        sd[nb:] = xh.std(axis=0)
        self.sd = np.where(sd < 1e-9, 1.0, sd)

        designs = [self._design(fs, h) for h in range(H)]
        g0 = fs.X["g0"].to_numpy()
        alphas = self.ALPHAS if val is not None else (self.alpha,)
        best: tuple[float, float, np.ndarray | None] = (np.inf, self.alpha, None)
        for alpha in alphas:
            coef = np.zeros((H, designs[0].shape[1]))
            for h in range(H):
                y = fs.Y[:, h] - g0
                ok = ~np.isnan(y)
                A = designs[h][ok]
                reg = alpha * np.eye(A.shape[1])
                reg[0, 0] = 0.0
                coef[h] = np.linalg.solve(A.T @ A + reg, A.T @ y[ok])
            self.coef = coef
            if val is None:
                best = (0.0, alpha, coef)
                break
            err = float(np.nanmean(np.abs(self.predict(val) - val.Y)))
            if err < best[0]:
                best = (err, alpha, coef)
        self.alpha, self.coef = best[1], best[2]

    def predict(self, fs: FeatureSet) -> np.ndarray:
        assert self.coef is not None
        g0 = fs.X["g0"].to_numpy()
        out = np.column_stack([self._design(fs, h) @ self.coef[h] for h in range(H)])
        return _clip(g0[:, None] + out)

    def to_dict(self) -> dict[str, Any]:
        assert self.coef is not None and self.mu is not None and self.sd is not None
        assert self.fill is not None
        return {
            "kind": self.kind,
            "alpha": self.alpha,
            "future_drop": self.future_drop,
            "features": FEATURE_NAMES + HORIZON_FEATURE_NAMES,
            "fill": self.fill.tolist(),
            "mu": self.mu.tolist(),
            "sd": self.sd.tolist(),
            "coef": self.coef.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RidgeDirect:
        if d["features"] != FEATURE_NAMES + HORIZON_FEATURE_NAMES:
            raise ValueError("Model feature list does not match t2p.features; retrain.")
        m = cls(alpha=float(d["alpha"]), future_drop=float(d["future_drop"]))
        m.fill, m.mu, m.sd = (np.asarray(d[k]) for k in ("fill", "mu", "sd"))
        m.coef = np.asarray(d["coef"])
        return m


MODEL_CLASSES: dict[str, Any] = {
    c.kind: c for c in (Persistence, ProfileBlend, DampedTrend, RidgeDirect)
}


def model_from_dict(d: dict[str, Any]) -> Forecaster:
    return MODEL_CLASSES[d["kind"]].from_dict(d)
