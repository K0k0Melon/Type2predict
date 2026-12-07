"""Forecast + timeline service over canonical data, the meal DB and the active model."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from t2p.api.db import MealRepo
from t2p.core.constants import (
    COVERAGE_TARGET,
    GRID_MINUTES,
    HORIZON_STEPS,
    MAX_READING_AGE_MIN,
    MIN_COVERAGE_6H,
)
from t2p.core.grid import ceil_to_grid, floor_ts
from t2p.core.schemas import ForecastResponse, Point, SubjectInfo, Timeline
from t2p.data import CanonicalData
from t2p.features import build_features
from t2p.ml.registry import LoadedModel

FEATURE_WINDOW = pd.Timedelta(days=8)
HORIZON = pd.Timedelta(minutes=GRID_MINUTES * HORIZON_STEPS)


class UnknownSubject(KeyError):
    pass


class ForecastService:
    def __init__(self, data: CanonicalData, meals: MealRepo, model: LoadedModel | None) -> None:
        self.data = data
        self.meals = meals
        self.model = model
        self._subjects: list[SubjectInfo] | None = None

    # ---------------------------------------------------------------- subjects
    def _subject(self, sid: str) -> CanonicalData:
        if sid not in set(self.data.subjects["subject_id"]):
            raise UnknownSubject(sid)
        return self.data.for_subject(sid)

    def subjects(self) -> list[SubjectInfo]:
        if self._subjects is None:
            self._subjects = self._compute_subjects()
        return self._subjects

    def _compute_subjects(self) -> list[SubjectInfo]:
        out = []
        for r in self.data.subjects.itertuples(index=False):
            cgm = self.data.cgm.loc[self.data.cgm["subject_id"] == r.subject_id, "ts"]
            if cgm.empty:
                continue
            start, end = pd.Timestamp(cgm.min()), pd.Timestamp(cgm.max())
            out.append(
                SubjectInfo(
                    subject_id=r.subject_id,
                    tz=r.tz,
                    diabetes_type=r.diabetes_type,
                    meds_profile=r.meds_profile,
                    data_start=start,
                    data_end=end,
                    default_as_of=self.default_as_of(end, str(r.tz)),
                )
            )
        return out

    @staticmethod
    def default_as_of(data_end: pd.Timestamp, tz: str) -> pd.Timestamp:
        """Late morning, two days before the end of data (inside the held-out test period),
        so the replay has history and a 'what actually happened' future."""
        local = (data_end - pd.Timedelta(days=2)).tz_convert(tz).normalize()
        return (local + pd.Timedelta(hours=11, minutes=30)).tz_convert("UTC")

    def _as_of(self, sid: str, as_of: datetime | None) -> pd.Timestamp:
        if as_of is None:
            info = next(s for s in self.subjects() if s.subject_id == sid)
            return pd.Timestamp(info.default_as_of)
        ts = pd.Timestamp(as_of)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        return floor_ts(ts)

    def _known_meals(self, sid: str, as_of: pd.Timestamp) -> tuple[pd.DataFrame, bool]:
        """Meals known at as_of, plus user-planned (app) meals inside the horizon."""
        df = self.meals.frame(sid)
        known_at = ceil_to_grid(df["ts"])
        past = df[known_at <= as_of]
        planned = df[(known_at > as_of) & (df["ts"] <= as_of + HORIZON) & (df["origin"] == "app")]
        return pd.concat([past, planned]), len(planned) > 0

    # ---------------------------------------------------------------- timeline
    def timeline(self, sid: str, as_of: datetime | None, hours_back: int = 24) -> Timeline:
        sd = self._subject(sid)
        t = self._as_of(sid, as_of)
        t0 = t - pd.Timedelta(hours=hours_back)
        cgm = sd.cgm
        hist = cgm[(cgm["ts"] > t0) & (cgm["ts"] <= t)]
        fut = cgm[(cgm["ts"] > t) & (cgm["ts"] <= t + HORIZON)]
        act = sd.activity[
            (sd.activity["ts"] > t0) & (sd.activity["ts"] <= t) & sd.activity["wear_flag"]
        ]
        meals = [
            m
            for m in self.meals.list(sid, t0.to_pydatetime(), (t + HORIZON).to_pydatetime())
            if pd.Timestamp(m.ts) <= t or m.origin == "app"
        ]

        def pts(df: pd.DataFrame, col: str) -> list[Point]:
            return [Point(ts=a, value=float(b)) for a, b in zip(df["ts"], df[col], strict=True)]

        return Timeline(
            subject_id=sid,
            as_of=t,
            cgm=pts(hist, "glucose_mgdl"),
            actual_future=pts(fut, "glucose_mgdl"),
            activity=pts(act, "steps"),
            meals=meals,
        )

    # ---------------------------------------------------------------- forecast
    def forecast(self, sid: str, as_of: datetime | None) -> ForecastResponse:
        sd = self._subject(sid)
        t = self._as_of(sid, as_of)
        resp = ForecastResponse(
            subject_id=sid, as_of=t, available=False, coverage_target=COVERAGE_TARGET
        )
        if self.model is None:
            resp.reason = "No trained model is available. Run `t2p train`."
            return resp
        resp.model_name, resp.model_version = self.model.name, self.model.version
        resp.coverage_target = self.model.bands.coverage
        start = t - FEATURE_WINDOW
        cgm = sd.cgm[(sd.cgm["ts"] > start) & (sd.cgm["ts"] <= t)]
        if cgm.empty:
            resp.reason = "No glucose readings in the last 8 days."
            return resp
        meals, planned = self._known_meals(sid, t)
        act = sd.activity[sd.activity["ts"] <= t]
        meds = sd.meds[sd.meds["ts"] <= t]
        fs = build_features(
            cgm,
            meals,
            act,
            meds,
            self.data.tz(sid),
            start=start,
            end=t,
            subject_id=sid,
            future_meals_known=planned,
        )
        last = fs.take(np.array([len(fs) - 1]))
        x = last.X.iloc[0]
        age = (t - pd.Timestamp(cgm["ts"].max())).total_seconds() / 60.0
        resp.last_reading_age_min = round(age, 1)
        resp.carbs_on_board_g = round(float(x["cob"]), 1)
        if not bool(last.meta["valid"].iloc[0]):
            if age > MAX_READING_AGE_MIN:
                resp.reason = (
                    f"Last glucose reading is {age:.0f} min old "
                    f"(need one within {MAX_READING_AGE_MIN} min)."
                )
            else:
                resp.reason = (
                    f"Only {x['coverage_6h']:.0%} of the last 6 h has glucose data "
                    f"(need {MIN_COVERAGE_6H:.0%})."
                )
            return resp
        p50 = self.model.model.predict(last)
        lo, hi = self.model.bands.apply(p50)
        resp.available = True
        resp.times = [
            (t + pd.Timedelta(minutes=GRID_MINUTES * h)).to_pydatetime()
            for h in range(1, HORIZON_STEPS + 1)
        ]
        resp.p10 = np.round(lo[0], 1).tolist()
        resp.p50 = np.round(p50[0], 1).tolist()
        resp.p90 = np.round(hi[0], 1).tolist()
        if float(x["wear_cov_2h"]) < 0.5:
            resp.warnings.append("Little activity data in the last 2 h (watch not worn?).")
        if float(x["unconfirmed_cob"]) > 10:
            resp.warnings.append(
                "Recent meals include unconfirmed photo estimates; "
                "confirming carbs can change the forecast."
            )
        if not planned:
            resp.warnings.append(
                "No upcoming meals logged: the forecast assumes no new meals "
                "in the next 6 h beyond typical patterns."
            )
        return resp
