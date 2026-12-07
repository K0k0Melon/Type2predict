"""Synthetic Type 2 diabetes data generator.

A deliberately simple, deterministic (seeded) physiology model on the 15-minute grid:

    G[i+1] = G[i] - p * (G[i] - B_eff(t_i)) + S * Ra[i] - A * AOB[i] + w[i]

* B_eff: basal glucose with dawn phenomenon, lowered by metformin-on-board.
* Ra:    grams of carbohydrate absorbed per step (Erlang kernels, GI/fat/fiber dependent).
* AOB:   activity-on-board (exponentially decayed steps / 1000).
* w:     AR(1) physiological noise.

On top sit a sensor layer (noise, drift, warm-up gaps, dropouts, compression lows) and a
behaviour layer (meal timing/size, imperfect meal logging with estimation error, walks,
workouts, watch not worn). It is for testing the pipeline end-to-end, not for clinical use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from t2p.core.constants import GLUCOSE_MAX_MGDL, GLUCOSE_MIN_MGDL, GRID_MINUTES, STEPS_PER_DAY
from t2p.core.kinetics import exp_decay_kernel, meal_theta, step_kernel
from t2p.core.schemas import validate_table

TIMEZONES = ["America/New_York", "Europe/London", "Asia/Shanghai", "America/Los_Angeles"]
TABLES = ("subjects", "cgm", "meals", "activity", "meds", "truth_glucose", "truth_meals")
_MEAL_SLOTS = [
    # name, probability, start hour, end hour, median carbs
    ("breakfast", 0.85, 6.5, 9.0, 45.0),
    ("lunch", 0.95, 11.5, 13.5, 60.0),
    ("snack", 0.50, 15.0, 16.5, 20.0),
    ("dinner", 0.97, 17.5, 20.0, 70.0),
    ("late_snack", 0.25, 21.0, 22.5, 18.0),
]


@dataclass(frozen=True)
class SynthConfig:
    n_subjects: int = 20
    days: int = 28
    seed: int = 0
    start: str = "2026-01-05"
    log_probability: float = 0.85
    confirm_probability: float = 0.4
    estimate_noise_sd: float = 0.25  # log-normal sd of unconfirmed carb estimates
    confirmed_noise_sd: float = 0.10
    dropouts_per_day: float = 0.6
    sensor_days: int = 14


@dataclass
class SyntheticDataset:
    subjects: pd.DataFrame
    cgm: pd.DataFrame
    meals: pd.DataFrame
    activity: pd.DataFrame
    meds: pd.DataFrame
    truth_glucose: pd.DataFrame
    truth_meals: pd.DataFrame

    def save(self, out_dir: str) -> None:
        import os

        os.makedirs(out_dir, exist_ok=True)
        for name in TABLES:
            getattr(self, name).to_parquet(os.path.join(out_dir, f"{name}.parquet"), index=False)


@dataclass(frozen=True)
class _Params:
    basal: float
    dawn: float
    p: float
    sens: float
    theta_mult: float
    act: float
    metformin: bool
    met_effect: float  # mg/dL basal reduction per 1000 mg on board
    sensor_offset_min: int
    activity_level: float


def _subject_params(rng: np.random.Generator) -> _Params:
    return _Params(
        basal=rng.uniform(105, 150),
        dawn=rng.uniform(5, 25),
        p=rng.uniform(0.04, 0.08),
        sens=rng.uniform(0.9, 1.6),
        theta_mult=rng.uniform(0.9, 1.4),
        act=rng.uniform(0.8, 1.6),
        metformin=bool(rng.random() < 0.6),
        met_effect=rng.uniform(10, 20),
        sensor_offset_min=int(rng.integers(0, GRID_MINUTES)),
        activity_level=rng.uniform(0.6, 1.4),
    )


def _local_hours(idx: pd.DatetimeIndex, tz: str) -> np.ndarray:
    loc = idx.tz_convert(tz)
    return np.asarray(loc.hour + loc.minute / 60.0, dtype=float)


def _gen_meals(
    rng: np.random.Generator, days_local: pd.DatetimeIndex, sid: str, cfg: SynthConfig
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for day in days_local:
        weekend = day.day_of_week >= 5
        for slot, prob, h0, h1, median in _MEAL_SLOTS:
            if rng.random() > prob:
                continue
            hour = rng.uniform(h0 + (0.5 if weekend else 0.0), h1 + (0.5 if weekend else 0.0))
            ts = (day + pd.Timedelta(hours=float(hour))).round("min")
            carbs = float(
                np.clip(median * np.exp(rng.normal(0, 0.35)) * (1.1 if weekend else 1.0), 5, 180)
            )
            gi = str(rng.choice(["low", "medium", "high"], p=[0.3, 0.45, 0.25]))
            rows.append(
                {
                    "meal_id": f"{sid}-m{len(rows):05d}",
                    "subject_id": sid,
                    "ts": ts.tz_convert("UTC"),
                    "slot": slot,
                    "carbs_g": round(carbs, 1),
                    "protein_g": round(carbs * rng.uniform(0.2, 0.6), 1),
                    "fat_g": round(rng.uniform(3, 35), 1),
                    "fiber_g": round(rng.uniform(1, 12), 1),
                    "gi_class": gi,
                }
            )
    meals = pd.DataFrame(rows)
    n = len(meals)
    meals["logged"] = rng.random(n) < cfg.log_probability
    meals["confirmed"] = rng.random(n) < cfg.confirm_probability
    sd = np.where(meals["confirmed"], cfg.confirmed_noise_sd, cfg.estimate_noise_sd)
    meals["logged_carbs_g"] = np.round(meals["carbs_g"] * np.exp(rng.normal(0, sd)), 1)
    return meals


def _gen_activity(
    rng: np.random.Generator, idx: pd.DatetimeIndex, tz: str, level: float, meals: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    n = len(idx)
    hours = _local_hours(idx, tz)
    dow = np.asarray(idx.tz_convert(tz).day_of_week)
    awake = (hours >= 7) & (hours < 22.5)
    base = np.where(awake, rng.gamma(2.0, 30.0 * level, n), rng.gamma(1.0, 3.0, n))
    base = np.where(dow >= 5, base * 0.8, base)
    steps = base.copy()
    n_days = n // STEPS_PER_DAY + 1
    # Walks (incl. post-dinner) and workouts.
    for d in range(n_days):
        day0 = d * STEPS_PER_DAY
        for _ in range(rng.poisson(0.9 * level)):
            start = day0 + int(rng.integers(8 * 4, 21 * 4))
            dur = int(rng.integers(2, 5))
            steps[start : start + dur] += rng.uniform(1100, 1800)
        if rng.random() < 2 / 7:
            start = day0 + int(rng.integers(6 * 4, 19 * 4))
            steps[start : start + int(rng.integers(3, 5))] += rng.uniform(1800, 2400)
    dinners = meals.loc[meals["slot"] == "dinner", "ts"]
    for ts in dinners:
        if rng.random() < 0.3:
            i = idx.searchsorted(ts + pd.Timedelta(minutes=30))
            steps[i : i + 2] += rng.uniform(900, 1400)
    steps = steps[:n]
    # Watch not worn: random multi-hour chunks.
    worn = np.ones(n, dtype=bool)
    for d in range(n_days):
        if rng.random() < 0.2:
            start = d * STEPS_PER_DAY + int(rng.integers(0, STEPS_PER_DAY))
            worn[start : start + int(rng.integers(8, 32))] = False
    return np.round(steps), worn


def _simulate_subject(
    rng: np.random.Generator, sid: str, tz: str, cfg: SynthConfig
) -> dict[str, pd.DataFrame]:
    prm = _subject_params(rng)
    warm = pd.Timedelta(days=1)
    start_local = pd.Timestamp(cfg.start, tz=tz)
    start = start_local.tz_convert("UTC")
    end = start + pd.Timedelta(days=cfg.days)
    idx = pd.date_range(start - warm, end, freq=f"{GRID_MINUTES}min", inclusive="left", unit="ns")
    n = len(idx)
    days_local = pd.date_range(start_local - warm, periods=cfg.days + 1, freq="D")

    meals = _gen_meals(rng, days_local, sid, cfg)
    steps_true, worn = _gen_activity(rng, idx, tz, prm.activity_level, meals)

    # Carb appearance (true kinetics, subject-specific absorption speed).
    ra = np.zeros(n + 64)
    for m in meals.itertuples():
        i = int(idx.searchsorted(m.ts))
        theta = meal_theta(m.gi_class, m.fat_g, m.fiber_g) * prm.theta_mult
        k = step_kernel(theta, 48)
        ra[i : i + 48] += m.carbs_g * k
    ra = ra[:n]

    aob = np.convolve(steps_true / 1000.0, exp_decay_kernel(60.0, 24))[:n]

    # Metformin doses and on-board amount (6 h decay).
    med_rows = []
    met = np.zeros(n)
    if prm.metformin:
        dose = float(rng.choice([500.0, 1000.0]))
        for day in days_local:
            for hour in (8.0, 19.0):
                if rng.random() < 0.9:
                    ts = (day + pd.Timedelta(hours=hour + rng.normal(0, 0.4))).round("min")
                    ts = ts.tz_convert("UTC")
                    i = int(idx.searchsorted(ts))
                    if i < n:
                        met[i] += dose
                        med_rows.append(
                            {
                                "subject_id": sid,
                                "ts": ts,
                                "drug_class": "metformin",
                                "dose": dose,
                                "unit": "mg",
                            }
                        )
    mob = np.convolve(met / 1000.0, exp_decay_kernel(360.0, 96))[:n]

    hours = _local_hours(idx, tz)
    dawn = prm.dawn * np.exp(-0.5 * ((hours - 6.5) / 1.3) ** 2)
    basal = prm.basal + dawn + 4.0 * np.sin(2 * np.pi * hours / 24.0) - prm.met_effect * mob

    g = np.empty(n)
    g[0] = basal[0]
    w = 0.0
    for i in range(n - 1):
        w = 0.8 * w + rng.normal(0, 1.5)
        g[i + 1] = g[i] - prm.p * (g[i] - basal[i]) + prm.sens * ra[i] - prm.act * aob[i] + w
        g[i + 1] = min(max(g[i + 1], 45.0), 450.0)

    # Sensor layer.
    meas = g.copy()
    drift = np.zeros(n)
    session_len = cfg.sensor_days * STEPS_PER_DAY
    valid = np.ones(n, dtype=bool)
    for s0 in range(0, n, session_len):
        s1 = min(n, s0 + session_len)
        drift[s0:s1] = np.cumsum(rng.normal(0, 0.002, s1 - s0)) + rng.normal(0, 0.03)
        valid[s0 : s0 + 4] = False  # 1 h warm-up
    meas = meas * (1 + drift) + rng.normal(0, 1, n) * (3 + 0.02 * g)
    n_days = n // STEPS_PER_DAY + 1
    for d in range(n_days):
        for _ in range(rng.poisson(cfg.dropouts_per_day)):
            s = d * STEPS_PER_DAY + int(rng.integers(0, STEPS_PER_DAY))
            length = int(np.clip(np.round(np.exp(rng.normal(1.0, 0.9))), 1, 24))
            valid[s : s + length] = False
        if rng.random() < 0.15:  # compression low at night
            s = d * STEPS_PER_DAY + int(rng.integers(1 * 4, 4 * 4))
            ln = int(rng.integers(2, 5))
            meas[s : s + ln] -= rng.uniform(25, 45)
    meas = np.clip(np.round(meas), GLUCOSE_MIN_MGDL, GLUCOSE_MAX_MGDL)

    keep = idx >= start
    reading_ts = idx - pd.Timedelta(minutes=prm.sensor_offset_min)
    cgm = pd.DataFrame(
        {
            "subject_id": sid,
            "ts": reading_ts,
            "glucose_mgdl": meas,
            "source": "synthetic",
            "quality_flag": "ok",
        }
    )[keep & valid]
    truth = pd.DataFrame({"subject_id": sid, "ts": idx, "glucose_mgdl": g})[keep]

    act = pd.DataFrame(
        {
            "subject_id": sid,
            "ts": idx,
            "steps": np.where(worn, steps_true, 0.0),
            "active_min": np.where(
                worn & (steps_true > 1000), np.minimum(15.0, steps_true / 100), 0.0
            ),
            "wear_flag": worn,
        }
    )[keep]

    meals = meals[meals["ts"] >= start].reset_index(drop=True)
    logged = meals[meals["logged"]]
    spread = np.where(logged["confirmed"], 0.1, 0.3)
    meal_log = pd.DataFrame(
        {
            "meal_id": logged["meal_id"],
            "subject_id": sid,
            "ts": logged["ts"],
            "carbs_g": logged["logged_carbs_g"],
            "carbs_low_g": np.round(logged["logged_carbs_g"] * (1 - spread), 1),
            "carbs_high_g": np.round(logged["logged_carbs_g"] * (1 + spread), 1),
            "protein_g": logged["protein_g"],
            "fat_g": logged["fat_g"],
            "fiber_g": logged["fiber_g"],
            "gi_class": logged["gi_class"],
            "source": np.where(logged["confirmed"], "user", "estimate"),
            "confirmed": logged["confirmed"],
        }
    )
    meds = pd.DataFrame(med_rows, columns=["subject_id", "ts", "drug_class", "dose", "unit"])
    meds = meds[meds["ts"] >= start] if len(meds) else meds
    subject = pd.DataFrame(
        [
            {
                "subject_id": sid,
                "tz": tz,
                "diabetes_type": "T2D",
                "meds_profile": "metformin" if prm.metformin else "none",
            }
        ]
    )
    return {
        "subjects": subject,
        "cgm": cgm,
        "meals": meal_log,
        "activity": act,
        "meds": meds,
        "truth_glucose": truth,
        "truth_meals": meals,
    }


def generate(cfg: SynthConfig | None = None) -> SyntheticDataset:
    """Generate a deterministic synthetic dataset for ``cfg.n_subjects`` subjects."""
    cfg = cfg or SynthConfig()
    parts: dict[str, list[pd.DataFrame]] = {k: [] for k in TABLES}
    for k in range(cfg.n_subjects):
        rng = np.random.default_rng([cfg.seed, k])
        sid = f"S{k + 1:03d}"
        tz = TIMEZONES[k % len(TIMEZONES)]
        for name, df in _simulate_subject(rng, sid, tz, cfg).items():
            parts[name].append(df)
    out = {name: pd.concat(dfs, ignore_index=True) for name, dfs in parts.items()}
    for kind in ("subjects", "cgm", "meals", "activity", "meds"):
        out[kind] = validate_table(out[kind], kind)
    out["truth_glucose"]["ts"] = pd.to_datetime(out["truth_glucose"]["ts"], utc=True)
    return SyntheticDataset(**out)
