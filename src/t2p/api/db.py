"""SQLite storage for meals and immutable meal estimates.

``meals`` holds the *effective* meal (estimate or user override). ``meal_estimates`` keeps
the estimator's original output unchanged so estimation error can be measured later.
Dataset meals are seeded once from the canonical tables (origin='dataset').
"""

from __future__ import annotations

import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from t2p.core.schemas import Meal, MealEstimate

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meals (
    meal_id TEXT PRIMARY KEY,
    subject_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    carbs_g REAL NOT NULL, carbs_low_g REAL NOT NULL, carbs_high_g REAL NOT NULL,
    protein_g REAL NOT NULL, fat_g REAL NOT NULL, fiber_g REAL NOT NULL,
    gi_class TEXT NOT NULL,
    source TEXT NOT NULL,
    confirmed INTEGER NOT NULL,
    origin TEXT NOT NULL,
    photo_path TEXT,
    estimate_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS meals_subject_ts ON meals(subject_id, ts);
CREATE TABLE IF NOT EXISTS meal_estimates (
    estimate_id TEXT PRIMARY KEY,
    meal_id TEXT NOT NULL,
    estimate_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_FIELDS = ("carbs_g", "carbs_low_g", "carbs_high_g", "protein_g", "fat_g", "fiber_g")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _iso(ts: datetime | pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").isoformat()


class MealRepo:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)

    # ------------------------------------------------------------ seeding
    def seed_from_dataset(self, meals: pd.DataFrame, dataset_key: str) -> None:
        cur = self.conn.execute("SELECT value FROM meta WHERE key='dataset'")
        row = cur.fetchone()
        if row and row["value"] == dataset_key:
            return
        with self.conn:
            self.conn.execute("DELETE FROM meals WHERE origin='dataset'")
            now = _now()
            self.conn.executemany(
                "INSERT OR REPLACE INTO meals VALUES "
                "(?,?,?,?,?,?,?,?,?,?,?,?,'dataset',NULL,NULL,?,?)",
                [
                    (
                        r.meal_id,
                        r.subject_id,
                        _iso(r.ts),
                        r.carbs_g,
                        r.carbs_low_g,
                        r.carbs_high_g,
                        r.protein_g,
                        r.fat_g,
                        r.fiber_g,
                        r.gi_class,
                        r.source,
                        int(r.confirmed),
                        now,
                        now,
                    )
                    for r in meals.itertuples(index=False)
                ],
            )
            self.conn.execute("INSERT OR REPLACE INTO meta VALUES ('dataset', ?)", (dataset_key,))

    # ------------------------------------------------------------ queries
    def _to_meal(self, r: sqlite3.Row) -> Meal:
        est = None
        if r["estimate_id"]:
            e = self.conn.execute(
                "SELECT estimate_json FROM meal_estimates WHERE estimate_id=?", (r["estimate_id"],)
            ).fetchone()
            if e:
                est = MealEstimate.model_validate_json(e["estimate_json"])
        return Meal(
            meal_id=r["meal_id"],
            subject_id=r["subject_id"],
            ts=datetime.fromisoformat(r["ts"]),
            **{k: r[k] for k in _FIELDS},
            gi_class=r["gi_class"],
            source=r["source"],
            confirmed=bool(r["confirmed"]),
            origin=r["origin"],
            has_photo=bool(r["photo_path"]),
            estimate=est,
        )

    def get(self, meal_id: str) -> Meal | None:
        r = self.conn.execute("SELECT * FROM meals WHERE meal_id=?", (meal_id,)).fetchone()
        return self._to_meal(r) if r else None

    def photo_path(self, meal_id: str) -> str | None:
        r = self.conn.execute("SELECT photo_path FROM meals WHERE meal_id=?", (meal_id,)).fetchone()
        return r["photo_path"] if r else None

    def list(
        self, subject_id: str, start: datetime | None = None, end: datetime | None = None
    ) -> list[Meal]:
        q, args = "SELECT * FROM meals WHERE subject_id=?", [subject_id]
        if start is not None:
            q += " AND ts >= ?"
            args.append(_iso(start))
        if end is not None:
            q += " AND ts <= ?"
            args.append(_iso(end))
        rows = self.conn.execute(q + " ORDER BY ts", args).fetchall()
        return [self._to_meal(r) for r in rows]

    def frame(self, subject_id: str) -> pd.DataFrame:
        """Effective meals as a canonical-like table, plus the `origin` column."""
        df = pd.read_sql_query(
            "SELECT meal_id, subject_id, ts, carbs_g, carbs_low_g, carbs_high_g, protein_g, "
            "fat_g, fiber_g, gi_class, source, confirmed, origin FROM meals WHERE subject_id=? "
            "ORDER BY ts",
            self.conn,
            params=(subject_id,),
        )
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
        df["confirmed"] = df["confirmed"].astype(bool)
        return df

    # ------------------------------------------------------------ writes
    def create(
        self,
        subject_id: str,
        ts: datetime,
        values: dict[str, Any],
        estimate: MealEstimate | None,
        photo_path: str | None,
        source: str,
        confirmed: bool,
    ) -> Meal:
        meal_id = f"app-{uuid.uuid4().hex[:12]}"
        estimate_id = None
        now = _now()
        with self.conn:
            if estimate is not None:
                estimate_id = f"est-{uuid.uuid4().hex[:12]}"
                self.conn.execute(
                    "INSERT INTO meal_estimates VALUES (?,?,?,?)",
                    (estimate_id, meal_id, estimate.model_dump_json(), now),
                )
            self.conn.execute(
                "INSERT INTO meals VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'app',?,?,?,?)",
                (
                    meal_id,
                    subject_id,
                    _iso(ts),
                    *(float(values[k]) for k in _FIELDS),
                    values["gi_class"],
                    source,
                    int(confirmed),
                    photo_path,
                    estimate_id,
                    now,
                    now,
                ),
            )
        meal = self.get(meal_id)
        assert meal is not None
        return meal

    def update(self, meal_id: str, changes: dict[str, Any]) -> Meal | None:
        """User edit: overrides values, marks the meal user-confirmed. Estimates untouched."""
        cur = self.get(meal_id)
        if cur is None:
            return None
        vals = cur.model_dump()
        vals.update({k: v for k, v in changes.items() if v is not None})
        if changes.get("carbs_g") is not None:
            # A user-entered amount replaces the estimate's uncertainty range.
            vals["carbs_low_g"] = vals["carbs_high_g"] = float(changes["carbs_g"])
        with self.conn:
            self.conn.execute(
                "UPDATE meals SET ts=?, carbs_g=?, carbs_low_g=?, carbs_high_g=?, protein_g=?, "
                "fat_g=?, fiber_g=?, gi_class=?, source='user', confirmed=1, updated_at=? "
                "WHERE meal_id=?",
                (
                    _iso(vals["ts"]),
                    *(float(vals[k]) for k in _FIELDS),
                    vals["gi_class"],
                    _now(),
                    meal_id,
                ),
            )
        return self.get(meal_id)

    def set_photo(self, meal_id: str, path: str) -> Meal | None:
        with self.conn:
            self.conn.execute("UPDATE meals SET photo_path=? WHERE meal_id=?", (path, meal_id))
        return self.get(meal_id)

    def delete(self, meal_id: str) -> bool:
        with self.conn:
            cur = self.conn.execute("DELETE FROM meals WHERE meal_id=?", (meal_id,))
        return cur.rowcount > 0
