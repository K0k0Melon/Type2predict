"""Train -> select -> calibrate -> evaluate -> register.

1. Build features per subject (t2p.features) on the canonical tables.
2. Per-subject chronological split with embargo: train / val / cal / test.
3. Fit baselines + ridge on train (hyper-parameters chosen on val).
4. Pick the best model by mean val MAE; conformal-calibrate on cal (80% band).
5. Report test metrics (with and without future-meal info) and a leave-subjects-out
   cold-start score, then save to the registry and mark active.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from t2p.core.constants import COVERAGE_TARGET
from t2p.data import CanonicalData
from t2p.features import FeatureSet, build_features
from t2p.ml.conformal import ConformalBands
from t2p.ml.metrics import evaluate, report_rows
from t2p.ml.models import MODEL_CLASSES, Forecaster, Persistence, RidgeDirect
from t2p.ml.registry import save_model
from t2p.ml.splits import SplitConfig, chronological_split

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    name: str = "phase1"
    candidates: tuple[str, ...] = ("persistence", "profile_blend", "damped_trend", "ridge_direct")
    coverage: float = COVERAGE_TARGET
    split: SplitConfig = field(default_factory=SplitConfig)
    cold_start_fraction: float = 0.2
    seed: int = 0


def build_all_features(data: CanonicalData) -> FeatureSet:
    parts = []
    for sid in data.subjects["subject_id"]:
        sd = data.for_subject(str(sid))
        if sd.cgm.empty:
            continue
        parts.append(
            build_features(
                sd.cgm, sd.meals, sd.activity, sd.meds, data.tz(str(sid)), subject_id=str(sid)
            )
        )
    return FeatureSet.concat(parts)


def _new(kind: str) -> Forecaster:
    model: Forecaster = MODEL_CLASSES[kind]()
    return model


def _fit(model: Forecaster, train: FeatureSet, val: FeatureSet) -> None:
    if isinstance(model, RidgeDirect):
        model.fit(train, val=val)
    else:
        model.fit(train)


def train(
    data: CanonicalData, models_dir: str | Path, cfg: TrainConfig | None = None
) -> dict[str, Any]:
    cfg = cfg or TrainConfig()
    fs = build_all_features(data)
    labels = chronological_split(fs.meta, cfg.split)
    valid = fs.meta["valid"].to_numpy()
    sets = {
        k: fs.take(np.flatnonzero((labels == k) & valid)) for k in ("train", "val", "cal", "test")
    }
    log.info("rows: %s", {k: len(v) for k, v in sets.items()})

    results: dict[str, Any] = {"rows": {k: len(v) for k, v in sets.items()}, "models": {}}
    fitted: dict[str, Forecaster] = {}
    for kind in cfg.candidates:
        m = _new(kind)
        _fit(m, sets["train"], sets["val"])
        fitted[kind] = m
        val_m = evaluate(sets["val"].Y, m.predict(sets["val"]))
        bands = ConformalBands.fit(sets["cal"].Y, m.predict(sets["cal"]), cfg.coverage)
        test_out = {}
        for label, ts in (
            ("with_future_meals", sets["test"]),
            ("without_future_meals", sets["test"].without_future_meals()),
        ):
            p50 = m.predict(ts)
            lo, hi = bands.apply(p50)
            test_out[label] = evaluate(ts.Y, p50, lo, hi)
        results["models"][kind] = {
            "val_mae": val_m["mean"]["mae"],
            "test": {
                k: {"mean": v["mean"], "by_horizon": report_rows(v)} for k, v in test_out.items()
            },
            "_bands": bands,
        }
        log.info("%s val MAE %.2f", kind, val_m["mean"]["mae"])

    best = min(results["models"], key=lambda k: results["models"][k]["val_mae"])
    results["selected"] = best
    results["cold_start"] = _cold_start(fs, labels, valid, cfg)
    bands = results["models"][best].pop("_bands")
    for v in results["models"].values():
        v.pop("_bands", None)
    results["coverage_target"] = cfg.coverage
    path = save_model(models_dir, cfg.name, fitted[best], bands, results)
    results["artifact"] = str(path)
    return results


def _cold_start(
    fs: FeatureSet, labels: np.ndarray, valid: np.ndarray, cfg: TrainConfig
) -> dict[str, Any]:
    """Leave-subjects-out: ridge trained without held-out subjects, scored on their test."""
    subjects = np.array(sorted(fs.meta["subject_id"].unique()))
    rng = np.random.default_rng(cfg.seed)
    n_out = max(1, int(len(subjects) * cfg.cold_start_fraction))
    if len(subjects) < 3:
        return {"skipped": "need >= 3 subjects"}
    held = set(rng.choice(subjects, n_out, replace=False).tolist())
    is_held = fs.meta["subject_id"].isin(held).to_numpy()
    tr = fs.take(np.flatnonzero((labels == "train") & valid & ~is_held))
    va = fs.take(np.flatnonzero((labels == "val") & valid & ~is_held))
    te = fs.take(np.flatnonzero((labels == "test") & valid & is_held))
    m = RidgeDirect()
    m.fit(tr, val=va)
    p = Persistence()
    return {
        "held_out_subjects": sorted(held),
        "ridge_direct_mae": evaluate(te.Y, m.predict(te))["mean"]["mae"],
        "persistence_mae": evaluate(te.Y, p.predict(te))["mean"]["mae"],
    }


def format_report(results: dict[str, Any]) -> str:
    lines = [f"Selected model: {results['selected']}  (rows: {results['rows']})", ""]
    hdr = f"{'model':<15}{'val MAE':>9}{'test MAE':>10}{'MAE no-fut':>12}{'cov':>7}{'width':>8}"
    lines.append(hdr)
    for k, v in results["models"].items():
        w = v["test"]["with_future_meals"]["mean"]
        wo = v["test"]["without_future_meals"]["mean"]
        lines.append(
            f"{k:<15}{v['val_mae']:>9.2f}{w['mae']:>10.2f}{wo['mae']:>12.2f}"
            f"{w['coverage']:>7.2f}{w['width']:>8.1f}"
        )
    sel = results["models"][results["selected"]]["test"]["with_future_meals"]["by_horizon"]
    lines += ["", f"{results['selected']} by horizon (min): MAE / MARD% / coverage / width"]
    for hmin, m in sel.items():
        lines.append(
            f"  {hmin:>4}: {m['mae']:6.2f} {m['mard']:6.2f} {m['coverage']:6.2f} {m['width']:7.1f}"
        )
    cs = results.get("cold_start", {})
    if "ridge_direct_mae" in cs:
        lines.append(
            f"\nCold start (held-out {cs['held_out_subjects']}): ridge MAE "
            f"{cs['ridge_direct_mae']:.2f} vs persistence {cs['persistence_mae']:.2f}"
        )
    return "\n".join(lines)
