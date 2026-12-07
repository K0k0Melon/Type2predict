"""Local model registry: models/<name>/<version>/{model.json, conformal.json, metrics.json,
features.json} plus models/active.json pointing at the served model."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from t2p.features import FEATURE_NAMES, HORIZON_FEATURE_NAMES
from t2p.ml.conformal import ConformalBands
from t2p.ml.models import Forecaster, model_from_dict


@dataclass
class LoadedModel:
    name: str
    version: str
    model: Forecaster
    bands: ConformalBands
    metrics: dict[str, Any]
    created_at: str


def save_model(
    root: str | Path,
    name: str,
    model: Forecaster,
    bands: ConformalBands,
    metrics: dict[str, Any],
    activate: bool = True,
) -> Path:
    version = datetime.now(UTC).strftime("v%Y%m%d-%H%M%S")
    out = Path(root) / name / version
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.json").write_text(json.dumps(model.to_dict()))
    (out / "conformal.json").write_text(json.dumps(bands.to_dict(), indent=1))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    (out / "features.json").write_text(
        json.dumps({"features": FEATURE_NAMES, "horizon_features": HORIZON_FEATURE_NAMES}, indent=1)
    )
    meta = {"name": name, "version": version, "created_at": datetime.now(UTC).isoformat()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if activate:
        (Path(root) / "active.json").write_text(json.dumps(meta, indent=1))
    return out


def load_model(
    root: str | Path, name: str | None = None, version: str | None = None
) -> LoadedModel:
    root = Path(root)
    if name is None:
        active = root / "active.json"
        if not active.exists():
            raise FileNotFoundError(f"No active model in {root}. Run `t2p train` first.")
        meta = json.loads(active.read_text())
        name, version = meta["name"], meta["version"]
    if version is None:
        version = sorted(p.name for p in (root / name).iterdir() if p.is_dir())[-1]
    d = root / name / version
    meta = json.loads((d / "meta.json").read_text())
    return LoadedModel(
        name=name,
        version=version,
        model=model_from_dict(json.loads((d / "model.json").read_text())),
        bands=ConformalBands.from_dict(json.loads((d / "conformal.json").read_text())),
        metrics=json.loads((d / "metrics.json").read_text()),
        created_at=meta["created_at"],
    )
