from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("data/synthetic")
    models_dir: Path = Path("models")
    db_path: Path = Path("data/app.sqlite")
    photos_dir: Path = Path("data/photos")
    estimator: str = "stub"
    web_dist: Path = Path("web/dist")
    max_photo_bytes: int = 10 * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        d = cls()
        return cls(
            data_dir=Path(os.environ.get("T2P_DATA_DIR", d.data_dir)),
            models_dir=Path(os.environ.get("T2P_MODELS_DIR", d.models_dir)),
            db_path=Path(os.environ.get("T2P_DB", d.db_path)),
            photos_dir=Path(os.environ.get("T2P_PHOTOS_DIR", d.photos_dir)),
            estimator=os.environ.get("T2P_ESTIMATOR", d.estimator),
            web_dist=Path(os.environ.get("T2P_WEB_DIST", d.web_dist)),
        )
