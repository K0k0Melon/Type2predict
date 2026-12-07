"""Meal estimators.

* StubEstimator   - for synthetic photos: reads the embedded ground truth and adds seeded,
                    realistic estimation error. For any other image it returns a generic,
                    low-confidence placeholder the user is expected to edit.
* ManualEstimator - no estimate; the user types the values.
* (Phase 4) VisionLLMEstimator - hosted vision model, opt-in.
"""

from __future__ import annotations

import hashlib
import io
import json
from typing import Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from t2p.core.constants import PHOTO_TRUTH_KEY
from t2p.core.schemas import MealEstimate


class MealEstimator(Protocol):
    name: str
    version: str

    def estimate(
        self, image: bytes | None, context: dict[str, object] | None = None
    ) -> MealEstimate | None: ...


class ManualEstimator:
    name = "manual"
    version = "1"

    def estimate(
        self, image: bytes | None, context: dict[str, object] | None = None
    ) -> MealEstimate | None:
        return None


class StubEstimator:
    name = "stub"
    version = "1"

    def __init__(self, noise_sd: float = 0.2) -> None:
        self.noise_sd = noise_sd

    @staticmethod
    def _truth(image: bytes) -> dict[str, object] | None:
        try:
            with Image.open(io.BytesIO(image)) as im:
                raw = im.info.get(PHOTO_TRUTH_KEY)
        except (UnidentifiedImageError, OSError):
            return None
        return json.loads(raw) if isinstance(raw, str) else None

    def estimate(
        self, image: bytes | None, context: dict[str, object] | None = None
    ) -> MealEstimate | None:
        if not image:
            return None
        truth = self._truth(image)
        if truth is None:
            return MealEstimate(
                items=["unrecognised meal"],
                carbs_g=45,
                carbs_low_g=15,
                carbs_high_g=90,
                protein_g=15,
                fat_g=15,
                fiber_g=4,
                gi_class="medium",
                confidence=0.1,
                estimator_name=self.name,
                estimator_version=self.version,
                notes="The demo estimator only recognises synthetic photos. "
                "Please enter the carbohydrates yourself.",
            )
        seed = int.from_bytes(hashlib.sha256(image).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        factor = float(np.exp(rng.normal(0, self.noise_sd)))
        carbs = round(float(truth["carbs_g"]) * factor, 1)  # type: ignore[arg-type]

        def mac(k: str) -> float:
            return round(float(truth.get(k, 0.0)) * float(np.exp(rng.normal(0, 0.15))), 1)  # type: ignore[arg-type]

        return MealEstimate(
            items=[str(i) for i in truth.get("items", [])],  # type: ignore[attr-defined]
            carbs_g=carbs,
            carbs_low_g=round(carbs * 0.75, 1),
            carbs_high_g=round(carbs * 1.3, 1),
            protein_g=mac("protein_g"),
            fat_g=mac("fat_g"),
            fiber_g=mac("fiber_g"),
            gi_class=str(truth.get("gi_class", "medium")),  # type: ignore[arg-type]
            confidence=0.6,
            estimator_name=self.name,
            estimator_version=self.version,
            notes="Demo estimate with simulated error. Check and edit before saving.",
        )


ESTIMATORS: dict[str, type[StubEstimator] | type[ManualEstimator]] = {
    "stub": StubEstimator,
    "manual": ManualEstimator,
}


def get_estimator(name: str) -> MealEstimator:
    try:
        return ESTIMATORS[name]()
    except KeyError as e:
        raise ValueError(f"Unknown estimator {name!r}; choose from {sorted(ESTIMATORS)}") from e
