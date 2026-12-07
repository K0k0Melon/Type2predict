"""FastAPI app. Run: `uv run t2p serve` (or uvicorn t2p.api.app:app)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from t2p import __version__
from t2p.api.db import MealRepo
from t2p.api.service import ForecastService, UnknownSubject
from t2p.api.settings import Settings
from t2p.core.constants import DISCLAIMER
from t2p.core.schemas import (
    ForecastRequest,
    ForecastResponse,
    GiClass,
    Meal,
    MealFields,
    MealPatch,
    ModelInfo,
    SubjectInfo,
    Timeline,
)
from t2p.data import load_canonical
from t2p.meals import get_estimator
from t2p.ml.registry import LoadedModel, load_model

log = logging.getLogger(__name__)
_IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


@dataclass
class Runtime:
    service: ForecastService
    repo: MealRepo
    model: LoadedModel | None


def load_runtime(settings: Settings) -> Runtime:
    data = load_canonical(settings.data_dir)
    repo = MealRepo(settings.db_path)
    repo.seed_from_dataset(data.meals, dataset_key=str(settings.data_dir.resolve()))
    model: LoadedModel | None
    try:
        model = load_model(settings.models_dir)
    except FileNotFoundError:
        log.warning("No trained model found in %s; forecasts disabled.", settings.models_dir)
        model = None
    return Runtime(ForecastService(data, repo, model), repo, model)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Data and model load on startup (or first request), so the OpenAPI
    schema can be generated without any data present."""
    settings = settings or Settings.from_env()
    estimator = get_estimator(settings.estimator)
    _rt: list[Runtime] = []

    def rt() -> Runtime:
        if not _rt:
            settings.photos_dir.mkdir(parents=True, exist_ok=True)
            _rt.append(load_runtime(settings))
        return _rt[0]

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        rt()
        yield

    app = FastAPI(
        title="Type2predict API",
        version=__version__,
        description=f"Educational glucose forecasting. {DISCLAIMER}",
        lifespan=lifespan,
    )

    def not_found(what: str) -> HTTPException:
        return HTTPException(status_code=404, detail=f"{what} not found")

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "model_loaded": rt().model is not None,
            "estimator": estimator.name,
            "disclaimer": DISCLAIMER,
        }

    @app.get("/api/subjects", response_model=list[SubjectInfo])
    def subjects() -> list[SubjectInfo]:
        return rt().service.subjects()

    @app.get("/api/timeline", response_model=Timeline)
    def timeline(
        subject_id: str,
        as_of: datetime | None = None,
        hours_back: Annotated[int, Query(ge=1, le=72)] = 24,
    ) -> Timeline:
        try:
            return rt().service.timeline(subject_id, as_of, hours_back)
        except UnknownSubject as e:
            raise not_found("Subject") from e

    @app.post("/api/forecast", response_model=ForecastResponse)
    def forecast(req: ForecastRequest) -> ForecastResponse:
        try:
            return rt().service.forecast(req.subject_id, req.as_of)
        except UnknownSubject as e:
            raise not_found("Subject") from e

    @app.get("/api/models", response_model=ModelInfo | None)
    def models() -> ModelInfo | None:
        model = rt().model
        if model is None:
            return None
        sel = model.metrics.get("selected", "")
        summary = model.metrics.get("models", {}).get(sel, {})
        return ModelInfo(
            name=model.name,
            version=model.version,
            kind=model.model.kind,
            created_at=model.created_at,
            metrics={
                "test": summary.get("test", {}),
                "coverage_target": model.bands.coverage,
                "cold_start": model.metrics.get("cold_start", {}),
            },
        )

    @app.post("/api/meals", response_model=Meal, status_code=201)
    async def create_meal(
        subject_id: Annotated[str, Form()],
        ts: Annotated[datetime, Form()],
        photo: Annotated[UploadFile | None, File()] = None,
        carbs_g: Annotated[float | None, Form()] = None,
        protein_g: Annotated[float, Form()] = 0.0,
        fat_g: Annotated[float, Form()] = 0.0,
        fiber_g: Annotated[float, Form()] = 0.0,
        gi_class: Annotated[GiClass, Form()] = "medium",
    ) -> Meal:
        """Log a meal. With a photo (and no carbs) the estimator pre-fills an editable,
        unconfirmed estimate; with carbs the meal is user-entered and confirmed."""
        if subject_id not in {s.subject_id for s in rt().service.subjects()}:
            raise not_found("Subject")
        image: bytes | None = None
        if photo is not None and photo.filename:
            if photo.content_type not in _IMAGE_TYPES:
                raise HTTPException(415, "Photo must be PNG, JPEG or WebP")
            image = await photo.read()
            if len(image) > settings.max_photo_bytes:
                raise HTTPException(413, "Photo too large (max 10 MB)")
        estimate = estimator.estimate(image) if image else None
        if carbs_g is None and estimate is None:
            raise HTTPException(422, "Provide carbs_g or a photo to estimate from")
        try:
            if carbs_g is not None:
                f = MealFields(
                    carbs_g=carbs_g,
                    protein_g=protein_g,
                    fat_g=fat_g,
                    fiber_g=fiber_g,
                    gi_class=gi_class,
                )
                values = {**f.model_dump(), "carbs_low_g": f.carbs_g, "carbs_high_g": f.carbs_g}
                source, confirmed = "user", True
            else:
                assert estimate is not None
                values = estimate.model_dump()
                source, confirmed = "estimate", False
        except ValidationError as e:
            raise HTTPException(422, e.errors()) from e
        meal = rt().repo.create(subject_id, ts, values, estimate, None, source, confirmed)
        if image is not None and photo is not None:
            suffix = _IMAGE_TYPES[str(photo.content_type)]
            photo_path = settings.photos_dir / f"{meal.meal_id}{suffix}"
            photo_path.write_bytes(image)
            meal = rt().repo.set_photo(meal.meal_id, str(photo_path)) or meal
        return meal

    @app.patch("/api/meals/{meal_id}", response_model=Meal)
    def edit_meal(meal_id: str, patch: MealPatch) -> Meal:
        meal = rt().repo.update(meal_id, patch.model_dump())
        if meal is None:
            raise not_found("Meal")
        return meal

    @app.delete("/api/meals/{meal_id}", status_code=204)
    def delete_meal(meal_id: str) -> None:
        path = rt().repo.photo_path(meal_id)
        if not rt().repo.delete(meal_id):
            raise not_found("Meal")
        if path:
            Path(path).unlink(missing_ok=True)

    @app.get("/api/meals/{meal_id}/photo")
    def meal_photo(meal_id: str) -> FileResponse:
        path = rt().repo.photo_path(meal_id)
        if not path or not Path(path).exists():
            raise not_found("Photo")
        return FileResponse(path)

    if settings.web_dist.exists():
        app.mount("/", StaticFiles(directory=settings.web_dist, html=True), name="web")
    return app


def app() -> FastAPI:  # factory for `uvicorn --factory t2p.api.app:app`
    return create_app()
