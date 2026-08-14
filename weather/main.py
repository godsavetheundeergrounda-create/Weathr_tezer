import subprocess
import sys
import threading
import time
from datetime import date, timedelta

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from weather.city_registry import list_cities, resolve_city, search_cities
from weather.config import DEFAULT_CITY, REPO_ROOT, SYNC_INTERVAL_MINUTES, SYNC_LOOKBACK_DAYS
from weather.schemas import (
    ActualPoint,
    ActualsResponse,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    RetrainResponse,
)
from weather.services.core.data_service import get_actuals
from weather.services.core.forecast_service import forecast
from weather.services.core.metrics_service import get_all_metrics, get_metrics_by_model
from weather.services.core.postfact_service import log_forecast_request, sync_postfact_for_city
from weather.services.core.training_status_service import read_training_status, training_status_path


app = FastAPI(title="Weather Tezer API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _refresh_actuals_and_postfact() -> None:
    end_date = date.today()
    start_date = end_date - timedelta(days=SYNC_LOOKBACK_DAYS)
    for entry in list_cities():
        city = entry["city"]
        lat = entry["lat"]
        lon = entry["lon"]
        timezone_name = entry["timezone"]
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "weather.services.external.ingest_weather",
                    "--city",
                    city,
                    "--lat",
                    str(lat),
                    "--lon",
                    str(lon),
                    "--start-date",
                    start_date.isoformat(),
                    "--end-date",
                    end_date.isoformat(),
                    "--timezone",
                    timezone_name,
                ],
                cwd=REPO_ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            continue
        sync_postfact_for_city(city)


def _auto_sync_loop() -> None:
    interval_seconds = max(300, SYNC_INTERVAL_MINUTES * 60)
    while True:
        _refresh_actuals_and_postfact()
        time.sleep(interval_seconds)


@app.on_event("startup")
def startup_auto_sync() -> None:
    worker = threading.Thread(target=_auto_sync_loop, daemon=True, name="weather-auto-sync")
    worker.start()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/forecast", response_model=ForecastResponse)
def forecast_endpoint(payload: ForecastRequest) -> ForecastResponse:
    try:
        city_entry = resolve_city(payload.city, auto_create=True)
        canonical_city = city_entry["city"]
        result = forecast(city=canonical_city, model_type=payload.model_type, horizon=payload.horizon)
        points = [
            ForecastPoint(date=item_date.date(), y_pred=float(pred))
            for item_date, pred in zip(result["dates"], result["predictions"])
        ]
        log_forecast_request(
            city=canonical_city,
            model_type=payload.model_type,
            horizon=payload.horizon,
            points=[{"date": point.date.isoformat(), "y_pred": point.y_pred} for point in points],
        )
        postfact_mae = None
        postfact_rmse = None
        actual_frame = get_actuals(
            city=canonical_city,
            start_date=points[0].date.isoformat(),
            end_date=points[-1].date.isoformat(),
        )
        if not actual_frame.empty:
            pred_map = {p.date.isoformat(): p.y_pred for p in points}
            merged = actual_frame.copy()
            merged["pred"] = merged["date"].dt.date.astype(str).map(pred_map)
            merged = merged.dropna(subset=["pred"])
            if not merged.empty:
                y_true = merged["t_avg"].astype(float).to_numpy()
                y_pred = merged["pred"].astype(float).to_numpy()
                postfact_mae = float(np.mean(np.abs(y_true - y_pred)))
                postfact_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        return ForecastResponse(
            city=canonical_city,
            model_type=payload.model_type,
            horizon=payload.horizon,
            points=points,
            postfact_mae=postfact_mae,
            postfact_rmse=postfact_rmse,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover - safety catch for runtime issues
        raise HTTPException(status_code=500, detail=f"Forecast failed: {exc}") from exc


@app.get("/metrics")
def metrics_endpoint(
    city: str = Query(default=DEFAULT_CITY),
    model_type: str | None = Query(default=None, pattern="^(tabular|ets|lstm)$"),
) -> dict:
    try:
        canonical_city = resolve_city(city, auto_create=True)["city"]
        if model_type:
            return get_metrics_by_model(canonical_city, model_type)
        return get_all_metrics(canonical_city)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/actuals", response_model=ActualsResponse)
def actuals_endpoint(
    city: str = Query(default=DEFAULT_CITY),
    start_date: date = Query(...),
    end_date: date = Query(...),
) -> ActualsResponse:
    if start_date > end_date:
        raise HTTPException(status_code=400, detail="start_date must be <= end_date")

    try:
        canonical_city = resolve_city(city, auto_create=True)["city"]
        frame = get_actuals(city=canonical_city, start_date=start_date.isoformat(), end_date=end_date.isoformat())
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    points = [ActualPoint(date=row.date(), t_avg=float(val)) for row, val in zip(frame["date"], frame["t_avg"])]
    return ActualsResponse(city=canonical_city, points=points)


@app.post("/retrain", response_model=RetrainResponse)
def retrain_endpoint(city: str = Query(default=DEFAULT_CITY)) -> RetrainResponse:
    try:
        city_entry = resolve_city(city, auto_create=True)
        status_path = training_status_path(city_entry["city"])
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "weather.pipeline.run_pipeline",
                "--city",
                city_entry["city"],
                "--lat",
                str(city_entry["lat"]),
                "--lon",
                str(city_entry["lon"]),
                "--timezone",
                city_entry["timezone"],
                "--status-file",
                str(status_path),
            ],
            cwd=REPO_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to launch retrain: {exc}") from exc

    return RetrainResponse(status="started", detail="Retraining triggered in background.")


@app.post("/postfact/sync")
def postfact_sync_endpoint(city: str = Query(default=DEFAULT_CITY)) -> dict:
    try:
        canonical_city = resolve_city(city, auto_create=True)["city"]
        return sync_postfact_for_city(canonical_city)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Postfact sync failed: {exc}") from exc


@app.get("/training/status")
def training_status_endpoint(city: str = Query(default=DEFAULT_CITY)) -> dict:
    try:
        canonical_city = resolve_city(city, auto_create=True)["city"]
        return read_training_status(canonical_city)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Training status failed: {exc}") from exc


@app.get("/cities")
def cities_endpoint(query: str = Query(default=""), limit: int = Query(default=10, ge=1, le=100)) -> dict:
    if query.strip():
        return {"cities": search_cities(query, limit=limit)}
    return {"cities": list_cities()[:limit]}


@app.post("/cities/resolve")
def cities_resolve_endpoint(city: str = Query(..., min_length=2)) -> dict:
    try:
        return resolve_city(city, auto_create=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"City resolve failed: {exc}") from exc

