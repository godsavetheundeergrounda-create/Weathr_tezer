from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np

from weather.config import METRICS_DIR
from weather.services.core.data_service import load_city_raw_frame


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


def _city_metrics_dir(city: str, create: bool = False) -> Path:
    path = METRICS_DIR / city_slug(city)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def _history_path(city: str) -> Path:
    return _city_metrics_dir(city) / "forecast_history.jsonl"


def _evaluations_path(city: str) -> Path:
    return _city_metrics_dir(city) / "postfact_evaluations.jsonl"


def _summary_path(city: str) -> Path:
    return _city_metrics_dir(city) / "postfact_summary.json"


def _append_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def log_forecast_request(city: str, model_type: str, horizon: int, points: list[dict]) -> str:
    forecast_id = str(uuid4())
    payload = {
        "forecast_id": forecast_id,
        "city": city,
        "model_type": model_type,
        "horizon": horizon,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "points": points,
    }
    _append_jsonl(_history_path(city), [payload])
    return forecast_id


def sync_postfact_for_city(city: str) -> dict:
    history_path = _history_path(city)
    if not history_path.exists():
        return {"city": city, "new_evaluations": 0, "evaluated_total": 0}

    history = _read_jsonl(history_path)
    if not history:
        return {"city": city, "new_evaluations": 0, "evaluated_total": 0}

    evaluated = _read_jsonl(_evaluations_path(city))
    evaluated_ids = {row.get("forecast_id") for row in evaluated}
    actuals = load_city_raw_frame(city)
    actual_map = {
        row_date.date().isoformat(): float(temp)
        for row_date, temp in zip(actuals["date"], actuals["t_avg"])
    }

    new_rows: list[dict] = []
    for request_row in history:
        forecast_id = request_row.get("forecast_id")
        if not forecast_id or forecast_id in evaluated_ids:
            continue

        points = request_row.get("points") or []
        if not points:
            continue

        y_true: list[float] = []
        y_pred: list[float] = []
        missing_actual = False
        for point in points:
            point_date = point.get("date")
            if point_date not in actual_map:
                missing_actual = True
                break
            y_true.append(actual_map[point_date])
            y_pred.append(float(point.get("y_pred")))
        if missing_actual:
            continue

        y_true_np = np.asarray(y_true, dtype=float)
        y_pred_np = np.asarray(y_pred, dtype=float)
        mae = float(np.mean(np.abs(y_true_np - y_pred_np)))
        rmse = float(np.sqrt(np.mean((y_true_np - y_pred_np) ** 2)))
        new_rows.append(
            {
                "forecast_id": forecast_id,
                "city": city,
                "model_type": request_row.get("model_type"),
                "horizon": request_row.get("horizon"),
                "generated_at": request_row.get("generated_at"),
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
                "mae": mae,
                "rmse": rmse,
                "points_count": len(y_true),
            }
        )

    _append_jsonl(_evaluations_path(city), new_rows)
    all_rows = evaluated + new_rows
    _write_summary(city, all_rows)
    return {"city": city, "new_evaluations": len(new_rows), "evaluated_total": len(all_rows)}


def _write_summary(city: str, rows: list[dict]) -> None:
    by_model: dict[str, dict[str, float | int]] = {}
    for row in rows:
        model_type = row.get("model_type")
        if not model_type:
            continue
        model_bucket = by_model.setdefault(model_type, {"count": 0, "mae_sum": 0.0, "rmse_sum": 0.0})
        model_bucket["count"] = int(model_bucket["count"]) + 1
        model_bucket["mae_sum"] = float(model_bucket["mae_sum"]) + float(row.get("mae", 0.0))
        model_bucket["rmse_sum"] = float(model_bucket["rmse_sum"]) + float(row.get("rmse", 0.0))

    summary_models = {}
    for model_type, bucket in by_model.items():
        count = int(bucket["count"])
        summary_models[model_type] = {
            "evaluated_forecasts": count,
            "mae_mean": float(bucket["mae_sum"]) / count if count else None,
            "rmse_mean": float(bucket["rmse_sum"]) / count if count else None,
        }

    payload = {
        "city": city,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "total_evaluated": len(rows),
        "models": summary_models,
    }
    summary_path = _summary_path(city)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def read_postfact_summary(city: str) -> dict | None:
    path = _summary_path(city)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

