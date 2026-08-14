from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from weather.config import METRICS_DIR, MODELS_DIR, PROCESSED_DIR


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


def training_status_path(city: str) -> Path:
    folder = METRICS_DIR / city_slug(city)
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "training_status.json"


def _artifact_state(city: str) -> dict:
    slug = city_slug(city)
    features_ok = (PROCESSED_DIR / slug / "features_full.csv").exists()
    tabular_ok = (MODELS_DIR / slug / "tabular_direct" / "ridge_h1.joblib").exists()
    ets_ok = (
        (MODELS_DIR / slug / "ets_best.joblib").exists()
        or (MODELS_DIR / slug / "ets_holtwinters.joblib").exists()
    )
    lstm_ok = (MODELS_DIR / slug / "lstm" / "lstm_h1_h7.pt").exists()
    ready = features_ok and tabular_ok and ets_ok and lstm_ok
    return {
        "ready": ready,
        "features": features_ok,
        "tabular": tabular_ok,
        "ets": ets_ok,
        "lstm": lstm_ok,
    }


def read_training_status(city: str) -> dict:
    path = training_status_path(city)
    artifacts = _artifact_state(city)
    if not path.exists():
        return {
            "city": city,
            "status": "ready" if artifacts["ready"] else "not_trained",
            "artifacts": artifacts,
            "total_steps": 0,
            "completed_steps": 0,
            "progress": 1.0 if artifacts["ready"] else 0.0,
            "current_step": None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)
    total_steps = int(payload.get("total_steps") or 0)
    completed_steps = int(payload.get("completed_steps") or 0)
    if total_steps > 0:
        payload["progress"] = max(0.0, min(1.0, completed_steps / total_steps))
    else:
        payload["progress"] = float(payload.get("progress") or 0.0)
    payload["total_steps"] = total_steps
    payload["completed_steps"] = completed_steps
    payload.setdefault("current_step", None)
    source_updated_at = payload.get("updated_at")
    payload["artifacts"] = artifacts
    status_code = payload.get("status")
    if status_code == "running":
        last_touch_raw = payload.get("finished_at") or source_updated_at or payload.get("started_at")
        last_touch = _parse_dt(last_touch_raw)
        stale = last_touch is not None and (datetime.now(timezone.utc) - last_touch) > timedelta(minutes=20)
        if stale:
            if artifacts["ready"]:
                payload["status"] = "ready"
                payload["progress"] = 1.0
                payload["current_step"] = None
                payload["completed_steps"] = payload.get("total_steps", payload.get("completed_steps", 0))
            else:
                payload["status"] = "failed"
                payload["error"] = payload.get("error") or "Training process stale or interrupted."
    if artifacts["ready"] and payload.get("status") == "completed":
        payload["status"] = "ready"
        payload["progress"] = 1.0
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    return payload


def _parse_dt(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    dt_raw = value.strip()
    if dt_raw.endswith("Z"):
        dt_raw = dt_raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(dt_raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)

