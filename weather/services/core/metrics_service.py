import json
from pathlib import Path

from weather.config import METRICS_DIR
from weather.services.core.postfact_service import read_postfact_summary


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def get_all_metrics(city: str) -> dict:
    city_metrics = METRICS_DIR / city_slug(city)
    postfact_summary = read_postfact_summary(city)
    return {
        "city": city,
        "tabular_h1": _read_json(city_metrics / "tabular_h1_metrics.json"),
        "tabular_direct_h1_h7": _read_json(city_metrics / "tabular_direct_h1_h7_metrics.json"),
        "ets_selection": _read_json(city_metrics / "ets_selection_metrics.json"),
        "ets_test": _read_json(city_metrics / "ets_test_metrics.json"),
        "lstm_direct_h1_h7": _read_json(city_metrics / "lstm_direct_h1_h7_metrics.json"),
        "leaderboard": _read_json(city_metrics / "leaderboard.json"),
        "postfact_auto": postfact_summary,
    }


def get_metrics_by_model(city: str, model_type: str) -> dict:
    all_metrics = get_all_metrics(city)
    postfact_models = ((all_metrics.get("postfact_auto") or {}).get("models") or {})
    mapping = {
        "tabular": all_metrics["tabular_direct_h1_h7"] or all_metrics["tabular_h1"],
        "ets": all_metrics["ets_selection"] or all_metrics["ets_test"],
        "lstm": all_metrics["lstm_direct_h1_h7"],
    }
    if model_type not in mapping:
        raise ValueError(f"Unsupported model_type: {model_type}")
    return {
        "city": city,
        "model_type": model_type,
        "metrics": mapping[model_type],
        "postfact_auto": postfact_models.get(model_type),
    }

