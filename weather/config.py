import os
from pathlib import Path

from weather.city_registry import list_cities, resolve_city


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("WEATHER_DATA_DIR", REPO_ROOT / "data"))
RAW_DIR = Path(os.getenv("WEATHER_RAW_DIR", DATA_DIR / "raw"))
PROCESSED_DIR = Path(os.getenv("WEATHER_PROCESSED_DIR", DATA_DIR / "processed"))
MODELS_DIR = Path(os.getenv("WEATHER_MODELS_DIR", REPO_ROOT / "models"))
METRICS_DIR = Path(os.getenv("WEATHER_METRICS_DIR", REPO_ROOT / "metrics"))
CITY_REGISTRY_PATH = Path(os.getenv("WEATHER_CITY_REGISTRY_PATH", REPO_ROOT / "configs" / "cities_registry.json"))

DEFAULT_CITY = os.getenv("WEATHER_DEFAULT_CITY", "Ekaterinburg")
SYNC_INTERVAL_MINUTES = int(os.getenv("WEATHER_SYNC_INTERVAL_MINUTES", "1440"))
SYNC_LOOKBACK_DAYS = int(os.getenv("WEATHER_SYNC_LOOKBACK_DAYS", "45"))


def ensure_repo_dirs() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, METRICS_DIR, CITY_REGISTRY_PATH.parent):
        directory.mkdir(parents=True, exist_ok=True)


def get_registered_cities() -> list[str]:
    return [entry["city"] for entry in list_cities()]


def resolve_city_config(city: str) -> tuple[str, float, float, str]:
    entry = resolve_city(city, auto_create=True)
    return entry["city"], float(entry["lat"]), float(entry["lon"]), entry["timezone"]


def default_raw_csv(city: str, start_date: str, end_date: str) -> Path:
    return RAW_DIR / f"{city_slug(city)}_daily_{start_date}_{end_date}.csv"


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


def city_processed_dir(city: str) -> Path:
    return PROCESSED_DIR / city_slug(city)


def city_models_dir(city: str) -> Path:
    return MODELS_DIR / city_slug(city)


def city_metrics_dir(city: str) -> Path:
    return METRICS_DIR / city_slug(city)

