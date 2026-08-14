from __future__ import annotations

import json
import os
from pathlib import Path

import requests

from weather.constants import DEFAULT_CITY_CONFIGS


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
REGISTRY_PATH = Path(os.getenv("WEATHER_CITY_REGISTRY_PATH", CONFIG_DIR / "cities_registry.json"))


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


def _normalize(city: str) -> str:
    return city.strip().casefold()


def _default_entries() -> list[dict]:
    return [
        {"city": city, "slug": city_slug(city), "lat": lat, "lon": lon, "timezone": timezone}
        for city, (lat, lon, timezone) in DEFAULT_CITY_CONFIGS.items()
    ]


def _ensure_registry_file() -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if REGISTRY_PATH.exists():
        return
    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump({"cities": _default_entries()}, file, ensure_ascii=False, indent=2)


def load_registry() -> dict:
    _ensure_registry_file()
    with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
        payload = json.load(file)
    if "cities" not in payload or not isinstance(payload["cities"], list):
        payload = {"cities": _default_entries()}
        save_registry(payload)
    return payload


def save_registry(payload: dict) -> None:
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REGISTRY_PATH, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def list_cities() -> list[dict]:
    return load_registry()["cities"]


def _find_city_entry(city: str) -> dict | None:
    normalized = _normalize(city)
    for entry in list_cities():
        if _normalize(entry["city"]) == normalized or _normalize(entry["slug"]) == normalized:
            return entry
    return None


def search_cities(query: str, limit: int = 10) -> list[dict]:
    normalized = _normalize(query)
    matched = []
    for entry in list_cities():
        city_name = _normalize(entry["city"])
        slug_name = _normalize(entry["slug"])
        if normalized in city_name or normalized in slug_name:
            matched.append(entry)
        if len(matched) >= limit:
            break
    return matched


def _geocode_city(city: str) -> dict:
    response = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=30,
    )
    response.raise_for_status()
    results = response.json().get("results") or []
    if not results:
        raise ValueError(f"City '{city}' not found in geocoding API.")

    top = results[0]
    canonical_name = top.get("name") or city.strip()
    timezone_name = top.get("timezone") or "UTC"
    lat = top.get("latitude")
    lon = top.get("longitude")
    if lat is None or lon is None:
        raise ValueError(f"Geocoding response for '{city}' has no coordinates.")

    return {
        "city": canonical_name,
        "slug": city_slug(canonical_name),
        "lat": float(lat),
        "lon": float(lon),
        "timezone": timezone_name,
    }


def resolve_city(city: str, auto_create: bool = True) -> dict:
    existing = _find_city_entry(city)
    if existing:
        return existing
    if not auto_create:
        raise ValueError(f"City '{city}' is not registered.")

    new_entry = _geocode_city(city)
    payload = load_registry()
    payload["cities"].append(new_entry)
    save_registry(payload)
    return new_entry

