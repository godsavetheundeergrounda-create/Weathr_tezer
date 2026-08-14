from pathlib import Path

import numpy as np
import pandas as pd

from weather.config import PROCESSED_DIR, RAW_DIR


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


def _find_city_raw_file(city: str) -> Path:
    slug = city_slug(city)
    files = sorted(RAW_DIR.glob(f"{slug}_daily_*.csv"))
    if files:
        return files[-1]
    raise FileNotFoundError(f"No raw weather CSV found for city '{city}'.")


def load_features_frame(city: str) -> pd.DataFrame:
    features_path = PROCESSED_DIR / city_slug(city) / "features_full.csv"
    if not features_path.exists():
        raise FileNotFoundError(f"features_full.csv not found for city '{city}'. Run pipeline first.")
    return pd.read_csv(features_path, parse_dates=["date"])


def get_latest_feature_row(city: str) -> pd.Series:
    frame = load_features_frame(city).sort_values("date")
    city_frame = frame[frame["city"].str.lower() == city.lower()]
    if city_frame.empty:
        raise ValueError(f"No processed rows found for city '{city}'.")
    return city_frame.iloc[-1]


def get_recent_series(city: str, points: int = 60) -> pd.Series:
    city_frame = load_city_raw_frame(city)
    if city_frame.empty:
        raise ValueError(f"No rows for city '{city}' in raw weather data.")
    return city_frame["t_avg"].tail(points).astype(float)


def get_actuals(city: str, start_date: str, end_date: str) -> pd.DataFrame:
    city_frame = load_city_raw_frame(city)
    if city_frame.empty:
        raise ValueError(f"No rows for city '{city}' in raw weather data.")

    mask = (city_frame["date"] >= pd.Timestamp(start_date)) & (city_frame["date"] <= pd.Timestamp(end_date))
    return city_frame.loc[mask, ["date", "t_avg"]].copy()


def load_city_raw_frame(city: str) -> pd.DataFrame:
    raw_path = _find_city_raw_file(city)
    frame = pd.read_csv(raw_path, parse_dates=["date"]).sort_values("date")
    city_frame = frame[frame["city"].str.lower() == city.lower()]
    if city_frame.empty:
        raise ValueError(f"No rows for city '{city}' in raw file {raw_path.name}.")
    return city_frame[["date", "t_avg"]].copy()


def get_latest_raw_date(city: str) -> pd.Timestamp:
    frame = load_city_raw_frame(city).sort_values("date")
    if frame.empty:
        raise ValueError(f"No raw rows found for city '{city}'.")
    return pd.Timestamp(frame.iloc[-1]["date"])


def get_latest_inference_row(city: str) -> pd.Series:
    raw_path = _find_city_raw_file(city)
    frame = pd.read_csv(raw_path, parse_dates=["date"]).sort_values("date")
    city_frame = frame[frame["city"].str.lower() == city.lower()].copy()
    if city_frame.empty:
        raise ValueError(f"No rows for city '{city}' in raw file {raw_path.name}.")

    city_frame["date"] = pd.to_datetime(city_frame["date"])
    city_frame = city_frame.sort_values("date").drop_duplicates(subset=["date", "city"]).reset_index(drop=True)

    num_cols = ["t_avg", "t_max", "t_min"]
    city_frame[num_cols] = city_frame[num_cols].astype(float)
    city_frame[num_cols] = city_frame[num_cols].interpolate(method="linear").ffill().bfill()

    city_frame["dow"] = city_frame["date"].dt.dayofweek
    city_frame["month"] = city_frame["date"].dt.month
    city_frame["dayofyear"] = city_frame["date"].dt.dayofyear
    city_frame["weekofyear"] = city_frame["date"].dt.isocalendar().week.astype(int)

    city_frame["doy_sin"] = np.sin(2 * np.pi * city_frame["dayofyear"] / 365.25)
    city_frame["doy_cos"] = np.cos(2 * np.pi * city_frame["dayofyear"] / 365.25)
    city_frame["dow_sin"] = np.sin(2 * np.pi * city_frame["dow"] / 7)
    city_frame["dow_cos"] = np.cos(2 * np.pi * city_frame["dow"] / 7)

    for lag in (1, 2, 3, 7, 14):
        city_frame[f"t_avg_lag_{lag}"] = city_frame["t_avg"].shift(lag)

    for window in (3, 7, 14):
        city_frame[f"t_avg_roll_mean_{window}"] = city_frame["t_avg"].shift(1).rolling(window=window).mean()
        city_frame[f"t_avg_roll_std_{window}"] = city_frame["t_avg"].shift(1).rolling(window=window).std()

    inference_frame = city_frame.dropna().reset_index(drop=True)
    if inference_frame.empty:
        raise ValueError(f"Not enough historical points to build inference features for '{city}'.")
    return inference_frame.iloc[-1]

