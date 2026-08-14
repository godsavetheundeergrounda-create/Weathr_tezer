import json
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from weather.config import MODELS_DIR
from weather.services.core.data_service import get_latest_feature_row, get_recent_series


def city_slug(city: str) -> str:
    return city.strip().lower().replace(" ", "_")


class LSTMForecaster(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64, layers: int = 2, output_size: int = 7) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


def _forecast_dates(base_date: pd.Timestamp, horizon: int) -> list[pd.Timestamp]:
    return [base_date + timedelta(days=offset) for offset in range(1, horizon + 1)]


def _tabular_feature_row(city: str) -> tuple[pd.Timestamp, np.ndarray]:
    row = get_latest_feature_row(city)
    drop_cols = {
        "date",
        "city",
        "t_avg",
        "t_max",
        "t_min",
        "target_t_plus_1",
        "target_t_plus_2",
        "target_t_plus_3",
        "target_t_plus_4",
        "target_t_plus_5",
        "target_t_plus_6",
        "target_t_plus_7",
    }
    feature_cols = [col for col in row.index if col not in drop_cols]
    feature_values = row[feature_cols].astype(float).to_numpy().reshape(1, -1)
    return pd.Timestamp(row["date"]), feature_values


def forecast_tabular(city: str, horizon: int) -> dict:
    base_date, x = _tabular_feature_row(city)
    city_model_dir = MODELS_DIR / city_slug(city) / "tabular_direct"
    preds = []
    for step in range(1, horizon + 1):
        model_path = city_model_dir / f"ridge_h{step}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Tabular model artifact missing: {model_path}")
        model = joblib.load(model_path)
        preds.append(float(model.predict(x)[0]))
    return {"dates": _forecast_dates(base_date, horizon), "predictions": preds}


def forecast_ets(city: str, horizon: int) -> dict:
    fit_path = MODELS_DIR / city_slug(city) / "ets_best.joblib"
    if not fit_path.exists():
        fit_path = MODELS_DIR / city_slug(city) / "ets_holtwinters.joblib"
    if not fit_path.exists():
        raise FileNotFoundError("ETS model artifact missing. Run train_ets_select.py first.")

    fit = joblib.load(fit_path)
    preds = np.asarray(fit.forecast(horizon), dtype=float).tolist()
    base_date = pd.Timestamp(get_latest_feature_row(city)["date"])
    return {"dates": _forecast_dates(base_date, horizon), "predictions": preds}


def forecast_lstm(city: str, horizon: int) -> dict:
    model_path = MODELS_DIR / city_slug(city) / "lstm" / "lstm_h1_h7.pt"
    scaler_path = MODELS_DIR / city_slug(city) / "lstm" / "lstm_scaler.json"
    if not model_path.exists() or not scaler_path.exists():
        raise FileNotFoundError("LSTM artifacts missing. Run train_lstm_multihorizon.py first.")

    with open(scaler_path, "r", encoding="utf-8") as scaler_file:
        scaler = json.load(scaler_file)

    series = get_recent_series(city, points=30).to_numpy(dtype=np.float32)
    if len(series) < 30:
        raise ValueError("Not enough recent points for LSTM inference (need at least 30).")
    x = (series - scaler["mean"]) / scaler["std"]
    x_tensor = torch.tensor(x.reshape(1, 30, 1), dtype=torch.float32)

    model = LSTMForecaster(output_size=7)
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        pred = model(x_tensor).numpy()[0]
    pred = pred * scaler["std"] + scaler["mean"]

    base_date = pd.Timestamp(get_latest_feature_row(city)["date"])
    return {"dates": _forecast_dates(base_date, horizon), "predictions": pred[:horizon].astype(float).tolist()}


def forecast(city: str, model_type: str, horizon: int) -> dict:
    if model_type == "tabular":
        return forecast_tabular(city, horizon)
    if model_type == "ets":
        return forecast_ets(city, horizon)
    if model_type == "lstm":
        return forecast_lstm(city, horizon)
    raise ValueError(f"Unsupported model_type: {model_type}")

