# Architecture

## Data Flow

1. `weather/services/external/ingest_weather.py` downloads historical daily weather data (`t_avg`, `t_max`, `t_min`) from Open-Meteo.
2. `weather/pipeline/feature_pipeline.py` generates lag, rolling, and calendar features and creates train/val/test splits.
3. Training scripts produce model artifacts and metrics:
   - `weather/pipeline/train_tabular.py`
   - `weather/pipeline/train_tabular_multihorizon.py`
   - `weather/pipeline/train_ets_select.py`
   - `weather/pipeline/train_lstm_multihorizon.py`
4. `weather/pipeline/compare_models.py` generates unified leaderboard.
5. `weather/main.py` serves forecasts/metrics/actuals.
6. `weather/frontend/app.py` displays controls + chart + metrics.

## Runtime Components

- **Backend (FastAPI)**: inference endpoints, actuals endpoint, retrain trigger.
- **Frontend (Streamlit)**: user controls and visualization.
- **Volumes**:
  - `/app/data`
  - `/app/models`
  - `/app/metrics`

## Forecasting strategies

- **Tabular**: direct strategy with separate model per horizon (`h1..h7`).
- **ETS**: selected on validation, retrained on train+val.
- **LSTM**: multi-output sequence model for `h1..h7`.
