import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error

from weather.config import city_metrics_dir, city_models_dir, city_processed_dir, ensure_repo_dirs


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LSTM direct h+1..h+7 model for a city.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=10)
    return parser.parse_args()


def _build_xy(values: np.ndarray, window: int, horizon: int = 7) -> tuple[np.ndarray, np.ndarray]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for i in range(window, len(values) - horizon + 1):
        xs.append(values[i - window : i])
        ys.append(values[i : i + horizon])
    if not xs:
        return np.empty((0, window), dtype=np.float32), np.empty((0, horizon), dtype=np.float32)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true.reshape(-1), y_pred.reshape(-1))))


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()
    processed_dir = city_processed_dir(args.city)
    model_dir = city_models_dir(args.city) / "lstm"
    metrics_dir = city_metrics_dir(args.city)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(processed_dir / "train.csv", parse_dates=["date"])
    val_df = pd.read_csv(processed_dir / "val.csv", parse_dates=["date"])
    test_df = pd.read_csv(processed_dir / "test.csv", parse_dates=["date"])

    train_values = train_df["t_avg"].astype(float).to_numpy()
    val_values = val_df["t_avg"].astype(float).to_numpy()
    test_values = test_df["t_avg"].astype(float).to_numpy()

    train_mean = float(np.mean(train_values))
    train_std = float(np.std(train_values) + 1e-8)

    train_norm = ((train_values - train_mean) / train_std).astype(np.float32)
    val_norm = ((val_values - train_mean) / train_std).astype(np.float32)
    test_norm = ((test_values - train_mean) / train_std).astype(np.float32)

    x_train, y_train = _build_xy(train_norm, window=args.window, horizon=7)
    x_val, y_val = _build_xy(np.concatenate([train_norm[-args.window :], val_norm]), window=args.window, horizon=7)
    x_test, y_test = _build_xy(np.concatenate([val_norm[-args.window :], test_norm]), window=args.window, horizon=7)
    if len(x_train) == 0:
        raise ValueError("Not enough rows to train LSTM. Need longer history.")

    x_train_t = torch.tensor(x_train[:, :, None], dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)

    model = LSTMForecaster(output_size=7)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    model.train()
    for _ in range(max(1, args.epochs)):
        optimizer.zero_grad()
        pred = model(x_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(torch.tensor(x_val[:, :, None], dtype=torch.float32)).numpy() if len(x_val) else np.empty((0, 7))
        test_pred = model(torch.tensor(x_test[:, :, None], dtype=torch.float32)).numpy() if len(x_test) else np.empty((0, 7))

    val_true = y_val * train_std + train_mean
    test_true = y_test * train_std + train_mean
    val_pred_denorm = val_pred * train_std + train_mean
    test_pred_denorm = test_pred * train_std + train_mean

    metrics = {
        "city": args.city,
        "summary": {
            "val_mae_mean": float(mean_absolute_error(val_true.reshape(-1), val_pred_denorm.reshape(-1))) if len(val_true) else None,
            "val_rmse_mean": rmse(val_true, val_pred_denorm) if len(val_true) else None,
            "test_mae_mean": float(mean_absolute_error(test_true.reshape(-1), test_pred_denorm.reshape(-1))) if len(test_true) else None,
            "test_rmse_mean": rmse(test_true, test_pred_denorm) if len(test_true) else None,
        },
    }

    model_path = model_dir / "lstm_h1_h7.pt"
    scaler_path = model_dir / "lstm_scaler.json"
    metrics_path = metrics_dir / "lstm_direct_h1_h7_metrics.json"
    torch.save(model.state_dict(), model_path)
    with open(scaler_path, "w", encoding="utf-8") as f:
        json.dump({"mean": train_mean, "std": train_std}, f, ensure_ascii=False, indent=2)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"[{args.city}] Saved model: {model_path}")
    print(f"[{args.city}] Saved scaler: {scaler_path}")
    print(f"[{args.city}] Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()

