import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from weather.config import city_metrics_dir, city_models_dir, city_processed_dir, ensure_repo_dirs

DROP_COLS = {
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train tabular h+1 model for a city.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    return parser.parse_args()


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()
    data_dir = city_processed_dir(args.city)
    model_dir = city_models_dir(args.city) / "tabular_h1"
    metrics_dir = city_metrics_dir(args.city)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    val_df = pd.read_csv(data_dir / "val.csv", parse_dates=["date"])
    test_df = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])

    feature_cols = [c for c in train_df.columns if c not in DROP_COLS]
    X_train, y_train = train_df[feature_cols], train_df["target_t_plus_1"]
    X_val, y_val = val_df[feature_cols], val_df["target_t_plus_1"]
    X_test, y_test = test_df[feature_cols], test_df["target_t_plus_1"]

    model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))])
    model.fit(X_train, y_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    model_path = model_dir / "ridge_h1.joblib"
    joblib.dump(model, model_path)

    payload = {
        "city": args.city,
        "target": "target_t_plus_1",
        "model_path": str(model_path),
        "val": {"mae": float(mean_absolute_error(y_val, val_pred)), "rmse": rmse(y_val, val_pred)},
        "test": {"mae": float(mean_absolute_error(y_test, test_pred)), "rmse": rmse(y_test, test_pred)},
    }
    out_path = metrics_dir / "tabular_h1_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[{args.city}] Saved model: {model_path}")
    print(f"[{args.city}] Saved metrics: {out_path}")


if __name__ == "__main__":
    main()

