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

HORIZONS = [1, 2, 3, 4, 5, 6, 7]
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
    parser = argparse.ArgumentParser(description="Train tabular h+1..h+7 models for a city.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    return parser.parse_args()


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate(y_true, y_pred):
    return {"mae": float(mean_absolute_error(y_true, y_pred)), "rmse": rmse(y_true, y_pred)}


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()
    data_dir = city_processed_dir(args.city)
    model_dir = city_models_dir(args.city) / "tabular_direct"
    metrics_dir = city_metrics_dir(args.city)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    val_df = pd.read_csv(data_dir / "val.csv", parse_dates=["date"])
    test_df = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])
    feature_cols = [c for c in train_df.columns if c not in DROP_COLS]
    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    results = {"city": args.city, "feature_count": len(feature_cols), "horizons": {}, "summary": {}}
    for h in HORIZONS:
        target_col = f"target_t_plus_{h}"
        y_train = train_df[target_col]
        y_val = val_df[target_col]
        y_test = test_df[target_col]

        baseline_val = evaluate(y_val, val_df["t_avg"].values)
        baseline_test = evaluate(y_test, test_df["t_avg"].values)

        model = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0, random_state=42))])
        model.fit(X_train, y_train)
        ridge_val = evaluate(y_val, model.predict(X_val))
        ridge_test = evaluate(y_test, model.predict(X_test))

        model_path = model_dir / f"ridge_h{h}.joblib"
        joblib.dump(model, model_path)

        results["horizons"][f"h{h}"] = {
            "target": target_col,
            "baseline_col": "t_avg_persistence",
            "baseline": {"val": baseline_val, "test": baseline_test},
            "ridge": {"val": ridge_val, "test": ridge_test},
            "model_path": str(model_path),
        }

    def mean_metric(block: str, split: str, metric: str) -> float:
        vals = [results["horizons"][f"h{h}"][block][split][metric] for h in HORIZONS]
        return float(np.mean(vals))

    results["summary"] = {
        "baseline_val_mae_mean": mean_metric("baseline", "val", "mae"),
        "baseline_val_rmse_mean": mean_metric("baseline", "val", "rmse"),
        "baseline_test_mae_mean": mean_metric("baseline", "test", "mae"),
        "baseline_test_rmse_mean": mean_metric("baseline", "test", "rmse"),
        "ridge_val_mae_mean": mean_metric("ridge", "val", "mae"),
        "ridge_val_rmse_mean": mean_metric("ridge", "val", "rmse"),
        "ridge_test_mae_mean": mean_metric("ridge", "test", "mae"),
        "ridge_test_rmse_mean": mean_metric("ridge", "test", "rmse"),
    }

    out_json = metrics_dir / "tabular_direct_h1_h7_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"[{args.city}] Saved metrics:", out_json)


if __name__ == "__main__":
    main()

