import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from weather.config import city_metrics_dir, city_models_dir, city_processed_dir, ensure_repo_dirs

warnings.simplefilter("ignore", ConvergenceWarning)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/select ETS model for a city.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    return parser.parse_args()


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def score(y_true, y_pred):
    return {"mae": float(mean_absolute_error(y_true, y_pred)), "rmse": rmse(y_true, y_pred)}


configs = [
    {"name": "ETS_AAN", "trend": "add", "seasonal": None, "seasonal_periods": None, "damped_trend": False},
    {"name": "ETS_AAdN", "trend": "add", "seasonal": None, "seasonal_periods": None, "damped_trend": True},
    {"name": "ETS_AAA_7", "trend": "add", "seasonal": "add", "seasonal_periods": 7, "damped_trend": False},
    {"name": "ETS_AAA_30", "trend": "add", "seasonal": "add", "seasonal_periods": 30, "damped_trend": False},
    {"name": "ETS_AAA_365", "trend": "add", "seasonal": "add", "seasonal_periods": 365, "damped_trend": True},
]


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()
    data_dir = city_processed_dir(args.city)
    model_dir = city_models_dir(args.city)
    metrics_dir = city_metrics_dir(args.city)
    model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    val_df = pd.read_csv(data_dir / "val.csv", parse_dates=["date"])
    test_df = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])
    y_train = train_df["t_avg"].values.astype(float)
    y_val = val_df["t_avg"].values.astype(float)
    y_test = test_df["t_avg"].values.astype(float)

    results = []
    best = None
    for cfg in configs:
        try:
            model = ExponentialSmoothing(
                y_train,
                trend=cfg["trend"],
                seasonal=cfg["seasonal"],
                seasonal_periods=cfg["seasonal_periods"],
                damped_trend=cfg["damped_trend"],
                initialization_method="estimated",
            )
            fit = model.fit(optimized=True, use_brute=True)
            val_pred = fit.forecast(len(y_val))
            row = {"config": cfg["name"], **score(y_val, val_pred)}
            results.append(row)
            if best is None or row["rmse"] < best["rmse"]:
                best = {"cfg": cfg, **row}
        except Exception as e:
            results.append({"config": cfg["name"], "error": str(e)})

    y_trainval = np.concatenate([y_train, y_val])
    best_cfg = best["cfg"]
    final_model = ExponentialSmoothing(
        y_trainval,
        trend=best_cfg["trend"],
        seasonal=best_cfg["seasonal"],
        seasonal_periods=best_cfg["seasonal_periods"],
        damped_trend=best_cfg["damped_trend"],
        initialization_method="estimated",
    )
    final_fit = final_model.fit(optimized=True, use_brute=True)
    ets_test = score(y_test, final_fit.forecast(len(y_test)))
    baseline_test = score(y_test, test_df["t_avg"].values)

    out = {
        "city": args.city,
        "val_selection": results,
        "best_on_val": best,
        "test_metrics": {"baseline": baseline_test, "ets_best": ets_test},
    }
    out_path = metrics_dir / "ets_selection_metrics.json"
    model_path = model_dir / "ets_best.joblib"
    joblib.dump(final_fit, model_path)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[{args.city}] Saved model:", model_path)
    print(f"[{args.city}] Saved metrics:", out_path)


if __name__ == "__main__":
    main()

