import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from weather.config import RAW_DIR, city_processed_dir, ensure_repo_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build weather features and train/val/test splits for one city.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    parser.add_argument("--raw-file", type=str, default="", help="Raw CSV filename in data/raw or absolute path.")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def _resolve_raw_path(raw_file: str) -> Path:
    if not raw_file:
        raise ValueError("raw-file is required")
    path = Path(raw_file)
    if path.is_absolute():
        return path
    return RAW_DIR / raw_file


def _build_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates(subset=["date", "city"]).reset_index(drop=True)

    num_cols = ["t_avg", "t_max", "t_min"]
    df[num_cols] = df[num_cols].astype(float)
    df[num_cols] = df[num_cols].interpolate(method="linear").ffill().bfill()

    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["doy_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)

    for lag in (1, 2, 3, 7, 14):
        df[f"t_avg_lag_{lag}"] = df["t_avg"].shift(lag)
    for window in (3, 7, 14):
        df[f"t_avg_roll_mean_{window}"] = df["t_avg"].shift(1).rolling(window=window).mean()
        df[f"t_avg_roll_std_{window}"] = df["t_avg"].shift(1).rolling(window=window).std()
    for h in range(1, 8):
        df[f"target_t_plus_{h}"] = df["t_avg"].shift(-h)

    return df.dropna().reset_index(drop=True)


def _split_by_time(df: pd.DataFrame, val_ratio: float, test_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(df)
    if n < 30:
        raise ValueError("Not enough rows after feature generation. Need at least 30.")
    n_test = max(1, int(n * test_ratio))
    n_val = max(1, int(n * val_ratio))
    n_train = n - n_val - n_test
    if n_train <= 0:
        raise ValueError("Split ratios leave no rows for train set.")
    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train : n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val :].copy()
    return train_df, val_df, test_df


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()

    raw_path = _resolve_raw_path(args.raw_file)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw weather file not found: {raw_path}")

    raw_df = pd.read_csv(raw_path, parse_dates=["date"])
    city_df = raw_df[raw_df["city"].str.lower() == args.city.lower()].copy()
    if city_df.empty:
        raise ValueError(f"No rows for city '{args.city}' in raw file {raw_path.name}.")

    features_df = _build_features(city_df)
    train_df, val_df, test_df = _split_by_time(features_df, args.val_ratio, args.test_ratio)

    out_dir = city_processed_dir(args.city)
    out_dir.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(out_dir / "features_full.csv", index=False, encoding="utf-8")
    train_df.to_csv(out_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(out_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(out_dir / "test.csv", index=False, encoding="utf-8")

    print(f"[{args.city}] features_full.csv rows: {len(features_df)}")
    print(f"[{args.city}] train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)}")


if __name__ == "__main__":
    main()

