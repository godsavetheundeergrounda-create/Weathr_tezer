import argparse
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from weather.config import RAW_DIR, default_raw_csv, ensure_repo_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch historical weather data from Open-Meteo archive API.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    parser.add_argument("--lat", type=float, default=56.8389)
    parser.add_argument("--lon", type=float, default=60.6057)
    parser.add_argument("--start-date", type=str, default="2018-01-01")
    parser.add_argument("--end-date", type=str, default=date.today().isoformat())
    parser.add_argument("--timezone", type=str, default="Asia/Yekaterinburg")
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Optional absolute or relative output path. If empty, a default file name is used in data/raw.",
    )
    return parser.parse_args()


def resolve_output(args: argparse.Namespace) -> Path:
    if args.output:
        out_path = Path(args.output)
        if out_path.is_absolute():
            return out_path
        return RAW_DIR / out_path
    return default_raw_csv(args.city, args.start_date, args.end_date)


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": args.lat,
        "longitude": args.lon,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
        "timezone": args.timezone,
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()

    daily = payload.get("daily", {})
    df = pd.DataFrame(
        {
            "date": daily.get("time", []),
            "t_avg": daily.get("temperature_2m_mean", []),
            "t_max": daily.get("temperature_2m_max", []),
            "t_min": daily.get("temperature_2m_min", []),
        }
    )
    df["city"] = args.city

    output_path = resolve_output(args)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")

    print(f"Saved: {output_path}")
    print("Rows:", len(df))
    print("Nulls:\n", df.isna().sum())


if __name__ == "__main__":
    main()

