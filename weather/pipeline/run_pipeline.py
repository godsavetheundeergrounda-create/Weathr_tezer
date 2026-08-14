import argparse
import json
import subprocess
import sys
from datetime import date
from datetime import datetime, timezone
from pathlib import Path

from weather.config import REPO_ROOT, get_registered_cities, resolve_city_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full weather forecasting training pipeline.")
    parser.add_argument("--city", type=str, default="")
    parser.add_argument("--cities", type=str, default="", help="Comma-separated list of cities.")
    parser.add_argument("--start-date", type=str, default="2018-01-01")
    parser.add_argument("--end-date", type=str, default=date.today().isoformat())
    parser.add_argument("--lat", type=float, default=None)
    parser.add_argument("--lon", type=float, default=None)
    parser.add_argument("--timezone", type=str, default="")
    parser.add_argument("--status-file", type=str, default="")
    parser.add_argument("--skip-ingest", action="store_true", help="Skip weather API download and use existing raw CSV.")
    return parser.parse_args()


def run_step(command: list[str], title: str) -> None:
    print(f"\n=== {title} ===")
    print("Command:", " ".join(command))
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def _write_status(path: str, payload: dict) -> None:
    if not path:
        return
    status_path = Path(path)
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with open(status_path, "w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    python = sys.executable
    if args.cities.strip():
        selected_cities = [city.strip() for city in args.cities.split(",") if city.strip()]
    elif args.city.strip():
        selected_cities = [args.city.strip()]
    else:
        selected_cities = get_registered_cities()

    resolved_specs: list[tuple[str, float, float, str]] = []
    for city in selected_cities:
        if len(selected_cities) == 1 and args.lat is not None and args.lon is not None and args.timezone.strip():
            resolved_specs.append((city.strip(), args.lat, args.lon, args.timezone.strip()))
        else:
            resolved_specs.append(resolve_city_config(city))

    step_plan: list[dict] = []
    for canonical_city, lat, lon, timezone_name in resolved_specs:
        if not args.skip_ingest:
            step_plan.append(
                {
                    "city": canonical_city,
                    "kind": "ingest",
                    "title": f"[{canonical_city}] Ingest historical weather data",
                    "command": [
                        python,
                        "-m",
                        "weather.services.external.ingest_weather",
                        "--city",
                        canonical_city,
                        "--lat",
                        str(lat),
                        "--lon",
                        str(lon),
                        "--start-date",
                        args.start_date,
                        "--end-date",
                        args.end_date,
                        "--timezone",
                        timezone_name,
                    ],
                }
            )
        raw_file_name = f"{canonical_city.lower().replace(' ', '_')}_daily_{args.start_date}_{args.end_date}.csv"
        step_plan.append(
            {
                "city": canonical_city,
                "kind": "features",
                "title": f"[{canonical_city}] Build features",
                "command": [
                    python,
                    "-m",
                    "weather.pipeline.feature_pipeline",
                    "--city",
                    canonical_city,
                    "--raw-file",
                    raw_file_name,
                ],
            }
        )
        step_plan.append(
            {
                "city": canonical_city,
                "kind": "train_tabular",
                "title": f"[{canonical_city}] Train tabular models",
                "command": [python, "-m", "weather.pipeline.train_models", "--city", canonical_city, "--models", "tabular"],
            }
        )
        step_plan.append(
            {
                "city": canonical_city,
                "kind": "train_ets",
                "title": f"[{canonical_city}] Train ETS model",
                "command": [python, "-m", "weather.pipeline.train_models", "--city", canonical_city, "--models", "ets"],
            }
        )
        step_plan.append(
            {
                "city": canonical_city,
                "kind": "train_lstm",
                "title": f"[{canonical_city}] Train LSTM model",
                "command": [python, "-m", "weather.pipeline.train_models", "--city", canonical_city, "--models", "lstm"],
            }
        )
        step_plan.append(
            {
                "city": canonical_city,
                "kind": "compare",
                "title": f"[{canonical_city}] Build model leaderboard",
                "command": [python, "-m", "weather.pipeline.compare_models", "--city", canonical_city],
            }
        )

    started_at = datetime.now(timezone.utc).isoformat()
    total_steps = len(step_plan)
    completed_cities: list[str] = []
    completed_steps = 0
    current_step_title = None
    _write_status(
        args.status_file,
        {
            "status": "running",
            "started_at": started_at,
            "cities": [city for city, _, _, _ in resolved_specs],
            "total_steps": total_steps,
            "completed_steps": completed_steps,
            "progress": 0.0,
            "current_step": None,
        },
    )
    try:
        for idx, step in enumerate(step_plan, start=1):
            current_step_title = step["title"]
            _write_status(
                args.status_file,
                {
                    "status": "running",
                    "started_at": started_at,
                    "cities": [city for city, _, _, _ in resolved_specs],
                    "total_steps": total_steps,
                    "completed_steps": completed_steps,
                    "progress": (completed_steps / total_steps) if total_steps else 1.0,
                    "current_step": current_step_title,
                },
            )
            run_step(step["command"], current_step_title)
            completed_steps = idx
            if step["kind"] == "compare" and step["city"] not in completed_cities:
                completed_cities.append(step["city"])

        _write_status(
            args.status_file,
            {
                "status": "completed",
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "cities": completed_cities,
                "total_steps": total_steps,
                "completed_steps": total_steps,
                "progress": 1.0,
                "current_step": None,
            },
        )
        print("\nPipeline completed successfully.")
    except Exception as exc:
        _write_status(
            args.status_file,
            {
                "status": "failed",
                "started_at": started_at,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "cities": completed_cities,
                "total_steps": total_steps,
                "completed_steps": completed_steps,
                "progress": (completed_steps / total_steps) if total_steps else 0.0,
                "current_step": current_step_title,
                "error": str(exc),
            },
        )
        raise


if __name__ == "__main__":
    main()

