import argparse
import json
from pathlib import Path

from weather.config import city_metrics_dir, ensure_repo_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build simple model leaderboard for a city.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    return parser.parse_args()


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_scores(metrics_dir: Path) -> list[dict]:
    rows: list[dict] = []

    tabular = _read_json(metrics_dir / "tabular_direct_h1_h7_metrics.json")
    if tabular:
        score = (((tabular.get("summary") or {}).get("ridge_test_rmse_mean")))
        if score is not None:
            rows.append({"model_type": "tabular", "metric": "test_rmse_mean", "value": float(score)})

    ets = _read_json(metrics_dir / "ets_selection_metrics.json")
    if ets:
        score = ((((ets.get("test_metrics") or {}).get("ets_best") or {}).get("rmse")))
        if score is not None:
            rows.append({"model_type": "ets", "metric": "test_rmse", "value": float(score)})

    lstm = _read_json(metrics_dir / "lstm_direct_h1_h7_metrics.json")
    if lstm:
        score = (((lstm.get("summary") or {}).get("test_rmse_mean")))
        if score is not None:
            rows.append({"model_type": "lstm", "metric": "test_rmse_mean", "value": float(score)})

    return rows


def main() -> None:
    args = parse_args()
    ensure_repo_dirs()
    metrics_dir = city_metrics_dir(args.city)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    rows = _extract_scores(metrics_dir)
    rows = sorted(rows, key=lambda item: item["value"])
    for idx, row in enumerate(rows, start=1):
        row["rank"] = idx

    payload = {"city": args.city, "leaderboard": rows}
    out_path = metrics_dir / "leaderboard.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[{args.city}] Saved leaderboard: {out_path}")


if __name__ == "__main__":
    main()

