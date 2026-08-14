import argparse
import subprocess
import sys

from weather.config import REPO_ROOT


MODEL_STEPS: dict[str, list[list[str]]] = {
    "tabular": [
        ["-m", "weather.pipeline.train_tabular"],
        ["-m", "weather.pipeline.train_tabular_multihorizon"],
    ],
    "ets": [["-m", "weather.pipeline.train_ets_select"]],
    "lstm": [["-m", "weather.pipeline.train_lstm_multihorizon"]],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified model training entrypoint.")
    parser.add_argument("--city", type=str, default="Ekaterinburg")
    parser.add_argument(
        "--models",
        type=str,
        default="tabular,ets,lstm",
        help="Comma-separated model list: tabular, ets, lstm",
    )
    return parser.parse_args()


def run_step(command: list[str], title: str) -> None:
    print(f"\n=== {title} ===")
    print("Command:", " ".join(command))
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> None:
    args = parse_args()
    selected_models = [name.strip() for name in args.models.split(",") if name.strip()]
    python = sys.executable

    for model_name in selected_models:
        if model_name not in MODEL_STEPS:
            raise ValueError(f"Unsupported model '{model_name}'. Use: {', '.join(MODEL_STEPS.keys())}")
        for step in MODEL_STEPS[model_name]:
            run_step([python, *step, "--city", args.city], f"[{args.city}] Train {model_name}")

    print("\nTraining finished.")


if __name__ == "__main__":
    main()

