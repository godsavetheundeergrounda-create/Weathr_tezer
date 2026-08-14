import unittest
from pathlib import Path


class PipelineLayoutTests(unittest.TestCase):
    def test_required_pipeline_files_exist(self) -> None:
        root = Path(__file__).resolve().parents[1]
        required = [
            root / "services" / "external" / "ingest_weather.py",
            root / "pipeline" / "run_pipeline.py",
            root / "pipeline" / "compare_models.py",
            root / "pipeline" / "feature_pipeline.py",
            root / "pipeline" / "train_tabular.py",
            root / "pipeline" / "train_ets_select.py",
            root / "pipeline" / "train_lstm_multihorizon.py",
        ]
        for path in required:
            self.assertTrue(path.exists(), f"Missing required file: {path}")


if __name__ == "__main__":
    unittest.main()
