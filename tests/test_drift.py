import json
import unittest
import pandas as pd
from src.data_pipeline import load_dataset
from src.monitoring import evaluate_batch_drift


class TestDriftMonitoring(unittest.TestCase):
    def test_detects_production_drift_vs_stable_holdout(self):
        with open("artifacts/reference_stats.json") as f:
            ref = json.load(f)
        df = load_dataset("data/transactions.csv")
        t_min = df["timestamp"].min()
        test_df = df[df["timestamp"] >= t_min + pd.Timedelta(days=25)].copy()
        drift_df = load_dataset("data/production_drift_batch.csv")

        stable_rep = evaluate_batch_drift(test_df, ref, batch_name="test_stable")
        drifted_rep = evaluate_batch_drift(drift_df, ref, batch_name="prod_drifted")

        self.assertEqual(stable_rep["overall_status"], "GREEN_HEALTHY")
        self.assertIn(drifted_rep["overall_status"], ["AMBER_INVESTIGATE", "RED_RETRAIN_REQUIRED"])
        self.assertGreater(len(drifted_rep["alerts"]), 0)


if __name__ == "__main__":
    unittest.main()
