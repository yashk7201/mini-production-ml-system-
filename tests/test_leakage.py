import unittest
from src.data_pipeline import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    generate_transactions_dataset,
    run_leakage_audit,
    temporal_train_val_test_split,
)
import pandas as pd


class TestLeakagePrevention(unittest.TestCase):
    def test_temporal_split_zero_overlap(self):
        df = generate_transactions_dataset(n_rows=3000, n_days=30, seed=7)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        train_df, val_df, test_df = temporal_train_val_test_split(df, train_days=20, val_days=5)
        audit = run_leakage_audit(train_df, val_df, test_df)
        self.assertTrue(audit["temporal_ordering_passed"])
        self.assertTrue(audit["disjoint_ids_passed"])
        self.assertNotIn(TARGET_COLUMN, FEATURE_COLUMNS)
        self.assertLess(train_df["timestamp"].max(), val_df["timestamp"].min())
        self.assertLess(val_df["timestamp"].max(), test_df["timestamp"].min())


if __name__ == "__main__":
    unittest.main()
