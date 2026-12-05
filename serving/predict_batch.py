"""
Phase 3: Production Batch Scoring CLI (Vectorized Inference).

Accepts unseen transaction CSV files, runs chunked vectorized inference using
the decoupled FraudScoringService, preserves transaction IDs, and logs throughput.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from serving.inference import FraudScoringService
from src.data_pipeline import FEATURE_COLUMNS, ID_COLUMN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("predict_batch")


def run_batch_scoring(
    input_csv: str | Path,
    output_csv: str | Path,
    artifact_path: str | Path = "artifacts/fraud_pipeline_v1.joblib",
    metadata_path: str | Path = "artifacts/model_metadata.json",
    chunk_size: int = 5000,
) -> dict:
    service = FraudScoringService(artifact_path=artifact_path, metadata_path=metadata_path)
    t_start = time.perf_counter()

    df = pd.read_csv(input_csv)
    if len(df) == 0:
        logger.warning("Input CSV %s is empty; writing empty output file.", input_csv)
        pd.DataFrame(
            columns=[ID_COLUMN, "fraud_probability", "is_fraud_flag", "risk_tier", "recommended_action", "model_version"]
        ).to_csv(output_csv, index=False)
        return {"rows_processed": 0, "elapsed_sec": 0.0, "records_per_sec": 0.0}

    # Ensure derived features exist if omitted in raw input
    if "amount_to_avg_ratio" not in df.columns:
        df["amount_to_avg_ratio"] = df["amount"] / np.maximum(df["avg_amount_30d"].fillna(1.0), 1.0)
    if "timestamp" in df.columns and ("hour_of_day" not in df.columns or "day_of_week" not in df.columns):
        ts = pd.to_datetime(df["timestamp"], utc=True)
        df["hour_of_day"] = ts.dt.hour
        df["day_of_week"] = ts.dt.dayofweek

    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Input file missing required feature columns: {missing_cols}")

    output_chunks = []
    for start_idx in range(0, len(df), chunk_size):
        chunk = df.iloc[start_idx : start_idx + chunk_size]
        res = service.score_dataframe(chunk)
        probs = res["probabilities"]
        thresh = res["threshold"]
        rev_thresh = res["review_threshold"]

        is_fraud = probs >= thresh
        risk_tier = np.where(probs >= thresh, "HIGH", np.where(probs >= rev_thresh, "MEDIUM", "LOW"))
        action = np.where(probs >= thresh, "BLOCK", np.where(probs >= rev_thresh, "STEP_UP_3DS_REVIEW", "APPROVE"))

        out_df = pd.DataFrame(
            {
                ID_COLUMN: chunk[ID_COLUMN].values if ID_COLUMN in chunk.columns else np.arange(start_idx, start_idx + len(chunk)),
                "fraud_probability": np.round(probs, 6),
                "is_fraud_flag": is_fraud,
                "risk_tier": risk_tier,
                "recommended_action": action,
                "model_version": res["model_version"],
                "fallback_used": res["fallback_used"],
            }
        )
        output_chunks.append(out_df)

    final_df = pd.concat(output_chunks, ignore_index=True)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_csv, index=False)

    elapsed_sec = time.perf_counter() - t_start
    throughput = len(final_df) / max(elapsed_sec, 1e-6)
    summary = {
        "rows_processed": int(len(final_df)),
        "flagged_high_risk": int(final_df["is_fraud_flag"].sum()),
        "flag_rate_pct": round(float(final_df["is_fraud_flag"].mean() * 100.0), 3),
        "elapsed_sec": round(elapsed_sec, 4),
        "records_per_sec": round(throughput, 1),
    }
    logger.info(
        "Batch scoring complete: %d rows in %.3fs (%.1f records/sec) | High-risk flagged: %d (%.2f%%)",
        summary["rows_processed"],
        summary["elapsed_sec"],
        summary["records_per_sec"],
        summary["flagged_high_risk"],
        summary["flag_rate_pct"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vectorized batch fraud scoring CLI.")
    parser.add_argument("--input", required=True, help="Path to unseen transaction CSV.")
    parser.add_argument("--output", required=True, help="Path to write prediction CSV.")
    parser.add_argument("--artifact", default="artifacts/fraud_pipeline_v1.joblib")
    parser.add_argument("--metadata", default="artifacts/model_metadata.json")
    parser.add_argument("--chunk-size", type=int, default=5000)
    args = parser.parse_args()

    run_batch_scoring(args.input, args.output, args.artifact, args.metadata, args.chunk_size)


if __name__ == "__main__":
    main()
