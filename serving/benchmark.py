"""
Phase 4: Empirical Latency (p50/p95/p99), Concurrency & Batch Throughput Profiler.

Profiles:
1. Online Single-Request Inference Path (JSON -> Pydantic v2 Validation -> Pipeline Inference -> JSON)
2. Multi-Threaded Concurrent Load Simulation (1, 4, 8 workers)
3. Vectorized Batch Scoring Throughput (1,000 / 5,000 / 10,000 records/sec)
4. Fallback Heuristic Engine Latency (p50/p95/p99)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import platform
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from serving.inference import FraudScoringService
from serving.schemas import TransactionRequest
from src.data_pipeline import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("benchmark")


def _row_to_json_str(row: pd.Series) -> str:
    payload = {
        "transaction_id": str(row["transaction_id"]),
        "timestamp": pd.Timestamp(row["timestamp"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "amount": float(row["amount"]),
        "currency": str(row["currency"]),
        "merchant_category": None if pd.isna(row["merchant_category"]) else str(row["merchant_category"]),
        "entry_mode": str(row["entry_mode"]),
        "card_type": str(row["card_type"]),
        "is_international": int(row["is_international"]),
        "customer_age_days": float(row["customer_age_days"]),
        "tx_count_1h": int(row["tx_count_1h"]),
        "tx_count_24h": int(row["tx_count_24h"]),
        "avg_amount_30d": float(row["avg_amount_30d"]),
        "amount_to_avg_ratio": float(row["amount_to_avg_ratio"]),
        "distance_from_home_km": None if pd.isna(row["distance_from_home_km"]) else float(row["distance_from_home_km"]),
        "device_trust_score": None if pd.isna(row["device_trust_score"]) else float(row["device_trust_score"]),
        "ip_risk_score": float(row["ip_risk_score"]),
        "hour_of_day": int(row["hour_of_day"]),
        "day_of_week": int(row["day_of_week"]),
    }
    return json.dumps(payload)


def _summarize_latencies(latencies_ms: List[float], total_wall_sec: float) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n_requests": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p90_ms": round(float(np.percentile(arr, 90)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "throughput_rps": round(float(len(arr) / max(total_wall_sec, 1e-6)), 2),
    }


def run_benchmark(
    data_path: str = "data/transactions.csv",
    n_online_requests: int = 500,
    output_path: str = "reports/benchmark_results.json",
) -> Dict[str, Any]:
    df = load_dataset(data_path)
    t_min = df["timestamp"].min()
    test_df = df[df["timestamp"] >= t_min + pd.Timedelta(days=25)].reset_index(drop=True)

    service = FraudScoringService()

    # Prepare raw JSON payloads mimicking live HTTP request bodies
    sample_rows = test_df.iloc[:n_online_requests]
    json_payloads = [_row_to_json_str(row) for _, row in sample_rows.iterrows()]

    # Warmup (20 requests to prime caches & allocator)
    for raw in json_payloads[:20]:
        req = TransactionRequest.model_validate_json(raw)
        _ = service.predict_single(req).model_dump_json()

    # 1. Sequential Online Single-Request Latency Profiling (Full End-to-End Serialization + Inference)
    seq_latencies: List[float] = []
    t0_wall = time.perf_counter()
    for raw in json_payloads:
        t0 = time.perf_counter()
        req = TransactionRequest.model_validate_json(raw)
        resp = service.predict_single(req)
        _ = resp.model_dump_json()
        seq_latencies.append((time.perf_counter() - t0) * 1000.0)
    seq_wall = time.perf_counter() - t0_wall
    online_seq_stats = _summarize_latencies(seq_latencies, seq_wall)
    logger.info("Sequential Online Profile: %s", online_seq_stats)

    # 2. Concurrent Load Profiling (1, 4, 8 threads)
    concurrency_results: Dict[str, Any] = {}
    for workers in [1, 4, 8]:
        subset = json_payloads[:200]
        def _score_one(raw_body: str) -> float:
            ts = time.perf_counter()
            req = TransactionRequest.model_validate_json(raw_body)
            _ = service.predict_single(req).model_dump_json()
            return (time.perf_counter() - ts) * 1000.0

        tw0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            lats = list(ex.map(_score_one, subset))
        tw_sec = time.perf_counter() - tw0
        concurrency_results[f"{workers}_workers"] = _summarize_latencies(lats, tw_sec)
        logger.info("Concurrency (%d workers): %s", workers, concurrency_results[f"{workers}_workers"])

    # 3. Vectorized Batch Throughput Profiling
    batch_results: Dict[str, Any] = {}
    for batch_sz in [100, 1000, 5000, len(test_df)]:
        chunk = test_df.iloc[:batch_sz].copy()
        runs = 5
        elapsed_list = []
        for _ in range(runs):
            tb0 = time.perf_counter()
            _ = service.score_dataframe(chunk)
            elapsed_list.append(time.perf_counter() - tb0)
        med_sec = float(np.median(elapsed_list))
        batch_results[f"batch_{batch_sz}"] = {
            "batch_size": int(batch_sz),
            "median_wall_ms": round(med_sec * 1000.0, 2),
            "ms_per_record": round((med_sec * 1000.0) / batch_sz, 4),
            "records_per_sec": round(batch_sz / max(med_sec, 1e-6), 1),
        }
        logger.info("Batch Size %d: %s", batch_sz, batch_results[f"batch_{batch_sz}"])

    # 4. Fallback Heuristic Scorer Latency Profile
    fallback_service = FraudScoringService(artifact_path="artifacts/nonexistent_trigger_fallback.joblib")
    fb_latencies: List[float] = []
    tf_wall0 = time.perf_counter()
    for raw in json_payloads[:200]:
        t0 = time.perf_counter()
        req = TransactionRequest.model_validate_json(raw)
        _ = fallback_service.predict_single(req).model_dump_json()
        fb_latencies.append((time.perf_counter() - t0) * 1000.0)
    fb_wall = time.perf_counter() - tf_wall0
    fallback_stats = _summarize_latencies(fb_latencies, fb_wall)
    logger.info("Fallback Heuristic Profile: %s", fallback_stats)

    results = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "sla_target_p99_ms": 50.0,
        },
        "online_single_request": online_seq_stats,
        "online_single_request_latencies_ms": [round(x, 3) for x in seq_latencies],
        "concurrent_load": concurrency_results,
        "batch_throughput": batch_results,
        "fallback_single_request": fallback_stats,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile online latency and batch throughput.")
    parser.add_argument("--data-path", default="data/transactions.csv")
    parser.add_argument("--n-requests", type=int, default=500)
    parser.add_argument("--output", default="reports/benchmark_results.json")
    args = parser.parse_args()
    run_benchmark(args.data_path, args.n_requests, args.output)


if __name__ == "__main__":
    main()
