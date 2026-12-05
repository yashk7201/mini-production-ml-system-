"""
Phase 3 & 4: Decoupled Inference Engine with Artifact Registry,
Circuit Breaker & Deterministic Heuristic Fallback.
"""

from __future__ import annotations

import json
import logging
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from serving.schemas import PredictionResponse, TransactionRequest
from src.data_pipeline import FEATURE_COLUMNS
from src.train import heuristic_risk_scores

logger = logging.getLogger("inference")


class FraudScoringService:
    """
    Production inference service decoupling model artifact loading from request scoring.
    Includes a circuit breaker that fails over to a zero-dependency heuristic scorer
    if primary model inference encounters runtime failures or corrupt artifacts.
    """

    def __init__(
        self,
        artifact_path: str | Path = "artifacts/fraud_pipeline_v1.joblib",
        metadata_path: str | Path = "artifacts/model_metadata.json",
        failure_threshold: int = 5,
    ) -> None:
        self.artifact_path = Path(artifact_path)
        self.metadata_path = Path(metadata_path)
        self.failure_threshold = failure_threshold

        self.start_time = time.perf_counter()
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}
        self.model_loaded = False
        self.consecutive_failures = 0
        self.circuit_breaker_open = False

        # Operational telemetry counters
        self.total_requests = 0
        self.total_transactions_scored = 0
        self.fallback_activations = 0
        self.runtime_errors = 0
        self._recent_latencies_ms: Deque[float] = deque(maxlen=2000)

        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load serialized pipeline and metadata contract cleanly."""
        try:
            if not self.artifact_path.exists():
                raise FileNotFoundError(f"Artifact not found: {self.artifact_path}")
            self.model = joblib.load(self.artifact_path)
            if self.metadata_path.exists():
                with open(self.metadata_path) as f:
                    self.metadata = json.load(f)
            else:
                self.metadata = {
                    "model_version": "1.0.0",
                    "optimal_threshold": 0.15,
                    "review_threshold": 0.08,
                    "artifact_sha256": "unknown",
                }
            self.model_loaded = True
            self.circuit_breaker_open = False
            self.consecutive_failures = 0
            logger.info(
                "Loaded model artifact %s (version=%s, threshold=%.4f)",
                self.artifact_path.name,
                self.model_version,
                self.optimal_threshold,
            )
        except Exception as exc:
            self.model_loaded = False
            self.circuit_breaker_open = True
            self.runtime_errors += 1
            logger.error("Failed to load primary model artifact; engaging fallback mode: %s", exc)

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "heuristic_fallback_v1"))

    @property
    def optimal_threshold(self) -> float:
        return float(self.metadata.get("optimal_threshold", 0.15))

    @property
    def review_threshold(self) -> float:
        return float(self.metadata.get("review_threshold", self.optimal_threshold * 0.55))

    @property
    def artifact_sha256(self) -> str:
        return str(self.metadata.get("artifact_sha256", "unavailable"))

    def _classify_decision(self, prob: float, threshold: float, review_thresh: float):
        if prob >= threshold:
            return True, "HIGH", "BLOCK"
        if prob >= review_thresh:
            return False, "MEDIUM", "STEP_UP_3DS_REVIEW"
        return False, "LOW", "APPROVE"

    def score_dataframe(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Vectorized scoring over a pandas DataFrame (used by both API and Batch CLI)."""
        t0 = time.perf_counter()
        feature_df = df[FEATURE_COLUMNS].copy()
        fallback_used = False
        used_version = self.model_version
        threshold = self.optimal_threshold
        review_thresh = self.review_threshold

        if self.model_loaded and not self.circuit_breaker_open:
            try:
                probs = self.model.predict_proba(feature_df)[:, 1]
                probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
                if not np.all(np.isfinite(probs)):
                    raise ValueError("Model returned non-finite probability.")
                self.consecutive_failures = 0
            except Exception as exc:
                self.consecutive_failures += 1
                self.runtime_errors += 1
                logger.warning(
                    "Primary model scoring failed (%d/%d): %s. Falling back to heuristic.",
                    self.consecutive_failures,
                    self.failure_threshold,
                    exc,
                )
                if self.consecutive_failures >= self.failure_threshold:
                    self.circuit_breaker_open = True
                    logger.error("Circuit breaker OPENED after %d consecutive failures.", self.consecutive_failures)
                fallback_used = True
        else:
            fallback_used = True

        if fallback_used:
            self.fallback_activations += 1
            probs = heuristic_risk_scores(feature_df)
            used_version = "heuristic_fallback_v1"
            threshold = 0.55
            review_thresh = 0.35

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.total_requests += 1
        self.total_transactions_scored += len(feature_df)
        self._recent_latencies_ms.append(elapsed_ms)

        return {
            "probabilities": probs,
            "threshold": threshold,
            "review_threshold": review_thresh,
            "model_version": used_version,
            "fallback_used": fallback_used,
            "elapsed_ms": elapsed_ms,
        }

    def predict_single(self, req: TransactionRequest) -> PredictionResponse:
        """Score a single validated Pydantic TransactionRequest."""
        t0 = time.perf_counter()
        row = req.to_feature_dict()
        df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        res = self.score_dataframe(df)
        prob = float(res["probabilities"][0])
        is_fraud, tier, action = self._classify_decision(prob, res["threshold"], res["review_threshold"])
        total_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionResponse(
            transaction_id=req.transaction_id,
            fraud_probability=round(prob, 6),
            is_fraud_flag=is_fraud,
            risk_tier=tier,
            recommended_action=action,
            threshold_used=round(res["threshold"], 4),
            model_version=res["model_version"],
            fallback_used=res["fallback_used"],
            latency_ms=round(total_ms, 3),
        )

    def predict_batch(self, requests: List[TransactionRequest]) -> Dict[str, Any]:
        """Vectorized scoring for a micro-batch of TransactionRequest objects."""
        t0 = time.perf_counter()
        rows = [r.to_feature_dict() for r in requests]
        df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        res = self.score_dataframe(df)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(len(requests), 1)

        preds: List[PredictionResponse] = []
        for req, prob in zip(requests, res["probabilities"]):
            p = float(prob)
            is_fraud, tier, action = self._classify_decision(p, res["threshold"], res["review_threshold"])
            preds.append(
                PredictionResponse(
                    transaction_id=req.transaction_id,
                    fraud_probability=round(p, 6),
                    is_fraud_flag=is_fraud,
                    risk_tier=tier,
                    recommended_action=action,
                    threshold_used=round(res["threshold"], 4),
                    model_version=res["model_version"],
                    fallback_used=res["fallback_used"],
                    latency_ms=round(per_item_ms, 3),
                )
            )
        return {
            "count": len(preds),
            "model_version": res["model_version"],
            "fallback_used": res["fallback_used"],
            "total_latency_ms": round(total_ms, 3),
            "predictions": preds,
        }

    def health_status(self) -> Dict[str, Any]:
        return {
            "status": "healthy" if (self.model_loaded and not self.circuit_breaker_open) else "degraded",
            "model_loaded": self.model_loaded,
            "model_version": self.model_version if self.model_loaded else "heuristic_fallback_v1",
            "artifact_sha256": self.artifact_sha256,
            "circuit_breaker_open": self.circuit_breaker_open,
            "uptime_seconds": round(time.perf_counter() - self.start_time, 2),
        }

    def metrics_snapshot(self) -> Dict[str, Any]:
        lats = list(self._recent_latencies_ms)
        avg_lat = float(np.mean(lats)) if lats else 0.0
        p95_lat = float(np.percentile(lats, 95)) if lats else 0.0
        return {
            "total_requests": self.total_requests,
            "total_transactions_scored": self.total_transactions_scored,
            "fallback_activations": self.fallback_activations,
            "validation_or_runtime_errors": self.runtime_errors,
            "avg_latency_ms": round(avg_lat, 3),
            "p95_latency_ms": round(p95_lat, 3),
            "model_version": self.model_version,
        }
