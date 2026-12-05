"""
Phase 3: Production FastAPI REST Inference Service for Real-Time Fraud Detection.

Endpoints:
- GET  /health         : Liveness & readiness probe with model SHA-256 and circuit-breaker state
- POST /predict        : Real-time single transaction scoring with Pydantic v2 validation
- POST /predict/batch  : Vectorized micro-batch scoring (up to 1,000 transactions)
- GET  /metrics        : Operational telemetry snapshot (latency, counts, fallback triggers)

Run locally:
    uvicorn serving.app:app --host 0.0.0.0 --port 8000 --workers 2
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from serving.inference import FraudScoringService
from serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    MetricsResponse,
    PredictionResponse,
    TransactionRequest,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("api")

scoring_service: FraudScoringService | None = None


def get_service() -> FraudScoringService:
    global scoring_service
    if scoring_service is None:
        artifact = os.getenv("MODEL_ARTIFACT_PATH", "artifacts/fraud_pipeline_v1.joblib")
        metadata = os.getenv("MODEL_METADATA_PATH", "artifacts/model_metadata.json")
        scoring_service = FraudScoringService(artifact_path=artifact, metadata_path=metadata)
    return scoring_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    logger.info("Fraud Detection API startup complete.")
    yield
    logger.info("Fraud Detection API shutdown.")


app = FastAPI(
    title="Real-Time Financial Fraud Detection API",
    description=(
        "Production-grade ML inference service with leak-free serialized preprocessing, "
        "Pydantic v2 contract validation, cost-optimized thresholding, and heuristic circuit-breaker fallback."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response: Response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.3f}"
    return response


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
def health() -> HealthResponse:
    return HealthResponse(**get_service().health_status())


@app.get("/metrics", response_model=MetricsResponse, tags=["Operations"])
def metrics() -> MetricsResponse:
    return MetricsResponse(**get_service().metrics_snapshot())


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(payload: TransactionRequest) -> PredictionResponse:
    return get_service().predict_single(payload)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
    result = get_service().predict_batch(payload.transactions)
    return BatchPredictionResponse(**result)


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled inference error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal inference error", "detail": str(exc)},
    )
