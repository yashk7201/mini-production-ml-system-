"""
Phase 3: Strict Pydantic v2 Input/Output API Contracts for Real-Time Fraud Scoring.

Enforces finite bounds, domain invariants, and explicit nullable telemetry fields
so malformed payloads are rejected cleanly with HTTP 422 before hitting the model.
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(..., min_length=3, max_length=64, examples=["TX_0000001"])
    timestamp: datetime = Field(..., examples=["2026-02-01T14:22:10Z"])
    amount: float = Field(..., gt=0.0, le=1_000_000.0, description="Transaction amount (>0)")
    currency: Literal["USD", "EUR", "GBP", "INR", "CAD"] = Field(default="USD")
    merchant_category: Optional[str] = Field(default=None, max_length=64, examples=["ELECTRONICS"])
    entry_mode: Literal["CHIP", "CONTACTLESS", "ECOMMERCE", "MAGSTRIPE"] = Field(...)
    card_type: Literal["DEBIT", "CREDIT", "PREPAID"] = Field(...)
    is_international: Literal[0, 1] = Field(...)
    customer_age_days: float = Field(..., ge=0.0, le=36500.0)
    tx_count_1h: int = Field(..., ge=0, le=1000)
    tx_count_24h: int = Field(..., ge=0, le=10000)
    avg_amount_30d: float = Field(..., gt=0.0, le=1_000_000.0)
    amount_to_avg_ratio: Optional[float] = Field(default=None, ge=0.0, le=10000.0)
    distance_from_home_km: Optional[float] = Field(default=None, ge=0.0, le=50000.0)
    device_trust_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ip_risk_score: float = Field(..., ge=0.0, le=1.0)
    hour_of_day: Optional[int] = Field(default=None, ge=0, le=23)
    day_of_week: Optional[int] = Field(default=None, ge=0, le=6)

    @field_validator(
        "amount",
        "customer_age_days",
        "avg_amount_30d",
        "amount_to_avg_ratio",
        "distance_from_home_km",
        "device_trust_score",
        "ip_risk_score",
    )
    @classmethod
    def check_finite(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(v):
            raise ValueError("Numeric value must be finite (no NaN or Inf).")
        return v

    def to_feature_dict(self) -> dict:
        """Convert validated payload to model feature dict, auto-deriving safe fields."""
        ratio = (
            self.amount_to_avg_ratio
            if self.amount_to_avg_ratio is not None
            else round(self.amount / max(self.avg_amount_30d, 1.0), 4)
        )
        hour = self.hour_of_day if self.hour_of_day is not None else self.timestamp.hour
        dow = self.day_of_week if self.day_of_week is not None else self.timestamp.weekday()
        return {
            "amount": self.amount,
            "customer_age_days": self.customer_age_days,
            "tx_count_1h": self.tx_count_1h,
            "tx_count_24h": max(self.tx_count_24h, self.tx_count_1h),
            "avg_amount_30d": self.avg_amount_30d,
            "amount_to_avg_ratio": ratio,
            "distance_from_home_km": self.distance_from_home_km,
            "device_trust_score": self.device_trust_score,
            "ip_risk_score": self.ip_risk_score,
            "hour_of_day": hour,
            "day_of_week": dow,
            "is_international": self.is_international,
            "merchant_category": self.merchant_category,
            "entry_mode": self.entry_mode,
            "card_type": self.card_type,
            "currency": self.currency,
        }


class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud_flag: bool
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: Literal["APPROVE", "STEP_UP_3DS_REVIEW", "BLOCK"]
    threshold_used: float
    model_version: str
    fallback_used: bool = False
    latency_ms: float


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: List[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    count: int
    model_version: str
    fallback_used: bool
    total_latency_ms: float
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_version: str
    artifact_sha256: str
    circuit_breaker_open: bool
    uptime_seconds: float


class MetricsResponse(BaseModel):
    total_requests: int
    total_transactions_scored: int
    fallback_activations: int
    validation_or_runtime_errors: int
    avg_latency_ms: float
    p95_latency_ms: float
    model_version: str
