"""
Leak-free synthetic transaction data generator, temporal splitter, and leakage auditor.

Dataset timeline (exact 7-day multiples to avoid day-of-week sampling bias):
- Days  1-21 (3 full weeks): Train split   (~36,000 rows)
- Days 22-28 (1 full week):  Val split     (~12,000 rows)
- Days 29-35 (1 full week):  Test split    (~12,000 rows)
- Days 36-42 (1 full week):  Production drift batch (6,000 rows)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("data_pipeline")

NUMERIC_FEATURES: List[str] = [
    "amount",
    "amount_to_avg_ratio",
    "tx_count_1h",
    "tx_count_24h",
    "account_age_days",
    "distance_from_home_km",
    "ip_risk_score",
    "device_trust_score",
    "hour_of_day",
    "day_of_week",
    "is_international",
]

CATEGORICAL_FEATURES: List[str] = [
    "merchant_category",
    "entry_mode",
    "currency",
]

ALL_FEATURES: List[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "is_fraud"
TIMESTAMP_COL = "event_timestamp"
TX_ID_COL = "transaction_id"

TRAIN_END_DAY = 21  # Days 0..20.999 (3 full weeks)
VAL_END_DAY = 28    # Days 21..27.999 (1 full week)
TOTAL_DAYS = 35     # Days 28..34.999 (1 full week)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_transactions(
    n_rows: int = 60_000,
    start_date: str = "2026-01-01",
    duration_days: int = TOTAL_DAYS,
    seed: int = 42,
    drift_mode: bool = False,
) -> pd.DataFrame:
    """
    Generate realistic payment transactions with strong nonlinear fraud patterns,
    controlled missingness, and optional covariate + concept shift for Week-6 simulation.
    """
    rng = np.random.default_rng(seed)

    base_ts = pd.Timestamp(start_date, tz="UTC")
    # Uniformly distributed across exact full weeks
    offsets_sec = np.sort(rng.uniform(0, duration_days * 86_400, size=n_rows))
    timestamps = base_ts + pd.to_timedelta(offsets_sec, unit="s")

    hour_of_day = timestamps.hour.to_numpy(dtype=np.int32)
    day_of_week = timestamps.dayofweek.to_numpy(dtype=np.int32)

    merchant_cats = ["grocery", "retail", "electronics", "travel", "crypto", "gaming", "utilities"]
    entry_modes = ["chip", "contactless", "online_card", "wallet", "manual_keyed"]
    currencies = ["USD", "EUR", "GBP", "INR", "CAD"]

    if not drift_mode:
        cat_probs = [0.26, 0.24, 0.16, 0.12, 0.04, 0.10, 0.08]
        mode_probs = [0.28, 0.25, 0.30, 0.12, 0.05]
        curr_probs = [0.62, 0.16, 0.09, 0.08, 0.05]
        amt_mu, amt_sigma = 4.15, 1.05
        intl_rate = 0.14
        ip_alpha, ip_beta = 1.6, 7.2
        vel_1h_lam, vel_24h_lam = 0.65, 2.5
        dist_scale = 22.0
    else:
        # Simulated Week-6 production drift (fraud wave + cross-border crypto/gaming surge)
        cat_probs = [0.14, 0.16, 0.22, 0.14, 0.14, 0.14, 0.06]
        mode_probs = [0.16, 0.18, 0.42, 0.13, 0.11]
        curr_probs = [0.46, 0.20, 0.12, 0.14, 0.08]
        amt_mu, amt_sigma = 4.68, 1.20
        intl_rate = 0.30
        ip_alpha, ip_beta = 2.6, 5.2
        vel_1h_lam, vel_24h_lam = 1.35, 4.8
        dist_scale = 52.0

    merchant_category = rng.choice(merchant_cats, size=n_rows, p=cat_probs)
    entry_mode = rng.choice(entry_modes, size=n_rows, p=mode_probs)
    currency = rng.choice(currencies, size=n_rows, p=curr_probs)

    # Inject 3.5% unseen merchant categories in production drift batch to test OHE resilience
    if drift_mode:
        unseen_mask = rng.random(n_rows) < 0.035
        merchant_category = np.where(unseen_mask, "luxury_p2p_new", merchant_category)

    amount = np.round(np.clip(rng.lognormal(amt_mu, amt_sigma, size=n_rows), 1.0, 25_000.0), 2)
    account_age_days = np.round(np.clip(rng.gamma(shape=2.2, scale=180.0, size=n_rows), 1.0, 3650.0), 1)
    customer_avg_amt = np.clip(rng.lognormal(3.95, 0.72, size=n_rows), 5.0, 4000.0)
    amount_to_avg_ratio = np.round(np.clip(amount / customer_avg_amt, 0.05, 40.0), 3)

    tx_count_1h = rng.poisson(vel_1h_lam, size=n_rows)
    tx_count_24h = tx_count_1h + rng.poisson(vel_24h_lam, size=n_rows)

    is_international = (rng.random(n_rows) < intl_rate).astype(np.int32)
    distance_from_home_km = np.round(
        np.clip(rng.exponential(dist_scale, size=n_rows) * (1.0 + 4.5 * is_international), 0.0, 18_000.0),
        2,
    )
    ip_risk_score = np.round(rng.beta(ip_alpha, ip_beta, size=n_rows), 4)
    device_trust_score = np.round(rng.beta(5.2, 1.7, size=n_rows), 4)

    # Rich nonlinear ground-truth fraud log-odds (realistic ~1.9% base prevalence)
    high_risk_cat = np.isin(merchant_category, ["crypto", "electronics", "gaming", "luxury_p2p_new"]).astype(float)
    high_risk_mode = np.isin(entry_mode, ["online_card", "manual_keyed"]).astype(float)
    late_night = ((hour_of_day <= 5) | (hour_of_day >= 23)).astype(float)

    # Strong tree-capturable nonlinear interactions (e.g., high IP risk + low device trust + high ratio)
    combo_takeover = ((ip_risk_score > 0.55) & (device_trust_score < 0.45)).astype(float)
    combo_velocity_spike = ((tx_count_1h >= 3) & (amount_to_avg_ratio > 3.5)).astype(float)
    combo_new_acct_high_amt = ((account_age_days < 35) & (amount > 450.0) & (high_risk_cat > 0)).astype(float)
    combo_geo_anomaly = ((distance_from_home_km > 400.0) & (high_risk_mode > 0) & (ip_risk_score > 0.40)).astype(float)

    logit = (
        -7.35
        + 0.48 * np.log1p(amount)
        + 0.42 * np.log1p(amount_to_avg_ratio)
        + 0.48 * np.minimum(tx_count_1h, 8)
        + 0.08 * np.minimum(tx_count_24h, 25)
        - 0.0038 * np.minimum(account_age_days, 700)
        + 0.30 * np.log1p(distance_from_home_km / 100.0)
        + 3.10 * ip_risk_score
        - 2.65 * device_trust_score
        + 0.85 * is_international
        + 0.90 * high_risk_cat
        + 0.85 * high_risk_mode
        + 0.55 * late_night
        + 2.45 * combo_takeover
        + 2.15 * combo_velocity_spike
        + 2.10 * combo_new_acct_high_amt
        + 1.65 * combo_geo_anomaly
    )
    if drift_mode:
        # Mild concept shift: crypto/new-account attacks intensify in Week 6
        logit += 0.65 * (merchant_category == "crypto").astype(float) + 0.50 * combo_new_acct_high_amt

    fraud_prob = _sigmoid(logit)
    is_fraud = (rng.random(n_rows) < fraud_prob).astype(np.int32)

    # Inject realistic production missing telemetry (~2.0% missing ip_risk / device_trust / distance)
    ip_risk_obs = ip_risk_score.astype(float)
    device_trust_obs = device_trust_score.astype(float)
    dist_obs = distance_from_home_km.astype(float)
    ip_risk_obs[rng.random(n_rows) < 0.02] = np.nan
    device_trust_obs[rng.random(n_rows) < 0.025] = np.nan
    dist_obs[rng.random(n_rows) < 0.015] = np.nan

    prefix = "TXD" if drift_mode else "TXN"
    tx_ids = [f"{prefix}-{i:07d}" for i in range(1, n_rows + 1)]

    df = pd.DataFrame(
        {
            TX_ID_COL: tx_ids,
            TIMESTAMP_COL: timestamps,
            "amount": amount,
            "amount_to_avg_ratio": amount_to_avg_ratio,
            "tx_count_1h": tx_count_1h,
            "tx_count_24h": tx_count_24h,
            "account_age_days": account_age_days,
            "distance_from_home_km": dist_obs,
            "ip_risk_score": ip_risk_obs,
            "device_trust_score": device_trust_obs,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "is_international": is_international,
            "merchant_category": merchant_category,
            "entry_mode": entry_mode,
            "currency": currency,
            TARGET_COL: is_fraud,
        }
    )
    return df


def temporal_train_val_test_split(
    df: pd.DataFrame,
    train_end_day: int = TRAIN_END_DAY,
    val_end_day: int = VAL_END_DAY,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Strictly split chronologically so max(train_ts) < min(val_ts) <= max(val_ts) < min(test_ts).
    """
    work = df.copy()
    work[TIMESTAMP_COL] = pd.to_datetime(work[TIMESTAMP_COL], utc=True)
    work = work.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    t0 = work[TIMESTAMP_COL].min().floor("D")
    train_cutoff = t0 + pd.Timedelta(days=train_end_day)
    val_cutoff = t0 + pd.Timedelta(days=val_end_day)

    train_df = work[work[TIMESTAMP_COL] < train_cutoff].copy()
    val_df = work[(work[TIMESTAMP_COL] >= train_cutoff) & (work[TIMESTAMP_COL] < val_cutoff)].copy()
    test_df = work[work[TIMESTAMP_COL] >= val_cutoff].copy()

    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0, "Empty split detected"
    assert train_df[TIMESTAMP_COL].max() < val_df[TIMESTAMP_COL].min(), "Temporal leakage: train overlaps val"
    assert val_df[TIMESTAMP_COL].max() < test_df[TIMESTAMP_COL].min(), "Temporal leakage: val overlaps test"

    train_ids = set(train_df[TX_ID_COL])
    val_ids = set(val_df[TX_ID_COL])
    test_ids = set(test_df[TX_ID_COL])
    assert train_ids.isdisjoint(val_ids), "ID leakage between train and val"
    assert train_ids.isdisjoint(test_ids), "ID leakage between train and test"
    assert val_ids.isdisjoint(test_ids), "ID leakage between val and test"

    forbidden_cols = {"chargeback_flag", "post_auth_review_outcome", "settlement_status"}
    assert forbidden_cols.isdisjoint(set(ALL_FEATURES)), "Post-outcome feature present in feature list"

    audit = {
        "temporal_ordering_verified": True,
        "id_disjointness_verified": True,
        "post_outcome_features_absent": True,
        "train_cutoff_utc": train_cutoff.isoformat(),
        "val_cutoff_utc": val_cutoff.isoformat(),
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "fraud_count": int(train_df[TARGET_COL].sum()),
                "fraud_rate_pct": round(float(train_df[TARGET_COL].mean() * 100.0), 4),
                "start": str(train_df[TIMESTAMP_COL].min()),
                "end": str(train_df[TIMESTAMP_COL].max()),
            },
            "val": {
                "rows": int(len(val_df)),
                "fraud_count": int(val_df[TARGET_COL].sum()),
                "fraud_rate_pct": round(float(val_df[TARGET_COL].mean() * 100.0), 4),
                "start": str(val_df[TIMESTAMP_COL].min()),
                "end": str(val_df[TIMESTAMP_COL].max()),
            },
            "test": {
                "rows": int(len(test_df)),
                "fraud_count": int(test_df[TARGET_COL].sum()),
                "fraud_rate_pct": round(float(test_df[TARGET_COL].mean() * 100.0), 4),
                "start": str(test_df[TIMESTAMP_COL].min()),
                "end": str(test_df[TIMESTAMP_COL].max()),
            },
        },
    }
    return train_df, val_df, test_df, audit


def main() -> None:
    data_dir = Path("data")
    reports_dir = Path("reports")
    data_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating deterministic 35-day temporal transaction dataset (60,000 rows)...")
    df = generate_transactions(n_rows=60_000, start_date="2026-01-01", duration_days=TOTAL_DAYS, seed=42, drift_mode=False)
    df.to_csv(data_dir / "transactions.csv", index=False)

    logger.info("Generating simulated Week-6 production drift batch (6,000 rows)...")
    drift_df = generate_transactions(
        n_rows=6_000,
        start_date="2026-02-05",
        duration_days=7,
        seed=999,
        drift_mode=True,
    )
    drift_df.to_csv(data_dir / "production_drift_batch.csv", index=False)

    _, _, _, audit = temporal_train_val_test_split(df)
    with open(reports_dir / "leakage_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    logger.info("Leakage audit PASSED. Split summary:\n%s", json.dumps(audit["splits"], indent=2))


if __name__ == "__main__":
    main()
