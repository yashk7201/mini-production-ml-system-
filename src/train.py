"""
Offline training pipeline:
- Fits all preprocessing strictly inside sklearn Pipeline on Train split only.
- Compares 4 candidate models (Dummy Prior, Rule Heuristic, Weighted Logistic Regression,
  Weighted Random Forest, and Calibrated HistGradientBoosting Champion).
- Uses strictly chronological Train-Fit (Days 1-17) + Train-Calibration (Days 18-21)
  so only a single fast HistGBT ensemble executes at serving time (<15ms online latency),
  while keeping Validation (Days 22-28) untouched for asymmetric cost-threshold tuning.
- Exports versioned joblib artifact, SHA-256 checksum, metadata, and reference drift stats.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.data_pipeline import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    TIMESTAMP_COL,
    TX_ID_COL,
    temporal_train_val_test_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")

MODEL_VERSION = "1.0.0"
CHARGEBACK_ADMIN_FEE_USD = 25.0
FALSE_DECLINE_COST_USD = 15.0


def build_preprocessor(sparse_ohe: bool = False) -> ColumnTransformer:
    """Leak-free ColumnTransformer fitted solely on training data."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=sparse_ohe)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def expected_business_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    amounts: np.ndarray,
) -> Dict[str, float]:
    """
    Asymmetric payment fraud loss function:
      - False Negative (missed fraud): amount + $25 chargeback/dispute fee
      - False Positive (false decline): $15 customer friction + lost interchange
    """
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    tp_mask = (y_true == 1) & (y_pred == 1)

    fn_cost = float(np.sum(amounts[fn_mask] + CHARGEBACK_ADMIN_FEE_USD))
    fp_cost = float(np.sum(fp_mask) * FALSE_DECLINE_COST_USD)
    total_cost = fn_cost + fp_cost
    no_model_cost = float(np.sum(amounts[y_true == 1] + CHARGEBACK_ADMIN_FEE_USD))
    fraud_prevented_usd = float(np.sum(amounts[tp_mask] + CHARGEBACK_ADMIN_FEE_USD))
    net_savings = no_model_cost - total_cost

    return {
        "total_cost_usd": round(total_cost, 2),
        "fn_cost_usd": round(fn_cost, 2),
        "fp_cost_usd": round(fp_cost, 2),
        "no_model_baseline_cost_usd": round(no_model_cost, 2),
        "fraud_prevented_usd": round(fraud_prevented_usd, 2),
        "net_savings_usd": round(net_savings, 2),
        "cost_reduction_pct": round((net_savings / max(no_model_cost, 1.0)) * 100.0, 2),
    }


def optimize_threshold_on_val(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    val_amounts: np.ndarray,
) -> Tuple[float, Dict[str, float]]:
    """Grid-search decision threshold on Validation split ONLY to minimize business loss."""
    candidates = np.linspace(0.01, 0.90, 179)
    best_t = 0.50
    best_loss = float("inf")
    best_breakdown: Dict[str, float] = {}

    for t in candidates:
        preds = (val_probs >= t).astype(int)
        breakdown = expected_business_loss(y_val, preds, val_amounts)
        if breakdown["total_cost_usd"] < best_loss:
            best_loss = breakdown["total_cost_usd"]
            best_t = float(t)
            best_breakdown = breakdown

    return round(best_t, 4), best_breakdown


def rule_based_heuristic_scores(df: pd.DataFrame) -> np.ndarray:
    """Deterministic domain-rule baseline (also mirrors production circuit-breaker fallback)."""
    amt = df["amount"].fillna(0.0).to_numpy()
    ratio = df["amount_to_avg_ratio"].fillna(1.0).to_numpy()
    vel1h = df["tx_count_1h"].fillna(0.0).to_numpy()
    ip_risk = df["ip_risk_score"].fillna(0.25).to_numpy()
    dev_trust = df["device_trust_score"].fillna(0.75).to_numpy()
    intl = df["is_international"].fillna(0.0).to_numpy()
    cat = df["merchant_category"].fillna("retail").astype(str).to_numpy()

    score = (
        0.30 * np.clip(ip_risk, 0.0, 1.0)
        + 0.25 * (1.0 - np.clip(dev_trust, 0.0, 1.0))
        + 0.15 * np.clip(vel1h / 5.0, 0.0, 1.0)
        + 0.15 * np.clip(ratio / 8.0, 0.0, 1.0)
        + 0.08 * intl
        + 0.07 * np.isin(cat, ["crypto", "electronics", "gaming"]).astype(float)
        + 0.05 * (amt > 1500.0).astype(float)
    )
    return np.clip(score, 0.0, 1.0)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
) -> Dict:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    biz = expected_business_loss(y_true, preds, amounts)

    return {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 5),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 5),
        "alert_rate_pct": round(float(preds.mean() * 100.0), 3),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "business_impact": biz,
    }


def compute_reference_stats(train_df: pd.DataFrame, train_scores: np.ndarray) -> Dict:
    """Capture training-window empirical quantiles and category shares for drift monitoring."""
    stats: Dict = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_reference_rows": int(len(train_df)),
        "numeric_features": {},
        "categorical_features": {},
        "prediction_score": {},
    }

    for col in NUMERIC_FEATURES:
        vals = train_df[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(vals, np.linspace(0.0, 1.0, 11)))
        if len(edges) < 3:
            edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-6, 6)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(vals, bins=edges)
        proportions = (counts / max(counts.sum(), 1)).tolist()
        stats["numeric_features"][col] = {
            "mean": round(float(np.mean(vals)), 5),
            "std": round(float(np.std(vals)), 5),
            "median": round(float(np.median(vals)), 5),
            "missing_rate": round(float(train_df[col].isna().mean()), 5),
            "bin_edges": [None if np.isinf(e) else round(float(e), 6) for e in edges],
            "bin_proportions": [round(float(p), 6) for p in proportions],
        }

    for col in CATEGORICAL_FEATURES:
        vc = train_df[col].fillna("__MISSING__").astype(str).value_counts(normalize=True)
        stats["categorical_features"][col] = {
            "categories": {k: round(float(v), 6) for k, v in vc.items()},
            "missing_rate": round(float(train_df[col].isna().mean()), 5),
        }

    score_edges = np.array([-np.inf, 0.005, 0.015, 0.03, 0.06, 0.10, 0.20, 0.35, 0.55, 0.75, np.inf])
    s_counts, _ = np.histogram(train_scores, bins=score_edges)
    s_props = (s_counts / max(s_counts.sum(), 1)).tolist()
    stats["prediction_score"] = {
        "mean": round(float(np.mean(train_scores)), 5),
        "p95": round(float(np.quantile(train_scores, 0.95)), 5),
        "p99": round(float(np.quantile(train_scores, 0.99)), 5),
        "bin_edges": [None if np.isinf(e) else float(e) for e in score_edges],
        "bin_proportions": [round(float(p), 6) for p in s_props],
    }
    return stats


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    artifacts_dir = Path("artifacts")
    reports_dir = Path("reports")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv("data/transactions.csv")
    train_df, val_df, test_df, audit = temporal_train_val_test_split(df)

    X_train, y_train = train_df[ALL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df[TARGET_COL].to_numpy()

    val_amounts = val_df["amount"].to_numpy()
    test_amounts = test_df["amount"].to_numpy()

    # Chronological 80/20 split inside Train for prefit Isotonic calibration (zero val leakage, single fast model at serving)
    cal_cut = int(len(train_df) * 0.80)
    X_tr_fit, y_tr_fit = X_train.iloc[:cal_cut], y_train[:cal_cut]
    X_tr_cal, y_tr_cal = X_train.iloc[cal_cut:], y_train[cal_cut:]

    pos_rate = y_train.mean()
    logger.info(
        "Training set: %d rows | Frauds: %d (%.3f%%) | Imbalance ratio: %.1f:1",
        len(y_train), int(y_train.sum()), pos_rate * 100.0, (1.0 - pos_rate) / max(pos_rate, 1e-6),
    )

    # 1. Dummy Prior
    dummy_pipe = Pipeline([("prep", build_preprocessor()), ("clf", DummyClassifier(strategy="prior"))])
    dummy_pipe.fit(X_train, y_train)

    # 2. Weighted Logistic Regression
    lr_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=600, class_weight="balanced", C=0.8, random_state=42)),
    ])
    lr_pipe.fit(X_train, y_train)

    # 3. Weighted Random Forest
    rf_pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("clf", RandomForestClassifier(
            n_estimators=180,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )),
    ])
    rf_pipe.fit(X_train, y_train)

    # 4. Champion: Cost-Weighted HistGradientBoosting + Prefit Isotonic Calibration (single fast ensemble at serving)
    base_hgb = Pipeline([
        ("prep", build_preprocessor(sparse_ohe=False)),
        ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=200,
            max_leaf_nodes=31,
            min_samples_leaf=25,
            l2_regularization=1.5,
            class_weight="balanced",
            random_state=42,
        )),
    ])
    base_hgb.fit(X_tr_fit, y_tr_fit)
    champion_model = CalibratedClassifierCV(estimator=base_hgb, method="isotonic", cv="prefit")
    champion_model.fit(X_tr_cal, y_tr_cal)

    fitted_models = {
        "dummy_prior": dummy_pipe,
        "logistic_regression_weighted": lr_pipe,
        "random_forest_weighted": rf_pipe,
        "hist_gbt_calibrated_champion": champion_model,
    }

    results: Dict[str, Dict] = {}

    # Evaluate rule-based heuristic baseline
    h_val_probs = rule_based_heuristic_scores(val_df)
    h_test_probs = rule_based_heuristic_scores(test_df)
    h_best_t, _ = optimize_threshold_on_val(y_val, h_val_probs, val_amounts)
    results["rule_based_heuristic"] = {
        "validation": evaluate_predictions(y_val, h_val_probs, val_amounts, h_best_t),
        "test": evaluate_predictions(y_test, h_test_probs, test_amounts, h_best_t),
    }

    test_pred_frame = pd.DataFrame({
        TX_ID_COL: test_df[TX_ID_COL].to_numpy(),
        TIMESTAMP_COL: test_df[TIMESTAMP_COL].astype(str).to_numpy(),
        "amount": test_amounts,
        TARGET_COL: y_test,
        "prob_rule_heuristic": h_test_probs,
    })

    champion_threshold = 0.50
    for name, pipe in fitted_models.items():
        val_probs = pipe.predict_proba(X_val)[:, 1]
        test_probs = pipe.predict_proba(X_test)[:, 1]

        if name == "dummy_prior":
            best_t = 0.50
        else:
            best_t, _ = optimize_threshold_on_val(y_val, val_probs, val_amounts)

        val_metrics = evaluate_predictions(y_val, val_probs, val_amounts, best_t)
        test_metrics = evaluate_predictions(y_test, test_probs, test_amounts, best_t)
        results[name] = {"validation": val_metrics, "test": test_metrics}
        test_pred_frame[f"prob_{name}"] = test_probs

        logger.info(
            "Model %-30s | Val PR-AUC: %.4f | Test PR-AUC: %.4f | Test ROC-AUC: %.4f | Test Net Savings: $%.2f (%.1f%%) [t=%.4f]",
            name,
            val_metrics["pr_auc"],
            test_metrics["pr_auc"],
            test_metrics["roc_auc"],
            test_metrics["business_impact"]["net_savings_usd"],
            test_metrics["business_impact"]["cost_reduction_pct"],
            best_t,
        )
        if name == "hist_gbt_calibrated_champion":
            champion_threshold = best_t

    # Serialize champion artifact & checksum
    artifact_path = artifacts_dir / "fraud_pipeline_v1.joblib"
    joblib.dump(champion_model, artifact_path, compress=3)
    artifact_sha = sha256_file(artifact_path)

    # Save reference statistics for drift detection (use X_tr_cal or full X_train; full X_train scores)
    train_scores = champion_model.predict_proba(X_train)[:, 1]
    ref_stats = compute_reference_stats(train_df, train_scores)
    with open(artifacts_dir / "reference_stats.json", "w", encoding="utf-8") as f:
        json.dump(ref_stats, f, indent=2)

    # Risk tier thresholds anchored to validation-tuned decision threshold
    medium_threshold = round(max(0.02, champion_threshold * 0.45), 4)
    metadata = {
        "model_name": "hist_gbt_calibrated_champion",
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifact_file": str(artifact_path),
        "artifact_sha256": artifact_sha,
        "artifact_size_kb": round(artifact_path.stat().st_size / 1024.0, 2),
        "feature_schema": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "all_ordered": ALL_FEATURES,
        },
        "decision_policy": {
            "high_risk_threshold": champion_threshold,
            "medium_risk_threshold": medium_threshold,
            "actions": {
                "LOW": "APPROVE",
                "MEDIUM": "STEP_UP_3DS",
                "HIGH": "BLOCK_AND_REVIEW",
            },
            "cost_assumptions": {
                "false_negative_usd": "transaction_amount + 25.00",
                "false_positive_usd": FALSE_DECLINE_COST_USD,
            },
        },
        "leakage_audit": audit,
        "champion_test_metrics": results["hist_gbt_calibrated_champion"]["test"],
    }
    with open(artifacts_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(reports_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    test_pred_frame.to_csv(reports_dir / "test_predictions.csv", index=False)
    logger.info(
        "Saved serialized champion pipeline to %s (%.1f KB, sha256=%s...)",
        artifact_path,
        metadata["artifact_size_kb"],
        artifact_sha[:12],
    )


if __name__ == "__main__":
    main()
