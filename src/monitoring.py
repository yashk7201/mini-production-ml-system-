"""
Phase 4: Operational Data & Prediction Drift Monitoring Engine.

Implements:
- Population Stability Index (PSI) for numeric features & prediction scores
- Two-Sample Kolmogorov-Smirnov (KS) test for continuous feature shifts
- Chi-Square Goodness-of-Fit & Unseen Category Rate for categoricals
- Automated Green / Amber / Red operational alerting thresholds
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chisquare, ks_2samp

from src.data_pipeline import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("monitoring")

PSI_AMBER_THRESHOLD = 0.10
PSI_RED_THRESHOLD = 0.25
KS_ALPHA = 0.01
MISSING_RATE_DELTA_ALERT = 0.015
UNSEEN_CAT_RATE_ALERT = 0.01


def compute_psi(
    expected_props: np.ndarray,
    actual_values: np.ndarray,
    bin_edges: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index using fixed reference bin edges."""
    edges = np.array(bin_edges, dtype=float).copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    actual_counts, _ = np.histogram(actual_values, bins=edges)
    actual_props = actual_counts / max(actual_counts.sum(), 1)

    exp_p = np.clip(np.array(expected_props, dtype=float), eps, 1.0)
    act_p = np.clip(actual_props, eps, 1.0)
    psi = float(np.sum((act_p - exp_p) * np.log(act_p / exp_p)))
    return round(psi, 5)


def classify_psi_status(psi: float) -> str:
    if psi >= PSI_RED_THRESHOLD:
        return "RED_CRITICAL_DRIFT"
    if psi >= PSI_AMBER_THRESHOLD:
        return "AMBER_MODERATE_DRIFT"
    return "GREEN_STABLE"


def evaluate_batch_drift(
    current_df: pd.DataFrame,
    reference_stats: Dict[str, Any],
    model: Any = None,
    batch_name: str = "production_batch",
) -> Dict[str, Any]:
    """Run comprehensive covariate, data-quality, and score-distribution drift checks."""
    report: Dict[str, Any] = {
        "batch_name": batch_name,
        "n_rows": int(len(current_df)),
        "numeric_drift": {},
        "categorical_drift": {},
        "score_drift": {},
        "alerts": [],
    }

    for col in NUMERIC_FEATURES:
        ref_col = reference_stats["numeric_features"][col]
        cur_vals = current_df[col].dropna().to_numpy(dtype=float)
        psi = compute_psi(ref_col["bin_proportions"], cur_vals, ref_col["bin_edges"])
        ks_stat, ks_pval = ks_2samp(ref_col["sample_values"], cur_vals)
        cur_miss = float(current_df[col].isna().mean())
        miss_delta = cur_miss - float(ref_col["missing_rate"])
        status = classify_psi_status(psi)

        report["numeric_drift"][col] = {
            "psi": psi,
            "status": status,
            "ks_statistic": round(float(ks_stat), 4),
            "ks_pvalue": float(f"{ks_pval:.3e}"),
            "ref_mean": ref_col["mean"],
            "cur_mean": round(float(np.mean(cur_vals)), 4),
            "ref_missing_rate": ref_col["missing_rate"],
            "cur_missing_rate": round(cur_miss, 5),
            "missing_rate_delta": round(miss_delta, 5),
        }

        if status != "GREEN_STABLE":
            report["alerts"].append(
                f"[{status}] Numeric feature '{col}' PSI={psi:.4f} (KS={ks_stat:.3f}, p={ks_pval:.2e})"
            )
        if miss_delta >= MISSING_RATE_DELTA_ALERT:
            report["alerts"].append(
                f"[AMBER_DATA_QUALITY] Feature '{col}' missing rate spiked by +{miss_delta*100:.2f}pp"
            )

    for col in CATEGORICAL_FEATURES:
        ref_col = reference_stats["categorical_features"][col]
        ref_cats = ref_col["categories"]
        s = current_df[col].fillna("MISSING").astype(str)
        vc = s.value_counts(normalize=True)

        unseen_cats = [c for c in vc.index if c not in ref_cats]
        unseen_rate = float(sum(vc[c] for c in unseen_cats))

        # Chi-square over known reference categories
        known_cats = list(ref_cats.keys())
        n_total = len(s)
        obs = np.array([int((s == c).sum()) for c in known_cats], dtype=float)
        exp = np.array([ref_cats[c] * n_total for c in known_cats], dtype=float)
        exp = np.maximum(exp, 1.0)
        # Scale expected to match sum of observed known rows
        if obs.sum() > 0:
            exp = exp * (obs.sum() / exp.sum())
            chi2_stat, chi2_p = chisquare(f_obs=obs, f_exp=exp)
        else:
            chi2_stat, chi2_p = 0.0, 1.0

        # Categorical PSI
        eps = 1e-6
        cat_psi = 0.0
        for c in known_cats:
            p_exp = max(ref_cats[c], eps)
            p_act = max(float(vc.get(c, 0.0)), eps)
            cat_psi += (p_act - p_exp) * np.log(p_act / p_exp)

        status = classify_psi_status(cat_psi)
        report["categorical_drift"][col] = {
            "psi": round(float(cat_psi), 5),
            "status": status,
            "chi2_stat": round(float(chi2_stat), 3),
            "chi2_pvalue": float(f"{chi2_p:.3e}"),
            "unseen_categories": unseen_cats,
            "unseen_rate": round(unseen_rate, 5),
        }

        if status != "GREEN_STABLE":
            report["alerts"].append(f"[{status}] Categorical feature '{col}' PSI={cat_psi:.4f}")
        if unseen_rate >= UNSEEN_CAT_RATE_ALERT:
            report["alerts"].append(
                f"[AMBER_UNSEEN_CATEGORY] Feature '{col}' unseen categories {unseen_cats} ({unseen_rate*100:.2f}%)"
            )

    if model is not None:
        probs = model.predict_proba(current_df[FEATURE_COLUMNS])[:, 1]
        ref_score = reference_stats["score_distribution"]
        score_psi = compute_psi(ref_score["bin_proportions"], probs, ref_score["bin_edges"])
        score_status = classify_psi_status(score_psi)
        report["score_drift"] = {
            "psi": score_psi,
            "status": score_status,
            "ref_mean_score": ref_score["mean_score"],
            "cur_mean_score": round(float(np.mean(probs)), 5),
        }
        if score_status != "GREEN_STABLE":
            report["alerts"].append(f"[{score_status}] Prediction score PSI={score_psi:.4f}")

    # Overall status
    statuses = (
        [v["status"] for v in report["numeric_drift"].values()]
        + [v["status"] for v in report["categorical_drift"].values()]
    )
    if "RED_CRITICAL_DRIFT" in statuses:
        report["overall_status"] = "RED_RETRAIN_REQUIRED"
    elif "AMBER_MODERATE_DRIFT" in statuses or len(report["alerts"]) > 0:
        report["overall_status"] = "AMBER_INVESTIGATE"
    else:
        report["overall_status"] = "GREEN_HEALTHY"

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PSI/KS drift checks on test & production batches.")
    parser.add_argument("--reference-stats", type=str, default="artifacts/reference_stats.json")
    parser.add_argument("--model-path", type=str, default="artifacts/fraud_pipeline_v1.joblib")
    parser.add_argument("--data-path", type=str, default="data/transactions.csv")
    parser.add_argument("--drift-batch", type=str, default="data/production_drift_batch.csv")
    parser.add_argument("--output", type=str, default="reports/drift_report.json")
    args = parser.parse_args()

    with open(args.reference_stats) as f:
        ref_stats = json.load(f)
    model = joblib.load(args.model_path)

    full_df = load_dataset(args.data_path)
    t_min = full_df["timestamp"].min()
    test_df = full_df[full_df["timestamp"] >= t_min + pd.Timedelta(days=25)].copy()
    drift_df = load_dataset(args.drift_batch)

    test_report = evaluate_batch_drift(test_df, ref_stats, model=model, batch_name="holdout_test_days_26_30")
    prod_report = evaluate_batch_drift(drift_df, ref_stats, model=model, batch_name="production_drift_days_31_35")

    combined = {
        "holdout_test_check": test_report,
        "production_drift_check": prod_report,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(combined, f, indent=2)

    logger.info("Holdout Test Drift Status: %s (%d alerts)", test_report["overall_status"], len(test_report["alerts"]))
    logger.info("Production Batch Drift Status: %s (%d alerts)", prod_report["overall_status"], len(prod_report["alerts"]))


if __name__ == "__main__":
    main()
