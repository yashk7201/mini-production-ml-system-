"""
Phase 2 & 4 Visualization & Reporting Suite.

Generates four publication-quality engineering figures from real empirical runs:
1. docs/figures/fig1_system_architecture.png  : End-to-end production architecture diagram
2. docs/figures/fig2_model_evaluation_cost.png: PR curves, cost-threshold curve & confusion matrix
3. docs/figures/fig3_latency_throughput.png   : Online p50/p95/p99 latency & batch throughput scaling
4. docs/figures/fig4_drift_monitoring.png     : Feature PSI comparison (Test vs Drifted Batch)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.train import compute_expected_loss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("evaluate")

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)


def plot_system_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.5, 7.8), dpi=300)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#0F172A", lw=1.6):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="top",
                fontsize=9.5, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h / 2 - 0.16, body, ha="center", va="center",
                fontsize=8.0, color="#334155", linespacing=1.32, zorder=4)

    def draw_zone(x, y, w, h, label, fc, ec, label_color):
        zone = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.3, linestyle="--", zorder=1,
        )
        ax.add_patch(zone)
        ax.text(x + 0.24, y + h - 0.22, label, ha="left", va="top",
                fontsize=9.8, fontweight="bold", color=label_color, zorder=2)

    def arrow(x1, y1, x2, y2, color="#334155", ls="-", rad=0.0, lw=1.7, label=None, lx=None, ly=None):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            color=color, linestyle=ls, linewidth=lw, zorder=5,
        )
        ax.add_patch(arr)
        if label:
            tx = lx if lx is not None else (x1 + x2) / 2
            ty = ly if ly is not None else (y1 + y2) / 2
            ax.text(tx, ty, label, ha="center", va="center", fontsize=7.6,
                    fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.92), zorder=6)

    # Title
    ax.text(7.25, 7.52, "Mini Production ML System Architecture: Real-Time & Batch Fraud Detection",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0F172A")
    ax.text(7.25, 7.16, "Decoupled Offline Training Registry  ->  Validated Serving Layer  ->  Circuit-Breaker Fallback  ->  PSI/KS Drift Loop",
            ha="center", va="top", fontsize=9.2, color="#475569")

    # Zone 1: Offline Training (Top-Left)
    draw_zone(0.28, 3.65, 6.72, 3.05, "1. OFFLINE TRAINING & VALIDATION PIPELINE (Leak-Free)", "#EFF6FF", "#0284C7", "#0369A1")
    draw_box(0.50, 5.00, 1.85, 1.22, "Data Ingestion",
             "60k Temporal Txns\n35d Exact Weeks\nLeakage Audit", "#FFFFFF", "#0284C7")
    draw_box(2.65, 5.00, 1.95, 1.22, "Sklearn Pipeline",
             "Median+RobustScaler\nOHE(ignore unknown)\nCost-Weighted HGBT", "#FFFFFF", "#0284C7")
    draw_box(4.90, 5.00, 1.90, 1.22, "Artifact Store",
             "pipeline_v1.joblib\nmodel_metadata.json\nreference_stats.json", "#DBEAFE", "#1D4ED8")
    draw_box(1.50, 3.85, 4.90, 0.85, "Prefit Isotonic Calibration + Validation Cost Threshold (t*)",
             "Calibrated on Days 18-21 | Minimizes E[Loss] = FN*(Amt+$25) + FP*$15 on Val (Days 22-28)", "#FFFFFF", "#0369A1")

    arrow(2.35, 5.61, 2.65, 5.61, color="#0369A1")
    arrow(4.60, 5.61, 4.90, 5.61, color="#0369A1")
    arrow(3.62, 5.00, 3.62, 4.70, color="#0369A1")

    # Zone 2: Production Serving Layer (Top-Right)
    draw_zone(7.45, 3.65, 6.77, 3.05, "2. PRODUCTION SERVING LAYER (Online REST + Batch CLI)", "#F0FDF4", "#15803D", "#166534")
    draw_box(7.68, 5.00, 1.90, 1.22, "FastAPI Service",
             "/health, /predict\n/predict/batch\n/metrics", "#FFFFFF", "#15803D")
    draw_box(9.88, 5.00, 1.95, 1.22, "Pydantic v2 Gate",
             "Finite/Bounds Check\nEnum & Type Guard\nHTTP 422 on Invalid", "#FFFFFF", "#15803D")
    draw_box(12.13, 5.00, 1.90, 1.22, "Inference Engine",
             "Decoupled Loader\nVectorized Scoring\nRisk Tier Decision", "#DCFCE7", "#15803D")
    draw_box(7.68, 3.85, 2.95, 0.85, "Batch CLI (predict_batch.py)",
             "Chunked CSV Vectorized Scoring\nHigh Throughput (>25k rec/sec)", "#FFFFFF", "#15803D")
    draw_box(10.95, 3.85, 3.08, 0.85, "Decision Policy Output",
             "LOW -> APPROVE\nMED -> STEP_UP_3DS | HIGH -> BLOCK", "#FFFFFF", "#15803D")

    arrow(9.58, 5.61, 9.88, 5.61, color="#166534")
    arrow(11.83, 5.61, 12.13, 5.61, color="#166534")
    arrow(13.08, 5.00, 13.08, 4.70, color="#166534")
    arrow(10.63, 4.27, 10.95, 4.27, color="#166534")

    # Artifact Load Bridge (routed cleanly above the two zones in the gap!)
    arrow(5.85, 6.22, 13.08, 6.22, color="#1E293B", ls="--", rad=-0.12, lw=1.8,
          label="Load Versioned Artifacts (SHA-256 Verified)", lx=9.55, ly=6.88)

    # Zone 3: Reliability, Telemetry & Drift Monitoring (Bottom)
    draw_zone(0.28, 0.55, 13.94, 2.55, "3. RELIABILITY, TELEMETRY & DRIFT MONITORING PLANE", "#FFFBEB", "#B45309", "#92400E")
    draw_box(0.52, 0.78, 3.12, 1.85, "Circuit Breaker & Fallback",
             "Opens after 5 consecutive errors\nZero-dependency Heuristic Scorer\n(<2 ms latency, deterministic)\nGraceful Degraded Mode", "#FEF3C7", "#D97706")
    draw_box(3.96, 0.78, 3.12, 1.85, "System Telemetry & SLA",
             "p50 / p95 / p99 Latency Tracking\nSLA Target: p99 < 50 ms\n4xx/5xx & Fallback Rate Alerts\nX-Process-Time-Ms Header", "#FFFFFF", "#B45309")
    draw_box(7.40, 0.78, 3.12, 1.85, "Data & Score Drift Engine",
             "Feature PSI (<0.10 / 0.25)\n2-Sample KS Test (p < 0.01)\nChi-Square & Unseen Cat Rate\nPrediction Score PSI Monitor", "#FFFFFF", "#B45309")
    draw_box(10.84, 0.78, 3.16, 1.85, "Concept Drift & Retrain",
             "Delayed Chargeback Labels\n(7-45d lag) + Review Precision\nAutomated Retrain Trigger\nShadow -> Canary Promotion", "#FEE2E2", "#B91C1C")

    # Clean orthogonal/gentle vertical connectors in the white corridor (y=3.10..3.65)
    arrow(8.90, 3.85, 5.52, 2.63, color="#B45309", ls="--", rad=0.04, label="Request Logs & Latency", lx=6.85, ly=3.36)
    arrow(12.48, 3.85, 9.05, 2.63, color="#B45309", ls="--", rad=-0.04, label="Feature & Score Logs", lx=11.10, ly=3.36)
    arrow(13.08, 3.85, 2.20, 2.63, color="#D97706", ls=":", rad=0.03)
    arrow(10.52, 1.70, 10.84, 1.70, color="#B91C1C", lw=1.9)

    # Retrain feedback loop routed cleanly along the bottom border (y=0.22) and left edge -> zero text overlap!
    ax.plot([12.42, 12.42, 0.14, 0.14, 0.50], [0.78, 0.22, 0.22, 5.61, 5.61],
            color="#B91C1C", linestyle="--", linewidth=1.7, zorder=5)
    arrow(0.32, 5.61, 0.50, 5.61, color="#B91C1C", ls="-", lw=1.7)
    ax.text(6.30, 0.22, "Automated Retraining Trigger (PSI >= 0.25 or Precision Drop -> Shadow Validation -> Canary Rollout)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FCA5A5", lw=0.8), zorder=6)

    plt.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_model_evaluation_and_cost(
    preds_df: pd.DataFrame,
    metrics_summary: dict,
    champion_threshold: float,
    out_path: Path,
) -> None:
    """3-panel plot: PR curves, Expected Financial Loss vs Threshold, and Confusion Matrix."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=200)
    y_true = preds_df["is_fraud"].to_numpy()
    amounts = preds_df["amount"].to_numpy(dtype=float)

    # Panel 1: Precision-Recall Curves
    ax = axes[0]
    curves = [
        ("HistGBT Calibrated (Champion)", preds_df["prob_champion"].to_numpy(), "#0F766E", 2.3),
        ("Random Forest (Weighted)", preds_df["prob_rf"].to_numpy(), "#2563EB", 1.7),
        ("Logistic Reg (Weighted)", preds_df["prob_logreg"].to_numpy(), "#D97706", 1.6),
        ("Rule-Based Heuristic", preds_df["prob_heuristic"].to_numpy(), "#DC2626", 1.5),
    ]
    for label, probs, color, lw in curves:
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(rec, prec, label=f"{label} (AP={ap:.3f})", color=color, linewidth=lw)

    base_rate = y_true.mean()
    ax.axhline(base_rate, color="#64748B", linestyle=":", linewidth=1.2, label=f"No-Skill Prior ({base_rate:.3f})")
    ax.set_title("A. Precision-Recall Curves (Holdout Test)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Recall (Fraud Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    # Panel 2: Business Cost vs Decision Threshold
    ax = axes[1]
    thresholds = np.linspace(0.01, 0.85, 85)
    champ_probs = preds_df["prob_champion"].to_numpy()
    total_losses, fn_losses, fp_losses = [], [], []
    for t in thresholds:
        c = compute_expected_loss(y_true, (champ_probs >= t).astype(int), amounts)
        total_losses.append(c["total_loss_usd"] / 1000.0)
        fn_losses.append(c["fn_cost_usd"] / 1000.0)
        fp_losses.append(c["fp_cost_usd"] / 1000.0)

    ax.plot(thresholds, total_losses, color="#0F172A", linewidth=2.3, label="Total Expected Loss")
    ax.plot(thresholds, fn_losses, color="#DC2626", linestyle="--", linewidth=1.4, label="Missed Fraud Cost (FN)")
    ax.plot(thresholds, fp_losses, color="#2563EB", linestyle="--", linewidth=1.4, label="False Decline Cost (FP)")
    ax.axvline(champion_threshold, color="#0F766E", linestyle="-.", linewidth=1.8, label=f"Val-Tuned t* = {champion_threshold:.3f}")
    ax.set_title("B. Asymmetric Business Loss vs Threshold", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Fraud Probability Decision Threshold")
    ax.set_ylabel("Test Period Cost ($ Thousands USD)")
    ax.legend(fontsize=7.5, loc="upper right", frameon=True)

    # Panel 3: Confusion Matrix at Cost-Optimal Threshold
    ax = axes[2]
    cm_dict = metrics_summary["hist_gbt_calibrated_champion"]["test"]["confusion_matrix"]
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    row_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    im = ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=100)
    labels = [["True Neg\n(Approved)", "False Pos\n(Declined)"], ["False Neg\n(Missed Fraud)", "True Pos\n(Blocked)"]]
    for i in range(2):
        for j in range(2):
            color = "white" if row_pct[i, j] > 55 else "#0F172A"
            ax.text(
                j, i,
                f"{labels[i][j]}\n{cm[i, j]:,}\n({row_pct[i, j]:.1f}%)",
                ha="center", va="center", color=color, fontsize=8.8, fontweight="bold",
            )
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: Legit", "Pred: Fraud"], fontsize=9)
    ax.set_yticklabels(["Actual: Legit", "Actual: Fraud"], fontsize=9)
    ax.set_title(f"C. Champion Confusion Matrix (t*={champion_threshold:.3f})", fontsize=10.5, fontweight="bold")
    ax.grid(False)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_latency_and_throughput(bench: dict, out_path: Path) -> None:
    """2-panel empirical profiling chart: online latency histogram + batch throughput curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), dpi=200)

    # Panel 1: Online Single-Request Latency Distribution
    ax = axes[0]
    lats = np.array(bench["online_single_request_latencies_ms"], dtype=float)
    stats = bench["online_single_request"]
    sla = bench["environment"]["sla_target_p99_ms"]

    ax.hist(lats, bins=35, color="#0284C7", alpha=0.78, edgecolor="white", linewidth=0.6)
    ax.axvline(stats["p50_ms"], color="#0F766E", lw=2.0, linestyle="-", label=f"p50 = {stats['p50_ms']:.2f} ms")
    ax.axvline(stats["p95_ms"], color="#D97706", lw=2.0, linestyle="--", label=f"p95 = {stats['p95_ms']:.2f} ms")
    ax.axvline(stats["p99_ms"], color="#DC2626", lw=2.0, linestyle="-.", label=f"p99 = {stats['p99_ms']:.2f} ms")
    ax.axvline(sla, color="#7C3AED", lw=1.8, linestyle=":", label=f"SLA Target ({sla:.0f} ms)")
    ax.set_title(f"A. Online Single-Request Latency (n={stats['n_requests']})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("End-to-End Inference + Validation Latency (ms)")
    ax.set_ylabel("Request Count")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel 2: Vectorized Batch Throughput Scaling
    ax = axes[1]
    batch_items = sorted(bench["batch_throughput"].values(), key=lambda d: d["batch_size"])
    sizes = [d["batch_size"] for d in batch_items]
    rps = [d["records_per_sec"] for d in batch_items]
    bars = ax.bar([f"{s:,}" for s in sizes], rps, color=["#64748B", "#0284C7", "#0F766E", "#15803D"], width=0.55)
    for bar, val in zip(bars, rps):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + max(rps) * 0.02,
            f"{val:,.0f}\nrec/s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A",
        )
    ax.set_title("B. Vectorized Batch Scoring Throughput Scaling", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Batch Size (Transactions)")
    ax.set_ylabel("Throughput (Records / Second)")
    ax.set_ylim(0, max(rps) * 1.18)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_drift_monitoring(drift_data: dict, out_path: Path) -> None:
    """2-panel drift dashboard: Feature PSI (Holdout Test vs Production Drift Batch) + Alert Thresholds."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)

    test_chk = drift_data["holdout_test_check"]
    prod_chk = drift_data["production_drift_check"]

    features = list(test_chk["numeric_drift"].keys())
    # Add categorical PSI & score PSI
    labels = features + list(test_chk["categorical_drift"].keys()) + ["prediction_score"]
    test_psis = (
        [test_chk["numeric_drift"][f]["psi"] for f in features]
        + [test_chk["categorical_drift"][c]["psi"] for c in test_chk["categorical_drift"]]
        + [test_chk["score_drift"]["psi"]]
    )
    prod_psis = (
        [prod_chk["numeric_drift"][f]["psi"] for f in features]
        + [prod_chk["categorical_drift"][c]["psi"] for c in prod_chk["categorical_drift"]]
        + [prod_chk["score_drift"]["psi"]]
    )

    # Sort by production PSI descending and display top 10
    order = np.argsort(prod_psis)[::-1][:10]
    top_labels = [labels[i] for i in order][::-1]
    top_test = [test_psis[i] for i in order][::-1]
    top_prod = [prod_psis[i] for i in order][::-1]

    y_pos = np.arange(len(top_labels))
    h = 0.36
    ax = axes[0]
    ax.barh(y_pos - h / 2, top_test, height=h, color="#0284C7", label="Holdout Test (Days 26-30, Stable)")
    ax.barh(y_pos + h / 2, top_prod, height=h, color="#DC2626", alpha=0.85, label="Production Drift Batch (Days 31-35)")
    ax.axvline(0.10, color="#D97706", linestyle="--", lw=1.6, label="Amber Alert (PSI = 0.10)")
    ax.axvline(0.25, color="#991B1B", linestyle="-.", lw=1.6, label="Red Retrain (PSI = 0.25)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_labels, fontsize=8.5)
    ax.set_xlabel("Population Stability Index (PSI)")
    ax.set_title("A. Feature & Score Drift Comparison (Top 10 by PSI)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)

    # Panel 2: KS Statistic on Continuous Features
    ax = axes[1]
    num_order = np.argsort([prod_chk["numeric_drift"][f]["ks_statistic"] for f in features])[::-1][:8]
    ks_labels = [features[i] for i in num_order][::-1]
    ks_test = [test_chk["numeric_drift"][f]["ks_statistic"] for f in ks_labels]
    ks_prod = [prod_chk["numeric_drift"][f]["ks_statistic"] for f in ks_labels]

    y2 = np.arange(len(ks_labels))
    ax.barh(y2 - h / 2, ks_test, height=h, color="#0F766E", label="Holdout Test KS Stat")
    ax.barh(y2 + h / 2, ks_prod, height=h, color="#EA580C", alpha=0.85, label="Production Drift KS Stat")
    ax.axvline(0.05, color="#D97706", linestyle="--", lw=1.4, label="Practical Shift Guide (KS = 0.05)")
    ax.set_yticks(y2)
    ax.set_yticklabels(ks_labels, fontsize=8.5)
    ax.set_xlabel("Two-Sample Kolmogorov-Smirnov (KS) Statistic")
    ax.set_title("B. Continuous Feature Distribution Shift (KS Test)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open("reports/metrics_summary.json") as f:
        metrics = json.load(f)
    with open("artifacts/model_metadata.json") as f:
        meta = json.load(f)
    with open("reports/benchmark_results.json") as f:
        bench = json.load(f)
    with open("reports/drift_report.json") as f:
        drift = json.load(f)
    preds_df = pd.read_csv("reports/test_predictions.csv")

    plot_system_architecture(fig_dir / "fig1_system_architecture.png")
    plot_model_evaluation_and_cost(preds_df, metrics, meta["optimal_threshold"], fig_dir / "fig2_model_evaluation_cost.png")
    plot_latency_and_throughput(bench, fig_dir / "fig3_latency_throughput.png")
    plot_drift_monitoring(drift, fig_dir / "fig4_drift_monitoring.png")
    logger.info("Generated all 4 publication-grade figures in %s", fig_dir)


if __name__ == "__main__":
    main()
