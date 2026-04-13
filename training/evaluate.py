"""
training/evaluate.py
--------------------
Standalone evaluation module for the ML platform.

PURPOSE:
    Runs a comprehensive evaluation of a trained model artifact against a
    held-out test set. Produces a machine-readable report (JSON) and
    human-readable plots. Intended to run:
      - After training (called from train.py or CI pipeline)
      - As a pre-deployment gate in the CD pipeline
      - On a schedule to track production model degradation over time

WHAT TO IMPLEMENT HERE:
    1.  Load model artifact from disk or model registry
    2.  Load test / evaluation dataset
    3.  Compute classification metrics (AUC, PR-AUC, F1, precision, recall)
    4.  Plot ROC curve, Precision-Recall curve, confusion matrix
    5.  Calibration analysis (reliability diagram, ECE score)
    6.  Fairness analysis by protected attributes (Fairlearn)
    7.  Threshold optimisation (business-specific cost function)
    8.  Write JSON evaluation report → picked up by CI pass/fail logic
    9.  Push metrics to Prometheus PushGateway for Grafana dashboards

DEPENDENCIES:
    scikit-learn, joblib, matplotlib, pandas, prometheus_client
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay,
    CalibrationDisplay,
)
# from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", "data/processed"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", "reports"))
DATA_VERSION = os.getenv("DATA_VERSION", datetime.utcnow().strftime("%Y-%m-%d"))
MODEL_VERSION = os.getenv("MODEL_VERSION", "latest")  # set by CI pipeline

TARGET_COLUMN = "label"
DECISION_THRESHOLD = 0.5  # adjust based on business cost function

# Deployment gate thresholds — CI/CD pipeline reads the JSON report
THRESHOLDS = {
    "roc_auc": 0.75,
    "pr_auc": 0.60,
    "f1_score": 0.65,
}


def load_model(version: str) -> object:
    """
    Load a trained model artifact.

    TODO: Load from MLflow model registry instead of local disk:
        import mlflow
        model_uri = f"models:/ml-platform-classifier/{version}"
        model = mlflow.sklearn.load_model(model_uri)
    """
    if version == "latest":
        # Find the most recently modified model directory
        model_dirs = sorted(MODEL_DIR.glob("*/model.joblib"), key=lambda p: p.stat().st_mtime)
        if not model_dirs:
            raise FileNotFoundError(f"No models found in {MODEL_DIR}")
        model_path = model_dirs[-1]
    else:
        model_path = MODEL_DIR / version / "model.joblib"

    model = joblib.load(model_path)
    print(f"[load_model] Loaded model from {model_path}")
    return model


def load_test_data(version: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load the held-out test split.

    TODO: Pull fresh inference data from a data warehouse snapshot or
    production request logs to evaluate on real distribution shift.
    """
    data_path = DATA_DIR / version / "test.parquet"
    df = pd.read_parquet(data_path)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    print(f"[load_test_data] Loaded {len(df)} test rows from {data_path}")
    return X, y


def compute_metrics(y_true: pd.Series, y_prob: np.ndarray) -> dict:
    """
    Compute a full suite of classification metrics.

    Args:
        y_true: ground-truth binary labels
        y_prob: predicted probabilities for the positive class

    Returns:
        Dictionary of metric name → scalar value (all JSON-serialisable).
    """
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    report = classification_report(y_true, y_pred, output_dict=True)

    metrics = {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "f1_score": report["weighted avg"]["f1-score"],
        "precision": report["weighted avg"]["precision"],
        "recall": report["weighted avg"]["recall"],
        "accuracy": report["accuracy"],
        "decision_threshold": DECISION_THRESHOLD,
        "positive_rate": float(y_pred.mean()),
        "n_samples": len(y_true),
    }

    cm = confusion_matrix(y_true, y_pred)
    metrics["true_positives"] = int(cm[1, 1])
    metrics["false_positives"] = int(cm[0, 1])
    metrics["true_negatives"] = int(cm[0, 0])
    metrics["false_negatives"] = int(cm[1, 0])

    return metrics


def plot_evaluation(
    y_true: pd.Series,
    y_prob: np.ndarray,
    output_dir: Path,
) -> None:
    """
    Generate and save evaluation plots:
      - ROC curve
      - Precision-Recall curve
      - Calibration curve (reliability diagram)

    TODO: Add SHAP summary plot for feature importance / explainability.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # ROC curve
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[0])
    axes[0].set_title("ROC Curve")
    axes[0].plot([0, 1], [0, 1], "k--", label="Random baseline")

    # Precision-Recall curve
    PrecisionRecallDisplay.from_predictions(y_true, y_prob, ax=axes[1])
    axes[1].set_title("Precision-Recall Curve")

    # Calibration curve
    CalibrationDisplay.from_predictions(y_true, y_prob, n_bins=10, ax=axes[2])
    axes[2].set_title("Calibration Curve (Reliability Diagram)")

    plt.tight_layout()
    plot_path = output_dir / "evaluation_plots.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot_evaluation] Plots saved → {plot_path}")


def check_deployment_gate(metrics: dict) -> bool:
    """
    Compare metrics against deployment thresholds.

    Returns True if all thresholds pass; False otherwise.
    The CI/CD pipeline reads the JSON report — this function just logs
    the verdict. The pipeline step should exit with code 1 on failure.
    """
    failures = []
    for metric, threshold in THRESHOLDS.items():
        value = metrics.get(metric, 0)
        if value < threshold:
            failures.append(f"  FAIL {metric}: {value:.4f} < {threshold}")
        else:
            print(f"  PASS {metric}: {value:.4f} >= {threshold}")

    if failures:
        print("\nDeployment gate FAILED:")
        for f in failures:
            print(f)
        return False

    print("\nDeployment gate PASSED — model is ready to promote.")
    return True


def push_metrics_to_prometheus(metrics: dict, model_version: str) -> None:
    """
    Push evaluation metrics to Prometheus PushGateway.

    Uncomment and configure when Prometheus is available.
    The gateway URL is read from the PUSHGATEWAY_URL env var.

    TODO:
        registry = CollectorRegistry()
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                g = Gauge(f"ml_eval_{name}", f"Eval metric: {name}",
                          ["model_version"], registry=registry)
                g.labels(model_version=model_version).set(value)
        push_to_gateway(
            os.getenv("PUSHGATEWAY_URL", "http://pushgateway:9091"),
            job="ml-evaluation",
            registry=registry,
        )
    """
    print("[push_metrics_to_prometheus] TODO: configure Prometheus PushGateway")


def main() -> None:
    report_version = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    report_dir = REPORTS_DIR / report_version
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load model and test data
    model = load_model(MODEL_VERSION)
    X_test, y_test = load_test_data(DATA_VERSION)

    # 2. Get predictions
    y_prob = model.predict_proba(X_test)[:, 1]

    # 3. Compute metrics
    metrics = compute_metrics(y_test, y_prob)
    metrics["model_version"] = MODEL_VERSION
    metrics["evaluated_at"] = datetime.utcnow().isoformat()
    metrics["data_version"] = DATA_VERSION

    print("\n--- Evaluation Metrics ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # 4. Generate plots
    plot_evaluation(y_test, y_prob, report_dir)

    # 5. Save JSON report (read by CI/CD gate)
    report_path = report_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(metrics, indent=2))
    print(f"\n[main] Report saved → {report_path}")

    # 6. Push to Prometheus
    push_metrics_to_prometheus(metrics, MODEL_VERSION)

    # 7. Deployment gate
    passed = check_deployment_gate(metrics)
    if not passed:
        raise SystemExit(1)  # CI/CD interprets non-zero exit as failure


if __name__ == "__main__":
    main()
