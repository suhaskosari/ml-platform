"""
monitoring/drift_detector.py
-----------------------------
Data and concept drift detection for production ML models.

PURPOSE:
    Detects two types of drift:
      - Data drift (covariate shift): the distribution of input features X
        changes between training and production. Model predictions become
        unreliable even if the relationship P(Y|X) is unchanged.
      - Concept drift (label drift): the relationship between X and Y changes,
        i.e., the model's predictions are systematically wrong over time.

HOW IT WORKS:
    1. Load a "reference dataset" (training data distribution)
    2. Load a "current window" of recent production requests (from logs/DB)
    3. Run statistical tests per feature:
         Numeric:     Kolmogorov-Smirnov (KS) test  — or Population Stability Index (PSI)
         Categorical: Chi-squared test
    4. Compute prediction drift: KS test on predicted probability distributions
    5. Emit alerts if p-value < threshold or PSI > threshold
    6. Push drift metrics to Prometheus for Grafana visualisation

WHEN TO RUN:
    - On a schedule (every hour / daily) — see monitoring/scheduler.py
    - Triggered by significant traffic spikes or deployment events

DEPENDENCIES:
    scipy, numpy, pandas, prometheus_client, evidently (optional, richer reports)
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from scipy import stats
from dataclasses import dataclass, field, asdict
from prometheus_client import Gauge, CollectorRegistry, push_to_gateway

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
REFERENCE_DATA_PATH = Path(os.getenv("REFERENCE_DATA_PATH", "data/reference_data.csv"))
PRODUCTION_LOG_PATH = Path(os.getenv("PRODUCTION_LOG_PATH", "data/current_predictions.csv"))
DRIFT_REPORT_DIR = Path(os.getenv("DRIFT_REPORT_DIR", "reports/drift"))
PUSHGATEWAY_URL = os.getenv("PUSHGATEWAY_URL", "http://pushgateway:9091")

# Thresholds — tune based on acceptable false positive / negative rates
KS_P_VALUE_THRESHOLD = 0.05   # flag if p-value drops below this (significant drift)
PSI_WARNING_THRESHOLD = 0.10  # PSI > 0.1: moderate drift (investigate)
PSI_ALERT_THRESHOLD = 0.25    # PSI > 0.25: severe drift (action required)
CHI2_P_VALUE_THRESHOLD = 0.05

NUMERIC_FEATURES = ["tenure_months", "monthly_charges", "total_charges",
                    "num_products", "support_calls", "late_payments"]
CATEGORICAL_FEATURES = []  # churn model has no categorical features


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class FeatureDriftResult:
    feature_name: str
    feature_type: str          # "numeric" or "categorical"
    test_name: str             # e.g., "ks_test", "chi2_test", "psi"
    statistic: float
    p_value: float | None
    psi: float | None
    drifted: bool
    severity: str              # "ok", "warning", "alert"


@dataclass
class DriftReport:
    generated_at: str
    reference_size: int
    current_size: int
    feature_results: list[FeatureDriftResult] = field(default_factory=list)
    prediction_drift: FeatureDriftResult | None = None
    overall_drift_detected: bool = False
    summary: str = ""


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_reference_data() -> pd.DataFrame:
    """
    Load the reference (training) distribution.

    TODO: In production, read from a versioned snapshot in object storage:
        df = pd.read_parquet("s3://your-bucket/reference/train.parquet")
    """
    if not REFERENCE_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Reference data not found: {REFERENCE_DATA_PATH}. "
            "Run data/generate_data.py to create it."
        )
    ext = REFERENCE_DATA_PATH.suffix
    return pd.read_csv(REFERENCE_DATA_PATH) if ext == ".csv" else pd.read_parquet(REFERENCE_DATA_PATH)


def load_production_window(hours: int = 24) -> pd.DataFrame:
    """
    Load recent production prediction logs for the drift window.

    TODO: Replace with a query against your production database or data lake:
        from sqlalchemy import create_engine, text
        engine = create_engine(os.getenv("DB_URL"))
        query = text(\"\"\"
            SELECT feature_1, feature_2, feature_3, category_a, category_b,
                   predicted_probability, timestamp
            FROM prediction_logs
            WHERE timestamp >= NOW() - INTERVAL ':hours hours'
        \"\"\")
        df = pd.read_sql(query, engine, params={"hours": hours})

    For Kafka-backed logs:
        Use a consumer that reads from the last N hours offset.
    """
    if not PRODUCTION_LOG_PATH.exists():
        raise FileNotFoundError(
            f"Production log not found: {PRODUCTION_LOG_PATH}. "
            "Ensure the serving API is writing prediction logs."
        )
    ext = PRODUCTION_LOG_PATH.suffix
    df = pd.read_csv(PRODUCTION_LOG_PATH) if ext == ".csv" else pd.read_parquet(PRODUCTION_LOG_PATH)
    # Filter to the time window (only if a timestamp column exists)
    if "timestamp" in df.columns:
        cutoff = pd.Timestamp.utcnow() - pd.Timedelta(hours=hours)
        df = df[pd.to_datetime(df["timestamp"], utc=True) >= cutoff]
    return df


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def ks_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """
    Two-sample Kolmogorov-Smirnov test for numeric features.

    Returns:
        (statistic, p_value) — small p_value means distributions differ.

    Alternative: use the Anderson-Darling or Cramér–von Mises test for
    higher power on small samples.
    """
    stat, p_value = stats.ks_2samp(reference.dropna(), current.dropna())
    return float(stat), float(p_value)


def chi2_test(reference: pd.Series, current: pd.Series) -> tuple[float, float]:
    """
    Chi-squared test of homogeneity for categorical features.

    Compares category frequency distributions between reference and current.
    Returns (statistic, p_value).
    """
    all_categories = set(reference.unique()) | set(current.unique())
    ref_counts = reference.value_counts().reindex(all_categories, fill_value=0)
    cur_counts = current.value_counts().reindex(all_categories, fill_value=0)

    # Add Laplace smoothing to avoid zero cells
    ref_counts = ref_counts + 1
    cur_counts = cur_counts + 1

    # Normalise to same total before chi2
    cur_counts_scaled = cur_counts * (ref_counts.sum() / cur_counts.sum())

    stat, p_value = stats.chisquare(f_obs=cur_counts_scaled, f_exp=ref_counts)
    return float(stat), float(p_value)


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """
    Population Stability Index (PSI) — industry-standard drift metric.

    PSI < 0.10:  No significant drift
    PSI 0.10-0.25: Moderate drift — investigate
    PSI > 0.25:  Significant drift — action required

    Args:
        reference: reference distribution (1D numeric series)
        current:   current production distribution
        bins:      number of histogram bins

    Returns:
        PSI score (float)
    """
    ref_clean = reference.dropna()
    cur_clean = current.dropna()

    breakpoints = np.percentile(ref_clean, np.linspace(0, 100, bins + 1))
    breakpoints = np.unique(breakpoints)  # remove duplicate edges

    ref_counts, _ = np.histogram(ref_clean, bins=breakpoints)
    cur_counts, _ = np.histogram(cur_clean, bins=breakpoints)

    # Avoid division by zero / log(0) with small epsilon
    eps = 1e-6
    ref_pct = (ref_counts + eps) / (len(ref_clean) + eps * bins)
    cur_pct = (cur_counts + eps) / (len(cur_clean) + eps * bins)

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


def classify_severity(drifted: bool, psi: float | None = None) -> str:
    if not drifted:
        return "ok"
    if psi is not None:
        if psi > PSI_ALERT_THRESHOLD:
            return "alert"
        return "warning"
    return "warning"


# ---------------------------------------------------------------------------
# Per-feature drift detection
# ---------------------------------------------------------------------------
def detect_numeric_drift(
    feature: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> FeatureDriftResult:
    ref_col = reference[feature]
    cur_col = current[feature]

    ks_stat, ks_p = ks_test(ref_col, cur_col)
    psi = population_stability_index(ref_col, cur_col)

    drifted = (ks_p < KS_P_VALUE_THRESHOLD) or (psi > PSI_WARNING_THRESHOLD)
    severity = classify_severity(drifted, psi)

    return FeatureDriftResult(
        feature_name=feature,
        feature_type="numeric",
        test_name="ks_test+psi",
        statistic=ks_stat,
        p_value=ks_p,
        psi=psi,
        drifted=drifted,
        severity=severity,
    )


def detect_categorical_drift(
    feature: str,
    reference: pd.DataFrame,
    current: pd.DataFrame,
) -> FeatureDriftResult:
    chi2_stat, chi2_p = chi2_test(reference[feature], current[feature])
    drifted = chi2_p < CHI2_P_VALUE_THRESHOLD

    return FeatureDriftResult(
        feature_name=feature,
        feature_type="categorical",
        test_name="chi2_test",
        statistic=chi2_stat,
        p_value=chi2_p,
        psi=None,
        drifted=drifted,
        severity=classify_severity(drifted),
    )


# ---------------------------------------------------------------------------
# Prometheus publishing
# ---------------------------------------------------------------------------
def push_drift_metrics(report: DriftReport) -> None:
    """
    Push drift metrics to Prometheus PushGateway.

    TODO: Set PUSHGATEWAY_URL env var to your Prometheus PushGateway address.
    """
    try:
        registry = CollectorRegistry()
        for result in report.feature_results:
            g = Gauge(
                f"ml_drift_psi_{result.feature_name}",
                f"PSI drift score for {result.feature_name}",
                registry=registry,
            )
            g.set(result.psi or 0.0)

            g2 = Gauge(
                f"ml_drift_detected_{result.feature_name}",
                f"1 if drift detected for {result.feature_name}",
                registry=registry,
            )
            g2.set(int(result.drifted))

        push_to_gateway(PUSHGATEWAY_URL, job="ml-drift-detector", registry=registry)
        print("[push_drift_metrics] Metrics pushed to Prometheus PushGateway")
    except Exception as exc:
        print(f"[push_drift_metrics] WARNING: Could not push metrics: {exc}")


# ---------------------------------------------------------------------------
# Main drift detection pipeline
# ---------------------------------------------------------------------------
def run_drift_detection(window_hours: int = 24) -> DriftReport:
    """
    Run the full drift detection pipeline and return a DriftReport.
    """
    print(f"[drift_detector] Running drift detection (window={window_hours}h) ...")

    reference = load_reference_data()
    current = load_production_window(hours=window_hours)

    print(f"  Reference size: {len(reference)}, Current window size: {len(current)}")

    if len(current) < 50:
        print("  WARNING: Current window is too small for reliable drift detection.")

    report = DriftReport(
        generated_at=datetime.now(timezone.utc).isoformat(),
        reference_size=len(reference),
        current_size=len(current),
    )

    # Numeric feature drift
    for feature in NUMERIC_FEATURES:
        if feature in reference.columns and feature in current.columns:
            result = detect_numeric_drift(feature, reference, current)
            report.feature_results.append(result)
            status = "[DRIFT]" if result.drifted else "[OK]"
            print(f"  {status} {feature}: KS p={result.p_value:.4f}, PSI={result.psi:.4f}")

    # Categorical feature drift
    for feature in CATEGORICAL_FEATURES:
        if feature in reference.columns and feature in current.columns:
            result = detect_categorical_drift(feature, reference, current)
            report.feature_results.append(result)
            status = "[DRIFT]" if result.drifted else "[OK]"
            print(f"  {status} {feature}: chi2 p={result.p_value:.4f}")

    # Prediction distribution drift: reference churn labels vs current predictions
    pred_col = next((c for c in ["prediction", "predicted_probability"] if c in current.columns), None)
    label_col = next((c for c in ["churn", "label"] if c in reference.columns), None)
    if pred_col and label_col:
        ref_probs = reference[label_col].astype(float)
        cur_probs = current[pred_col].astype(float)
        ks_stat, ks_p = ks_test(ref_probs, cur_probs)
        psi = population_stability_index(ref_probs, cur_probs)
        drifted = ks_p < KS_P_VALUE_THRESHOLD
        report.prediction_drift = FeatureDriftResult(
            feature_name="predicted_probability",
            feature_type="numeric",
            test_name="ks_test+psi",
            statistic=ks_stat,
            p_value=ks_p,
            psi=psi,
            drifted=drifted,
            severity=classify_severity(drifted, psi),
        )
        status = "[DRIFT]" if drifted else "[OK]"
        print(f"  {status} prediction_probability: KS p={ks_p:.4f}, PSI={psi:.4f}")

    drifted_features = [r.feature_name for r in report.feature_results if r.drifted]
    report.overall_drift_detected = bool(drifted_features)
    report.summary = (
        f"Drift detected in {len(drifted_features)} feature(s): {drifted_features}"
        if drifted_features else "No significant drift detected."
    )
    print(f"\n  {report.summary}")

    # Save report
    DRIFT_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    report_path = DRIFT_REPORT_DIR / f"drift_{now.strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(asdict(report), indent=2, default=str))
    print(f"  Report saved -> {report_path}")

    # Push to Prometheus
    push_drift_metrics(report)

    return report


if __name__ == "__main__":
    run_drift_detection()
