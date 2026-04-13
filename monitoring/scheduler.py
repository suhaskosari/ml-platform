"""
monitoring/scheduler.py
------------------------
Scheduled job runner for the monitoring subsystem.

PURPOSE:
    Runs drift detection, metric evaluation, and alert checks on a configurable
    schedule without requiring an external orchestrator (Airflow, Prefect).
    Uses APScheduler as the embedded scheduler.

    In production at scale, replace this with:
      - Airflow / Prefect / Dagster DAGs
      - Kubernetes CronJobs (see .github/workflows/ for CI-based scheduling)
      - AWS EventBridge Scheduler → Lambda → ECS Task

JOBS REGISTERED HERE:
    1. drift_detection_job   — runs hourly; detects input feature drift
    2. model_metrics_job     — runs every 6h; pulls performance metrics from DB
    3. alert_evaluation_job  — runs after drift/metrics jobs; fires notifications
    4. data_freshness_job    — runs daily; checks that prediction logs are current

DEPENDENCIES:
    apscheduler>=3.10, prometheus_client
"""

import os
import logging
import time
from datetime import datetime

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED

from monitoring.drift_detector import run_drift_detection
from monitoring.alert_manager import evaluate_and_fire

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("monitoring.scheduler")

# ---------------------------------------------------------------------------
# Configuration — override via environment variables
# ---------------------------------------------------------------------------
DRIFT_WINDOW_HOURS = int(os.getenv("DRIFT_WINDOW_HOURS", "24"))
DRIFT_CHECK_INTERVAL_MINUTES = int(os.getenv("DRIFT_CHECK_INTERVAL_MINUTES", "60"))
METRICS_CHECK_INTERVAL_HOURS = int(os.getenv("METRICS_CHECK_INTERVAL_HOURS", "6"))


# ---------------------------------------------------------------------------
# Job functions — each function is one scheduled unit of work
# ---------------------------------------------------------------------------
def drift_detection_job() -> None:
    """
    Scheduled: runs every DRIFT_CHECK_INTERVAL_MINUTES minutes.

    1. Loads reference and production window data
    2. Runs statistical drift tests on all features
    3. Emits PSI metrics to Prometheus PushGateway
    4. Saves a timestamped JSON drift report
    5. Triggers alert evaluation with the results
    """
    logger.info("=== drift_detection_job START ===")
    try:
        report = run_drift_detection(window_hours=DRIFT_WINDOW_HOURS)

        # Build a flat metrics dict for the alert manager
        drift_metrics: dict[str, float] = {}
        for result in report.feature_results:
            if result.psi is not None:
                drift_metrics[f"psi_{result.feature_name}"] = result.psi
                # Use the highest PSI across features as the aggregate "psi" signal
                drift_metrics["psi"] = max(drift_metrics.get("psi", 0.0), result.psi)

        if report.prediction_drift and report.prediction_drift.psi is not None:
            drift_metrics["prediction_psi"] = report.prediction_drift.psi

        evaluate_and_fire(drift_metrics)
        logger.info(f"=== drift_detection_job DONE — {report.summary} ===")

    except FileNotFoundError as exc:
        logger.warning(f"drift_detection_job: data not available yet — {exc}")
    except Exception as exc:
        logger.error(f"drift_detection_job FAILED: {exc}", exc_info=True)


def model_metrics_job() -> None:
    """
    Scheduled: runs every METRICS_CHECK_INTERVAL_HOURS hours.

    Fetches live model performance metrics (e.g., from a labels DB or
    downstream event stream) and fires alerts if thresholds are breached.

    TODO: Implement the actual metrics fetch logic:
        1. Query 'feedback' table for ground-truth labels from the last N hours
        2. Join with prediction_logs on request_id to get (predicted, actual) pairs
        3. Compute AUC, precision, recall, F1 on the joined dataset
        4. Push to Prometheus and call evaluate_and_fire()
    """
    logger.info("=== model_metrics_job START ===")
    try:
        # PLACEHOLDER — replace with real metric computation
        # Example of what this dict should look like after your implementation:
        live_metrics: dict[str, float] = {
            # "roc_auc": 0.82,
            # "pr_auc": 0.71,
            # "f1_score": 0.76,
            # "latency_p99_ms": 145.0,
            # "error_rate_pct": 0.8,
        }

        if not live_metrics:
            logger.info("model_metrics_job: no labelled feedback available yet — skipping")
            return

        evaluate_and_fire(live_metrics)
        logger.info("=== model_metrics_job DONE ===")

    except Exception as exc:
        logger.error(f"model_metrics_job FAILED: {exc}", exc_info=True)


def data_freshness_job() -> None:
    """
    Scheduled: runs daily at midnight UTC.

    Checks that the prediction log file has been updated recently.
    If the serving API stops writing logs, drift detection silently stops
    working — this job detects that failure mode.

    TODO: Extend to check:
      - Feature store freshness (time since last feature pipeline run)
      - Training data freshness (time since last ETL run)
      - Model artifact age (time since last retraining)
    """
    logger.info("=== data_freshness_job START ===")
    import os
    from pathlib import Path

    log_path = Path(os.getenv("PRODUCTION_LOG_PATH", "logs/predictions.parquet"))
    max_age_hours = 25  # allow for up to 1 hour scheduling jitter

    if not log_path.exists():
        logger.warning(f"data_freshness_job: prediction log not found at {log_path}")
        evaluate_and_fire({"data_staleness_hours": max_age_hours + 1})
        return

    mtime = datetime.utcfromtimestamp(log_path.stat().st_mtime)
    age_hours = (datetime.utcnow() - mtime).total_seconds() / 3600

    if age_hours > max_age_hours:
        logger.warning(
            f"data_freshness_job: prediction log is {age_hours:.1f}h old "
            f"(threshold: {max_age_hours}h)"
        )
        evaluate_and_fire({"data_staleness_hours": age_hours})
    else:
        logger.info(f"data_freshness_job: log is fresh ({age_hours:.1f}h old) — OK")

    logger.info("=== data_freshness_job DONE ===")


# ---------------------------------------------------------------------------
# APScheduler event listener — logs job successes and failures
# ---------------------------------------------------------------------------
def on_job_event(event) -> None:
    if event.exception:
        logger.error(f"Job {event.job_id} FAILED: {event.exception}")
    else:
        logger.info(f"Job {event.job_id} completed successfully")


# ---------------------------------------------------------------------------
# Scheduler setup and startup
# ---------------------------------------------------------------------------
def build_scheduler() -> BlockingScheduler:
    """
    Register all monitoring jobs and return the configured scheduler.

    Uses BlockingScheduler — call scheduler.start() to block the process.
    For async FastAPI integration, use AsyncIOScheduler instead.
    """
    scheduler = BlockingScheduler(timezone="UTC")
    scheduler.add_listener(on_job_event, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)

    # Drift detection — every N minutes
    scheduler.add_job(
        drift_detection_job,
        trigger=IntervalTrigger(minutes=DRIFT_CHECK_INTERVAL_MINUTES),
        id="drift_detection",
        name="Feature Drift Detection",
        replace_existing=True,
        misfire_grace_time=300,  # 5-min grace if scheduler is late
    )

    # Model performance metrics — every N hours
    scheduler.add_job(
        model_metrics_job,
        trigger=IntervalTrigger(hours=METRICS_CHECK_INTERVAL_HOURS),
        id="model_metrics",
        name="Live Model Metrics Check",
        replace_existing=True,
        misfire_grace_time=600,
    )

    # Data freshness check — daily at 00:05 UTC
    scheduler.add_job(
        data_freshness_job,
        trigger=CronTrigger(hour=0, minute=5, timezone="UTC"),
        id="data_freshness",
        name="Data Freshness Check",
        replace_existing=True,
        misfire_grace_time=3600,
    )

    return scheduler


def main() -> None:
    """Start the monitoring scheduler (blocking)."""
    logger.info("Starting ML Platform monitoring scheduler")
    scheduler = build_scheduler()

    # Run drift detection immediately on startup (don't wait for first interval)
    drift_detection_job()
    model_metrics_job()

    logger.info("Scheduler running. Registered jobs:")
    for job in scheduler.get_jobs():
        # next_run_time attribute name varies across APScheduler 3.x minor versions
        next_run = getattr(job, "next_run_time", None) or getattr(job, "_next_run_time", "N/A")
        logger.info(f"  [{job.id}] {job.name} | next run: {next_run}")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped.")


if __name__ == "__main__":
    main()
