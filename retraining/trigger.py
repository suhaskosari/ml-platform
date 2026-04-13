"""
retraining/trigger.py
----------------------
Automated model retraining trigger for the ML platform.

PURPOSE:
    Evaluates drift reports and performance metrics to decide whether to
    initiate a retraining run. When triggered, it orchestrates the full
    retraining pipeline: data preparation → training → evaluation → promotion.

    This module acts as the "brain" of the automated MLOps loop:
        Monitor → Detect drift → Trigger retraining → Evaluate → Promote

TRIGGER CONDITIONS (configure to match your SLAs):
    1. PSI drift score exceeds RETRAIN_PSI_THRESHOLD on any feature
    2. Live AUC falls below RETRAIN_AUC_THRESHOLD
    3. Manual trigger via CLI argument or API call
    4. Scheduled weekly retraining regardless of drift (freshness guarantee)

HOW RETRAINING IS EXECUTED:
    Option A (local / simple): subprocess.run() calling training/train.py
    Option B (CI/CD):         GitHub Actions workflow_dispatch via REST API
    Option C (cloud):         SageMaker Training Job / Vertex AI Custom Job
    Option D (orchestrator):  Airflow / Prefect trigger via REST API

DEPENDENCIES:
    requests (for GitHub/Airflow API), boto3 (for SageMaker), subprocess
"""

import os
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import requests

logger = logging.getLogger("retraining.trigger")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RETRAIN_PSI_THRESHOLD = float(os.getenv("RETRAIN_PSI_THRESHOLD", "0.20"))
RETRAIN_AUC_THRESHOLD = float(os.getenv("RETRAIN_AUC_THRESHOLD", "0.72"))
RETRAIN_LOCK_PATH = Path(os.getenv("RETRAIN_LOCK_PATH", "logs/retraining.lock"))
RETRAIN_HISTORY_PATH = Path(os.getenv("RETRAIN_HISTORY_PATH", "logs/retrain_history.jsonl"))
MIN_HOURS_BETWEEN_RETRAINS = int(os.getenv("MIN_HOURS_BETWEEN_RETRAINS", "4"))

# GitHub Actions config (Option B)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO = os.getenv("GITHUB_REPO", "your-org/ml-platform")
GITHUB_WORKFLOW_ID = os.getenv("GITHUB_WORKFLOW_ID", "retrain_deploy.yml")
GITHUB_REF = os.getenv("GITHUB_REF", "main")

# SageMaker config (Option C)
SAGEMAKER_ROLE_ARN = os.getenv("SAGEMAKER_ROLE_ARN", "")
SAGEMAKER_IMAGE_URI = os.getenv("SAGEMAKER_IMAGE_URI", "")
SAGEMAKER_OUTPUT_S3 = os.getenv("SAGEMAKER_OUTPUT_S3", "s3://your-bucket/model-artifacts/")


# ---------------------------------------------------------------------------
# Retraining history and lock file
# ---------------------------------------------------------------------------
def get_last_retrain_time() -> datetime | None:
    """
    Return the timestamp of the most recent completed retraining run.
    Used to enforce a minimum cooldown between consecutive retrains.
    """
    if not RETRAIN_HISTORY_PATH.exists():
        return None
    with open(RETRAIN_HISTORY_PATH) as f:
        lines = f.read().strip().splitlines()
    if not lines:
        return None
    last = json.loads(lines[-1])
    return datetime.fromisoformat(last["triggered_at"])


def is_cooldown_active() -> bool:
    """Return True if a retrain ran too recently (respect MIN_HOURS_BETWEEN_RETRAINS)."""
    last = get_last_retrain_time()
    if last is None:
        return False
    elapsed_hours = (datetime.utcnow() - last).total_seconds() / 3600
    if elapsed_hours < MIN_HOURS_BETWEEN_RETRAINS:
        logger.info(
            f"Cooldown active — last retrain {elapsed_hours:.1f}h ago "
            f"(minimum: {MIN_HOURS_BETWEEN_RETRAINS}h)"
        )
        return True
    return False


def record_retrain_trigger(reason: str, method: str, success: bool, metadata: dict) -> None:
    """Append a retraining trigger record to the history log."""
    RETRAIN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "triggered_at": datetime.utcnow().isoformat(),
        "reason": reason,
        "method": method,
        "success": success,
        **metadata,
    }
    with open(RETRAIN_HISTORY_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Decision logic
# ---------------------------------------------------------------------------
def should_retrain(drift_report: dict | None = None, live_metrics: dict | None = None) -> tuple[bool, str]:
    """
    Evaluate whether retraining should be triggered.

    Args:
        drift_report:  Latest DriftReport as a dict (from drift_detector.py)
        live_metrics:  Latest model performance metrics dict

    Returns:
        (should_retrain: bool, reason: str)
    """
    if is_cooldown_active():
        return False, "cooldown_active"

    # Check drift signals
    if drift_report:
        max_psi = max(
            (r.get("psi") or 0.0)
            for r in drift_report.get("feature_results", [{}])
        )
        if max_psi >= RETRAIN_PSI_THRESHOLD:
            return True, f"feature_drift_psi={max_psi:.3f} >= {RETRAIN_PSI_THRESHOLD}"

        if drift_report.get("overall_drift_detected"):
            return True, "overall_drift_detected"

    # Check model performance degradation
    if live_metrics:
        auc = live_metrics.get("roc_auc")
        if auc is not None and auc < RETRAIN_AUC_THRESHOLD:
            return True, f"model_auc={auc:.3f} < {RETRAIN_AUC_THRESHOLD}"

    return False, "no_trigger_condition_met"


# ---------------------------------------------------------------------------
# Retraining execution methods
# ---------------------------------------------------------------------------
def retrain_local(reason: str) -> bool:
    """
    Option A: Run retraining as a local subprocess.

    Simple and self-contained. Suitable for development and single-machine
    deployments. Blocks until training completes.
    """
    logger.info(f"[retrain_local] Triggering local retraining. Reason: {reason}")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "training.train"],
            capture_output=True,
            text=True,
            timeout=3600,  # 1-hour timeout
        )
        success = result.returncode == 0
        if success:
            logger.info("[retrain_local] Training completed successfully")
        else:
            logger.error(f"[retrain_local] Training failed:\n{result.stderr}")
        return success
    except subprocess.TimeoutExpired:
        logger.error("[retrain_local] Training timed out after 1 hour")
        return False
    except Exception as exc:
        logger.error(f"[retrain_local] Unexpected error: {exc}")
        return False


def retrain_github_actions(reason: str) -> bool:
    """
    Option B: Trigger retraining via GitHub Actions workflow_dispatch.

    Requires:
      - GITHUB_TOKEN with `actions:write` permission
      - GITHUB_REPO set to "owner/repo"
      - GITHUB_WORKFLOW_ID set to the workflow filename

    The triggered workflow (.github/workflows/retrain_deploy.yml) runs the
    full train → evaluate → build → deploy pipeline in CI.
    """
    if not GITHUB_TOKEN:
        logger.error("[retrain_github_actions] GITHUB_TOKEN not configured")
        return False

    url = f"https://api.github.com/repos/{GITHUB_REPO}/actions/workflows/{GITHUB_WORKFLOW_ID}/dispatches"
    payload = {
        "ref": GITHUB_REF,
        "inputs": {
            "trigger_reason": reason,
            "triggered_at": datetime.utcnow().isoformat(),
        },
    }
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        logger.info(f"[retrain_github_actions] Workflow dispatched: {GITHUB_REPO}/{GITHUB_WORKFLOW_ID}")
        return True
    except requests.RequestException as exc:
        logger.error(f"[retrain_github_actions] Failed to dispatch workflow: {exc}")
        return False


def retrain_sagemaker(reason: str) -> bool:
    """
    Option C: Trigger a SageMaker Training Job.

    TODO: Fill in SAGEMAKER_ROLE_ARN, SAGEMAKER_IMAGE_URI, and
    SAGEMAKER_OUTPUT_S3 via environment variables.

    boto3 is not imported at module level to keep it optional.
    """
    try:
        import boto3  # type: ignore
    except ImportError:
        logger.error("[retrain_sagemaker] boto3 not installed. Run: pip install boto3")
        return False

    if not SAGEMAKER_ROLE_ARN:
        logger.error("[retrain_sagemaker] SAGEMAKER_ROLE_ARN not configured")
        return False

    client = boto3.client("sagemaker")
    job_name = f"ml-platform-retrain-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}"

    # TODO: customise HyperParameters, InputDataConfig, and AlgorithmSpecification
    training_job_config = {
        "TrainingJobName": job_name,
        "RoleArn": SAGEMAKER_ROLE_ARN,
        "AlgorithmSpecification": {
            "TrainingImage": SAGEMAKER_IMAGE_URI,
            "TrainingInputMode": "File",
        },
        "OutputDataConfig": {"S3OutputPath": SAGEMAKER_OUTPUT_S3},
        "ResourceConfig": {
            "InstanceType": "ml.m5.xlarge",
            "InstanceCount": 1,
            "VolumeSizeInGB": 30,
        },
        "StoppingCondition": {"MaxRuntimeInSeconds": 3600},
        "HyperParameters": {"trigger_reason": reason},
    }

    try:
        client.create_training_job(**training_job_config)
        logger.info(f"[retrain_sagemaker] Training job submitted: {job_name}")
        return True
    except Exception as exc:
        logger.error(f"[retrain_sagemaker] Failed to submit training job: {exc}")
        return False


# ---------------------------------------------------------------------------
# Main trigger entry point
# ---------------------------------------------------------------------------
RETRAIN_METHOD_MAP = {
    "local": retrain_local,
    "github_actions": retrain_github_actions,
    "sagemaker": retrain_sagemaker,
}


def trigger_retraining(
    reason: str,
    method: str | None = None,
    drift_report: dict | None = None,
    live_metrics: dict | None = None,
) -> bool:
    """
    Evaluate conditions and trigger retraining if warranted.

    Args:
        reason:        Human-readable reason string
        method:        Override execution method ("local", "github_actions", "sagemaker")
        drift_report:  Latest drift report dict
        live_metrics:  Latest model performance metrics

    Returns:
        True if retraining was triggered successfully.
    """
    should, trigger_reason = should_retrain(drift_report, live_metrics)

    if not should and reason not in ("manual", "scheduled"):
        logger.info(f"No retraining needed. Reason: {trigger_reason}")
        return False

    final_reason = reason if reason in ("manual", "scheduled") else trigger_reason
    method = method or os.getenv("RETRAIN_METHOD", "local")
    retrain_fn = RETRAIN_METHOD_MAP.get(method, retrain_local)

    logger.info(f"Triggering retraining via [{method}]. Reason: {final_reason}")
    success = retrain_fn(final_reason)

    record_retrain_trigger(
        reason=final_reason,
        method=method,
        success=success,
        metadata={"drift_report_summary": (drift_report or {}).get("summary", "N/A")},
    )
    return success


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Trigger model retraining")
    parser.add_argument(
        "--method",
        choices=list(RETRAIN_METHOD_MAP.keys()),
        default="local",
        help="Retraining execution method",
    )
    parser.add_argument(
        "--reason",
        default="manual",
        help="Reason for triggering retraining",
    )
    args = parser.parse_args()

    success = trigger_retraining(reason=args.reason, method=args.method)
    sys.exit(0 if success else 1)
